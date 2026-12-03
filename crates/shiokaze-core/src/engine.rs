use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::Result;
use serde::Serialize;

use crate::config::Settings;
use crate::contour::extract_page_contours;
use crate::detectors_ort::{OrtDetectors, TextCandidate};
use crate::layout::{
    detect_spread_split, fast_downsample_gray, sort_bubbles_with_panels, sort_panels_xy_rtl,
    DetectedBubble,
};
use crate::ocr::{has_jp_char, preprocess_crops, OcrBackend};
use crate::page_cache::{frame_diff_ratio, OverlayBubble, PageCache};
use crate::translator::{normalize_llamacpp_base_url, supports_temperature, Translator};

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EngineEvent {
    Status {
        message: String,
    },
    Bubbles {
        items: Vec<OverlayBubble>,
        status: String,
    },
    HistoryCount {
        count: usize,
    },
    Error {
        message: String,
    },
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LiveCheckResult {
    Unchanged,
    Changed,
    CacheHit {
        items: Vec<OverlayBubble>,
        status: String,
    },
}

pub fn bgra_to_rgb(
    pixels: &[u8],
    width: u32,
    height: u32,
    bytes_per_row: u32,
    is_bgra: bool,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let stride = bytes_per_row as usize;
    let mut rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let row_start = y * stride;
        let row_end = (row_start + w * 4).min(pixels.len());
        let row = &pixels[row_start..row_end];
        if is_bgra {
            for px in row.chunks_exact(4) {
                rgb.push(px[2]);
                rgb.push(px[1]);
                rgb.push(px[0]);
            }
        } else {
            for px in row.chunks_exact(4) {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
            }
        }
    }
    rgb
}

pub fn cache_scope_key(settings: &Settings) -> String {
    let (model, endpoint) = match settings.provider.as_str() {
        "claude" => (settings.claude_model.as_str(), String::new()),
        "gemini" => (settings.gemini_model.as_str(), String::new()),
        _ => (
            settings.llamacpp_model.as_str(),
            normalize_llamacpp_base_url(&settings.llamacpp_base_url),
        ),
    };
    let thinking_on = settings.thinking_enabled;
    let thinking_effort = if thinking_on {
        settings.thinking_effort.as_str()
    } else {
        "off"
    };
    let temp = if settings.temperature_enabled
        && !thinking_on
        && supports_temperature(&settings.provider, model)
    {
        Some((settings.temperature * 100.0).round() as i64)
    } else {
        None
    };

    format!(
        "{:?}|{}|{}|{}|{}|{}|{}|{:?}|{}|{:.4}",
        settings.region,
        settings.provider,
        endpoint,
        model,
        settings.translation_context.trim(),
        thinking_on,
        thinking_effort,
        temp,
        settings.split_two_page_spread,
        settings.bubble_confidence
    )
}

fn to_overlay_bubble(
    b: &DetectedBubble,
    en_text: &str,
    origin_x: i32,
    origin_y: i32,
    scale_x: f32,
    scale_y: f32,
) -> OverlayBubble {
    let ox = origin_x as f32;
    let oy = origin_y as f32;
    let text = if en_text.trim().is_empty() {
        b.jp_text.clone()
    } else {
        en_text.trim().to_string()
    };
    let polygon = b.polygon.as_ref().map(|pts| {
        pts.iter()
            .map(|&[px, py]| [ox + px * scale_x, oy + py * scale_y])
            .collect()
    });
    OverlayBubble {
        x: ox + b.x as f32 * scale_x,
        y: oy + b.y as f32 * scale_y,
        w: (b.w as f32 * scale_x).max(1.0),
        h: (b.h as f32 * scale_y).max(1.0),
        bg_rgb: b.bg_rgb,
        fg_rgb: b.fg_rgb,
        text,
        jp_text: b.jp_text.clone(),
        is_free_text: b.is_free_text,
        polygon,
    }
}

pub struct ShiokazeEngine<O: OcrBackend + Send + Sync> {
    detectors: Mutex<OrtDetectors>,
    ocr: O,
    translator: Translator,
    page_cache: PageCache,
    dialogue_history: Mutex<(VecDeque<(String, String)>, u64)>,
    last_gray: Mutex<Option<(Vec<u8>, u32, u32)>>,
    active_run_id: AtomicU64,
}

impl<O: OcrBackend + Send + Sync> ShiokazeEngine<O> {
    pub fn new(detectors: OrtDetectors, ocr: O) -> Result<Self> {
        Ok(Self {
            detectors: Mutex::new(detectors),
            ocr,
            translator: Translator::new()?,
            page_cache: PageCache::new(64),
            dialogue_history: Mutex::new((VecDeque::with_capacity(12), 0)),
            last_gray: Mutex::new(None),
            active_run_id: AtomicU64::new(0),
        })
    }

    pub fn cancel_active(&self) -> u64 {
        self.active_run_id.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn reset_history(&self) -> usize {
        let mut guard = self.dialogue_history.lock().expect("history mutex");
        guard.0.clear();
        guard.1 += 1;
        0
    }

    pub fn clear_cache(&self) {
        self.page_cache.clear();
        self.translator.clear_cache();
    }

    pub fn reset_live_baseline(&self) {
        let mut guard = self.last_gray.lock().expect("last_gray mutex");
        *guard = None;
    }

    pub fn check_live_frame(
        &self,
        rgb: &[u8],
        img_w: u32,
        img_h: u32,
        origin_x: i32,
        origin_y: i32,
        settings: &Settings,
    ) -> LiveCheckResult {
        let (curr_gray, gw, gh) = fast_downsample_gray(rgb, img_w, img_h, 240);
        let mut last_guard = self.last_gray.lock().expect("last_gray mutex");
        let diff = match &*last_guard {
            Some((prev, pw, ph)) => frame_diff_ratio(prev, *pw, *ph, &curr_gray, gw, gh),
            None => 1.0,
        };
        if diff <= 0.03 {
            return LiveCheckResult::Unchanged;
        }

        let scope = cache_scope_key(settings);
        if let Some(items) =
            self.page_cache
                .lookup(&curr_gray, gw, gh, [origin_x, origin_y], &scope)
        {
            *last_guard = Some((curr_gray, gw, gh));
            return LiveCheckResult::CacheHit {
                status: format!("Restored {} cached bubbles (instant cache).", items.len()),
                items,
            };
        }

        *last_guard = Some((curr_gray, gw, gh));
        self.cancel_active();
        LiveCheckResult::Changed
    }

    #[allow(clippy::too_many_arguments)]
    pub fn process_frame<F>(
        &self,
        rgb: &[u8],
        img_w: u32,
        img_h: u32,
        origin_x: i32,
        origin_y: i32,
        logical_w: f32,
        logical_h: f32,
        settings: &Settings,
        emit_event: F,
    ) -> Result<()>
    where
        F: Fn(EngineEvent) + Send + Sync,
    {
        let run_id = self.active_run_id.fetch_add(1, Ordering::SeqCst) + 1;
        let t0 = Instant::now();

        emit_event(EngineEvent::Status {
            message: "Checking page cache...".to_string(),
        });

        let (curr_gray, gw, gh) = fast_downsample_gray(rgb, img_w, img_h, 240);
        {
            let mut last_guard = self.last_gray.lock().expect("last_gray mutex");
            *last_guard = Some((curr_gray.clone(), gw, gh));
        }

        let scope = cache_scope_key(settings);
        if let Some(cached) =
            self.page_cache
                .lookup(&curr_gray, gw, gh, [origin_x, origin_y], &scope)
        {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if self.active_run_id.load(Ordering::SeqCst) == run_id {
                let count = cached.len();
                emit_event(EngineEvent::Bubbles {
                    items: cached,
                    status: format!("Restored {count} cached bubbles ({elapsed_ms:.0} ms cache hit)."),
                });
            }
            return Ok(());
        }

        emit_event(EngineEvent::Status {
            message: "Detecting pages & speech bubbles...".to_string(),
        });

        let (bubble_containers, kept_cands, all_panels, _rt_ms, _yo_ms) = {
            let mut det_guard = self.detectors.lock().expect("detectors mutex");
            det_guard.detect_parallel(rgb, img_w, img_h, settings.bubble_confidence)?
        };
        if self.active_run_id.load(Ordering::SeqCst) != run_id {
            return Ok(());
        }

        let cand_boxes: Vec<[i32; 4]> = kept_cands.iter().map(|c| c.box_rect).collect();
        let split_x = if settings.split_two_page_spread {
            detect_spread_split(rgb, img_w as usize, img_h as usize, &cand_boxes)
        } else {
            None
        };

        let mut pages_spec: Vec<(Vec<&TextCandidate>, Vec<[i32; 4]>)> = Vec::new();
        if let Some(sx) = split_x {
            let right_cands: Vec<&TextCandidate> = kept_cands
                .iter()
                .filter(|c| ((c.box_rect[0] + c.box_rect[2]) as f32) * 0.5 >= sx as f32)
                .collect();
            let left_cands: Vec<&TextCandidate> = kept_cands
                .iter()
                .filter(|c| ((c.box_rect[0] + c.box_rect[2]) as f32) * 0.5 < sx as f32)
                .collect();
            if !right_cands.is_empty() && !left_cands.is_empty() {
                let rp_raw: Vec<[i32; 4]> = all_panels
                    .iter()
                    .copied()
                    .filter(|p| ((p[0] + p[2]) as f32) * 0.5 >= sx as f32)
                    .collect();
                let lp_raw: Vec<[i32; 4]> = all_panels
                    .iter()
                    .copied()
                    .filter(|p| ((p[0] + p[2]) as f32) * 0.5 < sx as f32)
                    .collect();
                pages_spec.push((right_cands, sort_panels_xy_rtl(&rp_raw)));
                pages_spec.push((left_cands, sort_panels_xy_rtl(&lp_raw)));
            }
        }
        if pages_spec.is_empty() {
            pages_spec.push((kept_cands.iter().collect(), sort_panels_xy_rtl(&all_panels)));
        }

        let total_pages = pages_spec.len();
        let scale_x = if img_w > 0 && logical_w > 0.0 {
            logical_w / img_w as f32
        } else {
            1.0
        };
        let scale_y = if img_h > 0 && logical_h > 0.0 {
            logical_h / img_h as f32
        } else {
            1.0
        };

        let img_rgb = image::RgbImage::from_raw(img_w, img_h, rgb.to_vec())
            .ok_or_else(|| anyhow::anyhow!("invalid RGB buffer size"))?;
        let rgb_arc = Arc::new(rgb.to_vec());
        let containers_arc = Arc::new(bubble_containers);

        let (base_history, history_epoch) = {
            let guard = self.dialogue_history.lock().expect("history mutex");
            (guard.0.iter().cloned().collect::<Vec<_>>(), guard.1)
        };

        let page_slots: Mutex<HashMap<usize, Vec<Option<OverlayBubble>>>> =
            Mutex::new(HashMap::new());
        let page_results: Mutex<HashMap<usize, Result<Vec<OverlayBubble>>>> =
            Mutex::new(HashMap::new());
        let page_jp_cache: Mutex<HashMap<usize, Vec<String>>> = Mutex::new(HashMap::new());
        let completed_page_pairs: Mutex<HashMap<usize, Vec<(String, String)>>> =
            Mutex::new(HashMap::new());

        let mut ocr_done_ms = 0.0f64;

        std::thread::scope(|scope_th| {
            let mut join_handles = Vec::new();

            for (page_idx, (cands, panels)) in pages_spec.iter().enumerate() {
                if self.active_run_id.load(Ordering::SeqCst) != run_id || cands.is_empty() {
                    continue;
                }
                let boxes: Vec<[i32; 4]> = cands.iter().map(|c| c.box_rect).collect();
                let (flat, areas) = preprocess_crops(&img_rgb, &boxes);

                let mut order: Vec<usize> = (0..boxes.len()).collect();
                order.sort_by_key(|&i| areas[i]);
                let crop_floats = 224 * 224 * 3;
                let mut sorted_flat = Vec::with_capacity(flat.len());
                for &orig_i in &order {
                    let start = orig_i * crop_floats;
                    sorted_flat.extend_from_slice(&flat[start..start + crop_floats]);
                }
                let sorted_texts = self.ocr.infer_batch(&sorted_flat, boxes.len())?;
                let mut jp_texts = vec![String::new(); boxes.len()];
                for (orig_i, txt) in order.into_iter().zip(sorted_texts.into_iter()) {
                    jp_texts[orig_i] = txt;
                }

                let mut raw_bubbles: Vec<DetectedBubble> = Vec::new();
                for (c, jp_text) in cands.iter().zip(jp_texts.into_iter()) {
                    if jp_text.is_empty() || !has_jp_char(&jp_text) {
                        continue;
                    }
                    raw_bubbles.push(DetectedBubble {
                        index: raw_bubbles.len(),
                        x: c.box_rect[0],
                        y: c.box_rect[1],
                        w: (c.box_rect[2] - c.box_rect[0]).max(1),
                        h: (c.box_rect[3] - c.box_rect[1]).max(1),
                        confidence: c.score,
                        jp_text,
                        is_free_text: c.cls_name == "text_free",
                        bg_rgb: [255, 255, 255],
                        fg_rgb: [20, 20, 20],
                        polygon: None,
                    });
                }

                let mut ordered = sort_bubbles_with_panels(&raw_bubbles, panels);
                if ordered.is_empty() {
                    continue;
                }

                let rgb_c = rgb_arc.clone();
                let cont_c = containers_arc.clone();
                extract_page_contours(&rgb_c, img_w as i32, img_h as i32, &mut ordered, &cont_c);

                let page_jps: Vec<String> = ordered.iter().map(|b| b.jp_text.clone()).collect();
                {
                    page_slots
                        .lock()
                        .unwrap()
                        .insert(page_idx, vec![None; ordered.len()]);
                    page_jp_cache
                        .lock()
                        .unwrap()
                        .insert(page_idx, page_jps.clone());
                }

                if page_idx == 0 && total_pages > 1 {
                    emit_event(EngineEvent::Status {
                        message: format!(
                            "Page 1/{total_pages} ready ({} bubbles) • Translating page 1 while scanning page 2...",
                            ordered.len()
                        ),
                    });
                } else if total_pages == 1 {
                    emit_event(EngineEvent::Status {
                        message: format!(
                            "Found {} bubbles • Translating with {}...",
                            ordered.len(),
                            settings.provider
                        ),
                    });
                }

                ocr_done_ms = t0.elapsed().as_secs_f64() * 1000.0;

                let page_history = {
                    let mut h = base_history.clone();
                    if page_idx > 0 {
                        let done_guard = completed_page_pairs.lock().unwrap();
                        let jp_guard = page_jp_cache.lock().unwrap();
                        for prev_idx in 0..page_idx {
                            if let Some(pairs) = done_guard.get(&prev_idx) {
                                h.extend(pairs.iter().cloned());
                            } else if let Some(prev_jps) = jp_guard.get(&prev_idx) {
                                let tail = prev_jps.len().saturating_sub(4);
                                for jp in &prev_jps[tail..] {
                                    if !jp.trim().is_empty() {
                                        h.push((jp.trim().to_string(), String::new()));
                                    }
                                }
                            }
                        }
                    }
                    let start = h.len().saturating_sub(12);
                    h[start..].to_vec()
                };

                let ordered_arc = Arc::new(ordered);
                let ordered_ref = ordered_arc.clone();
                let slots_ref = &page_slots;
                let res_ref = &page_results;
                let pairs_ref = &completed_page_pairs;
                let emit_ref = &emit_event;

                let handle = scope_th.spawn(move || {
                    let mut on_bubble = |b_idx: usize, en_text: &str| {
                        if self.active_run_id.load(Ordering::SeqCst) != run_id
                            || b_idx >= ordered_ref.len()
                        {
                            return;
                        }
                        if en_text.trim().is_empty() {
                            return;
                        }
                        let item = to_overlay_bubble(
                            &ordered_ref[b_idx],
                            en_text,
                            origin_x,
                            origin_y,
                            scale_x,
                            scale_y,
                        );
                        let (snapshot, total_expected) = {
                            let mut guard = slots_ref.lock().unwrap();
                            if let Some(slots) = guard.get_mut(&page_idx) {
                                if b_idx < slots.len() {
                                    slots[b_idx] = Some(item);
                                }
                            }
                            let mut keys: Vec<usize> = guard.keys().copied().collect();
                            keys.sort_unstable();
                            let mut snap = Vec::new();
                            let mut expected = 0usize;
                            for k in keys {
                                if let Some(slots) = guard.get(&k) {
                                    expected += slots.len();
                                    for slot in slots.iter().flatten() {
                                        snap.push(slot.clone());
                                    }
                                }
                            }
                            (snap, expected)
                        };
                        if self.active_run_id.load(Ordering::SeqCst) == run_id && !snapshot.is_empty()
                        {
                            emit_ref(EngineEvent::Bubbles {
                                status: format!(
                                    "Translating {}/{total_expected} bubbles...",
                                    snapshot.len()
                                ),
                                items: snapshot,
                            });
                        }
                    };

                    let should_cancel =
                        || self.active_run_id.load(Ordering::SeqCst) != run_id;

                    let tr_res = self.translator.translate_bubbles(
                        &page_jps,
                        settings,
                        &page_history,
                        &mut on_bubble,
                        &should_cancel,
                    );

                    match tr_res {
                        Ok((translations, cancelled)) => {
                            if cancelled || self.active_run_id.load(Ordering::SeqCst) != run_id {
                                res_ref.lock().unwrap().insert(page_idx, Ok(Vec::new()));
                                return;
                            }
                            let mut pairs = Vec::new();
                            let mut page_items = Vec::with_capacity(ordered_ref.len());
                            for (b, en) in ordered_ref.iter().zip(translations.iter()) {
                                if !b.jp_text.trim().is_empty() && !en.trim().is_empty() {
                                    pairs.push((b.jp_text.trim().to_string(), en.trim().to_string()));
                                }
                                page_items.push(to_overlay_bubble(
                                    b,
                                    en,
                                    origin_x,
                                    origin_y,
                                    scale_x,
                                    scale_y,
                                ));
                            }
                            pairs_ref.lock().unwrap().insert(page_idx, pairs);
                            res_ref.lock().unwrap().insert(page_idx, Ok(page_items));
                        }
                        Err(err) => {
                            res_ref.lock().unwrap().insert(page_idx, Err(err));
                        }
                    }
                });
                join_handles.push(handle);
            }

            for h in join_handles {
                let _ = h.join();
            }
            Ok::<(), anyhow::Error>(())
        })?;

        if self.active_run_id.load(Ordering::SeqCst) != run_id {
            return Ok(());
        }

        let mut res_map = page_results.into_inner().unwrap();
        let mut pairs_map = completed_page_pairs.into_inner().unwrap();
        let mut page_keys: Vec<usize> = res_map.keys().copied().collect();
        page_keys.sort_unstable();

        if page_keys.is_empty() {
            let elapsed_s = t0.elapsed().as_secs_f64();
            emit_event(EngineEvent::Bubbles {
                items: Vec::new(),
                status: format!("No Japanese speech bubbles detected ({elapsed_s:.2}s)."),
            });
            return Ok(());
        }

        let mut all_items = Vec::new();
        let mut all_pairs = Vec::new();
        for p_idx in page_keys {
            if let Some(res) = res_map.remove(&p_idx) {
                all_items.extend(res?);
            }
            if let Some(pairs) = pairs_map.remove(&p_idx) {
                all_pairs.extend(pairs);
            }
        }

        if !all_pairs.is_empty() {
            let new_count = {
                let mut guard = self.dialogue_history.lock().expect("history mutex");
                if guard.1 == history_epoch {
                    for pair in all_pairs {
                        if guard.0.len() >= 12 {
                            guard.0.pop_front();
                        }
                        guard.0.push_back(pair);
                    }
                }
                guard.0.len()
            };
            emit_event(EngineEvent::HistoryCount { count: new_count });
        }

        self.page_cache
            .put(&curr_gray, gw, gh, [origin_x, origin_y], &scope, &all_items);

        let total_s = t0.elapsed().as_secs_f64();
        let ocr_s = ocr_done_ms / 1000.0;
        let pages_note = if total_pages > 1 {
            format!("{total_pages} pages • ")
        } else {
            String::new()
        };
        let count = all_items.len();
        emit_event(EngineEvent::Bubbles {
            items: all_items,
            status: format!(
                "Translated {count} bubbles ({pages_note}{ocr_s:.2}s OCR + {total_s:.2}s total)."
            ),
        });
        Ok(())
    }

    pub fn self_test_image(&self, image_path: &std::path::Path) -> Result<(usize, usize, f64)> {
        let img = image::open(image_path)?.to_rgb8();
        let w = img.width();
        let h = img.height();
        let rgb = img.as_raw();
        let t0 = Instant::now();
        let (_containers, cands, panels, _rt_ms, _yo_ms) = {
            let mut guard = self.detectors.lock().expect("detectors mutex");
            guard.detect_parallel(rgb, w, h, 0.30)?
        };
        let boxes: Vec<[i32; 4]> = cands.iter().map(|c| c.box_rect).collect();
        let split_x = detect_spread_split(rgb, w as usize, h as usize, &boxes);
        let pages = if split_x.is_some() { 2 } else { 1 };

        let (flat, areas) = preprocess_crops(&img, &boxes);
        let mut order: Vec<usize> = (0..boxes.len()).collect();
        order.sort_by_key(|&i| areas[i]);
        let crop_floats = 224 * 224 * 3;
        let mut sorted_flat = Vec::with_capacity(flat.len());
        for &orig_i in &order {
            let start = orig_i * crop_floats;
            sorted_flat.extend_from_slice(&flat[start..start + crop_floats]);
        }
        let sorted_texts = self.ocr.infer_batch(&sorted_flat, boxes.len())?;
        let valid_jp = sorted_texts.iter().filter(|t| has_jp_char(t)).count();
        let _ = sort_panels_xy_rtl(&panels);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((pages, valid_jp, ms))
    }
}
