use std::path::Path;

use anyhow::Result;
use fast_image_resize::{
    images::{Image as FirImage, ImageRef},
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
};
use ndarray::Array4;
use ort::{
    ep::{
        coreml::{ComputeUnits, ModelFormat},
        CoreML,
    },
    environment::Environment,
    session::{builder::GraphOptimizationLevel, Session},
    value::TensorRef,
};

use crate::layout::{dedupe_panel_boxes, iou, overlap_ratio_min};

pub struct TextCandidate {
    pub score: f32,
    pub cls_name: &'static str,
    pub box_rect: [i32; 4],
}

pub struct OrtDetectors {
    _env: Environment,
    rtdetr: Session,
    yolo: Session,
}

impl OrtDetectors {
    pub fn load(artifacts_dir: &Path) -> Result<Self> {
        Self::load_with_cache(artifacts_dir, &artifacts_dir.join("coreml_cache"))
    }

    pub fn load_with_cache(onnx_dir: &Path, cache_dir: &Path) -> Result<Self> {
        let env = ort::init()
            .with_name("shiokaze")
            .build()
            .map_err(|e| anyhow::anyhow!("ort env init: {e}"))?;
        std::fs::create_dir_all(cache_dir)?;
        let cache_str = cache_dir.to_string_lossy().to_string();

        let rtdetr = Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_execution_providers([CoreML::default()
                .with_model_format(ModelFormat::MLProgram)
                .with_compute_units(ComputeUnits::All)
                .with_model_cache_dir(&cache_str)
                .build()])
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(onnx_dir.join("rtdetr_v2.onnx"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        let yolo = Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_execution_providers([CoreML::default()
                .with_model_format(ModelFormat::MLProgram)
                .with_compute_units(ComputeUnits::CPUAndNeuralEngine)
                .with_model_cache_dir(&cache_str)
                .build()])
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(onnx_dir.join("yolo26s_640_det.onnx"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        Ok(Self {
            _env: env,
            rtdetr,
            yolo,
        })
    }

    pub fn detect_parallel(
        &mut self,
        rgb: &[u8],
        img_w: u32,
        img_h: u32,
        confidence: f32,
    ) -> Result<(Vec<[i32; 4]>, Vec<TextCandidate>, Vec<[i32; 4]>, f64, f64)> {
        let rt_ref = &mut self.rtdetr;
        let yo_ref = &mut self.yolo;
        std::thread::scope(|s| {
            let h_rt = s.spawn(move || {
                let t0 = std::time::Instant::now();
                let res = Self::detect_rtdetr_on(rt_ref, rgb, img_w, img_h, confidence);
                (res, t0.elapsed().as_secs_f64() * 1000.0)
            });
            let h_yo = s.spawn(move || {
                let t0 = std::time::Instant::now();
                let res = Self::detect_panels_on(yo_ref, rgb, img_w, img_h, 0.40);
                (res, t0.elapsed().as_secs_f64() * 1000.0)
            });
            let (rt_res, rt_ms) = h_rt.join().expect("rt thread");
            let (yo_res, yo_ms) = h_yo.join().expect("yo thread");
            let (bubbles, cands) = rt_res?;
            let panels = yo_res?;
            Ok((bubbles, cands, panels, rt_ms, yo_ms))
        })
    }

    fn detect_rtdetr_on(
        sess: &mut Session,
        rgb: &[u8],
        img_w: u32,
        img_h: u32,
        confidence: f32,
    ) -> Result<(Vec<[i32; 4]>, Vec<TextCandidate>)> {
        let src = ImageRef::new(img_w, img_h, rgb, PixelType::U8x3)?;
        let mut dst = FirImage::new(640, 640, PixelType::U8x3);
        let mut resizer = Resizer::new();
        let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
        resizer.resize(&src, &mut dst, Some(&opts))?;

        let buf = dst.buffer();
        let hw = 640 * 640;
        let mut nchw = vec![0.0f32; 3 * hw];
        let inv255 = 1.0f32 / 255.0;
        let (r_plane, gb_plane) = nchw.split_at_mut(hw);
        let (g_plane, b_plane) = gb_plane.split_at_mut(hw);
        for (idx, px) in buf.chunks_exact(3).enumerate() {
            r_plane[idx] = px[0] as f32 * inv255;
            g_plane[idx] = px[1] as f32 * inv255;
            b_plane[idx] = px[2] as f32 * inv255;
        }
        let arr = Array4::from_shape_vec((1, 3, 640, 640), nchw)?;
        let inp = TensorRef::from_array_view(&arr)?;
        let outputs = sess.run(ort::inputs!["pixel_values" => inp])?;

        let logits = outputs["logits"].try_extract_array::<f32>()?;
        let boxes = outputs["pred_boxes"].try_extract_array::<f32>()?;
        let logits_s = logits.as_slice().expect("contiguous logits");
        let boxes_s = boxes.as_slice().expect("contiguous boxes");

        let mut scored: Vec<(f32, usize, usize)> = Vec::with_capacity(900);
        for q in 0..300usize {
            let base = q * 3;
            for c in 0..3usize {
                let v = logits_s[base + c].clamp(-50.0, 50.0);
                let prob = 1.0f32 / (1.0f32 + (-v).exp());
                scored.push((prob, q, c));
            }
        }
        scored.select_nth_unstable_by(299, |a, b| b.0.total_cmp(&a.0));
        let top300 = &scored[..300];

        let mut bubble_containers: Vec<[i32; 4]> = Vec::new();
        let mut text_candidates: Vec<TextCandidate> = Vec::new();
        let iw_f = img_w as f32;
        let ih_f = img_h as f32;
        let iw_i = img_w as i32;
        let ih_i = img_h as i32;

        for &(sc, q, c) in top300 {
            if sc < confidence {
                continue;
            }
            let bbase = q * 4;
            let cx = boxes_s[bbase];
            let cy = boxes_s[bbase + 1];
            let bw_n = boxes_s[bbase + 2];
            let bh_n = boxes_s[bbase + 3];
            let x1 = ((cx - bw_n * 0.5) * iw_f).round() as i32;
            let y1 = ((cy - bh_n * 0.5) * ih_f).round() as i32;
            let x2 = ((cx + bw_n * 0.5) * iw_f).round() as i32;
            let y2 = ((cy + bh_n * 0.5) * ih_f).round() as i32;
            let x1 = x1.clamp(0, iw_i);
            let y1 = y1.clamp(0, ih_i);
            let x2 = x2.clamp(0, iw_i);
            let y2 = y2.clamp(0, ih_i);
            let bw = x2 - x1;
            let bh = y2 - y1;
            if bw < 14 || bh < 14 || (bw as f32 > iw_f * 0.85 && bh as f32 > ih_f * 0.85) {
                continue;
            }
            if c == 0 {
                bubble_containers.push([x1, y1, x2, y2]);
            } else {
                let cls_name = if c == 1 { "text_bubble" } else { "text_free" };
                text_candidates.push(TextCandidate {
                    score: sc,
                    cls_name,
                    box_rect: [x1, y1, x2, y2],
                });
            }
        }

        text_candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut kept_boxes: Vec<[i32; 4]> = Vec::new();
        let mut kept_cands: Vec<TextCandidate> = Vec::new();
        for cand in text_candidates {
            if kept_boxes
                .iter()
                .any(|&ex| iou(cand.box_rect, ex) > 0.40 || overlap_ratio_min(cand.box_rect, ex) > 0.72)
            {
                continue;
            }
            kept_boxes.push(cand.box_rect);
            kept_cands.push(cand);
        }
        Ok((bubble_containers, kept_cands))
    }

    fn detect_panels_on(
        sess: &mut Session,
        rgb: &[u8],
        img_w: u32,
        img_h: u32,
        confidence: f32,
    ) -> Result<Vec<[i32; 4]>> {
        let r = (640.0f32 / img_h as f32).min(640.0f32 / img_w as f32);
        let new_w = (img_w as f32 * r).round() as u32;
        let new_h = (img_h as f32 * r).round() as u32;
        let dw = (640.0 - new_w as f32) * 0.5;
        let dh = (640.0 - new_h as f32) * 0.5;
        let top = (dh - 0.1).round().max(0.0) as usize;
        let left = (dw - 0.1).round().max(0.0) as usize;

        let src = ImageRef::new(img_w, img_h, rgb, PixelType::U8x3)?;
        let mut dst = FirImage::new(new_w, new_h, PixelType::U8x3);
        let mut resizer = Resizer::new();
        let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
        resizer.resize(&src, &mut dst, Some(&opts))?;
        let resized = dst.buffer();

        let hw = 640 * 640;
        let pad_val = 114.0f32 / 255.0;
        let mut nchw = vec![pad_val; 3 * hw];
        let inv255 = 1.0f32 / 255.0;
        let (r_plane, gb_plane) = nchw.split_at_mut(hw);
        let (g_plane, b_plane) = gb_plane.split_at_mut(hw);

        let nw = new_w as usize;
        let nh = new_h as usize;
        for y in 0..nh {
            let dy = top + y;
            if dy >= 640 {
                break;
            }
            let src_row = y * nw * 3;
            let dst_row = dy * 640 + left;
            let copy_w = nw.min(640usize.saturating_sub(left));
            for x in 0..copy_w {
                let soff = src_row + x * 3;
                let doff = dst_row + x;
                r_plane[doff] = resized[soff] as f32 * inv255;
                g_plane[doff] = resized[soff + 1] as f32 * inv255;
                b_plane[doff] = resized[soff + 2] as f32 * inv255;
            }
        }

        let arr = Array4::from_shape_vec((1, 3, 640, 640), nchw)?;
        let inp = TensorRef::from_array_view(&arr)?;
        let outputs = sess.run(ort::inputs!["images" => inp])?;
        let preds = outputs["preds"].try_extract_array::<f32>()?;
        let ps = preds.as_slice().expect("contiguous preds");
        let n_anch = 8400usize;

        let mut cands: Vec<(f32, [i32; 4])> = Vec::new();
        let iw_i = img_w as i32;
        let ih_i = img_h as i32;
        for a in 0..n_anch {
            let sc = ps[4 * n_anch + a];
            if sc < 0.25 {
                continue;
            }
            let cx = ps[0 * n_anch + a];
            let cy = ps[1 * n_anch + a];
            let bw = ps[2 * n_anch + a];
            let bh = ps[3 * n_anch + a];
            let bx1 = cx - bw * 0.5;
            let by1 = cy - bh * 0.5;
            let x1 = ((bx1 - left as f32) / r).round() as i32;
            let y1 = ((by1 - top as f32) / r).round() as i32;
            let x2 = ((bx1 + bw - left as f32) / r).round() as i32;
            let y2 = ((by1 + bh - top as f32) / r).round() as i32;
            cands.push((
                sc,
                [x1.clamp(0, iw_i), y1.clamp(0, ih_i), x2.clamp(0, iw_i), y2.clamp(0, ih_i)],
            ));
        }

        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut nms_kept: Vec<[i32; 4]> = Vec::new();
        let mut frames: Vec<[i32; 4]> = Vec::new();
        for (sc, box_rect) in cands {
            if nms_kept.iter().any(|&ex| iou(box_rect, ex) > 0.70) {
                continue;
            }
            nms_kept.push(box_rect);
            if sc >= confidence && (box_rect[2] - box_rect[0]) >= 32 && (box_rect[3] - box_rect[1]) >= 32 {
                frames.push(box_rect);
            }
        }
        Ok(dedupe_panel_boxes(&frames))
    }
}
