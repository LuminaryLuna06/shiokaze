use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde::Serialize;

use shiokaze_backend_mlx::MlxNativeOcr;
use shiokaze_core::contour::extract_page_contours;
use shiokaze_core::detectors_ort::{OrtDetectors, TextCandidate};
use shiokaze_core::layout::{
    detect_spread_split, sort_bubbles_with_panels, sort_panels_xy_rtl, DetectedBubble,
};
use shiokaze_core::ocr::{has_jp_char, preprocess_crops, OcrBackend};

#[derive(Serialize)]
struct PageOutput {
    page_idx: usize,
    panels: Vec<[i32; 4]>,
    bubbles: Vec<DetectedBubble>,
}

#[derive(Serialize)]
struct TimingsOutput {
    parallel_detect_ms: f64,
    rtdetr_ms: f64,
    yolo_ms: f64,
    spread_split_ms: f64,
    layout_ms: f64,
    time_to_page1_llm_ms: f64,
    total_pre_llm_ms: f64,
    contours_join_ms: f64,
    total_with_contours_ms: f64,
}

#[derive(Serialize)]
struct ImageResult {
    image: String,
    width: u32,
    height: u32,
    split_x: Option<i32>,
    timings_ms: TimingsOutput,
    pages: Vec<PageOutput>,
}

struct CliArgs {
    onnx_dir: Option<PathBuf>,
    ocr_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    json: bool,
    images: Vec<PathBuf>,
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn print_usage() {
    eprintln!(
        "Usage: shiokaze-cli [OPTIONS] <IMAGE_PATH>...\n\n\
         Options:\n  \
           --onnx-dir <PATH>   Directory containing rtdetr_v2.onnx & yolo26s_640_det.onnx\n  \
           --ocr-dir <PATH>    Directory containing manga-ocr-base weights & vocab.txt\n  \
           --cache-dir <PATH>  Directory for CoreML compiled model cache\n  \
           --json              Emit structured JSON output\n  \
           -h, --help          Show this help message"
    );
}

fn parse_args() -> Result<CliArgs> {
    let mut args = CliArgs {
        onnx_dir: None,
        ocr_dir: None,
        cache_dir: None,
        json: false,
        images: Vec::new(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "--json" => args.json = true,
            "--onnx-dir" => {
                let v = it.next().context("missing value for --onnx-dir")?;
                args.onnx_dir = Some(PathBuf::from(v));
            }
            "--ocr-dir" => {
                let v = it.next().context("missing value for --ocr-dir")?;
                args.ocr_dir = Some(PathBuf::from(v));
            }
            "--cache-dir" => {
                let v = it.next().context("missing value for --cache-dir")?;
                args.cache_dir = Some(PathBuf::from(v));
            }
            s if s.starts_with('-') => bail!("unknown flag: {s}"),
            path => args.images.push(PathBuf::from(path)),
        }
    }
    if args.images.is_empty() {
        print_usage();
        bail!("no input image paths provided");
    }
    Ok(args)
}

fn default_app_support() -> Result<PathBuf> {
    let home = std::env::var("HOME").context("HOME environment variable not set")?;
    Ok(PathBuf::from(home).join("Library/Application Support/Shiokaze"))
}

fn resolve_paths(args: &CliArgs) -> Result<(PathBuf, PathBuf, PathBuf)> {
    let support = default_app_support()?;

    let ocr_dir = args
        .ocr_dir
        .clone()
        .unwrap_or_else(|| support.join("models/manga-ocr-base"));

    let onnx_dir = if let Some(dir) = &args.onnx_dir {
        dir.clone()
    } else {
        let std_dir = support.join("models/onnx");
        if std_dir.join("rtdetr_v2.onnx").is_file() && std_dir.join("yolo26s_640_det.onnx").is_file()
        {
            std_dir
        } else {
            PathBuf::from("benchmarks/artifacts")
        }
    };

    let cache_dir = args
        .cache_dir
        .clone()
        .unwrap_or_else(|| support.join("coreml_cache"));

    Ok((onnx_dir, ocr_dir, cache_dir))
}

fn process_image(
    detectors: &mut OrtDetectors,
    ocr: &MlxNativeOcr,
    img_path: &Path,
) -> Result<ImageResult> {
    let img = image::open(img_path)
        .with_context(|| format!("failed to open {}", img_path.display()))?
        .to_rgb8();
    let img_w = img.width();
    let img_h = img.height();
    let raw_rgb = img.as_raw().clone();

    let t0 = Instant::now();
    let t_det0 = Instant::now();
    let (bubble_containers, kept_cands, all_panels, rtdetr_ms, yolo_ms) =
        detectors.detect_parallel(&raw_rgb, img_w, img_h, 0.30)?;
    let parallel_detect_ms = t_det0.elapsed().as_secs_f64() * 1000.0;

    let t_sp0 = Instant::now();
    let cand_boxes: Vec<[i32; 4]> = kept_cands.iter().map(|c| c.box_rect).collect();
    let split_x = detect_spread_split(&raw_rgb, img_w as usize, img_h as usize, &cand_boxes);
    let spread_split_ms = t_sp0.elapsed().as_secs_f64() * 1000.0;

    let t_lay0 = Instant::now();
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
        pages_spec.push((kept_cands.iter().collect(), all_panels.clone()));
    }
    let layout_ms = t_lay0.elapsed().as_secs_f64() * 1000.0;

    let mut pages_ordered: Vec<(Vec<DetectedBubble>, Vec<[i32; 4]>)> = Vec::new();
    let mut contour_handles: Vec<std::thread::JoinHandle<Vec<DetectedBubble>>> = Vec::new();
    let mut time_to_page1_llm_ms: Option<f64> = None;

    let rgb_arc = Arc::new(raw_rgb);
    let containers_arc = Arc::new(bubble_containers);

    for (page_idx, (cands, panels)) in pages_spec.iter().enumerate() {
        let boxes: Vec<[i32; 4]> = cands.iter().map(|c| c.box_rect).collect();
        let (flat, areas) = preprocess_crops(&img, &boxes);

        // Area-sort batch so similar text lengths finish together in Beam-4 decoding.
        let mut order: Vec<usize> = (0..boxes.len()).collect();
        order.sort_by_key(|&i| areas[i]);
        let crop_floats = 224 * 224 * 3;
        let mut sorted_flat = Vec::with_capacity(flat.len());
        for &orig_i in &order {
            let start = orig_i * crop_floats;
            sorted_flat.extend_from_slice(&flat[start..start + crop_floats]);
        }
        let sorted_texts = ocr.infer_batch(&sorted_flat, boxes.len())?;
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
        let ordered = sort_bubbles_with_panels(&raw_bubbles, panels);

        if page_idx == 0 {
            time_to_page1_llm_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let rgb_c = rgb_arc.clone();
        let cont_c = containers_arc.clone();
        let mut ordered_for_thread = ordered.clone();
        let iw = img_w as i32;
        let ih = img_h as i32;
        let handle = std::thread::spawn(move || {
            extract_page_contours(&rgb_c, iw, ih, &mut ordered_for_thread, &cont_c);
            ordered_for_thread
        });
        contour_handles.push(handle);
        pages_ordered.push((ordered, panels.clone()));
    }

    let total_pre_llm_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t_join0 = Instant::now();
    let mut final_pages = Vec::with_capacity(pages_ordered.len());
    for (p_idx, (handle, (_, panels))) in contour_handles
        .into_iter()
        .zip(pages_ordered.into_iter())
        .enumerate()
    {
        let bubbles = handle.join().expect("contour extraction thread panicked");
        final_pages.push(PageOutput {
            page_idx: p_idx,
            panels,
            bubbles,
        });
    }
    let contours_join_ms = t_join0.elapsed().as_secs_f64() * 1000.0;
    let total_with_contours_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(ImageResult {
        image: img_path.display().to_string(),
        width: img_w,
        height: img_h,
        split_x,
        timings_ms: TimingsOutput {
            parallel_detect_ms: round2(parallel_detect_ms),
            rtdetr_ms: round2(rtdetr_ms),
            yolo_ms: round2(yolo_ms),
            spread_split_ms: round2(spread_split_ms),
            layout_ms: round2(layout_ms),
            time_to_page1_llm_ms: round2(time_to_page1_llm_ms.unwrap_or(total_pre_llm_ms)),
            total_pre_llm_ms: round2(total_pre_llm_ms),
            contours_join_ms: round2(contours_join_ms),
            total_with_contours_ms: round2(total_with_contours_ms),
        },
        pages: final_pages,
    })
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let (onnx_dir, ocr_dir, cache_dir) = resolve_paths(&args)?;

    let t_load0 = Instant::now();
    let mut detectors = OrtDetectors::load_with_cache(&onnx_dir, &cache_dir)
        .with_context(|| format!("failed to load ONNX detectors from {}", onnx_dir.display()))?;
    let ocr = MlxNativeOcr::load(&ocr_dir)
        .with_context(|| format!("failed to load MLX OCR model from {}", ocr_dir.display()))?;
    let load_ms = t_load0.elapsed().as_secs_f64() * 1000.0;

    let mut results = Vec::with_capacity(args.images.len());
    for img_path in &args.images {
        results.push(process_image(&mut detectors, &ocr, img_path)?);
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&results)?);
    } else {
        println!("Loaded True Native core in {load_ms:.1} ms");
        for res in &results {
            println!(
                "\n=== {} ({}x{}, split_x={:?}) ===",
                res.image, res.width, res.height, res.split_x
            );
            println!(
                "Timings: p1_llm={:.1} ms | total_pre_llm={:.1} ms | detect={:.1} ms (rtdetr={:.1}, yolo={:.1}) | contours_join={:.1} ms",
                res.timings_ms.time_to_page1_llm_ms,
                res.timings_ms.total_pre_llm_ms,
                res.timings_ms.parallel_detect_ms,
                res.timings_ms.rtdetr_ms,
                res.timings_ms.yolo_ms,
                res.timings_ms.contours_join_ms,
            );
            for page in &res.pages {
                println!(
                    "  Page {} ({} panels, {} bubbles):",
                    page.page_idx + 1,
                    page.panels.len(),
                    page.bubbles.len()
                );
                for (i, b) in page.bubbles.iter().enumerate() {
                    let kind = if b.is_free_text { "free" } else { "bubble" };
                    println!(
                        "    [{i:02}] ({},{} {}x{} {kind}) {}",
                        b.x, b.y, b.w, b.h, b.jp_text
                    );
                }
            }
        }
    }

    Ok(())
}
