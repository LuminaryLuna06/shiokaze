use anyhow::Result;
use fast_image_resize::{
    images::{Image as FirImage, ImageRef},
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
};
use image::RgbImage;
use rayon::prelude::*;

pub trait OcrBackend {
    fn infer_batch(&self, flat_nhwc: &[f32], n: usize) -> Result<Vec<String>>;
}

pub fn post_process(text: &str) -> String {
    let stripped: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    let replaced = stripped.replace('\u{2026}', "...");

    let chars: Vec<char> = replaced.chars().collect();
    let mut collapsed = String::with_capacity(replaced.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '・' || chars[i] == '.' {
            let mut j = i + 1;
            while j < chars.len() && (chars[j] == '・' || chars[j] == '.') {
                j += 1;
            }
            if j - i >= 2 {
                for _ in i..j {
                    collapsed.push('.');
                }
            } else {
                collapsed.push(chars[i]);
            }
            i = j;
        } else {
            collapsed.push(chars[i]);
            i += 1;
        }
    }

    collapsed
        .chars()
        .map(|c| {
            let u = c as u32;
            if (0x21..=0x7E).contains(&u) {
                char::from_u32(u + 0xFEE0).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

pub fn has_jp_char(text: &str) -> bool {
    text.chars().any(|c| {
        let u = c as u32;
        (0x3040..=0x30FF).contains(&u)
            || (0x3400..=0x4DBF).contains(&u)
            || (0x4E00..=0x9FFF).contains(&u)
    })
}

pub fn preprocess_crops(img: &RgbImage, boxes: &[[i32; 4]]) -> (Vec<f32>, Vec<i32>) {
    let img_w = img.width() as i32;
    let img_h = img.height() as i32;
    let raw = img.as_raw();
    let stride = img_w as usize * 3;

    let per_crop: Vec<(Vec<f32>, i32)> = boxes
        .par_iter()
        .map(|&[x1, y1, x2, y2]| {
            let ox1 = (x1 - 4).max(0) as u32;
            let oy1 = (y1 - 4).max(0) as u32;
            let ox2 = (x2 + 4).min(img_w) as u32;
            let oy2 = (y2 + 4).min(img_h) as u32;
            let cw = (ox2 - ox1).max(1);
            let ch = (oy2 - oy1).max(1);

            let mut crop_buf = Vec::with_capacity((cw * ch * 3) as usize);
            for y in oy1..oy2 {
                let row = y as usize * stride;
                let start = row + ox1 as usize * 3;
                let end = row + ox2 as usize * 3;
                crop_buf.extend_from_slice(&raw[start..end]);
            }

            let min_side = cw.min(ch);
            let (work_buf, work_w, work_h) = if min_side < 96 {
                let scale = 96.0f32 / min_side as f32;
                let nw = ((cw as f32 * scale) as u32).max(1);
                let nh = ((ch as f32 * scale) as u32).max(1);
                let src = ImageRef::new(cw, ch, &crop_buf, PixelType::U8x3).expect("crop src");
                let mut dst = FirImage::new(nw, nh, PixelType::U8x3);
                let mut resizer = Resizer::new();
                let opts =
                    ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3));
                let _ = resizer.resize(&src, &mut dst, Some(&opts));
                (dst.into_vec(), nw, nh)
            } else {
                (crop_buf, cw, ch)
            };

            let mut gray_buf = Vec::with_capacity((work_w * work_h) as usize);
            for px in work_buf.chunks_exact(3) {
                let g = (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                gray_buf.push(g);
            }

            let src_g = ImageRef::new(work_w, work_h, &gray_buf, PixelType::U8).expect("gray");
            let mut dst_g = FirImage::new(224, 224, PixelType::U8);
            let mut resizer = Resizer::new();
            let opts =
                ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
            let _ = resizer.resize(&src_g, &mut dst_g, Some(&opts));

            let mut nhwc = vec![0.0f32; 224 * 224 * 3];
            let inv_half = 1.0f32 / 127.5;
            for (i, &gv) in dst_g.buffer().iter().enumerate() {
                let v = gv as f32 * inv_half - 1.0;
                let base = i * 3;
                nhwc[base] = v;
                nhwc[base + 1] = v;
                nhwc[base + 2] = v;
            }
            let area = ((x2 - x1) * (y2 - y1)).max(1);
            (nhwc, area)
        })
        .collect();

    let n = per_crop.len();
    let mut flat = Vec::with_capacity(n * 224 * 224 * 3);
    let mut areas = Vec::with_capacity(n);
    for (c, a) in per_crop {
        flat.extend_from_slice(&c);
        areas.push(a);
    }
    (flat, areas)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{detect_spread_split, iou, sort_panels_xy_rtl};

    #[test]
    fn test_post_process_strips_collapses_and_fullwidth() {
        assert_eq!(post_process(" こ ん に ち は ! "), "こんにちは！");
        assert_eq!(post_process("え…本当に?"), "え．．．本当に？");
        assert_eq!(post_process("いや・・いいの"), "いや．．いいの");
        assert_eq!(post_process("ABC 123"), "ＡＢＣ１２３");
        assert_eq!(post_process("・"), "・");
    }

    #[test]
    fn test_has_jp_char() {
        assert!(has_jp_char("あ"));
        assert!(has_jp_char("テスト"));
        assert!(has_jp_char("漢字"));
        assert!(!has_jp_char("Hello 123 ...！？"));
        assert!(!has_jp_char(""));
    }

    #[test]
    fn test_layout_iou_and_panel_rtl_order() {
        let a = [0, 0, 100, 100];
        let b = [50, 0, 150, 100];
        assert!((iou(a, a) - 1.0).abs() < 1e-6);
        assert!((iou(a, b) - (1.0 / 3.0)).abs() < 1e-5);
        assert_eq!(iou(a, [200, 200, 300, 300]), 0.0);

        // Two side-by-side panels: right panel must come before left panel in RTL manga order.
        let left = [20, 20, 480, 700];
        let right = [520, 20, 980, 700];
        let sorted = sort_panels_xy_rtl(&[left, right]);
        assert_eq!(sorted, vec![right, left]);
    }

    #[test]
    fn test_detect_spread_split_white_gutter() {
        let w = 1200usize;
        let h = 800usize;
        // Varied page ink separated by a clean vertical white gutter around x = 594..606.
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                let v = if (594..606).contains(&x) {
                    255u8
                } else {
                    (((y * 17 + x * 31) % 200) + 20) as u8
                };
                rgb[idx] = v;
                rgb[idx + 1] = v;
                rgb[idx + 2] = v;
            }
        }
        assert_eq!(detect_spread_split(&rgb, w, h, &[]), None);

        let boxes = [
            [100, 100, 220, 260],
            [300, 350, 420, 500],
            [700, 120, 820, 280],
            [900, 400, 1040, 560],
        ];
        let split = detect_spread_split(&rgb, w, h, &boxes);
        let sx = split.expect("should detect center white gutter");
        assert!((594..=606).contains(&sx), "unexpected split_x: {sx}");
    }
}
