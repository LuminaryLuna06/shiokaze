use fast_image_resize::{
    images::{Image as FirImage, ImageRef},
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct DetectedBubble {
    pub index: usize,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub confidence: f32,
    pub jp_text: String,
    pub is_free_text: bool,
    #[serde(skip)]
    pub bg_rgb: [u8; 3],
    #[serde(skip)]
    pub fg_rgb: [u8; 3],
    #[serde(skip)]
    pub polygon: Option<Vec<[f32; 2]>>,
}

#[inline]
pub fn iou(a: [i32; 4], b: [i32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let iw = (ix2 - ix1).max(0);
    let ih = (iy2 - iy1).max(0);
    let inter = (iw as i64) * (ih as i64);
    if inter <= 0 {
        return 0.0;
    }
    let area_a = ((a[2] - a[0]).max(1) as i64) * ((a[3] - a[1]).max(1) as i64);
    let area_b = ((b[2] - b[0]).max(1) as i64) * ((b[3] - b[1]).max(1) as i64);
    inter as f32 / (area_a + area_b - inter) as f32
}

#[inline]
pub fn overlap_ratio_min(a: [i32; 4], b: [i32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let iw = (ix2 - ix1).max(0);
    let ih = (iy2 - iy1).max(0);
    let inter = (iw as i64) * (ih as i64);
    if inter <= 0 {
        return 0.0;
    }
    let area_a = ((a[2] - a[0]).max(1) as i64) * ((a[3] - a[1]).max(1) as i64);
    let area_b = ((b[2] - b[0]).max(1) as i64) * ((b[3] - b[1]).max(1) as i64);
    inter as f32 / area_a.min(area_b) as f32
}

pub fn fast_downsample_gray(rgb: &[u8], width: u32, height: u32, max_side: u32) -> (Vec<u8>, u32, u32) {
    let scale = (max_side as f32 / width.max(height) as f32).min(1.0);
    let nw = ((width as f32 * scale) as u32).max(16);
    let nh = ((height as f32 * scale) as u32).max(16);

    let src = ImageRef::new(width, height, rgb, PixelType::U8x3).expect("src rgb");
    let mut dst = FirImage::new(nw, nh, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Box));
    let _ = resizer.resize(&src, &mut dst, Some(&opts));

    let buf = dst.buffer();
    let mut gray = Vec::with_capacity((nw * nh) as usize);
    for px in buf.chunks_exact(3) {
        let g = (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32).round();
        gray.push(g.clamp(0.0, 255.0) as u8);
    }
    (gray, nw, nh)
}

fn xy_cut_rtl<T: Clone>(
    items: &[T],
    get_box: impl Fn(&T) -> [i32; 4] + Copy,
    cross_ratio: f32,
    min_cross_px: i32,
    fallback: impl Fn(&[T]) -> Vec<T> + Copy,
) -> Vec<T> {
    if items.len() <= 1 {
        return items.to_vec();
    }

    let boxes: Vec<[i32; 4]> = items.iter().map(get_box).collect();

    let mut ys: Vec<i32> = boxes.iter().flat_map(|b| [b[1], b[3]]).collect();
    ys.sort_unstable();
    ys.dedup();
    let mut best_y: Option<i32> = None;
    let mut best_y_gap: i32 = i32::MIN;
    for w in ys.windows(2) {
        let cut = (w[0] + w[1]) / 2;
        let has_above = boxes.iter().any(|b| ((b[1] + b[3]) as f32) * 0.5 < cut as f32);
        let has_below = boxes.iter().any(|b| ((b[1] + b[3]) as f32) * 0.5 >= cut as f32);
        if !has_above || !has_below {
            continue;
        }
        let cross = boxes.iter().any(|b| {
            if b[1] < cut && cut < b[3] {
                let min_part = (b[3] - cut).min(cut - b[1]) as f32;
                let thresh = (min_cross_px as f32).max((b[3] - b[1]) as f32 * cross_ratio);
                min_part > thresh
            } else {
                false
            }
        });
        if !cross {
            let min_below = boxes
                .iter()
                .filter(|b| ((b[1] + b[3]) as f32) * 0.5 >= cut as f32)
                .map(|b| b[1])
                .min()
                .unwrap_or(0);
            let max_above = boxes
                .iter()
                .filter(|b| ((b[1] + b[3]) as f32) * 0.5 < cut as f32)
                .map(|b| b[3])
                .max()
                .unwrap_or(0);
            let sep = min_below - max_above;
            if sep > best_y_gap {
                best_y_gap = sep;
                best_y = Some(cut);
            }
        }
    }
    if let Some(cut) = best_y {
        let mut above = Vec::new();
        let mut below = Vec::new();
        for (it, b) in items.iter().zip(boxes.iter()) {
            if ((b[1] + b[3]) as f32) * 0.5 < cut as f32 {
                above.push(it.clone());
            } else {
                below.push(it.clone());
            }
        }
        let mut out = xy_cut_rtl(&above, get_box, cross_ratio, min_cross_px, fallback);
        out.extend(xy_cut_rtl(&below, get_box, cross_ratio, min_cross_px, fallback));
        return out;
    }

    let mut xs: Vec<i32> = boxes.iter().flat_map(|b| [b[0], b[2]]).collect();
    xs.sort_unstable();
    xs.dedup();
    let mut best_x: Option<i32> = None;
    let mut best_x_gap: i32 = i32::MIN;
    for w in xs.windows(2) {
        let cut = (w[0] + w[1]) / 2;
        let has_right = boxes.iter().any(|b| ((b[0] + b[2]) as f32) * 0.5 >= cut as f32);
        let has_left = boxes.iter().any(|b| ((b[0] + b[2]) as f32) * 0.5 < cut as f32);
        if !has_right || !has_left {
            continue;
        }
        let cross = boxes.iter().any(|b| {
            if b[0] < cut && cut < b[2] {
                let min_part = (b[2] - cut).min(cut - b[0]) as f32;
                let thresh = (min_cross_px as f32).max((b[2] - b[0]) as f32 * cross_ratio);
                min_part > thresh
            } else {
                false
            }
        });
        if !cross {
            let min_right = boxes
                .iter()
                .filter(|b| ((b[0] + b[2]) as f32) * 0.5 >= cut as f32)
                .map(|b| b[0])
                .min()
                .unwrap_or(0);
            let max_left = boxes
                .iter()
                .filter(|b| ((b[0] + b[2]) as f32) * 0.5 < cut as f32)
                .map(|b| b[2])
                .max()
                .unwrap_or(0);
            let sep = min_right - max_left;
            if sep > best_x_gap {
                best_x_gap = sep;
                best_x = Some(cut);
            }
        }
    }
    if let Some(cut) = best_x {
        let mut right = Vec::new();
        let mut left = Vec::new();
        for (it, b) in items.iter().zip(boxes.iter()) {
            if ((b[0] + b[2]) as f32) * 0.5 >= cut as f32 {
                right.push(it.clone());
            } else {
                left.push(it.clone());
            }
        }
        let mut out = xy_cut_rtl(&right, get_box, cross_ratio, min_cross_px, fallback);
        out.extend(xy_cut_rtl(&left, get_box, cross_ratio, min_cross_px, fallback));
        return out;
    }

    fallback(items)
}

pub fn sort_panels_xy_rtl(boxes: &[[i32; 4]]) -> Vec<[i32; 4]> {
    xy_cut_rtl(
        boxes,
        |b| *b,
        0.15,
        12,
        |sub| {
            let mut v = sub.to_vec();
            v.sort_by(|a, b| {
                a[1].cmp(&b[1]).then_with(|| {
                    let ca = (a[0] + a[2]) as f32 * 0.5;
                    let cb = (b[0] + b[2]) as f32 * 0.5;
                    cb.total_cmp(&ca)
                })
            });
            v
        },
    )
}

pub fn dedupe_panel_boxes(cands: &[[i32; 4]]) -> Vec<[i32; 4]> {
    let mut sorted = cands.to_vec();
    sorted.sort_by(|a, b| {
        let aa = (a[2] - a[0]) as i64 * (a[3] - a[1]) as i64;
        let ba = (b[2] - b[0]) as i64 * (b[3] - b[1]) as i64;
        ba.cmp(&aa)
    });
    let mut kept: Vec<[i32; 4]> = Vec::new();
    for b in sorted {
        if kept.iter().any(|&ex| overlap_ratio_min(b, ex) > 0.78) {
            continue;
        }
        kept.push(b);
    }
    sort_panels_xy_rtl(&kept)
}

pub fn detect_spread_split(
    rgb: &[u8],
    img_w: usize,
    img_h: usize,
    boxes: &[[i32; 4]],
) -> Option<i32> {
    if (img_w as f32) < (img_h as f32) * 1.05 || img_w < 200 {
        return None;
    }
    let x_start = ((img_w as f32 * 0.38) as usize).max(1);
    let x_end = ((img_w as f32 * 0.62) as usize).min(img_w - 1);
    if x_end <= x_start {
        return None;
    }
    let strip_w = x_end + 1 - (x_start - 1);
    let mut gray_strip = vec![0.0f32; img_h * strip_w];
    for y in 0..img_h {
        let row_base = y * img_w * 3;
        let dst_base = y * strip_w;
        for sx in 0..strip_w {
            let off = row_base + (x_start - 1 + sx) * 3;
            gray_strip[dst_base + sx] =
                0.299 * rgb[off] as f32 + 0.587 * rgb[off + 1] as f32 + 0.114 * rgb[off + 2] as f32;
        }
    }

    let n_cols = x_end - x_start;
    let mut scores = vec![0.0f32; n_cols];
    let inv_h = 1.0 / img_h as f32;

    for col in 0..n_cols {
        let sx = col + 1;
        let mut sum = 0.0f64;
        let mut sum2 = 0.0f64;
        let mut edge_sum = 0.0f64;
        for y in 0..img_h {
            let base = y * strip_w;
            let v = gray_strip[base + sx] as f64;
            sum += v;
            sum2 += v * v;
            edge_sum += (gray_strip[base + sx + 1] - gray_strip[base + sx - 1]).abs() as f64;
        }
        let mean = sum * inv_h as f64;
        let var = (sum2 * inv_h as f64 - mean * mean).max(0.0);
        let col_std = var.sqrt() as f32;
        let col_edge = (edge_sum * inv_h as f64) as f32;
        let x = (x_start + col) as f32;
        let center_pen = ((x - img_w as f32 * 0.5).abs() / img_w as f32) * 35.0;
        scores[col] = col_std + col_edge * 1.5 + center_pen;
    }

    for b in boxes {
        let lo = (b[0] + 1 - x_start as i32).clamp(0, n_cols as i32) as usize;
        let hi = (b[2] - x_start as i32).clamp(0, n_cols as i32) as usize;
        if lo < hi {
            for s in &mut scores[lo..hi] {
                *s += 1000.0;
            }
        }
    }

    let mut best_col = 0usize;
    let mut best_score = f32::INFINITY;
    for (idx, &sc) in scores.iter().enumerate() {
        if sc < best_score {
            best_score = sc;
            best_col = idx;
        }
    }
    let best_x = (x_start + best_col) as i32;

    if boxes.len() < 3 {
        return None;
    }
    let has_right = boxes.iter().any(|b| ((b[0] + b[2]) as f32) * 0.5 >= best_x as f32);
    let has_left = boxes.iter().any(|b| ((b[0] + b[2]) as f32) * 0.5 < best_x as f32);
    if !has_right || !has_left {
        return None;
    }
    Some(best_x)
}

fn sort_bands_rtl(bubbles: &[DetectedBubble]) -> Vec<DetectedBubble> {
    let mut sorted_y = bubbles.to_vec();
    sorted_y.sort_by_key(|b| b.y);
    let mut rows: Vec<Vec<DetectedBubble>> = Vec::new();
    for b in sorted_y {
        let mut placed = false;
        for row in &mut rows {
            let ref_b = &row[0];
            let ref_cy = ref_b.y as f32 + ref_b.h as f32 * 0.5;
            let b_cy = b.y as f32 + b.h as f32 * 0.5;
            if (b_cy - ref_cy).abs() <= (ref_b.h.max(b.h) as f32) * 0.65 {
                row.push(b.clone());
                placed = true;
                break;
            }
        }
        if !placed {
            rows.push(vec![b]);
        }
    }
    let mut ordered = Vec::with_capacity(bubbles.len());
    for mut row in rows {
        row.sort_by(|a, b| {
            let ca = a.x as f32 + a.w as f32 * 0.5;
            let cb = b.x as f32 + b.w as f32 * 0.5;
            cb.total_cmp(&ca)
        });
        ordered.extend(row);
    }
    ordered
}

fn sort_manga_rtl(bubbles: &[DetectedBubble]) -> Vec<DetectedBubble> {
    if bubbles.is_empty() {
        return Vec::new();
    }
    let mut ordered = xy_cut_rtl(
        bubbles,
        |b| [b.x, b.y, b.x + b.w, b.y + b.h],
        0.0,
        0,
        sort_bands_rtl,
    );
    for (idx, b) in ordered.iter_mut().enumerate() {
        b.index = idx;
    }
    ordered
}

pub fn sort_bubbles_with_panels(bubbles: &[DetectedBubble], panels: &[[i32; 4]]) -> Vec<DetectedBubble> {
    if bubbles.is_empty() || panels.is_empty() {
        return sort_manga_rtl(bubbles);
    }
    let mut buckets: Vec<Vec<DetectedBubble>> = vec![Vec::new(); panels.len()];
    let mut unassigned: Vec<DetectedBubble> = Vec::new();

    for b in bubbles {
        let lx1 = b.x;
        let ly1 = b.y;
        let lx2 = lx1 + b.w;
        let ly2 = ly1 + b.h;
        let cx = (lx1 + lx2) as f32 * 0.5;
        let cy = (ly1 + ly2) as f32 * 0.5;
        let b_area = (b.w * b.h).max(1) as f32;

        let mut best_p: Option<usize> = None;
        let mut best_score = (-1.0f32, i64::MIN);

        for (p_idx, &[px1, py1, px2, py2]) in panels.iter().enumerate() {
            let ix = (lx2.min(px2) - lx1.max(px1)).max(0);
            let iy = (ly2.min(py2) - ly1.max(py1)).max(0);
            let inter = (ix as i64) * (iy as i64);
            if inter <= 0 {
                continue;
            }
            let ratio = inter as f32 / b_area;
            let center_in = (px1 as f32) <= cx && cx <= (px2 as f32) && (py1 as f32) <= cy && cy <= (py2 as f32);
            if ratio >= 0.35 || center_in {
                let p_area = ((px2 - px1).max(1) as i64) * ((py2 - py1).max(1) as i64);
                let score = ((ratio * 1000.0).round() / 1000.0, -p_area);
                if score.0 > best_score.0 || (score.0 == best_score.0 && score.1 > best_score.1) {
                    best_score = score;
                    best_p = Some(p_idx);
                }
            }
        }
        if let Some(idx) = best_p {
            buckets[idx].push(b.clone());
        } else {
            unassigned.push(b.clone());
        }
    }

    let mut ordered = Vec::with_capacity(bubbles.len());
    for bucket in buckets {
        if !bucket.is_empty() {
            ordered.extend(sort_manga_rtl(&bucket));
        }
    }
    if !unassigned.is_empty() {
        ordered.extend(sort_manga_rtl(&unassigned));
    }
    for (idx, b) in ordered.iter_mut().enumerate() {
        b.index = idx;
    }
    ordered
}
