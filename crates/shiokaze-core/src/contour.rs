use std::collections::VecDeque;

use crate::layout::DetectedBubble;

pub fn find_parent_bubble(text_box: [i32; 4], bubble_boxes: &[[i32; 4]]) -> Option<[i32; 4]> {
    let [tx1, ty1, tx2, ty2] = text_box;
    let t_area = ((tx2 - tx1).max(1) as f32) * ((ty2 - ty1).max(1) as f32);
    let mut best: Option<[i32; 4]> = None;
    let mut best_ratio = 0.0f32;
    for &b in bubble_boxes {
        let ix = (tx2.min(b[2]) - tx1.max(b[0])).max(0);
        let iy = (ty2.min(b[3]) - ty1.max(b[1])).max(0);
        let ratio = (ix as f32 * iy as f32) / t_area;
        if ratio > 0.60 && ratio > best_ratio {
            best_ratio = ratio;
            best = Some(b);
        }
    }
    best
}

pub fn sample_bubble_colors(rgb: &[u8], img_w: usize, box_rect: [i32; 4]) -> ([u8; 3], [u8; 3]) {
    let [x1, y1, x2, y2] = box_rect;
    let w = (x2 - x1).max(0) as usize;
    let h = (y2 - y1).max(0) as usize;
    if w == 0 || h == 0 {
        return ([255, 255, 255], [20, 20, 20]);
    }
    let step = if h * w > 4096 { 2 } else { 1 };
    let mut rs = Vec::with_capacity((h * w) / (step * step) + 1);
    let mut gs = Vec::with_capacity(rs.capacity());
    let mut bs = Vec::with_capacity(rs.capacity());

    let mut y = y1 as usize;
    while y < y2 as usize {
        let row = y * img_w * 3;
        let mut x = x1 as usize;
        while x < x2 as usize {
            let off = row + x * 3;
            rs.push(rgb[off]);
            gs.push(rgb[off + 1]);
            bs.push(rgb[off + 2]);
            x += step;
        }
        y += step;
    }
    if rs.is_empty() {
        return ([255, 255, 255], [20, 20, 20]);
    }
    let mid = rs.len() / 2;
    rs.select_nth_unstable(mid);
    gs.select_nth_unstable(mid);
    bs.select_nth_unstable(mid);
    let r = rs[mid];
    let g = gs[mid];
    let b = bs[mid];
    let luma = 0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32;
    if luma >= 135.0 {
        ([r, g, b], [20, 20, 20])
    } else {
        ([r, g, b], [245, 245, 245])
    }
}

pub fn extract_bubble_contour(
    rgb: &[u8],
    img_w: i32,
    img_h: i32,
    own_box: [i32; 4],
    all_text_boxes: &[[i32; 4]],
    parent_bubble: Option<[i32; 4]>,
    bg_rgb: [u8; 3],
) -> (Option<Vec<[f32; 2]>>, [i32; 4]) {
    let [tx1, ty1, tx2, ty2] = own_box;
    let (rx1, ry1, rx2, ry2) = if let Some(pb) = parent_bubble {
        (
            (tx1 - 6).min(pb[0]).max(0),
            (ty1 - 6).min(pb[1]).max(0),
            (tx2 + 6).max(pb[2]).min(img_w),
            (ty2 + 6).max(pb[3]).min(img_h),
        )
    } else {
        (
            (tx1 - 14).max(0),
            (ty1 - 14).max(0),
            (tx2 + 14).min(img_w),
            (ty2 + 14).min(img_h),
        )
    };

    let rw = (rx2 - rx1) as usize;
    let rh = (ry2 - ry1) as usize;
    if rw == 0 || rh == 0 {
        return (None, own_box);
    }

    let r0 = bg_rgb[0] as i32;
    let g0 = bg_rgb[1] as i32;
    let b0 = bg_rgb[2] as i32;
    let mut bg_mask = vec![0u8; rw * rh];
    for y in 0..rh {
        let src_row = ((ry1 as usize + y) * img_w as usize + rx1 as usize) * 3;
        let dst_row = y * rw;
        for x in 0..rw {
            let off = src_row + x * 3;
            let dr = rgb[off] as i32 - r0;
            let dg = rgb[off + 1] as i32 - g0;
            let db = rgb[off + 2] as i32 - b0;
            if dr * dr + dg * dg + db * db < 2116 {
                bg_mask[dst_row + x] = 1;
            }
        }
    }

    // Connected components inside ROI (8-connectivity matching cv2.connectedComponents)
    let mut labels = vec![0i32; rw * rh];
    let mut counts: Vec<usize> = vec![0]; // 1-indexed
    let mut queue = VecDeque::new();
    let lt_x1 = (tx1 - rx1).clamp(0, rw as i32) as usize;
    let lt_y1 = (ty1 - ry1).clamp(0, rh as i32) as usize;
    let lt_x2 = (tx2 - rx1).clamp(0, rw as i32) as usize;
    let lt_y2 = (ty2 - ry1).clamp(0, rh as i32) as usize;

    let mut cur_label = 0i32;
    for sy in lt_y1..lt_y2 {
        for sx in lt_x1..lt_x2 {
            let idx = sy * rw + sx;
            if bg_mask[idx] == 1 && labels[idx] == 0 {
                cur_label += 1;
                labels[idx] = cur_label;
                queue.push_back((sx, sy));
                let mut in_box_cnt = 0usize;
                while let Some((cx, cy)) = queue.pop_front() {
                    if cx >= lt_x1 && cx < lt_x2 && cy >= lt_y1 && cy < lt_y2 {
                        in_box_cnt += 1;
                    }
                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = cx as isize + dx;
                            let ny = cy as isize + dy;
                            if nx >= 0 && nx < rw as isize && ny >= 0 && ny < rh as isize {
                                let nidx = ny as usize * rw + nx as usize;
                                if bg_mask[nidx] == 1 && labels[nidx] == 0 {
                                    labels[nidx] = cur_label;
                                    queue.push_back((nx as usize, ny as usize));
                                }
                            }
                        }
                    }
                }
                counts.push(in_box_cnt);
            }
        }
    }

    if cur_label == 0 {
        return (None, own_box);
    }
    let best_lbl = counts
        .iter()
        .enumerate()
        .skip(1)
        .max_by_key(|(_, &c)| c)
        .map(|(i, _)| i as i32)
        .unwrap_or(1);

    // Clip box + Voronoi partition
    let (cx1, cy1, cx2, cy2) = if let Some(pb) = parent_bubble {
        (
            (pb[0] - rx1).max(0) as usize,
            (pb[1] - ry1).max(0) as usize,
            (pb[2] - rx1).min(rw as i32).max(0) as usize,
            (pb[3] - ry1).min(rh as i32).max(0) as usize,
        )
    } else {
        (
            lt_x1.saturating_sub(10),
            lt_y1.saturating_sub(10),
            (lt_x2 + 10).min(rw),
            (lt_y2 + 10).min(rh),
        )
    };

    let others: Vec<[i32; 4]> = all_text_boxes
        .iter()
        .copied()
        .filter(|&b| b != own_box && !(b[2] <= rx1 || b[0] >= rx2 || b[3] <= ry1 || b[1] >= ry2))
        .collect();

    let mut min_x = rw;
    let mut min_y = rh;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut area = 0usize;

    // Precompute Voronoi 1D squared distances if needed
    let xs: Vec<i32> = (rx1..rx2).collect();
    let ys: Vec<i32> = (ry1..ry2).collect();

    let mut part = vec![0u8; rw * rh];
    for y in 0..rh {
        let in_y_clip = y >= cy1 && y < cy2;
        let in_y_own = y >= lt_y1 && y < lt_y2;
        let gy = ys[y];
        let own_dy2 = (ty1 - gy).max(gy - ty2).max(0).pow(2);
        for x in 0..rw {
            let idx = y * rw + x;
            if labels[idx] != best_lbl {
                continue;
            }
            let in_own = in_y_own && x >= lt_x1 && x < lt_x2;
            let in_clip = in_y_clip && x >= cx1 && x < cx2;
            if !in_clip && !in_own {
                continue;
            }
            if !others.is_empty() {
                let gx = xs[x];
                let own_dx2 = (tx1 - gx).max(gx - tx2).max(0).pow(2);
                let own_d2 = own_dx2 + own_dy2;
                let mut ok = true;
                for &o in &others {
                    let odx2 = (o[0] - gx).max(gx - o[2]).max(0).pow(2);
                    let ody2 = (o[1] - gy).max(gy - o[3]).max(0).pow(2);
                    if own_d2 > odx2 + ody2 {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
            }
            part[idx] = 1;
            area += 1;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }

    if area < 100 || max_x < min_x || max_y < min_y {
        return (None, own_box);
    }

    // Fast radial boundary sampling around interior bbox for clean convex/smooth bubble polygon
    let mut poly = Vec::with_capacity(32);
    let cy_f = (min_y + max_y) as f32 * 0.5;
    let cx_f = (min_x + max_x) as f32 * 0.5;
    let n_rays = 24;
    let max_r = ((max_x - min_x).max(max_y - min_y) as f32) * 0.75 + 2.0;
    for i in 0..n_rays {
        let ang = (i as f32) * std::f32::consts::TAU / n_rays as f32;
        let dx = ang.cos();
        let dy = ang.sin();
        let mut last_hit = [cx_f, cy_f];
        let steps = max_r.ceil() as i32;
        for r in 1..=steps {
            let px = (cx_f + dx * r as f32).round() as isize;
            let py = (cy_f + dy * r as f32).round() as isize;
            if px < 0 || py < 0 || px >= rw as isize || py >= rh as isize {
                break;
            }
            if part[py as usize * rw + px as usize] != 0 {
                last_hit = [px as f32, py as f32];
            }
        }
        poly.push([(rx1 as f32 + last_hit[0]), (ry1 as f32 + last_hit[1])]);
    }

    let cov = [
        rx1 + min_x as i32,
        ry1 + min_y as i32,
        rx1 + max_x as i32 + 1,
        ry1 + max_y as i32 + 1,
    ];
    (Some(poly), cov)
}

pub fn extract_page_contours(
    rgb: &[u8],
    img_w: i32,
    img_h: i32,
    bubbles: &mut [DetectedBubble],
    bubble_containers: &[[i32; 4]],
) {
    let all_boxes: Vec<[i32; 4]> = bubbles.iter().map(|b| [b.x, b.y, b.x + b.w, b.y + b.h]).collect();
    for b in bubbles.iter_mut() {
        let own_box = [b.x, b.y, b.x + b.w, b.y + b.h];
        let parent = find_parent_bubble(own_box, bubble_containers);
        let is_free = parent.is_none() && b.is_free_text;
        b.is_free_text = is_free;
        let (bg, fg) = sample_bubble_colors(rgb, img_w as usize, own_box);
        b.bg_rgb = bg;
        b.fg_rgb = fg;
        if !is_free {
            let (poly, cov) =
                extract_bubble_contour(rgb, img_w, img_h, own_box, &all_boxes, parent, bg);
            b.polygon = poly;
            b.x = cov[0];
            b.y = cov[1];
            b.w = (cov[2] - cov[0]).max(1);
            b.h = (cov[3] - cov[1]).max(1);
        }
    }
}
