use std::collections::VecDeque;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct OverlayBubble {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub bg_rgb: [u8; 3],
    pub fg_rgb: [u8; 3],
    pub text: String,
    pub jp_text: String,
    pub is_free_text: bool,
    pub polygon: Option<Vec<[f32; 2]>>,
}

pub fn frame_diff_ratio(
    prev: &[u8],
    prev_w: u32,
    prev_h: u32,
    curr: &[u8],
    curr_w: u32,
    curr_h: u32,
) -> f32 {
    if prev_w != curr_w || prev_h != curr_h || prev.len() != curr.len() || curr.is_empty() {
        return 1.0;
    }
    let changed = prev
        .iter()
        .zip(curr.iter())
        .filter(|(&a, &b)| (a as i16 - b as i16).abs() > 12)
        .count();
    changed as f32 / curr.len() as f32
}

pub fn coarse_signature(gray: &[u8], width: u32, height: u32) -> [i16; 64] {
    let mut sig = [0i16; 64];
    let w = width as usize;
    let h = height as usize;
    let bh = (h / 8).max(1);
    let bw = (w / 8).max(1);
    if w < 8 || h < 8 || gray.len() < w * h {
        return sig;
    }

    let block_area = (bh * bw) as i64;
    for by in 0..8usize {
        let y0 = by * bh;
        for bx in 0..8usize {
            let x0 = bx * bw;
            let mut sum = 0i64;
            for y in y0..y0 + bh {
                let row = y * w;
                for x in x0..x0 + bw {
                    sum += gray[row + x] as i64;
                }
            }
            sig[by * 8 + bx] = (sum / block_area) as i16;
        }
    }
    sig
}

pub fn frames_match(
    curr_gray: &[u8],
    curr_w: u32,
    curr_h: u32,
    curr_sig: &[i16; 64],
    cached_gray: &[u8],
    cached_w: u32,
    cached_h: u32,
    cached_sig: &[i16; 64],
    max_global_diff: f32,
    max_cell_diff: f32,
) -> bool {
    if curr_w != cached_w
        || curr_h != cached_h
        || curr_gray.len() != cached_gray.len()
        || curr_w < 8
        || curr_h < 8
    {
        return false;
    }

    for i in 0..64 {
        if (curr_sig[i] - cached_sig[i]).abs() > 18 {
            return false;
        }
    }

    let w = curr_w as usize;
    let h = curr_h as usize;
    let bh = (h / 8).max(1);
    let bw = (w / 8).max(1);
    let mut cell_counts = [0usize; 64];
    let mut total_diff = 0usize;

    for y in 0..h {
        let row = y * w;
        let by = (y / bh).min(7);
        let in_grid_y = y < bh * 8;
        for x in 0..w {
            let d = (curr_gray[row + x] as i16 - cached_gray[row + x] as i16).abs() > 12;
            if d {
                total_diff += 1;
                if in_grid_y && x < bw * 8 {
                    let bx = (x / bw).min(7);
                    cell_counts[by * 8 + bx] += 1;
                }
            }
        }
    }

    let global_ratio = total_diff as f32 / curr_gray.len() as f32;
    if global_ratio > max_global_diff {
        return false;
    }

    let cell_area = (bh * bw) as f32;
    let max_cell = cell_counts
        .iter()
        .map(|&c| c as f32 / cell_area)
        .fold(0.0f32, f32::max);
    max_cell <= max_cell_diff
}

struct CachedPage {
    scope_key: String,
    origin: [i32; 2],
    width: u32,
    height: u32,
    thumb_u8: Vec<u8>,
    sig: [i16; 64],
    items: Vec<OverlayBubble>,
}

pub struct PageCache {
    max_entries: usize,
    entries: Mutex<VecDeque<CachedPage>>,
}

impl PageCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: Mutex::new(VecDeque::with_capacity(max_entries)),
        }
    }

    pub fn lookup(
        &self,
        curr_gray: &[u8],
        width: u32,
        height: u32,
        origin: [i32; 2],
        scope_key: &str,
    ) -> Option<Vec<OverlayBubble>> {
        let curr_sig = coarse_signature(curr_gray, width, height);
        let mut guard = self.entries.lock().expect("page cache mutex");
        let found_idx = guard.iter().rposition(|entry| {
            entry.scope_key == scope_key
                && entry.origin == origin
                && frames_match(
                    curr_gray,
                    width,
                    height,
                    &curr_sig,
                    &entry.thumb_u8,
                    entry.width,
                    entry.height,
                    &entry.sig,
                    0.005,
                    0.06,
                )
        });

        if let Some(idx) = found_idx {
            let entry = guard.remove(idx).expect("valid index");
            let items = entry.items.clone();
            guard.push_back(entry);
            Some(items)
        } else {
            None
        }
    }

    pub fn put(
        &self,
        curr_gray: &[u8],
        width: u32,
        height: u32,
        origin: [i32; 2],
        scope_key: &str,
        items: &[OverlayBubble],
    ) {
        if items.is_empty() {
            return;
        }
        let sig = coarse_signature(curr_gray, width, height);
        let mut guard = self.entries.lock().expect("page cache mutex");
        if let Some(existing_idx) = guard.iter().position(|entry| {
            entry.scope_key == scope_key
                && entry.origin == origin
                && frames_match(
                    curr_gray,
                    width,
                    height,
                    &sig,
                    &entry.thumb_u8,
                    entry.width,
                    entry.height,
                    &entry.sig,
                    0.005,
                    0.06,
                )
        }) {
            guard.remove(existing_idx);
        }

        guard.push_back(CachedPage {
            scope_key: scope_key.to_string(),
            origin,
            width,
            height,
            thumb_u8: curr_gray.to_vec(),
            sig,
            items: items.to_vec(),
        });
        while guard.len() > self.max_entries {
            guard.pop_front();
        }
    }

    pub fn clear(&self) {
        let mut guard = self.entries.lock().expect("page cache mutex");
        guard.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bubble(text: &str) -> OverlayBubble {
        OverlayBubble {
            x: 10.0,
            y: 20.0,
            w: 100.0,
            h: 80.0,
            bg_rgb: [255, 255, 255],
            fg_rgb: [20, 20, 20],
            text: text.to_string(),
            jp_text: "テスト".to_string(),
            is_free_text: false,
            polygon: None,
        }
    }

    #[test]
    fn test_frame_diff_ratio() {
        let a = vec![100u8; 64];
        let mut b = a.clone();
        assert_eq!(frame_diff_ratio(&a, 8, 8, &b, 8, 8), 0.0);
        b[0] = 150;
        b[1] = 150;
        assert!((frame_diff_ratio(&a, 8, 8, &b, 8, 8) - (2.0 / 64.0)).abs() < 1e-6);
        assert_eq!(frame_diff_ratio(&a, 8, 8, &b, 16, 4), 1.0);
    }

    #[test]
    fn test_page_cache_hit_miss_scope_and_lru() {
        let cache = PageCache::new(2);
        let w = 64u32;
        let h = 64u32;
        let img1 = vec![120u8; (w * h) as usize];
        let items1 = vec![sample_bubble("Hello")];

        cache.put(&img1, w, h, [0, 0], "scope_a", &items1);
        assert_eq!(
            cache.lookup(&img1, w, h, [0, 0], "scope_a"),
            Some(items1.clone())
        );
        assert_eq!(cache.lookup(&img1, w, h, [0, 0], "scope_b"), None);
        assert_eq!(cache.lookup(&img1, w, h, [10, 0], "scope_a"), None);

        // Local bubble edit inside a single 8x8 cell rejects cache hit even if global ratio is small
        let mut edited = img1.clone();
        for y in 0..8usize {
            for x in 0..4usize {
                edited[y * w as usize + x] = 250;
            }
        }
        // Global diff = 32 / 4096 = 0.0078 (> 0.005) and cell diff = 0.5 (> 0.06)
        assert_eq!(cache.lookup(&edited, w, h, [0, 0], "scope_a"), None);

        // Smaller cell edit: 8 pixels in 64-pixel cell -> cell diff 0.125 (> 0.06) even though global = 8/4096 = 0.00195 (< 0.005)
        let mut local_edit = img1.clone();
        for x in 0..8usize {
            local_edit[x] = 250;
        }
        assert_eq!(cache.lookup(&local_edit, w, h, [0, 0], "scope_a"), None);

        // LRU eviction (max 2)
        let img2 = vec![40u8; (w * h) as usize];
        let img3 = vec![200u8; (w * h) as usize];
        cache.put(&img2, w, h, [0, 0], "scope_a", &[sample_bubble("Two")]);
        // Access img1 to make it MRU before inserting img3
        assert!(cache.lookup(&img1, w, h, [0, 0], "scope_a").is_some());
        cache.put(&img3, w, h, [0, 0], "scope_a", &[sample_bubble("Three")]);

        assert!(cache.lookup(&img2, w, h, [0, 0], "scope_a").is_none());
        assert!(cache.lookup(&img1, w, h, [0, 0], "scope_a").is_some());
        assert!(cache.lookup(&img3, w, h, [0, 0], "scope_a").is_some());
    }
}
