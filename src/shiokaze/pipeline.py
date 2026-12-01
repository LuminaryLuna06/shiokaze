"""Local ML pipeline: Koharu-style text-block detection (RT-DETR-v2), exact bubble interior contours, and manga-ocr on MPS."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image

from .config import resolve_detector_model_id, resolve_manga_ocr_path

# Require at least one Japanese character (Hiragana, Katakana, Kanji)
_JP_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_OCR_BATCH_SIZE = 16
_OCR_MAX_LENGTH = 300


@dataclass
class DetectedBubble:
    """One detected manga text block (inside a bubble or free-standing) with OCR and colors."""

    index: int
    x: int
    y: int
    w: int
    h: int
    confidence: float
    jp_text: str
    bg_rgb: tuple[int, int, int]
    fg_rgb: tuple[int, int, int]
    is_free_text: bool = False
    is_oval: bool = False
    polygon: list[tuple[float, float]] | None = None


def _best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _overlap_ratio_min(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> float:
    """Intersection divided by the smaller box area (catches nested/duplicate detections)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    min_area = min(max(1, (ax2 - ax1) * (ay2 - ay1)), max(1, (bx2 - bx1) * (by2 - by1)))
    return inter / float(min_area)


def _sample_bubble_colors(
    crop_rgb: np.ndarray,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Sample dominant background color inside a text block and matching high-contrast ink color."""
    if crop_rgb.size == 0:
        return (255, 255, 255), (20, 20, 20)
    h, w = crop_rgb.shape[:2]
    step = 2 if h * w > 4096 else 1
    flat = crop_rgb[::step, ::step].reshape(-1, 3)
    med = np.median(flat, axis=0)
    r, g, b = int(med[0]), int(med[1]), int(med[2])
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    if luma >= 135:
        return (r, g, b), (20, 20, 20)
    return (r, g, b), (245, 245, 245)


def _find_parent_bubble(
    text_box: tuple[int, int, int, int],
    bubble_boxes: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int] | None:
    """Return the speech-bubble container box that encloses most of `text_box`, if any."""
    tx1, ty1, tx2, ty2 = text_box
    t_area = max(1, (tx2 - tx1) * (ty2 - ty1))
    best_box = None
    best_ratio = 0.0
    for bx1, by1, bx2, by2 in bubble_boxes:
        ix1, iy1 = max(tx1, bx1), max(ty1, by1)
        ix2, iy2 = min(tx2, bx2), min(ty2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        ratio = inter / float(t_area)
        if ratio > 0.60 and ratio > best_ratio:
            best_ratio = ratio
            best_box = (bx1, by1, bx2, by2)
    return best_box


def _extract_bubble_contour(
    img_np: np.ndarray,
    own_box: tuple[int, int, int, int],
    all_text_boxes: list[tuple[int, int, int, int]],
    parent_bubble: tuple[int, int, int, int] | None,
    bg_rgb: tuple[int, int, int],
    origin_x: int,
    origin_y: int,
) -> tuple[list[tuple[float, float]] | None, tuple[int, int, int, int]]:
    """Extract the exact pixel interior polygon of a speech bubble, stopping at the ink outline.

    Uses connected components of `bg_rgb`-matching pixels seeded inside `own_box`, fills text holes,
    and partitions conjoined bubbles via box-distance Voronoi against neighboring text blocks.
    """
    img_h, img_w = img_np.shape[:2]
    tx1, ty1, tx2, ty2 = own_box

    if parent_bubble is not None:
        rx1 = max(0, min(tx1 - 6, parent_bubble[0]))
        ry1 = max(0, min(ty1 - 6, parent_bubble[1]))
        rx2 = min(img_w, max(tx2 + 6, parent_bubble[2]))
        ry2 = min(img_h, max(ty2 + 6, parent_bubble[3]))
    else:
        rx1 = max(0, tx1 - 14)
        ry1 = max(0, ty1 - 14)
        rx2 = min(img_w, tx2 + 14)
        ry2 = min(img_h, ty2 + 14)

    roi = img_np[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return None, own_box

    # Squared Euclidean distance < 46^2 (2116) matches L2 norm < 46 without float64/sqrt
    r0, g0, b0 = bg_rgb
    dr = roi[:, :, 0].astype(np.int32) - r0
    dg = roi[:, :, 1].astype(np.int32) - g0
    db = roi[:, :, 2].astype(np.int32) - b0
    bg_mask = ((dr * dr + dg * dg + db * db) < 2116).astype(np.uint8)

    _num_labels, labels = cv2.connectedComponents(bg_mask)
    lt_x1, lt_y1 = tx1 - rx1, ty1 - ry1
    lt_x2, lt_y2 = tx2 - rx1, ty2 - ry1
    sub_labels = labels[lt_y1:lt_y2, lt_x1:lt_x2]
    valid = sub_labels[sub_labels > 0]
    if valid.size == 0:
        return None, own_box

    best_lbl = int(np.bincount(valid).argmax())
    comp = (labels == best_lbl).astype(np.uint8) * 255

    # Fill internal Japanese text glyphs inside the bubble interior
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, own_box
    part = np.zeros_like(comp)
    cv2.drawContours(part, contours, -1, 255, thickness=-1)

    # Guard against open borders (broken outline leaking into page margin): keep within clip box
    if parent_bubble is not None:
        cx1 = max(0, parent_bubble[0] - rx1)
        cy1 = max(0, parent_bubble[1] - ry1)
        cx2 = min(rx2 - rx1, parent_bubble[2] - rx1)
        cy2 = min(ry2 - ry1, parent_bubble[3] - ry1)
    else:
        cx1 = max(0, lt_x1 - 10)
        cy1 = max(0, lt_y1 - 10)
        cx2 = min(rx2 - rx1, lt_x2 + 10)
        cy2 = min(ry2 - ry1, lt_y2 + 10)

    # Save own_box interior slice before clipping in-place so text area stays covered
    own_slice = part[lt_y1:lt_y2, lt_x1:lt_x2].copy()
    if cy1 > 0:
        part[:cy1, :] = 0
    if cy2 < part.shape[0]:
        part[cy2:, :] = 0
    if cx1 > 0:
        part[:, :cx1] = 0
    if cx2 < part.shape[1]:
        part[:, cx2:] = 0
    part[lt_y1:lt_y2, lt_x1:lt_x2] |= own_slice

    # Voronoi partition via 1D separable distance vectors when other text blocks share the ROI
    others = [
        b
        for b in all_text_boxes
        if b != own_box
        and not (b[2] <= rx1 or b[0] >= rx2 or b[3] <= ry1 or b[1] >= ry2)
    ]
    if others:
        xs = np.arange(rx1, rx2, dtype=np.int32)
        ys = np.arange(ry1, ry2, dtype=np.int32)
        own_dx2 = np.maximum(0, np.maximum(tx1 - xs, xs - tx2)) ** 2
        own_dy2 = np.maximum(0, np.maximum(ty1 - ys, ys - ty2)) ** 2
        own_d2 = own_dy2[:, None] + own_dx2[None, :]
        voronoi = np.ones(part.shape, dtype=bool)
        for ox1, oy1, ox2, oy2 in others:
            odx2 = np.maximum(0, np.maximum(ox1 - xs, xs - ox2)) ** 2
            ody2 = np.maximum(0, np.maximum(oy1 - ys, ys - oy2)) ** 2
            voronoi &= own_d2 <= (ody2[:, None] + odx2[None, :])
        part[~voronoi] = 0

    p_contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not p_contours:
        return None, own_box

    c = max(p_contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 100:
        return None, own_box

    # Lightly simplify polygon while keeping exact curved outline fidelity
    eps = 0.004 * cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, eps, True)
    pts_local = approx.reshape(-1, 2)
    if len(pts_local) < 3:
        pts_local = c.reshape(-1, 2)

    bx, by, bw, bh = cv2.boundingRect(c)
    screen_poly = [
        (float(px + rx1 + origin_x), float(py + ry1 + origin_y)) for px, py in pts_local
    ]
    return screen_poly, (rx1 + bx, ry1 + by, rx1 + bx + bw, ry1 + by + bh)


def _sort_boxes_rtl(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Order `(x1, y1, x2, y2)` rectangles in Japanese right-to-left, top-to-bottom bands."""
    if not boxes:
        return []
    sorted_y = sorted(boxes, key=lambda b: b[1])
    rows: list[list[tuple[int, int, int, int]]] = []
    for box in sorted_y:
        bh = max(1, box[3] - box[1])
        b_cy = (box[1] + box[3]) * 0.5
        placed = False
        for row in rows:
            ref = row[0]
            ref_h = max(1, ref[3] - ref[1])
            ref_cy = (ref[1] + ref[3]) * 0.5
            if abs(b_cy - ref_cy) <= max(ref_h, bh) * 0.55:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])
    ordered: list[tuple[int, int, int, int]] = []
    for row in rows:
        row.sort(key=lambda b: -((b[0] + b[2]) * 0.5))
        ordered.extend(row)
    return ordered


def detect_panels(
    img_np: np.ndarray,
    x_bounds: tuple[int, int] | None = None,
) -> list[tuple[int, int, int, int]]:
    """Detect rectangular manga panel frames via OpenCV edge/gutter contours, ordered RTL."""
    img_h, img_w = img_np.shape[:2]
    x0, x1 = (max(0, x_bounds[0]), min(img_w, x_bounds[1])) if x_bounds else (0, img_w)
    roi = img_np[:, x0:x1]
    rw = x1 - x0
    if rw < 40 or img_h < 40:
        return []

    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY) if roi.ndim == 3 else roi
    edges = cv2.Canny(gray, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    roi_area = float(rw * img_h)
    min_w = max(48, int(rw * 0.12))
    min_h = max(48, int(img_h * 0.09))
    cands: list[tuple[int, int, int, int]] = []
    for c in contours:
        bx, by, bw, bh = cv2.boundingRect(c)
        area = bw * bh
        if bw < min_w or bh < min_h:
            continue
        if area < roi_area * 0.02 or area > roi_area * 0.90:
            continue
        cands.append((x0 + bx, by, x0 + bx + bw, by + bh))

    # Deduplicate overlapping panel rectangles, keeping larger outer frames
    cands.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for box in cands:
        if any(_overlap_ratio_min(box, ex) > 0.78 for ex in kept):
            continue
        kept.append(box)
    return _sort_boxes_rtl(kept)


def detect_spread_split(
    img_np: np.ndarray,
    boxes: list[tuple[int, int, int, int]] | None = None,
) -> int | None:
    """Return center gutter X-coordinate if `img_np` looks like a 2-page manga spread, else None."""
    img_h, img_w = img_np.shape[:2]
    if img_w < img_h * 1.05 or img_w < 200:
        return None

    x_start = max(1, int(img_w * 0.38))
    x_end = min(img_w - 1, int(img_w * 0.62))
    if x_end <= x_start:
        return None

    strip = img_np[:, x_start - 1 : x_end + 1]
    gray_strip = (
        cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY) if strip.ndim == 3 else strip
    ).astype(np.float32)

    col_stds = gray_strip[:, 1:-1].std(axis=0)
    col_edges = np.abs(gray_strip[:, 2:] - gray_strip[:, :-2]).mean(axis=0)

    xs = np.arange(x_start, x_end, dtype=np.float32)
    scores = col_stds + col_edges * 1.5 + (np.abs(xs - img_w * 0.5) / float(img_w)) * 35.0
    if boxes:
        box_hits = np.zeros(x_end - x_start, dtype=np.float32)
        for bx1, _by1, bx2, _by2 in boxes:
            lo = max(0, bx1 + 1 - x_start)
            hi = min(x_end - x_start, bx2 - x_start)
            if lo < hi:
                box_hits[lo:hi] += 1000.0
        scores += box_hits

    best_x = int(x_start + int(np.argmin(scores)))

    if boxes is not None:
        if len(boxes) < 3:
            return None
        has_right = any(((b[0] + b[2]) * 0.5) >= best_x for b in boxes)
        has_left = any(((b[0] + b[2]) * 0.5) < best_x for b in boxes)
        if not (has_right and has_left):
            return None

    return best_x


def _sort_manga_rtl(bubbles: list[DetectedBubble]) -> list[DetectedBubble]:
    """Order text blocks right-to-left within horizontal bands, top-to-bottom."""
    if not bubbles:
        return bubbles
    sorted_y = sorted(bubbles, key=lambda b: b.y)
    rows: list[list[DetectedBubble]] = []
    for b in sorted_y:
        placed = False
        for row in rows:
            ref = row[0]
            ref_cy = ref.y + ref.h * 0.5
            b_cy = b.y + b.h * 0.5
            if abs(b_cy - ref_cy) <= max(ref.h, b.h) * 0.65:
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])
    ordered: list[DetectedBubble] = []
    for row in rows:
        row.sort(key=lambda b: -(b.x + b.w * 0.5))
        ordered.extend(row)
    for idx, b in enumerate(ordered):
        b.index = idx
    return ordered


def sort_bubbles_with_panels(
    bubbles: list[DetectedBubble],
    panels: list[tuple[int, int, int, int]],
    origin: tuple[int, int] = (0, 0),
) -> list[DetectedBubble]:
    """Order bubbles panel-by-panel (RTL), then RTL within each panel."""
    if not bubbles or not panels:
        return _sort_manga_rtl(bubbles)

    ox, oy = origin
    buckets: list[list[DetectedBubble]] = [[] for _ in panels]
    unassigned: list[DetectedBubble] = []

    for b in bubbles:
        lx1, ly1 = b.x - ox, b.y - oy
        lx2, ly2 = lx1 + b.w, ly1 + b.h
        cx, cy = (lx1 + lx2) * 0.5, (ly1 + ly2) * 0.5
        best_p = -1
        best_ratio = 0.0
        b_area = max(1, b.w * b.h)
        for p_idx, (px1, py1, px2, py2) in enumerate(panels):
            if px1 <= cx <= px2 and py1 <= cy <= py2:
                best_p = p_idx
                break
            inter = max(0, min(lx2, px2) - max(lx1, px1)) * max(0, min(ly2, py2) - max(ly1, py1))
            ratio = inter / float(b_area)
            if ratio >= 0.40 and ratio > best_ratio:
                best_ratio = ratio
                best_p = p_idx
        if best_p >= 0:
            buckets[best_p].append(b)
        else:
            unassigned.append(b)

    ordered: list[DetectedBubble] = []
    for bucket in buckets:
        if bucket:
            ordered.extend(_sort_manga_rtl(bucket))
    if unassigned:
        ordered.extend(_sort_manga_rtl(unassigned))
    for idx, b in enumerate(ordered):
        b.index = idx
    return ordered


class BubblePipeline:
    """Thread-safe lazy loader for RT-DETR text/bubble detection and manga-ocr."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._device = _best_device()
        self._processor = None
        self._detector = None
        self._ocr = None

    @property
    def device(self) -> str:
        return self._device

    def ensure_loaded(self) -> None:
        """Load RT-DETR-v2 comic detector and manga-ocr onto the best device (MPS on Apple Silicon)."""
        with self._lock:
            if self._detector is None or self._processor is None:
                from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection

                model_id = resolve_detector_model_id()
                self._processor = AutoImageProcessor.from_pretrained(model_id)
                self._detector = (
                    RTDetrV2ForObjectDetection.from_pretrained(model_id)
                    .to(self._device)
                    .eval()
                )
            if self._ocr is None:
                from manga_ocr import MangaOcr

                ocr_path = resolve_manga_ocr_path()
                self._ocr = MangaOcr(pretrained_model_name_or_path=ocr_path)

    def _detect_raw_boxes(
        self,
        image: Image.Image,
        confidence: float = 0.30,
    ) -> tuple[list[tuple[int, int, int, int]], list[tuple[float, str, tuple[int, int, int, int]]]]:
        """Run RT-DETR once and return deduplicated `(bubble_containers, text_candidates)`."""
        self.ensure_loaded()
        assert self._processor is not None and self._detector is not None

        img_w, img_h = image.size
        inputs = self._processor(images=image, return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = self._detector(**inputs)

        target_sizes = torch.tensor([[img_h, img_w]], device=self._device)
        results = self._processor.post_process_object_detection(
            outputs,
            target_sizes=target_sizes,
            threshold=confidence,
        )[0]

        id2label = self._detector.config.id2label
        bubble_containers: list[tuple[int, int, int, int]] = []
        text_candidates: list[tuple[float, str, tuple[int, int, int, int]]] = []

        for score, label, box in zip(
            results["scores"], results["labels"], results["boxes"]
        ):
            cls_name = id2label[int(label.item())]
            x1, y1, x2, y2 = (int(round(v)) for v in box.tolist())
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_w, x2), min(img_h, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 14 or bh < 14:
                continue
            if bw > img_w * 0.85 and bh > img_h * 0.85:
                continue
            if cls_name == "bubble":
                bubble_containers.append((x1, y1, x2, y2))
            elif cls_name in ("text_bubble", "text_free"):
                text_candidates.append(
                    (float(score.item()), cls_name, (x1, y1, x2, y2))
                )

        text_candidates.sort(key=lambda item: item[0], reverse=True)
        kept_boxes: list[tuple[int, int, int, int]] = []
        kept_candidates: list[tuple[float, str, tuple[int, int, int, int]]] = []
        for score, cls_name, box in text_candidates:
            if any(
                _iou(box, existing) > 0.40 or _overlap_ratio_min(box, existing) > 0.72
                for existing in kept_boxes
            ):
                continue
            kept_boxes.append(box)
            kept_candidates.append((score, cls_name, box))

        return bubble_containers, kept_candidates

    def _prepare_ocr_crop(self, crop: Image.Image) -> Image.Image:
        """Upsample small crops to keep glyph edges crisp and match manga-ocr grayscale input."""
        min_side = min(crop.size)
        if min_side < 96:
            scale = 96.0 / max(1, min_side)
            crop = crop.resize(
                (max(1, int(crop.width * scale)), max(1, int(crop.height * scale))),
                Image.Resampling.LANCZOS,
            )
        return crop.convert("L").convert("RGB")

    def _run_ocr_batches(
        self,
        crops: list[Image.Image],
        areas: list[int],
        batch_size: int = _OCR_BATCH_SIZE,
    ) -> list[str]:
        """Run area-sorted batched manga-ocr inference and restore the original crop order."""
        if not crops:
            return []
        assert self._ocr is not None

        # Group similarly sized text blocks so short lines don't pad behind long narration boxes
        order = sorted(range(len(crops)), key=lambda i: areas[i])
        texts = [""] * len(crops)

        has_batched_api = all(
            hasattr(self._ocr, attr) for attr in ("processor", "model", "tokenizer")
        )
        if not has_batched_api:
            for idx in order:
                texts[idx] = (self._ocr(crops[idx]) or "").strip()
            return texts

        from manga_ocr.ocr import post_process

        processor = self._ocr.processor
        model = self._ocr.model
        tokenizer = self._ocr.tokenizer

        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            batch_crops = [crops[i] for i in batch_indices]
            pixel_values = processor(batch_crops, return_tensors="pt").pixel_values.to(
                device=model.device,
                dtype=model.dtype,
            )
            with torch.inference_mode():
                generated_ids = model.generate(pixel_values, max_length=_OCR_MAX_LENGTH)
            decoded = tokenizer.batch_decode(generated_ids.cpu(), skip_special_tokens=True)
            for orig_idx, raw_text in zip(batch_indices, decoded):
                texts[orig_idx] = post_process(raw_text).strip()

        return texts

    def ocr_candidates(
        self,
        image: Image.Image,
        img_np: np.ndarray,
        origin: tuple[int, int],
        bubble_containers: list[tuple[int, int, int, int]],
        candidates: list[tuple[float, str, tuple[int, int, int, int]]],
        panels: list[tuple[int, int, int, int]] | None = None,
    ) -> list[DetectedBubble]:
        """Run batched manga-ocr and bubble contour extraction for detected text candidates."""
        self.ensure_loaded()
        assert self._ocr is not None
        if not candidates:
            return []

        ox, oy = origin
        img_w, img_h = image.size
        crops: list[Image.Image] = []
        areas: list[int] = []

        for _score, _cls_name, (x1, y1, x2, y2) in candidates:
            ocr_x1, ocr_y1 = max(0, x1 - 4), max(0, y1 - 4)
            ocr_x2, ocr_y2 = min(img_w, x2 + 4), min(img_h, y2 + 4)
            crop = image.crop((ocr_x1, ocr_y1, ocr_x2, ocr_y2))
            crops.append(self._prepare_ocr_crop(crop))
            areas.append(max(1, (x2 - x1) * (y2 - y1)))

        jp_texts = self._run_ocr_batches(crops, areas)
        ocr_items: list[tuple[float, str, tuple[int, int, int, int], str]] = []
        for (score, cls_name, box), jp_text in zip(candidates, jp_texts):
            if not jp_text or not _JP_CHAR_RE.search(jp_text):
                continue
            ocr_items.append((score, cls_name, box, jp_text))

        all_valid_boxes = [item[2] for item in ocr_items]
        bubbles: list[DetectedBubble] = []

        for score, cls_name, (x1, y1, x2, y2), jp_text in ocr_items:
            parent_bubble = _find_parent_bubble((x1, y1, x2, y2), bubble_containers)
            is_free = parent_bubble is None and cls_name == "text_free"

            bg_rgb, fg_rgb = _sample_bubble_colors(img_np[y1:y2, x1:x2])

            polygon: list[tuple[float, float]] | None = None
            cov_box = (x1, y1, x2, y2)
            if not is_free:
                polygon, cov_box = _extract_bubble_contour(
                    img_np,
                    own_box=(x1, y1, x2, y2),
                    all_text_boxes=all_valid_boxes,
                    parent_bubble=parent_bubble,
                    bg_rgb=bg_rgb,
                    origin_x=ox,
                    origin_y=oy,
                )

            bubbles.append(
                DetectedBubble(
                    index=len(bubbles),
                    x=ox + cov_box[0],
                    y=oy + cov_box[1],
                    w=max(1, cov_box[2] - cov_box[0]),
                    h=max(1, cov_box[3] - cov_box[1]),
                    confidence=score,
                    jp_text=jp_text,
                    bg_rgb=bg_rgb,
                    fg_rgb=fg_rgb,
                    is_free_text=is_free,
                    polygon=polygon,
                )
            )

        return sort_bubbles_with_panels(bubbles, panels or [], origin=origin)

    def prepare_spread_pages(
        self,
        image: Image.Image,
        confidence: float = 0.30,
        split_spread: bool = True,
    ) -> tuple[
        np.ndarray,
        list[tuple[int, int, int, int]],
        list[tuple[list[tuple[float, str, tuple[int, int, int, int]]], list[tuple[int, int, int, int]]]],
    ]:
        """Detect text boxes, split 2-page RTL spreads at the center gutter, and detect panels per page."""
        img_np = np.asarray(image)
        img_w = image.size[0]
        bubble_containers, kept_candidates = self._detect_raw_boxes(image, confidence=confidence)
        if not kept_candidates:
            return img_np, bubble_containers, []

        cand_boxes = [c[2] for c in kept_candidates]
        split_x = detect_spread_split(img_np, cand_boxes) if split_spread else None
        if split_x is not None:
            right_cands = [c for c in kept_candidates if ((c[2][0] + c[2][2]) * 0.5) >= split_x]
            left_cands = [c for c in kept_candidates if ((c[2][0] + c[2][2]) * 0.5) < split_x]
            if right_cands and left_cands:
                right_panels = detect_panels(img_np, x_bounds=(split_x, img_w))
                left_panels = detect_panels(img_np, x_bounds=(0, split_x))
                return img_np, bubble_containers, [
                    (right_cands, right_panels),
                    (left_cands, left_panels),
                ]

        panels = detect_panels(img_np)
        return img_np, bubble_containers, [(kept_candidates, panels)]

    def detect_and_ocr(
        self,
        image: Image.Image,
        origin: tuple[int, int],
        confidence: float = 0.30,
        split_spread: bool = True,
        on_page_ready=None,
    ) -> list[DetectedBubble]:
        """Detect speech-bubble text blocks and free-standing text, then run manga-ocr."""
        img_np, bubble_containers, pages = self.prepare_spread_pages(
            image, confidence=confidence, split_spread=split_spread
        )
        bubbles: list[DetectedBubble] = []
        total_pages = len(pages)
        for page_idx, (cands, panels) in enumerate(pages):
            page_bubbles = self.ocr_candidates(
                image,
                img_np,
                origin,
                bubble_containers,
                cands,
                panels=panels,
            )
            bubbles.extend(page_bubbles)
            if on_page_ready is not None:
                on_page_ready(page_idx, total_pages, page_bubbles)
        for idx, b in enumerate(bubbles):
            b.index = idx
        return bubbles
