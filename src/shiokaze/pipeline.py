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


def _overlap_ratio_min(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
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


def _sample_bubble_colors(crop_rgb: np.ndarray) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Sample dominant background color inside a text block and matching high-contrast ink color."""
    if crop_rgb.size == 0:
        return (255, 255, 255), (20, 20, 20)
    flat = crop_rgb.reshape(-1, 3)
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

    bg = np.array(bg_rgb, dtype=np.int16)
    diff = np.linalg.norm(roi.astype(np.int16) - bg, axis=2)
    bg_mask = (diff < 46).astype(np.uint8)

    num_labels, labels = cv2.connectedComponents(bg_mask)
    lt_x1, lt_y1 = tx1 - rx1, ty1 - ry1
    lt_x2, lt_y2 = tx2 - rx1, ty2 - ry1
    sub_labels = labels[lt_y1:lt_y2, lt_x1:lt_x2]
    valid = sub_labels[sub_labels > 0]
    if valid.size == 0:
        return None, own_box

    vals, counts = np.unique(valid, return_counts=True)
    best_lbl = int(vals[np.argmax(counts)])
    comp = (labels == best_lbl).astype(np.uint8) * 255

    # Fill internal Japanese text glyphs inside the bubble interior
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, own_box
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, contours, -1, 255, thickness=-1)

    # Guard against open borders (broken outline leaking into page margin): keep within clip box
    clip = np.zeros_like(comp)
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
    clip[cy1:cy2, cx1:cx2] = 255
    part = cv2.bitwise_and(filled, clip)

    # Ensure all of own_box's interior text area stays covered even if a line slightly crossed bg threshold
    own_mask = np.zeros_like(part)
    own_mask[lt_y1:lt_y2, lt_x1:lt_x2] = 255
    # Only include own_mask pixels where the bubble interior or text resides (keep border-safe)
    part = cv2.bitwise_or(part, cv2.bitwise_and(own_mask, filled))

    # Voronoi partition when multiple text blocks share the same ROI (e.g. conjoined bubbles)
    others = [
        b for b in all_text_boxes
        if b != own_box and not (b[2] <= rx1 or b[0] >= rx2 or b[3] <= ry1 or b[1] >= ry2)
    ]
    if others:
        rh, rw = part.shape
        yy, xx = np.mgrid[ry1:ry2, rx1:rx2]
        own_dx = np.maximum(0, np.maximum(tx1 - xx, xx - tx2))
        own_dy = np.maximum(0, np.maximum(ty1 - yy, yy - ty2))
        own_d2 = own_dx * own_dx + own_dy * own_dy
        voronoi = np.ones((rh, rw), dtype=bool)
        for ox1, oy1, ox2, oy2 in others:
            odx = np.maximum(0, np.maximum(ox1 - xx, xx - ox2))
            ody = np.maximum(0, np.maximum(oy1 - yy, yy - oy2))
            od2 = odx * odx + ody * ody
            voronoi &= (own_d2 <= od2)
        part = np.where(voronoi, part, 0).astype(np.uint8)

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
    screen_poly = [(float(px + rx1 + origin_x), float(py + ry1 + origin_y)) for px, py in pts_local]
    return screen_poly, (rx1 + bx, ry1 + by, rx1 + bx + bw, ry1 + by + bh)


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
                self._detector = RTDetrV2ForObjectDetection.from_pretrained(model_id).to(self._device).eval()
            if self._ocr is None:
                from manga_ocr import MangaOcr

                ocr_path = resolve_manga_ocr_path()
                self._ocr = MangaOcr(pretrained_model_name_or_path=ocr_path)

    def detect_and_ocr(
        self,
        image: Image.Image,
        origin: tuple[int, int],
        confidence: float = 0.30,
    ) -> list[DetectedBubble]:
        """Detect speech-bubble text blocks and free-standing text, then run manga-ocr."""
        self.ensure_loaded()
        assert self._processor is not None and self._detector is not None and self._ocr is not None

        ox, oy = origin
        img_w, img_h = image.size
        img_np = np.asarray(image)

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

        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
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
                text_candidates.append((float(score.item()), cls_name, (x1, y1, x2, y2)))

        text_candidates.sort(key=lambda item: item[0], reverse=True)

        kept_boxes: list[tuple[int, int, int, int]] = []
        ocr_items: list[tuple[float, str, tuple[int, int, int, int], str]] = []

        for score, cls_name, (x1, y1, x2, y2) in text_candidates:
            if any(
                _iou((x1, y1, x2, y2), existing) > 0.40
                or _overlap_ratio_min((x1, y1, x2, y2), existing) > 0.72
                for existing in kept_boxes
            ):
                continue

            kept_boxes.append((x1, y1, x2, y2))

            ocr_x1, ocr_y1 = max(0, x1 - 4), max(0, y1 - 4)
            ocr_x2, ocr_y2 = min(img_w, x2 + 4), min(img_h, y2 + 4)
            crop = image.crop((ocr_x1, ocr_y1, ocr_x2, ocr_y2))
            min_side = min(crop.size)
            if min_side < 96:
                scale = 96.0 / max(1, min_side)
                crop_for_ocr = crop.resize(
                    (max(1, int(crop.width * scale)), max(1, int(crop.height * scale))),
                    Image.Resampling.LANCZOS,
                )
            else:
                crop_for_ocr = crop

            jp_text = (self._ocr(crop_for_ocr) or "").strip()
            if not jp_text or not _JP_CHAR_RE.search(jp_text):
                continue

            ocr_items.append((score, cls_name, (x1, y1, x2, y2), jp_text))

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

        return _sort_manga_rtl(bubbles)
