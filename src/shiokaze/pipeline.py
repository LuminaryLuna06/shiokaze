"""Local ML pipeline: Koharu-style text-block & bubble detection (RT-DETR-v2) + manga-ocr on MPS."""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass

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


def _is_oval_bubble(crop_rgb: np.ndarray, bg_rgb: tuple[int, int, int]) -> bool:
    """True if at least two corners differ strongly from `bg_rgb` (oval/curved speech bubble)."""
    h, w = crop_rgb.shape[:2]
    if h < 20 or w < 20:
        return False
    ch, cw = max(3, h // 8), max(3, w // 8)
    bg = np.array(bg_rgb, dtype=float)
    patches = (
        crop_rgb[:ch, :cw],
        crop_rgb[:ch, -cw:],
        crop_rgb[-ch:, :cw],
        crop_rgb[-ch:, -cw:],
    )
    dark_corners = sum(
        float(np.linalg.norm(np.median(p.reshape(-1, 3), axis=0) - bg)) > 45.0
        for p in patches
    )
    return dark_corners >= 2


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

        # Sort descending by confidence so deduplication keeps the cleanest prediction
        text_candidates.sort(key=lambda item: item[0], reverse=True)

        kept_boxes: list[tuple[int, int, int, int]] = []
        bubbles: list[DetectedBubble] = []

        for score, cls_name, (x1, y1, x2, y2) in text_candidates:
            if any(
                _iou((x1, y1, x2, y2), existing) > 0.40
                or _overlap_ratio_min((x1, y1, x2, y2), existing) > 0.72
                for existing in kept_boxes
            ):
                continue

            kept_boxes.append((x1, y1, x2, y2))

            # Slightly pad OCR crop so edge strokes/punctuation aren't clipped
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

            parent_bubble = _find_parent_bubble((x1, y1, x2, y2), bubble_containers)
            is_free = parent_bubble is None and cls_name == "text_free"

            # Cover plate: pad by 2px to cover glyph edges cleanly, clamped inside parent bubble border if present
            cov_x1, cov_y1 = max(0, x1 - 2), max(0, y1 - 2)
            cov_x2, cov_y2 = min(img_w, x2 + 2), min(img_h, y2 + 2)
            if parent_bubble is not None:
                bx1, by1, bx2, by2 = parent_bubble
                # Clamp cover inside parent bubble inset by 4px so it never bleeds past the black outline
                if bx2 - bx1 > 20:
                    cov_x1 = max(cov_x1, bx1 + 4)
                    cov_x2 = min(cov_x2, bx2 - 4)
                if by2 - by1 > 20:
                    cov_y1 = max(cov_y1, by1 + 4)
                    cov_y2 = min(cov_y2, by2 - 4)

            if cov_x2 <= cov_x1 + 8 or cov_y2 <= cov_y1 + 8:
                cov_x1, cov_y1, cov_x2, cov_y2 = x1, y1, x2, y2

            crop_cov = img_np[cov_y1:cov_y2, cov_x1:cov_x2]
            bg_rgb, fg_rgb = _sample_bubble_colors(crop_cov)
            is_oval = (not is_free) and _is_oval_bubble(crop_cov, bg_rgb)

            bubbles.append(
                DetectedBubble(
                    index=len(bubbles),
                    x=ox + cov_x1,
                    y=oy + cov_y1,
                    w=cov_x2 - cov_x1,
                    h=cov_y2 - cov_y1,
                    confidence=score,
                    jp_text=jp_text,
                    bg_rgb=bg_rgb,
                    fg_rgb=fg_rgb,
                    is_free_text=is_free,
                    is_oval=is_oval,
                )
            )

        return _sort_manga_rtl(bubbles)
