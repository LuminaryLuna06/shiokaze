"""Local ML pipeline: YOLO speech-bubble segmentation + manga-ocr on Apple MPS."""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from .config import resolve_manga_ocr_path, resolve_yolo_model_paths

# Keep at least one Japanese character (Hiragana, Katakana, Kanji) or full-width punctuation/digits
_JP_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")


@dataclass
class DetectedBubble:
    """One detected speech bubble with OCR text and sampled colors."""

    index: int
    x: int
    y: int
    w: int
    h: int
    confidence: float
    jp_text: str
    bg_rgb: tuple[int, int, int]
    fg_rgb: tuple[int, int, int]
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


def _shrink_polygon(
    points: np.ndarray,
    origin_x: int,
    origin_y: int,
    inset_ratio: float = 0.04,
    max_points: int = 36,
) -> list[tuple[float, float]] | None:
    """Simplify and slightly inset a YOLO mask polygon so original ink borders remain visible."""
    if points is None or len(points) < 3:
        return None
    if len(points) > max_points:
        step = max(1, len(points) // max_points)
        points = points[::step]
    center = points.mean(axis=0)
    shrunk = center + (points - center) * (1.0 - inset_ratio)
    # Offset into screen coordinates
    return [(float(px + origin_x), float(py + origin_y)) for px, py in shrunk]


def _sample_bubble_colors(crop_rgb: np.ndarray) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Sample interior median background color and matching high-contrast ink color."""
    h, w = crop_rgb.shape[:2]
    y0, y1 = int(h * 0.15), max(int(h * 0.85), int(h * 0.15) + 1)
    x0, x1 = int(w * 0.15), max(int(w * 0.85), int(w * 0.15) + 1)
    inner = crop_rgb[y0:y1, x0:x1].reshape(-1, 3)
    if len(inner) == 0:
        return (255, 255, 255), (20, 20, 20)
    med = np.median(inner, axis=0)
    r, g, b = int(med[0]), int(med[1]), int(med[2])
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    if luma >= 135:
        return (r, g, b), (20, 20, 20)
    return (r, g, b), (245, 245, 245)


def _sort_manga_rtl(bubbles: list[DetectedBubble]) -> list[DetectedBubble]:
    """Order bubbles roughly right-to-left within horizontal rows, top-to-bottom."""
    if not bubbles:
        return bubbles
    sorted_y = sorted(bubbles, key=lambda b: b.y)
    rows: list[list[DetectedBubble]] = []
    for b in sorted_y:
        placed = False
        for row in rows:
            ref = row[0]
            # Same row if vertical centers are close relative to bubble height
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
    """Thread-safe lazy loader for YOLO speech-bubble detection and manga-ocr."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._device = _best_device()
        self._yolo = None
        self._ocr = None

    @property
    def device(self) -> str:
        return self._device

    def ensure_loaded(self) -> None:
        """Load YOLO and manga-ocr onto the best available device (MPS on Apple Silicon)."""
        with self._lock:
            if self._yolo is None:
                from ultralytics import YOLO

                model_paths = resolve_yolo_model_paths()
                self._yolo = YOLO(str(model_paths[0]))
            if self._ocr is None:
                from manga_ocr import MangaOcr

                ocr_path = resolve_manga_ocr_path()
                self._ocr = MangaOcr(pretrained_model_name_or_path=ocr_path)

    def detect_and_ocr(
        self,
        image: Image.Image,
        origin: tuple[int, int],
        confidence: float = 0.35,
    ) -> list[DetectedBubble]:
        """Detect speech bubbles in `image` and run manga-ocr on each Japanese bubble."""
        self.ensure_loaded()
        assert self._yolo is not None and self._ocr is not None

        ox, oy = origin
        img_w, img_h = image.size
        img_np = np.asarray(image)

        results = self._yolo.predict(
            source=img_np,
            conf=confidence,
            device=self._device,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        xyxy_list = res.boxes.xyxy.cpu().numpy()
        conf_list = res.boxes.conf.cpu().numpy()
        polys = res.masks.xy if res.masks is not None else [None] * len(xyxy_list)

        # Sort by descending confidence to deduplicate overlapping detections cleanly
        candidates = sorted(
            zip(xyxy_list, conf_list, polys),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        kept_boxes: list[tuple[int, int, int, int]] = []
        bubbles: list[DetectedBubble] = []

        for box, conf, poly in candidates:
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_w, x2), min(img_h, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 22 or bh < 22:
                continue
            if bw > img_w * 0.85 and bh > img_h * 0.85:
                continue
            if any(_iou((x1, y1, x2, y2), existing) > 0.55 for existing in kept_boxes):
                continue

            kept_boxes.append((x1, y1, x2, y2))

            crop = image.crop((x1, y1, x2, y2))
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

            bg_rgb, fg_rgb = _sample_bubble_colors(img_np[y1:y2, x1:x2])
            screen_poly = _shrink_polygon(poly, ox, oy) if poly is not None else None

            bubbles.append(
                DetectedBubble(
                    index=len(bubbles),
                    x=ox + x1,
                    y=oy + y1,
                    w=bw,
                    h=bh,
                    confidence=float(conf),
                    jp_text=jp_text,
                    bg_rgb=bg_rgb,
                    fg_rgb=fg_rgb,
                    polygon=screen_poly,
                )
            )

        return _sort_manga_rtl(bubbles)
