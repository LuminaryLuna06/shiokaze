"""Transparent, click-through macOS overlay that renders English translations inside manga bubbles."""
from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPainterPath, QPolygonF
from PySide6.QtWidgets import QWidget

from .config import resolve_comic_font_paths
from .macos_window import configure_overlay_window, hide_from_capture


@dataclass
class BubbleOverlayItem:
    """One translated speech bubble positioned in screen logical coordinates."""

    x: int
    y: int
    w: int
    h: int
    bg_rgb: tuple[int, int, int]
    fg_rgb: tuple[int, int, int]
    text: str
    jp_text: str = ""
    is_free_text: bool = False
    is_oval: bool = False
    polygon: list[tuple[float, float]] | None = None  # optional screen-space polygon points


def load_preferred_font_family(fallback: str = "Arial") -> str:
    """Register bundled clean fonts (preferring Roboto for crisp compact manga typesetting)."""
    for font_path in resolve_comic_font_paths():
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        if font_id >= 0:
            families = QFontDatabase.applicationFontFamilies(font_id)
            if families and "roboto" in font_path.name.lower():
                return families[0]
    for font_path in resolve_comic_font_paths():
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        if font_id >= 0:
            families = QFontDatabase.applicationFontFamilies(font_id)
            if families:
                return families[0]
    return fallback


class BubbleOverlay(QWidget):
    """Click-through transparent overlay positioned over the primary display."""

    def __init__(self, screen, font_family: str = "Arial", min_font_size: int = 6, max_font_size: int = 28):
        super().__init__()
        self.screen_ = screen
        self.font_family = font_family
        self.min_font_size = min_font_size
        self.max_font_size = max_font_size
        self.items: list[BubbleOverlayItem] = []
        self.hidden_by_user = False

        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setGeometry(screen.geometry())

    def showEvent(self, event) -> None:
        super().showEvent(event)
        hide_from_capture(self, True)
        configure_overlay_window(self)

    def set_items(self, items: list[BubbleOverlayItem]) -> None:
        self.items = items
        if items and not self.hidden_by_user:
            self.show()
            hide_from_capture(self, True)
            configure_overlay_window(self)
        self.update()

    def clear_items(self) -> None:
        self.items = []
        self.update()

    def set_suppressed(self, suppressed: bool) -> None:
        self.hidden_by_user = suppressed
        if suppressed:
            self.hide()
        elif self.items:
            self.show()
            hide_from_capture(self, True)
            configure_overlay_window(self)
        self.update()

    @staticmethod
    def _build_bubble_path(item: BubbleOverlayItem, ox: int, oy: int) -> QPainterPath:
        """Build the exact opaque fill path for a speech bubble or text block."""
        path = QPainterPath()
        if item.polygon and len(item.polygon) >= 3:
            poly = QPolygonF([QPointF(px - ox, py - oy) for px, py in item.polygon])
            path.addPolygon(poly)
        elif item.is_oval:
            rect = QRectF(item.x - ox, item.y - oy, item.w, item.h)
            path.addEllipse(rect)
        else:
            rect = QRectF(item.x - ox, item.y - oy, item.w, item.h)
            radius = min(8.0, rect.width() * 0.14, rect.height() * 0.14)
            path.addRoundedRect(rect, radius, radius)
        return path

    @staticmethod
    def _bounds_inside_path(bounds: QRectF, path: QPainterPath) -> bool:
        """True if all corners and edge midpoints of `bounds` lie inside the bubble fill `path`."""
        cx, cy = bounds.center().x(), bounds.center().y()
        points = (
            bounds.topLeft(),
            bounds.topRight(),
            bounds.bottomLeft(),
            bounds.bottomRight(),
            QPointF(cx, bounds.top()),
            QPointF(cx, bounds.bottom()),
            QPointF(bounds.left(), cy),
            QPointF(bounds.right(), cy),
        )
        return all(path.contains(pt) for pt in points)

    @classmethod
    def _inscribed_box(
        cls,
        path: QPainterPath,
        item: BubbleOverlayItem | None = None,
        ox: int = 0,
        oy: int = 0,
    ) -> QRectF:
        """Return usable text rect (tight text-block rect when no polygon, inscribed core for polygons)."""
        if item is not None and not item.polygon:
            rect = QRectF(item.x - ox, item.y - oy, item.w, item.h)
            if item.is_oval:
                safe_w = max(14.0, rect.width() * 0.74)
                safe_h = max(14.0, rect.height() * 0.74)
                c = rect.center()
                return QRectF(c.x() - safe_w * 0.5, c.y() - safe_h * 0.5, safe_w, safe_h)
            pad_x = max(3.0, rect.width() * 0.05)
            pad_y = max(3.0, rect.height() * 0.05)
            return rect.adjusted(pad_x, pad_y, -pad_x, -pad_y)

        br = path.boundingRect()
        if br.width() < 16 or br.height() < 16:
            return br

        best_rect: QRectF | None = None
        best_area = 0.0

        # Probe horizontal chords across the bubble and vertical spans through each chord midpoint
        for frac in (0.35, 0.42, 0.50, 0.58, 0.65):
            y = br.top() + br.height() * frac
            # Find longest contiguous inside segment along scanline y
            runs: list[tuple[float, float]] = []
            run_start: float | None = None
            for i in range(1, 28):
                x = br.left() + br.width() * (i / 28.0)
                if path.contains(QPointF(x, y)):
                    if run_start is None:
                        run_start = x
                else:
                    if run_start is not None:
                        runs.append((run_start, prev_x))
                        run_start = None
                prev_x = x
            if run_start is not None:
                runs.append((run_start, br.left() + br.width() * (27 / 28.0)))

            if not runs:
                continue
            seg_l, seg_r = max(runs, key=lambda r: r[1] - r[0])
            chord_w = seg_r - seg_l
            if chord_w < 12:
                continue
            cx = (seg_l + seg_r) * 0.5

            # Measure vertical chord through cx containing y
            y_top, y_bot = y, y
            for j in range(1, 28):
                cand_y = y - br.height() * (j / 28.0)
                if path.contains(QPointF(cx, cand_y)):
                    y_top = cand_y
                else:
                    break
            for j in range(1, 28):
                cand_y = y + br.height() * (j / 28.0)
                if path.contains(QPointF(cx, cand_y)):
                    y_bot = cand_y
                else:
                    break
            chord_h = max(12.0, y_bot - y_top)
            cy = (y_top + y_bot) * 0.5

            # Test candidate inscribed rectangles centered at (cx, cy) and pick largest inside path
            for wf in (0.90, 0.82, 0.74, 0.66):
                for hf in (0.88, 0.78, 0.70, 0.60):
                    rw = max(16.0, chord_w * wf)
                    rh = max(16.0, chord_h * hf)
                    cand = QRectF(cx - rw * 0.5, cy - rh * 0.5, rw, rh)
                    if cls._bounds_inside_path(cand, path):
                        area = rw * rh
                        if area > best_area:
                            best_area = area
                            best_rect = cand

        if best_rect is not None:
            return best_rect

        # Fallback centered core if polygon is extremely narrow/irregular
        safe_w = max(16.0, br.width() * 0.60)
        safe_h = max(16.0, br.height() * 0.60)
        c = br.center()
        return QRectF(c.x() - safe_w * 0.5, c.y() - safe_h * 0.5, safe_w, safe_h)

    def _fit_font(
        self,
        painter: QPainter,
        text: str,
        box: QRectF,
        path: QPainterPath | None = None,
    ) -> tuple[QFont, int]:
        """Find the largest font size (scaled to bubble area) that fits without wrapping quirks.

        Qt word-wrapping is non-monotonic (a larger font can wrap onto an extra line and become
        narrower than a smaller font), so we scan top-down instead of binary searching.
        """
        low = max(5, self.min_font_size)
        bubble_scale_cap = max(12, int(round(math.sqrt(max(1.0, box.width() * box.height())) * 0.20)))
        high = max(low, min(self.max_font_size, bubble_scale_cap))
        best_flags = Qt.AlignCenter | Qt.TextWordWrap

        for sz in range(high, 5, -1):
            candidate = QFont(self.font_family)
            candidate.setPixelSize(sz)
            candidate.setWeight(QFont.Weight.Medium)
            painter.setFont(candidate)
            bounds = painter.boundingRect(box, best_flags, text)
            fits_box = bounds.width() <= box.width() - 2 and bounds.height() <= box.height() - 2
            fits_path = path is None or self._bounds_inside_path(bounds, path)
            if fits_box and fits_path:
                return candidate, best_flags

        fallback = QFont(self.font_family)
        fallback.setPixelSize(7)
        return fallback, Qt.AlignCenter | Qt.TextWordWrap | Qt.TextWrapAnywhere

    def paintEvent(self, _event) -> None:
        if self.hidden_by_user or not self.items:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.TextAntialiasing, True)

        geo = self.screen_.geometry()
        ox, oy = geo.x(), geo.y()

        prepared: list[tuple[BubbleOverlayItem, QPainterPath]] = []

        # Pass 1: Paint all opaque fill plates first so adjacent blocks never erase another's text
        for item in self.items:
            if not item.text.strip():
                continue
            path = self._build_bubble_path(item, ox, oy)
            prepared.append((item, path))
            painter.setPen(Qt.NoPen)
            alpha = 242 if item.is_free_text else 255
            painter.setBrush(QColor(*item.bg_rgb, alpha))
            painter.drawPath(path)

        # Pass 2: Render fitted English text strictly inside each block's interior path
        for item, path in prepared:
            text_box = self._inscribed_box(path, item=item, ox=ox, oy=oy)
            font, flags = self._fit_font(
                painter,
                item.text,
                text_box,
                path=path if item.polygon else None,
            )
            painter.setFont(font)
            painter.setPen(QColor(*item.fg_rgb, 255))
            painter.drawText(text_box, flags, item.text)
