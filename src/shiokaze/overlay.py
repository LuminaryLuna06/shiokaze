"""Transparent, click-through macOS overlay that renders English translations inside manga bubbles."""

from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QFontDatabase,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPolygonF,
)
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
    polygon: list[tuple[float, float]] | None = None  # screen-space polygon points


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


def _hyphenate_long_words(fm: QFontMetricsF, text: str, max_w: float) -> str:
    """Only break a single word that exceeds `max_w` using an explicit hyphen (`abc-\\nxyz`)."""
    lines_out: list[str] = []
    for raw_line in text.splitlines():
        words_out: list[str] = []
        for word in raw_line.split(" "):
            if not word or fm.horizontalAdvance(word) <= max_w or len(word) < 4:
                words_out.append(word)
                continue
            # Split long word into hyphenated chunks that each fit within max_w
            chunks: list[str] = []
            rest = word
            while rest and fm.horizontalAdvance(rest) > max_w and len(rest) >= 4:
                cut = len(rest) // 2
                # Find the longest prefix + "-" that still fits inside max_w
                best_cut = 2
                for k in range(2, len(rest) - 1):
                    if fm.horizontalAdvance(rest[:k] + "-") <= max_w:
                        best_cut = k
                    else:
                        break
                cut = max(2, min(best_cut, len(rest) - 2))
                chunks.append(rest[:cut] + "-")
                rest = rest[cut:]
            if rest:
                chunks.append(rest)
            words_out.append("\n".join(chunks))
        lines_out.append(" ".join(words_out))
    return "\n".join(lines_out)


class BubbleOverlay(QWidget):
    """Click-through transparent overlay positioned over the primary display."""

    def __init__(
        self,
        screen,
        font_family: str = "Arial",
        min_font_size: int = 6,
        max_font_size: int = 28,
        hide_on_hover: bool = True,
    ):
        super().__init__()
        self.screen_ = screen
        self.font_family = font_family
        self.min_font_size = min_font_size
        self.max_font_size = max_font_size
        self.hide_on_hover = hide_on_hover
        self.items: list[BubbleOverlayItem] = []
        self.hidden_by_user = False
        self._hovered_indices: set[int] = set()
        self._cached_paths: list[tuple[int, BubbleOverlayItem, QPainterPath]] = []
        self._layout_cache: dict[tuple, tuple[QRectF, QFont, int, str]] = {}

        self._hover_timer = QTimer(self)
        self._hover_timer.setInterval(45)
        self._hover_timer.timeout.connect(self._check_hover)

        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
            | Qt.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        if hasattr(Qt, "WA_MacAlwaysShowToolWindow"):
            self.setAttribute(Qt.WA_MacAlwaysShowToolWindow, True)
        self.setGeometry(screen.geometry())

    def showEvent(self, event) -> None:
        super().showEvent(event)
        hide_from_capture(self, True)
        configure_overlay_window(self)
        self._sync_hover_timer()

    def _rebuild_cached_paths(self) -> None:
        geo = self.screen_.geometry()
        ox, oy = geo.x(), geo.y()
        self._cached_paths = [
            (idx, item, self._build_bubble_path(item, ox, oy))
            for idx, item in enumerate(self.items)
            if item.text.strip()
        ]

    def _sync_hover_timer(self) -> None:
        should_run = (
            self.hide_on_hover
            and not self.hidden_by_user
            and bool(self._cached_paths)
            and self.isVisible()
        )
        if should_run:
            if not self._hover_timer.isActive():
                self._hover_timer.start()
        elif self._hover_timer.isActive():
            self._hover_timer.stop()

    def _update_hover_for_global_pos(self, global_pos: QPoint) -> bool:
        if not self.hide_on_hover or self.hidden_by_user or not self._cached_paths:
            if self._hovered_indices:
                self._hovered_indices.clear()
                self.update()
                return True
            return False

        geo = self.screen_.geometry()
        local_pt = QPointF(global_pos.x() - geo.x(), global_pos.y() - geo.y())
        new_hovered = {
            idx for idx, _item, path in self._cached_paths if path.contains(local_pt)
        }
        if new_hovered != self._hovered_indices:
            self._hovered_indices = new_hovered
            self.update()
            return True
        return False

    def _check_hover(self) -> None:
        self._update_hover_for_global_pos(QCursor.pos())

    def set_hide_on_hover(self, enabled: bool) -> None:
        self.hide_on_hover = enabled
        if not enabled and self._hovered_indices:
            self._hovered_indices.clear()
            self.update()
        self._sync_hover_timer()
        if enabled:
            self._check_hover()

    def _layout_cache_key(self, item: BubbleOverlayItem, ox: int, oy: int) -> tuple:
        """Build a hashable cache key for an item's text-box and font-fit inputs."""
        polygon_key = (
            tuple((float(px), float(py)) for px, py in item.polygon)
            if item.polygon
            else None
        )
        return (
            item.x,
            item.y,
            item.w,
            item.h,
            polygon_key,
            item.text,
            self.font_family,
            self.min_font_size,
            self.max_font_size,
            ox,
            oy,
            self.width(),
            self.height(),
            self.devicePixelRatioF(),
        )

    def _prune_layout_cache(self) -> None:
        """Drop layout cache entries that no longer match any active item."""
        if not self._layout_cache:
            return
        geo = self.screen_.geometry()
        ox, oy = geo.x(), geo.y()
        active_keys = {
            self._layout_cache_key(item, ox, oy)
            for _idx, item, _path in self._cached_paths
        }
        self._layout_cache = {
            key: value
            for key, value in self._layout_cache.items()
            if key in active_keys
        }

    def set_items(self, items: list[BubbleOverlayItem]) -> None:
        if not items:
            self.clear_items()
            return
        self.items = items
        self._hovered_indices.clear()
        self._rebuild_cached_paths()
        self._prune_layout_cache()
        if not self.hidden_by_user and not self.isVisible():
            self.show()
            hide_from_capture(self, True)
            configure_overlay_window(self)
        self._sync_hover_timer()
        self._check_hover()
        self.update()

    def clear_items(self) -> None:
        self.items = []
        self._cached_paths = []
        self._layout_cache.clear()
        self._hovered_indices.clear()
        self._sync_hover_timer()
        self.update()
        self.hide()

    def set_suppressed(self, suppressed: bool) -> None:
        self.hidden_by_user = suppressed
        if suppressed:
            self._hovered_indices.clear()
            self.hide()
        elif self.items:
            self.show()
            hide_from_capture(self, True)
            configure_overlay_window(self)
            self._check_hover()
        self._sync_hover_timer()
        self.update()

    @staticmethod
    def _build_bubble_path(item: BubbleOverlayItem, ox: int, oy: int) -> QPainterPath:
        """Build the exact opaque fill path for a speech bubble or text block."""
        path = QPainterPath()
        if item.polygon and len(item.polygon) >= 3:
            poly = QPolygonF([QPointF(px - ox, py - oy) for px, py in item.polygon])
            path.addPolygon(poly)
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
        """Find the largest usable text rectangle inside `path`."""
        if item is not None and not item.polygon:
            rect = QRectF(item.x - ox, item.y - oy, item.w, item.h)
            pad_x = max(2.0, rect.width() * 0.04)
            pad_y = max(2.0, rect.height() * 0.04)
            return rect.adjusted(pad_x, pad_y, -pad_x, -pad_y)

        br = path.boundingRect()
        if br.width() < 16 or br.height() < 16:
            return br

        best_rect: QRectF | None = None
        best_area = 0.0

        for frac in (0.30, 0.40, 0.50, 0.60, 0.70):
            y = br.top() + br.height() * frac
            runs: list[tuple[float, float]] = []
            run_start: float | None = None
            prev_x = br.left()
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

            for wf in (0.94, 0.86, 0.78, 0.70):
                for hf in (0.92, 0.82, 0.72, 0.62):
                    rw = max(14.0, chord_w * wf)
                    rh = max(14.0, chord_h * hf)
                    cand = QRectF(cx - rw * 0.5, cy - rh * 0.5, rw, rh)
                    if cls._bounds_inside_path(cand, path):
                        area = rw * rh
                        if area > best_area:
                            best_area = area
                            best_rect = cand

        if best_rect is not None:
            return best_rect

        safe_w = max(16.0, br.width() * 0.75)
        safe_h = max(16.0, br.height() * 0.75)
        c = br.center()
        return QRectF(c.x() - safe_w * 0.5, c.y() - safe_h * 0.5, safe_w, safe_h)

    def _fit_font(
        self,
        painter: QPainter,
        text: str,
        box: QRectF,
        path: QPainterPath | None = None,
    ) -> tuple[QFont, int, str]:
        """Find largest pixel-sized font fitting inside `box` and `path`, hyphenating only if needed."""
        low = max(6, self.min_font_size)
        bubble_scale_cap = max(
            12, int(round(math.sqrt(max(1.0, box.width() * box.height())) * 0.21))
        )
        high = max(low, min(self.max_font_size, bubble_scale_cap))
        best_flags = Qt.AlignCenter | Qt.TextWordWrap

        # Pass A: Normal whole-word wrapping down to `low` (prefer never breaking words)
        for sz in range(high, low - 1, -1):
            candidate = QFont(self.font_family)
            candidate.setPixelSize(sz)
            candidate.setWeight(QFont.Weight.Medium)
            painter.setFont(candidate)
            fm = QFontMetricsF(candidate)
            # Check single-word widths too so Qt doesn't silently clip a long word horizontally
            words_ok = all(
                fm.horizontalAdvance(w) <= box.width() - 2 for w in text.split()
            )
            if not words_ok:
                continue
            bounds = painter.boundingRect(box, best_flags, text)
            fits_box = (
                bounds.width() <= box.width() - 2
                and bounds.height() <= box.height() - 2
            )
            fits_path = path is None or self._bounds_inside_path(bounds, path)
            if fits_box and fits_path:
                return candidate, best_flags, text

        # Pass B: Try smaller readable sizes (8..6px) with explicit hyphenation (`abc-\nxyz`) if needed
        for sz in range(max(low, 11), 5, -1):
            candidate = QFont(self.font_family)
            candidate.setPixelSize(sz)
            candidate.setWeight(QFont.Weight.Medium)
            painter.setFont(candidate)
            fm = QFontMetricsF(candidate)
            wrapped = _hyphenate_long_words(fm, text, max(12.0, box.width() - 3))
            bounds = painter.boundingRect(box, best_flags, wrapped)
            fits_box = bounds.width() <= box.width() and bounds.height() <= box.height()
            fits_path = path is None or self._bounds_inside_path(bounds, path)
            if fits_box and fits_path:
                return candidate, best_flags, wrapped

        fallback = QFont(self.font_family)
        fallback.setPixelSize(max(6, low))
        fallback.setWeight(QFont.Weight.Medium)
        fm = QFontMetricsF(fallback)
        return (
            fallback,
            best_flags,
            _hyphenate_long_words(fm, text, max(12.0, box.width() - 3)),
        )

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        try:
            painter.setCompositionMode(QPainter.CompositionMode_Clear)
            painter.fillRect(self.rect(), Qt.transparent)

            if self.hidden_by_user or not self.items:
                return

            painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setRenderHint(QPainter.TextAntialiasing, True)

            geo = self.screen_.geometry()
            ox, oy = geo.x(), geo.y()
            if not self._cached_paths:
                self._rebuild_cached_paths()

            visible: list[tuple[BubbleOverlayItem, QPainterPath]] = []

            # Pass 1: Paint all opaque fill plates first so adjacent blocks never erase another's text
            for idx, item, path in self._cached_paths:
                if idx in self._hovered_indices:
                    continue
                visible.append((item, path))
                painter.setPen(Qt.NoPen)
                alpha = 242 if item.is_free_text else 255
                painter.setBrush(QColor(*item.bg_rgb, alpha))
                painter.drawPath(path)

            # Pass 2: Render fitted English text strictly inside each visible block's interior path
            for item, path in visible:
                cache_key = self._layout_cache_key(item, ox, oy)
                cached = self._layout_cache.get(cache_key)
                if cached is not None:
                    text_box, font, flags, fitted_text = cached
                else:
                    text_box = self._inscribed_box(path, item=item, ox=ox, oy=oy)
                    font, flags, fitted_text = self._fit_font(
                        painter,
                        item.text,
                        text_box,
                        path=path if item.polygon else None,
                    )
                    self._layout_cache[cache_key] = (text_box, font, flags, fitted_text)
                painter.setFont(font)
                painter.setPen(QColor(*item.fg_rgb, 255))
                painter.drawText(text_box, flags, fitted_text)
        finally:
            painter.end()
