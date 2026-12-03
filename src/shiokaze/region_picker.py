"""Full-screen region selection overlay for Shiokaze."""

from __future__ import annotations

from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QWidget

from .macos_window import configure_overlay_window, hide_from_capture


class RegionPicker(QWidget):
    """Let the user drag a capture rectangle or press F for full screen."""

    picked = Signal(
        object
    )  # list[int] [left, top, width, height] or None for full screen

    MIN_SIZE = 40

    def __init__(self, screen):
        super().__init__()
        self.screen_ = screen
        self.start = None
        self.end = None

        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setCursor(Qt.CrossCursor)
        self.setGeometry(screen.geometry())

    def begin(self) -> None:
        self.start = None
        self.end = None
        self.show()
        hide_from_capture(self, True)
        configure_overlay_window(self)
        self.raise_()
        self.activateWindow()
        self.setFocus()

    def _selection(self) -> QRect:
        if self.start is None or self.end is None:
            return QRect()
        return QRect(self.start, self.end).normalized()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.start = event.position().toPoint()
            self.end = self.start
            self.update()
        else:
            self.hide()

    def mouseMoveEvent(self, event) -> None:
        if self.start is not None:
            self.end = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.LeftButton or self.start is None:
            return
        self.end = event.position().toPoint()
        rect = self._selection()
        self.hide()
        if rect.width() >= self.MIN_SIZE and rect.height() >= self.MIN_SIZE:
            geo = self.screen_.geometry()
            self.picked.emit(
                [
                    int(geo.x() + rect.x()),
                    int(geo.y() + rect.y()),
                    int(rect.width()),
                    int(rect.height()),
                ]
            )

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            self.hide()
        elif event.key() == Qt.Key_F:
            self.hide()
            self.picked.emit(None)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(0, 0, self.width(), self.height(), QColor(15, 23, 42, 105))
        sel = self._selection()
        if sel.isValid() and not sel.isNull():
            painter.setCompositionMode(QPainter.CompositionMode_Clear)
            painter.fillRect(sel, Qt.transparent)
            painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
            pen = painter.pen()
            pen.setColor(QColor(14, 165, 233))
            pen.setWidth(2)
            painter.setPen(pen)
            painter.drawRect(sel)

            dim_text = f"{sel.width()} × {sel.height()}"
            badge = QRect(
                max(8, sel.right() - 92),
                min(self.height() - 34, sel.bottom() + 8),
                92,
                24,
            )
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(255, 255, 255, 235))
            painter.drawRoundedRect(badge, 6, 6)
            painter.setPen(QColor(15, 23, 42))
            painter.setFont(QFont(".AppleSystemUIFont", 11, QFont.Weight.DemiBold))
            painter.drawText(badge, Qt.AlignCenter, dim_text)
        else:
            pill_w = min(560, self.width() - 40)
            pill = QRect((self.width() - pill_w) // 2, 28, pill_w, 42)
            painter.setPen(QColor(226, 234, 242))
            painter.setBrush(QColor(255, 255, 255, 240))
            painter.drawRoundedRect(pill, 12, 12)
            painter.setPen(QColor(15, 23, 42))
            painter.setFont(QFont(".AppleSystemUIFont", 13, QFont.Weight.DemiBold))
            painter.drawText(
                pill,
                Qt.AlignCenter,
                "Drag a reading area  •  F for Full Screen  •  Esc to cancel",
            )
