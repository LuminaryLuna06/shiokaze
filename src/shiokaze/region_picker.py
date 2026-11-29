"""Full-screen region selection overlay for Shiokaze."""
from __future__ import annotations

from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QWidget

from .macos_window import configure_overlay_window, hide_from_capture


class RegionPicker(QWidget):
    """Let the user drag a capture rectangle or press F for full screen."""

    picked = Signal(object)  # list[int] [left, top, width, height] or None for full screen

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
            self.picked.emit([
                int(geo.x() + rect.x()),
                int(geo.y() + rect.y()),
                int(rect.width()),
                int(rect.height()),
            ])

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            self.hide()
        elif event.key() == Qt.Key_F:
            self.hide()
            self.picked.emit(None)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(0, 0, self.width(), self.height(), QColor(10, 14, 24, 115))
        sel = self._selection()
        if sel.isValid() and not sel.isNull():
            painter.setCompositionMode(QPainter.CompositionMode_Clear)
            painter.fillRect(sel, Qt.transparent)
            painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
            painter.setPen(QColor(90, 185, 255))
            painter.drawRect(sel)
        else:
            painter.setPen(QColor(235, 245, 255))
            painter.setFont(QFont("Arial", 15, QFont.Weight.Bold))
            painter.drawText(
                QRect(0, 0, self.width(), 90),
                Qt.AlignCenter,
                "Drag a manga reading region  •  Press F for Full Screen  •  Esc to Cancel",
            )
