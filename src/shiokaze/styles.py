"""Qt stylesheet, custom widgets, and tray icon drawing for Shiokaze."""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QComboBox

APP_STYLESHEET: str = """
QWidget {
    background-color: #f7fafd;
    color: #0f172a;
    font-size: 13px;
}
QLabel {
    background-color: transparent;
    color: #0f172a;
}
QLabel#brandTitle {
    font-size: 16px;
    font-weight: 700;
    color: #0f172a;
}
QLabel#brandKanji {
    font-size: 13px;
    font-weight: 500;
    color: #64748b;
}
QLabel#versionPill {
    background-color: #e0f2fe;
    color: #0369a1;
    border: 1px solid #bae6fd;
    border-radius: 9px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}
QLabel#fieldLabel {
    font-size: 12px;
    font-weight: 600;
    color: #475569;
}
QLabel#hintLabel {
    font-size: 11px;
    color: #64748b;
}
QLabel#regionChip {
    background-color: #f1f5f9;
    color: #334155;
    border: 1px solid #e2e8f0;
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 500;
}
QFrame#panelCard {
    background-color: #ffffff;
    border: 1px solid #e2eaf2;
    border-radius: 10px;
}
QFrame#hairline {
    background-color: #e2eaf2;
    border: none;
    max-height: 1px;
    min-height: 1px;
}
QFrame#statusBar {
    background-color: #ffffff;
    border: 1px solid #e2eaf2;
    border-radius: 8px;
}
QLabel#statusDot {
    background-color: #0ea5e9;
    border-radius: 4px;
    min-width: 8px;
    max-width: 8px;
    min-height: 8px;
    max-height: 8px;
}
QLineEdit, QComboBox, QPlainTextEdit, QSpinBox, QDoubleSpinBox {
    background-color: #f8fafc;
    border: 1px solid #dbe4ee;
    border-radius: 7px;
    padding: 6px 9px;
    color: #0f172a;
    selection-background-color: #bae6fd;
    selection-color: #0f172a;
}
QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus,
QSpinBox:focus, QDoubleSpinBox:focus {
    background-color: #ffffff;
    border: 1.5px solid #0284c7;
}
QComboBox:disabled, QDoubleSpinBox:disabled {
    background-color: #f1f5f9;
    color: #64748b;
    border-color: #cbd5e1;
}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    width: 0px;
    border: none;
}
QDoubleSpinBox QLineEdit {
    background-color: transparent;
    border: none;
    padding: 0px;
    color: #0f172a;
}
QDoubleSpinBox QLineEdit:disabled {
    background-color: transparent;
    color: #64748b;
}
QCheckBox:disabled {
    color: #64748b;
}
QScrollBar:vertical {
    background: transparent;
    width: 6px;
    margin: 4px 2px 4px 0px;
}
QScrollBar::handle:vertical {
    background: #cbd5e1;
    border-radius: 3px;
    min-height: 20px;
}
QScrollBar::handle:vertical:hover {
    background: #94a3b8;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    height: 0px;
    background: none;
}
QComboBox::drop-down {
    border: none;
    width: 24px;
}
QComboBox::down-arrow {
    image: none;
}
QComboBox QAbstractItemView {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    selection-background-color: #e0f2fe;
    selection-color: #0f172a;
    padding: 3px;
}
QCheckBox {
    background-color: transparent;
    color: #1e293b;
    font-size: 12.5px;
    font-weight: 500;
    spacing: 7px;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 1px 2px;
}
QCheckBox:focus {
    border: 1px solid #0284c7;
    color: #0369a1;
}
QPushButton {
    background-color: #ffffff;
    border: 1px solid #d5dfe9;
    border-radius: 8px;
    padding: 7px 12px;
    font-weight: 600;
    color: #0f172a;
}
QPushButton:hover {
    background-color: #f0f9ff;
    border-color: #7dd3fc;
}
QPushButton:pressed {
    background-color: #e0f2fe;
    border-color: #38bdf8;
}
QPushButton:focus {
    border: 1.5px solid #0284c7;
}
QPushButton:disabled {
    background-color: #f1f5f9;
    color: #64748b;
    border-color: #cbd5e1;
}
QPushButton#primary {
    background-color: #0284c7;
    border: 1px solid #0369a1;
    color: #ffffff;
    padding: 9px 14px;
    font-size: 13.5px;
}
QPushButton#primary:hover {
    background-color: #0369a1;
    border-color: #075985;
}
QPushButton#primary:pressed {
    background-color: #075985;
}
QPushButton#primary:focus {
    border: 1.5px solid #7dd3fc;
}
QPushButton#primary:disabled {
    background-color: #bae6fd;
    border-color: #7dd3fc;
    color: #075985;
}
QPushButton#liveBtn {
    padding: 9px 14px;
    font-size: 13.5px;
}
QPushButton#liveBtn:focus {
    border: 1.5px solid #0284c7;
}
QPushButton#liveOn {
    background-color: #0d9488;
    border: 1px solid #0f766e;
    color: #ffffff;
    padding: 9px 14px;
    font-size: 13.5px;
}
QPushButton#liveOn:hover {
    background-color: #0f766e;
}
QPushButton#liveOn:pressed {
    background-color: #115e59;
}
QPushButton#liveOn:focus {
    border: 1.5px solid #5eead4;
}
QPushButton#ghostBtn {
    background-color: #f1f5f9;
    border: 1px solid #e2e8f0;
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 600;
    color: #334155;
}
QPushButton#ghostBtn:hover {
    background-color: #e0f2fe;
    border-color: #bae6fd;
    color: #0369a1;
}
QPushButton#ghostBtn:pressed {
    background-color: #bae6fd;
}
QPushButton#ghostBtn:focus {
    border: 1.5px solid #0284c7;
}
QPushButton#ghostBtn:disabled {
    background-color: #f8fafc;
    border-color: #e2e8f0;
    color: #64748b;
}
"""


def make_tray_icon() -> QIcon:
    """Render the Shiokaze application and tray icon."""
    pix = QPixmap(64, 64)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing, True)
    grad = QLinearGradient(6, 6, 58, 58)
    grad.setColorAt(0.0, QColor(56, 189, 248))
    grad.setColorAt(1.0, QColor(2, 132, 199))
    p.setBrush(grad)
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(6, 6, 52, 52, 16, 16)
    p.setPen(QColor(255, 255, 255))
    f = p.font()
    f.setPointSize(28)
    f.setBold(True)
    p.setFont(f)
    p.drawText(pix.rect(), Qt.AlignCenter, "S")
    p.end()
    return QIcon(pix)


class ChevronComboBox(QComboBox):
    """QComboBox with a crisp Retina-safe downward chevron indicator."""

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        color = QColor("#64748b") if self.isEnabled() else QColor("#94a3b8")
        pen = QPen(color, 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p.setPen(pen)
        cx = self.width() - 14.0
        cy = self.height() * 0.5
        p.drawPolyline(
            [
                QPointF(cx - 3.5, cy - 1.5),
                QPointF(cx, cy + 2.0),
                QPointF(cx + 3.5, cy - 1.5),
            ]
        )
        p.end()


_make_tray_icon = make_tray_icon
_ChevronComboBox = ChevronComboBox

__all__ = ["APP_STYLESHEET", "ChevronComboBox", "make_tray_icon"]
