"""Shiokaze desktop application: control bar, tray menu, snapshot & live auto-watch loop."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import inspect
import sys
import threading
import time

from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .config import DEFAULT_LLAMACPP_BASE_URL, Settings
from .hotkeys import GlobalHotkeys
from .macos_window import (
    capture_screen,
    configure_control_window,
    downsample_gray,
    frame_diff_ratio,
    hide_from_capture,
)
from .overlay import BubbleOverlay, BubbleOverlayItem, load_preferred_font_family
from .page_cache import PageCache
from .pipeline import BubblePipeline
from .region_picker import RegionPicker
from .translator import (
    fetch_llamacpp_models,
    normalize_llamacpp_base_url,
    supports_temperature,
    translate_bubbles,
)

CLAUDE_MODELS = [
    "claude-sonnet-4-6",
    "claude-opus-4-6",
    "claude-haiku-4-5",
    "claude-sonnet-5-5",
]
GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-3.8-flash",
    "gemini-3-flash-preview",
    "gemini-3.1-pro-preview",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.5-flash-lite",
]
THINKING_EFFORTS = [("Low", "low"), ("Medium", "medium"), ("High", "high"), ("Max", "max")]


def _make_tray_icon() -> QIcon:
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


class _ChevronComboBox(QComboBox):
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


class ShiokazeWindow(QWidget):
    """Main control panel and coordinator for capture -> YOLO/OCR -> LLM -> bubble overlay."""

    status_updated = Signal(str)
    bubbles_ready = Signal(list, str)
    busy_changed = Signal(bool)
    llamacpp_models_ready = Signal(list)

    def __init__(self) -> None:
        super().__init__()
        self.settings = Settings.load()
        self.pipeline = BubblePipeline()
        self.screen = QApplication.primaryScreen()
        self.font_family = load_preferred_font_family(self.settings.font_family)

        self.overlay = BubbleOverlay(
            self.screen,
            font_family=self.font_family,
            min_font_size=self.settings.min_font_size,
            max_font_size=self.settings.max_font_size,
            hide_on_hover=self.settings.hide_bubble_on_hover,
        )
        self.picker = RegionPicker(self.screen)
        self.picker.picked.connect(self._on_region_picked)

        self._busy = False
        self._live_active = False
        self._last_gray = None
        self._pending_settle = False
        self._active_run_id = 0
        self.page_cache = PageCache(max_entries=64)
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(self.settings.live_interval_ms)
        self._live_timer.timeout.connect(self._on_live_tick)
        self._context_save_timer = QTimer(self)
        self._context_save_timer.setSingleShot(True)
        self._context_save_timer.setInterval(400)
        self._context_save_timer.timeout.connect(self._save_settings_from_ui)

        self.hotkeys = GlobalHotkeys()
        self.hotkeys.snapshot.connect(self.trigger_snapshot)
        self.hotkeys.toggle_live.connect(self.toggle_live_watch)
        self.hotkeys.toggle_hide.connect(self.toggle_overlay_hidden)
        self.hotkeys.pick_region.connect(self.picker.begin)
        self.hotkeys.failed.connect(
            lambda err: self.status_updated.emit(f"Hotkeys disabled: {err}")
        )

        self.status_updated.connect(self._set_status)
        self.bubbles_ready.connect(self._apply_bubbles)
        self.busy_changed.connect(self._set_busy_ui)
        self.llamacpp_models_ready.connect(self._on_llamacpp_models_ready)

        self._build_ui()
        self._build_tray()
        self._sync_ui_from_settings()
        self.hotkeys.start()

        # Preload YOLO + manga-ocr in background so first capture is fast
        threading.Thread(target=self._warmup_pipeline, daemon=True).start()

    def _build_ui(self) -> None:
        self.setWindowTitle(f"Shiokaze v{__version__}")
        self.setMinimumWidth(468)
        self.setWindowFlag(Qt.WindowStaysOnTopHint, self.settings.always_on_top)
        self.setStyleSheet(
            """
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
                color: #94a3b8;
                border-color: #e2e8f0;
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
                color: #94a3b8;
            }
            QCheckBox:disabled {
                color: #94a3b8;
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
            QPushButton:disabled {
                background-color: #f1f5f9;
                color: #94a3b8;
                border-color: #e2e8f0;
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
            QPushButton#primary:disabled {
                background-color: #7dd3fc;
                border-color: #7dd3fc;
                color: #f8fafc;
            }
            QPushButton#liveBtn {
                padding: 9px 14px;
                font-size: 13.5px;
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
            """
        )

        root = QVBoxLayout(self)
        root.setSpacing(10)
        root.setContentsMargins(14, 14, 14, 14)

        # Header: app mark, identity, version, compact toggle
        header = QHBoxLayout()
        header.setSpacing(8)

        badge = QLabel()
        badge.setPixmap(_make_tray_icon().pixmap(26, 26))
        badge.setFixedSize(26, 26)
        header.addWidget(badge)

        title = QLabel("Shiokaze")
        title.setObjectName("brandTitle")
        header.addWidget(title)

        kanji = QLabel("潮風")
        kanji.setObjectName("brandKanji")
        header.addWidget(kanji)

        ver = QLabel(f"v{__version__}")
        ver.setObjectName("versionPill")
        header.addWidget(ver)

        header.addStretch(1)

        self.setup_toggle_btn = QPushButton("Compact")
        self.setup_toggle_btn.setObjectName("ghostBtn")
        self.setup_toggle_btn.setCheckable(True)
        self.setup_toggle_btn.setChecked(False)
        self.setup_toggle_btn.setToolTip(
            "Collapse setup & context cards for minimal reading bar"
        )
        self.setup_toggle_btn.toggled.connect(self._on_compact_toggled)
        header.addWidget(self.setup_toggle_btn)

        root.addLayout(header)

        # Primary reading controls
        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.snapshot_btn = QPushButton("Translate Screen  ⌃⌥Q")
        self.snapshot_btn.setObjectName("primary")
        self.snapshot_btn.setToolTip(
            "Capture & translate current screen (Ctrl + Option + Q)"
        )
        self.snapshot_btn.clicked.connect(self.trigger_snapshot)

        self.live_btn = QPushButton("Live Watch  ⌃⌥L")
        self.live_btn.setObjectName("liveBtn")
        self.live_btn.setToolTip(
            "Automatically translate when turning pages (Ctrl + Option + L)"
        )
        self.live_btn.clicked.connect(self.toggle_live_watch)

        actions.addWidget(self.snapshot_btn, 1)
        actions.addWidget(self.live_btn, 1)
        root.addLayout(actions)

        # Utility strip: capture area + overlay controls
        utility = QHBoxLayout()
        utility.setSpacing(6)
        self.region_label = QLabel("Full Screen")
        self.region_label.setObjectName("regionChip")
        self.region_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.pick_region_btn = QPushButton("Region  ⌃⌥R")
        self.pick_region_btn.setObjectName("ghostBtn")
        self.pick_region_btn.setToolTip(
            "Drag a custom manga reading region (Ctrl + Option + R)"
        )
        self.pick_region_btn.clicked.connect(self.picker.begin)

        self.full_screen_btn = QPushButton("Full")
        self.full_screen_btn.setObjectName("ghostBtn")
        self.full_screen_btn.setToolTip("Reset capture area to Full Screen")
        self.full_screen_btn.clicked.connect(lambda: self._on_region_picked(None))

        self.hide_btn = QPushButton("Hide  ⌃⌥H")
        self.hide_btn.setObjectName("ghostBtn")
        self.hide_btn.setToolTip("Hide or show translated bubbles (Ctrl + Option + H)")
        self.hide_btn.clicked.connect(self.toggle_overlay_hidden)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setObjectName("ghostBtn")
        self.clear_btn.setToolTip("Clear translated bubbles from screen")
        self.clear_btn.clicked.connect(self.overlay.clear_items)

        utility.addWidget(self.region_label, 1)
        utility.addWidget(self.pick_region_btn)
        utility.addWidget(self.full_screen_btn)
        utility.addWidget(self.hide_btn)
        utility.addWidget(self.clear_btn)
        root.addLayout(utility)

        # Collapsible setup & context container
        self.setup_container = QWidget()
        setup_layout = QVBoxLayout(self.setup_container)
        setup_layout.setSpacing(10)
        setup_layout.setContentsMargins(0, 2, 0, 0)

        # Card 1: Translation context & pronouns
        context_card = QFrame()
        context_card.setObjectName("panelCard")
        ctx_layout = QVBoxLayout(context_card)
        ctx_layout.setSpacing(6)
        ctx_layout.setContentsMargins(12, 10, 12, 10)

        ctx_head = QHBoxLayout()
        ctx_title = QLabel("Translation context & pronouns")
        ctx_title.setObjectName("fieldLabel")
        ctx_hint = QLabel("Names, gender, honorifics")
        ctx_hint.setObjectName("hintLabel")
        ctx_head.addWidget(ctx_title)
        ctx_head.addStretch(1)
        ctx_head.addWidget(ctx_hint)
        ctx_layout.addLayout(ctx_head)

        self.context_input = QPlainTextEdit()
        self.context_input.setFixedHeight(60)
        self.context_input.setTabChangesFocus(True)
        self.context_input.setPlaceholderText(
            "e.g. Ren (male) calls Yuki (female) senpai; casual tone"
        )
        self.context_input.textChanged.connect(self._context_save_timer.start)
        ctx_layout.addWidget(self.context_input)
        setup_layout.addWidget(context_card)

        # Card 2: Translator engine & window options
        engine_card = QFrame()
        engine_card.setObjectName("panelCard")
        eng_layout = QVBoxLayout(engine_card)
        eng_layout.setSpacing(9)
        eng_layout.setContentsMargins(12, 10, 12, 10)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        lbl_provider = QLabel("Translator")
        lbl_provider.setObjectName("fieldLabel")
        lbl_model = QLabel("Model")
        lbl_model.setObjectName("fieldLabel")
        grid.addWidget(lbl_provider, 0, 0)
        grid.addWidget(lbl_model, 0, 1)

        self.provider_combo = _ChevronComboBox()
        self.provider_combo.addItem("Claude (Anthropic)", "claude")
        self.provider_combo.addItem("Gemini (Google)", "gemini")
        self.provider_combo.addItem("llama.cpp (Local)", "llamacpp")
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)

        self.model_combo = _ChevronComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.currentTextChanged.connect(self._on_model_changed)

        grid.addWidget(self.provider_combo, 1, 0)
        grid.addWidget(self.model_combo, 1, 1)
        grid.setColumnStretch(0, 2)
        grid.setColumnStretch(1, 3)

        self.server_url_label = QLabel("Server URL")
        self.server_url_label.setObjectName("fieldLabel")
        grid.addWidget(self.server_url_label, 2, 0, 1, 2)

        self.server_url_container = QWidget()
        url_row = QHBoxLayout(self.server_url_container)
        url_row.setContentsMargins(0, 0, 0, 0)
        url_row.setSpacing(6)
        self.server_url_input = QLineEdit()
        self.server_url_input.setPlaceholderText(DEFAULT_LLAMACPP_BASE_URL)
        self.server_url_input.editingFinished.connect(self._on_server_url_changed)
        self.fetch_models_btn = QPushButton("Fetch")
        self.fetch_models_btn.setObjectName("ghostBtn")
        self.fetch_models_btn.setToolTip("Fetch loaded models from /v1/models")
        self.fetch_models_btn.clicked.connect(self._fetch_llamacpp_models_async)
        url_row.addWidget(self.server_url_input, 1)
        url_row.addWidget(self.fetch_models_btn)
        grid.addWidget(self.server_url_container, 3, 0, 1, 2)

        self.lbl_key = QLabel("API key")
        self.lbl_key.setObjectName("fieldLabel")
        grid.addWidget(self.lbl_key, 4, 0, 1, 2)

        key_row = QHBoxLayout()
        key_row.setSpacing(6)
        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.Password)
        self.api_key_input.setPlaceholderText("Paste Anthropic or Gemini API key...")
        self.api_key_input.editingFinished.connect(self._save_settings_from_ui)

        self.toggle_key_btn = QPushButton("Show")
        self.toggle_key_btn.setObjectName("ghostBtn")
        self.toggle_key_btn.setCheckable(True)
        self.toggle_key_btn.toggled.connect(self._on_toggle_key_visibility)
        key_row.addWidget(self.api_key_input, 1)
        key_row.addWidget(self.toggle_key_btn)
        grid.addLayout(key_row, 5, 0, 1, 2)

        params_row = QHBoxLayout()
        params_row.setSpacing(16)

        think_box = QHBoxLayout()
        think_box.setSpacing(10)
        self.thinking_check = QCheckBox("Thinking")
        self.thinking_check.setToolTip("Enable adaptive thinking / reasoning effort (disables Temperature)")
        self.thinking_check.toggled.connect(self._on_thinking_toggled)
        self.thinking_effort_combo = _ChevronComboBox()
        for label, value in THINKING_EFFORTS:
            self.thinking_effort_combo.addItem(label, value)
        self.thinking_effort_combo.setFixedWidth(96)
        self.thinking_effort_combo.setToolTip("Reasoning effort level (Low / Medium / High / Max)")
        self.thinking_effort_combo.currentIndexChanged.connect(self._save_settings_from_ui)
        think_box.addWidget(self.thinking_check)
        think_box.addWidget(self.thinking_effort_combo)

        temp_box = QHBoxLayout()
        temp_box.setSpacing(10)
        self.temperature_check = QCheckBox("Temperature")
        self.temperature_check.setToolTip("Custom temperature (only available when Thinking is off)")
        self.temperature_check.toggled.connect(self._on_temperature_toggled)
        self.temperature_spin = QDoubleSpinBox()
        self.temperature_spin.setAlignment(Qt.AlignCenter)
        self.temperature_spin.setRange(0.0, 1.0)
        self.temperature_spin.setSingleStep(0.05)
        self.temperature_spin.setDecimals(2)
        self.temperature_spin.setFixedWidth(64)
        self.temperature_spin.setToolTip("Sampling temperature 0.00 – 1.00 (scroll or arrow keys to adjust)")
        self.temperature_spin.valueChanged.connect(self._save_settings_from_ui)
        temp_box.addWidget(self.temperature_check)
        temp_box.addWidget(self.temperature_spin)

        params_row.addLayout(think_box)
        params_row.addStretch(1)
        params_row.addLayout(temp_box)
        grid.addLayout(params_row, 6, 0, 1, 2)

        eng_layout.addLayout(grid)

        divider = QFrame()
        divider.setObjectName("hairline")
        divider.setFrameShape(QFrame.NoFrame)
        divider.setFixedHeight(1)
        eng_layout.addWidget(divider)

        options_row = QHBoxLayout()
        options_row.setSpacing(14)
        self.always_on_top_check = QCheckBox("Always on top")
        self.always_on_top_check.toggled.connect(self._on_always_on_top_toggled)
        self.hover_hide_check = QCheckBox("Hide on hover")
        self.hover_hide_check.toggled.connect(self._on_hover_hide_toggled)
        self.split_spread_check = QCheckBox("Split 2-page")
        self.split_spread_check.setToolTip(
            "Detect 2-page manga spreads and translate Right page first in 2 API calls"
        )
        self.split_spread_check.toggled.connect(self._on_split_spread_toggled)
        options_row.addWidget(self.always_on_top_check)
        options_row.addWidget(self.hover_hide_check)
        options_row.addWidget(self.split_spread_check)
        options_row.addStretch(1)
        eng_layout.addLayout(options_row)

        setup_layout.addWidget(engine_card)
        root.addWidget(self.setup_container)

        # Status bar footer
        status_frame = QFrame()
        status_frame.setObjectName("statusBar")
        status_row = QHBoxLayout(status_frame)
        status_row.setSpacing(8)
        status_row.setContentsMargins(10, 7, 10, 7)

        self.status_dot = QLabel()
        self.status_dot.setObjectName("statusDot")
        status_row.addWidget(self.status_dot)

        self.status_label = QLabel(
            f"Loading RT-DETR + manga-ocr on {self.pipeline.device.upper()}..."
        )
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #334155; font-size: 12px;")
        status_row.addWidget(self.status_label, 1)

        root.addWidget(status_frame)
        self.snapshot_btn.setFocus()

    def _build_tray(self) -> None:
        self.tray = QSystemTrayIcon(_make_tray_icon(), self)
        menu = QMenu()

        act_snap = QAction("Translate Screen (Ctrl+Opt+Q)", self)
        act_snap.triggered.connect(self.trigger_snapshot)
        menu.addAction(act_snap)

        act_live = QAction("Toggle Live Watch (Ctrl+Opt+L)", self)
        act_live.triggered.connect(self.toggle_live_watch)
        menu.addAction(act_live)

        act_region = QAction("Pick Region (Ctrl+Opt+R)", self)
        act_region.triggered.connect(self.picker.begin)
        menu.addAction(act_region)

        act_hide = QAction("Hide / Show Overlay (Ctrl+Opt+H)", self)
        act_hide.triggered.connect(self.toggle_overlay_hidden)
        menu.addAction(act_hide)

        menu.addSeparator()

        act_show = QAction("Show Control Window", self)
        act_show.triggered.connect(self._show_control_window)
        menu.addAction(act_show)

        act_quit = QAction("Quit Shiokaze", self)
        act_quit.triggered.connect(QApplication.quit)
        menu.addAction(act_quit)

        self.tray.setContextMenu(menu)
        self.tray.show()

    def _show_control_window(self) -> None:
        self.show()
        self.raise_()
        self.activateWindow()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        hide_from_capture(self, self.settings.hide_from_capture)
        configure_control_window(self, self.settings.always_on_top)

    def _on_always_on_top_toggled(self, checked: bool) -> None:
        self.settings.always_on_top = checked
        self.settings.save()
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowStaysOnTopHint, checked)
        if was_visible:
            self.show()
            hide_from_capture(self, self.settings.hide_from_capture)
            configure_control_window(self, checked)

    def _on_hover_hide_toggled(self, checked: bool) -> None:
        self.settings.hide_bubble_on_hover = checked
        self.settings.save()
        self.overlay.set_hide_on_hover(checked)

    def _on_split_spread_toggled(self, checked: bool) -> None:
        self.settings.split_two_page_spread = checked
        self.settings.save()

    def _sync_ui_from_settings(self) -> None:
        idx = self.provider_combo.findData(self.settings.provider)
        self.provider_combo.blockSignals(True)
        self.provider_combo.setCurrentIndex(max(0, idx))
        self.provider_combo.blockSignals(False)

        self.context_input.blockSignals(True)
        self.context_input.setPlainText(self.settings.translation_context)
        self.context_input.blockSignals(False)

        self.always_on_top_check.blockSignals(True)
        self.always_on_top_check.setChecked(self.settings.always_on_top)
        self.always_on_top_check.blockSignals(False)

        self.hover_hide_check.blockSignals(True)
        self.hover_hide_check.setChecked(self.settings.hide_bubble_on_hover)
        self.hover_hide_check.blockSignals(False)

        self.split_spread_check.blockSignals(True)
        self.split_spread_check.setChecked(self.settings.split_two_page_spread)
        self.split_spread_check.blockSignals(False)

        self.thinking_check.blockSignals(True)
        self.thinking_check.setChecked(self.settings.thinking_enabled)
        self.thinking_check.blockSignals(False)

        eff_idx = self.thinking_effort_combo.findData(
            (self.settings.thinking_effort or "medium").strip().lower()
        )
        self.thinking_effort_combo.blockSignals(True)
        self.thinking_effort_combo.setCurrentIndex(eff_idx if eff_idx >= 0 else 1)
        self.thinking_effort_combo.blockSignals(False)

        self.temperature_check.blockSignals(True)
        self.temperature_check.setChecked(
            bool(self.settings.temperature_enabled and not self.settings.thinking_enabled)
        )
        self.temperature_check.blockSignals(False)

        self.server_url_input.blockSignals(True)
        self.server_url_input.setText(self.settings.llamacpp_base_url)
        self.server_url_input.blockSignals(False)

        self._refresh_provider_fields()
        temp_max = 1.0 if self.settings.provider == "claude" else 2.0
        self.temperature_spin.blockSignals(True)
        self.temperature_spin.setRange(0.0, temp_max)
        self.temperature_spin.setValue(max(0.0, min(temp_max, float(self.settings.temperature))))
        self.temperature_spin.blockSignals(False)

        self._sync_param_controls()
        self._update_region_label()

    def _refresh_provider_fields(self) -> None:
        provider = self.provider_combo.currentData()
        is_llamacpp = provider == "llamacpp"
        self.server_url_label.setVisible(is_llamacpp)
        self.server_url_container.setVisible(is_llamacpp)

        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        if provider == "claude":
            self.model_combo.addItems(CLAUDE_MODELS)
            self.model_combo.setCurrentText(self.settings.claude_model)
            self.lbl_key.setText("API key")
            self.api_key_input.setPlaceholderText("Paste Anthropic or Gemini API key...")
            self.api_key_input.setText(self.settings.anthropic_api_key)
            self.temperature_spin.setRange(0.0, 1.0)
            self.temperature_spin.setToolTip("Sampling temperature 0.00 – 1.00 (scroll or arrow keys)")
        elif provider == "gemini":
            self.model_combo.addItems(GEMINI_MODELS)
            self.model_combo.setCurrentText(self.settings.gemini_model)
            self.lbl_key.setText("API key")
            self.api_key_input.setPlaceholderText("Paste Anthropic or Gemini API key...")
            self.api_key_input.setText(self.settings.gemini_api_key)
            self.temperature_spin.setRange(0.0, 2.0)
            self.temperature_spin.setToolTip("Sampling temperature 0.00 – 2.00 (scroll or arrow keys)")
        else:
            self.model_combo.addItem("auto")
            if self.settings.llamacpp_model:
                self.model_combo.addItem(self.settings.llamacpp_model)
            self.model_combo.setCurrentText(self.settings.llamacpp_model or "auto")
            self.lbl_key.setText("Bearer token (optional)")
            self.api_key_input.setPlaceholderText("Optional Bearer token (leave blank if none)")
            self.api_key_input.setText(self.settings.llamacpp_api_key)
            self.temperature_spin.setRange(0.0, 2.0)
            self.temperature_spin.setToolTip("Sampling temperature 0.00 – 2.00 (scroll or arrow keys)")
        self.model_combo.blockSignals(False)
        self.adjustSize()

    def _sync_param_controls(self) -> None:
        thinking_on = self.thinking_check.isChecked()
        provider = self.provider_combo.currentData() or self.settings.provider
        model = self.model_combo.currentText()
        temp_allowed = supports_temperature(provider, model)
        self.thinking_effort_combo.setEnabled(thinking_on)
        if thinking_on or not temp_allowed:
            if self.temperature_check.isChecked():
                self.temperature_check.blockSignals(True)
                self.temperature_check.setChecked(False)
                self.temperature_check.blockSignals(False)
            self.temperature_check.setEnabled(False)
            self.temperature_spin.setEnabled(False)
            if not temp_allowed:
                self.temperature_check.setToolTip(
                    "Not supported by this model (sampling is managed automatically)"
                )
            else:
                self.temperature_check.setToolTip(
                    "Custom temperature (only available when Thinking is off)"
                )
        else:
            self.temperature_check.setEnabled(True)
            self.temperature_spin.setEnabled(self.temperature_check.isChecked())
            self.temperature_check.setToolTip(
                "Custom temperature (only available when Thinking is off)"
            )

    def _on_model_changed(self) -> None:
        self._sync_param_controls()
        self._save_settings_from_ui()

    def _on_thinking_toggled(self, _checked: bool) -> None:
        self._sync_param_controls()
        self._save_settings_from_ui()

    def _on_temperature_toggled(self, _checked: bool) -> None:
        self._sync_param_controls()
        self._save_settings_from_ui()

    def _on_provider_changed(self) -> None:
        self.settings.provider = self.provider_combo.currentData()
        self._refresh_provider_fields()
        self._sync_param_controls()
        self.settings.save()
        if self.settings.provider == "llamacpp" and not self.settings.llamacpp_model:
            self._fetch_llamacpp_models_async()

    def _on_server_url_changed(self) -> None:
        self._save_settings_from_ui()

    def _fetch_llamacpp_models_async(self) -> None:
        base_url = self.server_url_input.text().strip() or DEFAULT_LLAMACPP_BASE_URL
        api_key = self.api_key_input.text().strip()
        threading.Thread(
            target=lambda: self.llamacpp_models_ready.emit(
                fetch_llamacpp_models(base_url, api_key)
            ),
            daemon=True,
        ).start()

    def _on_llamacpp_models_ready(self, models: list[str]) -> None:
        if self.provider_combo.currentData() != "llamacpp" or not models:
            return
        current = self.model_combo.currentText().strip()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItems(models)
        self.model_combo.addItem("auto")
        if current and current != "auto":
            self.model_combo.setCurrentText(current)
        else:
            self.model_combo.setCurrentText(models[0])
            self.settings.llamacpp_model = models[0]
            self.settings.save()
        self.model_combo.blockSignals(False)

    def _save_settings_from_ui(self) -> None:
        if self._context_save_timer.isActive():
            self._context_save_timer.stop()
        provider = self.provider_combo.currentData()
        self.settings.provider = provider
        model_text = self.model_combo.currentText().strip()
        key_text = self.api_key_input.text().strip()
        url_text = self.server_url_input.text().strip()
        if url_text:
            self.settings.llamacpp_base_url = url_text
        self.settings.translation_context = self.context_input.toPlainText().strip()
        self.settings.thinking_enabled = self.thinking_check.isChecked()
        self.settings.thinking_effort = str(self.thinking_effort_combo.currentData() or "medium")
        self.settings.temperature_enabled = (
            self.temperature_check.isChecked() and not self.settings.thinking_enabled
        )
        self.settings.temperature = round(float(self.temperature_spin.value()), 2)
        if provider == "claude":
            if model_text:
                self.settings.claude_model = model_text
            self.settings.anthropic_api_key = key_text
        elif provider == "gemini":
            if model_text:
                self.settings.gemini_model = model_text
            self.settings.gemini_api_key = key_text
        else:
            self.settings.llamacpp_model = "" if model_text.lower() == "auto" else model_text
            self.settings.llamacpp_api_key = key_text
        self.settings.save()

    def _on_region_picked(self, region) -> None:
        self.settings.region = region
        self.settings.save()
        self._update_region_label()
        self._last_gray = None
        if self._live_active:
            self.trigger_snapshot()

    def _on_compact_toggled(self, compact: bool) -> None:
        self.setup_container.setVisible(not compact)
        self.setup_toggle_btn.setText("Expand" if compact else "Compact")
        self.adjustSize()

    def _on_toggle_key_visibility(self, visible: bool) -> None:
        self.api_key_input.setEchoMode(
            QLineEdit.Normal if visible else QLineEdit.Password
        )
        self.toggle_key_btn.setText("Hide" if visible else "Show")

    def _update_region_label(self) -> None:
        r = self.settings.region
        if r and len(r) == 4:
            self.region_label.setText(f"Area: {r[2]}×{r[3]} ({r[0]}, {r[1]})")
        else:
            self.region_label.setText("Area: Full Screen")

    def _warmup_pipeline(self) -> None:
        try:
            self.pipeline.ensure_loaded()
            self.status_updated.emit(
                f"Ready on {self.pipeline.device.upper()} • Font: {self.font_family}"
            )
        except Exception as exc:
            self.status_updated.emit(f"Model load error: {exc}")

    def _set_status(self, text: str) -> None:
        self.status_label.setText(text)
        lower = text.lower()
        if lower.startswith("error:") or "error" in lower or "disabled" in lower:
            dot_color = "#dc2626"
            text_color = "#b91c1c"
        elif (
            "live" in lower
            or "cache" in lower
            or "ready" in lower
            or "translated" in lower
        ):
            dot_color = (
                "#0d9488" if ("live" in lower or "cache" in lower) else "#0ea5e9"
            )
            text_color = "#334155"
        else:
            dot_color = "#0ea5e9"
            text_color = "#334155"
        self.status_dot.setStyleSheet(
            f"background-color: {dot_color}; border-radius: 4px;"
            "min-width: 8px; max-width: 8px; min-height: 8px; max-height: 8px;"
        )
        self.status_label.setStyleSheet(f"color: {text_color}; font-size: 12px;")

    def _set_busy_ui(self, busy: bool) -> None:
        self.snapshot_btn.setEnabled(not busy)

    def _apply_bubbles(self, items: list[BubbleOverlayItem], status: str) -> None:
        self.overlay.set_items(items)
        self._set_status(status)

    def toggle_overlay_hidden(self) -> None:
        hidden = not self.overlay.hidden_by_user
        self.overlay.set_suppressed(hidden)
        self.hide_btn.setText("Show  ⌃⌥H" if hidden else "Hide  ⌃⌥H")

    def toggle_live_watch(self) -> None:
        self._live_active = not self._live_active
        if self._live_active:
            self._last_gray = None
            self._pending_settle = False
            self.live_btn.setObjectName("liveOn")
            self.live_btn.setText("Live Watch: On  ⌃⌥L")
            self.live_btn.setStyle(self.live_btn.style())
            self._live_timer.start()
            self.trigger_snapshot()
        else:
            self._live_timer.stop()
            self.live_btn.setObjectName("liveBtn")
            self.live_btn.setText("Live Watch  ⌃⌥L")
            self.live_btn.setStyle(self.live_btn.style())
            self.status_updated.emit("Live watch stopped.")

    def _cache_scope(self) -> tuple:
        provider = self.settings.provider
        if provider == "claude":
            model = self.settings.claude_model
            endpoint = ""
        elif provider == "gemini":
            model = self.settings.gemini_model
            endpoint = ""
        else:
            model = self.settings.llamacpp_model
            endpoint = normalize_llamacpp_base_url(self.settings.llamacpp_base_url)
        region = tuple(self.settings.region) if self.settings.region else None
        thinking_on = bool(self.settings.thinking_enabled)
        thinking_effort = self.settings.thinking_effort if thinking_on else "off"
        temp = (
            round(float(self.settings.temperature), 2)
            if (
                self.settings.temperature_enabled
                and not thinking_on
                and supports_temperature(provider, model)
            )
            else None
        )
        return (
            region,
            provider,
            endpoint,
            model,
            self.settings.translation_context.strip(),
            thinking_on,
            thinking_effort,
            temp,
            bool(self.settings.split_two_page_spread),
            round(float(self.settings.bubble_confidence), 4),
        )

    def _on_live_tick(self) -> None:
        if self._busy or not self._live_active:
            return
        try:
            if self._context_save_timer.isActive():
                self._save_settings_from_ui()
            img, origin = capture_screen(self.settings.region)
            curr_gray = downsample_gray(img)
            diff = frame_diff_ratio(self._last_gray, curr_gray)
            if diff > 0.03:
                cached = self.page_cache.lookup(curr_gray, origin, self._cache_scope())
                if cached is not None:
                    self._last_gray = curr_gray
                    self._pending_settle = False
                    self._apply_bubbles(
                        cached,
                        f"Restored {len(cached)} cached bubbles (instant cache).",
                    )
                    return
                # Screen changed (not in cache): invalidate pending runs and clear stale bubbles
                self._active_run_id += 1
                if self.overlay.items:
                    self.overlay.clear_items()
                self._last_gray = curr_gray
                self._pending_settle = True
            elif self._pending_settle:
                self._pending_settle = False
                self._last_gray = curr_gray
                cached = self.page_cache.lookup(curr_gray, origin, self._cache_scope())
                if cached is not None:
                    self._apply_bubbles(
                        cached,
                        f"Restored {len(cached)} cached bubbles (instant cache).",
                    )
                    return
                self.trigger_snapshot()
        except Exception as exc:
            self.status_updated.emit(f"Capture error: {exc}")

    @staticmethod
    def _build_overlay_items(bubbles, translations: list[str]) -> list[BubbleOverlayItem]:
        return [
            BubbleOverlayItem(
                x=b.x,
                y=b.y,
                w=b.w,
                h=b.h,
                bg_rgb=b.bg_rgb,
                fg_rgb=b.fg_rgb,
                text=en_text or b.jp_text,
                jp_text=b.jp_text,
                is_free_text=b.is_free_text,
                is_oval=b.is_oval,
                polygon=b.polygon,
            )
            for b, en_text in zip(bubbles, translations)
        ]

    @staticmethod
    def _call_translate_bubbles(
        jp_texts: list[str],
        settings: Settings,
        on_bubble=None,
        should_cancel=None,
    ) -> list[str]:
        """Invoke `translate_bubbles`, passing streaming callbacks when supported."""
        target = getattr(translate_bubbles, "side_effect", None)
        fn = target if callable(target) else translate_bubbles
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = {}
        supports_stream = "on_bubble" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if supports_stream:
            return translate_bubbles(
                jp_texts,
                settings,
                on_bubble=on_bubble,
                should_cancel=should_cancel,
            )
        return translate_bubbles(jp_texts, settings)

    def trigger_snapshot(self) -> None:
        if self._busy:
            return
        self._save_settings_from_ui()
        self._active_run_id += 1
        run_id = self._active_run_id
        self._busy = True
        self.busy_changed.emit(True)
        threading.Thread(
            target=self._run_capture_and_translate,
            args=(run_id,),
            daemon=True,
        ).start()

    def _run_capture_and_translate(self, run_id: int | None = None) -> None:
        if run_id is None:
            run_id = self._active_run_id
        try:
            t0 = time.perf_counter()
            self.status_updated.emit("Capturing & checking page cache...")
            img, origin = capture_screen(self.settings.region)
            curr_gray = downsample_gray(img)
            self._last_gray = curr_gray

            scope = self._cache_scope()
            cached = self.page_cache.lookup(curr_gray, origin, scope)
            if cached is not None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if run_id == self._active_run_id:
                    self.bubbles_ready.emit(
                        cached,
                        f"Restored {len(cached)} cached bubbles ({elapsed_ms:.0f} ms cache hit).",
                    )
                return

            if self.overlay.items and run_id == self._active_run_id:
                self.bubbles_ready.emit([], "Detecting pages & speech bubbles...")
            else:
                self.status_updated.emit("Detecting pages & speech bubbles...")

            provider_label = {
                "claude": "Claude",
                "gemini": "Gemini",
                "llamacpp": "llama.cpp",
            }.get(self.settings.provider, self.settings.provider)
            settings_snapshot = replace(self.settings)
            page_jobs: list[tuple[int, int, list, Future]] = []
            items_lock = threading.Lock()
            page_slots: dict[int, list[BubbleOverlayItem | None]] = {}

            def emit_streamed_bubble(page_idx: int, page_bubbles: list, b_idx: int, en_text: str) -> None:
                if run_id != self._active_run_id or not (0 <= b_idx < len(page_bubbles)):
                    return
                text = en_text.strip()
                if not text:
                    return
                item = self._build_overlay_items([page_bubbles[b_idx]], [text])[0]
                with items_lock:
                    slots = page_slots.get(page_idx)
                    if slots is None or b_idx >= len(slots):
                        return
                    slots[b_idx] = item
                    snapshot = [
                        it
                        for p in sorted(page_slots)
                        for it in page_slots[p]
                        if it is not None
                    ]
                    total_expected = sum(len(s) for s in page_slots.values())
                    if run_id == self._active_run_id and snapshot:
                        self.bubbles_ready.emit(
                            snapshot,
                            f"Translating {len(snapshot)}/{total_expected} bubbles...",
                        )

            with ThreadPoolExecutor(max_workers=2) as pool:

                def on_page_ready(page_idx: int, total_pages: int, page_bubbles: list) -> None:
                    if run_id != self._active_run_id or not page_bubbles:
                        return
                    with items_lock:
                        page_slots[page_idx] = [None] * len(page_bubbles)
                    fut = pool.submit(
                        self._call_translate_bubbles,
                        [b.jp_text for b in page_bubbles],
                        settings_snapshot,
                        on_bubble=lambda b_idx, en_text, p_idx=page_idx, p_bubs=page_bubbles: emit_streamed_bubble(
                            p_idx, p_bubs, b_idx, en_text
                        ),
                        should_cancel=lambda: run_id != self._active_run_id,
                    )
                    page_jobs.append((page_idx, total_pages, page_bubbles, fut))
                    if page_idx == 0 and total_pages > 1:
                        self.status_updated.emit(
                            f"Page 1/{total_pages} ready ({len(page_bubbles)} bubbles) • Translating page 1 while scanning page 2..."
                        )

                bubbles = self.pipeline.detect_and_ocr(
                    img,
                    origin,
                    confidence=self.settings.bubble_confidence,
                    split_spread=self.settings.split_two_page_spread,
                    on_page_ready=on_page_ready,
                )
                t_ocr = time.perf_counter() - t0

                if not bubbles:
                    if run_id == self._active_run_id:
                        self.bubbles_ready.emit(
                            [], f"No Japanese speech bubbles detected ({t_ocr:.2f}s)."
                        )
                    return

                # Fallback when detect_and_ocr is mocked in tests without calling on_page_ready
                if not page_jobs:
                    self.status_updated.emit(
                        f"Found {len(bubbles)} bubbles ({t_ocr:.2f}s) • Translating with {provider_label}..."
                    )
                    with items_lock:
                        page_slots[0] = [None] * len(bubbles)
                    fut = pool.submit(
                        self._call_translate_bubbles,
                        [b.jp_text for b in bubbles],
                        settings_snapshot,
                        on_bubble=lambda b_idx, en_text: emit_streamed_bubble(
                            0, bubbles, b_idx, en_text
                        ),
                        should_cancel=lambda: run_id != self._active_run_id,
                    )
                    page_jobs.append((0, 1, bubbles, fut))

                all_items: list[BubbleOverlayItem] = []
                total_jobs = len(page_jobs)
                for idx, (page_idx, total_pages, page_bubbles, fut) in enumerate(page_jobs):
                    translations = fut.result()
                    if run_id != self._active_run_id:
                        return
                    page_items = self._build_overlay_items(page_bubbles, translations)
                    with items_lock:
                        page_slots[page_idx] = list(page_items)
                    all_items.extend(page_items)
                    if idx < total_jobs - 1:
                        self.bubbles_ready.emit(
                            list(all_items),
                            f"Page {page_idx + 1}/{total_pages} ready ({len(all_items)} bubbles) • Finishing page {page_idx + 2}...",
                        )

            t_total = time.perf_counter() - t0
            if run_id != self._active_run_id:
                return
            self.page_cache.put(curr_gray, origin, scope, all_items)
            pages_note = f"{total_jobs} pages • " if total_jobs > 1 else ""
            self.bubbles_ready.emit(
                all_items,
                f"Translated {len(all_items)} bubbles ({pages_note}{t_ocr:.2f}s OCR + {t_total:.2f}s total).",
            )
        except Exception as exc:
            if run_id == self._active_run_id:
                self.status_updated.emit(f"Error: {exc}")
        finally:
            self._busy = False
            self.busy_changed.emit(False)


def main() -> None:
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    win = ShiokazeWindow()
    app.aboutToQuit.connect(win.hotkeys.stop)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
