"""Shiokaze desktop application: control bar, tray menu, snapshot & live auto-watch loop."""
from __future__ import annotations

import sys
import threading
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .config import Settings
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
from .translator import translate_bubbles

CLAUDE_MODELS = ["claude-sonnet-4-6", "claude-haiku-4-5", "claude-opus-4-6"]
GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite"]


def _make_tray_icon() -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setBrush(QColor(34, 139, 230))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(6, 6, 52, 52, 16, 16)
    p.setPen(QColor(255, 255, 255))
    f = p.font()
    f.setPointSize(26)
    f.setBold(True)
    p.setFont(f)
    p.drawText(pix.rect(), Qt.AlignCenter, "S")
    p.end()
    return QIcon(pix)


class ShiokazeWindow(QWidget):
    """Main control panel and coordinator for capture -> YOLO/OCR -> LLM -> bubble overlay."""

    status_updated = Signal(str)
    bubbles_ready = Signal(list, str)
    busy_changed = Signal(bool)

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
        self.hotkeys.failed.connect(lambda err: self.status_updated.emit(f"Hotkeys disabled: {err}"))

        self.status_updated.connect(self._set_status)
        self.bubbles_ready.connect(self._apply_bubbles)
        self.busy_changed.connect(self._set_busy_ui)

        self._build_ui()
        self._build_tray()
        self._sync_ui_from_settings()
        self.hotkeys.start()

        # Preload YOLO + manga-ocr in background so first capture is fast
        threading.Thread(target=self._warmup_pipeline, daemon=True).start()

    def _build_ui(self) -> None:
        self.setWindowTitle(f"Shiokaze v{__version__}")
        self.setMinimumWidth(460)
        self.setWindowFlag(Qt.WindowStaysOnTopHint, self.settings.always_on_top)
        self.setStyleSheet(
            """
            QWidget { background-color: #f4f9ff; color: #0f172a; font-size: 13px; }
            QLabel { background-color: transparent; color: #0f172a; }
            QLineEdit, QComboBox, QPlainTextEdit {
                background-color: #ffffff; border: 1px solid #cbd5e1;
                border-radius: 6px; padding: 6px 8px; color: #0f172a;
                selection-background-color: #bae6fd; selection-color: #0f172a;
            }
            QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus {
                border: 1px solid #0284c7;
            }
            QComboBox::drop-down { border: none; width: 22px; }
            QComboBox QAbstractItemView {
                background-color: #ffffff; color: #0f172a;
                border: 1px solid #cbd5e1;
                selection-background-color: #e0f2fe; selection-color: #0f172a;
            }
            QCheckBox { background-color: transparent; color: #0f172a; spacing: 6px; }
            QCheckBox::indicator {
                width: 15px; height: 15px; border-radius: 4px;
                border: 1px solid #94a3b8; background-color: #ffffff;
            }
            QCheckBox::indicator:checked {
                background-color: #0284c7; border-color: #0284c7;
            }
            QPushButton {
                background-color: #ffffff; border: 1px solid #cbd5e1;
                border-radius: 6px; padding: 7px 12px; font-weight: 600; color: #0f172a;
            }
            QPushButton:hover { background-color: #e0f2fe; border-color: #7dd3fc; }
            QPushButton:pressed { background-color: #bae6fd; }
            QPushButton:disabled {
                background-color: #f1f5f9; color: #94a3b8; border-color: #e2e8f0;
            }
            QPushButton#primary { background-color: #0284c7; border-color: #0369a1; color: #ffffff; }
            QPushButton#primary:hover { background-color: #0369a1; }
            QPushButton#primary:disabled {
                background-color: #7dd3fc; border-color: #7dd3fc; color: #f8fafc;
            }
            QPushButton#liveOn { background-color: #0d9488; border-color: #0f766e; color: #ffffff; }
            QPushButton#liveOn:hover { background-color: #0f766e; }
            """
        )

        root = QVBoxLayout(self)
        root.setSpacing(10)
        root.setContentsMargins(14, 14, 14, 14)

        form = QFormLayout()
        form.setSpacing(8)

        self.provider_combo = QComboBox()
        self.provider_combo.addItem("Claude (Anthropic)", "claude")
        self.provider_combo.addItem("Gemini (Google)", "gemini")
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        form.addRow("Translator:", self.provider_combo)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.currentTextChanged.connect(self._save_settings_from_ui)
        form.addRow("Model:", self.model_combo)

        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.Password)
        self.api_key_input.setPlaceholderText("Paste Anthropic or Gemini API key...")
        self.api_key_input.editingFinished.connect(self._save_settings_from_ui)
        form.addRow("API Key:", self.api_key_input)

        region_row = QHBoxLayout()
        self.region_label = QLabel("Full Screen")
        self.pick_region_btn = QPushButton("Pick Region (Ctrl+Opt+R)")
        self.pick_region_btn.clicked.connect(self.picker.begin)
        self.full_screen_btn = QPushButton("Full")
        self.full_screen_btn.clicked.connect(lambda: self._on_region_picked(None))
        region_row.addWidget(self.region_label, 1)
        region_row.addWidget(self.pick_region_btn)
        region_row.addWidget(self.full_screen_btn)
        form.addRow("Capture Area:", region_row)

        self.context_input = QPlainTextEdit()
        self.context_input.setFixedHeight(64)
        self.context_input.setTabChangesFocus(True)
        self.context_input.setPlaceholderText(
            "Optional: character names, gender/pronouns, honorifics, tone "
            "(e.g. 'Ren (male) calls Yuki (female) senpai; casual tone')..."
        )
        self.context_input.textChanged.connect(self._context_save_timer.start)
        form.addRow("Context:", self.context_input)

        options_row = QHBoxLayout()
        self.always_on_top_check = QCheckBox("Always on top")
        self.always_on_top_check.toggled.connect(self._on_always_on_top_toggled)
        self.hover_hide_check = QCheckBox("Hide bubble on hover")
        self.hover_hide_check.toggled.connect(self._on_hover_hide_toggled)
        options_row.addWidget(self.always_on_top_check)
        options_row.addWidget(self.hover_hide_check)
        options_row.addStretch(1)
        form.addRow("Options:", options_row)

        root.addLayout(form)

        actions = QHBoxLayout()
        self.snapshot_btn = QPushButton("Translate Screen (Ctrl+Opt+Q)")
        self.snapshot_btn.setObjectName("primary")
        self.snapshot_btn.clicked.connect(self.trigger_snapshot)

        self.live_btn = QPushButton("Live Watch: OFF (Ctrl+Opt+L)")
        self.live_btn.clicked.connect(self.toggle_live_watch)

        actions.addWidget(self.snapshot_btn, 1)
        actions.addWidget(self.live_btn, 1)
        root.addLayout(actions)

        secondary = QHBoxLayout()
        self.hide_btn = QPushButton("Hide Overlay (Ctrl+Opt+H)")
        self.hide_btn.clicked.connect(self.toggle_overlay_hidden)
        self.clear_btn = QPushButton("Clear Bubbles")
        self.clear_btn.clicked.connect(self.overlay.clear_items)
        secondary.addWidget(self.hide_btn)
        secondary.addWidget(self.clear_btn)
        root.addLayout(secondary)

        self.status_label = QLabel(f"Loading RT-DETR + manga-ocr on {self.pipeline.device.upper()}...")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #0369a1; font-size: 12px; padding-top: 4px;")
        root.addWidget(self.status_label)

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

        self._refresh_provider_fields()
        self._update_region_label()

    def _refresh_provider_fields(self) -> None:
        provider = self.provider_combo.currentData()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        if provider == "claude":
            self.model_combo.addItems(CLAUDE_MODELS)
            self.model_combo.setCurrentText(self.settings.claude_model)
            self.api_key_input.setText(self.settings.anthropic_api_key)
        else:
            self.model_combo.addItems(GEMINI_MODELS)
            self.model_combo.setCurrentText(self.settings.gemini_model)
            self.api_key_input.setText(self.settings.gemini_api_key)
        self.model_combo.blockSignals(False)

    def _on_provider_changed(self) -> None:
        self.settings.provider = self.provider_combo.currentData()
        self._refresh_provider_fields()
        self.settings.save()

    def _save_settings_from_ui(self) -> None:
        if self._context_save_timer.isActive():
            self._context_save_timer.stop()
        provider = self.provider_combo.currentData()
        self.settings.provider = provider
        model_text = self.model_combo.currentText().strip()
        key_text = self.api_key_input.text().strip()
        self.settings.translation_context = self.context_input.toPlainText().strip()
        if provider == "claude":
            if model_text:
                self.settings.claude_model = model_text
            self.settings.anthropic_api_key = key_text
        else:
            if model_text:
                self.settings.gemini_model = model_text
            self.settings.gemini_api_key = key_text
        self.settings.save()

    def _on_region_picked(self, region) -> None:
        self.settings.region = region
        self.settings.save()
        self._update_region_label()
        self._last_gray = None
        if self._live_active:
            self.trigger_snapshot()

    def _update_region_label(self) -> None:
        r = self.settings.region
        if r and len(r) == 4:
            self.region_label.setText(f"x={r[0]}, y={r[1]}, {r[2]}×{r[3]}")
        else:
            self.region_label.setText("Full Screen")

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

    def _set_busy_ui(self, busy: bool) -> None:
        self.snapshot_btn.setEnabled(not busy)

    def _apply_bubbles(self, items: list[BubbleOverlayItem], status: str) -> None:
        self.overlay.set_items(items)
        self.status_label.setText(status)

    def toggle_overlay_hidden(self) -> None:
        hidden = not self.overlay.hidden_by_user
        self.overlay.set_suppressed(hidden)
        self.hide_btn.setText(
            "Show Overlay (Ctrl+Opt+H)" if hidden else "Hide Overlay (Ctrl+Opt+H)"
        )

    def toggle_live_watch(self) -> None:
        self._live_active = not self._live_active
        if self._live_active:
            self._last_gray = None
            self._pending_settle = False
            self.live_btn.setObjectName("liveOn")
            self.live_btn.setText("Live Watch: ON (Ctrl+Opt+L)")
            self.live_btn.setStyle(self.live_btn.style())
            self._live_timer.start()
            self.trigger_snapshot()
        else:
            self._live_timer.stop()
            self.live_btn.setObjectName("")
            self.live_btn.setText("Live Watch: OFF (Ctrl+Opt+L)")
            self.live_btn.setStyle(self.live_btn.style())
            self.status_updated.emit("Live watch stopped.")

    def _cache_scope(self) -> tuple:
        provider = self.settings.provider
        model = self.settings.claude_model if provider == "claude" else self.settings.gemini_model
        region = tuple(self.settings.region) if self.settings.region else None
        return (
            region,
            provider,
            model,
            self.settings.translation_context.strip(),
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
                # Page is changing or scrolling: clear stale overlays on big motion and wait one tick to settle
                if diff > 0.09 and self.overlay.items:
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

    def trigger_snapshot(self) -> None:
        if self._busy:
            return
        self._save_settings_from_ui()
        self._busy = True
        self.busy_changed.emit(True)
        threading.Thread(target=self._run_capture_and_translate, daemon=True).start()

    def _run_capture_and_translate(self) -> None:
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
                self.bubbles_ready.emit(
                    cached,
                    f"Restored {len(cached)} cached bubbles ({elapsed_ms:.0f} ms cache hit).",
                )
                return

            self.status_updated.emit("Detecting speech bubbles...")
            bubbles = self.pipeline.detect_and_ocr(
                img,
                origin,
                confidence=self.settings.bubble_confidence,
            )
            t_ocr = time.perf_counter() - t0

            if not bubbles:
                self.bubbles_ready.emit([], f"No Japanese speech bubbles detected ({t_ocr:.2f}s).")
                return

            provider_label = "Claude" if self.settings.provider == "claude" else "Gemini"
            self.status_updated.emit(
                f"Found {len(bubbles)} bubbles ({t_ocr:.2f}s) • Translating with {provider_label}..."
            )

            t1 = time.perf_counter()
            translations = translate_bubbles([b.jp_text for b in bubbles], self.settings)
            t_api = time.perf_counter() - t1

            items = [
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
            self.page_cache.put(curr_gray, origin, scope, items)
            self.bubbles_ready.emit(
                items,
                f"Translated {len(items)} bubbles ({t_ocr:.2f}s OCR + {t_api:.2f}s {provider_label}).",
            )
        except Exception as exc:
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
