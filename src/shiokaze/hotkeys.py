"""Native macOS global & local hotkeys via AppKit NSEvent (Control + Option + letter).

Uses AppKit monitors on Qt's main Cocoa run loop rather than pynput's background
CGEventTap thread, avoiding PyObjC/GIL SIGSEGV crashes on macOS.
"""

from __future__ import annotations

import sys

from PySide6.QtCore import QObject, Signal

# macOS virtual key codes (layout-independent) for Q, L, H, R
_KEYCODE_MAP = {
    12: "q",
    37: "l",
    4: "h",
    15: "r",
}


class GlobalHotkeys(QObject):
    """Emits Qt signals when Control+Option shortcuts are pressed anywhere on macOS."""

    snapshot = Signal()
    toggle_live = Signal()
    toggle_hide = Signal()
    pick_region = Signal()
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._global_monitor = None
        self._local_monitor = None

    def _handle_event(self, event) -> None:
        try:
            from AppKit import NSEventModifierFlagControl, NSEventModifierFlagOption

            flags = int(event.modifierFlags())
            required = int(NSEventModifierFlagControl) | int(NSEventModifierFlagOption)
            if (flags & required) != required:
                return

            letter = _KEYCODE_MAP.get(int(event.keyCode()))
            if not letter:
                chars = (event.charactersIgnoringModifiers() or "").lower()
                if chars in ("q", "l", "h", "r"):
                    letter = chars

            if letter == "q":
                self.snapshot.emit()
            elif letter == "l":
                self.toggle_live.emit()
            elif letter == "h":
                self.toggle_hide.emit()
            elif letter == "r":
                self.pick_region.emit()
        except Exception:
            pass

    def start(self) -> None:
        if sys.platform != "darwin":
            return
        if self._global_monitor is not None:
            return
        try:
            from AppKit import NSEvent, NSEventMaskKeyDown

            def on_global(event) -> None:
                self._handle_event(event)

            def on_local(event):
                self._handle_event(event)
                return event

            self._global_monitor = (
                NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
                    NSEventMaskKeyDown, on_global
                )
            )
            self._local_monitor = NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
                NSEventMaskKeyDown, on_local
            )
        except Exception as exc:
            self.stop()
            self.failed.emit(str(exc))

    def stop(self) -> None:
        if sys.platform != "darwin":
            return
        try:
            from AppKit import NSEvent

            if self._global_monitor is not None:
                NSEvent.removeMonitor_(self._global_monitor)
                self._global_monitor = None
            if self._local_monitor is not None:
                NSEvent.removeMonitor_(self._local_monitor)
                self._local_monitor = None
        except Exception:
            pass
