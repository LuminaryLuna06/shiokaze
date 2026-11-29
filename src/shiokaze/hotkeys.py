"""Global macOS hotkeys using pynput (Control + Option + letter)."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal


class GlobalHotkeys(QObject):
    """Emits Qt signals when global Control+Option shortcuts are pressed."""

    snapshot = Signal()
    toggle_live = Signal()
    toggle_hide = Signal()
    pick_region = Signal()
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._listener = None

    @staticmethod
    def _letter(key) -> str | None:
        char = getattr(key, "char", None)
        if char and len(char) == 1 and char.isprintable():
            return char.lower()
        vk = getattr(key, "vk", None)
        if vk is not None and 65 <= vk <= 90:
            return chr(vk).lower()
        # macOS Carbon virtual key codes for Q/L/H/R when modifiers suppress char
        mac_vk = {12: "q", 37: "l", 4: "h", 15: "r"}
        if vk in mac_vk:
            return mac_vk[vk]
        return None

    def start(self) -> None:
        if self._listener is not None:
            return
        try:
            from pynput import keyboard

            held: set[str] = set()
            handlers = {
                "q": self.snapshot.emit,
                "l": self.toggle_live.emit,
                "h": self.toggle_hide.emit,
                "r": self.pick_region.emit,
            }

            def modifier_kind(key) -> str | None:
                name = getattr(key, "name", "")
                if name.startswith("ctrl"):
                    return "ctrl"
                if name.startswith("alt"):
                    return "alt"
                return None

            def on_press(key) -> None:
                mod = modifier_kind(key)
                if mod:
                    held.add(mod)
                elif held >= {"ctrl", "alt"}:
                    fn = handlers.get(self._letter(key))
                    if fn:
                        fn()

            def on_release(key) -> None:
                mod = modifier_kind(key)
                if mod:
                    held.discard(mod)

            self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
            self._listener.daemon = True
            self._listener.start()
        except Exception as exc:
            self._listener = None
            self.failed.emit(str(exc))

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
