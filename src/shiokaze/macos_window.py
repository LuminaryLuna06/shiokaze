"""macOS-specific window utilities and screen capture helpers."""

from __future__ import annotations

import sys

import mss
import numpy as np
from PIL import Image
from PySide6.QtGui import QGuiApplication

IS_MAC = sys.platform == "darwin"


def _ns_window(widget):
    """Return the underlying Cocoa NSWindow for a Qt widget on macOS."""
    if not IS_MAC or QGuiApplication.platformName() != "cocoa":
        return None
    import objc

    view = objc.objc_object(c_void_p=int(widget.winId()))
    return view.window()


def hide_from_capture(widget, hidden: bool = True) -> None:
    """Exclude widget from screenshots so Shiokaze never re-captures its own overlays."""
    try:
        win = _ns_window(widget)
        if win is not None:
            win.setSharingType_(0 if hidden else 1)  # NSWindowSharingNone / ReadOnly
    except Exception:
        pass


def configure_overlay_window(widget) -> None:
    """Keep overlay floating above all Spaces and full-screen reader apps on macOS."""
    try:
        win = _ns_window(widget)
        if win is not None:
            win.setHidesOnDeactivate_(False)
            win.setCanHide_(False)
            win.setHasShadow_(False)
            win.setCollectionBehavior_((1 << 0) | (1 << 4) | (1 << 8))
            win.setLevel_(25)  # NSStatusWindowLevel
    except Exception:
        pass


def configure_control_window(widget, always_on_top: bool = True) -> None:
    """Keep the control window visible across Spaces/outside clicks when `always_on_top` is enabled."""
    try:
        win = _ns_window(widget)
        if win is None:
            return
        win.setHidesOnDeactivate_(False)
        if always_on_top:
            # Join all Spaces + appear over full-screen readers without hiding on outside clicks
            win.setCollectionBehavior_((1 << 0) | (1 << 8))
            win.setLevel_(25)  # NSStatusWindowLevel
        else:
            win.setCollectionBehavior_(0)
            win.setLevel_(0)  # NSNormalWindowLevel
    except Exception:
        pass


def capture_screen(
    region: list[int] | None = None,
) -> tuple[Image.Image, tuple[int, int]]:
    """Capture the given [left, top, width, height] region or the primary display.

    Returns (RGB PIL.Image, (origin_x, origin_y)) in logical screen coordinates.
    """
    with mss.MSS() as sct:
        if region and len(region) == 4 and region[2] > 10 and region[3] > 10:
            monitor = {
                "left": int(region[0]),
                "top": int(region[1]),
                "width": int(region[2]),
                "height": int(region[3]),
            }
        else:
            monitor = sct.monitors[1]
        shot = sct.grab(monitor)
        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        return img, (int(monitor["left"]), int(monitor["top"]))


def downsample_gray(img: Image.Image, max_side: int = 240) -> np.ndarray:
    """Return a fast downsampled grayscale array for cheap change detection."""
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    small = img.resize(
        (max(16, int(w * scale)), max(16, int(h * scale))), Image.Resampling.BILINEAR
    )
    return np.asarray(small.convert("L"), dtype=np.int16)


def frame_diff_ratio(prev_gray: np.ndarray | None, curr_gray: np.ndarray) -> float:
    """Return fraction of pixels (0.0..1.0) that changed meaningfully between two frames."""
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return 1.0
    diff = np.abs(curr_gray - prev_gray)
    return float((diff > 12).mean())
