"""In-memory thumbnail-based page cache to restore previously read manga pages instantly."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .overlay import BubbleOverlayItem


def _coarse_signature(gray: np.ndarray) -> np.ndarray:
    """Compute a fast 8x8 block-mean signature (64 ints) for cheap candidate pre-filtering."""
    h, w = gray.shape
    bh = max(1, h // 8)
    bw = max(1, w // 8)
    trimmed = gray[: bh * 8, : bw * 8]
    return trimmed.reshape(8, bh, 8, bw).mean(axis=(1, 3)).astype(np.int16)


def _frames_match(
    curr_gray: np.ndarray,
    curr_sig: np.ndarray,
    cached_gray: np.ndarray,
    cached_sig: np.ndarray,
    max_global_diff: float = 0.005,
    max_cell_diff: float = 0.06,
) -> bool:
    """Return True if two downsampled frames represent the same page (ignoring minor cursor/HUD jitter)."""
    if curr_gray.shape != cached_gray.shape:
        return False

    # Fast coarse rejection before full-thumbnail comparison
    if np.abs(curr_sig - cached_sig).max() > 18:
        return False

    diff_mask = np.abs(curr_gray.astype(np.int16) - cached_gray.astype(np.int16)) > 12
    if float(diff_mask.mean()) > max_global_diff:
        return False

    # Check an 8x8 spatial grid so a single changed speech bubble cannot slip under global threshold
    h, w = diff_mask.shape
    bh = max(1, h // 8)
    bw = max(1, w // 8)
    grid = diff_mask[: bh * 8, : bw * 8].reshape(8, bh, 8, bw)
    cell_diffs = grid.mean(axis=(1, 3))
    return float(cell_diffs.max()) <= max_cell_diff


@dataclass
class _CachedPage:
    scope: tuple
    origin: tuple[int, int]
    thumb_u8: np.ndarray
    sig: np.ndarray
    items: list[BubbleOverlayItem]


class PageCache:
    """Thread-safe bounded LRU cache mapping downsampled page thumbnails to overlay items."""

    def __init__(self, max_entries: int = 64) -> None:
        self._max = max_entries
        self._lock = threading.Lock()
        self._entries: OrderedDict[int, _CachedPage] = OrderedDict()
        self._next_id = 1

    @staticmethod
    def _to_u8(gray: np.ndarray) -> np.ndarray:
        return np.clip(gray, 0, 255).astype(np.uint8, copy=True)

    def lookup(
        self,
        curr_gray: np.ndarray,
        origin: tuple[int, int],
        scope: tuple,
    ) -> list[BubbleOverlayItem] | None:
        """Return cached overlay items for a matching thumbnail & scope, promoting LRU order."""
        curr_sig = _coarse_signature(curr_gray)
        with self._lock:
            for key in reversed(list(self._entries.keys())):
                entry = self._entries[key]
                if entry.scope != scope or entry.origin != origin:
                    continue
                if _frames_match(curr_gray, curr_sig, entry.thumb_u8, entry.sig):
                    self._entries.move_to_end(key)
                    return list(entry.items)
        return None

    def put(
        self,
        curr_gray: np.ndarray,
        origin: tuple[int, int],
        scope: tuple,
        items: list[BubbleOverlayItem],
    ) -> None:
        """Store a non-empty page result in the LRU cache, replacing any matching entry."""
        if not items:
            return
        thumb_u8 = self._to_u8(curr_gray)
        sig = _coarse_signature(thumb_u8)
        with self._lock:
            for key in list(self._entries.keys()):
                entry = self._entries[key]
                if (
                    entry.scope == scope
                    and entry.origin == origin
                    and _frames_match(thumb_u8, sig, entry.thumb_u8, entry.sig)
                ):
                    del self._entries[key]
                    break

            self._entries[self._next_id] = _CachedPage(
                scope=scope,
                origin=origin,
                thumb_u8=thumb_u8,
                sig=sig,
                items=list(items),
            )
            self._next_id += 1
            while len(self._entries) > self._max:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
