# Shiokaze (潮風)

Live macOS Japanese-to-English manga speech-bubble translator.

**Shiokaze** captures your screen or selected reading region, detects speech-bubble text blocks and free-standing text locally using **RT-DETR-v2** (`ogkalu/comic-text-and-bubble-detector`) + **`manga-ocr`** on Apple **MPS**, translates full-page dialogue in context with **Claude** or **Gemini**, and paints opaque, auto-fitted English translations directly over the original text via a transparent, click-through macOS overlay.

## Features
- **In-Bubble Replacement:** Samples each bubble's interior background color, covers the original Japanese text cleanly while keeping comic ink borders intact, and dynamically scales English text to fit inside the bubble polygon.
- **Snapshot & Live Watch Modes:** Translate on demand with a global shortcut or enable **Live Watch** to automatically re-translate when you scroll or turn pages.
- **Self-Excluding Overlay:** Uses `NSWindowSharingNone` on macOS so screen captures never re-read Shiokaze's own overlays.
- **Claude & Gemini Batch Context:** Orders bubbles right-to-left (Japanese manga reading order) and translates all bubbles on a page in a single contextual request with in-memory LRU caching.

## Requirements
- macOS (Apple Silicon recommended for MPS acceleration)
- Python 3.11 – 3.13
- An Anthropic (Claude) or Google (Gemini) API key

## Installation

```bash
git clone https://github.com/LuminaryLuna06/shiokaze.git
cd shiokaze
uv venv -p 3.12
uv pip install -e .
```

Run the app:

```bash
.venv/bin/shiokaze
```

On first run, YOLO speech-bubble weights and `manga-ocr` weights are downloaded automatically to `~/Library/Application Support/Shiokaze/models/`. Grant **Screen Recording** (and **Input Monitoring** for global hotkeys) in macOS *System Settings → Privacy & Security*.

## Shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl + Option + Q` | Snapshot: capture screen/region & translate into bubbles |
| `Ctrl + Option + L` | Toggle Live Auto-Watch mode |
| `Ctrl + Option + R` | Drag a custom capture region (`F` for full screen) |
| `Ctrl + Option + H` | Hide / show translated bubble overlay |

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
