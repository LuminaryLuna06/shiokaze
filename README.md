# Shiokaze (潮風)

Live macOS Japanese-to-English manga speech-bubble translator (`v0.5.0`).

**Shiokaze** captures your screen or selected reading region, detects speech-bubble and free-standing text blocks locally with **RT-DETR-v2** (`ogkalu/comic-text-and-bubble-detector`), detects manga panel frames with **Koharu YOLO26s** (`mayocream/comic-layout-yolo26s`), and runs OCR with **`manga-ocr`** on Apple **MPS**, translates dialogue in context with **Claude**, **Gemini**, or local **`llama.cpp`**, and paints opaque, auto-fitted English translations directly over the original text via a transparent, click-through macOS overlay.

## Features
- **RT-DETR-v2 Text & Bubble Detection + In-Bubble Replacement:** Uses `ogkalu/comic-text-and-bubble-detector` + `manga-ocr` for high-recall speech-bubble and free-text detection, samples each bubble's interior background color, extracts exact interior contours (with Voronoi partitioning for conjoined bubbles), and caches fitted bubble layouts on `BubbleOverlay` during streaming.
- **2-Page Spread & YOLO26s Panel Ordering (`Split 2-page`):** Detects wide 2-page spreads at the center gutter and individual panel frames using `mayocream/comic-layout-yolo26s` (with OpenCV fallback), sorting bubbles panel-by-panel in Japanese right-to-left order and displaying Page 1 (Right) immediately while Page 2 (Left) translates in parallel.
- **Rolling Dialogue History (`Reset History`):** Maintains a rolling session buffer of recent `[JP] -> [EN]` dialogue pairs (up to 12 pairs) across consecutive pages—including Page 1 → Page 2 spread bridging—to keep pronouns and tone consistent without mutating history on `PageCache` hits. Automatically clears when changing the capture region or translation context, or manually via **Reset History**.
- **Streaming Translation with Resilient Fallback:** Streams bubble-by-bubble translations over SSE for Claude, Gemini, and `llama.cpp`, automatically falling back to a standard non-streaming POST request if an SSE stream disconnects or returns incomplete JSON.
- **Hover-to-Peek (`Hide on hover`):** Move the cursor over any translated bubble to temporarily reveal the original Japanese artwork/text underneath while keeping the overlay click-through.
- **Translation Context & Pronoun Guide:** Add persistent series notes (character names, genders, honorifics, tone) to keep pronouns and addressing consistent across pages.
- **Cloud & Local `llama.cpp` Support:** Supports Anthropic Claude, Google Gemini, and OpenAI-compatible `llama.cpp` endpoints (`/v1/chat/completions` + `/v1/models` discovery), plus adaptive **Thinking Effort** (`Low` / `Medium` / `High` / `Max`) and custom **Temperature** (automatically enabled when Thinking is off and supported by the model).
- **Two-Layer Instant Cache:** A thumbnail-based `PageCache` restores previously read pages in milliseconds without re-running OCR or LLM calls, backed by an in-memory translation LRU cache.
- **Floating Light UI & Compact Mode:** Always-on-top control bar that stays visible across Spaces and full-screen readers, with a **Compact / Expand** toggle for minimal reading distraction and instant bubble clearing on page changes.
- **Snapshot & Live Watch Modes:** Translate on demand with a global shortcut or enable **Live Watch** to automatically clear old bubbles on page turns and re-translate once settled.
- **Self-Excluding Overlay:** Uses `NSWindowSharingNone` on macOS so screen captures never re-read Shiokaze's own overlays or control panel.

## Requirements
- macOS (Apple Silicon recommended for MPS acceleration)
- Python 3.11 – 3.13
- An Anthropic (Claude) API key, a Google (Gemini) API key, or a local/remote `llama.cpp` server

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

On first run, RT-DETR speech-bubble weights (`ogkalu/comic-text-and-bubble-detector`), Koharu YOLO26s panel detector weights (`mayocream/comic-layout-yolo26s`), and `manga-ocr` weights are downloaded automatically to the local model cache (`~/Library/Application Support/Shiokaze/models/` or Hugging Face cache). Grant **Screen Recording** (and **Input Monitoring** for global hotkeys) in macOS *System Settings → Privacy & Security*.

## Project Structure

- `src/shiokaze/app.py` — `ShiokazeWindow` control panel, capture/translate coordination, rolling dialogue history, and Live Watch loop
- `src/shiokaze/styles.py` — `APP_STYLESHEET`, `ChevronComboBox`, and `make_tray_icon` UI styling primitives
- `src/shiokaze/pipeline.py` — `BubblePipeline` (`ogkalu` RT-DETR-v2 text/bubble detection, `mayocream/comic-layout-yolo26s` panel detection, RTL sorting, bubble contour extraction, `manga-ocr`)
- `src/shiokaze/translator.py` — `translate_bubbles`, `TranslationCache`, SSE streaming + POST fallback for Claude, Gemini, and `llama.cpp`
- `src/shiokaze/overlay.py` — `BubbleOverlay` click-through window with hover-to-peek and cached bubble text layout
- `src/shiokaze/page_cache.py` — `PageCache` thumbnail-based instant page cache
- `src/shiokaze/config.py` — `Settings` persistence and local model path resolution
- `src/shiokaze/region_picker.py` — `RegionPicker` screen capture region selector
- `src/shiokaze/hotkeys.py` — `GlobalHotkeys` macOS global shortcut listener
- `src/shiokaze/macos_window.py` — macOS screen capture and `NSWindowSharingNone` helpers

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
