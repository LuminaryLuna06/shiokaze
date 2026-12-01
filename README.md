# Shiokaze (潮風)

Live macOS Japanese-to-English manga speech-bubble translator (`v0.4.2`).

**Shiokaze** captures your screen or selected reading region, detects speech-bubble text blocks and free-standing text locally using **RT-DETR-v2** (`ogkalu/comic-text-and-bubble-detector`) + **`manga-ocr`** on Apple **MPS**, translates dialogue in context with **Claude** or **Gemini**, and paints opaque, auto-fitted English translations directly over the original text via a transparent, click-through macOS overlay.

## Features
- **In-Bubble Replacement:** Samples each bubble's interior background color, extracts exact bubble interior contours (with Voronoi partitioning for conjoined bubbles), and dynamically scales English text to fit inside the bubble polygon.
- **2-Page Spread & Panel Detection (`Split 2-page`):** Detects wide 2-page spreads at the center gutter and individual comic panel frames via OpenCV, sorting bubbles panel-by-panel in Japanese right-to-left order and displaying Page 1 (Right) immediately while Page 2 (Left) translates in parallel.
- **Hover-to-Peek (`Hide on hover`):** Move the cursor over any translated bubble to temporarily reveal the original Japanese artwork/text underneath while keeping the overlay click-through.
- **Translation Context & Pronoun Guide:** Add persistent series notes (character names, genders, honorifics, tone) to keep pronouns and addressing consistent across pages.
- **Model Thinking Effort & Temperature:** Configure reasoning effort (`Low` / `Medium` / `High` / `Max` — mapped to Claude adaptive `output_config.effort`, Gemini 3 `thinkingLevel`, and Gemini 2.5 `thinkingBudget`) or custom `Temperature` (automatically enabled only when Thinking is off).
- **Two-Layer Instant Cache:** A thumbnail-based `PageCache` restores previously read pages in milliseconds without re-running OCR or LLM calls, backed by an in-memory translation LRU cache.
- **Floating Light UI & Compact Mode:** Always-on-top control bar that stays visible across Spaces and full-screen readers, with a **Compact / Expand** toggle for minimal reading distraction and instant bubble clearing on page changes.
- **Snapshot & Live Watch Modes:** Translate on demand with a global shortcut or enable **Live Watch** to automatically clear old bubbles on page turns and re-translate once settled.
- **Self-Excluding Overlay:** Uses `NSWindowSharingNone` on macOS so screen captures never re-read Shiokaze's own overlays or control panel.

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

On first run, RT-DETR speech-bubble weights and `manga-ocr` weights are downloaded automatically to the local model cache (`~/Library/Application Support/Shiokaze/models/` or Hugging Face cache). Grant **Screen Recording** (and **Input Monitoring** for global hotkeys) in macOS *System Settings → Privacy & Security*.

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
