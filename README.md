# Shiokaze (潮風) — True Native

Live Japanese-to-English manga speech-bubble translator rebuilt as a **True Native** desktop application (`v0.6.0-dev`) using **Rust + ONNX Runtime CoreML + C++17 MLX Metal GPU + Swift AppKit / ScreenCaptureKit** (Apple Silicon macOS first, with a shared platform-agnostic Rust core ready for Windows later).

> **Branches:**
> - **`main` (True Native `v0.6.0-dev`):** Self-contained `dist/Shiokaze.app` (**197 MB** bundle, zero Python/PyTorch/Qt runtime dependency).
> - **[`python-v0.5`](../../tree/python-v0.5):** Archived Python / PySide6 / PyTorch `v0.5.0` release.

---

## Performance (Apple M1 Pro 16 GB, Steady-State 2-Page Spreads)

| Metric | Python `v0.5.0` (PyTorch MPS FP32) | True Native (Rust + MLX + CoreML) | Improvement |
|---|---:|---:|---:|
| **Parallel Detection (RT-DETR-v2 // YOLO26s)** | `713.8 ms` *(sequential)* | **`91.8 ms`** | **7.78× faster** |
| **OCR Page 1 / Page 2 (Beam-4 `manga-ocr`)** | `1,484.9 / 2,067.9 ms` | **`272.1 / 372.3 ms`** | **~5.5× faster** |
| **Full 2-Page Spread OCR** | `3,552.8 ms` | **`644.4 ms`** | **5.51× faster** |
| **Time to Page 1 LLM Start** | `2,224.6 ms` | **`370.3 ms`** | **6.01× faster** |
| **Total Pre-LLM 2-Page Pipeline** | `4,306.3 ms` | **`749.1 ms`** | **5.75× faster** |
| **Self-Contained Runtime Footprint** | `2,843 MB` *(`.venv`)* | **`197 MB`** *(`dist/Shiokaze.app`)* | **~14.4× smaller** |

---

## Features

- **CoreML Parallel Detection & Contour Extraction:** Runs **RT-DETR-v2** (`ogkalu/comic-text-and-bubble-detector`) and **Koharu YOLO26s** (`mayocream/comic-layout-yolo26s`) in parallel via ONNX Runtime CoreML, samples bubble interior background/foreground colors, and extracts exact interior polygons (with Voronoi partitioning for conjoined bubbles).
- **MLX Metal GPU `manga-ocr`:** Executes C++17 MLX FP16 ViT + BERT-2L Beam-4 decoding (`num_beams=4`, `length_penalty=2.0`, `no_repeat_ngram_size=3`) natively on Apple Silicon GPU.
- **2-Page Spread Split & RTL Panel Ordering (`Split 2-page`):** Detects wide 2-page spread gutters and sorts panels/bubbles in Japanese right-to-left reading order, pipelining Page 1 translation over SSE while Page 2 is scanned.
- **Streaming LLM Translation (`Claude`, `Gemini`, `llama.cpp`):** Uses a pooled HTTP/2 `reqwest` client with incremental JSON-map SSE streaming (`IncrementalJsonMapParser`) and automatic non-streaming POST fallback, plus adaptive **Thinking Effort** (`Low`–`Max`), custom **Temperature**, series glossary context, and `/v1/models` discovery.
- **Rolling Dialogue History (`Reset History`):** Maintains up to 12 recent `[JP] -> [EN]` dialogue pairs across consecutive pages (including Page 1 → Page 2 spread bridging) without mutating history on cache hits.
- **Two-Layer Instant Caching:** An 8×8 grid-verified thumbnail `PageCache` restores previously read pages in milliseconds without re-running OCR or LLM calls, backed by an in-memory `TranslationCache`.
- **Native macOS Capture, Overlay & Controls:**
  - `ScreenCaptureKit` display & region capture automatically excluding Shiokaze's own PID.
  - Transparent, click-through `BubbleOverlay` (`NSWindowSharingNone`) with inscribed text-box auto-fit, layout caching, and **Hover-to-Peek** (`Hide on hover`).
  - Full-screen `RegionPicker` (`F` for Full Screen), `NSEvent` global shortcuts, menu bar tray icon, and light-mode floating control bar with **Compact / Expand** toggle.

---

## Workspace Layout

```text
shiokaze/
├── Cargo.toml                  # Rust workspace manifest
├── crates/
│   ├── shiokaze-core/          # Platform-agnostic engine (ORT detectors, layout, contours, caches, SSE translator)
│   ├── shiokaze-backend-mlx/   # Apple Silicon C++17 MLX Metal GPU manga-ocr engine
│   ├── shiokaze-ffi/           # Panic-safe C ABI library (libshiokaze_ffi.dylib + shiokaze_ffi.h)
│   └── shiokaze-cli/           # Headless CLI pipeline runner & verifier (shiokaze-cli)
├── apps/
│   └── macos/                  # SwiftPM AppKit + ScreenCaptureKit desktop shell
├── scripts/
│   ├── bundle_macos.sh         # Builds Rust FFI + Swift app -> dist/Shiokaze.app
│   └── export_models.py        # Exports RT-DETR-v2 & YOLO26s to ONNX
├── assets/fonts/Roboto/        # Bundled typesetting font
└── docs/                       # Architecture & design plans
```

---

## Prerequisites (macOS Apple Silicon)

- macOS 14.0+ on Apple Silicon
- Rust toolchain (`rustc` + `cargo`)
- Apple Command Line Tools (`swift` 5.10+ / `clang++`)
- Homebrew MLX C++ headers, library, and Metal shaders:
  ```bash
  brew install mlx
  ```
- Local model weights in `~/Library/Application Support/Shiokaze/models/`:
  - `manga-ocr-base/` (`kha-white/manga-ocr-base` safetensors + `vocab.txt` + `config.json`)
  - `onnx/rtdetr_v2.onnx` and `onnx/yolo26s_640_det.onnx` (exported via `scripts/export_models.py`)

---

## Build, Launch & CLI Usage

### Build & Launch the macOS App

```bash
./scripts/bundle_macos.sh
open dist/Shiokaze.app
```

*(On first use, grant **Screen Recording** — and **Input Monitoring** for background global hotkeys — in macOS **System Settings → Privacy & Security**.)*

### Headless CLI Runner

```bash
MACOSX_DEPLOYMENT_TARGET=14.0 cargo build --release -p shiokaze-cli
./target/release/shiokaze-cli path/to/manga_page.png
```

---

## Shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl + Option + Q` | Snapshot: capture screen/region & translate into bubbles |
| `Ctrl + Option + L` | Toggle Live Auto-Watch mode |
| `Ctrl + Option + R` | Drag a custom capture region (`F` for Full Screen, `Esc` to cancel) |
| `Ctrl + Option + H` | Hide / show translated bubble overlay |

---

## Testing & Self-Test

```bash
MACOSX_DEPLOYMENT_TARGET=14.0 cargo test --workspace
./dist/Shiokaze.app/Contents/MacOS/Shiokaze --self-test path/to/manga_page.png
```
