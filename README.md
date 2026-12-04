# Shiokaze (潮風)

A live Japanese-to-English manga translator for macOS. It captures a screen or reading region, detects speech bubbles, runs OCR locally, and draws translated English text back over each bubble.

I originally built Shiokaze in Python with PySide6 and PyTorch (archived on [`python-v0.5`](../../tree/python-v0.5)). It worked, but bundling a Python/PyTorch environment took nearly 3 GB on disk and each 2-page spread waited over 4 seconds before translation even started. I rewrote the core in Rust with MLX and a small AppKit shell, bringing the app bundle down to 197 MB (around 770 MB idle RAM with models loaded) and cutting the pre-translation wait roughly 5–6× on an M1 Pro.

## What it does

- Captures either the full screen or a dragged reading area, excluding Shiokaze's own overlay window.
- Detects panels and speech bubbles in parallel, splits 2-page spreads down the center gutter, and sorts bubbles in Japanese right-to-left order.
- Runs manga-ocr locally on Apple Silicon GPU and samples each bubble's background color and interior shape so translated text fits cleanly inside.
- Streams translations from Claude, Gemini, or a local `llama.cpp` server, showing bubbles as they arrive and keeping a 12-line rolling dialogue history across pages.
- Watches for page turns in Live Watch mode and caches previously seen pages so flipping back restores bubbles without re-running OCR or calling the LLM again.
- Lets you hide individual bubbles by hovering the cursor over them to peek at the original Japanese text.

Low-level pipeline details, model configs, and the workspace crate layout live in [docs/architecture.md](docs/architecture.md).

## Performance

Measured on a 16 GB Apple M1 Pro across five 2-page manga spreads (~20–33 bubbles per spread), averaged after warmup and excluding LLM response time:

| Stage | Python v0.5 (PyTorch MPS) | Current (Rust + MLX + CoreML) |
|---|---:|---:|
| Bubble & panel detection | 713.8 ms | 91.8 ms |
| Full 2-page OCR (manga-ocr, beam 4) | 3,552.8 ms | 644.4 ms |
| Time to Page 1 translation start | 2,224.6 ms | 370.3 ms |
| Total pre-LLM pipeline | 4,306.3 ms | 749.1 ms |
| App / runtime size on disk | 2,843 MB (.venv) | 197 MB (Shiokaze.app) |

## Requirements

- macOS 14.0+ on Apple Silicon
- Rust toolchain (`rustc` and `cargo`)
- Apple Command Line Tools (`swift` 5.10+ / `clang++`)
- MLX C++ headers and Metal library (`brew install mlx`)
- Local model weights placed under `~/Library/Application Support/Shiokaze/models/`:
  - `manga-ocr-base/` from `kha-white/manga-ocr-base` (`model.safetensors`, `vocab.txt`, `config.json`)
  - `onnx/rtdetr_v2.onnx` and `onnx/yolo26s_640_det.onnx` (exported via `scripts/export_models.py`)

## Building & running

Build the `.app` bundle and launch it:

```bash
./scripts/bundle_macos.sh
open dist/Shiokaze.app
```

On first launch, grant **Screen Recording** (and **Input Monitoring** if you want global shortcuts to work while reading in another app) in System Settings → Privacy & Security.

You can also run the headless CLI directly on an image:

```bash
MACOSX_DEPLOYMENT_TARGET=14.0 cargo build --release -p shiokaze-cli
./target/release/shiokaze-cli path/to/manga_page.png
```

Tests and bundle self-check:

```bash
MACOSX_DEPLOYMENT_TARGET=14.0 cargo test --workspace
./dist/Shiokaze.app/Contents/MacOS/Shiokaze --self-test path/to/manga_page.png
```

## Shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl + Option + Q` | Capture screen/region and translate |
| `Ctrl + Option + L` | Toggle Live Watch mode |
| `Ctrl + Option + R` | Pick a capture region (`F` for full screen, `Esc` to cancel) |
| `Ctrl + Option + H` | Hide or show the bubble overlay |

## Known limitations

- **macOS Apple Silicon only for now.** The Rust core (`shiokaze-core`) is platform-agnostic, so a Windows port is planned, but capture, Metal OCR, and the UI currently only target macOS arm64.
- **Models aren't bundled.** You still have to download `manga-ocr-base` and export the two ONNX detection models once before building or running.
- **Handwritten text and noisy SFX.** `manga-ocr` handles printed vertical and horizontal dialogue well, but stylized sound effects over busy artwork or dense furigana can still misread or get skipped.
- **Unusual panel layouts.** Non-rectangular panels or overlapping bubbles occasionally throw off the right-to-left reading order.
- **Local `llama.cpp` models vary.** Smaller local models sometimes break the flat JSON response format or struggle with multi-bubble context; see [Benchmark_Manga_Translation.md](Benchmark_Manga_Translation.md) for tested GGUF models and flags.
