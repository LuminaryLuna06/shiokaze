# Shiokaze (潮風) — True Native macOS App

True Native **Apple Silicon macOS** desktop application (`0.6.0-dev`) built with **Rust + ONNX Runtime CoreML + C++17 MLX Metal GPU + Swift AppKit / ScreenCaptureKit**.

> **Status on `main`:**
> - **Full True Native macOS Desktop App (`dist/Shiokaze.app`):** Native floating control panel, menu bar tray icon, `ScreenCaptureKit` self-excluding screen/region capture, click-through `BubbleOverlay` (`NSWindowSharingNone` + hover-to-peek), `RegionPicker`, global hotkeys (`⌃⌥Q/L/H/R`), HTTP/2 SSE streaming (`Claude` / `Gemini` / `llama.cpp`), `PageCache`, `TranslationCache`, rolling dialogue history, CoreML detectors, and MLX Metal GPU `manga-ocr` (**197 MB** self-contained bundle with zero Python runtime dependency).
> - **Legacy Python `v0.5.0`:** Preserved intact on the [`python-v0.5`](../../tree/python-v0.5) branch.

---

## Workspace Layout

```text
shiokaze/
├── Cargo.toml                  # Workspace manifest
├── crates/
│   ├── shiokaze-core/          # Core engine (config, page/translation caches, SSE translator, ORT detectors, layout, contours)
│   ├── shiokaze-backend-mlx/   # Apple Silicon C++17 MLX Metal GPU manga-ocr engine
│   ├── shiokaze-ffi/           # C ABI dynamic library (libshiokaze_ffi.dylib + shiokaze_ffi.h)
│   └── shiokaze-cli/           # Headless CLI verification tool (shiokaze-cli)
├── apps/
│   └── macos/                  # SwiftPM AppKit + ScreenCaptureKit desktop shell
├── scripts/
│   ├── bundle_macos.sh         # Builds Rust FFI + Swift app -> self-contained dist/Shiokaze.app
│   └── export_models.py        # ONNX export helper for RT-DETR-v2 & YOLO26s
└── assets/fonts/Roboto/        # Bundled clean typesetting font
```

---

## Prerequisites (macOS Apple Silicon)

- macOS 14.0+ on Apple Silicon
- Rust toolchain (`rustc` + `cargo`)
- Apple Command Line Tools (`swift` 5.10+ / `clang++`)
- Homebrew MLX C++ library & Metal shaders:
  ```bash
  brew install mlx
  ```
- Local models in `~/Library/Application Support/Shiokaze/models/`:
  - `manga-ocr-base/` (`kha-white/manga-ocr-base`)
  - `onnx/rtdetr_v2.onnx` and `onnx/yolo26s_640_det.onnx` (exported via `scripts/export_models.py`)

---

## Build & Launch

Build the self-contained macOS `.app` bundle (`dist/Shiokaze.app`):

```bash
./scripts/bundle_macos.sh
```

Launch the app:

```bash
open dist/Shiokaze.app
```

*(On first capture, grant **Screen Recording** — and **Input Monitoring** if needed for background hotkeys — in macOS **System Settings → Privacy & Security**.)*

Run Rust workspace unit tests & bundled app self-test:

```bash
MACOSX_DEPLOYMENT_TARGET=14.0 cargo test --workspace
./dist/Shiokaze.app/Contents/MacOS/Shiokaze --self-test path/to/manga_page.png
```
