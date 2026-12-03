# Shiokaze (潮風) — True Native Core

True Native macOS (Apple Silicon first, Windows later) rewrite of **Shiokaze**, transitioning the pre-LLM computer vision and OCR pipeline from Python/PyTorch/Qt into **Rust + ONNX Runtime CoreML + C++17 MLX Metal GPU**.

> **Project Status (`0.6.0-dev` on `main`):**
> - **Ready today on `main`:** Verified headless pre-LLM core engine (`shiokaze-cli`) — parallel RT-DETR-v2 + YOLO26s detection via ONNX Runtime CoreML, 2-page spread detection & RTL reading order, async bubble contour/color extraction, and batched Beam-4 `manga-ocr` via C++17 MLX FP16 Metal GPU (**~370 ms** Page-1-to-LLM, **~749 ms** 2-page spread on Apple M1 Pro).
> - **Not built yet on `main`:** Desktop GUI shell (`apps/macos` SwiftPM AppKit overlay, `ScreenCaptureKit` capture, region picker, global hotkeys, floating bar) and native HTTP/2 SSE LLM translator/cache/`shiokaze-ffi` bridge.
> - **Runnable Desktop App (`v0.5.0`):** Preserved intact on the [`python-v0.5`](../../tree/python-v0.5) branch.

---

## Workspace Layout

```text
shiokaze/
├── Cargo.toml                  # Workspace manifest
├── crates/
│   ├── shiokaze-core/          # Platform-agnostic Rust core (ORT CoreML detectors, layout, contours, OCR traits)
│   ├── shiokaze-backend-mlx/   # Apple Silicon C++17 MLX Metal GPU manga-ocr engine
│   └── shiokaze-cli/           # Headless CLI runner & verifier (shiokaze-cli)
├── scripts/
│   └── export_models.py        # ONNX export utility for RT-DETR-v2 & YOLO26s
└── docs/                       # Design plans and notes
```

Upcoming modules on `main`:
- `crates/shiokaze-core` translator/cache/config (`reqwest` HTTP/2 SSE + `PageCache` + `TranslationCache` + rolling dialogue history)
- `crates/shiokaze-ffi` C ABI bridge
- `apps/macos` SwiftPM AppKit desktop app (`ScreenCaptureKit`, click-through `BubbleOverlay` with `NSWindowSharingNone`, `RegionPicker`, global hotkeys)

---

## Prerequisites (macOS Apple Silicon)

- Rust toolchain (`rustc` + `cargo`)
- Apple Command Line Tools (`clang++`)
- **MLX C++ headers & `libmlx.dylib`**:
  ```bash
  brew install mlx
  ```
  *(Alternatively, set `MLX_PREFIX` to any prefix containing `include/mlx/mlx.h` and `lib/libmlx.dylib`.)*
- Local models in `~/Library/Application Support/Shiokaze/models/`:
  - `manga-ocr-base/` (Hugging Face `kha-white/manga-ocr-base`)
  - `onnx/rtdetr_v2.onnx` and `onnx/yolo26s_640_det.onnx` (exported via `scripts/export_models.py`)

---

## Build & Run

Run unit tests:

```bash
MACOSX_DEPLOYMENT_TARGET=14.0 cargo test --workspace
```

Build release CLI:

```bash
MACOSX_DEPLOYMENT_TARGET=14.0 cargo build --release -p shiokaze-cli
```

Run headless detection + RTL layout + MLX OCR on a manga image or 2-page spread:

```bash
./target/release/shiokaze-cli path/to/manga_page.png
```
