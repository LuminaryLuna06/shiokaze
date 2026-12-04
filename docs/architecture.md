# Shiokaze Architecture & Implementation Notes

This document holds the low-level pipeline details, model configurations, and workspace layout for Shiokaze (`v0.6.0-dev`).

## Processing Pipeline

1. **Screen Capture & Overlay (`apps/macos`)**
   - `ScreenCapture` uses `ScreenCaptureKit` (`SCScreenshotManager.captureImage`) to grab either the main display or a user-selected region while excluding Shiokaze's own PID.
   - `BubbleOverlayController` renders translations into a transparent, click-through `NSWindow` (`ignoresMouseEvents = true`, `sharingType = .none` when `hide_from_capture` is enabled).
   - `BubbleOverlayView` computes an inscribed text box inside each bubble polygon, binary/step-fits the `Roboto` font size (`min_font_size`–`max_font_size`) with word-wrapping and hyphenation fallback, caches layouts, and hides individual bubbles under the cursor when `Hide on hover` is enabled.
   - `AppDelegate` runs a live-watch timer (`live_interval_ms`, clamped to `>= 250 ms`) with an in-flight guard (`liveCheckInFlight`) and calls `check_live_frame` on a serial `workerQueue` before triggering a full capture/OCR pass.

2. **Parallel Detection (`crates/shiokaze-core/src/detectors_ort.rs`)**
   - `OrtDetectors` runs two ONNX Runtime sessions in parallel via `std::thread::scope`, both backed by the CoreML execution provider (`ModelFormat::MLProgram`):
     - **RT-DETR-v2** (`rtdetr_v2.onnx`, exported from `ogkalu/comic-text-and-bubble-detector`, `ComputeUnits::All`): detects `bubble` containers, `text_bubble`, and `text_free` regions at `640×640`.
     - **YOLO26s** (`yolo26s_640_det.onnx`, exported from `mayocream/comic-layout-yolo26s`, `ComputeUnits::CPUAndNeuralEngine`): detects comic panel frames at `640×640`.

3. **Spread Splitting & RTL Reading Order (`crates/shiokaze-core/src/layout.rs`)**
   - When `split_two_page_spread` is enabled, `detect_spread_split` inspects the central vertical strip (`38%`–`62%` of image width) for a low-variance, text-free gutter and splits candidates into right page (read first) and left page (read second).
   - `sort_panels_xy_rtl` and `sort_bubbles_with_panels` apply recursive XY-cut partitioning and right-to-left band sorting (`xy_cut_rtl` + `sort_bands_rtl`) to approximate Japanese manga reading order.

4. **MLX Metal GPU OCR (`crates/shiokaze-backend-mlx/cpp/mlx_ocr_bridge.cpp`)**
   - Runs `kha-white/manga-ocr-base` (`model.safetensors`) directly in C++17 on Apple Silicon GPU via MLX:
     - **Encoder**: FP16 ViT (`12` layers, `768` hidden, `12` heads, `224×224` grayscale-replicated inputs normalized to `[-1, 1]`), compiled with `mx::compile` and evaluated before decoding starts.
     - **Decoder**: 2-layer BERT decoder with Beam-4 search (`kNumBeams = 4`, `kTopCand = 24`, `kLengthPenalty = 2.0`, `kNoRepeatNgram = 3`, `kMaxLen = 128`).
   - Crops are area-sorted before inference (`preprocess_crops` + area sort in `engine.rs`) so similar text lengths finish together during dynamic beam compaction.
   - **Memory controls**: `mx::set_cache_limit(128 MB)` caps MLX's Metal `BufferCache` (avoiding the 16 GB+ default on unified memory), `infer_batch` chunks large pages at `kMaxBatch = 16`, and `mx::synchronize(); mx::clear_cache();` runs after warmup and each sub-batch. On a 16 GB M1 Pro, idle app footprint stays around ~770 MB and active bursts peak under ~1.85 GB.

5. **Color Sampling & Bubble Contours (`crates/shiokaze-core/src/contour.rs`)**
   - `sample_bubble_colors` takes the median RGB inside each text box and chooses light or dark text foreground based on luma (`>= 135.0`).
   - For bubbles inside a detected container (`!is_free_text`), `extract_bubble_contour` runs 8-connectivity flood fill over background-matching pixels, partitions overlapping/conjoined bubbles using Voronoi distance to neighboring text boxes, and samples a 24-ray interior polygon.

6. **Streaming LLM Translation & History (`crates/shiokaze-core/src/translator.rs`)**
   - `Translator` supports `claude` (Anthropic Messages API), `gemini` (Google Generative Language API), and `llamacpp` (OpenAI-compatible `/v1/chat/completions` + `/v1/models` discovery) using a pooled `reqwest::blocking::Client`.
   - Page 1 and Page 2 of a spread are pipelined: Page 1 starts streaming over SSE as soon as its OCR finishes while Page 2 is scanned.
   - `IncrementalJsonMapParser` extracts completed `"<id>": "<text>"` entries mid-stream so bubbles appear on screen as they arrive, falling back to non-streaming POST (`post_json`) if streaming fails.
   - Supports series glossary/pronoun context (`translation_context`), adaptive `thinking_enabled` / `thinking_effort` (`low`–`max`), custom `temperature`, and a rolling 12-pair `[JP] -> [EN]` dialogue history (`dialogue_history`) that bridges Page 1 → Page 2 on spreads.

7. **Two-Layer Caching (`crates/shiokaze-core/src/page_cache.rs`, `translator.rs`)**
   - `PageCache`: 64-entry LRU keyed by settings scope + window origin + `240 px` max-side grayscale thumbnail (`fast_downsample_gray`). Matches require both global pixel diff `<= 0.5%` and max 8×8 grid cell diff `<= 6%` (`frames_match`), avoiding stale hits when a single bubble changes. Cache hits do not mutate dialogue history.
   - `TranslationCache`: 256-entry LRU keyed by provider, endpoint, model, context, history slice, thinking/temperature settings, and Japanese text array.

## Workspace Layout

```text
shiokaze/
├── Cargo.toml                  # Rust workspace manifest
├── crates/
│   ├── shiokaze-core/          # ORT detectors, layout, contours, caches, SSE translator
│   ├── shiokaze-backend-mlx/   # C++17 MLX Metal GPU manga-ocr engine
│   ├── shiokaze-ffi/           # C ABI library (libshiokaze_ffi.dylib + shiokaze_ffi.h)
│   └── shiokaze-cli/           # Headless CLI pipeline runner (shiokaze-cli)
├── apps/
│   └── macos/                  # SwiftPM AppKit + ScreenCaptureKit desktop app
├── scripts/
│   ├── bundle_macos.sh         # Builds Rust FFI + Swift app -> dist/Shiokaze.app
│   └── export_models.py        # Exports RT-DETR-v2 & YOLO26s to ONNX
├── assets/fonts/Roboto/        # Bundled typesetting font
└── docs/                       # Architecture & planning docs
```
