<p align="left">
  <img src="rawsuite-develop-app/resources/icons/rawsuite-develop-128.png" alt="RawSuite: Develop" width="72" />
</p>

# RawSuite: Develop

A fast, non-destructive, scene-referred RAW photo editor written in Rust using `wgpu` compute shaders and `eframe`/`egui`.

## Key Features

- **Scene-Referred GPU Pipeline (`wgpu`)**: Fused CAT16 white balance & working color space (Linear Rec.2020 / ACEScg), exposure, contrast, highlights/shadows/whites/blacks, clarity, dehaze, texture, structure, grain, vignette, tone curve, and AgX / Sigmoid / Neutral tone mapping.
- **Ordered Edit Pipeline Layers & Masking**: Reorderable, toggleable, renameable `Develop`, `AI Denoise`, and `AI Sharpen` layers (`EditLayer`) with per-layer mask assignments. Includes source-aligned brush masks, point-prompted `AI Select` (MobileSAM with cached encoder embeddings), semantic `Detect Subject` / `Detect Sky` / `Detect Background` (UPerNet ADE20K), mask merging, delete confirmation, and green/red overlays. See [Layers Guide](docs/layers-pipeline.md) and [Masks Guide](docs/masks-guide.md).
- **AI Denoise & AI Sharpen (DirectML GPU / CPU)**: Multi-layer, multi-model RAW restoration via bundled ONNX Runtime (DirectML GPU with automatic CPU fallback when no hardware GPU is present) with Auto Mode calibration, strength sliders (`0–2000%` denoise, `0–500%` sharpen), global viewport preview progress overlay, cancellation, and full-resolution tiled export. Includes `SCUNet GAN`, `SCUNet PSNR`, `NAFNet SIDD`, and `Ivme-Denoise-v1` for denoise; `Fast Deconvolution`, `NAFNet Deblur`, `NAFNet REDS`, `Restormer Defocus`, and `Restormer Motion` for sharpen.
- **Crop, Transform, Minimap & Fullscreen**: Freehand/locked aspect crop, rotation, scale, shear (with optional image-bounds constraint), collapsible zoom minimap, middle-mouse panning, pinch-to-zoom, and touch-friendly fullscreen (`F11`) with the Develop panel open by default.
- **Export & Interop**: Full-resolution RAW export to JPEG, PNG, 16-bit TIFF, or 16-bit linear DNG with EXIF/XMP metadata preservation, persisted export settings, `.xmp` sidecar interop (compatible with RawSuite: Pick and Lightroom), and `.rawsuite-develop.json` project persistence.
- **Desktop Integration**: Minimizes to the system tray; horizontal swipe navigation is an optional setting disabled by default.

## Documentation

- **Quick Start User Guide:** [docs/quick-start.md](docs/quick-start.md)
- **User Guide:** [docs/user-guide.md](docs/user-guide.md)
- **Architecture & Crate Map:** [docs/architecture.md](docs/architecture.md)
- **Color & GPU Pipeline (WGSL, AgX, Tiling, Histogram):** [docs/color-and-gpu-pipeline.md](docs/color-and-gpu-pipeline.md)
- **AI Models Guide & Real-RAW Benchmarks:** [docs/benchmarks/2026-12-07-ai-models-benchmark.md](docs/benchmarks/2026-12-07-ai-models-benchmark.md)
- **AI Denoise Implementation:** [docs/ai-denoise-implementation.md](docs/ai-denoise-implementation.md)
- **Auto Denoise & Sharpen Spec:** [docs/auto-denoise-and-sharpen-spec.md](docs/auto-denoise-and-sharpen-spec.md)
- **Model Assets & Git LFS:** [docs/model-assets-and-git-lfs.md](docs/model-assets-and-git-lfs.md)
- **Persistence, History & RawSuite: Pick XMP Interop:** [docs/persistence-and-interop.md](docs/persistence-and-interop.md)
- **CLI & Export Reference:** [docs/cli-and-export.md](docs/cli-and-export.md)
- **Export Metadata Standard:** [docs/export-metadata-standard.md](docs/export-metadata-standard.md)
- **Desktop UI & Keyboard Shortcuts:** [docs/desktop-ui.md](docs/desktop-ui.md)
- **Develop Panel (Right Panel) Reference:** [docs/develop-panel.md](docs/develop-panel.md)
- **Ordered Edit Pipeline Layers:** [docs/layers-pipeline.md](docs/layers-pipeline.md)
- **Masking & AI Segmentation Guide:** [docs/masks-guide.md](docs/masks-guide.md)
- **Packaging & GitHub Releases:** [docs/releasing.md](docs/releasing.md)
- **Design Plan (2026-11-27):** [docs/plans/2026-11-27-design.md](docs/plans/2026-11-27-design.md)

## Workspace Crates

| Crate | Purpose |
| :--- | :--- |
| `rawsuite-develop-core` | Pure-Rust domain model (`EditDocument`, `DevelopParams`, additive `combine_develop_params`, `MaskLayer`, `HistoryStack` with slider coalescing), CIE XYZ / CAT16 / Linear Rec.2020 / ACEScg color math, and overlap-apron `TileLayout` geometry. |
| `rawsuite-develop-io` | `RawDecoder` trait (`RawlerDecoder` via `rawler` + raster fallback, `StubDecoder` for synthetic tests), EXIF extraction & preservation, `.xmp` sidecar interop, `.rawsuite-develop.json` persistence, app settings, and JPEG/PNG/16-bit TIFF/16-bit DNG export. |
| `rawsuite-develop-gpu` | Portable `wgpu` compute pipeline (`develop.wgsl`, `histogram.wgsl`, `MaskCompositePipeline`, and TDR-safe `TiledPipeline`). |
| `rawsuite-develop-ai` | Local ONNX Runtime (DirectML GPU + CPU) inference for AI Denoise (`SCUNet GAN`, `SCUNet PSNR`, `NAFNet SIDD`, `Ivme-Denoise-v1`), AI Sharpen (`NAFNet Deblur`, `NAFNet REDS`, `Restormer Defocus`, `Restormer Motion`, plus CPU `Fast Deconvolution`), point-prompted MobileSAM segmentation, and semantic UPerNet ADE20K detection with SHA-256 verification and cancellation. |
| `rawsuite-develop-cli` | Headless batch render (`render`), metadata/sidecar inspection (`info`), and GPU latency benchmark (`bench`) CLI. |
| `rawsuite-develop-app` | `eframe`/`egui` darkroom desktop application with live GPU viewport, histogram, Develop panel, masks, presets, snapshots, undo/redo, before/after split compare, filmstrip, fullscreen mode, and system tray. |

## Build & Test

```powershell
# Run clippy + all unit/integration tests
.\run-all-tests.bat

# Also run synthetic CPU vs. DirectML GPU model benchmarks
.\run-all-tests.bat --perf

# Manual Cargo commands
cargo test --workspace
cargo check --workspace --all-targets
cargo build --release --workspace
```

Release binaries are written to `target/release/rawsuite-develop.exe` (Windows GUI subsystem, no terminal window) and `target/release/rawsuite-develop-cli.exe`.

## Quick Start

Launch the desktop app:

```powershell
cargo run --release -p rawsuite-develop-app
```

Run the headless CLI:

```powershell
# Benchmark the scene-referred GPU pipeline using a synthetic 2.5K HDR frame
cargo run --release -p rawsuite-develop-cli -- bench dummy.arw --synthetic --iterations 10

# Render a RAW/image file to JPEG, PNG, or 16-bit TIFF
cargo run --release -p rawsuite-develop-cli -- render photo.arw --out photo_edit.jpg --exposure 0.5 --tone-mapper agx

# Inspect EXIF metadata and .xmp / .rawsuite-develop.json sidecars
cargo run --release -p rawsuite-develop-cli -- info photo.arw
```

## Authors

- **Rakesh Malik**
- Co-authored by **Gemini 4 Hydrogen**, **Meta Muse Ember 1.1** & **GitHub Copilot Fusion**

## License

MIT — see [LICENSE](LICENSE).
