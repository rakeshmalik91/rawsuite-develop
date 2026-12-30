<p align="left">
  <img src="rawsuite-develop-app/resources/icons/rawsuite-develop-128.png" alt="RawSuite: Develop" width="72" />
</p>

# RawSuite: Develop

A fast, non-destructive, scene-referred RAW photo editor written in Rust using `wgpu` compute shaders and `eframe`/`egui`.

## Key Features

- **Scene-Referred GPU Pipeline (`wgpu`)**: Fused CAT16 white balance & Linear Rec.2020 / ACEScg color math, exposure, contrast, highlights/shadows/whites/blacks, clarity, dehaze, halo-free edge-aware texture, sharpen (with configurable radii), grain, vignette, tone curve, and AgX / Sigmoid / Neutral tone mapping.
- **Layers & AI Masking**: Reorderable `Develop`, `AI Denoise`, `AI Sharpen`, and `AI Lens Blur` layers with 1→n layer-to-mask chip mapping, brush masks (with feathering & **Duplicate Mask**), point/path-prompted `AI Select` (MobileSAM), and semantic `Detect Subject` / `Detect Sky` / `Detect Background` (UPerNet ADE20K).
- **AI Denoise, Sharpen & Depth-Aware Lens Blur**: Local ONNX Runtime (DirectML GPU with automatic CPU fallback) with Auto Mode, `SCUNet GAN` / `SCUNet PSNR` / `NAFNet SIDD` / `Ivme-Denoise-v1` denoise, `Fast Deconvolution` / `NAFNet` / `Restormer` sharpen, and `Depth Anything V2 Small` edge-aware bokeh lens blur (with click-to-focus, Focus Band/Depth overlays, and mask compositing).
- **Crop, Cage Transform, Shortcuts & Fullscreen**: Interactive crop, visual Cage Transform (scale/shear/rotate), minimap, before/after split compare, focus peaking (`K`), clipping (`J`), EXIF/metadata inspector, customizable multi-binding shortcuts (`Settings → Shortcuts`), radial dial fullscreen controls, and fullscreen (`F` / `F11`, filmstrip `Shift+F`).
- **Batch Export & Interop**: Parallel full-resolution export (with sequential AI denoise/sharpen) to JPEG, PNG, 16-bit TIFF, or 16-bit linear DNG, `.xmp` sidecar interop, and `.rawsuite-develop.json` persistence.
- **Local Network Fullscreen Share**: Built-in LAN web share (unified port `7878` with RawSuite: Pick) mirroring the full interactive fullscreen UI to iPad/tablet browsers with touch, pinch-zoom, and Apple Pencil support while keeping the desktop in windowed mode.

## Screenshots

<img src="docs/assets/screenshot.jpg" alt="RawSuite: Develop AI Denoise & Workspace (ISO 64000 before/after)" width="800" />

<img src="docs/assets/screenshot-lensblur.jpg" alt="RawSuite: Develop AI Depth-Aware Lens Blur & Masking (before/after)" width="800" />

## Dependencies

- **Rust** (stable toolchain, 2024 edition) & Cargo
- **Git LFS** (for AI model weights under `rawsuite-develop-app/resources/ai/` and test media)
- **GPU** with DirectX 12 / Vulkan / Metal support (`wgpu`; DirectML for GPU AI acceleration with CPU fallback)

## Build & Test

```powershell
# Run clippy + all unit/integration tests
.\run-all-tests.bat

# Manual Cargo commands
cargo test --workspace
cargo check --workspace --all-targets
cargo build --release --workspace
```

Release binaries: `target/release/rawsuite-develop.exe` and `target/release/rawsuite-develop-cli.exe`.

## Releases

Versions use `YYYY.MM.DD`. Releases are built and published by GitHub Actions:
dispatch the **Release** workflow manually (**Actions → Release → Run
workflow**; `version` defaults to today's UTC date) or push a dotted numeric
tag such as `2026.12.15`. It builds Windows/Linux/macOS and publishes one
release with zip + MSI + tarball + deb + AppImage + dmg plus a combined
`checksums.txt`.

Windows-only local packaging via `.\package-release.bat` is documented in
[docs/releasing.md](docs/releasing.md).

## Quick Start

```powershell
# Launch desktop app
cargo run --release -p rawsuite-develop-app

# Render via headless CLI
cargo run --release -p rawsuite-develop-cli -- render photo.arw --out photo_edit.jpg --exposure 0.5 --tone-mapper agx
```

## Documentation

- [Quick Start](docs/quick-start.md)
- [User Guide](docs/user-guide.md)
- [Architecture](docs/architecture.md)
- [Color & GPU Pipeline](docs/color-and-gpu-pipeline.md)
- [Develop Panel](docs/develop-panel.md)
- [Layers Pipeline](docs/layers-pipeline.md)
- [Masks Guide](docs/masks-guide.md)
- [AI Mask Implementation](docs/ai-mask-implementation.md)
- [AI Denoise Implementation](docs/ai-denoise-implementation.md)
- [AI Sharpen Implementation](docs/ai-sharpen-implementation.md)
- [AI Lens Blur Implementation](docs/ai-lens-blur-implementation.md)
- [AI Depth-Aware Lens Blur Plan](docs/plans/2026-12-29-ai-depth-aware-blur-plan.md)
- [CLI & Export](docs/cli-and-export.md)
- [Persistence & Interop](docs/persistence-and-interop.md)
- [AI Models & Benchmarks (2026-12-13)](docs/benchmarks/2026-12-13-ai-models-benchmark.md)
- [Local Network Fullscreen Share](docs/local-share.md)
- [Packaging & Releases](docs/releasing.md)
- [Project Webpage (GitHub Pages)](https://rakeshmalik91.github.io/rawsuite-develop/)

## Authors

- **Rakesh Malik**
- Co-authored by **Gemini 4 Hydrogen**, **Meta Muse Ember 1.1** & **GitHub Copilot Fusion**

## License

MIT — see [LICENSE](LICENSE).
