# RawSuite: Develop

A fast, non-destructive, scene-referred RAW photo editor written in Rust using `wgpu` compute shaders and `eframe`/`egui`.

The desktop app minimizes to the system tray; crop transforms can be constrained to image boundaries, and horizontal swipe navigation is an optional setting disabled by default.

## Documentation

- **Architecture & Crate Map:** [docs/architecture.md](docs/architecture.md)
- **Color & GPU Pipeline (WGSL, AgX, Tiling, Histogram):** [docs/color-and-gpu-pipeline.md](docs/color-and-gpu-pipeline.md)
- **Persistence, History & RawSuite: Pick XMP Interop:** [docs/persistence-and-interop.md](docs/persistence-and-interop.md)
- **CLI & Export Reference:** [docs/cli-and-export.md](docs/cli-and-export.md)
- **Desktop UI & Keyboard Shortcuts:** [docs/desktop-ui.md](docs/desktop-ui.md)
- **Design Plan (2026-11-27):** [docs/plans/2026-11-27-design.md](docs/plans/2026-11-27-design.md)

## Workspace Crates

| Crate | Purpose |
| :--- | :--- |
| `rawsuite-develop-core` | Pure-Rust domain model (`EditDocument`, `DevelopParams`, `HistoryStack` with slider coalescing), CIE XYZ / CAT16 / Linear Rec.2020 / ACEScg color math, and overlap-apron `TileLayout` geometry. |
| `rawsuite-develop-io` | `RawDecoder` trait (`RawlerDecoder` via `rawler` + raster fallback, `StubDecoder` for synthetic tests), EXIF extraction, `.xmp` sidecar interop (compatible with RawSuite: Pick/Lightroom), `.rawsuite-develop.json` persistence, app settings, and JPEG/PNG/16-bit TIFF export. |
| `rawsuite-develop-gpu` | Portable `wgpu` compute pipeline (`develop.wgsl` with fused CAT16 WB + Working Space, exposure/tone shaping, AgX/Sigmoid/Neutral tone mapping, `histogram.wgsl` scopes, and TDR-safe `TiledPipeline`). |
| `rawsuite-develop-cli` | Headless batch render (`render`), metadata/sidecar inspection (`info`), and GPU latency benchmark (`bench`) CLI. |
| `rawsuite-develop-app` | `eframe`/`egui` darkroom desktop application with live GPU viewport, histogram, presets, snapshots, undo/redo, before/after split compare, and filmstrip. |

## Build & Test

```powershell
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

## License

MIT — see [LICENSE](LICENSE).
