# CLI & Export Reference

`rawsuite-develop-cli` provides headless RAW/image rendering, EXIF & sidecar inspection, and GPU pipeline benchmarking without launching the desktop UI.

Source: [rawsuite-develop-cli/src/main.rs](../rawsuite-develop-cli/src/main.rs), [rawsuite-develop-io/src/export.rs](../rawsuite-develop-io/src/export.rs).

## Commands

### `render` — Headless Tiled GPU Render & Export

```powershell
cargo run --release -p rawsuite-develop-cli -- render <INPUT> --out <OUTPUT> [OPTIONS]
```

Automatically loads `<INPUT>.rawsuite-develop.json` if present (unless `--no-sidecar` is specified), applies any CLI parameter overrides, executes the full-resolution GPU pipeline through `TiledPipeline`, applies the sidecar crop/rotation to the exported bounds, and encodes the output image.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-o, --out <PATH>` | *(required)* | Output file path. |
| `--format <FMT>` | Inferred from extension | Output format: `jpeg`, `png`, or `tiff16`. |
| `--quality <1-100>` | `92` | JPEG compression quality. |
| `--exposure <EV>` | Sidecar or `0.0` | Exposure compensation in EV stops. |
| `--temperature <K>` | Sidecar or `5500.0` | White balance color temperature in Kelvin. |
| `--tint <VAL>` | Sidecar or `0.0` | Green/magenta tint shift (`-150..150`). |
| `--contrast <VAL>` | Sidecar or `0.0` | Contrast (`-100..100`). |
| `--highlights <VAL>` | Sidecar or `0.0` | Highlights adjustment (`-100..100`). |
| `--shadows <VAL>` | Sidecar or `0.0` | Shadows adjustment (`-100..100`). |
| `--saturation <VAL>` | Sidecar or `0.0` | Global saturation (`-100..100`). |
| `--vibrance <VAL>` | Sidecar or `0.0` | Selective vibrance (`-100..100`). |
| `--tone-mapper <TM>` | Sidecar or `agx` | Display transform: `agx`, `sigmoid`, or `neutral`. |
| `--tile-size <PX>` | `1024` | GPU tile size for tiled full-resolution rendering. |
| `--no-sidecar` | `false` | Ignore existing `.rawsuite-develop.json` sidecar. |
| `--synthetic` | `false` | Render an in-memory synthetic HDR test frame (`StubDecoder`) instead of reading disk input. |

### `info` — Metadata & Sidecar Inspection

```powershell
cargo run --release -p rawsuite-develop-cli -- info <INPUT>
```

Reads EXIF metadata via bounded 256 KB header probing (`read_exif_metadata`) and reports camera make/model, lens, ISO, shutter speed, aperture, focal length, `.xmp` sidecar state, and `.rawsuite-develop.json` edit summary.

### `bench` — Pipeline Latency Benchmark

```powershell
cargo run --release -p rawsuite-develop-cli -- bench <INPUT> [--iterations 10] [--synthetic]
```

Measures and prints:
- Active GPU adapter & backend (`Vulkan`, `DX12`, `Metal`, etc.)
- Decode latency (`ms`)
- Linear CIE XYZ proxy construction (`ms`)
- `Rgba16Float` VRAM upload (`ms`)
- Average GPU `ProxyPipeline` execution latency across `N` iterations (`ms`)
- GPU `HistogramCompute` latency (`ms`)

#### Observed Baseline (`--synthetic` 2560×1706 on NVIDIA GeForce RTX 3080 Laptop GPU, Vulkan)

| Stage | Observed Time |
| :--- | :---: |
| GPU Develop Pass (`ProxyPipeline`, avg of 10 runs) | **0.75 ms** |
| GPU 256-Bin RGB+Luma Histogram (`HistogramCompute`) | **2.57 ms** |

## Export Formats (`ExportFormat`)

| Format | Encoding Details |
| :--- | :--- |
| `ExportFormat::Jpeg { quality }` | RGB 8-bit JPEG via `image::codecs::jpeg::JpegEncoder` (quality clamped `1..=100`). |
| `ExportFormat::Png` | RGBA 8-bit PNG via `image::codecs::png::PngEncoder`. |
| `ExportFormat::Tiff16` | RGB 16-bit uncompressed/standard TIFF via `image::codecs::tiff::TiffEncoder` (`ExtendedColorType::Rgb16`). |
| `ExportFormat::Dng` | Uncompressed 16-bit linear DNG (`DNG v1.4`) via `rawler::dng::writer::DngWriter`. |

## Batch Export, AI Upscale 2x & Overwrite Safety

- **Batch Export (`Ctrl+Shift+E`, right panel, or thumbnail context menu)**: Supports exporting `Current Image`, `Selected` (via `Ctrl+Click`, `Shift+Click`, `Ctrl+A`), `All Visible`, `Edited`, or `Picked` images in parallel (`2..=4` workers) while serializing AI Denoise, AI Sharpen, and AI Upscale stages.
- **Conflict Handling & Trash Safety**: Toggle between overwriting existing files or adding `_1`, `_2`, ... suffixes. Any overwrite/replace operation moves the previous file to the OS Trash/Recycle Bin before writing the new file.
- **AI Upscale 2x (`Swin2SR`)**: Optional `2x` super-resolution (`swin2sr-lightweight-x2.onnx`) for JPEG, PNG, and 16-bit TIFF exports, capped at `4096 px` longest edge / `12.0 MP` input (crop larger RAWs first).
- **Close During Export**: Closing the app while exports are running prompts to **Cancel**, **Abort & Exit**, or **Complete & Exit**.
