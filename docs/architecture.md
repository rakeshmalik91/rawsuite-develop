# RawSuite: Develop Architecture

RawSuite: Develop is a non-destructive, scene-referred RAW photo editor written in Rust (`edition = "2024"`). Its workspace separates pure domain/color math, RAW/metadata I/O, `wgpu` compute shaders, headless CLI execution, and the `eframe`/`egui` desktop UI into five focused crates.

## System Overview

```mermaid
flowchart TB
    subgraph UI["RawSuite: Develop-app (Desktop GUI)"]
        App["RawSuiteDevelopApp<br/>(Darkroom Panels, Filmstrip, Shortcuts)"]
        Worker["Background Decode Thread<br/>(Generation Cancellation + 6-Frame LRU)"]
    end

    subgraph CLI["RawSuite: Develop-cli (Headless Binary)"]
        Cmds["render / info / bench Commands<br/>(Batch Export & Synthetic Benchmarks)"]
    end

    subgraph Core["RawSuite: Develop-core (Pure Rust Engine)"]
        Doc["EditDocument, Snapshots, AppSettings"]
        Hist["HistoryStack (Undo / Redo + Drag Coalescing)"]
        Color["CAT16 WB, Linear Rec.2020 / ACEScg Matrices"]
        Tile["TileLayout & Overlap Apron Math"]
    end

    subgraph GPU["RawSuite: Develop-gpu (wgpu 30.0.2 Compute)"]
        Ctx["GpuContext (Headless or Shared eframe Device)"]
        Proxy["ProxyPipeline (develop.wgsl on Rgba16Float)"]
        Tiled["TiledPipeline (Per-Tile Submit, TDR-Safe)"]
        Scope["HistogramCompute (histogram.wgsl, 256-bin RGB+Luma)"]
    end

    subgraph IO["RawSuite: Develop-io (RAW, Sidecars & Export)"]
        Dec["RawDecoder (RawlerDecoder / StubDecoder)"]
        Exif["EXIF Reader (kamadak-exif, 256 KB Bounded)"]
        Side["Sidecars (.xmp Interop + .RawSuite: Develop.json)"]
        Exp["Exporters (JPEG, PNG, 16-bit TIFF)"]
    end

    App --> Worker
    Worker --> Dec
    App --> Doc
    App --> Hist
    App --> Proxy
    App --> Scope
    App --> Tiled
    Cmds --> Dec
    Cmds --> Tiled
    Cmds --> Exp
    Proxy --> Color
    Tiled --> Tile
    Doc --> Side
    Dec --> Exif
```

## Workspace Crates & Modules

| Crate / File | Responsibility |
| :--- | :--- |
| `RawSuite: Develop-core` | Pure-Rust domain & math library (zero GUI/GPU/I/O dependencies). |
| [RawSuite: Develop-core/src/document.rs](../RawSuite: Develop-core/src/document.rs) | `EditDocument`, `SourceId`, `Snapshot` structs and serde JSON serialization. |
| [RawSuite: Develop-core/src/params.rs](../RawSuite: Develop-core/src/params.rs) | `DevelopParams`, `WhiteBalance`, `CropParams`, `CropRegion`, `ToneMapperChoice`, `WorkingColorSpace`, `DemosaicQuality`, `PickFlag`, `ColorLabel`, `MaskLayer`, `BackdropMode`, `AppSettings`. |
| [RawSuite: Develop-core/src/mask.rs](../RawSuite: Develop-core/src/mask.rs) | Source-aligned brush and segmentation rasterization, crop/transform coverage mapping, and CPU RGBA mask blending for export. |
| [RawSuite: Develop-core/src/history.rs](../RawSuite: Develop-core/src/history.rs) | In-memory `HistoryStack` with undo, redo, and slider-drag coalescing (`begin_coalesce` / `end_coalesce`). |
| [RawSuite: Develop-core/src/color.rs](../RawSuite: Develop-core/src/color.rs) | CIE XYZ, Linear Rec.2020, ACEScg, Linear sRGB, and CAT16 matrices; CIE Daylight + Planckian `cct_to_xy`, `cct_tint_to_xy`, `compute_wb_working_matrix`, `mat3_invert`. |
| [RawSuite: Develop-core/src/tile.rs](../RawSuite: Develop-core/src/tile.rs) | `TileLayout`, `TileRect`, `compute_apron_px`, and `core_rect_in_apron` overlap subdivision math. |
| [RawSuite: Develop-core/src/error.rs](../RawSuite: Develop-core/src/error.rs) | `CoreError` domain error enum. |
| `RawSuite: Develop-io` | File decoding, metadata, sidecars, settings, and output encoders. |
| [RawSuite: Develop-io/src/raw.rs](../RawSuite: Develop-io/src/raw.rs) | `RawDecoder` trait, `RawlerDecoder` (`rawler` + raster fallback), `StubDecoder`, `RawImage` (`to_xyz_rgba_f32`, `build_linear_proxy_xyz`), `compute_source_id` (BLAKE3), and `read_exif_metadata`. |
| [RawSuite: Develop-io/src/sidecar.rs](../RawSuite: Develop-io/src/sidecar.rs) | `.xmp` sidecar discovery/read/write (`xmp:Rating`, `xmp:Label`, `lr:pick`) and `<image>.RawSuite: Develop.json` persistence. |
| [RawSuite: Develop-io/src/settings.rs](../RawSuite: Develop-io/src/settings.rs) | `AppPaths` (OS local data/cache directories) and `settings.json` / `recent.json` load/save helpers. |
| [RawSuite: Develop-io/src/export.rs](../RawSuite: Develop-io/src/export.rs) | `ExportFormat` (`Jpeg`, `Png`, `Tiff16`) and `export_image` / `export_image_u16` encoders. |
| `RawSuite: Develop-gpu` | Portable `wgpu` compute shaders and tile orchestration. |
| [RawSuite: Develop-gpu/src/context.rs](../RawSuite: Develop-gpu/src/context.rs) | `GpuContext` with headless adapter selection (hardware + software fallback) or `from_parts` sharing `eframe`'s `wgpu::Device`/`Queue`. |
| [RawSuite: Develop-gpu/src/f16.rs](../RawSuite: Develop-gpu/src/f16.rs) | IEEE-754 `f32_to_f16` conversion with finite range clamping for `Rgba16Float` upload. |
| [RawSuite: Develop-gpu/src/pipeline.rs](../RawSuite: Develop-gpu/src/pipeline.rs) | `DevelopUniforms`, `ProxyPipeline`, `TiledPipeline`, `HistogramCompute`, `upload_xyz_rgba16f`, `create_output_texture`, `readback_rgba8`. |
| [RawSuite: Develop-gpu/src/mask_composite.rs](../RawSuite: Develop-gpu/src/mask_composite.rs) | `MaskCompositePipeline`, which blends local Develop output over the global preview through an R8 mask. |
| [RawSuite: Develop-gpu/src/shaders/mask_composite.wgsl](../RawSuite: Develop-gpu/src/shaders/mask_composite.wgsl) | Compute shader for soft mask compositing of global and mask-local Develop previews. |
| [RawSuite: Develop-gpu/src/shaders/develop.wgsl](../RawSuite: Develop-gpu/src/shaders/develop.wgsl) | Scene-referred WGSL compute shader (crop/rotate, CAT16 WB + working space, tonal shaping, AgX/Sigmoid/Neutral, clipping overlay, sRGB OETF). |
| [RawSuite: Develop-gpu/src/shaders/histogram.wgsl](../RawSuite: Develop-gpu/src/shaders/histogram.wgsl) | Atomic 256-bin R/G/B/Luma compute histogram shader. |
| `RawSuite: Develop-cli` | [RawSuite: Develop-cli/src/main.rs](../RawSuite: Develop-cli/src/main.rs) — Headless `render`, `info`, and `bench` CLI binary. |
| `RawSuite: Develop-app` | [RawSuite: Develop-app/src/main.rs](../RawSuite: Develop-app/src/main.rs) & [RawSuite: Develop-app/src/app.rs](../RawSuite: Develop-app/src/app.rs) — `eframe`/`egui_wgpu` desktop application. |

## Concurrency & Caching Model

- **UI / Render Thread:** Runs `egui` event loop, handles shortcuts, submits `ProxyPipeline` and `HistogramCompute` directly on the shared `wgpu` device, and displays the `Rgba8Unorm` output texture zero-copy via `egui_wgpu::Renderer::register_native_texture`.
- **Background Decode Thread (`RawSuite: Develop-decode`):** Decodes RAW/raster images via `RawDecoder` and builds linear CIE XYZ proxies (`build_linear_proxy_xyz`) in parallel with `rayon` without blocking UI interaction.
- **Cooperative Cancellation:** Every selection switch increments a monotonic `generation: AtomicU64` and signals the previous `Arc<AtomicBool>` cancel flag so stale decodes are discarded before GPU upload.
- **Proxy LRU Cache:** `RawSuiteDevelopApp` caches the 6 most recently decoded linear CIE XYZ proxies (`LruCache<PathBuf, CachedProxy>`) in RAM so switching back between recent photos avoids re-decoding.
