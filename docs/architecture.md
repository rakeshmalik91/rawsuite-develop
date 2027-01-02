# RawSuite: Develop Architecture

RawSuite: Develop is a non-destructive, scene-referred RAW photo editor written in Rust (`edition = "2024"`). Its workspace separates pure domain/color math, RAW/metadata I/O, `wgpu` compute shaders, headless CLI execution, and the `eframe`/`egui` desktop UI into five focused crates.

## System Overview

```mermaid
flowchart TB
    subgraph UI["rawsuite-develop-app (Desktop GUI)"]
        App["RawSuiteDevelopApp<br/>(Darkroom Panels, Filmstrip, Shortcuts)"]
        Worker["Background Decode Thread<br/>(Generation Cancellation + 6-Frame LRU)"]
    end

    subgraph CLI["rawsuite-develop-cli (Headless Binary)"]
        Cmds["render / info / bench Commands<br/>(Batch Export & Synthetic Benchmarks)"]
    end

    subgraph Core["rawsuite-develop-core (Pure Rust Engine)"]
        Doc["EditDocument, Snapshots, AppSettings"]
        Hist["HistoryStack (Undo / Redo + Drag Coalescing)"]
        Color["CAT16 WB, Linear Rec.2020 / ACEScg Matrices"]
        Tile["TileLayout & Overlap Apron Math"]
    end

    subgraph GPU["rawsuite-develop-gpu (wgpu 30.0.2 Compute)"]
        Ctx["GpuContext (Headless or Shared eframe Device)"]
        Proxy["ProxyPipeline (develop.wgsl on Rgba16Float)"]
        Tiled["TiledPipeline (Per-Tile Submit, TDR-Safe)"]
        Scope["HistogramCompute (histogram.wgsl, 256-bin RGB+Luma)"]
    end

    subgraph IO["rawsuite-develop-io (RAW, Sidecars & Export)"]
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
| `rawsuite-develop-core` | Pure-Rust domain & math library (zero GUI/GPU/I/O dependencies). |
| [rawsuite-develop-core/src/document.rs](../rawsuite-develop-core/src/document.rs) | `EditDocument`, `SourceId`, `Snapshot` structs and serde JSON serialization. |
| [rawsuite-develop-core/src/params.rs](../rawsuite-develop-core/src/params.rs) | `DevelopParams`, `WhiteBalance`, `CropParams`, `CropRegion`, `ToneMapperChoice`, `WorkingColorSpace`, `DemosaicQuality`, `PickFlag`, `ColorLabel`, `MaskLayer`, `BackdropMode`, `AppSettings`. |
| [rawsuite-develop-core/src/mask.rs](../rawsuite-develop-core/src/mask.rs) | Source-aligned brush and segmentation rasterization, crop/transform coverage mapping, and CPU RGBA mask blending for export. |
| [rawsuite-develop-core/src/history.rs](../rawsuite-develop-core/src/history.rs) | In-memory `HistoryStack` with undo, redo, and slider-drag coalescing (`begin_coalesce` / `end_coalesce`). |
| [rawsuite-develop-core/src/color.rs](../rawsuite-develop-core/src/color.rs) | CIE XYZ, Linear Rec.2020, ACEScg, Linear sRGB, and CAT16 matrices; CIE Daylight + Planckian `cct_to_xy`, `cct_tint_to_xy`, `compute_wb_working_matrix`, `mat3_invert`. |
| [rawsuite-develop-core/src/tile.rs](../rawsuite-develop-core/src/tile.rs) | `TileLayout`, `TileRect`, `compute_apron_px`, and `core_rect_in_apron` overlap subdivision math. |
| [rawsuite-develop-core/src/error.rs](../rawsuite-develop-core/src/error.rs) | `CoreError` domain error enum. |
| `rawsuite-develop-io` | File decoding, metadata, sidecars, settings, and output encoders. |
| [rawsuite-develop-io/src/raw.rs](../rawsuite-develop-io/src/raw.rs) | `RawDecoder` trait, `RawlerDecoder` (`rawler` + raster fallback), `StubDecoder`, `RawImage` (`to_xyz_rgba_f32`, `build_linear_proxy_xyz`), `compute_source_id` (BLAKE3), and `read_exif_metadata`. |
| [rawsuite-develop-io/src/sidecar.rs](../rawsuite-develop-io/src/sidecar.rs) | `.xmp` sidecar discovery/read/write (`xmp:Rating`, `xmp:Label`, `lr:pick`) and `<image>.rawsuite-develop.json` persistence. |
| [rawsuite-develop-io/src/settings.rs](../rawsuite-develop-io/src/settings.rs) | `AppPaths` (OS local data/cache directories) and `settings.json` / `recent.json` load/save helpers. |
| [rawsuite-develop-io/src/export.rs](../rawsuite-develop-io/src/export.rs) | `ExportFormat` (`Jpeg`, `Png`, `Tiff16`, `Dng`) and `export_image` / `export_image_u16` encoders, including metadata-aware export helpers. |
| `rawsuite-develop-gpu` | Portable `wgpu` compute shaders and tile orchestration. |
| [rawsuite-develop-gpu/src/context.rs](../rawsuite-develop-gpu/src/context.rs) | `GpuContext` with headless adapter selection (hardware + software fallback) or `from_parts` sharing `eframe`'s `wgpu::Device`/`Queue`. |
| [rawsuite-develop-gpu/src/f16.rs](../rawsuite-develop-gpu/src/f16.rs) | IEEE-754 `f32_to_f16` conversion with finite range clamping for `Rgba16Float` upload. |
| [rawsuite-develop-gpu/src/pipeline.rs](../rawsuite-develop-gpu/src/pipeline.rs) | `DevelopUniforms`, `ProxyPipeline`, `TiledPipeline`, `HistogramCompute`, `upload_xyz_rgba16f`, `create_output_texture`, `readback_rgba8`. |
| [rawsuite-develop-gpu/src/mask_composite.rs](../rawsuite-develop-gpu/src/mask_composite.rs) | `MaskCompositePipeline`, which blends local Develop output over the global preview through an R8 mask. |
| [rawsuite-develop-gpu/src/shaders/mask_composite.wgsl](../rawsuite-develop-gpu/src/shaders/mask_composite.wgsl) | Compute shader for soft mask compositing of global and mask-local Develop previews. |
| [rawsuite-develop-gpu/src/shaders/develop.wgsl](../rawsuite-develop-gpu/src/shaders/develop.wgsl) | Scene-referred WGSL compute shader (crop/rotate, CAT16 WB + working space, tonal shaping, AgX/Sigmoid/Neutral, clipping overlay, sRGB OETF). |
| [rawsuite-develop-gpu/src/shaders/histogram.wgsl](../rawsuite-develop-gpu/src/shaders/histogram.wgsl) | Atomic 256-bin R/G/B/Luma compute histogram shader. |
| `rawsuite-develop-ai` | [rawsuite-develop-ai/src/lib.rs](../rawsuite-develop-ai/src/lib.rs) — ONNX Runtime (DirectML GPU + CPU) inference for AI Denoise, AI Sharpen, MobileSAM, and UPerNet ADE20K. |
| `rawsuite-develop-cli` | [rawsuite-develop-cli/src/main.rs](../rawsuite-develop-cli/src/main.rs) — Headless `render`, `info`, and `bench` CLI binary. |
| `rawsuite-develop-app` | [rawsuite-develop-app/src/main.rs](../rawsuite-develop-app/src/main.rs) & [rawsuite-develop-app/src/app.rs](../rawsuite-develop-app/src/app.rs) — `eframe`/`egui_wgpu` desktop application. |

## Concurrency & Caching Model

- **UI / Render Thread:** Runs `egui` event loop, handles shortcuts, submits `ProxyPipeline` and `HistogramCompute` directly on the shared `wgpu` device, and displays the `Rgba8Unorm` output texture zero-copy via `egui_wgpu::Renderer::register_native_texture`.
- **Background Decode Thread (`rawsuite-develop-decode`):** Decodes RAW/raster images via `RawDecoder` and builds linear CIE XYZ proxies (`build_linear_proxy_xyz`) in parallel with `rayon` without blocking UI interaction. When zoom exceeds 1:1, the app asynchronously promotes a lower-resolution proxy to the highest resolution supported by the GPU texture limit, preserving the on-screen framing.
- **Cooperative Cancellation:** Every selection switch increments a monotonic `generation: AtomicU64` and signals the previous `Arc<AtomicBool>` cancel flag so stale decodes are discarded before GPU upload.
- **Proxy LRU Cache:** `RawSuiteDevelopApp` caches the 6 most recently decoded linear CIE XYZ proxies (`LruCache<PathBuf, CachedProxy>`) in RAM so switching back between recent photos avoids re-decoding.
- **Persistent Preview and Cache Cleanup:** AI-processed linear proxy results are atomically saved under `AppPaths.data_dir/cache/ai-preview`; fully covered results can serve later contained zoom regions, while source-space stage/tile caches survive display-proxy promotions. Worker requests use the loaded proxy dimensions to match GPU textures. Thumbnails live under `AppPaths.data_dir/thumbs`, and depth maps under `AppPaths.data_dir/cache/depth`. Legacy depth entries under `AppPaths.cache_dir/depth` are migrated when the depth cache is accessed. The Cache settings tab applies configurable age and combined-size limits across all caches, cleaning at startup, daily, and when limits change. A bounded background writer avoids delaying the UI; non-AI previews are never persisted.
