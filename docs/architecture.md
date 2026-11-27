# BrightRoom Architecture

BrightRoom is a non-destructive, scene-referred RAW photo editor written in Rust (`edition = "2024"`). Its workspace separates pure domain/color math, RAW/metadata I/O, `wgpu` compute shaders, headless CLI execution, and the `eframe`/`egui` desktop UI into five focused crates.

## System Overview

```mermaid
flowchart TB
    subgraph UI["brightroom-app (Desktop GUI)"]
        App["BrightRoomApp<br/>(Darkroom Panels, Filmstrip, Shortcuts)"]
        Worker["Background Decode Thread<br/>(Generation Cancellation + 6-Frame LRU)"]
    end

    subgraph CLI["brightroom-cli (Headless Binary)"]
        Cmds["render / info / bench Commands<br/>(Batch Export & Synthetic Benchmarks)"]
    end

    subgraph Core["brightroom-core (Pure Rust Engine)"]
        Doc["EditDocument, Snapshots, AppSettings"]
        Hist["HistoryStack (Undo / Redo + Drag Coalescing)"]
        Color["CAT16 WB, Linear Rec.2020 / ACEScg Matrices"]
        Tile["TileLayout & Overlap Apron Math"]
    end

    subgraph GPU["brightroom-gpu (wgpu 30.0.2 Compute)"]
        Ctx["GpuContext (Headless or Shared eframe Device)"]
        Proxy["ProxyPipeline (develop.wgsl on Rgba16Float)"]
        Tiled["TiledPipeline (Per-Tile Submit, TDR-Safe)"]
        Scope["HistogramCompute (histogram.wgsl, 256-bin RGB+Luma)"]
    end

    subgraph IO["brightroom-io (RAW, Sidecars & Export)"]
        Dec["RawDecoder (RawlerDecoder / StubDecoder)"]
        Exif["EXIF Reader (kamadak-exif, 256 KB Bounded)"]
        Side["Sidecars (.xmp Interop + .brightroom.json)"]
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
| `brightroom-core` | Pure-Rust domain & math library (zero GUI/GPU/I/O dependencies). |
| [brightroom-core/src/document.rs](../brightroom-core/src/document.rs) | `EditDocument`, `SourceId`, `Snapshot` structs and serde JSON serialization. |
| [brightroom-core/src/params.rs](../brightroom-core/src/params.rs) | `DevelopParams`, `WhiteBalance`, `CropParams`, `CropRegion`, `ToneMapperChoice`, `WorkingColorSpace`, `DemosaicQuality`, `PickFlag`, `ColorLabel`, `MaskLayer`, `BackdropMode`, `AppSettings`. |
| [brightroom-core/src/history.rs](../brightroom-core/src/history.rs) | In-memory `HistoryStack` with undo, redo, and slider-drag coalescing (`begin_coalesce` / `end_coalesce`). |
| [brightroom-core/src/color.rs](../brightroom-core/src/color.rs) | CIE XYZ, Linear Rec.2020, ACEScg, Linear sRGB, and CAT16 matrices; CIE Daylight + Planckian `cct_to_xy`, `cct_tint_to_xy`, `compute_wb_working_matrix`, `mat3_invert`. |
| [brightroom-core/src/tile.rs](../brightroom-core/src/tile.rs) | `TileLayout`, `TileRect`, `compute_apron_px`, and `core_rect_in_apron` overlap subdivision math. |
| [brightroom-core/src/error.rs](../brightroom-core/src/error.rs) | `CoreError` domain error enum. |
| `brightroom-io` | File decoding, metadata, sidecars, settings, and output encoders. |
| [brightroom-io/src/raw.rs](../brightroom-io/src/raw.rs) | `RawDecoder` trait, `RawlerDecoder` (`rawler` + raster fallback), `StubDecoder`, `RawImage` (`to_xyz_rgba_f32`, `build_linear_proxy_xyz`), `compute_source_id` (BLAKE3), and `read_exif_metadata`. |
| [brightroom-io/src/sidecar.rs](../brightroom-io/src/sidecar.rs) | `.xmp` sidecar discovery/read/write (`xmp:Rating`, `xmp:Label`, `lr:pick`) and `<image>.brightroom.json` persistence. |
| [brightroom-io/src/settings.rs](../brightroom-io/src/settings.rs) | `AppPaths` (OS local data/cache directories) and `settings.json` / `recent.json` load/save helpers. |
| [brightroom-io/src/export.rs](../brightroom-io/src/export.rs) | `ExportFormat` (`Jpeg`, `Png`, `Tiff16`) and `export_image` / `export_image_u16` encoders. |
| `brightroom-gpu` | Portable `wgpu` compute shaders and tile orchestration. |
| [brightroom-gpu/src/context.rs](../brightroom-gpu/src/context.rs) | `GpuContext` with headless adapter selection (hardware + software fallback) or `from_parts` sharing `eframe`'s `wgpu::Device`/`Queue`. |
| [brightroom-gpu/src/f16.rs](../brightroom-gpu/src/f16.rs) | IEEE-754 `f32_to_f16` conversion with finite range clamping for `Rgba16Float` upload. |
| [brightroom-gpu/src/pipeline.rs](../brightroom-gpu/src/pipeline.rs) | `DevelopUniforms`, `ProxyPipeline`, `TiledPipeline`, `HistogramCompute`, `upload_xyz_rgba16f`, `create_output_texture`, `readback_rgba8`. |
| [brightroom-gpu/src/shaders/develop.wgsl](../brightroom-gpu/src/shaders/develop.wgsl) | Scene-referred WGSL compute shader (crop/rotate, CAT16 WB + working space, tonal shaping, AgX/Sigmoid/Neutral, clipping overlay, sRGB OETF). |
| [brightroom-gpu/src/shaders/histogram.wgsl](../brightroom-gpu/src/shaders/histogram.wgsl) | Atomic 256-bin R/G/B/Luma compute histogram shader. |
| `brightroom-cli` | [brightroom-cli/src/main.rs](../brightroom-cli/src/main.rs) — Headless `render`, `info`, and `bench` CLI binary. |
| `brightroom-app` | [brightroom-app/src/main.rs](../brightroom-app/src/main.rs) & [brightroom-app/src/app.rs](../brightroom-app/src/app.rs) — `eframe`/`egui_wgpu` desktop application. |

## Concurrency & Caching Model

- **UI / Render Thread:** Runs `egui` event loop, handles shortcuts, submits `ProxyPipeline` and `HistogramCompute` directly on the shared `wgpu` device, and displays the `Rgba8Unorm` output texture zero-copy via `egui_wgpu::Renderer::register_native_texture`.
- **Background Decode Thread (`brightroom-decode`):** Decodes RAW/raster images via `RawDecoder` and builds linear CIE XYZ proxies (`build_linear_proxy_xyz`) in parallel with `rayon` without blocking UI interaction.
- **Cooperative Cancellation:** Every selection switch increments a monotonic `generation: AtomicU64` and signals the previous `Arc<AtomicBool>` cancel flag so stale decodes are discarded before GPU upload.
- **Proxy LRU Cache:** `BrightRoomApp` caches the 6 most recently decoded linear CIE XYZ proxies (`LruCache<PathBuf, CachedProxy>`) in RAM so switching back between recent photos avoids re-decoding.
