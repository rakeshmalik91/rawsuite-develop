# Pipeline Benchmark & Optimization Plan — `DSC06928.ARW`

Measured on **2026-12-29** in `--release` mode on GPU (DirectML + wgpu).

## Test Image & Sidecar Stack

- **File:** `resources/edit-test/DSC06928.ARW` — **9504 × 6336 (60.22 MP)**
- **Crop:** `73.2% × 73.2%` → export output **6958 × 4638 (32.27 MP)** (**53.6%** of frame)
- **Settings:** `proxy_max_edge = 2560`, `export_tile_size = 1024`, `use_gpu_for_ai* = true`
- **Mask coverage:**
  - `Peacock` (id=1): **6.0%** nonzero pixels, bbox `892×677` on `2048×1365` (**21.6%** of frame)
  - `Background` (id=2): **96.3%** nonzero pixels, bbox **100%** of frame
- **Active 6-layer stack:**
  1. `AI Sharpen` — `Restormer Defocus` (`strength = 1.0`, mask: `Peacock`)
  2. `AI Denoise` — `SCUNet GAN` (`strength = 0.75`, mask: `Peacock`)
  3. `Base Develop` — Whole Image
  4. `Background` — Develop (`exposure = -1.2`, `denoise = 200`, mask: `Background`)
  5. `Peacock` — Develop (`vibrance = 38`, `sharpen = 51`, `texture = 50`, mask: `Peacock`)
  6. `AI Lens Blur` — `Depth Anything V2 Small` (`amount = 46`, Whole Image)

---

## Baseline Timings (Before Optimization)

### Export Pipeline (Full Res `9504×6336` → Cropped `6958×4638`)

| Stage | Time (ms) | Share | Notes |
|---|---:|---:|---|
| **AI Sharpen** (`Restormer Defocus`, full 60.22 MP) | **228,558.3** | **73.1%** | Runs all ~308 tiles (`512×512`, 64px overlap) even though `Peacock` is only 6.0% of pixels |
| **AI Denoise** (`SCUNet GAN`, full 60.22 MP) | **67,195.2** | **21.5%** | Runs all ~96 tiles (`896×896`, 96px overlap) even though `Peacock` is only 6.0% of pixels |
| AI mask combine + CPU apply (×2, same `Peacock` mask) | 2,936.1 | 0.9% | `1,464.3 ms` + `1,471.8 ms` — decompressed & rasterized twice |
| Export Develop `Background` (mask + GPU + CPU blend) | 3,487.2 | 1.1% | mask `2,453.9 ms`, GPU re-render `905.6 ms`, CPU blend `127.7 ms` |
| Export Develop `Peacock` (mask + GPU + CPU blend) | 3,369.0 | 1.1% | mask `2,330.2 ms`, GPU re-render `908.4 ms`, CPU blend `130.4 ms` |
| AI Depth (`V2 Small` + Guided Filter, 1024 proxy) | 1,876.9 | 0.6% | prep `297.2 ms` + inference/GF `1,579.7 ms` |
| `prepare_full_res_export` | 1,261.7 | 0.4% | |
| RAW decode (cold export / batch only) | 1,245.6 | 0.4% | Reused when active image is already loaded |
| JPEG encode (q92, `6958×4638`) | 1,171.6 | 0.4% | |
| GPU tiled base render (`1024` tiles) | 771.9 | 0.2% | |
| Export Lens Blur (64 samples + upload/readback) | 304.5 | 0.1% | Uploads full RGBA8 back to GPU, then reads back again |
| `linear_rgb_to_xyz_rgba_f32` | 84.9 | <0.1% | |
| **Total (excl. decode, reusing depth)** | **309,480.5 ms** | | **5 min 09 s** |
| **Total (cold, incl. decode + depth)** | **312,602.9 ms** | | **5 min 13 s** |

> **AI Sharpen + AI Denoise account for 94.6% (295.8 s) of total export time.**

### Preview Pipeline (`2560×1707` Proxy, GPU)

| Stage | Time (ms) | Notes |
|---|---:|---|
| `build_linear_proxy_rgb(2560)` | 77.0 | |
| GPU base develop (xyz + f16 + upload + exec) | 73.2 | |
| Develop layer `Background` | 274.4 | mask rast `271.2 ms` (cold) / GPU exec+comp `3.2 ms` |
| Develop layer `Peacock` | 255.3 | mask rast `253.1 ms` (cold) / GPU exec+comp `2.2 ms` |
| Depth prep (`1024` proxy + sRGB) | 297.2 | Rebuilds from full 60 MP RAW instead of downsampling 2560 proxy |
| Depth estimate (`V2 Small` + GF, GPU) | 1,579.7 | Cold; cached in memory during session, not across restarts |
| GPU Lens Blur (32 samples, `2560×1707`) | 28.3 | |
| **Non-AI subtotal (cold)** | **2,508.1 ms** | **~107 ms** warm (cached masks + depth) |
| **With `auto_ai_preview = true` (uncached full-frame)** | **~296,000 ms** | `ai_worker.rs` runs AI on full `9504×6336` RAW crop when zoomed out |

---

## Improvement Plan (Ranked by Impact)

### P0 — Mask-Aware & Crop-Aware AI Tile Skipping
- **Where:** `rawsuite-develop-ai/src/lib.rs`, `rawsuite-develop-ai/src/sharpen.rs`, `rawsuite-develop-app/src/app/ai_worker.rs`, `rawsuite-develop-app/src/app/export_ops.rs`.
- **Change:**
  - Add optional `roi_mask: Option<&[u8]>` (same `width × height` dimensions, `0` = skip, `>0` = process) to tiled denoise & sharpen runners.
  - Before invoking ONNX Runtime for any tile, check whether the tile contains any nonzero mask pixel. If empty, copy the input pixels into the tile accumulator directly and skip inference completely.
  - In export, intersect the mask with the active crop region so masked pixels outside the crop are also skipped.
  - When a stage is masked, precompute the mask once and reuse it for both tile skipping and final blending.
- **Expected impact on `DSC06928.ARW`:**
  - `AI Sharpen` (`Restormer Defocus`): `228.6 s` → **~15–22 s** (**~10–15× faster**)
  - `AI Denoise` (`SCUNet GAN`): `67.2 s` → **~6–11 s** (**~6–10× faster**)
  - **Total export:** `312.6 s` → **~30–45 s**

### P1 — Per-Export Mask Decode Cache & Parallel Upsampling
- **Where:** `rawsuite-develop-app/src/app/export_ops.rs`, `rawsuite-develop-app/src/app/ai_worker.rs`.
- **Change:** Cache combined/rasterized masks per export job keyed by `(mask_ids, width, height)` so `Peacock` is decoded/upsampled once instead of 3× (`1.46 s + 1.47 s + 2.33 s = 5.26 s`).

### P2 — Single-Pass GPU Layer Compositing for Export
- **Where:** `rawsuite-develop-app/src/app/export_ops.rs`, `rawsuite-develop-gpu/src/pipeline.rs`.
- **Change:** Composite Develop layers per tile on GPU before readback, and keep the RGBA8/texture on GPU into `LensBlurPipeline` instead of reading back and re-uploading (`~2.3 s` + lower peak RAM).

### P3 — Reuse Active Session Depth Map & Downsample Existing Proxy
- **Where:** `rawsuite-develop-app/src/app/depth_worker.rs`, `rawsuite-develop-app/src/app/export_ops.rs`.
- **Change:** Pass the active session's cached depth map into export when available (**saves `1.88 s`**), and downsample the already-built `2560` proxy instead of rescanning all 60 MP for the `1024` depth proxy.

### P4 — Session Reuse & Preview Resolution Strategy
- Keep ONNX Runtime sessions cached across calls where helpful, and consider running `auto_ai_preview` at proxy resolution when zoomed out (with full-res reserved for 100% zoom and export).

---

## Results After Optimization (2026-12-29)

Implemented:
- **P0:** Mask-aware & axis-aligned crop-aware AI tile skipping (`rawsuite-develop-ai/src/lib.rs`, `sharpen.rs`, `ai_worker.rs`, `export_ops.rs`).
- **P1:** Per-export `ai_mask_cache` + `rayon`-parallelized mask rasterization & resize (`rawsuite-develop-core/src/mask.rs`).
- **P2 (partial):** `rayon`-parallelized `crop_rotate_xyz_rgba32` (`rawsuite-develop-gpu/src/pipeline.rs`).
- **P3:** Export reuses active session `depth_map` (`QueuedExportJob::cached_depth`) + `rayon`-parallelized depth sRGB conversion (`depth_worker.rs`, `export_ops.rs`).

### Before vs. After (`DSC06928.ARW`, `9504×6336` → `6958×4638`, `--release`)

| Stage | Baseline (ms) | Round 1 (ms) | Round 2 (ms) | Total Speedup |
|---|---:|---:|---:|---:|
| **AI Sharpen** (`Restormer Defocus`) | **228,558.3** | 40,625.6 (45 tiles) | **33,687.4** (38 tiles) | **6.8×** |
| **AI Denoise** (`SCUNet GAN`) | **67,195.2** | 14,237.8 (45 tiles) | **9,758.0** (38 tiles, 768 GPU) | **6.9×** |
| AI mask prep + blend (×2, `Peacock` cache hit) | 2,936.1 | 682.0 | 786.3 | **3.7×** |
| `prepare_full_res_export` (`rayon`) | 1,261.7 | 174.5 | **163.6** | **7.7×** |
| Export Develop `Background` mask (`rayon`) | 2,453.9 | 599.3 | **594.2** | **4.1×** |
| Export Develop `Peacock` mask (`rayon` + cache) | 2,330.2 | 600.4 | **228.0** (cache hit) | **10.2×** |
| Preview `Background` mask (`rayon`) | 271.2 | **61.0** | — | **4.4×** |
| Preview `Peacock` mask (`rayon`) | 253.1 | **66.4** | — | **3.8×** |
| Depth prep (`1024` proxy + `rayon` sRGB) | 297.2 | **98.8** | — | **3.0×** |
| Depth map reload (reopen / disk cache) | 1,579.7 | 1,489.0 | **5.08** (disk hit) | **311×** |
| GPU tiled base render (`1024` tiles) | 771.9 | 634.1 | **580.6** | **1.3×** |
| Export Lens Blur (64 samples, cached depth) | 304.5 | 280.0 | **243.9** | **1.2×** |
| JPEG encode (q92) | 1,171.6 | **1,034.4** | 1,036.9 | 1.1× |
| **Export TOTAL (active image, cached depth)** | **309,480.5 ms** | 61,043.4 ms | **49,964.5 ms** | **6.2×** |
| **Export TOTAL (cold, incl. decode + depth)** | **312,602.9 ms** | **63,710.3 ms** | **~51,050 ms** (warm depth) | **6.1×** |
| **Preview non-AI subtotal (cold)** | **2,508.1 ms** | 1,819.3 ms | **~335 ms** (disk depth hit) | **7.5×** |

### Round 2 Changes Implemented
- **Tight mask bounding-box AI tiling (`rawsuite-develop-ai/src/sharpen.rs`):** crops the AI pass to the overlap-padded `mask_active_bbox` before tiling (38 tiles vs. 45), cutting `Restormer Defocus` by another 17% while preserving the global `exposure_scale`.
- **Larger GPU tile size for `SCUNet` (`rawsuite-develop-ai/src/sharpen.rs`):** uses `768×768` GPU tiles for `SCUNet` models on DirectML (keeping `512×512` for heavier `Restormer`), cutting `AI Denoise` from `14.2 s` → **`9.8 s`**.
- **Shared export mask projection (`rawsuite-develop-app/src/app/export_ops.rs`):** Develop layers reuse `ai_mask_cache` via `rayon`-parallelized `project_source_mask_to_output`, cutting `Peacock` mask time from `600.4 ms` → **`228.0 ms`**.
- **Persistent depth disk cache (`rawsuite-develop-app/src/app/depth_worker.rs`):** saves/loads computed `DepthMap` files under `~/.rawsuite-develop/cache/depth/*.rsd` keyed by source file metadata, model ID, and proxy edge (`1,489 ms` → **`5.08 ms`** on reopen).
