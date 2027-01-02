# AI Sharpen Implementation — RawSuite: Develop

**Status:** Implemented (local ONNX Runtime with DirectML GPU / CPU fallback)  
**Last reviewed:** 2026-12-30

This document describes the technical implementation of **AI Sharpen** (deblurring and deconvolution) in **RawSuite: Develop**. For research rationale and roadmap, see the [AI Sharpen plan](plans/2026-11-27-ai-sharpen-plan.md) and [Auto Denoise & Sharpen spec](auto-denoise-and-sharpen-spec.md). For benchmark results, see [2026-12-13 AI Models Benchmark](benchmarks/2026-12-13-ai-models-benchmark.md) and [2026-12-29 Pipeline Benchmark](benchmarks/2026-12-29-pipeline-benchmark.md). For asset tracking and Git LFS rules, see [Managing Large Model Assets with Git LFS](model-assets-and-git-lfs.md).

---

## 1. Architecture & Crate Ownership

| Crate / File | Responsibility |
|---|---|
| `rawsuite-develop-ai/src/sharpen.rs` | ONNX session management (`SHARPENER` cache with SHA-256 verification), DirectML/CPU execution provider setup, tiled Hann-windowed inference, tight mask-bbox cropping, global image-space tile-cache API (`restore_linear_rgb_region_with_tile_cache`), explosion/blur fallback guards, and fast classical deconvolution. |
| `rawsuite-develop-ai/src/lib.rs` | Re-exports `TileCoord`, `restore_linear_rgb_with_progress`, `restore_linear_rgb_with_roi_progress`, `restore_linear_rgb_region_with_tile_cache`, and shared `tile_has_active_mask` helper. |
| `rawsuite-develop-app/src/app/ai_worker.rs` | Dedicated background worker thread managing `result_cache` (LRU 6), `stage_full_cache` (LRU 8, superset-aware via `PreviewRegion::contains` + `masks_key`), and per-tile `tile_cache` (LRU 96). |
| `rawsuite-develop-app/src/app/export_ops.rs` | Runs AI Sharpen at full RAW resolution prior to the GPU color pipeline, with per-export `ai_mask_cache` and axis-aligned crop ROI clipping. |
| `rawsuite-develop-app/src/app/inspector.rs` | **AI Sharpen** layer controls (enable toggle, Auto/model picker, strength slider `0–500%`, mask assignment). |

---

## 2. Bundled Models, Checksums & Licenses

All ONNX assets live under `rawsuite-develop-app/resources/ai/`, are tracked by **Git LFS**, and are SHA-256 verified before session creation. No runtime downloads occur.

| Model | File | SHA-256 | GPU Tile Size | License |
|---|---|---|---|---|
| **NAFNet GoPro** (default deblur) | `deblurring-nafnet-2025may.onnx` | `07263f416febecce10193dd648e950b22e397cf521eedab1a114ef77b2bc9587` | `512 × 512` (CPU `768`) | MIT / BasicSR Apache-2.0 (`NAFNET-DEBLUR-LICENSE.txt`) |
| **NAFNet REDS** | `nafnet-reds-width64.onnx` | `fb5b264996d26cb1f7399a0af4e25cd26dbd5241910e58f7a4f1275734f76ea1` | `512 × 512` (CPU `768`) | MIT / BasicSR Apache-2.0 (`NAFNET-DEBLUR-LICENSE.txt`, `NAFNET-REDS-SIDD-NOTICE.txt`) |
| **Restormer Defocus** | `restormer-defocus.onnx` | `a67b476ad969a41a537f2a4308093600deee56efb0986f27ffc217d69798bde0` | `512 × 512` (CPU `768`) | MIT (`RESTORMER-LICENSE.txt`) |
| **Restormer Motion** | `restormer-motion.onnx` | `2a2ecfe14be281ff18fb8dfdbe010381386b13b7c8bde779f2583ea92f34412c` | `512 × 512` (CPU `768`) | MIT (`RESTORMER-LICENSE.txt`) |
| **SCUNet GAN** (shared runner) | `scunet-gan.onnx` | `c9ab7aed3d90da112e4594b72fa47d2b699ee9e0f8830af5bd12a3411787d082` | `768 × 768` | Apache-2.0 / MIT (`MODEL-LICENSE-APACHE-2.0.txt`, `SCUNET-NOTICE.txt`) |
| **Fast Deconvolution** | *(built-in CPU, no ONNX)* | — | — | MIT (in-repo) |

`restore_linear_rgb_with_*` also powers the `AI Denoise` models (`SCUNet PSNR`, `SCUNet GAN`, `NAFNet SIDD`), reusing the same tiling, ROI-skipping, and caching infrastructure.

---

## 3. Inference & Blending Pipeline

1. **Exposure Normalization:** Global `exposure_scale` is computed from the full linear RGB image via `compute_robust_exposure_scale` (99.5th percentile, clamped to `[1.0, 4.0]`) so adjacent tiles share an identical tone reference.
2. **Low-Res Crop Guard:** Very small crops (`min(w, h) < 256 px`) fall back to `deconvolve_linear_rgb_with_progress` because reflect-padding dominates `512/768` deblurring tiles and softens detail.
3. **ROI Mask & Tight Bounding-Box Cropping:**
   - When an ROI mask is supplied and occupies `< 80%` of the frame, `sharpen_linear_rgb` crops to the overlap-padded `mask_active_bbox` (`SHARPEN_TILE_OVERLAP = 64 px`) before generating the tile grid.
   - During export, `export_ops.rs` intersects the stage mask with any active unrotated/unsheared crop rectangle (`axis_aligned_crop_bounds`) so tiles outside the crop are also skipped.
   - Any tile with zero nonzero mask pixels inside its bounds (`tile_has_active_mask`) bypasses ONNX Runtime completely and accumulates unmodified sRGB input pixels with the same Hann weight.
4. **Tiled Inference & Blending:**
   - Overlapping tiles (`overlap = 64 px`) are reflect-padded to `tile_size × tile_size` and blended with a 2D separable Hann window.
   - Numerical guard: if a tile produces values outside `[-2.0, 3.0]` or mean delta `> 0.45`, it falls back cleanly to the input tile (sharpen models) or `smooth_tile_fallback` (denoise models).
   - Output is converted back to scene-linear RGB preserving out-of-range highlights (`original_scaled - model_input`), blended by `strength`, and color-stabilized via `preserve_low_frequency_color`.

---

## 4. Preview Caching Strategy

`ai_worker.rs` uses three complementary cache layers to avoid redundant ONNX inference during interactive editing:

1. **`result_cache` (LRU 6):** Exact `(path, proxy_max_edge, region, step_keys)` match returns packed `Rgba16Float` XYZ bytes immediately.
2. **`stage_full_cache` (LRU 8):** Stores unblended stage outputs keyed with `masks_key` (mask revisions + opacities). Lookups check exact `region` first, then any cached superset region where `cached_region.contains(ai_region)` so **zooming in** after preview completes crops directly in `< 5 ms` across both single and stacked AI layers. This cache is keyed to the source image, not the display proxy size, so promoting the display proxy during zoom does not invalidate source-space AI results.
3. **`tile_cache` (LRU 96):** Used on the first AI restoration stage via `restore_linear_rgb_region_with_tile_cache`. Caches individual post-guard sRGB tiles on the global image-space grid (`TileCoord { x, y, tile_size }`), so **panning or resizing** only runs inference on newly exposed diff tiles. Because tiles are cached *unmasked*, masked layers safely reuse them too.

---

## 5. Performance Notes

Measured on `DSC06928.ARW` (`9504 × 6336`, `Peacock` mask = `6.0%` pixels / `21.6%` bbox, crop `6958 × 4638`):
- **Before ROI skipping / bbox crop:** `AI Sharpen` (`Restormer Defocus`) took **`228.6 s`** (~308 tiles).
- **After ROI tile skipping + `ai_mask_cache`:** **`40.6 s`** (45 active tiles, **5.6× faster**).
- **After tight mask-bbox cropping:** **`33.7 s`** (38 active tiles, **6.8× faster**).

See [2026-12-29-pipeline-benchmark.md](benchmarks/2026-12-29-pipeline-benchmark.md) for the full breakdown.
