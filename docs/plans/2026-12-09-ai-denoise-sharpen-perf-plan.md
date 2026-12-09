# AI Denoise & Sharpen Performance Plan (GPU & CPU)

**Date:** 2026-12-09
**Revised against:** `rawsuite-develop-ai` (`lib.rs`, `sharpen.rs`), `rawsuite-develop-app` (`ai_worker.rs`, `export_ops.rs`), and measured times in [docs/benchmarks/2026-12-07-ai-models-benchmark.md](../benchmarks/2026-12-07-ai-models-benchmark.md)
**Target crates:** `rawsuite-develop-ai`, `rawsuite-develop-app`
**Goal:** Cut full-resolution AI Denoise / AI Sharpen time on the machines we already measure, without promising a runtime the current ONNX graphs cannot reach.

Measured DirectML baseline on an RTX 3080 Laptop (`onnxruntime.dll` 1.24.2), ~60.22 MP (`9504×6336`):

| Model | Full frame | Warm `512×512` tile |
| :--- | :--- | :--- |
| Ivme Denoise v1 | ~38 s (`0.64 s/MP`) | ~3.1 s cold (`11.9 s/MP` incl. load) |
| NAFNet SIDD | ~51–52 s (`0.86 s/MP`) | ~7.9 s (`30 s/MP` incl. load) |
| SCUNet PSNR / GAN | ~59–61 s (`0.98–1.01 s/MP`) | `0.196 s` warm (`0.75 s/MP`) |
| NAFNet REDS / Deblur | ~49–66 s typical; **721 s** on `DSC06495` | `0.15–0.22 s` warm |
| Restormer Defocus / Motion | ~210–380 s typical; **1989 s** on `DSC06495` | Motion patch `9.5 s` (not a healthy warm tile) |
| Fast deconvolution | ~4–5 s | CPU only |

A warm SCUNet tile is already ~`0.75 s/MP`. Sixty megapixels at that rate is ~45 s before overlap, packing, and blending. **`< 6 s` GPU and `< 25 s` CPU on these graphs are not planning targets.** They need a different model or a large TensorRT/FP16 win that has not been measured. Milestones below are set from the table above.

---

## 1. What is already implemented

`2026-12-06-scunet-directml-gpu-plan.md` is in the product, not a pending design.

1. **DirectML is wired.** `create_ort_session_with_ep` in `rawsuite-develop-ai/src/lib.rs` appends `DirectML` then `CPU` on Windows when `allow_directml` is set. Sessions use `GraphOptimizationLevel::Level3`, `with_memory_pattern(false)`, and `with_parallel_execution(false)`. `rawsuite-develop-app/resources/ai/onnxruntime.dll` is the CPU + DirectML build (`onnxruntime_providers_shared.dll` ships beside it). Preferences already persist `use_gpu_for_ai_denoise` and `use_gpu_for_ai_sharpen` (`UiState` / settings, not `DevelopParams`).
2. **Models and tile geometry are not one `896` SCUNet.**
   - `ivme-denoise-v1.onnx` is the noise-map model in `lib.rs`: dynamic spatial size, `TILE_SIZE = 896`, `TILE_OVERLAP = 96`, padded to a multiple of 8, batch fixed at `[1, 3, H, W]` plus `sigma_map`. ~96 tiles on a 61 MP frame is this model only.
   - SCUNet GAN/PSNR, NAFNet SIDD, NAFNet Deblur, NAFNet REDS, and both Restormers go through `Sharpener` in `sharpen.rs`. Tile size is the static square spatial dim on the first input (the DirectML rewrites are `512×512`). Fallback if the dim is dynamic: `512` on GPU, `768` on CPU. Overlap is `32`.
3. **Thread counts are already explicit.** DirectML sessions use `min(logical_cpus, 4)` intra-op threads. CPU sessions use `(logical − 1)` clamped to `4..=16`. Tile packing uses Rayon, then `session.run()` is a single-threaded loop (`batch = 1`).
4. **Preview strength scrub is partly cached.** `ai_worker.rs` keeps an 8-entry `stage_full_cache` of the unblended crop and a 6-entry final LRU. SCUNet and any stage with `strength <= 1` (and every sharpen stage) infer at strength `1.0` and `blend_linear_rgb` afterward. The viewport already runs AI on the visible `PreviewRegion`, then Lanczos-downscales when the proxy is not full resolution. Export (`export_ops.rs`) does not use that cache; it calls `run_ai_denoise` / `run_ai_sharpen` once on the full frame at the real strength.
5. **Masks are applied after a full inference.** Both preview and export rasterize the mask and `apply_masked_rgb` only once every tile has run.

---

## 2. Remaining bottlenecks (in cost order)

1. **Forward-pass time of the static `512` graphs.** SCUNet’s warm tile says the GPU is compute-bound. Fewer kernel launches help the gap between `0.75 s/MP` and `1.0 s/MP` (about 20–25%), not an order of magnitude. Restormer and the `DSC06495` NAFNet Deblur outlier (12–33 s/MP) are a separate failure mode from steady SCUNet tiling.
2. **No tile culling.** A brush, MobileSAM, or ADE20K mask still pays for every tile, including tiles whose coverage is 0.
3. **`batch = 1` and fresh tile allocations.** Each tile builds a new `Vec`, a new `Tensor`, and a new `session.run()`. Input dim 0 on the rewritten graphs is static `1`, so raising the batch in the session builder will not work until a new ONNX artifact exists.
4. **CPU intra-op width is logical cores, capped at 16.** Hyperthreads are included. There is no second ORT session. Full-frame CPU time was not measured; the `512` patch (`SCUNet` ~15 s, ~57 s/MP) implies on the order of **15 minutes** for 60 MP, so a 1.5× threading win does not produce a `< 25 s` export.
5. **NAFNet SIDD strength above 100% re-runs inference for no output change.** `max_blend_strength` passed for NAFNet SIDD is `1.0`, but `can_blend_from_full` is true for SCUNet only (plus `strength <= 1` and all sharpen stages). `250%`–`1000%` SIDD previews call ORT again and then `strength.min(1.0)` inside `Sharpener`.
6. **Sharpen preview blend is not the export path when the gradient guard fires.** Export passes the real strength into `restore_linear_rgb_with_progress`. Preview infers at `1.0`, and the `mean_luma_gradient` fallback (the reason `DSC01686` at 50% and 100% matches Fast Deconvolution) depends on that blended image. Extrapolating a fallback result does not match a `250%` neural export.
7. **Ivme strength is inside the noise map.** `sigma_scale = strength.max(1.0)` and blend continues up to `1.5`. Strength changes above 100% must re-infer. A post-hoc lerp is valid only for `strength <= 1`.
8. **Denoise and sharpen do not share work, and should not share a `SigmaGrid`.** Only Ivme consumes `sigma_map`. SCUNet/NAFNet denoise are image-only. Each pass owns its `exposure_scale`, sRGB conversion, and Hann accumulation. Fusion saves a buffer and a round trip; it does not remove a model.
9. **Hann accumulation is a full-frame `f32` image plus a weight plane on the CPU** (~0.95 GB at 61 MP). That is real, and it is small next to a 60 s GPU pass.

CUDA and TensorRT execution providers are not linked. Adding them is a new redistributable and a new code path, not a flag on the current DirectML session.

---

## 3. Work to do

### 3.1 Masked-tile skip (preview and export)

Before the tile loop in `Denoiser::denoise_linear_rgb` and `Sharpener::sharpen_linear_rgb`, accept an optional coverage crop. Skip `session.run` when the tile’s max coverage is 0 and write the source pixels through the same Hann weights so uncovered seams stay continuous. Partial coverage still runs the tile; the existing `apply_masked_rgb` stays the final composite.

This is the only change that scales with how small the mask is. A subject mask should approach `(covered_tiles / total_tiles)` times the full-frame time, plus packing of the skipped tiles.

Do this in the AI crate so export and the worker share it. Today both mask only after the full buffer returns.

### 3.2 Stop redundant NAFNet SIDD runs, and separate sharpen fallback from the preview cache

- Treat NAFNet SIDD like SCUNet in `ai_worker.rs`: infer at strength `1.0`, blend in the worker, because `max_blend_strength` is already `1.0`.
- For sharpen, either run the real strength whenever it can change the gradient fallback, or cache the pre-blend neural image and the fallback decision separately. Slider scrub stays on the cached image only when the fallback outcome is unchanged.

### 3.3 Ivme tile and buffer cleanup (dynamic shapes only)

Ivme’s spatial dims are dynamic. On this path only:

- Reuse one image tensor and one `sigma_map` tensor for the job instead of allocating per tile.
- Try a larger tile (`1280` or `1536`, still a multiple of 8) and a smaller overlap on high-VRAM GPUs, and record tile count, VRAM, and 60 MP time against the current `896` / `96` (~96 tiles). Keep `896` if a larger tile trips WDDM TDR or quality at the seams.
- Do not retile SCUNet, NAFNet, or Restormer this way. Their ONNX spatial dims are fixed at `512`.

### 3.4 Fixed-batch ONNX variants, one model at a time

Read input dim 0. Batch in-process only when it is dynamic. For the static-`1` DirectML graphs, export a second artifact with a fixed batch (`2` or `4`) and a static `512` spatial size, and select it only when `use_gpu` is on and a VRAM check passes.

Prove it on **NAFNet REDS** first (fastest healthy neural sharpener, ~49 s / 60 MP). Adopt the same export for SCUNet only if REDS shows a clear wall-time drop rather than a launch-count drop. Keep DirectML’s `memory_pattern = false` and `parallel_execution = false`. One engine shape only: pad the last batch to the compiled `B` if a TensorRT build is ever added later.

Restormer stays at batch 1 until the `DSC06495` outliers in §3.5 are explained. A wider batch makes TDR more likely, not less.

### 3.5 Restormer and `DSC06495` outliers

`DSC06495` NAFNet Deblur at 721 s and Restormer Defocus at 1989 s are not the steady ~1 s/MP regime. Before any new execution provider:

- Log per-tile `session.run` time and count exploded-tile fallbacks (`(-0.25..=1.25)` guard in `sharpen.rs`).
- Confirm whether a single tile is resetting the DirectML device / TDR.
- If Restormer cannot stay under ~3 s/MP on that file, keep recommending NAFNet for heavy defocus in the models guide and do not spend the batching work on Restormer first.

### 3.6 CPU sessions

- Set CPU `intra_op` from physical cores when the OS exposes them, and keep `inter_op = 1`. Leave the DirectML cap at 4.
- Benchmark `1 × N` vs `2 × N/2` sessions in `perf_models.rs` on Ivme only. Publish the winner; do not enable two sessions for the `512` SCUNet graph until a full-frame CPU number exists.
- INT8 stays off by default. Gate it on a held-out RAW PSNR check after the threading result is known. A 2× INT8 win on a ~15 minute SCUNet CPU export is still several minutes.

### 3.7 Leave these off the first milestone

- **TensorRT / CUDA EP and a four-way device picker.** DirectML remains the Windows GPU path (NVIDIA, AMD, Intel) via the two existing checkboxes. A TensorRT build is optional, needs its own DLLs and an engine cache, and has to beat the §3.4 DirectML batch on the same 60 MP files before it becomes a setting.
- **GPU Hann blend in `rawsuite-develop-gpu`.** Revisit after inference is no longer ~95% of export time. The CPU blend is large in bytes and small in seconds.
- **Sharing one `SigmaGrid` across denoise and sharpen.** Sharpen does not read it. If both stages are enabled, the useful fuse is narrower: keep the exposure scale and avoid a second full-frame temporary between two image-only models. Do that only after tile culling and Ivme buffer reuse.

---

## 4. Verification

Extend `rawsuite-develop-ai/tests/perf_models.rs`. Keep the existing `512×512` CPU vs DirectML quality run. Add timings only where a model file is present; skip TensorRT rows until that EP exists.

Full-frame targets use the 60 MP DirectML numbers already published, same machine class (RTX 3080 Laptop, ORT 1.24.2):

| Scenario | Milestone | Parity |
| :--- | :--- | :--- |
| Ivme, full frame, DirectML, current `896` tile | **< 30 s** (from ~38 s) | Max abs diff vs current Ivme `< 1e-4` in linear RGB except at new seam overlaps, which must stay within the current Hann blend |
| SCUNet GAN, full frame, DirectML | **< 50 s** (from ~60 s) only if §3.4 beats the warm-tile floor; otherwise record the floor and stop | Max abs diff vs current FP32 DirectML `< 1.5e-2` in sRGB |
| NAFNet REDS, full frame, fixed batch `2` or `4` | Must beat batch-1 by **≥ 1.25×** or the variant is dropped | Same `< 1.5e-2` gate |
| 25% coverage mask | **≤ 0.35×** the matching full-frame time | Pixels with coverage `0` unchanged vs the source |
| NAFNet SIDD preview at `250%` vs `100%` | **No extra `session.run`** | Identical buffer to the 100% result |
| Strength scrub, SCUNet or Ivme `≤ 100%`, cached preview | **< 15 ms**, zero `session.run` | Matches `blend_linear_rgb` of the cached 100% image |
| Sharpen preview vs export at `250%` on a frame that fallbacks at `100%` | Preview and export choose the same path (neural or Fast Deconvolution) | Documented in the models guide if they still differ |
| CPU Ivme, physical-core intra-op | Report s/MP; ship the better of 1-session vs 2-session | Bit-exact vs the current CPU graph on the `512` patch |

Real-RAW confirmation stays sequential `#[ignore]` tests in `ai_worker.rs`, with JPEGs written to `docs/benchmarks/assets/` and tables updated in `docs/benchmarks/2026-12-07-ai-models-benchmark.md`.

---

## 5. Execution order

1. Masked-tile skip in `lib.rs` and `sharpen.rs`, used by `ai_worker.rs` and `export_ops.rs`.
2. NAFNet SIDD strength cache, and sharpen fallback aligned between preview and export.
3. Ivme reusable tensors and a measured larger-tile trial.
4. Profile `DSC06495` Restormer / NAFNet Deblur outliers.
5. Fixed-batch NAFNet REDS ONNX; extend to SCUNet only if the REDS speedup is real.
6. CPU intra-op = physical cores, then the Ivme two-session benchmark.
7. TensorRT, INT8, and GPU Hann blending only after the rows in §4 say the DirectML graph still has headroom.
