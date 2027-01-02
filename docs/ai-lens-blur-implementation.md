# AI Lens Blur Implementation — RawSuite: Develop

**Status:** Implemented (local ONNX Runtime Depth Anything V2 Small + wgpu bokeh compute shader)  
**Last reviewed:** 2026-12-30

This document describes the technical implementation of **AI Lens Blur** (depth-aware bokeh) in **RawSuite: Develop**. For design rationale and phase history, see the [AI Depth-Aware Lens Blur plan](plans/2026-12-29-ai-depth-aware-blur-plan.md). For masking details, see [AI Mask Implementation](ai-mask-implementation.md). For asset tracking and Git LFS rules, see [Managing Large Model Assets with Git LFS](model-assets-and-git-lfs.md).

---

## 1. Architecture & Crate Ownership

| Crate / File | Responsibility |
|---|---|
| `rawsuite-develop-ai/src/depth.rs` | `DepthMap` schema, SHA-256 verification, ONNX Runtime session cache (DirectML GPU / CPU fallback), `518 × 518` ImageNet preprocessing, disparity normalization, `f32` bilinear upsampling, and He et al. 3×3 RGB color-covariance Guided Filter edge refinement. |
| `rawsuite-develop-gpu/src/lens_blur.rs` | `LensBlurPipeline` & `LensBlurUniforms` executing a depth-aware bokeh scatter/gather WGSL compute pass on `Rgba8Unorm` textures. |
| `rawsuite-develop-app/src/app/depth_worker.rs` | Background worker thread (`rawsuite-develop-depth-worker`) with generation-based cancellation, `rayon`-parallelized sRGB proxy conversion, and persistent disk cache (`~/.rawsuite-develop/cache/depth/*.rsd`); legacy entries are migrated from the platform cache directory. |
| `rawsuite-develop-app/src/app/mod.rs` | Per-image `depth_map` / `depth_tex` (`R8Unorm`) cache, layer execution loop with `MaskCompositePipeline` support, image-switch cancellation, and bottom elapsed-time progress bar with `Cancel` button. |
| `rawsuite-develop-app/src/app/export_ops.rs` | Reuses active session `cached_depth` when exporting the loaded image (falls back to running depth estimation on cold batch exports) and executes `LensBlurPipeline` at **64 samples** with optional mask compositing. |
| `rawsuite-develop-app/src/app/inspector.rs` | **AI Lens Blur** layer controls (enable, model dropdown, `Amount`, `Focal Depth %`, `Focal Range %`, `Bokeh Boost`, focus-point picker, `Visualize: Off / Depth / Focus Band`, `Recompute Depth`). |

---

## 2. Bundled Models, Checksums & Licenses

All depth models live under `rawsuite-develop-app/resources/ai/`, are tracked by **Git LFS** (`*.onnx` and `*.onnx.data` in `.gitattributes`), and are verified by SHA-256 before session creation (including external `.data` weights for `DA3 Base`). Switching models evicts the previous depth session on the same execution provider to avoid piling up DirectML VRAM arenas. No runtime downloads occur.

| Model | File(s) | Size | SHA-256 | Input Schema / Norm | Output | License |
|---|---|---:|---|---|---|---|
| **Depth Anything V2 Small (FP16)** | `depth-anything-v2-small.onnx` | 47.3 MB | `2df6223f206b5164e21f664ace61dabeb9bb6a49b8b5a3e00510b4807d0f5b04` | `[1, 3, H, W]` dynamic ×14 (`728` long edge), ImageNet | Disparity (inverted) | Apache-2.0 (`MODEL-LICENSE-APACHE-2.0.txt`, `DEPTH-ANYTHING-V2-NOTICE.txt`) |
| **Depth Anything V2 Base (FP16)** *(default)* | `depth-anything-v2-base.onnx` | 185.6 MB | `822e6c12f36cd46753dcf229ce87199310533de2d533a527756b8ef30a76d158` | `[1, 3, H, W]` dynamic ×14 (`728` long edge), ImageNet | Disparity (inverted) | CC-BY-NC-4.0 (`DEPTH-ANYTHING-V2-BASE-LICENSE.txt`, `DEPTH-ANYTHING-V2-BASE-NOTICE.txt`) |
| **Depth Anything V3 Base** | `da3_base.onnx` + `da3_base.onnx.data` | 509.8 MB | `.onnx`: `fcc31ec5cfff47f3c679afc4e07928fcaf7967f4a9f8b281dba28f1eac816d44`<br>`.data`: `8bbad9abd77467e2e4102c34786d238205635a29c2b26e5b72eeaf3582413a0c` | `[1, 1, 3, H, W]` + identity `extrinsics_in` + pinhole `intrinsics_in`, ImageNet | Depth (lower = near) | Apache-2.0 (`MODEL-LICENSE-APACHE-2.0.txt`, `DEPTH-ANYTHING-V3-BASE-NOTICE.txt`) |
| **Apple Depth Pro (Q4F16)** | `depth-pro-q4f16.onnx` | 572.5 MB | `714842d1e17986a6ae6bac18a7c66bd6e041aa88acf714e7b494a206cce5c2dc` | `[1, 3, 1536, 1536]`, `[-1, 1]` | Metric depth (lower = near) | Apple AMLR (`DEPTH-PRO-LICENSE.txt`, `DEPTH-PRO-NOTICE.txt`) |

> [!WARNING]
> **Package Size & License Note:** Bundling all 4 depth models brings `resources/ai/` to **`3,025.4 MB` (`2.95 GB`)** and the uncompressed release package to **`~3,055 MB` (`2.98 GB`)**, which exceeds GitHub Releases' **2 GiB single-asset limit**. Consider trimming to the best model(s) or splitting optional models into a separate downloadable pack before publishing a release. Note also that `Depth Anything V2 Base` (**CC-BY-NC-4.0**) and `Apple Depth Pro` (**Apple AMLR**) carry non-commercial restrictions.

---

## 3. Depth Estimation Pipeline

1. **Disk Cache Check:** `depth_worker.rs` checks `~/.rawsuite-develop/cache/depth/<hash>.rsd` (header magic `RSD2` + `width: u32` + `height: u32` + raw `u8` depth payload), keyed by source filename, file size, modified timestamp, `model_id`, and `proxy_max_edge`. Legacy entries are migrated from the platform cache directory on access. Cache hits load in **`~5 ms`**.
2. **Proxy & Exposure Normalization:** On a cache miss, a `1536 px` linear proxy is built (`raw.build_linear_proxy_rgb(1536)`) and normalized using the `99.5th` percentile white-point (`compute_exposure_white_point`) before `rayon`-parallelized linear-to-sRGB `u8` conversion. This prevents specular highlights from crushing dark feather/foliage edges.
3. **ONNX Inference:** Input is scaled to a dynamic **`728 px` long edge** preserving aspect ratio with both dimensions rounded to multiples of `14` (e.g., `728 × 490` for 3:2 RAWs), normalized with ImageNet mean/std, and run through `depth-anything-v2-small.onnx` (DirectML GPU preferred, CPU fallback).
4. **Disparity Normalization & Two-Pass Edge Refinement:**
   - Raw disparity output is normalized and inverted to `[0.0, 1.0]` `f32` depth (`0` = closest, `1` = farthest).
   - Depth is kept in `f32` through bilinear upsampling back to the proxy resolution `(out_w, out_h)`.
   - A **two-pass** He et al. **3×3 RGB color-covariance Guided Filter** (`guided_refine_mask_color`, `O(N)` separable sliding window) refines the depth map:
     - **Coarse pass:** `r = clamp(max(out_w, out_h) / 36, 16, 36)`, `eps = 1e-3` — collapses wide ~28 px ViT patch halos onto the subject silhouette.
     - **Fine pass:** `r = clamp(max(out_w, out_h) / 256, 4, 6)`, `eps = 1e-4` — snaps onto crisp feathers, fur, and foliage micro-edges.
   - Final values are quantized to `u8` (`0` = near, `255` = far) and saved to the disk cache (key hashes `proxy_max_edge`, so `1536 px` entries do not collide with legacy `1024 px` entries).

---

## 4. GPU Lens Blur Execution & Mask Integration

- **Preview:** Runs `LensBlurPipeline` on the `Rgba8Unorm` developed output at **32 samples** (`max_radius_px = 28.0 * scale`, where `scale = max(proxy_w, proxy_h) / 1200.0`).
- **Export:** Reuses the active session's `cached_depth` if available and runs `LensBlurPipeline` at **64 samples** scaled to export output resolution.
- **Mask Support:** If an `AI Lens Blur` layer has assigned masks (`mask_ids`), the blurred scratch texture is composited over `output_tex` using `MaskCompositePipeline` in preview (cached per-layer `R8Unorm` mask texture) and `apply_masked_rgba8` in export. If masks are assigned but none are enabled, the layer is cleanly skipped.
- **Crop & Geometry Mapping:** `LensBlurUniforms` receives the active `crop_rect`, `rotation_rad`, `rot_center`, `scale`, and `shear` so the depth map always aligns with cropped and straightened views.

---

## 5. UX, Cancellation & Persistence

- Switching images calls `cancel_depth_estimation()` and clears `depth_error` so stale in-flight responses never leave a stuck spinner.
- User cancellation via the bottom overlay **Cancel** button (`cancel_depth_estimation_by_user()`) sets `depth_error = Some("Depth estimation cancelled.")` so the auto-depth loop does not immediately re-trigger on the next frame.
- `AI Lens Blur` layer parameters (`amount`, `focal_depth`, `focal_range`, `bokeh_boost`, `focus_point`, `model_id`, `mask_ids`, `mask_opacities`) persist in the image's `.rawsuite-develop.json` sidecar.
- **Performance (`DSC06928.ARW`):**
  - Cold depth prep + inference + guided filter: **`~1.59 s`** (`99 ms` prep + `1,489 ms` inference/GF).
  - Disk cache reload on reopen: **`5.08 ms`**.
  - GPU Lens Blur pass: **`25.8 ms`** (preview `2560 × 1707`, 32 samples) / **`243.9 ms`** (export `6958 × 4638`, 64 samples).
