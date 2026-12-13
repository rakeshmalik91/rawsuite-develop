# AI Models Benchmark — Denoise, Sharpen & Upscale 2x (`2026-12-13`)

Follow-up to [2026-12-07-ai-models-benchmark.md](2026-12-07-ai-models-benchmark.md) (whose sample images are archived under `2026-12-07/assets/`).

> **Test Hardware**: `Intel Core i7-11800H` (CPU), `NVIDIA GeForce RTX 3080 Laptop GPU` (DirectML via `onnxruntime.dll 1.24.2`), `512x512` (`0.262 MP`) synthetic patch (`rawsuite-develop-ai/tests/perf_models.rs`, release build) and `resources/upscale-test/lozoot-tapestry.jpg` (`469x1063`, `0.50 MP`).

## 1. Improvements Implemented Since `2026-12-07`

1. **DirectML / CPU Session Eviction (`rawsuite-develop-ai/src/sharpen.rs`)**:
   - `SHARPENER` previously cached every `(model_path, allow_directml)` session indefinitely, causing a `1.20 GB` DirectML `BFCArena::AllocateRawInternal` OOM after loading multiple models in sequence.
   - Now evicts the prior session on the same execution provider before loading a new model, preventing VRAM accumulation and cutting warm `Restormer Motion` `512x512` GPU time from `9.534s` down to `0.689s` (**13.8× faster**).
2. **Neural Sharpen Fallback Threshold (`rawsuite-develop-ai/src/sharpen.rs`)**:
   - Relaxed the post-inference `mean_luma_gradient` fallback threshold from `0.98` to `0.75` so neural deblurring models (`NAFNet`, `Restormer`) that clean up background sensor noise at `50%–100%` strength are retained instead of being discarded in favor of Fast Deconvolution.
3. **Warmup-Normalized Denoise & AI Upscale 2x Benchmarks (`rawsuite-develop-ai/tests/perf_models.rs`)**:
   - Added session warmup before timing Denoise models (matching Sharpen) and added **Swin2SR 2x** (`swin2sr-lightweight-x2.onnx`, `8.08 MB`, Apache-2.0) with `4096 px` / `12.0 MP` input upper limits.
4. **Datewise Benchmark Archive & Git LFS Hygiene**:
   - Moved `2026-12-07` assets to `docs/benchmarks/2026-12-07/assets/` and placed `2026-12-13` assets in `docs/benchmarks/2026-12-13/assets/` (all `.jpg` / `.arw` tracked in Git LFS via `.gitattributes`).

## 2. Synthetic `512x512` (`0.262 MP`) CPU vs. DirectML GPU

Baseline: `noisy_rmse=0.04047`, `blurred_grad=0.01057`, `clean_grad=0.01101`.

### 2.1 AI Denoise

| Model | File | CPU (`512x512`) | DirectML GPU (`512x512` warm) | Quality (`rmse 0.04047 →`) | Mean Drift |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ivme Denoise v1** | `ivme-denoise-v1.onnx` | `3.740s` (`14.27 s/MP`) | `1.809s` (`6.90 s/MP`) | `0.03526` | `0.000000` |
| **NAFNet SIDD** | `nafnet-sidd-width64.onnx` | `7.432s` (`28.35 s/MP`) | `0.193s` (`0.74 s/MP`, **38.5×**) | `0.03846` | `0.000000` |
| **SCUNet PSNR** | `scunet-psnr.onnx` | `9.967s` (`38.02 s/MP`) | `0.203s` (`0.77 s/MP`, **49.1×**) | `0.03523` | `0.000000` |
| **SCUNet GAN** | `scunet-gan.onnx` | `5.413s` (`20.65 s/MP`) | `0.203s` (`0.77 s/MP`, **26.7×**) | `0.03545` | `0.000000` |

### 2.2 AI Sharpen

| Model | File | CPU (`512x512`) | DirectML GPU (`512x512` warm) | Quality (`grad 0.01057 →`) | Mean Drift |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fast Deconvolution** | *(Built-in)* | `0.049s` (`0.19 s/MP`) | — (CPU) | `0.01791` | — |
| **NAFNet Deblur** | `deblurring-nafnet-2025may.onnx` | `8.406s` (`32.07 s/MP`) | `0.237s` (`0.91 s/MP`, **35.5×**) | `0.01401` | `0.000000` |
| **NAFNet REDS** | `nafnet-reds-width64.onnx` | `5.692s` (`21.71 s/MP`) | `0.159s` (`0.61 s/MP`, **35.8×**) | `0.01393` | `0.000000` |
| **Restormer Defocus** | `restormer-defocus.onnx` | `24.083s` (`91.87 s/MP`) | `0.688s` (`2.63 s/MP`, **35.0×**) | `0.01445` | `0.000000` |
| **Restormer Motion** | `restormer-motion.onnx` | `23.915s` (`91.23 s/MP`) | `0.689s` (`2.63 s/MP`, **34.7×**) | `0.01194` | `0.000000` |

### 2.3 AI Upscale 2×

| Model | File | CPU (`512x512 → 1024x1024`) | DirectML GPU (`512x512 → 1024x1024` warm) | Limits |
| :--- | :--- | :--- | :--- | :--- |
| **Swin2SR Lightweight 2×** | `swin2sr-lightweight-x2.onnx` | `25.120s` (`95.83 s/MP`) | `2.413s` (`9.21 s/MP`, **10.4×**) | Max `4096 px` edge, `12.0 MP` input |

## 3. Full-Size RAW Denoise & Sharpen Comparison (`2026-12-07` vs. `2026-12-13`)

Generated sequentially by `bench_2026_12_13_full_size_comparison` (`rawsuite-develop-app/src/app/ai_worker.rs`, DirectML GPU, `100%` strength, `AgX` + `LinearRec2020`).

### 3.1 Full-Size Denoise — `DSC03465.ARW` (`6000x4000`, `24.00 MP`, ISO 64000)

| Model | `2026-12-07` Time | `2026-12-13` Time | Output (`2026-12-13`) |
| :--- | :--- | :--- | :--- |
| **Ivme Denoise v1** | `15.921s` (`0.66 s/MP`) | `31.258s` (`1.30 s/MP`) | [<img src="2026-12-13/assets/DSC03465_ivme.jpg" width="140" />](2026-12-13/assets/DSC03465_ivme.jpg) |
| **NAFNet SIDD** | `22.491s` (`0.94 s/MP`) | `37.806s` (`1.58 s/MP`) | [<img src="2026-12-13/assets/DSC03465_nafnet_sidd.jpg" width="140" />](2026-12-13/assets/DSC03465_nafnet_sidd.jpg) |
| **SCUNet GAN** | `24.756s` (`1.03 s/MP`) | `37.572s` (`1.57 s/MP`) | [<img src="2026-12-13/assets/DSC03465_scunet_gan.jpg" width="140" />](2026-12-13/assets/DSC03465_scunet_gan.jpg) |

*(Note: `2026-12-13` denoised runs were executed under higher concurrent thermal/background load; `512x512` warm-session kernel times above isolate the per-tile speedup.)*

### 3.2 Full-Size Sharpen — `DSC01686.ARW` (`9504x6336`, `60.22 MP`, ISO 800)

| Model | `2026-12-07` Time | `2026-12-13` Time | Delta | Output (`2026-12-13`) |
| :--- | :--- | :--- | :--- | :--- |
| **Fast Deconvolution** (CPU) | `5.449s` (`0.09 s/MP`) | `4.367s` (`0.07 s/MP`) | **19.9% faster** | [<img src="2026-12-13/assets/DSC01686_fast_deconv.jpg" width="140" />](2026-12-13/assets/DSC01686_fast_deconv.jpg) |
| **NAFNet Deblur** | `65.872s` (`1.09 s/MP`) | `83.377s` (`1.38 s/MP`) | `+26.6%` | [<img src="2026-12-13/assets/DSC01686_nafnet_deblur.jpg" width="140" />](2026-12-13/assets/DSC01686_nafnet_deblur.jpg) |
| **NAFNet REDS** | `49.352s` (`0.82 s/MP`) | `48.301s` (`0.80 s/MP`) | **2.1% faster** | [<img src="2026-12-13/assets/DSC01686_nafnet_reds.jpg" width="140" />](2026-12-13/assets/DSC01686_nafnet_reds.jpg) |
| **Restormer Motion** | `378.628s` (`6.29 s/MP`) | `235.506s` (`3.91 s/MP`) | **37.8% faster** (`1.61×`) | [<img src="2026-12-13/assets/DSC01686_restormer_motion.jpg" width="140" />](2026-12-13/assets/DSC01686_restormer_motion.jpg) |

## 4. Real-Image AI Upscale 2× Sample

Generated by `bench_upscale_sample` (`rawsuite-develop-app/src/app/ai_worker.rs`):

| Image | Before (`469x1063`, `0.50 MP`) | Swin2SR 2× (`938x2126`) |
| :--- | :--- | :--- |
| **`resources/upscale-test/lozoot-tapestry.jpg`** | [<img src="2026-12-13/assets/lozoot-tapestry_before.jpg" width="160" />](2026-12-13/assets/lozoot-tapestry_before.jpg) | CPU: `25.957s` (`52.07 s/MP`) · DirectML GPU: `2.739s` (`5.49 s/MP`, **9.5×**)<br>[<img src="2026-12-13/assets/lozoot-tapestry_swin2sr_2x.jpg" width="160" />](2026-12-13/assets/lozoot-tapestry_swin2sr_2x.jpg) |

## 5. Running Benchmarks

```powershell
# Synthetic CPU vs. DirectML GPU benchmark (Denoise, Sharpen, Upscale 2x)
cargo test --release -p rawsuite-develop-ai --test perf_models -- --ignored --nocapture

# Full-size RAW Denoise & Sharpen comparison (DSC03465.ARW, DSC01686.ARW)
cargo test --release -p rawsuite-develop-app bench_2026_12_13_full_size_comparison -- --ignored --nocapture

# Real-image AI Upscale 2x sample
cargo test --release -p rawsuite-develop-app bench_upscale_sample -- --ignored --nocapture
```
