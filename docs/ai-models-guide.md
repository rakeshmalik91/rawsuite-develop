# AI Denoise & Sharpen Models Guide (`RawSuite: Develop`)

This document summarizes the purpose, quality characteristics, and measured CPU vs. DirectML GPU performance of every AI Denoise and AI Sharpen model in `RawSuite: Develop`.

> **Test Hardware**: `Intel Core i7-11800H` (CPU), `NVIDIA GeForce RTX 3080 Laptop GPU` (DirectML via `onnxruntime.dll 1.24.2`), `512x512` (`0.262 MP`) test patch (`rawsuite-develop-ai/tests/perf_models.rs`, release build).

## 1. AI Denoise Models

All AI Denoise models operate on scene-linear RGB prior to the GPU develop pipeline and preserve low-frequency luminance and color balance (`preserve_low_frequency_color`, `mean_drift = 0.000000`) so preview and full-resolution export match.

| Model | File | Purpose & Best Use Case | CPU (`512x512`) | DirectML GPU (`512x512`) | Quality (`noisy_rmse 0.04047 →`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SCUNet GAN** | `scunet-gan.onnx` | Best overall for high-ISO / low-light wildlife & fine detail recovery (Swin-Conv-UNet, rewritten to `<=4D` static `512x512` for DirectML). | `15.019s` (`57.29 s/MP`) | `5.020s` cold (`0.196s` warm tile / `0.75 s/MP`) | `0.03545` |
| **SCUNet PSNR** | `scunet-psnr.onnx` | High-fidelity PSNR-optimized denoising without GAN hallucination (rewritten to `<=4D` static `512x512` for DirectML). | `14.167s` (`54.04 s/MP`) | `4.084s` (`15.58 s/MP` incl. load) | `0.03523` |
| **NAFNet SIDD** | `nafnet-sidd-width64.onnx` | Real-world high-ISO sensor noise reduction trained on SIDD (`512x512` GPU tiles). | `20.271s` (`77.33 s/MP`) | `7.882s` (`30.07 s/MP` incl. load) | `0.03846` |
| **Ivme Denoise v1** | `ivme-denoise-v1.onnx` | Fast lightweight noise-map-guided denoiser for moderate ISO (`sigma_map` input). | `3.986s` (`15.20 s/MP`) | `3.112s` (`11.87 s/MP` incl. load) | `0.03526` |

## 2. AI Sharpen Models

All AI Sharpen models include a low-resolution guard (`width.min(height) < 256`) and a post-inference edge-gradient guard (`mean_luma_gradient`), falling back to edge-aware Richardson-Lucy deconvolution if a neural model would otherwise soften detail.

| Model | File | Purpose & Best Use Case | CPU (`512x512`) | DirectML GPU (`512x512` warm) | Quality (`blurred_grad 0.01057 →`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fast Deconvolution** | *(Built-in analytical)* | Crisp, artifact-free edge-aware Richardson-Lucy luminance deconvolution; ideal for low-res crops or slight softness. | `0.264s` (`1.01 s/MP`) | — (CPU) | `0.01791` |
| **NAFNet Deblur** | `deblurring-nafnet-2025may.onnx` | General-purpose deblurring and detail restoration. | `9.353s` (`35.68 s/MP`) | `0.215s` (`0.82 s/MP`, **43.5× faster**) | `0.01401` |
| **NAFNet REDS** | `nafnet-reds-width64.onnx` | Heavy motion/frame deblurring trained on REDS. | `6.332s` (`24.16 s/MP`) | `0.147s` (`0.56 s/MP`, **43.1× faster**) | `0.01393` |
| **Restormer Defocus** | `restormer-defocus.onnx` | Out-of-focus / missed-focus optical deblurring (`512x512` GPU tiles to stay under WDDM TDR). | `29.052s` (`110.83 s/MP`) | `0.765s` (`2.92 s/MP`, **38.0× faster**) | `0.01445` |
| **Restormer Motion** | `restormer-motion.onnx` | Directional camera-shake / motion blur removal. | `28.873s` (`110.14 s/MP`) | `9.534s` (`36.37 s/MP`) | `0.01194` |

## 3. Real-RAW GPU Benchmarks & Sample Outputs (Full `9504x6336` / `60.22 MP` Images)

Generated sequentially by `bench_real_raw_denoise_and_sharpen_samples` (`rawsuite-develop-app/src/app/ai_worker.rs`) on `NVIDIA GeForce RTX 3080 Laptop GPU` (DirectML, full-resolution `TiledPipeline` `AgX` + `LinearRec2020`).

### 3.1 Low-Light Noise — `resources/denoise-test/DSC03465.ARW` (`6000x4000`, `24.00 MP`, ISO 64000)

| Variant | GPU Time (`24.00 MP`) | Throughput (`s/MP`) | Output |
| :--- | :--- | :--- | :--- |
| **Before (No AI)** | — | — | ![DSC03465 Before](benchmarks/DSC03465_before.jpg) |
| **Ivme Denoise v1** | `15.921s` | `0.66 s/MP` | ![DSC03465 Ivme](benchmarks/DSC03465_ivme.jpg) |
| **NAFNet SIDD** | `22.491s` | `0.94 s/MP` | ![DSC03465 NAFNet SIDD](benchmarks/DSC03465_nafnet_sidd.jpg) |
| **SCUNet PSNR** | `24.739s` | `1.03 s/MP` | ![DSC03465 SCUNet PSNR](benchmarks/DSC03465_scunet_psnr.jpg) |
| **SCUNet GAN** | `24.756s` | `1.03 s/MP` | ![DSC03465 SCUNet GAN](benchmarks/DSC03465_scunet_gan.jpg) |

### 3.2 Foggy / Atmospheric Noise — `resources/denoise-test/DSC00773.ARW` (`9504x6336`, `60.22 MP`, ISO 1600)

| Variant | GPU Time (`60.22 MP`) | Throughput (`s/MP`) | Output |
| :--- | :--- | :--- | :--- |
| **Before (No AI)** | — | — | ![DSC00773 Before](benchmarks/DSC00773_before.jpg) |
| **Ivme Denoise v1** | `38.241s` | `0.64 s/MP` | ![DSC00773 Ivme](benchmarks/DSC00773_ivme.jpg) |
| **NAFNet SIDD** | `52.099s` | `0.87 s/MP` | ![DSC00773 NAFNet SIDD](benchmarks/DSC00773_nafnet_sidd.jpg) |
| **SCUNet PSNR** | `59.075s` | `0.98 s/MP` | ![DSC00773 SCUNet PSNR](benchmarks/DSC00773_scunet_psnr.jpg) |
| **SCUNet GAN** | `60.784s` | `1.01 s/MP` | ![DSC00773 SCUNet GAN](benchmarks/DSC00773_scunet_gan.jpg) |

### 3.3 Motion Blur — `resources/sharpen-test/DSC01686.ARW` (`9504x6336`, `60.22 MP`, ISO 800)

| Variant | Time (`60.22 MP`) | Throughput (`s/MP`) | Output |
| :--- | :--- | :--- | :--- |
| **Before (No AI)** | — | — | ![DSC01686 Before](benchmarks/DSC01686_before.jpg) |
| **Fast Deconvolution** | `5.449s` (CPU) | `0.09 s/MP` | ![DSC01686 Fast Deconv](benchmarks/DSC01686_fast_deconv.jpg) |
| **NAFNet Deblur** | `65.872s` (GPU) | `1.09 s/MP` | ![DSC01686 NAFNet Deblur](benchmarks/DSC01686_nafnet_deblur.jpg) |
| **NAFNet REDS** | `49.352s` (GPU) | `0.82 s/MP` | ![DSC01686 NAFNet REDS](benchmarks/DSC01686_nafnet_reds.jpg) |
| **Restormer Motion** | `378.628s` (GPU) | `6.29 s/MP` | ![DSC01686 Restormer Motion](benchmarks/DSC01686_restormer_motion.jpg) |

### 3.4 Out of Focus — `resources/sharpen-test/DSC06495.ARW` (`9504x6336`, `60.22 MP`, ISO 400)

| Variant | Time (`60.22 MP`) | Throughput (`s/MP`) | Output |
| :--- | :--- | :--- | :--- |
| **Before (No AI)** | — | — | ![DSC06495 Before](benchmarks/DSC06495_before.jpg) |
| **Fast Deconvolution** | `4.938s` (CPU) | `0.08 s/MP` | ![DSC06495 Fast Deconv](benchmarks/DSC06495_fast_deconv.jpg) |
| **NAFNet Deblur** | `721.186s` (GPU) | `11.98 s/MP` | ![DSC06495 NAFNet Deblur](benchmarks/DSC06495_nafnet_deblur.jpg) |
| **Restormer Defocus** | `1989.160s` (GPU) | `33.03 s/MP` | ![DSC06495 Restormer Defocus](benchmarks/DSC06495_restormer_defocus.jpg) |

### 3.5 Too Soft / General Sharpening — `resources/sharpen-test/DSC09729.ARW` (`9504x6336`, `60.22 MP`, ISO 500)

| Variant | Time (`60.22 MP`) | Throughput (`s/MP`) | Output |
| :--- | :--- | :--- | :--- |
| **Before (No AI)** | — | — | ![DSC09729 Before](benchmarks/DSC09729_before.jpg) |
| **Fast Deconvolution** | `3.859s` (CPU) | `0.06 s/MP` | ![DSC09729 Fast Deconv](benchmarks/DSC09729_fast_deconv.jpg) |
| **NAFNet Deblur** | `62.895s` (GPU) | `1.04 s/MP` | ![DSC09729 NAFNet Deblur](benchmarks/DSC09729_nafnet_deblur.jpg) |
| **NAFNet REDS** | `49.806s` (GPU) | `0.83 s/MP` | ![DSC09729 NAFNet REDS](benchmarks/DSC09729_nafnet_reds.jpg) |
| **Restormer Defocus** | `213.361s` (GPU) | `3.54 s/MP` | ![DSC09729 Restormer Defocus](benchmarks/DSC09729_restormer_defocus.jpg) |
| **Restormer Motion** | `216.425s` (GPU) | `3.59 s/MP` | ![DSC09729 Restormer Motion](benchmarks/DSC09729_restormer_motion.jpg) |

## 4. Running Tests & Benchmarks

- Standard checks (Clippy + workspace unit & integration tests):
  ```bat
  run-all-tests.bat
  ```
- Synthetic CPU vs. DirectML GPU benchmark (`perf_models`):
  ```bat
  run-all-tests.bat --perf
  ```
- Real-RAW GPU benchmark + sample output regeneration:
  ```bat
  cargo test --release -p rawsuite-develop-app real_raw_benchmarks -- --ignored --nocapture
  ```
