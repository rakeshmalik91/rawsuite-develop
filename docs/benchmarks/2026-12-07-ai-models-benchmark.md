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

## 3. Full-Resolution Real-RAW Model Benchmarks (`100%` Strength)

Generated sequentially by `real_raw_benchmarks` (`rawsuite-develop-app/src/app/ai_worker.rs`) on `NVIDIA GeForce RTX 3080 Laptop GPU` (DirectML, full-resolution `TiledPipeline` `AgX` + `LinearRec2020`).

### 3.1 Model Benchmark — Denoise

| Image / Scenario | Before | Built-in IVME | NAFNet SIDD | SCUNet PSNR | SCUNet GAN |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`DSC03465.ARW`**<br>Low-Light (`6000x4000`, `24.00 MP`, ISO 64000) | [<img src="2026-12-07/assets/DSC03465_before.jpg" width="120" />](2026-12-07/assets/DSC03465_before.jpg) | `15.921s` (`0.66 s/MP`)<br>[<img src="2026-12-07/assets/DSC03465_ivme.jpg" width="120" />](2026-12-07/assets/DSC03465_ivme.jpg) | `22.491s` (`0.94 s/MP`)<br>[<img src="2026-12-07/assets/DSC03465_nafnet_sidd.jpg" width="120" />](2026-12-07/assets/DSC03465_nafnet_sidd.jpg) | `24.739s` (`1.03 s/MP`)<br>[<img src="2026-12-07/assets/DSC03465_scunet_psnr.jpg" width="120" />](2026-12-07/assets/DSC03465_scunet_psnr.jpg) | `24.756s` (`1.03 s/MP`)<br>[<img src="2026-12-07/assets/DSC03465_scunet_gan.jpg" width="120" />](2026-12-07/assets/DSC03465_scunet_gan.jpg) |
| **`DSC00773.ARW`**<br>Foggy (`9504x6336`, `60.22 MP`, ISO 1600) | [<img src="2026-12-07/assets/DSC00773_before.jpg" width="120" />](2026-12-07/assets/DSC00773_before.jpg) | `38.241s` (`0.64 s/MP`)<br>[<img src="2026-12-07/assets/DSC00773_ivme.jpg" width="120" />](2026-12-07/assets/DSC00773_ivme.jpg) | `52.099s` (`0.87 s/MP`)<br>[<img src="2026-12-07/assets/DSC00773_nafnet_sidd.jpg" width="120" />](2026-12-07/assets/DSC00773_nafnet_sidd.jpg) | `59.075s` (`0.98 s/MP`)<br>[<img src="2026-12-07/assets/DSC00773_scunet_psnr.jpg" width="120" />](2026-12-07/assets/DSC00773_scunet_psnr.jpg) | `60.784s` (`1.01 s/MP`)<br>[<img src="2026-12-07/assets/DSC00773_scunet_gan.jpg" width="120" />](2026-12-07/assets/DSC00773_scunet_gan.jpg) |
| **`DSC09426.ARW`**<br>General High-ISO (`6240x4160`, `25.96 MP`, ISO 16000) | [<img src="2026-12-07/assets/DSC09426_before.jpg" width="120" />](2026-12-07/assets/DSC09426_before.jpg) | `19.620s` (`0.76 s/MP`)<br>[<img src="2026-12-07/assets/DSC09426_ivme.jpg" width="120" />](2026-12-07/assets/DSC09426_ivme.jpg) | `23.320s` (`0.90 s/MP`)<br>[<img src="2026-12-07/assets/DSC09426_nafnet_sidd.jpg" width="120" />](2026-12-07/assets/DSC09426_nafnet_sidd.jpg) | `25.893s` (`1.00 s/MP`)<br>[<img src="2026-12-07/assets/DSC09426_scunet_psnr.jpg" width="120" />](2026-12-07/assets/DSC09426_scunet_psnr.jpg) | `26.060s` (`1.00 s/MP`)<br>[<img src="2026-12-07/assets/DSC09426_scunet_gan.jpg" width="120" />](2026-12-07/assets/DSC09426_scunet_gan.jpg) |
| **`DSC03475.ARW`**<br>General Moderate-ISO (`9504x6336`, `60.22 MP`, ISO 2000) | [<img src="2026-12-07/assets/DSC03475_before.jpg" width="120" />](2026-12-07/assets/DSC03475_before.jpg) | `39.812s` (`0.66 s/MP`)<br>[<img src="2026-12-07/assets/DSC03475_ivme.jpg" width="120" />](2026-12-07/assets/DSC03475_ivme.jpg) | `51.523s` (`0.86 s/MP`)<br>[<img src="2026-12-07/assets/DSC03475_nafnet_sidd.jpg" width="120" />](2026-12-07/assets/DSC03475_nafnet_sidd.jpg) | `58.932s` (`0.98 s/MP`)<br>[<img src="2026-12-07/assets/DSC03475_scunet_psnr.jpg" width="120" />](2026-12-07/assets/DSC03475_scunet_psnr.jpg) | `59.088s` (`0.98 s/MP`)<br>[<img src="2026-12-07/assets/DSC03475_scunet_gan.jpg" width="120" />](2026-12-07/assets/DSC03475_scunet_gan.jpg) |

### 3.2 Model Benchmark — Sharpen

| Image / Scenario | Before | Fast Deconvolution (CPU) | NAFNet Deblur | NAFNet REDS | Restormer Defocus | Restormer Motion |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`DSC01686.ARW`**<br>Motion Blur (`9504x6336`, `60.22 MP`, ISO 800) | [<img src="2026-12-07/assets/DSC01686_before.jpg" width="120" />](2026-12-07/assets/DSC01686_before.jpg) | `5.449s` (`0.09 s/MP`)<br>[<img src="2026-12-07/assets/DSC01686_fast_deconv.jpg" width="120" />](2026-12-07/assets/DSC01686_fast_deconv.jpg) | `65.872s` (`1.09 s/MP`)<br>[<img src="2026-12-07/assets/DSC01686_nafnet_deblur.jpg" width="120" />](2026-12-07/assets/DSC01686_nafnet_deblur.jpg) | `49.352s` (`0.82 s/MP`)<br>[<img src="2026-12-07/assets/DSC01686_nafnet_reds.jpg" width="120" />](2026-12-07/assets/DSC01686_nafnet_reds.jpg) | — | `378.628s` (`6.29 s/MP`)<br>[<img src="2026-12-07/assets/DSC01686_restormer_motion.jpg" width="120" />](2026-12-07/assets/DSC01686_restormer_motion.jpg) |
| **`DSC06495.ARW`**<br>Out of Focus (`9504x6336`, `60.22 MP`, ISO 400) | [<img src="2026-12-07/assets/DSC06495_before.jpg" width="120" />](2026-12-07/assets/DSC06495_before.jpg) | `4.938s` (`0.08 s/MP`)<br>[<img src="2026-12-07/assets/DSC06495_fast_deconv.jpg" width="120" />](2026-12-07/assets/DSC06495_fast_deconv.jpg) | `721.186s` (`11.98 s/MP`)<br>[<img src="2026-12-07/assets/DSC06495_nafnet_deblur.jpg" width="120" />](2026-12-07/assets/DSC06495_nafnet_deblur.jpg) | — | `1989.160s` (`33.03 s/MP`)<br>[<img src="2026-12-07/assets/DSC06495_restormer_defocus.jpg" width="120" />](2026-12-07/assets/DSC06495_restormer_defocus.jpg) | — |
| **`DSC09729.ARW`**<br>Too Soft / General (`9504x6336`, `60.22 MP`, ISO 500) | [<img src="2026-12-07/assets/DSC09729_before.jpg" width="120" />](2026-12-07/assets/DSC09729_before.jpg) | `3.859s` (`0.06 s/MP`)<br>[<img src="2026-12-07/assets/DSC09729_fast_deconv.jpg" width="120" />](2026-12-07/assets/DSC09729_fast_deconv.jpg) | `62.895s` (`1.04 s/MP`)<br>[<img src="2026-12-07/assets/DSC09729_nafnet_deblur.jpg" width="120" />](2026-12-07/assets/DSC09729_nafnet_deblur.jpg) | `49.806s` (`0.83 s/MP`)<br>[<img src="2026-12-07/assets/DSC09729_nafnet_reds.jpg" width="120" />](2026-12-07/assets/DSC09729_nafnet_reds.jpg) | `213.361s` (`3.54 s/MP`)<br>[<img src="2026-12-07/assets/DSC09729_restormer_defocus.jpg" width="120" />](2026-12-07/assets/DSC09729_restormer_defocus.jpg) | `216.425s` (`3.59 s/MP`)<br>[<img src="2026-12-07/assets/DSC09729_restormer_motion.jpg" width="120" />](2026-12-07/assets/DSC09729_restormer_motion.jpg) |

## 4. Full-Resolution Strength Benchmarks (`50%` – `1000%`)

### 4.1 Denoise Strength Sweep — `resources/denoise-test/DSC00773.ARW` (`9504x6336`, `60.22 MP`, ISO 1600, `base_grad=0.01480`)

| Model | `50%` | `100%` | `250%` | `500%` | `1000%` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Built-in IVME** | `38.310s` (`0.64 s/MP`)<br>`grad=0.01281`<br>[<img src="2026-12-07/assets/DSC00773_ivme_s50.jpg" width="120" />](2026-12-07/assets/DSC00773_ivme_s50.jpg) | `37.834s` (`0.63 s/MP`)<br>`grad=0.01112`<br>[<img src="2026-12-07/assets/DSC00773_ivme_s100.jpg" width="120" />](2026-12-07/assets/DSC00773_ivme_s100.jpg) | `38.151s` (`0.63 s/MP`)<br>`grad=0.00493`<br>[<img src="2026-12-07/assets/DSC00773_ivme_s250.jpg" width="120" />](2026-12-07/assets/DSC00773_ivme_s250.jpg) | `38.313s` (`0.64 s/MP`)<br>`grad=0.00640`<br>[<img src="2026-12-07/assets/DSC00773_ivme_s500.jpg" width="120" />](2026-12-07/assets/DSC00773_ivme_s500.jpg) | `38.758s` (`0.64 s/MP`)<br>`grad=0.00664`<br>[<img src="2026-12-07/assets/DSC00773_ivme_s1000.jpg" width="120" />](2026-12-07/assets/DSC00773_ivme_s1000.jpg) |
| **NAFNet SIDD** | `52.276s` (`0.87 s/MP`)<br>`grad=0.00772`<br>[<img src="2026-12-07/assets/DSC00773_nafnet_sidd_s50.jpg" width="120" />](2026-12-07/assets/DSC00773_nafnet_sidd_s50.jpg) | `50.658s` (`0.84 s/MP`)<br>`grad=0.00132`<br>[<img src="2026-12-07/assets/DSC00773_nafnet_sidd_s100.jpg" width="120" />](2026-12-07/assets/DSC00773_nafnet_sidd_s100.jpg) | `50.847s` (`0.84 s/MP`)<br>`grad=0.00132`<br>[<img src="2026-12-07/assets/DSC00773_nafnet_sidd_s250.jpg" width="120" />](2026-12-07/assets/DSC00773_nafnet_sidd_s250.jpg) | `51.012s` (`0.85 s/MP`)<br>`grad=0.00132`<br>[<img src="2026-12-07/assets/DSC00773_nafnet_sidd_s500.jpg" width="120" />](2026-12-07/assets/DSC00773_nafnet_sidd_s500.jpg) | `51.357s` (`0.85 s/MP`)<br>`grad=0.00132`<br>[<img src="2026-12-07/assets/DSC00773_nafnet_sidd_s1000.jpg" width="120" />](2026-12-07/assets/DSC00773_nafnet_sidd_s1000.jpg) |
| **SCUNet PSNR** | `60.176s` (`1.00 s/MP`)<br>`grad=0.00761`<br>[<img src="2026-12-07/assets/DSC00773_scunet_psnr_s50.jpg" width="120" />](2026-12-07/assets/DSC00773_scunet_psnr_s50.jpg) | `59.133s` (`0.98 s/MP`)<br>`grad=0.00114`<br>[<img src="2026-12-07/assets/DSC00773_scunet_psnr_s100.jpg" width="120" />](2026-12-07/assets/DSC00773_scunet_psnr_s100.jpg) | `59.384s` (`0.99 s/MP`)<br>`grad=0.00114`<br>[<img src="2026-12-07/assets/DSC00773_scunet_psnr_s250.jpg" width="120" />](2026-12-07/assets/DSC00773_scunet_psnr_s250.jpg) | `59.534s` (`0.99 s/MP`)<br>`grad=0.00114`<br>[<img src="2026-12-07/assets/DSC00773_scunet_psnr_s500.jpg" width="120" />](2026-12-07/assets/DSC00773_scunet_psnr_s500.jpg) | `59.578s` (`0.99 s/MP`)<br>`grad=0.00114`<br>[<img src="2026-12-07/assets/DSC00773_scunet_psnr_s1000.jpg" width="120" />](2026-12-07/assets/DSC00773_scunet_psnr_s1000.jpg) |
| **SCUNet GAN** | `60.726s` (`1.01 s/MP`)<br>`grad=0.00766`<br>[<img src="2026-12-07/assets/DSC00773_scunet_gan_s50.jpg" width="120" />](2026-12-07/assets/DSC00773_scunet_gan_s50.jpg) | `59.491s` (`0.99 s/MP`)<br>`grad=0.00124`<br>[<img src="2026-12-07/assets/DSC00773_scunet_gan_s100.jpg" width="120" />](2026-12-07/assets/DSC00773_scunet_gan_s100.jpg) | `59.939s` (`1.00 s/MP`)<br>`grad=0.00124`<br>[<img src="2026-12-07/assets/DSC00773_scunet_gan_s250.jpg" width="120" />](2026-12-07/assets/DSC00773_scunet_gan_s250.jpg) | `59.901s` (`0.99 s/MP`)<br>`grad=0.00124`<br>[<img src="2026-12-07/assets/DSC00773_scunet_gan_s500.jpg" width="120" />](2026-12-07/assets/DSC00773_scunet_gan_s500.jpg) | `59.764s` (`0.99 s/MP`)<br>`grad=0.00124`<br>[<img src="2026-12-07/assets/DSC00773_scunet_gan_s1000.jpg" width="120" />](2026-12-07/assets/DSC00773_scunet_gan_s1000.jpg) |

- **Observation**: `NAFNet SIDD`, `SCUNet PSNR`, and `SCUNet GAN` use `max_blend_strength = 1.0`, so `100%`–`1000%` produce identical denoised output (`grad` plateaus at `100%`), whereas `50%` blends 50/50 with the input (`grad ≈ 0.0076–0.0077`). Built-in `IVME` scales its noise sigma estimate with strength up to `2000%` (`blend_strength` capped at `1.5×`).

### 4.2 Sharpen Strength Sweep — `resources/sharpen-test/DSC01686.ARW` (`9504x6336`, `60.22 MP`, ISO 800, `base_grad=0.00906`)

All AI sharpen models are capped at `500%` (`strength = 5.0`).

| Model | `50%` | `100%` | `250%` | `500%` |
| :--- | :--- | :--- | :--- | :--- |
| **Fast Deconvolution** | `4.302s` (`0.07 s/MP`)<br>`grad=0.01011`<br>[<img src="2026-12-07/assets/DSC01686_fast_deconv_s50.jpg" width="120" />](2026-12-07/assets/DSC01686_fast_deconv_s50.jpg) | `4.137s` (`0.07 s/MP`)<br>`grad=0.01132`<br>[<img src="2026-12-07/assets/DSC01686_fast_deconv_s100.jpg" width="120" />](2026-12-07/assets/DSC01686_fast_deconv_s100.jpg) | `4.076s` (`0.07 s/MP`)<br>`grad=0.01544`<br>[<img src="2026-12-07/assets/DSC01686_fast_deconv_s250.jpg" width="120" />](2026-12-07/assets/DSC01686_fast_deconv_s250.jpg) | `4.041s` (`0.07 s/MP`)<br>`grad=0.02307`<br>[<img src="2026-12-07/assets/DSC01686_fast_deconv_s500.jpg" width="120" />](2026-12-07/assets/DSC01686_fast_deconv_s500.jpg) |
| **NAFNet Deblur** | `64.157s` (`1.07 s/MP`)<br>`grad=0.01011`<br>[<img src="2026-12-07/assets/DSC01686_nafnet_deblur_s50.jpg" width="120" />](2026-12-07/assets/DSC01686_nafnet_deblur_s50.jpg) | `60.294s` (`1.00 s/MP`)<br>`grad=0.01132`<br>[<img src="2026-12-07/assets/DSC01686_nafnet_deblur_s100.jpg" width="120" />](2026-12-07/assets/DSC01686_nafnet_deblur_s100.jpg) | `55.640s` (`0.92 s/MP`)<br>`grad=0.01282`<br>[<img src="2026-12-07/assets/DSC01686_nafnet_deblur_s250.jpg" width="120" />](2026-12-07/assets/DSC01686_nafnet_deblur_s250.jpg) | `56.191s` (`0.93 s/MP`)<br>`grad=0.03030`<br>[<img src="2026-12-07/assets/DSC01686_nafnet_deblur_s500.jpg" width="120" />](2026-12-07/assets/DSC01686_nafnet_deblur_s500.jpg) |
| **NAFNet REDS** | `49.949s` (`0.83 s/MP`)<br>`grad=0.01011`<br>[<img src="2026-12-07/assets/DSC01686_nafnet_reds_s50.jpg" width="120" />](2026-12-07/assets/DSC01686_nafnet_reds_s50.jpg) | `47.584s` (`0.79 s/MP`)<br>`grad=0.01132`<br>[<img src="2026-12-07/assets/DSC01686_nafnet_reds_s100.jpg" width="120" />](2026-12-07/assets/DSC01686_nafnet_reds_s100.jpg) | `42.858s` (`0.71 s/MP`)<br>`grad=0.01299`<br>[<img src="2026-12-07/assets/DSC01686_nafnet_reds_s250.jpg" width="120" />](2026-12-07/assets/DSC01686_nafnet_reds_s250.jpg) | `43.031s` (`0.71 s/MP`)<br>`grad=0.03042`<br>[<img src="2026-12-07/assets/DSC01686_nafnet_reds_s500.jpg" width="120" />](2026-12-07/assets/DSC01686_nafnet_reds_s500.jpg) |
| **Restormer Defocus** | `216.265s` (`3.59 s/MP`)<br>`grad=0.01011`<br>[<img src="2026-12-07/assets/DSC01686_restormer_defocus_s50.jpg" width="120" />](2026-12-07/assets/DSC01686_restormer_defocus_s50.jpg) | `210.515s` (`3.50 s/MP`)<br>`grad=0.01132`<br>[<img src="2026-12-07/assets/DSC01686_restormer_defocus_s100.jpg" width="120" />](2026-12-07/assets/DSC01686_restormer_defocus_s100.jpg) | `206.462s` (`3.43 s/MP`)<br>`grad=0.01174`<br>[<img src="2026-12-07/assets/DSC01686_restormer_defocus_s250.jpg" width="120" />](2026-12-07/assets/DSC01686_restormer_defocus_s250.jpg) | `207.143s` (`3.44 s/MP`)<br>`grad=0.02074`<br>[<img src="2026-12-07/assets/DSC01686_restormer_defocus_s500.jpg" width="120" />](2026-12-07/assets/DSC01686_restormer_defocus_s500.jpg) |
| **Restormer Motion** | `218.385s` (`3.63 s/MP`)<br>`grad=0.01011`<br>[<img src="2026-12-07/assets/DSC01686_restormer_motion_s50.jpg" width="120" />](2026-12-07/assets/DSC01686_restormer_motion_s50.jpg) | `211.535s` (`3.51 s/MP`)<br>`grad=0.01132`<br>[<img src="2026-12-07/assets/DSC01686_restormer_motion_s100.jpg" width="120" />](2026-12-07/assets/DSC01686_restormer_motion_s100.jpg) | `212.443s` (`3.53 s/MP`)<br>`grad=0.01544`<br>[<img src="2026-12-07/assets/DSC01686_restormer_motion_s250.jpg" width="120" />](2026-12-07/assets/DSC01686_restormer_motion_s250.jpg) | `206.116s` (`3.42 s/MP`)<br>`grad=0.01332`<br>[<img src="2026-12-07/assets/DSC01686_restormer_motion_s500.jpg" width="120" />](2026-12-07/assets/DSC01686_restormer_motion_s500.jpg) |

- **Observation**: At `50%` and `100%` on `DSC01686.ARW`, all four neural sharpen models triggered the post-inference `mean_luma_gradient` fallback to `Fast Deconvolution` (`grad=0.01011` at `50%`, `grad=0.01132` at `100%`), whereas at `250%`–`500%` the neural outputs exceeded the gradient threshold directly (`NAFNet Deblur` `0.03030` and `NAFNet REDS` `0.03042` at `500%`).

## 5. Strength Sweet Spots & Auto Mode Calibration

Based on the full-resolution RAW benchmarks above:

- **Low-noise / Base ISO (`effective_iso <= 400`, low MAD)**: `SCUNet PSNR` @ **`25–40%`** removes subtle shadow luminance noise without altering organic texture.
- **Moderate ISO (`400 < effective_iso <= 2500`, e.g. `DSC00773` ISO 1600, `DSC03475` ISO 2000)**: `SCUNet GAN` @ **`50–75%`** balances clean backgrounds with natural micro-grain so feathers/foliage avoid looking plastic.
- **High-ISO / Low-light (`effective_iso > 2500`, e.g. `DSC09426` ISO 16000, `DSC03465` ISO 64000)**: `SCUNet GAN` @ **`75–95%`** runs at ~`1.0 s/MP` on DirectML GPU and retains sharper subject detail than `NAFNet SIDD` (`0.00125` vs `0.00113` gradient on `DSC09426`).
- **Sharpening Tiers**:
  - Mild/crisp optical detail: `Fast Deconvolution` @ **`45–85%`** (`0.06–0.09 s/MP`).
  - Soft edges (`0.06 <= edge_sharpness < 0.12`): `NAFNet Deblur` @ **`55–100%`** (~`1.04 s/MP`, 3.4× faster than `Restormer Defocus`).
  - Heavy defocus (`edge_sharpness < 0.06`): `Restormer Defocus` @ **`55–110%`**.
  - Moderate vs. severe motion blur: `NAFNet REDS` (`0.82 s/MP`) for `1.65 <= aniso < 2.2`, `Restormer Motion` (`3.6–6.3 s/MP`) for severe directional shake (`aniso >= 2.2` or high shutter×focal risk).

## 6. Running Tests & Benchmarks

- Standard checks (Clippy + workspace unit & integration tests):
  ```bat
  run-all-tests.bat
  ```
- Synthetic CPU vs. DirectML GPU benchmark (`perf_models`):
  ```bat
  run-all-tests.bat --perf
  ```
- Real-RAW GPU benchmark + sample output regeneration (run sequentially to avoid GPU contention):
  ```bat
  cargo test --release -p rawsuite-develop-app bench_real_raw_denoise_and_sharpen_samples -- --ignored --nocapture
  cargo test --release -p rawsuite-develop-app bench_real_raw_denoise_strength_sweep -- --ignored --nocapture
  cargo test --release -p rawsuite-develop-app bench_real_raw_sharpen_strength_sweep -- --ignored --nocapture
  ```
