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

## 3. Sample Reference Corpus

- **Denoise Corpus**: `resources/denoise-test/` (`DSC03465.ARW`, `DSC00773.ARW`, `DSC09426.ARW`, plus Lightroom/Topaz/RawSuite reference exports such as `DSC03465_RSD_SCUNetGAN_100.jpg`).
- **Sharpen Corpus**: `resources/sharpen-test/` (`DSC09729.ARW`, `DSC01686.ARW`, `DSC06495.ARW`).

## 4. Running Tests & Benchmarks

- Standard checks (Clippy + workspace unit & integration tests):
  ```bat
  run-all-tests.bat
  ```
- Full CPU vs. DirectML GPU performance & quality benchmark:
  ```bat
  run-all-tests.bat --perf
  ```
