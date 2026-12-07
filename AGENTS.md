# AGENTS.md — RawSuite: Develop

## Bundled AI Models & License Compliance

All bundled AI models live under `rawsuite-develop-app/resources/ai/` and are tracked by Git LFS (`*.onnx` in `.gitattributes`).

**Mandatory rule for adding or updating any AI model:**
1. Verify the model file is tracked by Git LFS (`git lfs ls-files`).
2. Pin its exact SHA-256 checksum in `rawsuite-develop-ai` and verify it before loading.
3. **Attach the upstream license and/or notice file** in `rawsuite-develop-app/resources/ai/` alongside the `.onnx` asset, and update the inventory table below.

### Bundled Model Inventory & Licenses

| Model File | Purpose | License | License / Notice File |
|---|---|---|---|
| `ivme-denoise-v1.onnx` | AI Denoise (Built-in IVME, CPU / DirectML) | Apache-2.0 | `MODEL-LICENSE-APACHE-2.0.txt`, `MODEL-NOTICE.txt` |
| `scunet-gan.onnx` | AI Denoise (Auto moderate/high ISO) | Apache-2.0 / MIT | `MODEL-LICENSE-APACHE-2.0.txt`, `SCUNET-NOTICE.txt` |
| `scunet-psnr.onnx` | AI Denoise (Auto low/base ISO) | Apache-2.0 / MIT | `MODEL-LICENSE-APACHE-2.0.txt`, `SCUNET-NOTICE.txt` |
| `nafnet-sidd-width64.onnx` | AI Denoise (SIDD) | MIT (BasicSR Apache-2.0) | `NAFNET-DEBLUR-LICENSE.txt`, `NAFNET-REDS-SIDD-NOTICE.txt` |
| `deblurring-nafnet-2025may.onnx` | AI Sharpen (GoPro) | MIT (BasicSR Apache-2.0) | `NAFNET-DEBLUR-LICENSE.txt` |
| `nafnet-reds-width64.onnx` | AI Sharpen (REDS) | MIT (BasicSR Apache-2.0) | `NAFNET-DEBLUR-LICENSE.txt`, `NAFNET-REDS-SIDD-NOTICE.txt` |
| `restormer-defocus.onnx` | AI Sharpen (Defocus) | MIT | `RESTORMER-LICENSE.txt` |
| `restormer-motion.onnx` | AI Sharpen (Motion) | MIT | `RESTORMER-LICENSE.txt` |
| `mobile-sam-encoder.onnx`, `mobile-sam-decoder.onnx` | AI Select Masking | Apache-2.0 | `MOBILE-SAM-LICENSE.txt` |
| `upernet-ade20k-swin-small.onnx` | Semantic Masking (Sky/Subject/Bg) | MIT | `UPERNET-ADE20K-LICENSE.txt`, `UPERNET-ADE20K-NOTICE.txt` |
| `onnxruntime.dll`, `onnxruntime_providers_shared.dll` | ONNX Runtime (CPU + DirectML) | MIT | `ONNXRUNTIME-LICENSE.txt`, `ONNXRUNTIME-THIRD-PARTY-NOTICES.txt` |

## Testing & Benchmarks

- Run `.\run-all-tests.bat` for Clippy (`-D warnings`) and all unit/integration tests, or `.\run-all-tests.bat --perf` to include synthetic CPU vs. DirectML GPU model benchmarks (`perf_models`).
- Run `#[ignore]` real-RAW GPU benchmarks (`real_raw_benchmarks` in `rawsuite-develop-app/src/app/ai_worker.rs`) **sequentially** (never in parallel) to avoid DirectML GPU contention, and document results in [docs/ai-models-guide.md](docs/ai-models-guide.md).
