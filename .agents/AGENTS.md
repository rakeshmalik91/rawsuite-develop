# AGENTS.md — RawSuite: Develop

## Build & Verification Policy

Always run workspace tests, target checks, and a release build **before**:
- Every commit
- Completing any large change or feature
- Completing any set of bugfixes

```powershell
cargo test --workspace
cargo check --workspace --all-targets
cargo build --release --workspace
```

Do not commit or consider a code change complete if any test, check, or release build fails.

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
| `swin2sr-lightweight-x2.onnx` | AI Upscale 2x (Swin2SR) | Apache-2.0 | `MODEL-LICENSE-APACHE-2.0.txt`, `SWIN2SR-NOTICE.txt` |
| `depth-anything-v2-small.onnx` | AI Depth-Aware Lens Blur (Depth Anything V2 Small, FP16) | Apache-2.0 | `MODEL-LICENSE-APACHE-2.0.txt`, `DEPTH-ANYTHING-V2-NOTICE.txt` |
| `depth-anything-v2-base.onnx` | AI Depth-Aware Lens Blur (Depth Anything V2 Base, FP16) | CC-BY-NC-4.0 | `DEPTH-ANYTHING-V2-BASE-LICENSE.txt`, `DEPTH-ANYTHING-V2-BASE-NOTICE.txt` |
| `da3_base.onnx`, `da3_base.onnx.data` | AI Depth-Aware Lens Blur (Depth Anything V3 Base) | Apache-2.0 | `MODEL-LICENSE-APACHE-2.0.txt`, `DEPTH-ANYTHING-V3-BASE-NOTICE.txt` |
| `depth-pro-q4f16.onnx` | AI Depth-Aware Lens Blur (Apple Depth Pro, Q4F16) | Apple AMLR | `DEPTH-PRO-LICENSE.txt`, `DEPTH-PRO-NOTICE.txt` |
| `onnxruntime.dll`, `onnxruntime_providers_shared.dll` | ONNX Runtime (CPU + DirectML) | MIT | `ONNXRUNTIME-LICENSE.txt`, `ONNXRUNTIME-THIRD-PARTY-NOTICES.txt` |

## UI & Icon Policy

Always use bundled **SVG icons** (`resources/icons/*.svg`, registered in `rawsuite-develop-app/src/app/icons.rs`) for UI icons and buttons — **never** use emoji, Unicode symbols, ASCII art, or ad-hoc painted glyphs when an SVG icon should be used.

## Testing & Benchmarks

- Run `.\run-all-tests.bat` for Clippy (`-D warnings`) and all unit/integration tests, or `.\run-all-tests.bat --perf` to include synthetic CPU vs. DirectML GPU model benchmarks (`perf_models`).
- Run `#[ignore]` real-RAW GPU benchmarks (`real_raw_benchmarks` in `rawsuite-develop-app/src/app/ai_worker.rs`) **sequentially** (never in parallel) to avoid DirectML GPU contention, and document results in [docs/benchmarks/2026-12-13-ai-models-benchmark.md](docs/benchmarks/2026-12-13-ai-models-benchmark.md). Sample JPEGs go in `docs/benchmarks/<YYYY-MM-DD>/assets/` (tracked in Git LFS).
- When replacing images or assets in Git LFS, run `git lfs prune` to clean superseded local LFS objects and avoid retaining dead LFS history.

## Periodic Chores (Lint, Code Review & Test Hardening)

Run these checks regularly before releases or after multi-feature batches:

1. **Workspace Lint & Formatting Check**:
   ```powershell
   cargo clippy --workspace --all-targets -- -D warnings
   cargo fmt --check
   ```
2. **Full Workspace Test & Release Build**:
   ```powershell
   .\run-all-tests.bat
   cargo build --release --workspace
   ```
3. **Code Review & Test Hardening**:
   - Audit recent changes for edge cases (TDR-safe tile bounds, GPU/CPU parity, mask conflict guards, zero-sized viewports, and AI strength bounds).
   - Ensure pure geometry, color-math, and auto-mode helpers have deterministic unit tests.
   - Verify `README.md`, `docs/`, and `AGENTS.md` stay aligned with the codebase.
