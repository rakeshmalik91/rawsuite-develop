# SCUNet-GAN / SCUNet-PSNR DirectML GPU Acceleration Plan

**Date:** 2026-12-06
**Target:** `docs/TODO.md`

## Problem
- `scunet-gan.onnx` (and `scunet-psnr.onnx`) runs at ~20 s/MP on CPU (`i7-11800H`), taking >10 minutes for a 24 MP (`6000x4000`) export (`54` tiles at `768x768`).
- Enabling DirectML (`allow_directml = true`) crashes inside `onnxruntime.dll` (`1.24.2`) with `0xc0000005` (`STATUS_ACCESS_VIOLATION`) during `session.run`, even with `with_memory_pattern(false)`, `with_parallel_execution(false)`, and `GraphOptimizationLevel::Disable`.
- Graph inspection shows `scunet-gan.onnx` (opset 14, dynamic inputs `['unk__0', 'unk__1', 'unk__2', 'unk__3']`) contains Swin-Transformer `torch.roll` and attention subgraphs using `ScatterND` (`56`), `Einsum` (`56`), `Range` (`280`), `ConstantOfShape` (`70`), `Where` (`70`), and `Equal` (`56`), which trigger the DirectML crash.

## Plan

### 1. DirectML-Safe ONNX Graph Rewrite (`scunet-gan.onnx`, `scunet-psnr.onnx`)
- Inspect the exact `ScatterND` and `Einsum` node patterns in `scunet-gan.onnx`.
- Replace `ScatterND`-based `torch.roll` subgraphs with DirectML-safe `Slice` + `Concat` (or static index `Gather` / `Slice`) and replace `Einsum` nodes with standard `Transpose` + `Reshape` + `MatMul`.
- Specialize/fold dynamic shape chains where needed for fixed tile inference (`[1, 3, H, W]`, e.g. `512x512` or `768x768`) while preserving exact model weights.

### 2. Numerical Equivalence & DirectML Benchmark
- Verify the rewritten `scunet-gan.onnx` and `scunet-psnr.onnx` run cleanly on DirectML (`RTX 3080 Laptop GPU`) without crashing across multiple tiles.
- Compare DirectML output against the original CPU output on `DSC03465.ARW` to confirm numerical equivalence.
- Benchmark `6000x4000` export time.

### 3. Code Integration & Verification
- Update `create_ort_session_with_ep` in `rawsuite-develop-ai/src/lib.rs` to configure `with_memory_pattern(false)` and `with_parallel_execution(false)` for DirectML sessions.
- Update `SCUNET_GAN_MODEL_SHA256`, `SCUNET_PSNR_MODEL_SHA256`, and `SHARPEN_GPU_TILE_SIZE` (if needed) in `rawsuite-develop-ai/src/sharpen.rs`.
- Pass `use_gpu` for `AI_DENOISE_SCUNET_PSNR_MODEL_ID` and `AI_DENOISE_SCUNET_GAN_MODEL_ID` in `rawsuite-develop-app/src/app/ai_worker.rs`.
- Run `cargo clippy --all-targets -- -D warnings` and `cargo test`, check off `TODO.md` line 13, and commit.
