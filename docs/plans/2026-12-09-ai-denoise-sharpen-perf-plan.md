# AI Denoise & Sharpen Performance Plan (GPU & CPU)

**Date:** 2026-12-09  
**Target Crates:** `rawsuite-develop-ai`, `rawsuite-develop-app`, `rawsuite-develop-cli`  
**Goal:** Reduce 61 MP full-resolution AI Denoise / AI Sharpen runtime from ~60–120s (single-threaded CPU tiled inference) to **< 6s on GPU** (RTX 3080 / DirectML / TensorRT) and **< 25s on CPU**, while keeping viewport preview responsive (< 250ms).

---

## 1. Current Bottleneck Audit (`rawsuite-develop-ai` & `ai_worker.rs`)

1. **CPU-Only ONNX Runtime (`ort`):**
   - `rawsuite-develop-app/resources/ai/` bundles a CPU-only `onnxruntime.dll`.
   - `ivme-denoise-v1.onnx` (SCUNet) and the AI Sharpen model run ~96 overlapping `896×896` tiles sequentially (`batch_size = 1`) on CPU.
   - `docs/plans/2026-12-06-scunet-directml-gpu-plan.md` outlines DirectML support, which is not yet wired into `rawsuite-develop-ai/src/lib.rs` and `sharpen.rs`.
2. **Sequential Tile Execution (`[1, 3, 896, 896]`):**
   - While tile packing and final Hann-window blending use `rayon`, the actual `session.run()` loop is single-threaded with `batch_size = 1`.
   - On GPU, 96 separate `batch=1` launches incur heavy PCIe transfer and kernel launch overhead while leaving SMs underutilized.
   - On multi-core CPUs, a single ORT session with intra-op threads suffers from NUMA/cache contention on Swin Transformer window-shift ops compared to parallel tile sessions or optimal thread pinning.
3. **Full-Image Processing When Masked:**
   - When a user applies a local brush, MobileSAM, or ADE20K mask to AI Denoise or AI Sharpen, the pipeline still runs inference across the entire 61 MP frame before blending with the mask, rather than skipping tiles where `max(mask_coverage) == 0`.
4. **Serial Denoise -> Sharpen Execution:**
   - When both AI Denoise and AI Sharpen are active on export, each runs its own full-frame tile pass, `SigmaGrid` / transfer-function conversion, and buffer allocation independently.
5. **Unbounded Thread Contention Between Rayon & ORT:**
   - ONNX Runtime's default `intra_op_num_threads` spawns threads equal to logical cores, competing directly with `rayon`'s global thread pool during CPU inference.

---

## 2. Phase 1 — GPU Acceleration (DirectML + CUDA/TensorRT)

### 2.1 Execution Provider Hierarchy (`rawsuite-develop-ai`)
Update session builder in `rawsuite-develop-ai/src/lib.rs` and `rawsuite-develop-ai/src/sharpen.rs` to probe hardware execution providers in priority order with graceful fallback to CPU:

1. **TensorRT Execution Provider** (Optional/NVIDIA high-speed path when `onnxruntime_providers_tensorrt.dll` is present):
   - Enable `trt_fp16_enable = true` and `trt_engine_cache_enable = true` (cached in `%LOCALAPPDATA%\RawSuite\trt_cache` keyed by model SHA-256).
   - Fixed `896×896` tile geometry avoids dynamic-shape recompilation overhead.
2. **CUDA Execution Provider** (NVIDIA GPUs when `onnxruntime_providers_cuda.dll` is present):
   - Use `arena_extend_strategy = kSameAsRequested` and `cudnn_conv_algo_search = EXHAUSTIVE` (cached across tiles).
3. **DirectML Execution Provider** (Default Windows x64 GPU path — works across NVIDIA, AMD, and Intel without massive CUDA redistributables, aligning with `2026-12-06-scunet-directml-gpu-plan.md`):
   - **Important DirectML constraint:** Disable ORT memory pattern optimization (`with_memory_pattern(false)`) and force sequential execution (`with_parallel_execution(false)`) on DirectML sessions to prevent command-list races and VRAM spikes.
4. **CPU Execution Provider** (Guaranteed fallback).

### 2.2 Runtime Packaging & Settings (`DevelopParams` / `UiState`)
- Ship `onnxruntime-directml` Windows x64 binaries in `rawsuite-develop-app/resources/ai/`.
- Add an **AI Compute Device** selector in Preferences (`Auto (GPU)`, `DirectML`, `CUDA/TensorRT`, `CPU`) persisted in `UiState` (not `DevelopParams`, so sidecars remain hardware-agnostic).
- Log active EP and warm-up latency in `rawsuite-develop-ai` diagnostics and expose in Inspector tooltip.

---

## 3. Phase 2 — Intra-Image Parallelism & Tile Batching

### 3.1 Batched Tile Inference (`[B, C, 896, 896]`)
- Inspect input tensor shapes of `ivme-denoise-v1.onnx` and the sharpen ONNX model:
  - If batch dimension `N` is dynamic (`-1`), group tiles into mini-batches (`B = 4` for 8–16 GB VRAM, `B = 2` for 4–6 GB VRAM).
  - Pad the final partial batch or run a remainder `B = 1` pass (note: for TensorRT, keep fixed `B = 4` and pad dummy tiles in the last batch so only one `.engine` file is ever compiled).
- **Pre-allocate reusable tile buffers:** Allocate a single `[B, 3, 896, 896]` `image` tensor and `[B, 1, 896, 896]` `sigma_map` tensor once per export/preview job instead of allocating per tile.

### 3.2 Masked-Tile Culling (Huge Real-World Speedup)
- Before dispatching tiles in `lib.rs` (Denoise) and `sharpen.rs` (Sharpen):
  - If a mask is bound (`mask_id.is_some()`), check the downsampled mask coverage over each tile's `[y..y+896, x..x+896]` bounding box.
  - **Skip inference completely** for any tile where `max(coverage) == 0.0`, copying the original linear-RGB pixels directly into the accumulation buffer.
  - On subject-masked edits (e.g., portrait denoise or subject sharpen), this eliminates **60–85% of tile forward passes** on both CPU and GPU.

### 3.3 Dynamic Tile Sizing for High-VRAM GPUs (Optional Model Graph Update)
- When running on GPUs with `>= 12 GB` VRAM (e.g., RTX 3080 16 GB) and if model spatial dims are dynamic (or via a `1536×1536` export variant):
  - Increase tile size from `896` to `1536` and reduce overlap from `96` to `48`.
  - Reduces 61 MP tile count from **96 tiles -> 28 tiles** and cuts redundant overlap pixel compute by ~18%.

---

## 4. Phase 3 — CPU Inference Optimization

For systems without a discrete GPU or when `CPU` mode is selected:

### 4.1 Eliminate Rayon vs. ORT Thread Thrashing
- Currently, Rayon and ORT both default to `num_cpus::get()` threads.
- **Fix:**
  - Configure ORT `intra_op_num_threads = physical_cores` (not logical hyperthreads—Swin Transformer matrix multiplies regress on hyperthreads due to L2 cache thrashing) and `inter_op_num_threads = 1`.
  - Ensure `rayon` preprocessing/postprocessing completes before ORT `session.run()` begins (strict phase separation rather than nested parallelism).

### 4.2 Multi-Session Data-Parallel CPU Execution (High-Core CPUs)
- For CPUs with `>= 12` physical cores, running **2 ORT sessions in parallel** via Rayon, each pinned to `physical_cores / 2` intra-op threads (`batch_size = 1`), scales ~1.4x–1.7x better than a single 16-thread ORT session on SCUNet's small Swin attention windows.
- Benchmark `1 session × N threads` vs `2 sessions × (N/2) threads` inside `rawsuite-develop-ai/tests/perf_models.rs`.

### 4.3 INT8 / FP16 Weight Compression & Graph Optimization
- Enable `GraphOptimizationLevel::Level3` and save the pre-optimized `.ort` / `.onnx` graph at build time (or first run) so model load doesn't pay graph-fusion latency.
- Evaluate **QDQ INT8 quantization** (with calibration on 50 diverse RAW crops) for CPU-only execution:
  - Target: `< 0.15 dB` PSNR delta vs FP32, **2.0x–2.5x CPU speedup** via AVX-512 VNNI / AVX2 INT8 kernels.
  - Gate behind quality release benchmarks before enabling by default.

---

## 5. Phase 4 — Pipeline & Memory Optimizations (`ai_worker.rs` & `export_ops.rs`)

### 5.1 Fused Denoise + Sharpen Pass
- When both AI Denoise (`strength > 0`) and AI Sharpen (`strength > 0`) are enabled during full-resolution export (`export_ops.rs`):
  - Keep the image in normalized sRGB space between Denoise and Sharpen instead of converting `sRGB -> scene-linear -> sRGB` twice.
  - Reuse the single `SigmaGrid` noise estimation across both models.

### 5.2 Fast Interactive Preview (`ai_worker.rs`)
- **Viewport-first tile priority:** Sort tile coordinates by Euclidean distance from the viewport center so visible pixels update first if progressive preview is enabled.
- **Half-res proxy mode during drag/slider scrub:** While the user is actively dragging the Denoise/Sharpen strength slider, skip re-running inference (since strength is a post-inference linear blend `lerp(orig, denoised, strength)`!). Only re-run inference when the mask or crop changes.
- Verify `ai_worker.rs` already short-circuits strength-only slider changes via the 6-entry LRU cache (`rawsuite-develop-ai` output cached pre-strength-blend rather than post-strength-blend).

### 5.3 GPU-Side Hann Blending (`rawsuite-develop-gpu`)
- Currently, full-resolution export allocates full-frame `f32` accumulation and weight buffers on CPU (~1.4 GB on 61 MP) and blends via Rayon.
- Move tile accumulation and Hann window normalization into a lightweight `wgpu` compute shader in `rawsuite-develop-gpu` when GPU inference is active, eliminating CPU-side blend overhead and preparing for zero-copy GPU handoff to the Develop `wgpu` pipeline.

---

## 6. Verification & Benchmark Plan (`rawsuite-develop-ai/tests/perf_models.rs`)

Extend `perf_models.rs` with automated timing & parity assertions across a synthetic `9504 × 6336` (61 MP) test buffer:

| Scenario | Target Time (61 MP) | Parity / Quality Gate |
| :--- | :--- | :--- |
| **GPU (DirectML / CUDA FP16, `B=4`)** | **< 6.0 s** | Max abs diff vs FP32 CPU `< 1.5e-2` in sRGB |
| **GPU (TensorRT FP16, `B=4`)** | **< 3.5 s** | Max abs diff vs FP32 CPU `< 1.5e-2` in sRGB |
| **GPU / CPU with 25% Subject Mask** | **< 2.0 s (GPU) / < 8.0 s (CPU)** | Bit-exact `0.0` diff outside mask bbox |
| **CPU (Physical-core tuned FP32)** | **< 35.0 s** | Bit-exact match with baseline |
| **CPU (INT8 quantized, optional)** | **< 18.0 s** | PSNR `>= 42 dB` vs FP32 on held-out RAW set |
| **Strength Slider Scrub (Preview)** | **< 15 ms** | Zero ONNX `session.run()` invocations |

---

## 7. Recommended Execution Order

