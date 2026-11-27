# AI-Based Denoise Plan — RawSuite: Develop

**Date:** 2026-11-27  
**Status:** Planned  
**Target Crates:** `RawSuite: Develop-core`, `RawSuite: Develop-io`, `RawSuite: Develop-gpu`, `RawSuite: Develop-app`, `RawSuite: Develop-cli`

---

## 1. Goals & Scope

Add a local, non-destructive, scene-referred AI denoising stage to RawSuite: Develop that:
- Operates cleanly on high-bit-depth RAW/linear data (either pre-demosaic Bayer/X-Trans or post-demosaic linear working space) without clipping highlights or destroying fine feather/fur/foliage detail.
- Integrates into RawSuite: Develop's tiled GPU/CPU architecture (`TileLayout` + `compute_apron_px`) so 50–100 MP images denoise within bounded VRAM/RAM.
- Preserves the existing fast WGSL bilateral `denoise` slider as a zero-download fallback and real-time proxy preview.

---

## 2. Architecture & Pipeline Placement

```
RawlerDecoder (linear f32 RGB / Bayer)
   │
   ├─► [Optional Stage 2b: AI Denoise (Tiled ONNX / wgpu)]
   │      ├── Proxy pass (on-demand or cached in ProxyCache)
   │      └── Full-res tiled pass with overlap apron (export & 1:1 preview)
   │
   ▼
develop.wgsl (WB → Exposure → Clarity/Dehaze → Tone Shaping → AgX/Sigmoid → Tone Curve)
```

### Why Linear Scene-Referred Input?
- Noise in camera sensors is signal-dependent (Poisson shot noise + Gaussian read noise) in linear space, before non-linear tone mapping (`AgX` / `Sigmoid`) and `sRGB OETF`.
- Running AI denoise in linear space (or log-linear variance-stabilized space, e.g. Anscombe / log1p) prevents shadow color casts and highlight compression artifacts.

---

## 3. Model & Inference Runtime Strategy

1. **Runtime:** `ort` (ONNX Runtime) with hardware execution providers:
   - Windows: **DirectML** (default GPU) → CPU (AVX2/AVX-512) fallback
   - macOS: **CoreML** → CPU fallback
   - Linux: **CUDA / TensorRT / OpenVINO** (optional) → CPU fallback
2. **Model Candidates:**
   - Compact U-Net / NAFNet / Restormer-tiny trained on linear RAW/sRGB pairs with noise-level conditioning (`sigma` / ISO / `ai_denoise_strength` map).
   - Quantized FP16 ONNX weights (~15–40 MB) stored in `~/.rawsuite-develop/models/` (downloaded on demand with SHA-256 verification, never bundled in the core binary).
3. **Tiled Inference with Overlap Aprons:**
   - Reuse `RawSuite: Develop-core::tile::TileLayout` with a 32–64 px apron (`compute_apron_px`) so tile boundaries are seam-free.
   - Feather/blend overlapping borders or crop exact interior tiles.
   - Cancel stale background jobs via `AtomicBool` + generation counter when the user switches images or cancels.

---

## 4. Data Model & UI Changes

### `RawSuite: Develop-core/src/params.rs`
- Extend `DevelopParams` (with `#[serde(default)]` for backward compatibility):
  - `pub ai_denoise_enabled: bool`
  - `pub ai_denoise_strength: f32` (`0.0..=100.0`, default `50.0`)
  - `pub ai_denoise_detail_preserve: f32` (`0.0..=100.0`, default `50.0`)
- Include `ai_denoise_*` fields in `EditDocument` `.RawSuite: Develop.json` sidecar serialization.

### `RawSuite: Develop-app` UI
- In **Presence & Detail** inspector section:
  - Toggle: `✨ AI Denoise` (with model status indicator / one-click model download if missing).
  - Sliders: `AI Strength` (`0..100`) and `Detail Preservation` (`0..100`).
  - Background job progress indicator in status bar; result cached per `(SourceId, ai_denoise_strength, ai_denoise_detail_preserve)` in memory/disk proxy cache so switching sliders (`Exposure`, `Contrast`, `Tone Curve`) remains instant on GPU.

### `RawSuite: Develop-cli`
- Add `--ai-denoise <0..100>` flag to `RawSuite: Develop render` and `RawSuite: Develop bench` for batch verification.

---

## 5. Phased Implementation Plan

1. **Phase 1 — Model Loader & Cache (`RawSuite: Develop-io`):**
   - Model manifest, download/verify helper in `AppPaths::models_dir()`, and disk/memory cache keyed by `SourceId` + AI denoise params.
2. **Phase 2 — Tiled Inference Engine (`RawSuite: Develop-io` / new `RawSuite: Develop-ai` or feature-gated module):**
   - `ort` session initialization with DirectML/CoreML/CPU fallback.
   - Tiled linear-to-log1p → ONNX → expm1-to-linear pipeline with 48 px overlap aprons.
3. **Phase 3 — App & CLI Integration (`RawSuite: Develop-app`, `RawSuite: Develop-cli`):**
   - Background worker integration, cancellation on image switch, UI controls, and `EditDocument` persistence.
4. **Phase 4 — Verification & Benchmarks:**
   - Unit tests for tile seam consistency, backward-compatible `DevelopParams` deserialization, and CLI benchmark on 24 MP / 61 MP test corpus (`DSC00706.ARW`, `DSC09932-Enhanced-NR.dng`).
