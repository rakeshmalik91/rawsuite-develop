# AI-Based Sharpen Plan — RawSuite: Develop

**Date:** 2026-11-27  
**Status:** Planned  
**Target Crates:** `RawSuite: Develop-core`, `RawSuite: Develop-io`, `RawSuite: Develop-gpu`, `RawSuite: Develop-app`, `RawSuite: Develop-cli`

---

## 1. Goals & Scope

Add a local, non-destructive AI sharpening stage to RawSuite: Develop that:
- Recovers fine micro-detail and corrects mild optical softness or slight motion blur without creating bright/dark halos or amplifying high-ISO sensor noise.
- Supports subject/mask-aware application (e.g., sharpening the bird/portrait subject while leaving out-of-focus bokeh background untouched).
- Preserves the existing real-time WGSL unsharp mask (`sharpen` slider) for instant interactive feedback.

---

## 2. Pipeline Placement & Interaction with AI Denoise

```
Linear Working Space (or Post-AI-Denoise Linear RGB)
   │
   ├─► [Optional Stage 2b: AI Denoise] ──► [Optional Stage 2c: AI Sharpen]
   │                                           ├── Mild Deconvolution / Super-Detail ONNX
   │                                           ├── Noise-floor / Edge-mask gating
   │                                           └── Optional Subject Mask weighting
   ▼
develop.wgsl (Tone Shaping → AgX/Sigmoid → Tone Curve → sRGB)
```

- **Order matters:** AI Sharpen MUST run *after* AI Denoise (if both are enabled) so noise is suppressed before detail restoration.
- **Halo & Noise Guard:** Combine AI sharpening output with a local gradient/luminance confidence mask so flat sky/bokeh regions receive zero sharpening.

---

## 3. Model & Inference Strategy

1. **Runtime:** Shared `ort` (ONNX Runtime) session manager with DirectML (Windows) / CoreML (macOS) / CPU fallback.
2. **Model Candidates:**
   - Lightweight blind deconvolution / detail-restoration network (e.g., NAFNet-deblur-lite or SwinIR-lightweight 1x detail enhancer) operating on linear or perceptual-log patches.
   - Separate optional mode or conditioning for:
     - **Standard Optical Softness** (lens diffraction / slight missed focus)
     - **Motion Blur Recovery** (mild shutter shake)
3. **Tiled Execution:**
   - Reuse `TileLayout` with 48 px overlap aprons to avoid edge ringing at tile boundaries.
   - Compute proxy-resolution AI sharpen for viewport preview and full-resolution tiled AI sharpen on 1:1 zoom / export.

---

## 4. Data Model & UI Changes

### `RawSuite: Develop-core/src/params.rs`
- Extend `DevelopParams` (with `#[serde(default)]`):
  - `pub ai_sharpen_enabled: bool`
  - `pub ai_sharpen_mode: AiSharpenMode` (`OpticalSoftness` | `MotionBlur`)
  - `pub ai_sharpen_amount: f32` (`0.0..=100.0`, default `50.0`)
  - `pub ai_sharpen_mask_bokeh: f32` (`0.0..=100.0`, default `60.0` — suppresses sharpening in low-frequency bokeh/sky areas)

### `RawSuite: Develop-app` UI
- In **Presence & Detail** inspector section:
  - Toggle: `✨ AI Sharpen`
  - Mode selector: `Softness` / `Motion Blur`
  - Sliders: `AI Sharpen Amount` and `Background Masking`
  - Split-compare (`\`) and 1:1 zoom inspection so users can verify feather/eye sharpness vs. bokeh cleanliness.

---

## 5. Phased Implementation Plan

1. **Phase 1 — Shared AI Runtime & Model Registry (`RawSuite: Develop-io`):**
   - Share the ONNX Runtime session/model manager with AI Denoise.
2. **Phase 2 — Tiled AI Sharpen + Bokeh Masking:**
   - Implement tiled inference with 48 px overlap aprons and local variance bokeh-protection blending.
3. **Phase 3 — App & CLI Integration:**
   - Add inspector controls, background job cancellation, proxy caching, and `--ai-sharpen` CLI flag.
4. **Phase 4 — Verification:**
   - Test backward-compatible `DevelopParams` serde, tile-seam invariance, and no-halo/no-clipping invariants on the test corpus.
