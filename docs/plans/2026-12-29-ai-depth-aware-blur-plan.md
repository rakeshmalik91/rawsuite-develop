# AI Depth-Aware Blur (Lens Blur) Plan

**Date:** 2026-12-29  
**Status:** Planned  
**Repo:** `rawsuite-develop`

---

## 1. Goal & Scope

Add a non-destructive, **AI depth-aware lens blur** (simulated shallow depth-of-field / bokeh) feature to **RawSuite: Develop** that:

1. Estimates a **dense monocular depth map** from the developed proxy (using a bundled ONNX model run through the existing `onnxruntime` CPU / DirectML session infrastructure).
2. Lets the user pick the **focus plane** (click-to-focus on canvas, **Use Camera AF Focus Point**, or manual **Focal Depth** slider) and **Focal Range / Depth of Field** width.
3. Renders realistic, **edge-aware bokeh blur** in real time on the GPU (`wgpu` WGSL compute) using the depth map's signed Circle of Confusion (CoC), avoiding foreground halo bleeding and preserving subject sharpness.
4. Persists parameters and the cached depth map in sidecars and renders identically during **full-resolution tiled export**.

### Non-Goals (v1)

- True multi-view / stereo depth reconstruction.
- Generative outpainting behind heavily blurred foreground occlusion edges.
- Real-time per-frame depth inference during slider drags (depth is inferred **once** per image and cached).

---

## 2. Candidate ONNX Models, Model Selection & Compliance

All bundled models live under `rawsuite-develop-app/resources/ai/`, are tracked by **Git LFS**, pinned by **SHA-256** in `rawsuite-develop-ai`, and shipped with their upstream license/notice file per `AGENTS.md`.

### Model Selection (Matching AI Denoise & AI Sharpen)

Just like `AiDenoiseParams::model_id` and `AiSharpenParams::model_id`, `AiLensBlurParams::model_id` stores the selected model revision so every layer remembers which depth model produced its edit. Users can choose:
- **In the AI Lens Blur section**: a model selector dropdown (defaulting to **Auto** or the user's preferred default from **Settings → AI Denoise / Sharpen**).
- **Per layer**: each `+ AI Lens Blur` layer can independently pick its depth model and apply to its own 1→n assigned masks.
- **In Settings → AI**: default model selection and execution provider (Auto DirectML GPU / CPU).

| Model | Params / Size (fp16/int8 ONNX) | License | Notes |
| :--- | :--- | :--- | :--- |
| **Depth Anything V2 Small** (`depth-anything-v2-small.onnx`) | ~25 M (~50 MB fp16 / ~25 MB q8) | **Apache-2.0** | **Recommended v1 default.** Best edge sharpness on hair/foliage/feathers, fast on DirectML & CPU, permissive license. |
| Depth Anything V2 Base (`depth-anything-v2-base.onnx`) | ~97 M (~195 MB fp16) | Apache-2.0 | Optional higher-detail model selectable in the dropdown. |
| MiDaS v3.1 DPT-Hybrid / Swin2-Tiny | ~42 M | MIT | Alternative if ONNX opset compatibility issues arise with DAv2. |

**Mandatory asset checklist before bundling:**
1. Confirm `git lfs ls-files` tracks the `.onnx` file.
2. Pin its exact SHA-256 checksum in `rawsuite-develop-ai` and verify before session load.
3. Attach upstream license & notice file under `rawsuite-develop-app/resources/ai/`.
4. Update the bundled model inventory table in `.agents/AGENTS.md` and `docs/model-assets-and-git-lfs.md`.

---

## 3. Architecture & Crate Changes

### 3.1 `rawsuite-develop-core`

Add `AiLensBlurParams` and `EditLayerKind::AiLensBlur(AiLensBlurParams)` matching `AiDenoiseParams` and `AiSharpenParams` (with `#[serde(default)]` for full sidecar backward compatibility):

```rust
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AiLensBlurParams {
    pub enabled: bool,
    /// Blur strength / virtual aperture amount (0.0..=100.0).
    pub amount: f32,
    /// Normalized focus plane depth (0.0 = near, 1.0 = far).
    pub focal_depth: f32,
    /// Half-width of the in-focus band around `focal_depth` (0.0..=0.5).
    pub focal_range: f32,
    /// Specular highlight boost in out-of-focus regions (0.0..=100.0).
    pub bokeh_boost: f32,
    /// Optional click-to-focus normalized image point `[x, y]`.
    pub focus_point: Option<[f32; 2]>,
    /// Selected depth model revision (e.g. `depth-anything-v2-small`, matching AI Denoise/Sharpen).
    pub model_id: String,
    /// Legacy single-mask field (kept for consistency with AI Denoise/Sharpen).
    #[serde(default)]
    pub mask_id: Option<u64>,
    /// Multiple source-aligned masks restricting where AI Lens Blur is applied.
    #[serde(default)]
    pub mask_ids: Vec<u64>,
    /// Per-mask opacity (`0.0..=1.0`, defaults to `1.0` when absent).
    #[serde(default)]
    pub mask_opacities: HashMap<u64, f32>,
}
```

- Wire `EditLayerKind::AiLensBlur(AiLensBlurParams)` into:
  - `EditLayer::mask_ids` / `mask_opacities` synchronization (same pattern as `AiDenoise` and `AiSharpen`).
  - `DevelopClipboard` / Copy & Paste Develop Settings so AI Lens Blur layers copy cleanly.
  - `history.rs` diff labeling (`AI Lens Blur On/Off`, `Amount`, `Focal Depth`, `Focal Range`, `Bokeh Boost`, `Model`, `Mask`).
  - `filter_compare_left_layers` so the **Compare** mode left-side layer dropdown can include/exclude AI Lens Blur layers.
- Also store `pub ai_lens_blur: AiLensBlurParams` on `DevelopParams` (optional legacy mirror, matching `ai_denoise` and `ai_sharpen`).
- Reuse the existing compressed 8-bit raster format (`MaskRaster`) for storing the normalized `u8` depth map (`0` = near, `255` = far) with long edge `<= 1024 px` for fast sidecar storage & bilinear GPU sampling.

### 3.1.1 Layer & Mask Integration

AI Lens Blur follows the exact same **1 → n layer-to-mask model** as Develop, AI Denoise, and AI Sharpen layers:
- **Layers section**: Add **`+ AI Lens Blur`** button alongside `+ Develop Layer`, `+ AI Denoise`, and `+ AI Sharpen`. Each AI Lens Blur layer supports checkbox (apply), selection (`EDIT` badge), rename, reorder (↑/↓), delete, and the indented `↳` **1 → n mask chip row** (`+ Mask` / `×`).
- **Masks section**: Checking a mask applies it to the currently selected AI Lens Blur layer; unchecking removes it. When an AI Lens Blur layer has assigned masks, the GPU bokeh output is composited through `mask_composite` using the combined mask coverage (so you can, for example, paint out a stray hair or combine with Subject/Background masks).
- **Section header badges**: All AI Lens Blur controls display `• <Layer Name> · <Mask Name(s)>` (or `• <Layer Name> · Whole Image`) via `layer_mask_badge`.
- **Multiple layers**: Users can stack multiple AI Lens Blur layers with different focal planes, amounts, or masks (e.g. a subtle foreground blur mask and a stronger background blur mask), sharing the cached depth map when `model_id` matches.

### 3.2 `rawsuite-develop-ai`

Add a new `depth` module (`rawsuite-develop-ai/src/depth.rs`):

- `estimate_depth_map(rgb_u8: &[u8], width: u32, height: u32, config: &DepthConfig) -> Result<DepthMap, AiError>`
  - Preprocesses input to model resolution (e.g. `518 × 518` aspect-preserving pad/resize, ImageNet mean/std normalization).
  - Runs ONNX Runtime session using the existing DirectML GPU / CPU fallback helper.
  - Robustly normalizes raw disparity/depth output using **2nd–98th percentile** clamping to `0.0..=1.0` so isolated outliers do not compress the useful focus range.
  - Resizes cleanly back to the source aspect ratio and stores as `u8` (plus optional `f32` helper for CoC calibration).
- Verify SHA-256 checksum on load, matching `segment.rs` and `upscale.rs`.

### 3.3 `rawsuite-develop-gpu`

Add a dedicated depth-aware bokeh compute pass (`src/lens_blur.rs` + `src/shaders/lens_blur.wgsl`) rather than bloating `develop.wgsl`:

- **Inputs:**
  - `input_tex`: scene-linear `RGBA16F` working texture (after white balance, exposure, tone shaping — or pre-tone-map scene-linear RGB so highlights form realistic bright bokeh discs!).
  - `depth_tex`: `R8Unorm` depth texture (bilinearly sampled, cached on `LoadedImageState` just like `mask_tex_cache`).
  - `LensBlurUniforms`: `amount`, `focal_depth`, `focal_range`, `bokeh_boost`, `max_radius_px`, crop/rotation/scale/shear transform (matching `develop.wgsl`).
- **Signed Circle of Confusion (CoC):**
  - `dist = depth - focal_depth`
  - `coc = sign(dist) * clamp((abs(dist) - focal_range) / max(1.0 - focal_range, 0.05), 0.0, 1.0)`
  - `radius = abs(coc) * max_radius_px`
- **Gather Bokeh Kernel (Edge-Aware):**
  - Golden-angle Vogel disc spiral (`32` samples for interactive preview, `64–96` samples for export) so discs look smooth without ringing.
  - **Depth-aware rejection weight:** prevents in-focus foreground pixels from bleeding *into* blurred background and prevents sharp background edges from pulling out-of-focus foreground halos across depth discontinuities.
  - **Highlights boost:** optional power/threshold weighting in linear space (`luma > threshold`) scaled by `bokeh_boost` for realistic creamy specular bokeh.
- **Mask integration:** Respects layer masks automatically because the lens blur output is composited through the existing `mask_composite` pass if applied to a masked layer.

### 3.4 `rawsuite-develop-app`

- **Background worker:** Reuse or mirror `mask_worker.rs` to run `estimate_depth_map` off the UI thread with progress status (`Estimating depth map...`) and cancellation when switching images.
- **Depth cache:** Cache the uploaded `R8Unorm` `depth_tex` on `LoadedImageState` so dragging **Amount**, **Focal Depth**, **Focal Range**, and **Bokeh Boost** sliders stays at full 60 fps with zero CPU work.
- **UI controls** (inside **Lens Blur** / **Presence & Detail** in `inspector.rs`):
  - **Enable Lens Blur** toggle (triggers depth inference automatically if no depth map is cached yet).
  - **Focus Point** tool button (click anywhere on the image to sample depth and set `focal_depth`) + **Use AF Point** button (reads camera AF point if available).
  - **Amount** (`0..=100`), **Focal Depth** (`0..=100%`), **Focal Range** (`0..=50%`), **Bokeh Boost** (`0..=100`).
  - **Visualize Depth / Focus Map** checkbox (shows colorized depth overlay or green in-focus band highlight on the viewport while adjusting focal plane).
  - **Recompute Depth** / **Clear Depth** buttons for manual refresh.
- **Interaction with existing `Blur` slider:** Keep the simple `Blur` slider in **Presence & Detail** for fast uniform softening (especially useful on local brush/gradient masks), independent of AI **Lens Blur**.

---

## 4. Export Parity

- Tiled full-resolution export in `export_ops.rs` must compute the **overlap apron** at least `max_radius_px + 2` (scaled proportionally from proxy resolution to full export resolution so bokeh size matches the preview visually!).
- Use the cached depth map (bilinearly upsampled in the shader) so export never needs to re-run ONNX inference unless missing.
- Ensure `export_ops.rs` scales `max_radius_px` by `export_long_edge / proxy_long_edge` for resolution-independent blur appearance.

---

## 5. Testing & Benchmark Plan

1. **Unit tests (`rawsuite-develop-core`):**
   - `LensBlurParams` serde roundtrip and backward compatibility with legacy sidecars missing `lens_blur`.
   - `combine_develop_params` clamping and additive/override behavior.
   - `history.rs` label formatting for blur parameter changes.
2. **AI tests (`rawsuite-develop-ai`):**
   - Deterministic preprocessing & percentile normalization tests (flat image, outliers, non-square aspect).
   - Smoke test confirming bundled ONNX loads with verified SHA-256 on CPU and DirectML.
3. **GPU tests (`rawsuite-develop-gpu`):**
   - `LensBlurUniforms` 16-byte alignment & size check against WGSL.
   - Synthetic step-edge depth test: verify sharp foreground (`depth = 0.0`) stays sharp and does not bleed into blurred background (`depth = 1.0`).
   - Uniform-depth test: verify `amount = 0` is bit-identical to input.
4. **Benchmarks:**
   - Measure Depth Anything V2 Small inference time (CPU vs DirectML GPU) and WGSL bokeh shader time (`preview` vs `export` tile) on real RAW samples, documented under `docs/benchmarks/`.

---

## 6. Phased Implementation Checklist

- [x] **Phase 1 — Model Onboarding:** Select & quantize `depth-anything-v2-small.onnx`, add to Git LFS with license/notice files, pin SHA-256 in `rawsuite-develop-ai`.
- [x] **Phase 2 — Core Schema & Worker:** Add `LensBlurParams`, history labels, sidecar persistence, and background `depth` worker.
- [x] **Phase 3 — GPU Bokeh Shader:** Implement `lens_blur.wgsl` + `LensBlurPipeline` with CoC, depth-aware rejection, specular boost, and `depth_tex` caching.
- [x] **Phase 4 — UI & Focus Visualization:** Add inspector controls, click-to-focus canvas mode, AF point shortcut, and depth/in-focus overlay.
- [x] **Phase 5 — Export Parity & Benchmarks:** Scale bokeh radius & tile apron for full-res export, run tests, Clippy, release build, and document CPU/GPU benchmarks.
