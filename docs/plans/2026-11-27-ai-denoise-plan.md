# AI Denoise Plan — RawSuite: Develop

**Revised:** 2026-12-01
**Status:** Opt-in implementation in progress; quality release gate not passed
**Scope:** Optional, local RAW denoising; research rationale, implementation status, and release criteria

## Implementation Status

For a code-oriented description of the current UI, runtime, preview, export, and limitations, see
the [AI Denoise implementation document](../ai-denoise-implementation.md).

The app now has a separate, disabled-by-default **AI Denoise** inspector section. Its settings
are persisted with the develop parameters and remain separate from the existing shader denoiser.
Preview inference runs on a background worker and is limited to the visible viewport region with
96 source-pixel context; users can cancel an active preview. With geometric crop transforms
active, preview inference uses the whole source image to avoid omitting transformed pixels.
Export runs the same model at source resolution. Both paths use demosaiced linear RGB before the
existing XYZ/GPU develop pipeline. Raster images are explicitly unsupported.

- **Model:** `IvmeLabs/Ivme-Denoise-v1`, pinned to
  `a24c28a30e65cee740c65f86166326bf724838cc`; Apache-2.0 weights, SHA-256
  `0968a4e2bd370488cbd8c3b912b001259db44caf967b002eb9cb7768b4513d24`.
- **Runtime:** bundled ONNX Runtime CPU DLLs, dynamically loaded from the app's AI resources.
  The model is checksum-verified; there is no startup download or silent model fallback.
- **Input adaptation:** scene-linear RGB is exposure-normalized and converted to gamma-encoded
  sRGB for inference, then converted back while retaining scene-linear residuals.
- **Strength:** 0–100% blends from original to model output; 100–200% extrapolates beyond the
  model output, which can increase artifacts and should be used with visual inspection.
- **Tiling:** inference uses overlapping 896-pixel tiles with 96-pixel overlap. Full-resolution
  inference still allocates full-frame intermediate/accumulation buffers; peak-memory behavior
  on high-resolution RAW files needs measurement and improvement before the release gate.
- **Quality gate:** the earlier feasibility pilot used Develop-rendered sRGB samples. It did not
  validate this exact linear-RAW conversion across held-out cameras/scenes. Keep this feature
  experimental and opt-in until that validation and tile-seam/detail review are complete.

## Recommendation

Do **not** train a denoiser from scratch with the data currently available. First compare the existing filter with a permissively licensed pretrained restoration model. If the best candidate is visibly useful but has a RAW-domain gap, fine-tune it using calibrated synthetic noise plus a small, diverse set of real captures. Treat a small pilot dataset as feasibility evidence, not proof of generalization.

The existing `Denoise` control remains the fast, model-free option. AI denoise must be opt-in, non-destructive, cancellable, and reproducible from a pinned model version.

## Current Pipeline and Constraints

- [`RawImage`](../../rawsuite-develop-io/src/raw.rs) holds demosaiced, scene-linear `f32` RGB and a matrix for conversion to CIE XYZ. The current app builds XYZ proxies from that data; it does not expose a RAW mosaic inference path.
- [`develop.wgsl`](../../rawsuite-develop-gpu/src/shaders/develop.wgsl) already has a small edge-preserving, bilateral-style denoise filter in scene-linear XYZ. It is interactive and requires no model download.
- Full-resolution output uses [`TiledPipeline`](../../rawsuite-develop-gpu/src/pipeline.rs) and [`TileLayout`](../../rawsuite-develop-core/src/tile.rs). AI tile overlap must be derived from the chosen network's receptive field and verified; the current shader apron is not automatically sufficient for a neural model.
- AI inference uses demosaiced linear RGB before the CIE XYZ conversion; it does not access the sensor mosaic. Because the selected model expects display-referred sRGB, the adapter exposure-normalizes and applies the sRGB transfer before inference, then converts the result back to scene-linear RGB while preserving out-of-range residuals.
- Start with RAW files. Raster images have different, often unknown noise and prior processing; add them only if a model and quality tests support them.

## Training With Limited Data

| Approach | Use | Main limitation |
| --- | --- | --- |
| Pretrained model, inference only | First candidate for the feasibility study | Training domain, license, model weights, and runtime must all be checked |
| Pretrained model + calibrated synthetic noise | Preferred adaptation path when the model is promising | Synthetic-to-real mismatch, especially after demosaicing and camera processing |
| Noise2Noise / aligned burst averaging | Build targets from repeated, independently noisy captures when clean targets are unavailable | Requires accurate alignment and independently sampled noise; motion and scene changes contaminate targets |
| Single-image self-supervision (for example, blind-spot methods) | Research fallback if paired data cannot be collected | Can leave structured sensor noise or remove fine detail; must beat the existing filter in visual tests |
| Train from scratch | Not recommended for this project phase | Too data- and compute-intensive to justify without a substantial, representative corpus |

### Practical Data Plan

1. Make a small, permissioned evaluation set of RAW images covering multiple cameras, ISO levels, shadows, skin, fine foliage/feathers, skies, and low-texture areas. Keep complete scenes and preferably at least one camera out of the training split.
2. Where possible, capture aligned bursts or low-noise reference images on a tripod. Record camera, ISO, exposure, lens, and any alignment or averaging used to create each target.
3. If synthesizing noise, model signal-dependent shot noise and read noise in the sensor domain. Independent Gaussian noise added to already-demosaiced RGB is not a faithful RAW noise model: demosaicing creates spatial and channel correlations. Either generate noise before demosaicing or measure and model those correlations.
4. Keep training, validation, and final review scenes separate. Do not select settings against the final test images. Do not upload users' photos for training or evaluation.
5. Fine-tune only if a pretrained baseline shows a repeatable, addressable failure. Track the dataset provenance, training recipe, and resulting weight checksum.

## Model and Runtime Selection

The initial implementation uses `IvmeLabs/Ivme-Denoise-v1`, pinned to revision
`a24c28a30e65cee740c65f86166326bf724838cc`. The Apache-2.0 weights are bundled and verified
against SHA-256 `0968a4e2bd370488cbd8c3b912b001259db44caf967b002eb9cb7768b4513d24`. Further model
selection remains a research task; do not silently substitute weights or revisions.

The app dynamically loads its bundled ONNX Runtime CPU DLLs; this runtime bundle currently targets
Windows x64. It does not share `eframe`'s `wgpu` device, require a network download, or prevent the
app from opening images when AI Denoise is disabled. Other platforms need their own packaged and
validated runtime before AI Denoise is offered there.

Keep model execution outside `Develop-core`, which is intentionally pure. The [`rawsuite-develop-ai`](../../rawsuite-develop-ai/src/lib.rs) crate owns model loading and inference. Model files must be versioned and checksum-verified (see the [Git LFS model asset guide](../model-assets-and-git-lfs.md)); do not bundle large weights in the core binary or fetch unverified artifacts at startup.

## Proposed Processing and App Contract

```text
Raw decode / demosaic
  -> optional AI denoise in demosaiced linear RGB
  -> linear RGB to CIE XYZ
  -> existing Develop GPU pipeline and edit controls
  -> display / full-resolution export
```

- Keep AI disabled by default and keep the existing `DevelopParams::denoise` behavior unchanged. **Implemented.**
- Persist independent AI enablement, blend strength, model ID, and inspector collapse state. **Implemented.**
- Record a stable model ID with the edit; report unavailable/mismatched model errors rather than substituting weights. **Implemented.**
- Run preview inference off the UI thread, cancel stale work on image/parameter changes, and reject results from old generation IDs. **Implemented; persistent result caching remains open.**
- Export at source resolution using overlapping model tiles and blend their outputs. The implementation currently retains full-frame intermediate/accumulation buffers, so peak-memory profiling and reduction remain release criteria.
- Reuse the same inference contract from the app and CLI. A future CLI option should fail clearly if the requested model is unavailable rather than silently skipping denoise.

## Phases and Exit Criteria

1. **Feasibility study:** Pilot comparison is complete, but it used Develop-rendered sRGB samples and does not establish quality for the current linear-RAW adapter. Re-run the comparison on held-out RAW scenes before treating the model as approved.
2. **Data and quality harness:** Add controlled fixtures and a repeatable visual/metric comparison workflow. Include edge/detail retention, color shifts, shadow noise, highlight handling, and tile seams; do not rely on PSNR/SSIM alone.
3. **Inference adapter:** Implement loading, version/checksum validation, cancellation, and explicit errors in the separate AI crate. **Implemented for the bundled Windows CPU runtime; other platforms and fallback coverage remain open.**
4. **Preview integration:** Add persisted settings, a separate AI control, background proxy processing, stale-result invalidation, and visible progress/error state. **Implemented.**
5. **Full-resolution integration:** App export uses the shared inference function and overlapping tiles. Validate bounded peak memory, no dimension changes, non-finite output, clipped scene values, stale results, and tile-boundary discontinuities; CLI integration remains future work.
6. **Release gate:** AI remains opt-in until visual review across held-out cameras/scenes confirms it improves on the existing filter without unacceptable detail loss, color artifacts, or performance regressions.

## Next Plans After the Current Quality Gate

The current model estimates noise from demosaiced RGB; it is not a calibrated sensor-noise model
and has not established a dedicated low-light quality profile. Keep these as distinct future
workstreams:

1. **Finish current-path validation and memory profiling:** Review held-out RAW images across
   cameras, ISO levels, exposure, shadows, skin, fine detail, skies, and highlights. Measure peak
   memory and preview/export consistency on high-resolution sources before broadening scope.
2. **Sensor-noise-aware denoising:** Investigate shot/read-noise calibration by camera and ISO,
   fixed-pattern noise, CFA channel behavior, and whether a raw-mosaic stage is technically
   justified. The present post-demosaic RGB path cannot claim sensor-domain reconstruction.
3. **Low-light specialization:** Evaluate high-ISO shadow chroma noise, color fidelity, and detail
   retention separately from ordinary noise. Decide from real-capture evidence whether the
   existing pinned model can be adapted or whether a separate model/profile is warranted.
4. **Subject-aware selectivity:** The current implementation can blend AI Denoise through one
   selected shared spatial mask, and mask-local Develop controls are implemented. Evaluate
   photographic quality and boundary artifacts before adding independent subject/background
   denoise strengths or mask combinations. See the [subject detection and masking
   plan](2026-12-01-subject-detection-and-masking-plan.md) for the current model and limitations.
5. **CLI, caching, and platform coverage:** An in-memory 6-entry LRU preview result cache (keyed on source, proxy size, region, AI strengths, and mask revisions) and compact `SigmaGrid` noise estimation are now implemented in the app. Disk-backed persistence, CLI export parity, and non-Windows runtime packaging remain future work.

## Roadmap to Topaz Photo AI / Lightroom Classic Parity

The current `Ivme-Denoise-v1` path runs **post-demosaic** on sRGB-mapped 896×896 tiles with an image-domain luma sigma estimate, which is why high-ISO shadow chroma noise and fine-detail recovery still trail Topaz Photo AI and Lightroom Classic (LRC) Denoise. Closing that gap requires five targeted upgrades:

1. **Pre-Demosaic / CFA-Domain RAW Denoising (Highest Quality Impact):**
   - Run denoising directly on normalized 4-channel RGGB Bayer (or X-Trans) sensor planes *before* demosaicing, rather than after demosaicing.
   - Eliminates demosaic-correlated color blotches, zipper/maze artifacts, and high-ISO false color speckles at the source.
2. **Camera + ISO Shot/Read Noise Profiling:**
   - Read EXIF ISO, analog/digital gain, black level, and white level from `RawImage` metadata to drive a calibrated Poisson–Gaussian (shot + read) noise model instead of estimating `sigma_map` from post-demosaic sRGB luma.
3. **Chroma / Luma-Split & Micro-Detail Recovery:**
   - Apply stronger multi-scale chroma denoising in shadow/midtone regions while preserving high-frequency luminance texture (fur, feathers, foliage), paired with optional detail-preserving sharpen fusion to avoid the "plastic" look.
4. **FP16 DirectML / TensorRT Execution & Tile Batching:**
   - Convert model weights and I/O tensors to FP16 on GPU, batch multiple tiles per ONNX Runtime `run()` call, and keep XYZ/f16 texture preparation off the UI thread (already moved to the background worker). Target: 3–5× faster full-res export and sub-second 2.5K viewport previews.
5. **Held-Out RAW Benchmark Suite:**
   - Build a repeatable visual + metric (PSNR/SSIM/LPIPS + 100% shadow/fur/sky crop grids) benchmark comparing RawSuite against Topaz Photo AI and LRC across ISO 1600–25600 Sony ARW, Nikon NEF, and Canon CR3 captures.

## References for Evaluation

- [Noise2Noise](https://arxiv.org/abs/1803.04189) — learning from independently noisy target pairs.
- [Noise2Void](https://arxiv.org/abs/1801.04098) — single-image blind-spot self-supervision; a research fallback, not an assumed quality solution.
- [SIDD](https://arxiv.org/abs/1709.07495) — real smartphone noise dataset; useful background, but not a substitute for camera-RAW validation.
- [NAFNet](https://arxiv.org/abs/2204.03278) and [Restormer](https://arxiv.org/abs/2111.09881) — restoration architectures to evaluate subject to model-weight licensing and input-domain checks.
- [Color & GPU Processing Pipeline](../color-and-gpu-pipeline.md) — current decode, shader, and tiled-render behavior.
