# AI Denoise Plan — RawSuite: Develop

**Revised:** 2026-11-29
**Status:** Research / planned; no model or inference runtime selected
**Scope:** Optional, local RAW denoising; no implementation is specified by this document

## Recommendation

Do **not** train a denoiser from scratch with the data currently available. First compare the existing filter with a permissively licensed pretrained restoration model. If the best candidate is visibly useful but has a RAW-domain gap, fine-tune it using calibrated synthetic noise plus a small, diverse set of real captures. Treat a small pilot dataset as feasibility evidence, not proof of generalization.

The existing `Denoise` control remains the fast, model-free option. AI denoise must be opt-in, non-destructive, cancellable, and reproducible from a pinned model version.

## Current Pipeline and Constraints

- [`RawImage`](../../rawsuite-develop-io/src/raw.rs) holds demosaiced, scene-linear `f32` RGB and a matrix for conversion to CIE XYZ. The current app builds XYZ proxies from that data; it does not expose a RAW mosaic inference path.
- [`develop.wgsl`](../../rawsuite-develop-gpu/src/shaders/develop.wgsl) already has a small edge-preserving, bilateral-style denoise filter in scene-linear XYZ. It is interactive and requires no model download.
- Full-resolution output uses [`TiledPipeline`](../../rawsuite-develop-gpu/src/pipeline.rs) and [`TileLayout`](../../rawsuite-develop-core/src/tile.rs). AI tile overlap must be derived from the chosen network's receptive field and verified; the current shader apron is not automatically sufficient for a neural model.
- The model input should have an explicit contract. The first implementation should use demosaiced linear RGB before the CIE XYZ conversion, since this is the data available from `RawImage` and avoids pretending the current app has access to sensor mosaic data. A model trained in display-referred sRGB needs an explicit, tested input/output transfer and range conversion; never feed XYZ or HDR values into it as if they were ordinary RGB.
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

Evaluate compact denoising/restoration candidates (for example, NAFNet- or Restormer-family models) as research candidates, not pre-approved dependencies. For each candidate, record:

- Training domain and expected input range/color space; behavior on linear HDR values; supported dimensions and padding.
- Model-weight license, source, checksum, size, and whether redistribution or downloading is permitted.
- Detail retention, color shifts, edge artifacts, noise reduction, memory use, and latency on representative RAW images.
- Availability of a stable CPU inference path and any GPU execution provider required.

The workspace has no AI inference runtime today. An ONNX Runtime execution provider does not automatically share `eframe`'s `wgpu` device. Prove provider availability, GPU residency/copy behavior, and fallback behavior on each supported platform before committing to a runtime. Prefer a CPU-capable background path over a mandatory GPU backend; do not make a network download or GPU provider necessary to open or export an image.

Keep model execution outside `Develop-core`, which is intentionally pure. A separate optional AI crate or feature can own model loading and inference. Model files must be versioned and checksum-verified; do not bundle large weights in the core binary or fetch unverified artifacts at startup.

## Proposed Processing and App Contract

```text
Raw decode / demosaic
  -> optional AI denoise in demosaiced linear RGB
  -> linear RGB to CIE XYZ
  -> existing Develop GPU pipeline and edit controls
  -> display / full-resolution export
```

- Keep AI disabled by default. Keep the existing `DevelopParams::denoise` behavior unchanged.
- Add persisted AI enablement and blend strength only after a model is selected. Add a detail-preservation control only if the selected model exposes a meaningful, validated control; avoid UI parameters that merely relabel an arbitrary blend.
- Record a stable model ID/version with the edit state or otherwise guarantee that the same edit resolves to the same model weights. A missing model must produce an explicit unavailable status; never silently substitute another model.
- Run proxy inference off the UI thread, cancel stale work on image/model/parameter changes, and reject results from old generation IDs. Cache by source fingerprint, decoder/model version, and inference parameters.
- Run export at source resolution using bounded tiles. Derive and test tile padding from the model; if the model has non-local operations, require overlap/blending tests or reject it for tiled export. Keep the source image untouched.
- Reuse the same inference contract from the app and CLI. A future CLI option should fail clearly if the requested model is unavailable rather than silently skipping denoise.

## Phases and Exit Criteria

1. **Feasibility study:** Compare the existing shader filter with at least one licensed pretrained candidate on the evaluation set. Record quality, latency, memory, model size, and platform/runtime limitations. Stop if the model does not provide a clear quality improvement.
2. **Data and quality harness:** Add controlled fixtures and a repeatable visual/metric comparison workflow. Include edge/detail retention, color shifts, shadow noise, highlight handling, and tile seams; do not rely on PSNR/SSIM alone.
3. **Inference adapter:** Implement loading, version/checksum validation, CPU fallback, cancellation, and explicit errors behind an optional feature. Keep `Develop-core` free of runtime dependencies.
4. **Preview integration:** Add persisted settings, a separate AI control, background proxy processing, cache invalidation, and a visible progress/error state.
5. **Full-resolution integration:** Add bounded tiled processing shared by app export and CLI. Verify no dimension changes, non-finite output, clipped scene values, stale results, or tile-boundary discontinuities.
6. **Release gate:** AI remains opt-in until visual review across held-out cameras/scenes confirms it improves on the existing filter without unacceptable detail loss, color artifacts, or performance regressions.

## References for Evaluation

- [Noise2Noise](https://arxiv.org/abs/1803.04189) — learning from independently noisy target pairs.
- [Noise2Void](https://arxiv.org/abs/1801.04098) — single-image blind-spot self-supervision; a research fallback, not an assumed quality solution.
- [SIDD](https://arxiv.org/abs/1709.07495) — real smartphone noise dataset; useful background, but not a substitute for camera-RAW validation.
- [NAFNet](https://arxiv.org/abs/2204.03278) and [Restormer](https://arxiv.org/abs/2111.09881) — restoration architectures to evaluate subject to model-weight licensing and input-domain checks.
- [Color & GPU Processing Pipeline](../color-and-gpu-pipeline.md) — current decode, shader, and tiled-render behavior.
