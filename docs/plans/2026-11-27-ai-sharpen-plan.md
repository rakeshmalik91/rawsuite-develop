# AI Sharpen Plan — RawSuite: Develop

**Revised:** 2026-11-29
**Status:** Research / planned; no model or inference runtime selected
**Scope:** Optional, local, 1:1 image restoration; no implementation is specified by this document

## Recommendation

Treat AI sharpening as **conservative restoration**, not detail generation. Do not train a model from scratch with the current data. First evaluate a licensed pretrained, 1× denoising/deblurring model against the existing `Sharpen` control. Fine-tune only if the model has a specific, measurable weakness that can be addressed with realistic paired examples.

The first release should target mild optical softness. Motion deblurring and subject-aware masking need separate evidence and should remain out of scope until the basic path passes quality gates. Severe defocus, clipped detail, and motion-smear information that is absent from the source cannot be reliably reconstructed.

## Current Pipeline and Constraints

- [`RawImage`](../../rawsuite-develop-io/src/raw.rs) contains demosaiced, scene-linear `f32` RGB before the app converts it to CIE XYZ. This is the practical insertion point for a model whose input/output is explicitly defined in linear RGB; the current app does not expose RAW mosaic inference.
- [`develop.wgsl`](../../rawsuite-develop-gpu/src/shaders/develop.wgsl) already applies a fast luminance-only unsharp-mask-style `Sharpen` control after its denoise filter. Keep that control and behavior unchanged as the predictable fallback.
- The current shader operates on linear XYZ while common restoration weights may expect gamma-encoded RGB. Do not pass XYZ or linear HDR values directly to a model trained for display RGB. Either select a model trained for the chosen linear input contract or implement and test the model's exact normalization/transfer wrapper, including an inverse transform.
- Full-resolution rendering is tiled through [`TiledPipeline`](../../rawsuite-develop-gpu/src/pipeline.rs). The tile apron must cover the selected model's spatial support. Attention or other non-local operations can make isolated-tile output differ from whole-image output; test seams and consistency before accepting a model.

## Training With Limited Data

| Approach | Use | Main limitation |
| --- | --- | --- |
| Pretrained 1× restoration model, inference only | First candidate; quickest way to test whether AI adds value | Model may target sRGB, synthetic blur, or a different camera domain; check weights and license |
| Pretrained model + synthetic blur/noise fine-tuning | Preferred adaptation path if a clear domain gap exists | Real lenses and motion do not match simplistic blur kernels |
| Paired real sharp/soft captures | Validate and adapt for the actual camera/lens domain | Requires repeatable focus, exposure, framing, and careful alignment |
| Train from scratch | Not recommended | Requires a large, diverse corpus and risks learning plausible but invented detail |

### Practical Data Plan

1. Start with a small, permissioned RAW evaluation set: crisp references, mildly soft images, fine repeating detail, hair/feathers, foliage, text, high-ISO shadows, skies, and out-of-focus backgrounds. Hold out entire scenes and, where possible, a camera/lens combination.
2. For optical softness, capture matched sharp/soft pairs of static scenes with the same camera, lens, focal length, aperture, framing, and exposure. Record focus distance and capture settings; align pairs before comparing or training.
3. Synthetic pairs can expand a small set: apply measured or plausible lens point-spread functions, mild defocus, diffraction, and sensor sampling to clean linear images. Add realistic noise only when the noise model is calibrated. Keep synthetic and real results reported separately because synthetic blur can be an easy but misleading benchmark.
4. Treat camera shake as a separate task. Useful paired data needs known or representative motion trajectories and accurate sharp references; a generic motion-blur mode should not be exposed merely because an architecture supports it.
5. Fine-tune a pretrained network only after it demonstrates a repeatable failure on held-out real captures. Store dataset provenance, recipe, model ID, and weight checksum. Never use user photos without explicit permission or upload them for training.

## Model and Runtime Selection

Shortlist compact 1× restoration candidates (for example, NAFNet- or Restormer-family models) for evaluation only. Prefer a finite, understood receptive field and stable tile behavior over nominal benchmark scores. Record:

- Training task and data domain (denoising, deblurring, sRGB, linear RGB, synthetic or real blur).
- Whether the model preserves the input dimensions and supports HDR/linear values or needs a documented wrapper.
- Halo/ringing, false texture, color changes, noise amplification, and behavior on repeated patterns and bokeh.
- Weight license, provenance, checksum, size, inference latency, peak memory, and CPU/GPU provider requirements.

The workspace has no inference runtime today. Share a runtime adapter with AI denoise only if its licensing, platform support, CPU fallback, and `wgpu` interoperability are verified. An ONNX execution provider is not guaranteed to use the app's existing `wgpu` device. Model execution must not block the UI or make ordinary editing/export unavailable.

## Proposed Processing and UX

```text
Raw decode / demosaic
  -> optional AI denoise
  -> optional AI sharpen (1×, conservative residual/blend)
  -> linear RGB to CIE XYZ
  -> existing GPU denoise/sharpen and develop controls
  -> display / full-resolution export
```

- AI sharpen runs after AI denoise when both are enabled. The existing GPU denoise/sharpen controls remain independent; clearly warn or make it easy to compare when both sharpening methods are active to avoid accidental over-sharpening.
- Keep AI off by default. Include a restrained strength/blend control only after the model's behavior is understood. Do not promise an “Optical Softness” / “Motion Blur” selector until separate validated models exist.
- Defer subject masks, bokeh segmentation, face/eye enhancement, and super-resolution. They expand data, UX, and review requirements and increase the risk of plausible hallucinations.
- Keep output dimensions and pixel alignment unchanged. Use a residual or blend path with limits validated on highlights and edges; never clamp HDR data as an undocumented side effect.
- Persist a stable model ID/version with the edit or otherwise make model resolution deterministic. Missing weights or inference failures must be visible and must not silently fall back to another model.
- Run proxy inference in a cancellable background worker. Full-resolution export must use bounded tiles with model-appropriate padding and match app/CLI output.

## Phases and Exit Criteria

1. **Baseline and feasibility:** Compare the current unsharp-mask slider with at least one licensed pretrained 1× restoration model. Measure latency/memory and inspect held-out real images. Stop if gains are not clear or artifacts exceed the baseline.
2. **Data and quality harness:** Build paired sharp/soft fixtures and a repeatable comparison workflow. Track acutance/detail retention alongside edge overshoot/undershoot, high-frequency noise, color shifts, repeated-pattern artifacts, and false detail. Metrics such as PSNR/SSIM are supplementary to visual review.
3. **Inference adapter:** Implement version/checksum checks, CPU fallback, cancellation, error reporting, and optional feature gating. Keep model code out of `Develop-core`.
4. **Preview integration:** Add opt-in persisted settings, model status/progress, comparison with the existing `Sharpen` control, and cache invalidation by source/model/parameters.
5. **Full-resolution integration:** Implement tile padding or overlap/blending based on the model. Compare tiled output with whole-image inference on smaller fixtures and verify seam-free 50–100 MP exports.
6. **Release gate:** Ship only if held-out real RAW review shows useful improvement without unacceptable halos, noise amplification, invented texture, color changes, or export/preview mismatch. Keep motion deblur and masking deferred until independently validated.

## References for Evaluation

- [NAFNet](https://arxiv.org/abs/2204.03278) — image restoration architecture; verify the selected task-specific weights and license.
- [Restormer](https://arxiv.org/abs/2111.09881) — restoration architecture; verify tile behavior and input-domain suitability.
- [MPRNet](https://arxiv.org/abs/2102.02808) — multi-stage restoration reference for deblurring evaluation.
- [Color & GPU Processing Pipeline](../color-and-gpu-pipeline.md) — current linear data, shader sharpening, and tiled-render behavior.
