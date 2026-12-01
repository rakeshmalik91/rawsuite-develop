# AI Sharpen Plan — RawSuite: Develop

**Revised:** 2026-12-01
**Status:** Research / planned; no model or inference runtime selected
**Scope:** Optional, local, 1:1 image restoration; no implementation is specified by this document

## Recommendation

Treat AI sharpening as **conservative restoration**, not detail generation. Do not train a model from scratch with the current data. First evaluate licensed pretrained, 1× models against the existing `Sharpen` control across distinct blur types; a model described as “deblur” must not be assumed to handle every type. Fine-tune only if a model has a specific, measurable weakness that can be addressed with realistic paired examples.

The first release should target mild optical softness and mild defocus, provided each passes its own quality gate. Camera motion, subject motion, and unknown or mixed blur need separate evaluation; do not imply that one generic model reliably solves them. Severe defocus, clipped detail, occlusion, and motion-smear information absent from the source cannot be reliably reconstructed.

## Blur Types and Intended Coverage

“Blur” is not one failure mode. Keep the categories separate in data, evaluation, model claims, and any future controls:

| Case | What it looks like / common cause | Evaluation target and limits |
| --- | --- | --- |
| Mild optical softness | Fine detail is weak across much of the frame due to lens aberrations, wide-aperture performance, or residual demosaic/optical softness | Best first target. Recover modest edge/acutance improvement without ringing, false texture, or amplifying noise. |
| Diffraction softness | Broad, relatively uniform detail loss at small apertures | Include as a distinct optical condition. Do not assume a model trained on defocus or camera shake transfers to it. |
| Slight focus error / mild defocus | A subject is a little soft because focus landed slightly in front of or behind it | Evaluate separately from lens-wide softness. Improvement may be useful for small focus errors, but must not fabricate eyelashes, hair, lettering, or other unsupported detail. |
| Severe out-of-focus blur | Large defocus circles, often with lost edges and merged details; may affect a subject or only the background | Treat strong blur as detection/limited enhancement at most, not reliable restoration. Preserve bokeh and avoid inventing subject detail. Subject/background distinction is out of scope without validated segmentation. |
| Camera shake / camera-motion blur | Directional or curved smearing from camera movement during exposure | Separate deblurring task. Evaluate representative trajectories and lengths; a single linear kernel is not representative of all shake. |
| Subject-motion blur | A moving subject smears while the background may remain sharp; motion can vary by object or body part | Separate task from camera shake. A global deblur can damage the static background or create inconsistent edges; subject-aware processing requires its own evidence and likely masking. |
| Generic / unknown blur | Blur cause or direction is not known, or multiple causes coexist (for example defocus plus camera shake) | Test blind/general deblurring candidates on a mixed, labeled set. A generic mode is a product claim only if it meets every included category’s gates; otherwise expose only validated, clearly named behavior and leave unknown cases to the conservative baseline. |

Do not silently infer a blur type and apply an aggressive restoration. If a future model needs a blur-type selection, make the assumption visible, allow a conservative strength/disable path, and compare its output with the original. Automatic type detection or per-region treatment is a separate capability that requires validation; it is not a prerequisite for the first release.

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

1. Start with a small, permissioned RAW evaluation set organized by the blur cases above. Include crisp references, mild and severe examples, fine repeating detail, hair/feathers, foliage, text, high-ISO shadows, skies, and out-of-focus backgrounds. Label blur cause, severity, affected region, and capture conditions. Hold out entire scenes and, where possible, a camera/lens combination.
2. For optical softness, diffraction, and focus error, capture matched sharp/soft pairs of static scenes with the same camera, lens, focal length, aperture, framing, and exposure. Vary focus distance and aperture intentionally; record capture settings and align pairs before comparing or training.
3. Synthetic pairs can expand a small set: apply measured or plausible lens point-spread functions, mild defocus, diffraction, and sensor sampling to clean linear images. Add realistic noise only when the noise model is calibrated. Keep synthetic and real results reported separately because synthetic blur can be an easy but misleading benchmark.
4. Evaluate camera shake and subject motion as separate tasks. For camera shake, use representative motion trajectories and accurate sharp references. For subject motion, include both moving subjects and static background detail, including nonuniform motion. A generic motion-blur mode should not be exposed merely because an architecture supports it.
5. Build an unknown/mixed-blur test split from held-out combinations (for example, focus error plus shake, or blur plus noise). Report results by category and severity; an aggregate score must not conceal a failure on a class.
6. Fine-tune a pretrained network only after it demonstrates a repeatable failure on held-out real captures. Store dataset provenance, recipe, model ID, and weight checksum. Never use user photos without explicit permission or upload them for training.

## Model and Runtime Selection

Shortlist compact 1× restoration candidates (for example, NAFNet- or Restormer-family models) for evaluation only. Prefer a finite, understood receptive field and stable tile behavior over nominal benchmark scores. Record:

- Training task and data domain (denoising, optical deconvolution, defocus deblurring, camera-shake deblurring, subject-motion deblurring, or blind/general deblurring; sRGB or linear RGB; synthetic or real blur).
- Whether the model preserves the input dimensions and supports HDR/linear values or needs a documented wrapper.
- Results split by blur type and severity, plus halo/ringing, false texture, color changes, noise amplification, and behavior on repeated patterns and bokeh.
- Weight license, provenance, checksum, size, inference latency, peak memory, and CPU/GPU provider requirements.

The workspace already includes [`rawsuite-develop-ai`](../../rawsuite-develop-ai/src/lib.rs) with a bundled Windows x64 ONNX Runtime CPU bundle under `rawsuite-develop-app/resources/ai/` (used by AI Denoise and segmentation). AI Sharpen should reuse that `ort_environment` / SHA-256 verification / cancellation adapter rather than introducing a second runtime, provided licensing, platform support, CPU fallback, and `wgpu` interoperability are verified for any candidate weights. An ONNX execution provider is not guaranteed to use the app's existing `wgpu` device. Model execution must not block the UI or make ordinary editing/export unavailable.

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
- Keep AI off by default. Include a restrained strength/blend control only after the model's behavior is understood. Do not promise a generic “Fix Blur” mode or separate “Out of Focus” / “Motion Blur” selectors until the corresponding cases are independently validated. If only optical softness and mild defocus pass, name and document that narrower coverage.
- Defer AI-sharpen-specific subject masking, bokeh segmentation, face/eye enhancement, and super-resolution. While shared brush, point-prompted MobileSAM, and semantic UPerNet masks now exist for local Develop edits and AI Denoise, integrating them with AI Sharpen expands data, UX, and review requirements and increases the risk of plausible hallucinations.
- Keep output dimensions and pixel alignment unchanged. Use a residual or blend path with limits validated on highlights and edges; never clamp HDR data as an undocumented side effect.
- Persist a stable model ID/version with the edit or otherwise make model resolution deterministic. Missing weights or inference failures must be visible and must not silently fall back to another model.
- Run proxy inference in a cancellable background worker. Full-resolution export must use bounded tiles with model-appropriate padding and match app/CLI output.

## Phases and Exit Criteria

1. **Baseline and feasibility:** Compare the current unsharp-mask slider with licensed pretrained 1× candidates for optical softness and mild defocus, then separately assess whether any candidate merits motion-blur or blind/general evaluation. Measure latency/memory and inspect held-out real images by blur type and severity. Stop a task path if gains are not clear or artifacts exceed the baseline.
2. **Data and quality harness:** Build paired sharp/soft fixtures for each evaluated blur type and a labeled mixed/unknown split. Track acutance/detail retention alongside edge overshoot/undershoot, high-frequency noise, color shifts, repeated-pattern artifacts, false detail, and bokeh/subject damage. Metrics such as PSNR/SSIM are supplementary to visual review.
3. **Inference adapter:** Add the sharpen model loader and inference entry point to `rawsuite-develop-ai`, reusing its existing version/checksum checks, `ort_environment` initialization, `AtomicBool` cancellation, and explicit error reporting. Keep model code out of `Develop-core`.
4. **Preview integration:** Add opt-in persisted settings, model status/progress, comparison with the existing `Sharpen` control, and cache invalidation by source/model/parameters.
5. **Full-resolution integration:** Implement tile padding or overlap/blending based on the model. Compare tiled output with whole-image inference on smaller fixtures and verify seam-free 50–100 MP exports.
6. **Release gate:** Ship only the blur cases that pass held-out real RAW review, with useful improvement and no unacceptable halos, noise amplification, invented texture, color changes, bokeh/subject damage, or export/preview mismatch. Keep any failing category, generic-blur claim, motion deblur, and masking deferred until independently validated.

## References for Evaluation

- [NAFNet](https://arxiv.org/abs/2204.03278) — image restoration architecture; verify the selected task-specific weights and license.
- [Restormer](https://arxiv.org/abs/2111.09881) — restoration architecture; verify tile behavior and input-domain suitability.
- [MPRNet](https://arxiv.org/abs/2102.02808) — multi-stage restoration reference for deblurring evaluation.
- [AI Denoise Implementation](../ai-denoise-implementation.md) — current `rawsuite-develop-ai` ONNX Runtime setup, tiling, and preview/export lifecycle.
- [Git LFS Model Asset Guide](../model-assets-and-git-lfs.md) — procedures for adding, updating, and verifying model weights.
- [Color & GPU Processing Pipeline](../color-and-gpu-pipeline.md) — current linear data, shader sharpening, and tiled-render behavior.
