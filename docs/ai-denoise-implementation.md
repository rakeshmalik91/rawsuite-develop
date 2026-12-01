# AI Denoise Implementation — RawSuite: Develop

**Status:** Implemented as an experimental, opt-in RAW workflow; quality release gate remains open
**Last reviewed:** 2026-12-01

This document describes the current implementation. For research rationale, data strategy, and
future denoising work, see the [AI Denoise plan](plans/2026-11-27-ai-denoise-plan.md). For a
shared subject/object/sky mask strategy that could later serve denoise, sharpen, and local edits,
see the [subject detection and masking plan](plans/2026-12-01-subject-detection-and-masking-plan.md).

## What Users Can Do Today

- Enable **AI Denoise** separately from the existing GPU `Denoise` control in the right Inspector.
- Adjust strength from 0% to 200%; double-click the slider to reset it to 100%.
- Generate a background preview for the visible viewport region and cancel an active preview.
- Create source-aligned brush masks in the Masks Inspector section; paint/add or subtract strokes,
  configure feathering for new strokes, show the selected mask overlay, and select an enabled
  nonempty brush mask for AI Denoise.
- Use **AI Select** to click a subject or other region in the viewport and generate a local
  point-prompted MobileSAM mask. Inspect the overlay, invert it to its complement, or refine it
  with brush strokes. This is not semantic class detection and does not automatically label sky,
  subject, or object types.
- Export the edited image with AI Denoise run at source resolution before the existing GPU
  develop/export pipeline. A selected brush mask is applied identically at proxy preview and full
  source resolution.

AI Denoise is disabled by default and supports RAW files only. Raster inputs show an explicit
unsupported message. The feature is experimental: current implementation and runtime support do
not imply that quality has passed the held-out-camera, low-light, or high-resolution release gates.

## Model, Runtime, and Assets

- Model: `IvmeLabs/Ivme-Denoise-v1`, pinned to revision
  `a24c28a30e65cee740c65f86166326bf724838cc`.
- Model asset: `rawsuite-develop-app/resources/ai/ivme-denoise-v1.onnx`.
- Expected model SHA-256:
  `0968a4e2bd370488cbd8c3b912b001259db44caf967b002eb9cb7768b4513d24`.
- The ONNX model and its license/notice files, ONNX Runtime DLLs, and third-party notices are
  bundled under `rawsuite-develop-app/resources/ai/`. There is no startup download.
- The runtime is dynamically loaded from the model directory and uses CPU inference. The current
  bundled runtime targets Windows x64; other platforms need a separately packaged and validated
  runtime.
- The model file is checksum-verified before loading. Required inputs are `image` and `sigma_map`;
  loading, checksum, and inference failures are reported. The app does not silently substitute a
  different model.
- The AI crate (`rawsuite-develop-ai`) owns model loading and inference, keeping ONNX dependencies
  outside `Develop-core`.

The pinned model ID is persisted with the develop parameters. If an edit requests a model ID not
available in the running app version, preview and export report the mismatch instead of changing
the result implicitly.

Point-prompted segmentation uses the bundled MobileSAM TinyViT ONNX encoder/decoder from the
pinned `f706ad9c4eb7f219c00d9050e46328518ffb65d2` revision, licensed under Apache-2.0. The app
verifies both model file hashes before loading them. Inference is local; model files and ONNX
Runtime are required from the app's AI resources. The selected point proposes a region, not a
guaranteed semantic class or perfect object boundary.

## Processing Path

```text
RAW decode / demosaic
  -> demosaiced scene-linear RGB
  -> optional AI Denoise
  -> RGB-to-XYZ conversion
  -> existing Develop GPU pipeline
  -> display or full-resolution export
```

Inference does not operate on the sensor mosaic. `RawImage` provides demosaiced scene-linear
RGB. The adapter estimates an exposure scale, converts normalized RGB to sRGB for the model, and
converts the denoised result back to scene-linear RGB while preserving the original residual
outside the model's normalized range.

The model accepts a spatial noise-level map as well as the image. The current adapter estimates
that map from sRGB luma using a high-pass response, local blocks, interpolation, and smoothing.
This is an image-domain estimate; it is not a camera-calibrated sensor noise profile and does not
separate photon shot noise, read noise, fixed-pattern noise, or demosaic correlations.

Inference processes 896-pixel tiles with 96-pixel overlap. Edge tiles are reflect-padded to the
model's multiple-of-eight input requirement; overlapping outputs are combined with a Hann
weighting window. This reduces tile-edge discontinuities, but does not by itself establish
seam-free output for every image or model revision.

When a mask is selected, its generated segmentation coverage and normalized source-image brush
strokes are rasterized at the current processing resolution and blend the model output with the
original only where mask coverage is nonzero. Generated coverage may be inverted to select its
complement. Feather is configurable for each new brush stroke and is persisted with the stroke.
Crop, rotation, scale, and shear affect viewport selection/painting coordinates; persisted mask
data remains source-aligned, so preview and export use the same mask.

Strength is a blend against the original:

- 0% returns the input unchanged.
- 100% uses the model result.
- 100–200% extrapolates beyond the model result and can amplify artifacts.

## Preview Lifecycle

The app builds a proxy from the decoded RAW, maps the viewport to a source region, expands it by
96 source pixels of context, and sends that region to the AI worker. With geometric crop
transforms active, it processes the whole source image so transformed pixels are not omitted.
The worker crops the proxy RGB, performs inference, and pastes the result into the proxy for
display. Preview requests run away from the UI thread.

Changing the image, AI settings, or visible region invalidates the previous request. Cancellation
uses an atomic flag checked during preprocessing and between tiles. Generation IDs and source
paths are checked when responses arrive so stale results are discarded. The Inspector reports
progress, cancellation, and errors; a completed result is uploaded for the GPU pipeline.

There is no persistent AI-result cache yet. Region changes can trigger fresh inference, and CPU
inference time depends on proxy dimensions, viewport area, hardware, and model execution.

## Export Lifecycle

Full-resolution export runs in a background export worker. If AI Denoise is enabled, the worker
runs the pinned model against the decoded source-resolution RGB, converts the result to XYZ, then
passes it through the existing tiled GPU develop/export path before encoding the requested format.
If AI inference fails, export reports the error rather than exporting a non-denoised success-shaped
result.

The AI model itself is tiled, but currently allocates full-frame input, noise-map, accumulation,
and weight buffers. Peak memory on high-resolution RAW files remains a release concern; the GPU
export tiling does not remove these AI-stage allocations. CLI export does not currently expose the
AI Denoise path.

## Persisted Parameters and Existing Denoise

`DevelopParams.ai_denoise` stores enablement, strength, pinned model ID, and an optional brush-mask
ID independently from `DevelopParams.denoise`. Brush strokes live in persisted `MaskLayer` data;
the existing shader denoiser remains available and retains its behavior. AI settings and mask
edits participate in edit history. Inspector collapse state is stored in `UiState`; it is UI state
rather than an image-processing parameter.

The shared mask foundation currently supports manual brush masks and point-prompted AI selections
as AI Denoise inputs. Other mask types and masks with local Develop overrides are not rendered as
local adjustments; export fails visibly for enabled unsupported local-adjustment masks. Semantic
class detection (including dedicated sky/subject labels), mask combination, and AI Sharpen
integration are not implemented.

## Validation and Known Gaps

Current tests cover sRGB transfer round-tripping, noise-map behavior on a tiny flat image, strength
extrapolation, a small model inference, preview crop/paste boundaries, and viewport-region
selection. These checks establish basic execution and plumbing, not broad photographic quality.

Before calling the feature production-ready, validate:

1. Held-out RAW scenes and cameras, especially high-ISO and low-light images.
2. Shadow detail, color/chroma noise, skin, fine texture, skies, highlights, and clipped values.
3. Tile seams and detail retention across varied resolutions and aspect ratios.
4. Preview/export consistency and peak memory on high-resolution RAW files.
5. Runtime packaging and explicit availability behavior on each supported operating system.

## Next Work

Prioritize release evidence and bounded memory before adding more modes. Then evaluate calibrated
sensor-noise handling, low-light-specific quality, CLI reuse, and optional spatial selectivity.
These are separate workstreams, not behavior already provided by the current model:

- **Sensor noise:** The present path starts after demosaicing and uses an estimated sRGB noise map.
  Investigate per-camera/per-ISO shot/read-noise profiles and a RAW/CFA-aware path only with
  suitable calibration data and a clear integration point before demosaicing.
- **Low-light noise:** Build a dedicated held-out evaluation for high-ISO shadows, chroma noise,
  color fidelity, and detail retention. Determine whether the pinned model and strength control
  suffice or a distinct low-light model/adaptation is justified.
- **Subject-aware denoise:** Reuse a shared spatial mask when available to protect detail or vary
  denoise strength by region. This requires the separate detection/masking design and tests for
  mask boundaries, moving or occluded subjects, and export parity.
- **CLI and caching:** Factor a stable app/CLI inference contract and add caching only after its
  invalidation key includes source identity, model revision, strength, and any mask inputs.

See the [AI Denoise roadmap](plans/2026-11-27-ai-denoise-plan.md) for phase gates and the
[subject detection and masking plan](plans/2026-12-01-subject-detection-and-masking-plan.md) for
the reusable mask proposal.
