# AI Denoise Implementation — RawSuite: Develop

**Status:** Implemented as an experimental, opt-in RAW workflow; quality release gate remains open
**Last reviewed:** 2026-12-01

This document describes the current implementation. For research rationale, data strategy, and
future denoising work, see the [AI Denoise plan](plans/2026-11-27-ai-denoise-plan.md). For a
shared subject/object/sky mask strategy that could later serve denoise, sharpen, and local edits,
see the [subject detection and masking plan](plans/2026-12-01-subject-detection-and-masking-plan.md).
For model asset checkout, update, and push procedures, see the
[Git LFS model asset guide](model-assets-and-git-lfs.md).

## What Users Can Do Today

- Enable **AI Denoise** separately from the existing GPU `Denoise` control in the right Inspector.
- Adjust strength from 0% to 200%; double-click the slider to reset it to 100%.
- Generate a background preview for the visible viewport region and cancel an active preview.
- Create source-aligned brush masks in the Masks Inspector section; paint/add or subtract strokes,
  configure 0–300% brush feathering for new strokes (falloff up to three brush radii), show the
  selected mask with a translucent overlay, and select an enabled nonempty brush mask for AI
  Denoise. Brush mode adds coverage; Eraser subtracts it.
- Use **AI Select** to click a subject or other region in the viewport and generate a local
  point-prompted MobileSAM mask. Inspect the overlay, invert it to its complement, or refine it
  with brush strokes. This is not semantic class detection and does not automatically label sky,
  subject, or object types.
- Use **Detect Sky**, **Detect Subject**, or **Detect Background** to create a semantic mask with
  the bundled UPerNet ADE20K model. These are broad class groupings, not instance masks; inspect
  and refine the result.
- Enable **Edit Develop controls on this mask** to make Develop sliders, presets, and tone-curve
  edits local to that mask. Local edits render in preview and full-resolution export.
- Set generated-mask edge feathering from 0 to 128 pixels at the stored mask resolution.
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

Semantic detection uses `openmmlab/upernet-swin-small`, pinned to revision
`bbf0728d41ee1595c6add925c233c5780a26c126`, exported as
`rawsuite-develop-app/resources/ai/upernet-ade20k-swin-small.onnx` (SHA-256
`e712007be96da4d47feaefbb83041d7dcb7c760ac4f33cd3514b6c1eccf012eb`). The pinned upstream
Hugging Face model card declares MIT; `UPERNET-ADE20K-LICENSE.txt` and
`UPERNET-ADE20K-NOTICE.txt` accompany the redistributed asset. The ONNX export uses fixed 512×512
input and emits 150 class logits at 128×128 resolution; the checkpoint is about 327 MB. This
semantic model is separate from the point-prompted MobileSAM model.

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
Brush drags sample points at spacing proportional to brush radius and append the final pointer
position on release, reducing redundant raster work while preserving the stroke endpoint.

Semantic Sky, Subject, and Background targets use ADE20K class probabilities. Sky selects class 2.
Background is the grouped class set 0, 2, 3, 4, 5, 6, 9, 11, 13, 16, 21, 26, 29, 34, 46, 52, 54,
60, 68, 91, 94, 113, and 128 (wall, sky, floor, tree, ceiling, road, grass, sidewalk, earth,
mountain, water, sea, field, rock, sand, path, runway, river, hill, dirt track, land, waterfall,
and lake). Subject is the probability mass of all remaining classes. The model predicts semantic
classes rather than object instances; Subject may therefore include background structures or
objects that are not the intended photographic subject. Inference resizes the source proxy to
512×512, and the resulting mask is resized back to the proxy dimensions.

When mask-local Develop is enabled, each enabled mask with a local override is independently
developed from the same proxy input and composited over the global Develop result using that mask's
transformed coverage. Full-resolution export prepares crop/rotation/shear geometry once, renders
the global and local Develop values through the same tiled pipeline, then blends the output using
source-aligned coverage mapped into the final image dimensions. Overlapping local masks composite
in mask-list order. AI Denoise's separate selected-mask option remains an independent input and
does not enable mask-local Develop.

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

The background worker has a bounded 6-entry in-memory result LRU and a persistent cache under `AppPaths.data_dir/cache/ai-preview`. On Windows, this is `%USERPROFILE%\.rawsuite-develop\cache\ai-preview`, alongside settings and session data. Existing entries from the former `%LOCALAPPDATA%\rawsuite\RawSuiteDevelop\cache\ai-preview` location are migrated on launch. Result-cache lookups reuse a cached superset region at the same proxy dimensions; fully covered previews are persisted under a source/pipeline identity and can satisfy later zoomed viewport requests. Partial previews retain an exact-region key. Source-space AI stage and tile caches do not depend on display proxy size, so proxy promotion can reuse inference results. Preview requests use the dimensions of the currently loaded proxy, keeping worker output aligned with the GPU texture. Persistent entries are written atomically on a separate bounded worker, limited to 128 MiB each. The Cache settings tab controls retention and a combined size cap for AI previews, thumbnails, and depth maps (defaults: 30 days and 2 GiB); cleanup runs at startup, daily, and when limits change. Non-AI previews are never written. On full-resolution export, `SigmaGrid` now stores a 32×32-block noise grid instead of a full-frame `sigma_map` and intermediate blur buffers (saving ~720 MB on 60 MP images), and tile packing and final linear-RGB blending are parallelized with Rayon. CPU/GPU inference time still depends on proxy dimensions, viewport area, hardware, and model execution.

## Export Lifecycle

Full-resolution export runs in a background export worker. If AI Denoise is enabled, the worker
runs the pinned model against the decoded source-resolution RGB, converts the result to XYZ, then
passes it through the existing tiled GPU develop/export path before encoding the requested format.
If AI inference fails, export reports the error rather than exporting a non-denoised success-shaped
result.

The AI model itself is tiled, using `SigmaGrid` (compact 32×32 block grid) rather than full-frame
noise-map and blur buffers, though full-frame input, accumulation, and weight buffers are still
allocated for the final blend. CLI export does not currently expose the AI Denoise path.

## Persisted Parameters and Existing Denoise

`DevelopParams.ai_denoise` stores enablement, strength, pinned model ID, and an optional brush-mask
ID independently from `DevelopParams.denoise`. Brush strokes live in persisted `MaskLayer` data;
the existing shader denoiser remains available and retains its behavior. AI settings and mask
edits participate in edit history. Inspector collapse state is stored in `UiState`; it is UI state
rather than an image-processing parameter.

The shared mask foundation supports manual brush masks, point-prompted selections, and semantic
Sky/Subject/Background masks. Mask-local Develop overrides are applied in preview and export.
AI Denoise still uses its separate optional mask selector. Mask combination, instance-level
selection, gradient/range masks, and AI Sharpen integration are not implemented.

## Validation and Known Gaps

Current tests cover sRGB transfer round-tripping, noise-map behavior on a tiny flat image, strength
extrapolation, point-model inference, semantic target grouping, preview crop/paste boundaries,
brush and AI-mask feathering, transformed mask coverage, RGBA mask blending, and viewport-region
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
