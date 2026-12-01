# Subject Detection and Masking Plan — RawSuite: Develop

**Revised:** 2026-12-01
**Status:** Manual brush-mask foundation implemented; AI segmentation remains unselected and deferred
**Scope:** Local, reusable spatial masks for subjects, objects, sky, and future selective editing

## Goal

Build an optional local workflow that can identify useful image regions—such as a subject,
selected object, background, or sky—and turn them into editable masks. The same mask data should
be consumable by AI Denoise, future AI Sharpen, and local Develop adjustments without coupling
segmentation to any one effect.

The first model-agnostic foundation is implemented: persisted source-aligned brush strokes can be
created, added to or subtracted from in the viewport, assigned a configurable feather edge, and
selected as the region for AI Denoise.
Preview and full-resolution export use the same brush-mask rasterizer and blend. AI-based
subject/object/sky detection and mask generation are not currently available. Gradient/range
mask editing, local Develop adjustments, feather/invert/combine operations, and cross-operation
reuse remain future work.

The current AI Denoise integration accepts only an enabled, nonempty Brush mask. Missing,
disabled, empty, or unsupported selections fail visibly rather than falling back to whole-image
processing. Enabled masks with unsupported local-adjustment behavior also block export.

## Can Masks Be Reused for Denoise and Sharpen?

Yes. The reusable part is the **spatial mask**, not the denoising or sharpening result:

```text
source image
  -> optional segmentation / detection
  -> editable mask(s) in source-image coordinates
       -> AI Denoise reads mask + its own strength/behavior
       -> AI Sharpen reads mask + its own strength/behavior
       -> local Develop adjustments read mask + their own parameters
```

Keep detection independent from downstream operations. A segmentation model should produce
class/instance masks; the user may refine, invert, feather, or combine them. Each effect then
chooses how to use a mask—for example, stronger background denoise but restrained subject
denoise, or protecting smooth skies from sharpening—using independent effect controls.

Do not assume one default mask or strength is appropriate for every operation. A sky mask useful
for reducing chroma noise may need a different feather or blend for sharpening. Reuse the mask
source and geometry while keeping effect-specific parameters, preview, and history separate.

## Detection Terminology and Scope

- **Semantic segmentation** labels each pixel by class (for example sky, person, animal,
  vegetation, or building). It is suitable for broad regions but does not separate multiple
  objects of the same class.
- **Instance segmentation** returns a separate pixel mask for each detected object. This can
  support selecting one person, animal, or other object but adds model/runtime and UI complexity.
- **Object detection** returns boxes or points, not accurate pixel masks by itself. It may help
  find a target but requires a segmentation or refinement step before selective image processing.
- **Salient subject detection** may return a foreground/subject mask without a semantic class.
  This may be more practical than promising open-ended object understanding, but must be evaluated
  on the intended photography.
- **Sky detection** is a useful semantic class with difficult boundaries around branches,
  buildings, hair, clouds, reflections, and horizons. It must not be equated with a simple
  top-of-frame region.

Start with a small, explicit set of useful mask types (such as Sky, Subject, and selected
instances) rather than an unbounded “detect anything” claim. Evaluate open-vocabulary or
prompt-driven selection only if the models, licensing, latency, and reliability justify it.

## Proposed Data and Mask Contract

Represent a generated mask as source-image-aligned data, independent of the operation that
consumes it. A useful contract should include:

- Stable mask ID, human-readable label, mask type/class, enabled state, and optional instance ID.
- Source dimensions and orientation mapping, plus a stable segmentation model ID/revision.
- A soft per-pixel coverage/confidence field or equivalent representation; do not reduce
  uncertain boundaries to hard binary edges prematurely.
- Optional edit layers such as add/subtract brush strokes, feathering, inversion, and mask
  combination, stored separately from the original generated result where practical.
- Deterministic coordinate mapping through crop, rotation, scale, and shear so viewport preview
  and full-resolution export use the same mask geometry.

Store enough model and edit metadata to reproduce or preserve a mask. Missing model weights must
not silently regenerate a different mask. Prefer preserving the generated/refined mask data when
its cost is acceptable; otherwise make regeneration requirements and version changes explicit.

## Data, Evaluation, and Failure Handling

Build a permissioned, representative set with ground-truth or carefully reviewed masks. Include:

- Clear and overcast skies, clouds, sunsets, reflections, and complex horizons.
- People, animals, foliage, architecture, vehicles, and multiple overlapping subjects.
- Fine boundaries such as hair, fur, feathers, branches, translucent objects, and motion blur.
- Backlighting, low contrast, shadows, night scenes, high-ISO noise, occlusion, and partial
  visibility.
- RAW and raster inputs only where the chosen model's input contract and quality are validated.

Measure class/instance correctness, boundary quality, leakage, missed regions, temporal/repeated
generation stability where applicable, latency, memory, and full-resolution mask alignment.
Review the effect result as well as the mask overlay: a visually plausible mask can still create
visible denoise or sharpen halos.

Failure must be recoverable. Show model/runtime errors, allow manual masks or disabling the mask,
and never silently apply an empty, stale, or mismatched mask. Low-confidence detection should
invite user review rather than trigger aggressive selective processing.

## Proposed UX

1. Generate a mask on demand from an available local model; show progress and allow cancellation.
2. Display mask overlays and clear labels; let users choose a detected subject/object or class.
3. **Initial slice delivered:** provide manual add/subtract brush painting, a configurable feather
   edge for new strokes, and a viewport overlay. Invert and mask-combination controls remain future
   work.
4. Let the user apply the same mask to denoise, sharpen, or local adjustments while exposing
   independent per-operation settings.
5. Make before/after comparison possible per operation and provide a clear mask-off fallback.
6. Persist masks with the edit document/sidecar and ensure copy/paste, history, and export behavior
   are deterministic.

Do not make AI detection mandatory for ordinary editing. Manual brush, gradient, and range masks
should remain useful if the AI model is unavailable or disabled.

## Architecture and Integration

- Keep segmentation inference in a separate optional AI component, not in `Develop-core`.
- Reuse a common image/mask coordinate contract and cache layer, but do not force denoise,
  sharpening, and segmentation to share one model or runtime implementation.
- Cache generated masks by source identity, source dimensions/orientation, segmentation model
  revision, and generation settings. Include mask edits in downstream render/cache keys.
- Run inference off the UI thread with cancellation, stale-request rejection, explicit errors, and
  bounded memory. Establish whether inference operates on a display proxy and how boundaries are
  restored at full resolution.
- Ensure app preview and CLI/export consume the same persisted masks. If a render path cannot
  honor an enabled mask, fail visibly instead of exporting a misleading result.
- Verify model weight license, provenance, offline operation, platform packaging, CPU fallback,
  and resource use before selecting a model.

## Phases and Exit Criteria

1. **Feasibility:** Compare local semantic segmentation, instance segmentation, and salient-subject
   candidates on the evaluation set. Choose a narrow class/task scope based on actual boundary
   quality, license, latency, and memory.
2. **Mask prototype:** Define persisted mask coordinates and metadata; display generated masks in
   the viewport and test crop/transform/export alignment.
3. **Manual refinement:** Initial add/subtract brush painting, configurable stroke feather,
   visibility, and history are implemented. Invert, combination, and richer mask editing remain
   before relying on automatic masks for pixel-affecting operations.
4. **Operation-neutral API:** Make the same masks available to the renderer without embedding
   denoise/sharpen behavior in the segmentation layer.
5. **First effect integration:** AI Denoise is the initial consumer behind an opt-in mask selector.
   Preview/export parity has plumbing and focused unit coverage; photographic boundary/artifact
   validation remains required before production use or another effect.
6. **Cross-operation reuse and release:** Apply the proven contract to AI Denoise, AI Sharpen, and
   local adjustments independently. Ship only validated mask classes and supported input types.

## Relationship to Other Plans

- [AI Denoise implementation](../ai-denoise-implementation.md) — current global AI Denoise path and
  proposed future subject-aware use.
- [AI Denoise plan](2026-11-27-ai-denoise-plan.md) — sensor-noise, low-light, quality, and release
  roadmap.
- [AI Sharpen plan](2026-11-27-ai-sharpen-plan.md) — blur-type-specific restoration and possible
  future subject/background selectivity.
