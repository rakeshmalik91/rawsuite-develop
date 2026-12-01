# Subject Detection and Masking Plan — RawSuite: Develop

**Revised:** 2026-12-01
**Status:** Manual and prompted masks, semantic Sky/Subject/Background detection, and mask-local Develop controls implemented; photographic quality validation remains
**Scope:** Local, reusable spatial masks for subjects, objects, sky, and future selective editing

## Goal

Build an optional local workflow that can identify useful image regions—such as a subject,
selected object, background, or sky—and turn them into editable masks. The same mask data should
be consumable by AI Denoise, future AI Sharpen, and local Develop adjustments without coupling
segmentation to any one effect.

The reusable mask foundation supports persisted brush/eraser strokes, per-stroke feathering,
generated-mask feathering, inversion, rename, and translucent overlays. MobileSAM provides local
point-prompted selection; bundled UPerNet ADE20K semantic segmentation provides Detect Sky,
Detect Subject, and Detect Background actions. Mask-local Develop adjustments are rendered in
preview and full-resolution export using the same source-aligned mask geometry.

Semantic targets are useful starting selections, not perfect object masks. Sky selects ADE20K's
sky class. Background groups a documented set of scene-surface classes. Subject selects the
remaining semantic classes, so it may include objects or structures that are not the photographer's
intended subject. It does not separate multiple instances of one class. Inspect the overlay and
refine it before relying on the result.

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

The prompt-driven selector chooses a region by clicking it without assigning a semantic class.
The bundled local semantic detector adds only three explicit targets: Sky, Subject, and
Background. Its background grouping includes ADE20K class IDs 0 (wall), 2 (sky), 3 (floor),
4 (tree), 5 (ceiling), 6 (road), 9 (grass), 11 (sidewalk), 13 (earth), 16 (mountain), 21 (water),
26 (sea), 29 (field), 34 (rock), 46 (sand), 52 (path), 54 (runway), 60 (river), 68 (hill),
91 (dirt track), 94 (land), 113 (waterfall), and 128 (lake). Subject is the probability mass of
all other classes. These broad classes are an initial, inspectable heuristic, not a bespoke
photography taxonomy.

UPerNet is a semantic segmentation model: it does not separate multiple people, animals, or other
instances. It takes a fixed 512×512 input, so small details and boundaries may be lost. The
bundled ONNX export is about 327 MB and runs locally through ONNX Runtime. The pinned upstream
Hugging Face model card declares MIT; its revision, checksum, attribution, and the limitations of
the conversion are recorded alongside the asset. Continue to verify model licensing and
redistribution requirements when updating the weights.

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

1. **Implemented:** click a subject/object/region for local MobileSAM point-prompted selection,
   or request semantic Sky, Subject, or Background masks through UPerNet.
2. **Implemented:** show cancellable background inference with stale-request rejection and visible
   errors. Inspect the translucent overlay, rename and enable/disable masks, invert, and refine
   with Brush or Eraser strokes.
3. **Implemented:** configure brush feathering and AI-mask edge feathering; store generated masks
   source-aligned and preserve their model ID. Brush input sampling scales with brush radius and
   retains the final pointer position to reduce unnecessary points without losing the stroke end.
4. **Implemented:** enable mask-local Develop controls. Sliders, presets, and tone-curve edits
   update the selected mask; preview and full-resolution export composite those local renders
   through the transformed mask.
5. **Implemented:** select a mask for AI Denoise independently of mask-local Develop settings.
   Denoise retains its own strength and preview/export behavior.
6. **Future:** mask combination, operation-specific before/after controls, and reuse for AI
   Sharpen require separate design and validation.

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
  and resource use when updating the bundled model. Current inference is local and CPU-based.

## Phases and Exit Criteria

1. **Implemented:** MobileSAM point prompting, persisted generated coverage, overlays, inversion,
   and add/subtract brush refinement.
2. **Implemented:** source-aligned masks with transformed preview/export rasterization, mask-local
   Develop rendering, and an AI Denoise mask input.
3. **Implemented experimentally:** bundled UPerNet ADE20K class masks for Sky, Subject, and
   Background with pinned model provenance and local inference.
4. **Implemented:** shared mask data is independent of denoise/local Develop behavior; each
   consumer keeps its own controls.
5. **Validation remaining:** test semantic boundaries and mask-local output on representative
   photography, including crop/rotation/shear and full-resolution exports. Existing unit tests
   verify class grouping, feathering, crop mapping, brush behavior, and pixel blending; they do not
   establish photographic accuracy.
6. **Future:** evaluate instance segmentation, mask combination, and AI Sharpen reuse only after
   quality, performance, and license review.

## Relationship to Other Plans

- [AI Denoise implementation](../ai-denoise-implementation.md) — current global AI Denoise path and
  proposed future subject-aware use.
- [AI Denoise plan](2026-11-27-ai-denoise-plan.md) — sensor-noise, low-light, quality, and release
  roadmap.
- [AI Sharpen plan](2026-11-27-ai-sharpen-plan.md) — blur-type-specific restoration and possible
  future subject/background selectivity.
