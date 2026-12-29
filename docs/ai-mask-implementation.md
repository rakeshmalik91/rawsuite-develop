# AI Mask Implementation — RawSuite: Develop

**Status:** Implemented (local ONNX Runtime with DirectML GPU / CPU fallback)  
**Last reviewed:** 2026-12-29

This document describes the technical implementation of AI masking in **RawSuite: Develop**, covering both point/path-prompted segmentation (`AI Select` via MobileSAM) and semantic region detection (`Detect Subject` / `Detect Sky` / `Detect Background` via UPerNet ADE20K). For user-facing workflows, see the [Masks Guide](masks-guide.md). For AI denoise/sharpen details, see [AI Denoise Implementation](ai-denoise-implementation.md). For asset tracking and LFS rules, see [Managing Large Model Assets with Git LFS](model-assets-and-git-lfs.md).

---

## 1. Architecture & Crate Ownership

| Crate / File | Responsibility |
|---|---|
| `rawsuite-develop-core/src/mask.rs` | Pure `MaskLayer` schema, compressed 8-bit `MaskRaster`, brush/gradient/AI rasterization, edge feathering, invert, merge/intersect, and `output_uv_to_source_uv` geometry mapping. |
| `rawsuite-develop-ai/src/segment.rs` | ONNX model loading with SHA-256 verification, DirectML/CPU execution provider setup, MobileSAM encoder embedding cache, and UPerNet ADE20K semantic probability mapping. |
| `rawsuite-develop-app/src/app/mask_worker.rs` | Dedicated background worker thread (`rawsuite-develop-mask-segmentation`) with generation-based cancellation so inference never blocks the UI thread. |
| `rawsuite-develop-app/src/app/mod.rs` | Per-layer `mask_tex_cache` (`R8Unorm` GPU textures), reusable ping-pong scratch textures, and `mask_composite` pass for `Develop` and `AI Lens Blur` layers. |
| `rawsuite-develop-app/src/app/inspector.rs` | **Masks** panel UI, per-layer **1 → n** mask chip mapping, `Duplicate Mask`, `Merge Checked` / `Intersect Checked`, `Invert Mask` toggle button, persisted `Show Overlays` / `Outline only`, and brush/feather controls. |
| `rawsuite-develop-app/src/app/viewport.rs` | Live cyan path preview during `AI Select` drag, brush/eraser stroke input, and cached 512 px translucent overlay rendering. |

---

## 2. Bundled Models, Checksums & Licenses

All models live under `rawsuite-develop-app/resources/ai/`, are tracked by **Git LFS**, and are verified by SHA-256 before session creation. No runtime downloads occur.

| Feature | Model ID (Pinned) | File(s) | SHA-256 | License |
|---|---|---|---|---|
| **AI Select** (Point / Path) | `MobileSAM-TinyViT@f706ad9c4eb7f219c00d9050e46328518ffb65d2` | `mobile-sam-encoder.onnx`, `mobile-sam-decoder.onnx` | Encoder: `8c1494f7dc70b61b15bc7ab8e4291804d47294d881da137b099b04c1776535dd`<br>Decoder: `23c11087a0c1930d863ba37fdf0f2b0080f5a94269191f679ffd16b8415f0a38` | Apache-2.0 (`MOBILE-SAM-LICENSE.txt`) |
| **Detect Subject / Sky / Background** | `openmmlab/upernet-swin-small@bbf0728d41ee1595c6add925c233c5780a26c126` | `upernet-ade20k-swin-small.onnx` | `e712007be96da4d47feaefbb83041d7dcb7c760ac4f33cd3514b6c1eccf012eb` | MIT (`UPERNET-ADE20K-LICENSE.txt`, `UPERNET-ADE20K-NOTICE.txt`) |

---

## 3. Inference Pipelines

### 3.1 Point & Path-Prompted Segmentation (`MobileSAM`)
1. The user clicks **AI Select** and either clicks a single point or drags a path across the target region (the dragged path is downsampled to at most 16 normalized source-UV prompt points on release).
2. `mask_worker.rs` builds a `2048 px` linear proxy RGB buffer (`raw.build_linear_proxy_rgb(2048)`) and calls `segment_points_linear_rgb_with_detail(..., sensitivity, ...)`.
3. **Robust exposure normalization**: Linear RGB is normalized using the `99.5th` percentile white-point (`compute_exposure_white_point`, clamped to `[0.05, 16.0]`) instead of raw `max`, preventing isolated specular highlights from underexposing dark feathers or shadows.
4. **Pass 1 (full-frame)**: Input is resized to fit within `1024 × 1024` preserving aspect ratio and passed through the **TinyViT encoder**. The encoder output (`image_embeddings`) is cached in memory keyed by a strided `(rgb_fingerprint, width, height)` so repeated **AI Select** prompts on the same photo skip Pass 1 encoding.
5. **Pass 2 (zoomed boundary-tile refinement, when `AI detail > 15%`)**:
   - Plans up to `10` overlapping boundary tiles (`~31%` of the frame short edge, clamped to `320–480 px`, giving `2–5×` higher effective resolution inside MobileSAM's `1024 × 1024` encoder; small subjects use a single padded ROI crop).
   - Samples stratified positive points (`label = 1`, always retaining user prompts in the tile) and boundary-cleared negative points (`label = 0`, kept clear of Pass 1 foreground by a dilated box margin so thin wingtips are never tagged negative).
   - Runs MobileSAM twice per tile on the same cached tile embeddings: once with `has_mask_input = 0` for razor-sharp feather separation, and once with Pass 1's cropped `mask_input` prior to stabilize solid interiors, gating stray background objects outside the dilated Pass 1 envelope and blending overlapping tiles with a raised-cosine window.
6. **Edge refinement & cleanup**:
   - Exact He et al. **3×3 RGB color-covariance Guided Filter** (`r = clamp(max(w, h) / 512, 2, 5)`, `eps = 5e-4`) eliminates decoder stride checkerboard artifacts while preserving chromatic feather gaps.
   - When `AI detail >= 35%`, a **fast local color-line alpha matte** refines the narrow uncertain band (`0.02 < p < 0.98`) to recover hair-thin wisps and semi-transparent wingtips.
   - Disconnected tiny specks (`< 0.5%` of the largest component) are dropped (`remove_tiny_islands`).
   - Output is stored in `MaskLayer.segmentation` as a compressed 8-bit `MaskRaster` (default feather `0.0`).

### 3.2 Semantic Segmentation (`UPerNet ADE20K`)
1. Clicking **Detect Sky**, **Detect Subject**, or **Detect Background** submits `Request::SegmentSemantic` to `mask_worker.rs`.
2. Input is resized to fixed `512 × 512` and normalized for Swin-Small UPerNet.
3. The model outputs `150` class logits at `128 × 128`:
   - **Sky**: class `2`.
   - **Background**: grouped class IDs `[0, 2, 3, 4, 5, 6, 9, 11, 13, 16, 21, 26, 29, 34, 46, 52, 54, 60, 68, 91, 94, 113, 128]` (wall, sky, floor, tree, ceiling, road, grass, sidewalk, earth, mountain, water, sea, field, rock, sand, path, runway, river, hill, dirt track, land, waterfall, lake).
   - **Subject**: probability mass of all remaining classes.
4. Soft halos are suppressed via `semantic_probability_to_coverage` and resized to proxy resolution.
5. **Empty detection guard**: If no pixel exceeds the 50% coverage threshold (`coverage >= 128`), no blank mask is added and an explicit error toast (`"No <Target> detected in this image."`) is shown.

---

## 4. DirectML GPU Acceleration & Fallback

- Both pipelines use `create_ort_session_with_ep(..., allow_directml)` where `allow_directml` comes from `GpuContext::has_hardware_gpu()`.
- On Windows with a discrete or integrated hardware GPU, inference runs on DirectML; on software adapters (e.g., Microsoft Basic Render Driver) or when DirectML fails to initialize, ONNX Runtime falls back cleanly to CPU.

---

## 5. Mask Representation, Refinement & Layer Integration

- **Source-aligned storage**: All mask data (compressed segmentation raster, linear/radial gradient params, and brush/eraser strokes) is persisted in normalized source-image coordinates (`0.0..=1.0`), ensuring crop/rotate/scale/shear consistency between interactive preview and full-resolution export.
- **Refinement**: Any mask kind (`Brush`, `AiSelection`, `LinearGradient`, `RadialGradient`) can be refined with **Brush** / **Eraser** strokes (`0–300%` feather), **Edge Feather** (`0–128 px`), **Mask Opacity** (`0–100%`), **Invert Mask** toggle button (applied immediately to preview and recorded in history), and **Duplicate Mask**.
- **Boolean operations**: Selecting 2+ checked masks enables **Merge Checked** (`max` union) and **Intersect Checked** (`min` intersection) with confirmation dialogs.
- **1 → n Layer-to-Mask Mapping**: Every `EditLayer` (`Develop`, `AI Denoise`, `AI Sharpen`, `AI Lens Blur`) maintains its own `mask_ids` and per-mask `mask_opacities`. Assigned masks appear as editable chips under each layer in the **Layers** panel, and downstream sections display `• <Layer Name> · <Mask Name(s)>`.

---

## 6. Performance & Caching

- **GPU texture cache (`LoadedImageState::mask_tex_cache`)**: Each layer's combined `R8Unorm` mask coverage texture is keyed by a hash of the contributing masks' revisions, opacities, proxy dimensions, and crop transform. Dragging Develop or AI Lens Blur sliders performs **zero** CPU mask rasterization or texture uploads.
- **Overlay cache (`mask_raster_cache`)**: Viewport overlays are rasterized at a 512 px long edge and cached by `(mask_revision, width, height)`. Intermediate drag revisions during an active brush stroke (`mask_stroke_active == true`) bypass cache insertion so a stroke cannot hit the 64-entry cap and evict other masks' cached rasters.
- **Retention**: `mask_tex_cache.retain(...)` runs **after** both the `Develop` layer loop and the `AI Lens Blur` layer pass so both pipelines reuse and retain their cached mask textures.
- **Full-resolution export**: `export_ops.rs` rasterizes masks identically at export output resolution and blends via `apply_masked_rgba8` / `apply_masked_rgb`.

---

## 7. Persistence

- Mask geometry, compressed segmentation rasters, brush strokes, feather, opacity, and invert flags persist in `.rawsuite-develop.json` sidecars.
- Global overlay preferences (`mask_overlay_visible`, `mask_overlay_outline_only`) persist in `UiState`.
