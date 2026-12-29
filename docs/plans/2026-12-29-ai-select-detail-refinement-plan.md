# AI Select Detail Refinement Plan — RawSuite: Develop

**Date:** 2026-12-29  
**Status:** In Progress  
**Repo:** `rawsuite-develop`

---

## 1. Problem

On fine-detail subjects such as peacock feather barbs, hair, or foliage, **AI Select** (`MobileSAM`) loses sharp boundary detail because:

1. **Resolution bottleneck**: The encoder downscales the entire image to `1024 × 1024` and the decoder predicts logits on a `256 × 256` grid before upsampling back to `orig_im_size`.
2. **No image-guided edge refinement**: `segment.rs` maps the bilinearly upsampled sigmoid logits directly to `u8` coverage without snapping edges back to the actual RGB image gradients.

---

## 2. Solution (Zero New Models / Zero LFS Overhead)

Two complementary, pure-code improvements inside `rawsuite-develop-ai/src/segment.rs`:

1. **Phase 1 — Plan Doc**: Document design, parameters, guardrails, and test plan.
2. **Phase 2 — Fast RGB-Guided Filter Edge Refinement (`guided_refine_mask`)**:
   - Uses the actual full-resolution proxy image luminance (converted to sRGB-like perceptual range so shadow feathers retain strong edge contrast) as the guidance image `I`, and the upsampled soft mask probability `p` as the filtering input.
   - Runs a linear-time $O(N)$ box-filtered **He et al. Guided Filter** (`radius = clamp(max(w, h) / 256, 3, 10)`, `eps = 1e-3`).
   - Re-maps the refined probability smoothly while preserving solid interiors (`p >= 0.99`) and pure exteriors (`p <= 0.01`), snapping soft transition bands cleanly onto feather/hair edges.
3. **Phase 3 — Automatic 2-Pass Crop-to-ROI MobileSAM**:
   - After Pass 1 (full image), compute the tight bounding box of pixels with coverage `>= 128`.
   - If the bounding box occupies less than `65%` of image area (and is at least `64 × 64` px), expand it by `15%` padding on each side, crop the RGB buffer and transform prompt points into crop coordinates, and run Pass 2 on the zoomed crop.
   - Paste the higher-resolution crop mask back into the full-frame mask (replacing only inside the padded ROI), giving small/medium subjects up to **2–4× more effective resolution** inside MobileSAM's `1024 × 1024` encoder.
   - Guard against cache thrashing: Pass 1 still uses the full-frame encoder embedding cache; Pass 2 runs safely without evicting the cached full-frame embeddings.
4. **Phase 4 — Verification & Commit**:
   - Deterministic unit tests for `guided_refine_mask` (step-edge snapping, flat-image preservation, solid interior/exterior invariance) and ROI bbox calculation (`compute_roi_crop`).
   - Run `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test -p rawsuite-develop-ai`, and commit locally.

---

## 3. Non-Goals (Future Follow-Ups)

- Bundling a larger model (`HQ-SAM`, `SAM 2.1`, or `ViTMatte` alpha matting) — tracked as optional future work if further sub-pixel hair transparency is needed after this upgrade.
- Changing the persisted `MaskLayer` schema or sidecar format (output remains compressed 8-bit `MaskRaster`).

---

## 4. Phased Checklist

- [x] **Phase 1 — Plan Doc**
- [x] **Phase 2 — Guided Filter Edge Refinement** (`rawsuite-develop-ai/src/segment.rs`)
- [x] **Phase 3 — 2-Pass Crop-to-ROI MobileSAM** (`rawsuite-develop-ai/src/segment.rs`)
- [x] **Phase 4 — Tests, Clippy & Commit**
- [x] **Phase 5 — DSC06928.ARW Deep-Dive Upgrade** (`rawsuite-develop-ai/src/segment.rs`):
  - Replaced `max(rgb)` exposure normalization (`1.524` vs `p99.5 = 0.472`) with robust 99.5th-percentile white-point.
  - Replaced single whole-object ROI crop (`~1.0×` zoom on flying birds) with automatic zoomed boundary-tile refinement (up to 10 overlapping tiles, ~2.5× zoom inside `1024 × 1024`, dual decode combining sharp unmasked feather edges with mask-prior interior stability, boundary-cleared negative points, dilated Pass 1 envelope gate, and raised-cosine seam blending).
  - Replaced 1D per-channel `r=16` guided filter (which caused 4× fuzzy halo pixels) with exact He et al. 3×3 RGB color-covariance Guided Filter (`r=2–5, eps=5e-4`).
  - Added fast local color-line alpha matting in the narrow uncertain band (`AI detail >= 35%`) and tiny disconnected-island speck removal (`remove_tiny_islands`).
  - Measured on `DSC06928.ARW` (`2048 × 1365`, release build): fuzzy mid-gray halo pixels reduced from `34,554 → 21,438` (left wing), `30,954 → 14,266` (`-54%`, right wing), and `25,433 → 9,827` (`-61%`, tail); latency `2.8 s` (`0%` single-pass) / `6.3–6.6 s` (`50–85%`, 10 zoomed tiles on DirectML GPU).
