# AI Lens Blur — Depth Detail & Edge Quality Improvements

**Target System:** RawSuite: Develop (`rawsuite-develop-ai`, `rawsuite-develop-gpu`, `rawsuite-develop-app`)  
**Context:** Diagnosing haloing and missing high-frequency detail (e.g., peacock feathers, fur, foliage) in the current Depth Anything V2 Small pipeline.

---

## 1. Root Cause Analysis

1. **Guided Filter Radius Is Too Small for ViT Patch Halos**
   - In `rawsuite-develop-ai/src/depth.rs`, the Guided Filter currently uses `r = clamp(max(out_w, out_h) / 256, 3, 6)`, which evaluates to **`r = 4`** at the `1024 px` proxy resolution.
   - Depth Anything V2 uses a `14 × 14` ViT patch size on a `518 × 518` input, meaning a single coarse patch spans **~28 px** when upsampled to `1024 px`.
   - Because `r = 4` only samples a 4-pixel neighborhood, pixels inside the 20–30 px ViT halo cannot see the true foreground/background RGB boundary, allowing the soft halo to pass through untouched.

2. **Square `518 × 518` Input Squashing**
   - Resizing a 3:2 RAW image directly to `518 × 518` compresses the horizontal axis by `1.5×`, discarding horizontal detail on fine structures (such as feather barbs) before inference begins.

3. **Proxy Resolution Bottleneck (`1024 px`)**
   - Generating, filtering, and caching the depth map at `1024 px` means it is bilinearly stretched to `2560 × 1707` in preview and `6958 × 4638` on export, magnifying any remaining softness when zoomed in.

4. **Model Capacity Ceiling (Depth Anything V2 Small)**
   - The Small variant (`24.8M` parameters) prioritizes speed over fine-grained geometric separation, inherently merging thin, separated foreground structures into a single coarse silhouette.

---

## 2. Prioritized Implementation Plan

### Priority 1: Increase Guided Filter Radius (Highest ROI, ~0 ms Overhead)
He et al.'s Guided Filter runs in $O(N)$ time independent of radius `r` when backed by box/integral filters, so increasing `r` will not regress the current `~1.59 s` cold depth budget.

- **File:** `rawsuite-develop-ai/src/depth.rs`
- **Option A (Single-pass):** Change the radius calculation from `max_dim / 256` to:
  ```rust
  let r = (max_dim / 32).clamp(16, 48); // r = 32 at 1024 px
  let eps = 2e-4; // tune between 1e-4 and 5e-4
  ```
- **Option B (Two-pass — best for feathers/hair):**
  1. **Coarse pass:** `r = (max_dim / 32).clamp(16, 48)`, `eps = 1e-3` to collapse the wide ~28 px ViT halo onto the subject silhouette.
  2. **Fine pass:** `r = 4..6`, `eps = 1e-4` to lock onto individual feather strands and micro-edges.

---

### Priority 2: Aspect-Ratio-Preserving, Higher-Resolution Inference
Most `onnx-community` Depth Anything V2 exports support dynamic `H, W` axes as long as both dimensions are multiples of `14`.

- **File:** `rawsuite-develop-ai/src/depth.rs`
- **Change:** Instead of squashing to `518 × 518`, scale the long edge to **`728`** or **`896`** while preserving aspect ratio, rounding both width and height to the nearest multiple of `14` (e.g., `728 × 490` or `896 × 602` for 3:2).
- **Impact:** Immediately recovers horizontal detail and finer feather separation with a modest DirectML inference time increase.

---

### Priority 3: Higher-Resolution Depth Guidance (Preview & Export)
- **Quick win (`depth_worker.rs`):** Bump `proxy_max_edge` from `1024` to `1536` or `2048`. Because the `.rsd` disk cache key already hashes `proxy_max_edge`, existing cache entries will not collide.
- **Export-grade win (`rawsuite-develop-gpu`):** Move the Guided Filter to a lightweight WGSL compute pass that uses the actual developed `Rgba8Unorm` texture (preview or full export resolution) as the guide image. This eliminates bilinear stretching artifacts at 1:1 export zoom (`6958 × 4638`).

---

### Priority 4: Add a Higher-Tier Model to the Inspector Dropdown
The architecture already supports `model_id` in the `.rsd` cache key, sidecar persistence, and the `inspector.rs` dropdown.

- **Recommended additions:**
  - **Depth Anything V2 Base / Large:** Drop-in ONNX upgrade with noticeably better structural fidelity than Small while keeping the same preprocessing/postprocessing pipeline.
  - **Apple Depth Pro (optional "Ultra" tier):** Multi-scale ViT architecture specifically designed for razor-sharp boundaries on hair, fur, feathers, and foliage without halos.

---

## 3. Verification Checklist

- [ ] Recompute depth on `DSC06928.ARW` (peacock) with the updated Guided Filter radius and verify the cyan/green silhouette halo collapses onto the feather edges in `Visualize: Depth` mode.
- [ ] Confirm cold depth generation time remains acceptable (`< 2.5 s` on DirectML).
- [ ] Verify `.rsd` cache invalidation works cleanly when `proxy_max_edge` or `model_id` changes.
- [ ] Inspect 145% viewport zoom and full-resolution export for bokeh bleeding around fine subject boundaries.