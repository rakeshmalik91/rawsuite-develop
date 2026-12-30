# Plan: Evaluating Alternative Models for AI Selection & Semantic Masking

## Goal

Evaluate newer/stronger local ONNX models for:
1. **Point / path-prompted AI Selection** (currently `MobileSAM-TinyViT`)
2. **Automatic Subject / Sky / Background Detection** (currently `UPerNet ADE20K Swin-Small`)

Primary quality targets:
- **Fine edge fidelity**: bird wing/tail feathers, hair, fur, grass, and thin branches (e.g. `DSC06928.ARW`).
- **Low halo / clean background separation** without aggressive post-processing erosion.
- **Commercial-friendly licensing** preferred (Apache-2.0 / MIT), with any non-commercial models explicitly labeled `(Non-Commercial)` in the UI dropdown and gated behind `release-config.yml`.
- **DirectML GPU compatibility** on Windows (CPU fallback where needed).

---

## Current Baseline

| Role | Current Model | Files & Size | License | Known Strengths / Weaknesses |
| :--- | :--- | :--- | :--- | :--- |
| **AI Select** (point/path prompt) | `MobileSAM` (`TinyViT` encoder + decoder) | `mobile-sam-encoder.onnx` + `mobile-sam-decoder.onnx` (~42.6 MB) | Apache-2.0 | Very fast & small; struggles with thin wing feathers, translucent edges, and low-contrast subject/background boundaries. |
| **Semantic Detect** (Subject / Sky / Background) | `UPerNet ADE20K Swin-Small` (512×512) | `upernet-ade20k-swin-small.onnx` (~312.2 MB) | MIT | Good general scene parsing across 150 classes; coarse 512×512 resolution produces blocky edges and occasional subject holes/halos. |

---

## Candidate Models to Evaluate

### A. Promptable AI Selection (replacing / supplementing `MobileSAM`)

| Model | Est. Size (ONNX) | License | Commercial-Friendly? | Why Try It | Risks / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SAM 2.1 Tiny / Small** (image encoder + prompt/mask decoder) | ~150–185 MB (FP16) | Apache-2.0 | Yes | Major leap in boundary sharpness and thin-structure recall over SAM 1 / MobileSAM; supports point + negative point + mask refinement naturally. | Multi-input decoder graph; verify dynamic shapes & attention ops on DirectML. |
| **SAM 2.1 Base+** | ~320 MB (FP16) | Apache-2.0 | Yes | Stronger global context + fine feather/hair edges than Tiny/Small. | Larger footprint (~320 MB); likely optional (`false` by default) in `release-config.yml`. |
| **EdgeSAM** | ~40 MB (FP16) | NTU S-Lab License (non-commercial) | No | Faster & sharper than MobileSAM at similar size. | Non-commercial license — mark `(Non-Commercial)` in UI if tested. |
| **EfficientViT-SAM (L0 / L1)** | ~130–200 MB (FP16) | Apache-2.0 | Yes | Better edge detail than MobileSAM while staying fast on CPU & GPU. | Verify ONNX export op compatibility with ORT 1.24 + DirectML. |
| **HQ-SAM (ViT-B / Light)** | ~360 MB (FP16) | Apache-2.0 | Yes | Explicitly trained for **High-Quality fine structures** (hair, feathers, mesh, twigs). | Higher latency on CPU; best candidate for `detail`-focused promptable masking. |

### B. Automatic Subject / Sky / Background Detection (replacing / supplementing `UPerNet ADE20K`)

| Model | Est. Size (ONNX) | License | Commercial-Friendly? | Why Try It | Risks / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **BiRefNet (General / Lite / HR)** | ~90–440 MB (FP16) | MIT | Yes | State-of-the-art **salient object / subject matting** (1024×1024); dramatically sharper on feathers, fur, and hair than 512×512 semantic segmentation. | Subject/Background only (no Sky class — keep a semantic model or Sky detector for `Detect Sky`). |
| **IS-Net / DIS (Dense Image Segmentation)** | ~175 MB (FP16) | Apache-2.0 | Yes | Designed specifically for high-resolution dichotomous foreground/background cutout with fine edges. | Subject/Background only (no Sky class). |
| **RMBG-1.4 / RMBG-2.0** | ~175–440 MB | BRIA (RMBG-1.4: non-commercial; RMBG-2.0: CC-BY-NC-4.0) | No | Very clean wildlife/portrait cutouts. | Non-commercial license — avoid shipping enabled by default; evaluate only if MIT/Apache alternatives fall short. |
| **SegFormer-B2 / B3 ADE20K** | ~110–190 MB (FP16) | MIT / NVIDIA Source | Check checkpoint license | Cleaner boundaries than UPerNet Swin-Small for multi-class **Sky / Subject / Background**. | Verify exact Hugging Face checkpoint license before bundling. |
| **OneFormer / Mask2Former** | ~200–400 MB | MIT / Apache-2.0 | Yes | Superior panoptic/semantic masks, especially separating sky through branches. | Complex post-processing and higher DirectML op risk. |

### C. Recommended First Shortlist

1. **AI Selection**: **SAM 2.1 Tiny (FP16)** (Apache-2.0) and **HQ-SAM Light** (Apache-2.0)
2. **Subject / Background**: **BiRefNet-Lite / BiRefNet-General** (MIT)
3. **Sky Detection**: Keep **UPerNet ADE20K** initially (or pair with **SegFormer-B2 ADE20K**), since BiRefNet/IS-Net are foreground/background matte models without a Sky class.

---

## Implementation Plan

### Phase 1 — Model Abstraction & Registry
- Add `AiSelectModelKind` and `SemanticMaskModelKind` enums in `rawsuite-develop-ai/src/segment.rs` mirroring `DepthModelKind` (filename, pinned SHA-256, label, commercial-friendly flag, input size, EP preference).
- Keep existing `MobileSAM` and `UPerNet ADE20K` as defaults until benchmarks justify switching.
- Cache model availability via `AiModelAvailability` in `rawsuite-develop-app/src/app/ai_worker.rs` so missing models are omitted gracefully from dropdowns.

### Phase 2 — UI Model Selection & License Compliance
- Add `Model:` dropdowns in the **Masks** section (for **AI Select** and **Detect Subject/Sky/Background**), matching **AI Denoise**, **AI Sharpen**, and **AI Lens Blur**:
  - **No auto mode** — users explicitly pick the model from the dropdown (do not add an `Auto` option or `Auto` button).
  - Omit models not bundled on disk gracefully via `AiModelAvailability`.
  - Append **`(Non-Commercial)`** to any non-commercial model label and show exact license hover tooltips.
  - Persist selection in `AppSettings` (or sidecar `segmentation_model_id` for per-mask reproducibility).
- Add each evaluated model to `release-config.yml` and `scripts/release_config.py` (defaulting experimental or oversized models to `false` to stay under GitHub Releases' 2 GiB per-file limit).
- Attach upstream license/notice files in `rawsuite-develop-app/resources/ai/` and update the inventory table in `.agents/AGENTS.md`.

### Phase 3 — DirectML Validation & Post-Processing
- Verify each ONNX model on **DirectML GPU** and **CPU EP fallback** (documenting any dynamic-shape / Reshape ops that require CPU EP, as done for `DA3 Base`).
- Evaluate whether existing **guided-filter color edge refinement** still helps or should be softened for native matte models like **BiRefNet** / **SAM 2.1**.
- Keep alpha-matte outputs soft where appropriate (0–255 continuous alpha) instead of hard-thresholding fine feathers/hair.

### Phase 4 — Evaluation & Decision Matrix
Test on a fixed corpus covering hard masking cases:
- **`DSC06928.ARW`** (peacock wing/tail feathers against busy brown foliage — fine edges + low contrast)
- **`DSC03465.ARW`** (bird against noisy ISO 64000 background — noise robustness)
- Landscape with **tree branches against sky** (`Detect Sky`)
- High-contrast portrait / wildlife closeup

Record for each model:
1. Cold load time + warm inference time (DirectML vs CPU)
2. Peak VRAM / RAM delta
3. Binary / package size delta (MB)
4. Qualitative edge score (feathers/hair, background leakage, holes, halo)
5. License status (commercial-friendly vs non-commercial)

### Phase 5 — Final Selection & Rollout
- Promote the best **commercial-friendly** winner(s) as default in `release-config.yml` and app defaults.
- Update `docs/ai-mask-implementation.md`, `docs/masks-guide.md`, and `README.md`.
- Run `git lfs prune` after replacing any superseded LFS model assets.
