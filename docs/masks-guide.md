# Masking & AI Segmentation Guide — RawSuite: Develop

Masks in **RawSuite: Develop** let you restrict **Develop** adjustments, **AI Denoise**, **AI Sharpen**, and **AI Lens Blur** layers to specific regions of an image using AI detection or manual brushing.

For technical architecture, model checksums, caching, and GPU fallback details, see [AI Mask Implementation](ai-mask-implementation.md).

Source: [rawsuite-develop-core/src/mask.rs](../rawsuite-develop-core/src/mask.rs), [rawsuite-develop-ai/src/segment.rs](../rawsuite-develop-ai/src/segment.rs), [rawsuite-develop-app/src/app/mask_worker.rs](../rawsuite-develop-app/src/app/mask_worker.rs), [rawsuite-develop-app/src/app/inspector.rs](../rawsuite-develop-app/src/app/inspector.rs).

---

## 1. Creating Masks

- **AI Semantic Detection (UPerNet ADE20K):**
  - **Detect Subject:** Segments foreground subjects.
  - **Detect Sky:** Segments sky regions.
  - **Detect Background:** Segments background classes.
- **Point & Path-Prompted `AI Select` (MobileSAM):**
  - Click **AI Select** (button turns blue; cursor switches to crosshair), then click a point or drag a path across any object or region in the viewport (a live cyan path preview is shown while dragging and downsampled to up to 16 prompt points on release).
  - `Segmenter` caches the MobileSAM encoder `image_embeddings` per image, so subsequent **AI Select** prompts on the same photo reuse the cached embeddings and run only the fast decoder.
- **Gradient Masks (`Linear Gradient`, `Radial Gradient`):**
  - **Linear Gradient:** Creates a `MaskKind::LinearGradient` mask with draggable start (green) and end (red) handles on the canvas plus Start/End Y sliders.
  - **Radial Gradient:** Creates a `MaskKind::RadialGradient` mask with draggable center (cyan) and X/Y radius (amber) handles on the canvas plus a Feather slider.
- **Empty Detection Guard:**
  - If an AI detector produces no pixels above the 50% coverage threshold (`coverage >= 128`), no blank `MaskLayer` is created; instead, an error message and toast (`"No <Target> detected in this image."`) are shown.
- **Manual Brush (`New Brush Mask`):**
  - Creates a `MaskKind::Brush` mask, selects it, and enables paint mode (`mask_paint_mode = true`).
  - Creating any non-brush mask (AI detection, AI Select, or Merge) does **not** enable brush paint mode and automatically turns it off if it was active.

---

## 2. Brush Mask Controls & Paint Mode

- **Collapsible Controls (`Brush Mask Controls`):**
  - Contains `Brush size` (with `↺` reset), `Brush feather` (`0–300%`, with `↺` reset), `Brush` / `Eraser` mode selector, and `Paint mask` / `Stop painting` button.
  - Hold `Alt` while dragging to temporarily erase.
  - On the canvas, the brush cursor displays both the outer brush radius and the inner feather boundary ring.
- **Collapsed Indicator:** When **Brush Mask Controls** is collapsed while brush/eraser paint mode is active, the header displays a green **`● Brush ON`** or **`● Eraser ON`** indicator.
- **Paint & Erase Any Mask:**
  - **Paint mask** works on **any** selected mask kind (`Brush`, `AI Selection`, `LinearGradient`, or `RadialGradient`) so you can refine AI or gradient masks with brush and eraser strokes.
  - Unselecting all masks turns off paint mode.

---

## 3. Managing, Merging & Deleting Masks

- **Per-Layer Mask Selection & Highlighting (1 → n):**
  - Checkboxes in the **Masks** list bind to the **currently selected layer** in the **Layers** section (`EditLayer.mask_ids`), allowing different layers (e.g., `Develop`, `AI Denoise`, `AI Sharpen`, `AI Lens Blur`) to target multiple masks independently.
  - Each layer row displays its assigned masks as indented `↳` chips (`+ Mask` / `×`), and downstream inspector sections show `• <Layer Name> · <Mask Name(s)>`.
  - Checked mask name buttons are highlighted in **green**; the currently selected mask for editing is highlighted in **red**.
  - **Unselect All Masks** clears all checked masks on the selected layer.
  - **Duplicate Mask** clones the selected mask in one click.
- **Merging & Intersecting Masks (`Merge Checked`, `Intersect Checked`):**
  - When 2 or more masks are checked on the selected layer, **Merge Checked** (union, `max` coverage, named `"Mask A + Mask B"`) and **Intersect Checked** (intersection, `min` coverage, named `"Mask A & Mask B"`) prompt for confirmation (`Enter` to confirm, `Esc` to cancel) before replacing the checked masks with a single combined rasterized mask and updating layer references.
- **Per-Mask Controls (Expanded):**
  - Inline mask name field.
  - **Invert Mask** toggle button (immediately applies mask inversion to the preview and records `"Invert Mask"` in history).
  - **Mask Opacity (%)** slider (`0–100%`).
  - **Clear brush strokes** (shown whenever the mask has brush/eraser strokes).
  - **Feather** slider (`0–128 px` edge feather for AI/merged/brush masks).
- **Delete Confirmation (`🗑`):**
  - Clicking **Delete** (`🗑`) opens a **Delete Mask** confirmation modal (`Enter` to confirm, `Esc` to cancel) before removing the mask from `doc.masks` and all layers.
- **Viewport Overlays (below the mask list, persisted across launches):**
  - **Show Overlays** toggles translucent mask overlays **for checked masks only** (selected checked mask in red; other checked masks in green).
  - **Outline only** renders only mask boundary contours.

---

## 4. GPU Acceleration & CPU Fallback

- Both semantic segmentation (`UPerNet ADE20K`) and `AI Select` (`MobileSAM`) run on **DirectML GPU** on Windows when a discrete or integrated hardware GPU is detected (`GpuContext::has_hardware_gpu()`), and automatically fall back to **CPU** ONNX Runtime when DirectML is unavailable or when running on a CPU/software adapter (such as Microsoft Basic Render Driver).
- When no hardware GPU is present, the **Use GPU (DirectML) for AI Denoise** and **Use GPU (DirectML) for AI Sharpen** toggles in **Settings → AI Models** are disabled cleanly and all AI pipelines run on CPU.
