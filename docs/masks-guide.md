# Masking & AI Segmentation Guide — RawSuite: Develop

Masks in **RawSuite: Develop** let you restrict **Develop** adjustments, **AI Denoise**, and **AI Sharpen** layers to specific regions of an image using AI detection or manual brushing.

Source: [rawsuite-develop-core/src/mask.rs](../rawsuite-develop-core/src/mask.rs), [rawsuite-develop-ai/src/segment.rs](../rawsuite-develop-ai/src/segment.rs), [rawsuite-develop-app/src/app/mask_worker.rs](../rawsuite-develop-app/src/app/mask_worker.rs), [rawsuite-develop-app/src/app/inspector.rs](../rawsuite-develop-app/src/app/inspector.rs).

---

## 1. Creating Masks

- **AI Semantic Detection (UPerNet ADE20K):**
  - **Detect Subject:** Segments foreground subjects.
  - **Detect Sky:** Segments sky regions.
  - **Detect Background:** Segments background classes.
- **Point-Prompted `AI Select` (MobileSAM):**
  - Click **AI Select** (button turns blue), then click any object or region in the viewport.
  - `Segmenter` caches the MobileSAM encoder `image_embeddings` per image, so subsequent **AI Select** clicks on the same photo reuse the cached embeddings and run only the fast decoder.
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
- **Collapsed Indicator:** When **Brush Mask Controls** is collapsed while brush/eraser paint mode is active, the header displays a green **`● Brush ON`** or **`● Eraser ON`** indicator.
- **Paint Button & Switch Behavior:**
  - The **Paint mask** button is disabled for non-brush masks.
  - Switching away from a brush mask to a non-brush mask (or unselecting masks) automatically turns off paint mode and resets the button state to **Paint mask**.

---

## 3. Managing, Merging & Deleting Masks

- **Per-Layer Mask Selection:**
  - Checkboxes in the **Masks** list bind to the **currently selected layer** in the **Layers** section (`EditLayer.mask_ids`), allowing different layers (e.g., `Develop`, `AI Denoise`, `AI Sharpen`) to target different masks independently.
  - **Unselect All Masks** clears all checked masks on the selected layer.
- **Merging Masks (`Merge Checked`):**
  - When 2 or more masks are checked on the selected layer, **Merge Checked** combines their rasterized coverage via per-pixel union (`merge_mask_layers`) into a single mask and updates layer references.
- **Per-Mask Controls (Expanded):**
  - Inline mask name field.
  - **Invert mask** checkbox.
  - **Mask Opacity (%)** slider (`0–100%`).
  - **Clear mask strokes** (shown only for brush masks).
  - **Feather** slider (`0–128 px` edge feather for AI/merged masks; brush feather controls for brush masks).
- **Delete Confirmation (`🗑`):**
  - Clicking **Delete** (`🗑`) opens a **Delete Mask** confirmation modal (`Enter` to confirm, `Esc` to cancel) before removing the mask from `doc.masks` and all layers.
- **Viewport Overlays:**
  - **Show Overlays** toggles translucent mask overlays (selected mask in red; checked masks in green).
  - **Outline only** renders only mask boundary contours.

---

## 4. GPU Acceleration & CPU Fallback

- Both semantic segmentation (`UPerNet ADE20K`) and `AI Select` (`MobileSAM`) run on **DirectML GPU** on Windows when a discrete or integrated hardware GPU is detected (`GpuContext::has_hardware_gpu()`), and automatically fall back to **CPU** ONNX Runtime when DirectML is unavailable or when running on a CPU/software adapter (such as Microsoft Basic Render Driver).
- When no hardware GPU is present, the **Use GPU (DirectML) for AI Denoise** and **Use GPU (DirectML) for AI Sharpen** toggles in **Settings → AI Models** are disabled cleanly and all AI pipelines run on CPU.
