# User Guide — RawSuite: Develop

**RawSuite: Develop** is a non-destructive, scene-referred RAW and raster photo editor powered by `wgpu` GPU compute shaders and local ONNX Runtime AI models (DirectML GPU with automatic CPU fallback).

For deeper technical references, see:
- [Desktop UI & Keyboard Shortcuts](desktop-ui.md)
- [Develop Panel Reference](develop-panel.md)
- [Ordered Edit Pipeline Layers](layers-pipeline.md)
- [Masking & AI Segmentation Guide](masks-guide.md)
- [AI Models Guide](benchmarks/2026-12-07-ai-models-benchmark.md)

---

## 1. Workspace Overview

- **Top Tab Strip & Toolbar:** Open multiple folder tabs, open files/folders or `Demo HDR`, filter the filmstrip (`All`, `✓ Picked`, `★ 1+`), switch between `Develop` and `Before / After [\]`, toggle `Fit`/`1:1 [Z]`, `Clip [J]` overlay, `Backdrop` tone, `Save Sidecar [Ctrl+S]`, and quick export buttons.
- **Left Utility Drawer:** Browse **Folders**, apply one-click **Presets**, **Copy / Paste** develop settings across photos, save/restore **Snapshots**, and step through **History** (`Ctrl+Z` / `Ctrl+Y`).
- **Center Viewport:** Live GPU-rendered preview with scroll-wheel/pinch zoom, drag/middle-mouse pan, collapsible bottom-right zoom **minimap** (`▾` / `<zoom>% ▴`), and a bottom-center progress overlay during exports, AI previews, and mask segmentation.
- **Right Develop Panel:** Histogram, camera/EXIF timing summary, pick/star ratings, **Crop & Rotate**, **Layers**, **Masks**, **Presets**, **White Balance**, **Light**, **Color & Tone Mapping**, **Tone Curve**, **AI Denoise**, **AI Sharpen**, **Presence & Detail**, and **Export**.
- **Bottom Filmstrip:** Scrollable thumbnails showing filename, pick badge (`✓` / `✕` / `○`), star rating (`N★`), and edited indicator (`●`).
- **Fullscreen Mode (`F11`):** Expands the viewport to full screen with a collapsible, movable **Controls** bar and floating movable **Folders**, **Inspector**, **Filmstrip**, and **Workspaces** windows (`Esc` to exit). Floating panel opacity defaults to 50% and is configurable in **Settings → General** (with dedicated **Settings → File Associations** and **Settings → Updates** tabs).

---

## 2. Culling, Ratings & File Management

- **Pick Flags:** `P` = Picked (`✓`), `X` = Rejected (`✕`), `U` = Unmarked (`○`).
- **Star Ratings:** Press `1`–`5` to rate, `0` to clear.
- **Trash:** Press `Delete` or `Backspace` to move the current photo (and its sidecars) to the Recycle Bin after confirmation.
- **System Tray:** Minimizing hides the app to the system tray; click the tray icon to restore.

---

## 3. Working with Ordered Edit Layers

The **Layers** section (above **Masks**) shows your non-destructive edit pipeline in execution order:

- **Base & Adjustment Layers (`+ Develop Layer`):** Combine whole-image color/tone adjustments or restrict a Develop layer to specific masks.
- **AI Denoise & AI Sharpen Layers (`+ AI Denoise`, `+ AI Sharpen`):** AI Denoise and AI Sharpen always live on their own layers, allowing you to stack multiple AI stages (e.g., denoise background then sharpen subject) and control their execution order.
- **Layer Controls:**
  - **Checkbox:** Enable or disable a layer.
  - **Click Name:** Select a layer to inspect or edit its masks/parameters. Editing a Develop slider while an AI layer is selected automatically switches selection to the target Develop layer.
  - **`↑` / `↓`:** Reorder layers in the pipeline.
  - **`✎` (Pencil):** Rename a layer inline (`Enter` / `Esc` / `✓` to finish).
  - **`🗑`:** Delete a layer (at least one layer is always retained).

---

## 4. Masking & AI Segmentation

The **Masks** section manages masks and binds checkboxes to the **currently selected layer**:

- **AI Semantic Masks:**
  - **Detect Subject**, **Detect Sky**, and **Detect Background** automatically segment the image. If nothing is detected, no empty mask is created and an error message is shown.
- **Point-Prompted `AI Select`:**
  - Click **AI Select** and click an object in the viewport. Repeat clicks on the same photo reuse cached encoder embeddings for fast selection.
- **Brush Masks (`New Brush Mask`):**
  - Open **Brush Mask Controls** to set `Brush size`, `Brush feather` (`0–300%`), and `Brush` / `Eraser` mode, then click **Paint mask** (disabled for non-brush masks; hold `Alt` while dragging to erase temporarily).
  - When **Brush Mask Controls** is collapsed while active, the header shows **`● Brush ON`** or **`● Eraser ON`**.
- **Combining, Feathering & Deleting Masks:**
  - **Merge Checked:** Combines 2+ checked masks on the selected layer into a single mask.
  - **Expanded Mask Controls:** Rename mask, **Invert mask**, **Mask Opacity (%)**, **Clear mask strokes** (brush masks only), and **Feather** (`0–128 px` edge feather for AI/merged masks).
  - **Delete (`🗑`):** Opens a confirmation dialog (`Enter` to confirm, `Esc` to cancel).

---

## 5. AI Denoise & AI Sharpen

- Expand **AI Denoise** or **AI Sharpen**, enable the layer (or click **Auto** for camera/ISO-calibrated defaults, or **`+ New Layer`** to stack another stage), select a model, and adjust **Strength (%)**.
- Use **Apply to** checkboxes inside the section (or checkboxes in **Masks**) to target specific masks or the whole image.
- **GPU & CPU Fallback:** On Windows, AI models use **DirectML GPU** when a hardware GPU is detected. On systems without a hardware GPU, the app falls back to **CPU** automatically and disables the GPU toggles in **Settings → AI Models**.

---

## 6. Sidecars, History & Export

- **Persistence:** `.rawsuite-develop.json` stores full layer, mask, crop, and history state; `.xmp` sidecars interoperate with **RawSuite: Pick** and standard photo workflows.
- **Export:** Supports **JPEG**, **PNG**, **16-bit TIFF**, and **16-bit Linear DNG** with EXIF/XMP metadata preservation, full-resolution tiled GPU rendering, and queued batch export.
