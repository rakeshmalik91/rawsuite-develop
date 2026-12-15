# Develop Panel (Right Panel) — RawSuite: Develop

The **Develop** panel on the right side of the workspace (implemented in [inspector.rs](../rawsuite-develop-app/src/app/inspector.rs)) contains all image-editing, masking, crop/transform, export, and inspection controls.

In fullscreen mode (`F11`), the **Develop** panel opens by default as a movable, resizable floating window.

---

## 1. Live Histogram & Metadata Header

- **RGB + Luma Histogram:** 256-bin GPU-computed histogram (`histogram.wgsl`) rendered from the clean developed image (viewport overlays such as focus peaking and clipping alerts do not affect the histogram).
- **Camera & Timing Summary:** Displays camera/lens EXIF summary and decode/GPU render timings.

## 2. Layers (Edit Pipeline)

Located above **Masks**, **Layers** shows the ordered edit pipeline (`EditLayer`):

- **Add Layers:** `+ Develop Layer`, `+ AI Denoise`, `+ AI Sharpen` (`AI Denoise` and `AI Sharpen` always live on their own layers, allowing multiple AI stages in any order).
- **Manage Layers:** Toggle visibility (`enabled`), click to select, reorder (`↑` / `↓`), rename inline via the pencil (`✎` / `✓`) button, or delete (`🗑`).
- **Indicators:** Header shows `• N active`; each row displays its assigned mask summary (`Whole Image`, `<Mask>`, or `<Mask> +N`) synchronized with **Masks** and **AI Denoise** / **AI Sharpen**.
- See [Ordered Edit Pipeline Layers](layers-pipeline.md) for full details.

## 3. Masks

Source-aligned masks bound to the **currently selected layer** in **Layers** (see [Masking & AI Segmentation Guide](masks-guide.md)):

- **AI Semantic Detection:**
  - **Detect Subject** — masks the foreground subject via bundled UPerNet ADE20K.
  - **Detect Sky** — masks sky regions.
  - **Detect Background** — masks background classes.
  - Reports `"No <Target> detected in this image."` and skips creation if no pixels pass detection.
- **Manual, Gradient & Prompted Masks:**
  - **New Brush Mask** — creates a new brush mask and enters paint mode.
  - **AI Select** — turns blue and switches the canvas cursor to a crosshair; click a point or drag a path across an object/region in the viewport to generate a MobileSAM mask (reuses cached encoder embeddings on repeat prompts).
  - **Linear Gradient** / **Radial Gradient** — creates editable gradient masks with draggable canvas handles and Start/End or Feather sliders.
- **Brush Mask Controls (Collapsible):**
  - Shared `Brush size` (with `↺` reset), `Brush feather` `0–300%` (with `↺` reset), `Brush` / `Eraser` mode toggle, and `Paint mask` / `Stop painting` toggle (works on **any** selected mask kind; shows both outer size and inner feather ring on the canvas cursor).
  - Displays a green `● Brush ON` / `● Eraser ON` indicator in the header when collapsed while active.
- **Selection & Combine Controls:**
  - **Unselect All Masks** — unchecks all masks on the selected layer.
  - **Merge Checked** / **Intersect Checked** — combines 2+ checked masks via union (`"A + B"`) or intersection (`"A & B"`) after confirmation.
- **Mask List:**
  - **Checkbox (`enabled` on selected layer):** Toggles whether the mask applies to the selected layer.
  - **Mask Name Button:** Clicking selects a mask and highlights it in **red**; checked masks are highlighted in **green**.
  - **Delete (`🗑`):** Opens a **Delete Mask** confirmation modal (`Enter` to confirm, `Esc` to cancel).
  - **Expanded Mask Controls:** Rename field, `Invert mask`, `Mask Opacity (%)`, `Clear brush strokes` (when strokes exist), and `Feather` slider.
- **Overlay Controls (below Mask List):**
  - **Show Overlays** — toggles mask overlays on the viewport for **checked masks only**.
  - **Outline only** — renders only mask boundary outlines instead of filled translucent overlays.
- **Section Indicators:**
  - Edit section headers (**Presets**, **White Balance**, **Light**, **Color & Tone Mapping**, **Tone Curve**, **Presence & Detail**) display `• Edited` when modified and `• <Mask>` / `• <Mask> +N` when the active Develop layer targets masks.

## 4. Reset

- **Reset All Develop** (when on an unmasked Develop layer): resets `develop`, `crop`, `tone_mapper`, and `layers` to defaults.
- **Reset Active Layer** (when the active Develop layer is masked): resets that layer's `DevelopParams` to neutral defaults.

## 4. Presets

One-click built-in looks (`Neutral Default`, `AgX Punchy Contrast`, `Warm Golden Hour`, `Moody Low-Key`, `Monochrome Classic`) applied to the active target (whole image or checked masks).

## 5. White Balance

- **Temp (K):** `2000–12000 K` (default `5500 K`) + `↺` reset.
- **Tint:** `-150..=+150` (default `0`) + `↺` reset.

## 6. Light

Each slider includes double-click reset and a `↺` reset button. Dragging the number beside a fine-grained slider (Exposure and similar small-range sliders) moves it in `0.01` steps:
- **Exposure (EV):** `-5.0..=+5.0`
- **Contrast:** `-100..=+100`
- **Highlights:** `-100..=+100`
- **Shadows:** `-100..=+100`
- **Whites:** `-100..=+100`
- **Blacks:** `-100..=+100`

## 7. Color & Tone Mapping

- **Saturation:** `-100..=+100` + `↺` reset.
- **Vibrance:** `-100..=+100` + `↺` reset.
- **Tone Mapper:** `AgX`, `Sigmoid`, or `Neutral`.
- **Working Space:** `Linear Rec.2020` or `ACEScg`.

## 8. Presence & Detail

Each slider includes double-click reset and a `↺` reset button:
- **Texture** (`-100..=+100`), **Structure** (`-100..=+100`), **Clarity** (`-100..=+100`), **Dehaze** (`-100..=+100`)
- **Sharpen** (`0..=100`), **Denoise** (`0..=100`)
- **Grain** (`0..=100`), **Vignette** (`-100..=+100`)

## 10. AI Denoise & AI Sharpen

- **Layer-Backed AI Stages:** Enabling or clicking `+ New Layer` creates/targets an `AiDenoise` or `AiSharpen` layer in **Layers** (`• ON` / `• N ON` header indicator).
- **Strength (%):** `0–2000%` for AI Denoise, `0–500%` for AI Sharpen (piecewise slider + `↺` reset).
- **Model Selection & Auto Mode:** Per-layer model selection with **Auto** calibration.
- **Apply to:** `Whole image` or specific masks (synchronized bidirectionally with **Masks** and **Layers**).
- **Preview & Progress:** Runs in the background and shows progress in both the inspector and the global viewport bottom-center progress overlay. DirectML GPU toggles in **Settings → AI Models** are automatically disabled on systems without a hardware GPU, falling back cleanly to CPU.

## 10. Tone Curve

Interactive Catmull-Rom spline editor rendered over a luminance histogram backdrop with under/overexposure clipping indicators (`▼` / `▲`). Click/drag to add or move control points, right-click or double-click a point to remove it, or click **Reset** to restore the linear identity curve.

## 10.5. EXIF / Metadata

- Collapsible **EXIF / Metadata** section directly above **Crop & Rotate** (collapsed by default), displaying camera, lens, exposure, dimensions, focus point, WB coefficients, and all primary EXIF tags.

## 11. Crop & Rotate

- Toggle interactive crop mode (`C` or button, with corner/edge resize handles and top-center orange rotate handle), **⊞ Cage Transform** (interactive visual corner scale, edge shear, and top-handle rotation), **📐 Level** (draw a line along a horizon or vertical edge to level the image), aspect ratio presets (`Free`, `Original`, `1:1`, `4:3`, `3:2`, `16:9`, etc.), and **Constrain crop to image**.
- **Angle °** (`-180°..=+180°` with `↺ -90°` / `↻ +90°` buttons), **Scale X / Scale Y**, and **Shear X / Shear Y** sliders, each with a `↺` reset button, plus **Reset Transform** and **Reset Crop**.

## 12. Export

- Configure **Format** (`JPEG`, `PNG`, `TIFF 16-bit`, `DNG`), **Quality**, **Destination & Naming** (source folder, subfolder, or specific folder with template variables), **AI Upscale 2x (Swin2SR)** (limited to `4096 px` / `12 MP` input; disabled for DNG), and **Batch Export** (`Current Image`, `Selected (N)`, `All Visible`, `Edited`, `Picked`) with overwrite vs `_1`/`_2` suffix conflict handling.
- Export settings are persisted across sessions, and exported files move any replaced target to the OS Trash/Recycle Bin, preserve original EXIF metadata, and apply all whole-image, mask, AI Denoise/Sharpen, and crop/transform edits at full resolution.
