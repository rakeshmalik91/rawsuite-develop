# Develop Panel (Right Panel) — RawSuite: Develop

The **Develop** panel on the right side of the workspace (implemented in [inspector.rs](../rawsuite-develop-app/src/app/inspector.rs)) contains all image-editing, masking, crop/transform, export, and inspection controls.

In fullscreen mode (`F11`), the **Develop** panel opens by default as a movable, resizable floating window.

---

## 1. Live Histogram & Metadata Header

- **RGB + Luma Histogram:** 256-bin GPU-computed histogram (`histogram.wgsl`) rendered from the clean developed image (viewport overlays such as focus peaking and clipping alerts do not affect the histogram).
- **Camera & Timing Summary:** Displays camera/lens EXIF summary and decode/GPU render timings.

## 2. Masks

Source-aligned local adjustment masks that combine **additively** with whole-image Develop edits:

- **AI Semantic Detection:**
  - **Detect Subject** — masks the foreground subject via bundled UPerNet ADE20K.
  - **Detect Sky** — masks sky regions.
  - **Detect Background** — masks background classes.
- **Manual & Point-Prompted Masks:**
  - **New Brush Mask** — creates a new brush mask and enters paint mode.
  - **AI Select** — turns blue when active; click any object/region in the viewport to generate a MobileSAM mask (auto-exits AI Select mode upon completion).
- **Brush Mask Controls (Collapsible):**
  - Shared `Brush size` (with `↺` reset), `Brush feather` `0–300%` (with `↺` reset), `Brush` / `Eraser` mode toggle, and `Paint mask` / `Stop painting` toggle.
- **Overlay & Selection Controls:**
  - **Show Overlays** — toggles mask overlays on the viewport.
  - **Outline only** — renders only mask boundary outlines instead of filled translucent overlays.
  - **Unselect All Masks** — unchecks all masks and clears selection so Develop edits apply to the whole image.
- **Mask List:**
  - **Checkbox (`enabled`):** Checked masks receive all Develop edits and display in **green** on the viewport overlay.
  - **Mask Name Button:** Clicking selects a mask and highlights it in **red** (both the button and its viewport overlay).
  - **Delete (`🗑`):** Removes the mask immediately.
  - **Expanded Mask Controls:** Rename field, `Invert mask`, `Clear mask strokes/AI`, and `AI edge feather (px at mask size)` (`0–128 px` with `↺` reset).
- **Multi-Mask & Additive Editing Rules:**
  - When **no masks are checked**, Develop sliders, presets, and the tone curve edit the **whole image** (`EditDocument.develop`).
  - When **1 or more masks are checked**, Develop edits apply to **all checked masks only** (`MaskLayer.develop_override`), and are **additive** to whole-image edits (e.g., whole image `+1.0 EV` + mask `+0.5 EV` = `+1.5 EV` effective inside the mask).
  - If **2 or more checked masks have different values** for a setting, that slider (or tone curve) is **disabled** until the conflict is resolved.

## 3. Reset

- **Reset All Develop** (when no masks are checked): resets `develop`, `crop`, and `tone_mapper` to defaults.
- **Reset Checked Masks** (when 1+ masks are checked): resets `develop_override` on all checked masks to neutral defaults.

## 4. Presets

One-click built-in looks (`Neutral Default`, `AgX Punchy Contrast`, `Warm Golden Hour`, `Moody Low-Key`, `Monochrome Classic`) applied to the active target (whole image or checked masks).

## 5. White Balance

- **Temp (K):** `2000–12000 K` (default `5500 K`) + `↺` reset.
- **Tint:** `-150..=+150` (default `0`) + `↺` reset.

## 6. Light

Each slider includes double-click reset and a `↺` reset button:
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

## 9. AI Denoise

- **Enable AI Denoise:** Opt-in local CPU inference (`IvmeLabs/Ivme-Denoise-v1`) for RAW files (disabled by default; raster images unsupported).
- **Strength (%):** `0–200%` (default `100%`) + `↺` reset.
- **Apply to:** `Whole image` or a specific brush/AI mask.
- **Generate Preview / Cancel:** Runs background inference for the visible viewport region.

## 10. Tone Curve

Interactive Catmull-Rom spline editor rendered over a luminance histogram backdrop with under/overexposure clipping indicators (`▼` / `▲`). Click/drag to add or move control points, right-click or double-click a point to remove it, or click **Reset** to restore the linear identity curve.

## 11. Crop & Rotate

- Toggle interactive crop mode (`C` or button), aspect ratio presets (`Free`, `Original`, `1:1`, `4:3`, `3:2`, `16:9`, etc.), and **Constrain crop to image**.
- **Straighten (°)** (`-45°..=+45°`), **Scale X / Scale Y**, and **Shear X / Shear Y** sliders, each with a `↺` reset button, plus **Reset Crop**.

## 12. Export

- Configure **Format** (`JPEG`, `PNG`, `TIFF 16-bit`), **Quality**, **Output Folder** (same folder or custom), and **Filename Suffix**.
- Export settings are persisted across sessions, and exported files preserve original EXIF metadata and apply all whole-image, mask, AI Denoise, and crop/transform edits at full resolution.
