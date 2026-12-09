# Quick Start User Guide — RawSuite: Develop

Get started editing RAW and raster photos in **RawSuite: Develop** in a few minutes.

---

## 1. Launch & Open Photos

- **Launch** `rawsuite-develop.exe` (or run `cargo run --release -p rawsuite-develop-app`).
- Open images from the top bar:
  - **Open File...** to edit a single RAW, JPEG, PNG, or TIFF image.
  - **Open Folder...** to browse a shoot in the left **Folders** tree and bottom **Filmstrip**.
  - **Demo HDR** to load a built-in synthetic HDR frame without external files.
- Use the **← / →** arrow keys or click filmstrip thumbnails to switch photos.

---

## 2. Basic Global Edits

In the right-hand **Develop** panel:

1. **White Balance:** Adjust **Temp (K)** (`2000–12000 K`) and **Tint** (`-150..+150`).
2. **Light:** Tune **Exposure (EV)**, **Contrast**, **Highlights**, **Shadows**, **Whites**, and **Blacks**.
3. **Color & Tone Mapping:** Set **Saturation**, **Vibrance**, **Tone Mapper** (`AgX`, `Sigmoid`, `Neutral`), and **Working Space** (`Linear Rec.2020`, `ACEScg`).
4. **Presence & Detail:** Fine-tune **Texture**, **Structure**, **Clarity**, **Dehaze**, **Sharpen**, **Denoise**, **Grain**, **Color Grain**, and **Vignette**.
5. **Double-click any slider** or click its **`↺`** button to reset it to default.

---

## 3. Crop, Rotate & Compare

- Press **`C`** (or open **Crop & Rotate**) to crop or straighten (`-45°..+45°`), choose an aspect ratio (`Free`, `Original`, `1:1`, `4:3`, `3:2`, `16:9`, etc.), and drag crop handles.
- Press **`\`** to toggle **Before / After** split-screen comparison.
- Press **`Z`** or double-click the image to toggle **Fit** / **1:1** zoom. When zoomed in, drag the bottom-right **minimap** to pan, or click **`▾`** to collapse it into a compact pill.

---

## 4. Masks & Layers (Local & AI Edits)

- **Create a Mask** in **Masks**:
  - Click **Detect Subject**, **Detect Sky**, or **Detect Background** for automatic semantic segmentation.
  - Click **AI Select**, then click an object in the image for point-prompted MobileSAM segmentation.
  - Click **New Brush Mask** to paint manually (hold `Alt` while dragging to erase).
- **Use Layers** (above **Masks**):
  - Click **`+ Develop Layer`** to add a masked or whole-image Develop layer, check its target mask(s) in **Masks**, and adjust sliders.
  - Click **`+ AI Denoise`** or **`+ AI Sharpen`** (or enable them in their sections) to add AI restoration layers; reorder layers with **`↑` / `↓`**, toggle them with checkboxes, or rename them with **`✎`**.
- Look at section headers for live status badges: **`• Edited`**, **`• ON`**, **`• N active`**, and **`• <MaskName>`**.

---

## 5. Save & Export

- **Non-destructive Sidecars:** Edits save automatically on exit or photo switch, or press **`Ctrl+S`** to save `.rawsuite-develop.json` and `.xmp` sidecars immediately.
- **Export:** Use **Export JPEG**, **Export PNG**, **Export TIFF16**, or **Export Linear DNG** in the top bar, or open the **Export** section in the right panel for custom quality, destination folder, filename suffix, and batch export.
