# Desktop UI & Shortcuts (`brightroom-app`)

`brightroom-app` is the `eframe 0.37` / `egui_wgpu` darkroom workspace. It shares the window's `wgpu::Device` and `wgpu::Queue` directly with `brightroom-gpu` so proxy texture edits update on screen with zero CPU pixel readback.

Source: [brightroom-app/src/main.rs](../brightroom-app/src/main.rs), [brightroom-app/src/app.rs](../brightroom-app/src/app.rs).

## Workspace Layout

1. **Top Bar:**
   - **File / Folder Open:** Native OS pickers via `rfd` (`Open File...`, `Open Folder...`), plus `Demo HDR` to load a 1920×1280 synthetic HDR test frame without external files.
   - **Filmstrip Filters:** `All`, `✓ Picked`, `★ 1+`.
   - **View Modes:** `Develop` and `Before / After [\]` (interactive split-screen wipe comparing neutral defaults vs. current edits).
   - **Viewport Controls:** `Fit`, `1:1`, `Clip [J]` clipping overlay, and `Backdrop` selector (`Dark` `#262626`, `Neutral 18% Gray` `#777777`, `Light` `#D8D8D8` — persisted to `settings.json`).
   - **Actions:** `Save Sidecar [Ctrl+S]`, `Export JPEG`, `Export PNG`, `Export TIFF16` (each executing full-resolution `TiledPipeline` export).
2. **Left Utility Drawer:**
   - **Presets:** Built-in looks (`Neutral Default`, `AgX Punchy Contrast`, `Warm Golden Hour`, `Moody Low-Key`, `Monochrome Classic`).
   - **Copy / Paste:** Copy `DevelopParams` from one image and paste onto another.
   - **Snapshots:** Save named checkpoints (`EditDocument.snapshots`) and re-apply them anytime.
   - **History:** Live `Undo` / `Redo` buttons and state counter (`HistoryStack` with slider-drag coalescing).
3. **Center GPU Viewport:**
   - Hardware-accelerated `wgpu` output texture displayed directly via `egui_wgpu::Renderer::register_native_texture`.
   - Smooth scroll-wheel zoom, click-drag pan, double-click Fit ↔ 1:1 toggle, and draggable Before/After split divider.
4. **Right Develop Inspector:**
   - **Live RGB + Luma Histogram:** 256-bin GPU-computed scope rendered above the EXIF metadata & decode/GPU timing readout.
   - **Rating & Pick Controls:** Accessible shape + text badges (`✓ Pick`, `○`, `✕ Reject`) and `0`–`5★` star buttons.
   - **White Balance:** `Temp (K)` (`2000–12000 K`), `Tint` (`-150..+150`).
   - **Light:** `Exposure (EV)` (`-5.0..+5.0`), `Contrast`, `Highlights`, `Shadows`, `Whites`, `Blacks` (double-click any slider to reset to default).
   - **Color & Tone Mapping:** `Saturation`, `Vibrance`, `Tone Mapper` (`AgX`, `Sigmoid`, `Neutral`), and `Working Space` (`Linear Rec.2020`, `ACEScg`).
   - **Crop & Straighten:** `Straighten °` (`-45°..+45°`), normalized `Crop Left` / `Top` / `Width` / `Height`, and `Reset Crop`.
5. **Bottom Filmstrip:**
   - Horizontal scrollable strip showing filename, pick shape (`✓`/`✕`/`○`), star rating (`N★`), and edited indicator dot (`●`).

## Keyboard & Mouse Shortcuts

| Input | Action |
| :--- | :--- |
| `Ctrl+Z` | Undo last edit (coalesced per slider drag) |
| `Ctrl+Y` / `Ctrl+R` | Redo |
| `Ctrl+S` | Save `.brightroom.json` and `.xmp` sidecars |
| `J` | Toggle highlight/shadow clipping overlay |
| `\` | Toggle `Develop` / `Before / After` split view |
| `Z` or Double-click viewport | Toggle `Fit` / `1:1` zoom |
| Scroll wheel | Zoom in / out on viewport |
| Left-drag viewport | Pan image (or drag split divider in Split mode) |
| Double-click slider | Reset individual develop slider to default |
| `P` / `X` / `U` | Mark `Picked` / `Rejected` / `Unmarked` and save sidecar |
| `0` – `5` | Set star rating `0..=5` and save sidecar |
| `Left` / `Right` Arrow | Step to previous / next filtered photo in filmstrip |
