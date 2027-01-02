# Desktop UI & Shortcuts (`rawsuite-develop-app`)

`rawsuite-develop-app` is the `eframe` / `egui_wgpu` darkroom workspace. It shares the window's `wgpu::Device` and `wgpu::Queue` directly with `rawsuite-develop-gpu` so proxy texture edits update on screen with zero CPU pixel readback.

Source: [rawsuite-develop-app/src/main.rs](../rawsuite-develop-app/src/main.rs), [rawsuite-develop-app/src/app.rs](../rawsuite-develop-app/src/app.rs), [rawsuite-develop-app/src/single_instance.rs](../rawsuite-develop-app/src/single_instance.rs), [rawsuite-develop-app/build.rs](../rawsuite-develop-app/build.rs).

## Startup, App Icon & Splash Screen

- **Single-Instance & IPC Forwarding:** `rawsuite-develop-app` acquires `~/.rawsuite-develop/instance.lock` on launch. Secondary launches forward any file/folder arguments (or a focus request) to the running instance over loopback TCP (`~/.rawsuite-develop/ipc.port`) and exit immediately.
- **No Console Window on Windows:** `rawsuite-develop-app` sets `#![cfg_attr(all(target_os = "windows", not(test)), windows_subsystem = "windows")]`, so launching the GUI executable never spawns a terminal window in either debug or release builds.
- **Maximized by Default & Window Persistence:** On first launch, the window starts maximized. Window geometry (`window_size`, `window_pos`, `maximized`), panel visibility & resized widths/heights (`left_drawer_width`, `right_inspector_width`, `filmstrip_height`), collapsible module states, viewport mode/zoom/clipping/filter, and currently open folder/files (`open_folder`, `open_files`, `active_file`) are automatically persisted to `~/.rawsuite-develop/ui-state.json` and restored on relaunch. Zoom, Fit mode, and pan position are independent per open folder tab and persist across tab switches and launches. Manual zoom is stored relative to the source image, so promoting or changing preview-proxy resolution does not change the saved zoom level.
- **Application Icons:** Multi-resolution assets live under [rawsuite-develop-app/resources/icons](../rawsuite-develop-app/resources/icons) (`rawsuite-develop.svg`, `rawsuite-develop-{64,128,256,512,1024}.png`, and `rawsuite-develop.ico`). [rawsuite-develop-app/build.rs](../rawsuite-develop-app/build.rs) embeds `rawsuite-develop.ico` into the Windows executable via `windres`, and `main.rs` sets the runtime window/taskbar icon from `rawsuite-develop-256.png`.
- **Splash Screen:** On launch, `RawSuiteDevelopApp` displays a 1.25-second darkroom splash card (`SPLASH_MIN_DURATION`) featuring `rawsuite-develop-512.png`, the active `wgpu` adapter summary, a progress bar, and startup stage text. Click anywhere or press `Space` / `Enter` / `Esc` to dismiss early, or pass `--no-splash` on the CLI to skip it.
- **System Tray:** Minimizing the window hides it to the tray. Click the tray icon or choose Open to restore it; choose Exit in the tray menu to close the app.

## Workspace Layout

1. **Top Bar:**
   - **File / Folder Open:** Native OS pickers via `rfd` (`Open File...`, `Open Folder...`), plus `Demo HDR` to load a 1920×1280 synthetic HDR test frame without external files.
   - **Filmstrip Filters:** `All`, `✓ Picked`, `★ 1+`.
   - **View Modes:** `Develop` and `Before / After [\]` (interactive split-screen wipe comparing neutral defaults vs. current edits).
   - **Viewport Controls:** `Fit`, `1:1`, `Clip [J]` clipping overlay, and `Backdrop` selector (`Dark` `#262626`, `Neutral 18% Gray` `#777777`, `Light` `#D8D8D8` — persisted to `settings.json`).
   - **Actions:** `Save Sidecar [Ctrl+S]`, `Export JPEG`, `Export PNG`, `Export TIFF16`, `Export Linear DNG` (each queued in the background via `TiledPipeline` with a floating export progress overlay).
2. **Left Utility Drawer:**
   - **Presets:** Built-in looks (`Neutral Default`, `AgX Punchy Contrast`, `Warm Golden Hour`, `Moody Low-Key`, `Monochrome Classic`).
   - **Copy / Paste:** Copy `DevelopParams` from one image and paste onto another.
   - **Snapshots:** Save named checkpoints (`EditDocument.snapshots`) and re-apply them anytime.
   - **History:** Live `Undo` / `Redo` buttons and state counter (`HistoryStack` with slider-drag coalescing).
3. **Center GPU Viewport:**
   - Hardware-accelerated `wgpu` output texture displayed directly via `egui_wgpu::Renderer::register_native_texture`.
   - Smooth scroll-wheel and anchored pinch zoom, click-drag pan, double-click Fit ↔ 1:1 toggle, collapsible bottom-right zoom minimap (`▾` to collapse to a `<zoom>% ▴` pill), and draggable Before/After split divider.
   - A floating bottom-center progress overlay displays active full-resolution exports, AI preview stages (`<stage>: <pct>% · ~<eta>s left`), or mask segmentation with a **Cancel** button.
4. **Right Develop Inspector:**
   - **Layers (above Masks):** Ordered pipeline of `Develop`, `AI Denoise`, and `AI Sharpen` layers with enable/disable checkboxes, `↑`/`↓` reordering, inline `✎` rename, per-layer mask summaries, and `+ Develop Layer` / `+ AI Denoise` / `+ AI Sharpen` buttons.
   - **Masks:** Collapsible, per-layer mask checkboxes, `Merge Checked`, delete confirmation modal (`🗑`), translucent/outline overlays, inversion, feathering, Brush/Eraser refinement (with collapsed `● Brush ON` / `● Eraser ON` indicator), `Detect Subject`/`Sky`/`Background`, and point-prompted `AI Select` (with empty-detection error guard and cached encoder embeddings). See [layers-pipeline.md](layers-pipeline.md) and [masks-guide.md](masks-guide.md).
   - **Section Indicators:** Collapsed and expanded headers display `• Edited`, `• ON` / `• N ON`, `• N active`, and active mask badges (`• <MaskName>`).
   - **Live RGB + Luma Histogram:** 256-bin GPU-computed scope rendered above the EXIF metadata & decode/GPU timing readout.
   - **Rating & Pick Controls:** Accessible shape + text badges (`✓ Pick`, `○`, `✕ Reject`) and `0`–`5★` star buttons.
   - **White Balance:** `Temp (K)` (`2000–12000 K`), `Tint` (`-150..+150`).
   - **Light:** `Exposure (EV)` (`-5.0..+5.0`), `Contrast`, `Highlights`, `Shadows`, `Whites`, `Blacks`. Shadows shape the low-mid tones; Blacks target only the deepest tonal toe.
   - **Presence & Detail:** `Texture` (fine detail), `Structure` (broader local contrast), `Grain`, `Vignette`, plus `Clarity`, `Dehaze`, `Sharpen`, and `Denoise`.
   - **AI Denoise & AI Sharpen:** Opt-in AI layers (CPU or DirectML GPU toggle in **Settings → AI Models**, automatically disabled and switched to CPU fallback when no hardware GPU is present) supporting both RAW and raster images, multi-layer stacking, per-layer masks, Auto Mode, viewport-region preview generation, and cancellation. See the [implementation notes](ai-denoise-implementation.md) and [layers guide](layers-pipeline.md).
   - **Color & Tone Mapping:** `Saturation`, `Vibrance`, `Tone Mapper` (`AgX`, `Sigmoid`, `Neutral`), and `Working Space` (`Linear Rec.2020`, `ACEScg`).
   - **Crop, Cage Transform & Straighten:** Interactive crop (including `Original` aspect preset), **Cage Transform** visual handles (scale, shear, rotate), `Straighten °`, normalized crop bounds, and independent `Scale X/Y` and `Shear X/Y` controls around the crop center. Transforms can constrain the crop to the image boundary (enabled by default); crop edits and resets refit the cropped area with a margin. Reset operations have explicit labels in History.
5. **Bottom Filmstrip:**
   - Horizontal scrollable strip showing filename, pick shape (`✓`/`✕`/`○`), star rating (`N★`), and edited indicator dot (`●`). Supports multi-select (`Ctrl+Click`, `Shift+Click`, `Ctrl+A`) and a context menu **Export...** / **Batch Export...** entry (`Ctrl+Shift+E`).
   - An export footer displays active/queued jobs, spinner, and elapsed time while parallel full-resolution export is running (with AI denoise/sharpen/upscale stages serialized). Closing the window during an active export prompts to **Cancel**, **Abort & Exit**, or **Complete & Exit**.
6. **Fullscreen (`F11`):** Hides the fixed workspace chrome and expands the viewport to the full screen. Large touch controls provide image navigation, Fit/1:1, Develop/Before-After, crop, and toggles for movable, resizable floating Folders, Inspector, Filmstrip, and Workspaces windows. The Inspector opens by default. Press `Esc` or use `Exit` to return to the regular layout.

## Keyboard & Mouse Shortcuts

| Input | Action |
| :--- | :--- |
| `Ctrl+Z` | Undo last edit (coalesced per slider drag) |
| `Ctrl+Y` / `Ctrl+R` | Redo |
| `Ctrl+S` | Save `.RawSuite: Develop.json` and `.xmp` sidecars |
| `Ctrl+A` | Select all visible thumbnails in filmstrip |
| `Ctrl+Shift+E` | Open Export / Batch Export dialog |
| `J` | Toggle highlight/shadow clipping overlay |
| `\` | Toggle `Develop` / `Before / After` split view |
| `Z` or Double-click viewport | Toggle `Fit` / `1:1` zoom |
| Scroll wheel | Zoom in / out on viewport |
| Middle-button drag | Pan the viewport, including while over the crop box |
| Pinch with two fingers | Zoom around the pinch center |
| Left-drag viewport | Pan image (or drag split divider in Split mode); when enabled in General settings, horizontal drags at Fit navigate photos |
| Horizontal wheel | Navigate photos when swipe navigation is enabled in General settings (disabled by default) |
| Side-panel wheel | Scroll the left and right panels at 10× speed |
| `F11` / `Esc` | Enter fullscreen / exit fullscreen |
| Double-click slider | Reset individual develop slider to default |
| `P` / `X` / `U` | Mark `Picked` / `Rejected` / `Unmarked` and save sidecar |
| `0` – `5` | Set star rating `0..=5` and save sidecar |
| `F5` | Refresh active folder |
| `Delete` / `Backspace` | Move current image to Recycle Bin (with confirmation) |
| `Left` / `Right` Arrow | Step to previous / next filtered photo in filmstrip |
| `Shift` + `Left` / `Right` Arrow | Extend / shrink filmstrip multi-selection from the anchor thumbnail |
