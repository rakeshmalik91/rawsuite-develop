# Persistence, History & Sidecar Interoperability

RawSuite: Develop stores all edits non-destructively and shares rating/pick/label metadata bidirectionally with RawSuite: Pick and standard XMP-aware photo managers.

## 1. Edit Document Schema (`EditDocument`)

Defined in [RawSuite: Develop-core/src/document.rs](../RawSuite: Develop-core/src/document.rs) and [RawSuite: Develop-core/src/params.rs](../RawSuite: Develop-core/src/params.rs):

| Field | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | `u32` | Schema version (`1`). |
| `source_fingerprint` | `SourceId` | Filename, byte size, and 16-byte BLAKE3 prefix hash of the first 64 KB (`compute_source_id`). |
| `source_path` | `PathBuf` | Original source file path. |
| `created_at` / `modified_at` | `DateTime<Utc>` | UTC timestamps updated on edits. |
| `rating` | `u8` | Star rating `0..=5` (synced with `xmp:Rating`). |
| `pick_flag` | `PickFlag` | `Picked`, `Unmarked`, or `Rejected` (synced with `lr:pick`). |
| `color_label` | `Option<ColorLabel>` | `Red`, `Yellow`, `Green`, `Blue`, `Purple` (synced with `xmp:Label`). |
| `develop` | `DevelopParams` | White Balance (`temperature`, `tint`), `exposure`, `contrast`, `highlights`, `shadows`, `whites`, `blacks`, `saturation`, `vibrance`, `texture`, `structure`, `grain`, `vignette`, `clarity`, `dehaze`, `sharpen`, `denoise`, and independent AI Denoise settings including an optional mask ID. |
| `crop` | `CropParams` | Optional `aspect_ratio`, `rotation_degrees`, normalized `CropRegion` (`x`, `y`, `width`, `height`), and crop-centered `scale_x`, `scale_y`, `shear_x`, `shear_y`. |
| `tone_mapper` | `ToneMapperChoice` | `AgX`, `Sigmoid`, or `Neutral`. |
| `masks` | `Vec<MaskLayer>` | Persisted mask layers (`Brush`, `LinearGradient`, `RadialGradient`, `LuminanceRange`, `HueRange`); Brush layers store normalized source-image strokes, including add/subtract mode, radius, and hardness. |
| `snapshots` | `Vec<Snapshot>` | Named checkpoints capturing `develop`, `crop`, and `tone_mapper`. |
| `virtual_copy_id` | `Option<u32>` | Optional virtual copy identifier. |

## 2. In-Memory Undo/Redo & Slider Coalescing (`HistoryStack`)

Implemented in [RawSuite: Develop-core/src/history.rs](../RawSuite: Develop-core/src/history.rs):

- Maintains a timeline of `EditDocument` snapshots with `undo()`, `redo()`, `can_undo()`, and `can_redo()`.
- **Drag Coalescing:** Calling `begin_coalesce(group)` on slider drag start and `end_coalesce()` on pointer release collapses all intermediate `push_state()` updates during a continuous drag into a single undo step.
- History is kept strictly in memory per editing session and is not written to sidecars.

## 3. Sidecar Files

Implemented in [RawSuite: Develop-io/src/sidecar.rs](../RawSuite: Develop-io/src/sidecar.rs):

- **RawSuite: Develop Edit Sidecar (`<image>.RawSuite: Develop.json`):**
  - `save_edit_document` / `load_edit_document` serialize and restore the full `EditDocument`, including masks and AI Denoise mask selection, as pretty-printed JSON next to the source photo.
- **XMP Sidecar Interop (`<stem>.xmp` / `<filename>.<ext>.xmp`):**
  - `find_xmp_for_image` checks both RawSuite: Pick/Lightroom naming (`photo.xmp`) and Darktable naming (`photo.arw.xmp`) on load.
  - `read_xmp_sidecar` parses `xmp:Rating` (`xap:Rating`), `xmp:Label` (`xap:Label`), and `lr:pick` (`lr:Pick`) via `quick-xml`.
  - `write_xmp_sidecar` writes RawSuite: Pick-compatible RDF XML (`xmp:Rating`, `xmp:Label`, `lr:pick` where `1` = Picked, `-1` = Rejected, `0` = Unmarked). When `color_label` is unset, `Picked` maps to `"Green"` and `Rejected` maps to `"Red"` to match RawSuite: Pick conventions.

## 4. User-Home Settings & UI/Session State

Implemented in [RawSuite: Develop-io/src/settings.rs](../RawSuite: Develop-io/src/settings.rs) and `UiState` ([RawSuite: Develop-core/src/params.rs](../RawSuite: Develop-core/src/params.rs)):

- `AppPaths::resolve()` stores user settings and UI session state in the user's home directory (`~/.rawsuite-develop/` via `directories::BaseDirs::home_dir()`, e.g., `C:\Users\<user>\.rawsuite-develop` on Windows):
  - **`~/.rawsuite-develop/settings.json` (`AppSettings`):** `working_space`, `default_tone_mapper`, `demosaic_quality`, `proxy_max_edge`, `export_tile_size`, `backdrop`, `auto_write_xmp`.
  - **`~/.rawsuite-develop/ui-state.json` (`UiState`):** window geometry (`window_size`, `window_pos`, `maximized` defaulting to `true`), panel visibility and dimensions (`show_left_drawer`, `left_drawer_width`, `show_right_inspector`, `right_inspector_width`, `show_filmstrip`, `filmstrip_height`), collapsible module states (`presets_open`, `snapshots_open`, `history_open`, `wb_open`, `light_open`, `color_open`, `ai_denoise_open`, `masks_open`, `crop_open`), viewport component state (`view_mode`, `split_pos`, `compare_match_crop` defaulting to `true`, `clipping_overlay`, `filmstrip_filter`, `fit_to_screen`, `zoom`), and open files (`open_folder`, `open_files`, `active_file`, `was_synthetic_demo`).
  - **`~/.rawsuite-develop/recent.json`:** Recent folder list.
- Caches live in the OS local cache directory (`ProjectDirs::cache_dir()`).
