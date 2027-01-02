# Persistence, History & Sidecar Interoperability

RawSuite: Develop stores all edits non-destructively and shares rating/pick/label metadata bidirectionally with RawSuite: Pick and standard XMP-aware photo managers.

## 1. Edit Document Schema (`EditDocument`)

Defined in [rawsuite-develop-core/src/document.rs](../rawsuite-develop-core/src/document.rs) and [rawsuite-develop-core/src/params.rs](../rawsuite-develop-core/src/params.rs):

| Field | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | `u32` | Schema version (`1`). |
| `source_fingerprint` | `SourceId` | Filename, byte size, and 16-byte BLAKE3 prefix hash of the first 64 KB (`compute_source_id`). |
| `source_path` | `PathBuf` | Original source file path. |
| `created_at` / `modified_at` | `DateTime<Utc>` | UTC timestamps updated on edits. |
| `last_exported_at` | `Option<DateTime<Utc>>` | UTC timestamp of the last full-resolution export (used to track `Exported` vs `Stale` status). |
| `rating` | `u8` | Star rating `0..=5` (synced with `xmp:Rating`). |
| `pick_flag` | `PickFlag` | `Picked`, `Unmarked`, or `Rejected` (synced with `lr:pick`). |
| `color_label` | `Option<ColorLabel>` | `Red`, `Yellow`, `Green`, `Blue`, `Purple` (synced with `xmp:Label`). |
| `develop` | `DevelopParams` | White Balance (`temperature`, `tint`), `exposure`, `contrast`, `highlights`, `shadows`, `whites`, `blacks`, `saturation`, `vibrance`, `texture`, `structure`, `grain`, `vignette`, `clarity`, `dehaze`, `sharpen`, `denoise`, `tone_curve`, and independent AI Denoise settings including an optional mask ID. |
| `crop` | `CropParams` | Optional `aspect_ratio`, `rotation_degrees`, normalized `CropRegion` (`x`, `y`, `width`, `height`), and crop-centered `scale_x`, `scale_y`, `shear_x`, `shear_y`. |
| `tone_mapper` | `ToneMapperChoice` | `AgX`, `Sigmoid`, or `Neutral`. |
| `masks` | `Vec<MaskLayer>` | Persisted mask layers (`Brush`, `AiSelection`, gradients, ranges) storing brush strokes, compressed segmentation rasters, feathering, inversion, and additive `develop_override` deltas. |
| `snapshots` | `Vec<Snapshot>` | Named checkpoints capturing `develop`, `crop`, and `tone_mapper`. |
| `virtual_copy_id` | `Option<u32>` | Optional virtual copy identifier. |
| `edit_history` | `Vec<HistoryEntry>` | Persisted timeline of edit states and labels saved alongside the document. |
| `edit_history_index` | `usize` | Active index in `edit_history`. |

## 2. Undo/Redo, Slider Coalescing & History (`HistoryStack`)

Implemented in [rawsuite-develop-core/src/history.rs](../rawsuite-develop-core/src/history.rs):

- Maintains an **unbounded** timeline of `EditDocument` snapshots (`Vec<EditDocument>`) with `undo()`, `redo()`, `jump_to(index)`, `can_undo()`, and `can_redo()`.
- **Drag Coalescing:** Calling `begin_coalesce(group)` on slider drag start and `end_coalesce()` on pointer release collapses all intermediate `push_state()` updates during a continuous drag into a single undo step.
- **Initial State Jump:** The History panel provides a `⏮ Initial` button to jump directly back to state `0` even when the history list is long.
- History entries and the active index are persisted in `EditDocument` (`edit_history` / `edit_history_index`) inside `<image_path>.rawsuite-develop.json`.

## 3. Sidecar Files

Implemented in [rawsuite-develop-io/src/sidecar.rs](../rawsuite-develop-io/src/sidecar.rs):

- **RawSuite: Develop Edit Sidecar (`<image_path>.rawsuite-develop.json`):**
  - `save_edit_document` / `load_edit_document` serialize and restore the full `EditDocument`—including `develop`, `crop`, `masks`, `snapshots`, and `edit_history`—as pretty-printed JSON next to the source photo.
- **XMP Sidecar Interop (`<stem>.xmp` / `<filename>.<ext>.xmp`):**
  - `find_xmp_for_image` checks both RawSuite: Pick/Lightroom naming (`photo.xmp`) and Darktable naming (`photo.arw.xmp`) on load.
  - `read_xmp_sidecar` parses `xmp:Rating` (`xap:Rating`), `xmp:Label` (`xap:Label`), and `lr:pick` (`lr:Pick`) via `quick-xml`.
  - `write_xmp_sidecar` writes RawSuite: Pick-compatible RDF XML (`xmp:Rating`, `xmp:Label`, `lr:pick` where `1` = Picked, `-1` = Rejected, `0` = Unmarked). When `color_label` is unset, `Picked` maps to `"Green"` and `Rejected` maps to `"Red"` to match RawSuite: Pick conventions.

## 4. User-Home Settings & UI/Session State

Implemented in [rawsuite-develop-io/src/settings.rs](../rawsuite-develop-io/src/settings.rs) and `UiState` ([rawsuite-develop-core/src/params.rs](../rawsuite-develop-core/src/params.rs)):

- `AppPaths::resolve()` stores user settings and UI session state in the user's home directory (`~/.rawsuite-develop/` via `directories::BaseDirs::home_dir()`, e.g., `C:\Users\<user>\.rawsuite-develop` on Windows):
  - **`~/.rawsuite-develop/settings.json` (`AppSettings`):** `working_space`, `default_tone_mapper`, `demosaic_quality`, `proxy_max_edge`, `export_tile_size`, `backdrop`, `auto_write_xmp`.
  - **`~/.rawsuite-develop/ui-state.json` (`UiState`):** window geometry (`window_size`, `window_pos`, `maximized` defaulting to `true`), panel visibility and dimensions (`show_left_drawer`, `left_drawer_width`, `show_right_inspector`, `right_inspector_width`, `show_filmstrip`, `filmstrip_height`), collapsible module states (`presets_open`, `snapshots_open`, `history_open`, `wb_open`, `light_open`, `color_open`, `ai_denoise_open`, `masks_open`, `crop_open`), viewport component state (`view_mode`, `split_pos`, `compare_match_crop` defaulting to `true`, `clipping_overlay`, `filmstrip_filter`, `fit_to_screen`, source-relative `zoom`), per-folder-tab zoom/Fit/pan state (`tab_viewports`), and open files (`open_folder`, `open_files`, `active_file`, `was_synthetic_demo`).
  - **`~/.rawsuite-develop/recent.json`:** Recent folder list.
- Caches live in the OS local cache directory (`ProjectDirs::cache_dir()`).
