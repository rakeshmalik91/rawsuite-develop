# Persistence, History & Sidecar Interoperability

BrightRoom stores all edits non-destructively and shares rating/pick/label metadata bidirectionally with SmartCull and standard XMP-aware photo managers.

## 1. Edit Document Schema (`EditDocument`)

Defined in [brightroom-core/src/document.rs](../brightroom-core/src/document.rs) and [brightroom-core/src/params.rs](../brightroom-core/src/params.rs):

| Field | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | `u32` | Schema version (`1`). |
| `source_fingerprint` | `SourceId` | Filename, byte size, and 16-byte BLAKE3 prefix hash of the first 64 KB (`compute_source_id`). |
| `source_path` | `PathBuf` | Original source file path. |
| `created_at` / `modified_at` | `DateTime<Utc>` | UTC timestamps updated on edits. |
| `rating` | `u8` | Star rating `0..=5` (synced with `xmp:Rating`). |
| `pick_flag` | `PickFlag` | `Picked`, `Unmarked`, or `Rejected` (synced with `lr:pick`). |
| `color_label` | `Option<ColorLabel>` | `Red`, `Yellow`, `Green`, `Blue`, `Purple` (synced with `xmp:Label`). |
| `develop` | `DevelopParams` | White Balance (`temperature`, `tint`), `exposure`, `contrast`, `highlights`, `shadows`, `whites`, `blacks`, `saturation`, `vibrance`. |
| `crop` | `CropParams` | Optional `aspect_ratio`, `rotation_degrees`, and normalized `CropRegion` (`x`, `y`, `width`, `height`). |
| `tone_mapper` | `ToneMapperChoice` | `AgX`, `Sigmoid`, or `Neutral`. |
| `masks` | `Vec<MaskLayer>` | Local adjustment layer schema (`Brush`, `LinearGradient`, `RadialGradient`, `LuminanceRange`, `HueRange`). |
| `snapshots` | `Vec<Snapshot>` | Named checkpoints capturing `develop`, `crop`, and `tone_mapper`. |
| `virtual_copy_id` | `Option<u32>` | Optional virtual copy identifier. |

## 2. In-Memory Undo/Redo & Slider Coalescing (`HistoryStack`)

Implemented in [brightroom-core/src/history.rs](../brightroom-core/src/history.rs):

- Maintains a timeline of `EditDocument` snapshots with `undo()`, `redo()`, `can_undo()`, and `can_redo()`.
- **Drag Coalescing:** Calling `begin_coalesce(group)` on slider drag start and `end_coalesce()` on pointer release collapses all intermediate `push_state()` updates during a continuous drag into a single undo step.
- History is kept strictly in memory per editing session and is not written to sidecars.

## 3. Sidecar Files

Implemented in [brightroom-io/src/sidecar.rs](../brightroom-io/src/sidecar.rs):

- **BrightRoom Edit Sidecar (`<image>.brightroom.json`):**
  - `save_edit_document` / `load_edit_document` serialize and restore the full `EditDocument` as pretty-printed JSON next to the source photo.
- **XMP Sidecar Interop (`<stem>.xmp` / `<filename>.<ext>.xmp`):**
  - `find_xmp_for_image` checks both SmartCull/Lightroom naming (`photo.xmp`) and Darktable naming (`photo.arw.xmp`) on load.
  - `read_xmp_sidecar` parses `xmp:Rating` (`xap:Rating`), `xmp:Label` (`xap:Label`), and `lr:pick` (`lr:Pick`) via `quick-xml`.
  - `write_xmp_sidecar` writes SmartCull-compatible RDF XML (`xmp:Rating`, `xmp:Label`, `lr:pick` where `1` = Picked, `-1` = Rejected, `0` = Unmarked). When `color_label` is unset, `Picked` maps to `"Green"` and `Rejected` maps to `"Red"` to match SmartCull conventions.

## 4. Application Settings & Local Paths

Implemented in [brightroom-io/src/settings.rs](../brightroom-io/src/settings.rs):

- `AppPaths::resolve()` uses `directories::ProjectDirs::from("io", "brightroom", "BrightRoom")`:
  - **Windows:** `%LOCALAPPDATA%\brightroom\BrightRoom\data` and `cache`
  - **macOS:** `~/Library/Application Support/io.brightroom.BrightRoom`
  - **Linux:** `~/.local/share/brightroom` and `~/.cache/brightroom`
- Persists `AppSettings` in `settings.json` (`working_space`, `default_tone_mapper`, `demosaic_quality`, `proxy_max_edge`, `export_tile_size`, `backdrop`, `auto_write_xmp`) and recent folder lists in `recent.json`.
