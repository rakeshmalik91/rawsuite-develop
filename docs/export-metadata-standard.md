# Export EXIF & XMP Metadata Standard (`RawSuite: Develop`)

This document describes the industry-standard EXIF and XMP metadata populated in exported images by `rawsuite-develop-io` (`write_export_metadata`, `build_export_exif_bytes`, `build_export_xmp_packet`).

## 1. EXIF / TIFF Tags (IFD0)

When exporting a developed image, capture metadata from the source RAW/raster file is preserved while processing and orientation tags are updated to reflect the rendered output:

| Tag | ID | Value / Behavior |
| :--- | :--- | :--- |
| `Orientation` | `0x0112` | Forced to `1` (Top-Left), because exported pixels are already orientation-corrected. |
| `Software` | `0x0131` | `"RawSuite: Develop <version>"` |
| `ProcessingSoftware` | `0x000B` | `"RawSuite: Develop <version>"` |
| `DateTime` (ModifyDate) | `0x0132` | Export timestamp in `"YYYY:MM:DD HH:MM:SS"` local time. |
| `DateTimeOriginal` | `0x9003` | Preserved verbatim from the source image. |
| Camera / Exposure / GPS tags | — | Preserved from source IFD0 (excluding layout/dimension/strip/MakerNote tags and `>256`-byte undefined blobs so JPEG `APP1` stays within the 64 KB limit). |

## 2. Embedded XMP Packet

An Adobe-compatible XMP packet (`http://ns.adobe.com/xap/1.0/`) is embedded alongside EXIF:

- **JPEG**: Written as an `APP1` marker (`0xFF 0xE1`) with header `"http://ns.adobe.com/xap/1.0/\0"`.
- **PNG**: Written as an uncompressed `iTXt` chunk with keyword `"XML:com.adobe.xmp"`.

### Standard Namespaces & Properties

- **Basic & TIFF XMP (`xmp:`, `tiff:`)**:
  - `xmp:CreatorTool`: `"RawSuite: Develop <version>"`
  - `tiff:Software`: `"RawSuite: Develop <version>"`
  - `xmp:ModifyDate`, `xmp:MetadataDate`: ISO-8601 UTC export timestamp
- **Media Management History (`xmpMM:`, `stEvt:`)**:
  - `xmpMM:History` (`rdf:Seq` entry with `stEvt:action="derived"`, `stEvt:softwareAgent="RawSuite: Develop <version>"`, `stEvt:when="<ISO-8601 UTC>"`)
- **Camera Raw Settings (`crs:`)** (Lightroom / ACR interoperability):
  - `crs:Temperature`, `crs:Tint`, `crs:Exposure2012`, `crs:Contrast2012`, `crs:Highlights2012`, `crs:Shadows2012`, `crs:Whites2012`, `crs:Blacks2012`, `crs:Texture`, `crs:Clarity2012`, `crs:Dehaze`, `crs:Vibrance`, `crs:Saturation`, `crs:Sharpness`, `crs:LuminanceSmoothing`
- **RawSuite Extensions (`rawsuite:` -> `https://rawsuite.dev/ns/1.0/`)**:
  - `rawsuite:Structure`, `rawsuite:Grain`, `rawsuite:ColorGrain`, `rawsuite:Vignette`, `rawsuite:AiDenoiseEnabled`, `rawsuite:AiSharpenEnabled`

## 3. Implementation References

- `rawsuite-develop-io/src/export.rs`: `build_export_exif_bytes`, `build_export_xmp_packet`, `embed_xmp_bytes`, `embed_exif_bytes`, `write_export_metadata`
- `rawsuite-develop-app/src/app/export_ops.rs`: `start_export_job` calls `write_export_metadata(&source_path, &out_path_buf, Some(&global_develop))`
