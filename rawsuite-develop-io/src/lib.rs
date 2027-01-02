pub mod error;
pub mod export;
pub mod extended_formats;
pub mod focus_point;
pub mod raw;
mod raw_preview;
pub mod settings;
pub mod sidecar;

pub use error::{DecodeError, ExportError, SidecarError};
pub use export::{
    ExportFormat, build_export_exif_bytes, build_export_xmp_packet, copy_exif_from_source,
    embed_exif_bytes, embed_xmp_bytes, encode_rgba_jpeg_bytes, export_image,
    export_image_u16, export_image_with_metadata, extract_clean_exif_bytes,
    write_export_metadata,
};
pub use raw::{
    ImageMetadata, RASTER_EXTENSIONS, RAW_EXTENSIONS, RawDecoder, RawImage, RawlerDecoder,
    StubDecoder, compute_source_id, decode_thumbnail_rgba, decode_thumbnail_rgba_cached,
    is_raw_extension, is_supported_image, read_exif_metadata, resize_linear_rgb_lanczos2,
};
pub use settings::{
    AppPaths, load_recent_folders, load_settings, load_ui_state, save_recent_folders,
    save_settings, save_ui_state,
};
pub use sidecar::{
    XmpSidecar, edit_document_path_for, find_xmp_for_image, load_edit_document,
    load_rawsuite_pick_culling_map, parse_xmp_str, read_xmp_sidecar, save_edit_document,
    write_xmp_sidecar, xmp_sidecar_path_for,
};
