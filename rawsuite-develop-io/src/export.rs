use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor};
use std::path::Path;

use chrono::{Local, SecondsFormat, Utc};
use exif::{Field, In, Reader, Tag, Value};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::tiff::TiffEncoder;
use image::{ExtendedColorType, ImageEncoder};
use rawsuite_develop_core::DevelopParams;
use serde::{Deserialize, Serialize};

use crate::error::ExportError;

/// Supported output export formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExportFormat {
    Jpeg { quality: u8 },
    Png,
    Tiff16,
    Dng,
}

impl ExportFormat {
    pub fn default_extension(&self) -> &'static str {
        match self {
            Self::Jpeg { .. } => "jpg",
            Self::Png => "png",
            Self::Tiff16 => "tiff",
            Self::Dng => "dng",
        }
    }
}

/// Exports 8-bit RGBA display-referred sRGB pixels to JPEG, PNG, or 16-bit TIFF (promoted).
pub fn export_image(
    pixels_rgba8: &[u8],
    width: u32,
    height: u32,
    format: ExportFormat,
    output_path: &Path,
) -> Result<(), ExportError> {
    let expected = (width as usize) * (height as usize) * 4;
    if pixels_rgba8.len() != expected {
        return Err(ExportError::InvalidBufferSize {
            expected,
            actual: pixels_rgba8.len(),
        });
    }

    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }

    let file = File::create(output_path)?;
    let writer = BufWriter::new(file);

    match format {
        ExportFormat::Jpeg { quality } => {
            let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
            for px in pixels_rgba8.as_chunks::<4>().0 {
                rgb.extend_from_slice(&px[..3]);
            }
            let encoder = JpegEncoder::new_with_quality(writer, quality.clamp(1, 100));
            encoder.write_image(&rgb, width, height, ExtendedColorType::Rgb8)?;
        }
        ExportFormat::Png => {
            let encoder = PngEncoder::new(writer);
            encoder.write_image(pixels_rgba8, width, height, ExtendedColorType::Rgba8)?;
        }
        ExportFormat::Tiff16 => {
            let mut rgb16 = Vec::with_capacity((width as usize) * (height as usize) * 3);
            for px in pixels_rgba8.as_chunks::<4>().0 {
                rgb16.push((px[0] as u16) * 257);
                rgb16.push((px[1] as u16) * 257);
                rgb16.push((px[2] as u16) * 257);
            }
            return export_rgb16_tiff(&rgb16, width, height, output_path);
        }
        ExportFormat::Dng => {
            let mut rgb16 = Vec::with_capacity((width as usize) * (height as usize) * 3);
            for px in pixels_rgba8.as_chunks::<4>().0 {
                for &c in &px[..3] {
                    let lin = rawsuite_develop_core::srgb_to_linear(c as f32 / 255.0);
                    rgb16.push((lin.clamp(0.0, 1.0) * 65535.0).round() as u16);
                }
            }
            return export_rgb16_dng(&rgb16, width, height, output_path);
        }
    }

    Ok(())
}

/// Exports true 16-bit RGBA pixels (`width * height * 4` u16 values) to JPEG/PNG/16-bit TIFF.
pub fn export_image_u16(
    pixels_rgba16: &[u16],
    width: u32,
    height: u32,
    format: ExportFormat,
    output_path: &Path,
) -> Result<(), ExportError> {
    let expected = (width as usize) * (height as usize) * 4;
    if pixels_rgba16.len() != expected {
        return Err(ExportError::InvalidBufferSize {
            expected,
            actual: pixels_rgba16.len(),
        });
    }

    match format {
        ExportFormat::Tiff16 => {
            let mut rgb16 = Vec::with_capacity((width as usize) * (height as usize) * 3);
            for px in pixels_rgba16.as_chunks::<4>().0 {
                rgb16.extend_from_slice(&px[..3]);
            }
            export_rgb16_tiff(&rgb16, width, height, output_path)
        }
        ExportFormat::Dng => {
            let mut rgb16 = Vec::with_capacity((width as usize) * (height as usize) * 3);
            for px in pixels_rgba16.as_chunks::<4>().0 {
                rgb16.extend_from_slice(&px[..3]);
            }
            export_rgb16_dng(&rgb16, width, height, output_path)
        }
        ExportFormat::Jpeg { .. } | ExportFormat::Png => {
            let rgba8: Vec<u8> = pixels_rgba16
                .iter()
                .map(|&v| ((v as u32 + 128) / 257).min(255) as u8)
                .collect();
            export_image(&rgba8, width, height, format, output_path)
        }
    }
}

fn export_rgb16_dng(
    rgb16: &[u16],
    width: u32,
    height: u32,
    output_path: &Path,
) -> Result<(), ExportError> {
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    let file = File::create(output_path)?;
    let writer = BufWriter::new(file);
    let mut dng = rawler::dng::writer::DngWriter::new(writer, rawler::dng::DNG_VERSION_V1_4)
        .map_err(|e| ExportError::Io(std::io::Error::other(format!("DNG init failed: {e}"))))?;
    let mut sub = dng.subframe(0);
    sub.rgb_image_u16(
        rgb16,
        width as usize,
        height as usize,
        rawler::dng::DngCompression::Uncompressed,
        1,
    )
    .map_err(|e| ExportError::Io(std::io::Error::other(format!("DNG write failed: {e}"))))?;
    sub.finalize().map_err(|e| {
        ExportError::Io(std::io::Error::other(format!(
            "DNG subframe finalize failed: {e}"
        )))
    })?;
    dng.close()
        .map_err(|e| ExportError::Io(std::io::Error::other(format!("DNG close failed: {e}"))))?;
    Ok(())
}

fn export_rgb16_tiff(
    rgb16: &[u16],
    width: u32,
    height: u32,
    output_path: &Path,
) -> Result<(), ExportError> {
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    let file = File::create(output_path)?;
    let writer = BufWriter::new(file);
    let byte_slice: &[u8] = bytemuck_cast_u16_slice(rgb16);
    let encoder = TiffEncoder::new(writer);
    encoder.write_image(byte_slice, width, height, ExtendedColorType::Rgb16)?;
    Ok(())
}

fn bytemuck_cast_u16_slice(slice: &[u16]) -> &[u8] {
    // SAFETY: u16 has alignment 2, u8 has alignment 1, and total byte length is len * 2.
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 2) }
}

fn should_copy_exif_field(field: &Field) -> bool {
    if field.ifd_num != In::PRIMARY {
        return false;
    }
    if matches!(
        field.tag,
        Tag::ImageWidth
            | Tag::ImageLength
            | Tag::BitsPerSample
            | Tag::Compression
            | Tag::PhotometricInterpretation
            | Tag::StripOffsets
            | Tag::SamplesPerPixel
            | Tag::RowsPerStrip
            | Tag::StripByteCounts
            | Tag::PlanarConfiguration
            | Tag::TileOffsets
            | Tag::TileByteCounts
            | Tag::JPEGInterchangeFormat
            | Tag::JPEGInterchangeFormatLength
            | Tag::MakerNote
            | Tag::Orientation
            | Tag::XResolution
            | Tag::YResolution
            | Tag::ResolutionUnit
            | Tag::Software
            | Tag::DateTime
    ) || matches!(field.tag.1, 0x000b | 0x0142 | 0x0143 | 0x014a)
    {
        return false;
    }
    if let Value::Undefined(bytes, _) = &field.value
        && bytes.len() > 256 {
            return false;
        }
    true
}

const EXPORT_SOFTWARE_NAME: &str = concat!("RawSuite: Develop ", env!("CARGO_PKG_VERSION"));
const TAG_PROCESSING_SOFTWARE: Tag = Tag(exif::Context::Tiff, 0x000b);

/// Extracts a compact, valid TIFF-EXIF byte buffer from a source image (RAW, JPEG, PNG, TIFF),
/// preserving capture metadata (`DateTimeOriginal`, camera/exposure tags) while updating
/// `Orientation = 1`, `Software`, `ProcessingSoftware`, and `DateTime`.
pub fn extract_clean_exif_bytes(source_path: &Path) -> Option<Vec<u8>> {
    build_export_exif_bytes(Some(source_path))
}

/// Builds TIFF-EXIF bytes for an exported image, optionally copying camera/capture tags from `source_path`.
pub fn build_export_exif_bytes(source_path: Option<&Path>) -> Option<Vec<u8>> {
    let mut writer = exif::experimental::Writer::new();
    let orientation = Field {
        tag: Tag::Orientation,
        ifd_num: In::PRIMARY,
        value: Value::Short(vec![1]),
    };
    let software = Field {
        tag: Tag::Software,
        ifd_num: In::PRIMARY,
        value: Value::Ascii(vec![EXPORT_SOFTWARE_NAME.as_bytes().to_vec()]),
    };
    let processing_software = Field {
        tag: TAG_PROCESSING_SOFTWARE,
        ifd_num: In::PRIMARY,
        value: Value::Ascii(vec![EXPORT_SOFTWARE_NAME.as_bytes().to_vec()]),
    };
    let modify_dt_str = Local::now().format("%Y:%m:%d %H:%M:%S").to_string();
    let modify_dt = Field {
        tag: Tag::DateTime,
        ifd_num: In::PRIMARY,
        value: Value::Ascii(vec![modify_dt_str.into_bytes()]),
    };

    writer.push_field(&orientation);
    writer.push_field(&software);
    writer.push_field(&processing_software);
    writer.push_field(&modify_dt);

    let mut copied_fields = Vec::new();
    if let Some(src) = source_path
        && let Ok(file) = File::open(src)
    {
        let mut reader = BufReader::new(file);
        if let Ok(exif) = Reader::new().read_from_container(&mut reader) {
            for field in exif.fields() {
                if should_copy_exif_field(field) {
                    copied_fields.push(field.clone());
                }
            }
        }
    }
    for field in &copied_fields {
        writer.push_field(field);
    }

    let mut out = Cursor::new(Vec::new());
    writer.write(&mut out, false).ok()?;
    let bytes = out.into_inner();
    if bytes.len() <= 65500 {
        Some(bytes)
    } else {
        None
    }
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Injects an EXIF TIFF blob into an exported JPEG (`APP1 Exif\0\0`) or PNG (`eXIf` chunk).
pub fn embed_exif_bytes(output_path: &Path, exif_bytes: &[u8]) -> Result<(), ExportError> {
    if exif_bytes.is_empty() {
        return Ok(());
    }
    let ext = output_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    match ext.as_str() {
        "jpg" | "jpeg" => {
            if exif_bytes.len() + 8 > u16::MAX as usize {
                return Ok(());
            }
            let data = std::fs::read(output_path)?;
            if data.len() < 2 || data[0] != 0xFF || data[1] != 0xD8 {
                return Ok(());
            }
            let seg_len = (exif_bytes.len() + 8) as u16;
            let mut out = Vec::with_capacity(data.len() + exif_bytes.len() + 10);
            out.extend_from_slice(&data[..2]);
            out.push(0xFF);
            out.push(0xE1);
            out.extend_from_slice(&seg_len.to_be_bytes());
            out.extend_from_slice(b"Exif\0\0");
            out.extend_from_slice(exif_bytes);
            out.extend_from_slice(&data[2..]);
            std::fs::write(output_path, out)?;
        }
        "png" => {
            let data = std::fs::read(output_path)?;
            // PNG signature (8 bytes) + IHDR chunk (4 len + 4 "IHDR" + 13 data + 4 crc = 25 bytes)
            if data.len() < 33 || &data[..8] != b"\x89PNG\r\n\x1a\n" {
                return Ok(());
            }
            let ihdr_len = u32::from_be_bytes([data[8], data[9], data[10], data[11]]) as usize;
            let insert_at = 8 + 4 + 4 + ihdr_len + 4;
            if insert_at > data.len() {
                return Ok(());
            }
            let mut chunk_body = Vec::with_capacity(4 + exif_bytes.len());
            chunk_body.extend_from_slice(b"eXIf");
            chunk_body.extend_from_slice(exif_bytes);
            let crc = crc32_ieee(&chunk_body);

            let mut out = Vec::with_capacity(data.len() + 12 + exif_bytes.len());
            out.extend_from_slice(&data[..insert_at]);
            out.extend_from_slice(&(exif_bytes.len() as u32).to_be_bytes());
            out.extend_from_slice(&chunk_body);
            out.extend_from_slice(&crc.to_be_bytes());
            out.extend_from_slice(&data[insert_at..]);
            std::fs::write(output_path, out)?;
        }
        _ => {}
    }
    Ok(())
}

/// Builds an Adobe-compatible XMP metadata packet describing the export software, timestamp,
/// history event, and optional develop parameters (`crs:*` and `rawsuite:*`).
pub fn build_export_xmp_packet(develop: Option<&DevelopParams>) -> String {
    let now_iso = Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
    let mut develop_attrs = String::new();
    if let Some(d) = develop {
        develop_attrs = format!(
            concat!(
                "\n   crs:Temperature=\"{:.0}\"",
                "\n   crs:Tint=\"{:+.0}\"",
                "\n   crs:Exposure2012=\"{:+.2}\"",
                "\n   crs:Contrast2012=\"{:+.0}\"",
                "\n   crs:Highlights2012=\"{:+.0}\"",
                "\n   crs:Shadows2012=\"{:+.0}\"",
                "\n   crs:Whites2012=\"{:+.0}\"",
                "\n   crs:Blacks2012=\"{:+.0}\"",
                "\n   crs:Texture=\"{:+.0}\"",
                "\n   crs:Clarity2012=\"{:+.0}\"",
                "\n   crs:Dehaze=\"{:+.0}\"",
                "\n   crs:Vibrance=\"{:+.0}\"",
                "\n   crs:Saturation=\"{:+.0}\"",
                "\n   crs:Sharpness=\"{:.0}\"",
                "\n   crs:LuminanceSmoothing=\"{:.0}\"",
                "\n   rawsuite:Structure=\"{:+.0}\"",
                "\n   rawsuite:Grain=\"{:.0}\"",
                "\n   rawsuite:ColorGrain=\"{:.0}\"",
                "\n   rawsuite:Vignette=\"{:+.0}\"",
                "\n   rawsuite:AiDenoiseEnabled=\"{}\"",
                "\n   rawsuite:AiSharpenEnabled=\"{}\""
            ),
            d.white_balance.temperature,
            d.white_balance.tint,
            d.exposure,
            d.contrast,
            d.highlights,
            d.shadows,
            d.whites,
            d.blacks,
            d.texture,
            d.clarity,
            d.dehaze,
            d.vibrance,
            d.saturation,
            d.sharpen,
            d.denoise,
            d.structure,
            d.grain,
            d.color_grain,
            d.vignette,
            d.ai_denoise.enabled,
            d.ai_sharpen.enabled,
        );
    }

    format!(
        "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n\
<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"RawSuite: Develop\">\n\
 <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
  <rdf:Description rdf:about=\"\"\n\
   xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n\
   xmlns:tiff=\"http://ns.adobe.com/tiff/1.0/\"\n\
   xmlns:xmpMM=\"http://ns.adobe.com/xap/1.0/mm/\"\n\
   xmlns:stEvt=\"http://ns.adobe.com/xap/1.0/sType/ResourceEvent#\"\n\
   xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\"\n\
   xmlns:rawsuite=\"https://rawsuite.dev/ns/1.0/\"\n\
   xmp:CreatorTool=\"{software}\"\n\
   tiff:Software=\"{software}\"\n\
   xmp:ModifyDate=\"{now}\"\n\
   xmp:MetadataDate=\"{now}\"{develop_attrs}>\n\
   <xmpMM:History>\n\
    <rdf:Seq>\n\
     <rdf:li rdf:parseType=\"Resource\" stEvt:action=\"derived\" stEvt:softwareAgent=\"{software}\" stEvt:when=\"{now}\"/>\n\
    </rdf:Seq>\n\
   </xmpMM:History>\n\
  </rdf:Description>\n\
 </rdf:RDF>\n\
</x:xmpmeta>\n\
<?xpacket end=\"w\"?>",
        software = EXPORT_SOFTWARE_NAME,
        now = now_iso,
        develop_attrs = develop_attrs,
    )
}

/// Embeds an XMP packet into an already-written JPEG (`APP1`) or PNG (`iTXt`) file.
pub fn embed_xmp_bytes(output_path: &Path, xmp_xml: &str) -> Result<(), ExportError> {
    let ext = output_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let xmp_bytes = xmp_xml.as_bytes();
    match ext.as_str() {
        "jpg" | "jpeg" => {
            let data = std::fs::read(output_path)?;
            if data.len() < 2 || data[0] != 0xFF || data[1] != 0xD8 {
                return Ok(());
            }
            const XMP_HEADER: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
            let payload_len = XMP_HEADER.len() + xmp_bytes.len();
            if payload_len + 2 > u16::MAX as usize {
                return Ok(());
            }
            let seg_len = (payload_len + 2) as u16;
            let mut out = Vec::with_capacity(data.len() + payload_len + 4);
            out.extend_from_slice(&data[..2]);
            out.push(0xFF);
            out.push(0xE1);
            out.extend_from_slice(&seg_len.to_be_bytes());
            out.extend_from_slice(XMP_HEADER);
            out.extend_from_slice(xmp_bytes);
            out.extend_from_slice(&data[2..]);
            std::fs::write(output_path, out)?;
        }
        "png" => {
            let data = std::fs::read(output_path)?;
            if data.len() < 33 || &data[..8] != b"\x89PNG\r\n\x1a\n" {
                return Ok(());
            }
            let ihdr_len = u32::from_be_bytes([data[8], data[9], data[10], data[11]]) as usize;
            let insert_at = 8 + 4 + 4 + ihdr_len + 4;
            if insert_at > data.len() {
                return Ok(());
            }
            // iTXt layout: keyword\0 + compression_flag(0) + compression_method(0) + lang\0 + translated\0 + text
            const PNG_XMP_KEYWORD: &[u8] = b"XML:com.adobe.xmp\0\0\0\0\0";
            let chunk_data_len = PNG_XMP_KEYWORD.len() + xmp_bytes.len();
            let mut chunk_body = Vec::with_capacity(4 + chunk_data_len);
            chunk_body.extend_from_slice(b"iTXt");
            chunk_body.extend_from_slice(PNG_XMP_KEYWORD);
            chunk_body.extend_from_slice(xmp_bytes);
            let crc = crc32_ieee(&chunk_body);

            let mut out = Vec::with_capacity(data.len() + 12 + chunk_data_len);
            out.extend_from_slice(&data[..insert_at]);
            out.extend_from_slice(&(chunk_data_len as u32).to_be_bytes());
            out.extend_from_slice(&chunk_body);
            out.extend_from_slice(&crc.to_be_bytes());
            out.extend_from_slice(&data[insert_at..]);
            std::fs::write(output_path, out)?;
        }
        _ => {}
    }
    Ok(())
}

/// Writes EXIF (source camera tags + `Software`/`ProcessingSoftware`/`DateTime`/`Orientation=1`)
/// and XMP (`xmp:CreatorTool`, `xmpMM:History`, `crs:*`, `rawsuite:*`) metadata into `output_path`.
pub fn write_export_metadata(
    source_path: &Path,
    output_path: &Path,
    develop: Option<&DevelopParams>,
) -> Result<(), ExportError> {
    let xmp_xml = build_export_xmp_packet(develop);
    embed_xmp_bytes(output_path, &xmp_xml)?;
    if let Some(exif_bytes) = build_export_exif_bytes(Some(source_path)) {
        embed_exif_bytes(output_path, &exif_bytes)?;
    }
    Ok(())
}

/// Copies EXIF metadata from `source_path` into the exported `output_path` (best-effort)
/// and stamps standard RawSuite: Develop EXIF/XMP export metadata.
pub fn copy_exif_from_source(source_path: &Path, output_path: &Path) -> Result<(), ExportError> {
    write_export_metadata(source_path, output_path, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn export_format_roundtrip_and_files() {
        let dir = tempdir().unwrap();
        let w = 4_u32;
        let h = 4_u32;
        let rgba8 = vec![128_u8; (w * h * 4) as usize];

        let jpg_path = dir.path().join("out.jpg");
        export_image(&rgba8, w, h, ExportFormat::Jpeg { quality: 92 }, &jpg_path).unwrap();
        assert!(jpg_path.exists());

        let png_path = dir.path().join("out.png");
        export_image(&rgba8, w, h, ExportFormat::Png, &png_path).unwrap();
        assert!(png_path.exists());

        let rgba16 = vec![32768_u16; (w * h * 4) as usize];
        let tiff_path = dir.path().join("out.tiff");
        export_image_u16(&rgba16, w, h, ExportFormat::Tiff16, &tiff_path).unwrap();
        assert!(tiff_path.exists());

        assert_eq!(ExportFormat::Dng.default_extension(), "dng");
        let dng_path = dir.path().join("out.dng");
        export_image_u16(&rgba16, w, h, ExportFormat::Dng, &dng_path).unwrap();
        assert!(dng_path.exists());
        assert!(std::fs::metadata(&dng_path).unwrap().len() > 0);

        let dng_path = dir.path().join("out.dng");
        export_image(&rgba8, w, h, ExportFormat::Dng, &dng_path).unwrap();
        assert!(dng_path.exists());
        assert!(std::fs::metadata(&dng_path).unwrap().len() > 0);

        let ser = serde_json::to_string(&ExportFormat::Jpeg { quality: 90 }).unwrap();
        let de: ExportFormat = serde_json::from_str(&ser).unwrap();
        assert_eq!(de, ExportFormat::Jpeg { quality: 90 });

        // Test EXIF embedding into JPEG and PNG and reading back with kamadak-exif
        let mut writer = exif::experimental::Writer::new();
        let make = Field {
            tag: Tag::Make,
            ifd_num: In::PRIMARY,
            value: Value::Ascii(vec![b"SONY".to_vec()]),
        };
        let model = Field {
            tag: Tag::Model,
            ifd_num: In::PRIMARY,
            value: Value::Ascii(vec![b"ILCE-7RM5".to_vec()]),
        };
        writer.push_field(&make);
        writer.push_field(&model);
        let mut buf = Cursor::new(Vec::new());
        writer.write(&mut buf, false).unwrap();
        let exif_bytes = buf.into_inner();

        embed_exif_bytes(&jpg_path, &exif_bytes).unwrap();
        embed_exif_bytes(&png_path, &exif_bytes).unwrap();

        let jpg_exif = Reader::new()
            .read_from_container(&mut BufReader::new(File::open(&jpg_path).unwrap()))
            .unwrap();
        assert!(
            jpg_exif
                .get_field(Tag::Make, In::PRIMARY)
                .unwrap()
                .display_value()
                .to_string()
                .contains("SONY")
        );

        let png_exif = Reader::new()
            .read_from_container(&mut BufReader::new(File::open(&png_path).unwrap()))
            .unwrap();
        assert!(
            png_exif
                .get_field(Tag::Model, In::PRIMARY)
                .unwrap()
                .display_value()
                .to_string()
                .contains("ILCE-7RM5")
        );
    }

    #[test]
    fn write_export_metadata_embeds_exif_and_xmp_in_jpeg_and_png() {
        let dir = tempdir().unwrap();
        let src_jpg = dir.path().join("source.jpg");
        let out_jpg = dir.path().join("export.jpg");
        let out_png = dir.path().join("export.png");
        let rgba8 = vec![128_u8; 4 * 4 * 4];

        export_image(&rgba8, 4, 4, ExportFormat::Jpeg { quality: 90 }, &src_jpg).unwrap();
        export_image(&rgba8, 4, 4, ExportFormat::Jpeg { quality: 90 }, &out_jpg).unwrap();
        export_image(&rgba8, 4, 4, ExportFormat::Png, &out_png).unwrap();

        let mut writer = exif::experimental::Writer::new();
        let make = Field {
            tag: Tag::Make,
            ifd_num: In::PRIMARY,
            value: Value::Ascii(vec![b"SONY".to_vec()]),
        };
        let dto = Field {
            tag: Tag::DateTimeOriginal,
            ifd_num: In::PRIMARY,
            value: Value::Ascii(vec![b"2024:05:01 12:34:56".to_vec()]),
        };
        writer.push_field(&make);
        writer.push_field(&dto);
        let mut buf = Cursor::new(Vec::new());
        writer.write(&mut buf, false).unwrap();
        embed_exif_bytes(&src_jpg, &buf.into_inner()).unwrap();

        let dev = DevelopParams {
            exposure: 0.75,
            shadows: 35.0,
            structure: 20.0,
            ..Default::default()
        };

        write_export_metadata(&src_jpg, &out_jpg, Some(&dev)).unwrap();
        write_export_metadata(&src_jpg, &out_png, Some(&dev)).unwrap();

        for path in [&out_jpg, &out_png] {
            let parsed_exif = Reader::new()
                .read_from_container(&mut BufReader::new(File::open(path).unwrap()))
                .unwrap();
            assert!(
                parsed_exif
                    .get_field(Tag::Software, In::PRIMARY)
                    .unwrap()
                    .display_value()
                    .to_string()
                    .contains("RawSuite: Develop")
            );
            assert!(
                parsed_exif
                    .get_field(TAG_PROCESSING_SOFTWARE, In::PRIMARY)
                    .unwrap()
                    .display_value()
                    .to_string()
                    .contains("RawSuite: Develop")
            );
            assert!(parsed_exif.get_field(Tag::DateTime, In::PRIMARY).is_some());
            assert!(
                parsed_exif
                    .get_field(Tag::DateTimeOriginal, In::PRIMARY)
                    .unwrap()
                    .display_value()
                    .to_string()
                    .contains("2024-05-01")
            );
            assert!(
                parsed_exif
                    .get_field(Tag::Make, In::PRIMARY)
                    .unwrap()
                    .display_value()
                    .to_string()
                    .contains("SONY")
            );

            let raw_bytes = std::fs::read(path).unwrap();
            let raw_text = String::from_utf8_lossy(&raw_bytes);
            assert!(raw_text.contains("xmp:CreatorTool=\"RawSuite: Develop"));
            assert!(raw_text.contains("xmpMM:History"));
            assert!(raw_text.contains("crs:Exposure2012=\"+0.75\""));
            assert!(raw_text.contains("crs:Shadows2012=\"+35\""));
            assert!(raw_text.contains("rawsuite:Structure=\"+20\""));
        }
    }
}
