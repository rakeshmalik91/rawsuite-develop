use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Seek, Write};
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
        && !parent.as_os_str().is_empty()
    {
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
            let rgb16 = rgba8_to_rgb16(pixels_rgba8, width, height)?;
            return export_rgb16_tiff(&rgb16, width, height, output_path);
        }
        ExportFormat::Dng => {
            let rgb16 = rgba8_to_linear_rgb16(pixels_rgba8, width, height)?;
            return export_rgb16_dng(&rgb16, width, height, output_path);
        }
    }

    Ok(())
}

/// Exports an image and embeds source EXIF plus RawSuite XMP metadata in every supported format.
pub fn export_image_with_metadata(
    pixels_rgba8: &[u8],
    width: u32,
    height: u32,
    format: ExportFormat,
    output_path: &Path,
    source_path: &Path,
    develop: Option<&DevelopParams>,
) -> Result<(), ExportError> {
    match format {
        ExportFormat::Tiff16 => {
            let rgb16 = rgba8_to_rgb16(pixels_rgba8, width, height)?;
            let exif_bytes = build_export_exif_bytes(Some(source_path));
            let xmp = build_export_xmp_packet(develop);
            export_rgb16_tiff_with_metadata(
                &rgb16,
                width,
                height,
                output_path,
                exif_bytes.as_deref(),
                Some(&xmp),
            )
        }
        ExportFormat::Dng => {
            let rgb16 = rgba8_to_linear_rgb16(pixels_rgba8, width, height)?;
            let raw_metadata = raw_metadata_from_source(source_path)?;
            let xmp = build_export_xmp_packet(develop);
            export_rgb16_dng_with_metadata(
                &rgb16,
                width,
                height,
                output_path,
                raw_metadata.as_ref(),
                Some(&xmp),
            )
        }
        ExportFormat::Jpeg { .. } | ExportFormat::Png => {
            let exif_bytes = build_export_exif_bytes(Some(source_path)).ok_or_else(|| {
                ExportError::Io(std::io::Error::other("Failed to build export EXIF metadata"))
            })?;
            let xmp = build_export_xmp_packet(develop);
            export_image(pixels_rgba8, width, height, format, output_path)?;
            embed_xmp_bytes(output_path, &xmp)?;
            embed_exif_bytes(output_path, &exif_bytes)
        }
    }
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
    export_rgb16_dng_with_metadata(rgb16, width, height, output_path, None, None)
}

fn export_rgb16_dng_with_metadata(
    rgb16: &[u16],
    width: u32,
    height: u32,
    output_path: &Path,
    metadata: Option<&rawler::decoders::RawMetadata>,
    xmp: Option<&str>,
) -> Result<(), ExportError> {
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(output_path)?;
    let writer = BufWriter::new(file);
    let mut dng = rawler::dng::writer::DngWriter::new(writer, rawler::dng::DNG_VERSION_V1_4)
        .map_err(|e| ExportError::Io(std::io::Error::other(format!("DNG init failed: {e}"))))?;
    if let Some(metadata) = metadata {
        dng.load_metadata(metadata).map_err(|e| {
            ExportError::Io(std::io::Error::other(format!(
                "DNG metadata write failed: {e}"
            )))
        })?;
    }
    if let Some(xmp) = xmp {
        dng.xpacket(xmp).map_err(|e| {
            ExportError::Io(std::io::Error::other(format!("DNG XMP write failed: {e}")))
        })?;
    }
    if let Some(metadata) = metadata {
        let root_ifd = dng.root_ifd_mut();
        if !metadata.make.is_empty() {
            root_ifd.add_tag(rawler::tags::TiffCommonTag::Make, metadata.make.as_str());
        }
        if !metadata.model.is_empty() {
            root_ifd.add_tag(rawler::tags::TiffCommonTag::Model, metadata.model.as_str());
            let unique_model = format!("{} {}", metadata.make, metadata.model);
            root_ifd.add_tag(
                rawler::tags::DngTag::UniqueCameraModel,
                unique_model.as_str(),
            );
        }
    }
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
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(output_path)?;
    let writer = BufWriter::new(file);
    let byte_slice: &[u8] = bytemuck_cast_u16_slice(rgb16);
    let encoder = TiffEncoder::new(writer);
    encoder.write_image(byte_slice, width, height, ExtendedColorType::Rgb16)?;
    Ok(())
}

fn export_rgb16_tiff_with_metadata(
    rgb16: &[u16],
    width: u32,
    height: u32,
    output_path: &Path,
    exif_bytes: Option<&[u8]>,
    xmp: Option<&str>,
) -> Result<(), ExportError> {
    let fields = match exif_bytes {
        Some(bytes) => Reader::new()
            .read_from_container(&mut Cursor::new(bytes))
            .map_err(|e| {
                ExportError::Io(std::io::Error::other(format!(
                    "Failed reading export EXIF metadata: {e}"
                )))
            })?
            .fields()
            .cloned()
            .collect::<Vec<_>>(),
        None => Vec::new(),
    };
    let exif_fields = fields
        .iter()
        .filter(|field| field.tag.0 == exif::Context::Exif && !is_ifd_pointer_tag(field.tag.1))
        .collect::<Vec<_>>();
    let gps_fields = fields
        .iter()
        .filter(|field| field.tag.0 == exif::Context::Gps && !is_ifd_pointer_tag(field.tag.1))
        .collect::<Vec<_>>();
    let interop_fields = fields
        .iter()
        .filter(|field| field.tag.0 == exif::Context::Interop && !is_ifd_pointer_tag(field.tag.1))
        .collect::<Vec<_>>();
    let tiff_fields = fields
        .iter()
        .filter(|field| field.tag.0 == exif::Context::Tiff && !is_tiff_image_tag(field.tag.1))
        .collect::<Vec<_>>();

    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(output_path)?;
    let mut encoder = tiff::encoder::TiffEncoder::new(BufWriter::new(file))
        .map_err(|e| ExportError::Io(std::io::Error::other(format!("TIFF init failed: {e}"))))?;

    let interop_pointer = if interop_fields.is_empty() {
        None
    } else {
        let mut directory = encoder.extra_directory().map_err(tiff_export_error)?;
        write_tiff_fields(&mut directory, &interop_fields)?;
        Some(
            directory
                .finish_with_offsets()
                .map_err(tiff_export_error)?
                .offset,
        )
    };
    let exif_pointer = if exif_fields.is_empty() && interop_pointer.is_none() {
        None
    } else {
        let mut directory = encoder.extra_directory().map_err(tiff_export_error)?;
        write_tiff_fields(&mut directory, &exif_fields)?;
        if let Some(pointer) = interop_pointer {
            directory
                .write_tag(tiff::tags::Tag::Unknown(0xA005), pointer)
                .map_err(tiff_export_error)?;
        }
        Some(
            directory
                .finish_with_offsets()
                .map_err(tiff_export_error)?
                .offset,
        )
    };
    let gps_pointer = if gps_fields.is_empty() {
        None
    } else {
        let mut directory = encoder.extra_directory().map_err(tiff_export_error)?;
        write_tiff_fields(&mut directory, &gps_fields)?;
        Some(
            directory
                .finish_with_offsets()
                .map_err(tiff_export_error)?
                .offset,
        )
    };

    let mut image = encoder
        .new_image::<tiff::encoder::colortype::RGB16>(width, height)
        .map_err(tiff_export_error)?;
    if let Some(pointer) = exif_pointer {
        image
            .encoder()
            .write_tag(tiff::tags::Tag::ExifDirectory, pointer)
            .map_err(tiff_export_error)?;
    }
    if let Some(pointer) = gps_pointer {
        image
            .encoder()
            .write_tag(tiff::tags::Tag::GpsDirectory, pointer)
            .map_err(tiff_export_error)?;
    }
    write_tiff_fields(image.encoder(), &tiff_fields)?;
    if let Some(xmp) = xmp {
        image
            .encoder()
            .write_tag(tiff::tags::Tag::Unknown(700), xmp.as_bytes())
            .map_err(tiff_export_error)?;
    }
    image.write_data(rgb16).map_err(tiff_export_error)?;
    Ok(())
}

fn tiff_export_error(error: tiff::TiffError) -> ExportError {
    ExportError::Io(std::io::Error::other(format!(
        "TIFF metadata write failed: {error}"
    )))
}

fn is_ifd_pointer_tag(tag: u16) -> bool {
    matches!(tag, 0x8769 | 0x8825 | 0xA005)
}

fn is_tiff_image_tag(tag: u16) -> bool {
    matches!(
        tag,
        0x0100..=0x0103
            | 0x0106
            | 0x0111
            | 0x0115..=0x0117
            | 0x011C
            | 0x0142..=0x0145
            | 0x0152
            | 0x0201..=0x0202
            | 0x8769
            | 0x8825
    )
}

fn write_tiff_fields<W: Write + Seek, K: tiff::encoder::TiffKind>(
    directory: &mut tiff::encoder::DirectoryEncoder<'_, W, K>,
    fields: &[&Field],
) -> Result<(), ExportError> {
    for field in fields {
        let tag = tiff::tags::Tag::Unknown(field.tag.1);
        let result = match &field.value {
            Value::Byte(values) => directory.write_tag(tag, values.as_slice()),
            Value::Ascii(values) => {
                let Some(value) = values.first() else {
                    continue;
                };
                let value = String::from_utf8_lossy(value);
                let value = value.trim_end_matches('\0');
                if value.is_ascii() && !value.is_empty() {
                    directory.write_tag(tag, value)
                } else {
                    continue;
                }
            }
            Value::Short(values) => directory.write_tag(tag, values.as_slice()),
            Value::Long(values) => directory.write_tag(tag, values.as_slice()),
            Value::Rational(values) => {
                let converted = values
                    .iter()
                    .map(|value| tiff::encoder::Rational {
                        n: value.num,
                        d: value.denom,
                    })
                    .collect::<Vec<_>>();
                directory.write_tag(tag, converted.as_slice())
            }
            Value::SByte(values) => directory.write_tag(tag, values.as_slice()),
            Value::SShort(values) => directory.write_tag(tag, values.as_slice()),
            Value::SLong(values) => directory.write_tag(tag, values.as_slice()),
            Value::SRational(values) => {
                let converted = values
                    .iter()
                    .map(|value| tiff::encoder::SRational {
                        n: value.num,
                        d: value.denom,
                    })
                    .collect::<Vec<_>>();
                directory.write_tag(tag, converted.as_slice())
            }
            Value::Float(values) => directory.write_tag(tag, values.as_slice()),
            Value::Double(values) => directory.write_tag(tag, values.as_slice()),
            Value::Undefined(_, _) | Value::Unknown(_, _, _) => continue,
        };
        result.map_err(tiff_export_error)?;
    }
    Ok(())
}

fn rgba8_to_rgb16(pixels: &[u8], width: u32, height: u32) -> Result<Vec<u16>, ExportError> {
    validate_rgba8(pixels, width, height)?;
    let mut rgb16 = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for px in pixels.as_chunks::<4>().0 {
        rgb16.extend(px[..3].iter().map(|&channel| (channel as u16) * 257));
    }
    Ok(rgb16)
}

fn rgba8_to_linear_rgb16(pixels: &[u8], width: u32, height: u32) -> Result<Vec<u16>, ExportError> {
    validate_rgba8(pixels, width, height)?;
    let mut rgb16 = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for px in pixels.as_chunks::<4>().0 {
        for &channel in &px[..3] {
            let linear = rawsuite_develop_core::srgb_to_linear(channel as f32 / 255.0);
            rgb16.push((linear.clamp(0.0, 1.0) * 65535.0).round() as u16);
        }
    }
    Ok(rgb16)
}

fn validate_rgba8(pixels: &[u8], width: u32, height: u32) -> Result<(), ExportError> {
    let expected = (width as usize) * (height as usize) * 4;
    if pixels.len() != expected {
        return Err(ExportError::InvalidBufferSize {
            expected,
            actual: pixels.len(),
        });
    }
    Ok(())
}

fn raw_metadata_from_source(
    source_path: &Path,
) -> Result<Option<rawler::decoders::RawMetadata>, ExportError> {
    if crate::raw::is_raw_extension(source_path) {
        let raw_source = rawler::rawsource::RawSource::new(source_path).map_err(|e| {
            ExportError::Io(std::io::Error::other(format!(
                "RAW metadata open failed: {e}"
            )))
        })?;
        let decoder = rawler::get_decoder(&raw_source).map_err(|e| {
            ExportError::Io(std::io::Error::other(format!(
                "RAW metadata decoder failed: {e}"
            )))
        })?;
        return decoder
            .raw_metadata(&raw_source, &rawler::decoders::RawDecodeParams::default())
            .map(Some)
            .map_err(|e| {
                ExportError::Io(std::io::Error::other(format!(
                    "RAW metadata read failed: {e}"
                )))
            });
    }

    let Some(exif_bytes) = build_export_exif_bytes(Some(source_path)) else {
        return Ok(None);
    };
    let exif = Reader::new()
        .read_from_container(&mut Cursor::new(exif_bytes))
        .map_err(|e| {
            ExportError::Io(std::io::Error::other(format!(
                "Failed reading source EXIF metadata: {e}"
            )))
        })?;
    let ascii = |tag| {
        exif.get_field(tag, In::PRIMARY)
            .and_then(|field| match &field.value {
                Value::Ascii(values) => values.first(),
                _ => None,
            })
            .map(|value| String::from_utf8_lossy(value).trim_end_matches('\0').to_string())
            .filter(|value| !value.is_empty())
    };
    let rational = |tag| {
        exif.get_field(tag, In::PRIMARY)
            .and_then(|field| match &field.value {
                Value::Rational(values) => values.first(),
                _ => None,
            })
            .map(|value| rawler::formats::tiff::Rational {
                n: value.num,
                d: value.denom,
            })
    };

    let mut metadata = rawler::decoders::RawMetadata {
        make: ascii(Tag::Make).unwrap_or_default(),
        model: ascii(Tag::Model).unwrap_or_default(),
        ..Default::default()
    };
    metadata.exif.date_time_original = ascii(Tag::DateTimeOriginal);
    metadata.exif.create_date = ascii(Tag::DateTimeDigitized);
    metadata.exif.modify_date = ascii(Tag::DateTime);
    metadata.exif.lens_model = ascii(Tag::LensModel);
    metadata.exif.exposure_time = rational(Tag::ExposureTime);
    metadata.exif.fnumber = rational(Tag::FNumber);
    metadata.exif.focal_length = rational(Tag::FocalLength);
    metadata.exif.iso_speed_ratings = exif
        .get_field(Tag::PhotographicSensitivity, In::PRIMARY)
        .and_then(|field| field.value.get_uint(0))
        .and_then(|value| u16::try_from(value).ok());

    if metadata.make.is_empty()
        && metadata.model.is_empty()
        && metadata.exif.date_time_original.is_none()
        && metadata.exif.lens_model.is_none()
    {
        Ok(None)
    } else {
        Ok(Some(metadata))
    }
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
    let exif_bytes = build_export_exif_bytes(Some(source_path)).ok_or_else(|| {
        ExportError::Io(std::io::Error::other("Failed to build export EXIF metadata"))
    })?;
    embed_exif_bytes(output_path, &exif_bytes)
}

/// Copies EXIF metadata from `source_path` into the exported `output_path` (best-effort)
/// and stamps standard RawSuite: Develop EXIF/XMP export metadata.
pub fn copy_exif_from_source(source_path: &Path, output_path: &Path) -> Result<(), ExportError> {
    write_export_metadata(source_path, output_path, None)
}

/// Encodes an RGBA8 buffer to JPEG bytes in memory, downscaling if larger than `max_edge`.
pub fn encode_rgba_jpeg_bytes(
    width: u32,
    height: u32,
    rgba: &[u8],
    max_edge: u32,
    quality: u8,
) -> Result<Vec<u8>, ExportError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| ExportError::Io(std::io::Error::other("buffer size overflow")))?;
    if rgba.len() != expected {
        return Err(ExportError::InvalidBufferSize {
            expected,
            actual: rgba.len(),
        });
    }
    let img = image::RgbaImage::from_raw(width, height, rgba.to_vec())
        .ok_or_else(|| ExportError::Io(std::io::Error::other("invalid rgba buffer")))?;
    let mut rgb = image::DynamicImage::ImageRgba8(img).to_rgb8();
    let max_dim = width.max(height);
    if max_edge > 0 && max_dim > max_edge {
        let scale = max_edge as f32 / max_dim as f32;
        let nw = (width as f32 * scale).round().max(1.0) as u32;
        let nh = (height as f32 * scale).round().max(1.0) as u32;
        rgb = image::imageops::resize(&rgb, nw, nh, image::imageops::FilterType::Triangle);
    }
    let mut out = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(
        &mut out,
        quality.clamp(1, 100),
    );
    encoder
        .encode_image(&rgb)
        .map_err(ExportError::Image)?;
    Ok(out)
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
    fn metadata_aware_exports_preserve_exif_and_xmp_in_jpeg_and_png() {
        let dir = tempdir().unwrap();
        let src_jpg = dir.path().join("source.jpg");
        let out_jpg = dir.path().join("export.jpg");
        let out_png = dir.path().join("export.png");
        let rgba8 = vec![128_u8; 4 * 4 * 4];

        export_image(&rgba8, 4, 4, ExportFormat::Jpeg { quality: 90 }, &src_jpg).unwrap();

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
        let dto = Field {
            tag: Tag::DateTimeOriginal,
            ifd_num: In::PRIMARY,
            value: Value::Ascii(vec![b"2024:05:01 12:34:56".to_vec()]),
        };
        writer.push_field(&make);
        writer.push_field(&model);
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

        export_image_with_metadata(
            &rgba8,
            4,
            4,
            ExportFormat::Jpeg { quality: 90 },
            &out_jpg,
            &src_jpg,
            Some(&dev),
        )
        .unwrap();
        export_image_with_metadata(
            &rgba8,
            4,
            4,
            ExportFormat::Png,
            &out_png,
            &src_jpg,
            Some(&dev),
        )
        .unwrap();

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

    #[test]
    fn metadata_aware_exports_preserve_exif_in_tiff_and_metadata_in_dng() {
        let dir = tempdir().unwrap();
        let source = dir.path().join("source.jpg");
        let tiff = dir.path().join("export.tiff");
        let dng = dir.path().join("export.dng");
        let rgba8 = vec![128_u8; 4 * 4 * 4];

        export_image(&rgba8, 4, 4, ExportFormat::Jpeg { quality: 90 }, &source).unwrap();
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
        let dto = Field {
            tag: Tag::DateTimeOriginal,
            ifd_num: In::PRIMARY,
            value: Value::Ascii(vec![b"2024:05:01 12:34:56".to_vec()]),
        };
        writer.push_field(&make);
        writer.push_field(&model);
        writer.push_field(&dto);
        let mut exif_buf = Cursor::new(Vec::new());
        writer.write(&mut exif_buf, false).unwrap();
        embed_exif_bytes(&source, &exif_buf.into_inner()).unwrap();

        let develop = DevelopParams::default();
        export_image_with_metadata(
            &rgba8,
            4,
            4,
            ExportFormat::Tiff16,
            &tiff,
            &source,
            Some(&develop),
        )
        .unwrap();
        let tiff_exif = Reader::new()
            .read_from_container(&mut BufReader::new(File::open(&tiff).unwrap()))
            .unwrap();
        assert!(
            tiff_exif
                .get_field(Tag::DateTimeOriginal, In::PRIMARY)
                .unwrap()
                .display_value()
                .to_string()
                .contains("2024-05-01")
        );
        assert!(
            tiff_exif
                .get_field(Tag::Make, In::PRIMARY)
                .unwrap()
                .display_value()
                .to_string()
                .contains("SONY")
        );

        let xmp = build_export_xmp_packet(Some(&develop));
        export_image_with_metadata(
            &rgba8,
            4,
            4,
            ExportFormat::Dng,
            &dng,
            &source,
            Some(&develop),
        )
        .unwrap();
        let dng_bytes = std::fs::read(&dng).unwrap();
        assert!(
            dng_bytes
                .windows(xmp.len())
                .any(|window| window == xmp.as_bytes())
        );
        let dng_exif = Reader::new()
            .read_from_container(&mut BufReader::new(File::open(&dng).unwrap()))
            .unwrap();
        assert!(
            dng_exif
                .get_field(Tag::DateTimeOriginal, In::PRIMARY)
                .unwrap()
                .display_value()
                .to_string()
                .contains("2024-05-01")
        );
        assert!(
            dng_exif
                .get_field(Tag::Make, In::PRIMARY)
                .unwrap()
                .display_value()
                .to_string()
                .contains("SONY")
        );
        assert!(
            dng_exif
                .get_field(Tag::Model, In::PRIMARY)
                .unwrap()
                .display_value()
                .to_string()
                .contains("ILCE-7RM5")
        );
    }

    #[test]
    fn crc32_ieee_matches_known_check_value() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(b""), 0);
        assert_eq!(
            crc32_ieee(b"The quick brown fox jumps over the lazy dog"),
            0x414F_A339
        );
    }

    #[test]
    fn export_format_extensions_and_serde_all_variants() {
        assert_eq!(ExportFormat::Jpeg { quality: 1 }.default_extension(), "jpg");
        assert_eq!(ExportFormat::Png.default_extension(), "png");
        assert_eq!(ExportFormat::Tiff16.default_extension(), "tiff");
        assert_eq!(ExportFormat::Dng.default_extension(), "dng");

        for format in [
            ExportFormat::Jpeg { quality: 33 },
            ExportFormat::Png,
            ExportFormat::Tiff16,
            ExportFormat::Dng,
        ] {
            let json = serde_json::to_string(&format).unwrap();
            assert_eq!(serde_json::from_str::<ExportFormat>(&json).unwrap(), format);
        }
    }

    #[test]
    fn export_image_buffer_mismatch_reports_expected_and_actual() {
        let dir = tempdir().unwrap();
        let out = dir.path().join("bad.jpg");
        let err = export_image(&[0u8; 4], 2, 2, ExportFormat::Png, &out)
            .expect_err("short buffer rejected");
        assert!(matches!(
            err,
            ExportError::InvalidBufferSize {
                expected: 16,
                actual: 4
            }
        ));
        assert_eq!(err.to_string(), "invalid buffer size: expected 16 elements, got 4");
        assert!(!out.exists(), "no file is created on mismatch");

        let big = dir.path().join("bad16.tiff");
        let err = export_image_u16(&[0u16; 3], 2, 2, ExportFormat::Tiff16, &big)
            .expect_err("short u16 buffer rejected");
        match err {
            ExportError::InvalidBufferSize { expected, actual } => {
                assert_eq!((expected, actual), (16, 3));
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert!(!big.exists());
    }

    #[test]
    fn export_image_creates_parent_directories() {
        let dir = tempdir().unwrap();
        let nested = dir.path().join("a/b/c/out.jpg");
        let rgba8 = vec![90u8; 2 * 2 * 4];
        export_image(&rgba8, 2, 2, ExportFormat::Jpeg { quality: 80 }, &nested)
            .expect("nested export");
        assert!(nested.is_file());
        assert!(std::fs::metadata(&nested).unwrap().len() > 0);
    }

    #[test]
    fn bytemuck_cast_u16_slice_is_native_endian_bytes() {
        let values = [0x1234u16, 0xABCD, 0x0000, 0xFFFF];
        let bytes = bytemuck_cast_u16_slice(&values);
        assert_eq!(bytes.len(), 8);
        let mut expected = Vec::new();
        for v in values {
            expected.extend_from_slice(&v.to_ne_bytes());
        }
        assert_eq!(bytes, expected.as_slice());
        assert!(bytemuck_cast_u16_slice(&[]).is_empty());
    }

    #[test]
    fn should_copy_exif_field_develop_filter_matrix() {
        let field = |tag: Tag, ifd_num: In, value: Value| Field {
            tag,
            ifd_num,
            value,
        };
        let ascii = |s: &str| Value::Ascii(vec![s.as_bytes().to_vec()]);

        assert!(should_copy_exif_field(&field(Tag::Make, In::PRIMARY, ascii("SONY"))));
        assert!(should_copy_exif_field(&field(
            Tag::DateTimeOriginal,
            In::PRIMARY,
            ascii("2024:05:01 12:34:56")
        )));

        assert!(!should_copy_exif_field(&field(
            Tag::Make,
            In::THUMBNAIL,
            ascii("SONY")
        )));

        // Develop stamps its own Software/DateTime/Orientation on export, so
        // source values are filtered along with the structural tags.
        for tag in [
            Tag::ImageWidth,
            Tag::ImageLength,
            Tag::BitsPerSample,
            Tag::Compression,
            Tag::PhotometricInterpretation,
            Tag::StripOffsets,
            Tag::SamplesPerPixel,
            Tag::RowsPerStrip,
            Tag::StripByteCounts,
            Tag::PlanarConfiguration,
            Tag::TileOffsets,
            Tag::TileByteCounts,
            Tag::JPEGInterchangeFormat,
            Tag::JPEGInterchangeFormatLength,
            Tag::MakerNote,
            Tag::Orientation,
            Tag::XResolution,
            Tag::YResolution,
            Tag::ResolutionUnit,
            Tag::Software,
            Tag::DateTime,
        ] {
            assert!(
                !should_copy_exif_field(&field(tag, In::PRIMARY, Value::Short(vec![1]))),
                "{tag:?} must be filtered"
            );
        }

        assert!(!should_copy_exif_field(&field(
            Tag::Make,
            In::PRIMARY,
            Value::Undefined(vec![0u8; 257], 0)
        )));
        assert!(should_copy_exif_field(&field(
            Tag::Make,
            In::PRIMARY,
            Value::Undefined(vec![0u8; 256], 0)
        )));
    }

    #[test]
    fn build_export_exif_bytes_without_source_is_minimal_and_valid() {
        let bytes = build_export_exif_bytes(None).expect("minimal exif bytes");
        let parsed = Reader::new()
            .read_from_container(&mut Cursor::new(bytes))
            .expect("minimal exif parses");
        assert!(parsed
            .get_field(Tag::Software, In::PRIMARY)
            .unwrap()
            .display_value()
            .to_string()
            .contains("RawSuite: Develop"));
        assert_eq!(
            parsed
                .get_field(Tag::Orientation, In::PRIMARY)
                .and_then(|f| f.value.get_uint(0)),
            Some(1)
        );
        assert!(parsed.get_field(Tag::DateTime, In::PRIMARY).is_some());

        // A missing source behaves exactly like no source.
        let dir = tempdir().unwrap();
        let missing = dir.path().join("nope.arw");
        let from_missing = extract_clean_exif_bytes(&missing).expect("missing -> minimal");
        let reparsed = Reader::new()
            .read_from_container(&mut Cursor::new(from_missing))
            .unwrap();
        assert!(reparsed.get_field(Tag::Software, In::PRIMARY).is_some());
    }

    #[test]
    fn build_export_xmp_packet_without_develop_omits_crs_attrs() {
        let xml = build_export_xmp_packet(None);
        assert!(xml.starts_with("<?xpacket begin=\"\u{feff}\""));
        assert!(xml.ends_with("<?xpacket end=\"w\"?>"));
        assert!(xml.contains("xmp:CreatorTool=\"RawSuite: Develop"));
        assert!(xml.contains("xmpMM:History"));
        assert!(xml.contains("xmp:ModifyDate="));
        assert!(!xml.contains("crs:Exposure2012"), "no develop -> no crs attrs");
        assert!(!xml.contains("rawsuite:AiDenoiseEnabled"));
    }

    #[test]
    fn build_export_xmp_packet_with_develop_emits_formatted_attrs() {
        let dev = rawsuite_develop_core::DevelopParams {
            exposure: -1.25,
            ai_denoise: rawsuite_develop_core::AiDenoiseParams {
                enabled: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let xml = build_export_xmp_packet(Some(&dev));
        assert!(xml.contains("crs:Temperature=\"5500\""), "{xml}");
        assert!(xml.contains("crs:Exposure2012=\"-1.25\""), "{xml}");
        assert!(xml.contains("crs:Contrast2012=\"+0\""), "{xml}");
        assert!(xml.contains("rawsuite:AiDenoiseEnabled=\"true\""), "{xml}");
        assert!(xml.contains("rawsuite:AiSharpenEnabled=\"false\""), "{xml}");
    }

    #[test]
    fn embed_exif_and_xmp_no_ops_leave_files_unchanged() {
        let dir = tempdir().unwrap();
        let rgba8 = vec![140u8; 2 * 2 * 4];
        let jpg = dir.path().join("a.jpg");
        let png = dir.path().join("a.png");
        let tiff = dir.path().join("a.tiff");
        export_image(&rgba8, 2, 2, ExportFormat::Jpeg { quality: 85 }, &jpg).unwrap();
        export_image(&rgba8, 2, 2, ExportFormat::Png, &png).unwrap();
        export_image(&rgba8, 2, 2, ExportFormat::Tiff16, &tiff).unwrap();
        let fake_jpg = dir.path().join("fake.jpg");
        std::fs::write(&fake_jpg, b"not a jpeg").unwrap();
        let fake_png = dir.path().join("fake.png");
        std::fs::write(&fake_png, vec![0u8; 64]).unwrap();

        let files: Vec<(std::path::PathBuf, Vec<u8>)> = [&jpg, &png, &tiff, &fake_jpg, &fake_png]
            .iter()
            .map(|p| (p.to_path_buf(), std::fs::read(p).unwrap()))
            .collect();

        // Empty EXIF / unsupported extension / bogus contents: silent no-ops.
        embed_exif_bytes(&jpg, &[]).unwrap();
        embed_exif_bytes(&tiff, &[0xAA; 32]).unwrap();
        embed_exif_bytes(&fake_jpg, &[0xAA; 32]).unwrap();
        embed_exif_bytes(&fake_png, &[0xAA; 32]).unwrap();
        embed_exif_bytes(&jpg, &vec![0u8; 70_000]).unwrap();

        // XMP: unsupported ext, fake contents, oversized JPEG payload.
        embed_xmp_bytes(&tiff, "<x/>").unwrap();
        embed_xmp_bytes(&fake_jpg, "<x/>").unwrap();
        embed_xmp_bytes(&fake_png, "<x/>").unwrap();
        embed_xmp_bytes(&jpg, &"x".repeat(70_000)).unwrap();

        for (path, before) in &files {
            assert_eq!(&std::fs::read(path).unwrap(), before, "{} changed", path.display());
        }

        // Missing JPEG/PNG output files surface an IO error from embed_*.
        assert!(embed_exif_bytes(&dir.path().join("gone.jpg"), &[1, 2, 3]).is_err());
        assert!(embed_xmp_bytes(&dir.path().join("gone.png"), "<x/>").is_err());
    }

    #[test]
    fn copy_exif_from_missing_source_still_succeeds() {
        let dir = tempdir().unwrap();
        let out = dir.path().join("out.jpg");
        let rgba8 = vec![70u8; 2 * 2 * 4];
        export_image(&rgba8, 2, 2, ExportFormat::Jpeg { quality: 85 }, &out).unwrap();
        copy_exif_from_source(&dir.path().join("missing.arw"), &out)
            .expect("missing source still stamps export metadata");
        let parsed = Reader::new()
            .read_from_container(&mut BufReader::new(File::open(&out).unwrap()))
            .unwrap();
        assert!(parsed.get_field(Tag::Software, In::PRIMARY).is_some());
    }
}
