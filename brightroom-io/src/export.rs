use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::tiff::TiffEncoder;
use image::{ExtendedColorType, ImageEncoder};
use serde::{Deserialize, Serialize};

use crate::error::ExportError;

/// Supported output export formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExportFormat {
    Jpeg { quality: u8 },
    Png,
    Tiff16,
}

impl ExportFormat {
    pub fn default_extension(&self) -> &'static str {
        match self {
            Self::Jpeg { .. } => "jpg",
            Self::Png => "png",
            Self::Tiff16 => "tiff",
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

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let file = File::create(output_path)?;
    let writer = BufWriter::new(file);

    match format {
        ExportFormat::Jpeg { quality } => {
            let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
            for px in pixels_rgba8.chunks_exact(4) {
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
            for px in pixels_rgba8.chunks_exact(4) {
                rgb16.push((px[0] as u16) * 257);
                rgb16.push((px[1] as u16) * 257);
                rgb16.push((px[2] as u16) * 257);
            }
            return export_rgb16_tiff(&rgb16, width, height, output_path);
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
            for px in pixels_rgba16.chunks_exact(4) {
                rgb16.extend_from_slice(&px[..3]);
            }
            export_rgb16_tiff(&rgb16, width, height, output_path)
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

fn export_rgb16_tiff(
    rgb16: &[u16],
    width: u32,
    height: u32,
    output_path: &Path,
) -> Result<(), ExportError> {
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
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

        let ser = serde_json::to_string(&ExportFormat::Jpeg { quality: 90 }).unwrap();
        let de: ExportFormat = serde_json::from_str(&ser).unwrap();
        assert_eq!(de, ExportFormat::Jpeg { quality: 90 });
    }
}
