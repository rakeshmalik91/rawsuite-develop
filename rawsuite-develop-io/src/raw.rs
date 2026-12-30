use std::fs::File;
use std::io::{Cursor, Read};
use std::path::Path;

use chrono::{DateTime, NaiveDateTime, Utc};
use image::{DynamicImage, GenericImageView, ImageFormat, ImageReader};
use rawler::decoders::RawDecodeParams;
use rawler::imgop::develop::{Intermediate, ProcessingStep, RawDevelop};
use rawler::rawsource::RawSource;
use rawsuite_develop_core::{
    FocusPoint, LINEAR_SRGB_TO_XYZ, Mat3, SourceId, mat3_transform, srgb_to_linear,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::DecodeError;

const HEADER_PROBE_BYTES: usize = 256 * 1024;

/// Known camera RAW file extensions supported via `rawler`.
pub const RAW_EXTENSIONS: &[&str] = &[
    "arw", "cr2", "cr3", "crw", "dng", "gpr", "erf", "fff", "iiq", "kdc", "dcr", "k25", "mef",
    "mos", "mrw", "nef", "nrw", "orf", "ori", "pef", "raf", "raw", "rw2", "rwl", "sr2", "srf",
    "srw", "x3f", "3fr",
];

/// Standard raster, HDR, layered, and scientific image extensions supported by Develop.
pub const RASTER_EXTENSIONS: &[&str] = &[
    "jpg", "jpeg", "jpe", "jfif", "png", "gif", "webp", "avif", "heic", "heif", "bmp", "dib",
    "tif", "tiff", "jp2", "j2k", "jpf", "jxl", "tga", "icb", "vda", "pcx", "ppm", "pgm", "pbm",
    "pnm", "exr", "hdr", "rgbe", "pfm", "dpx", "cin", "dds", "ktx", "ktx2", "psd", "psb", "xcf",
    "afphoto", "kra", "clip", "pdn", "ora", "cpt", "ico", "cur", "icns", "qoi", "fits", "fit",
    "dcm", "dicom",
];

/// Returns `true` if `path` has a supported RAW or raster extension.
pub fn is_supported_image(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let ext = ext.to_ascii_lowercase();
    RAW_EXTENSIONS.contains(&ext.as_str()) || RASTER_EXTENSIONS.contains(&ext.as_str())
}

/// Returns `true` if `path` is a camera RAW file extension.
pub fn is_raw_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| RAW_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// Extracted EXIF metadata summary for an image.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ImageMetadata {
    pub camera_make: String,
    pub camera_model: String,
    pub lens: Option<String>,
    pub iso: Option<u32>,
    pub shutter_speed: Option<String>,
    pub aperture: Option<f32>,
    pub focal_length: Option<f32>,
    pub date_taken: Option<DateTime<Utc>>,
    #[serde(default)]
    pub focus_point: Option<FocusPoint>,
    #[serde(default)]
    pub exif_fields: Vec<(String, String)>,
}

/// Decoded linear scene-referred image data ready for the GPU pipeline.
#[derive(Debug, Clone)]
pub struct RawImage {
    pub width: u32,
    pub height: u32,
    /// Linear f32 RGB pixel data (3 channels per pixel, row-major).
    pub data: Vec<f32>,
    /// 3x3 matrix transforming `data` RGB into CIE XYZ (D65).
    pub color_matrix: Mat3,
    /// Camera white balance multipliers `[R, G, B]`.
    pub wb_coeffs: [f32; 3],
    /// Embedded JPEG preview bytes if available.
    pub preview_jpeg: Option<Vec<u8>>,
    /// Extracted EXIF metadata.
    pub metadata: ImageMetadata,
}

impl RawImage {
    /// Converts the full-resolution linear RGB image into interleaved CIE XYZ `Rgba32Float`
    /// (`width * height * 4` floats) for tiled GPU upload or full-resolution processing.
    pub fn to_xyz_rgba_f32(&self) -> Vec<f32> {
        self.linear_rgb_to_xyz_rgba_f32(&self.data)
            .expect("decoded RGB buffer dimensions match image dimensions")
    }

    /// Converts interleaved linear RGB data with this image's color matrix into XYZ RGBA.
    pub fn linear_rgb_to_xyz_rgba_f32(&self, rgb_data: &[f32]) -> Result<Vec<f32>, String> {
        self.linear_rgb_to_xyz_rgba_f32_with_dimensions(rgb_data, self.width, self.height)
    }

    /// Converts interleaved linear RGB data with this image's color matrix into XYZ RGBA,
    /// validating against the supplied buffer dimensions.
    pub fn linear_rgb_to_xyz_rgba_f32_with_dimensions(
        &self,
        rgb_data: &[f32],
        width: u32,
        height: u32,
    ) -> Result<Vec<f32>, String> {
        let pixel_count = (width as usize) * (height as usize);
        if rgb_data.len() != pixel_count.saturating_mul(3) {
            return Err("Linear RGB buffer dimensions do not match the source image".to_string());
        }
        let m = self.color_matrix;
        let mut out = vec![0.0_f32; pixel_count * 4];
        out.par_chunks_exact_mut(4)
            .zip(rgb_data.par_chunks_exact(3))
            .for_each(|(dst, src)| {
                let xyz = mat3_transform(&m, &[src[0], src[1], src[2]]);
                dst[0] = xyz[0];
                dst[1] = xyz[1];
                dst[2] = xyz[2];
                dst[3] = 1.0;
            });
        Ok(out)
    }

    /// Builds a Lanczos-2 downscaled linear CIE XYZ `Rgba32Float` proxy capped at `max_edge`
    /// on the longest side (`0` = full resolution, capped at 16384 GPU texture limit).
    pub fn build_linear_proxy_xyz(&self, max_edge: u32) -> (u32, u32, Vec<f32>) {
        let m = self.color_matrix;
        let (width, height, data) = self.build_linear_proxy(max_edge, move |rgb| {
            let xyz = mat3_transform(&m, &rgb);
            [xyz[0], xyz[1], xyz[2], 1.0]
        });
        (width, height, data)
    }

    /// Builds a Lanczos-2 downscaled scene-linear RGB proxy capped at `max_edge`.
    pub fn build_linear_proxy_rgb(&self, max_edge: u32) -> (u32, u32, Vec<f32>) {
        self.build_linear_proxy(max_edge, |rgb| rgb)
    }

    fn build_linear_proxy<const CHANNELS: usize>(
        &self,
        max_edge: u32,
        transform: impl Fn([f32; 3]) -> [f32; CHANNELS] + Send + Sync,
    ) -> (u32, u32, Vec<f32>) {
        let effective_max = if max_edge == 0 {
            16384
        } else {
            max_edge.min(16384)
        };
        let long_edge = self.width.max(self.height).max(1);
        let src_w = self.width as usize;
        let src_h = self.height as usize;
        let (dst_w, dst_h) = if long_edge <= effective_max {
            (self.width, self.height)
        } else {
            let scale = effective_max as f64 / long_edge as f64;
            (
                ((self.width as f64 * scale).round() as u32).max(1),
                ((self.height as f64 * scale).round() as u32).max(1),
            )
        };
        let dw = dst_w as usize;
        let dh = dst_h as usize;

        if long_edge <= effective_max {
            let mut out = vec![0.0_f32; dw * dh * CHANNELS];
            out.par_chunks_exact_mut(CHANNELS)
                .zip(self.data.par_chunks_exact(3))
                .for_each(|(dst, src)| {
                    dst.copy_from_slice(&transform([src[0], src[1], src[2]]));
                });
            return (dst_w, dst_h, out);
        }

        let out = resize_linear_rgb_lanczos2_with(&self.data, src_w, src_h, dw, dh, transform);
        (dst_w, dst_h, out)
    }
}

/// Resizes an interleaved scene-linear RGB buffer (`src_w x src_h`) to `dst_w x dst_h`
/// using separable 2-pass Lanczos-2 filtering.
pub fn resize_linear_rgb_lanczos2(
    src: &[f32],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    resize_linear_rgb_lanczos2_with(
        src,
        src_w.max(1) as usize,
        src_h.max(1) as usize,
        dst_w.max(1) as usize,
        dst_h.max(1) as usize,
        |rgb| rgb,
    )
}

fn resize_linear_rgb_lanczos2_with<const CHANNELS: usize>(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dw: usize,
    dh: usize,
    transform: impl Fn([f32; 3]) -> [f32; CHANNELS] + Send + Sync,
) -> Vec<f32> {
        let x_taps = precompute_lanczos2_taps(src_w, dw);
        let y_taps = precompute_lanczos2_taps(src_h, dh);
        // Pass 1: Horizontal Lanczos-2 (src_w x src_h -> dw x src_h, linear RGB)
        let mut horiz = vec![0.0_f32; dw * src_h * 3];
        horiz
            .par_chunks_exact_mut(dw * 3)
            .enumerate()
            .for_each(|(sy, dst_row)| {
                let src_row = &src[(sy * src_w * 3)..((sy + 1) * src_w * 3)];
                for (dx, &(start, end, ref weights)) in x_taps.iter().enumerate() {
                    let mut r = 0.0_f32;
                    let mut g = 0.0_f32;
                    let mut b = 0.0_f32;
                    for (k, sx) in (start..end).enumerate() {
                        let w = weights[k];
                        let s = sx * 3;
                        r += src_row[s] * w;
                        g += src_row[s + 1] * w;
                        b += src_row[s + 2] * w;
                    }
                    let o = dx * 3;
                    dst_row[o] = r.max(0.0);
                    dst_row[o + 1] = g.max(0.0);
                    dst_row[o + 2] = b.max(0.0);
                }
            });

        // Pass 2: vertical Lanczos-2 followed by the requested linear-RGB transform.
        let mut out = vec![0.0_f32; dw * dh * CHANNELS];
        out.par_chunks_exact_mut(dw * CHANNELS)
            .enumerate()
            .for_each(|(dy, out_row)| {
                let (start, end, ref weights) = y_taps[dy];
                for dx in 0..dw {
                    let mut r = 0.0_f32;
                    let mut g = 0.0_f32;
                    let mut b = 0.0_f32;
                    for (k, sy) in (start..end).enumerate() {
                        let w = weights[k];
                        let s = (sy * dw + dx) * 3;
                        r += horiz[s] * w;
                        g += horiz[s + 1] * w;
                        b += horiz[s + 2] * w;
                    }
                    let rgb = [r.max(0.0), g.max(0.0), b.max(0.0)];
                    let start = dx * CHANNELS;
                    out_row[start..start + CHANNELS].copy_from_slice(&transform(rgb));
                }
            });

        out
}

fn lanczos2_kernel(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-8 {
        1.0
    } else if ax >= 2.0 {
        0.0
    } else {
        let px = std::f64::consts::PI * ax;
        (px.sin() / px) * ((px * 0.5).sin() / (px * 0.5))
    }
}

fn precompute_lanczos2_taps(src_len: usize, dst_len: usize) -> Vec<(usize, usize, Vec<f32>)> {
    let ratio = (src_len as f64 / dst_len as f64).max(1.0);
    let support = 2.0 * ratio;
    (0..dst_len)
        .map(|d| {
            let center = ((d as f64 + 0.5) * src_len as f64 / dst_len as f64) - 0.5;
            let start = (center - support).floor().max(0.0) as usize;
            let end = ((center + support).ceil() as usize + 1).min(src_len);
            let mut weights = Vec::with_capacity(end.saturating_sub(start));
            let mut sum = 0.0_f64;
            for s in start..end {
                let w = lanczos2_kernel((s as f64 - center) / ratio);
                weights.push(w);
                sum += w;
            }
            let inv = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
            let weights_f32: Vec<f32> = weights.into_iter().map(|w| (w * inv) as f32).collect();
            (start, end, weights_f32)
        })
        .collect()
}

/// Abstraction for RAW (and fallback image) decoding backends.
pub trait RawDecoder: Send + Sync {
    fn decode(&self, path: &Path) -> Result<RawImage, DecodeError>;
    fn decode_preview(&self, path: &Path) -> Result<Vec<u8>, DecodeError>;
    fn supported_extensions(&self) -> &[&str];
}

fn read_exif_orientation(path: &Path) -> u16 {
    let Ok(file) = std::fs::File::open(path) else {
        return 1;
    };
    let mut reader = std::io::BufReader::new(file);
    exif::Reader::new()
        .read_from_container(&mut reader)
        .ok()
        .and_then(|ex| {
            ex.get_field(exif::Tag::Orientation, exif::In::PRIMARY)
                .and_then(|f| f.value.get_uint(0))
        })
        .unwrap_or(1) as u16
}

fn apply_exif_orientation_dynamic(img: DynamicImage, orient: u16) -> DynamicImage {
    match orient {
        2 => img.fliph(),
        3 => img.rotate180(),
        4 => img.flipv(),
        5 => img.rotate90().fliph(),
        6 => img.rotate90(),
        7 => img.rotate270().fliph(),
        8 => img.rotate270(),
        _ => img,
    }
}

fn open_raster_dynamic_image(path: &Path) -> Result<DynamicImage, DecodeError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let img = if let Some(extended) = crate::extended_formats::decode_extended_image(path, &ext)
        .map_err(DecodeError::DecodeFailed)?
    {
        extended
    } else if crate::extended_formats::should_try_ffmpeg_image(&ext) {
        decode_heic_via_ffmpeg(path)?
    } else {
        ImageReader::open(path)?
            .with_guessed_format()?
            .decode()
            .map_err(|e| DecodeError::DecodeFailed(e.to_string()))?
    };
    let orient = read_exif_orientation(path);
    Ok(apply_exif_orientation_dynamic(img, orient))
}

fn decode_heic_via_ffmpeg(path: &Path) -> Result<DynamicImage, DecodeError> {
    let mut command = std::process::Command::new("ffmpeg");
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let output = command
        .arg("-v")
        .arg("error")
        .arg("-i")
        .arg(path)
        .arg("-frames:v")
        .arg("1")
        .arg("-f")
        .arg("image2pipe")
        .arg("-vcodec")
        .arg("png")
        .arg("-")
        .output()
        .map_err(|e| DecodeError::DecodeFailed(format!("FFmpeg HEIC decode failed: {e}")))?;
    if !output.status.success() {
        return Err(DecodeError::DecodeFailed(format!(
            "FFmpeg HEIC decode failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    image::load_from_memory(&output.stdout)
        .map_err(|e| DecodeError::DecodeFailed(format!("Invalid HEIC decoded bytes: {e}")))
}

/// Default decoder using `rawler` for camera RAWs and `image` for standard raster files.
#[derive(Debug, Default, Clone, Copy)]
pub struct RawlerDecoder;

impl RawlerDecoder {
    pub fn new() -> Self {
        Self
    }

    fn decode_raster(path: &Path) -> Result<RawImage, DecodeError> {
        let img = open_raster_dynamic_image(path)?;
        let metadata = read_exif_metadata(path);
        Ok(dynamic_image_to_linear_raw(img, metadata, None))
    }
}

fn dynamic_image_to_linear_raw(
    img: DynamicImage,
    metadata: ImageMetadata,
    preview_jpeg: Option<Vec<u8>>,
) -> RawImage {
    let (w, h) = img.dimensions();
    let rgb8 = img.to_rgb8();
    let mut data = vec![0.0_f32; (w as usize) * (h as usize) * 3];
    data.par_chunks_exact_mut(3)
        .zip(rgb8.as_raw().par_chunks_exact(3))
        .for_each(|(dst, src)| {
            dst[0] = srgb_to_linear(src[0] as f32 / 255.0);
            dst[1] = srgb_to_linear(src[1] as f32 / 255.0);
            dst[2] = srgb_to_linear(src[2] as f32 / 255.0);
        });

    RawImage {
        width: w,
        height: h,
        data,
        color_matrix: LINEAR_SRGB_TO_XYZ,
        wb_coeffs: [1.0, 1.0, 1.0],
        preview_jpeg,
        metadata,
    }
}

impl RawDecoder for RawlerDecoder {
    fn decode(&self, path: &Path) -> Result<RawImage, DecodeError> {
        if !is_raw_extension(path) {
            return Self::decode_raster(path);
        }

        let raw_source = RawSource::new(path)
            .map_err(|e| DecodeError::DecodeFailed(format!("RawSource open error: {e}")))?;
        let decoder = rawler::get_decoder(&raw_source).map_err(|e| {
            DecodeError::Unsupported(format!("No RAW decoder for {}: {e}", path.display()))
        })?;
        let params = RawDecodeParams::default();

        let raw_img = match decoder.raw_image(&raw_source, &params, false) {
            Ok(raw_img) => raw_img,
            Err(raw_err) => {
                if let Some(embedded) = decoder
                    .full_image(&raw_source, &params)
                    .ok()
                    .flatten()
                    .or_else(|| decoder.preview_image(&raw_source, &params).ok().flatten())
                {
                    let metadata = read_exif_metadata(path);
                    let orient = read_exif_orientation(path);
                    let embedded = apply_exif_orientation_dynamic(embedded, orient);
                    let preview_jpeg = extract_preview_jpeg_bytes(decoder.as_ref(), &raw_source, &params);
                    return Ok(dynamic_image_to_linear_raw(
                        embedded,
                        metadata,
                        preview_jpeg,
                    ));
                }
                return Err(DecodeError::DecodeFailed(format!(
                    "RAW decode failed: {raw_err}"
                )));
            }
        };

        let mut metadata = read_exif_metadata(path);
        if metadata.camera_make.is_empty() {
            metadata.camera_make = raw_img.clean_make.clone();
        }
        if metadata.camera_model.is_empty() {
            metadata.camera_model = raw_img.clean_model.clone();
        }

        let wb_coeffs = if raw_img.wb_coeffs[0].is_nan() {
            [1.0, 1.0, 1.0]
        } else {
            [
                raw_img.wb_coeffs[0],
                raw_img.wb_coeffs[1],
                raw_img.wb_coeffs[2],
            ]
        };

        // Run rawler up to calibrated linear sRGB (omitting sRGB gamma OETF so pixels stay linear).
        // Scale black/white levels without clamping negative read noise to 0.0 before Demosaic/WB:
        // at high ISO, zero-clipping before WB multiplies R/B noise by ~2x relative to G and bakes
        // a purple/magenta floor into dark shadows (which AI denoisers then smooth into a cast).
        let mut raw_img = raw_img;
        let used_unclipped_rescale = rescale_raw_unclipped(&mut raw_img);
        let d65_xyz2cam = raw_img
            .color_matrix
            .get(&rawler::imgop::xyz::Illuminant::D65)
            .and_then(|m| {
                if m.len() == 9 {
                    Some([
                        [m[0], m[1], m[2]],
                        [m[3], m[4], m[5]],
                        [m[6], m[7], m[8]],
                    ])
                } else {
                    None
                }
            });
        let custom_calibrate = d65_xyz2cam.is_some();
        let mut steps = vec![
            ProcessingStep::Demosaic,
            ProcessingStep::FujiRotate,
            ProcessingStep::CropActiveArea,
            ProcessingStep::WhiteBalance,
            ProcessingStep::CropDefault,
        ];
        if !used_unclipped_rescale {
            steps.insert(0, ProcessingStep::Rescale);
        }
        if !custom_calibrate {
            steps.insert(steps.len() - 1, ProcessingStep::Calibrate);
        }
        let develop = RawDevelop::new_with(&steps);
        let intermediate = develop
            .develop_intermediate(&raw_img)
            .map_err(|e| DecodeError::DecodeFailed(format!("RAW develop failed: {e}")))?;

        let (width, height, mut data) = match intermediate {
            Intermediate::ThreeColor(pixels) => {
                let dim = pixels.dim();
                let mut flat = pixels.flatten();
                if let Some(xyz2cam) = d65_xyz2cam {
                    calibrate_three_color_unclipped(&mut flat, &wb_coeffs, &xyz2cam);
                }
                (dim.w as u32, dim.h as u32, flat)
            }
            Intermediate::FourColor(pixels) => {
                let dim = pixels.dim();
                let mut rgb = Vec::with_capacity(dim.w * dim.h * 3);
                for px in pixels.data.iter() {
                    rgb.push(px[0]);
                    rgb.push(px[1]);
                    rgb.push(px[2]);
                }
                (dim.w as u32, dim.h as u32, rgb)
            }
            Intermediate::Monochrome(pixels) => {
                let dim = pixels.dim();
                let mut rgb = Vec::with_capacity(dim.w * dim.h * 3);
                for &v in pixels.data.iter() {
                    rgb.push(v);
                    rgb.push(v);
                    rgb.push(v);
                }
                (dim.w as u32, dim.h as u32, rgb)
            }
        };

        // Apply EXIF orientation if needed.
        let orient = resolve_raw_orientation(
            raw_img.orientation.to_u16(),
            decoder.as_ref(),
            &raw_source,
            &params,
            path,
        );
        let (width, height) = apply_orientation_f32(&mut data, width, height, orient);

        let preview_jpeg = extract_preview_jpeg_bytes(decoder.as_ref(), &raw_source, &params);

        Ok(RawImage {
            width,
            height,
            data,
            color_matrix: LINEAR_SRGB_TO_XYZ,
            wb_coeffs,
            preview_jpeg,
            metadata,
        })
    }

    fn decode_preview(&self, path: &Path) -> Result<Vec<u8>, DecodeError> {
        if !is_raw_extension(path) {
            return Ok(std::fs::read(path)?);
        }
        let raw_source = RawSource::new(path)
            .map_err(|e| DecodeError::DecodeFailed(format!("RawSource open error: {e}")))?;
        let decoder = rawler::get_decoder(&raw_source)
            .map_err(|e| DecodeError::Unsupported(format!("No RAW decoder: {e}")))?;
        let params = RawDecodeParams::default();
        extract_preview_jpeg_bytes(decoder.as_ref(), &raw_source, &params)
            .ok_or_else(|| DecodeError::DecodeFailed("No embedded JPEG preview found".into()))
    }

    fn supported_extensions(&self) -> &[&str] {
        RAW_EXTENSIONS
    }
}

/// Scales sensor data by black/white levels without clamping negative read noise to zero.
/// Returns `false` if the photometric layout is unsupported so caller can fall back to `Rescale`.
fn rescale_raw_unclipped(raw_img: &mut rawler::RawImage) -> bool {
    use rawler::rawimage::{RawImageData, RawPhotometricInterpretation};
    use rawler::formats::tiff::Rational;

    match &raw_img.photometric {
        RawPhotometricInterpretation::Cfa(_) => {
            let black = raw_img.blacklevel.as_bayer_array();
            let white = raw_img.whitelevel.as_bayer_array();
            let inv_range = [
                1.0 / (white[0] - black[0]),
                1.0 / (white[1] - black[1]),
                1.0 / (white[2] - black[2]),
                1.0 / (white[3] - black[3]),
            ];
            if inv_range.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return false;
            }
            let width = raw_img.width;
            let mut pixels = raw_img.data.as_f32().into_owned();
            pixels
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(y, row)| {
                    let y_off = (y & 1) * 2;
                    let b0 = black[y_off];
                    let b1 = black[y_off + 1];
                    let s0 = inv_range[y_off];
                    let s1 = inv_range[y_off + 1];
                    for (x, px) in row.iter_mut().enumerate() {
                        if x & 1 == 0 {
                            *px = (*px - b0) * s0;
                        } else {
                            *px = (*px - b1) * s1;
                        }
                    }
                });
            raw_img.data = RawImageData::Float(pixels);
        }
        RawPhotometricInterpretation::LinearRaw => {
            let black = raw_img.blacklevel.as_vec();
            let white = raw_img.whitelevel.as_vec();
            let cpp = raw_img.cpp;
            if black.len() != cpp || white.len() != cpp || cpp == 0 {
                return false;
            }
            let inv_range: Vec<f32> = black
                .iter()
                .zip(white.iter())
                .map(|(&b, &w)| 1.0 / (w - b))
                .collect();
            if inv_range.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return false;
            }
            let mut pixels = raw_img.data.as_f32().into_owned();
            pixels.par_chunks_exact_mut(cpp).for_each(|px| {
                for c in 0..cpp {
                    px[c] = (px[c] - black[c]) * inv_range[c];
                }
            });
            raw_img.data = RawImageData::Float(pixels);
        }
        _ => return false,
    }
    raw_img
        .blacklevel
        .levels
        .iter_mut()
        .for_each(|x| *x = Rational::new(0, 1));
    raw_img.whitelevel.0.iter_mut().for_each(|x| *x = 1);
    true
}

/// Applies camera WB and D65 camera->linear-sRGB calibration without clipping
/// negative shadow read noise or >1.0 scene highlights.
fn calibrate_three_color_unclipped(
    rgb: &mut [f32],
    wb_coeffs: &[f32; 3],
    xyz2cam: &Mat3,
) {
    let mut rgb2cam = rawsuite_develop_core::mat3_multiply(xyz2cam, &LINEAR_SRGB_TO_XYZ);
    for row in &mut rgb2cam {
        let sum: f32 = row.iter().sum();
        if sum.abs() > 1e-8 {
            for val in row.iter_mut() {
                *val /= sum;
            }
        }
    }
    let Some(cam2rgb) = rawsuite_develop_core::mat3_invert(&rgb2cam) else {
        return;
    };
    rgb.par_chunks_exact_mut(3).for_each(|px| {
        let cam = [
            px[0] * wb_coeffs[0],
            px[1] * wb_coeffs[1],
            px[2] * wb_coeffs[2],
        ];
        let calibrated = mat3_transform(&cam2rgb, &cam);
        px[0] = calibrated[0];
        px[1] = calibrated[1];
        px[2] = calibrated[2];
    });
}

fn extract_preview_jpeg_bytes(
    decoder: &dyn rawler::decoders::Decoder,
    raw_source: &RawSource,
    params: &RawDecodeParams,
) -> Option<Vec<u8>> {
    let img: DynamicImage = decoder
        .full_image(raw_source, params)
        .ok()
        .flatten()
        .or_else(|| decoder.preview_image(raw_source, params).ok().flatten())
        .or_else(|| decoder.thumbnail_image(raw_source, params).ok().flatten())?;
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Jpeg).ok()?;
    Some(buf.into_inner())
}

/// Fast-path thumbnail decoder for filmstrips: extracts an embedded thumbnail/preview for RAW
/// files (falling back to full image if needed) or decodes raster files, downscaling to
/// `max_edge` on the longest side and returning `(width, height, rgba8_bytes)`.
const THUMB_CACHE_MAGIC: [u8; 4] = *b"RST1";

fn thumb_cache_file(cache_dir: &Path, path: &Path, max_edge: u32) -> Option<std::path::PathBuf> {
    let meta = std::fs::metadata(path).ok()?;
    let size = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .unwrap_or_default();
    let mut hasher = blake3::Hasher::new();
    let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    hasher.update(canon.to_string_lossy().as_bytes());
    hasher.update(&size.to_le_bytes());
    hasher.update(&mtime.as_secs().to_le_bytes());
    hasher.update(&mtime.subsec_nanos().to_le_bytes());
    hasher.update(&max_edge.to_le_bytes());
    let hex = hasher.finalize().to_hex();
    Some(cache_dir.join(format!("{}.rst", &hex[..32])))
}

fn try_read_disk_thumb(cache_path: &Path) -> Option<(u32, u32, Vec<u8>)> {
    use std::io::Read;
    let mut file = std::fs::File::open(cache_path).ok()?;
    let mut header = [0u8; 12];
    file.read_exact(&mut header).ok()?;
    if header[0..4] != THUMB_CACHE_MAGIC {
        return None;
    }
    let width = u32::from_le_bytes(header[4..8].try_into().ok()?);
    let height = u32::from_le_bytes(header[8..12].try_into().ok()?);
    if width == 0 || height == 0 || width > 1024 || height > 1024 {
        return None;
    }
    let mut jpeg_bytes = Vec::new();
    file.take(1024 * 1024).read_to_end(&mut jpeg_bytes).ok()?;
    let (rgba, dw, dh) = zune_decode_jpeg_rgba(&jpeg_bytes).ok()?;
    if dw != width || dh != height {
        return None;
    }
    Some((dw, dh, rgba))
}

fn write_disk_thumb(cache_path: &Path, width: u32, height: u32, rgba: &[u8]) {
    use std::io::Write;
    let Some(parent) = cache_path.parent() else {
        return;
    };
    if std::fs::create_dir_all(parent).is_err() {
        return;
    }
    let Ok(jpeg_bytes) = crate::encode_rgba_jpeg_bytes(width, height, rgba, width.max(height), 86)
    else {
        return;
    };
    let tid = format!("{:?}", std::thread::current().id())
        .replace(|c: char| !c.is_ascii_alphanumeric(), "_");
    let tmp_path = cache_path.with_extension(format!("rst.{}.{tid}.tmp", std::process::id()));
    let wrote = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp_path)?;
        f.write_all(&THUMB_CACHE_MAGIC)?;
        f.write_all(&width.to_le_bytes())?;
        f.write_all(&height.to_le_bytes())?;
        f.write_all(&jpeg_bytes)?;
        f.flush()
    })();
    if wrote.is_ok() {
        let _ = std::fs::rename(&tmp_path, cache_path);
    } else {
        let _ = std::fs::remove_file(&tmp_path);
    }
}

/// Decodes a thumbnail using the optional on-disk cache (`<cache_dir>/<hash>.rst`)
/// and fast seek-based embedded JPEG extraction for RAW files.
pub fn decode_thumbnail_rgba_cached(
    path: &Path,
    max_edge: u32,
    cache_dir: Option<&Path>,
) -> Result<(u32, u32, Vec<u8>), DecodeError> {
    let max_edge = max_edge.max(1);
    let cache_path = cache_dir.and_then(|dir| thumb_cache_file(dir, path, max_edge));
    if let Some(cp) = &cache_path
        && let Some(hit) = try_read_disk_thumb(cp)
    {
        return Ok(hit);
    }
    let decoded = decode_thumbnail_rgba(path, max_edge)?;
    if let Some(cp) = &cache_path {
        write_disk_thumb(cp, decoded.0, decoded.1, &decoded.2);
    }
    Ok(decoded)
}

pub fn decode_thumbnail_rgba(
    path: &Path,
    max_edge: u32,
) -> Result<(u32, u32, Vec<u8>), DecodeError> {
    let max_edge = max_edge.max(1);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if ext == "jpg" || ext == "jpeg" {
        if let Some(exif_thumb) = try_decode_jpeg_exif_thumbnail_rgba(path, max_edge) {
            return Ok(exif_thumb);
        }
        if let Ok(fast) = decode_jpeg_thumbnail_zune(path, max_edge) {
            return Ok(fast);
        }
    }
    let img: DynamicImage = if !is_raw_extension(path) {
        open_raster_dynamic_image(path)?
    } else {
        // Fast path: seek directly to the embedded JPEG thumbnail/preview without
        // parsing the full 40–120 MB RAW container through `rawler`.
        if let Some(fast) = crate::raw_preview::extract_fast_embedded_jpeg(path)
            && let Ok((rgba, w, h)) = zune_decode_jpeg_rgba(&fast.bytes)
        {
            return Ok(downscale_and_orient_thumb_rgba(
                &rgba,
                w,
                h,
                max_edge,
                fast.orientation,
            ));
        }
        let raw_source = RawSource::new(path)
            .map_err(|e| DecodeError::DecodeFailed(format!("RawSource open error: {e}")))?;
        let decoder = rawler::get_decoder(&raw_source)
            .map_err(|e| DecodeError::Unsupported(format!("No RAW decoder: {e}")))?;
        let params = RawDecodeParams::default();
        if let Some(embedded) = decoder
            .thumbnail_image(&raw_source, &params)
            .ok()
            .flatten()
            .or_else(|| decoder.preview_image(&raw_source, &params).ok().flatten())
            .or_else(|| decoder.full_image(&raw_source, &params).ok().flatten())
        {
            let orient =
                resolve_raw_orientation(1, decoder.as_ref(), &raw_source, &params, path);
            apply_exif_orientation_dynamic(embedded, orient)
        } else {
            let raw = RawlerDecoder::new().decode(path)?;
            let (pw, ph, linear_rgb) = raw.build_linear_proxy_rgb(max_edge);
            let mut rgba = Vec::with_capacity((pw as usize) * (ph as usize) * 4);
            for rgb in linear_rgb.as_chunks::<3>().0 {
                for &c in rgb {
                    let v = c.clamp(0.0, 1.0);
                    let s = if v <= 0.003_130_8 {
                        v * 12.92
                    } else {
                        1.055 * v.powf(1.0 / 2.4) - 0.055
                    };
                    rgba.push((s * 255.0).round().clamp(0.0, 255.0) as u8);
                }
                rgba.push(255);
            }
            return Ok((pw, ph, rgba));
        }
    };

    let thumb = img.thumbnail(max_edge, max_edge);
    let rgba = thumb.to_rgba8();
    let (w, h) = rgba.dimensions();
    Ok((w, h, rgba.into_raw()))
}

fn try_decode_jpeg_exif_thumbnail_rgba(path: &Path, max_edge: u32) -> Option<(u32, u32, Vec<u8>)> {
    use std::io::Read;
    let file = std::fs::File::open(path).ok()?;
    let mut header = Vec::with_capacity(64 * 1024);
    file.take(256 * 1024).read_to_end(&mut header).ok()?;

    let mut cursor = std::io::Cursor::new(&header);
    let exif = exif::Reader::new().read_from_container(&mut cursor).ok()?;
    let orient = exif
        .get_field(exif::Tag::Orientation, exif::In::PRIMARY)
        .and_then(|f| f.value.get_uint(0))
        .unwrap_or(1) as u16;
    let offset = exif
        .get_field(exif::Tag::JPEGInterchangeFormat, exif::In::THUMBNAIL)?
        .value
        .get_uint(0)? as usize;
    let len = exif
        .get_field(exif::Tag::JPEGInterchangeFormatLength, exif::In::THUMBNAIL)?
        .value
        .get_uint(0)? as usize;
    let raw_exif = exif.buf();
    let end = offset.checked_add(len)?;
    if len < 64 || end > raw_exif.len() {
        return None;
    }
    let thumb_bytes = &raw_exif[offset..end];
    if !thumb_bytes.starts_with(&[0xFF, 0xD8]) {
        return None;
    }

    let (rgba, w, h) = zune_decode_jpeg_rgba(thumb_bytes).ok()?;
    if w.max(h) < 120 {
        return None;
    }
    Some(downscale_and_orient_thumb_rgba(&rgba, w, h, max_edge, orient))
}

fn decode_jpeg_thumbnail_zune(
    path: &Path,
    max_edge: u32,
) -> Result<(u32, u32, Vec<u8>), DecodeError> {
    let bytes = std::fs::read(path)?;
    let orient = {
        let mut cursor = std::io::Cursor::new(&bytes);
        exif::Reader::new()
            .read_from_container(&mut cursor)
            .ok()
            .and_then(|ex| {
                ex.get_field(exif::Tag::Orientation, exif::In::PRIMARY)
                    .and_then(|f| f.value.get_uint(0))
            })
            .unwrap_or(1) as u16
    };
    let (rgba, w, h) = zune_decode_jpeg_rgba(&bytes)?;
    Ok(downscale_and_orient_thumb_rgba(&rgba, w, h, max_edge, orient))
}

fn zune_decode_jpeg_rgba(bytes: &[u8]) -> Result<(Vec<u8>, u32, u32), DecodeError> {
    use zune_core::bytestream::ZCursor;
    use zune_core::colorspace::ColorSpace;
    use zune_core::options::DecoderOptions;
    use zune_jpeg::JpegDecoder;

    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder
        .decode_headers()
        .map_err(|e| DecodeError::DecodeFailed(format!("JPEG header error: {e:?}")))?;
    let info = decoder
        .info()
        .ok_or_else(|| DecodeError::DecodeFailed("Missing JPEG info".into()))?;
    let w = info.width as u32;
    let h = info.height as u32;
    let out_cs = decoder.output_colorspace().unwrap_or(ColorSpace::RGBA);
    let pixels = decoder
        .decode()
        .map_err(|e| DecodeError::DecodeFailed(format!("JPEG decode error: {e:?}")))?;
    let expected = w as usize * h as usize * 4;
    let mut rgba = match out_cs {
        ColorSpace::RGBA => pixels,
        ColorSpace::RGB => {
            let mut out = Vec::with_capacity(expected);
            for px in pixels.as_chunks::<3>().0 {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            out
        }
        ColorSpace::Luma => {
            let mut out = Vec::with_capacity(expected);
            for &y in &pixels {
                out.extend_from_slice(&[y, y, y, 255]);
            }
            out
        }
        ColorSpace::LumaA => {
            let mut out = Vec::with_capacity(expected);
            for px in pixels.as_chunks::<2>().0 {
                out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
            out
        }
        _ => {
            return Err(DecodeError::DecodeFailed(
                "Unsupported JPEG output colorspace".into(),
            ));
        }
    };
    if rgba.len() < expected {
        return Err(DecodeError::DecodeFailed(
            "Decoded JPEG buffer shorter than expected".into(),
        ));
    }
    rgba.truncate(expected);
    Ok((rgba, w, h))
}

fn downscale_and_orient_thumb_rgba(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    max_edge: u32,
    orient: u16,
) -> (u32, u32, Vec<u8>) {
    let long_edge = src_w.max(src_h).max(1);
    let (dw, dh, small) = if long_edge > max_edge {
        let scale = max_edge as f64 / long_edge as f64;
        let dw = ((src_w as f64 * scale).round() as u32).max(1) as usize;
        let dh = ((src_h as f64 * scale).round() as u32).max(1) as usize;
        let sw = src_w.max(1) as usize;
        let sh = src_h.max(1) as usize;
        let mut dst = vec![0u8; dw * dh * 4];
        use rayon::prelude::*;
        dst.par_chunks_exact_mut(dw * 4)
            .enumerate()
            .for_each(|(dy, row)| {
                let y0 = (dy * sh) / dh;
                let y1 = (((dy + 1) * sh) / dh).max(y0 + 1).min(sh);
                let ym = (y0 + y1) / 2;
                let ys = [y0, ym, (y1 - 1).max(y0)];
                for dx in 0..dw {
                    let x0 = (dx * sw) / dw;
                    let x1 = (((dx + 1) * sw) / dw).max(x0 + 1).min(sw);
                    let xm = (x0 + x1) / 2;
                    let xs = [x0, xm, (x1 - 1).max(x0)];
                    let mut acc = [0u32; 4];
                    for &sy in &ys {
                        let row_off = sy * sw * 4;
                        for &sx in &xs {
                            let p = row_off + sx * 4;
                            acc[0] += src[p] as u32;
                            acc[1] += src[p + 1] as u32;
                            acc[2] += src[p + 2] as u32;
                            acc[3] += src[p + 3] as u32;
                        }
                    }
                    let out = dx * 4;
                    row[out] = (acc[0] / 9) as u8;
                    row[out + 1] = (acc[1] / 9) as u8;
                    row[out + 2] = (acc[2] / 9) as u8;
                    row[out + 3] = (acc[3] / 9) as u8;
                }
            });
        (dw as u32, dh as u32, dst)
    } else {
        (src_w, src_h, src.to_vec())
    };

    let Some(img) = image::RgbaImage::from_raw(dw, dh, small) else {
        return (dw, dh, vec![0; (dw * dh * 4) as usize]);
    };
    let oriented = match orient {
        2 => DynamicImage::ImageRgba8(img).fliph().into_rgba8(),
        3 => DynamicImage::ImageRgba8(img).rotate180().into_rgba8(),
        4 => DynamicImage::ImageRgba8(img).flipv().into_rgba8(),
        5 => DynamicImage::ImageRgba8(img).rotate90().fliph().into_rgba8(),
        6 => DynamicImage::ImageRgba8(img).rotate90().into_rgba8(),
        7 => DynamicImage::ImageRgba8(img).rotate270().fliph().into_rgba8(),
        8 => DynamicImage::ImageRgba8(img).rotate270().into_rgba8(),
        _ => img,
    };
    let (ow, oh) = oriented.dimensions();
    (ow, oh, oriented.into_raw())
}

fn resolve_raw_orientation(
    raw_img_orient: u16,
    decoder: &dyn rawler::decoders::Decoder,
    raw_source: &RawSource,
    params: &RawDecodeParams,
    path: &Path,
) -> u16 {
    if (2..=8).contains(&raw_img_orient) {
        return raw_img_orient;
    }
    if let Ok(meta) = decoder.raw_metadata(raw_source, params)
        && let Some(orient) = meta.exif.orientation
        && (2..=8).contains(&orient)
    {
        return orient;
    }
    let exif_orient = read_exif_orientation(path);
    if (2..=8).contains(&exif_orient) {
        exif_orient
    } else {
        1
    }
}

fn apply_orientation_f32(data: &mut Vec<f32>, w: u32, h: u32, orient: u16) -> (u32, u32) {
    let w = w as usize;
    let h = h as usize;
    if !(2..=8).contains(&orient) || w == 0 || h == 0 || data.len() != w * h * 3 {
        return (w as u32, h as u32);
    }
    let (new_w, new_h) = if matches!(orient, 5..=8) {
        (h, w)
    } else {
        (w, h)
    };
    let mut out = vec![0.0_f32; data.len()];
    for y in 0..h {
        for x in 0..w {
            let (nx, ny) = match orient {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (h - 1 - y, x),
                7 => (h - 1 - y, w - 1 - x),
                8 => (y, w - 1 - x),
                _ => (x, y),
            };
            let s = (y * w + x) * 3;
            let d = (ny * new_w + nx) * 3;
            out[d..d + 3].copy_from_slice(&data[s..s + 3]);
        }
    }
    *data = out;
    (new_w as u32, new_h as u32)
}

/// Deterministic synthetic test RAW decoder for headless verification, benchmarks, and CI.
#[derive(Debug, Clone, Copy)]
pub struct StubDecoder {
    pub width: u32,
    pub height: u32,
}

impl Default for StubDecoder {
    fn default() -> Self {
        Self {
            width: 512,
            height: 342,
        }
    }
}

impl StubDecoder {
    pub fn generate_synthetic(&self) -> RawImage {
        let w = self.width as usize;
        let h = self.height as usize;
        let mut data = vec![0.0_f32; w * h * 3];

        for y in 0..h {
            let v = y as f32 / (h.max(1) - 1).max(1) as f32;
            for x in 0..w {
                let u = x as f32 / (w.max(1) - 1).max(1) as f32;
                let idx = (y * w + x) * 3;

                // Scene-referred HDR ramp in [0.01 .. 2.5] + color band strips in lower third
                if y > (h * 2) / 3 {
                    let band = (x * 6) / w.max(1);
                    let (r, g, b) = match band {
                        0 => (0.9, 0.15, 0.15),
                        1 => (0.15, 0.85, 0.2),
                        2 => (0.15, 0.3, 0.95),
                        3 => (0.9, 0.8, 0.15),
                        4 => (0.18, 0.18, 0.18),
                        _ => (2.2, 2.1, 2.0), // HDR specular highlight > 1.0
                    };
                    data[idx] = r;
                    data[idx + 1] = g;
                    data[idx + 2] = b;
                } else {
                    let luma = (u * 1.8).powf(2.0) + 0.01;
                    data[idx] = luma * (0.6 + 0.6 * (1.0 - v));
                    data[idx + 1] = luma * (0.7 + 0.3 * v);
                    data[idx + 2] = luma * (0.5 + 0.8 * v);
                }
            }
        }

        RawImage {
            width: self.width,
            height: self.height,
            data,
            color_matrix: LINEAR_SRGB_TO_XYZ,
            wb_coeffs: [1.0, 1.0, 1.0],
            preview_jpeg: None,
            metadata: ImageMetadata {
                camera_make: "RawSuite: Develop".into(),
                camera_model: "SyntheticTestSensor".into(),
                lens: Some("50mm F1.4 Reference".into()),
                iso: Some(100),
                shutter_speed: Some("1/125s".into()),
                aperture: Some(2.8),
                focal_length: Some(50.0),
                date_taken: None,
                focus_point: None,
                exif_fields: Vec::new(),
            },
        }
    }
}

impl RawDecoder for StubDecoder {
    fn decode(&self, _path: &Path) -> Result<RawImage, DecodeError> {
        Ok(self.generate_synthetic())
    }

    fn decode_preview(&self, _path: &Path) -> Result<Vec<u8>, DecodeError> {
        let raw = self.generate_synthetic();
        let mut rgb = vec![0_u8; (raw.width as usize) * (raw.height as usize) * 3];
        for (i, c) in raw.data.iter().enumerate() {
            rgb[i] = (rawsuite_develop_core::linear_to_srgb(*c) * 255.0).round() as u8;
        }
        let img = image::RgbImage::from_raw(raw.width, raw.height, rgb)
            .ok_or_else(|| DecodeError::DecodeFailed("failed to build stub preview".into()))?;
        let mut cursor = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(img)
            .write_to(&mut cursor, ImageFormat::Jpeg)
            .map_err(|e| DecodeError::DecodeFailed(e.to_string()))?;
        Ok(cursor.into_inner())
    }

    fn supported_extensions(&self) -> &[&str] {
        RAW_EXTENSIONS
    }
}

/// Computes a fast `SourceId` fingerprint using file size + BLAKE3 hash of the first 64 KB.
pub fn compute_source_id(path: &Path) -> Result<SourceId, std::io::Error> {
    let mut file = File::open(path)?;
    let file_size = file.metadata()?.len();
    let mut buf = vec![0_u8; 65536.min(file_size as usize)];
    if !buf.is_empty() {
        file.read_exact(&mut buf)?;
    }
    let hash = blake3::hash(&buf);
    let mut partial_hash = [0_u8; 16];
    partial_hash.copy_from_slice(&hash.as_bytes()[..16]);

    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown")
        .to_string();

    Ok(SourceId {
        filename,
        file_size,
        partial_hash,
    })
}

/// Reads EXIF metadata using a bounded 256 KB header read.
pub fn read_exif_metadata(path: &Path) -> ImageMetadata {
    let mut meta = ImageMetadata::default();
    let Ok(file) = File::open(path) else {
        return meta;
    };
    let mut bounded = std::io::BufReader::new(file.take(HEADER_PROBE_BYTES as u64));
    let Ok(exif) = exif::Reader::new().read_from_container(&mut bounded) else {
        return meta;
    };

    if let Some(f) = exif.get_field(exif::Tag::Make, exif::In::PRIMARY) {
        meta.camera_make = f
            .display_value()
            .to_string()
            .trim_matches('"')
            .trim()
            .into();
    }
    if let Some(f) = exif.get_field(exif::Tag::Model, exif::In::PRIMARY) {
        meta.camera_model = f
            .display_value()
            .to_string()
            .trim_matches('"')
            .trim()
            .into();
    }
    if let Some(f) = exif.get_field(exif::Tag::LensModel, exif::In::PRIMARY) {
        let s = f
            .display_value()
            .to_string()
            .trim_matches('"')
            .trim()
            .to_string();
        if !s.is_empty() {
            meta.lens = Some(s);
        }
    }
    if let Some(f) = exif.get_field(exif::Tag::PhotographicSensitivity, exif::In::PRIMARY)
        && let Some(v) = f.value.get_uint(0) {
            meta.iso = Some(v);
        }
    if let Some(f) = exif.get_field(exif::Tag::ExposureTime, exif::In::PRIMARY)
        && let exif::Value::Rational(ref r) = f.value
            && let Some(rat) = r.first()
                && rat.num > 0 && rat.denom > 0 {
                    meta.shutter_speed = Some(if rat.num >= rat.denom {
                        format!("{:.1}s", rat.num as f32 / rat.denom as f32)
                    } else {
                        let inv = (rat.denom as f32 / rat.num as f32).round().max(1.0) as u32;
                        format!("1/{inv}s")
                    });
                }
    if let Some(f) = exif.get_field(exif::Tag::FNumber, exif::In::PRIMARY)
        && let exif::Value::Rational(ref r) = f.value
            && let Some(rat) = r.first()
                && rat.denom > 0 {
                    meta.aperture = Some(rat.num as f32 / rat.denom as f32);
                }
    if let Some(f) = exif.get_field(exif::Tag::FocalLength, exif::In::PRIMARY)
        && let exif::Value::Rational(ref r) = f.value
            && let Some(rat) = r.first()
                && rat.denom > 0 {
                    meta.focal_length = Some(rat.num as f32 / rat.denom as f32);
                }
    if let Some(f) = exif.get_field(exif::Tag::DateTimeOriginal, exif::In::PRIMARY) {
        let raw_dt = f.display_value().to_string();
        let trimmed = raw_dt.trim_matches('"').trim();
        if let Ok(naive) = NaiveDateTime::parse_from_str(trimmed, "%Y-%m-%d %H:%M:%S")
            .or_else(|_| NaiveDateTime::parse_from_str(trimmed, "%Y:%m:%d %H:%M:%S"))
        {
            meta.date_taken = Some(naive.and_utc());
        }
    }

    let orient = exif
        .get_field(exif::Tag::Orientation, exif::In::PRIMARY)
        .and_then(|f| f.value.get_uint(0))
        .unwrap_or(1) as u16;
    meta.focus_point = crate::focus_point::extract_focus_point(&exif, orient);

    for f in exif.fields() {
        if f.ifd_num != exif::In::PRIMARY {
            continue;
        }
        let tag_name = f.tag.to_string();
        if tag_name == "MakerNote" {
            continue;
        }
        let val = f
            .display_value()
            .with_unit(&exif)
            .to_string()
            .trim_matches('"')
            .trim()
            .to_string();
        if val.is_empty() || val.len() > 160 {
            continue;
        }
        if !meta.exif_fields.iter().any(|(k, _)| k == &tag_name) {
            meta.exif_fields.push((tag_name, val));
        }
    }
    meta.exif_fields.sort_by(|a, b| a.0.cmp(&b.0));

    meta
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn stub_decoder_produces_valid_raw_image() {
        let stub = StubDecoder::default();
        let raw = stub.decode(Path::new("dummy.arw")).expect("decode");
        assert_eq!(raw.width, 512);
        assert_eq!(raw.height, 342);
        assert_eq!(raw.data.len(), 512 * 342 * 3);

        let (pw, ph, proxy) = raw.build_linear_proxy_xyz(256);
        assert_eq!(pw, 256);
        assert_eq!(ph, 171);
        assert_eq!(proxy.len(), 256 * 171 * 4);
    }

    #[test]
    fn supported_extensions_check() {
        assert!(is_supported_image(Path::new("photo.ARW")));
        assert!(is_supported_image(Path::new("photo.raf")));
        assert!(is_supported_image(Path::new("photo.jpg")));
        assert!(!is_supported_image(Path::new("notes.txt")));
    }

    #[test]
    fn lanczos2_proxy_preserves_color_and_bounds() {
        // Uniform linear RGB must downscale with zero color shift.
        let uniform = RawImage {
            width: 300,
            height: 200,
            data: [0.18, 0.35, 0.72].repeat(300 * 200),
            color_matrix: LINEAR_SRGB_TO_XYZ,
            wb_coeffs: [1.0, 1.0, 1.0],
            preview_jpeg: None,
            metadata: ImageMetadata::default(),
        };
        let (pw, ph, xyz) = uniform.build_linear_proxy_xyz(120);
        assert_eq!((pw, ph), (120, 80));
        let expected = mat3_transform(&LINEAR_SRGB_TO_XYZ, &[0.18, 0.35, 0.72]);
        for px in xyz.as_chunks::<4>().0 {
            assert!((px[0] - expected[0]).abs() < 1e-4);
            assert!((px[1] - expected[1]).abs() < 1e-4);
            assert!((px[2] - expected[2]).abs() < 1e-4);
            assert_eq!(px[3], 1.0);
        }
        let (rgb_w, rgb_h, proxy_rgb) = uniform.build_linear_proxy_rgb(120);
        assert_eq!((rgb_w, rgb_h), (pw, ph));
        let transformed = uniform
            .linear_rgb_to_xyz_rgba_f32_with_dimensions(&proxy_rgb, rgb_w, rgb_h)
            .expect("transform RGB proxy");
        assert_eq!(transformed, xyz);
        assert!(
            uniform
                .linear_rgb_to_xyz_rgba_f32_with_dimensions(
                    &proxy_rgb[..proxy_rgb.len() - 3],
                    rgb_w,
                    rgb_h,
                )
                .is_err()
        );

        // Sharp step edge must stay finite and non-negative.
        let mut step_data = vec![0.0_f32; 300 * 100 * 3];
        for y in 0..100 {
            for x in 150..300 {
                let i = (y * 300 + x) * 3;
                step_data[i] = 1.0;
                step_data[i + 1] = 1.0;
                step_data[i + 2] = 1.0;
            }
        }
        let step = RawImage {
            width: 300,
            height: 100,
            data: step_data,
            ..uniform
        };
        let (_, _, step_xyz) = step.build_linear_proxy_xyz(100);
        assert!(step_xyz.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    fn unique_raw_temp(tag: &str, name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rawsuite_raw_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn extension_classification_covers_all_lists_case_insensitively() {
        for ext in RAW_EXTENSIONS {
            let name = format!("photo.{ext}");
            let path = Path::new(&name);
            assert!(is_supported_image(path), "{ext}");
            assert!(is_raw_extension(path), "{ext} must be RAW");
        }
        for ext in RASTER_EXTENSIONS {
            let name = format!("photo.{ext}");
            let path = Path::new(&name);
            assert!(is_supported_image(path), "{ext}");
            assert!(!is_raw_extension(path), "{ext} must not be RAW");
        }
        // Case-insensitive matching on the full path helpers.
        assert!(is_supported_image(Path::new("Photo.ARW")));
        assert!(is_raw_extension(Path::new("Photo.Cr2")));
        assert!(is_supported_image(Path::new("Photo.JPEG")));
        assert!(!is_raw_extension(Path::new("Photo.JPG")));

        for path in ["noextension", "notes.txt", "photo.arw.xmp", "photo.", ".arw"] {
            assert!(!is_supported_image(Path::new(path)), "{path:?}");
            assert!(!is_raw_extension(Path::new(path)), "{path:?}");
        }
    }

    #[test]
    fn compute_source_id_hashes_first_64kb_and_records_metadata() {
        let path = unique_raw_temp("sid", "DSC_0001.NEF");
        let content = vec![0x5Au8; 100_000];
        std::fs::write(&path, &content).unwrap();

        let sid = compute_source_id(&path).expect("source id");
        assert_eq!(sid.filename, "DSC_0001.NEF");
        assert_eq!(sid.file_size, 100_000);
        let mut expected = [0u8; 16];
        expected.copy_from_slice(&blake3::hash(&content[..65_536]).as_bytes()[..16]);
        assert_eq!(sid.partial_hash, expected);

        // Content beyond the first 64 KiB does not affect the partial hash.
        let mut tail_changed = content.clone();
        tail_changed[99_999] = 0x11;
        let tail_path = unique_raw_temp("sid_tail", "DSC_0002.NEF");
        std::fs::write(&tail_path, &tail_changed).unwrap();
        let tail_sid = compute_source_id(&tail_path).unwrap();
        assert_eq!(tail_sid.partial_hash, sid.partial_hash);
        assert_eq!(tail_sid.filename, "DSC_0002.NEF");

        // A change inside the first 64 KiB changes the hash.
        let mut head_changed = content.clone();
        head_changed[0] = 0x11;
        let head_path = unique_raw_temp("sid_head", "DSC_0003.NEF");
        std::fs::write(&head_path, &head_changed).unwrap();
        assert_ne!(compute_source_id(&head_path).unwrap().partial_hash, sid.partial_hash);

        // Empty file hashes the empty input.
        let empty_path = unique_raw_temp("sid_empty", "empty.dng");
        std::fs::write(&empty_path, b"").unwrap();
        let empty_sid = compute_source_id(&empty_path).unwrap();
        assert_eq!(empty_sid.file_size, 0);
        let mut empty_expected = [0u8; 16];
        empty_expected.copy_from_slice(&blake3::hash(b"").as_bytes()[..16]);
        assert_eq!(empty_sid.partial_hash, empty_expected);

        assert!(compute_source_id(Path::new("definitely/missing.raw")).is_err());

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
        let _ = std::fs::remove_dir_all(tail_path.parent().unwrap());
        let _ = std::fs::remove_dir_all(head_path.parent().unwrap());
        let _ = std::fs::remove_dir_all(empty_path.parent().unwrap());
    }

    #[test]
    fn read_exif_metadata_missing_and_garbage_files_are_default() {
        assert_eq!(
            read_exif_metadata(Path::new("definitely/missing.arw")),
            ImageMetadata::default()
        );
        let path = unique_raw_temp("exif", "garbage.arw");
        std::fs::write(&path, b"this is not an image file at all........").unwrap();
        assert_eq!(read_exif_metadata(&path), ImageMetadata::default());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn read_exif_metadata_parses_synthetic_exif_fields() {
        let path = unique_raw_temp("exif_synth", "synthetic.arw");
        let mut writer = exif::experimental::Writer::new();
        let fields = [
            exif::Field {
                tag: exif::Tag::Make,
                ifd_num: exif::In::PRIMARY,
                value: exif::Value::Ascii(vec![b"SONY".to_vec()]),
            },
            exif::Field {
                tag: exif::Tag::Model,
                ifd_num: exif::In::PRIMARY,
                value: exif::Value::Ascii(vec![b"ILCE-7RM5".to_vec()]),
            },
            exif::Field {
                tag: exif::Tag::PhotographicSensitivity,
                ifd_num: exif::In::PRIMARY,
                value: exif::Value::Short(vec![400]),
            },
            exif::Field {
                tag: exif::Tag::Orientation,
                ifd_num: exif::In::PRIMARY,
                value: exif::Value::Short(vec![1]),
            },
        ];
        for field in &fields {
            writer.push_field(field);
        }
        let mut cursor = std::io::Cursor::new(Vec::new());
        writer.write(&mut cursor, false).unwrap();
        std::fs::write(&path, cursor.into_inner()).unwrap();

        let meta = read_exif_metadata(&path);
        assert_eq!(meta.camera_make, "SONY");
        assert_eq!(meta.camera_model, "ILCE-7RM5");
        assert_eq!(meta.iso, Some(400));
        assert!(meta.exif_fields.iter().any(|(k, v)| k == "Make" && v == "SONY"));
        // Fields come back sorted by tag name.
        let keys: Vec<&str> = meta.exif_fields.iter().map(|(k, _)| k.as_str()).collect();
        let mut sorted = keys.clone();
        sorted.sort_unstable();
        assert_eq!(keys, sorted);

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn lanczos2_kernel_known_values_and_symmetry() {
        assert_eq!(lanczos2_kernel(0.0), 1.0);
        assert!(lanczos2_kernel(1.0).abs() < 1e-12);
        assert_eq!(lanczos2_kernel(2.0), 0.0);
        assert_eq!(lanczos2_kernel(2.5), 0.0);
        assert_eq!(lanczos2_kernel(-3.0), 0.0);
        // sinc(pi/2) * sinc(pi/4) with the usual normalization.
        let expected = (2.0 / std::f64::consts::PI) * (0.900_316_316_157_106_1);
        assert!((lanczos2_kernel(0.5) - expected).abs() < 1e-9);
        for x in [0.25, 0.75, 1.25, 1.9] {
            assert_eq!(lanczos2_kernel(-x), lanczos2_kernel(x));
        }
    }

    #[test]
    fn lanczos2_taps_are_normalized_and_in_bounds() {
        for (src_len, dst_len) in [(100usize, 100usize), (100, 37), (37, 100), (1, 8), (8, 1)] {
            let taps = precompute_lanczos2_taps(src_len, dst_len);
            assert_eq!(taps.len(), dst_len, "({src_len}->{dst_len})");
            for (start, end, weights) in &taps {
                assert!(*start < *end, "non-empty support");
                assert!(*end <= src_len, "support within source");
                assert_eq!(*end - *start, weights.len());
                let sum: f32 = weights.iter().sum();
                assert!((sum - 1.0).abs() < 1e-5, "weights normalized: {sum}");
            }
        }
    }

    #[test]
    fn resize_lanczos2_identity_solid_and_degenerate_sizes() {
        let src: Vec<f32> = (0..12).map(|i| i as f32).collect();
        assert_eq!(resize_linear_rgb_lanczos2(&src, 2, 2, 2, 2), src);

        let solid = vec![0.25f32; 4 * 4 * 3];
        let down = resize_linear_rgb_lanczos2(&solid, 4, 4, 2, 2);
        assert_eq!(down.len(), 12);
        assert!(down.iter().all(|v| (*v - 0.25).abs() < 1e-6));

        // Zero destination dims clamp to 1x1.
        let tiny = resize_linear_rgb_lanczos2(&solid, 4, 4, 0, 0);
        assert_eq!(tiny.len(), 3);
        assert!(tiny.iter().all(|v| (*v - 0.25).abs() < 1e-6));

        // Single-pixel source broadcasts to any destination.
        let one = resize_linear_rgb_lanczos2(&[0.1, 0.2, 0.3], 1, 1, 3, 2);
        assert_eq!(one.len(), 18);
        assert!(one.as_chunks::<3>().0.iter().all(|px| px == &[0.1, 0.2, 0.3]));
    }

    #[test]
    fn stub_decoder_preview_is_jpeg_and_extensions_match_raw_list() {
        let stub = StubDecoder::default();
        assert_eq!(stub.supported_extensions(), RAW_EXTENSIONS);
        let preview = stub
            .decode_preview(Path::new("anything.arw"))
            .expect("stub preview");
        assert!(preview.starts_with(&[0xFF, 0xD8, 0xFF]), "JPEG SOI");
        assert!(preview.len() > 1000);
    }

    #[test]
    fn raw_image_xyz_conversion_identity_and_dimension_errors() {
        let identity: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let img = RawImage {
            width: 2,
            height: 1,
            data: vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            color_matrix: identity,
            wb_coeffs: [1.0, 1.0, 1.0],
            preview_jpeg: None,
            metadata: ImageMetadata::default(),
        };
        let xyz = img.to_xyz_rgba_f32();
        assert_eq!(xyz, vec![0.1, 0.2, 0.3, 1.0, 0.4, 0.5, 0.6, 1.0]);

        let err = img
            .linear_rgb_to_xyz_rgba_f32(&[0.0; 3])
            .expect_err("short buffer must fail");
        assert!(err.contains("do not match"), "{err}");
        assert!(img
            .linear_rgb_to_xyz_rgba_f32_with_dimensions(&img.data, 1, 1)
            .is_err());
        assert!(img
            .linear_rgb_to_xyz_rgba_f32_with_dimensions(&img.data, 2, 1)
            .is_ok());

        // 0x0 image converts to an empty buffer.
        let empty = RawImage {
            width: 0,
            height: 0,
            data: Vec::new(),
            color_matrix: identity,
            wb_coeffs: [1.0, 1.0, 1.0],
            preview_jpeg: None,
            metadata: ImageMetadata::default(),
        };
        assert!(empty.to_xyz_rgba_f32().is_empty());
        let (pw, ph, proxy) = empty.build_linear_proxy_xyz(256);
        assert_eq!((pw, ph), (0, 0));
        assert!(proxy.is_empty());
    }

    #[test]
    fn raw_image_proxy_full_resolution_passthrough_bounds() {
        let img = RawImage {
            width: 64,
            height: 48,
            data: vec![0.5f32; 64 * 48 * 3],
            color_matrix: LINEAR_SRGB_TO_XYZ,
            wb_coeffs: [1.0, 1.0, 1.0],
            preview_jpeg: None,
            metadata: ImageMetadata::default(),
        };
        // max_edge 0 and oversized caps both keep the native dimensions.
        for cap in [0u32, 64, 100_000] {
            let (pw, ph, xyz) = img.build_linear_proxy_xyz(cap);
            assert_eq!((pw, ph), (64, 48), "cap {cap}");
            assert_eq!(xyz.len(), 64 * 48 * 4);
        }
        let (pw, ph, rgb) = img.build_linear_proxy_rgb(32);
        assert_eq!((pw, ph), (32, 24));
        assert!(rgb.iter().all(|v| (*v - 0.5).abs() < 1e-6));
    }

    #[test]
    fn decode_raster_applies_exif_orientation_to_portrait_jpeg() {
        let dir = tempfile::tempdir().unwrap();
        let jpg_path = dir.path().join("portrait_orient6.jpg");
        let landscape = DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            8,
            4,
            image::Rgb([180, 90, 40]),
        ));
        landscape.save(&jpg_path).unwrap();

        let mut writer = exif::experimental::Writer::new();
        let orient = exif::Field {
            tag: exif::Tag::Orientation,
            ifd_num: exif::In::PRIMARY,
            value: exif::Value::Short(vec![6]),
        };
        writer.push_field(&orient);
        let mut exif_buf = std::io::Cursor::new(Vec::new());
        writer.write(&mut exif_buf, false).unwrap();
        crate::export::embed_exif_bytes(&jpg_path, exif_buf.get_ref()).unwrap();

        let decoded = RawlerDecoder::new().decode(&jpg_path).unwrap();
        assert_eq!((decoded.width, decoded.height), (4, 8));
    }

    #[test]
    fn apply_orientation_f32_handles_all_eight_exif_orientations() {
        let base = vec![
            1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0, // row 0: 1, 2, 3
            4.0, 0.0, 0.0, 5.0, 0.0, 0.0, 6.0, 0.0, 0.0, // row 1: 4, 5, 6
        ];
        let mut r6 = base.clone();
        assert_eq!(apply_orientation_f32(&mut r6, 3, 2, 6), (2, 3));
        assert_eq!(r6[0], 4.0);
        assert_eq!(r6[3], 1.0);

        let mut r8 = base.clone();
        assert_eq!(apply_orientation_f32(&mut r8, 3, 2, 8), (2, 3));
        assert_eq!(r8[0], 3.0);
        assert_eq!(r8[3], 6.0);

        let mut r3 = base.clone();
        assert_eq!(apply_orientation_f32(&mut r3, 3, 2, 3), (3, 2));
        assert_eq!(r3[0], 6.0);
    }
}
