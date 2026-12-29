use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::{
    blend_denoised_value, create_ort_session_with_ep, hann_window, linear_to_srgb, ort_environment,
    reflect_index, srgb_to_linear,
};

pub const SHARPEN_MODEL_ID: &str =
    "opencv/deblurring_nafnet@f1f255116cdb628a311d2b5749871189a4639d84";
pub const SHARPEN_MODEL_FILE: &str = "deblurring-nafnet-2025may.onnx";
pub const SHARPEN_MODEL_SHA256: &str =
    "07263f416febecce10193dd648e950b22e397cf521eedab1a114ef77b2bc9587";

pub const SCUNET_PSNR_MODEL_FILE: &str = "scunet-psnr.onnx";
pub const SCUNET_PSNR_MODEL_SHA256: &str =
    "aafc8e3bc494b90aaad2889e16235f1c2f07da51b113dc2b816514ce3499f7e0";

pub const SCUNET_GAN_MODEL_FILE: &str = "scunet-gan.onnx";
pub const SCUNET_GAN_MODEL_SHA256: &str =
    "c9ab7aed3d90da112e4594b72fa47d2b699ee9e0f8830af5bd12a3411787d082";

pub const NAFNET_SIDD_MODEL_FILE: &str = "nafnet-sidd-width64.onnx";
pub const NAFNET_SIDD_MODEL_SHA256: &str =
    "9b8d0cf8a9563b04213e0253c6d7bf595beb49d77824bfed8facee7c59ba4d40";

pub const NAFNET_REDS_MODEL_FILE: &str = "nafnet-reds-width64.onnx";
pub const RESTORMER_DEFOCUS_MODEL_FILE: &str = "restormer-defocus.onnx";
pub const RESTORMER_DEFOCUS_MODEL_SHA256: &str =
    "a67b476ad969a41a537f2a4308093600deee56efb0986f27ffc217d69798bde0";
pub const RESTORMER_MOTION_MODEL_FILE: &str = "restormer-motion.onnx";
pub const RESTORMER_MOTION_MODEL_SHA256: &str =
    "2a2ecfe14be281ff18fb8dfdbe010381386b13b7c8bde779f2583ea92f34412c";
pub const NAFNET_REDS_MODEL_SHA256: &str =
    "fb5b264996d26cb1f7399a0af4e25cd26dbd5241910e58f7a4f1275734f76ea1";

const SHARPEN_TILE_SIZE: usize = 768;
const SHARPEN_GPU_TILE_SIZE: usize = 512;
const SHARPEN_TILE_OVERLAP: usize = 64;

struct Sharpener {
    session: Session,
    input_name: String,
    tile_size: usize,
}

impl Sharpener {
    fn load(
        model_path: &Path,
        expected_sha256: &str,
        label: &str,
        allow_directml: bool,
    ) -> Result<Self, String> {
        let model_bytes = std::fs::read(model_path)
            .map_err(|error| format!("Unable to read {label} model: {error}"))?;
        let digest = format!("{:x}", Sha256::digest(&model_bytes));
        if digest != expected_sha256 {
            return Err(format!(
                "{label} model checksum mismatch (expected {expected_sha256}, got {digest})"
            ));
        }

        let runtime_path = crate::onnxruntime_lib_path(model_path);
        let environment = ort_environment(&runtime_path)?;
        let session =
            create_ort_session_with_ep(environment, model_path, label, allow_directml)?;

        let first_input = session
            .inputs()
            .first()
            .ok_or_else(|| "AI sharpen model has no input".to_string())?;
        let input_name = first_input.name().to_string();
        let fixed_tile_size = match first_input.dtype() {
            ort::value::ValueType::Tensor { shape, .. }
                if shape.len() == 4 && shape[2] > 0 && shape[2] == shape[3] =>
            {
                Some(shape[2] as usize)
            }
            _ => None,
        };
        if session.outputs().is_empty() {
            return Err("AI sharpen model has no output".to_string());
        }

        let gpu_tile_size = if label.contains("SCUNet") {
            SHARPEN_TILE_SIZE
        } else {
            SHARPEN_GPU_TILE_SIZE
        };
        Ok(Self {
            session,
            input_name,
            tile_size: fixed_tile_size.unwrap_or(if allow_directml {
                gpu_tile_size
            } else {
                SHARPEN_TILE_SIZE
            }),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn sharpen_linear_rgb(
        &mut self,
        rgb: &[f32],
        width: u32,
        height: u32,
        strength: f32,
        max_strength: f32,
        max_blend_strength: f32,
        roi_mask: Option<&[u8]>,
        cancel: &AtomicBool,
        on_progress: &mut impl FnMut(usize, usize),
    ) -> Result<Vec<f32>, String> {
        let width = width as usize;
        let height = height as usize;
        let pixel_count = width
            .checked_mul(height)
            .ok_or_else(|| "AI sharpen image dimensions overflow".to_string())?;
        if width == 0 || height == 0 || rgb.len() != pixel_count.saturating_mul(3) {
            return Err("AI sharpen received an invalid RGB buffer".to_string());
        }
        if !strength.is_finite() {
            return Err("AI sharpen strength must be finite".to_string());
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("AI sharpen cancelled".to_string());
        }
        if rgb.iter().any(|value| !value.is_finite()) {
            return Err("AI sharpen input contains non-finite pixel values".to_string());
        }
        if !(0.0..=max_strength).contains(&strength) {
            return Err(format!(
                "AI restoration strength must be between 0 and {}%",
                (max_strength * 100.0).round() as u32
            ));
        }
        if strength == 0.0 {
            return Ok(rgb.to_vec());
        }
        // Very low-resolution / heavily zoomed crops (<256px) get mostly reflect-padded
        // inside 768x768 deblurring models, which causes them to smooth rather than sharpen.
        if max_blend_strength > 1.0 && width.min(height) < 256 {
            return deconvolve_linear_rgb_with_progress(
                rgb,
                width as u32,
                height as u32,
                strength.clamp(0.0, 5.0),
                cancel,
                on_progress,
            );
        }

        if let Some(mask) = roi_mask {
            if mask.len() != pixel_count {
                return Err("AI restoration ROI mask dimensions do not match image".to_string());
            }
            if !mask.par_iter().any(|&v| v > 0) {
                return Ok(rgb.to_vec());
            }
        }

        let exposure_scale = crate::compute_robust_exposure_scale(rgb);
        // When an ROI mask occupies a sub-region (<80% area), crop to its overlap-padded
        // bounding box so the tile grid aligns tightly to the subject instead of (0, 0).
        if let Some(mask) = roi_mask
            && let Some((x0, y0, x1, y1)) = mask_active_bbox(mask, width, height)
        {
            let bx0 = x0.saturating_sub(SHARPEN_TILE_OVERLAP);
            let by0 = y0.saturating_sub(SHARPEN_TILE_OVERLAP);
            let bx1 = (x1 + SHARPEN_TILE_OVERLAP).min(width);
            let by1 = (y1 + SHARPEN_TILE_OVERLAP).min(height);
            let bw = bx1 - bx0;
            let bh = by1 - by0;
            if bw >= self.tile_size.min(width)
                && bh >= self.tile_size.min(height)
                && bw.saturating_mul(bh) * 10 < pixel_count.saturating_mul(8)
            {
                let mut crop_rgb = Vec::with_capacity(bw * bh * 3);
                let mut crop_mask = Vec::with_capacity(bw * bh);
                for row_y in by0..by1 {
                    let row_start = row_y * width + bx0;
                    crop_mask.extend_from_slice(&mask[row_start..row_start + bw]);
                    crop_rgb.extend_from_slice(&rgb[row_start * 3..(row_start + bw) * 3]);
                }
                let crop_out = self.sharpen_linear_rgb_with_scale(
                    &crop_rgb,
                    bw,
                    bh,
                    strength,
                    max_blend_strength,
                    exposure_scale,
                    Some(&crop_mask),
                    cancel,
                    on_progress,
                )?;
                let mut full_out = rgb.to_vec();
                for ty in 0..bh {
                    let dst_start = ((by0 + ty) * width + bx0) * 3;
                    let src_start = ty * bw * 3;
                    full_out[dst_start..dst_start + bw * 3]
                        .copy_from_slice(&crop_out[src_start..src_start + bw * 3]);
                }
                return Ok(full_out);
            }
        }

        self.sharpen_linear_rgb_with_scale(
            rgb,
            width,
            height,
            strength,
            max_blend_strength,
            exposure_scale,
            roi_mask,
            cancel,
            on_progress,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn sharpen_linear_rgb_with_scale(
        &mut self,
        rgb: &[f32],
        width: usize,
        height: usize,
        strength: f32,
        max_blend_strength: f32,
        exposure_scale: f32,
        roi_mask: Option<&[u8]>,
        cancel: &AtomicBool,
        on_progress: &mut impl FnMut(usize, usize),
    ) -> Result<Vec<f32>, String> {
        let pixel_count = width * height;
        let srgb_input: Vec<f32> = rgb
            .par_iter()
            .map(|&value| linear_to_srgb((value / exposure_scale).clamp(0.0, 1.0)))
            .collect();
        let tile_size = self.tile_size;
        let full_window = hann_window(tile_size);
        let mut accumulated = vec![0.0_f32; pixel_count.saturating_mul(3)];
        let mut weight_sum = vec![0.0_f32; pixel_count];
        let xs = sharpen_tile_positions(width, tile_size);
        let ys = sharpen_tile_positions(height, tile_size);
        let mut active_tiles = Vec::with_capacity(xs.len().saturating_mul(ys.len()));
        let mut total_tiles = 0usize;
        for &y in &ys {
            let tile_h = tile_size.min(height - y);
            for &x in &xs {
                let tile_w = tile_size.min(width - x);
                let active = roi_mask.is_none_or(|mask| {
                    crate::tile_has_active_mask(mask, width, x, y, tile_w, tile_h)
                });
                if active {
                    total_tiles += 1;
                }
                active_tiles.push(active);
            }
        }
        let total_tiles = total_tiles.max(1);
        let mut completed_tiles = 0usize;
        let mut tile_idx = 0usize;

        for &y in &ys {
            for &x in &xs {
                if cancel.load(Ordering::Relaxed) {
                    return Err("AI sharpen cancelled".to_string());
                }
                let is_active = active_tiles[tile_idx];
                tile_idx += 1;
                let tile_w = tile_size.min(width - x);
                let tile_h = tile_size.min(height - y);
                let custom_x;
                let window_x = if tile_w == tile_size {
                    &full_window
                } else {
                    custom_x = hann_window(tile_w);
                    &custom_x
                };
                let custom_y;
                let window_y = if tile_h == tile_size {
                    &full_window
                } else {
                    custom_y = hann_window(tile_h);
                    &custom_y
                };
                if !is_active {
                    // Skip ONNX inference for tiles fully outside the ROI mask.
                    for (ty, &wy) in window_y.iter().enumerate().take(tile_h) {
                        for (tx, &wx) in window_x.iter().enumerate().take(tile_w) {
                            let target_pixel = (y + ty) * width + x + tx;
                            let weight = wx * wy;
                            weight_sum[target_pixel] += weight;
                            let src = target_pixel * 3;
                            for channel in 0..3 {
                                accumulated[src + channel] +=
                                    srgb_input[src + channel] * weight;
                            }
                        }
                    }
                    continue;
                }
                let padded_w = tile_size;
                let padded_h = tile_size;
                let mut image_tensor = vec![0.0_f32; 3 * padded_w * padded_h];
                let plane_len = padded_w * padded_h;

                for ty in 0..padded_h {
                    let sy = reflect_index(ty, tile_h);
                    let row_base = (y + sy) * width + x;
                    let dst_row = ty * padded_w;
                    for tx in 0..padded_w {
                        let sx = reflect_index(tx, tile_w);
                        let source = (row_base + sx) * 3;
                        let target = dst_row + tx;
                        image_tensor[target] = srgb_input[source];
                        image_tensor[plane_len + target] = srgb_input[source + 1];
                        image_tensor[2 * plane_len + target] = srgb_input[source + 2];
                    }
                }

                let image = Tensor::from_array((
                    [1_usize, 3, padded_h, padded_w],
                    image_tensor.into_boxed_slice(),
                ))
                .map_err(|error| format!("Unable to prepare AI sharpen image tensor: {error}"))?;
                let outputs = self
                    .session
                    .run(ort::inputs![self.input_name.as_str() => image])
                    .map_err(|error| format!("AI sharpen inference failed: {error}"))?;
                let output = &outputs[0];
                let (_, output_data) = output
                    .try_extract_tensor::<f32>()
                    .map_err(|error| format!("Unable to read AI sharpen output: {error}"))?;
                if output_data.len() != 3 * plane_len {
                    return Err(format!(
                        "AI sharpen model returned {} values for a {}x{} tile",
                        output_data.len(),
                        padded_w,
                        padded_h
                    ));
                }

                // Guard against NAFNet numerical blowups on noisy/flat tiles (e.g. -1420..+1929
                // rainbow checkerboard). Fall back to the clean input tile when a tile explodes.
                let mut tile_exploded = false;
                let mut tile_delta_sum = 0.0_f64;
                'check_tile: for ty in 0..tile_h {
                    let row_base = (y + ty) * width + x;
                    let src_row = ty * padded_w;
                    for tx in 0..tile_w {
                        let source = src_row + tx;
                        let target_pixel = (row_base + tx) * 3;
                        for channel in 0..3 {
                            let value = output_data[channel * plane_len + source];
                            if !value.is_finite() {
                                return Err(
                                    "AI sharpen model returned non-finite pixels".to_string()
                                );
                            }
                            if !(-2.0..=3.0).contains(&value) {
                                tile_exploded = true;
                                break 'check_tile;
                            }
                            tile_delta_sum +=
                                (value - srgb_input[target_pixel + channel]).abs() as f64;
                        }
                    }
                }
                if !tile_exploded {
                    let mean_delta = tile_delta_sum / (tile_w * tile_h * 3) as f64;
                    if mean_delta > 0.45 {
                        tile_exploded = true;
                    }
                }

                let fallback_tile: Option<Vec<f32>> = if tile_exploded && max_blend_strength <= 1.0 {
                    Some(smooth_tile_fallback(
                        &srgb_input,
                        width,
                        height,
                        x,
                        y,
                        tile_w,
                        tile_h,
                    ))
                } else {
                    None
                };

                for (ty, &wy) in window_y.iter().enumerate().take(tile_h) {
                    for (tx, &wx) in window_x.iter().enumerate().take(tile_w) {
                        let source = ty * padded_w + tx;
                        let target_pixel = (y + ty) * width + x + tx;
                        let weight = wx * wy;
                        weight_sum[target_pixel] += weight;
                        for channel in 0..3 {
                            let value = if let Some(fb) = &fallback_tile {
                                fb[(ty * tile_w + tx) * 3 + channel]
                            } else if tile_exploded {
                                srgb_input[target_pixel * 3 + channel]
                            } else {
                                output_data[channel * plane_len + source]
                            };
                            accumulated[target_pixel * 3 + channel] +=
                                value.clamp(0.0, 1.0) * weight;
                        }
                    }
                }
                completed_tiles += 1;
                on_progress(completed_tiles, total_tiles);
            }
        }

        if completed_tiles != total_tiles || cancel.load(Ordering::Relaxed) {
            return Err("AI sharpen cancelled".to_string());
        }

        let blend_strength = strength.min(max_blend_strength);
        accumulated
            .par_chunks_exact_mut(3)
            .zip(rgb.par_chunks_exact(3).zip(weight_sum.par_iter().copied()))
            .try_for_each(|(pixel, (input, weight))| {
                if weight <= 0.0 {
                    return Err("AI sharpen left an uncovered image pixel".to_string());
                }
                for channel in 0..3 {
                    let original = input[channel];
                    let original_scaled = original / exposure_scale;
                    let model_input = original_scaled.clamp(0.0, 1.0);
                    let sharpened_scaled =
                        srgb_to_linear((pixel[channel] / weight).clamp(0.0, 1.0))
                            + (original_scaled - model_input);
                    let sharpened = sharpened_scaled * exposure_scale;
                    pixel[channel] =
                        blend_denoised_value(original, sharpened, blend_strength).max(0.0);
                }
                Ok(())
            })?;

        crate::preserve_low_frequency_color(rgb, &mut accumulated, width, height);

        // If a sharpen model (max_blend_strength > 1.0) severely blurs high-frequency
        // detail compared to the input (>25% global gradient drop), fall back to
        // edge-aware deconvolution. A 0.75 threshold avoids discarding valid neural
        // deblurring that cleans up background sensor noise.
        if max_blend_strength > 1.0
            && mean_luma_gradient(&accumulated, width, height)
                < mean_luma_gradient(rgb, width, height) * 0.75
        {
            return deconvolve_linear_rgb_with_progress(
                rgb,
                width as u32,
                height as u32,
                strength.clamp(0.0, 5.0),
                cancel,
                on_progress,
            );
        }

        Ok(accumulated)
    }
}

fn smooth_tile_fallback(
    srgb_input: &[f32],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    tile_w: usize,
    tile_h: usize,
) -> Vec<f32> {
    let radius = 16isize;
    let mut tmp = vec![0.0_f32; tile_w * tile_h * 3];
    let mut out = vec![0.0_f32; tile_w * tile_h * 3];
    for ty in 0..tile_h {
        let sy = (y0 + ty).min(height - 1);
        for tx in 0..tile_w {
            let mut acc = [0.0_f32; 3];
            let mut cnt = 0.0_f32;
            for dx in -radius..=radius {
                let sx = ((x0 + tx) as isize + dx).clamp(0, width as isize - 1) as usize;
                let idx = (sy * width + sx) * 3;
                acc[0] += srgb_to_linear(srgb_input[idx].clamp(0.0, 1.0));
                acc[1] += srgb_to_linear(srgb_input[idx + 1].clamp(0.0, 1.0));
                acc[2] += srgb_to_linear(srgb_input[idx + 2].clamp(0.0, 1.0));
                cnt += 1.0;
            }
            let dst = (ty * tile_w + tx) * 3;
            tmp[dst] = acc[0] / cnt;
            tmp[dst + 1] = acc[1] / cnt;
            tmp[dst + 2] = acc[2] / cnt;
        }
    }
    for ty in 0..tile_h {
        for tx in 0..tile_w {
            let mut acc = [0.0_f32; 3];
            let mut cnt = 0.0_f32;
            for dy in -radius..=radius {
                let sy = (ty as isize + dy).clamp(0, tile_h as isize - 1) as usize;
                let idx = (sy * tile_w + tx) * 3;
                acc[0] += tmp[idx];
                acc[1] += tmp[idx + 1];
                acc[2] += tmp[idx + 2];
                cnt += 1.0;
            }
            let dst = (ty * tile_w + tx) * 3;
            out[dst] = linear_to_srgb((acc[0] / cnt).clamp(0.0, 1.0));
            out[dst + 1] = linear_to_srgb((acc[1] / cnt).clamp(0.0, 1.0));
            out[dst + 2] = linear_to_srgb((acc[2] / cnt).clamp(0.0, 1.0));
        }
    }
    out
}

fn mean_luma_gradient(rgb: &[f32], width: usize, height: usize) -> f64 {
    if width < 2 || height < 2 || rgb.len() != width * height * 3 {
        return 0.0;
    }
    let luma = |idx: usize| -> f32 {
        0.2126 * rgb[idx] + 0.7152 * rgb[idx + 1] + 0.0722 * rgb[idx + 2]
    };
    let sum: f64 = (0..height - 1)
        .into_par_iter()
        .map(|y| {
            let mut row_sum = 0.0_f64;
            for x in 0..width - 1 {
                let c = luma((y * width + x) * 3);
                let r = luma((y * width + x + 1) * 3);
                let d = luma(((y + 1) * width + x) * 3);
                row_sum += ((c - r).abs() + (c - d).abs()) as f64;
            }
            row_sum
        })
        .sum();
    sum / ((width - 1) * (height - 1)) as f64
}

fn sharpen_tile_positions(length: usize, tile_size: usize) -> Vec<usize> {
    if length <= tile_size {
        return vec![0];
    }
    let stride = tile_size - SHARPEN_TILE_OVERLAP;
    let mut positions = Vec::new();
    let mut pos = 0;
    while pos + tile_size < length {
        positions.push(pos);
        pos += stride;
    }
    positions.push(length - tile_size);
    positions
}

static SHARPENER: OnceLock<Mutex<HashMap<(PathBuf, bool), Sharpener>>> = OnceLock::new();

pub fn sharpen_linear_rgb(
    model_path: &Path,
    rgb: &[f32],
    width: u32,
    height: u32,
    strength: f32,
    cancel: &AtomicBool,
) -> Result<Vec<f32>, String> {
    sharpen_linear_rgb_with_progress(model_path, rgb, width, height, strength, cancel, &mut |_, _| {})
}

pub fn sharpen_linear_rgb_with_progress(
    model_path: &Path,
    rgb: &[f32],
    width: u32,
    height: u32,
    strength: f32,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(usize, usize),
) -> Result<Vec<f32>, String> {
    restore_linear_rgb_with_progress(
        model_path,
        SHARPEN_MODEL_SHA256,
        "AI sharpen",
        false,
        rgb,
        width,
        height,
        strength,
        5.0,
        5.0,
        cancel,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn restore_linear_rgb_with_progress(
    model_path: &Path,
    expected_sha256: &str,
    label: &str,
    allow_directml: bool,
    rgb: &[f32],
    width: u32,
    height: u32,
    strength: f32,
    max_strength: f32,
    max_blend_strength: f32,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(usize, usize),
) -> Result<Vec<f32>, String> {
    restore_linear_rgb_with_roi_progress(
        model_path,
        expected_sha256,
        label,
        allow_directml,
        rgb,
        width,
        height,
        strength,
        max_strength,
        max_blend_strength,
        None,
        cancel,
        on_progress,
    )
}

/// Coordinates of a single tile on the global image-space AI tiling grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileCoord {
    pub x: usize,
    pub y: usize,
    pub tile_size: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn restore_linear_rgb_region_with_tile_cache(
    model_path: &Path,
    expected_sha256: &str,
    label: &str,
    allow_directml: bool,
    full_rgb: &[f32],
    full_width: u32,
    full_height: u32,
    region: (u32, u32, u32, u32),
    strength: f32,
    max_strength: f32,
    max_blend_strength: f32,
    region_roi_mask: Option<&[u8]>,
    tile_lookup: &mut dyn FnMut(TileCoord) -> Option<Vec<f32>>,
    tile_store: &mut dyn FnMut(TileCoord, Vec<f32>),
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(usize, usize),
) -> Result<Vec<f32>, String> {
    let fw = full_width as usize;
    let fh = full_height as usize;
    let (rx_u, ry_u, rw_u, rh_u) = region;
    let rx = rx_u as usize;
    let ry = ry_u as usize;
    let rw = rw_u as usize;
    let rh = rh_u as usize;
    let full_pixels = fw
        .checked_mul(fh)
        .ok_or_else(|| format!("{label} image dimensions overflow"))?;
    let region_pixels = rw
        .checked_mul(rh)
        .ok_or_else(|| format!("{label} region dimensions overflow"))?;
    if fw == 0
        || fh == 0
        || rw == 0
        || rh == 0
        || rx.saturating_add(rw) > fw
        || ry.saturating_add(rh) > fh
        || full_rgb.len() != full_pixels.saturating_mul(3)
    {
        return Err(format!("{label} received invalid region or RGB buffer"));
    }
    if !strength.is_finite() || !(0.0..=max_strength).contains(&strength) {
        return Err(format!(
            "AI restoration strength must be between 0 and {}%",
            (max_strength * 100.0).round() as u32
        ));
    }
    if cancel.load(Ordering::Relaxed) {
        return Err("AI sharpen cancelled".to_string());
    }
    let extract_region = || -> Vec<f32> {
        let mut out = Vec::with_capacity(region_pixels * 3);
        for y in ry..ry + rh {
            let start = (y * fw + rx) * 3;
            out.extend_from_slice(&full_rgb[start..start + rw * 3]);
        }
        out
    };
    if strength == 0.0 {
        return Ok(extract_region());
    }
    if let Some(mask) = region_roi_mask {
        if mask.len() != region_pixels {
            return Err(format!("{label} ROI mask dimensions do not match region"));
        }
        if !mask.par_iter().any(|&v| v > 0) {
            return Ok(extract_region());
        }
    }
    // Very small crops fall back to fast deconvolution (matches sharpen_linear_rgb).
    if max_blend_strength > 1.0 && rw.min(rh) < 256 {
        let crop = extract_region();
        return deconvolve_linear_rgb_with_progress(
            &crop,
            rw_u,
            rh_u,
            strength.clamp(0.0, 5.0),
            cancel,
            on_progress,
        );
    }

    let runners = SHARPENER.get_or_init(|| Mutex::new(HashMap::new()));
    let mut runners = runners
        .lock()
        .map_err(|_| format!("{label} runtime lock was poisoned"))?;
    let key = (model_path.to_path_buf(), allow_directml);
    if !runners.contains_key(&key) {
        runners.retain(|k, _| k.1 != allow_directml);
        let loaded = Sharpener::load(model_path, expected_sha256, label, allow_directml)?;
        runners.insert(key.clone(), loaded);
    }
    let runner = runners.get_mut(&key).expect("model initialized");
    let tile_size = runner.tile_size;
    let exposure_scale = crate::compute_robust_exposure_scale(full_rgb);
    let full_window = hann_window(tile_size);
    let xs = sharpen_tile_positions(fw, tile_size);
    let ys = sharpen_tile_positions(fh, tile_size);

    // Collect only tiles on the global image-space grid that intersect `region`
    // (and overlap a non-zero ROI mask pixel if masked).
    let mut tiles: Vec<(usize, usize, usize, usize, bool)> = Vec::new();
    let mut missing_count = 0usize;
    for &ty in &ys {
        let th = tile_size.min(fh - ty);
        if ty + th <= ry || ty >= ry + rh {
            continue;
        }
        for &tx in &xs {
            let tw = tile_size.min(fw - tx);
            if tx + tw <= rx || tx >= rx + rw {
                continue;
            }
            let active = region_roi_mask.is_none_or(|mask| {
                let ix0 = tx.max(rx) - rx;
                let iy0 = ty.max(ry) - ry;
                let ix1 = (tx + tw).min(rx + rw) - rx;
                let iy1 = (ty + th).min(ry + rh) - ry;
                crate::tile_has_active_mask(mask, rw, ix0, iy0, ix1 - ix0, iy1 - iy0)
            });
            if active && tile_lookup(TileCoord { x: tx, y: ty, tile_size }).is_none() {
                missing_count += 1;
            }
            tiles.push((tx, ty, tw, th, active));
        }
    }

    let total_to_run = missing_count.max(1);
    let mut completed = 0usize;
    let mut accumulated = vec![0.0_f32; region_pixels * 3];
    let mut weight_sum = vec![0.0_f32; region_pixels];

    for (tx, ty, tw, th, active) in tiles {
        if cancel.load(Ordering::Relaxed) {
            return Err("AI sharpen cancelled".to_string());
        }
        let custom_x;
        let window_x = if tw == tile_size {
            &full_window
        } else {
            custom_x = hann_window(tw);
            &custom_x
        };
        let custom_y;
        let window_y = if th == tile_size {
            &full_window
        } else {
            custom_y = hann_window(th);
            &custom_y
        };
        let ix0 = tx.max(rx);
        let iy0 = ty.max(ry);
        let ix1 = (tx + tw).min(rx + rw);
        let iy1 = (ty + th).min(ry + rh);

        if !active {
            for gy in iy0..iy1 {
                let wy = window_y[gy - ty];
                let reg_row = (gy - ry) * rw;
                let full_row = gy * fw;
                for gx in ix0..ix1 {
                    let w = window_x[gx - tx] * wy;
                    let r_idx = reg_row + (gx - rx);
                    weight_sum[r_idx] += w;
                    let f_src = (full_row + gx) * 3;
                    let dst = r_idx * 3;
                    for c in 0..3 {
                        accumulated[dst + c] +=
                            linear_to_srgb((full_rgb[f_src + c] / exposure_scale).clamp(0.0, 1.0))
                                * w;
                    }
                }
            }
            continue;
        }

        let coord = TileCoord { x: tx, y: ty, tile_size };
        let tile_srgb = if let Some(cached) = tile_lookup(coord)
            && cached.len() == tw * th * 3
        {
            cached
        } else {
            let padded_w = tile_size;
            let padded_h = tile_size;
            let plane_len = padded_w * padded_h;
            let mut image_tensor = vec![0.0_f32; 3 * plane_len];
            let mut input_tile_srgb = vec![0.0_f32; tw * th * 3];
            for py in 0..th {
                let full_row = (ty + py) * fw + tx;
                let dst_row = py * tw * 3;
                for px in 0..tw {
                    let src = (full_row + px) * 3;
                    let dst = dst_row + px * 3;
                    for c in 0..3 {
                        input_tile_srgb[dst + c] =
                            linear_to_srgb((full_rgb[src + c] / exposure_scale).clamp(0.0, 1.0));
                    }
                }
            }
            for py in 0..padded_h {
                let sy = reflect_index(py, th);
                let src_row = sy * tw;
                let dst_row = py * padded_w;
                for px in 0..padded_w {
                    let sx = reflect_index(px, tw);
                    let src = (src_row + sx) * 3;
                    let dst = dst_row + px;
                    image_tensor[dst] = input_tile_srgb[src];
                    image_tensor[plane_len + dst] = input_tile_srgb[src + 1];
                    image_tensor[2 * plane_len + dst] = input_tile_srgb[src + 2];
                }
            }
            let image = Tensor::from_array((
                [1_usize, 3, padded_h, padded_w],
                image_tensor.into_boxed_slice(),
            ))
            .map_err(|error| format!("Unable to prepare AI sharpen image tensor: {error}"))?;
            let outputs = runner
                .session
                .run(ort::inputs![runner.input_name.as_str() => image])
                .map_err(|error| format!("AI sharpen inference failed: {error}"))?;
            let (_, output_data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|error| format!("Unable to read AI sharpen output: {error}"))?;
            if output_data.len() != 3 * plane_len {
                return Err(format!(
                    "AI sharpen model returned {} values for a {}x{} tile",
                    output_data.len(),
                    padded_w,
                    padded_h
                ));
            }
            let mut tile_exploded = false;
            let mut tile_delta_sum = 0.0_f64;
            'check_cached_tile: for py in 0..th {
                let src_row = py * padded_w;
                let in_row = py * tw * 3;
                for px in 0..tw {
                    let s = src_row + px;
                    let inp = in_row + px * 3;
                    for c in 0..3 {
                        let v = output_data[c * plane_len + s];
                        if !v.is_finite() {
                            return Err("AI sharpen model returned non-finite pixels".to_string());
                        }
                        if !(-2.0..=3.0).contains(&v) {
                            tile_exploded = true;
                            break 'check_cached_tile;
                        }
                        tile_delta_sum += (v - input_tile_srgb[inp + c]).abs() as f64;
                    }
                }
            }
            if !tile_exploded && tile_delta_sum / (tw * th * 3) as f64 > 0.45 {
                tile_exploded = true;
            }
            let produced = if tile_exploded && max_blend_strength <= 1.0 {
                smooth_tile_fallback(&input_tile_srgb, tw, th, 0, 0, tw, th)
            } else if tile_exploded {
                input_tile_srgb
            } else {
                let mut out_srgb = vec![0.0_f32; tw * th * 3];
                for py in 0..th {
                    let src_row = py * padded_w;
                    let dst_row = py * tw * 3;
                    for px in 0..tw {
                        let s = src_row + px;
                        let dst = dst_row + px * 3;
                        for c in 0..3 {
                            out_srgb[dst + c] = output_data[c * plane_len + s].clamp(0.0, 1.0);
                        }
                    }
                }
                out_srgb
            };
            tile_store(coord, produced.clone());
            completed += 1;
            on_progress(completed, total_to_run);
            produced
        };

        for gy in iy0..iy1 {
            let py = gy - ty;
            let wy = window_y[py];
            let reg_row = (gy - ry) * rw;
            let tile_row = py * tw;
            for gx in ix0..ix1 {
                let px = gx - tx;
                let w = window_x[px] * wy;
                let r_idx = reg_row + (gx - rx);
                weight_sum[r_idx] += w;
                let t_src = (tile_row + px) * 3;
                let dst = r_idx * 3;
                for c in 0..3 {
                    accumulated[dst + c] += tile_srgb[t_src + c] * w;
                }
            }
        }
    }

    let blend_strength = strength.min(max_blend_strength);
    let mut region_input = Vec::with_capacity(region_pixels * 3);
    for y in ry..ry + rh {
        let start = (y * fw + rx) * 3;
        region_input.extend_from_slice(&full_rgb[start..start + rw * 3]);
    }
    accumulated
        .par_chunks_exact_mut(3)
        .zip(region_input.par_chunks_exact(3).zip(weight_sum.par_iter().copied()))
        .try_for_each(|(pixel, (input, weight))| {
            if weight <= 0.0 {
                return Err("AI sharpen left an uncovered region pixel".to_string());
            }
            for c in 0..3 {
                let original = input[c];
                let original_scaled = original / exposure_scale;
                let model_input = original_scaled.clamp(0.0, 1.0);
                let restored_scaled = srgb_to_linear((pixel[c] / weight).clamp(0.0, 1.0))
                    + (original_scaled - model_input);
                let restored = restored_scaled * exposure_scale;
                pixel[c] = blend_denoised_value(original, restored, blend_strength).max(0.0);
            }
            Ok(())
        })?;
    crate::preserve_low_frequency_color(&region_input, &mut accumulated, rw, rh);
    Ok(accumulated)
}

#[allow(clippy::too_many_arguments)]
pub fn restore_linear_rgb_with_roi_progress(
    model_path: &Path,
    expected_sha256: &str,
    label: &str,
    allow_directml: bool,
    rgb: &[f32],
    width: u32,
    height: u32,
    strength: f32,
    max_strength: f32,
    max_blend_strength: f32,
    roi_mask: Option<&[u8]>,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(usize, usize),
) -> Result<Vec<f32>, String> {
    let pixel_count = (width as usize).saturating_mul(height as usize);
    if let Some(mask) = roi_mask {
        if mask.len() != pixel_count {
            return Err(format!("{label} ROI mask dimensions do not match image"));
        }
        if !mask.par_iter().any(|&v| v > 0) {
            return Ok(rgb.to_vec());
        }
    }
    let runners = SHARPENER.get_or_init(|| Mutex::new(HashMap::new()));
    let mut runners = runners
        .lock()
        .map_err(|_| format!("{label} runtime lock was poisoned"))?;
    let key = (model_path.to_path_buf(), allow_directml);
    if !runners.contains_key(&key) {
        // Evict any previously cached session on the same execution provider before
        // loading the next model so DirectML VRAM arenas do not accumulate across models.
        runners.retain(|k, _| k.1 != allow_directml);
        let loaded = Sharpener::load(model_path, expected_sha256, label, allow_directml)?;
        runners.insert(key.clone(), loaded);
    }
    runners
        .get_mut(&key)
        .expect("model initialized")
        .sharpen_linear_rgb(
            rgb,
            width,
            height,
            strength,
            max_strength,
            max_blend_strength,
            roi_mask,
            cancel,
            on_progress,
        )
}

/// Fast, artifact-free edge-aware Richardson-Lucy luminance deconvolution on scene-linear RGB.
pub fn deconvolve_linear_rgb_with_progress(
    rgb: &[f32],
    width: u32,
    height: u32,
    strength: f32,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(usize, usize),
) -> Result<Vec<f32>, String> {
    let width = width as usize;
    let height = height as usize;
    let pixel_count = width
        .checked_mul(height)
        .ok_or_else(|| "Fast deconvolution image dimensions overflow".to_string())?;
    if width == 0 || height == 0 || rgb.len() != pixel_count.saturating_mul(3) {
        return Err("Fast deconvolution received an invalid RGB buffer".to_string());
    }
    if !strength.is_finite() {
        return Err("AI sharpen strength must be finite".to_string());
    }
    if !(0.0..=5.0).contains(&strength) {
        return Err("AI sharpen strength must be between 0 and 500%".to_string());
    }
    if cancel.load(Ordering::Relaxed) {
        return Err("AI sharpen cancelled".to_string());
    }
    if rgb.iter().any(|value| !value.is_finite()) {
        return Err("AI sharpen input contains non-finite pixel values".to_string());
    }
    if strength == 0.0 || width < 3 || height < 3 {
        on_progress(1, 1);
        return Ok(rgb.to_vec());
    }

    const ITERS: usize = 8;
    let exposure_scale = rgb.par_iter().copied().reduce(|| 1.0_f32, f32::max);
    let lum_srgb: Vec<f32> = rgb
        .par_chunks_exact(3)
        .map(|p| {
            let lin = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0);
            linear_to_srgb((lin / exposure_scale).clamp(0.0, 1.0)).max(1e-4)
        })
        .collect();

    let mut estimate = lum_srgb.clone();
    let mut convolved = vec![0.0_f32; pixel_count];
    let mut ratio = vec![0.0_f32; pixel_count];
    let mut correction = vec![0.0_f32; pixel_count];
    let mut scratch = vec![0.0_f32; pixel_count];

    for iter in 0..ITERS {
        if cancel.load(Ordering::Relaxed) {
            return Err("AI sharpen cancelled".to_string());
        }
        gaussian_blur_7tap(&estimate, &mut scratch, &mut convolved, width, height);
        ratio
            .par_iter_mut()
            .zip(lum_srgb.par_iter().zip(convolved.par_iter()))
            .for_each(|(r, (&obs, &conv))| {
                *r = obs / conv.max(1e-4);
            });
        gaussian_blur_7tap(&ratio, &mut scratch, &mut correction, width, height);
        estimate
            .par_iter_mut()
            .zip(correction.par_iter())
            .for_each(|(est, &corr)| {
                *est = (*est * corr).clamp(1e-4, 1.0);
            });
        on_progress(iter + 1, ITERS);
    }

    let mut out = rgb.to_vec();
    out.par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(idx, pixel)| {
            let x = idx % width;
            let y = idx / width;
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(width - 1);
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(height - 1);
            let l_orig = lum_srgb[idx];
            // Suppress deconvolution on flat/noisy regions while keeping textures & edges strong.
            let grad = (lum_srgb[y * width + xp] - lum_srgb[y * width + xm]).abs()
                + (lum_srgb[yp * width + x] - lum_srgb[ym * width + x]).abs();
            let edge_weight = (grad / (grad + 0.008)).clamp(0.15, 1.0);
            let l_target = (l_orig + (estimate[idx] - l_orig) * edge_weight * strength)
                .clamp(1e-4, 1.0);

            let orig_lin = srgb_to_linear(l_orig).max(1e-5);
            let target_lin = srgb_to_linear(l_target);
            let gain = (target_lin / orig_lin).clamp(0.25, 3.0);
            for ch in pixel.iter_mut().take(3) {
                if *ch > 0.0 {
                    *ch *= gain;
                }
            }
        });

    crate::preserve_low_frequency_color(rgb, &mut out, width, height);

    Ok(out)
}

fn gaussian_blur_7tap(
    src: &[f32],
    scratch: &mut [f32],
    dst: &mut [f32],
    width: usize,
    height: usize,
) {
    // 1D normalized Gaussian kernel (sigma ~ 1.15)
    const K0: f32 = 0.3202;
    const K1: f32 = 0.2335;
    const K2: f32 = 0.0888;
    const K3: f32 = 0.0176;

    scratch
        .par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let row = &src[y * width..(y + 1) * width];
            for x in 0..width {
                let xm3 = x.saturating_sub(3);
                let xm2 = x.saturating_sub(2);
                let xm1 = x.saturating_sub(1);
                let xp1 = (x + 1).min(width - 1);
                let xp2 = (x + 2).min(width - 1);
                let xp3 = (x + 3).min(width - 1);
                out_row[x] = K0 * row[x]
                    + K1 * (row[xm1] + row[xp1])
                    + K2 * (row[xm2] + row[xp2])
                    + K3 * (row[xm3] + row[xp3]);
            }
        });

    dst.par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let ym3 = y.saturating_sub(3) * width;
            let ym2 = y.saturating_sub(2) * width;
            let ym1 = y.saturating_sub(1) * width;
            let y0 = y * width;
            let yp1 = (y + 1).min(height - 1) * width;
            let yp2 = (y + 2).min(height - 1) * width;
            let yp3 = (y + 3).min(height - 1) * width;
            for x in 0..width {
                out_row[x] = K0 * scratch[y0 + x]
                    + K1 * (scratch[ym1 + x] + scratch[yp1 + x])
                    + K2 * (scratch[ym2 + x] + scratch[yp2 + x])
                    + K3 * (scratch[ym3 + x] + scratch[yp3 + x]);
            }
        });
}

/// Returns the tight `(x0, y0, x1, y1)` pixel bounds (exclusive `x1`, `y1`) of non-zero mask pixels.
fn mask_active_bbox(mask: &[u8], width: usize, height: usize) -> Option<(usize, usize, usize, usize)> {
    let mut min_x = width;
    let mut min_y = height;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut found = false;
    for y in 0..height {
        let row = &mask[y * width..(y + 1) * width];
        if let Some(first_x) = row.iter().position(|&v| v > 0) {
            let last_x = row.iter().rposition(|&v| v > 0).unwrap_or(first_x);
            found = true;
            min_x = min_x.min(first_x);
            max_x = max_x.max(last_x + 1);
            if y < min_y {
                min_y = y;
            }
            max_y = y + 1;
        }
    }
    found.then_some((min_x, min_y, max_x, max_y))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_sharpens_a_small_linear_rgb_image() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("rawsuite-develop-app")
            .join("resources")
            .join("ai")
            .join(SHARPEN_MODEL_FILE);
        let mut rgb = Vec::with_capacity(64 * 64 * 3);
        for y in 0..64 {
            for x in 0..64 {
                let v = if x < 32 { 0.12 } else { 0.45 };
                let blur = if (28..36).contains(&x) {
                    0.28 + (y % 4) as f32 * 0.01
                } else {
                    v
                };
                rgb.extend([blur, blur, blur]);
            }
        }
        let output = sharpen_linear_rgb(&model, &rgb, 64, 64, 0.75, &AtomicBool::new(false))
            .expect("sharpen test image");
        assert_eq!(output.len(), rgb.len());
        assert!(output.iter().all(|value| value.is_finite()));
        assert_ne!(output, rgb);
        // Neutral gray input must stay neutral (catches DirectML rainbow checkerboard artifacts).
        assert!(
            output
                .as_chunks::<3>().0.iter()
                .all(|p| (p[0] - p[1]).abs() < 0.03 && (p[1] - p[2]).abs() < 0.03),
            "AI sharpen introduced unexpected color divergence on neutral input"
        );
    }

    #[test]
    fn model_sharpens_smooth_and_multi_tile_neutral_without_color_divergence() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("rawsuite-develop-app")
            .join("resources")
            .join("ai")
            .join(SHARPEN_MODEL_FILE);
        // Smooth 640x640 neutral gradient (forces 2x2 tiles with low local variance).
        let mut rgb = Vec::with_capacity(640 * 640 * 3);
        for y in 0..640 {
            for x in 0..640 {
                let v = 0.15 + 0.25 * (x as f32 / 640.0) + 0.10 * (y as f32 / 640.0);
                rgb.extend([v, v, v]);
            }
        }
        let output = sharpen_linear_rgb(&model, &rgb, 640, 640, 0.29, &AtomicBool::new(false))
            .expect("sharpen smooth multi-tile image");
        let max_diff = output
            .as_chunks::<3>().0.iter()
            .map(|p| (p[0] - p[1]).abs().max((p[1] - p[2]).abs()))
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 0.03,
            "AI sharpen produced color divergence on smooth 640x640 neutral input: max_diff={max_diff}"
        );
    }

    #[test]
    fn fast_deconvolve_sharpens_without_color_divergence() {
        let mut rgb = Vec::with_capacity(64 * 64 * 3);
        for y in 0..64 {
            for x in 0..64 {
                let v = if x < 30 {
                    0.12
                } else if x > 34 {
                    0.45
                } else {
                    0.12 + (0.45 - 0.12) * ((x - 30) as f32 / 4.0)
                };
                let _ = y;
                rgb.extend([v, v, v]);
            }
        }
        let mut last_progress = (0, 0);
        let output = deconvolve_linear_rgb_with_progress(
            &rgb,
            64,
            64,
            0.75,
            &AtomicBool::new(false),
            &mut |c, t| last_progress = (c, t),
        )
        .expect("fast deconvolve test image");
        assert_eq!(output.len(), rgb.len());
        assert_eq!(last_progress, (8, 8));
        assert!(output.iter().all(|v| v.is_finite()));
        assert_ne!(output, rgb);
        assert!(
            output
                .as_chunks::<3>().0.iter()
                .all(|p| (p[0] - p[1]).abs() < 1e-5 && (p[1] - p[2]).abs() < 1e-5),
            "Fast deconvolution altered neutral gray balance"
        );
    }

    #[test]
    fn scunet_gan_caps_blend_strength_at_one_to_avoid_extrapolation_noise() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("rawsuite-develop-app")
            .join("resources")
            .join("ai")
            .join(crate::SCUNET_GAN_MODEL_FILE);
        assert!(
            model.is_file(),
            "expected bundled AI model at {} (run git lfs pull)",
            model.display()
        );
        let mut rgb = Vec::with_capacity(64 * 64 * 3);
        for y in 0..64 {
            for x in 0..64 {
                let n = if (x + y) % 2 == 0 { 0.02 } else { -0.02 };
                let v = (0.25_f32 + n).clamp(0.0, 1.0);
                rgb.extend([v, v, v]);
            }
        }
        let out_100 = restore_linear_rgb_with_progress(
            &model,
            crate::SCUNET_GAN_MODEL_SHA256,
            "SCUNet GAN",
            false,
            &rgb,
            64,
            64,
            1.0,
            20.0,
            1.0,
            &AtomicBool::new(false),
            &mut |_, _| {},
        )
        .expect("scunet gan 100%");
        let out_200 = restore_linear_rgb_with_progress(
            &model,
            crate::SCUNET_GAN_MODEL_SHA256,
            "SCUNet GAN",
            false,
            &rgb,
            64,
            64,
            2.0,
            20.0,
            1.0,
            &AtomicBool::new(false),
            &mut |_, _| {},
        )
        .expect("scunet gan 200%");
        assert_eq!(out_100, out_200);
        assert!(out_200.iter().all(|&v| v >= 0.0 && v.is_finite()));
    }

    #[test]
    fn nafnet_sidd_denoises_without_color_divergence_or_extrapolation() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("rawsuite-develop-app")
            .join("resources")
            .join("ai")
            .join(NAFNET_SIDD_MODEL_FILE);
        assert!(
            model.is_file(),
            "expected bundled AI model at {} (run git lfs pull)",
            model.display()
        );
        let mut rgb = Vec::with_capacity(64 * 64 * 3);
        for y in 0..64 {
            for x in 0..64 {
                let n = if (x + y) % 2 == 0 { 0.025 } else { -0.025 };
                let v = (0.22_f32 + n).clamp(0.0, 1.0);
                rgb.extend([v, v, v]);
            }
        }
        let out_100 = restore_linear_rgb_with_progress(
            &model,
            NAFNET_SIDD_MODEL_SHA256,
            "NAFNet SIDD",
            false,
            &rgb,
            64,
            64,
            1.0,
            20.0,
            1.0,
            &AtomicBool::new(false),
            &mut |_, _| {},
        )
        .expect("nafnet sidd 100%");
        let out_200 = restore_linear_rgb_with_progress(
            &model,
            NAFNET_SIDD_MODEL_SHA256,
            "NAFNet SIDD",
            false,
            &rgb,
            64,
            64,
            2.0,
            20.0,
            1.0,
            &AtomicBool::new(false),
            &mut |_, _| {},
        )
        .expect("nafnet sidd 200%");
        assert_eq!(out_100, out_200);
        assert!(
            out_100
                .as_chunks::<3>()
                .0
                .iter()
                .all(|p| (p[0] - p[1]).abs() < 0.03 && (p[1] - p[2]).abs() < 0.03),
            "NAFNet SIDD introduced unexpected color divergence on neutral input"
        );
    }

    #[test]
    fn restormer_defocus_and_motion_run_cleanly_on_neutral_patch() {
        let ai_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("rawsuite-develop-app")
            .join("resources")
            .join("ai");
        let mut rgb = Vec::with_capacity(64 * 64 * 3);
        for y in 0..64 {
            for x in 0..64 {
                let v = if x < 30 {
                    0.15_f32
                } else if x > 34 {
                    0.45_f32
                } else {
                    0.15 + (0.45 - 0.15) * ((x - 30) as f32 / 4.0)
                };
                let _ = y;
                rgb.extend([v, v, v]);
            }
        }
        for (file, sha, label) in [
            (
                RESTORMER_DEFOCUS_MODEL_FILE,
                RESTORMER_DEFOCUS_MODEL_SHA256,
                "Restormer Defocus",
            ),
            (
                RESTORMER_MOTION_MODEL_FILE,
                RESTORMER_MOTION_MODEL_SHA256,
                "Restormer Motion",
            ),
        ] {
            let model = ai_dir.join(file);
            if !model.is_file() {
                continue;
            }
            for allow_gpu in [false, true] {
                let out = restore_linear_rgb_with_progress(
                    &model,
                    sha,
                    label,
                    allow_gpu,
                    &rgb,
                    64,
                    64,
                    0.75,
                    5.0,
                    5.0,
                    &AtomicBool::new(false),
                    &mut |_, _| {},
                )
                .expect(label);
                assert_eq!(out.len(), rgb.len());
                assert!(out.iter().all(|&v| v >= 0.0 && v.is_finite()));
                assert!(
                    out.as_chunks::<3>()
                        .0
                        .iter()
                        .all(|p| (p[0] - p[1]).abs() < 0.03 && (p[1] - p[2]).abs() < 0.03),
                    "{label} (gpu={allow_gpu}) introduced unexpected color divergence on neutral input"
                );
                assert!(
                    mean_luma_gradient(&out, 64, 64) >= mean_luma_gradient(&rgb, 64, 64),
                    "{label} (gpu={allow_gpu}) blurred a low-resolution crop instead of sharpening it"
                );
            }
        }
    }

    #[test]
    fn scunet_gan_and_psnr_run_with_directml_enabled() {
        let ai_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("rawsuite-develop-app")
            .join("resources")
            .join("ai");
        let rgb = vec![0.25_f32; 64 * 64 * 3];
        for (file, sha, label) in [
            (
                SCUNET_GAN_MODEL_FILE,
                SCUNET_GAN_MODEL_SHA256,
                "SCUNet GAN DirectML",
            ),
            (
                SCUNET_PSNR_MODEL_FILE,
                SCUNET_PSNR_MODEL_SHA256,
                "SCUNet PSNR DirectML",
            ),
        ] {
            let model = ai_dir.join(file);
            if !model.is_file() {
                continue;
            }
            let out = restore_linear_rgb_with_progress(
                &model,
                sha,
                label,
                true,
                &rgb,
                64,
                64,
                1.0,
                20.0,
                1.0,
                &AtomicBool::new(false),
                &mut |_, _| {},
            )
            .expect(label);
            assert_eq!(out.len(), rgb.len());
            assert!(out.iter().all(|&v| v >= 0.0 && v.is_finite()));
        }
    }

    #[test]
    fn mask_active_bbox_finds_tight_bounds_and_empty() {
        let w = 10;
        let h = 8;
        let mut mask = vec![0u8; w * h];
        assert_eq!(mask_active_bbox(&mask, w, h), None);
        mask[2 * w + 3] = 1;
        mask[5 * w + 7] = 255;
        assert_eq!(mask_active_bbox(&mask, w, h), Some((3, 2, 8, 6)));
    }

    #[test]
    fn tile_coord_grid_covers_region_with_stable_keys() {
        let xs = sharpen_tile_positions(1600, 512);
        let ys = sharpen_tile_positions(1200, 512);
        // Overlapping global tile grid stays identical regardless of viewport pan.
        assert_eq!(xs.first(), Some(&0));
        assert_eq!(*xs.last().unwrap() + 512, 1600);
        assert_eq!(ys.first(), Some(&0));
        assert_eq!(*ys.last().unwrap() + 512, 1200);
        let c1 = TileCoord {
            x: xs[1],
            y: ys[1],
            tile_size: 512,
        };
        assert_eq!(c1.x, 512 - SHARPEN_TILE_OVERLAP);
        assert_eq!(c1.y, 512 - SHARPEN_TILE_OVERLAP);
    }
}
