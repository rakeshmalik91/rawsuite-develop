use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

mod depth;
mod segment;
mod sharpen;
mod upscale;

static ORT_ENVIRONMENT: OnceLock<(PathBuf, Result<ort::environment::Environment, String>)> =
    OnceLock::new();

pub(crate) fn ort_environment(
    runtime_path: &Path,
) -> Result<&'static ort::environment::Environment, String> {
    let runtime_path = std::fs::canonicalize(runtime_path).map_err(|error| {
        format!(
            "Unable to access ONNX Runtime at {}: {error}",
            runtime_path.display()
        )
    })?;
    let (initialized_path, result) = ORT_ENVIRONMENT.get_or_init(|| {
        let result = ort::init_from(&runtime_path)
            .map_err(|error| {
                format!(
                    "Unable to load ONNX Runtime from {}: {error}",
                    runtime_path.display()
                )
            })
            .and_then(|builder| {
                builder
                    .with_name("RawSuite Develop AI")
                    .build()
                    .map_err(|error| format!("Unable to initialize ONNX Runtime: {error}"))
            });
        (runtime_path.clone(), result)
    });
    if initialized_path != &runtime_path && result.is_err() {
        return Err(format!(
            "ONNX Runtime failed to initialize from {}; cannot load from {}",
            initialized_path.display(),
            runtime_path.display()
        ));
    }
    result.as_ref().map_err(Clone::clone)
}

pub(crate) fn create_ort_session_with_ep(
    environment: &ort::environment::Environment,
    model_path: &Path,
    label: &str,
    allow_directml: bool,
) -> Result<Session, String> {
    let threads = std::thread::available_parallelism()
        .map(|count| {
            let count = count.get();
            if allow_directml {
                count.min(4)
            } else {
                count.saturating_sub(1).clamp(4, 16)
            }
        })
        .unwrap_or(4);
    let build_base = || {
        Session::builder(environment)
            .map_err(|error| format!("Unable to create {label} session: {error}"))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|error| format!("Unable to optimize {label} session: {error}"))?
            .with_intra_threads(threads)
            .map_err(|error| format!("Unable to configure {label} session: {error}"))
    };
    #[cfg(target_os = "windows")]
    if allow_directml
        && let Ok(mut builder) = build_base().and_then(|b| {
            b.with_memory_pattern(false)
                .map_err(|error| format!("Unable to disable memory pattern for {label}: {error}"))?
                .with_parallel_execution(false)
                .map_err(|error| {
                    format!("Unable to disable parallel execution for {label}: {error}")
                })?
                .with_execution_providers([
                    ort::ep::DirectML::default().build(),
                    ort::ep::CPU::default().build(),
                ])
                .map_err(|error| format!("Unable to configure DirectML for {label}: {error}"))
        })
            && let Ok(session) = builder.commit_from_file(model_path) {
                return Ok(session);
            }
    #[cfg(not(target_os = "windows"))]
    let _ = allow_directml;
    build_base()?
        .commit_from_file(model_path)
        .map_err(|error| format!("Unable to load {label} model: {error}"))
}

pub(crate) fn onnxruntime_lib_filename() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "onnxruntime.dll"
    }
    #[cfg(target_os = "macos")]
    {
        "libonnxruntime.dylib"
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        "libonnxruntime.so"
    }
}

pub(crate) fn onnxruntime_lib_path(model_path: &Path) -> PathBuf {
    model_path.with_file_name(onnxruntime_lib_filename())
}

pub use depth::{
    DEPTH_MODEL_FILE, DEPTH_MODEL_ID, DEPTH_MODEL_SHA256, DEPTH_PRO_MODEL_FILE,
    DEPTH_PRO_MODEL_SHA256, DEPTH_V2_BASE_MODEL_FILE, DEPTH_V2_BASE_MODEL_SHA256,
    DEPTH_V3_BASE_DATA_FILE, DEPTH_V3_BASE_DATA_SHA256, DEPTH_V3_BASE_MODEL_FILE,
    DEPTH_V3_BASE_MODEL_SHA256, DepthMap, DepthModelKind, estimate_depth_for_kind_srgb_rgb8,
    estimate_depth_srgb_rgb8,
};
pub use segment::{
    SEGMENTATION_DECODER_FILE, SEGMENTATION_ENCODER_FILE, SEGMENTATION_MODEL_ID,
    SEMANTIC_MODEL_FILE, SEMANTIC_MODEL_ID, SemanticMaskTarget, compute_exposure_white_point,
    segment_point_linear_rgb, segment_point_linear_rgb_with_ep, segment_points_linear_rgb,
    segment_points_linear_rgb_with_detail, segment_points_linear_rgb_with_ep,
    segment_semantic_linear_rgb,
    segment_semantic_linear_rgb_with_ep,
};
pub use sharpen::{
    NAFNET_REDS_MODEL_FILE, NAFNET_REDS_MODEL_SHA256, NAFNET_SIDD_MODEL_FILE,
    NAFNET_SIDD_MODEL_SHA256, RESTORMER_DEFOCUS_MODEL_FILE, RESTORMER_DEFOCUS_MODEL_SHA256,
    RESTORMER_MOTION_MODEL_FILE, RESTORMER_MOTION_MODEL_SHA256, SCUNET_GAN_MODEL_FILE,
    SCUNET_GAN_MODEL_SHA256, SCUNET_PSNR_MODEL_FILE, SCUNET_PSNR_MODEL_SHA256, SHARPEN_MODEL_FILE,
    SHARPEN_MODEL_ID, SHARPEN_MODEL_SHA256, deconvolve_linear_rgb_with_progress,
    restore_linear_rgb_region_with_tile_cache, restore_linear_rgb_with_progress,
    restore_linear_rgb_with_roi_progress, sharpen_linear_rgb, sharpen_linear_rgb_with_progress,
    TileCoord,
};
pub use upscale::{
    MAX_UPSCALE_INPUT_EDGE, MAX_UPSCALE_INPUT_PIXELS, UPSCALE_FACTOR, UPSCALE_MODEL_FILE,
    UPSCALE_MODEL_ID, UPSCALE_MODEL_SHA256, upscale_2x_srgb_rgba8_with_progress,
    validate_upscale_dimensions,
};

pub const MODEL_ID: &str = "IvmeLabs/Ivme-Denoise-v1@a24c28a30e65cee740c65f86166326bf724838cc";
pub const MODEL_FILE: &str = "ivme-denoise-v1.onnx";
pub const MODEL_SHA256: &str = "0968a4e2bd370488cbd8c3b912b001259db44caf967b002eb9cb7768b4513d24";

const TILE_SIZE: usize = 896;
const TILE_OVERLAP: usize = 96;
const MODEL_DIVISOR: usize = 8;

struct Denoiser {
    session: Session,
}

impl Denoiser {
    fn load(model_path: &Path, allow_directml: bool) -> Result<Self, String> {
        let model_bytes = std::fs::read(model_path)
            .map_err(|error| format!("Unable to read AI denoise model: {error}"))?;
        let digest = format!("{:x}", Sha256::digest(&model_bytes));
        if digest != MODEL_SHA256 {
            return Err(format!(
                "AI denoise model checksum mismatch (expected {MODEL_SHA256}, got {digest})"
            ));
        }

        let runtime_path = onnxruntime_lib_path(model_path);
        let environment = ort_environment(&runtime_path)?;
        let session =
            create_ort_session_with_ep(environment, model_path, "AI denoise", allow_directml)?;

        for required in ["image", "sigma_map"] {
            if !session
                .inputs()
                .iter()
                .any(|input| input.name() == required)
            {
                return Err(format!(
                    "AI denoise model is missing the required '{required}' input"
                ));
            }
        }
        if session.outputs().is_empty() {
            return Err("AI denoise model has no output".to_string());
        }

        Ok(Self { session })
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_linear_rgb(
        &mut self,
        rgb: &[f32],
        width: u32,
        height: u32,
        strength: f32,
        roi_mask: Option<&[u8]>,
        cancel: &AtomicBool,
        on_progress: &mut impl FnMut(usize, usize),
    ) -> Result<Vec<f32>, String> {
        let width = width as usize;
        let height = height as usize;
        let pixel_count = width
            .checked_mul(height)
            .ok_or_else(|| "AI denoise image dimensions overflow".to_string())?;
        if width == 0 || height == 0 || rgb.len() != pixel_count.saturating_mul(3) {
            return Err("AI denoise received an invalid RGB buffer".to_string());
        }
        if !strength.is_finite() {
            return Err("AI denoise strength must be finite".to_string());
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("AI denoise cancelled".to_string());
        }
        if rgb.iter().any(|value| !value.is_finite()) {
            return Err("AI denoise input contains non-finite pixel values".to_string());
        }

        if !(0.0..=20.0).contains(&strength) {
            return Err("AI denoise strength must be between 0 and 2000%".to_string());
        }
        if strength == 0.0 {
            return Ok(rgb.to_vec());
        }

        if let Some(mask) = roi_mask {
            if mask.len() != pixel_count {
                return Err("AI denoise ROI mask dimensions do not match image".to_string());
            }
            if !mask.par_iter().any(|&v| v > 0) {
                return Ok(rgb.to_vec());
            }
        }

        let sigma_scale = strength.max(1.0);
        let blend_strength = if strength > 1.0 {
            (1.0 + (strength - 1.0) * 0.25).min(1.5)
        } else {
            strength
        };

        let exposure_scale = compute_robust_exposure_scale(rgb);
        let gray = build_srgb_luma(rgb, width, height, exposure_scale, cancel)?;
        let sigma_grid = estimate_sigma_grid(&gray, width, height, cancel)?;
        drop(gray);

        let mut accumulated = vec![0.0_f32; pixel_count.saturating_mul(3)];
        let mut weight_sum = vec![0.0_f32; pixel_count];
        let xs = tile_positions(width);
        let ys = tile_positions(height);
        let mut active_tiles = Vec::with_capacity(xs.len().saturating_mul(ys.len()));
        let mut total_tiles = 0usize;
        for &y in &ys {
            let tile_h = TILE_SIZE.min(height - y);
            for &x in &xs {
                let tile_w = TILE_SIZE.min(width - x);
                let active = roi_mask.is_none_or(|mask| {
                    tile_has_active_mask(mask, width, x, y, tile_w, tile_h)
                });
                if active {
                    total_tiles += 1;
                }
                active_tiles.push(active);
            }
        }
        let total_tiles = total_tiles.max(1);
        let mut completed_tiles = 0usize;
        let full_hann = hann_window(TILE_SIZE);
        let mut tile_idx = 0usize;

        for &y in &ys {
            for &x in &xs {
                if cancel.load(Ordering::Relaxed) {
                    return Err("AI denoise cancelled".to_string());
                }
                let is_active = active_tiles[tile_idx];
                tile_idx += 1;
                let tile_w = TILE_SIZE.min(width - x);
                let tile_h = TILE_SIZE.min(height - y);
                let custom_wx;
                let window_x = if tile_w == TILE_SIZE {
                    &full_hann
                } else {
                    custom_wx = hann_window(tile_w);
                    &custom_wx
                };
                let custom_wy;
                let window_y = if tile_h == TILE_SIZE {
                    &full_hann
                } else {
                    custom_wy = hann_window(tile_h);
                    &custom_wy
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
                                    linear_to_srgb((rgb[src + channel] / exposure_scale).clamp(0.0, 1.0))
                                        * weight;
                            }
                        }
                    }
                    continue;
                }
                let padded_w = align_up(tile_w, MODEL_DIVISOR);
                let padded_h = align_up(tile_h, MODEL_DIVISOR);
                let mut image_tensor = vec![0.0_f32; 3 * padded_w * padded_h];
                let mut sigma_tensor = vec![0.0_f32; padded_w * padded_h];
                let plane_len = padded_w * padded_h;
                let (plane_r, rest) = image_tensor.split_at_mut(plane_len);
                let (plane_g, plane_b) = rest.split_at_mut(plane_len);

                sigma_tensor
                    .par_chunks_mut(padded_w)
                    .zip(plane_r.par_chunks_mut(padded_w))
                    .zip(plane_g.par_chunks_mut(padded_w))
                    .zip(plane_b.par_chunks_mut(padded_w))
                    .enumerate()
                    .for_each(|(ty, (((s_row, r_row), g_row), b_row))| {
                        let sy = reflect_index(ty, tile_h);
                        let src_y = y + sy;
                        for tx in 0..padded_w {
                            let sx = reflect_index(tx, tile_w);
                            let src_x = x + sx;
                            let source = (src_y * width + src_x) * 3;
                            r_row[tx] = linear_to_srgb((rgb[source] / exposure_scale).clamp(0.0, 1.0));
                            g_row[tx] = linear_to_srgb((rgb[source + 1] / exposure_scale).clamp(0.0, 1.0));
                            b_row[tx] = linear_to_srgb((rgb[source + 2] / exposure_scale).clamp(0.0, 1.0));
                            s_row[tx] = (sigma_grid.sample(src_x, src_y) * sigma_scale).clamp(1.5, 60.0);
                        }
                    });

                let image = Tensor::from_array((
                    [1_usize, 3, padded_h, padded_w],
                    image_tensor.into_boxed_slice(),
                ))
                .map_err(|error| format!("Unable to prepare AI denoise image tensor: {error}"))?;
                let sigma = Tensor::from_array((
                    [1_usize, 1, padded_h, padded_w],
                    sigma_tensor.into_boxed_slice(),
                ))
                .map_err(|error| format!("Unable to prepare AI denoise noise tensor: {error}"))?;
                let outputs = self
                    .session
                    .run(ort::inputs!["image" => image, "sigma_map" => sigma])
                    .map_err(|error| format!("AI denoise inference failed: {error}"))?;
                let output = &outputs[0];
                let (_, output_data) = output
                    .try_extract_tensor::<f32>()
                    .map_err(|error| format!("Unable to read AI denoise output: {error}"))?;
                if output_data.len() != 3 * padded_w * padded_h {
                    return Err(format!(
                        "AI denoise model returned {} values for a {}x{} tile",
                        output_data.len(),
                        padded_w,
                        padded_h
                    ));
                }

                for (ty, &wy) in window_y.iter().enumerate().take(tile_h) {
                    for (tx, &wx) in window_x.iter().enumerate().take(tile_w) {
                        let source = ty * padded_w + tx;
                        let target_pixel = (y + ty) * width + x + tx;
                        let weight = wx * wy;
                        weight_sum[target_pixel] += weight;
                        for channel in 0..3 {
                            let value = output_data[channel * padded_w * padded_h + source];
                            if !value.is_finite() {
                                return Err(
                                    "AI denoise model returned non-finite pixels".to_string()
                                );
                            }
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
            return Err("AI denoise cancelled".to_string());
        }

        if weight_sum.par_iter().any(|&w| w <= 0.0) {
            return Err("AI denoise left an uncovered image pixel".to_string());
        }
        accumulated
            .par_chunks_exact_mut(3)
            .zip(rgb.par_chunks_exact(3))
            .zip(weight_sum.par_iter())
            .for_each(|((pixel, input), &weight)| {
                for channel in 0..3 {
                    let original = input[channel];
                    let original_scaled = original / exposure_scale;
                    let model_input = original_scaled.clamp(0.0, 1.0);
                    let denoised_scaled = srgb_to_linear((pixel[channel] / weight).clamp(0.0, 1.0))
                        + (original_scaled - model_input);
                    let denoised = denoised_scaled * exposure_scale;
                    pixel[channel] = blend_denoised_value(original, denoised, blend_strength).max(0.0);
                }
            });

        preserve_low_frequency_color(rgb, &mut accumulated, width, height);

        Ok(accumulated)
    }
}

/// Anchors the coarse-scale (low-frequency) luminance and color balance of `output`
/// to `input`, eliminating brightness/hue drift between preview and full-res export
/// while preserving all high-frequency AI denoising/sharpening detail.
pub(crate) fn preserve_low_frequency_color(
    input: &[f32],
    output: &mut [f32],
    width: usize,
    height: usize,
) {
    if width == 0 || height == 0 || input.len() != output.len() || input.len() != width * height * 3 {
        return;
    }
    let block = (width.max(height) / 96).clamp(16, 64);
    let blocks_x = width.div_ceil(block).max(1);
    let blocks_y = height.div_ceil(block).max(1);

    let mut delta_grid = vec![[0.0_f32; 3]; blocks_x * blocks_y];
    for by in 0..blocks_y {
        let y0 = by * block;
        let y1 = (y0 + block).min(height);
        for bx in 0..blocks_x {
            let x0 = bx * block;
            let x1 = (x0 + block).min(width);
            let mut sum = [0.0_f64; 3];
            let mut count = 0_usize;
            for y in y0..y1 {
                let row = y * width;
                for x in x0..x1 {
                    let idx = (row + x) * 3;
                    for c in 0..3 {
                        sum[c] += (input[idx + c] - output[idx + c]) as f64;
                    }
                    count += 1;
                }
            }
            if count > 0 {
                let inv = 1.0 / count as f64;
                delta_grid[by * blocks_x + bx] = [
                    (sum[0] * inv) as f32,
                    (sum[1] * inv) as f32,
                    (sum[2] * inv) as f32,
                ];
            }
        }
    }

    // 3x3 smooth pass over the coarse delta grid to prevent block seams
    let mut smoothed = delta_grid.clone();
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut acc = [0.0_f32; 3];
            let mut w_sum = 0.0_f32;
            for dy in -1_isize..=1 {
                let sy = (by as isize + dy).clamp(0, blocks_y as isize - 1) as usize;
                let wy = if dy == 0 { 2.0 } else { 1.0 };
                for dx in -1_isize..=1 {
                    let sx = (bx as isize + dx).clamp(0, blocks_x as isize - 1) as usize;
                    let wx = if dx == 0 { 2.0 } else { 1.0 };
                    let w = wx * wy;
                    let d = delta_grid[sy * blocks_x + sx];
                    for c in 0..3 {
                        acc[c] += d[c] * w;
                    }
                    w_sum += w;
                }
            }
            smoothed[by * blocks_x + bx] = [acc[0] / w_sum, acc[1] / w_sum, acc[2] / w_sum];
        }
    }

    let inv_block = 1.0 / block as f32;
    output
        .par_chunks_exact_mut(width * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let gy = ((y as f32 + 0.5) * inv_block - 0.5).clamp(0.0, (blocks_y - 1) as f32);
            let y0 = gy.floor() as usize;
            let y1 = (y0 + 1).min(blocks_y - 1);
            let fy = gy - y0 as f32;
            for x in 0..width {
                let gx = ((x as f32 + 0.5) * inv_block - 0.5).clamp(0.0, (blocks_x - 1) as f32);
                let x0 = gx.floor() as usize;
                let x1 = (x0 + 1).min(blocks_x - 1);
                let fx = gx - x0 as f32;

                let d00 = smoothed[y0 * blocks_x + x0];
                let d10 = smoothed[y0 * blocks_x + x1];
                let d01 = smoothed[y1 * blocks_x + x0];
                let d11 = smoothed[y1 * blocks_x + x1];
                let px = &mut row[x * 3..x * 3 + 3];
                for c in 0..3 {
                    let top = d00[c] * (1.0 - fx) + d10[c] * fx;
                    let bot = d01[c] * (1.0 - fx) + d11[c] * fx;
                    let delta = top * (1.0 - fy) + bot * fy;
                    px[c] = (px[c] + delta).max(0.0);
                }
            }
        });
}

pub fn blend_linear_rgb(original: &[f32], processed: &[f32], strength: f32) -> Vec<f32> {
    original
        .par_iter()
        .zip(processed.par_iter())
        .map(|(&orig, &proc_val)| blend_denoised_value(orig, proc_val, strength))
        .collect()
}

pub(crate) fn compute_robust_exposure_scale(rgb: &[f32]) -> f32 {
    if rgb.is_empty() {
        return 1.0;
    }
    let step = (rgb.len() / 16_384).max(1);
    let mut samples: Vec<f32> = rgb
        .iter()
        .step_by(step)
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .collect();
    if samples.is_empty() {
        return 1.0;
    }
    let idx = ((samples.len() - 1) * 995) / 1000;
    let (_, nth, _) = samples.select_nth_unstable_by(idx, f32::total_cmp);
    nth.clamp(1.0, 4.0)
}

pub(crate) fn blend_denoised_value(original: f32, denoised: f32, strength: f32) -> f32 {
    original + (denoised - original) * strength
}

static DENOISER: OnceLock<Mutex<Option<(bool, Denoiser)>>> = OnceLock::new();

pub fn denoise_linear_rgb(
    model_path: &Path,
    rgb: &[f32],
    width: u32,
    height: u32,
    strength: f32,
    cancel: &AtomicBool,
) -> Result<Vec<f32>, String> {
    denoise_linear_rgb_with_progress(model_path, rgb, width, height, strength, cancel, &mut |_, _| {})
}

pub fn denoise_linear_rgb_with_progress(
    model_path: &Path,
    rgb: &[f32],
    width: u32,
    height: u32,
    strength: f32,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(usize, usize),
) -> Result<Vec<f32>, String> {
    denoise_linear_rgb_with_ep_progress(
        model_path,
        true,
        rgb,
        width,
        height,
        strength,
        cancel,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn denoise_linear_rgb_with_ep_progress(
    model_path: &Path,
    allow_directml: bool,
    rgb: &[f32],
    width: u32,
    height: u32,
    strength: f32,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(usize, usize),
) -> Result<Vec<f32>, String> {
    denoise_linear_rgb_with_ep_roi_progress(
        model_path,
        allow_directml,
        rgb,
        width,
        height,
        strength,
        None,
        cancel,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn denoise_linear_rgb_with_ep_roi_progress(
    model_path: &Path,
    allow_directml: bool,
    rgb: &[f32],
    width: u32,
    height: u32,
    strength: f32,
    roi_mask: Option<&[u8]>,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(usize, usize),
) -> Result<Vec<f32>, String> {
    let pixel_count = (width as usize).saturating_mul(height as usize);
    if let Some(mask) = roi_mask {
        if mask.len() != pixel_count {
            return Err("AI denoise ROI mask dimensions do not match image".to_string());
        }
        if !mask.par_iter().any(|&v| v > 0) {
            return Ok(rgb.to_vec());
        }
    }
    let denoiser = DENOISER.get_or_init(|| Mutex::new(None));
    let mut denoiser = denoiser
        .lock()
        .map_err(|_| "AI denoise runtime lock was poisoned".to_string())?;
    if denoiser
        .as_ref()
        .is_none_or(|(cached_dml, _)| *cached_dml != allow_directml)
    {
        *denoiser = Some((allow_directml, Denoiser::load(model_path, allow_directml)?));
    }
    denoiser
        .as_mut()
        .expect("denoiser initialized")
        .1
        .denoise_linear_rgb(rgb, width, height, strength, roi_mask, cancel, on_progress)
}

/// Returns `true` if any pixel in the `[y..y+tile_h, x..x+tile_w]` rectangle of `mask` is non-zero.
pub(crate) fn tile_has_active_mask(
    mask: &[u8],
    width: usize,
    x: usize,
    y: usize,
    tile_w: usize,
    tile_h: usize,
) -> bool {
    for ty in 0..tile_h {
        let row_start = (y + ty) * width + x;
        if mask[row_start..row_start + tile_w].iter().any(|&v| v > 0) {
            return true;
        }
    }
    false
}

fn build_srgb_luma(
    rgb: &[f32],
    width: usize,
    height: usize,
    exposure_scale: f32,
    cancel: &AtomicBool,
) -> Result<Vec<f32>, String> {
    let mut gray = vec![0.0_f32; width * height];
    gray.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        let source = y * width * 3;
        for (x, value) in row.iter_mut().enumerate() {
            let pixel = source + x * 3;
            *value = (0..3)
                .map(|channel| {
                    linear_to_srgb((rgb[pixel + channel] / exposure_scale).clamp(0.0, 1.0))
                })
                .sum::<f32>()
                / 3.0;
        }
    });
    if cancel.load(Ordering::Relaxed) {
        return Err("AI denoise cancelled".to_string());
    }
    Ok(gray)
}

struct SigmaGrid {
    grid: Vec<f32>,
    blocks_x: usize,
    blocks_y: usize,
    width: usize,
    height: usize,
}

impl SigmaGrid {
    fn sample(&self, x: usize, y: usize) -> f32 {
        let gy = (((y as f32 + 0.5) * self.blocks_y as f32 / self.height.max(1) as f32) - 0.5)
            .clamp(0.0, (self.blocks_y - 1) as f32);
        let y0 = gy.floor() as usize;
        let y1 = (y0 + 1).min(self.blocks_y - 1);
        let fy = gy - y0 as f32;

        let gx = (((x as f32 + 0.5) * self.blocks_x as f32 / self.width.max(1) as f32) - 0.5)
            .clamp(0.0, (self.blocks_x - 1) as f32);
        let x0 = gx.floor() as usize;
        let x1 = (x0 + 1).min(self.blocks_x - 1);
        let fx = gx - x0 as f32;

        let top = self.grid[y0 * self.blocks_x + x0] * (1.0 - fx)
            + self.grid[y0 * self.blocks_x + x1] * fx;
        let bottom = self.grid[y1 * self.blocks_x + x0] * (1.0 - fx)
            + self.grid[y1 * self.blocks_x + x1] * fx;
        ((top * (1.0 - fy) + bottom * fy) * 255.0).clamp(1.5, 60.0)
    }
}

fn estimate_sigma_grid(
    gray: &[f32],
    width: usize,
    height: usize,
    cancel: &AtomicBool,
) -> Result<SigmaGrid, String> {
    const BLOCK: usize = 32;
    const PERCENTILE: f32 = 0.10;
    let mut high_pass = vec![0.0_f32; width * height];
    high_pass
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, result) in row.iter_mut().enumerate() {
                let center = gray[y * width + x] * 4.0;
                let neighbors = gray[y * width + reflect_signed_index(x as isize - 1, width)]
                    + gray[y * width + reflect_index(x + 1, width)]
                    + gray[reflect_signed_index(y as isize - 1, height) * width + x]
                    + gray[reflect_index(y + 1, height) * width + x];
                *result = (center - neighbors).abs() / 4.4721;
            }
        });
    if cancel.load(Ordering::Relaxed) {
        return Err("AI denoise cancelled".to_string());
    }

    let blocks_x = width.div_ceil(BLOCK);
    let blocks_y = height.div_ceil(BLOCK);
    let noise_grid: Vec<f32> = (0..blocks_x * blocks_y)
        .into_par_iter()
        .map(|index| {
            let block_x = index % blocks_x;
            let block_y = index / blocks_x;
            let x0 = block_x * BLOCK;
            let y0 = block_y * BLOCK;
            let x1 = (x0 + BLOCK).min(width);
            let y1 = (y0 + BLOCK).min(height);
            let mut values = Vec::with_capacity((x1 - x0) * (y1 - y0));
            for y in y0..y1 {
                values.extend_from_slice(&high_pass[y * width + x0..y * width + x1]);
            }
            let percentile =
                ((values.len() as f32 * PERCENTILE) as usize).min(values.len().saturating_sub(1));
            let (_, nth, _) = values.select_nth_unstable_by(percentile, f32::total_cmp);
            *nth / 0.1257
        })
        .collect();
    if cancel.load(Ordering::Relaxed) {
        return Err("AI denoise cancelled".to_string());
    }
    drop(high_pass);

    let smoothed = smooth_block_grid(&noise_grid, blocks_x, blocks_y, 1);
    Ok(SigmaGrid {
        grid: smoothed,
        blocks_x,
        blocks_y,
        width,
        height,
    })
}

fn smooth_block_grid(grid: &[f32], blocks_x: usize, blocks_y: usize, radius: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; grid.len()];
    for by in 0..blocks_y {
        let y0 = by.saturating_sub(radius);
        let y1 = (by + radius + 1).min(blocks_y);
        for bx in 0..blocks_x {
            let x0 = bx.saturating_sub(radius);
            let x1 = (bx + radius + 1).min(blocks_x);
            let mut sum = 0.0_f32;
            let mut count = 0usize;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    sum += grid[yy * blocks_x + xx];
                    count += 1;
                }
            }
            out[by * blocks_x + bx] = sum / count.max(1) as f32;
        }
    }
    out
}

#[cfg(test)]
fn estimate_sigma_map(
    gray: &[f32],
    width: usize,
    height: usize,
    cancel: &AtomicBool,
) -> Result<Vec<f32>, String> {
    let grid = estimate_sigma_grid(gray, width, height, cancel)?;
    let mut sigma = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            sigma.push(grid.sample(x, y));
        }
    }
    Ok(sigma)
}

fn tile_positions(length: usize) -> Vec<usize> {
    if length <= TILE_SIZE {
        return vec![0];
    }
    let step = TILE_SIZE - TILE_OVERLAP;
    let last = length - TILE_SIZE;
    let mut positions = (0..=last).step_by(step).collect::<Vec<_>>();
    if positions.last().copied() != Some(last) {
        positions.push(last);
    }
    positions
}

pub(crate) fn hann_window(length: usize) -> Vec<f32> {
    if length <= 1 {
        return vec![1.0; length];
    }
    (0..length)
        .map(|index| {
            (0.5 - 0.5 * (std::f32::consts::TAU * index as f32 / (length - 1) as f32).cos())
                .max(1e-3)
        })
        .collect()
}

pub(crate) fn align_up(value: usize, divisor: usize) -> usize {
    value.div_ceil(divisor) * divisor
}

pub(crate) fn reflect_index(index: usize, length: usize) -> usize {
    if length <= 1 {
        return 0;
    }
    let period = 2 * (length - 1);
    let reflected = index % period;
    if reflected < length {
        reflected
    } else {
        period - reflected
    }
}

fn reflect_signed_index(index: isize, length: usize) -> usize {
    if length <= 1 {
        return 0;
    }
    let period = 2 * (length as isize - 1);
    let reflected = index.rem_euclid(period);
    if reflected < length as isize {
        reflected as usize
    } else {
        (period - reflected) as usize
    }
}

pub(crate) fn linear_to_srgb(value: f32) -> f32 {
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

pub(crate) fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.040_45 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_transfer_round_trips_scene_linear_values() {
        for value in [0.0, 0.001, 0.018, 0.18, 0.5, 1.0] {
            let restored = srgb_to_linear(linear_to_srgb(value));
            assert!((restored - value).abs() < 1e-6);
        }
    }

    #[test]
    fn strength_above_one_extrapolates_the_denoised_result() {
        assert_eq!(blend_denoised_value(10.0, 6.0, 1.5), 4.0);
    }

    #[test]
    fn sigma_estimation_handles_tiny_flat_images() {
        let cancel = AtomicBool::new(false);
        let sigma = estimate_sigma_map(&vec![0.25; 9 * 7], 9, 7, &cancel).unwrap();
        assert_eq!(sigma.len(), 9 * 7);
        assert!(sigma.iter().all(|value| *value == 1.5));
    }

    #[test]
    fn model_denoises_a_small_linear_rgb_image() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("rawsuite-develop-app")
            .join("resources")
            .join("ai")
            .join(MODEL_FILE);
        let mut rgb = Vec::with_capacity(64 * 64 * 3);
        for y in 0..64 {
            for x in 0..64 {
                let base = 0.08 + (x + y) as f32 / 512.0;
                let noise = if (x + y) % 2 == 0 { 0.03 } else { -0.03 };
                rgb.extend([base + noise, base + noise, base + noise]);
            }
        }
        let output = denoise_linear_rgb(&model, &rgb, 64, 64, 1.0, &AtomicBool::new(false))
            .expect("denoise test image");
        assert_eq!(output.len(), rgb.len());
        assert!(output.iter().all(|value| value.is_finite()));
        assert_ne!(output, rgb);
    }

    #[test]
    fn robust_exposure_scale_ignores_isolated_hot_pixels() {
        let mut rgb = vec![0.18_f32; 4096 * 3];
        rgb[0] = 25.0;
        rgb[100] = 18.0;
        assert_eq!(compute_robust_exposure_scale(&rgb), 1.0);

        let bright = vec![2.5_f32; 4096 * 3];
        assert!((compute_robust_exposure_scale(&bright) - 2.5).abs() < 1e-6);
    }

    #[test]
    fn preserve_low_frequency_color_removes_dc_and_color_bias() {
        let w = 64_usize;
        let h = 64_usize;
        let mut input = vec![0.0_f32; w * h * 3];
        let mut output = vec![0.0_f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                let base_r = 0.20 + (x as f32 / w as f32) * 0.10;
                let base_g = 0.18;
                let base_b = 0.16;
                let detail = if (x + y) % 2 == 0 { 0.01 } else { -0.01 };
                input[idx] = base_r + detail;
                input[idx + 1] = base_g + detail;
                input[idx + 2] = base_b + detail;
                // Simulate AI model darkening Red/Blue more than Green while smoothing detail
                output[idx] = base_r * 0.72;
                output[idx + 1] = base_g * 0.92;
                output[idx + 2] = base_b * 0.70;
            }
        }
        preserve_low_frequency_color(&input, &mut output, w, h);
        let mean = |buf: &[f32]| -> [f32; 3] {
            let mut s = [0.0_f32; 3];
            for px in buf.as_chunks::<3>().0 {
                s[0] += px[0];
                s[1] += px[1];
                s[2] += px[2];
            }
            let n = (w * h) as f32;
            [s[0] / n, s[1] / n, s[2] / n]
        };
        let m_in = mean(&input);
        let m_out = mean(&output);
        for c in 0..3 {
            assert!((m_in[c] - m_out[c]).abs() < 1e-3);
        }
    }

    #[test]
    fn onnxruntime_lib_path_matches_target_os() {
        let model = Path::new("models/ivme-denoise-v1.onnx");
        let runtime = onnxruntime_lib_path(model);
        #[cfg(target_os = "windows")]
        assert_eq!(runtime, Path::new("models/onnxruntime.dll"));
        #[cfg(target_os = "macos")]
        assert_eq!(runtime, Path::new("models/libonnxruntime.dylib"));
        #[cfg(all(unix, not(target_os = "macos")))]
        assert_eq!(runtime, Path::new("models/libonnxruntime.so"));
    }

    #[test]
    fn blend_linear_rgb_endpoints_extrapolation_and_truncation() {
        let original = vec![0.0f32, 10.0, 20.0];
        let processed = vec![10.0f32, 10.0, 0.0];
        assert_eq!(blend_linear_rgb(&original, &processed, 0.0), original);
        assert_eq!(blend_linear_rgb(&original, &processed, 1.0), processed);
        assert_eq!(
            blend_linear_rgb(&original, &processed, 0.5),
            vec![5.0, 10.0, 10.0]
        );
        // Negative strength extrapolates away from the processed value.
        assert_eq!(
            blend_linear_rgb(&original, &processed, -1.0),
            vec![-10.0, 10.0, 40.0]
        );
        // Zip semantics: output stops at the shorter input.
        assert_eq!(blend_linear_rgb(&original, &processed[..2], 1.0).len(), 2);
        assert!(blend_linear_rgb(&[], &[], 1.0).is_empty());
        assert!(blend_linear_rgb(&original, &[], 1.0).is_empty());
    }

    #[test]
    fn hann_window_shapes_and_floors() {
        assert!(hann_window(0).is_empty());
        assert_eq!(hann_window(1), vec![1.0]);
        // Length 2 has only endpoints, both at the 1e-3 floor.
        let w2 = hann_window(2);
        assert_eq!(w2.len(), 2);
        assert!(w2.iter().all(|v| (*v - 1e-3).abs() < 1e-6));

        let w = hann_window(9);
        assert_eq!(w.len(), 9);
        // Endpoints sit at the 1e-3 floor instead of exact zero.
        assert!((w[0] - 1e-3).abs() < 1e-6);
        assert!((w[8] - 1e-3).abs() < 1e-6);
        // Center reaches the peak; the window is symmetric.
        assert!((w[4] - 1.0).abs() < 1e-6);
        for i in 0..4 {
            assert!((w[i] - w[8 - i]).abs() < 1e-6, "symmetry at {i}");
            assert!(w[i] < w[i + 1], "rising edge at {i}");
        }
        // Even lengths peak just below 1.0 between the two center taps.
        let even = hann_window(8);
        assert!(even.iter().all(|v| *v >= 1e-3 && *v <= 1.0));
        assert!(even.iter().cloned().fold(0.0f32, f32::max) > 0.9);
    }

    #[test]
    fn align_up_rounds_to_divisor_multiples() {
        assert_eq!(align_up(0, 8), 0);
        assert_eq!(align_up(1, 8), 8);
        assert_eq!(align_up(8, 8), 8);
        assert_eq!(align_up(9, 8), 16);
        assert_eq!(align_up(7, 1), 7);
        assert_eq!(align_up(1025, 16), 1040);
    }

    #[test]
    fn reflect_index_mirrors_at_both_edges() {
        assert_eq!(reflect_index(0, 1), 0);
        assert_eq!(reflect_index(123, 1), 0);
        assert_eq!(reflect_index(7, 0), 0);

        // In-range indices are unchanged.
        for i in 0..5usize {
            assert_eq!(reflect_index(i, 5), i);
        }
        // Period is 2*(len-1)=8 for len 5: 5->3, 6->2, 7->1, 8->0, 9->1, ...
        let expected = [0usize, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4];
        for (i, want) in expected.iter().enumerate() {
            assert_eq!(reflect_index(i, 5), *want, "index {i}");
        }
        // Signed variant mirrors negative indices the same way.
        assert_eq!(reflect_signed_index(-1, 5), 1);
        assert_eq!(reflect_signed_index(-4, 5), 4);
        assert_eq!(reflect_signed_index(-5, 5), 3);
        assert_eq!(reflect_signed_index(-8, 5), 0);
        assert_eq!(reflect_signed_index(6, 5), 2);
        // Both variants agree on non-negative inputs.
        for i in 0..20usize {
            assert_eq!(reflect_index(i, 6), reflect_signed_index(i as isize, 6));
        }
    }

    #[test]
    fn robust_exposure_scale_edges_and_clamps() {
        assert_eq!(compute_robust_exposure_scale(&[]), 1.0);
        assert_eq!(
            compute_robust_exposure_scale(&[-1.0, -2.0, f32::NAN, f32::INFINITY]),
            1.0,
            "no finite non-negative samples -> 1.0"
        );
        // Uniform scene at 2.0 -> 99.5th percentile is 2.0.
        assert_eq!(compute_robust_exposure_scale(&vec![2.0; 100]), 2.0);
        // Bright scenes clamp at 4.0; dark/zero scenes clamp at 1.0.
        assert_eq!(compute_robust_exposure_scale(&vec![100.0; 100]), 4.0);
        assert_eq!(compute_robust_exposure_scale(&vec![0.0; 100]), 1.0);
        assert_eq!(compute_robust_exposure_scale(&vec![0.5; 100]), 1.0);

        // Isolated hot pixels do not move the 99.5th percentile much:
        // 10000 samples at 0.18 plus one at 1000 must stay below 1.0.
        let mut rgb = vec![0.18f32; 10_003];
        rgb[123] = 1000.0;
        let scale = compute_robust_exposure_scale(&rgb);
        assert_eq!(scale, 1.0, "hot pixel must not blow up exposure scale");
    }

    #[test]
    fn tile_has_active_mask_checks_exact_tile_bounds() {
        let width = 8;
        let height = 8;
        let mut mask = vec![0u8; width * height];
        mask[5 * width + 6] = 255;
        assert!(!tile_has_active_mask(&mask, width, 0, 0, 4, 4));
        assert!(!tile_has_active_mask(&mask, width, 4, 0, 4, 4));
        assert!(!tile_has_active_mask(&mask, width, 0, 4, 4, 4));
        assert!(tile_has_active_mask(&mask, width, 4, 4, 4, 4));
        assert!(tile_has_active_mask(&mask, width, 6, 5, 1, 1));
        assert!(!tile_has_active_mask(&mask, width, 5, 5, 1, 1));
    }

    #[test]
    fn denoised_value_and_lib_filenames() {
        assert_eq!(blend_denoised_value(1.0, 3.0, 0.0), 1.0);
        assert_eq!(blend_denoised_value(1.0, 3.0, 0.25), 1.5);
        assert_eq!(blend_denoised_value(1.0, 3.0, 2.0), 5.0);

        #[cfg(target_os = "windows")]
        assert_eq!(onnxruntime_lib_filename(), "onnxruntime.dll");
        #[cfg(target_os = "macos")]
        assert_eq!(onnxruntime_lib_filename(), "libonnxruntime.dylib");
        #[cfg(all(unix, not(target_os = "macos")))]
        assert_eq!(onnxruntime_lib_filename(), "libonnxruntime.so");
    }
}
