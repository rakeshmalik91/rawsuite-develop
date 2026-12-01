use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::{
    blend_denoised_value, create_ort_session, hann_window, linear_to_srgb, ort_environment,
    reflect_index, srgb_to_linear,
};

pub const SHARPEN_MODEL_ID: &str =
    "opencv/deblurring_nafnet@f1f255116cdb628a311d2b5749871189a4639d84";
pub const SHARPEN_MODEL_FILE: &str = "deblurring-nafnet-2025may.onnx";
pub const SHARPEN_MODEL_SHA256: &str =
    "07263f416febecce10193dd648e950b22e397cf521eedab1a114ef77b2bc9587";

const SHARPEN_TILE_SIZE: usize = 512;
const SHARPEN_TILE_OVERLAP: usize = 64;

struct Sharpener {
    session: Session,
    input_name: String,
}

impl Sharpener {
    fn load(model_path: &Path) -> Result<Self, String> {
        let model_bytes = std::fs::read(model_path)
            .map_err(|error| format!("Unable to read AI sharpen model: {error}"))?;
        let digest = format!("{:x}", Sha256::digest(&model_bytes));
        if digest != SHARPEN_MODEL_SHA256 {
            return Err(format!(
                "AI sharpen model checksum mismatch (expected {SHARPEN_MODEL_SHA256}, got {digest})"
            ));
        }

        let runtime_path = model_path.with_file_name("onnxruntime.dll");
        let environment = ort_environment(&runtime_path)?;
        let session = create_ort_session(environment, model_path, "AI sharpen")?;

        let input_name = session
            .inputs()
            .first()
            .map(|input| input.name().to_string())
            .ok_or_else(|| "AI sharpen model has no input".to_string())?;
        if session.outputs().is_empty() {
            return Err("AI sharpen model has no output".to_string());
        }

        Ok(Self {
            session,
            input_name,
        })
    }

    fn sharpen_linear_rgb(
        &mut self,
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
        if !(0.0..=1.5).contains(&strength) {
            return Err("AI sharpen strength must be between 0 and 150%".to_string());
        }
        if strength == 0.0 {
            return Ok(rgb.to_vec());
        }

        let exposure_scale = rgb.par_iter().copied().reduce(|| 1.0_f32, f32::max);
        let mut accumulated = vec![0.0_f32; pixel_count.saturating_mul(3)];
        let mut weight_sum = vec![0.0_f32; pixel_count];
        let xs = sharpen_tile_positions(width);
        let ys = sharpen_tile_positions(height);
        let total_tiles = xs.len().saturating_mul(ys.len()).max(1);
        let mut completed_tiles = 0usize;

        for &y in &ys {
            for &x in &xs {
                if cancel.load(Ordering::Relaxed) {
                    return Err("AI sharpen cancelled".to_string());
                }
                let tile_w = SHARPEN_TILE_SIZE.min(width - x);
                let tile_h = SHARPEN_TILE_SIZE.min(height - y);
                let padded_w = SHARPEN_TILE_SIZE;
                let padded_h = SHARPEN_TILE_SIZE;
                let mut image_tensor = vec![0.0_f32; 3 * padded_w * padded_h];

                for ty in 0..padded_h {
                    let sy = reflect_index(ty, tile_h);
                    for tx in 0..padded_w {
                        let sx = reflect_index(tx, tile_w);
                        let source = ((y + sy) * width + x + sx) * 3;
                        let target = ty * padded_w + tx;
                        for channel in 0..3 {
                            let linear = (rgb[source + channel] / exposure_scale).clamp(0.0, 1.0);
                            image_tensor[channel * padded_w * padded_h + target] =
                                linear_to_srgb(linear);
                        }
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
                if output_data.len() != 3 * padded_w * padded_h {
                    return Err(format!(
                        "AI sharpen model returned {} values for a {}x{} tile",
                        output_data.len(),
                        padded_w,
                        padded_h
                    ));
                }

                let window_x = hann_window(tile_w);
                let window_y = hann_window(tile_h);
                for ty in 0..tile_h {
                    for tx in 0..tile_w {
                        let source = ty * padded_w + tx;
                        let target_pixel = (y + ty) * width + x + tx;
                        let weight = window_x[tx] * window_y[ty];
                        weight_sum[target_pixel] += weight;
                        for channel in 0..3 {
                            let value = output_data[channel * padded_w * padded_h + source];
                            if !value.is_finite() {
                                return Err(
                                    "AI sharpen model returned non-finite pixels".to_string()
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
            return Err("AI sharpen cancelled".to_string());
        }

        for (pixel, (input, weight)) in accumulated
            .chunks_exact_mut(3)
            .zip(rgb.chunks_exact(3).zip(weight_sum))
        {
            if weight <= 0.0 {
                return Err("AI sharpen left an uncovered image pixel".to_string());
            }
            for channel in 0..3 {
                let original = input[channel];
                let original_scaled = original / exposure_scale;
                let model_input = original_scaled.clamp(0.0, 1.0);
                let sharpened_scaled = srgb_to_linear((pixel[channel] / weight).clamp(0.0, 1.0))
                    + (original_scaled - model_input);
                let sharpened = sharpened_scaled * exposure_scale;
                pixel[channel] = blend_denoised_value(original, sharpened, strength);
            }
        }

        Ok(accumulated)
    }
}

fn sharpen_tile_positions(length: usize) -> Vec<usize> {
    if length <= SHARPEN_TILE_SIZE {
        return vec![0];
    }
    let stride = SHARPEN_TILE_SIZE - SHARPEN_TILE_OVERLAP;
    let mut positions = Vec::new();
    let mut pos = 0;
    while pos + SHARPEN_TILE_SIZE < length {
        positions.push(pos);
        pos += stride;
    }
    positions.push(length - SHARPEN_TILE_SIZE);
    positions
}

static SHARPENER: OnceLock<Mutex<Option<Sharpener>>> = OnceLock::new();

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
    let sharpener = SHARPENER.get_or_init(|| Mutex::new(None));
    let mut sharpener = sharpener
        .lock()
        .map_err(|_| "AI sharpen runtime lock was poisoned".to_string())?;
    if sharpener.is_none() {
        *sharpener = Some(Sharpener::load(model_path)?);
    }
    sharpener
        .as_mut()
        .expect("sharpener initialized")
        .sharpen_linear_rgb(rgb, width, height, strength, cancel, on_progress)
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
    }
}
