use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use ort::session::Session;
use ort::value::Tensor;
use sha2::{Digest, Sha256};

use crate::{create_ort_session_with_ep, hann_window, ort_environment, reflect_index};

pub const UPSCALE_MODEL_ID: &str = "Xenova/swin2SR-lightweight-x2-64";
pub const UPSCALE_MODEL_FILE: &str = "swin2sr-lightweight-x2.onnx";
pub const UPSCALE_MODEL_SHA256: &str =
    "c2abbfe0cc8e685b5e11964970f8ebe3d24072e904fd5545a30ac31ec1e110db";
pub const UPSCALE_FACTOR: u32 = 2;
pub const MAX_UPSCALE_INPUT_EDGE: u32 = 4096;
pub const MAX_UPSCALE_INPUT_PIXELS: u64 = 12_000_000;

const UPSCALE_TILE_SIZE: usize = 256;
const UPSCALE_TILE_OVERLAP: usize = 16;
const WINDOW_ALIGN: usize = 8;

struct Upscaler {
    session: Session,
    input_name: String,
}

impl Upscaler {
    fn load(model_path: &Path, allow_directml: bool) -> Result<Self, String> {
        let model_bytes = std::fs::read(model_path)
            .map_err(|error| format!("Unable to read AI Upscale model: {error}"))?;
        let digest = format!("{:x}", Sha256::digest(&model_bytes));
        if digest != UPSCALE_MODEL_SHA256 {
            return Err(format!(
                "AI Upscale model checksum mismatch (expected {UPSCALE_MODEL_SHA256}, got {digest})"
            ));
        }
        let runtime_path = crate::onnxruntime_lib_path(model_path);
        let environment = ort_environment(&runtime_path)?;
        let session = create_ort_session_with_ep(
            environment,
            model_path,
            "AI Upscale",
            allow_directml,
        )?;
        let input_name = session
            .inputs()
            .first()
            .ok_or_else(|| "AI Upscale model has no input".to_string())?
            .name()
            .to_string();
        if session.outputs().is_empty() {
            return Err("AI Upscale model has no output".to_string());
        }
        Ok(Self {
            session,
            input_name,
        })
    }

    fn run_tile(&mut self, patch_chw: Vec<f32>, h: usize, w: usize) -> Result<Vec<f32>, String> {
        let input = Tensor::from_array(([1usize, 3, h, w], patch_chw))
            .map_err(|error| format!("Unable to build AI Upscale tensor: {error}"))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input])
            .map_err(|error| format!("AI Upscale inference failed: {error}"))?;
        let (_shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|error| format!("Unable to extract AI Upscale output: {error}"))?;
        Ok(data.to_vec())
    }
}

static UPSCALERS: OnceLock<Mutex<HashMap<(PathBuf, bool), Upscaler>>> = OnceLock::new();

fn with_upscaler<R>(
    model_path: &Path,
    allow_directml: bool,
    f: impl FnOnce(&mut Upscaler) -> Result<R, String>,
) -> Result<R, String> {
    let cache = UPSCALERS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (
        std::fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf()),
        allow_directml,
    );
    let mut guard = cache
        .lock()
        .map_err(|_| "AI Upscale cache lock poisoned".to_string())?;
    if !guard.contains_key(&key) {
        let upscaler = Upscaler::load(model_path, allow_directml)?;
        guard.insert(key.clone(), upscaler);
    }
    let upscaler = guard
        .get_mut(&key)
        .ok_or_else(|| "AI Upscale model missing from cache".to_string())?;
    f(upscaler)
}

/// Validates that `width x height` fits within the 2x AI Upscale upper limits.
pub fn validate_upscale_dimensions(width: u32, height: u32) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("Image dimensions must be non-zero for AI Upscale.".to_string());
    }
    let max_edge = width.max(height);
    if max_edge > MAX_UPSCALE_INPUT_EDGE {
        return Err(format!(
            "AI Upscale is limited to {MAX_UPSCALE_INPUT_EDGE}px on the longest edge (image is {width}x{height}). Crop first to upscale."
        ));
    }
    let pixels = (width as u64) * (height as u64);
    if pixels > MAX_UPSCALE_INPUT_PIXELS {
        let mp = pixels as f64 / 1_000_000.0;
        return Err(format!(
            "AI Upscale is limited to 12.0 MP input (image is {mp:.1} MP). Crop first to upscale."
        ));
    }
    Ok(())
}

fn tile_starts(len: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if len <= tile {
        return vec![0];
    }
    let step = tile.saturating_sub(overlap).max(1);
    let mut starts = Vec::new();
    let mut s = 0;
    loop {
        if s + tile >= len {
            starts.push(len - tile);
            break;
        }
        starts.push(s);
        s += step;
    }
    starts.dedup();
    starts
}

/// Upscales an sRGB RGBA8 image by 2x using `swin2sr-lightweight-x2.onnx`.
pub fn upscale_2x_srgb_rgba8_with_progress<F>(
    model_path: &Path,
    rgba8: &[u8],
    width: u32,
    height: u32,
    allow_directml: bool,
    cancel: &AtomicBool,
    on_progress: &mut F,
) -> Result<(Vec<u8>, u32, u32), String>
where
    F: FnMut(usize, usize),
{
    validate_upscale_dimensions(width, height)?;
    let w = width as usize;
    let h = height as usize;
    if rgba8.len() != w * h * 4 {
        return Err("RGBA8 buffer length does not match dimensions.".to_string());
    }
    let out_w = w * UPSCALE_FACTOR as usize;
    let out_h = h * UPSCALE_FACTOR as usize;

    let tile_w = UPSCALE_TILE_SIZE.min(w.next_multiple_of(WINDOW_ALIGN));
    let tile_h = UPSCALE_TILE_SIZE.min(h.next_multiple_of(WINDOW_ALIGN));
    let xs = tile_starts(w, tile_w.min(w), UPSCALE_TILE_OVERLAP);
    let ys = tile_starts(h, tile_h.min(h), UPSCALE_TILE_OVERLAP);
    let total_tiles = xs.len() * ys.len();

    let mut accum_rgb = vec![0.0f32; out_w * out_h * 3];
    let mut accum_w = vec![0.0f32; out_w * out_h];

    with_upscaler(model_path, allow_directml, |upscaler| {
        let mut completed = 0usize;
        for &y0 in &ys {
            for &x0 in &xs {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Export cancelled.".to_string());
                }
                let raw_tw = (w - x0).min(UPSCALE_TILE_SIZE);
                let raw_th = (h - y0).min(UPSCALE_TILE_SIZE);
                let pad_tw = raw_tw.next_multiple_of(WINDOW_ALIGN);
                let pad_th = raw_th.next_multiple_of(WINDOW_ALIGN);

                let mut patch = vec![0.0f32; 3 * pad_th * pad_tw];
                for ty in 0..pad_th {
                    let sy = reflect_index(y0 + ty, h);
                    for tx in 0..pad_tw {
                        let sx = reflect_index(x0 + tx, w);
                        let src_idx = (sy * w + sx) * 4;
                        let dst_idx = ty * pad_tw + tx;
                        patch[dst_idx] = rgba8[src_idx] as f32 / 255.0;
                        patch[pad_th * pad_tw + dst_idx] = rgba8[src_idx + 1] as f32 / 255.0;
                        patch[2 * pad_th * pad_tw + dst_idx] = rgba8[src_idx + 2] as f32 / 255.0;
                    }
                }

                let out_chw = upscaler.run_tile(patch, pad_th, pad_tw)?;
                let out_pad_tw = pad_tw * UPSCALE_FACTOR as usize;
                let out_pad_th = pad_th * UPSCALE_FACTOR as usize;
                let out_raw_tw = raw_tw * UPSCALE_FACTOR as usize;
                let out_raw_th = raw_th * UPSCALE_FACTOR as usize;
                let expected = 3 * out_pad_th * out_pad_tw;
                if out_chw.len() != expected {
                    return Err(format!(
                        "AI Upscale returned unexpected tensor size {} (expected {expected})",
                        out_chw.len()
                    ));
                }

                let wx = hann_window(out_raw_tw);
                let wy = hann_window(out_raw_th);
                let ox0 = x0 * UPSCALE_FACTOR as usize;
                let oy0 = y0 * UPSCALE_FACTOR as usize;

                for (ty, &wy_v) in wy.iter().enumerate().take(out_raw_th) {
                    let oy = oy0 + ty;
                    if oy >= out_h {
                        continue;
                    }
                    for (tx, &wx_v) in wx.iter().enumerate().take(out_raw_tw) {
                        let ox = ox0 + tx;
                        if ox >= out_w {
                            continue;
                        }
                        let weight = (wx_v * wy_v).max(1e-4);
                        let src_px = ty * out_pad_tw + tx;
                        let dst_px = oy * out_w + ox;
                        let dst3 = dst_px * 3;
                        accum_rgb[dst3] += out_chw[src_px].clamp(0.0, 1.0) * weight;
                        accum_rgb[dst3 + 1] +=
                            out_chw[out_pad_th * out_pad_tw + src_px].clamp(0.0, 1.0) * weight;
                        accum_rgb[dst3 + 2] +=
                            out_chw[2 * out_pad_th * out_pad_tw + src_px].clamp(0.0, 1.0) * weight;
                        accum_w[dst_px] += weight;
                    }
                }

                completed += 1;
                on_progress(completed, total_tiles);
            }
        }
        Ok(())
    })?;

    let mut out_rgba8 = vec![255u8; out_w * out_h * 4];
    for (i, &w_val) in accum_w.iter().enumerate().take(out_w * out_h) {
        let wsum = w_val.max(1e-6);
        let i3 = i * 3;
        let i4 = i * 4;
        out_rgba8[i4] = ((accum_rgb[i3] / wsum).clamp(0.0, 1.0) * 255.0).round() as u8;
        out_rgba8[i4 + 1] = ((accum_rgb[i3 + 1] / wsum).clamp(0.0, 1.0) * 255.0).round() as u8;
        out_rgba8[i4 + 2] = ((accum_rgb[i3 + 2] / wsum).clamp(0.0, 1.0) * 255.0).round() as u8;
        out_rgba8[i4 + 3] = 255;
    }

    Ok((out_rgba8, out_w as u32, out_h as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upscale_dimension_limits_enforce_edge_and_megapixels() {
        assert!(validate_upscale_dimensions(1920, 1080).is_ok());
        assert!(validate_upscale_dimensions(4096, 2000).is_ok());
        assert!(validate_upscale_dimensions(4097, 1000).is_err());
        assert!(validate_upscale_dimensions(4000, 3500).is_err()); // 14 MP > 12 MP
    }

    #[test]
    fn swin2sr_upscales_small_patch_2x() {
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../rawsuite-develop-app/resources/ai")
            .join(UPSCALE_MODEL_FILE);
        if !model_path.is_file() {
            return;
        }
        let w = 24u32;
        let h = 20u32;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                rgba[idx] = ((x * 10) % 255) as u8;
                rgba[idx + 1] = ((y * 12) % 255) as u8;
                rgba[idx + 2] = 128;
                rgba[idx + 3] = 255;
            }
        }
        let cancel = AtomicBool::new(false);
        let (out, ow, oh) = upscale_2x_srgb_rgba8_with_progress(
            &model_path,
            &rgba,
            w,
            h,
            false,
            &cancel,
            &mut |_, _| {},
        )
        .expect("upscale 2x");
        assert_eq!(ow, w * 2);
        assert_eq!(oh, h * 2);
        assert_eq!(out.len(), (ow * oh * 4) as usize);
    }
}
