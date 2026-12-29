//! Monocular depth estimation via Depth Anything V2 Small (ONNX FP16).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use ort::session::Session;
use ort::value::Tensor;
use sha2::{Digest, Sha256};

use crate::{create_ort_session_with_ep, ort_environment};

pub const DEPTH_MODEL_ID: &str =
    "onnx-community/depth-anything-v2-small@4472b7362082ad9968fee890ca0f1e5aca36b93d";
pub const DEPTH_MODEL_FILE: &str = "depth-anything-v2-small.onnx";
pub const DEPTH_MODEL_SHA256: &str =
    "2df6223f206b5164e21f664ace61dabeb9bb6a49b8b5a3e00510b4807d0f5b04";

/// Square model input dimension required by Depth Anything V2 Small (518 = 37 * 14).
const DEPTH_INPUT_SIZE: usize = 518;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Normalized monocular depth map (`0` = near, `255` = far).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepthMap {
    pub width: u32,
    pub height: u32,
    /// Row-major normalized depth values (`0` = closest, `255` = farthest).
    pub values: Vec<u8>,
}

struct DepthEstimator {
    session: Session,
    input_name: String,
}

impl DepthEstimator {
    fn load(model_path: &Path, allow_directml: bool) -> Result<Self, String> {
        let model_bytes = std::fs::read(model_path)
            .map_err(|error| format!("Unable to read AI Depth model: {error}"))?;
        let digest = format!("{:x}", Sha256::digest(&model_bytes));
        if digest != DEPTH_MODEL_SHA256 {
            return Err(format!(
                "AI Depth model checksum mismatch (expected {DEPTH_MODEL_SHA256}, got {digest})"
            ));
        }
        let runtime_path = crate::onnxruntime_lib_path(model_path);
        let environment = ort_environment(&runtime_path)?;
        let session = create_ort_session_with_ep(
            environment,
            model_path,
            "AI Depth",
            allow_directml,
        )?;
        let input_name = session
            .inputs()
            .first()
            .ok_or_else(|| "AI Depth model has no input".to_string())?
            .name()
            .to_string();
        if session.outputs().is_empty() {
            return Err("AI Depth model has no output".to_string());
        }
        Ok(Self {
            session,
            input_name,
        })
    }

    fn infer(&mut self, rgb_chw: Vec<f32>) -> Result<(usize, usize, Vec<f32>), String> {
        let input = Tensor::from_array(([1usize, 3, DEPTH_INPUT_SIZE, DEPTH_INPUT_SIZE], rgb_chw))
            .map_err(|error| format!("Unable to build AI Depth tensor: {error}"))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input])
            .map_err(|error| format!("AI Depth inference failed: {error}"))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|error| format!("Unable to extract AI Depth output: {error}"))?;
        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        let (h, w) = match dims.as_slice() {
            [_, _, h, w] => (*h, *w),
            [_, h, w] => (*h, *w),
            [h, w] => (*h, *w),
            other => {
                return Err(format!("Unexpected AI Depth output shape: {other:?}"));
            }
        };
        Ok((w, h, data.to_vec()))
    }
}

static DEPTH_ESTIMATORS: OnceLock<Mutex<HashMap<(PathBuf, bool), DepthEstimator>>> =
    OnceLock::new();

fn with_depth_estimator<R>(
    model_path: &Path,
    allow_directml: bool,
    f: impl FnOnce(&mut DepthEstimator) -> Result<R, String>,
) -> Result<R, String> {
    let cache = DEPTH_ESTIMATORS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (
        std::fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf()),
        allow_directml,
    );
    let mut guard = cache
        .lock()
        .map_err(|_| "AI Depth cache lock poisoned".to_string())?;
    if !guard.contains_key(&key) {
        let est = DepthEstimator::load(model_path, allow_directml)?;
        guard.insert(key.clone(), est);
    }
    let est = guard
        .get_mut(&key)
        .ok_or_else(|| "AI Depth estimator missing from cache".to_string())?;
    f(est)
}

/// Bilinearly resizes interleaved sRGB `u8` pixels (`src_w × src_h × 3`) to
/// normalized planar CHW `f32` (`3 × DEPTH_INPUT_SIZE × DEPTH_INPUT_SIZE`).
pub(crate) fn preprocess_srgb_rgb8(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
) -> Result<Vec<f32>, String> {
    let expected = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| "AI Depth input dimensions overflow".to_string())?;
    if src_w == 0 || src_h == 0 || rgb.len() < expected {
        return Err("AI Depth input buffer does not match dimensions".to_string());
    }
    let plane = DEPTH_INPUT_SIZE * DEPTH_INPUT_SIZE;
    let mut chw = vec![0.0f32; 3 * plane];
    let sx_scale = (src_w as f32) / (DEPTH_INPUT_SIZE as f32);
    let sy_scale = (src_h as f32) / (DEPTH_INPUT_SIZE as f32);
    let max_x = (src_w - 1) as f32;
    let max_y = (src_h - 1) as f32;
    for dy in 0..DEPTH_INPUT_SIZE {
        let sy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as u32;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        for dx in 0..DEPTH_INPUT_SIZE {
            let sx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as u32;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;
            let i00 = ((y0 * src_w + x0) * 3) as usize;
            let i10 = ((y0 * src_w + x1) * 3) as usize;
            let i01 = ((y1 * src_w + x0) * 3) as usize;
            let i11 = ((y1 * src_w + x1) * 3) as usize;
            let out_idx = dy * DEPTH_INPUT_SIZE + dx;
            for c in 0..3 {
                let top = rgb[i00 + c] as f32 * (1.0 - fx) + rgb[i10 + c] as f32 * fx;
                let bot = rgb[i01 + c] as f32 * (1.0 - fx) + rgb[i11 + c] as f32 * fx;
                let val = (top * (1.0 - fy) + bot * fy) / 255.0;
                chw[c * plane + out_idx] = (val - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
    }
    Ok(chw)
}

/// Normalizes raw relative disparity values (`higher = nearer`) into `[0.0, 1.0]` depth
/// (`0.0 = near`, `1.0 = far`) using 2nd–98th percentile clamping.
fn normalize_disparity_to_depth_f32(raw: &[f32]) -> Vec<f32> {
    if raw.is_empty() {
        return Vec::new();
    }
    let mut finite: Vec<f32> = raw.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return vec![0.5; raw.len()];
    }
    finite.sort_by(|a, b| a.total_cmp(b));
    let lo_idx = ((finite.len() - 1) as f64 * 0.02).round() as usize;
    let hi_idx = ((finite.len() - 1) as f64 * 0.98).round() as usize;
    let lo = finite[lo_idx];
    let hi = finite[hi_idx];
    let span = hi - lo;
    if span <= 1e-6 {
        return vec![0.5; raw.len()];
    }
    raw.iter()
        .map(|&v| {
            let disp = if v.is_finite() {
                ((v - lo) / span).clamp(0.0, 1.0)
            } else {
                0.5
            };
            1.0 - disp
        })
        .collect()
}

/// Normalizes raw disparity output (higher = nearer) using 2nd–98th percentile
/// clamping and inverts to depth `u8` (`0` = near, `255` = far).
#[cfg(test)]
pub(crate) fn normalize_disparity_to_depth_u8(raw: &[f32]) -> Vec<u8> {
    normalize_disparity_to_depth_f32(raw)
        .into_iter()
        .map(|d| (d * 255.0).round().clamp(0.0, 255.0) as u8)
        .collect()
}

fn resize_depth_f32_bilinear(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: u32,
    dst_h: u32,
) -> Vec<f32> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0_f32; (dst_w as usize) * (dst_h as usize)];
    let sx_scale = (src_w as f32) / (dst_w as f32);
    let sy_scale = (src_h as f32) / (dst_h as f32);
    let max_x = (src_w - 1) as f32;
    let max_y = (src_h - 1) as f32;
    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        for dx in 0..dst_w {
            let sx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;
            let top = src[y0 * src_w + x0] * (1.0 - fx) + src[y0 * src_w + x1] * fx;
            let bot = src[y1 * src_w + x0] * (1.0 - fx) + src[y1 * src_w + x1] * fx;
            out[(dy * dst_w + dx) as usize] = (top * (1.0 - fy) + bot * fy).clamp(0.0, 1.0);
        }
    }
    out
}

fn resize_srgb_rgb8_to_f32(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: u32,
    dst_h: u32,
) -> Vec<f32> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0_f32; (dst_w as usize) * (dst_h as usize) * 3];
    let sx_scale = (src_w as f32) / (dst_w as f32);
    let sy_scale = (src_h as f32) / (dst_h as f32);
    let max_x = (src_w - 1) as f32;
    let max_y = (src_h - 1) as f32;
    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        for dx in 0..dst_w {
            let sx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;
            let o = ((dy * dst_w + dx) as usize) * 3;
            for c in 0..3 {
                let p00 = src[(y0 * src_w + x0) * 3 + c] as f32;
                let p10 = src[(y0 * src_w + x1) * 3 + c] as f32;
                let p01 = src[(y1 * src_w + x0) * 3 + c] as f32;
                let p11 = src[(y1 * src_w + x1) * 3 + c] as f32;
                let top = p00 * (1.0 - fx) + p10 * fx;
                let bot = p01 * (1.0 - fx) + p11 * fx;
                out[o + c] = ((top * (1.0 - fy) + bot * fy) / 255.0).clamp(0.0, 1.0);
            }
        }
    }
    out
}

/// Runs Depth Anything V2 Small on an interleaved sRGB `u8` buffer (`width × height × 3`)
/// and returns an edge-refined normalized [`DepthMap`] (`0` = near, `255` = far) at `out_w × out_h`.
///
/// Uses an exact He et al. 3×3 RGB color-covariance Guided Filter to snap the `518×518`
/// predicted depth boundaries onto fine feathers, hair, and high-contrast edges.
pub fn estimate_depth_srgb_rgb8(
    model_path: &Path,
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,
    allow_directml: bool,
) -> Result<DepthMap, String> {
    let chw = preprocess_srgb_rgb8(rgb, src_w, src_h)?;
    let (inf_w, inf_h, raw_disp) =
        with_depth_estimator(model_path, allow_directml, |est| est.infer(chw))?;
    let depth_inf = normalize_disparity_to_depth_f32(&raw_disp);
    let upsampled = if inf_w == out_w as usize && inf_h == out_h as usize {
        depth_inf
    } else {
        resize_depth_f32_bilinear(&depth_inf, inf_w, inf_h, out_w, out_h)
    };
    let guide_srgb01 = if src_w == out_w && src_h == out_h {
        rgb.iter().map(|&v| v as f32 / 255.0).collect()
    } else {
        resize_srgb_rgb8_to_f32(rgb, src_w as usize, src_h as usize, out_w, out_h)
    };
    let gf_radius = ((out_w.max(out_h) / 256) as usize).clamp(3, 6);
    let refined = crate::segment::guided_refine_mask_color(
        &upsampled,
        &guide_srgb01,
        out_w as usize,
        out_h as usize,
        gf_radius,
        5e-4,
    );
    let values = refined
        .into_iter()
        .map(|d| (d.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    Ok(DepthMap {
        width: out_w,
        height: out_h,
        values,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_disparity_handles_flat_outliers_and_inverts() {
        assert!(normalize_disparity_to_depth_u8(&[]).is_empty());
        assert_eq!(normalize_disparity_to_depth_u8(&[5.0; 10]), vec![128; 10]);

        let mut data: Vec<f32> = (0..100).map(|i| i as f32).collect();
        data[0] = -10_000.0; // outlier low
        data[99] = 10_000.0; // outlier high
        let depth = normalize_disparity_to_depth_u8(&data);
        assert_eq!(depth.len(), 100);
        // Low disparity (far) -> 255; high disparity (near) -> 0.
        assert_eq!(depth[0], 255);
        assert_eq!(depth[99], 0);
        assert!(depth[50] > 100 && depth[50] < 155);
    }

    #[test]
    fn preprocess_produces_expected_chw_shape_and_normalization() {
        let rgb = vec![128u8; 4 * 3 * 3];
        let chw = preprocess_srgb_rgb8(&rgb, 4, 3).unwrap();
        assert_eq!(chw.len(), 3 * DEPTH_INPUT_SIZE * DEPTH_INPUT_SIZE);
        assert!(chw.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn bundled_depth_model_verifies_sha256_and_infers() {
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../rawsuite-develop-app/resources/ai")
            .join(DEPTH_MODEL_FILE);
        if !model_path.is_file() {
            return;
        }
        let mut rgb = vec![40u8; 64 * 48 * 3];
        for y in 0..48usize {
            for x in 0..64usize {
                let i = (y * 64 + x) * 3;
                rgb[i] = ((x * 4) % 256) as u8;
                rgb[i + 1] = ((y * 5) % 256) as u8;
                rgb[i + 2] = if x > 20 && x < 44 && y > 10 && y < 38 {
                    220
                } else {
                    30
                };
            }
        }
        let map = estimate_depth_srgb_rgb8(&model_path, &rgb, 64, 48, 64, 48, false)
            .expect("bundled depth model should load and run");
        assert_eq!(map.width, 64);
        assert_eq!(map.height, 48);
        assert_eq!(map.values.len(), 64 * 48);
    }
}
