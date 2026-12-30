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

pub const DEPTH_V2_BASE_MODEL_ID: &str =
    "onnx-community/depth-anything-v2-base@dd4557d492cd7b563738ac8d9ccff9094620983c";
pub const DEPTH_V2_BASE_MODEL_FILE: &str = "depth-anything-v2-base.onnx";
pub const DEPTH_V2_BASE_MODEL_SHA256: &str =
    "822e6c12f36cd46753dcf229ce87199310533de2d533a527756b8ef30a76d158";

pub const DEPTH_V3_BASE_MODEL_ID: &str =
    "SpatialHub/depth-anything-3-onnx@da3_base";
pub const DEPTH_V3_BASE_MODEL_FILE: &str = "da3_base.onnx";
pub const DEPTH_V3_BASE_MODEL_SHA256: &str =
    "fcc31ec5cfff47f3c679afc4e07928fcaf7967f4a9f8b281dba28f1eac816d44";
pub const DEPTH_V3_BASE_DATA_FILE: &str = "da3_base.onnx.data";
pub const DEPTH_V3_BASE_DATA_SHA256: &str =
    "8bbad9abd77467e2e4102c34786d238205635a29c2b26e5b72eeaf3582413a0c";

pub const DEPTH_PRO_MODEL_ID: &str =
    "onnx-community/DepthPro-ONNX@feefb662b967b477367485dc4f133aeecd638ba4";
pub const DEPTH_PRO_MODEL_FILE: &str = "depth-pro-q4f16.onnx";
pub const DEPTH_PRO_MODEL_SHA256: &str =
    "714842d1e17986a6ae6bac18a7c66bd6e041aa88acf714e7b494a206cce5c2dc";

/// Target long-edge input dimension for dynamic aspect-ratio-preserving depth inference (`728 = 52 * 14`).
const DEPTH_MAX_LONG_EDGE: usize = 728;
/// Default input edge for Apple Depth Pro (`1536` native, supports lower square/AR sizes safely).
const DEPTH_PRO_INPUT_SIZE: usize = 1536;
/// ViT patch stride required by Depth Anything V2/V3 (height and width must be multiples of 14).
const DEPTH_PATCH_SIZE: usize = 14;
/// Square fallback input size retained for compatibility tests.
#[cfg(test)]
const DEPTH_INPUT_SIZE: usize = 518;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const SYMMETRIC_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
const SYMMETRIC_STD: [f32; 3] = [0.5, 0.5, 0.5];

/// Identifies the ONNX graph schema and normalization/output convention for a depth model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DepthModelKind {
    /// Depth Anything V2 Small (disparity, higher = nearer, ImageNet norm, 4D `[1, 3, H, W]`).
    V2Small,
    /// Depth Anything V2 Base FP16 (disparity, higher = nearer, ImageNet norm, 4D `[1, 3, H, W]`).
    V2Base,
    /// Depth Anything V3 Base (depth, lower = nearer, ImageNet norm, 5D `[1, 1, 3, H, W]`).
    V3Base,
    /// Apple Depth Pro Q4F16 (metric depth, lower = nearer, `[-1, 1]` norm, `1536×1536`).
    DepthPro,
}

impl DepthModelKind {
    pub fn from_model_id(model_id: &str) -> Self {
        if model_id == DEPTH_MODEL_ID {
            Self::V2Small
        } else if model_id == DEPTH_V2_BASE_MODEL_ID {
            Self::V2Base
        } else if model_id == DEPTH_V3_BASE_MODEL_ID {
            Self::V3Base
        } else if model_id == DEPTH_PRO_MODEL_ID {
            Self::DepthPro
        } else {
            Self::V2Base
        }
    }

    pub fn filename(self) -> &'static str {
        match self {
            Self::V2Small => DEPTH_MODEL_FILE,
            Self::V2Base => DEPTH_V2_BASE_MODEL_FILE,
            Self::V3Base => DEPTH_V3_BASE_MODEL_FILE,
            Self::DepthPro => DEPTH_PRO_MODEL_FILE,
        }
    }

    fn expected_sha256(self) -> &'static str {
        match self {
            Self::V2Small => DEPTH_MODEL_SHA256,
            Self::V2Base => DEPTH_V2_BASE_MODEL_SHA256,
            Self::V3Base => DEPTH_V3_BASE_MODEL_SHA256,
            Self::DepthPro => DEPTH_PRO_MODEL_SHA256,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::V2Small => "Depth Anything V2 Small",
            Self::V2Base => "Depth Anything V2 Base",
            Self::V3Base => "Depth Anything V3 Base",
            Self::DepthPro => "Apple Depth Pro",
        }
    }

    fn is_disparity(self) -> bool {
        matches!(self, Self::V2Small | Self::V2Base)
    }
}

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
    kind: DepthModelKind,
}

fn verify_sha256_file(path: &Path, expected: &str, label: &str) -> Result<(), String> {
    let bytes = std::fs::read(path)
        .map_err(|error| format!("Unable to read {label}: {error}"))?;
    let digest = format!("{:x}", Sha256::digest(&bytes));
    if digest != expected {
        return Err(format!(
            "{label} checksum mismatch (expected {expected}, got {digest})"
        ));
    }
    Ok(())
}

impl DepthEstimator {
    fn load(model_path: &Path, kind: DepthModelKind, allow_directml: bool) -> Result<Self, String> {
        let label = kind.label();
        verify_sha256_file(model_path, kind.expected_sha256(), label)?;
        if kind == DepthModelKind::V3Base {
            let data_path = model_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(DEPTH_V3_BASE_DATA_FILE);
            verify_sha256_file(&data_path, DEPTH_V3_BASE_DATA_SHA256, "Depth Anything V3 Base data")?;
        }
        let runtime_path = crate::onnxruntime_lib_path(model_path);
        let environment = ort_environment(&runtime_path)?;
        let session = create_ort_session_with_ep(environment, model_path, label, allow_directml)?;
        let input_name = session
            .inputs()
            .first()
            .ok_or_else(|| format!("{label} model has no input"))?
            .name()
            .to_string();
        if session.outputs().is_empty() {
            return Err(format!("{label} model has no output"));
        }
        Ok(Self {
            session,
            input_name,
            kind,
        })
    }

    fn infer(
        &mut self,
        rgb_chw: Vec<f32>,
        in_w: usize,
        in_h: usize,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        let label = self.kind.label();
        let outputs = match self.kind {
            DepthModelKind::V3Base => {
                let image = Tensor::from_array(([1usize, 1, 3, in_h, in_w], rgb_chw))
                    .map_err(|error| format!("Unable to build {label} image tensor: {error}"))?;
                let extrinsics = vec![
                    1.0_f32, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    0.0, 0.0, 0.0, 1.0,
                ];
                let extrinsics_t = Tensor::from_array(([1usize, 1, 4, 4], extrinsics))
                    .map_err(|error| format!("Unable to build {label} extrinsics tensor: {error}"))?;
                let f = in_w.max(in_h) as f32;
                let cx = in_w as f32 * 0.5;
                let cy = in_h as f32 * 0.5;
                let intrinsics = vec![f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0];
                let intrinsics_t = Tensor::from_array(([1usize, 1, 3, 3], intrinsics))
                    .map_err(|error| format!("Unable to build {label} intrinsics tensor: {error}"))?;
                self.session
                    .run(ort::inputs![
                        "image" => image,
                        "extrinsics_in" => extrinsics_t,
                        "intrinsics_in" => intrinsics_t
                    ])
                    .map_err(|error| format!("{label} inference failed: {error}"))?
            }
            DepthModelKind::V2Small | DepthModelKind::V2Base | DepthModelKind::DepthPro => {
                let input = Tensor::from_array(([1usize, 3, in_h, in_w], rgb_chw))
                    .map_err(|error| format!("Unable to build {label} tensor: {error}"))?;
                self.session
                    .run(ort::inputs![self.input_name.as_str() => input])
                    .map_err(|error| format!("{label} inference failed: {error}"))?
            }
        };
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|error| format!("Unable to extract {label} output: {error}"))?;
        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        let (h, w) = match dims.as_slice() {
            [_, _, h, w] => (*h, *w),
            [_, h, w] => (*h, *w),
            [h, w] => (*h, *w),
            other => {
                return Err(format!("Unexpected {label} output shape: {other:?}"));
            }
        };
        Ok((w, h, data.to_vec()))
    }
}

static DEPTH_ESTIMATORS: OnceLock<Mutex<HashMap<(PathBuf, bool), DepthEstimator>>> =
    OnceLock::new();

fn with_depth_estimator<R>(
    model_path: &Path,
    kind: DepthModelKind,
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
        // Evict previously cached depth model on the same EP to avoid piling up DirectML VRAM arenas.
        guard.retain(|k, _| k.1 != allow_directml);
        let est = DepthEstimator::load(model_path, kind, allow_directml)?;
        guard.insert(key.clone(), est);
    }
    let est = guard
        .get_mut(&key)
        .ok_or_else(|| "AI Depth estimator missing from cache".to_string())?;
    f(est)
}

/// Computes aspect-ratio-preserving `(width, height)` rounded to multiples of `DEPTH_PATCH_SIZE` (14)
/// so Depth Anything V2 Small receives dynamic inputs without horizontal squashing.
pub(crate) fn compute_depth_input_dims(
    src_w: u32,
    src_h: u32,
    max_long_edge: usize,
) -> (usize, usize) {
    let sw = src_w.max(1) as f64;
    let sh = src_h.max(1) as f64;
    let long = sw.max(sh);
    let scale = (max_long_edge as f64) / long;
    let round14 = |v: f64| -> usize {
        ((v / DEPTH_PATCH_SIZE as f64).round().max(1.0) as usize) * DEPTH_PATCH_SIZE
    };
    (round14(sw * scale), round14(sh * scale))
}

/// Bilinearly resizes interleaved sRGB `u8` pixels (`src_w × src_h × 3`) to
/// normalized planar CHW `f32` (`3 × DEPTH_INPUT_SIZE × DEPTH_INPUT_SIZE`).
#[cfg(test)]
pub(crate) fn preprocess_srgb_rgb8(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
) -> Result<Vec<f32>, String> {
    preprocess_srgb_rgb8_to(rgb, src_w, src_h, DEPTH_INPUT_SIZE, DEPTH_INPUT_SIZE)
}

/// Bilinearly resizes interleaved sRGB `u8` pixels (`src_w × src_h × 3`) to
/// normalized planar CHW `f32` (`3 × dst_h × dst_w`).
#[cfg(test)]
pub(crate) fn preprocess_srgb_rgb8_to(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<f32>, String> {
    preprocess_srgb_rgb8_norm(rgb, src_w, src_h, dst_w, dst_h, IMAGENET_MEAN, IMAGENET_STD)
}

fn preprocess_srgb_rgb8_norm(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: usize,
    dst_h: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<Vec<f32>, String> {
    let expected = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| "AI Depth input dimensions overflow".to_string())?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || rgb.len() < expected {
        return Err("AI Depth input buffer does not match dimensions".to_string());
    }
    let plane = dst_w * dst_h;
    let mut chw = vec![0.0f32; 3 * plane];
    let sx_scale = (src_w as f32) / (dst_w as f32);
    let sy_scale = (src_h as f32) / (dst_h as f32);
    let max_x = (src_w - 1) as f32;
    let max_y = (src_h - 1) as f32;
    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as u32;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        for dx in 0..dst_w {
            let sx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as u32;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;
            let i00 = ((y0 * src_w + x0) * 3) as usize;
            let i10 = ((y0 * src_w + x1) * 3) as usize;
            let i01 = ((y1 * src_w + x0) * 3) as usize;
            let i11 = ((y1 * src_w + x1) * 3) as usize;
            let out_idx = dy * dst_w + dx;
            for c in 0..3 {
                let top = rgb[i00 + c] as f32 * (1.0 - fx) + rgb[i10 + c] as f32 * fx;
                let bot = rgb[i01 + c] as f32 * (1.0 - fx) + rgb[i11 + c] as f32 * fx;
                let val = (top * (1.0 - fy) + bot * fy) / 255.0;
                chw[c * plane + out_idx] = (val - mean[c]) / std[c];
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
pub fn estimate_depth_srgb_rgb8(
    model_path: &Path,
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,
    allow_directml: bool,
) -> Result<DepthMap, String> {
    estimate_depth_for_kind_srgb_rgb8(
        model_path,
        DepthModelKind::V2Small,
        rgb,
        src_w,
        src_h,
        out_w,
        out_h,
        allow_directml,
    )
}

/// Runs the selected depth model (`V2 Small`, `V2 Base`, `V3 Base`, or `Apple Depth Pro`)
/// and returns an edge-refined normalized [`DepthMap`] (`0` = near, `255` = far).
#[allow(clippy::too_many_arguments)]
pub fn estimate_depth_for_kind_srgb_rgb8(
    model_path: &Path,
    kind: DepthModelKind,
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,
    allow_directml: bool,
) -> Result<DepthMap, String> {
    let (in_w, in_h, mean, std) = match kind {
        DepthModelKind::DepthPro => (
            DEPTH_PRO_INPUT_SIZE,
            DEPTH_PRO_INPUT_SIZE,
            SYMMETRIC_MEAN,
            SYMMETRIC_STD,
        ),
        DepthModelKind::V2Small | DepthModelKind::V2Base | DepthModelKind::V3Base => {
            let (w, h) = compute_depth_input_dims(src_w, src_h, DEPTH_MAX_LONG_EDGE);
            (w, h, IMAGENET_MEAN, IMAGENET_STD)
        }
    };
    let chw = preprocess_srgb_rgb8_norm(rgb, src_w, src_h, in_w, in_h, mean, std)?;
    // DA3 Base contains 5D dynamic Reshape nodes (allowzero=1) that crash DirectML's
    // MLOperatorAuthorImpl; run DA3 Base on CPU EP so inference succeeds reliably.
    let use_dml = allow_directml && kind != DepthModelKind::V3Base;
    let (inf_w, inf_h, raw_out) =
        with_depth_estimator(model_path, kind, use_dml, |est| est.infer(chw, in_w, in_h))?;
    let depth_inf = if kind.is_disparity() {
        normalize_disparity_to_depth_f32(&raw_out)
    } else {
        // Metric/linear depth models (Apple Depth Pro, DA3 Base) output distance in meters
        // (lower = nearer). Convert to inverse depth (disparity 1/d) before percentile clamping
        // so near/mid-ground subjects separate cleanly from far reflections/sky, matching
        // physical optical lens blur (CoC is linear in 1/d).
        let inv_depth: Vec<f32> = raw_out
            .iter()
            .map(|&d| {
                if d.is_finite() && d > 1e-4 {
                    1.0 / d
                } else {
                    0.0
                }
            })
            .collect();
        normalize_disparity_to_depth_f32(&inv_depth)
    };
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
    // Two-pass He et al. 3x3 RGB color-covariance Guided Filter (O(N) separable sliding window):
    // 1. Coarse pass collapses wide ViT patch halos onto the subject silhouette.
    // 2. Fine pass locks onto individual feathers, hair strands, and high-contrast micro-edges.
    let max_dim = out_w.max(out_h) as usize;
    let coarse_r = (max_dim / 36).clamp(16, 36);
    let fine_r = (max_dim / 256).clamp(4, 6);
    let coarse = crate::segment::guided_refine_mask_color(
        &upsampled,
        &guide_srgb01,
        out_w as usize,
        out_h as usize,
        coarse_r,
        1e-3,
    );
    let refined = crate::segment::guided_refine_mask_color(
        &coarse,
        &guide_srgb01,
        out_w as usize,
        out_h as usize,
        fine_r,
        1e-4,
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
    fn compute_depth_input_dims_preserves_aspect_and_aligns_to_14() {
        assert_eq!(compute_depth_input_dims(6000, 4000, 728), (728, 490));
        assert_eq!(compute_depth_input_dims(4000, 6000, 728), (490, 728));
        assert_eq!(compute_depth_input_dims(2048, 2048, 728), (728, 728));
        let (w, h) = compute_depth_input_dims(9504, 6336, 728);
        assert_eq!(w % 14, 0);
        assert_eq!(h % 14, 0);
    }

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
