use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// White-balance parameters: correlated color temperature + green/magenta tint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WhiteBalance {
    /// Correlated color temperature in Kelvin (e.g. 5500.0).
    pub temperature: f32,
    /// Green <-> magenta tint shift (-150.0..=150.0).
    pub tint: f32,
}

impl Default for WhiteBalance {
    fn default() -> Self {
        Self {
            temperature: 5500.0,
            tint: 0.0,
        }
    }
}

/// Default identity tone curve `[(0, 0), (1, 1)]`.
pub fn default_tone_curve() -> Vec<[f32; 2]> {
    vec![[0.0, 0.0], [1.0, 1.0]]
}

pub const AI_DENOISE_MODEL_ID: &str =
    "IvmeLabs/Ivme-Denoise-v1@a24c28a30e65cee740c65f86166326bf724838cc";
pub const AI_DENOISE_SCUNET_PSNR_MODEL_ID: &str = "deepghs/scunet-psnr@b0f8c12f";
pub const AI_DENOISE_SCUNET_GAN_MODEL_ID: &str = "deepghs/scunet-gan@79ae6073";
pub const AI_DENOISE_NAFNET_SIDD_MODEL_ID: &str = "deepghs/nafnet-sidd-width64@9b8d0cf8";

pub fn is_supported_ai_denoise_model_id(model_id: &str) -> bool {
    matches!(
        model_id,
        AI_DENOISE_MODEL_ID
            | AI_DENOISE_SCUNET_PSNR_MODEL_ID
            | AI_DENOISE_SCUNET_GAN_MODEL_ID
            | AI_DENOISE_NAFNET_SIDD_MODEL_ID
    )
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AiDenoiseParams {
    pub enabled: bool,
    /// Blend strength from 0.0 (unchanged) to 20.0 (2000% boosted denoising).
    pub strength: f32,
    /// Pinned model revision used to produce this edit.
    pub model_id: String,
    /// Optional source-aligned brush mask restricting where AI Denoise is applied.
    #[serde(default)]
    pub mask_id: Option<u64>,
    /// Multiple source-aligned masks restricting where AI Denoise is applied.
    #[serde(default)]
    pub mask_ids: Vec<u64>,
    /// Per-mask opacity (`0.0..=1.0`, defaults to `1.0` when absent) specific to AI Denoise.
    #[serde(default)]
    pub mask_opacities: HashMap<u64, f32>,
}

impl Default for AiDenoiseParams {
    fn default() -> Self {
        Self {
            enabled: false,
            strength: 0.75,
            model_id: AI_DENOISE_SCUNET_GAN_MODEL_ID.to_string(),
            mask_id: None,
            mask_ids: Vec::new(),
            mask_opacities: HashMap::new(),
        }
    }
}

impl AiDenoiseParams {
    pub fn effective_mask_ids(&self) -> Vec<u64> {
        effective_ai_mask_ids(&self.mask_ids, self.mask_id)
    }

    pub fn mask_opacity(&self, id: u64) -> f32 {
        self.mask_opacities
            .get(&id)
            .copied()
            .unwrap_or(1.0)
            .clamp(0.0, 1.0)
    }

    pub fn remove_mask_id(&mut self, id: u64) {
        remove_ai_mask_id(&mut self.mask_ids, &mut self.mask_id, id);
        self.mask_opacities.remove(&id);
    }
}

pub const AI_SHARPEN_FAST_MODEL_ID: &str = "rawsuite/fast_deconvolution_v1";
pub const AI_SHARPEN_REDS_MODEL_ID: &str = "deepghs/nafnet-reds-width64@fb5b2649";
pub const AI_SHARPEN_SCUNET_GAN_MODEL_ID: &str = "deepghs/scunet-gan@79ae6073";
pub const AI_SHARPEN_RESTORMER_DEFOCUS_MODEL_ID: &str = "swz30/restormer-defocus@a67b476a";
pub const AI_SHARPEN_RESTORMER_MOTION_MODEL_ID: &str = "swz30/restormer-motion@2a2ecfe1";
pub const AI_SHARPEN_MODEL_ID: &str =
    "opencv/deblurring_nafnet@f1f255116cdb628a311d2b5749871189a4639d84";

pub fn is_supported_ai_sharpen_model_id(model_id: &str) -> bool {
    matches!(
        model_id,
        AI_SHARPEN_FAST_MODEL_ID
            | AI_SHARPEN_REDS_MODEL_ID
            | AI_SHARPEN_SCUNET_GAN_MODEL_ID
            | AI_SHARPEN_RESTORMER_DEFOCUS_MODEL_ID
            | AI_SHARPEN_RESTORMER_MOTION_MODEL_ID
            | AI_SHARPEN_MODEL_ID
    )
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AiSharpenParams {
    pub enabled: bool,
    /// Blend strength from 0.0 (unchanged) to 5.0 (500% residual blend).
    pub strength: f32,
    /// Pinned model revision used to produce this edit.
    pub model_id: String,
    /// Optional source-aligned brush or AI mask restricting where AI Sharpen is applied.
    #[serde(default)]
    pub mask_id: Option<u64>,
    /// Multiple source-aligned masks restricting where AI Sharpen is applied.
    #[serde(default)]
    pub mask_ids: Vec<u64>,
    /// Per-mask opacity (`0.0..=1.0`, defaults to `1.0` when absent) specific to AI Sharpen.
    #[serde(default)]
    pub mask_opacities: HashMap<u64, f32>,
}

impl Default for AiSharpenParams {
    fn default() -> Self {
        Self {
            enabled: false,
            strength: 0.30,
            model_id: AI_SHARPEN_FAST_MODEL_ID.to_string(),
            mask_id: None,
            mask_ids: Vec::new(),
            mask_opacities: HashMap::new(),
        }
    }
}

impl AiSharpenParams {
    pub fn effective_mask_ids(&self) -> Vec<u64> {
        effective_ai_mask_ids(&self.mask_ids, self.mask_id)
    }

    pub fn mask_opacity(&self, id: u64) -> f32 {
        self.mask_opacities
            .get(&id)
            .copied()
            .unwrap_or(1.0)
            .clamp(0.0, 1.0)
    }

    pub fn remove_mask_id(&mut self, id: u64) {
        remove_ai_mask_id(&mut self.mask_ids, &mut self.mask_id, id);
        self.mask_opacities.remove(&id);
    }
}

fn effective_ai_mask_ids(mask_ids: &[u64], legacy_mask_id: Option<u64>) -> Vec<u64> {
    if !mask_ids.is_empty() {
        mask_ids.to_vec()
    } else {
        legacy_mask_id.into_iter().collect()
    }
}

fn remove_ai_mask_id(mask_ids: &mut Vec<u64>, legacy_mask_id: &mut Option<u64>, id: u64) {
    mask_ids.retain(|&m| m != id);
    if *legacy_mask_id == Some(id) {
        *legacy_mask_id = None;
    }
}

/// Evaluates a sorted `[x, y]` tone curve at `x` in `0.0..=1.0` using Catmull-Rom spline interpolation.
pub fn eval_tone_curve(points: &[[f32; 2]], x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if points.is_empty() {
        return x;
    }
    if points.len() == 1 {
        return points[0][1].clamp(0.0, 1.0);
    }
    if x <= points[0][0] {
        return points[0][1].clamp(0.0, 1.0);
    }
    let last = points.len() - 1;
    if x >= points[last][0] {
        return points[last][1].clamp(0.0, 1.0);
    }

    let mut seg = 0;
    for i in 0..last {
        if x >= points[i][0] && x <= points[i + 1][0] {
            seg = i;
            break;
        }
    }

    let p0 = if seg == 0 { points[0] } else { points[seg - 1] };
    let p1 = points[seg];
    let p2 = points[seg + 1];
    let p3 = if seg + 2 <= last {
        points[seg + 2]
    } else {
        points[last]
    };

    let span = (p2[0] - p1[0]).max(1e-5);
    let t = ((x - p1[0]) / span).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;

    let y = 0.5
        * ((2.0 * p1[1])
            + (-p0[1] + p2[1]) * t
            + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
            + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3);
    y.clamp(0.0, 1.0)
}

/// Bakes a tone curve into a 256-entry 1D LUT.
pub fn bake_tone_curve_lut(points: &[[f32; 2]]) -> [f32; 256] {
    let mut sorted = points.to_vec();
    sorted.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
    let mut lut = [0.0_f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let x = i as f32 / 255.0;
        *slot = eval_tone_curve(&sorted, x);
    }
    lut
}

/// Core develop / processing parameters applied to the whole image or inside a mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DevelopParams {
    pub white_balance: WhiteBalance,
    /// Exposure compensation in EV stops (-5.0..=5.0).
    pub exposure: f32,
    /// Contrast, nominal range -100..=100.
    pub contrast: f32,
    /// Highlights recovery/boost (-100..=100).
    pub highlights: f32,
    /// Shadows lift/crush (-100..=100).
    pub shadows: f32,
    /// Whites point adjustment (-100..=100).
    pub whites: f32,
    /// Blacks point adjustment (-100..=100).
    pub blacks: f32,
    /// Global saturation (-100..=100).
    pub saturation: f32,
    /// Selective vibrance (-100..=100).
    pub vibrance: f32,
    /// Midtone local contrast (-100..=100).
    #[serde(default)]
    pub clarity: f32,
    /// Atmospheric haze removal/addition (-100..=100).
    #[serde(default)]
    pub dehaze: f32,
    /// Unsharp mask sharpening (0..=100).
    #[serde(default)]
    pub sharpen: f32,
    /// Sharpening radius in pixels (0.5..=3.0, defaults to 1.0).
    #[serde(default = "default_sharpen_radius")]
    pub sharpen_radius: f32,
    /// Edge-preserving noise reduction (0..=100).
    #[serde(default)]
    pub denoise: f32,
    /// Gaussian-style blur amount (0..=100).
    #[serde(default)]
    pub blur: f32,
    /// Optional model-based RAW denoise, independent from the GPU denoise control.
    #[serde(default)]
    pub ai_denoise: AiDenoiseParams,
    /// Optional model-based RAW sharpen/deblur, independent from the GPU sharpen control.
    #[serde(default)]
    pub ai_sharpen: AiSharpenParams,
    /// Fine-scale local detail contrast (-100..=100).
    #[serde(default)]
    pub texture: f32,
    /// Texture detail radius in pixels (0.5..=6.0, defaults to 2.0).
    #[serde(default = "default_texture_radius")]
    pub texture_radius: f32,
    /// Clarity local contrast radius in pixels (1.5..=12.0, defaults to 3.5).
    #[serde(default = "default_clarity_radius")]
    pub clarity_radius: f32,
    /// Legacy medium-scale local contrast (-100..=100); kept for backward-compatible sidecar loading.
    #[serde(default)]
    pub structure: f32,
    /// Monochromatic film grain amount (0..=200).
    #[serde(default)]
    pub grain: f32,
    /// Chromatic color film grain amount (0..=100).
    #[serde(default)]
    pub color_grain: f32,
    /// Edge-weighted vignette amount (-100..=100); negative darkens.
    #[serde(default)]
    pub vignette: f32,
    /// Display-referred tone curve control points in `[0..1, 0..1]`.
    #[serde(default = "default_tone_curve")]
    pub tone_curve: Vec<[f32; 2]>,
}

pub fn default_sharpen_radius() -> f32 {
    1.0
}

pub fn default_texture_radius() -> f32 {
    2.0
}

pub fn default_clarity_radius() -> f32 {
    3.5
}

impl Default for DevelopParams {
    fn default() -> Self {
        Self {
            white_balance: WhiteBalance::default(),
            exposure: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            saturation: 0.0,
            vibrance: 0.0,
            clarity: 0.0,
            dehaze: 0.0,
            sharpen: 0.0,
            sharpen_radius: default_sharpen_radius(),
            denoise: 0.0,
            blur: 0.0,
            ai_denoise: AiDenoiseParams::default(),
            ai_sharpen: AiSharpenParams::default(),
            texture: 0.0,
            texture_radius: default_texture_radius(),
            clarity_radius: default_clarity_radius(),
            structure: 0.0,
            grain: 0.0,
            color_grain: 0.0,
            vignette: 0.0,
            tone_curve: default_tone_curve(),
        }
    }
}

/// Combines whole-image `global` develop parameters with additive `delta` mask adjustments.
pub fn combine_develop_params(global: &DevelopParams, delta: &DevelopParams) -> DevelopParams {
    let mut out = global.clone();
    out.white_balance.temperature =
        (global.white_balance.temperature + (delta.white_balance.temperature - 5500.0))
            .clamp(2000.0, 12000.0);
    out.white_balance.tint =
        (global.white_balance.tint + delta.white_balance.tint).clamp(-150.0, 150.0);
    out.exposure = (global.exposure + delta.exposure).clamp(-5.0, 5.0);
    out.contrast = (global.contrast + delta.contrast).clamp(-100.0, 100.0);
    out.highlights = (global.highlights + delta.highlights).clamp(-100.0, 100.0);
    out.shadows = (global.shadows + delta.shadows).clamp(-100.0, 100.0);
    out.whites = (global.whites + delta.whites).clamp(-100.0, 100.0);
    out.blacks = (global.blacks + delta.blacks).clamp(-100.0, 100.0);
    out.saturation = (global.saturation + delta.saturation).clamp(-100.0, 100.0);
    out.vibrance = (global.vibrance + delta.vibrance).clamp(-100.0, 100.0);
    out.clarity = (global.clarity + delta.clarity).clamp(-100.0, 100.0);
    out.dehaze = (global.dehaze + delta.dehaze).clamp(-100.0, 100.0);
    out.sharpen = (global.sharpen + delta.sharpen).clamp(0.0, 100.0);
    out.sharpen_radius =
        (global.sharpen_radius + (delta.sharpen_radius - default_sharpen_radius())).clamp(0.5, 3.0);
    out.denoise = (global.denoise + delta.denoise).clamp(0.0, 200.0);
    out.blur = (global.blur + delta.blur).clamp(0.0, 100.0);
    out.texture = (global.texture + delta.texture).clamp(-100.0, 100.0);
    out.texture_radius =
        (global.texture_radius + (delta.texture_radius - default_texture_radius())).clamp(0.5, 6.0);
    out.clarity_radius =
        (global.clarity_radius + (delta.clarity_radius - default_clarity_radius())).clamp(1.5, 12.0);
    out.structure = (global.structure + delta.structure).clamp(-100.0, 100.0);
    out.grain = (global.grain + delta.grain).clamp(0.0, 200.0);
    out.color_grain = (global.color_grain + delta.color_grain).clamp(0.0, 100.0);
    out.vignette = (global.vignette + delta.vignette).clamp(-100.0, 100.0);
    let identity = default_tone_curve();
    if delta.tone_curve != identity {
        if global.tone_curve == identity {
            out.tone_curve = delta.tone_curve.clone();
        } else {
            out.tone_curve = (0..=16)
                .map(|i| {
                    let x = i as f32 / 16.0;
                    let g = eval_tone_curve(&global.tone_curve, x);
                    let y = eval_tone_curve(&delta.tone_curve, g);
                    [x, y]
                })
                .collect();
        }
    }
    out
}

/// A normalized crop region where all coordinates are 0.0..=1.0 relative to the source image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CropRegion {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Default for CropRegion {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        }
    }
}

/// Crop and rotation parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CropParams {
    /// Locked aspect ratio as (width, height). `None` means free-form.
    pub aspect_ratio: Option<(u32, u32)>,
    /// Rotation in degrees (includes straighten angle).
    pub rotation_degrees: f32,
    /// Normalized crop rectangle. `None` = full frame.
    pub region: Option<CropRegion>,
    /// Horizontal scale around the crop center (1.0 = unchanged).
    #[serde(default = "default_transform_scale")]
    pub scale_x: f32,
    /// Vertical scale around the crop center (1.0 = unchanged).
    #[serde(default = "default_transform_scale")]
    pub scale_y: f32,
    /// Horizontal shear in image-space units.
    #[serde(default)]
    pub shear_x: f32,
    /// Vertical shear in image-space units.
    #[serde(default)]
    pub shear_y: f32,
}

pub fn clamp_crop_region_to_transform(crop: &mut CropParams, image_width: u32, image_height: u32) {
    let Some(region) = crop.region.as_ref() else {
        return;
    };
    if image_width == 0 || image_height == 0 {
        return;
    }

    let aspect = image_width as f32 / image_height as f32;
    let center = (
        region.x + region.width * 0.5,
        region.y + region.height * 0.5,
    );
    let rotation = crop.rotation_degrees.to_radians();
    let (sin, cos) = rotation.sin_cos();
    let determinant = (crop.scale_x * crop.scale_y - crop.shear_x * crop.shear_y).max(0.05);
    let corners = [(-0.5_f32, -0.5_f32), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)];

    let fits = |factor: f32| {
        corners.iter().all(|(cx, cy)| {
            let mut px = cx * region.width * factor * aspect;
            let mut py = cy * region.height * factor;
            let rotated_x = px * cos - py * sin;
            let rotated_y = px * sin + py * cos;
            px = rotated_x;
            py = rotated_y;
            let source_x = (crop.scale_y * px - crop.shear_x * py) / determinant;
            let source_y = (-crop.shear_y * px + crop.scale_x * py) / determinant;
            let x = center.0 + source_x / aspect;
            let y = center.1 + source_y;
            (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y)
        })
    };

    if fits(1.0) {
        return;
    }

    let mut low = 0.0;
    let mut high = 1.0;
    for _ in 0..24 {
        let middle = (low + high) * 0.5;
        if fits(middle) {
            low = middle;
        } else {
            high = middle;
        }
    }
    let factor = low.clamp(0.01, 1.0);
    let width = region.width * factor;
    let height = region.height * factor;
    crop.region = Some(CropRegion {
        x: center.0 - width * 0.5,
        y: center.1 - height * 0.5,
        width,
        height,
    });
}

fn default_transform_scale() -> f32 {
    1.0
}

impl Default for CropParams {
    fn default() -> Self {
        Self {
            aspect_ratio: None,
            rotation_degrees: 0.0,
            region: None,
            scale_x: 1.0,
            scale_y: 1.0,
            shear_x: 0.0,
            shear_y: 0.0,
        }
    }
}

/// Which display/view tone-mapper to apply at the end of the scene-referred pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ToneMapperChoice {
    #[default]
    AgX,
    Sigmoid,
    Neutral,
}

/// Scene-referred working color space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum WorkingColorSpace {
    #[default]
    LinearRec2020,
    ACEScg,
}

/// Demosaic quality tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DemosaicQuality {
    FastBilinear,
    #[default]
    Rcd,
    Amaze,
    Markesteijn,
}

/// Culling pick flag (aligned with RawSuite: Pick & Lightroom `lr:pick`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PickFlag {
    Picked,
    #[default]
    Unmarked,
    Rejected,
}

/// Organizational color label (aligned with XMP `xmp:Label`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorLabel {
    Red,
    Yellow,
    Green,
    Blue,
    Purple,
}

impl ColorLabel {
    pub fn as_xmp_str(&self) -> &'static str {
        match self {
            Self::Red => "Red",
            Self::Yellow => "Yellow",
            Self::Green => "Green",
            Self::Blue => "Blue",
            Self::Purple => "Purple",
        }
    }

    pub fn from_xmp_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "red" => Some(Self::Red),
            "yellow" => Some(Self::Yellow),
            "green" => Some(Self::Green),
            "blue" => Some(Self::Blue),
            "purple" | "magenta" => Some(Self::Purple),
            _ => None,
        }
    }
}

/// The geometric/luminance kind of a local adjustment mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MaskKind {
    Brush,
    AiSelection,
    LinearGradient,
    RadialGradient,
    LuminanceRange,
    HueRange,
}

/// Geometry for a linear gradient mask in normalized source-image coordinates (`0.0..=1.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearGradientMask {
    /// Point where coverage is `1.0`.
    pub start: [f32; 2],
    /// Point where coverage reaches `0.0`.
    pub end: [f32; 2],
}

impl Default for LinearGradientMask {
    fn default() -> Self {
        Self {
            start: [0.5, 0.25],
            end: [0.5, 0.75],
        }
    }
}

/// Geometry for a radial gradient mask in normalized source-image coordinates (`0.0..=1.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadialGradientMask {
    /// Ellipse center in normalized `[0..1]` coordinates.
    pub center: [f32; 2],
    /// Normalized `[rx, ry]` radii.
    pub radius: [f32; 2],
    /// Feather fraction (`0.0..=1.0`) from inner solid core to outer edge.
    pub feather: f32,
}

impl Default for RadialGradientMask {
    fn default() -> Self {
        Self {
            center: [0.5, 0.5],
            radius: [0.25, 0.25],
            feather: 0.5,
        }
    }
}

/// A local-adjustment mask layer with its own develop overrides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaskLayer {
    pub id: u64,
    pub label: String,
    pub kind: MaskKind,
    /// Local adjustments applied only within this mask.
    pub develop_override: DevelopParams,
    /// Whether `develop_override` is active for this mask.
    #[serde(default)]
    pub local_adjustments_enabled: bool,
    pub enabled: bool,
    /// Manual strokes in normalized source-image coordinates.
    #[serde(default)]
    pub brush_strokes: Vec<BrushStroke>,
    /// Optional linear gradient parameters when `kind == MaskKind::LinearGradient`.
    #[serde(default)]
    pub linear_gradient: Option<LinearGradientMask>,
    /// Optional radial gradient parameters when `kind == MaskKind::RadialGradient`.
    #[serde(default)]
    pub radial_gradient: Option<RadialGradientMask>,
    /// Optional source-aligned segmentation coverage, stored as compressed 8-bit pixels.
    #[serde(default)]
    pub segmentation: Option<MaskRaster>,
    /// Model revision used to generate `segmentation`.
    #[serde(default)]
    pub segmentation_model_id: Option<String>,
    /// Feather radius as a fraction of the segmentation raster's longest edge.
    #[serde(default = "default_segmentation_feather")]
    pub segmentation_feather: f32,
    /// Invert the combined segmentation and brush coverage.
    #[serde(default)]
    pub invert: bool,
    /// Global mask opacity (`0.0..=1.0`, defaults to `1.0`).
    #[serde(default = "default_mask_opacity")]
    pub opacity: f32,
}

fn default_mask_opacity() -> f32 {
    1.0
}

fn default_segmentation_feather() -> f32 {
    0.0
}

pub const AI_LENS_BLUR_AUTO_MODEL_ID: &str = "auto";
pub const AI_LENS_BLUR_MODEL_ID: &str =
    "onnx-community/depth-anything-v2-small@4472b7362082ad9968fee890ca0f1e5aca36b93d";
pub const AI_LENS_BLUR_V2_BASE_MODEL_ID: &str =
    "onnx-community/depth-anything-v2-base@dd4557d492cd7b563738ac8d9ccff9094620983c";
pub const AI_LENS_BLUR_V3_BASE_MODEL_ID: &str =
    "SpatialHub/depth-anything-3-onnx@da3_base";
pub const AI_LENS_BLUR_DEPTH_PRO_MODEL_ID: &str =
    "onnx-community/DepthPro-ONNX@feefb662b967b477367485dc4f133aeecd638ba4";

pub fn is_supported_ai_lens_blur_model_id(model_id: &str) -> bool {
    matches!(
        model_id,
        AI_LENS_BLUR_AUTO_MODEL_ID
            | AI_LENS_BLUR_MODEL_ID
            | AI_LENS_BLUR_V2_BASE_MODEL_ID
            | AI_LENS_BLUR_V3_BASE_MODEL_ID
            | AI_LENS_BLUR_DEPTH_PRO_MODEL_ID
    )
}

/// Parameters for AI depth-aware lens blur (bokeh) layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AiLensBlurParams {
    pub enabled: bool,
    /// Blur strength / virtual aperture amount (`0.0..=100.0`).
    pub amount: f32,
    /// Normalized focus plane depth (`0.0` = near, `1.0` = far).
    pub focal_depth: f32,
    /// Half-width of the in-focus band around `focal_depth` (`0.0..=0.5`).
    pub focal_range: f32,
    /// Specular highlight boost in out-of-focus regions (`0.0..=100.0`).
    pub bokeh_boost: f32,
    /// Optional click-to-focus normalized image point `[x, y]`.
    pub focus_point: Option<[f32; 2]>,
    /// Selected depth model revision (`"auto"` or a pinned model ID).
    pub model_id: String,
    /// Legacy single-mask field (kept for consistency with AI Denoise/Sharpen).
    #[serde(default)]
    pub mask_id: Option<u64>,
    /// Multiple source-aligned masks restricting where AI Lens Blur is applied.
    #[serde(default)]
    pub mask_ids: Vec<u64>,
    /// Per-mask opacity (`0.0..=1.0`, defaults to `1.0` when absent).
    #[serde(default)]
    pub mask_opacities: HashMap<u64, f32>,
}

impl Default for AiLensBlurParams {
    fn default() -> Self {
        Self {
            enabled: false,
            amount: 35.0,
            focal_depth: 0.25,
            focal_range: 0.12,
            bokeh_boost: 25.0,
            focus_point: None,
            model_id: AI_LENS_BLUR_V2_BASE_MODEL_ID.to_string(),
            mask_id: None,
            mask_ids: Vec::new(),
            mask_opacities: HashMap::new(),
        }
    }
}

impl AiLensBlurParams {
    pub fn effective_mask_ids(&self) -> Vec<u64> {
        let mut ids = self.mask_ids.clone();
        if let Some(id) = self.mask_id
            && !ids.contains(&id)
        {
            ids.push(id);
        }
        ids
    }

    pub fn remove_mask_id(&mut self, id: u64) {
        self.mask_ids.retain(|&m| m != id);
        self.mask_opacities.remove(&id);
        if self.mask_id == Some(id) {
            self.mask_id = None;
        }
    }
}

/// Kind of non-destructive edit layer in the document's ordered edit pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(clippy::large_enum_variant)]
pub enum EditLayerKind {
    Develop(DevelopParams),
    AiDenoise(AiDenoiseParams),
    AiSharpen(AiSharpenParams),
    AiLensBlur(AiLensBlurParams),
}

/// An ordered, toggleable, optionally masked layer in the edit pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditLayer {
    pub id: u64,
    pub label: String,
    pub enabled: bool,
    /// Mask IDs this layer applies to. Empty means the whole image.
    #[serde(default)]
    pub mask_ids: Vec<u64>,
    /// Per-mask opacity (`0.0..=1.0`, defaults to `1.0` when absent).
    #[serde(default)]
    pub mask_opacities: HashMap<u64, f32>,
    pub kind: EditLayerKind,
}

impl EditLayer {
    pub fn mask_opacity(&self, id: u64) -> f32 {
        self.mask_opacities
            .get(&id)
            .copied()
            .unwrap_or(1.0)
            .clamp(0.0, 1.0)
    }

    pub fn remove_mask_id(&mut self, id: u64) {
        self.mask_ids.retain(|&m| m != id);
        self.mask_opacities.remove(&id);
        match &mut self.kind {
            EditLayerKind::AiDenoise(ai) => ai.remove_mask_id(id),
            EditLayerKind::AiSharpen(ai) => ai.remove_mask_id(id),
            EditLayerKind::AiLensBlur(ai) => ai.remove_mask_id(id),
            EditLayerKind::Develop(_) => {}
        }
    }
}

/// Persisted soft mask raster at its stored proxy resolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaskRaster {
    pub width: u32,
    pub height: u32,
    /// Zlib-compressed row-major 8-bit coverage values.
    pub compressed_coverage: Vec<u8>,
}

/// One soft-edged manual brush stroke in a source-aligned mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrushStroke {
    /// `true` removes coverage; `false` adds coverage.
    pub subtract: bool,
    /// Normalized source coordinates in 0.0..=1.0.
    pub points: Vec<[f32; 2]>,
    /// Brush radius as a fraction of the source image's shorter edge.
    pub radius: f32,
    /// Hardness from -2.0 (falloff to 3x radius) to 1.0 (hard edge).
    pub hardness: f32,
}

/// Backdrop luminance mode for the darkroom canvas surround (§7.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BackdropMode {
    #[default]
    Dark,
    Neutral18Gray,
    Light,
}

/// Application-level user preferences (§8).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub working_space: WorkingColorSpace,
    pub default_tone_mapper: ToneMapperChoice,
    pub demosaic_quality: DemosaicQuality,
    /// Maximum proxy long-edge in pixels (`0` = Full Resolution).
    pub proxy_max_edge: u32,
    /// Delete cached files older than this many days.
    pub cache_max_age_days: u32,
    /// Maximum combined size of persistent preview, thumbnail, and depth caches in MiB.
    pub cache_max_size_mb: u32,
    pub export_tile_size: u32,
    pub backdrop: BackdropMode,
    pub auto_write_xmp: bool,
    /// Automatically generate AI Denoise / AI Sharpen viewport previews when settings or zoom change.
    #[serde(default = "default_true")]
    pub auto_ai_preview: bool,
    /// Legacy combined GPU toggle (kept for backward-compatible deserialization).
    #[serde(default = "default_true")]
    pub use_gpu_for_ai: bool,
    /// Use DirectML GPU acceleration for AI Denoise models.
    #[serde(default = "default_true")]
    pub use_gpu_for_ai_denoise: bool,
    /// Use DirectML GPU acceleration for AI Sharpen models.
    #[serde(default = "default_true")]
    pub use_gpu_for_ai_sharpen: bool,
    /// Selected AI Denoise model ID.
    #[serde(default = "default_ai_denoise_model_id")]
    pub ai_denoise_model_id: String,
    /// Selected AI Sharpen model ID.
    #[serde(default = "default_ai_sharpen_model_id")]
    pub ai_sharpen_model_id: String,
    /// Automatically check GitHub Releases for a newer version at startup (throttled to once a day).
    #[serde(default = "default_true")]
    pub auto_check_updates: bool,
    /// Unix timestamp (seconds) of the last update check, for throttling automatic checks.
    #[serde(default)]
    pub last_update_check_unix: u64,
    /// File extensions (with leading dot) the user selected for opening in
    /// RawSuite: Develop and for the "Edit in RawSuite: Develop" context menu.
    /// `None` (never customized) means all supported extensions.
    #[serde(default)]
    pub associated_extensions: Option<Vec<String>>,
    /// Opacity (`0.2..=1.0`, defaults to `0.50`) for floating panels and overlays in fullscreen mode.
    #[serde(default = "default_fullscreen_panel_opacity")]
    pub fullscreen_panel_opacity: f32,
    /// Layout and visible buttons for the floating fullscreen Controls panel.
    #[serde(default)]
    pub fullscreen_controls: FullscreenControlsConfig,
    /// Customizable multi-binding keyboard shortcuts (missing entries use defaults).
    #[serde(default)]
    pub shortcuts: crate::keybindings::ShortcutMap,
}

/// Shape of the floating fullscreen Controls panel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FullscreenControlsShape {
    Horizontal,
    #[default]
    Circular,
}

/// Configurable action buttons available in the fullscreen Controls panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FullscreenControlButton {
    Prev,
    Next,
    OpenInPick,
    Compare,
    Crop,
    Undo,
    Redo,
    Filmstrip,
    Folders,
    Inspector,
    Workspaces,
    Exit,
    FitToScreen,
    Zoom100,
    Clipping,
    FocusPeaking,
    FocusPoint,
    Export,
    SaveSidecar,
    Delete,
    Settings,
}

impl FullscreenControlButton {
    pub const DEFAULT: &'static [Self] = &[
        Self::Prev,
        Self::Next,
        Self::OpenInPick,
        Self::Compare,
        Self::Crop,
        Self::Undo,
        Self::Redo,
        Self::Filmstrip,
        Self::Folders,
        Self::Inspector,
        Self::Workspaces,
        Self::Exit,
    ];

    pub const ALL: &'static [Self] = &[
        Self::Prev,
        Self::Next,
        Self::OpenInPick,
        Self::Compare,
        Self::Crop,
        Self::Undo,
        Self::Redo,
        Self::FitToScreen,
        Self::Zoom100,
        Self::Clipping,
        Self::FocusPeaking,
        Self::FocusPoint,
        Self::Export,
        Self::SaveSidecar,
        Self::Delete,
        Self::Settings,
        Self::Filmstrip,
        Self::Folders,
        Self::Inspector,
        Self::Workspaces,
        Self::Exit,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Prev => "Previous",
            Self::Next => "Next",
            Self::OpenInPick => "Open in Pick",
            Self::Compare => "Before / After",
            Self::Crop => "Crop",
            Self::Undo => "Undo",
            Self::Redo => "Redo",
            Self::FitToScreen => "Fit to Screen",
            Self::Zoom100 => "Zoom 1:1",
            Self::Clipping => "Clipping Overlay",
            Self::FocusPeaking => "Focus Peaking",
            Self::FocusPoint => "AF Focus Point",
            Self::Export => "Export",
            Self::SaveSidecar => "Save Sidecar",
            Self::Delete => "Delete",
            Self::Settings => "Settings",
            Self::Filmstrip => "Filmstrip",
            Self::Folders => "Folders",
            Self::Inspector => "Develop Panel",
            Self::Workspaces => "Workspaces",
            Self::Exit => "Exit Fullscreen",
        }
    }
}

/// Configuration for the floating fullscreen Controls panel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FullscreenControlsConfig {
    #[serde(default)]
    pub shape: FullscreenControlsShape,
    #[serde(default = "default_fullscreen_control_buttons")]
    pub buttons: Vec<FullscreenControlButton>,
}

fn default_fullscreen_control_buttons() -> Vec<FullscreenControlButton> {
    FullscreenControlButton::DEFAULT.to_vec()
}

impl Default for FullscreenControlsConfig {
    fn default() -> Self {
        Self {
            shape: FullscreenControlsShape::default(),
            buttons: default_fullscreen_control_buttons(),
        }
    }
}

/// Default opacity (`0.50` = 50% transparency) for fullscreen floating panels.
pub const DEFAULT_FULLSCREEN_PANEL_OPACITY: f32 = 0.50;

fn default_fullscreen_panel_opacity() -> f32 {
    DEFAULT_FULLSCREEN_PANEL_OPACITY
}

fn default_ai_denoise_model_id() -> String {
    AI_DENOISE_SCUNET_GAN_MODEL_ID.to_string()
}

fn default_ai_sharpen_model_id() -> String {
    AI_SHARPEN_FAST_MODEL_ID.to_string()
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            working_space: WorkingColorSpace::LinearRec2020,
            default_tone_mapper: ToneMapperChoice::AgX,
            demosaic_quality: DemosaicQuality::Rcd,
            proxy_max_edge: 0,
            cache_max_age_days: 30,
            cache_max_size_mb: 2048,
            export_tile_size: 1024,
            backdrop: BackdropMode::Dark,
            auto_write_xmp: true,
            auto_ai_preview: true,
            use_gpu_for_ai: true,
            use_gpu_for_ai_denoise: true,
            use_gpu_for_ai_sharpen: true,
            ai_denoise_model_id: default_ai_denoise_model_id(),
            ai_sharpen_model_id: default_ai_sharpen_model_id(),
            auto_check_updates: true,
            last_update_check_unix: 0,
            associated_extensions: None,
            fullscreen_panel_opacity: default_fullscreen_panel_opacity(),
            fullscreen_controls: FullscreenControlsConfig::default(),
            shortcuts: crate::keybindings::ShortcutMap::default(),
        }
    }
}

/// Persisted viewport comparison mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UiViewMode {
    #[default]
    Develop,
    SplitCompare,
}

/// Persisted filmstrip filter mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UiFilmstripFilter {
    #[default]
    All,
    Picked,
    Rated0Plus,
    Rated1Plus,
    Rated2Plus,
    Rated3Plus,
    Rated4Plus,
    Edited,
}

fn default_true() -> bool {
    true
}

fn default_window_size() -> [f32; 2] {
    [1440.0, 900.0]
}

fn default_left_drawer_width() -> f32 {
    210.0
}

fn default_folder_tree_height() -> f32 {
    260.0
}

fn default_right_inspector_width() -> f32 {
    376.0
}

fn default_filmstrip_height() -> f32 {
    84.0
}

fn default_split_pos() -> f32 {
    0.5
}

fn default_zoom() -> f32 {
    1.0
}

/// Viewport state saved for one folder tab.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiTabViewportState {
    #[serde(default = "default_true")]
    pub fit_to_screen: bool,
    #[serde(default = "default_zoom")]
    pub zoom: f32,
    pub pan: [f32; 2],
}

impl Default for UiTabViewportState {
    fn default() -> Self {
        Self {
            fit_to_screen: true,
            zoom: default_zoom(),
            pan: [0.0; 2],
        }
    }
}

fn default_jpeg_quality() -> u8 {
    92
}

fn default_subfolder_template() -> String {
    "Exports".to_string()
}

fn default_filename_template() -> String {
    "{name}_develop".to_string()
}

/// Output file format kind for the Export dialog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ExportFormatKind {
    #[default]
    Jpeg,
    Png,
    Tiff16,
    Dng,
}

/// Destination directory mode for the Export dialog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ExportTargetDirMode {
    SourceFolder,
    #[default]
    Subfolder,
    SpecificFolder,
}

/// Persisted parameters for the Export dialog window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportWindowParams {
    pub format_kind: ExportFormatKind,
    #[serde(default = "default_jpeg_quality")]
    pub jpeg_quality: u8,
    pub target_mode: ExportTargetDirMode,
    #[serde(default = "default_subfolder_template")]
    pub subfolder_template: String,
    #[serde(default)]
    pub specific_dir: String,
    #[serde(default = "default_filename_template")]
    pub filename_template: String,
    #[serde(default)]
    pub batch_overwrite_existing: bool,
    #[serde(skip)]
    pub ai_upscale_2x: bool,
}

impl Default for ExportWindowParams {
    fn default() -> Self {
        Self {
            format_kind: ExportFormatKind::Jpeg,
            jpeg_quality: default_jpeg_quality(),
            target_mode: ExportTargetDirMode::Subfolder,
            subfolder_template: default_subfolder_template(),
            specific_dir: String::new(),
            filename_template: default_filename_template(),
            batch_overwrite_existing: false,
            ai_upscale_2x: false,
        }
    }
}

/// Camera autofocus point extracted from EXIF / MakerNotes (normalized 0..1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FocusPoint {
    pub norm_x: f32,
    pub norm_y: f32,
    pub box_w: Option<f32>,
    pub box_h: Option<f32>,
}

/// Persisted open state, position, and size of a single floating fullscreen panel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct FullscreenPanelGeometry {
    pub open: bool,
    #[serde(default)]
    pub collapsed: bool,
    pub pos: Option<[f32; 2]>,
    pub size: Option<[f32; 2]>,
}

fn default_open_fullscreen_panel() -> FullscreenPanelGeometry {
    FullscreenPanelGeometry {
        open: true,
        collapsed: false,
        pos: None,
        size: None,
    }
}

/// Persisted state, position, and size of all floating fullscreen panels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FullscreenPanelsState {
    pub folders: FullscreenPanelGeometry,
    #[serde(default = "default_open_fullscreen_panel")]
    pub inspector: FullscreenPanelGeometry,
    pub filmstrip: FullscreenPanelGeometry,
    pub tabs: FullscreenPanelGeometry,
    pub controls_pos: Option<[f32; 2]>,
    #[serde(default)]
    pub controls_collapsed: bool,
}

impl Default for FullscreenPanelsState {
    fn default() -> Self {
        Self {
            folders: FullscreenPanelGeometry::default(),
            inspector: default_open_fullscreen_panel(),
            filmstrip: FullscreenPanelGeometry::default(),
            tabs: FullscreenPanelGeometry::default(),
            controls_pos: None,
            controls_collapsed: false,
        }
    }
}

/// Persisted window geometry, panel layout, component states, and open files/folder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiState {
    // Window state
    #[serde(default = "default_window_size")]
    pub window_size: [f32; 2],
    pub window_pos: Option<[f32; 2]>,
    #[serde(default = "default_true")]
    pub maximized: bool,
    #[serde(default)]
    pub fullscreen: bool,

    // Panel visibility & dimensions
    #[serde(default = "default_true")]
    pub show_left_drawer: bool,
    #[serde(default = "default_left_drawer_width")]
    pub left_drawer_width: f32,
    #[serde(default = "default_true")]
    pub show_right_inspector: bool,
    #[serde(default = "default_right_inspector_width")]
    pub right_inspector_width: f32,
    #[serde(default = "default_true")]
    pub show_filmstrip: bool,
    #[serde(default = "default_filmstrip_height")]
    pub filmstrip_height: f32,
    #[serde(default)]
    pub fullscreen_panels: FullscreenPanelsState,
    #[serde(default)]
    pub fullscreen_panels_by_screen: std::collections::BTreeMap<String, FullscreenPanelsState>,

    // Collapsible sections
    #[serde(default = "default_true")]
    pub folders_open: bool,
    #[serde(default = "default_folder_tree_height")]
    pub folder_tree_height: f32,
    #[serde(default = "default_true")]
    pub presets_open: bool,
    #[serde(default = "default_true")]
    pub snapshots_open: bool,
    #[serde(default = "default_true")]
    pub history_open: bool,
    #[serde(default = "default_true")]
    pub wb_open: bool,
    #[serde(default = "default_true")]
    pub light_open: bool,
    #[serde(default = "default_true")]
    pub color_open: bool,
    #[serde(default = "default_true")]
    pub detail_open: bool,
    #[serde(default)]
    pub ai_denoise_open: bool,
    #[serde(default)]
    pub ai_sharpen_open: bool,
    #[serde(default)]
    pub ai_lens_blur_open: bool,
    #[serde(default)]
    pub inspector_accordion_mode: bool,
    #[serde(default = "default_true")]
    pub masks_open: bool,
    #[serde(default = "default_true")]
    pub layers_open: bool,
    #[serde(default = "default_true")]
    pub curve_open: bool,
    #[serde(default)]
    pub exif_open: bool,
    pub crop_open: bool,
    #[serde(default)]
    pub export_open: bool,

    // Component & viewport states
    pub view_mode: UiViewMode,
    #[serde(default = "default_split_pos")]
    pub split_pos: f32,
    #[serde(default = "default_true")]
    pub compare_match_crop: bool,
    #[serde(default)]
    pub swipe_navigation_enabled: bool,
    #[serde(default = "default_true")]
    pub constrain_crop_to_image: bool,
    pub clipping_overlay: bool,
    #[serde(default)]
    pub focus_peaking: bool,
    #[serde(default = "default_true")]
    pub show_focus_point: bool,
    #[serde(default = "default_true")]
    pub mask_overlay_visible: bool,
    #[serde(default)]
    pub mask_overlay_outline_only: bool,
    pub filmstrip_filter: UiFilmstripFilter,
    #[serde(default = "default_true")]
    pub fit_to_screen: bool,
    #[serde(default = "default_zoom")]
    pub zoom: f32,
    #[serde(default)]
    pub pan: [f32; 2],

    // Open files & session
    pub open_folder: Option<PathBuf>,
    pub open_files: Vec<PathBuf>,
    pub active_file: Option<PathBuf>,
    pub was_synthetic_demo: bool,
    #[serde(default)]
    pub open_folders: Vec<PathBuf>,
    #[serde(default)]
    pub active_tab_index: usize,
    #[serde(default)]
    pub tab_active_files: std::collections::HashMap<PathBuf, PathBuf>,
    /// Per-folder-tab viewport state, keyed by the folder path.
    #[serde(default)]
    pub tab_viewports: std::collections::HashMap<PathBuf, UiTabViewportState>,

    // Export dialog parameters
    #[serde(default)]
    pub export_params: ExportWindowParams,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            window_size: default_window_size(),
            window_pos: None,
            maximized: true,
            fullscreen: false,
            show_left_drawer: true,
            left_drawer_width: default_left_drawer_width(),
            show_right_inspector: true,
            right_inspector_width: default_right_inspector_width(),
            show_filmstrip: true,
            filmstrip_height: default_filmstrip_height(),
            fullscreen_panels: FullscreenPanelsState::default(),
            fullscreen_panels_by_screen: std::collections::BTreeMap::new(),
            folders_open: true,
            folder_tree_height: default_folder_tree_height(),
            presets_open: true,
            snapshots_open: true,
            history_open: true,
            wb_open: true,
            light_open: true,
            color_open: true,
            detail_open: true,
            ai_denoise_open: false,
            ai_sharpen_open: false,
            ai_lens_blur_open: false,
            inspector_accordion_mode: false,
            masks_open: true,
            layers_open: true,
            curve_open: true,
            exif_open: false,
            crop_open: false,
            export_open: false,
            view_mode: UiViewMode::Develop,
            split_pos: default_split_pos(),
            compare_match_crop: true,
            swipe_navigation_enabled: false,
            constrain_crop_to_image: true,
            clipping_overlay: false,
            focus_peaking: false,
            show_focus_point: true,
            mask_overlay_visible: true,
            mask_overlay_outline_only: false,
            filmstrip_filter: UiFilmstripFilter::Rated0Plus,
            fit_to_screen: true,
            zoom: default_zoom(),
            pan: [0.0, 0.0],
            open_folder: None,
            open_files: Vec::new(),
            active_file: None,
            was_synthetic_demo: false,
            open_folders: Vec::new(),
            active_tab_index: 0,
            tab_active_files: std::collections::HashMap::new(),
            tab_viewports: std::collections::HashMap::new(),
            export_params: ExportWindowParams::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tone_curve_identity_and_custom_lut_stay_bounded() {
        let id = default_tone_curve();
        assert_eq!(id, vec![[0.0, 0.0], [1.0, 1.0]]);
        let lut = bake_tone_curve_lut(&id);
        assert!((lut[0] - 0.0).abs() < 1e-4);
        assert!((lut[128] - (128.0 / 255.0)).abs() < 1e-3);
        assert!((lut[255] - 1.0).abs() < 1e-4);

        let s_curve = vec![[0.0, 0.08], [0.25, 0.20], [0.75, 0.85], [1.0, 0.96]];
        let s_lut = bake_tone_curve_lut(&s_curve);
        assert!(
            s_lut
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
        );
        assert!((s_lut[0] - 0.08).abs() < 1e-3);
        assert!((s_lut[255] - 0.96).abs() < 1e-3);
        assert!(s_lut[200] > s_lut[50]);
    }

    #[test]
    fn develop_params_backward_compat_deserialization() {
        let legacy = r#"{
            "white_balance": {"temperature": 6000.0, "tint": 4.0},
            "exposure": 0.5,
            "contrast": 10.0,
            "highlights": -15.0,
            "shadows": 20.0,
            "whites": 0.0,
            "blacks": 0.0,
            "saturation": 5.0,
            "vibrance": 12.0
        }"#;
        let parsed: DevelopParams = serde_json::from_str(legacy).expect("legacy develop params");
        assert_eq!(parsed.clarity, 0.0);
        assert_eq!(parsed.dehaze, 0.0);
        assert_eq!(parsed.sharpen, 0.0);
        assert_eq!(parsed.denoise, 0.0);
        assert_eq!(parsed.ai_denoise, AiDenoiseParams::default());
        assert_eq!(parsed.texture, 0.0);
        assert_eq!(parsed.structure, 0.0);
        assert_eq!(parsed.grain, 0.0);
        assert_eq!(parsed.vignette, 0.0);
        assert_eq!(parsed.tone_curve, default_tone_curve());

        let legacy_crop: CropParams =
            serde_json::from_str(r#"{"aspect_ratio":null,"rotation_degrees":0.0,"region":null}"#)
                .expect("legacy crop params");
        assert_eq!(legacy_crop.scale_x, 1.0);
        assert_eq!(legacy_crop.scale_y, 1.0);
        assert_eq!(legacy_crop.shear_x, 0.0);
        assert_eq!(legacy_crop.shear_y, 0.0);

        let edited = DevelopParams {
            texture: 22.0,
            structure: -18.0,
            grain: 12.0,
            vignette: -30.0,
            ai_denoise: AiDenoiseParams {
                enabled: true,
                strength: 0.65,
                ..AiDenoiseParams::default()
            },
            ..DevelopParams::default()
        };
        let restored: DevelopParams =
            serde_json::from_str(&serde_json::to_string(&edited).unwrap()).unwrap();
        assert_eq!(restored, edited);
    }

    #[test]
    fn ui_state_persists_crop_matched_before_comparison_by_default() {
        let legacy: UiState = serde_json::from_str("{}").expect("legacy UI state");
        assert!(legacy.compare_match_crop);
        assert!(!legacy.swipe_navigation_enabled);
        assert!(legacy.constrain_crop_to_image);
        assert!(!legacy.ai_denoise_open);
        assert!(legacy.tab_viewports.is_empty());

        let legacy_tab: UiTabViewportState =
            serde_json::from_str(r#"{"fit_to_screen":false,"zoom":2.0}"#)
                .expect("legacy tab viewport");
        assert_eq!(legacy_tab.pan, [0.0; 2]);

        let state = UiState {
            compare_match_crop: false,
            ..Default::default()
        };
        let serialized = serde_json::to_string(&state).expect("serialize UI state");
        let restored: UiState = serde_json::from_str(&serialized).expect("restore UI state");
        assert!(!restored.compare_match_crop);
    }

    #[test]
    fn transformed_crop_is_clamped_inside_source_image() {
        let mut crop = CropParams {
            region: Some(CropRegion {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 1.0,
            }),
            rotation_degrees: 31.0,
            shear_x: 0.2,
            shear_y: -0.1,
            ..CropParams::default()
        };
        clamp_crop_region_to_transform(&mut crop, 2400, 1600);
        let region = crop.region.as_ref().unwrap();
        assert!(region.width < 1.0);
        assert!(region.height < 1.0);

        let aspect = 2400.0 / 1600.0;
        let (sin, cos) = crop.rotation_degrees.to_radians().sin_cos();
        let center = (
            region.x + region.width * 0.5,
            region.y + region.height * 0.5,
        );
        let det = crop.scale_x * crop.scale_y - crop.shear_x * crop.shear_y;
        for (cx, cy) in [(-0.5_f32, -0.5_f32), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)] {
            let px = cx * region.width * aspect;
            let py = cy * region.height;
            let rx = px * cos - py * sin;
            let ry = px * sin + py * cos;
            let x = center.0 + (crop.scale_y * rx - crop.shear_x * ry) / det / aspect;
            let y = center.1 + (-crop.shear_y * rx + crop.scale_x * ry) / det;
            assert!((0.0..=1.0).contains(&x), "x={x}");
            assert!((0.0..=1.0).contains(&y), "y={y}");
        }
    }

    #[test]
    fn combine_develop_params_is_additive_and_clamped() {
        let mut global = DevelopParams {
            exposure: 1.5,
            contrast: 20.0,
            ..Default::default()
        };
        global.white_balance.temperature = 6500.0;

        let mut delta = DevelopParams {
            exposure: 1.0,
            contrast: 90.0,
            ..Default::default()
        };
        delta.white_balance.temperature = 6000.0; // +500K delta

        let combined = combine_develop_params(&global, &delta);
        assert!((combined.exposure - 2.5).abs() < 1e-6);
        assert_eq!(combined.contrast, 100.0); // clamped to 100
        assert!((combined.white_balance.temperature - 7000.0).abs() < 1e-4);

        assert_eq!(
            combine_develop_params(&global, &DevelopParams::default()),
            global
        );
    }

    #[test]
    fn app_settings_legacy_deserialization_defaults_auto_ai_preview_true() {
        let legacy_json = r#"{
            "default_tone_mapper": "AgX",
            "default_working_space": "LinearRec2020"
        }"#;
        let settings: AppSettings = serde_json::from_str(legacy_json).unwrap();
        assert!(settings.auto_ai_preview);
    }

    #[test]
    fn export_format_kind_dng_serde_roundtrip() {
        let ser = serde_json::to_string(&ExportFormatKind::Dng).unwrap();
        let de: ExportFormatKind = serde_json::from_str(&ser).unwrap();
        assert_eq!(de, ExportFormatKind::Dng);
    }

    #[test]
    fn develop_params_legacy_deserialization_defaults_color_grain_and_ai_sharpen() {
        let mut val = serde_json::to_value(DevelopParams::default()).unwrap();
        let obj = val.as_object_mut().unwrap();
        obj.remove("color_grain");
        obj.remove("ai_sharpen");
        obj.insert("exposure".to_string(), serde_json::json!(0.5));
        let params: DevelopParams = serde_json::from_value(val).unwrap();
        assert!((params.exposure - 0.5).abs() < 1e-6);
        assert_eq!(params.color_grain, 0.0);
        assert!(!params.ai_sharpen.enabled);
    }

    #[test]
    fn combine_develop_params_clamps_grain_and_color_grain() {
        let global = DevelopParams {
            grain: 140.0,
            color_grain: 70.0,
            ..Default::default()
        };

        let delta = DevelopParams {
            grain: 90.0,
            color_grain: 60.0,
            ..Default::default()
        };

        let combined = combine_develop_params(&global, &delta);
        assert_eq!(combined.grain, 200.0);
        assert_eq!(combined.color_grain, 100.0);
    }

    #[test]
    fn fullscreen_panels_default_and_partial_deserialization() {
        let legacy: UiState = serde_json::from_str("{}").expect("empty ui state");
        assert!(legacy.fullscreen_panels.inspector.open);
        assert!(!legacy.fullscreen_panels.folders.open);
        assert!(!legacy.fullscreen_panels.filmstrip.open);
        assert!(!legacy.fullscreen_panels.tabs.open);

        let partial: UiState =
            serde_json::from_str(r#"{"fullscreen_panels":{"folders":{"open":true,"pos":[12.0,90.0]}}}"#)
                .expect("partial ui state");
        assert!(partial.fullscreen_panels.folders.open);
        assert_eq!(partial.fullscreen_panels.folders.pos, Some([12.0, 90.0]));
        assert!(partial.fullscreen_panels.inspector.open);
    }

    #[test]
    fn supported_ai_model_ids_accept_only_pinned_constants() {
        for id in [
            AI_DENOISE_MODEL_ID,
            AI_DENOISE_SCUNET_PSNR_MODEL_ID,
            AI_DENOISE_SCUNET_GAN_MODEL_ID,
            AI_DENOISE_NAFNET_SIDD_MODEL_ID,
        ] {
            assert!(is_supported_ai_denoise_model_id(id), "{id}");
        }
        for id in [
            AI_SHARPEN_FAST_MODEL_ID,
            AI_SHARPEN_REDS_MODEL_ID,
            AI_SHARPEN_SCUNET_GAN_MODEL_ID,
            AI_SHARPEN_RESTORMER_DEFOCUS_MODEL_ID,
            AI_SHARPEN_RESTORMER_MOTION_MODEL_ID,
            AI_SHARPEN_MODEL_ID,
        ] {
            assert!(is_supported_ai_sharpen_model_id(id), "{id}");
        }
        for id in ["", "scunet", "unknown/model@v9", "rawsuite/fast_deconvolution_v1 "] {
            assert!(!is_supported_ai_denoise_model_id(id), "{id:?}");
            assert!(!is_supported_ai_sharpen_model_id(id), "{id:?}");
        }
        // Cross-family ids are not interchangeable (the shared ScuNET-GAN
        // revision string is intentionally supported by both families).
        assert!(!is_supported_ai_denoise_model_id(AI_SHARPEN_FAST_MODEL_ID));
        assert!(!is_supported_ai_sharpen_model_id(AI_DENOISE_SCUNET_PSNR_MODEL_ID));
        assert!(is_supported_ai_denoise_model_id(AI_DENOISE_SCUNET_GAN_MODEL_ID));
        assert!(is_supported_ai_sharpen_model_id(AI_DENOISE_SCUNET_GAN_MODEL_ID));
        // Defaults must always be supported models.
        assert!(is_supported_ai_denoise_model_id(
            &AiDenoiseParams::default().model_id
        ));
        assert!(is_supported_ai_sharpen_model_id(
            &AiSharpenParams::default().model_id
        ));
    }

    #[test]
    fn ai_params_effective_mask_ids_prefer_multi_over_legacy() {
        let mut denoise = AiDenoiseParams::default();
        assert_eq!(denoise.effective_mask_ids(), Vec::<u64>::new());

        denoise.mask_id = Some(7);
        assert_eq!(denoise.effective_mask_ids(), vec![7], "legacy fallback");

        denoise.mask_ids = vec![1, 2, 3];
        assert_eq!(denoise.effective_mask_ids(), vec![1, 2, 3], "multi wins over legacy");

        denoise.mask_ids.clear();
        denoise.mask_id = None;
        assert_eq!(denoise.effective_mask_ids(), Vec::<u64>::new());

        // Sharpen shares the same precedence logic.
        let sharpen = AiSharpenParams {
            mask_id: Some(9),
            mask_ids: vec![4, 5],
            ..Default::default()
        };
        assert_eq!(sharpen.effective_mask_ids(), vec![4, 5]);
    }

    #[test]
    fn ai_params_mask_opacity_defaults_and_clamps() {
        let mut denoise = AiDenoiseParams::default();
        assert_eq!(denoise.mask_opacity(42), 1.0, "absent mask defaults to full opacity");
        denoise.mask_opacities.insert(42, 0.25);
        assert_eq!(denoise.mask_opacity(42), 0.25);
        denoise.mask_opacities.insert(42, 1.5);
        assert_eq!(denoise.mask_opacity(42), 1.0, "clamped above");
        denoise.mask_opacities.insert(42, -0.5);
        assert_eq!(denoise.mask_opacity(42), 0.0, "clamped below");
        // Other masks are unaffected.
        assert_eq!(denoise.mask_opacity(7), 1.0);

        let mut sharpen = AiSharpenParams::default();
        sharpen.mask_opacities.insert(1, 0.0);
        assert_eq!(sharpen.mask_opacity(1), 0.0);
        assert_eq!(sharpen.mask_opacity(2), 1.0);
    }

    #[test]
    fn ai_params_remove_mask_id_clears_all_three_stores() {
        let mut denoise = AiDenoiseParams {
            mask_id: Some(2),
            mask_ids: vec![1, 2, 3],
            mask_opacities: HashMap::from([(1, 0.5), (2, 0.75), (3, 1.0)]),
            ..Default::default()
        };
        denoise.remove_mask_id(2);
        assert_eq!(denoise.mask_ids, vec![1, 3]);
        assert_eq!(denoise.mask_id, None, "legacy id cleared when it matches");
        assert!(!denoise.mask_opacities.contains_key(&2));
        assert_eq!(denoise.mask_opacity(1), 0.5);

        // Removing an absent id is a no-op; removing the legacy-only id works.
        denoise.remove_mask_id(99);
        assert_eq!(denoise.mask_ids, vec![1, 3]);
        denoise.mask_id = Some(1);
        denoise.remove_mask_id(1);
        assert_eq!(denoise.mask_id, None);
        assert_eq!(denoise.mask_ids, vec![3]);

        let mut sharpen = AiSharpenParams {
            mask_id: Some(5),
            mask_ids: vec![5],
            mask_opacities: HashMap::from([(5, 0.3)]),
            ..Default::default()
        };
        sharpen.remove_mask_id(5);
        assert!(sharpen.mask_ids.is_empty());
        assert_eq!(sharpen.mask_id, None);
        assert!(sharpen.mask_opacities.is_empty());
    }

    #[test]
    fn eval_tone_curve_edge_cases_stay_in_unit_range() {
        // Empty curve is the identity (with x clamped).
        assert_eq!(eval_tone_curve(&[], 0.25), 0.25);
        assert_eq!(eval_tone_curve(&[], -1.0), 0.0);
        assert_eq!(eval_tone_curve(&[], 2.0), 1.0);

        // Single point is a constant at its clamped y.
        assert_eq!(eval_tone_curve(&[[0.5, 0.3]], 0.0), 0.3);
        assert_eq!(eval_tone_curve(&[[0.5, 0.3]], 1.0), 0.3);
        assert_eq!(eval_tone_curve(&[[0.5, 2.0]], 0.5), 1.0);
        assert_eq!(eval_tone_curve(&[[0.5, -1.0]], 0.5), 0.0);

        // Outside the control range the end values hold.
        let curve = [[0.2, 0.1], [0.8, 0.9]];
        assert_eq!(eval_tone_curve(&curve, 0.0), 0.1);
        assert_eq!(eval_tone_curve(&curve, 1.0), 0.9);

        // Exact knots evaluate to their y (Catmull-Rom passes through knots).
        let knots = [[0.0, 0.0], [0.5, 0.25], [1.0, 1.0]];
        assert!((eval_tone_curve(&knots, 0.5) - 0.25).abs() < 1e-6);

        // A steep S-curve never overshoots outside 0..=1 on a dense sweep.
        let steep = [[0.0, 0.0], [0.4, 0.05], [0.6, 0.95], [1.0, 1.0]];
        for i in 0..=100 {
            let y = eval_tone_curve(&steep, i as f32 / 100.0);
            assert!((0.0..=1.0).contains(&y), "x={i}% y={y}");
        }
    }

    #[test]
    fn bake_tone_curve_lut_sorts_input_and_matches_eval() {
        // Reversed identity points still bake to an approximately-identity,
        // monotonic LUT (Catmull-Rom deviates slightly from linear mid-segment).
        let lut = bake_tone_curve_lut(&[[1.0, 1.0], [0.0, 0.0]]);
        assert_eq!(lut[0], 0.0);
        assert_eq!(lut[255], 1.0);
        let max_deviation = lut
            .iter()
            .enumerate()
            .map(|(i, slot)| (slot - i as f32 / 255.0).abs())
            .fold(0.0f32, f32::max);
        assert!(max_deviation < 0.05, "max deviation from identity: {max_deviation}");
        assert!(lut.windows(2).all(|w| w[1] >= w[0]));

        let curve = [[0.0, 0.1], [0.5, 0.4], [1.0, 0.9]];
        let lut = bake_tone_curve_lut(&curve);
        assert!((lut[0] - 0.1).abs() < 1e-6);
        assert!((lut[255] - 0.9).abs() < 1e-6);
        assert!((lut[128] - eval_tone_curve(&curve, 128.0 / 255.0)).abs() < 1e-6);
        // Monotonic input stays monotonic in the LUT.
        assert!(lut.windows(2).all(|w| w[1] >= w[0] - 1e-6));
    }

    #[test]
    fn combine_tone_curve_composition_and_ai_fields_untouched() {
        let identity = vec![[0.0, 0.0], [1.0, 1.0]];
        let lift = vec![[0.0, 0.2], [1.0, 1.0]];

        // Global custom + delta identity keeps the global curve.
        let global = DevelopParams {
            tone_curve: lift.clone(),
            ..Default::default()
        };
        let delta_identity = DevelopParams {
            tone_curve: identity.clone(),
            ..Default::default()
        };
        assert_eq!(
            combine_develop_params(&global, &delta_identity).tone_curve,
            lift
        );

        // Global identity + delta custom adopts the delta curve.
        let global_identity = DevelopParams {
            tone_curve: identity.clone(),
            ..Default::default()
        };
        let delta_custom = DevelopParams {
            tone_curve: vec![[0.0, 0.0], [0.5, 0.25], [1.0, 1.0]],
            ..Default::default()
        };
        assert_eq!(
            combine_develop_params(&global_identity, &delta_custom).tone_curve,
            delta_custom.tone_curve
        );

        // Both custom: the composed curve approximates delta(global(x)).
        let both = combine_develop_params(&global, &delta_custom);
        assert_eq!(both.tone_curve.len(), 17);
        let expected_at_half = eval_tone_curve(
            &delta_custom.tone_curve,
            eval_tone_curve(&lift, 0.5),
        );
        let composed_at_half = eval_tone_curve(&both.tone_curve, 0.5);
        assert!(
            (composed_at_half - expected_at_half).abs() < 0.02,
            "composed {composed_at_half} vs expected {expected_at_half}"
        );

        // AI fields are not combined: the global settings pass through.
        let mut global_ai = DevelopParams::default();
        global_ai.ai_denoise.enabled = true;
        global_ai.ai_denoise.strength = 0.9;
        let mut delta_ai = DevelopParams::default();
        delta_ai.ai_denoise.enabled = false;
        delta_ai.ai_denoise.strength = 0.1;
        let combined = combine_develop_params(&global_ai, &delta_ai);
        assert!(combined.ai_denoise.enabled);
        assert_eq!(combined.ai_denoise.strength, 0.9);
    }

    #[test]
    fn combine_white_balance_is_relative_to_5500_and_clamped() {
        // Delta temperature is relative: 5500 + (6500 - 5500) = 6500.
        let global = DevelopParams::default();
        let mut delta = DevelopParams::default();
        delta.white_balance.temperature = 6500.0;
        let combined = combine_develop_params(&global, &delta);
        assert_eq!(combined.white_balance.temperature, 6500.0);

        // Default delta (5500) leaves the global temperature unchanged.
        let mut warm = DevelopParams::default();
        warm.white_balance.temperature = 4200.0;
        let combined = combine_develop_params(&warm, &DevelopParams::default());
        assert_eq!(combined.white_balance.temperature, 4200.0);

        // Extreme deltas clamp to the 2000..=12000 display range.
        let mut hot = DevelopParams::default();
        hot.white_balance.temperature = 12_000.0;
        let mut delta_hot = DevelopParams::default();
        delta_hot.white_balance.temperature = 12_000.0;
        assert_eq!(
            combine_develop_params(&hot, &delta_hot).white_balance.temperature,
            12_000.0
        );
        let mut cold = DevelopParams::default();
        cold.white_balance.temperature = 2000.0;
        let mut delta_cold = DevelopParams::default();
        delta_cold.white_balance.temperature = 2000.0;
        assert_eq!(
            combine_develop_params(&cold, &delta_cold).white_balance.temperature,
            2000.0
        );
    }

    #[test]
    fn color_label_xmp_strings_roundtrip_and_tolerate_case_and_space() {
        for (label, xmp) in [
            (ColorLabel::Red, "red"),
            (ColorLabel::Yellow, "Yellow"),
            (ColorLabel::Green, "GREEN"),
            (ColorLabel::Blue, "blue"),
            (ColorLabel::Purple, "magenta"),
            (ColorLabel::Purple, "Purple"),
        ] {
            assert_eq!(ColorLabel::from_xmp_str(xmp), Some(label));
        }
        // Canonical XMP spellings round-trip through as_xmp_str.
        for label in [
            ColorLabel::Red,
            ColorLabel::Yellow,
            ColorLabel::Green,
            ColorLabel::Blue,
            ColorLabel::Purple,
        ] {
            assert_eq!(ColorLabel::from_xmp_str(label.as_xmp_str()), Some(label));
        }
        assert_eq!(ColorLabel::Purple.as_xmp_str(), "Purple");
        assert_eq!(
            ColorLabel::from_xmp_str("  green  "),
            Some(ColorLabel::Green),
            "surrounding whitespace tolerated"
        );
        for unknown in ["", "orange", "pick", "none"] {
            assert_eq!(ColorLabel::from_xmp_str(unknown), None, "{unknown:?}");
        }
    }

    #[test]
    fn clamp_crop_region_no_region_and_zero_dims_are_noops() {
        let mut crop = CropParams::default();
        let before = crop.clone();
        clamp_crop_region_to_transform(&mut crop, 6000, 4000);
        assert_eq!(crop, before, "no region -> nothing to clamp");

        let mut cropped = CropParams {
            region: Some(CropRegion {
                x: 0.1,
                y: 0.1,
                width: 0.5,
                height: 0.5,
            }),
            rotation_degrees: 45.0,
            ..Default::default()
        };
        let before = cropped.clone();
        clamp_crop_region_to_transform(&mut cropped, 0, 4000);
        assert_eq!(cropped, before, "zero width -> unchanged");
        clamp_crop_region_to_transform(&mut cropped, 6000, 0);
        assert_eq!(cropped, before, "zero height -> unchanged");
    }

    #[test]
    fn clamp_crop_region_identity_transform_stays_put() {
        let mut crop = CropParams {
            region: Some(CropRegion {
                x: 0.25,
                y: 0.25,
                width: 0.5,
                height: 0.5,
            }),
            ..Default::default()
        };
        let before = crop.clone();
        clamp_crop_region_to_transform(&mut crop, 6000, 4000);
        assert_eq!(crop, before, "an interior region fits the identity transform");
    }

    #[test]
    fn clamp_crop_region_rotated_full_frame_shrinks_and_is_idempotent() {
        let mut crop = CropParams {
            region: Some(CropRegion {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 1.0,
            }),
            rotation_degrees: 45.0,
            ..Default::default()
        };
        clamp_crop_region_to_transform(&mut crop, 1000, 1000);
        let region = crop.region.as_ref().expect("region retained");
        assert!(region.width > 0.5 && region.width < 0.75, "width {}", region.width);
        assert!((region.width - region.height).abs() < 1e-6, "square shrinks evenly");
        assert!((region.x + region.width * 0.5 - 0.5).abs() < 1e-6, "center preserved");

        // Clamping an already-fitting region is stable.
        let settled = crop.clone();
        clamp_crop_region_to_transform(&mut crop, 1000, 1000);
        assert_eq!(crop, settled);
    }
}
