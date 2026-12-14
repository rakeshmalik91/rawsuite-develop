use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use ort::session::Session;
use ort::value::Tensor;
use sha2::{Digest, Sha256};

use crate::{create_ort_session_with_ep, ort_environment};

pub const SEGMENTATION_MODEL_ID: &str =
    "MobileSAM-TinyViT@f706ad9c4eb7f219c00d9050e46328518ffb65d2";
pub const SEGMENTATION_ENCODER_FILE: &str = "mobile-sam-encoder.onnx";
pub const SEGMENTATION_DECODER_FILE: &str = "mobile-sam-decoder.onnx";
pub const SEGMENTATION_ENCODER_SHA256: &str =
    "8c1494f7dc70b61b15bc7ab8e4291804d47294d881da137b099b04c1776535dd";
pub const SEGMENTATION_DECODER_SHA256: &str =
    "23c11087a0c1930d863ba37fdf0f2b0080f5a94269191f679ffd16b8415f0a38";
pub const SEMANTIC_MODEL_ID: &str =
    "openmmlab/upernet-swin-small@bbf0728d41ee1595c6add925c233c5780a26c126";
pub const SEMANTIC_MODEL_FILE: &str = "upernet-ade20k-swin-small.onnx";
pub const SEMANTIC_MODEL_SHA256: &str =
    "e712007be96da4d47feaefbb83041d7dcb7c760ac4f33cd3514b6c1eccf012eb";

const MODEL_INPUT_SIZE: usize = 1024;
const MODEL_MASK_INPUT_SIZE: usize = 256;
const SEMANTIC_INPUT_SIZE: usize = 512;
const SEMANTIC_CLASS_COUNT: usize = 150;
const SEMANTIC_SKY_CLASS: usize = 2;
const SEMANTIC_BACKGROUND_CLASSES: &[usize] = &[
    0, 2, 3, 4, 5, 6, 9, 11, 13, 16, 21, 26, 29, 34, 46, 52, 54, 60, 68, 91, 94, 113, 128,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SemanticMaskTarget {
    Sky,
    Subject,
    Background,
}

impl SemanticMaskTarget {
    pub fn label(self) -> &'static str {
        match self {
            Self::Sky => "Sky",
            Self::Subject => "Subject",
            Self::Background => "Background",
        }
    }
}

struct CachedImageEmbeddings {
    fingerprint: u64,
    width: u32,
    height: u32,
    resized_width: usize,
    resized_height: usize,
    shape: Vec<usize>,
    data: Vec<f32>,
}

fn rgb_fingerprint(width: u32, height: u32, rgb: &[f32]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x100000001b3);
    };
    mix(&mut hash, width as u64);
    mix(&mut hash, height as u64);
    mix(&mut hash, rgb.len() as u64);
    for &sample in rgb {
        mix(&mut hash, sample.to_bits() as u64);
    }
    hash
}

struct Segmenter {
    encoder: Session,
    decoder: Session,
    mask_output_index: usize,
    cached_embeddings: Option<CachedImageEmbeddings>,
}

struct SemanticSegmenter {
    session: Session,
}

impl SemanticSegmenter {
    fn load(model_path: &Path, allow_directml: bool) -> Result<Self, String> {
        verify_model(model_path, SEMANTIC_MODEL_SHA256)?;
        let runtime_path = crate::onnxruntime_lib_path(model_path);
        let environment = ort_environment(&runtime_path)?;
        let session = create_ort_session_with_ep(
            environment,
            model_path,
            "semantic segmentation",
            allow_directml,
        )?;
        require_input(&session, "pixel_values")?;
        if !session
            .outputs()
            .iter()
            .any(|output| output.name() == "logits")
        {
            return Err("Semantic segmentation model is missing its 'logits' output".into());
        }
        Ok(Self { session })
    }

    fn segment(
        &mut self,
        rgb: &[f32],
        width: u32,
        height: u32,
        target: SemanticMaskTarget,
        cancel: &AtomicBool,
    ) -> Result<Vec<u8>, String> {
        let pixel_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| "Semantic segmentation image dimensions overflow".to_string())?;
        if width == 0 || height == 0 || rgb.len() != pixel_count.saturating_mul(3) {
            return Err("Semantic segmentation received an invalid RGB image".into());
        }
        if rgb.iter().any(|value| !value.is_finite()) {
            return Err("Semantic segmentation input contains non-finite pixels".into());
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("Semantic segmentation cancelled".into());
        }

        let exposure_scale = rgb.iter().copied().fold(1.0_f32, f32::max);
        let srgb = resize_linear_rgb_to_srgb(
            rgb,
            width as usize,
            height as usize,
            SEMANTIC_INPUT_SIZE,
            SEMANTIC_INPUT_SIZE,
            exposure_scale,
        );
        let plane_size = SEMANTIC_INPUT_SIZE * SEMANTIC_INPUT_SIZE;
        let means = [0.485_f32, 0.456, 0.406];
        let stds = [0.229_f32, 0.224, 0.225];
        let mut input = vec![0.0_f32; plane_size * 3];
        for pixel in 0..plane_size {
            for channel in 0..3 {
                input[channel * plane_size + pixel] =
                    (srgb[pixel * 3 + channel] / 255.0 - means[channel]) / stds[channel];
            }
        }
        let tensor = Tensor::from_array((
            [1_usize, 3, SEMANTIC_INPUT_SIZE, SEMANTIC_INPUT_SIZE],
            input.into_boxed_slice(),
        ))
        .map_err(|error| format!("Unable to prepare semantic segmentation input: {error}"))?;
        let output_index = self
            .session
            .outputs()
            .iter()
            .position(|output| output.name() == "logits")
            .ok_or_else(|| {
                "Semantic segmentation model is missing its 'logits' output".to_string()
            })?;
        let outputs = self
            .session
            .run(ort::inputs!["pixel_values" => tensor])
            .map_err(|error| format!("Semantic segmentation inference failed: {error}"))?;
        if cancel.load(Ordering::Relaxed) {
            return Err("Semantic segmentation cancelled".into());
        }
        let (shape, logits) = outputs[output_index]
            .try_extract_tensor::<f32>()
            .map_err(|error| format!("Unable to read semantic segmentation logits: {error}"))?;
        if shape.len() != 4
            || shape[0] != 1
            || shape[1] != SEMANTIC_CLASS_COUNT as i64
            || shape[2] <= 0
            || shape[3] <= 0
            || logits.len() != SEMANTIC_CLASS_COUNT * shape[2] as usize * shape[3] as usize
        {
            return Err(
                "Semantic segmentation model returned unsupported logits dimensions".into(),
            );
        }
        let logits_width = shape[3] as usize;
        let logits_height = shape[2] as usize;
        let class_plane = logits_width * logits_height;
        let mut coverage = vec![0.0_f32; class_plane];
        for pixel in 0..class_plane {
            let max_logit = (0..SEMANTIC_CLASS_COUNT)
                .map(|class| logits[class * class_plane + pixel])
                .fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.0_f32;
            let mut selected = 0.0_f32;
            for class in 0..SEMANTIC_CLASS_COUNT {
                let probability = (logits[class * class_plane + pixel] - max_logit).exp();
                total += probability;
                let is_selected = match target {
                    SemanticMaskTarget::Sky => class == SEMANTIC_SKY_CLASS,
                    SemanticMaskTarget::Subject => !SEMANTIC_BACKGROUND_CLASSES.contains(&class),
                    SemanticMaskTarget::Background => SEMANTIC_BACKGROUND_CLASSES.contains(&class),
                };
                if is_selected {
                    selected += probability;
                }
            }
            coverage[pixel] = selected / total.max(f32::MIN_POSITIVE);
        }
        let coverage = resize_plane(
            &coverage,
            logits_width,
            logits_height,
            width as usize,
            height as usize,
        );
        Ok(coverage
            .into_iter()
            .map(semantic_probability_to_coverage_u8)
            .collect())
    }
}

fn semantic_probability_to_coverage_u8(probability: f32) -> u8 {
    let crisp = ((probability - 0.5) * 64.0 + 0.5).clamp(0.0, 1.0);
    (crisp * 255.0).round() as u8
}

impl Segmenter {
    fn load(
        encoder_path: &Path,
        decoder_path: &Path,
        allow_directml: bool,
    ) -> Result<Self, String> {
        verify_model(encoder_path, SEGMENTATION_ENCODER_SHA256)?;
        verify_model(decoder_path, SEGMENTATION_DECODER_SHA256)?;
        let runtime_path = crate::onnxruntime_lib_path(encoder_path);
        let environment = ort_environment(&runtime_path)?;

        let encoder = create_ort_session_with_ep(
            environment,
            encoder_path,
            "segmentation encoder",
            allow_directml,
        )?;
        let decoder = create_ort_session_with_ep(
            environment,
            decoder_path,
            "segmentation decoder",
            allow_directml,
        )?;

        require_input(&encoder, "input_image")?;
        require_input(&decoder, "point_coords")?;
        require_input(&decoder, "point_labels")?;
        require_input(&decoder, "mask_input")?;
        require_input(&decoder, "has_mask_input")?;
        require_input(&decoder, "orig_im_size")?;
        let mask_output_index = decoder
            .outputs()
            .iter()
            .position(|output| output.name() == "masks")
            .ok_or_else(|| "Segmentation decoder is missing its 'masks' output".to_string())?;
        if !encoder
            .outputs()
            .iter()
            .any(|output| output.name() == "image_embeddings")
        {
            return Err("Segmentation encoder is missing image embeddings".into());
        }

        Ok(Self {
            encoder,
            decoder,
            mask_output_index,
            cached_embeddings: None,
        })
    }

    fn segment(
        &mut self,
        rgb: &[f32],
        width: u32,
        height: u32,
        points_uv: &[[f32; 2]],
        cancel: &AtomicBool,
    ) -> Result<Vec<u8>, String> {
        let pixel_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| "Segmentation image dimensions overflow".to_string())?;
        if width == 0 || height == 0 || rgb.len() != pixel_count.saturating_mul(3) {
            return Err("Segmentation received an invalid RGB image".into());
        }
        if points_uv.is_empty()
            || points_uv.iter().any(|pt| {
                pt.iter()
                    .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
            })
        {
            return Err("Segmentation point is outside the image".into());
        }
        if rgb.iter().any(|value| !value.is_finite()) {
            return Err("Segmentation input contains non-finite pixels".into());
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("Segmentation cancelled".into());
        }

        let fingerprint = rgb_fingerprint(width, height, rgb);
        let cache_hit = self
            .cached_embeddings
            .as_ref()
            .is_some_and(|cached| {
                cached.fingerprint == fingerprint
                    && cached.width == width
                    && cached.height == height
            });
        if !cache_hit {
            let scale = MODEL_INPUT_SIZE as f32 / width.max(height) as f32;
            let resized_width =
                ((width as f32 * scale).round() as usize).clamp(1, MODEL_INPUT_SIZE);
            let resized_height =
                ((height as f32 * scale).round() as usize).clamp(1, MODEL_INPUT_SIZE);
            let exposure_scale = rgb.iter().copied().fold(1.0_f32, f32::max);
            let image = resize_linear_rgb_to_srgb(
                rgb,
                width as usize,
                height as usize,
                resized_width,
                resized_height,
                exposure_scale,
            );
            let image_tensor = Tensor::from_array((
                [resized_height, resized_width, 3],
                image.into_boxed_slice(),
            ))
            .map_err(|error| format!("Unable to prepare segmentation input: {error}"))?;
            let embedding_index = self
                .encoder
                .outputs()
                .iter()
                .position(|output| output.name() == "image_embeddings")
                .ok_or_else(|| "Segmentation encoder is missing image embeddings".to_string())?;
            let encoder_outputs = self
                .encoder
                .run(ort::inputs!["input_image" => image_tensor])
                .map_err(|error| format!("Segmentation image encoding failed: {error}"))?;
            if cancel.load(Ordering::Relaxed) {
                return Err("Segmentation cancelled".into());
            }
            let (emb_shape, emb_data) = encoder_outputs[embedding_index]
                .try_extract_tensor::<f32>()
                .map_err(|error| {
                    format!("Unable to read segmentation image embeddings: {error}")
                })?;
            let shape: Vec<usize> = emb_shape.iter().map(|&d| d.max(0) as usize).collect();
            self.cached_embeddings = Some(CachedImageEmbeddings {
                fingerprint,
                width,
                height,
                resized_width,
                resized_height,
                shape,
                data: emb_data.to_vec(),
            });
        }

        let cached = self
            .cached_embeddings
            .as_ref()
            .expect("cached embeddings populated");
        let resized_width = cached.resized_width;
        let resized_height = cached.resized_height;
        let embeddings_tensor = Tensor::from_array((
            cached.shape.clone(),
            cached.data.clone().into_boxed_slice(),
        ))
        .map_err(|error| format!("Unable to prepare cached segmentation embeddings: {error}"))?;

        let prompt_count = points_uv.len() + 1;
        let mut coords = Vec::with_capacity(prompt_count * 2);
        let mut labels_vec = Vec::with_capacity(prompt_count);
        for pt in points_uv {
            coords.push(pt[0] * resized_width as f32);
            coords.push(pt[1] * resized_height as f32);
            labels_vec.push(1.0_f32);
        }
        // SAM decoders expect a trailing padding point with label -1.
        coords.push(0.0);
        coords.push(0.0);
        labels_vec.push(-1.0_f32);
        let points = Tensor::from_array(([1_usize, prompt_count, 2], coords.into_boxed_slice()))
            .map_err(|error| format!("Unable to prepare segmentation point: {error}"))?;
        let labels = Tensor::from_array(([1_usize, prompt_count], labels_vec.into_boxed_slice()))
            .map_err(|error| format!("Unable to prepare segmentation labels: {error}"))?;
        let mask_input = Tensor::from_array((
            [1_usize, 1, MODEL_MASK_INPUT_SIZE, MODEL_MASK_INPUT_SIZE],
            vec![0.0_f32; MODEL_MASK_INPUT_SIZE * MODEL_MASK_INPUT_SIZE].into_boxed_slice(),
        ))
        .map_err(|error| format!("Unable to prepare segmentation mask input: {error}"))?;
        let has_mask_input = Tensor::from_array(([1_usize], vec![0.0_f32].into_boxed_slice()))
            .map_err(|error| format!("Unable to prepare segmentation mask flag: {error}"))?;
        let original_size = Tensor::from_array((
            [2_usize],
            vec![height as f32, width as f32].into_boxed_slice(),
        ))
        .map_err(|error| format!("Unable to prepare segmentation image size: {error}"))?;
        let decoder_outputs = self
            .decoder
            .run(ort::inputs![
                "image_embeddings" => embeddings_tensor,
                "point_coords" => points,
                "point_labels" => labels,
                "mask_input" => mask_input,
                "has_mask_input" => has_mask_input,
                "orig_im_size" => original_size,
            ])
            .map_err(|error| format!("Segmentation point decoding failed: {error}"))?;
        if cancel.load(Ordering::Relaxed) {
            return Err("Segmentation cancelled".into());
        }
        let (shape, mask_data) = decoder_outputs[self.mask_output_index]
            .try_extract_tensor::<f32>()
            .map_err(|error| format!("Unable to read segmentation mask output: {error}"))?;
        if shape.len() < 2 {
            return Err("Segmentation model returned a mask with invalid dimensions".into());
        }
        let mask_height = shape[shape.len() - 2] as usize;
        let mask_width = shape[shape.len() - 1] as usize;
        if mask_width == 0
            || mask_height == 0
            || mask_data.len() != mask_width.saturating_mul(mask_height)
        {
            return Err("Segmentation model returned an unsupported mask output shape".into());
        }

        let logits = resize_plane(
            mask_data,
            mask_width,
            mask_height,
            width as usize,
            height as usize,
        );
        Ok(logits
            .into_iter()
            .map(|logit| {
                let coverage = 1.0 / (1.0 + (-logit).exp());
                (coverage * 255.0).round() as u8
            })
            .collect())
    }
}

static SEGMENTER: OnceLock<Mutex<Option<(bool, Segmenter)>>> = OnceLock::new();
static SEMANTIC_SEGMENTER: OnceLock<Mutex<Option<(bool, SemanticSegmenter)>>> = OnceLock::new();

pub fn segment_point_linear_rgb(
    encoder_path: &Path,
    decoder_path: &Path,
    rgb: &[f32],
    width: u32,
    height: u32,
    point_uv: [f32; 2],
    cancel: &AtomicBool,
) -> Result<Vec<u8>, String> {
    segment_points_linear_rgb_with_ep(
        encoder_path,
        decoder_path,
        rgb,
        width,
        height,
        &[point_uv],
        true,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn segment_point_linear_rgb_with_ep(
    encoder_path: &Path,
    decoder_path: &Path,
    rgb: &[f32],
    width: u32,
    height: u32,
    point_uv: [f32; 2],
    allow_directml: bool,
    cancel: &AtomicBool,
) -> Result<Vec<u8>, String> {
    segment_points_linear_rgb_with_ep(
        encoder_path,
        decoder_path,
        rgb,
        width,
        height,
        &[point_uv],
        allow_directml,
        cancel,
    )
}

pub fn segment_points_linear_rgb(
    encoder_path: &Path,
    decoder_path: &Path,
    rgb: &[f32],
    width: u32,
    height: u32,
    points_uv: &[[f32; 2]],
    cancel: &AtomicBool,
) -> Result<Vec<u8>, String> {
    segment_points_linear_rgb_with_ep(
        encoder_path,
        decoder_path,
        rgb,
        width,
        height,
        points_uv,
        true,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn segment_points_linear_rgb_with_ep(
    encoder_path: &Path,
    decoder_path: &Path,
    rgb: &[f32],
    width: u32,
    height: u32,
    points_uv: &[[f32; 2]],
    allow_directml: bool,
    cancel: &AtomicBool,
) -> Result<Vec<u8>, String> {
    let segmenter = SEGMENTER.get_or_init(|| Mutex::new(None));
    let mut segmenter = segmenter
        .lock()
        .map_err(|_| "Segmentation runtime lock was poisoned".to_string())?;
    if segmenter
        .as_ref()
        .is_none_or(|(cached_dml, _)| *cached_dml != allow_directml)
    {
        *segmenter = Some((
            allow_directml,
            Segmenter::load(encoder_path, decoder_path, allow_directml)?,
        ));
    }
    segmenter
        .as_mut()
        .expect("segmenter initialized")
        .1
        .segment(rgb, width, height, points_uv, cancel)
}

pub fn segment_semantic_linear_rgb(
    model_path: &Path,
    rgb: &[f32],
    width: u32,
    height: u32,
    target: SemanticMaskTarget,
    cancel: &AtomicBool,
) -> Result<Vec<u8>, String> {
    segment_semantic_linear_rgb_with_ep(model_path, rgb, width, height, target, true, cancel)
}

pub fn segment_semantic_linear_rgb_with_ep(
    model_path: &Path,
    rgb: &[f32],
    width: u32,
    height: u32,
    target: SemanticMaskTarget,
    allow_directml: bool,
    cancel: &AtomicBool,
) -> Result<Vec<u8>, String> {
    let segmenter = SEMANTIC_SEGMENTER.get_or_init(|| Mutex::new(None));
    let mut segmenter = segmenter
        .lock()
        .map_err(|_| "Semantic segmentation runtime lock was poisoned".to_string())?;
    if segmenter
        .as_ref()
        .is_none_or(|(cached_dml, _)| *cached_dml != allow_directml)
    {
        *segmenter = Some((
            allow_directml,
            SemanticSegmenter::load(model_path, allow_directml)?,
        ));
    }
    segmenter
        .as_mut()
        .expect("semantic segmenter initialized")
        .1
        .segment(rgb, width, height, target, cancel)
}

fn require_input(session: &Session, name: &str) -> Result<(), String> {
    if session.inputs().iter().any(|input| input.name() == name) {
        Ok(())
    } else {
        Err(format!("Segmentation model is missing the '{name}' input"))
    }
}

fn verify_model(path: &Path, expected_digest: &str) -> Result<(), String> {
    let file = std::fs::File::open(path).map_err(|error| {
        format!(
            "Unable to read segmentation model {}: {error}",
            path.display()
        )
    })?;
    let mut reader = std::io::BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = reader.read(&mut buffer).map_err(|error| {
            format!(
                "Unable to read segmentation model {}: {error}",
                path.display()
            )
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    let digest = format!("{:x}", hasher.finalize());
    if digest != expected_digest {
        return Err(format!(
            "Segmentation model checksum mismatch for {} (expected {expected_digest}, got {digest})",
            path.display()
        ));
    }
    Ok(())
}

fn resize_linear_rgb_to_srgb(
    rgb: &[f32],
    input_width: usize,
    input_height: usize,
    output_width: usize,
    output_height: usize,
    exposure_scale: f32,
) -> Vec<f32> {
    let mut output = vec![0.0; output_width * output_height * 3];
    for y in 0..output_height {
        let source_y = ((y as f32 + 0.5) * input_height as f32 / output_height as f32 - 0.5)
            .clamp(0.0, (input_height - 1) as f32);
        let y0 = source_y.floor() as usize;
        let y1 = (y0 + 1).min(input_height - 1);
        let fy = source_y - y0 as f32;
        for x in 0..output_width {
            let source_x = ((x as f32 + 0.5) * input_width as f32 / output_width as f32 - 0.5)
                .clamp(0.0, (input_width - 1) as f32);
            let x0 = source_x.floor() as usize;
            let x1 = (x0 + 1).min(input_width - 1);
            let fx = source_x - x0 as f32;
            for channel in 0..3 {
                let p00 = rgb[(y0 * input_width + x0) * 3 + channel];
                let p10 = rgb[(y0 * input_width + x1) * 3 + channel];
                let p01 = rgb[(y1 * input_width + x0) * 3 + channel];
                let p11 = rgb[(y1 * input_width + x1) * 3 + channel];
                let top = p00 * (1.0 - fx) + p10 * fx;
                let bottom = p01 * (1.0 - fx) + p11 * fx;
                let linear = ((top * (1.0 - fy) + bottom * fy) / exposure_scale).clamp(0.0, 1.0);
                output[(y * output_width + x) * 3 + channel] = linear_to_srgb(linear) * 255.0;
            }
        }
    }
    output
}

fn resize_plane(
    input: &[f32],
    input_width: usize,
    input_height: usize,
    output_width: usize,
    output_height: usize,
) -> Vec<f32> {
    let mut output = vec![0.0; output_width * output_height];
    for y in 0..output_height {
        let source_y = ((y as f32 + 0.5) * input_height as f32 / output_height as f32 - 0.5)
            .clamp(0.0, (input_height - 1) as f32);
        let y0 = source_y.floor() as usize;
        let y1 = (y0 + 1).min(input_height - 1);
        let fy = source_y - y0 as f32;
        for x in 0..output_width {
            let source_x = ((x as f32 + 0.5) * input_width as f32 / output_width as f32 - 0.5)
                .clamp(0.0, (input_width - 1) as f32);
            let x0 = source_x.floor() as usize;
            let x1 = (x0 + 1).min(input_width - 1);
            let fx = source_x - x0 as f32;
            let top = input[y0 * input_width + x0] * (1.0 - fx) + input[y0 * input_width + x1] * fx;
            let bottom =
                input[y1 * input_width + x0] * (1.0 - fx) + input[y1 * input_width + x1] * fx;
            output[y * output_width + x] = top * (1.0 - fy) + bottom * fy;
        }
    }
    output
}

fn linear_to_srgb(value: f32) -> f32 {
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segmentation_model_generates_a_point_prompted_mask() {
        let resources = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("rawsuite-develop-app")
            .join("resources")
            .join("ai");
        let encoder = resources.join(SEGMENTATION_ENCODER_FILE);
        let decoder = resources.join(SEGMENTATION_DECODER_FILE);
        let mut image = vec![0.0_f32; 128 * 96 * 3];
        for y in 24..72 {
            for x in 40..88 {
                let pixel = (y * 128 + x) * 3;
                image[pixel..pixel + 3].copy_from_slice(&[0.8, 0.2, 0.1]);
            }
        }
        let mask = segment_point_linear_rgb(
            &encoder,
            &decoder,
            &image,
            128,
            96,
            [0.5, 0.5],
            &AtomicBool::new(false),
        )
        .expect("point-prompted mask");
        assert_eq!(mask.len(), 128 * 96);
        assert!(mask.iter().any(|value| *value > 200));
        assert!(mask.iter().any(|value| *value < 50));
    }

    #[test]
    fn semantic_targets_include_sky_and_partition_subject_from_background() {
        assert_eq!(SemanticMaskTarget::Sky.label(), "Sky");
        assert_eq!(SemanticMaskTarget::Subject.label(), "Subject");
        assert_eq!(SemanticMaskTarget::Background.label(), "Background");
        assert!(SEMANTIC_BACKGROUND_CLASSES.contains(&SEMANTIC_SKY_CLASS));
        assert!(SEMANTIC_BACKGROUND_CLASSES.contains(&0));
        assert!(!SEMANTIC_BACKGROUND_CLASSES.contains(&12));
    }

    #[test]
    fn bundled_semantic_model_returns_source_sized_coverage() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("rawsuite-develop-app")
            .join("resources")
            .join("ai")
            .join(SEMANTIC_MODEL_FILE);
        let image = vec![0.2_f32; 64 * 48 * 3];
        let coverage = segment_semantic_linear_rgb(
            &model,
            &image,
            64,
            48,
            SemanticMaskTarget::Background,
            &AtomicBool::new(false),
        )
        .expect("bundled semantic segmentation model");
        assert_eq!(coverage.len(), 64 * 48);
    }

    #[test]
    fn semantic_probability_to_coverage_removes_soft_halo() {
        assert_eq!(semantic_probability_to_coverage_u8(0.45), 0);
        assert_eq!(semantic_probability_to_coverage_u8(0.55), 255);
        assert_eq!(semantic_probability_to_coverage_u8(0.50), 128);
    }

    #[test]
    fn segmentation_models_support_cpu_fallback_and_embedding_cache() {
        let resources = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("rawsuite-develop-app")
            .join("resources")
            .join("ai");
        let encoder = resources.join(SEGMENTATION_ENCODER_FILE);
        let decoder = resources.join(SEGMENTATION_DECODER_FILE);
        let semantic_model = resources.join(SEMANTIC_MODEL_FILE);

        let mut image = vec![0.0_f32; 128 * 96 * 3];
        for y in 24..72 {
            for x in 40..88 {
                let pixel = (y * 128 + x) * 3;
                image[pixel..pixel + 3].copy_from_slice(&[0.8, 0.2, 0.1]);
            }
        }

        // First call on CPU (allow_directml = false) populates encoder cache,
        // second call on the same image hits the cached embeddings.
        let mask_a = segment_point_linear_rgb_with_ep(
            &encoder,
            &decoder,
            &image,
            128,
            96,
            [0.5, 0.5],
            false,
            &AtomicBool::new(false),
        )
        .expect("CPU point segmentation first call");
        let mask_b = segment_point_linear_rgb_with_ep(
            &encoder,
            &decoder,
            &image,
            128,
            96,
            [0.5, 0.5],
            false,
            &AtomicBool::new(false),
        )
        .expect("CPU point segmentation cached call");
        assert_eq!(mask_a, mask_b);

        let semantic_cov = segment_semantic_linear_rgb_with_ep(
            &semantic_model,
            &image,
            128,
            96,
            SemanticMaskTarget::Subject,
            false,
            &AtomicBool::new(false),
        )
        .expect("CPU semantic segmentation");
        assert_eq!(semantic_cov.len(), 128 * 96);
    }

    #[test]
    fn segmentation_model_supports_multi_point_path_prompt() {
        let resources = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("rawsuite-develop-app")
            .join("resources")
            .join("ai");
        let encoder = resources.join(SEGMENTATION_ENCODER_FILE);
        let decoder = resources.join(SEGMENTATION_DECODER_FILE);

        let mut image = vec![0.0_f32; 128 * 96 * 3];
        for y in 24..72 {
            for x in 24..104 {
                let pixel = (y * 128 + x) * 3;
                image[pixel..pixel + 3].copy_from_slice(&[0.85, 0.25, 0.15]);
            }
        }
        let path_points = [[0.25, 0.5], [0.4, 0.5], [0.55, 0.5], [0.75, 0.5]];
        let mask = segment_points_linear_rgb(
            &encoder,
            &decoder,
            &image,
            128,
            96,
            &path_points,
            &AtomicBool::new(false),
        )
        .expect("multi-point path segmentation");
        assert_eq!(mask.len(), 128 * 96);
        assert!(mask.iter().any(|&v| v > 128));
    }
}
