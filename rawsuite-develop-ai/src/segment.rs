use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use ort::session::Session;
use ort::value::Tensor;
use sha2::{Digest, Sha256};

pub const SEGMENTATION_MODEL_ID: &str =
    "MobileSAM-TinyViT@f706ad9c4eb7f219c00d9050e46328518ffb65d2";
pub const SEGMENTATION_ENCODER_FILE: &str = "mobile-sam-encoder.onnx";
pub const SEGMENTATION_DECODER_FILE: &str = "mobile-sam-decoder.onnx";
pub const SEGMENTATION_ENCODER_SHA256: &str =
    "8c1494f7dc70b61b15bc7ab8e4291804d47294d881da137b099b04c1776535dd";
pub const SEGMENTATION_DECODER_SHA256: &str =
    "23c11087a0c1930d863ba37fdf0f2b0080f5a94269191f679ffd16b8415f0a38";

const MODEL_INPUT_SIZE: usize = 1024;
const MODEL_MASK_INPUT_SIZE: usize = 256;

struct Segmenter {
    _environment: ort::environment::Environment,
    encoder: Session,
    decoder: Session,
    mask_output_index: usize,
}

impl Segmenter {
    fn load(encoder_path: &Path, decoder_path: &Path) -> Result<Self, String> {
        verify_model(encoder_path, SEGMENTATION_ENCODER_SHA256)?;
        verify_model(decoder_path, SEGMENTATION_DECODER_SHA256)?;
        let runtime_path = encoder_path.with_file_name("onnxruntime.dll");
        let environment = ort::init_from(&runtime_path)
            .map_err(|error| {
                format!(
                    "Unable to load ONNX Runtime from {}: {error}",
                    runtime_path.display()
                )
            })?
            .with_name("RawSuite Develop Segmentation")
            .build()
            .map_err(|error| format!("Unable to initialize segmentation runtime: {error}"))?;

        let threads = std::thread::available_parallelism()
            .map(|count| count.get().min(4))
            .unwrap_or(4);
        let encoder = Session::builder(&environment)
            .map_err(|error| format!("Unable to create segmentation encoder: {error}"))?
            .with_intra_threads(threads)
            .map_err(|error| format!("Unable to configure segmentation encoder: {error}"))?
            .commit_from_file(encoder_path)
            .map_err(|error| format!("Unable to load segmentation encoder: {error}"))?;
        let decoder = Session::builder(&environment)
            .map_err(|error| format!("Unable to create segmentation decoder: {error}"))?
            .with_intra_threads(threads)
            .map_err(|error| format!("Unable to configure segmentation decoder: {error}"))?
            .commit_from_file(decoder_path)
            .map_err(|error| format!("Unable to load segmentation decoder: {error}"))?;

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
            _environment: environment,
            encoder,
            decoder,
            mask_output_index,
        })
    }

    fn segment(
        &mut self,
        rgb: &[f32],
        width: u32,
        height: u32,
        point_uv: [f32; 2],
        cancel: &AtomicBool,
    ) -> Result<Vec<u8>, String> {
        let pixel_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| "Segmentation image dimensions overflow".to_string())?;
        if width == 0 || height == 0 || rgb.len() != pixel_count.saturating_mul(3) {
            return Err("Segmentation received an invalid RGB image".into());
        }
        if point_uv
            .iter()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        {
            return Err("Segmentation point is outside the image".into());
        }
        if rgb.iter().any(|value| !value.is_finite()) {
            return Err("Segmentation input contains non-finite pixels".into());
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("Segmentation cancelled".into());
        }

        let scale = MODEL_INPUT_SIZE as f32 / width.max(height) as f32;
        let resized_width = ((width as f32 * scale).round() as usize).clamp(1, MODEL_INPUT_SIZE);
        let resized_height = ((height as f32 * scale).round() as usize).clamp(1, MODEL_INPUT_SIZE);
        let exposure_scale = rgb.iter().copied().fold(1.0_f32, f32::max);
        let image = resize_linear_rgb_to_srgb(
            rgb,
            width as usize,
            height as usize,
            resized_width,
            resized_height,
            exposure_scale,
        );
        let image_tensor =
            Tensor::from_array(([resized_height, resized_width, 3], image.into_boxed_slice()))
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
        let coords = [
            point_uv[0] * width as f32 * (resized_width as f32 / width as f32),
            point_uv[1] * height as f32 * (resized_height as f32 / height as f32),
            0.0,
            0.0,
        ];
        let points = Tensor::from_array(([1_usize, 2, 2], coords.to_vec().into_boxed_slice()))
            .map_err(|error| format!("Unable to prepare segmentation point: {error}"))?;
        let labels = Tensor::from_array(([1_usize, 2], vec![1.0_f32, -1.0].into_boxed_slice()))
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
                "image_embeddings" => &encoder_outputs[embedding_index],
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

static SEGMENTER: OnceLock<Mutex<Option<Segmenter>>> = OnceLock::new();

pub fn segment_point_linear_rgb(
    encoder_path: &Path,
    decoder_path: &Path,
    rgb: &[f32],
    width: u32,
    height: u32,
    point_uv: [f32; 2],
    cancel: &AtomicBool,
) -> Result<Vec<u8>, String> {
    let segmenter = SEGMENTER.get_or_init(|| Mutex::new(None));
    let mut segmenter = segmenter
        .lock()
        .map_err(|_| "Segmentation runtime lock was poisoned".to_string())?;
    if segmenter.is_none() {
        *segmenter = Some(Segmenter::load(encoder_path, decoder_path)?);
    }
    segmenter
        .as_mut()
        .expect("segmenter initialized")
        .segment(rgb, width, height, point_uv, cancel)
}

fn require_input(session: &Session, name: &str) -> Result<(), String> {
    if session.inputs().iter().any(|input| input.name() == name) {
        Ok(())
    } else {
        Err(format!("Segmentation model is missing the '{name}' input"))
    }
}

fn verify_model(path: &Path, expected_digest: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|error| {
        format!(
            "Unable to read segmentation model {}: {error}",
            path.display()
        )
    })?;
    let digest = format!("{:x}", Sha256::digest(&bytes));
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
}
