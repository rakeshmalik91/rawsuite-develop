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
const MAX_BOUNDARY_TILES: usize = 10;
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
    // Strided sampling keeps hashing sub-millisecond even on 2048px+ proxies while detecting edits.
    let step = (rgb.len() / 8_192).max(1);
    for &sample in rgb.iter().step_by(step) {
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

    fn encode_image(
        &mut self,
        rgb: &[f32],
        width: u32,
        height: u32,
        exposure_scale: f32,
        fingerprint: u64,
        cancel: &AtomicBool,
    ) -> Result<CachedImageEmbeddings, String> {
        let scale = MODEL_INPUT_SIZE as f32 / width.max(height) as f32;
        let resized_width = ((width as f32 * scale).round() as usize).clamp(1, MODEL_INPUT_SIZE);
        let resized_height = ((height as f32 * scale).round() as usize).clamp(1, MODEL_INPUT_SIZE);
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
            .map_err(|error| format!("Unable to read segmentation image embeddings: {error}"))?;
        let shape: Vec<usize> = emb_shape.iter().map(|&d| d.max(0) as usize).collect();
        Ok(CachedImageEmbeddings {
            fingerprint,
            width,
            height,
            resized_width,
            resized_height,
            shape,
            data: emb_data.to_vec(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_logits(
        &mut self,
        cached: &CachedImageEmbeddings,
        width: u32,
        height: u32,
        pos_points_uv: &[[f32; 2]],
        neg_points_uv: &[[f32; 2]],
        low_res_mask_input: Option<&[f32]>,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>, String> {
        let resized_width = cached.resized_width;
        let resized_height = cached.resized_height;
        let embeddings_tensor = Tensor::from_array((
            cached.shape.clone(),
            cached.data.clone().into_boxed_slice(),
        ))
        .map_err(|error| format!("Unable to prepare cached segmentation embeddings: {error}"))?;

        let prompt_count = pos_points_uv.len() + neg_points_uv.len() + 1;
        let mut coords = Vec::with_capacity(prompt_count * 2);
        let mut labels_vec = Vec::with_capacity(prompt_count);
        for pt in pos_points_uv {
            coords.push(pt[0] * resized_width as f32);
            coords.push(pt[1] * resized_height as f32);
            labels_vec.push(1.0_f32);
        }
        for pt in neg_points_uv {
            coords.push(pt[0] * resized_width as f32);
            coords.push(pt[1] * resized_height as f32);
            labels_vec.push(0.0_f32);
        }
        // SAM decoders expect a trailing padding point with label -1.
        coords.push(0.0);
        coords.push(0.0);
        labels_vec.push(-1.0_f32);
        let points = Tensor::from_array(([1_usize, prompt_count, 2], coords.into_boxed_slice()))
            .map_err(|error| format!("Unable to prepare segmentation point: {error}"))?;
        let labels = Tensor::from_array(([1_usize, prompt_count], labels_vec.into_boxed_slice()))
            .map_err(|error| format!("Unable to prepare segmentation labels: {error}"))?;
        let (mask_data_in, has_mask_val) = if let Some(m) = low_res_mask_input {
            (m.to_vec(), 1.0_f32)
        } else {
            (
                vec![0.0_f32; MODEL_MASK_INPUT_SIZE * MODEL_MASK_INPUT_SIZE],
                0.0_f32,
            )
        };
        let mask_input = Tensor::from_array((
            [1_usize, 1, MODEL_MASK_INPUT_SIZE, MODEL_MASK_INPUT_SIZE],
            mask_data_in.into_boxed_slice(),
        ))
        .map_err(|error| format!("Unable to prepare segmentation mask input: {error}"))?;
        let has_mask_input = Tensor::from_array(([1_usize], vec![has_mask_val].into_boxed_slice()))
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

        Ok(resize_plane(
            mask_data,
            mask_width,
            mask_height,
            width as usize,
            height as usize,
        ))
    }

    fn segment(
        &mut self,
        rgb: &[f32],
        width: u32,
        height: u32,
        points_uv: &[[f32; 2]],
        sensitivity: f32,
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

        let exposure_scale = compute_exposure_white_point(rgb);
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
            let encoded =
                self.encode_image(rgb, width, height, exposure_scale, fingerprint, cancel)?;
            self.cached_embeddings = Some(encoded);
        }

        // Borrow cached embeddings out temporarily so `self` can run the decoder without cloning twice.
        let cached = self
            .cached_embeddings
            .take()
            .expect("cached embeddings populated");
        let pass1_res =
            self.decode_logits(&cached, width, height, points_uv, &[], None, cancel);
        self.cached_embeddings = Some(cached);
        let pass1_logits = pass1_res?;

        // Pass 2: zoomed boundary-tile MobileSAM refinement (preserves full-frame embedding cache).
        let sens = sensitivity.clamp(0.0, 1.0);
        let mut merged_logits = pass1_logits.clone();
        if sens > 0.15 {
            let tiles = plan_boundary_tiles(&pass1_logits, width, height, MAX_BOUNDARY_TILES);
            if !tiles.is_empty() {
                let mut acc_logit = vec![0.0_f32; pixel_count];
                let mut acc_w = vec![0.0_f32; pixel_count];
                let w_us = width as usize;
                let h_us = height as usize;

                // Soft dilated Pass 1 envelope prevents zoomed tiles from picking up stray background objects.
                let env_radius = ((width.max(height) / 110) as usize).clamp(8, 20);
                let env_src: Vec<f32> = pass1_logits
                    .iter()
                    .map(|&l| if l > -2.0 { 1.0_f32 } else { 0.0_f32 })
                    .collect();
                let env_dilated = box_filter_f32(&env_src, w_us, h_us, env_radius);

                for [x0, y0, x1, y1] in tiles {
                    if cancel.load(Ordering::Relaxed) {
                        return Err("Segmentation cancelled".into());
                    }
                    let tw = x1 - x0;
                    let th = y1 - y0;
                    let tw_us = tw as usize;
                    let th_us = th as usize;
                    let mut tile_rgb = Vec::with_capacity(tw_us * th_us * 3);
                    let mut tile_base = Vec::with_capacity(tw_us * th_us);
                    for y in y0..y1 {
                        let r0 = ((y * width + x0) * 3) as usize;
                        tile_rgb.extend_from_slice(&rgb[r0..r0 + tw_us * 3]);
                        let m0 = (y * width + x0) as usize;
                        tile_base.extend_from_slice(&pass1_logits[m0..m0 + tw_us]);
                    }
                    let (pos_pts, neg_pts) =
                        sample_tile_prompts(&tile_base, tw, th, x0, y0, width, height, points_uv);
                    if pos_pts.is_empty() || neg_pts.is_empty() {
                        continue;
                    }
                    let tile_fp = rgb_fingerprint(tw, th, &tile_rgb);
                    let Ok(tile_emb) =
                        self.encode_image(&tile_rgb, tw, th, exposure_scale, tile_fp, cancel)
                    else {
                        continue;
                    };
                    let Ok(logits_nom) = self.decode_logits(
                        &tile_emb, tw, th, &pos_pts, &neg_pts, None, cancel,
                    ) else {
                        continue;
                    };
                    // Fast second decode using Pass 1 mask prior to stabilize solid interiors.
                    let mask_256 = resize_plane(
                        &tile_base,
                        tw_us,
                        th_us,
                        MODEL_MASK_INPUT_SIZE,
                        MODEL_MASK_INPUT_SIZE,
                    );
                    let logits_m = self
                        .decode_logits(
                            &tile_emb,
                            tw,
                            th,
                            &pos_pts,
                            &neg_pts,
                            Some(&mask_256),
                            cancel,
                        )
                        .ok();

                    // Smooth raised-cosine interior feather so overlapping tiles blend seamlessly.
                    let edge_x = (tw_us as f32 * 0.16).max(4.0);
                    let edge_y = (th_us as f32 * 0.16).max(4.0);
                    let on_left = x0 == 0;
                    let on_right = x1 == width;
                    let on_top = y0 == 0;
                    let on_bot = y1 == height;
                    for ry in 0..th_us {
                        let wy = tile_edge_weight(ry, th_us, edge_y, on_top, on_bot);
                        let dst_row = (y0 as usize + ry) * w_us + x0 as usize;
                        let src_row = ry * tw_us;
                        for rx in 0..tw_us {
                            let wx = tile_edge_weight(rx, tw_us, edge_x, on_left, on_right);
                            let w_tile = wx * wy;
                            if w_tile <= 1e-4 {
                                continue;
                            }
                            let gi = dst_row + rx;
                            let si = src_row + rx;
                            let l_nom = logits_nom[si];
                            // Combine unprompted-mask sharp feathers with mask-guided solid interior stability.
                            let mut combined = if let Some(lm_buf) = &logits_m {
                                let l_m = lm_buf[si];
                                if l_m > 2.5 && l_nom > -1.0 {
                                    l_nom.max(l_m * 0.85)
                                } else {
                                    l_nom
                                }
                            } else {
                                l_nom
                            };
                            if env_dilated[gi] <= 0.001 {
                                combined = combined.min(-6.0);
                            }
                            acc_logit[gi] += combined * w_tile;
                            acc_w[gi] += w_tile;
                        }
                    }
                }
                for idx in 0..pixel_count {
                    if acc_w[idx] > 1e-4 {
                        merged_logits[idx] = acc_logit[idx] / acc_w[idx];
                    }
                }
            }
        }

        // Apply gentle AI detail sensitivity bias before sigmoid.
        let logit_bias = (sens - 0.5) * 2.5;
        let probs: Vec<f32> = merged_logits
            .into_iter()
            .map(|l| 1.0 / (1.0 + (-(l + logit_bias)).exp()))
            .collect();

        // Crisp 3×3 RGB color-covariance Guided Filter removes MobileSAM's stride checkerboard
        // while keeping feather barbs and gaps razor sharp.
        let srgb01 = linear_rgb_to_srgb01(rgb, exposure_scale);
        let gf_radius = ((width.max(height) / 512) as usize).clamp(2, 5);
        let mut refined = guided_refine_mask_color(
            &probs,
            &srgb01,
            width as usize,
            height as usize,
            gf_radius,
            5e-4,
        );

        // Fast local color-line alpha matting inside the narrow uncertain band recovers fine hair/tail wisps.
        if sens >= 0.35 && width.max(height) >= 256 {
            let matte_strength = ((sens - 0.25) / 0.75).clamp(0.2, 0.85);
            let matte_win = ((width.max(height) / 140) as usize).clamp(8, 16);
            refined = refine_boundary_alpha_matte(
                &refined,
                &srgb01,
                width as usize,
                height as usize,
                matte_win,
                matte_strength,
            );
        }

        // Drop tiny disconnected background specks (e.g. twigs/bokeh dots) that are far smaller than the subject.
        remove_tiny_islands(&mut refined, width as usize, height as usize);

        Ok(refined
            .into_iter()
            .map(|p| {
                let c = if p <= 0.025 {
                    0.0
                } else if p >= 0.975 {
                    1.0
                } else {
                    p.clamp(0.0, 1.0)
                };
                (c * 255.0).round() as u8
            })
            .collect())
    }
}

/// Robust 99.5th-percentile white-point for converting scene-linear RAW RGB into sRGB
/// without letting isolated specular highlights crush dark feathers/shadows.
pub fn compute_exposure_white_point(rgb: &[f32]) -> f32 {
    if rgb.is_empty() {
        return 1.0;
    }
    let step = (rgb.len() / 65_536).max(1);
    let mut samples: Vec<f32> = rgb
        .iter()
        .step_by(step)
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if samples.is_empty() {
        return 1.0;
    }
    samples.sort_by(f32::total_cmp);
    let idx = ((samples.len() - 1) as f64 * 0.995).round() as usize;
    samples[idx].clamp(0.05, 16.0)
}

fn linear_rgb_to_srgb01(rgb: &[f32], exposure_scale: f32) -> Vec<f32> {
    let inv = 1.0 / exposure_scale.max(1e-6);
    let mut out = Vec::with_capacity(rgb.len());
    for &v in rgb {
        let lin = (v * inv).clamp(0.0, 1.0);
        out.push(linear_to_srgb(lin));
    }
    out
}

fn tile_edge_weight(idx: usize, len: usize, ramp: f32, on_start: bool, on_end: bool) -> f32 {
    let d_start = if on_start {
        ramp
    } else {
        idx as f32 + 0.5
    };
    let d_end = if on_end {
        ramp
    } else {
        (len - 1 - idx) as f32 + 0.5
    };
    let d = d_start.min(d_end);
    let t = (d / ramp).clamp(0.0, 1.0);
    // Raised-cosine smoothstep
    0.5 - 0.5 * (t * std::f32::consts::PI).cos()
}

/// Plans zoomed boundary tiles (`[x0, y0, x1, y1]`) covering the foreground perimeter so
/// MobileSAM's `1024×1024` encoder runs at `2–5×` higher effective resolution on feathers/hair.
fn plan_boundary_tiles(
    pass1_logits: &[f32],
    width: u32,
    height: u32,
    max_tiles: usize,
) -> Vec<[u32; 4]> {
    if width < 256 || height < 256 || max_tiles == 0 {
        return Vec::new();
    }
    let w_us = width as usize;
    let h_us = height as usize;
    if pass1_logits.len() != w_us * h_us {
        return Vec::new();
    }
    let (mut min_x, mut min_y) = (width, height);
    let (mut max_x, mut max_y) = (0u32, 0u32);
    let mut found = false;
    for y in 0..height {
        let row = (y * width) as usize;
        for x in 0..width {
            if pass1_logits[row + x as usize] >= 0.0 {
                found = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
    }
    if !found {
        return Vec::new();
    }
    let bbox_w = max_x.saturating_sub(min_x);
    let bbox_h = max_y.saturating_sub(min_y);
    if bbox_w < 64 || bbox_h < 64 {
        return Vec::new();
    }

    // Small/medium subject: single padded ROI crop already delivers 2–6× zoom.
    let target_tile = ((width.min(height) as f32) * 0.31).round() as u32;
    let tile_size = target_tile.clamp(320, 480).min(width).min(height);
    let pad_x = (bbox_w * 18).div_ceil(100).max(24);
    let pad_y = (bbox_h * 18).div_ceil(100).max(24);
    let px0 = min_x.saturating_sub(pad_x);
    let py0 = min_y.saturating_sub(pad_y);
    let px1 = (max_x + pad_x).min(width);
    let py1 = (max_y + pad_y).min(height);
    let pw = px1 - px0;
    let ph = py1 - py0;
    if pw <= (tile_size as f32 * 1.35) as u32 && ph <= (tile_size as f32 * 1.35) as u32 {
        return vec![[px0, py0, px1, py1]];
    }

    // Larger subject: sliding overlapping tiles scored by boundary complexity.
    let stride = ((tile_size as f32) * 0.62).round().max(128.0) as u32;
    let mut xs = Vec::new();
    let mut x = px0;
    loop {
        let tx = x.min(px1.saturating_sub(tile_size)).min(width - tile_size);
        if xs.last() != Some(&tx) {
            xs.push(tx);
        }
        if tx + tile_size >= px1 || tx + tile_size >= width {
            break;
        }
        x += stride;
    }
    let mut ys = Vec::new();
    let mut y = py0;
    loop {
        let ty = y.min(py1.saturating_sub(tile_size)).min(height - tile_size);
        if ys.last() != Some(&ty) {
            ys.push(ty);
        }
        if ty + tile_size >= py1 || ty + tile_size >= height {
            break;
        }
        y += stride;
    }

    let mut candidates: Vec<(usize, [u32; 4])> = Vec::new();
    for &ty in &ys {
        for &tx in &xs {
            let x1 = (tx + tile_size).min(width);
            let y1 = (ty + tile_size).min(height);
            let mut fg = 0usize;
            let mut bg = 0usize;
            let mut boundary = 0usize;
            // Subsample every 2 px for fast scoring; count both soft transitions and crisp zero-crossings.
            for yy in (ty..y1).step_by(2) {
                let row = (yy * width) as usize;
                let prev_row = if yy >= ty + 2 {
                    ((yy - 2) * width) as usize
                } else {
                    row
                };
                let mut prev_fg = pass1_logits[row + tx as usize] >= 0.0;
                for xx in (tx..x1).step_by(2) {
                    let xi = xx as usize;
                    let l = pass1_logits[row + xi];
                    let is_fg = l >= 0.0;
                    if is_fg {
                        fg += 1;
                    } else {
                        bg += 1;
                    }
                    let up_fg = pass1_logits[prev_row + xi] >= 0.0;
                    if (-2.5..=2.5).contains(&l) || is_fg != prev_fg || is_fg != up_fg {
                        boundary += 1;
                    }
                    prev_fg = is_fg;
                }
            }
            let total = fg + bg;
            if total == 0 || boundary < 20 || fg * 20 < total || bg * 20 < total {
                continue;
            }
            candidates.push((boundary, [tx, ty, x1, y1]));
        }
    }
    candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
    candidates
        .into_iter()
        .take(max_tiles)
        .map(|(_, rect)| rect)
        .collect()
}

/// Samples stratified positive (`label = 1`) and boundary-cleared negative (`label = 0`)
/// prompt points inside a zoomed tile from Pass 1 logits.
#[allow(clippy::too_many_arguments)]
fn sample_tile_prompts(
    tile_logits: &[f32],
    tw: u32,
    th: u32,
    x0: u32,
    y0: u32,
    full_w: u32,
    full_h: u32,
    orig_points_uv: &[[f32; 2]],
) -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
    let tw_us = tw as usize;
    let th_us = th as usize;
    let clearance = (tw.min(th) / 30).clamp(8, 15) as usize;
    let fg_near: Vec<f32> = tile_logits
        .iter()
        .map(|&l| if l > -1.2 { 1.0_f32 } else { 0.0_f32 })
        .collect();
    let dilated_fg = box_filter_f32(&fg_near, tw_us, th_us, clearance);

    let mut pos = Vec::new();
    let mut neg = Vec::new();
    // Always preserve original user prompt points that lie inside this tile.
    for &[u, v] in orig_points_uv {
        let px = u * full_w as f32;
        let py = v * full_h as f32;
        let ru = (px - x0 as f32) / tw as f32;
        let rv = (py - y0 as f32) / th as f32;
        if (0.02..=0.98).contains(&ru) && (0.02..=0.98).contains(&rv) {
            pos.push([ru, rv]);
        }
    }

    let grid = 6usize;
    let mut pos_grid = Vec::new();
    let mut neg_grid = Vec::new();
    for gy in 0..grid {
        for gx in 0..grid {
            let px = (((gx as f32 + 0.5) / grid as f32) * tw as f32) as usize;
            let py = (((gy as f32 + 0.5) / grid as f32) * th as f32) as usize;
            let px = px.min(tw_us - 1);
            let py = py.min(th_us - 1);
            let idx = py * tw_us + px;
            let l = tile_logits[idx];
            let uv = [(px as f32 + 0.5) / tw as f32, (py as f32 + 0.5) / th as f32];
            if l > 3.0 {
                pos_grid.push(uv);
            } else if l < -3.5 && dilated_fg[idx] <= 1e-4 {
                neg_grid.push(uv);
            }
        }
    }
    // Cap counts so the decoder prompt sequence stays balanced & fast.
    pos.extend(pos_grid.into_iter().take(12usize.saturating_sub(pos.len())));
    neg.extend(neg_grid.into_iter().take(16));
    (pos, neg)
}

/// Separable sliding-window box mean with clamped border replication (`O(W*H)`).
fn box_filter_f32(src: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    if width == 0 || height == 0 || radius == 0 {
        return src.to_vec();
    }
    let r = radius as isize;
    let inv_w = 1.0 / (2 * radius + 1) as f32;
    let mut horiz = vec![0.0_f32; width * height];
    for y in 0..height {
        let row = y * width;
        let mut sum = 0.0_f32;
        for dx in -r..=r {
            let sx = dx.clamp(0, width as isize - 1) as usize;
            sum += src[row + sx];
        }
        horiz[row] = sum * inv_w;
        for x in 1..width {
            let add_x = (x as isize + r).min(width as isize - 1) as usize;
            let sub_x = (x as isize - r - 1).max(0) as usize;
            sum += src[row + add_x] - src[row + sub_x];
            horiz[row + x] = sum * inv_w;
        }
    }
    let mut out = vec![0.0_f32; width * height];
    for x in 0..width {
        let mut sum = 0.0_f32;
        for dy in -r..=r {
            let sy = dy.clamp(0, height as isize - 1) as usize;
            sum += horiz[sy * width + x];
        }
        out[x] = sum * inv_w;
        for y in 1..height {
            let add_y = (y as isize + r).min(height as isize - 1) as usize;
            let sub_y = (y as isize - r - 1).max(0) as usize;
            sum += horiz[add_y * width + x] - horiz[sub_y * width + x];
            out[y * width + x] = sum * inv_w;
        }
    }
    out
}

/// Exact He et al. (2010) 3×3 RGB color-covariance Guided Filter (`O(W*H)`).
/// Separates chromatic edges (e.g. green tail feathers vs brown dirt) cleanly with a small
/// crisp radius, avoiding halo fog and removing decoder grid artifacts.
pub(crate) fn guided_refine_mask_color(
    probs: &[f32],
    srgb01: &[f32],
    width: usize,
    height: usize,
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    let n = width * height;
    if n == 0 || probs.len() != n || srgb01.len() != n * 3 || radius == 0 {
        return probs.to_vec();
    }
    let mut ir = Vec::with_capacity(n);
    let mut ig = Vec::with_capacity(n);
    let mut ib = Vec::with_capacity(n);
    for px in srgb01.as_chunks::<3>().0 {
        ir.push(px[0]);
        ig.push(px[1]);
        ib.push(px[2]);
    }
    let mean_p = box_filter_f32(probs, width, height, radius);
    let mean_r = box_filter_f32(&ir, width, height, radius);
    let mean_g = box_filter_f32(&ig, width, height, radius);
    let mean_b = box_filter_f32(&ib, width, height, radius);

    let prod = |a: &[f32], b: &[f32]| -> Vec<f32> {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).collect()
    };
    let mrp = box_filter_f32(&prod(&ir, probs), width, height, radius);
    let mgp = box_filter_f32(&prod(&ig, probs), width, height, radius);
    let mbp = box_filter_f32(&prod(&ib, probs), width, height, radius);

    let mrr = box_filter_f32(&prod(&ir, &ir), width, height, radius);
    let mrg = box_filter_f32(&prod(&ir, &ig), width, height, radius);
    let mrb = box_filter_f32(&prod(&ir, &ib), width, height, radius);
    let mgg = box_filter_f32(&prod(&ig, &ig), width, height, radius);
    let mgb = box_filter_f32(&prod(&ig, &ib), width, height, radius);
    let mbb = box_filter_f32(&prod(&ib, &ib), width, height, radius);

    let mut ar = vec![0.0_f32; n];
    let mut ag = vec![0.0_f32; n];
    let mut ab = vec![0.0_f32; n];
    let mut bb = vec![0.0_f32; n];

    for i in 0..n {
        let srr = mrr[i] - mean_r[i] * mean_r[i] + eps;
        let srg = mrg[i] - mean_r[i] * mean_g[i];
        let srb = mrb[i] - mean_r[i] * mean_b[i];
        let sgg = mgg[i] - mean_g[i] * mean_g[i] + eps;
        let sgb = mgb[i] - mean_g[i] * mean_b[i];
        let sbb = mbb[i] - mean_b[i] * mean_b[i] + eps;

        let cr = mrp[i] - mean_r[i] * mean_p[i];
        let cg = mgp[i] - mean_g[i] * mean_p[i];
        let cb = mbp[i] - mean_b[i] * mean_p[i];

        // Symmetric 3×3 cofactor matrix inverse
        let c00 = sgg * sbb - sgb * sgb;
        let c01 = -(srg * sbb - srb * sgb);
        let c02 = srg * sgb - srb * sgg;
        let c11 = srr * sbb - srb * srb;
        let c12 = -(srr * sgb - srg * srb);
        let c22 = srr * sgg - srg * srg;

        let det = srr * c00 + srg * c01 + srb * c02;
        if det.abs() < 1e-12 {
            bb[i] = mean_p[i];
            continue;
        }
        let inv_det = 1.0 / det;
        let a0 = (c00 * cr + c01 * cg + c02 * cb) * inv_det;
        let a1 = (c01 * cr + c11 * cg + c12 * cb) * inv_det;
        let a2 = (c02 * cr + c12 * cg + c22 * cb) * inv_det;
        ar[i] = a0;
        ag[i] = a1;
        ab[i] = a2;
        bb[i] = mean_p[i] - (a0 * mean_r[i] + a1 * mean_g[i] + a2 * mean_b[i]);
    }

    let mean_ar = box_filter_f32(&ar, width, height, radius);
    let mean_ag = box_filter_f32(&ag, width, height, radius);
    let mean_ab = box_filter_f32(&ab, width, height, radius);
    let mean_bb = box_filter_f32(&bb, width, height, radius);

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if mean_p[i] <= 0.005 {
            out.push(0.0);
        } else if mean_p[i] >= 0.995 {
            out.push(1.0);
        } else {
            out.push(
                (mean_ar[i] * ir[i] + mean_ag[i] * ig[i] + mean_ab[i] * ib[i] + mean_bb[i])
                    .clamp(0.0, 1.0),
            );
        }
    }
    out
}

/// Fast local color-line alpha matting inside the narrow uncertain boundary band (`0.02 < p < 0.98`)
/// to recover fine wispy filaments (e.g. peacock tail barbs, hair, sunlit wingtips).
fn refine_boundary_alpha_matte(
    probs: &[f32],
    srgb01: &[f32],
    width: usize,
    height: usize,
    window: usize,
    strength: f32,
) -> Vec<f32> {
    let n = width * height;
    if n == 0 || probs.len() != n || srgb01.len() != n * 3 || window == 0 || strength <= 0.0 {
        return probs.to_vec();
    }
    let lo_thr = 0.14_f32;
    let hi_thr = 0.86_f32;
    let mut fg_w = Vec::with_capacity(n);
    let mut bg_w = Vec::with_capacity(n);
    let mut ir = Vec::with_capacity(n);
    let mut ig = Vec::with_capacity(n);
    let mut ib = Vec::with_capacity(n);
    for (&p, px) in probs.iter().zip(srgb01.as_chunks::<3>().0) {
        let fw = ((p - hi_thr) / (1.0 - hi_thr)).clamp(0.0, 1.0);
        let bw = ((lo_thr - p) / lo_thr).clamp(0.0, 1.0);
        fg_w.push(fw * fw);
        bg_w.push(bw * bw);
        ir.push(px[0]);
        ig.push(px[1]);
        ib.push(px[2]);
    }

    let fg_den = box_filter_f32(&fg_w, width, height, window);
    let bg_den = box_filter_f32(&bg_w, width, height, window);
    let mul = |a: &[f32], b: &[f32]| -> Vec<f32> {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).collect()
    };
    let fr_num = box_filter_f32(&mul(&ir, &fg_w), width, height, window);
    let fg_num = box_filter_f32(&mul(&ig, &fg_w), width, height, window);
    let fb_num = box_filter_f32(&mul(&ib, &fg_w), width, height, window);
    let br_num = box_filter_f32(&mul(&ir, &bg_w), width, height, window);
    let bg_num = box_filter_f32(&mul(&ig, &bg_w), width, height, window);
    let bb_num = box_filter_f32(&mul(&ib, &bg_w), width, height, window);

    let mut out = probs.to_vec();
    for i in 0..n {
        let p = probs[i];
        if p <= 0.02 || p >= 0.98 || fg_den[i] <= 0.02 || bg_den[i] <= 0.02 {
            continue;
        }
        let inv_f = 1.0 / fg_den[i];
        let inv_b = 1.0 / bg_den[i];
        let fr = fr_num[i] * inv_f;
        let fg = fg_num[i] * inv_f;
        let fb = fb_num[i] * inv_f;
        let br = br_num[i] * inv_b;
        let bg = bg_num[i] * inv_b;
        let bb = bb_num[i] * inv_b;
        let dr = fr - br;
        let dg = fg - bg;
        let db = fb - bb;
        let fb2 = dr * dr + dg * dg + db * db;
        if fb2 <= 0.015 {
            continue;
        }
        let alpha_raw = ((ir[i] - br) * dr + (ig[i] - bg) * dg + (ib[i] - bb) * db) / (fb2 + 1e-4);
        let alpha = alpha_raw.clamp(0.0, 1.0);
        let er = ir[i] - (br + alpha * dr);
        let eg = ig[i] - (bg + alpha * dg);
        let eb = ib[i] - (bb + alpha * db);
        let err = (er * er + eg * eg + eb * eb).sqrt();
        let conf = (-err * 8.0).exp() * ((fb2 - 0.01) / 0.05).clamp(0.0, 1.0);
        let w = (strength * conf).clamp(0.0, 1.0);
        out[i] = p * (1.0 - w) + alpha * w;
    }
    out
}

/// Clears tiny disconnected foreground islands (`< 0.5%` of the largest connected component)
/// so stray twig tips or bokeh specks don't survive zoomed boundary-tile refinement.
fn remove_tiny_islands(probs: &mut [f32], width: usize, height: usize) {
    let n = width * height;
    if n == 0 || probs.len() != n {
        return;
    }
    let mut visited = vec![false; n];
    let mut components: Vec<Vec<usize>> = Vec::new();
    let mut stack = Vec::new();
    for start in 0..n {
        if visited[start] || probs[start] < 0.15 {
            continue;
        }
        let mut comp = Vec::new();
        visited[start] = true;
        stack.push(start);
        while let Some(idx) = stack.pop() {
            comp.push(idx);
            let x = idx % width;
            let y = idx / width;
            if x > 0 {
                let nb = idx - 1;
                if !visited[nb] && probs[nb] >= 0.15 {
                    visited[nb] = true;
                    stack.push(nb);
                }
            }
            if x + 1 < width {
                let nb = idx + 1;
                if !visited[nb] && probs[nb] >= 0.15 {
                    visited[nb] = true;
                    stack.push(nb);
                }
            }
            if y > 0 {
                let nb = idx - width;
                if !visited[nb] && probs[nb] >= 0.15 {
                    visited[nb] = true;
                    stack.push(nb);
                }
            }
            if y + 1 < height {
                let nb = idx + width;
                if !visited[nb] && probs[nb] >= 0.15 {
                    visited[nb] = true;
                    stack.push(nb);
                }
            }
        }
        components.push(comp);
    }
    let max_len = components.iter().map(Vec::len).max().unwrap_or(0);
    let min_keep = (max_len / 200).max(16);
    for comp in components {
        if comp.len() < min_keep {
            for idx in comp {
                probs[idx] = 0.0;
            }
        }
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
    segment_points_linear_rgb_with_detail(
        encoder_path,
        decoder_path,
        rgb,
        width,
        height,
        points_uv,
        0.5,
        allow_directml,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn segment_points_linear_rgb_with_detail(
    encoder_path: &Path,
    decoder_path: &Path,
    rgb: &[f32],
    width: u32,
    height: u32,
    points_uv: &[[f32; 2]],
    sensitivity: f32,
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
        .segment(rgb, width, height, points_uv, sensitivity, cancel)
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

    #[test]
    fn guided_refine_mask_color_snaps_to_edge_and_preserves_flat_regions() {
        let (w, h) = (32usize, 16usize);
        // Flat image preserves input mask probabilities unchanged.
        let flat_rgb = vec![0.4_f32; w * h * 3];
        let mut probs = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                probs[y * w + x] = (x as f32 / (w - 1) as f32).clamp(0.0, 1.0);
            }
        }
        let flat_out = guided_refine_mask_color(&probs, &flat_rgb, w, h, 3, 5e-4);
        for (a, b) in probs.iter().zip(flat_out.iter()) {
            assert!((a - b).abs() < 0.05);
        }

        // Sharp vertical chromatic edge at x = 16 (green vs brown at equal luminance) snaps cleanly!
        let mut edge_rgb = vec![0.0_f32; w * h * 3];
        let mut soft_probs = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let col = if x >= 16 {
                    [0.15, 0.70, 0.25]
                } else {
                    [0.55, 0.40, 0.20]
                };
                let o = (y * w + x) * 3;
                edge_rgb[o..o + 3].copy_from_slice(&col);
                soft_probs[y * w + x] = ((x as f32 - 12.0) / 8.0).clamp(0.0, 1.0);
            }
        }
        let refined = guided_refine_mask_color(&soft_probs, &edge_rgb, w, h, 3, 5e-4);
        assert!(refined[8 * w + 15] < soft_probs[8 * w + 15]);
        assert!(refined[8 * w + 16] > soft_probs[8 * w + 16]);
    }

    #[test]
    fn compute_exposure_white_point_ignores_isolated_specular_outliers() {
        let mut rgb = vec![0.35_f32; 1000 * 3];
        rgb[0] = 12.0; // isolated hot specular pixel
        let wp = compute_exposure_white_point(&rgb);
        assert!((wp - 0.35).abs() < 0.01, "expected ~0.35, got {wp}");
    }

    #[test]
    fn plan_boundary_tiles_handles_small_large_and_empty_masks() {
        let (w, h) = (1600u32, 1200u32);
        // Empty mask yields no tiles.
        let empty = vec![-4.0_f32; (w * h) as usize];
        assert!(plan_boundary_tiles(&empty, w, h, MAX_BOUNDARY_TILES).is_empty());

        // Small centered subject (120x120) yields 1 padded ROI tile.
        let mut small = vec![-4.0_f32; (w * h) as usize];
        for y in 500..620 {
            for x in 700..820 {
                small[(y * w + x) as usize] = 4.0;
            }
        }
        let small_tiles = plan_boundary_tiles(&small, w, h, MAX_BOUNDARY_TILES);
        assert_eq!(small_tiles.len(), 1);
        let [x0, y0, x1, y1] = small_tiles[0];
        assert!(x0 < 700 && y0 < 500 && x1 > 820 && y1 > 620);

        // Large subject (800x700) yields multiple overlapping boundary tiles capped at MAX_BOUNDARY_TILES.
        let mut large = vec![-4.0_f32; (w * h) as usize];
        for y in 200..900 {
            for x in 300..1100 {
                large[(y * w + x) as usize] = 4.0;
            }
        }
        let large_tiles = plan_boundary_tiles(&large, w, h, MAX_BOUNDARY_TILES);
        assert!(large_tiles.len() >= 4 && large_tiles.len() <= MAX_BOUNDARY_TILES);
    }

    #[test]
    fn remove_tiny_islands_drops_specks_and_keeps_subject() {
        let (w, h) = (100usize, 100usize);
        let mut probs = vec![0.0_f32; w * h];
        // Main subject: 40x40 = 1600 px
        for y in 20..60 {
            for x in 20..60 {
                probs[y * w + x] = 1.0;
            }
        }
        // Tiny disconnected speck: 2x2 = 4 px (< max(1600/200, 16) = 16 px)
        for y in 85..87 {
            for x in 85..87 {
                probs[y * w + x] = 0.9;
            }
        }
        remove_tiny_islands(&mut probs, w, h);
        assert_eq!(probs[40 * w + 40], 1.0);
        assert_eq!(probs[85 * w + 85], 0.0);
    }
}
