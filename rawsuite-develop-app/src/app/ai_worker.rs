use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender, unbounded};
use lru::LruCache;
use rawsuite_develop_core::{
    DevelopParams, MaskLayer, WorkingColorSpace, apply_develop_to_linear_rgb, apply_masked_rgb,
    rasterize_mask_layer,
};
use rawsuite_develop_io::RawImage;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct AiStageCacheKey {
    pub is_sharpen: bool,
    pub use_gpu: bool,
    pub model_id: String,
    pub strength_bits: u32,
    pub mask_revs: Vec<u64>,
    pub mask_opacities: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct DevelopStepCacheKey {
    pub params_hash: u64,
    pub working_space: WorkingColorSpace,
    pub mask_revs: Vec<u64>,
    pub mask_opacities: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum PipelineStepCacheKey {
    Ai(AiStageCacheKey),
    Develop(DevelopStepCacheKey),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct AiResultCacheKey {
    path: PathBuf,
    proxy_max_edge: u32,
    region: PreviewRegion,
    step_keys: Vec<PipelineStepCacheKey>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct StageFullCacheKey {
    path: PathBuf,
    proxy_max_edge: u32,
    region: PreviewRegion,
    is_sharpen: bool,
    use_gpu: bool,
    model_id: String,
    sigma_strength_bits: u32,
    prior_steps: Vec<PipelineStepCacheKey>,
    /// Mask revisions and opacities used for ROI skipping so masked caches never go stale.
    masks_key: Vec<(u64, u32)>,
}

impl StageFullCacheKey {
    fn matches_except_region(&self, other: &Self) -> bool {
        self.path == other.path
            && self.proxy_max_edge == other.proxy_max_edge
            && self.is_sharpen == other.is_sharpen
            && self.use_gpu == other.use_gpu
            && self.model_id == other.model_id
            && self.sigma_strength_bits == other.sigma_strength_bits
            && self.prior_steps == other.prior_steps
            && self.masks_key == other.masks_key
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TileCacheKey {
    path: PathBuf,
    proxy_max_edge: u32,
    is_sharpen: bool,
    use_gpu: bool,
    model_id: String,
    sigma_strength_bits: u32,
    prior_steps: Vec<PipelineStepCacheKey>,
    tile_x: usize,
    tile_y: usize,
    tile_size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct PreviewRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone)]
pub(super) struct AiStageEntry {
    pub is_sharpen: bool,
    pub use_gpu: bool,
    pub model_id: String,
    pub strength: f32,
    pub masks: Vec<(MaskLayer, f32)>,
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub(super) enum AiPipelineStep {
    Ai(AiStageEntry),
    Develop {
        params: DevelopParams,
        working_space: WorkingColorSpace,
        masks: Vec<(MaskLayer, f32)>,
    },
}

fn hash_develop_params(params: &DevelopParams) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    params.white_balance.temperature.to_bits().hash(&mut h);
    params.white_balance.tint.to_bits().hash(&mut h);
    params.exposure.to_bits().hash(&mut h);
    params.contrast.to_bits().hash(&mut h);
    params.highlights.to_bits().hash(&mut h);
    params.shadows.to_bits().hash(&mut h);
    params.whites.to_bits().hash(&mut h);
    params.blacks.to_bits().hash(&mut h);
    params.saturation.to_bits().hash(&mut h);
    params.vibrance.to_bits().hash(&mut h);
    params.dehaze.to_bits().hash(&mut h);
    h.finish()
}

impl AiPipelineStep {
    pub fn cache_key(&self) -> PipelineStepCacheKey {
        match self {
            Self::Ai(stage) => PipelineStepCacheKey::Ai(stage.cache_key()),
            Self::Develop {
                params,
                working_space,
                masks,
            } => PipelineStepCacheKey::Develop(DevelopStepCacheKey {
                params_hash: hash_develop_params(params),
                working_space: *working_space,
                mask_revs: masks
                    .iter()
                    .map(|(m, _)| super::mask_layer_revision(Some(m)))
                    .collect(),
                mask_opacities: masks.iter().map(|(_, op)| op.to_bits()).collect(),
            }),
        }
    }
}

impl AiStageEntry {
    pub fn cache_key(&self) -> AiStageCacheKey {
        AiStageCacheKey {
            is_sharpen: self.is_sharpen,
            use_gpu: self.use_gpu,
            model_id: self.model_id.clone(),
            strength_bits: self.strength.to_bits(),
            mask_revs: self
                .masks
                .iter()
                .map(|(m, _)| super::mask_layer_revision(Some(m)))
                .collect(),
            mask_opacities: self
                .masks
                .iter()
                .map(|(_, op)| op.to_bits())
                .collect(),
        }
    }
}

pub(super) enum Request {
    Process {
        generation: u64,
        path: PathBuf,
        raw: Arc<RawImage>,
        proxy_max_edge: u32,
        region: PreviewRegion,
        steps: Vec<AiPipelineStep>,
        cancel: Arc<AtomicBool>,
    },
    Shutdown,
}

pub(super) enum Response {
    Progress {
        generation: u64,
        stage: &'static str,
        completed: usize,
        total: usize,
    },
    Complete {
        generation: u64,
        path: PathBuf,
        width: u32,
        height: u32,
        xyz_f16_bytes: Vec<u8>,
        elapsed_ms: f32,
    },
    Failed {
        generation: u64,
        path: PathBuf,
        error: String,
    },
}

pub(super) fn spawn_worker(
    egui_ctx: eframe::egui::Context,
) -> (Sender<Request>, Receiver<Response>) {
    let (request_tx, request_rx) = unbounded::<Request>();
    let (response_tx, response_rx) = unbounded::<Response>();
    std::thread::Builder::new()
        .name("rawsuite-develop-ai-denoise".into())
        .spawn(move || {
            let mut proxy_cache: Option<(PathBuf, u32, u32, u32, Vec<f32>)> = None;
            let mut result_cache: LruCache<AiResultCacheKey, (u32, u32, Vec<u8>)> =
                LruCache::new(NonZeroUsize::new(6).expect("non-zero"));
            let mut stage_full_cache: LruCache<StageFullCacheKey, Vec<f32>> =
                LruCache::new(NonZeroUsize::new(8).expect("non-zero"));
            let tile_cache: std::cell::RefCell<LruCache<TileCacheKey, Vec<f32>>> =
                std::cell::RefCell::new(LruCache::new(NonZeroUsize::new(96).expect("non-zero")));
            while let Ok(request) = request_rx.recv() {
                let Request::Process {
                    generation,
                    path,
                    raw,
                    proxy_max_edge,
                    region,
                    steps,
                    cancel,
                } = request
                else {
                    break;
                };
                if cancel.load(Ordering::Relaxed) {
                    continue;
                }

                let started = Instant::now();
                let step_keys: Vec<PipelineStepCacheKey> =
                    steps.iter().map(AiPipelineStep::cache_key).collect();
                let cache_key = AiResultCacheKey {
                    path: path.clone(),
                    proxy_max_edge,
                    region,
                    step_keys: step_keys.clone(),
                };
                if let Some((width, height, xyz_f16_bytes)) = result_cache.get(&cache_key) {
                    let _ = response_tx.send(Response::Complete {
                        generation,
                        path,
                        width: *width,
                        height: *height,
                        xyz_f16_bytes: xyz_f16_bytes.clone(),
                        elapsed_ms: started.elapsed().as_secs_f32() * 1000.0,
                    });
                    egui_ctx.request_repaint();
                    continue;
                }
                let result = (|| {
                    let cached_hit = proxy_cache
                        .as_ref()
                        .is_some_and(|(p, edge, _, _, _)| p == &path && *edge == proxy_max_edge);
                    if !cached_hit {
                        let (w, h, rgb) = raw.build_linear_proxy_rgb(proxy_max_edge);
                        proxy_cache = Some((path.clone(), proxy_max_edge, w, h, rgb));
                    }
                    let (_, _, width, height, ref cached_rgb) =
                        *proxy_cache.as_ref().expect("proxy cache populated");
                    let mut linear_rgb = cached_rgb.clone();
                    let region = region.clamp_to(width, height).ok_or_else(|| {
                        "AI preview region is outside the source image".to_string()
                    })?;
                    let is_full_res_proxy = width == raw.width && height == raw.height;
                    let ai_region = if is_full_res_proxy {
                        region
                    } else {
                        let fx = ((region.x as f64 / width.max(1) as f64) * raw.width as f64)
                            .floor() as u32;
                        let fy = ((region.y as f64 / height.max(1) as f64) * raw.height as f64)
                            .floor() as u32;
                        let fx_end = (((region.x + region.width) as f64 / width.max(1) as f64)
                            * raw.width as f64)
                            .ceil() as u32;
                        let fy_end = (((region.y + region.height) as f64 / height.max(1) as f64)
                            * raw.height as f64)
                            .ceil() as u32;
                        PreviewRegion {
                            x: fx,
                            y: fy,
                            width: fx_end.saturating_sub(fx).max(1),
                            height: fy_end.saturating_sub(fy).max(1),
                        }
                        .clamp_to(raw.width, raw.height)
                        .unwrap_or(PreviewRegion {
                            x: 0,
                            y: 0,
                            width: raw.width,
                            height: raw.height,
                        })
                    };
                    let ai_src_w = if is_full_res_proxy { width } else { raw.width };
                    let ai_src_h = if is_full_res_proxy { height } else { raw.height };
                    let mut working_crop = if is_full_res_proxy {
                        crop_rgb(&linear_rgb, width, ai_region)
                    } else {
                        crop_rgb(&raw.data, raw.width, ai_region)
                    };
                    let mut prior_steps = Vec::new();
                    for (step_idx, step) in steps.into_iter().enumerate() {
                        match step {
                            AiPipelineStep::Develop {
                                params,
                                working_space,
                                masks,
                            } => {
                                if params != DevelopParams::default() {
                                    if masks.is_empty() {
                                        apply_develop_to_linear_rgb(
                                            &mut working_crop,
                                            &params,
                                            working_space,
                                        );
                                    } else {
                                        let mut developed_crop = working_crop.clone();
                                        apply_develop_to_linear_rgb(
                                            &mut developed_crop,
                                            &params,
                                            working_space,
                                        );
                                        let mask = combine_mask_layers_coverage_with_opacities(
                                            &masks,
                                            ai_src_w,
                                            ai_src_h,
                                        )?;
                                        let mask_crop =
                                            crop_mask(&mask, ai_src_w, ai_src_h, ai_region)?;
                                        working_crop = apply_masked_rgb(
                                            &working_crop,
                                            &developed_crop,
                                            &mask_crop,
                                        )
                                        .map_err(|error| error.to_string())?;
                                    }
                                }
                            }
                            AiPipelineStep::Ai(stage) => {
                                let stage_label = if stage.is_sharpen {
                                    "AI Sharpen"
                                } else {
                                    "AI Denoise"
                                };
                                let is_scunet = !stage.is_sharpen
                                    && matches!(
                                        stage.model_id.as_str(),
                                        rawsuite_develop_core::AI_DENOISE_SCUNET_PSNR_MODEL_ID
                                            | rawsuite_develop_core::AI_DENOISE_SCUNET_GAN_MODEL_ID
                                    );
                                let can_blend_from_full =
                                    stage.is_sharpen || is_scunet || stage.strength <= 1.0;
                                let run_strength = if can_blend_from_full {
                                    1.0
                                } else {
                                    stage.strength
                                };
                                let masks_key: Vec<(u64, u32)> = stage
                                    .masks
                                    .iter()
                                    .map(|(m, op)| (super::mask_layer_revision(Some(m)), op.to_bits()))
                                    .collect();
                                let full_key = StageFullCacheKey {
                                    path: path.clone(),
                                    proxy_max_edge: if is_full_res_proxy {
                                        proxy_max_edge
                                    } else {
                                        0
                                    },
                                    region: ai_region,
                                    is_sharpen: stage.is_sharpen,
                                    use_gpu: stage.use_gpu,
                                    model_id: stage.model_id.clone(),
                                    sigma_strength_bits: run_strength.to_bits(),
                                    prior_steps: prior_steps.clone(),
                                    masks_key,
                                };
                                let precomputed_mask_crop = if !stage.masks.is_empty() {
                                    let mask = combine_mask_layers_coverage_with_opacities(
                                        &stage.masks,
                                        ai_src_w,
                                        ai_src_h,
                                    )?;
                                    Some(crop_mask(&mask, ai_src_w, ai_src_h, ai_region)?)
                                } else {
                                    None
                                };
                                // Check exact match first, then any cached superset region that
                                // fully contains `ai_region` (makes zooming in instant for all layers,
                                // including stacked AI layers and masked stages).
                                let cached_superset: Option<Vec<f32>> =
                                    if let Some(exact) = stage_full_cache.get(&full_key) {
                                        Some(exact.clone())
                                    } else {
                                        stage_full_cache.iter().find_map(|(k, v)| {
                                            if k.matches_except_region(&full_key)
                                                && k.region.contains(ai_region)
                                            {
                                                let sub = PreviewRegion {
                                                    x: ai_region.x - k.region.x,
                                                    y: ai_region.y - k.region.y,
                                                    width: ai_region.width,
                                                    height: ai_region.height,
                                                };
                                                Some(crop_rgb(v, k.region.width, sub))
                                            } else {
                                                None
                                            }
                                        })
                                    };
                                let processed_crop = if stage.strength == 0.0 {
                                    working_crop.clone()
                                } else if let Some(cached) = cached_superset {
                                    if can_blend_from_full && (stage.strength - 1.0).abs() > 1e-6 {
                                        rawsuite_develop_ai::blend_linear_rgb(
                                            &working_crop,
                                            &cached,
                                            stage.strength,
                                        )
                                    } else {
                                        cached
                                    }
                                } else {
                                    let mut on_prog = |completed, total| {
                                        let _ = response_tx.send(Response::Progress {
                                            generation,
                                            stage: stage_label,
                                            completed,
                                            total,
                                        });
                                        egui_ctx.request_repaint();
                                    };
                                    let roi_ref = precomputed_mask_crop.as_deref();
                                    let restore_spec = if prior_steps.is_empty() {
                                        resolve_restore_model_spec(stage.is_sharpen, &stage.model_id)
                                            .ok()
                                            .flatten()
                                    } else {
                                        None
                                    };
                                    let unblended = if let Some((
                                        model_path,
                                        sha,
                                        label,
                                        max_strength,
                                        max_blend_strength,
                                    )) = restore_spec
                                    {
                                        // Use the global image-space tile cache so panning/resizing
                                        // only runs ONNX inference on newly exposed diff tiles.
                                        let full_src = if is_full_res_proxy {
                                            &linear_rgb
                                        } else {
                                            &raw.data
                                        };
                                        let base_proxy_edge = if is_full_res_proxy {
                                            proxy_max_edge
                                        } else {
                                            0
                                        };
                                        let model_id_str = stage.model_id.clone();
                                        let prior_clone = prior_steps.clone();
                                        let sigma_bits = run_strength.to_bits();
                                        let mut lookup = |coord: rawsuite_develop_ai::TileCoord| {
                                            let key = TileCacheKey {
                                                path: path.clone(),
                                                proxy_max_edge: base_proxy_edge,
                                                is_sharpen: stage.is_sharpen,
                                                use_gpu: stage.use_gpu,
                                                model_id: model_id_str.clone(),
                                                sigma_strength_bits: sigma_bits,
                                                prior_steps: prior_clone.clone(),
                                                tile_x: coord.x,
                                                tile_y: coord.y,
                                                tile_size: coord.tile_size,
                                            };
                                            tile_cache.borrow_mut().get(&key).cloned()
                                        };
                                        let mut store = |coord: rawsuite_develop_ai::TileCoord,
                                                         data: Vec<f32>| {
                                            let key = TileCacheKey {
                                                path: path.clone(),
                                                proxy_max_edge: base_proxy_edge,
                                                is_sharpen: stage.is_sharpen,
                                                use_gpu: stage.use_gpu,
                                                model_id: model_id_str.clone(),
                                                sigma_strength_bits: sigma_bits,
                                                prior_steps: prior_clone.clone(),
                                                tile_x: coord.x,
                                                tile_y: coord.y,
                                                tile_size: coord.tile_size,
                                            };
                                            tile_cache.borrow_mut().put(key, data);
                                        };
                                        rawsuite_develop_ai::restore_linear_rgb_region_with_tile_cache(
                                            &model_path,
                                            sha,
                                            label,
                                            stage.use_gpu,
                                            full_src,
                                            ai_src_w,
                                            ai_src_h,
                                            (
                                                ai_region.x,
                                                ai_region.y,
                                                ai_region.width,
                                                ai_region.height,
                                            ),
                                            run_strength,
                                            max_strength,
                                            max_blend_strength,
                                            roi_ref,
                                            &mut lookup,
                                            &mut store,
                                            &cancel,
                                            &mut on_prog,
                                        )?
                                    } else if stage.is_sharpen {
                                        run_ai_sharpen_with_roi(
                                            &stage.model_id,
                                            stage.use_gpu,
                                            &working_crop,
                                            ai_region.width,
                                            ai_region.height,
                                            run_strength,
                                            roi_ref,
                                            &cancel,
                                            &mut on_prog,
                                        )?
                                    } else {
                                        run_ai_denoise_with_roi(
                                            &stage.model_id,
                                            stage.use_gpu,
                                            &working_crop,
                                            ai_region.width,
                                            ai_region.height,
                                            run_strength,
                                            roi_ref,
                                            &cancel,
                                            &mut on_prog,
                                        )?
                                    };
                                    // Safe to cache masked stages because `masks_key` is part of `StageFullCacheKey`.
                                    stage_full_cache.put(full_key, unblended.clone());
                                    if can_blend_from_full && (stage.strength - 1.0).abs() > 1e-6 {
                                        rawsuite_develop_ai::blend_linear_rgb(
                                            &working_crop,
                                            &unblended,
                                            stage.strength,
                                        )
                                    } else {
                                        unblended
                                    }
                                };
                                working_crop = if let Some(mask_crop) = precomputed_mask_crop {
                                    apply_masked_rgb(&working_crop, &processed_crop, &mask_crop)
                                        .map_err(|error| error.to_string())?
                                } else {
                                    processed_crop
                                };
                            }
                        }
                        if let Some(k) = step_keys.get(step_idx) {
                            prior_steps.push(k.clone());
                        }
                    }
                    let proxy_crop = if is_full_res_proxy {
                        working_crop
                    } else {
                        rawsuite_develop_io::resize_linear_rgb_lanczos2(
                            &working_crop,
                            ai_region.width,
                            ai_region.height,
                            region.width,
                            region.height,
                        )
                    };
                    paste_rgb(&mut linear_rgb, width, region, &proxy_crop);
                    let xyz = raw.linear_rgb_to_xyz_rgba_f32_with_dimensions(
                        &linear_rgb,
                        width,
                        height,
                    )?;
                    let xyz_f16_bytes = rawsuite_develop_gpu::f32_slice_to_f16_bytes(&xyz);
                    Ok::<_, String>((width, height, xyz_f16_bytes))
                })();

                if cancel.load(Ordering::Relaxed) {
                    continue;
                }
                let response = match result {
                    Ok((width, height, xyz_f16_bytes)) => {
                        result_cache.put(
                            cache_key,
                            (width, height, xyz_f16_bytes.clone()),
                        );
                        Response::Complete {
                            generation,
                            path,
                            width,
                            height,
                            xyz_f16_bytes,
                            elapsed_ms: started.elapsed().as_secs_f32() * 1000.0,
                        }
                    }
                    Err(error) => Response::Failed {
                        generation,
                        path,
                        error,
                    },
                };
                let _ = response_tx.send(response);
                egui_ctx.request_repaint();
            }
        })
        .expect("spawn AI denoise worker");
    (request_tx, response_rx)
}

pub(super) fn combine_mask_layers_coverage_with_opacities(
    mask_layers: &[(MaskLayer, f32)],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let mut combined: Option<Vec<u8>> = None;
    for (layer, opacity) in mask_layers {
        let mut cov = rasterize_mask_layer(layer, width, height).map_err(|e| e.to_string())?;
        let op = opacity.clamp(0.0, 1.0);
        if (op - 1.0).abs() > 1e-4 {
            for v in &mut cov {
                *v = ((*v as f32) * op).round().clamp(0.0, 255.0) as u8;
            }
        }
        if let Some(acc) = &mut combined {
            for (dst, &src) in acc.iter_mut().zip(cov.iter()) {
                if src > *dst {
                    *dst = src;
                }
            }
        } else {
            combined = Some(cov);
        }
    }
    Ok(combined.unwrap_or_else(|| vec![0; width as usize * height as usize]))
}

impl PreviewRegion {
    pub(super) fn contains(self, inner: Self) -> bool {
        inner.x >= self.x
            && inner.y >= self.y
            && inner.x.saturating_add(inner.width) <= self.x.saturating_add(self.width)
            && inner.y.saturating_add(inner.height) <= self.y.saturating_add(self.height)
    }

    pub(super) fn clamp_to(self, width: u32, height: u32) -> Option<Self> {
        let x = self.x.min(width);
        let y = self.y.min(height);
        let right = self.x.saturating_add(self.width).min(width);
        let bottom = self.y.saturating_add(self.height).min(height);
        (right > x && bottom > y).then_some(Self {
            x,
            y,
            width: right - x,
            height: bottom - y,
        })
    }
}

fn crop_rgb(rgb: &[f32], image_width: u32, region: PreviewRegion) -> Vec<f32> {
    let mut crop = Vec::with_capacity(region.width as usize * region.height as usize * 3);
    for y in region.y..region.y + region.height {
        let start = (y as usize * image_width as usize + region.x as usize) * 3;
        let end = start + region.width as usize * 3;
        crop.extend_from_slice(&rgb[start..end]);
    }
    crop
}

fn paste_rgb(rgb: &mut [f32], image_width: u32, region: PreviewRegion, crop: &[f32]) {
    for y in 0..region.height {
        let image_start = ((region.y + y) as usize * image_width as usize + region.x as usize) * 3;
        let crop_start = y as usize * region.width as usize * 3;
        let row_len = region.width as usize * 3;
        rgb[image_start..image_start + row_len]
            .copy_from_slice(&crop[crop_start..crop_start + row_len]);
    }
}

fn crop_mask(
    mask: &[u8],
    image_width: u32,
    image_height: u32,
    region: PreviewRegion,
) -> Result<Vec<u8>, String> {
    let expected_len = image_width as usize * image_height as usize;
    if image_width == 0 || image_height == 0 || expected_len != mask.len() {
        return Err("AI Denoise mask dimensions do not match the preview".into());
    }
    if region.x.saturating_add(region.width) > image_width
        || region.y.saturating_add(region.height) > image_height
    {
        return Err("AI Denoise mask region is outside the preview".into());
    }
    let mut crop = Vec::with_capacity(region.width as usize * region.height as usize);
    for y in region.y..region.y + region.height {
        let start = y as usize * image_width as usize + region.x as usize;
        crop.extend_from_slice(&mask[start..start + region.width as usize]);
    }
    Ok(crop)
}

pub(super) fn model_path() -> Result<PathBuf, String> {
    resolve_ai_model_path(rawsuite_develop_ai::MODEL_FILE, "AI denoise")
}

type RestoreModelSpec = (PathBuf, &'static str, &'static str, f32, f32);

fn resolve_restore_model_spec(
    is_sharpen: bool,
    model_id: &str,
) -> Result<Option<RestoreModelSpec>, String> {
    if is_sharpen {
        match model_id {
            rawsuite_develop_core::AI_SHARPEN_FAST_MODEL_ID => Ok(None),
            rawsuite_develop_core::AI_SHARPEN_REDS_MODEL_ID => Ok(Some((
                resolve_ai_model_path(rawsuite_develop_ai::NAFNET_REDS_MODEL_FILE, "NAFNet REDS")?,
                rawsuite_develop_ai::NAFNET_REDS_MODEL_SHA256,
                "NAFNet REDS",
                5.0,
                5.0,
            ))),
            rawsuite_develop_core::AI_SHARPEN_RESTORMER_DEFOCUS_MODEL_ID => Ok(Some((
                resolve_ai_model_path(
                    rawsuite_develop_ai::RESTORMER_DEFOCUS_MODEL_FILE,
                    "Restormer Defocus",
                )?,
                rawsuite_develop_ai::RESTORMER_DEFOCUS_MODEL_SHA256,
                "Restormer Defocus",
                5.0,
                5.0,
            ))),
            rawsuite_develop_core::AI_SHARPEN_RESTORMER_MOTION_MODEL_ID => Ok(Some((
                resolve_ai_model_path(
                    rawsuite_develop_ai::RESTORMER_MOTION_MODEL_FILE,
                    "Restormer Motion",
                )?,
                rawsuite_develop_ai::RESTORMER_MOTION_MODEL_SHA256,
                "Restormer Motion",
                5.0,
                5.0,
            ))),
            rawsuite_develop_core::AI_SHARPEN_SCUNET_GAN_MODEL_ID => Ok(Some((
                resolve_ai_model_path(rawsuite_develop_ai::SCUNET_GAN_MODEL_FILE, "SCUNet GAN")?,
                rawsuite_develop_ai::SCUNET_GAN_MODEL_SHA256,
                "SCUNet GAN",
                5.0,
                5.0,
            ))),
            _ => Ok(Some((
                resolve_ai_model_path(rawsuite_develop_ai::SHARPEN_MODEL_FILE, "AI sharpen")?,
                rawsuite_develop_ai::SHARPEN_MODEL_SHA256,
                "AI sharpen",
                5.0,
                5.0,
            ))),
        }
    } else {
        match model_id {
            rawsuite_develop_core::AI_DENOISE_NAFNET_SIDD_MODEL_ID => Ok(Some((
                resolve_ai_model_path(rawsuite_develop_ai::NAFNET_SIDD_MODEL_FILE, "NAFNet SIDD")?,
                rawsuite_develop_ai::NAFNET_SIDD_MODEL_SHA256,
                "NAFNet SIDD",
                20.0,
                1.0,
            ))),
            rawsuite_develop_core::AI_DENOISE_SCUNET_PSNR_MODEL_ID => Ok(Some((
                resolve_ai_model_path(rawsuite_develop_ai::SCUNET_PSNR_MODEL_FILE, "SCUNet PSNR")?,
                rawsuite_develop_ai::SCUNET_PSNR_MODEL_SHA256,
                "SCUNet PSNR",
                20.0,
                1.0,
            ))),
            rawsuite_develop_core::AI_DENOISE_SCUNET_GAN_MODEL_ID => Ok(Some((
                resolve_ai_model_path(rawsuite_develop_ai::SCUNET_GAN_MODEL_FILE, "SCUNet GAN")?,
                rawsuite_develop_ai::SCUNET_GAN_MODEL_SHA256,
                "SCUNet GAN",
                20.0,
                1.0,
            ))),
            _ => Ok(None),
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_ai_denoise(
    model_id: &str,
    use_gpu: bool,
    rgb: &[f32],
    width: u32,
    height: u32,
    strength: f32,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(usize, usize),
) -> Result<Vec<f32>, String> {
    run_ai_denoise_with_roi(
        model_id,
        use_gpu,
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
pub(super) fn run_ai_denoise_with_roi(
    model_id: &str,
    use_gpu: bool,
    rgb: &[f32],
    width: u32,
    height: u32,
    strength: f32,
    roi_mask: Option<&[u8]>,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(usize, usize),
) -> Result<Vec<f32>, String> {
    match model_id {
        rawsuite_develop_core::AI_DENOISE_NAFNET_SIDD_MODEL_ID => {
            let path = resolve_ai_model_path(
                rawsuite_develop_ai::NAFNET_SIDD_MODEL_FILE,
                "NAFNet SIDD",
            )?;
            rawsuite_develop_ai::restore_linear_rgb_with_roi_progress(
                &path,
                rawsuite_develop_ai::NAFNET_SIDD_MODEL_SHA256,
                "NAFNet SIDD",
                use_gpu,
                rgb,
                width,
                height,
                strength,
                20.0,
                1.0,
                roi_mask,
                cancel,
                on_progress,
            )
        }
        rawsuite_develop_core::AI_DENOISE_SCUNET_PSNR_MODEL_ID => {
            let path = resolve_ai_model_path(
                rawsuite_develop_ai::SCUNET_PSNR_MODEL_FILE,
                "SCUNet PSNR",
            )?;
            rawsuite_develop_ai::restore_linear_rgb_with_roi_progress(
                &path,
                rawsuite_develop_ai::SCUNET_PSNR_MODEL_SHA256,
                "SCUNet PSNR",
                use_gpu,
                rgb,
                width,
                height,
                strength,
                20.0,
                1.0,
                roi_mask,
                cancel,
                on_progress,
            )
        }
        rawsuite_develop_core::AI_DENOISE_SCUNET_GAN_MODEL_ID => {
            let path = resolve_ai_model_path(
                rawsuite_develop_ai::SCUNET_GAN_MODEL_FILE,
                "SCUNet GAN",
            )?;
            rawsuite_develop_ai::restore_linear_rgb_with_roi_progress(
                &path,
                rawsuite_develop_ai::SCUNET_GAN_MODEL_SHA256,
                "SCUNet GAN",
                use_gpu,
                rgb,
                width,
                height,
                strength,
                20.0,
                1.0,
                roi_mask,
                cancel,
                on_progress,
            )
        }
        _ => {
            let path = model_path()?;
            rawsuite_develop_ai::denoise_linear_rgb_with_ep_roi_progress(
                &path,
                use_gpu,
                rgb,
                width,
                height,
                strength,
                roi_mask,
                cancel,
                on_progress,
            )
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_ai_sharpen(
    model_id: &str,
    use_gpu: bool,
    rgb: &[f32],
    width: u32,
    height: u32,
    strength: f32,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(usize, usize),
) -> Result<Vec<f32>, String> {
    run_ai_sharpen_with_roi(
        model_id,
        use_gpu,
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
pub(super) fn run_ai_sharpen_with_roi(
    model_id: &str,
    use_gpu: bool,
    rgb: &[f32],
    width: u32,
    height: u32,
    strength: f32,
    roi_mask: Option<&[u8]>,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(usize, usize),
) -> Result<Vec<f32>, String> {
    match model_id {
        rawsuite_develop_core::AI_SHARPEN_FAST_MODEL_ID => {
            rawsuite_develop_ai::deconvolve_linear_rgb_with_progress(
                rgb,
                width,
                height,
                strength,
                cancel,
                on_progress,
            )
        }
        rawsuite_develop_core::AI_SHARPEN_REDS_MODEL_ID => {
            let path = resolve_ai_model_path(
                rawsuite_develop_ai::NAFNET_REDS_MODEL_FILE,
                "NAFNet REDS",
            )?;
            rawsuite_develop_ai::restore_linear_rgb_with_roi_progress(
                &path,
                rawsuite_develop_ai::NAFNET_REDS_MODEL_SHA256,
                "NAFNet REDS",
                use_gpu,
                rgb,
                width,
                height,
                strength,
                5.0,
                5.0,
                roi_mask,
                cancel,
                on_progress,
            )
        }
        rawsuite_develop_core::AI_SHARPEN_RESTORMER_DEFOCUS_MODEL_ID => {
            let path = resolve_ai_model_path(
                rawsuite_develop_ai::RESTORMER_DEFOCUS_MODEL_FILE,
                "Restormer Defocus",
            )?;
            rawsuite_develop_ai::restore_linear_rgb_with_roi_progress(
                &path,
                rawsuite_develop_ai::RESTORMER_DEFOCUS_MODEL_SHA256,
                "Restormer Defocus",
                use_gpu,
                rgb,
                width,
                height,
                strength,
                5.0,
                5.0,
                roi_mask,
                cancel,
                on_progress,
            )
        }
        rawsuite_develop_core::AI_SHARPEN_RESTORMER_MOTION_MODEL_ID => {
            let path = resolve_ai_model_path(
                rawsuite_develop_ai::RESTORMER_MOTION_MODEL_FILE,
                "Restormer Motion",
            )?;
            rawsuite_develop_ai::restore_linear_rgb_with_roi_progress(
                &path,
                rawsuite_develop_ai::RESTORMER_MOTION_MODEL_SHA256,
                "Restormer Motion",
                use_gpu,
                rgb,
                width,
                height,
                strength,
                5.0,
                5.0,
                roi_mask,
                cancel,
                on_progress,
            )
        }
        rawsuite_develop_core::AI_SHARPEN_SCUNET_GAN_MODEL_ID => {
            let path = resolve_ai_model_path(
                rawsuite_develop_ai::SCUNET_GAN_MODEL_FILE,
                "SCUNet GAN",
            )?;
            rawsuite_develop_ai::restore_linear_rgb_with_roi_progress(
                &path,
                rawsuite_develop_ai::SCUNET_GAN_MODEL_SHA256,
                "SCUNet GAN",
                use_gpu,
                rgb,
                width,
                height,
                strength,
                5.0,
                5.0,
                roi_mask,
                cancel,
                on_progress,
            )
        }
        _ => {
            let path = resolve_ai_model_path(rawsuite_develop_ai::SHARPEN_MODEL_FILE, "AI sharpen")?;
            rawsuite_develop_ai::restore_linear_rgb_with_roi_progress(
                &path,
                rawsuite_develop_ai::SHARPEN_MODEL_SHA256,
                "AI sharpen",
                use_gpu,
                rgb,
                width,
                height,
                strength,
                5.0,
                5.0,
                roi_mask,
                cancel,
                on_progress,
            )
        }
    }
}

pub(super) fn run_ai_upscale_2x<F>(
    use_gpu: bool,
    rgba8: &[u8],
    width: u32,
    height: u32,
    cancel: &AtomicBool,
    on_progress: &mut F,
) -> Result<(Vec<u8>, u32, u32), String>
where
    F: FnMut(usize, usize),
{
    let path = resolve_ai_model_path(rawsuite_develop_ai::UPSCALE_MODEL_FILE, "AI Upscale 2x")?;
    rawsuite_develop_ai::upscale_2x_srgb_rgba8_with_progress(
        &path,
        rgba8,
        width,
        height,
        use_gpu,
        cancel,
        on_progress,
    )
}

fn ai_model_candidates(exe_dir: Option<&std::path::Path>, model_file: &str) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(directory) = exe_dir {
        // Portable zip / Windows MSI / Linux & macOS tarballs: resources/ai next to executable
        candidates.push(directory.join("resources").join("ai").join(model_file));
        if let Some(parent_dir) = directory.parent() {
            // macOS .app bundle: Contents/MacOS/<bin> -> Contents/Resources/ai
            candidates.push(parent_dir.join("Resources").join("ai").join(model_file));
            // Linux .deb / AppImage FHS layout: usr/bin/<bin> -> usr/share/rawsuite-develop/resources/ai
            candidates.push(
                parent_dir
                    .join("share")
                    .join("rawsuite-develop")
                    .join("resources")
                    .join("ai")
                    .join(model_file),
            );
        }
    }

    candidates.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("resources")
            .join("ai")
            .join(model_file),
    );
    candidates
}

pub(super) fn resolve_ai_model_path(model_file: &str, label: &str) -> Result<PathBuf, String> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|executable| executable.parent().map(std::path::Path::to_path_buf));
    ai_model_candidates(exe_dir.as_deref(), model_file)
        .into_iter()
        .find(|path| path.is_file())
        .ok_or_else(|| {
            format!(
                "Pinned {label} model '{model_file}' was not found beside the app or in the app resources"
            )
        })
}

/// Cached snapshot of which bundled AI models are present on disk.
#[derive(Clone, Copy, Debug)]
pub(super) struct AiModelAvailability {
    pub ivme_denoise: bool,
    pub scunet_gan: bool,
    pub scunet_psnr: bool,
    pub nafnet_sidd: bool,
    pub nafnet_gopro_sharpen: bool,
    pub nafnet_reds_sharpen: bool,
    pub restormer_defocus: bool,
    pub restormer_motion: bool,
    pub depth_v2_small: bool,
    pub depth_v2_base: bool,
    pub depth_v3_base: bool,
    pub depth_pro: bool,
    pub mobile_sam: bool,
    pub semantic_ade20k: bool,
    pub upscale_swin2sr: bool,
}

impl AiModelAvailability {
    fn detect() -> Self {
        let has = |file: &str| resolve_ai_model_path(file, "").is_ok();
        let has_da3 = resolve_ai_model_path(rawsuite_develop_ai::DEPTH_V3_BASE_MODEL_FILE, "")
            .ok()
            .is_some_and(|p| {
                p.parent()
                    .map(|dir| dir.join(rawsuite_develop_ai::DEPTH_V3_BASE_DATA_FILE).is_file())
                    .unwrap_or(false)
            });
        let has_sam = has(rawsuite_develop_ai::SEGMENTATION_ENCODER_FILE)
            && has(rawsuite_develop_ai::SEGMENTATION_DECODER_FILE);
        Self {
            ivme_denoise: has(rawsuite_develop_ai::MODEL_FILE),
            scunet_gan: has(rawsuite_develop_ai::SCUNET_GAN_MODEL_FILE),
            scunet_psnr: has(rawsuite_develop_ai::SCUNET_PSNR_MODEL_FILE),
            nafnet_sidd: has(rawsuite_develop_ai::NAFNET_SIDD_MODEL_FILE),
            nafnet_gopro_sharpen: has(rawsuite_develop_ai::SHARPEN_MODEL_FILE),
            nafnet_reds_sharpen: has(rawsuite_develop_ai::NAFNET_REDS_MODEL_FILE),
            restormer_defocus: has(rawsuite_develop_ai::RESTORMER_DEFOCUS_MODEL_FILE),
            restormer_motion: has(rawsuite_develop_ai::RESTORMER_MOTION_MODEL_FILE),
            depth_v2_small: has(rawsuite_develop_ai::DEPTH_MODEL_FILE),
            depth_v2_base: has(rawsuite_develop_ai::DEPTH_V2_BASE_MODEL_FILE),
            depth_v3_base: has_da3,
            depth_pro: has(rawsuite_develop_ai::DEPTH_PRO_MODEL_FILE),
            mobile_sam: has_sam,
            semantic_ade20k: has(rawsuite_develop_ai::SEMANTIC_MODEL_FILE),
            upscale_swin2sr: has(rawsuite_develop_ai::UPSCALE_MODEL_FILE),
        }
    }

    pub(super) fn denoise_model_available(&self, model_id: &str) -> bool {
        match model_id {
            rawsuite_develop_core::AI_DENOISE_SCUNET_GAN_MODEL_ID => self.scunet_gan,
            rawsuite_develop_core::AI_DENOISE_SCUNET_PSNR_MODEL_ID => self.scunet_psnr,
            rawsuite_develop_core::AI_DENOISE_NAFNET_SIDD_MODEL_ID => self.nafnet_sidd,
            _ => self.ivme_denoise,
        }
    }

    pub(super) fn any_denoise_model(&self) -> bool {
        self.ivme_denoise || self.scunet_gan || self.scunet_psnr || self.nafnet_sidd
    }

    pub(super) fn first_available_denoise_model_id(&self) -> Option<&'static str> {
        if self.scunet_gan {
            Some(rawsuite_develop_core::AI_DENOISE_SCUNET_GAN_MODEL_ID)
        } else if self.ivme_denoise {
            Some(rawsuite_develop_core::AI_DENOISE_MODEL_ID)
        } else if self.nafnet_sidd {
            Some(rawsuite_develop_core::AI_DENOISE_NAFNET_SIDD_MODEL_ID)
        } else if self.scunet_psnr {
            Some(rawsuite_develop_core::AI_DENOISE_SCUNET_PSNR_MODEL_ID)
        } else {
            None
        }
    }

    pub(super) fn sharpen_model_available(&self, model_id: &str) -> bool {
        match model_id {
            rawsuite_develop_core::AI_SHARPEN_FAST_MODEL_ID => true,
            rawsuite_develop_core::AI_SHARPEN_REDS_MODEL_ID => self.nafnet_reds_sharpen,
            rawsuite_develop_core::AI_SHARPEN_RESTORMER_DEFOCUS_MODEL_ID => self.restormer_defocus,
            rawsuite_develop_core::AI_SHARPEN_RESTORMER_MOTION_MODEL_ID => self.restormer_motion,
            rawsuite_develop_core::AI_SHARPEN_SCUNET_GAN_MODEL_ID => self.scunet_gan,
            _ => self.nafnet_gopro_sharpen,
        }
    }

    pub(super) fn depth_model_available(&self, model_id: &str) -> bool {
        match model_id {
            rawsuite_develop_core::AI_LENS_BLUR_MODEL_ID => self.depth_v2_small,
            rawsuite_develop_core::AI_LENS_BLUR_V3_BASE_MODEL_ID => self.depth_v3_base,
            rawsuite_develop_core::AI_LENS_BLUR_DEPTH_PRO_MODEL_ID => self.depth_pro,
            _ => self.depth_v2_base,
        }
    }

    pub(super) fn any_depth_model(&self) -> bool {
        self.depth_v2_small || self.depth_v2_base || self.depth_v3_base || self.depth_pro
    }

    pub(super) fn first_available_depth_model_id(&self) -> Option<&'static str> {
        if self.depth_v2_base {
            Some(rawsuite_develop_core::AI_LENS_BLUR_V2_BASE_MODEL_ID)
        } else if self.depth_v2_small {
            Some(rawsuite_develop_core::AI_LENS_BLUR_MODEL_ID)
        } else if self.depth_v3_base {
            Some(rawsuite_develop_core::AI_LENS_BLUR_V3_BASE_MODEL_ID)
        } else if self.depth_pro {
            Some(rawsuite_develop_core::AI_LENS_BLUR_DEPTH_PRO_MODEL_ID)
        } else {
            None
        }
    }
}

pub(super) fn model_availability() -> &'static AiModelAvailability {
    static AVAILABILITY: std::sync::OnceLock<AiModelAvailability> = std::sync::OnceLock::new();
    AVAILABILITY.get_or_init(AiModelAvailability::detect)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_availability_fallbacks_handle_missing_models() {
        let none = AiModelAvailability {
            ivme_denoise: false,
            scunet_gan: false,
            scunet_psnr: false,
            nafnet_sidd: false,
            nafnet_gopro_sharpen: false,
            nafnet_reds_sharpen: false,
            restormer_defocus: false,
            restormer_motion: false,
            depth_v2_small: false,
            depth_v2_base: false,
            depth_v3_base: false,
            depth_pro: false,
            mobile_sam: false,
            semantic_ade20k: false,
            upscale_swin2sr: false,
        };
        assert!(!none.any_denoise_model());
        assert_eq!(none.first_available_denoise_model_id(), None);
        assert!(!none.any_depth_model());
        assert_eq!(none.first_available_depth_model_id(), None);
        // Fast Deconvolution requires no ONNX model file.
        assert!(none.sharpen_model_available(rawsuite_develop_core::AI_SHARPEN_FAST_MODEL_ID));
        assert!(!none.sharpen_model_available(rawsuite_develop_core::AI_SHARPEN_MODEL_ID));

        let partial = AiModelAvailability {
            nafnet_sidd: true,
            depth_v2_small: true,
            ..none
        };
        assert!(partial.any_denoise_model());
        assert_eq!(
            partial.first_available_denoise_model_id(),
            Some(rawsuite_develop_core::AI_DENOISE_NAFNET_SIDD_MODEL_ID)
        );
        assert!(partial.any_depth_model());
        assert_eq!(
            partial.first_available_depth_model_id(),
            Some(rawsuite_develop_core::AI_LENS_BLUR_MODEL_ID)
        );
    }

    #[test]
    fn preview_region_contains_handles_zoom_in_and_out() {
        let outer = PreviewRegion {
            x: 100,
            y: 200,
            width: 800,
            height: 600,
        };
        let inner = PreviewRegion {
            x: 200,
            y: 250,
            width: 400,
            height: 300,
        };
        let outside = PreviewRegion {
            x: 50,
            y: 250,
            width: 400,
            height: 300,
        };
        assert!(outer.contains(outer));
        assert!(outer.contains(inner));
        assert!(!inner.contains(outer));
        assert!(!outer.contains(outside));
    }

    #[test]
    fn preview_region_crop_and_paste_only_changes_requested_pixels() {
        let mut image = (0..5 * 4 * 3).map(|value| value as f32).collect::<Vec<_>>();
        let region = PreviewRegion {
            x: 1,
            y: 1,
            width: 3,
            height: 2,
        };
        let crop = crop_rgb(&image, 5, region);
        assert_eq!(crop.len(), 18);

        let processed = crop.iter().map(|value| value + 1000.0).collect::<Vec<_>>();
        paste_rgb(&mut image, 5, region, &processed);
        assert_eq!(&image[0..3], &[0.0, 1.0, 2.0]);
        assert_eq!(
            &image[(5 + 1) * 3..(5 + 1) * 3 + 3],
            &[1018.0, 1019.0, 1020.0]
        );
        assert_eq!(&image[(3 * 5 + 4) * 3..], &[57.0, 58.0, 59.0]);
    }

    #[test]
    fn crop_and_paste_rgb_handles_full_image_and_corner_regions() {
        let mut image = (0..4 * 3 * 3).map(|value| value as f32).collect::<Vec<_>>();
        let corner = PreviewRegion {
            x: 3,
            y: 2,
            width: 1,
            height: 1,
        };
        let cropped = crop_rgb(&image, 4, corner);
        assert_eq!(cropped, vec![33.0, 34.0, 35.0]);
        paste_rgb(&mut image, 4, corner, &[99.0, 100.0, 101.0]);
        assert_eq!(&image[33..36], &[99.0, 100.0, 101.0]);
        assert_eq!(&image[0..3], &[0.0, 1.0, 2.0]);
    }

    #[test]
    fn combine_mask_layers_coverage_with_opacities_scales_per_mask() {
        use rawsuite_develop_core::{DevelopParams, MaskKind, compress_mask_raster};
        let mk = |id: u64, cov: Vec<u8>| MaskLayer {
            id,
            label: format!("M{id}"),
            kind: MaskKind::AiSelection,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            enabled: true,
            brush_strokes: Vec::new(),
            linear_gradient: None,
            radial_gradient: None,
            segmentation: Some(compress_mask_raster(2, 1, &cov).expect("mask raster")),
            segmentation_model_id: None,
            segmentation_feather: 0.0,
            invert: false,
            opacity: 1.0,
        };
        let subj = mk(1, vec![255, 0]);
        let bg = mk(2, vec![0, 255]);
        let cov = combine_mask_layers_coverage_with_opacities(
            &[(subj, 1.0), (bg, 0.5)],
            2,
            1,
        )
        .expect("combined coverage");
        assert_eq!(cov[0], 255);
        assert!((cov[1] as i32 - 128).abs() <= 1);
    }
}

#[cfg(test)]
mod real_raw_benchmarks {
    use std::path::Path;

    use super::*;
    use rawsuite_develop_core::{
        CropParams, DevelopParams, ToneMapperChoice, WorkingColorSpace,
    };
    use rawsuite_develop_gpu::{
        DevelopUniforms, GpuContext, ProxyPipeline, TiledPipeline,
    };
    use rawsuite_develop_io::{ExportFormat, RawDecoder, RawlerDecoder, export_image, load_edit_document};

    #[allow(clippy::too_many_arguments)]
    fn render_and_save_full(
        ctx: &GpuContext,
        pipe: &ProxyPipeline,
        raw: &RawImage,
        rgb: &[f32],
        develop: &DevelopParams,
        tone_mapper: ToneMapperChoice,
        out_path: &Path,
    ) {
        let xyz = raw
            .linear_rgb_to_xyz_rgba_f32(rgb)
            .expect("xyz");
        let uniforms = DevelopUniforms::from_params(
            develop,
            &CropParams::default(),
            tone_mapper,
            WorkingColorSpace::LinearRec2020,
            raw.width,
            raw.height,
        );
        let tiled = TiledPipeline::new(pipe);
        let rendered = tiled
            .render_full_res_export_rgba8(ctx, xyz, raw.width, raw.height, 1024, &uniforms)
            .expect("tiled render");
        export_image(
            &rendered.rgba8,
            rendered.width,
            rendered.height,
            ExportFormat::Jpeg { quality: 92 },
            out_path,
        )
        .expect("export jpeg");
    }

    fn mean_luma_grad(rgb: &[f32], w: usize, h: usize) -> f64 {
        let luma = |i: usize| 0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2];
        let mut s = 0.0_f64;
        for y in 0..h - 1 {
            for x in 0..w - 1 {
                let c = luma((y * w + x) * 3);
                let r = luma((y * w + x + 1) * 3);
                let d = luma(((y + 1) * w + x) * 3);
                s += ((c - r).abs() + (c - d).abs()) as f64;
            }
        }
        s / ((w - 1) * (h - 1)) as f64
    }

    #[test]
    #[ignore = "Real-RAW GPU benchmark & sample output generator (DSC00773, DSC01686, DSC06495)"]
    fn bench_real_raw_denoise_and_sharpen_samples() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let out_dir = root.join("docs").join("benchmarks").join("assets");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks/assets");

        let ctx = GpuContext::new_blocking().expect("gpu context");
        let pipe = ProxyPipeline::new(&ctx);
        let cancel = AtomicBool::new(false);

        run_dsc03465_benchmark(&root, &out_dir, &ctx, &pipe, &cancel);
        run_denoise_benchmark_for(&root, &out_dir, &ctx, &pipe, &cancel, "DSC00773.ARW", "DSC00773");
        run_denoise_benchmark_for(&root, &out_dir, &ctx, &pipe, &cancel, "DSC09426.ARW", "DSC09426");
        run_denoise_benchmark_for(&root, &out_dir, &ctx, &pipe, &cancel, "DSC03475.ARW", "DSC03475");
        {
            let arw = root.join("resources").join("denoise-test").join("DSC00773.ARW");
            let raw = RawlerDecoder.decode(&arw).expect("decode DSC00773");
            let doc = load_edit_document(&arw).ok().flatten();
            let develop = doc.as_ref().map(|d| d.develop.clone()).unwrap_or_default();
            let tm = doc.as_ref().map(|d| d.tone_mapper).unwrap_or(ToneMapperChoice::AgX);
            let mp = (raw.width as f64 * raw.height as f64) / 1_000_000.0;
            let base_grad = mean_luma_grad(&raw.data, raw.width as usize, raw.height as usize);
            render_and_save_full(
                &ctx, &pipe, &raw, &raw.data, &develop, tm,
                &out_dir.join("DSC00773_before.jpg"),
            );
            eprintln!("DSC00773.ARW ({}x{}, {mp:.2} MP, ISO={:?}) base_grad={base_grad:.5}", raw.width, raw.height, raw.metadata.iso);

            for (slug, id) in [
                ("ivme", rawsuite_develop_core::AI_DENOISE_MODEL_ID),
                ("nafnet_sidd", rawsuite_develop_core::AI_DENOISE_NAFNET_SIDD_MODEL_ID),
                ("scunet_psnr", rawsuite_develop_core::AI_DENOISE_SCUNET_PSNR_MODEL_ID),
                ("scunet_gan", rawsuite_develop_core::AI_DENOISE_SCUNET_GAN_MODEL_ID),
            ] {
                let t0 = Instant::now();
                let out = run_ai_denoise(id, true, &raw.data, raw.width, raw.height, 1.0, &cancel, &mut |_, _| {}).expect(slug);
                let dt = t0.elapsed().as_secs_f64();
                let g = mean_luma_grad(&out, raw.width as usize, raw.height as usize);
                render_and_save_full(
                    &ctx, &pipe, &raw, &out, &develop, tm,
                    &out_dir.join(format!("DSC00773_{slug}.jpg")),
                );
                eprintln!("  [DSC00773] {slug:<14} | GPU {dt:.3}s ({:.2} s/MP) | grad={g:.5}", dt / mp);
            }
        }

        // 2. Motion blur: DSC01686.ARW (whole image)
        {
            let arw = root.join("resources").join("sharpen-test").join("DSC01686.ARW");
            let raw = RawlerDecoder.decode(&arw).expect("decode DSC01686");
            let doc = load_edit_document(&arw).ok().flatten();
            let develop = doc.as_ref().map(|d| d.develop.clone()).unwrap_or_default();
            let tm = doc.as_ref().map(|d| d.tone_mapper).unwrap_or(ToneMapperChoice::AgX);
            let mp = (raw.width as f64 * raw.height as f64) / 1_000_000.0;
            let base_grad = mean_luma_grad(&raw.data, raw.width as usize, raw.height as usize);
            render_and_save_full(
                &ctx, &pipe, &raw, &raw.data, &develop, tm,
                &out_dir.join("DSC01686_before.jpg"),
            );
            eprintln!("DSC01686.ARW ({}x{}, {mp:.2} MP, ISO={:?}) base_grad={base_grad:.5}", raw.width, raw.height, raw.metadata.iso);

            for (slug, id) in [
                ("fast_deconv", rawsuite_develop_core::AI_SHARPEN_FAST_MODEL_ID),
                ("nafnet_deblur", rawsuite_develop_core::AI_SHARPEN_MODEL_ID),
                ("nafnet_reds", rawsuite_develop_core::AI_SHARPEN_REDS_MODEL_ID),
                ("restormer_motion", rawsuite_develop_core::AI_SHARPEN_RESTORMER_MOTION_MODEL_ID),
            ] {
                let t0 = Instant::now();
                let out = run_ai_sharpen(id, true, &raw.data, raw.width, raw.height, 1.0, &cancel, &mut |_, _| {}).expect(slug);
                let dt = t0.elapsed().as_secs_f64();
                let g = mean_luma_grad(&out, raw.width as usize, raw.height as usize);
                render_and_save_full(
                    &ctx, &pipe, &raw, &out, &develop, tm,
                    &out_dir.join(format!("DSC01686_{slug}.jpg")),
                );
                eprintln!("  [DSC01686] {slug:<16} | GPU {dt:.3}s ({:.2} s/MP) | grad={g:.5}", dt / mp);
            }
        }

        // 3. Out of focus: DSC06495.ARW (whole image)
        {
            let arw = root.join("resources").join("sharpen-test").join("DSC06495.ARW");
            let raw = RawlerDecoder.decode(&arw).expect("decode DSC06495");
            let doc = load_edit_document(&arw).ok().flatten();
            let develop = doc.as_ref().map(|d| d.develop.clone()).unwrap_or_default();
            let tm = doc.as_ref().map(|d| d.tone_mapper).unwrap_or(ToneMapperChoice::AgX);
            let mp = (raw.width as f64 * raw.height as f64) / 1_000_000.0;
            let base_grad = mean_luma_grad(&raw.data, raw.width as usize, raw.height as usize);
            render_and_save_full(
                &ctx, &pipe, &raw, &raw.data, &develop, tm,
                &out_dir.join("DSC06495_before.jpg"),
            );
            eprintln!("DSC06495.ARW ({}x{}, {mp:.2} MP, ISO={:?}) base_grad={base_grad:.5}", raw.width, raw.height, raw.metadata.iso);

            for (slug, id) in [
                ("fast_deconv", rawsuite_develop_core::AI_SHARPEN_FAST_MODEL_ID),
                ("nafnet_deblur", rawsuite_develop_core::AI_SHARPEN_MODEL_ID),
                ("restormer_defocus", rawsuite_develop_core::AI_SHARPEN_RESTORMER_DEFOCUS_MODEL_ID),
            ] {
                let t0 = Instant::now();
                let out = run_ai_sharpen(id, true, &raw.data, raw.width, raw.height, 1.0, &cancel, &mut |_, _| {}).expect(slug);
                let dt = t0.elapsed().as_secs_f64();
                let g = mean_luma_grad(&out, raw.width as usize, raw.height as usize);
                render_and_save_full(
                    &ctx, &pipe, &raw, &out, &develop, tm,
                    &out_dir.join(format!("DSC06495_{slug}.jpg")),
                );
                eprintln!("  [DSC06495] {slug:<17} | GPU {dt:.3}s ({:.2} s/MP) | grad={g:.5}", dt / mp);
            }
        }

        run_dsc09729_benchmark(&root, &out_dir, &ctx, &pipe, &cancel);
    }

    #[test]
    #[ignore = "Real-RAW GPU benchmark & sample outputs for general denoise images DSC09426.ARW and DSC03475.ARW"]
    fn bench_real_raw_general_denoise() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let out_dir = root.join("docs").join("benchmarks").join("assets");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks/assets");
        let ctx = GpuContext::new_blocking().expect("gpu context");
        let pipe = ProxyPipeline::new(&ctx);
        let cancel = AtomicBool::new(false);
        run_denoise_benchmark_for(&root, &out_dir, &ctx, &pipe, &cancel, "DSC09426.ARW", "DSC09426");
        run_denoise_benchmark_for(&root, &out_dir, &ctx, &pipe, &cancel, "DSC03475.ARW", "DSC03475");
    }

    fn run_denoise_benchmark_for(
        root: &Path,
        out_dir: &Path,
        ctx: &GpuContext,
        pipe: &ProxyPipeline,
        cancel: &AtomicBool,
        filename: &str,
        prefix: &str,
    ) {
        let arw = root.join("resources").join("denoise-test").join(filename);
        let raw = RawlerDecoder.decode(&arw).expect(filename);
        let doc = load_edit_document(&arw).ok().flatten();
        let develop = doc.as_ref().map(|d| d.develop.clone()).unwrap_or_default();
        let tm = doc.as_ref().map(|d| d.tone_mapper).unwrap_or(ToneMapperChoice::AgX);
        let mp = (raw.width as f64 * raw.height as f64) / 1_000_000.0;
        let base_grad = mean_luma_grad(&raw.data, raw.width as usize, raw.height as usize);
        render_and_save_full(
            ctx, pipe, &raw, &raw.data, &develop, tm,
            &out_dir.join(format!("{prefix}_before.jpg")),
        );
        eprintln!(
            "{filename} ({}x{}, {mp:.2} MP, ISO={:?}) base_grad={base_grad:.5}",
            raw.width, raw.height, raw.metadata.iso
        );

        for (slug, id) in [
            ("ivme", rawsuite_develop_core::AI_DENOISE_MODEL_ID),
            ("nafnet_sidd", rawsuite_develop_core::AI_DENOISE_NAFNET_SIDD_MODEL_ID),
            ("scunet_psnr", rawsuite_develop_core::AI_DENOISE_SCUNET_PSNR_MODEL_ID),
            ("scunet_gan", rawsuite_develop_core::AI_DENOISE_SCUNET_GAN_MODEL_ID),
        ] {
            let t0 = Instant::now();
            let out = run_ai_denoise(id, true, &raw.data, raw.width, raw.height, 1.0, cancel, &mut |_, _| {}).expect(slug);
            let dt = t0.elapsed().as_secs_f64();
            let g = mean_luma_grad(&out, raw.width as usize, raw.height as usize);
            render_and_save_full(
                ctx, pipe, &raw, &out, &develop, tm,
                &out_dir.join(format!("{prefix}_{slug}.jpg")),
            );
            eprintln!("  [{prefix}] {slug:<14} | GPU {dt:.3}s ({:.2} s/MP) | grad={g:.5}", dt / mp);
        }
    }

    #[test]
    #[ignore = "Real-RAW GPU benchmark & sample outputs for low-light image DSC03465.ARW"]
    fn bench_real_raw_dsc03465() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let out_dir = root.join("docs").join("benchmarks").join("assets");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks/assets");
        let ctx = GpuContext::new_blocking().expect("gpu context");
        let pipe = ProxyPipeline::new(&ctx);
        let cancel = AtomicBool::new(false);
        run_dsc03465_benchmark(&root, &out_dir, &ctx, &pipe, &cancel);
    }

    fn run_dsc03465_benchmark(
        root: &Path,
        out_dir: &Path,
        ctx: &GpuContext,
        pipe: &ProxyPipeline,
        cancel: &AtomicBool,
    ) {
        let arw = root.join("resources").join("denoise-test").join("DSC03465.ARW");
        let raw = RawlerDecoder.decode(&arw).expect("decode DSC03465");
        let doc = load_edit_document(&arw).ok().flatten();
        let develop = doc.as_ref().map(|d| d.develop.clone()).unwrap_or_default();
        let tm = doc.as_ref().map(|d| d.tone_mapper).unwrap_or(ToneMapperChoice::AgX);
        let mp = (raw.width as f64 * raw.height as f64) / 1_000_000.0;
        let base_grad = mean_luma_grad(&raw.data, raw.width as usize, raw.height as usize);
        render_and_save_full(
            ctx, pipe, &raw, &raw.data, &develop, tm,
            &out_dir.join("DSC03465_before.jpg"),
        );
        eprintln!(
            "DSC03465.ARW ({}x{}, {mp:.2} MP, ISO={:?}) base_grad={base_grad:.5}",
            raw.width, raw.height, raw.metadata.iso
        );

        for (slug, id) in [
            ("ivme", rawsuite_develop_core::AI_DENOISE_MODEL_ID),
            ("nafnet_sidd", rawsuite_develop_core::AI_DENOISE_NAFNET_SIDD_MODEL_ID),
            ("scunet_psnr", rawsuite_develop_core::AI_DENOISE_SCUNET_PSNR_MODEL_ID),
            ("scunet_gan", rawsuite_develop_core::AI_DENOISE_SCUNET_GAN_MODEL_ID),
        ] {
            let t0 = Instant::now();
            let out = run_ai_denoise(id, true, &raw.data, raw.width, raw.height, 1.0, cancel, &mut |_, _| {}).expect(slug);
            let dt = t0.elapsed().as_secs_f64();
            let g = mean_luma_grad(&out, raw.width as usize, raw.height as usize);
            render_and_save_full(
                ctx, pipe, &raw, &out, &develop, tm,
                &out_dir.join(format!("DSC03465_{slug}.jpg")),
            );
            eprintln!("  [DSC03465] {slug:<14} | GPU {dt:.3}s ({:.2} s/MP) | grad={g:.5}", dt / mp);
        }
    }

    #[test]
    #[ignore = "Real-RAW GPU benchmark & sample outputs for soft image DSC09729.ARW"]
    fn bench_real_raw_dsc09729() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let out_dir = root.join("docs").join("benchmarks").join("assets");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks/assets");
        let ctx = GpuContext::new_blocking().expect("gpu context");
        let pipe = ProxyPipeline::new(&ctx);
        let cancel = AtomicBool::new(false);
        run_dsc09729_benchmark(&root, &out_dir, &ctx, &pipe, &cancel);
    }

    fn run_dsc09729_benchmark(
        root: &Path,
        out_dir: &Path,
        ctx: &GpuContext,
        pipe: &ProxyPipeline,
        cancel: &AtomicBool,
    ) {
        let arw = root.join("resources").join("sharpen-test").join("DSC09729.ARW");
        let raw = RawlerDecoder.decode(&arw).expect("decode DSC09729");
        let doc = load_edit_document(&arw).ok().flatten();
        let develop = doc.as_ref().map(|d| d.develop.clone()).unwrap_or_default();
        let tm = doc.as_ref().map(|d| d.tone_mapper).unwrap_or(ToneMapperChoice::AgX);
        let mp = (raw.width as f64 * raw.height as f64) / 1_000_000.0;
        let base_grad = mean_luma_grad(&raw.data, raw.width as usize, raw.height as usize);
        render_and_save_full(
            ctx, pipe, &raw, &raw.data, &develop, tm,
            &out_dir.join("DSC09729_before.jpg"),
        );
        eprintln!(
            "DSC09729.ARW ({}x{}, {mp:.2} MP, ISO={:?}) base_grad={base_grad:.5}",
            raw.width, raw.height, raw.metadata.iso
        );

        for (slug, id) in [
            ("fast_deconv", rawsuite_develop_core::AI_SHARPEN_FAST_MODEL_ID),
            ("nafnet_deblur", rawsuite_develop_core::AI_SHARPEN_MODEL_ID),
            ("nafnet_reds", rawsuite_develop_core::AI_SHARPEN_REDS_MODEL_ID),
            ("restormer_defocus", rawsuite_develop_core::AI_SHARPEN_RESTORMER_DEFOCUS_MODEL_ID),
            ("restormer_motion", rawsuite_develop_core::AI_SHARPEN_RESTORMER_MOTION_MODEL_ID),
        ] {
            let t0 = Instant::now();
            let out = run_ai_sharpen(id, true, &raw.data, raw.width, raw.height, 1.0, cancel, &mut |_, _| {}).expect(slug);
            let dt = t0.elapsed().as_secs_f64();
            let g = mean_luma_grad(&out, raw.width as usize, raw.height as usize);
            render_and_save_full(
                ctx, pipe, &raw, &out, &develop, tm,
                &out_dir.join(format!("DSC09729_{slug}.jpg")),
            );
            eprintln!("  [DSC09729] {slug:<17} | GPU {dt:.3}s ({:.2} s/MP) | grad={g:.5}", dt / mp);
        }
    }

    #[test]
    #[ignore = "Real-RAW GPU strength-sweep benchmark (50..1000%) for denoise on DSC00773.ARW"]
    fn bench_real_raw_denoise_strength_sweep() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let out_dir = root.join("docs").join("benchmarks").join("assets");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks/assets");
        let ctx = GpuContext::new_blocking().expect("gpu context");
        let pipe = ProxyPipeline::new(&ctx);
        let cancel = AtomicBool::new(false);

        let arw = root.join("resources").join("denoise-test").join("DSC00773.ARW");
        let raw = RawlerDecoder.decode(&arw).expect("decode DSC00773");
        let doc = load_edit_document(&arw).ok().flatten();
        let develop = doc.as_ref().map(|d| d.develop.clone()).unwrap_or_default();
        let tm = doc.as_ref().map(|d| d.tone_mapper).unwrap_or(ToneMapperChoice::AgX);
        let mp = (raw.width as f64 * raw.height as f64) / 1_000_000.0;
        let base_grad = mean_luma_grad(&raw.data, raw.width as usize, raw.height as usize);
        eprintln!(
            "Denoise strength sweep: DSC00773.ARW ({}x{}, {mp:.2} MP, ISO={:?}) base_grad={base_grad:.5}",
            raw.width, raw.height, raw.metadata.iso
        );

        let strengths_pct = [50_u32, 100, 250, 500, 1000];
        for (slug, id) in [
            ("ivme", rawsuite_develop_core::AI_DENOISE_MODEL_ID),
            ("nafnet_sidd", rawsuite_develop_core::AI_DENOISE_NAFNET_SIDD_MODEL_ID),
            ("scunet_psnr", rawsuite_develop_core::AI_DENOISE_SCUNET_PSNR_MODEL_ID),
            ("scunet_gan", rawsuite_develop_core::AI_DENOISE_SCUNET_GAN_MODEL_ID),
        ] {
            for pct in strengths_pct {
                let strength = pct as f32 / 100.0;
                let t0 = Instant::now();
                let out = run_ai_denoise(id, true, &raw.data, raw.width, raw.height, strength, &cancel, &mut |_, _| {})
                    .unwrap_or_else(|e| panic!("{slug} @ {pct}% failed: {e}"));
                let dt = t0.elapsed().as_secs_f64();
                let g = mean_luma_grad(&out, raw.width as usize, raw.height as usize);
                render_and_save_full(
                    &ctx, &pipe, &raw, &out, &develop, tm,
                    &out_dir.join(format!("DSC00773_{slug}_s{pct}.jpg")),
                );
                eprintln!(
                    "  [DSC00773] {slug:<14} @ {pct:>4}% | GPU {dt:.3}s ({:.2} s/MP) | grad={g:.5}",
                    dt / mp
                );
            }
        }
    }

    #[test]
    #[ignore = "Real-RAW GPU strength-sweep benchmark (50..1000%) for sharpen on DSC01686.ARW"]
    fn bench_real_raw_sharpen_strength_sweep() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let out_dir = root.join("docs").join("benchmarks").join("assets");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks/assets");
        let ctx = GpuContext::new_blocking().expect("gpu context");
        let pipe = ProxyPipeline::new(&ctx);
        let cancel = AtomicBool::new(false);

        let arw = root.join("resources").join("sharpen-test").join("DSC01686.ARW");
        let raw = RawlerDecoder.decode(&arw).expect("decode DSC01686");
        let doc = load_edit_document(&arw).ok().flatten();
        let develop = doc.as_ref().map(|d| d.develop.clone()).unwrap_or_default();
        let tm = doc.as_ref().map(|d| d.tone_mapper).unwrap_or(ToneMapperChoice::AgX);
        let mp = (raw.width as f64 * raw.height as f64) / 1_000_000.0;
        let base_grad = mean_luma_grad(&raw.data, raw.width as usize, raw.height as usize);
        eprintln!(
            "Sharpen strength sweep: DSC01686.ARW ({}x{}, {mp:.2} MP, ISO={:?}) base_grad={base_grad:.5}",
            raw.width, raw.height, raw.metadata.iso
        );

        let strengths_pct = [50_u32, 100, 250, 500, 1000];
        for (slug, id) in [
            ("fast_deconv", rawsuite_develop_core::AI_SHARPEN_FAST_MODEL_ID),
            ("nafnet_deblur", rawsuite_develop_core::AI_SHARPEN_MODEL_ID),
            ("nafnet_reds", rawsuite_develop_core::AI_SHARPEN_REDS_MODEL_ID),
            ("restormer_defocus", rawsuite_develop_core::AI_SHARPEN_RESTORMER_DEFOCUS_MODEL_ID),
            ("restormer_motion", rawsuite_develop_core::AI_SHARPEN_RESTORMER_MOTION_MODEL_ID),
        ] {
            for pct in strengths_pct {
                let strength = pct as f32 / 100.0;
                let t0 = Instant::now();
                match run_ai_sharpen(id, true, &raw.data, raw.width, raw.height, strength, &cancel, &mut |_, _| {}) {
                    Ok(out) => {
                        let dt = t0.elapsed().as_secs_f64();
                        let g = mean_luma_grad(&out, raw.width as usize, raw.height as usize);
                        render_and_save_full(
                            &ctx, &pipe, &raw, &out, &develop, tm,
                            &out_dir.join(format!("DSC01686_{slug}_s{pct}.jpg")),
                        );
                        eprintln!(
                            "  [DSC01686] {slug:<17} @ {pct:>4}% | GPU {dt:.3}s ({:.2} s/MP) | grad={g:.5}",
                            dt / mp
                        );
                    }
                    Err(err) => {
                        eprintln!("  [DSC01686] {slug:<17} @ {pct:>4}% | UNSUPPORTED: {err}");
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "AI Upscale 2x benchmark & sample output generator (lozoot-tapestry.jpg)"]
    fn bench_upscale_sample() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let out_dir = root.join("docs").join("benchmarks").join("2026-12-13").join("assets");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks/2026-12-13/assets");
        let src_path = root.join("resources").join("upscale-test").join("lozoot-tapestry.jpg");
        let (w, h, rgba) =
            rawsuite_develop_io::decode_thumbnail_rgba(&src_path, 4096).expect("decode lozoot-tapestry.jpg");
        let _ = std::fs::copy(&src_path, out_dir.join("lozoot-tapestry_before.jpg"));

        let model_path = root
            .join("rawsuite-develop-app")
            .join("resources")
            .join("ai")
            .join(rawsuite_develop_ai::UPSCALE_MODEL_FILE);
        let cancel = AtomicBool::new(false);

        for allow_gpu in [false, true] {
            let _ = rawsuite_develop_ai::upscale_2x_srgb_rgba8_with_progress(
                &model_path, &rgba, w, h, allow_gpu, &cancel, &mut |_, _| {},
            )
            .expect("warmup upscale");
            let t0 = Instant::now();
            let (out, ow, oh) = rawsuite_develop_ai::upscale_2x_srgb_rgba8_with_progress(
                &model_path, &rgba, w, h, allow_gpu, &cancel, &mut |_, _| {},
            )
            .expect("upscale");
            let dt = t0.elapsed().as_secs_f64();
            let mp = (w as f64 * h as f64) / 1_000_000.0;
            eprintln!(
                "[Upscale] lozoot-tapestry.jpg ({w}x{h} -> {ow}x{oh}, {mp:.2} MP) | gpu={allow_gpu:<5} | {dt:.3}s ({:.2} s/MP)",
                dt / mp
            );
            if allow_gpu {
                rawsuite_develop_io::export_image(
                    &out,
                    ow,
                    oh,
                    rawsuite_develop_io::ExportFormat::Jpeg { quality: 92 },
                    &out_dir.join("lozoot-tapestry_swin2sr_2x.jpg"),
                )
                .expect("save upscaled jpeg");
            }
        }
    }

    #[test]
    #[ignore = "2026-12-13 full-size RAW denoise & sharpen comparison vs 2026-12-07"]
    fn bench_2026_12_13_full_size_comparison() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let out_dir = root.join("docs").join("benchmarks").join("2026-12-13").join("assets");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks/2026-12-13/assets");
        let ctx = GpuContext::new_blocking().expect("gpu context");
        let pipe = ProxyPipeline::new(&ctx);
        let cancel = AtomicBool::new(false);

        // 1. Full-size Denoise: DSC03465.ARW (6000x4000, 24.00 MP)
        {
            let arw = root.join("resources").join("denoise-test").join("DSC03465.ARW");
            let raw = RawlerDecoder.decode(&arw).expect("decode DSC03465");
            let doc = load_edit_document(&arw).ok().flatten();
            let develop = doc.as_ref().map(|d| d.develop.clone()).unwrap_or_default();
            let tm = doc.as_ref().map(|d| d.tone_mapper).unwrap_or(ToneMapperChoice::AgX);
            let mp = (raw.width as f64 * raw.height as f64) / 1_000_000.0;
            eprintln!("Denoise: DSC03465.ARW ({}x{}, {mp:.2} MP)", raw.width, raw.height);
            for (slug, id) in [
                ("ivme", rawsuite_develop_core::AI_DENOISE_MODEL_ID),
                ("nafnet_sidd", rawsuite_develop_core::AI_DENOISE_NAFNET_SIDD_MODEL_ID),
                ("scunet_gan", rawsuite_develop_core::AI_DENOISE_SCUNET_GAN_MODEL_ID),
            ] {
                let t0 = Instant::now();
                let out = run_ai_denoise(id, true, &raw.data, raw.width, raw.height, 1.0, &cancel, &mut |_, _| {})
                    .expect(slug);
                let dt = t0.elapsed().as_secs_f64();
                let g = mean_luma_grad(&out, raw.width as usize, raw.height as usize);
                render_and_save_full(
                    &ctx, &pipe, &raw, &out, &develop, tm,
                    &out_dir.join(format!("DSC03465_{slug}.jpg")),
                );
                eprintln!("  [DSC03465] {slug:<14} | GPU {dt:.3}s ({:.2} s/MP) | grad={g:.5}", dt / mp);
            }
        }

        // 2. Full-size Sharpen: DSC01686.ARW (9504x6336, 60.22 MP)
        {
            let arw = root.join("resources").join("sharpen-test").join("DSC01686.ARW");
            let raw = RawlerDecoder.decode(&arw).expect("decode DSC01686");
            let doc = load_edit_document(&arw).ok().flatten();
            let develop = doc.as_ref().map(|d| d.develop.clone()).unwrap_or_default();
            let tm = doc.as_ref().map(|d| d.tone_mapper).unwrap_or(ToneMapperChoice::AgX);
            let mp = (raw.width as f64 * raw.height as f64) / 1_000_000.0;
            eprintln!("Sharpen: DSC01686.ARW ({}x{}, {mp:.2} MP)", raw.width, raw.height);
            for (slug, id) in [
                ("fast_deconv", rawsuite_develop_core::AI_SHARPEN_FAST_MODEL_ID),
                ("nafnet_deblur", rawsuite_develop_core::AI_SHARPEN_MODEL_ID),
                ("nafnet_reds", rawsuite_develop_core::AI_SHARPEN_REDS_MODEL_ID),
                ("restormer_motion", rawsuite_develop_core::AI_SHARPEN_RESTORMER_MOTION_MODEL_ID),
            ] {
                let t0 = Instant::now();
                let out = run_ai_sharpen(id, true, &raw.data, raw.width, raw.height, 1.0, &cancel, &mut |_, _| {})
                    .expect(slug);
                let dt = t0.elapsed().as_secs_f64();
                let g = mean_luma_grad(&out, raw.width as usize, raw.height as usize);
                render_and_save_full(
                    &ctx, &pipe, &raw, &out, &develop, tm,
                    &out_dir.join(format!("DSC01686_{slug}.jpg")),
                );
                eprintln!("  [DSC01686] {slug:<17} | GPU {dt:.3}s ({:.2} s/MP) | grad={g:.5}", dt / mp);
            }
        }
    }

    #[test]
    #[ignore = "Rerun NAFNet SIDD only on DSC03465.ARW"]
    fn bench_2026_12_13_nafnet_sidd_only() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let out_dir = root.join("docs").join("benchmarks").join("2026-12-13").join("assets");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks/2026-12-13/assets");
        let ctx = GpuContext::new_blocking().expect("gpu context");
        let pipe = ProxyPipeline::new(&ctx);
        let cancel = AtomicBool::new(false);
        let arw = root.join("resources").join("denoise-test").join("DSC03465.ARW");
        let raw = RawlerDecoder.decode(&arw).expect("decode DSC03465");
        let doc = load_edit_document(&arw).ok().flatten();
        let develop = doc.as_ref().map(|d| d.develop.clone()).unwrap_or_default();
        let tm = doc.as_ref().map(|d| d.tone_mapper).unwrap_or(ToneMapperChoice::AgX);
        let mp = (raw.width as f64 * raw.height as f64) / 1_000_000.0;
        let t0 = Instant::now();
        let out = run_ai_denoise(
            rawsuite_develop_core::AI_DENOISE_NAFNET_SIDD_MODEL_ID,
            true,
            &raw.data,
            raw.width,
            raw.height,
            1.0,
            &cancel,
            &mut |_, _| {},
        )
        .expect("nafnet_sidd");
        let dt = t0.elapsed().as_secs_f64();
        let g = mean_luma_grad(&out, raw.width as usize, raw.height as usize);
        render_and_save_full(
            &ctx, &pipe, &raw, &out, &develop, tm,
            &out_dir.join("DSC03465_nafnet_sidd.jpg"),
        );
        eprintln!("  [DSC03465] nafnet_sidd    | GPU {dt:.3}s ({:.2} s/MP) | grad={g:.5}", dt / mp);
    }

    #[test]
    fn ai_model_candidates_cover_portable_macos_and_linux_layouts() {
        let exe_dir = std::path::Path::new("/opt/rawsuite/usr/bin");
        let candidates = ai_model_candidates(Some(exe_dir), "model.onnx");
        assert_eq!(
            candidates[0],
            PathBuf::from("/opt/rawsuite/usr/bin/resources/ai/model.onnx")
        );
        assert_eq!(
            candidates[1],
            PathBuf::from("/opt/rawsuite/usr/Resources/ai/model.onnx")
        );
        assert_eq!(
            candidates[2],
            PathBuf::from("/opt/rawsuite/usr/share/rawsuite-develop/resources/ai/model.onnx")
        );
        assert_eq!(
            candidates[3],
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("resources")
                .join("ai")
                .join("model.onnx")
        );
    }
}
