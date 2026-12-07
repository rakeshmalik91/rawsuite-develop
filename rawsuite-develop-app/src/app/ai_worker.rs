use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender, unbounded};
use lru::LruCache;
use rawsuite_develop_core::{MaskLayer, apply_masked_rgb, rasterize_mask_layer};
use rawsuite_develop_io::RawImage;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct AiResultCacheKey {
    path: PathBuf,
    proxy_max_edge: u32,
    region: PreviewRegion,
    use_gpu_denoise: bool,
    use_gpu_sharpen: bool,
    denoise_model_id: Option<String>,
    denoise_strength_bits: Option<u32>,
    denoise_mask_revs: Vec<u64>,
    denoise_mask_opacities: Vec<u32>,
    sharpen_model_id: Option<String>,
    sharpen_strength_bits: Option<u32>,
    sharpen_mask_revs: Vec<u64>,
    sharpen_mask_opacities: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct DenoiseFullCacheKey {
    path: PathBuf,
    proxy_max_edge: u32,
    region: PreviewRegion,
    use_gpu: bool,
    model_id: String,
    sigma_strength_bits: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SharpenFullCacheKey {
    path: PathBuf,
    proxy_max_edge: u32,
    region: PreviewRegion,
    use_gpu: bool,
    model_id: String,
    denoise_model_id: Option<String>,
    denoise_strength_bits: Option<u32>,
    denoise_mask_revs: Vec<u64>,
    denoise_mask_opacities: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct PreviewRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

pub(super) type AiStageSpec = (String, f32, Vec<(MaskLayer, f32)>);

pub(super) enum Request {
    Process {
        generation: u64,
        path: PathBuf,
        raw: Arc<RawImage>,
        proxy_max_edge: u32,
        region: PreviewRegion,
        use_gpu_denoise: bool,
        use_gpu_sharpen: bool,
        denoise: Option<AiStageSpec>,
        sharpen: Option<AiStageSpec>,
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
            let mut denoise_full_cache: LruCache<DenoiseFullCacheKey, Vec<f32>> =
                LruCache::new(NonZeroUsize::new(4).expect("non-zero"));
            let mut sharpen_full_cache: LruCache<SharpenFullCacheKey, Vec<f32>> =
                LruCache::new(NonZeroUsize::new(4).expect("non-zero"));
            while let Ok(request) = request_rx.recv() {
                let Request::Process {
                    generation,
                    path,
                    raw,
                    proxy_max_edge,
                    region,
                    use_gpu_denoise,
                    use_gpu_sharpen,
                    denoise,
                    sharpen,
                    cancel,
                } = request
                else {
                    break;
                };
                if cancel.load(Ordering::Relaxed) {
                    continue;
                }

                let started = Instant::now();
                let cache_key = AiResultCacheKey {
                    path: path.clone(),
                    proxy_max_edge,
                    region,
                    use_gpu_denoise,
                    use_gpu_sharpen,
                    denoise_model_id: denoise.as_ref().map(|(id, _, _)| id.clone()),
                    denoise_strength_bits: denoise.as_ref().map(|(_, s, _)| s.to_bits()),
                    denoise_mask_revs: denoise
                        .as_ref()
                        .map(|(_, _, masks)| {
                            masks
                                .iter()
                                .map(|(m, _)| super::mask_layer_revision(Some(m)))
                                .collect()
                        })
                        .unwrap_or_default(),
                    denoise_mask_opacities: denoise
                        .as_ref()
                        .map(|(_, _, masks)| masks.iter().map(|(_, op)| op.to_bits()).collect())
                        .unwrap_or_default(),
                    sharpen_model_id: sharpen.as_ref().map(|(id, _, _)| id.clone()),
                    sharpen_strength_bits: sharpen.as_ref().map(|(_, s, _)| s.to_bits()),
                    sharpen_mask_revs: sharpen
                        .as_ref()
                        .map(|(_, _, masks)| {
                            masks
                                .iter()
                                .map(|(m, _)| super::mask_layer_revision(Some(m)))
                                .collect()
                        })
                        .unwrap_or_default(),
                    sharpen_mask_opacities: sharpen
                        .as_ref()
                        .map(|(_, _, masks)| masks.iter().map(|(_, op)| op.to_bits()).collect())
                        .unwrap_or_default(),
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
                    if let Some((model_id, strength, mask_layers)) = denoise {
                        let is_scunet = matches!(
                            model_id.as_str(),
                            rawsuite_develop_core::AI_DENOISE_SCUNET_PSNR_MODEL_ID
                                | rawsuite_develop_core::AI_DENOISE_SCUNET_GAN_MODEL_ID
                        );
                        let can_blend_from_full = is_scunet || strength <= 1.0;
                        let run_strength = if can_blend_from_full { 1.0 } else { strength };
                        let denoise_key = DenoiseFullCacheKey {
                            path: path.clone(),
                            proxy_max_edge: if is_full_res_proxy { proxy_max_edge } else { 0 },
                            region: ai_region,
                            use_gpu: use_gpu_denoise,
                            model_id: model_id.clone(),
                            sigma_strength_bits: run_strength.to_bits(),
                        };
                        let denoised_crop = if strength == 0.0 {
                            working_crop.clone()
                        } else if let Some(cached) = denoise_full_cache.get(&denoise_key) {
                            if can_blend_from_full && (strength - 1.0).abs() > 1e-6 {
                                rawsuite_develop_ai::blend_linear_rgb(&working_crop, cached, strength)
                            } else {
                                cached.clone()
                            }
                        } else {
                            let _ = response_tx.send(Response::Progress {
                                generation,
                                stage: "AI Denoise",
                                completed: 0,
                                total: 1,
                            });
                            egui_ctx.request_repaint();
                            let unblended = run_ai_denoise(
                                &model_id,
                                use_gpu_denoise,
                                &working_crop,
                                ai_region.width,
                                ai_region.height,
                                run_strength,
                                &cancel,
                                &mut |completed, total| {
                                    let _ = response_tx.send(Response::Progress {
                                        generation,
                                        stage: "AI Denoise",
                                        completed,
                                        total,
                                    });
                                    egui_ctx.request_repaint();
                                },
                            )?;
                            denoise_full_cache.put(denoise_key, unblended.clone());
                            if can_blend_from_full && (strength - 1.0).abs() > 1e-6 {
                                rawsuite_develop_ai::blend_linear_rgb(
                                    &working_crop,
                                    &unblended,
                                    strength,
                                )
                            } else {
                                unblended
                            }
                        };
                        working_crop = if !mask_layers.is_empty() {
                            let mask = combine_mask_layers_coverage_with_opacities(
                                &mask_layers,
                                ai_src_w,
                                ai_src_h,
                            )?;
                            let mask_crop = crop_mask(&mask, ai_src_w, ai_src_h, ai_region)?;
                            apply_masked_rgb(&working_crop, &denoised_crop, &mask_crop)
                                .map_err(|error| error.to_string())?
                        } else {
                            denoised_crop
                        };
                    }
                    if let Some((model_id, strength, mask_layers)) = sharpen {
                        let sharpen_key = SharpenFullCacheKey {
                            path: path.clone(),
                            proxy_max_edge: if is_full_res_proxy { proxy_max_edge } else { 0 },
                            region: ai_region,
                            use_gpu: use_gpu_sharpen,
                            model_id: model_id.clone(),
                            denoise_model_id: cache_key.denoise_model_id.clone(),
                            denoise_strength_bits: cache_key.denoise_strength_bits,
                            denoise_mask_revs: cache_key.denoise_mask_revs.clone(),
                            denoise_mask_opacities: cache_key.denoise_mask_opacities.clone(),
                        };
                        let sharpened_crop = if strength == 0.0 {
                            working_crop.clone()
                        } else if let Some(cached) = sharpen_full_cache.get(&sharpen_key) {
                            if (strength - 1.0).abs() > 1e-6 {
                                rawsuite_develop_ai::blend_linear_rgb(&working_crop, cached, strength)
                            } else {
                                cached.clone()
                            }
                        } else {
                            let _ = response_tx.send(Response::Progress {
                                generation,
                                stage: "AI Sharpen",
                                completed: 0,
                                total: 1,
                            });
                            egui_ctx.request_repaint();
                            let unblended = run_ai_sharpen(
                                &model_id,
                                use_gpu_sharpen,
                                &working_crop,
                                ai_region.width,
                                ai_region.height,
                                1.0,
                                &cancel,
                                &mut |completed, total| {
                                    let _ = response_tx.send(Response::Progress {
                                        generation,
                                        stage: "AI Sharpen",
                                        completed,
                                        total,
                                    });
                                    egui_ctx.request_repaint();
                                },
                            )?;
                            sharpen_full_cache.put(sharpen_key, unblended.clone());
                            if (strength - 1.0).abs() > 1e-6 {
                                rawsuite_develop_ai::blend_linear_rgb(
                                    &working_crop,
                                    &unblended,
                                    strength,
                                )
                            } else {
                                unblended
                            }
                        };
                        working_crop = if !mask_layers.is_empty() {
                            let mask = combine_mask_layers_coverage_with_opacities(
                                &mask_layers,
                                ai_src_w,
                                ai_src_h,
                            )?;
                            let mask_crop = crop_mask(&mask, ai_src_w, ai_src_h, ai_region)?;
                            apply_masked_rgb(&working_crop, &sharpened_crop, &mask_crop)
                                .map_err(|error| error.to_string())?
                        } else {
                            sharpened_crop
                        };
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
    match model_id {
        rawsuite_develop_core::AI_DENOISE_NAFNET_SIDD_MODEL_ID => {
            let path = resolve_ai_model_path(
                rawsuite_develop_ai::NAFNET_SIDD_MODEL_FILE,
                "NAFNet SIDD",
            )?;
            rawsuite_develop_ai::restore_linear_rgb_with_progress(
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
                cancel,
                on_progress,
            )
        }
        rawsuite_develop_core::AI_DENOISE_SCUNET_PSNR_MODEL_ID => {
            let path = resolve_ai_model_path(
                rawsuite_develop_ai::SCUNET_PSNR_MODEL_FILE,
                "SCUNet PSNR",
            )?;
            rawsuite_develop_ai::restore_linear_rgb_with_progress(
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
                cancel,
                on_progress,
            )
        }
        rawsuite_develop_core::AI_DENOISE_SCUNET_GAN_MODEL_ID => {
            let path = resolve_ai_model_path(
                rawsuite_develop_ai::SCUNET_GAN_MODEL_FILE,
                "SCUNet GAN",
            )?;
            rawsuite_develop_ai::restore_linear_rgb_with_progress(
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
                cancel,
                on_progress,
            )
        }
        _ => {
            let path = model_path()?;
            rawsuite_develop_ai::denoise_linear_rgb_with_ep_progress(
                &path,
                use_gpu,
                rgb,
                width,
                height,
                strength,
                cancel,
                on_progress,
            )
        }
    }
}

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
            rawsuite_develop_ai::restore_linear_rgb_with_progress(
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
                cancel,
                on_progress,
            )
        }
        rawsuite_develop_core::AI_SHARPEN_RESTORMER_DEFOCUS_MODEL_ID => {
            let path = resolve_ai_model_path(
                rawsuite_develop_ai::RESTORMER_DEFOCUS_MODEL_FILE,
                "Restormer Defocus",
            )?;
            rawsuite_develop_ai::restore_linear_rgb_with_progress(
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
                cancel,
                on_progress,
            )
        }
        rawsuite_develop_core::AI_SHARPEN_RESTORMER_MOTION_MODEL_ID => {
            let path = resolve_ai_model_path(
                rawsuite_develop_ai::RESTORMER_MOTION_MODEL_FILE,
                "Restormer Motion",
            )?;
            rawsuite_develop_ai::restore_linear_rgb_with_progress(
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
                cancel,
                on_progress,
            )
        }
        rawsuite_develop_core::AI_SHARPEN_SCUNET_GAN_MODEL_ID => {
            let path = resolve_ai_model_path(
                rawsuite_develop_ai::SCUNET_GAN_MODEL_FILE,
                "SCUNet GAN",
            )?;
            rawsuite_develop_ai::restore_linear_rgb_with_progress(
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
                cancel,
                on_progress,
            )
        }
        _ => {
            let path = resolve_ai_model_path(rawsuite_develop_ai::SHARPEN_MODEL_FILE, "AI sharpen")?;
            rawsuite_develop_ai::restore_linear_rgb_with_progress(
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
                cancel,
                on_progress,
            )
        }
    }
}

fn resolve_ai_model_path(model_file: &str, label: &str) -> Result<PathBuf, String> {
    let mut candidates = Vec::new();
    if let Ok(executable) = std::env::current_exe()
        && let Some(directory) = executable.parent()
    {
        candidates.push(directory.join("resources").join("ai").join(model_file));
    }

    candidates.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("resources")
            .join("ai")
            .join(model_file),
    );
    candidates
        .into_iter()
        .find(|path| path.is_file())
        .ok_or_else(|| {
            format!(
                "Pinned {label} model '{model_file}' was not found beside the app or in the app resources"
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let out_dir = root.join("docs").join("benchmarks");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks");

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
        let out_dir = root.join("docs").join("benchmarks");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks");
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
        let out_dir = root.join("docs").join("benchmarks");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks");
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
        let out_dir = root.join("docs").join("benchmarks");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks");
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
        let out_dir = root.join("docs").join("benchmarks");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks");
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
        let out_dir = root.join("docs").join("benchmarks");
        std::fs::create_dir_all(&out_dir).expect("create docs/benchmarks");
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
}
