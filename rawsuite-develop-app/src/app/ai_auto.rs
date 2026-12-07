use rawsuite_develop_core::{
    AI_DENOISE_SCUNET_GAN_MODEL_ID, AI_DENOISE_SCUNET_PSNR_MODEL_ID, AI_SHARPEN_FAST_MODEL_ID,
    AI_SHARPEN_MODEL_ID, AI_SHARPEN_REDS_MODEL_ID, AI_SHARPEN_RESTORMER_DEFOCUS_MODEL_ID,
    AI_SHARPEN_RESTORMER_MOTION_MODEL_ID, CropParams, DevelopParams,
};
use rawsuite_develop_io::RawImage;

#[derive(Debug, Clone, PartialEq)]
pub(super) struct AutoAiRecommendation {
    pub model_id: &'static str,
    pub strength: f32,
    pub reason: String,
}

fn rgb_luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Estimates flat-patch noise floor (`sigma_est`) on scene-linear RGB using MAD of
/// Laplacian residuals over the quietest 25% of sampled 8x8 blocks.
fn estimate_flat_patch_noise(rgb: &[f32], width: u32, height: u32) -> f32 {
    let w = width as usize;
    let h = height as usize;
    if w < 16 || h < 16 || rgb.len() < w * h * 3 {
        return 0.0;
    }
    let step_y = (h / 24).max(8);
    let step_x = (w / 24).max(8);
    let mut block_vars = Vec::new();
    let mut y = 1usize;
    while y + 8 < h {
        let mut x = 1usize;
        while x + 8 < w {
            let mut mads = Vec::with_capacity(16);
            for dy in (0..8).step_by(2) {
                for dx in (0..8).step_by(2) {
                    let py = y + dy;
                    let px = x + dx;
                    let c_idx = (py * w + px) * 3;
                    let l_idx = (py * w + px - 1) * 3;
                    let r_idx = (py * w + px + 1) * 3;
                    let u_idx = ((py - 1) * w + px) * 3;
                    let d_idx = ((py + 1) * w + px) * 3;
                    let lc = rgb_luma(rgb[c_idx], rgb[c_idx + 1], rgb[c_idx + 2]);
                    let ll = rgb_luma(rgb[l_idx], rgb[l_idx + 1], rgb[l_idx + 2]);
                    let lr = rgb_luma(rgb[r_idx], rgb[r_idx + 1], rgb[r_idx + 2]);
                    let lu = rgb_luma(rgb[u_idx], rgb[u_idx + 1], rgb[u_idx + 2]);
                    let ld = rgb_luma(rgb[d_idx], rgb[d_idx + 1], rgb[d_idx + 2]);
                    let lap = (4.0 * lc - ll - lr - lu - ld).abs() * 0.25;
                    mads.push(lap);
                }
            }
            if !mads.is_empty() {
                mads.sort_by(f32::total_cmp);
                block_vars.push(mads[mads.len() / 2]);
            }
            x += step_x;
        }
        y += step_y;
    }
    if block_vars.is_empty() {
        return 0.0;
    }
    block_vars.sort_by(f32::total_cmp);
    let q_idx = (block_vars.len() / 8).min(block_vars.len() - 1);
    (block_vars[q_idx] / 0.6745).max(0.0)
}

/// Recommends the best AI Denoise model and strength (`0.0..=1.0`) from EXIF + edit push + noise.
pub(super) fn recommend_auto_denoise(raw: &RawImage, develop: &DevelopParams) -> AutoAiRecommendation {
    let iso = raw.metadata.iso.unwrap_or(400);
    let ev_push = develop.exposure.max(0.0) + (develop.shadows.max(0.0) / 100.0) * 1.25;
    let effective_iso = (iso as f32) * 2.0_f32.powf(ev_push);

    let (pw, ph, proxy_rgb) = raw.build_linear_proxy_rgb(1024);
    let sigma_est = estimate_flat_patch_noise(&proxy_rgb, pw, ph);

    if effective_iso <= 400.0 && sigma_est < 0.008 {
        let strength = (0.25 + (effective_iso / 400.0) * 0.15).clamp(0.20, 0.40);
        AutoAiRecommendation {
            model_id: AI_DENOISE_SCUNET_PSNR_MODEL_ID,
            strength,
            reason: format!("Auto: SCUNet PSNR @ {:.0}% (ISO {iso}, low noise)", strength * 100.0),
        }
    } else if effective_iso <= 2500.0 && sigma_est < 0.025 {
        let t = ((effective_iso.log2() - 400.0_f32.log2()) / (2500.0_f32.log2() - 400.0_f32.log2()))
            .clamp(0.0, 1.0);
        // Sweet spot for moderate ISO (e.g. ISO 1600-2000): 50-75% preserves micro-texture.
        let strength = (0.50 + t * 0.25).clamp(0.50, 0.75);
        AutoAiRecommendation {
            model_id: AI_DENOISE_SCUNET_GAN_MODEL_ID,
            strength,
            reason: format!(
                "Auto: SCUNet GAN @ {:.0}% (ISO {iso}, moderate noise)",
                strength * 100.0
            ),
        }
    } else {
        let t = ((effective_iso.log2() - 2500.0_f32.log2()) / (64000.0_f32.log2() - 2500.0_f32.log2()))
            .clamp(0.0, 1.0);
        // Sweet spot for high ISO (16000-64000): SCUNet GAN @ 75-95% retains crisp detail on GPU.
        let strength = (0.75 + t * 0.20).clamp(0.75, 0.95);
        AutoAiRecommendation {
            model_id: AI_DENOISE_SCUNET_GAN_MODEL_ID,
            strength,
            reason: format!(
                "Auto: SCUNet GAN @ {:.0}% (ISO {iso}, high-ISO/low-light)",
                strength * 100.0
            ),
        }
    }
}

fn parse_shutter_secs(shutter: &str) -> Option<f32> {
    let s = shutter.trim().trim_end_matches('s').trim();
    if let Some((num, den)) = s.split_once('/') {
        let n: f32 = num.trim().parse().ok()?;
        let d: f32 = den.trim().parse().ok()?;
        (d > 0.0 && n > 0.0).then_some(n / d)
    } else {
        let val: f32 = s.parse().ok()?;
        (val > 0.0).then_some(val)
    }
}

/// Estimates directional gradient anisotropy and edge sharpness in the central/subject proxy area.
fn analyze_blur_diagnostics(rgb: &[f32], width: u32, height: u32) -> (f32, f32) {
    let w = width as usize;
    let h = height as usize;
    if w < 16 || h < 16 || rgb.len() < w * h * 3 {
        return (1.0, 0.2);
    }
    let x0 = w / 6;
    let x1 = (w * 5) / 6;
    let y0 = h / 6;
    let y1 = (h * 5) / 6;
    let mut sum_gx = 0.0_f64;
    let mut sum_gy = 0.0_f64;
    let mut sum_luma = 0.0_f64;
    let mut count = 0.0_f64;

    for y in (y0.max(1)..y1.min(h - 1)).step_by(2) {
        for x in (x0.max(1)..x1.min(w - 1)).step_by(2) {
            let l_idx = (y * w + x - 1) * 3;
            let r_idx = (y * w + x + 1) * 3;
            let u_idx = ((y - 1) * w + x) * 3;
            let d_idx = ((y + 1) * w + x) * 3;
            let c_idx = (y * w + x) * 3;
            let ll = rgb_luma(rgb[l_idx], rgb[l_idx + 1], rgb[l_idx + 2]) as f64;
            let lr = rgb_luma(rgb[r_idx], rgb[r_idx + 1], rgb[r_idx + 2]) as f64;
            let lu = rgb_luma(rgb[u_idx], rgb[u_idx + 1], rgb[u_idx + 2]) as f64;
            let ld = rgb_luma(rgb[d_idx], rgb[d_idx + 1], rgb[d_idx + 2]) as f64;
            let lc = rgb_luma(rgb[c_idx], rgb[c_idx + 1], rgb[c_idx + 2]) as f64;
            sum_gx += (lr - ll).abs();
            sum_gy += (ld - lu).abs();
            sum_luma += lc.max(0.01);
            count += 1.0;
        }
    }
    if count <= 0.0 || sum_luma <= 1e-6 {
        return (1.0, 0.2);
    }
    let aniso = (sum_gx.max(sum_gy) / sum_gx.min(sum_gy).max(1e-6)) as f32;
    let edge_sharpness = ((sum_gx + sum_gy) / (2.0 * sum_luma)) as f32;
    (aniso, edge_sharpness)
}

/// Recommends the best AI Sharpen model and strength (`0.0..=1.5`) from EXIF, crop size, and blur diagnostics.
pub(super) fn recommend_auto_sharpen(
    raw: &RawImage,
    crop: &CropParams,
    ai_denoise_enabled: bool,
) -> AutoAiRecommendation {
    let (rw, rh) = crop.region.as_ref().map(|r| (r.width, r.height)).unwrap_or((1.0, 1.0));
    let crop_w = ((raw.width as f32) * rw.clamp(0.01, 1.0)).round() as u32;
    let crop_h = ((raw.height as f32) * rh.clamp(0.01, 1.0)).round() as u32;
    if crop_w.min(crop_h) < 512 {
        return AutoAiRecommendation {
            model_id: AI_SHARPEN_FAST_MODEL_ID,
            strength: 0.55,
            reason: format!(
                "Auto: Fast Deconvolution @ 55% (low-res {}x{} guard)",
                crop_w, crop_h
            ),
        };
    }

    let (pw, ph, proxy_rgb) = raw.build_linear_proxy_rgb(1024);
    let (aniso, edge_sharpness) = analyze_blur_diagnostics(&proxy_rgb, pw, ph);
    let shutter_secs = raw
        .metadata
        .shutter_speed
        .as_deref()
        .and_then(parse_shutter_secs);
    let focal_mm = raw.metadata.focal_length;
    let shake_risk = match (shutter_secs, focal_mm) {
        (Some(t), Some(f)) => t * f,
        _ => 0.0,
    };

    let iso = raw.metadata.iso.unwrap_or(400);
    let noise_guard: f32 = if !ai_denoise_enabled && iso >= 1600 {
        0.75
    } else {
        1.0
    };

    if aniso >= 2.2 || (shake_risk >= 1.5 && edge_sharpness < 0.12) {
        let strength = (0.90 * noise_guard).clamp(0.60, 1.10);
        AutoAiRecommendation {
            model_id: AI_SHARPEN_RESTORMER_MOTION_MODEL_ID,
            strength,
            reason: format!(
                "Auto: Restormer Motion @ {:.0}% (severe directional blur / shake)",
                strength * 100.0
            ),
        }
    } else if aniso >= 1.65 {
        let strength = (0.85 * noise_guard).clamp(0.55, 1.05);
        AutoAiRecommendation {
            model_id: AI_SHARPEN_REDS_MODEL_ID,
            strength,
            reason: format!(
                "Auto: NAFNet REDS @ {:.0}% (moderate motion blur)",
                strength * 100.0
            ),
        }
    } else if edge_sharpness < 0.06 {
        let strength = (0.85 * noise_guard).clamp(0.55, 1.10);
        AutoAiRecommendation {
            model_id: AI_SHARPEN_RESTORMER_DEFOCUS_MODEL_ID,
            strength,
            reason: format!(
                "Auto: Restormer Defocus @ {:.0}% (heavy defocus)",
                strength * 100.0
            ),
        }
    } else if edge_sharpness < 0.12 {
        let strength = (0.80 * noise_guard).clamp(0.55, 1.00);
        AutoAiRecommendation {
            model_id: AI_SHARPEN_MODEL_ID,
            strength,
            reason: format!(
                "Auto: NAFNet Deblur @ {:.0}% (soft edges)",
                strength * 100.0
            ),
        }
    } else {
        let strength = (0.65 * noise_guard).clamp(0.45, 0.85);
        AutoAiRecommendation {
            model_id: AI_SHARPEN_FAST_MODEL_ID,
            strength,
            reason: format!(
                "Auto: Fast Deconvolution @ {:.0}% (crisp optical detail)",
                strength * 100.0
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawsuite_develop_io::ImageMetadata;

    #[test]
    fn parse_shutter_secs_handles_fractions_and_decimals() {
        assert!((parse_shutter_secs("1/125s").unwrap() - 0.008).abs() < 1e-5);
        assert!((parse_shutter_secs("0.5s").unwrap() - 0.5).abs() < 1e-5);
        assert!(parse_shutter_secs("invalid").is_none());
    }

    #[test]
    fn auto_denoise_picks_scunet_gan_for_high_iso() {
        let raw = RawImage {
            width: 32,
            height: 32,
            data: vec![0.15; 32 * 32 * 3],
            color_matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            wb_coeffs: [1.0; 3],
            preview_jpeg: None,
            metadata: ImageMetadata {
                iso: Some(6400),
                ..Default::default()
            },
        };
        let rec = recommend_auto_denoise(&raw, &DevelopParams::default());
        assert_eq!(rec.model_id, AI_DENOISE_SCUNET_GAN_MODEL_ID);
        assert!(rec.strength >= 0.75 && rec.strength <= 0.95);
    }

    #[test]
    fn auto_sharpen_guards_low_res_crops_with_fast_deconvolution() {
        let raw = RawImage {
            width: 400,
            height: 400,
            data: vec![0.2; 400 * 400 * 3],
            color_matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            wb_coeffs: [1.0; 3],
            preview_jpeg: None,
            metadata: ImageMetadata::default(),
        };
        let rec = recommend_auto_sharpen(&raw, &CropParams::default(), false);
        assert_eq!(rec.model_id, AI_SHARPEN_FAST_MODEL_ID);
    }
}
