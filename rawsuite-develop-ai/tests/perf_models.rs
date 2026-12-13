use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use rawsuite_develop_ai::{
    MODEL_FILE, NAFNET_REDS_MODEL_FILE, NAFNET_REDS_MODEL_SHA256, NAFNET_SIDD_MODEL_FILE,
    NAFNET_SIDD_MODEL_SHA256, RESTORMER_DEFOCUS_MODEL_FILE, RESTORMER_DEFOCUS_MODEL_SHA256,
    RESTORMER_MOTION_MODEL_FILE, RESTORMER_MOTION_MODEL_SHA256, SCUNET_GAN_MODEL_FILE,
    SCUNET_GAN_MODEL_SHA256, SCUNET_PSNR_MODEL_FILE, SCUNET_PSNR_MODEL_SHA256, SHARPEN_MODEL_FILE,
    SHARPEN_MODEL_SHA256, UPSCALE_MODEL_FILE, deconvolve_linear_rgb_with_progress,
    denoise_linear_rgb_with_ep_progress, restore_linear_rgb_with_progress,
    upscale_2x_srgb_rgba8_with_progress,
};

fn ai_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("rawsuite-develop-app")
        .join("resources")
        .join("ai")
}

fn make_clean_pattern(w: usize, h: usize) -> Vec<f32> {
    let mut rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            // Smooth background + crisp step edges + fine texture
            let edge = if ((x / 32) + (y / 32)) % 2 == 0 {
                0.30
            } else {
                0.12
            };
            let grad = 0.08 * fx + 0.05 * fy;
            let r = (edge + grad + 0.02 * (fx * 18.0).sin()).clamp(0.02, 0.90);
            let g = (edge + grad * 0.8 + 0.02 * (fy * 18.0).cos()).clamp(0.02, 0.90);
            let b = (edge + grad * 0.6).clamp(0.02, 0.90);
            rgb.extend([r, g, b]);
        }
    }
    rgb
}

fn add_synthetic_noise(clean: &[f32]) -> Vec<f32> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    clean
        .iter()
        .map(|&v| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32 / (u32::MAX as f32)) - 0.5;
            (v + u * 0.14).clamp(0.0, 1.0)
        })
        .collect()
}

fn box_blur_3x3(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; src.len()];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0_f32; 3];
            let mut cnt = 0.0_f32;
            for dy in -1_isize..=1 {
                let sy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                for dx in -1_isize..=1 {
                    let sx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let idx = (sy * w + sx) * 3;
                    acc[0] += src[idx];
                    acc[1] += src[idx + 1];
                    acc[2] += src[idx + 2];
                    cnt += 1.0;
                }
            }
            let out = (y * w + x) * 3;
            dst[out] = acc[0] / cnt;
            dst[out + 1] = acc[1] / cnt;
            dst[out + 2] = acc[2] / cnt;
        }
    }
    dst
}

fn rmse(a: &[f32], b: &[f32]) -> f64 {
    let sum: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x - y) as f64;
            d * d
        })
        .sum();
    (sum / a.len().max(1) as f64).sqrt()
}

fn mean_gradient(rgb: &[f32], w: usize, h: usize) -> f64 {
    let luma = |idx: usize| -> f32 {
        0.2126 * rgb[idx] + 0.7152 * rgb[idx + 1] + 0.0722 * rgb[idx + 2]
    };
    let mut sum = 0.0_f64;
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let c = luma((y * w + x) * 3);
            let r = luma((y * w + x + 1) * 3);
            let d = luma(((y + 1) * w + x) * 3);
            sum += ((c - r).abs() + (c - d).abs()) as f64;
        }
    }
    sum / ((w - 1) * (h - 1)) as f64
}

fn mean_rgb(rgb: &[f32]) -> [f64; 3] {
    let mut s = [0.0_f64; 3];
    let n = (rgb.len() / 3).max(1) as f64;
    for px in rgb.as_chunks::<3>().0 {
        s[0] += px[0] as f64;
        s[1] += px[1] as f64;
        s[2] += px[2] as f64;
    }
    [s[0] / n, s[1] / n, s[2] / n]
}

#[test]
#[ignore = "Performance & quality benchmark across all AI denoise/sharpen models (CPU vs DirectML GPU)"]
fn perf_and_quality_all_models_cpu_vs_gpu() {
    let dir = ai_dir();
    let w = 512_u32;
    let h = 512_u32;
    let mp = (w as f64 * h as f64) / 1_000_000.0;
    let clean = make_clean_pattern(w as usize, h as usize);
    let noisy = add_synthetic_noise(&clean);
    let blurred = box_blur_3x3(&clean, w as usize, h as usize);
    let cancel = AtomicBool::new(false);

    let noisy_rmse = rmse(&noisy, &clean);
    let blur_grad = mean_gradient(&blurred, w as usize, h as usize);
    let clean_grad = mean_gradient(&clean, w as usize, h as usize);
    eprintln!(
        "Baseline 512x512 ({mp:.3} MP): noisy_rmse={noisy_rmse:.5}, blurred_grad={blur_grad:.5}, clean_grad={clean_grad:.5}"
    );

    // 1. Denoise models (CPU vs GPU)
    let ivme_path = dir.join(MODEL_FILE);
    for allow_gpu in [false, true] {
        let t0 = Instant::now();
        let out = denoise_linear_rgb_with_ep_progress(
            &ivme_path,
            allow_gpu,
            &noisy,
            w,
            h,
            1.0,
            &cancel,
            &mut |_, _| {},
        )
        .expect("Ivme-Denoise-v1");
        let dt = t0.elapsed().as_secs_f64();
        let r = rmse(&out, &clean);
        let m_in = mean_rgb(&noisy);
        let m_out = mean_rgb(&out);
        let drift = (0..3).map(|c| (m_in[c] - m_out[c]).abs()).fold(0.0_f64, f64::max);
        assert!(r < noisy_rmse, "Ivme-Denoise-v1 did not reduce noise RMSE");
        assert!(drift < 1e-3, "Ivme-Denoise-v1 drifted color/luminance: {drift}");
        eprintln!(
            "[Denoise] Ivme-Denoise-v1   | gpu={allow_gpu:<5} | {dt:.3}s ({:.2} s/MP) | rmse={r:.5} (in={noisy_rmse:.5}) | mean_drift={drift:.6}",
            dt / mp
        );
    }

    let restore_denoise = [
        ("NAFNet SIDD", NAFNET_SIDD_MODEL_FILE, NAFNET_SIDD_MODEL_SHA256),
        ("SCUNet PSNR", SCUNET_PSNR_MODEL_FILE, SCUNET_PSNR_MODEL_SHA256),
        ("SCUNet GAN", SCUNET_GAN_MODEL_FILE, SCUNET_GAN_MODEL_SHA256),
    ];
    for (label, file, sha) in restore_denoise {
        let path = dir.join(file);
        for allow_gpu in [false, true] {
            // Warmup (loads & caches ONNX/DirectML session)
            let _ = restore_linear_rgb_with_progress(
                &path, sha, label, allow_gpu, &noisy, w, h, 1.0, 20.0, 1.0, &cancel, &mut |_, _| {},
            )
            .expect(label);
            let t0 = Instant::now();
            let out = restore_linear_rgb_with_progress(
                &path,
                sha,
                label,
                allow_gpu,
                &noisy,
                w,
                h,
                1.0,
                20.0,
                1.0,
                &cancel,
                &mut |_, _| {},
            )
            .expect(label);
            let dt = t0.elapsed().as_secs_f64();
            let r = rmse(&out, &clean);
            let m_in = mean_rgb(&noisy);
            let m_out = mean_rgb(&out);
            let drift = (0..3).map(|c| (m_in[c] - m_out[c]).abs()).fold(0.0_f64, f64::max);
            assert!(r < noisy_rmse, "{label} did not reduce noise RMSE");
            assert!(drift < 1e-3, "{label} drifted color/luminance: {drift}");
            eprintln!(
                "[Denoise] {label:<17} | gpu={allow_gpu:<5} | {dt:.3}s ({:.2} s/MP) | rmse={r:.5} (in={noisy_rmse:.5}) | mean_drift={drift:.6}",
                dt / mp
            );
        }
    }

    // 2. Sharpen models (Fast Deconvolution + ONNX CPU vs GPU)
    {
        let t0 = Instant::now();
        let out = deconvolve_linear_rgb_with_progress(&blurred, w, h, 1.0, &cancel, &mut |_, _| {})
            .expect("Fast Deconvolution");
        let dt = t0.elapsed().as_secs_f64();
        let g = mean_gradient(&out, w as usize, h as usize);
        assert!(g >= blur_grad, "Fast Deconvolution failed to increase gradient");
        eprintln!(
            "[Sharpen] Fast Deconv       | gpu=false | {dt:.3}s ({:.2} s/MP) | grad={g:.5} (in={blur_grad:.5})",
            dt / mp
        );
    }

    let restore_sharpen = [
        ("NAFNet Deblur", SHARPEN_MODEL_FILE, SHARPEN_MODEL_SHA256),
        ("NAFNet REDS", NAFNET_REDS_MODEL_FILE, NAFNET_REDS_MODEL_SHA256),
        ("Restormer Defocus", RESTORMER_DEFOCUS_MODEL_FILE, RESTORMER_DEFOCUS_MODEL_SHA256),
        ("Restormer Motion", RESTORMER_MOTION_MODEL_FILE, RESTORMER_MOTION_MODEL_SHA256),
    ];
    for (label, file, sha) in restore_sharpen {
        let path = dir.join(file);
        for allow_gpu in [false, true] {
            // Warmup (loads & caches ONNX/DirectML session)
            let _ = restore_linear_rgb_with_progress(
                &path, sha, label, allow_gpu, &blurred, w, h, 1.0, 5.0, 5.0, &cancel, &mut |_, _| {},
            )
            .expect(label);
            let t0 = Instant::now();
            let out = restore_linear_rgb_with_progress(
                &path,
                sha,
                label,
                allow_gpu,
                &blurred,
                w,
                h,
                1.0,
                5.0,
                5.0,
                &cancel,
                &mut |_, _| {},
            )
            .expect(label);
            let dt = t0.elapsed().as_secs_f64();
            let g = mean_gradient(&out, w as usize, h as usize);
            let m_in = mean_rgb(&blurred);
            let m_out = mean_rgb(&out);
            let drift = (0..3).map(|c| (m_in[c] - m_out[c]).abs()).fold(0.0_f64, f64::max);
            assert!(g >= blur_grad * 0.98, "{label} blurred input");
            assert!(drift < 1e-3, "{label} drifted color/luminance: {drift}");
            eprintln!(
                "[Sharpen] {label:<17} | gpu={allow_gpu:<5} | {dt:.3}s ({:.2} s/MP) | grad={g:.5} (in={blur_grad:.5}) | mean_drift={drift:.6}",
                dt / mp
            );
        }
    }

    // 3. AI Upscale 2x (Swin2SR) CPU vs GPU
    let upscale_path = dir.join(UPSCALE_MODEL_FILE);
    let mut rgba_in = vec![255u8; (w * h * 4) as usize];
    for (i, px) in clean.as_chunks::<3>().0.iter().enumerate() {
        rgba_in[i * 4] = (px[0].clamp(0.0, 1.0) * 255.0).round() as u8;
        rgba_in[i * 4 + 1] = (px[1].clamp(0.0, 1.0) * 255.0).round() as u8;
        rgba_in[i * 4 + 2] = (px[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    for allow_gpu in [false, true] {
        let _ = upscale_2x_srgb_rgba8_with_progress(
            &upscale_path, &rgba_in, w, h, allow_gpu, &cancel, &mut |_, _| {},
        )
        .expect("Swin2SR 2x warmup");
        let t0 = Instant::now();
        let (out, ow, oh) = upscale_2x_srgb_rgba8_with_progress(
            &upscale_path, &rgba_in, w, h, allow_gpu, &cancel, &mut |_, _| {},
        )
        .expect("Swin2SR 2x");
        let dt = t0.elapsed().as_secs_f64();
        assert_eq!((ow, oh), (w * 2, h * 2));
        assert_eq!(out.len(), (ow * oh * 4) as usize);
        eprintln!(
            "[Upscale] Swin2SR 2x        | gpu={allow_gpu:<5} | {dt:.3}s ({:.2} s/MP) | {}x{} -> {}x{}",
            dt / mp,
            w,
            h,
            ow,
            oh
        );
    }
}
