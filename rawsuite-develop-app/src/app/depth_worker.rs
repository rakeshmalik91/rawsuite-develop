use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender, unbounded};
use rawsuite_develop_ai::{DEPTH_MODEL_FILE, DepthMap, estimate_depth_srgb_rgb8};
use rawsuite_develop_io::RawImage;

pub(super) enum Request {
    EstimateDepth {
        generation: u64,
        path: PathBuf,
        raw: Arc<RawImage>,
        proxy_max_edge: u32,
        model_id: String,
        allow_directml: bool,
        cancel: Arc<AtomicBool>,
    },
    Shutdown,
}

pub(super) enum Response {
    Complete {
        generation: u64,
        path: PathBuf,
        model_id: String,
        depth: DepthMap,
        elapsed_ms: f32,
    },
    Failed {
        generation: u64,
        path: PathBuf,
        error: String,
    },
}

fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn linear_proxy_to_srgb_u8(rgb: &[f32]) -> Vec<u8> {
    use rayon::prelude::*;
    let white = rawsuite_develop_ai::compute_exposure_white_point(rgb);
    let inv = 1.0 / white.max(1e-6);
    rgb.par_iter()
        .copied()
        .map(|v| linear_to_srgb_u8(v * inv))
        .collect()
}

pub(super) fn spawn_worker(
    egui_ctx: eframe::egui::Context,
) -> (Sender<Request>, Receiver<Response>) {
    let (request_tx, request_rx) = unbounded::<Request>();
    let (response_tx, response_rx) = unbounded::<Response>();
    std::thread::Builder::new()
        .name("rawsuite-develop-depth-worker".into())
        .spawn(move || {
            while let Ok(request) = request_rx.recv() {
                let (generation, path, raw, proxy_max_edge, model_id, allow_directml, cancel) =
                    match request {
                        Request::EstimateDepth {
                            generation,
                            path,
                            raw,
                            proxy_max_edge,
                            model_id,
                            allow_directml,
                            cancel,
                        } => (
                            generation,
                            path,
                            raw,
                            proxy_max_edge,
                            model_id,
                            allow_directml,
                            cancel,
                        ),
                        Request::Shutdown => break,
                    };
                if cancel.load(Ordering::Relaxed) {
                    continue;
                }
                let started = Instant::now();
                let result = (|| {
                    let (src_w, src_h, lin_rgb) = raw.build_linear_proxy_rgb(proxy_max_edge);
                    let srgb_u8 = linear_proxy_to_srgb_u8(&lin_rgb);
                    let model_path =
                        super::ai_worker::resolve_ai_model_path(DEPTH_MODEL_FILE, "AI Depth")?;
                    estimate_depth_srgb_rgb8(
                        &model_path,
                        &srgb_u8,
                        src_w,
                        src_h,
                        src_w,
                        src_h,
                        allow_directml,
                    )
                })();
                if cancel.load(Ordering::Relaxed) {
                    continue;
                }
                let response = match result {
                    Ok(depth) => Response::Complete {
                        generation,
                        path,
                        model_id,
                        depth,
                        elapsed_ms: started.elapsed().as_secs_f32() * 1000.0,
                    },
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
        .expect("spawn depth estimation worker");
    (request_tx, response_rx)
}
