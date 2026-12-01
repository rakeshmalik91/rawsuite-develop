use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender, unbounded};
use rawsuite_develop_io::RawImage;

pub(super) enum Request {
    SegmentPoint {
        generation: u64,
        path: PathBuf,
        raw: Arc<RawImage>,
        proxy_max_edge: u32,
        point_uv: [f32; 2],
        cancel: Arc<AtomicBool>,
    },
    Shutdown,
}

pub(super) enum Response {
    Complete {
        generation: u64,
        path: PathBuf,
        width: u32,
        height: u32,
        coverage: Vec<u8>,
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
        .name("rawsuite-develop-mask-segmentation".into())
        .spawn(move || {
            while let Ok(request) = request_rx.recv() {
                let Request::SegmentPoint {
                    generation,
                    path,
                    raw,
                    proxy_max_edge,
                    point_uv,
                    cancel,
                } = request
                else {
                    break;
                };
                if cancel.load(Ordering::Relaxed) {
                    continue;
                }
                let started = Instant::now();
                let result = (|| {
                    let (width, height, rgb) = raw.build_linear_proxy_rgb(proxy_max_edge);
                    let encoder = model_path(rawsuite_develop_ai::SEGMENTATION_ENCODER_FILE)?;
                    let decoder = model_path(rawsuite_develop_ai::SEGMENTATION_DECODER_FILE)?;
                    let coverage = rawsuite_develop_ai::segment_point_linear_rgb(
                        &encoder, &decoder, &rgb, width, height, point_uv, &cancel,
                    )?;
                    Ok::<_, String>((width, height, coverage))
                })();
                if cancel.load(Ordering::Relaxed) {
                    continue;
                }
                let response = match result {
                    Ok((width, height, coverage)) => Response::Complete {
                        generation,
                        path,
                        width,
                        height,
                        coverage,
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
        .expect("spawn mask segmentation worker");
    (request_tx, response_rx)
}

fn model_path(model_file: &str) -> Result<PathBuf, String> {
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
        .ok_or_else(|| format!("Segmentation model '{model_file}' was not found in app resources"))
}
