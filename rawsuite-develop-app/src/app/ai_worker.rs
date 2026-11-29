use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender, unbounded};
use rawsuite_develop_io::RawImage;

pub(super) enum Request {
    Denoise {
        generation: u64,
        path: PathBuf,
        raw: Arc<RawImage>,
        proxy_max_edge: u32,
        strength: f32,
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
        linear_rgb: Vec<f32>,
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
            while let Ok(request) = request_rx.recv() {
                let Request::Denoise {
                    generation,
                    path,
                    raw,
                    proxy_max_edge,
                    strength,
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
                    let model_path = model_path()?;
                    let (width, height, linear_rgb) = raw.build_linear_proxy_rgb(proxy_max_edge);
                    let linear_rgb = rawsuite_develop_ai::denoise_linear_rgb(
                        &model_path,
                        &linear_rgb,
                        width,
                        height,
                        strength,
                        &cancel,
                    )?;
                    Ok::<_, String>((width, height, linear_rgb))
                })();

                if cancel.load(Ordering::Relaxed) {
                    continue;
                }
                let response = match result {
                    Ok((width, height, linear_rgb)) => Response::Complete {
                        generation,
                        path,
                        width,
                        height,
                        linear_rgb,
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
        .expect("spawn AI denoise worker");
    (request_tx, response_rx)
}

pub(super) fn model_path() -> Result<PathBuf, String> {
    let model_file = rawsuite_develop_ai::MODEL_FILE;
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
                "Pinned AI denoise model '{model_file}' was not found beside the app or in the app resources"
            )
        })
}
