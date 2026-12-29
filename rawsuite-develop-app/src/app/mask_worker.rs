use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender, unbounded};
use rawsuite_develop_io::RawImage;

pub(super) enum Request {
    SegmentPoints {
        generation: u64,
        path: PathBuf,
        raw: Arc<RawImage>,
        proxy_max_edge: u32,
        points_uv: Vec<[f32; 2]>,
        target_mask_id: Option<u64>,
        subtract: bool,
        sensitivity: f32,
        allow_directml: bool,
        cancel: Arc<AtomicBool>,
    },
    SegmentSemantic {
        generation: u64,
        path: PathBuf,
        raw: Arc<RawImage>,
        proxy_max_edge: u32,
        target: rawsuite_develop_ai::SemanticMaskTarget,
        allow_directml: bool,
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
        label: String,
        model_id: String,
        target_mask_id: Option<u64>,
        subtract: bool,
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
                let (
                    generation,
                    path,
                    raw,
                    proxy_max_edge,
                    target,
                    target_mask_id,
                    subtract,
                    sensitivity,
                    allow_directml,
                    cancel,
                ) = match request {
                    Request::SegmentPoints {
                        generation,
                        path,
                        raw,
                        proxy_max_edge,
                        points_uv,
                        target_mask_id,
                        subtract,
                        sensitivity,
                        allow_directml,
                        cancel,
                    } => (
                        generation,
                        path,
                        raw,
                        proxy_max_edge,
                        SegmentationTarget::Points(points_uv),
                        target_mask_id,
                        subtract,
                        sensitivity,
                        allow_directml,
                        cancel,
                    ),
                    Request::SegmentSemantic {
                        generation,
                        path,
                        raw,
                        proxy_max_edge,
                        target,
                        allow_directml,
                        cancel,
                    } => (
                        generation,
                        path,
                        raw,
                        proxy_max_edge,
                        SegmentationTarget::Semantic(target),
                        None,
                        false,
                        0.5,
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
                    let (width, height, rgb) = raw.build_linear_proxy_rgb(proxy_max_edge);
                    match target {
                        SegmentationTarget::Points(points_uv) => {
                            let encoder = super::ai_worker::resolve_ai_model_path(
                                rawsuite_develop_ai::SEGMENTATION_ENCODER_FILE,
                                "Segmentation",
                            )?;
                            let decoder = super::ai_worker::resolve_ai_model_path(
                                rawsuite_develop_ai::SEGMENTATION_DECODER_FILE,
                                "Segmentation",
                            )?;
                            let coverage = rawsuite_develop_ai::segment_points_linear_rgb_with_detail(
                                &encoder,
                                &decoder,
                                &rgb,
                                width,
                                height,
                                &points_uv,
                                sensitivity,
                                allow_directml,
                                &cancel,
                            )?;
                            Ok::<_, String>((
                                width,
                                height,
                                coverage,
                                "AI Selection".to_string(),
                                rawsuite_develop_ai::SEGMENTATION_MODEL_ID.to_string(),
                            ))
                        }
                        SegmentationTarget::Semantic(semantic_target) => {
                            let model = super::ai_worker::resolve_ai_model_path(
                                rawsuite_develop_ai::SEMANTIC_MODEL_FILE,
                                "Segmentation",
                            )?;
                            let coverage = rawsuite_develop_ai::segment_semantic_linear_rgb_with_ep(
                                &model,
                                &rgb,
                                width,
                                height,
                                semantic_target,
                                allow_directml,
                                &cancel,
                            )?;
                            Ok::<_, String>((
                                width,
                                height,
                                coverage,
                                semantic_target.label().to_string(),
                                rawsuite_develop_ai::SEMANTIC_MODEL_ID.to_string(),
                            ))
                        }
                    }
                })();
                if cancel.load(Ordering::Relaxed) {
                    continue;
                }
                let response = match result {
                    Ok((width, height, coverage, label, model_id)) => Response::Complete {
                        generation,
                        path,
                        width,
                        height,
                        coverage,
                        elapsed_ms: started.elapsed().as_secs_f32() * 1000.0,
                        label,
                        model_id,
                        target_mask_id,
                        subtract,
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

enum SegmentationTarget {
    Points(Vec<[f32; 2]>),
    Semantic(rawsuite_develop_ai::SemanticMaskTarget),
}
