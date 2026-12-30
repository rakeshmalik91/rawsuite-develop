use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, UNIX_EPOCH};

use crossbeam_channel::{Receiver, Sender, unbounded};
use rawsuite_develop_ai::{DepthMap, DepthModelKind, estimate_depth_for_kind_srgb_rgb8};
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

const DEPTH_CACHE_MAGIC: &[u8; 4] = b"RSD2";

fn depth_cache_path(path: &Path, model_id: &str, proxy_max_edge: u32) -> Option<PathBuf> {
    let meta = std::fs::metadata(path).ok()?;
    let modified = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| (d.as_secs(), d.subsec_nanos()));
    let mut hasher = DefaultHasher::new();
    path.file_name().hash(&mut hasher);
    meta.len().hash(&mut hasher);
    modified.hash(&mut hasher);
    model_id.hash(&mut hasher);
    proxy_max_edge.hash(&mut hasher);
    let key = format!("{:016x}.rsd", hasher.finish());
    Some(
        rawsuite_develop_io::AppPaths::resolve()
            .cache_dir
            .join("depth")
            .join(key),
    )
}

pub(super) fn load_cached_depth(path: &Path, model_id: &str, proxy_max_edge: u32) -> Option<DepthMap> {
    let cache_path = depth_cache_path(path, model_id, proxy_max_edge)?;
    let bytes = std::fs::read(cache_path).ok()?;
    if bytes.len() < 12 || &bytes[0..4] != DEPTH_CACHE_MAGIC {
        return None;
    }
    let width = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let height = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let expected = (width as usize).checked_mul(height as usize)?;
    if width == 0 || height == 0 || bytes.len() != 12 + expected {
        return None;
    }
    Some(DepthMap {
        width,
        height,
        values: bytes[12..].to_vec(),
    })
}

pub(super) fn save_cached_depth(path: &Path, model_id: &str, proxy_max_edge: u32, depth: &DepthMap) {
    let Some(cache_path) = depth_cache_path(path, model_id, proxy_max_edge) else {
        return;
    };
    if let Some(parent) = cache_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut bytes = Vec::with_capacity(12 + depth.values.len());
    bytes.extend_from_slice(DEPTH_CACHE_MAGIC);
    bytes.extend_from_slice(&depth.width.to_le_bytes());
    bytes.extend_from_slice(&depth.height.to_le_bytes());
    bytes.extend_from_slice(&depth.values);
    let _ = std::fs::write(cache_path, bytes);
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
                    if let Some(cached) = load_cached_depth(&path, &model_id, proxy_max_edge) {
                        return Ok(cached);
                    }
                    let (src_w, src_h, lin_rgb) = raw.build_linear_proxy_rgb(proxy_max_edge);
                    let srgb_u8 = linear_proxy_to_srgb_u8(&lin_rgb);
                    let kind = DepthModelKind::from_model_id(&model_id);
                    let model_path =
                        super::ai_worker::resolve_ai_model_path(kind.filename(), "AI Depth")?;
                    let depth = estimate_depth_for_kind_srgb_rgb8(
                        &model_path,
                        kind,
                        &srgb_u8,
                        src_w,
                        src_h,
                        src_w,
                        src_h,
                        allow_directml,
                    )?;
                    save_cached_depth(&path, &model_id, proxy_max_edge, &depth);
                    Ok(depth)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_disk_cache_roundtrips_and_validates_payload() {
        let dir = std::env::temp_dir().join(format!("rawsuite_depth_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fake_raw = dir.join("sample.arw");
        std::fs::write(&fake_raw, b"dummy").unwrap();
        let model = "test/depth-model-v2";
        assert!(load_cached_depth(&fake_raw, model, 1024).is_none());

        let depth = DepthMap {
            width: 4,
            height: 3,
            values: (0..12u8).collect(),
        };
        save_cached_depth(&fake_raw, model, 1024, &depth);
        let loaded = load_cached_depth(&fake_raw, model, 1024).expect("cached depth");
        assert_eq!(loaded.width, 4);
        assert_eq!(loaded.height, 3);
        assert_eq!(loaded.values, depth.values);

        if let Some(p) = depth_cache_path(&fake_raw, model, 1024) {
            let _ = std::fs::remove_file(p);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
