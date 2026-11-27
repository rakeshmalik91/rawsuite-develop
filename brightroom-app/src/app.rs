use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::single_instance::{IpcCommand, SingleInstanceGuard};
use brightroom_core::{
    AppSettings, BackdropMode, ColorLabel, CropParams, DevelopParams, EditDocument, HistoryStack,
    PickFlag, Snapshot, SourceId, ToneMapperChoice, UiFilmstripFilter, UiState, UiViewMode,
    WorkingColorSpace,
};
use brightroom_gpu::{
    DevelopUniforms, GpuContext, HistogramBins, HistogramCompute, ProxyPipeline, TiledPipeline,
    create_output_texture, upload_xyz_rgba16f,
};
use brightroom_io::{
    AppPaths, ExportFormat, RawDecoder, RawImage, RawlerDecoder, StubDecoder, compute_source_id,
    export_image, find_xmp_for_image, is_supported_image, load_edit_document, load_settings,
    read_xmp_sidecar, save_edit_document, save_settings, save_ui_state, write_xmp_sidecar,
    xmp_sidecar_path_for, XmpSidecar,
};
use chrono::Utc;
use crossbeam_channel::{Receiver, Sender, unbounded};
use eframe::egui::{
    self, Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, TextureHandle, TextureId,
    Vec2,
};
use eframe::egui_wgpu;
use eframe::wgpu;
use lru::LruCache;

const APP_ICON_512: &[u8] = include_bytes!("../resources/icons/bright-room-512.png");
const SPLASH_MIN_DURATION: Duration = Duration::from_millis(1250);

type FilmstripFilter = UiFilmstripFilter;
type ViewMode = UiViewMode;

#[derive(Debug, Clone)]
struct FilmstripItem {
    path: PathBuf,
    filename: String,
    rating: u8,
    pick_flag: PickFlag,
    has_edits: bool,
}

struct CachedProxy {
    raw: Arc<RawImage>,
    proxy_w: u32,
    proxy_h: u32,
    proxy_xyz: Vec<f32>,
}

struct LoadedImageState {
    path: PathBuf,
    raw: Arc<RawImage>,
    proxy_w: u32,
    proxy_h: u32,
    input_tex: wgpu::Texture,
    output_tex: wgpu::Texture,
    _before_tex: Option<wgpu::Texture>,
    egui_tex_id: Option<TextureId>,
    egui_before_tex_id: Option<TextureId>,
    histogram: HistogramBins,
    dirty_gpu: bool,
}

enum DecodeRequest {
    Load {
        generation: u64,
        path: PathBuf,
        synthetic: bool,
        proxy_max_edge: u32,
        cancel: Arc<AtomicBool>,
    },
    Shutdown,
}

enum DecodeResponse {
    Loaded {
        generation: u64,
        path: PathBuf,
        raw: Arc<RawImage>,
        proxy_w: u32,
        proxy_h: u32,
        proxy_xyz: Vec<f32>,
        decode_ms: f32,
    },
    Failed {
        generation: u64,
        path: PathBuf,
        error: String,
    },
}

struct Toast {
    message: String,
    is_error: bool,
    expires_at: Instant,
}

pub struct BrightRoomApp {
    gpu_ctx: Option<GpuContext>,
    proxy_pipeline: Option<ProxyPipeline>,
    hist_compute: Option<HistogramCompute>,
    wgpu_renderer: Option<Arc<eframe::egui::mutex::RwLock<egui_wgpu::Renderer>>>,

    app_paths: AppPaths,
    settings: AppSettings,
    ui_state: UiState,
    ui_state_dirty: bool,
    last_ui_save: Instant,

    // Folder & filmstrip
    current_folder: Option<PathBuf>,
    filmstrip: Vec<FilmstripItem>,
    selected_idx: Option<usize>,

    // Active image & edit state
    loaded: Option<LoadedImageState>,
    doc: EditDocument,
    history: HistoryStack,
    clipboard_develop: Option<DevelopParams>,
    active_drag_group: Option<String>,
    snapshot_name_buf: String,

    // Viewport interaction state (non-persisted transient pan)
    pan: Vec2,

    // Background worker & cache
    decode_tx: Sender<DecodeRequest>,
    decode_rx: Receiver<DecodeResponse>,
    generation: Arc<AtomicU64>,
    active_cancel: Option<Arc<AtomicBool>>,
    proxy_cache: LruCache<PathBuf, CachedProxy>,
    is_loading: bool,
    last_decode_ms: Option<f32>,
    last_gpu_ms: Option<f32>,

    show_splash: bool,
    splash_started_at: Instant,
    splash_logo: Option<TextureHandle>,
    gpu_summary: String,

    _instance_guard: Option<SingleInstanceGuard>,
    ipc_rx: Option<Receiver<IpcCommand>>,

    toast: Option<Toast>,
}

impl BrightRoomApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        initial_path: Option<PathBuf>,
        skip_splash: bool,
        app_paths: AppPaths,
        ui_state: UiState,
        ipc_rx: Option<Receiver<IpcCommand>>,
        instance_guard: Option<SingleInstanceGuard>,
    ) -> Self {
        let settings = load_settings(&app_paths);
        apply_darkroom_theme(&cc.egui_ctx, settings.backdrop);

        let splash_logo = load_splash_logo(&cc.egui_ctx);

        let (gpu_ctx, proxy_pipeline, hist_compute, wgpu_renderer, gpu_summary) =
            if let Some(rs) = &cc.wgpu_render_state {
                let ctx = GpuContext::from_parts(
                    rs.device.clone(),
                    rs.queue.clone(),
                    rs.adapter.get_info(),
                );
                let summary = ctx.summary();
                let pipe = ProxyPipeline::new(&ctx);
                let hist = HistogramCompute::new(&ctx);
                (
                    Some(ctx),
                    Some(pipe),
                    Some(hist),
                    Some(Arc::clone(&rs.renderer)),
                    summary,
                )
            } else {
                (None, None, None, None, "Software / Default GPU".to_string())
            };

        let (decode_tx, worker_rx) = unbounded::<DecodeRequest>();
        let (worker_tx, decode_rx) = unbounded::<DecodeResponse>();
        let egui_ctx = cc.egui_ctx.clone();

        std::thread::Builder::new()
            .name("brightroom-decode".into())
            .spawn(move || {
                let raw_decoder = RawlerDecoder::new();
                let stub_decoder = StubDecoder {
                    width: 1920,
                    height: 1280,
                };
                while let Ok(req) = worker_rx.recv() {
                    match req {
                        DecodeRequest::Shutdown => break,
                        DecodeRequest::Load {
                            generation,
                            path,
                            synthetic,
                            proxy_max_edge,
                            cancel,
                        } => {
                            if cancel.load(Ordering::Relaxed) {
                                continue;
                            }
                            let t0 = Instant::now();
                            let decoded = if synthetic {
                                stub_decoder.decode(&path)
                            } else {
                                raw_decoder.decode(&path)
                            };
                            if cancel.load(Ordering::Relaxed) {
                                continue;
                            }
                            match decoded {
                                Ok(raw) => {
                                    let (pw, ph, proxy_xyz) =
                                        raw.build_linear_proxy_xyz(proxy_max_edge);
                                    let decode_ms = t0.elapsed().as_secs_f32() * 1000.0;
                                    let _ = worker_tx.send(DecodeResponse::Loaded {
                                        generation,
                                        path,
                                        raw: Arc::new(raw),
                                        proxy_w: pw,
                                        proxy_h: ph,
                                        proxy_xyz,
                                        decode_ms,
                                    });
                                }
                                Err(err) => {
                                    let _ = worker_tx.send(DecodeResponse::Failed {
                                        generation,
                                        path,
                                        error: err.to_string(),
                                    });
                                }
                            }
                            egui_ctx.request_repaint();
                        }
                    }
                }
            })
            .expect("spawn decode worker");

        let dummy_doc = empty_doc(PathBuf::from("synthetic-demo.arw"));
        let mut app = Self {
            gpu_ctx,
            proxy_pipeline,
            hist_compute,
            wgpu_renderer,
            app_paths,
            settings,
            ui_state,
            ui_state_dirty: false,
            last_ui_save: Instant::now(),
            current_folder: None,
            filmstrip: Vec::new(),
            selected_idx: None,
            loaded: None,
            history: HistoryStack::new(dummy_doc.clone()),
            doc: dummy_doc,
            clipboard_develop: None,
            active_drag_group: None,
            snapshot_name_buf: String::new(),
            pan: Vec2::ZERO,
            decode_tx,
            decode_rx,
            generation: Arc::new(AtomicU64::new(1)),
            active_cancel: None,
            proxy_cache: LruCache::new(NonZeroUsize::new(6).expect("non-zero")),
            is_loading: false,
            last_decode_ms: None,
            last_gpu_ms: None,
            show_splash: !skip_splash,
            splash_started_at: Instant::now(),
            splash_logo,
            gpu_summary,
            _instance_guard: instance_guard,
            ipc_rx,
            toast: None,
        };

        if let Some(p) = initial_path {
            if p.is_dir() {
                app.open_folder(&p, None);
            } else if p.is_file() {
                if let Some(parent) = p.parent() {
                    app.open_folder(parent, Some(&p));
                }
            }
        } else {
            app.restore_session();
        }

        app
    }

    fn restore_session(&mut self) {
        let saved_folder = self.ui_state.open_folder.clone();
        let saved_active = self.ui_state.active_file.clone();
        let saved_files = self.ui_state.open_files.clone();
        let was_demo = self.ui_state.was_synthetic_demo;
        let saved_fit = self.ui_state.fit_to_screen;
        let saved_zoom = self.ui_state.zoom;

        if let Some(folder) = saved_folder.filter(|p| p.is_dir()) {
            self.open_folder(&folder, saved_active.as_deref());
        } else if !saved_files.is_empty() {
            let existing: Vec<PathBuf> = saved_files
                .into_iter()
                .filter(|p| p.is_file() && is_supported_image(p))
                .collect();
            if !existing.is_empty() {
                self.open_file_list(existing, saved_active.as_deref());
            }
        } else if was_demo {
            self.load_synthetic_demo();
        }

        self.ui_state.fit_to_screen = saved_fit;
        self.ui_state.zoom = saved_zoom;
    }

    fn show_toast(&mut self, message: impl Into<String>, is_error: bool) {
        self.toast = Some(Toast {
            message: message.into(),
            is_error,
            expires_at: Instant::now() + Duration::from_secs(4),
        });
    }

    fn open_folder(&mut self, folder: &Path, preferred_file: Option<&Path>) {
        let Ok(entries) = std::fs::read_dir(folder) else {
            self.show_toast(format!("Cannot read folder: {}", folder.display()), true);
            return;
        };

        let mut paths = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file() && is_supported_image(&path) {
                paths.push(path);
            }
        }
        paths.sort();

        self.current_folder = Some(folder.to_path_buf());
        self.ui_state.open_folder = Some(folder.to_path_buf());
        self.ui_state.was_synthetic_demo = false;
        self.populate_filmstrip(paths, preferred_file);
        if self.filmstrip.is_empty() {
            self.show_toast("No supported RAW or raster images found in folder.", false);
        }
        self.ui_state_dirty = true;
    }

    fn open_file_list(&mut self, paths: Vec<PathBuf>, preferred_file: Option<&Path>) {
        self.current_folder = None;
        self.ui_state.open_folder = None;
        self.ui_state.was_synthetic_demo = false;
        self.populate_filmstrip(paths, preferred_file);
        self.ui_state_dirty = true;
    }

    fn populate_filmstrip(&mut self, paths: Vec<PathBuf>, preferred_file: Option<&Path>) {
        let mut items = Vec::with_capacity(paths.len());
        for path in paths {
            let filename = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_string();
            let mut rating = 0;
            let mut pick_flag = PickFlag::Unmarked;
            if let Some(xmp_path) = find_xmp_for_image(&path) {
                if let Ok(xmp) = read_xmp_sidecar(&xmp_path) {
                    rating = xmp.rating.unwrap_or(0);
                    pick_flag = xmp.pick_flag.unwrap_or(PickFlag::Unmarked);
                }
            }
            let has_edits = brightroom_io::edit_document_path_for(&path).exists();
            if let Ok(Some(doc)) = load_edit_document(&path) {
                rating = doc.rating.max(rating);
                if doc.pick_flag != PickFlag::Unmarked {
                    pick_flag = doc.pick_flag;
                }
            }
            items.push(FilmstripItem {
                path,
                filename,
                rating,
                pick_flag,
                has_edits,
            });
        }

        self.ui_state.open_files = items.iter().map(|it| it.path.clone()).collect();
        self.filmstrip = items;
        self.selected_idx = None;
        if !self.filmstrip.is_empty() {
            let idx = preferred_file
                .and_then(|pref| self.filmstrip.iter().position(|it| it.path == pref))
                .unwrap_or(0);
            self.select_index(idx);
        } else {
            self.ui_state.active_file = None;
        }
    }

    fn select_index(&mut self, idx: usize) {
        let Some(item) = self.filmstrip.get(idx).cloned() else {
            return;
        };
        self.selected_idx = Some(idx);
        self.ui_state.active_file = Some(item.path.clone());
        self.ui_state.was_synthetic_demo = false;
        self.ui_state_dirty = true;
        self.load_image_document(&item.path);
        self.request_decode(item.path, false);
    }

    fn load_synthetic_demo(&mut self) {
        let demo_path = PathBuf::from("synthetic-demo.arw");
        self.selected_idx = None;
        self.ui_state.active_file = None;
        self.ui_state.was_synthetic_demo = true;
        self.ui_state_dirty = true;
        let mut doc = empty_doc(demo_path.clone());
        doc.tone_mapper = self.settings.default_tone_mapper;
        self.doc = doc.clone();
        self.history = HistoryStack::new(doc);
        self.request_decode(demo_path, true);
    }

    fn load_image_document(&mut self, path: &Path) {
        let mut doc = match load_edit_document(path) {
            Ok(Some(existing)) => existing,
            _ => {
                let source_id = compute_source_id(path).unwrap_or(SourceId {
                    filename: path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("unknown")
                        .to_string(),
                    file_size: 0,
                    partial_hash: [0; 16],
                });
                let mut d = EditDocument::new(path.to_path_buf(), source_id);
                d.tone_mapper = self.settings.default_tone_mapper;
                d
            }
        };

        if let Some(xmp_path) = find_xmp_for_image(path) {
            if let Ok(xmp) = read_xmp_sidecar(&xmp_path) {
                if let Some(r) = xmp.rating {
                    doc.rating = r;
                }
                if let Some(p) = xmp.pick_flag {
                    doc.pick_flag = p;
                }
                if let Some(lbl) = xmp.color_label() {
                    doc.color_label = Some(lbl);
                }
            }
        }

        self.doc = doc.clone();
        self.history = HistoryStack::new(doc);
        self.active_drag_group = None;
        self.pan = Vec2::ZERO;
    }

    fn request_decode(&mut self, path: PathBuf, synthetic: bool) {
        if let Some(prev_cancel) = self.active_cancel.take() {
            prev_cancel.store(true, Ordering::Relaxed);
        }
        let gen_id = self.generation.fetch_add(1, Ordering::SeqCst) + 1;

        if !synthetic {
            if let Some(cached) = self.proxy_cache.get(&path) {
                let raw = Arc::clone(&cached.raw);
                let pw = cached.proxy_w;
                let ph = cached.proxy_h;
                let xyz = cached.proxy_xyz.clone();
                self.install_loaded_proxy(path, raw, pw, ph, &xyz);
                self.is_loading = false;
                return;
            }
        }

        let cancel = Arc::new(AtomicBool::new(false));
        self.active_cancel = Some(Arc::clone(&cancel));
        self.is_loading = true;

        let _ = self.decode_tx.send(DecodeRequest::Load {
            generation: gen_id,
            path,
            synthetic,
            proxy_max_edge: self.settings.proxy_max_edge,
            cancel,
        });
    }

    fn poll_decode_responses(&mut self) {
        let current_gen = self.generation.load(Ordering::SeqCst);
        while let Ok(resp) = self.decode_rx.try_recv() {
            match resp {
                DecodeResponse::Loaded {
                    generation,
                    path,
                    raw,
                    proxy_w,
                    proxy_h,
                    proxy_xyz,
                    decode_ms,
                } => {
                    if generation != current_gen {
                        continue;
                    }
                    self.is_loading = false;
                    self.last_decode_ms = Some(decode_ms);
                    self.proxy_cache.put(
                        path.clone(),
                        CachedProxy {
                            raw: Arc::clone(&raw),
                            proxy_w,
                            proxy_h,
                            proxy_xyz: proxy_xyz.clone(),
                        },
                    );
                    self.install_loaded_proxy(path, raw, proxy_w, proxy_h, &proxy_xyz);
                }
                DecodeResponse::Failed {
                    generation,
                    path,
                    error,
                } => {
                    if generation != current_gen {
                        continue;
                    }
                    self.is_loading = false;
                    self.show_toast(
                        format!("Failed to decode {}: {error}", path.display()),
                        true,
                    );
                }
            }
        }
    }

    fn free_loaded_egui_textures(&mut self) {
        if let (Some(loaded), Some(renderer)) = (&mut self.loaded, &self.wgpu_renderer) {
            let mut r = renderer.write();
            if let Some(id) = loaded.egui_tex_id.take() {
                r.free_texture(&id);
            }
            if let Some(id) = loaded.egui_before_tex_id.take() {
                r.free_texture(&id);
            }
        }
    }

    fn install_loaded_proxy(
        &mut self,
        path: PathBuf,
        raw: Arc<RawImage>,
        proxy_w: u32,
        proxy_h: u32,
        proxy_xyz: &[f32],
    ) {
        self.free_loaded_egui_textures();
        let Some(ctx) = &self.gpu_ctx else {
            return;
        };

        let Ok(input_tex) = upload_xyz_rgba16f(ctx, proxy_xyz, proxy_w, proxy_h) else {
            self.show_toast("GPU out of memory uploading proxy texture", true);
            return;
        };
        let output_tex = create_output_texture(ctx, proxy_w, proxy_h);
        let before_tex = Some(create_output_texture(ctx, proxy_w, proxy_h));

        // Run neutral "before" pass once for instant split compare
        if let (Some(pipe), Some(btex)) = (&self.proxy_pipeline, &before_tex) {
            let neutral_u = DevelopUniforms::from_params(
                &DevelopParams::default(),
                &CropParams::default(),
                self.doc.tone_mapper,
                self.settings.working_space,
                proxy_w,
                proxy_h,
            );
            pipe.execute(ctx, &input_tex, btex, &neutral_u);
        }

        let (egui_tex_id, egui_before_tex_id) = if let Some(renderer) = &self.wgpu_renderer {
            let mut r = renderer.write();
            let view = output_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let id = r.register_native_texture(&ctx.device, &view, wgpu::FilterMode::Linear);
            let before_id = before_tex.as_ref().map(|bt| {
                let bv = bt.create_view(&wgpu::TextureViewDescriptor::default());
                r.register_native_texture(&ctx.device, &bv, wgpu::FilterMode::Linear)
            });
            (Some(id), before_id)
        } else {
            (None, None)
        };

        self.loaded = Some(LoadedImageState {
            path,
            raw,
            proxy_w,
            proxy_h,
            input_tex,
            output_tex,
            _before_tex: before_tex,
            egui_tex_id,
            egui_before_tex_id,
            histogram: HistogramBins::default(),
            dirty_gpu: true,
        });
    }

    fn run_gpu_if_dirty(&mut self) {
        let (Some(ctx), Some(pipe), Some(loaded)) =
            (&self.gpu_ctx, &self.proxy_pipeline, &mut self.loaded)
        else {
            return;
        };
        if !loaded.dirty_gpu {
            return;
        }

        let t0 = Instant::now();
        let mut uniforms = DevelopUniforms::from_params(
            &self.doc.develop,
            &self.doc.crop,
            self.doc.tone_mapper,
            self.settings.working_space,
            loaded.proxy_w,
            loaded.proxy_h,
        );
        uniforms.clipping_overlay = u32::from(self.ui_state.clipping_overlay);

        pipe.execute(ctx, &loaded.input_tex, &loaded.output_tex, &uniforms);

        if let Some(hist) = &self.hist_compute {
            if let Ok(bins) = hist.compute(ctx, &loaded.output_tex, loaded.proxy_w, loaded.proxy_h)
            {
                loaded.histogram = bins;
            }
        }

        self.last_gpu_ms = Some(t0.elapsed().as_secs_f32() * 1000.0);
        loaded.dirty_gpu = false;
    }

    fn mark_dirty_and_push_history(&mut self, coalesce_group: Option<&str>) {
        self.doc.modified_at = Utc::now();
        if let Some(group) = coalesce_group {
            if self.active_drag_group.as_deref() != Some(group) {
                if self.active_drag_group.is_some() {
                    self.history.end_coalesce();
                }
                self.history.begin_coalesce(group);
                self.active_drag_group = Some(group.to_string());
            }
            self.history.push_state(self.doc.clone());
        } else {
            if self.active_drag_group.take().is_some() {
                self.history.end_coalesce();
            }
            self.history.push_state(self.doc.clone());
        }
        if let Some(loaded) = &mut self.loaded {
            loaded.dirty_gpu = true;
        }
    }

    fn end_drag_if_any(&mut self) {
        if self.active_drag_group.take().is_some() {
            self.history.end_coalesce();
        }
    }

    fn undo(&mut self) {
        self.end_drag_if_any();
        if self.history.undo() {
            self.doc = self.history.current_state().clone();
            if let Some(loaded) = &mut self.loaded {
                loaded.dirty_gpu = true;
            }
        }
    }

    fn redo(&mut self) {
        self.end_drag_if_any();
        if self.history.redo() {
            self.doc = self.history.current_state().clone();
            if let Some(loaded) = &mut self.loaded {
                loaded.dirty_gpu = true;
            }
        }
    }

    fn save_current_sidecars(&mut self) {
        let Some(loaded) = &self.loaded else {
            return;
        };
        let path = loaded.path.clone();
        if path == Path::new("synthetic-demo.arw") {
            self.show_toast("Cannot save sidecars for in-memory synthetic demo", false);
            return;
        }
        if let Err(err) = save_edit_document(&path, &self.doc) {
            self.show_toast(format!("Failed saving sidecar: {err}"), true);
            return;
        }
        if self.settings.auto_write_xmp {
            let xmp_path = xmp_sidecar_path_for(&path);
            let xmp = XmpSidecar {
                rating: Some(self.doc.rating),
                pick_flag: Some(self.doc.pick_flag),
                label: self
                    .doc
                    .color_label
                    .map(|l| l.as_xmp_str().to_string())
                    .or_else(|| match self.doc.pick_flag {
                        PickFlag::Picked => Some("Green".into()),
                        PickFlag::Rejected => Some("Red".into()),
                        PickFlag::Unmarked => None,
                    }),
            };
            if let Err(err) = write_xmp_sidecar(&xmp_path, &xmp) {
                self.show_toast(format!("Saved JSON, but XMP write failed: {err}"), true);
                return;
            }
        }

        if let Some(idx) = self.selected_idx {
            if let Some(item) = self.filmstrip.get_mut(idx) {
                item.rating = self.doc.rating;
                item.pick_flag = self.doc.pick_flag;
                item.has_edits = true;
            }
        }
        self.show_toast("Saved .brightroom.json & .xmp sidecars", false);
    }

    fn export_current_full_res(&mut self, format: ExportFormat) {
        let (Some(ctx), Some(pipe), Some(loaded)) =
            (&self.gpu_ctx, &self.proxy_pipeline, &self.loaded)
        else {
            self.show_toast("No image loaded to export", true);
            return;
        };

        let default_name = loaded
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("export");
        let ext = format.default_extension();
        let Some(out_path) = rfd::FileDialog::new()
            .set_file_name(format!("{default_name}_brightroom.{ext}"))
            .add_filter(ext.to_uppercase(), &[ext])
            .save_file()
        else {
            return;
        };

        let t0 = Instant::now();
        let xyz = loaded.raw.to_xyz_rgba_f32();
        let tiled = TiledPipeline::new(pipe);
        let uniforms = DevelopUniforms::from_params(
            &self.doc.develop,
            &self.doc.crop,
            self.doc.tone_mapper,
            self.settings.working_space,
            loaded.raw.width,
            loaded.raw.height,
        );

        match tiled.render_full_res_rgba8(
            ctx,
            &xyz,
            loaded.raw.width,
            loaded.raw.height,
            self.settings.export_tile_size,
            &uniforms,
        ) {
            Ok(rgba8) => {
                if let Err(err) =
                    export_image(&rgba8, loaded.raw.width, loaded.raw.height, format, &out_path)
                {
                    self.show_toast(format!("Export failed: {err}"), true);
                } else {
                    let ms = t0.elapsed().as_secs_f32() * 1000.0;
                    self.show_toast(
                        format!(
                            "Exported {} ({}x{}) in {:.0} ms",
                            out_path.display(),
                            loaded.raw.width,
                            loaded.raw.height,
                            ms
                        ),
                        false,
                    );
                }
            }
            Err(err) => {
                self.show_toast(format!("GPU tiled render failed: {err}"), true);
            }
        }
    }

    fn visible_filmstrip_indices(&self) -> Vec<usize> {
        self.filmstrip
            .iter()
            .enumerate()
            .filter_map(|(i, item)| match self.ui_state.filmstrip_filter {
                FilmstripFilter::All => Some(i),
                FilmstripFilter::Picked => (item.pick_flag == PickFlag::Picked).then_some(i),
                FilmstripFilter::Rated1Plus => (item.rating >= 1).then_some(i),
            })
            .collect()
    }

    fn step_selection(&mut self, delta: isize) {
        let vis = self.visible_filmstrip_indices();
        if vis.is_empty() {
            return;
        }
        let cur_pos = self
            .selected_idx
            .and_then(|idx| vis.iter().position(|&v| v == idx))
            .unwrap_or(0);
        let next_pos = (cur_pos as isize + delta).clamp(0, vis.len() as isize - 1) as usize;
        self.select_index(vis[next_pos]);
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let mut save_requested = false;
        let mut undo_req = false;
        let mut redo_req = false;
        let mut rating_key: Option<u8> = None;
        let mut pick_key: Option<PickFlag> = None;
        let mut step_delta: Option<isize> = None;

        ctx.input(|i| {
            if i.modifiers.ctrl && i.key_pressed(egui::Key::Z) {
                undo_req = true;
            }
            if i.modifiers.ctrl && (i.key_pressed(egui::Key::Y) || i.key_pressed(egui::Key::R)) {
                redo_req = true;
            }
            if i.modifiers.ctrl && i.key_pressed(egui::Key::S) {
                save_requested = true;
            }
            if i.key_pressed(egui::Key::J) {
                self.ui_state.clipping_overlay = !self.ui_state.clipping_overlay;
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if i.key_pressed(egui::Key::Backslash) {
                self.ui_state.view_mode = match self.ui_state.view_mode {
                    ViewMode::Develop => ViewMode::SplitCompare,
                    ViewMode::SplitCompare => ViewMode::Develop,
                };
                self.ui_state_dirty = true;
            }
            if i.key_pressed(egui::Key::Z) && !i.modifiers.ctrl {
                self.ui_state.fit_to_screen = !self.ui_state.fit_to_screen;
                if !self.ui_state.fit_to_screen {
                    self.ui_state.zoom = 1.0;
                }
                self.pan = Vec2::ZERO;
                self.ui_state_dirty = true;
            }
            if i.key_pressed(egui::Key::P) {
                pick_key = Some(PickFlag::Picked);
            } else if i.key_pressed(egui::Key::X) {
                pick_key = Some(PickFlag::Rejected);
            } else if i.key_pressed(egui::Key::U) {
                pick_key = Some(PickFlag::Unmarked);
            }
            if i.key_pressed(egui::Key::Num0) {
                rating_key = Some(0);
            } else if i.key_pressed(egui::Key::Num1) {
                rating_key = Some(1);
            } else if i.key_pressed(egui::Key::Num2) {
                rating_key = Some(2);
            } else if i.key_pressed(egui::Key::Num3) {
                rating_key = Some(3);
            } else if i.key_pressed(egui::Key::Num4) {
                rating_key = Some(4);
            } else if i.key_pressed(egui::Key::Num5) {
                rating_key = Some(5);
            }
            if i.key_pressed(egui::Key::ArrowRight) {
                step_delta = Some(1);
            } else if i.key_pressed(egui::Key::ArrowLeft) {
                step_delta = Some(-1);
            }
        });

        if undo_req {
            self.undo();
        }
        if redo_req {
            self.redo();
        }
        if let Some(p) = pick_key {
            self.doc.pick_flag = p;
            self.mark_dirty_and_push_history(None);
            self.save_current_sidecars();
        }
        if let Some(r) = rating_key {
            self.doc.rating = r;
            self.mark_dirty_and_push_history(None);
            self.save_current_sidecars();
        }
        if save_requested {
            self.save_current_sidecars();
        }
        if let Some(d) = step_delta {
            self.step_selection(d);
        }
    }

    fn render_top_bar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("BrightRoom").strong().size(15.0));
            ui.separator();

            if ui.button("Open File...").clicked() {
                if let Some(paths) = rfd::FileDialog::new()
                    .add_filter(
                        "Images & RAW",
                        &[
                            "arw", "cr2", "cr3", "dng", "nef", "raf", "orf", "rw2", "jpg", "jpeg",
                            "png", "tif", "tiff",
                        ],
                    )
                    .pick_files()
                {
                    if paths.len() == 1 {
                        let path = &paths[0];
                        if let Some(parent) = path.parent() {
                            self.open_folder(parent, Some(path));
                        }
                    } else if !paths.is_empty() {
                        self.open_file_list(paths, None);
                    }
                }
            }

            if ui.button("Open Folder...").clicked() {
                if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                    self.open_folder(&folder, None);
                }
            }

            if ui.button("Demo HDR").clicked() {
                self.load_synthetic_demo();
            }

            ui.separator();
            ui.label("Panels:");
            if ui
                .selectable_label(self.ui_state.show_left_drawer, "Left")
                .clicked()
            {
                self.ui_state.show_left_drawer = !self.ui_state.show_left_drawer;
                self.ui_state_dirty = true;
            }
            if ui
                .selectable_label(self.ui_state.show_right_inspector, "Inspector")
                .clicked()
            {
                self.ui_state.show_right_inspector = !self.ui_state.show_right_inspector;
                self.ui_state_dirty = true;
            }
            if ui
                .selectable_label(self.ui_state.show_filmstrip, "Filmstrip")
                .clicked()
            {
                self.ui_state.show_filmstrip = !self.ui_state.show_filmstrip;
                self.ui_state_dirty = true;
            }

            ui.separator();
            ui.label("Filter:");
            let prev_filter = self.ui_state.filmstrip_filter;
            ui.selectable_value(&mut self.ui_state.filmstrip_filter, FilmstripFilter::All, "All");
            ui.selectable_value(
                &mut self.ui_state.filmstrip_filter,
                FilmstripFilter::Picked,
                "✓ Picked",
            );
            ui.selectable_value(
                &mut self.ui_state.filmstrip_filter,
                FilmstripFilter::Rated1Plus,
                "★ 1+",
            );
            if self.ui_state.filmstrip_filter != prev_filter {
                self.ui_state_dirty = true;
            }

            ui.separator();
            let prev_vm = self.ui_state.view_mode;
            ui.selectable_value(&mut self.ui_state.view_mode, ViewMode::Develop, "Develop");
            ui.selectable_value(
                &mut self.ui_state.view_mode,
                ViewMode::SplitCompare,
                "Before / After [\\]",
            );
            if self.ui_state.view_mode != prev_vm {
                self.ui_state_dirty = true;
            }

            ui.separator();
            if ui.selectable_label(self.ui_state.fit_to_screen, "Fit").clicked() {
                self.ui_state.fit_to_screen = true;
                self.pan = Vec2::ZERO;
                self.ui_state_dirty = true;
            }
            if ui
                .selectable_label(
                    !self.ui_state.fit_to_screen && (self.ui_state.zoom - 1.0).abs() < 0.01,
                    "1:1",
                )
                .clicked()
            {
                self.ui_state.fit_to_screen = false;
                self.ui_state.zoom = 1.0;
                self.pan = Vec2::ZERO;
                self.ui_state_dirty = true;
            }
            if ui
                .selectable_label(self.ui_state.clipping_overlay, "Clip [J]")
                .clicked()
            {
                self.ui_state.clipping_overlay = !self.ui_state.clipping_overlay;
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }

            ui.separator();
            let prev_backdrop = self.settings.backdrop;
            egui::ComboBox::from_id_salt("backdrop_combo")
                .selected_text(match self.settings.backdrop {
                    BackdropMode::Dark => "Backdrop: Dark",
                    BackdropMode::Neutral18Gray => "Backdrop: 18% Gray",
                    BackdropMode::Light => "Backdrop: Light",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.settings.backdrop, BackdropMode::Dark, "Dark");
                    ui.selectable_value(
                        &mut self.settings.backdrop,
                        BackdropMode::Neutral18Gray,
                        "Neutral 18% Gray",
                    );
                    ui.selectable_value(&mut self.settings.backdrop, BackdropMode::Light, "Light");
                });
            if self.settings.backdrop != prev_backdrop {
                apply_darkroom_theme(ctx, self.settings.backdrop);
                let _ = save_settings(&self.app_paths, &self.settings);
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Export TIFF16").clicked() {
                    self.export_current_full_res(ExportFormat::Tiff16);
                }
                if ui.button("Export PNG").clicked() {
                    self.export_current_full_res(ExportFormat::Png);
                }
                if ui.button("Export JPEG").clicked() {
                    self.export_current_full_res(ExportFormat::Jpeg { quality: 92 });
                }
                if ui.button("Save Sidecar [Ctrl+S]").clicked() {
                    self.save_current_sidecars();
                }
            });
        });
    }

    fn render_left_drawer(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            let hdr_presets = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_presets"),
                self.ui_state.presets_open,
            )
            .show_header(ui, |ui| ui.strong("Presets"));
            if hdr_presets.is_open() != self.ui_state.presets_open {
                self.ui_state.presets_open = hdr_presets.is_open();
                self.ui_state_dirty = true;
            }
            hdr_presets.body(|ui| {
                for (name, preset) in builtin_presets() {
                    if ui.button(name).clicked() {
                        self.doc.develop = preset;
                        self.mark_dirty_and_push_history(None);
                    }
                }
            });

            ui.add_space(8.0);
            ui.strong("Copy / Paste");
            ui.horizontal(|ui| {
                if ui.button("Copy Settings").clicked() {
                    self.clipboard_develop = Some(self.doc.develop.clone());
                    self.show_toast("Copied develop settings", false);
                }
                let can_paste = self.clipboard_develop.is_some();
                if ui
                    .add_enabled(can_paste, egui::Button::new("Paste"))
                    .clicked()
                {
                    if let Some(clip) = self.clipboard_develop.clone() {
                        self.doc.develop = clip;
                        self.mark_dirty_and_push_history(None);
                    }
                }
            });

            ui.add_space(8.0);
            let hdr_snaps = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_snapshots"),
                self.ui_state.snapshots_open,
            )
            .show_header(ui, |ui| ui.strong("Snapshots"));
            if hdr_snaps.is_open() != self.ui_state.snapshots_open {
                self.ui_state.snapshots_open = hdr_snaps.is_open();
                self.ui_state_dirty = true;
            }
            hdr_snaps.body(|ui| {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.snapshot_name_buf)
                            .hint_text("Snapshot name")
                            .desired_width(110.0),
                    );
                    if ui.button("+ Save").clicked() {
                        let name = if self.snapshot_name_buf.trim().is_empty() {
                            format!("Snapshot {}", self.doc.snapshots.len() + 1)
                        } else {
                            self.snapshot_name_buf.trim().to_string()
                        };
                        self.doc.snapshots.push(Snapshot {
                            name,
                            created_at: Utc::now(),
                            develop: self.doc.develop.clone(),
                            crop: self.doc.crop.clone(),
                            tone_mapper: self.doc.tone_mapper,
                        });
                        self.snapshot_name_buf.clear();
                        self.mark_dirty_and_push_history(None);
                    }
                });
                let mut apply_snap: Option<Snapshot> = None;
                for snap in &self.doc.snapshots {
                    if ui.button(format!("Apply: {}", snap.name)).clicked() {
                        apply_snap = Some(snap.clone());
                    }
                }
                if let Some(s) = apply_snap {
                    self.doc.develop = s.develop;
                    self.doc.crop = s.crop;
                    self.doc.tone_mapper = s.tone_mapper;
                    self.mark_dirty_and_push_history(None);
                }
            });

            ui.add_space(8.0);
            let hdr_hist = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_history"),
                self.ui_state.history_open,
            )
            .show_header(ui, |ui| ui.strong("History"));
            if hdr_hist.is_open() != self.ui_state.history_open {
                self.ui_state.history_open = hdr_hist.is_open();
                self.ui_state_dirty = true;
            }
            hdr_hist.body(|ui| {
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(self.history.can_undo(), egui::Button::new("Undo"))
                        .clicked()
                    {
                        self.undo();
                    }
                    if ui
                        .add_enabled(self.history.can_redo(), egui::Button::new("Redo"))
                        .clicked()
                    {
                        self.redo();
                    }
                });
                ui.label(
                    RichText::new(format!(
                        "State {} / {}",
                        self.history.current_index() + 1,
                        self.history.len()
                    ))
                    .weak()
                    .size(11.0),
                );
            });
        });
    }

    fn render_right_inspector(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            // Histogram
            ui.heading("Histogram");
            if let Some(loaded) = &self.loaded {
                draw_histogram(ui, &loaded.histogram);
            } else {
                ui.label(RichText::new("No image loaded").weak());
            }

            ui.add_space(6.0);
            // EXIF & Performance telemetry
            if let Some(loaded) = &self.loaded {
                let m = &loaded.raw.metadata;
                let cam = format!("{} {}", m.camera_make, m.camera_model).trim().to_string();
                ui.label(RichText::new(if cam.is_empty() { "Unknown Camera".into() } else { cam }).strong().size(12.0));
                if let Some(lens) = &m.lens {
                    ui.label(RichText::new(lens).weak().size(11.0));
                }
                ui.label(
                    RichText::new(format!(
                        "{}×{} (proxy {}×{}) | ISO {} · {} · {}",
                        loaded.raw.width,
                        loaded.raw.height,
                        loaded.proxy_w,
                        loaded.proxy_h,
                        m.iso.map_or("-".into(), |v| v.to_string()),
                        m.shutter_speed.as_deref().unwrap_or("-"),
                        m.aperture.map_or("-".into(), |v| format!("f/{v:.1}")),
                    ))
                    .weak()
                    .size(11.0),
                );
                if let (Some(dec), Some(gpu)) = (self.last_decode_ms, self.last_gpu_ms) {
                    ui.label(
                        RichText::new(format!("Decode: {dec:.1} ms | GPU pass: {gpu:.2} ms"))
                            .weak()
                            .size(11.0),
                    );
                }
            }

            ui.separator();
            // Rating & Pick Flag
            ui.horizontal(|ui| {
                ui.label("Pick:");
                if ui
                    .selectable_label(self.doc.pick_flag == PickFlag::Picked, "✓ Pick")
                    .clicked()
                {
                    self.doc.pick_flag = PickFlag::Picked;
                    self.mark_dirty_and_push_history(None);
                }
                if ui
                    .selectable_label(self.doc.pick_flag == PickFlag::Unmarked, "○")
                    .clicked()
                {
                    self.doc.pick_flag = PickFlag::Unmarked;
                    self.mark_dirty_and_push_history(None);
                }
                if ui
                    .selectable_label(self.doc.pick_flag == PickFlag::Rejected, "✕ Reject")
                    .clicked()
                {
                    self.doc.pick_flag = PickFlag::Rejected;
                    self.mark_dirty_and_push_history(None);
                }
            });
            ui.horizontal(|ui| {
                ui.label("Stars:");
                for r in 0..=5u8 {
                    let lbl = if r == 0 {
                        "0".to_string()
                    } else {
                        format!("{r}★")
                    };
                    if ui.selectable_label(self.doc.rating == r, lbl).clicked() {
                        self.doc.rating = r;
                        self.mark_dirty_and_push_history(None);
                    }
                }
            });

            ui.separator();
            if ui.button("Reset All Develop").clicked() {
                self.doc.develop = DevelopParams::default();
                self.doc.crop = CropParams::default();
                self.doc.tone_mapper = self.settings.default_tone_mapper;
                self.mark_dirty_and_push_history(None);
            }

            let hdr_wb = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_wb"),
                self.ui_state.wb_open,
            )
            .show_header(ui, |ui| ui.strong("White Balance"));
            if hdr_wb.is_open() != self.ui_state.wb_open {
                self.ui_state.wb_open = hdr_wb.is_open();
                self.ui_state_dirty = true;
            }
            hdr_wb.body(|ui| {
                self.slider_f32(ui, "Temp (K)", "wb_temp", 2000.0..=12000.0, 5500.0, |d| {
                    &mut d.white_balance.temperature
                });
                self.slider_f32(ui, "Tint", "wb_tint", -150.0..=150.0, 0.0, |d| {
                    &mut d.white_balance.tint
                });
            });

            let hdr_light = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_light"),
                self.ui_state.light_open,
            )
            .show_header(ui, |ui| ui.strong("Light"));
            if hdr_light.is_open() != self.ui_state.light_open {
                self.ui_state.light_open = hdr_light.is_open();
                self.ui_state_dirty = true;
            }
            hdr_light.body(|ui| {
                self.slider_f32(ui, "Exposure (EV)", "exposure", -5.0..=5.0, 0.0, |d| {
                    &mut d.exposure
                });
                self.slider_f32(ui, "Contrast", "contrast", -100.0..=100.0, 0.0, |d| {
                    &mut d.contrast
                });
                self.slider_f32(ui, "Highlights", "highlights", -100.0..=100.0, 0.0, |d| {
                    &mut d.highlights
                });
                self.slider_f32(ui, "Shadows", "shadows", -100.0..=100.0, 0.0, |d| {
                    &mut d.shadows
                });
                self.slider_f32(ui, "Whites", "whites", -100.0..=100.0, 0.0, |d| {
                    &mut d.whites
                });
                self.slider_f32(ui, "Blacks", "blacks", -100.0..=100.0, 0.0, |d| {
                    &mut d.blacks
                });
            });

            let hdr_color = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_color"),
                self.ui_state.color_open,
            )
            .show_header(ui, |ui| ui.strong("Color & Tone Mapping"));
            if hdr_color.is_open() != self.ui_state.color_open {
                self.ui_state.color_open = hdr_color.is_open();
                self.ui_state_dirty = true;
            }
            hdr_color.body(|ui| {
                self.slider_f32(ui, "Saturation", "saturation", -100.0..=100.0, 0.0, |d| {
                    &mut d.saturation
                });
                self.slider_f32(ui, "Vibrance", "vibrance", -100.0..=100.0, 0.0, |d| {
                    &mut d.vibrance
                });

                ui.horizontal(|ui| {
                    ui.label("Tone Mapper:");
                    let prev = self.doc.tone_mapper;
                    egui::ComboBox::from_id_salt("tone_mapper_combo")
                        .selected_text(format!("{:?}", self.doc.tone_mapper))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.doc.tone_mapper, ToneMapperChoice::AgX, "AgX");
                            ui.selectable_value(
                                &mut self.doc.tone_mapper,
                                ToneMapperChoice::Sigmoid,
                                "Sigmoid",
                            );
                            ui.selectable_value(
                                &mut self.doc.tone_mapper,
                                ToneMapperChoice::Neutral,
                                "Neutral",
                            );
                        });
                    if self.doc.tone_mapper != prev {
                        self.mark_dirty_and_push_history(None);
                    }
                });

                ui.horizontal(|ui| {
                    ui.label("Working Space:");
                    let prev_ws = self.settings.working_space;
                    egui::ComboBox::from_id_salt("working_space_combo")
                        .selected_text(format!("{:?}", self.settings.working_space))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.settings.working_space,
                                WorkingColorSpace::LinearRec2020,
                                "Linear Rec.2020",
                            );
                            ui.selectable_value(
                                &mut self.settings.working_space,
                                WorkingColorSpace::ACEScg,
                                "ACEScg",
                            );
                        });
                    if self.settings.working_space != prev_ws {
                        if let Some(loaded) = &mut self.loaded {
                            loaded.dirty_gpu = true;
                        }
                        let _ = save_settings(&self.app_paths, &self.settings);
                    }
                });
            });

            let hdr_crop = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_crop"),
                self.ui_state.crop_open,
            )
            .show_header(ui, |ui| ui.strong("Crop & Straighten"));
            if hdr_crop.is_open() != self.ui_state.crop_open {
                self.ui_state.crop_open = hdr_crop.is_open();
                self.ui_state_dirty = true;
            }
            hdr_crop.body(|ui| {
                let mut rot = self.doc.crop.rotation_degrees;
                let resp = ui.add(
                    egui::Slider::new(&mut rot, -45.0..=45.0)
                        .text("Straighten °")
                        .step_by(0.1),
                );
                if resp.changed() {
                    self.doc.crop.rotation_degrees = rot;
                    self.mark_dirty_and_push_history(Some("rotation"));
                }
                if resp.drag_stopped() {
                    self.end_drag_if_any();
                }

                let mut region = self.doc.crop.region.clone().unwrap_or_default();
                let mut crop_changed = false;
                let mut crop_stopped = false;
                for (label, val, range) in [
                    ("Crop Left", &mut region.x, 0.0..=0.8),
                    ("Crop Top", &mut region.y, 0.0..=0.8),
                    ("Crop Width", &mut region.width, 0.1..=1.0),
                    ("Crop Height", &mut region.height, 0.1..=1.0),
                ] {
                    let r = ui.add(egui::Slider::new(val, range).text(label));
                    if r.changed() {
                        crop_changed = true;
                    }
                    if r.drag_stopped() {
                        crop_stopped = true;
                    }
                }
                if crop_changed {
                    region.width = region.width.min(1.0 - region.x).max(0.05);
                    region.height = region.height.min(1.0 - region.y).max(0.05);
                    self.doc.crop.region = Some(region);
                    self.mark_dirty_and_push_history(Some("crop"));
                }
                if crop_stopped {
                    self.end_drag_if_any();
                }
                if ui.button("Reset Crop").clicked() {
                    self.doc.crop = CropParams::default();
                    self.mark_dirty_and_push_history(None);
                }
            });
        });
    }

    fn slider_f32(
        &mut self,
        ui: &mut egui::Ui,
        label: &str,
        group: &str,
        range: std::ops::RangeInclusive<f32>,
        default_val: f32,
        accessor: impl Fn(&mut DevelopParams) -> &mut f32,
    ) {
        let mut val = *accessor(&mut self.doc.develop);
        let resp = ui.add(egui::Slider::new(&mut val, range).text(label));
        if resp.double_clicked() {
            val = default_val;
            *accessor(&mut self.doc.develop) = val;
            self.mark_dirty_and_push_history(None);
        } else if resp.changed() {
            *accessor(&mut self.doc.develop) = val;
            self.mark_dirty_and_push_history(Some(group));
        }
        if resp.drag_stopped() {
            self.end_drag_if_any();
        }
    }

    fn render_viewport(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(avail, Sense::click_and_drag());

        if self.is_loading {
            ui.painter().text(
                avail.center(),
                egui::Align2::CENTER_CENTER,
                "Decoding & demosaicing RAW...",
                egui::FontId::proportional(16.0),
                Color32::LIGHT_GRAY,
            );
            return;
        }

        let Some(loaded) = &self.loaded else {
            ui.painter().text(
                avail.center() - Vec2::new(0.0, 14.0),
                egui::Align2::CENTER_CENTER,
                "Open a RAW / image file, folder, or click 'Demo HDR' to start",
                egui::FontId::proportional(16.0),
                Color32::from_gray(180),
            );
            return;
        };

        let Some(tex_id) = loaded.egui_tex_id else {
            ui.painter().text(
                avail.center(),
                egui::Align2::CENTER_CENTER,
                "wgpu renderer unavailable",
                egui::FontId::proportional(16.0),
                Color32::LIGHT_RED,
            );
            return;
        };

        // Zoom & Pan interactions
        if response.double_clicked() {
            self.ui_state.fit_to_screen = !self.ui_state.fit_to_screen;
            if !self.ui_state.fit_to_screen {
                self.ui_state.zoom = 1.0;
            }
            self.pan = Vec2::ZERO;
            self.ui_state_dirty = true;
        }

        if response.hovered() {
            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll_y.abs() > 0.1 {
                if self.ui_state.fit_to_screen {
                    let fit_z = compute_fit_zoom(avail.size(), loaded.proxy_w, loaded.proxy_h);
                    self.ui_state.zoom = fit_z;
                    self.ui_state.fit_to_screen = false;
                }
                let factor = (1.0 + scroll_y * 0.0025).clamp(0.5, 2.0);
                self.ui_state.zoom = (self.ui_state.zoom * factor).clamp(0.05, 8.0);
                self.ui_state_dirty = true;
            }
        }

        if response.dragged_by(egui::PointerButton::Primary) {
            // In split mode, check if user is dragging near the divider line
            let split_x = avail.left() + avail.width() * self.ui_state.split_pos;
            let pointer_near_split = self.ui_state.view_mode == ViewMode::SplitCompare
                && response
                    .interact_pointer_pos()
                    .is_some_and(|p| (p.x - split_x).abs() < 18.0);

            if pointer_near_split {
                if let Some(pos) = response.interact_pointer_pos() {
                    self.ui_state.split_pos =
                        ((pos.x - avail.left()) / avail.width().max(1.0)).clamp(0.05, 0.95);
                    self.ui_state_dirty = true;
                }
            } else {
                self.pan += response.drag_delta();
            }
        }

        let effective_zoom = if self.ui_state.fit_to_screen {
            compute_fit_zoom(avail.size(), loaded.proxy_w, loaded.proxy_h)
        } else {
            self.ui_state.zoom
        };

        let img_size = Vec2::new(
            loaded.proxy_w as f32 * effective_zoom,
            loaded.proxy_h as f32 * effective_zoom,
        );
        let center = avail.center() + self.pan;
        let img_rect = Rect::from_center_size(center, img_size);

        let painter = ui.painter_at(avail);

        match self.ui_state.view_mode {
            ViewMode::Develop => {
                painter.image(
                    tex_id,
                    img_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            ViewMode::SplitCompare => {
                let split_x = avail.left() + avail.width() * self.ui_state.split_pos;
                if let Some(before_id) = loaded.egui_before_tex_id {
                    let left_clip = Rect::from_min_max(avail.min, Pos2::new(split_x, avail.max.y));
                    ui.painter().with_clip_rect(left_clip).image(
                        before_id,
                        img_rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }
                let right_clip = Rect::from_min_max(Pos2::new(split_x, avail.min.y), avail.max);
                ui.painter().with_clip_rect(right_clip).image(
                    tex_id,
                    img_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );

                painter.line_segment(
                    [Pos2::new(split_x, avail.top()), Pos2::new(split_x, avail.bottom())],
                    Stroke::new(2.0, Color32::from_rgba_unmultiplied(240, 240, 240, 200)),
                );
                painter.text(
                    Pos2::new(avail.left() + 12.0, avail.top() + 12.0),
                    egui::Align2::LEFT_TOP,
                    "BEFORE",
                    egui::FontId::proportional(12.0),
                    Color32::WHITE,
                );
                painter.text(
                    Pos2::new(avail.right() - 12.0, avail.top() + 12.0),
                    egui::Align2::RIGHT_TOP,
                    "AFTER",
                    egui::FontId::proportional(12.0),
                    Color32::WHITE,
                );
            }
        }
    }

    fn render_filmstrip(&mut self, ui: &mut egui::Ui) {
        let vis = self.visible_filmstrip_indices();
        if vis.is_empty() {
            ui.centered_and_justified(|ui| {
                ui.label(
                    RichText::new("Filmstrip empty — open a folder or adjust filter")
                        .weak()
                        .size(12.0),
                );
            });
            return;
        }

        let mut clicked_idx: Option<usize> = None;
        egui::ScrollArea::horizontal().show(ui, |ui| {
            ui.horizontal(|ui| {
                for idx in vis {
                    let item = &self.filmstrip[idx];
                    let selected = self.selected_idx == Some(idx);

                    let badge = match item.pick_flag {
                        PickFlag::Picked => "✓",
                        PickFlag::Rejected => "✕",
                        PickFlag::Unmarked => "○",
                    };
                    let stars = if item.rating > 0 {
                        format!(" {}★", item.rating)
                    } else {
                        String::new()
                    };
                    let edit_dot = if item.has_edits { " ●" } else { "" };

                    let text = format!("{badge} {}{stars}{edit_dot}", item.filename);
                    let fill = if selected {
                        Color32::from_rgb(60, 95, 140)
                    } else {
                        Color32::from_rgb(38, 38, 38)
                    };
                    let resp = ui.add(
                        egui::Button::new(RichText::new(text).size(12.0))
                            .fill(fill)
                            .min_size(Vec2::new(130.0, 56.0)),
                    );
                    if resp.clicked() {
                        clicked_idx = Some(idx);
                    }
                }
            });
        });

        if let Some(idx) = clicked_idx {
            self.select_index(idx);
        }
    }

    fn render_splash_overlay(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let elapsed = self.splash_started_at.elapsed();
        ctx.request_repaint_after(Duration::from_millis(16));

        let progress = (elapsed.as_secs_f32() / SPLASH_MIN_DURATION.as_secs_f32()).clamp(0.0, 1.0);
        let stage = if progress < 0.35 {
            "Initializing wgpu compute pipeline..."
        } else if progress < 0.72 {
            "Preparing scene-referred color & tile engine..."
        } else if self.is_loading {
            "Decoding initial RAW proxy..."
        } else {
            "Ready — launching darkroom workspace"
        };

        let dismiss_key = ctx.input(|i| {
            i.key_pressed(egui::Key::Space)
                || i.key_pressed(egui::Key::Enter)
                || i.key_pressed(egui::Key::Escape)
                || i.pointer.any_pressed()
        });
        if dismiss_key {
            self.show_splash = false;
            return;
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(Color32::from_rgb(0x12, 0x14, 0x1B)))
            .show(ui, |ui| {
                let avail = ui.available_rect_before_wrap();
                let center = avail.center();

                // Subtle warm-amber ambient glow behind splash card
                ui.painter().circle_filled(
                    center - Vec2::new(0.0, 42.0),
                    155.0,
                    Color32::from_rgba_unmultiplied(245, 158, 11, 20),
                );

                let card_rect = Rect::from_center_size(center, Vec2::new(470.0, 345.0));
                ui.painter().rect_filled(
                    card_rect,
                    CornerRadius::same(18),
                    Color32::from_rgb(0x1B, 0x1E, 0x28),
                );
                ui.painter().rect_stroke(
                    card_rect,
                    CornerRadius::same(18),
                    Stroke::new(1.2, Color32::from_rgb(0x33, 0x3A, 0x4C)),
                    egui::StrokeKind::Inside,
                );

                ui.scope_builder(egui::UiBuilder::new().max_rect(card_rect.shrink(26.0)), |ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space(4.0);
                        if let Some(tex) = &self.splash_logo {
                            ui.image((tex.id(), Vec2::splat(104.0)));
                        }
                        ui.add_space(12.0);
                        ui.label(
                            RichText::new("BrightRoom")
                                .size(30.0)
                                .strong()
                                .color(Color32::from_rgb(244, 244, 248)),
                        );
                        ui.label(
                            RichText::new("Scene-Referred GPU RAW Photo Editor")
                                .size(13.5)
                                .color(Color32::from_rgb(160, 168, 184)),
                        );
                        ui.add_space(14.0);
                        ui.label(
                            RichText::new(format!("GPU: {}", self.gpu_summary))
                                .size(11.5)
                                .color(Color32::from_rgb(251, 191, 36)),
                        );
                        ui.add_space(18.0);
                        let bar = egui::ProgressBar::new(if self.is_loading {
                            progress.min(0.88)
                        } else {
                            progress
                        })
                        .desired_width(360.0)
                        .fill(Color32::from_rgb(245, 158, 11));
                        ui.add(bar);
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new(stage)
                                .size(12.0)
                                .color(Color32::from_rgb(156, 163, 175)),
                        );
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new("Click or press Space to continue immediately")
                                .size(11.0)
                                .color(Color32::from_rgb(107, 114, 128)),
                        );
                    });
                });
            });
    }
}

impl BrightRoomApp {
    fn poll_ipc_commands(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.ipc_rx else {
            return;
        };
        let cmds: Vec<IpcCommand> = rx.try_iter().collect();
        for cmd in cmds {
            match cmd {
                IpcCommand::Focus => {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
                    ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
                }
                IpcCommand::OpenPaths(paths) => {
                    self.show_splash = false;
                    if paths.len() == 1 {
                        let p = &paths[0];
                        if p.is_dir() {
                            self.open_folder(p, None);
                        } else if p.is_file() {
                            if let Some(parent) = p.parent() {
                                self.open_folder(parent, Some(p));
                            }
                        }
                    } else if !paths.is_empty() {
                        let files: Vec<PathBuf> = paths
                            .into_iter()
                            .filter(|p| p.is_file() && is_supported_image(p))
                            .collect();
                        if !files.is_empty() {
                            self.open_file_list(files, None);
                        }
                    }
                    ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
                    ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
                }
            }
        }
    }
}

impl eframe::App for BrightRoomApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_ipc_commands(&ctx);
        self.poll_decode_responses();

        if self.show_splash {
            if self.splash_started_at.elapsed() < SPLASH_MIN_DURATION || self.is_loading {
                self.render_splash_overlay(ui);
                if self.show_splash {
                    return;
                }
            } else {
                self.show_splash = false;
            }
        }

        self.handle_shortcuts(&ctx);
        self.run_gpu_if_dirty();

        egui::Panel::top("top_bar")
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(0x18, 0x18, 0x18))
                    .inner_margin(egui::Margin::symmetric(10, 6)),
            )
            .show(ui, |ui| {
                self.render_top_bar(ui, &ctx);
            });

        if self.ui_state.show_left_drawer {
            let resp = egui::Panel::left("left_drawer")
                .resizable(true)
                .default_size(self.ui_state.left_drawer_width)
                .min_size(170.0)
                .max_size(340.0)
                .frame(
                    egui::Frame::new()
                        .fill(Color32::from_rgb(0x1E, 0x1E, 0x1E))
                        .inner_margin(egui::Margin::symmetric(10, 8)),
                )
                .show(ui, |ui| {
                    self.render_left_drawer(ui);
                });
            let w = resp.response.rect.width().clamp(170.0, 340.0);
            if (w - self.ui_state.left_drawer_width).abs() > 0.5 {
                self.ui_state.left_drawer_width = w;
                self.ui_state_dirty = true;
            }
        }

        if self.ui_state.show_right_inspector {
            let resp = egui::Panel::right("right_inspector")
                .resizable(true)
                .default_size(self.ui_state.right_inspector_width)
                .min_size(240.0)
                .max_size(440.0)
                .frame(
                    egui::Frame::new()
                        .fill(Color32::from_rgb(0x1E, 0x1E, 0x1E))
                        .inner_margin(egui::Margin::symmetric(10, 8)),
                )
                .show(ui, |ui| {
                    self.render_right_inspector(ui);
                });
            let w = resp.response.rect.width().clamp(240.0, 440.0);
            if (w - self.ui_state.right_inspector_width).abs() > 0.5 {
                self.ui_state.right_inspector_width = w;
                self.ui_state_dirty = true;
            }
        }

        if self.ui_state.show_filmstrip {
            let resp = egui::Panel::bottom("bottom_filmstrip")
                .resizable(true)
                .default_size(self.ui_state.filmstrip_height)
                .min_size(72.0)
                .max_size(160.0)
                .frame(
                    egui::Frame::new()
                        .fill(Color32::from_rgb(0x18, 0x18, 0x18))
                        .inner_margin(egui::Margin::symmetric(10, 6)),
                )
                .show(ui, |ui| {
                    self.render_filmstrip(ui);
                });
            let h = resp.response.rect.height().clamp(72.0, 160.0);
            if (h - self.ui_state.filmstrip_height).abs() > 0.5 {
                self.ui_state.filmstrip_height = h;
                self.ui_state_dirty = true;
            }
        }

        let canvas_bg = match self.settings.backdrop {
            BackdropMode::Dark => Color32::from_rgb(0x26, 0x26, 0x26),
            BackdropMode::Neutral18Gray => Color32::from_rgb(0x77, 0x77, 0x77),
            BackdropMode::Light => Color32::from_rgb(0xD8, 0xD8, 0xD8),
        };
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(canvas_bg))
            .show(ui, |ui| {
                self.render_viewport(ui);
            });

        let closing = ctx.input(|i| i.viewport().close_requested());
        self.sync_ui_state(&ctx, closing);

        if let Some(toast) = &self.toast {
            if Instant::now() < toast.expires_at {
                egui::Area::new(egui::Id::unique("brightroom_toast"))
                    .anchor(egui::Align2::CENTER_TOP, Vec2::new(0.0, 48.0))
                    .show(&ctx, |ui| {
                        let bg = if toast.is_error {
                            Color32::from_rgb(130, 30, 30)
                        } else {
                            Color32::from_rgb(35, 65, 95)
                        };
                        egui::Frame::new()
                            .fill(bg)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(egui::Margin::symmetric(14, 7))
                            .show(ui, |ui| {
                                ui.label(RichText::new(&toast.message).color(Color32::WHITE));
                            });
                    });
            } else {
                self.toast = None;
            }
        }
    }
}

impl BrightRoomApp {
    fn sync_ui_state(&mut self, ctx: &egui::Context, force_save: bool) {
        let mut next = self.ui_state.clone();
        ctx.input(|i| {
            let vp = i.viewport();
            if let Some(maximized) = vp.maximized {
                next.maximized = maximized;
            }
            if !next.maximized {
                if let Some(inner) = vp.inner_rect {
                    if inner.width() >= 300.0 && inner.height() >= 200.0 {
                        next.window_size = [inner.width(), inner.height()];
                    }
                }
                if let Some(outer) = vp.outer_rect {
                    next.window_pos = Some([outer.min.x, outer.min.y]);
                }
            }
        });

        if next != self.ui_state {
            self.ui_state = next;
            self.ui_state_dirty = true;
        }
        if force_save || (self.ui_state_dirty && self.last_ui_save.elapsed() > Duration::from_secs(1)) {
            let _ = save_ui_state(&self.app_paths, &self.ui_state);
            self.ui_state_dirty = false;
            self.last_ui_save = Instant::now();
        }
    }
}

impl Drop for BrightRoomApp {
    fn drop(&mut self) {
        let _ = save_ui_state(&self.app_paths, &self.ui_state);
        let _ = self.decode_tx.send(DecodeRequest::Shutdown);
        self.free_loaded_egui_textures();
    }
}

fn load_splash_logo(ctx: &egui::Context) -> Option<TextureHandle> {
    let icon = eframe::icon_data::from_png_bytes(APP_ICON_512).ok()?;
    let color_img = egui::ColorImage::from_rgba_unmultiplied(
        [icon.width as usize, icon.height as usize],
        &icon.rgba,
    );
    Some(ctx.load_texture("brightroom_splash_logo", color_img, egui::TextureOptions::LINEAR))
}

fn empty_doc(path: PathBuf) -> EditDocument {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("demo")
        .to_string();
    EditDocument::new(
        path,
        SourceId {
            filename: name,
            file_size: 0,
            partial_hash: [0; 16],
        },
    )
}

fn compute_fit_zoom(avail: Vec2, img_w: u32, img_h: u32) -> f32 {
    if img_w == 0 || img_h == 0 {
        return 1.0;
    }
    let zx = (avail.x - 24.0).max(32.0) / img_w as f32;
    let zy = (avail.y - 24.0).max(32.0) / img_h as f32;
    zx.min(zy).min(2.0)
}

fn apply_darkroom_theme(ctx: &egui::Context, backdrop: BackdropMode) {
    let mut visuals = match backdrop {
        BackdropMode::Light => egui::Visuals::light(),
        BackdropMode::Dark | BackdropMode::Neutral18Gray => egui::Visuals::dark(),
    };
    if backdrop != BackdropMode::Light {
        visuals.panel_fill = Color32::from_rgb(0x1E, 0x1E, 0x1E);
        visuals.window_fill = Color32::from_rgb(0x1E, 0x1E, 0x1E);
        visuals.extreme_bg_color = Color32::from_rgb(0x14, 0x14, 0x14);
    }
    ctx.set_visuals(visuals);
}

fn draw_histogram(ui: &mut egui::Ui, bins: &HistogramBins) {
    let desired = Vec2::new(ui.available_width(), 88.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(20, 20, 20));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, Color32::from_gray(55)),
        egui::StrokeKind::Inside,
    );

    // Ignore extreme clipping bins 0 and 255 for vertical normalization so histogram remains legible
    let max_val = (1..255)
        .flat_map(|i| [bins.red[i], bins.green[i], bins.blue[i], bins.luma[i]])
        .max()
        .unwrap_or(1)
        .max(1) as f32;

    let draw_channel = |counts: &[u32; 256], color: Color32| {
        let mut points = Vec::with_capacity(256);
        for (i, &c) in counts.iter().enumerate() {
            let x = rect.left() + (i as f32 / 255.0) * rect.width();
            let norm = (c as f32 / max_val).min(1.0);
            let y = rect.bottom() - norm * (rect.height() - 6.0) - 2.0;
            points.push(Pos2::new(x, y));
        }
        painter.add(egui::Shape::line(points, Stroke::new(1.2, color)));
    };

    draw_channel(&bins.luma, Color32::from_rgba_unmultiplied(210, 210, 210, 140));
    draw_channel(&bins.red, Color32::from_rgba_unmultiplied(235, 80, 80, 190));
    draw_channel(&bins.green, Color32::from_rgba_unmultiplied(80, 215, 110, 190));
    draw_channel(&bins.blue, Color32::from_rgba_unmultiplied(85, 150, 245, 190));
}

fn builtin_presets() -> Vec<(&'static str, DevelopParams)> {
    vec![
        ("Neutral Default", DevelopParams::default()),
        (
            "AgX Punchy Contrast",
            DevelopParams {
                contrast: 25.0,
                highlights: -20.0,
                shadows: 15.0,
                vibrance: 18.0,
                ..Default::default()
            },
        ),
        (
            "Warm Golden Hour",
            DevelopParams {
                white_balance: brightroom_core::WhiteBalance {
                    temperature: 6600.0,
                    tint: 8.0,
                },
                exposure: 0.25,
                highlights: -25.0,
                shadows: 20.0,
                vibrance: 22.0,
                ..Default::default()
            },
        ),
        (
            "Moody Low-Key",
            DevelopParams {
                exposure: -0.4,
                contrast: 30.0,
                highlights: -35.0,
                blacks: -25.0,
                saturation: -15.0,
                ..Default::default()
            },
        ),
        (
            "Monochrome Classic",
            DevelopParams {
                contrast: 35.0,
                highlights: -15.0,
                shadows: 10.0,
                saturation: -100.0,
                ..Default::default()
            },
        ),
    ]
}

#[allow(dead_code)]
fn _keep_unused_imports_clean(_: ColorLabel, _: HashSet<u8>) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_and_uniforms_are_valid() {
        for (_name, params) in builtin_presets() {
            let u = DevelopUniforms::from_params(
                &params,
                &CropParams::default(),
                ToneMapperChoice::AgX,
                WorkingColorSpace::LinearRec2020,
                1920,
                1080,
            );
            assert!(u.exposure_mul.is_finite() && u.exposure_mul > 0.0);
        }
    }

    #[test]
    fn fit_zoom_scales_proportionally() {
        let z = compute_fit_zoom(Vec2::new(1024.0, 524.0), 2000, 1000);
        assert!((z - 0.5).abs() < 0.01);
    }

    #[test]
    fn embedded_splash_icon_decodes() {
        let icon = eframe::icon_data::from_png_bytes(APP_ICON_512).expect("valid 512px PNG");
        assert_eq!(icon.width, 512);
        assert_eq!(icon.height, 512);
    }
}
