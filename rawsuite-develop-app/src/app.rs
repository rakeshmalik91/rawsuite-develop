use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::single_instance::{IpcCommand, SingleInstanceGuard};
use rawsuite_develop_core::{
    AppSettings, BackdropMode, ColorLabel, CropParams, DevelopParams, EditDocument, HistoryStack,
    PickFlag, Snapshot, SourceId, ToneMapperChoice, UiFilmstripFilter, UiState, UiViewMode,
    WorkingColorSpace, default_tone_curve, eval_tone_curve,
};
use rawsuite_develop_gpu::{
    DevelopUniforms, GpuContext, HistogramBins, HistogramCompute, ProxyPipeline, TiledPipeline,
    create_output_texture, upload_xyz_rgba16f,
};
use rawsuite_develop_io::{
    AppPaths, ExportFormat, RawDecoder, RawImage, RawlerDecoder, StubDecoder, compute_source_id,
    decode_thumbnail_rgba, export_image, find_xmp_for_image, is_supported_image,
    load_edit_document, load_settings, load_rawsuite_pick_culling_map, read_xmp_sidecar,
    save_edit_document, save_settings, save_ui_state, write_xmp_sidecar, xmp_sidecar_path_for,
    XmpSidecar,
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

const APP_ICON_512: &[u8] = include_bytes!("../resources/icons/rawsuite-develop-512.png");
const SPLASH_MIN_DURATION: Duration = Duration::from_millis(1250);

type FilmstripFilter = UiFilmstripFilter;
type ViewMode = UiViewMode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CropDragKind {
    Move,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
    Top,
    Bottom,
    Left,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportStatus {
    None,
    Exported,
    Stale,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportFormatKind {
    Jpeg,
    Png,
    Tiff16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportTargetDirMode {
    SourceFolder,
    Subfolder,
    SpecificFolder,
}

struct ExportDialogState {
    format_kind: ExportFormatKind,
    jpeg_quality: u8,
    target_mode: ExportTargetDirMode,
    subfolder_template: String,
    specific_dir: String,
    filename_template: String,
}

impl Default for ExportDialogState {
    fn default() -> Self {
        Self {
            format_kind: ExportFormatKind::Jpeg,
            jpeg_quality: 92,
            target_mode: ExportTargetDirMode::Subfolder,
            subfolder_template: "Exports".to_string(),
            specific_dir: String::new(),
            filename_template: "{name}_develop".to_string(),
        }
    }
}

struct ExportResult {
    source_path: PathBuf,
    out_path: PathBuf,
    width: u32,
    height: u32,
    elapsed_ms: f32,
    error: Option<String>,
    exported_at: chrono::DateTime<Utc>,
}

#[derive(Debug, Clone)]
struct FilmstripItem {
    path: PathBuf,
    filename: String,
    rating: u8,
    pick_flag: PickFlag,
    has_edits: bool,
    export_status: ExportStatus,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SettingsTab {
    General,
    Develop,
    Performance,
}

enum FolderMsg {
    Opened {
        gen_id: u64,
        folder: PathBuf,
        preferred_file: Option<PathBuf>,
        items: Vec<FilmstripItem>,
    },
    Failed {
        gen_id: u64,
        folder: PathBuf,
        error: String,
    },
    Refreshed {
        folder: PathBuf,
        items: Vec<FilmstripItem>,
    },
}

struct FolderTab {
    #[allow(dead_code)]
    id: u64,
    title: String,
    folder: Option<PathBuf>,
    filmstrip: Vec<FilmstripItem>,
    selected_idx: Option<usize>,
    is_scanning: bool,
    scanning_folder_name: Option<String>,
    scan_gen: u64,
}

impl FolderTab {
    fn new(id: u64, folder: Option<PathBuf>) -> Self {
        let title = folder
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("Workspace")
            .to_string();
        Self {
            id,
            title,
            folder,
            filmstrip: Vec::new(),
            selected_idx: None,
            is_scanning: false,
            scanning_folder_name: None,
            scan_gen: 0,
        }
    }
}

fn build_filmstrip_items(folder: Option<&Path>, paths: Vec<PathBuf>) -> Vec<FilmstripItem> {
    let sc_map = folder
        .map(load_rawsuite_pick_culling_map)
        .unwrap_or_default();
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
        // Reuse RawSuite: Pick culling data (read-only) for filtering
        if let Some((sc_flag, sc_rating)) = sc_map.get(&filename) {
            rating = rating.max(*sc_rating);
            if *sc_flag != PickFlag::Unmarked {
                pick_flag = *sc_flag;
            }
        }
        let mut has_edits = rawsuite_develop_io::edit_document_path_for(&path).exists();
        let mut export_status = ExportStatus::None;
        if let Ok(Some(doc)) = load_edit_document(&path) {
            has_edits = true;
            rating = doc.rating.max(rating);
            if doc.pick_flag != PickFlag::Unmarked {
                pick_flag = doc.pick_flag;
            }
            if let Some(exp) = doc.last_exported_at {
                export_status = if exp >= doc.modified_at {
                    ExportStatus::Exported
                } else {
                    ExportStatus::Stale
                };
            }
        }
        items.push(FilmstripItem {
            path,
            filename,
            rating,
            pick_flag,
            has_edits,
            export_status,
        });
    }
    items
}

pub struct RawSuiteDevelopApp {
    gpu_ctx: Option<GpuContext>,
    proxy_pipeline: Option<ProxyPipeline>,
    hist_compute: Option<HistogramCompute>,
    wgpu_renderer: Option<Arc<eframe::egui::mutex::RwLock<egui_wgpu::Renderer>>>,

    app_paths: AppPaths,
    settings: AppSettings,
    ui_state: UiState,
    ui_state_dirty: bool,
    last_ui_save: Instant,

    // Folder & filmstrip (active tab + multi-tab list)
    tabs: Vec<FolderTab>,
    active_tab_idx: usize,
    next_tab_id: u64,
    current_folder: Option<PathBuf>,
    filmstrip: Vec<FilmstripItem>,
    selected_idx: Option<usize>,

    // Active image & edit state
    loaded: Option<LoadedImageState>,
    doc: EditDocument,
    doc_dirty: bool,
    history: HistoryStack,
    history_cache: HashMap<PathBuf, HistoryStack>,
    clipboard_develop: Option<DevelopParams>,
    active_drag_group: Option<String>,
    snapshot_name_buf: String,

    // Viewport interaction state (non-persisted transient pan)
    pan: Vec2,
    dragging_split: bool,
    crop_mode: bool,
    crop_drag: Option<CropDragKind>,
    crop_drag_aspect: Option<f32>,
    active_curve_point: Option<usize>,

    // Background worker & cache
    decode_tx: Sender<DecodeRequest>,
    decode_rx: Receiver<DecodeResponse>,
    generation: Arc<AtomicU64>,
    active_cancel: Option<Arc<AtomicBool>>,
    proxy_cache: LruCache<PathBuf, CachedProxy>,
    is_loading: bool,
    decode_started_at: Instant,
    last_decode_ms: Option<f32>,
    last_gpu_ms: Option<f32>,

    // Export worker
    export_tx: Sender<ExportResult>,
    export_rx: Receiver<ExportResult>,
    is_exporting: bool,
    export_started_at: Instant,

    // Filmstrip thumbnails
    thumb_tx: Sender<(u64, PathBuf)>,
    thumb_rx: Receiver<(u64, PathBuf, Result<(u32, u32, Vec<u8>), String>)>,
    thumb_generation: Arc<AtomicU64>,
    thumb_textures: HashMap<PathBuf, Option<TextureHandle>>,
    scroll_filmstrip_to_selected: bool,

    // Async folder scan & watch
    egui_ctx: egui::Context,
    folder_tx: Sender<FolderMsg>,
    folder_rx: Receiver<FolderMsg>,
    folder_scan_gen: u64,
    is_folder_scanning: bool,
    scanning_folder_name: Option<String>,
    folder_watch_in_flight: bool,
    last_folder_watch: Instant,
    pending_startup: Option<Option<PathBuf>>,
    splash_painted_once: bool,

    show_splash: bool,
    show_help_modal: bool,
    show_about_modal: bool,
    show_settings_modal: bool,
    show_export_modal: bool,
    export_dialog: ExportDialogState,
    settings_tab: SettingsTab,
    dir_tree_cache: HashMap<PathBuf, (Vec<PathBuf>, usize)>,
    scroll_folder_tree_to_active: bool,
    splash_started_at: Instant,
    splash_logo: Option<TextureHandle>,
    gpu_summary: String,

    _instance_guard: Option<SingleInstanceGuard>,
    ipc_rx: Option<Receiver<IpcCommand>>,

    toast: Option<Toast>,
}

impl RawSuiteDevelopApp {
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

        let (gpu_ctx, wgpu_renderer, gpu_summary) =
            if let Some(rs) = &cc.wgpu_render_state {
                let ctx = GpuContext::from_parts(
                    rs.device.clone(),
                    rs.queue.clone(),
                    rs.adapter.get_info(),
                );
                let summary = ctx.summary();
                (Some(ctx), Some(Arc::clone(&rs.renderer)), summary)
            } else {
                (None, None, "Software / Default GPU".to_string())
            };

        let (decode_tx, worker_rx) = unbounded::<DecodeRequest>();
        let (worker_tx, decode_rx) = unbounded::<DecodeResponse>();
        let (export_tx, export_rx) = unbounded::<ExportResult>();
        let egui_ctx = cc.egui_ctx.clone();

        std::thread::Builder::new()
            .name("rawsuite-develop-decode".into())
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

        let (thumb_tx, thumb_worker_rx) = unbounded::<(u64, PathBuf)>();
        let (thumb_worker_tx, thumb_rx) =
            unbounded::<(u64, PathBuf, Result<(u32, u32, Vec<u8>), String>)>();
        let thumb_generation = Arc::new(AtomicU64::new(1));
        let thumb_gen_worker = Arc::clone(&thumb_generation);
        let thumb_egui_ctx = cc.egui_ctx.clone();

        std::thread::Builder::new()
            .name("rawsuite-develop-thumb".into())
            .spawn(move || {
                while let Ok((req_gen, path)) = thumb_worker_rx.recv() {
                    if req_gen != thumb_gen_worker.load(Ordering::SeqCst) {
                        continue;
                    }
                    let res = decode_thumbnail_rgba(&path, 192).map_err(|e| e.to_string());
                    if req_gen != thumb_gen_worker.load(Ordering::SeqCst) {
                        continue;
                    }
                    let _ = thumb_worker_tx.send((req_gen, path, res));
                    thumb_egui_ctx.request_repaint();
                }
            })
            .expect("spawn thumb worker");

        let (folder_tx, folder_rx) = unbounded::<FolderMsg>();

        let dummy_doc = empty_doc(PathBuf::from("synthetic-demo.arw"));
        let app = Self {
            gpu_ctx,
            proxy_pipeline: None,
            hist_compute: None,
            wgpu_renderer,
            app_paths,
            settings,
            ui_state,
            ui_state_dirty: false,
            last_ui_save: Instant::now(),
            tabs: vec![FolderTab::new(1, None)],
            active_tab_idx: 0,
            next_tab_id: 2,
            current_folder: None,
            filmstrip: Vec::new(),
            selected_idx: None,
            loaded: None,
            history: HistoryStack::new(dummy_doc.clone()),
            doc: dummy_doc,
            doc_dirty: false,
            history_cache: HashMap::new(),
            clipboard_develop: None,
            active_drag_group: None,
            snapshot_name_buf: String::new(),
            pan: Vec2::ZERO,
            dragging_split: false,
            crop_mode: false,
            crop_drag: None,
            crop_drag_aspect: None,
            active_curve_point: None,
            decode_tx,
            decode_rx,
            generation: Arc::new(AtomicU64::new(1)),
            active_cancel: None,
            proxy_cache: LruCache::new(NonZeroUsize::new(6).expect("non-zero")),
            is_loading: false,
            decode_started_at: Instant::now(),
            last_decode_ms: None,
            last_gpu_ms: None,
            export_tx,
            export_rx,
            is_exporting: false,
            export_started_at: Instant::now(),
            thumb_tx,
            thumb_rx,
            thumb_generation,
            thumb_textures: HashMap::new(),
            scroll_filmstrip_to_selected: false,
            egui_ctx: cc.egui_ctx.clone(),
            folder_tx,
            folder_rx,
            folder_scan_gen: 0,
            is_folder_scanning: false,
            scanning_folder_name: None,
            folder_watch_in_flight: false,
            last_folder_watch: Instant::now(),
            pending_startup: Some(initial_path),
            splash_painted_once: false,
            show_splash: !skip_splash,
            show_help_modal: false,
            show_about_modal: false,
            show_settings_modal: false,
            show_export_modal: false,
            export_dialog: ExportDialogState::default(),
            settings_tab: SettingsTab::General,
            dir_tree_cache: HashMap::new(),
            scroll_folder_tree_to_active: true,
            splash_started_at: Instant::now(),
            splash_logo,
            gpu_summary,
            _instance_guard: instance_guard,
            ipc_rx,
            toast: None,
        };

        app
    }

    fn run_startup_open(&mut self, initial_path: Option<PathBuf>) {
        self.restore_session();
        if let Some(p) = initial_path {
            if p.is_dir() {
                self.open_folder_tab(&p, None, true);
            } else if p.is_file() {
                if let Some(parent) = p.parent() {
                    self.open_folder_tab(parent, Some(&p), true);
                }
            }
        }
    }

    fn restore_session(&mut self) {
        let saved_folders: Vec<PathBuf> = self
            .ui_state
            .open_folders
            .iter()
            .filter(|p| p.is_dir())
            .cloned()
            .collect();
        let saved_tab_idx = self.ui_state.active_tab_index;
        let saved_tab_files = self.ui_state.tab_active_files.clone();
        let saved_folder = self.ui_state.open_folder.clone();
        let saved_active = self.ui_state.active_file.clone();
        let saved_files = self.ui_state.open_files.clone();
        let was_demo = self.ui_state.was_synthetic_demo;
        let saved_fit = self.ui_state.fit_to_screen;
        let saved_zoom = self.ui_state.zoom;

        if !saved_folders.is_empty() {
            for (i, folder) in saved_folders.iter().enumerate() {
                let canon = folder.canonicalize().unwrap_or_else(|_| folder.clone());
                let pref = saved_tab_files
                    .get(&canon)
                    .or_else(|| saved_tab_files.get(folder))
                    .cloned()
                    .or_else(|| {
                        if Some(folder) == saved_folder.as_ref() {
                            saved_active.clone()
                        } else {
                            None
                        }
                    });
                self.open_folder_tab(folder, pref.as_deref(), i == 0);
            }
            let target = saved_tab_idx.min(self.tabs.len().saturating_sub(1));
            self.activate_tab(target);
        } else if let Some(folder) = saved_folder.filter(|p| p.is_dir()) {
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

    fn save_active_tab_snapshot(&mut self) {
        if self.doc_dirty {
            self.flush_current_doc_to_sidecar(false);
        }
        if let Some(tab) = self.tabs.get_mut(self.active_tab_idx) {
            tab.folder = self.current_folder.clone();
            tab.title = self
                .current_folder
                .as_ref()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("Workspace")
                .to_string();
            tab.filmstrip = std::mem::take(&mut self.filmstrip);
            tab.selected_idx = self.selected_idx;
            tab.is_scanning = self.is_folder_scanning;
            tab.scanning_folder_name = self.scanning_folder_name.take();
            tab.scan_gen = self.folder_scan_gen;
        }
    }

    fn load_tab_into_active(&mut self, idx: usize) {
        self.active_tab_idx = idx;
        self.scroll_folder_tree_to_active = true;
        if let Some(tab) = self.tabs.get_mut(idx) {
            self.current_folder = tab.folder.clone();
            self.filmstrip = std::mem::take(&mut tab.filmstrip);
            self.selected_idx = tab.selected_idx;
            self.is_folder_scanning = tab.is_scanning;
            self.scanning_folder_name = tab.scanning_folder_name.take();
            self.folder_scan_gen = tab.scan_gen;
        }
        self.ui_state.open_folder = self.current_folder.clone();
        self.ui_state.active_tab_index = self.active_tab_idx;
        self.ui_state.open_files = self.filmstrip.iter().map(|it| it.path.clone()).collect();
        self.ui_state_dirty = true;
        if let Some(sel_idx) = self.selected_idx {
            self.select_index(sel_idx);
        } else {
            self.ui_state.active_file = None;
            self.loaded = None;
        }
    }

    fn activate_tab(&mut self, idx: usize) {
        if idx >= self.tabs.len() || idx == self.active_tab_idx {
            return;
        }
        self.save_active_tab_snapshot();
        self.load_tab_into_active(idx);
    }

    fn close_tab(&mut self, idx: usize) {
        if self.tabs.len() <= 1 || idx >= self.tabs.len() {
            return;
        }
        self.save_active_tab_snapshot();
        self.tabs.remove(idx);
        let next_idx = if idx < self.active_tab_idx {
            self.active_tab_idx - 1
        } else {
            self.active_tab_idx.min(self.tabs.len() - 1)
        };
        self.load_tab_into_active(next_idx);
    }

    fn open_folder_tab(&mut self, folder: &Path, preferred_file: Option<&Path>, activate: bool) {
        let canon = folder.canonicalize().unwrap_or_else(|_| folder.to_path_buf());
        // Check active tab first, then inactive tabs
        let active_matches = self
            .current_folder
            .as_ref()
            .is_some_and(|p| p == folder || p.canonicalize().ok() == Some(canon.clone()));
        if active_matches {
            if activate {
                self.open_folder(folder, preferred_file);
            }
            return;
        }
        if let Some(existing_idx) = self.tabs.iter().enumerate().find_map(|(i, t)| {
            if i == self.active_tab_idx {
                return None;
            }
            let matches = t
                .folder
                .as_ref()
                .is_some_and(|p| p == folder || p.canonicalize().ok() == Some(canon.clone()));
            matches.then_some(i)
        }) {
            if activate {
                self.activate_tab(existing_idx);
                if let Some(pref) = preferred_file {
                    self.open_folder(folder, Some(pref));
                }
            }
            return;
        }

        // Reuse empty initial tab if present
        if self.tabs.len() == 1
            && self.current_folder.is_none()
            && self.filmstrip.is_empty()
            && !self.is_folder_scanning
        {
            self.open_folder(folder, preferred_file);
            return;
        }

        let new_id = self.next_tab_id;
        self.next_tab_id += 1;
        let new_tab = FolderTab::new(new_id, Some(folder.to_path_buf()));
        self.save_active_tab_snapshot();
        self.tabs.push(new_tab);
        let new_idx = self.tabs.len() - 1;
        self.load_tab_into_active(new_idx);
        self.open_folder(folder, preferred_file);
        if !activate && self.tabs.len() > 1 {
            // Switch back to previous active tab if requested inactive
            self.activate_tab(0);
        }
    }

    fn show_toast(&mut self, message: impl Into<String>, is_error: bool) {
        self.toast = Some(Toast {
            message: message.into(),
            is_error,
            expires_at: Instant::now() + Duration::from_secs(4),
        });
    }

    fn open_folder(&mut self, folder: &Path, preferred_file: Option<&Path>) {
        self.scroll_folder_tree_to_active = true;
        if !self.is_folder_scanning {
            let same_folder = self.current_folder.as_ref().is_some_and(|cur| {
                cur == folder
                    || cur.canonicalize().ok() == folder.canonicalize().ok()
            });
            if same_folder {
                if let Some(pref) = preferred_file {
                    let pref_canon = pref.canonicalize().ok();
                    if let Some(idx) = self.filmstrip.iter().position(|it| {
                        it.path == pref
                            || (pref_canon.is_some() && it.path.canonicalize().ok() == pref_canon)
                    }) {
                        self.select_index(idx);
                        return;
                    }
                } else if !self.filmstrip.is_empty() {
                    return;
                }
            }
        }

        self.folder_scan_gen = self.folder_scan_gen.wrapping_add(1);
        self.is_folder_scanning = true;
        self.scanning_folder_name = folder
            .file_name()
            .and_then(|n| n.to_str())
            .map(ToString::to_string);
        if let Some(tab) = self.tabs.get_mut(self.active_tab_idx) {
            tab.scan_gen = self.folder_scan_gen;
            tab.is_scanning = true;
        }
        let gen_id = self.folder_scan_gen;
        let folder_buf = folder.to_path_buf();
        let pref = preferred_file.map(Path::to_path_buf);
        let tx = self.folder_tx.clone();
        let ctx = self.egui_ctx.clone();

        std::thread::Builder::new()
            .name("rawsuite-develop-folder-scan".into())
            .spawn(move || {
                let Ok(entries) = std::fs::read_dir(&folder_buf) else {
                    let _ = tx.send(FolderMsg::Failed {
                        gen_id,
                        folder: folder_buf,
                        error: "Cannot read folder".to_string(),
                    });
                    ctx.request_repaint();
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
                let items = build_filmstrip_items(Some(&folder_buf), paths);
                let _ = tx.send(FolderMsg::Opened {
                    gen_id,
                    folder: folder_buf,
                    preferred_file: pref,
                    items,
                });
                ctx.request_repaint();
            })
            .ok();
    }

    fn apply_filmstrip_items(&mut self, items: Vec<FilmstripItem>, preferred_file: Option<&Path>) {
        self.ui_state.open_files = items.iter().map(|it| it.path.clone()).collect();
        self.thumb_generation.fetch_add(1, Ordering::SeqCst);
        let valid_paths: HashSet<PathBuf> = items.iter().map(|it| it.path.clone()).collect();
        self.thumb_textures
            .retain(|p, tex| valid_paths.contains(p) && tex.is_some());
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

    fn poll_folder_updates(&mut self) {
        while let Ok(msg) = self.folder_rx.try_recv() {
            match msg {
                FolderMsg::Opened {
                    gen_id,
                    folder,
                    preferred_file,
                    items,
                } => {
                    if gen_id == self.folder_scan_gen {
                        self.is_folder_scanning = false;
                        self.scanning_folder_name = None;
                        self.current_folder = Some(folder.clone());
                        if let Some(tab) = self.tabs.get_mut(self.active_tab_idx) {
                            tab.is_scanning = false;
                            tab.scanning_folder_name = None;
                            tab.folder = Some(folder.clone());
                            tab.title = folder
                                .file_name()
                                .and_then(|n| n.to_str())
                                .filter(|s| !s.is_empty())
                                .unwrap_or("Workspace")
                                .to_string();
                        }
                        self.ui_state.open_folder = Some(folder);
                        self.ui_state.was_synthetic_demo = false;
                        self.apply_filmstrip_items(items, preferred_file.as_deref());
                        if self.filmstrip.is_empty() {
                            self.show_toast("No supported RAW or raster images found in folder.", false);
                        }
                        self.ui_state_dirty = true;
                        self.last_folder_watch = Instant::now();
                    } else if let Some(tab) = self.tabs.iter_mut().find(|t| t.scan_gen == gen_id) {
                        tab.is_scanning = false;
                        tab.scanning_folder_name = None;
                        tab.folder = Some(folder.clone());
                        tab.title = folder
                            .file_name()
                            .and_then(|n| n.to_str())
                            .filter(|s| !s.is_empty())
                            .unwrap_or("Workspace")
                            .to_string();
                        let sel = preferred_file
                            .as_deref()
                            .and_then(|pref| items.iter().position(|it| it.path == pref))
                            .or_else(|| (!items.is_empty()).then_some(0));
                        tab.filmstrip = items;
                        tab.selected_idx = sel;
                    }
                }
                FolderMsg::Failed {
                    gen_id,
                    folder,
                    error,
                } => {
                    if gen_id == self.folder_scan_gen {
                        self.is_folder_scanning = false;
                        self.scanning_folder_name = None;
                        if let Some(tab) = self.tabs.get_mut(self.active_tab_idx) {
                            tab.is_scanning = false;
                            tab.scanning_folder_name = None;
                        }
                        self.show_toast(format!("{error}: {}", folder.display()), true);
                    } else if let Some(tab) = self.tabs.iter_mut().find(|t| t.scan_gen == gen_id) {
                        tab.is_scanning = false;
                        tab.scanning_folder_name = None;
                    }
                }
                FolderMsg::Refreshed { folder, items } => {
                    self.folder_watch_in_flight = false;
                    if self.current_folder.as_ref() != Some(&folder) {
                        continue;
                    }
                    let old_paths: HashSet<PathBuf> =
                        self.filmstrip.iter().map(|it| it.path.clone()).collect();
                    let new_paths: HashSet<PathBuf> =
                        items.iter().map(|it| it.path.clone()).collect();
                    if old_paths == new_paths {
                        continue;
                    }

                    let added = new_paths.difference(&old_paths).count();
                    let removed = old_paths.difference(&new_paths).count();
                    let prev_selected_path = self
                        .selected_idx
                        .and_then(|idx| self.filmstrip.get(idx))
                        .map(|it| it.path.clone());

                    let mut existing: HashMap<PathBuf, FilmstripItem> = self
                        .filmstrip
                        .drain(..)
                        .map(|it| (it.path.clone(), it))
                        .collect();
                    let merged: Vec<FilmstripItem> = items
                        .into_iter()
                        .map(|it| existing.remove(&it.path).unwrap_or(it))
                        .collect();

                    self.thumb_textures
                        .retain(|p, tex| new_paths.contains(p) && tex.is_some());
                    self.ui_state.open_files = merged.iter().map(|it| it.path.clone()).collect();
                    self.filmstrip = merged;
                    self.ui_state_dirty = true;

                    if let Some(prev) = prev_selected_path {
                        if let Some(new_idx) = self.filmstrip.iter().position(|it| it.path == prev)
                        {
                            self.selected_idx = Some(new_idx);
                        } else if !self.filmstrip.is_empty() {
                            self.select_index(0);
                        } else {
                            self.selected_idx = None;
                            self.ui_state.active_file = None;
                        }
                    } else if !self.filmstrip.is_empty() {
                        self.select_index(0);
                    }

                    self.show_toast(
                        format!("Folder updated (+{added} added, -{removed} removed)"),
                        false,
                    );
                }
            }
        }

        // Periodic background folder watch for added/deleted files
        if !self.folder_watch_in_flight && self.last_folder_watch.elapsed() >= Duration::from_secs(2)
        {
            if let Some(folder) = self.current_folder.clone() {
                self.last_folder_watch = Instant::now();
                self.folder_watch_in_flight = true;
                let tx = self.folder_tx.clone();
                let ctx = self.egui_ctx.clone();
                std::thread::Builder::new()
                    .name("rawsuite-develop-folder-watch".into())
                    .spawn(move || {
                        let Ok(entries) = std::fs::read_dir(&folder) else {
                            let _ = tx.send(FolderMsg::Refreshed {
                                folder,
                                items: Vec::new(),
                            });
                            ctx.request_repaint();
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
                        let items = build_filmstrip_items(Some(&folder), paths);
                        let _ = tx.send(FolderMsg::Refreshed { folder, items });
                        ctx.request_repaint();
                    })
                    .ok();
            }
        }
    }

    fn open_file_list(&mut self, paths: Vec<PathBuf>, preferred_file: Option<&Path>) {
        self.current_folder = None;
        self.ui_state.open_folder = None;
        self.ui_state.was_synthetic_demo = false;
        self.populate_filmstrip(paths, preferred_file);
        self.ui_state_dirty = true;
    }

    fn populate_filmstrip(&mut self, paths: Vec<PathBuf>, preferred_file: Option<&Path>) {
        let items = build_filmstrip_items(None, paths);
        self.apply_filmstrip_items(items, preferred_file);
    }

    fn select_index(&mut self, idx: usize) {
        let Some(item) = self.filmstrip.get(idx).cloned() else {
            return;
        };
        if self.selected_idx != Some(idx) {
            if !self.doc.source_path.as_os_str().is_empty() {
                self.history_cache
                    .insert(self.doc.source_path.clone(), self.history.clone());
            }
            if self.doc_dirty {
                self.flush_current_doc_to_sidecar(false);
            }
        }
        self.selected_idx = Some(idx);
        self.scroll_filmstrip_to_selected = true;
        self.ui_state.active_file = Some(item.path.clone());
        if let Some(folder) = &self.current_folder {
            let canon = folder.canonicalize().unwrap_or_else(|_| folder.clone());
            self.ui_state.tab_active_files.insert(canon, item.path.clone());
        }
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
        self.doc_dirty = false;
        self.history = if let Some(cached_hist) = self.history_cache.get(&doc.source_path).cloned() {
            cached_hist
        } else if !doc.edit_history.is_empty() {
            let mut states = Vec::with_capacity(doc.edit_history.len());
            let mut labels = Vec::with_capacity(doc.edit_history.len());
            for entry in &doc.edit_history {
                let mut st = doc.clone();
                st.develop = entry.develop.clone();
                st.crop = entry.crop.clone();
                st.tone_mapper = entry.tone_mapper;
                st.edit_history.clear();
                states.push(st);
                labels.push(entry.label.clone());
            }
            HistoryStack::from_parts(states, labels, doc.edit_history_index)
        } else if doc.develop != DevelopParams::default() || doc.crop != CropParams::default() {
            let mut orig = doc.clone();
            orig.develop = DevelopParams::default();
            orig.crop = CropParams::default();
            orig.tone_mapper = self.settings.default_tone_mapper;
            HistoryStack::from_parts(
                vec![orig, doc],
                vec!["Original (Unedited)".to_string(), "Saved Sidecar".to_string()],
                1,
            )
        } else {
            HistoryStack::new(doc)
        };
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
        self.doc_dirty = false;
        self.history = if let Some(cached_hist) = self.history_cache.get(&doc.source_path).cloned() {
            cached_hist
        } else if !doc.edit_history.is_empty() {
            let mut states = Vec::with_capacity(doc.edit_history.len());
            let mut labels = Vec::with_capacity(doc.edit_history.len());
            for entry in &doc.edit_history {
                let mut st = doc.clone();
                st.develop = entry.develop.clone();
                st.crop = entry.crop.clone();
                st.tone_mapper = entry.tone_mapper;
                st.edit_history.clear();
                states.push(st);
                labels.push(entry.label.clone());
            }
            HistoryStack::from_parts(states, labels, doc.edit_history_index)
        } else if doc.develop != DevelopParams::default() || doc.crop != CropParams::default() {
            let mut orig = doc.clone();
            orig.develop = DevelopParams::default();
            orig.crop = CropParams::default();
            orig.tone_mapper = self.settings.default_tone_mapper;
            HistoryStack::from_parts(
                vec![orig, doc],
                vec!["Original (Unedited)".to_string(), "Saved Sidecar".to_string()],
                1,
            )
        } else {
            HistoryStack::new(doc)
        };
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
        self.decode_started_at = Instant::now();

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

    fn poll_thumb_responses(&mut self, ctx: &egui::Context) {
        let current_gen = self.thumb_generation.load(Ordering::SeqCst);
        while let Ok((req_gen, path, res)) = self.thumb_rx.try_recv() {
            if req_gen != current_gen {
                continue;
            }
            match res {
                Ok((w, h, rgba)) => {
                    let color_img =
                        egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
                    let tex = ctx.load_texture(
                        format!("filmstrip_thumb:{}", path.display()),
                        color_img,
                        egui::TextureOptions::LINEAR,
                    );
                    self.thumb_textures.insert(path, Some(tex));
                }
                Err(_) => {
                    self.thumb_textures.insert(path, None);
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
        let crop_for_preview = if self.crop_mode {
            CropParams {
                region: None,
                ..self.doc.crop.clone()
            }
        } else {
            self.doc.crop.clone()
        };
        let mut uniforms = DevelopUniforms::from_params(
            &self.doc.develop,
            &crop_for_preview,
            self.doc.tone_mapper,
            self.settings.working_space,
            loaded.proxy_w,
            loaded.proxy_h,
        );
        if self.crop_mode {
            if let Some(r) = &self.doc.crop.region {
                uniforms.rot_center_x = r.x.clamp(0.0, 0.99) + r.width.clamp(0.01, 1.0) * 0.5;
                uniforms.rot_center_y = r.y.clamp(0.0, 0.99) + r.height.clamp(0.01, 1.0) * 0.5;
            }
        }
        uniforms.clipping_overlay = u32::from(self.ui_state.clipping_overlay);
        uniforms.focus_peaking = u32::from(self.ui_state.focus_peaking);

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

    fn update_active_filmstrip_status(&mut self) {
        if let Some(idx) = self.selected_idx {
            if let Some(item) = self.filmstrip.get_mut(idx) {
                item.rating = self.doc.rating;
                item.pick_flag = self.doc.pick_flag;
                item.has_edits = true;
                item.export_status = match self.doc.last_exported_at {
                    None => ExportStatus::None,
                    Some(exp) if exp >= self.doc.modified_at => ExportStatus::Exported,
                    Some(_) => ExportStatus::Stale,
                };
            }
        }
    }

    fn mark_dirty_and_push_history(&mut self, coalesce_group: Option<&str>) {
        self.doc.modified_at = Utc::now();
        self.doc_dirty = true;
        self.update_active_filmstrip_status();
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
            self.doc_dirty = true;
            self.update_active_filmstrip_status();
            if let Some(loaded) = &mut self.loaded {
                loaded.dirty_gpu = true;
            }
        }
    }

    fn redo(&mut self) {
        self.end_drag_if_any();
        if self.history.redo() {
            self.doc = self.history.current_state().clone();
            self.doc_dirty = true;
            self.update_active_filmstrip_status();
            if let Some(loaded) = &mut self.loaded {
                loaded.dirty_gpu = true;
            }
        }
    }

    fn flush_current_doc_to_sidecar(&mut self, show_toast: bool) {
        let path = self.doc.source_path.clone();
        if path.as_os_str().is_empty() || path == Path::new("synthetic-demo.arw") || !path.exists() {
            if show_toast {
                self.show_toast("Cannot save sidecars for in-memory synthetic demo", false);
            }
            return;
        }
        let states = self.history.states();
        let labels = self.history.labels();
        let keep_start = states.len().saturating_sub(50);
        self.doc.edit_history = states[keep_start..]
            .iter()
            .zip(labels[keep_start..].iter())
            .map(|(st, lbl)| rawsuite_develop_core::HistoryEntry {
                label: lbl.clone(),
                develop: st.develop.clone(),
                crop: st.crop.clone(),
                tone_mapper: st.tone_mapper,
            })
            .collect();
        self.doc.edit_history_index = self.history.current_index().saturating_sub(keep_start);
        self.history_cache.insert(path.clone(), self.history.clone());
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
                if show_toast {
                    self.show_toast(format!("Saved JSON, but XMP write failed: {err}"), true);
                }
                return;
            }
        }
        self.doc_dirty = false;
        self.update_active_filmstrip_status();
        if show_toast {
            self.show_toast("Saved .rawsuite-develop.json & .xmp sidecars", false);
        }
    }

    fn save_current_sidecars(&mut self) {
        self.flush_current_doc_to_sidecar(true);
    }

    fn export_current_to_path(&mut self, format: ExportFormat, out_path: &Path) -> bool {
        if self.is_exporting {
            self.show_toast("An export is already in progress...", false);
            return false;
        }
        let (Some(ctx), Some(loaded)) = (&self.gpu_ctx, &self.loaded) else {
            self.show_toast("No image loaded to export", true);
            return false;
        };

        let gpu_ctx = ctx.clone();
        let raw = Arc::clone(&loaded.raw);
        let source_path = loaded.path.clone();
        let out_path_buf = out_path.to_path_buf();
        let tile_size = self.settings.export_tile_size;
        let uniforms = DevelopUniforms::from_params(
            &self.doc.develop,
            &self.doc.crop,
            self.doc.tone_mapper,
            self.settings.working_space,
            raw.width,
            raw.height,
        );
        let tx = self.export_tx.clone();
        let egui_ctx = self.egui_ctx.clone();

        self.is_exporting = true;
        self.export_started_at = Instant::now();
        self.show_toast(
            format!("Exporting {} in background...", out_path_buf.file_name().and_then(|n| n.to_str()).unwrap_or("image")),
            false,
        );

        std::thread::Builder::new()
            .name("rawsuite-develop-export".into())
            .spawn(move || {
                let t0 = Instant::now();
                let pipe = ProxyPipeline::new(&gpu_ctx);
                let xyz = raw.to_xyz_rgba_f32();
                let tiled = TiledPipeline::new(&pipe);
                let error = match tiled.render_full_res_rgba8(
                    &gpu_ctx,
                    &xyz,
                    raw.width,
                    raw.height,
                    tile_size,
                    &uniforms,
                ) {
                    Ok(rgba8) => export_image(&rgba8, raw.width, raw.height, format, &out_path_buf)
                        .err()
                        .map(|e| format!("Export failed: {e}")),
                    Err(err) => Some(format!("GPU tiled render failed: {err}")),
                };
                let _ = tx.send(ExportResult {
                    source_path,
                    out_path: out_path_buf,
                    width: raw.width,
                    height: raw.height,
                    elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
                    error,
                    exported_at: Utc::now(),
                });
                egui_ctx.request_repaint();
            })
            .ok();
        true
    }

    fn poll_export_responses(&mut self) {
        while let Ok(res) = self.export_rx.try_recv() {
            self.is_exporting = false;
            if let Some(err) = res.error {
                self.show_toast(err, true);
                continue;
            }
            if res.source_path == self.doc.source_path {
                self.doc.last_exported_at = Some(if res.exported_at >= self.doc.modified_at {
                    res.exported_at
                } else {
                    self.doc.modified_at
                });
                self.doc_dirty = true;
                self.flush_current_doc_to_sidecar(false);
            } else if let Ok(Some(mut doc)) = load_edit_document(&res.source_path) {
                doc.last_exported_at = Some(if res.exported_at >= doc.modified_at {
                    res.exported_at
                } else {
                    doc.modified_at
                });
                let _ = save_edit_document(&res.source_path, &doc);
                if let Some(item) = self.filmstrip.iter_mut().find(|it| it.path == res.source_path) {
                    item.export_status = ExportStatus::Exported;
                }
            }
            self.show_toast(
                format!(
                    "Exported {} ({}x{}) in {:.0} ms",
                    res.out_path.display(),
                    res.width,
                    res.height,
                    res.elapsed_ms
                ),
                false,
            );
        }
    }

    fn export_current_full_res(&mut self, format: ExportFormat) {
        let Some(loaded) = &self.loaded else {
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
            .set_file_name(format!("{default_name}_develop.{ext}"))
            .add_filter(ext.to_uppercase(), &[ext])
            .save_file()
        else {
            return;
        };
        self.export_current_to_path(format, &out_path);
    }

    fn visible_filmstrip_indices(&self) -> Vec<usize> {
        self.filmstrip
            .iter()
            .enumerate()
            .filter_map(|(i, item)| match self.ui_state.filmstrip_filter {
                FilmstripFilter::All => Some(i),
                FilmstripFilter::Picked => (item.pick_flag == PickFlag::Picked).then_some(i),
                FilmstripFilter::Rated1Plus => (item.rating >= 1).then_some(i),
                FilmstripFilter::Edited => item.has_edits.then_some(i),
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
        let mut undo_req = false;
        let mut redo_req = false;
        let mut step_delta: Option<isize> = None;

        ctx.input(|i| {
            if i.modifiers.ctrl && i.modifiers.shift && i.key_pressed(egui::Key::E) {
                if self.loaded.is_some() {
                    self.show_export_modal = true;
                }
            }
            if i.modifiers.ctrl && i.key_pressed(egui::Key::Z) {
                undo_req = true;
            }
            if i.modifiers.ctrl && (i.key_pressed(egui::Key::Y) || i.key_pressed(egui::Key::R)) {
                redo_req = true;
            }
            if i.key_pressed(egui::Key::F1) || (i.modifiers.shift && i.key_pressed(egui::Key::Slash)) {
                self.show_help_modal = !self.show_help_modal;
            }
            if i.key_pressed(egui::Key::Escape) {
                if self.crop_mode {
                    self.crop_mode = false;
                    self.crop_drag = None;
                    self.crop_drag_aspect = None;
                    if let Some(loaded) = &mut self.loaded {
                        loaded.dirty_gpu = true;
                    }
                } else {
                    self.show_help_modal = false;
                    self.show_settings_modal = false;
                    self.show_about_modal = false;
                }
            }
            if self.crop_mode && i.key_pressed(egui::Key::Enter) {
                self.crop_mode = false;
                self.crop_drag = None;
                self.crop_drag_aspect = None;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if i.key_pressed(egui::Key::C) && !i.modifiers.ctrl && !i.modifiers.alt && !i.modifiers.shift {
                self.crop_mode = !self.crop_mode;
                self.crop_drag = None;
                self.crop_drag_aspect = None;
                if self.crop_mode && self.doc.crop.region.is_none() {
                    self.doc.crop.region = Some(rawsuite_develop_core::CropRegion::default());
                }
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if i.key_pressed(egui::Key::J) {
                self.ui_state.clipping_overlay = !self.ui_state.clipping_overlay;
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if i.key_pressed(egui::Key::K) && !i.modifiers.ctrl {
                self.ui_state.focus_peaking = !self.ui_state.focus_peaking;
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if i.key_pressed(egui::Key::F) && !i.modifiers.ctrl {
                self.ui_state.show_focus_point = !self.ui_state.show_focus_point;
                self.ui_state_dirty = true;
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
        if let Some(d) = step_delta {
            self.step_selection(d);
        }
    }

    fn render_top_bar(&mut self, ui: &mut egui::Ui, _ctx: &egui::Context) {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("RawSuite: Develop").strong().size(15.0));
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
                "* 1+",
            );
            ui.selectable_value(
                &mut self.ui_state.filmstrip_filter,
                FilmstripFilter::Edited,
                "✎ Edited",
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
            if ui
                .selectable_label(self.ui_state.focus_peaking, "Peak [K]")
                .on_hover_text("Toggle GPU focus peaking overlay [K]")
                .clicked()
            {
                self.ui_state.focus_peaking = !self.ui_state.focus_peaking;
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if ui
                .selectable_label(self.ui_state.show_focus_point, "Focus [F]")
                .on_hover_text("Toggle camera AF focus point box [F]")
                .clicked()
            {
                self.ui_state.show_focus_point = !self.ui_state.show_focus_point;
                self.ui_state_dirty = true;
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .selectable_label(self.show_about_modal, "ℹ About")
                    .on_hover_text("About RawSuite: Develop")
                    .clicked()
                {
                    self.show_about_modal = !self.show_about_modal;
                }
                if ui
                    .selectable_label(self.show_help_modal, "?")
                    .on_hover_text("Keyboard Shortcuts [F1 / ?]")
                    .clicked()
                {
                    self.show_help_modal = !self.show_help_modal;
                }
                if ui
                    .selectable_label(self.show_settings_modal, "⚙ Settings")
                    .on_hover_text("RawSuite: Develop Settings")
                    .clicked()
                {
                    self.show_settings_modal = !self.show_settings_modal;
                }
                if ui.button("Save Sidecar").clicked() {
                    self.save_current_sidecars();
                }
            });
        });
    }

    fn render_folder_hierarchy_tree(&mut self, ui: &mut egui::Ui) {
        let mut open_in_active: Option<PathBuf> = None;
        let mut open_in_new_tab: Option<PathBuf> = None;

        // Roots: current folder's drive/root + common Windows drives or "/"
        let mut roots: Vec<PathBuf> = Vec::new();
        #[cfg(target_os = "windows")]
        {
            for letter in b'C'..=b'Z' {
                let p = PathBuf::from(format!("{}:\\", letter as char));
                if p.exists() {
                    roots.push(p);
                }
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            roots.push(PathBuf::from("/"));
        }

        let cur_canon = self
            .current_folder
            .as_ref()
            .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()));

        let tree_h = self.ui_state.folder_tree_height.clamp(100.0, 600.0);
        egui::ScrollArea::both()
            .id_salt("br_folder_tree_scroll")
            .min_scrolled_height(tree_h)
            .max_height(tree_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for root in roots {
                    self.render_dir_node(
                        ui,
                        &root,
                        cur_canon.as_deref(),
                        &mut open_in_active,
                        &mut open_in_new_tab,
                        0,
                    );
                }
            });

        let (sep_rect, sep_resp) = ui.allocate_exact_size(
            Vec2::new(ui.available_width(), 8.0),
            Sense::click_and_drag(),
        );
        if sep_resp.hovered() || sep_resp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        }
        let line_color = if sep_resp.hovered() || sep_resp.dragged() {
            Color32::from_rgb(96, 165, 250)
        } else {
            Color32::from_rgb(60, 64, 72)
        };
        ui.painter().line_segment(
            [
                Pos2::new(sep_rect.left() + 6.0, sep_rect.center().y),
                Pos2::new(sep_rect.right() - 6.0, sep_rect.center().y),
            ],
            Stroke::new(2.0, line_color),
        );
        if sep_resp.dragged() {
            self.ui_state.folder_tree_height =
                (self.ui_state.folder_tree_height + sep_resp.drag_delta().y).clamp(100.0, 600.0);
            self.ui_state_dirty = true;
        }

        if let Some(folder) = open_in_active {
            self.open_folder(&folder, None);
        }
        if let Some(folder) = open_in_new_tab {
            self.open_folder_tab(&folder, None, true);
        }
        self.scroll_folder_tree_to_active = false;
    }

    fn cached_dir_info(&mut self, dir: &Path) -> (Vec<PathBuf>, usize) {
        if let Some(cached) = self.dir_tree_cache.get(dir) {
            return cached.clone();
        }
        let mut sub = Vec::new();
        let mut photo_count = 0usize;
        if let Ok(rd) = std::fs::read_dir(dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                let Ok(ft) = entry.file_type() else {
                    continue;
                };
                if ft.is_dir() {
                    if sub.len() < 200 {
                        let hidden = p
                            .file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with('.') || n.starts_with('$'));
                        if !hidden {
                            sub.push(p);
                        }
                    }
                } else if ft.is_file() && is_supported_image(&p) {
                    photo_count += 1;
                }
            }
        }
        sub.sort();
        let info = (sub, photo_count);
        self.dir_tree_cache.insert(dir.to_path_buf(), info.clone());
        info
    }

    fn render_dir_node(
        &mut self,
        ui: &mut egui::Ui,
        dir: &Path,
        cur_canon: Option<&Path>,
        open_in_active: &mut Option<PathBuf>,
        open_in_new_tab: &mut Option<PathBuf>,
        depth: usize,
    ) {
        if depth > 6 {
            return;
        }
        let dir_canon = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
        let is_current = cur_canon == Some(dir_canon.as_path());
        let is_ancestor = cur_canon.is_some_and(|c| c.starts_with(&dir_canon) && c != dir_canon);

        let label = dir
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| dir.to_string_lossy().to_string());
        let (children, photo_count) = self.cached_dir_info(dir);
        let display_label = if photo_count > 0 {
            format!("{label} ({photo_count})")
        } else {
            label
        };

        let id = ui.make_persistent_id(("br_dir_tree", dir));
        let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
            ui.ctx(),
            id,
            is_ancestor,
        );
        if is_ancestor && !state.is_open() {
            state.set_open(true);
        }

        let header_res = state.show_header(ui, |ui| {
            let txt = if is_current {
                RichText::new(&display_label)
                    .strong()
                    .color(Color32::from_rgb(96, 165, 250))
            } else {
                RichText::new(&display_label)
            };
            let btn = ui.selectable_label(is_current, txt);
            if is_current && self.scroll_folder_tree_to_active {
                btn.scroll_to_me(Some(egui::Align::Center));
            }
            if btn.clicked() {
                *open_in_active = Some(dir.to_path_buf());
            }
            if btn.middle_clicked() {
                *open_in_new_tab = Some(dir.to_path_buf());
            }
            btn.context_menu(|ui| {
                if ui.button("Open in Active Tab").clicked() {
                    *open_in_active = Some(dir.to_path_buf());
                    ui.close();
                }
                if ui.button("Open in New Tab").clicked() {
                    *open_in_new_tab = Some(dir.to_path_buf());
                    ui.close();
                }
            });
        });

        header_res.body(|ui| {
            for child in children {
                self.render_dir_node(
                    ui,
                    &child,
                    cur_canon,
                    open_in_active,
                    open_in_new_tab,
                    depth + 1,
                );
            }
        });
    }

    fn render_left_drawer(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            let hdr_folders = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_folders"),
                self.ui_state.folders_open,
            )
            .show_header(ui, |ui| ui.strong("Folders"));
            if hdr_folders.is_open() != self.ui_state.folders_open {
                self.ui_state.folders_open = hdr_folders.is_open();
                self.ui_state_dirty = true;
            }
            hdr_folders.body(|ui| {
                self.render_folder_hierarchy_tree(ui);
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
                ui.add_space(4.0);
                let cur_idx = self.history.current_index();
                let labels = self.history.labels().to_vec();
                let mut jump_idx: Option<usize> = None;
                egui::ScrollArea::vertical()
                    .id_salt("br_history_list")
                    .max_height(150.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        for (idx, lbl) in labels.iter().enumerate().rev() {
                            let is_cur = idx == cur_idx;
                            let is_future = idx > cur_idx;
                            let text = if is_cur {
                                RichText::new(format!("• {lbl}"))
                                    .strong()
                                    .size(11.5)
                                    .color(Color32::from_rgb(96, 165, 250))
                            } else if is_future {
                                RichText::new(format!("  {lbl}"))
                                    .size(11.5)
                                    .color(Color32::from_gray(115))
                            } else {
                                RichText::new(format!("  {lbl}")).size(11.5)
                            };
                            if ui.selectable_label(is_cur, text).clicked() {
                                jump_idx = Some(idx);
                            }
                        }
                    });
                if let Some(idx) = jump_idx {
                    self.end_drag_if_any();
                    if self.history.jump_to(idx) {
                        self.doc = self.history.current_state().clone();
                        self.doc_dirty = true;
                        self.update_active_filmstrip_status();
                        if let Some(loaded) = &mut self.loaded {
                            loaded.dirty_gpu = true;
                        }
                    }
                }
            });
        });
    }

    fn render_right_inspector(&mut self, ui: &mut egui::Ui) {
        ui.spacing_mut().slider_width = (ui.available_width() - 185.0).clamp(75.0, 420.0);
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
            if ui.button("Reset All Develop").clicked() {
                self.doc.develop = DevelopParams::default();
                self.doc.crop = CropParams::default();
                self.doc.tone_mapper = self.settings.default_tone_mapper;
                self.mark_dirty_and_push_history(None);
            }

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
                ui.horizontal_wrapped(|ui| {
                    for (name, preset) in builtin_presets() {
                        if ui.button(name).clicked() {
                            self.doc.develop = preset;
                            self.mark_dirty_and_push_history(None);
                        }
                    }
                });
            });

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

            let hdr_detail = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_detail"),
                self.ui_state.detail_open,
            )
            .show_header(ui, |ui| ui.strong("Presence & Detail"));
            if hdr_detail.is_open() != self.ui_state.detail_open {
                self.ui_state.detail_open = hdr_detail.is_open();
                self.ui_state_dirty = true;
            }
            hdr_detail.body(|ui| {
                self.slider_f32(ui, "Clarity", "clarity", -100.0..=100.0, 0.0, |d| {
                    &mut d.clarity
                });
                self.slider_f32(ui, "Dehaze", "dehaze", -100.0..=100.0, 0.0, |d| {
                    &mut d.dehaze
                });
                self.slider_f32(ui, "Sharpen", "sharpen", 0.0..=100.0, 0.0, |d| {
                    &mut d.sharpen
                });
                self.slider_f32(ui, "Denoise", "denoise", 0.0..=100.0, 0.0, |d| {
                    &mut d.denoise
                });
            });

            let hdr_curve = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_curve"),
                self.ui_state.curve_open,
            )
            .show_header(ui, |ui| ui.strong("Tone Curve"));
            if hdr_curve.is_open() != self.ui_state.curve_open {
                self.ui_state.curve_open = hdr_curve.is_open();
                self.ui_state_dirty = true;
            }
            hdr_curve.body(|ui| {
                self.render_tone_curve_editor(ui);
            });

            let hdr_crop = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_crop"),
                self.ui_state.crop_open,
            )
            .show_header(ui, |ui| ui.strong("Crop & Rotate"));
            if hdr_crop.is_open() != self.ui_state.crop_open {
                self.ui_state.crop_open = hdr_crop.is_open();
                self.ui_state_dirty = true;
            }
            hdr_crop.body(|ui| {
                ui.horizontal(|ui| {
                    let label = if self.crop_mode {
                        "✓ Done Cropping"
                    } else {
                        "✂ Interactive Crop"
                    };
                    if ui.selectable_label(self.crop_mode, label).clicked() {
                        self.crop_mode = !self.crop_mode;
                        self.crop_drag = None;
                        self.crop_drag_aspect = None;
                        if self.crop_mode && self.doc.crop.region.is_none() {
                            self.doc.crop.region = Some(rawsuite_develop_core::CropRegion::default());
                        }
                        if let Some(loaded) = &mut self.loaded {
                            loaded.dirty_gpu = true;
                        }
                    }
                    if ui.button("Reset").clicked() {
                        self.doc.crop = CropParams::default();
                        self.mark_dirty_and_push_history(None);
                    }
                });

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label("Rotate:");
                    if ui.button("↺ -90°").clicked() {
                        self.doc.crop.rotation_degrees -= 90.0;
                        self.mark_dirty_and_push_history(None);
                    }
                    if ui.button("↻ +90°").clicked() {
                        self.doc.crop.rotation_degrees += 90.0;
                        self.mark_dirty_and_push_history(None);
                    }
                });

                let mut rot = self.doc.crop.rotation_degrees;
                let resp = ui.add(
                    egui::Slider::new(&mut rot, -180.0..=180.0)
                        .text("Angle °")
                        .step_by(0.1),
                );
                if resp.double_clicked() {
                    self.doc.crop.rotation_degrees = 0.0;
                    self.mark_dirty_and_push_history(None);
                } else if resp.changed() {
                    self.doc.crop.rotation_degrees = rot;
                    self.mark_dirty_and_push_history(Some("rotation"));
                }
                if resp.drag_stopped() {
                    self.end_drag_if_any();
                }

                ui.horizontal_wrapped(|ui| {
                    ui.label("Aspect:");
                    for (name, ratio) in [
                        ("Free", None),
                        ("1:1", Some((1, 1))),
                        ("3:2", Some((3, 2))),
                        ("4:3", Some((4, 3))),
                        ("16:9", Some((16, 9))),
                        ("5:4", Some((5, 4))),
                    ] {
                        let active = self.doc.crop.aspect_ratio == ratio;
                        if ui.selectable_label(active, name).clicked() {
                            self.doc.crop.aspect_ratio = ratio;
                            if let Some((rw, rh)) = ratio {
                                let img_aspect = self
                                    .loaded
                                    .as_ref()
                                    .map(|l| l.proxy_w as f32 / l.proxy_h.max(1) as f32)
                                    .unwrap_or(1.5);
                                let target_norm_ratio = (rw as f32 / rh as f32) / img_aspect;
                                let mut r = self.doc.crop.region.clone().unwrap_or_default();
                                let cx = r.x + r.width * 0.5;
                                let cy = r.y + r.height * 0.5;
                                let mut w = r.width;
                                let mut h = w / target_norm_ratio;
                                if h > 1.0 {
                                    h = 1.0;
                                    w = h * target_norm_ratio;
                                }
                                if w > 1.0 {
                                    w = 1.0;
                                    h = w / target_norm_ratio;
                                }
                                r.width = w.clamp(0.05, 1.0);
                                r.height = h.clamp(0.05, 1.0);
                                r.x = (cx - r.width * 0.5).clamp(0.0, 1.0 - r.width);
                                r.y = (cy - r.height * 0.5).clamp(0.0, 1.0 - r.height);
                                self.doc.crop.region = Some(r);
                                self.mark_dirty_and_push_history(None);
                            }
                        }
                    }
                    if ui
                        .small_button("⇄")
                        .on_hover_text("Swap crop orientation (Landscape / Portrait)")
                        .clicked()
                    {
                        if let Some((rw, rh)) = self.doc.crop.aspect_ratio {
                            self.doc.crop.aspect_ratio = Some((rh, rw));
                        }
                        let img_aspect = self
                            .loaded
                            .as_ref()
                            .map(|l| l.proxy_w as f32 / l.proxy_h.max(1) as f32)
                            .unwrap_or(1.5);
                        let mut r = self.doc.crop.region.clone().unwrap_or_default();
                        let cx = r.x + r.width * 0.5;
                        let cy = r.y + r.height * 0.5;
                        let cur_px_aspect = (r.width * img_aspect) / r.height.max(1e-4);
                        let new_norm_ratio = (1.0 / cur_px_aspect) / img_aspect;
                        let mut w = r.height;
                        let mut h = w / new_norm_ratio;
                        if h > 1.0 {
                            h = 1.0;
                            w = h * new_norm_ratio;
                        }
                        if w > 1.0 {
                            w = 1.0;
                            h = w / new_norm_ratio;
                        }
                        r.width = w.clamp(0.05, 1.0);
                        r.height = h.clamp(0.05, 1.0);
                        r.x = (cx - r.width * 0.5).clamp(0.0, 1.0 - r.width);
                        r.y = (cy - r.height * 0.5).clamp(0.0, 1.0 - r.height);
                        self.doc.crop.region = Some(r);
                        self.mark_dirty_and_push_history(None);
                    }
                });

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
            });

            let hdr_export = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_export"),
                self.ui_state.export_open,
            )
            .show_header(ui, |ui| ui.strong("Export"));
            if hdr_export.is_open() != self.ui_state.export_open {
                self.ui_state.export_open = hdr_export.is_open();
                self.ui_state_dirty = true;
            }
            hdr_export.body(|ui| {
                let has_image = self.loaded.is_some();
                if has_image {
                    match self.doc.last_exported_at {
                        None => {
                            ui.label(
                                RichText::new("○ Not yet exported")
                                    .size(11.5)
                                    .weak(),
                            );
                        }
                        Some(_) if self.doc.modified_at > self.doc.last_exported_at.unwrap() => {
                            ui.label(
                                RichText::new("● Edited since last export")
                                    .size(11.5)
                                    .color(Color32::from_rgb(251, 191, 36)),
                            );
                        }
                        Some(_) => {
                            ui.label(
                                RichText::new("✓ Exported (up to date)")
                                    .size(11.5)
                                    .color(Color32::from_rgb(52, 211, 153)),
                            );
                        }
                    }
                    ui.add_space(4.0);
                }
                if ui
                    .add_enabled(
                        has_image,
                        egui::Button::new("Export... [Ctrl+Shift+E]")
                            .min_size(Vec2::new(ui.available_width(), 28.0)),
                    )
                    .clicked()
                {
                    self.show_export_modal = true;
                }
                ui.add_space(4.0);
                if ui
                    .add_enabled(
                        has_image,
                        egui::Button::new("Quick Export JPEG (92%)")
                            .min_size(Vec2::new(ui.available_width(), 26.0)),
                    )
                    .clicked()
                {
                    self.export_current_full_res(ExportFormat::Jpeg { quality: 92 });
                }
                if ui
                    .add_enabled(
                        has_image,
                        egui::Button::new("Export PNG")
                            .min_size(Vec2::new(ui.available_width(), 28.0)),
                    )
                    .clicked()
                {
                    self.export_current_full_res(ExportFormat::Png);
                }
                    if ui
                        .add_enabled(
                            has_image,
                            egui::Button::new("Export TIFF16")
                                .min_size(Vec2::new(ui.available_width(), 28.0)),
                        )
                        .clicked()
                    {
                        self.export_current_full_res(ExportFormat::Tiff16);
                    }
                });

            ui.separator();
            ui.label(RichText::new("Memory / GPU & Load Stats").strong().size(12.0));

            let vis_count = self.visible_filmstrip_indices().len();
            let thumbs_done = self
                .thumb_textures
                .values()
                .filter(|v| v.is_some())
                .count()
                .min(vis_count);
            let thumb_frac = if vis_count > 0 {
                thumbs_done as f32 / vis_count as f32
            } else {
                0.0
            };
            ui.add(
                egui::ProgressBar::new(thumb_frac)
                    .desired_height(14.0)
                    .text(format!("Thumbs {thumbs_done}/{vis_count}")),
            );

            let (decode_frac, decode_txt) = if self.is_loading {
                let elapsed = self.decode_started_at.elapsed().as_secs_f32() * 1000.0;
                let pulse = (0.25 + (elapsed / 600.0).fract() * 0.65).clamp(0.15, 0.95);
                (pulse, format!("Decoding RAW... {elapsed:.0} ms"))
            } else if self.loaded.is_some() {
                let d_ms = self.last_decode_ms.unwrap_or(0.0);
                let g_ms = self.last_gpu_ms.unwrap_or(0.0);
                (1.0, format!("Decode: {d_ms:.1} ms · GPU: {g_ms:.1} ms"))
            } else {
                (0.0, "Image: idle".to_string())
            };
            ui.add(
                egui::ProgressBar::new(decode_frac)
                    .desired_height(14.0)
                    .animate(self.is_loading)
                    .text(decode_txt),
            );

            if self.is_exporting {
                let elapsed = self.export_started_at.elapsed().as_secs_f32();
                let pulse = (0.2 + (elapsed * 0.9).fract() * 0.7).clamp(0.15, 0.95);
                ui.add(
                    egui::ProgressBar::new(pulse)
                        .desired_height(14.0)
                        .animate(true)
                        .text(format!("Exporting full-res... {elapsed:.1}s")),
                );
            }

            let cache_ram_bytes: usize = self
                .proxy_cache
                .iter()
                .map(|(_, c)| c.raw.data.len() * 4 + c.proxy_xyz.len() * 4)
                .sum();
            let vram_bytes: usize = self
                .loaded
                .as_ref()
                .map(|l| (l.proxy_w as usize) * (l.proxy_h as usize) * 4 * 3)
                .unwrap_or(0);
            ui.label(
                RichText::new(format!(
                    "RAM: {:.0} MB ({} cached) | VRAM: {:.0} MB | {} UI tex",
                    cache_ram_bytes as f64 / (1024.0 * 1024.0),
                    self.proxy_cache.len(),
                    vram_bytes as f64 / (1024.0 * 1024.0),
                    thumbs_done,
                ))
                .size(11.0)
                .color(Color32::from_rgb(148, 163, 184)),
            );
            ui.label(
                RichText::new(&self.gpu_summary)
                    .size(10.5)
                    .color(Color32::from_rgb(120, 130, 145)),
            );
        });
    }

    fn render_tone_curve_editor(&mut self, ui: &mut egui::Ui) {
        let w = (ui.available_width() - 24.0).clamp(160.0, 480.0);
        let size = Vec2::new(w, (w * 0.65).clamp(140.0, 280.0));
        let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
        let painter = ui.painter_at(rect);

        painter.rect(
            rect,
            CornerRadius::same(4),
            Color32::from_rgb(22, 24, 28),
            Stroke::new(1.0, Color32::from_rgb(55, 58, 66)),
            egui::StrokeKind::Inside,
        );

        // 4x4 grid
        let grid_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 18));
        for i in 1..4 {
            let t = i as f32 / 4.0;
            let gx = rect.left() + rect.width() * t;
            let gy = rect.top() + rect.height() * t;
            painter.line_segment([Pos2::new(gx, rect.top()), Pos2::new(gx, rect.bottom())], grid_stroke);
            painter.line_segment([Pos2::new(rect.left(), gy), Pos2::new(rect.right(), gy)], grid_stroke);
        }

        // Diagonal identity reference
        painter.line_segment(
            [rect.left_bottom(), rect.right_top()],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 40)),
        );

        // Background luminance histogram + under/overexposure clipping highlight
        if let Some(loaded) = &self.loaded {
            let luma = &loaded.histogram.luma;
            let total: u64 = luma.iter().map(|&v| v as u64).sum();
            let peak = luma[4..252].iter().copied().max().unwrap_or(1).max(1) as f32;
            let bin_w = rect.width() / 256.0;
            for (b, &cnt) in luma.iter().enumerate() {
                if cnt == 0 {
                    continue;
                }
                let h = ((cnt as f32 / peak).min(1.0)) * rect.height() * 0.88;
                let x0 = rect.left() + b as f32 * bin_w;
                let color = if b <= 2 {
                    Color32::from_rgba_unmultiplied(64, 140, 255, 130)
                } else if b >= 253 {
                    Color32::from_rgba_unmultiplied(255, 72, 72, 130)
                } else {
                    Color32::from_rgba_unmultiplied(170, 180, 195, 48)
                };
                painter.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(x0, rect.bottom() - h),
                        Pos2::new((x0 + bin_w).max(x0 + 1.0), rect.bottom()),
                    ),
                    0.0,
                    color,
                );
            }
            if total > 0 {
                let under_pct = (luma[0..=2].iter().map(|&v| v as u64).sum::<u64>() as f32
                    / total as f32)
                    * 100.0;
                let over_pct = (luma[253..=255].iter().map(|&v| v as u64).sum::<u64>() as f32
                    / total as f32)
                    * 100.0;
                if under_pct > 0.05 {
                    painter.rect_filled(
                        Rect::from_min_max(
                            rect.left_top(),
                            Pos2::new(rect.left() + 4.0, rect.bottom()),
                        ),
                        0.0,
                        Color32::from_rgba_unmultiplied(64, 140, 255, 160),
                    );
                    painter.text(
                        Pos2::new(rect.left() + 7.0, rect.bottom() - 4.0),
                        egui::Align2::LEFT_BOTTOM,
                        format!("▼ {under_pct:.1}%"),
                        egui::FontId::proportional(10.0),
                        Color32::from_rgb(110, 175, 255),
                    );
                }
                if over_pct > 0.05 {
                    painter.rect_filled(
                        Rect::from_min_max(
                            Pos2::new(rect.right() - 4.0, rect.top()),
                            rect.right_bottom(),
                        ),
                        0.0,
                        Color32::from_rgba_unmultiplied(255, 72, 72, 160),
                    );
                    painter.text(
                        Pos2::new(rect.right() - 7.0, rect.top() + 4.0),
                        egui::Align2::RIGHT_TOP,
                        format!("▲ {over_pct:.1}%"),
                        egui::FontId::proportional(10.0),
                        Color32::from_rgb(255, 110, 110),
                    );
                }
            }
        }

        if self.doc.develop.tone_curve.len() < 2 {
            self.doc.develop.tone_curve = default_tone_curve();
        }
        self.doc
            .develop
            .tone_curve
            .sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));

        let to_screen = |pt: [f32; 2]| -> Pos2 {
            Pos2::new(
                rect.left() + pt[0].clamp(0.0, 1.0) * rect.width(),
                rect.bottom() - pt[1].clamp(0.0, 1.0) * rect.height(),
            )
        };
        let to_norm = |pos: Pos2| -> [f32; 2] {
            [
                ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0),
                ((rect.bottom() - pos.y) / rect.height().max(1.0)).clamp(0.0, 1.0),
            ]
        };

        // Curve polyline
        let mut line_pts = Vec::with_capacity(65);
        for i in 0..=64 {
            let x = i as f32 / 64.0;
            let y = eval_tone_curve(&self.doc.develop.tone_curve, x);
            line_pts.push(to_screen([x, y]));
        }
        painter.add(egui::Shape::line(
            line_pts,
            Stroke::new(2.0, Color32::from_rgb(235, 240, 248)),
        ));

        // Handle pointer interaction
        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(pos) = resp.interact_pointer_pos() {
                let hit = self
                    .doc
                    .develop
                    .tone_curve
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        let da = to_screen(**a).distance(pos);
                        let db = to_screen(**b).distance(pos);
                        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .filter(|(_, pt)| to_screen(**pt).distance(pos) < 12.0)
                    .map(|(i, _)| i);

                if let Some(idx) = hit {
                    self.active_curve_point = Some(idx);
                } else {
                    let norm = to_norm(pos);
                    self.doc.develop.tone_curve.push(norm);
                    self.doc.develop.tone_curve.sort_by(|a, b| {
                        a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    self.active_curve_point = self
                        .doc
                        .develop
                        .tone_curve
                        .iter()
                        .position(|p| (p[0] - norm[0]).abs() < 1e-4 && (p[1] - norm[1]).abs() < 1e-4);
                    self.mark_dirty_and_push_history(Some("tone_curve"));
                }
            }
        } else if resp.dragged_by(egui::PointerButton::Primary) {
            if let (Some(idx), Some(pos)) = (self.active_curve_point, resp.interact_pointer_pos()) {
                let len = self.doc.develop.tone_curve.len();
                if idx < len {
                    let mut norm = to_norm(pos);
                    if idx == 0 {
                        norm[0] = 0.0;
                    } else if idx + 1 == len {
                        norm[0] = 1.0;
                    } else {
                        let min_x = self.doc.develop.tone_curve[idx - 1][0] + 0.02;
                        let max_x = self.doc.develop.tone_curve[idx + 1][0] - 0.02;
                        norm[0] = norm[0].clamp(min_x, max_x);
                    }
                    self.doc.develop.tone_curve[idx] = norm;
                    self.mark_dirty_and_push_history(Some("tone_curve"));
                }
            }
        } else if resp.drag_stopped() {
            self.active_curve_point = None;
            self.end_drag_if_any();
        } else if resp.secondary_clicked() || resp.double_clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let len = self.doc.develop.tone_curve.len();
                if len > 2 {
                    if let Some((idx, _)) = self
                        .doc
                        .develop
                        .tone_curve
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i > 0 && *i + 1 < len)
                        .find(|(_, pt)| to_screen(**pt).distance(pos) < 12.0)
                    {
                        self.doc.develop.tone_curve.remove(idx);
                        self.mark_dirty_and_push_history(None);
                    }
                }
            }
        }

        // Draw control points
        for (i, pt) in self.doc.develop.tone_curve.iter().enumerate() {
            let p = to_screen(*pt);
            let active = self.active_curve_point == Some(i);
            painter.circle(
                p,
                if active { 5.5 } else { 4.2 },
                if active {
                    Color32::from_rgb(96, 165, 250)
                } else {
                    Color32::WHITE
                },
                Stroke::new(1.5, Color32::from_rgb(20, 24, 32)),
            );
        }

        ui.horizontal(|ui| {
            ui.label(RichText::new("Click/drag to add, right-click to remove").weak().size(10.5));
            if ui.small_button("Reset").clicked() {
                self.doc.develop.tone_curve = default_tone_curve();
                self.mark_dirty_and_push_history(None);
            }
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

        if self.is_folder_scanning || self.is_loading {
            ui.ctx().request_repaint_after(Duration::from_millis(33));
            let card_rect = Rect::from_center_size(avail.center(), Vec2::new(340.0, 92.0));
            ui.painter().rect(
                card_rect,
                CornerRadius::same(10),
                Color32::from_rgba_unmultiplied(24, 27, 34, 235),
                Stroke::new(1.0, Color32::from_rgb(56, 62, 74)),
                egui::StrokeKind::Inside,
            );

            let (title, subtitle) = if self.is_folder_scanning {
                (
                    "Scanning folder & reading sidecars...".to_string(),
                    self.scanning_folder_name
                        .clone()
                        .unwrap_or_else(|| "Loading image list".to_string()),
                )
            } else {
                let active_name = self
                    .selected_idx
                    .and_then(|i| self.filmstrip.get(i))
                    .map(|it| it.filename.clone())
                    .unwrap_or_else(|| "RAW image".to_string());
                ("Decoding & demosaicing RAW...".to_string(), active_name)
            };

            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(card_rect.shrink(14.0)));
            child.centered_and_justified(|ui| {
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new().size(22.0));
                    ui.add_space(10.0);
                    ui.vertical(|ui| {
                        ui.label(RichText::new(title).size(13.5).strong().color(Color32::WHITE));
                        ui.label(
                            RichText::new(subtitle)
                                .size(11.5)
                                .color(Color32::from_rgb(160, 170, 185)),
                        );
                    });
                });
            });
            return;
        }

        let Some(loaded) = &self.loaded else {
            ui.painter().text(
                avail.center() - Vec2::new(0.0, 14.0),
                egui::Align2::CENTER_CENTER,
                "Open a RAW / image file or folder to start",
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

        if !self.crop_mode {
            let split_x = avail.left() + avail.width() * self.ui_state.split_pos;
            let near_split = self.ui_state.view_mode == ViewMode::SplitCompare
                && response
                    .hover_pos()
                    .or_else(|| response.interact_pointer_pos())
                    .is_some_and(|p| (p.x - split_x).abs() < 24.0);
            if near_split || self.dragging_split {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
            if response.drag_started_by(egui::PointerButton::Primary) {
                self.dragging_split = near_split;
            }
            if response.dragged_by(egui::PointerButton::Primary) {
                if self.dragging_split && self.ui_state.view_mode == ViewMode::SplitCompare {
                    if let Some(pos) = response.interact_pointer_pos() {
                        self.ui_state.split_pos =
                            ((pos.x - avail.left()) / avail.width().max(1.0)).clamp(0.02, 0.98);
                        self.ui_state_dirty = true;
                    }
                } else {
                    self.pan += response.drag_delta();
                }
            }
            if response.drag_stopped() {
                self.dragging_split = false;
            }
        } else {
            self.dragging_split = false;
        }

        // Compute display dimensions: when not in crop_mode, respect the cropped aspect ratio
        // so cropped images are never stretched to the uncropped frame.
        let (disp_w, disp_h) = if !self.crop_mode {
            if let Some(r) = &self.doc.crop.region {
                (
                    ((loaded.proxy_w as f32) * r.width.max(0.01)).round().max(1.0) as u32,
                    ((loaded.proxy_h as f32) * r.height.max(0.01)).round().max(1.0) as u32,
                )
            } else {
                (loaded.proxy_w, loaded.proxy_h)
            }
        } else {
            (loaded.proxy_w, loaded.proxy_h)
        };

        let effective_zoom = if self.ui_state.fit_to_screen {
            compute_fit_zoom(avail.size(), disp_w, disp_h)
        } else {
            self.ui_state.zoom
        };

        let img_size = Vec2::new(
            disp_w as f32 * effective_zoom,
            disp_h as f32 * effective_zoom,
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
                    Stroke::new(2.0, Color32::from_rgba_unmultiplied(240, 240, 240, 220)),
                );
                let handle_center = Pos2::new(split_x, avail.center().y);
                painter.circle_filled(handle_center, 11.0, Color32::from_rgba_unmultiplied(25, 32, 46, 220));
                painter.circle_stroke(handle_center, 11.0, Stroke::new(1.5, Color32::from_rgb(220, 230, 245)));
                painter.text(
                    handle_center,
                    egui::Align2::CENTER_CENTER,
                    "⇔",
                    egui::FontId::proportional(11.0),
                    Color32::WHITE,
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

        if self.ui_state.show_focus_point && !self.crop_mode {
            if let Some(fp) = &loaded.raw.metadata.focus_point {
                let (u, v, bw, bh) = if let Some(cr) = &self.doc.crop.region {
                    (
                        (fp.norm_x - cr.x) / cr.width.max(1e-4),
                        (fp.norm_y - cr.y) / cr.height.max(1e-4),
                        fp.box_w.unwrap_or(0.035) / cr.width.max(1e-4),
                        fp.box_h.unwrap_or(0.035) / cr.height.max(1e-4),
                    )
                } else {
                    (
                        fp.norm_x,
                        fp.norm_y,
                        fp.box_w.unwrap_or(0.035),
                        fp.box_h.unwrap_or(0.035),
                    )
                };
                if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                    let fx = img_rect.left() + u * img_rect.width();
                    let fy = img_rect.top() + v * img_rect.height();
                    let fw = (bw * img_rect.width()).max(18.0);
                    let fh = (bh * img_rect.height()).max(18.0);
                    let fp_rect = Rect::from_center_size(Pos2::new(fx, fy), Vec2::new(fw, fh));
                    painter.rect_stroke(
                        fp_rect,
                        2.0,
                        Stroke::new(1.8, Color32::from_rgb(56, 232, 140)),
                        egui::StrokeKind::Inside,
                    );
                }
            }
        }

        if self.crop_mode {
            self.render_crop_overlay(ui, &painter, img_rect, &response);
        }
    }

    fn render_crop_overlay(
        &mut self,
        ui: &egui::Ui,
        painter: &egui::Painter,
        img_rect: Rect,
        response: &egui::Response,
    ) {
        let mut r = self.doc.crop.region.clone().unwrap_or_default();
        let crop_rect = Rect::from_min_size(
            Pos2::new(
                img_rect.left() + r.x * img_rect.width(),
                img_rect.top() + r.y * img_rect.height(),
            ),
            Vec2::new(r.width * img_rect.width(), r.height * img_rect.height()),
        );

        let hit_kind = |pos: Pos2, cr: Rect| -> Option<CropDragKind> {
            let tol = 14.0;
            let near_l = (pos.x - cr.left()).abs() < tol;
            let near_r = (pos.x - cr.right()).abs() < tol;
            let near_t = (pos.y - cr.top()).abs() < tol;
            let near_b = (pos.y - cr.bottom()).abs() < tol;
            if near_l && near_t {
                Some(CropDragKind::TopLeft)
            } else if near_r && near_t {
                Some(CropDragKind::TopRight)
            } else if near_l && near_b {
                Some(CropDragKind::BottomLeft)
            } else if near_r && near_b {
                Some(CropDragKind::BottomRight)
            } else if near_t && pos.x >= cr.left() && pos.x <= cr.right() {
                Some(CropDragKind::Top)
            } else if near_b && pos.x >= cr.left() && pos.x <= cr.right() {
                Some(CropDragKind::Bottom)
            } else if near_l && pos.y >= cr.top() && pos.y <= cr.bottom() {
                Some(CropDragKind::Left)
            } else if near_r && pos.y >= cr.top() && pos.y <= cr.bottom() {
                Some(CropDragKind::Right)
            } else if cr.contains(pos) {
                Some(CropDragKind::Move)
            } else {
                None
            }
        };

        if let Some(hover_pos) = response.hover_pos() {
            let icon = match self.crop_drag.or_else(|| hit_kind(hover_pos, crop_rect)) {
                Some(CropDragKind::TopLeft | CropDragKind::BottomRight) => Some(egui::CursorIcon::ResizeNwSe),
                Some(CropDragKind::TopRight | CropDragKind::BottomLeft) => Some(egui::CursorIcon::ResizeNeSw),
                Some(CropDragKind::Left | CropDragKind::Right) => Some(egui::CursorIcon::ResizeHorizontal),
                Some(CropDragKind::Top | CropDragKind::Bottom) => Some(egui::CursorIcon::ResizeVertical),
                Some(CropDragKind::Move) => Some(egui::CursorIcon::Grab),
                None => None,
            };
            if let Some(ic) = icon {
                ui.ctx().set_cursor_icon(ic);
            }
        }

        // Handle drag start / move / stop
        if response.drag_started_by(egui::PointerButton::Primary) {
            if let Some(pos) = response.interact_pointer_pos() {
                self.crop_drag = hit_kind(pos, crop_rect);
                let img_aspect = img_rect.width() / img_rect.height().max(1.0);
                self.crop_drag_aspect = if let Some((rw, rh)) = self.doc.crop.aspect_ratio {
                    Some((rw as f32 / rh as f32) / img_aspect)
                } else {
                    Some(r.width / r.height.max(1e-4))
                };
            }
        } else if response.dragged_by(egui::PointerButton::Primary) {
            if let Some(kind) = self.crop_drag {
                let d = response.drag_delta();
                let dx = d.x / img_rect.width().max(1.0);
                let dy = d.y / img_rect.height().max(1.0);
                let min_sz = 0.05_f32;
                let mod_constrain = ui.input(|i| i.modifiers.shift || i.modifiers.ctrl);
                let locked_ratio = if let Some((rw, rh)) = self.doc.crop.aspect_ratio {
                    let img_aspect = img_rect.width() / img_rect.height().max(1.0);
                    Some((rw as f32 / rh as f32) / img_aspect)
                } else if mod_constrain {
                    self.crop_drag_aspect
                } else {
                    None
                };

                let right_edge = r.x + r.width;
                let bottom_edge = r.y + r.height;

                match kind {
                    CropDragKind::Move => {
                        r.x = (r.x + dx).clamp(0.0, 1.0 - r.width);
                        r.y = (r.y + dy).clamp(0.0, 1.0 - r.height);
                    }
                    CropDragKind::Left => {
                        let new_x = (r.x + dx).clamp(0.0, right_edge - min_sz);
                        r.width = right_edge - new_x;
                        r.x = new_x;
                        if let Some(ratio) = locked_ratio {
                            let cy = r.y + r.height * 0.5;
                            let mut h = (r.width / ratio).clamp(min_sz, 1.0);
                            if h * ratio > right_edge {
                                h = right_edge / ratio;
                            }
                            r.height = h;
                            r.width = h * ratio;
                            r.x = right_edge - r.width;
                            r.y = (cy - r.height * 0.5).clamp(0.0, 1.0 - r.height);
                        }
                    }
                    CropDragKind::Right => {
                        r.width = (r.width + dx).clamp(min_sz, 1.0 - r.x);
                        if let Some(ratio) = locked_ratio {
                            let cy = r.y + r.height * 0.5;
                            let h = (r.width / ratio).clamp(min_sz, 1.0);
                            r.height = h;
                            r.width = (h * ratio).min(1.0 - r.x);
                            r.height = r.width / ratio;
                            r.y = (cy - r.height * 0.5).clamp(0.0, 1.0 - r.height);
                        }
                    }
                    CropDragKind::Top => {
                        let new_y = (r.y + dy).clamp(0.0, bottom_edge - min_sz);
                        r.height = bottom_edge - new_y;
                        r.y = new_y;
                        if let Some(ratio) = locked_ratio {
                            let cx = r.x + r.width * 0.5;
                            let w = (r.height * ratio).clamp(min_sz, 1.0);
                            r.width = w;
                            r.height = (w / ratio).min(bottom_edge);
                            r.width = r.height * ratio;
                            r.y = bottom_edge - r.height;
                            r.x = (cx - r.width * 0.5).clamp(0.0, 1.0 - r.width);
                        }
                    }
                    CropDragKind::Bottom => {
                        r.height = (r.height + dy).clamp(min_sz, 1.0 - r.y);
                        if let Some(ratio) = locked_ratio {
                            let cx = r.x + r.width * 0.5;
                            let w = (r.height * ratio).clamp(min_sz, 1.0);
                            r.width = w;
                            r.height = (w / ratio).min(1.0 - r.y);
                            r.width = r.height * ratio;
                            r.x = (cx - r.width * 0.5).clamp(0.0, 1.0 - r.width);
                        }
                    }
                    CropDragKind::TopLeft => {
                        let new_x = (r.x + dx).clamp(0.0, right_edge - min_sz);
                        let new_y = (r.y + dy).clamp(0.0, bottom_edge - min_sz);
                        r.width = right_edge - new_x;
                        r.height = bottom_edge - new_y;
                        if let Some(ratio) = locked_ratio {
                            let max_w = right_edge.min(bottom_edge * ratio);
                            let w = (if dx.abs() >= dy.abs() { r.width } else { r.height * ratio })
                                .clamp(min_sz, max_w);
                            r.width = w;
                            r.height = (w / ratio).clamp(min_sz, bottom_edge);
                            r.width = r.height * ratio;
                        }
                        r.x = right_edge - r.width;
                        r.y = bottom_edge - r.height;
                    }
                    CropDragKind::TopRight => {
                        let new_y = (r.y + dy).clamp(0.0, bottom_edge - min_sz);
                        r.width = (r.width + dx).clamp(min_sz, 1.0 - r.x);
                        r.height = bottom_edge - new_y;
                        if let Some(ratio) = locked_ratio {
                            let max_w = (1.0 - r.x).min(bottom_edge * ratio);
                            let w = (if dx.abs() >= dy.abs() { r.width } else { r.height * ratio })
                                .clamp(min_sz, max_w);
                            r.width = w;
                            r.height = (w / ratio).clamp(min_sz, bottom_edge);
                            r.width = r.height * ratio;
                        }
                        r.y = bottom_edge - r.height;
                    }
                    CropDragKind::BottomLeft => {
                        let new_x = (r.x + dx).clamp(0.0, right_edge - min_sz);
                        r.width = right_edge - new_x;
                        r.height = (r.height + dy).clamp(min_sz, 1.0 - r.y);
                        if let Some(ratio) = locked_ratio {
                            let max_w = right_edge.min((1.0 - r.y) * ratio);
                            let w = (if dx.abs() >= dy.abs() { r.width } else { r.height * ratio })
                                .clamp(min_sz, max_w);
                            r.width = w;
                            r.height = (w / ratio).clamp(min_sz, 1.0 - r.y);
                            r.width = r.height * ratio;
                        }
                        r.x = right_edge - r.width;
                    }
                    CropDragKind::BottomRight => {
                        r.width = (r.width + dx).clamp(min_sz, 1.0 - r.x);
                        r.height = (r.height + dy).clamp(min_sz, 1.0 - r.y);
                        if let Some(ratio) = locked_ratio {
                            let max_w = (1.0 - r.x).min((1.0 - r.y) * ratio);
                            let w = (if dx.abs() >= dy.abs() { r.width } else { r.height * ratio })
                                .clamp(min_sz, max_w);
                            r.width = w;
                            r.height = (w / ratio).clamp(min_sz, 1.0 - r.y);
                            r.width = r.height * ratio;
                        }
                    }
                }

                self.doc.crop.region = Some(r.clone());
                self.mark_dirty_and_push_history(Some("crop"));
            } else {
                // Dragging outside the crop box pans the view cleanly
                self.pan += response.drag_delta();
            }
        } else if response.drag_stopped() {
            if self.crop_drag.take().is_some() {
                self.crop_drag_aspect = None;
                self.end_drag_if_any();
            }
        }

        // Recompute rect after drag
        let crop_rect = Rect::from_min_size(
            Pos2::new(
                img_rect.left() + r.x * img_rect.width(),
                img_rect.top() + r.y * img_rect.height(),
            ),
            Vec2::new(r.width * img_rect.width(), r.height * img_rect.height()),
        );

        // Darken outside crop region
        let dim = Color32::from_rgba_unmultiplied(0, 0, 0, 145);
        painter.rect_filled(
            Rect::from_min_max(img_rect.min, Pos2::new(img_rect.right(), crop_rect.top())),
            0.0,
            dim,
        );
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(img_rect.left(), crop_rect.bottom()), img_rect.max),
            0.0,
            dim,
        );
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(img_rect.left(), crop_rect.top()),
                Pos2::new(crop_rect.left(), crop_rect.bottom()),
            ),
            0.0,
            dim,
        );
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(crop_rect.right(), crop_rect.top()),
                Pos2::new(img_rect.right(), crop_rect.bottom()),
            ),
            0.0,
            dim,
        );

        // Rule of thirds grid
        let third_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 95));
        for i in 1..3 {
            let t = i as f32 / 3.0;
            let gx = crop_rect.left() + crop_rect.width() * t;
            let gy = crop_rect.top() + crop_rect.height() * t;
            painter.line_segment(
                [Pos2::new(gx, crop_rect.top()), Pos2::new(gx, crop_rect.bottom())],
                third_stroke,
            );
            painter.line_segment(
                [Pos2::new(crop_rect.left(), gy), Pos2::new(crop_rect.right(), gy)],
                third_stroke,
            );
        }

        // Crop border & handles
        painter.rect_stroke(
            crop_rect,
            0.0,
            Stroke::new(2.0, Color32::WHITE),
            egui::StrokeKind::Inside,
        );
        for pt in [
            crop_rect.left_top(),
            crop_rect.right_top(),
            crop_rect.left_bottom(),
            crop_rect.right_bottom(),
            Pos2::new(crop_rect.center().x, crop_rect.top()),
            Pos2::new(crop_rect.center().x, crop_rect.bottom()),
            Pos2::new(crop_rect.left(), crop_rect.center().y),
            Pos2::new(crop_rect.right(), crop_rect.center().y),
        ] {
            painter.rect_filled(
                Rect::from_center_size(pt, Vec2::splat(8.0)),
                1.0,
                Color32::WHITE,
            );
        }
    }

    fn render_filmstrip(&mut self, ui: &mut egui::Ui) {
        let vis = self.visible_filmstrip_indices();
        if vis.is_empty() {
            ui.centered_and_justified(|ui| {
                if self.is_folder_scanning {
                    ui.horizontal(|ui| {
                        ui.add(egui::Spinner::new().size(15.0));
                        ui.label(RichText::new("Scanning folder...").weak().size(12.0));
                    });
                } else {
                    ui.label(
                        RichText::new("Filmstrip empty — open a folder or adjust filter")
                            .weak()
                            .size(12.0),
                    );
                }
            });
            return;
        }

        let card_h = (ui.available_height() - 22.0).clamp(50.0, 220.0);
        let card_w = (card_h * 1.40).clamp(84.0, 300.0);
        let thumb_gen = self.thumb_generation.load(Ordering::SeqCst);
        let mut clicked_idx: Option<usize> = None;
        let mut ctx_action: Option<(usize, PathBuf, &'static str)> = None;

        let filmstrip_rect = ui.available_rect_before_wrap();
        let (wheel_delta, middle_drag_x) = if ui.rect_contains_pointer(filmstrip_rect) {
            ui.input(|i| {
                let mid = if i.pointer.button_down(egui::PointerButton::Middle) {
                    i.pointer.delta().x
                } else {
                    0.0
                };
                (i.smooth_scroll_delta, mid)
            })
        } else {
            (Vec2::ZERO, 0.0)
        };
        if middle_drag_x.abs() > 0.0 {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        }

        egui::ScrollArea::horizontal()
            .auto_shrink([false, false])
            .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible)
            .show(ui, |ui| {
                let horiz_delta =
                    wheel_delta.y * 400.0 + wheel_delta.x * 40.0 + middle_drag_x * 2.0;
                if horiz_delta.abs() > 0.1 {
                    ui.scroll_with_delta(Vec2::new(horiz_delta, 0.0));
                }
            ui.horizontal(|ui| {
                for idx in vis {
                    let item = &self.filmstrip[idx];
                    let selected = self.selected_idx == Some(idx);

                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::new(card_w, card_h), Sense::click());
                    if selected && self.scroll_filmstrip_to_selected {
                        ui.scroll_to_rect(rect.expand(24.0), Some(egui::Align::Center));
                        self.scroll_filmstrip_to_selected = false;
                    }
                    if ui.is_rect_visible(rect) {
                        if !self.thumb_textures.contains_key(&item.path) {
                            self.thumb_textures.insert(item.path.clone(), None);
                            let _ = self.thumb_tx.send((thumb_gen, item.path.clone()));
                        }

                        let fill = if selected {
                            Color32::from_rgb(45, 74, 112)
                        } else if resp.hovered() {
                            Color32::from_rgb(48, 50, 56)
                        } else {
                            Color32::from_rgb(34, 36, 40)
                        };
                        let border = if selected {
                            Stroke::new(2.0, Color32::from_rgb(96, 165, 250))
                        } else {
                            Stroke::new(1.0, Color32::from_rgb(55, 58, 66))
                        };
                        ui.painter()
                            .rect(rect, CornerRadius::same(6), fill, border, egui::StrokeKind::Inside);

                        let label_h = 18.0;
                        let thumb_area = Rect::from_min_max(
                            rect.min + Vec2::new(4.0, 4.0),
                            Pos2::new(rect.max.x - 4.0, rect.max.y - label_h - 2.0),
                        );

                        if let Some(Some(tex)) = self.thumb_textures.get(&item.path) {
                            let tex_size = tex.size_vec2();
                            let scale = (thumb_area.width() / tex_size.x.max(1.0))
                                .min(thumb_area.height() / tex_size.y.max(1.0));
                            let draw_size = tex_size * scale;
                            let draw_rect = Rect::from_center_size(thumb_area.center(), draw_size);
                            ui.painter().image(
                                tex.id(),
                                draw_rect,
                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                Color32::WHITE,
                            );
                        } else {
                            ui.painter().rect_filled(
                                thumb_area,
                                CornerRadius::same(4),
                                Color32::from_rgb(24, 26, 30),
                            );
                        }

                        let badge = match item.pick_flag {
                            PickFlag::Picked => "✓",
                            PickFlag::Rejected => "✕",
                            PickFlag::Unmarked => "○",
                        };
                        let stars = if item.rating > 0 {
                            format!(" {}*", item.rating)
                        } else {
                            String::new()
                        };
                        let edit_dot = if item.has_edits { " ●" } else { "" };
                        let text = format!("{badge} {}{stars}{edit_dot}", item.filename);

                        let label_rect = Rect::from_min_max(
                            Pos2::new(rect.min.x + 5.0, rect.max.y - label_h),
                            Pos2::new(rect.max.x - 5.0, rect.max.y - 2.0),
                        );
                        if item.export_status != ExportStatus::None {
                            let (exp_txt, exp_bg) = match item.export_status {
                                ExportStatus::Exported => ("EXP", Color32::from_rgba_unmultiplied(16, 120, 72, 220)),
                                ExportStatus::Stale => ("EXP*", Color32::from_rgba_unmultiplied(168, 108, 12, 220)),
                                ExportStatus::None => ("", Color32::TRANSPARENT),
                            };
                            let pill_rect = Rect::from_min_size(
                                Pos2::new(rect.max.x - 38.0, rect.min.y + 6.0),
                                Vec2::new(32.0, 15.0),
                            );
                            ui.painter().rect_filled(pill_rect, CornerRadius::same(3), exp_bg);
                            ui.painter().text(
                                pill_rect.center(),
                                egui::Align2::CENTER_CENTER,
                                exp_txt,
                                egui::FontId::proportional(9.5),
                                Color32::WHITE,
                            );
                        }
                        ui.painter().with_clip_rect(label_rect).text(
                            Pos2::new(label_rect.min.x, label_rect.center().y),
                            egui::Align2::LEFT_CENTER,
                            text,
                            egui::FontId::proportional(11.0),
                            if selected {
                                Color32::WHITE
                            } else {
                                Color32::from_rgb(205, 210, 218)
                            },
                        );
                    }

                    let item_name = item.filename.clone();
                    let item_path = item.path.clone();
                    let has_clip = self.clipboard_develop.is_some();
                    resp.context_menu(|ui| {
                        ui.label(RichText::new(&item_name).strong().size(12.0));
                        ui.separator();
                        if ui.button("Copy Develop Settings").clicked() {
                            ctx_action = Some((idx, item_path.clone(), "copy"));
                            ui.close();
                        }
                        if ui
                            .add_enabled(has_clip, egui::Button::new("Paste Develop Settings"))
                            .clicked()
                        {
                            ctx_action = Some((idx, item_path.clone(), "paste"));
                            ui.close();
                        }
                        if ui.button("Reset Develop Edits").clicked() {
                            ctx_action = Some((idx, item_path.clone(), "reset"));
                            ui.close();
                        }
                        if ui.button("Save Sidecar").clicked() {
                            ctx_action = Some((idx, item_path.clone(), "save"));
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("📂 Open Containing Folder").clicked() {
                            ctx_action = Some((idx, item_path.clone(), "reveal"));
                            ui.close();
                        }
                    });

                    if resp.on_hover_text(&item.filename).clicked() {
                        clicked_idx = Some(idx);
                    }
                }
            });
        });

        if let Some(idx) = clicked_idx {
            self.select_index(idx);
        }
        if let Some((idx, path, op)) = ctx_action {
            match op {
                "copy" => {
                    if self.selected_idx != Some(idx) {
                        self.select_index(idx);
                    }
                    self.clipboard_develop = Some(self.doc.develop.clone());
                    self.show_toast("Copied develop settings", false);
                }
                "paste" => {
                    if self.selected_idx != Some(idx) {
                        self.select_index(idx);
                    }
                    if let Some(clip) = self.clipboard_develop.clone() {
                        self.doc.develop = clip;
                        self.mark_dirty_and_push_history(None);
                        self.show_toast("Pasted develop settings", false);
                    }
                }
                "reset" => {
                    if self.selected_idx != Some(idx) {
                        self.select_index(idx);
                    }
                    self.doc.develop = DevelopParams::default();
                    self.doc.crop = CropParams::default();
                    self.doc.tone_mapper = self.settings.default_tone_mapper;
                    self.mark_dirty_and_push_history(None);
                }
                "save" => {
                    if self.selected_idx != Some(idx) {
                        self.select_index(idx);
                    }
                    self.save_current_sidecars();
                }
                "reveal" => {
                    #[cfg(target_os = "windows")]
                    {
                        let _ = std::process::Command::new("explorer")
                            .arg(format!("/select,{}", path.display()))
                            .spawn();
                    }
                    #[cfg(target_os = "macos")]
                    {
                        let _ = std::process::Command::new("open")
                            .args(["-R", &path.to_string_lossy()])
                            .spawn();
                    }
                    #[cfg(all(unix, not(target_os = "macos")))]
                    {
                        if let Some(parent) = path.parent() {
                            let _ = std::process::Command::new("xdg-open").arg(parent).spawn();
                        }
                    }
                }
                _ => {}
            }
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
                            RichText::new("RawSuite: Develop")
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

impl RawSuiteDevelopApp {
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
                            self.open_folder_tab(p, None, true);
                        } else if p.is_file() {
                            if let Some(parent) = p.parent() {
                                self.open_folder_tab(parent, Some(p), true);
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
    fn resolve_export_path(&self, src_path: &Path) -> PathBuf {
        let ed = &self.export_dialog;
        let fmt = match ed.format_kind {
            ExportFormatKind::Jpeg => ExportFormat::Jpeg { quality: ed.jpeg_quality },
            ExportFormatKind::Png => ExportFormat::Png,
            ExportFormatKind::Tiff16 => ExportFormat::Tiff16,
        };
        let ext = fmt.default_extension();
        let stem = src_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("export");
        let folder_name = src_path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("Photos");
        let dt = self
            .loaded
            .as_ref()
            .and_then(|l| l.raw.metadata.date_taken)
            .unwrap_or_else(Utc::now);
        let date_str = dt.format("%Y-%m-%d").to_string();
        let year_str = dt.format("%Y").to_string();
        let month_str = dt.format("%m").to_string();
        let day_str = dt.format("%d").to_string();
        let camera_str = self
            .loaded
            .as_ref()
            .map(|l| l.raw.metadata.camera_model.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("Camera")
            .replace(['/', '\\', ':', '*', '?', '"', '<', '>', '|'], "_");
        let iso_str = self
            .loaded
            .as_ref()
            .and_then(|l| l.raw.metadata.iso)
            .map(|v| v.to_string())
            .unwrap_or_else(|| "100".to_string());

        let expand = |tpl: &str| -> String {
            tpl.replace("{name}", stem)
                .replace("{ext}", ext)
                .replace("{folder}", folder_name)
                .replace("{date}", &date_str)
                .replace("{year}", &year_str)
                .replace("{month}", &month_str)
                .replace("{day}", &day_str)
                .replace("{camera}", &camera_str)
                .replace("{iso}", &iso_str)
        };

        let src_dir = src_path.parent().unwrap_or_else(|| Path::new("."));
        let dir = match ed.target_mode {
            ExportTargetDirMode::SourceFolder => src_dir.to_path_buf(),
            ExportTargetDirMode::Subfolder => {
                let sub = expand(ed.subfolder_template.trim());
                if sub.is_empty() {
                    src_dir.to_path_buf()
                } else {
                    src_dir.join(sub)
                }
            }
            ExportTargetDirMode::SpecificFolder => {
                let spec = expand(ed.specific_dir.trim());
                if spec.is_empty() {
                    src_dir.to_path_buf()
                } else {
                    PathBuf::from(spec)
                }
            }
        };

        let mut base_name = expand(ed.filename_template.trim());
        if base_name.is_empty() {
            base_name = format!("{stem}_develop");
        }
        let mut candidate = dir.join(format!("{base_name}.{ext}"));
        let mut idx = 1_u32;
        while candidate.exists() && idx < 1000 {
            candidate = dir.join(format!("{base_name}_{idx}.{ext}"));
            idx += 1;
        }
        candidate
    }
}

impl eframe::App for RawSuiteDevelopApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_ipc_commands(&ctx);
        self.poll_folder_updates();
        self.poll_decode_responses();
        self.poll_export_responses();
        self.poll_thumb_responses(&ctx);

        if (!self.show_splash || self.splash_painted_once) && self.pending_startup.is_some() {
            if self.proxy_pipeline.is_none() {
                if let Some(ctx) = &self.gpu_ctx {
                    self.proxy_pipeline = Some(ProxyPipeline::new(ctx));
                    self.hist_compute = Some(HistogramCompute::new(ctx));
                }
            }
            if let Some(init) = self.pending_startup.take() {
                self.run_startup_open(init);
            }
        }

        if self.show_splash {
            if !self.splash_painted_once {
                self.splash_started_at = Instant::now();
                self.splash_painted_once = true;
                self.render_splash_overlay(ui);
                return;
            }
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

        egui::Panel::top("rawsuite_develop_tab_strip")
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(0x13, 0x13, 0x15))
                    .inner_margin(egui::Margin::symmetric(10, 4)),
            )
            .show(ui, |ui| {
                self.render_tab_strip(ui);
            });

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
                .max_size(480.0)
                .frame(
                    egui::Frame::new()
                        .fill(Color32::from_rgb(0x1E, 0x1E, 0x1E))
                        .inner_margin(egui::Margin::symmetric(10, 8)),
                )
                .show(ui, |ui| {
                    self.render_left_drawer(ui);
                });
            let w = resp.response.rect.width().clamp(170.0, 480.0);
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
                .max_size(700.0)
                .frame(
                    egui::Frame::new()
                        .fill(Color32::from_rgb(0x1E, 0x1E, 0x1E))
                        .inner_margin(egui::Margin::symmetric(10, 8)),
                )
                .show(ui, |ui| {
                    self.render_right_inspector(ui);
                });
            let w = resp.response.rect.width().clamp(240.0, 700.0);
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
                .max_size(260.0)
                .frame(
                    egui::Frame::new()
                        .fill(Color32::from_rgb(0x18, 0x18, 0x18))
                        .inner_margin(egui::Margin::symmetric(10, 6)),
                )
                .show(ui, |ui| {
                    self.render_filmstrip(ui);
                });
            let h = resp.response.rect.height().clamp(72.0, 260.0);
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
        if closing && self.doc_dirty {
            self.flush_current_doc_to_sidecar(false);
        }
        self.sync_ui_state(&ctx, closing);

        if self.show_help_modal {
            let mut open = self.show_help_modal;
            egui::Window::new("RawSuite: Develop Keyboard Shortcuts")
                .open(&mut open)
                .collapsible(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(&ctx, |ui| {
                    egui::Grid::new("br_help_keys_grid")
                        .num_columns(2)
                        .spacing([18.0, 6.0])
                        .show(ui, |ui| {
                            for (k, d) in [
                                ("← / →", "Previous / Next image"),
                                ("C", "Toggle interactive Crop & Rotate mode"),
                                ("Shift / Ctrl + Drag", "Constrain crop aspect ratio"),
                                ("Enter / Esc", "Confirm / Exit Crop mode or close dialog"),
                                ("\\", "Toggle Before / After split compare"),
                                ("Z / Double-click", "Toggle Fit / 1:1 (100%) zoom"),
                                ("J", "Toggle Highlight / Shadow clipping overlay"),
                                ("K", "Toggle GPU Focus Peaking overlay"),
                                ("F", "Toggle Camera AF Focus Point box"),
                                ("Ctrl + Z / Ctrl + Y", "Undo / Redo develop edit"),
                                ("Ctrl + Shift + E", "Open Export dialog"),
                                ("F1 / ?", "Toggle Keyboard Shortcuts"),
                            ] {
                                ui.label(RichText::new(k).monospace().strong());
                                ui.label(d);
                                ui.end_row();
                            }
                        });
                });
            self.show_help_modal = open;
        }

        if self.show_settings_modal {
            let mut open = self.show_settings_modal;
            let settings_size = Vec2::new(680.0, 420.0);
            egui::Window::new("⚙ Settings")
                .open(&mut open)
                .collapsible(false)
                .resizable(true)
                .movable(true)
                .default_pos(ctx.content_rect().center() - settings_size * 0.5)
                .default_size(settings_size)
                .min_size(Vec2::new(580.0, 340.0))
                .show(&ctx, |ui| {
                    ui.set_min_size(Vec2::new(640.0, 380.0));
                    let mut changed = false;
                    let mut reload_active = false;
                    let card_frame = || {
                        egui::Frame::new()
                            .fill(Color32::from_rgb(30, 32, 38))
                            .stroke(Stroke::new(1.0, Color32::from_rgb(50, 54, 64)))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(egui::Margin::symmetric(14, 10))
                    };

                    ui.horizontal_top(|ui| {
                        ui.vertical(|ui| {
                            ui.set_width(146.0);
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new("Settings")
                                    .size(11.5)
                                    .color(Color32::from_gray(150)),
                            );
                            ui.add_space(4.0);
                            for (tab, label) in [
                                (SettingsTab::General, "General"),
                                (SettingsTab::Develop, "Develop"),
                                (SettingsTab::Performance, "Performance"),
                            ] {
                                let selected = self.settings_tab == tab;
                                let btn = egui::Button::new(
                                    RichText::new(label).size(13.0).color(if selected {
                                        Color32::WHITE
                                    } else {
                                        Color32::from_gray(205)
                                    }),
                                )
                                .fill(if selected {
                                    Color32::from_rgb(56, 62, 74)
                                } else {
                                    Color32::TRANSPARENT
                                })
                                .corner_radius(CornerRadius::same(6));
                                if ui.add_sized(Vec2::new(138.0, 30.0), btn).clicked() {
                                    self.settings_tab = tab;
                                }
                            }
                        });

                        ui.separator();

                        let right_w = ui.available_width().max(420.0);
                        let right_h = ui.available_height().max(340.0);
                        ui.allocate_ui_with_layout(
                            Vec2::new(right_w, right_h),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                egui::ScrollArea::vertical()
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width() - 8.0);
                                        match self.settings_tab {
                                            SettingsTab::General => {
                                                ui.label(RichText::new("General").strong().size(18.0));
                                                ui.label(RichText::new("Appearance and sidecar metadata behavior.").size(12.0).weak());
                                                ui.add_space(12.0);

                                                card_frame().show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    ui.horizontal(|ui| {
                                                        ui.vertical(|ui| {
                                                            ui.label(RichText::new("Backdrop Color").strong().size(13.0));
                                                            ui.label(RichText::new("Canvas background around the image.").size(11.5).weak());
                                                        });
                                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                            let prev = self.settings.backdrop;
                                                            egui::ComboBox::from_id_salt("settings_backdrop_combo")
                                                                .selected_text(match self.settings.backdrop {
                                                                    BackdropMode::Dark => "Dark",
                                                                    BackdropMode::Neutral18Gray => "Neutral 18% Gray",
                                                                    BackdropMode::Light => "Light",
                                                                })
                                                                .show_ui(ui, |ui| {
                                                                    ui.selectable_value(&mut self.settings.backdrop, BackdropMode::Dark, "Dark");
                                                                    ui.selectable_value(&mut self.settings.backdrop, BackdropMode::Neutral18Gray, "Neutral 18% Gray");
                                                                    ui.selectable_value(&mut self.settings.backdrop, BackdropMode::Light, "Light");
                                                                });
                                                            if self.settings.backdrop != prev {
                                                                apply_darkroom_theme(&ctx, self.settings.backdrop);
                                                                changed = true;
                                                            }
                                                        });
                                                    });
                                                });

                                                ui.add_space(8.0);
                                                card_frame().show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    ui.horizontal(|ui| {
                                                        ui.vertical(|ui| {
                                                            ui.label(RichText::new("Auto-write XMP Sidecars").strong().size(13.0));
                                                            ui.label(RichText::new("Save .xmp alongside .rawsuite-develop.json edits.").size(11.5).weak());
                                                        });
                                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                            if ui.checkbox(&mut self.settings.auto_write_xmp, "").changed() {
                                                                changed = true;
                                                            }
                                                        });
                                                    });
                                                });
                                            }
                                            SettingsTab::Develop => {
                                                ui.label(RichText::new("Develop").strong().size(18.0));
                                                ui.label(RichText::new("Scene-referred color pipeline defaults.").size(12.0).weak());
                                                ui.add_space(12.0);

                                                card_frame().show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    ui.horizontal(|ui| {
                                                        ui.vertical(|ui| {
                                                            ui.label(RichText::new("Working Color Space").strong().size(13.0));
                                                            ui.label(RichText::new("Internal linear gamut for white balance and grading.").size(11.5).weak());
                                                        });
                                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                            let prev_ws = self.settings.working_space;
                                                            egui::ComboBox::from_id_salt("settings_ws_combo")
                                                                .selected_text(format!("{:?}", self.settings.working_space))
                                                                .show_ui(ui, |ui| {
                                                                    ui.selectable_value(&mut self.settings.working_space, WorkingColorSpace::LinearRec2020, "Linear Rec.2020");
                                                                    ui.selectable_value(&mut self.settings.working_space, WorkingColorSpace::ACEScg, "ACEScg");
                                                                });
                                                            if self.settings.working_space != prev_ws {
                                                                if let Some(loaded) = &mut self.loaded {
                                                                    loaded.dirty_gpu = true;
                                                                }
                                                                changed = true;
                                                            }
                                                        });
                                                    });
                                                });

                                                ui.add_space(8.0);
                                                card_frame().show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    ui.horizontal(|ui| {
                                                        ui.vertical(|ui| {
                                                            ui.label(RichText::new("Default Tone Mapper").strong().size(13.0));
                                                            ui.label(RichText::new("Display transform applied to newly opened images.").size(11.5).weak());
                                                        });
                                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                            let prev_tm = self.settings.default_tone_mapper;
                                                            egui::ComboBox::from_id_salt("settings_tm_combo")
                                                                .selected_text(format!("{:?}", self.settings.default_tone_mapper))
                                                                .show_ui(ui, |ui| {
                                                                    ui.selectable_value(&mut self.settings.default_tone_mapper, ToneMapperChoice::AgX, "AgX");
                                                                    ui.selectable_value(&mut self.settings.default_tone_mapper, ToneMapperChoice::Sigmoid, "Sigmoid");
                                                                    ui.selectable_value(&mut self.settings.default_tone_mapper, ToneMapperChoice::Neutral, "Neutral");
                                                                });
                                                            if self.settings.default_tone_mapper != prev_tm {
                                                                changed = true;
                                                            }
                                                        });
                                                    });
                                                });
                                            }
                                            SettingsTab::Performance => {
                                                ui.label(RichText::new("Performance").strong().size(18.0));
                                                ui.label(RichText::new("Balance 1:1 editing sharpness against GPU memory usage.").size(12.0).weak());
                                                ui.add_space(12.0);

                                                card_frame().show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    ui.horizontal(|ui| {
                                                        ui.vertical(|ui| {
                                                            ui.label(RichText::new("Viewport Resolution").strong().size(13.0));
                                                            ui.label(RichText::new("Full Resolution provides pixel-accurate 1:1 sharpness.").size(11.5).weak());
                                                        });
                                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                            let prev_edge = self.settings.proxy_max_edge;
                                                            let label_for = |v: u32| match v {
                                                                0 => "Full Resolution",
                                                                4096 => "High (4096 px)",
                                                                2560 => "Balanced (2560 px)",
                                                                1600 => "Fast (1600 px)",
                                                                _ => "Custom",
                                                            };
                                                            egui::ComboBox::from_id_salt("settings_proxy_res_combo")
                                                                .selected_text(label_for(self.settings.proxy_max_edge))
                                                                .show_ui(ui, |ui| {
                                                                    for val in [0_u32, 4096, 2560, 1600] {
                                                                        ui.selectable_value(&mut self.settings.proxy_max_edge, val, label_for(val));
                                                                    }
                                                                });
                                                            if self.settings.proxy_max_edge != prev_edge {
                                                                changed = true;
                                                                reload_active = true;
                                                            }
                                                        });
                                                    });
                                                });
                                            }
                                        }
                                    });
                            },
                        );
                    });

                    if changed {
                        let _ = save_settings(&self.app_paths, &self.settings);
                    }
                    if reload_active {
                        self.proxy_cache.clear();
                        if let Some(idx) = self.selected_idx {
                            self.select_index(idx);
                        }
                    }
                });
            self.show_settings_modal = open;
        }

        if self.show_about_modal {
            let mut open = self.show_about_modal;
            let about_size = Vec2::new(380.0, 230.0);
            egui::Window::new("About RawSuite: Develop")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .movable(true)
                .default_pos(ctx.content_rect().center() - about_size * 0.5)
                .default_size(about_size)
                .show(&ctx, |ui| {
                    ui.set_min_size(Vec2::new(350.0, 190.0));
                    ui.vertical_centered(|ui| {
                        if let Some(logo) = &self.splash_logo {
                            ui.add(egui::Image::new(logo).fit_to_exact_size(Vec2::splat(64.0)));
                            ui.add_space(8.0);
                        }
                        ui.label(RichText::new("RawSuite: Develop").strong().size(18.0));
                        ui.label(
                            RichText::new("Scene-Referred RAW Photo Editor")
                                .size(12.0)
                                .color(Color32::from_rgb(160, 170, 185)),
                        );
                        ui.add_space(10.0);
                        ui.label(RichText::new("Rakesh Malik © 2026").strong().size(13.0));
                        ui.label(
                            RichText::new("Co-authored by Gemini 4 Hydrogen")
                                .size(12.0)
                                .color(Color32::from_rgb(148, 163, 184)),
                        );
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new(format!("v{} · {}", env!("CARGO_PKG_VERSION"), self.gpu_summary))
                                .size(11.0)
                                .weak(),
                        );
                    });
                });
            self.show_about_modal = open;
        }

        if self.show_export_modal {
            let mut open = self.show_export_modal;
            let mut cancel_clicked = false;
            let mut trigger_export: Option<(ExportFormat, PathBuf)> = None;
            let modal_size = Vec2::new(560.0, 420.0);
            egui::Window::new("Export Image")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .movable(true)
                .default_pos(ctx.content_rect().center() - modal_size * 0.5)
                .default_size(modal_size)
                .show(&ctx, |ui| {
                    ui.set_min_size(Vec2::new(520.0, 360.0));
                    let card = || {
                        egui::Frame::new()
                            .fill(Color32::from_rgb(30, 32, 38))
                            .stroke(Stroke::new(1.0, Color32::from_rgb(50, 54, 64)))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(egui::Margin::symmetric(12, 8))
                    };

                    card().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new("File Format").strong().size(13.0));
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut self.export_dialog.format_kind,
                                ExportFormatKind::Jpeg,
                                "JPEG",
                            );
                            ui.selectable_value(
                                &mut self.export_dialog.format_kind,
                                ExportFormatKind::Png,
                                "PNG",
                            );
                            ui.selectable_value(
                                &mut self.export_dialog.format_kind,
                                ExportFormatKind::Tiff16,
                                "TIFF (16-bit)",
                            );
                        });
                        ui.add_space(6.0);
                        match self.export_dialog.format_kind {
                            ExportFormatKind::Jpeg => {
                                let mut q = self.export_dialog.jpeg_quality as u32;
                                ui.add(
                                    egui::Slider::new(&mut q, 50..=100)
                                        .text("JPEG Quality"),
                                );
                                self.export_dialog.jpeg_quality = q as u8;
                            }
                            ExportFormatKind::Png => {
                                ui.label(
                                    RichText::new("Lossless 8-bit sRGB PNG with full-res develop pipeline.")
                                        .size(11.5)
                                        .weak(),
                                );
                            }
                            ExportFormatKind::Tiff16 => {
                                ui.label(
                                    RichText::new("Lossless 16-bit per channel TIFF for archival & external finishing.")
                                        .size(11.5)
                                        .weak(),
                                );
                            }
                        }
                    });

                    ui.add_space(8.0);
                    card().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new("Destination & Naming").strong().size(13.0));
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut self.export_dialog.target_mode,
                                ExportTargetDirMode::SourceFolder,
                                "Source Folder",
                            );
                            ui.selectable_value(
                                &mut self.export_dialog.target_mode,
                                ExportTargetDirMode::Subfolder,
                                "Subfolder",
                            );
                            ui.selectable_value(
                                &mut self.export_dialog.target_mode,
                                ExportTargetDirMode::SpecificFolder,
                                "Specific Folder",
                            );
                        });
                        ui.add_space(6.0);
                        match self.export_dialog.target_mode {
                            ExportTargetDirMode::SourceFolder => {}
                            ExportTargetDirMode::Subfolder => {
                                ui.horizontal(|ui| {
                                    ui.label("Subfolder:");
                                    ui.add(
                                        egui::TextEdit::singleline(
                                            &mut self.export_dialog.subfolder_template,
                                        )
                                        .hint_text("Exports or {date}")
                                        .desired_width(260.0),
                                    );
                                });
                            }
                            ExportTargetDirMode::SpecificFolder => {
                                ui.horizontal(|ui| {
                                    ui.label("Folder:");
                                    ui.add(
                                        egui::TextEdit::singleline(
                                            &mut self.export_dialog.specific_dir,
                                        )
                                        .hint_text("Choose target directory...")
                                        .desired_width(290.0),
                                    );
                                    if ui.button("Browse...").clicked() {
                                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                            self.export_dialog.specific_dir =
                                                dir.to_string_lossy().to_string();
                                        }
                                    }
                                });
                            }
                        }

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label("Filename:");
                            ui.add(
                                egui::TextEdit::singleline(
                                    &mut self.export_dialog.filename_template,
                                )
                                .hint_text("{name}_develop")
                                .desired_width(260.0),
                            );
                        });
                        ui.label(
                            RichText::new(
                                "Variables: {name} {date} {year} {month} {day} {camera} {iso} {folder}",
                            )
                            .size(10.5)
                            .weak(),
                        );
                    });

                    ui.add_space(8.0);
                    if let Some(loaded) = &self.loaded {
                        let resolved = self.resolve_export_path(&loaded.path);
                        ui.label(
                            RichText::new(format!("Output: {}", resolved.display()))
                                .size(11.5)
                                .color(Color32::from_rgb(148, 163, 184)),
                        );
                        ui.add_space(8.0);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_sized(
                                    Vec2::new(110.0, 28.0),
                                    egui::Button::new(RichText::new("Export").strong()),
                                )
                                .clicked()
                            {
                                let fmt = match self.export_dialog.format_kind {
                                    ExportFormatKind::Jpeg => ExportFormat::Jpeg {
                                        quality: self.export_dialog.jpeg_quality,
                                    },
                                    ExportFormatKind::Png => ExportFormat::Png,
                                    ExportFormatKind::Tiff16 => ExportFormat::Tiff16,
                                };
                                trigger_export = Some((fmt, resolved));
                            }
                            if ui
                                .add_sized(Vec2::new(90.0, 28.0), egui::Button::new("Cancel"))
                                .clicked()
                            {
                                cancel_clicked = true;
                            }
                        });
                    } else {
                        ui.label(RichText::new("No image loaded.").weak());
                    }
                });
            if cancel_clicked {
                open = false;
            }
            self.show_export_modal = open;
            if let Some((fmt, out_path)) = trigger_export {
                if self.export_current_to_path(fmt, &out_path) {
                    self.show_export_modal = false;
                }
            }
        }

        if let Some(toast) = &self.toast {
            if Instant::now() < toast.expires_at {
                egui::Area::new(egui::Id::unique("rawsuite_develop_toast"))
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

impl RawSuiteDevelopApp {
    fn render_tab_strip(&mut self, ui: &mut egui::Ui) {
        let mut switch_to: Option<usize> = None;
        let mut close_idx: Option<usize> = None;
        let mut new_tab_folder: Option<PathBuf> = None;

        ui.horizontal(|ui| {
            let tab_count = self.tabs.len();
            for i in 0..tab_count {
                let is_active = i == self.active_tab_idx;
                let title = if is_active {
                    self.current_folder
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .and_then(|n| n.to_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or("Workspace")
                        .to_string()
                } else {
                    self.tabs[i].title.clone()
                };
                let scanning = if is_active {
                    self.is_folder_scanning
                } else {
                    self.tabs[i].is_scanning
                };

                egui::Frame::new()
                    .fill(if is_active {
                        Color32::from_rgb(42, 62, 92)
                    } else {
                        Color32::from_rgb(28, 30, 36)
                    })
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(egui::Margin::symmetric(8, 3))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if scanning {
                                ui.add(egui::Spinner::new().size(11.0));
                            }
                            let lbl = RichText::new(title).size(11.5).color(if is_active {
                                Color32::WHITE
                            } else {
                                Color32::from_rgb(185, 192, 204)
                            });
                            if ui.add(egui::Button::new(lbl).frame(false)).clicked() {
                                switch_to = Some(i);
                            }
                            if tab_count > 1
                                && ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("×").size(12.0).weak(),
                                        )
                                        .frame(false),
                                    )
                                    .clicked()
                            {
                                close_idx = Some(i);
                            }
                        });
                    });
            }

            if ui
                .button("+")
                .on_hover_text("Open folder in new tab")
                .clicked()
            {
                new_tab_folder = rfd::FileDialog::new().pick_folder();
            }
        });

        if let Some(idx) = switch_to {
            self.activate_tab(idx);
        }
        if let Some(idx) = close_idx {
            self.close_tab(idx);
        }
        if let Some(folder) = new_tab_folder {
            self.open_folder_tab(&folder, None, true);
        }
    }

    fn sync_ui_state(&mut self, ctx: &egui::Context, force_save: bool) {
        let mut next = self.ui_state.clone();
        next.open_folders = self
            .tabs
            .iter()
            .enumerate()
            .filter_map(|(i, t)| {
                if i == self.active_tab_idx {
                    self.current_folder.clone()
                } else {
                    t.folder.clone()
                }
            })
            .collect();
        next.active_tab_index = self.active_tab_idx;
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

impl Drop for RawSuiteDevelopApp {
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
    Some(ctx.load_texture("rawsuite_develop_splash_logo", color_img, egui::TextureOptions::LINEAR))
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
                white_balance: rawsuite_develop_core::WhiteBalance {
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
