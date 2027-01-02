use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::single_instance::{IpcCommand, SingleInstanceGuard};
use chrono::Utc;
use crossbeam_channel::{Receiver, Sender, unbounded};
use eframe::egui::{
    self, Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, TextureHandle, TextureId,
    Vec2,
};
use eframe::egui_wgpu;
use eframe::wgpu;
use lru::LruCache;
use rawsuite_develop_core::{
    AppSettings, BackdropMode, BrushStroke, ColorLabel, CropParams, CropRegion, DevelopParams,
    EditDocument, EditLayer, EditLayerKind, ExportFormatKind, ExportTargetDirMode,
    ExportWindowParams, HistoryStack, MaskKind, MaskLayer, PickFlag, Snapshot, SourceId,
    ToneMapperChoice, UiFilmstripFilter, UiState, UiTabViewportState, UiViewMode,
    WorkingColorSpace, apply_masked_rgb, apply_masked_rgba8, combine_develop_params,
    compress_mask_raster, default_tone_curve, eval_tone_curve, is_supported_ai_denoise_model_id,
    is_supported_ai_sharpen_model_id, output_uv_to_source_uv, rasterize_mask_layer,
    rasterize_mask_layer_for_output_with_center,
};
use rawsuite_develop_gpu::{
    DevelopUniforms, GpuContext, HistogramBins, HistogramCompute, LensBlurPipeline,
    LensBlurUniforms, MaskCompositePipeline, ProxyPipeline, TiledPipeline, create_output_texture,
    upload_xyz_rgba16f, upload_xyz_rgba16f_bytes,
};
use rawsuite_develop_io::{
    AppPaths, ExportFormat, RawDecoder, RawImage, RawlerDecoder, StubDecoder, XmpSidecar,
    compute_source_id, export_image_with_metadata, find_xmp_for_image, is_raw_extension,
    is_supported_image, load_edit_document, load_rawsuite_pick_culling_map, load_settings,
    read_xmp_sidecar, save_edit_document, save_settings, save_ui_state, write_xmp_sidecar,
    xmp_sidecar_path_for,
};

mod ai_auto;
mod ai_worker;
mod cache_maintenance;
mod depth_worker;
mod export_ops;
mod file_ops;
mod filmstrip;
mod folder_tree;
mod fullscreen;
mod icons;
mod inspector;
mod lan_share;
mod mask_worker;
mod shortcuts;
mod shortcuts_ui;
mod tray;
mod updater;
mod viewport;
mod widgets;
mod win_shell;

use widgets::*;

const APP_ICON_512: &[u8] = include_bytes!("../../resources/icons/rawsuite-develop-512.png");
const SPLASH_MIN_DURATION: Duration = Duration::from_millis(1250);
pub(super) const RIGHT_INSPECTOR_MIN_WIDTH: f32 = 376.0;

type FilmstripFilter = UiFilmstripFilter;
type ViewMode = UiViewMode;

fn ai_mask_layers_for_ids(
    mask_ids: &[u64],
    masks: &[MaskLayer],
    feature_name: &str,
) -> Result<Vec<MaskLayer>, String> {
    let mut selected = Vec::with_capacity(mask_ids.len());
    for &mask_id in mask_ids {
        let mask = masks
            .iter()
            .find(|mask| mask.id == mask_id)
            .ok_or_else(|| format!("{feature_name} mask {mask_id} no longer exists."))?;
        if !mask.enabled {
            return Err(format!("{feature_name} mask '{}' is disabled.", mask.label));
        }
        if !matches!(&mask.kind, MaskKind::Brush | MaskKind::AiSelection) {
            return Err(format!(
                "{feature_name} mask '{}' is not a supported brush mask.",
                mask.label
            ));
        }
        if mask.segmentation.is_none() && mask.brush_strokes.is_empty() {
            return Err(format!(
                "{feature_name} mask '{}' is empty; paint its mask or choose Whole image.",
                mask.label
            ));
        }
        selected.push(mask.clone());
    }
    Ok(selected)
}

fn mask_has_active_local_edits(mask: &MaskLayer, default_develop: &DevelopParams) -> bool {
    mask.enabled && mask.local_adjustments_enabled && mask.develop_override != *default_develop
}

#[cfg(test)]
fn ai_denoise_mask_layers(
    params: &rawsuite_develop_core::AiDenoiseParams,
    masks: &[MaskLayer],
) -> Result<Vec<MaskLayer>, String> {
    let ids = params.effective_mask_ids();
    ai_mask_layers_for_ids(&ids, masks, "AI Denoise")
}

fn hash_mask_cache_key(
    masks: &[(&MaskLayer, f32)],
    width: u32,
    height: u32,
    crop: &CropParams,
    rotation_center: Option<[f32; 2]>,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    width.hash(&mut h);
    height.hash(&mut h);
    crop.rotation_degrees.to_bits().hash(&mut h);
    crop.scale_x.to_bits().hash(&mut h);
    crop.scale_y.to_bits().hash(&mut h);
    crop.shear_x.to_bits().hash(&mut h);
    crop.shear_y.to_bits().hash(&mut h);
    if let Some(r) = &crop.region {
        1u8.hash(&mut h);
        r.x.to_bits().hash(&mut h);
        r.y.to_bits().hash(&mut h);
        r.width.to_bits().hash(&mut h);
        r.height.to_bits().hash(&mut h);
    } else {
        0u8.hash(&mut h);
    }
    if let Some(c) = rotation_center {
        1u8.hash(&mut h);
        c[0].to_bits().hash(&mut h);
        c[1].to_bits().hash(&mut h);
    } else {
        0u8.hash(&mut h);
    }
    masks.len().hash(&mut h);
    for &(mask, layer_opacity) in masks {
        mask.id.hash(&mut h);
        std::mem::discriminant(&mask.kind).hash(&mut h);
        mask.invert.hash(&mut h);
        mask.opacity.to_bits().hash(&mut h);
        layer_opacity.to_bits().hash(&mut h);
        mask.segmentation_feather.to_bits().hash(&mut h);
        mask.brush_strokes.len().hash(&mut h);
        for s in &mask.brush_strokes {
            s.radius.to_bits().hash(&mut h);
            s.hardness.to_bits().hash(&mut h);
            s.subtract.hash(&mut h);
            s.points.len().hash(&mut h);
            if let Some(p) = s.points.first() {
                p[0].to_bits().hash(&mut h);
                p[1].to_bits().hash(&mut h);
            }
            if let Some(p) = s.points.last() {
                p[0].to_bits().hash(&mut h);
                p[1].to_bits().hash(&mut h);
            }
        }
        if let Some(g) = &mask.linear_gradient {
            1u8.hash(&mut h);
            g.start[0].to_bits().hash(&mut h);
            g.start[1].to_bits().hash(&mut h);
            g.end[0].to_bits().hash(&mut h);
            g.end[1].to_bits().hash(&mut h);
        } else {
            0u8.hash(&mut h);
        }
        if let Some(g) = &mask.radial_gradient {
            1u8.hash(&mut h);
            g.center[0].to_bits().hash(&mut h);
            g.center[1].to_bits().hash(&mut h);
            g.radius[0].to_bits().hash(&mut h);
            g.radius[1].to_bits().hash(&mut h);
            g.feather.to_bits().hash(&mut h);
        } else {
            0u8.hash(&mut h);
        }
        if let Some(seg) = &mask.segmentation {
            1u8.hash(&mut h);
            seg.width.hash(&mut h);
            seg.height.hash(&mut h);
            seg.compressed_coverage.len().hash(&mut h);
            (seg.compressed_coverage.as_ptr() as usize).hash(&mut h);
            if !seg.compressed_coverage.is_empty() {
                let step = (seg.compressed_coverage.len() / 16).max(1);
                for &b in seg.compressed_coverage.iter().step_by(step) {
                    b.hash(&mut h);
                }
            }
        } else {
            0u8.hash(&mut h);
        }
    }
    h.finish()
}

fn upload_mask_coverage(
    ctx: &GpuContext,
    width: u32,
    height: u32,
    coverage: &[u8],
) -> Result<wgpu::Texture, String> {
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "Mask dimensions overflowed.".to_string())?;
    if width == 0 || height == 0 || coverage.len() != expected_len {
        return Err("Mask coverage dimensions do not match the render target.".into());
    }
    let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rawsuite_develop_mask_coverage"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        coverage,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    Ok(texture)
}

fn combine_output_masks_coverage(
    masks: &[(&MaskLayer, f32)],
    source_w: u32,
    source_h: u32,
    out_w: u32,
    out_h: u32,
    crop: &CropParams,
    rotation_center: Option<[f32; 2]>,
) -> Result<Vec<u8>, String> {
    let mut combined: Option<Vec<u8>> = None;
    for &(mask, opacity) in masks {
        let mut cov = rasterize_mask_layer_for_output_with_center(
            mask,
            source_w,
            source_h,
            out_w,
            out_h,
            crop,
            rotation_center,
        )
        .map_err(|e| e.to_string())?;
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
    Ok(combined.unwrap_or_else(|| vec![0; out_w as usize * out_h as usize]))
}

fn filter_compare_left_layers(
    layers: &[EditLayer],
    selected_ids: &HashSet<u64>,
) -> Vec<EditLayer> {
    if selected_ids.is_empty() {
        return Vec::new();
    }
    layers
        .iter()
        .filter(|layer| layer.enabled && selected_ids.contains(&layer.id))
        .cloned()
        .collect()
}

fn combine_whole_image_develop_layers(layers: &[EditLayer]) -> DevelopParams {
    let mut acc = DevelopParams::default();
    let mut has_base = false;
    for layer in layers {
        if !layer.enabled || !layer.mask_ids.is_empty() {
            continue;
        }
        if let EditLayerKind::Develop(params) = &layer.kind {
            if !has_base {
                acc = params.clone();
                has_base = true;
            } else {
                acc = combine_develop_params(&acc, params);
            }
        }
    }
    acc
}

fn build_ai_pipeline_steps_for_doc(
    doc: &EditDocument,
    has_hardware_gpu: bool,
    settings: &AppSettings,
) -> Result<(Vec<ai_worker::AiPipelineStep>, usize), String> {
    let last_ai_idx = doc.layers.iter().rposition(|layer| {
        layer.enabled
            && match &layer.kind {
                EditLayerKind::AiDenoise(ai) => ai.enabled,
                EditLayerKind::AiSharpen(ai) => ai.enabled,
                EditLayerKind::AiLensBlur(_) => false,
                EditLayerKind::Develop(_) => false,
            }
    });
    let Some(last_ai) = last_ai_idx else {
        return Ok((Vec::new(), 0));
    };
    let mut steps = Vec::new();
    for layer in &doc.layers[..=last_ai] {
        if !layer.enabled {
            continue;
        }
        match &layer.kind {
            EditLayerKind::Develop(params) => {
                let masks: Vec<(MaskLayer, f32)> = layer
                    .mask_ids
                    .iter()
                    .filter_map(|id| {
                        doc.masks
                            .iter()
                            .find(|m| m.id == *id)
                            .map(|m| (m.clone(), layer.mask_opacity(*id)))
                    })
                    .collect();
                if *params != DevelopParams::default()
                    && (layer.mask_ids.is_empty() || !masks.is_empty())
                {
                    steps.push(ai_worker::AiPipelineStep::Develop {
                        params: params.clone(),
                        working_space: settings.working_space,
                        masks,
                    });
                }
            }
            EditLayerKind::AiDenoise(ai) if ai.enabled => {
                if !is_supported_ai_denoise_model_id(&ai.model_id) {
                    return Err(format!(
                        "This edit requires AI model '{}', which is not available in this app version.",
                        ai.model_id
                    ));
                }
                if !ai.strength.is_finite() || !(0.0..=20.0).contains(&ai.strength) {
                    return Err("AI Denoise strength must be between 0 and 2000%.".into());
                }
                let mask_layers =
                    ai_mask_layers_for_ids(&layer.mask_ids, &doc.masks, "AI Denoise")?;
                let masks = mask_layers
                    .into_iter()
                    .map(|m| {
                        let op = layer.mask_opacity(m.id);
                        (m, op)
                    })
                    .collect();
                steps.push(ai_worker::AiPipelineStep::Ai(ai_worker::AiStageEntry {
                    is_sharpen: false,
                    use_gpu: has_hardware_gpu && settings.use_gpu_for_ai_denoise,
                    model_id: ai.model_id.clone(),
                    strength: ai.strength,
                    masks,
                }));
            }
            EditLayerKind::AiSharpen(ai) if ai.enabled => {
                if !is_supported_ai_sharpen_model_id(&ai.model_id) {
                    return Err(format!(
                        "This edit requires AI model '{}', which is not available in this app version.",
                        ai.model_id
                    ));
                }
                if !ai.strength.is_finite() || !(0.0..=5.0).contains(&ai.strength) {
                    return Err("AI Sharpen strength must be between 0 and 500%.".into());
                }
                let mask_layers =
                    ai_mask_layers_for_ids(&layer.mask_ids, &doc.masks, "AI Sharpen")?;
                let masks = mask_layers
                    .into_iter()
                    .map(|m| {
                        let op = layer.mask_opacity(m.id);
                        (m, op)
                    })
                    .collect();
                steps.push(ai_worker::AiPipelineStep::Ai(ai_worker::AiStageEntry {
                    is_sharpen: true,
                    use_gpu: has_hardware_gpu && settings.use_gpu_for_ai_sharpen,
                    model_id: ai.model_id.clone(),
                    strength: ai.strength,
                    masks,
                }));
            }
            _ => {}
        }
    }
    Ok((steps, last_ai + 1))
}

fn mask_layer_revision(mask: Option<&MaskLayer>) -> u64 {
    let Some(mask) = mask else {
        return 0;
    };
    let mut hasher = DefaultHasher::new();
    mask.id.hash(&mut hasher);
    mask.enabled.hash(&mut hasher);
    mask.invert.hash(&mut hasher);
    mask.opacity.to_bits().hash(&mut hasher);
    if let Some(raster) = &mask.segmentation {
        raster.width.hash(&mut hasher);
        raster.height.hash(&mut hasher);
        raster.compressed_coverage.hash(&mut hasher);
    }
    mask.segmentation_model_id.hash(&mut hasher);
    mask.segmentation_feather.to_bits().hash(&mut hasher);
    for stroke in &mask.brush_strokes {
        stroke.subtract.hash(&mut hasher);
        stroke.radius.to_bits().hash(&mut hasher);
        stroke.hardness.to_bits().hash(&mut hasher);
        for point in &stroke.points {
            point[0].to_bits().hash(&mut hasher);
            point[1].to_bits().hash(&mut hasher);
        }
    }
    if let Some(grad) = &mask.linear_gradient {
        for v in [grad.start[0], grad.start[1], grad.end[0], grad.end[1]] {
            v.to_bits().hash(&mut hasher);
        }
    }
    if let Some(rad) = &mask.radial_gradient {
        for v in [rad.center[0], rad.center[1], rad.radius[0], rad.radius[1], rad.feather] {
            v.to_bits().hash(&mut hasher);
        }
    }
    hasher.finish()
}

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
    Rotate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GradientHandleKind {
    LinearStart,
    LinearEnd,
    RadialCenter,
    RadialRadiusX,
    RadialRadiusY,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CageDragKind {
    Corner(usize),
    Edge(usize),
    Rotate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportStatus {
    None,
    Exported,
    Stale,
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
    proxy_upgrade_pending: bool,
    proxy_upgrade_failed: bool,
    input_tex: wgpu::Texture,
    ai_input_tex: Option<wgpu::Texture>,
    output_tex: wgpu::Texture,
    _before_tex: Option<wgpu::Texture>,
    egui_tex_id: Option<TextureId>,
    egui_before_tex_id: Option<TextureId>,
    histogram: HistogramBins,
    dirty_gpu: bool,
    /// Cached `R8Unorm` mask coverage textures keyed by layer ID -> `(inputs_hash, texture)`.
    /// Prevents re-rasterizing and re-uploading masks on every slider drag frame.
    mask_tex_cache: HashMap<u64, (u64, wgpu::Texture)>,
    /// Reusable full-proxy `RGBA16F` scratch textures to avoid allocating 2 textures per layer per frame.
    scratch_local_tex: Option<wgpu::Texture>,
    scratch_comp_a: Option<wgpu::Texture>,
    scratch_comp_b: Option<wgpu::Texture>,
    /// Cached normalized depth map (`(model_id, DepthMap)`) for click-to-focus sampling & GPU upload.
    depth_map: Option<(String, rawsuite_develop_ai::DepthMap)>,
    /// Cached `R8Unorm` depth texture (`(model_id, texture)`) for real-time Lens Blur slider drags.
    depth_tex: Option<(String, wgpu::Texture)>,
    /// Reusable `Rgba8Unorm` scratch texture for Lens Blur compute pass input/output.
    scratch_lens_blur_tex: Option<wgpu::Texture>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExportProgress {
    stage: &'static str,
    completed: usize,
    total: usize,
    stage_started_at: Instant,
}

impl Default for ExportProgress {
    fn default() -> Self {
        Self {
            stage: "Preparing",
            completed: 0,
            total: 0,
            stage_started_at: Instant::now(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ExportBatchScope {
    #[default]
    CurrentImage,
    Selected,
    AllVisible,
    EditedOnly,
    PickedOnly,
}

struct QueuedExportJob {
    format: ExportFormat,
    out_path_buf: PathBuf,
    overwrite_existing: bool,
    ai_upscale_2x: bool,
    use_gpu_for_ai: bool,
    gpu_ctx: GpuContext,
    raw: Option<Arc<RawImage>>,
    source_path: PathBuf,
    ai_steps: Vec<ai_worker::AiPipelineStep>,
    layers: Vec<EditLayer>,
    masks: Vec<MaskLayer>,
    crop: CropParams,
    global_develop: DevelopParams,
    tone_mapper: ToneMapperChoice,
    working_space: WorkingColorSpace,
    tile_size: u32,
    uniforms: Option<DevelopUniforms>,
    cached_depth: Option<rawsuite_develop_ai::DepthMap>,
}

#[derive(PartialEq, Eq)]
struct AiPreviewKey {
    path: PathBuf,
    proxy_w: u32,
    proxy_h: u32,
    region: Option<ai_worker::PreviewRegion>,
    step_keys: Vec<ai_worker::PipelineStepCacheKey>,
}

enum DecodeRequest {
    Load {
        generation: u64,
        path: PathBuf,
        synthetic: bool,
        proxy_max_edge: u32,
        cancel: Arc<AtomicBool>,
    },
    BuildProxy {
        generation: u64,
        path: PathBuf,
        raw: Arc<RawImage>,
        proxy_max_edge: u32,
        build_active: Arc<AtomicBool>,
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
    ProxyBuilt {
        generation: u64,
        path: PathBuf,
        proxy_w: u32,
        proxy_h: u32,
        proxy_xyz: Vec<f32>,
    },
    ProxyFailed {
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
    FullscreenControls,
    Develop,
    Ai,
    Performance,
    Cache,
    Shortcuts,
    FileAssociations,
    Updates,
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
    folder_history: folder_tree::FolderNavHistory,
    viewport: UiTabViewportState,
}

impl FolderTab {
    fn new(id: u64, folder: Option<PathBuf>, viewport: UiTabViewportState) -> Self {
        let title = folder
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("Workspace")
            .to_string();
        let folder_history = folder_tree::FolderNavHistory::with_initial(folder.clone());
        Self {
            id,
            title,
            folder,
            filmstrip: Vec::new(),
            selected_idx: None,
            is_scanning: false,
            scanning_folder_name: None,
            scan_gen: 0,
            folder_history,
            viewport,
        }
    }
}

fn find_tab_viewport(
    tab_viewports: &HashMap<PathBuf, UiTabViewportState>,
    folder: &Path,
) -> Option<UiTabViewportState> {
    tab_viewports
        .get(folder)
        .copied()
        .or_else(|| {
            tab_viewports
                .iter()
                .find(|(path, _)| paths_match(path, folder))
                .map(|(_, viewport)| *viewport)
        })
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
        if let Some(xmp_path) = find_xmp_for_image(&path)
            && let Ok(xmp) = read_xmp_sidecar(&xmp_path)
        {
            rating = xmp.rating.unwrap_or(0);
            pick_flag = xmp.pick_flag.unwrap_or(PickFlag::Unmarked);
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

type ThumbDecodeResult = (u64, PathBuf, Result<(u32, u32, Vec<u8>), String>);

pub struct RawSuiteDevelopApp {
    gpu_ctx: Option<GpuContext>,
    has_hardware_gpu: bool,
    proxy_pipeline: Option<ProxyPipeline>,
    mask_composite: Option<MaskCompositePipeline>,
    lens_blur_pipeline: Option<LensBlurPipeline>,
    hist_compute: Option<HistogramCompute>,
    wgpu_renderer: Option<Arc<eframe::egui::mutex::RwLock<egui_wgpu::Renderer>>>,

    app_paths: AppPaths,
    settings: AppSettings,
    ui_state: UiState,
    ui_state_dirty: bool,
    did_initial_inspector_focus: bool,
    last_ui_save: Instant,

    // Folder & filmstrip (active tab + multi-tab list)
    tabs: Vec<FolderTab>,
    active_tab_idx: usize,
    next_tab_id: u64,
    current_folder: Option<PathBuf>,
    filmstrip: Vec<FilmstripItem>,
    selected_idx: Option<usize>,
    selected_indices: BTreeSet<usize>,
    selection_anchor: Option<usize>,

    // Active image & edit state
    loaded: Option<LoadedImageState>,
    doc: EditDocument,
    doc_dirty: bool,
    history: HistoryStack,
    history_cache: HashMap<PathBuf, HistoryStack>,
    clipboard_develop: Option<DevelopClipboard>,
    file_clipboard: Option<PathBuf>,
    active_drag_group: Option<String>,
    snapshot_name_buf: String,

    // Viewport interaction state
    pan: Vec2,
    minimap_collapsed: bool,
    dragging_split: bool,
    compare_left_layer_ids: HashSet<u64>,
    lan_share: Option<lan_share::LanShareServer>,
    lan_share_renderer: Option<lan_share::LanShareRenderer>,
    lan_share_status: String,
    lan_share_dirty: bool,
    in_lan_share_pass: bool,
    active_fullscreen_screen_key: Option<String>,
    swipe_accum_x: f32,
    swipe_triggered: bool,
    last_wheel_swipe_at: Instant,
    is_fullscreen: bool,
    pending_startup_fullscreen: bool,
    fullscreen_changed_this_frame: bool,
    crop_mode: bool,
    crop_drag: Option<CropDragKind>,
    crop_drag_aspect: Option<f32>,
    crop_fit_pending: bool,
    cage_transform_mode: bool,
    cage_drag: Option<(CageDragKind, Pos2, CropParams)>,
    crop_rotate_start: Option<(Pos2, f32, Option<rawsuite_develop_core::CropRegion>)>,
    rotation_drag_start_region: Option<Option<rawsuite_develop_core::CropRegion>>,
    straighten_mode: bool,
    straighten_drag: Option<(Pos2, Pos2)>,
    gradient_drag: Option<(u64, GradientHandleKind)>,
    pending_mask_combine: Option<(Vec<u64>, bool)>,
    active_curve_point: Option<usize>,
    selected_layer_id: Option<u64>,
    renaming_layer_id: Option<u64>,
    mask_editor_selected: Option<u64>,
    mask_paint_mode: bool,
    mask_segment_mode: bool,
    mask_segment_target_id: Option<u64>,
    mask_segment_path: Vec<[f32; 2]>,
    mask_stroke_active: bool,
    mask_brush_radius: f32,
    mask_brush_feather: f32,
    mask_ai_sensitivity: f32,
    mask_brush_subtract: bool,
    mask_overlay_visible: bool,
    mask_overlay_outline_only: bool,
    hidden_mask_overlays: std::collections::HashSet<u64>,
    mask_overlay_texture: Option<TextureHandle>,
    mask_overlay_key: Option<u64>,

    // Background worker & cache
    decode_tx: Sender<DecodeRequest>,
    decode_rx: Receiver<DecodeResponse>,
    generation: Arc<AtomicU64>,
    active_cancel: Option<Arc<AtomicBool>>,
    proxy_upgrade_active: Arc<AtomicBool>,
    proxy_cache: LruCache<PathBuf, CachedProxy>,
    is_loading: bool,
    ai_tx: Sender<ai_worker::Request>,
    ai_rx: Receiver<ai_worker::Response>,
    ai_generation: Arc<AtomicU64>,
    active_ai_cancel: Option<Arc<AtomicBool>>,
    last_ai_key: Option<AiPreviewKey>,
    pending_ai_key: Option<AiPreviewKey>,
    ai_preview_cooldown_until: Option<Instant>,
    ai_preview_processing: bool,
    ai_preview_cancelled: bool,
    ai_manual_trigger: bool,
    ai_view_region: Option<ai_worker::PreviewRegion>,
    ai_preview_error: Option<String>,
    ai_preview_progress: Option<(&'static str, usize, usize)>,
    ai_preview_started_at: Option<Instant>,
    last_ai_ms: Option<f32>,
    cache_cleanup_tx: Sender<cache_maintenance::Request>,
    cache_cleanup_rx: Receiver<cache_maintenance::Response>,
    cache_cleanup_pending: bool,
    ai_denoise_auto_note: Option<String>,
    ai_sharpen_auto_note: Option<String>,
    mask_raster_cache: HashMap<(u64, u32, u32), Vec<u8>>,
    mask_tx: Sender<mask_worker::Request>,
    mask_rx: Receiver<mask_worker::Response>,
    mask_generation: Arc<AtomicU64>,
    active_mask_cancel: Option<Arc<AtomicBool>>,
    mask_detection_processing: bool,
    mask_detection_error: Option<String>,
    last_mask_detection_ms: Option<f32>,
    depth_tx: Sender<depth_worker::Request>,
    depth_rx: Receiver<depth_worker::Response>,
    depth_generation: Arc<AtomicU64>,
    active_depth_cancel: Option<Arc<AtomicBool>>,
    depth_processing: bool,
    depth_started_at: Option<Instant>,
    depth_error: Option<String>,
    last_depth_ms: Option<f32>,
    lens_blur_visualize_mode: u32,
    focus_point_pick_active: bool,
    decode_started_at: Instant,
    last_decode_ms: Option<f32>,
    last_gpu_ms: Option<f32>,

    // Export worker
    export_tx: Sender<ExportResult>,
    export_rx: Receiver<ExportResult>,
    is_exporting: bool,
    active_exports_count: usize,
    active_export_name: Option<String>,
    active_export_cancel: Option<Arc<AtomicBool>>,
    active_export_cancels: Vec<Arc<AtomicBool>>,
    ai_export_mutex: Arc<std::sync::Mutex<()>>,
    export_queue: VecDeque<QueuedExportJob>,
    export_batch_scope: ExportBatchScope,
    export_started_at: Instant,
    export_progress: Arc<std::sync::Mutex<ExportProgress>>,

    // Filmstrip thumbnails
    thumb_tx: Sender<(u64, PathBuf)>,
    thumb_rx: Receiver<ThumbDecodeResult>,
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

    update_check_started: bool,
    update_busy: bool,
    update_rx: Option<Receiver<updater::UpdateEvent>>,
    update_status: String,
    update_available: Option<updater::ReleaseInfo>,
    show_export_modal: bool,
    show_close_during_export_modal: bool,
    exit_after_export: bool,
    allow_close_with_active_export: bool,
    pending_export_overwrite: Option<(ExportFormat, PathBuf)>,
    pending_trash_paths: Option<Vec<PathBuf>>,
    pending_delete_mask: Option<(u64, String)>,
    pending_clear_sidecar_path: Option<PathBuf>,
    export_dialog: ExportWindowParams,
    settings_tab: SettingsTab,
    shortcut_settings: shortcuts_ui::ShortcutSettingsState,
    dir_tree_cache: HashMap<PathBuf, (Vec<PathBuf>, usize)>,
    dir_tree_pending: HashSet<PathBuf>,
    pending_open_folder: Option<PathBuf>,
    sibling_count_folder: Option<PathBuf>,
    sibling_count_entered_at: Option<Instant>,
    sibling_count_triggered_for: Option<PathBuf>,
    dir_tree_tx: std::sync::mpsc::Sender<(PathBuf, Vec<PathBuf>, usize)>,
    dir_tree_rx: std::sync::mpsc::Receiver<(PathBuf, Vec<PathBuf>, usize)>,
    cached_drive_roots: Vec<folder_tree::DriveRoot>,
    cached_drive_roots_at: Option<Instant>,
    drive_roots_pending: bool,
    drive_roots_tx: std::sync::mpsc::Sender<Vec<folder_tree::DriveRoot>>,
    drive_roots_rx: std::sync::mpsc::Receiver<Vec<folder_tree::DriveRoot>>,
    canon_path_cache: HashMap<PathBuf, PathBuf>,
    scroll_folder_tree_to_active: bool,
    splash_started_at: Instant,
    splash_logo: Option<TextureHandle>,
    icons: icons::Icons,
    gpu_summary: String,

    _instance_guard: Option<SingleInstanceGuard>,
    freeze_watchdog: crate::logging::FreezeWatchdog,
    ipc_rx: Option<Receiver<IpcCommand>>,
    system_tray: Option<tray::SystemTray>,

    toast: Option<Toast>,
}

#[derive(Clone)]
struct DevelopClipboard {
    develop: DevelopParams,
    tone_mapper: ToneMapperChoice,
    layers: Vec<EditLayer>,
}

fn paths_match(a: &Path, b: &Path) -> bool {
    #[cfg(windows)]
    {
        a == b
            || a.as_os_str()
                .to_string_lossy()
                .eq_ignore_ascii_case(&b.as_os_str().to_string_lossy())
    }
    #[cfg(not(windows))]
    {
        a == b
    }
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
        let system_tray =
            match tray::SystemTray::new(&cc.egui_ctx, APP_ICON_512, "RawSuite: Develop") {
                Ok(tray) => Some(tray),
                Err(error) => {
                    log::error!("Could not initialize system tray: {error}");
                    None
                }
            };

        let splash_logo = load_splash_logo(&cc.egui_ctx);

        let (gpu_ctx, wgpu_renderer, gpu_summary) = if let Some(rs) = &cc.wgpu_render_state {
            let ctx =
                GpuContext::from_parts(rs.device.clone(), rs.queue.clone(), rs.adapter.get_info());
            let summary = ctx.summary();
            (Some(ctx), Some(Arc::clone(&rs.renderer)), summary)
        } else {
            (None, None, "Software / Default GPU".to_string())
        };
        let has_hardware_gpu = gpu_ctx.as_ref().is_some_and(GpuContext::has_hardware_gpu);

        let (decode_tx, worker_rx) = unbounded::<DecodeRequest>();
        let (worker_tx, decode_rx) = unbounded::<DecodeResponse>();
        let (export_tx, export_rx) = unbounded::<ExportResult>();
        let (ai_tx, ai_rx) = ai_worker::spawn_worker(cc.egui_ctx.clone());
        let (mask_tx, mask_rx) = mask_worker::spawn_worker(cc.egui_ctx.clone());
        let (depth_tx, depth_rx) = depth_worker::spawn_worker(cc.egui_ctx.clone());
        let (cache_cleanup_tx, cache_cleanup_rx) = cache_maintenance::spawn_worker(
            app_paths.clone(),
            cache_maintenance::CleanupSettings::from(&settings),
            cc.egui_ctx.clone(),
        );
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
                        DecodeRequest::BuildProxy {
                            generation,
                            path,
                            raw,
                            proxy_max_edge,
                            build_active,
                        } => {
                            let response_tx = worker_tx.clone();
                            let repaint_ctx = egui_ctx.clone();
                            let failed_path = path.clone();
                            let failed_build_active = Arc::clone(&build_active);
                            let spawn_result = std::thread::Builder::new()
                                .name("rawsuite-develop-proxy-upgrade".into())
                                .spawn(move || {
                                    let (proxy_w, proxy_h, proxy_xyz) =
                                        raw.build_linear_proxy_xyz(proxy_max_edge);
                                    build_active.store(false, Ordering::Release);
                                    let _ = response_tx.send(DecodeResponse::ProxyBuilt {
                                        generation,
                                        path,
                                        proxy_w,
                                        proxy_h,
                                        proxy_xyz,
                                    });
                                    repaint_ctx.request_repaint();
                                });
                            if let Err(error) = spawn_result {
                                failed_build_active.store(false, Ordering::Release);
                                let _ = worker_tx.send(DecodeResponse::ProxyFailed {
                                    generation,
                                    path: failed_path,
                                    error: format!("Could not start full-resolution preview: {error}"),
                                });
                                egui_ctx.request_repaint();
                            }
                        }
                    }
                }
            })
            .expect("spawn decode worker");

        let (thumb_tx, thumb_worker_rx) = unbounded::<(u64, PathBuf)>();
        let (thumb_worker_tx, thumb_rx) =
            unbounded::<(u64, PathBuf, Result<(u32, u32, Vec<u8>), String>)>();
        let thumb_generation = Arc::new(AtomicU64::new(1));
        let thumb_cache_dir = app_paths.data_dir.join("thumbs");
        let thumb_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(4, 8);
        for worker_idx in 0..thumb_workers {
            let rx = thumb_worker_rx.clone();
            let tx = thumb_worker_tx.clone();
            let thumb_gen = Arc::clone(&thumb_generation);
            let cache_dir = thumb_cache_dir.clone();
            let ctx = cc.egui_ctx.clone();
            std::thread::Builder::new()
                .name(format!("rawsuite-develop-thumb-{worker_idx}"))
                .spawn(move || {
                    while let Ok((req_gen, path)) = rx.recv() {
                        if req_gen != thumb_gen.load(Ordering::SeqCst) {
                            continue;
                        }
                        let res = rawsuite_develop_io::decode_thumbnail_rgba_cached(
                            &path,
                            192,
                            Some(&cache_dir),
                        )
                        .map_err(|e| e.to_string());
                        if req_gen != thumb_gen.load(Ordering::SeqCst) {
                            continue;
                        }
                        let _ = tx.send((req_gen, path, res));
                        ctx.request_repaint();
                    }
                })
                .expect("spawn thumb worker");
        }

        let (folder_tx, folder_rx) = unbounded::<FolderMsg>();

        let export_dialog = ui_state.export_params.clone();
        let start_fullscreen = ui_state.fullscreen;
        let initial_pan = Vec2::new(ui_state.pan[0], ui_state.pan[1]);
        let initial_tab_viewport = UiTabViewportState {
            fit_to_screen: ui_state.fit_to_screen,
            zoom: ui_state.zoom,
            pan: ui_state.pan,
        };
        let mask_overlay_visible = ui_state.mask_overlay_visible;
        let mask_overlay_outline_only = ui_state.mask_overlay_outline_only;
        let dummy_doc = empty_doc(PathBuf::from("synthetic-demo.arw"));

        let (dir_tree_tx, dir_tree_rx) = std::sync::mpsc::channel();
        let (drive_roots_tx, drive_roots_rx) = std::sync::mpsc::channel();
        let freezes_dir = crate::logging::LogDirs::ensure(&app_paths.data_dir).freezes_dir;
        Self {
            gpu_ctx,
            has_hardware_gpu,
            proxy_pipeline: None,
            mask_composite: None,
            lens_blur_pipeline: None,
            hist_compute: None,
            wgpu_renderer,
            app_paths,
            settings,
            update_check_started: false,
            update_busy: false,
            update_rx: None,
            update_status: String::new(),
            update_available: None,
            ui_state,
            ui_state_dirty: false,
            did_initial_inspector_focus: false,
            last_ui_save: Instant::now(),
            tabs: vec![FolderTab::new(1, None, initial_tab_viewport)],
            active_tab_idx: 0,
            next_tab_id: 2,
            current_folder: None,
            filmstrip: Vec::new(),
            selected_idx: None,
            selected_indices: BTreeSet::new(),
            selection_anchor: None,
            loaded: None,
            history: HistoryStack::new(dummy_doc.clone()),
            doc: dummy_doc,
            doc_dirty: false,
            history_cache: HashMap::new(),
            clipboard_develop: None,
            file_clipboard: None,
            active_drag_group: None,
            snapshot_name_buf: String::new(),
            pan: initial_pan,
            minimap_collapsed: false,
            dragging_split: false,
            compare_left_layer_ids: HashSet::new(),
            lan_share: None,
            lan_share_renderer: None,
            lan_share_status: String::new(),
            lan_share_dirty: false,
            in_lan_share_pass: false,
            active_fullscreen_screen_key: None,
            swipe_accum_x: 0.0,
            swipe_triggered: false,
            last_wheel_swipe_at: Instant::now(),
            is_fullscreen: start_fullscreen,
            pending_startup_fullscreen: start_fullscreen,
            fullscreen_changed_this_frame: false,
            crop_mode: false,
            crop_drag: None,
            crop_drag_aspect: None,
            crop_fit_pending: false,
            cage_transform_mode: false,
            cage_drag: None,
            crop_rotate_start: None,
            rotation_drag_start_region: None,
            straighten_mode: false,
            straighten_drag: None,
            gradient_drag: None,
            pending_mask_combine: None,
            active_curve_point: None,
            selected_layer_id: None,
            renaming_layer_id: None,
            mask_editor_selected: None,
            mask_paint_mode: false,
            mask_segment_mode: false,
            mask_segment_target_id: None,
            mask_segment_path: Vec::new(),
            mask_stroke_active: false,
            mask_brush_radius: 0.015,
            mask_brush_feather: 0.0,
            mask_ai_sensitivity: 0.5,
            mask_brush_subtract: false,
            mask_overlay_visible,
            mask_overlay_outline_only,
            hidden_mask_overlays: std::collections::HashSet::new(),
            mask_overlay_texture: None,
            mask_overlay_key: None,
            decode_tx,
            decode_rx,
            generation: Arc::new(AtomicU64::new(1)),
            active_cancel: None,
            proxy_upgrade_active: Arc::new(AtomicBool::new(false)),
            proxy_cache: LruCache::new(NonZeroUsize::new(6).expect("non-zero")),
            is_loading: false,
            ai_tx,
            ai_rx,
            ai_generation: Arc::new(AtomicU64::new(1)),
            active_ai_cancel: None,
            last_ai_key: None,
            pending_ai_key: None,
            ai_preview_cooldown_until: None,
            ai_preview_processing: false,
            ai_preview_cancelled: false,
            ai_manual_trigger: false,
            ai_view_region: None,
            ai_preview_error: None,
            ai_preview_progress: None,
            ai_preview_started_at: None,
            last_ai_ms: None,
            cache_cleanup_tx,
            cache_cleanup_rx,
            cache_cleanup_pending: false,
            ai_denoise_auto_note: None,
            ai_sharpen_auto_note: None,
            mask_raster_cache: HashMap::new(),
            mask_tx,
            mask_rx,
            mask_generation: Arc::new(AtomicU64::new(1)),
            active_mask_cancel: None,
            mask_detection_processing: false,
            mask_detection_error: None,
            last_mask_detection_ms: None,
            depth_tx,
            depth_rx,
            depth_generation: Arc::new(AtomicU64::new(1)),
            active_depth_cancel: None,
            depth_processing: false,
            depth_started_at: None,
            depth_error: None,
            last_depth_ms: None,
            lens_blur_visualize_mode: 0,
            focus_point_pick_active: false,
            decode_started_at: Instant::now(),
            last_decode_ms: None,
            last_gpu_ms: None,
            export_tx,
            export_rx,
            is_exporting: false,
            active_exports_count: 0,
            active_export_name: None,
            active_export_cancel: None,
            active_export_cancels: Vec::new(),
            ai_export_mutex: Arc::new(std::sync::Mutex::new(())),
            export_queue: VecDeque::new(),
            export_batch_scope: ExportBatchScope::CurrentImage,
            export_started_at: Instant::now(),
            export_progress: Arc::new(std::sync::Mutex::new(ExportProgress::default())),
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
            show_close_during_export_modal: false,
            exit_after_export: false,
            allow_close_with_active_export: false,
            pending_export_overwrite: None,
            pending_trash_paths: None,
            pending_delete_mask: None,
            pending_clear_sidecar_path: None,
            export_dialog,
            settings_tab: SettingsTab::General,
            shortcut_settings: shortcuts_ui::ShortcutSettingsState::default(),
            dir_tree_cache: HashMap::new(),
            dir_tree_pending: HashSet::new(),
            pending_open_folder: None,
            sibling_count_folder: None,
            sibling_count_entered_at: None,
            sibling_count_triggered_for: None,
            dir_tree_tx,
            dir_tree_rx,
            cached_drive_roots: Vec::new(),
            cached_drive_roots_at: None,
            drive_roots_pending: false,
            drive_roots_tx,
            drive_roots_rx,
            canon_path_cache: HashMap::new(),
            scroll_folder_tree_to_active: true,
            splash_started_at: Instant::now(),
            splash_logo,
            icons: icons::Icons::load(&cc.egui_ctx),
            gpu_summary,
            _instance_guard: instance_guard,
            freeze_watchdog: crate::logging::FreezeWatchdog::start(
                freezes_dir,
                "RawSuite: Develop",
                env!("CARGO_PKG_VERSION"),
                crate::logging::FREEZE_THRESHOLD,
            ),
            ipc_rx,
            system_tray,
            toast: None,
        }
    }

    fn run_startup_open(&mut self, initial_path: Option<PathBuf>) {
        self.restore_session();
        if let Some(p) = initial_path {
            if p.is_dir() {
                self.open_folder_tab(&p, None, true);
            } else if p.is_file()
                && let Some(parent) = p.parent()
            {
                self.open_folder_tab(parent, Some(&p), true);
            }
        }
    }

    fn restore_session(&mut self) {
        let saved_folders: Vec<PathBuf> = self
            .ui_state
            .open_folders
            .iter()
            .filter(|p| !p.as_os_str().is_empty())
            .cloned()
            .collect();
        let saved_tab_idx = self
            .ui_state
            .active_tab_index
            .min(saved_folders.len().saturating_sub(1));
        let saved_tab_files = self.ui_state.tab_active_files.clone();
        let saved_folder = self.ui_state.open_folder.clone();
        let saved_active = self.ui_state.active_file.clone();
        let saved_files = self.ui_state.open_files.clone();
        let was_demo = self.ui_state.was_synthetic_demo;
        let legacy_tab_viewport = UiTabViewportState {
            fit_to_screen: self.ui_state.fit_to_screen,
            zoom: self.ui_state.zoom,
            pan: [0.0; 2],
        };

        if !saved_folders.is_empty() {
            for (index, folder) in saved_folders.iter().enumerate() {
                let mut viewport = self
                    .tab_viewport_for_folder(folder)
                    .unwrap_or(legacy_tab_viewport);
                if index == saved_tab_idx {
                    viewport.pan = self.ui_state.pan;
                }
                self.ui_state
                    .tab_viewports
                    .insert(folder.clone(), viewport);
            }
            for (i, folder) in saved_folders.iter().enumerate() {
                let pref = saved_tab_files
                    .get(folder)
                    .cloned()
                    .or_else(|| {
                        saved_tab_files
                            .iter()
                            .find(|(k, _)| paths_match(k, folder))
                            .map(|(_, v)| v.clone())
                    })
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
        } else if let Some(folder) = saved_folder.filter(|p| !p.as_os_str().is_empty()) {
            self.open_folder(&folder, saved_active.as_deref());
        } else if !saved_files.is_empty() {
            let existing: Vec<PathBuf> = saved_files
                .into_iter()
                .filter(|p| is_supported_image(p))
                .collect();
            if !existing.is_empty() {
                self.open_file_list(existing, saved_active.as_deref());
            }
        } else if was_demo {
            self.load_synthetic_demo();
        }
    }

    fn save_active_tab_snapshot(&mut self) {
        if self.doc_dirty {
            self.flush_current_doc_to_sidecar(false);
        }
        let viewport = UiTabViewportState {
            fit_to_screen: self.ui_state.fit_to_screen,
            zoom: self.ui_state.zoom,
            pan: [self.pan.x, self.pan.y],
        };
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
            tab.viewport = viewport;
        }
    }

    fn load_tab_into_active(&mut self, idx: usize) {
        self.active_tab_idx = idx;
        self.scroll_folder_tree_to_active = true;
        let mut viewport = None;
        if let Some(tab) = self.tabs.get_mut(idx) {
            self.current_folder = tab.folder.clone();
            self.filmstrip = std::mem::take(&mut tab.filmstrip);
            self.selected_idx = tab.selected_idx;
            self.is_folder_scanning = tab.is_scanning;
            self.scanning_folder_name = tab.scanning_folder_name.take();
            viewport = Some(tab.viewport);
        }
        if let Some(viewport) = viewport {
            self.ui_state.fit_to_screen = viewport.fit_to_screen;
            self.ui_state.zoom = viewport.zoom;
            self.pan = Vec2::new(viewport.pan[0], viewport.pan[1]);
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

    fn tab_viewport_for_folder(&self, folder: &Path) -> Option<UiTabViewportState> {
        find_tab_viewport(&self.ui_state.tab_viewports, folder)
    }

    fn open_folder_tab(&mut self, folder: &Path, preferred_file: Option<&Path>, activate: bool) {
        // Compare paths lexically to avoid blocking the UI thread on
        // canonicalize() when a folder resides on a sleeping external drive.
        let active_matches = self
            .current_folder
            .as_ref()
            .is_some_and(|p| paths_match(p, folder));
        if active_matches {
            if activate {
                if let Some(pref) = preferred_file
                    && !self.is_folder_scanning
                    && let Some(idx) = find_filmstrip_index(&self.filmstrip, pref)
                {
                    self.select_index(idx);
                    return;
                }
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
                .is_some_and(|p| paths_match(p, folder));
            matches.then_some(i)
        }) {
            if activate {
                self.activate_tab(existing_idx);
                if let Some(pref) = preferred_file {
                    if !self.is_folder_scanning
                        && let Some(idx) = find_filmstrip_index(&self.filmstrip, pref)
                    {
                        self.select_index(idx);
                        return;
                    }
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
            if let Some(viewport) = self.tab_viewport_for_folder(folder) {
                if let Some(tab) = self.tabs.get_mut(self.active_tab_idx) {
                    tab.viewport = viewport;
                }
                self.ui_state.fit_to_screen = viewport.fit_to_screen;
                self.ui_state.zoom = viewport.zoom;
                self.pan = Vec2::new(viewport.pan[0], viewport.pan[1]);
            }
            self.open_folder(folder, preferred_file);
            return;
        }

        let new_id = self.next_tab_id;
        self.next_tab_id += 1;
        let viewport = self
            .tab_viewport_for_folder(folder)
            .unwrap_or_default();
        let new_tab = FolderTab::new(new_id, Some(folder.to_path_buf()), viewport);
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

    pub(super) fn copy_develop_settings(&mut self) {
        self.doc.ensure_layers();
        self.clipboard_develop = Some(DevelopClipboard {
            develop: self.doc.develop.clone(),
            tone_mapper: self.doc.tone_mapper,
            layers: self.doc.layers.clone(),
        });
        let has_denoise = self.doc.layers.iter().any(|l| {
            matches!(&l.kind, EditLayerKind::AiDenoise(ai) if l.enabled && ai.enabled)
        }) || self.doc.develop.ai_denoise.enabled;
        let has_sharpen = self.doc.layers.iter().any(|l| {
            matches!(&l.kind, EditLayerKind::AiSharpen(ai) if l.enabled && ai.enabled)
        }) || self.doc.develop.ai_sharpen.enabled;
        let mut extras = Vec::new();
        if has_denoise {
            extras.push("AI Denoise");
        }
        if has_sharpen {
            extras.push("AI Sharpen");
        }
        let msg = if extras.is_empty() {
            format!("Copied develop settings ({} layer(s))", self.doc.layers.len())
        } else {
            format!(
                "Copied develop settings ({} layer(s), {})",
                self.doc.layers.len(),
                extras.join(" + ")
            )
        };
        self.show_toast(msg, false);
    }

    pub(super) fn paste_develop_settings(&mut self) {
        let Some(clip) = self.clipboard_develop.clone() else {
            return;
        };
        self.doc.develop = clip.develop;
        self.doc.tone_mapper = clip.tone_mapper;
        // Strip source-image mask references so pasted layers apply cleanly to
        // the target image without dangling mask IDs.
        let mut next_layers = clip.layers;
        let mut next_id = self.doc.layers.iter().map(|l| l.id).max().unwrap_or(0).saturating_add(1);
        for layer in &mut next_layers {
            layer.id = next_id;
            next_id = next_id.saturating_add(1);
            layer.mask_ids.clear();
            layer.mask_opacities.clear();
            match &mut layer.kind {
                EditLayerKind::AiDenoise(ai) => {
                    ai.mask_id = None;
                    ai.mask_ids.clear();
                    ai.enabled = layer.enabled;
                }
                EditLayerKind::AiSharpen(ai) => {
                    ai.mask_id = None;
                    ai.mask_ids.clear();
                    ai.enabled = layer.enabled;
                }
                EditLayerKind::AiLensBlur(ai) => {
                    ai.mask_id = None;
                    ai.mask_ids.clear();
                    ai.enabled = layer.enabled;
                }
                EditLayerKind::Develop(_) => {}
            }
        }
        self.doc.layers = next_layers;
        self.selected_layer_id = self.doc.layers.first().map(|l| l.id);
        self.sync_legacy_from_layers();
        self.mark_dirty_and_push_history_labeled(None, Some("Paste Develop Settings"));
        self.show_toast("Pasted develop settings (incl. AI Denoise/Sharpen)", false);
    }

    fn show_toast(&mut self, message: impl Into<String>, is_error: bool) {
        self.toast = Some(Toast {
            message: message.into(),
            is_error,
            expires_at: Instant::now() + Duration::from_secs(4),
        });
    }

    fn open_folder(&mut self, folder: &Path, preferred_file: Option<&Path>) {
        self.open_folder_with_history(folder, preferred_file, true);
    }

    fn open_folder_with_history(
        &mut self,
        folder: &Path,
        preferred_file: Option<&Path>,
        record_history: bool,
    ) {
        self.scroll_folder_tree_to_active = true;
        if !self.is_folder_scanning {
            let same_folder = self
                .current_folder
                .as_ref()
                .is_some_and(|cur| paths_match(cur, folder));
            if same_folder {
                if let Some(pref) = preferred_file {
                    if let Some(idx) = self
                        .filmstrip
                        .iter()
                        .position(|it| paths_match(&it.path, pref))
                    {
                        self.select_index(idx);
                        return;
                    }
                } else if !self.filmstrip.is_empty() {
                    return;
                }
            }
        }

        self.folder_scan_gen = self.folder_scan_gen.wrapping_add(1);
        self.current_folder = Some(folder.to_path_buf());
        self.is_folder_scanning = true;
        self.scanning_folder_name = folder
            .file_name()
            .and_then(|n| n.to_str())
            .map(ToString::to_string);
        if let Some(tab) = self.tabs.get_mut(self.active_tab_idx) {
            tab.folder = Some(folder.to_path_buf());
            tab.scan_gen = self.folder_scan_gen;
            tab.is_scanning = true;
            if record_history {
                tab.folder_history.push(folder.to_path_buf());
            }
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
                .and_then(|pref| find_filmstrip_index(&self.filmstrip, pref))
                .unwrap_or(0);
            self.select_index(idx);
        } else {
            self.ui_state.active_file = None;
        }
    }

    fn poll_folder_updates(&mut self) {
        let mut auto_open_dir: Option<PathBuf> = None;
        while let Ok((dir, sub, photo_count)) = self.dir_tree_rx.try_recv() {
            self.dir_tree_pending.remove(&dir);
            if self.pending_open_folder.as_ref() == Some(&dir) {
                self.pending_open_folder = None;
                if photo_count > 0 {
                    auto_open_dir = Some(dir.clone());
                }
            }
            self.dir_tree_cache.insert(dir, (sub, photo_count));
        }
        if let Some(dir) = auto_open_dir {
            self.open_folder(&dir, None);
        }
        let ctx = self.egui_ctx.clone();
        self.poll_sibling_folder_counts(&ctx);
        while let Ok(roots) = self.drive_roots_rx.try_recv() {
            self.drive_roots_pending = false;
            self.cached_drive_roots = roots;
            self.cached_drive_roots_at = Some(Instant::now());
        }
        while let Ok(msg) = self.folder_rx.try_recv() {
            match msg {
                FolderMsg::Opened {
                    gen_id,
                    folder,
                    preferred_file,
                    items,
                } => {
                    let is_active_scan = self
                        .tabs
                        .get(self.active_tab_idx)
                        .is_some_and(|t| t.scan_gen == gen_id);
                    if is_active_scan {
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
                            self.show_toast(
                                "No supported RAW or raster images found in folder.",
                                false,
                            );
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
                    let is_active_scan = self
                        .tabs
                        .get(self.active_tab_idx)
                        .is_some_and(|t| t.scan_gen == gen_id);
                    if is_active_scan {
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
        if !self.folder_watch_in_flight
            && self.last_folder_watch.elapsed() >= Duration::from_secs(2)
        {
            self.trigger_folder_watch_scan();
        }
    }

    fn poll_sibling_folder_counts(&mut self, ctx: &egui::Context) {
        const SIBLING_COUNT_DELAY: Duration = Duration::from_secs(5);
        let active = self.current_folder.clone();
        if active != self.sibling_count_folder {
            self.sibling_count_folder = active.clone();
            self.sibling_count_entered_at = active.as_ref().map(|_| Instant::now());
            self.sibling_count_triggered_for = None;
            if let Some(dir) = &active {
                if !self.dir_tree_cache.contains_key(dir) {
                    self.enqueue_dir_info(dir, ctx);
                }
                if let Some(parent) = dir.parent()
                    && !self.dir_tree_cache.contains_key(parent)
                {
                    self.enqueue_dir_info(parent, ctx);
                }
            }
            return;
        }
        let Some(folder) = active else {
            return;
        };
        if self.sibling_count_triggered_for.as_deref() == Some(folder.as_path()) {
            return;
        }
        let Some(entered_at) = self.sibling_count_entered_at else {
            return;
        };
        let elapsed = entered_at.elapsed();
        if elapsed < SIBLING_COUNT_DELAY {
            ctx.request_repaint_after(SIBLING_COUNT_DELAY - elapsed);
            return;
        }
        let Some(parent) = folder.parent() else {
            self.sibling_count_triggered_for = Some(folder);
            return;
        };
        let Some((siblings, _)) = self.dir_tree_cache.get(parent).cloned() else {
            self.enqueue_dir_info(parent, ctx);
            return;
        };
        self.sibling_count_triggered_for = Some(folder);
        for sib in siblings {
            if !self.dir_tree_cache.contains_key(&sib) {
                self.enqueue_dir_info(&sib, ctx);
            }
        }
    }

    pub(super) fn refresh_current_folder(&mut self) {
        self.thumb_textures.clear();
        self.proxy_cache.clear();
        self.thumb_generation.fetch_add(1, Ordering::SeqCst);
        self.folder_watch_in_flight = false;
        self.trigger_folder_watch_scan();
        if let Some(active_path) = self.loaded.as_ref().map(|l| l.path.clone()) {
            self.request_decode(active_path, false);
        }
        self.show_toast("Refreshing folder & thumbnails...", false);
    }

    pub(super) fn request_trash_file(&mut self, path: PathBuf) {
        let targets = if self.selected_indices.len() > 1 {
            let selected_paths: Vec<PathBuf> = self
                .selected_indices
                .iter()
                .filter_map(|&idx| self.filmstrip.get(idx).map(|it| it.path.clone()))
                .collect();
            if selected_paths.contains(&path) {
                selected_paths
            } else {
                vec![path]
            }
        } else {
            vec![path]
        };
        if !targets.is_empty() {
            self.pending_trash_paths = Some(targets);
        }
    }

    fn confirm_delete_mask(&mut self) {
        let Some((id, _label)) = self.pending_delete_mask.take() else {
            return;
        };
        let Some(mask_index) = self.doc.masks.iter().position(|mask| mask.id == id) else {
            return;
        };
        self.doc.masks.remove(mask_index);
        self.hidden_mask_overlays.remove(&id);
        self.mask_overlay_key = None;
        self.doc.develop.ai_denoise.remove_mask_id(id);
        self.doc.develop.ai_sharpen.remove_mask_id(id);
        for layer in &mut self.doc.layers {
            layer.remove_mask_id(id);
        }
        self.sync_legacy_from_layers();
        if self.mask_editor_selected == Some(id) {
            self.mask_editor_selected = None;
            self.mask_paint_mode = false;
            self.mask_stroke_active = false;
        }
        self.mark_dirty_and_push_history_labeled(None, Some("Delete Mask"));
    }

    fn confirm_clear_sidecar(&mut self) {
        let Some(path) = self.pending_clear_sidecar_path.take() else {
            return;
        };
        let removed = match file_ops::remove_sidecars_for_image(&path) {
            Ok(n) => n,
            Err(err) => {
                self.show_toast(err, true);
                return;
            }
        };
        self.clear_in_memory_edits_for_path(&path);
        let filename = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image");
        if removed > 0 {
            self.show_toast(
                format!("Cleared history and moved {removed} sidecar(s) for {filename} to Trash"),
                false,
            );
        } else {
            self.show_toast(format!("Cleared edits and history for {filename}"), false);
        }
    }

    fn clear_in_memory_edits_for_path(&mut self, path: &Path) {
        self.end_drag_if_any();
        self.cancel_mask_detection();
        self.history_cache.remove(path);

        if self.doc.source_path == path {
            let source_id = compute_source_id(path).unwrap_or(SourceId {
                filename: path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("unknown")
                    .to_string(),
                file_size: 0,
                partial_hash: [0; 16],
            });
            let mut fresh = EditDocument::new(path.to_path_buf(), source_id);
            fresh.tone_mapper = self.default_tone_mapper_for_path(path);
            fresh.ensure_layers();
            self.doc = fresh.clone();
            self.history = HistoryStack::new(fresh);
            self.ensure_selected_layer();
            self.doc_dirty = false;
            self.active_drag_group = None;
            self.hidden_mask_overlays.clear();
            self.mask_overlay_key = None;
            self.mask_editor_selected = None;
            self.mask_paint_mode = false;
            self.mask_stroke_active = false;
            if let Some(loaded) = &mut self.loaded {
                loaded.dirty_gpu = true;
            }
        }

        for item in &mut self.filmstrip {
            if item.path == path {
                item.rating = 0;
                item.pick_flag = PickFlag::Unmarked;
                item.has_edits = false;
                item.export_status = ExportStatus::None;
            }
        }
    }

    fn confirm_trash_file(&mut self) {
        let Some(paths) = self.pending_trash_paths.take() else {
            return;
        };
        if paths.is_empty() {
            return;
        }
        let total = paths.len();
        let mut moved_paths: HashSet<PathBuf> = HashSet::new();
        let mut first_moved_idx: Option<usize> = None;
        let mut last_err: Option<String> = None;
        let mut moved_count = 0usize;
        let mut failed_count = 0usize;

        for path in &paths {
            match file_ops::trash_file_with_sidecars(path) {
                Ok(()) => {
                    moved_count += 1;
                    self.thumb_textures.remove(path);
                    if let Ok(canon) = path.canonicalize() {
                        self.thumb_textures.remove(&canon);
                    }
                    if let Some(idx) = self.filmstrip.iter().position(|it| &it.path == path) {
                        first_moved_idx = Some(first_moved_idx.map_or(idx, |m| m.min(idx)));
                    }
                    moved_paths.insert(path.clone());
                }
                Err(err) => {
                    failed_count += 1;
                    last_err = Some(err);
                }
            }
        }

        if moved_count == 0 {
            if let Some(err) = last_err {
                self.show_toast(err, true);
            }
            return;
        }

        let active_was_removed = self
            .selected_idx
            .and_then(|idx| self.filmstrip.get(idx))
            .is_some_and(|it| moved_paths.contains(&it.path));
        self.filmstrip.retain(|it| !moved_paths.contains(&it.path));
        self.ui_state.open_files = self.filmstrip.iter().map(|it| it.path.clone()).collect();
        self.ui_state_dirty = true;
        self.selected_indices.clear();

        if self.filmstrip.is_empty() {
            self.selected_idx = None;
            self.loaded = None;
            self.free_loaded_egui_textures();
            self.ui_state.active_file = None;
            self.invalidate_ai_preview();
        } else if active_was_removed {
            let next_idx = first_moved_idx
                .unwrap_or(0)
                .min(self.filmstrip.len() - 1);
            self.selected_idx = None;
            self.selected_indices.insert(next_idx);
            self.select_index(next_idx);
        } else if let Some(active_path) = self.loaded.as_ref().map(|l| l.path.clone())
            && let Some(new_idx) = self.filmstrip.iter().position(|it| it.path == active_path)
        {
            self.selected_idx = Some(new_idx);
            self.selected_indices.insert(new_idx);
        }

        if total == 1 && failed_count == 0 {
            let filename = paths[0]
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("file");
            self.show_toast(format!("Moved {filename} to Trash"), false);
        } else if failed_count > 0 {
            self.show_toast(
                format!("Moved {moved_count} of {total} image(s) to Trash ({failed_count} failed)"),
                true,
            );
        } else {
            self.show_toast(format!("Moved {moved_count} image(s) to Trash"), false);
        }
    }

    fn trigger_folder_watch_scan(&mut self) {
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
        if !self.selected_indices.contains(&idx) {
            self.selected_indices.clear();
            self.selected_indices.insert(idx);
            self.selection_anchor = Some(idx);
        }
        self.scroll_filmstrip_to_selected = true;
        self.ui_state.active_file = Some(item.path.clone());
        if let Some(folder) = &self.current_folder {
            let canon = folder.canonicalize().unwrap_or_else(|_| folder.clone());
            self.ui_state
                .tab_active_files
                .insert(canon, item.path.clone());
        }
        self.ui_state.was_synthetic_demo = false;
        self.ui_state_dirty = true;
        self.export_dialog.ai_upscale_2x = false;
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
        self.doc.ensure_layers();
        self.ensure_selected_layer();
        self.doc_dirty = false;
        self.history = if let Some(cached_hist) = self.history_cache.get(&doc.source_path).cloned()
        {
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
            orig.tone_mapper = self.default_tone_mapper_for_path(&doc.source_path);
            HistoryStack::from_parts(
                vec![orig, doc],
                vec![
                    "Original (Unedited)".to_string(),
                    "Saved Sidecar".to_string(),
                ],
                1,
            )
        } else {
            HistoryStack::new(doc)
        };
        self.request_decode(demo_path, true);
    }

    fn load_image_document(&mut self, path: &Path) {
        let mut doc = match load_edit_document(path) {
            Ok(Some(mut existing)) => {
                // Keep sidecars portable when an image + sidecar are copied or moved to another folder.
                existing.source_path = path.to_path_buf();
                existing
            }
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
                d.tone_mapper = self.default_tone_mapper_for_path(path);
                d
            }
        };

        if let Some(xmp_path) = find_xmp_for_image(path)
            && let Ok(xmp) = read_xmp_sidecar(&xmp_path)
        {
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

        self.doc = doc.clone();
        self.doc.ensure_layers();
        self.ensure_selected_layer();
        self.doc_dirty = false;
        self.history = if let Some(cached_hist) = self.history_cache.get(&doc.source_path).cloned()
        {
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
            orig.tone_mapper = self.default_tone_mapper_for_path(&doc.source_path);
            HistoryStack::from_parts(
                vec![orig, doc],
                vec![
                    "Original (Unedited)".to_string(),
                    "Saved Sidecar".to_string(),
                ],
                1,
            )
        } else {
            HistoryStack::new(doc)
        };
        self.active_drag_group = None;
    }

    fn request_decode(&mut self, path: PathBuf, synthetic: bool) {
        self.cancel_mask_detection();
        self.cancel_depth_estimation();
        self.depth_error = None;
        if let Some(prev_cancel) = self.active_cancel.take() {
            prev_cancel.store(true, Ordering::Relaxed);
        }
        let gen_id = self.generation.fetch_add(1, Ordering::SeqCst) + 1;

        if !synthetic && let Some(cached) = self.proxy_cache.get(&path) {
            let raw = Arc::clone(&cached.raw);
            let pw = cached.proxy_w;
            let ph = cached.proxy_h;
            let xyz = cached.proxy_xyz.clone();
            self.install_loaded_proxy(path, raw, pw, ph, &xyz);
            self.is_loading = false;
            return;
        }

        let cancel = Arc::new(AtomicBool::new(false));
        self.active_cancel = Some(Arc::clone(&cancel));
        self.is_loading = true;
        self.decode_started_at = Instant::now();
        let gpu_max_edge = self
            .gpu_ctx
            .as_ref()
            .map(|ctx| ctx.device.limits().max_texture_dimension_2d)
            .unwrap_or(16_384);
        let proxy_max_edge = if self.settings.proxy_max_edge == 0 {
            gpu_max_edge
        } else {
            self.settings.proxy_max_edge.min(gpu_max_edge)
        };

        let _ = self.decode_tx.send(DecodeRequest::Load {
            generation: gen_id,
            path,
            synthetic,
            proxy_max_edge,
            cancel,
        });
    }

    fn request_full_resolution_proxy(&mut self) {
        let Some((path, raw, pending)) = self.loaded.as_ref().map(|loaded| {
            (
                loaded.path.clone(),
                Arc::clone(&loaded.raw),
                loaded.proxy_upgrade_pending
                    || loaded.proxy_upgrade_failed
                    || (loaded.proxy_w >= loaded.raw.width
                        && loaded.proxy_h >= loaded.raw.height),
            )
        }) else {
            return;
        };
        if pending {
            return;
        }
        let Some(gpu_ctx) = &self.gpu_ctx else {
            return;
        };
        if self
            .proxy_upgrade_active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        if let Some(loaded) = &mut self.loaded {
            loaded.proxy_upgrade_pending = true;
        }
        let generation = self.generation.load(Ordering::Acquire);
        let request = DecodeRequest::BuildProxy {
            generation,
            path,
            raw,
            proxy_max_edge: gpu_ctx.device.limits().max_texture_dimension_2d,
            build_active: Arc::clone(&self.proxy_upgrade_active),
        };
        if let Err(error) = self.decode_tx.send(request) {
            self.proxy_upgrade_active.store(false, Ordering::Release);
            if let Some(loaded) = &mut self.loaded {
                loaded.proxy_upgrade_pending = false;
                loaded.proxy_upgrade_failed = true;
            }
            self.show_toast(format!("Full-resolution preview worker unavailable: {error}"), true);
        }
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
                DecodeResponse::ProxyBuilt {
                    generation,
                    path,
                    proxy_w,
                    proxy_h,
                    proxy_xyz,
                } => {
                    if generation != current_gen
                        || self.loaded.as_ref().map(|loaded| &loaded.path) != Some(&path)
                    {
                        continue;
                    }
                    self.install_upgraded_proxy(path, proxy_w, proxy_h, &proxy_xyz);
                }
                DecodeResponse::ProxyFailed {
                    generation,
                    path,
                    error,
                } => {
                    if generation != current_gen
                        || self.loaded.as_ref().map(|loaded| &loaded.path) != Some(&path)
                    {
                        continue;
                    }
                    if let Some(loaded) = &mut self.loaded {
                        loaded.proxy_upgrade_pending = false;
                        loaded.proxy_upgrade_failed = true;
                    }
                    self.show_toast(
                        format!("Full-resolution preview failed for {}: {error}", path.display()),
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
            proxy_upgrade_pending: false,
            proxy_upgrade_failed: false,
            input_tex,
            ai_input_tex: None,
            output_tex,
            _before_tex: before_tex,
            egui_tex_id,
            egui_before_tex_id,
            histogram: HistogramBins::default(),
            dirty_gpu: true,
            mask_tex_cache: HashMap::new(),
            scratch_local_tex: None,
            scratch_comp_a: None,
            scratch_comp_b: None,
            depth_map: None,
            depth_tex: None,
            scratch_lens_blur_tex: None,
        });
        let auto_lb_model = self.doc.layers.iter().find_map(|l| match &l.kind {
            EditLayerKind::AiLensBlur(lb) if l.enabled && lb.enabled => Some(lb.model_id.clone()),
            _ => None,
        });
        if let Some(model_id) = auto_lb_model {
            self.request_depth_estimation(model_id, false);
        }
    }

    fn install_upgraded_proxy(
        &mut self,
        path: PathBuf,
        proxy_w: u32,
        proxy_h: u32,
        proxy_xyz: &[f32],
    ) {
        let Some((old_w, old_h)) = self.loaded.as_ref().and_then(|loaded| {
            (loaded.path == path).then_some((loaded.proxy_w, loaded.proxy_h))
        }) else {
            return;
        };
        if proxy_w <= old_w && proxy_h <= old_h {
            if let Some(loaded) = &mut self.loaded {
                loaded.proxy_upgrade_pending = false;
                loaded.proxy_upgrade_failed = true;
            }
            return;
        }

        let Some(ctx) = self.gpu_ctx.clone() else {
            if let Some(loaded) = &mut self.loaded {
                loaded.proxy_upgrade_pending = false;
                loaded.proxy_upgrade_failed = true;
            }
            return;
        };
        let input_tex = match upload_xyz_rgba16f(&ctx, proxy_xyz, proxy_w, proxy_h) {
            Ok(texture) => texture,
            Err(error) => {
                if let Some(loaded) = &mut self.loaded {
                    loaded.proxy_upgrade_pending = false;
                    loaded.proxy_upgrade_failed = true;
                }
                self.show_toast(
                    format!("Could not upload full-resolution preview: {error}"),
                    true,
                );
                return;
            }
        };
        let output_tex = create_output_texture(&ctx, proxy_w, proxy_h);
        let before_tex = create_output_texture(&ctx, proxy_w, proxy_h);
        if let Some(pipe) = &self.proxy_pipeline {
            let neutral_uniforms = DevelopUniforms::from_params(
                &DevelopParams::default(),
                &CropParams::default(),
                self.doc.tone_mapper,
                self.settings.working_space,
                proxy_w,
                proxy_h,
            );
            pipe.execute(&ctx, &input_tex, &before_tex, &neutral_uniforms);
        }

        self.invalidate_ai_preview();
        self.last_ai_key = None;
        self.pending_ai_key = None;
        self.ai_preview_error = None;
        self.ai_preview_progress = None;
        self.last_ai_ms = None;
        self.free_loaded_egui_textures();
        let (egui_tex_id, egui_before_tex_id) = if let Some(renderer) = &self.wgpu_renderer {
            let mut renderer = renderer.write();
            let output_view = output_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let output_id =
                renderer.register_native_texture(&ctx.device, &output_view, wgpu::FilterMode::Linear);
            let before_view = before_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let before_id =
                renderer.register_native_texture(&ctx.device, &before_view, wgpu::FilterMode::Linear);
            (Some(output_id), Some(before_id))
        } else {
            (None, None)
        };

        if let Some(loaded) = &mut self.loaded {
            loaded.proxy_w = proxy_w;
            loaded.proxy_h = proxy_h;
            loaded.proxy_upgrade_pending = false;
            loaded.input_tex = input_tex;
            loaded.output_tex = output_tex;
            loaded._before_tex = Some(before_tex);
            loaded.egui_tex_id = egui_tex_id;
            loaded.egui_before_tex_id = egui_before_tex_id;
            loaded.ai_input_tex = None;
            loaded.histogram = HistogramBins::default();
            loaded.dirty_gpu = true;
            loaded.mask_tex_cache.clear();
            loaded.scratch_local_tex = None;
            loaded.scratch_comp_a = None;
            loaded.scratch_comp_b = None;
            loaded.depth_tex = None;
            loaded.scratch_lens_blur_tex = None;
        }
    }

    fn invalidate_ai_preview(&mut self) -> u64 {
        if let Some(cancel) = self.active_ai_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
        }
        self.ai_preview_processing = false;
        self.ai_generation.fetch_add(1, Ordering::SeqCst) + 1
    }

    fn cancel_ai_preview(&mut self) {
        if self.active_ai_cancel.is_none() {
            return;
        }
        self.invalidate_ai_preview();
        self.ai_preview_cancelled = true;
        self.ai_preview_error = None;
        self.last_ai_ms = None;
        if let Some(loaded) = &mut self.loaded {
            loaded.ai_input_tex = None;
            loaded.dirty_gpu = true;
        }
    }

    fn start_mask_detection(&mut self, points_uv: Vec<[f32; 2]>, subtract: bool) {
        if points_uv.is_empty() {
            return;
        }
        let Some((path, raw)) = self
            .loaded
            .as_ref()
            .map(|loaded| (loaded.path.clone(), Arc::clone(&loaded.raw)))
        else {
            return;
        };
        let target_mask_id = self
            .mask_segment_target_id
            .filter(|id| self.doc.masks.iter().any(|m| m.id == *id));
        self.cancel_mask_detection();
        let generation = self.mask_generation.fetch_add(1, Ordering::SeqCst) + 1;
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_mask_cancel = Some(Arc::clone(&cancel));
        self.mask_detection_processing = true;
        self.mask_detection_error = None;
        self.last_mask_detection_ms = None;
        let request = mask_worker::Request::SegmentPoints {
            generation,
            path,
            raw,
            proxy_max_edge: 2048,
            points_uv,
            target_mask_id,
            subtract,
            sensitivity: self.mask_ai_sensitivity,
            allow_directml: self.has_hardware_gpu,
            cancel,
        };
        if let Err(error) = self.mask_tx.send(request) {
            self.active_mask_cancel = None;
            self.mask_detection_processing = false;
            self.mask_detection_error = Some(format!("Mask worker is unavailable: {error}"));
        }
    }

    fn start_semantic_mask_detection(&mut self, target: rawsuite_develop_ai::SemanticMaskTarget) {
        if !cfg!(feature = "ai-masking") || !ai_worker::model_availability().semantic_ade20k {
            self.show_toast("Semantic masking model is not included in this build.", true);
            return;
        }
        let Some((path, raw)) = self
            .loaded
            .as_ref()
            .map(|loaded| (loaded.path.clone(), Arc::clone(&loaded.raw)))
        else {
            return;
        };
        self.cancel_mask_detection();
        let generation = self.mask_generation.fetch_add(1, Ordering::SeqCst) + 1;
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_mask_cancel = Some(Arc::clone(&cancel));
        self.mask_detection_processing = true;
        self.mask_detection_error = None;
        self.last_mask_detection_ms = None;
        if let Err(error) = self.mask_tx.send(mask_worker::Request::SegmentSemantic {
            generation,
            path,
            raw,
            proxy_max_edge: 1536,
            target,
            allow_directml: self.has_hardware_gpu,
            cancel,
        }) {
            self.active_mask_cancel = None;
            self.mask_detection_processing = false;
            self.mask_detection_error = Some(format!("Mask worker is unavailable: {error}"));
        }
    }

    fn cancel_mask_detection(&mut self) {
        if let Some(cancel) = self.active_mask_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
            self.mask_generation.fetch_add(1, Ordering::SeqCst);
        }
        self.mask_detection_processing = false;
    }

    fn poll_mask_responses(&mut self) {
        let current_generation = self.mask_generation.load(Ordering::SeqCst);
        while let Ok(response) = self.mask_rx.try_recv() {
            match response {
                mask_worker::Response::Complete {
                    generation,
                    path,
                    width,
                    height,
                    coverage,
                    elapsed_ms,
                    label,
                    model_id,
                    target_mask_id,
                    subtract,
                } => {
                    if generation != current_generation
                        || self.loaded.as_ref().map(|loaded| &loaded.path) != Some(&path)
                    {
                        continue;
                    }
                    if !has_detected_coverage(&coverage) {
                        let msg = format!("No {label} detected in this image.");
                        self.active_mask_cancel = None;
                        self.mask_detection_processing = false;
                        self.mask_detection_error = Some(msg.clone());
                        self.show_toast(msg, true);
                        continue;
                    }
                    if let Some(target_id) = target_mask_id
                        && let Some(mask) = self.doc.masks.iter_mut().find(|m| m.id == target_id)
                    {
                        // Bake existing segmentation/gradient AND brush/eraser strokes into base_cov
                        // so subsequent AI Select add/subtract applies chronologically on top.
                        let base_cov = if mask.segmentation.is_some()
                            || !mask.brush_strokes.is_empty()
                            || matches!(
                                mask.kind,
                                MaskKind::LinearGradient | MaskKind::RadialGradient
                            )
                        {
                            let mut temp = mask.clone();
                            temp.invert = false;
                            temp.opacity = 1.0;
                            rasterize_mask_layer(&temp, width, height)
                                .unwrap_or_else(|_| vec![0u8; (width * height) as usize])
                        } else {
                            vec![0u8; (width * height) as usize]
                        };
                        let merged = combine_ai_mask_coverage(&base_cov, &coverage, subtract);
                        let raster = match compress_mask_raster(width, height, &merged) {
                            Ok(raster) => raster,
                            Err(error) => {
                                self.active_mask_cancel = None;
                                self.mask_detection_processing = false;
                                self.mask_detection_error =
                                    Some(format!("Could not store updated mask: {error}"));
                                continue;
                            }
                        };
                        mask.segmentation = Some(raster);
                        mask.segmentation_model_id = Some(model_id);
                        mask.brush_strokes.clear();
                        if matches!(
                            mask.kind,
                            MaskKind::LinearGradient | MaskKind::RadialGradient | MaskKind::Brush
                        ) {
                            mask.linear_gradient = None;
                            mask.radial_gradient = None;
                            mask.kind = MaskKind::AiSelection;
                        }
                        self.mask_paint_mode = false;
                        self.mask_segment_mode = false;
                        self.mask_segment_target_id = None;
                        self.mask_stroke_active = false;
                        self.mask_overlay_key = None;
                        self.active_mask_cancel = None;
                        self.mask_detection_processing = false;
                        self.mask_detection_error = None;
                        self.last_mask_detection_ms = Some(elapsed_ms);
                        self.mark_dirty_and_push_history_labeled(
                            None,
                            Some(if subtract {
                                "Subtract AI Select from Mask"
                            } else {
                                "Add AI Select to Mask"
                            }),
                        );
                        continue;
                    }
                    let raster = match compress_mask_raster(width, height, &coverage) {
                        Ok(raster) => raster,
                        Err(error) => {
                            self.active_mask_cancel = None;
                            self.mask_detection_processing = false;
                            self.mask_detection_error =
                                Some(format!("Could not store generated mask: {error}"));
                            continue;
                        }
                    };
                    let Some(id) = self
                        .doc
                        .masks
                        .iter()
                        .map(|mask| mask.id)
                        .max()
                        .unwrap_or(0)
                        .checked_add(1)
                    else {
                        self.active_mask_cancel = None;
                        self.mask_detection_processing = false;
                        self.mask_detection_error = Some("No available mask IDs.".into());
                        continue;
                    };
                    self.doc.masks.push(MaskLayer {
                        id,
                        label: if label == "AI Selection" {
                            format!("AI Selection {}", self.doc.masks.len() + 1)
                        } else {
                            label
                        },
                        kind: MaskKind::AiSelection,
                        develop_override: DevelopParams::default(),
                        local_adjustments_enabled: false,
                        enabled: true,
                        brush_strokes: Vec::new(),
                        linear_gradient: None,
                        radial_gradient: None,
                        segmentation: Some(raster),
                        segmentation_model_id: Some(model_id),
                        segmentation_feather: 0.0,
                        invert: false,
                        opacity: 1.0,
                    });
                    self.check_and_select_mask(id);
                    self.mask_paint_mode = false;
                    self.mask_segment_mode = false;
                    self.mask_segment_target_id = None;
                    self.mask_stroke_active = false;
                    self.mask_overlay_key = None;
                    self.active_mask_cancel = None;
                    self.mask_detection_processing = false;
                    self.mask_detection_error = None;
                    self.last_mask_detection_ms = Some(elapsed_ms);
                    self.mark_dirty_and_push_history_labeled(None, Some("AI Mask Selection"));
                }
                mask_worker::Response::Failed {
                    generation,
                    path,
                    error,
                } => {
                    if generation != current_generation
                        || self.loaded.as_ref().map(|loaded| &loaded.path) != Some(&path)
                    {
                        continue;
                    }
                    self.active_mask_cancel = None;
                    self.mask_detection_processing = false;
                    self.mask_detection_error = Some(error.clone());
                    self.show_toast(format!("Mask segmentation failed: {error}"), true);
                }
            }
        }
    }

    pub(super) fn cancel_depth_estimation(&mut self) {
        if let Some(cancel) = self.active_depth_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
        }
        self.depth_processing = false;
        self.depth_started_at = None;
        self.depth_generation.fetch_add(1, Ordering::SeqCst);
    }

    pub(super) fn cancel_depth_estimation_by_user(&mut self) {
        self.cancel_depth_estimation();
        self.depth_error = Some("Depth estimation cancelled.".to_string());
    }

    pub(super) fn request_depth_estimation(&mut self, model_id: String, force: bool) {
        if !cfg!(feature = "ai-lens-blur")
            || !ai_worker::model_availability().depth_model_available(&model_id)
        {
            if force {
                self.show_toast("Selected depth model is not included in this build.", true);
            }
            return;
        }
        let Some((path, raw, already_cached)) = self.loaded.as_ref().map(|loaded| {
            let cached = loaded
                .depth_map
                .as_ref()
                .is_some_and(|(m, _)| m == &model_id);
            (loaded.path.clone(), Arc::clone(&loaded.raw), cached)
        }) else {
            return;
        };
        if already_cached && !force {
            return;
        }
        if self.depth_processing && !force {
            return;
        }
        self.cancel_depth_estimation();
        let generation = self.depth_generation.fetch_add(1, Ordering::SeqCst) + 1;
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_depth_cancel = Some(Arc::clone(&cancel));
        self.depth_processing = true;
        self.depth_started_at = Some(Instant::now());
        self.depth_error = None;
        let proxy_max_edge = self.settings.proxy_max_edge.clamp(518, 1024);
        let allow_directml = self.has_hardware_gpu;
        let req = depth_worker::Request::EstimateDepth {
            generation,
            path,
            raw,
            proxy_max_edge,
            model_id,
            allow_directml,
            cancel,
        };
        if let Err(err) = self.depth_tx.send(req) {
            self.active_depth_cancel = None;
            self.depth_processing = false;
            self.depth_started_at = None;
            self.depth_error = Some(format!("Depth worker unavailable: {err}"));
        }
    }

    fn poll_depth_responses(&mut self) {
        while let Ok(response) = self.depth_rx.try_recv() {
            let current_generation = self.depth_generation.load(Ordering::SeqCst);
            match response {
                depth_worker::Response::Complete {
                    generation,
                    path,
                    model_id,
                    depth,
                    elapsed_ms,
                } => {
                    if generation != current_generation
                        || self.loaded.as_ref().map(|loaded| &loaded.path) != Some(&path)
                    {
                        continue;
                    }
                    self.active_depth_cancel = None;
                    self.depth_processing = false;
                    self.depth_started_at = None;
                    self.depth_error = None;
                    self.last_depth_ms = Some(elapsed_ms);
                    if let Some(loaded) = &mut self.loaded {
                        loaded.depth_map = Some((model_id.clone(), depth.clone()));
                        loaded.depth_tex = self.gpu_ctx.as_ref().map(|ctx| {
                            let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
                                label: Some("rawsuite_develop_depth_tex"),
                                size: wgpu::Extent3d {
                                    width: depth.width,
                                    height: depth.height,
                                    depth_or_array_layers: 1,
                                },
                                mip_level_count: 1,
                                sample_count: 1,
                                dimension: wgpu::TextureDimension::D2,
                                format: wgpu::TextureFormat::R8Unorm,
                                usage: wgpu::TextureUsages::TEXTURE_BINDING
                                    | wgpu::TextureUsages::COPY_DST,
                                view_formats: &[],
                            });
                            ctx.queue.write_texture(
                                wgpu::TexelCopyTextureInfo {
                                    texture: &tex,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                &depth.values,
                                wgpu::TexelCopyBufferLayout {
                                    offset: 0,
                                    bytes_per_row: Some(depth.width),
                                    rows_per_image: Some(depth.height),
                                },
                                wgpu::Extent3d {
                                    width: depth.width,
                                    height: depth.height,
                                    depth_or_array_layers: 1,
                                },
                            );
                            (model_id, tex)
                        });
                        loaded.dirty_gpu = true;
                    }
                    self.show_toast(format!("Depth map ready ({elapsed_ms:.0} ms)"), false);
                }
                depth_worker::Response::Failed {
                    generation,
                    path,
                    error,
                } => {
                    if generation != current_generation
                        || self.loaded.as_ref().map(|loaded| &loaded.path) != Some(&path)
                    {
                        continue;
                    }
                    self.active_depth_cancel = None;
                    self.depth_processing = false;
                    self.depth_started_at = None;
                    self.depth_error = Some(error.clone());
                    self.show_toast(format!("Depth estimation failed: {error}"), true);
                }
            }
        }
    }

    pub(super) fn sample_depth_at_uv(&self, uv: [f32; 2]) -> Option<f32> {
        let (_, depth) = self.loaded.as_ref()?.depth_map.as_ref()?;
        if depth.width == 0 || depth.height == 0 || depth.values.is_empty() {
            return None;
        }
        let x = ((uv[0].clamp(0.0, 1.0)) * (depth.width - 1) as f32).round() as usize;
        let y = ((uv[1].clamp(0.0, 1.0)) * (depth.height - 1) as f32).round() as usize;
        let idx = y.min(depth.height as usize - 1) * depth.width as usize
            + x.min(depth.width as usize - 1);
        depth.values.get(idx).map(|&v| v as f32 / 255.0)
    }

    fn sync_ai_preview(&mut self) {
        let Some((path, raw, proxy_w, proxy_h)) = self.loaded.as_ref().map(|loaded| {
            (
                loaded.path.clone(),
                Arc::clone(&loaded.raw),
                loaded.proxy_w,
                loaded.proxy_h,
            )
        }) else {
            if self.last_ai_key.take().is_some() || self.active_ai_cancel.is_some() {
                self.invalidate_ai_preview();
                self.ai_preview_error = None;
            }
            return;
        };
        if path != self.doc.source_path {
            if self.last_ai_key.take().is_some() || self.active_ai_cancel.is_some() {
                self.invalidate_ai_preview();
                self.ai_preview_error = None;
                if let Some(loaded) = &mut self.loaded {
                    loaded.ai_input_tex = None;
                    loaded.dirty_gpu = true;
                }
            }
            return;
        }

        self.doc.ensure_layers();
        let (steps, _) =
            match build_ai_pipeline_steps_for_doc(&self.doc, self.has_hardware_gpu, &self.settings)
            {
                Ok(res) => res,
                Err(error) => {
                    self.ai_preview_error = Some(error);
                    return;
                }
            };
        let any_enabled = !steps.is_empty();
        let key = AiPreviewKey {
            path: path.clone(),
            proxy_w,
            proxy_h,
            region: if any_enabled {
                self.ai_view_region
            } else {
                None
            },
            step_keys: steps
                .iter()
                .map(ai_worker::AiPipelineStep::cache_key)
                .collect(),
        };
        if !self.settings.auto_ai_preview && !self.ai_manual_trigger {
            if !any_enabled {
                if self.last_ai_key.take().is_some() || self.active_ai_cancel.is_some() {
                    self.invalidate_ai_preview();
                    self.ai_preview_error = None;
                    if let Some(loaded) = &mut self.loaded {
                        loaded.ai_input_tex = None;
                        loaded.dirty_gpu = true;
                    }
                }
            } else if self.last_ai_key.as_ref().is_some_and(|k| k.path != path) {
                self.last_ai_key = None;
                self.invalidate_ai_preview();
                if let Some(loaded) = &mut self.loaded {
                    loaded.ai_input_tex = None;
                    loaded.dirty_gpu = true;
                }
            }
            return;
        }
        let was_manual = self.ai_manual_trigger;
        self.ai_manual_trigger = false;

        if self.last_ai_key.as_ref() == Some(&key) {
            self.pending_ai_key = None;
            self.ai_preview_cooldown_until = None;
            return;
        }
        if any_enabled && !was_manual {
            const AI_PREVIEW_COOLDOWN: Duration = Duration::from_millis(450);
            if self.pending_ai_key.as_ref() != Some(&key) {
                self.pending_ai_key = Some(key);
                self.ai_preview_cooldown_until = Some(Instant::now() + AI_PREVIEW_COOLDOWN);
                self.invalidate_ai_preview();
                self.ai_preview_cancelled = false;
                self.ai_preview_error = None;
                self.last_ai_ms = None;
                self.egui_ctx.request_repaint_after(AI_PREVIEW_COOLDOWN);
                return;
            }
            if let Some(until) = self.ai_preview_cooldown_until
                && Instant::now() < until
            {
                self.egui_ctx
                    .request_repaint_after(Duration::from_millis(50));
                return;
            }
        }
        self.pending_ai_key = None;
        self.ai_preview_cooldown_until = None;
        self.last_ai_key = Some(key);
        let generation = self.invalidate_ai_preview();
        self.ai_preview_cancelled = false;
        self.ai_preview_error = None;
        self.last_ai_ms = None;
        if !any_enabled {
            if let Some(loaded) = &mut self.loaded {
                loaded.ai_input_tex = None;
                loaded.dirty_gpu = true;
            }
            return;
        }
        let Some(region) = self.ai_view_region else {
            return;
        };

        let cancel = Arc::new(AtomicBool::new(false));
        self.active_ai_cancel = Some(Arc::clone(&cancel));
        self.ai_preview_processing = true;
        self.ai_preview_progress = None;
        self.ai_preview_started_at = Some(Instant::now());
        let request = ai_worker::Request::Process {
            generation,
            path,
            raw,
            demosaic_quality: self.settings.demosaic_quality,
            proxy_max_edge: proxy_w.max(proxy_h),
            region,
            steps,
            cancel,
        };
        if let Err(error) = self.ai_tx.send(request) {
            self.active_ai_cancel = None;
            self.ai_preview_processing = false;
            self.ai_preview_error = Some(format!("AI worker is unavailable: {error}"));
        }
    }

    fn poll_ai_responses(&mut self) {
        let current_generation = self.ai_generation.load(Ordering::SeqCst);
        let gpu_ctx = self.gpu_ctx.clone();
        while let Ok(response) = self.ai_rx.try_recv() {
            match response {
                ai_worker::Response::Progress {
                    generation,
                    stage,
                    completed,
                    total,
                } => {
                    if generation == current_generation {
                        if self.ai_preview_progress.map(|(prev, _, _)| prev) != Some(stage) {
                            self.ai_preview_started_at = Some(Instant::now());
                        }
                        self.ai_preview_progress = Some((stage, completed, total));
                    }
                }
                ai_worker::Response::Complete {
                    generation,
                    path,
                    width,
                    height,
                    xyz_f16_bytes,
                    elapsed_ms,
                } => {
                    if generation != current_generation {
                        continue;
                    }
                    let Some(loaded) = self.loaded.as_ref() else {
                        continue;
                    };
                    if loaded.path != path {
                        continue;
                    }
                    if loaded.proxy_w != width || loaded.proxy_h != height {
                        let error = "AI Denoise preview dimensions did not match the source proxy";
                        self.active_ai_cancel = None;
                        self.ai_preview_processing = false;
                        self.ai_preview_error = Some(error.to_string());
                        self.show_toast(error, true);
                        continue;
                    }
                    let Some(gpu_ctx) = gpu_ctx.as_ref() else {
                        self.active_ai_cancel = None;
                        self.ai_preview_processing = false;
                        self.ai_preview_error =
                            Some("AI Denoise preview requires a GPU renderer.".to_string());
                        continue;
                    };
                    match upload_xyz_rgba16f_bytes(gpu_ctx, xyz_f16_bytes.as_slice(), width, height)
                    {
                        Ok(texture) => {
                            if let Some(loaded) = &mut self.loaded {
                                loaded.ai_input_tex = Some(texture);
                                loaded.dirty_gpu = true;
                            }
                            self.active_ai_cancel = None;
                            self.ai_preview_processing = false;
                            self.ai_preview_progress = None;
                            self.ai_preview_started_at = None;
                            self.ai_preview_error = None;
                            self.last_ai_ms = Some(elapsed_ms);
                        }
                        Err(error) => {
                            let error = error.to_string();
                            self.active_ai_cancel = None;
                            self.ai_preview_processing = false;
                            self.ai_preview_error = Some(error.clone());
                            self.show_toast(
                                format!("AI Denoise preview upload failed: {error}"),
                                true,
                            );
                        }
                    }
                }
                ai_worker::Response::Failed {
                    generation,
                    path,
                    error,
                } => {
                    if generation != current_generation
                        || self.loaded.as_ref().map(|loaded| &loaded.path) != Some(&path)
                    {
                        continue;
                    }
                    self.active_ai_cancel = None;
                    self.ai_preview_processing = false;
                    self.ai_preview_error = Some(error.clone());
                    self.show_toast(format!("AI Denoise preview failed: {error}"), true);
                }
            }
        }
    }

    fn run_gpu_if_dirty(&mut self) {
        let mut local_render_error = None;
        {
            let (Some(ctx), Some(pipe), Some(compositor), Some(loaded)) = (
                &self.gpu_ctx,
                &self.proxy_pipeline,
                &self.mask_composite,
                &mut self.loaded,
            ) else {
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
            let (_, gpu_start_idx) =
                build_ai_pipeline_steps_for_doc(&self.doc, self.has_hardware_gpu, &self.settings)
                    .unwrap_or((Vec::new(), 0));
            let gpu_layers = if self.doc.layers.is_empty() {
                &[][..]
            } else {
                let start = if loaded.ai_input_tex.is_some() {
                    gpu_start_idx.min(self.doc.layers.len())
                } else {
                    0
                };
                &self.doc.layers[start..]
            };
            let base_develop = if self.doc.layers.is_empty() {
                self.doc.develop.clone()
            } else {
                combine_whole_image_develop_layers(gpu_layers)
            };
            let mut uniforms = DevelopUniforms::from_params(
                &base_develop,
                &crop_for_preview,
                self.doc.tone_mapper,
                self.settings.working_space,
                loaded.proxy_w,
                loaded.proxy_h,
            );
            if self.crop_mode
                && let Some(r) = &self.doc.crop.region
            {
                uniforms.rot_center_x = r.x.clamp(0.0, 0.99) + r.width.clamp(0.01, 1.0) * 0.5;
                uniforms.rot_center_y = r.y.clamp(0.0, 0.99) + r.height.clamp(0.01, 1.0) * 0.5;
            }
            if self.ui_state.view_mode == UiViewMode::SplitCompare
                && let Some(before_tex) = &loaded._before_tex
            {
                let compare_crop = if self.ui_state.compare_match_crop {
                    crop_for_preview.clone()
                } else {
                    CropParams::default()
                };
                let left_layers =
                    filter_compare_left_layers(&self.doc.layers, &self.compare_left_layer_ids);
                let left_base = combine_whole_image_develop_layers(&left_layers);
                let use_left_ai_input = loaded.ai_input_tex.is_some()
                    && self
                        .doc
                        .layers
                        .iter()
                        .take(gpu_start_idx)
                        .any(|layer| {
                            layer.enabled
                                && self.compare_left_layer_ids.contains(&layer.id)
                                && !matches!(layer.kind, EditLayerKind::Develop(_))
                        });
                let before_input = if use_left_ai_input {
                    loaded.ai_input_tex.as_ref().unwrap_or(&loaded.input_tex)
                } else {
                    &loaded.input_tex
                };
                let mut before_uniforms = DevelopUniforms::from_params(
                    &left_base,
                    &compare_crop,
                    self.doc.tone_mapper,
                    self.settings.working_space,
                    loaded.proxy_w,
                    loaded.proxy_h,
                );
                if self.crop_mode
                    && self.ui_state.compare_match_crop
                    && let Some(r) = &self.doc.crop.region
                {
                    before_uniforms.rot_center_x =
                        r.x.clamp(0.0, 0.99) + r.width.clamp(0.01, 1.0) * 0.5;
                    before_uniforms.rot_center_y =
                        r.y.clamp(0.0, 0.99) + r.height.clamp(0.01, 1.0) * 0.5;
                }
                let before_mask_rotation_center = self
                    .crop_mode
                    .then_some([before_uniforms.rot_center_x, before_uniforms.rot_center_y]);
                let before_default_develop = DevelopParams::default();
                let before_overlays =
                    self.ui_state.clipping_overlay || self.ui_state.focus_peaking;
                let before_pass_count = if before_overlays { 2 } else { 1 };
                for pass in 0..before_pass_count {
                    let with_overlays = before_overlays && pass == 1;
                    before_uniforms.clipping_overlay =
                        u32::from(with_overlays && self.ui_state.clipping_overlay);
                    before_uniforms.focus_peaking =
                        u32::from(with_overlays && self.ui_state.focus_peaking);
                    pipe.execute(ctx, before_input, before_tex, &before_uniforms);

                    let mut before_composed = None;
                    for layer in left_layers
                        .iter()
                        .filter(|l| l.enabled && !l.mask_ids.is_empty())
                    {
                        let EditLayerKind::Develop(layer_params) = &layer.kind else {
                            continue;
                        };
                        if *layer_params == before_default_develop {
                            continue;
                        }
                        let mask_pairs: Vec<(&MaskLayer, f32)> = layer
                            .mask_ids
                            .iter()
                            .filter_map(|id| {
                                self.doc
                                    .masks
                                    .iter()
                                    .find(|m| m.id == *id)
                                    .map(|m| (m, layer.mask_opacity(*id)))
                            })
                            .collect();
                        if mask_pairs.is_empty() {
                            continue;
                        }
                        let Ok(coverage) = combine_output_masks_coverage(
                            &mask_pairs,
                            loaded.proxy_w,
                            loaded.proxy_h,
                            loaded.proxy_w,
                            loaded.proxy_h,
                            &compare_crop,
                            before_mask_rotation_center,
                        ) else {
                            continue;
                        };
                        let Ok(mask_texture) = upload_mask_coverage(
                            ctx,
                            loaded.proxy_w,
                            loaded.proxy_h,
                            &coverage,
                        ) else {
                            continue;
                        };
                        let local_texture =
                            create_output_texture(ctx, loaded.proxy_w, loaded.proxy_h);
                        let effective_develop = combine_develop_params(&left_base, layer_params);
                        let mut local_uniforms = DevelopUniforms::from_params(
                            &effective_develop,
                            &compare_crop,
                            self.doc.tone_mapper,
                            self.settings.working_space,
                            loaded.proxy_w,
                            loaded.proxy_h,
                        );
                        local_uniforms.crop_rect = before_uniforms.crop_rect;
                        local_uniforms.rotation_rad = before_uniforms.rotation_rad;
                        local_uniforms.rot_center_x = before_uniforms.rot_center_x;
                        local_uniforms.rot_center_y = before_uniforms.rot_center_y;
                        local_uniforms.scale_x = before_uniforms.scale_x;
                        local_uniforms.scale_y = before_uniforms.scale_y;
                        local_uniforms.shear_x = before_uniforms.shear_x;
                        local_uniforms.shear_y = before_uniforms.shear_y;
                        local_uniforms.clipping_overlay = before_uniforms.clipping_overlay;
                        local_uniforms.focus_peaking = before_uniforms.focus_peaking;
                        pipe.execute(ctx, before_input, &local_texture, &local_uniforms);
                        let composite_texture =
                            create_output_texture(ctx, loaded.proxy_w, loaded.proxy_h);
                        compositor.execute(
                            ctx,
                            before_composed.as_ref().unwrap_or(before_tex),
                            &local_texture,
                            &mask_texture,
                            &composite_texture,
                            loaded.proxy_w,
                            loaded.proxy_h,
                        );
                        before_composed = Some(composite_texture);
                    }
                    if let Some(output) = before_composed {
                        let mut encoder =
                            ctx.device
                                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                    label: Some("rawsuite_develop_before_mask_copy"),
                                });
                        encoder.copy_texture_to_texture(
                            output.as_image_copy(),
                            before_tex.as_image_copy(),
                            wgpu::Extent3d {
                                width: loaded.proxy_w,
                                height: loaded.proxy_h,
                                depth_or_array_layers: 1,
                            },
                        );
                        ctx.queue.submit(std::iter::once(encoder.finish()));
                    }
                }
            }

            let overlays_active = self.ui_state.clipping_overlay || self.ui_state.focus_peaking;
            let pass_count = if overlays_active { 2 } else { 1 };
            for pass in 0..pass_count {
                let with_overlays = overlays_active && pass == 1;
                uniforms.clipping_overlay =
                    u32::from(with_overlays && self.ui_state.clipping_overlay);
                uniforms.focus_peaking = u32::from(with_overlays && self.ui_state.focus_peaking);

                let develop_input = loaded.ai_input_tex.as_ref().unwrap_or(&loaded.input_tex);
                pipe.execute(ctx, develop_input, &loaded.output_tex, &uniforms);

                let mut composed_is_a = false;
                let mut has_composed = false;
                let mask_rotation_center = self
                    .crop_mode
                    .then_some([uniforms.rot_center_x, uniforms.rot_center_y]);
                let default_develop = DevelopParams::default();
                let mut active_cache_ids = HashSet::new();

                let ensure_scratch = |slot: &mut Option<wgpu::Texture>| {
                    if slot
                        .as_ref()
                        .is_none_or(|t| t.width() != loaded.proxy_w || t.height() != loaded.proxy_h)
                    {
                        *slot = Some(create_output_texture(ctx, loaded.proxy_w, loaded.proxy_h));
                    }
                };

                if self.doc.layers.is_empty() {
                    for mask in self
                        .doc
                        .masks
                        .iter()
                        .filter(|mask| mask_has_active_local_edits(mask, &default_develop))
                    {
                        let cache_id = u64::MAX.wrapping_sub(mask.id);
                        active_cache_ids.insert(cache_id);
                        let key = hash_mask_cache_key(
                            &[(mask, 1.0)],
                            loaded.proxy_w,
                            loaded.proxy_h,
                            &crop_for_preview,
                            mask_rotation_center,
                        );
                        if loaded
                            .mask_tex_cache
                            .get(&cache_id)
                            .is_none_or(|(k, _)| *k != key)
                        {
                            let coverage = match rasterize_mask_layer_for_output_with_center(
                                mask,
                                loaded.proxy_w,
                                loaded.proxy_h,
                                loaded.proxy_w,
                                loaded.proxy_h,
                                &crop_for_preview,
                                mask_rotation_center,
                            ) {
                                Ok(coverage) => coverage,
                                Err(error) => {
                                    local_render_error = Some(format!(
                                        "Could not render local mask '{}': {error}",
                                        mask.label
                                    ));
                                    break;
                                }
                            };
                            let mask_texture = match upload_mask_coverage(
                                ctx,
                                loaded.proxy_w,
                                loaded.proxy_h,
                                &coverage,
                            ) {
                                Ok(texture) => texture,
                                Err(error) => {
                                    local_render_error = Some(format!(
                                        "Could not render local mask '{}': {error}",
                                        mask.label
                                    ));
                                    break;
                                }
                            };
                            loaded.mask_tex_cache.insert(cache_id, (key, mask_texture));
                        }
                        let mask_texture = &loaded.mask_tex_cache[&cache_id].1;
                        ensure_scratch(&mut loaded.scratch_local_tex);
                        ensure_scratch(&mut loaded.scratch_comp_a);
                        ensure_scratch(&mut loaded.scratch_comp_b);
                        let local_texture = loaded.scratch_local_tex.as_ref().unwrap();
                        let effective_develop =
                            combine_develop_params(&base_develop, &mask.develop_override);
                        let mut local_uniforms = DevelopUniforms::from_params(
                            &effective_develop,
                            &crop_for_preview,
                            self.doc.tone_mapper,
                            self.settings.working_space,
                            loaded.proxy_w,
                            loaded.proxy_h,
                        );
                        local_uniforms.crop_rect = uniforms.crop_rect;
                        local_uniforms.rotation_rad = uniforms.rotation_rad;
                        local_uniforms.rot_center_x = uniforms.rot_center_x;
                        local_uniforms.rot_center_y = uniforms.rot_center_y;
                        local_uniforms.scale_x = uniforms.scale_x;
                        local_uniforms.scale_y = uniforms.scale_y;
                        local_uniforms.shear_x = uniforms.shear_x;
                        local_uniforms.shear_y = uniforms.shear_y;
                        local_uniforms.clipping_overlay = uniforms.clipping_overlay;
                        local_uniforms.focus_peaking = uniforms.focus_peaking;
                        pipe.execute(ctx, develop_input, local_texture, &local_uniforms);
                        let (src_tex, dst_tex, next_is_a) = if !has_composed {
                            (
                                &loaded.output_tex,
                                loaded.scratch_comp_a.as_ref().unwrap(),
                                true,
                            )
                        } else if composed_is_a {
                            (
                                loaded.scratch_comp_a.as_ref().unwrap(),
                                loaded.scratch_comp_b.as_ref().unwrap(),
                                false,
                            )
                        } else {
                            (
                                loaded.scratch_comp_b.as_ref().unwrap(),
                                loaded.scratch_comp_a.as_ref().unwrap(),
                                true,
                            )
                        };
                        compositor.execute(
                            ctx,
                            src_tex,
                            local_texture,
                            mask_texture,
                            dst_tex,
                            loaded.proxy_w,
                            loaded.proxy_h,
                        );
                        composed_is_a = next_is_a;
                        has_composed = true;
                    }
                } else {
                    for layer in gpu_layers
                        .iter()
                        .filter(|l| l.enabled && !l.mask_ids.is_empty())
                    {
                        let EditLayerKind::Develop(layer_params) = &layer.kind else {
                            continue;
                        };
                        if *layer_params == default_develop {
                            continue;
                        }
                        let mask_pairs: Vec<(&MaskLayer, f32)> = layer
                            .mask_ids
                            .iter()
                            .filter_map(|id| {
                                self.doc
                                    .masks
                                    .iter()
                                    .find(|m| m.id == *id)
                                    .map(|m| (m, layer.mask_opacity(*id)))
                            })
                            .collect();
                        if mask_pairs.is_empty() {
                            continue;
                        }
                        active_cache_ids.insert(layer.id);
                        let key = hash_mask_cache_key(
                            &mask_pairs,
                            loaded.proxy_w,
                            loaded.proxy_h,
                            &crop_for_preview,
                            mask_rotation_center,
                        );
                        if loaded
                            .mask_tex_cache
                            .get(&layer.id)
                            .is_none_or(|(k, _)| *k != key)
                        {
                            let coverage = match combine_output_masks_coverage(
                                &mask_pairs,
                                loaded.proxy_w,
                                loaded.proxy_h,
                                loaded.proxy_w,
                                loaded.proxy_h,
                                &crop_for_preview,
                                mask_rotation_center,
                            ) {
                                Ok(coverage) => coverage,
                                Err(error) => {
                                    local_render_error = Some(format!(
                                        "Could not render layer '{}': {error}",
                                        layer.label
                                    ));
                                    break;
                                }
                            };
                            let mask_texture = match upload_mask_coverage(
                                ctx,
                                loaded.proxy_w,
                                loaded.proxy_h,
                                &coverage,
                            ) {
                                Ok(texture) => texture,
                                Err(error) => {
                                    local_render_error = Some(format!(
                                        "Could not render layer '{}': {error}",
                                        layer.label
                                    ));
                                    break;
                                }
                            };
                            loaded.mask_tex_cache.insert(layer.id, (key, mask_texture));
                        }
                        let mask_texture = &loaded.mask_tex_cache[&layer.id].1;
                        ensure_scratch(&mut loaded.scratch_local_tex);
                        ensure_scratch(&mut loaded.scratch_comp_a);
                        ensure_scratch(&mut loaded.scratch_comp_b);
                        let local_texture = loaded.scratch_local_tex.as_ref().unwrap();
                        let effective_develop = combine_develop_params(&base_develop, layer_params);
                        let mut local_uniforms = DevelopUniforms::from_params(
                            &effective_develop,
                            &crop_for_preview,
                            self.doc.tone_mapper,
                            self.settings.working_space,
                            loaded.proxy_w,
                            loaded.proxy_h,
                        );
                        local_uniforms.crop_rect = uniforms.crop_rect;
                        local_uniforms.rotation_rad = uniforms.rotation_rad;
                        local_uniforms.rot_center_x = uniforms.rot_center_x;
                        local_uniforms.rot_center_y = uniforms.rot_center_y;
                        local_uniforms.scale_x = uniforms.scale_x;
                        local_uniforms.scale_y = uniforms.scale_y;
                        local_uniforms.shear_x = uniforms.shear_x;
                        local_uniforms.shear_y = uniforms.shear_y;
                        local_uniforms.clipping_overlay = uniforms.clipping_overlay;
                        local_uniforms.focus_peaking = uniforms.focus_peaking;
                        pipe.execute(ctx, develop_input, local_texture, &local_uniforms);
                        let (src_tex, dst_tex, next_is_a) = if !has_composed {
                            (
                                &loaded.output_tex,
                                loaded.scratch_comp_a.as_ref().unwrap(),
                                true,
                            )
                        } else if composed_is_a {
                            (
                                loaded.scratch_comp_a.as_ref().unwrap(),
                                loaded.scratch_comp_b.as_ref().unwrap(),
                                false,
                            )
                        } else {
                            (
                                loaded.scratch_comp_b.as_ref().unwrap(),
                                loaded.scratch_comp_a.as_ref().unwrap(),
                                true,
                            )
                        };
                        compositor.execute(
                            ctx,
                            src_tex,
                            local_texture,
                            mask_texture,
                            dst_tex,
                            loaded.proxy_w,
                            loaded.proxy_h,
                        );
                        composed_is_a = next_is_a;
                        has_composed = true;
                    }
                }
                if local_render_error.is_none() && has_composed {
                    let output = if composed_is_a {
                        loaded.scratch_comp_a.as_ref().unwrap()
                    } else {
                        loaded.scratch_comp_b.as_ref().unwrap()
                    };
                    let mut encoder =
                        ctx.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("rawsuite_develop_mask_copy"),
                            });
                    encoder.copy_texture_to_texture(
                        output.as_image_copy(),
                        loaded.output_tex.as_image_copy(),
                        wgpu::Extent3d {
                            width: loaded.proxy_w,
                            height: loaded.proxy_h,
                            depth_or_array_layers: 1,
                        },
                    );
                    ctx.queue.submit(Some(encoder.finish()));
                }

                // Execute enabled AI Lens Blur layers (depth-aware bokeh pass) on top of developed output.
                if let Some(lens_blur) = &self.lens_blur_pipeline
                    && let Some((_, depth_tex)) = loaded.depth_tex.as_ref()
                {
                    struct LensBlurPassLayer {
                        id: u64,
                        label: String,
                        params: rawsuite_develop_core::AiLensBlurParams,
                        mask_ids: Vec<u64>,
                        mask_opacities: HashMap<u64, f32>,
                    }
                    let lb_layers: Vec<LensBlurPassLayer> = self
                        .doc
                        .layers
                        .iter()
                        .filter_map(|l| match &l.kind {
                            EditLayerKind::AiLensBlur(lb) if l.enabled && lb.enabled => {
                                Some(LensBlurPassLayer {
                                    id: l.id,
                                    label: l.label.clone(),
                                    params: lb.clone(),
                                    mask_ids: l.mask_ids.clone(),
                                    mask_opacities: l.mask_opacities.clone(),
                                })
                            }
                            _ => None,
                        })
                        .collect();
                    let scale = (loaded.proxy_w.max(loaded.proxy_h) as f32 / 1200.0).max(0.5);
                    for LensBlurPassLayer {
                        id: layer_id,
                        label: layer_label,
                        params: lb,
                        mask_ids,
                        mask_opacities,
                    } in lb_layers
                    {
                        let viz = if pass == 0 {
                            self.lens_blur_visualize_mode
                        } else {
                            0
                        };
                        let amount = (lb.amount / 100.0).clamp(0.0, 1.0);
                        if amount <= 0.001 && viz == 0 {
                            continue;
                        }
                        if loaded.scratch_lens_blur_tex.is_none() {
                            loaded.scratch_lens_blur_tex =
                                Some(create_output_texture(ctx, loaded.proxy_w, loaded.proxy_h));
                        }
                        let scratch_lb = loaded.scratch_lens_blur_tex.as_ref().unwrap();
                        let lb_uniforms = LensBlurUniforms {
                            out_width: loaded.proxy_w,
                            out_height: loaded.proxy_h,
                            amount,
                            focal_depth: lb.focal_depth.clamp(0.0, 1.0),
                            focal_range: lb.focal_range.clamp(0.0, 0.5),
                            bokeh_boost: (lb.bokeh_boost / 100.0).clamp(0.0, 1.0),
                            max_radius_px: 28.0 * scale,
                            sample_count: 32,
                            crop_rect: uniforms.crop_rect,
                            rotation_rad: uniforms.rotation_rad,
                            rot_center_x: uniforms.rot_center_x,
                            rot_center_y: uniforms.rot_center_y,
                            scale_x: uniforms.scale_x,
                            scale_y: uniforms.scale_y,
                            shear_x: uniforms.shear_x,
                            shear_y: uniforms.shear_y,
                            _pad0: 0.0,
                            visualize_mode: viz,
                            _pad1: 0,
                            _pad2: 0,
                            _pad3: 0,
                        };
                        lens_blur.execute(
                            ctx,
                            &loaded.output_tex,
                            depth_tex,
                            scratch_lb,
                            &lb_uniforms,
                        );
                        if !mask_ids.is_empty()
                            && let Some(compositor) = &self.mask_composite
                        {
                            let mask_pairs: Vec<(&MaskLayer, f32)> = mask_ids
                                .iter()
                                .filter_map(|id| {
                                    self.doc
                                        .masks
                                        .iter()
                                        .find(|m| m.id == *id && m.enabled)
                                        .map(|m| {
                                            let opacity = mask_opacities
                                                .get(id)
                                                .copied()
                                                .unwrap_or(1.0)
                                                .clamp(0.0, 1.0);
                                            (m, opacity)
                                        })
                                })
                                .collect();
                            if mask_pairs.is_empty() {
                                // Masks are assigned but none are enabled; skip applying this layer.
                                continue;
                            }
                            active_cache_ids.insert(layer_id);
                            let key = hash_mask_cache_key(
                                &mask_pairs,
                                loaded.proxy_w,
                                loaded.proxy_h,
                                &crop_for_preview,
                                mask_rotation_center,
                            );
                            if loaded.mask_tex_cache.get(&layer_id).map(|(k, _)| *k) != Some(key) {
                                let coverage = match combine_output_masks_coverage(
                                    &mask_pairs,
                                    loaded.proxy_w,
                                    loaded.proxy_h,
                                    loaded.proxy_w,
                                    loaded.proxy_h,
                                    &crop_for_preview,
                                    mask_rotation_center,
                                ) {
                                    Ok(coverage) => coverage,
                                    Err(error) => {
                                        local_render_error = Some(format!(
                                            "Could not render layer '{layer_label}': {error}"
                                        ));
                                        break;
                                    }
                                };
                                let mask_texture = match upload_mask_coverage(
                                    ctx,
                                    loaded.proxy_w,
                                    loaded.proxy_h,
                                    &coverage,
                                ) {
                                    Ok(texture) => texture,
                                    Err(error) => {
                                        local_render_error = Some(format!(
                                            "Could not render layer '{layer_label}': {error}"
                                        ));
                                        break;
                                    }
                                };
                                loaded.mask_tex_cache.insert(layer_id, (key, mask_texture));
                            }
                            let mask_tex = &loaded.mask_tex_cache[&layer_id].1;
                            if loaded.scratch_comp_a.is_none() {
                                loaded.scratch_comp_a = Some(create_output_texture(
                                    ctx,
                                    loaded.proxy_w,
                                    loaded.proxy_h,
                                ));
                            }
                            let dst_tex = loaded.scratch_comp_a.as_ref().unwrap();
                            compositor.execute(
                                ctx,
                                &loaded.output_tex,
                                scratch_lb,
                                mask_tex,
                                dst_tex,
                                loaded.proxy_w,
                                loaded.proxy_h,
                            );
                            let mut enc = ctx.device.create_command_encoder(
                                &wgpu::CommandEncoderDescriptor {
                                    label: Some("rawsuite_develop_lb_mask_copy"),
                                },
                            );
                            enc.copy_texture_to_texture(
                                dst_tex.as_image_copy(),
                                loaded.output_tex.as_image_copy(),
                                wgpu::Extent3d {
                                    width: loaded.proxy_w,
                                    height: loaded.proxy_h,
                                    depth_or_array_layers: 1,
                                },
                            );
                            ctx.queue.submit(Some(enc.finish()));
                            continue;
                        }
                        let mut enc = ctx.device.create_command_encoder(
                            &wgpu::CommandEncoderDescriptor {
                                label: Some("rawsuite_develop_lb_copy"),
                            },
                        );
                        enc.copy_texture_to_texture(
                            scratch_lb.as_image_copy(),
                            loaded.output_tex.as_image_copy(),
                            wgpu::Extent3d {
                                width: loaded.proxy_w,
                                height: loaded.proxy_h,
                                depth_or_array_layers: 1,
                            },
                        );
                        ctx.queue.submit(Some(enc.finish()));
                    }
                }
                loaded
                    .mask_tex_cache
                    .retain(|id, _| active_cache_ids.contains(id));

                // Always compute histogram from the clean (non-overlay) render pass.
                if pass == 0
                    && let Some(hist) = &self.hist_compute
                    && let Ok(bins) =
                        hist.compute(ctx, &loaded.output_tex, loaded.proxy_w, loaded.proxy_h)
                {
                    loaded.histogram = bins;
                }
            }

            self.last_gpu_ms = Some(t0.elapsed().as_secs_f32() * 1000.0);
            loaded.dirty_gpu = false;
            self.lan_share_dirty = true;
        }
        if let Some(error) = local_render_error {
            self.show_toast(error, true);
        }
    }

    fn update_active_filmstrip_status(&mut self) {
        if let Some(idx) = self.selected_idx
            && let Some(item) = self.filmstrip.get_mut(idx)
        {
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

    fn mark_dirty_and_push_history(&mut self, coalesce_group: Option<&str>) {
        self.mark_dirty_and_push_history_labeled(coalesce_group, None);
    }

    fn mark_dirty_and_push_history_labeled(
        &mut self,
        coalesce_group: Option<&str>,
        label: Option<&str>,
    ) {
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
            self.history.push_state_with_label(self.doc.clone(), label);
        }
        if let Some(loaded) = &mut self.loaded {
            loaded.dirty_gpu = true;
        }
    }

    fn ensure_selected_layer(&mut self) {
        self.doc.ensure_layers();
        let valid = self
            .selected_layer_id
            .is_some_and(|id| self.doc.layers.iter().any(|l| l.id == id));
        if !valid {
            self.selected_layer_id = self.doc.layers.first().map(|l| l.id);
        }
    }

    fn sync_legacy_from_layers(&mut self) {
        self.doc.develop = self.doc.effective_base_develop();
        self.doc.develop.ai_denoise = self
            .doc
            .layers
            .iter()
            .find_map(|l| {
                if l.enabled
                    && let EditLayerKind::AiDenoise(ai) = &l.kind
                    && ai.enabled
                {
                    Some(ai.clone())
                } else {
                    None
                }
            })
            .unwrap_or_default();
        self.doc.develop.ai_sharpen = self
            .doc
            .layers
            .iter()
            .find_map(|l| {
                if l.enabled
                    && let EditLayerKind::AiSharpen(ai) = &l.kind
                    && ai.enabled
                {
                    Some(ai.clone())
                } else {
                    None
                }
            })
            .unwrap_or_default();
    }

    fn end_drag_if_any(&mut self) {
        self.rotation_drag_start_region = None;
        if self.active_drag_group.take().is_some() {
            self.history.end_coalesce();
        }
    }

    pub(super) fn check_and_select_mask(&mut self, id: u64) {
        self.mask_editor_selected = Some(id);
        if let Some(lidx) = self.selected_layer_index() {
            let layer = &mut self.doc.layers[lidx];
            if !layer.mask_ids.contains(&id) {
                layer.mask_ids.push(id);
            }
            if let EditLayerKind::AiDenoise(ai) = &mut layer.kind {
                ai.mask_ids = layer.mask_ids.clone();
                ai.mask_id = None;
            } else if let EditLayerKind::AiSharpen(ai) = &mut layer.kind {
                ai.mask_ids = layer.mask_ids.clone();
                ai.mask_id = None;
            } else if let EditLayerKind::AiLensBlur(ai) = &mut layer.kind {
                ai.mask_ids = layer.mask_ids.clone();
                ai.mask_id = None;
            }
            self.sync_legacy_from_layers();
        }
    }

    fn undo(&mut self) {
        self.end_drag_if_any();
        self.crop_drag = None;
        self.crop_rotate_start = None;
        self.cage_drag = None;
        self.straighten_drag = None;
        self.gradient_drag = None;
        if self.history.undo() {
            let prev_crop = self.doc.crop.clone();
            self.doc = self.history.current_state().clone();
            if self.doc.crop != prev_crop {
                self.crop_fit_pending = true;
            }
            self.doc.ensure_layers();
            self.ensure_selected_layer();
            self.doc_dirty = true;
            self.update_active_filmstrip_status();
            if let Some(loaded) = &mut self.loaded {
                loaded.dirty_gpu = true;
            }
        }
    }

    fn redo(&mut self) {
        self.end_drag_if_any();
        self.crop_drag = None;
        self.crop_rotate_start = None;
        self.cage_drag = None;
        self.straighten_drag = None;
        self.gradient_drag = None;
        if self.history.redo() {
            let prev_crop = self.doc.crop.clone();
            self.doc = self.history.current_state().clone();
            if self.doc.crop != prev_crop {
                self.crop_fit_pending = true;
            }
            self.doc.ensure_layers();
            self.ensure_selected_layer();
            self.doc_dirty = true;
            self.update_active_filmstrip_status();
            if let Some(loaded) = &mut self.loaded {
                loaded.dirty_gpu = true;
            }
        }
    }

    fn flush_current_doc_to_sidecar(&mut self, show_toast: bool) {
        let path = self.doc.source_path.clone();
        if path.as_os_str().is_empty() || path == Path::new("synthetic-demo.arw") || !path.exists()
        {
            if show_toast {
                self.show_toast("Cannot save sidecars for in-memory synthetic demo", false);
            }
            return;
        }
        let states = self.history.states();
        let labels = self.history.labels();
        self.doc.edit_history = states
            .iter()
            .zip(labels.iter())
            .map(|(st, lbl)| rawsuite_develop_core::HistoryEntry {
                label: lbl.clone(),
                develop: st.develop.clone(),
                crop: st.crop.clone(),
                tone_mapper: st.tone_mapper,
            })
            .collect();
        self.doc.edit_history_index = self.history.current_index();
        self.history_cache
            .insert(path.clone(), self.history.clone());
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

    fn visible_filmstrip_indices(&self) -> Vec<usize> {
        self.filmstrip
            .iter()
            .enumerate()
            .filter_map(|(i, item)| match self.ui_state.filmstrip_filter {
                FilmstripFilter::All => Some(i),
                FilmstripFilter::Picked => (item.pick_flag == PickFlag::Picked).then_some(i),
                FilmstripFilter::Rated0Plus => Some(i),
                FilmstripFilter::Rated1Plus => (item.rating >= 1).then_some(i),
                FilmstripFilter::Rated2Plus => (item.rating >= 2).then_some(i),
                FilmstripFilter::Rated3Plus => (item.rating >= 3).then_some(i),
                FilmstripFilter::Rated4Plus => (item.rating >= 4).then_some(i),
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

    /// Shift+Arrow: move the active thumbnail one step and reset the multi-selection to the
    /// visible range between the anchor and the new active thumbnail (standard extend-selection,
    /// so stepping back toward/past the anchor shrinks or flips the range).
    fn extend_selection_by_step(&mut self, delta: isize) {
        let vis = self.visible_filmstrip_indices();
        let Some((anchor, target, range)) =
            shift_step_selection(&vis, self.selection_anchor, self.selected_idx, delta)
        else {
            return;
        };
        self.selection_anchor = Some(anchor);
        self.selected_indices = range.into_iter().collect();
        // Target is inside the range, so select_index keeps the multi-selection and loads it.
        self.select_index(target);
    }
}

impl RawSuiteDevelopApp {
    fn poll_lan_share(&mut self, desktop_ctx: &egui::Context) {
        let Some(mut server) = self.lan_share.take() else {
            self.lan_share_renderer = None;
            return;
        };
        if self.show_splash {
            self.lan_share = Some(server);
            return;
        }
        let Some(gpu_ctx) = self.gpu_ctx.clone() else {
            self.lan_share = Some(server);
            return;
        };

        let mut remote = self.lan_share_renderer.take().unwrap_or_else(|| {
            lan_share::LanShareRenderer::new(
                &gpu_ctx,
                lan_share::DEFAULT_REMOTE_WIDTH,
                lan_share::DEFAULT_REMOTE_HEIGHT,
            )
        });

        let raw_events = server.drain_events();
        let has_events = !raw_events.is_empty();
        let (egui_events, resize) =
            lan_share::convert_remote_events(&raw_events, &mut remote.modifiers);
        if let Some([w, h]) = resize
            && remote.resize_if_needed(&gpu_ctx.device, w, h)
        {
            self.lan_share_dirty = true;
        }

        let active_progress =
            self.is_exporting
                || self.ai_preview_processing
                || self.mask_detection_processing
                || self.depth_processing;
        let elapsed = remote.last_rendered_at.elapsed();
        let should_render = (has_events || self.lan_share_dirty)
            && elapsed >= Duration::from_millis(16)
            || (active_progress && elapsed >= Duration::from_millis(150))
            || elapsed >= Duration::from_millis(400);

        if should_render {
            if let Some(loaded) = &self.loaded {
                remote.ensure_image_textures(
                    &gpu_ctx.device,
                    &loaded.path,
                    loaded.proxy_w,
                    loaded.proxy_h,
                    &loaded.output_tex,
                    loaded._before_tex.as_ref(),
                );
            } else {
                remote.clear_image_textures();
            }

            let canvas_bg = match self.settings.backdrop {
                BackdropMode::Dark => Color32::from_rgb(0x26, 0x26, 0x26),
                BackdropMode::Neutral18Gray => Color32::from_rgb(0x77, 0x77, 0x77),
                BackdropMode::Light => Color32::from_rgb(0xD8, 0xD8, 0xD8),
            };
            let prev_fullscreen = self.is_fullscreen;
            self.is_fullscreen = true;
            std::mem::swap(&mut self.icons, &mut remote.icons);
            std::mem::swap(&mut self.splash_logo, &mut remote.splash_logo);
            std::mem::swap(
                &mut self.mask_overlay_texture,
                &mut remote.mask_overlay_texture,
            );
            std::mem::swap(&mut self.mask_overlay_key, &mut remote.mask_overlay_key);

            let (prev_tex, prev_before_tex) = if let Some(loaded) = &mut self.loaded {
                let pt = loaded.egui_tex_id.take();
                let pb = loaded.egui_before_tex_id.take();
                loaded.egui_tex_id = remote.tex_id;
                loaded.egui_before_tex_id = remote.before_tex_id;
                (Some(pt), Some(pb))
            } else {
                (None, None)
            };

            let mut raw_input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    Pos2::ZERO,
                    Vec2::new(remote.width as f32, remote.height as f32),
                )),
                events: egui_events,
                ..Default::default()
            };
            raw_input.viewports.insert(
                egui::ViewportId::ROOT,
                egui::ViewportInfo {
                    native_pixels_per_point: Some(1.0),
                    ..Default::default()
                },
            );

            let remote_ctx = remote.ctx.clone();
            let prev_in_lan_share = self.in_lan_share_pass;
            self.in_lan_share_pass = true;
            let full_output = remote_ctx.run_ui(raw_input, |ui| {
                self.handle_shortcuts(&remote_ctx);
                self.run_gpu_if_dirty();
                egui::CentralPanel::default()
                    .frame(egui::Frame::new().fill(canvas_bg))
                    .show(ui, |ui| {
                        let vp_rect = ui.max_rect();
                        self.render_viewport(ui);
                        self.render_progress_overlays(&remote_ctx, vp_rect);
                    });
                self.render_fullscreen_overlays(&remote_ctx);
            });
            self.in_lan_share_pass = prev_in_lan_share;

            if let (Some(loaded), Some(pt), Some(pb)) =
                (&mut self.loaded, prev_tex, prev_before_tex)
            {
                loaded.egui_tex_id = pt;
                loaded.egui_before_tex_id = pb;
            }
            std::mem::swap(&mut self.mask_overlay_key, &mut remote.mask_overlay_key);
            std::mem::swap(
                &mut self.mask_overlay_texture,
                &mut remote.mask_overlay_texture,
            );
            std::mem::swap(&mut self.splash_logo, &mut remote.splash_logo);
            std::mem::swap(&mut self.icons, &mut remote.icons);
            self.is_fullscreen = prev_fullscreen;

            remote.render_and_submit(&gpu_ctx, full_output, &server);
            remote.last_rendered_at = Instant::now();
            self.lan_share_dirty = false;
        }

        desktop_ctx.request_repaint_after(Duration::from_millis(if has_events { 16 } else { 50 }));
        self.lan_share_renderer = Some(remote);
        self.lan_share = Some(server);
    }

    fn render_progress_overlays(&mut self, ctx: &egui::Context, vp_rect: Rect) {
        if self.is_exporting {
            let (stage, completed, total, stage_elapsed) = self
                .export_progress
                .lock()
                .map(|p| {
                    (
                        p.stage,
                        p.completed,
                        p.total,
                        p.stage_started_at.elapsed().as_secs_f32(),
                    )
                })
                .unwrap_or(("Exporting", 0, 0, 0.0));
            egui::Area::new(egui::Id::unique("export_progress_overlay"))
                .order(egui::Order::Foreground)
                .pivot(egui::Align2::CENTER_BOTTOM)
                .fixed_pos(egui::pos2(vp_rect.center().x, vp_rect.bottom() - 12.0))
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(0x20, 0x20, 0x20, 235))
                        .stroke(egui::Stroke::new(
                            1.0,
                            Color32::from_rgba_unmultiplied(255, 255, 255, 35),
                        ))
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::symmetric(12, 6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                let total_elapsed =
                                    self.export_started_at.elapsed().as_secs_f32();
                                if total > 0 {
                                    let frac =
                                        (completed as f32 / total as f32).clamp(0.0, 1.0);
                                    let eta_text = if completed > 0 && completed < total {
                                        let remaining = stage_elapsed
                                            * ((total - completed) as f32 / completed as f32);
                                        format!(" · ~{remaining:.0}s left")
                                    } else {
                                        String::new()
                                    };
                                    ui.add(
                                        egui::ProgressBar::new(frac)
                                            .desired_width(240.0)
                                            .text(format!(
                                                "{stage}: {:.0}%{eta_text}",
                                                frac * 100.0
                                            )),
                                    );
                                }
                                let active_label = if self.active_exports_count > 1 {
                                    format!("{} images", self.active_exports_count)
                                } else {
                                    self.active_export_name
                                        .as_deref()
                                        .unwrap_or("full-resolution")
                                        .to_string()
                                };
                                ui.label(
                                    RichText::new(format!(
                                        "Exporting {active_label} ({stage})… {total_elapsed:.1}s"
                                    ))
                                    .weak(),
                                );
                                if !self.export_queue.is_empty() {
                                    let queued_names: Vec<&str> = self
                                        .export_queue
                                        .iter()
                                        .filter_map(|j| {
                                            j.out_path_buf
                                                .file_name()
                                                .and_then(|n| n.to_str())
                                        })
                                        .collect();
                                    let badge = ui.label(
                                        RichText::new(format!(
                                            "· {} queued",
                                            self.export_queue.len()
                                        ))
                                        .color(Color32::from_rgb(130, 190, 255)),
                                    );
                                    if !queued_names.is_empty() {
                                        badge.on_hover_text(format!(
                                            "Queued exports:\n• {}",
                                            queued_names.join("\n• ")
                                        ));
                                    }
                                    if ui.small_button("Clear queue").clicked() {
                                        self.export_queue.clear();
                                    }
                                }
                                if (!self.active_export_cancels.is_empty()
                                    || self.active_export_cancel.is_some())
                                    && ui.small_button("Cancel").clicked()
                                {
                                    for c in &self.active_export_cancels {
                                        c.store(true, Ordering::Relaxed);
                                    }
                                    if let Some(cancel) = &self.active_export_cancel {
                                        cancel.store(true, Ordering::Relaxed);
                                    }
                                    self.export_queue.clear();
                                }
                            });
                        });
                });
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        if !self.is_exporting
            && (self.ai_preview_processing
                || self.mask_detection_processing
                || self.depth_processing)
        {
            egui::Area::new(egui::Id::unique("preview_progress_overlay"))
                .order(egui::Order::Foreground)
                .pivot(egui::Align2::CENTER_BOTTOM)
                .fixed_pos(egui::pos2(vp_rect.center().x, vp_rect.bottom() - 12.0))
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(0x20, 0x20, 0x20, 235))
                        .stroke(egui::Stroke::new(
                            1.0,
                            Color32::from_rgba_unmultiplied(255, 255, 255, 35),
                        ))
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::symmetric(12, 6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                if self.ai_preview_processing {
                                    if let Some((stage, completed, total)) =
                                        self.ai_preview_progress
                                        && total > 0
                                    {
                                        let frac =
                                            (completed as f32 / total as f32).clamp(0.0, 1.0);
                                        let eta_text = if completed > 0
                                            && completed < total
                                            && let Some(started) = self.ai_preview_started_at
                                        {
                                            let elapsed = started.elapsed().as_secs_f32();
                                            let remaining = elapsed
                                                * ((total - completed) as f32 / completed as f32);
                                            format!(" · ~{remaining:.0}s left")
                                        } else {
                                            String::new()
                                        };
                                        ui.add(
                                            egui::ProgressBar::new(frac)
                                                .desired_width(240.0)
                                                .text(format!(
                                                    "{stage}: {:.0}%{eta_text}",
                                                    frac * 100.0
                                                )),
                                        );
                                    } else {
                                        let elapsed = self
                                            .ai_preview_started_at
                                            .map(|t| t.elapsed().as_secs_f32())
                                            .unwrap_or(0.0);
                                        ui.add(
                                            egui::ProgressBar::new(0.0)
                                                .desired_width(220.0)
                                                .text(format!(
                                                    "Building AI preview… {elapsed:.1}s"
                                                )),
                                        );
                                    }
                                    if ui.small_button("Cancel").clicked() {
                                        self.cancel_ai_preview();
                                    }
                                } else if self.mask_detection_processing {
                                    ui.add(
                                        egui::ProgressBar::new(0.0)
                                            .desired_width(200.0)
                                            .text("Segmenting mask…"),
                                    );
                                    if ui.small_button("Cancel").clicked() {
                                        self.cancel_mask_detection();
                                    }
                                } else if self.depth_processing {
                                    let elapsed = self
                                        .depth_started_at
                                        .map(|t| t.elapsed().as_secs_f32())
                                        .unwrap_or(0.0);
                                    ui.add(
                                        egui::ProgressBar::new(0.0)
                                            .desired_width(220.0)
                                            .text(format!("Estimating depth… {elapsed:.1}s")),
                                    );
                                    if ui.small_button("Cancel").clicked() {
                                        self.cancel_depth_estimation_by_user();
                                    }
                                }
                            });
                        });
                });
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }

    fn poll_ipc_commands(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.ipc_rx else {
            return;
        };
        let cmds: Vec<IpcCommand> = rx.try_iter().collect();
        for cmd in cmds {
            match cmd {
                IpcCommand::Focus => {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
                    ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
                    ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
                }
                IpcCommand::OpenPaths(paths) => {
                    self.show_splash = false;
                    if paths.len() == 1 {
                        let p = &paths[0];
                        if p.is_dir() {
                            self.open_folder_tab(p, None, true);
                        } else if p.is_file()
                            && let Some(parent) = p.parent()
                        {
                            self.open_folder_tab(parent, Some(p), true);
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
                    ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
                    ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
                    ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
                }
            }
        }
    }
    fn effective_associated_exts(&self) -> Vec<String> {
        match &self.settings.associated_extensions {
            Some(list) => win_shell::all_supported_exts()
                .into_iter()
                .filter(|ext| list.iter().any(|selected| selected == ext))
                .map(|ext| ext.to_string())
                .collect(),
            None => win_shell::all_supported_exts()
                .into_iter()
                .map(|ext| ext.to_string())
                .collect(),
        }
    }

    fn start_update_check(&mut self, repaint: Option<egui::Context>) {
        let (tx, rx) = unbounded();
        self.update_rx = Some(rx);
        self.update_busy = true;
        self.update_available = None;
        self.update_status = "Checking for updates...".to_string();
        self.settings.last_update_check_unix = updater::now_unix();
        let _ = save_settings(&self.app_paths, &self.settings);
        updater::spawn_check(tx, repaint);
    }

    fn start_update_download(&mut self, repaint: Option<egui::Context>) {
        let Some(release) = self.update_available.clone() else {
            return;
        };
        let url = release.msi_url.clone().or_else(|| release.zip_url.clone());
        let Some(url) = url else {
            let _ = open::that(&release.page_url);
            return;
        };
        let file_name = url
            .rsplit('/')
            .next()
            .filter(|name| !name.is_empty())
            .unwrap_or("rawsuite-develop-update.msi")
            .to_string();
        let (tx, rx) = unbounded();
        self.update_rx = Some(rx);
        self.update_busy = true;
        self.update_status = format!("Downloading {file_name}...");
        updater::spawn_download_with_progress(tx, url, file_name, repaint);
    }

    fn poll_update_events(&mut self, ctx: &egui::Context) {
        if !self.update_check_started {
            self.update_check_started = true;
            let now = updater::now_unix();
            if self.settings.auto_check_updates
                && now.saturating_sub(self.settings.last_update_check_unix) >= 86_400
            {
                self.start_update_check(Some(ctx.clone()));
            }
        }
        let events: Vec<updater::UpdateEvent> = match &self.update_rx {
            Some(rx) => {
                let mut drained = Vec::new();
                while let Ok(event) = rx.try_recv() {
                    drained.push(event);
                }
                drained
            }
            None => Vec::new(),
        };
        let received = !events.is_empty();
        for event in events {
            match event {
                updater::UpdateEvent::Checking => {
                    self.update_status = "Checking for updates...".to_string();
                }
                updater::UpdateEvent::Available(release) => {
                    self.update_busy = false;
                    self.update_status =
                        format!("Update available: {} ({})", release.name, release.version);
                    let message = self.update_status.clone();
                    self.update_available = Some(release);
                    self.show_toast(message, false);
                }
                updater::UpdateEvent::UpToDate => {
                    self.update_busy = false;
                    self.update_status = format!(
                        "You're up to date (version {}).",
                        updater::current_version()
                    );
                }
                updater::UpdateEvent::DownloadProgress(downloaded, total) => {
                    self.update_status = if total > 0 {
                        format!(
                            "Downloading update... {:.1} / {:.1} MB",
                            downloaded as f64 / 1_000_000.0,
                            total as f64 / 1_000_000.0
                        )
                    } else {
                        format!(
                            "Downloading update... {:.1} MB",
                            downloaded as f64 / 1_000_000.0
                        )
                    };
                }
                updater::UpdateEvent::Downloaded(path) => {
                    self.update_busy = false;
                    let is_installer = path
                        .extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| {
                            ext.eq_ignore_ascii_case("msi")
                                || ext.eq_ignore_ascii_case("dmg")
                                || ext.eq_ignore_ascii_case("appimage")
                        });
                    if is_installer {
                        match updater::launch_msi(&path) {
                            Ok(()) => {
                                self.update_status =
                                    "Installer launched. Close RawSuite: Develop to complete the update."
                                        .to_string();
                                let message = self.update_status.clone();
                                self.show_toast(message, false);
                            }
                            Err(error) => {
                                self.update_status = error.clone();
                                self.show_toast(error, true);
                            }
                        }
                    } else {
                        self.update_status =
                            "Downloaded the portable zip; opening the release page...".to_string();
                        if let Some(release) = &self.update_available {
                            let _ = open::that(&release.page_url);
                        }
                    }
                }
                updater::UpdateEvent::Failed(error) => {
                    self.update_busy = false;
                    self.update_status = error.clone();
                    self.show_toast(error, true);
                }
            }
        }
        if received {
            ctx.request_repaint();
        }
    }
}

impl eframe::App for RawSuiteDevelopApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let _frame_guard = self.freeze_watchdog.begin_frame();
        win_shell::set_window_handle(frame);
        let ctx = ui.ctx().clone();
        if self.pending_startup_fullscreen {
            self.pending_startup_fullscreen = false;
            if self.is_fullscreen {
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(true));
            }
        }
        if let Some(tray) = &mut self.system_tray {
            tray.update(&ctx);
        }
        self.poll_ipc_commands(&ctx);
        self.poll_lan_share(&ctx);
        self.poll_folder_updates();
        self.poll_decode_responses();
        self.poll_ai_responses();
        self.poll_mask_responses();
        self.poll_depth_responses();
        // Auto-request depth if an enabled AI Lens Blur layer exists without a cached depth map
        // (covers undo/redo, paste settings, mask toggles, and reopening images).
        if !self.depth_processing && self.depth_error.is_none() {
            let needed_model = self.doc.layers.iter().find_map(|l| match &l.kind {
                EditLayerKind::AiLensBlur(lb) if l.enabled && lb.enabled => {
                    Some(lb.model_id.clone())
                }
                _ => None,
            });
            if let Some(model_id) = needed_model {
                let has_cached = self.loaded.as_ref().is_some_and(|loaded| {
                    loaded
                        .depth_map
                        .as_ref()
                        .is_some_and(|(m, _)| m == &model_id)
                });
                if self.loaded.is_some() && !has_cached {
                    self.request_depth_estimation(model_id, false);
                }
            }
        }
        self.poll_update_events(&ctx);
        self.poll_export_responses();
        self.poll_thumb_responses(&ctx);
        while let Ok(response) = self.cache_cleanup_rx.try_recv() {
            self.cache_cleanup_pending = false;
            if response.notify_user {
                let report = response.report;
                let message = format!(
                    "Cache cleanup removed {} file(s) ({:.1} MiB); {:.1} MiB remain{}.",
                    report.removed_files,
                    report.removed_bytes as f64 / (1024.0 * 1024.0),
                    report.remaining_bytes as f64 / (1024.0 * 1024.0),
                    if report.errors.is_empty() {
                        String::new()
                    } else {
                        format!("; {} item(s) could not be cleaned", report.errors.len())
                    }
                );
                self.show_toast(message, !report.errors.is_empty());
            }
        }

        if (!self.show_splash || self.splash_painted_once) && self.pending_startup.is_some() {
            if let Some(ctx) = &self.gpu_ctx {
                if self.proxy_pipeline.is_none() {
                    self.proxy_pipeline = Some(ProxyPipeline::new(ctx));
                    self.hist_compute = Some(HistogramCompute::new(ctx));
                }
                if self.mask_composite.is_none() {
                    self.mask_composite = Some(MaskCompositePipeline::new(ctx));
                }
                if self.lens_blur_pipeline.is_none() {
                    self.lens_blur_pipeline = Some(LensBlurPipeline::new(ctx));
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
            if self.splash_started_at.elapsed() < SPLASH_MIN_DURATION
                || self.is_loading
                || self.is_folder_scanning
            {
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

        if !self.is_fullscreen {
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
        }

        let panel_layout_width = ui.available_width().max(0.0);
        if !self.is_fullscreen && self.ui_state.show_left_drawer {
            let resp = egui::Panel::left("left_drawer")
                .resizable(true)
                .default_size(self.ui_state.left_drawer_width)
                .min_size(170.0)
                .max_size((panel_layout_width * 0.32).clamp(170.0, 480.0))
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

        let left_panel_width = if !self.is_fullscreen && self.ui_state.show_left_drawer {
            self.ui_state.left_drawer_width
        } else {
            0.0
        };
        if !self.is_fullscreen && self.ui_state.show_right_inspector {
            // Keep enough width for inspector controls, labels, sliders, and the 36 px jump-tab strip.
            let right_panel_min_width = RIGHT_INSPECTOR_MIN_WIDTH;
            let right_panel_max_width =
                (panel_layout_width - left_panel_width - 320.0).max(right_panel_min_width);
            let resp = egui::Panel::right("right_inspector")
                .resizable(true)
                .default_size(self.ui_state.right_inspector_width.max(right_panel_min_width))
                .min_size(right_panel_min_width)
                .max_size(right_panel_max_width)
                .frame(
                    egui::Frame::new()
                        .fill(Color32::from_rgb(0x1E, 0x1E, 0x1E))
                        .inner_margin(egui::Margin::symmetric(10, 8)),
                )
                .show(ui, |ui| {
                    self.render_right_inspector(ui);
                });
            let w = resp
                .response
                .rect
                .width()
                .clamp(right_panel_min_width, right_panel_max_width);
            if (w - self.ui_state.right_inspector_width).abs() > 0.5 {
                self.ui_state.right_inspector_width = w;
                self.ui_state_dirty = true;
            }
        }

        if !self.is_fullscreen && self.ui_state.show_filmstrip {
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
                let vp_rect = ui.max_rect();
                self.render_viewport(ui);
                self.render_progress_overlays(ui.ctx(), vp_rect);
            });
        self.sync_ai_preview();
        if self.loaded.as_ref().is_some_and(|l| l.dirty_gpu) {
            ctx.request_repaint();
        }

        if self.is_fullscreen {
            self.render_fullscreen_overlays(&ctx);
        }

        let mut closing = ctx.input(|i| i.viewport().close_requested());
        if self.exit_after_export && !self.is_exporting && self.export_queue.is_empty() {
            self.exit_after_export = false;
            self.allow_close_with_active_export = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            closing = true;
        }
        if closing
            && (self.is_exporting || !self.export_queue.is_empty())
            && !self.allow_close_with_active_export
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.show_close_during_export_modal = true;
            closing = false;
        }
        if closing && self.doc_dirty {
            self.flush_current_doc_to_sidecar(false);
        }
        self.sync_ui_state(&ctx, closing);

        if self.show_close_during_export_modal {
            let mut open = true;
            egui::Window::new("Export in Progress")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(&ctx, |ui| {
                    ui.label("An export is currently in progress. What would you like to do?");
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui.button("Cancel").clicked() {
                            self.show_close_during_export_modal = false;
                            self.exit_after_export = false;
                        }
                        if ui.button("Abort & Exit").clicked() {
                            for c in &self.active_export_cancels {
                                c.store(true, Ordering::Relaxed);
                            }
                            if let Some(cancel) = &self.active_export_cancel {
                                cancel.store(true, Ordering::Relaxed);
                            }
                            self.export_queue.clear();
                            self.show_close_during_export_modal = false;
                            self.exit_after_export = false;
                            self.allow_close_with_active_export = true;
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                        if ui.button("Complete & Exit").clicked() {
                            self.show_close_during_export_modal = false;
                            self.exit_after_export = true;
                            self.show_toast("Will exit once export completes.", false);
                        }
                    });
                });
            if !open {
                self.show_close_during_export_modal = false;
            }
        }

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
                            let s = &self.settings.shortcuts;
                            let rows = [
                                (
                                    format!(
                                        "{} / {}",
                                        s.display_list(rawsuite_develop_core::ShortcutAction::PrevImage),
                                        s.display_list(rawsuite_develop_core::ShortcutAction::NextImage)
                                    ),
                                    "Previous / Next image".to_string(),
                                ),
                                (
                                    format!(
                                        "{} / {}",
                                        s.display_list(rawsuite_develop_core::ShortcutAction::PrevImageExtend),
                                        s.display_list(rawsuite_develop_core::ShortcutAction::NextImageExtend)
                                    ),
                                    "Extend thumbnail multi-selection".to_string(),
                                ),
                                (
                                    s.display_list(rawsuite_develop_core::ShortcutAction::SelectAll),
                                    "Select all visible images".to_string(),
                                ),
                                (
                                    s.display_list(rawsuite_develop_core::ShortcutAction::RefreshFolder),
                                    "Refresh folder & thumbnails".to_string(),
                                ),
                                (
                                    s.display_list(rawsuite_develop_core::ShortcutAction::ToggleCrop),
                                    "Toggle interactive Crop & Rotate mode".to_string(),
                                ),
                                (
                                    "Shift / Ctrl + Drag".to_string(),
                                    "Constrain crop aspect ratio".to_string(),
                                ),
                                (
                                    "Enter / Esc".to_string(),
                                    "Confirm / Exit Crop mode or close dialog".to_string(),
                                ),
                                (
                                    s.display_list(rawsuite_develop_core::ShortcutAction::ToggleCompare),
                                    "Toggle Before / After split compare".to_string(),
                                ),
                                (
                                    format!(
                                        "{} / Double-click",
                                        s.display_list(rawsuite_develop_core::ShortcutAction::ToggleZoom)
                                    ),
                                    "Toggle Fit / 1:1 (100%) zoom".to_string(),
                                ),
                                (
                                    s.display_list(rawsuite_develop_core::ShortcutAction::ToggleClipping),
                                    "Toggle Highlight / Shadow clipping overlay".to_string(),
                                ),
                                (
                                    s.display_list(rawsuite_develop_core::ShortcutAction::ToggleFocusPeaking),
                                    "Toggle GPU Focus Peaking overlay".to_string(),
                                ),
                                (
                                    s.display_list(rawsuite_develop_core::ShortcutAction::ToggleFocusPoint),
                                    "Toggle Camera AF Focus Point box".to_string(),
                                ),
                                (
                                    format!(
                                        "{} / {}",
                                        s.display_list(rawsuite_develop_core::ShortcutAction::Undo),
                                        s.display_list(rawsuite_develop_core::ShortcutAction::Redo)
                                    ),
                                    "Undo / Redo develop edit".to_string(),
                                ),
                                (
                                    format!(
                                        "{} / {}",
                                        s.display_list(rawsuite_develop_core::ShortcutAction::CopyFile),
                                        s.display_list(rawsuite_develop_core::ShortcutAction::PasteFile)
                                    ),
                                    "Copy / Paste file".to_string(),
                                ),
                                (
                                    s.display_list(rawsuite_develop_core::ShortcutAction::Export),
                                    "Open Export dialog".to_string(),
                                ),
                                (
                                    s.display_list(rawsuite_develop_core::ShortcutAction::TrashFile),
                                    "Move active file to Trash".to_string(),
                                ),
                                (
                                    format!(
                                        "{} / Esc",
                                        s.display_list(rawsuite_develop_core::ShortcutAction::ToggleFullscreen)
                                    ),
                                    "Enter / exit fullscreen".to_string(),
                                ),
                                (
                                    format!(
                                        "{} / {} / {} / {}",
                                        s.display_list(rawsuite_develop_core::ShortcutAction::ToggleFilmstrip),
                                        s.display_list(rawsuite_develop_core::ShortcutAction::ToggleFolders),
                                        s.display_list(rawsuite_develop_core::ShortcutAction::ToggleInspector),
                                        s.display_list(rawsuite_develop_core::ShortcutAction::ToggleTabs),
                                    ),
                                    "Fullscreen panels: Filmstrip / Folders / Develop / Workspaces"
                                        .to_string(),
                                ),
                                (
                                    s.display_list(rawsuite_develop_core::ShortcutAction::ToggleHelp),
                                    "Toggle Keyboard Shortcuts".to_string(),
                                ),
                            ];
                            for (k, d) in rows {
                                ui.label(RichText::new(k).monospace().strong());
                                ui.label(d);
                                ui.end_row();
                            }
                        });
                });
            if ctx.input(|i| i.key_pressed(egui::Key::Escape) || i.key_pressed(egui::Key::Enter)) {
                open = false;
            }
            self.show_help_modal = open;
        }

        if self.show_settings_modal {
            let mut open = self.show_settings_modal;
            let settings_size = Vec2::new(880.0, 580.0);
            egui::Window::new("Settings")
                .open(&mut open)
                .collapsible(false)
                .resizable(true)
                .movable(true)
                .default_pos(ctx.content_rect().center() - settings_size * 0.5)
                .default_size(settings_size)
                .min_size(Vec2::new(680.0, 420.0))
                .max_width((ctx.content_rect().width() - 32.0).max(680.0))
                .show(&ctx, |ui| {
                    ui.set_min_size(Vec2::new(720.0, 460.0));
                    let mut changed = false;
                    let mut reload_active = false;
                    let mut cache_cleanup_settings_changed = false;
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
                                (SettingsTab::FullscreenControls, "Fullscreen Controls"),
                                (SettingsTab::Develop, "Develop"),
                                (SettingsTab::Ai, "AI Denoise / Sharpen"),
                                (SettingsTab::Performance, "Performance"),
                                (SettingsTab::Cache, "Cache"),
                                (SettingsTab::Shortcuts, "Shortcuts"),
                                (SettingsTab::FileAssociations, "File Associations"),
                                (SettingsTab::Updates, "Updates"),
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
                                        ui.set_max_width((right_w - 16.0).max(400.0));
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

                                                ui.add_space(8.0);
                                                card_frame().show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    if ui
                                                        .checkbox(
                                                            &mut self.ui_state.swipe_navigation_enabled,
                                                            "Enable swipe to navigate photos",
                                                        )
                                                        .on_hover_text(
                                                            "Disabled by default so horizontal gestures do not change the selected photo.",
                                                        )
                                                        .changed()
                                                    {
                                                        self.ui_state_dirty = true;
                                                    }
                                                });

                                                ui.add_space(8.0);
                                                card_frame().show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    ui.label(RichText::new("Fullscreen Floating Panel Opacity").strong().size(13.0));
                                                    ui.label(RichText::new("Transparency for floating panels and overlays in fullscreen mode.").size(11.5).weak());
                                                    ui.add_space(4.0);
                                                    let mut opacity_pct =
                                                        (self.settings.fullscreen_panel_opacity.clamp(0.2, 1.0)
                                                            * 100.0)
                                                            .round();
                                                    ui.horizontal(|ui| {
                                                        if ui
                                                            .add(
                                                                egui::Slider::new(
                                                                    &mut opacity_pct,
                                                                    20.0..=100.0,
                                                                )
                                                                .step_by(5.0)
                                                                .suffix("%"),
                                                            )
                                                            .changed()
                                                        {
                                                            self.settings.fullscreen_panel_opacity =
                                                                (opacity_pct / 100.0).clamp(0.2, 1.0);
                                                            changed = true;
                                                        }
                                                        if (self.settings.fullscreen_panel_opacity
                                                            - rawsuite_develop_core::DEFAULT_FULLSCREEN_PANEL_OPACITY)
                                                            .abs()
                                                            > 0.005
                                                            && ui.small_button("Reset").clicked()
                                                        {
                                                            self.settings.fullscreen_panel_opacity =
                                                                rawsuite_develop_core::DEFAULT_FULLSCREEN_PANEL_OPACITY;
                                                            changed = true;
                                                        }
                                                    });
                                                });
                                                ui.add_space(10.0);
                                                ui.group(|ui| {
                                                    ui.set_min_width(ui.available_width());
                                                    ui.label(
                                                        RichText::new(
                                                            "Local Network Fullscreen Share",
                                                        )
                                                        .strong(),
                                                    );
                                                    ui.label(
                                                        RichText::new(
                                                            "Share a live fullscreen touch view to iPad or tablet browsers on your local network while keeping the desktop in windowed mode.",
                                                        )
                                                        .size(11.5)
                                                        .weak(),
                                                    );
                                                    ui.add_space(6.0);
                                                    ui.horizontal(|ui| {
                                                        if self.lan_share.is_some() {
                                                            if ui.button("Stop Sharing").clicked() {
                                                                self.lan_share = None;
                                                                self.lan_share_renderer = None;
                                                                self.lan_share_status =
                                                                    "Stopped.".to_string();
                                                            }
                                                            if let Some(server) = &self.lan_share {
                                                                let url = server.url();
                                                                ui.monospace(&url);
                                                                if ui.button("Copy URL").clicked() {
                                                                    ctx.copy_text(url.clone());
                                                                    self.lan_share_status = format!(
                                                                        "Copied {url}"
                                                                    );
                                                                }
                                                            }
                                                        } else if ui
                                                            .button("Start Local Share")
                                                            .clicked()
                                                        {
                                                            match lan_share::LanShareServer::start(
                                                                lan_share::DEFAULT_LAN_PORT,
                                                            ) {
                                                                Ok(server) => {
                                                                    self.lan_share_status = format!(
                                                                        "Sharing at {}",
                                                                        server.url()
                                                                    );
                                                                    self.lan_share = Some(server);
                                                                    self.lan_share_dirty = true;
                                                                }
                                                                Err(err) => {
                                                                    self.lan_share_status = err;
                                                                }
                                                            }
                                                        }
                                                    });
                                                    if !self.lan_share_status.is_empty() {
                                                        ui.label(
                                                            RichText::new(&self.lan_share_status)
                                                                .size(11.0)
                                                                .weak(),
                                                        );
                                                    }
                                                });
                                            }
                                            SettingsTab::FullscreenControls => {
                                                ui.label(
                                                    RichText::new("Fullscreen Controls")
                                                        .strong()
                                                        .size(18.0),
                                                );
                                                ui.label(
                                                    RichText::new(
                                                        "Choose the layout and visible buttons for the floating Controls panel in fullscreen mode.",
                                                    )
                                                    .size(12.0)
                                                    .weak(),
                                                );
                                                ui.add_space(12.0);
                                                ui.group(|ui| {
                                                    ui.set_min_width(ui.available_width());
                                                    ui.label(RichText::new("Shape").strong());
                                                    ui.add_space(4.0);
                                                    ui.horizontal(|ui| {
                                                        if ui
                                                            .radio_value(
                                                                &mut self
                                                                    .settings
                                                                    .fullscreen_controls
                                                                    .shape,
                                                                rawsuite_develop_core::FullscreenControlsShape::Horizontal,
                                                                "Horizontal list",
                                                            )
                                                            .changed()
                                                        {
                                                            changed = true;
                                                        }
                                                        if ui
                                                            .radio_value(
                                                                &mut self
                                                                    .settings
                                                                    .fullscreen_controls
                                                                    .shape,
                                                                rawsuite_develop_core::FullscreenControlsShape::Circular,
                                                                "Circular",
                                                            )
                                                            .changed()
                                                        {
                                                            changed = true;
                                                        }
                                                    });
                                                });
                                                ui.add_space(10.0);
                                                ui.group(|ui| {
                                                    ui.set_min_width(ui.available_width());
                                                    ui.horizontal(|ui| {
                                                        ui.label(RichText::new("Buttons").strong());
                                                        ui.with_layout(
                                                            egui::Layout::right_to_left(
                                                                egui::Align::Center,
                                                            ),
                                                            |ui| {
                                                                if ui
                                                                    .button("Reset to Defaults")
                                                                    .clicked()
                                                                {
                                                                    self.settings
                                                                        .fullscreen_controls =
                                                                        rawsuite_develop_core::FullscreenControlsConfig::default();
                                                                    changed = true;
                                                                }
                                                            },
                                                        );
                                                    });
                                                    ui.add_space(6.0);
                                                    let mut selected = self
                                                        .settings
                                                        .fullscreen_controls
                                                        .buttons
                                                        .clone();
                                                    let mut list_changed = false;
                                                    egui::Grid::new("fullscreen_controls_buttons_grid")
                                                        .num_columns(3)
                                                        .spacing([18.0, 6.0])
                                                        .show(ui, |ui| {
                                                            for (i, &btn) in rawsuite_develop_core::FullscreenControlButton::ALL.iter().enumerate() {
                                                                let mut is_on = selected.contains(&btn);
                                                                if ui.checkbox(&mut is_on, btn.label()).changed() {
                                                                    if is_on && !selected.contains(&btn) {
                                                                        selected.push(btn);
                                                                        list_changed = true;
                                                                    } else if !is_on {
                                                                        selected.retain(|&b| b != btn);
                                                                        list_changed = true;
                                                                    }
                                                                }
                                                                if (i + 1) % 3 == 0 {
                                                                    ui.end_row();
                                                                }
                                                            }
                                                        });
                                                    if list_changed {
                                                        self.settings.fullscreen_controls.buttons = selected;
                                                        changed = true;
                                                    }
                                                });
                                            }
                                            SettingsTab::Shortcuts => {
                                                if shortcuts_ui::render_shortcuts_tab(
                                                    ui,
                                                    &mut self.settings.shortcuts,
                                                    &mut self.shortcut_settings,
                                                ) {
                                                    changed = true;
                                                }
                                            }
                                            SettingsTab::FileAssociations => {
                                                ui.label(RichText::new("File Associations").strong().size(18.0));
                                                ui.label(RichText::new("Configure Windows Explorer integration and default file-type handlers.").size(12.0).weak());
                                                ui.add_space(12.0);

                                                card_frame().show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    ui.label(RichText::new("File Types").strong().size(13.0));
                                                    ui.label(
                                                        RichText::new(
                                                            "Checked types register RawSuite: Develop in Windows (Open With, Default Apps, and \"Edit in RawSuite: Develop\" under Show more options in Windows 11 Explorer). Windows prevents apps from overriding existing defaults — use Open Windows Default Apps (or Open with -> Always) if another app still opens a type.",
                                                        )
                                                        .size(11.5)
                                                        .weak(),
                                                    );
                                                    let selected_before = self.effective_associated_exts();
                                                    let mut selected = selected_before.clone();
                                                    egui::ScrollArea::vertical()
                                                        .max_height(360.0)
                                                        .auto_shrink([false, true])
                                                        .show(ui, |ui| {
                                                            for &(group_name, exts) in win_shell::FILE_TYPE_GROUPS
                                                            {
                                                                let mut group_checked = exts
                                                                    .iter()
                                                                    .all(|ext| selected.iter().any(|e| e == ext));
                                                                if ui.checkbox(&mut group_checked, group_name).changed()
                                                                {
                                                                    if group_checked {
                                                                        for ext in exts {
                                                                            if !selected.iter().any(|e| e == ext) {
                                                                                selected.push((*ext).to_string());
                                                                            }
                                                                        }
                                                                    } else {
                                                                        selected.retain(|e| !exts.contains(&e.as_str()));
                                                                    }
                                                                }
                                                                ui.horizontal_wrapped(|ui| {
                                                                    for ext in exts {
                                                                        let mut checked =
                                                                            selected.iter().any(|e| e == ext);
                                                                        if ui.checkbox(&mut checked, *ext).changed() {
                                                                            if checked
                                                                                && !selected.iter().any(|e| e == ext)
                                                                            {
                                                                                selected.push((*ext).to_string());
                                                                            }
                                                                            if !checked {
                                                                                selected.retain(|e| e != ext);
                                                                            }
                                                                        }
                                                                    }
                                                                });
                                                            }
                                                        });
                                                    ui.add_space(6.0);
                                                    let mut apply_clicked = false;
                                                    ui.horizontal(|ui| {
                                                        apply_clicked = ui
                                                            .button("Apply to Windows")
                                                            .on_hover_text(
                                                                "Re-write the checked file-type associations and context-menu entries to Windows.",
                                                            )
                                                            .clicked();
                                                        if ui
                                                            .button("Open Windows Default Apps")
                                                            .on_hover_text(
                                                                "Open Windows Settings -> Default Apps to assign RawSuite: Develop for extensions already claimed by another app.",
                                                            )
                                                            .clicked()
                                                            && let Err(err) = win_shell::open_windows_default_apps()
                                                        {
                                                            self.show_toast(err, true);
                                                        }
                                                    });
                                                    if selected != selected_before || apply_clicked {
                                                        let ordered: Vec<String> = win_shell::all_supported_exts()
                                                            .into_iter()
                                                            .filter(|ext| selected.iter().any(|e| e == ext))
                                                            .map(|ext| ext.to_string())
                                                            .collect();
                                                        match win_shell::apply_file_type_selection(&ordered) {
                                                            Ok(()) => {
                                                                self.settings.associated_extensions =
                                                                    Some(ordered);
                                                                changed = true;
                                                                self.show_toast(
                                                                    "Registered checked types with Windows. Use Default Apps if another app still owns an extension.",
                                                                    false,
                                                                );
                                                            }
                                                            Err(err) => self.show_toast(err, true),
                                                        }
                                                    }
                                                });
                                            }
                                            SettingsTab::Updates => {
                                                ui.label(RichText::new("Software Updates").strong().size(18.0));
                                                ui.label(RichText::new("Check for new RawSuite: Develop releases and install updates.").size(12.0).weak());
                                                ui.add_space(12.0);

                                                card_frame().show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    if ui
                                                        .checkbox(
                                                            &mut self.settings.auto_check_updates,
                                                            "Automatically check for updates at startup",
                                                        )
                                                        .on_hover_text(
                                                            "Checks GitHub Releases at most once a day and notifies you when a newer version is available. Downloads only happen when you click below.",
                                                        )
                                                        .changed()
                                                    {
                                                        changed = true;
                                                    }
                                                    ui.add_space(6.0);
                                                    ui.horizontal(|ui| {
                                                        if ui
                                                            .add_enabled(!self.update_busy, egui::Button::new("Check for updates now"))
                                                            .clicked()
                                                        {
                                                            self.start_update_check(Some(ui.ctx().clone()));
                                                        }
                                                        if self.update_available.is_some()
                                                            && ui
                                                                .add_enabled(!self.update_busy, egui::Button::new("Download & install update"))
                                                                .clicked()
                                                        {
                                                            self.start_update_download(Some(ui.ctx().clone()));
                                                        }
                                                    });
                                                    if !self.update_status.is_empty() {
                                                        ui.add_space(6.0);
                                                        ui.label(
                                                            RichText::new(&self.update_status)
                                                                .size(11.5)
                                                                .weak(),
                                                        );
                                                    }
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
                                            SettingsTab::Ai => {
                                                ui.label(RichText::new("AI Denoise & Sharpen").strong().size(18.0));
                                                ui.label(RichText::new("Control automatic AI viewport preview generation.").size(12.0).weak());
                                                ui.add_space(12.0);

                                                card_frame().show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    ui.horizontal(|ui| {
                                                        ui.vertical(|ui| {
                                                            ui.label(RichText::new("Automatic AI Viewport Preview").strong().size(13.0));
                                                            ui.label(RichText::new("Automatically run AI Denoise and AI Sharpen previews when settings or zoom change. Disable to generate previews manually.").size(11.5).weak());
                                                        });
                                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                            if ui.checkbox(&mut self.settings.auto_ai_preview, "").changed() {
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
                                                            ui.label(RichText::new("Use GPU (DirectML) for AI Denoise").strong().size(13.0));
                                                            let desc = if self.has_hardware_gpu {
                                                                "Accelerate AI Denoise (SCUNet GAN/PSNR, NAFNet SIDD, Ivme Denoise v1) on GPU via DirectML. Disable to run on CPU."
                                                            } else {
                                                                "No hardware GPU detected — AI Denoise runs on CPU."
                                                            };
                                                            ui.label(RichText::new(desc).size(11.5).weak());
                                                        });
                                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                            if self.has_hardware_gpu {
                                                                if ui.checkbox(&mut self.settings.use_gpu_for_ai_denoise, "").changed() {
                                                                    changed = true;
                                                                }
                                                            } else {
                                                                let mut disabled_val = false;
                                                                ui.add_enabled(false, egui::Checkbox::new(&mut disabled_val, ""))
                                                                    .on_disabled_hover_text("No hardware GPU detected; running on CPU.");
                                                            }
                                                        });
                                                    });
                                                });
                                                ui.add_space(8.0);
                                                card_frame().show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    ui.horizontal(|ui| {
                                                        ui.vertical(|ui| {
                                                            ui.label(RichText::new("Use GPU (DirectML) for AI Sharpen").strong().size(13.0));
                                                            let desc = if self.has_hardware_gpu {
                                                                "Accelerate AI Sharpen (NAFNet Deblur, NAFNet REDS, Restormer) on GPU via DirectML. Disable to run on CPU."
                                                            } else {
                                                                "No hardware GPU detected — AI Sharpen runs on CPU."
                                                            };
                                                            ui.label(RichText::new(desc).size(11.5).weak());
                                                        });
                                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                            if self.has_hardware_gpu {
                                                                if ui.checkbox(&mut self.settings.use_gpu_for_ai_sharpen, "").changed() {
                                                                    changed = true;
                                                                }
                                                            } else {
                                                                let mut disabled_val = false;
                                                                ui.add_enabled(false, egui::Checkbox::new(&mut disabled_val, ""))
                                                                    .on_disabled_hover_text("No hardware GPU detected; running on CPU.");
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
                                            SettingsTab::Cache => {
                                                ui.label(RichText::new("Cache").strong().size(18.0));
                                                ui.label(RichText::new("Control retention and storage limits for generated previews, thumbnails, and depth maps.").size(12.0).weak());
                                                ui.add_space(12.0);

                                                card_frame().show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    ui.label(RichText::new("Automatic Cleanup").strong().size(13.0));
                                                    ui.label(RichText::new("Cleanup runs at startup, daily, and after changing these limits.").size(11.5).weak());
                                                    ui.add_space(8.0);
                                                    ui.horizontal(|ui| {
                                                        ui.label("Remove cache files older than");
                                                        if ui.add(egui::Slider::new(&mut self.settings.cache_max_age_days, 1..=365).suffix(" days")).changed() {
                                                            changed = true;
                                                            cache_cleanup_settings_changed = true;
                                                        }
                                                    });
                                                    ui.horizontal(|ui| {
                                                        ui.label("Maximum combined cache size");
                                                        if ui.add(egui::Slider::new(&mut self.settings.cache_max_size_mb, 256..=16384).suffix(" MiB")).changed() {
                                                            changed = true;
                                                            cache_cleanup_settings_changed = true;
                                                        }
                                                    });
                                                    ui.label(RichText::new(format!(
                                                        "Current limit: {:.1} GiB",
                                                        self.settings.cache_max_size_mb as f32 / 1024.0
                                                    )).size(11.5).weak());
                                                });

                                                ui.add_space(8.0);
                                                card_frame().show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    ui.label(RichText::new("Managed Caches").strong().size(13.0));
                                                    ui.label(RichText::new(format!(
                                                        "AI previews: {}",
                                                        self.app_paths.data_dir.join("cache").join("ai-preview").display()
                                                    )).size(11.5).weak());
                                                    ui.label(RichText::new(format!(
                                                        "Thumbnails: {}",
                                                        self.app_paths.data_dir.join("thumbs").display()
                                                    )).size(11.5).weak());
                                                    ui.label(RichText::new(format!(
                                                        "Depth maps: {}",
                                                        self.app_paths.data_dir.join("cache").join("depth").display()
                                                    )).size(11.5).weak());
                                                    ui.add_space(8.0);
                                                    ui.label(RichText::new("Only generated cache files are removed; photos, edits, and settings are not affected.").size(11.5).weak());
                                                    ui.add_space(6.0);
                                                    if ui.add_enabled(
                                                        !self.cache_cleanup_pending,
                                                        egui::Button::new("Clean Now"),
                                                    ).clicked() {
                                                        match self.cache_cleanup_tx.send(cache_maintenance::Request::CleanNow) {
                                                            Ok(()) => self.cache_cleanup_pending = true,
                                                            Err(error) => self.show_toast(
                                                                format!("Cache cleanup worker is unavailable: {error}"),
                                                                true,
                                                            ),
                                                        }
                                                    }
                                                    if self.cache_cleanup_pending {
                                                        ui.label(RichText::new("Cleaning caches…").size(11.5).weak());
                                                    }
                                                });
                                            }
                                        }
                                    });
                            },
                        );
                    });

                    if cache_cleanup_settings_changed {
                        let cleanup_settings =
                            cache_maintenance::CleanupSettings::from(&self.settings);
                        if let Err(error) = self
                            .cache_cleanup_tx
                            .send(cache_maintenance::Request::UpdateSettings(cleanup_settings))
                        {
                            self.show_toast(
                                format!("Could not update cache cleanup settings: {error}"),
                                true,
                            );
                        }
                    }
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
                            RichText::new(
                                "Co-authored by Gemini 4 Hydrogen, Meta Muse Ember 1.1 & GitHub Copilot Fusion",
                            )
                            .size(12.0)
                            .color(Color32::from_rgb(148, 163, 184)),
                        );
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new(format!(
                                "v{} · {}",
                                option_env!("RAWSUITE_BUILD_VERSION")
                                    .unwrap_or(env!("CARGO_PKG_VERSION")),
                                self.gpu_summary
                            ))
                            .size(11.0)
                            .weak(),
                        );
                    });
                });
            if ctx.input(|i| i.key_pressed(egui::Key::Escape) || i.key_pressed(egui::Key::Enter)) {
                open = false;
            }
            self.show_about_modal = open;
        }

        if self.show_export_modal {
            let mut open = self.show_export_modal;
            let mut cancel_clicked = false;
            let mut trigger_export: Option<(ExportFormat, PathBuf)> = None;
            let mut trigger_save_as: Option<(ExportFormat, PathBuf)> = None;
            let mut trigger_batch_export: Option<(ExportFormat, Vec<PathBuf>, bool)> = None;
            let visible_indices = self.visible_filmstrip_indices();
            let selected_paths: Vec<PathBuf> = visible_indices
                .iter()
                .filter(|idx| self.selected_indices.contains(idx))
                .filter_map(|&idx| self.filmstrip.get(idx).map(|i| i.path.clone()))
                .collect();
            let all_visible_paths: Vec<PathBuf> = visible_indices
                .iter()
                .filter_map(|&idx| self.filmstrip.get(idx).map(|i| i.path.clone()))
                .collect();
            let edited_paths: Vec<PathBuf> = visible_indices
                .iter()
                .filter_map(|&idx| {
                    let item = self.filmstrip.get(idx)?;
                    item.has_edits.then(|| item.path.clone())
                })
                .collect();
            let picked_paths: Vec<PathBuf> = visible_indices
                .iter()
                .filter_map(|&idx| {
                    let item = self.filmstrip.get(idx)?;
                    (item.pick_flag == PickFlag::Picked).then(|| item.path.clone())
                })
                .collect();
            let modal_size = Vec2::new(560.0, 470.0);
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
                            ui.selectable_value(
                                &mut self.export_dialog.format_kind,
                                ExportFormatKind::Dng,
                                "DNG",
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
                            ExportFormatKind::Dng => {
                                ui.label(
                                    RichText::new("Linear 16-bit DNG (Digital Negative) for RAW archival & editing workflows.")
                                        .size(11.5)
                                        .weak(),
                                );
                            }
                        }
                        let current_upscale_limit_err = if self.export_batch_scope
                            == ExportBatchScope::CurrentImage
                        {
                            self.loaded.as_ref().and_then(|loaded| {
                                let (cw, ch) = match &self.doc.crop.region {
                                    Some(r) => (
                                        ((loaded.raw.width as f32 * r.width).round() as u32).max(1),
                                        ((loaded.raw.height as f32 * r.height).round() as u32).max(1),
                                    ),
                                    None => (loaded.raw.width, loaded.raw.height),
                                };
                                rawsuite_develop_ai::validate_upscale_dimensions(cw, ch).err()
                            })
                        } else {
                            None
                        };
                        if self.export_dialog.format_kind != ExportFormatKind::Dng {
                            ui.add_space(4.0);
                            let allow_upscale_toggle = current_upscale_limit_err.is_none();
                            if !allow_upscale_toggle {
                                self.export_dialog.ai_upscale_2x = false;
                            }
                            ui.add_enabled_ui(allow_upscale_toggle, |ui| {
                                let resp = ui.checkbox(
                                    &mut self.export_dialog.ai_upscale_2x,
                                    "AI Upscale 2x (Swin2SR — max 4096px / 12 MP input)",
                                );
                                if let Some(msg) = &current_upscale_limit_err {
                                    resp.on_disabled_hover_text(msg);
                                }
                            });
                            if self.export_dialog.ai_upscale_2x {
                                ui.label(
                                    RichText::new(
                                        "AI Upscale 2× is enabled — output dimensions will be doubled (max 4096px / 12.0 MP input).",
                                    )
                                    .size(11.0)
                                    .strong()
                                    .color(Color32::from_rgb(248, 113, 113)),
                                );
                            }
                            if let Some(msg) = &current_upscale_limit_err {
                                ui.label(
                                    RichText::new(msg)
                                        .size(11.0)
                                        .color(Color32::from_rgb(248, 113, 113)),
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
                                    if ui.button("Browse...").clicked()
                                        && let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                            self.export_dialog.specific_dir =
                                                dir.to_string_lossy().to_string();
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
                    card().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new("Scope & Conflict Handling").strong().size(13.0));
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.selectable_value(
                                &mut self.export_batch_scope,
                                ExportBatchScope::CurrentImage,
                                "Current Image",
                            );
                            if !selected_paths.is_empty() {
                                ui.selectable_value(
                                    &mut self.export_batch_scope,
                                    ExportBatchScope::Selected,
                                    format!("Selected ({})", selected_paths.len()),
                                );
                            }
                            ui.selectable_value(
                                &mut self.export_batch_scope,
                                ExportBatchScope::AllVisible,
                                format!("All Visible ({})", all_visible_paths.len()),
                            );
                            ui.selectable_value(
                                &mut self.export_batch_scope,
                                ExportBatchScope::EditedOnly,
                                format!("Edited ({})", edited_paths.len()),
                            );
                            ui.selectable_value(
                                &mut self.export_batch_scope,
                                ExportBatchScope::PickedOnly,
                                format!("Picked ({})", picked_paths.len()),
                            );
                        });
                        if self.export_batch_scope != ExportBatchScope::CurrentImage {
                            ui.add_space(4.0);
                            ui.checkbox(
                                &mut self.export_dialog.batch_overwrite_existing,
                                "Overwrite existing files (uncheck to add _1, _2 suffix)",
                            );
                        }
                    });

                    ui.add_space(8.0);
                    let batch_paths = match self.export_batch_scope {
                        ExportBatchScope::CurrentImage => None,
                        ExportBatchScope::Selected => Some(&selected_paths),
                        ExportBatchScope::AllVisible => Some(&all_visible_paths),
                        ExportBatchScope::EditedOnly => Some(&edited_paths),
                        ExportBatchScope::PickedOnly => Some(&picked_paths),
                    };
                    if let Some(paths) = batch_paths {
                        ui.label(
                            RichText::new(format!(
                                "Batch Output: {} image(s) ({})",
                                paths.len(),
                                if self.export_dialog.batch_overwrite_existing {
                                    "overwrite existing"
                                } else {
                                    "add suffix on conflict"
                                }
                            ))
                            .size(11.5)
                            .color(Color32::from_rgb(148, 163, 184)),
                        );
                        ui.add_space(8.0);
                        let can_batch = !paths.is_empty();
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let enter_pressed =
                                can_batch && ctx.input(|i| i.key_pressed(egui::Key::Enter));
                            if ui
                                .add_enabled_ui(can_batch, |ui| {
                                    ui.add_sized(
                                        Vec2::new(130.0, 28.0),
                                        egui::Button::new(RichText::new("Batch Export").strong()),
                                    )
                                })
                                .inner
                                .clicked()
                                || enter_pressed
                            {
                                let fmt = match self.export_dialog.format_kind {
                                    ExportFormatKind::Jpeg => ExportFormat::Jpeg {
                                        quality: self.export_dialog.jpeg_quality,
                                    },
                                    ExportFormatKind::Png => ExportFormat::Png,
                                    ExportFormatKind::Tiff16 => ExportFormat::Tiff16,
                                    ExportFormatKind::Dng => ExportFormat::Dng,
                                };
                                trigger_batch_export = Some((
                                    fmt,
                                    paths.clone(),
                                    self.export_dialog.batch_overwrite_existing,
                                ));
                            }
                            if ui
                                .add_sized(Vec2::new(90.0, 28.0), egui::Button::new("Cancel"))
                                .clicked()
                            {
                                cancel_clicked = true;
                            }
                        });
                    } else if let Some(loaded) = &self.loaded {
                        let resolved = self.resolve_export_path(&loaded.path);
                        ui.label(
                            RichText::new(format!("Output: {}", resolved.display()))
                                .size(11.5)
                                .color(Color32::from_rgb(148, 163, 184)),
                        );
                        ui.add_space(8.0);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let current_fmt = || match self.export_dialog.format_kind {
                                ExportFormatKind::Jpeg => ExportFormat::Jpeg {
                                    quality: self.export_dialog.jpeg_quality,
                                },
                                ExportFormatKind::Png => ExportFormat::Png,
                                ExportFormatKind::Tiff16 => ExportFormat::Tiff16,
                                ExportFormatKind::Dng => ExportFormat::Dng,
                            };
                            let blocked_by_upscale_limit = self.export_dialog.ai_upscale_2x
                                && self.export_dialog.format_kind != ExportFormatKind::Dng
                                && self.loaded.as_ref().is_some_and(|loaded| {
                                    let (cw, ch) = match &self.doc.crop.region {
                                        Some(r) => (
                                            ((loaded.raw.width as f32 * r.width).round() as u32).max(1),
                                            ((loaded.raw.height as f32 * r.height).round() as u32).max(1),
                                        ),
                                        None => (loaded.raw.width, loaded.raw.height),
                                    };
                                    rawsuite_develop_ai::validate_upscale_dimensions(cw, ch).is_err()
                                });
                            let enter_pressed = !blocked_by_upscale_limit
                                && ctx.input(|i| i.key_pressed(egui::Key::Enter));
                            if ui
                                .add_enabled(
                                    !blocked_by_upscale_limit,
                                    egui::Button::new(RichText::new("Export").strong())
                                        .min_size(Vec2::new(110.0, 28.0)),
                                )
                                .clicked()
                                || enter_pressed
                            {
                                trigger_export = Some((current_fmt(), resolved.clone()));
                            }
                            if ui
                                .add_enabled(
                                    !blocked_by_upscale_limit,
                                    egui::Button::new("Save As...")
                                        .min_size(Vec2::new(105.0, 28.0)),
                                )
                                .on_hover_text("Choose destination in File Explorer without changing saved export settings")
                                .clicked()
                            {
                                trigger_save_as = Some((current_fmt(), resolved));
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
            if cancel_clicked || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                open = false;
            }
            self.show_export_modal = open;
            if let Some((fmt, out_path)) = trigger_export {
                if out_path.exists() {
                    self.pending_export_overwrite = Some((fmt, out_path));
                    self.show_export_modal = false;
                } else if self.export_current_to_path(fmt, &out_path) {
                    self.show_export_modal = false;
                }
            } else if let Some((fmt, suggested_path)) = trigger_save_as {
                let ext = fmt.default_extension();
                let mut dlg = rfd::FileDialog::new().add_filter(ext.to_uppercase(), &[ext]);
                if let Some(dir) = suggested_path.parent()
                    && !dir.as_os_str().is_empty()
                {
                    dlg = dlg.set_directory(dir);
                }
                if let Some(name) = suggested_path.file_name().and_then(|n| n.to_str()) {
                    dlg = dlg.set_file_name(name);
                }
                if let Some(chosen_path) = dlg.save_file()
                    && self.export_current_to_path(fmt, &chosen_path)
                {
                    self.show_export_modal = false;
                }
            } else if let Some((fmt, paths, overwrite_existing)) = trigger_batch_export
                && self.enqueue_batch_export(fmt, paths, overwrite_existing) > 0
            {
                self.show_export_modal = false;
            }
        }

        if let Some((fmt, out_path)) = self.pending_export_overwrite.clone() {
            let mut open = true;
            let mut overwrite = false;
            let mut cancel = false;
            let name = out_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("this file");
            egui::Window::new("Overwrite Existing File?")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(&ctx, |ui| {
                    ui.label(format!(
                        "'{name}' already exists at:\n{}\n\nDo you want to overwrite it?",
                        out_path.display()
                    ));
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui.button("Cancel").clicked() {
                            cancel = true;
                        }
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Overwrite").color(Color32::WHITE))
                                    .fill(Color32::from_rgb(185, 45, 45)),
                            )
                            .clicked()
                        {
                            overwrite = true;
                        }
                    });
                });
            if ctx.input(|i| i.key_pressed(egui::Key::Enter)) {
                overwrite = true;
            } else if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                cancel = true;
            }
            if overwrite {
                self.pending_export_overwrite = None;
                self.export_current_to_path(fmt, &out_path);
            } else if cancel || !open {
                self.pending_export_overwrite = None;
            }
        }

        if let Some(trash_paths) = self.pending_trash_paths.clone() {
            let mut open = true;
            let mut confirm = false;
            let mut cancel = false;
            let count = trash_paths.len();
            let title = if count > 1 {
                format!("Move {count} Images to Trash")
            } else {
                "Move to Trash".to_string()
            };
            let prompt = if count > 1 {
                format!(
                    "Move {count} selected images (and their sidecars, if any) to the Trash / Recycle Bin?"
                )
            } else {
                let name = trash_paths
                    .first()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .unwrap_or("this file");
                format!("Move '{name}' (and its sidecars, if any) to the Trash / Recycle Bin?")
            };
            egui::Window::new(title)
                .id(egui::Id::unique("rawsuite_develop_trash_modal"))
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(&ctx, |ui| {
                    ui.label(prompt);
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui.button("Cancel").clicked() {
                            cancel = true;
                        }
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Move to Trash (D)").color(Color32::WHITE),
                                )
                                .fill(Color32::from_rgb(180, 45, 45)),
                            )
                            .on_hover_text("Press D or Enter to confirm, Esc to cancel")
                            .clicked()
                        {
                            confirm = true;
                        }
                    });
                });
            if ctx.input(|i| i.key_pressed(egui::Key::Enter) || i.key_pressed(egui::Key::D)) {
                confirm = true;
            } else if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                cancel = true;
            }
            if confirm {
                self.confirm_trash_file();
            } else if cancel || !open {
                self.pending_trash_paths = None;
            }
        }

        if let Some((mask_ids, union)) = self.pending_mask_combine.clone() {
            let mut open = true;
            let mut confirm = false;
            let mut cancel = false;
            let action = if union { "Merge" } else { "Intersect" };
            let sep = if union { " + " } else { " & " };
            let names: Vec<&str> = self
                .doc
                .masks
                .iter()
                .filter(|m| mask_ids.contains(&m.id))
                .map(|m| m.label.as_str())
                .collect();
            let combined_name = names.join(sep);
            egui::Window::new(format!("{action} Checked Masks"))
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(&ctx, |ui| {
                    ui.label(format!(
                        "{action} {} checked masks into \"{combined_name}\"?",
                        names.len()
                    ));
                    ui.label(
                        RichText::new("This replaces the checked masks with a single rasterized mask.")
                            .weak()
                            .size(11.0),
                    );
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui.button("Cancel").clicked() {
                            cancel = true;
                        }
                        if ui
                            .button(RichText::new(action).strong().color(Color32::WHITE))
                            .clicked()
                        {
                            confirm = true;
                        }
                    });
                });
            if ctx.input(|i| i.key_pressed(egui::Key::Enter)) {
                confirm = true;
            } else if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                cancel = true;
            }
            if confirm {
                self.pending_mask_combine = None;
                self.combine_checked_masks(&mask_ids, union);
            } else if cancel || !open {
                self.pending_mask_combine = None;
            }
        }

        if let Some((_mask_id, mask_label)) = self.pending_delete_mask.clone() {
            let mut open = true;
            let mut confirm = false;
            let mut cancel = false;
            egui::Window::new("Delete Mask")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(&ctx, |ui| {
                    ui.label(format!("Delete mask '{mask_label}'?"));
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui.button("Cancel").clicked() {
                            cancel = true;
                        }
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Delete Mask").color(Color32::WHITE),
                                )
                                .fill(Color32::from_rgb(180, 45, 45)),
                            )
                            .on_hover_text("Press Enter to confirm, Esc to cancel")
                            .clicked()
                        {
                            confirm = true;
                        }
                    });
                });
            if ctx.input(|i| i.key_pressed(egui::Key::Enter)) {
                confirm = true;
            } else if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                cancel = true;
            }
            if confirm {
                self.confirm_delete_mask();
            } else if cancel || !open {
                self.pending_delete_mask = None;
            }
        }

        if let Some(path) = self.pending_clear_sidecar_path.clone() {
            let filename = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("image");
            let mut open = true;
            let mut confirm = false;
            let mut cancel = false;
            egui::Window::new("Clear Edits & Sidecar")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(&ctx, |ui| {
                    ui.label(format!(
                        "Reset all edits, clear history, and move sidecar files (.rawsuite-develop.json / .xmp) for '{filename}' to Trash?"
                    ));
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui.button("Cancel").clicked() {
                            cancel = true;
                        }
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Clear & Remove").color(Color32::WHITE),
                                )
                                .fill(Color32::from_rgb(180, 45, 45)),
                            )
                            .on_hover_text("Press Enter or D to confirm, Esc to cancel")
                            .clicked()
                        {
                            confirm = true;
                        }
                    });
                });
            if ctx.input(|i| i.key_pressed(egui::Key::D) || i.key_pressed(egui::Key::Enter)) {
                confirm = true;
            } else if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                cancel = true;
            }
            if confirm {
                self.confirm_clear_sidecar();
            } else if cancel || !open {
                self.pending_clear_sidecar_path = None;
            }
        }

        if let Some(toast) = &self.toast {
            if Instant::now() < toast.expires_at {
                let max_w = (ctx.content_rect().width() - 64.0).clamp(240.0, 760.0);
                egui::Area::new(egui::Id::unique("rawsuite_develop_toast"))
                    .order(egui::Order::Tooltip)
                    .interactable(false)
                    .anchor(egui::Align2::CENTER_TOP, Vec2::new(0.0, 48.0))
                    .default_width(max_w)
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
                                ui.set_max_width(max_w);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&toast.message).color(Color32::WHITE),
                                    )
                                    .extend(),
                                );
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

                let frame_resp = egui::Frame::new()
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
                            let tab_btn = ui.add(egui::Button::new(lbl).frame(false));
                            if tab_btn.clicked() {
                                switch_to = Some(i);
                            }
                            if tab_count > 1 && tab_btn.middle_clicked() {
                                close_idx = Some(i);
                            }
                            if tab_count > 1
                                && ui
                                    .add(
                                        egui::Button::new(RichText::new("×").size(12.0).weak())
                                            .frame(false),
                                    )
                                    .clicked()
                            {
                                close_idx = Some(i);
                            }
                        });
                    });
                if tab_count > 1 && frame_resp.response.middle_clicked() {
                    close_idx = Some(i);
                }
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

    fn sync_tab_viewports(&mut self) -> bool {
        let active_viewport = UiTabViewportState {
            fit_to_screen: self.ui_state.fit_to_screen,
            zoom: self.ui_state.zoom,
            pan: [self.pan.x, self.pan.y],
        };
        if let Some(tab) = self.tabs.get_mut(self.active_tab_idx) {
            tab.viewport = active_viewport;
        }

        let tab_viewports: HashMap<PathBuf, UiTabViewportState> = self
            .tabs
            .iter()
            .enumerate()
            .filter_map(|(index, tab)| {
                let folder = if index == self.active_tab_idx {
                    self.current_folder.as_ref()
                } else {
                    tab.folder.as_ref()
                }?;
                Some((folder.clone(), tab.viewport))
            })
            .collect();
        if self.ui_state.tab_viewports == tab_viewports {
            false
        } else {
            self.ui_state.tab_viewports = tab_viewports;
            true
        }
    }

    fn sync_ui_state(&mut self, ctx: &egui::Context, force_save: bool) {
        let mut changed = self.ui_state.active_tab_index != self.active_tab_idx
            || self.ui_state.export_params != self.export_dialog;
        changed |= self.sync_tab_viewports();

        let mut open_folders_match = self.ui_state.open_folders.len() == self.tabs.len();
        if open_folders_match {
            for (i, t) in self.tabs.iter().enumerate() {
                let expected = if i == self.active_tab_idx {
                    &self.current_folder
                } else {
                    &t.folder
                };
                if expected.as_ref() != self.ui_state.open_folders.get(i) {
                    open_folders_match = false;
                    break;
                }
            }
        }
        if !open_folders_match {
            self.ui_state.open_folders = self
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
            changed = true;
        }
        if self.ui_state.active_tab_index != self.active_tab_idx {
            self.ui_state.active_tab_index = self.active_tab_idx;
            changed = true;
        }
        if self.ui_state.export_params != self.export_dialog {
            self.ui_state.export_params = self.export_dialog.clone();
            changed = true;
        }
        let pan_arr = [self.pan.x, self.pan.y];
        if (self.ui_state.pan[0] - pan_arr[0]).abs() > 0.5
            || (self.ui_state.pan[1] - pan_arr[1]).abs() > 0.5
        {
            self.ui_state.pan = pan_arr;
            changed = true;
        }

        ctx.input(|i| {
            let vp = i.viewport();
            if !self.is_fullscreen && !self.fullscreen_changed_this_frame {
                if let Some(maximized) = vp.maximized
                    && self.ui_state.maximized != maximized
                {
                    self.ui_state.maximized = maximized;
                    changed = true;
                }
                if !self.ui_state.maximized {
                    if let Some(inner) = vp.inner_rect
                        && inner.width() >= 300.0
                        && inner.height() >= 200.0
                    {
                        let sz = [inner.width(), inner.height()];
                        if self.ui_state.window_size != sz {
                            self.ui_state.window_size = sz;
                            changed = true;
                        }
                    }
                    if let Some(outer) = vp.outer_rect {
                        let pos = Some([outer.min.x, outer.min.y]);
                        if self.ui_state.window_pos != pos {
                            self.ui_state.window_pos = pos;
                            changed = true;
                        }
                    }
                }
            }
        });
        self.fullscreen_changed_this_frame = false;

        if changed {
            self.ui_state_dirty = true;
        }
        if force_save {
            self.ui_state.pan = [self.pan.x, self.pan.y];
        let _ = save_ui_state(&self.app_paths, &self.ui_state);
            self.ui_state_dirty = false;
            self.last_ui_save = Instant::now();
        } else if self.ui_state_dirty && self.last_ui_save.elapsed() > Duration::from_secs(1) {
            let paths = self.app_paths.clone();
            let snapshot = self.ui_state.clone();
            std::thread::spawn(move || {
                let _ = save_ui_state(&paths, &snapshot);
            });
            self.ui_state_dirty = false;
            self.last_ui_save = Instant::now();
        }
    }

    pub(super) fn default_tone_mapper_for_path(&self, path: &Path) -> ToneMapperChoice {
        default_tone_mapper_for_path(path, self.settings.default_tone_mapper)
    }

    pub(super) fn default_tone_mapper_for_current(&self) -> ToneMapperChoice {
        default_tone_mapper_for_path(&self.doc.source_path, self.settings.default_tone_mapper)
    }

    fn set_fullscreen(&mut self, ctx: &egui::Context, fullscreen: bool) {
        self.pending_startup_fullscreen = false;
        if self.is_fullscreen == fullscreen {
            return;
        }
        self.is_fullscreen = fullscreen;
        self.ui_state.fullscreen = fullscreen;
        self.ui_state_dirty = true;
        self.fullscreen_changed_this_frame = true;
        self.scroll_filmstrip_to_selected = true;
        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(fullscreen));
    }
}

impl Drop for RawSuiteDevelopApp {
    fn drop(&mut self) {
        self.cancel_mask_detection();
        self.cancel_depth_estimation();
        if let Some(cancel) = self.active_ai_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
        }
        self.sync_tab_viewports();
        self.ui_state.pan = [self.pan.x, self.pan.y];
        let _ = save_ui_state(&self.app_paths, &self.ui_state);
        let _ = self.ai_tx.send(ai_worker::Request::Shutdown);
        let _ = self.mask_tx.send(mask_worker::Request::Shutdown);
        let _ = self.depth_tx.send(depth_worker::Request::Shutdown);
        let _ = self.decode_tx.send(DecodeRequest::Shutdown);
        self.free_loaded_egui_textures();
    }
}

#[allow(dead_code)]
fn _keep_unused_imports_clean(_: ColorLabel, _: HashSet<u8>) {}

/// Pure Shift+Arrow selection math over the visible thumbnail indices.
///
/// Returns `(anchor, target, range)`: `target` is `current` stepped by `delta` (clamped to the
/// visible list, defaulting to its first item when nothing/current is not visible), `anchor` is
/// the existing selection anchor when visible else `current`'s position, and `range` is every
/// visible index between anchor and target inclusive.
fn shift_step_selection(
    vis: &[usize],
    anchor: Option<usize>,
    current: Option<usize>,
    delta: isize,
) -> Option<(usize, usize, Vec<usize>)> {
    if vis.is_empty() {
        return None;
    }
    let cur_pos = current
        .and_then(|idx| vis.iter().position(|&v| v == idx))
        .unwrap_or(0);
    let target_pos = (cur_pos as isize + delta).clamp(0, vis.len() as isize - 1) as usize;
    let anchor_pos = anchor
        .and_then(|idx| vis.iter().position(|&v| v == idx))
        .unwrap_or(cur_pos);
    let (lo, hi) = if anchor_pos <= target_pos {
        (anchor_pos, target_pos)
    } else {
        (target_pos, anchor_pos)
    };
    Some((vis[anchor_pos], vis[target_pos], vis[lo..=hi].to_vec()))
}

fn combine_ai_mask_coverage(base: &[u8], incoming: &[u8], subtract: bool) -> Vec<u8> {
    base.iter()
        .zip(incoming.iter())
        .map(|(&dst, &src)| {
            if subtract {
                let keep = 1.0 - src as f32 / 255.0;
                ((dst as f32) * keep).round().clamp(0.0, 255.0) as u8
            } else {
                dst.max(src)
            }
        })
        .collect()
}

fn has_detected_coverage(coverage: &[u8]) -> bool {
    coverage.iter().any(|&v| v >= 128)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unchecked_mask_local_edits_are_ignored_for_render_and_export() {
        let default_develop = DevelopParams::default();
        let edited = DevelopParams {
            exposure: 1.25,
            ..Default::default()
        };
        let mut mask = MaskLayer {
            id: 9,
            label: "Sky".into(),
            kind: MaskKind::Brush,
            develop_override: edited,
            local_adjustments_enabled: true,
            enabled: false,
            brush_strokes: vec![],
            linear_gradient: None,
            radial_gradient: None,
            segmentation: None,
            segmentation_model_id: None,
            invert: false,
            segmentation_feather: 0.0,
            opacity: 1.0,
        };
        assert!(!mask_has_active_local_edits(&mask, &default_develop));
        mask.enabled = true;
        assert!(mask_has_active_local_edits(&mask, &default_develop));
    }

    #[test]
    fn ai_denoise_mask_selection_requires_an_enabled_nonempty_brush() {
        let params = rawsuite_develop_core::AiDenoiseParams {
            mask_id: Some(7),
            ..Default::default()
        };
        let brush_mask = MaskLayer {
            id: 7,
            label: "Subject".into(),
            kind: MaskKind::Brush,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            enabled: true,
            brush_strokes: vec![BrushStroke {
                subtract: false,
                points: vec![[0.5, 0.5]],
                radius: 0.1,
                hardness: 0.75,
            }],
            linear_gradient: None,
            radial_gradient: None,
            segmentation: None,
            segmentation_model_id: None,
            segmentation_feather: 0.0,
            invert: false,
            opacity: 1.0,
        };

        assert_eq!(
            ai_denoise_mask_layers(&params, std::slice::from_ref(&brush_mask)).unwrap(),
            vec![brush_mask.clone()]
        );
        assert!(ai_denoise_mask_layers(&params, &[]).is_err());

        let mut disabled_mask = brush_mask.clone();
        disabled_mask.enabled = false;
        assert!(ai_denoise_mask_layers(&params, &[disabled_mask]).is_err());

        let mut empty_mask = brush_mask;
        empty_mask.brush_strokes.clear();
        assert!(ai_denoise_mask_layers(&params, &[empty_mask]).is_err());
    }

    #[test]
    fn ai_denoise_without_mask_targets_whole_image() {
        assert!(
            ai_denoise_mask_layers(&rawsuite_develop_core::AiDenoiseParams::default(), &[])
                .unwrap()
                .is_empty()
        );
    }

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
    fn shift_step_selection_extends_from_anchor() {
        let vis = [10, 20, 30, 40];
        // Step away from the anchor extends the range on either side.
        assert_eq!(
            shift_step_selection(&vis, Some(20), Some(20), 1),
            Some((20, 30, vec![20, 30]))
        );
        assert_eq!(
            shift_step_selection(&vis, Some(20), Some(20), -1),
            Some((20, 10, vec![10, 20]))
        );
        // Stepping back shrinks toward the anchor, then flips to the other side past it.
        assert_eq!(
            shift_step_selection(&vis, Some(10), Some(30), -1),
            Some((10, 20, vec![10, 20]))
        );
        assert_eq!(
            shift_step_selection(&vis, Some(20), Some(20), -1),
            Some((20, 10, vec![10, 20]))
        );
        assert_eq!(
            shift_step_selection(&vis, Some(20), Some(10), -1),
            Some((20, 10, vec![10, 20]))
        );
        // Stepping back onto the anchor collapses to the single anchor thumbnail.
        assert_eq!(
            shift_step_selection(&vis, Some(20), Some(10), 1),
            Some((20, 20, vec![20]))
        );
    }

    #[test]
    fn shift_step_selection_fallbacks_and_clamping() {
        let vis = [10, 20, 30, 40];
        // No anchor: the current thumbnail becomes the anchor.
        assert_eq!(
            shift_step_selection(&vis, None, Some(30), 1),
            Some((30, 40, vec![30, 40]))
        );
        // Anchor not in the visible list: fall back to the current position.
        assert_eq!(
            shift_step_selection(&vis, Some(999), Some(20), 1),
            Some((20, 30, vec![20, 30]))
        );
        // Nothing current: start from the first visible thumbnail.
        assert_eq!(
            shift_step_selection(&vis, None, None, 1),
            Some((10, 20, vec![10, 20]))
        );
        // Clamped at both ends, range still spans anchor..target.
        assert_eq!(
            shift_step_selection(&vis, Some(30), Some(40), 1),
            Some((30, 40, vec![30, 40]))
        );
        assert_eq!(
            shift_step_selection(&vis, Some(30), Some(10), -1),
            Some((30, 10, vec![10, 20, 30]))
        );
        // Range is over visible positions, not contiguous global indices (filtered list).
        assert_eq!(
            shift_step_selection(&[2, 5, 9], Some(5), Some(5), 1),
            Some((5, 9, vec![5, 9]))
        );
        assert_eq!(shift_step_selection(&[], None, None, 1), None);
    }

    #[test]
    fn fit_zoom_scales_proportionally() {
        let z = compute_fit_zoom(Vec2::new(1024.0, 524.0), 2000, 1000);
        assert!((z - 0.5).abs() < 0.01);
    }

    #[test]
    fn tab_viewport_state_keeps_zoom_independent_per_folder() {
        let tab_viewports = HashMap::from([
            (
                PathBuf::from("/photos/one"),
                UiTabViewportState {
                    fit_to_screen: false,
                    zoom: 2.0,
                    pan: [120.0, -40.0],
                },
            ),
            (
                PathBuf::from("/photos/two"),
                UiTabViewportState {
                    fit_to_screen: false,
                    zoom: 3.0,
                    pan: [-85.0, 60.0],
                },
            ),
        ]);

        assert_eq!(
            find_tab_viewport(&tab_viewports, Path::new("/photos/one"))
                .expect("first tab viewport")
                .zoom,
            2.0
        );
        assert_eq!(
            find_tab_viewport(&tab_viewports, Path::new("/photos/two"))
                .expect("second tab viewport")
                .zoom,
            3.0
        );
        assert_eq!(
            find_tab_viewport(&tab_viewports, Path::new("/photos/one"))
                .expect("first tab viewport")
                .pan,
            [120.0, -40.0]
        );
        assert_eq!(
            find_tab_viewport(&tab_viewports, Path::new("/photos/two"))
                .expect("second tab viewport")
                .pan,
            [-85.0, 60.0]
        );
    }

    #[test]
    fn embedded_splash_icon_decodes() {
        let icon = eframe::icon_data::from_png_bytes(APP_ICON_512).expect("valid 512px PNG");
        assert_eq!(icon.width, 512);
        assert_eq!(icon.height, 512);
    }

    #[test]
    fn find_filmstrip_index_matches_case_and_path_variants() {
        let items = vec![
            FilmstripItem {
                path: PathBuf::from(r"P:\Photos\DSC00001.ARW"),
                filename: "DSC00001.ARW".to_string(),
                has_edits: false,
                pick_flag: PickFlag::Unmarked,
                rating: 0,
                export_status: ExportStatus::None,
            },
            FilmstripItem {
                path: PathBuf::from(r"P:\Photos\DSC04392.ARW"),
                filename: "DSC04392.ARW".to_string(),
                has_edits: false,
                pick_flag: PickFlag::Unmarked,
                rating: 0,
                export_status: ExportStatus::None,
            },
        ];
        assert_eq!(
            find_filmstrip_index(&items, Path::new(r"P:\Photos\DSC04392.ARW")),
            Some(1)
        );
        assert_eq!(
            find_filmstrip_index(&items, Path::new(r"p:/photos/dsc04392.arw")),
            Some(1)
        );
        assert_eq!(
            find_filmstrip_index(&items, Path::new(r"P:\Photos\MISSING.ARW")),
            None
        );
    }

    #[test]
    fn ai_denoise_mask_selection_accepts_ai_selection_with_segmentation() {
        let params = rawsuite_develop_core::AiDenoiseParams {
            mask_id: Some(11),
            ..Default::default()
        };
        let raster = rawsuite_develop_core::MaskRaster {
            width: 2,
            height: 2,
            compressed_coverage: vec![1, 2, 3],
        };
        let ai_mask = MaskLayer {
            id: 11,
            label: "Sky".into(),
            kind: MaskKind::AiSelection,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            enabled: true,
            brush_strokes: Vec::new(),
            linear_gradient: None,
            radial_gradient: None,
            segmentation: Some(raster),
            segmentation_model_id: Some("model".into()),
            segmentation_feather: 0.02,
            invert: false,
            opacity: 1.0,
        };
        assert_eq!(
            ai_denoise_mask_layers(&params, std::slice::from_ref(&ai_mask)).unwrap(),
            vec![ai_mask.clone()]
        );

        let multi_params = rawsuite_develop_core::AiDenoiseParams {
            mask_ids: vec![11, 13],
            ..Default::default()
        };
        let mut second_mask = ai_mask.clone();
        second_mask.id = 13;
        second_mask.label = "Subject".into();
        assert_eq!(
            ai_denoise_mask_layers(&multi_params, &[ai_mask, second_mask])
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn ai_denoise_mask_selection_rejects_unsupported_mask_kind() {
        let params = rawsuite_develop_core::AiDenoiseParams {
            mask_id: Some(12),
            ..Default::default()
        };
        let gradient_mask = MaskLayer {
            id: 12,
            label: "Grad".into(),
            kind: MaskKind::LinearGradient,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            enabled: true,
            brush_strokes: vec![BrushStroke {
                subtract: false,
                points: vec![[0.5, 0.5]],
                radius: 0.1,
                hardness: 0.5,
            }],
            linear_gradient: None,
            radial_gradient: None,
            segmentation: None,
            segmentation_model_id: None,
            segmentation_feather: 0.0,
            invert: false,
            opacity: 1.0,
        };
        assert!(ai_denoise_mask_layers(&params, &[gradient_mask]).is_err());
    }

    #[test]
    fn mask_layer_revision_changes_on_mask_edits() {
        assert_eq!(mask_layer_revision(None), 0);
        let mut mask = MaskLayer {
            id: 3,
            label: "Brush".into(),
            kind: MaskKind::Brush,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            enabled: true,
            brush_strokes: vec![BrushStroke {
                subtract: false,
                points: vec![[0.25, 0.25]],
                radius: 0.05,
                hardness: 0.8,
            }],
            linear_gradient: None,
            radial_gradient: None,
            segmentation: None,
            segmentation_model_id: None,
            segmentation_feather: 0.0,
            invert: false,
            opacity: 1.0,
        };
        let base = mask_layer_revision(Some(&mask));
        assert_ne!(base, 0);

        mask.invert = true;
        let inverted = mask_layer_revision(Some(&mask));
        assert_ne!(inverted, base);

        mask.enabled = false;
        assert_ne!(mask_layer_revision(Some(&mask)), inverted);
    }

    #[test]
    fn compute_fit_zoom_handles_zero_dimensions_and_caps_at_2x() {
        assert_eq!(compute_fit_zoom(Vec2::new(800.0, 600.0), 0, 1000), 1.0);
        assert_eq!(compute_fit_zoom(Vec2::new(800.0, 600.0), 1000, 0), 1.0);
        assert_eq!(compute_fit_zoom(Vec2::new(4000.0, 4000.0), 100, 100), 2.0);
    }

    #[test]
    fn empty_doc_sets_filename_and_default_params() {
        let doc = empty_doc(PathBuf::from("Photos").join("DSC01234.ARW"));
        assert_eq!(doc.source_fingerprint.filename, "DSC01234.ARW");
        assert_eq!(doc.develop, DevelopParams::default());
        assert!(doc.masks.is_empty());
    }

    #[test]
    fn build_filmstrip_items_populates_filenames_and_defaults() {
        let items = build_filmstrip_items(
            None,
            vec![
                PathBuf::from("NonExistent").join("A.ARW"),
                PathBuf::from("NonExistent").join("B.DNG"),
            ],
        );
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].filename, "A.ARW");
        assert_eq!(items[1].filename, "B.DNG");
        assert!(!items[0].has_edits);
        assert_eq!(items[0].pick_flag, PickFlag::Unmarked);
        assert_eq!(items[0].rating, 0);
        assert_eq!(items[0].export_status, ExportStatus::None);
    }

    #[cfg(windows)]
    #[test]
    fn windows_explorer_path_normalizes_slashes_and_unc_prefix() {
        let win = windows_explorer_path(Path::new(r"\\?\D:/Photos/Trip/DSC00001.ARW"));
        assert!(!win.starts_with(r"\\?\"));
        assert!(!win.contains('/'));
        assert_eq!(win, r"D:\Photos\Trip\DSC00001.ARW");
    }

    #[test]
    fn default_tone_mapper_is_neutral_for_raster_and_setting_for_raw() {
        assert_eq!(
            default_tone_mapper_for_path(Path::new("photo.jpg"), ToneMapperChoice::AgX),
            ToneMapperChoice::Neutral
        );
        assert_eq!(
            default_tone_mapper_for_path(Path::new("photo.png"), ToneMapperChoice::Sigmoid),
            ToneMapperChoice::Neutral
        );
        assert_eq!(
            default_tone_mapper_for_path(Path::new("photo.ARW"), ToneMapperChoice::AgX),
            ToneMapperChoice::AgX
        );
    }

    #[test]
    fn has_detected_coverage_rejects_empty_or_subthreshold_masks() {
        assert!(!has_detected_coverage(&[]));
        assert!(!has_detected_coverage(&[0, 32, 127]));
        assert!(has_detected_coverage(&[0, 128, 0]));
        assert!(has_detected_coverage(&[0, 255]));
    }

    #[test]
    fn filter_compare_left_layers_defaults_empty_and_respects_enabled_flag() {
        let make = |id: u64, label: &str, enabled: bool| EditLayer {
            id,
            label: label.to_string(),
            enabled,
            mask_ids: Vec::new(),
            mask_opacities: HashMap::new(),
            kind: EditLayerKind::Develop(DevelopParams::default()),
        };
        let layers = vec![
            make(1, "Base", true),
            make(2, "Disabled", false),
            make(3, "Color", true),
        ];

        assert!(filter_compare_left_layers(&layers, &HashSet::new()).is_empty());

        let selected: HashSet<u64> = [1, 2, 3, 99].into_iter().collect();
        let filtered = filter_compare_left_layers(&layers, &selected);
        let ids: Vec<u64> = filtered.iter().map(|l| l.id).collect();
        assert_eq!(ids, vec![1, 3]);
    }
}
