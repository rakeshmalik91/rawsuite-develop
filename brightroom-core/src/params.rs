use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// White-balance parameters: correlated color temperature + green/magenta tint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WhiteBalance {
    /// Correlated color temperature in Kelvin (e.g. 5500.0).
    pub temperature: f32,
    /// Green <-> magenta tint shift (-150.0..=150.0).
    pub tint: f32,
}

impl Default for WhiteBalance {
    fn default() -> Self {
        Self {
            temperature: 5500.0,
            tint: 0.0,
        }
    }
}

/// Core develop / processing parameters applied to the whole image or inside a mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DevelopParams {
    pub white_balance: WhiteBalance,
    /// Exposure compensation in EV stops (-5.0..=5.0).
    pub exposure: f32,
    /// Contrast, nominal range -100..=100.
    pub contrast: f32,
    /// Highlights recovery/boost (-100..=100).
    pub highlights: f32,
    /// Shadows lift/crush (-100..=100).
    pub shadows: f32,
    /// Whites point adjustment (-100..=100).
    pub whites: f32,
    /// Blacks point adjustment (-100..=100).
    pub blacks: f32,
    /// Global saturation (-100..=100).
    pub saturation: f32,
    /// Selective vibrance (-100..=100).
    pub vibrance: f32,
}

impl Default for DevelopParams {
    fn default() -> Self {
        Self {
            white_balance: WhiteBalance::default(),
            exposure: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            saturation: 0.0,
            vibrance: 0.0,
        }
    }
}

/// A normalized crop region where all coordinates are 0.0..=1.0 relative to the source image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CropRegion {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Default for CropRegion {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        }
    }
}

/// Crop and rotation parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CropParams {
    /// Locked aspect ratio as (width, height). `None` means free-form.
    pub aspect_ratio: Option<(u32, u32)>,
    /// Rotation in degrees (includes straighten angle).
    pub rotation_degrees: f32,
    /// Normalized crop rectangle. `None` = full frame.
    pub region: Option<CropRegion>,
}

impl Default for CropParams {
    fn default() -> Self {
        Self {
            aspect_ratio: None,
            rotation_degrees: 0.0,
            region: None,
        }
    }
}

/// Which display/view tone-mapper to apply at the end of the scene-referred pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ToneMapperChoice {
    #[default]
    AgX,
    Sigmoid,
    Neutral,
}

/// Scene-referred working color space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum WorkingColorSpace {
    #[default]
    LinearRec2020,
    ACEScg,
}

/// Demosaic quality tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DemosaicQuality {
    FastBilinear,
    #[default]
    Rcd,
    Amaze,
    Markesteijn,
}

/// Culling pick flag (aligned with SmartCull & Lightroom `lr:pick`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PickFlag {
    Picked,
    #[default]
    Unmarked,
    Rejected,
}

/// Organizational color label (aligned with XMP `xmp:Label`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorLabel {
    Red,
    Yellow,
    Green,
    Blue,
    Purple,
}

impl ColorLabel {
    pub fn as_xmp_str(&self) -> &'static str {
        match self {
            Self::Red => "Red",
            Self::Yellow => "Yellow",
            Self::Green => "Green",
            Self::Blue => "Blue",
            Self::Purple => "Purple",
        }
    }

    pub fn from_xmp_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "red" => Some(Self::Red),
            "yellow" => Some(Self::Yellow),
            "green" => Some(Self::Green),
            "blue" => Some(Self::Blue),
            "purple" | "magenta" => Some(Self::Purple),
            _ => None,
        }
    }
}

/// The geometric/luminance kind of a local adjustment mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MaskKind {
    Brush,
    LinearGradient,
    RadialGradient,
    LuminanceRange,
    HueRange,
}

/// A local-adjustment mask layer with its own develop overrides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaskLayer {
    pub id: u64,
    pub label: String,
    pub kind: MaskKind,
    /// Local adjustments applied only within this mask.
    pub develop_override: DevelopParams,
    pub enabled: bool,
}

/// Backdrop luminance mode for the darkroom canvas surround (§7.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BackdropMode {
    #[default]
    Dark,
    Neutral18Gray,
    Light,
}

/// Application-level user preferences (§8).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub working_space: WorkingColorSpace,
    pub default_tone_mapper: ToneMapperChoice,
    pub demosaic_quality: DemosaicQuality,
    pub proxy_max_edge: u32,
    pub export_tile_size: u32,
    pub backdrop: BackdropMode,
    pub auto_write_xmp: bool,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            working_space: WorkingColorSpace::LinearRec2020,
            default_tone_mapper: ToneMapperChoice::AgX,
            demosaic_quality: DemosaicQuality::Rcd,
            proxy_max_edge: 2560,
            export_tile_size: 1024,
            backdrop: BackdropMode::Dark,
            auto_write_xmp: true,
        }
    }
}

/// Persisted viewport comparison mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UiViewMode {
    #[default]
    Develop,
    SplitCompare,
}

/// Persisted filmstrip filter mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UiFilmstripFilter {
    #[default]
    All,
    Picked,
    Rated1Plus,
}

fn default_true() -> bool {
    true
}

fn default_window_size() -> [f32; 2] {
    [1440.0, 900.0]
}

fn default_left_drawer_width() -> f32 {
    210.0
}

fn default_right_inspector_width() -> f32 {
    290.0
}

fn default_filmstrip_height() -> f32 {
    84.0
}

fn default_split_pos() -> f32 {
    0.5
}

fn default_zoom() -> f32 {
    1.0
}

/// Persisted window geometry, panel layout, component states, and open files/folder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiState {
    // Window state
    #[serde(default = "default_window_size")]
    pub window_size: [f32; 2],
    pub window_pos: Option<[f32; 2]>,
    #[serde(default = "default_true")]
    pub maximized: bool,

    // Panel visibility & dimensions
    #[serde(default = "default_true")]
    pub show_left_drawer: bool,
    #[serde(default = "default_left_drawer_width")]
    pub left_drawer_width: f32,
    #[serde(default = "default_true")]
    pub show_right_inspector: bool,
    #[serde(default = "default_right_inspector_width")]
    pub right_inspector_width: f32,
    #[serde(default = "default_true")]
    pub show_filmstrip: bool,
    #[serde(default = "default_filmstrip_height")]
    pub filmstrip_height: f32,

    // Collapsible sections
    #[serde(default = "default_true")]
    pub presets_open: bool,
    #[serde(default = "default_true")]
    pub snapshots_open: bool,
    #[serde(default = "default_true")]
    pub history_open: bool,
    #[serde(default = "default_true")]
    pub wb_open: bool,
    #[serde(default = "default_true")]
    pub light_open: bool,
    #[serde(default = "default_true")]
    pub color_open: bool,
    pub crop_open: bool,

    // Component & viewport states
    pub view_mode: UiViewMode,
    #[serde(default = "default_split_pos")]
    pub split_pos: f32,
    pub clipping_overlay: bool,
    pub filmstrip_filter: UiFilmstripFilter,
    #[serde(default = "default_true")]
    pub fit_to_screen: bool,
    #[serde(default = "default_zoom")]
    pub zoom: f32,

    // Open files & session
    pub open_folder: Option<PathBuf>,
    pub open_files: Vec<PathBuf>,
    pub active_file: Option<PathBuf>,
    pub was_synthetic_demo: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            window_size: default_window_size(),
            window_pos: None,
            maximized: true,
            show_left_drawer: true,
            left_drawer_width: default_left_drawer_width(),
            show_right_inspector: true,
            right_inspector_width: default_right_inspector_width(),
            show_filmstrip: true,
            filmstrip_height: default_filmstrip_height(),
            presets_open: true,
            snapshots_open: true,
            history_open: true,
            wb_open: true,
            light_open: true,
            color_open: true,
            crop_open: false,
            view_mode: UiViewMode::Develop,
            split_pos: default_split_pos(),
            clipping_overlay: false,
            filmstrip_filter: UiFilmstripFilter::All,
            fit_to_screen: true,
            zoom: default_zoom(),
            open_folder: None,
            open_files: Vec::new(),
            active_file: None,
            was_synthetic_demo: false,
        }
    }
}
