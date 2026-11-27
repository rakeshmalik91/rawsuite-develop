use std::fs;
use std::path::{Path, PathBuf};

use rawsuite_develop_core::{AppSettings, UiState};
use directories::{BaseDirs, ProjectDirs};

use crate::error::SidecarError;

/// Standard application settings & cache paths (§8).
///
/// User preferences, UI layout, and open-file session state live in the user's
/// home directory (`~/.rawsuite-develop/`) so settings are easy to locate and persist
/// cleanly across launches.
#[derive(Debug, Clone)]
pub struct AppPaths {
    pub data_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub presets_dir: PathBuf,
    pub lens_profiles_dir: PathBuf,
    pub settings_file: PathBuf,
    pub ui_state_file: PathBuf,
    pub recent_file: PathBuf,
}

impl AppPaths {
    pub fn resolve() -> Self {
        let data_dir = if let Some(base) = BaseDirs::new() {
            base.home_dir().join(".rawsuite-develop")
        } else if let Some(proj) = ProjectDirs::from("io", "rawsuite", "RawSuiteDevelop") {
            proj.data_local_dir().to_path_buf()
        } else {
            std::env::temp_dir().join("rawsuite-develop")
        };

        let cache_dir = if let Some(proj) = ProjectDirs::from("io", "rawsuite", "RawSuiteDevelop") {
            proj.cache_dir().to_path_buf()
        } else {
            data_dir.join("cache")
        };

        Self::from_dirs(data_dir, cache_dir)
    }

    /// Constructs `AppPaths` anchored at an explicit root directory (useful for tests).
    pub fn with_root(root: impl AsRef<Path>) -> Self {
        let data_dir = root.as_ref().to_path_buf();
        let cache_dir = data_dir.join("cache");
        Self::from_dirs(data_dir, cache_dir)
    }

    fn from_dirs(data_dir: PathBuf, cache_dir: PathBuf) -> Self {
        Self {
            presets_dir: data_dir.join("presets"),
            lens_profiles_dir: data_dir.join("lens-profiles"),
            settings_file: data_dir.join("settings.json"),
            ui_state_file: data_dir.join("ui-state.json"),
            recent_file: data_dir.join("recent.json"),
            data_dir,
            cache_dir,
        }
    }
}

pub fn load_settings(paths: &AppPaths) -> AppSettings {
    if let Ok(text) = fs::read_to_string(&paths.settings_file) {
        if let Ok(settings) = serde_json::from_str::<AppSettings>(&text) {
            return settings;
        }
    }
    AppSettings::default()
}

pub fn save_settings(paths: &AppPaths, settings: &AppSettings) -> Result<(), SidecarError> {
    fs::create_dir_all(&paths.data_dir)?;
    let json = serde_json::to_string_pretty(settings)?;
    fs::write(&paths.settings_file, json)?;
    Ok(())
}

pub fn load_ui_state(paths: &AppPaths) -> UiState {
    if let Ok(text) = fs::read_to_string(&paths.ui_state_file) {
        if let Ok(state) = serde_json::from_str::<UiState>(&text) {
            return state;
        }
    }
    UiState::default()
}

pub fn save_ui_state(paths: &AppPaths, state: &UiState) -> Result<(), SidecarError> {
    fs::create_dir_all(&paths.data_dir)?;
    let json = serde_json::to_string_pretty(state)?;
    fs::write(&paths.ui_state_file, json)?;
    Ok(())
}

pub fn load_recent_folders(paths: &AppPaths) -> Vec<PathBuf> {
    if let Ok(text) = fs::read_to_string(&paths.recent_file) {
        if let Ok(list) = serde_json::from_str::<Vec<PathBuf>>(&text) {
            return list;
        }
    }
    Vec::new()
}

pub fn save_recent_folders(paths: &AppPaths, folders: &[PathBuf]) -> Result<(), SidecarError> {
    fs::create_dir_all(&paths.data_dir)?;
    let json = serde_json::to_string_pretty(folders)?;
    fs::write(&paths.recent_file, json)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawsuite_develop_core::{UiFilmstripFilter, UiViewMode};
    use tempfile::tempdir;

    #[test]
    fn resolve_uses_home_dot_rawsuite_develop() {
        let paths = AppPaths::resolve();
        assert!(paths.data_dir.ends_with(".rawsuite-develop"));
        assert!(paths.settings_file.ends_with("settings.json"));
        assert!(paths.ui_state_file.ends_with("ui-state.json"));
    }

    #[test]
    fn settings_and_ui_state_roundtrip() {
        let dir = tempdir().unwrap();
        let paths = AppPaths::with_root(dir.path());

        let settings = AppSettings::default();
        save_settings(&paths, &settings).unwrap();
        assert_eq!(load_settings(&paths), settings);

        let mut ui = UiState::default();
        assert!(ui.maximized, "maximized should default to true");
        ui.maximized = false;
        ui.window_size = [1280.0, 800.0];
        ui.window_pos = Some([40.0, 60.0]);
        ui.left_drawer_width = 240.0;
        ui.right_inspector_width = 330.0;
        ui.filmstrip_height = 110.0;
        ui.show_left_drawer = false;
        ui.crop_open = true;
        ui.view_mode = UiViewMode::SplitCompare;
        ui.split_pos = 0.35;
        ui.filmstrip_filter = UiFilmstripFilter::Picked;
        ui.open_folder = Some(PathBuf::from("/photos/shoot"));
        ui.open_files = vec![PathBuf::from("/photos/shoot/a.arw")];
        ui.active_file = Some(PathBuf::from("/photos/shoot/a.arw"));

        save_ui_state(&paths, &ui).unwrap();
        assert_eq!(load_ui_state(&paths), ui);
    }
}
