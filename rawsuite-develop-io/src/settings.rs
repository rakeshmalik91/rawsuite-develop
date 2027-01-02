use std::fs;
use std::path::{Path, PathBuf};

use directories::{BaseDirs, ProjectDirs};
use rawsuite_develop_core::{AppSettings, UiState};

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
    if let Ok(text) = fs::read_to_string(&paths.settings_file)
        && let Ok(settings) = serde_json::from_str::<AppSettings>(&text) {
            return settings;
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
    if let Ok(text) = fs::read_to_string(&paths.ui_state_file)
        && let Ok(state) = serde_json::from_str::<UiState>(&text) {
            return state;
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
    if let Ok(text) = fs::read_to_string(&paths.recent_file)
        && let Ok(list) = serde_json::from_str::<Vec<PathBuf>>(&text) {
            return list;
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
    use rawsuite_develop_core::{UiFilmstripFilter, UiTabViewportState, UiViewMode};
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
        ui.tab_viewports.insert(
            PathBuf::from("/photos/shoot"),
            UiTabViewportState {
                fit_to_screen: false,
                zoom: 2.0,
                pan: [120.0, -80.0],
            },
        );

        save_ui_state(&paths, &ui).unwrap();
        assert_eq!(load_ui_state(&paths), ui);
    }

    #[test]
    fn with_root_layout_places_everything_under_root() {
        let root = PathBuf::from("C:/tmp/rawsuite-develop-root");
        let paths = AppPaths::with_root(&root);
        assert_eq!(paths.data_dir, root);
        assert_eq!(paths.cache_dir, root.join("cache"));
        assert_eq!(paths.presets_dir, root.join("presets"));
        assert_eq!(paths.lens_profiles_dir, root.join("lens-profiles"));
        assert_eq!(paths.settings_file, root.join("settings.json"));
        assert_eq!(paths.ui_state_file, root.join("ui-state.json"));
        assert_eq!(paths.recent_file, root.join("recent.json"));
    }

    #[test]
    fn loaders_return_defaults_when_files_are_missing() {
        let dir = tempdir().unwrap();
        let paths = AppPaths::with_root(dir.path().join("never-created"));
        assert_eq!(load_settings(&paths), AppSettings::default());
        assert_eq!(load_ui_state(&paths), UiState::default());
        assert!(load_recent_folders(&paths).is_empty());
    }

    #[test]
    fn loaders_return_defaults_when_files_are_corrupt() {
        let dir = tempdir().unwrap();
        let paths = AppPaths::with_root(dir.path());
        fs::create_dir_all(&paths.data_dir).unwrap();
        for file in [&paths.settings_file, &paths.ui_state_file, &paths.recent_file] {
            fs::write(file, "{ this is not json !!").unwrap();
        }
        assert_eq!(load_settings(&paths), AppSettings::default());
        assert_eq!(load_ui_state(&paths), UiState::default());
        assert!(load_recent_folders(&paths).is_empty());

        // Valid JSON of the wrong shape also falls back to defaults.
        fs::write(&paths.settings_file, "[1, 2, 3]").unwrap();
        assert_eq!(load_settings(&paths), AppSettings::default());
        fs::write(&paths.recent_file, r#"{"not":"a list"}"#).unwrap();
        assert!(load_recent_folders(&paths).is_empty());
    }

    #[test]
    fn recent_folders_roundtrip_including_empty() {
        let dir = tempdir().unwrap();
        let paths = AppPaths::with_root(dir.path());

        save_recent_folders(&paths, &[]).unwrap();
        assert!(load_recent_folders(&paths).is_empty());

        let folders = vec![
            PathBuf::from("/photos/one"),
            PathBuf::from("/photos/two"),
            PathBuf::from("C:/photos/three"),
        ];
        save_recent_folders(&paths, &folders).unwrap();
        assert_eq!(load_recent_folders(&paths), folders);
    }

    #[test]
    fn saves_create_missing_data_dir_hierarchy() {
        let dir = tempdir().unwrap();
        let nested = dir.path().join("a/b/c/rawsuite-develop");
        let paths = AppPaths::with_root(&nested);
        assert!(!nested.exists());

        save_settings(&paths, &AppSettings::default()).unwrap();
        assert!(paths.settings_file.is_file());
        save_ui_state(&paths, &UiState::default()).unwrap();
        assert!(paths.ui_state_file.is_file());
        save_recent_folders(&paths, &[]).unwrap();
        assert!(paths.recent_file.is_file());
    }

    #[test]
    fn partial_settings_json_keeps_explicit_values_and_defaults_rest() {
        let dir = tempdir().unwrap();
        let paths = AppPaths::with_root(dir.path());
        fs::create_dir_all(&paths.data_dir).unwrap();
        fs::write(
            &paths.settings_file,
            r#"{"default_tone_mapper":"Sigmoid","demosaic_quality":"Amaze"}"#,
        )
        .unwrap();
        let loaded = load_settings(&paths);
        assert_eq!(
            loaded.default_tone_mapper,
            rawsuite_develop_core::ToneMapperChoice::Sigmoid
        );
        assert_eq!(
            loaded.demosaic_quality,
            rawsuite_develop_core::DemosaicQuality::Amaze
        );
        // Everything not mentioned matches a fresh default profile.
        let expected = AppSettings {
            default_tone_mapper: rawsuite_develop_core::ToneMapperChoice::Sigmoid,
            demosaic_quality: rawsuite_develop_core::DemosaicQuality::Amaze,
            ..Default::default()
        };
        assert_eq!(loaded, expected);
    }
}
