use std::fs;
use std::path::PathBuf;

use brightroom_core::AppSettings;
use directories::ProjectDirs;

use crate::error::SidecarError;

/// Standard application data/cache paths (§8).
#[derive(Debug, Clone)]
pub struct AppPaths {
    pub data_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub presets_dir: PathBuf,
    pub lens_profiles_dir: PathBuf,
    pub settings_file: PathBuf,
    pub recent_file: PathBuf,
}

impl AppPaths {
    pub fn resolve() -> Self {
        let (data_dir, cache_dir) =
            if let Some(proj) = ProjectDirs::from("io", "brightroom", "BrightRoom") {
                (
                    proj.data_local_dir().to_path_buf(),
                    proj.cache_dir().to_path_buf(),
                )
            } else {
                let fallback = std::env::temp_dir().join("bright-room");
                (fallback.clone(), fallback.join("cache"))
            };

        Self {
            presets_dir: data_dir.join("presets"),
            lens_profiles_dir: data_dir.join("lens-profiles"),
            settings_file: data_dir.join("settings.json"),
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
