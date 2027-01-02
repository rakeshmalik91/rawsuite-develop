use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, unbounded};
use rawsuite_develop_core::AppSettings;
use rawsuite_develop_io::AppPaths;

const CLEANUP_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);
const SETTINGS_CLEANUP_DELAY: Duration = Duration::from_secs(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CleanupSettings {
    pub max_age_days: u32,
    pub max_size_mb: u32,
}

impl From<&AppSettings> for CleanupSettings {
    fn from(settings: &AppSettings) -> Self {
        Self {
            max_age_days: settings.cache_max_age_days.max(1),
            max_size_mb: settings.cache_max_size_mb.max(1),
        }
    }
}

pub(super) enum Request {
    UpdateSettings(CleanupSettings),
    CleanNow,
}

pub(super) struct Response {
    pub report: CleanupReport,
    pub notify_user: bool,
}

pub(super) struct CleanupReport {
    pub removed_files: u64,
    pub removed_bytes: u64,
    pub remaining_bytes: u64,
    pub errors: Vec<String>,
}

struct CacheFile {
    path: PathBuf,
    size: u64,
    modified: SystemTime,
}

pub(super) fn spawn_worker(
    paths: AppPaths,
    settings: CleanupSettings,
    egui_ctx: eframe::egui::Context,
) -> (Sender<Request>, Receiver<Response>) {
    let (request_tx, request_rx) = unbounded::<Request>();
    let (response_tx, response_rx) = unbounded::<Response>();
    std::thread::Builder::new()
        .name("rawsuite-develop-cache-maintenance".into())
        .spawn(move || {
            let mut settings = settings;
            let mut next_cleanup = Instant::now();
            loop {
                if Instant::now() >= next_cleanup {
                    let report = clean_caches(&paths, settings);
                    log_cleanup(&report);
                    next_cleanup = Instant::now() + CLEANUP_INTERVAL;
                }

                match request_rx
                    .recv_timeout(next_cleanup.saturating_duration_since(Instant::now()))
                {
                    Ok(Request::UpdateSettings(updated)) => {
                        settings = updated;
                        next_cleanup = Instant::now() + SETTINGS_CLEANUP_DELAY;
                    }
                    Ok(Request::CleanNow) => {
                        let report = clean_caches(&paths, settings);
                        log_cleanup(&report);
                        let _ = response_tx.send(Response {
                            report,
                            notify_user: true,
                        });
                        egui_ctx.request_repaint();
                        next_cleanup = Instant::now() + CLEANUP_INTERVAL;
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
        })
        .expect("spawn cache maintenance worker");
    (request_tx, response_rx)
}

fn cache_directories(paths: &AppPaths) -> Vec<PathBuf> {
    let mut directories = vec![
        paths.data_dir.join("cache").join("ai-preview"),
        paths.data_dir.join("cache").join("depth"),
        paths.data_dir.join("thumbs"),
        paths.cache_dir.join("depth"),
        paths.cache_dir.join("ai-preview"),
    ];
    directories.sort();
    directories.dedup();
    directories
}

fn clean_caches(paths: &AppPaths, settings: CleanupSettings) -> CleanupReport {
    clean_cache_directories_at(&cache_directories(paths), settings, SystemTime::now())
}

fn clean_cache_directories_at(
    directories: &[PathBuf],
    settings: CleanupSettings,
    now: SystemTime,
) -> CleanupReport {
    let max_age = Duration::from_secs(u64::from(settings.max_age_days.max(1)) * 24 * 60 * 60);
    let max_size = u64::from(settings.max_size_mb.max(1)) * 1024 * 1024;
    let mut report = CleanupReport {
        removed_files: 0,
        removed_bytes: 0,
        remaining_bytes: 0,
        errors: Vec::new(),
    };
    let mut retained = Vec::new();

    for directory in directories {
        let entries = match fs::read_dir(directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                report.errors.push(format!(
                    "Could not read cache directory {}: {error}",
                    directory.display()
                ));
                continue;
            }
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    report.errors.push(format!(
                        "Could not read an entry in cache directory {}: {error}",
                        directory.display()
                    ));
                    continue;
                }
            };
            let file_type = match entry.file_type() {
                Ok(file_type) => file_type,
                Err(error) => {
                    report.errors.push(format!(
                        "Could not inspect cache entry {}: {error}",
                        entry.path().display()
                    ));
                    continue;
                }
            };
            if !file_type.is_file() {
                continue;
            }
            let path = entry.path();
            let extension = path.extension();
            let is_temp = extension.is_some_and(|ext| ext == "tmp");
            let is_cache_file =
                extension.is_some_and(|ext| ext == "rsdp" || ext == "rst" || ext == "rsd");
            if !is_temp && !is_cache_file {
                continue;
            }
            let metadata = match entry.metadata() {
                Ok(metadata) => metadata,
                Err(error) => {
                    report.errors.push(format!(
                        "Could not inspect cache entry {}: {error}",
                        entry.path().display()
                    ));
                    continue;
                }
            };
            let modified = match metadata.modified() {
                Ok(modified) => modified,
                Err(error) => {
                    report.errors.push(format!(
                        "Could not read modification time for cache entry {}: {error}",
                        path.display()
                    ));
                    now
                }
            };
            let file = CacheFile {
                path,
                size: metadata.len(),
                modified,
            };
            let retention = if is_temp {
                Duration::from_secs(24 * 60 * 60)
            } else {
                max_age
            };
            if now.duration_since(modified).unwrap_or_default() >= retention {
                if !remove_cache_file(&file, &mut report) {
                    report.remaining_bytes = report.remaining_bytes.saturating_add(file.size);
                    retained.push(file);
                }
            } else if !is_temp {
                report.remaining_bytes = report.remaining_bytes.saturating_add(file.size);
                retained.push(file);
            }
        }
    }

    retained.sort_by_key(|file| file.modified);
    for file in retained {
        if report.remaining_bytes <= max_size {
            break;
        }
        match fs::remove_file(&file.path) {
            Ok(()) => {
                report.remaining_bytes = report.remaining_bytes.saturating_sub(file.size);
                report.removed_bytes = report.removed_bytes.saturating_add(file.size);
                report.removed_files = report.removed_files.saturating_add(1);
            }
            Err(error) => report.errors.push(format!(
                "Could not remove cache entry {}: {error}",
                file.path.display()
            )),
        }
    }
    report
}

fn remove_cache_file(file: &CacheFile, report: &mut CleanupReport) -> bool {
    match fs::remove_file(&file.path) {
        Ok(()) => {
            report.removed_bytes = report.removed_bytes.saturating_add(file.size);
            report.removed_files = report.removed_files.saturating_add(1);
            true
        }
        Err(error) => {
            report.errors.push(format!(
                "Could not remove expired cache entry {}: {error}",
                file.path.display()
            ));
            false
        }
    }
}

fn log_cleanup(report: &CleanupReport) {
    log::info!(
        "Cache cleanup removed {} file(s), {:.1} MiB; {:.1} MiB remain",
        report.removed_files,
        report.removed_bytes as f64 / (1024.0 * 1024.0),
        report.remaining_bytes as f64 / (1024.0 * 1024.0)
    );
    for error in &report.errors {
        log::warn!("{error}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::UNIX_EPOCH;

    fn temp_cache_dirs() -> (PathBuf, Vec<PathBuf>) {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "rawsuite_cache_cleanup_{}_{}",
            std::process::id(),
            nonce
        ));
        let dirs = vec![root.join("ai-preview"), root.join("thumbs")];
        (root, dirs)
    }

    #[test]
    fn cleanup_expires_old_files_across_cache_directories() {
        let (root, directories) = temp_cache_dirs();
        for directory in &directories {
            fs::create_dir_all(directory).expect("create cache directory");
        }
        let expired = directories[0].join("expired.rsdp");
        fs::write(&expired, vec![1; 32]).expect("write expired entry");
        let first = directories[0].join("first.rsdp");
        fs::write(&first, vec![2; 4]).expect("write first entry");
        std::thread::sleep(Duration::from_millis(10));
        let second = directories[1].join("second.rst");
        fs::write(&second, vec![3; 4]).expect("write second entry");
        let now = SystemTime::now() + Duration::from_secs(31 * 24 * 60 * 60);

        let report = clean_cache_directories_at(
            &directories,
            CleanupSettings {
                max_age_days: 30,
                max_size_mb: 1,
            },
            now,
        );

        assert_eq!(report.removed_files, 3);
        assert!(!expired.exists());
        assert!(!first.exists());
        assert!(!second.exists());
        assert_eq!(report.remaining_bytes, 0);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn cleanup_keeps_recent_files_within_shared_size_limit() {
        let (root, directories) = temp_cache_dirs();
        for directory in &directories {
            fs::create_dir_all(directory).expect("create cache directory");
        }
        let first = directories[0].join("first.rsdp");
        let second = directories[1].join("second.rst");
        fs::write(&first, vec![1; 600 * 1024]).expect("write first entry");
        std::thread::sleep(Duration::from_millis(10));
        fs::write(&second, vec![2; 600 * 1024]).expect("write second entry");

        let report = clean_cache_directories_at(
            &directories,
            CleanupSettings {
                max_age_days: 30,
                max_size_mb: 1,
            },
            SystemTime::now(),
        );

        assert_eq!(report.removed_files, 1);
        assert!(!first.exists());
        assert!(second.exists());
        assert_eq!(report.remaining_bytes, 600 * 1024);
        let _ = fs::remove_dir_all(root);
    }
}
