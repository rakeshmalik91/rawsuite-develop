#![cfg_attr(all(target_os = "windows", not(test)), windows_subsystem = "windows")]

mod app;
mod logging;
mod single_instance;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use app::RawSuiteDevelopApp;
use eframe::egui;
use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};
use eframe::wgpu;
use rawsuite_develop_io::{AppPaths, load_ui_state};
use single_instance::{InstanceStart, acquire_or_forward};

const APP_ICON_256: &[u8] = include_bytes!("../resources/icons/rawsuite-develop-256.png");

fn init_file_logger(data_dir: &std::path::Path) {
    let dirs = logging::LogDirs::ensure(data_dir);
    let log_dir = dirs.logs_dir;
    let crashes_dir = dirs.crashes_dir;
    let log_path = log_dir.join("rawsuite-develop.log");
    if let Ok(meta) = std::fs::metadata(&log_path)
        && meta.len() > 5 * 1024 * 1024
    {
        let backup = log_dir.join("rawsuite-develop.log.1");
        let _ = std::fs::rename(&log_path, backup);
    }
    let mut builder = env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info,wgpu=warn,naga=warn"),
    );
    builder.format_timestamp_secs();
    if let Ok(file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
    {
        builder.target(env_logger::Target::Pipe(Box::new(file)));
    }
    let _ = builder.try_init();

    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let report = logging::write_crash_report(
            &crashes_dir,
            "RawSuite: Develop",
            env!("CARGO_PKG_VERSION"),
            info,
        );
        if let Some(path) = report {
            log::error!("PANIC (report: {}): {info}", path.display());
        } else {
            log::error!("PANIC: {info}");
        }
        prev_hook(info);
    }));
    log::info!(
        "RawSuite: Develop v{} started (log: {})",
        env!("CARGO_PKG_VERSION"),
        log_path.display()
    );
}

fn main() -> eframe::Result {
    let app_paths = AppPaths::resolve();
    init_file_logger(&app_paths.data_dir);

    let mut initial_paths: Vec<PathBuf> = Vec::new();
    let mut skip_splash = false;
    for arg in std::env::args_os().skip(1) {
        if arg == "--no-splash" {
            skip_splash = true;
        } else {
            initial_paths.push(PathBuf::from(arg));
        }
    }

    let wakeup_ctx: Arc<Mutex<Option<egui::Context>>> = Arc::new(Mutex::new(None));
    let instance_guard = match acquire_or_forward(
        &app_paths.data_dir,
        &initial_paths,
        Some(Arc::clone(&wakeup_ctx)),
    ) {
        InstanceStart::Primary(guard) => guard,
        InstanceStart::ForwardedToExisting => return Ok(()),
    };
    let ipc_rx = instance_guard.receiver();

    let ui_state = load_ui_state(&app_paths);
    let initial_path = initial_paths.into_iter().next();

    let icon_data = eframe::icon_data::from_png_bytes(APP_ICON_256).unwrap_or_default();

    let mut wgpu_setup = WgpuSetupCreateNew::without_display_handle();
    wgpu_setup.power_preference = wgpu::PowerPreference::HighPerformance;
    wgpu_setup.device_descriptor = Arc::new(|adapter| {
        let adapter_limits = adapter.limits();
        let base_limits = if adapter.get_info().backend == wgpu::Backend::Gl {
            wgpu::Limits::downlevel_webgl2_defaults()
        } else {
            wgpu::Limits::default()
        };
        wgpu::DeviceDescriptor {
            label: Some("rawsuite_develop_wgpu_device"),
            required_limits: wgpu::Limits {
                max_texture_dimension_2d: adapter_limits.max_texture_dimension_2d.min(16384),
                ..base_limits
            },
            ..Default::default()
        }
    });

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("RawSuite: Develop — Scene-Referred RAW Editor")
        .with_inner_size(ui_state.window_size)
        .with_min_inner_size([960.0, 600.0])
        .with_maximized(ui_state.maximized)
        .with_icon(Arc::new(icon_data));
    if !ui_state.maximized
        && let Some([x, y]) = ui_state.window_pos
    {
        viewport = viewport.with_position(egui::pos2(x, y));
    }

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        centered: !ui_state.maximized && ui_state.window_pos.is_none(),
        wgpu_options: WgpuConfiguration {
            wgpu_setup: WgpuSetup::CreateNew(wgpu_setup),
            ..Default::default()
        },
        ..Default::default()
    };

    eframe::run_native(
        "RawSuite: Develop",
        options,
        Box::new(move |cc| {
            if let Ok(mut slot) = wakeup_ctx.lock() {
                *slot = Some(cc.egui_ctx.clone());
            }
            Ok(Box::new(RawSuiteDevelopApp::new(
                cc,
                initial_path,
                skip_splash,
                app_paths,
                ui_state,
                Some(ipc_rx),
                Some(instance_guard),
            )))
        }),
    )
}
