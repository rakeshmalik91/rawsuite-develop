#![cfg_attr(all(target_os = "windows", not(test)), windows_subsystem = "windows")]

mod app;

use std::path::PathBuf;
use std::sync::Arc;

use app::BrightRoomApp;
use eframe::egui;
use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};
use eframe::wgpu;

const APP_ICON_256: &[u8] = include_bytes!("../resources/icons/bright-room-256.png");

fn main() -> eframe::Result {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();

    let mut initial_path: Option<PathBuf> = None;
    let mut skip_splash = false;
    for arg in std::env::args_os().skip(1) {
        if arg == "--no-splash" {
            skip_splash = true;
        } else if initial_path.is_none() {
            initial_path = Some(PathBuf::from(arg));
        }
    }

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
            label: Some("brightroom_wgpu_device"),
            required_limits: wgpu::Limits {
                max_texture_dimension_2d: adapter_limits.max_texture_dimension_2d.min(16384),
                ..base_limits
            },
            ..Default::default()
        }
    });

    let viewport = egui::ViewportBuilder::default()
        .with_title("BrightRoom — Scene-Referred RAW Editor")
        .with_inner_size([1440.0, 900.0])
        .with_min_inner_size([960.0, 600.0])
        .with_icon(Arc::new(icon_data));

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        centered: true,
        wgpu_options: WgpuConfiguration {
            wgpu_setup: WgpuSetup::CreateNew(wgpu_setup),
            ..Default::default()
        },
        ..Default::default()
    };

    eframe::run_native(
        "BrightRoom",
        options,
        Box::new(move |cc| Ok(Box::new(BrightRoomApp::new(cc, initial_path, skip_splash)))),
    )
}
