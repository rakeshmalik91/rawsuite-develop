use super::*;

pub(super) fn load_splash_logo(ctx: &egui::Context) -> Option<TextureHandle> {
    let icon = eframe::icon_data::from_png_bytes(APP_ICON_512).ok()?;
    let color_img = egui::ColorImage::from_rgba_unmultiplied(
        [icon.width as usize, icon.height as usize],
        &icon.rgba,
    );
    Some(ctx.load_texture(
        "rawsuite_develop_splash_logo",
        color_img,
        egui::TextureOptions::LINEAR,
    ))
}

pub(super) fn default_tone_mapper_for_path(
    path: &Path,
    raw_default: ToneMapperChoice,
) -> ToneMapperChoice {
    if is_raw_extension(path) {
        raw_default
    } else {
        ToneMapperChoice::Neutral
    }
}

pub(super) fn windows_explorer_path(path: &Path) -> String {
    let resolved = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let s = resolved.to_string_lossy();
    let stripped = s.strip_prefix(r"\\?\").unwrap_or(&s);
    stripped.replace('/', "\\")
}

pub(super) fn open_folder_in_explorer(dir: &Path) {
    #[cfg(target_os = "windows")]
    {
        let win_path = windows_explorer_path(dir);
        let _ = std::process::Command::new("explorer")
            .arg(&win_path)
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(dir).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(dir).spawn();
    }
}

pub(super) fn reveal_file_in_explorer(path: &Path) {
    #[cfg(target_os = "windows")]
    {
        let win_path = windows_explorer_path(path);
        let _ = std::process::Command::new("explorer")
            .arg("/select,")
            .arg(&win_path)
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

pub(super) fn empty_doc(path: PathBuf) -> EditDocument {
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

pub(super) fn find_filmstrip_index(items: &[FilmstripItem], target: &Path) -> Option<usize> {
    if let Some(pos) = items.iter().position(|it| it.path == target) {
        return Some(pos);
    }
    if let Ok(target_canon) = target.canonicalize()
        && let Some(pos) = items
            .iter()
            .position(|it| it.path.canonicalize().ok().as_ref() == Some(&target_canon))
    {
        return Some(pos);
    }
    let target_name = target.file_name()?.to_string_lossy();
    items
        .iter()
        .position(|it| it.filename.eq_ignore_ascii_case(&target_name))
}

pub(super) fn compute_fit_zoom(avail: Vec2, img_w: u32, img_h: u32) -> f32 {
    if img_w == 0 || img_h == 0 {
        return 1.0;
    }
    let zx = (avail.x - 24.0).max(32.0) / img_w as f32;
    let zy = (avail.y - 24.0).max(32.0) / img_h as f32;
    zx.min(zy).min(2.0)
}

pub(super) fn apply_darkroom_theme(ctx: &egui::Context, backdrop: BackdropMode) {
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

pub(super) fn draw_histogram(ui: &mut egui::Ui, bins: &HistogramBins) {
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

    draw_channel(
        &bins.luma,
        Color32::from_rgba_unmultiplied(210, 210, 210, 140),
    );
    draw_channel(&bins.red, Color32::from_rgba_unmultiplied(235, 80, 80, 190));
    draw_channel(
        &bins.green,
        Color32::from_rgba_unmultiplied(80, 215, 110, 190),
    );
    draw_channel(
        &bins.blue,
        Color32::from_rgba_unmultiplied(85, 150, 245, 190),
    );
}

pub(super) fn builtin_presets() -> Vec<(&'static str, DevelopParams)> {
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
