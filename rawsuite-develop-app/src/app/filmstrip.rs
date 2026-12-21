use super::*;

impl RawSuiteDevelopApp {
    pub(super) fn render_filmstrip(&mut self, ui: &mut egui::Ui) {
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
        let mut clicked_idx: Option<(usize, egui::Modifiers)> = None;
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

        let has_paste_file = self.has_pasteable_file();
        let has_current_folder = self.current_folder.is_some();

        egui::ScrollArea::horizontal()
            .id_salt(("develop_filmstrip_scroll", self.tabs[self.active_tab_idx].id))
            .auto_shrink([false, false])
            .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible)
            .show(ui, |ui| {
                let horiz_delta =
                    wheel_delta.y * 400.0 + wheel_delta.x * 40.0 + middle_drag_x * 2.0;
                if horiz_delta.abs() > 0.1 {
                    ui.scroll_with_delta(Vec2::new(horiz_delta, 0.0));
                }
                ui.horizontal(|ui| {
                    for &idx in &vis {
                        let item = &self.filmstrip[idx];
                        let selected = self.selected_idx == Some(idx);
                        let multi_selected = self.selected_indices.contains(&idx);

                        let (rect, resp) = ui.allocate_exact_size(
                            Vec2::new(card_w, card_h),
                            Sense::click_and_drag(),
                        );
                        if resp.drag_started_by(egui::PointerButton::Primary) {
                            resp.dnd_set_drag_payload(item.path.clone());
                        }
                        if resp.dragged_by(egui::PointerButton::Primary) {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                        }
                        if selected && self.scroll_filmstrip_to_selected {
                            ui.scroll_to_rect_animation(
                                rect.expand(24.0),
                                Some(egui::Align::Center),
                                egui::style::ScrollAnimation::none(),
                            );
                            self.scroll_filmstrip_to_selected = false;
                        }
                        if ui.is_rect_visible(rect) {
                            if !self.thumb_textures.contains_key(&item.path) {
                                self.thumb_textures.insert(item.path.clone(), None);
                                let _ = self.thumb_tx.send((thumb_gen, item.path.clone()));
                            }

                            let fill = if selected {
                                Color32::from_rgb(45, 74, 112)
                            } else if multi_selected {
                                Color32::from_rgb(38, 56, 82)
                            } else if resp.hovered() {
                                Color32::from_rgb(48, 50, 56)
                            } else {
                                Color32::from_rgb(34, 36, 40)
                            };
                            let border = if selected {
                                Stroke::new(2.0, Color32::from_rgb(96, 165, 250))
                            } else if multi_selected {
                                Stroke::new(1.5, Color32::from_rgb(72, 130, 200))
                            } else {
                                Stroke::new(1.0, Color32::from_rgb(55, 58, 66))
                            };
                            ui.painter().rect(
                                rect,
                                CornerRadius::same(6),
                                fill,
                                border,
                                egui::StrokeKind::Inside,
                            );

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
                                let draw_rect =
                                    Rect::from_center_size(thumb_area.center(), draw_size);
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

                            let label_rect = Rect::from_min_max(
                                Pos2::new(rect.min.x + 5.0, rect.max.y - label_h),
                                Pos2::new(rect.max.x - 5.0, rect.max.y - 2.0),
                            );
                            let (badge_icon, badge_color) = match item.pick_flag {
                                PickFlag::Picked => ("check", Color32::from_rgb(52, 211, 153)),
                                PickFlag::Rejected => ("x", Color32::from_rgb(248, 113, 113)),
                                PickFlag::Unmarked => ("circle", Color32::from_rgb(148, 163, 184)),
                            };
                            let stars = if item.rating > 0 {
                                format!(" *{}", item.rating)
                            } else {
                                String::new()
                            };
                            let text = format!("{}{}", item.filename, stars);
                            let label_font = egui::FontId::proportional(11.0);
                            let icon_size = 11.0;
                            let icon_rect = Rect::from_min_size(
                                label_rect.min + Vec2::new(0.0, (label_rect.height() - icon_size) / 2.0),
                                Vec2::splat(icon_size),
                            );
                            self.icons.paint(ui.painter(), badge_icon, icon_rect, badge_color);
                            let text_x = label_rect.min.x + icon_size + 4.0;
                            let text_color = if selected {
                                Color32::WHITE
                            } else {
                                Color32::from_rgb(205, 210, 218)
                            };
                            let galley =
                                ui.painter().layout_no_wrap(text.clone(), label_font.clone(), text_color);
                            ui.painter().with_clip_rect(label_rect).galley(
                                Pos2::new(
                                    text_x,
                                    label_rect.center().y - galley.size().y / 2.0,
                                ),
                                galley.clone(),
                                text_color,
                            );
                            if item.has_edits {
                                let dot_x = text_x + galley.size().x + 4.0;
                                ui.painter().circle_filled(
                                    Pos2::new(dot_x, label_rect.center().y),
                                    3.0,
                                    Color32::from_rgb(148, 163, 184),
                                );
                            }
                            if item.export_status != ExportStatus::None {
                                let (exp_txt, exp_bg) = match item.export_status {
                                    ExportStatus::Exported => {
                                        ("EXP", Color32::from_rgba_unmultiplied(16, 120, 72, 220))
                                    }
                                    ExportStatus::Stale => {
                                        ("EXP*", Color32::from_rgba_unmultiplied(168, 108, 12, 220))
                                    }
                                    ExportStatus::None => ("", Color32::TRANSPARENT),
                                };
                                let pill_rect = Rect::from_min_size(
                                    Pos2::new(rect.max.x - 38.0, rect.min.y + 6.0),
                                    Vec2::new(32.0, 15.0),
                                );
                                ui.painter()
                                    .rect_filled(pill_rect, CornerRadius::same(3), exp_bg);
                                ui.painter().text(
                                    pill_rect.center(),
                                    egui::Align2::CENTER_CENTER,
                                    exp_txt,
                                    egui::FontId::proportional(9.5),
                                    Color32::WHITE,
                                );
                            }
                        }

                        let item_name = item.filename.clone();
                        let item_path = item.path.clone();
                        let has_clip = self.clipboard_develop.is_some();
                        let export_label = if self.selected_indices.len() > 1
                            && self.selected_indices.contains(&idx)
                        {
                            format!("Batch Export ({} selected)...", self.selected_indices.len())
                        } else {
                            "Export...".to_string()
                        };
                        resp.context_menu(|ui| {
                            ui.label(RichText::new(&item_name).strong().size(12.0));
                            ui.separator();
                            if ui.button(&export_label).clicked() {
                                ctx_action = Some((idx, item_path.clone(), "batch_export"));
                                ui.close();
                            }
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
                            if ui
                                .button((
                                    self.icons.image("floppy", 14.0, Color32::WHITE),
                                    " Save Sidecar",
                                ))
                                .clicked()
                            {
                                ctx_action = Some((idx, item_path.clone(), "save"));
                                ui.close();
                            }
                            ui.separator();
                            if ui.button("Copy File").clicked() {
                                ctx_action = Some((idx, item_path.clone(), "copy_file"));
                                ui.close();
                            }
                            if ui
                                .add_enabled(
                                    has_paste_file && has_current_folder,
                                    egui::Button::new("Paste File"),
                                )
                                .clicked()
                            {
                                ctx_action = Some((idx, item_path.clone(), "paste_file"));
                                ui.close();
                            }
                            if ui.button("Duplicate File").clicked() {
                                ctx_action = Some((idx, item_path.clone(), "duplicate_file"));
                                ui.close();
                            }
                            if ui.button("Move to Trash").clicked() {
                                ctx_action = Some((idx, item_path.clone(), "trash_file"));
                                ui.close();
                            }
                            ui.separator();
                            if ui.button("Open in RawSuite: Pick").clicked() {
                                ctx_action = Some((idx, item_path.clone(), "open_pick"));
                                ui.close();
                            }
                            if ui
                                .button((
                                    self.icons.image("folder_open", 14.0, Color32::WHITE),
                                    " Open Containing Folder",
                                ))
                                .clicked()
                            {
                                ctx_action = Some((idx, item_path.clone(), "reveal"));
                                ui.close();
                            }
                        });

                        if resp.on_hover_text(&item.filename).clicked() {
                            clicked_idx = Some((idx, ui.input(|i| i.modifiers)));
                        }
                    }
                });
            });

        if let Some((idx, modifiers)) = clicked_idx {
            if modifiers.ctrl || modifiers.command {
                if self.selected_indices.contains(&idx) {
                    if self.selected_indices.len() > 1 {
                        self.selected_indices.remove(&idx);
                        if self.selected_idx == Some(idx)
                            && let Some(&next_idx) = self.selected_indices.iter().next()
                        {
                            self.select_index(next_idx);
                        }
                    }
                } else {
                    self.selected_indices.insert(idx);
                    self.selection_anchor = Some(idx);
                    self.select_index(idx);
                }
            } else if modifiers.shift {
                let anchor = self.selection_anchor.or(self.selected_idx).unwrap_or(idx);
                let pos_a = vis.iter().position(|&v| v == anchor);
                let pos_b = vis.iter().position(|&v| v == idx);
                if let (Some(a), Some(b)) = (pos_a, pos_b) {
                    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                    self.selected_indices.clear();
                    for &v in &vis[lo..=hi] {
                        self.selected_indices.insert(v);
                    }
                } else {
                    self.selected_indices.insert(idx);
                }
                self.select_index(idx);
            } else {
                self.selected_indices.clear();
                self.selected_indices.insert(idx);
                self.selection_anchor = Some(idx);
                self.select_index(idx);
            }
        }
        if let Some(drag_path) = egui::DragAndDrop::payload::<PathBuf>(ui.ctx()) {
            let drag_in_selection = self.selected_indices.iter().any(|&i| {
                self.filmstrip
                    .get(i)
                    .is_some_and(|it| &it.path == drag_path.as_ref())
            });
            let drag_paths: Vec<PathBuf> = if drag_in_selection && self.selected_indices.len() > 1
            {
                self.selected_indices
                    .iter()
                    .filter_map(|&i| self.filmstrip.get(i).map(|it| it.path.clone()))
                    .collect()
            } else {
                vec![drag_path.as_ref().clone()]
            };
            if !win_shell::maybe_start_external_file_drag(ui.ctx(), &drag_paths)
                && let Some(pointer) = ui.ctx().pointer_interact_pos()
            {
                let label = if drag_paths.len() > 1 {
                    format!("Move {} files", drag_paths.len())
                } else {
                    let name = drag_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("file");
                    format!("Move {name}")
                };
                egui::Area::new(egui::Id::unique("develop_thumb_drag_preview"))
                    .interactable(false)
                    .fixed_pos(pointer + Vec2::new(14.0, 14.0))
                    .show(ui.ctx(), |ui| {
                        egui::Frame::popup(ui.style()).show(ui, |ui| {
                            ui.label(RichText::new(label).size(11.5));
                        });
                    });
            }
        }
        if let Some((idx, path, op)) = ctx_action {
            match op {
                "batch_export" => {
                    if !self.selected_indices.contains(&idx) {
                        self.selected_indices.clear();
                        self.selected_indices.insert(idx);
                        self.selection_anchor = Some(idx);
                    }
                    if self.selected_idx != Some(idx) {
                        self.select_index(idx);
                    }
                    self.export_batch_scope = if self.selected_indices.len() > 1 {
                        ExportBatchScope::Selected
                    } else {
                        ExportBatchScope::CurrentImage
                    };
                    self.show_export_modal = true;
                }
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
                    self.doc.tone_mapper = self.default_tone_mapper_for_current();
                    self.crop_fit_pending = true;
                    self.mark_dirty_and_push_history_labeled(None, Some("Reset Develop Edits"));
                }
                "save" => {
                    if self.selected_idx != Some(idx) {
                        self.select_index(idx);
                    }
                    self.save_current_sidecars();
                }
                "copy_file" => {
                    self.copy_file_action(&path);
                }
                "paste_file" => {
                    if let Some(folder) = self.current_folder.clone() {
                        self.paste_file_to_folder(&folder);
                    }
                }
                "duplicate_file" => {
                    self.duplicate_file_action(&path);
                }
                "trash_file" => {
                    self.request_trash_file(path);
                }
                "open_pick" => {
                    self.open_in_rawsuite_pick(&path);
                }
                "reveal" => {
                    reveal_file_in_explorer(&path);
                }
                _ => {}
            }
        }
    }

    pub(super) fn render_splash_overlay(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let elapsed = self.splash_started_at.elapsed();
        ctx.request_repaint_after(Duration::from_millis(16));

        let progress = (elapsed.as_secs_f32() / SPLASH_MIN_DURATION.as_secs_f32()).clamp(0.0, 1.0);
        let stage: std::borrow::Cow<'_, str> = if progress < 0.35 {
            std::borrow::Cow::Borrowed("Initializing wgpu compute pipeline...")
        } else if progress < 0.72 {
            std::borrow::Cow::Borrowed("Preparing scene-referred color & tile engine...")
        } else if self.is_folder_scanning {
            std::borrow::Cow::Owned(match &self.scanning_folder_name {
                Some(name) => format!("Opening \"{name}\" (waiting for drive)..."),
                None => "Opening last folder (waiting for drive)...".to_string(),
            })
        } else if self.is_folder_scanning {
            std::borrow::Cow::Owned(match &self.scanning_folder_name {
                Some(name) => format!("Opening \"{name}\" (waiting for drive)..."),
                None => "Opening last folder (waiting for drive)...".to_string(),
            })
        } else if self.is_loading {
            std::borrow::Cow::Borrowed("Decoding initial RAW proxy...")
        } else {
            std::borrow::Cow::Borrowed("Ready — launching darkroom workspace")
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

                ui.scope_builder(
                    egui::UiBuilder::new().max_rect(card_rect.shrink(26.0)),
                    |ui| {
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
                            let waiting = self.is_loading || self.is_folder_scanning;
                            let bar = egui::ProgressBar::new(if waiting {
                                progress.min(0.88)
                            } else {
                                progress
                            })
                            .animate(waiting)
                            .desired_width(360.0)
                            .fill(Color32::from_rgb(245, 158, 11));
                            ui.add(bar);
                            ui.add_space(8.0);
                            ui.label(
                                RichText::new(stage.as_ref())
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
                    },
                );
            });
    }

    pub(super) fn open_in_rawsuite_pick(&mut self, path: &Path) {
        let Some(exe) = find_rawsuite_pick_exe() else {
            self.show_toast("RawSuite: Pick executable not found", true);
            return;
        };
        match std::process::Command::new(&exe).arg(path).spawn() {
            Ok(_) => {
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("image");
                self.show_toast(format!("Opened {name} in RawSuite: Pick"), false);
            }
            Err(err) => {
                self.show_toast(format!("Failed to launch RawSuite: Pick: {err}"), true);
            }
        }
    }
}

fn find_rawsuite_pick_exe() -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        "rawsuite-pick.exe"
    } else {
        "rawsuite-pick"
    };

    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(cur_exe) = std::env::current_exe() {
        let mut p = cur_exe.parent().map(Path::to_path_buf);
        for _ in 0..4 {
            if let Some(dir) = p {
                roots.push(dir.clone());
                p = dir.parent().map(Path::to_path_buf);
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.clone());
        if let Some(parent) = cwd.parent() {
            roots.push(parent.to_path_buf());
        }
    }

    for root in &roots {
        for candidate in [
            root.join(exe_name),
            root.join("rawsuite-pick/target/release").join(exe_name),
            root.join("rawsuite-pick/target/debug").join(exe_name),
        ] {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        for env_key in ["LOCALAPPDATA", "ProgramFiles"] {
            if let Some(base) = std::env::var_os(env_key) {
                let candidate = PathBuf::from(base).join("RawSuitePick").join(exe_name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        let candidate = PathBuf::from("/Applications/RawSuitePick.app/Contents/MacOS").join(exe_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(home) = std::env::var_os("HOME") {
            let candidate = PathBuf::from(home).join(".local/bin").join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        for dir in ["/usr/local/bin", "/usr/bin"] {
            let candidate = PathBuf::from(dir).join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}
