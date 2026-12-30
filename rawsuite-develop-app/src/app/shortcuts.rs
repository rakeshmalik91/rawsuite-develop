use super::*;

impl RawSuiteDevelopApp {
    pub(super) fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if self.shortcut_settings.capturing.is_some() {
            return;
        }
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        if self.pending_trash_paths.is_some() {
            let mut confirm = false;
            let mut cancel = false;
            ctx.input(|i| {
                if i.key_pressed(egui::Key::D) || i.key_pressed(egui::Key::Enter) {
                    confirm = true;
                } else if i.key_pressed(egui::Key::Escape) {
                    cancel = true;
                }
            });
            if confirm {
                self.confirm_trash_file();
            } else if cancel {
                self.pending_trash_paths = None;
            }
            return;
        }
        if self.pending_delete_mask.is_some() {
            let mut confirm = false;
            let mut cancel = false;
            ctx.input(|i| {
                if i.key_pressed(egui::Key::Enter) {
                    confirm = true;
                } else if i.key_pressed(egui::Key::Escape) {
                    cancel = true;
                }
            });
            if confirm {
                self.confirm_delete_mask();
            } else if cancel {
                self.pending_delete_mask = None;
            }
            return;
        }
        if self.pending_clear_sidecar_path.is_some() {
            let mut confirm = false;
            let mut cancel = false;
            ctx.input(|i| {
                if i.key_pressed(egui::Key::D) || i.key_pressed(egui::Key::Enter) {
                    confirm = true;
                } else if i.key_pressed(egui::Key::Escape) {
                    cancel = true;
                }
            });
            if confirm {
                self.confirm_clear_sidecar();
            } else if cancel {
                self.pending_clear_sidecar_path = None;
            }
            return;
        }
        let mut undo_req = false;
        let mut redo_req = false;
        let mut copy_file_req = false;
        let mut paste_file_req = false;
        let mut toggle_fullscreen = false;
        let mut exit_fullscreen = false;
        let mut refresh_req = false;
        let mut trash_req = false;
        let mut step_delta: Option<isize> = None;
        let mut step_extend = false;

        ctx.input(|i| {
            use rawsuite_develop_core::ShortcutAction;
            let s = self.settings.shortcuts.clone();
            let s = &s;

            if shortcuts_ui::action_pressed(s, ShortcutAction::RefreshFolder, i) {
                refresh_req = true;
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::TrashFile, i) {
                trash_req = true;
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::ToggleFullscreen, i) {
                toggle_fullscreen = true;
            }
            if i.events.iter().any(|e| matches!(e, egui::Event::Copy))
                || shortcuts_ui::action_pressed(s, ShortcutAction::CopyFile, i)
            {
                copy_file_req = true;
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::PasteFile, i) {
                paste_file_req = true;
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::SelectAll, i) {
                let vis = self.visible_filmstrip_indices();
                if !vis.is_empty() {
                    self.selected_indices.clear();
                    for idx in &vis {
                        self.selected_indices.insert(*idx);
                    }
                    if self.selection_anchor.is_none() {
                        self.selection_anchor = self.selected_idx.or_else(|| vis.first().copied());
                    }
                    self.show_toast(
                        format!("Selected {} image(s)", self.selected_indices.len()),
                        false,
                    );
                }
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::Export, i)
                && self.loaded.is_some()
            {
                if self.selected_indices.len() > 1 {
                    self.export_batch_scope = ExportBatchScope::Selected;
                }
                self.show_export_modal = true;
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::Undo, i) {
                undo_req = true;
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::Redo, i) {
                redo_req = true;
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::ToggleHelp, i) {
                self.show_help_modal = !self.show_help_modal;
            }
            if i.key_pressed(egui::Key::Escape) {
                if self.mask_paint_mode
                    || self.mask_segment_mode
                    || self.mask_stroke_active
                    || !self.mask_segment_path.is_empty()
                    || self.focus_point_pick_active
                {
                    self.mask_paint_mode = false;
                    self.mask_stroke_active = false;
                    self.mask_segment_mode = false;
                    self.mask_segment_target_id = None;
                    self.mask_segment_path.clear();
                    self.focus_point_pick_active = false;
                    self.cancel_mask_detection();
                } else if self.is_fullscreen {
                    exit_fullscreen = true;
                } else if self.crop_mode || self.cage_transform_mode {
                    self.crop_mode = false;
                    self.crop_drag = None;
                    self.crop_drag_aspect = None;
                    self.cage_transform_mode = false;
                    self.cage_drag = None;
                    if let Some(loaded) = &mut self.loaded {
                        loaded.dirty_gpu = true;
                    }
                } else {
                    self.show_help_modal = false;
                    self.show_settings_modal = false;
                    self.show_about_modal = false;
                    self.pending_trash_paths = None;
                    self.pending_mask_combine = None;
                }
            }
            if (self.crop_mode || self.cage_transform_mode) && i.key_pressed(egui::Key::Enter) {
                self.crop_mode = false;
                self.crop_drag = None;
                self.crop_drag_aspect = None;
                self.cage_transform_mode = false;
                self.cage_drag = None;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::ToggleCrop, i) {
                self.crop_mode = !self.crop_mode;
                self.crop_drag = None;
                self.crop_drag_aspect = None;
                if self.crop_mode && self.doc.crop.region.is_none() {
                    self.doc.crop.region = Some(rawsuite_develop_core::CropRegion::default());
                }
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::ToggleClipping, i) {
                self.ui_state.clipping_overlay = !self.ui_state.clipping_overlay;
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::ToggleFocusPeaking, i) {
                self.ui_state.focus_peaking = !self.ui_state.focus_peaking;
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::ToggleFocusPoint, i) {
                self.ui_state.show_focus_point = !self.ui_state.show_focus_point;
                self.ui_state_dirty = true;
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::ToggleCompare, i) {
                self.ui_state.view_mode = match self.ui_state.view_mode {
                    ViewMode::Develop => ViewMode::SplitCompare,
                    ViewMode::SplitCompare => ViewMode::Develop,
                };
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::ToggleZoom, i) {
                self.ui_state.fit_to_screen = !self.ui_state.fit_to_screen;
                if !self.ui_state.fit_to_screen {
                    self.ui_state.zoom = 1.0;
                }
                self.pan = Vec2::ZERO;
                self.ui_state_dirty = true;
            }
            if self.is_fullscreen {
                if shortcuts_ui::action_pressed(s, ShortcutAction::ToggleFilmstrip, i) {
                    self.ui_state.fullscreen_panels.filmstrip.open =
                        !self.ui_state.fullscreen_panels.filmstrip.open;
                    if self.ui_state.fullscreen_panels.filmstrip.open {
                        self.scroll_filmstrip_to_selected = true;
                    }
                    self.ui_state_dirty = true;
                }
                if shortcuts_ui::action_pressed(s, ShortcutAction::ToggleFolders, i) {
                    self.ui_state.fullscreen_panels.folders.open =
                        !self.ui_state.fullscreen_panels.folders.open;
                    self.ui_state_dirty = true;
                }
                if shortcuts_ui::action_pressed(s, ShortcutAction::ToggleInspector, i) {
                    self.ui_state.fullscreen_panels.inspector.open =
                        !self.ui_state.fullscreen_panels.inspector.open;
                    self.ui_state_dirty = true;
                }
                if shortcuts_ui::action_pressed(s, ShortcutAction::ToggleTabs, i) {
                    self.ui_state.fullscreen_panels.tabs.open =
                        !self.ui_state.fullscreen_panels.tabs.open;
                    self.ui_state_dirty = true;
                }
            }
            if shortcuts_ui::action_pressed(s, ShortcutAction::NextImageExtend, i) {
                step_delta = Some(1);
                step_extend = true;
            } else if shortcuts_ui::action_pressed(s, ShortcutAction::PrevImageExtend, i) {
                step_delta = Some(-1);
                step_extend = true;
            } else if shortcuts_ui::action_pressed(s, ShortcutAction::NextImage, i) {
                step_delta = Some(1);
                step_extend = false;
            } else if shortcuts_ui::action_pressed(s, ShortcutAction::PrevImage, i) {
                step_delta = Some(-1);
                step_extend = false;
            }
        });

        if undo_req {
            self.undo();
        }
        if redo_req {
            self.redo();
        }
        if copy_file_req
            && let Some(path) = self
                .selected_idx
                .and_then(|idx| self.filmstrip.get(idx))
                .map(|item| item.path.clone())
                .or_else(|| self.loaded.as_ref().map(|l| l.path.clone()))
            {
                self.copy_file_action(&path);
            }
        if paste_file_req
            && let Some(folder) = self.current_folder.clone() {
                self.paste_file_to_folder(&folder);
            }
        if refresh_req {
            self.refresh_current_folder();
        }
        if trash_req
            && let Some(path) = self
                .selected_idx
                .and_then(|idx| self.filmstrip.get(idx))
                .map(|item| item.path.clone())
                .or_else(|| self.loaded.as_ref().map(|l| l.path.clone()))
            {
                self.request_trash_file(path);
            }
        if exit_fullscreen {
            self.set_fullscreen(ctx, false);
        } else if toggle_fullscreen {
            self.set_fullscreen(ctx, !self.is_fullscreen);
        }
        if let Some(d) = step_delta {
            if step_extend {
                self.extend_selection_by_step(d);
            } else {
                self.step_selection(d);
            }
        }
    }

    pub(super) fn render_top_bar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("RawSuite: Develop").strong().size(15.0));
            ui.separator();

            ui.label(RichText::new("Open").weak());

            if ui
                .button((
                    self.icons.image("document", 14.0, Color32::WHITE),
                    "",
                ))
                .on_hover_text("Open File")
                .clicked()
                && let Some(paths) = rfd::FileDialog::new()
                    .add_filter(
                        "Images & RAW",
                        &[
                            "arw", "cr2", "cr3", "dng", "nef", "raf", "orf", "rw2", "jpg", "jpeg",
                            "png", "tif", "tiff",
                        ],
                    )
                    .pick_files()
                {
                    if paths.len() == 1 {
                        let path = &paths[0];
                        if let Some(parent) = path.parent() {
                            self.open_folder(parent, Some(path));
                        }
                    } else if !paths.is_empty() {
                        self.open_file_list(paths, None);
                    }
                }

            if ui
                .button((
                    self.icons.image("folder_open", 14.0, Color32::WHITE),
                    "",
                ))
                .on_hover_text("Open Folder")
                .clicked()
                && let Some(folder) = rfd::FileDialog::new().pick_folder() {
                    self.open_folder(&folder, None);
                }

            ui.separator();
            let muted = Color32::from_rgb(140, 150, 160);
            let tint = |on: bool| if on { Color32::WHITE } else { muted };

            let left_on = self.ui_state.show_left_drawer;
            if ui
                .selectable_label(left_on, (self.icons.image("folder", 14.0, tint(left_on)), ""))
                .on_hover_text("Left Panel")
                .clicked()
            {
                self.ui_state.show_left_drawer = !self.ui_state.show_left_drawer;
                self.ui_state_dirty = true;
            }
            let dev_panel_on = self.ui_state.show_right_inspector;
            if ui
                .selectable_label(
                    dev_panel_on,
                    (self.icons.image("sliders", 14.0, tint(dev_panel_on)), ""),
                )
                .on_hover_text("Develop Panel")
                .clicked()
            {
                self.ui_state.show_right_inspector = !self.ui_state.show_right_inspector;
                self.ui_state_dirty = true;
            }
            let film_on = self.ui_state.show_filmstrip;
            if ui
                .selectable_label(
                    film_on,
                    (self.icons.image("filmstrip", 14.0, tint(film_on)), ""),
                )
                .on_hover_text("Filmstrip")
                .clicked()
            {
                self.ui_state.show_filmstrip = !self.ui_state.show_filmstrip;
                if self.ui_state.show_filmstrip {
                    self.scroll_filmstrip_to_selected = true;
                }
                self.ui_state_dirty = true;
            }

            let prev_vm = self.ui_state.view_mode;
            let dev_on = self.ui_state.view_mode == ViewMode::Develop;
            ui.selectable_value(
                &mut self.ui_state.view_mode,
                ViewMode::Develop,
                (self.icons.image("eye", 14.0, tint(dev_on)), ""),
            )
            .on_hover_text("Develop View");
            let ba_on = self.ui_state.view_mode == ViewMode::SplitCompare;
            ui.selectable_value(
                &mut self.ui_state.view_mode,
                ViewMode::SplitCompare,
                (self.icons.image("compare", 14.0, tint(ba_on)), ""),
            )
            .on_hover_text(
                self.settings
                    .shortcuts
                    .tooltip("Before / After", rawsuite_develop_core::ShortcutAction::ToggleCompare),
            );
            if self.ui_state.view_mode != prev_vm {
                self.ui_state_dirty = true;
            }

            if ui
                .button((
                    self.icons.image("maximize", 14.0, Color32::WHITE),
                    "",
                ))
                .on_hover_text(
                    self.settings
                        .shortcuts
                        .tooltip("Fullscreen", rawsuite_develop_core::ShortcutAction::ToggleFullscreen),
                )
                .clicked()
            {
                self.set_fullscreen(ctx, true);
            }
            let share_on = self.lan_share.is_some();
            let share_tip = if let Some(server) = &self.lan_share {
                format!("Stop Local Share ({})", server.url())
            } else {
                "Start Local Share & Copy URL".to_string()
            };
            let share_tint = if share_on {
                Color32::from_rgb(56, 189, 248)
            } else {
                muted
            };
            if ui
                .selectable_label(share_on, (self.icons.image("share", 14.0, share_tint), ""))
                .on_hover_text(share_tip)
                .clicked()
            {
                if self.lan_share.is_some() {
                    self.lan_share = None;
                    self.lan_share_renderer = None;
                    self.lan_share_status = "Stopped.".to_string();
                } else {
                    match lan_share::LanShareServer::start(lan_share::DEFAULT_LAN_PORT) {
                        Ok(server) => {
                            let url = server.url();
                            ctx.copy_text(url.clone());
                            self.lan_share_status = format!("Sharing (copied): {url}");
                            self.lan_share = Some(server);
                            self.lan_share_dirty = true;
                        }
                        Err(err) => {
                            self.lan_share_status = err;
                        }
                    }
                }
            }

            ui.separator();
            ui.label("Filter:");
            let prev_filter = self.ui_state.filmstrip_filter;
            ui.selectable_value(
                &mut self.ui_state.filmstrip_filter,
                FilmstripFilter::All,
                "All",
            )
            .on_hover_text("Show All Images");
            if ui
                .selectable_label(
                    self.ui_state.filmstrip_filter == FilmstripFilter::Picked,
                    (self.icons.image("check", 14.0, Color32::WHITE), " Picked"),
                )
                .on_hover_text("Show Picked Images")
                .clicked()
            {
                self.ui_state.filmstrip_filter = FilmstripFilter::Picked;
            }
            let mut next_rated = self.ui_state.filmstrip_filter;
            egui::ComboBox::from_id_salt("filmstrip_rated_filter")
                .width(32.0)
                .selected_text(match next_rated {
                    FilmstripFilter::Rated0Plus => "0+",
                    FilmstripFilter::Rated1Plus => "1+",
                    FilmstripFilter::Rated2Plus => "2+",
                    FilmstripFilter::Rated3Plus => "3+",
                    FilmstripFilter::Rated4Plus => "4+",
                    _ => "0+",
                })
                .show_ui(ui, |ui| {
                    for (variant, label) in [
                        (FilmstripFilter::Rated0Plus, "0+"),
                        (FilmstripFilter::Rated1Plus, "1+"),
                        (FilmstripFilter::Rated2Plus, "2+"),
                        (FilmstripFilter::Rated3Plus, "3+"),
                        (FilmstripFilter::Rated4Plus, "4+"),
                    ] {
                        let selected = next_rated == variant;
                        if ui
                            .selectable_label(
                                selected,
                                (
                                    self.icons.image("star", 12.0, Color32::WHITE),
                                    label,
                                ),
                            )
                            .clicked()
                        {
                            next_rated = variant;
                        }
                    }
                });
            if next_rated != self.ui_state.filmstrip_filter {
                self.ui_state.filmstrip_filter = next_rated;
                self.ui_state_dirty = true;
            }
            if ui
                .selectable_label(
                    self.ui_state.filmstrip_filter == FilmstripFilter::Edited,
                    (self.icons.image("brush", 14.0, Color32::WHITE), " Edited"),
                )
                .on_hover_text("Show Edited Images")
                .clicked()
            {
                self.ui_state.filmstrip_filter = FilmstripFilter::Edited;
            }
            if self.ui_state.filmstrip_filter != prev_filter {
                self.ui_state_dirty = true;
            }



            ui.separator();
            if ui
                .selectable_label(
                    self.ui_state.fit_to_screen,
                    (self.icons.image("fit_to_screen", 14.0, tint(self.ui_state.fit_to_screen)), ""),
                )
                .on_hover_text(
                    self.settings
                        .shortcuts
                        .tooltip("Fit to Screen", rawsuite_develop_core::ShortcutAction::ToggleZoom),
                )
                .clicked()
            {
                self.ui_state.fit_to_screen = true;
                self.pan = Vec2::ZERO;
                self.ui_state_dirty = true;
            }
            if ui
                .selectable_label(
                    !self.ui_state.fit_to_screen && (self.ui_state.zoom - 1.0).abs() < 0.01,
                    (self.icons.image("loupe", 14.0, tint(!self.ui_state.fit_to_screen && (self.ui_state.zoom - 1.0).abs() < 0.01)), ""),
                )
                .on_hover_text(
                    self.settings
                        .shortcuts
                        .tooltip("1:1 (100%)", rawsuite_develop_core::ShortcutAction::ToggleZoom),
                )
                .clicked()
            {
                self.ui_state.fit_to_screen = false;
                self.ui_state.zoom = 1.0;
                self.pan = Vec2::ZERO;
                self.ui_state_dirty = true;
            }
            if ui
                .selectable_label(
                    self.ui_state.clipping_overlay,
                    (self.icons.image("warning", 14.0, tint(self.ui_state.clipping_overlay)), ""),
                )
                .on_hover_text(
                    self.settings
                        .shortcuts
                        .tooltip("Toggle Highlight / Shadow Clipping", rawsuite_develop_core::ShortcutAction::ToggleClipping),
                )
                .clicked()
            {
                self.ui_state.clipping_overlay = !self.ui_state.clipping_overlay;
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if ui
                .selectable_label(
                    self.ui_state.focus_peaking,
                    (self.icons.image("focus_peak", 14.0, tint(self.ui_state.focus_peaking)), ""),
                )
                .on_hover_text(
                    self.settings
                        .shortcuts
                        .tooltip("Toggle GPU Focus Peaking", rawsuite_develop_core::ShortcutAction::ToggleFocusPeaking),
                )
                .clicked()
            {
                self.ui_state.focus_peaking = !self.ui_state.focus_peaking;
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if ui
                .selectable_label(
                    self.ui_state.show_focus_point,
                    (self.icons.image("target", 14.0, tint(self.ui_state.show_focus_point)), ""),
                )
                .on_hover_text(
                    self.settings
                        .shortcuts
                        .tooltip("Toggle Camera AF Focus Point", rawsuite_develop_core::ShortcutAction::ToggleFocusPoint),
                )
                .clicked()
            {
                self.ui_state.show_focus_point = !self.ui_state.show_focus_point;
                self.ui_state_dirty = true;
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .selectable_label(
                    self.show_about_modal,
                    (self.icons.image("info", 14.0, Color32::WHITE), " About"),
                )
                    .on_hover_text("About RawSuite: Develop")
                    .clicked()
                {
                    self.show_about_modal = !self.show_about_modal;
                }
                if ui
                    .selectable_label(self.show_help_modal, "?")
                    .on_hover_text(
                        self.settings
                            .shortcuts
                            .tooltip("Keyboard Shortcuts", rawsuite_develop_core::ShortcutAction::ToggleHelp),
                    )
                    .clicked()
                {
                    self.show_help_modal = !self.show_help_modal;
                }
                if ui
                    .selectable_label(
                    self.show_settings_modal,
                    (self.icons.image("settings", 14.0, Color32::WHITE), " Settings"),
                )
                    .on_hover_text("RawSuite: Develop Settings")
                    .clicked()
                {
                    self.show_settings_modal = !self.show_settings_modal;
                }
                if ui
                    .button((
                        self.icons.image("floppy", 14.0, Color32::WHITE),
                        " Save Sidecar",
                    ))
                    .on_hover_text("Save Sidecar")
                    .clicked()
                {
                    self.save_current_sidecars();
                }
                let delete_path = self
                    .selected_idx
                    .and_then(|idx| self.filmstrip.get(idx))
                    .map(|item| item.path.clone())
                    .or_else(|| self.loaded.as_ref().map(|l| l.path.clone()));
                if ui
                    .add_enabled(
                        delete_path.is_some(),
                        egui::Button::new((
                            self.icons.image("trash", 14.0, Color32::WHITE),
                            " Delete",
                        )),
                    )
                    .on_hover_text(
                        self.settings
                            .shortcuts
                            .tooltip("Move current file to Trash", rawsuite_develop_core::ShortcutAction::TrashFile),
                    )
                    .clicked()
                    && let Some(path) = delete_path
                {
                    self.request_trash_file(path);
                }
            });
        });
    }
}
