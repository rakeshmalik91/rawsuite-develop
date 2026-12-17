use super::*;

impl RawSuiteDevelopApp {
    pub(super) fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        if self.pending_trash_path.is_some() {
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
                self.pending_trash_path = None;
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
            if i.key_pressed(egui::Key::F5) {
                refresh_req = true;
            }
            if i.key_pressed(egui::Key::Delete) {
                trash_req = true;
            }
            if i.key_pressed(egui::Key::F11) {
                toggle_fullscreen = true;
            }
            if i.events.iter().any(|e| matches!(e, egui::Event::Copy))
                || (i.modifiers.command && !i.modifiers.shift && i.key_pressed(egui::Key::C))
            {
                copy_file_req = true;
            }
            if i.modifiers.command && !i.modifiers.shift && i.key_pressed(egui::Key::V) {
                paste_file_req = true;
            }
            if i.modifiers.command && !i.modifiers.shift && i.key_pressed(egui::Key::A) {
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
            if i.modifiers.command && i.modifiers.shift && i.key_pressed(egui::Key::E)
                && self.loaded.is_some()
            {
                if self.selected_indices.len() > 1 {
                    self.export_batch_scope = ExportBatchScope::Selected;
                }
                self.show_export_modal = true;
            }
            if i.modifiers.command && i.key_pressed(egui::Key::Z) {
                undo_req = true;
            }
            if i.modifiers.command && (i.key_pressed(egui::Key::Y) || i.key_pressed(egui::Key::R)) {
                redo_req = true;
            }
            if i.key_pressed(egui::Key::F1)
                || (i.modifiers.shift && i.key_pressed(egui::Key::Slash))
            {
                self.show_help_modal = !self.show_help_modal;
            }
            if i.key_pressed(egui::Key::Escape) {
                if self.is_fullscreen {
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
                    self.pending_trash_path = None;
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
            if i.key_pressed(egui::Key::C)
                && !i.modifiers.command
                && !i.modifiers.alt
                && !i.modifiers.shift
            {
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
            if i.key_pressed(egui::Key::J) {
                self.ui_state.clipping_overlay = !self.ui_state.clipping_overlay;
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if i.key_pressed(egui::Key::K) && !i.modifiers.command {
                self.ui_state.focus_peaking = !self.ui_state.focus_peaking;
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if i.key_pressed(egui::Key::F) && !i.modifiers.command {
                self.ui_state.show_focus_point = !self.ui_state.show_focus_point;
                self.ui_state_dirty = true;
            }
            if i.key_pressed(egui::Key::Backslash) {
                self.ui_state.view_mode = match self.ui_state.view_mode {
                    ViewMode::Develop => ViewMode::SplitCompare,
                    ViewMode::SplitCompare => ViewMode::Develop,
                };
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if i.key_pressed(egui::Key::Z) && !i.modifiers.command {
                self.ui_state.fit_to_screen = !self.ui_state.fit_to_screen;
                if !self.ui_state.fit_to_screen {
                    self.ui_state.zoom = 1.0;
                }
                self.pan = Vec2::ZERO;
                self.ui_state_dirty = true;
            }
            if self.is_fullscreen
                && !i.modifiers.command
                && !i.modifiers.alt
                && !i.modifiers.shift
            {
                if i.key_pressed(egui::Key::B) {
                    self.ui_state.fullscreen_panels.filmstrip.open =
                        !self.ui_state.fullscreen_panels.filmstrip.open;
                    if self.ui_state.fullscreen_panels.filmstrip.open {
                        self.scroll_filmstrip_to_selected = true;
                    }
                    self.ui_state_dirty = true;
                }
                if i.key_pressed(egui::Key::O) {
                    self.ui_state.fullscreen_panels.folders.open =
                        !self.ui_state.fullscreen_panels.folders.open;
                    self.ui_state_dirty = true;
                }
                if i.key_pressed(egui::Key::I) {
                    self.ui_state.fullscreen_panels.inspector.open =
                        !self.ui_state.fullscreen_panels.inspector.open;
                    self.ui_state_dirty = true;
                }
                if i.key_pressed(egui::Key::W) {
                    self.ui_state.fullscreen_panels.tabs.open =
                        !self.ui_state.fullscreen_panels.tabs.open;
                    self.ui_state_dirty = true;
                }
            }
            if i.key_pressed(egui::Key::ArrowRight) {
                step_delta = Some(1);
                step_extend = i.modifiers.shift;
            } else if i.key_pressed(egui::Key::ArrowLeft) {
                step_delta = Some(-1);
                step_extend = i.modifiers.shift;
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

            if ui.button("Open File...").clicked()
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

            if ui.button("Open Folder...").clicked()
                && let Some(folder) = rfd::FileDialog::new().pick_folder() {
                    self.open_folder(&folder, None);
                }

            ui.separator();
            ui.label("Panels:");
            if ui
                .selectable_label(self.ui_state.show_left_drawer, "Left")
                .clicked()
            {
                self.ui_state.show_left_drawer = !self.ui_state.show_left_drawer;
                self.ui_state_dirty = true;
            }
            if ui
                .selectable_label(self.ui_state.show_right_inspector, "Develop")
                .clicked()
            {
                self.ui_state.show_right_inspector = !self.ui_state.show_right_inspector;
                self.ui_state_dirty = true;
            }
            if ui
                .selectable_label(self.ui_state.show_filmstrip, "Filmstrip")
                .clicked()
            {
                self.ui_state.show_filmstrip = !self.ui_state.show_filmstrip;
                if self.ui_state.show_filmstrip {
                    self.scroll_filmstrip_to_selected = true;
                }
                self.ui_state_dirty = true;
            }

            ui.separator();
            ui.label("Filter:");
            let prev_filter = self.ui_state.filmstrip_filter;
            ui.selectable_value(
                &mut self.ui_state.filmstrip_filter,
                FilmstripFilter::All,
                "All",
            );
            ui.selectable_value(
                &mut self.ui_state.filmstrip_filter,
                FilmstripFilter::Picked,
                "✓ Picked",
            );
            ui.selectable_value(
                &mut self.ui_state.filmstrip_filter,
                FilmstripFilter::Rated1Plus,
                "* 1+",
            );
            ui.selectable_value(
                &mut self.ui_state.filmstrip_filter,
                FilmstripFilter::Edited,
                "✎ Edited",
            );
            if self.ui_state.filmstrip_filter != prev_filter {
                self.ui_state_dirty = true;
            }

            ui.separator();
            let prev_vm = self.ui_state.view_mode;
            ui.selectable_value(&mut self.ui_state.view_mode, ViewMode::Develop, "Develop");
            ui.selectable_value(
                &mut self.ui_state.view_mode,
                ViewMode::SplitCompare,
                "Before / After [\\]",
            );
            if self.ui_state.view_mode != prev_vm {
                self.ui_state_dirty = true;
            }

            ui.separator();
            if ui
                .selectable_label(self.ui_state.fit_to_screen, "Fit")
                .clicked()
            {
                self.ui_state.fit_to_screen = true;
                self.pan = Vec2::ZERO;
                self.ui_state_dirty = true;
            }
            if ui
                .selectable_label(
                    !self.ui_state.fit_to_screen && (self.ui_state.zoom - 1.0).abs() < 0.01,
                    "1:1",
                )
                .clicked()
            {
                self.ui_state.fit_to_screen = false;
                self.ui_state.zoom = 1.0;
                self.pan = Vec2::ZERO;
                self.ui_state_dirty = true;
            }
            if ui
                .selectable_label(self.ui_state.clipping_overlay, "Clip [J]")
                .clicked()
            {
                self.ui_state.clipping_overlay = !self.ui_state.clipping_overlay;
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if ui
                .selectable_label(self.ui_state.focus_peaking, "Peak [K]")
                .on_hover_text("Toggle GPU focus peaking overlay [K]")
                .clicked()
            {
                self.ui_state.focus_peaking = !self.ui_state.focus_peaking;
                self.ui_state_dirty = true;
                if let Some(loaded) = &mut self.loaded {
                    loaded.dirty_gpu = true;
                }
            }
            if ui
                .selectable_label(self.ui_state.show_focus_point, "Focus [F]")
                .on_hover_text("Toggle camera AF focus point box [F]")
                .clicked()
            {
                self.ui_state.show_focus_point = !self.ui_state.show_focus_point;
                self.ui_state_dirty = true;
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Fullscreen [F11]").clicked() {
                    self.set_fullscreen(ctx, true);
                }
                if ui
                    .selectable_label(self.show_about_modal, "ℹ About")
                    .on_hover_text("About RawSuite: Develop")
                    .clicked()
                {
                    self.show_about_modal = !self.show_about_modal;
                }
                if ui
                    .selectable_label(self.show_help_modal, "?")
                    .on_hover_text("Keyboard Shortcuts [F1 / ?]")
                    .clicked()
                {
                    self.show_help_modal = !self.show_help_modal;
                }
                if ui
                    .selectable_label(self.show_settings_modal, "⚙ Settings")
                    .on_hover_text("RawSuite: Develop Settings")
                    .clicked()
                {
                    self.show_settings_modal = !self.show_settings_modal;
                }
                if ui.button("Save Sidecar").clicked() {
                    self.save_current_sidecars();
                }
                let delete_path = self
                    .selected_idx
                    .and_then(|idx| self.filmstrip.get(idx))
                    .map(|item| item.path.clone())
                    .or_else(|| self.loaded.as_ref().map(|l| l.path.clone()));
                if ui
                    .add_enabled(delete_path.is_some(), egui::Button::new("🗑 Delete"))
                    .on_hover_text("Move current file to Trash (Del)")
                    .clicked()
                    && let Some(path) = delete_path
                {
                    self.request_trash_file(path);
                }
            });
        });
    }
}
