use super::*;

pub(super) struct FullscreenPanelState {
    pub folders_open: bool,
    pub inspector_open: bool,
    pub filmstrip_open: bool,
    pub tabs_open: bool,
}

impl Default for FullscreenPanelState {
    fn default() -> Self {
        Self {
            folders_open: false,
            inspector_open: true,
            filmstrip_open: false,
            tabs_open: false,
        }
    }
}

impl RawSuiteDevelopApp {
    pub(super) fn render_fullscreen_overlays(&mut self, ctx: &egui::Context) {
        self.render_fullscreen_controls(ctx);
        self.render_fullscreen_panels(ctx);
    }

    fn render_fullscreen_controls(&mut self, ctx: &egui::Context) {
        egui::Area::new(egui::Id::unique("develop_fullscreen_controls"))
            .order(egui::Order::Foreground)
            .anchor(egui::Align2::CENTER_TOP, Vec2::new(0.0, 10.0))
            .show(ctx, |ui| {
                ui.set_max_width((ctx.content_rect().width() - 20.0).max(280.0));
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(12, 16, 25, 238))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(56, 70, 92)))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            let selected_idx = self.selected_idx;
                            if touch_button(ui, "‹ Prev", selected_idx.is_some_and(|idx| idx > 0))
                                .clicked()
                            {
                                self.step_selection(-1);
                            }
                            if touch_button(
                                ui,
                                "Next ›",
                                selected_idx.is_some_and(|idx| idx + 1 < self.filmstrip.len()),
                            )
                            .clicked()
                            {
                                self.step_selection(1);
                            }

                            if touch_button(ui, "Fit", true).clicked() {
                                self.ui_state.fit_to_screen = true;
                                self.pan = Vec2::ZERO;
                                self.ui_state_dirty = true;
                            }
                            if touch_button(ui, "1:1", true).clicked() {
                                self.ui_state.fit_to_screen = false;
                                self.ui_state.zoom = 1.0;
                                self.pan = Vec2::ZERO;
                                self.ui_state_dirty = true;
                            }

                            let mode_label = match self.ui_state.view_mode {
                                ViewMode::Develop => "Develop",
                                ViewMode::SplitCompare => "Before / After",
                            };
                            if touch_button(ui, mode_label, true).clicked() {
                                self.ui_state.view_mode = match self.ui_state.view_mode {
                                    ViewMode::Develop => ViewMode::SplitCompare,
                                    ViewMode::SplitCompare => ViewMode::Develop,
                                };
                                self.ui_state_dirty = true;
                                if let Some(loaded) = &mut self.loaded {
                                    loaded.dirty_gpu = true;
                                }
                            }

                            if touch_button(
                                ui,
                                if self.crop_mode {
                                    "Finish Crop"
                                } else {
                                    "Crop"
                                },
                                true,
                            )
                            .clicked()
                            {
                                self.crop_mode = !self.crop_mode;
                                self.crop_drag = None;
                                self.crop_drag_aspect = None;
                                if self.crop_mode && self.doc.crop.region.is_none() {
                                    self.doc.crop.region =
                                        Some(rawsuite_develop_core::CropRegion::default());
                                }
                                if let Some(loaded) = &mut self.loaded {
                                    loaded.dirty_gpu = true;
                                }
                            }

                            toggle_panel_button(
                                ui,
                                "Folders",
                                &mut self.fullscreen_panels.folders_open,
                            );
                            toggle_panel_button(
                                ui,
                                "Develop",
                                &mut self.fullscreen_panels.inspector_open,
                            );
                            toggle_panel_button(
                                ui,
                                "Filmstrip",
                                &mut self.fullscreen_panels.filmstrip_open,
                            );
                            toggle_panel_button(
                                ui,
                                "Workspaces",
                                &mut self.fullscreen_panels.tabs_open,
                            );

                            if touch_button(ui, "Exit", true).clicked() {
                                self.set_fullscreen(ctx, false);
                            }

                            let active_name = selected_idx
                                .and_then(|idx| self.filmstrip.get(idx))
                                .map(|item| item.filename.as_str())
                                .unwrap_or("No image selected");
                            ui.label(RichText::new(active_name).size(15.0).strong());
                        });
                    });
            });
    }

    fn render_fullscreen_panels(&mut self, ctx: &egui::Context) {
        let screen = ctx.content_rect();
        let right = (screen.right() - 330.0).max(screen.left() + 16.0);
        let bottom = (screen.bottom() - 250.0).max(screen.top() + 80.0);
        let tabs_left = (screen.center().x - 210.0).max(screen.left() + 16.0);

        let mut folders_open = self.fullscreen_panels.folders_open;
        egui::Window::new("Folders")
            .id(egui::Id::unique("develop_fullscreen_folders"))
            .default_pos(Pos2::new(screen.left() + 16.0, screen.top() + 82.0))
            .default_size(Vec2::new(290.0, 460.0))
            .resizable(true)
            .movable(true)
            .open(&mut folders_open)
            .show(ctx, |ui| self.render_left_drawer(ui));
        self.fullscreen_panels.folders_open = folders_open;

        let mut inspector_open = self.fullscreen_panels.inspector_open;
        egui::Window::new("Develop")
            .id(egui::Id::unique("develop_fullscreen_inspector"))
            .default_pos(Pos2::new(right, screen.top() + 82.0))
            .default_size(Vec2::new(
                340.0,
                fullscreen_inspector_default_height(screen.height()),
            ))
            .resizable(true)
            .movable(true)
            .open(&mut inspector_open)
            .show(ctx, |ui| self.render_right_inspector(ui));
        self.fullscreen_panels.inspector_open = inspector_open;

        let mut filmstrip_open = self.fullscreen_panels.filmstrip_open;
        egui::Window::new("Filmstrip")
            .id(egui::Id::unique("develop_fullscreen_filmstrip"))
            .default_pos(Pos2::new(screen.left() + 16.0, bottom))
            .default_size(Vec2::new((screen.width() * 0.6).clamp(320.0, 900.0), 220.0))
            .resizable(true)
            .movable(true)
            .open(&mut filmstrip_open)
            .show(ctx, |ui| self.render_filmstrip(ui));
        self.fullscreen_panels.filmstrip_open = filmstrip_open;

        let mut tabs_open = self.fullscreen_panels.tabs_open;
        egui::Window::new("Workspaces")
            .id(egui::Id::unique("develop_fullscreen_tabs"))
            .default_pos(Pos2::new(tabs_left, screen.top() + 82.0))
            .default_size(Vec2::new(420.0, 120.0))
            .resizable(true)
            .movable(true)
            .open(&mut tabs_open)
            .show(ctx, |ui| self.render_tab_strip(ui));
        self.fullscreen_panels.tabs_open = tabs_open;
    }
}

fn touch_button(ui: &mut egui::Ui, label: &str, enabled: bool) -> egui::Response {
    ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(label).size(16.0).strong())
            .corner_radius(CornerRadius::same(10))
            .min_size(Vec2::new(82.0, 56.0)),
    )
}

fn toggle_panel_button(ui: &mut egui::Ui, label: &str, open: &mut bool) {
    let response = ui.add_sized(
        Vec2::new(92.0, 56.0),
        egui::Button::new(RichText::new(label).size(15.0).strong())
            .selected(*open)
            .corner_radius(CornerRadius::same(10)),
    );
    if response.clicked() {
        *open = !*open;
    }
}

fn fullscreen_inspector_default_height(screen_height: f32) -> f32 {
    (screen_height * 0.8).max(240.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fullscreen_inspector_starts_open() {
        let panels = FullscreenPanelState::default();
        assert!(!panels.folders_open);
        assert!(panels.inspector_open);
        assert!(!panels.filmstrip_open);
        assert!(!panels.tabs_open);
    }

    #[test]
    fn fullscreen_inspector_default_height_is_eighty_percent_of_screen() {
        assert!((fullscreen_inspector_default_height(1000.0) - 800.0).abs() < 1e-3);
        assert!((fullscreen_inspector_default_height(1440.0) - 1152.0).abs() < 1e-3);
        assert_eq!(fullscreen_inspector_default_height(200.0), 240.0);
    }
}
