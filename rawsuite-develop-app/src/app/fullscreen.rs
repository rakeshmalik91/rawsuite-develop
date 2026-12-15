use super::*;
use rawsuite_develop_core::FullscreenPanelGeometry;

impl RawSuiteDevelopApp {
    pub(super) fn render_fullscreen_overlays(&mut self, ctx: &egui::Context) {
        self.render_fullscreen_controls(ctx);
        self.render_fullscreen_panels(ctx);
    }

    fn render_fullscreen_controls(&mut self, ctx: &egui::Context) {
        let opacity = self.settings.fullscreen_panel_opacity;
        let overlay_alpha = fullscreen_overlay_alpha(opacity);
        let screen = ctx.content_rect();
        let init_pos = self
            .ui_state
            .fullscreen_panels
            .controls_pos
            .map(|pos| clamp_window_pos(pos, screen))
            .unwrap_or_else(|| {
                Pos2::new(
                    (screen.center().x - 440.0).max(screen.left() + 16.0),
                    screen.top() + 10.0,
                )
            });
        if let Some(ir) = egui::Window::new("Controls")
            .id(egui::Id::unique("develop_fullscreen_controls"))
            .frame(fullscreen_window_frame(ctx, opacity))
            .default_pos(init_pos)
            .max_width((screen.width() - 20.0).max(280.0))
            .default_open(!self.ui_state.fullscreen_panels.controls_collapsed)
            .collapsible(true)
            .movable(true)
            .resizable(false)
            .auto_sized()
            .show(ctx, |ui| {
                let visuals = ui.visuals_mut();
                visuals.window_fill = with_alpha(visuals.window_fill, overlay_alpha);
                visuals.panel_fill = with_alpha(visuals.panel_fill, overlay_alpha);
                visuals.faint_bg_color = with_alpha(visuals.faint_bg_color, overlay_alpha);
                visuals.extreme_bg_color = with_alpha(visuals.extreme_bg_color, overlay_alpha);
                ui.horizontal_wrapped(|ui| {
                            if let Some(icon_tex) = &self.splash_logo {
                                ui.add(
                                    egui::Image::new((icon_tex.id(), Vec2::splat(48.0)))
                                        .corner_radius(CornerRadius::same(8)),
                                )
                                .on_hover_text("RawSuite: Develop");
                            }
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

                            let pick_path = selected_idx
                                .and_then(|idx| self.filmstrip.get(idx))
                                .map(|item| item.path.clone())
                                .or_else(|| self.loaded.as_ref().map(|l| l.path.clone()));
                            if touch_button(ui, "Pick", pick_path.is_some())
                                .on_hover_text("Open current image in RawSuite: Pick")
                                .clicked()
                                && let Some(path) = pick_path
                            {
                                self.open_in_rawsuite_pick(&path);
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
                                    "Finish Crop [C]"
                                } else {
                                    "Crop [C]"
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

                            let filmstrip_toggled = toggle_panel_button(
                                ui,
                                "Filmstrip [B]",
                                &mut self.ui_state.fullscreen_panels.filmstrip.open,
                            );
                            if filmstrip_toggled && self.ui_state.fullscreen_panels.filmstrip.open
                            {
                                self.scroll_filmstrip_to_selected = true;
                            }
                            if toggle_panel_button(
                                ui,
                                "Folders [O]",
                                &mut self.ui_state.fullscreen_panels.folders.open,
                            ) || toggle_panel_button(
                                ui,
                                "Develop [I]",
                                &mut self.ui_state.fullscreen_panels.inspector.open,
                            ) || filmstrip_toggled
                                || toggle_panel_button(
                                    ui,
                                    "Workspaces",
                                    &mut self.ui_state.fullscreen_panels.tabs.open,
                                )
                            {
                                self.ui_state_dirty = true;
                            }

                            if touch_button(ui, "Exit", true).clicked() {
                                self.set_fullscreen(ctx, false);
                            }

                            let active_name = selected_idx
                                .and_then(|idx| self.filmstrip.get(idx))
                                .map(|item| item.filename.as_str())
                                .unwrap_or("No image selected");
                            ui.label(RichText::new(active_name).size(15.0).strong());
                        });
            })
        {
            let rect = ir.response.rect;
            let new_pos = [rect.min.x, rect.min.y];
            if self.ui_state.fullscreen_panels.controls_pos != Some(new_pos) {
                self.ui_state.fullscreen_panels.controls_pos = Some(new_pos);
                self.ui_state_dirty = true;
            }
            let new_collapsed = ir.inner.is_none();
            if self.ui_state.fullscreen_panels.controls_collapsed != new_collapsed {
                self.ui_state.fullscreen_panels.controls_collapsed = new_collapsed;
                self.ui_state_dirty = true;
            }
            if new_collapsed {
                let active_name = self
                    .selected_idx
                    .and_then(|idx| self.filmstrip.get(idx))
                    .map(|item| item.filename.as_str())
                    .unwrap_or("No image selected");
                egui::Area::new(egui::Id::unique("develop_fullscreen_controls_filename"))
                    .order(egui::Order::Foreground)
                    .fixed_pos(Pos2::new(rect.left(), rect.bottom() + 4.0))
                    .show(ctx, |ui| {
                        egui::Frame::new()
                            .fill(Color32::from_rgba_unmultiplied(12, 16, 25, overlay_alpha))
                            .stroke(Stroke::new(
                                1.0,
                                Color32::from_rgba_unmultiplied(56, 70, 92, overlay_alpha),
                            ))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(egui::Margin::symmetric(8, 4))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    if let Some(icon_tex) = &self.splash_logo {
                                        ui.add(
                                            egui::Image::new((icon_tex.id(), Vec2::splat(24.0)))
                                                .corner_radius(CornerRadius::same(4)),
                                        );
                                    }
                                    ui.label(RichText::new(active_name).size(13.0).strong());
                                });
                            });
                    });
            }
        }
    }

    fn render_fullscreen_panels(&mut self, ctx: &egui::Context) {
        let screen = ctx.content_rect();
        let right = (screen.right() - 330.0).max(screen.left() + 16.0);
        let bottom = (screen.bottom() - 250.0).max(screen.top() + 80.0);
        let tabs_left = (screen.center().x - 210.0).max(screen.left() + 16.0);
        let opacity = self.settings.fullscreen_panel_opacity;

        let mut folders_geo = self.ui_state.fullscreen_panels.folders;
        let folders_changed = show_persisted_fullscreen_window(
            ctx,
            FullscreenWindowSpec {
                id: "develop_fullscreen_folders",
                title: "Folders",
                screen,
                default_pos: Pos2::new(screen.left() + 16.0, screen.top() + 82.0),
                default_size: Vec2::new(290.0, 460.0),
            },
            &mut folders_geo,
            opacity,
            |ui| self.render_left_drawer(ui),
        );
        self.ui_state.fullscreen_panels.folders = folders_geo;

        let mut inspector_geo = self.ui_state.fullscreen_panels.inspector;
        let inspector_changed = show_persisted_fullscreen_window(
            ctx,
            FullscreenWindowSpec {
                id: "develop_fullscreen_inspector",
                title: "Develop",
                screen,
                default_pos: Pos2::new(right, screen.top() + 82.0),
                default_size: Vec2::new(
                    340.0,
                    fullscreen_inspector_default_height(screen.height()),
                ),
            },
            &mut inspector_geo,
            opacity,
            |ui| self.render_right_inspector(ui),
        );
        self.ui_state.fullscreen_panels.inspector = inspector_geo;

        let mut filmstrip_geo = self.ui_state.fullscreen_panels.filmstrip;
        let filmstrip_changed = show_persisted_fullscreen_window(
            ctx,
            FullscreenWindowSpec {
                id: "develop_fullscreen_filmstrip",
                title: "Filmstrip",
                screen,
                default_pos: Pos2::new(screen.left() + 16.0, bottom),
                default_size: Vec2::new((screen.width() * 0.6).clamp(320.0, 900.0), 220.0),
            },
            &mut filmstrip_geo,
            opacity,
            |ui| self.render_filmstrip(ui),
        );
        self.ui_state.fullscreen_panels.filmstrip = filmstrip_geo;

        let mut tabs_geo = self.ui_state.fullscreen_panels.tabs;
        let tabs_changed = show_persisted_fullscreen_window(
            ctx,
            FullscreenWindowSpec {
                id: "develop_fullscreen_tabs",
                title: "Workspaces",
                screen,
                default_pos: Pos2::new(tabs_left, screen.top() + 82.0),
                default_size: Vec2::new(420.0, 120.0),
            },
            &mut tabs_geo,
            opacity,
            |ui| self.render_tab_strip(ui),
        );
        self.ui_state.fullscreen_panels.tabs = tabs_geo;

        if folders_changed || inspector_changed || filmstrip_changed || tabs_changed {
            self.ui_state_dirty = true;
        }
    }
}

struct FullscreenWindowSpec<'a> {
    id: &'a str,
    title: &'a str,
    screen: Rect,
    default_pos: Pos2,
    default_size: Vec2,
}

fn clamp_window_pos(pos: [f32; 2], screen: Rect) -> Pos2 {
    Pos2::new(
        pos[0].clamp(screen.left(), (screen.right() - 80.0).max(screen.left())),
        pos[1].clamp(screen.top(), (screen.bottom() - 40.0).max(screen.top())),
    )
}

fn fullscreen_overlay_alpha(opacity: f32) -> u8 {
    (opacity.clamp(0.2, 1.0) * 255.0).round() as u8
}

fn with_alpha(color: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha)
}

fn fullscreen_window_frame(ctx: &egui::Context, opacity: f32) -> egui::Frame {
    let mut frame = egui::Frame::window(&ctx.global_style());
    let alpha = fullscreen_overlay_alpha(opacity);
    frame.fill = with_alpha(frame.fill, alpha);
    frame.stroke.color = with_alpha(frame.stroke.color, alpha);
    frame
}

fn show_persisted_fullscreen_window(
    ctx: &egui::Context,
    spec: FullscreenWindowSpec<'_>,
    state: &mut FullscreenPanelGeometry,
    opacity: f32,
    add_contents: impl FnOnce(&mut egui::Ui),
) -> bool {
    let mut open = state.open;
    let init_pos = state
        .pos
        .map(|pos| clamp_window_pos(pos, spec.screen))
        .unwrap_or(spec.default_pos);
    let init_size = state
        .size
        .map(|[w, h]| Vec2::new(w.max(120.0), h.max(80.0)))
        .unwrap_or(spec.default_size);
    let alpha = fullscreen_overlay_alpha(opacity);

    let mut changed = false;
    if let Some(ir) = egui::Window::new(spec.title)
        .id(egui::Id::unique(spec.id))
        .frame(fullscreen_window_frame(ctx, opacity))
        .default_pos(init_pos)
        .default_size(init_size)
        .default_open(!state.collapsed)
        .resizable(true)
        .movable(true)
        .open(&mut open)
        .show(ctx, |ui| {
            let visuals = ui.visuals_mut();
            visuals.window_fill = with_alpha(visuals.window_fill, alpha);
            visuals.panel_fill = with_alpha(visuals.panel_fill, alpha);
            visuals.faint_bg_color = with_alpha(visuals.faint_bg_color, alpha);
            visuals.extreme_bg_color = with_alpha(visuals.extreme_bg_color, alpha);
            add_contents(ui);
        })
    {
        let rect = ir.response.rect;
        let new_pos = [rect.min.x, rect.min.y];
        if state.pos != Some(new_pos) {
            state.pos = Some(new_pos);
            changed = true;
        }
        let new_collapsed = ir.inner.is_none();
        if state.collapsed != new_collapsed {
            state.collapsed = new_collapsed;
            changed = true;
        }
        if !new_collapsed && rect.height() >= 80.0 {
            let new_size = [rect.width(), rect.height()];
            if state.size != Some(new_size) {
                state.size = Some(new_size);
                changed = true;
            }
        }
    }
    if state.open != open {
        state.open = open;
        changed = true;
    }
    changed
}

fn touch_button(ui: &mut egui::Ui, label: &str, enabled: bool) -> egui::Response {
    ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(label).size(16.0).strong())
            .corner_radius(CornerRadius::same(10))
            .min_size(Vec2::new(82.0, 56.0)),
    )
}

fn toggle_panel_button(ui: &mut egui::Ui, label: &str, open: &mut bool) -> bool {
    let response = ui.add(
        egui::Button::new(RichText::new(label).size(15.0).strong())
            .selected(*open)
            .corner_radius(CornerRadius::same(10))
            .min_size(Vec2::new(92.0, 56.0)),
    );
    if response.clicked() {
        *open = !*open;
        return true;
    }
    false
}

fn fullscreen_inspector_default_height(screen_height: f32) -> f32 {
    (screen_height * 0.8).max(240.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawsuite_develop_core::FullscreenPanelsState;

    #[test]
    fn fullscreen_inspector_starts_open() {
        let panels = FullscreenPanelsState::default();
        assert!(!panels.folders.open);
        assert!(panels.inspector.open);
        assert!(!panels.filmstrip.open);
        assert!(!panels.tabs.open);
    }

    #[test]
    fn fullscreen_inspector_default_height_is_eighty_percent_of_screen() {
        assert!((fullscreen_inspector_default_height(1000.0) - 800.0).abs() < 1e-3);
        assert!((fullscreen_inspector_default_height(1440.0) - 1152.0).abs() < 1e-3);
        assert_eq!(fullscreen_inspector_default_height(200.0), 240.0);
    }

    #[test]
    fn clamp_window_pos_keeps_offscreen_panels_reachable() {
        let screen = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1920.0, 1080.0));
        assert_eq!(clamp_window_pos([-200.0, -50.0], screen), Pos2::new(0.0, 0.0));
        assert_eq!(
            clamp_window_pos([2500.0, 1400.0], screen),
            Pos2::new(1840.0, 1040.0)
        );
        let tiny = Rect::from_min_max(Pos2::new(10.0, 20.0), Pos2::new(50.0, 40.0));
        assert_eq!(clamp_window_pos([999.0, 999.0], tiny), Pos2::new(10.0, 20.0));
    }

    #[test]
    fn fullscreen_overlay_alpha_clamps_to_supported_range() {
        assert_eq!(fullscreen_overlay_alpha(0.0), 51);
        assert_eq!(fullscreen_overlay_alpha(0.50), 128);
        assert_eq!(fullscreen_overlay_alpha(1.0), 255);
        assert_eq!(fullscreen_overlay_alpha(1.5), 255);
    }

    #[test]
    fn collapsed_fullscreen_panel_launches_collapsed_and_keeps_expanded_size() {
        let ctx = egui::Context::default();
        let mut state = FullscreenPanelGeometry {
            open: true,
            collapsed: true,
            pos: Some([20.0, 40.0]),
            size: Some([340.0, 800.0]),
        };
        let mut body_ran = false;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            show_persisted_fullscreen_window(
                ui.ctx(),
                FullscreenWindowSpec {
                    id: "develop_test_collapsed_panel",
                    title: "Develop",
                    screen: Rect::from_min_max(Pos2::ZERO, Pos2::new(1920.0, 1080.0)),
                    default_pos: Pos2::new(20.0, 40.0),
                    default_size: Vec2::new(340.0, 800.0),
                },
                &mut state,
                0.5,
                |_ui| {
                    body_ran = true;
                },
            );
        });
        out.textures_delta.clear();
        assert!(!body_ran, "collapsed window must launch collapsed");
        assert!(state.collapsed);
        assert_eq!(state.size, Some([340.0, 800.0]));
    }

    #[test]
    fn with_alpha_replaces_only_the_alpha_channel() {
        // egui stores premultiplied alpha, so use from_rgba_unmultiplied
        // values on both sides of every assertion.
        let color = Color32::from_rgba_unmultiplied(18, 21, 30, 255);
        assert_eq!(with_alpha(color, 255), color);
        assert_eq!(
            with_alpha(color, 128),
            Color32::from_rgba_unmultiplied(18, 21, 30, 128)
        );
        assert_eq!(with_alpha(color, 128).a(), 128);
        assert_eq!(with_alpha(egui::Color32::TRANSPARENT, 64).a(), 64);
        assert_eq!(with_alpha(color, 0), Color32::from_rgba_unmultiplied(18, 21, 30, 0));
    }

    #[test]
    fn clamp_window_pos_preserves_in_range_positions() {
        let screen = Rect::from_min_max(Pos2::ZERO, Pos2::new(1920.0, 1080.0));
        assert_eq!(clamp_window_pos([400.0, 300.0], screen), Pos2::new(400.0, 300.0));
        assert_eq!(clamp_window_pos([1840.0, 1040.0], screen), Pos2::new(1840.0, 1040.0));
        let offset = Rect::from_min_max(Pos2::new(1920.0, 0.0), Pos2::new(3840.0, 1080.0));
        assert_eq!(clamp_window_pos([0.0, -10.0], offset), Pos2::new(1920.0, 0.0));
    }
}
