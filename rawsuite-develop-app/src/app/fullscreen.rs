use super::icons::Icons;
use super::*;
use rawsuite_develop_core::{
    FullscreenControlButton, FullscreenControlsShape, FullscreenPanelGeometry,
};

impl RawSuiteDevelopApp {
    pub(super) fn render_fullscreen_overlays(&mut self, ctx: &egui::Context) {
        let screen = ctx.content_rect();
        let key = fullscreen_screen_key(self.in_lan_share_pass, screen);
        let layout_switched = self.sync_fullscreen_layout_for_screen(&key);
        self.render_fullscreen_controls(ctx, layout_switched);
        self.render_fullscreen_panels(ctx, layout_switched);
        self.ui_state
            .fullscreen_panels_by_screen
            .insert(key, self.ui_state.fullscreen_panels.clone());
    }

    fn sync_fullscreen_layout_for_screen(&mut self, key: &str) -> bool {
        if self.active_fullscreen_screen_key.as_deref() == Some(key) {
            return false;
        }
        if let Some(prev_key) = self.active_fullscreen_screen_key.take() {
            self.ui_state
                .fullscreen_panels_by_screen
                .insert(prev_key, self.ui_state.fullscreen_panels.clone());
        }
        if let Some(saved) = self.ui_state.fullscreen_panels_by_screen.get(key).cloned() {
            self.ui_state.fullscreen_panels = saved;
        }
        self.active_fullscreen_screen_key = Some(key.to_string());
        true
    }

    fn render_fullscreen_controls(&mut self, ctx: &egui::Context, layout_switched: bool) {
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
        let controls_id = egui::Id::unique("develop_fullscreen_controls");
        let active_name = self
            .selected_idx
            .and_then(|idx| self.filmstrip.get(idx))
            .map(|item| item.filename.clone())
            .unwrap_or_else(|| "No image selected".to_string());
        let title = if self.ui_state.fullscreen_panels.controls_collapsed {
            "Controls".to_string()
        } else {
            format!("Controls — {active_name}")
        };
        let mut window = egui::Window::new(title)
            .id(controls_id)
            .frame(fullscreen_window_frame(ctx, opacity))
            .max_width((screen.width() - 20.0).max(280.0))
            .default_open(!self.ui_state.fullscreen_panels.controls_collapsed)
            .collapsible(true)
            .movable(true)
            .resizable(false)
            .auto_sized();
        window = if layout_switched {
            window.current_pos(init_pos)
        } else {
            window.default_pos(init_pos)
        };
        if let Some(ir) = window.show(ctx, |ui| {
                let visuals = ui.visuals_mut();
                visuals.window_fill = with_alpha(visuals.window_fill, overlay_alpha);
                visuals.panel_fill = with_alpha(visuals.panel_fill, overlay_alpha);
                visuals.faint_bg_color = with_alpha(visuals.faint_bg_color, overlay_alpha);
                visuals.extreme_bg_color = with_alpha(visuals.extreme_bg_color, overlay_alpha);
                let buttons = self.settings.fullscreen_controls.buttons.clone();
                let shape = self.settings.fullscreen_controls.shape;
                match shape {
                    FullscreenControlsShape::Horizontal => {
                        ui.horizontal_wrapped(|ui| {
                            if let Some(icon_tex) = &self.splash_logo {
                                ui.add(
                                    egui::Image::new((icon_tex.id(), Vec2::splat(48.0)))
                                        .corner_radius(CornerRadius::same(8)),
                                )
                                .on_hover_text("RawSuite: Develop");
                            }
                            for btn in buttons {
                                self.render_fullscreen_control_button(ctx, ui, btn);
                            }
                        });
                    }
                    FullscreenControlsShape::Circular => {
                        let btn_size = 40.0;
                        let count = buttons.len();
                        let radius = if count <= 6 {
                            64.0
                        } else {
                            (64.0 + (count as f32 - 6.0) * 5.0).min(132.0)
                        };
                        let diameter = (radius + btn_size * 0.5 + 8.0) * 2.0;
                        let (ring_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(diameter), egui::Sense::hover());
                        let center = ring_rect.center();
                        if let Some(icon_tex) = &self.splash_logo {
                            let logo_rect = Rect::from_center_size(center, Vec2::splat(48.0));
                            ui.put(
                                logo_rect,
                                egui::Image::new((icon_tex.id(), Vec2::splat(48.0)))
                                    .corner_radius(CornerRadius::same(8)),
                            )
                            .on_hover_text("RawSuite: Develop");
                        }
                        for (btn, offset) in buttons
                            .into_iter()
                            .zip(compute_circular_button_positions(count, radius))
                        {
                            let slot = Rect::from_center_size(
                                center + Vec2::new(offset[0], offset[1]),
                                Vec2::splat(btn_size),
                            );
                            let mut child = ui.new_child(
                                egui::UiBuilder::new()
                                    .max_rect(slot)
                                    .layout(egui::Layout::centered_and_justified(
                                        egui::Direction::LeftToRight,
                                    )),
                            );
                            self.render_fullscreen_control_button(ctx, &mut child, btn);
                        }
                    }
                }
            })
        {
            let rect = ir.response.rect;
            let new_pos = [rect.min.x, rect.min.y];
            if self.ui_state.fullscreen_panels.controls_pos != Some(new_pos) {
                self.ui_state.fullscreen_panels.controls_pos = Some(new_pos);
                self.ui_state_dirty = true;
            }
            let was_collapsed = self.ui_state.fullscreen_panels.controls_collapsed;
            let new_collapsed = ir.inner.is_none();
            if self.ui_state.fullscreen_panels.controls_collapsed != new_collapsed {
                self.ui_state.fullscreen_panels.controls_collapsed = new_collapsed;
                self.ui_state_dirty = true;
            }
            if new_collapsed {
                // Re-open Controls by clicking anywhere on the collapsed title bar,
                // not just the collapse arrow — only if it was already collapsed at
                // the start of the frame so collapsing with animation_time=0 doesn't
                // immediately re-open on the same click.
                if was_collapsed && collapsed_title_bar_clicked(ctx, rect, ir.response.dragged()) {
                    expand_collapsed_window(ctx, controls_id);
                    self.ui_state.fullscreen_panels.controls_collapsed = false;
                    self.ui_state_dirty = true;
                }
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
                                    ui.label(RichText::new(active_name.as_str()).size(13.0).strong());
                                });
                            });
                    });
            }
        }
    }

    fn render_fullscreen_control_button(
        &mut self,
        ctx: &egui::Context,
        ui: &mut egui::Ui,
        btn: FullscreenControlButton,
    ) {
        let selected_idx = self.selected_idx;
        let current_path = selected_idx
            .and_then(|idx| self.filmstrip.get(idx))
            .map(|item| item.path.clone())
            .or_else(|| self.loaded.as_ref().map(|l| l.path.clone()));
        match btn {
            FullscreenControlButton::Prev => {
                let tip = self
                    .settings
                    .shortcuts
                    .tooltip("Previous", rawsuite_develop_core::ShortcutAction::PrevImage);
                if icon_button(
                    ui,
                    &self.icons,
                    "arrow_left",
                    &tip,
                    selected_idx.is_some_and(|idx| idx > 0),
                )
                .clicked()
                {
                    self.step_selection(-1);
                }
            }
            FullscreenControlButton::Next => {
                let tip = self
                    .settings
                    .shortcuts
                    .tooltip("Next", rawsuite_develop_core::ShortcutAction::NextImage);
                if icon_button(
                    ui,
                    &self.icons,
                    "arrow_right",
                    &tip,
                    selected_idx.is_some_and(|idx| idx + 1 < self.filmstrip.len()),
                )
                .clicked()
                {
                    self.step_selection(1);
                }
            }
            FullscreenControlButton::OpenInPick => {
                if icon_button(
                    ui,
                    &self.icons,
                    "external_link",
                    "Open in RawSuite: Pick",
                    current_path.is_some(),
                )
                .clicked()
                    && let Some(path) = current_path
                {
                    self.open_in_rawsuite_pick(&path);
                }
            }
            FullscreenControlButton::Compare => {
                let mode_label = match self.ui_state.view_mode {
                    ViewMode::Develop => "Develop",
                    ViewMode::SplitCompare => "Before / After",
                };
                let tip = self.settings.shortcuts.tooltip(
                    &format!("Toggle {mode_label}"),
                    rawsuite_develop_core::ShortcutAction::ToggleCompare,
                );
                if icon_button(
                    ui,
                    &self.icons,
                    "compare",
                    &tip,
                    true,
                )
                .clicked()
                {
                    self.ui_state.view_mode = match self.ui_state.view_mode {
                        ViewMode::Develop => ViewMode::SplitCompare,
                        ViewMode::SplitCompare => ViewMode::Develop,
                    };
                    self.ui_state_dirty = true;
                    if let Some(loaded) = &mut self.loaded {
                        loaded.dirty_gpu = true;
                    }
                }
            }
            FullscreenControlButton::Crop => {
                let crop_tip = self.settings.shortcuts.tooltip(
                    if self.crop_mode { "Finish Crop" } else { "Crop" },
                    rawsuite_develop_core::ShortcutAction::ToggleCrop,
                );
                if icon_button(ui, &self.icons, "crop", &crop_tip, true).clicked() {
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
            }
            FullscreenControlButton::Undo => {
                let tip = self
                    .settings
                    .shortcuts
                    .tooltip("Undo", rawsuite_develop_core::ShortcutAction::Undo);
                if icon_button(
                    ui,
                    &self.icons,
                    "undo",
                    &tip,
                    self.history.can_undo(),
                )
                .clicked()
                {
                    self.undo();
                }
            }
            FullscreenControlButton::Redo => {
                let tip = self
                    .settings
                    .shortcuts
                    .tooltip("Redo", rawsuite_develop_core::ShortcutAction::Redo);
                if icon_button(
                    ui,
                    &self.icons,
                    "redo",
                    &tip,
                    self.history.can_redo(),
                )
                .clicked()
                {
                    self.redo();
                }
            }
            FullscreenControlButton::Filmstrip => {
                let tip = self.settings.shortcuts.tooltip(
                    "Filmstrip",
                    rawsuite_develop_core::ShortcutAction::ToggleFilmstrip,
                );
                let toggled = panel_icon_button(
                    ui,
                    &self.icons,
                    "filmstrip",
                    &tip,
                    &mut self.ui_state.fullscreen_panels.filmstrip.open,
                );
                if toggled {
                    if self.ui_state.fullscreen_panels.filmstrip.open {
                        self.scroll_filmstrip_to_selected = true;
                    }
                    self.ui_state_dirty = true;
                }
            }
            FullscreenControlButton::Folders => {
                let tip = self.settings.shortcuts.tooltip(
                    "Folders",
                    rawsuite_develop_core::ShortcutAction::ToggleFolders,
                );
                if panel_icon_button(
                    ui,
                    &self.icons,
                    "folder",
                    &tip,
                    &mut self.ui_state.fullscreen_panels.folders.open,
                ) {
                    self.ui_state_dirty = true;
                }
            }
            FullscreenControlButton::Inspector => {
                let tip = self.settings.shortcuts.tooltip(
                    "Develop",
                    rawsuite_develop_core::ShortcutAction::ToggleInspector,
                );
                if panel_icon_button(
                    ui,
                    &self.icons,
                    "sliders",
                    &tip,
                    &mut self.ui_state.fullscreen_panels.inspector.open,
                ) {
                    self.ui_state_dirty = true;
                }
            }
            FullscreenControlButton::Workspaces => {
                let tip = self.settings.shortcuts.tooltip(
                    "Workspaces",
                    rawsuite_develop_core::ShortcutAction::ToggleTabs,
                );
                if panel_icon_button(
                    ui,
                    &self.icons,
                    "layers",
                    &tip,
                    &mut self.ui_state.fullscreen_panels.tabs.open,
                ) {
                    self.ui_state_dirty = true;
                }
            }
            FullscreenControlButton::Exit => {
                if icon_button(ui, &self.icons, "x", "Exit [Esc]", true).clicked() {
                    self.set_fullscreen(ctx, false);
                }
            }
            FullscreenControlButton::FitToScreen => {
                if panel_icon_button(
                    ui,
                    &self.icons,
                    "fit_to_screen",
                    "Fit to Screen",
                    &mut self.ui_state.fit_to_screen,
                ) {
                    self.pan = Vec2::ZERO;
                    self.ui_state_dirty = true;
                }
            }
            FullscreenControlButton::Zoom100 => {
                let mut is_100 =
                    !self.ui_state.fit_to_screen && (self.ui_state.zoom - 1.0).abs() < 0.01;
                let tip = self
                    .settings
                    .shortcuts
                    .tooltip("1:1 (100%)", rawsuite_develop_core::ShortcutAction::ToggleZoom);
                if panel_icon_button(ui, &self.icons, "loupe", &tip, &mut is_100) {
                    self.ui_state.fit_to_screen = false;
                    self.ui_state.zoom = 1.0;
                    self.pan = Vec2::ZERO;
                    self.ui_state_dirty = true;
                }
            }
            FullscreenControlButton::Clipping => {
                let tip = self.settings.shortcuts.tooltip(
                    "Highlight / Shadow Clipping",
                    rawsuite_develop_core::ShortcutAction::ToggleClipping,
                );
                if panel_icon_button(
                    ui,
                    &self.icons,
                    "warning",
                    &tip,
                    &mut self.ui_state.clipping_overlay,
                ) {
                    self.ui_state_dirty = true;
                    if let Some(loaded) = &mut self.loaded {
                        loaded.dirty_gpu = true;
                    }
                }
            }
            FullscreenControlButton::FocusPeaking => {
                let tip = self.settings.shortcuts.tooltip(
                    "Focus Peaking",
                    rawsuite_develop_core::ShortcutAction::ToggleFocusPeaking,
                );
                if panel_icon_button(
                    ui,
                    &self.icons,
                    "focus_peak",
                    &tip,
                    &mut self.ui_state.focus_peaking,
                ) {
                    self.ui_state_dirty = true;
                    if let Some(loaded) = &mut self.loaded {
                        loaded.dirty_gpu = true;
                    }
                }
            }
            FullscreenControlButton::FocusPoint => {
                let tip = self.settings.shortcuts.tooltip(
                    "Camera AF Focus Point",
                    rawsuite_develop_core::ShortcutAction::ToggleFocusPoint,
                );
                if panel_icon_button(
                    ui,
                    &self.icons,
                    "target",
                    &tip,
                    &mut self.ui_state.show_focus_point,
                ) {
                    self.ui_state_dirty = true;
                }
            }
            FullscreenControlButton::Export => {
                let tip = self
                    .settings
                    .shortcuts
                    .tooltip("Export", rawsuite_develop_core::ShortcutAction::Export);
                if icon_button(
                    ui,
                    &self.icons,
                    "export",
                    &tip,
                    current_path.is_some(),
                )
                .clicked()
                {
                    self.show_export_modal = true;
                }
            }
            FullscreenControlButton::SaveSidecar => {
                if icon_button(
                    ui,
                    &self.icons,
                    "floppy",
                    "Save Sidecar",
                    current_path.is_some(),
                )
                .clicked()
                {
                    self.save_current_sidecars();
                }
            }
            FullscreenControlButton::Delete => {
                if icon_button(
                    ui,
                    &self.icons,
                    "trash",
                    "Move to Trash [Del]",
                    current_path.is_some(),
                )
                .clicked()
                    && let Some(path) = current_path
                {
                    self.request_trash_file(path);
                }
            }
            FullscreenControlButton::Settings => {
                if panel_icon_button(
                    ui,
                    &self.icons,
                    "settings",
                    "Settings",
                    &mut self.show_settings_modal,
                ) {
                    self.ui_state_dirty = true;
                }
            }
        }
    }

    fn render_fullscreen_panels(&mut self, ctx: &egui::Context, layout_switched: bool) {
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
            layout_switched,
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
            layout_switched,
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
            layout_switched,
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
            layout_switched,
            |ui| self.render_tab_strip(ui),
        );
        self.ui_state.fullscreen_panels.tabs = tabs_geo;

        if folders_changed || inspector_changed || filmstrip_changed || tabs_changed {
            self.ui_state_dirty = true;
        }
    }
}

fn fullscreen_screen_key(is_remote: bool, screen: Rect) -> String {
    let prefix = if is_remote { "remote" } else { "desktop" };
    let w = screen.width().round().max(1.0) as u32;
    let h = screen.height().round().max(1.0) as u32;
    format!("{prefix}-{w}x{h}")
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
    layout_switched: bool,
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
    let window_id = egui::Id::unique(spec.id);
    let mut window = egui::Window::new(spec.title)
        .id(window_id)
        .frame(fullscreen_window_frame(ctx, opacity))
        .default_size(init_size)
        .default_open(!state.collapsed)
        .resizable(true)
        .movable(true)
        .open(&mut open);
    window = if layout_switched {
        window.current_pos(init_pos)
    } else {
        window.default_pos(init_pos)
    };
    if let Some(ir) = window.show(ctx, |ui| {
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
        let was_collapsed = state.collapsed;
        let new_collapsed = ir.inner.is_none();
        if state.collapsed != new_collapsed {
            state.collapsed = new_collapsed;
            changed = true;
        }
        if was_collapsed
            && new_collapsed
            && collapsed_title_bar_clicked(ctx, rect, ir.response.dragged())
        {
            // Re-open the panel by clicking anywhere on the collapsed title bar,
            // not just the collapse arrow — only if it was already collapsed at
            // the start of the frame so collapsing with animation_time=0 doesn't
            // immediately re-open on the same click.
            expand_collapsed_window(ctx, window_id);
            state.collapsed = false;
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

fn compute_circular_button_positions(count: usize, radius: f32) -> Vec<[f32; 2]> {
    if count == 0 {
        return Vec::new();
    }
    let start_angle = -std::f32::consts::FRAC_PI_2;
    let step = std::f32::consts::TAU / count as f32;
    (0..count)
        .map(|i| {
            let angle = start_angle + step * i as f32;
            [angle.cos() * radius, angle.sin() * radius]
        })
        .collect()
}

fn collapsed_title_bar_clicked(ctx: &egui::Context, rect: Rect, dragged: bool) -> bool {
    if dragged {
        return false;
    }
    ctx.input(|i| {
        i.pointer.primary_clicked()
            && i.pointer
                .interact_pos()
                .is_some_and(|pos| rect.contains(pos))
    })
}

fn expand_collapsed_window(ctx: &egui::Context, window_id: egui::Id) {
    if let Some(mut cs) = egui::containers::collapsing_header::CollapsingState::load(
        ctx,
        window_id.with("collapsing"),
    ) {
        cs.set_open(true);
        cs.store(ctx);
    }
}

fn icon_button(
    ui: &mut egui::Ui,
    icons: &Icons,
    icon: &str,
    tooltip: &str,
    enabled: bool,
) -> egui::Response {
    let tint = if enabled {
        Color32::WHITE
    } else {
        Color32::from_rgb(100, 116, 139)
    };
    let fill = if enabled {
        Color32::from_rgb(30, 41, 59)
    } else {
        Color32::from_rgb(45, 58, 82)
    };
    let mut resp = ui.add_enabled(
        enabled,
        egui::Button::new(icons.image(icon, 22.0, tint))
            .fill(fill)
            .corner_radius(CornerRadius::same(10))
            .min_size(Vec2::new(40.0, 40.0)),
    );
    if enabled {
        resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    resp.on_hover_text(tooltip)
}

fn panel_icon_button(
    ui: &mut egui::Ui,
    icons: &Icons,
    icon: &str,
    tooltip: &str,
    open: &mut bool,
) -> bool {
    let tint = if *open {
        Color32::WHITE
    } else {
        Color32::from_rgb(226, 232, 240)
    };
    let fill = if *open {
        Color32::from_rgb(71, 85, 105)
    } else {
        Color32::from_rgb(30, 41, 59)
    };
    let mut resp = ui.add(
        egui::Button::new(icons.image(icon, 22.0, tint))
            .selected(*open)
            .fill(fill)
            .corner_radius(CornerRadius::same(10))
            .min_size(Vec2::new(40.0, 40.0)),
    );
    resp = resp.on_hover_text(tooltip);
    if resp.clicked() {
        *open = !*open;
        true
    } else {
        false
    }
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
                false,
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

    #[test]
    fn compute_circular_button_positions_distributes_evenly_on_ring() {
        assert!(compute_circular_button_positions(0, 80.0).is_empty());
        let positions = compute_circular_button_positions(4, 100.0);
        assert_eq!(positions.len(), 4);
        // First button at 12 o'clock (0, -100)
        assert!(positions[0][0].abs() < 1e-4);
        assert!((positions[0][1] + 100.0).abs() < 1e-4);
        // All points lie on radius 100
        for p in positions {
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((r - 100.0).abs() < 1e-3);
        }
    }
}
