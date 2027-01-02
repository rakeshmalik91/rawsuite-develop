use super::*;

struct MaskOverlayPaint {
    draw_rect: Rect,
    clip_rect: Rect,
    crop: CropParams,
}

impl RawSuiteDevelopApp {
    pub(super) fn render_viewport(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(avail, Sense::click_and_drag());

        if self.is_folder_scanning || self.is_loading {
            ui.ctx().request_repaint_after(Duration::from_millis(33));
            let card_rect = Rect::from_center_size(avail.center(), Vec2::new(340.0, 92.0));
            ui.painter().rect(
                card_rect,
                CornerRadius::same(10),
                Color32::from_rgba_unmultiplied(24, 27, 34, 235),
                Stroke::new(1.0, Color32::from_rgb(56, 62, 74)),
                egui::StrokeKind::Inside,
            );

            let (title, subtitle) = if self.is_folder_scanning {
                (
                    "Scanning folder & reading sidecars...".to_string(),
                    self.scanning_folder_name
                        .clone()
                        .unwrap_or_else(|| "Loading image list".to_string()),
                )
            } else {
                let active = self.selected_idx.and_then(|i| self.filmstrip.get(i));
                let active_name = active
                    .map(|it| it.filename.clone())
                    .unwrap_or_else(|| "image".to_string());
                let is_raw = active.is_some_and(|it| is_raw_extension(&it.path));
                let title = if is_raw {
                    "Decoding & demosaicing RAW..."
                } else {
                    "Decoding image..."
                };
                (title.to_string(), active_name)
            };

            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(card_rect.shrink(14.0)));
            child.centered_and_justified(|ui| {
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new().size(22.0));
                    ui.add_space(10.0);
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new(title)
                                .size(13.5)
                                .strong()
                                .color(Color32::WHITE),
                        );
                        ui.label(
                            RichText::new(subtitle)
                                .size(11.5)
                                .color(Color32::from_rgb(160, 170, 185)),
                        );
                    });
                });
            });
            return;
        }

        let Some((proxy_w, proxy_h, source_w, source_h, tex_id, before_tex_id, focus_point)) =
            self.loaded.as_ref().map(|loaded| {
                (
                    loaded.proxy_w,
                    loaded.proxy_h,
                    loaded.raw.width,
                    loaded.raw.height,
                    loaded.egui_tex_id,
                    loaded.egui_before_tex_id,
                    loaded.raw.metadata.focus_point,
                )
            })
        else {
            self.ai_view_region = None;
            ui.painter().text(
                avail.center() - Vec2::new(0.0, 14.0),
                egui::Align2::CENTER_CENTER,
                "Open a RAW / image file or folder to start",
                egui::FontId::proportional(16.0),
                Color32::from_gray(180),
            );
            return;
        };

        let Some(tex_id) = tex_id else {
            self.ai_view_region = None;
            ui.painter().text(
                avail.center(),
                egui::Align2::CENTER_CENTER,
                "wgpu renderer unavailable",
                egui::FontId::proportional(16.0),
                Color32::LIGHT_RED,
            );
            return;
        };

        let (disp_w, disp_h) = if !self.crop_mode {
            if let Some(r) = &self.doc.crop.region {
                (
                    ((proxy_w as f32) * r.width.max(0.01)).round().max(1.0) as u32,
                    ((proxy_h as f32) * r.height.max(0.01)).round().max(1.0) as u32,
                )
            } else {
                (proxy_w, proxy_h)
            }
        } else {
            (proxy_w, proxy_h)
        };

        if self.crop_fit_pending {
            let (fit_width, fit_height) = if self.crop_mode {
                let region = self.doc.crop.region.clone().unwrap_or_default();
                (
                    (proxy_w as f32 * region.width).round().max(1.0) as u32,
                    (proxy_h as f32 * region.height).round().max(1.0) as u32,
                )
            } else {
                (disp_w, disp_h)
            };
            let fit_zoom = compute_fit_zoom(avail.size(), fit_width, fit_height) * 0.9;
            self.ui_state.zoom =
                source_zoom_from_proxy_zoom(fit_zoom, source_w, source_h, proxy_w, proxy_h);
            self.ui_state.fit_to_screen = false;
            self.pan = Vec2::ZERO;
            self.crop_fit_pending = false;
            self.ui_state_dirty = true;
        }

        let pinch = ui
            .input(|i| i.multi_touch())
            .filter(|touch| response.hovered() && avail.contains(touch.center_pos));
        let is_pinching = pinch.is_some();
        let is_middle_panning = response.dragged_by(egui::PointerButton::Middle);
        let mask_painting = self.mask_paint_mode && !self.crop_mode;
        let mask_segmenting = self.mask_segment_mode && !self.crop_mode;
        if is_middle_panning {
            self.pan += response.drag_delta();
        }

        // Zoom & Pan interactions
        if !is_pinching && !mask_segmenting && response.double_clicked() {
            self.ui_state.fit_to_screen = !self.ui_state.fit_to_screen;
            if !self.ui_state.fit_to_screen {
                self.ui_state.zoom = 1.0;
            }
            self.pan = Vec2::ZERO;
            self.ui_state_dirty = true;
        }

        if !is_pinching && response.hovered() {
            let (scroll_y, scroll_x, ctrl_or_cmd, zoom_delta) = ui.input(|i| {
                (
                    i.smooth_scroll_delta.y,
                    i.smooth_scroll_delta.x,
                    i.modifiers.ctrl || i.modifiers.command,
                    i.zoom_delta(),
                )
            });
            if mask_painting
                && ctrl_or_cmd
                && (scroll_y.abs() > 0.1 || (zoom_delta - 1.0).abs() > 1e-3)
            {
                if apply_brush_radius_scroll(&mut self.mask_brush_radius, scroll_y, zoom_delta) {
                    self.mask_overlay_key = None;
                }
            } else if scroll_y.abs() > 0.1 {
                let display_zoom = if self.ui_state.fit_to_screen {
                    compute_fit_zoom(avail.size(), disp_w, disp_h)
                } else {
                    proxy_zoom_from_source_zoom(
                        self.ui_state.zoom,
                        source_w,
                        source_h,
                        proxy_w,
                        proxy_h,
                    )
                };
                let factor = (1.0 + scroll_y * 0.0025).clamp(0.5, 2.0);
                self.ui_state.zoom = source_zoom_from_proxy_zoom(
                    (display_zoom * factor).clamp(0.05, 8.0),
                    source_w,
                    source_h,
                    proxy_w,
                    proxy_h,
                );
                self.ui_state.fit_to_screen = false;
                self.ui_state_dirty = true;
            } else if self.ui_state.swipe_navigation_enabled
                && self.ui_state.fit_to_screen
                && scroll_x.abs() > 28.0
                && self.last_wheel_swipe_at.elapsed() > Duration::from_millis(220)
            {
                self.step_selection(if scroll_x < 0.0 { 1 } else { -1 });
                self.last_wheel_swipe_at = Instant::now();
            }
        }

        if let Some(touch) = &pinch {
            let fit_zoom = compute_fit_zoom(avail.size(), disp_w, disp_h);
            let mut zoom = if self.ui_state.fit_to_screen {
                fit_zoom
            } else {
                proxy_zoom_from_source_zoom(
                    self.ui_state.zoom,
                    source_w,
                    source_h,
                    proxy_w,
                    proxy_h,
                )
            };
            let mut pan = self.pan;
            if apply_zoom_at_anchor(
                &mut zoom,
                &mut pan,
                touch.center_pos - avail.center(),
                touch.zoom_delta,
                0.05,
                8.0,
            ) {
                self.ui_state.zoom =
                    source_zoom_from_proxy_zoom(zoom, source_w, source_h, proxy_w, proxy_h);
                self.ui_state.fit_to_screen = false;
                self.pan = pan;
                self.ui_state_dirty = true;
            }
        }

        let gradient_handle_active = self.gradient_drag.is_some()
            || (!self.crop_mode
                && !self.cage_transform_mode
                && !self.straighten_mode
                && !mask_painting
                && !mask_segmenting
                && ui
                    .input(|i| i.pointer.press_origin().or_else(|| i.pointer.hover_pos()))
                    .is_some_and(|p| {
                        self.is_near_gradient_handle(
                            p,
                            avail,
                            (disp_w, disp_h),
                            (proxy_w, proxy_h),
                            (source_w, source_h),
                        )
                    }));
        if is_middle_panning
            || is_pinching
            || mask_painting
            || mask_segmenting
            || self.straighten_mode
            || self.cage_transform_mode
            || gradient_handle_active
        {
            self.dragging_split = false;
        } else if !self.crop_mode {
            let split_x = avail.left() + avail.width() * self.ui_state.split_pos;
            let split_y = avail.center().y;
            let pointer_pos = response
                .hover_pos()
                .or_else(|| response.interact_pointer_pos());
            let near_split = self.ui_state.view_mode == ViewMode::SplitCompare
                && pointer_pos.is_some_and(|p| is_near_compare_split(p, split_x, split_y));
            let press_near_split = self.ui_state.view_mode == ViewMode::SplitCompare
                && ui
                    .input(|i| i.pointer.press_origin())
                    .filter(|p| avail.contains(*p))
                    .or(pointer_pos)
                    .is_some_and(|p| is_near_compare_split(p, split_x, split_y));
            if near_split || self.dragging_split {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
            let primary_down = ui.input(|i| i.pointer.primary_down());
            let primary_pressed =
                ui.input(|i| i.pointer.button_pressed(egui::PointerButton::Primary));
            if self.ui_state.view_mode == ViewMode::SplitCompare
                && ((primary_pressed && response.hovered() && press_near_split)
                    || (response.drag_started_by(egui::PointerButton::Primary)
                        && press_near_split))
            {
                self.dragging_split = true;
                self.swipe_accum_x = 0.0;
                self.swipe_triggered = false;
            } else if response.drag_started_by(egui::PointerButton::Primary) {
                self.dragging_split = false;
                self.swipe_accum_x = 0.0;
                self.swipe_triggered = false;
            }
            if self.dragging_split
                && self.ui_state.view_mode == ViewMode::SplitCompare
                && primary_down
            {
                if let Some(pos) = response
                    .interact_pointer_pos()
                    .or_else(|| ui.input(|i| i.pointer.latest_pos()))
                {
                    self.ui_state.split_pos =
                        ((pos.x - avail.left()) / avail.width().max(1.0)).clamp(0.02, 0.98);
                    self.ui_state_dirty = true;
                }
            } else if response.dragged_by(egui::PointerButton::Primary) {
                if self.ui_state.fit_to_screen && self.ui_state.swipe_navigation_enabled {
                    self.swipe_accum_x += response.drag_delta().x;
                    if !self.swipe_triggered && self.swipe_accum_x.abs() >= 60.0 {
                        self.step_selection(if self.swipe_accum_x < 0.0 { 1 } else { -1 });
                        self.swipe_triggered = true;
                    }
                } else {
                    self.pan += response.drag_delta();
                }
            }
            if response.drag_stopped() || !primary_down {
                self.dragging_split = false;
                if response.drag_stopped() {
                    self.swipe_accum_x = 0.0;
                    self.swipe_triggered = false;
                }
            }
        } else {
            self.dragging_split = false;
        }

        let effective_zoom = if self.ui_state.fit_to_screen {
            compute_fit_zoom(avail.size(), disp_w, disp_h)
        } else {
            proxy_zoom_from_source_zoom(self.ui_state.zoom, source_w, source_h, proxy_w, proxy_h)
        };
        if !self.ui_state.fit_to_screen && effective_zoom > 1.0 {
            self.request_full_resolution_proxy();
        }

        let img_size = Vec2::new(
            disp_w as f32 * effective_zoom,
            disp_h as f32 * effective_zoom,
        );
        let center = avail.center() + self.pan;
        let img_rect = Rect::from_center_size(center, img_size);
        self.ai_view_region = viewport_ai_preview_region(
            avail,
            img_rect,
            proxy_w,
            proxy_h,
            if self.crop_mode {
                None
            } else {
                self.doc.crop.region.as_ref()
            },
            &self.doc.crop,
        );
        let split_x = avail.left() + avail.width() * self.ui_state.split_pos;
        let after_clip_rect = if self.ui_state.view_mode == ViewMode::SplitCompare {
            Rect::from_min_max(Pos2::new(split_x, avail.top()), avail.max)
        } else {
            avail
        };
        if mask_painting && !is_middle_panning && !is_pinching {
            self.handle_mask_paint_input(
                ui,
                &response,
                img_rect,
                after_clip_rect,
                proxy_w,
                proxy_h,
            );
        }
        if self.focus_point_pick_active && !is_middle_panning && !is_pinching {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            if response.clicked()
                && let Some(pos) = response.interact_pointer_pos()
                && img_rect.width() > 1.0
                && img_rect.height() > 1.0
                && img_rect.contains(pos)
            {
                let out_u = ((pos.x - img_rect.left()) / img_rect.width()).clamp(0.0, 1.0);
                let out_v = ((pos.y - img_rect.top()) / img_rect.height()).clamp(0.0, 1.0);
                let [src_u, src_v] = output_uv_to_source_uv(
                    [out_u, out_v],
                    proxy_w.max(1),
                    proxy_h.max(1),
                    &self.doc.crop,
                );
                if let Some(depth) = self.sample_depth_at_uv([src_u, src_v]) {
                    if let Some(lidx) = self.doc.layers.iter().position(|l| {
                        Some(l.id) == self.selected_layer_id
                            && matches!(l.kind, EditLayerKind::AiLensBlur(_))
                    }).or_else(|| {
                        self.doc
                            .layers
                            .iter()
                            .position(|l| matches!(l.kind, EditLayerKind::AiLensBlur(_)))
                    }) {
                        if let EditLayerKind::AiLensBlur(lb) = &mut self.doc.layers[lidx].kind {
                            lb.focal_depth = depth;
                            lb.focus_point = Some([src_u, src_v]);
                        }
                        if let Some(loaded) = &mut self.loaded {
                            loaded.dirty_gpu = true;
                        }
                        self.mark_dirty_and_push_history_labeled(
                            None,
                            Some("Set AI Lens Blur Focus Point"),
                        );
                    }
                    self.focus_point_pick_active = false;
                    self.show_toast(
                        format!("Focus depth set to {:.0}%", depth * 100.0),
                        false,
                    );
                } else {
                    self.show_toast("Depth map not ready yet — click Recompute Depth", true);
                }
            }
        }
        if mask_segmenting && !is_middle_panning && !is_pinching {
            self.handle_mask_segment_input(
                ui,
                &response,
                img_rect,
                after_clip_rect,
                proxy_w,
                proxy_h,
            );
        }
        let before_img_rect = if self.ui_state.view_mode == ViewMode::SplitCompare
            && !self.ui_state.compare_match_crop
        {
            let scale = (img_rect.width() / proxy_w.max(1) as f32)
                .min(img_rect.height() / proxy_h.max(1) as f32);
            Rect::from_center_size(
                center,
                Vec2::new(proxy_w as f32 * scale, proxy_h as f32 * scale),
            )
        } else {
            img_rect
        };

        let painter = ui.painter_at(avail);

        match self.ui_state.view_mode {
            ViewMode::Develop => {
                painter.image(
                    tex_id,
                    img_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            ViewMode::SplitCompare => {
                let split_x = avail.left() + avail.width() * self.ui_state.split_pos;
                if let Some(before_id) = before_tex_id {
                    let left_clip = Rect::from_min_max(avail.min, Pos2::new(split_x, avail.max.y));
                    ui.painter().with_clip_rect(left_clip).image(
                        before_id,
                        before_img_rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }
                let right_clip = Rect::from_min_max(Pos2::new(split_x, avail.min.y), avail.max);
                ui.painter().with_clip_rect(right_clip).image(
                    tex_id,
                    img_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );

                let handle_center = Pos2::new(split_x, avail.center().y);
                let split_active = self.dragging_split
                    || response
                        .hover_pos()
                        .is_some_and(|p| is_near_compare_split(p, split_x, handle_center.y));
                let line_width = if split_active { 3.0 } else { 2.0 };
                let line_alpha = if split_active { 250 } else { 220 };
                painter.line_segment(
                    [
                        Pos2::new(split_x, avail.top()),
                        Pos2::new(split_x, avail.bottom()),
                    ],
                    Stroke::new(
                        line_width,
                        Color32::from_rgba_unmultiplied(240, 244, 252, line_alpha),
                    ),
                );
                let handle_radius = if split_active { 15.0 } else { 14.0 };
                painter.circle_filled(
                    handle_center,
                    handle_radius,
                    Color32::from_rgba_unmultiplied(25, 32, 46, 235),
                );
                painter.circle_stroke(
                    handle_center,
                    handle_radius,
                    Stroke::new(
                        if split_active { 2.0 } else { 1.5 },
                        Color32::from_rgb(225, 234, 248),
                    ),
                );
                painter.text(
                    handle_center,
                    egui::Align2::CENTER_CENTER,
                    "⇔",
                    egui::FontId::proportional(13.0),
                    Color32::WHITE,
                );
                painter.text(
                    Pos2::new(avail.left() + 12.0, avail.top() + 12.0),
                    egui::Align2::LEFT_TOP,
                    "BEFORE",
                    egui::FontId::proportional(12.0),
                    Color32::WHITE,
                );
                painter.text(
                    Pos2::new(avail.right() - 12.0, avail.top() + 12.0),
                    egui::Align2::RIGHT_TOP,
                    "AFTER",
                    egui::FontId::proportional(12.0),
                    Color32::WHITE,
                );
                self.render_compare_left_layers_dropdown(ui, avail);
            }
        }

        if self.mask_overlay_visible {
            let display_crop = if self.crop_mode {
                CropParams {
                    region: None,
                    ..self.doc.crop.clone()
                }
            } else {
                self.doc.crop.clone()
            };
            let split = self.ui_state.view_mode == ViewMode::SplitCompare;
            if split {
                let match_crop = self.ui_state.compare_match_crop;
                let left_rect = if match_crop { img_rect } else { before_img_rect };
                let left_crop = if match_crop {
                    display_crop.clone()
                } else {
                    CropParams::default()
                };
                let left_clip =
                    Rect::from_min_max(avail.min, Pos2::new(split_x, avail.max.y));
                self.render_mask_overlay(
                    ui,
                    &painter,
                    &MaskOverlayPaint {
                        draw_rect: left_rect,
                        clip_rect: left_clip,
                        crop: left_crop,
                    },
                    proxy_w,
                    proxy_h,
                );
                self.render_mask_overlay(
                    ui,
                    &painter,
                    &MaskOverlayPaint {
                        draw_rect: img_rect,
                        clip_rect: after_clip_rect,
                        crop: display_crop,
                    },
                    proxy_w,
                    proxy_h,
                );
            } else {
                self.render_mask_overlay(
                    ui,
                    &painter,
                    &MaskOverlayPaint {
                        draw_rect: img_rect,
                        clip_rect: after_clip_rect,
                        crop: display_crop,
                    },
                    proxy_w,
                    proxy_h,
                );
            }
        }

        if self.ui_state.show_focus_point && !self.crop_mode
            && let Some(fp) = focus_point
        {
            let box_w = fp.box_w.unwrap_or(0.035);
            let box_h = fp.box_h.unwrap_or(0.035);
            let draw_focus_point = |painter: &egui::Painter,
                                   draw_rect: Rect,
                                   u: f32,
                                   v: f32,
                                   bw: f32,
                                   bh: f32| {
                if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                    let fx = draw_rect.left() + u * draw_rect.width();
                    let fy = draw_rect.top() + v * draw_rect.height();
                    let fw = (bw * draw_rect.width()).max(18.0);
                    let fh = (bh * draw_rect.height()).max(18.0);
                    let fp_rect = Rect::from_center_size(Pos2::new(fx, fy), Vec2::new(fw, fh));
                    painter.rect_stroke(
                        fp_rect,
                        2.0,
                        Stroke::new(1.8, Color32::from_rgb(56, 232, 140)),
                        egui::StrokeKind::Inside,
                    );
                }
            };
            let crop_adjusted = |cr: &CropParams| {
                let (rx, ry, rw, rh) = cr
                    .region
                    .as_ref()
                    .map(|r| (r.x, r.y, r.width, r.height))
                    .unwrap_or((0.0, 0.0, 1.0, 1.0));
                (
                    (fp.norm_x - rx) / rw.max(1e-4),
                    (fp.norm_y - ry) / rh.max(1e-4),
                    fp.box_w.unwrap_or(0.035) / rw.max(1e-4),
                    fp.box_h.unwrap_or(0.035) / rh.max(1e-4),
                )
            };
            let split = self.ui_state.view_mode == ViewMode::SplitCompare;
            if split && !self.ui_state.compare_match_crop {
                draw_focus_point(&painter, before_img_rect, fp.norm_x, fp.norm_y, box_w, box_h);
                let (u, v, bw, bh) = crop_adjusted(&self.doc.crop);
                draw_focus_point(&painter, img_rect, u, v, bw, bh);
            } else {
                let (u, v, bw, bh) = crop_adjusted(&self.doc.crop);
                draw_focus_point(&painter, img_rect, u, v, bw, bh);
                if split {
                    draw_focus_point(&painter, before_img_rect, u, v, bw, bh);
                }
            }
        }

        self.render_zoom_minimap(
            ui,
            avail,
            img_rect,
            tex_id,
            disp_w,
            disp_h,
            self.ui_state.zoom,
        );

        if self.crop_mode {
            self.render_crop_overlay(
                ui,
                &painter,
                img_rect,
                &response,
                !is_pinching && !is_middle_panning,
            );
        } else if self.cage_transform_mode {
            self.render_cage_transform_overlay(
                ui,
                &painter,
                img_rect,
                &response,
                !is_pinching && !is_middle_panning,
            );
        } else if self.straighten_mode {
            self.render_straighten_overlay(
                ui,
                &painter,
                &response,
                !is_pinching && !is_middle_panning,
            );
        } else if !mask_painting && !mask_segmenting {
            self.render_gradient_handles_overlay(
                ui,
                &painter,
                img_rect,
                &response,
                !is_pinching && !is_middle_panning,
            );
        }
        if mask_painting {
            self.render_brush_cursor_overlay(ui, &painter, img_rect, after_clip_rect, &response);
        } else if mask_segmenting {
            self.render_mask_segment_path_overlay(&painter, img_rect, after_clip_rect);
        }
    }

    fn handle_mask_paint_input(
        &mut self,
        ui: &egui::Ui,
        response: &egui::Response,
        img_rect: Rect,
        interaction_clip: Rect,
        image_width: u32,
        image_height: u32,
    ) {
        let Some(mask_index) = self
            .doc
            .masks
            .iter()
            .position(|mask| Some(mask.id) == self.mask_editor_selected)
        else {
            return;
        };
        let to_source_uv = |position: Pos2| {
            let output_uv = [
                (position.x - img_rect.left()) / img_rect.width().max(1.0),
                (position.y - img_rect.top()) / img_rect.height().max(1.0),
            ];
            let source_uv =
                output_uv_to_source_uv(output_uv, image_width, image_height, &self.doc.crop);
            (source_uv[0].is_finite()
                && source_uv[1].is_finite()
                && (0.0..=1.0).contains(&source_uv[0])
                && (0.0..=1.0).contains(&source_uv[1]))
            .then_some(source_uv)
        };

        if response.drag_started_by(egui::PointerButton::Primary) {
            if let Some(position) = response.interact_pointer_pos()
                && interaction_clip.contains(position)
                && img_rect.contains(position)
                && let Some(point) = to_source_uv(position)
            {
                let subtract = self.mask_brush_subtract || ui.input(|input| input.modifiers.alt);
                self.doc.masks[mask_index].brush_strokes.push(BrushStroke {
                    subtract,
                    points: vec![point],
                    radius: self.mask_brush_radius,
                    hardness: 1.0 - self.mask_brush_feather,
                });
                self.mask_stroke_active = true;
            }
        } else if response.dragged_by(egui::PointerButton::Primary) && self.mask_stroke_active
            && let Some(position) = response.interact_pointer_pos()
                && interaction_clip.contains(position)
                && img_rect.contains(position)
                && let Some(point) = to_source_uv(position)
                && let Some(stroke) = self.doc.masks[mask_index].brush_strokes.last_mut()
            {
                let last = stroke.points.last().copied();
                let min_edge = image_width.min(image_height).max(1) as f32;
                if last.is_none_or(|last| {
                    let dx = (last[0] - point[0]) * image_width as f32 / min_edge;
                    let dy = (last[1] - point[1]) * image_height as f32 / min_edge;
                    dx.hypot(dy) > (self.mask_brush_radius * 0.2).max(0.0002)
                }) {
                    stroke.points.push(point);
                }
            }
        if response.drag_stopped_by(egui::PointerButton::Primary) && self.mask_stroke_active {
            if let Some(position) = response.interact_pointer_pos()
                && interaction_clip.contains(position)
                && img_rect.contains(position)
                && let Some(point) = to_source_uv(position)
                && let Some(stroke) = self.doc.masks[mask_index].brush_strokes.last_mut()
            {
                let min_edge = image_width.min(image_height).max(1) as f32;
                let far_enough = stroke.points.last().is_none_or(|last| {
                    let dx = (last[0] - point[0]) * image_width as f32 / min_edge;
                    let dy = (last[1] - point[1]) * image_height as f32 / min_edge;
                    dx.hypot(dy) > (self.mask_brush_radius * 0.2).max(0.0002)
                });
                if far_enough {
                    stroke.points.push(point);
                }
            }
            self.mask_stroke_active = false;
            self.mark_dirty_and_push_history_labeled(None, Some("Brush Mask Stroke"));
        }
    }

    fn handle_mask_segment_input(
        &mut self,
        ui: &egui::Ui,
        response: &egui::Response,
        img_rect: Rect,
        interaction_clip: Rect,
        image_width: u32,
        image_height: u32,
    ) {
        let primary_down = ui.input(|i| i.pointer.primary_down());
        if (response.drag_started_by(egui::PointerButton::Primary)
            || response.dragged_by(egui::PointerButton::Primary)
            || (primary_down && !self.mask_segment_path.is_empty()))
            && let Some(position) = response
                .interact_pointer_pos()
                .or_else(|| ui.input(|i| i.pointer.latest_pos()))
            && interaction_clip.contains(position)
            && img_rect.contains(position)
        {
            let output_uv = [
                ((position.x - img_rect.left()) / img_rect.width().max(1.0)).clamp(0.0, 1.0),
                ((position.y - img_rect.top()) / img_rect.height().max(1.0)).clamp(0.0, 1.0),
            ];
            let should_push = self.mask_segment_path.last().is_none_or(|prev| {
                let dx = prev[0] - output_uv[0];
                let dy = prev[1] - output_uv[1];
                (dx * dx + dy * dy).sqrt() >= 0.008
            });
            if should_push {
                self.mask_segment_path.push(output_uv);
            }
        }

        if !self.mask_segment_path.is_empty() {
            ui.ctx().request_repaint();
        }
        if response
            .hover_pos()
            .is_some_and(|pos| interaction_clip.contains(pos) && img_rect.contains(pos))
        {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }

        if !primary_down && !self.mask_segment_path.is_empty() {
            let sampled = downsample_segment_path(&self.mask_segment_path, 16);
            self.mask_segment_path.clear();
            let points_uv: Vec<[f32; 2]> = sampled
                .into_iter()
                .map(|uv| output_uv_to_source_uv(uv, image_width, image_height, &self.doc.crop))
                .filter(|pt| {
                    pt.iter()
                        .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
                })
                .collect();
            if !points_uv.is_empty() {
                let subtract = self.mask_segment_target_id.is_some()
                    && (self.mask_brush_subtract || ui.input(|i| i.modifiers.alt));
                self.start_mask_detection(points_uv, subtract);
                ui.ctx().request_repaint();
            }
            return;
        }

        if !response.clicked_by(egui::PointerButton::Primary) {
            return;
        }
        let Some(position) = response.interact_pointer_pos() else {
            return;
        };
        if !interaction_clip.contains(position) || !img_rect.contains(position) {
            return;
        }
        let output_uv = [
            (position.x - img_rect.left()) / img_rect.width().max(1.0),
            (position.y - img_rect.top()) / img_rect.height().max(1.0),
        ];
        let point_uv = output_uv_to_source_uv(output_uv, image_width, image_height, &self.doc.crop);
        if point_uv
            .iter()
            .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
        {
            let subtract = self.mask_segment_target_id.is_some()
                && (self.mask_brush_subtract || ui.input(|i| i.modifiers.alt));
            self.start_mask_detection(vec![point_uv], subtract);
            ui.ctx().request_repaint();
        }
    }

    fn render_mask_overlay(
        &mut self,
        ui: &egui::Ui,
        painter: &egui::Painter,
        target: &MaskOverlayPaint,
        image_width: u32,
        image_height: u32,
    ) {
        let draw_rect = target.draw_rect;
        let clip_rect = target.clip_rect;
        let overlay_crop = &target.crop;
        let checked_mask_ids = self.selected_layer_mask_ids();
        let visible_masks = self
            .doc
            .masks
            .iter()
            .filter(|mask| {
                checked_mask_ids.contains(&mask.id)
                    && !self.hidden_mask_overlays.contains(&mask.id)
                    && mask_visible_in_overlay(mask)
            })
            .collect::<Vec<_>>();
        if visible_masks.is_empty() {
            self.mask_overlay_texture = None;
            self.mask_overlay_key = None;
            return;
        }
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.mask_editor_selected.hash(&mut hasher);
        self.mask_overlay_outline_only.hash(&mut hasher);
        for mask in &visible_masks {
            mask.id.hash(&mut hasher);
            mask.enabled.hash(&mut hasher);
            super::mask_layer_revision(Some(mask)).hash(&mut hasher);
        }
        image_width.hash(&mut hasher);
        image_height.hash(&mut hasher);
        for value in [
            overlay_crop.rotation_degrees,
            overlay_crop.scale_x,
            overlay_crop.scale_y,
            overlay_crop.shear_x,
            overlay_crop.shear_y,
        ] {
            value.to_bits().hash(&mut hasher);
        }

        fn sample_mask(coverage: &[u8], width: u32, height: u32, uv: [f32; 2]) -> u8 {
            if !(0.0..=1.0).contains(&uv[0]) || !(0.0..=1.0).contains(&uv[1]) {
                return 0;
            }
            let width = width as usize;
            let height = height as usize;
            if width == 0 || height == 0 || coverage.len() != width * height {
                return 0;
            }
            let x = uv[0] * width as f32 - 0.5;
            let y = uv[1] * height as f32 - 0.5;
            let x0 = x.floor().clamp(0.0, (width - 1) as f32) as usize;
            let y0 = y.floor().clamp(0.0, (height - 1) as f32) as usize;
            let x1 = (x0 + 1).min(width - 1);
            let y1 = (y0 + 1).min(height - 1);
            let fx = (x - x.floor()).clamp(0.0, 1.0);
            let fy = (y - y.floor()).clamp(0.0, 1.0);
            let top = coverage[y0 * width + x0] as f32 * (1.0 - fx)
                + coverage[y0 * width + x1] as f32 * fx;
            let bottom = coverage[y1 * width + x0] as f32 * (1.0 - fx)
                + coverage[y1 * width + x1] as f32 * fx;
            (top * (1.0 - fy) + bottom * fy).round() as u8
        }
        if let Some(region) = &overlay_crop.region {
            for value in [region.x, region.y, region.width, region.height] {
                value.to_bits().hash(&mut hasher);
            }
        }
        let overlay_key = hasher.finish();
        if self.mask_overlay_key != Some(overlay_key) {
            use rayon::prelude::*;

            let overlay_scale = 512.0 / image_width.max(image_height).max(1) as f32;
            let overlay_width = ((image_width as f32 * overlay_scale).round() as u32).max(1);
            let overlay_height = ((image_height as f32 * overlay_scale).round() as u32).max(1);
            if self.mask_raster_cache.len() > 64 {
                self.mask_raster_cache.clear();
            }
            let mut rasters: Vec<(bool, Vec<u8>)> = Vec::with_capacity(visible_masks.len());
            for mask in &visible_masks {
                let rev = super::mask_layer_revision(Some(mask));
                let cache_key = (rev, overlay_width, overlay_height);
                let coverage = if let Some(cached) = self.mask_raster_cache.get(&cache_key) {
                    cached.clone()
                } else {
                    let Ok(source_coverage) =
                        rasterize_mask_layer(mask, overlay_width, overlay_height)
                    else {
                        self.mask_overlay_texture = None;
                        self.mask_overlay_key = Some(overlay_key);
                        return;
                    };
                    if !self.mask_stroke_active {
                        self.mask_raster_cache
                            .insert(cache_key, source_coverage.clone());
                    }
                    source_coverage
                };
                rasters.push((Some(mask.id) == self.mask_editor_selected, coverage));
            }
            let total = (overlay_width * overlay_height) as usize;
            let mut selected_grid = vec![0u8; total];
            let mut checked_grid = vec![0u8; total];
            let w_usize = overlay_width as usize;
            selected_grid
                .par_chunks_mut(w_usize)
                .zip(checked_grid.par_chunks_mut(w_usize))
                .enumerate()
                .for_each(|(y, (sel_row, chk_row))| {
                    for x in 0..w_usize {
                        let source_uv = output_uv_to_source_uv(
                            [
                                (x as f32 + 0.5) / overlay_width.max(1) as f32,
                                (y as f32 + 0.5) / overlay_height.max(1) as f32,
                            ],
                            image_width,
                            image_height,
                            overlay_crop,
                        );
                        let mut selected_cov = 0u8;
                        let mut checked_cov = 0u8;
                        for (is_selected, source_coverage) in &rasters {
                            let cov = sample_mask(
                                source_coverage,
                                overlay_width,
                                overlay_height,
                                source_uv,
                            );
                            if *is_selected {
                                selected_cov = selected_cov.max(cov);
                            } else {
                                checked_cov = checked_cov.max(cov);
                            }
                        }
                        sel_row[x] = selected_cov;
                        chk_row[x] = checked_cov;
                    }
                });

            let is_outline_px = |grid: &[u8], x: usize, y: usize| -> bool {
                let idx = y * w_usize + x;
                if grid[idx] < 64 {
                    return false;
                }
                if x == 0 || y == 0 || x + 1 == w_usize || y + 1 == overlay_height as usize {
                    return true;
                }
                grid[(y - 1) * w_usize + x] < 64
                    || grid[(y + 1) * w_usize + x] < 64
                    || grid[y * w_usize + (x - 1)] < 64
                    || grid[y * w_usize + (x + 1)] < 64
            };

            let outline_only = self.mask_overlay_outline_only;
            let mut pixels = vec![Color32::TRANSPARENT; total];
            pixels
                .par_chunks_mut(w_usize)
                .enumerate()
                .for_each(|(y, row)| {
                    for (x, pixel) in row.iter_mut().enumerate() {
                        let idx = y * w_usize + x;
                        *pixel = if outline_only {
                            if is_outline_px(&selected_grid, x, y) {
                                Color32::from_rgba_unmultiplied(235, 72, 72, 220)
                            } else if is_outline_px(&checked_grid, x, y) {
                                Color32::from_rgba_unmultiplied(62, 220, 118, 220)
                            } else {
                                Color32::TRANSPARENT
                            }
                        } else {
                            let selected_cov = selected_grid[idx];
                            let checked_cov = checked_grid[idx];
                            if selected_cov > 0 && selected_cov >= checked_cov {
                                Color32::from_rgba_unmultiplied(
                                    235,
                                    72,
                                    72,
                                    (selected_cov as u16 * 120 / 255) as u8,
                                )
                            } else if checked_cov > 0 {
                                Color32::from_rgba_unmultiplied(
                                    62,
                                    220,
                                    118,
                                    (checked_cov as u16 * 112 / 255) as u8,
                                )
                            } else {
                                Color32::TRANSPARENT
                            }
                        };
                    }
                });
            let image =
                egui::ColorImage::new([overlay_width as usize, overlay_height as usize], pixels);
            self.mask_overlay_texture = Some(ui.ctx().load_texture(
                "develop-mask-overlay",
                image,
                egui::TextureOptions::LINEAR,
            ));
            self.mask_overlay_key = Some(overlay_key);
        }
        if let Some(texture) = &self.mask_overlay_texture {
            painter.with_clip_rect(draw_rect.intersect(clip_rect)).image(
                texture.id(),
                draw_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }
    }

    pub(super) fn render_crop_overlay(
        &mut self,
        ui: &egui::Ui,
        painter: &egui::Painter,
        img_rect: Rect,
        response: &egui::Response,
        allow_drag: bool,
    ) {
        let mut r = self.doc.crop.region.clone().unwrap_or_default();
        let crop_rect = Rect::from_min_size(
            Pos2::new(
                img_rect.left() + r.x * img_rect.width(),
                img_rect.top() + r.y * img_rect.height(),
            ),
            Vec2::new(r.width * img_rect.width(), r.height * img_rect.height()),
        );

        let hit_kind = |pos: Pos2, cr: Rect| -> Option<CropDragKind> {
            let tol = 14.0;
            let rot_handle = Pos2::new(cr.center().x, cr.top() - 26.0);
            if pos.distance(rot_handle) <= tol {
                return Some(CropDragKind::Rotate);
            }
            let near_l = (pos.x - cr.left()).abs() < tol;
            let near_r = (pos.x - cr.right()).abs() < tol;
            let near_t = (pos.y - cr.top()).abs() < tol;
            let near_b = (pos.y - cr.bottom()).abs() < tol;
            if near_l && near_t {
                Some(CropDragKind::TopLeft)
            } else if near_r && near_t {
                Some(CropDragKind::TopRight)
            } else if near_l && near_b {
                Some(CropDragKind::BottomLeft)
            } else if near_r && near_b {
                Some(CropDragKind::BottomRight)
            } else if near_t && pos.x >= cr.left() && pos.x <= cr.right() {
                Some(CropDragKind::Top)
            } else if near_b && pos.x >= cr.left() && pos.x <= cr.right() {
                Some(CropDragKind::Bottom)
            } else if near_l && pos.y >= cr.top() && pos.y <= cr.bottom() {
                Some(CropDragKind::Left)
            } else if near_r && pos.y >= cr.top() && pos.y <= cr.bottom() {
                Some(CropDragKind::Right)
            } else if cr.contains(pos) {
                Some(CropDragKind::Move)
            } else {
                None
            }
        };

        if let Some(hover_pos) = response.hover_pos() {
            let icon = match self.crop_drag.or_else(|| hit_kind(hover_pos, crop_rect)) {
                Some(CropDragKind::TopLeft | CropDragKind::BottomRight) => {
                    Some(egui::CursorIcon::ResizeNwSe)
                }
                Some(CropDragKind::TopRight | CropDragKind::BottomLeft) => {
                    Some(egui::CursorIcon::ResizeNeSw)
                }
                Some(CropDragKind::Left | CropDragKind::Right) => {
                    Some(egui::CursorIcon::ResizeHorizontal)
                }
                Some(CropDragKind::Top | CropDragKind::Bottom) => {
                    Some(egui::CursorIcon::ResizeVertical)
                }
                Some(CropDragKind::Rotate) => Some(egui::CursorIcon::Alias),
                Some(CropDragKind::Move) => Some(egui::CursorIcon::Grab),
                None => None,
            };
            if let Some(ic) = icon {
                ui.ctx().set_cursor_icon(ic);
            }
        }

        // Handle drag start / move / stop
        if !allow_drag {
            if self.crop_drag.take().is_some() {
                self.end_drag_if_any();
            }
            self.crop_rotate_start = None;
            self.crop_drag_aspect = None;
        } else if response.drag_started_by(egui::PointerButton::Primary) {
            if let Some(pos) = response.interact_pointer_pos() {
                self.crop_drag = hit_kind(pos, crop_rect);
                self.crop_rotate_start = if self.crop_drag == Some(CropDragKind::Rotate) {
                    Some((
                        pos,
                        self.doc.crop.rotation_degrees,
                        self.doc.crop.region.clone(),
                    ))
                } else {
                    None
                };
                let img_aspect = img_rect.width() / img_rect.height().max(1.0);
                self.crop_drag_aspect = if let Some((rw, rh)) = self.doc.crop.aspect_ratio {
                    Some((rw as f32 / rh as f32) / img_aspect)
                } else {
                    Some(r.width / r.height.max(1e-4))
                };
            }
        } else if response.dragged_by(egui::PointerButton::Primary) {
            if let Some(kind) = self.crop_drag {
                let d = response.drag_delta();
                let dx = d.x / img_rect.width().max(1.0);
                let dy = d.y / img_rect.height().max(1.0);
                let min_sz = 0.05_f32;
                let mod_constrain = ui.input(|i| i.modifiers.shift || i.modifiers.ctrl);
                let locked_ratio = if let Some((rw, rh)) = self.doc.crop.aspect_ratio {
                    let img_aspect = img_rect.width() / img_rect.height().max(1.0);
                    Some((rw as f32 / rh as f32) / img_aspect)
                } else if mod_constrain {
                    self.crop_drag_aspect
                } else {
                    None
                };

                let right_edge = r.x + r.width;
                let bottom_edge = r.y + r.height;

                match kind {
                    CropDragKind::Rotate => {
                        if let (Some((start_pos, start_rot, start_region)), Some(cur_pos)) = (
                            self.crop_rotate_start.clone(),
                            response.interact_pointer_pos(),
                        ) {
                            let c = crop_rect.center();
                            let a0 = (start_pos.y - c.y).atan2(start_pos.x - c.x);
                            let a1 = (cur_pos.y - c.y).atan2(cur_pos.x - c.x);
                            let mut deg = start_rot + (a1 - a0).to_degrees();
                            while deg > 180.0 {
                                deg -= 360.0;
                            }
                            while deg < -180.0 {
                                deg += 360.0;
                            }
                            self.doc.crop.region = start_region;
                            self.doc.crop.rotation_degrees = deg;
                        }
                    }
                    CropDragKind::Move => {
                        r.x = (r.x + dx).clamp(0.0, 1.0 - r.width);
                        r.y = (r.y + dy).clamp(0.0, 1.0 - r.height);
                    }
                    CropDragKind::Left => {
                        let new_x = (r.x + dx).clamp(0.0, right_edge - min_sz);
                        r.width = right_edge - new_x;
                        r.x = new_x;
                        if let Some(ratio) = locked_ratio {
                            let cy = r.y + r.height * 0.5;
                            let mut h = (r.width / ratio).clamp(min_sz, 1.0);
                            if h * ratio > right_edge {
                                h = right_edge / ratio;
                            }
                            r.height = h;
                            r.width = h * ratio;
                            r.x = right_edge - r.width;
                            r.y = (cy - r.height * 0.5).clamp(0.0, 1.0 - r.height);
                        }
                    }
                    CropDragKind::Right => {
                        r.width = (r.width + dx).clamp(min_sz, 1.0 - r.x);
                        if let Some(ratio) = locked_ratio {
                            let cy = r.y + r.height * 0.5;
                            let h = (r.width / ratio).clamp(min_sz, 1.0);
                            r.height = h;
                            r.width = (h * ratio).min(1.0 - r.x);
                            r.height = r.width / ratio;
                            r.y = (cy - r.height * 0.5).clamp(0.0, 1.0 - r.height);
                        }
                    }
                    CropDragKind::Top => {
                        let new_y = (r.y + dy).clamp(0.0, bottom_edge - min_sz);
                        r.height = bottom_edge - new_y;
                        r.y = new_y;
                        if let Some(ratio) = locked_ratio {
                            let cx = r.x + r.width * 0.5;
                            let w = (r.height * ratio).clamp(min_sz, 1.0);
                            r.width = w;
                            r.height = (w / ratio).min(bottom_edge);
                            r.width = r.height * ratio;
                            r.y = bottom_edge - r.height;
                            r.x = (cx - r.width * 0.5).clamp(0.0, 1.0 - r.width);
                        }
                    }
                    CropDragKind::Bottom => {
                        r.height = (r.height + dy).clamp(min_sz, 1.0 - r.y);
                        if let Some(ratio) = locked_ratio {
                            let cx = r.x + r.width * 0.5;
                            let w = (r.height * ratio).clamp(min_sz, 1.0);
                            r.width = w;
                            r.height = (w / ratio).min(1.0 - r.y);
                            r.width = r.height * ratio;
                            r.x = (cx - r.width * 0.5).clamp(0.0, 1.0 - r.width);
                        }
                    }
                    CropDragKind::TopLeft => {
                        let new_x = (r.x + dx).clamp(0.0, right_edge - min_sz);
                        let new_y = (r.y + dy).clamp(0.0, bottom_edge - min_sz);
                        r.width = right_edge - new_x;
                        r.height = bottom_edge - new_y;
                        if let Some(ratio) = locked_ratio {
                            let max_w = right_edge.min(bottom_edge * ratio);
                            let w = (if dx.abs() >= dy.abs() {
                                r.width
                            } else {
                                r.height * ratio
                            })
                            .clamp(min_sz, max_w);
                            r.width = w;
                            r.height = (w / ratio).clamp(min_sz, bottom_edge);
                            r.width = r.height * ratio;
                        }
                        r.x = right_edge - r.width;
                        r.y = bottom_edge - r.height;
                    }
                    CropDragKind::TopRight => {
                        let new_y = (r.y + dy).clamp(0.0, bottom_edge - min_sz);
                        r.width = (r.width + dx).clamp(min_sz, 1.0 - r.x);
                        r.height = bottom_edge - new_y;
                        if let Some(ratio) = locked_ratio {
                            let max_w = (1.0 - r.x).min(bottom_edge * ratio);
                            let w = (if dx.abs() >= dy.abs() {
                                r.width
                            } else {
                                r.height * ratio
                            })
                            .clamp(min_sz, max_w);
                            r.width = w;
                            r.height = (w / ratio).clamp(min_sz, bottom_edge);
                            r.width = r.height * ratio;
                        }
                        r.y = bottom_edge - r.height;
                    }
                    CropDragKind::BottomLeft => {
                        let new_x = (r.x + dx).clamp(0.0, right_edge - min_sz);
                        r.width = right_edge - new_x;
                        r.height = (r.height + dy).clamp(min_sz, 1.0 - r.y);
                        if let Some(ratio) = locked_ratio {
                            let max_w = right_edge.min((1.0 - r.y) * ratio);
                            let w = (if dx.abs() >= dy.abs() {
                                r.width
                            } else {
                                r.height * ratio
                            })
                            .clamp(min_sz, max_w);
                            r.width = w;
                            r.height = (w / ratio).clamp(min_sz, 1.0 - r.y);
                            r.width = r.height * ratio;
                        }
                        r.x = right_edge - r.width;
                    }
                    CropDragKind::BottomRight => {
                        r.width = (r.width + dx).clamp(min_sz, 1.0 - r.x);
                        r.height = (r.height + dy).clamp(min_sz, 1.0 - r.y);
                        if let Some(ratio) = locked_ratio {
                            let max_w = (1.0 - r.x).min((1.0 - r.y) * ratio);
                            let w = (if dx.abs() >= dy.abs() {
                                r.width
                            } else {
                                r.height * ratio
                            })
                            .clamp(min_sz, max_w);
                            r.width = w;
                            r.height = (w / ratio).clamp(min_sz, 1.0 - r.y);
                            r.width = r.height * ratio;
                        }
                    }
                }

                if kind == CropDragKind::Rotate {
                    self.constrain_crop_to_image();
                    self.mark_dirty_and_push_history(Some("crop_rotate"));
                } else {
                    self.doc.crop.region = Some(r.clone());
                    self.mark_dirty_and_push_history(Some("crop"));
                }
            } else {
                // Dragging outside the crop box pans the view cleanly
                self.pan += response.drag_delta();
            }
        } else if (response.drag_stopped() || !ui.input(|i| i.pointer.primary_down()))
            && let Some(kind) = self.crop_drag.take()
        {
            self.crop_drag_aspect = None;
            self.crop_rotate_start = None;
            if kind == CropDragKind::Rotate {
                let before_clamp = self.doc.crop.clone();
                self.constrain_crop_to_image();
                if self.doc.crop != before_clamp {
                    self.mark_dirty_and_push_history(Some("crop_rotate"));
                }
            }
            self.crop_fit_pending = true;
            self.end_drag_if_any();
        }

        // Recompute rect after drag
        let r = self.doc.crop.region.clone().unwrap_or(r);
        let crop_rect = Rect::from_min_size(
            Pos2::new(
                img_rect.left() + r.x * img_rect.width(),
                img_rect.top() + r.y * img_rect.height(),
            ),
            Vec2::new(r.width * img_rect.width(), r.height * img_rect.height()),
        );

        // Darken outside crop region
        let dim = Color32::from_rgba_unmultiplied(0, 0, 0, 145);
        painter.rect_filled(
            Rect::from_min_max(img_rect.min, Pos2::new(img_rect.right(), crop_rect.top())),
            0.0,
            dim,
        );
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(img_rect.left(), crop_rect.bottom()), img_rect.max),
            0.0,
            dim,
        );
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(img_rect.left(), crop_rect.top()),
                Pos2::new(crop_rect.left(), crop_rect.bottom()),
            ),
            0.0,
            dim,
        );
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(crop_rect.right(), crop_rect.top()),
                Pos2::new(img_rect.right(), crop_rect.bottom()),
            ),
            0.0,
            dim,
        );

        // Rule of thirds grid
        let third_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 95));
        for i in 1..3 {
            let t = i as f32 / 3.0;
            let gx = crop_rect.left() + crop_rect.width() * t;
            let gy = crop_rect.top() + crop_rect.height() * t;
            painter.line_segment(
                [
                    Pos2::new(gx, crop_rect.top()),
                    Pos2::new(gx, crop_rect.bottom()),
                ],
                third_stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(crop_rect.left(), gy),
                    Pos2::new(crop_rect.right(), gy),
                ],
                third_stroke,
            );
        }

        // Crop border & handles
        painter.rect_stroke(
            crop_rect,
            0.0,
            Stroke::new(2.0, Color32::WHITE),
            egui::StrokeKind::Inside,
        );
        for pt in [
            crop_rect.left_top(),
            crop_rect.right_top(),
            crop_rect.left_bottom(),
            crop_rect.right_bottom(),
            Pos2::new(crop_rect.center().x, crop_rect.top()),
            Pos2::new(crop_rect.center().x, crop_rect.bottom()),
            Pos2::new(crop_rect.left(), crop_rect.center().y),
            Pos2::new(crop_rect.right(), crop_rect.center().y),
        ] {
            painter.rect_filled(
                Rect::from_center_size(pt, Vec2::splat(8.0)),
                1.0,
                Color32::WHITE,
            );
        }
        let top_mid = Pos2::new(crop_rect.center().x, crop_rect.top());
        let rot_handle = Pos2::new(crop_rect.center().x, crop_rect.top() - 26.0);
        painter.line_segment([top_mid, rot_handle], Stroke::new(1.5, Color32::WHITE));
        painter.circle_filled(rot_handle, 6.0, Color32::from_rgb(245, 158, 11));
        painter.circle_stroke(rot_handle, 6.0, Stroke::new(1.5, Color32::WHITE));
    }

    fn render_straighten_overlay(
        &mut self,
        ui: &egui::Ui,
        painter: &egui::Painter,
        response: &egui::Response,
        allow_drag: bool,
    ) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        if allow_drag
            && response.drag_started_by(egui::PointerButton::Primary)
            && let Some(pos) = response.interact_pointer_pos()
        {
            self.straighten_drag = Some((pos, pos));
        }
        if allow_drag
            && response.dragged_by(egui::PointerButton::Primary)
            && let (Some((start, _)), Some(cur)) =
                (self.straighten_drag, response.interact_pointer_pos())
        {
            self.straighten_drag = Some((start, cur));
        }
        if let Some((p0, p1)) = self.straighten_drag {
            let stroke = Stroke::new(2.0, Color32::from_rgb(56, 189, 248));
            painter.line_segment([p0, p1], stroke);
            painter.circle_filled(p0, 4.0, Color32::from_rgb(56, 189, 248));
            painter.circle_filled(p1, 4.0, Color32::from_rgb(56, 189, 248));
            if p0.distance(p1) >= 8.0 {
                let delta = straighten_delta_degrees(p0, p1);
                painter.text(
                    p1 + Vec2::new(12.0, -12.0),
                    egui::Align2::LEFT_BOTTOM,
                    format!("{delta:+.1}°"),
                    egui::FontId::proportional(13.0),
                    Color32::WHITE,
                );
            }
        }
        if response.drag_stopped()
            && let Some((p0, p1)) = self.straighten_drag.take()
        {
            if p0.distance(p1) >= 8.0 {
                let mut deg = self.doc.crop.rotation_degrees + straighten_delta_degrees(p0, p1);
                while deg > 180.0 {
                    deg -= 360.0;
                }
                while deg < -180.0 {
                    deg += 360.0;
                }
                self.doc.crop.rotation_degrees = deg;
                self.constrain_crop_to_image();
                self.crop_fit_pending = true;
                self.mark_dirty_and_push_history_labeled(None, Some("Straighten"));
            }
            self.straighten_mode = false;
        }
    }

    fn render_brush_cursor_overlay(
        &self,
        ui: &egui::Ui,
        painter: &egui::Painter,
        img_rect: Rect,
        clip_rect: Rect,
        response: &egui::Response,
    ) {
        let Some(pos) = response.hover_pos() else {
            return;
        };
        if !clip_rect.contains(pos) || !img_rect.contains(pos) {
            return;
        }
        ui.ctx().set_cursor_icon(egui::CursorIcon::None);
        let radius_px = (self.mask_brush_radius * img_rect.width().min(img_rect.height())).max(3.0);
        let ring_color = if self.mask_brush_subtract || ui.input(|i| i.modifiers.alt) {
            Color32::from_rgb(248, 113, 113)
        } else {
            Color32::WHITE
        };
        painter.circle_stroke(
            pos,
            radius_px + 1.0,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(0, 0, 0, 180)),
        );
        painter.circle_stroke(pos, radius_px, Stroke::new(1.5, ring_color));
        if self.mask_brush_feather > 0.01 {
            let inner_radius_px = radius_px * (1.0 - self.mask_brush_feather).clamp(0.0, 1.0);
            if inner_radius_px >= 2.0 {
                painter.circle_stroke(
                    pos,
                    inner_radius_px,
                    Stroke::new(
                        1.0,
                        Color32::from_rgba_unmultiplied(
                            ring_color.r(),
                            ring_color.g(),
                            ring_color.b(),
                            150,
                        ),
                    ),
                );
            }
        }
        painter.circle_filled(pos, 1.8, ring_color);
    }

    fn render_mask_segment_path_overlay(
        &self,
        painter: &egui::Painter,
        img_rect: Rect,
        clip_rect: Rect,
    ) {
        if self.mask_segment_path.is_empty() {
            return;
        }
        let clipped = painter.with_clip_rect(clip_rect);
        let stroke = Stroke::new(2.5, Color32::from_rgb(56, 189, 248));
        let points: Vec<Pos2> = self
            .mask_segment_path
            .iter()
            .map(|uv| {
                Pos2::new(
                    img_rect.left() + uv[0] * img_rect.width(),
                    img_rect.top() + uv[1] * img_rect.height(),
                )
            })
            .collect();
        for win in points.windows(2) {
            clipped.line_segment([win[0], win[1]], stroke);
        }
        if let Some(&first) = points.first() {
            clipped.circle_filled(first, 3.5, Color32::from_rgb(56, 189, 248));
        }
        if let Some(&last) = points.last() {
            clipped.circle_filled(last, 3.5, Color32::from_rgb(56, 189, 248));
        }
    }

    fn is_near_gradient_handle(
        &self,
        pos: Pos2,
        avail: Rect,
        display_size: (u32, u32),
        proxy_size: (u32, u32),
        source_size: (u32, u32),
    ) -> bool {
        let Some(selected_id) = self.mask_editor_selected else {
            return false;
        };
        let Some(mask) = self.doc.masks.iter().find(|m| m.id == selected_id) else {
            return false;
        };
        let (disp_w, disp_h) = display_size;
        let (proxy_w, proxy_h) = proxy_size;
        let (source_w, source_h) = source_size;
        let effective_zoom = if self.ui_state.fit_to_screen {
            compute_fit_zoom(avail.size(), disp_w, disp_h)
        } else {
            proxy_zoom_from_source_zoom(self.ui_state.zoom, source_w, source_h, proxy_w, proxy_h)
        };
        let img_rect = Rect::from_center_size(
            avail.center() + self.pan,
            Vec2::new(disp_w as f32 * effective_zoom, disp_h as f32 * effective_zoom),
        );
        let to_screen = |uv: [f32; 2]| -> Pos2 {
            Pos2::new(
                img_rect.left() + uv[0] * img_rect.width(),
                img_rect.top() + uv[1] * img_rect.height(),
            )
        };
        if let Some(grad) = &mask.linear_gradient {
            return pos.distance(to_screen(grad.start)) <= 16.0
                || pos.distance(to_screen(grad.end)) <= 16.0;
        }
        if let Some(rad) = &mask.radial_gradient {
            let p_c = to_screen(rad.center);
            let p_rx = to_screen([(rad.center[0] + rad.radius[0]).clamp(0.0, 1.0), rad.center[1]]);
            let p_ry = to_screen([rad.center[0], (rad.center[1] + rad.radius[1]).clamp(0.0, 1.0)]);
            return pos.distance(p_c) <= 16.0
                || pos.distance(p_rx) <= 16.0
                || pos.distance(p_ry) <= 16.0;
        }
        false
    }

    fn render_gradient_handles_overlay(
        &mut self,
        ui: &egui::Ui,
        painter: &egui::Painter,
        img_rect: Rect,
        response: &egui::Response,
        allow_drag: bool,
    ) {
        let Some(selected_id) = self.mask_editor_selected else {
            self.gradient_drag = None;
            return;
        };
        let Some(mask_idx) = self.doc.masks.iter().position(|m| m.id == selected_id) else {
            self.gradient_drag = None;
            return;
        };
        let to_screen = |uv: [f32; 2]| -> Pos2 {
            Pos2::new(
                img_rect.left() + uv[0] * img_rect.width(),
                img_rect.top() + uv[1] * img_rect.height(),
            )
        };
        let to_uv = |pos: Pos2| -> [f32; 2] {
            [
                ((pos.x - img_rect.left()) / img_rect.width().max(1.0)).clamp(0.0, 1.0),
                ((pos.y - img_rect.top()) / img_rect.height().max(1.0)).clamp(0.0, 1.0),
            ]
        };

        if let Some(grad) = self.doc.masks[mask_idx].linear_gradient.clone() {
            let p_start = to_screen(grad.start);
            let p_end = to_screen(grad.end);
            painter.line_segment(
                [p_start, p_end],
                Stroke::new(2.0, Color32::from_rgba_unmultiplied(255, 255, 255, 200)),
            );
            for (pt, fill) in [
                (p_start, Color32::from_rgb(16, 185, 129)),
                (p_end, Color32::from_rgb(239, 68, 68)),
            ] {
                painter.circle_filled(pt, 7.0, fill);
                painter.circle_stroke(pt, 7.0, Stroke::new(1.5, Color32::WHITE));
            }
            if allow_drag && (response.drag_started_by(egui::PointerButton::Primary) || ui.input(|i| i.pointer.button_pressed(egui::PointerButton::Primary)))
                && let Some(pos) = response.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.press_origin()))
            {
                if pos.distance(p_start) <= 16.0 {
                    self.gradient_drag = Some((selected_id, GradientHandleKind::LinearStart));
                } else if pos.distance(p_end) <= 16.0 {
                    self.gradient_drag = Some((selected_id, GradientHandleKind::LinearEnd));
                }
            }
            if self.gradient_drag.is_some() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            } else if response.hover_pos().is_some_and(|p| p.distance(p_start) <= 16.0 || p.distance(p_end) <= 16.0) {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
            }
            if allow_drag
                && response.dragged_by(egui::PointerButton::Primary)
                && let (Some((drag_id, kind)), Some(pos)) =
                    (self.gradient_drag, response.interact_pointer_pos())
                && drag_id == selected_id
                && let Some(g) = self.doc.masks[mask_idx].linear_gradient.as_mut()
            {
                let uv = to_uv(pos);
                match kind {
                    GradientHandleKind::LinearStart => g.start = uv,
                    GradientHandleKind::LinearEnd => g.end = uv,
                    _ => {}
                }
                self.mark_dirty_and_push_history(Some("linear_gradient"));
            }
        } else if let Some(rad) = self.doc.masks[mask_idx].radial_gradient.clone() {
            let p_center = to_screen(rad.center);
            let p_rx = to_screen([
                (rad.center[0] + rad.radius[0]).clamp(0.0, 1.0),
                rad.center[1],
            ]);
            let p_ry = to_screen([
                rad.center[0],
                (rad.center[1] + rad.radius[1]).clamp(0.0, 1.0),
            ]);
            let rx_px = rad.radius[0] * img_rect.width();
            let ry_px = rad.radius[1] * img_rect.height();
            let pts: Vec<Pos2> = (0..=48)
                .map(|i| {
                    let a = std::f32::consts::TAU * i as f32 / 48.0;
                    Pos2::new(p_center.x + rx_px * a.cos(), p_center.y + ry_px * a.sin())
                })
                .collect();
            for win in pts.windows(2) {
                painter.line_segment(
                    [win[0], win[1]],
                    Stroke::new(1.5, Color32::from_rgba_unmultiplied(56, 189, 248, 210)),
                );
            }
            for (pt, fill) in [
                (p_center, Color32::from_rgb(56, 189, 248)),
                (p_rx, Color32::from_rgb(245, 158, 11)),
                (p_ry, Color32::from_rgb(245, 158, 11)),
            ] {
                painter.circle_filled(pt, 6.5, fill);
                painter.circle_stroke(pt, 6.5, Stroke::new(1.5, Color32::WHITE));
            }
            if allow_drag && (response.drag_started_by(egui::PointerButton::Primary) || ui.input(|i| i.pointer.button_pressed(egui::PointerButton::Primary)))
                && let Some(pos) = response.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.press_origin()))
            {
                if pos.distance(p_center) <= 16.0 {
                    self.gradient_drag = Some((selected_id, GradientHandleKind::RadialCenter));
                } else if pos.distance(p_rx) <= 16.0 {
                    self.gradient_drag = Some((selected_id, GradientHandleKind::RadialRadiusX));
                } else if pos.distance(p_ry) <= 16.0 {
                    self.gradient_drag = Some((selected_id, GradientHandleKind::RadialRadiusY));
                }
            }
            if self.gradient_drag.is_some() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            } else if response.hover_pos().is_some_and(|p| p.distance(p_center) <= 16.0 || p.distance(p_rx) <= 16.0 || p.distance(p_ry) <= 16.0) {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
            }
            if allow_drag
                && response.dragged_by(egui::PointerButton::Primary)
                && let (Some((drag_id, kind)), Some(pos)) =
                    (self.gradient_drag, response.interact_pointer_pos())
                && drag_id == selected_id
                && let Some(r) = self.doc.masks[mask_idx].radial_gradient.as_mut()
            {
                let uv = to_uv(pos);
                match kind {
                    GradientHandleKind::RadialCenter => r.center = uv,
                    GradientHandleKind::RadialRadiusX => {
                        r.radius[0] = (uv[0] - r.center[0]).abs().clamp(0.02, 1.0);
                    }
                    GradientHandleKind::RadialRadiusY => {
                        r.radius[1] = (uv[1] - r.center[1]).abs().clamp(0.02, 1.0);
                    }
                    _ => {}
                }
                self.mark_dirty_and_push_history(Some("radial_gradient"));
            }
        }
        if response.drag_stopped() && self.gradient_drag.take().is_some() {
            self.end_drag_if_any();
        }
    }

    pub(super) fn render_cage_transform_overlay(
        &mut self,
        ui: &egui::Ui,
        painter: &egui::Painter,
        img_rect: Rect,
        response: &egui::Response,
        allow_drag: bool,
    ) {
        let cage_rect = if let Some(r) = &self.doc.crop.region {
            Rect::from_min_size(
                Pos2::new(
                    img_rect.left() + r.x * img_rect.width(),
                    img_rect.top() + r.y * img_rect.height(),
                ),
                Vec2::new(r.width * img_rect.width(), r.height * img_rect.height()),
            )
        } else {
            img_rect
        };
        let center = cage_rect.center();
        let half_w = (cage_rect.width() * 0.5).max(12.0);
        let half_h = (cage_rect.height() * 0.5).max(12.0);

        let project_point = |nx: f32, ny: f32, crop: &CropParams| -> Pos2 {
            let sx = nx * half_w * crop.scale_x;
            let sy = ny * half_h * crop.scale_y;
            let shx = sx + crop.shear_x * ny * half_w;
            let shy = sy + crop.shear_y * nx * half_h;
            let (sin, cos) = (-crop.rotation_degrees).to_radians().sin_cos();
            let rx = shx * cos - shy * sin;
            let ry = shx * sin + shy * cos;
            Pos2::new(center.x + rx, center.y + ry)
        };

        let corners_n = [(-1.0_f32, -1.0_f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
        let edges_n = [(0.0_f32, -1.0_f32), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)];

        let corners: [Pos2; 4] = std::array::from_fn(|i| {
            project_point(corners_n[i].0, corners_n[i].1, &self.doc.crop)
        });
        let edges: [Pos2; 4] = std::array::from_fn(|i| {
            project_point(edges_n[i].0, edges_n[i].1, &self.doc.crop)
        });
        let top_dir = (edges[0] - center).normalized();
        let rot_handle = edges[0]
            + if top_dir.length_sq() > 0.01 {
                top_dir * 26.0
            } else {
                Vec2::new(0.0, -26.0)
            };

        let hit_cage = |pos: Pos2| -> Option<CageDragKind> {
            let tol = 14.0;
            if pos.distance(rot_handle) <= tol {
                return Some(CageDragKind::Rotate);
            }
            for (i, c) in corners.iter().enumerate() {
                if pos.distance(*c) <= tol {
                    return Some(CageDragKind::Corner(i));
                }
            }
            for (i, e) in edges.iter().enumerate() {
                if pos.distance(*e) <= tol {
                    return Some(CageDragKind::Edge(i));
                }
            }
            None
        };

        if let Some(hover_pos) = response.hover_pos()
            && let Some(kind) = hit_cage(hover_pos)
        {
            let icon = match kind {
                CageDragKind::Rotate => egui::CursorIcon::Alias,
                CageDragKind::Corner(_) => egui::CursorIcon::ResizeNwSe,
                CageDragKind::Edge(0 | 2) => egui::CursorIcon::ResizeHorizontal,
                CageDragKind::Edge(_) => egui::CursorIcon::ResizeVertical,
            };
            ui.ctx().set_cursor_icon(icon);
        }

        if allow_drag
            && response.drag_started_by(egui::PointerButton::Primary)
            && let Some(pos) = response.interact_pointer_pos()
        {
            self.cage_drag = hit_cage(pos).map(|k| (k, pos, self.doc.crop.clone()));
        }

        if allow_drag && response.dragged_by(egui::PointerButton::Primary) {
            if let (Some((kind, start_pos, start_crop)), Some(cur_pos)) =
                (self.cage_drag.clone(), response.interact_pointer_pos())
            {
                let shift = ui.input(|i| i.modifiers.shift);
                let (sin, cos) = (-start_crop.rotation_degrees).to_radians().sin_cos();
                let to_local = |p: Pos2| -> Vec2 {
                    let d = p - center;
                    Vec2::new(d.x * cos + d.y * sin, -d.x * sin + d.y * cos)
                };
                match kind {
                    CageDragKind::Corner(_) => {
                        let ls = to_local(start_pos);
                        let lc = to_local(cur_pos);
                        let rx = if ls.x.abs() > 8.0 {
                            (lc.x / ls.x).clamp(0.25, 4.0)
                        } else {
                            1.0
                        };
                        let ry = if ls.y.abs() > 8.0 {
                            (lc.y / ls.y).clamp(0.25, 4.0)
                        } else {
                            1.0
                        };
                        if shift {
                            let r = (rx + ry) * 0.5;
                            self.doc.crop.scale_x = (start_crop.scale_x * r).clamp(0.5, 2.0);
                            self.doc.crop.scale_y = (start_crop.scale_y * r).clamp(0.5, 2.0);
                        } else {
                            self.doc.crop.scale_x = (start_crop.scale_x * rx).clamp(0.5, 2.0);
                            self.doc.crop.scale_y = (start_crop.scale_y * ry).clamp(0.5, 2.0);
                        }
                    }
                    CageDragKind::Edge(edge_idx) => {
                        let delta_local = to_local(cur_pos) - to_local(start_pos);
                        match edge_idx {
                            0 => {
                                self.doc.crop.shear_x =
                                    (start_crop.shear_x - delta_local.x / half_w).clamp(-0.5, 0.5);
                            }
                            2 => {
                                self.doc.crop.shear_x =
                                    (start_crop.shear_x + delta_local.x / half_w).clamp(-0.5, 0.5);
                            }
                            1 => {
                                self.doc.crop.shear_y =
                                    (start_crop.shear_y + delta_local.y / half_h).clamp(-0.5, 0.5);
                            }
                            _ => {
                                self.doc.crop.shear_y =
                                    (start_crop.shear_y - delta_local.y / half_h).clamp(-0.5, 0.5);
                            }
                        }
                    }
                    CageDragKind::Rotate => {
                        let a0 = (start_pos.y - center.y).atan2(start_pos.x - center.x);
                        let a1 = (cur_pos.y - center.y).atan2(cur_pos.x - center.x);
                        let mut deg = start_crop.rotation_degrees - (a1 - a0).to_degrees();
                        while deg > 180.0 {
                            deg -= 360.0;
                        }
                        while deg < -180.0 {
                            deg += 360.0;
                        }
                        self.doc.crop.region = start_crop.region.clone();
                        self.doc.crop.rotation_degrees = deg;
                        self.constrain_crop_to_image();
                    }
                }
                self.mark_dirty_and_push_history(Some("cage_transform"));
            } else {
                self.pan += response.drag_delta();
            }
        } else if (response.drag_stopped() || !ui.input(|i| i.pointer.primary_down()))
            && self.cage_drag.take().is_some()
        {
            let before_clamp = self.doc.crop.clone();
            self.constrain_crop_to_image();
            if self.doc.crop != before_clamp {
                self.mark_dirty_and_push_history(Some("cage_transform"));
            }
            self.end_drag_if_any();
        }

        // Draw 3x3 warped cage grid
        let grid_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(56, 189, 248, 110));
        for i in 1..3 {
            let t = -1.0 + 2.0 * (i as f32 / 3.0);
            painter.line_segment(
                [
                    project_point(t, -1.0, &self.doc.crop),
                    project_point(t, 1.0, &self.doc.crop),
                ],
                grid_stroke,
            );
            painter.line_segment(
                [
                    project_point(-1.0, t, &self.doc.crop),
                    project_point(1.0, t, &self.doc.crop),
                ],
                grid_stroke,
            );
        }

        // Cage outline
        let outline_stroke = Stroke::new(2.0, Color32::from_rgb(56, 189, 248));
        for i in 0..4 {
            painter.line_segment([corners[i], corners[(i + 1) % 4]], outline_stroke);
        }
        // Rotation stem & handle
        painter.line_segment([edges[0], rot_handle], outline_stroke);
        painter.circle_filled(rot_handle, 6.0, Color32::from_rgb(245, 158, 11));
        painter.circle_stroke(rot_handle, 6.0, Stroke::new(1.5, Color32::WHITE));

        // Corner handles (scale)
        for pt in corners {
            painter.rect_filled(
                Rect::from_center_size(pt, Vec2::splat(9.0)),
                1.5,
                Color32::from_rgb(56, 189, 248),
            );
            painter.rect_stroke(
                Rect::from_center_size(pt, Vec2::splat(9.0)),
                1.5,
                Stroke::new(1.2, Color32::WHITE),
                egui::StrokeKind::Inside,
            );
        }
        // Edge midpoint handles (shear)
        for pt in edges {
            painter.circle_filled(pt, 5.0, Color32::WHITE);
            painter.circle_stroke(pt, 5.0, Stroke::new(1.5, Color32::from_rgb(56, 189, 248)));
        }
    }
}

fn viewport_ai_preview_region(
    viewport: Rect,
    image: Rect,
    image_width: u32,
    image_height: u32,
    crop: Option<&CropRegion>,
    transform: &CropParams,
) -> Option<ai_worker::PreviewRegion> {
    let visible = viewport.intersect(image);
    if !visible.is_positive() || image.width() <= 0.0 || image.height() <= 0.0 {
        return None;
    }

    let has_transform = transform.rotation_degrees.abs() > 0.01
        || (transform.scale_x - 1.0).abs() > 0.01
        || (transform.scale_y - 1.0).abs() > 0.01
        || transform.shear_x.abs() > 0.01
        || transform.shear_y.abs() > 0.01;
    let bounds = if has_transform {
        CropRegion::default()
    } else {
        crop.cloned().unwrap_or_default()
    };
    let (left, top, right, bottom) = if has_transform {
        (0.0, 0.0, 1.0, 1.0)
    } else {
        (
            ((visible.left() - image.left()) / image.width()).clamp(0.0, 1.0),
            ((visible.top() - image.top()) / image.height()).clamp(0.0, 1.0),
            ((visible.right() - image.left()) / image.width()).clamp(0.0, 1.0),
            ((visible.bottom() - image.top()) / image.height()).clamp(0.0, 1.0),
        )
    };
    let source_left = bounds.x + left * bounds.width;
    let source_top = bounds.y + top * bounds.height;
    let source_right = bounds.x + right * bounds.width;
    let source_bottom = bounds.y + bottom * bounds.height;
    const CONTEXT: u32 = 96;
    let x = ((source_left * image_width as f32).floor() as u32).saturating_sub(CONTEXT);
    let y = ((source_top * image_height as f32).floor() as u32).saturating_sub(CONTEXT);
    let right = ((source_right * image_width as f32).ceil() as u32)
        .saturating_add(CONTEXT)
        .min(image_width);
    let bottom = ((source_bottom * image_height as f32).ceil() as u32)
        .saturating_add(CONTEXT)
        .min(image_height);

    (right > x && bottom > y).then_some(ai_worker::PreviewRegion {
        x,
        y,
        width: right - x,
        height: bottom - y,
    })
}

const MASK_BRUSH_RADIUS_MIN: f32 = 0.002;
const MASK_BRUSH_RADIUS_MAX: f32 = 0.15;

fn apply_brush_radius_scroll(radius: &mut f32, scroll_y: f32, zoom_delta: f32) -> bool {
    let factor = if zoom_delta.is_finite() && (zoom_delta - 1.0).abs() > 1e-3 {
        zoom_delta.clamp(0.5, 2.0)
    } else if scroll_y.is_finite() && scroll_y.abs() > 0.1 {
        (1.0 + scroll_y * 0.003).clamp(0.5, 2.0)
    } else {
        return false;
    };
    let next = (*radius * factor).clamp(MASK_BRUSH_RADIUS_MIN, MASK_BRUSH_RADIUS_MAX);
    if (next - *radius).abs() > 1e-6 {
        *radius = next;
        true
    } else {
        false
    }
}

fn apply_zoom_at_anchor(
    zoom: &mut f32,
    pan: &mut Vec2,
    anchor: Vec2,
    zoom_delta: f32,
    min_zoom: f32,
    max_zoom: f32,
) -> bool {
    if !zoom_delta.is_finite() || zoom_delta <= 0.0 || !zoom.is_finite() || *zoom <= 0.0 {
        return false;
    }

    let next_zoom = (*zoom * zoom_delta).clamp(min_zoom, max_zoom);
    if (next_zoom - *zoom).abs() < f32::EPSILON {
        return false;
    }

    let ratio = next_zoom / *zoom;
    *pan = (*pan - anchor) * ratio + anchor;
    *zoom = next_zoom;
    true
}

fn proxy_zoom_from_source_zoom(
    source_zoom: f32,
    source_width: u32,
    source_height: u32,
    proxy_width: u32,
    proxy_height: u32,
) -> f32 {
    let source_edge = source_width.max(source_height).max(1) as f32;
    let proxy_edge = proxy_width.max(proxy_height).max(1) as f32;
    source_zoom * source_edge / proxy_edge
}

fn source_zoom_from_proxy_zoom(
    proxy_zoom: f32,
    source_width: u32,
    source_height: u32,
    proxy_width: u32,
    proxy_height: u32,
) -> f32 {
    let source_edge = source_width.max(source_height).max(1) as f32;
    let proxy_edge = proxy_width.max(proxy_height).max(1) as f32;
    proxy_zoom * proxy_edge / source_edge
}

const COMPARE_SPLIT_LINE_HIT_HALF_WIDTH: f32 = 40.0;
const COMPARE_SPLIT_HANDLE_HIT_RADIUS: f32 = 48.0;

#[allow(clippy::too_many_arguments)]
impl RawSuiteDevelopApp {
    fn render_zoom_minimap(
        &mut self,
        ui: &mut egui::Ui,
        avail: Rect,
        img_rect: Rect,
        tex_id: egui::TextureId,
        disp_w: u32,
        disp_h: u32,
        source_zoom: f32,
    ) {
        if self.ui_state.fit_to_screen
            || (img_rect.width() <= avail.width() + 2.0
                && img_rect.height() <= avail.height() + 2.0)
        {
            return;
        }
        if self.minimap_collapsed {
            let pill_size = Vec2::new(82.0, 24.0);
            let pill_rect = Rect::from_min_size(
                Pos2::new(
                    avail.right() - 14.0 - pill_size.x,
                    avail.bottom() - 14.0 - pill_size.y,
                ),
                pill_size,
            );
            let resp = ui
                .interact(
                    pill_rect,
                    ui.scope_id().with("develop_zoom_minimap_expand"),
                    Sense::click(),
                )
                .on_hover_text("Expand minimap");
            if resp.hovered() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            }
            if resp.clicked() {
                self.minimap_collapsed = false;
            }
            let painter = ui.painter();
            painter.rect_filled(
                pill_rect,
                CornerRadius::same(6),
                Color32::from_rgba_unmultiplied(11, 15, 24, 225),
            );
            painter.rect_stroke(
                pill_rect,
                CornerRadius::same(6),
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 163, 184, 140)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                pill_rect.center(),
                egui::Align2::CENTER_CENTER,
                format!("{:.0}%", source_zoom * 100.0),
                egui::FontId::proportional(10.5),
                Color32::from_rgba_unmultiplied(248, 250, 252, 230),
            );
            return;
        }
        let Some((card_rect, inner_rect)) =
            compute_minimap_geometry(avail, disp_w, disp_h, 14.0)
        else {
            return;
        };

        let resp = ui.interact(
            card_rect,
            ui.scope_id().with("develop_zoom_minimap"),
            Sense::click_and_drag(),
        );
        let toggle_rect = Rect::from_min_size(
            Pos2::new(card_rect.right() - 22.0, card_rect.top() + 4.0),
            Vec2::splat(18.0),
        );
        let toggle_resp = ui
            .interact(
                toggle_rect,
                ui.scope_id().with("develop_zoom_minimap_collapse"),
                Sense::click(),
            )
            .on_hover_text("Collapse minimap");
        if toggle_resp.hovered() || resp.hovered() || resp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        if toggle_resp.clicked() {
            self.minimap_collapsed = true;
            return;
        }
        if !toggle_resp.hovered()
            && (resp.clicked() || resp.dragged())
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let nx = ((pos.x - inner_rect.left()) / inner_rect.width().max(1.0)).clamp(0.0, 1.0);
            let ny = ((pos.y - inner_rect.top()) / inner_rect.height().max(1.0)).clamp(0.0, 1.0);
            self.pan = develop_minimap_pan_for_norm(nx, ny, img_rect.size());
        }

        let painter = ui.painter();
        painter.rect_filled(
            card_rect,
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(11, 15, 24, 225),
        );
        painter.rect_stroke(
            card_rect,
            CornerRadius::same(6),
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 163, 184, 140)),
            egui::StrokeKind::Inside,
        );
        painter.image(
            tex_id,
            inner_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );

        let (vis_min, vis_max) = develop_minimap_uv_bounds(avail, img_rect);
        let vis_rect = Rect::from_min_max(
            Pos2::new(
                inner_rect.left() + vis_min.x * inner_rect.width(),
                inner_rect.top() + vis_min.y * inner_rect.height(),
            ),
            Pos2::new(
                inner_rect.left() + vis_max.x * inner_rect.width(),
                inner_rect.top() + vis_max.y * inner_rect.height(),
            ),
        );
        painter.rect_filled(
            vis_rect,
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(56, 189, 248, 36),
        );
        painter.rect_stroke(
            vis_rect,
            CornerRadius::same(1),
            Stroke::new(1.5, Color32::from_rgb(56, 189, 248)),
            egui::StrokeKind::Inside,
        );
        painter.text(
            inner_rect.left_top() + Vec2::new(4.0, 3.0),
            egui::Align2::LEFT_TOP,
            format!("{:.0}%", source_zoom * 100.0),
            egui::FontId::proportional(10.0),
            Color32::from_rgba_unmultiplied(248, 250, 252, 230),
        );
        painter.rect_filled(
            toggle_rect,
            CornerRadius::same(4),
            if toggle_resp.hovered() {
                Color32::from_rgba_unmultiplied(30, 41, 59, 235)
            } else {
                Color32::from_rgba_unmultiplied(15, 23, 42, 195)
            },
        );
        self.icons.paint(
            ui.painter(),
            "chevron_down",
            Rect::from_center_size(toggle_rect.center(), Vec2::splat(11.0)),
            Color32::WHITE,
        );
    }

    fn render_compare_left_layers_dropdown(&mut self, ui: &egui::Ui, avail: Rect) {
        let valid_ids: HashSet<u64> = self.doc.layers.iter().map(|l| l.id).collect();
        let before_len = self.compare_left_layer_ids.len();
        self.compare_left_layer_ids
            .retain(|id| valid_ids.contains(id));
        let mut changed = self.compare_left_layer_ids.len() != before_len;

        let selected_count = self.compare_left_layer_ids.len();
        let button_label = if selected_count == 0 {
            "Layers".to_string()
        } else {
            format!("Layers ({selected_count})")
        };

        egui::Area::new(egui::Id::unique("compare_left_layers_dropdown"))
            .order(egui::Order::Foreground)
            .fixed_pos(Pos2::new(avail.left() + 12.0, avail.top() + 30.0))
            .show(ui.ctx(), |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                ui.menu_button(
                            (
                                self.icons.image("layers", 13.0, Color32::WHITE),
                                egui::RichText::new(button_label).size(11.5),
                            ),
                            |ui| {
                                ui.set_min_width(180.0);
                                ui.horizontal(|ui| {
                                    if ui.small_button("None").clicked()
                                        && !self.compare_left_layer_ids.is_empty()
                                    {
                                        self.compare_left_layer_ids.clear();
                                        changed = true;
                                    }
                                    if ui.small_button("All").clicked() {
                                        let all_ids: HashSet<u64> =
                                            self.doc.layers.iter().map(|l| l.id).collect();
                                        if self.compare_left_layer_ids != all_ids {
                                            self.compare_left_layer_ids = all_ids;
                                            changed = true;
                                        }
                                    }
                                });
                                ui.separator();
                                if self.doc.layers.is_empty() {
                                    ui.label(
                                        egui::RichText::new("No layers")
                                            .size(11.0)
                                            .color(Color32::from_rgb(148, 163, 184)),
                                    );
                                } else {
                                    for layer in self.doc.layers.iter().rev() {
                                        let mut checked =
                                            self.compare_left_layer_ids.contains(&layer.id);
                                        let label = if layer.enabled {
                                            layer.label.clone()
                                        } else {
                                            format!("{} (off)", layer.label)
                                        };
                                        if ui.checkbox(&mut checked, label).changed() {
                                            if checked {
                                                self.compare_left_layer_ids.insert(layer.id);
                                            } else {
                                                self.compare_left_layer_ids.remove(&layer.id);
                                            }
                                            changed = true;
                                        }
                                    }
                                }
                            },
                        );
            });
        if changed
            && let Some(loaded) = &mut self.loaded
        {
            loaded.dirty_gpu = true;
        }
    }
}

/// Computes `(card_rect, img_rect)` for a bottom-right minimap inside `bounds`.
fn compute_minimap_geometry(
    bounds: Rect,
    img_w: u32,
    img_h: u32,
    bottom_offset: f32,
) -> Option<(Rect, Rect)> {
    if img_w == 0 || img_h == 0 || bounds.width() < 220.0 || bounds.height() < 160.0 {
        return None;
    }
    let max_w = 156.0_f32;
    let max_h = 108.0_f32;
    let pad = 5.0_f32;
    let scale = (max_w / img_w as f32).min(max_h / img_h as f32);
    let inner_w = (img_w as f32 * scale).max(24.0);
    let inner_h = (img_h as f32 * scale).max(24.0);
    let card_size = Vec2::new(inner_w + pad * 2.0, inner_h + pad * 2.0);
    let card_max = Pos2::new(bounds.right() - 14.0, bounds.bottom() - bottom_offset);
    let card_rect = Rect::from_min_size(card_max - card_size, card_size);
    let img_rect = card_rect.shrink(pad);
    Some((card_rect, img_rect))
}

fn develop_minimap_uv_bounds(avail: Rect, img_rect: Rect) -> (Pos2, Pos2) {
    let w = img_rect.width().max(1.0);
    let h = img_rect.height().max(1.0);
    let x0 = ((avail.left() - img_rect.left()) / w).clamp(0.0, 1.0);
    let x1 = ((avail.right() - img_rect.left()) / w).clamp(0.0, 1.0);
    let y0 = ((avail.top() - img_rect.top()) / h).clamp(0.0, 1.0);
    let y1 = ((avail.bottom() - img_rect.top()) / h).clamp(0.0, 1.0);
    (Pos2::new(x0.min(x1), y0.min(y1)), Pos2::new(x0.max(x1), y0.max(y1)))
}

fn develop_minimap_pan_for_norm(nx: f32, ny: f32, img_size: Vec2) -> Vec2 {
    Vec2::new((0.5 - nx) * img_size.x, (0.5 - ny) * img_size.y)
}

fn is_near_compare_split(pos: Pos2, split_x: f32, center_y: f32) -> bool {
    (pos.x - split_x).abs() <= COMPARE_SPLIT_LINE_HIT_HALF_WIDTH
        || pos.distance(Pos2::new(split_x, center_y)) <= COMPARE_SPLIT_HANDLE_HIT_RADIUS
}

/// Toggles per-mask overlay visibility and returns `true` when the mask's overlay is now visible.
pub(super) fn toggle_mask_overlay_visibility(
    hidden_mask_overlays: &mut std::collections::HashSet<u64>,
    mask_id: u64,
) -> bool {
    if hidden_mask_overlays.remove(&mask_id) {
        true
    } else {
        hidden_mask_overlays.insert(mask_id);
        false
    }
}

fn mask_visible_in_overlay(mask: &MaskLayer) -> bool {
    mask.enabled
        && (mask.segmentation.is_some()
            || !mask.brush_strokes.is_empty()
            || mask.linear_gradient.is_some()
            || mask.radial_gradient.is_some())
}

fn straighten_delta_degrees(p0: Pos2, p1: Pos2) -> f32 {
    let mut dx = p1.x - p0.x;
    let mut dy = p1.y - p0.y;
    if dx.abs() >= dy.abs() {
        if dx < 0.0 {
            dx = -dx;
            dy = -dy;
        }
        dy.atan2(dx).to_degrees()
    } else {
        if dy < 0.0 {
            dx = -dx;
            dy = -dy;
        }
        (-dx).atan2(dy).to_degrees()
    }
}

fn downsample_segment_path(path: &[[f32; 2]], max_points: usize) -> Vec<[f32; 2]> {
    if path.len() <= max_points || max_points <= 2 {
        return path.to_vec();
    }
    let last = path.len() - 1;
    (0..max_points)
        .map(|i| {
            let idx = (i * last) / (max_points - 1);
            path[idx]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ai_preview_region_tracks_visible_viewport_with_context() {
        let region = viewport_ai_preview_region(
            Rect::from_min_max(Pos2::new(500.0, 250.0), Pos2::new(1500.0, 750.0)),
            Rect::from_min_max(Pos2::ZERO, Pos2::new(2000.0, 1000.0)),
            2000,
            1000,
            None,
            &CropParams::default(),
        )
        .expect("visible viewport region");

        assert_eq!(
            region,
            ai_worker::PreviewRegion {
                x: 404,
                y: 154,
                width: 1192,
                height: 692,
            }
        );
        assert!(region.width < 2000);
        assert!(region.height < 1000);
    }

    #[test]
    fn ai_preview_includes_pixels_outside_crop_when_transforming() {
        let crop = CropRegion {
            x: 0.25,
            y: 0.25,
            width: 0.5,
            height: 0.5,
        };
        let region = viewport_ai_preview_region(
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1000.0, 1000.0)),
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1000.0, 1000.0)),
            1000,
            1000,
            Some(&crop),
            &CropParams {
                rotation_degrees: 30.0,
                region: Some(crop.clone()),
                ..CropParams::default()
            },
        )
        .expect("transformed viewport region");

        assert_eq!(
            region,
            ai_worker::PreviewRegion {
                x: 0,
                y: 0,
                width: 1000,
                height: 1000,
            }
        );
    }

    #[test]
    fn pinch_zoom_keeps_the_image_point_under_the_gesture_center() {
        let anchor = Vec2::new(148.0, -72.0);
        let mut zoom = 0.8;
        let mut pan = Vec2::new(-24.0, 31.0);
        let image_point = (anchor - pan) / zoom;

        assert!(apply_zoom_at_anchor(
            &mut zoom, &mut pan, anchor, 1.6, 0.05, 8.0
        ));

        assert!(((anchor - pan) / zoom - image_point).length() < 1e-3);
    }

    #[test]
    fn pinch_zoom_clamps_to_viewport_limits() {
        let mut zoom = 2.0;
        let mut pan = Vec2::ZERO;
        assert!(apply_zoom_at_anchor(
            &mut zoom,
            &mut pan,
            Vec2::ZERO,
            10.0,
            0.05,
            8.0
        ));
        assert_eq!(zoom, 8.0);
    }

    #[test]
    fn source_relative_zoom_is_stable_across_proxy_sizes() {
        let low_res_zoom = proxy_zoom_from_source_zoom(2.0, 9504, 6336, 2560, 1707);
        let full_res_zoom = proxy_zoom_from_source_zoom(2.0, 9504, 6336, 9504, 6336);
        assert!((low_res_zoom * 2560.0 - full_res_zoom * 9504.0).abs() < 0.01);
        assert!((source_zoom_from_proxy_zoom(low_res_zoom, 9504, 6336, 2560, 1707) - 2.0).abs() < 0.001);
    }

    #[test]
    fn source_zoom_uses_current_proxy_dimensions() {
        let source_zoom = source_zoom_from_proxy_zoom(3.79, 9504, 6336, 2560, 1707);
        assert!((source_zoom - 3.79 * 2560.0 / 9504.0).abs() < 0.001);
    }

    #[test]
    fn ai_preview_region_returns_none_when_viewport_misses_image() {
        let region = viewport_ai_preview_region(
            Rect::from_min_max(Pos2::new(2000.0, 0.0), Pos2::new(2500.0, 500.0)),
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1000.0, 1000.0)),
            1000,
            1000,
            None,
            &CropParams::default(),
        );
        assert!(region.is_none());
    }

    #[test]
    fn ai_preview_region_maps_cropped_viewport_with_context() {
        let crop = CropRegion {
            x: 0.2,
            y: 0.2,
            width: 0.6,
            height: 0.6,
        };
        let region = viewport_ai_preview_region(
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1000.0, 1000.0)),
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1000.0, 1000.0)),
            1000,
            1000,
            Some(&crop),
            &CropParams::default(),
        )
        .expect("cropped viewport region");
        assert_eq!(
            region,
            ai_worker::PreviewRegion {
                x: 104,
                y: 104,
                width: 792,
                height: 792,
            }
        );
    }

    #[test]
    fn apply_zoom_at_anchor_rejects_invalid_and_unchanged_zooms() {
        let mut zoom = 8.0;
        let mut pan = Vec2::new(10.0, -5.0);
        assert!(!apply_zoom_at_anchor(
            &mut zoom,
            &mut pan,
            Vec2::ZERO,
            2.0,
            0.05,
            8.0
        ));
        assert!(!apply_zoom_at_anchor(
            &mut zoom,
            &mut pan,
            Vec2::ZERO,
            f32::NAN,
            0.05,
            8.0
        ));
        assert!(!apply_zoom_at_anchor(
            &mut zoom,
            &mut pan,
            Vec2::ZERO,
            -1.5,
            0.05,
            8.0
        ));
        assert_eq!(zoom, 8.0);
        assert_eq!(pan, Vec2::new(10.0, -5.0));
    }

    #[test]
    fn compare_split_hit_zone_covers_wide_line_and_center_handle() {
        assert!(is_near_compare_split(Pos2::new(538.0, 100.0), 500.0, 300.0));
        assert!(!is_near_compare_split(Pos2::new(545.0, 100.0), 500.0, 300.0));
        assert!(is_near_compare_split(Pos2::new(545.0, 300.0), 500.0, 300.0));
        assert!(!is_near_compare_split(Pos2::new(552.0, 300.0), 500.0, 300.0));
    }

    #[test]
    fn unchecked_mask_is_hidden_from_overlay_even_when_populated() {
        let mut mask = MaskLayer {
            id: 1,
            label: "Brush 1".to_string(),
            kind: MaskKind::Brush,
            enabled: false,
            brush_strokes: vec![rawsuite_develop_core::BrushStroke {
                points: vec![[0.5, 0.5]],
                radius: 0.05,
                hardness: 0.75,
                subtract: false,
            }],
            linear_gradient: None,
            radial_gradient: None,
            segmentation: None,
            segmentation_model_id: None,
            invert: false,
            segmentation_feather: 0.0,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            opacity: 1.0,
        };
        assert!(!mask_visible_in_overlay(&mask));
        mask.enabled = true;
        assert!(mask_visible_in_overlay(&mask));
    }

    #[test]
    fn toggle_mask_overlay_visibility_toggles_per_mask_id() {
        let mut hidden = std::collections::HashSet::new();
        assert!(!toggle_mask_overlay_visibility(&mut hidden, 42));
        assert!(hidden.contains(&42));
        assert!(toggle_mask_overlay_visibility(&mut hidden, 42));
        assert!(!hidden.contains(&42));
    }

    #[test]
    fn develop_minimap_pan_centers_selected_normalized_point() {
        let avail = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 800.0));
        let img_size = Vec2::new(2400.0, 1600.0);
        let pan = develop_minimap_pan_for_norm(0.75, 0.25, img_size);
        let img_rect = Rect::from_center_size(avail.center() + pan, img_size);
        let (vis_min, vis_max) = develop_minimap_uv_bounds(avail, img_rect);
        let center_x = (vis_min.x + vis_max.x) * 0.5;
        let center_y = (vis_min.y + vis_max.y) * 0.5;
        assert!((center_x - 0.75).abs() < 1e-4);
        assert!((center_y - 0.25).abs() < 1e-4);

        let tiny = Rect::from_min_size(Pos2::ZERO, Vec2::new(100.0, 100.0));
        assert!(compute_minimap_geometry(tiny, 6000, 4000, 14.0).is_none());
        let big = Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0));
        assert!(compute_minimap_geometry(big, 0, 4000, 14.0).is_none());
        let (card, inner) = compute_minimap_geometry(big, 6000, 4000, 14.0).unwrap();
        assert!(big.contains_rect(card));
        assert!(card.contains_rect(inner));
    }

    #[test]
    fn downsample_segment_path_preserves_endpoints_and_caps_length() {
        let short = vec![[0.1, 0.2], [0.5, 0.5]];
        assert_eq!(downsample_segment_path(&short, 16), short);

        let long: Vec<[f32; 2]> = (0..50).map(|i| [i as f32 / 49.0, 0.5]).collect();
        let sampled = downsample_segment_path(&long, 16);
        assert_eq!(sampled.len(), 16);
        assert_eq!(sampled.first(), long.first());
        assert_eq!(sampled.last(), long.last());
    }

    #[test]
    fn straighten_delta_degrees_levels_near_horizontal_and_vertical_lines() {
        let h_delta = straighten_delta_degrees(Pos2::new(0.0, 0.0), Pos2::new(100.0, 10.0));
        assert!(h_delta > 5.0 && h_delta < 6.0);
        let h_rev = straighten_delta_degrees(Pos2::new(100.0, 10.0), Pos2::new(0.0, 0.0));
        assert!((h_delta - h_rev).abs() < 1e-4);

        let v_delta = straighten_delta_degrees(Pos2::new(10.0, 0.0), Pos2::new(0.0, 100.0));
        assert!(v_delta > 5.0 && v_delta < 6.0);
    }

    #[test]
    fn apply_brush_radius_scroll_scales_and_clamps() {
        let mut r = 0.02;
        assert!(apply_brush_radius_scroll(&mut r, 100.0, 1.0));
        assert!(r > 0.02);

        let before = r;
        assert!(apply_brush_radius_scroll(&mut r, 0.0, 0.8));
        assert!(r < before);

        r = MASK_BRUSH_RADIUS_MAX;
        assert!(!apply_brush_radius_scroll(&mut r, 200.0, 1.0));
        assert!((r - MASK_BRUSH_RADIUS_MAX).abs() < 1e-6);

        r = MASK_BRUSH_RADIUS_MIN;
        assert!(!apply_brush_radius_scroll(&mut r, -200.0, 1.0));
        assert!((r - MASK_BRUSH_RADIUS_MIN).abs() < 1e-6);

        assert!(!apply_brush_radius_scroll(&mut r, 0.0, 1.0));
    }
}
