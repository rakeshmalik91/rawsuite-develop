use super::*;

impl RawSuiteDevelopApp {
    pub(super) fn render_right_inspector(&mut self, ui: &mut egui::Ui) {
        let jump_id = egui::Id::unique("rawsuite_inspector_jump_section");
        let active_tab_id = egui::Id::unique("rawsuite_inspector_active_tab");
        let section_pos_id = egui::Id::unique("rawsuite_inspector_section_positions");
        let collapse_all_id = egui::Id::unique("rawsuite_inspector_collapse_all");
        let accordion_on = self.ui_state.inspector_accordion_mode;
        let collapse_all = ui
            .data(|d| d.get_temp::<bool>(collapse_all_id))
            .unwrap_or(false);
        if collapse_all {
            ui.data_mut(|d| d.remove::<bool>(collapse_all_id));
        }
        let mut pending_jump: Option<&'static str> =
            ui.data(|d| d.get_temp::<&'static str>(jump_id));
        if pending_jump.is_some() {
            ui.data_mut(|d| d.remove::<&'static str>(jump_id));
        }
        if !self.did_initial_inspector_focus && self.loaded.is_some() {
            self.did_initial_inspector_focus = true;
            if pending_jump.is_none() {
                pending_jump = Some(self.initial_inspector_focus_section());
            }
        }
        let strip_w = 32.0;
        let gap_w = 4.0;
        let avail_rect = ui.available_rect_before_wrap();
        // Reserve the panel bounds without pushing a fixed minimum width back to Panel/Window
        // so dragging the resize handle works smoothly in both directions (normal & fullscreen).
        let scroll_w = (avail_rect.width() - strip_w - gap_w).max(60.0);
        let left_rect = egui::Rect::from_min_max(
            avail_rect.min,
            egui::pos2((avail_rect.min.x + scroll_w).max(avail_rect.min.x), avail_rect.max.y),
        );
        let rail_rect = egui::Rect::from_min_max(
            egui::pos2((avail_rect.max.x - strip_w).max(avail_rect.min.x), avail_rect.min.y),
            avail_rect.max,
        );
        let full_h = avail_rect.height().max(40.0);
        let viewport_mid_y = left_rect.center().y;
        ui.data_mut(|d| d.insert_temp::<Vec<(&'static str, f32)>>(section_pos_id, Vec::new()));
        ui.spacing_mut().slider_width = (scroll_w - 260.0).clamp(30.0, 320.0);

        ui.scope_builder(
            egui::UiBuilder::new()
                .max_rect(left_rect)
                .layout(egui::Layout::top_down(egui::Align::Min)),
            |ui| {
        egui::ScrollArea::both()
            .id_salt("rawsuite_right_inspector_scroll")
            .auto_shrink([false, true])
            .wheel_scroll_multiplier(Vec2::new(1.0, 10.0))
            .show(ui, |ui| {
            // In single-section (accordion) mode, jumping via the tab strip collapses all other sections;
            // toggling accordion mode ON collapses all open sections immediately.
            if collapse_all || (accordion_on && pending_jump.is_some()) {
                let target_key = if collapse_all { None } else { pending_jump };
                let all_sections: &[(&str, &str)] = &[
                    ("exif", "sec_exif"),
                    ("crop", "sec_crop"),
                    ("layers", "sec_layers"),
                    ("masks", "sec_masks"),
                    ("develop", "sec_develop"),
                    ("curve", "sec_curve"),
                    ("ai_denoise", "sec_ai_denoise"),
                    ("ai_sharpen", "sec_ai_sharpen"),
                    ("ai_lens_blur", "sec_ai_lens_blur"),
                    ("detail", "sec_detail"),
                    ("export", "sec_export"),
                ];
                for &(k, salt) in all_sections {
                    let is_target = target_key == Some(k);
                    let mut st = egui::collapsing_header::CollapsingState::load_with_default_open(
                        ui.ctx(),
                        ui.make_persistent_id(salt),
                        false,
                    );
                    st.set_open(is_target);
                    st.store(ui.ctx());
                    match k {
                        "exif" => self.ui_state.exif_open = is_target,
                        "crop" => self.ui_state.crop_open = is_target,
                        "layers" => self.ui_state.layers_open = is_target,
                        "masks" => self.ui_state.masks_open = is_target,
                        "curve" => self.ui_state.curve_open = is_target,
                        "ai_denoise" => self.ui_state.ai_denoise_open = is_target,
                        "ai_sharpen" => self.ui_state.ai_sharpen_open = is_target,
                        "ai_lens_blur" => self.ui_state.ai_lens_blur_open = is_target,
                        "detail" => self.ui_state.detail_open = is_target,
                        "export" => self.ui_state.export_open = is_target,
                        _ => {}
                    }
                }
                self.ui_state_dirty = true;
            }
            // Histogram
            ui.heading("Histogram");
            if let Some(loaded) = &self.loaded {
                draw_histogram(ui, &loaded.histogram);
            } else {
                ui.label(RichText::new("No image loaded").weak());
            }

            ui.add_space(6.0);
            // EXIF & Performance telemetry
            if let Some(loaded) = &self.loaded {
                let file_name = loaded
                    .path
                    .file_name()
                    .map(|n| n.to_string_lossy())
                    .unwrap_or_default();
                if !file_name.is_empty() {
                    ui.label(RichText::new(file_name.as_ref()).strong().size(12.0))
                        .on_hover_text(loaded.path.display().to_string());
                }
                let m = &loaded.raw.metadata;
                let cam = format!("{} {}", m.camera_make, m.camera_model).trim().to_string();
                ui.label(RichText::new(if cam.is_empty() { "Unknown Camera".into() } else { cam }).strong().size(12.0));
                if let Some(lens) = &m.lens {
                    ui.label(RichText::new(lens).weak().size(11.0));
                }
                ui.label(
                    RichText::new(format!(
                        "{}×{} (proxy {}×{}) | ISO {} · {} · {}",
                        loaded.raw.width,
                        loaded.raw.height,
                        loaded.proxy_w,
                        loaded.proxy_h,
                        m.iso.map_or("-".into(), |v| v.to_string()),
                        m.shutter_speed.as_deref().unwrap_or("-"),
                        m.aperture.map_or("-".into(), |v| format!("f/{v:.1}")),
                    ))
                    .weak()
                    .size(11.0),
                );
                if let (Some(dec), Some(gpu)) = (self.last_decode_ms, self.last_gpu_ms) {
                    ui.label(
                        RichText::new(format!("Decode: {dec:.1} ms | GPU pass: {gpu:.2} ms"))
                            .weak()
                            .size(11.0),
                    );
                }
            }

            inspector_section_gap_jump(ui, "exif", pending_jump == Some("exif"));
            let mut hdr_exif = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_exif"),
                self.ui_state.exif_open,
            );
            if pending_jump == Some("exif") {
                hdr_exif.set_open(true);
                hdr_exif.store(ui.ctx());
                self.ui_state.exif_open = true;
                self.ui_state_dirty = true;
            }
            let hdr_exif = hdr_exif.show_header(ui, |ui| {
                section_header_with_indicators(ui, "EXIF / Metadata", None, None, None)
            });
            if hdr_exif.is_open() != self.ui_state.exif_open {
                self.ui_state.exif_open = hdr_exif.is_open();
                self.ui_state_dirty = true;
            }
            hdr_exif.body(|ui| {
                if let Some(loaded) = &self.loaded {
                    let m = &loaded.raw.metadata;
                    egui::CollapsingHeader::new(RichText::new("Summary").strong().size(11.5))
                        .id_salt("exif_grp_summary")
                        .default_open(true)
                        .show(ui, |ui| {
                            egui::Grid::new("exif_metadata_summary_grid")
                                .num_columns(2)
                                .spacing([10.0, 3.0])
                                .striped(true)
                                .show(ui, |ui| {
                                    let mut row = |k: &str, v: String| {
                                        ui.label(RichText::new(k).weak().size(11.0));
                                        ui.label(RichText::new(v).size(11.0));
                                        ui.end_row();
                                    };
                                    if let Some(name) = loaded.path.file_name().and_then(|n| n.to_str()) {
                                        row("File", name.to_string());
                                    }
                                    row(
                                        "Dimensions",
                                        format!("{} × {} px", loaded.raw.width, loaded.raw.height),
                                    );
                                    let cam = format!("{} {}", m.camera_make, m.camera_model)
                                        .trim()
                                        .to_string();
                                    if !cam.is_empty() {
                                        row("Camera", cam);
                                    }
                                    if let Some(lens) = &m.lens {
                                        row("Lens", lens.clone());
                                    }
                                    if let Some(fl) = m.focal_length {
                                        row("Focal Length", format!("{fl:.1} mm"));
                                    }
                                    if let Some(ap) = m.aperture {
                                        row("Aperture", format!("f/{ap:.1}"));
                                    }
                                    if let Some(shutter) = &m.shutter_speed {
                                        row("Shutter", shutter.clone());
                                    }
                                    if let Some(iso) = m.iso {
                                        row("ISO", iso.to_string());
                                    }
                                    if let Some(dt) = m.date_taken {
                                        row("Date Taken", dt.format("%Y-%m-%d %H:%M:%S UTC").to_string());
                                    }
                                    if let Some(fp) = &m.focus_point {
                                        row("Focus Point", format!("({:.3}, {:.3})", fp.norm_x, fp.norm_y));
                                    }
                                    row(
                                        "WB Coeffs",
                                        format!(
                                            "[{:.3}, {:.3}, {:.3}]",
                                            loaded.raw.wb_coeffs[0],
                                            loaded.raw.wb_coeffs[1],
                                            loaded.raw.wb_coeffs[2]
                                        ),
                                    );
                                });
                        });

                    let mut camera_tags = Vec::new();
                    let mut exposure_tags = Vec::new();
                    let mut image_tags = Vec::new();
                    let mut other_tags = Vec::new();
                    for (k, v) in &m.exif_fields {
                        let kl = k.to_ascii_lowercase();
                        if kl.contains("make")
                            || kl.contains("model")
                            || kl.contains("lens")
                            || kl.contains("focal")
                            || kl.contains("software")
                            || kl.contains("serial")
                            || kl.contains("firmware")
                            || kl.contains("body")
                        {
                            camera_tags.push((k.as_str(), v.as_str()));
                        } else if kl.contains("exposure")
                            || kl.contains("fnumber")
                            || kl.contains("aperture")
                            || kl.contains("shutter")
                            || kl.contains("iso")
                            || kl.contains("sensitivity")
                            || kl.contains("metering")
                            || kl.contains("whitebalance")
                            || kl.contains("flash")
                            || kl.contains("gain")
                            || kl.contains("contrast")
                            || kl.contains("saturation")
                            || kl.contains("sharpness")
                            || kl.contains("lightsource")
                            || kl.contains("scene")
                            || kl.contains("brightness")
                        {
                            exposure_tags.push((k.as_str(), v.as_str()));
                        } else if kl.contains("width")
                            || kl.contains("length")
                            || kl.contains("bits")
                            || kl.contains("compression")
                            || kl.contains("color")
                            || kl.contains("photometric")
                            || kl.contains("orientation")
                            || kl.contains("resolution")
                            || kl.contains("samples")
                            || kl.contains("planar")
                            || kl.contains("cfa")
                            || kl.contains("tile")
                            || kl.contains("strip")
                        {
                            image_tags.push((k.as_str(), v.as_str()));
                        } else {
                            other_tags.push((k.as_str(), v.as_str()));
                        }
                    }

                    for (group_id, title, rows) in [
                        ("exif_grp_camera", "Camera & Lens", camera_tags),
                        ("exif_grp_exposure", "Exposure & Metering", exposure_tags),
                        ("exif_grp_image", "Image & Color", image_tags),
                        ("exif_grp_other", "Date, GPS & Other", other_tags),
                    ] {
                        if rows.is_empty() {
                            continue;
                        }
                        egui::CollapsingHeader::new(
                            RichText::new(format!("{title} ({})", rows.len()))
                                .strong()
                                .size(11.5),
                        )
                        .id_salt(group_id)
                        .default_open(false)
                        .show(ui, |ui| {
                            egui::Grid::new(format!("{group_id}_grid"))
                                .num_columns(2)
                                .spacing([10.0, 3.0])
                                .striped(true)
                                .show(ui, |ui| {
                                    for (k, v) in rows {
                                        ui.label(RichText::new(k).weak().size(11.0));
                                        ui.label(RichText::new(v).size(11.0));
                                        ui.end_row();
                                    }
                                });
                        });
                    }
                } else {
                    ui.label(RichText::new("No image loaded").weak().size(11.0));
                }
            });

            inspector_section_gap_jump(ui, "crop", pending_jump == Some("crop"));
            let crop_edited = self.doc.crop != CropParams::default();
            let mut hdr_crop = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_crop"),
                self.ui_state.crop_open,
            );
            if pending_jump == Some("crop") {
                hdr_crop.set_open(true);
                hdr_crop.store(ui.ctx());
                self.ui_state.crop_open = true;
                self.ui_state_dirty = true;
            }
            let hdr_crop = hdr_crop.show_header(ui, |ui| {
                section_header_with_indicators(
                    ui,
                    "Crop & Rotate",
                    crop_edited.then_some("• Edited"),
                    None,
                    None,
                )
            });
            if hdr_crop.is_open() != self.ui_state.crop_open {
                self.ui_state.crop_open = hdr_crop.is_open();
                self.ui_state_dirty = true;
            }
            hdr_crop.body(|ui| {
                if self.ui_state.view_mode == UiViewMode::SplitCompare {
                    let mut compare_match_crop = self.ui_state.compare_match_crop;
                    if ui
                        .checkbox(&mut compare_match_crop, "Match crop & rotation in Before")
                        .on_hover_text(
                            "When off, Before shows the uncropped, unrotated original for comparison.",
                        )
                        .changed()
                    {
                        self.ui_state.compare_match_crop = compare_match_crop;
                        self.ui_state_dirty = true;
                        if let Some(loaded) = &mut self.loaded {
                            loaded.dirty_gpu = true;
                        }
                    }
                }

                ui.horizontal(|ui| {
                    let label = if self.crop_mode {
                        (
                            self.icons.image("check", 14.0, Color32::WHITE),
                            RichText::new(" Done Cropping"),
                        )
                    } else {
                        (
                            self.icons.image("crop", 14.0, Color32::WHITE),
                            RichText::new(" Interactive Crop"),
                        )
                    };
                    if ui.selectable_label(self.crop_mode, label).clicked() {
                        self.crop_mode = !self.crop_mode;
                        if self.crop_mode {
                            self.cage_transform_mode = false;
                            self.cage_drag = None;
                            self.straighten_mode = false;
                            self.straighten_drag = None;
                        }
                        self.crop_drag = None;
                        self.crop_drag_aspect = None;
                        if self.crop_mode && self.doc.crop.region.is_none() {
                            self.doc.crop.region = Some(rawsuite_develop_core::CropRegion::default());
                        }
                        if let Some(loaded) = &mut self.loaded {
                            loaded.dirty_gpu = true;
                        }
                    }
                    let cage_label = if self.cage_transform_mode {
                        (
                            self.icons.image("check", 14.0, Color32::WHITE),
                            RichText::new(" Done Cage"),
                        )
                    } else {
                        (
                            self.icons.image("layers", 14.0, Color32::WHITE),
                            RichText::new(" Cage Transform"),
                        )
                    };
                    if ui
                        .selectable_label(self.cage_transform_mode, cage_label)
                        .on_hover_text(
                            "Interactive visual cage: drag corners to scale, edges to shear/warp, top handle to rotate",
                        )
                        .clicked()
                    {
                        self.cage_transform_mode = !self.cage_transform_mode;
                        self.cage_drag = None;
                        if self.cage_transform_mode {
                            self.crop_mode = false;
                            self.crop_drag = None;
                            self.crop_drag_aspect = None;
                            self.straighten_mode = false;
                            self.straighten_drag = None;
                        }
                    }
                    if ui.button("Reset Crop").clicked() {
                        self.reset_crop();
                    }
                });

                ui.horizontal(|ui| {
                    ui.label(RichText::new("Transform").strong().size(11.5));
                    if ui.small_button("Reset Transform").clicked() {
                        self.doc.crop.scale_x = 1.0;
                        self.doc.crop.scale_y = 1.0;
                        self.doc.crop.shear_x = 0.0;
                        self.doc.crop.shear_y = 0.0;
                        self.doc.crop.rotation_degrees = 0.0;
                        self.constrain_crop_to_image();
                        self.crop_fit_pending = true;
                        self.mark_dirty_and_push_history_labeled(None, Some("Reset Transform"));
                    }
                });
                if ui
                    .checkbox(
                        &mut self.ui_state.constrain_crop_to_image,
                        "Constrain crop to image after transforms",
                    )
                    .changed()
                {
                    self.ui_state_dirty = true;
                    self.constrain_crop_to_image();
                    self.crop_fit_pending = true;
                }
                self.crop_slider_f32(ui, "Scale X", "transform_scale_x", 0.5..=2.0, 1.0, |c| {
                    &mut c.scale_x
                });
                self.crop_slider_f32(ui, "Scale Y", "transform_scale_y", 0.5..=2.0, 1.0, |c| {
                    &mut c.scale_y
                });
                self.crop_slider_f32(ui, "Shear X", "transform_shear_x", -0.5..=0.5, 0.0, |c| {
                    &mut c.shear_x
                });
                self.crop_slider_f32(ui, "Shear Y", "transform_shear_y", -0.5..=0.5, 0.0, |c| {
                    &mut c.shear_y
                });

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label("Rotate:");
                    if ui.button((
                            self.icons.image("refresh_cw", 14.0, Color32::WHITE),
                            RichText::new(" -90°"),
                        ))
                        .clicked()
                    {
                        self.doc.crop.rotation_degrees -= 90.0;
                        self.constrain_crop_to_image();
                        self.crop_fit_pending = true;
                        self.mark_dirty_and_push_history(None);
                    }
                    if ui.button((
                            self.icons.image("refresh_cw", 14.0, Color32::WHITE),
                            RichText::new(" +90°"),
                        ))
                        .clicked()
                    {
                        self.doc.crop.rotation_degrees += 90.0;
                        self.constrain_crop_to_image();
                        self.crop_fit_pending = true;
                        self.mark_dirty_and_push_history(None);
                    }
                    let level_label = if self.straighten_mode {
                        (
                            self.icons.image("check", 14.0, Color32::WHITE),
                            RichText::new(" Cancel Level"),
                        )
                    } else {
                        (
                            self.icons.image("sliders", 14.0, Color32::WHITE),
                            RichText::new(" Level"),
                        )
                    };
                    if ui
                        .selectable_label(self.straighten_mode, level_label)
                        .on_hover_text("Draw a line along a horizon or vertical edge to level the image")
                        .clicked()
                    {
                        self.straighten_mode = !self.straighten_mode;
                        self.straighten_drag = None;
                        if self.straighten_mode {
                            self.crop_mode = false;
                            self.crop_drag = None;
                            self.cage_transform_mode = false;
                            self.cage_drag = None;
                        }
                    }
                });

                let mut rot = self.doc.crop.rotation_degrees;
                let resp = ui.add(
                    egui::Slider::new(&mut rot, -180.0..=180.0)
                        .text("Angle °")
                        .fixed_decimals(1),
                );
                let slider_interacted =
                    resp.dragged() || resp.clicked() || resp.has_focus() || resp.lost_focus();
                if resp.double_clicked() {
                    self.doc.crop.rotation_degrees = 0.0;
                    self.constrain_crop_to_image();
                    self.crop_fit_pending = true;
                    self.mark_dirty_and_push_history_labeled(None, Some("Reset Rotation"));
                } else if resp.changed() && slider_interacted {
                    if self.active_drag_group.as_deref() != Some("rotation") {
                        self.rotation_drag_start_region = Some(self.doc.crop.region.clone());
                    }
                    if let Some(start_region) = &self.rotation_drag_start_region {
                        self.doc.crop.region = start_region.clone();
                    }
                    self.doc.crop.rotation_degrees = rot;
                    self.constrain_crop_to_image();
                    self.mark_dirty_and_push_history(Some("rotation"));
                }
                if resp.drag_stopped() {
                    let crop_before_clamp = self.doc.crop.clone();
                    self.constrain_crop_to_image();
                    if self.doc.crop != crop_before_clamp {
                        self.mark_dirty_and_push_history(Some("rotation"));
                    }
                    if self.active_drag_group.as_deref() == Some("rotation") {
                        self.crop_fit_pending = true;
                    }
                    self.end_drag_if_any();
                }

                ui.horizontal_wrapped(|ui| {
                    ui.label("Aspect:");
                    let original_ratio = self.loaded.as_ref().map(|l| {
                        let mut a = l.proxy_w.max(1);
                        let mut b = l.proxy_h.max(1);
                        while b != 0 {
                            let t = a % b;
                            a = b;
                            b = t;
                        }
                        let g = a.max(1);
                        (l.proxy_w.max(1) / g, l.proxy_h.max(1) / g)
                    });
                    for (name, ratio) in [
                        ("Free", None),
                        ("Original", original_ratio),
                        ("1:1", Some((1, 1))),
                        ("3:2", Some((3, 2))),
                        ("4:3", Some((4, 3))),
                        ("16:9", Some((16, 9))),
                        ("5:4", Some((5, 4))),
                    ] {
                        if name == "Original" && ratio.is_none() {
                            continue;
                        }
                        let active = self.doc.crop.aspect_ratio == ratio;
                        if ui.selectable_label(active, name).clicked() {
                            self.doc.crop.aspect_ratio = ratio;
                            if let Some((rw, rh)) = ratio {
                                let img_aspect = self
                                    .loaded
                                    .as_ref()
                                    .map(|l| l.proxy_w as f32 / l.proxy_h.max(1) as f32)
                                    .unwrap_or(1.5);
                                let target_norm_ratio = (rw as f32 / rh as f32) / img_aspect;
                                let mut r = self.doc.crop.region.clone().unwrap_or_default();
                                let cx = r.x + r.width * 0.5;
                                let cy = r.y + r.height * 0.5;
                                let mut w = r.width;
                                let mut h = w / target_norm_ratio;
                                if h > 1.0 {
                                    h = 1.0;
                                    w = h * target_norm_ratio;
                                }
                                if w > 1.0 {
                                    w = 1.0;
                                    h = w / target_norm_ratio;
                                }
                                r.width = w.clamp(0.05, 1.0);
                                r.height = h.clamp(0.05, 1.0);
                                r.x = (cx - r.width * 0.5).clamp(0.0, 1.0 - r.width);
                                r.y = (cy - r.height * 0.5).clamp(0.0, 1.0 - r.height);
                                self.doc.crop.region = Some(r);
                                self.crop_fit_pending = true;
                                self.mark_dirty_and_push_history(None);
                            }
                        }
                    }
                    if ui
                        .small_button(self.icons.image("swap", 12.0, Color32::WHITE))
                        .on_hover_text("Swap crop orientation (Landscape / Portrait)")
                        .clicked()
                    {
                        if let Some((rw, rh)) = self.doc.crop.aspect_ratio {
                            self.doc.crop.aspect_ratio = Some((rh, rw));
                        }
                        let img_aspect = self
                            .loaded
                            .as_ref()
                            .map(|l| l.proxy_w as f32 / l.proxy_h.max(1) as f32)
                            .unwrap_or(1.5);
                        let mut r = self.doc.crop.region.clone().unwrap_or_default();
                        let cx = r.x + r.width * 0.5;
                        let cy = r.y + r.height * 0.5;
                        let cur_px_aspect = (r.width * img_aspect) / r.height.max(1e-4);
                        let new_norm_ratio = (1.0 / cur_px_aspect) / img_aspect;
                        let mut w = r.height;
                        let mut h = w / new_norm_ratio;
                        if h > 1.0 {
                            h = 1.0;
                            w = h * new_norm_ratio;
                        }
                        if w > 1.0 {
                            w = 1.0;
                            h = w / new_norm_ratio;
                        }
                        r.width = w.clamp(0.05, 1.0);
                        r.height = h.clamp(0.05, 1.0);
                        r.x = (cx - r.width * 0.5).clamp(0.0, 1.0 - r.width);
                        r.y = (cy - r.height * 0.5).clamp(0.0, 1.0 - r.height);
                        self.doc.crop.region = Some(r);
                        self.crop_fit_pending = true;
                        self.mark_dirty_and_push_history(None);
                    }
                });

                let mut region = self.doc.crop.region.clone().unwrap_or_default();
                let mut crop_changed = false;
                let mut crop_stopped = false;
                for (label, val, range) in [
                    ("Crop Left", &mut region.x, 0.0..=0.8),
                    ("Crop Top", &mut region.y, 0.0..=0.8),
                    ("Crop Width", &mut region.width, 0.1..=1.0),
                    ("Crop Height", &mut region.height, 0.1..=1.0),
                ] {
                    let r = ui.add(egui::Slider::new(val, range).text(label));
                    if r.changed() {
                        crop_changed = true;
                    }
                    if r.drag_stopped() {
                        crop_stopped = true;
                    }
                }
                if crop_changed {
                    region.width = region.width.min(1.0 - region.x).max(0.05);
                    region.height = region.height.min(1.0 - region.y).max(0.05);
                    self.doc.crop.region = Some(region);
                    self.mark_dirty_and_push_history(Some("crop"));
                }
                if crop_stopped {
                    self.crop_fit_pending = true;
                    self.end_drag_if_any();
                }
            });
            self.doc.ensure_layers();
            self.ensure_selected_layer();
            let active_layers_count = self.doc.layers.iter().filter(|l| l.enabled).count();
            let layers_badge = if active_layers_count > 0 {
                Some(format!("• {active_layers_count} active"))
            } else {
                None
            };
            inspector_section_gap_jump(ui, "layers", pending_jump == Some("layers"));
            let mut hdr_layers = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_layers"),
                self.ui_state.layers_open,
            );
            if pending_jump == Some("layers") {
                hdr_layers.set_open(true);
                hdr_layers.store(ui.ctx());
                self.ui_state.layers_open = true;
                self.ui_state_dirty = true;
            }
            let hdr_layers = hdr_layers.show_header(ui, |ui| {
                section_header_with_indicators(
                    ui,
                    "Layers",
                    layers_badge.as_deref(),
                    None,
                    None,
                )
            });
            if hdr_layers.is_open() != self.ui_state.layers_open {
                self.ui_state.layers_open = hdr_layers.is_open();
                self.ui_state_dirty = true;
            }
            hdr_layers.body(|ui| self.render_layers_editor(ui));
            let selected_layer_label = self
                .selected_layer_index()
                .map(|i| self.doc.layers[i].label.clone());
            let selected_layer_masks_count = self.selected_layer_mask_ids().len();
            let masks_badge = match (&selected_layer_label, selected_layer_masks_count) {
                (Some(lname), n) if n > 0 => Some(format!("• {lname} · {n} active")),
                (Some(lname), 0) if !self.doc.masks.is_empty() => {
                    Some(format!("• {lname} · {} total", self.doc.masks.len()))
                }
                (Some(lname), _) => Some(format!("• {lname}")),
                (None, n) if n > 0 => Some(format!("• {n} active")),
                (None, _) if !self.doc.masks.is_empty() => {
                    Some(format!("• {} total", self.doc.masks.len()))
                }
                (None, _) => None,
            };
            inspector_section_gap_jump(ui, "masks", pending_jump == Some("masks"));
            let mut hdr_masks = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_masks"),
                self.ui_state.masks_open,
            );
            if pending_jump == Some("masks") {
                hdr_masks.set_open(true);
                hdr_masks.store(ui.ctx());
                self.ui_state.masks_open = true;
                self.ui_state_dirty = true;
            }
            let hdr_masks = hdr_masks.show_header(ui, |ui| {
                section_header_with_indicators(
                    ui,
                    "Masks",
                    masks_badge.as_deref(),
                    None,
                    None,
                )
            });
            if hdr_masks.is_open() != self.ui_state.masks_open {
                self.ui_state.masks_open = hdr_masks.is_open();
                self.ui_state_dirty = true;
            }
            hdr_masks.body(|ui| self.render_masks_editor(ui));
            let (mask_badge, mask_badge_tip) =
                self.layer_mask_badge(self.active_develop_layer_index());
            let editing_banner: Option<(String, Color32)> =
                self.active_develop_layer_index().map(|dev_idx| {
                    let dev_label = &self.doc.layers[dev_idx].label;
                    let checked_mask_names: Vec<String> = self.doc.layers[dev_idx]
                        .mask_ids
                        .iter()
                        .filter_map(|id| {
                            self.doc
                                .masks
                                .iter()
                                .find(|m| m.id == *id)
                                .map(|m| m.label.clone())
                        })
                        .collect();
                    if checked_mask_names.is_empty() {
                        (
                            format!("Editing: {dev_label} · Whole Image"),
                            Color32::from_rgb(148, 163, 184),
                        )
                    } else {
                        (
                            format!("Editing: {dev_label} · {}", checked_mask_names.join(", ")),
                            Color32::from_rgb(134, 239, 172),
                        )
                    }
                });

            let dev_snapshot = self.active_develop_params().clone();
            let wb_edited = dev_snapshot.white_balance != rawsuite_develop_core::WhiteBalance::default();
            let light_edited = dev_snapshot.exposure.abs() > 1e-4
                || dev_snapshot.contrast.abs() > 1e-3
                || dev_snapshot.highlights.abs() > 1e-3
                || dev_snapshot.shadows.abs() > 1e-3
                || dev_snapshot.whites.abs() > 1e-3
                || dev_snapshot.blacks.abs() > 1e-3;
            let color_edited =
                dev_snapshot.saturation.abs() > 1e-3 || dev_snapshot.vibrance.abs() > 1e-3;
            let develop_edited = wb_edited || light_edited || color_edited;
            let curve_edited = dev_snapshot.tone_curve != default_tone_curve();
            let detail_edited = dev_snapshot.clarity.abs() > 1e-3
                || dev_snapshot.dehaze.abs() > 1e-3
                || dev_snapshot.sharpen.abs() > 1e-3
                || dev_snapshot.denoise.abs() > 1e-3
                || dev_snapshot.blur.abs() > 1e-3
                || dev_snapshot.texture.abs() > 1e-3
                || (dev_snapshot.sharpen_radius - 1.0).abs() > 1e-3
                || (dev_snapshot.texture_radius - 2.0).abs() > 1e-3
                || (dev_snapshot.clarity_radius - 3.5).abs() > 1e-3
                || dev_snapshot.grain.abs() > 1e-3
                || dev_snapshot.color_grain.abs() > 1e-3
                || dev_snapshot.vignette.abs() > 1e-3;

            inspector_section_gap_jump(ui, "develop", pending_jump == Some("develop"));
            let mut hdr_develop = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_develop"),
                self.ui_state.wb_open
                    || self.ui_state.light_open
                    || self.ui_state.color_open
                    || self.ui_state.presets_open,
            );
            if pending_jump == Some("develop") {
                hdr_develop.set_open(true);
                hdr_develop.store(ui.ctx());
            }
            let hdr_develop = hdr_develop.show_header(ui, |ui| {
                section_header_with_indicators(
                    ui,
                    "Develop",
                    develop_edited.then_some("• Edited"),
                    mask_badge.as_deref(),
                    mask_badge_tip.as_deref(),
                )
            });
            hdr_develop.body(|ui| {
                if let Some((banner, banner_color)) = &editing_banner {
                    ui.label(RichText::new(banner).size(11.0).color(*banner_color));
                    ui.add_space(4.0);
                }
                let hdr_presets = egui::collapsing_header::CollapsingState::load_with_default_open(
                    ui.ctx(),
                    ui.make_persistent_id("sec_presets"),
                    self.ui_state.presets_open,
                )
                .show_header(ui, |ui| {
                    section_header_with_indicators(ui, "Presets", None, None, None)
                });
            if hdr_presets.is_open() != self.ui_state.presets_open {
                self.ui_state.presets_open = hdr_presets.is_open();
                self.ui_state_dirty = true;
            }
            hdr_presets.body(|ui| {
                ui.horizontal_wrapped(|ui| {
                    for (name, preset) in builtin_presets() {
                        if ui.button(name).clicked() {
                            self.apply_develop_edit(|d| *d = preset.clone());
                            self.mark_dirty_and_push_history(None);
                        }
                    }
                });
            });
            ui.add_space(4.0);
            let hdr_wb = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_wb"),
                self.ui_state.wb_open,
            )
            .show_header(ui, |ui| {
                section_header_with_indicators(
                    ui,
                    "White Balance",
                    wb_edited.then_some("• Edited"),
                    None,
                    None,
                )
            });
            if hdr_wb.is_open() != self.ui_state.wb_open {
                self.ui_state.wb_open = hdr_wb.is_open();
                self.ui_state_dirty = true;
            }
            hdr_wb.body(|ui| {
                self.slider_f32(ui, "Temp (K)", "wb_temp", 2000.0..=12000.0, 5500.0, |d| {
                    &mut d.white_balance.temperature
                });
                self.slider_f32(ui, "Tint", "wb_tint", -150.0..=150.0, 0.0, |d| {
                    &mut d.white_balance.tint
                });
            });

            ui.add_space(4.0);
            let hdr_light = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_light"),
                self.ui_state.light_open,
            )
            .show_header(ui, |ui| {
                section_header_with_indicators(
                    ui,
                    "Light",
                    light_edited.then_some("• Edited"),
                    None,
                    None,
                )
            });
            if hdr_light.is_open() != self.ui_state.light_open {
                self.ui_state.light_open = hdr_light.is_open();
                self.ui_state_dirty = true;
            }
            hdr_light.body(|ui| {
                self.slider_f32(ui, "Exposure (EV)", "exposure", -5.0..=5.0, 0.0, |d| {
                    &mut d.exposure
                });
                self.slider_f32(ui, "Contrast", "contrast", -100.0..=100.0, 0.0, |d| {
                    &mut d.contrast
                });
                self.slider_f32(ui, "Highlights", "highlights", -100.0..=100.0, 0.0, |d| {
                    &mut d.highlights
                });
                self.slider_f32(ui, "Shadows", "shadows", -100.0..=100.0, 0.0, |d| {
                    &mut d.shadows
                });
                self.slider_f32(ui, "Whites", "whites", -100.0..=100.0, 0.0, |d| {
                    &mut d.whites
                });
                self.slider_f32(ui, "Blacks", "blacks", -100.0..=100.0, 0.0, |d| {
                    &mut d.blacks
                });
            });

            ui.add_space(4.0);
            let hdr_color = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_color"),
                self.ui_state.color_open,
            )
            .show_header(ui, |ui| {
                section_header_with_indicators(
                    ui,
                    "Color & Tone Mapping",
                    color_edited.then_some("• Edited"),
                    None,
                    None,
                )
            });
            if hdr_color.is_open() != self.ui_state.color_open {
                self.ui_state.color_open = hdr_color.is_open();
                self.ui_state_dirty = true;
            }
            hdr_color.body(|ui| {
                self.slider_f32(ui, "Saturation", "saturation", -100.0..=100.0, 0.0, |d| {
                    &mut d.saturation
                });
                self.slider_f32(ui, "Vibrance", "vibrance", -100.0..=100.0, 0.0, |d| {
                    &mut d.vibrance
                });

                ui.horizontal(|ui| {
                    ui.label("Tone Mapper:");
                    let prev = self.doc.tone_mapper;
                    egui::ComboBox::from_id_salt("tone_mapper_combo")
                        .selected_text(format!("{:?}", self.doc.tone_mapper))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.doc.tone_mapper, ToneMapperChoice::AgX, "AgX");
                            ui.selectable_value(
                                &mut self.doc.tone_mapper,
                                ToneMapperChoice::Sigmoid,
                                "Sigmoid",
                            );
                            ui.selectable_value(
                                &mut self.doc.tone_mapper,
                                ToneMapperChoice::Neutral,
                                "Neutral",
                            );
                        });
                    if self.doc.tone_mapper != prev {
                        self.mark_dirty_and_push_history(None);
                    }
                });

                ui.horizontal(|ui| {
                    ui.label("Working Space:");
                    let prev_ws = self.settings.working_space;
                    egui::ComboBox::from_id_salt("working_space_combo")
                        .selected_text(format!("{:?}", self.settings.working_space))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.settings.working_space,
                                WorkingColorSpace::LinearRec2020,
                                "Linear Rec.2020",
                            );
                            ui.selectable_value(
                                &mut self.settings.working_space,
                                WorkingColorSpace::ACEScg,
                                "ACEScg",
                            );
                        });
                    if self.settings.working_space != prev_ws {
                        if let Some(loaded) = &mut self.loaded {
                            loaded.dirty_gpu = true;
                        }
                        let _ = save_settings(&self.app_paths, &self.settings);
                    }
                });
            });
            ui.add_space(6.0);
            let any_checked = self.has_checked_masks();
            let reset_label = if any_checked {
                "Reset Active Layer"
            } else {
                "Reset All Develop"
            };
            if ui.button(reset_label).clicked() {
                if any_checked {
                    if let Some(idx) = self.active_develop_layer_index()
                        && let EditLayerKind::Develop(dev) = &mut self.doc.layers[idx].kind
                    {
                        *dev = DevelopParams::default();
                    }
                    self.sync_legacy_from_layers();
                    self.mark_dirty_and_push_history_labeled(None, Some("Reset Layer"));
                } else {
                    self.doc.develop = DevelopParams::default();
                    self.doc.crop = CropParams::default();
                    self.doc.tone_mapper = self.default_tone_mapper_for_current();
                    self.doc.layers.clear();
                    self.doc.ensure_layers();
                    self.ensure_selected_layer();
                    self.crop_fit_pending = true;
                    self.mark_dirty_and_push_history_labeled(None, Some("Reset All Develop"));
                }
            }
            });
            inspector_section_gap_jump(ui, "curve", pending_jump == Some("curve"));
            let mut hdr_curve = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_curve"),
                self.ui_state.curve_open,
            );
            if pending_jump == Some("curve") {
                hdr_curve.set_open(true);
                hdr_curve.store(ui.ctx());
                self.ui_state.curve_open = true;
                self.ui_state_dirty = true;
            }
            let hdr_curve = hdr_curve.show_header(ui, |ui| {
                section_header_with_indicators(
                    ui,
                    "Tone Curve",
                    curve_edited.then_some("• Edited"),
                    mask_badge.as_deref(),
                    mask_badge_tip.as_deref(),
                )
            });
            if hdr_curve.is_open() != self.ui_state.curve_open {
                self.ui_state.curve_open = hdr_curve.is_open();
                self.ui_state_dirty = true;
            }
            hdr_curve.body(|ui| {
                self.render_tone_curve_editor(ui);
            });
            if cfg!(feature = "ai-denoise") {
            let ai_denoise_layers: Vec<(usize, u64, String, bool)> = self
                .doc
                .layers
                .iter()
                .enumerate()
                .filter_map(|(idx, l)| match &l.kind {
                    EditLayerKind::AiDenoise(ai) => {
                        Some((idx, l.id, l.label.clone(), l.enabled && ai.enabled))
                    }
                    _ => None,
                })
                .collect();
            let active_denoise_count = ai_denoise_layers.iter().filter(|x| x.3).count();
            let denoise_status_badge = if active_denoise_count > 1 {
                Some(format!("• {active_denoise_count} ON"))
            } else if active_denoise_count == 1 {
                Some("• ON".to_string())
            } else {
                None
            };
            let target_denoise_idx = ai_denoise_layers
                .iter()
                .find(|(_, id, _, _)| Some(*id) == self.selected_layer_id)
                .or_else(|| ai_denoise_layers.first())
                .map(|(idx, _, _, _)| *idx);
            let (denoise_mask_badge, denoise_mask_tip) =
                self.layer_mask_badge(target_denoise_idx);
            inspector_section_gap_jump(ui, "ai_denoise", pending_jump == Some("ai_denoise"));
            let mut hdr_ai = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_ai_denoise"),
                self.ui_state.ai_denoise_open,
            );
            if pending_jump == Some("ai_denoise") {
                hdr_ai.set_open(true);
                hdr_ai.store(ui.ctx());
                self.ui_state.ai_denoise_open = true;
                self.ui_state_dirty = true;
            }
            let hdr_ai = hdr_ai.show_header(ui, |ui| {
                section_header_with_indicators(
                    ui,
                    "AI Denoise",
                    denoise_status_badge.as_deref(),
                    denoise_mask_badge.as_deref(),
                    denoise_mask_tip.as_deref(),
                )
            });
            if hdr_ai.is_open() != self.ui_state.ai_denoise_open {
                self.ui_state.ai_denoise_open = hdr_ai.is_open();
                self.ui_state_dirty = true;
            }
            hdr_ai.body(|ui| {
                ui.label(
                    RichText::new("Processed before the GPU color pipeline")
                        .weak()
                        .size(10.5),
                );

                let has_image = self.loaded.is_some();
                if ai_denoise_layers.len() > 1 {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Layer:").weak().size(11.0));
                        for &(_, lid, ref llabel, lactive) in &ai_denoise_layers {
                            let is_sel =
                                Some(lid) == target_denoise_idx.map(|i| self.doc.layers[i].id);
                            let txt = if lactive {
                                format!("{llabel} •")
                            } else {
                                llabel.clone()
                            };
                            if ui.selectable_label(is_sel, txt).clicked() {
                                self.selected_layer_id = Some(lid);
                            }
                        }
                    });
                }

                let mut enabled = target_denoise_idx
                    .and_then(|idx| match &self.doc.layers[idx].kind {
                        EditLayerKind::AiDenoise(ai) => {
                            Some(self.doc.layers[idx].enabled && ai.enabled)
                        }
                        _ => None,
                    })
                    .unwrap_or(false);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(has_image, egui::Checkbox::new(&mut enabled, "Enable AI Denoise"))
                        .changed()
                    {
                        if let Some(idx) = target_denoise_idx {
                            self.doc.layers[idx].enabled = enabled;
                            if let EditLayerKind::AiDenoise(ai) = &mut self.doc.layers[idx].kind {
                                ai.enabled = enabled;
                            }
                            self.selected_layer_id = Some(self.doc.layers[idx].id);
                        } else if enabled {
                            self.add_ai_denoise_layer(None, true);
                        }
                        self.ai_denoise_auto_note = None;
                        self.sync_legacy_from_layers();
                        self.mark_dirty_and_push_history(None);
                    }
                    if ui
                        .add_enabled(has_image, egui::Button::new("Auto").small())
                        .on_hover_text("Automatically choose AI Denoise model and strength from ISO, shadow/exposure push, and image noise")
                        .clicked()
                        && let Some(loaded) = &self.loaded
                    {
                        let rec = super::ai_auto::recommend_auto_denoise(&loaded.raw, &self.doc.develop);
                        let idx =
                            target_denoise_idx.unwrap_or_else(|| self.add_ai_denoise_layer(None, true));
                        self.doc.layers[idx].enabled = true;
                        if let EditLayerKind::AiDenoise(ai) = &mut self.doc.layers[idx].kind {
                            ai.enabled = true;
                            ai.strength = rec.strength;
                            ai.model_id = rec.model_id.to_string();
                        }
                        self.selected_layer_id = Some(self.doc.layers[idx].id);
                        self.settings.ai_denoise_model_id = rec.model_id.to_string();
                        self.ai_denoise_auto_note = Some(rec.reason);
                        let _ = save_settings(&self.app_paths, &self.settings);
                        self.last_ai_key = None;
                        if !self.settings.auto_ai_preview {
                            self.ai_manual_trigger = true;
                        }
                        self.sync_legacy_from_layers();
                        self.mark_dirty_and_push_history_labeled(None, Some("Auto AI Denoise"));
                    }
                    if ui
                        .add_enabled(has_image, egui::Button::new("+ New Layer").small())
                        .on_hover_text("Add a new AI Denoise layer")
                        .clicked()
                    {
                        self.add_ai_denoise_layer(None, true);
                        self.sync_legacy_from_layers();
                        self.mark_dirty_and_push_history_labeled(None, Some("Add AI Denoise Layer"));
                    }
                });
                if let Some(note) = &self.ai_denoise_auto_note {
                    ui.label(RichText::new(note).weak().size(10.5));
                }

                let cur_strength = target_denoise_idx
                    .and_then(|idx| match &self.doc.layers[idx].kind {
                        EditLayerKind::AiDenoise(ai) => Some(ai.strength),
                        _ => None,
                    })
                    .unwrap_or(0.75);
                let mut strength = cur_strength * 100.0;
                ui.horizontal(|ui| {
                    let response = render_piecewise_ai_strength_slider(
                        ui,
                        "ai_denoise_strength_slider",
                        &mut strength,
                        2000.0,
                        "Strength (%)",
                        has_image && enabled && target_denoise_idx.is_some(),
                    );
                    if let Some(idx) = target_denoise_idx {
                        if response.double_clicked() {
                            if let EditLayerKind::AiDenoise(ai) = &mut self.doc.layers[idx].kind {
                                ai.strength = 0.75;
                            }
                            self.sync_legacy_from_layers();
                            self.mark_dirty_and_push_history(None);
                        } else if response.changed() {
                            if let EditLayerKind::AiDenoise(ai) = &mut self.doc.layers[idx].kind {
                                ai.strength = strength / 100.0;
                            }
                            self.sync_legacy_from_layers();
                            self.mark_dirty_and_push_history(Some("ai_denoise_strength"));
                        }
                        if response.drag_stopped() {
                            self.end_drag_if_any();
                        }
                    }
                    if ui
                        .add_enabled(
                            has_image
                                && enabled
                                && target_denoise_idx.is_some()
                                && (cur_strength - 0.75).abs() > 1e-4,
                            egui::Button::new(self.icons.image("refresh_cw", 12.0, Color32::WHITE))
                                .small(),
                        )
                        .on_hover_text("Reset Strength (%)")
                        .clicked()
                        && let Some(idx) = target_denoise_idx
                    {
                        if let EditLayerKind::AiDenoise(ai) = &mut self.doc.layers[idx].kind {
                            ai.strength = 0.75;
                        }
                        self.sync_legacy_from_layers();
                        self.mark_dirty_and_push_history_labeled(
                            None,
                            Some("Reset AI Denoise Strength"),
                        );
                    }
                });

                let mut active_denoise_model_id = target_denoise_idx
                    .and_then(|idx| match &self.doc.layers[idx].kind {
                        EditLayerKind::AiDenoise(ai) => Some(ai.model_id.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| self.settings.ai_denoise_model_id.clone());
                ui.horizontal(|ui| {
                    let avail = ai_worker::model_availability();
                    ui.label("Model:");
                    let denoise_available = avail.denoise_model_available(&active_denoise_model_id);
                    let denoise_base_label = match active_denoise_model_id.as_str() {
                        rawsuite_develop_core::AI_DENOISE_NAFNET_SIDD_MODEL_ID => {
                            "NAFNet SIDD (Low-Light / High ISO)"
                        }
                        rawsuite_develop_core::AI_DENOISE_SCUNET_PSNR_MODEL_ID => {
                            "SCUNet PSNR (Blind)"
                        }
                        rawsuite_develop_core::AI_DENOISE_SCUNET_GAN_MODEL_ID => {
                            "SCUNet GAN (Detail)"
                        }
                        _ => "Ivme Denoise v1 (DirectML)",
                    };
                    let denoise_label = if !avail.any_denoise_model() {
                        "No models installed".to_string()
                    } else if denoise_available {
                        denoise_base_label.to_string()
                    } else {
                        format!("{denoise_base_label} (not installed)")
                    };
                    let mut model_changed = false;
                    egui::ComboBox::from_id_salt("inspector_ai_denoise_model")
                        .selected_text(denoise_label)
                        .show_ui(ui, |ui| {
                            let mut any_shown = false;
                            for (id, label) in [
                                (
                                    rawsuite_develop_core::AI_DENOISE_SCUNET_GAN_MODEL_ID,
                                    "SCUNet GAN (Detail)",
                                ),
                                (
                                    rawsuite_develop_core::AI_DENOISE_MODEL_ID,
                                    "Ivme Denoise v1 (DirectML)",
                                ),
                                (
                                    rawsuite_develop_core::AI_DENOISE_NAFNET_SIDD_MODEL_ID,
                                    "NAFNet SIDD (Low-Light / High ISO)",
                                ),
                                (
                                    rawsuite_develop_core::AI_DENOISE_SCUNET_PSNR_MODEL_ID,
                                    "SCUNet PSNR (Blind)",
                                ),
                            ] {
                                if !avail.denoise_model_available(id) {
                                    continue;
                                }
                                any_shown = true;
                                if ui
                                    .selectable_value(
                                        &mut active_denoise_model_id,
                                        id.to_string(),
                                        label,
                                    )
                                    .changed()
                                {
                                    model_changed = true;
                                }
                            }
                            if !any_shown {
                                ui.label(RichText::new("No AI denoise models included in this build").weak().size(11.0));
                            }
                        });
                    if model_changed {
                        self.settings.ai_denoise_model_id = active_denoise_model_id.clone();
                        let _ = save_settings(&self.app_paths, &self.settings);
                        if let Some(idx) = target_denoise_idx
                            && let EditLayerKind::AiDenoise(ai) = &mut self.doc.layers[idx].kind
                        {
                            ai.model_id = active_denoise_model_id;
                        }
                        self.sync_legacy_from_layers();
                        self.last_ai_key = None;
                        if enabled && !self.settings.auto_ai_preview {
                            self.ai_manual_trigger = true;
                        }
                        if let Some(loaded) = &mut self.loaded {
                            loaded.dirty_gpu = true;
                        }
                    }
                });

                if let Some(idx) = target_denoise_idx {
                    let masks_ref = &self.doc.masks;
                    let layer = &mut self.doc.layers[idx];
                    let mut legacy_id = None;
                    let changed = render_ai_mask_selector(
                        ui,
                        masks_ref,
                        &mut layer.mask_ids,
                        &mut legacy_id,
                        &mut layer.mask_opacities,
                    );
                    if changed {
                        if let EditLayerKind::AiDenoise(ai) = &mut layer.kind {
                            ai.mask_ids = layer.mask_ids.clone();
                            ai.mask_opacities = layer.mask_opacities.clone();
                        }
                        self.sync_legacy_from_layers();
                        self.mark_dirty_and_push_history(None);
                    }
                }

                self.render_ai_preview_status(ui, enabled, has_image, "AI Denoise");
            });
            }
            if cfg!(feature = "ai-sharpen") {
            let ai_sharpen_layers: Vec<(usize, u64, String, bool)> = self
                .doc
                .layers
                .iter()
                .enumerate()
                .filter_map(|(idx, l)| match &l.kind {
                    EditLayerKind::AiSharpen(ai) => {
                        Some((idx, l.id, l.label.clone(), l.enabled && ai.enabled))
                    }
                    _ => None,
                })
                .collect();
            let active_sharpen_count = ai_sharpen_layers.iter().filter(|x| x.3).count();
            let sharpen_status_badge = if active_sharpen_count > 1 {
                Some(format!("• {active_sharpen_count} ON"))
            } else if active_sharpen_count == 1 {
                Some("• ON".to_string())
            } else {
                None
            };
            let target_sharpen_idx = ai_sharpen_layers
                .iter()
                .find(|(_, id, _, _)| Some(*id) == self.selected_layer_id)
                .or_else(|| ai_sharpen_layers.first())
                .map(|(idx, _, _, _)| *idx);
            let (sharpen_mask_badge, sharpen_mask_tip) =
                self.layer_mask_badge(target_sharpen_idx);
            inspector_section_gap_jump(ui, "ai_sharpen", pending_jump == Some("ai_sharpen"));
            let mut hdr_ai_sharpen = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_ai_sharpen"),
                self.ui_state.ai_sharpen_open,
            );
            if pending_jump == Some("ai_sharpen") {
                hdr_ai_sharpen.set_open(true);
                hdr_ai_sharpen.store(ui.ctx());
                self.ui_state.ai_sharpen_open = true;
                self.ui_state_dirty = true;
            }
            let hdr_ai_sharpen = hdr_ai_sharpen.show_header(ui, |ui| {
                section_header_with_indicators(
                    ui,
                    "AI Sharpen",
                    sharpen_status_badge.as_deref(),
                    sharpen_mask_badge.as_deref(),
                    sharpen_mask_tip.as_deref(),
                )
            });
            if hdr_ai_sharpen.is_open() != self.ui_state.ai_sharpen_open {
                self.ui_state.ai_sharpen_open = hdr_ai_sharpen.is_open();
                self.ui_state_dirty = true;
            }
            hdr_ai_sharpen.body(|ui| {
                let has_image = self.loaded.is_some();
                if ai_sharpen_layers.len() > 1 {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Layer:").weak().size(11.0));
                        for &(_, lid, ref llabel, lactive) in &ai_sharpen_layers {
                            let is_sel =
                                Some(lid) == target_sharpen_idx.map(|i| self.doc.layers[i].id);
                            let txt = if lactive {
                                format!("{llabel} •")
                            } else {
                                llabel.clone()
                            };
                            if ui.selectable_label(is_sel, txt).clicked() {
                                self.selected_layer_id = Some(lid);
                            }
                        }
                    });
                }

                let mut enabled = target_sharpen_idx
                    .and_then(|idx| match &self.doc.layers[idx].kind {
                        EditLayerKind::AiSharpen(ai) => {
                            Some(self.doc.layers[idx].enabled && ai.enabled)
                        }
                        _ => None,
                    })
                    .unwrap_or(false);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            has_image,
                            egui::Checkbox::new(&mut enabled, "Enable AI Sharpen"),
                        )
                        .changed()
                    {
                        if let Some(idx) = target_sharpen_idx {
                            self.doc.layers[idx].enabled = enabled;
                            if let EditLayerKind::AiSharpen(ai) = &mut self.doc.layers[idx].kind {
                                ai.enabled = enabled;
                            }
                            self.selected_layer_id = Some(self.doc.layers[idx].id);
                        } else if enabled {
                            self.add_ai_sharpen_layer(None, true);
                        }
                        self.ai_sharpen_auto_note = None;
                        self.sync_legacy_from_layers();
                        self.mark_dirty_and_push_history(None);
                    }
                    if ui
                        .add_enabled(has_image, egui::Button::new("Auto").small())
                        .on_hover_text("Automatically choose AI Sharpen model and strength from shutter/focal shake risk, edge blur, and resolution")
                        .clicked()
                        && let Some(loaded) = &self.loaded
                    {
                        let has_active_denoise = cfg!(feature = "ai-denoise")
                            && self.doc.layers.iter().any(|l| {
                                matches!(&l.kind, EditLayerKind::AiDenoise(ai) if l.enabled && ai.enabled)
                            });
                        let rec = super::ai_auto::recommend_auto_sharpen(
                            &loaded.raw,
                            &self.doc.crop,
                            has_active_denoise,
                        );
                        let idx =
                            target_sharpen_idx.unwrap_or_else(|| self.add_ai_sharpen_layer(None, true));
                        self.doc.layers[idx].enabled = true;
                        if let EditLayerKind::AiSharpen(ai) = &mut self.doc.layers[idx].kind {
                            ai.enabled = true;
                            ai.strength = rec.strength;
                            ai.model_id = rec.model_id.to_string();
                        }
                        self.selected_layer_id = Some(self.doc.layers[idx].id);
                        self.settings.ai_sharpen_model_id = rec.model_id.to_string();
                        self.ai_sharpen_auto_note = Some(rec.reason);
                        let _ = save_settings(&self.app_paths, &self.settings);
                        self.last_ai_key = None;
                        if !self.settings.auto_ai_preview {
                            self.ai_manual_trigger = true;
                        }
                        self.sync_legacy_from_layers();
                        self.mark_dirty_and_push_history_labeled(None, Some("Auto AI Sharpen"));
                    }
                    if ui
                        .add_enabled(has_image, egui::Button::new("+ New Layer").small())
                        .on_hover_text("Add a new AI Sharpen layer")
                        .clicked()
                    {
                        self.add_ai_sharpen_layer(None, true);
                        self.sync_legacy_from_layers();
                        self.mark_dirty_and_push_history_labeled(None, Some("Add AI Sharpen Layer"));
                    }
                });
                if let Some(note) = &self.ai_sharpen_auto_note {
                    ui.label(RichText::new(note).weak().size(10.5));
                }

                let cur_strength = target_sharpen_idx
                    .and_then(|idx| match &self.doc.layers[idx].kind {
                        EditLayerKind::AiSharpen(ai) => Some(ai.strength),
                        _ => None,
                    })
                    .unwrap_or(0.30);
                let mut strength = cur_strength * 100.0;
                ui.horizontal(|ui| {
                    let response = render_piecewise_ai_strength_slider(
                        ui,
                        "ai_sharpen_strength_slider",
                        &mut strength,
                        500.0,
                        "Strength (%)",
                        has_image && enabled && target_sharpen_idx.is_some(),
                    );
                    if let Some(idx) = target_sharpen_idx {
                        if response.double_clicked() {
                            if let EditLayerKind::AiSharpen(ai) = &mut self.doc.layers[idx].kind {
                                ai.strength = 0.30;
                            }
                            self.sync_legacy_from_layers();
                            self.mark_dirty_and_push_history(None);
                        } else if response.changed() {
                            if let EditLayerKind::AiSharpen(ai) = &mut self.doc.layers[idx].kind {
                                ai.strength = strength / 100.0;
                            }
                            self.sync_legacy_from_layers();
                            self.mark_dirty_and_push_history(Some("ai_sharpen_strength"));
                        }
                        if response.drag_stopped() {
                            self.end_drag_if_any();
                        }
                    }
                    if ui
                        .add_enabled(
                            has_image
                                && enabled
                                && target_sharpen_idx.is_some()
                                && (cur_strength - 0.30).abs() > 1e-4,
                            egui::Button::new(self.icons.image("refresh_cw", 12.0, Color32::WHITE))
                                .small(),
                        )
                        .on_hover_text("Reset Strength (%)")
                        .clicked()
                        && let Some(idx) = target_sharpen_idx
                    {
                        if let EditLayerKind::AiSharpen(ai) = &mut self.doc.layers[idx].kind {
                            ai.strength = 0.30;
                        }
                        self.sync_legacy_from_layers();
                        self.mark_dirty_and_push_history_labeled(
                            None,
                            Some("Reset AI Sharpen Strength"),
                        );
                    }
                });

                if enabled && self.active_develop_params().sharpen > 0.0 {
                    ui.label(
                        RichText::new("Both AI Sharpen and Develop Sharpen are active; inspect for over-sharpening.")
                            .color(Color32::from_rgb(251, 191, 36))
                            .size(10.5),
                    );
                }

                let mut active_sharpen_model_id = target_sharpen_idx
                    .and_then(|idx| match &self.doc.layers[idx].kind {
                        EditLayerKind::AiSharpen(ai) => Some(ai.model_id.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| self.settings.ai_sharpen_model_id.clone());
                ui.horizontal(|ui| {
                    let avail = ai_worker::model_availability();
                    ui.label("Model:");
                    let sharpen_available = avail.sharpen_model_available(&active_sharpen_model_id);
                    let sharpen_base_label = match active_sharpen_model_id.as_str() {
                        rawsuite_develop_core::AI_SHARPEN_FAST_MODEL_ID => "Fast Deconvolution",
                        rawsuite_develop_core::AI_SHARPEN_REDS_MODEL_ID => {
                            "NAFNet REDS (Motion)"
                        }
                        rawsuite_develop_core::AI_SHARPEN_RESTORMER_DEFOCUS_MODEL_ID => {
                            "Restormer Defocus (Out-of-Focus)"
                        }
                        rawsuite_develop_core::AI_SHARPEN_RESTORMER_MOTION_MODEL_ID => {
                            "Restormer Motion (Heavy Blur)"
                        }
                        rawsuite_develop_core::AI_SHARPEN_SCUNET_GAN_MODEL_ID => {
                            "SCUNet GAN (Legacy)"
                        }
                        _ => "NAFNet Deblur (GoPro)",
                    };
                    let sharpen_label = if sharpen_available {
                        sharpen_base_label.to_string()
                    } else {
                        format!("{sharpen_base_label} (not installed)")
                    };
                    let mut model_changed = false;
                    egui::ComboBox::from_id_salt("inspector_ai_sharpen_model")
                        .selected_text(sharpen_label)
                        .show_ui(ui, |ui| {
                            for (id, label) in [
                                (
                                    rawsuite_develop_core::AI_SHARPEN_FAST_MODEL_ID,
                                    "Fast Deconvolution",
                                ),
                                (
                                    rawsuite_develop_core::AI_SHARPEN_MODEL_ID,
                                    "NAFNet Deblur (GoPro)",
                                ),
                                (
                                    rawsuite_develop_core::AI_SHARPEN_REDS_MODEL_ID,
                                    "NAFNet REDS (Motion)",
                                ),
                                (
                                    rawsuite_develop_core::AI_SHARPEN_RESTORMER_DEFOCUS_MODEL_ID,
                                    "Restormer Defocus (Out-of-Focus)",
                                ),
                                (
                                    rawsuite_develop_core::AI_SHARPEN_RESTORMER_MOTION_MODEL_ID,
                                    "Restormer Motion (Heavy Blur)",
                                ),
                            ] {
                                if !avail.sharpen_model_available(id) {
                                    continue;
                                }
                                if ui
                                    .selectable_value(
                                        &mut active_sharpen_model_id,
                                        id.to_string(),
                                        label,
                                    )
                                    .changed()
                                {
                                    model_changed = true;
                                }
                            }
                        });
                    if model_changed {
                        self.settings.ai_sharpen_model_id = active_sharpen_model_id.clone();
                        let _ = save_settings(&self.app_paths, &self.settings);
                        if let Some(idx) = target_sharpen_idx
                            && let EditLayerKind::AiSharpen(ai) = &mut self.doc.layers[idx].kind
                        {
                            ai.model_id = active_sharpen_model_id;
                        }
                        self.sync_legacy_from_layers();
                        self.last_ai_key = None;
                        if enabled && !self.settings.auto_ai_preview {
                            self.ai_manual_trigger = true;
                        }
                        if let Some(loaded) = &mut self.loaded {
                            loaded.dirty_gpu = true;
                        }
                    }
                });

                if let Some(idx) = target_sharpen_idx {
                    let masks_ref = &self.doc.masks;
                    let layer = &mut self.doc.layers[idx];
                    let mut legacy_id = None;
                    let changed = render_ai_mask_selector(
                        ui,
                        masks_ref,
                        &mut layer.mask_ids,
                        &mut legacy_id,
                        &mut layer.mask_opacities,
                    );
                    if changed {
                        if let EditLayerKind::AiSharpen(ai) = &mut layer.kind {
                            ai.mask_ids = layer.mask_ids.clone();
                            ai.mask_opacities = layer.mask_opacities.clone();
                        }
                        self.sync_legacy_from_layers();
                        self.mark_dirty_and_push_history(None);
                    }
                }

                self.render_ai_preview_status(ui, enabled, has_image, "AI Sharpen");
            });
            }
            if cfg!(feature = "ai-lens-blur") {
            let ai_lens_blur_layers: Vec<(usize, u64, String, bool)> = self
                .doc
                .layers
                .iter()
                .enumerate()
                .filter_map(|(idx, l)| match &l.kind {
                    EditLayerKind::AiLensBlur(lb) => {
                        Some((idx, l.id, l.label.clone(), l.enabled && lb.enabled))
                    }
                    _ => None,
                })
                .collect();
            let active_lb_count = ai_lens_blur_layers.iter().filter(|x| x.3).count();
            let lb_status_badge = if active_lb_count > 1 {
                Some(format!("• {active_lb_count} ON"))
            } else if active_lb_count == 1 {
                Some("• ON".to_string())
            } else {
                None
            };
            let target_lb_idx = ai_lens_blur_layers
                .iter()
                .find(|(_, id, _, _)| Some(*id) == self.selected_layer_id)
                .or_else(|| ai_lens_blur_layers.first())
                .map(|(idx, _, _, _)| *idx);
            let (lb_mask_badge, lb_mask_tip) = self.layer_mask_badge(target_lb_idx);
            inspector_section_gap_jump(ui, "ai_lens_blur", pending_jump == Some("ai_lens_blur"));
            let mut hdr_ai_lb = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_ai_lens_blur"),
                self.ui_state.ai_lens_blur_open,
            );
            if pending_jump == Some("ai_lens_blur") {
                hdr_ai_lb.set_open(true);
                hdr_ai_lb.store(ui.ctx());
                self.ui_state.ai_lens_blur_open = true;
                self.ui_state_dirty = true;
            }
            let hdr_ai_lb = hdr_ai_lb.show_header(ui, |ui| {
                section_header_with_indicators(
                    ui,
                    "AI Lens Blur",
                    lb_status_badge.as_deref(),
                    lb_mask_badge.as_deref(),
                    lb_mask_tip.as_deref(),
                )
            });
            if hdr_ai_lb.is_open() != self.ui_state.ai_lens_blur_open {
                self.ui_state.ai_lens_blur_open = hdr_ai_lb.is_open();
                self.ui_state_dirty = true;
            }
            hdr_ai_lb.body(|ui| {
                let has_image = self.loaded.is_some();
                let mut lb_layer_idx = target_lb_idx;
                let has_depth = self
                    .loaded
                    .as_ref()
                    .and_then(|l| l.depth_map.as_ref())
                    .is_some();
                let mut lb_enabled = lb_layer_idx
                    .and_then(|idx| match &self.doc.layers[idx].kind {
                        EditLayerKind::AiLensBlur(lb) => {
                            Some(self.doc.layers[idx].enabled && lb.enabled)
                        }
                        _ => None,
                    })
                    .unwrap_or(false);
                let mut trigger_depth_model: Option<(String, bool)> = None;
                let prev_lb_enabled = lb_enabled;
                if ui
                    .add_enabled(has_image, egui::Checkbox::new(&mut lb_enabled, "Enable AI Lens Blur"))
                    .changed()
                    && lb_enabled != prev_lb_enabled
                {
                    let idx = match lb_layer_idx {
                        Some(i) => i,
                        None => {
                            let i = self.add_ai_lens_blur_layer(None, lb_enabled);
                            lb_layer_idx = Some(i);
                            i
                        }
                    };
                    self.doc.layers[idx].enabled = lb_enabled;
                    if let EditLayerKind::AiLensBlur(lb) = &mut self.doc.layers[idx].kind {
                        lb.enabled = lb_enabled;
                        if lb_enabled && !has_depth {
                            trigger_depth_model = Some((lb.model_id.clone(), false));
                        }
                    }
                    self.sync_legacy_from_layers();
                    self.mark_dirty_and_push_history_labeled(
                        None,
                        Some(if lb_enabled {
                            "Enable AI Lens Blur"
                        } else {
                            "Disable AI Lens Blur"
                        }),
                    );
                }

                if let Some(idx) = lb_layer_idx {
                    let (mut amount, mut focal_depth, mut focal_range, mut bokeh_boost, mut model_id, focus_point) =
                        match &self.doc.layers[idx].kind {
                            EditLayerKind::AiLensBlur(lb) => (
                                lb.amount,
                                lb.focal_depth,
                                lb.focal_range,
                                lb.bokeh_boost,
                                lb.model_id.clone(),
                                lb.focus_point,
                            ),
                            _ => (0.0, 0.25, 0.12, 25.0, rawsuite_develop_core::AI_LENS_BLUR_V2_BASE_MODEL_ID.to_string(), None),
                        };

                    // Model selector (no Auto mode — pick exact depth model)
                    let avail = ai_worker::model_availability();
                    let depth_available = avail.depth_model_available(&model_id);
                    let model_base_label = match model_id.as_str() {
                        rawsuite_develop_core::AI_LENS_BLUR_MODEL_ID => {
                            "Depth Anything V2 Small"
                        }
                        rawsuite_develop_core::AI_LENS_BLUR_V3_BASE_MODEL_ID => {
                            "Depth Anything V3 Base"
                        }
                        rawsuite_develop_core::AI_LENS_BLUR_DEPTH_PRO_MODEL_ID => {
                            "Apple Depth Pro (Q4F16, Non-Commercial)"
                        }
                        _ => "Depth Anything V2 Base (Non-Commercial)",
                    };
                    let model_label = if !avail.any_depth_model() {
                        "No depth models installed".to_string()
                    } else if depth_available {
                        model_base_label.to_string()
                    } else {
                        format!("{model_base_label} (not installed)")
                    };
                    let mut switched_depth_model: Option<String> = None;
                    ui.horizontal(|ui| {
                        ui.label("Model:");
                        egui::ComboBox::from_id_salt("ai_lens_blur_model_cb")
                            .selected_text(model_label)
                            .width(210.0)
                            .show_ui(ui, |ui| {
                                let mut any_shown = false;
                                for (id, name, license_tip) in [
                                    (
                                        rawsuite_develop_core::AI_LENS_BLUR_MODEL_ID,
                                        "Depth Anything V2 Small",
                                        "License: Apache-2.0 (commercial use allowed)",
                                    ),
                                    (
                                        rawsuite_develop_core::AI_LENS_BLUR_V2_BASE_MODEL_ID,
                                        "Depth Anything V2 Base (Non-Commercial)",
                                        "License: CC-BY-NC-4.0 (non-commercial use only)",
                                    ),
                                    (
                                        rawsuite_develop_core::AI_LENS_BLUR_V3_BASE_MODEL_ID,
                                        "Depth Anything V3 Base",
                                        "License: Apache-2.0 (commercial use allowed)",
                                    ),
                                    (
                                        rawsuite_develop_core::AI_LENS_BLUR_DEPTH_PRO_MODEL_ID,
                                        "Apple Depth Pro (Q4F16, Non-Commercial)",
                                        "License: Apple AMLR (research / non-commercial use only)",
                                    ),
                                ] {
                                    if !avail.depth_model_available(id) {
                                        continue;
                                    }
                                    any_shown = true;
                                    if ui
                                        .selectable_value(&mut model_id, id.to_string(), name)
                                        .on_hover_text(license_tip)
                                        .changed()
                                    {
                                        switched_depth_model = Some(model_id.clone());
                                    }
                                }
                                if !any_shown {
                                    ui.label(RichText::new("No depth models included in this build").weak().size(11.0));
                                }
                            });
                    });
                    if let Some(new_model_id) = switched_depth_model {
                        if let EditLayerKind::AiLensBlur(lb) = &mut self.doc.layers[idx].kind {
                            lb.model_id = new_model_id.clone();
                        }
                        self.depth_error = None;
                        self.request_depth_estimation(new_model_id, false);
                        self.mark_dirty_and_push_history_labeled(
                            None,
                            Some("AI Lens Blur Model"),
                        );
                    }

                    let mut changed = false;
                    let mut group = None;
                    if ui
                        .add(egui::Slider::new(&mut amount, 0.0..=100.0).text("Amount"))
                        .changed()
                    {
                        changed = true;
                        group = Some("lb_amount");
                    }
                    let mut fd_pct = focal_depth * 100.0;
                    if ui
                        .add(egui::Slider::new(&mut fd_pct, 0.0..=100.0).text("Focal Depth %"))
                        .changed()
                    {
                        focal_depth = fd_pct / 100.0;
                        changed = true;
                        group = Some("lb_focal_depth");
                    }
                    let mut fr_pct = focal_range * 100.0;
                    if ui
                        .add(egui::Slider::new(&mut fr_pct, 0.0..=50.0).text("Focal Range %"))
                        .changed()
                    {
                        focal_range = fr_pct / 100.0;
                        changed = true;
                        group = Some("lb_focal_range");
                    }
                    if ui
                        .add(egui::Slider::new(&mut bokeh_boost, 0.0..=100.0).text("Bokeh Boost"))
                        .changed()
                    {
                        changed = true;
                        group = Some("lb_bokeh_boost");
                    }
                    if changed {
                        if let EditLayerKind::AiLensBlur(lb) = &mut self.doc.layers[idx].kind {
                            lb.amount = amount;
                            lb.focal_depth = focal_depth;
                            lb.focal_range = focal_range;
                            lb.bokeh_boost = bokeh_boost;
                        }
                        if let Some(loaded) = &mut self.loaded {
                            loaded.dirty_gpu = true;
                        }
                        self.mark_dirty_and_push_history(group);
                    }

                    ui.horizontal(|ui| {
                        let pick_btn = ui
                            .selectable_label(self.focus_point_pick_active, "Pick Focus Point")
                            .on_hover_text("Click on the canvas to set the focus depth from the depth map");
                        if pick_btn.clicked() {
                            self.focus_point_pick_active = !self.focus_point_pick_active;
                        }
                        if let Some(pt) = focus_point {
                            ui.label(RichText::new(format!("({:.2}, {:.2})", pt[0], pt[1])).weak().small());
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label("Visualize:");
                        for (mode, name) in [(0u32, "Off"), (1u32, "Depth"), (2u32, "Focus Band")] {
                            if ui
                                .selectable_label(self.lens_blur_visualize_mode == mode, name)
                                .clicked()
                            {
                                self.lens_blur_visualize_mode = mode;
                                if let Some(loaded) = &mut self.loaded {
                                    loaded.dirty_gpu = true;
                                }
                            }
                        }
                    });

                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(has_image && !self.depth_processing, egui::Button::new("Recompute Depth"))
                            .clicked()
                        {
                            trigger_depth_model = Some((model_id.clone(), true));
                        }
                        if self.depth_processing {
                            ui.spinner();
                            ui.label(RichText::new("Estimating depth…").small().weak());
                        } else if let Some(ms) = self.last_depth_ms
                            && has_depth
                        {
                            ui.label(RichText::new(format!("Depth ready ({ms:.0} ms)")).small().weak());
                        }
                    });
                    if let Some(err) = &self.depth_error {
                        ui.label(RichText::new(err).color(Color32::from_rgb(240, 110, 110)).small());
                    }

                    let masks_ref = &self.doc.masks;
                    let layer = &mut self.doc.layers[idx];
                    let mut legacy_id = None;
                    let mask_changed = render_ai_mask_selector(
                        ui,
                        masks_ref,
                        &mut layer.mask_ids,
                        &mut legacy_id,
                        &mut layer.mask_opacities,
                    );
                    if mask_changed {
                        if let EditLayerKind::AiLensBlur(lb) = &mut layer.kind {
                            lb.mask_ids = layer.mask_ids.clone();
                            lb.mask_opacities = layer.mask_opacities.clone();
                        }
                        if let Some(loaded) = &mut self.loaded {
                            loaded.dirty_gpu = true;
                        }
                        self.sync_legacy_from_layers();
                        self.mark_dirty_and_push_history(None);
                    }
                }
                if let Some((model_id, force)) = trigger_depth_model {
                    self.request_depth_estimation(model_id, force);
                }
            });
            }
            inspector_section_gap_jump(ui, "detail", pending_jump == Some("detail"));
            let mut hdr_detail = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_detail"),
                self.ui_state.detail_open,
            );
            if pending_jump == Some("detail") {
                hdr_detail.set_open(true);
                hdr_detail.store(ui.ctx());
                self.ui_state.detail_open = true;
                self.ui_state_dirty = true;
            }
            let hdr_detail = hdr_detail.show_header(ui, |ui| {
                section_header_with_indicators(
                    ui,
                    "Presence & Detail",
                    detail_edited.then_some("• Edited"),
                    mask_badge.as_deref(),
                    mask_badge_tip.as_deref(),
                )
            });
            if hdr_detail.is_open() != self.ui_state.detail_open {
                self.ui_state.detail_open = hdr_detail.is_open();
                self.ui_state_dirty = true;
            }
            hdr_detail.body(|ui| {
                self.slider_f32(ui, "Clarity", "clarity", -100.0..=100.0, 0.0, |d| {
                    &mut d.clarity
                });
                self.indented_slider_f32(
                    ui,
                    "Clarity Radius",
                    "clarity_radius",
                    1.5..=12.0,
                    3.5,
                    |d| &mut d.clarity_radius,
                );
                self.slider_f32(ui, "Dehaze", "dehaze", -100.0..=100.0, 0.0, |d| {
                    &mut d.dehaze
                });
                self.slider_f32(ui, "Sharpen", "sharpen", 0.0..=100.0, 0.0, |d| {
                    &mut d.sharpen
                });
                self.indented_slider_f32(
                    ui,
                    "Sharpen Radius",
                    "sharpen_radius",
                    0.5..=3.0,
                    1.0,
                    |d| &mut d.sharpen_radius,
                );
                self.slider_f32(ui, "Denoise", "denoise", 0.0..=200.0, 0.0, |d| {
                    &mut d.denoise
                });
                self.slider_f32(ui, "Blur", "blur", 0.0..=100.0, 0.0, |d| {
                    &mut d.blur
                });
                self.slider_f32(ui, "Texture", "texture", -100.0..=100.0, 0.0, |d| {
                    &mut d.texture
                });
                self.indented_slider_f32(
                    ui,
                    "Texture Radius",
                    "texture_radius",
                    0.5..=6.0,
                    2.0,
                    |d| &mut d.texture_radius,
                );
                self.slider_f32(ui, "Grain", "grain", 0.0..=200.0, 0.0, |d| {
                    &mut d.grain
                });
                self.slider_f32(ui, "Color Grain", "color_grain", 0.0..=100.0, 0.0, |d| {
                    &mut d.color_grain
                });
                self.slider_f32(ui, "Vignette", "vignette", -100.0..=100.0, 0.0, |d| {
                    &mut d.vignette
                });
            });

            inspector_section_gap_jump(ui, "export", pending_jump == Some("export"));
            let mut hdr_export = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_export"),
                self.ui_state.export_open,
            );
            if pending_jump == Some("export") {
                hdr_export.set_open(true);
                hdr_export.store(ui.ctx());
                self.ui_state.export_open = true;
                self.ui_state_dirty = true;
            }
            let hdr_export = hdr_export.show_header(ui, |ui| section_header_label(ui, "Export"));
            if hdr_export.is_open() != self.ui_state.export_open {
                self.ui_state.export_open = hdr_export.is_open();
                self.ui_state_dirty = true;
            }
            hdr_export.body(|ui| {
                let has_image = self.loaded.is_some();
                if has_image {
                    ui.horizontal(|ui| {
                        match self.doc.last_exported_at {
                            None => {
                                ui.horizontal(|ui| {
                                    ui.add(self.icons.image(
                                        "circle",
                                        12.0,
                                        Color32::from_rgb(148, 163, 184),
                                    ));
                                    ui.label(
                                        RichText::new("Not yet exported")
                                            .size(11.5)
                                            .weak(),
                                    );
                                });
                            }
                            Some(_) if self.doc.modified_at > self.doc.last_exported_at.unwrap() => {
                                ui.horizontal(|ui| {
                                    ui.add(self.icons.image(
                                        "pencil",
                                        12.0,
                                        Color32::from_rgb(251, 191, 36),
                                    ));
                                    ui.label(
                                        RichText::new("Edited since last export")
                                            .size(11.5)
                                            .color(Color32::from_rgb(251, 191, 36)),
                                    );
                                });
                            }
                            Some(_) => {
                                ui.horizontal(|ui| {
                                    ui.add(self.icons.image(
                                        "check",
                                        12.0,
                                        Color32::from_rgb(52, 211, 153),
                                    ));
                                    ui.label(
                                        RichText::new("Exported (up to date)")
                                            .size(11.5)
                                            .color(Color32::from_rgb(52, 211, 153)),
                                    );
                                });
                            }
                        }
                        if self.doc.last_exported_at.is_some() {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui
                                    .add(egui::Button::new("Clear").small())
                                    .on_hover_text("Clear exported flag")
                                    .clicked()
                                {
                                    self.clear_exported_flag();
                                }
                            });
                        }
                    });
                    ui.add_space(4.0);
                }
                if cfg!(feature = "ai-upscale") {
                    let upscale_model_ok = ai_worker::model_availability().upscale_swin2sr;
                    let upscale_limit_err = self.loaded.as_ref().and_then(|loaded| {
                        let (cw, ch) = match &self.doc.crop.region {
                            Some(r) => (
                                ((loaded.raw.width as f32 * r.width).round() as u32).max(1),
                                ((loaded.raw.height as f32 * r.height).round() as u32).max(1),
                            ),
                            None => (loaded.raw.width, loaded.raw.height),
                        };
                        rawsuite_develop_ai::validate_upscale_dimensions(cw, ch).err()
                    });
                    if !upscale_model_ok {
                        self.export_dialog.ai_upscale_2x = false;
                    }
                    let upscale_cb_enabled = has_image && upscale_model_ok && upscale_limit_err.is_none();
                    ui.add_enabled_ui(upscale_cb_enabled, |ui| {
                        let hover = if !upscale_model_ok {
                            "AI Upscale model not included in this build"
                        } else {
                            upscale_limit_err.as_deref().unwrap_or(
                                "Upscale exported JPEG/PNG/TIFF by 2x (max 4096px / 12 MP input; crop large RAWs first)",
                            )
                        };
                        ui.checkbox(
                            &mut self.export_dialog.ai_upscale_2x,
                            "AI Upscale 2x (Swin2SR)",
                        )
                        .on_disabled_hover_text(hover)
                        .on_hover_text(hover);
                    });
                    if let Some(err) = &upscale_limit_err
                        && self.export_dialog.ai_upscale_2x
                    {
                        ui.label(
                            RichText::new(err)
                                .size(10.5)
                                .color(Color32::from_rgb(248, 113, 113)),
                        );
                    }
                } else {
                    self.export_dialog.ai_upscale_2x = false;
                }
                ui.add_space(4.0);
                let export_btn_label = if self.selected_indices.len() > 1 {
                    self.settings.shortcuts.tooltip(
                        &format!("Batch Export ({} selected)...", self.selected_indices.len()),
                        rawsuite_develop_core::ShortcutAction::Export,
                    )
                } else {
                    self.settings
                        .shortcuts
                        .tooltip("Export...", rawsuite_develop_core::ShortcutAction::Export)
                };
                if ui
                    .add_enabled(
                        has_image,
                        egui::Button::new(export_btn_label)
                            .min_size(Vec2::new(ui.available_width(), 28.0)),
                    )
                    .clicked()
                {
                    if self.selected_indices.len() > 1 {
                        self.export_batch_scope = ExportBatchScope::Selected;
                    }
                    self.show_export_modal = true;
                }
                ui.add_space(4.0);
                let sel_count = self.selected_indices.len();
                let jpeg_label = if sel_count > 1 {
                    format!("Quick Export JPEG (92%) ({sel_count})")
                } else {
                    "Quick Export JPEG (92%)".to_string()
                };
                if ui
                    .add_enabled(
                        has_image,
                        egui::Button::new(jpeg_label)
                            .min_size(Vec2::new(ui.available_width(), 26.0)),
                    )
                    .clicked()
                {
                    self.export_current_full_res(ExportFormat::Jpeg { quality: 92 });
                }
                let png_label = if sel_count > 1 {
                    format!("Export PNG ({sel_count})")
                } else {
                    "Export PNG".to_string()
                };
                if ui
                    .add_enabled(
                        has_image,
                        egui::Button::new(png_label)
                            .min_size(Vec2::new(ui.available_width(), 28.0)),
                    )
                    .clicked()
                {
                    self.export_current_full_res(ExportFormat::Png);
                }
                let tiff_label = if sel_count > 1 {
                    format!("Export TIFF16 ({sel_count})")
                } else {
                    "Export TIFF16".to_string()
                };
                    if ui
                        .add_enabled(
                            has_image,
                            egui::Button::new(tiff_label)
                                .min_size(Vec2::new(ui.available_width(), 28.0)),
                        )
                        .clicked()
                    {
                        self.export_current_full_res(ExportFormat::Tiff16);
                    }
                let dng_label = if sel_count > 1 {
                    format!("Export DNG ({sel_count})")
                } else {
                    "Export DNG".to_string()
                };
                    if ui
                        .add_enabled(
                            has_image,
                            egui::Button::new(dng_label)
                                .min_size(Vec2::new(ui.available_width(), 28.0)),
                        )
                        .clicked()
                    {
                        self.export_current_full_res(ExportFormat::Dng);
                    }
                });
            ui.separator();
            ui.label(RichText::new("Memory / GPU & Load Stats").strong().size(12.0));

            let vis_count = self.visible_filmstrip_indices().len();
            let thumbs_done = self
                .thumb_textures
                .values()
                .filter(|v| v.is_some())
                .count()
                .min(vis_count);
            let thumb_frac = if vis_count > 0 {
                thumbs_done as f32 / vis_count as f32
            } else {
                0.0
            };
            ui.add(
                egui::ProgressBar::new(thumb_frac)
                    .desired_height(14.0)
                    .text(format!("Thumbs {thumbs_done}/{vis_count}")),
            );

            let (decode_frac, decode_txt) = if self.is_loading {
                let elapsed = self.decode_started_at.elapsed().as_secs_f32() * 1000.0;
                let pulse = (0.25 + (elapsed / 600.0).fract() * 0.65).clamp(0.15, 0.95);
                (pulse, format!("Decoding RAW... {elapsed:.0} ms"))
            } else if self.loaded.is_some() {
                let d_ms = self.last_decode_ms.unwrap_or(0.0);
                let g_ms = self.last_gpu_ms.unwrap_or(0.0);
                (1.0, format!("Decode: {d_ms:.1} ms · GPU: {g_ms:.1} ms"))
            } else {
                (0.0, "Image: idle".to_string())
            };
            ui.add(
                egui::ProgressBar::new(decode_frac)
                    .desired_height(14.0)
                    .animate(self.is_loading)
                    .text(decode_txt),
            );

            let cache_ram_bytes: usize = self
                .proxy_cache
                .iter()
                .map(|(_, c)| c.raw.data.len() * 4 + c.proxy_xyz.len() * 4)
                .sum();
            let vram_bytes: usize = self
                .loaded
                .as_ref()
                .map(|l| (l.proxy_w as usize) * (l.proxy_h as usize) * 4 * 3)
                .unwrap_or(0);
            ui.label(
                RichText::new(format!(
                    "RAM: {:.0} MB ({} cached) | VRAM: {:.0} MB | {} UI tex",
                    cache_ram_bytes as f64 / (1024.0 * 1024.0),
                    self.proxy_cache.len(),
                    vram_bytes as f64 / (1024.0 * 1024.0),
                    thumbs_done,
                ))
                .size(11.0)
                .color(Color32::from_rgb(148, 163, 184)),
            );
            ui.label(
                RichText::new(&self.gpu_summary)
                    .size(10.5)
                    .color(Color32::from_rgb(120, 130, 145)),
            );
        });
            },
        );
        if pending_jump.is_none() {
            let detected = ui.data(|d| {
                d.get_temp::<Vec<(&'static str, f32)>>(section_pos_id)
                    .and_then(|positions| {
                        positions
                            .iter()
                            .copied()
                            .rfind(|&(_, top)| top <= viewport_mid_y)
                            .or_else(|| positions.first().copied())
                            .map(|(k, _)| k)
                    })
            });
            if let Some(key) = detected {
                ui.data_mut(|d| d.insert_temp(active_tab_id, key));
            }
        }
        let mut accordion_toggled = false;
        ui.scope_builder(
            egui::UiBuilder::new()
                .max_rect(rail_rect)
                .layout(egui::Layout::top_down(egui::Align::Center)),
            |ui| {
                accordion_toggled = self.render_inspector_tab_strip(
                    ui,
                    jump_id,
                    active_tab_id,
                    pending_jump,
                    collapse_all_id,
                    accordion_on,
                    full_h,
                );
            },
        );
        if accordion_toggled {
            let next = !accordion_on;
            self.ui_state.inspector_accordion_mode = next;
            self.ui_state_dirty = true;
            if next {
                ui.data_mut(|d| d.insert_temp(collapse_all_id, true));
            }
        }
        ui.allocate_rect(avail_rect, egui::Sense::hover());
    }

    fn initial_inspector_focus_section(&self) -> &'static str {
        let dev = self
            .selected_layer_index()
            .and_then(|i| match &self.doc.layers[i].kind {
                EditLayerKind::Develop(d) => Some(d),
                _ => None,
            })
            .unwrap_or(&self.doc.develop);
        let crop_on = self.doc.crop != CropParams::default();
        let masks_on = self.doc.masks.iter().any(|m| m.enabled);
        let wb_on = (dev.white_balance.temperature - 5500.0).abs() > 1.0
            || dev.white_balance.tint.abs() > 1e-2;
        let light_on = dev.exposure.abs() > 1e-3
            || dev.contrast.abs() > 1e-3
            || dev.highlights.abs() > 1e-3
            || dev.shadows.abs() > 1e-3
            || dev.whites.abs() > 1e-3
            || dev.blacks.abs() > 1e-3;
        let color_on = dev.saturation.abs() > 1e-3 || dev.vibrance.abs() > 1e-3;
        let develop_on = wb_on || light_on || color_on;
        let curve_on = dev.tone_curve != default_tone_curve();
        let denoise_on = cfg!(feature = "ai-denoise")
            && self.doc.layers.iter().any(|l| {
                l.enabled && matches!(&l.kind, EditLayerKind::AiDenoise(ai) if ai.enabled)
            });
        let sharpen_on = cfg!(feature = "ai-sharpen")
            && self.doc.layers.iter().any(|l| {
                l.enabled && matches!(&l.kind, EditLayerKind::AiSharpen(ai) if ai.enabled)
            });
        let lb_on = cfg!(feature = "ai-lens-blur")
            && self.doc.layers.iter().any(|l| {
                l.enabled && matches!(&l.kind, EditLayerKind::AiLensBlur(ai) if ai.enabled)
            });
        let detail_on = dev.clarity.abs() > 1e-3
            || dev.dehaze.abs() > 1e-3
            || dev.texture.abs() > 1e-3
            || dev.structure.abs() > 1e-3
            || dev.sharpen.abs() > 1e-3
            || dev.denoise.abs() > 1e-3
            || dev.blur.abs() > 1e-3
            || dev.grain.abs() > 1e-3
            || dev.color_grain.abs() > 1e-3
            || dev.vignette.abs() > 1e-3;

        first_active_inspector_section(
            crop_on,
            masks_on,
            develop_on,
            curve_on,
            denoise_on,
            sharpen_on,
            lb_on,
            detail_on,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_inspector_tab_strip(
        &self,
        ui: &mut egui::Ui,
        jump_id: egui::Id,
        active_tab_id: egui::Id,
        pending_jump: Option<&'static str>,
        _collapse_all_id: egui::Id,
        accordion_on: bool,
        height: f32,
    ) -> bool {
        let mut accordion_toggled = false;
        let dev = self
            .selected_layer_index()
            .and_then(|i| match &self.doc.layers[i].kind {
                EditLayerKind::Develop(d) => Some(d),
                _ => None,
            })
            .unwrap_or(&self.doc.develop);
        let crop_on = self.doc.crop != CropParams::default();
        let layers_on = self.doc.layers.iter().filter(|l| l.enabled).count() > 1;
        let masks_on = self.doc.masks.iter().any(|m| m.enabled);
        let wb_on = (dev.white_balance.temperature - 5500.0).abs() > 1.0
            || dev.white_balance.tint.abs() > 1e-2;
        let light_on = dev.exposure.abs() > 1e-3
            || dev.contrast.abs() > 1e-3
            || dev.highlights.abs() > 1e-3
            || dev.shadows.abs() > 1e-3
            || dev.whites.abs() > 1e-3
            || dev.blacks.abs() > 1e-3;
        let color_on = dev.saturation.abs() > 1e-3 || dev.vibrance.abs() > 1e-3;
        let curve_on = dev.tone_curve != default_tone_curve();
        let denoise_on = self.doc.layers.iter().any(|l| {
            l.enabled && matches!(&l.kind, EditLayerKind::AiDenoise(ai) if ai.enabled)
        });
        let sharpen_on = self.doc.layers.iter().any(|l| {
            l.enabled && matches!(&l.kind, EditLayerKind::AiSharpen(ai) if ai.enabled)
        });
        let lb_on = self.doc.layers.iter().any(|l| {
            l.enabled && matches!(&l.kind, EditLayerKind::AiLensBlur(ai) if ai.enabled)
        });
        let detail_on = dev.clarity.abs() > 1e-3
            || dev.dehaze.abs() > 1e-3
            || dev.texture.abs() > 1e-3
            || dev.structure.abs() > 1e-3
            || dev.sharpen.abs() > 1e-3
            || dev.denoise.abs() > 1e-3
            || dev.blur.abs() > 1e-3
            || dev.grain.abs() > 1e-3
            || dev.color_grain.abs() > 1e-3
            || dev.vignette.abs() > 1e-3;

        let develop_on = wb_on || light_on || color_on;
        let active_tab: Option<&'static str> = if let Some(key) = pending_jump {
            ui.data_mut(|d| d.insert_temp(active_tab_id, key));
            Some(key)
        } else {
            ui.data(|d| d.get_temp::<&'static str>(active_tab_id))
        };
        let mut tabs: Vec<(&'static str, &str, &str, bool, bool)> = vec![
            // (jump_key, icon_or_short_label, tooltip, is_icon, is_on)
            ("exif", "info", "EXIF / Metadata", true, false),
            ("crop", "scissors", "Crop & Transform", true, crop_on),
            ("layers", "layers", "Layers", true, layers_on),
            ("masks", "brush", "Masks", true, masks_on),
            ("develop", "sliders", "Develop (Presets, WB, Light, Color)", true, develop_on),
            ("curve", "swap", "Tone Curve", true, curve_on),
        ];
        if cfg!(feature = "ai-denoise") {
            tabs.push(("ai_denoise", "DN", "AI Denoise", false, denoise_on));
        }
        if cfg!(feature = "ai-sharpen") {
            tabs.push(("ai_sharpen", "SH", "AI Sharpen", false, sharpen_on));
        }
        if cfg!(feature = "ai-lens-blur") {
            tabs.push(("ai_lens_blur", "LB", "AI Lens Blur", false, lb_on));
        }
        tabs.push(("detail", "focus_peak", "Presence & Detail", true, detail_on));
        tabs.push(("export", "export", "Export", true, false));
        let tabs = &tabs;

        ui.allocate_ui_with_layout(
            Vec2::new(30.0, height),
            egui::Layout::top_down(egui::Align::Center),
            |ui| {
                let rail_rect = ui.max_rect();
                ui.painter().line_segment(
                    [rail_rect.left_top(), rail_rect.left_bottom()],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 22)),
                );
                ui.add_space(4.0);
                ui.spacing_mut().item_spacing.y = 4.0;
                // Auto-collapse (accordion) mode toggle button
                let (acc_rect, acc_resp) =
                    ui.allocate_exact_size(Vec2::new(26.0, 22.0), egui::Sense::click());
                let acc_fill = if accordion_on {
                    Color32::from_rgb(37, 99, 235)
                } else if acc_resp.hovered() {
                    Color32::from_rgba_unmultiplied(255, 255, 255, 28)
                } else {
                    Color32::from_rgba_unmultiplied(255, 255, 255, 10)
                };
                ui.painter()
                    .rect_filled(acc_rect, CornerRadius::same(4), acc_fill);
                let acc_tint = if accordion_on {
                    Color32::WHITE
                } else {
                    Color32::from_rgb(148, 163, 184)
                };
                let acc_icon = self.icons.image("minus_square", 14.0, acc_tint);
                let acc_icon_rect =
                    egui::Rect::from_center_size(acc_rect.center(), Vec2::splat(14.0));
                acc_icon.paint_at(ui, acc_icon_rect);
                let acc_tip = if accordion_on {
                    "Auto-collapse: ON (only one section stays expanded)"
                } else {
                    "Auto-collapse: OFF (click to collapse all & keep one section open)"
                };
                if acc_resp.on_hover_text(acc_tip).clicked() {
                    accordion_toggled = true;
                }
                ui.painter().line_segment(
                    [
                        egui::pos2(acc_rect.left() + 2.0, acc_rect.bottom() + 2.0),
                        egui::pos2(acc_rect.right() - 2.0, acc_rect.bottom() + 2.0),
                    ],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 24)),
                );
                ui.add_space(2.0);
                egui::ScrollArea::vertical()
                    .id_salt("rawsuite_inspector_tab_strip_scroll")
                    .auto_shrink([false, false])
                    .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
                    .show(ui, |ui| {
                for &(key, label, tooltip, is_icon, is_on) in tabs {
                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::new(26.0, 26.0), egui::Sense::click());
                    let hovered = resp.hovered();
                    let is_active = active_tab == Some(key);
                    if is_active {
                        ui.painter().rect_filled(
                            rect,
                            CornerRadius::same(5),
                            Color32::from_rgba_unmultiplied(37, 99, 235, 95),
                        );
                        ui.painter().rect_filled(
                            egui::Rect::from_min_max(
                                egui::pos2(rect.left() - 2.0, rect.top() + 4.0),
                                egui::pos2(rect.left() + 0.5, rect.bottom() - 4.0),
                            ),
                            CornerRadius::same(1),
                            Color32::from_rgb(59, 130, 246),
                        );
                    } else if hovered {
                        ui.painter().rect_filled(
                            rect,
                            CornerRadius::same(5),
                            Color32::from_rgba_unmultiplied(255, 255, 255, 24),
                        );
                    }
                    let tint = if is_active {
                        Color32::WHITE
                    } else if is_on {
                        Color32::from_rgb(241, 245, 249)
                    } else if hovered {
                        Color32::from_rgb(226, 232, 240)
                    } else {
                        Color32::from_rgb(148, 163, 184)
                    };
                    if is_icon {
                        let img = self.icons.image(label, 14.0, tint);
                        let icon_rect = egui::Rect::from_center_size(rect.center(), Vec2::splat(14.0));
                        img.paint_at(ui, icon_rect);
                    } else {
                        ui.painter().text(
                            rect.center(),
                            egui::Align2::CENTER_CENTER,
                            label,
                            egui::FontId::proportional(9.5),
                            tint,
                        );
                    }
                    if is_on {
                        ui.painter().circle_filled(
                            egui::pos2(rect.right() - 4.0, rect.top() + 4.0),
                            3.0,
                            Color32::from_rgb(34, 197, 94),
                        );
                    }
                    let tip = if is_on {
                        format!("{tooltip} (ON)")
                    } else {
                        tooltip.to_string()
                    };
                    if resp.on_hover_text(tip).clicked() {
                        ui.data_mut(|d| {
                            d.insert_temp(jump_id, key);
                            d.insert_temp(active_tab_id, key);
                        });
                    }
                }
                    });
            },
        );
        accordion_toggled
    }

    fn next_layer_id(&self) -> u64 {
        self.doc
            .layers
            .iter()
            .map(|l| l.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    }

    fn add_develop_layer(&mut self, mask_ids: Option<Vec<u64>>) -> usize {
        self.doc.ensure_layers();
        let id = self.next_layer_id();
        let count = self
            .doc
            .layers
            .iter()
            .filter(|l| matches!(l.kind, EditLayerKind::Develop(_)))
            .count()
            + 1;
        self.doc.layers.push(EditLayer {
            id,
            label: format!("Develop {count}"),
            enabled: true,
            mask_ids: mask_ids.unwrap_or_default(),
            mask_opacities: std::collections::HashMap::new(),
            kind: EditLayerKind::Develop(DevelopParams::default()),
        });
        self.selected_layer_id = Some(id);
        self.doc.layers.len() - 1
    }

    fn add_ai_denoise_layer(&mut self, mask_ids: Option<Vec<u64>>, enabled: bool) -> usize {
        self.doc.ensure_layers();
        let id = self.next_layer_id();
        let count = self
            .doc
            .layers
            .iter()
            .filter(|l| matches!(l.kind, EditLayerKind::AiDenoise(_)))
            .count()
            + 1;
        let masks = mask_ids.unwrap_or_default();
        let avail = ai_worker::model_availability();
        let default_denoise_model_id = if avail.denoise_model_available(&self.settings.ai_denoise_model_id) {
            self.settings.ai_denoise_model_id.clone()
        } else {
            avail
                .first_available_denoise_model_id()
                .unwrap_or(&self.settings.ai_denoise_model_id)
                .to_string()
        };
        let mut ai = rawsuite_develop_core::AiDenoiseParams {
            enabled,
            model_id: default_denoise_model_id,
            mask_ids: masks.clone(),
            ..Default::default()
        };
        ai.mask_id = None;
        let insert_idx = self
            .doc
            .layers
            .iter()
            .position(|l| matches!(l.kind, EditLayerKind::Develop(_)))
            .unwrap_or(self.doc.layers.len());
        self.doc.layers.insert(
            insert_idx,
            EditLayer {
                id,
                label: if count == 1 {
                    "AI Denoise".to_string()
                } else {
                    format!("AI Denoise {count}")
                },
                enabled,
                mask_ids: masks,
                mask_opacities: std::collections::HashMap::new(),
                kind: EditLayerKind::AiDenoise(ai),
            },
        );
        self.selected_layer_id = Some(id);
        insert_idx
    }

    fn add_ai_sharpen_layer(&mut self, mask_ids: Option<Vec<u64>>, enabled: bool) -> usize {
        self.doc.ensure_layers();
        let id = self.next_layer_id();
        let count = self
            .doc
            .layers
            .iter()
            .filter(|l| matches!(l.kind, EditLayerKind::AiSharpen(_)))
            .count()
            + 1;
        let masks = mask_ids.unwrap_or_default();
        let mut ai = rawsuite_develop_core::AiSharpenParams {
            enabled,
            model_id: self.settings.ai_sharpen_model_id.clone(),
            mask_ids: masks.clone(),
            ..Default::default()
        };
        ai.mask_id = None;
        let insert_idx = self
            .doc
            .layers
            .iter()
            .position(|l| matches!(l.kind, EditLayerKind::Develop(_)))
            .unwrap_or(self.doc.layers.len());
        self.doc.layers.insert(
            insert_idx,
            EditLayer {
                id,
                label: if count == 1 {
                    "AI Sharpen".to_string()
                } else {
                    format!("AI Sharpen {count}")
                },
                enabled,
                mask_ids: masks,
                mask_opacities: std::collections::HashMap::new(),
                kind: EditLayerKind::AiSharpen(ai),
            },
        );
        self.selected_layer_id = Some(id);
        insert_idx
    }

    fn add_ai_lens_blur_layer(&mut self, mask_ids: Option<Vec<u64>>, enabled: bool) -> usize {
        self.doc.ensure_layers();
        let id = self.next_layer_id();
        let count = self
            .doc
            .layers
            .iter()
            .filter(|l| matches!(l.kind, EditLayerKind::AiLensBlur(_)))
            .count()
            + 1;
        let masks = mask_ids.unwrap_or_default();
        let default_depth_model_id = ai_worker::model_availability()
            .first_available_depth_model_id()
            .unwrap_or(rawsuite_develop_core::AI_LENS_BLUR_V2_BASE_MODEL_ID)
            .to_string();
        let lb = rawsuite_develop_core::AiLensBlurParams {
            enabled,
            model_id: default_depth_model_id,
            mask_id: None,
            mask_ids: masks.clone(),
            ..Default::default()
        };
        let insert_idx = self
            .doc
            .layers
            .iter()
            .position(|l| matches!(l.kind, EditLayerKind::Develop(_)))
            .unwrap_or(self.doc.layers.len());
        self.doc.layers.insert(
            insert_idx,
            EditLayer {
                id,
                label: if count == 1 {
                    "AI Lens Blur".to_string()
                } else {
                    format!("AI Lens Blur {count}")
                },
                enabled,
                mask_ids: masks,
                mask_opacities: std::collections::HashMap::new(),
                kind: EditLayerKind::AiLensBlur(lb),
            },
        );
        self.selected_layer_id = Some(id);
        insert_idx
    }

    fn select_layer(&mut self, id: u64) {
        self.selected_layer_id = Some(id);
        let checked_ids: Vec<u64> = self
            .doc
            .layers
            .iter()
            .find(|l| l.id == id)
            .map(|l| l.mask_ids.clone())
            .unwrap_or_default();
        let already_checked = self
            .mask_editor_selected
            .is_some_and(|sel| checked_ids.contains(&sel) && self.doc.masks.iter().any(|m| m.id == sel));
        if !already_checked {
            let next_mask = checked_ids
                .iter()
                .copied()
                .find(|mid| self.doc.masks.iter().any(|m| m.id == *mid && m.enabled))
                .or_else(|| {
                    checked_ids
                        .iter()
                        .copied()
                        .find(|mid| self.doc.masks.iter().any(|m| m.id == *mid))
                });
            if self.mask_editor_selected != next_mask {
                self.mask_editor_selected = next_mask;
                self.mask_overlay_key = None;
                if next_mask.is_none() {
                    self.mask_paint_mode = false;
                    self.mask_stroke_active = false;
                    if self.mask_segment_target_id.is_some() {
                        self.mask_segment_mode = false;
                        self.mask_segment_target_id = None;
                    }
                }
            }
        }
    }

    fn render_layers_editor(&mut self, ui: &mut egui::Ui) {
        self.doc.ensure_layers();
        self.ensure_selected_layer();

        ui.horizontal_wrapped(|ui| {
            if ui
                .button("+ Develop Layer")
                .on_hover_text("Add a new Develop adjustment layer")
                .clicked()
            {
                self.add_develop_layer(None);
                self.sync_legacy_from_layers();
                self.mark_dirty_and_push_history_labeled(None, Some("Add Develop Layer"));
            }
            if cfg!(feature = "ai-denoise")
                && ui
                    .button("+ AI Denoise")
                    .on_hover_text("Add a new AI Denoise layer")
                    .clicked()
            {
                self.add_ai_denoise_layer(None, true);
                self.sync_legacy_from_layers();
                self.mark_dirty_and_push_history_labeled(None, Some("Add AI Denoise Layer"));
            }
            if cfg!(feature = "ai-sharpen")
                && ui
                    .button("+ AI Sharpen")
                    .on_hover_text("Add a new AI Sharpen layer")
                    .clicked()
            {
                self.add_ai_sharpen_layer(None, true);
                self.sync_legacy_from_layers();
                self.mark_dirty_and_push_history_labeled(None, Some("Add AI Sharpen Layer"));
            }
            if cfg!(feature = "ai-lens-blur")
                && ui
                    .button("+ AI Lens Blur")
                    .on_hover_text("Add a new AI depth-aware Lens Blur layer")
                    .clicked()
            {
                let idx = self.add_ai_lens_blur_layer(None, true);
                let model_id = match &self.doc.layers[idx].kind {
                    EditLayerKind::AiLensBlur(lb) => lb.model_id.clone(),
                    _ => rawsuite_develop_core::AI_LENS_BLUR_V2_BASE_MODEL_ID.to_string(),
                };
                self.request_depth_estimation(model_id, false);
                self.sync_legacy_from_layers();
                self.mark_dirty_and_push_history_labeled(None, Some("Add AI Lens Blur Layer"));
            }
        });

        let len = self.doc.layers.len();
        let mut swap_req: Option<(usize, usize)> = None;
        let mut move_req: Option<(usize, usize)> = None;
        let mut delete_idx: Option<usize> = None;
        let mut toggle_changed = false;
        let mut attach_mask_req: Option<(usize, u64)> = None;
        let mut detach_mask_req: Option<(usize, u64)> = None;
        let mut edit_mask_req: Option<(u64, u64)> = None;

        let drag_id = egui::Id::unique("rawsuite_layer_drag_src");
        let mut dragging_src: Option<usize> = ui
            .data(|d| d.get_temp::<usize>(drag_id))
            .filter(|&i| i < len);
        let mut row_bounds: Vec<(usize, egui::Rect)> = Vec::with_capacity(len);

        for idx in 0..len {
            let id = self.doc.layers[idx].id;
            let selected = self.selected_layer_id == Some(id);
            let mut enabled = self.doc.layers[idx].enabled;
            let label = self.doc.layers[idx].label.clone();
            let assigned_masks: Vec<(u64, String)> = self.doc.layers[idx]
                .mask_ids
                .iter()
                .filter_map(|mid| {
                    self.doc
                        .masks
                        .iter()
                        .find(|m| m.id == *mid)
                        .map(|m| (*mid, m.label.clone()))
                })
                .collect();
            let unassigned_masks: Vec<(u64, String)> = self
                .doc
                .masks
                .iter()
                .filter(|m| !self.doc.layers[idx].mask_ids.contains(&m.id))
                .map(|m| (m.id, m.label.clone()))
                .collect();

            let is_renaming = self.renaming_layer_id == Some(id);
            let is_being_dragged = dragging_src == Some(idx);
            let row_resp = ui.horizontal(|ui| {
                let handle_color = if is_being_dragged {
                    Color32::from_rgb(96, 165, 250)
                } else {
                    Color32::from_rgb(100, 116, 139)
                };
                let (handle_rect, handle_resp) =
                    ui.allocate_exact_size(Vec2::new(10.0, 18.0), egui::Sense::drag());
                let grip_painter = ui.painter();
                for r in 0..3 {
                    let cy = handle_rect.center().y + (r as f32 - 1.0) * 4.5;
                    for c in 0..2 {
                        let cx = handle_rect.center().x + (c as f32 - 0.5) * 3.5;
                        grip_painter.circle_filled(egui::pos2(cx, cy), 1.05, handle_color);
                    }
                }
                let handle_resp = handle_resp.on_hover_text("Drag to reorder layer");
                if handle_resp.dragged() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                } else if handle_resp.hovered() && len > 1 {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                }
                if len > 1 && handle_resp.drag_started() {
                    dragging_src = Some(idx);
                    ui.data_mut(|d| d.insert_temp(drag_id, idx));
                }

                if ui
                    .checkbox(&mut enabled, "")
                    .on_hover_text("Apply this layer to image (does not change which layer is being edited)")
                    .changed()
                {
                    let mut trigger_depth: Option<String> = None;
                    self.doc.layers[idx].enabled = enabled;
                    if let EditLayerKind::AiDenoise(ai) = &mut self.doc.layers[idx].kind {
                        ai.enabled = enabled;
                    } else if let EditLayerKind::AiSharpen(ai) = &mut self.doc.layers[idx].kind {
                        ai.enabled = enabled;
                    } else if let EditLayerKind::AiLensBlur(ai) = &mut self.doc.layers[idx].kind {
                        ai.enabled = enabled;
                        if enabled {
                            trigger_depth = Some(ai.model_id.clone());
                        }
                    }
                    if let Some(model_id) = trigger_depth {
                        self.depth_error = None;
                        self.request_depth_estimation(model_id, false);
                    }
                    toggle_changed = true;
                }
                if is_renaming {
                    let mut rename_buf = self.doc.layers[idx].label.clone();
                    let rename = ui.add(
                        egui::TextEdit::singleline(&mut rename_buf)
                            .hint_text("Layer name")
                            .desired_width(115.0),
                    );
                    if rename.changed() {
                        self.doc.layers[idx].label = rename_buf;
                        let group = format!("layer_rename_{id}");
                        self.mark_dirty_and_push_history_labeled(
                            Some(&group),
                            Some("Rename Layer"),
                        );
                    }
                    if rename.lost_focus()
                        || ui.input(|i| {
                            i.key_pressed(egui::Key::Enter) || i.key_pressed(egui::Key::Escape)
                        })
                    {
                        self.end_drag_if_any();
                        self.renaming_layer_id = None;
                    }
                } else {
                    let label_text = if selected {
                        RichText::new(&label).color(Color32::WHITE).strong()
                    } else if enabled {
                        RichText::new(&label)
                    } else {
                        RichText::new(&label).weak()
                    };
                    let btn = if selected {
                        egui::Button::new(label_text)
                            .fill(Color32::from_rgb(37, 99, 235))
                            .sense(egui::Sense::click_and_drag())
                    } else {
                        egui::Button::new(label_text).sense(egui::Sense::click_and_drag())
                    };
                    let btn_resp = ui
                        .add(btn)
                        .on_hover_text("Click to edit · Drag to reorder");
                    if len > 1 && btn_resp.drag_started() {
                        dragging_src = Some(idx);
                        ui.data_mut(|d| d.insert_temp(drag_id, idx));
                    }
                    if btn_resp.dragged() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                    }
                    if btn_resp.clicked() && dragging_src.is_none() {
                        self.select_layer(id);
                    }
                    if selected {
                        ui.label(
                            RichText::new("EDIT")
                                .size(9.5)
                                .strong()
                                .color(Color32::WHITE)
                                .background_color(Color32::from_rgb(29, 78, 216)),
                        )
                        .on_hover_text("Sliders below edit this layer");
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add_enabled(len > 1, egui::Button::new(self.icons.image("trash", 12.0, Color32::WHITE)).small())
                        .on_hover_text("Delete layer")
                        .clicked()
                    {
                        delete_idx = Some(idx);
                    }
                    if ui
                        .add_enabled(
                            idx + 1 < len,
                            egui::Button::new(self.icons.image("arrow_down", 12.0, Color32::WHITE))
                                .small(),
                        )
                        .on_hover_text("Move layer down")
                        .clicked()
                    {
                        swap_req = Some((idx, idx + 1));
                    }
                    if ui
                        .add_enabled(
                            idx > 0,
                            egui::Button::new(self.icons.image("arrow_up", 12.0, Color32::WHITE))
                                .small(),
                        )
                        .on_hover_text("Move layer up")
                        .clicked()
                    {
                        swap_req = Some((idx, idx - 1));
                    }
                    let pencil_icon = if is_renaming {
                        self.icons.image("check", 12.0, Color32::WHITE)
                    } else {
                        self.icons.image("pencil", 12.0, Color32::WHITE)
                    };
                    let pencil_tip = if is_renaming {
                        "Finish renaming layer"
                    } else {
                        "Rename layer"
                    };
                    if ui
                        .add(egui::Button::new(pencil_icon).small())
                        .on_hover_text(pencil_tip)
                        .clicked()
                    {
                        self.select_layer(id);
                        if is_renaming {
                            self.end_drag_if_any();
                            self.renaming_layer_id = None;
                        } else {
                            self.renaming_layer_id = Some(id);
                        }
                    }
                });
            });

            let row_rect = row_resp.response.rect;
            if is_being_dragged {
                ui.painter().rect_stroke(
                    row_rect.expand(1.5),
                    CornerRadius::same(4),
                    Stroke::new(1.0, Color32::from_rgb(59, 130, 246)),
                    egui::StrokeKind::Inside,
                );
            }
            // 1 -> n layer-to-mask mapping row underneath each layer
            let mask_row_resp = ui.indent(("layer_mask_map", id), |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                    ui.label(
                        RichText::new("↳")
                            .size(10.5)
                            .color(Color32::from_rgb(100, 116, 139)),
                    );
                    if assigned_masks.is_empty() {
                        ui.label(
                            RichText::new("Whole Image")
                                .size(10.5)
                                .color(Color32::from_rgb(148, 163, 184)),
                        );
                    } else {
                        for (mid, mlabel) in &assigned_masks {
                            let mask_is_editing =
                                selected && self.mask_editor_selected == Some(*mid);
                            let chip_fill = if mask_is_editing {
                                Color32::from_rgb(29, 78, 216)
                            } else {
                                Color32::from_rgb(20, 46, 36)
                            };
                            let chip_stroke = if mask_is_editing {
                                Stroke::new(1.0, Color32::from_rgb(96, 165, 250))
                            } else {
                                Stroke::new(1.0, Color32::from_rgb(52, 128, 86))
                            };
                            let chip_text_color = if mask_is_editing {
                                Color32::WHITE
                            } else {
                                Color32::from_rgb(134, 239, 172)
                            };
                            egui::Frame::new()
                                .fill(chip_fill)
                                .stroke(chip_stroke)
                                .corner_radius(CornerRadius::same(4))
                                .inner_margin(egui::Margin::symmetric(5, 1))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 3.0;
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(mlabel)
                                                        .size(10.5)
                                                        .color(chip_text_color),
                                                )
                                                .frame(false),
                                            )
                                            .on_hover_text(
                                                "Click to select this layer & mask for editing",
                                            )
                                            .clicked()
                                        {
                                            edit_mask_req = Some((id, *mid));
                                        }
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new("×")
                                                        .size(10.5)
                                                        .color(Color32::from_rgb(203, 213, 225)),
                                                )
                                                .frame(false),
                                            )
                                            .on_hover_text("Remove this mask from layer")
                                            .clicked()
                                        {
                                            detach_mask_req = Some((idx, *mid));
                                        }
                                    });
                                });
                        }
                    }
                    if !unassigned_masks.is_empty() {
                        ui.menu_button(
                            RichText::new("+ Mask")
                                .size(10.0)
                                .color(Color32::from_rgb(148, 163, 184)),
                            |ui| {
                                for (mid, mlabel) in &unassigned_masks {
                                    if ui.button(mlabel).clicked() {
                                        attach_mask_req = Some((idx, *mid));
                                        ui.close();
                                    }
                                }
                            },
                        )
                        .response
                        .on_hover_text("Assign an existing mask to this layer");
                    }
                });
            });
            row_bounds.push((idx, row_rect.union(mask_row_resp.response.rect)));
            ui.add_space(2.0);
        }

        if let Some(src_idx) = dragging_src {
            let pointer_y = ui.input(|i| i.pointer.hover_pos().or(i.pointer.latest_pos()).map(|p| p.y));
            let primary_down = ui.input(|i| i.pointer.primary_down());
            if let Some(py) = pointer_y {
                let mut insert_at = row_bounds.len();
                for (pos, &(_, rect)) in row_bounds.iter().enumerate() {
                    if py < rect.center().y {
                        insert_at = pos;
                        break;
                    }
                }
                if !row_bounds.is_empty() {
                    let line_y = if insert_at == 0 {
                        row_bounds[0].1.top() - 1.0
                    } else if insert_at >= row_bounds.len() {
                        row_bounds[row_bounds.len() - 1].1.bottom() + 1.0
                    } else {
                        (row_bounds[insert_at - 1].1.bottom() + row_bounds[insert_at].1.top()) * 0.5
                    };
                    let min_x = row_bounds[0].1.left();
                    let max_x = row_bounds[0].1.right();
                    let accent = Color32::from_rgb(59, 130, 246);
                    let painter = ui.painter();
                    painter.line_segment(
                        [egui::pos2(min_x, line_y), egui::pos2(max_x, line_y)],
                        Stroke::new(2.0, accent),
                    );
                    painter.circle_filled(egui::pos2(min_x, line_y), 3.0, accent);
                    painter.circle_filled(egui::pos2(max_x, line_y), 3.0, accent);
                }
                if !primary_down {
                    move_req = Some((src_idx, insert_at));
                    ui.data_mut(|d| d.remove::<usize>(drag_id));
                }
            } else if !primary_down {
                ui.data_mut(|d| d.remove::<usize>(drag_id));
            }
        }

        if let Some((lid, mid)) = edit_mask_req {
            self.selected_layer_id = Some(lid);
            self.mask_editor_selected = Some(mid);
            self.mask_paint_mode = false;
            self.mask_stroke_active = false;
        }
        if let Some((lidx, mid)) = attach_mask_req
            && lidx < self.doc.layers.len()
        {
            let layer = &mut self.doc.layers[lidx];
            if !layer.mask_ids.contains(&mid) {
                layer.mask_ids.push(mid);
                if let EditLayerKind::AiDenoise(ai) = &mut layer.kind {
                    ai.mask_ids = layer.mask_ids.clone();
                    ai.mask_id = None;
                } else if let EditLayerKind::AiSharpen(ai) = &mut layer.kind {
                    ai.mask_ids = layer.mask_ids.clone();
                    ai.mask_id = None;
                } else if let EditLayerKind::AiLensBlur(ai) = &mut layer.kind {
                    ai.mask_ids = layer.mask_ids.clone();
                    ai.mask_id = None;
                }
                self.sync_legacy_from_layers();
                self.mark_dirty_and_push_history_labeled(None, Some("Assign Mask to Layer"));
            }
        }
        if let Some((lidx, mid)) = detach_mask_req
            && lidx < self.doc.layers.len()
        {
            let layer = &mut self.doc.layers[lidx];
            layer.mask_ids.retain(|&m| m != mid);
            if let EditLayerKind::AiDenoise(ai) = &mut layer.kind {
                ai.mask_ids = layer.mask_ids.clone();
                ai.mask_id = None;
            } else if let EditLayerKind::AiSharpen(ai) = &mut layer.kind {
                ai.mask_ids = layer.mask_ids.clone();
                ai.mask_id = None;
            } else if let EditLayerKind::AiLensBlur(ai) = &mut layer.kind {
                ai.mask_ids = layer.mask_ids.clone();
                ai.mask_id = None;
            }
            self.sync_legacy_from_layers();
            self.mark_dirty_and_push_history_labeled(None, Some("Remove Mask from Layer"));
        }

        if let Some(idx) = self.selected_layer_index() {
            let active = &self.doc.layers[idx];
            if !active.enabled {
                ui.label(
                    RichText::new(format!(
                        "Editing \"{}\" (unchecked — not applied to preview)",
                        active.label
                    ))
                    .size(10.5)
                    .color(Color32::from_rgb(251, 191, 36)),
                );
            } else {
                ui.label(
                    RichText::new(format!("Editing: {}  ·  checkbox = apply", active.label))
                        .size(10.5)
                        .weak(),
                );
            }
        }
        if toggle_changed {
            self.sync_legacy_from_layers();
            self.mark_dirty_and_push_history_labeled(None, Some("Toggle Layer"));
        }
        if let Some((a, b)) = swap_req {
            self.doc.layers.swap(a, b);
            self.sync_legacy_from_layers();
            self.mark_dirty_and_push_history_labeled(None, Some("Reorder Layers"));
        }
        if let Some((from, insert_at)) = move_req
            && move_layer_to_slot(&mut self.doc.layers, from, insert_at)
        {
            self.sync_legacy_from_layers();
            self.mark_dirty_and_push_history_labeled(None, Some("Reorder Layers"));
        }
        if let Some(idx) = delete_idx
            && self.doc.layers.len() > 1
        {
            let removed = self.doc.layers.remove(idx);
            if self.selected_layer_id == Some(removed.id) {
                self.selected_layer_id = self.doc.layers.first().map(|l| l.id);
            }
            self.sync_legacy_from_layers();
            self.mark_dirty_and_push_history_labeled(None, Some("Delete Layer"));
        }
    }

    fn render_masks_editor(&mut self, ui: &mut egui::Ui) {
        let has_image = self.loaded.is_some();
        let avail = ai_worker::model_availability();
        let can_detect_semantic =
            cfg!(feature = "ai-masking") && has_image && !self.mask_detection_processing && avail.semantic_ade20k;
        let can_detect =
            cfg!(feature = "ai-masking") && has_image && !self.mask_detection_processing && avail.mobile_sam;
        let semantic_tip = if !avail.semantic_ade20k {
            "Semantic masking model not included in this build"
        } else {
            "Automatically detect and mask the main subject"
        };
        let sam_tip = if !avail.mobile_sam {
            "AI Select (MobileSAM) model not included in this build"
        } else {
            "Click an object or region in the image to generate a mask"
        };

        // Row 1: Semantic AI detection buttons
        if cfg!(feature = "ai-masking") {
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(can_detect_semantic, egui::Button::new("Detect Subject"))
                    .on_disabled_hover_text(semantic_tip)
                    .on_hover_text(semantic_tip)
                    .clicked()
                {
                    self.mask_segment_mode = false;
                    self.start_semantic_mask_detection(
                        rawsuite_develop_ai::SemanticMaskTarget::Subject,
                    );
                }
                if ui
                    .add_enabled(can_detect_semantic, egui::Button::new("Detect Sky"))
                    .on_disabled_hover_text(semantic_tip)
                    .on_hover_text("Automatically detect and mask the sky region")
                    .clicked()
                {
                    self.mask_segment_mode = false;
                    self.start_semantic_mask_detection(rawsuite_develop_ai::SemanticMaskTarget::Sky);
                }
                if ui
                    .add_enabled(can_detect_semantic, egui::Button::new("Detect Background"))
                    .on_disabled_hover_text(semantic_tip)
                    .on_hover_text("Automatically detect and mask background regions")
                    .clicked()
                {
                    self.mask_segment_mode = false;
                    self.start_semantic_mask_detection(
                        rawsuite_develop_ai::SemanticMaskTarget::Background,
                    );
                }
            });
        }

        // Row 2: Manual brush & point-prompted AI Select
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(has_image, egui::Button::new("New Brush Mask"))
                .on_hover_text("Create a new empty brush mask and start painting")
                .clicked()
            {
                if let Some(id) = self
                    .doc
                    .masks
                    .iter()
                    .map(|mask| mask.id)
                    .max()
                    .unwrap_or(0)
                    .checked_add(1)
                {
                    let label = format!("Brush Mask {}", self.doc.masks.len() + 1);
                    self.doc.masks.push(MaskLayer {
                        id,
                        label,
                        kind: MaskKind::Brush,
                        develop_override: DevelopParams::default(),
                        local_adjustments_enabled: false,
                        enabled: true,
                        brush_strokes: Vec::new(),
                        linear_gradient: None,
                        radial_gradient: None,
                        segmentation: None,
                        segmentation_model_id: None,
                        segmentation_feather: 0.0,
                        invert: false,
                        opacity: 1.0,
                    });
                    self.check_and_select_mask(id);
                    self.mask_paint_mode = true;
                    self.mask_segment_mode = false;
                    self.mark_dirty_and_push_history_labeled(None, Some("Create Brush Mask"));
                } else {
                    self.show_toast("No available mask IDs.", true);
                }
            }
            let ai_select_new_active =
                self.mask_segment_mode && self.mask_segment_target_id.is_none();
            let ai_select_btn = if ai_select_new_active {
                egui::Button::new(RichText::new("Stop AI Select").color(Color32::WHITE))
                    .fill(Color32::from_rgb(37, 99, 235))
            } else {
                egui::Button::new("AI Select")
            };
            if cfg!(feature = "ai-masking")
                && ui
                    .add_enabled(can_detect, ai_select_btn)
                    .on_disabled_hover_text(sam_tip)
                    .on_hover_text(sam_tip)
                    .clicked()
            {
                if ai_select_new_active {
                    self.mask_segment_mode = false;
                } else {
                    self.mask_segment_mode = true;
                    self.mask_segment_target_id = None;
                }
                self.mask_paint_mode = false;
                self.mask_stroke_active = false;
                self.mask_detection_error = None;
            }
            if ui
                .add_enabled(has_image, egui::Button::new("Linear Gradient"))
                .on_hover_text("Create a linear gradient mask and drag its handles on the photo")
                .clicked()
            {
                self.create_gradient_mask(MaskKind::LinearGradient);
            }
            if ui
                .add_enabled(has_image, egui::Button::new("Radial Gradient"))
                .on_hover_text("Create a radial gradient mask and drag its handles on the photo")
                .clicked()
            {
                self.create_gradient_mask(MaskKind::RadialGradient);
            }
        });

        // Row 3: Shared Brush Mask Sliders & buttons in a collapsible section
        let has_selected_mask = self
            .mask_editor_selected
            .is_some_and(|sel| self.doc.masks.iter().any(|m| m.id == sel));
        if !has_selected_mask && self.mask_paint_mode {
            self.mask_paint_mode = false;
            self.mask_stroke_active = false;
        }
        let brush_state = egui::collapsing_header::CollapsingState::load_with_default_open(
            ui.ctx(),
            ui.make_persistent_id("brush_mask_controls"),
            true,
        );
        let brush_collapsed = !brush_state.is_open();
        let brush_header = brush_state.show_header(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Brush Mask Controls");
                if brush_collapsed && self.mask_paint_mode {
                    let (indicator_icon, indicator_text) = if self.mask_brush_subtract {
                        ("pencil", "Eraser ON")
                    } else {
                        ("brush", "Brush ON")
                    };
                    ui.add(self.icons.image(
                        indicator_icon,
                        12.0,
                        Color32::from_rgb(74, 222, 128),
                    ));
                    ui.label(
                        RichText::new(format!(" {indicator_text}"))
                            .color(Color32::from_rgb(74, 222, 128))
                            .strong()
                            .size(11.0),
                    );
                }
            });
        });
        brush_header.body(|ui| {
            ui.add_enabled_ui(has_image, |ui| {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Slider::new(&mut self.mask_brush_radius, 0.002..=0.15)
                            .text("Brush size")
                            .logarithmic(true),
                    )
                    .on_hover_text(
                        "Hold Ctrl and scroll in the viewport while painting to resize the brush",
                    );
                    if ui
                        .add_enabled(
                            (self.mask_brush_radius - 0.03).abs() > 1e-4,
                            egui::Button::new(self.icons.image("refresh_cw", 12.0, Color32::WHITE))
                                .small(),
                        )
                        .on_hover_text("Reset Brush size")
                        .clicked()
                    {
                        self.mask_brush_radius = 0.03;
                    }
                });
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Slider::new(&mut self.mask_brush_feather, 0.0..=3.0)
                            .text("Brush feather")
                            .custom_formatter(|value, _| format!("{:.0}%", value * 100.0)),
                    );
                    if ui
                        .add_enabled(
                            self.mask_brush_feather > 1e-4,
                            egui::Button::new(self.icons.image("refresh_cw", 12.0, Color32::WHITE))
                                .small(),
                        )
                        .on_hover_text("Reset Brush feather")
                        .clicked()
                    {
                        self.mask_brush_feather = 0.0;
                    }
                });
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Slider::new(&mut self.mask_ai_sensitivity, 0.0..=1.0)
                            .text("AI detail")
                            .custom_formatter(|value, _| format!("{:.0}%", value * 100.0)),
                    )
                    .on_hover_text(
                        "<=15%: fast single pass. >15%: zoomed boundary-tile MobileSAM refinement + 3x3 color guided filter. >=35%: adds local alpha matting and higher sensitivity for faint wingtips & tail wisps.",
                    );
                    if ui
                        .add_enabled(
                            (self.mask_ai_sensitivity - 0.5).abs() > 1e-3,
                            egui::Button::new(self.icons.image("refresh_cw", 12.0, Color32::WHITE))
                                .small(),
                        )
                        .on_hover_text("Reset AI detail to 50%")
                        .clicked()
                    {
                        self.mask_ai_sensitivity = 0.5;
                    }
                });
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.mask_brush_subtract, false, "Brush");
                    ui.selectable_value(&mut self.mask_brush_subtract, true, "Eraser");
                    let paint_label = if self.mask_paint_mode {
                        "Stop painting"
                    } else {
                        "Paint mask"
                    };
                    if ui
                        .add_enabled(has_selected_mask, egui::Button::new(paint_label))
                        .on_disabled_hover_text("Select any mask to paint or erase")
                        .clicked()
                    {
                        self.mask_paint_mode = !self.mask_paint_mode;
                        self.mask_segment_mode = false;
                        self.mask_segment_target_id = None;
                        self.mask_stroke_active = false;
                    }
                    let updating_this_mask = self.mask_segment_mode
                        && self.mask_segment_target_id.is_some()
                        && self.mask_segment_target_id == self.mask_editor_selected;
                    let ai_update_btn = if updating_this_mask {
                        let label = if self.mask_brush_subtract {
                            "Stop AI Erase"
                        } else {
                            "Stop AI Select"
                        };
                        let color = if self.mask_brush_subtract {
                            Color32::from_rgb(185, 28, 28)
                        } else {
                            Color32::from_rgb(37, 99, 235)
                        };
                        egui::Button::new(RichText::new(label).color(Color32::WHITE)).fill(color)
                    } else if self.mask_brush_subtract {
                        egui::Button::new("AI Erase")
                    } else {
                        egui::Button::new("AI Select")
                    };
                    if cfg!(feature = "ai-masking")
                        && ui
                            .add_enabled(has_selected_mask && can_detect, ai_update_btn)
                            .on_hover_text(
                                "Click or drag on the image to add/subtract an AI selection on this mask (Eraser or Alt subtracts)",
                            )
                            .on_disabled_hover_text(if !avail.mobile_sam {
                                "AI Select (MobileSAM) model not included in this build"
                            } else {
                                "Select any mask to refine it with AI Select"
                            })
                            .clicked()
                    {
                        if updating_this_mask {
                            self.mask_segment_mode = false;
                            self.mask_segment_target_id = None;
                        } else {
                            self.mask_segment_mode = true;
                            self.mask_segment_target_id = self.mask_editor_selected;
                            self.mask_paint_mode = false;
                            self.mask_stroke_active = false;
                            self.mask_detection_error = None;
                        }
                    }
                    if ui
                        .add_enabled(has_selected_mask, egui::Button::new("Clear"))
                        .on_hover_text("Clear all content from this mask while keeping its name and layer assignments")
                        .on_disabled_hover_text("Select any mask to clear its content")
                        .clicked()
                        && let Some(mask_id) = self.mask_editor_selected
                        && let Some(mask) = self.doc.masks.iter_mut().find(|m| m.id == mask_id)
                    {
                        mask.segmentation = None;
                        mask.segmentation_model_id = None;
                        mask.brush_strokes.clear();
                        mask.linear_gradient = None;
                        mask.radial_gradient = None;
                        mask.invert = false;
                        mask.kind = MaskKind::Brush;
                        self.mask_stroke_active = false;
                        self.mask_overlay_key = None;
                        if let Some(loaded) = &mut self.loaded {
                            loaded.dirty_gpu = true;
                        }
                        self.mark_dirty_and_push_history_labeled(None, Some("Clear Mask Content"));
                    }
                });
            });
            if self.mask_paint_mode {
                ui.label(
                    RichText::new("Drag on the image to paint; hold Alt to erase temporarily.")
                        .weak()
                        .size(10.5),
                );
            } else if self.mask_segment_mode && self.mask_segment_target_id.is_some() {
                ui.label(
                    RichText::new(
                        "Click or drag on the image to add AI Select to this mask; use Eraser or hold Alt to subtract.",
                    )
                    .weak()
                    .size(10.5),
                );
            }
        });

        // Row 4: Unselect All, Merge, & Intersect Checked Masks
        ui.horizontal_wrapped(|ui| {
            let selected_mask_ids = self.selected_layer_mask_ids();
            let can_unselect = !self.doc.masks.is_empty()
                && (!selected_mask_ids.is_empty() || self.mask_editor_selected.is_some());
            if ui
                .add_enabled(can_unselect, egui::Button::new("Unselect All Masks"))
                .on_hover_text("Uncheck all masks on the selected layer")
                .clicked()
            {
                let mut changed = false;
                if let Some(layer_idx) = self.selected_layer_index()
                    && !self.doc.layers[layer_idx].mask_ids.is_empty()
                {
                    self.doc.layers[layer_idx].mask_ids.clear();
                    if let EditLayerKind::AiDenoise(ai) = &mut self.doc.layers[layer_idx].kind {
                        ai.mask_ids.clear();
                        ai.mask_id = None;
                    } else if let EditLayerKind::AiSharpen(ai) =
                        &mut self.doc.layers[layer_idx].kind
                    {
                        ai.mask_ids.clear();
                        ai.mask_id = None;
                    } else if let EditLayerKind::AiLensBlur(ai) =
                        &mut self.doc.layers[layer_idx].kind
                    {
                        ai.mask_ids.clear();
                        ai.mask_id = None;
                    }
                    changed = true;
                }
                self.mask_editor_selected = None;
                self.mask_paint_mode = false;
                self.mask_stroke_active = false;
                if changed {
                    self.sync_legacy_from_layers();
                    self.mark_dirty_and_push_history_labeled(None, Some("Unselect All Masks"));
                }
            }
            let checked_count = selected_mask_ids.len();
            if ui
                .add_enabled(checked_count >= 2, egui::Button::new("Merge Checked"))
                .on_hover_text("Merge all checked masks into a single combined mask (union)")
                .clicked()
            {
                self.pending_mask_combine = Some((selected_mask_ids.clone(), true));
            }
            if ui
                .add_enabled(checked_count >= 2, egui::Button::new("Intersect Checked"))
                .on_hover_text("Intersect all checked masks into their overlapping region")
                .clicked()
            {
                self.pending_mask_combine = Some((selected_mask_ids, false));
            }
        });

        self.render_selected_gradient_controls(ui);

        if self.mask_segment_mode {
            ui.label(
                RichText::new("Click or drag a path over a subject, object, sky, or background area.")
                    .weak()
                    .size(10.5),
            );
        }
        if self.mask_detection_processing {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Segmenting selection…");
                if ui.button("Cancel").clicked() {
                    self.cancel_mask_detection();
                }
            });
        } else if let Some(error) = &self.mask_detection_error {
            ui.label(RichText::new(error).color(Color32::LIGHT_RED).size(10.5));
        } else if let Some(elapsed_ms) = self.last_mask_detection_ms {
            ui.label(
                RichText::new(format!("AI selection ready · {elapsed_ms:.0} ms"))
                    .weak()
                    .size(10.5),
            );
        }

        if self.doc.masks.is_empty() {
            ui.label(RichText::new("Create a brush mask or run a detector to add a mask.").weak());
            return;
        }

        let mask_ids = self
            .doc
            .masks
            .iter()
            .map(|mask| mask.id)
            .collect::<Vec<_>>();
        for id in mask_ids {
            let Some(mask_index) = self.doc.masks.iter().position(|mask| mask.id == id) else {
                continue;
            };
            let selected = self.mask_editor_selected == Some(id);
            let label = self.doc.masks[mask_index].label.clone();
            let mut enabled = self
                .selected_layer_index()
                .is_some_and(|lidx| self.doc.layers[lidx].mask_ids.contains(&id));
            let local_enabled = self.doc.masks[mask_index].local_adjustments_enabled
                && self.doc.masks[mask_index].develop_override != DevelopParams::default();
            let mut select_mask = false;
            let mut duplicate_mask = false;
            let mut delete_mask = false;
            let response = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id(("mask_layer", id)),
                selected,
            )
            .show_header(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .checkbox(&mut enabled, "")
                        .on_hover_text("Apply this mask to the selected layer (does not change which mask is being edited)")
                        .changed()
                    {
                        if let Some(lidx) = self.selected_layer_index() {
                            let layer = &mut self.doc.layers[lidx];
                            if enabled {
                                if !layer.mask_ids.contains(&id) {
                                    layer.mask_ids.push(id);
                                }
                            } else {
                                layer.mask_ids.retain(|&m| m != id);
                            }
                            if let EditLayerKind::AiDenoise(ai) = &mut layer.kind {
                                ai.mask_ids = layer.mask_ids.clone();
                                ai.mask_id = None;
                            } else if let EditLayerKind::AiSharpen(ai) = &mut layer.kind {
                                ai.mask_ids = layer.mask_ids.clone();
                                ai.mask_id = None;
                            } else if let EditLayerKind::AiLensBlur(ai) = &mut layer.kind {
                                ai.mask_ids = layer.mask_ids.clone();
                                ai.mask_id = None;
                            }
                            self.sync_legacy_from_layers();
                        }
                        self.mark_dirty_and_push_history(None);
                    }
                    let name_text = if selected {
                        RichText::new(&label).color(Color32::WHITE).strong()
                    } else if enabled {
                        RichText::new(&label)
                    } else {
                        RichText::new(&label).weak()
                    };
                    let name_btn = if selected {
                        egui::Button::new(name_text)
                            .fill(Color32::from_rgb(37, 99, 235))
                    } else {
                        egui::Button::new(name_text).selected(false)
                    };
                    if ui
                        .add(name_btn)
                        .on_hover_text("Click to select this mask for editing")
                        .clicked()
                    {
                        select_mask = true;
                    }
                    if selected {
                        ui.label(
                            RichText::new("EDIT")
                                .size(9.5)
                                .strong()
                                .color(Color32::WHITE)
                                .background_color(Color32::from_rgb(29, 78, 216)),
                        )
                        .on_hover_text("Currently selected for editing");
                    }
                    let overlay_shown = !self.hidden_mask_overlays.contains(&id);
                    let eye_icon = if overlay_shown && self.mask_overlay_visible {
                        self.icons.image(
                            "eye",
                            12.0,
                            Color32::from_rgb(56, 189, 248),
                        )
                    } else {
                        self.icons.image("eye", 12.0, Color32::from_rgb(148, 163, 184))
                    };
                    let eye_tip = if !self.mask_overlay_visible {
                        "Mask overlays are globally hidden (enable Show Overlays below)"
                    } else if overlay_shown {
                        "Hide this mask's overlay"
                    } else {
                        "Show this mask's overlay"
                    };
                    if ui
                        .add_enabled(self.mask_overlay_visible, egui::Button::new(eye_icon).small())
                        .on_hover_text(eye_tip)
                        .clicked()
                    {
                        super::viewport::toggle_mask_overlay_visibility(
                            &mut self.hidden_mask_overlays,
                            id,
                        );
                        self.mask_overlay_key = None;
                    }
                    if ui
                        .small_button(self.icons.image("duplicate", 12.0, Color32::WHITE))
                        .on_hover_text("Duplicate mask")
                        .clicked()
                    {
                        duplicate_mask = true;
                    }
                    if ui
                        .small_button(self.icons.image("trash", 12.0, Color32::WHITE))
                        .on_hover_text("Delete mask")
                        .clicked()
                    {
                        delete_mask = true;
                    }
                    if local_enabled {
                        ui.label(RichText::new("Local").weak().size(10.0));
                    }
                });
            });
            if duplicate_mask {
                self.duplicate_mask(id);
            }
            if delete_mask {
                self.pending_delete_mask = Some((id, label));
            }
            if select_mask {
                let next_selected = if selected { None } else { Some(id) };
                self.mask_editor_selected = next_selected;
                if next_selected.is_none() {
                    self.mask_paint_mode = false;
                }
                self.mask_stroke_active = false;
            }
            response.body(|ui| self.render_mask_layer_controls(ui, id));
        }

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if ui
                .checkbox(&mut self.mask_overlay_visible, "Show Overlays")
                .changed()
            {
                self.ui_state.mask_overlay_visible = self.mask_overlay_visible;
                self.ui_state_dirty = true;
            }
            if ui
                .add_enabled(
                    self.mask_overlay_visible,
                    egui::Checkbox::new(&mut self.mask_overlay_outline_only, "Outline only"),
                )
                .on_hover_text("Show only the boundary outline of mask overlays")
                .changed()
            {
                self.ui_state.mask_overlay_outline_only = self.mask_overlay_outline_only;
                self.ui_state_dirty = true;
            }
        });
    }

    fn render_mask_layer_controls(&mut self, ui: &mut egui::Ui, id: u64) {
        let Some(mask_index) = self.doc.masks.iter().position(|mask| mask.id == id) else {
            return;
        };
        let mut label = self.doc.masks[mask_index].label.clone();
        let rename = ui.add(
            egui::TextEdit::singleline(&mut label)
                .hint_text("Mask name")
                .desired_width(ui.available_width()),
        );
        if rename.changed() {
            self.doc.masks[mask_index].label = label;
            let group = format!("mask_rename_{id}");
            self.mark_dirty_and_push_history(Some(&group));
        }
        if rename.lost_focus() {
            self.end_drag_if_any();
        }

        if ui
            .button("Invert Mask")
            .on_hover_text(
                "Bake mask inversion into the mask raster so brush and AI Select edits apply directly",
            )
            .clicked()
        {
            let (width, height) = self.doc.masks[mask_index]
                .segmentation
                .as_ref()
                .map(|r| (r.width, r.height))
                .or_else(|| self.loaded.as_ref().map(|l| (l.proxy_w, l.proxy_h)))
                .unwrap_or((1024, 1024));
            let mut baked_source = self.doc.masks[mask_index].clone();
            baked_source.opacity = 1.0;
            if let Ok(mut coverage) =
                rawsuite_develop_core::rasterize_mask_layer(&baked_source, width, height)
            {
                for px in &mut coverage {
                    *px = 255u8.saturating_sub(*px);
                }
                if let Ok(raster) =
                    rawsuite_develop_core::compress_mask_raster(width, height, &coverage)
                {
                    let mask = &mut self.doc.masks[mask_index];
                    mask.segmentation = Some(raster);
                    mask.brush_strokes.clear();
                    mask.linear_gradient = None;
                    mask.radial_gradient = None;
                    mask.invert = false;
                    if matches!(
                        mask.kind,
                        MaskKind::LinearGradient | MaskKind::RadialGradient | MaskKind::Brush
                    ) {
                        mask.kind = MaskKind::AiSelection;
                    }
                    self.mask_overlay_key = None;
                    if let Some(loaded) = &mut self.loaded {
                        loaded.dirty_gpu = true;
                    }
                    self.mark_dirty_and_push_history_labeled(None, Some("Invert Mask"));
                }
            }
        }

        let mut opacity_pct = self.doc.masks[mask_index].opacity.clamp(0.0, 1.0) * 100.0;
        ui.horizontal(|ui| {
            let resp = ui.add(
                egui::Slider::new(&mut opacity_pct, 0.0..=100.0)
                    .text("Mask Opacity (%)")
                    .fixed_decimals(0),
            );
            if resp.double_clicked() {
                self.doc.masks[mask_index].opacity = 1.0;
                self.mark_dirty_and_push_history_labeled(None, Some("Reset Mask Opacity"));
            } else if resp.changed() {
                self.doc.masks[mask_index].opacity = (opacity_pct / 100.0).clamp(0.0, 1.0);
                let group = format!("mask_opacity_{id}");
                self.mark_dirty_and_push_history(Some(&group));
            }
            if resp.drag_stopped() {
                self.end_drag_if_any();
            }
        });

        let is_brush_mask = self.doc.masks[mask_index].kind == MaskKind::Brush;
        if let Some(long_edge) = self.doc.masks[mask_index]
            .segmentation
            .as_ref()
            .map(|r| r.width.max(r.height).max(1) as f32)
            .or_else(|| {
                is_brush_mask.then(|| {
                    self.loaded
                        .as_ref()
                        .map(|l| l.proxy_w.max(l.proxy_h).max(1) as f32)
                        .unwrap_or(2048.0)
                })
            })
        {
            let default_feather = 0.0;
            let mut feather_px = self.doc.masks[mask_index].segmentation_feather * long_edge;
            let slider_label = if is_brush_mask {
                "Brush edge feather (px)"
            } else {
                "AI edge feather (px at mask size)"
            };
            ui.horizontal(|ui| {
                let response =
                    ui.add(egui::Slider::new(&mut feather_px, 0.0..=128.0).text(slider_label));
                if response.changed() {
                    self.doc.masks[mask_index].segmentation_feather =
                        (feather_px / long_edge).clamp(0.0, 0.125);
                    self.mark_dirty_and_push_history(Some("mask_segmentation_feather"));
                }
                if response.drag_stopped() {
                    self.end_drag_if_any();
                }
                if ui
                    .add_enabled(
                        (self.doc.masks[mask_index].segmentation_feather - default_feather).abs()
                            > 1e-5,
                        egui::Button::new(self.icons.image("refresh_cw", 12.0, Color32::WHITE))
                                .small(),
                    )
                    .on_hover_text("Reset edge feather")
                    .clicked()
                {
                    self.doc.masks[mask_index].segmentation_feather = default_feather;
                    self.mark_dirty_and_push_history_labeled(
                        None,
                        Some("Reset Edge Feather"),
                    );
                }
            });
        }

        if !self.doc.masks[mask_index].brush_strokes.is_empty()
            && ui.button("Clear brush strokes").clicked()
        {
            self.doc.masks[mask_index].brush_strokes.clear();
            self.mask_stroke_active = false;
            self.mark_dirty_and_push_history_labeled(None, Some("Clear Brush Strokes"));
        }
    }

    fn create_gradient_mask(&mut self, kind: MaskKind) {
        let Some(id) = self
            .doc
            .masks
            .iter()
            .map(|mask| mask.id)
            .max()
            .unwrap_or(0)
            .checked_add(1)
        else {
            self.show_toast("No available mask IDs.", true);
            return;
        };
        let (label_prefix, linear_gradient, radial_gradient) = match kind {
            MaskKind::LinearGradient => (
                "Linear Gradient",
                Some(rawsuite_develop_core::LinearGradientMask::default()),
                None,
            ),
            MaskKind::RadialGradient => (
                "Radial Gradient",
                None,
                Some(rawsuite_develop_core::RadialGradientMask::default()),
            ),
            _ => return,
        };
        let label = format!("{label_prefix} {}", self.doc.masks.len() + 1);
        self.doc.masks.push(MaskLayer {
            id,
            label,
            kind,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            enabled: true,
            brush_strokes: Vec::new(),
            linear_gradient,
            radial_gradient,
            segmentation: None,
            segmentation_model_id: None,
            segmentation_feather: 0.0,
            invert: false,
            opacity: 1.0,
        });
        self.check_and_select_mask(id);
        self.mask_paint_mode = false;
        self.mask_segment_mode = false;
        self.mask_stroke_active = false;
        self.mark_dirty_and_push_history_labeled(None, Some(&format!("Create {label_prefix}")));
    }

    pub(super) fn duplicate_mask(&mut self, id: u64) {
        let Some(mask_index) = self.doc.masks.iter().position(|mask| mask.id == id) else {
            return;
        };
        let new_id = self
            .doc
            .masks
            .iter()
            .map(|mask| mask.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let mut copy = self.doc.masks[mask_index].clone();
        copy.id = new_id;
        let base_label = copy.label.trim();
        let mut new_label = format!("{base_label} Copy");
        let mut n = 2usize;
        while self.doc.masks.iter().any(|m| m.label == new_label) {
            new_label = format!("{base_label} Copy {n}");
            n += 1;
        }
        copy.label = new_label.clone();
        let insert_at = (mask_index + 1).min(self.doc.masks.len());
        self.doc.masks.insert(insert_at, copy);
        self.mask_editor_selected = Some(new_id);
        self.mask_paint_mode = false;
        self.mask_segment_mode = false;
        self.mask_stroke_active = false;
        self.mask_overlay_key = None;
        self.show_toast(format!("Duplicated mask: {new_label}"), false);
        self.mark_dirty_and_push_history_labeled(None, Some("Duplicate Mask"));
    }

    pub(super) fn combine_checked_masks(&mut self, selected_mask_ids: &[u64], union: bool) {
        let checked_masks: Vec<MaskLayer> = self
            .doc
            .masks
            .iter()
            .filter(|m| selected_mask_ids.contains(&m.id))
            .cloned()
            .collect();
        let (mut rw, mut rh) = checked_masks
            .iter()
            .filter_map(|m| m.segmentation.as_ref().map(|r| (r.width, r.height)))
            .max_by_key(|(w, h)| (*w as u64) * (*h as u64))
            .unwrap_or_else(|| {
                self.loaded
                    .as_ref()
                    .map(|l| (l.proxy_w.max(1), l.proxy_h.max(1)))
                    .unwrap_or((1024, 1024))
            });
        let max_dim = rw.max(rh);
        if max_dim > 2048 {
            let s = 2048.0 / max_dim as f32;
            rw = ((rw as f32 * s).round() as u32).max(1);
            rh = ((rh as f32 * s).round() as u32).max(1);
        }
        let insert_at = self
            .doc
            .masks
            .iter()
            .position(|m| selected_mask_ids.contains(&m.id))
            .unwrap_or(0);
        let new_id = self
            .doc
            .masks
            .iter()
            .map(|mask| mask.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let combined = if union {
            rawsuite_develop_core::mask::merge_mask_layers(&checked_masks, new_id, rw, rh)
        } else {
            rawsuite_develop_core::mask::intersect_mask_layers(&checked_masks, new_id, rw, rh)
        };
        if let Ok(combined) = combined {
            let removed_ids: Vec<u64> = checked_masks.iter().map(|m| m.id).collect();
            self.doc.masks.retain(|m| !removed_ids.contains(&m.id));
            let pos = insert_at.min(self.doc.masks.len());
            self.doc.masks.insert(pos, combined);
            for layer in &mut self.doc.layers {
                let had_any = layer.mask_ids.iter().any(|id| removed_ids.contains(id));
                for rid in &removed_ids {
                    layer.remove_mask_id(*rid);
                }
                if had_any && !layer.mask_ids.contains(&new_id) {
                    layer.mask_ids.push(new_id);
                    if let EditLayerKind::AiDenoise(ai) = &mut layer.kind {
                        ai.mask_ids = layer.mask_ids.clone();
                    } else if let EditLayerKind::AiSharpen(ai) = &mut layer.kind {
                        ai.mask_ids = layer.mask_ids.clone();
                    } else if let EditLayerKind::AiLensBlur(ai) = &mut layer.kind {
                        ai.mask_ids = layer.mask_ids.clone();
                    }
                }
            }
            self.mask_editor_selected = Some(new_id);
            self.mask_paint_mode = false;
            self.mask_segment_mode = false;
            self.mask_stroke_active = false;
            self.sync_legacy_from_layers();
            let action = if union { "Merge Masks" } else { "Intersect Masks" };
            self.mark_dirty_and_push_history_labeled(None, Some(action));
        }
    }

    fn render_selected_gradient_controls(&mut self, ui: &mut egui::Ui) {
        let Some(selected_id) = self.mask_editor_selected else {
            return;
        };
        let Some(idx) = self.doc.masks.iter().position(|m| m.id == selected_id) else {
            return;
        };
        if let Some(mut grad) = self.doc.masks[idx].linear_gradient.clone() {
            ui.label(
                RichText::new("Drag the green (start) and red (end) handles on the photo.")
                    .weak()
                    .size(10.5),
            );
            let mut changed = false;
            let mut stopped = false;
            ui.horizontal(|ui| {
                let r1 = ui.add(egui::Slider::new(&mut grad.start[1], 0.0..=1.0).text("Start Y"));
                changed |= r1.changed();
                stopped |= r1.drag_stopped();
            });
            ui.horizontal(|ui| {
                let r2 = ui.add(egui::Slider::new(&mut grad.end[1], 0.0..=1.0).text("End Y"));
                changed |= r2.changed();
                stopped |= r2.drag_stopped();
            });
            if changed {
                self.doc.masks[idx].linear_gradient = Some(grad);
                self.mark_dirty_and_push_history(Some("linear_gradient"));
            }
            if stopped {
                self.end_drag_if_any();
            }
        } else if let Some(mut rad) = self.doc.masks[idx].radial_gradient.clone() {
            ui.label(
                RichText::new("Drag the center or edge handles on the photo.")
                    .weak()
                    .size(10.5),
            );
            let mut changed = false;
            let mut stopped = false;
            let rf = ui.add(egui::Slider::new(&mut rad.feather, 0.0..=1.0).text("Feather"));
            changed |= rf.changed();
            stopped |= rf.drag_stopped();
            if changed {
                self.doc.masks[idx].radial_gradient = Some(rad);
                self.mark_dirty_and_push_history(Some("radial_gradient"));
            }
            if stopped {
                self.end_drag_if_any();
            }
        }
    }

    fn render_ai_preview_status(
        &mut self,
        ui: &mut egui::Ui,
        enabled: bool,
        has_image: bool,
        feature_name: &str,
    ) {
        let active_stage = self
            .ai_preview_progress
            .map(|(stage, _, _)| stage)
            .unwrap_or_else(|| {
                if self.doc.develop.ai_denoise.enabled {
                    "AI Denoise"
                } else {
                    "AI Sharpen"
                }
            });
        let is_active_stage = active_stage == feature_name;

        if enabled && has_image {
            if self.ai_preview_processing {
                if is_active_stage && ui.button("Cancel preview").clicked() {
                    self.cancel_ai_preview();
                }
            } else if !self.settings.auto_ai_preview
                && ui.button("Generate Preview").clicked() {
                    self.ai_manual_trigger = true;
                    self.last_ai_key = None;
                }
        }

        if !has_image {
            ui.label(RichText::new(format!("Open an image to use {feature_name}.")).weak());
        } else if enabled {
            if let Some(error) = &self.ai_preview_error {
                ui.label(RichText::new(error).color(Color32::LIGHT_RED));
            } else if self.ai_preview_processing {
                if !is_active_stage {
                    let status = if feature_name == "AI Denoise" {
                        "Applied; finishing AI Sharpen…"
                    } else {
                        "Queued after AI Denoise…"
                    };
                    ui.label(RichText::new(status).weak());
                    return;
                }
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Building viewport preview…");
                });
                if let Some((stage, completed, total)) = self.ai_preview_progress
                    && stage == feature_name
                {
                    let frac = if total > 0 {
                        (completed as f32 / total as f32).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let eta_text = if completed > 0
                        && completed < total
                        && let Some(started) = self.ai_preview_started_at
                    {
                        let elapsed = started.elapsed().as_secs_f32();
                        let remaining = elapsed * ((total - completed) as f32 / completed as f32);
                        format!(" · ~{remaining:.0}s left")
                    } else {
                        String::new()
                    };
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .text(format!("{stage}: {:.0}%{eta_text}", frac * 100.0)),
                    );
                }
            } else if self.ai_preview_cancelled {
                ui.label(RichText::new("Preview cancelled.").weak());
            } else if let Some(elapsed_ms) = self.last_ai_ms {
                ui.label(RichText::new(format!("Preview ready · {elapsed_ms:.0} ms")).weak());
            } else if !self.settings.auto_ai_preview {
                ui.label(
                    RichText::new("Automatic AI preview is disabled; click Generate Preview.")
                        .weak(),
                );
            } else {
                ui.label(RichText::new("AI preview will update shortly.").weak());
            }
        }
    }

    pub(super) fn render_tone_curve_editor(&mut self, ui: &mut egui::Ui) {
        let w = (ui.available_width() - 24.0).clamp(160.0, 260.0);
        let size = Vec2::new(w, (w * 0.64).clamp(130.0, 168.0));
        let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
        let painter = ui.painter_at(rect);

        painter.rect(
            rect,
            CornerRadius::same(4),
            Color32::from_rgb(22, 24, 28),
            Stroke::new(1.0, Color32::from_rgb(55, 58, 66)),
            egui::StrokeKind::Inside,
        );

        // 4x4 grid
        let grid_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 18));
        for i in 1..4 {
            let t = i as f32 / 4.0;
            let gx = rect.left() + rect.width() * t;
            let gy = rect.top() + rect.height() * t;
            painter.line_segment(
                [Pos2::new(gx, rect.top()), Pos2::new(gx, rect.bottom())],
                grid_stroke,
            );
            painter.line_segment(
                [Pos2::new(rect.left(), gy), Pos2::new(rect.right(), gy)],
                grid_stroke,
            );
        }

        // Diagonal identity reference
        painter.line_segment(
            [rect.left_bottom(), rect.right_top()],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 40)),
        );

        // Background luminance histogram + under/overexposure clipping highlight
        if let Some(loaded) = &self.loaded {
            let luma = &loaded.histogram.luma;
            let total: u64 = luma.iter().map(|&v| v as u64).sum();
            let peak = luma[4..252].iter().copied().max().unwrap_or(1).max(1) as f32;
            let bin_w = rect.width() / 256.0;
            for (b, &cnt) in luma.iter().enumerate() {
                if cnt == 0 {
                    continue;
                }
                let h = ((cnt as f32 / peak).min(1.0)) * rect.height() * 0.88;
                let x0 = rect.left() + b as f32 * bin_w;
                let color = if b <= 2 {
                    Color32::from_rgba_unmultiplied(64, 140, 255, 130)
                } else if b >= 253 {
                    Color32::from_rgba_unmultiplied(255, 72, 72, 130)
                } else {
                    Color32::from_rgba_unmultiplied(170, 180, 195, 48)
                };
                painter.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(x0, rect.bottom() - h),
                        Pos2::new((x0 + bin_w).max(x0 + 1.0), rect.bottom()),
                    ),
                    0.0,
                    color,
                );
            }
            if total > 0 {
                let under_pct = (luma[0..=2].iter().map(|&v| v as u64).sum::<u64>() as f32
                    / total as f32)
                    * 100.0;
                let over_pct = (luma[253..=255].iter().map(|&v| v as u64).sum::<u64>() as f32
                    / total as f32)
                    * 100.0;
                if under_pct > 0.05 {
                    painter.rect_filled(
                        Rect::from_min_max(
                            rect.left_top(),
                            Pos2::new(rect.left() + 4.0, rect.bottom()),
                        ),
                        0.0,
                        Color32::from_rgba_unmultiplied(64, 140, 255, 160),
                    );
                    painter.text(
                        Pos2::new(rect.left() + 7.0, rect.bottom() - 4.0),
                        egui::Align2::LEFT_BOTTOM,
                        format!("{under_pct:.1}%"),
                        egui::FontId::proportional(10.0),
                        Color32::from_rgb(110, 175, 255),
                    );
                }
                if over_pct > 0.05 {
                    painter.rect_filled(
                        Rect::from_min_max(
                            Pos2::new(rect.right() - 4.0, rect.top()),
                            rect.right_bottom(),
                        ),
                        0.0,
                        Color32::from_rgba_unmultiplied(255, 72, 72, 160),
                    );
                    painter.text(
                        Pos2::new(rect.right() - 7.0, rect.top() + 4.0),
                        egui::Align2::RIGHT_TOP,
                        format!("{over_pct:.1}%"),
                        egui::FontId::proportional(10.0),
                        Color32::from_rgb(255, 110, 110),
                    );
                }
            }
        }

        let tone_curve_conflict = self.shared_tone_curve().is_none();
        if tone_curve_conflict {
            ui.label(
                RichText::new("Tone curve differs across checked masks (disabled until resolved).")
                    .weak()
                    .size(10.5),
            );
        } else {
            let mut curve = self.active_develop_params().tone_curve.clone();
            if curve.len() < 2 {
                curve = default_tone_curve();
                self.apply_develop_edit(|d| d.tone_curve = curve.clone());
            } else {
                let mut sorted = curve.clone();
                sorted.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
                if sorted != curve {
                    self.apply_develop_edit(|d| d.tone_curve = sorted.clone());
                }
            }
        }

        let to_screen = |pt: [f32; 2]| -> Pos2 {
            Pos2::new(
                rect.left() + pt[0].clamp(0.0, 1.0) * rect.width(),
                rect.bottom() - pt[1].clamp(0.0, 1.0) * rect.height(),
            )
        };
        let to_norm = |pos: Pos2| -> [f32; 2] {
            [
                ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0),
                ((rect.bottom() - pos.y) / rect.height().max(1.0)).clamp(0.0, 1.0),
            ]
        };

        // Curve polyline
        let display_curve = self
            .shared_tone_curve()
            .unwrap_or_else(default_tone_curve);
        let mut line_pts = Vec::with_capacity(65);
        for i in 0..=64 {
            let x = i as f32 / 64.0;
            let y = eval_tone_curve(&display_curve, x);
            line_pts.push(to_screen([x, y]));
        }
        painter.add(egui::Shape::line(
            line_pts,
            Stroke::new(2.0, Color32::from_rgb(235, 240, 248)),
        ));

        // Handle pointer interaction
        if !tone_curve_conflict && resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(pos) = resp.interact_pointer_pos() {
                let hit = display_curve
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        let da = to_screen(**a).distance(pos);
                        let db = to_screen(**b).distance(pos);
                        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .filter(|(_, pt)| to_screen(**pt).distance(pos) < 12.0)
                    .map(|(i, _)| i);

                if let Some(idx) = hit {
                    self.active_curve_point = Some(idx);
                } else {
                    let norm = to_norm(pos);
                    let mut next_curve = display_curve.clone();
                    next_curve.push(norm);
                    next_curve.sort_by(|a, b| {
                        a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    self.active_curve_point = next_curve.iter().position(|p| {
                        (p[0] - norm[0]).abs() < 1e-4 && (p[1] - norm[1]).abs() < 1e-4
                    });
                    self.apply_develop_edit(|d| d.tone_curve = next_curve.clone());
                    self.mark_dirty_and_push_history(Some("tone_curve"));
                }
            }
        } else if !tone_curve_conflict && resp.dragged_by(egui::PointerButton::Primary) {
            if let (Some(idx), Some(pos)) = (self.active_curve_point, resp.interact_pointer_pos()) {
                let len = display_curve.len();
                if idx < len {
                    let mut norm = to_norm(pos);
                    if idx == 0 {
                        norm[0] = 0.0;
                    } else if idx + 1 == len {
                        norm[0] = 1.0;
                    } else {
                        let min_x = display_curve[idx - 1][0] + 0.02;
                        let max_x = display_curve[idx + 1][0] - 0.02;
                        norm[0] = norm[0].clamp(min_x, max_x);
                    }
                    self.apply_develop_edit(|d| {
                        if idx < d.tone_curve.len() {
                            d.tone_curve[idx] = norm;
                        }
                    });
                    self.mark_dirty_and_push_history(Some("tone_curve"));
                }
            }
        } else if resp.drag_stopped() {
            self.active_curve_point = None;
            self.end_drag_if_any();
        } else if !tone_curve_conflict && (resp.secondary_clicked() || resp.double_clicked())
            && let Some(pos) = resp.interact_pointer_pos() {
                let len = display_curve.len();
                if len > 2
                    && let Some((idx, _)) = display_curve
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i > 0 && *i + 1 < len)
                        .find(|(_, pt)| to_screen(**pt).distance(pos) < 12.0)
                    {
                        self.apply_develop_edit(|d| {
                            if idx < d.tone_curve.len() {
                                d.tone_curve.remove(idx);
                            }
                        });
                        self.mark_dirty_and_push_history(None);
                    }
            }

        // Draw control points
        for (i, pt) in display_curve.iter().enumerate() {
            let p = to_screen(*pt);
            let active = self.active_curve_point == Some(i);
            painter.circle(
                p,
                if active { 5.5 } else { 4.2 },
                if active {
                    Color32::from_rgb(96, 165, 250)
                } else {
                    Color32::WHITE
                },
                Stroke::new(1.5, Color32::from_rgb(20, 24, 32)),
            );
        }

        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Click/drag to add, right-click to remove")
                    .weak()
                    .size(10.5),
            );
            if ui
                .add_enabled(!tone_curve_conflict, egui::Button::new("Reset").small())
                .clicked()
            {
                self.apply_develop_edit(|d| d.tone_curve = default_tone_curve());
                self.mark_dirty_and_push_history_labeled(None, Some("Reset Tone Curve"));
            }
        });
    }

    pub(super) fn indented_slider_f32(
        &mut self,
        ui: &mut egui::Ui,
        label: &str,
        group: &str,
        range: std::ops::RangeInclusive<f32>,
        default_val: f32,
        accessor: impl Fn(&mut DevelopParams) -> &mut f32,
    ) {
        let resp = ui.horizontal(|ui| {
            ui.add_space(16.0);
            ui.spacing_mut().slider_width = (ui.spacing().slider_width - 16.0).max(30.0);
            self.slider_f32(ui, label, group, range, default_val, accessor);
        });
        let rect = resp.response.rect;
        let stroke = ui.visuals().widgets.noninteractive.bg_stroke;
        ui.painter().vline(
            rect.left() + 6.0,
            (rect.top() + 2.0)..=(rect.bottom() - 2.0),
            stroke,
        );
    }

    pub(super) fn slider_f32(
        &mut self,
        ui: &mut egui::Ui,
        label: &str,
        group: &str,
        range: std::ops::RangeInclusive<f32>,
        default_val: f32,
        accessor: impl Fn(&mut DevelopParams) -> &mut f32,
    ) {
        let shared = self.shared_f32_value(|d| {
            let mut copy = d.clone();
            *accessor(&mut copy)
        });
        match shared {
            Ok(mut val) => {
                ui.horizontal(|ui| {
                    let resp = ui.add(develop_slider(&mut val, range, label));
                    if resp.double_clicked() {
                        val = default_val;
                        self.apply_develop_edit(|d| *accessor(d) = val);
                        let label = format!("Reset {label}");
                        self.mark_dirty_and_push_history_labeled(None, Some(&label));
                    } else if resp.changed() {
                        self.apply_develop_edit(|d| *accessor(d) = val);
                        self.mark_dirty_and_push_history(Some(group));
                    }
                    if resp.drag_stopped() {
                        self.end_drag_if_any();
                    }
                    if ui
                        .add_enabled(
                            (val - default_val).abs() > 1e-4,
                            egui::Button::new(self.icons.image("refresh_cw", 12.0, Color32::WHITE))
                                .small(),
                        )
                        .on_hover_text(format!("Reset {label}"))
                        .clicked()
                    {
                        self.apply_develop_edit(|d| *accessor(d) = default_val);
                        let reset_label = format!("Reset {label}");
                        self.mark_dirty_and_push_history_labeled(None, Some(&reset_label));
                    }
                });
            }
            Err(()) => {
                let mut placeholder = default_val;
                ui.horizontal(|ui| {
                    ui.add_enabled(false, develop_slider(&mut placeholder, range, label))
                        .on_disabled_hover_text("Conflicting values across checked masks");
                    ui.add_enabled(
                            false,
                            egui::Button::new(self.icons.image("refresh_cw", 12.0, Color32::WHITE))
                                .small(),
                        )
                        .on_disabled_hover_text("Conflicting values across checked masks");
                });
            }
        }
    }

    pub(super) fn selected_layer_index(&self) -> Option<usize> {
        self.selected_layer_id
            .and_then(|id| self.doc.layers.iter().position(|l| l.id == id))
            .or_else(|| (!self.doc.layers.is_empty()).then_some(0))
    }

    fn active_develop_layer_index(&self) -> Option<usize> {
        if let Some(idx) = self.selected_layer_index()
            && matches!(self.doc.layers[idx].kind, EditLayerKind::Develop(_))
        {
            return Some(idx);
        }
        self.doc
            .layers
            .iter()
            .position(|l| matches!(l.kind, EditLayerKind::Develop(_)))
    }

    pub(super) fn selected_layer_mask_ids(&self) -> Vec<u64> {
        self.selected_layer_index()
            .map(|idx| self.doc.layers[idx].mask_ids.clone())
            .unwrap_or_default()
    }

    fn selected_develop_layer_mask_ids(&self) -> Vec<u64> {
        self.active_develop_layer_index()
            .map(|idx| self.doc.layers[idx].mask_ids.clone())
            .unwrap_or_default()
    }

    fn layer_mask_badge(&self, layer_idx: Option<usize>) -> (Option<String>, Option<String>) {
        let Some(idx) = layer_idx else {
            return (None, None);
        };
        let layer_name = &self.doc.layers[idx].label;
        let names: Vec<String> = self.doc.layers[idx]
            .mask_ids
            .iter()
            .filter_map(|id| {
                self.doc
                    .masks
                    .iter()
                    .find(|m| m.id == *id)
                    .map(|m| m.label.clone())
            })
            .collect();
        if names.is_empty() {
            (
                Some(format!("• {layer_name} · Whole Image")),
                Some(format!("Layer: {layer_name} (Whole Image)")),
            )
        } else if names.len() == 1 {
            (
                Some(format!("• {layer_name} · {}", names[0])),
                Some(format!("Layer: {layer_name} · Mask: {}", names[0])),
            )
        } else {
            let all = names.join(", ");
            (
                Some(format!("• {layer_name} · {} +{}", names[0], names.len() - 1)),
                Some(format!("Layer: {layer_name} · Masks: {all}")),
            )
        }
    }

    fn has_checked_masks(&self) -> bool {
        !self.selected_develop_layer_mask_ids().is_empty()
    }

    fn shared_f32_value(&self, reader: impl Fn(&DevelopParams) -> f32) -> Result<f32, ()> {
        Ok(reader(self.active_develop_params()))
    }

    fn shared_tone_curve(&self) -> Option<Vec<[f32; 2]>> {
        Some(self.active_develop_params().tone_curve.clone())
    }

    fn apply_develop_edit(&mut self, mut edit: impl FnMut(&mut DevelopParams)) {
        if let Some(idx) = self.active_develop_layer_index() {
            let layer_id = self.doc.layers[idx].id;
            if let EditLayerKind::Develop(params) = &mut self.doc.layers[idx].kind {
                self.selected_layer_id = Some(layer_id);
                edit(params);
                self.sync_legacy_from_layers();
                return;
            }
        }
        edit(&mut self.doc.develop);
    }

    fn active_develop_params(&self) -> &DevelopParams {
        if let Some(idx) = self.active_develop_layer_index()
            && let EditLayerKind::Develop(params) = &self.doc.layers[idx].kind
        {
            return params;
        }
        &self.doc.develop
    }

    fn crop_slider_f32(
        &mut self,
        ui: &mut egui::Ui,
        label: &str,
        group: &str,
        range: std::ops::RangeInclusive<f32>,
        default_val: f32,
        accessor: impl Fn(&mut CropParams) -> &mut f32,
    ) {
        let mut val = *accessor(&mut self.doc.crop);
        ui.horizontal(|ui| {
            let response = ui.add(develop_slider(&mut val, range, label));
            let slider_interacted = response.dragged()
                || response.clicked()
                || response.has_focus()
                || response.lost_focus();
            if response.double_clicked() {
                *accessor(&mut self.doc.crop) = default_val;
                self.constrain_crop_to_image();
                self.crop_fit_pending = true;
                let label = format!("Reset {label}");
                self.mark_dirty_and_push_history_labeled(None, Some(&label));
            } else if response.changed() && slider_interacted {
                *accessor(&mut self.doc.crop) = val;
                self.mark_dirty_and_push_history(Some(group));
            }
            if response.drag_stopped() {
                let crop_before_clamp = self.doc.crop.clone();
                self.constrain_crop_to_image();
                if self.doc.crop != crop_before_clamp {
                    self.mark_dirty_and_push_history(Some(group));
                }
                if self.active_drag_group.as_deref() == Some(group) {
                    self.crop_fit_pending = true;
                }
                self.end_drag_if_any();
            }
            if ui
                .add_enabled(
                    (val - default_val).abs() > 1e-4,
                    egui::Button::new(self.icons.image("refresh_cw", 12.0, Color32::WHITE))
                                .small(),
                )
                .on_hover_text(format!("Reset {label}"))
                .clicked()
            {
                *accessor(&mut self.doc.crop) = default_val;
                self.constrain_crop_to_image();
                self.crop_fit_pending = true;
                let reset_label = format!("Reset {label}");
                self.mark_dirty_and_push_history_labeled(None, Some(&reset_label));
            }
        });
    }

    pub(super) fn constrain_crop_to_image(&mut self) {
        if !self.ui_state.constrain_crop_to_image {
            return;
        }
        let Some((width, height)) = self
            .loaded
            .as_ref()
            .map(|loaded| (loaded.proxy_w, loaded.proxy_h))
        else {
            return;
        };
        if self.doc.crop.region.is_none() {
            self.doc.crop.region = Some(rawsuite_develop_core::CropRegion::default());
        }
        rawsuite_develop_core::params::clamp_crop_region_to_transform(
            &mut self.doc.crop,
            width,
            height,
        );
    }

    fn reset_crop(&mut self) {
        self.doc.crop = CropParams::default();
        self.crop_fit_pending = true;
        self.mark_dirty_and_push_history_labeled(None, Some("Reset Crop"));
    }
}

/// Drag speed for the number beside a slider, in value units per point of pointer travel.
///
/// Fine-grained sliders (range span ≤ 10, e.g. Exposure −5…5 EV) get `0.01` so dragging the
/// number moves in 0.01 steps instead of the rail-matched gradient (≈0.1/point for Exposure).
/// Coarse sliders (span > 10, e.g. Contrast −100…100) keep egui's rail-matched default.
fn fine_drag_value_speed(range: &std::ops::RangeInclusive<f32>) -> Option<f64> {
    let span = range.end() - range.start();
    (span > 0.0 && span <= 10.0).then_some(0.01)
}

/// Slider used for develop/crop parameters, with [`fine_drag_value_speed`] applied to its number.
fn develop_slider<'a>(
    value: &'a mut f32,
    range: std::ops::RangeInclusive<f32>,
    label: &str,
) -> egui::Slider<'a> {
    let mut slider = egui::Slider::new(value, range.clone()).text(label);
    if let Some(speed) = fine_drag_value_speed(&range) {
        slider = slider.drag_value_speed(speed);
    }
    slider
}

fn render_ai_mask_selector(
    ui: &mut egui::Ui,
    masks: &[MaskLayer],
    mask_ids: &mut Vec<u64>,
    legacy_mask_id: &mut Option<u64>,
    mask_opacities: &mut std::collections::HashMap<u64, f32>,
) -> bool {
    let mut changed = false;
    let mut current: Vec<u64> = if !mask_ids.is_empty() {
        mask_ids.clone()
    } else {
        (*legacy_mask_id).into_iter().collect()
    };

    ui.horizontal_wrapped(|ui| {
        ui.label("Apply to:");
        let mut whole_image = current.is_empty();
        if ui.checkbox(&mut whole_image, "Whole image").changed() && whole_image {
            current.clear();
            changed = true;
        }
        for mask in masks
            .iter()
            .filter(|mask| matches!(&mask.kind, MaskKind::Brush | MaskKind::AiSelection))
        {
            let mut checked = current.contains(&mask.id);
            if ui.checkbox(&mut checked, &mask.label).changed() {
                if checked {
                    if !current.contains(&mask.id) {
                        current.push(mask.id);
                    }
                } else {
                    current.retain(|&id| id != mask.id);
                }
                changed = true;
            }
        }
    });

    for mask in masks
        .iter()
        .filter(|mask| matches!(&mask.kind, MaskKind::Brush | MaskKind::AiSelection))
    {
        if current.contains(&mask.id) {
            let mut opacity_pct =
                mask_opacities.get(&mask.id).copied().unwrap_or(1.0).clamp(0.0, 1.0) * 100.0;
            ui.horizontal(|ui| {
                ui.add_space(12.0);
                ui.label(RichText::new(format!("{} opacity:", mask.label)).size(11.0).weak());
                if ui
                    .add(
                        egui::Slider::new(&mut opacity_pct, 0.0..=100.0)
                            .suffix("%")
                            .fixed_decimals(0),
                    )
                    .changed()
                {
                    mask_opacities.insert(mask.id, (opacity_pct / 100.0).clamp(0.0, 1.0));
                    changed = true;
                }
            });
        }
    }

    if changed {
        *mask_ids = current;
        *legacy_mask_id = None;
    }
    changed
}

fn inspector_section_gap_jump(ui: &mut egui::Ui, key: &'static str, scroll_here: bool) {
    ui.add_space(10.0);
    let sep = ui.separator();
    ui.add_space(6.0);
    let section_pos_id = egui::Id::unique("rawsuite_inspector_section_positions");
    ui.data_mut(|d| {
        let positions = d.get_temp_mut_or_default::<Vec<(&'static str, f32)>>(section_pos_id);
        positions.push((key, sep.rect.top()));
    });
    if scroll_here {
        sep.scroll_to_me(Some(egui::Align::Center));
    }
}

#[allow(clippy::too_many_arguments)]
fn first_active_inspector_section(
    crop_on: bool,
    masks_on: bool,
    develop_on: bool,
    curve_on: bool,
    denoise_on: bool,
    sharpen_on: bool,
    lb_on: bool,
    detail_on: bool,
) -> &'static str {
    if crop_on {
        "crop"
    } else if masks_on {
        "masks"
    } else if develop_on {
        "develop"
    } else if curve_on {
        "curve"
    } else if denoise_on {
        "ai_denoise"
    } else if sharpen_on {
        "ai_sharpen"
    } else if lb_on {
        "ai_lens_blur"
    } else if detail_on {
        "detail"
    } else {
        "develop"
    }
}

fn section_header_label(ui: &mut egui::Ui, title: &str) -> egui::Response {
    ui.label(RichText::new(title).strong().size(14.5))
}

fn section_header_with_indicators(
    ui: &mut egui::Ui,
    title: &str,
    edit_badge: Option<&str>,
    mask_badge: Option<&str>,
    mask_tooltip: Option<&str>,
) -> egui::Response {
    ui.horizontal(|ui| {
        let resp = section_header_label(ui, title);
        if let Some(edit) = edit_badge {
            ui.label(
                RichText::new(edit)
                    .size(11.0)
                    .color(Color32::from_rgb(96, 165, 250)),
            );
        }
        if let Some(badge) = mask_badge {
            let badge_resp = ui.label(
                RichText::new(badge)
                    .size(11.0)
                    .color(Color32::from_rgb(134, 239, 172)),
            );
            if let Some(tip) = mask_tooltip {
                badge_resp.on_hover_text(tip);
            }
        }
        resp
    })
    .inner
}

/// Maps AI strength `%` (`0..=max_val`) to normalized slider position `0.0..=1.0`,
/// where the first half (`0.0..=0.5`) is `0..=100%` and the second half (`0.5..=1.0`) is `100..=max_val%`.
fn ai_strength_to_norm(value: f32, max_val: f32) -> f32 {
    let v = value.clamp(0.0, max_val);
    if v <= 100.0 {
        (v / 100.0) * 0.5
    } else if max_val > 100.0 {
        0.5 + ((v - 100.0) / (max_val - 100.0)) * 0.5
    } else {
        1.0
    }
}

/// Inverse of `ai_strength_to_norm`.
fn norm_to_ai_strength(norm: f32, max_val: f32) -> f32 {
    let t = norm.clamp(0.0, 1.0);
    if t <= 0.5 {
        (t * 2.0) * 100.0
    } else {
        100.0 + ((t - 0.5) * 2.0) * (max_val - 100.0)
    }
}

/// Renders a piece-wise slider where `[0..0.5]` covers `0..=100%` and `[0.5..1.0]` covers
/// `100..=max_val%` with a red-marked boosted zone, plus numeric input and label.
fn render_piecewise_ai_strength_slider(
    ui: &mut egui::Ui,
    id_salt: &str,
    value: &mut f32,
    max_val: f32,
    label: &str,
    enabled: bool,
) -> egui::Response {
    let mut changed = false;
    let slider_w = ui.spacing().slider_width.max(115.0);
    let track_h = 18.0;

    let mut slider_resp = ui
        .add_enabled_ui(enabled, |ui| {
            let (rect, mut resp) = ui.allocate_exact_size(
                Vec2::new(slider_w, track_h),
                egui::Sense::click_and_drag(),
            );
            let painter = ui.painter();
            let track_y = rect.center().y;
            let r = 6.0;
            let left_x = rect.left() + r;
            let right_x = rect.right() - r;
            let span = (right_x - left_x).max(1.0);
            let mid_x = left_x + span * 0.5;

            if (resp.dragged() || resp.clicked())
                && let Some(pos) = resp.interact_pointer_pos()
            {
                let norm = ((pos.x - left_x) / span).clamp(0.0, 1.0);
                let next = norm_to_ai_strength(norm, max_val).round();
                if (*value - next).abs() > 1e-3 {
                    *value = next;
                    changed = true;
                }
            }

            let norm = ai_strength_to_norm(*value, max_val);
            let knob_x = left_x + norm * span;
            let in_red = *value > 100.0;

            let normal_bg = if enabled {
                Color32::from_rgb(52, 58, 70)
            } else {
                Color32::from_rgb(38, 42, 50)
            };
            let red_bg = if enabled {
                Color32::from_rgb(120, 36, 36)
            } else {
                Color32::from_rgb(72, 32, 32)
            };

            // Left half (0..100%)
            painter.rect_filled(
                egui::Rect::from_min_max(
                    egui::Pos2::new(left_x, track_y - 3.0),
                    egui::Pos2::new(mid_x, track_y + 3.0),
                ),
                2.0,
                normal_bg,
            );
            // Right half (100..max_val% in red)
            painter.rect_filled(
                egui::Rect::from_min_max(
                    egui::Pos2::new(mid_x, track_y - 3.0),
                    egui::Pos2::new(right_x, track_y + 3.0),
                ),
                2.0,
                red_bg,
            );

            // Active fill up to knob
            let fill_left_end = knob_x.min(mid_x);
            if fill_left_end > left_x {
                painter.rect_filled(
                    egui::Rect::from_min_max(
                        egui::Pos2::new(left_x, track_y - 3.0),
                        egui::Pos2::new(fill_left_end, track_y + 3.0),
                    ),
                    2.0,
                    if enabled {
                        Color32::from_rgb(59, 130, 246)
                    } else {
                        Color32::from_rgb(68, 86, 120)
                    },
                );
            }
            if knob_x > mid_x {
                painter.rect_filled(
                    egui::Rect::from_min_max(
                        egui::Pos2::new(mid_x, track_y - 3.0),
                        egui::Pos2::new(knob_x, track_y + 3.0),
                    ),
                    2.0,
                    if enabled {
                        Color32::from_rgb(239, 68, 68)
                    } else {
                        Color32::from_rgb(130, 64, 64)
                    },
                );
            }

            // 100% midpoint tick
            painter.line_segment(
                [
                    egui::Pos2::new(mid_x, track_y - 6.0),
                    egui::Pos2::new(mid_x, track_y + 6.0),
                ],
                egui::Stroke::new(1.0, Color32::from_rgb(200, 205, 215)),
            );

            // Knob
            let knob_color = if !enabled {
                Color32::from_rgb(110, 115, 125)
            } else if in_red {
                Color32::from_rgb(248, 113, 113)
            } else {
                Color32::from_rgb(226, 232, 240)
            };
            painter.circle_filled(egui::Pos2::new(knob_x, track_y), r, knob_color);
            if resp.hovered() || resp.dragged() {
                painter.circle_stroke(
                    egui::Pos2::new(knob_x, track_y),
                    r + 1.0,
                    egui::Stroke::new(1.2, Color32::WHITE),
                );
            }

            let dv_resp = ui
                .push_id(id_salt, |ui| {
                    ui.add(
                        egui::DragValue::new(value)
                            .range(0.0..=max_val)
                            .speed(1.0)
                            .fixed_decimals(0),
                    )
                })
                .inner;
            if dv_resp.changed() {
                changed = true;
            }
            ui.label(label);
            if changed {
                resp.mark_changed();
            }
            resp
        })
        .inner;

    slider_resp = slider_resp.on_hover_text(format!(
        "0–100% (normal) | 100–{}% (boosted, red zone). Double-click to reset.",
        max_val as u32
    ));
    slider_resp
}

/// Moves element at `from` so it sits at insertion slot `insert_at` (relative to the
/// pre-removal list). Returns `true` if the order changed.
fn move_layer_to_slot<T>(items: &mut Vec<T>, from: usize, insert_at: usize) -> bool {
    let len = items.len();
    if from >= len || insert_at > len || insert_at == from || insert_at == from + 1 {
        return false;
    }
    let item = items.remove(from);
    let target = if insert_at > from {
        insert_at - 1
    } else {
        insert_at
    };
    items.insert(target, item);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fine_drag_value_speed_is_0_01_only_for_small_span_sliders() {
        // Exposure (EV) in the Light section: number drags step by 0.01, not ~0.1.
        assert_eq!(fine_drag_value_speed(&(-5.0..=5.0)), Some(0.01));
        // Other fine-grained sliders (radius, crop scale/shear) likewise.
        assert_eq!(fine_drag_value_speed(&(0.5..=3.0)), Some(0.01));
        assert_eq!(fine_drag_value_speed(&(0.5..=2.0)), Some(0.01));
        // Coarse integer sliders keep egui's rail-matched drag speed.
        assert_eq!(fine_drag_value_speed(&(-100.0..=100.0)), None);
        assert_eq!(fine_drag_value_speed(&(2000.0..=12000.0)), None);
        assert_eq!(fine_drag_value_speed(&(-150.0..=150.0)), None);
        // Degenerate range has no meaningful speed.
        assert_eq!(fine_drag_value_speed(&(1.0..=1.0)), None);
    }

    #[test]
    fn piecewise_ai_strength_slider_maps_midpoint_and_bounds() {
        assert!((ai_strength_to_norm(0.0, 2000.0) - 0.0).abs() < 1e-6);
        assert!((ai_strength_to_norm(50.0, 2000.0) - 0.25).abs() < 1e-6);
        assert!((ai_strength_to_norm(100.0, 2000.0) - 0.5).abs() < 1e-6);
        assert!((ai_strength_to_norm(1050.0, 2000.0) - 0.75).abs() < 1e-6);
        assert!((ai_strength_to_norm(2000.0, 2000.0) - 1.0).abs() < 1e-6);

        assert!((norm_to_ai_strength(0.0, 500.0) - 0.0).abs() < 1e-6);
        assert!((norm_to_ai_strength(0.25, 500.0) - 50.0).abs() < 1e-6);
        assert!((norm_to_ai_strength(0.5, 500.0) - 100.0).abs() < 1e-6);
        assert!((norm_to_ai_strength(0.75, 500.0) - 300.0).abs() < 1e-6);
        assert!((norm_to_ai_strength(1.0, 500.0) - 500.0).abs() < 1e-6);
    }

    #[test]
    fn angle_slider_does_not_mutate_unrounded_rotation_on_render() {
        let ctx = egui::Context::default();
        let mut stored_rot = -28.774536_f32;
        let mut applied = false;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let mut rot = stored_rot;
            let resp = ui.add(
                egui::Slider::new(&mut rot, -180.0..=180.0)
                    .text("Angle °")
                    .fixed_decimals(1),
            );
            let slider_interacted =
                resp.dragged() || resp.clicked() || resp.has_focus() || resp.lost_focus();
            if resp.changed() && slider_interacted {
                stored_rot = rot;
                applied = true;
            }
        });
        out.textures_delta.clear();
        assert!(!applied);
        assert!((stored_rot - (-28.774536_f32)).abs() < 1e-6);
    }

    #[test]
    fn move_layer_to_slot_reorders_without_losing_items() {
        let mut items = vec!["a", "b", "c", "d"];
        // No-op when dropping at own slot or immediately after own slot.
        assert!(!super::move_layer_to_slot(&mut items, 1, 1));
        assert!(!super::move_layer_to_slot(&mut items, 1, 2));
        assert_eq!(items, vec!["a", "b", "c", "d"]);

        // Move down: "a" (0) to before "d" (3) -> b, c, a, d.
        assert!(super::move_layer_to_slot(&mut items, 0, 3));
        assert_eq!(items, vec!["b", "c", "a", "d"]);

        // Move up: "d" (3) to top (0) -> d, b, c, a.
        assert!(super::move_layer_to_slot(&mut items, 3, 0));
        assert_eq!(items, vec!["d", "b", "c", "a"]);

        // Move to very end (insert_at == len).
        assert!(super::move_layer_to_slot(&mut items, 0, 4));
        assert_eq!(items, vec!["b", "c", "a", "d"]);
    }

    #[test]
    fn first_active_inspector_section_defaults_to_develop_and_picks_first_on() {
        assert_eq!(
            super::first_active_inspector_section(false, false, false, false, false, false, false, false),
            "develop"
        );
        assert_eq!(
            super::first_active_inspector_section(false, false, false, false, true, true, false, false),
            "ai_denoise"
        );
        assert_eq!(
            super::first_active_inspector_section(false, false, false, false, false, false, true, true),
            "ai_lens_blur"
        );
        assert_eq!(
            super::first_active_inspector_section(true, true, true, true, true, true, true, true),
            "crop"
        );
    }
}
