use super::*;

impl RawSuiteDevelopApp {
    pub(super) fn clear_exported_flag(&mut self) {
        if self.doc.last_exported_at.is_none() {
            return;
        }
        self.doc.last_exported_at = None;
        self.doc_dirty = true;
        self.update_active_filmstrip_status();
        self.flush_current_doc_to_sidecar(false);
        self.show_toast("Cleared exported flag", false);
    }

    pub(super) fn export_current_to_path(&mut self, format: ExportFormat, out_path: &Path) -> bool {
        let (Some(ctx), Some(loaded)) = (&self.gpu_ctx, &self.loaded) else {
            self.show_toast("No image loaded to export", true);
            return false;
        };
        let gpu_ctx = ctx.clone();
        let raw = Arc::clone(&loaded.raw);
        let source_path = loaded.path.clone();
        let mut ai_params = self.doc.develop.ai_denoise.clone();
        ai_params.model_id = self.settings.ai_denoise_model_id.clone();
        let mut ai_sharpen_params = self.doc.develop.ai_sharpen.clone();
        ai_sharpen_params.model_id = self.settings.ai_sharpen_model_id.clone();
        let use_gpu_for_ai_denoise =
            self.has_hardware_gpu && self.settings.use_gpu_for_ai_denoise;
        let use_gpu_for_ai_sharpen =
            self.has_hardware_gpu && self.settings.use_gpu_for_ai_sharpen;
        let masks = self.doc.masks.clone();
        let crop = self.doc.crop.clone();
        let global_develop = self.doc.develop.clone();
        let tone_mapper = self.doc.tone_mapper;
        let working_space = self.settings.working_space;
        if ai_params.enabled && !is_supported_ai_denoise_model_id(&ai_params.model_id) {
            self.show_toast(
                format!(
                    "This edit requires unavailable AI model '{}'.",
                    ai_params.model_id
                ),
                true,
            );
            return false;
        }
        if ai_sharpen_params.enabled && !is_supported_ai_sharpen_model_id(&ai_sharpen_params.model_id)
        {
            self.show_toast(
                format!(
                    "This edit requires unavailable AI model '{}'.",
                    ai_sharpen_params.model_id
                ),
                true,
            );
            return false;
        }
        let ai_mask_layers = match ai_denoise_mask_layers(&ai_params, &self.doc.masks) {
            Ok(mask_layers) => mask_layers,
            Err(error) if ai_params.enabled => {
                self.show_toast(error, true);
                return false;
            }
            Err(_) => Vec::new(),
        };
        let sharpen_mask_ids = ai_sharpen_params.effective_mask_ids();
        let ai_sharpen_mask_layers =
            match ai_mask_layers_for_ids(&sharpen_mask_ids, &self.doc.masks, "AI Sharpen") {
                Ok(mask_layers) => mask_layers,
                Err(error) if ai_sharpen_params.enabled => {
                    self.show_toast(error, true);
                    return false;
                }
                Err(_) => Vec::new(),
            };
        let out_path_buf = out_path.to_path_buf();
        let tile_size = self.settings.export_tile_size;
        let uniforms = DevelopUniforms::from_params(
            &self.doc.develop,
            &self.doc.crop,
            self.doc.tone_mapper,
            self.settings.working_space,
            raw.width,
            raw.height,
        );
        let job = QueuedExportJob {
            format,
            gpu_ctx,
            raw: Some(raw),
            source_path,
            out_path_buf,
            overwrite_existing: true,
            ai_params,
            ai_sharpen_params,
            use_gpu_for_ai_denoise,
            use_gpu_for_ai_sharpen,
            ai_mask_layers,
            ai_sharpen_mask_layers,
            masks,
            crop,
            global_develop,
            tone_mapper,
            working_space,
            tile_size,
            uniforms: Some(uniforms),
        };
        if self.is_exporting {
            let name = job
                .out_path_buf
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("image")
                .to_string();
            self.export_queue.push_back(job);
            self.show_toast(
                format!("Queued {name} ({} in queue)", self.export_queue.len()),
                false,
            );
            return true;
        }
        self.start_export_job(job)
    }

    pub(super) fn start_export_job(&mut self, job: QueuedExportJob) -> bool {
        let QueuedExportJob {
            format,
            gpu_ctx,
            raw,
            source_path,
            mut out_path_buf,
            overwrite_existing,
            ai_params,
            ai_sharpen_params,
            use_gpu_for_ai_denoise,
            use_gpu_for_ai_sharpen,
            ai_mask_layers,
            ai_sharpen_mask_layers,
            masks,
            crop,
            global_develop,
            tone_mapper,
            working_space,
            tile_size,
            uniforms,
        } = job;
        if !overwrite_existing {
            out_path_buf = unique_export_path(&out_path_buf);
        }
        let tx = self.export_tx.clone();
        let egui_ctx = self.egui_ctx.clone();
        let name = out_path_buf
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image")
            .to_string();

        self.is_exporting = true;
        self.active_export_name = Some(name.clone());
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_export_cancel = Some(Arc::clone(&cancel));
        self.export_started_at = Instant::now();
        if let Ok(mut prog) = self.export_progress.lock() {
            *prog = ExportProgress {
                stage: "Preparing RAW",
                completed: 0,
                total: 0,
                stage_started_at: Instant::now(),
            };
        }
        let export_progress = Arc::clone(&self.export_progress);
        let cancel_worker = Arc::clone(&cancel);
        self.show_toast(format!("Exporting {name} in background..."), false);

        let spawn_result = std::thread::Builder::new()
            .name("rawsuite-develop-export".into())
            .spawn(move || {
                let t0 = Instant::now();
                let pipe = ProxyPipeline::new(&gpu_ctx);
                let cancel = cancel_worker;
                let raw = match raw {
                    Some(r) => r,
                    None => match RawlerDecoder.decode(&source_path) {
                        Ok(decoded) => Arc::new(decoded),
                        Err(err) => {
                            let _ = tx.send(ExportResult {
                                source_path,
                                out_path: out_path_buf,
                                width: 0,
                                height: 0,
                                elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
                                error: Some(format!("RAW decode failed: {err}")),
                                exported_at: Utc::now(),
                            });
                            egui_ctx.request_repaint();
                            return;
                        }
                    },
                };
                let uniforms = uniforms.unwrap_or_else(|| {
                    DevelopUniforms::from_params(
                        &global_develop,
                        &crop,
                        tone_mapper,
                        working_space,
                        raw.width,
                        raw.height,
                    )
                });
                let xyz = if ai_params.enabled || ai_sharpen_params.enabled {
                    (|| {
                        let mut linear_rgb = raw.data.clone();
                        if ai_params.enabled {
                            if let Ok(mut prog) = export_progress.lock() {
                                *prog = ExportProgress {
                                    stage: "AI Denoise",
                                    completed: 0,
                                    total: 1,
                                    stage_started_at: Instant::now(),
                                };
                            }
                            egui_ctx.request_repaint();
                            let denoised_rgb = ai_worker::run_ai_denoise(
                                &ai_params.model_id,
                                use_gpu_for_ai_denoise,
                                &linear_rgb,
                                raw.width,
                                raw.height,
                                ai_params.strength,
                                &cancel,
                                &mut |completed, total| {
                                    if let Ok(mut prog) = export_progress.lock() {
                                        prog.completed = completed;
                                        prog.total = total;
                                    }
                                    egui_ctx.request_repaint();
                                },
                            )?;
                            linear_rgb = if !ai_mask_layers.is_empty() {
                                let pairs: Vec<(MaskLayer, f32)> = ai_mask_layers
                                    .iter()
                                    .map(|m| (m.clone(), ai_params.mask_opacity(m.id)))
                                    .collect();
                                let mask = ai_worker::combine_mask_layers_coverage_with_opacities(
                                    &pairs,
                                    raw.width,
                                    raw.height,
                                )?;
                                apply_masked_rgb(&linear_rgb, &denoised_rgb, &mask)
                                    .map_err(|error| error.to_string())?
                            } else {
                                denoised_rgb
                            };
                        }
                        if ai_sharpen_params.enabled {
                            if let Ok(mut prog) = export_progress.lock() {
                                *prog = ExportProgress {
                                    stage: "AI Sharpen",
                                    completed: 0,
                                    total: 1,
                                    stage_started_at: Instant::now(),
                                };
                            }
                            egui_ctx.request_repaint();
                            let sharpened_rgb = ai_worker::run_ai_sharpen(
                                &ai_sharpen_params.model_id,
                                use_gpu_for_ai_sharpen,
                                &linear_rgb,
                                raw.width,
                                raw.height,
                                ai_sharpen_params.strength,
                                &cancel,
                                &mut |completed, total| {
                                    if let Ok(mut prog) = export_progress.lock() {
                                        prog.completed = completed;
                                        prog.total = total;
                                    }
                                    egui_ctx.request_repaint();
                                },
                            )?;
                            linear_rgb = if !ai_sharpen_mask_layers.is_empty() {
                                let pairs: Vec<(MaskLayer, f32)> = ai_sharpen_mask_layers
                                    .iter()
                                    .map(|m| (m.clone(), ai_sharpen_params.mask_opacity(m.id)))
                                    .collect();
                                let mask = ai_worker::combine_mask_layers_coverage_with_opacities(
                                    &pairs,
                                    raw.width,
                                    raw.height,
                                )?;
                                apply_masked_rgb(&linear_rgb, &sharpened_rgb, &mask)
                                    .map_err(|error| error.to_string())?
                            } else {
                                sharpened_rgb
                            };
                        }
                        raw.linear_rgb_to_xyz_rgba_f32(&linear_rgb)
                    })()
                } else {
                    Ok(raw.to_xyz_rgba_f32())
                };
                let (width, height, error) = match xyz {
                    Err(error) => (
                        raw.width,
                        raw.height,
                        Some(if ai_params.enabled || ai_sharpen_params.enabled {
                            format!("AI export failed: {error}")
                        } else {
                            format!("Export preparation failed: {error}")
                        }),
                    ),
                    Ok(xyz) => {
                        if cancel.load(Ordering::Relaxed) {
                            (
                                raw.width,
                                raw.height,
                                Some("Export cancelled.".to_string()),
                            )
                        } else {
                            if let Ok(mut prog) = export_progress.lock() {
                                *prog = ExportProgress {
                                    stage: "GPU Tiled Render",
                                    completed: 0,
                                    total: 0,
                                    stage_started_at: Instant::now(),
                                };
                            }
                            egui_ctx.request_repaint();
                            let tiled = TiledPipeline::new(&pipe);
                            let rendered = (|| {
                                if cancel.load(Ordering::Relaxed) {
                                    return Err("Export cancelled.".to_string());
                                }
                                let prepared = tiled
                                    .prepare_full_res_export(xyz, raw.width, raw.height, &uniforms)
                                    .map_err(|error| error.to_string())?;
                                let mut rendered = tiled
                                    .render_prepared_export_rgba8(
                                        &gpu_ctx, &prepared, tile_size, &uniforms,
                                    )
                                    .map_err(|error| error.to_string())?;
                                let default_develop = DevelopParams::default();
                                for mask in masks
                                    .iter()
                                    .filter(|mask| mask_has_active_local_edits(mask, &default_develop))
                                {
                                    if cancel.load(Ordering::Relaxed) {
                                        return Err("Export cancelled.".to_string());
                                    }
                                    let coverage = rasterize_mask_layer_for_output(
                                        mask,
                                        raw.width,
                                        raw.height,
                                        prepared.width,
                                        prepared.height,
                                        &crop,
                                    )
                                    .map_err(|error| error.to_string())?;
                                    let effective_develop =
                                        combine_develop_params(&global_develop, &mask.develop_override);
                                    let local_uniforms = DevelopUniforms::from_params(
                                        &effective_develop,
                                        &crop,
                                        tone_mapper,
                                        working_space,
                                        raw.width,
                                        raw.height,
                                    );
                                    let local = tiled
                                        .render_prepared_export_rgba8(
                                            &gpu_ctx,
                                            &prepared,
                                            tile_size,
                                            &local_uniforms,
                                        )
                                        .map_err(|error| error.to_string())?;
                                    if local.width != rendered.width || local.height != rendered.height
                                    {
                                        return Err(format!(
                                            "Local mask '{}' rendered at unexpected dimensions.",
                                            mask.label
                                        ));
                                    }
                                    rendered.rgba8 =
                                        apply_masked_rgba8(&rendered.rgba8, &local.rgba8, &coverage)
                                            .map_err(|error| error.to_string())?;
                                }
                                Ok::<_, String>(rendered)
                            })();
                            if cancel.load(Ordering::Relaxed) {
                                (
                                    raw.width,
                                    raw.height,
                                    Some("Export cancelled.".to_string()),
                                )
                            } else {
                                match rendered {
                                    Ok(rendered) => match export_image(
                                        &rendered.rgba8,
                                        rendered.width,
                                        rendered.height,
                                        format,
                                        &out_path_buf,
                                    ) {
                                        Ok(()) => {
                                            let _ = write_export_metadata(
                                                &source_path,
                                                &out_path_buf,
                                                Some(&global_develop),
                                            );
                                            (rendered.width, rendered.height, None)
                                        }
                                        Err(e) => (
                                            rendered.width,
                                            rendered.height,
                                            Some(format!("Export failed: {e}")),
                                        ),
                                    },
                                    Err(err) => (
                                        raw.width,
                                        raw.height,
                                        Some(if err == "Export cancelled." {
                                            err
                                        } else {
                                            format!("GPU export render failed: {err}")
                                        }),
                                    ),
                                }
                            }
                        }
                    }
                };
                let _ = tx.send(ExportResult {
                    source_path,
                    out_path: out_path_buf,
                    width,
                    height,
                    elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
                    error,
                    exported_at: Utc::now(),
                });
                egui_ctx.request_repaint();
            });
        if let Err(error) = spawn_result {
            self.is_exporting = false;
            self.active_export_name = None;
            self.active_export_cancel = None;
            self.show_toast(format!("Unable to start export worker: {error}"), true);
            return false;
        }
        true
    }

    pub(super) fn poll_export_responses(&mut self) {
        while let Ok(res) = self.export_rx.try_recv() {
            self.is_exporting = false;
            self.active_export_name = None;
            self.active_export_cancel = None;
            if let Some(err) = res.error {
                let is_cancel = err == "Export cancelled." || err.contains("cancelled");
                self.show_toast(err, !is_cancel);
                continue;
            }
            if res.source_path == self.doc.source_path {
                self.doc.last_exported_at = Some(if res.exported_at >= self.doc.modified_at {
                    res.exported_at
                } else {
                    self.doc.modified_at
                });
                self.doc_dirty = true;
                self.flush_current_doc_to_sidecar(false);
            } else if let Ok(Some(mut doc)) = load_edit_document(&res.source_path) {
                doc.last_exported_at = Some(if res.exported_at >= doc.modified_at {
                    res.exported_at
                } else {
                    doc.modified_at
                });
                let _ = save_edit_document(&res.source_path, &doc);
                if let Some(item) = self
                    .filmstrip
                    .iter_mut()
                    .find(|it| it.path == res.source_path)
                {
                    item.export_status = ExportStatus::Exported;
                }
            }
            self.thumb_textures.remove(&res.out_path);
            if let Ok(canon) = res.out_path.canonicalize() {
                self.thumb_textures.remove(&canon);
            }
            self.thumb_generation.fetch_add(1, Ordering::SeqCst);
            self.last_folder_watch = Instant::now() - Duration::from_secs(10);
            self.show_toast(
                format!(
                    "Exported {} ({}x{}) in {:.0} ms",
                    res.out_path.display(),
                    res.width,
                    res.height,
                    res.elapsed_ms
                ),
                false,
            );
        }
        if !self.is_exporting
            && let Some(next_job) = self.export_queue.pop_front()
        {
            self.start_export_job(next_job);
        }
    }

    pub(super) fn export_current_full_res(&mut self, format: ExportFormat) {
        let Some(loaded) = &self.loaded else {
            self.show_toast("No image loaded to export", true);
            return;
        };

        let default_name = loaded
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("export");
        let ext = format.default_extension();
        let Some(out_path) = rfd::FileDialog::new()
            .set_file_name(format!("{default_name}_develop.{ext}"))
            .add_filter(ext.to_uppercase(), &[ext])
            .save_file()
        else {
            return;
        };
        self.export_current_to_path(format, &out_path);
    }

    pub(super) fn resolve_export_path(&self, src_path: &Path) -> PathBuf {
        let meta = self.loaded.as_ref().map(|l| &l.raw.metadata);
        self.resolve_export_path_with_meta(
            src_path,
            meta.and_then(|m| m.date_taken),
            meta.map(|m| m.camera_model.as_str()),
            meta.and_then(|m| m.iso),
        )
    }

    pub(super) fn resolve_export_path_with_meta(
        &self,
        src_path: &Path,
        date_taken: Option<chrono::DateTime<Utc>>,
        camera_model: Option<&str>,
        iso: Option<u32>,
    ) -> PathBuf {
        let ed = &self.export_dialog;
        let fmt = match ed.format_kind {
            ExportFormatKind::Jpeg => ExportFormat::Jpeg {
                quality: ed.jpeg_quality,
            },
            ExportFormatKind::Png => ExportFormat::Png,
            ExportFormatKind::Tiff16 => ExportFormat::Tiff16,
            ExportFormatKind::Dng => ExportFormat::Dng,
        };
        let ext = fmt.default_extension();
        let stem = src_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("export");
        let folder_name = src_path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("Photos");
        let dt = date_taken.unwrap_or_else(Utc::now);
        let date_str = dt.format("%Y-%m-%d").to_string();
        let year_str = dt.format("%Y").to_string();
        let month_str = dt.format("%m").to_string();
        let day_str = dt.format("%d").to_string();
        let camera_str = camera_model
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Camera")
            .replace(['/', '\\', ':', '*', '?', '"', '<', '>', '|'], "_");
        let iso_str = iso.map(|v| v.to_string()).unwrap_or_else(|| "100".to_string());

        let expand = |tpl: &str| -> String {
            tpl.replace("{name}", stem)
                .replace("{ext}", ext)
                .replace("{folder}", folder_name)
                .replace("{date}", &date_str)
                .replace("{year}", &year_str)
                .replace("{month}", &month_str)
                .replace("{day}", &day_str)
                .replace("{camera}", &camera_str)
                .replace("{iso}", &iso_str)
        };

        let src_dir = src_path.parent().unwrap_or_else(|| Path::new("."));
        let dir = match ed.target_mode {
            ExportTargetDirMode::SourceFolder => src_dir.to_path_buf(),
            ExportTargetDirMode::Subfolder => {
                let sub = expand(ed.subfolder_template.trim());
                if sub.is_empty() {
                    src_dir.to_path_buf()
                } else {
                    src_dir.join(sub)
                }
            }
            ExportTargetDirMode::SpecificFolder => {
                let spec = expand(ed.specific_dir.trim());
                if spec.is_empty() {
                    src_dir.to_path_buf()
                } else {
                    PathBuf::from(spec)
                }
            }
        };

        let mut base_name = expand(ed.filename_template.trim());
        if base_name.is_empty() {
            base_name = format!("{stem}_develop");
        }
        dir.join(format!("{base_name}.{ext}"))
    }

    pub(super) fn enqueue_batch_export(
        &mut self,
        format: ExportFormat,
        paths: Vec<PathBuf>,
        overwrite_existing: bool,
    ) -> usize {
        let Some(gpu_ctx) = self.gpu_ctx.clone() else {
            self.show_toast("GPU renderer not initialized", true);
            return 0;
        };
        let mut count = 0usize;
        for source_path in paths {
            let is_loaded = self
                .loaded
                .as_ref()
                .is_some_and(|l| l.path == source_path);
            let doc = if is_loaded {
                self.doc.clone()
            } else {
                match load_edit_document(&source_path) {
                    Ok(Some(d)) => d,
                    _ => {
                        let mut d = EditDocument::new(
                            source_path.clone(),
                            rawsuite_develop_core::SourceId {
                                filename: source_path
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or("")
                                    .to_string(),
                                file_size: 0,
                                partial_hash: [0; 16],
                            },
                        );
                        d.tone_mapper = default_tone_mapper_for_path(
                            &source_path,
                            self.settings.default_tone_mapper,
                        );
                        d
                    }
                }
            };
            let out_path_buf = if is_loaded {
                self.resolve_export_path(&source_path)
            } else {
                let meta = rawsuite_develop_io::read_exif_metadata(&source_path);
                self.resolve_export_path_with_meta(
                    &source_path,
                    meta.date_taken,
                    Some(meta.camera_model.as_str()),
                    meta.iso,
                )
            };
            let mut ai_params = doc.develop.ai_denoise.clone();
            ai_params.model_id = self.settings.ai_denoise_model_id.clone();
            let mut ai_sharpen_params = doc.develop.ai_sharpen.clone();
            ai_sharpen_params.model_id = self.settings.ai_sharpen_model_id.clone();
            if ai_params.enabled && !is_supported_ai_denoise_model_id(&ai_params.model_id) {
                ai_params.enabled = false;
            }
            if ai_sharpen_params.enabled
                && !is_supported_ai_sharpen_model_id(&ai_sharpen_params.model_id)
            {
                ai_sharpen_params.enabled = false;
            }
            let ai_mask_layers = ai_denoise_mask_layers(&ai_params, &doc.masks).unwrap_or_default();
            let sharpen_mask_ids = ai_sharpen_params.effective_mask_ids();
            let ai_sharpen_mask_layers =
                ai_mask_layers_for_ids(&sharpen_mask_ids, &doc.masks, "AI Sharpen")
                    .unwrap_or_default();

            let raw_opt = if is_loaded {
                self.loaded.as_ref().map(|l| Arc::clone(&l.raw))
            } else {
                None
            };
            let uniforms = raw_opt.as_ref().map(|raw| {
                DevelopUniforms::from_params(
                    &doc.develop,
                    &doc.crop,
                    doc.tone_mapper,
                    self.settings.working_space,
                    raw.width,
                    raw.height,
                )
            });

            let job = QueuedExportJob {
                format,
                gpu_ctx: gpu_ctx.clone(),
                raw: raw_opt,
                source_path,
                out_path_buf,
                overwrite_existing,
                ai_params,
                ai_sharpen_params,
                use_gpu_for_ai_denoise: self.has_hardware_gpu
                    && self.settings.use_gpu_for_ai_denoise,
                use_gpu_for_ai_sharpen: self.has_hardware_gpu
                    && self.settings.use_gpu_for_ai_sharpen,
                ai_mask_layers,
                ai_sharpen_mask_layers,
                masks: doc.masks,
                crop: doc.crop,
                global_develop: doc.develop,
                tone_mapper: doc.tone_mapper,
                working_space: self.settings.working_space,
                tile_size: self.settings.export_tile_size,
                uniforms,
            };
            if !self.is_exporting && self.export_queue.is_empty() {
                self.start_export_job(job);
            } else {
                self.export_queue.push_back(job);
            }
            count += 1;
        }
        if count > 1 {
            self.show_toast(format!("Queued {count} images for batch export"), false);
        }
        count
    }
}

pub(super) fn unique_export_path(path: &Path) -> PathBuf {
    if !path.exists() {
        return path.to_path_buf();
    }
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("export");
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    for idx in 1..1000_u32 {
        let candidate = if ext.is_empty() {
            dir.join(format!("{stem}_{idx}"))
        } else {
            dir.join(format!("{stem}_{idx}.{ext}"))
        };
        if !candidate.exists() {
            return candidate;
        }
    }
    path.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::unique_export_path;

    #[test]
    fn unique_export_path_adds_suffix_only_when_exists() {
        let dir = std::env::temp_dir().join(format!(
            "rawsuite_develop_unique_export_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let base = dir.join("photo_develop.jpg");
        assert_eq!(unique_export_path(&base), base);
        std::fs::write(&base, b"1").unwrap();
        let first = dir.join("photo_develop_1.jpg");
        assert_eq!(unique_export_path(&base), first);
        std::fs::write(&first, b"2").unwrap();
        assert_eq!(unique_export_path(&base), dir.join("photo_develop_2.jpg"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
