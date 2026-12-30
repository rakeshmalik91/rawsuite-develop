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
        let mut doc_for_export = self.doc.clone();
        doc_for_export.ensure_layers();
        let (ai_steps, gpu_start_idx) = match build_ai_pipeline_steps_for_doc(
            &doc_for_export,
            self.has_hardware_gpu,
            &self.settings,
        ) {
            Ok(res) => res,
            Err(error) => {
                self.show_toast(error, true);
                return false;
            }
        };
        let masks = doc_for_export.masks.clone();
        let crop = doc_for_export.crop.clone();
        let tone_mapper = doc_for_export.tone_mapper;
        let working_space = self.settings.working_space;
        let layers =
            doc_for_export.layers[gpu_start_idx.min(doc_for_export.layers.len())..].to_vec();
        let base_develop = combine_whole_image_develop_layers(&layers);
        let out_path_buf = out_path.to_path_buf();
        let tile_size = self.settings.export_tile_size;
        let uniforms = DevelopUniforms::from_params(
            &base_develop,
            &self.doc.crop,
            self.doc.tone_mapper,
            self.settings.working_space,
            raw.width,
            raw.height,
        );
        let cached_depth = loaded.depth_map.as_ref().map(|(_, d)| d.clone());
        let job = QueuedExportJob {
            format,
            gpu_ctx,
            raw: Some(raw),
            source_path,
            out_path_buf,
            overwrite_existing: true,
            ai_upscale_2x: cfg!(feature = "ai-upscale")
                && ai_worker::model_availability().upscale_swin2sr
                && self.export_dialog.ai_upscale_2x
                && !matches!(format, ExportFormat::Dng),
            use_gpu_for_ai: self.has_hardware_gpu && self.settings.use_gpu_for_ai,
            ai_steps,
            layers,
            masks,
            crop,
            global_develop: base_develop,
            tone_mapper,
            working_space,
            tile_size,
            uniforms: Some(uniforms),
            cached_depth,
        };
        if self.active_exports_count >= Self::max_parallel_exports() {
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

    fn max_parallel_exports() -> usize {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 4))
            .unwrap_or(2)
    }

    pub(super) fn start_export_job(&mut self, job: QueuedExportJob) -> bool {
        let QueuedExportJob {
            format,
            gpu_ctx,
            raw,
            source_path,
            mut out_path_buf,
            overwrite_existing,
            ai_upscale_2x,
            use_gpu_for_ai,
            ai_steps,
            layers,
            masks,
            crop,
            global_develop,
            tone_mapper,
            working_space,
            tile_size,
            uniforms,
            cached_depth,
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

        self.active_exports_count += 1;
        self.is_exporting = true;
        self.active_export_name = Some(name.clone());
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_export_cancel = Some(Arc::clone(&cancel));
        self.active_export_cancels.push(Arc::clone(&cancel));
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
        let ai_mutex = Arc::clone(&self.ai_export_mutex);
        if self.active_exports_count == 1 {
            self.show_toast(format!("Exporting {name} in background..."), false);
        }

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
                if ai_upscale_2x {
                    let (cw, ch) = match &crop.region {
                        Some(r) => (
                            ((raw.width as f32 * r.width).round() as u32).max(1),
                            ((raw.height as f32 * r.height).round() as u32).max(1),
                        ),
                        None => (raw.width, raw.height),
                    };
                    if let Err(err) = rawsuite_develop_ai::validate_upscale_dimensions(cw, ch) {
                        let _ = tx.send(ExportResult {
                            source_path,
                            out_path: out_path_buf,
                            width: raw.width,
                            height: raw.height,
                            elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
                            error: Some(err),
                            exported_at: Utc::now(),
                        });
                        egui_ctx.request_repaint();
                        return;
                    }
                }
                let has_ai_stages = !ai_steps.is_empty();
                let mut ai_mask_cache: std::collections::HashMap<Vec<(u64, u32)>, Vec<u8>> =
                    std::collections::HashMap::new();
                let xyz = if has_ai_stages {
                    // Run AI denoise/sharpen sequentially across parallel export workers
                    // so GPU/CPU memory and model sessions do not contend.
                    let _ai_guard = ai_mutex.lock().ok();
                    let crop_roi_bounds = axis_aligned_crop_bounds(&crop, raw.width, raw.height);
                    (|| {
                        let mut linear_rgb = raw.data.clone();
                        for step in &ai_steps {
                            match step {
                                ai_worker::AiPipelineStep::Develop {
                                    params,
                                    working_space: ws,
                                    masks: step_masks,
                                } => {
                                    if *params != DevelopParams::default() {
                                        if step_masks.is_empty() {
                                            rawsuite_develop_core::apply_develop_to_linear_rgb(
                                                &mut linear_rgb,
                                                params,
                                                *ws,
                                            );
                                        } else {
                                            let mut dev_rgb = linear_rgb.clone();
                                            rawsuite_develop_core::apply_develop_to_linear_rgb(
                                                &mut dev_rgb,
                                                params,
                                                *ws,
                                            );
                                            let cache_key: Vec<(u64, u32)> = step_masks
                                                .iter()
                                                .map(|(m, op)| (m.id, op.to_bits()))
                                                .collect();
                                            let mask = if let Some(cached) =
                                                ai_mask_cache.get(&cache_key)
                                            {
                                                cached
                                            } else {
                                                let computed = ai_worker::combine_mask_layers_coverage_with_opacities(
                                                    step_masks,
                                                    raw.width,
                                                    raw.height,
                                                )?;
                                                ai_mask_cache
                                                    .entry(cache_key)
                                                    .or_insert(computed)
                                            };
                                            linear_rgb = apply_masked_rgb(&linear_rgb, &dev_rgb, mask)
                                                .map_err(|error| error.to_string())?;
                                        }
                                    }
                                }
                                ai_worker::AiPipelineStep::Ai(stage) => {
                                    let stage_label = if stage.is_sharpen {
                                        "AI Sharpen"
                                    } else {
                                        "AI Denoise"
                                    };
                                    if let Ok(mut prog) = export_progress.lock() {
                                        *prog = ExportProgress {
                                            stage: stage_label,
                                            completed: 0,
                                            total: 1,
                                            stage_started_at: Instant::now(),
                                        };
                                    }
                                    egui_ctx.request_repaint();
                                    let mut on_prog = |completed, total| {
                                        if let Ok(mut prog) = export_progress.lock() {
                                            prog.completed = completed;
                                            prog.total = total;
                                        }
                                        egui_ctx.request_repaint();
                                    };
                                    let cached_mask_key: Option<Vec<(u64, u32)>> =
                                        (!stage.masks.is_empty()).then(|| {
                                            stage
                                                .masks
                                                .iter()
                                                .map(|(m, op)| (m.id, op.to_bits()))
                                                .collect()
                                        });
                                    if let Some(ref key) = cached_mask_key
                                        && !ai_mask_cache.contains_key(key)
                                    {
                                        let computed = ai_worker::combine_mask_layers_coverage_with_opacities(
                                            &stage.masks,
                                            raw.width,
                                            raw.height,
                                        )?;
                                        ai_mask_cache.insert(key.clone(), computed);
                                    }
                                    let stage_mask_ref = cached_mask_key
                                        .as_ref()
                                        .and_then(|k| ai_mask_cache.get(k))
                                        .map(Vec::as_slice);
                                    // Intersect with active axis-aligned crop bounds so tiles outside
                                    // the crop (or outside the mask) are skipped during AI inference.
                                    let roi_owned: Option<Vec<u8>> = match (stage_mask_ref, crop_roi_bounds) {
                                        (Some(mask), Some(bounds)) => {
                                            Some(intersect_mask_with_bounds(
                                                mask, raw.width, raw.height, bounds,
                                            ))
                                        }
                                        (None, Some(bounds)) => {
                                            Some(build_bounds_roi_mask(
                                                raw.width, raw.height, bounds,
                                            ))
                                        }
                                        _ => None,
                                    };
                                    let roi_ref = roi_owned.as_deref().or(stage_mask_ref);
                                    let processed_rgb = if stage.is_sharpen {
                                        ai_worker::run_ai_sharpen_with_roi(
                                            &stage.model_id,
                                            stage.use_gpu,
                                            &linear_rgb,
                                            raw.width,
                                            raw.height,
                                            stage.strength,
                                            roi_ref,
                                            &cancel,
                                            &mut on_prog,
                                        )?
                                    } else {
                                        ai_worker::run_ai_denoise_with_roi(
                                            &stage.model_id,
                                            stage.use_gpu,
                                            &linear_rgb,
                                            raw.width,
                                            raw.height,
                                            stage.strength,
                                            roi_ref,
                                            &cancel,
                                            &mut on_prog,
                                        )?
                                    };
                                    linear_rgb = if let Some(mask) = stage_mask_ref {
                                        apply_masked_rgb(&linear_rgb, &processed_rgb, mask)
                                            .map_err(|error| error.to_string())?
                                    } else {
                                        processed_rgb
                                    };
                                }
                            }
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
                        Some(if has_ai_stages {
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
                                for layer in layers
                                    .iter()
                                    .filter(|l| l.enabled && !l.mask_ids.is_empty())
                                {
                                    let EditLayerKind::Develop(layer_params) = &layer.kind else {
                                        continue;
                                    };
                                    if *layer_params == default_develop {
                                        continue;
                                    }
                                    if cancel.load(Ordering::Relaxed) {
                                        return Err("Export cancelled.".to_string());
                                    }
                                    let mask_pairs: Vec<(&MaskLayer, f32)> = layer
                                        .mask_ids
                                        .iter()
                                        .filter_map(|id| {
                                            masks
                                                .iter()
                                                .find(|m| m.id == *id)
                                                .map(|m| (m, layer.mask_opacity(*id)))
                                        })
                                        .collect();
                                    if mask_pairs.is_empty() {
                                        continue;
                                    }
                                    let mask_cache_key: Vec<(u64, u32)> = layer
                                        .mask_ids
                                        .iter()
                                        .filter_map(|id| {
                                            masks
                                                .iter()
                                                .find(|m| m.id == *id)
                                                .map(|m| (m.id, layer.mask_opacity(*id).to_bits()))
                                        })
                                        .collect();
                                    let coverage = if let Some(cached_src) =
                                        ai_mask_cache.get(&mask_cache_key)
                                    {
                                        project_source_mask_to_output(
                                            cached_src,
                                            raw.width,
                                            raw.height,
                                            prepared.width,
                                            prepared.height,
                                            &crop,
                                        )
                                    } else {
                                        combine_output_masks_coverage(
                                            &mask_pairs,
                                            raw.width,
                                            raw.height,
                                            prepared.width,
                                            prepared.height,
                                            &crop,
                                            None,
                                        )?
                                    };
                                    let effective_develop =
                                        combine_develop_params(&global_develop, layer_params);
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
                                    if local.width != rendered.width
                                        || local.height != rendered.height
                                    {
                                        return Err(format!(
                                            "Layer '{}' rendered at unexpected dimensions.",
                                            layer.label
                                        ));
                                    }
                                    rendered.rgba8 =
                                        apply_masked_rgba8(&rendered.rgba8, &local.rgba8, &coverage)
                                            .map_err(|error| error.to_string())?;
                                }
                                let lb_layers: Vec<(&EditLayer, &rawsuite_develop_core::AiLensBlurParams)> = if cfg!(feature = "ai-lens-blur") {
                                    layers
                                        .iter()
                                        .filter_map(|l| match &l.kind {
                                            EditLayerKind::AiLensBlur(lb)
                                                if l.enabled
                                                    && lb.enabled
                                                    && lb.amount > 0.0
                                                    && ai_worker::model_availability()
                                                        .depth_model_available(&lb.model_id) =>
                                            {
                                                Some((l, lb))
                                            }
                                            _ => None,
                                        })
                                        .collect()
                                } else {
                                    Vec::new()
                                };
                                if !lb_layers.is_empty() {
                                    let _ai_guard = ai_mutex.lock().ok();
                                    if let Ok(mut prog) = export_progress.lock() {
                                        *prog = ExportProgress {
                                            stage: "AI Lens Blur",
                                            completed: 0,
                                            total: lb_layers.len(),
                                            stage_started_at: Instant::now(),
                                        };
                                    }
                                    let depth = if let Some(cached) = cached_depth {
                                        cached
                                    } else {
                                        use rayon::prelude::*;
                                        let (src_w, src_h, lin_rgb) =
                                            raw.build_linear_proxy_rgb(1536);
                                        let white =
                                            rawsuite_develop_ai::compute_exposure_white_point(
                                                &lin_rgb,
                                            );
                                        let inv_white = 1.0 / white.max(1e-6);
                                        let srgb_u8: Vec<u8> = lin_rgb
                                            .par_iter()
                                            .map(|&v| {
                                                let c = (v * inv_white).clamp(0.0, 1.0);
                                                let s = if c <= 0.003_130_8 {
                                                    c * 12.92
                                                } else {
                                                    1.055 * c.powf(1.0 / 2.4) - 0.055
                                                };
                                                (s * 255.0).round().clamp(0.0, 255.0) as u8
                                            })
                                            .collect();
                                        let kind =
                                            rawsuite_develop_ai::DepthModelKind::from_model_id(
                                                &lb_layers[0].1.model_id,
                                            );
                                        let model_path = ai_worker::resolve_ai_model_path(
                                            kind.filename(),
                                            "AI Depth",
                                        )?;
                                        rawsuite_develop_ai::estimate_depth_for_kind_srgb_rgb8(
                                            &model_path,
                                            kind,
                                            &srgb_u8,
                                            src_w,
                                            src_h,
                                            src_w,
                                            src_h,
                                            use_gpu_for_ai,
                                        )?
                                    };
                                    let lb_pipe = rawsuite_develop_gpu::LensBlurPipeline::new(&gpu_ctx);
                                    let depth_tex = gpu_ctx.device.create_texture(
                                        &wgpu::TextureDescriptor {
                                            label: Some("rawsuite_export_depth_tex"),
                                            size: wgpu::Extent3d {
                                                width: depth.width,
                                                height: depth.height,
                                                depth_or_array_layers: 1,
                                            },
                                            mip_level_count: 1,
                                            sample_count: 1,
                                            dimension: wgpu::TextureDimension::D2,
                                            format: wgpu::TextureFormat::R8Unorm,
                                            usage: wgpu::TextureUsages::TEXTURE_BINDING
                                                | wgpu::TextureUsages::COPY_DST,
                                            view_formats: &[],
                                        },
                                    );
                                    gpu_ctx.queue.write_texture(
                                        wgpu::TexelCopyTextureInfo {
                                            texture: &depth_tex,
                                            mip_level: 0,
                                            origin: wgpu::Origin3d::ZERO,
                                            aspect: wgpu::TextureAspect::All,
                                        },
                                        &depth.values,
                                        wgpu::TexelCopyBufferLayout {
                                            offset: 0,
                                            bytes_per_row: Some(depth.width),
                                            rows_per_image: Some(depth.height),
                                        },
                                        wgpu::Extent3d {
                                            width: depth.width,
                                            height: depth.height,
                                            depth_or_array_layers: 1,
                                        },
                                    );
                                    let out_tex = create_output_texture(
                                        &gpu_ctx,
                                        rendered.width,
                                        rendered.height,
                                    );
                                    let scale = (rendered.width.max(rendered.height) as f32 / 1200.0)
                                        .max(0.5);
                                    for (idx, (layer, lb)) in lb_layers.into_iter().enumerate() {
                                        if cancel.load(Ordering::Relaxed) {
                                            return Err("Export cancelled.".to_string());
                                        }
                                        let in_tex = gpu_ctx.device.create_texture(
                                            &wgpu::TextureDescriptor {
                                                label: Some("rawsuite_export_lb_in"),
                                                size: wgpu::Extent3d {
                                                    width: rendered.width,
                                                    height: rendered.height,
                                                    depth_or_array_layers: 1,
                                                },
                                                mip_level_count: 1,
                                                sample_count: 1,
                                                dimension: wgpu::TextureDimension::D2,
                                                format: wgpu::TextureFormat::Rgba8Unorm,
                                                usage: wgpu::TextureUsages::TEXTURE_BINDING
                                                    | wgpu::TextureUsages::COPY_DST,
                                                view_formats: &[],
                                            },
                                        );
                                        gpu_ctx.queue.write_texture(
                                            wgpu::TexelCopyTextureInfo {
                                                texture: &in_tex,
                                                mip_level: 0,
                                                origin: wgpu::Origin3d::ZERO,
                                                aspect: wgpu::TextureAspect::All,
                                            },
                                            &rendered.rgba8,
                                            wgpu::TexelCopyBufferLayout {
                                                offset: 0,
                                                bytes_per_row: Some(rendered.width * 4),
                                                rows_per_image: Some(rendered.height),
                                            },
                                            wgpu::Extent3d {
                                                width: rendered.width,
                                                height: rendered.height,
                                                depth_or_array_layers: 1,
                                            },
                                        );
                                        let lb_uniforms = rawsuite_develop_gpu::LensBlurUniforms {
                                            out_width: rendered.width,
                                            out_height: rendered.height,
                                            amount: (lb.amount / 100.0).clamp(0.0, 1.0),
                                            focal_depth: lb.focal_depth.clamp(0.0, 1.0),
                                            focal_range: lb.focal_range.clamp(0.0, 0.5),
                                            bokeh_boost: (lb.bokeh_boost / 100.0).clamp(0.0, 1.0),
                                            max_radius_px: 28.0 * scale,
                                            sample_count: 64,
                                            crop_rect: uniforms.crop_rect,
                                            rotation_rad: uniforms.rotation_rad,
                                            rot_center_x: uniforms.rot_center_x,
                                            rot_center_y: uniforms.rot_center_y,
                                            scale_x: uniforms.scale_x,
                                            scale_y: uniforms.scale_y,
                                            shear_x: uniforms.shear_x,
                                            shear_y: uniforms.shear_y,
                                            _pad0: 0.0,
                                            visualize_mode: 0,
                                            _pad1: 0,
                                            _pad2: 0,
                                            _pad3: 0,
                                        };
                                        lb_pipe.execute(
                                            &gpu_ctx,
                                            &in_tex,
                                            &depth_tex,
                                            &out_tex,
                                            &lb_uniforms,
                                        );
                                        let lb_rgba8 = rawsuite_develop_gpu::readback_rgba8(
                                            &gpu_ctx,
                                            &out_tex,
                                            rendered.width,
                                            rendered.height,
                                        )
                                        .map_err(|e| e.to_string())?;
                                        if layer.mask_ids.is_empty() {
                                            rendered.rgba8 = lb_rgba8;
                                        } else {
                                            let mask_pairs: Vec<(&MaskLayer, f32)> = layer
                                                .mask_ids
                                                .iter()
                                                .filter_map(|id| {
                                                    masks
                                                        .iter()
                                                        .find(|m| m.id == *id)
                                                        .map(|m| (m, layer.mask_opacity(*id)))
                                                })
                                                .collect();
                                            if mask_pairs.is_empty() {
                                                rendered.rgba8 = lb_rgba8;
                                            } else {
                                                let coverage = combine_output_masks_coverage(
                                                    &mask_pairs,
                                                    raw.width,
                                                    raw.height,
                                                    rendered.width,
                                                    rendered.height,
                                                    &crop,
                                                    None,
                                                )?;
                                                rendered.rgba8 = apply_masked_rgba8(
                                                    &rendered.rgba8,
                                                    &lb_rgba8,
                                                    &coverage,
                                                )
                                                .map_err(|e| e.to_string())?;
                                            }
                                        }
                                        if let Ok(mut prog) = export_progress.lock() {
                                            prog.completed = idx + 1;
                                        }
                                    }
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
                                    Ok(mut rendered) => {
                                        let upscale_res = if ai_upscale_2x {
                                            let _ai_guard = ai_mutex.lock().ok();
                                            if let Ok(mut prog) = export_progress.lock() {
                                                *prog = ExportProgress {
                                                    stage: "AI Upscale 2x",
                                                    completed: 0,
                                                    total: 1,
                                                    stage_started_at: Instant::now(),
                                                };
                                            }
                                            egui_ctx.request_repaint();
                                            let mut on_prog = |completed, total| {
                                                if let Ok(mut prog) = export_progress.lock() {
                                                    prog.completed = completed;
                                                    prog.total = total;
                                                }
                                                egui_ctx.request_repaint();
                                            };
                                            ai_worker::run_ai_upscale_2x(
                                                use_gpu_for_ai,
                                                &rendered.rgba8,
                                                rendered.width,
                                                rendered.height,
                                                &cancel,
                                                &mut on_prog,
                                            )
                                            .map(|(rgba8, uw, uh)| {
                                                rendered.rgba8 = rgba8;
                                                rendered.width = uw;
                                                rendered.height = uh;
                                            })
                                        } else {
                                            Ok(())
                                        };
                                        match upscale_res {
                                            Err(err) => (
                                                rendered.width,
                                                rendered.height,
                                                Some(err),
                                            ),
                                            Ok(()) => {
                                                if overwrite_existing && out_path_buf.exists() {
                                                    let _ = file_ops::move_to_os_trash(&out_path_buf);
                                                }
                                                match export_image(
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
                                                }
                                            }
                                        }
                                    }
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
            self.active_exports_count = self.active_exports_count.saturating_sub(1);
            self.is_exporting = self.active_exports_count > 0;
            self.active_export_cancels.pop();
            if !self.is_exporting {
                self.active_export_name = None;
                self.active_export_cancel = None;
            }
            self.show_toast(format!("Unable to start export worker: {error}"), true);
            return false;
        }
        true
    }

    pub(super) fn poll_export_responses(&mut self) {
        while let Ok(res) = self.export_rx.try_recv() {
            self.active_exports_count = self.active_exports_count.saturating_sub(1);
            self.is_exporting = self.active_exports_count > 0;
            if !self.is_exporting {
                self.active_export_name = None;
                self.active_export_cancel = None;
                self.active_export_cancels.clear();
            }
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
            self.proxy_cache.pop(&res.out_path);
            let out_canon = res.out_path.canonicalize().ok();
            if let Some(canon) = &out_canon {
                self.thumb_textures.remove(canon);
                self.proxy_cache.pop(canon);
            }
            if let Some(active_path) = self.loaded.as_ref().map(|l| l.path.clone()) {
                let same_file = active_path == res.out_path
                    || out_canon
                        .as_ref()
                        .is_some_and(|c| active_path.canonicalize().ok().as_ref() == Some(c));
                if same_file {
                    self.request_decode(active_path, false);
                }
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
        while self.active_exports_count < Self::max_parallel_exports()
            && let Some(next_job) = self.export_queue.pop_front()
        {
            self.start_export_job(next_job);
        }
    }

    pub(super) fn export_current_full_res(&mut self, format: ExportFormat) {
        if self.selected_indices.len() > 1 {
            let paths: Vec<PathBuf> = self
                .selected_indices
                .iter()
                .filter_map(|&idx| self.filmstrip.get(idx).map(|item| item.path.clone()))
                .collect();
            if paths.is_empty() {
                self.show_toast("No images selected to export", true);
                return;
            }
            let Some(out_dir) = rfd::FileDialog::new()
                .set_title(format!("Export {} images to folder", paths.len()))
                .pick_folder()
            else {
                return;
            };
            let prev_mode = self.export_dialog.target_mode;
            let prev_dir = self.export_dialog.specific_dir.clone();
            self.export_dialog.target_mode = ExportTargetDirMode::SpecificFolder;
            self.export_dialog.specific_dir = out_dir.to_string_lossy().to_string();
            let queued = self.enqueue_batch_export(format, paths, false);
            self.export_dialog.target_mode = prev_mode;
            self.export_dialog.specific_dir = prev_dir;
            if queued > 0 {
                self.show_toast(format!("Queued {queued} image(s) for sequential export"), false);
            }
            return;
        }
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
            let mut doc = doc;
            doc.ensure_layers();
            let (ai_steps, gpu_start_idx) =
                build_ai_pipeline_steps_for_doc(&doc, self.has_hardware_gpu, &self.settings)
                    .unwrap_or((Vec::new(), 0));
            let layers = doc.layers[gpu_start_idx.min(doc.layers.len())..].to_vec();
            let base_develop = combine_whole_image_develop_layers(&layers);
            let raw_opt = if is_loaded {
                self.loaded.as_ref().map(|l| Arc::clone(&l.raw))
            } else {
                None
            };
            let uniforms = raw_opt.as_ref().map(|raw| {
                DevelopUniforms::from_params(
                    &base_develop,
                    &doc.crop,
                    doc.tone_mapper,
                    self.settings.working_space,
                    raw.width,
                    raw.height,
                )
            });

            let cached_depth = if is_loaded {
                self.loaded
                    .as_ref()
                    .and_then(|l| l.depth_map.as_ref().map(|(_, d)| d.clone()))
            } else {
                None
            };
            let job = QueuedExportJob {
                format,
                gpu_ctx: gpu_ctx.clone(),
                raw: raw_opt,
                source_path,
                out_path_buf,
                overwrite_existing,
                ai_upscale_2x: cfg!(feature = "ai-upscale")
                    && ai_worker::model_availability().upscale_swin2sr
                    && self.export_dialog.ai_upscale_2x
                    && !matches!(format, ExportFormat::Dng),
                use_gpu_for_ai: self.has_hardware_gpu && self.settings.use_gpu_for_ai,
                ai_steps,
                layers,
                masks: doc.masks,
                crop: doc.crop,
                global_develop: base_develop,
                tone_mapper: doc.tone_mapper,
                working_space: self.settings.working_space,
                tile_size: self.settings.export_tile_size,
                uniforms,
                cached_depth,
            };
            if self.active_exports_count < Self::max_parallel_exports() {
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

/// Returns pixel `[x0, y0, x1, y1)` bounds when `crop` is an unrotated, unsheared,
/// unit-scale sub-rectangle strictly smaller than the full image.
pub(super) fn axis_aligned_crop_bounds(
    crop: &rawsuite_develop_core::CropParams,
    width: u32,
    height: u32,
) -> Option<(u32, u32, u32, u32)> {
    let region = crop.region.as_ref()?;
    if crop.rotation_degrees.abs() > 1e-4
        || crop.shear_x.abs() > 1e-4
        || crop.shear_y.abs() > 1e-4
        || (crop.scale_x - 1.0).abs() > 1e-4
        || (crop.scale_y - 1.0).abs() > 1e-4
    {
        return None;
    }
    let pad = 8_u32;
    let x0 = ((region.x * width as f32).floor() as i64 - pad as i64)
        .clamp(0, width as i64) as u32;
    let y0 = ((region.y * height as f32).floor() as i64 - pad as i64)
        .clamp(0, height as i64) as u32;
    let x1 = (((region.x + region.width) * width as f32).ceil() as i64 + pad as i64)
        .clamp(0, width as i64) as u32;
    let y1 = (((region.y + region.height) * height as f32).ceil() as i64 + pad as i64)
        .clamp(0, height as i64) as u32;
    if x0 >= x1 || y0 >= y1 || (x0 == 0 && y0 == 0 && x1 == width && y1 == height) {
        return None;
    }
    Some((x0, y0, x1, y1))
}

pub(super) fn intersect_mask_with_bounds(
    mask: &[u8],
    width: u32,
    height: u32,
    (x0, y0, x1, y1): (u32, u32, u32, u32),
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0_u8; w * h];
    for y in (y0 as usize)..(y1 as usize).min(h) {
        let row = y * w;
        let start = row + (x0 as usize).min(w);
        let end = row + (x1 as usize).min(w);
        out[start..end].copy_from_slice(&mask[start..end]);
    }
    out
}

pub(super) fn build_bounds_roi_mask(
    width: u32,
    height: u32,
    (x0, y0, x1, y1): (u32, u32, u32, u32),
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0_u8; w * h];
    for y in (y0 as usize)..(y1 as usize).min(h) {
        let row = y * w;
        let start = row + (x0 as usize).min(w);
        let end = row + (x1 as usize).min(w);
        out[start..end].fill(255);
    }
    out
}

pub(super) fn project_source_mask_to_output(
    source: &[u8],
    source_width: u32,
    source_height: u32,
    output_width: u32,
    output_height: u32,
    crop: &rawsuite_develop_core::CropParams,
) -> Vec<u8> {
    use rayon::prelude::*;
    let sw = source_width as usize;
    let sh = source_height as usize;
    let ow = output_width as usize;
    let mut output = vec![0_u8; ow * output_height as usize];
    output.par_chunks_mut(ow).enumerate().for_each(|(y, row)| {
        let v = (y as f32 + 0.5) / output_height as f32;
        for (x, pixel) in row.iter_mut().enumerate() {
            let uv = rawsuite_develop_core::output_uv_to_source_uv_with_center(
                [(x as f32 + 0.5) / output_width as f32, v],
                source_width,
                source_height,
                crop,
                None,
            );
            if !(0.0..=1.0).contains(&uv[0]) || !(0.0..=1.0).contains(&uv[1]) {
                *pixel = 0;
                continue;
            }
            let sx = uv[0] * sw as f32 - 0.5;
            let sy = uv[1] * sh as f32 - 0.5;
            let xf = sx.floor();
            let yf = sy.floor();
            let x0 = (xf as isize).clamp(0, sw as isize - 1) as usize;
            let y0 = (yf as isize).clamp(0, sh as isize - 1) as usize;
            let x1 = (xf as isize + 1).clamp(0, sw as isize - 1) as usize;
            let y1 = (yf as isize + 1).clamp(0, sh as isize - 1) as usize;
            let fx = (sx - xf).clamp(0.0, 1.0);
            let fy = (sy - yf).clamp(0.0, 1.0);
            let top =
                source[y0 * sw + x0] as f32 * (1.0 - fx) + source[y0 * sw + x1] as f32 * fx;
            let bottom =
                source[y1 * sw + x0] as f32 * (1.0 - fx) + source[y1 * sw + x1] as f32 * fx;
            *pixel = (top * (1.0 - fy) + bottom * fy).round() as u8;
        }
    });
    output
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
    use super::{
        axis_aligned_crop_bounds, build_bounds_roi_mask, intersect_mask_with_bounds,
        unique_export_path,
    };

    #[test]
    fn axis_aligned_crop_roi_helpers_clip_expected_region() {
        let mut crop = rawsuite_develop_core::CropParams::default();
        assert_eq!(axis_aligned_crop_bounds(&crop, 100, 80), None);
        crop.region = Some(rawsuite_develop_core::CropRegion {
            x: 0.0,
            y: 0.0,
            width: 0.5,
            height: 0.5,
        });
        let bounds = axis_aligned_crop_bounds(&crop, 100, 80).expect("bounds");
        assert_eq!(bounds, (0, 0, 58, 48));

        let mask = vec![200u8; 100 * 80];
        let clipped = intersect_mask_with_bounds(&mask, 100, 80, bounds);
        assert_eq!(clipped[10 * 100 + 10], 200);
        assert_eq!(clipped[70 * 100 + 90], 0);

        let rect_mask = build_bounds_roi_mask(100, 80, bounds);
        assert_eq!(rect_mask[10 * 100 + 10], 255);
        assert_eq!(rect_mask[70 * 100 + 90], 0);

        crop.rotation_degrees = 1.5;
        assert_eq!(axis_aligned_crop_bounds(&crop, 100, 80), None);
    }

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
