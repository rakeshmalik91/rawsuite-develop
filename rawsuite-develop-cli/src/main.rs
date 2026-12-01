use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use rawsuite_develop_core::{CropParams, DevelopParams, ToneMapperChoice, WorkingColorSpace};
use rawsuite_develop_gpu::{
    DevelopUniforms, GpuContext, HistogramCompute, ProxyPipeline, TiledPipeline,
    create_output_texture, upload_xyz_rgba16f,
};
use rawsuite_develop_io::{
    ExportFormat, RawDecoder, RawlerDecoder, StubDecoder, export_image, find_xmp_for_image,
    load_edit_document, read_exif_metadata, read_xmp_sidecar,
};

#[derive(Debug, Parser)]
#[command(
    name = "rawsuite-develop-cli",
    version,
    about = "RawSuite: Develop headless RAW processor, batch exporter, and benchmark CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliFormat {
    Jpeg,
    Png,
    Tiff16,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliToneMapper {
    Agx,
    Sigmoid,
    Neutral,
}

impl From<CliToneMapper> for ToneMapperChoice {
    fn from(v: CliToneMapper) -> Self {
        match v {
            CliToneMapper::Agx => ToneMapperChoice::AgX,
            CliToneMapper::Sigmoid => ToneMapperChoice::Sigmoid,
            CliToneMapper::Neutral => ToneMapperChoice::Neutral,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Render a RAW or raster image through the scene-referred GPU pipeline.
    Render {
        /// Input RAW or image file path (or ignored when --synthetic is set).
        input: PathBuf,
        /// Output image file path.
        #[arg(long, short)]
        out: PathBuf,
        /// Output format (inferred from --out extension if omitted).
        #[arg(long, value_enum)]
        format: Option<CliFormat>,
        /// JPEG quality (1-100).
        #[arg(long, default_value_t = 92)]
        quality: u8,
        /// Exposure compensation in EV stops.
        #[arg(long)]
        exposure: Option<f32>,
        /// White balance color temperature in Kelvin.
        #[arg(long)]
        temperature: Option<f32>,
        /// White balance tint (-150..150).
        #[arg(long)]
        tint: Option<f32>,
        /// Contrast (-100..100).
        #[arg(long)]
        contrast: Option<f32>,
        /// Highlights (-100..100).
        #[arg(long)]
        highlights: Option<f32>,
        /// Shadows (-100..100).
        #[arg(long)]
        shadows: Option<f32>,
        /// Saturation (-100..100).
        #[arg(long)]
        saturation: Option<f32>,
        /// Vibrance (-100..100).
        #[arg(long)]
        vibrance: Option<f32>,
        /// Display tone mapper.
        #[arg(long, value_enum)]
        tone_mapper: Option<CliToneMapper>,
        /// GPU tile edge size for tiled full-res execution.
        #[arg(long, default_value_t = 1024)]
        tile_size: u32,
        /// Ignore `.rawsuite-develop.json` sidecar if present.
        #[arg(long)]
        no_sidecar: bool,
        /// Render a synthetic HDR test frame instead of reading input from disk.
        #[arg(long)]
        synthetic: bool,
    },
    /// Inspect EXIF metadata and sidecar status for an image.
    Info {
        /// Input image path.
        input: PathBuf,
    },
    /// Benchmark decode, proxy GPU latency, histogram, and tiled full-res export.
    Bench {
        /// Input image path (or ignored when --synthetic is set).
        input: PathBuf,
        /// Number of proxy GPU iterations to average.
        #[arg(long, default_value_t = 10)]
        iterations: u32,
        /// Use synthetic HDR test frame instead of a real file.
        #[arg(long)]
        synthetic: bool,
    },
}

fn infer_format(path: &Path, explicit: Option<CliFormat>, quality: u8) -> ExportFormat {
    let fmt = explicit.unwrap_or_else(|| {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref()
        {
            Some("png") => CliFormat::Png,
            Some("tif" | "tiff") => CliFormat::Tiff16,
            _ => CliFormat::Jpeg,
        }
    });
    match fmt {
        CliFormat::Jpeg => ExportFormat::Jpeg { quality },
        CliFormat::Png => ExportFormat::Png,
        CliFormat::Tiff16 => ExportFormat::Tiff16,
    }
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Render {
            input,
            out,
            format,
            quality,
            exposure,
            temperature,
            tint,
            contrast,
            highlights,
            shadows,
            saturation,
            vibrance,
            tone_mapper,
            tile_size,
            no_sidecar,
            synthetic,
        } => {
            let t0 = Instant::now();
            let raw = if synthetic {
                StubDecoder::default()
                    .decode(&input)
                    .map_err(|e| e.to_string())?
            } else {
                RawlerDecoder::new()
                    .decode(&input)
                    .map_err(|e| e.to_string())?
            };
            let decode_ms = t0.elapsed().as_secs_f32() * 1000.0;

            let mut develop = DevelopParams::default();
            let mut crop = CropParams::default();
            let mut tm = ToneMapperChoice::AgX;

            if !synthetic && !no_sidecar {
                if let Ok(Some(doc)) = load_edit_document(&input) {
                    develop = doc.develop;
                    crop = doc.crop;
                    tm = doc.tone_mapper;
                    println!("Loaded sidecar edits for {}", input.display());
                }
            }

            if let Some(v) = exposure {
                develop.exposure = v;
            }
            if let Some(v) = temperature {
                develop.white_balance.temperature = v;
            }
            if let Some(v) = tint {
                develop.white_balance.tint = v;
            }
            if let Some(v) = contrast {
                develop.contrast = v;
            }
            if let Some(v) = highlights {
                develop.highlights = v;
            }
            if let Some(v) = shadows {
                develop.shadows = v;
            }
            if let Some(v) = saturation {
                develop.saturation = v;
            }
            if let Some(v) = vibrance {
                develop.vibrance = v;
            }
            if let Some(v) = tone_mapper {
                tm = v.into();
            }

            let xyz_rgba = raw.to_xyz_rgba_f32();
            let ctx = GpuContext::new_blocking().map_err(|e| e.to_string())?;
            let proxy_pipe = ProxyPipeline::new(&ctx);
            let tiled = TiledPipeline::new(&proxy_pipe);
            let uniforms = DevelopUniforms::from_params(
                &develop,
                &crop,
                tm,
                WorkingColorSpace::LinearRec2020,
                raw.width,
                raw.height,
            );

            let t_gpu = Instant::now();
            let rendered = tiled
                .render_full_res_export_rgba8(
                    &ctx, xyz_rgba, raw.width, raw.height, tile_size, &uniforms,
                )
                .map_err(|e| e.to_string())?;
            let gpu_ms = t_gpu.elapsed().as_secs_f32() * 1000.0;

            let export_fmt = infer_format(&out, format, quality);
            export_image(
                &rendered.rgba8,
                rendered.width,
                rendered.height,
                export_fmt,
                &out,
            )
            .map_err(|e| e.to_string())?;

            println!(
                "Rendered {}x{} -> {} ({:?}) | decode: {:.1} ms, GPU tiled: {:.1} ms",
                rendered.width,
                rendered.height,
                out.display(),
                export_fmt,
                decode_ms,
                gpu_ms
            );
            Ok(())
        }
        Commands::Info { input } => {
            let meta = read_exif_metadata(&input);
            println!("File:         {}", input.display());
            println!(
                "Camera Make:  {}",
                if meta.camera_make.is_empty() {
                    "-"
                } else {
                    &meta.camera_make
                }
            );
            println!(
                "Camera Model: {}",
                if meta.camera_model.is_empty() {
                    "-"
                } else {
                    &meta.camera_model
                }
            );
            println!("Lens:         {}", meta.lens.as_deref().unwrap_or("-"));
            println!(
                "ISO:          {}",
                meta.iso.map_or("-".to_string(), |v| v.to_string())
            );
            println!(
                "Shutter:      {}",
                meta.shutter_speed.as_deref().unwrap_or("-")
            );
            println!(
                "Aperture:     {}",
                meta.aperture
                    .map_or("-".to_string(), |v| format!("f/{v:.1}"))
            );
            println!(
                "Focal Length: {}",
                meta.focal_length
                    .map_or("-".to_string(), |v| format!("{v:.0} mm"))
            );

            if let Some(xmp_path) = find_xmp_for_image(&input) {
                match read_xmp_sidecar(&xmp_path) {
                    Ok(xmp) => println!(
                        "XMP Sidecar:  {} (rating={:?}, pick={:?}, label={:?})",
                        xmp_path.display(),
                        xmp.rating,
                        xmp.pick_flag,
                        xmp.label
                    ),
                    Err(e) => println!("XMP Sidecar:  {} (error: {e})", xmp_path.display()),
                }
            } else {
                println!("XMP Sidecar:  none");
            }

            match load_edit_document(&input) {
                Ok(Some(doc)) => println!(
                    "Develop:      {} (EV {:+.2}, {:?}, {} masks, {} snapshots)",
                    doc.modified_at,
                    doc.develop.exposure,
                    doc.tone_mapper,
                    doc.masks.len(),
                    doc.snapshots.len()
                ),
                Ok(None) => println!("Develop:      no .rawsuite-develop.json sidecar"),
                Err(e) => println!("Develop:      error reading sidecar ({e})"),
            }
            Ok(())
        }
        Commands::Bench {
            input,
            iterations,
            synthetic,
        } => {
            let t_dec = Instant::now();
            let raw = if synthetic {
                StubDecoder {
                    width: 2560,
                    height: 1706,
                }
                .decode(&input)
                .map_err(|e| e.to_string())?
            } else {
                RawlerDecoder::new()
                    .decode(&input)
                    .map_err(|e| e.to_string())?
            };
            let decode_ms = t_dec.elapsed().as_secs_f32() * 1000.0;

            let t_proxy = Instant::now();
            let (pw, ph, proxy_xyz) = raw.build_linear_proxy_xyz(2560);
            let proxy_ms = t_proxy.elapsed().as_secs_f32() * 1000.0;

            let ctx = GpuContext::new_blocking().map_err(|e| e.to_string())?;
            println!("GPU Adapter:  {}", ctx.summary());

            let t_up = Instant::now();
            let in_tex = upload_xyz_rgba16f(&ctx, &proxy_xyz, pw, ph).map_err(|e| e.to_string())?;
            let out_tex = create_output_texture(&ctx, pw, ph);
            let upload_ms = t_up.elapsed().as_secs_f32() * 1000.0;

            let pipe = ProxyPipeline::new(&ctx);
            let hist = HistogramCompute::new(&ctx);
            let uniforms = DevelopUniforms::from_params(
                &DevelopParams::default(),
                &CropParams::default(),
                ToneMapperChoice::AgX,
                WorkingColorSpace::LinearRec2020,
                pw,
                ph,
            );

            // Warmup
            pipe.execute(&ctx, &in_tex, &out_tex, &uniforms);
            ctx.wait_idle();

            let iters = iterations.max(1);
            let mut total_gpu_ms = 0.0_f64;
            for _ in 0..iters {
                let t = Instant::now();
                pipe.execute(&ctx, &in_tex, &out_tex, &uniforms);
                ctx.wait_idle();
                total_gpu_ms += t.elapsed().as_secs_f64() * 1000.0;
            }
            let avg_gpu_ms = total_gpu_ms / iters as f64;

            let t_hist = Instant::now();
            let bins = hist
                .compute(&ctx, &out_tex, pw, ph)
                .map_err(|e| e.to_string())?;
            let hist_ms = t_hist.elapsed().as_secs_f32() * 1000.0;
            let total_samples: u32 = bins.luma.iter().sum();

            println!(
                "Image:        {}x{} -> proxy {}x{}",
                raw.width, raw.height, pw, ph
            );
            println!("Decode:       {decode_ms:.2} ms");
            println!("Proxy build:  {proxy_ms:.2} ms");
            println!("VRAM upload:  {upload_ms:.2} ms");
            println!("GPU pass avg: {avg_gpu_ms:.2} ms ({iters} runs)");
            println!("Histogram:    {hist_ms:.2} ms ({total_samples} px)");
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    env_logger::init();
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn cli_parses_render_and_bench() {
        let parsed = Cli::try_parse_from([
            "rawsuite-develop-cli",
            "render",
            "photo.arw",
            "--out",
            "out.jpg",
            "--exposure",
            "1.5",
            "--tone-mapper",
            "agx",
        ]);
        assert!(parsed.is_ok());

        let bench =
            Cli::try_parse_from(["rawsuite-develop-cli", "bench", "photo.arw", "--synthetic"]);
        assert!(bench.is_ok());
    }

    #[test]
    fn synthetic_tiled_render_pipeline_e2e() {
        let Ok(ctx) = GpuContext::new_blocking() else {
            return;
        };
        let dir = tempdir().unwrap();
        let out_path = dir.path().join("synthetic.png");
        let raw = StubDecoder {
            width: 320,
            height: 200,
        }
        .generate_synthetic();
        let xyz = raw.to_xyz_rgba_f32();
        let pipe = ProxyPipeline::new(&ctx);
        let tiled = TiledPipeline::new(&pipe);
        let crop = CropParams {
            region: Some(rawsuite_develop_core::CropRegion {
                x: 0.25,
                y: 0.25,
                width: 0.5,
                height: 0.5,
            }),
            ..CropParams::default()
        };
        let uniforms = DevelopUniforms::from_params(
            &DevelopParams::default(),
            &crop,
            ToneMapperChoice::AgX,
            WorkingColorSpace::LinearRec2020,
            raw.width,
            raw.height,
        );
        let rendered = tiled
            .render_full_res_export_rgba8(&ctx, xyz, raw.width, raw.height, 128, &uniforms)
            .unwrap();
        assert_eq!((rendered.width, rendered.height), (160, 100));
        export_image(
            &rendered.rgba8,
            rendered.width,
            rendered.height,
            ExportFormat::Png,
            &out_path,
        )
        .unwrap();
        assert!(out_path.exists());
    }
}
