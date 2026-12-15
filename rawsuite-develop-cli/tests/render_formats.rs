use std::path::PathBuf;

use rawsuite_develop_core::{CropParams, DevelopParams, ToneMapperChoice, WorkingColorSpace};
use rawsuite_develop_gpu::{DevelopUniforms, GpuContext, ProxyPipeline, TiledPipeline};
use rawsuite_develop_io::{ExportFormat, RawDecoder, RawlerDecoder, export_image};
use tempfile::tempdir;

fn rawsuite_pick_test_images_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("RAWSUITE_TEST_IMAGES_DIR") {
        return PathBuf::from(dir);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../rawsuite-pick/resources/test-images")
}

fn corpus_required() -> bool {
    std::env::var("RAWSUITE_TEST_IMAGES_REQUIRED").is_ok_and(|v| v == "1")
}

#[test]
fn end_to_end_gpu_render_across_arw_dng_jpeg_pano_and_png() {
    let dir = rawsuite_pick_test_images_dir();
    if !dir.is_dir() {
        assert!(
            !corpus_required(),
            "test-images corpus not found at {} \
             (set RAWSUITE_TEST_IMAGES_DIR or check out rawsuite-pick alongside)",
            dir.display()
        );
        return;
    }

    let ctx = match GpuContext::new_blocking() {
        Ok(ctx) => ctx,
        Err(err) => {
            // Windows CI runners always expose a WARP software adapter, so a
            // missing GPU there is a real failure. Other runners without an
            // adapter skip (logged) instead of failing the suite.
            assert!(
                !(corpus_required() && cfg!(windows)),
                "GPU context unavailable on Windows CI runner: {err}"
            );
            eprintln!("skipping GPU render test (no GPU adapter): {err}");
            return;
        }
    };
    let pipe = ProxyPipeline::new(&ctx);
    let tiled = TiledPipeline::new(&pipe);
    let decoder = RawlerDecoder::new();
    let out_dir = tempdir().unwrap();

    let cases = [
        (
            "DSC00706.ARW",
            ExportFormat::Jpeg { quality: 90 },
            "arw_out.jpg",
        ),
        (
            "DSC09932-Enhanced-NR.dng",
            ExportFormat::Jpeg { quality: 90 },
            "dng_out.jpg",
        ),
        (
            "PXL_20250924_070901136.PANO.jpg",
            ExportFormat::Png,
            "pano_out.png",
        ),
        ("IMG_6961.PNG", ExportFormat::Tiff16, "png_out.tiff"),
        ("DSC00224.JPEG", ExportFormat::Png, "jpeg_upper_out.png"),
    ];

    let case_count = cases.len();
    let mut rendered = 0usize;
    for (src_name, fmt, out_name) in cases {
        let src = dir.join(src_name);
        assert!(
            src.is_file(),
            "expected corpus file {} to exist (run git lfs pull in rawsuite-pick)",
            src.display()
        );
        let raw = decoder
            .decode(&src)
            .unwrap_or_else(|e| panic!("failed decoding {src_name}: {e}"));
        let (pw, ph, xyz) = raw.build_linear_proxy_xyz(1280);
        let uniforms = DevelopUniforms::from_params(
            &DevelopParams::default(),
            &CropParams::default(),
            ToneMapperChoice::AgX,
            WorkingColorSpace::LinearRec2020,
            pw,
            ph,
        );
        // Use 512 px tiles so multi-tile overlap-apron execution is exercised for every format.
        let rgba8 = tiled
            .render_full_res_rgba8(&ctx, &xyz, pw, ph, 512, &uniforms)
            .unwrap_or_else(|e| panic!("failed GPU tiled render for {src_name}: {e}"));
        assert_eq!(rgba8.len(), (pw as usize) * (ph as usize) * 4);

        let out_path = out_dir.path().join(out_name);
        export_image(&rgba8, pw, ph, fmt, &out_path)
            .unwrap_or_else(|e| panic!("failed exporting {out_name}: {e}"));
        let meta = std::fs::metadata(&out_path).unwrap();
        assert!(meta.len() > 1000, "{out_name} unexpectedly small");
        rendered += 1;
    }
    assert_eq!(rendered, case_count, "every corpus case must render end-to-end");
}
