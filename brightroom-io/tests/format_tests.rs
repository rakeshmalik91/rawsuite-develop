use std::path::PathBuf;

use brightroom_io::{
    RawDecoder, RawlerDecoder, compute_source_id, is_raw_extension, is_supported_image,
    read_exif_metadata,
};

fn smart_cull_test_images_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../smart-cull/resources/test-images")
}

#[test]
fn detects_all_supported_formats_in_test_corpus() {
    let dir = smart_cull_test_images_dir();
    if !dir.is_dir() {
        return;
    }

    let expected_raw = ["DSC00706.ARW", "DSC09932-Enhanced-NR.dng"];
    let expected_raster = [
        "2025.06.15.perf.png",
        "20261121_142930.jpeg",
        "DSC00224.JPEG",
        "DSC09830-Enhanced-NR.jpg",
        "IMG_6961.PNG",
        "PXL_20250924_070901136.PANO.jpg",
        "Screenshot 2026-11-25 213639.png",
    ];

    for name in expected_raw {
        let p = dir.join(name);
        assert!(p.is_file(), "missing test file {}", p.display());
        assert!(is_supported_image(&p));
        assert!(is_raw_extension(&p));
    }

    for name in expected_raster {
        let p = dir.join(name);
        assert!(p.is_file(), "missing test file {}", p.display());
        assert!(is_supported_image(&p));
        assert!(!is_raw_extension(&p));
    }
}

#[test]
fn decode_sony_arw_raw_preview_exif_and_proxy() {
    let dir = smart_cull_test_images_dir();
    let arw = dir.join("DSC00706.ARW");
    if !arw.is_file() {
        return;
    }

    let decoder = RawlerDecoder::new();
    let raw = decoder.decode(&arw).expect("decode Sony ARW");
    assert!(raw.width > 1000 && raw.height > 1000);
    assert_eq!(raw.data.len(), (raw.width as usize) * (raw.height as usize) * 3);
    assert!(raw.data.iter().take(1000).all(|v| v.is_finite()));

    let preview = decoder.decode_preview(&arw).expect("extract ARW embedded preview");
    assert!(preview.starts_with(&[0xFF, 0xD8, 0xFF]));

    let meta = read_exif_metadata(&arw);
    assert!(!meta.camera_make.is_empty() || !raw.metadata.camera_make.is_empty());

    let sid = compute_source_id(&arw).expect("source id");
    assert_eq!(sid.filename, "DSC00706.ARW");
    assert!(sid.file_size > 1_000_000);

    let (pw, ph, xyz) = raw.build_linear_proxy_xyz(1024);
    assert!(pw <= 1024 && ph <= 1024);
    assert_eq!(pw.max(ph), 1024);
    assert_eq!(xyz.len(), (pw as usize) * (ph as usize) * 4);
}

#[test]
fn decode_adobe_dng_and_proxy() {
    let dir = smart_cull_test_images_dir();
    let dng = dir.join("DSC09932-Enhanced-NR.dng");
    if !dng.is_file() {
        return;
    }

    let decoder = RawlerDecoder::new();
    let raw = decoder.decode(&dng).expect("decode Adobe DNG");
    assert!(raw.width > 1000 && raw.height > 1000);
    assert_eq!(raw.data.len(), (raw.width as usize) * (raw.height as usize) * 3);
    assert!(raw.data.iter().take(1000).all(|v| v.is_finite()));

    let (pw, ph, xyz) = raw.build_linear_proxy_xyz(1024);
    assert_eq!(pw.max(ph), 1024);
    assert_eq!(xyz.len(), (pw as usize) * (ph as usize) * 4);
}

#[test]
fn decode_jpeg_uppercase_lowercase_pano_and_png_formats() {
    let dir = smart_cull_test_images_dir();
    if !dir.is_dir() {
        return;
    }

    let decoder = RawlerDecoder::new();
    let raster_files = [
        "20261121_142930.jpeg",
        "DSC00224.JPEG",
        "DSC09830-Enhanced-NR.jpg",
        "PXL_20250924_070901136.PANO.jpg",
        "IMG_6961.PNG",
        "2025.06.15.perf.png",
        "Screenshot 2026-11-25 213639.png",
    ];

    for name in raster_files {
        let path = dir.join(name);
        if !path.is_file() {
            continue;
        }
        let raw = decoder
            .decode(&path)
            .unwrap_or_else(|e| panic!("failed decoding {name}: {e}"));
        assert!(raw.width > 0 && raw.height > 0, "{name} empty dimensions");
        assert_eq!(
            raw.data.len(),
            (raw.width as usize) * (raw.height as usize) * 3,
            "{name} pixel buffer mismatch"
        );
        assert!(
            raw.data.iter().take(1024).all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)),
            "{name} linear values out of range"
        );

        let (pw, ph, xyz) = raw.build_linear_proxy_xyz(800);
        assert!(pw.max(ph) <= 800);
        assert_eq!(xyz.len(), (pw as usize) * (ph as usize) * 4);
    }
}
