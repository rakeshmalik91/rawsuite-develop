use std::path::{Path, PathBuf};

use rawsuite_develop_io::{
    RawDecoder, RawlerDecoder, compute_source_id, decode_thumbnail_rgba, is_raw_extension,
    is_supported_image, read_exif_metadata,
};

fn rawsuite_pick_test_images_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("RAWSUITE_TEST_IMAGES_DIR") {
        return PathBuf::from(dir);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../rawsuite-pick/resources/test-images")
}

/// Returns true when the corpus directory is present. When it is missing the
/// test is skipped only for local runs; CI sets
/// `RAWSUITE_TEST_IMAGES_REQUIRED=1` (with the corpus checked out alongside)
/// so a missing corpus fails loudly instead of silently passing.
fn require_corpus(dir: &Path) -> bool {
    if dir.is_dir() {
        return true;
    }
    let required = std::env::var("RAWSUITE_TEST_IMAGES_REQUIRED").is_ok_and(|v| v == "1");
    assert!(
        !required,
        "test-images corpus not found at {} \
         (set RAWSUITE_TEST_IMAGES_DIR or check out rawsuite-pick alongside)",
        dir.display()
    );
    false
}

fn corpus_file(dir: &Path, name: &str) -> PathBuf {
    let path = dir.join(name);
    assert!(
        path.is_file(),
        "expected corpus file {} to exist (run git lfs pull in rawsuite-pick)",
        path.display()
    );
    path
}

#[test]
fn detects_all_supported_formats_in_test_corpus() {
    let dir = rawsuite_pick_test_images_dir();
    if !require_corpus(&dir) {
        return;
    }

    let expected_raw = [
        "DSC00706.ARW",
        "DSC09932-Enhanced-NR.dng",
        "DSC_7278.NEF",
        "Canon_EOS_7D.CR2",
        "Canon_EOS_M50.CR3",
        "Fujifilm_X-E2S.RAF",
        "Hasselblad_H4D-40.fff",
        "Olympus_E-P3.ORF",
        "Panasonic_DMC-GF6.RW2",
        "Pentax_K-7.PEF",
    ];
    let expected_raster = [
        "2025.06.15.perf.png",
        "artwork.ora",
        "bike.jxl",
        "detail-16.avif",
        "DSC00224.JPEG",
        "DSC09830-Enhanced-NR.jpg",
        "IMG_0504.HEIC",
        "IMG_6961.PNG",
        "painting.kra",
        "photo.bmp",
        "photo.cur",
        "photo.dds",
        "photo.dpx",
        "photo.exr",
        "photo.fits",
        "photo.gif",
        "photo.hdr",
        "photo.heif",
        "photo.icns",
        "photo.ico",
        "photo.jfif",
        "photo.jp2",
        "photo.jpe",
        "photo.pbm",
        "photo.pcx",
        "photo.pfm",
        "photo.pgm",
        "photo.ppm",
        "photo.psd",
        "photo.qoi",
        "photo.tga",
        "photo.tif",
        "photo.tiff",
        "photo.webp",
        "PXL_20250924_070901136.PANO.jpg",
    ];
    let excluded_non_develop = ["vector.svg", "vector.svgz", "clip.mp4", "clip.mov"];

    for name in expected_raw {
        let p = dir.join(name);
        assert!(p.is_file(), "missing test file {}", p.display());
        assert!(is_supported_image(&p));
        assert!(is_raw_extension(&p));
    }

    let decoder = RawlerDecoder::new();
    for name in expected_raster {
        let p = dir.join(name);
        assert!(p.is_file(), "missing test file {}", p.display());
        assert!(is_supported_image(&p));
        assert!(!is_raw_extension(&p));
        let decoded = decoder
            .decode(&p)
            .unwrap_or_else(|e| panic!("failed decoding {name}: {e}"));
        assert!(decoded.width > 0 && decoded.height > 0, "{name}");
        let (tw, th, rgba) = decode_thumbnail_rgba(&p, 256)
            .unwrap_or_else(|e| panic!("failed thumbnail for {name}: {e}"));
        assert!(tw > 0 && th > 0 && !rgba.is_empty(), "{name}");
    }

    for name in excluded_non_develop {
        let p = dir.join(name);
        assert!(p.is_file(), "missing test file {}", p.display());
        assert!(!is_supported_image(&p), "Develop should exclude {name}");
    }
}

#[test]
fn decode_sony_arw_raw_preview_exif_and_proxy() {
    let dir = rawsuite_pick_test_images_dir();
    if !require_corpus(&dir) {
        return;
    }
    let arw = corpus_file(&dir, "DSC00706.ARW");

    let decoder = RawlerDecoder::new();
    let raw = decoder.decode(&arw).expect("decode Sony ARW");
    assert!(raw.width > 1000 && raw.height > 1000);
    assert_eq!(
        raw.data.len(),
        (raw.width as usize) * (raw.height as usize) * 3
    );
    assert!(raw.data.iter().take(1000).all(|v| v.is_finite()));

    let preview = decoder
        .decode_preview(&arw)
        .expect("extract ARW embedded preview");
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
    let dir = rawsuite_pick_test_images_dir();
    if !require_corpus(&dir) {
        return;
    }
    let dng = corpus_file(&dir, "DSC09932-Enhanced-NR.dng");

    let decoder = RawlerDecoder::new();
    let raw = decoder.decode(&dng).expect("decode Adobe DNG");
    assert!(raw.width > 1000 && raw.height > 1000);
    assert_eq!(
        raw.data.len(),
        (raw.width as usize) * (raw.height as usize) * 3
    );
    assert!(raw.data.iter().take(1000).all(|v| v.is_finite()));

    let (pw, ph, xyz) = raw.build_linear_proxy_xyz(1024);
    assert_eq!(pw.max(ph), 1024);
    assert_eq!(xyz.len(), (pw as usize) * (ph as usize) * 4);
}

#[test]
fn decode_nikon_nef_raw_preview_exif_and_proxy() {
    let dir = rawsuite_pick_test_images_dir();
    if !require_corpus(&dir) {
        return;
    }
    let nef = corpus_file(&dir, "DSC_7278.NEF");

    let decoder = RawlerDecoder::new();
    let raw = decoder.decode(&nef).expect("decode Nikon NEF (or embedded full preview)");
    assert!(raw.width > 1000 && raw.height > 1000);
    let preview = decoder
        .decode_preview(&nef)
        .expect("extract NEF embedded preview");
    assert!(preview.starts_with(&[0xFF, 0xD8, 0xFF]));

    let (tw, th, rgba) = decode_thumbnail_rgba(&nef, 192).expect("decode NEF thumbnail");
    assert!(tw > 0 && th > 0 && tw.max(th) <= 192);
    assert_eq!(rgba.len(), (tw as usize) * (th as usize) * 4);

    let meta = read_exif_metadata(&nef);
    assert!(!meta.camera_make.is_empty());

    let sid = compute_source_id(&nef).expect("source id");
    assert_eq!(sid.filename, "DSC_7278.NEF");
    assert!(sid.file_size > 1_000_000);

    // Nikon High-Efficiency* NEF compression is not yet supported for full sensor demosaic in
    // rawler 0.8.0; if full decode succeeds, verify proxy too, otherwise verify clean error.
    match decoder.decode(&nef) {
        Ok(raw) => {
            assert!(raw.width > 1000 && raw.height > 1000);
            assert_eq!(
                raw.data.len(),
                (raw.width as usize) * (raw.height as usize) * 3
            );
            assert!(raw.data.iter().take(1000).all(|v| v.is_finite()));
            let (pw, ph, xyz) = raw.build_linear_proxy_xyz(1024);
            assert_eq!(pw.max(ph), 1024);
            assert_eq!(xyz.len(), (pw as usize) * (ph as usize) * 4);
        }
        Err(err) => {
            let msg = err.to_string();
            assert!(
                msg.contains("HighEfficencyStar") || msg.contains("not supported"),
                "unexpected NEF decode error: {msg}"
            );
        }
    }
}

#[test]
fn decode_jpeg_uppercase_lowercase_pano_and_png_formats() {
    let dir = rawsuite_pick_test_images_dir();
    if !require_corpus(&dir) {
        return;
    }

    let decoder = RawlerDecoder::new();
    // NOTE: previously listed "20261121_142930.jpeg" and
    // "Screenshot 2026-11-25 213639.png" never existed in the corpus; the old
    // `continue`-on-missing masked that. They were removed here.
    let raster_files = [
        "DSC00224.JPEG",
        "DSC09830-Enhanced-NR.jpg",
        "PXL_20250924_070901136.PANO.jpg",
        "IMG_6961.PNG",
        "2025.06.15.perf.png",
        "IMG_0504.HEIC",
    ];

    for name in raster_files {
        let path = corpus_file(&dir, name);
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
            raw.data
                .iter()
                .take(1024)
                .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)),
            "{name} linear values out of range"
        );

        let (pw, ph, xyz) = raw.build_linear_proxy_xyz(800);
        assert!(pw.max(ph) <= 800);
        assert_eq!(xyz.len(), (pw as usize) * (ph as usize) * 4);
    }
}

#[test]
fn decode_canon_fuji_hasselblad_olympus_panasonic_pentax_raws() {
    let dir = rawsuite_pick_test_images_dir();
    if !require_corpus(&dir) {
        return;
    }
    let decoder = RawlerDecoder::new();
    for name in [
        "Canon_EOS_7D.CR2",
        "Canon_EOS_M50.CR3",
        "Fujifilm_X-E2S.RAF",
        "Hasselblad_H4D-40.fff",
        "Olympus_E-P3.ORF",
        "Panasonic_DMC-GF6.RW2",
        "Pentax_K-7.PEF",
    ] {
        let path = corpus_file(&dir, name);
        let raw = decoder
            .decode(&path)
            .unwrap_or_else(|e| panic!("failed decoding {name}: {e}"));
        assert!(raw.width > 500 && raw.height > 500, "{name} invalid dims");
        assert_eq!(
            raw.data.len(),
            (raw.width as usize) * (raw.height as usize) * 3
        );
        let (tw, th, rgba) = decode_thumbnail_rgba(&path, 256)
            .unwrap_or_else(|e| panic!("failed thumbnail {name}: {e}"));
        assert!(tw > 0 && th > 0 && rgba.len() == (tw * th * 4) as usize);
    }
}
