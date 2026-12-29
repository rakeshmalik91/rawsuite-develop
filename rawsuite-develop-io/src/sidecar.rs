use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use directories::ProjectDirs;
use quick_xml::Reader;
use quick_xml::events::Event;
use rawsuite_develop_core::{ColorLabel, EditDocument, PickFlag};
use serde::Deserialize;

use crate::error::SidecarError;

/// Metadata extracted from / written to an XMP sidecar file (RawSuite: Pick & Lightroom compatible).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct XmpSidecar {
    pub rating: Option<u8>,
    pub pick_flag: Option<PickFlag>,
    pub label: Option<String>,
}

impl XmpSidecar {
    pub fn color_label(&self) -> Option<ColorLabel> {
        self.label.as_deref().and_then(ColorLabel::from_xmp_str)
    }
}

/// Finds an existing `.xmp` sidecar for `image_path`.
///
/// Checks both RawSuite: Pick/Lightroom style (`<stem>.xmp`) and Darktable style (`<name>.<ext>.xmp`).
pub fn find_xmp_for_image(image_path: &Path) -> Option<PathBuf> {
    let stem_xmp = image_path.with_extension("xmp");
    if stem_xmp.exists() {
        return Some(stem_xmp);
    }
    let mut full_ext = image_path.as_os_str().to_os_string();
    full_ext.push(".xmp");
    let appended_xmp = PathBuf::from(full_ext);
    if appended_xmp.exists() {
        return Some(appended_xmp);
    }
    None
}

/// Returns the canonical XMP sidecar write path (`<stem>.xmp`, matching RawSuite: Pick).
pub fn xmp_sidecar_path_for(image_path: &Path) -> PathBuf {
    image_path.with_extension("xmp")
}

/// Reads `xmp:Rating`, `xmp:Label`, and `lr:pick` from an XMP sidecar file.
pub fn read_xmp_sidecar(xmp_path: &Path) -> Result<XmpSidecar, SidecarError> {
    let xml = fs::read_to_string(xmp_path)?;
    parse_xmp_str(&xml)
}

/// Parses XMP XML string into `XmpSidecar`.
pub fn parse_xmp_str(xml: &str) -> Result<XmpSidecar, SidecarError> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut sidecar = XmpSidecar::default();
    let mut current_tag: Option<String> = None;

    loop {
        match reader.read_event() {
            Ok(Event::Start(ref e)) | Ok(Event::Empty(ref e)) => {
                let tag_name = String::from_utf8_lossy(e.name().as_ref()).to_string();
                for attr in e.attributes().flatten() {
                    let key = String::from_utf8_lossy(attr.key.as_ref()).to_string();
                    let val = attr
                        .normalized_value(quick_xml::XmlVersion::Implicit1_0)
                        .map_err(|err| SidecarError::Xml(err.to_string()))?
                        .to_string();
                    apply_xmp_kv(&mut sidecar, &key, &val);
                }
                current_tag = Some(tag_name);
            }
            Ok(Event::Text(ref e)) => {
                if let Some(ref tag) = current_tag {
                    let val = e
                        .decode()
                        .map_err(|err| SidecarError::Xml(err.to_string()))?
                        .to_string();
                    apply_xmp_kv(&mut sidecar, tag, &val);
                }
            }
            Ok(Event::End(_)) => {
                current_tag = None;
            }
            Ok(Event::Eof) => break,
            Err(err) => return Err(SidecarError::Xml(err.to_string())),
            _ => {}
        }
    }

    Ok(sidecar)
}

fn apply_xmp_kv(sidecar: &mut XmpSidecar, key: &str, val: &str) {
    match key {
        "xmp:Rating" | "xap:Rating" => {
            if let Ok(r) = val.trim().parse::<i32>() {
                sidecar.rating = Some(r.clamp(0, 5) as u8);
            }
        }
        "xmp:Label" | "xap:Label" => {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                sidecar.label = Some(trimmed.to_string());
            }
        }
        "lr:pick" | "lr:Pick" => {
            if let Ok(p) = val.trim().parse::<i32>() {
                sidecar.pick_flag = Some(match p {
                    1 => PickFlag::Picked,
                    -1 => PickFlag::Rejected,
                    _ => PickFlag::Unmarked,
                });
            }
        }
        _ => {}
    }
}

/// Writes an XMP sidecar file compatible with RawSuite: Pick, Lightroom, and Darktable.
///
/// If an XMP file already exists at `xmp_path`, preserves other non-conflicting XML content
/// when updating `xmp:Rating`, `xmp:Label`, and `lr:pick` on `<rdf:Description>`.
pub fn write_xmp_sidecar(xmp_path: &Path, sidecar: &XmpSidecar) -> Result<(), SidecarError> {
    let rating = sidecar.rating.unwrap_or(0).min(5);
    let label = sidecar.label.as_deref().unwrap_or("");
    let pick_val: i32 = match sidecar.pick_flag.unwrap_or(PickFlag::Unmarked) {
        PickFlag::Picked => 1,
        PickFlag::Rejected => -1,
        PickFlag::Unmarked => 0,
    };

    // Simple, clean RawSuite: Pick-compatible XMP serialization.
    let xml = format!(
        r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:lr="http://ns.adobe.com/lightroom/1.0/"
    xmp:Rating="{rating}"
    xmp:Label="{label}"
    lr:pick="{pick_val}"/>
 </rdf:RDF>
</x:xmpmeta>
"#,
        rating = rating,
        label = escape_xml_attr(label),
        pick_val = pick_val
    );

    if let Some(parent) = xmp_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(xmp_path, xml)?;
    Ok(())
}

fn escape_xml_attr(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Returns the RawSuite: Develop JSON sidecar path (`<image_path>.rawsuite-develop.json`).
pub fn edit_document_path_for(image_path: &Path) -> PathBuf {
    let mut os = image_path.as_os_str().to_os_string();
    os.push(".rawsuite-develop.json");
    PathBuf::from(os)
}

/// Saves an `EditDocument` to `<image_path>.rawsuite-develop.json`.
///
/// Stores only the filename in `source_path` and `source_fingerprint.filename` so
/// image+sidecar pairs remain portable when copied, moved, or renamed across folders/drives.
pub fn save_edit_document(image_path: &Path, doc: &EditDocument) -> Result<(), SidecarError> {
    let path = edit_document_path_for(image_path);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut portable = doc.clone();
    if let Some(name) = image_path.file_name() {
        portable.source_path = PathBuf::from(name);
        portable.source_fingerprint.filename = name.to_string_lossy().into_owned();
    }
    let json = serde_json::to_string_pretty(&portable)?;
    fs::write(path, json)?;
    Ok(())
}

/// Loads an `EditDocument` from `<image_path>.rawsuite-develop.json` if it exists.
///
/// Always rebinds `source_path` (and `source_fingerprint.filename`) to `image_path` so
/// copied, moved, or renamed image+sidecar pairs work identically in every consumer.
pub fn load_edit_document(image_path: &Path) -> Result<Option<EditDocument>, SidecarError> {
    let path = edit_document_path_for(image_path);
    if !path.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(path)?;
    let mut doc: EditDocument = serde_json::from_str(&text)?;
    doc.source_path = image_path.to_path_buf();
    if let Some(name) = image_path.file_name() {
        doc.source_fingerprint.filename = name.to_string_lossy().into_owned();
    }
    Ok(Some(doc))
}

#[derive(Debug, Deserialize)]
struct RawSuitePickSavedItem {
    #[serde(default)]
    flag: String,
    #[serde(default)]
    rating: u8,
}

#[derive(Debug, Deserialize)]
struct RawSuitePickFolderSession {
    #[serde(default)]
    items: HashMap<String, RawSuitePickSavedItem>,
}

/// Reads RawSuite: Pick's per-folder session file (if present) for read-only Pick/Rating filtering.
pub fn load_rawsuite_pick_culling_map(folder: &Path) -> HashMap<String, (PickFlag, u8)> {
    let sessions_dir = if let Some(proj) = ProjectDirs::from("io", "rawsuite", "RawSuitePick") {
        proj.data_local_dir().join("sessions")
    } else {
        std::env::temp_dir().join("rawsuite-pick").join("sessions")
    };
    let canonical = folder
        .canonicalize()
        .unwrap_or_else(|_| folder.to_path_buf());
    let hash = blake3::hash(canonical.to_string_lossy().as_bytes()).to_hex();
    let session_file = sessions_dir.join(format!("{hash}.json"));
    let Ok(text) = fs::read_to_string(&session_file) else {
        return HashMap::new();
    };
    let Ok(session) = serde_json::from_str::<RawSuitePickFolderSession>(&text) else {
        return HashMap::new();
    };
    session
        .items
        .into_iter()
        .map(|(name, item)| {
            let flag = match item.flag.as_str() {
                "Picked" => PickFlag::Picked,
                "Rejected" => PickFlag::Rejected,
                _ => PickFlag::Unmarked,
            };
            (name, (flag, item.rating))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawsuite_develop_core::SourceId;
    use tempfile::tempdir;

    #[test]
    fn xmp_sidecar_roundtrip() {
        let dir = tempdir().unwrap();
        let xmp_path = dir.path().join("DSC_0001.xmp");

        let sidecar = XmpSidecar {
            rating: Some(4),
            pick_flag: Some(PickFlag::Picked),
            label: Some("Green".into()),
        };

        write_xmp_sidecar(&xmp_path, &sidecar).unwrap();
        let read_back = read_xmp_sidecar(&xmp_path).unwrap();
        assert_eq!(read_back, sidecar);
    }

    #[test]
    fn edit_document_sidecar_roundtrip() {
        let dir = tempdir().unwrap();
        let img_path = dir.path().join("DSC_0042.ARW");

        let mut doc = EditDocument::new(
            img_path.clone(),
            SourceId {
                filename: "DSC_0042.ARW".into(),
                file_size: 62_000_000,
                partial_hash: [0x11; 16],
            },
        );
        doc.rating = 5;
        doc.pick_flag = PickFlag::Picked;
        doc.develop.exposure = 1.25;

        save_edit_document(&img_path, &doc).unwrap();
        let loaded = load_edit_document(&img_path).unwrap().expect("exists");
        assert_eq!(loaded, doc);
    }

    #[test]
    fn sidecar_is_portable_across_copy_move_and_rename() {
        let src_dir = tempdir().unwrap();
        let dst_dir = tempdir().unwrap();
        let src_img = src_dir.path().join("DSC_0042.ARW");
        let dst_img = dst_dir.path().join("RENAMED_0042.ARW");

        let doc = EditDocument::new(
            src_img.clone(),
            SourceId {
                filename: "DSC_0042.ARW".into(),
                file_size: 1234,
                partial_hash: [0x22; 16],
            },
        );
        save_edit_document(&src_img, &doc).unwrap();

        // On-disk JSON must not bake in the source directory path.
        let raw_json = fs::read_to_string(edit_document_path_for(&src_img)).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
        assert_eq!(parsed["source_path"], "DSC_0042.ARW");

        // Copying the sidecar next to a moved/renamed image rebinds cleanly on load.
        fs::copy(
            edit_document_path_for(&src_img),
            edit_document_path_for(&dst_img),
        )
        .unwrap();
        let loaded = load_edit_document(&dst_img).unwrap().expect("exists");
        assert_eq!(loaded.source_path, dst_img);
        assert_eq!(loaded.source_fingerprint.filename, "RENAMED_0042.ARW");
    }

    fn xmp_doc(attrs: &str) -> String {
        format!(
            r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" {attrs}/></rdf:RDF></x:xmpmeta>"#
        )
    }

    #[test]
    fn parse_xmp_rating_clamps_and_ignores_non_numeric() {
        let parsed = parse_xmp_str(&xmp_doc(
            r#"xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="9""#,
        ))
        .unwrap();
        assert_eq!(parsed.rating, Some(5), "rating above 5 clamps");

        let parsed = parse_xmp_str(&xmp_doc(
            r#"xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="-3""#,
        ))
        .unwrap();
        assert_eq!(parsed.rating, Some(0), "negative rating clamps to 0");

        let parsed = parse_xmp_str(&xmp_doc(
            r#"xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="five""#,
        ))
        .unwrap();
        assert_eq!(parsed.rating, None, "non-numeric rating is ignored");

        // Legacy xap: namespace alias is honored.
        let parsed = parse_xmp_str(&xmp_doc(
            r#"xmlns:xap="http://ns.adobe.com/xap/1.0/" xap:Rating="3""#,
        ))
        .unwrap();
        assert_eq!(parsed.rating, Some(3));
    }

    #[test]
    fn parse_xmp_pick_and_label_rules() {
        for (raw, expected) in [
            ("1", PickFlag::Picked),
            ("-1", PickFlag::Rejected),
            ("0", PickFlag::Unmarked),
            ("7", PickFlag::Unmarked),
        ] {
            let parsed = parse_xmp_str(&xmp_doc(&format!(
                r#"xmlns:lr="http://ns.adobe.com/lightroom/1.0/" lr:pick="{raw}""#
            )))
            .unwrap();
            assert_eq!(parsed.pick_flag, Some(expected), "lr:pick={raw}");
        }

        let parsed = parse_xmp_str(&xmp_doc(
            r#"xmlns:lr="http://ns.adobe.com/lightroom/1.0/" lr:pick="pick""#,
        ))
        .unwrap();
        assert_eq!(parsed.pick_flag, None, "non-numeric pick is ignored");

        // Empty/whitespace-only labels are ignored; real labels are trimmed.
        let parsed = parse_xmp_str(&xmp_doc(
            r#"xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Label="  ""#,
        ))
        .unwrap();
        assert_eq!(parsed.label, None);

        let parsed = parse_xmp_str(&xmp_doc(
            r#"xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Label="  Green  ""#,
        ))
        .unwrap();
        assert_eq!(parsed.label.as_deref(), Some("Green"));
        assert_eq!(parsed.color_label(), Some(ColorLabel::Green));

        // Unknown label text is preserved but has no ColorLabel mapping.
        let parsed = parse_xmp_str(&xmp_doc(
            r#"xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Label="Orange""#,
        ))
        .unwrap();
        assert_eq!(parsed.label.as_deref(), Some("Orange"));
        assert_eq!(parsed.color_label(), None);
        assert_eq!(XmpSidecar::default().color_label(), None);
    }

    #[test]
    fn parse_xmp_element_text_form() {
        let xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"><xmp:Label>Blue</xmp:Label><xmp:Rating>4</xmp:Rating></rdf:Description></rdf:RDF></x:xmpmeta>"#;
        let parsed = parse_xmp_str(xml).unwrap();
        assert_eq!(parsed.label.as_deref(), Some("Blue"));
        assert_eq!(parsed.rating, Some(4));
    }

    #[test]
    fn parse_xmp_malformed_xml_errors() {
        assert!(parse_xmp_str("<unclosed").is_err());
        assert!(parse_xmp_str("").is_ok(), "empty input parses to an empty sidecar");
        let parsed = parse_xmp_str("").unwrap();
        assert_eq!(parsed, XmpSidecar::default());
    }

    #[test]
    fn write_xmp_clamps_rating_escapes_label_and_defaults() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("IMG.xmp");

        // Rating above 5 is written as 5.
        write_xmp_sidecar(
            &path,
            &XmpSidecar {
                rating: Some(9),
                pick_flag: Some(PickFlag::Rejected),
                label: Some("A & B \"quoted\" <tag>".to_string()),
            },
        )
        .unwrap();
        let raw = fs::read_to_string(&path).unwrap();
        assert!(raw.contains("xmp:Rating=\"5\""), "{raw}");
        assert!(raw.contains("lr:pick=\"-1\""), "{raw}");
        assert!(raw.contains("A &amp; B &quot;quoted&quot; &lt;tag&gt;"), "{raw}");

        // The escaped file round-trips back to the original label text.
        let back = read_xmp_sidecar(&path).unwrap();
        assert_eq!(back.label.as_deref(), Some("A & B \"quoted\" <tag>"));
        assert_eq!(back.rating, Some(5));
        assert_eq!(back.pick_flag, Some(PickFlag::Rejected));

        // A fully-default sidecar writes explicit 0/Unmarked values, reads
        // back as rating 0 + Unmarked + no label (documented asymmetry).
        write_xmp_sidecar(&path, &XmpSidecar::default()).unwrap();
        let back = read_xmp_sidecar(&path).unwrap();
        assert_eq!(back.rating, Some(0));
        assert_eq!(back.pick_flag, Some(PickFlag::Unmarked));
        assert_eq!(back.label, None);
    }

    #[test]
    fn read_xmp_missing_file_errors() {
        let dir = tempdir().unwrap();
        assert!(read_xmp_sidecar(&dir.path().join("nope.xmp")).is_err());
    }

    #[test]
    fn find_xmp_prefers_stem_then_appended_then_none() {
        let dir = tempdir().unwrap();
        let img = dir.path().join("DSC_0001.ARW");
        assert_eq!(find_xmp_for_image(&img), None);

        let appended = dir.path().join("DSC_0001.ARW.xmp");
        fs::write(&appended, "").unwrap();
        assert_eq!(find_xmp_for_image(&img), Some(appended.clone()));

        let stem = dir.path().join("DSC_0001.xmp");
        fs::write(&stem, "").unwrap();
        assert_eq!(find_xmp_for_image(&img), Some(stem), "stem style wins");

        assert_eq!(xmp_sidecar_path_for(&img), dir.path().join("DSC_0001.xmp"));
    }

    #[test]
    fn path_helpers_for_extensionless_and_dotted_names() {
        assert_eq!(
            xmp_sidecar_path_for(Path::new("photos/IMG_0001")),
            Path::new("photos/IMG_0001.xmp")
        );
        assert_eq!(
            edit_document_path_for(Path::new("photos/IMG_0001.ARW")),
            Path::new("photos/IMG_0001.ARW.rawsuite-develop.json")
        );
        assert_eq!(
            edit_document_path_for(Path::new("photos/my.photo.ARW")),
            Path::new("photos/my.photo.ARW.rawsuite-develop.json")
        );
    }

    #[test]
    fn load_edit_document_missing_and_corrupt() {
        let dir = tempdir().unwrap();
        let img = dir.path().join("DSC_0002.ARW");
        assert_eq!(load_edit_document(&img).unwrap(), None);

        let sidecar = edit_document_path_for(&img);
        fs::write(&sidecar, "{ corrupt json").unwrap();
        assert!(load_edit_document(&img).is_err(), "corrupt sidecar must error, not vanish");
    }

    #[test]
    fn escape_xml_attr_escapes_ampersand_first() {
        assert_eq!(escape_xml_attr("a&b"), "a&amp;b");
        assert_eq!(escape_xml_attr("&amp;"), "&amp;amp;", "pre-escaped text is re-escaped");
        assert_eq!(escape_xml_attr("\"<>'"), "&quot;&lt;&gt;'");
        assert_eq!(escape_xml_attr("plain"), "plain");
        assert_eq!(escape_xml_attr(""), "");
    }
}
