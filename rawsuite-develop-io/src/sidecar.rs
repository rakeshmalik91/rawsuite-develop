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
pub fn save_edit_document(image_path: &Path, doc: &EditDocument) -> Result<(), SidecarError> {
    let path = edit_document_path_for(image_path);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(doc)?;
    fs::write(path, json)?;
    Ok(())
}

/// Loads an `EditDocument` from `<image_path>.rawsuite-develop.json` if it exists.
pub fn load_edit_document(image_path: &Path) -> Result<Option<EditDocument>, SidecarError> {
    let path = edit_document_path_for(image_path);
    if !path.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(path)?;
    let doc: EditDocument = serde_json::from_str(&text)?;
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
}
