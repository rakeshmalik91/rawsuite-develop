use std::path::PathBuf;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::params::{
    ColorLabel, CropParams, DevelopParams, EditLayer, EditLayerKind, MaskLayer, PickFlag,
    ToneMapperChoice, combine_develop_params,
};

/// Fingerprint of the source image file (name + size + partial content hash).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceId {
    pub filename: String,
    pub file_size: u64,
    pub partial_hash: [u8; 16],
}

/// A named snapshot (virtual preset) capturing develop + crop + tone-mapper state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub name: String,
    pub created_at: DateTime<Utc>,
    pub develop: DevelopParams,
    pub crop: CropParams,
    pub tone_mapper: ToneMapperChoice,
}

/// A persisted undo/redo history entry for an `EditDocument`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub label: String,
    pub develop: DevelopParams,
    pub crop: CropParams,
    pub tone_mapper: ToneMapperChoice,
}

/// Export state of an `EditDocument` relative to its latest edit timestamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportStatus {
    NeverExported,
    ExportedUpToDate,
    NeedsReexport,
}

/// The top-level non-destructive edit document for a single source image.
///
/// This is the sidecar state that is serialized to disk (JSON / MessagePack).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditDocument {
    pub schema_version: u32,
    pub source_fingerprint: SourceId,
    pub source_path: PathBuf,
    pub created_at: DateTime<Utc>,
    pub modified_at: DateTime<Utc>,
    #[serde(default)]
    pub last_exported_at: Option<DateTime<Utc>>,
    /// Star rating 0..=5.
    pub rating: u8,
    pub pick_flag: PickFlag,
    pub color_label: Option<ColorLabel>,
    pub develop: DevelopParams,
    pub crop: CropParams,
    pub tone_mapper: ToneMapperChoice,
    pub masks: Vec<MaskLayer>,
    #[serde(default)]
    pub layers: Vec<EditLayer>,
    pub snapshots: Vec<Snapshot>,
    pub virtual_copy_id: Option<u32>,
    #[serde(default)]
    pub edit_history: Vec<HistoryEntry>,
    #[serde(default)]
    pub edit_history_index: usize,
}

impl EditDocument {
    /// Create a minimal default document for a given source.
    pub fn new(source_path: PathBuf, source_fingerprint: SourceId) -> Self {
        let now = Utc::now();
        Self {
            schema_version: 1,
            source_fingerprint,
            source_path,
            created_at: now,
            modified_at: now,
            last_exported_at: None,
            rating: 0,
            pick_flag: PickFlag::default(),
            color_label: None,
            develop: DevelopParams::default(),
            crop: CropParams::default(),
            tone_mapper: ToneMapperChoice::default(),
            masks: Vec::new(),
            layers: vec![EditLayer {
                id: 1,
                label: "Base Develop".to_string(),
                enabled: true,
                mask_ids: Vec::new(),
                mask_opacities: std::collections::HashMap::new(),
                kind: EditLayerKind::Develop(DevelopParams::default()),
            }],
            snapshots: Vec::new(),
            virtual_copy_id: None,
            edit_history: Vec::new(),
            edit_history_index: 0,
        }
    }

    /// Ensures `layers` is populated for legacy documents that predate edit layers.
    pub fn ensure_layers(&mut self) {
        if !self.layers.is_empty() {
            return;
        }
        let mut next_id = 1_u64;
        if self.develop.ai_denoise.enabled {
            let mut ai = self.develop.ai_denoise.clone();
            let mask_ids = ai.effective_mask_ids();
            ai.mask_ids = mask_ids.clone();
            self.layers.push(EditLayer {
                id: next_id,
                label: "AI Denoise".to_string(),
                enabled: true,
                mask_ids,
                mask_opacities: ai.mask_opacities.clone(),
                kind: EditLayerKind::AiDenoise(ai),
            });
            next_id += 1;
        }
        if self.develop.ai_sharpen.enabled {
            let mut ai = self.develop.ai_sharpen.clone();
            let mask_ids = ai.effective_mask_ids();
            ai.mask_ids = mask_ids.clone();
            self.layers.push(EditLayer {
                id: next_id,
                label: "AI Sharpen".to_string(),
                enabled: true,
                mask_ids,
                mask_opacities: ai.mask_opacities.clone(),
                kind: EditLayerKind::AiSharpen(ai),
            });
            next_id += 1;
        }
        self.layers.push(EditLayer {
            id: next_id,
            label: "Base Develop".to_string(),
            enabled: true,
            mask_ids: Vec::new(),
            mask_opacities: std::collections::HashMap::new(),
            kind: EditLayerKind::Develop(self.develop.clone()),
        });
        next_id += 1;
        let default_dev = DevelopParams::default();
        for mask in &self.masks {
            if mask.local_adjustments_enabled && mask.develop_override != default_dev {
                self.layers.push(EditLayer {
                    id: next_id,
                    label: format!("Develop ({})", mask.label),
                    enabled: true,
                    mask_ids: vec![mask.id],
                    mask_opacities: std::collections::HashMap::new(),
                    kind: EditLayerKind::Develop(mask.develop_override.clone()),
                });
                next_id += 1;
            }
        }
    }

    /// Combines all enabled whole-image `Develop` layers into a base `DevelopParams`.
    pub fn effective_base_develop(&self) -> DevelopParams {
        if self.layers.is_empty() {
            return self.develop.clone();
        }
        let mut acc = DevelopParams::default();
        let mut has_base = false;
        for layer in &self.layers {
            if !layer.enabled || !layer.mask_ids.is_empty() {
                continue;
            }
            if let EditLayerKind::Develop(params) = &layer.kind {
                if !has_base {
                    acc = params.clone();
                    has_base = true;
                } else {
                    acc = combine_develop_params(&acc, params);
                }
            }
        }
        acc
    }

    /// Returns whether this document has never been exported, is up to date, or was edited since export.
    pub fn export_status(&self) -> ExportStatus {
        match self.last_exported_at {
            None => ExportStatus::NeverExported,
            Some(exp) if exp >= self.modified_at => ExportStatus::ExportedUpToDate,
            Some(_) => ExportStatus::NeedsReexport,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_document() -> EditDocument {
        EditDocument::new(
            PathBuf::from("/photos/DSC_0001.NEF"),
            SourceId {
                filename: "DSC_0001.NEF".into(),
                file_size: 25_000_000,
                partial_hash: [0xAA; 16],
            },
        )
    }

    #[test]
    fn serde_roundtrip_preserves_develop_and_transform_parameters() {
        let mut doc = sample_document();
        doc.develop = DevelopParams {
            exposure: -0.6,
            shadows: 42.0,
            blacks: 31.0,
            texture: 24.0,
            structure: -18.0,
            grain: 12.0,
            vignette: -30.0,
            ..DevelopParams::default()
        };
        doc.crop = CropParams {
            region: Some(crate::params::CropRegion {
                x: 0.1,
                y: 0.15,
                width: 0.7,
                height: 0.65,
            }),
            scale_x: 1.4,
            scale_y: 0.9,
            shear_x: 0.12,
            shear_y: -0.08,
            ..CropParams::default()
        };
        let json = serde_json::to_string_pretty(&doc).expect("serialize");
        let restored: EditDocument = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(doc, restored);
    }

    #[test]
    fn export_status_tracks_export_edit_and_clear_lifecycle() {
        let mut doc = sample_document();
        assert_eq!(doc.export_status(), ExportStatus::NeverExported);

        doc.last_exported_at = Some(doc.modified_at);
        assert_eq!(doc.export_status(), ExportStatus::ExportedUpToDate);

        doc.modified_at += chrono::Duration::seconds(1);
        assert_eq!(doc.export_status(), ExportStatus::NeedsReexport);

        doc.last_exported_at = None;
        assert_eq!(doc.export_status(), ExportStatus::NeverExported);
    }
}
