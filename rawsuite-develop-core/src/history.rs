use crate::document::EditDocument;

/// In-memory undo / redo stack with coalescing support for continuous slider drags.
///
/// The stack stores full snapshots of `EditDocument`.  When a coalescing group is
/// active (between `begin_coalesce` and `end_coalesce`), successive pushes replace
/// the head instead of appending, so that an entire slider drag collapses into a
/// single undo step.
#[derive(Debug, Clone)]
pub struct HistoryStack {
    /// All recorded states.  `states[current]` is the live state.
    states: Vec<EditDocument>,
    /// Human-readable operation labels matching `states`.
    labels: Vec<String>,
    /// Index of the currently active state inside `states`.
    current: usize,
    /// When `Some(group_name)`, we are inside a coalescing drag and pushes
    /// overwrite the head rather than appending.
    coalescing_group: Option<String>,
}

fn describe_edit_delta(prev: &EditDocument, next: &EditDocument) -> String {
    let mut changes: Vec<String> = Vec::new();
    let d0 = &prev.develop;
    let d1 = &next.develop;
    if (d0.white_balance.temperature - d1.white_balance.temperature).abs() > 1e-3 {
        changes.push(format!("Temp: {:.0} K", d1.white_balance.temperature));
    }
    if (d0.white_balance.tint - d1.white_balance.tint).abs() > 1e-3 {
        changes.push(format!("Tint: {:+.0}", d1.white_balance.tint));
    }
    if (d0.exposure - d1.exposure).abs() > 1e-4 {
        changes.push(format!("Exposure: {:+.2} EV", d1.exposure));
    }
    if (d0.contrast - d1.contrast).abs() > 1e-3 {
        changes.push(format!("Contrast: {:+.0}", d1.contrast));
    }
    if (d0.highlights - d1.highlights).abs() > 1e-3 {
        changes.push(format!("Highlights: {:+.0}", d1.highlights));
    }
    if (d0.shadows - d1.shadows).abs() > 1e-3 {
        changes.push(format!("Shadows: {:+.0}", d1.shadows));
    }
    if (d0.whites - d1.whites).abs() > 1e-3 {
        changes.push(format!("Whites: {:+.0}", d1.whites));
    }
    if (d0.blacks - d1.blacks).abs() > 1e-3 {
        changes.push(format!("Blacks: {:+.0}", d1.blacks));
    }
    if (d0.saturation - d1.saturation).abs() > 1e-3 {
        changes.push(format!("Saturation: {:+.0}", d1.saturation));
    }
    if (d0.vibrance - d1.vibrance).abs() > 1e-3 {
        changes.push(format!("Vibrance: {:+.0}", d1.vibrance));
    }
    if (d0.clarity - d1.clarity).abs() > 1e-3 {
        changes.push(format!("Clarity: {:+.0}", d1.clarity));
    }
    if (d0.dehaze - d1.dehaze).abs() > 1e-3 {
        changes.push(format!("Dehaze: {:+.0}", d1.dehaze));
    }
    if (d0.sharpen - d1.sharpen).abs() > 1e-3 {
        changes.push(format!("Sharpen: {:.0}", d1.sharpen));
    }
    if (d0.denoise - d1.denoise).abs() > 1e-3 {
        changes.push(format!("Denoise: {:.0}", d1.denoise));
    }
    if (d0.blur - d1.blur).abs() > 1e-3 {
        changes.push(format!("Blur: {:.0}", d1.blur));
    }
    if d0.ai_denoise.enabled != d1.ai_denoise.enabled {
        changes.push(if d1.ai_denoise.enabled {
            "AI Denoise On".to_string()
        } else {
            "AI Denoise Off".to_string()
        });
    }
    if (d0.ai_denoise.strength - d1.ai_denoise.strength).abs() > 1e-3 {
        changes.push(format!(
            "AI Denoise Strength: {:.0}",
            d1.ai_denoise.strength * 100.0
        ));
    }
    if d0.ai_denoise.model_id != d1.ai_denoise.model_id {
        changes.push("AI Denoise Model".to_string());
    }
    if d0.ai_denoise.effective_mask_ids() != d1.ai_denoise.effective_mask_ids() {
        changes.push("AI Denoise Mask".to_string());
    }
    if d0.ai_sharpen.enabled != d1.ai_sharpen.enabled {
        changes.push(if d1.ai_sharpen.enabled {
            "AI Sharpen On".to_string()
        } else {
            "AI Sharpen Off".to_string()
        });
    }
    if (d0.ai_sharpen.strength - d1.ai_sharpen.strength).abs() > 1e-3 {
        changes.push(format!(
            "AI Sharpen Strength: {:.0}",
            d1.ai_sharpen.strength * 100.0
        ));
    }
    if d0.ai_sharpen.model_id != d1.ai_sharpen.model_id {
        changes.push("AI Sharpen Model".to_string());
    }
    if d0.ai_sharpen.effective_mask_ids() != d1.ai_sharpen.effective_mask_ids() {
        changes.push("AI Sharpen Mask".to_string());
    }
    if changes.is_empty() && prev.layers != next.layers {
        changes.push("Layers".to_string());
    }
    if (d0.texture - d1.texture).abs() > 1e-3 {
        changes.push(format!("Texture: {:+.0}", d1.texture));
    }
    if (d0.structure - d1.structure).abs() > 1e-3 {
        changes.push(format!("Structure: {:+.0}", d1.structure));
    }
    if (d0.grain - d1.grain).abs() > 1e-3 {
        changes.push(format!("Grain: {:.0}", d1.grain));
    }
    if (d0.color_grain - d1.color_grain).abs() > 1e-3 {
        changes.push(format!("Color Grain: {:.0}", d1.color_grain));
    }
    if (d0.vignette - d1.vignette).abs() > 1e-3 {
        changes.push(format!("Vignette: {:+.0}", d1.vignette));
    }
    if d0.tone_curve != d1.tone_curve {
        changes.push("Tone Curve".to_string());
    }
    if prev.tone_mapper != next.tone_mapper {
        changes.push(format!("Tone Mapper: {:?}", next.tone_mapper));
    }
    if (prev.crop.rotation_degrees - next.crop.rotation_degrees).abs() > 1e-3 {
        changes.push(format!("Rotate: {:.1}°", next.crop.rotation_degrees));
    } else if prev.crop != next.crop {
        changes.push("Crop".to_string());
    }
    if prev.masks != next.masks {
        changes.push("Mask".to_string());
    }

    if changes.is_empty() {
        "Edit".to_string()
    } else if changes.len() == 1 {
        changes.into_iter().next().unwrap()
    } else if *d1 == crate::params::DevelopParams::default()
        && next.crop == crate::params::CropParams::default()
    {
        "Reset All Develop".to_string()
    } else {
        format!("{} (+{})", changes[0], changes.len() - 1)
    }
}

impl HistoryStack {
    /// Create a new history seeded with the initial document state.
    pub fn new(initial: EditDocument) -> Self {
        Self {
            states: vec![initial],
            labels: vec!["Initial State".to_string()],
            current: 0,
            coalescing_group: None,
        }
    }

    /// Reconstruct a history stack from persisted states and labels.
    pub fn from_parts(states: Vec<EditDocument>, labels: Vec<String>, current: usize) -> Self {
        if states.is_empty() || states.len() != labels.len() {
            return Self::new(states.into_iter().next().unwrap_or_else(|| {
                EditDocument::new(
                    std::path::PathBuf::new(),
                    crate::document::SourceId {
                        filename: String::new(),
                        file_size: 0,
                        partial_hash: [0; 16],
                    },
                )
            }));
        }
        let current = current.min(states.len() - 1);
        Self {
            states,
            labels,
            current,
            coalescing_group: None,
        }
    }

    /// Recorded document states.
    pub fn states(&self) -> &[EditDocument] {
        &self.states
    }

    // ── Queries ──────────────────────────────────────────────────────

    pub fn can_undo(&self) -> bool {
        self.current > 0
    }

    pub fn can_redo(&self) -> bool {
        self.current + 1 < self.states.len()
    }

    /// Return a reference to the current document state.
    pub fn current_state(&self) -> &EditDocument {
        &self.states[self.current]
    }

    /// Number of states in the stack (including undone futures that haven't been pruned).
    pub fn len(&self) -> usize {
        self.states.len()
    }

    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Index of the current state.
    pub fn current_index(&self) -> usize {
        self.current
    }

    /// Operation labels corresponding to each state in the history stack.
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// Jump directly to a specific state index. Returns `true` if `index` was valid and changed.
    pub fn jump_to(&mut self, index: usize) -> bool {
        if index < self.states.len() && index != self.current {
            self.current = index;
            true
        } else {
            false
        }
    }

    // ── Mutations ────────────────────────────────────────────────────

    /// Push a new document state.
    ///
    /// * If a coalescing group is active the head state is *replaced* instead of a
    ///   new entry being appended.
    /// * Any redo-future beyond `current` is truncated (standard undo semantics).
    pub fn push_state(&mut self, state: EditDocument) {
        self.push_state_with_label(state, None);
    }

    /// Push a state with an explicit user-facing history label.
    pub fn push_state_with_label(&mut self, state: EditDocument, label: Option<&str>) {
        if self.coalescing_group.is_some() {
            // Replace the current (head) state — the entire drag is one step.
            let inferred_label = if self.current > 0 {
                describe_edit_delta(&self.states[self.current - 1], &state)
            } else {
                "Edit".to_string()
            };
            self.states[self.current] = state;
            self.labels[self.current] = label.unwrap_or(&inferred_label).to_string();
        } else {
            // Truncate any redo-future.
            self.states.truncate(self.current + 1);
            self.labels.truncate(self.current + 1);
            let inferred_label = describe_edit_delta(&self.states[self.current], &state);
            self.states.push(state);
            self.labels
                .push(label.unwrap_or(&inferred_label).to_string());
            self.current += 1;
        }
    }

    /// Step backward in history.  Returns `true` if the cursor moved.
    pub fn undo(&mut self) -> bool {
        if self.can_undo() {
            self.current -= 1;
            true
        } else {
            false
        }
    }

    /// Step forward in history.  Returns `true` if the cursor moved.
    pub fn redo(&mut self) -> bool {
        if self.can_redo() {
            self.current += 1;
            true
        } else {
            false
        }
    }

    // ── Coalescing ───────────────────────────────────────────────────

    /// Begin a coalescing group (e.g. a slider drag).  Subsequent `push_state`
    /// calls will *replace* the head rather than appending.
    ///
    /// A new undo-entry is created immediately so that `end_coalesce` can close
    /// the group without special-casing an empty drag.
    pub fn begin_coalesce(&mut self, group: impl Into<String>) {
        // Truncate redo future so the coalesced entry sits at the tip.
        self.states.truncate(self.current + 1);
        self.labels.truncate(self.current + 1);
        // Clone the current state as the initial coalescing entry.
        let snap = self.states[self.current].clone();
        self.states.push(snap);
        self.labels.push(group.into());
        self.current += 1;
        self.coalescing_group = Some(self.labels[self.current].clone());
    }

    /// End the coalescing group.  The accumulated changes are now a single undo step.
    pub fn end_coalesce(&mut self) {
        self.coalescing_group = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{EditDocument, SourceId};
    use std::path::PathBuf;

    fn make_doc(exposure: f32) -> EditDocument {
        let mut doc = EditDocument::new(
            PathBuf::from("/photos/test.nef"),
            SourceId {
                filename: "test.nef".into(),
                file_size: 100,
                partial_hash: [0; 16],
            },
        );
        doc.develop.exposure = exposure;
        doc
    }

    #[test]
    fn push_undo_redo() {
        let mut h = HistoryStack::new(make_doc(0.0));
        assert!(!h.can_undo());
        assert!(!h.can_redo());

        h.push_state(make_doc(1.0));
        h.push_state(make_doc(2.0));
        assert_eq!(h.current_state().develop.exposure, 2.0);
        assert!(h.can_undo());

        h.undo();
        assert_eq!(h.current_state().develop.exposure, 1.0);
        assert!(h.can_redo());

        h.redo();
        assert_eq!(h.current_state().develop.exposure, 2.0);
    }

    #[test]
    fn explicit_reset_label_is_preserved() {
        let mut h = HistoryStack::new(make_doc(1.0));
        h.push_state_with_label(make_doc(0.0), Some("Reset Crop"));
        assert_eq!(h.labels().last().map(String::as_str), Some("Reset Crop"));
    }

    #[test]
    fn coalescing_collapses_to_one_undo_step() {
        let mut h = HistoryStack::new(make_doc(0.0));

        // Begin a slider drag.
        h.begin_coalesce("exposure");

        // Simulate 5 intermediate states during the drag.
        for i in 1..=5 {
            h.push_state(make_doc(i as f32));
        }

        h.end_coalesce();

        // The final value should be from the last push.
        assert_eq!(h.current_state().develop.exposure, 5.0);

        // A single undo should jump back to the state before the drag started.
        assert!(h.can_undo());
        h.undo();
        assert_eq!(h.current_state().develop.exposure, 0.0);

        // And redo brings back the coalesced result.
        h.redo();
        assert_eq!(h.current_state().develop.exposure, 5.0);
    }

    #[test]
    fn delta_labels_cover_color_grain_and_ai_sharpen_and_jump_to_initial() {
        let mut h = HistoryStack::new(make_doc(0.0));

        let mut s1 = make_doc(0.0);
        s1.develop.color_grain = 35.0;
        h.push_state(s1.clone());
        assert_eq!(h.labels().last().map(String::as_str), Some("Color Grain: 35"));

        let mut s2 = s1;
        s2.develop.ai_sharpen.enabled = true;
        h.push_state(s2);
        assert_eq!(h.labels().last().map(String::as_str), Some("AI Sharpen On"));

        assert!(h.jump_to(0));
        assert_eq!(h.current_index(), 0);
        assert_eq!(h.current_state().develop.color_grain, 0.0);
        assert!(!h.current_state().develop.ai_sharpen.enabled);
    }

    fn label_after(mutate: impl FnOnce(&mut EditDocument)) -> String {
        let mut next = make_doc(0.0);
        mutate(&mut next);
        let mut h = HistoryStack::new(make_doc(0.0));
        h.push_state(next);
        h.labels().last().expect("label").clone()
    }

    #[test]
    fn undo_and_redo_report_no_movement_at_the_ends() {
        let mut h = HistoryStack::new(make_doc(0.0));
        assert_eq!(h.labels(), &["Initial State"]);
        assert!(!h.undo());
        assert!(!h.redo());
        assert_eq!(h.current_index(), 0);

        h.push_state(make_doc(1.0));
        assert!(!h.redo(), "already at the newest state");
        assert!(h.undo());
        assert!(!h.undo(), "already at the oldest state");
        assert_eq!(h.current_index(), 0);
        assert!(h.redo());
        assert_eq!(h.current_index(), 1);
    }

    #[test]
    fn push_after_undo_truncates_the_redo_future() {
        let mut h = HistoryStack::new(make_doc(0.0));
        h.push_state(make_doc(1.0));
        h.push_state(make_doc(2.0));
        assert_eq!(h.len(), 3);

        assert!(h.undo());
        let mut divergent = make_doc(0.0);
        divergent.develop.contrast = 10.0;
        h.push_state(divergent);

        assert_eq!(h.len(), 3, "the +2 EV future must be discarded");
        assert_eq!(h.states().len(), h.labels().len());
        assert!(!h.can_redo());
        assert!(!h.redo());
        assert_eq!(h.current_state().develop.contrast, 10.0);
        assert_eq!(h.current_state().develop.exposure, 0.0);
    }

    #[test]
    fn jump_to_rejects_out_of_range_and_current_indices() {
        let mut h = HistoryStack::new(make_doc(0.0));
        h.push_state(make_doc(1.0));

        assert!(!h.jump_to(1), "jumping to the current index is a no-op");
        assert!(!h.jump_to(99), "out-of-range jump must fail");
        assert_eq!(h.current_index(), 1);

        assert!(h.jump_to(0));
        assert!(!h.jump_to(0));
        assert_eq!(h.current_index(), 0);
    }

    #[test]
    fn from_parts_seeds_degenerate_inputs_and_clamps_current() {
        // Empty parts seed a single default document.
        let seeded = HistoryStack::from_parts(Vec::new(), Vec::new(), 0);
        assert_eq!(seeded.len(), 1);
        assert_eq!(seeded.labels(), &["Initial State"]);
        assert_eq!(seeded.current_index(), 0);
        assert!(seeded.current_state().source_path.as_os_str().is_empty());

        // Label/state length mismatch reseeds from the first state alone.
        let mismatched = HistoryStack::from_parts(
            vec![make_doc(3.0)],
            vec!["stale".to_string(), "extra".to_string()],
            0,
        );
        assert_eq!(mismatched.len(), 1);
        assert_eq!(mismatched.labels(), &["Initial State"]);
        assert_eq!(mismatched.current_state().develop.exposure, 3.0);

        // Current beyond the end clamps to the newest state.
        let clamped = HistoryStack::from_parts(
            vec![make_doc(0.0), make_doc(1.0)],
            vec!["Initial State".to_string(), "Exposure: +1.00 EV".to_string()],
            42,
        );
        assert_eq!(clamped.current_index(), 1);
        assert_eq!(clamped.current_state().develop.exposure, 1.0);

        // Matching parts round-trip untouched.
        let exact = HistoryStack::from_parts(
            vec![make_doc(0.0)],
            vec!["Custom Label".to_string()],
            0,
        );
        assert_eq!(exact.labels(), &["Custom Label"]);
        assert!(!exact.is_empty());
    }

    #[test]
    fn coalesce_truncates_redo_and_empty_drag_still_pushes() {
        let mut h = HistoryStack::new(make_doc(0.0));
        h.push_state(make_doc(1.0));
        assert!(h.undo());

        h.begin_coalesce("Exposure");
        assert_eq!(h.len(), 2, "drag entry appended at the tip");
        assert!(!h.can_redo(), "redo future gone once a drag starts");

        // Ending without pushes keeps the entry: undo returns to the same
        // pre-drag values from an identical duplicated state.
        h.end_coalesce();
        assert_eq!(h.len(), 2);
        assert_eq!(h.labels()[1], "Exposure");
        assert!(h.undo());
        assert_eq!(h.current_state().develop.exposure, 0.0);
        assert!(h.redo());
        assert_eq!(h.current_state().develop.exposure, 0.0);
    }

    #[test]
    fn end_coalesce_without_begin_is_a_no_op() {
        let mut h = HistoryStack::new(make_doc(0.0));
        h.end_coalesce();
        assert_eq!(h.len(), 1);

        h.push_state(make_doc(2.0));
        assert_eq!(h.len(), 2, "push after a stray end appends normally");
        assert_eq!(h.current_index(), 1);
    }

    #[test]
    fn describe_edit_delta_labels_develop_fields() {
        assert_eq!(
            label_after(|d| d.develop.white_balance.temperature = 6500.0),
            "Temp: 6500 K"
        );
        assert_eq!(
            label_after(|d| d.develop.white_balance.tint = 12.0),
            "Tint: +12"
        );
        assert_eq!(
            label_after(|d| d.develop.white_balance.tint = -7.0),
            "Tint: -7"
        );
        assert_eq!(label_after(|d| d.develop.exposure = -0.5), "Exposure: -0.50 EV");
        assert_eq!(label_after(|d| d.develop.contrast = -20.0), "Contrast: -20");
        assert_eq!(label_after(|d| d.develop.highlights = 40.0), "Highlights: +40");
        assert_eq!(label_after(|d| d.develop.shadows = -40.0), "Shadows: -40");
        assert_eq!(label_after(|d| d.develop.whites = 25.0), "Whites: +25");
        assert_eq!(label_after(|d| d.develop.blacks = -25.0), "Blacks: -25");
        assert_eq!(label_after(|d| d.develop.saturation = 30.0), "Saturation: +30");
        assert_eq!(label_after(|d| d.develop.vibrance = -10.0), "Vibrance: -10");
        assert_eq!(label_after(|d| d.develop.clarity = 15.0), "Clarity: +15");
        assert_eq!(label_after(|d| d.develop.dehaze = 15.0), "Dehaze: +15");
        assert_eq!(label_after(|d| d.develop.sharpen = 60.0), "Sharpen: 60");
        assert_eq!(label_after(|d| d.develop.denoise = 30.0), "Denoise: 30");
        assert_eq!(label_after(|d| d.develop.texture = 15.0), "Texture: +15");
        assert_eq!(label_after(|d| d.develop.structure = 15.0), "Structure: +15");
        assert_eq!(label_after(|d| d.develop.grain = 20.0), "Grain: 20");
        assert_eq!(label_after(|d| d.develop.vignette = -30.0), "Vignette: -30");
    }

    #[test]
    fn describe_edit_delta_labels_ai_tone_curve_mapper_crop_and_mask() {
        assert_eq!(label_after(|d| d.develop.ai_denoise.enabled = true), "AI Denoise On");
        assert_eq!(
            label_after(|d| d.develop.ai_denoise.strength = 0.65),
            "AI Denoise Strength: 65"
        );
        assert_eq!(
            label_after(|d| d.develop.ai_denoise.model_id = "other-model".to_string()),
            "AI Denoise Model"
        );
        assert_eq!(
            label_after(|d| d.develop.ai_sharpen.strength = 0.5),
            "AI Sharpen Strength: 50"
        );
        assert_eq!(
            label_after(|d| d.develop.ai_sharpen.model_id = "other-model".to_string()),
            "AI Sharpen Model"
        );
        assert_eq!(
            label_after(|d| {
                d.develop.tone_curve = vec![[0.0, 0.1], [1.0, 1.0]];
            }),
            "Tone Curve"
        );
        assert_eq!(
            label_after(|d| d.tone_mapper = crate::params::ToneMapperChoice::Sigmoid),
            "Tone Mapper: Sigmoid"
        );
        assert_eq!(
            label_after(|d| d.crop.rotation_degrees = 2.5),
            "Rotate: 2.5°"
        );
        assert_eq!(
            label_after(|d| d.crop.rotation_degrees = -1.25),
            "Rotate: -1.2°"
        );
        assert_eq!(
            label_after(|d| {
                d.crop.region = Some(crate::params::CropRegion {
                    x: 0.1,
                    y: 0.1,
                    width: 0.8,
                    height: 0.8,
                });
            }),
            "Crop"
        );
        assert_eq!(
            label_after(|d| {
                d.masks.push(crate::params::MaskLayer {
                    id: 7,
                    label: "Brush 1".to_string(),
                    kind: crate::params::MaskKind::Brush,
                    develop_override: crate::params::DevelopParams::default(),
                    local_adjustments_enabled: false,
                    enabled: true,
                    brush_strokes: vec![crate::params::BrushStroke {
                        subtract: false,
                        radius: 0.1,
                        hardness: 0.5,
                        points: vec![[0.5, 0.5]],
                    }],
                    linear_gradient: None,
                    radial_gradient: None,
                    segmentation: None,
                    segmentation_model_id: None,
                    segmentation_feather: 4.0 / 1024.0,
                    invert: false,
                    opacity: 1.0,
                });
            }),
            "Mask"
        );
    }

    #[test]
    fn describe_edit_delta_multi_change_reset_and_fallback_labels() {
        // More than one change gets a "(+N)" suffix on the first label.
        assert_eq!(
            label_after(|d| {
                d.develop.exposure = 1.0;
                d.develop.contrast = 10.0;
                d.develop.saturation = 5.0;
            }),
            "Exposure: +1.00 EV (+2)"
        );

        // Returning develop+crop to defaults from a multi-field state is a reset.
        let mut h = HistoryStack::new(make_doc(0.0));
        let mut dirty = make_doc(0.0);
        dirty.develop.exposure = 1.0;
        dirty.develop.contrast = 10.0;
        h.push_state(dirty);
        h.push_state(make_doc(0.0));
        assert_eq!(h.labels().last().map(String::as_str), Some("Reset All Develop"));

        // Sub-threshold exposure delta (epsilon 1e-4) falls back to "Edit".
        assert_eq!(label_after(|d| d.develop.exposure = 0.00005), "Edit");
        // No change at all also falls back to "Edit".
        assert_eq!(label_after(|_| {}), "Edit");
    }

    #[test]
    fn stack_invariants_hold_across_operations() {
        let mut h = HistoryStack::new(make_doc(0.0));
        assert!(!h.is_empty());
        assert_eq!(h.len(), 1);
        assert_eq!(h.states().len(), h.labels().len());

        h.push_state(make_doc(1.0));
        h.undo();
        h.redo();
        assert_eq!(h.states().len(), h.labels().len());
        assert_eq!(h.len(), 2);
        assert!(!h.is_empty());
    }
}
