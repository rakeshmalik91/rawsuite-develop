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
    /// Index of the currently active state inside `states`.
    current: usize,
    /// When `Some(group_name)`, we are inside a coalescing drag and pushes
    /// overwrite the head rather than appending.
    coalescing_group: Option<String>,
}

impl HistoryStack {
    /// Create a new history seeded with the initial document state.
    pub fn new(initial: EditDocument) -> Self {
        Self {
            states: vec![initial],
            current: 0,
            coalescing_group: None,
        }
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

    // ── Mutations ────────────────────────────────────────────────────

    /// Push a new document state.
    ///
    /// * If a coalescing group is active the head state is *replaced* instead of a
    ///   new entry being appended.
    /// * Any redo-future beyond `current` is truncated (standard undo semantics).
    pub fn push_state(&mut self, state: EditDocument) {
        if self.coalescing_group.is_some() {
            // Replace the current (head) state — the entire drag is one step.
            self.states[self.current] = state;
        } else {
            // Truncate any redo-future.
            self.states.truncate(self.current + 1);
            self.states.push(state);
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
        // Clone the current state as the initial coalescing entry.
        let snap = self.states[self.current].clone();
        self.states.push(snap);
        self.current += 1;
        self.coalescing_group = Some(group.into());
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
}
