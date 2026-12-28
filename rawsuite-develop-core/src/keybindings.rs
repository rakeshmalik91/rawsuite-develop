//! Customizable multi-binding keyboard shortcuts for RawSuite: Develop.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// A single key combination (key name + modifier flags).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KeyBinding {
    /// Canonical key identifier (e.g. `"ArrowRight"`, `"E"`, `"Slash"`, `"F11"`).
    pub key: String,
    #[serde(default)]
    pub ctrl: bool,
    #[serde(default)]
    pub shift: bool,
    #[serde(default)]
    pub alt: bool,
}

impl KeyBinding {
    pub fn new(key: impl Into<String>, ctrl: bool, shift: bool, alt: bool) -> Self {
        Self {
            key: key.into(),
            ctrl,
            shift,
            alt,
        }
    }

    pub fn simple(key: impl Into<String>) -> Self {
        Self::new(key, false, false, false)
    }

    pub fn ctrl(key: impl Into<String>) -> Self {
        Self::new(key, true, false, false)
    }

    pub fn ctrl_shift(key: impl Into<String>) -> Self {
        Self::new(key, true, true, false)
    }

    pub fn shift(key: impl Into<String>) -> Self {
        Self::new(key, false, true, false)
    }

    /// Formats this binding for tooltips, menus, and the Help modal.
    pub fn display(&self) -> String {
        let mut parts = Vec::new();
        if self.ctrl {
            parts.push("Ctrl");
        }
        if self.shift {
            parts.push("Shift");
        }
        if self.alt {
            parts.push("Alt");
        }
        let key_label = match self.key.as_str() {
            "ArrowLeft" => "←",
            "ArrowRight" => "→",
            "ArrowUp" => "↑",
            "ArrowDown" => "↓",
            "Backslash" => "\\",
            "Slash" => "/",
            "Escape" => "Esc",
            "Delete" => "Delete",
            "Backspace" => "Backspace",
            "Enter" => "Enter",
            "Space" => "Space",
            "Tab" => "Tab",
            "Comma" => ",",
            "Period" => ".",
            "Minus" => "-",
            "Equals" => "=",
            other => other,
        };
        parts.push(key_label);
        parts.join("+")
    }
}

/// Every customizable shortcut action in RawSuite: Develop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShortcutAction {
    PrevImage,
    NextImage,
    PrevImageExtend,
    NextImageExtend,
    SelectAll,
    RefreshFolder,
    ToggleFullscreen,
    ToggleCrop,
    ToggleClipping,
    ToggleFocusPeaking,
    ToggleFocusPoint,
    ToggleCompare,
    ToggleZoom,
    Undo,
    Redo,
    CopyFile,
    PasteFile,
    Export,
    TrashFile,
    ToggleFilmstrip,
    ToggleFolders,
    ToggleInspector,
    ToggleTabs,
    ToggleHelp,
}

impl ShortcutAction {
    pub const ALL: &'static [ShortcutAction] = &[
        Self::PrevImage,
        Self::NextImage,
        Self::PrevImageExtend,
        Self::NextImageExtend,
        Self::SelectAll,
        Self::RefreshFolder,
        Self::ToggleFullscreen,
        Self::ToggleCrop,
        Self::ToggleClipping,
        Self::ToggleFocusPeaking,
        Self::ToggleFocusPoint,
        Self::ToggleCompare,
        Self::ToggleZoom,
        Self::Undo,
        Self::Redo,
        Self::CopyFile,
        Self::PasteFile,
        Self::Export,
        Self::TrashFile,
        Self::ToggleFilmstrip,
        Self::ToggleFolders,
        Self::ToggleInspector,
        Self::ToggleTabs,
        Self::ToggleHelp,
    ];

    pub fn category(self) -> &'static str {
        match self {
            Self::PrevImage
            | Self::NextImage
            | Self::PrevImageExtend
            | Self::NextImageExtend
            | Self::SelectAll
            | Self::RefreshFolder => "Navigation",
            Self::ToggleFullscreen
            | Self::ToggleCompare
            | Self::ToggleZoom
            | Self::ToggleClipping
            | Self::ToggleFocusPeaking
            | Self::ToggleFocusPoint => "View & Overlays",
            Self::ToggleCrop | Self::Undo | Self::Redo => "Editing",
            Self::CopyFile | Self::PasteFile | Self::Export | Self::TrashFile => "Files & Export",
            Self::ToggleFilmstrip
            | Self::ToggleFolders
            | Self::ToggleInspector
            | Self::ToggleTabs
            | Self::ToggleHelp => "Panels & Help",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::PrevImage => "Previous image",
            Self::NextImage => "Next image",
            Self::PrevImageExtend => "Previous image (extend selection)",
            Self::NextImageExtend => "Next image (extend selection)",
            Self::SelectAll => "Select all visible images",
            Self::RefreshFolder => "Refresh folder & thumbnails",
            Self::ToggleFullscreen => "Toggle fullscreen",
            Self::ToggleCrop => "Toggle crop & transform mode",
            Self::ToggleClipping => "Toggle clipping warning",
            Self::ToggleFocusPeaking => "Toggle focus peaking",
            Self::ToggleFocusPoint => "Toggle focus point overlay",
            Self::ToggleCompare => "Toggle split compare",
            Self::ToggleZoom => "Toggle Fit / 100% zoom",
            Self::Undo => "Undo",
            Self::Redo => "Redo",
            Self::CopyFile => "Copy active file",
            Self::PasteFile => "Paste file into folder",
            Self::Export => "Open Export modal",
            Self::TrashFile => "Move active file to Trash",
            Self::ToggleFilmstrip => "Toggle Filmstrip (fullscreen)",
            Self::ToggleFolders => "Toggle Folders panel (fullscreen)",
            Self::ToggleInspector => "Toggle Develop panel (fullscreen)",
            Self::ToggleTabs => "Toggle Workspaces panel (fullscreen)",
            Self::ToggleHelp => "Toggle Help & Shortcuts modal",
        }
    }

    pub fn default_bindings(self) -> Vec<KeyBinding> {
        match self {
            Self::PrevImage => vec![KeyBinding::simple("ArrowLeft")],
            Self::NextImage => vec![KeyBinding::simple("ArrowRight")],
            Self::PrevImageExtend => vec![KeyBinding::shift("ArrowLeft")],
            Self::NextImageExtend => vec![KeyBinding::shift("ArrowRight")],
            Self::SelectAll => vec![KeyBinding::ctrl("A")],
            Self::RefreshFolder => vec![KeyBinding::simple("F5")],
            Self::ToggleFullscreen => vec![KeyBinding::simple("F"), KeyBinding::simple("F11")],
            Self::ToggleCrop => vec![KeyBinding::simple("C")],
            Self::ToggleClipping => vec![KeyBinding::simple("J")],
            Self::ToggleFocusPeaking => vec![KeyBinding::simple("K")],
            Self::ToggleFocusPoint => vec![],
            Self::ToggleCompare => vec![KeyBinding::simple("Backslash")],
            Self::ToggleZoom => vec![KeyBinding::simple("Z")],
            Self::Undo => vec![KeyBinding::ctrl("Z")],
            Self::Redo => vec![KeyBinding::ctrl("Y"), KeyBinding::ctrl("R")],
            Self::CopyFile => vec![KeyBinding::ctrl("C")],
            Self::PasteFile => vec![KeyBinding::ctrl("V")],
            Self::Export => vec![KeyBinding::ctrl_shift("E")],
            Self::TrashFile => vec![KeyBinding::simple("Delete")],
            Self::ToggleFilmstrip => vec![KeyBinding::shift("F")],
            Self::ToggleFolders => vec![KeyBinding::simple("O")],
            Self::ToggleInspector => vec![KeyBinding::simple("I")],
            Self::ToggleTabs => vec![KeyBinding::simple("W")],
            Self::ToggleHelp => vec![KeyBinding::simple("F1"), KeyBinding::shift("Slash")],
        }
    }
}

/// Persisted shortcut override map (only customized actions need to be stored;
/// missing entries automatically fall back to [`ShortcutAction::default_bindings`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ShortcutMap {
    overrides: BTreeMap<ShortcutAction, Vec<KeyBinding>>,
}

impl ShortcutMap {
    pub fn bindings(&self, action: ShortcutAction) -> Vec<KeyBinding> {
        self.overrides
            .get(&action)
            .cloned()
            .unwrap_or_else(|| action.default_bindings())
    }

    pub fn is_customized(&self, action: ShortcutAction) -> bool {
        self.overrides
            .get(&action)
            .is_some_and(|b| b != &action.default_bindings())
    }

    pub fn add_binding(&mut self, action: ShortcutAction, binding: KeyBinding) -> bool {
        let mut list = self.bindings(action);
        if list.contains(&binding) {
            return false;
        }
        list.push(binding);
        self.set_bindings(action, list);
        true
    }

    pub fn remove_binding(&mut self, action: ShortcutAction, index: usize) {
        let mut list = self.bindings(action);
        if index < list.len() {
            list.remove(index);
            self.set_bindings(action, list);
        }
    }

    pub fn set_bindings(&mut self, action: ShortcutAction, bindings: Vec<KeyBinding>) {
        if bindings == action.default_bindings() {
            self.overrides.remove(&action);
        } else {
            self.overrides.insert(action, bindings);
        }
    }

    pub fn reset_action(&mut self, action: ShortcutAction) {
        self.overrides.remove(&action);
    }

    pub fn reset_all(&mut self) {
        self.overrides.clear();
    }

    /// Formats all bindings for `action` joined by `" / "`, or `"Unbound"`.
    pub fn display_list(&self, action: ShortcutAction) -> String {
        let list = self.bindings(action);
        if list.is_empty() {
            "Unbound".to_string()
        } else {
            list.iter()
                .map(KeyBinding::display)
                .collect::<Vec<_>>()
                .join(" / ")
        }
    }

    /// Formats a tooltip as `"<base> [<shortcuts>]"` (or `<base>` if unbound).
    pub fn tooltip(&self, base: &str, action: ShortcutAction) -> String {
        let list = self.bindings(action);
        if list.is_empty() {
            base.to_string()
        } else {
            let keys = list
                .iter()
                .map(KeyBinding::display)
                .collect::<Vec<_>>()
                .join(" / ");
            format!("{base} [{keys}]")
        }
    }

    /// Returns any other actions that also contain `binding`.
    pub fn conflicts(&self, action: ShortcutAction, binding: &KeyBinding) -> Vec<ShortcutAction> {
        ShortcutAction::ALL
            .iter()
            .copied()
            .filter(|&other| other != action && self.bindings(other).contains(binding))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortcut_map_supports_multiple_bindings_and_reset() {
        let mut map = ShortcutMap::default();
        assert_eq!(map.bindings(ShortcutAction::ToggleCrop).len(), 1);
        assert!(map.add_binding(ShortcutAction::ToggleCrop, KeyBinding::simple("K")));
        assert!(!map.add_binding(ShortcutAction::ToggleCrop, KeyBinding::simple("K")));
        assert_eq!(map.display_list(ShortcutAction::ToggleCrop), "C / K");
        assert!(map.is_customized(ShortcutAction::ToggleCrop));
        assert!(
            map.conflicts(ShortcutAction::ToggleCrop, &KeyBinding::simple("K"))
                .contains(&ShortcutAction::ToggleFocusPeaking)
        );
        map.remove_binding(ShortcutAction::ToggleCrop, 0);
        assert_eq!(map.display_list(ShortcutAction::ToggleCrop), "K");
        map.reset_action(ShortcutAction::ToggleCrop);
        assert!(!map.is_customized(ShortcutAction::ToggleCrop));
        assert_eq!(map.display_list(ShortcutAction::ToggleCrop), "C");
    }

    #[test]
    fn shortcut_map_serde_roundtrip() {
        let mut map = ShortcutMap::default();
        map.add_binding(ShortcutAction::NextImage, KeyBinding::simple("Space"));
        let json = serde_json::to_string(&map).unwrap();
        let back: ShortcutMap = serde_json::from_str(&json).unwrap();
        assert_eq!(back, map);
        assert_eq!(back.display_list(ShortcutAction::NextImage), "→ / Space");
    }
}
