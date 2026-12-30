use super::*;

#[derive(Default)]
struct DirTreeRenderState {
    open_in_active: Option<PathBuf>,
    open_in_new_tab: Option<PathBuf>,
    move_drop: Option<(PathBuf, PathBuf)>,
    paste_to_dir: Option<PathBuf>,
    expanded_this_frame: bool,
    loading_ancestor: bool,
    scrolled_to_current: bool,
}

const FOLDER_NAV_HISTORY_CAP: usize = 64;

/// Bounded per-tab Back/Forward folder navigation history.
#[derive(Clone, Debug, Default)]
pub(super) struct FolderNavHistory {
    entries: Vec<PathBuf>,
    index: usize,
}

impl FolderNavHistory {
    pub(super) fn with_initial(folder: Option<PathBuf>) -> Self {
        let mut h = Self::default();
        if let Some(p) = folder {
            h.push(p);
        }
        h
    }

    pub(super) fn push(&mut self, folder: PathBuf) {
        let norm = normalize_path_for_compare(&folder);
        if let Some(cur) = self.entries.get(self.index)
            && normalize_path_for_compare(cur) == norm
        {
            return;
        }
        if !self.entries.is_empty() {
            self.entries.truncate(self.index + 1);
        }
        self.entries.push(folder);
        if self.entries.len() > FOLDER_NAV_HISTORY_CAP {
            let excess = self.entries.len() - FOLDER_NAV_HISTORY_CAP;
            self.entries.drain(0..excess);
        }
        self.index = self.entries.len().saturating_sub(1);
    }

    pub(super) fn can_back(&self) -> bool {
        !self.entries.is_empty() && self.index > 0
    }

    pub(super) fn can_forward(&self) -> bool {
        !self.entries.is_empty() && self.index + 1 < self.entries.len()
    }

    pub(super) fn go_back(&mut self) -> Option<PathBuf> {
        if !self.can_back() {
            return None;
        }
        self.index -= 1;
        self.entries.get(self.index).cloned()
    }

    pub(super) fn go_forward(&mut self) -> Option<PathBuf> {
        if !self.can_forward() {
            return None;
        }
        self.index += 1;
        self.entries.get(self.index).cloned()
    }
}

pub(super) fn parent_folder_for(folder: Option<&Path>) -> Option<PathBuf> {
    folder?
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct DriveRoot {
    pub path: PathBuf,
    pub label: String,
}

#[cfg(any(target_os = "windows", test))]
pub(super) fn format_windows_drive_label(letter: char, volume_name: Option<&str>) -> String {
    match volume_name.map(str::trim).filter(|s| !s.is_empty()) {
        Some(name) => format!("{name} ({letter}:)"),
        None => format!("{letter}:"),
    }
}

/// Enumerates mounted drive roots without touching the underlying disks (never wakes standby HDDs).
pub(super) fn mounted_drive_roots() -> Vec<DriveRoot> {
    #[cfg(target_os = "windows")]
    {
        unsafe extern "system" {
            fn GetLogicalDrives() -> u32;
        }
        // SAFETY: GetLogicalDrives takes no pointers and returns a 26-bit mask of A:..Z:.
        let mask = unsafe { GetLogicalDrives() };
        let mut roots = Vec::new();
        for i in 2..26u32 {
            if (mask & (1 << i)) != 0 {
                let letter = (b'A' + i as u8) as char;
                roots.push(DriveRoot {
                    path: PathBuf::from(format!("{letter}:\\")),
                    label: format!("{letter}:"),
                });
            }
        }
        roots
    }
    #[cfg(target_os = "macos")]
    {
        vec![DriveRoot {
            path: PathBuf::from("/"),
            label: "Macintosh HD (/)".to_string(),
        }]
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        vec![DriveRoot {
            path: PathBuf::from("/"),
            label: "System (/)".to_string(),
        }]
    }
}

/// Queries volume/mount labels off the UI thread so sleeping external drives never freeze the UI.
fn resolve_drive_roots_with_labels() -> Vec<DriveRoot> {
    #[cfg(target_os = "windows")]
    {
        unsafe extern "system" {
            fn GetVolumeInformationW(
                lp_root_path_name: *const u16,
                lp_volume_name_buffer: *mut u16,
                n_volume_name_size: u32,
                lp_volume_serial_number: *mut u32,
                lp_maximum_component_length: *mut u32,
                lp_file_system_flags: *mut u32,
                lp_file_system_name_buffer: *mut u16,
                n_file_system_name_size: u32,
            ) -> i32;
        }
        let mut roots = mounted_drive_roots();
        for root in &mut roots {
            let Some(letter) = root.label.chars().next() else {
                continue;
            };
            let wide_root: Vec<u16> = root
                .path
                .to_string_lossy()
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();
            let mut vol_buf = [0u16; 260];
            // SAFETY: Buffers are valid, null-terminated UTF-16 slices of the specified lengths.
            let ok = unsafe {
                GetVolumeInformationW(
                    wide_root.as_ptr(),
                    vol_buf.as_mut_ptr(),
                    vol_buf.len() as u32,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                )
            };
            if ok != 0 {
                let len = vol_buf.iter().position(|&c| c == 0).unwrap_or(vol_buf.len());
                let name = String::from_utf16_lossy(&vol_buf[..len]);
                root.label = format_windows_drive_label(letter, Some(&name));
            }
        }
        roots
    }
    #[cfg(target_os = "macos")]
    {
        let mut roots = mounted_drive_roots();
        if let Ok(rd) = std::fs::read_dir("/Volumes") {
            let root_canon = std::fs::canonicalize("/").ok();
            let mut extras = Vec::new();
            for entry in rd.flatten() {
                let p = entry.path();
                if let Some(rc) = &root_canon
                    && std::fs::canonicalize(&p).ok().as_ref() == Some(rc)
                {
                    if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                        roots[0].label = format!("{name} (/)");
                    }
                    continue;
                }
                if p.is_dir()
                    && let Some(label) = p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(ToString::to_string)
                {
                    extras.push(DriveRoot { path: p, label });
                }
            }
            extras.sort_by_key(|a| a.label.to_lowercase());
            roots.extend(extras);
        }
        roots
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let mut roots = mounted_drive_roots();
        let mut seen: std::collections::HashSet<PathBuf> =
            roots.iter().map(|r| r.path.clone()).collect();
        let mut extras = Vec::new();
        for base in ["/media", "/run/media", "/mnt"] {
            if let Ok(rd) = std::fs::read_dir(base) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if !p.is_dir() {
                        continue;
                    }
                    if base != "/mnt"
                        && let Ok(sub) = std::fs::read_dir(&p)
                    {
                        for child in sub.flatten() {
                            let cp = child.path();
                            if cp.is_dir()
                                && seen.insert(cp.clone())
                                && let Some(label) = cp
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .map(ToString::to_string)
                            {
                                extras.push(DriveRoot { path: cp, label });
                            }
                        }
                    } else if seen.insert(p.clone())
                        && let Some(label) = p
                            .file_name()
                            .and_then(|n| n.to_str())
                            .map(ToString::to_string)
                    {
                        extras.push(DriveRoot { path: p, label });
                    }
                }
            }
        }
        extras.sort_by_key(|a| a.label.to_lowercase());
        roots.extend(extras);
        roots
    }
}

/// Normalizes a path for in-memory tree comparisons without hitting the filesystem.
fn normalize_path_for_compare(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    let trimmed = if cfg!(windows) {
        if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
            format!(r"\\{rest}")
        } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
            rest.to_string()
        } else {
            raw.into_owned()
        }
        .to_ascii_lowercase()
    } else {
        raw.into_owned()
    };
    PathBuf::from(trimmed)
}

fn read_dir_info_sync(dir: &Path) -> (Vec<PathBuf>, usize) {
    let mut sub = Vec::new();
    let mut photo_count = 0usize;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                if sub.len() < 200 {
                    let hidden = p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with('.') || n.starts_with('$'));
                    if !hidden {
                        sub.push(p);
                    }
                }
            } else if ft.is_file() && is_supported_image(&p) {
                photo_count += 1;
            }
        }
    }
    sub.sort();
    (sub, photo_count)
}

impl RawSuiteDevelopApp {
    fn cached_drive_roots(&mut self, ctx: &egui::Context) -> Vec<DriveRoot> {
        let need_refresh = self.cached_drive_roots_at.is_none();
        if need_refresh {
            if self.cached_drive_roots.is_empty() {
                self.cached_drive_roots = mounted_drive_roots();
            }
            self.cached_drive_roots_at = Some(Instant::now());
            if !self.drive_roots_pending {
                self.drive_roots_pending = true;
                let tx = self.drive_roots_tx.clone();
                let ctx = ctx.clone();
                std::thread::spawn(move || {
                    let roots = resolve_drive_roots_with_labels();
                    let _ = tx.send(roots);
                    ctx.request_repaint();
                });
            }
        }
        self.cached_drive_roots.clone()
    }

    fn cached_canonical_path(&mut self, path: &Path) -> PathBuf {
        if let Some(cached) = self.canon_path_cache.get(path) {
            return cached.clone();
        }
        let norm = normalize_path_for_compare(path);
        self.canon_path_cache.insert(path.to_path_buf(), norm.clone());
        norm
    }

    pub(super) fn enqueue_dir_info(&mut self, dir: &Path, ctx: &egui::Context) {
        if self.dir_tree_pending.contains(dir) {
            return;
        }
        self.dir_tree_pending.insert(dir.to_path_buf());
        let dir_owned = dir.to_path_buf();
        let tx = self.dir_tree_tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let (sub, photo_count) = read_dir_info_sync(&dir_owned);
            let _ = tx.send((dir_owned, sub, photo_count));
            ctx.request_repaint();
        });
    }

    pub(super) fn render_folder_hierarchy_tree(&mut self, ui: &mut egui::Ui) {
        let mut tree_state = DirTreeRenderState::default();
        let current_folder = self.current_folder.clone();
        let mut focus_clicked = false;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let (can_back, can_forward) = self
                .tabs
                .get(self.active_tab_idx)
                .map(|t| (t.folder_history.can_back(), t.folder_history.can_forward()))
                .unwrap_or((false, false));
            let parent_dir = parent_folder_for(current_folder.as_deref());
            if ui
                .add_enabled(
                can_back,
                egui::Button::new(self.icons.image("arrow_left", 12.0, Color32::WHITE))
                    .small(),
            )
                .on_hover_text("Back to previous folder")
                .clicked()
                && let Some(prev) = self
                    .tabs
                    .get_mut(self.active_tab_idx)
                    .and_then(|t| t.folder_history.go_back())
            {
                self.open_folder_with_history(&prev, None, false);
            }
            if ui
                .add_enabled(
                can_forward,
                egui::Button::new(self.icons.image("arrow_right", 12.0, Color32::WHITE))
                    .small(),
            )
                .on_hover_text("Forward to next folder")
                .clicked()
                && let Some(next) = self
                    .tabs
                    .get_mut(self.active_tab_idx)
                    .and_then(|t| t.folder_history.go_forward())
            {
                self.open_folder_with_history(&next, None, false);
            }
            if ui
                .add_enabled(
                parent_dir.is_some(),
                egui::Button::new(self.icons.image("arrow_up", 12.0, Color32::WHITE))
                    .small(),
            )
                .on_hover_text("Up to parent folder")
                .clicked()
                && let Some(parent) = parent_dir
            {
                self.open_folder(&parent, None);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .small_button(self.icons.image("refresh_cw", 12.0, Color32::WHITE))
                    .on_hover_text("Refresh folder tree")
                    .clicked()
                {
                    self.dir_tree_cache.clear();
                    self.dir_tree_pending.clear();
                    self.cached_drive_roots_at = None;
                }
                if current_folder.is_some()
                    && ui
                        .small_button(self.icons.image("target", 12.0, Color32::WHITE))
                        .on_hover_text("Scroll to current folder")
                        .clicked()
                {
                    focus_clicked = true;
                }
            });
        });
        if let Some(cur) = &current_folder {
            let name = cur
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| cur.to_str().unwrap_or(""));
            ui.add(
                egui::Label::new(
                    RichText::new(name)
                        .small()
                        .color(Color32::from_rgb(148, 163, 184)),
                )
                .truncate(),
            )
            .on_hover_text(cur.display().to_string());
        }
        ui.separator();
        let roots = self.cached_drive_roots(ui.ctx());
        let cur_canon = self
            .current_folder
            .clone()
            .map(|p| self.cached_canonical_path(&p));

        let tree_h = self.ui_state.folder_tree_height.clamp(100.0, 600.0);
        egui::ScrollArea::both()
            .wheel_scroll_multiplier(Vec2::new(10.0, 10.0))
            .id_salt("br_folder_tree_scroll")
            .min_scrolled_height(tree_h)
            .max_height(tree_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for root in roots {
                    self.render_dir_node(
                        ui,
                        &root.path,
                        Some(&root.label),
                        cur_canon.as_deref(),
                        0,
                        &mut tree_state,
                    );
                }
            });

        let (sep_rect, sep_resp) = ui.allocate_exact_size(
            Vec2::new(ui.available_width(), 8.0),
            Sense::click_and_drag(),
        );
        if sep_resp.hovered() || sep_resp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        }
        let line_color = if sep_resp.hovered() || sep_resp.dragged() {
            Color32::from_rgb(96, 165, 250)
        } else {
            Color32::from_rgb(60, 64, 72)
        };
        ui.painter().line_segment(
            [
                Pos2::new(sep_rect.left() + 6.0, sep_rect.center().y),
                Pos2::new(sep_rect.right() - 6.0, sep_rect.center().y),
            ],
            Stroke::new(2.0, line_color),
        );
        if sep_resp.dragged() {
            self.ui_state.folder_tree_height =
                (self.ui_state.folder_tree_height + sep_resp.drag_delta().y).clamp(100.0, 600.0);
            self.ui_state_dirty = true;
        }

        if let Some(folder) = tree_state.open_in_active {
            self.open_folder(&folder, None);
        }
        if let Some(folder) = tree_state.open_in_new_tab {
            self.open_folder_tab(&folder, None, true);
        }
        if let Some((src, dest_dir)) = tree_state.move_drop {
            self.move_file_to_folder(&src, &dest_dir);
        }
        if let Some(dest_dir) = tree_state.paste_to_dir {
            self.paste_file_to_folder(&dest_dir);
        }
        if focus_clicked {
            self.scroll_folder_tree_to_active = true;
            ui.ctx().request_repaint();
        } else if current_folder.is_none() || tree_state.scrolled_to_current {
            self.scroll_folder_tree_to_active = false;
        } else if tree_state.expanded_this_frame {
            ui.ctx().request_repaint();
        } else if !tree_state.loading_ancestor && !self.drive_roots_pending {
            self.scroll_folder_tree_to_active = false;
        }
    }

    fn render_dir_node(
        &mut self,
        ui: &mut egui::Ui,
        dir: &Path,
        label_override: Option<&str>,
        cur_canon: Option<&Path>,
        depth: usize,
        tree_state: &mut DirTreeRenderState,
    ) {
        if depth > 6 {
            return;
        }
        let dir_canon = self.cached_canonical_path(dir);
        let is_current = cur_canon == Some(dir_canon.as_path());
        let is_ancestor = cur_canon.is_some_and(|c| c.starts_with(&dir_canon) && c != dir_canon);

        let label = label_override.map(ToString::to_string).unwrap_or_else(|| {
            dir.file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| dir.to_string_lossy().to_string())
        });
        let cached = self.dir_tree_cache.get(dir).cloned();
        let (children, photo_count, is_loaded) = match cached {
            Some((children, photo_count)) => (children, photo_count, true),
            None => (Vec::new(), 0, false),
        };
        let has_children = !is_loaded || !children.is_empty();
        let effective_count = if photo_count > 0 {
            photo_count
        } else if is_current {
            self.filmstrip.len()
        } else {
            0
        };
        let display_label = if effective_count > 0 {
            format!("{label} ({effective_count})")
        } else {
            label
        };

        let id = ui.make_persistent_id(("br_dir_tree", dir));
        let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
            ui.ctx(),
            id,
            is_ancestor,
        );
        if self.scroll_folder_tree_to_active && is_ancestor && !state.is_open() {
            state.set_open(true);
            state.store(ui.ctx());
            tree_state.expanded_this_frame = true;
        }
        if !is_loaded && (state.is_open() || is_ancestor) {
            if is_ancestor {
                tree_state.loading_ancestor = true;
            }
            self.enqueue_dir_info(dir, ui.ctx());
        }
        let is_loading = self.dir_tree_pending.contains(dir);

        let has_paste_file = self.has_pasteable_file();
        let mut toggle_expand = false;
        let header_res = state.show_header(ui, |ui| {
            let txt = if is_current {
                RichText::new(&display_label)
                    .strong()
                    .color(Color32::from_rgb(96, 165, 250))
            } else {
                RichText::new(&display_label)
            };
            let btn = ui.selectable_label(is_current, txt);
            if is_loading {
                ui.add(egui::Spinner::new().size(11.0));
            }
            if is_current && self.scroll_folder_tree_to_active {
                btn.scroll_to_me(Some(egui::Align::Center));
                tree_state.scrolled_to_current = true;
            }
            if btn.dnd_hover_payload::<PathBuf>().is_some() {
                ui.painter().rect_stroke(
                    btn.rect.expand(2.0),
                    CornerRadius::same(4),
                    Stroke::new(1.5, Color32::from_rgb(96, 165, 250)),
                    egui::StrokeKind::Outside,
                );
            }
            if let Some(dropped_path) = btn.dnd_release_payload::<PathBuf>() {
                tree_state.move_drop = Some(((*dropped_path).clone(), dir.to_path_buf()));
            }
            if btn.clicked() {
                if !is_loaded {
                    toggle_expand = true;
                    if dir.parent().is_some() {
                        self.pending_open_folder = Some(dir.to_path_buf());
                    }
                } else if photo_count == 0 && has_children {
                    toggle_expand = true;
                } else if photo_count > 0 {
                    tree_state.open_in_active = Some(dir.to_path_buf());
                }
            }
            if btn.middle_clicked() {
                tree_state.open_in_new_tab = Some(dir.to_path_buf());
            }
            btn.context_menu(|ui| {
                if ui.button("Open in Active Tab").clicked() {
                    tree_state.open_in_active = Some(dir.to_path_buf());
                    ui.close();
                }
                if ui.button("Open in New Tab").clicked() {
                    tree_state.open_in_new_tab = Some(dir.to_path_buf());
                    ui.close();
                }
                if ui
                    .add_enabled(
                            has_paste_file,
                            egui::Button::new((
                                self.icons.image("paste", 14.0, Color32::WHITE),
                                " Paste File",
                            )),
                        )
                        .clicked()
                {
                    tree_state.paste_to_dir = Some(dir.to_path_buf());
                    ui.close();
                }
                ui.separator();
                if ui
                    .button((
                        self.icons.image("folder_open", 14.0, Color32::WHITE),
                        " Open Folder in Explorer",
                    ))
                    .clicked()
                {
                    open_folder_in_explorer(dir);
                    ui.close();
                }
            });
        });
        header_res.body(|ui| {
            if !is_loaded {
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new().size(12.0));
                    ui.label(
                        RichText::new("Loading...")
                            .small()
                            .color(Color32::from_rgb(148, 163, 184)),
                    );
                });
                return;
            }
            for child in children {
                self.render_dir_node(
                    ui,
                    &child,
                    None,
                    cur_canon,
                    depth + 1,
                    tree_state,
                );
            }
        });
        if toggle_expand {
            let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                id,
                is_ancestor,
            );
            state.toggle(ui);
            let now_open = state.is_open();
            state.store(ui.ctx());
            if !is_loaded && now_open {
                self.enqueue_dir_info(dir, ui.ctx());
            }
        }
    }

    pub(super) fn render_left_drawer(&mut self, ui: &mut egui::Ui) {
        let drawer_bottom_y = ui.available_rect_before_wrap().bottom();
        let scroll_area =
            egui::ScrollArea::vertical().wheel_scroll_multiplier(Vec2::new(1.0, 10.0));
        scroll_area.show(ui, |ui| {
            let hdr_folders = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_folders"),
                self.ui_state.folders_open,
            )
            .show_header(ui, |ui| ui.strong("Folders"));
            if hdr_folders.is_open() != self.ui_state.folders_open {
                self.ui_state.folders_open = hdr_folders.is_open();
                self.ui_state_dirty = true;
            }
            hdr_folders.body(|ui| {
                self.render_folder_hierarchy_tree(ui);
            });

            ui.add_space(8.0);
            ui.strong("Copy / Paste");
            ui.horizontal(|ui| {
                if ui.button("Copy Settings").clicked() {
                    self.copy_develop_settings();
                }
                let can_paste = self.clipboard_develop.is_some();
                if ui
                    .add_enabled(can_paste, egui::Button::new("Paste"))
                    .clicked()
                {
                    self.paste_develop_settings();
                }
            });

            ui.add_space(8.0);
            let hdr_snaps = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_snapshots"),
                self.ui_state.snapshots_open,
            )
            .show_header(ui, |ui| ui.strong("Snapshots"));
            if hdr_snaps.is_open() != self.ui_state.snapshots_open {
                self.ui_state.snapshots_open = hdr_snaps.is_open();
                self.ui_state_dirty = true;
            }
            hdr_snaps.body(|ui| {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.snapshot_name_buf)
                            .hint_text("Snapshot name")
                            .desired_width(110.0),
                    );
                    if ui.button("+ Save").clicked() {
                        let name = if self.snapshot_name_buf.trim().is_empty() {
                            format!("Snapshot {}", self.doc.snapshots.len() + 1)
                        } else {
                            self.snapshot_name_buf.trim().to_string()
                        };
                        self.doc.snapshots.push(Snapshot {
                            name,
                            created_at: Utc::now(),
                            develop: self.doc.develop.clone(),
                            crop: self.doc.crop.clone(),
                            tone_mapper: self.doc.tone_mapper,
                        });
                        self.snapshot_name_buf.clear();
                        self.mark_dirty_and_push_history(None);
                    }
                });
                let mut apply_snap: Option<Snapshot> = None;
                for snap in &self.doc.snapshots {
                    if ui.button(format!("Apply: {}", snap.name)).clicked() {
                        apply_snap = Some(snap.clone());
                    }
                }
                if let Some(s) = apply_snap {
                    self.doc.develop = s.develop;
                    self.doc.crop = s.crop;
                    self.doc.tone_mapper = s.tone_mapper;
                    self.mark_dirty_and_push_history(None);
                }
            });

            ui.add_space(8.0);
            let hdr_hist = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("sec_history"),
                self.ui_state.history_open,
            )
            .show_header(ui, |ui| ui.strong("History"));
            if hdr_hist.is_open() != self.ui_state.history_open {
                self.ui_state.history_open = hdr_hist.is_open();
                self.ui_state_dirty = true;
            }
            hdr_hist.body(|ui| {
                let mut jump_idx: Option<usize> = None;
                let has_active_image = !self.doc.source_path.as_os_str().is_empty()
                    && self.doc.source_path != Path::new("synthetic-demo.arw")
                    && self.doc.source_path.exists();
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(self.history.can_undo(), egui::Button::new("Undo"))
                        .clicked()
                    {
                        self.undo();
                    }
                    if ui
                        .add_enabled(self.history.can_redo(), egui::Button::new("Redo"))
                        .clicked()
                    {
                        self.redo();
                    }
                    if ui
                        .add_enabled(
                            self.history.current_index() > 0,
                            egui::Button::new((
                                self.icons.image("arrow_left", 14.0, Color32::WHITE),
                                " Initial",
                            )),
                        )
                        .on_hover_text("Jump back to the initial state")
                        .clicked()
                    {
                        jump_idx = Some(0);
                    }
                    if ui
                        .add_enabled(has_active_image, egui::Button::new((
                                self.icons.image("trash", 14.0, Color32::WHITE),
                                " Clear Sidecar",
                            )))
                        .on_hover_text(
                            "Clear all edits and history and remove sidecar files (.rawsuite-develop.json / .xmp) for the active image",
                        )
                        .clicked()
                    {
                        self.pending_clear_sidecar_path = Some(self.doc.source_path.clone());
                    }
                });
                ui.label(
                    RichText::new(format!(
                        "State {} / {}",
                        self.history.current_index() + 1,
                        self.history.len()
                    ))
                    .weak()
                    .size(11.0),
                );
                ui.add_space(4.0);
                let cur_idx = self.history.current_index();
                let labels = self.history.labels().to_vec();
                let history_max_h = (drawer_bottom_y - ui.cursor().top() - 8.0).max(120.0);
                egui::ScrollArea::vertical()
                    .id_salt("br_history_list")
                    .wheel_scroll_multiplier(Vec2::new(1.0, 10.0))
                    .max_height(history_max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        for (idx, lbl) in labels.iter().enumerate().rev() {
                            let is_cur = idx == cur_idx;
                            let is_future = idx > cur_idx;
                            let text = if is_cur {
                                RichText::new(format!("• {lbl}"))
                                    .strong()
                                    .size(11.5)
                                    .color(Color32::from_rgb(96, 165, 250))
                            } else if is_future {
                                RichText::new(format!("  {lbl}"))
                                    .size(11.5)
                                    .color(Color32::from_gray(115))
                            } else {
                                RichText::new(format!("  {lbl}")).size(11.5)
                            };
                            if ui.selectable_label(is_cur, text).clicked() {
                                jump_idx = Some(idx);
                            }
                        }
                    });
                if let Some(idx) = jump_idx {
                    self.end_drag_if_any();
                    if self.history.jump_to(idx) {
                        self.doc = self.history.current_state().clone();
                        self.doc.ensure_layers();
                        self.ensure_selected_layer();
                        self.doc_dirty = true;
                        self.update_active_filmstrip_status();
                        if let Some(loaded) = &mut self.loaded {
                            loaded.dirty_gpu = true;
                        }
                    }
                }
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mounted_drive_roots_returns_at_least_one_root() {
        let roots = mounted_drive_roots();
        assert!(!roots.is_empty());
        #[cfg(target_os = "windows")]
        assert!(roots.iter().all(|r| r.path.to_string_lossy().ends_with(":\\")));
    }

    #[test]
    fn format_windows_drive_label_formats_named_and_unnamed_drives() {
        assert_eq!(format_windows_drive_label('C', Some("Windows")), "Windows (C:)");
        assert_eq!(format_windows_drive_label('D', Some("  Projects  ")), "Projects (D:)");
        assert_eq!(format_windows_drive_label('E', Some("   ")), "E:");
        assert_eq!(format_windows_drive_label('F', None), "F:");
    }

    #[test]
    fn normalize_path_for_compare_strips_verbatim_and_normalizes_case() {
        #[cfg(windows)]
        {
            assert_eq!(
                normalize_path_for_compare(Path::new(r"\\?\C:\Photos\RAW")),
                PathBuf::from(r"c:\photos\raw")
            );
            assert_eq!(
                normalize_path_for_compare(Path::new(r"\\?\UNC\Nas\Photos")),
                PathBuf::from(r"\\nas\photos")
            );
        }
        #[cfg(not(windows))]
        {
            assert_eq!(
                normalize_path_for_compare(Path::new("/tmp/Photos")),
                PathBuf::from("/tmp/Photos")
            );
        }
    }

    #[test]
    fn folder_nav_history_back_forward_and_truncation() {
        let mut h = FolderNavHistory::with_initial(Some(PathBuf::from("C:/a")));
        assert!(!h.can_back());
        assert!(!h.can_forward());

        h.push(PathBuf::from("C:/a"));
        assert!(!h.can_back());

        h.push(PathBuf::from("C:/b"));
        h.push(PathBuf::from("C:/c"));
        assert!(h.can_back());
        assert!(!h.can_forward());

        assert_eq!(h.go_back(), Some(PathBuf::from("C:/b")));
        assert!(h.can_back());
        assert!(h.can_forward());

        assert_eq!(h.go_back(), Some(PathBuf::from("C:/a")));
        assert!(!h.can_back());
        assert_eq!(h.go_forward(), Some(PathBuf::from("C:/b")));

        h.push(PathBuf::from("C:/d"));
        assert!(!h.can_forward());
        assert_eq!(h.go_back(), Some(PathBuf::from("C:/b")));
    }

    #[test]
    fn parent_folder_for_handles_roots_and_subfolders() {
        assert_eq!(parent_folder_for(None), None);
        #[cfg(windows)]
        {
            assert_eq!(parent_folder_for(Some(Path::new(r"C:\"))), None);
            assert_eq!(
                parent_folder_for(Some(Path::new(r"C:\Photos\2026"))),
                Some(PathBuf::from(r"C:\Photos"))
            );
        }
        #[cfg(not(windows))]
        {
            assert_eq!(parent_folder_for(Some(Path::new("/"))), None);
            assert_eq!(
                parent_folder_for(Some(Path::new("/photos/2026"))),
                Some(PathBuf::from("/photos"))
            );
        }
    }
}
