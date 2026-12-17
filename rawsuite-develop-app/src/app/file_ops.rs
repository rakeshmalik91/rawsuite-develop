use super::*;

pub(super) fn unique_copy_path(dest_dir: &Path, src: &Path) -> PathBuf {
    let stem = src
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "file".to_string());
    let ext = src.extension().map(|e| e.to_string_lossy().into_owned());
    let make_name = |suffix: &str| match &ext {
        Some(ext) if !ext.is_empty() => format!("{stem}{suffix}.{ext}"),
        _ => format!("{stem}{suffix}"),
    };
    let first = dest_dir.join(make_name(" (copy)"));
    if !first.exists() {
        return first;
    }
    let mut n = 2usize;
    loop {
        let candidate = dest_dir.join(make_name(&format!(" (copy {n})")));
        if !candidate.exists() {
            return candidate;
        }
        n += 1;
    }
}

pub(super) fn unique_move_path(dest_dir: &Path, src: &Path) -> PathBuf {
    if let Some(name) = src.file_name() {
        let direct = dest_dir.join(name);
        if !direct.exists() {
            return direct;
        }
    }
    unique_copy_path(dest_dir, src)
}

fn develop_json_sidecar_path(image_path: &Path) -> PathBuf {
    let mut os = image_path.as_os_str().to_os_string();
    os.push(".rawsuite-develop.json");
    PathBuf::from(os)
}

fn copy_sidecars(src: &Path, dest: &Path) {
    let pairs = [
        (xmp_sidecar_path_for(src), xmp_sidecar_path_for(dest)),
        (
            develop_json_sidecar_path(src),
            develop_json_sidecar_path(dest),
        ),
    ];
    for (src_sidecar, dest_sidecar) in pairs {
        if src_sidecar.is_file() {
            let _ = std::fs::copy(src_sidecar, dest_sidecar);
        }
    }
}

fn move_sidecars(src: &Path, dest: &Path) {
    let pairs = [
        (xmp_sidecar_path_for(src), xmp_sidecar_path_for(dest)),
        (
            develop_json_sidecar_path(src),
            develop_json_sidecar_path(dest),
        ),
    ];
    for (src_sidecar, dest_sidecar) in pairs {
        if src_sidecar.is_file() {
            let _ = move_single_file(&src_sidecar, &dest_sidecar);
        }
    }
}

fn move_single_file(src: &Path, dest: &Path) -> Result<(), String> {
    if dest.exists() && src != dest {
        let _ = move_to_os_trash(dest);
    }
    if std::fs::rename(src, dest).is_ok() {
        return Ok(());
    }
    std::fs::copy(src, dest).map_err(|e| format!("Failed to copy {}: {e}", src.display()))?;
    std::fs::remove_file(src).map_err(|e| format!("Failed to remove {}: {e}", src.display()))?;
    Ok(())
}

pub(super) fn copy_file_with_sidecars(src: &Path, dest: &Path) -> Result<(), String> {
    if dest.exists() && src != dest {
        let _ = move_to_os_trash(dest);
    }
    std::fs::copy(src, dest).map_err(|e| format!("Failed to copy {}: {e}", src.display()))?;
    copy_sidecars(src, dest);
    Ok(())
}

pub(super) fn move_file_with_sidecars(src: &Path, dest: &Path) -> Result<(), String> {
    move_single_file(src, dest)?;
    move_sidecars(src, dest);
    Ok(())
}

#[cfg(windows)]
pub(super) fn move_to_os_trash(path: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;

    #[repr(C)]
    #[allow(non_snake_case)]
    struct ShFileOpStructW {
        hwnd: isize,
        wFunc: u32,
        pFrom: *const u16,
        pTo: *const u16,
        fFlags: u16,
        fAnyOperationsAborted: i32,
        hNameMappings: *mut std::ffi::c_void,
        lpszProgressTitle: *const u16,
    }

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn SHFileOperationW(lpFileOp: *mut ShFileOpStructW) -> i32;
    }

    const FO_DELETE: u32 = 3;
    const FOF_SILENT: u16 = 0x0004;
    const FOF_NOCONFIRMATION: u16 = 0x0010;
    const FOF_ALLOWUNDO: u16 = 0x0040;
    const FOF_NOERRORUI: u16 = 0x0400;

    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("Failed to resolve current directory: {e}"))?
            .join(path)
    };
    let mut wide: Vec<u16> = abs.as_os_str().encode_wide().collect();
    wide.push(0);
    wide.push(0); // Double-NUL terminated for SHFileOperationW

    let mut op = ShFileOpStructW {
        hwnd: 0,
        wFunc: FO_DELETE,
        pFrom: wide.as_ptr(),
        pTo: std::ptr::null(),
        fFlags: FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI,
        fAnyOperationsAborted: 0,
        hNameMappings: std::ptr::null_mut(),
        lpszProgressTitle: std::ptr::null(),
    };
    let code = unsafe { SHFileOperationW(&mut op) };
    if code != 0 || op.fAnyOperationsAborted != 0 {
        return Err(format!(
            "Failed to move {} to Recycle Bin (error {code})",
            path.display()
        ));
    }
    Ok(())
}

#[cfg(not(windows))]
pub(super) fn move_to_os_trash(path: &Path) -> Result<(), String> {
    trash::delete(path).map_err(|e| format!("Failed to move {} to Trash: {e}", path.display()))
}

pub(super) fn trash_file_with_sidecars(path: &Path) -> Result<(), String> {
    move_to_os_trash(path)?;
    let _ = remove_sidecars_for_image(path);
    Ok(())
}

pub(super) fn sidecar_candidates_for_image(path: &Path) -> Vec<PathBuf> {
    let mut candidates = vec![develop_json_sidecar_path(path), xmp_sidecar_path_for(path)];
    if let Some(found_xmp) = rawsuite_develop_io::find_xmp_for_image(path)
        && !candidates.contains(&found_xmp)
    {
        candidates.push(found_xmp);
    }
    candidates
}

/// Moves any existing `.rawsuite-develop.json` and `.xmp` sidecar files for `path`
/// to the OS Trash and returns the number of removed files.
pub(super) fn remove_sidecars_for_image(path: &Path) -> Result<usize, String> {
    let mut removed = 0usize;
    for sidecar in sidecar_candidates_for_image(path) {
        if sidecar.is_file() {
            move_to_os_trash(&sidecar)?;
            removed += 1;
        }
    }
    Ok(removed)
}

#[cfg(windows)]
pub(super) fn windows_clipboard_path(path: &Path) -> Option<String> {
    super::win_shell::windows_clean_path(path)
}

#[cfg(windows)]
pub(super) fn copy_file_to_os_clipboard(path: &Path) -> Result<(), String> {
    let Some(clip_path) = windows_clipboard_path(path) else {
        return Err("Could not resolve file path for Windows clipboard.".to_string());
    };
    let paths = [clip_path];
    let _clipboard = clipboard_win::Clipboard::new_attempts(10)
        .map_err(|e| format!("Could not open Windows clipboard: {e}"))?;
    clipboard_win::raw::set_file_list_with(&paths, clipboard_win::options::DoClear)
        .map_err(|e| format!("Could not copy file to clipboard: {e}"))?;
    Ok(())
}

#[cfg(not(windows))]
pub(super) fn copy_file_to_os_clipboard(_path: &Path) -> Result<(), String> {
    Ok(())
}

#[cfg(windows)]
pub(super) fn read_file_from_os_clipboard() -> Option<PathBuf> {
    let _clipboard = clipboard_win::Clipboard::new_attempts(3).ok()?;
    let mut files: Vec<String> = Vec::new();
    clipboard_win::raw::get_file_list(&mut files).ok()?;
    files
        .into_iter()
        .map(PathBuf::from)
        .find(|p| p.is_file() && is_supported_image(p))
}

#[cfg(not(windows))]
pub(super) fn read_file_from_os_clipboard() -> Option<PathBuf> {
    None
}

impl RawSuiteDevelopApp {
    pub(super) fn has_pasteable_file(&self) -> bool {
        self.file_clipboard
            .as_ref()
            .is_some_and(|p| p.is_file())
            || read_file_from_os_clipboard().is_some()
    }

    pub(super) fn copy_file_action(&mut self, path: &Path) {
        if !path.is_file() {
            self.show_toast("File no longer exists.", true);
            return;
        }
        self.file_clipboard = Some(path.to_path_buf());
        if let Err(err) = copy_file_to_os_clipboard(path) {
            self.show_toast(err, true);
            return;
        }
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file");
        self.show_toast(format!("Copied file: {name}"), false);
    }

    pub(super) fn paste_file_to_folder(&mut self, dest_dir: &Path) {
        let Some(src) = self
            .file_clipboard
            .clone()
            .filter(|p| p.is_file())
            .or_else(read_file_from_os_clipboard)
        else {
            self.show_toast("No copied image file in clipboard.", true);
            return;
        };
        if !dest_dir.is_dir() {
            self.show_toast("Destination folder does not exist.", true);
            return;
        }
        let dest = unique_copy_path(dest_dir, &src);
        if let Err(err) = copy_file_with_sidecars(&src, &dest) {
            self.show_toast(err, true);
            return;
        }
        self.dir_tree_cache.remove(dest_dir);
        if self.current_folder.as_deref() == Some(dest_dir) {
            self.open_folder(dest_dir, Some(&dest));
        }
        let name = dest
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file");
        self.show_toast(format!("Pasted file: {name}"), false);
    }

    pub(super) fn duplicate_file_action(&mut self, src: &Path) {
        let Some(parent) = src.parent() else {
            return;
        };
        if !src.is_file() {
            self.show_toast("File no longer exists.", true);
            return;
        }
        let dest = unique_copy_path(parent, src);
        if let Err(err) = copy_file_with_sidecars(src, &dest) {
            self.show_toast(err, true);
            return;
        }
        self.dir_tree_cache.remove(parent);
        if self.current_folder.as_deref() == Some(parent) {
            self.open_folder(parent, Some(&dest));
        }
        let name = dest
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file");
        self.show_toast(format!("Duplicated file: {name}"), false);
    }

    pub(super) fn move_file_to_folder(&mut self, src: &Path, dest_dir: &Path) {
        if !src.is_file() || !dest_dir.is_dir() {
            return;
        }
        let src_parent = src.parent().map(Path::to_path_buf);
        if src_parent.as_deref() == Some(dest_dir) {
            return;
        }
        let dest = unique_move_path(dest_dir, src);
        if let Err(err) = move_file_with_sidecars(src, &dest) {
            self.show_toast(err, true);
            return;
        }
        if let Some(parent) = &src_parent {
            self.dir_tree_cache.remove(parent);
        }
        self.dir_tree_cache.remove(dest_dir);

        if let Some(cur) = self.current_folder.clone() {
            if src_parent.as_deref() == Some(cur.as_path()) {
                let next_pref = self.selected_idx.and_then(|idx| {
                    let vis = self.visible_filmstrip_indices();
                    let pos = vis.iter().position(|&i| i == idx);
                    pos.and_then(|p| {
                        vis.get(p + 1)
                            .or_else(|| p.checked_sub(1).and_then(|prev| vis.get(prev)))
                            .and_then(|&i| self.filmstrip.get(i))
                            .map(|item| item.path.clone())
                    })
                });
                self.open_folder(&cur, next_pref.as_deref());
            } else if cur.as_path() == dest_dir {
                self.open_folder(&cur, Some(&dest));
            }
        }
        let name = dest
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file");
        let folder_name = dest_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("folder");
        self.show_toast(format!("Moved {name} to {folder_name}"), false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rawsuite_develop_{name}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn unique_copy_path_increments_suffix_when_collisions_exist() {
        let dir = make_temp_dir("unique_copy");
        let src = dir.join("DSC001.ARW");
        std::fs::write(&src, b"raw").unwrap();

        let first = unique_copy_path(&dir, &src);
        assert_eq!(first.file_name().unwrap(), "DSC001 (copy).ARW");
        std::fs::write(&first, b"copy1").unwrap();

        let second = unique_copy_path(&dir, &src);
        assert_eq!(second.file_name().unwrap(), "DSC001 (copy 2).ARW");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn copy_and_move_preserve_sidecars() {
        let dir = make_temp_dir("sidecar_ops");
        let dest_dir = dir.join("sub");
        std::fs::create_dir_all(&dest_dir).unwrap();

        let src = dir.join("IMG_10.ARW");
        std::fs::write(&src, b"raw").unwrap();
        std::fs::write(xmp_sidecar_path_for(&src), b"<xmp/>").unwrap();
        std::fs::write(develop_json_sidecar_path(&src), b"{}").unwrap();

        let dup = unique_copy_path(&dir, &src);
        copy_file_with_sidecars(&src, &dup).unwrap();
        assert!(dup.is_file());
        assert!(xmp_sidecar_path_for(&dup).is_file());
        assert!(develop_json_sidecar_path(&dup).is_file());

        let moved = unique_move_path(&dest_dir, &dup);
        move_file_with_sidecars(&dup, &moved).unwrap();
        assert!(!dup.exists());
        assert!(moved.is_file());
        assert!(xmp_sidecar_path_for(&moved).is_file());
        assert!(develop_json_sidecar_path(&moved).is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecar_candidates_for_image_includes_json_and_xmp_forms() {
        let dir = make_temp_dir("sidecar_candidates");
        let img = dir.join("DSC001.ARW");
        let appended_xmp = dir.join("DSC001.ARW.xmp");
        std::fs::write(&img, b"raw").unwrap();
        std::fs::write(&appended_xmp, b"<xmp/>").unwrap();

        let candidates = sidecar_candidates_for_image(&img);
        assert_eq!(
            candidates,
            vec![
                develop_json_sidecar_path(&img),
                xmp_sidecar_path_for(&img),
                appended_xmp,
            ]
        );
        assert_eq!(
            remove_sidecars_for_image(&dir.join("missing.ARW")).unwrap(),
            0
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
