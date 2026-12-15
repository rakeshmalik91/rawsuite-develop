//! Pure-`std` single-instance lock (`File::try_lock`) and localhost IPC forwarder.
//!
//! When a second instance of RawSuite: Develop is launched (with or without file/folder
//! arguments), it connects to the running primary instance over loopback TCP,
//! forwards the requested paths + focus command, and exits cleanly.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, unbounded};
use eframe::egui;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IpcCommand {
    Focus,
    OpenPaths(Vec<PathBuf>),
}

/// Keeps the OS file lock and TCP IPC server alive for the primary application instance.
pub struct SingleInstanceGuard {
    _lock_file: File,
    port_path: PathBuf,
    rx: Receiver<IpcCommand>,
}

impl SingleInstanceGuard {
    pub fn receiver(&self) -> Receiver<IpcCommand> {
        self.rx.clone()
    }
}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.port_path);
    }
}

pub enum InstanceStart {
    Primary(SingleInstanceGuard),
    ForwardedToExisting,
}

/// Acquires the single-instance lock or forwards `paths` to the already-running instance.
pub fn acquire_or_forward(
    app_data_dir: &Path,
    paths: &[PathBuf],
    wakeup_ctx: Option<Arc<Mutex<Option<egui::Context>>>>,
) -> InstanceStart {
    let _ = fs::create_dir_all(app_data_dir);
    let lock_path = app_data_dir.join("instance.lock");
    let port_path = app_data_dir.join("ipc.port");

    let lock_file = match OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
    {
        Ok(f) => f,
        Err(_) => return start_primary_without_lock(port_path, wakeup_ctx),
    };

    match lock_file.try_lock() {
        Ok(()) => InstanceStart::Primary(start_primary(lock_file, port_path, wakeup_ctx)),
        Err(_) => {
            let abs_paths: Vec<PathBuf> = paths
                .iter()
                .map(|p| {
                    let resolved = p.canonicalize().unwrap_or_else(|_| p.clone());
                    clean_windows_verbatim_path(resolved)
                })
                .collect();
            let cmd = if abs_paths.is_empty() {
                IpcCommand::Focus
            } else {
                IpcCommand::OpenPaths(abs_paths)
            };
            let _ = forward_to_existing(&port_path, &cmd);
            InstanceStart::ForwardedToExisting
        }
    }
}

fn clean_windows_verbatim_path(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let text = path.to_string_lossy();
        if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path
}

fn start_primary_without_lock(
    port_path: PathBuf,
    wakeup_ctx: Option<Arc<Mutex<Option<egui::Context>>>>,
) -> InstanceStart {
    let dummy = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(port_path.with_extension("fallback.lock"))
        .expect("open fallback lock");
    InstanceStart::Primary(start_primary(dummy, port_path, wakeup_ctx))
}

fn start_primary(
    lock_file: File,
    port_path: PathBuf,
    wakeup_ctx: Option<Arc<Mutex<Option<egui::Context>>>>,
) -> SingleInstanceGuard {
    let (tx, rx) = unbounded::<IpcCommand>();

    if let Ok(listener) = TcpListener::bind("127.0.0.1:0") {
        if let Ok(addr) = listener.local_addr() {
            let _ = fs::write(&port_path, addr.to_string());
        }
        let _ = thread::Builder::new()
            .name("br-ipc-server".to_string())
            .spawn(move || accept_loop(listener, tx, wakeup_ctx));
    }

    SingleInstanceGuard {
        _lock_file: lock_file,
        port_path,
        rx,
    }
}

fn accept_loop(
    listener: TcpListener,
    tx: Sender<IpcCommand>,
    wakeup_ctx: Option<Arc<Mutex<Option<egui::Context>>>>,
) {
    for stream in listener.incoming().flatten() {
        let mut reader = BufReader::new(&stream);
        let mut line = String::new();
        if reader.read_line(&mut line).is_ok()
            && let Ok(cmd) = serde_json::from_str::<IpcCommand>(line.trim()) {
                let _ = tx.send(cmd);
                let _ = (&stream).write_all(b"OK\n");
                let _ = (&stream).flush();
                if let Some(ctx_holder) = &wakeup_ctx
                    && let Ok(guard) = ctx_holder.lock()
                        && let Some(ctx) = guard.as_ref() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
                            ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
                            ctx.request_repaint();
                        }
            }
    }
}

fn forward_to_existing(port_path: &Path, cmd: &IpcCommand) -> bool {
    let deadline = Instant::now() + Duration::from_millis(1500);
    while Instant::now() < deadline {
        if let Ok(addr_str) = fs::read_to_string(port_path)
            && let Ok(addr) = addr_str.trim().parse::<SocketAddr>()
                && let Ok(mut stream) =
                    TcpStream::connect_timeout(&addr, Duration::from_millis(400))
                    && let Ok(json) = serde_json::to_string(cmd) {
                        let _ = stream.write_all(json.as_bytes());
                        let _ = stream.write_all(b"\n");
                        let _ = stream.flush();
                        let mut ack = String::new();
                        let _ = BufReader::new(stream).read_line(&mut ack);
                        return ack.trim() == "OK";
                    }
        thread::sleep(Duration::from_millis(50));
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secondary_instance_forwards_to_primary() {
        let dir = std::env::temp_dir().join(format!(
            "rawsuite_develop_si_test_{}_{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);

        let guard = match acquire_or_forward(&dir, &[], None) {
            InstanceStart::Primary(g) => g,
            InstanceStart::ForwardedToExisting => panic!("first instance must be primary"),
        };

        let second = acquire_or_forward(&dir, &[PathBuf::from("photo.arw")], None);
        assert!(matches!(second, InstanceStart::ForwardedToExisting));

        let cmd = guard
            .receiver()
            .recv_timeout(Duration::from_secs(2))
            .expect("primary received forwarded command");
        match cmd {
            IpcCommand::OpenPaths(paths) => assert_eq!(paths.len(), 1),
            other => panic!("unexpected command: {other:?}"),
        }

        drop(guard);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ipc_command_serde_roundtrips_both_shapes() {
        for command in [
            IpcCommand::Focus,
            IpcCommand::OpenPaths(vec![
                PathBuf::from("/photos/a.arw"),
                PathBuf::from("/photos/b.cr2"),
            ]),
            IpcCommand::OpenPaths(Vec::new()),
        ] {
            let json = serde_json::to_string(&command).unwrap();
            assert_eq!(
                serde_json::from_str::<IpcCommand>(&json).unwrap(),
                command
            );
        }
        assert!(serde_json::from_str::<IpcCommand>("garbage").is_err());
        assert!(serde_json::from_str::<IpcCommand>("").is_err());
    }

    #[test]
    fn guard_drop_removes_ipc_port_file() {
        let dir = std::env::temp_dir().join(format!(
            "rawsuite_develop_si_guard_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).unwrap();
        let port_path = dir.join("ipc.port");

        let guard = match acquire_or_forward(&dir, &[], None) {
            InstanceStart::Primary(g) => g,
            InstanceStart::ForwardedToExisting => {
                panic!("first instance in a fresh dir must be Primary")
            }
        };
        assert!(port_path.is_file(), "primary must publish its IPC port");

        drop(guard);
        assert!(!port_path.exists(), "dropping the guard must remove the port file");

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn clean_windows_verbatim_path_strips_prefixes() {
        assert_eq!(
            clean_windows_verbatim_path(PathBuf::from(r"\\?\C:\photos\a.arw")),
            PathBuf::from(r"C:\photos\a.arw")
        );
        assert_eq!(
            clean_windows_verbatim_path(PathBuf::from(r"\\?\UNC\server\share\a.arw")),
            PathBuf::from(r"\\server\share\a.arw")
        );
        for path in [r"C:\photos\a.arw", r"\\server\share\a.arw", r"relative\a.arw"] {
            assert_eq!(
                clean_windows_verbatim_path(PathBuf::from(path)),
                PathBuf::from(path)
            );
        }
    }

    #[cfg(not(windows))]
    #[test]
    fn clean_windows_verbatim_path_is_identity_off_windows() {
        let path = PathBuf::from("C:/photos/a.arw");
        assert_eq!(clean_windows_verbatim_path(path.clone()), path);
    }
}
