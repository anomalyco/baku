//! The installer's atomic `current` switch is the persistent restart request.
//! A separate private receipt acknowledges readiness; it never supplies an
//! executable to launch, and a stale receipt alone cannot imply a live broker.
use super::{private_dir_path, service::trusted_exe};
use crate::{durable, process::FileLock};
use serde::{Deserialize, Serialize};
use std::{
    fs, io,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const DAEMON: &str = if cfg!(windows) {
    "ba-daemon.exe"
} else {
    "ba-daemon"
};
const READY: &str = "broker-ready.json";

fn prefix(exe: &Path) -> Option<&Path> {
    let bin = exe.parent()?;
    let versions = bin.parent()?.parent()?;
    (exe.ends_with(DAEMON) && bin.ends_with("bin") && versions.ends_with("versions"))
        .then(|| versions.parent())
        .flatten()
}

fn current(root: &Path) -> PathBuf {
    root.join("current/bin").join(DAEMON)
}

/// New login definitions follow the managed installation, including after
/// the original version has been removed. Standalone paths remain pinned.
pub(super) fn service_path(exe: &Path) -> Option<PathBuf> {
    let root = prefix(exe)?;
    let path = current(root);
    (root.join("install.json").is_file() && trusted_exe(&path).ok()? == exe).then_some(path)
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Broker {
    exe: PathBuf,
    draining: bool,
}

impl Broker {
    pub fn running() -> io::Result<Self> {
        let exe = std::env::current_exe()?.canonicalize()?;
        Ok(Self {
            exe,
            draining: false,
        })
    }

    /// The canonical version directory is the immutable install generation,
    /// including the unique suffix on same-version repairs. Do not follow
    /// arbitrary PATH, config, command-line or runtime-file targets.
    pub fn replacement(&self) -> Option<PathBuf> {
        let root = prefix(&self.exe)?;
        let target = current(root).canonicalize().ok()?;
        if target == self.exe || prefix(&target)? != root || !root.join("install.json").is_file() {
            return None;
        }
        let checked = trusted_exe(&target).ok()?.canonicalize().ok()?;
        (checked == target).then_some(target)
    }

    pub fn publish(&self, runtime: &Path, draining: bool) -> io::Result<()> {
        let ready = Self {
            exe: self.exe.clone(),
            draining,
        };
        durable::write_atomic(
            &private_dir_path(runtime).join(READY),
            &serde_json::to_vec(&ready)?,
        )
    }
}

fn live(runtime: &Path) -> io::Result<bool> {
    let lock = private_dir_path(runtime).join("broker.lock");
    Ok(lock.try_exists()? && FileLock::try_acquire(&lock)?.is_none())
}

fn read(runtime: &Path) -> io::Result<Broker> {
    let file = fs::File::open(private_dir_path(runtime).join(READY))?;
    Ok(serde_json::from_reader(std::io::Read::take(
        file,
        64 << 10,
    ))?)
}

/// Observe the broker before activation, then await a ready replacement
/// only for the installation being updated. Never stop by PID or stale snapshot.
pub fn watch(runtime: &Path) -> io::Result<Option<Broker>> {
    live(runtime)?.then(|| read(runtime)).transpose()
}

impl Broker {
    pub fn wait_for_update(&self, runtime: &Path, install: &Path) -> Result<bool, &'static str> {
        let root = install
            .canonicalize()
            .map_err(|_| "installation unavailable")?;
        if prefix(&self.exe) != Some(&root) {
            return Ok(false);
        }
        let target = current(&root)
            .canonicalize()
            .map_err(|_| "daemon unavailable")?;
        if target == self.exe {
            return Ok(false);
        }
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(12) {
            if let Ok(status) = read(runtime) {
                if status.exe == target && live(runtime).unwrap_or(false) {
                    return Ok(true);
                }
                if status.exe == self.exe && status.draining {
                    return Err("draining active render");
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        Err("waiting for farm restart")
    }
}
