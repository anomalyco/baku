//! Platform-specific locations and probes, kept in one place so the rest of the code base stays
//! portable.
//!
//! Every function has a Linux behaviour (the primary platform), a macOS / other-Unix behaviour and
//! a Windows behaviour. Environment overrides always win so containers, tests and unusual setups
//! never need code changes.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Environment variable naming the runtime folder, used exactly as given.
pub const ENV_RUNTIME_DIR: &str = "BLENDER_AGENT_RUNTIME_DIR";

/// Environment variable overriding the directory for persistent local state (the python.* call
/// log); tests point it at a temp dir.
pub const ENV_STATE_DIR: &str = "BLENDER_AGENT_STATE_DIR";

fn non_empty(value: Option<OsString>) -> Option<OsString> {
    value.filter(|v| !v.is_empty())
}

/// The runtime folder: every session's record, life lock, socket and log, and the scratch folder.
///
/// BLENDER_AGENT_RUNTIME_DIR, used exactly as given, else `~/.blender-agent` on every OS: one folder
/// per user, so every process of the user (a login shell, cron, sudo -u, a service) finds the same
/// sessions, and nothing age-cleans it under a live daemon (as /tmp, $TMPDIR and /run/user at
/// logout do). Session liveness is a flock there, so it must be on a local filesystem.
pub fn runtime_dir() -> PathBuf {
    if let Some(dir) = non_empty(std::env::var_os(ENV_RUNTIME_DIR)) {
        let dir = PathBuf::from(dir);
        return std::path::absolute(&dir).unwrap_or(dir);
    }
    home_dir()
        .unwrap_or_else(|| PathBuf::from("/"))
        .join(".blender-agent")
}

/// The scratch folder of a runtime folder: each session's `<session>-<pid>` dir (snapshots,
/// auto-named renders) and mesh buffers. On the runtime folder's disk on every OS: a 950 MB scene
/// saves and restores there no slower than in /dev/shm (measured on Linux, ext4 on NVMe), and
/// nothing removes it under a live session.
pub fn scratch_dir_in(runtime_dir: &Path) -> PathBuf {
    runtime_dir.join("scratch")
}

/// [`scratch_dir_in`] of this process's [`runtime_dir`].
pub fn scratch_dir() -> PathBuf {
    scratch_dir_in(&runtime_dir())
}

/// The per-user configuration directory for blender-agent (without the file name).
///
/// Linux and other Unix: `$XDG_CONFIG_HOME/blender-agent`, then `~/.config/blender-agent` (also on
/// macOS, as for most command-line tools). Windows: `%APPDATA%\blender-agent`. Falls back to the
/// temp dir when no home is known.
pub fn config_dir() -> PathBuf {
    if let Some(dir) = non_empty(std::env::var_os("XDG_CONFIG_HOME")) {
        return PathBuf::from(dir).join("blender-agent");
    }
    if cfg!(windows)
        && let Some(dir) = non_empty(std::env::var_os("APPDATA"))
    {
        return PathBuf::from(dir).join("blender-agent");
    }
    if let Some(home) = home_dir() {
        return home.join(".config").join("blender-agent");
    }
    std::env::temp_dir().join("blender-agent")
}

/// The per-user directory for persistent local state that survives reboots (unlike the runtime
/// dir), always ending in `blender-agent`.
///
/// `BLENDER_AGENT_STATE_DIR` wins (used as is). Linux and other Unix: `$XDG_STATE_HOME/blender-agent`,
/// then `~/.local/state/blender-agent` (also on macOS, as for `config_dir`). Windows:
/// `%LOCALAPPDATA%\blender-agent`. Falls back to the temp dir when no home is known.
pub fn state_dir() -> PathBuf {
    if let Some(dir) = non_empty(std::env::var_os(ENV_STATE_DIR)) {
        return PathBuf::from(dir);
    }
    if let Some(dir) = non_empty(std::env::var_os("XDG_STATE_HOME")) {
        return PathBuf::from(dir).join("blender-agent");
    }
    if cfg!(windows)
        && let Some(dir) = non_empty(std::env::var_os("LOCALAPPDATA"))
    {
        return PathBuf::from(dir).join("blender-agent");
    }
    if let Some(home) = home_dir() {
        return home.join(".local").join("state").join("blender-agent");
    }
    std::env::temp_dir().join("blender-agent")
}

/// The user's home directory: `HOME`, or `USERPROFILE` on Windows, else the user database's
/// (a process started without `HOME`, such as some services).
pub fn home_dir() -> Option<PathBuf> {
    if let Some(home) = non_empty(std::env::var_os("HOME")) {
        return Some(PathBuf::from(home));
    }
    if cfg!(windows) {
        return non_empty(std::env::var_os("USERPROFILE")).map(PathBuf::from);
    }
    std::env::home_dir()
}

/// Expand a leading `~` or `~/` against [`home_dir`]. Other paths are returned unchanged.
pub fn expand_home(raw: &str) -> PathBuf {
    let rest = if raw == "~" {
        Some("")
    } else {
        raw.strip_prefix("~/")
            .or_else(|| cfg!(windows).then(|| raw.strip_prefix("~\\")).flatten())
    };
    match (rest, home_dir()) {
        (Some(""), Some(home)) => home,
        (Some(rest), Some(home)) => home.join(rest),
        _ => PathBuf::from(raw),
    }
}

/// Owner-only file creation: mode 0600 on Unix, the default ACL (the user's profile) elsewhere.
pub trait OwnerOnly {
    fn owner_only(&mut self) -> &mut Self;
}

impl OwnerOnly for std::fs::OpenOptions {
    fn owner_only(&mut self) -> &mut Self {
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(self, 0o600);
        self
    }
}

/// GPU vendors whose drivers blender-agent tunes through environment variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVendor {
    Nvidia,
}

/// Whether the NVIDIA proprietary driver is installed on this machine. Cheap (one stat) and
/// side-effect free: it never starts `nvidia-smi` or loads a GPU library.
///
/// Linux: `/proc/driver/nvidia/version`. Windows: `nvapi64.dll` in System32. macOS: never.
pub fn nvidia_driver_present() -> bool {
    if cfg!(target_os = "linux") {
        return Path::new("/proc/driver/nvidia/version").exists();
    }
    if cfg!(windows) {
        let root = non_empty(std::env::var_os("SystemRoot"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        return root.join("System32").join("nvapi64.dll").exists();
    }
    false
}

/// Why a supervisor started a daemon with or without the GPU (the daemon reports it as gpu.reason).
pub const ENV_GPU_REASON: &str = "BLENDER_AGENT_GPU_REASON";

/// Environment override for [`usable_gpu_device`]: `none` (no usable device) or `present`.
pub const ENV_GPU_DEVICE_PROBE: &str = "BLENDER_AGENT_GPU_DEVICE_PROBE";

/// A usable GPU device on this machine, described for gpu.reason, or None. Decides config
/// `gpu = "auto"`. Cheap (a directory listing or a stat) and side-effect free: it never loads a
/// GPU library, so it cannot take VRAM.
///
/// Linux: a DRM render node (`/dev/dri/renderD*`) or the NVIDIA driver. Windows: the Vulkan
/// loader that GPU drivers install (`vulkan-1.dll` in System32) or the NVIDIA driver. macOS:
/// always (Metal).
pub fn usable_gpu_device() -> Option<String> {
    match std::env::var(ENV_GPU_DEVICE_PROBE)
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("none") => return None,
        Some("present") => return Some(format!("{ENV_GPU_DEVICE_PROBE}=present")),
        _ => {}
    }
    if cfg!(target_os = "macos") {
        return Some("Metal".to_string());
    }
    if cfg!(target_os = "linux")
        && let Ok(entries) = std::fs::read_dir("/dev/dri")
    {
        let mut nodes: Vec<String> = entries
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with("renderD"))
            .collect();
        nodes.sort();
        if let Some(node) = nodes.first() {
            return Some(format!("GPU render node /dev/dri/{node}"));
        }
    }
    if cfg!(windows) {
        let root = non_empty(std::env::var_os("SystemRoot"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        if root.join("System32").join("vulkan-1.dll").exists() {
            return Some("Vulkan loader (vulkan-1.dll)".to_string());
        }
    }
    nvidia_driver_present().then(|| "NVIDIA driver".to_string())
}

/// Whether driver tuning for `vendor` applies on this machine.
pub fn gpu_vendor_present(vendor: GpuVendor) -> bool {
    match vendor {
        GpuVendor::Nvidia => nvidia_driver_present(),
    }
}

/// Environment variables that only one GPU vendor's driver reads. blender-agent sets them only
/// when that vendor's driver is present, so other machines' environments stay untouched.
pub fn vendor_of_env(name: &str) -> Option<GpuVendor> {
    name.starts_with("__GL_").then_some(GpuVendor::Nvidia)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_env_vars_are_vendor_tagged() {
        assert_eq!(
            vendor_of_env("__GL_SHADER_DISK_CACHE_SIZE"),
            Some(GpuVendor::Nvidia)
        );
        assert_eq!(vendor_of_env("XDG_CACHE_HOME"), None);
    }

    #[test]
    fn expand_home_leaves_plain_paths() {
        assert_eq!(expand_home("/a/b"), PathBuf::from("/a/b"));
        assert_eq!(expand_home("rel/x"), PathBuf::from("rel/x"));
        if let Some(home) = home_dir() {
            assert_eq!(expand_home("~"), home);
            assert_eq!(expand_home("~/x"), home.join("x"));
        }
    }
}
