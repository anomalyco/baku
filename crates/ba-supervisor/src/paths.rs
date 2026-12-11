//! Runtime directory resolution, session-id validation and short socket paths.

use crate::error::{Result, SupervisorError};
use std::ffi::OsString;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

/// Maximum session identifier length, matching the Python M1 contract.
pub const SESSION_ID_MAX_LEN: usize = 64;

/// Unix-domain socket paths are limited to ~108 bytes; stay well below it.
pub const MAX_SOCKET_PATH_BYTES: usize = 100;

/// Resolve the runtime root: an explicit argument used exactly as given, else
/// `ba_protocol::platform::runtime_dir` (BLENDER_AGENT_RUNTIME_DIR, else `~/.blender-agent`).
/// flock needs a local filesystem: [`runtime_fs_network`] reports one that is not.
pub fn resolve_runtime_root(explicit: Option<&Path>) -> PathBuf {
    if let Some(path) = explicit {
        return absolutize(path.to_path_buf());
    }
    ba_protocol::platform::runtime_dir()
}

fn absolutize(path: PathBuf) -> PathBuf {
    std::path::absolute(&path).unwrap_or(path)
}

/// The network filesystem `dir` is on (`nfs`, `smbfs`, ...), or None for a local one. Session
/// liveness is a flock on a file in the runtime root; on a network filesystem that lock is emulated
/// by the server's lock manager, so ba reports it (daemon log, session.info, daemon status).
pub fn runtime_fs_network(dir: &Path) -> Option<String> {
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: statfs(2) into a zeroed struct we own.
    let mut fs: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statfs(path.as_ptr(), &mut fs) } != 0 {
        return None;
    }
    network_fs_name(&fs)
}

#[cfg(target_os = "linux")]
fn network_fs_name(fs: &libc::statfs) -> Option<String> {
    // Magic numbers from linux/magic.h and the filesystems' sources. f_type's width differs
    // between Linux targets (i64 here, i32 on some 32-bit ones).
    #[allow(clippy::unnecessary_cast)]
    let name = match fs.f_type as i64 {
        0x6969 => "nfs",
        0x517b => "smb",
        0xff53_4d42 => "cifs",
        0xfe53_4d42 => "smb2",
        0x0102_1997 => "9p",
        0x00c3_6400 => "ceph",
        0x5346_414f => "afs",
        0x0bd0_0bd0 => "lustre",
        0x4750_4653 => "gpfs",
        0x6573_5546 => "fuse",
        _ => return None,
    };
    Some(name.to_string())
}

#[cfg(not(target_os = "linux"))]
fn network_fs_name(fs: &libc::statfs) -> Option<String> {
    // SAFETY: f_fstypename is a NUL-terminated C string inside the struct.
    let name = unsafe { std::ffi::CStr::from_ptr(fs.f_fstypename.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    matches!(
        name.as_str(),
        "nfs" | "smbfs" | "afpfs" | "webdav" | "cifs" | "macfuse" | "osxfuse"
    )
    .then_some(name)
}

/// Effective user id, used for per-user runtime and socket directories.
pub fn effective_uid() -> u32 {
    unsafe { libc::geteuid() }
}

/// Validate a session identifier before it becomes a filename.
pub fn validate_session_id(session_id: &str) -> Result<()> {
    let valid_len = !session_id.is_empty() && session_id.len() <= SESSION_ID_MAX_LEN;
    let mut chars = session_id.chars();
    let valid_first = chars
        .next()
        .map(|c| c.is_ascii_alphanumeric())
        .unwrap_or(false);
    let valid_rest = session_id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if valid_len && valid_first && valid_rest {
        Ok(())
    } else {
        Err(SupervisorError::InvalidSessionId {
            session_id: session_id.to_string(),
        })
    }
}

/// Default GPU slot lock prefix (`~/.blender-agent/gpu-slot`, files `gpu-slot-<n>.lock`): one
/// fixed per-user location in the home runtime folder, whatever BLENDER_AGENT_RUNTIME_DIR says,
/// because the GPU belongs to the machine: every daemon of the user, and every script that takes
/// a slot by path, shares these. Nothing age-cleans it (unlike /tmp). Set config.gpu_slot_prefix
/// to share slots with other users.
pub fn default_gpu_slot_prefix() -> PathBuf {
    ba_protocol::platform::home_dir()
        .unwrap_or_else(|| PathBuf::from("/"))
        .join(".blender-agent")
        .join("gpu-slot")
}

/// The GPU slot lock prefix `config` gives: config.gpu_slot_prefix (`~` expanded), else
/// [`default_gpu_slot_prefix`].
pub fn gpu_slot_prefix(config: &ba_protocol::BaConfig) -> PathBuf {
    match &config.gpu_slot_prefix {
        Some(path) => ba_protocol::platform::expand_home(&path.to_string_lossy()),
        None => default_gpu_slot_prefix(),
    }
}

/// The session's socket: `<root>/sockets/<id>.sock`, or `<root>/s/<hash>.sock` when that exceeds
/// the Unix socket path limit (a long home dir or session name). SessionManager::socket_path
/// rejects a result that is still too long.
pub fn socket_path_for(root: &Path, session_id: &str) -> PathBuf {
    let candidate = root.join("sockets").join(format!("{session_id}.sock"));
    if candidate.as_os_str().as_bytes().len() <= MAX_SOCKET_PATH_BYTES {
        return candidate;
    }
    let mut key = Vec::new();
    key.extend_from_slice(root.as_os_str().as_bytes());
    key.push(0);
    key.extend_from_slice(session_id.as_bytes());
    root.join("s").join(format!("{:016x}.sock", fnv1a64(&key)))
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Create a directory owned by the current user with mode 0700.
pub(crate) fn ensure_private_dir(path: &Path) -> io::Result<()> {
    std::fs::create_dir_all(path)?;
    let meta = std::fs::symlink_metadata(path)?;
    if !meta.file_type().is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("{} exists but is not a directory", path.display()),
        ));
    }
    let mode = meta.permissions().mode() & 0o777;
    if mode != 0o700 {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Read the final limit bytes a log file got after offset `from`, lossily decoded for error
/// messages.
pub(crate) fn tail_file(path: &Path, from: u64, limit: usize) -> String {
    let Ok(bytes) = std::fs::read(path) else {
        return String::new();
    };
    let from = usize::try_from(from).unwrap_or(usize::MAX).min(bytes.len());
    let start = bytes.len().saturating_sub(limit).max(from);
    String::from_utf8_lossy(&bytes[start..]).trim().to_string()
}

/// Build an OsString argument vector for tests and embedding callers.
pub fn os_args<I, S>(args: I) -> Vec<OsString>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    args.into_iter().map(Into::into).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_folders_are_not_reported_as_network_filesystems() {
        for dir in [std::env::temp_dir(), std::env::current_dir().unwrap()] {
            assert_eq!(runtime_fs_network(&dir), None, "{}", dir.display());
        }
        #[cfg(target_os = "linux")]
        assert_eq!(runtime_fs_network(Path::new("/dev/shm")), None);
    }
}
