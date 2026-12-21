//! Sensitive-path denylist and safe sandboxed slot mapping for Home farm export.
//!
//! Home allows external scene assets anywhere on disk (fonts, HDRIs, linked
//! libraries, fluid caches, NAS shares, sibling projects) EXCEPT paths that
//! resolve—before or after `canonicalize()`—into sensitive credential, secret,
//! Baku state, or kernel/auth system locations.
//!
//! Remote workers NEVER receive host paths: every external file is mapped into
//! a deterministic, portable relative slot under `/in/linked/` with zero `..`
//! traversal or absolute paths.
use super::{ASSET_OUTSIDE_ROOT, MISSING_DATA, TOO_LARGE, narrow_root};
use ba_protocol::farm::linked::portable;
use std::fs::{self, File, OpenOptions};
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf, Prefix};

/// Structured export refusal. `reason` is the closed machine code safe for the
/// wire and broker snapshots; `offending_path`, `resolved_target` and `detail` are
/// strictly local to Home CLI warnings and errors and are NEVER sent over the wire.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportError {
    pub reason: &'static str,
    pub offending_path: Option<PathBuf>,
    pub resolved_target: Option<PathBuf>,
    pub detail: Option<String>,
}

impl ExportError {
    pub const fn reason(reason: &'static str) -> Self {
        Self {
            reason,
            offending_path: None,
            resolved_target: None,
            detail: None,
        }
    }

    /// Missing input with a local diagnostic naming the cause and path.
    pub fn missing(cause: impl Into<String>) -> Self {
        Self {
            reason: MISSING_DATA,
            offending_path: None,
            resolved_target: None,
            detail: Some(cause.into()),
        }
    }

    /// Missing input tied to the exact path that could not be used.
    pub fn missing_path(cause: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            reason: MISSING_DATA,
            offending_path: Some(path.into()),
            resolved_target: None,
            detail: Some(cause.into()),
        }
    }

    pub fn denied(path: impl Into<PathBuf>) -> Self {
        Self {
            reason: ASSET_OUTSIDE_ROOT,
            offending_path: Some(path.into()),
            resolved_target: None,
            detail: None,
        }
    }

    pub fn denied_symlink(path: impl Into<PathBuf>, target: impl Into<PathBuf>) -> Self {
        Self {
            reason: ASSET_OUTSIDE_ROOT,
            offending_path: Some(path.into()),
            resolved_target: Some(target.into()),
            detail: None,
        }
    }

    /// Attach a local-only human diagnostic without changing the machine reason.
    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }

    /// Keep `MISSING_DATA` and name the owner, raw dependency and resolved target
    /// that failed, retaining the underlying cause when one was recorded.
    pub fn with_missing_context(mut self, owner: &str, raw: &str, resolved: Option<&Path>) -> Self {
        if self.reason != MISSING_DATA {
            return self;
        }
        let cause = self
            .detail
            .take()
            .unwrap_or_else(|| "missing or unusable file".to_owned());
        let detail = match resolved {
            Some(path) if raw != path.to_string_lossy().as_ref() => {
                format!("{owner}: '{raw}' -> {} ({cause})", path.display())
            }
            Some(path) => format!("{owner}: {} ({cause})", path.display()),
            None => format!("{owner}: '{raw}' ({cause})"),
        };
        self.offending_path = None;
        self.resolved_target = None;
        self.detail = Some(detail);
        self
    }

    /// Human-readable local diagnostic for Home CLI warnings/errors only.
    pub fn local_detail(&self) -> Option<String> {
        if let Some(detail) = &self.detail {
            return Some(match &self.offending_path {
                Some(path) => format!("{}: {detail}", path.display()),
                None => detail.clone(),
            });
        }
        let path = self.offending_path.as_ref()?;
        match &self.resolved_target {
            Some(target) if target != path => {
                Some(format!("{} -> {}", path.display(), target.display()))
            }
            _ => Some(path.display().to_string()),
        }
    }
}

impl std::fmt::Display for ExportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.local_detail() {
            Some(detail) => write!(f, "{} ({detail})", self.reason),
            None => f.write_str(self.reason),
        }
    }
}

impl std::error::Error for ExportError {}

impl From<&'static str> for ExportError {
    fn from(reason: &'static str) -> Self {
        Self::reason(reason)
    }
}

/// Single path components that always denote sensitive user credentials or Baku
/// runtime state, matched case-insensitively on every OS.
const DENIED_COMPONENTS: &[&str] = &[
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    ".docker",
    ".netrc",
    "_netrc",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
    ".baku",
];

/// Contiguous multi-component subpaths denoting Baku config/state or OS
/// credential stores across OSes, matched case-insensitively.
const DENIED_SUBPATHS: &[&[&str]] = &[
    &[".config", "baku"],
    &[".config", "git", "credentials"],
    &[".local", "state", "baku"],
    &[".local", "share", "keyrings"],
    &["appdata", "local", "baku"],
    &["appdata", "roaming", "baku"],
    &["appdata", "roaming", "gnupg"],
    &["library", "application support", "baku"],
    &["library", "keychains"],
];

/// Absolute Unix kernel/virtual/auth path prefixes (also checked after
/// stripping macOS `/System/Volumes/Data` and `/private` prefixes).
const DENIED_UNIX_PREFIXES: &[&[&str]] = &[
    &["proc"],
    &["sys"],
    &["dev"],
    &["etc", "shadow"],
    &["etc", "shadow-"],
    &["etc", "gshadow"],
    &["etc", "gshadow-"],
    &["etc", "sudoers"],
    &["etc", "sudoers.d"],
    &["etc", "security"],
    &["etc", "master.passwd"],
    &["etc", "ssh"],
    &["var", "db", "dslocal"],
];

const MAX_SYMLINK_HOPS: usize = 40;

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(name)) if name != ".." => {
                    out.pop();
                }
                _ => {
                    if !out.has_root() {
                        out.push("..");
                    }
                }
            },
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Convert Windows `\\?\C:\...` (`Prefix::VerbatimDisk`) and `\\?\UNC\srv\shr`
/// (`Prefix::VerbatimUNC`) into ordinary drive/UNC paths without requiring
/// UTF-8 (safe even with unpaired UTF-16 surrogates).
fn strip_windows_verbatim(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        use std::ffi::OsString;
        let mut comps = path.components();
        if let Some(Component::Prefix(prefix)) = comps.next() {
            let mut out = match prefix.kind() {
                Prefix::VerbatimDisk(drive) => {
                    let mut p = OsString::new();
                    p.push(format!("{}:", char::from(drive)));
                    PathBuf::from(p)
                }
                Prefix::VerbatimUNC(server, share) => {
                    let mut p = OsString::from(r"\\");
                    p.push(server);
                    p.push(r"\");
                    p.push(share);
                    PathBuf::from(p)
                }
                _ => return path.to_path_buf(),
            };
            for rest in comps {
                out.push(rest.as_os_str());
            }
            return out;
        }
    }
    path.to_path_buf()
}

fn tokenize_lower(path: &Path) -> (bool, bool, Vec<String>) {
    let cleaned = normalize_lexical(&strip_windows_verbatim(path));
    let mut has_root = false;
    let mut has_prefix = false;
    let mut parts: Vec<String> = Vec::new();
    for comp in cleaned.components() {
        match comp {
            Component::Prefix(p) => {
                has_prefix = true;
                parts.push(p.as_os_str().to_string_lossy().to_ascii_lowercase());
            }
            Component::RootDir => has_root = true,
            Component::Normal(s) => {
                for piece in s.to_string_lossy().split(['/', '\\']) {
                    if !piece.is_empty() {
                        parts.push(piece.to_ascii_lowercase());
                    }
                }
            }
            Component::CurDir | Component::ParentDir => {}
        }
    }
    (has_root, has_prefix, parts)
}

fn is_denied_lexical(path: &Path) -> bool {
    // Reject Windows device namespaces (`\\.\...`) and raw verbatim non-disk paths.
    for comp in path.components() {
        if let Component::Prefix(prefix) = comp {
            match prefix.kind() {
                Prefix::DeviceNS(_) | Prefix::Verbatim(_) => return true,
                _ => {}
            }
        }
    }

    let (has_root, has_prefix, parts) = tokenize_lower(path);
    let normal_parts = if has_prefix { &parts[1..] } else { &parts[..] };

    if normal_parts
        .iter()
        .any(|p| DENIED_COMPONENTS.contains(&p.as_str()))
    {
        return true;
    }

    for sub in DENIED_SUBPATHS {
        if normal_parts.len() >= sub.len()
            && normal_parts
                .windows(sub.len())
                .any(|w| w.iter().map(String::as_str).eq(sub.iter().copied()))
        {
            return true;
        }
    }

    // Check Unix absolute kernel/auth prefixes, stripping macOS APFS firmlink
    // mount `/System/Volumes/Data` and optional `/private` alias first.
    if has_root && !has_prefix {
        let mut stripped = normal_parts;
        if stripped.len() >= 3
            && stripped[0] == "system"
            && stripped[1] == "volumes"
            && stripped[2] == "data"
        {
            stripped = &stripped[3..];
        }
        if stripped.first().map(String::as_str) == Some("private") {
            stripped = &stripped[1..];
        }
        for prefix in DENIED_UNIX_PREFIXES {
            if stripped.len() >= prefix.len()
                && stripped[..prefix.len()]
                    .iter()
                    .map(String::as_str)
                    .eq(prefix.iter().copied())
            {
                return true;
            }
        }
    }

    false
}

fn path_starts_with_dir(path: &Path, dir: &Path) -> bool {
    if cfg!(any(windows, target_os = "macos")) {
        let (pr, pp, pparts) = tokenize_lower(path);
        let (dr, dp, dparts) = tokenize_lower(dir);
        pr == dr && pp == dp && pparts.len() >= dparts.len() && pparts[..dparts.len()] == dparts[..]
    } else {
        path.starts_with(dir)
    }
}

fn baku_protected_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for raw in [
        ba_protocol::platform::config_dir(),
        ba_protocol::platform::state_dir(),
        ba_protocol::platform::runtime_dir(),
    ] {
        let norm = normalize_lexical(&strip_windows_verbatim(&raw));
        if narrow_root(&norm) {
            dirs.push(norm.clone());
        }
        if let Ok(canon) = fs::canonicalize(&raw) {
            let canon = normalize_lexical(&strip_windows_verbatim(&canon));
            if narrow_root(&canon) && !dirs.contains(&canon) {
                dirs.push(canon);
            }
        }
    }
    dirs
}

/// Returns `true` if `path` matches the sensitive credential/secret/system denylist
/// or resides inside Baku's own config/state/runtime directories.
pub fn is_denied_path(path: &Path) -> bool {
    if is_denied_lexical(path) {
        return true;
    }
    let norm = normalize_lexical(&strip_windows_verbatim(path));
    baku_protected_dirs()
        .iter()
        .any(|dir| path_starts_with_dir(&norm, dir))
}

/// Inspect a failing path and its symlink chains (including dangling links) so
/// a symlink pointing into a sensitive directory ALWAYS returns
/// `ASSET_OUTSIDE_ROOT` rather than leaking existence via `MISSING_DATA`.
fn check_dangling_or_ancestor_denied(raw_path: &Path) -> Option<PathBuf> {
    let mut current = raw_path.to_path_buf();
    for _ in 0..MAX_SYMLINK_HOPS {
        if is_denied_path(&current) {
            return Some(current);
        }
        // Check direct symlink at `current`.
        if let Ok(target) = fs::read_link(&current) {
            let next = if target.is_absolute() {
                target
            } else {
                current.parent().unwrap_or(Path::new("")).join(target)
            };
            if is_denied_path(&next) {
                return Some(next);
            }
            if let Ok(canon) = fs::canonicalize(&next)
                && is_denied_path(&canon)
            {
                return Some(canon);
            }
            current = next;
            continue;
        }
        // Walk ancestors from deepest to shallowest: check both `read_link`
        // (for dangling directory symlinks) and `canonicalize` (for live ones).
        let mut followed_ancestor = false;
        for ancestor in current.ancestors().skip(1) {
            if let Ok(target) = fs::read_link(ancestor) {
                let resolved_anc = if target.is_absolute() {
                    target
                } else {
                    ancestor.parent().unwrap_or(Path::new("")).join(target)
                };
                let rest = current.strip_prefix(ancestor).unwrap_or(Path::new(""));
                let next = resolved_anc.join(rest);
                if is_denied_path(&resolved_anc) || is_denied_path(&next) {
                    return Some(next);
                }
                current = next;
                followed_ancestor = true;
                break;
            }
            if let Ok(anc_canon) = fs::canonicalize(ancestor) {
                let anc_canon = strip_windows_verbatim(&anc_canon);
                if is_denied_path(&anc_canon) {
                    return Some(anc_canon);
                }
                if let Ok(rest) = current.strip_prefix(ancestor) {
                    let combined = anc_canon.join(rest);
                    if is_denied_path(&combined) {
                        return Some(combined);
                    }
                }
                break;
            }
        }
        if !followed_ancestor {
            break;
        }
    }
    None
}

/// Validate a resolved Home asset path against the sensitive-path denylist,
/// both lexically AND after `canonicalize()` so symlinks can NEVER bypass it.
///
/// Calls `fs::canonicalize(raw_path)` directly (BEFORE lexical `..` collapsing)
/// so POSIX/Blender symlink-before-`..` semantics match 100%.
///
/// When `require_file` is `true`, verifies the canonical target is a non-empty
/// regular file (rejecting directories, FIFOs, sockets and device nodes).
/// When `require_file` is `false`, verifies the canonical target is a directory.
pub fn check_home_asset(raw_path: &Path, require_file: bool) -> Result<PathBuf, ExportError> {
    if !raw_path.is_absolute() {
        return Err(ExportError::denied(raw_path));
    }
    let lexical = normalize_lexical(raw_path);
    if is_denied_path(raw_path) || is_denied_path(&lexical) {
        return Err(ExportError::denied(lexical));
    }
    match fs::canonicalize(raw_path) {
        Ok(canonical) => {
            let canonical = strip_windows_verbatim(&canonical);
            if is_denied_path(&canonical) {
                return Err(if canonical != lexical {
                    ExportError::denied_symlink(lexical, canonical)
                } else {
                    ExportError::denied(canonical)
                });
            }
            let meta = fs::metadata(&canonical).map_err(|e| {
                ExportError::missing_path(format!("cannot inspect file: {e}"), lexical.clone())
            })?;
            if require_file {
                if !meta.is_file() {
                    return Err(ExportError::denied(lexical));
                }
                if meta.len() == 0 {
                    return Err(ExportError::missing_path("file is empty", lexical.clone()));
                }
            } else if !meta.is_dir() {
                return Err(ExportError::missing_path(
                    "target is not a directory",
                    lexical.clone(),
                ));
            }
            Ok(canonical)
        }
        Err(err) => {
            if let Some(target) = check_dangling_or_ancestor_denied(raw_path) {
                return Err(ExportError::denied_symlink(lexical, target));
            }
            if err.kind() == ErrorKind::PermissionDenied {
                return Err(ExportError::denied(lexical));
            }
            let cause = if err.kind() == ErrorKind::NotFound {
                "file not found".to_owned()
            } else {
                format!("cannot resolve path: {err}")
            };
            Err(ExportError::missing_path(cause, lexical))
        }
    }
}

/// Query the kernel's actual resolved path for an already-opened file descriptor
/// or handle so a TOCTOU swap of any parent directory component cannot redirect
/// the open into a sensitive directory.
fn verified_handle_path(file: &File) -> Option<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd())).ok()
    }
    #[cfg(target_os = "macos")]
    {
        use std::ffi::CStr;
        use std::os::fd::AsRawFd;
        use std::os::unix::ffi::OsStrExt;
        let mut buf = [0u8; libc::PATH_MAX as usize];
        // SAFETY: `file` is a valid open descriptor and `buf` has length PATH_MAX.
        let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETPATH, buf.as_mut_ptr()) };
        if rc == -1 {
            return None;
        }
        let cstr = CStr::from_bytes_until_nul(&buf).ok()?;
        Some(PathBuf::from(std::ffi::OsStr::from_bytes(cstr.to_bytes())))
    }
    #[cfg(windows)]
    {
        use std::ffi::OsString;
        use std::os::windows::ffi::OsStringExt;
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{
            FILE_NAME_NORMALIZED, GetFinalPathNameByHandleW, VOLUME_NAME_DOS,
        };
        let handle = file.as_raw_handle();
        let flags = FILE_NAME_NORMALIZED | VOLUME_NAME_DOS;
        // SAFETY: `handle` is an open file handle owned by `file`.
        let needed = unsafe { GetFinalPathNameByHandleW(handle, std::ptr::null_mut(), 0, flags) };
        if needed == 0 {
            return None;
        }
        let mut buf = vec![0u16; needed as usize];
        // SAFETY: `buf` has capacity `needed` UTF-16 code units.
        let written = unsafe { GetFinalPathNameByHandleW(handle, buf.as_mut_ptr(), needed, flags) };
        if written == 0 || written >= needed {
            return None;
        }
        buf.truncate(written as usize);
        let raw = PathBuf::from(OsString::from_wide(&buf));
        Some(strip_windows_verbatim(&raw))
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        let _ = file;
        None
    }
}

/// Open a previously canonicalized and denylist-checked file safely against
/// both leaf AND parent-directory TOCTOU symlink swaps on Linux, macOS and
/// Windows.
pub fn open_verified_file(canonical: &Path, max_bytes: u64) -> Result<File, ExportError> {
    let canonical = strip_windows_verbatim(canonical);
    if !canonical.is_absolute() || is_denied_path(&canonical) {
        return Err(ExportError::denied(canonical));
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_OPEN_REPARSE_POINT: never follow a leaf symlink/junction on open.
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = opts.open(&canonical).map_err(|e| {
        if e.kind() == ErrorKind::PermissionDenied {
            ExportError::denied(&canonical)
        } else {
            ExportError::missing_path(format!("cannot open file: {e}"), canonical.clone())
        }
    })?;
    let meta = file.metadata().map_err(|e| {
        ExportError::missing_path(format!("cannot inspect file: {e}"), canonical.clone())
    })?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return Err(ExportError::denied(canonical));
        }
    }
    if !meta.is_file() {
        return Err(ExportError::denied(canonical));
    }
    // Re-verify the kernel-resolved path of the opened descriptor/handle to defeat
    // parent-directory symlink swaps between `check_home_asset` and `open`.
    let Some(actual) = verified_handle_path(&file) else {
        return Err(ExportError::denied(canonical));
    };
    if is_denied_path(&actual) {
        return Err(ExportError::denied_symlink(canonical, actual));
    }
    let len = meta.len();
    if len == 0 {
        return Err(ExportError::missing_path(
            "file is empty",
            canonical.clone(),
        ));
    }
    if len > max_bytes {
        return Err(ExportError::reason(TOO_LARGE));
    }
    Ok(file)
}

/// Sanitize a filename into a single portable component (no separators, no
/// control chars, no Windows reserved device stems, length <= 128).
pub fn sanitize_portable_filename(path: &Path) -> String {
    let raw = path
        .file_name()
        .map(|s| s.to_string_lossy())
        .unwrap_or_default();
    let mut cleaned: String = raw
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':' | '<' | '>' | '"' | '|' | '?' | '*') || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .collect();
    while cleaned.ends_with(['.', ' ']) {
        cleaned.pop();
    }
    if cleaned.is_empty() || cleaned == "." || cleaned == ".." {
        cleaned = "asset".to_owned();
    }
    if cleaned.len() > 128 {
        // Preserve extension when truncating so Blender recognizes file formats.
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| e.len() <= 16 && e.chars().all(|c| c.is_ascii_alphanumeric()))
            .map(|e| format!(".{e}"))
            .unwrap_or_default();
        let keep = 128usize.saturating_sub(ext.len());
        let mut cut = 0;
        for (i, ch) in cleaned.char_indices() {
            if i + ch.len_utf8() > keep {
                break;
            }
            cut = i + ch.len_utf8();
        }
        cleaned.truncate(cut);
        while cleaned.ends_with(['.', ' ']) {
            cleaned.pop();
        }
        if cleaned.is_empty() {
            cleaned = "asset".to_owned();
        }
        cleaned.push_str(&ext);
    }
    if !portable(&cleaned) {
        cleaned = format!("f_{cleaned}");
    }
    if !portable(&cleaned) {
        "asset.bin".to_owned()
    } else {
        cleaned
    }
}

/// Deterministic, host-path-free relative slot under `/in/linked/` for any
/// external asset. Hashes the canonical parent directory so sibling files from
/// the same folder colocate under `_ext/<dir_hash>/` without colliding across
/// distinct directories. Guaranteed to pass `ba_protocol::farm::linked::portable`.
pub fn external_slot(canonical: &Path) -> String {
    let dir = canonical.parent().unwrap_or(canonical);
    let hash = blake3::hash(dir.as_os_str().as_encoded_bytes());
    let hex = hash.to_hex();
    let leaf = sanitize_portable_filename(canonical);
    format!("_ext/{}/{leaf}", &hex[..16])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_errors_keep_local_owner_diagnostic() {
        let err = ExportError::missing_path("file not found", Path::new("/missing.ies"));
        assert_eq!(
            err.local_detail().as_deref(),
            Some("/missing.ies: file not found")
        );
        let err = err.with_missing_context(
            "light 'Point' node 'IES Texture' (IES profile)",
            "//../missing.ies",
            Some(Path::new("/missing.ies")),
        );
        assert_eq!(err.reason, MISSING_DATA);
        assert_eq!(
            err.local_detail().as_deref(),
            Some(
                "light 'Point' node 'IES Texture' (IES profile): '//../missing.ies' -> /missing.ies (file not found)"
            )
        );
        let denied =
            ExportError::denied("/secret/key").with_missing_context("image 'X'", "//x.png", None);
        assert_eq!(denied.reason, ASSET_OUTSIDE_ROOT);
        assert_eq!(denied.local_detail().as_deref(), Some("/secret/key"));
    }

    #[test]
    fn allows_regular_external_assets_and_system_fonts() {
        for allowed in [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/Library/Fonts/Arial.ttf",
            "/System/Volumes/Data/Library/Fonts/Arial.ttf",
            "/mnt/nas/studio/hdri/sky_4k.exr",
            "/home/artist/shared_assets/props/pistol.blend",
            r"C:\Windows\Fonts\arial.ttf",
            r"D:\Studio\Textures\brick_albedo.png",
        ] {
            assert!(
                !is_denied_path(Path::new(allowed)),
                "must allow regular asset: {allowed}"
            );
        }
    }

    #[test]
    fn denies_sensitive_credentials_and_system_paths() {
        for denied in [
            "/home/alice/.ssh/id_ed25519",
            "/home/alice/.SSH/id_rsa",
            "/Users/alice/.gnupg/private-keys-v1.d/key",
            "/Users/alice/.aws/credentials",
            "/home/alice/.kube/config",
            "/home/alice/.docker/config.json",
            "/home/alice/.netrc",
            r"C:\Users\alice\_netrc",
            "/home/alice/.npmrc",
            "/home/alice/.pypirc",
            "/home/alice/.git-credentials",
            "/home/alice/.config/git/credentials",
            "/home/alice/.config/baku/farm-policy.json",
            "/home/alice/.local/state/baku/farm/identity.key",
            "/home/alice/.local/share/keyrings/login.keyring",
            "/home/alice/.baku/sockets/default.sock",
            r"C:\Users\alice\.ssh\id_ed25519",
            r"C:\Users\alice\AppData\Local\baku\farm\identity.key",
            r"C:\Users\alice\AppData\Roaming\baku\config.json",
            r"C:\Users\alice\AppData\Roaming\gnupg\secring.gpg",
            "/Users/alice/Library/Application Support/baku/state.json",
            "/Users/alice/Library/Keychains/login.keychain-db",
            "/proc/self/environ",
            "/sys/class/dmi/id/product_uuid",
            "/dev/zero",
            "/etc/shadow",
            "/etc/shadow-",
            "/etc/gshadow",
            "/etc/gshadow-",
            "/etc/sudoers",
            "/etc/sudoers.d/admin",
            "/etc/security/limits.conf",
            "/etc/ssh/ssh_host_ed25519_key",
            "/private/etc/shadow",
            "/private/var/db/dslocal/nodes/Default/users/root.plist",
            "/var/db/dslocal/nodes/Default/users/root.plist",
            "/System/Volumes/Data/private/var/db/dslocal/nodes/Default/users/root.plist",
            "/System/Volumes/Data/private/etc/sudoers",
            "/System/Volumes/Data/private/etc/ssh/ssh_host_ed25519_key",
            "/System/Volumes/Data/private/etc/master.passwd",
        ] {
            assert!(
                is_denied_path(Path::new(denied)),
                "must deny sensitive path: {denied}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlink_and_dangling_and_toctou_parent_swap_are_hard_denied() {
        use std::os::unix::fs::symlink;
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let ssh = root.join(".ssh");
        fs::create_dir(&ssh).unwrap();
        let key = ssh.join("id_ed25519");
        fs::write(&key, b"PRIVATE KEY").unwrap();

        let direct_link = root.join("innocent_texture.png");
        symlink(&key, &direct_link).unwrap();
        let err = check_home_asset(&direct_link, true).unwrap_err();
        assert_eq!(err.reason, ASSET_OUTSIDE_ROOT);
        assert_eq!(err.offending_path.as_deref(), Some(direct_link.as_path()));
        assert_eq!(err.resolved_target.as_deref(), Some(key.as_path()));

        // Dangling direct symlink pointing into `.ssh` MUST return ASSET_OUTSIDE_ROOT,
        // never MISSING_DATA (no secret-file existence oracle).
        let dangling = root.join("dangling.png");
        symlink(ssh.join("nonexistent_key"), &dangling).unwrap();
        let err = check_home_asset(&dangling, true).unwrap_err();
        assert_eq!(err.reason, ASSET_OUTSIDE_ROOT);

        // Symlinked directory + `..` traversal into `.ssh` MUST be caught via raw canonicalize.
        let sub_in_ssh = ssh.join("sub");
        fs::create_dir(&sub_in_ssh).unwrap();
        let dir_sub_link = root.join("sub_link");
        symlink(&sub_in_ssh, &dir_sub_link).unwrap();
        let tricky = dir_sub_link.join("..").join("id_ed25519");
        let err = check_home_asset(&tricky, true).unwrap_err();
        assert_eq!(err.reason, ASSET_OUTSIDE_ROOT);

        let dir_link = root.join("textures");
        symlink(&ssh, &dir_link).unwrap();
        let via_dir = dir_link.join("id_ed25519");
        let err = check_home_asset(&via_dir, true).unwrap_err();
        assert_eq!(err.reason, ASSET_OUTSIDE_ROOT);

        // Even a non-existent file through a symlinked `.ssh` dir is denied, not missing_data.
        let missing_in_ssh = dir_link.join("nonexistent");
        let err = check_home_asset(&missing_in_ssh, true).unwrap_err();
        assert_eq!(err.reason, ASSET_OUTSIDE_ROOT);

        // Simulated TOCTOU parent-directory symlink swap before `open_verified_file`:
        // `swapped/id_ed25519` points via a swapped parent dir symlink into `.ssh/id_ed25519`.
        let swapped = root.join("swapped");
        symlink(&ssh, &swapped).unwrap();
        let err = open_verified_file(&swapped.join("id_ed25519"), 1024).unwrap_err();
        assert_eq!(err.reason, ASSET_OUTSIDE_ROOT);

        // A regular external file outside any project root is allowed & opens cleanly!
        let regular = root.join("fonts/DejaVuSans.ttf");
        fs::create_dir_all(regular.parent().unwrap()).unwrap();
        fs::write(&regular, b"TTFDATA").unwrap();
        let canon = check_home_asset(&regular, true).unwrap();
        assert_eq!(canon, regular);
        assert!(open_verified_file(&canon, 1024).is_ok());
        let slot = external_slot(&canon);
        assert!(slot.starts_with("_ext/"));
        assert!(slot.ends_with("/DejaVuSans.ttf"));
        assert!(portable(&slot));
    }

    #[test]
    fn external_slots_are_always_portable_and_collision_free() {
        let a = external_slot(Path::new("/mnt/nas/a/tex.png"));
        let b = external_slot(Path::new("/mnt/nas/b/tex.png"));
        assert_ne!(a, b);
        assert!(portable(&a));
        assert!(portable(&b));
        // Sibling files in the same directory share the same `_ext/<dir_hash>/` directory.
        let f1 = external_slot(Path::new("/mnt/nas/vdb/smoke_0001.vdb"));
        let f2 = external_slot(Path::new("/mnt/nas/vdb/smoke_0002.vdb"));
        assert_eq!(
            f1.rsplit_once('/').unwrap().0,
            f2.rsplit_once('/').unwrap().0
        );
        let reserved = external_slot(Path::new("/tmp/CON.png"));
        assert!(portable(&reserved));
        let weird = external_slot(Path::new("/tmp/bad:name?.exr"));
        assert!(portable(&weird));
        assert!(weird.ends_with(".exr"));
    }
}
