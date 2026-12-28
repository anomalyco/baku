//! Generic Native Extension API (`ba-ext` v2, `abi_version = 2`).
//!
//! 100% domain-agnostic host loader, TOML manifest discovery, packed little-endian
//! binary codecs (`BPN2`, `BOV1`, `BVE1`, `BEV2`, `BLV2`), and `dlopen` C ABI bridge.
//! Version 3 evaluator output, actor inputs and libraries live in [`crate::eval_v3`].
//! Zero JSON on hot paths, wire frames, manifests, state slots, panels, overlays, or evals.

use crate::eval_v3::{
    ApplyResult, ChannelKind, LibraryItem, decode_apply, decode_library,
};
use libloading::Library;
use serde::Deserialize;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, CString, c_char, c_void};
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use thiserror::Error;

pub const BA_EXT_ABI_VERSION: u32 = 2;
/// Pure-Blood shared-library entry point ABI (ba_ext_init_blood).
pub const BA_EXT_BLOOD_ABI_VERSION: u32 = 3;

pub const MAGIC_PANEL_V2: u32 = 0x324E_5042; // "BPN2"
pub const MAGIC_OVERLAY_V1: u32 = 0x3156_4F42; // "BOV1"
pub const MAGIC_EVAL_V2: u32 = 0x3256_4542; // "BEV2"
pub const MAGIC_OVERLAY_EVT_V1: u32 = 0x3145_5642; // "BVE1"
pub const MAGIC_EXT_LIST_V2: u32 = 0x3256_4C42; // "BLV2"

pub const BA_EXT_OK: i32 = 0;
pub const BA_EXT_ERR_INVALID_ARG: i32 = 1;
pub const BA_EXT_ERR_INVALID_HANDLE: i32 = 2;
pub const BA_EXT_ERR_BUFFER_TOO_SMALL: i32 = 3;
pub const BA_EXT_ERR_IO: i32 = 4;
pub const BA_EXT_ERR_ENGINE: i32 = 5;
pub const BA_EXT_ERR_PANIC: i32 = 6;
pub const BA_EXT_ERR_VALIDATION: i32 = 7;
pub const BA_EXT_ERR_NOT_FOUND: i32 = 8;

pub const BA_EXT_OP_MUTATES_SCENE: u32 = 1 << 0;
pub const BA_EXT_OP_DETERMINISTIC: u32 = 1 << 1;
pub const BA_EXT_OP_UNDOABLE: u32 = 1 << 2;

pub const BA_EXT_EVAL_OUTPUTS_MESH: u32 = 1 << 0;
pub const BA_EXT_EVAL_OUTPUTS_BONES: u32 = 1 << 1;
pub const BA_EXT_EVAL_OUTPUTS_EXPORT: u32 = 1 << 2;

/// Run an actor's setup callback again whenever its state changes.
pub const BA_EXT_ACTOR_SETUP_ON_STATE: u32 = 1 << 0;

pub const ENV_BA_EXTENSIONS_DIR: &str = "BA_EXTENSIONS_DIR";

#[derive(Debug, Error)]
pub enum NativeExtError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("TOML manifest parse error in {path}: {message}")]
    ManifestParse { path: PathBuf, message: String },
    #[error("invalid manifest {path}: {message}")]
    InvalidManifest { path: PathBuf, message: String },
    #[error("path confinement violation: {0}")]
    PathConfinement(String),
    #[error("failed to load shared library {path}: {message}")]
    LoadLibrary { path: PathBuf, message: String },
    #[error("missing required symbol '{symbol}' in {path}")]
    MissingSymbol { path: PathBuf, symbol: String },
    #[error("ABI mismatch in {path}: expected abi_version={expected}, got {actual}")]
    AbiMismatch {
        path: PathBuf,
        expected: u32,
        actual: u32,
    },
    #[error("descriptor struct_size too small in {path}: minimum {min}, got {actual}")]
    StructSizeTooSmall {
        path: PathBuf,
        min: usize,
        actual: u32,
    },
    #[error("extension '{ext_id}' returned null descriptor or invalid UTF-8 metadata: {detail}")]
    InvalidDescriptor { ext_id: String, detail: String },
    #[error("duplicate registration for {kind} '{name}'")]
    Duplicate { kind: &'static str, name: String },
    #[error("{kind} '{name}' not found")]
    NotFound { kind: &'static str, name: String },
    #[error("extension call '{target}' failed with status {status}: {detail}")]
    CallFailed {
        target: String,
        status: i32,
        detail: String,
    },
    #[error("extension call '{target}' trapped (code {code}): {detail}")]
    Trapped {
        target: String,
        code: i32,
        detail: String,
    },
    #[error("extension call '{target}' panicked across FFI boundary")]
    Panicked { target: String },
    #[error("invalid binary payload ({format}): {detail}")]
    InvalidBinary { format: &'static str, detail: String },
}

pub type NativeExtResult<T> = Result<T, NativeExtError>;

// =============================================================================
// 1. TOML Manifest (`extension.toml`) & Extension Discovery (Zero JSON!)
// =============================================================================

#[derive(Debug, Clone, Deserialize)]
pub struct ExtensionHeaderToml {
    #[serde(default)]
    pub schema: Option<String>,
    pub id: String,
    pub version: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub license: Option<String>,
    #[serde(default)]
    pub repository: Option<String>,
    #[serde(default)]
    pub homepage: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub commit: Option<String>,
    #[serde(default)]
    pub releases: BTreeMap<String, String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct NativeSectionToml {
    #[serde(default, alias = "abi")]
    pub abi_version: Option<u32>,
    #[serde(default, alias = "library_name")]
    pub library: Option<String>,
    #[serde(default)]
    pub entry: Option<String>,
    #[serde(default)]
    pub c_header: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct BloodSectionToml {
    #[serde(default, alias = "package_name")]
    pub package: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub version: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct CapabilitiesSectionToml {
    #[serde(default)]
    pub ops: Vec<String>,
    #[serde(default)]
    pub state_slots: Vec<String>,
    #[serde(default)]
    pub evaluators: Vec<String>,
    #[serde(default)]
    pub panels: Vec<String>,
    #[serde(default)]
    pub overlays: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawExtensionToml {
    pub extension: ExtensionHeaderToml,
    #[serde(default)]
    pub native: Option<NativeSectionToml>,
    #[serde(default)]
    pub runtime: Option<NativeSectionToml>,
    #[serde(default)]
    pub blood: Option<BloodSectionToml>,
    #[serde(default)]
    pub capabilities: CapabilitiesSectionToml,
    #[serde(default)]
    pub releases: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct NativeExtManifest {
    pub id: String,
    pub version: String,
    pub name: String,
    pub summary: String,
    pub abi_version: u32,
    pub library_name: String,
    pub entry: Option<String>,
    pub repository: Option<String>,
    pub homepage: Option<String>,
    pub source: Option<String>,
    pub commit: Option<String>,
    pub releases: BTreeMap<String, String>,
    pub manifest_path: PathBuf,
    pub root_dir: PathBuf,
    pub library_path: Option<PathBuf>,
    pub blood_package: Option<BloodPackageSpec>,
    pub capabilities: CapabilitiesSectionToml,
}

#[derive(Debug, Clone)]
pub struct BloodPackageSpec {
    pub package_name: String,
    pub package_dir: PathBuf,
}

/// Ensure `rel` is a clean relative path that does not escape `root`.
fn confine_relative(root: &Path, rel: &str) -> NativeExtResult<PathBuf> {
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return Err(NativeExtError::PathConfinement(format!(
            "manifest path '{rel}' must be relative"
        )));
    }
    for comp in rel_path.components() {
        if matches!(
            comp,
            std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_)
        ) {
            return Err(NativeExtError::PathConfinement(format!(
                "manifest path '{rel}' escapes extension root"
            )));
        }
    }
    Ok(root.join(rel_path))
}

/// Canonical short target triple for this host, e.g. `linux-x86_64`,
/// `macos-aarch64`, or `windows-x86_64`.
pub fn host_target_triple() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

/// Shared-library `(prefix, extension)` for a short target triple such as
/// `linux-x86_64`, `macos-aarch64`, or `windows-x86_64`.
pub fn target_dll_affixes(target: &str) -> Option<(&'static str, &'static str)> {
    let os = target.split('-').next()?;
    match os {
        "linux" | "freebsd" | "netbsd" | "openbsd" | "android" => Some(("lib", "so")),
        "macos" | "darwin" | "ios" => Some(("lib", "dylib")),
        "windows" => Some(("", "dll")),
        _ => None,
    }
}

/// Candidate shared-library filenames for `lib_name` on `target`.
pub fn target_lib_filenames(lib_name: &str, target: &str) -> Vec<String> {
    let Some((prefix, ext)) = target_dll_affixes(target) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if lib_name.ends_with(&format!(".{ext}")) {
        out.push(lib_name.to_owned());
    } else {
        let bare = lib_name.strip_prefix(prefix).unwrap_or(lib_name);
        out.push(format!("{prefix}{bare}.{ext}"));
        if prefix.is_empty() {
            let stripped = bare.strip_prefix("lib").unwrap_or(bare);
            let alt = format!("{stripped}.{ext}");
            if !out.contains(&alt) {
                out.push(alt);
            }
        }
    }
    out
}

/// Resolve a compiled native library inside `root` for an arbitrary `target`
/// triple (e.g. inspecting a prebuilt `linux-x86_64` extension dir from macOS).
///
/// When `target` matches the host, generic build/output subdirectories (`""`,
/// `lib/`, `bin/`, `.blood/out/`, `target/release/`, `target/debug/`) are also
/// searched in addition to `lib/<target>/` and `bin/<target>/`. When `target`
/// differs from the host, `lib/<target>/`, `bin/<target>/`, and (if the target
/// OS has a distinct DLL extension from the host or `allow_generic` is true)
/// generic subdirectories are searched.
pub fn resolve_library_path_for_target(
    root: &Path,
    lib_name: &str,
    target: &str,
    allow_generic: bool,
) -> NativeExtResult<Option<PathBuf>> {
    let Some((_, ext)) = target_dll_affixes(target) else {
        return Ok(None);
    };
    let is_host = target == host_target_triple();
    if lib_name.contains('/') || lib_name.contains('\\') {
        let p = confine_relative(root, lib_name)?;
        let matches_ext = p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case(ext));
        if p.is_file() && matches_ext && (is_host || allow_generic) {
            return Ok(Some(p));
        }
        return Ok(None);
    }
    let names = target_lib_filenames(lib_name, target);
    let mut subdirs = vec![
        PathBuf::from("lib").join(target),
        PathBuf::from("bin").join(target),
        PathBuf::from(target),
    ];
    if is_host || allow_generic {
        subdirs.extend([
            PathBuf::new(),
            PathBuf::from("lib"),
            PathBuf::from("bin"),
            PathBuf::from(".blood").join("out"),
            PathBuf::from("target").join("release"),
            PathBuf::from("target").join("debug"),
        ]);
    }
    for sub in &subdirs {
        for fname in &names {
            let cand = if sub.as_os_str().is_empty() {
                root.join(fname)
            } else {
                root.join(sub).join(fname)
            };
            if cand.is_file() {
                return Ok(Some(fs::canonicalize(&cand).unwrap_or(cand)));
            }
        }
    }
    Ok(None)
}

/// Locate a Blood source entry point inside an extension directory, if it can
/// be compiled with `blood build --release --emit cdylib`.
pub fn blood_entry_for_dir(root: &Path, manifest: &NativeExtManifest) -> Option<PathBuf> {
    if let Some(entry) = manifest.entry.as_deref().map(str::trim).filter(|s| !s.is_empty())
        && entry.ends_with(".blood")
        && let Ok(p) = confine_relative(root, entry)
        && p.is_file()
    {
        return Some(p);
    }
    let candidates = [
        root.join("package.blood"),
        root.join("src").join("lib.blood"),
        root.join("lib.blood"),
        root.join("src").join("main.blood"),
        root.join("main.blood"),
        root.join("blood").join("package.blood"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

/// Probe whether a shared library can be dynamically loaded on this host without
/// invoking `ba_ext_init`. Returns the full, unredacted loader error on failure.
///
/// On Unix this opens with `RTLD_NOW | RTLD_LOCAL` so missing `GLIBC_*` symbol
/// versions, missing dependencies, and wrong-architecture or corrupt headers
/// fail immediately. The handle is intentionally kept pinned because Blood
/// cdylibs register thread-local destructors that must not be unmapped on
/// `dlclose`.
pub fn probe_library_loadable(lib_path: &Path) -> Result<(), String> {
    let canonical = fs::canonicalize(lib_path).unwrap_or_else(|_| lib_path.to_path_buf());
    #[cfg(unix)]
    {
        use libloading::os::unix::{Library as UnixLibrary, RTLD_LOCAL, RTLD_NOW};
        // SAFETY: probes dynamic-linker loadability and eager symbol/version
        // resolution without calling `ba_ext_init`; kept mapped for TLS dtors.
        let lib = unsafe { UnixLibrary::open(Some(&canonical), RTLD_NOW | RTLD_LOCAL) }
            .map_err(|e| e.to_string())?;
        std::mem::forget(lib);
        Ok(())
    }
    #[cfg(not(unix))]
    {
        // SAFETY: probes dynamic-linker loadability without calling `ba_ext_init`.
        let lib = unsafe { Library::new(&canonical) }.map_err(|e| e.to_string())?;
        drop(lib);
        Ok(())
    }
}

fn resolve_library_path(root: &Path, lib_name: &str) -> NativeExtResult<Option<PathBuf>> {
    resolve_library_path_for_target(root, lib_name, &host_target_triple(), true)
}

pub fn parse_manifest_toml(manifest_path: &Path) -> NativeExtResult<NativeExtManifest> {
    let text = fs::read_to_string(manifest_path).map_err(|source| NativeExtError::Io {
        path: manifest_path.to_path_buf(),
        source,
    })?;
    let raw: RawExtensionToml =
        toml::from_str(&text).map_err(|e| NativeExtError::ManifestParse {
            path: manifest_path.to_path_buf(),
            message: e.to_string(),
        })?;
    if raw.extension.id.trim().is_empty() {
        return Err(NativeExtError::InvalidManifest {
            path: manifest_path.to_path_buf(),
            message: "extension.id must not be empty".to_owned(),
        });
    }
    let native_sec = raw
        .native
        .as_ref()
        .or(raw.runtime.as_ref())
        .ok_or_else(|| NativeExtError::InvalidManifest {
            path: manifest_path.to_path_buf(),
            message: "missing [native] or [runtime] section".to_owned(),
        })?;
    let abi_version = native_sec.abi_version.unwrap_or(0);
    if abi_version != BA_EXT_ABI_VERSION && abi_version != BA_EXT_BLOOD_ABI_VERSION {
        return Err(NativeExtError::AbiMismatch {
            path: manifest_path.to_path_buf(),
            expected: BA_EXT_ABI_VERSION,
            actual: abi_version,
        });
    }
    let lib_name = native_sec
        .library
        .as_deref()
        .or_else(|| {
            raw.runtime
                .as_ref()
                .and_then(|r| r.library.as_deref())
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| NativeExtError::InvalidManifest {
            path: manifest_path.to_path_buf(),
            message: "missing native.library / runtime.library_name".to_owned(),
        })?
        .to_owned();

    let canonical_manifest = fs::canonicalize(manifest_path).unwrap_or_else(|_| manifest_path.to_path_buf());
    let root_dir = canonical_manifest
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let library_path = resolve_library_path(&root_dir, &lib_name)?;

    let blood_package = if let Some(b) = &raw.blood {
        if let Some(pkg) = b.package.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let rel = b.path.as_deref().unwrap_or("blood");
            let pkg_dir = confine_relative(&root_dir, rel)?;
            if pkg_dir.join("package.blood").is_file() {
                Some(BloodPackageSpec {
                    package_name: pkg.to_owned(),
                    package_dir: fs::canonicalize(&pkg_dir).unwrap_or(pkg_dir),
                })
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let mut releases = raw.releases;
    releases.extend(raw.extension.releases);
    let clean_opt = |v: Option<String>| v.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());

    Ok(NativeExtManifest {
        id: raw.extension.id.clone(),
        version: raw.extension.version.clone(),
        name: raw.extension.name.unwrap_or_else(|| raw.extension.id.clone()),
        summary: raw.extension.summary.unwrap_or_default(),
        abi_version,
        library_name: lib_name,
        entry: clean_opt(native_sec.entry.clone()),
        repository: clean_opt(raw.extension.repository),
        homepage: clean_opt(raw.extension.homepage),
        source: clean_opt(raw.extension.source),
        commit: clean_opt(raw.extension.commit),
        releases,
        manifest_path: canonical_manifest,
        root_dir,
        library_path,
        blood_package,
        capabilities: raw.capabilities,
    })
}

/// Default extension search directories:
/// 1. `extra_dirs` (caller-supplied)
/// 2. `$BA_EXTENSIONS_DIR` (OS path-list separated)
/// 3. `$BAKU_EXTENSIONS` / `$BAKU_SESSION_EXTENSIONS`
/// 4. `<project_dir>/.baku/extensions` (if `project_dir` is Some)
/// 5. `$XDG_DATA_HOME/baku/extensions` or `~/.local/share/baku/extensions`
pub fn default_search_dirs(extra_dirs: &[PathBuf], project_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !p.as_os_str().is_empty() && !dirs.contains(&p) {
            dirs.push(p);
        }
    };
    for d in extra_dirs {
        push_unique(d.clone());
    }
    if let Some(val) = std::env::var_os(ENV_BA_EXTENSIONS_DIR) {
        for p in std::env::split_paths(&val) {
            push_unique(p);
        }
    }
    for env_key in ["BAKU_EXTENSIONS", "BAKU_SESSION_EXTENSIONS"] {
        if let Some(val) = std::env::var_os(env_key).filter(|v| !v.is_empty()) {
            for p in std::env::split_paths(&val) {
                push_unique(p);
            }
        }
    }
    if let Some(proj) = project_dir {
        push_unique(proj.join(".baku").join("extensions"));
    }
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        push_unique(PathBuf::from(xdg).join("baku").join("extensions"));
    } else if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        push_unique(
            PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("baku")
                .join("extensions"),
        );
    }
    dirs
}

/// Discover all abi_version 2 or 3 native extension.toml manifests across search dirs.
/// Returns `(manifests, diagnostics)` so malformed manifests are never silently swallowed.
pub fn discover_manifests(
    extra_dirs: &[PathBuf],
    project_dir: Option<&Path>,
) -> (Vec<NativeExtManifest>, Vec<NativeExtError>) {
    let dirs = default_search_dirs(extra_dirs, project_dir);
    let mut found: Vec<NativeExtManifest> = Vec::new();
    let mut errors: Vec<NativeExtError> = Vec::new();
    let mut seen_ids: BTreeMap<String, PathBuf> = BTreeMap::new();

    let mut inspect_manifest = |path: PathBuf| {
        if !path.is_file() {
            return;
        }
        match parse_manifest_toml(&path) {
            Ok(m) => {
                if !seen_ids.contains_key(&m.id) {
                    seen_ids.insert(m.id.clone(), m.manifest_path.clone());
                    found.push(m);
                }
            }
            Err(e) => errors.push(e),
        }
    };

    for dir in dirs {
        if !dir.is_dir() {
            continue;
        }
        let direct = dir.join("extension.toml");
        if direct.is_file() {
            inspect_manifest(direct);
            continue;
        }
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        let mut children: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
        children.sort();
        for child in children {
            if child.is_dir() {
                let sub = child.join("extension.toml");
                if sub.is_file() {
                    inspect_manifest(sub);
                }
            }
        }
    }
    (found, errors)
}

/// A confined sub-topic guide file (`guides/<topic>.md`) inside an installed extension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtensionSubGuide {
    /// Lowercase ASCII topic slug derived from the `.md` file stem.
    pub topic: String,
    /// Canonical path to the sub-guide file on disk (confined within the extension root).
    pub path: PathBuf,
}

/// A guide file (`GUIDE.md` or `guide.md`) provided by an installed extension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtensionGuide {
    /// Canonical extension ID from `extension.toml` (`[extension].id`), or the
    /// directory name when no `extension.toml` provides one.
    pub id: String,
    /// Directory name holding the extension (usable as an unambiguous alias).
    pub dir_name: String,
    /// First non-empty line of the guide (with leading Markdown `#` stripped),
    /// falling back to `[extension].summary` when the guide has no text.
    pub summary: String,
    /// Canonical path to the extension's root directory on disk.
    pub root_dir: PathBuf,
    /// Canonical path to the guide file on disk.
    pub path: PathBuf,
    /// Sorted, root-confined `guides/*.md` sub-topic files (empty when absent).
    pub subguides: Vec<ExtensionSubGuide>,
}

#[derive(Debug, Deserialize)]
struct GuideManifestToml {
    extension: GuideHeaderToml,
}

#[derive(Debug, Deserialize)]
struct GuideHeaderToml {
    #[serde(default)]
    id: String,
    #[serde(default)]
    summary: Option<String>,
}

fn find_confined_guide_file(ext_dir: &Path) -> Option<(PathBuf, PathBuf)> {
    let canonical_root = fs::canonicalize(ext_dir).ok()?;
    for candidate in ["GUIDE.md", "guide.md"] {
        let path = ext_dir.join(candidate);
        if !path.is_file() {
            continue;
        }
        let Ok(canonical) = fs::canonicalize(&path) else {
            continue;
        };
        if canonical.starts_with(&canonical_root) && canonical.is_file() {
            return Some((canonical_root, canonical));
        }
    }
    None
}

fn read_guide_manifest_header(ext_dir: &Path) -> (Option<String>, String) {
    let manifest_path = ext_dir.join("extension.toml");
    let Ok(text) = fs::read_to_string(&manifest_path) else {
        return (None, String::new());
    };
    let Ok(raw) = toml::from_str::<GuideManifestToml>(&text) else {
        return (None, String::new());
    };
    let id = raw.extension.id.trim();
    let id = (!id.is_empty()).then(|| id.to_owned());
    let summary = raw
        .extension
        .summary
        .map(|s| s.trim().to_owned())
        .unwrap_or_default();
    (id, summary)
}

fn extract_guide_summary(text: &str, fallback: &str) -> String {
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let stripped = trimmed.trim_start_matches('#').trim();
        if !stripped.is_empty() {
            return stripped.to_owned();
        }
    }
    fallback.trim().to_owned()
}

fn inspect_extension_guide_dir(ext_dir: &Path) -> Option<ExtensionGuide> {
    let (root_dir, guide_path) = find_confined_guide_file(ext_dir)?;
    let text = fs::read_to_string(&guide_path).ok()?;
    let dir_name = ext_dir
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned)
        .or_else(|| {
            root_dir
                .file_name()
                .and_then(|n| n.to_str())
                .map(str::to_owned)
        })
        .unwrap_or_default();
    let (manifest_id, manifest_summary) = read_guide_manifest_header(ext_dir);
    let id = manifest_id.unwrap_or_else(|| dir_name.clone());
    if id.is_empty() {
        return None;
    }
    let summary = extract_guide_summary(&text, &manifest_summary);
    let subguides = discover_confined_subguides(ext_dir, &root_dir);
    Some(ExtensionGuide {
        id,
        dir_name,
        summary,
        root_dir,
        path: guide_path,
        subguides,
    })
}

/// Return `true` when `raw` is a safe single-segment topic slug (no `..`,
/// leading `.`, path separators, whitespace, or control characters).
pub fn is_safe_guide_topic_slug(raw: &str) -> bool {
    let s = raw.trim();
    !s.is_empty()
        && !s.starts_with('.')
        && !s.contains("..")
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn has_unsafe_topic_chars(raw: &str) -> bool {
    raw.contains("..") || raw.contains('/') || raw.contains('\\') || raw.contains('\0')
}

fn discover_confined_subguides(ext_dir: &Path, canonical_root: &Path) -> Vec<ExtensionSubGuide> {
    let guides_dir = ext_dir.join("guides");
    if !guides_dir.is_dir() {
        return Vec::new();
    }
    let Ok(canonical_guides) = fs::canonicalize(&guides_dir) else {
        return Vec::new();
    };
    if !canonical_guides.starts_with(canonical_root) || !canonical_guides.is_dir() {
        return Vec::new();
    }
    let Ok(rd) = fs::read_dir(&guides_dir) else {
        return Vec::new();
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
    entries.sort();
    let mut by_topic: BTreeMap<String, ExtensionSubGuide> = BTreeMap::new();
    for path in entries {
        let is_md = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("md"));
        if !is_md {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if !is_safe_guide_topic_slug(stem) {
            continue;
        }
        let Ok(canonical) = fs::canonicalize(&path) else {
            continue;
        };
        if !canonical.starts_with(canonical_root) || !canonical.is_file() {
            continue;
        }
        let topic = stem.to_ascii_lowercase();
        by_topic
            .entry(topic.clone())
            .or_insert(ExtensionSubGuide {
                topic,
                path: canonical,
            });
    }
    by_topic.into_values().collect()
}

/// Convert a Markdown heading into a lowercase ASCII hyphen-separated slug.
pub fn guide_heading_slug(heading: &str) -> String {
    let mut out = String::new();
    let mut need_dash = false;
    for ch in heading.chars() {
        if ch.is_ascii_alphanumeric() {
            if need_dash && !out.is_empty() {
                out.push('-');
            }
            out.push(ch.to_ascii_lowercase());
            need_dash = false;
        } else if !out.is_empty() {
            need_dash = true;
        }
    }
    out
}

fn parse_h2_heading(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("## ").or_else(|| line.strip_prefix("##\t"))?;
    let trimmed = rest.trim();
    (!trimmed.is_empty()).then_some(trimmed)
}

/// Extract top-level `## <Heading>` sections from a Markdown guide in document
/// order (ignoring lines inside fenced code blocks). Each section runs from its
/// `##` heading line up to the next `##` heading (or EOF), normalized to end
/// with a single `\n`.
pub fn extract_guide_sections(text: &str) -> Vec<(String, String)> {
    let mut sections: Vec<(String, String)> = Vec::new();
    let mut in_fence = false;
    let mut current_heading: Option<String> = None;
    let mut current_lines: Vec<&str> = Vec::new();

    let flush = |heading: &mut Option<String>,
                 lines: &mut Vec<&str>,
                 out: &mut Vec<(String, String)>| {
        if let Some(h) = heading.take() {
            while lines.last().is_some_and(|l| l.trim().is_empty()) {
                lines.pop();
            }
            let mut body = lines.join("\n");
            body.push('\n');
            out.push((h, body));
            lines.clear();
        }
    };

    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
        }
        if !in_fence && let Some(heading) = parse_h2_heading(line) {
            flush(&mut current_heading, &mut current_lines, &mut sections);
            current_heading = Some(heading.to_owned());
            current_lines.push(line);
        } else if current_heading.is_some() {
            current_lines.push(line);
        }
    }
    flush(&mut current_heading, &mut current_lines, &mut sections);
    sections
}

/// Find a `## <Heading>` section in `text` using ASCII case-insensitive exact,
/// prefix, or word matching. Rejects empty queries and path-traversal tokens.
pub fn find_guide_section(text: &str, query: &str) -> Option<String> {
    let q = query.trim();
    if q.is_empty() || has_unsafe_topic_chars(q) {
        return None;
    }
    let q_lower = q.to_ascii_lowercase();
    let q_slug = guide_heading_slug(q);
    if q_slug.is_empty() {
        return None;
    }
    let sections = extract_guide_sections(text);
    if let Some((_, body)) = sections.iter().find(|(h, _)| {
        h.to_ascii_lowercase() == q_lower || guide_heading_slug(h) == q_slug
    }) {
        return Some(body.clone());
    }
    if let Some((_, body)) = sections.iter().find(|(h, _)| {
        h.to_ascii_lowercase().starts_with(&q_lower)
            || guide_heading_slug(h).starts_with(&q_slug)
    }) {
        return Some(body.clone());
    }
    sections
        .into_iter()
        .find(|(h, _)| {
            guide_heading_slug(h)
                .split('-')
                .any(|word| word == q_slug || word.starts_with(&q_slug))
        })
        .map(|(_, body)| body)
}

/// List sorted, deduplicated sub-topic names for `guide`: `guides/*.md` stems
/// when present, otherwise slugified `##` headings from `body`.
pub fn guide_topic_names(guide: &ExtensionGuide, body: &str) -> Vec<String> {
    if !guide.subguides.is_empty() {
        return guide.subguides.iter().map(|s| s.topic.clone()).collect();
    }
    let mut names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for (heading, _) in extract_guide_sections(body) {
        let slug = guide_heading_slug(&heading);
        if !slug.is_empty() {
            names.insert(slug);
        }
    }
    names.into_iter().collect()
}

/// Find a confined `guides/<topic>.md` sub-guide by safe, ASCII case-insensitive slug.
pub fn find_subguide<'a>(
    guide: &'a ExtensionGuide,
    topic: &str,
) -> Option<&'a ExtensionSubGuide> {
    if !is_safe_guide_topic_slug(topic) {
        return None;
    }
    let q = topic.trim();
    guide
        .subguides
        .iter()
        .find(|s| s.topic.eq_ignore_ascii_case(q))
}

/// Discover installed extension guides (`GUIDE.md` or `guide.md`) across the
/// explicit `dirs` list in precedence order, deduplicated by canonical ID
/// (ASCII case-insensitive) and sorted by ID.
pub fn discover_guides_in_dirs(dirs: &[PathBuf]) -> Vec<ExtensionGuide> {
    let mut by_id: BTreeMap<String, ExtensionGuide> = BTreeMap::new();
    let mut record = |ext_dir: &Path| {
        if let Some(guide) = inspect_extension_guide_dir(ext_dir) {
            by_id.entry(guide.id.to_ascii_lowercase()).or_insert(guide);
        }
    };

    for dir in dirs {
        if !dir.is_dir() {
            continue;
        }
        if dir.join("extension.toml").is_file() || find_confined_guide_file(dir).is_some() {
            record(dir);
            continue;
        }
        let Ok(rd) = fs::read_dir(dir) else {
            continue;
        };
        let mut children: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
        children.sort();
        for child in children {
            if child.is_dir() {
                record(&child);
            }
        }
    }

    by_id.into_values().collect()
}

/// Discover installed extension guides across [`default_search_dirs`].
pub fn discover_guides(
    extra_dirs: &[PathBuf],
    project_dir: Option<&Path>,
) -> Vec<ExtensionGuide> {
    let dirs = default_search_dirs(extra_dirs, project_dir);
    discover_guides_in_dirs(&dirs)
}

fn fold_guide_alias(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '.' | '_' => '-',
            other => other.to_ascii_lowercase(),
        })
        .collect()
}

/// Resolve an extension guide by canonical ID, directory name, separator-folded
/// alias (`.`/`_`/`-`), or trailing dot-segment short name when unambiguous.
pub fn find_guide<'a>(guides: &'a [ExtensionGuide], query: &str) -> Option<&'a ExtensionGuide> {
    let q = query.trim();
    if q.is_empty() {
        return None;
    }
    if let Some(exact) = guides.iter().find(|g| g.id.eq_ignore_ascii_case(q)) {
        return Some(exact);
    }
    let unique = |pred: &dyn Fn(&ExtensionGuide) -> bool| -> Option<&'a ExtensionGuide> {
        let mut iter = guides.iter().filter(|g| pred(g));
        let first = iter.next()?;
        if iter.next().is_some() {
            None
        } else {
            Some(first)
        }
    };
    if let Some(by_dir) = unique(&|g| !g.dir_name.is_empty() && g.dir_name.eq_ignore_ascii_case(q))
    {
        return Some(by_dir);
    }
    let folded = fold_guide_alias(q);
    if let Some(by_folded) = unique(&|g| {
        fold_guide_alias(&g.id) == folded
            || (!g.dir_name.is_empty() && fold_guide_alias(&g.dir_name) == folded)
    }) {
        return Some(by_folded);
    }
    unique(&|g| {
        g.id.rsplit_once('.')
            .is_some_and(|(_, tail)| !tail.is_empty() && fold_guide_alias(tail) == folded)
    })
}

// =============================================================================
// 2. C11 ABI Definitions (exact match with `crates/ba-ext/include/ba_ext_v2.h`)
// =============================================================================

#[repr(C)]
pub struct BaExtBuffer {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
    pub reserve: Option<unsafe extern "C" fn(*mut BaExtBuffer, usize) -> i32>,
    pub user: *mut c_void,
}

#[repr(C)]
pub struct BaExtOpDesc {
    pub name: *const c_char,
    pub doc: *const c_char,
    pub req_schema_tag: u32,
    pub resp_schema_tag: u32,
    pub flags: u32,
    pub reserved: u32,
    pub call: Option<
        unsafe extern "C" fn(
            *mut c_void,
            u64,
            *const u8,
            usize,
            *mut BaExtBuffer,
        ) -> i32,
    >,
}

#[repr(C)]
pub struct BaExtStateSlotDesc {
    pub slot_id: *const c_char,
    pub magic: u32,
    pub version: u32,
    pub byte_size: u32,
    pub reserved: u32,
    pub default_bytes: Option<unsafe extern "C" fn(*mut c_void, *mut BaExtBuffer) -> i32>,
    pub validate: Option<unsafe extern "C" fn(*mut c_void, *const u8, usize) -> i32>,
    pub blend: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *const u8,
            usize,
            *const u8,
            usize,
            f32,
            *mut BaExtBuffer,
        ) -> i32,
    >,
}

#[repr(C)]
pub struct BaExtEvaluatorDesc {
    pub eval_id: *const c_char,
    pub slot_id: *const c_char,
    pub flags: u32,
    pub reserved: u32,
    pub eval: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *const u8,
            usize,
            f32,
            *const u8,
            usize,
            *mut BaExtBuffer,
        ) -> i32,
    >,
}

#[repr(C)]
pub struct BaExtPanelDesc {
    pub panel_id: *const c_char,
    pub title: *const c_char,
    pub slot_id: *const c_char,
    pub flags: u32,
    pub reserved: u32,
    pub build_panel: Option<
        unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut BaExtBuffer) -> i32,
    >,
}

#[repr(C)]
pub struct BaExtOverlayDesc {
    pub overlay_id: *const c_char,
    pub slot_id: *const c_char,
    pub flags: u32,
    pub reserved: u32,
    pub build_overlay: Option<
        unsafe extern "C" fn(*mut c_void, *const u8, usize, f32, *mut BaExtBuffer) -> i32,
    >,
    pub on_event: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *const u8,
            usize,
            *const u8,
            usize,
            *mut BaExtBuffer,
        ) -> i32,
    >,
}

#[repr(C)]
pub struct BaExtDescriptor {
    pub abi_version: u32,
    pub struct_size: u32,
    pub ext_id: *const c_char,
    pub version: *const c_char,
    pub name: *const c_char,
    pub summary: *const c_char,
    pub ext_ctx: *mut c_void,
    pub shutdown: Option<unsafe extern "C" fn(*mut c_void)>,

    pub ops: *const BaExtOpDesc,
    pub op_count: usize,

    pub state_slots: *const BaExtStateSlotDesc,
    pub state_slot_count: usize,

    pub evaluators: *const BaExtEvaluatorDesc,
    pub evaluator_count: usize,

    pub panels: *const BaExtPanelDesc,
    pub panel_count: usize,

    pub overlays: *const BaExtOverlayDesc,
    pub overlay_count: usize,

    pub actors: *const BaExtActorDesc,
    pub actor_count: usize,

    pub libraries: *const BaExtLibraryDesc,
    pub library_count: usize,
}

/// Bytes of the first published descriptor, before `actors`.
const DESCRIPTOR_MIN_BYTES: usize = std::mem::offset_of!(BaExtDescriptor, actors);

#[repr(C)]
pub struct BaExtChannelDesc {
    pub name: *const c_char,
    pub kind: u32,
    pub flags: u32,
    pub value: [f32; 4],
    pub min: f32,
    pub max: f32,
}

type ActorSetupFn =
    unsafe extern "C" fn(*mut c_void, u64, *const c_char, *const u8, usize) -> i32;
type LibraryListFn = unsafe extern "C" fn(*mut c_void, *mut BaExtBuffer) -> i32;
type LibraryApplyFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    *const u8,
    usize,
    *mut BaExtBuffer,
) -> i32;

#[repr(C)]
pub struct BaExtActorDesc {
    pub struct_size: u32,
    pub flags: u32,
    pub eval_id: *const c_char,
    pub channels: *const BaExtChannelDesc,
    pub channel_count: usize,
    pub setup: Option<ActorSetupFn>,
}

#[repr(C)]
pub struct BaExtLibraryDesc {
    pub struct_size: u32,
    pub flags: u32,
    pub library_id: *const c_char,
    pub title: *const c_char,
    pub slot_id: *const c_char,
    pub list: Option<LibraryListFn>,
    pub apply: Option<LibraryApplyFn>,
}

/// Copy the elements of a self-sized array: the first `struct_size` is the stride.
unsafe fn sized_elements<T>(
    base: *const T,
    count: usize,
    ext_id: &str,
    what: &str,
) -> NativeExtResult<Vec<T>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let invalid = |detail: String| NativeExtError::InvalidDescriptor {
        ext_id: ext_id.to_owned(),
        detail,
    };
    if base.is_null() {
        return Err(invalid(format!("{what} count > 0 but the pointer is NULL")));
    }
    let stride = unsafe { base.cast::<u32>().read() } as usize;
    if stride < size_of::<T>() || !stride.is_multiple_of(align_of::<T>()) {
        return Err(invalid(format!(
            "{what} struct_size {stride} is smaller than {} or misaligned",
            size_of::<T>()
        )));
    }
    Ok((0..count)
        .map(|i| unsafe { base.byte_add(i * stride).read() })
        .collect())
}

type BaExtSetRootFn = unsafe extern "C" fn(*const c_char);
type BaExtInitFn = unsafe extern "C" fn(*const c_void) -> *const BaExtDescriptor;
type BloodThreadEnterFn = unsafe extern "C" fn() -> i32;
type BloodThreadLeaveFn = unsafe extern "C" fn();
type BloodTrapCodeFn = unsafe extern "C" fn() -> i32;
type BloodTrapMsgFn = unsafe extern "C" fn() -> *const c_char;

/// Lookup callback passed to pure-Blood extensions: resolves a UTF-8 name to a
/// host function address, or NULL when unknown.
pub type BaHostLookupFn = unsafe extern "C" fn(name_ptr: *const u8, name_len: usize) -> *const c_void;

/// Pure-Blood ba_ext_init_blood entry point ABI v3.
pub type BaExtInitBloodFn = unsafe extern "C" fn(
    abi_version: u32,
    assets_dir_ptr: *const u8,
    assets_dir_len: usize,
    host_lookup: BaHostLookupFn,
    reg_ctx: *mut c_void,
) -> i32;

static DEFAULT_HOST_LOOKUP: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());

thread_local! {
    static ACTIVE_HOST_LOOKUP: Cell<Option<BaHostLookupFn>> = const { Cell::new(None) };
}

/// Install the process-wide fallback host API lookup used outside an active
/// ba_ext_init_blood call.
pub fn set_default_host_lookup(lookup: BaHostLookupFn) {
    DEFAULT_HOST_LOOKUP.store(lookup as *const () as *mut c_void, Ordering::Release);
}

/// Process-wide fallback host API lookup, if installed.
pub fn default_host_lookup() -> Option<BaHostLookupFn> {
    let p = DEFAULT_HOST_LOOKUP.load(Ordering::Acquire);
    if p.is_null() {
        None
    } else {
        // SAFETY: only non-null function pointers are stored here.
        Some(unsafe { std::mem::transmute::<*mut c_void, BaHostLookupFn>(p) })
    }
}

struct ActiveHostLookupGuard {
    previous: Option<BaHostLookupFn>,
}

impl ActiveHostLookupGuard {
    fn new(lookup: Option<BaHostLookupFn>) -> Self {
        let previous = ACTIVE_HOST_LOOKUP.with(|cell| cell.replace(lookup));
        Self { previous }
    }
}

impl Drop for ActiveHostLookupGuard {
    fn drop(&mut self) {
        ACTIVE_HOST_LOOKUP.with(|cell| cell.set(self.previous));
    }
}

unsafe extern "C" fn host_buf_reserve(buf: *mut BaExtBuffer, min_cap: usize) -> i32 {
    if buf.is_null() {
        return BA_EXT_ERR_INVALID_ARG;
    }
    let b = unsafe { &mut *buf };
    if b.user.is_null() {
        return BA_EXT_ERR_INVALID_HANDLE;
    }
    let vec = unsafe { &mut *(b.user as *mut Vec<u8>) };
    if min_cap > vec.len() {
        let Some(add) = min_cap.checked_sub(vec.len()) else {
            return BA_EXT_ERR_INVALID_ARG;
        };
        if vec.try_reserve(add).is_err() {
            return BA_EXT_ERR_BUFFER_TOO_SMALL;
        }
        vec.resize(min_cap, 0);
    }
    b.ptr = vec.as_mut_ptr();
    b.cap = vec.len();
    BA_EXT_OK
}

struct HostOutBuf {
    // Boxed so the Vec header address stored in `raw.user` stays pinned if HostOutBuf moves.
    #[allow(clippy::box_collection)]
    storage: Box<Vec<u8>>,
    raw: BaExtBuffer,
}

impl HostOutBuf {
    fn new() -> Self {
        let mut storage = Box::new(Vec::<u8>::new());
        let user = (&mut *storage as *mut Vec<u8>).cast::<c_void>();
        let raw = BaExtBuffer {
            ptr: ptr::null_mut(),
            len: 0,
            cap: 0,
            reserve: Some(host_buf_reserve),
            user,
        };
        Self { storage, raw }
    }

    fn as_mut_ptr(&mut self) -> *mut BaExtBuffer {
        &mut self.raw
    }

    fn into_vec(mut self) -> NativeExtResult<Vec<u8>> {
        if self.raw.len > self.storage.len() {
            return Err(NativeExtError::InvalidBinary {
                format: "BaExtBuffer",
                detail: format!(
                    "extension reported len {} exceeding reserved capacity {}",
                    self.raw.len,
                    self.storage.len()
                ),
            });
        }
        self.storage.truncate(self.raw.len);
        Ok(*self.storage)
    }

    /// Extract a plain UTF-8 diagnostic written by a callback that returned a
    /// non-zero status. Returns `None` when empty, out-of-bounds, invalid UTF-8,
    /// whitespace-only, or containing binary control bytes.
    fn error_detail(&self) -> Option<String> {
        if self.raw.len == 0 || self.raw.len > self.storage.len() {
            return None;
        }
        let bytes = &self.storage[..self.raw.len];
        let bytes = bytes.strip_suffix(&[0]).unwrap_or(bytes);
        let text = std::str::from_utf8(bytes).ok()?;
        if text
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\t' | '\r' | '\n'))
        {
            return None;
        }
        let trimmed = text.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    }
}

fn status_name(status: i32) -> Option<&'static str> {
    match status {
        BA_EXT_ERR_INVALID_ARG => Some("BA_EXT_ERR_INVALID_ARG"),
        BA_EXT_ERR_INVALID_HANDLE => Some("BA_EXT_ERR_INVALID_HANDLE"),
        BA_EXT_ERR_BUFFER_TOO_SMALL => Some("BA_EXT_ERR_BUFFER_TOO_SMALL"),
        BA_EXT_ERR_IO => Some("BA_EXT_ERR_IO"),
        BA_EXT_ERR_ENGINE => Some("BA_EXT_ERR_ENGINE"),
        BA_EXT_ERR_PANIC => Some("BA_EXT_ERR_PANIC"),
        BA_EXT_ERR_VALIDATION => Some("BA_EXT_ERR_VALIDATION"),
        BA_EXT_ERR_NOT_FOUND => Some("BA_EXT_ERR_NOT_FOUND"),
        _ => None,
    }
}

fn fallback_detail(what: &str, status: i32) -> String {
    match status_name(status) {
        Some(name) => format!("{what} returned non-zero status ({name})"),
        None => format!("{what} returned non-zero status ({status})"),
    }
}

// =============================================================================
// 3. Packed Little-Endian Binary Codecs (`BPN2`, `BOV1`, `BVE1`, `BEV2`, `BLV2`)
// =============================================================================

struct BinWriter(Vec<u8>);

impl BinWriter {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn str(&mut self, s: &str) {
        self.u32(u32::try_from(s.len()).unwrap_or(u32::MAX));
        self.0.extend_from_slice(s.as_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.u32(u32::try_from(b.len()).unwrap_or(u32::MAX));
        self.0.extend_from_slice(b);
    }
    fn into_vec(self) -> Vec<u8> {
        self.0
    }
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
    format: &'static str,
}

impl<'a> BinReader<'a> {
    fn new(buf: &'a [u8], format: &'static str) -> Self {
        Self { buf, pos: 0, format }
    }
    fn err(&self, detail: impl Into<String>) -> NativeExtError {
        NativeExtError::InvalidBinary {
            format: self.format,
            detail: detail.into(),
        }
    }
    fn take(&mut self, n: usize) -> NativeExtResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| self.err("length overflow"))?;
        if end > self.buf.len() {
            return Err(self.err(format!(
                "unexpected EOF at offset {} (needed {} bytes, {} remain)",
                self.pos,
                n,
                self.buf.len().saturating_sub(self.pos)
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> NativeExtResult<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> NativeExtResult<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> NativeExtResult<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> NativeExtResult<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> NativeExtResult<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> NativeExtResult<f32> {
        let v = f32::from_le_bytes(self.take(4)?.try_into().unwrap());
        if !v.is_finite() {
            return Err(self.err("non-finite float"));
        }
        Ok(v)
    }
    fn str(&mut self) -> NativeExtResult<String> {
        let n = self.u32()? as usize;
        let raw = self.take(n)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|e| self.err(format!("invalid UTF-8: {e}")))
    }
    fn bytes(&mut self) -> NativeExtResult<Vec<u8>> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    fn finish(&self) -> NativeExtResult<()> {
        if self.pos != self.buf.len() {
            return Err(self.err(format!(
                "trailing {} bytes after payload",
                self.buf.len() - self.pos
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PanelV2 {
    pub flags: u16,
    pub panel_id: String,
    pub title: String,
    pub slot_id: String,
    pub tabs: Vec<String>,
    pub sections: Vec<PanelSectionV2>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PanelSectionV2 {
    pub id: String,
    pub title: String,
    pub collapsible: bool,
    pub tab_index: u8,
    pub controls: Vec<PanelControlV2>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PanelControlV2 {
    pub id: String,
    pub label: String,
    pub bind_kind: u8,
    pub byte_offset: u32,
    pub param_id: u32,
    pub op_name: String,
    pub payload: PanelControlPayloadV2,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PanelControlPayloadV2 {
    SliderF32 {
        min: f32,
        max: f32,
        step: f32,
        default: f32,
        value: f32,
        unit: String,
    },
    SliderI32 {
        min: i32,
        max: i32,
        step: i32,
        default: i32,
        value: i32,
        unit: String,
    },
    Dropdown {
        value: u32,
        default: u32,
        options: Vec<(u32, String, String)>,
    },
    Toggle {
        value: bool,
        default: bool,
        bit_mask: u32,
    },
    Bitmask {
        value: u32,
        default: u32,
        bits: Vec<(u8, String, String)>,
    },
    BlendPad2D {
        x: f32,
        y: f32,
        min_x: f32,
        max_x: f32,
        min_y: f32,
        max_y: f32,
    },
    BlendTriangle3 {
        weights: [f32; 3],
        corners: [String; 3],
        region_idx: u8,
        regions: Vec<String>,
    },
    ActionButton {
        payload: Vec<u8>,
    },
    Group {
        collapsed: bool,
    },
    Readout {
        text: String,
    },
}

pub fn encode_panel_v2(p: &PanelV2) -> Vec<u8> {
    let mut w = BinWriter::new();
    w.u32(MAGIC_PANEL_V2);
    w.u16(2);
    w.u16(p.flags);
    w.str(&p.panel_id);
    w.str(&p.title);
    w.str(&p.slot_id);
    w.u16(u16::try_from(p.tabs.len()).unwrap_or(u16::MAX));
    for t in &p.tabs {
        w.str(t);
    }
    w.u16(u16::try_from(p.sections.len()).unwrap_or(u16::MAX));
    for sec in &p.sections {
        w.str(&sec.id);
        w.str(&sec.title);
        w.u8(u8::from(sec.collapsible));
        w.u8(sec.tab_index);
        w.u16(u16::try_from(sec.controls.len()).unwrap_or(u16::MAX));
        for c in &sec.controls {
            let kind: u8 = match &c.payload {
                PanelControlPayloadV2::SliderF32 { .. } => 0,
                PanelControlPayloadV2::SliderI32 { .. } => 1,
                PanelControlPayloadV2::Dropdown { .. } => 2,
                PanelControlPayloadV2::Toggle { .. } => 3,
                PanelControlPayloadV2::Bitmask { .. } => 4,
                PanelControlPayloadV2::BlendPad2D { .. } => 5,
                PanelControlPayloadV2::BlendTriangle3 { .. } => 6,
                PanelControlPayloadV2::ActionButton { .. } => 7,
                PanelControlPayloadV2::Group { .. } => 8,
                PanelControlPayloadV2::Readout { .. } => 9,
            };
            w.u8(kind);
            w.str(&c.id);
            w.str(&c.label);
            w.u8(c.bind_kind);
            w.u32(c.byte_offset);
            w.u32(c.param_id);
            w.str(&c.op_name);
            match &c.payload {
                PanelControlPayloadV2::SliderF32 {
                    min,
                    max,
                    step,
                    default,
                    value,
                    unit,
                } => {
                    w.f32(*min);
                    w.f32(*max);
                    w.f32(*step);
                    w.f32(*default);
                    w.f32(*value);
                    w.str(unit);
                }
                PanelControlPayloadV2::SliderI32 {
                    min,
                    max,
                    step,
                    default,
                    value,
                    unit,
                } => {
                    w.i32(*min);
                    w.i32(*max);
                    w.i32(*step);
                    w.i32(*default);
                    w.i32(*value);
                    w.str(unit);
                }
                PanelControlPayloadV2::Dropdown {
                    value,
                    default,
                    options,
                } => {
                    w.u32(*value);
                    w.u32(*default);
                    w.u16(u16::try_from(options.len()).unwrap_or(u16::MAX));
                    for (val, id, label) in options {
                        w.u32(*val);
                        w.str(id);
                        w.str(label);
                    }
                }
                PanelControlPayloadV2::Toggle {
                    value,
                    default,
                    bit_mask,
                } => {
                    w.u8(u8::from(*value));
                    w.u8(u8::from(*default));
                    w.u32(*bit_mask);
                }
                PanelControlPayloadV2::Bitmask {
                    value,
                    default,
                    bits,
                } => {
                    w.u32(*value);
                    w.u32(*default);
                    w.u16(u16::try_from(bits.len()).unwrap_or(u16::MAX));
                    for (bit, id, label) in bits {
                        w.u8(*bit);
                        w.str(id);
                        w.str(label);
                    }
                }
                PanelControlPayloadV2::BlendPad2D {
                    x,
                    y,
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                } => {
                    w.f32(*x);
                    w.f32(*y);
                    w.f32(*min_x);
                    w.f32(*max_x);
                    w.f32(*min_y);
                    w.f32(*max_y);
                }
                PanelControlPayloadV2::BlendTriangle3 {
                    weights,
                    corners,
                    region_idx,
                    regions,
                } => {
                    w.f32(weights[0]);
                    w.f32(weights[1]);
                    w.f32(weights[2]);
                    w.str(&corners[0]);
                    w.str(&corners[1]);
                    w.str(&corners[2]);
                    w.u8(*region_idx);
                    w.u8(u8::try_from(regions.len()).unwrap_or(u8::MAX));
                    for reg in regions {
                        w.str(reg);
                    }
                }
                PanelControlPayloadV2::ActionButton { payload } => {
                    w.bytes(payload);
                }
                PanelControlPayloadV2::Group { collapsed } => {
                    w.u8(u8::from(*collapsed));
                }
                PanelControlPayloadV2::Readout { text } => {
                    w.str(text);
                }
            }
        }
    }
    w.into_vec()
}

pub fn decode_panel_v2(bytes: &[u8]) -> NativeExtResult<PanelV2> {
    let mut r = BinReader::new(bytes, "BPN2");
    let magic = r.u32()?;
    if magic != MAGIC_PANEL_V2 {
        return Err(r.err(format!("bad magic 0x{magic:08x}")));
    }
    let version = r.u16()?;
    if version != 2 {
        return Err(r.err(format!("unsupported version {version}")));
    }
    let flags = r.u16()?;
    let panel_id = r.str()?;
    let title = r.str()?;
    let slot_id = r.str()?;
    let tab_count = r.u16()? as usize;
    let mut tabs = Vec::with_capacity(tab_count);
    for _ in 0..tab_count {
        tabs.push(r.str()?);
    }
    let section_count = r.u16()? as usize;
    let mut sections = Vec::with_capacity(section_count);
    for _ in 0..section_count {
        let id = r.str()?;
        let sec_title = r.str()?;
        let collapsible = r.u8()? != 0;
        let tab_index = r.u8()?;
        let ctrl_count = r.u16()? as usize;
        let mut controls = Vec::with_capacity(ctrl_count);
        for _ in 0..ctrl_count {
            let kind = r.u8()?;
            let cid = r.str()?;
            let clabel = r.str()?;
            let bind_kind = r.u8()?;
            let byte_offset = r.u32()?;
            let param_id = r.u32()?;
            let op_name = r.str()?;
            let payload = match kind {
                0 => PanelControlPayloadV2::SliderF32 {
                    min: r.f32()?,
                    max: r.f32()?,
                    step: r.f32()?,
                    default: r.f32()?,
                    value: r.f32()?,
                    unit: r.str()?,
                },
                1 => PanelControlPayloadV2::SliderI32 {
                    min: r.i32()?,
                    max: r.i32()?,
                    step: r.i32()?,
                    default: r.i32()?,
                    value: r.i32()?,
                    unit: r.str()?,
                },
                2 => {
                    let value = r.u32()?;
                    let default = r.u32()?;
                    let opt_count = r.u16()? as usize;
                    let mut options = Vec::with_capacity(opt_count);
                    for _ in 0..opt_count {
                        options.push((r.u32()?, r.str()?, r.str()?));
                    }
                    PanelControlPayloadV2::Dropdown {
                        value,
                        default,
                        options,
                    }
                }
                3 => PanelControlPayloadV2::Toggle {
                    value: r.u8()? != 0,
                    default: r.u8()? != 0,
                    bit_mask: r.u32()?,
                },
                4 => {
                    let value = r.u32()?;
                    let default = r.u32()?;
                    let bit_count = r.u16()? as usize;
                    let mut bits = Vec::with_capacity(bit_count);
                    for _ in 0..bit_count {
                        bits.push((r.u8()?, r.str()?, r.str()?));
                    }
                    PanelControlPayloadV2::Bitmask {
                        value,
                        default,
                        bits,
                    }
                }
                5 => PanelControlPayloadV2::BlendPad2D {
                    x: r.f32()?,
                    y: r.f32()?,
                    min_x: r.f32()?,
                    max_x: r.f32()?,
                    min_y: r.f32()?,
                    max_y: r.f32()?,
                },
                6 => {
                    let weights = [r.f32()?, r.f32()?, r.f32()?];
                    let corners = [r.str()?, r.str()?, r.str()?];
                    let region_idx = r.u8()?;
                    let reg_count = r.u8()? as usize;
                    let mut regions = Vec::with_capacity(reg_count);
                    for _ in 0..reg_count {
                        regions.push(r.str()?);
                    }
                    PanelControlPayloadV2::BlendTriangle3 {
                        weights,
                        corners,
                        region_idx,
                        regions,
                    }
                }
                7 => PanelControlPayloadV2::ActionButton {
                    payload: r.bytes()?,
                },
                8 => PanelControlPayloadV2::Group {
                    collapsed: r.u8()? != 0,
                },
                9 => PanelControlPayloadV2::Readout { text: r.str()? },
                _ => return Err(r.err(format!("unknown control kind {kind}"))),
            };
            controls.push(PanelControlV2 {
                id: cid,
                label: clabel,
                bind_kind,
                byte_offset,
                param_id,
                op_name,
                payload,
            });
        }
        sections.push(PanelSectionV2 {
            id,
            title: sec_title,
            collapsible,
            tab_index,
            controls,
        });
    }
    r.finish()?;
    Ok(PanelV2 {
        flags,
        panel_id,
        title,
        slot_id,
        tabs,
        sections,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct OverlayPrimV1 {
    pub kind: u8,
    pub hit_id: u32,
    pub color_rgba: u32,
    pub size: f32,
    pub label: String,
    pub points: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OverlayV1 {
    pub flags: u16,
    pub overlay_id: String,
    pub primitives: Vec<OverlayPrimV1>,
}

pub fn encode_overlay_v1(ov: &OverlayV1) -> Vec<u8> {
    let mut w = BinWriter::new();
    w.u32(MAGIC_OVERLAY_V1);
    w.u16(1);
    w.u16(ov.flags);
    w.str(&ov.overlay_id);
    w.u32(u32::try_from(ov.primitives.len()).unwrap_or(u32::MAX));
    for p in &ov.primitives {
        w.u8(p.kind);
        w.u32(p.hit_id);
        w.u32(p.color_rgba);
        w.f32(p.size);
        w.str(&p.label);
        w.u32(u32::try_from(p.points.len()).unwrap_or(u32::MAX));
        for pt in &p.points {
            w.f32(pt[0]);
            w.f32(pt[1]);
            w.f32(pt[2]);
        }
    }
    w.into_vec()
}

pub fn decode_overlay_v1(bytes: &[u8]) -> NativeExtResult<OverlayV1> {
    let mut r = BinReader::new(bytes, "BOV1");
    let magic = r.u32()?;
    if magic != MAGIC_OVERLAY_V1 {
        return Err(r.err(format!("bad magic 0x{magic:08x}")));
    }
    let version = r.u16()?;
    if version != 1 {
        return Err(r.err(format!("unsupported version {version}")));
    }
    let flags = r.u16()?;
    let overlay_id = r.str()?;
    let count = r.u32()? as usize;
    let mut primitives = Vec::with_capacity(count);
    for _ in 0..count {
        let kind = r.u8()?;
        let hit_id = r.u32()?;
        let color_rgba = r.u32()?;
        let size = r.f32()?;
        let label = r.str()?;
        let pt_count = r.u32()? as usize;
        let mut points = Vec::with_capacity(pt_count);
        for _ in 0..pt_count {
            points.push([r.f32()?, r.f32()?, r.f32()?]);
        }
        primitives.push(OverlayPrimV1 {
            kind,
            hit_id,
            color_rgba,
            size,
            label,
            points,
        });
    }
    r.finish()?;
    Ok(OverlayV1 {
        flags,
        overlay_id,
        primitives,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlayEventV1 {
    pub phase: u8,
    pub flags: u8,
    pub hit_id: u32,
    pub pos: [f32; 3],
    pub delta: [f32; 3],
    pub frame: f32,
}

pub fn encode_overlay_event_v1(ev: &OverlayEventV1) -> Vec<u8> {
    let mut w = BinWriter::new();
    w.u32(MAGIC_OVERLAY_EVT_V1);
    w.u8(ev.phase);
    w.u8(ev.flags);
    w.u16(0);
    w.u32(ev.hit_id);
    for c in ev.pos {
        w.f32(c);
    }
    for c in ev.delta {
        w.f32(c);
    }
    w.f32(ev.frame);
    w.into_vec()
}

pub fn decode_overlay_event_v1(bytes: &[u8]) -> NativeExtResult<OverlayEventV1> {
    let mut r = BinReader::new(bytes, "BVE1");
    let magic = r.u32()?;
    if magic != MAGIC_OVERLAY_EVT_V1 {
        return Err(r.err(format!("bad magic 0x{magic:08x}")));
    }
    let phase = r.u8()?;
    let flags = r.u8()?;
    let _reserved = r.u16()?;
    let hit_id = r.u32()?;
    let pos = [r.f32()?, r.f32()?, r.f32()?];
    let delta = [r.f32()?, r.f32()?, r.f32()?];
    let frame = r.f32()?;
    r.finish()?;
    Ok(OverlayEventV1 {
        phase,
        flags,
        hit_id,
        pos,
        delta,
        frame,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalMeshV2 {
    pub name: String,
    pub color_rgba: [u8; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub positions: Vec<[f32; 3]>,
    pub normals: Option<Vec<[f32; 3]>>,
    pub uvs: Option<Vec<[f32; 2]>>,
    pub triangles: Vec<[u32; 3]>,
    pub tri_mask_bits: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalBoneV2 {
    pub name: String,
    pub parent_idx: i32,
    pub head: [f32; 3],
    pub tail: [f32; 3],
    pub world_mat3x4: [f32; 12],
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalOutputV2 {
    pub flags: u16,
    pub eval_ns: u64,
    pub meshes: Vec<EvalMeshV2>,
    pub bones: Vec<EvalBoneV2>,
    pub export_blob: Vec<u8>,
    pub metrics_blob: Vec<u8>,
}

pub fn decode_eval_v2(bytes: &[u8]) -> NativeExtResult<EvalOutputV2> {
    let mut r = BinReader::new(bytes, "BEV2");
    let magic = r.u32()?;
    if magic != MAGIC_EVAL_V2 {
        return Err(r.err(format!("bad magic 0x{magic:08x}")));
    }
    let version = r.u16()?;
    if version != 2 {
        return Err(r.err(format!("unsupported version {version}")));
    }
    let flags = r.u16()?;
    let eval_ns = r.u64()?;
    let mesh_count = r.u16()? as usize;
    let bone_count = r.u16()? as usize;
    let export_blob_len = r.u32()? as usize;
    let metrics_blob_len = r.u32()? as usize;

    let mut meshes = Vec::with_capacity(mesh_count);
    for _ in 0..mesh_count {
        let name = r.str()?;
        let vc = r.u32()? as usize;
        let tc = r.u32()? as usize;
        let has_normals = r.u8()? != 0;
        let has_uvs = r.u8()? != 0;
        let has_tri_mask = r.u8()? != 0;
        let col = r.take(4)?;
        let color_rgba = [col[0], col[1], col[2], col[3]];
        let roughness = r.f32()?;
        let metallic = r.f32()?;
        let mut positions = Vec::with_capacity(vc);
        for _ in 0..vc {
            positions.push([r.f32()?, r.f32()?, r.f32()?]);
        }
        let normals = if has_normals {
            let mut n = Vec::with_capacity(vc);
            for _ in 0..vc {
                n.push([r.f32()?, r.f32()?, r.f32()?]);
            }
            Some(n)
        } else {
            None
        };
        let uvs = if has_uvs {
            let mut u = Vec::with_capacity(vc);
            for _ in 0..vc {
                u.push([r.f32()?, r.f32()?]);
            }
            Some(u)
        } else {
            None
        };
        let mut triangles = Vec::with_capacity(tc);
        for _ in 0..tc {
            let a = r.u32()?;
            let b = r.u32()?;
            let c = r.u32()?;
            if (a as usize) >= vc || (b as usize) >= vc || (c as usize) >= vc {
                return Err(r.err("triangle vertex index out of bounds"));
            }
            triangles.push([a, b, c]);
        }
        let tri_mask_bits = if has_tri_mask {
            let byte_len = tc.div_ceil(8);
            Some(r.take(byte_len)?.to_vec())
        } else {
            None
        };
        meshes.push(EvalMeshV2 {
            name,
            color_rgba,
            roughness,
            metallic,
            positions,
            normals,
            uvs,
            triangles,
            tri_mask_bits,
        });
    }

    let mut bones = Vec::with_capacity(bone_count);
    for _ in 0..bone_count {
        let name = r.str()?;
        let parent_idx = r.i32()?;
        let head = [r.f32()?, r.f32()?, r.f32()?];
        let tail = [r.f32()?, r.f32()?, r.f32()?];
        let mut world_mat3x4 = [0.0f32; 12];
        for m in &mut world_mat3x4 {
            *m = r.f32()?;
        }
        bones.push(EvalBoneV2 {
            name,
            parent_idx,
            head,
            tail,
            world_mat3x4,
        });
    }

    let export_blob = r.take(export_blob_len)?.to_vec();
    let metrics_blob = r.take(metrics_blob_len)?.to_vec();
    r.finish()?;
    Ok(EvalOutputV2 {
        flags,
        eval_ns,
        meshes,
        bones,
        export_blob,
        metrics_blob,
    })
}

// =============================================================================
// 4. Native Extension Metadata & Binary List Encoder (`BLV2`)
// =============================================================================

#[derive(Debug, Clone)]
pub struct NativeOpInfo {
    pub name: String,
    pub doc: String,
    pub req_schema_tag: u32,
    pub resp_schema_tag: u32,
    pub flags: u32,
}

#[derive(Debug, Clone)]
pub struct NativeSlotInfo {
    pub slot_id: String,
    pub magic: u32,
    pub version: u32,
    pub byte_size: u32,
    pub blendable: bool,
}

#[derive(Debug, Clone)]
pub struct NativeEvaluatorInfo {
    pub eval_id: String,
    pub slot_id: String,
    pub flags: u32,
}

#[derive(Debug, Clone)]
pub struct NativePanelInfo {
    pub panel_id: String,
    pub title: String,
    pub slot_id: String,
    pub flags: u32,
}

#[derive(Debug, Clone)]
pub struct NativeOverlayInfo {
    pub overlay_id: String,
    pub slot_id: String,
    pub flags: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NativeChannelInfo {
    pub name: String,
    pub kind: ChannelKind,
    pub flags: u32,
    pub value: [f32; 4],
    pub range: [f32; 2],
}

#[derive(Debug, Clone, Default)]
pub struct NativeActorInfo {
    pub eval_id: String,
    pub flags: u32,
    pub channels: Vec<NativeChannelInfo>,
}

#[derive(Debug, Clone)]
pub struct NativeLibraryInfo {
    pub library_id: String,
    pub title: String,
    pub slot_id: String,
    pub flags: u32,
}

#[derive(Debug, Clone)]
pub struct NativeExtInfo {
    pub ext_id: String,
    pub version: String,
    pub name: String,
    pub summary: String,
    pub library_path: String,
    pub ops: Vec<NativeOpInfo>,
    pub state_slots: Vec<NativeSlotInfo>,
    pub evaluators: Vec<NativeEvaluatorInfo>,
    pub panels: Vec<NativePanelInfo>,
    pub overlays: Vec<NativeOverlayInfo>,
    /// Directory holding `extension.toml`, or the library's own directory.
    pub root_dir: PathBuf,
    /// Resolved assets directory passed to pure-Blood extensions.
    pub assets_dir: PathBuf,
    pub actors: Vec<NativeActorInfo>,
    pub libraries: Vec<NativeLibraryInfo>,
}

/// Loaded extensions as `BLV2`. The package root and the actor and library
/// tables are host-side only: this wire format is fixed at version 2.
pub fn encode_ext_list_v2(list: &[NativeExtInfo]) -> Vec<u8> {
    let mut w = BinWriter::new();
    w.u32(MAGIC_EXT_LIST_V2);
    w.u16(2);
    w.u16(u16::try_from(list.len()).unwrap_or(u16::MAX));
    for ext in list {
        w.str(&ext.ext_id);
        w.str(&ext.version);
        w.str(&ext.name);
        w.str(&ext.summary);
        w.str(&ext.library_path);
        w.u16(u16::try_from(ext.ops.len()).unwrap_or(u16::MAX));
        for op in &ext.ops {
            w.str(&op.name);
            w.str(&op.doc);
            w.u32(op.req_schema_tag);
            w.u32(op.resp_schema_tag);
            w.u32(op.flags);
        }
        w.u16(u16::try_from(ext.state_slots.len()).unwrap_or(u16::MAX));
        for sl in &ext.state_slots {
            w.str(&sl.slot_id);
            w.u32(sl.magic);
            w.u32(sl.version);
            w.u32(sl.byte_size);
            w.u8(u8::from(sl.blendable));
        }
        w.u16(u16::try_from(ext.evaluators.len()).unwrap_or(u16::MAX));
        for ev in &ext.evaluators {
            w.str(&ev.eval_id);
            w.str(&ev.slot_id);
            w.u32(ev.flags);
        }
        w.u16(u16::try_from(ext.panels.len()).unwrap_or(u16::MAX));
        for p in &ext.panels {
            w.str(&p.panel_id);
            w.str(&p.title);
            w.str(&p.slot_id);
            w.u32(p.flags);
        }
        w.u16(u16::try_from(ext.overlays.len()).unwrap_or(u16::MAX));
        for ov in &ext.overlays {
            w.str(&ov.overlay_id);
            w.str(&ov.slot_id);
            w.u32(ov.flags);
        }
    }
    w.into_vec()
}

pub fn decode_ext_list_v2(bytes: &[u8]) -> NativeExtResult<Vec<NativeExtInfo>> {
    let mut r = BinReader::new(bytes, "BLV2");
    let magic = r.u32()?;
    if magic != MAGIC_EXT_LIST_V2 {
        return Err(r.err(format!("bad magic 0x{magic:08x}")));
    }
    let version = r.u16()?;
    if version != 2 {
        return Err(r.err(format!("unsupported version {version}")));
    }
    let count = r.u16()? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let ext_id = r.str()?;
        let version = r.str()?;
        let name = r.str()?;
        let summary = r.str()?;
        let library_path = r.str()?;
        let op_count = r.u16()? as usize;
        let mut ops = Vec::with_capacity(op_count);
        for _ in 0..op_count {
            ops.push(NativeOpInfo {
                name: r.str()?,
                doc: r.str()?,
                req_schema_tag: r.u32()?,
                resp_schema_tag: r.u32()?,
                flags: r.u32()?,
            });
        }
        let slot_count = r.u16()? as usize;
        let mut state_slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            state_slots.push(NativeSlotInfo {
                slot_id: r.str()?,
                magic: r.u32()?,
                version: r.u32()?,
                byte_size: r.u32()?,
                blendable: r.u8()? != 0,
            });
        }
        let eval_count = r.u16()? as usize;
        let mut evaluators = Vec::with_capacity(eval_count);
        for _ in 0..eval_count {
            evaluators.push(NativeEvaluatorInfo {
                eval_id: r.str()?,
                slot_id: r.str()?,
                flags: r.u32()?,
            });
        }
        let panel_count = r.u16()? as usize;
        let mut panels = Vec::with_capacity(panel_count);
        for _ in 0..panel_count {
            panels.push(NativePanelInfo {
                panel_id: r.str()?,
                title: r.str()?,
                slot_id: r.str()?,
                flags: r.u32()?,
            });
        }
        let ov_count = r.u16()? as usize;
        let mut overlays = Vec::with_capacity(ov_count);
        for _ in 0..ov_count {
            overlays.push(NativeOverlayInfo {
                overlay_id: r.str()?,
                slot_id: r.str()?,
                flags: r.u32()?,
            });
        }
        out.push(NativeExtInfo {
            ext_id,
            version,
            name,
            summary,
            library_path,
            ops,
            state_slots,
            evaluators,
            panels,
            overlays,
            root_dir: PathBuf::new(),
            assets_dir: PathBuf::new(),
            actors: Vec::new(),
            libraries: Vec::new(),
        });
    }
    r.finish()?;
    Ok(out)
}

// =============================================================================
// 5. Dynamic `dlopen` Extension Loader & `NativeExtRegistry`
// =============================================================================

unsafe fn cstr_req(ptr: *const c_char, ext_id: &str, field: &str) -> NativeExtResult<String> {
    if ptr.is_null() {
        return Err(NativeExtError::InvalidDescriptor {
            ext_id: ext_id.to_owned(),
            detail: format!("null string pointer for '{field}'"),
        });
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map(str::to_owned)
        .map_err(|e| NativeExtError::InvalidDescriptor {
            ext_id: ext_id.to_owned(),
            detail: format!("non-UTF-8 string for '{field}': {e}"),
        })
}

unsafe fn cstr_opt(ptr: *const c_char, ext_id: &str, field: &str) -> NativeExtResult<String> {
    if ptr.is_null() {
        return Ok(String::new());
    }
    unsafe { cstr_req(ptr, ext_id, field) }
}

const BLOOD_REG_MAGIC: u32 = 0x424C_4F44; // "BLOD"

type BloodShutdownFn = unsafe extern "C" fn(*mut c_void);
type BloodOpCallFn =
    unsafe extern "C" fn(*mut c_void, u64, *const u8, usize, *mut BaExtBuffer) -> i32;
type BloodSlotDefaultFn = unsafe extern "C" fn(*mut c_void, *mut BaExtBuffer) -> i32;
type BloodSlotValidateFn = unsafe extern "C" fn(*mut c_void, *const u8, usize) -> i32;
type BloodSlotBlendFn = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    usize,
    *const u8,
    usize,
    f32,
    *mut BaExtBuffer,
) -> i32;
type BloodEvalFn = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    usize,
    f32,
    *const u8,
    usize,
    *mut BaExtBuffer,
) -> i32;
type BloodPanelBuildFn =
    unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut BaExtBuffer) -> i32;
type BloodOverlayBuildFn =
    unsafe extern "C" fn(*mut c_void, *const u8, usize, f32, *mut BaExtBuffer) -> i32;
type BloodOverlayEventFn = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    usize,
    *const u8,
    usize,
    *mut BaExtBuffer,
) -> i32;

struct BloodRegMeta {
    ext_id: String,
    version: String,
    name: String,
    summary: String,
}

struct BloodRegOp {
    name: String,
    doc: String,
    req_schema_tag: u32,
    resp_schema_tag: u32,
    flags: u32,
    call: Option<BloodOpCallFn>,
}

struct BloodRegSlot {
    slot_id: String,
    magic: u32,
    version: u32,
    byte_size: u32,
    default_bytes: Option<BloodSlotDefaultFn>,
    validate: Option<BloodSlotValidateFn>,
    blend: Option<BloodSlotBlendFn>,
}

struct BloodRegEvaluator {
    eval_id: String,
    slot_id: String,
    flags: u32,
    eval: Option<BloodEvalFn>,
}

struct BloodRegPanel {
    panel_id: String,
    title: String,
    slot_id: String,
    flags: u32,
    build_panel: Option<BloodPanelBuildFn>,
}

struct BloodRegOverlay {
    overlay_id: String,
    slot_id: String,
    flags: u32,
    build_overlay: Option<BloodOverlayBuildFn>,
    on_event: Option<BloodOverlayEventFn>,
}

struct RegisteredChannel {
    name: String,
    kind: ChannelKind,
    kind_code: u32,
    flags: u32,
    value: [f32; 4],
    range: [f32; 2],
}

struct BloodRegActor {
    eval_id: String,
    flags: u32,
    channels: Vec<RegisteredChannel>,
    setup: Option<ActorSetupFn>,
}

struct BloodRegLibrary {
    library_id: String,
    title: String,
    slot_id: String,
    flags: u32,
    list: Option<LibraryListFn>,
    apply: Option<LibraryApplyFn>,
}

struct BloodRegState {
    canonical_lib_path: String,
    meta: Option<BloodRegMeta>,
    ext_ctx: *mut c_void,
    shutdown: Option<BloodShutdownFn>,
    ops: Vec<BloodRegOp>,
    slots: Vec<BloodRegSlot>,
    evaluators: Vec<BloodRegEvaluator>,
    panels: Vec<BloodRegPanel>,
    overlays: Vec<BloodRegOverlay>,
    actors: Vec<BloodRegActor>,
    libraries: Vec<BloodRegLibrary>,
}

impl BloodRegState {
    fn new(canonical_lib_path: String) -> Self {
        Self {
            canonical_lib_path,
            meta: None,
            ext_ctx: ptr::null_mut(),
            shutdown: None,
            ops: Vec::new(),
            slots: Vec::new(),
            evaluators: Vec::new(),
            panels: Vec::new(),
            overlays: Vec::new(),
            actors: Vec::new(),
            libraries: Vec::new(),
        }
    }
}

struct BloodRegCtx {
    magic: u32,
    state: Mutex<BloodRegState>,
}

unsafe fn slice_from_raw<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8], i32> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(BA_EXT_ERR_INVALID_ARG);
    }
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

unsafe fn reg_str<'a>(ptr: *const u8, len: usize) -> Result<&'a str, i32> {
    let bytes = unsafe { slice_from_raw(ptr, len)? };
    let s = std::str::from_utf8(bytes).map_err(|_| BA_EXT_ERR_INVALID_ARG)?;
    if s.as_bytes().contains(&0) {
        return Err(BA_EXT_ERR_INVALID_ARG);
    }
    Ok(s)
}

unsafe fn with_reg<R>(
    reg_ctx: *mut c_void,
    f: impl FnOnce(&mut BloodRegState) -> Result<R, i32>,
) -> Result<R, i32> {
    if reg_ctx.is_null() {
        return Err(BA_EXT_ERR_INVALID_HANDLE);
    }
    // SAFETY: reg_ctx is the live BloodRegCtx pointer passed to ba_ext_init_blood.
    let ctx = unsafe { &mut *reg_ctx.cast::<BloodRegCtx>() };
    if ctx.magic != BLOOD_REG_MAGIC {
        return Err(BA_EXT_ERR_INVALID_HANDLE);
    }
    let mut guard = ctx.state.lock().unwrap_or_else(|e| e.into_inner());
    f(&mut guard)
}

fn reg_status(result: Result<(), i32>) -> i32 {
    match result {
        Ok(()) => BA_EXT_OK,
        Err(status) => status,
    }
}

unsafe extern "C" fn ba_ext_reg_meta(
    reg_ctx: *mut c_void,
    ext_id_ptr: *const u8,
    ext_id_len: usize,
    version_ptr: *const u8,
    version_len: usize,
    name_ptr: *const u8,
    name_len: usize,
    summary_ptr: *const u8,
    summary_len: usize,
    ext_ctx: *mut c_void,
) -> i32 {
    let parsed = (|| -> Result<(), i32> {
        let ext_id = unsafe { reg_str(ext_id_ptr, ext_id_len)? };
        let version = unsafe { reg_str(version_ptr, version_len)? };
        let name = unsafe { reg_str(name_ptr, name_len)? };
        let summary = unsafe { reg_str(summary_ptr, summary_len)? };
        unsafe {
            with_reg(reg_ctx, |s| {
                if s.meta.is_some() {
                    return Err(BA_EXT_ERR_INVALID_ARG);
                }
                s.meta = Some(BloodRegMeta {
                    ext_id: ext_id.to_owned(),
                    version: version.to_owned(),
                    name: name.to_owned(),
                    summary: summary.to_owned(),
                });
                s.ext_ctx = ext_ctx;
                Ok(())
            })
        }
    })();
    reg_status(parsed)
}

unsafe extern "C" fn ba_ext_reg_shutdown(
    reg_ctx: *mut c_void,
    shutdown: Option<BloodShutdownFn>,
) -> i32 {
    reg_status(unsafe {
        with_reg(reg_ctx, |s| {
            if s.shutdown.is_some() {
                return Err(BA_EXT_ERR_INVALID_ARG);
            }
            s.shutdown = shutdown;
            Ok(())
        })
    })
}

unsafe extern "C" fn ba_ext_reg_op(
    reg_ctx: *mut c_void,
    name_ptr: *const u8,
    name_len: usize,
    doc_ptr: *const u8,
    doc_len: usize,
    req_schema_tag: u32,
    resp_schema_tag: u32,
    flags: u32,
    call: Option<BloodOpCallFn>,
) -> i32 {
    let parsed = (|| -> Result<(), i32> {
        let name = unsafe { reg_str(name_ptr, name_len)? };
        let doc = unsafe { reg_str(doc_ptr, doc_len)? };
        unsafe {
            with_reg(reg_ctx, |s| {
                if s.ops.iter().any(|o| o.name == name) {
                    return Err(BA_EXT_ERR_INVALID_ARG);
                }
                s.ops.push(BloodRegOp {
                    name: name.to_owned(),
                    doc: doc.to_owned(),
                    req_schema_tag,
                    resp_schema_tag,
                    flags,
                    call,
                });
                Ok(())
            })
        }
    })();
    reg_status(parsed)
}

unsafe extern "C" fn ba_ext_reg_slot(
    reg_ctx: *mut c_void,
    slot_id_ptr: *const u8,
    slot_id_len: usize,
    magic: u32,
    version: u32,
    byte_size: u32,
    default_bytes: Option<BloodSlotDefaultFn>,
    validate: Option<BloodSlotValidateFn>,
    blend: Option<BloodSlotBlendFn>,
) -> i32 {
    let parsed = (|| -> Result<(), i32> {
        let slot_id = unsafe { reg_str(slot_id_ptr, slot_id_len)? };
        unsafe {
            with_reg(reg_ctx, |s| {
                if s.slots.iter().any(|sl| sl.slot_id == slot_id) {
                    return Err(BA_EXT_ERR_INVALID_ARG);
                }
                s.slots.push(BloodRegSlot {
                    slot_id: slot_id.to_owned(),
                    magic,
                    version,
                    byte_size,
                    default_bytes,
                    validate,
                    blend,
                });
                Ok(())
            })
        }
    })();
    reg_status(parsed)
}

unsafe extern "C" fn ba_ext_reg_eval(
    reg_ctx: *mut c_void,
    eval_id_ptr: *const u8,
    eval_id_len: usize,
    slot_id_ptr: *const u8,
    slot_id_len: usize,
    flags: u32,
    eval: Option<BloodEvalFn>,
) -> i32 {
    let parsed = (|| -> Result<(), i32> {
        let eval_id = unsafe { reg_str(eval_id_ptr, eval_id_len)? };
        let slot_id = unsafe { reg_str(slot_id_ptr, slot_id_len)? };
        unsafe {
            with_reg(reg_ctx, |s| {
                if s.evaluators.iter().any(|ev| ev.eval_id == eval_id) {
                    return Err(BA_EXT_ERR_INVALID_ARG);
                }
                s.evaluators.push(BloodRegEvaluator {
                    eval_id: eval_id.to_owned(),
                    slot_id: slot_id.to_owned(),
                    flags,
                    eval,
                });
                Ok(())
            })
        }
    })();
    reg_status(parsed)
}

unsafe extern "C" fn ba_ext_reg_actor(
    reg_ctx: *mut c_void,
    eval_id_ptr: *const u8,
    eval_id_len: usize,
    flags: u32,
    setup: Option<ActorSetupFn>,
) -> i32 {
    let parsed = (|| -> Result<(), i32> {
        let eval_id = unsafe { reg_str(eval_id_ptr, eval_id_len)? };
        unsafe {
            with_reg(reg_ctx, |s| {
                if s.actors.iter().any(|a| a.eval_id == eval_id) {
                    return Err(BA_EXT_ERR_INVALID_ARG);
                }
                s.actors.push(BloodRegActor {
                    eval_id: eval_id.to_owned(),
                    flags,
                    channels: Vec::new(),
                    setup,
                });
                Ok(())
            })
        }
    })();
    reg_status(parsed)
}

unsafe extern "C" fn ba_ext_reg_channel(
    reg_ctx: *mut c_void,
    eval_id_ptr: *const u8,
    eval_id_len: usize,
    name_ptr: *const u8,
    name_len: usize,
    kind: u32,
    flags: u32,
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
    min: f32,
    max: f32,
) -> i32 {
    let parsed = (|| -> Result<(), i32> {
        let eval_id = unsafe { reg_str(eval_id_ptr, eval_id_len)? };
        let name = unsafe { reg_str(name_ptr, name_len)? };
        if name.is_empty() {
            return Err(BA_EXT_ERR_INVALID_ARG);
        }
        let Some(channel_kind) = ChannelKind::from_code(kind) else {
            return Err(BA_EXT_ERR_INVALID_ARG);
        };
        if !(v0.is_finite()
            && v1.is_finite()
            && v2.is_finite()
            && v3.is_finite()
            && min.is_finite()
            && max.is_finite())
        {
            return Err(BA_EXT_ERR_INVALID_ARG);
        }
        unsafe {
            with_reg(reg_ctx, |s| {
                let Some(actor) = s.actors.iter_mut().find(|a| a.eval_id == eval_id) else {
                    return Err(BA_EXT_ERR_NOT_FOUND);
                };
                if actor.channels.iter().any(|c| c.name == name) {
                    return Err(BA_EXT_ERR_INVALID_ARG);
                }
                actor.channels.push(RegisteredChannel {
                    name: name.to_owned(),
                    kind: channel_kind,
                    kind_code: kind,
                    flags,
                    value: [v0, v1, v2, v3],
                    range: [min, max],
                });
                Ok(())
            })
        }
    })();
    reg_status(parsed)
}

unsafe extern "C" fn ba_ext_reg_panel(
    reg_ctx: *mut c_void,
    panel_id_ptr: *const u8,
    panel_id_len: usize,
    title_ptr: *const u8,
    title_len: usize,
    slot_id_ptr: *const u8,
    slot_id_len: usize,
    flags: u32,
    build_panel: Option<BloodPanelBuildFn>,
) -> i32 {
    let parsed = (|| -> Result<(), i32> {
        let panel_id = unsafe { reg_str(panel_id_ptr, panel_id_len)? };
        let title = unsafe { reg_str(title_ptr, title_len)? };
        let slot_id = unsafe { reg_str(slot_id_ptr, slot_id_len)? };
        unsafe {
            with_reg(reg_ctx, |s| {
                if s.panels.iter().any(|p| p.panel_id == panel_id) {
                    return Err(BA_EXT_ERR_INVALID_ARG);
                }
                s.panels.push(BloodRegPanel {
                    panel_id: panel_id.to_owned(),
                    title: title.to_owned(),
                    slot_id: slot_id.to_owned(),
                    flags,
                    build_panel,
                });
                Ok(())
            })
        }
    })();
    reg_status(parsed)
}

unsafe extern "C" fn ba_ext_reg_overlay(
    reg_ctx: *mut c_void,
    overlay_id_ptr: *const u8,
    overlay_id_len: usize,
    slot_id_ptr: *const u8,
    slot_id_len: usize,
    flags: u32,
    build_overlay: Option<BloodOverlayBuildFn>,
    on_event: Option<BloodOverlayEventFn>,
) -> i32 {
    let parsed = (|| -> Result<(), i32> {
        let overlay_id = unsafe { reg_str(overlay_id_ptr, overlay_id_len)? };
        let slot_id = unsafe { reg_str(slot_id_ptr, slot_id_len)? };
        unsafe {
            with_reg(reg_ctx, |s| {
                if s.overlays.iter().any(|o| o.overlay_id == overlay_id) {
                    return Err(BA_EXT_ERR_INVALID_ARG);
                }
                s.overlays.push(BloodRegOverlay {
                    overlay_id: overlay_id.to_owned(),
                    slot_id: slot_id.to_owned(),
                    flags,
                    build_overlay,
                    on_event,
                });
                Ok(())
            })
        }
    })();
    reg_status(parsed)
}

unsafe extern "C" fn ba_ext_reg_library(
    reg_ctx: *mut c_void,
    library_id_ptr: *const u8,
    library_id_len: usize,
    title_ptr: *const u8,
    title_len: usize,
    slot_id_ptr: *const u8,
    slot_id_len: usize,
    flags: u32,
    list: Option<LibraryListFn>,
    apply: Option<LibraryApplyFn>,
) -> i32 {
    let parsed = (|| -> Result<(), i32> {
        let library_id = unsafe { reg_str(library_id_ptr, library_id_len)? };
        let title = unsafe { reg_str(title_ptr, title_len)? };
        let slot_id = unsafe { reg_str(slot_id_ptr, slot_id_len)? };
        unsafe {
            with_reg(reg_ctx, |s| {
                if s.libraries.iter().any(|l| l.library_id == library_id) {
                    return Err(BA_EXT_ERR_INVALID_ARG);
                }
                s.libraries.push(BloodRegLibrary {
                    library_id: library_id.to_owned(),
                    title: title.to_owned(),
                    slot_id: slot_id.to_owned(),
                    flags,
                    list,
                    apply,
                });
                Ok(())
            })
        }
    })();
    reg_status(parsed)
}

unsafe extern "C" fn ba_ext_reg_lib_path(
    reg_ctx: *mut c_void,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    reg_status(unsafe {
        with_reg(reg_ctx, |s| {
            if out_len.is_null() {
                return Err(BA_EXT_ERR_INVALID_ARG);
            }
            let bytes = s.canonical_lib_path.as_bytes();
            let len = bytes.len();
            out_len.write(len);
            if out_ptr.is_null() || out_cap < len {
                return Err(BA_EXT_ERR_BUFFER_TOO_SMALL);
            }
            if len > 0 {
                ptr::copy_nonoverlapping(bytes.as_ptr(), out_ptr, len);
            }
            Ok(())
        })
    })
}

unsafe extern "C" fn ba_ext_buf_clear(buf: *mut BaExtBuffer) -> i32 {
    if buf.is_null() {
        return BA_EXT_ERR_INVALID_ARG;
    }
    let b = unsafe { &mut *buf };
    b.len = 0;
    BA_EXT_OK
}

unsafe extern "C" fn ba_ext_buf_len(buf: *const BaExtBuffer) -> usize {
    if buf.is_null() {
        return 0;
    }
    unsafe { (*buf).len }
}

unsafe extern "C" fn ba_ext_buf_cap(buf: *const BaExtBuffer) -> usize {
    if buf.is_null() {
        return 0;
    }
    unsafe { (*buf).cap }
}

unsafe extern "C" fn ba_ext_buf_reserve(buf: *mut BaExtBuffer, min_cap: usize) -> i32 {
    if buf.is_null() {
        return BA_EXT_ERR_INVALID_ARG;
    }
    let b = unsafe { &mut *buf };
    if min_cap <= b.cap && (min_cap == 0 || !b.ptr.is_null()) {
        return BA_EXT_OK;
    }
    let Some(reserve) = b.reserve else {
        return BA_EXT_ERR_INVALID_ARG;
    };
    let st = unsafe { reserve(buf, min_cap) };
    if st != BA_EXT_OK {
        return st;
    }
    let b = unsafe { &mut *buf };
    if b.cap >= min_cap && (min_cap == 0 || !b.ptr.is_null()) {
        BA_EXT_OK
    } else {
        BA_EXT_ERR_BUFFER_TOO_SMALL
    }
}

unsafe extern "C" fn ba_ext_buf_write(
    buf: *mut BaExtBuffer,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    if buf.is_null() {
        return BA_EXT_ERR_INVALID_ARG;
    }
    if data_len > 0 && data_ptr.is_null() {
        return BA_EXT_ERR_INVALID_ARG;
    }
    if data_len == 0 {
        return BA_EXT_OK;
    }
    let b = unsafe { &mut *buf };
    let len = b.len;
    let Some(end) = len.checked_add(data_len) else {
        return BA_EXT_ERR_INVALID_ARG;
    };
    if end > b.cap || b.ptr.is_null() {
        let want = b.cap.saturating_mul(2).max(end);
        let st = unsafe { ba_ext_buf_reserve(buf, want) };
        if st != BA_EXT_OK {
            return st;
        }
        let b = unsafe { &mut *buf };
        if b.ptr.is_null() || b.cap < end {
            return BA_EXT_ERR_BUFFER_TOO_SMALL;
        }
    }
    let b = unsafe { &mut *buf };
    if b.ptr.is_null() {
        return BA_EXT_ERR_INVALID_ARG;
    }
    unsafe { ptr::copy_nonoverlapping(data_ptr, b.ptr.add(len), data_len) };
    b.len = end;
    BA_EXT_OK
}

unsafe extern "C" fn ba_ext_buf_patch(
    buf: *mut BaExtBuffer,
    offset: usize,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    if buf.is_null() {
        return BA_EXT_ERR_INVALID_ARG;
    }
    if data_len == 0 {
        return BA_EXT_OK;
    }
    if data_ptr.is_null() {
        return BA_EXT_ERR_INVALID_ARG;
    }
    let b = unsafe { &mut *buf };
    let Some(end) = offset.checked_add(data_len) else {
        return BA_EXT_ERR_INVALID_ARG;
    };
    if end > b.len || b.ptr.is_null() {
        return BA_EXT_ERR_INVALID_ARG;
    }
    unsafe { ptr::copy_nonoverlapping(data_ptr, b.ptr.add(offset), data_len) };
    BA_EXT_OK
}

/// Host lookup handed to pure-Blood extensions. Serves the ba-ext registration
/// and buffer callbacks directly, then delegates to the host API lookup active
/// for the running ba_ext_init_blood call (or the process-wide default).
///
/// # Safety
///
/// When `name_len` is non-zero, `name_ptr` must be valid to read for
/// `name_len` bytes for the duration of the call.
pub unsafe extern "C" fn ba_ext_combined_host_lookup(
    name_ptr: *const u8,
    name_len: usize,
) -> *const c_void {
    if name_len == 0 || name_ptr.is_null() {
        return ptr::null();
    }
    let bytes = unsafe { std::slice::from_raw_parts(name_ptr, name_len) };
    let Ok(name) = std::str::from_utf8(bytes) else {
        return ptr::null();
    };
    match name {
        "ba_ext_reg_meta" => ba_ext_reg_meta as *const () as *const c_void,
        "ba_ext_reg_shutdown" => ba_ext_reg_shutdown as *const () as *const c_void,
        "ba_ext_reg_op" => ba_ext_reg_op as *const () as *const c_void,
        "ba_ext_reg_slot" => ba_ext_reg_slot as *const () as *const c_void,
        "ba_ext_reg_eval" => ba_ext_reg_eval as *const () as *const c_void,
        "ba_ext_reg_actor" => ba_ext_reg_actor as *const () as *const c_void,
        "ba_ext_reg_channel" => ba_ext_reg_channel as *const () as *const c_void,
        "ba_ext_reg_panel" => ba_ext_reg_panel as *const () as *const c_void,
        "ba_ext_reg_overlay" => ba_ext_reg_overlay as *const () as *const c_void,
        "ba_ext_reg_library" => ba_ext_reg_library as *const () as *const c_void,
        "ba_ext_reg_lib_path" => ba_ext_reg_lib_path as *const () as *const c_void,
        "ba_ext_buf_clear" => ba_ext_buf_clear as *const () as *const c_void,
        "ba_ext_buf_len" => ba_ext_buf_len as *const () as *const c_void,
        "ba_ext_buf_cap" => ba_ext_buf_cap as *const () as *const c_void,
        "ba_ext_buf_reserve" => ba_ext_buf_reserve as *const () as *const c_void,
        "ba_ext_buf_write" => ba_ext_buf_write as *const () as *const c_void,
        "ba_ext_buf_patch" => ba_ext_buf_patch as *const () as *const c_void,
        _ => {
            let active = ACTIVE_HOST_LOOKUP.with(|cell| cell.get());
            let lookup = active.or_else(default_host_lookup);
            match lookup {
                Some(f) => unsafe { f(name_ptr, name_len) },
                None => ptr::null(),
            }
        }
    }
}

struct BloodOwnedStorage {
    _strings: Vec<CString>,
    _ops: Vec<BaExtOpDesc>,
    _slots: Vec<BaExtStateSlotDesc>,
    _evaluators: Vec<BaExtEvaluatorDesc>,
    _panels: Vec<BaExtPanelDesc>,
    _overlays: Vec<BaExtOverlayDesc>,
    _actors: Vec<BaExtActorDesc>,
    _channels: Vec<Vec<BaExtChannelDesc>>,
    _libraries: Vec<BaExtLibraryDesc>,
}

struct BloodTables {
    desc: Box<BaExtDescriptor>,
    storage: BloodOwnedStorage,
    info: NativeExtInfo,
    setups: Vec<Option<ActorSetupFn>>,
    library_calls: Vec<(Option<LibraryListFn>, Option<LibraryApplyFn>)>,
}

fn blood_check_unique<'a>(
    ext_id: &str,
    kind: &str,
    names: impl Iterator<Item = &'a str>,
) -> NativeExtResult<()> {
    let mut seen = BTreeSet::new();
    for name in names {
        if !seen.insert(name) {
            return Err(NativeExtError::InvalidDescriptor {
                ext_id: ext_id.to_owned(),
                detail: format!("duplicate {kind} '{name}'"),
            });
        }
    }
    Ok(())
}

fn build_blood_tables(
    state: &BloodRegState,
    canonical: &Path,
    root: &Path,
    assets_dir: &Path,
) -> NativeExtResult<BloodTables> {
    let Some(meta) = state.meta.as_ref() else {
        return Err(NativeExtError::InvalidDescriptor {
            ext_id: "<unknown>".to_owned(),
            detail: "ba_ext_init_blood did not call ba_ext_reg_meta".to_owned(),
        });
    };
    let err_ext_id = if meta.ext_id.is_empty() {
        "<unknown>".to_owned()
    } else {
        meta.ext_id.clone()
    };
    if meta.ext_id.is_empty() || meta.version.is_empty() {
        return Err(NativeExtError::InvalidDescriptor {
            ext_id: err_ext_id,
            detail: "extension metadata requires non-empty ext_id and version".to_owned(),
        });
    }
    let invalid = |detail: String| NativeExtError::InvalidDescriptor {
        ext_id: err_ext_id.clone(),
        detail,
    };

    blood_check_unique(&err_ext_id, "op", state.ops.iter().map(|o| o.name.as_str()))?;
    blood_check_unique(&err_ext_id, "state_slot", state.slots.iter().map(|s| s.slot_id.as_str()))?;
    blood_check_unique(&err_ext_id, "evaluator", state.evaluators.iter().map(|e| e.eval_id.as_str()))?;
    blood_check_unique(&err_ext_id, "panel", state.panels.iter().map(|p| p.panel_id.as_str()))?;
    blood_check_unique(&err_ext_id, "overlay", state.overlays.iter().map(|o| o.overlay_id.as_str()))?;
    blood_check_unique(&err_ext_id, "actor", state.actors.iter().map(|a| a.eval_id.as_str()))?;
    blood_check_unique(&err_ext_id, "library", state.libraries.iter().map(|l| l.library_id.as_str()))?;

    for actor in &state.actors {
        if !state.evaluators.iter().any(|e| e.eval_id == actor.eval_id) {
            return Err(invalid(format!(
                "actor names unknown evaluator '{}'",
                actor.eval_id
            )));
        }
        let mut seen_channels = BTreeSet::new();
        for ch in &actor.channels {
            let valid = !ch.name.is_empty()
                && ChannelKind::from_code(ch.kind_code).is_some()
                && ch.value.iter().all(|v| v.is_finite())
                && ch.range.iter().all(|v| v.is_finite())
                && seen_channels.insert(ch.name.as_str());
            if !valid {
                return Err(invalid(format!(
                    "actor '{}' has an invalid channel '{}'",
                    actor.eval_id, ch.name
                )));
            }
        }
    }

    let mut strings: Vec<CString> = Vec::new();
    let mut intern = |s: &str| -> NativeExtResult<*const c_char> {
        let c = CString::new(s).map_err(|_| NativeExtError::InvalidDescriptor {
            ext_id: err_ext_id.clone(),
            detail: format!("registered string contains NUL: {s:?}"),
        })?;
        let p = c.as_ptr();
        strings.push(c);
        Ok(p)
    };

    let mut ops = Vec::with_capacity(state.ops.len());
    for op in &state.ops {
        ops.push(BaExtOpDesc {
            name: intern(&op.name)?,
            doc: intern(&op.doc)?,
            req_schema_tag: op.req_schema_tag,
            resp_schema_tag: op.resp_schema_tag,
            flags: op.flags,
            reserved: 0,
            call: op.call,
        });
    }
    let mut slots = Vec::with_capacity(state.slots.len());
    for sl in &state.slots {
        slots.push(BaExtStateSlotDesc {
            slot_id: intern(&sl.slot_id)?,
            magic: sl.magic,
            version: sl.version,
            byte_size: sl.byte_size,
            reserved: 0,
            default_bytes: sl.default_bytes,
            validate: sl.validate,
            blend: sl.blend,
        });
    }
    let mut evaluators = Vec::with_capacity(state.evaluators.len());
    for ev in &state.evaluators {
        evaluators.push(BaExtEvaluatorDesc {
            eval_id: intern(&ev.eval_id)?,
            slot_id: intern(&ev.slot_id)?,
            flags: ev.flags,
            reserved: 0,
            eval: ev.eval,
        });
    }
    let mut panels = Vec::with_capacity(state.panels.len());
    for p in &state.panels {
        panels.push(BaExtPanelDesc {
            panel_id: intern(&p.panel_id)?,
            title: intern(&p.title)?,
            slot_id: intern(&p.slot_id)?,
            flags: p.flags,
            reserved: 0,
            build_panel: p.build_panel,
        });
    }
    let mut overlays = Vec::with_capacity(state.overlays.len());
    for ov in &state.overlays {
        overlays.push(BaExtOverlayDesc {
            overlay_id: intern(&ov.overlay_id)?,
            slot_id: intern(&ov.slot_id)?,
            flags: ov.flags,
            reserved: 0,
            build_overlay: ov.build_overlay,
            on_event: ov.on_event,
        });
    }
    let mut actors = Vec::with_capacity(state.actors.len());
    let mut channel_lists: Vec<Vec<BaExtChannelDesc>> = Vec::with_capacity(state.actors.len());
    for actor in &state.actors {
        let mut chs = Vec::with_capacity(actor.channels.len());
        for ch in &actor.channels {
            chs.push(BaExtChannelDesc {
                name: intern(&ch.name)?,
                kind: ch.kind_code,
                flags: ch.flags,
                value: ch.value,
                min: ch.range[0],
                max: ch.range[1],
            });
        }
        let channels_ptr = if chs.is_empty() { ptr::null() } else { chs.as_ptr() };
        let channel_count = chs.len();
        let eval_id = intern(&actor.eval_id)?;
        channel_lists.push(chs);
        actors.push(BaExtActorDesc {
            struct_size: size_of::<BaExtActorDesc>() as u32,
            flags: actor.flags,
            eval_id,
            channels: channels_ptr,
            channel_count,
            setup: actor.setup,
        });
    }
    let mut libraries = Vec::with_capacity(state.libraries.len());
    for lib_info in &state.libraries {
        libraries.push(BaExtLibraryDesc {
            struct_size: size_of::<BaExtLibraryDesc>() as u32,
            flags: lib_info.flags,
            library_id: intern(&lib_info.library_id)?,
            title: intern(&lib_info.title)?,
            slot_id: intern(&lib_info.slot_id)?,
            list: lib_info.list,
            apply: lib_info.apply,
        });
    }

    let ext_id_ptr = intern(&meta.ext_id)?;
    let version_ptr = intern(&meta.version)?;
    let name_ptr = intern(&meta.name)?;
    let summary_ptr = intern(&meta.summary)?;

    let ops_ptr = if ops.is_empty() { ptr::null() } else { ops.as_ptr() };
    let slots_ptr = if slots.is_empty() { ptr::null() } else { slots.as_ptr() };
    let evals_ptr = if evaluators.is_empty() { ptr::null() } else { evaluators.as_ptr() };
    let panels_ptr = if panels.is_empty() { ptr::null() } else { panels.as_ptr() };
    let overlays_ptr = if overlays.is_empty() { ptr::null() } else { overlays.as_ptr() };
    let actors_ptr = if actors.is_empty() { ptr::null() } else { actors.as_ptr() };
    let libraries_ptr = if libraries.is_empty() { ptr::null() } else { libraries.as_ptr() };
    let desc = Box::new(BaExtDescriptor {
        abi_version: BA_EXT_ABI_VERSION,
        struct_size: size_of::<BaExtDescriptor>() as u32,
        ext_id: ext_id_ptr,
        version: version_ptr,
        name: name_ptr,
        summary: summary_ptr,
        ext_ctx: state.ext_ctx,
        shutdown: state.shutdown,
        ops: ops_ptr,
        op_count: ops.len(),
        state_slots: slots_ptr,
        state_slot_count: slots.len(),
        evaluators: evals_ptr,
        evaluator_count: evaluators.len(),
        panels: panels_ptr,
        panel_count: panels.len(),
        overlays: overlays_ptr,
        overlay_count: overlays.len(),
        actors: actors_ptr,
        actor_count: actors.len(),
        libraries: libraries_ptr,
        library_count: libraries.len(),
    });

    let info = NativeExtInfo {
        ext_id: meta.ext_id.clone(),
        version: meta.version.clone(),
        name: meta.name.clone(),
        summary: meta.summary.clone(),
        library_path: canonical.to_string_lossy().into_owned(),
        ops: state
            .ops
            .iter()
            .map(|o| NativeOpInfo {
                name: o.name.clone(),
                doc: o.doc.clone(),
                req_schema_tag: o.req_schema_tag,
                resp_schema_tag: o.resp_schema_tag,
                flags: o.flags,
            })
            .collect(),
        state_slots: state
            .slots
            .iter()
            .map(|s| NativeSlotInfo {
                slot_id: s.slot_id.clone(),
                magic: s.magic,
                version: s.version,
                byte_size: s.byte_size,
                blendable: s.blend.is_some(),
            })
            .collect(),
        evaluators: state
            .evaluators
            .iter()
            .map(|e| NativeEvaluatorInfo {
                eval_id: e.eval_id.clone(),
                slot_id: e.slot_id.clone(),
                flags: e.flags,
            })
            .collect(),
        panels: state
            .panels
            .iter()
            .map(|p| NativePanelInfo {
                panel_id: p.panel_id.clone(),
                title: p.title.clone(),
                slot_id: p.slot_id.clone(),
                flags: p.flags,
            })
            .collect(),
        overlays: state
            .overlays
            .iter()
            .map(|o| NativeOverlayInfo {
                overlay_id: o.overlay_id.clone(),
                slot_id: o.slot_id.clone(),
                flags: o.flags,
            })
            .collect(),
        root_dir: root.to_path_buf(),
        assets_dir: assets_dir.to_path_buf(),
        actors: state
            .actors
            .iter()
            .map(|a| NativeActorInfo {
                eval_id: a.eval_id.clone(),
                flags: a.flags,
                channels: a
                    .channels
                    .iter()
                    .map(|ch| NativeChannelInfo {
                        name: ch.name.clone(),
                        kind: ch.kind,
                        flags: ch.flags,
                        value: ch.value,
                        range: ch.range,
                    })
                    .collect(),
            })
            .collect(),
        libraries: state
            .libraries
            .iter()
            .map(|l| NativeLibraryInfo {
                library_id: l.library_id.clone(),
                title: l.title.clone(),
                slot_id: l.slot_id.clone(),
                flags: l.flags,
            })
            .collect(),
    };

    let setups = state.actors.iter().map(|a| a.setup).collect();
    let library_calls = state.libraries.iter().map(|l| (l.list, l.apply)).collect();
    Ok(BloodTables {
        desc,
        storage: BloodOwnedStorage {
            _strings: strings,
            _ops: ops,
            _slots: slots,
            _evaluators: evaluators,
            _panels: panels,
            _overlays: overlays,
            _actors: actors,
            _channels: channel_lists,
            _libraries: libraries,
        },
        info,
        setups,
        library_calls,
    })
}

fn cleanup_blood_shutdown(state: &BloodRegState, hooks: &BloodHooks) {
    if let Some(shutdown) = state.shutdown {
        let ext_ctx = state.ext_ctx;
        let _ = hooks.invoke("ba_ext_init_blood.shutdown", || {
            unsafe { shutdown(ext_ctx) };
            BA_EXT_OK
        });
    }
}

struct BloodHooks {
    enter: Option<BloodThreadEnterFn>,
    leave: Option<BloodThreadLeaveFn>,
    cdylib_trap: Option<BloodTrapCodeFn>,
    trap_code: Option<BloodTrapCodeFn>,
    trap_msg: Option<BloodTrapMsgFn>,
}

thread_local! {
    /// Active calls per loaded Blood library on this thread, keyed by its
    /// `blood_thread_leave` address. `blood_thread_leave` frees the thread's
    /// arena block and resets its watermark, so only the outermost call on a
    /// library may pair `blood_thread_enter` / `blood_thread_leave`: a host
    /// callback can re-enter the extension (actor_bind -> validate/setup) while
    /// the outer call still owns that arena and its drop list.
    static BLOOD_INVOKE_DEPTH: std::cell::RefCell<std::collections::BTreeMap<usize, usize>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

struct BloodDepthGuard(usize);

impl Drop for BloodDepthGuard {
    fn drop(&mut self) {
        BLOOD_INVOKE_DEPTH.with(|depth| {
            let mut map = depth.borrow_mut();
            if let Some(n) = map.get_mut(&self.0) {
                *n -= 1;
                if *n == 0 {
                    map.remove(&self.0);
                }
            }
        });
    }
}

impl BloodHooks {
    fn invoke<F>(&self, target: &str, f: F) -> NativeExtResult<i32>
    where
        F: FnOnce() -> i32,
    {
        struct LeaveGuard(Option<BloodThreadLeaveFn>);
        impl Drop for LeaveGuard {
            fn drop(&mut self) {
                if let Some(leave) = self.0.take() {
                    unsafe { leave() };
                }
            }
        }
        let key = self.leave.map_or(0, |f| f as usize);
        let nested = key != 0
            && BLOOD_INVOKE_DEPTH.with(|depth| {
                let mut map = depth.borrow_mut();
                let n = map.entry(key).or_insert(0);
                *n += 1;
                *n > 1
            });
        let _depth = (key != 0).then_some(BloodDepthGuard(key));
        let entered = if nested {
            1
        } else if let Some(enter) = self.enter {
            unsafe { enter() }
        } else {
            // No thread-enter hook means no matching leave hook is needed.
            1
        };
        let _guard = LeaveGuard(if !nested && entered == 0 {
            self.leave
        } else {
            None
        });
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let st = f();
            let trapped = self.cdylib_trap.map_or(0, |g| unsafe { g() });
            let trap_code = self.trap_code.map_or(0, |g| unsafe { g() });
            if trapped != 0 || trap_code != 0 {
                let code = if trap_code != 0 { trap_code } else { trapped };
                let msg = self
                    .trap_msg
                    .map(|g| unsafe {
                        let p = g();
                        if p.is_null() {
                            String::new()
                        } else {
                            CStr::from_ptr(p).to_string_lossy().into_owned()
                        }
                    })
                    .unwrap_or_default();
                return Err(NativeExtError::Trapped {
                    target: target.to_owned(),
                    code,
                    detail: msg,
                });
            }
            Ok(st)
        }));
        match outcome {
            Ok(res) => res,
            Err(_) => Err(NativeExtError::Panicked {
                target: target.to_owned(),
            }),
        }
    }
}

pub struct LoadedNativeExt {
    _lib: Library,
    /// Host copy, zero past the fields the extension was compiled with.
    desc: Box<BaExtDescriptor>,
    /// Owned strings and descriptor arrays backing the synthesized descriptor
    /// for pure-Blood extensions.
    _blood_storage: Option<BloodOwnedStorage>,
    setups: Vec<Option<ActorSetupFn>>,
    library_calls: Vec<(Option<LibraryListFn>, Option<LibraryApplyFn>)>,
    hooks: BloodHooks,
    pub info: NativeExtInfo,
    pub blood_package: Option<BloodPackageSpec>,
    pub manifest: Option<NativeExtManifest>,
    pub assets_dir: PathBuf,
}

fn resolve_assets_dir(package_root: Option<&Path>, canonical: &Path, root: &Path) -> PathBuf {
    if let Some(r) = package_root {
        let assets = r.join("assets");
        let chosen = if assets.is_dir() { assets } else { r.to_path_buf() };
        return fs::canonicalize(&chosen).unwrap_or(chosen);
    }
    let lib_root = canonical.parent().unwrap_or_else(|| Path::new("/"));
    for candidate in [
        lib_root.join("assets"),
        lib_root.join("..").join("assets"),
        lib_root.join("..").join("..").join("assets"),
    ] {
        if candidate.is_dir() {
            return fs::canonicalize(&candidate).unwrap_or(candidate);
        }
    }
    root.to_path_buf()
}

// SAFETY: Extensions own an opaque `ext_ctx` and all descriptor pointers live for the
// lifetime of `_lib`. Calls serialize through the registry `RwLock` or extension's own sync.
unsafe impl Send for LoadedNativeExt {}
unsafe impl Sync for LoadedNativeExt {}

impl Drop for LoadedNativeExt {
    fn drop(&mut self) {
        let d = &self.desc;
        if let Some(shutdown) = d.shutdown {
            let _ = self.hooks.invoke(&format!("{}.shutdown", self.info.ext_id), || {
                unsafe { shutdown(d.ext_ctx) };
                BA_EXT_OK
            });
        }
    }
}

impl LoadedNativeExt {
    /// Load a compiled native extension shared library and validate its `BaExtDescriptor`.
    ///
    /// # Safety
    /// Calls `dlopen` and executes the library's `ba_ext_init` or `ba_ext_init_blood` symbol.
    /// `host_api` must be either null or a valid pointer to a `'static` `BaHostApi` vtable.
    pub unsafe fn load(
        lib_path: &Path,
        host_api: *const c_void,
        blood_package: Option<BloodPackageSpec>,
        package_root: Option<&Path>,
    ) -> NativeExtResult<Self> {
        unsafe {
            Self::load_with_lookup(lib_path, host_api, None, blood_package, package_root)
        }
    }

    /// Load a compiled native extension with an explicit host API lookup for
    /// pure-Blood extensions. `None` falls back to [`default_host_lookup`].
    ///
    /// # Safety
    /// Calls `dlopen` and executes the library's extension entry point.
    pub unsafe fn load_with_lookup(
        lib_path: &Path,
        host_api: *const c_void,
        host_lookup: Option<BaHostLookupFn>,
        blood_package: Option<BloodPackageSpec>,
        package_root: Option<&Path>,
    ) -> NativeExtResult<Self> {
        unsafe {
            Self::load_with_lookup_manifest(
                lib_path,
                host_api,
                host_lookup,
                blood_package,
                package_root,
                None,
            )
        }
    }

    unsafe fn load_with_lookup_manifest(
        lib_path: &Path,
        host_api: *const c_void,
        host_lookup: Option<BaHostLookupFn>,
        blood_package: Option<BloodPackageSpec>,
        package_root: Option<&Path>,
        manifest: Option<&NativeExtManifest>,
    ) -> NativeExtResult<Self> {
        let canonical = fs::canonicalize(lib_path).unwrap_or_else(|_| lib_path.to_path_buf());
        let root = package_root
            .or_else(|| canonical.parent())
            .unwrap_or_else(|| Path::new("/"))
            .to_path_buf();
        let assets_dir = resolve_assets_dir(package_root, &canonical, &root);
        if assets_dir.to_str().is_none() {
            return Err(NativeExtError::LoadLibrary {
                path: canonical,
                message: "the assets directory path is not valid UTF-8".to_owned(),
            });
        }
        let lib = unsafe { Library::new(&canonical) }.map_err(|e| NativeExtError::LoadLibrary {
            path: canonical.clone(),
            message: e.to_string(),
        })?;

        let hooks = BloodHooks {
            enter: unsafe { lib.get::<BloodThreadEnterFn>(b"blood_thread_enter\0").ok().map(|s| *s) },
            leave: unsafe { lib.get::<BloodThreadLeaveFn>(b"blood_thread_leave\0").ok().map(|s| *s) },
            cdylib_trap: unsafe { lib.get::<BloodTrapCodeFn>(b"blood_cdylib_last_trap\0").ok().map(|s| *s) },
            trap_code: unsafe { lib.get::<BloodTrapCodeFn>(b"blood_last_trap_code\0").ok().map(|s| *s) },
            trap_msg: unsafe { lib.get::<BloodTrapMsgFn>(b"blood_last_trap_msg\0").ok().map(|s| *s) },
        };

        let blood_init = unsafe {
            lib.get::<BaExtInitBloodFn>(b"ba_ext_init_blood\0")
                .ok()
                .map(|s| *s)
        };
        if let Some(init_fn) = blood_init {
            return unsafe {
                Self::load_blood_v2(
                    lib,
                    canonical,
                    root,
                    assets_dir,
                    blood_package,
                    hooks,
                    init_fn,
                    host_lookup,
                )
            };
        }
        if manifest.is_some_and(|m| m.abi_version == BA_EXT_BLOOD_ABI_VERSION) {
            return Err(NativeExtError::MissingSymbol {
                path: canonical,
                symbol: "ba_ext_init_blood".to_owned(),
            });
        }
        let init_fn: BaExtInitFn = unsafe {
            *lib.get::<BaExtInitFn>(b"ba_ext_init\0").map_err(|_| {
                NativeExtError::MissingSymbol {
                    path: canonical.clone(),
                    symbol: "ba_ext_init".to_owned(),
                }
            })?
        };
        unsafe {
            Self::load_legacy_v2(
                lib,
                canonical,
                root,
                assets_dir,
                host_api,
                hooks,
                init_fn,
                blood_package,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn load_blood_v2(
        lib: Library,
        canonical: PathBuf,
        root: PathBuf,
        assets_dir: PathBuf,
        blood_package: Option<BloodPackageSpec>,
        hooks: BloodHooks,
        init_fn: BaExtInitBloodFn,
        host_lookup: Option<BaHostLookupFn>,
    ) -> NativeExtResult<Self> {
        let assets_text = assets_dir
            .to_str()
            .ok_or_else(|| NativeExtError::LoadLibrary {
                path: canonical.clone(),
                message: "the assets directory path is not valid UTF-8".to_owned(),
            })?;
        let state = BloodRegState::new(canonical.to_string_lossy().into_owned());
        let mut ctx = Box::new(BloodRegCtx {
            magic: BLOOD_REG_MAGIC,
            state: Mutex::new(state),
        });
        let reg_ctx = (&mut *ctx as *mut BloodRegCtx).cast::<c_void>();
        let actual_lookup = host_lookup.or_else(default_host_lookup);
        let init_result = {
            let _active = ActiveHostLookupGuard::new(actual_lookup);
            hooks.invoke("ba_ext_init_blood", || unsafe {
                init_fn(
                    BA_EXT_BLOOD_ABI_VERSION,
                    assets_text.as_ptr(),
                    assets_text.len(),
                    ba_ext_combined_host_lookup,
                    reg_ctx,
                )
            })
        };
        ctx.magic = 0;
        let state = {
            let mut guard = ctx.state.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut *guard, BloodRegState::new(String::new()))
        };
        drop(ctx);

        let init_result = match init_result {
            Ok(st) if st == BA_EXT_OK => Ok(()),
            Ok(st) => Err(NativeExtError::CallFailed {
                target: "ba_ext_init_blood".to_owned(),
                status: st,
                detail: fallback_detail("ba_ext_init_blood", st),
            }),
            Err(e) => Err(e),
        };
        if let Err(e) = init_result {
            cleanup_blood_shutdown(&state, &hooks);
            return Err(e);
        }
        let tables = match build_blood_tables(&state, &canonical, &root, &assets_dir) {
            Ok(tables) => tables,
            Err(e) => {
                cleanup_blood_shutdown(&state, &hooks);
                return Err(e);
            }
        };
        Ok(Self {
            _lib: lib,
            desc: tables.desc,
            setups: tables.setups,
            library_calls: tables.library_calls,
            hooks,
            info: tables.info,
            blood_package,
            manifest: None,
            assets_dir,
            _blood_storage: Some(tables.storage),
        })
    }

    /// Legacy C-shim v2 loader keyed on `ba_ext_init` returning a `BaExtDescriptor`.
    /// Retained until all legacy v2 callers are removed.
    #[allow(clippy::too_many_arguments)]
    unsafe fn load_legacy_v2(
        lib: Library,
        canonical: PathBuf,
        root: PathBuf,
        assets_dir: PathBuf,
        host_api: *const c_void,
        hooks: BloodHooks,
        init_fn: BaExtInitFn,
        blood_package: Option<BloodPackageSpec>,
    ) -> NativeExtResult<Self> {
        if let Ok(set_root) = unsafe { lib.get::<BaExtSetRootFn>(b"ba_ext_set_root\0") } {            let set_root = *set_root;
            let text = root
                .to_str()
                .and_then(|text| CString::new(text).ok())
                .ok_or_else(|| NativeExtError::LoadLibrary {
                    path: canonical.clone(),
                    message: "the package path is not valid UTF-8".to_owned(),
                })?;
            hooks.invoke("ba_ext_set_root", || {
                unsafe { set_root(text.as_ptr()) };
                BA_EXT_OK
            })?;
        }

        let mut raw_desc: *const BaExtDescriptor = ptr::null();
        hooks.invoke("ba_ext_init", || {
            raw_desc = unsafe { init_fn(host_api) };
            BA_EXT_OK
        })?;

        if raw_desc.is_null() {
            return Err(NativeExtError::InvalidDescriptor {
                ext_id: canonical.display().to_string(),
                detail: "ba_ext_init returned NULL".to_owned(),
            });
        }
        let [abi_version, struct_size] = unsafe { raw_desc.cast::<[u32; 2]>().read() };
        if abi_version != BA_EXT_ABI_VERSION {
            return Err(NativeExtError::AbiMismatch {
                path: canonical,
                expected: BA_EXT_ABI_VERSION,
                actual: abi_version,
            });
        }
        if (struct_size as usize) < DESCRIPTOR_MIN_BYTES {
            return Err(NativeExtError::StructSizeTooSmall {
                path: canonical,
                min: DESCRIPTOR_MIN_BYTES,
                actual: struct_size,
            });
        }
        // SAFETY: every field is an integer or a nullable pointer, so zero is
        // valid, and struct_size bytes of the extension's descriptor exist.
        let desc = unsafe {
            let mut desc = Box::new(std::mem::zeroed::<BaExtDescriptor>());
            ptr::copy_nonoverlapping(
                raw_desc.cast::<u8>(),
                ptr::from_mut(desc.as_mut()).cast::<u8>(),
                size_of::<BaExtDescriptor>().min(struct_size as usize),
            );
            desc
        };
        let d = desc.as_ref();

        let ext_id = unsafe { cstr_req(d.ext_id, "<unknown>", "ext_id") }?;
        let version = unsafe { cstr_req(d.version, &ext_id, "version") }?;
        let name = unsafe { cstr_opt(d.name, &ext_id, "name") }?;
        let summary = unsafe { cstr_opt(d.summary, &ext_id, "summary") }?;

        let mut ops = Vec::with_capacity(d.op_count);
        if d.op_count > 0 {
            if d.ops.is_null() {
                return Err(NativeExtError::InvalidDescriptor {
                    ext_id,
                    detail: "op_count > 0 but ops pointer is NULL".to_owned(),
                });
            }
            let slice = unsafe { std::slice::from_raw_parts(d.ops, d.op_count) };
            for item in slice {
                ops.push(NativeOpInfo {
                    name: unsafe { cstr_req(item.name, &ext_id, "op.name") }?,
                    doc: unsafe { cstr_opt(item.doc, &ext_id, "op.doc") }?,
                    req_schema_tag: item.req_schema_tag,
                    resp_schema_tag: item.resp_schema_tag,
                    flags: item.flags,
                });
            }
        }

        let mut state_slots = Vec::with_capacity(d.state_slot_count);
        if d.state_slot_count > 0 {
            if d.state_slots.is_null() {
                return Err(NativeExtError::InvalidDescriptor {
                    ext_id,
                    detail: "state_slot_count > 0 but state_slots pointer is NULL".to_owned(),
                });
            }
            let slice = unsafe { std::slice::from_raw_parts(d.state_slots, d.state_slot_count) };
            for item in slice {
                state_slots.push(NativeSlotInfo {
                    slot_id: unsafe { cstr_req(item.slot_id, &ext_id, "state_slot.slot_id") }?,
                    magic: item.magic,
                    version: item.version,
                    byte_size: item.byte_size,
                    blendable: item.blend.is_some(),
                });
            }
        }

        let mut evaluators = Vec::with_capacity(d.evaluator_count);
        if d.evaluator_count > 0 {
            if d.evaluators.is_null() {
                return Err(NativeExtError::InvalidDescriptor {
                    ext_id,
                    detail: "evaluator_count > 0 but evaluators pointer is NULL".to_owned(),
                });
            }
            let slice = unsafe { std::slice::from_raw_parts(d.evaluators, d.evaluator_count) };
            for item in slice {
                evaluators.push(NativeEvaluatorInfo {
                    eval_id: unsafe { cstr_req(item.eval_id, &ext_id, "evaluator.eval_id") }?,
                    slot_id: unsafe { cstr_opt(item.slot_id, &ext_id, "evaluator.slot_id") }?,
                    flags: item.flags,
                });
            }
        }

        let mut panels = Vec::with_capacity(d.panel_count);
        if d.panel_count > 0 {
            if d.panels.is_null() {
                return Err(NativeExtError::InvalidDescriptor {
                    ext_id,
                    detail: "panel_count > 0 but panels pointer is NULL".to_owned(),
                });
            }
            let slice = unsafe { std::slice::from_raw_parts(d.panels, d.panel_count) };
            for item in slice {
                panels.push(NativePanelInfo {
                    panel_id: unsafe { cstr_req(item.panel_id, &ext_id, "panel.panel_id") }?,
                    title: unsafe { cstr_opt(item.title, &ext_id, "panel.title") }?,
                    slot_id: unsafe { cstr_opt(item.slot_id, &ext_id, "panel.slot_id") }?,
                    flags: item.flags,
                });
            }
        }

        let mut overlays = Vec::with_capacity(d.overlay_count);
        if d.overlay_count > 0 {
            if d.overlays.is_null() {
                return Err(NativeExtError::InvalidDescriptor {
                    ext_id,
                    detail: "overlay_count > 0 but overlays pointer is NULL".to_owned(),
                });
            }
            let slice = unsafe { std::slice::from_raw_parts(d.overlays, d.overlay_count) };
            for item in slice {
                overlays.push(NativeOverlayInfo {
                    overlay_id: unsafe { cstr_req(item.overlay_id, &ext_id, "overlay.overlay_id") }?,
                    slot_id: unsafe { cstr_opt(item.slot_id, &ext_id, "overlay.slot_id") }?,
                    flags: item.flags,
                });
            }
        }

        let mut actors = Vec::new();
        let mut setups = Vec::new();
        for item in unsafe { sized_elements(d.actors, d.actor_count, &ext_id, "actor") }? {
            let eval_id = unsafe { cstr_req(item.eval_id, &ext_id, "actor.eval_id") }?;
            if !evaluators.iter().any(|e: &NativeEvaluatorInfo| e.eval_id == eval_id) {
                return Err(NativeExtError::InvalidDescriptor {
                    ext_id,
                    detail: format!("actor names unknown evaluator '{eval_id}'"),
                });
            }
            if item.channel_count > 0 && item.channels.is_null() {
                return Err(NativeExtError::InvalidDescriptor {
                    ext_id,
                    detail: format!("actor '{eval_id}' has channels but a NULL pointer"),
                });
            }
            let mut channels: Vec<NativeChannelInfo> = Vec::new();
            for index in 0..item.channel_count {
                let c = unsafe { &*item.channels.add(index) };
                let name = unsafe { cstr_req(c.name, &ext_id, "channel.name") }?;
                let kind = ChannelKind::from_code(c.kind)
                    .filter(|_| {
                        !name.is_empty()
                            && c.value.iter().chain([&c.min, &c.max]).all(|v| v.is_finite())
                            && channels.iter().all(|other| other.name != name)
                    })
                    .ok_or_else(|| NativeExtError::InvalidDescriptor {
                        ext_id: ext_id.clone(),
                        detail: format!("actor '{eval_id}' has an invalid channel '{name}'"),
                    })?;
                channels.push(NativeChannelInfo {
                    name,
                    kind,
                    flags: c.flags,
                    value: c.value,
                    range: [c.min, c.max],
                });
            }
            setups.push(item.setup);
            actors.push(NativeActorInfo {
                eval_id,
                flags: item.flags,
                channels,
            });
        }
        let mut libraries = Vec::new();
        let mut library_calls = Vec::new();
        for item in unsafe { sized_elements(d.libraries, d.library_count, &ext_id, "library") }? {
            libraries.push(NativeLibraryInfo {
                library_id: unsafe { cstr_req(item.library_id, &ext_id, "library.library_id") }?,
                title: unsafe { cstr_opt(item.title, &ext_id, "library.title") }?,
                slot_id: unsafe { cstr_opt(item.slot_id, &ext_id, "library.slot_id") }?,
                flags: item.flags,
            });
            library_calls.push((item.list, item.apply));
        }

        let info = NativeExtInfo {
            ext_id,
            version,
            name,
            summary,
            library_path: canonical.to_string_lossy().into_owned(),
            ops,
            state_slots,
            evaluators,
            panels,
            overlays,
            root_dir: root,
            assets_dir: assets_dir.clone(),
            actors,
            libraries,
        };

        Ok(Self {
            _lib: lib,
            desc,
            _blood_storage: None,
            setups,
            library_calls,
            hooks,
            info,
            blood_package,
            manifest: None,
            assets_dir,
        })
    }

    fn desc(&self) -> &BaExtDescriptor {
        &self.desc
    }

    fn check(target: &str, status: i32, what: &str) -> NativeExtResult<()> {
        if status == BA_EXT_OK {
            return Ok(());
        }
        Err(NativeExtError::CallFailed {
            target: target.to_owned(),
            status,
            detail: fallback_detail(what, status),
        })
    }

    fn check_out(target: &str, status: i32, what: &str, out: &HostOutBuf) -> NativeExtResult<()> {
        if status == BA_EXT_OK {
            return Ok(());
        }
        Err(NativeExtError::CallFailed {
            target: target.to_owned(),
            status,
            detail: out
                .error_detail()
                .unwrap_or_else(|| fallback_detail(what, status)),
        })
    }

    fn actor_setup(
        &self,
        idx: usize,
        scene_handle: u64,
        entity: &str,
        state: &[u8],
    ) -> NativeExtResult<bool> {
        let Some(setup) = self.setups[idx] else {
            return Ok(false);
        };
        let target = format!("{}.setup", self.info.actors[idx].eval_id);
        let entity = CString::new(entity).map_err(|_| NativeExtError::CallFailed {
            target: target.clone(),
            status: BA_EXT_ERR_INVALID_ARG,
            detail: "entity name contains NUL".to_owned(),
        })?;
        let ctx = self.desc.ext_ctx;
        let status = self.hooks.invoke(&target, || unsafe {
            setup(ctx, scene_handle, entity.as_ptr(), state.as_ptr(), state.len())
        })?;
        Self::check(&target, status, "actor setup")?;
        Ok(true)
    }

    fn library_list(&self, idx: usize) -> NativeExtResult<Vec<u8>> {
        let target = format!("{}.list", self.info.libraries[idx].library_id);
        let list = self.library_calls[idx]
            .0
            .ok_or_else(|| NativeExtError::InvalidDescriptor {
                ext_id: self.info.ext_id.clone(),
                detail: format!("'{target}' is NULL"),
            })?;
        let ctx = self.desc.ext_ctx;
        let mut out = HostOutBuf::new();
        let status = self
            .hooks
            .invoke(&target, || unsafe { list(ctx, out.as_mut_ptr()) })?;
        Self::check_out(&target, status, "library listing", &out)?;
        out.into_vec()
    }

    fn library_apply(&self, idx: usize, item: &str, state: &[u8]) -> NativeExtResult<ApplyResult> {
        let target = format!("{}.apply", self.info.libraries[idx].library_id);
        let apply = self.library_calls[idx]
            .1
            .ok_or_else(|| NativeExtError::InvalidDescriptor {
                ext_id: self.info.ext_id.clone(),
                detail: format!("'{target}' is NULL"),
            })?;
        let item = CString::new(item).map_err(|_| NativeExtError::CallFailed {
            target: target.clone(),
            status: BA_EXT_ERR_INVALID_ARG,
            detail: "item id contains NUL".to_owned(),
        })?;
        let ctx = self.desc.ext_ctx;
        let mut out = HostOutBuf::new();
        let status = self.hooks.invoke(&target, || unsafe {
            apply(ctx, item.as_ptr(), state.as_ptr(), state.len(), out.as_mut_ptr())
        })?;
        Self::check_out(&target, status, "library apply", &out)?;
        decode_apply(&out.into_vec()?)
    }

    pub fn call_op(
        &self,
        op_idx: usize,
        scene_handle: u64,
        req: &[u8],
    ) -> NativeExtResult<Vec<u8>> {
        let d = self.desc();
        let ops = unsafe { std::slice::from_raw_parts(d.ops, d.op_count) };
        let op = &ops[op_idx];
        let op_name = &self.info.ops[op_idx].name;
        let call = op.call.ok_or_else(|| NativeExtError::InvalidDescriptor {
            ext_id: self.info.ext_id.clone(),
            detail: format!("op '{op_name}' has NULL call function pointer"),
        })?;
        let mut out = HostOutBuf::new();
        let st = self.hooks.invoke(op_name, || unsafe {
            call(d.ext_ctx, scene_handle, req.as_ptr(), req.len(), out.as_mut_ptr())
        })?;
        Self::check_out(op_name, st, "op", &out)?;
        out.into_vec()
    }

    pub fn default_state(&self, slot_idx: usize) -> NativeExtResult<Vec<u8>> {
        let d = self.desc();
        let slots = unsafe { std::slice::from_raw_parts(d.state_slots, d.state_slot_count) };
        let sl = &slots[slot_idx];
        let slot_id = &self.info.state_slots[slot_idx].slot_id;
        let f = sl
            .default_bytes
            .ok_or_else(|| NativeExtError::InvalidDescriptor {
                ext_id: self.info.ext_id.clone(),
                detail: format!("state slot '{slot_id}' has NULL default_bytes pointer"),
            })?;
        let mut out = HostOutBuf::new();
        let st = self.hooks.invoke(slot_id, || unsafe {
            f(d.ext_ctx, out.as_mut_ptr())
        })?;
        Self::check_out(
            &format!("{slot_id}.default_bytes"),
            st,
            "default_bytes",
            &out,
        )?;
        let bytes = out.into_vec()?;
        if sl.byte_size > 0 && bytes.len() != sl.byte_size as usize {
            return Err(NativeExtError::InvalidBinary {
                format: "state_slot",
                detail: format!(
                    "slot '{slot_id}' expected {} bytes, default_bytes produced {}",
                    sl.byte_size,
                    bytes.len()
                ),
            });
        }
        Ok(bytes)
    }

    pub fn validate_state(&self, slot_idx: usize, bytes: &[u8]) -> NativeExtResult<()> {
        let d = self.desc();
        let slots = unsafe { std::slice::from_raw_parts(d.state_slots, d.state_slot_count) };
        let sl = &slots[slot_idx];
        let slot_id = &self.info.state_slots[slot_idx].slot_id;
        if sl.byte_size > 0 && bytes.len() != sl.byte_size as usize {
            return Err(NativeExtError::InvalidBinary {
                format: "state_slot",
                detail: format!(
                    "slot '{slot_id}' requires exactly {} bytes, got {}",
                    sl.byte_size,
                    bytes.len()
                ),
            });
        }
        if let Some(f) = sl.validate {
            let st = self.hooks.invoke(slot_id, || unsafe {
                f(d.ext_ctx, bytes.as_ptr(), bytes.len())
            })?;
            if st != BA_EXT_OK {
                return Err(NativeExtError::CallFailed {
                    target: format!("{slot_id}.validate"),
                    status: st,
                    detail: "state validation rejected bytes".to_owned(),
                });
            }
        }
        Ok(())
    }

    pub fn blend_state(
        &self,
        slot_idx: usize,
        a: &[u8],
        b: &[u8],
        t: f32,
    ) -> NativeExtResult<Vec<u8>> {
        if !t.is_finite() {
            return Err(NativeExtError::CallFailed {
                target: "blend_state".to_owned(),
                status: BA_EXT_ERR_INVALID_ARG,
                detail: "blend factor t must be finite".to_owned(),
            });
        }
        let d = self.desc();
        let slots = unsafe { std::slice::from_raw_parts(d.state_slots, d.state_slot_count) };
        let sl = &slots[slot_idx];
        let slot_id = &self.info.state_slots[slot_idx].slot_id;
        let f = sl.blend.ok_or_else(|| NativeExtError::CallFailed {
            target: format!("{slot_id}.blend"),
            status: BA_EXT_ERR_NOT_FOUND,
            detail: "state slot does not implement blend()".to_owned(),
        })?;
        let mut out = HostOutBuf::new();
        let st = self.hooks.invoke(slot_id, || unsafe {
            f(
                d.ext_ctx,
                a.as_ptr(),
                a.len(),
                b.as_ptr(),
                b.len(),
                t,
                out.as_mut_ptr(),
            )
        })?;
        Self::check_out(&format!("{slot_id}.blend"), st, "blend", &out)?;
        out.into_vec()
    }

    pub fn eval(
        &self,
        eval_idx: usize,
        slot_bytes: &[u8],
        frame: f32,
        inputs: &[u8],
    ) -> NativeExtResult<Vec<u8>> {
        let d = self.desc();
        let evals = unsafe { std::slice::from_raw_parts(d.evaluators, d.evaluator_count) };
        let ev = &evals[eval_idx];
        let eval_id = &self.info.evaluators[eval_idx].eval_id;
        let f = ev.eval.ok_or_else(|| NativeExtError::InvalidDescriptor {
            ext_id: self.info.ext_id.clone(),
            detail: format!("evaluator '{eval_id}' has NULL eval pointer"),
        })?;
        let mut out = HostOutBuf::new();
        let st = self.hooks.invoke(eval_id, || unsafe {
            f(
                d.ext_ctx,
                slot_bytes.as_ptr(),
                slot_bytes.len(),
                frame,
                inputs.as_ptr(),
                inputs.len(),
                out.as_mut_ptr(),
            )
        })?;
        Self::check_out(eval_id, st, "evaluator", &out)?;
        out.into_vec()
    }

    pub fn build_panel(&self, panel_idx: usize, slot_bytes: &[u8]) -> NativeExtResult<Vec<u8>> {
        let d = self.desc();
        let panels = unsafe { std::slice::from_raw_parts(d.panels, d.panel_count) };
        let p = &panels[panel_idx];
        let panel_id = &self.info.panels[panel_idx].panel_id;
        let f = p
            .build_panel
            .ok_or_else(|| NativeExtError::InvalidDescriptor {
                ext_id: self.info.ext_id.clone(),
                detail: format!("panel '{panel_id}' has NULL build_panel pointer"),
            })?;
        let mut out = HostOutBuf::new();
        let st = self.hooks.invoke(panel_id, || unsafe {
            f(
                d.ext_ctx,
                slot_bytes.as_ptr(),
                slot_bytes.len(),
                out.as_mut_ptr(),
            )
        })?;
        Self::check_out(panel_id, st, "build_panel", &out)?;
        let bytes = out.into_vec()?;
        // Validate strict BPN2 binary layout fail-closed.
        let _ = decode_panel_v2(&bytes)?;
        Ok(bytes)
    }

    pub fn build_overlay(
        &self,
        overlay_idx: usize,
        slot_bytes: &[u8],
        frame: f32,
    ) -> NativeExtResult<Vec<u8>> {
        let d = self.desc();
        let overlays = unsafe { std::slice::from_raw_parts(d.overlays, d.overlay_count) };
        let ov = &overlays[overlay_idx];
        let overlay_id = &self.info.overlays[overlay_idx].overlay_id;
        let f = ov
            .build_overlay
            .ok_or_else(|| NativeExtError::InvalidDescriptor {
                ext_id: self.info.ext_id.clone(),
                detail: format!("overlay '{overlay_id}' has NULL build_overlay pointer"),
            })?;
        let mut out = HostOutBuf::new();
        let st = self.hooks.invoke(overlay_id, || unsafe {
            f(
                d.ext_ctx,
                slot_bytes.as_ptr(),
                slot_bytes.len(),
                frame,
                out.as_mut_ptr(),
            )
        })?;
        Self::check_out(overlay_id, st, "build_overlay", &out)?;
        let bytes = out.into_vec()?;
        let _ = decode_overlay_v1(&bytes)?;
        Ok(bytes)
    }

    pub fn overlay_event(
        &self,
        overlay_idx: usize,
        slot_bytes: &[u8],
        event_bytes: &[u8],
    ) -> NativeExtResult<Vec<u8>> {
        let d = self.desc();
        let overlays = unsafe { std::slice::from_raw_parts(d.overlays, d.overlay_count) };
        let ov = &overlays[overlay_idx];
        let overlay_id = &self.info.overlays[overlay_idx].overlay_id;
        let f = ov.on_event.ok_or_else(|| NativeExtError::CallFailed {
            target: format!("{overlay_id}.on_event"),
            status: BA_EXT_ERR_NOT_FOUND,
            detail: "overlay does not implement on_event".to_owned(),
        })?;
        let mut out = HostOutBuf::new();
        let st = self.hooks.invoke(overlay_id, || unsafe {
            f(
                d.ext_ctx,
                slot_bytes.as_ptr(),
                slot_bytes.len(),
                event_bytes.as_ptr(),
                event_bytes.len(),
                out.as_mut_ptr(),
            )
        })?;
        Self::check_out(&format!("{overlay_id}.on_event"), st, "on_event", &out)?;
        out.into_vec()
    }
}

#[derive(Default)]
struct RegistryInner {
    exts: BTreeMap<String, Arc<LoadedNativeExt>>,
    ops: BTreeMap<String, (String, usize)>,
    slots: BTreeMap<String, (String, usize)>,
    evaluators: BTreeMap<String, (String, usize)>,
    panels: BTreeMap<String, (String, usize)>,
    overlays: BTreeMap<String, (String, usize)>,
    actors: BTreeMap<String, (String, usize)>,
    libraries: BTreeMap<String, (String, usize)>,
}

/// Thread-safe generic host registry of loaded `ba-ext` v2 native extensions.
pub struct NativeExtRegistry {
    inner: RwLock<RegistryInner>,
    host_lookup: AtomicPtr<c_void>,
}

impl Default for NativeExtRegistry {
    fn default() -> Self {
        Self {
            inner: RwLock::new(RegistryInner::default()),
            host_lookup: AtomicPtr::new(ptr::null_mut()),
        }
    }
}

impl NativeExtRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a registry whose pure-Blood extensions resolve host API names
    /// through `lookup`.
    pub fn with_host_lookup(lookup: BaHostLookupFn) -> Self {
        let registry = Self::new();
        registry.set_host_lookup(lookup);
        registry
    }

    /// Set the host API lookup stored on this registry for subsequent loads.
    pub fn set_host_lookup(&self, lookup: BaHostLookupFn) {
        self.host_lookup
            .store(lookup as *const () as *mut c_void, Ordering::Release);
    }

    fn stored_host_lookup(&self) -> Option<BaHostLookupFn> {
        let p = self.host_lookup.load(Ordering::Acquire);
        if p.is_null() {
            None
        } else {
            // SAFETY: only non-null function pointers are stored here.
            Some(unsafe { std::mem::transmute::<*mut c_void, BaHostLookupFn>(p) })
        }
    }

    /// Load an extension from either an `extension.toml` manifest path, an extension directory
    /// containing `extension.toml`, or directly from a compiled shared library path.
    ///
    /// # Safety
    /// Executes `ba_ext_init(host_api)` or `ba_ext_init_blood` inside the loaded shared library.
    pub unsafe fn load_path(
        &self,
        path: &Path,
        host_api: *const c_void,
    ) -> NativeExtResult<NativeExtInfo> {
        unsafe { self.load_path_with_lookup(path, host_api, self.stored_host_lookup()) }
    }

    /// Load an extension with an explicit pure-Blood host lookup.
    ///
    /// # Safety
    /// Executes `ba_ext_init(host_api)` or `ba_ext_init_blood` inside the loaded shared library.
    pub unsafe fn load_path_with_lookup(
        &self,
        path: &Path,
        host_api: *const c_void,
        host_lookup: Option<BaHostLookupFn>,
    ) -> NativeExtResult<NativeExtInfo> {
        let (lib_path, blood_pkg, root, manifest) = if path.is_dir() {
            let m = parse_manifest_toml(&path.join("extension.toml"))?;
            let lib = m.library_path.clone().ok_or_else(|| NativeExtError::LoadLibrary {
                path: path.to_path_buf(),
                message: format!("compiled library '{}' not found under extension root", m.library_name),
            })?;
            let pkg = m.blood_package.clone();
            let root = m.root_dir.clone();
            (lib, pkg, Some(root), Some(m))
        } else if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("extension.toml"))
        {
            let m = parse_manifest_toml(path)?;
            let lib = m.library_path.clone().ok_or_else(|| NativeExtError::LoadLibrary {
                path: path.to_path_buf(),
                message: format!("compiled library '{}' not found under extension root", m.library_name),
            })?;
            let pkg = m.blood_package.clone();
            let root = m.root_dir.clone();
            (lib, pkg, Some(root), Some(m))
        } else {
            (path.to_path_buf(), None, None, None)
        };

        let mut loaded = unsafe {
            LoadedNativeExt::load_with_lookup_manifest(
                &lib_path,
                host_api,
                host_lookup,
                blood_pkg,
                root.as_deref(),
                manifest.as_ref(),
            )
        }?;
        loaded.manifest = manifest;
        let loaded = Arc::new(loaded);
        let info = loaded.info.clone();
        let ext_id = info.ext_id.clone();

        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if g.exts.contains_key(&ext_id) {
            // Already loaded idempotently from the same library? Return existing info.
            if g.exts[&ext_id].info.library_path == info.library_path {
                return Ok(g.exts[&ext_id].info.clone());
            }
            return Err(NativeExtError::Duplicate {
                kind: "extension",
                name: ext_id,
            });
        }
        for op in &info.ops {
            if g.ops.contains_key(&op.name) {
                return Err(NativeExtError::Duplicate {
                    kind: "op",
                    name: op.name.clone(),
                });
            }
        }
        for sl in &info.state_slots {
            if g.slots.contains_key(&sl.slot_id) {
                return Err(NativeExtError::Duplicate {
                    kind: "state_slot",
                    name: sl.slot_id.clone(),
                });
            }
        }
        for ev in &info.evaluators {
            if g.evaluators.contains_key(&ev.eval_id) {
                return Err(NativeExtError::Duplicate {
                    kind: "evaluator",
                    name: ev.eval_id.clone(),
                });
            }
        }
        for p in &info.panels {
            if g.panels.contains_key(&p.panel_id) {
                return Err(NativeExtError::Duplicate {
                    kind: "panel",
                    name: p.panel_id.clone(),
                });
            }
        }
        for ov in &info.overlays {
            if g.overlays.contains_key(&ov.overlay_id) {
                return Err(NativeExtError::Duplicate {
                    kind: "overlay",
                    name: ov.overlay_id.clone(),
                });
            }
        }

        for a in &info.actors {
            if g.actors.contains_key(&a.eval_id) {
                return Err(NativeExtError::Duplicate {
                    kind: "actor",
                    name: a.eval_id.clone(),
                });
            }
        }
        for l in &info.libraries {
            if g.libraries.contains_key(&l.library_id) {
                return Err(NativeExtError::Duplicate {
                    kind: "library",
                    name: l.library_id.clone(),
                });
            }
        }

        for (i, a) in info.actors.iter().enumerate() {
            g.actors.insert(a.eval_id.clone(), (ext_id.clone(), i));
        }
        for (i, l) in info.libraries.iter().enumerate() {
            g.libraries.insert(l.library_id.clone(), (ext_id.clone(), i));
        }
        for (i, op) in info.ops.iter().enumerate() {
            g.ops.insert(op.name.clone(), (ext_id.clone(), i));
        }
        for (i, sl) in info.state_slots.iter().enumerate() {
            g.slots.insert(sl.slot_id.clone(), (ext_id.clone(), i));
        }
        for (i, ev) in info.evaluators.iter().enumerate() {
            g.evaluators.insert(ev.eval_id.clone(), (ext_id.clone(), i));
        }
        for (i, p) in info.panels.iter().enumerate() {
            g.panels.insert(p.panel_id.clone(), (ext_id.clone(), i));
        }
        for (i, ov) in info.overlays.iter().enumerate() {
            g.overlays.insert(ov.overlay_id.clone(), (ext_id.clone(), i));
        }
        g.exts.insert(ext_id, loaded);
        Ok(info)
    }

    /// Discover all installed native v2 extensions and load those with compiled libraries.
    /// Returns `(loaded_infos, errors)` — never swallows errors silently.
    ///
    /// # Safety
    /// Executes `ba_ext_init(host_api)` inside each discovered library.
    pub unsafe fn discover_and_load(
        &self,
        extra_dirs: &[PathBuf],
        project_dir: Option<&Path>,
        host_api: *const c_void,
    ) -> (Vec<NativeExtInfo>, Vec<NativeExtError>) {
        let (manifests, mut errors) = discover_manifests(extra_dirs, project_dir);
        let mut loaded = Vec::new();
        for m in manifests {
            match unsafe { self.load_path(&m.manifest_path, host_api) } {
                Ok(info) => loaded.push(info),
                Err(e) => errors.push(e),
            }
        }
        (loaded, errors)
    }

    pub fn list(&self) -> Vec<NativeExtInfo> {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        g.exts.values().map(|e| e.info.clone()).collect()
    }

    pub fn get_extension(&self, ext_id: &str) -> Option<NativeExtInfo> {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        g.exts.get(ext_id).map(|e| e.info.clone())
    }

    pub fn blood_packages(&self) -> Vec<BloodPackageSpec> {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        g.exts
            .values()
            .filter_map(|e| e.blood_package.clone())
            .collect()
    }

    pub fn call_op(
        &self,
        op_name: &str,
        scene_handle: u64,
        req: &[u8],
    ) -> NativeExtResult<Vec<u8>> {
        let (ext, idx) = {
            let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
            let (ext_id, idx) = g.ops.get(op_name).ok_or_else(|| NativeExtError::NotFound {
                kind: "op",
                name: op_name.to_owned(),
            })?;
            (Arc::clone(&g.exts[ext_id]), *idx)
        };
        ext.call_op(idx, scene_handle, req)
    }

    pub fn default_state(&self, slot_id: &str) -> NativeExtResult<Vec<u8>> {
        let (ext, idx) = {
            let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
            let (ext_id, idx) = g.slots.get(slot_id).ok_or_else(|| NativeExtError::NotFound {
                kind: "state_slot",
                name: slot_id.to_owned(),
            })?;
            (Arc::clone(&g.exts[ext_id]), *idx)
        };
        ext.default_state(idx)
    }

    pub fn validate_state(&self, slot_id: &str, bytes: &[u8]) -> NativeExtResult<()> {
        let (ext, idx) = {
            let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
            let (ext_id, idx) = g.slots.get(slot_id).ok_or_else(|| NativeExtError::NotFound {
                kind: "state_slot",
                name: slot_id.to_owned(),
            })?;
            (Arc::clone(&g.exts[ext_id]), *idx)
        };
        ext.validate_state(idx, bytes)
    }

    pub fn blend_state(
        &self,
        slot_id: &str,
        a: &[u8],
        b: &[u8],
        t: f32,
    ) -> NativeExtResult<Vec<u8>> {
        let (ext, idx) = {
            let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
            let (ext_id, idx) = g.slots.get(slot_id).ok_or_else(|| NativeExtError::NotFound {
                kind: "state_slot",
                name: slot_id.to_owned(),
            })?;
            (Arc::clone(&g.exts[ext_id]), *idx)
        };
        ext.blend_state(idx, a, b, t)
    }

    pub fn eval(
        &self,
        eval_id: &str,
        slot_bytes: &[u8],
        frame: f32,
        inputs: &[u8],
    ) -> NativeExtResult<Vec<u8>> {
        let (ext, idx) = {
            let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
            let (ext_id, idx) = g
                .evaluators
                .get(eval_id)
                .ok_or_else(|| NativeExtError::NotFound {
                    kind: "evaluator",
                    name: eval_id.to_owned(),
                })?;
            (Arc::clone(&g.exts[ext_id]), *idx)
        };
        ext.eval(idx, slot_bytes, frame, inputs)
    }

    /// The extension ID that owns `eval_id`, or `None` when it is not loaded.
    pub fn extension_id_for_evaluator(&self, eval_id: &str) -> Option<String> {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        g.evaluators.get(eval_id).map(|(ext_id, _)| ext_id.clone())
    }

    /// The parsed `extension.toml` manifest for the extension owning `eval_id`, if loaded from one.
    pub fn manifest_for_evaluator(&self, eval_id: &str) -> Option<NativeExtManifest> {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let (ext_id, _) = g.evaluators.get(eval_id)?;
        g.exts.get(ext_id)?.manifest.clone()
    }

    /// The parsed `extension.toml` manifest for `ext_id`, if loaded from one.
    pub fn manifest_for_extension(&self, ext_id: &str) -> Option<NativeExtManifest> {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        g.exts.get(ext_id)?.manifest.clone()
    }

    /// The state slot an evaluator reads, or `None` when it is not loaded.
    pub fn slot_id_for_evaluator(&self, eval_id: &str) -> Option<String> {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let (ext_id, idx) = g.evaluators.get(eval_id)?;
        Some(g.exts[ext_id].info.evaluators[*idx].slot_id.clone())
    }

    /// The actor descriptor published for an evaluator, if any.
    pub fn actor(&self, eval_id: &str) -> Option<NativeActorInfo> {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let (ext_id, idx) = g.actors.get(eval_id)?;
        Some(g.exts[ext_id].info.actors[*idx].clone())
    }

    /// Run an actor's setup callback. False when it has none.
    pub fn actor_setup(
        &self,
        eval_id: &str,
        scene_handle: u64,
        entity: &str,
        state: &[u8],
    ) -> NativeExtResult<bool> {
        let (ext, idx) = {
            let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
            let Some((ext_id, idx)) = g.actors.get(eval_id) else {
                return Ok(false);
            };
            (Arc::clone(&g.exts[ext_id]), *idx)
        };
        ext.actor_setup(idx, scene_handle, entity, state)
    }

    fn library(&self, library_id: &str) -> NativeExtResult<(Arc<LoadedNativeExt>, usize)> {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let (ext_id, idx) =
            g.libraries
                .get(library_id)
                .ok_or_else(|| NativeExtError::NotFound {
                    kind: "library",
                    name: library_id.to_owned(),
                })?;
        Ok((Arc::clone(&g.exts[ext_id]), *idx))
    }

    pub fn library_info(&self, library_id: &str) -> NativeExtResult<NativeLibraryInfo> {
        let (ext, idx) = self.library(library_id)?;
        Ok(ext.info.libraries[idx].clone())
    }

    /// The packed `BLB1` listing, checked before it is returned.
    pub fn library_listing(&self, library_id: &str) -> NativeExtResult<(Vec<u8>, Vec<LibraryItem>)> {
        let (ext, idx) = self.library(library_id)?;
        let bytes = ext.library_list(idx)?;
        let items = decode_library(&bytes)?;
        Ok((bytes, items))
    }

    pub fn library_apply(
        &self,
        library_id: &str,
        item_id: &str,
        state: &[u8],
    ) -> NativeExtResult<ApplyResult> {
        let (ext, idx) = self.library(library_id)?;
        ext.library_apply(idx, item_id, state)
    }

    pub fn build_panel(&self, panel_id: &str, slot_bytes: &[u8]) -> NativeExtResult<Vec<u8>> {
        let (ext, idx) = {
            let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
            let (ext_id, idx) = g
                .panels
                .get(panel_id)
                .ok_or_else(|| NativeExtError::NotFound {
                    kind: "panel",
                    name: panel_id.to_owned(),
                })?;
            (Arc::clone(&g.exts[ext_id]), *idx)
        };
        ext.build_panel(idx, slot_bytes)
    }

    pub fn build_overlay(
        &self,
        overlay_id: &str,
        slot_bytes: &[u8],
        frame: f32,
    ) -> NativeExtResult<Vec<u8>> {
        let (ext, idx) = {
            let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
            let (ext_id, idx) = g
                .overlays
                .get(overlay_id)
                .ok_or_else(|| NativeExtError::NotFound {
                    kind: "overlay",
                    name: overlay_id.to_owned(),
                })?;
            (Arc::clone(&g.exts[ext_id]), *idx)
        };
        ext.build_overlay(idx, slot_bytes, frame)
    }

    pub fn overlay_event(
        &self,
        overlay_id: &str,
        slot_bytes: &[u8],
        event_bytes: &[u8],
    ) -> NativeExtResult<Vec<u8>> {
        let (ext, idx) = {
            let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
            let (ext_id, idx) = g
                .overlays
                .get(overlay_id)
                .ok_or_else(|| NativeExtError::NotFound {
                    kind: "overlay",
                    name: overlay_id.to_owned(),
                })?;
            (Arc::clone(&g.exts[ext_id]), *idx)
        };
        ext.overlay_event(idx, slot_bytes, event_bytes)
    }

    pub fn slot_id_for_panel(&self, panel_id: &str) -> Option<String> {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let (ext_id, idx) = g.panels.get(panel_id)?;
        let s = &g.exts.get(ext_id)?.info.panels[*idx].slot_id;
        (!s.is_empty()).then(|| s.clone())
    }

    pub fn slot_id_for_overlay(&self, overlay_id: &str) -> Option<String> {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let (ext_id, idx) = g.overlays.get(overlay_id)?;
        let s = &g.exts.get(ext_id)?.info.overlays[*idx].slot_id;
        (!s.is_empty()).then(|| s.clone())
    }
}