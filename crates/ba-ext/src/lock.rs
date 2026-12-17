//! Project lockfile (`baku.extensions.lock`), content-addressed blob store (CAS),
//! atomic updates, install/remove, and fail-closed verification.

use crate::archive::read_archive_bytes;
use crate::error::{ExtError, ExtErrorCode, ExtResult};
use crate::index::ExtensionIndex;
use crate::jcs::{
    blake3_hex, compute_package_root, decode_hex32, encode_hex, jcs_blake3_hex, parse_json_strict,
    to_jcs_string,
};
use crate::manifest::{
    DEFAULT_LOCAL_GRANTS, ExtensionManifest, HOST_BLENDER_VERSION, HOST_RUNTIME_ABI,
    IntegrityTable, is_integrity_excluded, parse_effect, parse_integrity_strict,
};
use crate::path_hygiene::{check_no_collisions, validate_rel_path};
use crate::semver::SemVer;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub const LOCKFILE_SCHEMA: &str = "baku.extensions.lock/1";
pub const LOCKFILE_NAME: &str = "baku.extensions.lock";
pub const ENV_EXTENSIONS_PROJECT: &str = "BAKU_EXTENSIONS_PROJECT";

static ATOMIC_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostPin {
    pub abi: String,
    pub blender: String,
}

impl Default for HostPin {
    fn default() -> Self {
        Self {
            abi: HOST_RUNTIME_ABI.to_string(),
            blender: HOST_BLENDER_VERSION.to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockedAsset {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    pub bytes: u64,
    pub blake3: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockedExtension {
    pub id: String,
    pub version: String,
    pub pkg: String,
    pub manifest_b3: String,
    pub integrity_b3: String,
    #[serde(default)]
    pub asset_roots: BTreeMap<String, LockedAsset>,
    #[serde(default)]
    pub grants: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lockfile {
    pub schema: String,
    pub generation: u64,
    pub host: HostPin,
    #[serde(default)]
    pub extensions: BTreeMap<String, LockedExtension>,
}

impl Default for Lockfile {
    fn default() -> Self {
        Self {
            schema: LOCKFILE_SCHEMA.to_string(),
            generation: 0,
            host: HostPin::default(),
            extensions: BTreeMap::new(),
        }
    }
}

/// Summary returned by `install`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstallReceipt {
    pub id: String,
    pub version: String,
    pub pkg: String,
    pub manifest_b3: String,
    pub integrity_b3: String,
    pub generation: u64,
    pub operations: Vec<String>,
    pub grants: Vec<String>,
    pub files_pinned: usize,
}

/// Summary returned by `verify_project`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReceipt {
    pub ok: bool,
    pub project: String,
    pub generation: u64,
    pub extensions_verified: usize,
    pub files_verified: usize,
    pub index_verified: bool,
    pub extensions: Vec<VerifiedExtSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedExtSummary {
    pub id: String,
    pub version: String,
    pub pkg: String,
    pub files: usize,
    pub grants: Vec<String>,
}

/// Summary returned by `remove`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoveReceipt {
    pub removed: String,
    pub previous_version: String,
    pub previous_pkg: String,
    pub generation: u64,
}

pub fn lockfile_path(project_dir: &Path) -> PathBuf {
    project_dir.join(LOCKFILE_NAME)
}

pub fn store_root(project_dir: &Path) -> PathBuf {
    project_dir.join(".baku").join("extensions")
}

pub fn blobs_dir(project_dir: &Path) -> PathBuf {
    store_root(project_dir).join("blobs")
}

pub fn index_dir(project_dir: &Path) -> PathBuf {
    store_root(project_dir).join("index")
}

pub fn index_file_path(project_dir: &Path, generation: u64) -> PathBuf {
    index_dir(project_dir).join(format!("gen-{generation}.json"))
}

pub fn blob_path(project_dir: &Path, hex_b3: &str) -> ExtResult<PathBuf> {
    decode_hex32(hex_b3)?;
    Ok(blobs_dir(project_dir).join(&hex_b3[..2]).join(hex_b3))
}

/// Exclusive write lock guard for a project's lockfile and index generations.
/// Combines a per-project in-process mutex (serializing threads in one process) with an
/// OS exclusive advisory file lock (`File::lock()` on `<project>/.baku/extensions/.write.lock`)
/// so concurrent processes never lose updates or tear `baku.extensions.lock` vs `gen-<N>.json`.
struct ProjectWriteLock {
    _file: fs::File,
    _inproc: std::sync::MutexGuard<'static, ()>,
}

fn project_mutex(project_dir: &Path) -> &'static Mutex<()> {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, &'static Mutex<()>>>> = OnceLock::new();
    let key = fs::canonicalize(project_dir).unwrap_or_else(|_| project_dir.to_path_buf());
    let mut map = LOCKS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    map.entry(key)
        .or_insert_with(|| Box::leak(Box::new(Mutex::new(()))))
}

fn acquire_project_write_lock(project_dir: &Path) -> ExtResult<ProjectWriteLock> {
    fs::create_dir_all(store_root(project_dir)).map_err(|e| {
        ExtError::io(
            format!("creating store dir for '{}'", project_dir.display()),
            e,
        )
    })?;
    let inproc = project_mutex(project_dir)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let lock_path = store_root(project_dir).join(".write.lock");
    let file = fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| ExtError::io(format!("opening write lock '{}'", lock_path.display()), e))?;
    file.lock()
        .map_err(|e| ExtError::io(format!("acquiring write lock '{}'", lock_path.display()), e))?;
    Ok(ProjectWriteLock {
        _file: file,
        _inproc: inproc,
    })
}

/// Atomically write bytes to `target` via sibling temp file + fsync + rename.
pub fn write_atomic(target: &Path, bytes: &[u8]) -> ExtResult<()> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| ExtError::io(format!("creating directory '{}'", parent.display()), e))?;
    }
    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let tmp = target.with_file_name(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
    {
        let mut f = fs::File::create(&tmp)
            .map_err(|e| ExtError::io(format!("creating temp file '{}'", tmp.display()), e))?;
        f.write_all(bytes)
            .map_err(|e| ExtError::io(format!("writing temp file '{}'", tmp.display()), e))?;
        f.sync_all()
            .map_err(|e| ExtError::io(format!("syncing temp file '{}'", tmp.display()), e))?;
    }
    #[cfg(windows)]
    {
        if target.exists() {
            let _ = fs::remove_file(target);
        }
    }
    fs::rename(&tmp, target).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        ExtError::io(
            format!(
                "atomic rename '{}' -> '{}'",
                tmp.display(),
                target.display()
            ),
            e,
        )
    })?;
    Ok(())
}

/// Write bytes into the project CAS under their BLAKE3 digest; returns `(len, blake3_hex)`.
pub fn write_blob(project_dir: &Path, bytes: &[u8]) -> ExtResult<(u64, String)> {
    let hex = blake3_hex(bytes);
    let dest = blob_path(project_dir, &hex)?;
    if dest.exists() {
        // Verify existing blob bytes; repair only if size matches and hash matches,
        // otherwise fail closed on CAS corruption!
        let existing = fs::read(&dest)
            .map_err(|e| ExtError::io(format!("reading CAS blob '{}'", dest.display()), e))?;
        if existing.len() == bytes.len() && blake3_hex(&existing) == hex {
            return Ok((bytes.len() as u64, hex));
        }
        return Err(ExtError::new(
            ExtErrorCode::HashMismatch,
            format!("existing CAS blob '{hex}' is corrupted on disk"),
        ));
    }
    write_atomic(&dest, bytes)?;
    Ok((bytes.len() as u64, hex))
}

/// Read a blob from CAS and verify its exact byte length (if given) and BLAKE3 digest.
pub fn read_verified_blob(
    project_dir: &Path,
    expected_b3: &str,
    expected_bytes: Option<u64>,
    label: &str,
) -> ExtResult<Vec<u8>> {
    let path = blob_path(project_dir, expected_b3)?;
    let bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(ExtError::new(
                ExtErrorCode::HashMismatch,
                format!("missing CAS blob '{expected_b3}' for {label}"),
            ));
        }
        Err(e) => return Err(ExtError::io(format!("reading CAS blob for {label}"), e)),
    };
    verify_blob(bytes, expected_b3, expected_bytes, label)
}

pub(crate) fn verify_blob(
    bytes: Vec<u8>,
    expected_b3: &str,
    expected_bytes: Option<u64>,
    label: &str,
) -> ExtResult<Vec<u8>> {
    if let Some(exp_len) = expected_bytes
        && bytes.len() as u64 != exp_len
    {
        return Err(ExtError::new(
            ExtErrorCode::HashMismatch,
            format!(
                "CAS blob size mismatch for {label}: expected {exp_len} bytes, got {}",
                bytes.len()
            ),
        ));
    }
    let actual = blake3_hex(&bytes);
    if actual != expected_b3 {
        return Err(ExtError::new(
            ExtErrorCode::HashMismatch,
            format!("CAS blob BLAKE3 mismatch for {label}: expected {expected_b3}, got {actual}"),
        ));
    }
    Ok(bytes)
}

pub use crate::assets::verify_asset_blob;

/// Load and strictly parse `baku.extensions.lock`. Returns `Ok(None)` if the file does not exist.
pub fn load_lockfile(project_dir: &Path) -> ExtResult<Option<Lockfile>> {
    let path = lockfile_path(project_dir);
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(ExtError::io(format!("reading '{}'", path.display()), e)),
    };
    let val = parse_json_strict(&raw).map_err(|e| {
        ExtError::new(
            ExtErrorCode::LockError,
            format!("invalid {}: {}", path.display(), e.message),
        )
    })?;
    let lock: Lockfile = serde_json::from_value(val).map_err(|e| {
        ExtError::new(
            ExtErrorCode::LockError,
            format!("{} schema error: {e}", path.display()),
        )
    })?;
    if lock.schema != LOCKFILE_SCHEMA {
        return Err(ExtError::new(
            ExtErrorCode::LockError,
            format!(
                "unsupported lockfile schema '{}'; expected '{LOCKFILE_SCHEMA}'",
                lock.schema
            ),
        ));
    }
    for (k, ext) in &lock.extensions {
        if k != &ext.id {
            return Err(ExtError::new(
                ExtErrorCode::LockError,
                format!("lockfile key '{k}' does not match entry id '{}'", ext.id),
            ));
        }
        decode_hex32(&ext.pkg)?;
        decode_hex32(&ext.manifest_b3)?;
        decode_hex32(&ext.integrity_b3)?;
    }
    Ok(Some(lock))
}

/// Compute canonical `BLAKE3(JCS(lockfile))` digest.
pub fn lockfile_digest(lock: &Lockfile) -> ExtResult<String> {
    let val = serde_json::to_value(lock)
        .map_err(|e| ExtError::new(ExtErrorCode::LockError, format!("serializing lock: {e}")))?;
    jcs_blake3_hex(&val)
}

/// Save `baku.extensions.lock` atomically in canonical JSON format.
pub fn save_lockfile(project_dir: &Path, lock: &Lockfile) -> ExtResult<()> {
    let val = serde_json::to_value(lock)
        .map_err(|e| ExtError::new(ExtErrorCode::LockError, format!("serializing lock: {e}")))?;
    let canonical = to_jcs_string(&val)?;
    write_atomic(&lockfile_path(project_dir), canonical.as_bytes())
}

/// Read all regular files from an unpacked extension directory, rejecting symlinks,
/// path escapes, and case/NFKC collisions.
pub fn read_package_dir(dir: &Path) -> ExtResult<BTreeMap<String, Vec<u8>>> {
    let meta = fs::symlink_metadata(dir)
        .map_err(|e| ExtError::io(format!("reading package dir '{}'", dir.display()), e))?;
    if meta.file_type().is_symlink() {
        return Err(ExtError::new(
            ExtErrorCode::PathEscape,
            format!("package root '{}' must not be a symlink", dir.display()),
        ));
    }
    if !meta.is_dir() {
        return Err(ExtError::new(
            ExtErrorCode::InvalidManifest,
            format!("'{}' is not a directory", dir.display()),
        ));
    }
    let mut files = BTreeMap::new();
    walk_package_dir(dir, Path::new(""), &mut files)?;
    check_no_collisions(files.keys().map(String::as_str))?;
    Ok(files)
}

fn walk_package_dir(root: &Path, rel: &Path, out: &mut BTreeMap<String, Vec<u8>>) -> ExtResult<()> {
    let cur = if rel.as_os_str().is_empty() {
        root.to_path_buf()
    } else {
        root.join(rel)
    };
    let entries =
        fs::read_dir(&cur).map_err(|e| ExtError::io(format!("listing '{}'", cur.display()), e))?;
    for entry in entries {
        let entry =
            entry.map_err(|e| ExtError::io(format!("reading entry in '{}'", cur.display()), e))?;
        let name = entry.file_name();
        let name_str = name.to_str().ok_or_else(|| {
            ExtError::new(
                ExtErrorCode::PathEscape,
                format!("non-UTF-8 filename in '{}'", cur.display()),
            )
        })?;
        // Reject literal path separators inside a single filename component (e.g. a POSIX
        // file literally named `esm\op.js`) rather than silently rewriting `\` to `/`.
        if name_str.contains('\\') || name_str.contains('/') {
            return Err(ExtError::new(
                ExtErrorCode::PathEscape,
                format!("filename '{name_str}' contains disallowed path separator"),
            ));
        }
        let child_rel = if rel.as_os_str().is_empty() {
            PathBuf::from(name_str)
        } else {
            rel.join(name_str)
        };
        let child_path = root.join(&child_rel);
        let meta = fs::symlink_metadata(&child_path)
            .map_err(|e| ExtError::io(format!("stat '{}'", child_path.display()), e))?;
        if meta.file_type().is_symlink() {
            return Err(ExtError::new(
                ExtErrorCode::PathEscape,
                format!(
                    "symlink '{}' is forbidden inside an extension package",
                    child_rel.display()
                ),
            ));
        }
        if meta.is_dir() {
            walk_package_dir(root, &child_rel, out)?;
        } else if meta.is_file() {
            let rel_posix = child_rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            validate_rel_path(&rel_posix)?;
            let data = fs::read(&child_path)
                .map_err(|e| ExtError::io(format!("reading '{}'", child_path.display()), e))?;
            out.insert(rel_posix, data);
        } else {
            return Err(ExtError::new(
                ExtErrorCode::PathEscape,
                format!(
                    "special file '{}' is forbidden in extension package",
                    child_rel.display()
                ),
            ));
        }
    }
    Ok(())
}

/// Verified package data loaded from CAS for one locked extension.
#[derive(Debug)]
pub struct LoadedPackage {
    pub locked: LockedExtension,
    pub manifest: ExtensionManifest,
    pub integrity: IntegrityTable,
    pub files: BTreeMap<String, Vec<u8>>,
}

/// Load and cryptographically verify one locked extension from the project CAS.
pub fn load_verified_package(
    project_dir: &Path,
    locked: &LockedExtension,
) -> ExtResult<LoadedPackage> {
    load_package(locked, |digest, len, label| {
        read_verified_blob(project_dir, digest, len, label)
    })
}

/// The storage backend only supplies bytes. Both stores verify the canonical
/// root, ABI, file hashes and import graph before handing code to the host.
pub(crate) fn load_package(
    locked: &LockedExtension,
    read: impl Fn(&str, Option<u64>, &str) -> ExtResult<Vec<u8>>,
) -> ExtResult<LoadedPackage> {
    // 1. Read & verify manifest blob.
    let manifest_bytes = read(
        &locked.manifest_b3,
        None,
        &format!("{} extension.json", locked.id),
    )?;
    let manifest_str = std::str::from_utf8(&manifest_bytes).map_err(|_| {
        ExtError::new(
            ExtErrorCode::HashMismatch,
            format!("{} extension.json blob is not UTF-8", locked.id),
        )
    })?;
    let (manifest, _, manifest_b3) = ExtensionManifest::parse_strict(manifest_str)?;
    if encode_hex(&manifest_b3) != locked.manifest_b3 {
        return Err(ExtError::new(
            ExtErrorCode::HashMismatch,
            format!("{} canonical manifest digest mismatch", locked.id),
        ));
    }
    if manifest.id != locked.id || manifest.version != locked.version {
        return Err(ExtError::new(
            ExtErrorCode::HashMismatch,
            format!(
                "lockfile id/version ({}@{}) disagrees with manifest ({}@{})",
                locked.id, locked.version, manifest.id, manifest.version
            ),
        ));
    }

    if manifest.assets.len() != locked.asset_roots.len()
        || manifest.assets.iter().any(|(name, s)| {
            locked.asset_roots.get(name).is_none_or(|a| {
                a.bytes != s.bytes
                    || a.blake3 != s.blake3
                    || (!a.kind.is_empty() && a.kind != s.kind)
                    || a.url != s.url
                    || a.sha256 != s.sha256
                    || a.license != s.license
            })
        })
    {
        return Err(ExtError::new(
            ExtErrorCode::HashMismatch,
            "asset pins disagree with manifest",
        ));
    }

    // 2. Read & verify integrity blob.
    let integrity_bytes = read(
        &locked.integrity_b3,
        None,
        &format!("{} integrity.json", locked.id),
    )?;
    let integrity_str = std::str::from_utf8(&integrity_bytes).map_err(|_| {
        ExtError::new(
            ExtErrorCode::HashMismatch,
            format!("{} integrity.json blob is not UTF-8", locked.id),
        )
    })?;
    let (integrity, _, integrity_b3) = parse_integrity_strict(integrity_str)?;
    if encode_hex(&integrity_b3) != locked.integrity_b3 {
        return Err(ExtError::new(
            ExtErrorCode::HashMismatch,
            format!("{} canonical integrity digest mismatch", locked.id),
        ));
    }

    // 3. Recompute canonical root digest.
    let computed_root = encode_hex(&compute_package_root(&manifest_b3, &integrity_b3));
    if computed_root != locked.pkg {
        return Err(ExtError::new(
            ExtErrorCode::HashMismatch,
            format!(
                "{} canonical root mismatch: lock has {}, computed {computed_root}",
                locked.id, locked.pkg
            ),
        ));
    }

    // 4. Verify every file in integrity.json against CAS.
    let mut files = BTreeMap::new();
    for (rel, entry) in &integrity {
        validate_rel_path(rel)?;
        let blob = read(
            &entry.blake3,
            Some(entry.bytes),
            &format!("{} file '{rel}'", locked.id),
        )?;
        files.insert(rel.clone(), blob);
    }

    // 5. Re-verify manifest references, closed import graph, and schemas.
    manifest.validate_against_files(&integrity, &files)?;

    Ok(LoadedPackage {
        locked: locked.clone(),
        manifest,
        integrity,
        files,
    })
}

/// Install an extension from a directory or `.tar`/`.tar.gz`/`.tgz` archive into `project_dir`.
pub fn install(
    project_dir: &Path,
    source: &Path,
    explicit_grants: Option<&[String]>,
) -> ExtResult<InstallReceipt> {
    install_with(project_dir, source, explicit_grants, |_| Ok(()))
}

/// Stage optional assets before committing the new lock generation.
pub fn install_with(
    project_dir: &Path,
    source: &Path,
    explicit_grants: Option<&[String]>,
    stage: impl FnOnce(&ExtensionManifest) -> ExtResult<()>,
) -> ExtResult<InstallReceipt> {
    let files = if source.is_dir() {
        read_package_dir(source)?
    } else if source.is_file() {
        let raw = fs::read(source)
            .map_err(|e| ExtError::io(format!("reading archive '{}'", source.display()), e))?;
        read_archive_bytes(&raw)?
    } else {
        return Err(ExtError::new(
            ExtErrorCode::ArchiveError,
            format!("extension source '{}' does not exist", source.display()),
        ));
    };
    install_staged(project_dir, &files, explicit_grants, stage)
}

/// Install an extension directly from an in-memory map of normalized relative paths -> bytes.
pub fn install_from_map(
    project_dir: &Path,
    files: &BTreeMap<String, Vec<u8>>,
    explicit_grants: Option<&[String]>,
) -> ExtResult<InstallReceipt> {
    install_staged(project_dir, files, explicit_grants, |_| Ok(()))
}

fn install_staged(
    project_dir: &Path,
    files: &BTreeMap<String, Vec<u8>>,
    explicit_grants: Option<&[String]>,
    stage: impl FnOnce(&ExtensionManifest) -> ExtResult<()>,
) -> ExtResult<InstallReceipt> {
    fs::create_dir_all(project_dir).map_err(|e| {
        ExtError::io(
            format!("creating project dir '{}'", project_dir.display()),
            e,
        )
    })?;

    if files.contains_key("extension.json") && files.contains_key("baku.ext.json") {
        return Err(ExtError::new(
            ExtErrorCode::InvalidManifest,
            "ambiguous package: supply only one manifest",
        ));
    }
    let manifest_raw = files
        .get("extension.json")
        .or_else(|| files.get("baku.ext.json"))
        .ok_or_else(|| {
            ExtError::new(
                ExtErrorCode::InvalidManifest,
                "missing extension.json or baku.ext.json at package root",
            )
        })?;
    let manifest_str = std::str::from_utf8(manifest_raw).map_err(|_| {
        ExtError::new(
            ExtErrorCode::InvalidManifest,
            "extension.json is not valid UTF-8",
        )
    })?;
    let (manifest, manifest_val, manifest_b3) = ExtensionManifest::parse_strict(manifest_str)?;

    let integrity_raw = files.get("integrity.json").ok_or_else(|| {
        ExtError::new(
            ExtErrorCode::InvalidManifest,
            "missing integrity.json at package root",
        )
    })?;
    let integrity_str = std::str::from_utf8(integrity_raw).map_err(|_| {
        ExtError::new(
            ExtErrorCode::InvalidManifest,
            "integrity.json is not valid UTF-8",
        )
    })?;
    let (integrity, integrity_val, integrity_b3) = parse_integrity_strict(integrity_str)?;

    manifest.validate_against_files(&integrity, files)?;

    let manifest_b3_hex = encode_hex(&manifest_b3);
    let integrity_b3_hex = encode_hex(&integrity_b3);
    let pkg_hex = encode_hex(&compute_package_root(&manifest_b3, &integrity_b3));

    let _write_lock = acquire_project_write_lock(project_dir)?;
    let mut lock = load_lockfile(project_dir)?.unwrap_or_default();

    // Prevent mutable republishing: same (id, version) with different canonical root.
    if let Some(existing) = lock.extensions.get(&manifest.id)
        && existing.version == manifest.version
        && existing.pkg != pkg_hex
    {
        return Err(ExtError::new(
            ExtErrorCode::HashMismatch,
            format!(
                "refused mutable republish of {}@{}: locked pkg {} differs from incoming {}",
                manifest.id, manifest.version, existing.pkg, pkg_hex
            ),
        ));
    }

    // Compute grants.
    let grants = resolve_grants(&manifest, explicit_grants)?;

    // Build locked asset map.
    let asset_roots: BTreeMap<String, LockedAsset> = manifest
        .assets
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                LockedAsset {
                    kind: v.kind.clone(),
                    url: v.url.clone(),
                    sha256: v.sha256.clone(),
                    license: v.license.clone(),
                    bytes: v.bytes,
                    blake3: v.blake3.clone(),
                },
            )
        })
        .collect();

    // Stage blobs into CAS before updating lock & index.
    let manifest_canon = to_jcs_string(&manifest_val)?;
    let (_, stored_m_b3) = write_blob(project_dir, manifest_canon.as_bytes())?;
    debug_assert_eq!(stored_m_b3, manifest_b3_hex);

    let integrity_canon = to_jcs_string(&integrity_val)?;
    let (_, stored_i_b3) = write_blob(project_dir, integrity_canon.as_bytes())?;
    debug_assert_eq!(stored_i_b3, integrity_b3_hex);

    for (rel, entry) in &integrity {
        let data = &files[rel];
        let (len, b3) = write_blob(project_dir, data)?;
        if len != entry.bytes || b3 != entry.blake3 {
            return Err(ExtError::new(
                ExtErrorCode::HashMismatch,
                format!("CAS verification failed while storing '{rel}'"),
            ));
        }
    }

    let locked_entry = LockedExtension {
        id: manifest.id.clone(),
        version: manifest.version.clone(),
        pkg: pkg_hex.clone(),
        manifest_b3: manifest_b3_hex.clone(),
        integrity_b3: integrity_b3_hex.clone(),
        asset_roots,
        grants: grants.clone(),
    };

    lock.extensions.insert(manifest.id.clone(), locked_entry);
    lock.generation = lock.generation.saturating_add(1);

    // Load all locked packages (verifying every one + cross-package dependency DAG/SemVer).
    let packages = load_all_and_check_deps(project_dir, &lock)?;

    // Build and atomically write the immutable inverted index for this generation,
    // validating all precomputed cards (<=512B) and zero selector collisions!
    let index = ExtensionIndex::build(project_dir, &lock, &packages)?;
    stage(&manifest)?;
    index.save(project_dir)?;

    // Atomically commit the lockfile last!
    save_lockfile(project_dir, &lock)?;

    Ok(InstallReceipt {
        id: manifest.id,
        version: manifest.version,
        pkg: pkg_hex,
        manifest_b3: manifest_b3_hex,
        integrity_b3: integrity_b3_hex,
        generation: lock.generation,
        operations: manifest.operations.keys().cloned().collect(),
        grants,
        files_pinned: integrity.len(),
    })
}

/// Remove an extension from the project lock and atomically rebuild the index generation.
/// CAS blobs remain intact so released revisions stay reproducible.
pub fn remove(project_dir: &Path, ext_id: &str) -> ExtResult<RemoveReceipt> {
    let _write_lock = acquire_project_write_lock(project_dir)?;
    let mut lock = load_lockfile(project_dir)?.ok_or_else(|| {
        ExtError::new(
            ExtErrorCode::ExtNotInstalled,
            format!("extension '{ext_id}' is not installed (no lockfile)"),
        )
    })?;
    let removed = lock.extensions.remove(ext_id).ok_or_else(|| {
        ExtError::new(
            ExtErrorCode::ExtNotInstalled,
            format!("extension '{ext_id}' is not installed"),
        )
    })?;

    // Ensure no remaining extension depends on the removed one.
    let packages = load_all_and_check_deps(project_dir, &lock)?;

    lock.generation = lock.generation.saturating_add(1);
    let index = ExtensionIndex::build(project_dir, &lock, &packages)?;
    index.save(project_dir)?;
    save_lockfile(project_dir, &lock)?;

    Ok(RemoveReceipt {
        removed: removed.id,
        previous_version: removed.version,
        previous_pkg: removed.pkg,
        generation: lock.generation,
    })
}

/// Update the grants of an already locked extension, bumping the lock generation and rebuilding
/// the immutable index atomically so stale selectors and cached grants are fenced immediately.
pub fn set_grants(project_dir: &Path, ext_id: &str, grants: &[String]) -> ExtResult<u64> {
    let _write_lock = acquire_project_write_lock(project_dir)?;
    let mut lock = load_lockfile(project_dir)?.ok_or_else(|| {
        ExtError::new(
            ExtErrorCode::ExtNotInstalled,
            format!("extension '{ext_id}' is not installed"),
        )
    })?;
    let mut normalized = BTreeSet::new();
    for g in grants {
        let (base, opt) = parse_effect(g)?;
        if opt {
            return Err(ExtError::new(
                ExtErrorCode::ValidationError,
                format!("grant '{g}' must not include '?'"),
            ));
        }
        normalized.insert(base.to_string());
    }
    let entry = lock.extensions.get_mut(ext_id).ok_or_else(|| {
        ExtError::new(
            ExtErrorCode::ExtNotInstalled,
            format!("extension '{ext_id}' is not installed"),
        )
    })?;
    entry.grants = normalized.into_iter().collect();
    lock.generation = lock.generation.saturating_add(1);

    let packages = load_all_and_check_deps(project_dir, &lock)?;
    let index = ExtensionIndex::build(project_dir, &lock, &packages)?;
    index.save(project_dir)?;
    save_lockfile(project_dir, &lock)?;
    Ok(lock.generation)
}

/// Cryptographically verify the entire project lockfile, every locked extension's manifest,
/// integrity table, canonical BLAKE3 root, CAS file blobs, dependency DAG, and current index.
pub fn verify_project(project_dir: &Path) -> ExtResult<VerifyReceipt> {
    let lock = match load_lockfile(project_dir)? {
        Some(l) => l,
        None => {
            return Ok(VerifyReceipt {
                ok: true,
                project: project_dir.display().to_string(),
                generation: 0,
                extensions_verified: 0,
                files_verified: 0,
                index_verified: true,
                extensions: Vec::new(),
            });
        }
    };

    let packages = load_all_and_check_deps(project_dir, &lock)?;

    // Verify current index generation exists and matches lock digest.
    let index = ExtensionIndex::load(project_dir, lock.generation)?;
    let expected_lock_digest = lockfile_digest(&lock)?;
    if index.lock_digest != expected_lock_digest {
        return Err(ExtError::new(
            ExtErrorCode::IndexChanged,
            format!(
                "index generation {} lock_digest mismatch (expected {expected_lock_digest}, got {})",
                lock.generation, index.lock_digest
            ),
        ));
    }

    let mut files_verified = 0usize;
    let mut summaries = Vec::with_capacity(packages.len());
    for pkg in &packages {
        for spec in pkg.manifest.assets.values() {
            crate::assets::audit(project_dir, spec)?;
        }
        files_verified += pkg.integrity.len();
        summaries.push(VerifiedExtSummary {
            id: pkg.locked.id.clone(),
            version: pkg.locked.version.clone(),
            pkg: pkg.locked.pkg.clone(),
            files: pkg.integrity.len(),
            grants: pkg.locked.grants.clone(),
        });
    }

    Ok(VerifyReceipt {
        ok: true,
        project: project_dir.display().to_string(),
        generation: lock.generation,
        extensions_verified: packages.len(),
        files_verified,
        index_verified: true,
        extensions: summaries,
    })
}

/// Generate an `integrity.json` table for a directory or map of files (helper for packaging & tests).
pub fn build_integrity_table(files: &BTreeMap<String, Vec<u8>>) -> ExtResult<IntegrityTable> {
    let mut table = BTreeMap::new();
    for (rel, bytes) in files {
        if is_integrity_excluded(rel) {
            continue;
        }
        validate_rel_path(rel)?;
        let kind = if rel.ends_with(".js") || rel.ends_with(".mjs") {
            "esm"
        } else if rel.ends_with(".json") {
            "json"
        } else if rel.ends_with(".md") || rel.ends_with(".txt") {
            "doc"
        } else {
            "file"
        };
        table.insert(
            rel.clone(),
            crate::manifest::IntegrityEntry {
                kind: kind.to_string(),
                bytes: bytes.len() as u64,
                blake3: blake3_hex(bytes),
            },
        );
    }
    check_no_collisions(table.keys().map(String::as_str))?;
    Ok(table)
}

fn resolve_grants(
    manifest: &ExtensionManifest,
    explicit: Option<&[String]>,
) -> ExtResult<Vec<String>> {
    let mut out = BTreeSet::new();
    if let Some(list) = explicit {
        for g in list {
            let (base, opt) = parse_effect(g)?;
            if opt {
                return Err(ExtError::new(
                    ExtErrorCode::ValidationError,
                    format!("grant '{g}' must not end with '?'"),
                ));
            }
            out.insert(base.to_string());
        }
    } else {
        for op in manifest.operations.values() {
            for eff in &op.effects {
                let (base, _) = parse_effect(eff)?;
                if DEFAULT_LOCAL_GRANTS.contains(&base) {
                    out.insert(base.to_string());
                }
            }
        }
    }
    Ok(out.into_iter().collect())
}

fn load_all_and_check_deps(project_dir: &Path, lock: &Lockfile) -> ExtResult<Vec<LoadedPackage>> {
    let mut packages = Vec::with_capacity(lock.extensions.len());
    let mut versions: BTreeMap<String, SemVer> = BTreeMap::new();
    for locked in lock.extensions.values() {
        let pkg = load_verified_package(project_dir, locked)?;
        let ver = SemVer::parse(&pkg.manifest.version)?;
        versions.insert(pkg.manifest.id.clone(), ver);
        packages.push(pkg);
    }

    // Check dependencies SemVer match and reject dependency cycles.
    let mut dep_graph: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for pkg in &packages {
        let mut edges = Vec::new();
        for (dep_id, range) in &pkg.manifest.dependencies {
            let dep_ver = versions.get(dep_id).ok_or_else(|| {
                ExtError::new(
                    ExtErrorCode::ExtNotInstalled,
                    format!(
                        "extension '{}' depends on '{}' ({range}), which is not installed",
                        pkg.manifest.id, dep_id
                    ),
                )
            })?;
            if !dep_ver.matches_range(range)? {
                return Err(ExtError::new(
                    ExtErrorCode::LockError,
                    format!(
                        "extension '{}' requires '{}' matching '{range}', but installed version is '{dep_ver}'",
                        pkg.manifest.id, dep_id
                    ),
                ));
            }
            edges.push(dep_id.as_str());
        }
        dep_graph.insert(pkg.manifest.id.as_str(), edges);
    }

    // Cycle check across package dependencies.
    let mut state: BTreeMap<&str, u8> = BTreeMap::new();
    fn dfs<'a>(
        node: &'a str,
        graph: &BTreeMap<&'a str, Vec<&'a str>>,
        state: &mut BTreeMap<&'a str, u8>,
    ) -> ExtResult<()> {
        state.insert(node, 1);
        if let Some(nexts) = graph.get(node) {
            for &next in nexts {
                match state.get(next).copied().unwrap_or(0) {
                    1 => {
                        return Err(ExtError::new(
                            ExtErrorCode::LockError,
                            format!("cyclic extension dependency involving '{node}' -> '{next}'"),
                        ));
                    }
                    0 => dfs(next, graph, state)?,
                    _ => {}
                }
            }
        }
        state.insert(node, 2);
        Ok(())
    }
    for &node in dep_graph.keys() {
        if state.get(node).copied().unwrap_or(0) == 0 {
            dfs(node, &dep_graph, &mut state)?;
        }
    }

    Ok(packages)
}
