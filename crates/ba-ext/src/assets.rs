//! Verified, hash-pinned staging shared by lazy access and explicit prewarming.
use crate::{
    error::{ExtError, ExtErrorCode, ExtResult},
    jcs::decode_hex32,
    lock::{blob_path, load_lockfile, load_verified_package, store_root},
    manifest::AssetSpec,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    net::IpAddr,
    path::{Path, PathBuf},
};

fn invalid() -> ExtError {
    ExtError::new(
        ExtErrorCode::InvalidManifest,
        "invalid asset kind, license, digest or HTTPS source",
    )
}
fn mismatch() -> ExtError {
    ExtError::new(
        ExtErrorCode::HashMismatch,
        "asset length or digest mismatch",
    )
}
fn io_error(e: io::Error) -> ExtError {
    ExtError::io("staging asset", e)
}

/// Apply to the actual transport addresses, including literals and every DNS answer.
pub fn public_address(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(a) => !matches!(
            a.octets(),
            [0 | 10 | 127, ..]
                | [100, 64..=127, ..]
                | [169, 254, ..]
                | [172, 16..=31, ..]
                | [192, 0, 0 | 2, ..]
                | [192, 88, 99, ..]
                | [192, 168, ..]
                | [198, 18 | 19, ..]
                | [198, 51, 100, ..]
                | [203, 0, 113, ..]
                | [224..=255, ..]
                | [168, 63, 129, 16]
        ),
        IpAddr::V6(a) => {
            matches!(a.segments(), [0x2000..=0x3fff, ..])
                && !matches!(
                    a.segments(),
                    [0x2001, 0..=0x1ff | 0xdb8, ..] | [0x2002, ..] | [0x3fff, ..]
                )
        }
    }
}
impl AssetSpec {
    pub fn validate(&self) -> ExtResult<()> {
        decode_hex32(&self.blake3)?;
        if let Some(hash) = &self.sha256 {
            decode_hex32(hash).map_err(|_| invalid())?;
        }
        if self.kind.is_empty()
            || self.kind.len() > 12
            || !self
                .kind
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
            || self
                .license
                .as_deref()
                .is_some_and(|s| s.len() > 1024 || s.chars().any(char::is_control))
        {
            return Err(invalid());
        }
        Self::validate_source(self.url.as_deref())
    }

    pub(crate) fn validate_source(source: Option<&str>) -> ExtResult<()> {
        if let Some(url) = source {
            if !url.starts_with("https://")
                || !url.bytes().all(|b| b.is_ascii_graphic())
                || url.contains(['\\', '#'])
            {
                return Err(invalid());
            }
            let uri = url.parse::<http::Uri>().map_err(|_| invalid())?;
            let auth = uri.authority().ok_or_else(invalid)?;
            if auth.as_str().contains('@')
                || auth.as_str().len() != auth.host().len() && auth.port_u16().is_none()
            {
                return Err(invalid());
            }
            let host = auth.host().trim_matches(['[', ']']).to_ascii_lowercase();
            if let Ok(ip) = host.parse() {
                if !public_address(ip) {
                    return Err(invalid());
                }
            } else if !host.contains('.')
                || host.split('.').any(|s| {
                    s.is_empty() || !s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                })
                || host.ends_with(".localhost")
                || host.ends_with(".local")
                || host == "metadata.google.internal"
                || host
                    .split('.')
                    .all(|s| s.parse::<u64>().is_ok() || s.starts_with("0x"))
            {
                return Err(invalid());
            }
        }
        Ok(())
    }
}

fn stream(mut src: impl Read, mut dst: impl Write, spec: &AssetSpec) -> ExtResult<()> {
    let mut b3 = blake3::Hasher::new();
    let mut sha = spec.sha256.as_ref().map(|_| Sha256::new());
    let mut remaining = spec.bytes;
    let mut buf = [0; 65536];
    loop {
        let limit = remaining.saturating_add(1).min(buf.len() as u64) as usize;
        let n = src.read(&mut buf[..limit]).map_err(|e| {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                mismatch()
            } else {
                io_error(e)
            }
        })?;
        if n == 0 {
            break;
        }
        remaining = remaining.checked_sub(n as u64).ok_or_else(mismatch)?;
        #[cfg(any(test, feature = "test-hooks"))]
        READ_BYTES.with(|count| count.set(count.get() + n));
        b3.update(&buf[..n]);
        if let Some(s) = &mut sha {
            s.update(&buf[..n]);
        }
        dst.write_all(&buf[..n]).map_err(io_error)?;
    }
    if remaining != 0
        || b3.finalize().to_hex().as_str() != spec.blake3
        || sha.map(|s| format!("{:x}", s.finalize())) != spec.sha256
    {
        return Err(mismatch());
    }
    Ok(())
}

// Refuse symbolic links below the user-selected store root, including dangling links.
fn directory(root: &Path, rel: &Path, create: bool) -> ExtResult<PathBuf> {
    let mut path = root.to_owned();
    for part in rel {
        path.push(part);
        if create
            && let Err(e) = fs::create_dir(&path)
            && e.kind() != io::ErrorKind::AlreadyExists
        {
            return Err(io_error(e));
        }
        match fs::symlink_metadata(&path) {
            Ok(m) if !m.is_dir() => {
                return Err(ExtError::new(
                    ExtErrorCode::PathEscape,
                    "expected plain asset directory",
                ));
            }
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(io_error(e)),
            _ => {}
        }
    }
    Ok(path)
}

thread_local! {static OFFLINE:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};}

/// Restrict this synchronous host invocation (including plan checks) without
/// changing the shared daemon's environment or relaxing an enclosing policy.
pub fn with_offline<T>(offline: bool, run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            OFFLINE.set(self.0)
        }
    }
    let previous = OFFLINE.get();
    let _restore = Restore(previous);
    OFFLINE.set(previous || offline);
    run()
}

fn cache_dir() -> ExtResult<PathBuf> {
    let data = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| {
            if cfg!(windows) {
                std::env::var_os("LOCALAPPDATA")
                    .map(PathBuf::from)
                    .filter(|p| p.is_absolute())
            } else {
                None
            }
        })
        .or_else(|| std::env::home_dir().map(|h| h.join(".local/share")))
        .ok_or_else(|| ExtError::new(ExtErrorCode::IoError, "no user asset directory"))?;
    Ok(data.join("baku/assets"))
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {pub(crate) static READ_BYTES:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stamp {
    len: u64,
    modified: std::time::SystemTime,
    readonly: bool,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}
impl Stamp {
    fn new(m: fs::Metadata) -> ExtResult<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        if !m.is_file() {
            return Err(mismatch());
        }
        Ok(Self {
            len: m.len(),
            modified: m.modified().map_err(io_error)?,
            readonly: m.permissions().readonly(),
            #[cfg(unix)]
            identity: (m.dev(), m.ino(), m.ctime(), m.ctime_nsec()),
        })
    }
    pub(crate) fn at(path: &Path) -> ExtResult<Self> {
        Self::new(fs::symlink_metadata(path).map_err(io_error)?)
    }
    fn check(self, path: &Path) -> ExtResult<()> {
        if self != Self::at(path)? {
            return Err(mismatch());
        }
        Ok(())
    }
}

fn verified(path: &Path, spec: &AssetSpec) -> ExtResult<Option<Stamp>> {
    let before = match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        other => Stamp::new(other.map_err(io_error)?)?,
    };
    if before.len != spec.bytes {
        return Err(mismatch());
    }
    let file = File::open(path).map_err(io_error)?;
    stream(&file, io::sink(), spec)?;
    if Stamp::new(file.metadata().map_err(io_error)?)? != before {
        return Err(mismatch());
    }
    before.check(path)?;
    Ok(Some(before))
}

// On Unix a view with the same inode and change stamp has just been
// verified via the blob. Copies and independently created views need their
// own digest check. Size/mtime alone cannot establish this equivalence.
fn verified_view(path: &Path, spec: &AssetSpec, blob: Option<Stamp>) -> ExtResult<Option<Stamp>> {
    #[cfg(unix)]
    if let Some(stamp) = blob
        && stamp.check(path).is_ok()
    {
        return Ok(Some(stamp));
    }
    #[cfg(not(unix))]
    let _ = blob;
    verified(path, spec)
}

fn publish(
    path: &Path,
    spec: &AssetSpec,
    fill: impl FnOnce(&mut File) -> ExtResult<()>,
) -> ExtResult<Stamp> {
    let mut temp = tempfile::NamedTempFile::new_in(path.parent().unwrap()).map_err(io_error)?;
    fill(temp.as_file_mut())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        temp.as_file()
            .set_permissions(fs::Permissions::from_mode(0o444))
            .map_err(io_error)?;
    }
    temp.as_file().sync_all().map_err(io_error)?;
    let file = match temp.persist_noclobber(path) {
        Ok(file) => file,
        Err(e) if e.error.kind() == io::ErrorKind::AlreadyExists => {
            return verified(path, spec)?.ok_or_else(mismatch);
        }
        Err(e) => return Err(io_error(e.error)),
    };
    #[cfg(not(unix))]
    {
        // Windows persistence clears the temporary file attributes.
        let mut p = file.metadata().map_err(io_error)?.permissions();
        p.set_readonly(true);
        file.set_permissions(p).map_err(io_error)?;
    }
    let stamp = Stamp::new(file.metadata().map_err(io_error)?)?;
    stamp.check(path)?;
    Ok(stamp)
}

// Copy an already verified, open inode without hashing the same bytes again.
fn copy(src: &Path, stamp: Stamp, dst: &Path, spec: &AssetSpec) -> ExtResult<Stamp> {
    let file = File::open(src).map_err(io_error)?;
    publish(dst, spec, |out| {
        if Stamp::new(file.metadata().map_err(io_error)?)? != stamp
            || io::copy(&mut (&file).take(spec.bytes), out).map_err(io_error)? != spec.bytes
            || Stamp::new(file.metadata().map_err(io_error)?)? != stamp
        {
            return Err(mismatch());
        }
        Ok(())
    })
}

struct Entry {
    project: PathBuf,
    spec: AssetSpec,
    blob: PathBuf,
    view: PathBuf,
    original: Stamp,
    materialized: Stamp,
}
impl Entry {
    fn current(&self, project: &Path, spec: &AssetSpec) -> bool {
        self.project == project
            && self.spec == *spec
            && self.original.check(&self.blob).is_ok()
            && self.materialized.check(&self.view).is_ok()
    }
}
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};
type Views = HashMap<(PathBuf, AssetSpec), Arc<Entry>>;
static VIEWS: LazyLock<Mutex<Views>> = LazyLock::new(Default::default);

fn paths(project: &Path, spec: &AssetSpec, create: bool) -> ExtResult<(PathBuf, PathBuf)> {
    spec.validate()?;
    let blob = blob_path(project, &spec.blake3)?;
    directory(
        project,
        blob.parent().unwrap().strip_prefix(project).unwrap(),
        create,
    )?;
    let view = directory(&store_root(project), Path::new("asset-views"), create)?
        .join(format!("{}.{}", spec.blake3, spec.kind));
    Ok((blob, view))
}

/// Explicit verification never consults the fast path or accesses the network.
/// An unstaged pin is legal: installing an extension does not require all its packs.
pub(crate) fn audit(project: &Path, spec: &AssetSpec) -> ExtResult<()> {
    let (blob, view) = paths(project, spec, false)?;
    let _guard = digest_lock(&store_root(project), spec)?;
    let staged = verified(&blob, spec)?;
    if let Some(v) = verified_view(&view, spec, staged)?
        && (!v.readonly || staged.is_none())
    {
        return Err(mismatch());
    }
    Ok(())
}

pub fn verify_asset_blob(project: &Path, name: &str, spec: &AssetSpec) -> ExtResult<PathBuf> {
    resolve(project, name, spec, None, crate::transport::download).map(|r| r.0)
}

fn digest_lock(root: &Path, spec: &AssetSpec) -> ExtResult<File> {
    let lock = directory(root, Path::new("asset-locks"), true)?.join(&spec.blake3);
    if lock.is_symlink() {
        return Err(ExtError::new(
            ExtErrorCode::PathEscape,
            "invalid asset lock",
        ));
    }
    let guard = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(lock)
        .map_err(io_error)?;
    guard.lock().map_err(io_error)?;
    Ok(guard)
}

pub(crate) fn resolve(
    project: &Path,
    name: &str,
    spec: &AssetSpec,
    cache: Option<&Path>,
    get: impl FnOnce(&str) -> ExtResult<Box<dyn Read>>,
) -> ExtResult<(PathBuf, &'static str)> {
    let absolute;
    let project = if project.is_absolute() {
        project
    } else {
        absolute = std::path::absolute(project).map_err(io_error)?;
        &absolute
    };
    let key = (project.to_owned(), spec.clone());
    let hit = VIEWS.lock().unwrap().get(&key).cloned();
    if let Some(entry) = hit
        && entry.current(project, spec)
    {
        return Ok((entry.view.clone(), "project"));
    }
    let (blob, view) = paths(project, spec, true)?;
    // Serialize cold materialization too: creating a hard link changes ctime.
    // An overlapping verifier must not mistake that for a content mutation.
    let _project_guard = digest_lock(&store_root(project), spec)?;
    if let Some(entry) = VIEWS.lock().unwrap().get(&key).cloned()
        && entry.current(project, spec)
    {
        return Ok((entry.view.clone(), "project"));
    }
    let mut source = "project";
    let missing = || {
        ExtError::new(
            ExtErrorCode::PackMissing,
            format!("asset '{name}' not staged in project CAS"),
        )
        .with_details(json!({"asset":name,"blake3":spec.blake3,"bytes":spec.bytes}))
    };
    let mut original = if let Some(stamp) = verified(&blob, spec)? {
        stamp
    } else {
        let url = spec.url.as_deref().ok_or_else(missing)?;
        let cache = cache.map(Path::to_owned).map_or_else(cache_dir, Ok)?;
        fs::create_dir_all(&cache).map_err(io_error)?;
        let _guard = digest_lock(&cache, spec)?;
        // Re-check under the per-content interprocess lock, including offline callers.
        if let Some(stamp) = verified(&blob, spec)? {
            stamp
        } else {
            let shared = directory(&cache, &Path::new("blobs").join(&spec.blake3[..2]), true)?
                .join(&spec.blake3);
            let stamp = if let Some(hit) = verified(&shared, spec)? {
                source = "cache";
                hit
            } else {
                if OFFLINE.get() || std::env::var("BA_OFFLINE").as_deref() == Ok("1") {
                    return Err(missing());
                }
                source = "https";
                let reader = get(url)?;
                publish(&shared, spec, |out| stream(reader, out, spec))?
            };
            copy(&shared, stamp, &blob, spec)?
        }
    };
    let materialized = if let Some(stamp) = verified_view(&view, spec, Some(original))? {
        stamp
    } else if original.readonly && fs::hard_link(&blob, &view).is_ok() {
        // Adding a link changes ctime. Both names must now refer to the verified file.
        let linked = Stamp::at(&view)?;
        #[cfg(unix)]
        if linked.identity.0 != original.identity.0 || linked.identity.1 != original.identity.1 {
            return Err(mismatch());
        }
        if linked.modified != original.modified || linked.len != original.len {
            return Err(mismatch());
        }
        original = linked;
        linked
    } else {
        copy(&blob, original, &view, spec)?
    };
    if !materialized.readonly {
        return Err(mismatch());
    }
    original.check(&blob)?;
    materialized.check(&view)?;
    let entry = Entry {
        project: project.to_owned(),
        spec: spec.clone(),
        blob,
        view: view.clone(),
        original,
        materialized,
    };
    let mut views = VIEWS.lock().unwrap();
    if views.len() >= 1024 {
        views.clear()
    }
    views.insert(key, Arc::new(entry));
    Ok((view, source))
}

pub fn fetch_assets(project: &Path, id: Option<&str>) -> ExtResult<Value> {
    let lock = load_lockfile(project)?.unwrap_or_default();
    if id.is_some_and(|s| !lock.extensions.contains_key(s)) {
        return Err(ExtError::new(
            ExtErrorCode::ExtNotInstalled,
            "extension not installed",
        ));
    }
    let mut receipts = vec![];
    for pin in lock
        .extensions
        .values()
        .filter(|p| id.is_none_or(|s| s == p.id))
    {
        let package = load_verified_package(project, pin)?;
        receipts.extend(stage_assets(project, &package.manifest)?);
    }
    Ok(json!({"assets":receipts}))
}

pub fn stage_assets(
    project: &Path,
    manifest: &crate::manifest::ExtensionManifest,
) -> ExtResult<Vec<Value>> {
    let mut receipts = vec![];
    for (name, spec) in &manifest.assets {
        if spec.url.is_none() {
            continue;
        }
        let (_, source) = resolve(project, name, spec, None, crate::transport::download)?;
        receipts.push(json!({"id":manifest.id,"name":name,"license":spec.license,"bytes":spec.bytes,"blake3":spec.blake3,"source":source}));
    }
    Ok(receipts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    fn pin(data: &[u8]) -> AssetSpec {
        AssetSpec {
            kind: "glb".into(),
            bytes: data.len() as u64,
            blake3: blake3::hash(data).to_hex().to_string(),
            sha256: Some(format!("{:x}", Sha256::digest(data))),
            url: Some("https://assets.example.org/model".into()),
            license: None,
        }
    }
    #[test]
    fn strict_sources() {
        let mut spec = pin(b"x");
        for bad in [
            "",
            "../../bin",
            "a.b",
            "a/b",
            "x\\y",
            "PNG",
            "abcdefghijkl3",
            "á",
            "a:b",
        ] {
            spec.kind = bad.into();
            assert!(spec.validate().is_err(), "{bad}");
        }
        spec.kind = "png".into();
        for bad in [
            "file:///tmp",
            "http://example.org",
            "https://user@example.org",
            "https://a:b@example.org",
            "https://example.org/\t",
            "https://localhost",
            "https://127.0.0.1",
            "https://[::1]",
            "https://[::ffff:127.0.0.1]",
            "https://169.254.169.254",
            "https://metadata.google.internal",
            "https://192.168.1.2",
            "https://10.2.3.4",
            "https://172.31.1.1",
            "https://[fe80::1234]",
            "https://100.100.100.200",
        ] {
            spec.url = Some(bad.into());
            assert!(spec.validate().is_err(), "{bad}");
        }
        assert!(public_address("8.8.8.8".parse().unwrap()));
        assert!(public_address("2606:4700:4700::1111".parse().unwrap()));
    }
    #[test]
    fn release_redirect_stages_only_the_verified_body() {
        let root = tempfile::tempdir().unwrap();
        let cache = tempfile::tempdir().unwrap();
        let data = b"release asset";
        let mut spec = pin(data);
        spec.url = Some("https://github.com/org/repo/releases/download/v1/model".into());
        let target = "https://objects.githubusercontent.com/model?sig=a%2Fb";
        let (view, read) =
            crate::transport::resolve_scripted(root.path(), cache.path(), &spec, |url| {
                if url == spec.url.as_deref().unwrap() {
                    return http::Response::builder()
                        .status(302)
                        .header("location", target)
                        .body(b"redirect".to_vec())
                        .unwrap();
                }
                assert_eq!(url, target);
                http::Response::new(data.to_vec())
            })
            .unwrap();
        let staged = fs::read(view).unwrap();
        assert_eq!(read as u64, spec.bytes);
        assert_eq!(staged, data);
        assert_eq!(blake3::hash(&staged).to_hex().as_str(), spec.blake3);
    }

    #[test]
    fn mismatch_never_publishes() {
        let root = tempfile::tempdir().unwrap();
        let cache = tempfile::tempdir().unwrap();
        let spec = pin(b"123");
        let mut bad_sha = spec.clone();
        bad_sha.sha256 = Some("0".repeat(64));
        let mut bad_b3 = spec.clone();
        bad_b3.blake3 = "0".repeat(64);
        for (spec, bytes) in [
            (&bad_sha, "123"),
            (&bad_b3, "123"),
            (&spec, "12"),
            (&spec, "1234"),
        ] {
            let err = resolve(root.path(), "a", spec, Some(cache.path()), |_| {
                Ok(Box::new(Cursor::new(bytes)))
            })
            .unwrap_err();
            assert_eq!(err.code, ExtErrorCode::HashMismatch);
            assert!(!blob_path(root.path(), &spec.blake3).unwrap().exists());
            assert_eq!(
                fs::read_dir(cache.path().join("blobs").join(&spec.blake3[..2]))
                    .unwrap()
                    .count(),
                0
            );
        }
        let mut reader = io::repeat(1).take(1_000_000);
        assert_eq!(
            stream(&mut reader, io::sink(), &spec).unwrap_err().code,
            ExtErrorCode::HashMismatch
        );
        assert_eq!(reader.limit(), 999_996);
    }
    #[test]
    fn offline_is_scoped_and_cannot_be_relaxed() {
        let project = tempfile::tempdir().unwrap();
        let shared = tempfile::tempdir().unwrap();
        let spec = pin(b"asset");
        let missing = with_offline(true, || {
            with_offline(false, || {
                resolve(project.path(), "file", &spec, Some(shared.path()), |_| {
                    panic!("offline request opened transport")
                })
            })
        });
        assert_eq!(missing.unwrap_err().code, ExtErrorCode::PackMissing);
        assert!(!OFFLINE.get());
    }

    #[test]
    fn parallel_lazy_fetch_and_cache_reuse() {
        let cache = tempfile::tempdir().unwrap();
        let spec = pin(b"abc");
        let count = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..6 {
                s.spawn(|| {
                    let dir = tempfile::tempdir().unwrap();
                    let (path, _) = resolve(dir.path(), "test", &spec, Some(cache.path()), |_| {
                        count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        Ok(Box::new(Cursor::new(b"abc")))
                    })
                    .unwrap();
                    assert_eq!(fs::read(path).unwrap(), b"abc");
                });
            }
        });
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn lazy_download_then_stat_only() {
        let root = tempfile::tempdir().unwrap();
        let cache = tempfile::tempdir().unwrap();
        let data = vec![19; 8 << 20];
        let spec = pin(&data);
        READ_BYTES.set(0);
        let (path, source) = resolve(root.path(), "model", &spec, Some(cache.path()), |_| {
            Ok(Box::new(Cursor::new(data)))
        })
        .unwrap();
        assert_eq!(source, "https");
        assert!(path.ends_with(format!("asset-views/{}.glb", spec.blake3)));
        assert!(path.metadata().unwrap().permissions().readonly());
        assert_eq!(READ_BYTES.get(), 8 << 20);
        READ_BYTES.set(0);
        let start = std::time::Instant::now();
        for _ in 0..100 {
            assert_eq!(
                verify_asset_blob(root.path(), "model", &spec).unwrap(),
                path
            );
        }
        eprintln!("100 warm asset lookups: {:?}", start.elapsed());
        assert_eq!(READ_BYTES.get(), 0);
        audit(root.path(), &spec).unwrap();
        assert!(READ_BYTES.get() >= 8 << 20);
        #[cfg(unix)]
        {
            fs::remove_file(&path).unwrap();
            fs::write(&path, vec![20; 8 << 20]).unwrap();
            assert_eq!(
                verify_asset_blob(root.path(), "model", &spec)
                    .unwrap_err()
                    .code,
                ExtErrorCode::HashMismatch
            );
        }
    }
}
