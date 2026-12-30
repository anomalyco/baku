//! Generic farm extension discovery, deterministic BLAKE3 bundling (`BAEXTB01`),
//! zero-copy offer envelope (`BAEXTE01`), worker hash-caching, Blood source
//! compilation, and 5-step automatic resolution.
//!
//! Works identically for local LAN peers, cloud workers, and mixed LAN+cloud
//! farms. Zero JSON on the wire, in bundles, or in caches.

use crate::{
    Hash,
    manifest::{CHUNK_SIZE, Chunk},
};
use anyhow::{Context, Result, bail, ensure};
use ba_ext::native_v2::{
    BA_EXT_BLOOD_ABI_VERSION, NativeExtManifest, blood_entry_for_dir,
    discover_manifests, parse_manifest_toml, probe_library_loadable,
    resolve_library_path_for_target, target_dll_affixes, target_lib_filenames,
};
pub use ba_protocol::farm::ext::{
    ExtCaps, ExtProvenance, ExtRequirement, ExtRunSpec, ExtSource, ExtSourcesConfig, InstalledExt,
    MissingExt, find_blood_binary, format_missing_error, format_missing_hint, host_target_triple,
    is_blood_available,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    net::{IpAddr, ToSocketAddrs},
    ops::Range,
    path::{Component, Path, PathBuf},
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

/// Magic header for a deterministic, content-addressed extension bundle.
pub const BUNDLE_MAGIC: &[u8; 8] = b"BAEXTB01";
const BUNDLE_VERSION: u32 = 1;

/// Magic trailer appended to an offer payload carrying one or more extension bundles.
pub const ENVELOPE_MAGIC: &[u8; 8] = b"BAEXTE01";
const ENVELOPE_VERSION: u32 = 1;

/// Optional base URL for a public/studio extension registry.
pub const ENV_EXT_REGISTRY_URL: &str = "BAKU_EXT_REGISTRY_URL";

/// Set to `1` or `true` to permit loopback extension fetch URLs (tests).
pub const ENV_EXT_ALLOW_LOOPBACK: &str = "BAKU_EXT_ALLOW_LOOPBACK";

static HOME_EXT_HTTP_FETCH_COUNT: AtomicU64 = AtomicU64::new(0);
static WORKER_EXT_HTTP_FETCH_COUNT: AtomicU64 = AtomicU64::new(0);
static BLOOD_COMPILE_COUNT: AtomicU64 = AtomicU64::new(0);
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Always-on telemetry: actual HTTP GET requests sent by extension resolution.
pub fn ext_http_fetch_counts() -> (u64, u64) {
    (
        HOME_EXT_HTTP_FETCH_COUNT.load(Ordering::Relaxed),
        WORKER_EXT_HTTP_FETCH_COUNT.load(Ordering::Relaxed),
    )
}

/// Always-on telemetry: number of `blood build` invocations.
pub fn blood_compile_count() -> u64 {
    BLOOD_COMPILE_COUNT.load(Ordering::Relaxed)
}

/// Whether loopback extension fetch targets are permitted by the environment.
pub fn env_allow_loopback() -> bool {
    std::env::var(ENV_EXT_ALLOW_LOOPBACK)
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Optional content digests pinned for a downloaded extension artifact.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpectedDigest {
    pub sha256: Option<Hash>,
    pub blake3: Option<Hash>,
}

fn decode_integrity_hash(name: &str, value: &str, raw: &str) -> Result<Hash> {
    if value.len() != 64 {
        bail!("invalid {name} integrity pin '{value}' in '{raw}': expected 64 hex characters");
    }
    let bytes = hex::decode(value)
        .with_context(|| format!("invalid {name} hex integrity pin '{value}' in '{raw}'"))?;
    bytes
        .try_into()
        .map_err(|_| anyhow::anyhow!("invalid {name} integrity pin length in '{raw}'"))
}

/// Split `url#fragment` integrity parameters from an extension URL.
pub fn parse_url_integrity(raw: &str) -> Result<(&str, ExpectedDigest)> {
    let Some((url, fragment)) = raw.split_once('#') else {
        return Ok((raw, ExpectedDigest::default()));
    };
    let mut digest = ExpectedDigest::default();
    for part in fragment.split('&') {
        if part.is_empty() {
            continue;
        }
        if part == "sha256" || part == "blake3" {
            bail!("integrity fragment parameter '{part}' is missing '=<64 hex chars>' in '{raw}'");
        }
        if let Some(value) = part.strip_prefix("sha256=") {
            if digest.sha256.is_some() {
                bail!("duplicate sha256 integrity pin in '{raw}'");
            }
            digest.sha256 = Some(decode_integrity_hash("sha256", value, raw)?);
        } else if let Some(value) = part.strip_prefix("blake3=") {
            if digest.blake3.is_some() {
                bail!("duplicate blake3 integrity pin in '{raw}'");
            }
            digest.blake3 = Some(decode_integrity_hash("blake3", value, raw)?);
        }
    }
    Ok((url, digest))
}

fn merge_expected(a: ExpectedDigest, b: ExpectedDigest, label: &str) -> Result<ExpectedDigest> {
    let merge = |name: &str, x: Option<Hash>, y: Option<Hash>| -> Result<Option<Hash>> {
        match (x, y) {
            (Some(x), Some(y)) if x != y => bail!(
                "{label}: conflicting {name} integrity pins: {} vs {}",
                hex::encode(x),
                hex::encode(y)
            ),
            (Some(x), _) => Ok(Some(x)),
            (None, Some(y)) => Ok(Some(y)),
            (None, None) => Ok(None),
        }
    };
    Ok(ExpectedDigest {
        sha256: merge("sha256", a.sha256, b.sha256)?,
        blake3: merge("blake3", a.blake3, b.blake3)?,
    })
}

/// Stream-verify a file against any pinned SHA-256 / BLAKE3 digests.
fn verify_file_digest(path: &Path, expected: ExpectedDigest, url_label: &str) -> Result<()> {
    if expected.sha256.is_none() && expected.blake3.is_none() {
        return Ok(());
    }
    use sha2::Digest;
    let mut file = File::open(path).with_context(|| {
        format!(
            "opening downloaded extension {url_label} at {}",
            path.display()
        )
    })?;
    let mut sha = expected.sha256.map(|_| sha2::Sha256::new());
    let mut b3 = expected.blake3.map(|_| blake3::Hasher::new());
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("reading {}", path.display()))?;
        if n == 0 {
            break;
        }
        if let Some(hasher) = &mut sha {
            hasher.update(&buf[..n]);
        }
        if let Some(hasher) = &mut b3 {
            hasher.update(&buf[..n]);
        }
    }
    if let (Some(expected_sha), Some(hasher)) = (expected.sha256, sha) {
        let actual: Hash = hasher.finalize().into();
        if actual != expected_sha {
            bail!(
                "extension {url_label} sha256 digest mismatch: expected {}, got {}",
                hex::encode(expected_sha),
                hex::encode(actual)
            );
        }
    }
    if let (Some(expected_blake3), Some(hasher)) = (expected.blake3, b3) {
        let actual = *hasher.finalize().as_bytes();
        if actual != expected_blake3 {
            bail!(
                "extension {url_label} blake3 digest mismatch: expected {}, got {}",
                hex::encode(expected_blake3),
                hex::encode(actual)
            );
        }
    }
    Ok(())
}

/// Detect a URL scheme prefix (`scheme://...`, `data:`, `javascript:`).
pub fn has_url_scheme(spec: &str) -> Option<&str> {
    if let Some((scheme, _)) = spec.split_once("://") {
        let mut chars = scheme.chars();
        if let Some(first) = chars.next()
            && first.is_ascii_alphabetic()
            && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        {
            return Some(scheme);
        }
    }
    for prefix in ["data:", "javascript:"] {
        if let Some(head) = spec.get(..prefix.len())
            && head.eq_ignore_ascii_case(prefix)
        {
            return Some(&head[..head.len() - 1]);
        }
    }
    None
}

enum SourceKind<'a> {
    Local(&'a str),
    HttpUrl,
    Unsupported(&'a str),
}

fn classify_source_spec(spec: &str) -> SourceKind<'_> {
    if let Some(path) = spec.strip_prefix("file://") {
        return SourceKind::Local(path);
    }
    if let Some(scheme) = has_url_scheme(spec) {
        if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
            return SourceKind::HttpUrl;
        }
        return SourceKind::Unsupported(scheme);
    }
    SourceKind::Local(spec)
}

struct ParsedHttpUrl<'a> {
    host: &'a str,
    port: u16,
}

fn parse_http_url_syntax(url: &str) -> Result<ParsedHttpUrl<'_>> {
    ensure!(!url.is_empty(), "extension URL is empty");
    ensure!(
        !url.chars()
            .any(|c| c.is_control() || c.is_whitespace() || c == '\0'),
        "extension URL contains control or whitespace characters: {url:?}"
    );
    let Some((scheme, rest)) = url.split_once("://") else {
        bail!(
            "unsupported extension URL scheme (only http:// and https:// are allowed): {url}"
        );
    };
    let is_https = if scheme.eq_ignore_ascii_case("https") {
        true
    } else if scheme.eq_ignore_ascii_case("http") {
        false
    } else {
        bail!(
            "unsupported extension URL scheme '{scheme}' (only http:// and https:// are allowed): {url}"
        );
    };
    let authority_end = rest
        .find(['/', '?', '#'])
        .unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    ensure!(!authority.is_empty(), "extension URL has empty host: {url}");
    ensure!(
        !authority.contains('@'),
        "extension URL must not contain userinfo: {url}"
    );
    let (host, port_str) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let Some(close) = after_bracket.find(']') else {
            bail!("invalid bracketed IPv6 extension URL authority: {url}");
        };
        let host = &after_bracket[..close];
        ensure!(!host.is_empty(), "extension URL has empty host: {url}");
        host.parse::<std::net::Ipv6Addr>()
            .with_context(|| format!("invalid IPv6 host '{host}' in extension URL"))?;
        let remainder = &after_bracket[close + 1..];
        let port_str = if remainder.is_empty() {
            None
        } else if let Some(port) = remainder.strip_prefix(':') {
            Some(port)
        } else {
            bail!("invalid extension URL authority: {url}");
        };
        (host, port_str)
    } else {
        let (host, port_str) = match authority.split_once(':') {
            Some((host, port)) => {
                ensure!(
                    !port.contains(':'),
                    "invalid unbracketed IPv6 extension URL authority: {url}"
                );
                (host, Some(port))
            }
            None => (authority, None),
        };
        ensure!(!host.is_empty(), "extension URL has empty host: {url}");
        (host, port_str)
    };
    let port = match port_str {
        Some(port) => {
            ensure!(
                !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()),
                "invalid port '{port}' in extension URL: {url}"
            );
            let port: u16 = port
                .parse()
                .with_context(|| format!("invalid port '{port}' in extension URL"))?;
            ensure!(port > 0, "port must be greater than zero in extension URL: {url}");
            port
        }
        None if is_https => 443,
        None => 80,
    };
    Ok(ParsedHttpUrl { host, port })
}

fn is_blocked_ip(ip: IpAddr, allow_loopback: bool) -> Option<&'static str> {
    match ip {
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_blocked_ip(IpAddr::V4(v4), allow_loopback);
            }
            let segments = v6.segments();
            if segments == [0, 0, 0, 0, 0, 0, 0, 1] {
                return if allow_loopback {
                    None
                } else {
                    Some("loopback address")
                };
            }
            if segments == [0; 8] {
                return Some("unspecified address");
            }
            if (segments[0] & 0xff00) == 0xff00 {
                return Some("multicast address");
            }
            if (segments[0] & 0xffc0) == 0xfe80 {
                return Some("link-local address");
            }
            if (segments[0] & 0xfe00) == 0xfc00 {
                return Some("unique local address");
            }
            None
        }
        IpAddr::V4(v4) => {
            let [a, b, c, d] = v4.octets();
            if a == 127 {
                return if allow_loopback {
                    None
                } else {
                    Some("loopback address")
                };
            }
            if a == 169 && b == 254 {
                return Some("link-local address");
            }
            if a == 10 || (a == 172 && (16..=31).contains(&b)) || (a == 192 && b == 168) {
                return Some("private address");
            }
            if a == 100 && (64..=127).contains(&b) {
                return Some("carrier-grade NAT address");
            }
            if a == 0 {
                return Some("unspecified address");
            }
            if (a & 0xf0) == 0xe0 {
                return Some("multicast address");
            }
            if [a, b, c, d] == [255, 255, 255, 255] {
                return Some("broadcast address");
            }
            None
        }
    }
}

fn is_metadata_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("metadata.google.internal")
        || host
            .strip_suffix('.')
            .is_some_and(|h| h.eq_ignore_ascii_case("metadata.google.internal"))
}

/// Validate URL syntax and integrity pins without DNS or network I/O.
pub fn validate_ext_url_syntax(url: &str) -> Result<(&str, ExpectedDigest)> {
    ensure!(!url.is_empty(), "extension URL is empty");
    ensure!(
        !url.chars()
            .any(|c| c.is_control() || c.is_whitespace() || c == '\0'),
        "extension URL contains control or whitespace characters: {url:?}"
    );
    let (clean_url, digest) = parse_url_integrity(url)?;
    let _ = parse_http_url_syntax(clean_url)?;
    Ok((clean_url, digest))
}

/// Validate an extension fetch URL, rejecting unsupported schemes and SSRF
/// targets (including any resolved address that is blocked).
pub fn validate_ext_fetch_url(url: &str, allow_loopback: bool) -> Result<()> {
    let parsed = parse_http_url_syntax(url)?;
    let host = parsed.host;
    ensure!(
        !is_metadata_host(host),
        "SSRF blocked: extension URL host '{host}' is a cloud metadata endpoint"
    );
    if let Ok(ip) = host.parse::<IpAddr>() {
        if let Some(reason) = is_blocked_ip(ip, allow_loopback) {
            bail!("SSRF blocked: extension URL host '{host}' is {reason}");
        }
        return Ok(());
    }
    let addrs = (host, parsed.port)
        .to_socket_addrs()
        .with_context(|| format!("resolving extension URL host '{host}'"))?;
    let addrs: Vec<_> = addrs.collect();
    ensure!(
        !addrs.is_empty(),
        "extension URL host '{host}' resolved to no addresses"
    );
    for addr in addrs {
        if let Some(reason) = is_blocked_ip(addr.ip(), allow_loopback) {
            bail!(
                "SSRF blocked: extension URL host '{host}' resolves to {} ({reason})",
                addr.ip()
            );
        }
    }
    Ok(())
}

fn is_https_url(url: &str) -> bool {
    url.get(..8)
        .is_some_and(|p| p.eq_ignore_ascii_case("https://"))
}

fn is_plain_http_url(url: &str) -> bool {
    url.get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
}

fn resolve_redirect_url(current: &str, location: &str) -> Result<String> {
    let location = location.trim();
    if location.is_empty() {
        bail!("redirect Location header is empty");
    }
    if location.starts_with("//") {
        let scheme_end = current.find("://").context("current URL missing scheme")?;
        return Ok(format!("{}:{}", &current[..scheme_end], location));
    }
    if has_url_scheme(location).is_some() {
        return Ok(location.to_owned());
    }
    let scheme_end = current.find("://").context("current URL missing scheme")?;
    let after_scheme = &current[scheme_end + 3..];
    let authority_end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let origin = &current[..scheme_end + 3 + authority_end];
    if location.starts_with('/') {
        return Ok(format!("{origin}{location}"));
    }
    let path_only = after_scheme[authority_end..]
        .split(['?', '#'])
        .next()
        .unwrap_or("");
    if location.starts_with('?') {
        return Ok(format!("{origin}{path_only}{location}"));
    }
    let base_path = if path_only.is_empty() { "/" } else { path_only };
    let dir = match base_path.rfind('/') {
        Some(i) => &base_path[..=i],
        None => "/",
    };
    Ok(format!("{origin}{dir}{location}"))
}

/// Whether a [`PackedBundle`] carries a prebuilt native library or Blood source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ExtBundleKind {
    Binary = 1,
    Source = 2,
}

impl ExtBundleKind {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            1 => Ok(Self::Binary),
            2 => Ok(Self::Source),
            other => bail!("unknown BAEXTB01 bundle kind {other}"),
        }
    }
}

/// One immutable, BLAKE3-addressed `BAEXTB01` extension bundle.
#[derive(Clone, Debug)]
pub struct PackedBundle {
    pub id: String,
    pub version: String,
    pub target: String,
    pub kind: ExtBundleKind,
    pub blake3: Hash,
    pub bytes: Arc<Vec<u8>>,
}

impl PackedBundle {
    /// Whether this bundle carries a Blood source entry point (`package.blood`
    /// or a `.blood` source file) that a worker with `blood` can compile
    /// natively when the prebuilt binary is for another OS/arch or libc ABI.
    pub fn has_blood_source(&self) -> bool {
        if self.kind == ExtBundleKind::Source {
            return true;
        }
        bundle_contains_blood_source(&self.bytes)
    }
}

fn bundle_contains_blood_source(bytes: &[u8]) -> bool {
    let mut r = Reader(bytes);
    if r.take(8).ok() != Some(BUNDLE_MAGIC) {
        return false;
    }
    if r.u32().ok() != Some(BUNDLE_VERSION) {
        return false;
    }
    if r.u8().is_err() || r.str().is_err() || r.str().is_err() || r.str().is_err() {
        return false;
    }
    let Ok(count) = r.u32() else {
        return false;
    };
    for _ in 0..count {
        let Ok(rel) = r.str() else {
            return false;
        };
        if r.u32().is_err() {
            return false;
        }
        let Ok(len) = r.u64().and_then(|n| usize::try_from(n).map_err(Into::into)) else {
            return false;
        };
        if r.take(len).is_err() {
            return false;
        }
        if matches!(
            rel.as_str(),
            "package.blood"
                | "src/lib.blood"
                | "lib.blood"
                | "src/main.blood"
                | "main.blood"
                | "blood/package.blood"
        ) || rel.ends_with(".blood")
        {
            return true;
        }
    }
    false
}

/// Error returned when one or more required extensions cannot be resolved for
/// one or more worker target triples.
#[derive(Clone, Debug)]
pub struct MissingExtensionsError {
    pub missing: Vec<MissingExt>,
}

impl std::fmt::Display for MissingExtensionsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&format_missing_error(&self.missing))
    }
}

impl std::error::Error for MissingExtensionsError {}

/// Discover this host's advertised [`ExtCaps`] (target triple, `blood` compiler
/// availability, and installed native ABI v3 extensions with full-bundle
/// `BAEXTB01` BLAKE3 content digests matching [`pack_binary_dir`]).
pub fn discover_host_caps(extra_dirs: &[PathBuf]) -> ExtCaps {
    let host_target = host_target_triple();
    let (manifests, _) = discover_manifests(extra_dirs, None);
    let mut installed = Vec::new();
    for m in manifests {
        if m.library_path.is_none() {
            continue;
        }
        let Ok(digest) = hash_binary_dir(&m.root_dir, &host_target, true) else {
            continue;
        };
        installed.push(InstalledExt {
            id: m.id,
            version: m.version,
            blake3: digest,
        });
    }
    installed.sort_by(|a, b| a.id.cmp(&b.id));
    ExtCaps {
        target: host_target,
        has_blood: locate_blood_binary().is_some(),
        installed,
    }
}

fn is_skipped_dir(name: &str) -> bool {
    matches!(name, ".git" | "target" | ".blood" | "node_modules")
}

fn is_shared_lib_ext(ext: &str) -> bool {
    matches!(ext.to_ascii_lowercase().as_str(), "so" | "dylib" | "dll")
}

fn validate_rel_path(rel: &str) -> Result<PathBuf> {
    ensure!(!rel.is_empty(), "empty bundle entry path");
    ensure!(
        !rel.contains('\\') && !rel.contains('\0'),
        "invalid bundle entry path '{rel}'"
    );
    let p = Path::new(rel);
    ensure!(!p.is_absolute(), "absolute bundle entry path '{rel}'");
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg.to_str().context("non-UTF-8 bundle entry path")?;
                ensure!(
                    !s.is_empty() && s != "." && s != "..",
                    "invalid path segment '{rel}'"
                );
                out.push(seg);
            }
            _ => bail!("bundle entry path '{rel}' escapes extension root"),
        }
    }
    ensure!(
        !out.as_os_str().is_empty(),
        "empty bundle entry path '{rel}'"
    );
    Ok(out)
}

fn file_mode(path: &Path, is_lib: bool) -> u32 {
    if is_lib {
        return 0o755;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(path)
            && meta.permissions().mode() & 0o111 != 0
        {
            return 0o755;
        }
    }
    0o644
}

fn canonical_bundle_root(root: &Path) -> Result<PathBuf> {
    fs::canonicalize(root).with_context(|| format!("resolving extension root {}", root.display()))
}

fn ensure_manifest_confined(canonical_root: &Path, manifest_path: &Path) -> Result<()> {
    let meta = fs::symlink_metadata(manifest_path)
        .with_context(|| format!("stat {}", manifest_path.display()))?;
    let target = match fs::canonicalize(manifest_path) {
        Ok(target) => target,
        Err(e) => bail!(
            "symlink escape: dangling manifest symlink '{}' under extension root '{}': {e}",
            manifest_path.display(),
            canonical_root.display()
        ),
    };
    if meta.file_type().is_symlink() {
        ensure!(
            target.starts_with(canonical_root),
            "symlink escape: manifest symlink '{}' resolves to '{}' outside extension root '{}'",
            manifest_path.display(),
            target.display(),
            canonical_root.display()
        );
    } else {
        ensure!(
            target.starts_with(canonical_root),
            "extension manifest '{}' resolves to '{}' outside extension root '{}'",
            manifest_path.display(),
            target.display(),
            canonical_root.display()
        );
    }
    Ok(())
}

fn collect_tree(
    root: &Path,
    allowed_lib_ext: Option<&str>,
    files: &mut BTreeMap<String, (PathBuf, u32)>,
) -> Result<()> {
    let canonical_root = canonical_bundle_root(root)?;
    let mut visited_dirs = BTreeSet::new();
    visited_dirs.insert(canonical_root.clone());
    let mut stack = vec![(root.to_path_buf(), canonical_root.clone())];
    while let Some((dir, _)) = stack.pop() {
        for entry in fs::read_dir(&dir).with_context(|| format!("reading {}", dir.display()))? {
            let entry = entry?;
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            let path = entry.path();
            let ft = entry.file_type()?;
            if ft.is_dir() {
                if !is_skipped_dir(name) {
                    let canonical = fs::canonicalize(&path)
                        .with_context(|| format!("resolving {}", path.display()))?;
                    ensure!(
                        canonical.starts_with(&canonical_root),
                        "extension directory '{}' resolves to '{}' outside extension root '{}'",
                        path.display(),
                        canonical.display(),
                        canonical_root.display()
                    );
                    if visited_dirs.insert(canonical.clone()) {
                        stack.push((path, canonical));
                    }
                }
                continue;
            }
            let is_file = if ft.is_symlink() {
                let canonical = match fs::canonicalize(&path) {
                    Ok(target) => target,
                    Err(e) => bail!(
                        "symlink escape: dangling symlink '{}' under extension root '{}': {e}",
                        path.display(),
                        canonical_root.display()
                    ),
                };
                ensure!(
                    canonical.starts_with(&canonical_root),
                    "symlink escape: symlink '{}' resolves to '{}' outside extension root '{}'",
                    path.display(),
                    canonical.display(),
                    canonical_root.display()
                );
                let target_meta = fs::metadata(&canonical)
                    .with_context(|| format!("stat {}", canonical.display()))?;
                if target_meta.is_dir() {
                    if !is_skipped_dir(name) && visited_dirs.insert(canonical.clone()) {
                        stack.push((path, canonical));
                    }
                    continue;
                }
                target_meta.is_file()
            } else {
                ft.is_file()
            };
            if is_file {
                if name == ".ready" {
                    continue;
                }
                let rel = path
                    .strip_prefix(root)?
                    .to_str()
                    .context("non-UTF-8 extension file path")?
                    .replace('\\', "/");
                let in_assets = rel.starts_with("assets/");
                if !in_assets
                    && let Some(ext) = path.extension().and_then(|e| e.to_str())
                    && is_shared_lib_ext(ext)
                {
                    match allowed_lib_ext {
                        Some(want) if ext.eq_ignore_ascii_case(want) => {}
                        _ => continue,
                    }
                }
                let mode = file_mode(&path, false);
                files.entry(rel).or_insert((path, mode));
            }
        }
    }
    Ok(())
}

fn encode_bundle(
    id: &str,
    version: &str,
    target: &str,
    kind: ExtBundleKind,
    files: &BTreeMap<String, (PathBuf, u32)>,
) -> Result<PackedBundle> {
    let mut out = Vec::new();
    out.extend_from_slice(BUNDLE_MAGIC);
    out.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
    out.push(kind as u8);
    put_str(&mut out, id);
    put_str(&mut out, version);
    put_str(&mut out, target);
    let count = u32::try_from(files.len()).context("bundle file count overflow")?;
    out.extend_from_slice(&count.to_le_bytes());
    for (rel, (path, mode)) in files {
        validate_rel_path(rel)?;
        let mut file =
            fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
        let len = file
            .metadata()
            .with_context(|| format!("stat {}", path.display()))?
            .len();
        put_str(&mut out, rel);
        out.extend_from_slice(&mode.to_le_bytes());
        let len_pos = out.len();
        out.extend_from_slice(&len.to_le_bytes());
        let copied = std::io::copy(&mut file, &mut out)
            .with_context(|| format!("reading {}", path.display()))?;
        if copied != len {
            out[len_pos..len_pos + 8].copy_from_slice(&copied.to_le_bytes());
        }
    }
    let blake3 = *blake3::hash(&out).as_bytes();
    Ok(PackedBundle {
        id: id.to_owned(),
        version: version.to_owned(),
        target: target.to_owned(),
        kind,
        blake3,
        bytes: Arc::new(out),
    })
}

fn hash_bundle_files(
    id: &str,
    version: &str,
    target: &str,
    kind: ExtBundleKind,
    files: &BTreeMap<String, (PathBuf, u32)>,
) -> Result<Hash> {
    let mut h = blake3::Hasher::new();
    let put = |h: &mut blake3::Hasher, s: &str| {
        h.update(&(s.len() as u32).to_le_bytes());
        h.update(s.as_bytes());
    };
    h.update(BUNDLE_MAGIC);
    h.update(&BUNDLE_VERSION.to_le_bytes());
    h.update(&[kind as u8]);
    put(&mut h, id);
    put(&mut h, version);
    put(&mut h, target);
    let count = u32::try_from(files.len()).context("bundle file count overflow")?;
    h.update(&count.to_le_bytes());
    let mut buf = [0u8; 64 * 1024];
    for (rel, (path, mode)) in files {
        validate_rel_path(rel)?;
        let mut file =
            fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
        let len = file
            .metadata()
            .with_context(|| format!("stat {}", path.display()))?
            .len();
        put(&mut h, rel);
        h.update(&mode.to_le_bytes());
        h.update(&len.to_le_bytes());
        let mut copied = 0u64;
        loop {
            let n = file
                .read(&mut buf)
                .with_context(|| format!("reading {}", path.display()))?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
            copied += n as u64;
        }
        ensure!(
            copied == len,
            "extension file {} changed size while hashing (expected {len}, read {copied})",
            path.display()
        );
    }
    Ok(*h.finalize().as_bytes())
}

type BundleFiles = BTreeMap<String, (PathBuf, u32)>;

/// Accept only the pure-Blood `ba_ext_init_blood` ABI (v3) for farm bundling/compilation.
fn ensure_supported_manifest_abi(manifest: &NativeExtManifest) -> Result<()> {
    ensure!(
        manifest.abi_version == BA_EXT_BLOOD_ABI_VERSION,
        "extension '{}' declares unsupported native ABI version {} (supported: pure-Blood {})",
        manifest.id,
        manifest.abi_version,
        BA_EXT_BLOOD_ABI_VERSION
    );
    Ok(())
}

fn collect_binary_dir_files(
    root: &Path,
    target: &str,
    allow_generic: bool,
) -> Result<(NativeExtManifest, BundleFiles)> {
    let canonical_root = canonical_bundle_root(root)?;
    let manifest_path = root.join("extension.toml");
    ensure_manifest_confined(&canonical_root, &manifest_path)?;
    let manifest = parse_manifest_toml(&manifest_path)
        .with_context(|| format!("parsing {}", manifest_path.display()))?;
    ensure_supported_manifest_abi(&manifest)?;
    let (_, lib_ext) =
        target_dll_affixes(target).with_context(|| format!("unsupported target '{target}'"))?;
    let lib_path = resolve_library_path_for_target(
        &manifest.root_dir,
        &manifest.library_name,
        target,
        allow_generic,
    )?
    .with_context(|| {
        format!(
            "no compiled library '{}' for target '{target}' under {}",
            manifest.library_name,
            manifest.root_dir.display()
        )
    })?;
    let raw_lib_path = lib_path;
    let lib_path = match fs::canonicalize(&raw_lib_path) {
        Ok(target) => target,
        Err(e) => bail!(
            "symlink escape: dangling library '{}' under extension root '{}': {e}",
            raw_lib_path.display(),
            canonical_root.display()
        ),
    };
    ensure!(
        lib_path.starts_with(&canonical_root),
        "symlink escape: library '{}' resolves to '{}' outside extension root '{}'",
        raw_lib_path.display(),
        lib_path.display(),
        canonical_root.display()
    );

    let mut files = BTreeMap::new();
    files.insert(
        "extension.toml".to_owned(),
        (manifest.manifest_path.clone(), 0o644),
    );
    let lib_rel = if manifest.library_name.contains('/') || manifest.library_name.contains('\\') {
        manifest.library_name.replace('\\', "/")
    } else if let Ok(rel) = lib_path.strip_prefix(&manifest.root_dir) {
        let rel_str = rel
            .to_str()
            .context("non-UTF-8 library path")?
            .replace('\\', "/");
        if rel_str.starts_with("target/") || rel_str.starts_with(".blood/") {
            let fname = lib_path
                .file_name()
                .and_then(|n| n.to_str())
                .context("non-UTF-8 library filename")?;
            format!("lib/{fname}")
        } else {
            rel_str
        }
    } else {
        let fname = lib_path
            .file_name()
            .and_then(|n| n.to_str())
            .context("non-UTF-8 library filename")?;
        format!("lib/{fname}")
    };
    files.insert(lib_rel, (lib_path, 0o755));
    collect_tree(&manifest.root_dir, Some(lib_ext), &mut files)?;
    Ok((manifest, files))
}

/// Compute the exact `BAEXTB01` BLAKE3 content digest that [`pack_binary_dir`]
/// produces for `root` and `target` (covering `extension.toml`, the shared
/// library, and all bundled files/assets) without buffering the bundle in RAM.
pub fn hash_binary_dir(root: &Path, target: &str, allow_generic: bool) -> Result<Hash> {
    let (manifest, files) = collect_binary_dir_files(root, target, allow_generic)?;
    hash_bundle_files(
        &manifest.id,
        &manifest.version,
        target,
        ExtBundleKind::Binary,
        &files,
    )
}

/// Pack a prebuilt native ABI v3 extension directory for `target` into a
/// deterministic, BLAKE3-hashed `BAEXTB01` binary bundle.
pub fn pack_binary_dir(root: &Path, target: &str, allow_generic: bool) -> Result<PackedBundle> {
    let (manifest, files) = collect_binary_dir_files(root, target, allow_generic)?;
    encode_bundle(
        &manifest.id,
        &manifest.version,
        target,
        ExtBundleKind::Binary,
        &files,
    )
}

/// Pack a pure-Blood source extension directory into a deterministic,
/// BLAKE3-hashed `BAEXTB01` source bundle.
pub fn pack_source_dir(root: &Path) -> Result<PackedBundle> {
    let canonical_root = canonical_bundle_root(root)?;
    let manifest_path = root.join("extension.toml");
    ensure_manifest_confined(&canonical_root, &manifest_path)?;
    let manifest = parse_manifest_toml(&manifest_path)
        .with_context(|| format!("parsing {}", manifest_path.display()))?;
    ensure_supported_manifest_abi(&manifest)?;
    ensure!(
        blood_entry_for_dir(&manifest.root_dir, &manifest).is_some(),
        "no Blood source entry (package.blood / lib.blood / main.blood) under {}",
        manifest.root_dir.display()
    );
    let mut files = BTreeMap::new();
    files.insert(
        "extension.toml".to_owned(),
        (manifest.manifest_path.clone(), 0o644),
    );
    collect_tree(&manifest.root_dir, None, &mut files)?;
    encode_bundle(
        &manifest.id,
        &manifest.version,
        "source",
        ExtBundleKind::Source,
        &files,
    )
}

/// Parse and validate a `BAEXTB01` bundle without writing it to disk.
pub fn parse_bundle(bytes: Vec<u8>) -> Result<PackedBundle> {
    let mut r = Reader(&bytes);
    ensure!(r.take(8)? == BUNDLE_MAGIC, "invalid BAEXTB01 magic");
    let version = r.u32()?;
    ensure!(
        version == BUNDLE_VERSION,
        "unsupported BAEXTB01 version {version}"
    );
    let kind = ExtBundleKind::from_u8(r.u8()?)?;
    let id = r.str()?;
    let ext_version = r.str()?;
    let target = r.str()?;
    let count = r.u32()? as usize;
    ensure!(!id.is_empty(), "empty BAEXTB01 extension id");
    let mut seen = BTreeSet::new();
    for _ in 0..count {
        let rel = r.str()?;
        validate_rel_path(&rel)?;
        ensure!(seen.insert(rel), "duplicate BAEXTB01 file path");
        let _mode = r.u32()?;
        let len = usize::try_from(r.u64()?).context("BAEXTB01 file length overflow")?;
        let _ = r.take(len)?;
    }
    ensure!(r.0.is_empty(), "trailing bytes in BAEXTB01 bundle");
    let blake3 = *blake3::hash(&bytes).as_bytes();
    Ok(PackedBundle {
        id,
        version: ext_version,
        target,
        kind,
        blake3,
        bytes: Arc::new(bytes),
    })
}

/// Sanitize an extension ID into a single safe directory component.
pub fn safe_id_dir(id: &str) -> String {
    let mut out = String::with_capacity(id.len());
    for ch in id.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '_') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out == "." || out == ".." {
        format!(
            "ext_{}",
            hex::encode(&blake3::hash(id.as_bytes()).as_bytes()[..8])
        )
    } else {
        out
    }
}

/// Host target ABI key used to isolate worker-native extension builds across
/// OS, architecture, and (on glibc Linux) the runtime glibc version, e.g.
/// `linux-x86_64-glibc2.41`, `macos-aarch64`, `windows-x86_64`.
pub fn host_target_abi() -> String {
    let base = host_target_triple();
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn gnu_get_libc_version() -> *const libc::c_char;
        }
        // SAFETY: glibc guarantees a static, NUL-terminated ASCII version string.
        let ptr = unsafe { gnu_get_libc_version() };
        if !ptr.is_null() {
            // SAFETY: checked non-null above; points to static NUL-terminated string.
            let ver = unsafe { std::ffi::CStr::from_ptr(ptr) }.to_string_lossy();
            let clean: String = ver
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '.')
                .collect();
            if !clean.is_empty() {
                return format!("{base}-glibc{clean}");
            }
        }
    }
    #[cfg(all(target_os = "linux", target_env = "musl"))]
    {
        return format!("{base}-musl");
    }
    base
}

/// Cache directory for a prebuilt `(id, blake3)` bundle under `cache_root`.
pub fn cached_ext_dir(cache_root: &Path, id: &str, blake3: &Hash) -> PathBuf {
    cache_root
        .join("ext")
        .join(safe_id_dir(id))
        .join(hex::encode(blake3))
}

/// Cache directory for a worker-natively compiled extension bundle:
/// `<cache_root>/ext-builds/<bundle_hash>-<target_abi>/`.
pub fn cached_ext_build_dir(cache_root: &Path, blake3: &Hash) -> PathBuf {
    cache_root
        .join("ext-builds")
        .join(format!("{}-{}", hex::encode(blake3), host_target_abi()))
}

fn is_ready_ext_dir(dir: &Path) -> bool {
    dir.join(".ready").is_file() && dir.join("extension.toml").is_file()
}

/// Return an already-materialized cache directory for `(id, blake3)` if present
/// (checking the worker-native `ext-builds/` cache first, then the prebuilt
/// `ext/` cache).
pub fn find_cached_ext_dir(cache_root: &Path, id: &str, blake3: &Hash) -> Option<PathBuf> {
    let built = cached_ext_build_dir(cache_root, blake3);
    if is_ready_ext_dir(&built) {
        return Some(built);
    }
    let prebuilt = cached_ext_dir(cache_root, id, blake3);
    if is_ready_ext_dir(&prebuilt) {
        return Some(prebuilt);
    }
    None
}

/// Remove any prebuilt shared libraries matching `manifest.library_name` inside
/// `ext_dir` so a freshly compiled native library cannot be shadowed by an
/// incompatible host-built binary (for example a root-level `libfoo.so`).
fn remove_prebuilt_libraries(ext_dir: &Path, manifest: &NativeExtManifest, host_target: &str) {
    if manifest.library_name.contains('/') || manifest.library_name.contains('\\') {
        if let Ok(rel) = validate_rel_path(&manifest.library_name.replace('\\', "/")) {
            let _ = fs::remove_file(ext_dir.join(rel));
        }
        return;
    }
    let names = target_lib_filenames(&manifest.library_name, host_target);
    let subdirs = [
        PathBuf::from("lib").join(host_target),
        PathBuf::from("bin").join(host_target),
        PathBuf::from(host_target),
        PathBuf::new(),
        PathBuf::from("lib"),
        PathBuf::from("bin"),
    ];
    for sub in &subdirs {
        for fname in &names {
            let cand = if sub.as_os_str().is_empty() {
                ext_dir.join(fname)
            } else {
                ext_dir.join(sub).join(fname)
            };
            if cand.is_file() {
                let _ = fs::remove_file(cand);
            }
        }
    }
}

/// Unpack and materialize a verified `BAEXTB01` bundle on this worker:
/// - **Fast path:** if the bundle carries a prebuilt shared library matching
///   this worker's OS/arch and a `dlopen` loadability probe succeeds, install
///   it directly into `<cache_root>/ext/<id>/<blake3>/` at zero compile cost.
/// - **Portable build path:** if the bundle is `Source`, targets another
///   OS/arch, or its prebuilt library fails the `dlopen` probe (for example a
///   `GLIBC_*` or ABI/format mismatch) and the bundle includes Blood source,
///   compile it natively into `<cache_root>/ext-builds/<blake3>-<target_abi>/`
///   and verify the freshly compiled library loads cleanly.
/// - **Fail fast & loud:** otherwise return an error containing the full,
///   unredacted `dlopen` and compiler stdout/stderr.
pub fn unpack_and_cache(
    cache_root: &Path,
    expected_id: &str,
    expected_blake3: Hash,
    bytes: &[u8],
) -> Result<PathBuf> {
    if let Some(hit) = find_cached_ext_dir(cache_root, expected_id, &expected_blake3) {
        return Ok(hit);
    }
    let actual = *blake3::hash(bytes).as_bytes();
    ensure!(
        actual == expected_blake3,
        "extension '{expected_id}' bundle BLAKE3 mismatch: expected {}, got {}",
        hex::encode(expected_blake3),
        hex::encode(actual)
    );
    let mut r = Reader(bytes);
    ensure!(r.take(8)? == BUNDLE_MAGIC, "invalid BAEXTB01 magic");
    let version = r.u32()?;
    ensure!(
        version == BUNDLE_VERSION,
        "unsupported BAEXTB01 version {version}"
    );
    let kind = ExtBundleKind::from_u8(r.u8()?)?;
    let id = r.str()?;
    let _ext_version = r.str()?;
    let bundle_target = r.str()?;
    ensure!(
        id == expected_id,
        "extension bundle ID mismatch: expected '{expected_id}', got '{id}'"
    );
    let count = r.u32()? as usize;

    fs::create_dir_all(cache_root).with_context(|| format!("creating {}", cache_root.display()))?;
    let nonce = hex::encode(crate::random::<8>());
    let tmp = cache_root.join(format!(
        ".tmp-ext-{}-{}-{nonce}",
        &hex::encode(expected_blake3)[..12],
        std::process::id()
    ));
    let unpack_res = (|| -> Result<PathBuf> {
        fs::create_dir_all(&tmp)?;
        let mut seen = BTreeSet::new();
        for _ in 0..count {
            let rel = r.str()?;
            let rel_path = validate_rel_path(&rel)?;
            ensure!(seen.insert(rel), "duplicate BAEXTB01 entry");
            let mode = r.u32()?;
            let len = usize::try_from(r.u64()?).context("BAEXTB01 file length overflow")?;
            let data = r.take(len)?;
            let out_path = tmp.join(rel_path);
            if let Some(p) = out_path.parent() {
                fs::create_dir_all(p)?;
            }
            fs::write(&out_path, data)
                .with_context(|| format!("writing {}", out_path.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let perm = if mode & 0o111 != 0 { 0o755 } else { 0o644 };
                fs::set_permissions(&out_path, fs::Permissions::from_mode(perm))?;
            }
            #[cfg(not(unix))]
            let _ = mode;
        }
        ensure!(r.0.is_empty(), "trailing bytes in BAEXTB01 bundle");
        let manifest_path = tmp.join("extension.toml");
        ensure!(
            manifest_path.is_file(),
            "extension '{id}' bundle is missing extension.toml"
        );
        let manifest = parse_manifest_toml(&manifest_path)
            .with_context(|| format!("parsing {}", manifest_path.display()))?;
        ensure_supported_manifest_abi(&manifest)?;
        let host_target = host_target_triple();
        let host_abi = host_target_abi();

        let dest = match kind {
            ExtBundleKind::Binary => {
                let fallback_reason = if bundle_target == host_target {
                    match resolve_library_path_for_target(
                        &tmp,
                        &manifest.library_name,
                        &host_target,
                        true,
                    )? {
                        Some(lib_path) => match probe_shared_library(&lib_path) {
                            Ok(()) => None,
                            Err(dl_err) => Some(format!(
                                "prebuilt library {} (target '{bundle_target}') failed dlopen probe on '{host_abi}': {dl_err}",
                                lib_path.display()
                            )),
                        },
                        None => Some(format!(
                            "prebuilt bundle (target '{bundle_target}') contains no library '{}' for host '{host_target}'",
                            manifest.library_name
                        )),
                    }
                } else {
                    Some(format!(
                        "prebuilt bundle target '{bundle_target}' does not match worker target '{host_target}' ('{host_abi}')"
                    ))
                };

                match fallback_reason {
                    None => cached_ext_dir(cache_root, expected_id, &expected_blake3),
                    Some(reason) => {
                        if blood_entry_for_dir(&tmp, &manifest).is_none() {
                            bail!(
                                "extension '{id}' cannot be loaded on '{host_abi}' and bundle contains no Blood source to compile natively: {reason}"
                            );
                        }
                        tracing::warn!(
                            "extension '{id}': {reason}; compiling bundled Blood source natively for '{host_abi}'"
                        );
                        remove_prebuilt_libraries(&tmp, &manifest, &host_target);
                        let built = compile_blood_source_in(&tmp, Some(cache_root)).map_err(|build_err| {
                            anyhow::anyhow!(
                                "extension '{id}' failed both prebuilt load and native Blood build on '{host_abi}':\nprebuilt: {reason}\nbuild: {build_err:#}"
                            )
                        })?;
                        if let Err(dl_err) = probe_shared_library(&built) {
                            bail!(
                                "extension '{id}' natively compiled library {} failed dlopen probe on '{host_abi}': {dl_err}\n(original prebuilt error: {reason})",
                                built.display()
                            );
                        }
                        cached_ext_build_dir(cache_root, &expected_blake3)
                    }
                }
            }
            ExtBundleKind::Source => {
                let built = compile_blood_source_in(&tmp, Some(cache_root))?;
                if let Err(dl_err) = probe_shared_library(&built) {
                    bail!(
                        "extension '{id}' natively compiled library {} failed dlopen probe on '{host_abi}': {dl_err}",
                        built.display()
                    );
                }
                cached_ext_build_dir(cache_root, &expected_blake3)
            }
        };
        fs::write(tmp.join(".ready"), b"1")?;
        Ok(dest)
    })();
    let dest = match unpack_res {
        Ok(dest) => dest,
        Err(err) => {
            let _ = fs::remove_dir_all(&tmp);
            return Err(err);
        }
    };
    let parent = dest.parent().context("extension cache parent")?;
    if let Err(err) = fs::create_dir_all(parent) {
        let _ = fs::remove_dir_all(&tmp);
        return Err(err).with_context(|| format!("creating {}", parent.display()));
    }
    match fs::rename(&tmp, &dest) {
        Ok(()) => Ok(dest),
        Err(err) => {
            let _ = fs::remove_dir_all(&tmp);
            if is_ready_ext_dir(&dest) {
                Ok(dest)
            } else {
                Err(err).with_context(|| format!("installing cached extension {}", dest.display()))
            }
        }
    }
}

/// Probe whether a shared library can be loaded on this host without calling
/// `ba_ext_init_blood`, returning the full unredacted dynamic-linker error on
/// failure.
pub fn probe_shared_library(path: &Path) -> std::result::Result<(), String> {
    probe_library_loadable(path)
}

/// Extract `(has_entry, package_name)` from a `package.blood` manifest at
/// top-level `Package { ... }` brace depth. Blood 0.0.26 builds cdylibs by
/// package name (`blood build <name> --emit cdylib`), regardless of `entry:`.
fn parse_blood_package_header(text: &str) -> (bool, Option<String>) {
    let mut depth = 0usize;
    let mut has_entry = false;
    let mut name: Option<String> = None;
    for raw_line in text.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if depth == 1 {
            if let Some(rest) = line.strip_prefix("entry").map(str::trim_start)
                && rest.starts_with(':')
            {
                has_entry = true;
            } else if name.is_none()
                && let Some(rest) = line.strip_prefix("name").map(str::trim_start)
                && let Some(after_colon) = rest.strip_prefix(':').map(str::trim_start)
                && let Some(after_quote) = after_colon.strip_prefix('"')
                && let Some(end) = after_quote.find('"')
                && end > 0
            {
                name = Some(after_quote[..end].to_owned());
            }
        }
        let mut in_str = false;
        let mut escaped = false;
        for ch in line.chars() {
            if escaped {
                escaped = false;
                continue;
            }
            if ch == '\\' && in_str {
                escaped = true;
            } else if ch == '"' {
                in_str = !in_str;
            } else if !in_str {
                if ch == '{' {
                    depth += 1;
                } else if ch == '}' {
                    depth = depth.saturating_sub(1);
                }
            }
        }
    }
    (has_entry, name)
}

/// Compile a Blood source extension directory in place into a native cdylib.
pub fn compile_blood_source(ext_dir: &Path) -> Result<PathBuf> {
    compile_blood_source_in(ext_dir, None)
}

/// Locate a Blood compiler, honoring `BLOOD_BIN` before the shared
/// `BLOOD`/`PATH` lookup and the standard `/opt/blood/blood` install.
fn locate_blood_binary() -> Option<PathBuf> {
    let executable_file = |p: &Path| -> bool {
        let Ok(meta) = fs::metadata(p) else {
            return false;
        };
        if !meta.is_file() {
            return false;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            meta.permissions().mode() & 0o111 != 0
        }
        #[cfg(not(unix))]
        {
            true
        }
    };
    if let Some(explicit) = std::env::var_os("BLOOD_BIN").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(explicit);
        if executable_file(&p) {
            return Some(p);
        }
    }
    if let Some(found) = find_blood_binary() {
        return Some(found);
    }
    let fallback = PathBuf::from("/opt/blood/blood");
    if executable_file(&fallback) {
        return Some(fallback);
    }
    None
}

fn compile_blood_source_in(ext_dir: &Path, cache_root: Option<&Path>) -> Result<PathBuf> {
    let manifest_path = ext_dir.join("extension.toml");
    let manifest = parse_manifest_toml(&manifest_path)?;
    ensure_supported_manifest_abi(&manifest)?;
    let root = manifest.root_dir.clone();
    let blood = locate_blood_binary().with_context(|| {
        format!(
            "cannot compile Blood source extension at {}: `blood` compiler is not installed on {}",
            root.display(),
            host_target_abi()
        )
    })?;
    let entry = blood_entry_for_dir(&root, &manifest).with_context(|| {
        format!(
            "extension '{}' has no Blood entry point under {}",
            manifest.id,
            root.display()
        )
    })?;
    let target = host_target_triple();
    let out_lib = if manifest.library_name.contains('/') || manifest.library_name.contains('\\') {
        root.join(validate_rel_path(
            &manifest.library_name.replace('\\', "/"),
        )?)
    } else {
        let fname = target_lib_filenames(&manifest.library_name, &target)
            .into_iter()
            .next()
            .with_context(|| format!("unsupported host target '{target}'"))?;
        root.join("lib").join(&target).join(fname)
    };
    if let Some(parent) = out_lib.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut cmd = Command::new(&blood);
    ba_protocol::platform::suppress_console_window(&mut cmd);
    if std::env::var_os("BLOOD_TOOLCHAIN").is_none() {
        cmd.env("BLOOD_TOOLCHAIN", "local");
    }
    cmd.args(["--no-color", "build"]);
    if entry.file_name().and_then(|n| n.to_str()) == Some("package.blood") {
        cmd.current_dir(entry.parent().unwrap_or(&root));
        let pkg_text =
            fs::read_to_string(&entry).with_context(|| format!("reading {}", entry.display()))?;
        let (_has_entry, pkg_name) = parse_blood_package_header(&pkg_text);
        if let Some(name) = pkg_name
            .as_deref()
            .or_else(|| {
                manifest
                    .blood_package
                    .as_ref()
                    .map(|spec| spec.package_name.as_str())
            })
            .filter(|name| !name.is_empty())
        {
            cmd.arg(name);
        }
    } else {
        cmd.current_dir(&root).arg(&entry);
    }
    cmd.args(["--release", "--emit", "cdylib", "-o"])
        .arg(&out_lib);
    if std::env::var_os("BLOOD_CACHE_DIR").is_none()
        && let Some(root) = cache_root
    {
        let blood_cache = root.join("blood-cache");
        if fs::create_dir_all(&blood_cache).is_ok() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                // Blood refuses cache directories writable by group or others.
                let _ = fs::set_permissions(&blood_cache, fs::Permissions::from_mode(0o700));
            }
            let blood_cache = fs::canonicalize(&blood_cache).unwrap_or(blood_cache);
            cmd.env("BLOOD_CACHE_DIR", blood_cache);
        }
    }
    BLOOD_COMPILE_COUNT.fetch_add(1, Ordering::Relaxed);
    let output = cmd.output().with_context(|| {
        format!(
            "spawning `{}` to build extension '{}'",
            blood.display(),
            manifest.id
        )
    })?;
    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "blood build failed for extension '{}' (status {}):\nstdout:\n{}\nstderr:\n{}",
            manifest.id,
            output.status,
            stdout,
            stderr
        );
    }
    ensure!(
        out_lib.is_file(),
        "blood build succeeded for extension '{}' but did not produce {}",
        manifest.id,
        out_lib.display()
    );
    Ok(out_lib)
}

/// Zero-copy `BAEXTE01` tail appended to a `ba-farm` offer's `Manifest` so
/// extension bundles travel through the exact same `Store` CAS and `swarm.rs`
/// single-upload + P2P chunk transfer as the scene itself.
#[derive(Clone, Debug)]
pub(crate) struct ExtTail {
    pub bundles: Vec<Arc<PackedBundle>>,
    pub footer: Vec<u8>,
    pub chunks: Vec<Chunk>,
    pub bundle_chunk_count: usize,
    /// `(bundle_idx or usize::MAX for footer, byte_range)`.
    slices: Vec<(usize, Range<usize>)>,
    pub total_len: u64,
}

impl ExtTail {
    pub fn build(scene_len: u64, bundles: &[Arc<PackedBundle>]) -> Result<Self> {
        ensure!(!bundles.is_empty(), "empty ExtTail");
        let mut sorted: Vec<Arc<PackedBundle>> = bundles.to_vec();
        sorted.sort_by(|a, b| (&a.id, &a.blake3).cmp(&(&b.id, &b.blake3)));
        sorted.dedup_by(|a, b| a.id == b.id && a.blake3 == b.blake3);

        let mut chunks = Vec::new();
        let mut slices = Vec::new();
        let mut index = Vec::new();
        index.extend_from_slice(&ENVELOPE_VERSION.to_le_bytes());
        index.extend_from_slice(&scene_len.to_le_bytes());
        index.extend_from_slice(&(sorted.len() as u32).to_le_bytes());

        let mut offset = scene_len;
        let mut total_len = 0u64;
        for (bi, b) in sorted.iter().enumerate() {
            let len = b.bytes.len() as u64;
            put_str(&mut index, &b.id);
            put_str(&mut index, &b.target);
            index.push(b.kind as u8);
            index.extend_from_slice(&b.blake3);
            index.extend_from_slice(&offset.to_le_bytes());
            index.extend_from_slice(&len.to_le_bytes());
            let mut pos = 0usize;
            for leaf in b.bytes.chunks(CHUNK_SIZE as usize) {
                chunks.push(Chunk::new(leaf));
                slices.push((bi, pos..pos + leaf.len()));
                pos += leaf.len();
            }
            offset = offset
                .checked_add(len)
                .context("BAEXTE01 offset overflow")?;
            total_len = total_len
                .checked_add(len)
                .context("BAEXTE01 length overflow")?;
        }
        let bundle_chunk_count = chunks.len();
        let index_len = u32::try_from(index.len()).context("BAEXTE01 index overflow")?;
        let mut footer = index;
        footer.extend_from_slice(&index_len.to_le_bytes());
        footer.extend_from_slice(ENVELOPE_MAGIC);
        let mut pos = 0usize;
        for leaf in footer.chunks(CHUNK_SIZE as usize) {
            chunks.push(Chunk::new(leaf));
            slices.push((usize::MAX, pos..pos + leaf.len()));
            pos += leaf.len();
        }
        total_len = total_len
            .checked_add(footer.len() as u64)
            .context("BAEXTE01 footer length overflow")?;
        Ok(Self {
            bundles: sorted,
            footer,
            chunks,
            bundle_chunk_count,
            slices,
            total_len,
        })
    }

    pub fn leaf(&self, index: usize) -> Result<&[u8]> {
        let (which, range) = self
            .slices
            .get(index)
            .with_context(|| format!("extension tail chunk {index} out of range"))?;
        if *which == usize::MAX {
            Ok(&self.footer[range.clone()])
        } else {
            Ok(&self.bundles[*which].bytes[range.clone()])
        }
    }

    pub fn update_sha256(&self, h: &mut sha2::Sha256) {
        use sha2::Digest;
        for b in &self.bundles {
            h.update(b.bytes.as_slice());
        }
        h.update(&self.footer);
    }
}

/// If `staged_path` ends with a `BAEXTE01` trailer, verify, unpack (and compile
/// if source) every embedded extension bundle into `<cache_root>/ext/<id>/<blake3>/`,
/// truncate `staged_path` back to the exact original scene bytes, and return
/// the cached extension directories to prepend to `BA_EXTENSIONS_DIR`.
pub fn strip_and_install_envelope(staged_path: &Path, cache_root: &Path) -> Result<Vec<PathBuf>> {
    Ok(strip_and_install_envelope_with_bundles(staged_path, cache_root)?.0)
}

/// Like [`strip_and_install_envelope`], and also returns the verified
/// [`PackedBundle`]s extracted from the `BAEXTE01` trailer so the producer
/// worker can re-append them onto a newly sealed scene for sibling pods.
pub fn strip_and_install_envelope_with_bundles(
    staged_path: &Path,
    cache_root: &Path,
) -> Result<(Vec<PathBuf>, Vec<Arc<PackedBundle>>)> {
    let mut file = File::open(staged_path)
        .with_context(|| format!("opening staged scene {}", staged_path.display()))?;
    let file_len = file.metadata()?.len();
    if file_len < 12 {
        return Ok((Vec::new(), Vec::new()));
    }
    file.seek(SeekFrom::End(-12))?;
    let mut trailer = [0u8; 12];
    file.read_exact(&mut trailer)?;
    if &trailer[4..12] != ENVELOPE_MAGIC {
        return Ok((Vec::new(), Vec::new()));
    }
    let index_len = u32::from_le_bytes(trailer[0..4].try_into().unwrap()) as u64;
    let index_start = file_len
        .checked_sub(12 + index_len)
        .context("invalid BAEXTE01 index length")?;
    file.seek(SeekFrom::Start(index_start))?;
    let mut index_bytes = vec![0u8; index_len as usize];
    file.read_exact(&mut index_bytes)?;

    let mut r = Reader(&index_bytes);
    let version = r.u32()?;
    ensure!(
        version == ENVELOPE_VERSION,
        "unsupported BAEXTE01 version {version}"
    );
    let scene_len = r.u64()?;
    ensure!(scene_len <= index_start, "invalid BAEXTE01 scene_len");
    let count = r.u32()? as usize;
    let mut entries = Vec::with_capacity(count.min(r.0.len() / 57 + 1));
    let mut cursor = scene_len;
    for _ in 0..count {
        let id = r.str()?;
        let _target = r.str()?;
        let _kind = ExtBundleKind::from_u8(r.u8()?)?;
        let blake3: Hash = r.take(32)?.try_into().unwrap();
        let offset = r.u64()?;
        let len = r.u64()?;
        let end = offset.checked_add(len).context("BAEXTE01 entry overflow")?;
        ensure!(
            offset == cursor && end <= index_start,
            "invalid BAEXTE01 bundle extent for '{id}'"
        );
        cursor = end;
        entries.push((id, blake3, offset, len));
    }
    ensure!(
        cursor == index_start,
        "unindexed bytes in BAEXTE01 envelope"
    );
    ensure!(r.0.is_empty(), "trailing bytes in BAEXTE01 index");

    let mut dirs = Vec::with_capacity(entries.len());
    let mut bundles = Vec::with_capacity(entries.len());
    for (id, blake3, offset, len) in entries {
        let len_usize = usize::try_from(len).context("BAEXTE01 bundle too large for memory")?;
        let mut buf = vec![0u8; len_usize];
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut buf)?;
        let parsed = parse_bundle(buf)
            .with_context(|| format!("verifying BAEXTE01 bundle '{id}'"))?;
        ensure!(
            parsed.id == id && parsed.blake3 == blake3,
            "BAEXTE01 bundle identity mismatch for '{id}'"
        );
        let prebuilt_dir = cached_ext_dir(cache_root, &id, &blake3);
        let installed = if let Some(dest) = find_cached_ext_dir(cache_root, &id, &blake3) {
            dest
        } else {
            unpack_and_cache(cache_root, &id, blake3, parsed.bytes.as_slice())?
        };
        let outgoing = if parsed.kind == ExtBundleKind::Source || installed != prebuilt_dir {
            let compiled = pack_binary_dir(&installed, &host_target_triple(), true)
                .with_context(|| format!("repacking compiled extension '{id}' for siblings"))?;
            Arc::new(compiled)
        } else {
            Arc::new(parsed)
        };
        dirs.push(installed);
        bundles.push(outgoing);
    }
    drop(file);

    let trunc = OpenOptions::new()
        .write(true)
        .open(staged_path)
        .with_context(|| format!("truncating staged scene {}", staged_path.display()))?;
    trunc.set_len(scene_len)?;
    trunc.sync_all()?;
    Ok((dirs, bundles))
}

/// Append a streaming `BAEXTE01` extension envelope to `scene_path` and sync
/// the file. Returns the resulting total file length (unchanged when empty).
pub fn append_envelope_to_file(scene_path: &Path, bundles: &[Arc<PackedBundle>]) -> Result<u64> {
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(scene_path)
        .with_context(|| format!("opening sealed scene {}", scene_path.display()))?;
    let scene_len = file.metadata()?.len();
    if bundles.is_empty() {
        return Ok(scene_len);
    }
    let tail = ExtTail::build(scene_len, bundles)?;
    file.seek(SeekFrom::End(0))?;
    for index in 0..tail.chunks.len() {
        file.write_all(tail.leaf(index)?)?;
    }
    file.flush()?;
    file.sync_all()?;
    scene_len
        .checked_add(tail.total_len)
        .context("BAEXTE01 envelope length overflow")
}

/// Options controlling the 5-step automatic extension resolver.
#[derive(Clone, Debug)]
pub struct ResolveOptions {
    pub extra_search_dirs: Vec<PathBuf>,
    pub use_default_search_dirs: bool,
    pub extra_sources: Vec<ExtSource>,
    pub config_path: Option<PathBuf>,
    pub fetch_cache: PathBuf,
    pub allow_network: bool,
}

impl Default for ResolveOptions {
    fn default() -> Self {
        let offline = std::env::var_os("BAKU_OFFLINE").is_some_and(|v| v == "1" || v == "true");
        Self {
            extra_search_dirs: Vec::new(),
            use_default_search_dirs: true,
            extra_sources: Vec::new(),
            config_path: Some(ExtSourcesConfig::default_path()),
            fetch_cache: ba_protocol::platform::runtime_dir().join("farm-ext-fetch"),
            allow_network: !offline,
        }
    }
}

/// One remote URL candidate for a required extension, resolved on a worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteExtCandidate {
    pub url: String,
    pub is_git: bool,
    pub target_hint: Option<String>,
    pub version: String,
    pub commit: String,
    pub expected_sha256: Option<Hash>,
    pub expected_blake3: Option<Hash>,
}

/// Deferred worker-side fetch plan for one extension on one target triple.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteExtSpec {
    pub id: String,
    pub target: String,
    pub candidates: Vec<RemoteExtCandidate>,
}

/// Extensions to ship locally and/or fetch on a worker for one target.
#[derive(Clone, Debug, Default)]
pub struct ResolvedTargetExts {
    pub local_bundles: Vec<Arc<PackedBundle>>,
    pub remote_specs: Vec<RemoteExtSpec>,
}

/// Encode a deferred remote extension spec as canonical postcard bytes.
pub fn encode_remote_ext_spec(spec: &RemoteExtSpec) -> Result<Vec<u8>> {
    postcard::to_allocvec(spec).context("encode remote extension spec")
}

/// Decode and validate canonical deferred remote extension spec bytes.
pub fn decode_remote_ext_spec(bytes: &[u8]) -> Result<RemoteExtSpec> {
    let spec: RemoteExtSpec =
        postcard::from_bytes(bytes).context("decode remote extension spec")?;
    ensure!(!spec.id.is_empty(), "remote extension spec has empty id");
    ensure!(!spec.target.is_empty(), "remote extension spec has empty target");
    ensure!(
        !spec.candidates.is_empty(),
        "remote extension spec has no candidates"
    );
    ensure!(
        encode_remote_ext_spec(&spec)?.as_slice() == bytes,
        "remote extension spec is not canonical"
    );
    for candidate in &spec.candidates {
        validate_ext_url_syntax(&candidate.url)
            .with_context(|| format!("validating remote extension URL {}", candidate.url))?;
    }
    Ok(spec)
}

/// Stable BLAKE3 identity of a canonical deferred remote extension spec.
pub fn canonical_remote_ext_key(spec: &RemoteExtSpec) -> Hash {
    let bytes = encode_remote_ext_spec(spec).expect("remote extension spec encoding is infallible");
    *blake3::hash(&bytes).as_bytes()
}

fn discover_local_manifests(opts: &ResolveOptions) -> Vec<NativeExtManifest> {
    if opts.use_default_search_dirs {
        let cwd = std::env::current_dir().ok();
        return discover_manifests(&opts.extra_search_dirs, cwd.as_deref()).0;
    }
    let mut found = Vec::new();
    let mut seen = BTreeSet::new();
    for dir in &opts.extra_search_dirs {
        if !dir.is_dir() {
            continue;
        }
        let direct = dir.join("extension.toml");
        if direct.is_file() {
            if let Ok(m) = parse_manifest_toml(&direct)
                && seen.insert(m.id.clone())
            {
                found.push(m);
            }
            continue;
        }
        let Ok(rd) = fs::read_dir(dir) else { continue };
        let mut children: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
        children.sort();
        for child in children {
            let sub = child.join("extension.toml");
            if sub.is_file()
                && let Ok(m) = parse_manifest_toml(&sub)
                && seen.insert(m.id.clone())
            {
                found.push(m);
            }
        }
    }
    found
}

/// Convenience fail-fast preflight using default search dirs and `farm-extensions.toml`.
pub fn preflight_targets(
    required: &[ExtRequirement],
    sources: &[ExtSource],
    targets: &[ExtCaps],
) -> std::result::Result<(), MissingExtensionsError> {
    let opts = ResolveOptions {
        extra_sources: sources.to_vec(),
        ..ResolveOptions::default()
    };
    resolve_plan_for_targets(required, targets, &opts).map(|_| ())
}

/// Resolve every required extension for every worker in `targets` using the
/// 5-step automatic resolution chain:
/// 1. Already installed on the worker with the exact matching `(id, blake3)`
///    `BAEXTB01` content digest (or when Home/session has no authoritative
///    source for `id`) → use directly (nothing shipped). Never skips solely on
///    `id` or `(id, version)` when Home/session holds a different build.
/// 2. Matching-target binary installed locally on Home → pack `BAEXTB01` binary.
/// 3. Configured `--ext-source` / `ba farm ext` (`farm-extensions.toml`) or
///    local Blood source on Home → pack matching binary, or Blood source when
///    the worker has `blood`.
/// 4. Publicly available source/release from `.blend` provenance / `extension.toml`
///    (`releases`, `source`, `repository` GitHub release URLs / `git clone`) or
///    `$BAKU_EXT_REGISTRY_URL` → fetch, cache, and pack.
/// 5. Otherwise fail fast with [`MissingExtensionsError`] naming exact ID(s),
///    target triple(s), every attempted step, and exact CLI remediation.
pub fn resolve_for_targets(
    required: &[ExtRequirement],
    targets: &[ExtCaps],
    opts: &ResolveOptions,
) -> std::result::Result<Vec<Vec<Arc<PackedBundle>>>, MissingExtensionsError> {
    let mut per_worker: Vec<Vec<Arc<PackedBundle>>> = vec![Vec::new(); targets.len()];
    if required.is_empty() || targets.is_empty() {
        return Ok(per_worker);
    }

    let local_manifests = discover_local_manifests(opts);
    let mut configured = Vec::new();
    if let Some(cfg_path) = &opts.config_path
        && let Ok(cfg) = ExtSourcesConfig::load_from(cfg_path)
    {
        configured.extend(cfg.sources);
    }

    // Memoize resolved bundles by (id, target, has_blood) so a 32-worker fleet
    // packs/fetches each bundle once, and memoize streaming local digests by
    // (id, target) so matching workers avoid buffering whole bundles in RAM.
    let mut memo: BTreeMap<(String, String, bool), Arc<PackedBundle>> = BTreeMap::new();
    let mut digest_memo: BTreeMap<(String, String), Option<Hash>> = BTreeMap::new();
    let mut missing: Vec<MissingExt> = Vec::new();
    let host_target = host_target_triple();

    for req in required {
        let mut failed_targets = BTreeSet::new();
        let mut failed_tried = Vec::new();
        let local_manifest = local_manifests.iter().find(|m| m.id == req.id);
        let has_authoritative = local_manifest.is_some()
            || opts.extra_sources.iter().any(|s| s.id == req.id)
            || configured.iter().any(|s| s.id == req.id);

        for (wi, caps) in targets.iter().enumerate() {
            let worker_installed = caps.installed.iter().find(|e| e.id == req.id);
            // Step 1a: worker-only preinstalled extension (no session/Home source to compare).
            if !has_authoritative && worker_installed.is_some() {
                continue;
            }
            let target = if caps.target.trim().is_empty() {
                "unknown"
            } else {
                caps.target.trim()
            };
            // Step 1b: streaming `(id, blake3)` check against the winning local
            // directory before allocating/packing the full `BAEXTB01` bundle.
            if worker_installed.is_some() && target != "unknown" {
                let dkey = (req.id.clone(), target.to_owned());
                let expected = *digest_memo.entry(dkey).or_insert_with(|| {
                    authoritative_local_binary_digest(
                        &req.id,
                        target,
                        &host_target,
                        local_manifest,
                        &configured,
                        opts,
                    )
                });
                if let Some(digest) = expected
                    && caps.has_extension_digest(&req.id, &digest)
                {
                    continue;
                }
            }
            let key = (req.id.clone(), target.to_owned(), caps.has_blood);
            if let Some(bundle) = memo.get(&key) {
                if bundle.kind == ExtBundleKind::Binary
                    && caps.has_extension_digest(&req.id, &bundle.blake3)
                {
                    continue;
                }
                per_worker[wi].push(bundle.clone());
                continue;
            }
            let mut tried = Vec::new();
            if let Some(inst) = worker_installed {
                tried.push(format!(
                    "worker ({target}): installed v{} (blake3 {}) does not match or could not be verified against Home/session build",
                    inst.version,
                    &hex::encode(inst.blake3)[..12]
                ));
            } else {
                tried.push(format!("worker ({target}): not installed"));
            }
            if target == "unknown" {
                tried.push("worker did not advertise a target triple".to_owned());
                failed_targets.insert(target.to_owned());
                for t in tried {
                    if !failed_tried.contains(&t) {
                        failed_tried.push(t);
                    }
                }
                continue;
            }

            let resolved = resolve_one(
                req,
                target,
                caps.has_blood,
                local_manifest,
                &configured,
                opts,
                &mut tried,
            );
            match resolved {
                Some(bundle) => {
                    let bundle = Arc::new(bundle);
                    let already_exact = bundle.kind == ExtBundleKind::Binary
                        && caps.has_extension_digest(&req.id, &bundle.blake3);
                    memo.insert(key, bundle.clone());
                    if !already_exact {
                        per_worker[wi].push(bundle);
                    }
                }
                None => {
                    failed_targets.insert(target.to_owned());
                    for t in tried {
                        if !failed_tried.contains(&t) {
                            failed_tried.push(t);
                        }
                    }
                }
            }
        }

        if !failed_targets.is_empty() {
            missing.push(MissingExt {
                id: req.id.clone(),
                targets: failed_targets.into_iter().collect(),
                tried: failed_tried,
            });
        }
    }

    if !missing.is_empty() {
        return Err(MissingExtensionsError { missing });
    }
    Ok(per_worker)
}

#[derive(Clone)]
enum ResolvedExt {
    Local(Arc<PackedBundle>),
    Remote(RemoteExtSpec),
}

/// Resolve every required extension for every worker into local bundles to
/// ship plus deferred remote specs fetched by workers. Performs zero network
/// HTTP/git I/O on Home.
pub fn resolve_plan_for_targets(
    required: &[ExtRequirement],
    targets: &[ExtCaps],
    opts: &ResolveOptions,
) -> std::result::Result<Vec<ResolvedTargetExts>, MissingExtensionsError> {
    let mut per_worker: Vec<ResolvedTargetExts> = (0..targets.len())
        .map(|_| ResolvedTargetExts::default())
        .collect();
    if required.is_empty() || targets.is_empty() {
        return Ok(per_worker);
    }

    let local_manifests = discover_local_manifests(opts);
    let mut configured = Vec::new();
    if let Some(cfg_path) = &opts.config_path
        && let Ok(cfg) = ExtSourcesConfig::load_from(cfg_path)
    {
        configured.extend(cfg.sources);
    }

    let mut memo: BTreeMap<(String, String, bool), ResolvedExt> = BTreeMap::new();
    let mut digest_memo: BTreeMap<(String, String), Option<Hash>> = BTreeMap::new();
    let mut missing: Vec<MissingExt> = Vec::new();
    let host_target = host_target_triple();

    for req in required {
        let mut failed_targets = BTreeSet::new();
        let mut failed_tried = Vec::new();
        let local_manifest = local_manifests.iter().find(|m| m.id == req.id);
        let has_authoritative = local_manifest.is_some()
            || opts.extra_sources.iter().any(|s| s.id == req.id)
            || configured.iter().any(|s| s.id == req.id);

        for (wi, caps) in targets.iter().enumerate() {
            let worker_installed = caps.installed.iter().find(|e| e.id == req.id);
            // Step 1a: worker-only preinstalled extension (no session/Home source to compare).
            if !has_authoritative && worker_installed.is_some() {
                continue;
            }
            let target = if caps.target.trim().is_empty() {
                "unknown"
            } else {
                caps.target.trim()
            };
            // Step 1b: streaming `(id, blake3)` check against the winning local
            // directory before allocating/packing the full `BAEXTB01` bundle.
            if worker_installed.is_some() && target != "unknown" {
                let dkey = (req.id.clone(), target.to_owned());
                let expected = *digest_memo.entry(dkey).or_insert_with(|| {
                    authoritative_local_binary_digest(
                        &req.id,
                        target,
                        &host_target,
                        local_manifest,
                        &configured,
                        opts,
                    )
                });
                if let Some(digest) = expected
                    && caps.has_extension_digest(&req.id, &digest)
                {
                    continue;
                }
            }
            let key = (req.id.clone(), target.to_owned(), caps.has_blood);
            if let Some(resolved) = memo.get(&key) {
                match resolved {
                    ResolvedExt::Local(bundle) => {
                        if bundle.kind == ExtBundleKind::Binary
                            && caps.has_extension_digest(&req.id, &bundle.blake3)
                        {
                            continue;
                        }
                        per_worker[wi].local_bundles.push(bundle.clone());
                    }
                    ResolvedExt::Remote(spec) => {
                        per_worker[wi].remote_specs.push(spec.clone());
                    }
                }
                continue;
            }
            let mut tried = Vec::new();
            if let Some(inst) = worker_installed {
                tried.push(format!(
                    "worker ({target}): installed v{} (blake3 {}) does not match or could not be verified against Home/session build",
                    inst.version,
                    &hex::encode(inst.blake3)[..12]
                ));
            } else {
                tried.push(format!("worker ({target}): not installed"));
            }
            if target == "unknown" {
                tried.push("worker did not advertise a target triple".to_owned());
                failed_targets.insert(target.to_owned());
                for t in tried {
                    if !failed_tried.contains(&t) {
                        failed_tried.push(t);
                    }
                }
                continue;
            }

            let resolved = resolve_plan_one(
                req,
                target,
                caps.has_blood,
                local_manifest,
                &configured,
                opts,
                &mut tried,
            );
            match resolved {
                Some(ResolvedExt::Local(bundle)) => {
                    let already_exact = bundle.kind == ExtBundleKind::Binary
                        && caps.has_extension_digest(&req.id, &bundle.blake3);
                    memo.insert(key, ResolvedExt::Local(bundle.clone()));
                    if !already_exact {
                        per_worker[wi].local_bundles.push(bundle);
                    }
                }
                Some(ResolvedExt::Remote(spec)) => {
                    memo.insert(key, ResolvedExt::Remote(spec.clone()));
                    per_worker[wi].remote_specs.push(spec);
                }
                None => {
                    failed_targets.insert(target.to_owned());
                    for t in tried {
                        if !failed_tried.contains(&t) {
                            failed_tried.push(t);
                        }
                    }
                }
            }
        }

        if !failed_targets.is_empty() {
            missing.push(MissingExt {
                id: req.id.clone(),
                targets: failed_targets.into_iter().collect(),
                tried: failed_tried,
            });
        }
    }

    if !missing.is_empty() {
        return Err(MissingExtensionsError { missing });
    }
    Ok(per_worker)
}

enum PlanSourceOutcome {
    Local(PackedBundle),
    Remote(Vec<RemoteExtCandidate>),
    None,
    Fatal,
}

fn remote_candidate_from_url(
    raw_url: &str,
    force_git: bool,
    hint: Option<&str>,
    version: Option<&str>,
    commit: Option<&str>,
    base_expected: ExpectedDigest,
) -> Result<RemoteExtCandidate> {
    let (clean_url, digest) = validate_ext_url_syntax(raw_url)?;
    let expected = merge_expected(digest, base_expected, clean_url)?;
    Ok(RemoteExtCandidate {
        url: clean_url.to_owned(),
        is_git: force_git || clean_url.ends_with(".git"),
        target_hint: hint.map(str::to_owned),
        version: version.unwrap_or("").to_owned(),
        commit: commit.unwrap_or("").to_owned(),
        expected_sha256: expected.sha256,
        expected_blake3: expected.blake3,
    })
}

fn resolve_plan_sources(
    id: &str,
    sources: &[ExtSource],
    target: &str,
    has_blood: bool,
    opts: &ResolveOptions,
    tried: &mut Vec<String>,
) -> PlanSourceOutcome {
    let matching: Vec<&ExtSource> = sources.iter().filter(|s| s.id == id).collect();
    let ordered = matching
        .iter()
        .filter(|s| s.target.as_deref() == Some(target))
        .chain(matching.iter().filter(|s| s.target.is_none()))
        .chain(matching.iter().filter(|s| s.target.as_deref() == Some("source")));
    let mut candidates = Vec::new();
    for src in ordered {
        let hint = src.target.as_deref();
        match classify_source_spec(&src.source) {
            SourceKind::Local(path) => {
                if !candidates.is_empty() {
                    continue;
                }
                if let Some(bundle) =
                    try_local_path(id, Path::new(path), hint, target, has_blood, opts, tried)
                {
                    return PlanSourceOutcome::Local(bundle);
                }
            }
            SourceKind::Unsupported(scheme) => {
                tried.push(format!(
                    "source {}: unsupported extension URL scheme '{scheme}' (only http://, https://, and file:// are supported)",
                    src.source
                ));
                return PlanSourceOutcome::Fatal;
            }
            SourceKind::HttpUrl => {
                if !opts.allow_network {
                    tried.push(format!("url {}: skipped (offline mode)", src.source));
                    continue;
                }
                let candidate = match remote_candidate_from_url(
                    &src.source,
                    false,
                    hint,
                    None,
                    None,
                    ExpectedDigest::default(),
                ) {
                    Ok(candidate) => candidate,
                    Err(err) => {
                        tried.push(format!("url {}: {err}", src.source));
                        return PlanSourceOutcome::Fatal;
                    }
                };
                if hint == Some("source") && !has_blood {
                    tried.push(format!(
                        "url {}: Blood source requires `blood` compiler on worker ({target})",
                        src.source
                    ));
                    continue;
                }
                candidates.push(candidate);
            }
        }
    }
    if candidates.is_empty() {
        PlanSourceOutcome::None
    } else {
        PlanSourceOutcome::Remote(candidates)
    }
}

enum ProvSpecOutcome {
    Continue,
    Local(PackedBundle),
    Fatal,
}

#[allow(clippy::too_many_arguments)]
fn collect_prov_spec(
    id: &str,
    spec: &str,
    hint: Option<&str>,
    target: &str,
    has_blood: bool,
    version: Option<&str>,
    commit: Option<&str>,
    force_git: bool,
    base_expected: ExpectedDigest,
    opts: &ResolveOptions,
    tried: &mut Vec<String>,
    remote_candidates: &mut Vec<RemoteExtCandidate>,
) -> ProvSpecOutcome {
    match classify_source_spec(spec) {
        SourceKind::Local(path) => {
            if force_git {
                tried.push(format!(
                    "git {spec}: unsupported extension URL scheme (only http:// and https:// git repositories are supported)"
                ));
                return ProvSpecOutcome::Fatal;
            }
            if !remote_candidates.is_empty() {
                return ProvSpecOutcome::Continue;
            }
            match try_local_path(id, Path::new(path), hint, target, has_blood, opts, tried) {
                Some(bundle) => ProvSpecOutcome::Local(bundle),
                None => ProvSpecOutcome::Continue,
            }
        }
        SourceKind::Unsupported(scheme) => {
            if force_git {
                tried.push(format!(
                    "git {spec}: unsupported extension URL scheme '{scheme}' (only http:// and https:// git repositories are supported)"
                ));
            } else {
                tried.push(format!(
                    "source {spec}: unsupported extension URL scheme '{scheme}' (only http:// and https:// are supported)"
                ));
            }
            ProvSpecOutcome::Fatal
        }
        SourceKind::HttpUrl => {
            if !opts.allow_network {
                let what = if force_git { "git" } else { "url" };
                tried.push(format!("{what} {spec}: skipped (offline mode)"));
                return ProvSpecOutcome::Continue;
            }
            let candidate = match remote_candidate_from_url(
                spec,
                force_git,
                hint,
                version,
                commit,
                base_expected,
            ) {
                Ok(candidate) => candidate,
                Err(err) => {
                    tried.push(format!("url {spec}: {err}"));
                    return ProvSpecOutcome::Fatal;
                }
            };
            if hint == Some("source") && !has_blood {
                tried.push(format!(
                    "url {spec}: Blood source requires `blood` compiler on worker ({target})"
                ));
                return ProvSpecOutcome::Continue;
            }
            remote_candidates.push(candidate);
            ProvSpecOutcome::Continue
        }
    }
}

fn resolve_plan_one(
    req: &ExtRequirement,
    target: &str,
    has_blood: bool,
    local_manifest: Option<&NativeExtManifest>,
    configured: &[ExtSource],
    opts: &ResolveOptions,
    tried: &mut Vec<String>,
) -> Option<ResolvedExt> {
    let host_target = host_target_triple();

    match resolve_plan_sources(
        &req.id,
        &opts.extra_sources,
        target,
        has_blood,
        opts,
        tried,
    ) {
        PlanSourceOutcome::Local(bundle) => return Some(ResolvedExt::Local(Arc::new(bundle))),
        PlanSourceOutcome::Remote(candidates) => {
            return Some(ResolvedExt::Remote(RemoteExtSpec {
                id: req.id.clone(),
                target: target.to_owned(),
                candidates,
            }));
        }
        PlanSourceOutcome::Fatal => return None,
        PlanSourceOutcome::None => {}
    }

    if let Some(m) = local_manifest {
        let allow_generic = target == host_target;
        match pack_binary_dir(&m.root_dir, target, allow_generic) {
            Ok(b) => return Some(ResolvedExt::Local(Arc::new(b))),
            Err(e) => tried.push(format!(
                "home local extension {} (host {host_target}): {e}",
                m.root_dir.display()
            )),
        }
    } else {
        tried.push(format!("home local extensions: '{}' not found", req.id));
    }

    match resolve_plan_sources(&req.id, configured, target, has_blood, opts, tried) {
        PlanSourceOutcome::Local(bundle) => return Some(ResolvedExt::Local(Arc::new(bundle))),
        PlanSourceOutcome::Remote(candidates) => {
            return Some(ResolvedExt::Remote(RemoteExtSpec {
                id: req.id.clone(),
                target: target.to_owned(),
                candidates,
            }));
        }
        PlanSourceOutcome::Fatal => return None,
        PlanSourceOutcome::None => {}
    }

    if let Some(m) = local_manifest
        && blood_entry_for_dir(&m.root_dir, m).is_some()
    {
        if has_blood {
            match pack_source_dir(&m.root_dir) {
                Ok(b) => return Some(ResolvedExt::Local(Arc::new(b))),
                Err(e) => tried.push(format!(
                    "home local Blood source {}: {e}",
                    m.root_dir.display()
                )),
            }
        } else {
            tried.push(format!(
                "home local Blood source {}: worker ({target}) has no `blood` compiler installed",
                m.root_dir.display()
            ));
        }
    }

    let mut prov = req.provenance.clone().unwrap_or_else(|| ExtProvenance {
        id: req.id.clone(),
        ..Default::default()
    });
    if let Some(m) = local_manifest {
        if prov.version.is_empty() {
            prov.version.clone_from(&m.version);
        }
        if prov.source.is_empty() {
            prov.source = m
                .source
                .clone()
                .or_else(|| m.homepage.clone())
                .unwrap_or_default();
        }
        if prov.repository.is_empty() {
            prov.repository = m.repository.clone().unwrap_or_default();
        }
        if prov.commit.is_empty() {
            prov.commit = m.commit.clone().unwrap_or_default();
        }
        for (k, v) in &m.releases {
            prov.releases.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    let version_opt = (!prov.version.is_empty()).then_some(prov.version.as_str());
    let commit_opt = (!prov.commit.is_empty()).then_some(prov.commit.as_str());
    let base_expected = ExpectedDigest {
        sha256: None,
        blake3: prov.blake3,
    };
    let mut remote_candidates = Vec::new();

    if let Some(url) = prov.releases.get(target) {
        match collect_prov_spec(
            &req.id,
            url,
            Some(target),
            target,
            has_blood,
            version_opt,
            commit_opt,
            false,
            base_expected,
            opts,
            tried,
            &mut remote_candidates,
        ) {
            ProvSpecOutcome::Local(bundle) => return Some(ResolvedExt::Local(Arc::new(bundle))),
            ProvSpecOutcome::Fatal => return None,
            ProvSpecOutcome::Continue => {}
        }
    }
    if let Some(url) = prov.releases.get("source") {
        match collect_prov_spec(
            &req.id,
            url,
            Some("source"),
            target,
            has_blood,
            version_opt,
            commit_opt,
            false,
            base_expected,
            opts,
            tried,
            &mut remote_candidates,
        ) {
            ProvSpecOutcome::Local(bundle) => return Some(ResolvedExt::Local(Arc::new(bundle))),
            ProvSpecOutcome::Fatal => return None,
            ProvSpecOutcome::Continue => {}
        }
    }
    if !prov.source.is_empty() {
        let outcome = collect_prov_spec(
            &req.id,
            &prov.source,
            None,
            target,
            has_blood,
            version_opt,
            commit_opt,
            false,
            base_expected,
            opts,
            tried,
            &mut remote_candidates,
        );
        match outcome {
            ProvSpecOutcome::Local(bundle) => return Some(ResolvedExt::Local(Arc::new(bundle))),
            ProvSpecOutcome::Fatal => return None,
            ProvSpecOutcome::Continue => {}
        }
    }
    if !prov.repository.is_empty() {
        for candidate in github_release_candidates(&prov.repository, &req.id, version_opt, target) {
            match collect_prov_spec(
                &req.id,
                &candidate,
                Some(target),
                target,
                has_blood,
                version_opt,
                commit_opt,
                false,
                base_expected,
                opts,
                tried,
                &mut remote_candidates,
            ) {
                ProvSpecOutcome::Local(bundle) => return Some(ResolvedExt::Local(Arc::new(bundle))),
                ProvSpecOutcome::Fatal => return None,
                ProvSpecOutcome::Continue => {}
            }
        }
        let outcome = collect_prov_spec(
            &req.id,
            &prov.repository,
            None,
            target,
            has_blood,
            version_opt,
            commit_opt,
            true,
            base_expected,
            opts,
            tried,
            &mut remote_candidates,
        );
        match outcome {
            ProvSpecOutcome::Local(bundle) => return Some(ResolvedExt::Local(Arc::new(bundle))),
            ProvSpecOutcome::Fatal => return None,
            ProvSpecOutcome::Continue => {}
        }
    }
    if let Some(base) = std::env::var(ENV_EXT_REGISTRY_URL)
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_owned())
        .filter(|s| !s.is_empty())
    {
        let ver = version_opt.unwrap_or("latest");
        let candidates = [
            (
                format!("{base}/{}/{ver}/{target}.baext", req.id),
                Some(target),
            ),
            (
                format!("{base}/{}/{ver}/{target}.tar.gz", req.id),
                Some(target),
            ),
            (
                format!("{base}/{}/{ver}/{target}.tar.zst", req.id),
                Some(target),
            ),
            (format!("{base}/{}/{target}.baext", req.id), Some(target)),
            (
                format!("{base}/{}/{ver}/source.baext", req.id),
                Some("source"),
            ),
        ];
        for (url, hint) in candidates {
            match collect_prov_spec(
                &req.id,
                &url,
                hint,
                target,
                has_blood,
                version_opt,
                commit_opt,
                false,
                base_expected,
                opts,
                tried,
                &mut remote_candidates,
            ) {
                ProvSpecOutcome::Local(bundle) => return Some(ResolvedExt::Local(Arc::new(bundle))),
                ProvSpecOutcome::Fatal => return None,
                ProvSpecOutcome::Continue => {}
            }
        }
    }
    if !remote_candidates.is_empty() {
        return Some(ResolvedExt::Remote(RemoteExtSpec {
            id: req.id.clone(),
            target: target.to_owned(),
            candidates: remote_candidates,
        }));
    }
    None
}

/// Streaming fast-path returning the `BAEXTB01` digest of the highest-precedence
/// local directory source for `(id, target)` when unambiguous. Returns `None`
/// for URLs, archives, source-only overrides, or errors so callers fall through
/// to [`resolve_one`] and compare `PackedBundle::blake3`.
fn authoritative_local_binary_digest(
    id: &str,
    target: &str,
    host_target: &str,
    local_manifest: Option<&NativeExtManifest>,
    configured: &[ExtSource],
    opts: &ResolveOptions,
) -> Option<Hash> {
    let first_dir_digest = |sources: &[ExtSource]| -> Option<Option<Hash>> {
        let matching: Vec<&ExtSource> = sources.iter().filter(|s| s.id == id).collect();
        if matching.is_empty() {
            return None;
        }
        let first = matching
            .iter()
            .find(|s| s.target.as_deref() == Some(target))
            .or_else(|| matching.iter().find(|s| s.target.is_none()))
            .or_else(|| {
                matching
                    .iter()
                    .find(|s| s.target.as_deref() == Some("source"))
            })?;
        if first.target.as_deref() == Some("source") {
            return Some(None);
        }
        let path = Path::new(&first.source);
        let dir = if path.is_dir() {
            path
        } else if path.is_file()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("extension.toml"))
        {
            path.parent().unwrap_or(Path::new("."))
        } else {
            return Some(None);
        };
        let Some(root) = find_extension_root(dir, id) else {
            return Some(None);
        };
        let Ok(m) = parse_manifest_toml(&root.join("extension.toml")) else {
            return Some(None);
        };
        if m.id != id {
            return Some(None);
        }
        let allow_generic = first.target.as_deref() == Some(target) || target == host_target;
        Some(hash_binary_dir(&root, target, allow_generic).ok())
    };

    if let Some(res) = first_dir_digest(&opts.extra_sources) {
        return res;
    }
    if let Some(m) = local_manifest {
        return hash_binary_dir(&m.root_dir, target, target == host_target).ok();
    }
    if let Some(res) = first_dir_digest(configured) {
        return res;
    }
    None
}

fn resolve_one(
    req: &ExtRequirement,
    target: &str,
    has_blood: bool,
    local_manifest: Option<&NativeExtManifest>,
    configured: &[ExtSource],
    opts: &ResolveOptions,
    tried: &mut Vec<String>,
) -> Option<PackedBundle> {
    let host_target = host_target_triple();

    let try_sources = |sources: &[ExtSource], tried: &mut Vec<String>| -> Option<PackedBundle> {
        let matching: Vec<&ExtSource> = sources.iter().filter(|s| s.id == req.id).collect();
        let ordered = matching
            .iter()
            .filter(|s| s.target.as_deref() == Some(target))
            .chain(matching.iter().filter(|s| s.target.is_none()))
            .chain(
                matching
                    .iter()
                    .filter(|s| s.target.as_deref() == Some("source")),
            );
        for src in ordered {
            if let Some(b) = try_source_spec(
                &req.id,
                &src.source,
                src.target.as_deref(),
                target,
                has_blood,
                None,
                None,
                None,
                opts,
                tried,
            ) {
                return Some(b);
            }
        }
        None
    };

    // Step 2a: per-run `--ext-source` overrides and the calling session's
    // discovered extension directories (e.g. from its own `BA_EXTENSIONS_DIR`)
    // take precedence over the broker's ambient default install.
    if let Some(b) = try_sources(&opts.extra_sources, tried) {
        return Some(b);
    }

    // Step 2b: matching-target binary installed locally on Home.
    if let Some(m) = local_manifest {
        let allow_generic = target == host_target;
        match pack_binary_dir(&m.root_dir, target, allow_generic) {
            Ok(b) => return Some(b),
            Err(e) => tried.push(format!(
                "home local extension {} (host {host_target}): {e}",
                m.root_dir.display()
            )),
        }
    } else {
        tried.push(format!("home local extensions: '{}' not found", req.id));
    }

    // Step 3a: configured `ba farm ext` (`farm-extensions.toml`) sources.
    if let Some(b) = try_sources(configured, tried) {
        return Some(b);
    }

    // Step 3b: local Blood source installed on Home (cross-platform build on worker).
    if let Some(m) = local_manifest
        && blood_entry_for_dir(&m.root_dir, m).is_some()
    {
        if has_blood {
            match pack_source_dir(&m.root_dir) {
                Ok(b) => return Some(b),
                Err(e) => tried.push(format!(
                    "home local Blood source {}: {e}",
                    m.root_dir.display()
                )),
            }
        } else {
            tried.push(format!(
                "home local Blood source {}: worker ({target}) has no `blood` compiler installed",
                m.root_dir.display()
            ));
        }
    }

    // Step 4: publicly available source/release (from .blend provenance or local extension.toml).
    let mut prov = req.provenance.clone().unwrap_or_else(|| ExtProvenance {
        id: req.id.clone(),
        ..Default::default()
    });
    if let Some(m) = local_manifest {
        if prov.version.is_empty() {
            prov.version.clone_from(&m.version);
        }
        if prov.source.is_empty() {
            prov.source = m
                .source
                .clone()
                .or_else(|| m.homepage.clone())
                .unwrap_or_default();
        }
        if prov.repository.is_empty() {
            prov.repository = m.repository.clone().unwrap_or_default();
        }
        if prov.commit.is_empty() {
            prov.commit = m.commit.clone().unwrap_or_default();
        }
        for (k, v) in &m.releases {
            prov.releases.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    let version_opt = (!prov.version.is_empty()).then_some(prov.version.as_str());
    let commit_opt = (!prov.commit.is_empty()).then_some(prov.commit.as_str());

    if let Some(url) = prov.releases.get(target)
        && let Some(b) = try_source_spec(
            &req.id,
            url,
            Some(target),
            target,
            has_blood,
            version_opt,
            commit_opt,
            prov.blake3,
            opts,
            tried,
        )
    {
        return Some(b);
    }
    if let Some(url) = prov.releases.get("source")
        && let Some(b) = try_source_spec(
            &req.id,
            url,
            Some("source"),
            target,
            has_blood,
            version_opt,
            commit_opt,
            prov.blake3,
            opts,
            tried,
        )
    {
        return Some(b);
    }
    if !prov.source.is_empty()
        && let Some(b) = try_source_spec(
            &req.id,
            &prov.source,
            None,
            target,
            has_blood,
            version_opt,
            commit_opt,
            prov.blake3,
            opts,
            tried,
        )
    {
        return Some(b);
    }
    if !prov.repository.is_empty() {
        for candidate in github_release_candidates(&prov.repository, &req.id, version_opt, target) {
            if let Some(b) = try_source_spec(
                &req.id,
                &candidate,
                Some(target),
                target,
                has_blood,
                version_opt,
                commit_opt,
                prov.blake3,
                opts,
                tried,
            ) {
                return Some(b);
            }
        }
        if let Some(b) = try_git_source(
            &req.id,
            &prov.repository,
            target,
            has_blood,
            env_allow_loopback(),
            version_opt,
            commit_opt,
            opts,
            tried,
        ) {
            if let Some(expected) = prov.blake3
                && b.blake3 != expected
            {
                tried.push(format!(
                    "git {}: blake3 mismatch: expected {}, got {}",
                    prov.repository,
                    hex::encode(expected),
                    hex::encode(b.blake3)
                ));
            } else {
                return Some(b);
            }
        }
    }
    if let Some(base) = std::env::var(ENV_EXT_REGISTRY_URL)
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_owned())
        .filter(|s| !s.is_empty())
    {
        let ver = version_opt.unwrap_or("latest");
        let candidates = [
            (
                format!("{base}/{}/{ver}/{target}.baext", req.id),
                Some(target),
            ),
            (
                format!("{base}/{}/{ver}/{target}.tar.gz", req.id),
                Some(target),
            ),
            (
                format!("{base}/{}/{ver}/{target}.tar.zst", req.id),
                Some(target),
            ),
            (format!("{base}/{}/{target}.baext", req.id), Some(target)),
            (
                format!("{base}/{}/{ver}/source.baext", req.id),
                Some("source"),
            ),
        ];
        for (url, hint) in candidates {
            if let Some(b) = try_source_spec(
                &req.id,
                &url,
                hint,
                target,
                has_blood,
                version_opt,
                commit_opt,
                prov.blake3,
                opts,
                tried,
            ) {
                return Some(b);
            }
        }
    }

    None
}

fn github_release_candidates(
    repo: &str,
    id: &str,
    version: Option<&str>,
    target: &str,
) -> Vec<String> {
    let clean = repo.trim().trim_end_matches('/').trim_end_matches(".git");
    if !clean.starts_with("https://github.com/") && !clean.starts_with("http://github.com/") {
        return Vec::new();
    }
    let repo_name = clean.rsplit('/').next().unwrap_or(id);
    let mut tags = Vec::new();
    if let Some(v) = version {
        let bare = v.strip_prefix('v').unwrap_or(v);
        tags.push(format!("download/v{bare}"));
        tags.push(format!("download/{bare}"));
    } else {
        tags.push("latest/download".to_owned());
    }
    let mut names = vec![id];
    if repo_name != id {
        names.push(repo_name);
    }
    let mut urls = Vec::new();
    for tag in &tags {
        for name in &names {
            urls.push(format!("{clean}/releases/{tag}/{name}-{target}.baext"));
            urls.push(format!("{clean}/releases/{tag}/{name}-{target}.tar.gz"));
            urls.push(format!("{clean}/releases/{tag}/{name}-{target}.tar.zst"));
        }
    }
    urls
}

#[allow(clippy::too_many_arguments)]
fn try_source_spec(
    id: &str,
    spec: &str,
    hint: Option<&str>,
    target: &str,
    has_blood: bool,
    version: Option<&str>,
    commit: Option<&str>,
    expected_blake3: Option<Hash>,
    opts: &ResolveOptions,
    tried: &mut Vec<String>,
) -> Option<PackedBundle> {
    match classify_source_spec(spec) {
        SourceKind::Local(path) => {
            try_local_path(id, Path::new(path), hint, target, has_blood, opts, tried)
        }
        SourceKind::Unsupported(scheme) => {
            tried.push(format!(
                "source {spec}: unsupported extension URL scheme '{scheme}' (only http://, https://, and file:// are supported)"
            ));
            None
        }
        SourceKind::HttpUrl => {
            if !opts.allow_network {
                tried.push(format!("url {spec}: skipped (offline mode)"));
                return None;
            }
            if spec.ends_with(".git") {
                let bundle = try_git_source(
                    id,
                    spec,
                    target,
                    has_blood,
                    env_allow_loopback(),
                    version,
                    commit,
                    opts,
                    tried,
                )?;
                if let Some(expected) = expected_blake3
                    && bundle.blake3 != expected
                {
                    tried.push(format!(
                        "url {spec}: blake3 digest mismatch: expected {}, got {}",
                        hex::encode(expected),
                        hex::encode(bundle.blake3)
                    ));
                    return None;
                }
                return Some(bundle);
            }
            match fetch_url_cached_verified(
                spec,
                ExpectedDigest {
                    sha256: None,
                    blake3: expected_blake3,
                },
                &opts.fetch_cache,
                env_allow_loopback(),
                true,
            ) {
                Ok(path) => try_local_path(id, &path, hint, target, has_blood, opts, tried),
                Err(e) => {
                    tried.push(format!("url {spec}: {e}"));
                    None
                }
            }
        }
    }
}

fn try_local_path(
    id: &str,
    path: &Path,
    hint: Option<&str>,
    target: &str,
    has_blood: bool,
    opts: &ResolveOptions,
    tried: &mut Vec<String>,
) -> Option<PackedBundle> {
    if !path.exists() {
        tried.push(format!("source {}: path does not exist", path.display()));
        return None;
    }
    if path.is_file() {
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("extension.toml"))
        {
            let dir = path.parent().unwrap_or(Path::new("."));
            return try_extension_dir(id, dir, hint, target, has_blood, tried);
        }
        // Check for a raw BAEXTB01 bundle first.
        if let Ok(bytes) = fs::read(path)
            && bytes.starts_with(BUNDLE_MAGIC)
        {
            match parse_bundle(bytes) {
                Ok(b) => {
                    if b.id != id {
                        tried.push(format!(
                            "bundle {}: contains '{}', expected '{id}'",
                            path.display(),
                            b.id
                        ));
                        return None;
                    }
                    match b.kind {
                        ExtBundleKind::Binary if b.target == target => return Some(b),
                        ExtBundleKind::Binary if has_blood && b.has_blood_source() => {
                            return Some(b);
                        }
                        ExtBundleKind::Binary => {
                            tried.push(format!(
                                "bundle {}: built for '{}', need '{target}'{}",
                                path.display(),
                                b.target,
                                if b.has_blood_source() {
                                    " (bundled Blood source requires `blood` compiler on worker)"
                                } else {
                                    ""
                                }
                            ));
                            return None;
                        }
                        ExtBundleKind::Source if has_blood => return Some(b),
                        ExtBundleKind::Source => {
                            tried.push(format!(
                                "bundle {}: Blood source requires `blood` compiler on worker ({target})",
                                path.display()
                            ));
                            return None;
                        }
                    }
                }
                Err(e) => {
                    tried.push(format!("bundle {}: {e}", path.display()));
                    return None;
                }
            }
        }
        // Otherwise try unpacking as a .tar.gz / .tgz / .tar archive.
        match extract_tar_cached(path, &opts.fetch_cache) {
            Ok(dir) => return try_extension_dir(id, &dir, hint, target, has_blood, tried),
            Err(e) => {
                tried.push(format!("archive {}: {e}", path.display()));
                return None;
            }
        }
    }
    try_extension_dir(id, path, hint, target, has_blood, tried)
}

fn find_extension_root(dir: &Path, id: &str) -> Option<PathBuf> {
    if dir.join("extension.toml").is_file() {
        return Some(dir.to_path_buf());
    }
    let rd = fs::read_dir(dir).ok()?;
    let mut children: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir())
        .collect();
    children.sort();
    for child in &children {
        let m = child.join("extension.toml");
        if m.is_file() && parse_manifest_toml(&m).is_ok_and(|pm| pm.id == id) {
            return Some(child.clone());
        }
    }
    if children.len() == 1 && children[0].join("extension.toml").is_file() {
        return Some(children[0].clone());
    }
    None
}

fn try_extension_dir(
    id: &str,
    dir: &Path,
    hint: Option<&str>,
    target: &str,
    has_blood: bool,
    tried: &mut Vec<String>,
) -> Option<PackedBundle> {
    let Some(root) = find_extension_root(dir, id) else {
        tried.push(format!("dir {}: no extension.toml found", dir.display()));
        return None;
    };
    let manifest = match parse_manifest_toml(&root.join("extension.toml")) {
        Ok(m) => m,
        Err(e) => {
            tried.push(format!("dir {}: {e}", root.display()));
            return None;
        }
    };
    if manifest.id != id {
        tried.push(format!(
            "dir {}: extension.toml declares '{}', expected '{id}'",
            root.display(),
            manifest.id
        ));
        return None;
    }
    let force_source = hint == Some("source");
    if !force_source {
        // When the user explicitly tagged this source for `target` (or the target
        // OS has a distinct DLL extension from the host, e.g. `.so` vs `.dylib`),
        // allow generic `lib/` / root library lookup.
        let distinct_ext = target_dll_affixes(target) != target_dll_affixes(&host_target_triple());
        let allow_generic = hint == Some(target) || target == host_target_triple() || distinct_ext;
        match pack_binary_dir(&root, target, allow_generic) {
            Ok(b) => return Some(b),
            Err(e) => {
                if hint == Some(target) {
                    tried.push(format!("dir {} (target {target}): {e}", root.display()));
                    return None;
                }
                tried.push(format!("dir {} (binary for {target}): {e}", root.display()));
            }
        }
    }
    if blood_entry_for_dir(&root, &manifest).is_some() {
        if has_blood {
            match pack_source_dir(&root) {
                Ok(b) => return Some(b),
                Err(e) => tried.push(format!("dir {} (Blood source): {e}", root.display())),
            }
        } else {
            tried.push(format!(
                "dir {}: Blood source requires `blood` compiler on worker ({target})",
                root.display()
            ));
        }
    } else if force_source {
        tried.push(format!(
            "dir {}: tagged as source, but no Blood entry point found",
            root.display()
        ));
    }
    None
}

#[derive(Debug)]
enum FetchError {
    Fatal(anyhow::Error),
    Retryable(anyhow::Error),
}

impl FetchError {
    fn fatal(err: anyhow::Error) -> Self {
        Self::Fatal(err)
    }

    fn retryable(err: anyhow::Error) -> Self {
        Self::Retryable(err)
    }

    fn is_fatal(&self) -> bool {
        matches!(self, Self::Fatal(_))
    }

    fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::Fatal(err) | Self::Retryable(err) => err,
        }
    }
}

impl std::fmt::Display for FetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fatal(err) | Self::Retryable(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for FetchError {}

fn create_unique_temp_file(
    cache_root: &Path,
    prefix: &str,
    suffix: &str,
) -> Result<(PathBuf, File)> {
    fs::create_dir_all(cache_root).with_context(|| format!("creating {}", cache_root.display()))?;
    loop {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = cache_root.join(format!("{prefix}-{}-{seq}{suffix}", std::process::id()));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).with_context(|| format!("creating {}", path.display())),
        }
    }
}

fn create_unique_temp_dir(cache_root: &Path, prefix: &str) -> Result<PathBuf> {
    fs::create_dir_all(cache_root).with_context(|| format!("creating {}", cache_root.display()))?;
    loop {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = cache_root.join(format!("{prefix}-{}-{seq}", std::process::id()));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).with_context(|| format!("creating {}", path.display())),
        }
    }
}

fn fetch_url_cached_verified(
    raw_url: &str,
    extra_expected: ExpectedDigest,
    cache_root: &Path,
    allow_loopback: bool,
    caller_is_home: bool,
) -> std::result::Result<PathBuf, FetchError> {
    let (clean_url, frag_expected) =
        parse_url_integrity(raw_url).map_err(FetchError::fatal)?;
    let expected =
        merge_expected(frag_expected, extra_expected, clean_url).map_err(FetchError::fatal)?;
    validate_ext_fetch_url(clean_url, allow_loopback).map_err(FetchError::fatal)?;

    let mut key_hasher = blake3::Hasher::new();
    key_hasher.update(clean_url.as_bytes());
    if let Some(digest) = expected.sha256 {
        key_hasher.update(&digest);
    }
    if let Some(digest) = expected.blake3 {
        key_hasher.update(&digest);
    }
    let key = hex::encode(key_hasher.finalize().as_bytes());
    let path_part = clean_url.split('?').next().unwrap_or(clean_url);
    let lower = path_part.to_ascii_lowercase();
    let suffix = if lower.ends_with(".baext") {
        ".baext"
    } else if lower.ends_with(".tar.zst") || lower.ends_with(".tzst") {
        ".tar.zst"
    } else if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        ".tar.gz"
    } else if lower.ends_with(".tar") {
        ".tar"
    } else {
        ".bin"
    };
    let dest = cache_root.join(format!("{key}{suffix}"));
    if dest.is_file() {
        if let Err(err) = verify_file_digest(&dest, expected, clean_url) {
            let _ = fs::remove_file(&dest);
            return Err(FetchError::fatal(err));
        }
        return Ok(dest);
    }

    let config = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .max_redirects(0)
        .http_status_as_error(false)
        .build();
    let agent: ureq::Agent = config.into();
    let mut current_url = clean_url.to_owned();
    let mut redirects = 0u32;
    loop {
        if caller_is_home {
            HOME_EXT_HTTP_FETCH_COUNT.fetch_add(1, Ordering::Relaxed);
        } else {
            WORKER_EXT_HTTP_FETCH_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        let mut resp = match agent.get(current_url.as_str()).call() {
            Ok(resp) => resp,
            Err(err) => {
                return Err(FetchError::retryable(anyhow::anyhow!(
                    "GET {current_url}: {err}"
                )));
            }
        };
        let status = resp.status().as_u16();
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            let Some(location) = resp
                .headers()
                .get("location")
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned)
            else {
                return Err(FetchError::fatal(anyhow::anyhow!(
                    "GET {current_url}: redirect ({status}) without Location header"
                )));
            };
            if redirects >= 10 {
                return Err(FetchError::fatal(anyhow::anyhow!(
                    "GET {current_url}: too many redirects (max 10)"
                )));
            }
            redirects += 1;
            let next_url = resolve_redirect_url(&current_url, &location)
                .with_context(|| format!("resolving redirect from {current_url}"))
                .map_err(FetchError::fatal)?;
            if is_https_url(&current_url) && is_plain_http_url(&next_url) {
                return Err(FetchError::fatal(anyhow::anyhow!(
                    "refusing extension redirect downgrade from https to http: {current_url} -> {next_url}"
                )));
            }
            validate_ext_fetch_url(&next_url, allow_loopback).map_err(FetchError::fatal)?;
            current_url = next_url;
            continue;
        }
        if !(200..300).contains(&status) {
            let err = anyhow::anyhow!("GET {current_url}: HTTP status {status}");
            return Err(if status == 404 || status == 410 {
                FetchError::retryable(err)
            } else {
                FetchError::fatal(err)
            });
        }
        let (tmp, mut out) = create_unique_temp_file(cache_root, &format!(".dl-{key}"), ".tmp")
            .map_err(FetchError::retryable)?;
        let copy_result = (|| -> Result<()> {
            let mut reader = resp.body_mut().as_reader();
            std::io::copy(&mut reader, &mut out)
                .with_context(|| format!("downloading {current_url}"))?;
            out.flush()
                .with_context(|| format!("flushing {current_url}"))?;
            out.sync_all()
                .with_context(|| format!("syncing {current_url}"))?;
            Ok(())
        })();
        drop(out);
        if let Err(err) = copy_result {
            let _ = fs::remove_file(&tmp);
            return Err(FetchError::retryable(err));
        }
        if let Err(err) = verify_file_digest(&tmp, expected, clean_url) {
            let _ = fs::remove_file(&tmp);
            return Err(FetchError::fatal(err));
        }
        if let Err(err) = fs::rename(&tmp, &dest) {
            let _ = fs::remove_file(&tmp);
            return Err(FetchError::retryable(anyhow::anyhow!(
                "caching {clean_url} to {}: {err}",
                dest.display()
            )));
        }
        return Ok(dest);
    }
}

enum ArchiveFormat {
    Tar,
    Gzip,
    Zstd,
}

fn extract_tar_cached(archive_path: &Path, cache_root: &Path) -> Result<PathBuf> {
    let (key, format) = {
        let mut file = fs::File::open(archive_path)?;
        let mut hasher = blake3::Hasher::new();
        let mut buf = [0u8; 64 * 1024];
        let mut magic = [0u8; 4];
        let mut magic_len = 0usize;
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            if magic_len < 4 {
                let take = (4 - magic_len).min(n);
                magic[magic_len..magic_len + take].copy_from_slice(&buf[..take]);
                magic_len += take;
            }
            hasher.update(&buf[..n]);
        }
        let format = if magic_len >= 2 && magic[0] == 0x1f && magic[1] == 0x8b {
            ArchiveFormat::Gzip
        } else if magic_len == 4 && magic == [0x28, 0xb5, 0x2f, 0xfd] {
            ArchiveFormat::Zstd
        } else {
            ArchiveFormat::Tar
        };
        (hex::encode(hasher.finalize().as_bytes()), format)
    };
    let dest = cache_root.join(format!("unpacked-{key}"));
    if dest.join(".ready").is_file() {
        return Ok(dest);
    }
    fs::create_dir_all(cache_root)?;
    let tmp = create_unique_temp_dir(cache_root, &format!(".unpack-{key}"))?;
    let res = (|| -> Result<()> {
        let reader = std::io::BufReader::with_capacity(64 * 1024, fs::File::open(archive_path)?);
        match format {
            ArchiveFormat::Gzip => {
                let dec = flate2::read::GzDecoder::new(reader);
                unpack_tar_strict(dec, &tmp)?;
            }
            ArchiveFormat::Zstd => {
                let dec = ruzstd::decoding::StreamingDecoder::new(reader).map_err(|e| {
                    anyhow::anyhow!(
                        "initializing zstd decoder for {}: {e}",
                        archive_path.display()
                    )
                })?;
                unpack_tar_strict(dec, &tmp)?;
            }
            ArchiveFormat::Tar => unpack_tar_strict(reader, &tmp)?,
        }
        fs::write(tmp.join(".ready"), b"1")?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = fs::remove_dir_all(&tmp);
        return Err(e.context(format!("extracting {}", archive_path.display())));
    }
    if fs::rename(&tmp, &dest).is_err() {
        let _ = fs::remove_dir_all(&tmp);
        ensure!(
            dest.join(".ready").is_file(),
            "failed to stage extracted archive"
        );
    }
    Ok(dest)
}

fn unpack_tar_strict<R: Read>(reader: R, dest: &Path) -> Result<()> {
    let mut archive = tar::Archive::new(reader);
    let mut seen = BTreeSet::new();
    for entry in archive.entries()? {
        let mut entry = entry?;
        let entry_type = entry.header().entry_type();
        if !matches!(
            entry_type,
            tar::EntryType::Regular | tar::EntryType::Directory
        ) {
            let raw = entry.path_bytes();
            let path = String::from_utf8_lossy(&raw);
            bail!(
                "tar entry '{path}' has forbidden entry type {entry_type:?} (only regular files and directories are allowed)"
            );
        }
        let is_dir = entry_type == tar::EntryType::Directory;
        let raw_bytes = entry.path_bytes().into_owned();
        let raw_path = match String::from_utf8(raw_bytes) {
            Ok(path) => path,
            Err(err) => bail!(
                "tar entry path is not valid UTF-8: '{}'",
                String::from_utf8_lossy(err.as_bytes())
            ),
        };
        if raw_path.starts_with('/') {
            bail!("absolute archive entry path '{raw_path}'");
        }
        let mut rel = raw_path.as_str();
        if is_dir {
            rel = rel.trim_end_matches('/');
        }
        if let Some(stripped) = rel.strip_prefix("./") {
            rel = stripped;
        }
        if rel.is_empty() || rel == "." {
            if is_dir {
                continue;
            }
            bail!("invalid archive entry path '{raw_path}'");
        }
        let rel_path = validate_rel_path(rel)
            .with_context(|| format!("invalid archive entry path '{raw_path}'"))?;
        if is_dir {
            fs::create_dir_all(dest.join(&rel_path))?;
            continue;
        }
        if !seen.insert(rel_path.clone()) {
            bail!("duplicate archive entry path '{raw_path}'");
        }
        let out_path = dest.join(&rel_path);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        #[cfg(unix)]
        let executable = entry
            .header()
            .mode()
            .map(|mode| mode & 0o111 != 0)
            .unwrap_or(false);
        let mut out = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&out_path)
            .with_context(|| format!("creating archive entry {}", out_path.display()))?;
        std::io::copy(&mut entry, &mut out)
            .with_context(|| format!("extracting archive entry {raw_path}"))?;
        out.flush()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perm = if executable { 0o755 } else { 0o644 };
            fs::set_permissions(&out_path, fs::Permissions::from_mode(perm))?;
        }
    }
    Ok(())
}

fn file_starts_with(path: &Path, magic: &[u8]) -> Result<bool> {
    let mut file =
        File::open(path).with_context(|| format!("opening downloaded extension {}", path.display()))?;
    let mut buf = vec![0u8; magic.len()];
    let mut read = 0usize;
    while read < magic.len() {
        let n = file.read(&mut buf[read..])?;
        if n == 0 {
            return Ok(false);
        }
        read += n;
    }
    Ok(buf.as_slice() == magic)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst).with_context(|| format!("creating {}", dst.display()))?;
    for entry in fs::read_dir(src).with_context(|| format!("reading {}", src.display()))? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            bail!(
                "unpacked extension archive contains unsupported symlink {}",
                entry.path().display()
            );
        }
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if file_type.is_dir() {
            copy_dir_recursive(&from, &to)?;
        } else if file_type.is_file() {
            fs::copy(&from, &to)
                .with_context(|| format!("copying {} to {}", from.display(), to.display()))?;
        } else {
            bail!(
                "unpacked extension archive contains unsupported entry {}",
                from.display()
            );
        }
    }
    Ok(())
}

fn install_bundle_and_pack(
    cache_root: &Path,
    id: &str,
    bundle: PackedBundle,
) -> Result<(PathBuf, Arc<PackedBundle>)> {
    let host_target = host_target_triple();
    let prebuilt_dir = cached_ext_dir(cache_root, id, &bundle.blake3);
    let dir = unpack_and_cache(cache_root, id, bundle.blake3, bundle.bytes.as_slice())
        .with_context(|| format!("installing extension '{id}' bundle"))?;
    if bundle.kind == ExtBundleKind::Binary && bundle.target == host_target && dir == prebuilt_dir
    {
        return Ok((dir, Arc::new(bundle)));
    }
    let compiled = pack_binary_dir(&dir, &host_target, true)
        .with_context(|| format!("repacking compiled extension '{id}' for '{host_target}'"))?;
    let installed = unpack_and_cache(cache_root, id, compiled.blake3, compiled.bytes.as_slice())
        .with_context(|| format!("installing compiled extension '{id}' bundle"))?;
    Ok((installed, Arc::new(compiled)))
}

/// Fetch, verify, and build one deferred remote extension spec on a worker pod.
pub fn fetch_and_build_remote_ext(
    spec: &RemoteExtSpec,
    cache_root: &Path,
    allow_loopback: bool,
) -> Result<(PathBuf, Arc<PackedBundle>)> {
    ensure!(!spec.id.is_empty(), "remote extension spec has empty id");
    ensure!(
        !spec.candidates.is_empty(),
        "remote extension '{}' has no candidates",
        spec.id
    );
    let fetch_cache = cache_root.join("ext-fetch");
    let host_target = host_target_triple();
    let mut last_error: Option<String> = None;

    for candidate in &spec.candidates {
        if candidate.is_git {
            validate_ext_fetch_url(&candidate.url, allow_loopback)
                .with_context(|| format!("validating git extension URL {}", candidate.url))?;
            ensure!(
                candidate.expected_sha256.is_none(),
                "extension '{}': sha256 pin is only supported for archive/bundle URLs, not git repositories ({})",
                spec.id,
                candidate.url
            );
            let opts = ResolveOptions {
                extra_search_dirs: Vec::new(),
                use_default_search_dirs: false,
                extra_sources: Vec::new(),
                config_path: None,
                fetch_cache: fetch_cache.clone(),
                allow_network: true,
            };
            let mut tried = Vec::new();
            let version = (!candidate.version.is_empty()).then_some(candidate.version.as_str());
            let commit = (!candidate.commit.is_empty()).then_some(candidate.commit.as_str());
            let has_blood = locate_blood_binary().is_some();
            let Some(bundle) = try_git_source(
                &spec.id,
                &candidate.url,
                &spec.target,
                has_blood,
                allow_loopback,
                version,
                commit,
                &opts,
                &mut tried,
            ) else {
                last_error = Some(format!(
                    "git {}: {}",
                    candidate.url,
                    tried.join("; ")
                ));
                continue;
            };
            if let Some(expected) = candidate.expected_blake3
                && bundle.blake3 != expected
            {
                bail!(
                    "extension '{}': git source {} blake3 digest mismatch: expected {}, got {}",
                    spec.id,
                    candidate.url,
                    hex::encode(expected),
                    hex::encode(bundle.blake3)
                );
            }
            return install_bundle_and_pack(cache_root, &spec.id, bundle);
        }

        let fetched = match fetch_url_cached_verified(
            &candidate.url,
            ExpectedDigest {
                sha256: candidate.expected_sha256,
                blake3: candidate.expected_blake3,
            },
            &fetch_cache,
            allow_loopback,
            false,
        ) {
            Ok(path) => path,
            Err(err) => {
                if err.is_fatal() {
                    return Err(err.into_anyhow());
                }
                last_error = Some(err.to_string());
                continue;
            }
        };

        if file_starts_with(&fetched, BUNDLE_MAGIC)? {
            let bytes = fs::read(&fetched)
                .with_context(|| format!("reading downloaded extension {}", fetched.display()))?;
            let bundle = parse_bundle(bytes)
                .with_context(|| format!("parsing extension bundle from {}", candidate.url))?;
            ensure!(
                bundle.id == spec.id,
                "extension '{}': bundle from {} declares id '{}'",
                spec.id,
                candidate.url,
                bundle.id
            );
            return install_bundle_and_pack(cache_root, &spec.id, bundle);
        }

        let unpacked = extract_tar_cached(&fetched, &fetch_cache)
            .with_context(|| format!("extracting extension archive from {}", candidate.url))?;
        let ext_root = find_extension_root(&unpacked, &spec.id).with_context(|| {
            format!(
                "extension '{}': no extension.toml for '{}' in archive from {}",
                spec.id, spec.id, candidate.url
            )
        })?;
        let manifest_path = ext_root.join("extension.toml");
        let manifest = parse_manifest_toml(&manifest_path)
            .with_context(|| format!("parsing {}", manifest_path.display()))?;
        ensure!(
            manifest.id == spec.id,
            "extension '{}': archive from {} declares extension.toml id '{}'",
            spec.id,
            candidate.url,
            manifest.id
        );
        ensure_supported_manifest_abi(&manifest)?;

        let work_dir = create_unique_temp_dir(cache_root, &format!(".ext-work-{}", safe_id_dir(&spec.id)))?;
        let built = (|| -> Result<(PathBuf, Arc<PackedBundle>)> {
            copy_dir_recursive(&ext_root, &work_dir)?;
            let mut prebuilt_note = None;
            let mut prebuilt = None;
            if candidate.target_hint.as_deref() != Some("source") {
                let lib = resolve_library_path_for_target(
                    &work_dir,
                    &manifest.library_name,
                    &host_target,
                    true,
                )
                .with_context(|| {
                    format!("locating extension library in archive from {}", candidate.url)
                })?;
                if let Some(lib) = lib {
                    match probe_shared_library(&lib) {
                        Ok(()) => {
                            prebuilt = Some(pack_binary_dir(&work_dir, &host_target, true)?);
                        }
                        Err(err) => {
                            prebuilt_note = Some(format!(
                                "library {} failed load probe: {err}",
                                lib.display()
                            ));
                        }
                    }
                }
            }
            let packed = match prebuilt {
                Some(packed) => packed,
                None => {
                    if blood_entry_for_dir(&work_dir, &manifest).is_some() {
                        remove_prebuilt_libraries(&work_dir, &manifest, &host_target);
                        let built_lib = compile_blood_source_in(&work_dir, Some(cache_root))?;
                        probe_shared_library(&built_lib).map_err(anyhow::Error::msg)?;
                        pack_binary_dir(&work_dir, &host_target, true)?
                    } else if let Some(note) = prebuilt_note {
                        bail!(
                            "extension '{}': archive from {} contains no matching loadable binary for '{host_target}' ({note}) and no Blood source to compile",
                            spec.id,
                            candidate.url
                        );
                    } else {
                        bail!(
                            "extension '{}': archive from {} contains no matching loadable binary for '{host_target}' and no Blood source to compile",
                            spec.id,
                            candidate.url
                        );
                    }
                }
            };
            let installed =
                unpack_and_cache(cache_root, &spec.id, packed.blake3, packed.bytes.as_slice())?;
            Ok((installed, Arc::new(packed)))
        })();
        let _ = fs::remove_dir_all(&work_dir);
        let (installed, packed) = built?;
        return Ok((installed, packed));
    }

    if let Some(err) = last_error {
        bail!(
            "failed to fetch extension '{}' from {} candidate(s): {err}",
            spec.id,
            spec.candidates.len()
        );
    }
    bail!(
        "failed to fetch extension '{}': no candidates succeeded",
        spec.id
    )
}

#[allow(clippy::too_many_arguments)]
fn try_git_source(
    id: &str,
    repo: &str,
    target: &str,
    has_blood: bool,
    allow_loopback: bool,
    version: Option<&str>,
    commit: Option<&str>,
    opts: &ResolveOptions,
    tried: &mut Vec<String>,
) -> Option<PackedBundle> {
    match classify_source_spec(repo) {
        SourceKind::HttpUrl => {
            if let Err(err) = validate_ext_fetch_url(repo, allow_loopback) {
                tried.push(format!("git {repo}: {err}"));
                return None;
            }
        }
        SourceKind::Local(_) => {
            tried.push(format!(
                "git {repo}: unsupported extension URL scheme (only http:// and https:// git repositories are supported)"
            ));
            return None;
        }
        SourceKind::Unsupported(scheme) => {
            tried.push(format!(
                "git {repo}: unsupported extension URL scheme '{scheme}' (only http:// and https:// git repositories are supported)"
            ));
            return None;
        }
    }
    if !opts.allow_network {
        tried.push(format!("git {repo}: skipped (offline mode)"));
        return None;
    }
    let key_input = format!(
        "{repo}\0{}\0{}",
        version.unwrap_or(""),
        commit.unwrap_or("")
    );
    let key = hex::encode(blake3::hash(key_input.as_bytes()).as_bytes());
    let dest = opts.fetch_cache.join(format!("git-{key}"));
    if !dest.join(".ready").is_file() {
        let _ = fs::create_dir_all(&opts.fetch_cache);
        let tmp = opts
            .fetch_cache
            .join(format!(".git-{key}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let mut cmd = Command::new("git");
        ba_protocol::platform::suppress_console_window(&mut cmd);
        cmd.env("GIT_TERMINAL_PROMPT", "0")
            .args(["clone", "--depth", "1"]);
        if commit.is_none()
            && let Some(v) = version
        {
            let tag = if v.starts_with('v') {
                v.to_owned()
            } else {
                format!("v{v}")
            };
            cmd.args(["--branch", &tag]);
        }
        cmd.arg(repo).arg(&tmp);
        let out = match cmd.output() {
            Ok(o) => o,
            Err(e) => {
                tried.push(format!("git clone {repo}: {e}"));
                return None;
            }
        };
        if !out.status.success() {
            let _ = fs::remove_dir_all(&tmp);
            tried.push(format!(
                "git clone {repo}: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
            return None;
        }
        if let Some(rev) = commit {
            let mut fetch_cmd = Command::new("git");
            ba_protocol::platform::suppress_console_window(&mut fetch_cmd);
            let fetch = fetch_cmd
                .env("GIT_TERMINAL_PROMPT", "0")
                .current_dir(&tmp)
                .args(["fetch", "--depth", "1", "origin", rev])
                .output();
            let checkout = fetch.ok().filter(|o| o.status.success()).and_then(|_| {
                let mut checkout_cmd = Command::new("git");
                ba_protocol::platform::suppress_console_window(&mut checkout_cmd);
                checkout_cmd
                    .current_dir(&tmp)
                    .args(["checkout", "FETCH_HEAD"])
                    .output()
                    .ok()
            });
            if !checkout.is_some_and(|o| o.status.success()) {
                let _ = fs::remove_dir_all(&tmp);
                tried.push(format!("git checkout {repo}@{rev}: failed"));
                return None;
            }
        }
        let _ = fs::write(tmp.join(".ready"), b"1");
        if fs::rename(&tmp, &dest).is_err() {
            let _ = fs::remove_dir_all(&tmp);
            if !dest.join(".ready").is_file() {
                tried.push(format!("git {repo}: failed to cache checkout"));
                return None;
            }
        }
    }
    try_extension_dir(id, &dest, None, target, has_blood, tried)
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, tail) = self
            .0
            .split_at_checked(n)
            .context("unexpected end of binary extension bundle")?;
        self.0 = tail;
        Ok(head)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn str(&mut self) -> Result<String> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        Ok(std::str::from_utf8(bytes)?.to_owned())
    }
}
