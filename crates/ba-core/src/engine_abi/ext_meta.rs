//! Generic farm extension metadata, capability advertisement, `.blend`
//! provenance (`BAEXTM01`), and TOML-backed extension source configuration.
//!
//! Zero JSON: wire and `.blend` encodings are packed, versioned, little-endian
//! binary; user-edited extension sources live in `farm-extensions.toml`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Magic prefix for packed `.blend` `Scene` IDProperty extension provenance.
pub const PROVENANCE_MAGIC: &[u8; 8] = b"BAEXTM01";
const PROVENANCE_VERSION: u32 = 1;

/// Wire version for packed [`ExtCaps`].
const EXT_CAPS_VERSION: u8 = 1;

/// Environment variable overriding the path to `farm-extensions.toml`.
pub const ENV_FARM_EXT_CONFIG: &str = "BAKU_FARM_EXT_CONFIG";

/// Canonical short target triple for this host (e.g. `linux-x86_64`,
/// `macos-aarch64`, `windows-x86_64`).
pub fn host_target_triple() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

/// Whether a `blood` compiler binary is available on this host.
pub fn is_blood_available() -> bool {
    find_blood_binary().is_some()
}

/// Locate the `blood` compiler executable via `$BLOOD` or `$PATH`.
pub fn find_blood_binary() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("BLOOD").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(explicit);
        if is_executable_file(&p) {
            return Some(p);
        }
        return None;
    }
    let name = if cfg!(windows) { "blood.exe" } else { "blood" };
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let cand = dir.join(name);
        if is_executable_file(&cand) {
            return Some(cand);
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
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
}

/// One native v2 extension installed on a worker host.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledExt {
    pub id: String,
    pub version: String,
    pub blake3: [u8; 32],
}

/// Extension & platform capabilities advertised by a farm worker.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtCaps {
    /// Short target triple, e.g. `linux-x86_64`, `macos-aarch64`, `windows-x86_64`.
    pub target: String,
    /// Whether the `blood` compiler is available to build source extensions.
    pub has_blood: bool,
    /// Installed native v2 extensions on the worker host.
    pub installed: Vec<InstalledExt>,
}

impl ExtCaps {
    /// Encode as packed little-endian binary (zero JSON).
    pub fn encode_le(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(EXT_CAPS_VERSION);
        out.push(u8::from(self.has_blood));
        put_str(&mut out, &self.target);
        out.extend_from_slice(&(self.installed.len() as u32).to_le_bytes());
        for ext in &self.installed {
            put_str(&mut out, &ext.id);
            put_str(&mut out, &ext.version);
            out.extend_from_slice(&ext.blake3);
        }
        out
    }

    /// Decode from packed little-endian binary produced by [`Self::encode_le`].
    pub fn decode_le(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader(bytes);
        let version = r.u8()?;
        if version != EXT_CAPS_VERSION {
            return Err(format!("unsupported ExtCaps version {version}"));
        }
        let has_blood = match r.u8()? {
            0 => false,
            1 => true,
            v => return Err(format!("invalid ExtCaps has_blood flag {v}")),
        };
        let target = r.str()?;
        let count = r.u32()? as usize;
        // Each InstalledExt needs at least 4 + 4 + 32 = 40 bytes.
        if count > r.0.len() / 40 {
            return Err("truncated ExtCaps installed list".to_owned());
        }
        let mut installed = Vec::with_capacity(count);
        for _ in 0..count {
            let id = r.str()?;
            let version = r.str()?;
            let blake3: [u8; 32] = r.take(32)?.try_into().unwrap();
            installed.push(InstalledExt {
                id,
                version,
                blake3,
            });
        }
        if !r.0.is_empty() {
            return Err("trailing bytes in ExtCaps".to_owned());
        }
        Ok(Self {
            target,
            has_blood,
            installed,
        })
    }

    /// Whether `id` is already installed on this worker (regardless of content digest).
    pub fn has_extension(&self, id: &str) -> bool {
        self.installed.iter().any(|e| e.id == id)
    }

    /// Whether `id` is already installed on this worker with the exact
    /// matching `BAEXTB01` content BLAKE3 digest.
    pub fn has_extension_digest(&self, id: &str, blake3: &[u8; 32]) -> bool {
        self.installed
            .iter()
            .any(|e| e.id == id && e.blake3 == *blake3)
    }
}

/// Self-describing provenance of one native v2 extension referenced by a `.blend`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtProvenance {
    pub id: String,
    #[serde(default)]
    pub version: String,
    /// Evaluator IDs known to belong to this extension (maps `ba_actor.eval_id` -> `id`
    /// even on machines where the extension is not installed).
    #[serde(default)]
    pub eval_ids: Vec<String>,
    /// Direct source URL or path from `extension.toml` (`extension.source` or `homepage`).
    #[serde(default)]
    pub source: String,
    /// Repository URL from `extension.toml` (`extension.repository`).
    #[serde(default)]
    pub repository: String,
    /// Optional git commit / revision from `extension.toml` (`extension.commit`).
    #[serde(default)]
    pub commit: String,
    /// Optional BLAKE3 digest of the extension bundle/library when recorded.
    #[serde(default)]
    pub blake3: Option<[u8; 32]>,
    /// Optional per-target (or `"source"`) release artifact URLs.
    #[serde(default)]
    pub releases: BTreeMap<String, String>,
}

/// Encode a list of [`ExtProvenance`] records into `BAEXTM01` packed LE binary
/// for storage in a `.blend` `Scene` byte-array `IDProperty`.
pub fn encode_provenance(entries: &[ExtProvenance]) -> Vec<u8> {
    let mut sorted = entries.to_vec();
    sorted.sort_by(|a, b| a.id.cmp(&b.id));
    let mut out = Vec::new();
    out.extend_from_slice(PROVENANCE_MAGIC);
    out.extend_from_slice(&PROVENANCE_VERSION.to_le_bytes());
    out.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
    for e in &sorted {
        put_str(&mut out, &e.id);
        put_str(&mut out, &e.version);
        let mut evals = e.eval_ids.clone();
        evals.sort();
        evals.dedup();
        out.extend_from_slice(&(evals.len() as u32).to_le_bytes());
        for ev in &evals {
            put_str(&mut out, ev);
        }
        put_str(&mut out, &e.source);
        put_str(&mut out, &e.repository);
        put_str(&mut out, &e.commit);
        match e.blake3 {
            Some(h) => {
                out.push(1);
                out.extend_from_slice(&h);
            }
            None => out.push(0),
        }
        out.extend_from_slice(&(e.releases.len() as u32).to_le_bytes());
        for (target, url) in &e.releases {
            put_str(&mut out, target);
            put_str(&mut out, url);
        }
    }
    out
}

/// Decode `BAEXTM01` packed LE binary extension provenance from a `.blend`
/// `Scene` byte-array `IDProperty`.
pub fn decode_provenance(bytes: &[u8]) -> Result<Vec<ExtProvenance>, String> {
    let mut r = Reader(bytes);
    if r.take(8)? != PROVENANCE_MAGIC {
        return Err("invalid BAEXTM01 magic".to_owned());
    }
    let version = r.u32()?;
    if version != PROVENANCE_VERSION {
        return Err(format!("unsupported BAEXTM01 version {version}"));
    }
    let count = r.u32()? as usize;
    // Minimum per entry: 5 empty strings (20) + eval_count (4) + has_hash (1) + rel_count (4) = 29.
    if count > r.0.len() / 29 {
        return Err("truncated BAEXTM01 entry list".to_owned());
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let id = r.str()?;
        let version = r.str()?;
        let eval_count = r.u32()? as usize;
        if eval_count > r.0.len() / 4 {
            return Err("truncated BAEXTM01 eval_ids".to_owned());
        }
        let mut eval_ids = Vec::with_capacity(eval_count);
        for _ in 0..eval_count {
            eval_ids.push(r.str()?);
        }
        let source = r.str()?;
        let repository = r.str()?;
        let commit = r.str()?;
        let blake3 = match r.u8()? {
            0 => None,
            1 => Some(r.take(32)?.try_into().unwrap()),
            v => return Err(format!("invalid BAEXTM01 blake3 flag {v}")),
        };
        let rel_count = r.u32()? as usize;
        if rel_count > r.0.len() / 8 {
            return Err("truncated BAEXTM01 releases".to_owned());
        }
        let mut releases = BTreeMap::new();
        for _ in 0..rel_count {
            let k = r.str()?;
            let v = r.str()?;
            releases.insert(k, v);
        }
        out.push(ExtProvenance {
            id,
            version,
            eval_ids,
            source,
            repository,
            commit,
            blake3,
            releases,
        });
    }
    if !r.0.is_empty() {
        return Err("trailing bytes in BAEXTM01".to_owned());
    }
    Ok(out)
}

/// One required native v2 extension for a farm render run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtRequirement {
    pub id: String,
    #[serde(default)]
    pub eval_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<ExtProvenance>,
}

/// Configured or CLI-supplied extension source (`ba farm ext add` / `--ext-source`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtSource {
    pub id: String,
    pub source: String,
    /// Optional target triple (e.g. `linux-x86_64`) or `"source"` for a Blood source bundle.
    /// When `None`, the resolver inspects the source for a matching binary or Blood source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
}

/// Parse an `--ext-source` CLI value: `<ID>=<PATH|URL>` (or `<ID>@<TARGET>=<PATH|URL>`).
pub fn parse_ext_source_flag(spec: &str) -> Result<ExtSource, String> {
    let Some((lhs, rhs)) = spec.split_once('=') else {
        return Err(format!(
            "invalid --ext-source '{spec}': expected <ID>=<PATH|URL> (or <ID>@<TARGET>=<PATH|URL>)"
        ));
    };
    let source = rhs.trim();
    if source.is_empty() {
        return Err(format!(
            "invalid --ext-source '{spec}': source path or URL must not be empty"
        ));
    }
    let (id, target) = match lhs.split_once('@') {
        Some((id, target)) => {
            let t = target.trim();
            if t.is_empty() {
                return Err(format!(
                    "invalid --ext-source '{spec}': target after '@' must not be empty"
                ));
            }
            (id.trim(), Some(t.to_owned()))
        }
        None => (lhs.trim(), None),
    };
    if id.is_empty() {
        return Err(format!(
            "invalid --ext-source '{spec}': extension ID must not be empty"
        ));
    }
    Ok(ExtSource {
        id: id.to_owned(),
        source: source.to_owned(),
        target,
    })
}

/// Extension parameters carried by [`super::RunSpec`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtRunSpec {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required: Vec<ExtRequirement>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<ExtSource>,
    /// Explicit opt-in: actors were baked into `BASIM001` `ActorTrack`s instead
    /// of executing live native extensions on workers.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bake_actors: bool,
}

impl ExtRunSpec {
    pub fn is_empty(&self) -> bool {
        self.required.is_empty() && self.sources.is_empty() && !self.bake_actors
    }
}

/// One unresolved required extension and the target triples / attempts that failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MissingExt {
    pub id: String,
    pub targets: Vec<String>,
    pub tried: Vec<String>,
}

/// Format a clear, unredacted fail-fast error naming every missing extension ID,
/// required worker target triple, what was tried, and the exact CLI remediation.
pub fn format_missing_error(missing: &[MissingExt]) -> String {
    let mut lines = Vec::new();
    lines.push(format!(
        "Farm extension preflight failed: {} required extension(s) could not be resolved:",
        missing.len()
    ));
    for m in missing {
        let targets = if m.targets.is_empty() {
            "unknown".to_owned()
        } else {
            m.targets.join(", ")
        };
        lines.push(format!("  - extension '{}' missing for target(s): {targets}", m.id));
        for attempt in &m.tried {
            lines.push(format!("      tried: {attempt}"));
        }
        let first_target = m.targets.first().map(String::as_str).unwrap_or("linux-x86_64");
        lines.push(format!(
            "      fix: ba farm ext add {id} --source <path|url> --target {first_target}   (or --target source for Blood source, or pass --ext-source {id}=<path|url>)",
            id = m.id
        ));
    }
    lines.join("\n")
}

/// Short remediation hint for the first missing extension.
pub fn format_missing_hint(missing: &[MissingExt]) -> String {
    if let Some(m) = missing.first() {
        let target = m.targets.first().map(String::as_str).unwrap_or("linux-x86_64");
        format!(
            "Register a source with `ba farm ext add {id} --source <path|url> --target {target}` (or `--target source`), pass `--ext-source {id}=<path|url>`, or explicitly opt into baked vertex positions with `--bake-actors`.",
            id = m.id
        )
    } else {
        "Register an extension source with `ba farm ext add <id> --source <path|url>` or `--ext-source <id>=<path|url>`.".to_owned()
    }
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (head, tail) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| "unexpected end of binary extension record".to_owned())?;
        self.0 = tail;
        Ok(head)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn str(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|e| format!("invalid UTF-8 in binary extension record: {e}"))
    }
}

