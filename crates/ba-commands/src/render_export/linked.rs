//! Blender has already traversed the library graph on open. Enumerate that
//! closure (including indirect IDs) rather than opening a second, possibly
//! different revision of every library or scanning unrelated files on disk.
use super::policy::{self, ExportError};
use super::{ASSET_OUTSIDE_ROOT, LOCAL_ONLY, MAX_EXPORT_BYTES, MISSING_DATA, TOO_LARGE};
use crate::farm_abi::linked::{Index, MAX_FILES, portable};
use ba_core::dom::NativeEngine;
use memmap2::Mmap;
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{Read, Write},
    path::{Path, PathBuf},
};

/// Strict root-bounded lexical resolver (used by the sandboxed worker's
/// `/in/linked` containment check and property tests).
pub fn resolve(raw: &str, base: &Path, root: Option<&Path>) -> Result<PathBuf, &'static str> {
    // Absolute paths would still name the author's machine in the worker.
    let tail = raw.strip_prefix("//").ok_or(ASSET_OUTSIDE_ROOT)?;
    if tail.is_empty() || tail.starts_with(['/', '\\']) {
        return Err(ASSET_OUTSIDE_ROOT);
    }
    let mut path = base.parent().ok_or(ASSET_OUTSIDE_ROOT)?.to_owned();
    let root = root.ok_or(ASSET_OUTSIDE_ROOT)?;
    if !super::narrow_root(root)
        || !path.starts_with(root)
        || path
            .components()
            .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return Err(ASSET_OUTSIDE_ROOT);
    }
    for part in tail.split(['/', '\\']) {
        match part {
            "." | "" => (),
            ".." if path != root && path.pop() => (),
            _ if portable(part) => path.push(part),
            _ => return Err(ASSET_OUTSIDE_ROOT),
        }
    }
    if !path.starts_with(root) || path == root {
        return Err(ASSET_OUTSIDE_ROOT);
    }
    Ok(path)
}

struct Entry {
    slot: String,
    canonical: PathBuf,
    owner_blends: Vec<PathBuf>,
    is_library: bool,
    rewrites: BTreeMap<String, String>,
}

struct BundlePlan {
    blend: PathBuf,
    scene: String,
    main_rewrites: BTreeMap<String, String>,
    library_slots: BTreeMap<PathBuf, String>,
    entries: Vec<Entry>,
    external_bytes: u64,
    warnings: Vec<String>,
}

pub(super) struct Plan(Option<BundlePlan>);

pub(crate) struct Root {
    pub(super) path: PathBuf,
    discovered: bool,
}

impl Root {
    pub(super) fn explicit(path: PathBuf) -> Self {
        Self {
            path,
            discovered: false,
        }
    }

    /// Match the granted root in Blender's spelling (/var vs /private/var,
    /// short Windows names, verbatim prefixes). Only compare ancestors of
    /// the scene directory; never resolve through an asset symlink.
    pub(super) fn open(mut self, base: &Path) -> Option<(ba_edit::Project, Self)> {
        if !super::narrow_root(&self.path) || !self.path.is_dir() || !base.is_absolute() {
            return None;
        }
        let project = ba_edit::Project::open(&self.path).ok()?;
        let canonical = project.directory();
        if !super::narrow_root(canonical) {
            return None;
        }
        if !base.starts_with(&self.path) {
            if let Some(prefix) = base
                .ancestors()
                .find(|p| *p == canonical || p.canonicalize().is_ok_and(|real| real == canonical))
            {
                self.path = prefix.to_owned();
            } else if self.discovered {
                return None;
            }
        }
        Some((project, self))
    }
}

/// Only the location of a real studio shot can establish an implicit
/// boundary. Never climb in response to a missing asset or an asset path.
/// An explicit grant (even a stale or invalid one) always wins.
pub(crate) fn project_root(blend: &Path) -> Option<Root> {
    if let Some(root) = std::env::var_os("BAKU_FARM_ASSET_ROOT") {
        return Some(Root::explicit(root.into()));
    }
    studio_root(blend).map(|path| Root {
        path,
        discovered: true,
    })
}

fn marker(path: &Path, directory: bool) -> bool {
    let Ok(metadata) = path.symlink_metadata() else {
        return false;
    };
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if metadata.file_attributes() & 0x400 != 0 {
            return false;
        }
    }
    if directory {
        metadata.is_dir()
    } else {
        metadata.is_file()
    }
}

fn private_root(canonical: &Path) -> bool {
    let protected = |path: PathBuf| path.canonicalize().is_ok_and(|p| !p.starts_with(canonical));
    super::narrow_root(canonical)
        && ba_core::engine_abi::platform::home_dir().is_some_and(protected)
        && protected(std::env::temp_dir())
        && !matches!(
            canonical.to_str(),
            Some("/tmp" | "/private/tmp" | "/var/tmp" | "/private/var/tmp")
        )
}

fn studio_root(blend: &Path) -> Option<PathBuf> {
    let shot = blend.parent()?;
    let shots = shot.parent()?;
    let root = shots.parent()?;
    if shots.file_name()? != "shots"
        || !super::narrow_root(root)
        || !blend.extension()?.eq_ignore_ascii_case("blend")
        || !blend.is_file()
    {
        return None;
    }
    let canonical = root.canonicalize().ok()?;
    if !private_root(&canonical)
        || !marker(root, true)
        || blend.canonicalize().ok()? != canonical.join(blend.strip_prefix(root).ok()?)
    {
        return None;
    }
    (marker(&root.join("project.json"), false)
        || (marker(&root.join("edit"), true) && marker(&root.join("edit/project.json"), false))
        || marker(&root.join(".git"), true)
        || marker(&root.join("assets"), true))
    .then(|| root.to_owned())
}

fn sanitize_blend_slot(blend: &Path) -> String {
    let mut name = policy::sanitize_portable_filename(blend);
    if !name.to_ascii_lowercase().ends_with(".blend") {
        name = "scene.blend".to_owned();
    }
    if name.starts_with("_ext") || !portable(&name) {
        "scene.blend".to_owned()
    } else {
        name
    }
}

pub(crate) fn relative_blender_path(owner_slot: &str, target_slot: &str) -> String {
    let depth = owner_slot.matches('/').count();
    format!("//{}{target_slot}", "../".repeat(depth))
}

pub(crate) fn native_relative_slot(owner_slot: &str, raw: &str) -> Option<String> {
    let tail = raw.strip_prefix("//")?;
    if tail.is_empty() || tail.starts_with(['/', '\\']) {
        return None;
    }
    let mut parts: Vec<&str> = match owner_slot.rsplit_once('/') {
        Some((dir, _)) => dir.split('/').collect(),
        None => Vec::new(),
    };
    for part in tail.split(['/', '\\']) {
        match part {
            "." | "" => {}
            ".." => {
                parts.pop()?;
            }
            p if portable(p) => parts.push(p),
            _ => return None,
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(parts.join("/"))
}

fn is_uncompressed_blend(path: &Path) -> bool {
    let Ok(mut file) = policy::open_verified_file(path, MAX_EXPORT_BYTES) else {
        return false;
    };
    let mut hdr = [0u8; 7];
    file.read_exact(&mut hdr).is_ok() && &hdr == b"BLENDER"
}

fn record_rewrite(map: &mut BTreeMap<String, String>, raw: &str, target: String) {
    map.insert(raw.to_owned(), target);
}

fn unique_external_slot(canonical: &Path, used_lower: &mut BTreeSet<String>) -> String {
    let candidate = policy::external_slot(canonical);
    if used_lower.insert(candidate.to_lowercase()) {
        return candidate;
    }
    let hash = blake3::hash(canonical.as_os_str().as_encoded_bytes());
    let leaf = policy::sanitize_portable_filename(canonical);
    let full = format!("_ext/{}/{leaf}", hash.to_hex());
    used_lower.insert(full.to_lowercase());
    full
}

impl Plan {
    pub(super) fn capture(engine: &NativeEngine, volumes: &[&str]) -> Result<Self, ExportError> {
        let blend = PathBuf::from(engine.file_path());
        let collected = super::eligible_with_mode(engine, super::Mode::Home, volumes)?;
        let refs = collected.refs;
        if refs.is_empty() && collected.absent_ies.is_empty() {
            return Ok(Self(None));
        }
        let grant = project_root(&blend)
            .and_then(|root| root.open(blend.parent()?))
            .filter(|(_, root)| blend.starts_with(&root.path));

        let (scene_slot, scene_in_root) = match &grant {
            Some((_, root)) => match blend
                .strip_prefix(&root.path)
                .ok()
                .and_then(Path::to_str)
                .map(|s| s.replace(std::path::MAIN_SEPARATOR, "/"))
                .filter(|s| portable(s) && s != "_ext" && !s.starts_with("_ext/"))
            {
                Some(rel) => (rel, true),
                None => (sanitize_blend_slot(&blend), false),
            },
            None => (sanitize_blend_slot(&blend), false),
        };

        let mut used_lower: BTreeSet<String> = BTreeSet::new();
        used_lower.insert(scene_slot.to_lowercase());

        let mut slot_by_canonical: BTreeMap<PathBuf, (String, bool, bool)> = BTreeMap::new();
        let mut observed_bases: BTreeMap<PathBuf, Vec<PathBuf>> = BTreeMap::new();
        let mut main_rewrites: BTreeMap<String, String> = collected
            .absent_ies
            .into_iter()
            .map(|raw| (raw, String::new()))
            .collect();
        let mut lib_rewrites: BTreeMap<PathBuf, BTreeMap<String, String>> = BTreeMap::new();

        // Topologically order library refs via a fixed-point pass (Blender's
        // `bmain->libraries` is alphabetical, so an indirect library like
        // `body.blend` can precede its parent `rig.blend`), then append non-libraries.
        let mut ordered_refs: Vec<&super::ExternalRef> = Vec::with_capacity(refs.len());
        let mut pending_libs: Vec<&super::ExternalRef> =
            refs.iter().filter(|r| r.is_library).collect();
        let mut placed_libs: BTreeSet<&Path> = BTreeSet::new();
        while !pending_libs.is_empty() {
            let before = pending_libs.len();
            let mut next_pending = Vec::new();
            for ext in pending_libs {
                let ready = match &ext.owner_library {
                    None => true,
                    Some(parent) => placed_libs.contains(parent.as_path()),
                };
                if ready {
                    placed_libs.insert(ext.canonical.as_path());
                    ordered_refs.push(ext);
                } else {
                    next_pending.push(ext);
                }
            }
            if next_pending.len() == before {
                return Err(ExportError::reason(LOCAL_ONLY));
            }
            pending_libs = next_pending;
        }
        ordered_refs.extend(refs.iter().filter(|r| !r.is_library));

        for ext in ordered_refs {
            // Linked `.blend` libraries must be uncompressed so we can scrub
            // host-path header fields (`FileGlobal.filepath`, `Library.filepath_abs`,
            // `Library.name_abs`, `ImagePackedFile.filepath`) before shipping to workers.
            if ext.is_library && !is_uncompressed_blend(&ext.canonical) {
                return Err(ExportError::reason(LOCAL_ONLY));
            }
            if ext.is_library {
                let bases = observed_bases.entry(ext.canonical.clone()).or_default();
                if !bases.contains(&ext.resolved) {
                    bases.push(ext.resolved.clone());
                }
            }
            let (owner_slot, owner_in_root) = match &ext.owner_library {
                None => (scene_slot.clone(), scene_in_root),
                Some(lib_canon) => {
                    let (slot, in_root, _) = slot_by_canonical
                        .get(lib_canon)
                        .ok_or_else(|| ExportError::reason(LOCAL_ONLY))?;
                    (slot.clone(), *in_root)
                }
            };

            let slot = if let Some((existing, _, _)) = slot_by_canonical.get(&ext.canonical) {
                existing.clone()
            } else {
                let mut chosen: Option<(String, bool)> = None;

                // Fast path: preserve native project-relative `//` slots for in-root assets.
                if owner_in_root
                    && let Some((project, root)) = &grant
                    && ext.raw.starts_with("//")
                    && resolve(&ext.raw, &ext.owner_base, Some(&root.path)).is_ok()
                    && let Ok(rel_lex) = ext.resolved.strip_prefix(&root.path)
                    && let Ok(rel_canon) = ext.canonical.strip_prefix(project.directory())
                    && let (Some(lex_s), Some(canon_s)) = (rel_lex.to_str(), rel_canon.to_str())
                {
                    let lex_norm = lex_s.replace(std::path::MAIN_SEPARATOR, "/");
                    let canon_norm = canon_s.replace(std::path::MAIN_SEPARATOR, "/");
                    if lex_norm == canon_norm
                        && portable(&lex_norm)
                        && lex_norm != "_ext"
                        && !lex_norm.starts_with("_ext/")
                        && native_relative_slot(&owner_slot, &ext.raw).as_deref()
                            == Some(lex_norm.as_str())
                        && used_lower.insert(lex_norm.to_lowercase())
                    {
                        chosen = Some((lex_norm, true));
                    }
                }

                let (slot, in_root) = chosen.unwrap_or_else(|| {
                    (unique_external_slot(&ext.canonical, &mut used_lower), false)
                });
                slot_by_canonical.insert(
                    ext.canonical.clone(),
                    (slot.clone(), in_root, ext.is_library),
                );
                slot
            };

            // Rewrite whenever Blender would not already resolve `ext.raw` to `slot`.
            if native_relative_slot(&owner_slot, &ext.raw).as_deref() != Some(slot.as_str()) {
                let target = relative_blender_path(&owner_slot, &slot);
                if target.len() >= 1024 {
                    return Err(ExportError::reason(TOO_LARGE));
                }
                match &ext.owner_library {
                    None => record_rewrite(&mut main_rewrites, &ext.raw, target),
                    Some(lib_canon) => {
                        record_rewrite(
                            lib_rewrites.entry(lib_canon.clone()).or_default(),
                            &ext.raw,
                            target,
                        );
                    }
                }
            }
        }

        if slot_by_canonical.len() > MAX_FILES {
            return Err(ExportError::reason(TOO_LARGE));
        }

        let mut external_bytes = 0u64;
        let mut library_slots: BTreeMap<PathBuf, String> = BTreeMap::new();
        let mut entries: Vec<Entry> = Vec::with_capacity(slot_by_canonical.len());
        for (canonical, (slot, _, is_library)) in slot_by_canonical {
            let meta = std::fs::metadata(&canonical)
                .map_err(|_| ExportError::reason(MISSING_DATA))?;
            if !meta.is_file() || meta.len() == 0 {
                return Err(ExportError::reason(MISSING_DATA));
            }
            external_bytes = external_bytes
                .checked_add(meta.len())
                .ok_or_else(|| ExportError::reason(TOO_LARGE))?;
            super::export_size(external_bytes).map_err(ExportError::reason)?;
            let mut owner_blends = observed_bases.remove(&canonical).unwrap_or_default();
            if !owner_blends.contains(&canonical) {
                owner_blends.push(canonical.clone());
            }
            if is_library {
                // Verify worst-case DAG relative path from any owner slot fits char[1024].
                if relative_blender_path(&scene_slot, &slot).len() >= 1024 {
                    return Err(ExportError::reason(TOO_LARGE));
                }
                library_slots.insert(canonical.clone(), slot.clone());
            }
            let rewrites = lib_rewrites.remove(&canonical).unwrap_or_default();
            entries.push(Entry {
                slot,
                canonical,
                owner_blends,
                is_library,
                rewrites,
            });
        }
        // Also bound library-to-library relative DAG paths before sealing.
        for owner_slot in library_slots.values() {
            for target_slot in library_slots.values() {
                if relative_blender_path(owner_slot, target_slot).len() >= 1024 {
                    return Err(ExportError::reason(TOO_LARGE));
                }
            }
        }
        entries.sort_by(|a, b| a.slot.cmp(&b.slot));

        Ok(Self(Some(BundlePlan {
            blend,
            scene: scene_slot,
            main_rewrites,
            library_slots,
            entries,
            external_bytes,
            warnings: collected.warnings,
        })))
    }

    pub(super) fn warnings(&self) -> &[String] {
        self.0.as_ref().map_or(&[], |plan| &plan.warnings)
    }

    pub(super) fn external_bytes(&self) -> u64 {
        self.0.as_ref().map_or(0, |p| p.external_bytes)
    }

    pub(super) fn rewrite_main(
        &self,
        bytes: Mmap,
        scratch: &Path,
    ) -> Result<Mmap, ExportError> {
        let Some(plan) = &self.0 else {
            return Ok(bytes);
        };
        let main_blends = [plan.blend.clone()];
        let main_lib_ctx = crate::blend_digest::LibraryRewriteContext {
            owner_blends: &main_blends,
            owner_slot: &plan.scene,
            library_slots: &plan.library_slots,
        };
        let mut out =
            tempfile::tempfile_in(scratch).map_err(|_| ExportError::reason("export_open_failed"))?;
        crate::blend_digest::copy_with_rewritten_paths(
            &bytes,
            &plan.main_rewrites,
            Some(&main_lib_ctx),
            &mut out,
        )
        .map_err(|_| ExportError::reason("export_open_failed"))?;
        // SAFETY: private anonymous file; no writes after mapping.
        unsafe { Mmap::map(&out) }.map_err(|_| ExportError::reason("export_map_failed"))
    }

    pub(super) fn append_linked(
        self,
        bytes: Mmap,
        scratch: &Path,
    ) -> Result<Mmap, ExportError> {
        let Some(plan) = self.0 else {
            return Ok(bytes);
        };
        if plan.entries.is_empty() {
            // Only an absent IES needed rewriting. There is no linked
            // payload, so the worker receives an ordinary sealed blend.
            return Ok(bytes);
        }
        let mut out =
            tempfile::tempfile_in(scratch).map_err(|_| ExportError::reason("export_open_failed"))?;
        out.write_all(&bytes)
            .map_err(|_| ExportError::reason("export_open_failed"))?;
        let mut index = Index {
            scene: plan.scene,
            scene_len: bytes.len(),
            files: Vec::with_capacity(plan.entries.len()),
        };
        let mut total = bytes.len();
        for entry in plan.entries {
            let remaining = MAX_EXPORT_BYTES.saturating_sub(total as u64);
            let file = policy::open_verified_file(&entry.canonical, remaining)?;
            let expected = file
                .metadata()
                .map_err(|_| ExportError::reason(MISSING_DATA))?
                .len();
            let written = if !entry.is_library && entry.rewrites.is_empty() {
                let copied = std::io::copy(&mut file.take(remaining), &mut out)
                    .map_err(|_| ExportError::reason(MISSING_DATA))?;
                if copied == 0 || copied != expected {
                    return Err(ExportError::reason(MISSING_DATA));
                }
                copied as usize
            } else {
                if expected == 0 || expected > remaining {
                    return Err(ExportError::reason(MISSING_DATA));
                }
                // SAFETY: read-only mapping of a verified regular file to
                // stream path-rewritten linked libraries without buffering the
                // entire `.blend` into anonymous heap RAM.
                let mapped = unsafe { Mmap::map(&file) }
                    .map_err(|_| ExportError::reason(MISSING_DATA))?;
                if mapped.is_empty()
                    || mapped.len() as u64 != expected
                    || mapped.len() as u64 > remaining
                {
                    return Err(ExportError::reason(MISSING_DATA));
                }
                let entry_lib_ctx = crate::blend_digest::LibraryRewriteContext {
                    owner_blends: &entry.owner_blends,
                    owner_slot: &entry.slot,
                    library_slots: &plan.library_slots,
                };
                let mut buffered = std::io::BufWriter::with_capacity(1 << 20, &mut out);
                crate::blend_digest::copy_with_rewritten_paths(
                    &mapped,
                    &entry.rewrites,
                    entry.is_library.then_some(&entry_lib_ctx),
                    &mut buffered,
                )
                .map_err(|_| ExportError::reason("export_open_failed"))?;
                buffered
                    .flush()
                    .map_err(|_| ExportError::reason("export_open_failed"))?;
                mapped.len()
            };
            total = total
                .checked_add(written)
                .ok_or_else(|| ExportError::reason(TOO_LARGE))?;
            super::export_size(total as u64).map_err(ExportError::reason)?;
            index.files.push((entry.slot, written));
        }
        let footer = index
            .footer(total)
            .map_err(|_| ExportError::reason(ASSET_OUTSIDE_ROOT))?;
        super::export_size((total + footer.len()) as u64).map_err(ExportError::reason)?;
        out.write_all(&footer)
            .map_err(|_| ExportError::reason("export_open_failed"))?;
        // SAFETY: private anonymous file; sole writable handle dropped here.
        unsafe { Mmap::map(&out) }.map_err(|_| ExportError::reason("export_map_failed"))
    }

    pub(super) fn seal(self, bytes: Mmap, scratch: &Path) -> Result<Mmap, ExportError> {
        let bytes = self.rewrite_main(bytes, scratch)?;
        self.append_linked(bytes, scratch)
    }
}

#[cfg(unix)]
#[test]
fn grant_accepts_an_alias_of_the_root_but_not_an_asset_link() {
    use std::{fs, os::unix::fs::symlink};
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().canonicalize().unwrap();
    let real = dir.join("studio");
    let alias = dir.join("alias");
    fs::create_dir(&real).unwrap();
    symlink(&real, &alias).unwrap();
    let (project, root) = Root::explicit(alias.clone())
        .open(&real.join("shots"))
        .unwrap();
    assert_eq!(root.path, real);
    assert_eq!(
        Root::explicit(real.clone())
            .open(&alias.join("shots"))
            .unwrap()
            .1
            .path,
        alias
    );
    symlink(&dir, real.join("assets")).unwrap();
    fs::write(dir.join("escape.blend"), b"bytes").unwrap();
    assert!(project.read_scoped("assets/escape.blend", 32).is_err());
}

#[test]
fn studio_siblings_are_scoped_to_the_shot_project() {
    use std::fs;
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap().join("film");
    let shot = root.join("shots/s11/shot.blend");
    fs::create_dir_all(shot.parent().unwrap()).unwrap();
    fs::write(&shot, b"BLENDER").unwrap();
    assert!(studio_root(&shot).is_none());
    assert!(!private_root(&std::env::temp_dir().canonicalize().unwrap()));
    assert!(!private_root(
        &ba_core::engine_abi::platform::home_dir()
            .unwrap()
            .canonicalize()
            .unwrap()
    ));
    fs::create_dir(root.join("edit")).unwrap();
    fs::write(root.join("edit/project.json"), b"{}").unwrap();
    let found = studio_root(&shot).unwrap();
    assert_eq!(found, root);
    let (project, scope) = Root::explicit(found).open(shot.parent().unwrap()).unwrap();
    let prefix = scope.path;
    let resolve_shot = |path| resolve(path, &shot, Some(&prefix));
    fs::create_dir(root.join("assets")).unwrap();
    fs::write(root.join("assets/tex.png"), b"texture").unwrap();
    let asset = resolve_shot("//../../assets/tex.png").unwrap();
    assert_eq!(asset, root.join("assets/tex.png"));
    assert_eq!(
        project.read_scoped("assets/tex.png", 7).unwrap(),
        b"texture"
    );
    for bad in [
        "//../../../secret",
        "//../../../film/assets/tex.png",
        "/etc/passwd",
        "~/.ssh/id_rsa",
        r"//..\..\..\secret",
    ] {
        assert_eq!(resolve_shot(bad), Err(ASSET_OUTSIDE_ROOT), "{bad}");
    }
    let narrow = shot.parent().unwrap();
    assert_eq!(
        resolve("//../../assets/tex.png", &shot, Some(narrow)),
        Err(ASSET_OUTSIDE_ROOT)
    );
}
