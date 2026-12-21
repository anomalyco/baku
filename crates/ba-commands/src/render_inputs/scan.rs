//! Native dependency scan behind `super::Inputs`.
//!
//! Reads external libraries, images and external paths straight from the native
//! `NativeEngine` document and `external_paths_json()`. Only a load boundary
//! (`rebase` / `imported`) stamps newly discovered files; `refresh` leaves
//! unseen paths unverified so a render fails closed if a script wrote a path it
//! never loaded.
use super::*;
use ba_core::dom::NativeEngine;
use std::io::Read;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Boundary {
    Import,
    Refresh,
}

#[derive(Default)]
struct Found {
    libraries: BTreeSet<PathBuf>,
    files: Vec<(String, PathBuf)>,
    unverified: BTreeSet<String>,
    has_cache: bool,
    live_cache: Option<String>,
}

fn library_hash(path: &Path) -> Option<String> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Some(hasher.finalize().to_hex().to_string())
}

fn resolve(raw: &str, base: &Path) -> Option<PathBuf> {
    if raw.is_empty() {
        return None;
    }
    let path = match raw.strip_prefix("//") {
        Some(rest) => base.parent().unwrap_or(Path::new("")).join(rest),
        None => PathBuf::from(raw),
    };
    Some(normalize(path))
}

/// Resolve a dependency path against its owning file's folder without touching
/// the filesystem.
#[cfg(feature = "farm")]
pub(crate) fn resolve_export_path(raw: &str, base: &Path) -> Option<PathBuf> {
    resolve(raw, base)
}

/// Resolve ownership of a nested library chain without retaining handles or
/// opening files. Rejects cycles and chains deeper than 256 levels.
pub fn library_owners<T>(
    mut library: T,
    mut read: impl FnMut(T) -> Result<(i64, String, Option<T>), String>,
) -> Result<Vec<String>, String> {
    let mut visited = BTreeSet::new();
    let mut chain = Vec::new();
    loop {
        let (uid, raw, owner) = read(library)?;
        if !visited.insert(uid) || visited.len() > 256 {
            return Err(format!(
                "circular or excessively deep library chain at {raw}"
            ));
        }
        chain.push(raw);
        let Some(owner) = owner else {
            break;
        };
        library = owner;
    }
    chain.reverse();
    Ok(chain)
}

fn scan_libraries(eng: &NativeEngine, blend: &Path) -> Result<BTreeSet<PathBuf>, String> {
    let file = eng.document();
    let mut out = BTreeSet::new();
    for lib in file.ids("LI") {
        if lib.ptr("packedfile") != 0 {
            continue;
        }
        let chain = library_owners(lib.old(), |addr| {
            let Some(rec) = file.get(addr) else {
                return Err("dangling library pointer".into());
            };
            let raw = {
                let fp = rec.string("filepath");
                if fp.is_empty() { rec.string("name") } else { fp }
            };
            let parent = rec.ptr("parent");
            Ok((addr as i64, raw.to_owned(), (parent != 0).then_some(parent)))
        })?;
        let mut cur = blend.to_owned();
        for raw in chain {
            cur = resolve(&raw, &cur).ok_or_else(|| "empty library filepath".to_owned())?;
        }
        out.insert(cur);
    }
    Ok(out)
}

fn is_simulation_modifier_type(ty: i64) -> bool {
    // Blender ModifierType values for dynamic/cached simulations:
    // Fluid(46), Cloth(22), Collision(23), Softbody(21), Smoke/Fluid(30),
    // DynamicPaint(40), Ocean(41), ParticleSystem(19), ParticleInstance(20),
    // Explode(24), MeshCache(43), MeshSequenceCache(49).
    matches!(ty, 19..=24 | 30 | 40 | 41 | 43 | 46 | 49)
}

fn scan(eng: &NativeEngine, blend: &Path, skip_targets: Option<&serde_json::Value>) -> Result<Found, String> {
    let mut found = Found {
        libraries: scan_libraries(eng, blend)?,
        ..Default::default()
    };
    let file = eng.document();
    let skipped = |name: &str| {
        skip_targets
            .and_then(serde_json::Value::as_object)
            .is_some_and(|map| map.contains_key(name))
    };

    for img in file.ids("IM") {
        let name = img.id_name();
        if skipped(name) {
            continue;
        }
        if img.ptr("packedfile") != 0 || img.list("packedfiles").next().is_some() {
            continue;
        }
        // Image.source: 1=FILE, 2=SEQUENCE, 3=MOVIE, 4=GENERATED, 5=VIEWER, 6=TILED.
        let source = img.int("source");
        if matches!(source, 0 | 4 | 5) {
            continue;
        }
        let raw = {
            let fp = img.string("filepath");
            if fp.is_empty() { img.string("name") } else { fp }
        };
        if let Some(path) = resolve(raw, blend) {
            found.files.push((format!("image:{name}"), path));
        }
    }

    for ob in file.ids("OB") {
        for md in ob.list("modifiers") {
            let ty = md.int("modifier.type");
            if is_simulation_modifier_type(ty) {
                found.has_cache = true;
            }
        }
    }

    if let Ok(raw_json) = eng.external_paths_json()
        && let Ok(paths) = serde_json::from_str::<Vec<String>>(&raw_json)
    {
        for raw in paths {
            let Some(path) = resolve(&raw, blend) else {
                continue;
            };
            if found.libraries.contains(&path) || found.files.iter().any(|(_, p)| *p == path) {
                continue;
            }
            if raw.to_ascii_lowercase().ends_with(".vdb")
                || raw.to_ascii_lowercase().ends_with(".bphys")
                || raw.to_ascii_lowercase().ends_with(".abc")
            {
                found.has_cache = true;
            }
            found.files.push((String::new(), path));
        }
    }

    Ok(found)
}

impl Inputs {
    /// Only the load boundary can introduce a verified path. A later scan sees
    /// file names, not which bytes the session read.
    pub fn rebase(&mut self, eng: &NativeEngine) -> Result<(), CommandError> {
        self.libraries.clear();
        self.files.clear();
        self.sequences.clear();
        self.imported(eng)
    }

    pub fn imported(&mut self, eng: &NativeEngine) -> Result<(), CommandError> {
        self.rescan(eng, Boundary::Import)
    }

    pub fn refresh(&mut self, eng: &NativeEngine) -> Result<(), CommandError> {
        self.rescan(eng, Boundary::Refresh)
    }

    fn rescan(&mut self, eng: &NativeEngine, boundary: Boundary) -> Result<(), CommandError> {
        let blend = PathBuf::from(eng.file_path());
        self.inspection_error = Some("Could not resolve external render inputs".into());
        let found = scan(eng, &blend, None)
            .map_err(invalid)
            .inspect_err(|e| self.inspection_error = Some(e.message.clone()))?;
        self.adopt(blend, found, boundary);
        self.inspection_error = None;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn has_cache(&self) -> bool {
        self.has_cache
    }

    pub(crate) fn library_receipts(&self) -> &BTreeMap<PathBuf, Option<String>> {
        &self.libraries
    }

    pub(crate) fn verify_render(&self) -> Result<(), CommandError> {
        if let Some(label) = &self.live_cache {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!("Cannot copy {label}: unbaked or unverified simulation state"),
            )
            .with_hint(
                "Bake the simulation to a portable cache or render locally with Cycles CPU. \
                 Live simulation buffers cannot be copied to a GPU worker.",
            )
            .with_details(json!({"simulation": label})));
        }
        self.verify()
    }

    pub(crate) fn verify_bake(
        &self,
        engine: &NativeEngine,
        targets: &serde_json::Value,
    ) -> Result<(), CommandError> {
        if self.verify_render().is_ok() {
            return Ok(());
        }
        let blend = PathBuf::from(engine.file_path());
        let found = scan(engine, &blend, Some(targets)).map_err(invalid)?;
        let mut inputs = self.clone();
        inputs.adopt(blend, found, Boundary::Refresh);
        inputs.verify_render()
    }

    pub(crate) fn refresh_libraries(&mut self, eng: &NativeEngine) -> Result<(), CommandError> {
        let blend = PathBuf::from(eng.file_path());
        let libraries = scan_libraries(eng, &blend).map_err(invalid)?;
        self.adopt_libraries(libraries, Boundary::Refresh);
        Ok(())
    }

    fn adopt_libraries(&mut self, paths: BTreeSet<PathBuf>, boundary: Boundary) {
        self.libraries.retain(|path, _| paths.contains(path));
        for path in paths {
            self.libraries.entry(path.clone()).or_insert_with(|| {
                if boundary == Boundary::Import {
                    library_hash(&path)
                } else {
                    None
                }
            });
        }
    }

    fn adopt(&mut self, blend: PathBuf, found: Found, boundary: Boundary) {
        self.adopt_libraries(found.libraries, boundary);
        self.blend = (!blend.as_os_str().is_empty()).then_some(blend);
        let mut files = BTreeMap::new();
        let mut labels = BTreeMap::new();
        for (label, path) in found.files {
            let state = self.files.remove(&path).unwrap_or_else(|| match boundary {
                Boundary::Import => load(&path),
                Boundary::Refresh => State::Unverified,
            });
            files.entry(path.clone()).or_insert(state);
            labels.entry(path).or_insert(label);
        }
        self.files = files;
        self.labels = labels;
        self.unverified = found.unverified;
        self.has_cache = found.has_cache;
        self.live_cache = found.live_cache;
    }

    pub(crate) fn verify_libraries(&self) -> Result<(), CommandError> {
        for (path, before) in &self.libraries {
            let label = self
                .labels
                .get(path)
                .map(String::as_str)
                .unwrap_or("linked library");
            let Some(hash) = before else {
                return Err(input_error(
                    label,
                    path,
                    "missing or unverified linked library",
                ));
            };
            if library_hash(path).as_ref() != Some(hash) {
                return Err(input_error(
                    label,
                    path,
                    "linked library changed or missing; reopen the shot",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rebase_and_refresh_on_empty_native_scene() {
        let eng = NativeEngine::new().unwrap();
        let mut inputs = Inputs::default();
        inputs.rebase(&eng).unwrap();
        assert!(inputs.is_empty());
        assert!(!inputs.has_cache());
        inputs.refresh(&eng).unwrap();
        inputs.verify_render().unwrap();
        inputs.verify_libraries().unwrap();
    }

    #[test]
    fn library_owners_rejects_cycles() {
        let err = library_owners(1i64, |id| match id {
            1 => Ok((1, "//a.blend".into(), Some(2))),
            2 => Ok((2, "//b.blend".into(), Some(1))),
            _ => unreachable!(),
        })
        .unwrap_err();
        assert!(err.contains("circular"));
    }
}