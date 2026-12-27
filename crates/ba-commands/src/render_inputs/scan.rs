//! Native dependency scan behind `super::Inputs`.
//!
//! Reads external libraries, images and external paths straight from the native
//! `NativeEngine` document and `external_paths_json()`. Only a load boundary
//! (`rebase` / `imported`) stamps newly discovered files; `refresh` leaves
//! unseen paths unverified so a render fails closed if a script wrote a path it
//! never loaded.
use super::*;
use ba_blend::{Blend, Value as Record};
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

/// Return the owning-library filepath of `rec` (`filepath` if present and
/// non-empty, else `name`).
pub(crate) fn record_path(rec: Record<'_>) -> String {
    if rec.field("filepath").is_some() {
        let fp = rec.string("filepath");
        if !fp.is_empty() {
            return fp.to_owned();
        }
    }
    rec.string("name").to_owned()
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

/// Return the raw filepath chain from the root `.blend` down to `lib_old`
/// (outermost parent first).
pub(crate) fn library_chain(file: &Blend<'_>, lib_old: u64) -> Result<Vec<String>, String> {
    library_owners(lib_old, |addr| {
        let Some(rec) = file.get(addr) else {
            return Err("dangling library pointer".into());
        };
        let raw = record_path(rec);
        // An archive library stores its own complete filepath, so validate
        // its owner without nesting the path under it.
        let owner = rec.ptr("archive_parent_library");
        if owner != 0 {
            let Some(owner_rec) = file.get(owner).filter(|r| r.ty() == "Library") else {
                return Err("dangling library pointer".into());
            };
            if owner_rec.ptr("archive_parent_library") != 0
                || (owner_rec.int("flag") & i64::from(ba_blend::linked::LIBRARY_FLAG_IS_ARCHIVE))
                    != 0
            {
                return Err(format!("circular or nested archive library at {raw}"));
            }
        }
        let parent = rec.ptr("parent");
        Ok((addr as i64, raw, (parent != 0).then_some(parent)))
    })
}

fn library_base(file: &Blend<'_>, lib_old: u64, blend: &Path) -> Result<PathBuf, String> {
    let mut cur = blend.to_owned();
    for raw in library_chain(file, lib_old)? {
        cur = resolve(&raw, &cur).ok_or_else(|| "empty library filepath".to_owned())?;
    }
    Ok(cur)
}

fn id_base(file: &Blend<'_>, rec: Record<'_>, blend: &Path) -> Result<PathBuf, String> {
    let lib = rec.ptr("id.lib");
    if lib != 0 {
        return library_base(file, lib, blend);
    }
    // A local override of a linked datablock (such as an Image created by
    // `s.link_asset(..., true)`) keeps the master's `//`-relative filepath
    // until edited locally; resolve it against its reference's owning library.
    if let Some(over) = rec.follow("id.override_library")
        && let Some(reference) = over.follow("reference")
    {
        let ref_lib = reference.ptr("id.lib");
        if ref_lib != 0 && record_path(rec) == record_path(reference) {
            return library_base(file, ref_lib, blend);
        }
    }
    Ok(blend.to_owned())
}

fn record_root_aliases(raw: &str, blend: &Path, out: &mut BTreeSet<PathBuf>) {
    if let Some(p) = resolve(raw, blend) {
        out.insert(p);
    }
    if blend.as_os_str().is_empty()
        && let Some(rest) = raw.strip_prefix("//")
        && let Ok(cwd) = std::env::current_dir()
    {
        out.insert(normalize(cwd.join(rest)));
    }
}

fn scan_libraries(eng: &NativeEngine, blend: &Path) -> Result<BTreeSet<PathBuf>, String> {
    let file = eng.document();
    let mut out = BTreeSet::new();
    for lib in file.ids("LI") {
        if lib.ptr("packedfile") != 0 {
            continue;
        }
        out.insert(library_base(file, lib.old(), blend)?);
    }
    Ok(out)
}

fn is_simulation_modifier_type(ty: i64) -> bool {
    // Exact Blender 5.3 ModifierType values (matching ba_blend::scene):
    // SOFT_BODY(10), PARTICLE_SYSTEM(19), PARTICLE_INSTANCE(20), EXPLODE(21),
    // CLOTH(22), FLUID_SIM(26), OCEAN(39), DYNAMIC_PAINT(40),
    // MESH_CACHE(46), MESH_SEQUENCE_CACHE(52), FLUID(56).
    matches!(ty, 10 | 19..=22 | 26 | 39 | 40 | 46 | 52 | 56)
}

fn scan(
    eng: &NativeEngine,
    blend: &Path,
    skip_targets: Option<&serde_json::Value>,
) -> Result<Found, String> {
    let mut found = Found {
        libraries: scan_libraries(eng, blend)?,
        ..Default::default()
    };
    let file = eng.document();
    let mut root_aliases = BTreeSet::new();
    let mut skipped_paths = BTreeSet::new();
    for lib in file.ids("LI") {
        if lib.ptr("packedfile") == 0 {
            record_root_aliases(&record_path(lib), blend, &mut root_aliases);
        }
    }
    let skipped = |name: &str| {
        skip_targets
            .and_then(serde_json::Value::as_object)
            .is_some_and(|map| map.contains_key(name))
    };

    for img in file.ids("IM") {
        let name = img.id_name();
        if img.ptr("packedfile") != 0 || img.list("packedfiles").next().is_some() {
            continue;
        }
        // Image.source: 1=FILE, 2=SEQUENCE, 3=MOVIE, 4=GENERATED, 5=VIEWER, 6=TILED.
        let source = img.int("source");
        if matches!(source, 0 | 4 | 5) {
            continue;
        }
        let raw = record_path(img);
        let base = id_base(file, img, blend)?;
        let resolved = resolve(&raw, &base);
        if img.ptr("id.lib") != 0 || base != blend || skipped(name) {
            record_root_aliases(&raw, blend, &mut root_aliases);
        }
        if skipped(name) {
            if let Some(path) = resolved {
                skipped_paths.insert(path);
            }
            continue;
        }
        if let Some(path) = resolved {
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
            if found.libraries.contains(&path)
                || found.files.iter().any(|(_, p)| *p == path)
                || root_aliases.contains(&path)
                || skipped_paths.contains(&path)
            {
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
    use ba_blend::Block;

    fn write_cstr(dst: &mut [u8], text: &str) {
        let bytes = text.as_bytes();
        let n = bytes.len().min(dst.len().saturating_sub(1));
        dst[..n].copy_from_slice(&bytes[..n]);
    }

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

    #[test]
    fn verify_bake_skips_target_image_even_when_listed_by_external_paths() {
        let dir = tempfile::tempdir().unwrap();
        let blend_path = dir.path().join("scene.blend");
        let bake_path = dir.path().join("baked.png");
        let other_path = dir.path().join("other.png");
        std::fs::write(&bake_path, b"before").unwrap();
        std::fs::write(&other_path, b"other").unwrap();

        let mut eng = NativeEngine::new().unwrap();
        eng.file_set_filepath(Some(blend_path.to_str().unwrap()))
            .unwrap();
        let img = eng
            .create(ba_core::dom::Kind::Image, "BakeTarget")
            .unwrap();
        eng.set_image_filepath(img, "//baked.png").unwrap();

        // Without rebasing, BakeTarget is unverified.
        let mut inputs = Inputs::default();
        inputs.refresh(&eng).unwrap();
        assert!(inputs.verify_render().is_err());
        // verify_bake ignores BakeTarget (including from external_paths_json).
        inputs
            .verify_bake(&eng, &json!({"BakeTarget": ["Cube"]}))
            .unwrap();
        // A second unverified image still fails verify_bake.
        let other = eng.create(ba_core::dom::Kind::Image, "OtherImg").unwrap();
        eng.set_image_filepath(other, "//other.png").unwrap();
        assert!(
            inputs
                .verify_bake(&eng, &json!({"BakeTarget": ["Cube"]}))
                .is_err()
        );
    }

    #[test]
    fn linked_image_resolves_against_owning_library() {
        let dir = tempfile::tempdir().unwrap();
        let root_blend = dir.path().join("shots").join("main.blend");
        let lib_dir = dir.path().join("assets");
        let lib_blend = lib_dir.join("rig.blend");
        let tex_path = lib_dir.join("tex").join("albedo.png");
        std::fs::create_dir_all(root_blend.parent().unwrap()).unwrap();
        std::fs::create_dir_all(tex_path.parent().unwrap()).unwrap();
        std::fs::write(&lib_blend, b"BLENDER").unwrap();
        std::fs::write(&tex_path, b"png").unwrap();

        let mut eng = NativeEngine::new().unwrap();
        let img = eng.create(ba_core::dom::Kind::Image, "Albedo").unwrap();
        eng.set_image_filepath(img, "//tex/albedo.png").unwrap();
        let mut raw = eng.document().as_bytes().to_vec();
        let base = Blend::parse(&raw).unwrap();
        let (dna, header) = (base.dna(), base.header());
        let ptr_sz = header.pointer_size;
        let lib_sdna = dna.find("Library").unwrap();
        let lib_size = dna.structure(lib_sdna).unwrap().size;
        let lib_old = base.blocks().iter().map(|b| b.old).max().unwrap_or(0) + 0x2000;
        let mut lib_payload = vec![0u8; lib_size];
        let id_sdna = dna.find("ID").unwrap();
        let id_name = dna.field(id_sdna, "name").unwrap();
        let id_lib = dna.field(id_sdna, "lib").unwrap();
        write_cstr(&mut lib_payload[id_name.offset..id_name.offset + id_name.size], "LIrig.blend");
        let path_field = dna
            .field(lib_sdna, "filepath")
            .or_else(|| dna.field(lib_sdna, "name"))
            .unwrap();
        write_cstr(
            &mut lib_payload[path_field.offset..path_field.offset + path_field.size],
            "//../assets/rig.blend",
        );
        let mut inserted = Block {
            code: [b'L', b'I', 0, 0],
            old: lib_old,
            sdna: lib_sdna,
            count: 1,
            len: lib_size,
            start: 0,
        }
        .encode(header)
        .unwrap();
        inserted.extend_from_slice(&lib_payload);
        // Point Albedo's id.lib to lib_old.
        let im_start = base
            .block(base.ids("IM").find(|v| v.id_name() == "Albedo").unwrap().old())
            .unwrap()
            .start;
        let id_lib_off = id_lib.offset;
        let insert_at = base.blocks().iter().find(|b| b.code == *b"DNA1").unwrap().start
            - header.block_size();
        raw[im_start + id_lib_off..im_start + id_lib_off + ptr_sz]
            .copy_from_slice(&lib_old.to_le_bytes()[..ptr_sz]);
        raw.splice(insert_at..insert_at, inserted);
        let mut patched = NativeEngine::from_bytes(&raw).unwrap();
        patched
            .file_set_filepath(Some(root_blend.to_str().unwrap()))
            .unwrap();

        let found = scan(&patched, &root_blend, None).unwrap();
        let paths: Vec<&Path> = found.files.iter().map(|(_, p)| p.as_path()).collect();
        assert_eq!(paths, vec![normalize(tex_path).as_path()]);
    }

    #[test]
    fn overridden_linked_image_resolves_against_owning_library() {
        let dir = tempfile::tempdir().unwrap();
        let lib_dir = dir.path().join("assets");
        let lib_blend = lib_dir.join("prop.blend");
        let tex_path = lib_dir.join("tex").join("paint.png");
        std::fs::create_dir_all(tex_path.parent().unwrap()).unwrap();
        std::fs::write(&tex_path, b"png").unwrap();

        let mut master = NativeEngine::new().unwrap();
        let img = master.create(ba_core::dom::Kind::Image, "Paint").unwrap();
        master.set_image_filepath(img, "//tex/paint.png").unwrap();
        master.file_save_exact(&lib_blend).unwrap();

        let master_bytes = std::fs::read(&lib_blend).unwrap();
        let parsed = Blend::parse(&master_bytes).unwrap();
        let img_old = parsed
            .ids("IM")
            .find(|v| v.id_name() == "Paint")
            .unwrap()
            .old();

        // Unsaved shot session linking the image with Mode::Override.
        let mut shot = NativeEngine::new().unwrap();
        let lib_str = lib_blend.to_str().unwrap();
        shot.load_ids_with_source_path(
            &parsed,
            lib_str,
            lib_str,
            &[img_old],
            ba_blend::linker::Mode::Override,
        )
        .unwrap();

        let mut inputs = Inputs::default();
        inputs.imported(&shot).unwrap();
        inputs.verify_libraries().unwrap();
        inputs.verify_render().unwrap();
        let tracked: Vec<&Path> = inputs.paths().collect();
        assert_eq!(tracked, vec![normalize(tex_path).as_path()]);
    }

    fn insert_library_blocks(
        raw: &mut Vec<u8>,
        entries: &[(&str, u64, &str, u16, u64)],
    ) {
        let base = Blend::parse(raw).unwrap();
        let (dna, header) = (base.dna(), base.header());
        let ptr_sz = header.pointer_size;
        let lib_sdna = dna.find("Library").unwrap();
        let lib_size = dna.structure(lib_sdna).unwrap().size;
        let id_name = dna.field(dna.find("ID").unwrap(), "name").unwrap();
        let path_field = dna
            .field(lib_sdna, "filepath")
            .or_else(|| dna.field(lib_sdna, "name"))
            .unwrap();
        let flag_field = dna.field(lib_sdna, "flag");
        let archive_parent = dna.field(lib_sdna, "archive_parent_library").unwrap();

        let mut inserted = Vec::new();
        for &(id, old, path, flag, up) in entries {
            let mut payload = vec![0u8; lib_size];
            write_cstr(&mut payload[id_name.offset..id_name.offset + id_name.size], id);
            write_cstr(
                &mut payload[path_field.offset..path_field.offset + path_field.size],
                path,
            );
            if let Some(f) = flag_field {
                payload[f.offset..f.offset + f.size]
                    .copy_from_slice(&flag.to_le_bytes()[..f.size]);
            }
            payload[archive_parent.offset..archive_parent.offset + ptr_sz]
                .copy_from_slice(&up.to_le_bytes()[..ptr_sz]);
            let block = Block {
                code: *b"LI\0\0",
                old,
                sdna: lib_sdna,
                count: 1,
                len: lib_size,
                start: 0,
            };
            inserted.extend(block.encode(header).unwrap());
            inserted.extend(payload);
        }
        let at = base
            .blocks()
            .iter()
            .find(|b| b.code == *b"DNA1")
            .unwrap()
            .start
            - header.block_size();
        raw.splice(at..at, inserted);
    }

    #[test]
    fn archive_library_resolves_to_owner_and_linked_image_base() {
        let dir = tempfile::tempdir().unwrap();
        let shot = dir.path().join("shot.blend");
        let lib = dir.path().join("lib").join("mat.blend");
        let tex = dir.path().join("lib").join("tex").join("albedo.png");
        std::fs::create_dir_all(tex.parent().unwrap()).unwrap();
        std::fs::write(&lib, b"BLENDER").unwrap();
        std::fs::write(&tex, b"png").unwrap();

        let mut eng = NativeEngine::new().unwrap();
        let img = eng.create(ba_core::dom::Kind::Image, "Albedo").unwrap();
        eng.set_image_filepath(img, "//tex/albedo.png").unwrap();
        let mut raw = eng.document().as_bytes().to_vec();
        let (owner, archive, im_start, id_lib_off, ptr_sz) = {
            let base = Blend::parse(&raw).unwrap();
            let owner = base.blocks().iter().map(|b| b.old).max().unwrap_or(0) + 0x2000;
            let im = base.ids("IM").find(|v| v.id_name() == "Albedo").unwrap();
            let im_start = base.block(im.old()).unwrap().start;
            let id_lib = base
                .dna()
                .field(base.dna().find("ID").unwrap(), "lib")
                .unwrap();
            (
                owner,
                owner + 0x2000,
                im_start,
                id_lib.offset,
                base.header().pointer_size,
            )
        };
        raw[im_start + id_lib_off..im_start + id_lib_off + ptr_sz]
            .copy_from_slice(&archive.to_le_bytes()[..ptr_sz]);
        insert_library_blocks(
            &mut raw,
            &[
                ("LImat.blend", owner, "//lib/mat.blend", 0, 0),
                ("LImat.blend.001", archive, "//lib/mat.blend", 1, owner),
            ],
        );

        let mut patched = NativeEngine::from_bytes(&raw).unwrap();
        patched
            .file_set_filepath(Some(shot.to_str().unwrap()))
            .unwrap();
        assert_eq!(
            library_chain(patched.document(), archive).unwrap(),
            vec!["//lib/mat.blend".to_owned()]
        );
        assert_eq!(
            scan_libraries(&patched, &shot).unwrap(),
            BTreeSet::from([normalize(lib)])
        );
        let found = scan(&patched, &shot, None).unwrap();
        let paths: Vec<&Path> = found.files.iter().map(|(_, p)| p.as_path()).collect();
        assert_eq!(paths, vec![normalize(tex).as_path()]);

        let mut inputs = Inputs::default();
        inputs.rebase(&patched).unwrap();
        inputs.verify_libraries().unwrap();
        inputs.verify_render().unwrap();
    }

    #[test]
    fn archive_library_rejects_dangling_cyclic_and_nested_owners() {
        let base = NativeEngine::new().unwrap();
        let max_old = base
            .document()
            .blocks()
            .iter()
            .map(|b| b.old)
            .max()
            .unwrap_or(0);
        let a = max_old + 0x2000;
        let b = a + 0x2000;

        let mut dangling = base.document().as_bytes().to_vec();
        insert_library_blocks(
            &mut dangling,
            &[("LImat.blend.001", a, "//lib/mat.blend", 1, b)],
        );
        let dangling_file = Blend::parse(&dangling).unwrap();
        assert_eq!(
            library_chain(&dangling_file, a).unwrap_err(),
            "dangling library pointer"
        );

        let mut cyclic = base.document().as_bytes().to_vec();
        insert_library_blocks(
            &mut cyclic,
            &[
                ("LImat.blend", a, "//lib/mat.blend", 1, b),
                ("LImat.blend.001", b, "//lib/mat.blend", 1, a),
            ],
        );
        let cyclic_file = Blend::parse(&cyclic).unwrap();
        assert!(library_chain(&cyclic_file, a).unwrap_err().contains("circular"));

        let mut nested_archive = base.document().as_bytes().to_vec();
        insert_library_blocks(
            &mut nested_archive,
            &[
                ("LImat.blend", a, "//lib/mat.blend", 1, 0),
                ("LImat.blend.001", b, "//lib/mat.blend", 1, a),
            ],
        );
        let nested_file = Blend::parse(&nested_archive).unwrap();
        assert!(
            library_chain(&nested_file, b)
                .unwrap_err()
                .contains("nested archive")
        );
    }
}