//! Pure-Rust SDNA library append/link/override and library ID inspection.
//!
//! Merge copies a transitive closure of data-blocks from one blend into another,
//! remapping every SDNA pointer (including arrays of pointers and owning-ID-scoped
//! `DATA` addresses) without touching the target's existing blocks. Append makes
//! the copied IDs local; Link associates them with a real `Library` (`LI`) ID;
//! Override additionally creates local edits with real `IDOverrideLibrary` data.
//!
//! Inspect lists an ID's two-letter code, unprefixed name and asset metadata stored
//! in its `AssetMetaData` data-block, including catalog UUID/simple name and tags.

use crate::{Blend, Block, Dna, Endian, Error, Header, Result, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

/// How [`merge`] attaches copied data-blocks to the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Append editable local copies (no `id.lib`).
    Append,
    /// Link copies to a real `Library` (`LI`) datablock at the given path.
    Link,
    /// Link the originals and create local, editable overrides with `IDOverrideLibrary`.
    Override,
}

/// The merged blend bytes and the target addresses of the requested roots, in
/// the same order as the `roots` argument.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Merge {
    pub bytes: Vec<u8>,
    pub roots: Vec<u64>,
}

/// One listed ID datablock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// Block address in the inspected file.
    pub old: u64,
    /// ID name without its two-letter code prefix.
    pub name: String,
    /// Two-letter ID code (e.g. `OB`, `ME`, `MA`).
    pub code: String,
    /// The bpy.data collection name corresponding to `code` when known.
    pub plural: String,
    /// Raw `id.lib` Library address, zero for local IDs.
    pub library: u64,
    /// Alias of [`Entry::library`].
    pub lib: u64,
    /// Whether the ID has a non-null `id.lib` pointer.
    pub linked: bool,
    /// Whether the ID carries a non-null `asset_data` pointer.
    pub asset: bool,
    /// Alias of [`Entry::asset`].
    pub is_asset: bool,
    pub description: String,
    pub author: String,
    pub license: String,
    pub copyright: String,
    /// Asset catalog UUID formatted as Blender prints it (all zeroes when unset).
    pub catalog_id: String,
    /// Asset catalog simple name stored in the blend.
    pub catalog: String,
    /// Alias of [`Entry::catalog`].
    pub catalog_simple_name: String,
    pub tags: Vec<String>,
}

/// List ID datablocks in `file`. With `assets_only`, only IDs carrying real
/// `AssetMetaData` are returned. Library (`LI`) records are not data-block
/// library entries and are omitted.
pub fn inspect(file: &Blend<'_>, assets_only: bool) -> Vec<Entry> {
    let mut out = Vec::new();
    for block in file.blocks() {
        if block.code == *b"DATA" {
            continue;
        }
        let Some(id) = id_value(file, block) else {
            continue;
        };
        let full = id.string("name");
        if full.len() < 2 || !full.as_bytes()[..2].is_ascii() {
            continue;
        }
        let code = &full[..2];
        if code == "LI" {
            continue;
        }
        let name = &full[2..];
        if name.is_empty() {
            continue;
        }
        let library = id.ptr("lib");
        let meta_ptr = id.ptr("asset_data");
        let meta = if meta_ptr != 0 {
            id.get(meta_ptr)
                .filter(|value| value.ty() == "AssetMetaData")
                .or_else(|| {
                    id.follow("asset_data")
                        .filter(|value| value.ty() == "AssetMetaData")
                })
        } else {
            None
        };
        let asset = meta.is_some();
        if assets_only && !asset {
            continue;
        }
        let mut entry = Entry {
            old: block.old,
            name: name.to_owned(),
            code: code.to_owned(),
            plural: plural_for_code(code).to_owned(),
            library,
            lib: library,
            linked: library != 0,
            asset,
            is_asset: asset,
            description: String::new(),
            author: String::new(),
            license: String::new(),
            copyright: String::new(),
            catalog_id: ZERO_UUID.to_owned(),
            catalog: String::new(),
            catalog_simple_name: String::new(),
            tags: Vec::new(),
        };
        if let Some(meta) = meta {
            entry.description = meta.string("description").to_owned();
            entry.author = meta.string("author").to_owned();
            entry.license = meta.string("license").to_owned();
            entry.copyright = meta.string("copyright").to_owned();
            let simple = meta.string("catalog_simple_name").to_owned();
            entry.catalog_id = uuid_string(meta);
            entry.catalog = simple.clone();
            entry.catalog_simple_name = simple;
            let mut ptr = meta.ptr("tags.first");
            let mut seen = HashSet::new();
            while ptr != 0 && seen.insert(ptr) {
                let Some(tag) = meta.get(ptr).filter(|value| value.ty() == "AssetTag") else {
                    break;
                };
                let tag_name = tag.string("name");
                if !tag_name.is_empty() {
                    entry.tags.push(tag_name.to_owned());
                }
                ptr = tag.ptr("next");
            }
        }
        out.push(entry);
    }
    out
}

const ZERO_UUID: &str = "00000000-0000-0000-0000-000000000000";

/// One entry in blender_assets.cats.txt. Catalog paths are independent of
/// local filesystem paths and retain forward slashes on every host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Catalog {
    pub id: String,
    pub path: String,
    pub simple_name: String,
}

pub fn catalogs(library: &Path) -> Result<Vec<Catalog>> {
    let root = if library.is_dir() {
        library
    } else {
        library.parent().unwrap_or(Path::new("."))
    };
    let text = match std::fs::read_to_string(root.join("blender_assets.cats.txt")) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.into()),
    };
    let mut result = Vec::new();
    for line in text
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('#'))
    {
        if line == "VERSION 1" {
            continue;
        }
        if line.starts_with("VERSION") {
            return Err(Error::Invalid("unsupported catalog version"));
        }
        let mut fields = line.splitn(3, ':');
        let (Some(id), Some(path)) = (fields.next(), fields.next()) else {
            continue;
        };
        if path.is_empty()
            || id.len() != 36
            || !id.bytes().enumerate().all(|(i, c)| {
                if matches!(i, 8 | 13 | 18 | 23) {
                    c == b'-'
                } else {
                    c.is_ascii_hexdigit()
                }
            })
        {
            continue;
        }
        result.push(Catalog {
            id: id.to_ascii_lowercase(),
            path: path.to_owned(),
            simple_name: fields
                .next()
                .map_or_else(|| path.replace('/', "-"), str::to_owned),
        });
    }
    Ok(result)
}

fn uuid_string(meta: Value<'_>) -> String {
    let low = meta.int("catalog_id.time_low") as u32;
    let mid = meta.int("catalog_id.time_mid") as u16;
    let hi = meta.int("catalog_id.time_hi_and_version") as u16;
    let seq_hi = meta.int("catalog_id.clock_seq_hi_and_reserved") as u8;
    let seq_lo = meta.int("catalog_id.clock_seq_low") as u8;
    let node = meta
        .field("catalog_id.node")
        .and_then(|v| v.bytes().first_chunk::<6>())
        .copied()
        .unwrap_or_default();
    let mut id = format!("{low:08x}-{mid:04x}-{hi:04x}-{seq_hi:02x}{seq_lo:02x}-");
    use std::fmt::Write;
    for byte in node {
        let _ = write!(id, "{byte:02x}");
    }
    id
}

fn plural_for_code(code: &str) -> &'static str {
    match code {
        "AC" => "actions",
        "AR" => "armatures",
        "BR" => "brushes",
        "CA" => "cameras",
        "CF" => "cache_files",
        "CU" => "curves",
        "CV" => "hair_curves",
        "GP" => "grease_pencils",
        "GR" => "collections",
        "IM" => "images",
        "LA" => "lights",
        "LS" => "linestyles",
        "LT" => "lattices",
        "MA" => "materials",
        "MB" => "metaballs",
        "MC" => "movieclips",
        "ME" => "meshes",
        "MS" => "masks",
        "NT" => "node_groups",
        "OB" => "objects",
        "PA" => "particles",
        "PC" => "particle_settings",
        "PL" => "palettes",
        "PT" => "pointclouds",
        "SC" => "scenes",
        "SN" | "SR" => "screens",
        "SO" => "sounds",
        "SP" => "speakers",
        "TE" => "textures",
        "TX" => "texts",
        "VF" => "fonts",
        "VO" => "volumes",
        "WO" => "worlds",
        "WS" => "workspaces",
        _ => "",
    }
}

fn id_value<'a>(file: &'a Blend<'a>, block: &Block) -> Option<Value<'a>> {
    let value = Value::new(file, block, 0)?;
    let id = if value.ty() == "ID" {
        value
    } else {
        value.field("id")?
    };
    (id.ty() == "ID").then_some(id)
}

/// Merge data-blocks from `source` into `target`.
/// Merge a dependency closure. All addresses in a plan refer to block indices,
/// never bare serialized addresses: unrelated IDs may reuse DATA addresses.
pub fn merge(
    target: &Blend<'_>,
    source: &Blend<'_>,
    path: &str,
    roots: &[u64],
    mode: Mode,
) -> Result<Merge> {
    merge_with(target, source, path, path, roots, mode, |_| {
        Err(Error::Invalid("external library needs a resolver"))
    })
}

/// Load nested LI/ID references through the caller's file policy. `source_path`
/// is the actual source path; `stored_path` may be relative to the destination.
/// No filesystem access is performed by `merge` itself.
pub fn merge_with(
    target: &Blend<'_>,
    source: &Blend<'_>,
    source_path: &str,
    stored_path: &str,
    roots: &[u64],
    mode: Mode,
    mut read: impl FnMut(&str) -> Result<Vec<u8>>,
) -> Result<Merge> {
    let mut out = Output::new(target);
    let mut context = Context {
        read: &mut read,
        visiting: HashSet::new(),
        imported: HashMap::new(),
    };
    let roots = context.import(&mut out, source, source_path, stored_path, roots, mode)?;
    Ok(Merge {
        bytes: out.finish()?,
        roots,
    })
}

struct Context<'a> {
    read: &'a mut dyn FnMut(&str) -> Result<Vec<u8>>,
    visiting: HashSet<String>,
    imported: HashMap<(String, String), u64>,
}
fn stored_parent_dir(path: &str) -> &str {
    match path.rfind('/') {
        None => "",
        Some(0) => "/",
        Some(2) if path.starts_with("//") => "//",
        Some(i) => &path[..i],
    }
}

fn lexical_file_relative(from_file: &str, to_file: &str) -> Option<String> {
    let from = crate::linked::normalize_library_path(from_file);
    let to = crate::linked::normalize_library_path(to_file);
    if from.starts_with("//") || to.starts_with("//") {
        return None;
    }
    let absolute = |path: &str| path.starts_with('/') || path.as_bytes().get(1) == Some(&b':');
    if !absolute(from.as_str()) || !absolute(to.as_str()) {
        return None;
    }
    let from_dir = stored_parent_dir(&from);
    let from_parts: Vec<&str> = from_dir.split('/').filter(|s| !s.is_empty()).collect();
    let to_parts: Vec<&str> = to.split('/').filter(|s| !s.is_empty()).collect();
    if from_parts.first() != to_parts.first() {
        return None;
    }
    let common = from_parts
        .iter()
        .zip(&to_parts)
        .take_while(|(a, b)| a == b)
        .count();
    let mut parts: Vec<&str> = vec![".."; from_parts.len().saturating_sub(common)];
    parts.extend(to_parts.iter().skip(common).copied());
    if parts.is_empty() {
        return None;
    }
    Some(parts.join("/"))
}

fn nested_library_storage_path(
    current_stored: &str,
    current_source: &str,
    raw_lib: &str,
    resolved: &str,
) -> String {
    if !current_stored.starts_with("//") {
        return resolved.to_owned();
    }
    let rel = if let Some(rest) = raw_lib.strip_prefix("//") {
        rest.to_owned()
    } else if raw_lib.is_empty()
        || raw_lib.starts_with('/')
        || raw_lib.starts_with('\\')
        || raw_lib.as_bytes().get(1) == Some(&b':')
    {
        match lexical_file_relative(current_source, resolved) {
            Some(rel) => rel,
            None => return resolved.to_owned(),
        }
    } else {
        raw_lib.to_owned()
    };
    let base = stored_parent_dir(current_stored);
    let base = base.strip_prefix("//").unwrap_or(base);
    let base = if base == "/" || base == "." { "" } else { base };
    let joined = if base.is_empty() {
        rel
    } else {
        format!("{base}/{rel}")
    };
    let normalized = crate::linked::normalize_library_path(&format!("//{joined}"));
    if normalized == "//" {
        "//".to_owned()
    } else {
        normalized
    }
}

impl Context<'_> {
    fn import(
        &mut self,
        out: &mut Output<'_>,
        source: &Blend<'_>,
        source_path: &str,
        path: &str,
        roots: &[u64],
        mode: Mode,
    ) -> Result<Vec<u64>> {
        let target = out.file;
        if roots.is_empty() {
            return Ok(Vec::new());
        }
        if !self.visiting.insert(source_path.to_owned()) {
            return Err(Error::Invalid("cyclic library references"));
        }
        if source.header().pointer_size != target.header().pointer_size
            || source.header().endian != target.header().endian
        {
            return Err(Error::Invalid("incompatible blend pointer layout"));
        }
        let mut plan = Plan::new(source);
        let roots = roots
            .iter()
            .map(|old| plan.id(*old))
            .collect::<Result<Vec<_>>>()?;
        plan.collect(&roots)?;
        let is_override_data = |i: usize| -> bool {
            let block = &source.blocks()[i];
            block.code == *b"DATA"
                && block.sdna != 0
                && source
                    .dna()
                    .structure(block.sdna)
                    .is_some_and(|structure| structure.name == "IDOverrideLibrary")
        };
        let mut live_referenced: HashSet<usize> = plan.roots.clone();
        for (&i, relocs) in &plan.reloc {
            if is_override_data(i) {
                continue;
            }
            for &(_, dest) in relocs {
                if let Some(dep) = dest
                    && plan.owners.contains_key(&dep)
                {
                    live_referenced.insert(dep);
                }
            }
        }
        let mut linked = HashMap::new();
        let mut nested_raw: HashMap<String, String> = HashMap::new();
        let mut external = std::collections::BTreeMap::<String, Vec<(usize, String)>>::new();
        let libraries: HashMap<_, _> = source.libraries().map(|l| (l.old, l.path)).collect();
        for &i in plan.owners.keys() {
            let id = id_value(source, &source.blocks()[i])
                .ok_or(Error::Invalid("missing library ID"))?;
            let lib = id.ptr("lib");
            if lib != 0 {
                let lib_path = libraries
                    .get(&lib)
                    .ok_or(Error::Invalid("missing library for linked ID"))?;
                let resolved = crate::linked::resolve_library_path(Some(source_path), lib_path);
                nested_raw
                    .entry(resolved.clone())
                    .or_insert_with(|| lib_path.to_owned());
                external
                    .entry(resolved)
                    .or_default()
                    .push((i, plan.name(i)?.to_owned()));
            }
        }
        for (resolved, requests) in external {
            let mut missing = Vec::new();
            for (i, name) in requests {
                if let Some(&dest) = self.imported.get(&(resolved.clone(), name.clone())) {
                    linked.insert(i, dest);
                } else {
                    missing.push((i, name));
                }
            }
            if missing.is_empty() {
                continue;
            }
            let bytes = (self.read)(&resolved)?;
            let nested = Blend::parse(&bytes)?;
            let targets = missing
                .iter()
                .map(|(_, name)| {
                    let code = &name[..2];
                    let local = nested
                        .ids(code)
                        .find(|v| v.id_name() == &name[2..] && v.ptr("id.lib") == 0)
                        .map(|v| v.old());
                    local
                        .or_else(|| {
                            nested
                                .linked_ids()
                                .find(|l| l.code == code && l.name == name[2..])
                                .map(|l| l.old)
                        })
                        .ok_or(Error::Invalid("missing nested library dependency"))
                })
                .collect::<Result<Vec<_>>>()?;
            let raw_lib = nested_raw
                .get(&resolved)
                .map_or(resolved.as_str(), String::as_str);
            let nested_stored = nested_library_storage_path(path, source_path, raw_lib, &resolved);
            if mode == Mode::Override {
                let mut ov_missing = Vec::new();
                let mut ov_targets = Vec::new();
                let mut lk_missing = Vec::new();
                let mut lk_targets = Vec::new();
                for ((i, name), target) in missing.into_iter().zip(targets) {
                    if matches!(&name[..2], "OB" | "GR") && live_referenced.contains(&i) {
                        ov_missing.push((i, name));
                        ov_targets.push(target);
                    } else {
                        lk_missing.push((i, name));
                        lk_targets.push(target);
                    }
                }
                if !ov_targets.is_empty() {
                    let assigned = self.import(
                        out,
                        &nested,
                        &resolved,
                        &nested_stored,
                        &ov_targets,
                        Mode::Override,
                    )?;
                    for ((i, name), address) in ov_missing.into_iter().zip(assigned) {
                        self.imported.insert((resolved.clone(), name), address);
                        linked.insert(i, address);
                    }
                }
                if !lk_targets.is_empty() {
                    let assigned = self.import(
                        out,
                        &nested,
                        &resolved,
                        &nested_stored,
                        &lk_targets,
                        Mode::Link,
                    )?;
                    for ((i, name), address) in lk_missing.into_iter().zip(assigned) {
                        self.imported.insert((resolved.clone(), name), address);
                        linked.insert(i, address);
                    }
                }
            } else {
                let nested_mode = if mode == Mode::Append {
                    Mode::Append
                } else {
                    Mode::Link
                };
                let assigned = self.import(
                    out,
                    &nested,
                    &resolved,
                    &nested_stored,
                    &targets,
                    nested_mode,
                )?;
                for ((i, name), address) in missing.into_iter().zip(assigned) {
                    self.imported.insert((resolved.clone(), name), address);
                    linked.insert(i, address);
                }
            }
        }
        let external_ids = linked.clone();
        let library = if mode == Mode::Append {
            0
        } else {
            if path.trim().is_empty() || path.contains('\0') {
                return Err(Error::Invalid("invalid library path"));
            }
            let address = if let Some(&lib) = out.libraries.get(path) {
                lib
            } else {
                let addr = out.alloc()?;
                let sdna = out.ty("Library")?;
                let mut payload = vec![0; target.dna().structure(sdna).unwrap().size];
                let stem = Path::new(path)
                    .file_stem()
                    .and_then(|p| p.to_str())
                    .unwrap_or("Library");
                let name = out.unique(&format!("LI{stem}"))?;
                write_text_field(target.dna(), sdna, &mut payload, "id.name", &name)?;
                let field = if target.dna().field(sdna, "filepath").is_some() {
                    "filepath"
                } else {
                    "name"
                };
                write_text_field(target.dna(), sdna, &mut payload, field, path)?;
                write_int_field(
                    target.dna(),
                    sdna,
                    &mut payload,
                    "id.us",
                    1,
                    target.header().endian,
                )?;
                out.emit(*b"LI\0\0", addr, sdna, 1, &payload)?;
                out.libraries.insert(path.to_owned(), addr);
                addr
            };
            for &i in plan.owners.keys() {
                if linked.contains_key(&i) {
                    continue;
                }
                let id = plan.name(i)?;
                if let Some(&old) =
                    out.linked_ids
                        .get(&(address, id[..2].to_owned(), id[2..].to_owned()))
                {
                    linked.insert(i, old);
                }
            }
            address
        };
        let mapped = if mode == Mode::Override {
            let (linked_map, linked_copied) = plan.allocate(out, linked)?;
            let mut overrides: HashSet<usize> = HashSet::new();
            let mut local_seed = external_ids;
            for &owner in plan.owners.keys() {
                let source_local =
                    id_value(source, &source.blocks()[owner]).is_some_and(|id| id.ptr("lib") == 0);
                if source_local && plan.needs_local_override(owner) {
                    overrides.insert(owner);
                    continue;
                }
                for d in plan.group(owner) {
                    if let Some(&addr) = linked_map.get(&d) {
                        local_seed.insert(d, addr);
                    }
                }
            }
            let (local_map, local_copied) = plan.allocate_selected(out, &linked_map, &overrides)?;
            plan.emit(out, 0, &local_map, &local_copied, Some(&linked_map))?;
            plan.emit(out, library, &linked_map, &linked_copied, None)?;
            local_map
        } else {
            plan.copy(out, library, linked, None)?
        };
        let roots = roots.into_iter().map(|i| mapped[&i]).collect();
        self.visiting.remove(source_path);
        Ok(roots)
    }
}

struct Output<'a> {
    file: &'a Blend<'a>,
    used: HashSet<u64>,
    names: HashSet<String>,
    libraries: HashMap<String, u64>,
    linked_ids: HashMap<(u64, String, String), u64>,
    next: u64,
    bytes: Vec<u8>,
    insertion: usize,
}

impl<'a> Output<'a> {
    fn new(file: &'a Blend<'a>) -> Self {
        let insertion = file
            .blocks()
            .iter()
            .find(|b| b.code == *b"DNA1")
            .unwrap()
            .start
            - file.header().block_size();
        let names = file
            .blocks()
            .iter()
            .filter(|b| b.code != *b"DATA")
            .filter_map(|b| id_value(file, b))
            .filter(|id| id.ptr("lib") == 0)
            .map(|id| id.string("name").to_owned())
            .collect();
        let mut libraries = HashMap::new();
        for library in file.libraries() {
            libraries.entry(library.path).or_insert(library.old);
        }
        let mut linked_ids = HashMap::new();
        for linked in file.linked_ids() {
            if file.get(linked.old).is_some_and(|value| value.ty() == "ID") {
                continue;
            }
            linked_ids
                .entry((linked.library, linked.code, linked.name))
                .or_insert(linked.old);
        }
        Self {
            file,
            used: file.blocks().iter().map(|b| b.old).collect(),
            names,
            libraries,
            linked_ids,
            next: 0x10000,
            bytes: file.as_bytes()[..insertion].to_vec(),
            insertion,
        }
    }
    fn ty(&self, ty: &str) -> Result<usize> {
        self.file
            .dna()
            .find(ty)
            .ok_or(Error::Invalid("missing target SDNA structure"))
    }
    fn alloc(&mut self) -> Result<u64> {
        while !self.used.insert(self.next) {
            self.next = self
                .next
                .checked_add(8)
                .ok_or(Error::Invalid("address space exhausted"))?;
        }
        Ok(self.next)
    }
    fn unique(&mut self, name: &str) -> Result<String> {
        if self.names.insert(name.to_owned()) {
            return Ok(name.to_owned());
        }
        let stem = name
            .rsplit_once('.')
            .filter(|(_, s)| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()))
            .map_or(name, |(stem, _)| stem);
        let size = self
            .file
            .dna()
            .field(self.ty("ID")?, "name")
            .ok_or(Error::Invalid("missing ID name"))?
            .size;
        for i in 1..=self.names.len() + 1 {
            let suffix = format!(".{i:03}");
            let end =
                stem.floor_char_boundary(stem.len().min(size.saturating_sub(suffix.len() + 1)));
            let name = format!("{}{suffix}", &stem[..end]);
            if self.names.insert(name.clone()) {
                return Ok(name);
            }
        }
        Err(Error::Invalid("no free ID name"))
    }
    fn emit(
        &mut self,
        code: [u8; 4],
        old: u64,
        sdna: usize,
        count: usize,
        payload: &[u8],
    ) -> Result<()> {
        let block = Block {
            code,
            old,
            sdna,
            count,
            len: payload.len(),
            start: 0,
        };
        self.bytes.extend(block.encode(self.file.header())?);
        self.bytes.extend_from_slice(payload);
        Ok(())
    }
    fn finish(mut self) -> Result<Vec<u8>> {
        self.bytes
            .extend_from_slice(&self.file.as_bytes()[self.insertion..]);
        Ok(self.bytes)
    }
}

/// Each occurrence is classified by the SDNA declaration that points to it.
/// Only `**field` denotes a raw pointer table. Pixel and vertex data must
/// never be scanned as addresses, even if their bit patterns happen to match.
#[derive(Clone, Copy)]
struct Pointer {
    offset: usize,
    array: bool,
    global: bool,
    clear: bool,
}

fn pointers(dna: &Dna, sdna: usize, base: usize, output: &mut Vec<Pointer>) -> Result<()> {
    enum Step {
        Enter(usize, usize),
        Exit(usize),
        Emit(Pointer),
    }
    let mut stack = vec![Step::Enter(sdna, base)];
    let mut active = HashSet::new();
    while let Some(step) = stack.pop() {
        match step {
            Step::Exit(id) => {
                active.remove(&id);
            }
            Step::Emit(pointer) => output.push(pointer),
            Step::Enter(id, base) => {
                if !active.insert(id) {
                    return Err(Error::Invalid("SDNA nesting cycle"));
                }
                stack.push(Step::Exit(id));
                let st = dna.structure(id).ok_or(Error::Invalid("bad SDNA index"))?;
                for field in st.fields.iter().rev() {
                    let ty = dna.type_name(field.ty);
                    let member = dna.field_name(field);
                    if field.pointer {
                        let clear = st.name == "ID"
                            && matches!(
                                bare_ident(member),
                                "lib" | "next" | "prev" | "newid" | "orig_id" | "override_library"
                            );
                        let array = member.starts_with("**");
                        let global = ty == "ID"
                            || dna
                                .find(ty)
                                .and_then(|i| dna.field(i, "id"))
                                .is_some_and(|f| !f.pointer && dna.type_name(f.ty) == "ID");
                        for i in (0..field.count).rev() {
                            stack.push(Step::Emit(Pointer {
                                offset: base + field.offset + i * dna.pointer_size(),
                                array,
                                global,
                                clear,
                            }));
                        }
                    } else if let Some(sub) = dna.find(ty) {
                        let width = dna.type_size(field.ty);
                        if width == 0 {
                            continue;
                        }
                        for i in (0..field.count).rev() {
                            stack.push(Step::Enter(sub, base + field.offset + i * width));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

type CopyList = Vec<(usize, usize)>;

struct Plan<'a> {
    file: &'a Blend<'a>,
    // Global ID and per-owner DATA namespaces.
    ids: HashMap<u64, usize>,
    data: HashMap<(usize, u64), usize>,
    owners: std::collections::BTreeMap<usize, usize>,
    roots: HashSet<usize>,
    // Source block -> [(byte offset, destination block or null)].
    reloc: HashMap<usize, Vec<(usize, Option<usize>)>>,
    layouts: HashMap<usize, Vec<Pointer>>,
}

impl<'a> Plan<'a> {
    fn new(file: &'a Blend<'a>) -> Self {
        let mut ids = HashMap::new();
        let mut data = HashMap::new();
        let mut owner = 0;
        for (i, b) in file.blocks().iter().enumerate() {
            if b.code == *b"DATA" {
                if b.old != 0 {
                    data.insert((owner, b.old), i);
                }
            } else {
                owner = i;
                if b.old != 0 && id_value(file, b).is_some() {
                    ids.insert(b.old, i);
                }
            }
        }
        Self {
            file,
            ids,
            data,
            owners: Default::default(),
            roots: HashSet::new(),
            reloc: HashMap::new(),
            layouts: HashMap::new(),
        }
    }
    fn id(&self, old: u64) -> Result<usize> {
        self.ids
            .get(&old)
            .copied()
            .ok_or(Error::Invalid("unknown library ID"))
    }
    fn name(&self, i: usize) -> Result<&'a str> {
        let b = &self.file.blocks()[i];
        let id = id_value(self.file, b).ok_or(Error::Invalid("missing source ID"))?;
        let name = id.string("name");
        if name.len() <= 2
            || !name.as_bytes()[..2].is_ascii()
            || (id.ptr("lib") == 0 && name.as_bytes()[..2] != b.code[..2])
            || name.starts_with("LI")
        {
            return Err(Error::Invalid("invalid or unresolved library ID"));
        }
        Ok(name)
    }
    fn group(&self, owner: usize) -> std::ops::Range<usize> {
        let count = self.file.blocks()[owner + 1..]
            .iter()
            .take_while(|b| b.code == *b"DATA")
            .count();
        owner..owner + 1 + count
    }
    fn is_override_owner(&self, owner: usize) -> bool {
        let block = &self.file.blocks()[owner];
        match (block.code[0], block.code[1]) {
            (b'O', b'B')
            | (b'G', b'R')
            | (b'K', b'E')
            | (b'A', b'C')
            | (b'C', b'A')
            | (b'L', b'A') => true,
            (b'M', b'E') => {
                Value::new(self.file, block, 0).is_some_and(|value| value.ptr("key") != 0)
            }
            _ => false,
        }
    }
    fn needs_local_override(&self, owner: usize) -> bool {
        self.roots.contains(&owner) || self.is_override_owner(owner)
    }
    fn resolve(&self, owner: usize, addr: u64, global: bool) -> Option<usize> {
        let local = self.data.get(&(owner, addr));
        let global_id = self.ids.get(&addr);
        if global {
            global_id.or(local)
        } else {
            local.or(global_id)
        }
        .copied()
    }
    fn collect(&mut self, roots: &[usize]) -> Result<()> {
        let file = self.file;
        let h = file.header();
        let root_set: HashSet<usize> = roots.iter().copied().collect();
        self.roots = root_set.clone();
        let mut queue: VecDeque<_> = roots
            .iter()
            .map(|&i| {
                // Keep parented OB descendants under their topmost ancestor in `roots`
                // so a linked hierarchy shares one `IDOverrideLibrary.hierarchy_root`.
                let mut top = i;
                let mut seen = HashSet::new();
                while seen.insert(top) {
                    let b = &file.blocks()[top];
                    if b.code != *b"OB\0\0" {
                        break;
                    }
                    let Some(parent_addr) = Value::new(file, b, 0).map(|v| v.ptr("parent")) else {
                        break;
                    };
                    if parent_addr == 0 {
                        break;
                    }
                    let Some(&parent_idx) = self.ids.get(&parent_addr) else {
                        break;
                    };
                    if !root_set.contains(&parent_idx) {
                        break;
                    }
                    top = parent_idx;
                }
                (i, top)
            })
            .collect();
        let mut arrays = HashSet::new();
        while let Some((owner, root)) = queue.pop_front() {
            if self.owners.contains_key(&owner) {
                continue;
            }
            self.name(owner)?;
            self.owners.insert(owner, root);
            if id_value(file, &file.blocks()[owner]).is_some_and(|v| v.ptr("lib") != 0) {
                continue;
            }
            for i in self.group(owner) {
                let block = &file.blocks()[i];
                if block.sdna == 0 {
                    continue;
                }
                if let std::collections::hash_map::Entry::Vacant(entry) =
                    self.layouts.entry(block.sdna)
                {
                    let mut layout = Vec::new();
                    pointers(file.dna(), block.sdna, 0, &mut layout)?;
                    entry.insert(layout);
                }
                let width = block.len / block.count;
                for p in &self.layouts[&block.sdna] {
                    for n in 0..block.count {
                        let at = n * width + p.offset;
                        let src = file
                            .payload(block)
                            .get(at..at + h.pointer_size)
                            .ok_or(Error::Invalid("pointer outside block"))?;
                        let addr = read_ptr(src, h.pointer_size, h.endian);
                        if addr == 0 {
                            continue;
                        }
                        let dest = if p.clear {
                            None
                        } else {
                            self.resolve(owner, addr, p.global && !p.array)
                        };
                        self.reloc.entry(i).or_default().push((at, dest));
                        let Some(dest) = dest else { continue };
                        let target = &file.blocks()[dest];
                        if target.code != *b"DATA" {
                            queue.push_back((dest, root));
                        } else if p.array && target.sdna == 0 && arrays.insert(dest) {
                            if !target.len.is_multiple_of(h.pointer_size) {
                                return Err(Error::Invalid("truncated pointer array"));
                            }
                            for (k, word) in file
                                .payload(target)
                                .chunks_exact(h.pointer_size)
                                .enumerate()
                            {
                                let addr = read_ptr(word, h.pointer_size, h.endian);
                                if addr == 0 {
                                    continue;
                                }
                                let to = self
                                    .resolve(owner, addr, p.global)
                                    .ok_or(Error::Invalid("dangling library pointer array"))?;
                                if file.blocks()[to].code != *b"DATA" {
                                    queue.push_back((to, root));
                                }
                                self.reloc
                                    .entry(dest)
                                    .or_default()
                                    .push((k * h.pointer_size, Some(to)));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn allocate(
        &self,
        out: &mut Output<'_>,
        mut map: HashMap<usize, u64>,
    ) -> Result<(HashMap<usize, u64>, CopyList)> {
        let mut copied = Vec::new();
        for (&owner, &root) in &self.owners {
            if map.contains_key(&owner) {
                continue;
            }
            copied.push((owner, root));
            for i in self.group(owner) {
                map.insert(i, out.alloc()?);
            }
        }
        Ok((map, copied))
    }
    fn allocate_selected(
        &self,
        out: &mut Output<'_>,
        base: &HashMap<usize, u64>,
        selected: &HashSet<usize>,
    ) -> Result<(HashMap<usize, u64>, CopyList)> {
        let mut map = base.clone();
        let mut copied = Vec::new();
        for (&owner, &root) in &self.owners {
            if !selected.contains(&owner) {
                continue;
            }
            copied.push((owner, root));
            for i in self.group(owner) {
                map.insert(i, out.alloc()?);
            }
        }
        Ok((map, copied))
    }
    fn emit(
        &self,
        out: &mut Output<'_>,
        library: u64,
        map: &HashMap<usize, u64>,
        copied: &CopyList,
        overrides: Option<&HashMap<usize, u64>>,
    ) -> Result<()> {
        let h = out.file.header();
        let dna = out.file.dna();
        let mut checked = HashSet::new();
        let mut override_addrs = HashMap::new();
        let mut skip_layouts = HashMap::new();
        if overrides.is_some() {
            for &(owner, _) in copied {
                override_addrs.insert(owner, out.alloc()?);
            }
        }
        for &(owner, root) in copied {
            let override_addr = override_addrs.get(&owner).copied().unwrap_or(0);
            let skipped = override_payload_subgraph(self.file, owner, &mut skip_layouts);
            for i in self.group(owner) {
                if skipped.contains(&i) {
                    continue;
                }
                let b = &self.file.blocks()[i];
                let mut payload = self.file.payload(b).to_vec();
                let sdna = if b.sdna == 0 {
                    0
                } else {
                    compatible_type(self.file.dna(), dna, b.sdna, &mut checked)?
                };
                if let Some(reloc) = self.reloc.get(&i) {
                    for &(offset, dest) in reloc {
                        let addr = match dest {
                            Some(index) => *map
                                .get(&index)
                                .ok_or(Error::Invalid("missing library dependency"))?,
                            None => 0,
                        };
                        write_ptr(
                            &mut payload[offset..offset + h.pointer_size],
                            addr,
                            h.pointer_size,
                            h.endian,
                        );
                    }
                }
                if i == owner {
                    let source = self.name(owner)?;
                    let name = if library == 0 {
                        out.unique(source)?
                    } else {
                        source.to_owned()
                    };
                    write_text_field(dna, sdna, &mut payload, "id.name", &name)?;
                    write_ptr_field(dna, sdna, &mut payload, "id.lib", library, h)?;
                    if override_addr != 0 {
                        write_ptr_field(
                            dna,
                            sdna,
                            &mut payload,
                            "id.override_library",
                            override_addr,
                            h,
                        )?;
                    }
                    if library != 0 {
                        out.linked_ids
                            .entry((library, source[..2].to_owned(), source[2..].to_owned()))
                            .or_insert(map[&i]);
                    }
                }
                out.emit(b.code, map[&i], sdna, b.count, &payload)?;
            }
            if let Some(linked) = overrides {
                let payload = make_override_payload(dna, h, linked[&owner], map[&root])?;
                out.emit(
                    *b"DATA",
                    override_addr,
                    out.ty("IDOverrideLibrary")?,
                    1,
                    &payload,
                )?;
            }
        }
        Ok(())
    }
    fn copy(
        &self,
        out: &mut Output<'_>,
        library: u64,
        map: HashMap<usize, u64>,
        overrides: Option<&HashMap<usize, u64>>,
    ) -> Result<HashMap<usize, u64>> {
        let (map, copied) = self.allocate(out, map)?;
        self.emit(out, library, &map, &copied, overrides)?;
        Ok(map)
    }
}

fn compatible_type(
    src: &Dna,
    dst: &Dna,
    sdna: usize,
    checked: &mut HashSet<usize>,
) -> Result<usize> {
    let st = src
        .structure(sdna)
        .ok_or(Error::Invalid("bad source type"))?;
    let target = dst
        .find(&st.name)
        .ok_or(Error::Invalid("missing destination type"))?;
    if !checked.insert(sdna) {
        return Ok(target);
    }
    let other = dst.structure(target).unwrap();
    if st.size != other.size || st.fields.len() != other.fields.len() {
        return Err(Error::Invalid("incompatible SDNA"));
    }
    for (a, b) in st.fields.iter().zip(&other.fields) {
        if a.offset != b.offset
            || a.size != b.size
            || a.count != b.count
            || a.pointer != b.pointer
            || src.field_name(a) != dst.field_name(b)
            || src.type_name(a.ty) != dst.type_name(b.ty)
        {
            return Err(Error::Invalid("incompatible SDNA field"));
        }
        if !a.pointer
            && let Some(sub) = src.find(src.type_name(a.ty))
        {
            compatible_type(src, dst, sub, checked)?;
        }
    }
    Ok(target)
}
fn read_ptr(bytes: &[u8], _width: usize, _e: Endian) -> u64 {
    u64::from_le_bytes(bytes.try_into().unwrap())
}

fn write_ptr(dst: &mut [u8], value: u64, width: usize, _e: Endian) {
    dst.copy_from_slice(&value.to_le_bytes()[..width]);
}
fn bare_ident(name: &str) -> &str {
    name.trim_start_matches('*')
        .split('[')
        .next()
        .unwrap_or_default()
}
fn field_mut<'a>(
    dna: &Dna,
    mut sdna: usize,
    mut payload: &'a mut [u8],
    path: &str,
) -> Result<&'a mut [u8]> {
    let mut fields = path.split('.').peekable();
    while let Some(name) = fields.next() {
        let field = dna
            .field(sdna, name)
            .ok_or(Error::Invalid("missing SDNA field"))?;
        payload = payload
            .get_mut(field.offset..field.offset + field.size)
            .ok_or(Error::Invalid("field outside block"))?;
        if fields.peek().is_some() {
            if field.pointer {
                return Err(Error::Invalid("expected inline record"));
            }
            sdna = dna
                .find(dna.type_name(field.ty))
                .ok_or(Error::Invalid("missing inline type"))?;
        }
    }
    Ok(payload)
}
fn write_int_field(
    dna: &Dna,
    sdna: usize,
    dst: &mut [u8],
    path: &str,
    value: u64,
    e: Endian,
) -> Result<()> {
    let field = field_mut(dna, sdna, dst, path)?;
    if !matches!(field.len(), 1 | 2 | 4 | 8) {
        return Err(Error::Invalid("bad integer field"));
    }
    write_ptr(field, value, field.len(), e);
    Ok(())
}
fn write_ptr_field(
    dna: &Dna,
    sdna: usize,
    dst: &mut [u8],
    path: &str,
    value: u64,
    h: Header,
) -> Result<()> {
    let field = field_mut(dna, sdna, dst, path)?;
    if field.len() != h.pointer_size {
        return Err(Error::Invalid("bad pointer field"));
    }
    write_ptr(field, value, h.pointer_size, h.endian);
    Ok(())
}
fn write_text_field(dna: &Dna, sdna: usize, dst: &mut [u8], path: &str, text: &str) -> Result<()> {
    let field = field_mut(dna, sdna, dst, path)?;
    if text.len() >= field.len() || text.contains('\0') {
        return Err(Error::Invalid("invalid or oversized ID name/path"));
    }
    field.fill(0);
    field[..text.len()].copy_from_slice(text.as_bytes());
    Ok(())
}
fn make_override_payload(dna: &Dna, h: Header, reference: u64, root: u64) -> Result<Vec<u8>> {
    let sdna = dna
        .find("IDOverrideLibrary")
        .ok_or(Error::Invalid("missing IDOverrideLibrary"))?;
    let mut bytes = vec![0; dna.structure(sdna).unwrap().size];
    write_ptr_field(dna, sdna, &mut bytes, "reference", reference, h)?;
    write_ptr_field(dna, sdna, &mut bytes, "hierarchy_root", root, h)?;
    Ok(bytes)
}

fn block_group(file: &Blend<'_>, owner: usize) -> std::ops::Range<usize> {
    let count = file.blocks()[owner + 1..]
        .iter()
        .take_while(|b| b.code == *b"DATA")
        .count();
    owner..owner + 1 + count
}

fn field_slice<'a>(
    dna: &Dna,
    mut sdna: usize,
    mut payload: &'a [u8],
    path: &str,
) -> Option<&'a [u8]> {
    let mut fields = path.split('.').peekable();
    while let Some(name) = fields.next() {
        let field = dna.field(sdna, name)?;
        payload = payload.get(field.offset..field.offset + field.size)?;
        if fields.peek().is_some() {
            if field.pointer {
                return None;
            }
            sdna = dna.find(dna.type_name(field.ty))?;
        }
    }
    Some(payload)
}

/// Mask out all pointer fields and any embedded `ID` header inside `payload`
/// so two SDNA blocks can be compared purely by their authored non-pointer data.
fn normalize_block_for_diff(
    dna: &Dna,
    block: &Block,
    payload: &[u8],
    layouts: &mut HashMap<usize, Vec<Pointer>>,
) -> Vec<u8> {
    let mut out = payload.to_vec();
    if block.sdna == 0 || block.count == 0 {
        return out;
    }
    let ptrs = layouts.entry(block.sdna).or_insert_with(|| {
        let mut v = Vec::new();
        let _ = pointers(dna, block.sdna, 0, &mut v);
        v
    });
    let width = block.len / block.count;
    let ptr_size = dna.pointer_size();
    let id_range = dna.structure(block.sdna).and_then(|st| {
        if st.name == "ID" {
            Some((0usize, st.size))
        } else {
            dna.field(block.sdna, "id")
                .filter(|f| !f.pointer && dna.type_name(f.ty) == "ID")
                .map(|f| (f.offset, f.size))
        }
    });
    for n in 0..block.count {
        let base = n * width;
        if let Some((off, len)) = id_range
            && let Some(slice) = out.get_mut(base + off..base + off + len)
        {
            slice.fill(0);
        }
        for p in ptrs.iter() {
            if let Some(slice) = out.get_mut(base + p.offset..base + p.offset + ptr_size) {
                slice.fill(0);
            }
        }
    }
    out
}

/// Collect all `DATA` block indices inside `owner`'s group reachable from `root_addr`.
fn collect_data_subgraph(
    file: &Blend<'_>,
    owner: usize,
    root_addr: u64,
    layouts: &mut HashMap<usize, Vec<Pointer>>,
) -> Vec<usize> {
    if root_addr == 0 {
        return Vec::new();
    }
    let group = block_group(file, owner);
    let mut by_addr: HashMap<u64, usize> = HashMap::new();
    for idx in group.start + 1..group.end {
        let b = &file.blocks()[idx];
        if b.old != 0 {
            by_addr.insert(b.old, idx);
        }
    }
    let Some(&start_idx) = by_addr.get(&root_addr) else {
        return Vec::new();
    };
    let h = file.header();
    let dna = file.dna();
    let mut visited = HashSet::new();
    let mut order = Vec::new();
    let mut queue = VecDeque::new();
    visited.insert(start_idx);
    queue.push_back(start_idx);
    while let Some(idx) = queue.pop_front() {
        order.push(idx);
        let b = &file.blocks()[idx];
        if b.sdna == 0 || b.count == 0 {
            continue;
        }
        let ptrs = layouts.entry(b.sdna).or_insert_with(|| {
            let mut v = Vec::new();
            let _ = pointers(dna, b.sdna, 0, &mut v);
            v
        });
        let width = b.len / b.count;
        let payload = file.payload(b);
        for n in 0..b.count {
            for p in ptrs.iter() {
                let at = n * width + p.offset;
                let Some(src) = payload.get(at..at + h.pointer_size) else {
                    continue;
                };
                let addr = read_ptr(src, h.pointer_size, h.endian);
                if addr == 0 {
                    continue;
                }
                if let Some(&next) = by_addr.get(&addr)
                    && visited.insert(next)
                {
                    queue.push_back(next);
                }
            }
        }
    }
    order
}

const OB_INLINE_FIELDS: &[&str] = &[
    "loc",
    "dloc",
    "rot",
    "drot",
    "quat",
    "dquat",
    "rotAxis",
    "rotAngle",
    "drotAxis",
    "drotAngle",
    "rotmode",
    "scale",
    "size",
    "dscale",
    "obmat",
    "parentinv",
    "visibility_flag",
    "restrictflag",
    "partype",
    "parsubstr",
    "col",
    "empty_drawsize",
    "empty_drawtype",
    "pass_index",
];

fn nested_override_reference(
    source: &Blend<'_>,
    plan: &Plan<'_>,
    src_owner: usize,
    nested_addr_by_owner: &HashMap<usize, u64>,
) -> Option<(usize, u64)> {
    let ov_addr = Value::new(source, &source.blocks()[src_owner], 0)?.ptr("id.override_library");
    if ov_addr == 0 {
        return None;
    }
    let data_idx = plan
        .group(src_owner)
        .find(|&i| source.blocks()[i].code == *b"DATA" && source.blocks()[i].old == ov_addr)?;
    let ref_old = Value::new(source, &source.blocks()[data_idx], 0)?.ptr("reference");
    if ref_old == 0 {
        return None;
    }
    let ref_idx = *plan.ids.get(&ref_old)?;
    let ref_id = id_value(source, &source.blocks()[ref_idx])?;
    if ref_id.ptr("lib") == 0 {
        return None;
    }
    let target_ref_old = *nested_addr_by_owner.get(&ref_idx)?;
    (target_ref_old != 0).then_some((ref_idx, target_ref_old))
}

fn inherit_nested_override_fields(
    source: &Blend<'_>,
    source_pair: (usize, usize),
    target: &Blend<'_>,
    emitted_payloads: &HashMap<u64, (usize, Vec<u8>)>,
    target_by_old: &HashMap<u64, usize>,
    target_ref_old: u64,
    owner: (usize, &mut [u8]),
) -> Result<()> {
    let (source_owner_idx, source_ref_idx) = source_pair;
    let (owner_sdna, owner_payload) = owner;
    let owner_block = &source.blocks()[source_owner_idx];
    let ref_block = &source.blocks()[source_ref_idx];
    let owner_source = source.payload(owner_block);
    let ref_source = source.payload(ref_block);
    let (ref_sdna, ref_payload) =
        if let Some((sdna, payload)) = emitted_payloads.get(&target_ref_old) {
            (*sdna, payload.clone())
        } else if let Some(&idx) = target_by_old.get(&target_ref_old) {
            let block = &target.blocks()[idx];
            (block.sdna, target.payload(block).to_vec())
        } else {
            return Ok(());
        };
    for &field_path in OB_INLINE_FIELDS {
        let (Some(owner_bytes), Some(ref_bytes)) = (
            field_slice(source.dna(), owner_block.sdna, owner_source, field_path),
            field_slice(source.dna(), ref_block.sdna, ref_source, field_path),
        ) else {
            continue;
        };
        if owner_bytes != ref_bytes {
            continue;
        }
        let Some(new_bytes) = field_slice(target.dna(), ref_sdna, &ref_payload, field_path) else {
            continue;
        };
        if let Ok(dst) = field_mut(target.dna(), owner_sdna, owner_payload, field_path)
            && dst.len() == new_bytes.len()
        {
            dst.copy_from_slice(new_bytes);
        }
    }
    Ok(())
}

fn override_payload_subgraph(
    file: &Blend<'_>,
    owner: usize,
    layouts: &mut HashMap<usize, Vec<Pointer>>,
) -> HashSet<usize> {
    let Some(addr) = Value::new(file, &file.blocks()[owner], 0)
        .map(|value| value.ptr("id.override_library"))
        .filter(|&addr| addr != 0)
    else {
        return HashSet::new();
    };
    collect_data_subgraph(file, owner, addr, layouts)
        .into_iter()
        .collect()
}

fn data_subgraphs_equal(
    file: &Blend<'_>,
    owner_a: usize,
    root_a: u64,
    owner_b: usize,
    root_b: u64,
    layouts: &mut HashMap<usize, Vec<Pointer>>,
) -> bool {
    if root_a == 0 && root_b == 0 {
        return true;
    }
    if root_a == 0 || root_b == 0 {
        return false;
    }
    let sub_a = collect_data_subgraph(file, owner_a, root_a, layouts);
    let sub_b = collect_data_subgraph(file, owner_b, root_b, layouts);
    if sub_a.len() != sub_b.len() {
        return false;
    }
    let dna = file.dna();
    for (&ia, &ib) in sub_a.iter().zip(&sub_b) {
        let ba = &file.blocks()[ia];
        let bb = &file.blocks()[ib];
        if ba.sdna != bb.sdna || ba.count != bb.count || ba.len != bb.len {
            return false;
        }
        let na = normalize_block_for_diff(dna, ba, file.payload(ba), layouts);
        let nb = normalize_block_for_diff(dna, bb, file.payload(bb), layouts);
        if na != nb {
            return false;
        }
    }
    true
}

/// `(old_addr, sdna, count, payload)` for a relocated `DATA` block copy.
type ClonedDataBlock = (u64, usize, usize, Vec<u8>);

/// Copy a `DATA` block subgraph from `old_owner`'s group, allocating fresh non-colliding
/// addresses and relocating internal `DATA` pointers (plus optional global ID remaps).
fn clone_data_subgraph(
    file: &Blend<'_>,
    old_owner: usize,
    root_addr: u64,
    alloc: &mut impl FnMut() -> Result<u64>,
    id_remap: &HashMap<u64, u64>,
    layouts: &mut HashMap<usize, Vec<Pointer>>,
) -> Result<Option<(u64, Vec<ClonedDataBlock>)>> {
    let nodes = collect_data_subgraph(file, old_owner, root_addr, layouts);
    if nodes.is_empty() {
        return Ok(None);
    }
    let h = file.header();
    let dna = file.dna();
    let mut addr_map: HashMap<u64, u64> = HashMap::with_capacity(nodes.len());
    for &idx in &nodes {
        let old = file.blocks()[idx].old;
        addr_map.insert(old, alloc()?);
    }
    let mut emitted = Vec::with_capacity(nodes.len());
    for &idx in &nodes {
        let b = &file.blocks()[idx];
        let mut payload = file.payload(b).to_vec();
        if b.sdna != 0 && b.count != 0 {
            let ptrs = layouts.entry(b.sdna).or_insert_with(|| {
                let mut v = Vec::new();
                let _ = pointers(dna, b.sdna, 0, &mut v);
                v
            });
            let width = b.len / b.count;
            for n in 0..b.count {
                for p in ptrs.iter() {
                    let at = n * width + p.offset;
                    let Some(src) = payload.get(at..at + h.pointer_size) else {
                        continue;
                    };
                    let addr = read_ptr(src, h.pointer_size, h.endian);
                    if addr == 0 {
                        continue;
                    }
                    let mapped = addr_map
                        .get(&addr)
                        .copied()
                        .or_else(|| id_remap.get(&addr).copied());
                    if let Some(new_addr) = mapped {
                        write_ptr(
                            &mut payload[at..at + h.pointer_size],
                            new_addr,
                            h.pointer_size,
                            h.endian,
                        );
                    }
                }
            }
        }
        emitted.push((addr_map[&b.old], b.sdna, b.count, payload));
    }
    Ok(Some((addr_map[&root_addr], emitted)))
}

/// Collect `DATA` block indices inside `owner`'s group that are targeted by a `**field`
/// pointer-array declaration (e.g. `Mesh.mat` or `Object.mat`, where `sdna == 0` holds raw
/// 64-bit ID pointers rather than authored scalar/vertex bytes).
fn collect_pointer_array_blocks(
    file: &Blend<'_>,
    owner: usize,
    layouts: &mut HashMap<usize, Vec<Pointer>>,
) -> HashSet<usize> {
    let group = block_group(file, owner);
    let mut by_addr: HashMap<u64, usize> = HashMap::new();
    for idx in group.start + 1..group.end {
        let b = &file.blocks()[idx];
        if b.old != 0 {
            by_addr.insert(b.old, idx);
        }
    }
    let h = file.header();
    let dna = file.dna();
    let mut arrays = HashSet::new();
    for idx in group {
        let b = &file.blocks()[idx];
        if b.sdna == 0 || b.count == 0 {
            continue;
        }
        let ptrs = layouts.entry(b.sdna).or_insert_with(|| {
            let mut v = Vec::new();
            let _ = pointers(dna, b.sdna, 0, &mut v);
            v
        });
        let width = b.len / b.count;
        let payload = file.payload(b);
        for n in 0..b.count {
            for p in ptrs.iter().filter(|p| p.array) {
                let at = n * width + p.offset;
                let Some(src) = payload.get(at..at + h.pointer_size) else {
                    continue;
                };
                let addr = read_ptr(src, h.pointer_size, h.endian);
                if addr != 0
                    && let Some(&target_idx) = by_addr.get(&addr)
                    && file.blocks()[target_idx].sdna == 0
                {
                    arrays.insert(target_idx);
                }
            }
        }
    }
    arrays
}

/// Canonical linked identity for an address in a raw pointer table: local override IDs
/// resolve to their `IDOverrideLibrary.reference` so they compare equal to the linked
/// snapshot's pointer to the same datablock.
fn canonical_id_address(file: &Blend<'_>, addr: u64) -> Option<u64> {
    if addr == 0 {
        return None;
    }
    let value = file.get(addr)?;
    let id = if value.ty() == "ID" {
        value
    } else {
        value.field("id").filter(|id| id.ty() == "ID")?
    };
    let reference = id
        .follow("override_library")
        .map(|over| over.ptr("reference"))
        .unwrap_or(0);
    Some(if reference != 0 { reference } else { addr })
}

/// Compare two raw pointer-table blocks (e.g. `Mesh.mat`, `Curves.mat`, `Object.mat`)
/// by resolved target ID identity rather than relocated local vs linked addresses.
fn pointer_arrays_match(file: &Blend<'_>, ov_idx: usize, ref_idx: usize) -> bool {
    let h = file.header();
    let ov_payload = file.payload(&file.blocks()[ov_idx]);
    let ref_payload = file.payload(&file.blocks()[ref_idx]);
    if ov_payload.len() != ref_payload.len() || !ov_payload.len().is_multiple_of(h.pointer_size) {
        return false;
    }
    for (a, b) in ov_payload
        .chunks_exact(h.pointer_size)
        .zip(ref_payload.chunks_exact(h.pointer_size))
    {
        let va = read_ptr(a, h.pointer_size, h.endian);
        let vb = read_ptr(b, h.pointer_size, h.endian);
        if va == vb {
            continue;
        }
        if (va == 0) != (vb == 0) {
            return false;
        }
        match (
            canonical_id_address(file, va),
            canonical_id_address(file, vb),
        ) {
            (Some(ca), Some(cb)) if ca == cb => {}
            // Non-ID DATA targets are relocated per copy; preserve prior opaque handling.
            (None, None) => {}
            _ => return false,
        }
    }
    true
}

/// Check whether a local override data ID (`ME`, `MA`, `NT`, `CA`, `LA`, etc.) was
/// locally modified compared to its stored linked reference snapshot `ref_owner`.
fn is_override_locally_modified(
    file: &Blend<'_>,
    ov_owner: usize,
    ref_owner: usize,
    layouts: &mut HashMap<usize, Vec<Pointer>>,
) -> bool {
    let ov_block = &file.blocks()[ov_owner];
    let ref_block = &file.blocks()[ref_owner];
    let Some(ov_val) = Value::new(file, ov_block, 0) else {
        return true;
    };
    if let Some(over) = ov_val.follow("id.override_library")
        && over.ptr("properties.first") != 0
    {
        return true;
    }
    if ov_block.sdna != ref_block.sdna
        || ov_block.count != ref_block.count
        || ov_block.len != ref_block.len
    {
        return true;
    }
    let dna = file.dna();
    let na = normalize_block_for_diff(dna, ov_block, file.payload(ov_block), layouts);
    let nb = normalize_block_for_diff(dna, ref_block, file.payload(ref_block), layouts);
    if na != nb {
        return true;
    }
    let ov_ptr = ov_val.ptr("id.override_library");
    let skip: HashSet<usize> = collect_data_subgraph(file, ov_owner, ov_ptr, layouts)
        .into_iter()
        .collect();
    let ov_ptr_arrays = collect_pointer_array_blocks(file, ov_owner, layouts);
    let ref_ptr_arrays = collect_pointer_array_blocks(file, ref_owner, layouts);
    let ov_group = block_group(file, ov_owner);
    let ref_group = block_group(file, ref_owner);
    let ov_data: Vec<usize> = (ov_group.start + 1..ov_group.end)
        .filter(|idx| !skip.contains(idx))
        .collect();
    let ref_data: Vec<usize> = (ref_group.start + 1..ref_group.end).collect();
    if ov_data.len() != ref_data.len() {
        return true;
    }
    for (&ia, &ib) in ov_data.iter().zip(&ref_data) {
        let ba = &file.blocks()[ia];
        let bb = &file.blocks()[ib];
        if ba.sdna != bb.sdna || ba.count != bb.count || ba.len != bb.len {
            return true;
        }
        // Raw pointer tables (e.g. `Mesh.mat`) store relocated local vs linked ID addresses;
        // compare their resolved target identity so material-slot edits are preserved.
        if ov_ptr_arrays.contains(&ia) && ref_ptr_arrays.contains(&ib) {
            if !pointer_arrays_match(file, ia, ib) {
                return true;
            }
            continue;
        }
        let na = normalize_block_for_diff(dna, ba, file.payload(ba), layouts);
        let nb = normalize_block_for_diff(dna, bb, file.payload(bb), layouts);
        if na != nb {
            return true;
        }
    }
    false
}

/// Reload all reachable linked `Library` (`LI`) datablocks from disk relative to `doc_path`
/// and resync local `IDOverrideLibrary` datablocks against the fresh masters while preserving
/// local override edits (transforms, animation data, visibility, custom properties, etc.).
///
/// Returns `Ok(None)` when `target` contains no linked libraries or none could be opened.
pub fn reload_libraries(target: &Blend<'_>, doc_path: &Path) -> Result<Option<Vec<u8>>> {
    let doc_canon = std::fs::canonicalize(doc_path).ok();
    reload_libraries_with(target, Some(doc_path), |resolved| {
        if let Some(ref dc) = doc_canon
            && std::fs::canonicalize(resolved).ok().as_ref() == Some(dc)
        {
            return Ok(None);
        }
        match std::fs::read(resolved) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(Error::Io(err)),
        }
    })
}

type SourceKey = (String, String);
type LinkedLibKey = (u64, String, String);
type OverrideEntry = (usize, usize, String, String);
type HierarchyKey = (u64, u64);

/// Reload reachable linked libraries using a caller-supplied file loader `read`.
/// Returning `Ok(None)` from `read` skips an unavailable library gracefully.
pub fn reload_libraries_with(
    target: &Blend<'_>,
    doc_path: Option<&Path>,
    mut read: impl FnMut(&str) -> Result<Option<Vec<u8>>>,
) -> Result<Option<Vec<u8>>> {
    let libs: Vec<_> = target.libraries().collect();
    if libs.is_empty() {
        return Ok(None);
    }
    let doc_str = doc_path.and_then(|p| p.to_str());
    let mut loaded_libs: Vec<(u64, String, Vec<u8>)> = Vec::new();
    for lib in &libs {
        let resolved = crate::linked::resolve_library_path(doc_str, &lib.path);
        if resolved.is_empty() {
            continue;
        }
        if let Some(bytes) = read(&resolved)? {
            loaded_libs.push((lib.old, resolved, bytes));
        }
    }
    if loaded_libs.is_empty() {
        return Ok(None);
    }

    let h = target.header();
    let dna = target.dna();

    let mut parsed_libs: Vec<(u64, String, Blend<'_>)> = Vec::new();
    for (lib_old, resolved, bytes) in &loaded_libs {
        let src = Blend::parse(bytes)?;
        if src.header().pointer_size != h.pointer_size || src.header().endian != h.endian {
            return Err(Error::Invalid(
                "linked library has incompatible blend pointer layout",
            ));
        }
        parsed_libs.push((*lib_old, resolved.clone(), src));
    }
    if parsed_libs.is_empty() {
        return Ok(None);
    }

    let mut target_lib_by_resolved: HashMap<String, u64> = HashMap::new();
    for lib in &libs {
        let resolved = crate::linked::resolve_library_path(doc_str, &lib.path);
        if !resolved.is_empty() {
            target_lib_by_resolved.entry(resolved).or_insert(lib.old);
        }
    }

    let mut linked_by_lib: HashMap<u64, Vec<(String, String, usize)>> = HashMap::new();
    let mut linked_key_to_idx: HashMap<LinkedLibKey, usize> = HashMap::new();
    let mut linked_owner_by_addr: HashMap<u64, (u64, usize)> = HashMap::new();
    for (i, b) in target.blocks().iter().enumerate() {
        if b.code == *b"DATA" {
            continue;
        }
        let Some(id) = id_value(target, b) else {
            continue;
        };
        let lib_ptr = id.ptr("lib");
        if lib_ptr == 0 {
            continue;
        }
        let full = id.string("name");
        if full.len() <= 2 || !full.as_bytes()[..2].is_ascii() {
            continue;
        }
        let code = full[..2].to_owned();
        let name = full[2..].to_owned();
        linked_by_lib
            .entry(lib_ptr)
            .or_default()
            .push((code.clone(), name.clone(), i));
        linked_key_to_idx.entry((lib_ptr, code, name)).or_insert(i);
        linked_owner_by_addr.insert(b.old, (lib_ptr, i));
    }
    let mut overrides_by_hierarchy: HashMap<HierarchyKey, Vec<OverrideEntry>> = HashMap::new();
    for (i, b) in target.blocks().iter().enumerate() {
        if b.code == *b"DATA" {
            continue;
        }
        let Some(id) = id_value(target, b) else {
            continue;
        };
        if id.ptr("lib") != 0 {
            continue;
        }
        let Some(over) = id.follow("override_library") else {
            continue;
        };
        let ref_addr = over.ptr("reference");
        let Some(&(lib_old, ref_idx)) = linked_owner_by_addr.get(&ref_addr) else {
            continue;
        };
        let ref_id = id_value(target, &target.blocks()[ref_idx]);
        let Some(ref_id) = ref_id else {
            continue;
        };
        let ref_full = ref_id.string("name");
        if ref_full.len() <= 2 {
            continue;
        }
        let hier = over.ptr("hierarchy_root");
        let root_key = if hier != 0 { hier } else { b.old };
        overrides_by_hierarchy
            .entry((lib_old, root_key))
            .or_default()
            .push((
                i,
                ref_idx,
                ref_full[..2].to_owned(),
                ref_full[2..].to_owned(),
            ));
    }
    let mut override_hier_by_key: HashMap<LinkedLibKey, Vec<HierarchyKey>> = HashMap::new();
    for (&hk, entries) in &overrides_by_hierarchy {
        for (_, _, code, name) in entries {
            override_hier_by_key
                .entry((hk.0, code.clone(), name.clone()))
                .or_default()
                .push(hk);
        }
    }
    for hks in override_hier_by_key.values_mut() {
        hks.sort_unstable();
        hks.dedup();
    }

    let mut target_by_old: HashMap<u64, usize> = HashMap::new();
    for (i, b) in target.blocks().iter().enumerate() {
        if b.code != *b"DATA" && b.old != 0 {
            target_by_old.entry(b.old).or_insert(i);
        }
    }

    let mut used: HashSet<u64> = target.blocks().iter().map(|b| b.old).collect();
    let mut next_addr: u64 = 0x10000;
    let mut alloc = || -> Result<u64> {
        while !used.insert(next_addr) {
            next_addr = next_addr
                .checked_add(8)
                .ok_or(Error::Invalid("address space exhausted"))?;
        }
        Ok(next_addr)
    };

    let mut replaced_target_owners: HashSet<usize> = HashSet::new();
    let mut removed_target_owners: HashSet<usize> = HashSet::new();
    let mut removed_id_addrs: HashSet<u64> = HashSet::new();
    let mut override_blocks_out: Vec<u8> = Vec::new();
    let mut linked_blocks_out: Vec<u8> = Vec::new();
    let mut target_layouts: HashMap<usize, Vec<Pointer>> = HashMap::new();
    let mut target_block_edits: HashMap<usize, Vec<u8>> = HashMap::new();
    let mut group_data_out: HashMap<usize, Vec<u8>> = HashMap::new();
    // (new object target address, parent target address, hierarchy fallback anchor)
    let mut new_object_links: Vec<(u64, u64, u64)> = Vec::new();
    let mut emitted_payloads: HashMap<u64, (usize, Vec<u8>)> = HashMap::new();
    let mut any_reloaded = false;

    let emit_block = |buf: &mut Vec<u8>,
                      code: [u8; 4],
                      old: u64,
                      sdna: usize,
                      count: usize,
                      payload: &[u8]|
     -> Result<()> {
        let block = Block {
            code,
            old,
            sdna,
            count,
            len: payload.len(),
            start: 0,
        };
        buf.extend(block.encode(h)?);
        buf.extend_from_slice(payload);
        Ok(())
    };

    // Detect target linked IDs and local overrides whose master ID disappeared from a
    // successfully parsed library. Missing libraries never enter `parsed_libs`; corrupt ones fail above.
    let mut source_local_keys_by_lib: HashMap<u64, HashSet<SourceKey>> = HashMap::new();
    for (lib_old, _, source) in &parsed_libs {
        let mut keys = HashSet::new();
        for b in source.blocks() {
            if b.code == *b"DATA" {
                continue;
            }
            let Some(id) = id_value(source, b) else {
                continue;
            };
            if id.ptr("lib") != 0 {
                continue;
            }
            let full = id.string("name");
            if full.len() > 2 && full.as_bytes()[..2].is_ascii() {
                keys.insert((full[..2].to_owned(), full[2..].to_owned()));
            }
        }
        source_local_keys_by_lib.insert(*lib_old, keys);
    }
    for (lib_old, _, _) in &parsed_libs {
        let Some(keys) = source_local_keys_by_lib.get(lib_old) else {
            continue;
        };
        let mut stale_refs: HashSet<usize> = HashSet::new();
        if let Some(entries) = linked_by_lib.get(lib_old) {
            for (code, name, t_idx) in entries {
                if !keys.contains(&(code.clone(), name.clone())) {
                    stale_refs.insert(*t_idx);
                }
            }
        }
        for (&(l, _), entries) in &overrides_by_hierarchy {
            if l != *lib_old {
                continue;
            }
            for &(t_ov_idx, t_ref_idx, ref code, ref name) in entries {
                if (stale_refs.contains(&t_ref_idx)
                    || !keys.contains(&(code.clone(), name.clone())))
                    && removed_target_owners.insert(t_ov_idx)
                {
                    removed_id_addrs.insert(target.blocks()[t_ov_idx].old);
                    any_reloaded = true;
                }
            }
        }
        for &t_idx in &stale_refs {
            if removed_target_owners.insert(t_idx) {
                removed_id_addrs.insert(target.blocks()[t_idx].old);
                any_reloaded = true;
            }
        }
    }

    let id_name_size = dna
        .field(
            dna.find("ID")
                .ok_or(Error::Invalid("missing ID structure"))?,
            "name",
        )
        .ok_or(Error::Invalid("missing ID name"))?
        .size;
    let mut local_names: HashSet<String> = target
        .blocks()
        .iter()
        .filter(|b| b.code != *b"DATA")
        .filter_map(|b| id_value(target, b))
        .filter(|id| id.ptr("lib") == 0)
        .map(|id| id.string("name").to_owned())
        .collect();

    for (lib_old, resolved_lib, source) in &parsed_libs {
        let mut source_local_by_key: HashMap<SourceKey, usize> = HashMap::new();
        let mut source_by_old: HashMap<u64, usize> = HashMap::new();
        for (idx, b) in source.blocks().iter().enumerate() {
            if b.code == *b"DATA" {
                continue;
            }
            let Some(id) = id_value(source, b) else {
                continue;
            };
            let full = id.string("name");
            source_by_old.insert(b.old, idx);
            if id.ptr("lib") == 0 && full.len() > 2 && full.as_bytes()[..2].is_ascii() {
                source_local_by_key
                    .entry((full[..2].to_owned(), full[2..].to_owned()))
                    .or_insert(idx);
            }
        }
        let mut existing_linked_keys: HashSet<SourceKey> = HashSet::new();
        let mut matched_roots: Vec<usize> = Vec::new();
        if let Some(entries) = linked_by_lib.get(lib_old) {
            for (code, name, t_idx) in entries {
                if removed_target_owners.contains(t_idx) {
                    continue;
                }
                existing_linked_keys.insert((code.clone(), name.clone()));
                if let Some(&src_idx) = source_local_by_key.get(&(code.clone(), name.clone()))
                    && !matched_roots.contains(&src_idx)
                {
                    matched_roots.push(src_idx);
                }
            }
        }

        // Discover source-local OB descendants newly parented under an already linked
        // object in this library.
        let mut new_children_by_hier: HashMap<HierarchyKey, Vec<usize>> = HashMap::new();
        let mut new_link_children: Vec<(usize, usize)> = Vec::new();
        let mut new_roots: Vec<usize> = Vec::new();
        for (src_idx, b) in source.blocks().iter().enumerate() {
            if b.code != *b"OB\0\0" {
                continue;
            }
            let Some(id) = id_value(source, b) else {
                continue;
            };
            if id.ptr("lib") != 0 {
                continue;
            }
            let full = id.string("name");
            if full.len() <= 2 || !full.as_bytes()[..2].is_ascii() {
                continue;
            }
            let key = (full[..2].to_owned(), full[2..].to_owned());
            if key.0 != "OB" || existing_linked_keys.contains(&key) {
                continue;
            }
            let mut cur = src_idx;
            let mut seen = HashSet::new();
            let mut ancestor = None;
            let mut override_hier: Option<Vec<HierarchyKey>> = None;
            while seen.insert(cur) {
                let parent_addr = Value::new(source, &source.blocks()[cur], 0)
                    .map(|value| value.ptr("parent"))
                    .unwrap_or(0);
                if parent_addr == 0 {
                    break;
                }
                let Some(&parent_idx) = source_by_old.get(&parent_addr) else {
                    break;
                };
                let Some(parent_id) = id_value(source, &source.blocks()[parent_idx]) else {
                    break;
                };
                let prefix = parent_id.string("name");
                if prefix.len() <= 2 || !prefix.as_bytes()[..2].is_ascii() {
                    break;
                }
                let pkey = (prefix[..2].to_owned(), prefix[2..].to_owned());
                if existing_linked_keys.contains(&pkey) {
                    ancestor = Some(parent_idx);
                    override_hier = override_hier_by_key
                        .get(&(*lib_old, pkey.0.clone(), pkey.1.clone()))
                        .cloned();
                    break;
                }
                if source.blocks()[parent_idx].code != *b"OB\0\0" || parent_id.ptr("lib") != 0 {
                    break;
                }
                cur = parent_idx;
            }
            let Some(ancestor_idx) = ancestor else {
                continue;
            };
            if let Some(hks) = override_hier {
                for hk in hks {
                    new_children_by_hier.entry(hk).or_default().push(src_idx);
                }
            } else {
                new_link_children.push((src_idx, ancestor_idx));
            }
            new_roots.push(src_idx);
        }
        new_roots.sort_unstable();
        new_roots.dedup();
        for children in new_children_by_hier.values_mut() {
            children.sort_unstable();
            children.dedup();
        }
        new_link_children.sort_unstable();
        new_link_children.dedup();
        for &root in &new_roots {
            if !matched_roots.contains(&root) {
                matched_roots.push(root);
            }
        }
        matched_roots.sort_unstable();
        matched_roots.dedup();
        if matched_roots.is_empty() {
            continue;
        }

        let mut plan = Plan::new(source);
        plan.collect(&matched_roots)?;
        let mut checked = HashSet::new();
        let mut source_layouts: HashMap<usize, Vec<Pointer>> = HashMap::new();
        let source_lib_paths: HashMap<u64, String> =
            source.libraries().map(|l| (l.old, l.path)).collect();
        let mut nested_addr_by_owner: HashMap<usize, u64> = HashMap::new();
        for &src_owner in plan.owners.keys() {
            let Some(id) = id_value(source, &source.blocks()[src_owner]) else {
                continue;
            };
            let src_lib_ptr = id.ptr("lib");
            if src_lib_ptr == 0 {
                continue;
            }
            let Some(raw) = source_lib_paths.get(&src_lib_ptr) else {
                continue;
            };
            let resolved = crate::linked::resolve_library_path(Some(resolved_lib.as_str()), raw);
            let full = plan.name(src_owner)?;
            let key = (full[..2].to_owned(), full[2..].to_owned());
            let addr = target_lib_by_resolved
                .get(&resolved)
                .and_then(|tlib| linked_key_to_idx.get(&(*tlib, key.0.clone(), key.1.clone())))
                .filter(|&&idx| !removed_target_owners.contains(&idx))
                .map_or(0, |&idx| target.blocks()[idx].old);
            nested_addr_by_owner.insert(src_owner, addr);
        }

        let mut linked_map: HashMap<usize, u64> = nested_addr_by_owner.clone();
        let mut emit_linked: Vec<usize> = Vec::new();
        for &src_owner in plan.owners.keys() {
            if nested_addr_by_owner.contains_key(&src_owner) {
                continue;
            }
            let full = plan.name(src_owner)?;
            let key = (full[..2].to_owned(), full[2..].to_owned());
            let owner_addr = if let Some(&t_idx) = linked_key_to_idx.get(&(*lib_old, key.0, key.1))
                && !removed_target_owners.contains(&t_idx)
            {
                replaced_target_owners.insert(t_idx);
                target.blocks()[t_idx].old
            } else {
                alloc()?
            };
            linked_map.insert(src_owner, owner_addr);
            for d in plan.group(src_owner).skip(1) {
                linked_map.insert(d, alloc()?);
            }
            emit_linked.push(src_owner);
        }

        // Emit fresh linked reference blocks only for source-local IDs.
        for &src_owner in &emit_linked {
            let skipped = override_payload_subgraph(source, src_owner, &mut source_layouts);
            let nested_ref =
                nested_override_reference(source, &plan, src_owner, &nested_addr_by_owner);
            for i in plan.group(src_owner) {
                if skipped.contains(&i) {
                    continue;
                }
                let b = &source.blocks()[i];
                let mut payload = source.payload(b).to_vec();
                let sdna = if b.sdna == 0 {
                    0
                } else {
                    compatible_type(source.dna(), dna, b.sdna, &mut checked)?
                };
                if let Some(reloc) = plan.reloc.get(&i) {
                    for &(offset, dest) in reloc {
                        let addr = match dest {
                            Some(index) => *linked_map
                                .get(&index)
                                .ok_or(Error::Invalid("missing library dependency"))?,
                            None => 0,
                        };
                        write_ptr(
                            &mut payload[offset..offset + h.pointer_size],
                            addr,
                            h.pointer_size,
                            h.endian,
                        );
                    }
                }
                if i == src_owner {
                    let src_name = plan.name(src_owner)?;
                    write_text_field(dna, sdna, &mut payload, "id.name", src_name)?;
                    write_ptr_field(dna, sdna, &mut payload, "id.lib", *lib_old, h)?;
                }
                if i == src_owner
                    && let Some((source_ref_idx, target_ref_old)) = nested_ref
                {
                    inherit_nested_override_fields(
                        source,
                        (src_owner, source_ref_idx),
                        target,
                        &emitted_payloads,
                        &target_by_old,
                        target_ref_old,
                        (sdna, &mut payload),
                    )?;
                }
                emit_block(
                    &mut linked_blocks_out,
                    b.code,
                    linked_map[&i],
                    sdna,
                    b.count,
                    &payload,
                )?;
                if b.code != *b"DATA" {
                    emitted_payloads.insert(linked_map[&i], (sdna, payload));
                }
            }
        }

        for &(src_child, ancestor_idx) in &new_link_children {
            let Some(&object) = linked_map.get(&src_child) else {
                continue;
            };
            let parent = Value::new(source, &source.blocks()[src_child], 0)
                .map(|value| value.ptr("parent"))
                .and_then(|addr| plan.ids.get(&addr).copied())
                .and_then(|pidx| linked_map.get(&pidx).copied())
                .unwrap_or(0);
            let fallback = linked_map.get(&ancestor_idx).copied().unwrap_or(parent);
            if parent != 0 {
                new_object_links.push((object, parent, fallback));
            }
        }

        // Resync every local override hierarchy referencing this library.
        let mut hier_keys: Vec<HierarchyKey> = overrides_by_hierarchy
            .keys()
            .copied()
            .filter(|(l, _)| l == lib_old)
            .collect();
        hier_keys.sort_unstable();
        let is_live_entry = |t_ov_idx: usize, t_ref_idx: usize| {
            !removed_target_owners.contains(&t_ov_idx)
                && !removed_target_owners.contains(&t_ref_idx)
        };
        let mut lib_ov_by_name: HashMap<SourceKey, Vec<u64>> = HashMap::new();
        for &hk in &hier_keys {
            for &(t_ov_idx, t_ref_idx, ref code, ref name) in &overrides_by_hierarchy[&hk] {
                if !is_live_entry(t_ov_idx, t_ref_idx) {
                    continue;
                }
                lib_ov_by_name
                    .entry((code.clone(), name.clone()))
                    .or_default()
                    .push(target.blocks()[t_ov_idx].old);
            }
        }
        let mut src_local_by_name: HashMap<SourceKey, usize> = HashMap::new();
        for &src_owner in plan.owners.keys() {
            if nested_addr_by_owner.contains_key(&src_owner) {
                continue;
            }
            let full = plan.name(src_owner)?;
            src_local_by_name.insert((full[..2].to_owned(), full[2..].to_owned()), src_owner);
        }

        for hier_key in hier_keys {
            let hier_root_old = hier_key.1;
            let hierarchy_removed = removed_id_addrs.contains(&hier_root_old);
            let mut ov_by_name: HashMap<SourceKey, (usize, usize)> = HashMap::new();
            let mut ref_to_ov_addr: HashMap<u64, u64> = HashMap::new();
            let mut live_entries = 0usize;
            for &(t_ov_idx, t_ref_idx, ref code, ref name) in &overrides_by_hierarchy[&hier_key] {
                if !is_live_entry(t_ov_idx, t_ref_idx) {
                    continue;
                }
                live_entries += 1;
                ov_by_name.insert((code.clone(), name.clone()), (t_ov_idx, t_ref_idx));
                ref_to_ov_addr.insert(
                    target.blocks()[t_ref_idx].old,
                    target.blocks()[t_ov_idx].old,
                );
            }
            if live_entries == 0 && !new_children_by_hier.contains_key(&hier_key) {
                continue;
            }

            let mut hier_emit: Vec<usize> = Vec::new();
            let mut hier_seen: HashSet<usize> = HashSet::new();
            let mut hier_queue: VecDeque<usize> = VecDeque::new();
            let mut local_map: HashMap<usize, u64> = nested_addr_by_owner.clone();
            let mut seeds: Vec<usize> = ov_by_name
                .keys()
                .filter_map(|key| src_local_by_name.get(key).copied())
                .collect();
            if let Some(children) = new_children_by_hier.get(&hier_key) {
                seeds.extend(children.iter().copied());
            }
            seeds.sort_unstable();
            seeds.dedup();
            for src_owner in seeds {
                if hier_seen.insert(src_owner) {
                    hier_queue.push_back(src_owner);
                }
            }
            while let Some(src_owner) = hier_queue.pop_front() {
                if nested_addr_by_owner.contains_key(&src_owner) {
                    local_map
                        .entry(src_owner)
                        .or_insert(nested_addr_by_owner[&src_owner]);
                    continue;
                }
                let full = plan.name(src_owner)?;
                let key = (full[..2].to_owned(), full[2..].to_owned());
                let emit_local;
                if let Some(&(t_ov_idx, _)) = ov_by_name.get(&key) {
                    local_map.insert(src_owner, target.blocks()[t_ov_idx].old);
                    emit_local = true;
                } else if let Some(others) = lib_ov_by_name.get(&key)
                    && others.len() == 1
                {
                    local_map.insert(src_owner, others[0]);
                    continue;
                } else if plan.is_override_owner(src_owner) {
                    local_map.insert(src_owner, alloc()?);
                    emit_local = true;
                } else {
                    for d in plan.group(src_owner) {
                        if let Some(&addr) = linked_map.get(&d) {
                            local_map.insert(d, addr);
                        }
                    }
                    for i in plan.group(src_owner) {
                        if let Some(reloc) = plan.reloc.get(&i) {
                            for &(_, dest) in reloc {
                                if let Some(dep) = dest
                                    && plan.owners.contains_key(&dep)
                                    && !nested_addr_by_owner.contains_key(&dep)
                                    && hier_seen.insert(dep)
                                {
                                    hier_queue.push_back(dep);
                                }
                            }
                        }
                    }
                    continue;
                }
                if emit_local {
                    hier_emit.push(src_owner);
                    for d in plan.group(src_owner).skip(1) {
                        local_map.insert(d, alloc()?);
                    }
                }
                for i in plan.group(src_owner) {
                    if let Some(reloc) = plan.reloc.get(&i) {
                        for &(_, dest) in reloc {
                            if let Some(dep) = dest
                                && plan.owners.contains_key(&dep)
                                && !nested_addr_by_owner.contains_key(&dep)
                                && hier_seen.insert(dep)
                            {
                                hier_queue.push_back(dep);
                            }
                        }
                    }
                }
            }
            hier_emit.sort_unstable();

            if let Some(children) = new_children_by_hier.get(&hier_key) {
                for &src_child in children {
                    let Some(&object) = local_map.get(&src_child) else {
                        continue;
                    };
                    let parent = Value::new(source, &source.blocks()[src_child], 0)
                        .map(|value| value.ptr("parent"))
                        .and_then(|addr| plan.ids.get(&addr).copied())
                        .and_then(|pidx| local_map.get(&pidx).copied())
                        .unwrap_or(hier_root_old);
                    new_object_links.push((object, parent, hier_root_old));
                }
            }

            for src_owner in hier_emit {
                let full = plan.name(src_owner)?;
                let code = &full[..2];
                let key = (code.to_owned(), full[2..].to_owned());
                let existing = ov_by_name.get(&key).copied();

                // For non-OB/GR data IDs that were explicitly modified locally in target,
                // keep the local override untouched (updating only IDOverrideLibrary.reference).
                if let Some((t_ov_idx, t_ref_idx)) = existing
                    && !matches!(code, "OB" | "GR")
                    && is_override_locally_modified(
                        target,
                        t_ov_idx,
                        t_ref_idx,
                        &mut target_layouts,
                    )
                {
                    if hierarchy_removed
                        && let Some(old_ov_val) = Value::new(target, &target.blocks()[t_ov_idx], 0)
                        && old_ov_val.ptr("id.override_library") != 0
                    {
                        let mut patch_layouts = HashMap::new();
                        let subgraph = collect_data_subgraph(
                            target,
                            t_ov_idx,
                            old_ov_val.ptr("id.override_library"),
                            &mut patch_layouts,
                        );
                        if let Some(&root_idx) = subgraph.first() {
                            let block = &target.blocks()[root_idx];
                            let mut payload = target_block_edits
                                .get(&root_idx)
                                .cloned()
                                .unwrap_or_else(|| target.payload(block).to_vec());
                            write_ptr_field(
                                dna,
                                block.sdna,
                                &mut payload,
                                "hierarchy_root",
                                target.blocks()[t_ov_idx].old,
                                h,
                            )?;
                            target_block_edits.insert(root_idx, payload);
                        }
                    }
                    continue;
                }

                if let Some((t_ov_idx, _)) = existing {
                    replaced_target_owners.insert(t_ov_idx);
                }

                // Prepare fresh source owner block + fresh DATA blocks relocated via `local_map`.
                let owner_block = &source.blocks()[src_owner];
                let owner_sdna =
                    compatible_type(source.dna(), dna, owner_block.sdna, &mut checked)?;
                let mut owner_payload = source.payload(owner_block).to_vec();
                if let Some(reloc) = plan.reloc.get(&src_owner) {
                    for &(offset, dest) in reloc {
                        let addr = match dest {
                            Some(index) => *local_map
                                .get(&index)
                                .ok_or(Error::Invalid("missing local override dependency"))?,
                            None => 0,
                        };
                        write_ptr(
                            &mut owner_payload[offset..offset + h.pointer_size],
                            addr,
                            h.pointer_size,
                            h.endian,
                        );
                    }
                }

                // Preserve existing local override ID name if present; new overrides take
                // a unique local name when their source name is already taken.
                let local_name = if let Some((t_ov_idx, _)) = existing {
                    id_value(target, &target.blocks()[t_ov_idx])
                        .map(|id| id.string("name").to_owned())
                        .unwrap_or_else(|| full.to_owned())
                } else {
                    unique_local_name(&mut local_names, full, id_name_size)?
                };
                write_text_field(dna, owner_sdna, &mut owner_payload, "id.name", &local_name)?;
                write_ptr_field(dna, owner_sdna, &mut owner_payload, "id.lib", 0, h)?;

                let mut extra_data: Vec<(u64, usize, usize, Vec<u8>)> = Vec::new();
                if code == "OB"
                    && let Some((source_ref_idx, target_ref_old)) =
                        nested_override_reference(source, &plan, src_owner, &nested_addr_by_owner)
                {
                    inherit_nested_override_fields(
                        source,
                        (src_owner, source_ref_idx),
                        target,
                        &emitted_payloads,
                        &target_by_old,
                        target_ref_old,
                        (owner_sdna, &mut owner_payload),
                    )?;
                }

                // For Object (`OB`) overrides, overlay all locally edited fields and DATA subgraphs
                // (transforms, animation data `adt`, visibility, local parent, custom properties,
                // object-linked material overrides, armature pose) onto the fresh master Object.
                if code == "OB"
                    && let Some((t_ov_idx, t_ref_idx)) = existing
                {
                    let old_ov_b = &target.blocks()[t_ov_idx];
                    let old_ref_b = &target.blocks()[t_ref_idx];
                    let old_ov_payload = target.payload(old_ov_b);
                    let old_ref_payload = target.payload(old_ref_b);

                    for &field_path in OB_INLINE_FIELDS {
                        if let (Some(ov_bytes), Some(ref_bytes)) = (
                            field_slice(dna, old_ov_b.sdna, old_ov_payload, field_path),
                            field_slice(dna, old_ref_b.sdna, old_ref_payload, field_path),
                        ) && ov_bytes != ref_bytes
                            && let Ok(dst) =
                                field_mut(dna, owner_sdna, &mut owner_payload, field_path)
                            && dst.len() == ov_bytes.len()
                        {
                            dst.copy_from_slice(ov_bytes);
                        }
                    }

                    if let (Some(old_ov_val), Some(old_ref_val)) = (
                        Value::new(target, old_ov_b, 0),
                        Value::new(target, old_ref_b, 0),
                    ) {
                        // Local parent override.
                        let ov_parent = old_ov_val.ptr("parent");
                        let ref_parent = old_ref_val.ptr("parent");
                        let expected_parent = ref_to_ov_addr
                            .get(&ref_parent)
                            .copied()
                            .unwrap_or(ref_parent);
                        if ov_parent != expected_parent && !removed_id_addrs.contains(&ov_parent) {
                            let _ = write_ptr_field(
                                dna,
                                owner_sdna,
                                &mut owner_payload,
                                "parent",
                                ov_parent,
                                h,
                            );
                        }

                        // Local data replacement: keep a local object's pointer to locally
                        // authored data (or a different local override) instead of reverting
                        // it to the master's data-block on reload.
                        let ov_data = old_ov_val.ptr("data");
                        let ref_data = old_ref_val.ptr("data");
                        let local_data = target.get(ov_data).and_then(|value| {
                            let id = if value.ty() == "ID" {
                                Some(value)
                            } else {
                                value.field("id")
                            };
                            id.filter(|id| id.ty() == "ID")
                        });
                        if ov_data != 0
                            && !removed_id_addrs.contains(&ov_data)
                            && let Some(local_id) = local_data
                            && local_id.ptr("lib") == 0
                        {
                            let over_ref = local_id
                                .follow("override_library")
                                .map(|over| over.ptr("reference"))
                                .unwrap_or(0);
                            if over_ref == 0 || over_ref != ref_data {
                                let _ = write_ptr_field(
                                    dna,
                                    owner_sdna,
                                    &mut owner_payload,
                                    "data",
                                    ov_data,
                                    h,
                                );
                            }
                        }

                        let empty_remap = HashMap::new();
                        // Local AnimData (`adt`, pointing to local `bAction` / NLA / drivers).
                        let ov_adt = old_ov_val.ptr("adt");
                        let ref_adt = old_ref_val.ptr("adt");
                        let adt_action_changed = old_ov_val.follow("adt").map(|a| a.ptr("action"))
                            != old_ref_val.follow("adt").map(|a| {
                                let act = a.ptr("action");
                                ref_to_ov_addr.get(&act).copied().unwrap_or(act)
                            });
                        if ov_adt != 0
                            && (ref_adt == 0
                                || adt_action_changed
                                || !data_subgraphs_equal(
                                    target,
                                    t_ov_idx,
                                    ov_adt,
                                    t_ref_idx,
                                    ref_adt,
                                    &mut target_layouts,
                                ))
                            && let Some((new_adt, blocks)) = clone_data_subgraph(
                                target,
                                t_ov_idx,
                                ov_adt,
                                &mut alloc,
                                &empty_remap,
                                &mut target_layouts,
                            )?
                        {
                            let _ = write_ptr_field(
                                dna,
                                owner_sdna,
                                &mut owner_payload,
                                "adt",
                                new_adt,
                                h,
                            );
                            extra_data.extend(blocks);
                        }

                        // Local custom IDProperties (`id.properties`).
                        let ov_props = old_ov_val.ptr("id.properties");
                        let ref_props = old_ref_val.ptr("id.properties");
                        if ov_props != 0
                            && !data_subgraphs_equal(
                                target,
                                t_ov_idx,
                                ov_props,
                                t_ref_idx,
                                ref_props,
                                &mut target_layouts,
                            )
                            && let Some((new_props, blocks)) = clone_data_subgraph(
                                target,
                                t_ov_idx,
                                ov_props,
                                &mut alloc,
                                &empty_remap,
                                &mut target_layouts,
                            )?
                        {
                            let _ = write_ptr_field(
                                dna,
                                owner_sdna,
                                &mut owner_payload,
                                "id.properties",
                                new_props,
                                h,
                            );
                            extra_data.extend(blocks);
                        }

                        // Local armature `pose`.
                        let ov_pose = old_ov_val.ptr("pose");
                        let ref_pose = old_ref_val.ptr("pose");
                        if ov_pose != 0
                            && !data_subgraphs_equal(
                                target,
                                t_ov_idx,
                                ov_pose,
                                t_ref_idx,
                                ref_pose,
                                &mut target_layouts,
                            )
                            && let Some((new_pose, blocks)) = clone_data_subgraph(
                                target,
                                t_ov_idx,
                                ov_pose,
                                &mut alloc,
                                &empty_remap,
                                &mut target_layouts,
                            )?
                        {
                            let _ = write_ptr_field(
                                dna,
                                owner_sdna,
                                &mut owner_payload,
                                "pose",
                                new_pose,
                                h,
                            );
                            extra_data.extend(blocks);
                        }

                        // Local object-level material slot overrides (`matbits[s] != 0`).
                        let ov_matbits = old_ov_val.data("matbits");
                        let ref_matbits = old_ref_val.data("matbits");
                        let has_local_mat_override = ov_matbits.is_some_and(|mb| {
                            mb.iter().any(|&b| b != 0) && ov_matbits != ref_matbits
                        });
                        if has_local_mat_override {
                            if let (Some(ov_tot), Ok(dst)) = (
                                field_slice(dna, old_ov_b.sdna, old_ov_payload, "totcol"),
                                field_mut(dna, owner_sdna, &mut owner_payload, "totcol"),
                            ) && dst.len() == ov_tot.len()
                            {
                                dst.copy_from_slice(ov_tot);
                            }
                            if let Some((new_mat, blocks)) = clone_data_subgraph(
                                target,
                                t_ov_idx,
                                old_ov_val.ptr("mat"),
                                &mut alloc,
                                &empty_remap,
                                &mut target_layouts,
                            )? {
                                let _ = write_ptr_field(
                                    dna,
                                    owner_sdna,
                                    &mut owner_payload,
                                    "mat",
                                    new_mat,
                                    h,
                                );
                                extra_data.extend(blocks);
                            }
                            if let Some((new_mb, blocks)) = clone_data_subgraph(
                                target,
                                t_ov_idx,
                                old_ov_val.ptr("matbits"),
                                &mut alloc,
                                &empty_remap,
                                &mut target_layouts,
                            )? {
                                let _ = write_ptr_field(
                                    dna,
                                    owner_sdna,
                                    &mut owner_payload,
                                    "matbits",
                                    new_mb,
                                    h,
                                );
                                extra_data.extend(blocks);
                            }
                        }
                    }
                }

                // Attach `IDOverrideLibrary` (preserving existing property operations when present).
                let override_attached = if let Some((t_ov_idx, t_ref_idx)) = existing
                    && let Some(old_ov_val) = Value::new(target, &target.blocks()[t_ov_idx], 0)
                    && old_ov_val.ptr("id.override_library") != 0
                {
                    let mut id_remap = HashMap::new();
                    id_remap.insert(target.blocks()[t_ref_idx].old, linked_map[&src_owner]);
                    if hierarchy_removed {
                        id_remap.insert(hier_root_old, local_map[&src_owner]);
                    }
                    if let Some((new_ov, blocks)) = clone_data_subgraph(
                        target,
                        t_ov_idx,
                        old_ov_val.ptr("id.override_library"),
                        &mut alloc,
                        &id_remap,
                        &mut target_layouts,
                    )? {
                        write_ptr_field(
                            dna,
                            owner_sdna,
                            &mut owner_payload,
                            "id.override_library",
                            new_ov,
                            h,
                        )?;
                        extra_data.extend(blocks);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !override_attached {
                    let ov_addr = alloc()?;
                    write_ptr_field(
                        dna,
                        owner_sdna,
                        &mut owner_payload,
                        "id.override_library",
                        ov_addr,
                        h,
                    )?;
                    let ov_sdna = dna
                        .find("IDOverrideLibrary")
                        .ok_or(Error::Invalid("missing IDOverrideLibrary"))?;
                    let hierarchy_root = if hierarchy_removed {
                        local_map[&src_owner]
                    } else {
                        hier_root_old
                    };
                    let ov_payload =
                        make_override_payload(dna, h, linked_map[&src_owner], hierarchy_root)?;
                    extra_data.push((ov_addr, ov_sdna, 1, ov_payload));
                }

                // Emit the refreshed local override ID block, its fresh source DATA blocks,
                // and any preserved local DATA subgraphs (adt, properties, override_library).
                emit_block(
                    &mut override_blocks_out,
                    owner_block.code,
                    local_map[&src_owner],
                    owner_sdna,
                    owner_block.count,
                    &owner_payload,
                )?;
                if owner_block.code != *b"DATA" {
                    emitted_payloads.insert(local_map[&src_owner], (owner_sdna, owner_payload));
                }
                let skipped_source =
                    override_payload_subgraph(source, src_owner, &mut source_layouts);
                for d in plan.group(src_owner).skip(1) {
                    if skipped_source.contains(&d) {
                        continue;
                    }
                    let b = &source.blocks()[d];
                    let mut payload = source.payload(b).to_vec();
                    let sdna = if b.sdna == 0 {
                        0
                    } else {
                        compatible_type(source.dna(), dna, b.sdna, &mut checked)?
                    };
                    if let Some(reloc) = plan.reloc.get(&d) {
                        for &(offset, dest) in reloc {
                            let addr = match dest {
                                Some(index) => *local_map
                                    .get(&index)
                                    .ok_or(Error::Invalid("missing local override dependency"))?,
                                None => 0,
                            };
                            write_ptr(
                                &mut payload[offset..offset + h.pointer_size],
                                addr,
                                h.pointer_size,
                                h.endian,
                            );
                        }
                    }
                    emit_block(
                        &mut override_blocks_out,
                        b.code,
                        local_map[&d],
                        sdna,
                        b.count,
                        &payload,
                    )?;
                }
                for (addr, sdna, count, payload) in extra_data {
                    emit_block(
                        &mut override_blocks_out,
                        *b"DATA",
                        addr,
                        sdna,
                        count,
                        &payload,
                    )?;
                }
            }
        }
        any_reloaded = true;
    }

    if !any_reloaded {
        return Ok(None);
    }

    let blocks = target.blocks();
    let Some(dna_idx) = blocks.iter().position(|b| b.code == *b"DNA1") else {
        return Err(Error::Invalid("missing DNA1 block"));
    };
    let mut removed_blocks: HashSet<usize> = HashSet::new();
    for &owner in &removed_target_owners {
        removed_blocks.extend(block_group(target, owner));
    }
    prune_removed_target(
        target,
        &replaced_target_owners,
        &removed_target_owners,
        &removed_id_addrs,
        &mut removed_blocks,
        &mut target_block_edits,
        dna_idx,
    )?;

    if !new_object_links.is_empty() {
        new_object_links.sort_unstable();
        new_object_links.dedup();
        let mut new_parent: HashMap<u64, u64> = HashMap::new();
        for &(object, parent, _) in &new_object_links {
            new_parent.entry(object).or_insert(parent);
        }
        let mut membership: HashMap<u64, Vec<usize>> = HashMap::new();
        for (idx, b) in target.blocks().iter().enumerate() {
            if removed_blocks.contains(&idx) {
                continue;
            }
            let Some(value) = Value::new(target, b, 0) else {
                continue;
            };
            if value.ty() != "Collection" {
                continue;
            }
            let Some(id) = id_value(target, b) else {
                continue;
            };
            if id.ptr("lib") != 0 || id.ptr("override_library") != 0 {
                continue;
            }
            let owner = block_owner_index(target, idx);
            if replaced_target_owners.contains(&owner) || removed_target_owners.contains(&owner) {
                continue;
            }
            for link in value.list("gobject") {
                let ob = link.ptr("ob");
                if ob != 0 && !removed_id_addrs.contains(&ob) {
                    let cols = membership.entry(ob).or_default();
                    if !cols.contains(&idx) {
                        cols.push(idx);
                    }
                }
            }
        }
        let mut additions: Vec<(usize, u64)> = Vec::new();
        let mut seen_additions: HashSet<(usize, u64)> = HashSet::new();
        for &(object, _, fallback) in &new_object_links {
            let mut anchor = object;
            let mut seen = HashSet::new();
            while let Some(&parent) = new_parent.get(&anchor) {
                if !seen.insert(anchor) {
                    break;
                }
                anchor = parent;
            }
            for candidate in [anchor, fallback] {
                if candidate == 0 {
                    continue;
                }
                let Some(cols) = membership.get(&candidate) else {
                    continue;
                };
                for &collection in cols {
                    if seen_additions.insert((collection, object)) {
                        additions.push((collection, object));
                    }
                }
                break;
            }
        }
        additions.sort_unstable();
        let co_sdna = dna
            .find("CollectionObject")
            .ok_or(Error::Invalid("missing CollectionObject"))?;
        let co_size = dna
            .structure(co_sdna)
            .ok_or(Error::Invalid("missing CollectionObject"))?
            .size;
        let mut pos = 0;
        while pos < additions.len() {
            let collection_idx = additions[pos].0;
            let mut end = pos + 1;
            while end < additions.len() && additions[end].0 == collection_idx {
                end += 1;
            }
            let objects: Vec<u64> = additions[pos..end].iter().map(|&(_, ob)| ob).collect();
            pos = end;
            let owner_idx = block_owner_index(target, collection_idx);
            let collection_block = &target.blocks()[collection_idx];
            let col_sdna = collection_block.sdna;
            let mut col_payload = target_block_edits
                .get(&collection_idx)
                .cloned()
                .unwrap_or_else(|| target.payload(collection_block).to_vec());
            let old_first =
                payload_ptr_field(dna, col_sdna, &col_payload, "gobject.first", h).unwrap_or(0);
            let old_last =
                payload_ptr_field(dna, col_sdna, &col_payload, "gobject.last", h).unwrap_or(0);
            let existing: HashSet<u64> = Value::new(target, collection_block, 0)
                .map(|value| {
                    value
                        .list("gobject")
                        .filter_map(|link| {
                            let ob = link.ptr("ob");
                            (ob != 0).then_some(ob)
                        })
                        .collect()
                })
                .unwrap_or_default();
            let objects: Vec<u64> = objects
                .into_iter()
                .filter(|object| !existing.contains(object))
                .collect();
            if objects.is_empty() {
                continue;
            }
            let mut link_addrs = Vec::with_capacity(objects.len());
            for _ in &objects {
                link_addrs.push(alloc()?);
            }
            if old_last != 0 {
                let last_idx = block_group(target, owner_idx)
                    .find(|&i| {
                        target.blocks()[i].code == *b"DATA" && target.blocks()[i].old == old_last
                    })
                    .ok_or(Error::Invalid("missing collection object link"))?;
                let last_block = &target.blocks()[last_idx];
                let last_payload = target_block_edits
                    .entry(last_idx)
                    .or_insert_with(|| target.payload(last_block).to_vec());
                write_ptr_field(dna, last_block.sdna, last_payload, "next", link_addrs[0], h)?;
            }
            if old_first == 0 {
                write_ptr_field(
                    dna,
                    col_sdna,
                    &mut col_payload,
                    "gobject.first",
                    link_addrs[0],
                    h,
                )?;
            }
            write_ptr_field(
                dna,
                col_sdna,
                &mut col_payload,
                "gobject.last",
                *link_addrs.last().unwrap(),
                h,
            )?;
            target_block_edits.insert(collection_idx, col_payload);
            let mut appended = Vec::new();
            for (k, (&addr, &object)) in link_addrs.iter().zip(&objects).enumerate() {
                let mut payload = vec![0u8; co_size];
                write_ptr_field(
                    dna,
                    co_sdna,
                    &mut payload,
                    "next",
                    link_addrs.get(k + 1).copied().unwrap_or(0),
                    h,
                )?;
                write_ptr_field(
                    dna,
                    co_sdna,
                    &mut payload,
                    "prev",
                    if k == 0 { old_last } else { link_addrs[k - 1] },
                    h,
                )?;
                write_ptr_field(dna, co_sdna, &mut payload, "ob", object, h)?;
                if dna.field(co_sdna, "sort_index").is_some() {
                    write_int_field(dna, co_sdna, &mut payload, "sort_index", u64::MAX, h.endian)?;
                }
                if dna.field(co_sdna, "parented_sort_index").is_some() {
                    write_int_field(
                        dna,
                        co_sdna,
                        &mut payload,
                        "parented_sort_index",
                        u64::MAX,
                        h.endian,
                    )?;
                }
                emit_block(&mut appended, *b"DATA", addr, co_sdna, 1, &payload)?;
            }
            group_data_out
                .entry(owner_idx)
                .or_default()
                .extend_from_slice(&appended);
        }
    }

    // Reassemble the target `.blend` stream: keep all non-replaced block groups verbatim,
    // emit refreshed local overrides before refreshed linked references, then append DNA1..ENDB.
    let header_len = blocks
        .first()
        .map_or(0, |b| b.start.saturating_sub(h.block_size()));
    let dna_start = blocks[dna_idx].start - h.block_size();
    let raw = target.as_bytes();
    let mut result =
        Vec::with_capacity(raw.len() + override_blocks_out.len() + linked_blocks_out.len());
    result.extend_from_slice(&raw[..header_len]);

    let mut idx = 0;
    while idx < dna_idx {
        let group = block_group(target, idx);
        let group_end = group.end.min(dna_idx);
        if !replaced_target_owners.contains(&idx) && !removed_target_owners.contains(&idx) {
            let needs_split = (idx..group_end)
                .any(|bi| removed_blocks.contains(&bi) || target_block_edits.contains_key(&bi));
            if !needs_split {
                let start_byte = blocks[idx].start - h.block_size();
                let last = &blocks[group_end - 1];
                let end_byte = last.start + last.len;
                result.extend_from_slice(&raw[start_byte..end_byte]);
            } else {
                for (bi, b) in blocks.iter().enumerate().take(group_end).skip(idx) {
                    if removed_blocks.contains(&bi) {
                        continue;
                    }
                    if let Some(payload) = target_block_edits.get(&bi) {
                        emit_block(&mut result, b.code, b.old, b.sdna, b.count, payload)?;
                    } else {
                        let start_byte = b.start - h.block_size();
                        result.extend_from_slice(&raw[start_byte..b.start + b.len]);
                    }
                }
            }
        }
        if let Some(extra) = group_data_out.remove(&idx) {
            result.extend_from_slice(&extra);
        }
        idx = group_end;
    }
    result.extend_from_slice(&override_blocks_out);
    result.extend_from_slice(&linked_blocks_out);
    result.extend_from_slice(&raw[dna_start..]);
    Ok(Some(result))
}

fn unique_local_name(names: &mut HashSet<String>, base: &str, field_size: usize) -> Result<String> {
    if names.insert(base.to_owned()) {
        return Ok(base.to_owned());
    }
    let stem = base
        .rsplit_once('.')
        .filter(|(_, suffix)| !suffix.is_empty() && suffix.bytes().all(|c| c.is_ascii_digit()))
        .map_or(base, |(stem, _)| stem);
    for i in 1..=names.len() + 1 {
        let suffix = format!(".{i:03}");
        let end =
            stem.floor_char_boundary(stem.len().min(field_size.saturating_sub(suffix.len() + 1)));
        let candidate = format!("{}{suffix}", &stem[..end]);
        if names.insert(candidate.clone()) {
            return Ok(candidate);
        }
    }
    Err(Error::Invalid("no free ID name"))
}

fn block_owner_index(file: &Blend<'_>, mut idx: usize) -> usize {
    let blocks = file.blocks();
    while idx > 0 && blocks[idx].code == *b"DATA" {
        idx -= 1;
    }
    idx
}

fn payload_ptr_field(dna: &Dna, sdna: usize, payload: &[u8], path: &str, h: Header) -> Option<u64> {
    let bytes = field_slice(dna, sdna, payload, path)?;
    (bytes.len() == h.pointer_size).then(|| read_ptr(bytes, h.pointer_size, h.endian))
}

fn block_ptr_of(
    target: &Blend<'_>,
    payload_patches: &HashMap<usize, Vec<u8>>,
    idx: usize,
    path: &str,
) -> u64 {
    let b = &target.blocks()[idx];
    let bytes = payload_patches
        .get(&idx)
        .map_or_else(|| target.payload(b), Vec::as_slice);
    let Some(slice) = field_slice(target.dna(), b.sdna, bytes, path) else {
        return 0;
    };
    let h = target.header();
    let Some(src) = slice.get(..h.pointer_size) else {
        return 0;
    };
    read_ptr(src, h.pointer_size, h.endian)
}

fn set_block_ptr(
    target: &Blend<'_>,
    payload_patches: &mut HashMap<usize, Vec<u8>>,
    idx: usize,
    path: &str,
    value: u64,
) -> Result<()> {
    let b = &target.blocks()[idx];
    let payload = payload_patches
        .entry(idx)
        .or_insert_with(|| target.payload(b).to_vec());
    write_ptr_field(target.dna(), b.sdna, payload, path, value, target.header())
}

fn prune_list(
    target: &Blend<'_>,
    group_map: &HashMap<u64, usize>,
    removed_blocks: &HashSet<usize>,
    payload_patches: &mut HashMap<usize, Vec<u8>>,
    parent_idx: usize,
    path: &str,
) -> Result<()> {
    let first_path = format!("{path}.first");
    let last_path = format!("{path}.last");
    let first = block_ptr_of(target, payload_patches, parent_idx, &first_path);
    let last = block_ptr_of(target, payload_patches, parent_idx, &last_path);
    if first == 0 && last == 0 {
        return Ok(());
    }
    let mut kept: Vec<u64> = Vec::new();
    let mut cur = first;
    let mut seen: HashSet<u64> = HashSet::new();
    let mut removed_here = 0usize;
    while cur != 0 && seen.insert(cur) {
        let Some(&node_idx) = group_map.get(&cur) else {
            break;
        };
        let next = block_ptr_of(target, payload_patches, node_idx, "next");
        if removed_blocks.contains(&node_idx) {
            removed_here += 1;
        } else {
            kept.push(cur);
        }
        cur = next;
    }
    if removed_here == 0 {
        return Ok(());
    }
    let new_first = kept.first().copied().unwrap_or(0);
    let new_last = kept.last().copied().unwrap_or(0);
    if new_first != first {
        set_block_ptr(target, payload_patches, parent_idx, &first_path, new_first)?;
    }
    if new_last != last {
        set_block_ptr(target, payload_patches, parent_idx, &last_path, new_last)?;
    }
    for (i, &node_old) in kept.iter().enumerate() {
        let node_idx = group_map[&node_old];
        let next = kept.get(i + 1).copied().unwrap_or(0);
        let prev = if i == 0 { 0 } else { kept[i - 1] };
        if block_ptr_of(target, payload_patches, node_idx, "next") != next {
            set_block_ptr(target, payload_patches, node_idx, "next", next)?;
        }
        if block_ptr_of(target, payload_patches, node_idx, "prev") != prev {
            set_block_ptr(target, payload_patches, node_idx, "prev", prev)?;
        }
    }
    Ok(())
}

fn prune_removed_target(
    target: &Blend<'_>,
    replaced_target_owners: &HashSet<usize>,
    removed_target_owners: &HashSet<usize>,
    removed_id_addrs: &HashSet<u64>,
    removed_blocks: &mut HashSet<usize>,
    payload_patches: &mut HashMap<usize, Vec<u8>>,
    dna_idx: usize,
) -> Result<()> {
    let blocks = target.blocks();
    let h = target.header();
    let dna = target.dna();
    let mut removed_data_by_owner: HashMap<usize, HashSet<u64>> = HashMap::new();

    // Pass 1: drop structural link nodes pointing at eliminated IDs.
    let mut idx = 0;
    while idx < dna_idx {
        let group = block_group(target, idx);
        let group_end = group.end.min(dna_idx);
        if !replaced_target_owners.contains(&idx) && !removed_target_owners.contains(&idx) {
            let mut group_map: HashMap<u64, usize> = HashMap::new();
            for (bi, b) in blocks
                .iter()
                .enumerate()
                .take(group_end)
                .skip(group.start + 1)
            {
                if b.code == *b"DATA" && b.old != 0 {
                    group_map.insert(b.old, bi);
                }
            }
            for bi in group.start..group_end {
                if removed_blocks.contains(&bi) {
                    continue;
                }
                let b = &blocks[bi];
                if b.sdna == 0 {
                    continue;
                }
                let Some(st) = dna.structure(b.sdna) else {
                    continue;
                };
                let drop = match st.name.as_str() {
                    "CollectionObject" | "GroupObject" => Value::new(target, b, 0)
                        .is_some_and(|v| removed_id_addrs.contains(&v.ptr("ob"))),
                    "CollectionChild" => Value::new(target, b, 0)
                        .is_some_and(|v| removed_id_addrs.contains(&v.ptr("collection"))),
                    "Base" => Value::new(target, b, 0)
                        .is_some_and(|v| removed_id_addrs.contains(&v.ptr("object"))),
                    "LayerCollection" => Value::new(target, b, 0)
                        .is_some_and(|v| removed_id_addrs.contains(&v.ptr("collection"))),
                    _ => false,
                };
                if drop {
                    removed_blocks.insert(bi);
                    removed_data_by_owner.entry(idx).or_default().insert(b.old);
                    if st.name == "LayerCollection" {
                        let mut queue = VecDeque::new();
                        queue.push_back(bi);
                        while let Some(lc_idx) = queue.pop_front() {
                            let lc = &blocks[lc_idx];
                            if let Some(value) = Value::new(target, lc, 0) {
                                for link in value.list("layer_collections") {
                                    let child = link.old();
                                    if child != 0
                                        && let Some(&child_idx) = group_map.get(&child)
                                        && removed_blocks.insert(child_idx)
                                    {
                                        removed_data_by_owner
                                            .entry(idx)
                                            .or_default()
                                            .insert(blocks[child_idx].old);
                                        queue.push_back(child_idx);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        idx = group_end;
    }

    // Pass 2: repair all ListBase chains that lost nodes.
    let list_fields: &[(&str, &[&str])] = &[
        ("Collection", &["gobject", "children"]),
        ("ViewLayer", &["object_bases", "layer_collections"]),
        ("LayerCollection", &["layer_collections"]),
        ("Scene", &["base"]),
    ];
    idx = 0;
    while idx < dna_idx {
        let group = block_group(target, idx);
        let group_end = group.end.min(dna_idx);
        if !replaced_target_owners.contains(&idx) && !removed_target_owners.contains(&idx) {
            let mut group_map: HashMap<u64, usize> = HashMap::new();
            for (bi, b) in blocks
                .iter()
                .enumerate()
                .take(group_end)
                .skip(group.start + 1)
            {
                if b.code == *b"DATA" && b.old != 0 {
                    group_map.insert(b.old, bi);
                }
            }
            for (bi, b) in blocks.iter().enumerate().take(group_end).skip(group.start) {
                if removed_blocks.contains(&bi) {
                    continue;
                }
                if b.sdna == 0 {
                    continue;
                }
                let Some(st) = dna.structure(b.sdna) else {
                    continue;
                };
                let Some((_, fields)) = list_fields.iter().find(|(ty, _)| *ty == st.name.as_str())
                else {
                    continue;
                };
                for &path in *fields {
                    let first_path = format!("{path}.first");
                    if field_slice(dna, b.sdna, target.payload(b), &first_path).is_none() {
                        continue;
                    }
                    prune_list(
                        target,
                        &group_map,
                        removed_blocks,
                        payload_patches,
                        bi,
                        path,
                    )?;
                }
            }
        }
        idx = group_end;
    }

    // Pass 3: clear active pointers to removed nodes and scrub dangling pointers/arrays.
    let mut layouts: HashMap<usize, Vec<Pointer>> = HashMap::new();
    idx = 0;
    while idx < dna_idx {
        let group = block_group(target, idx);
        let group_end = group.end.min(dna_idx);
        if !replaced_target_owners.contains(&idx) && !removed_target_owners.contains(&idx) {
            let removed_data = removed_data_by_owner.get(&idx).cloned();
            let arrays = collect_pointer_array_blocks(target, idx, &mut layouts);
            for (bi, b) in blocks.iter().enumerate().take(group_end).skip(group.start) {
                if removed_blocks.contains(&bi) {
                    continue;
                }
                if b.sdna == 0 {
                    continue;
                }
                if let Some(st) = dna.structure(b.sdna)
                    && matches!(st.name.as_str(), "ViewLayer" | "Scene")
                {
                    for path in ["basact", "active_collection"] {
                        if field_slice(dna, b.sdna, target.payload(b), path).is_none() {
                            continue;
                        }
                        let cur = block_ptr_of(target, payload_patches, bi, path);
                        if cur != 0 && removed_data.as_ref().is_some_and(|set| set.contains(&cur)) {
                            set_block_ptr(target, payload_patches, bi, path, 0)?;
                        }
                    }
                }
                if b.count != 0 && b.len / b.count != 0 {
                    let ptrs = layouts
                        .entry(b.sdna)
                        .or_insert_with(|| {
                            let mut v = Vec::new();
                            let _ = pointers(dna, b.sdna, 0, &mut v);
                            v
                        })
                        .clone();
                    let width = b.len / b.count;
                    let mut offsets = Vec::new();
                    {
                        let bytes = payload_patches
                            .get(&bi)
                            .map_or_else(|| target.payload(b), Vec::as_slice);
                        for n in 0..b.count {
                            for p in &ptrs {
                                let at = n * width + p.offset;
                                let Some(src) = bytes.get(at..at + h.pointer_size) else {
                                    continue;
                                };
                                let addr = read_ptr(src, h.pointer_size, h.endian);
                                if addr != 0
                                    && (removed_id_addrs.contains(&addr)
                                        || removed_data
                                            .as_ref()
                                            .is_some_and(|set| set.contains(&addr)))
                                {
                                    offsets.push(at);
                                }
                            }
                        }
                    }
                    if !offsets.is_empty() {
                        let payload = payload_patches
                            .entry(bi)
                            .or_insert_with(|| target.payload(b).to_vec());
                        for at in offsets {
                            write_ptr(
                                &mut payload[at..at + h.pointer_size],
                                0,
                                h.pointer_size,
                                h.endian,
                            );
                        }
                    }
                }
                if arrays.contains(&bi) {
                    let mut offsets = Vec::new();
                    {
                        let bytes = payload_patches
                            .get(&bi)
                            .map_or_else(|| target.payload(b), Vec::as_slice);
                        for (k, word) in bytes.chunks_exact(h.pointer_size).enumerate() {
                            let addr = read_ptr(word, h.pointer_size, h.endian);
                            if addr != 0
                                && (removed_id_addrs.contains(&addr)
                                    || removed_data.as_ref().is_some_and(|set| set.contains(&addr)))
                            {
                                offsets.push(k * h.pointer_size);
                            }
                        }
                    }
                    if !offsets.is_empty() {
                        let payload = payload_patches
                            .entry(bi)
                            .or_insert_with(|| target.payload(b).to_vec());
                        for at in offsets {
                            write_ptr(
                                &mut payload[at..at + h.pointer_size],
                                0,
                                h.pointer_size,
                                h.endian,
                            );
                        }
                    }
                }
            }
        }
        idx = group_end;
    }
    Ok(())
}

#[cfg(test)]
mod merge_checks {
    use super::*;
    use crate::{Compression, writer};
    #[test]
    fn linked_closure_is_reusable_and_local_copies_are_distinct() -> Result<()> {
        let source = writer::Scene::default().encode(Compression::Raw)?;
        let doc = Blend::parse(&source)?;
        let camera = doc
            .ids("OB")
            .find(|v| v.id_name() == "Camera")
            .unwrap()
            .old();
        let path = "//rig.blend";
        let copied = merge(&doc, &doc, path, &[camera, camera], Mode::Append)?;
        assert_eq!(copied.roots[0], copied.roots[1]);
        let local = Blend::parse(&copied.bytes)?;
        let ob = local.get(copied.roots[0]).unwrap();
        assert_eq!(ob.id_name(), "Camera.001");
        assert_eq!(ob.follow("data").unwrap().id_name(), "Camera.001");
        assert_eq!(local.ids("LA").count(), 1);
        let linked = merge(&doc, &doc, path, &[camera], Mode::Link)?;
        let file = Blend::parse(&linked.bytes)?;
        let lib = file.libraries().next().unwrap();
        assert_eq!(lib.path, path);
        assert_eq!(file.linked_ids_from(lib.old).count(), 2);
        let again = merge(&file, &doc, path, &[camera], Mode::Link)?;
        assert_eq!(again.bytes, linked.bytes);
        assert_eq!(again.roots, linked.roots);
        let overrides = merge(&file, &doc, path, &[camera], Mode::Override)?;
        let file = Blend::parse(&overrides.bytes)?;
        let local = file.get(overrides.roots[0]).unwrap();
        assert_eq!(local.ptr("id.lib"), 0);
        let ov = local.follow("id.override_library").unwrap();
        assert_eq!(ov.ptr("reference"), linked.roots[0]);
        assert_eq!(ov.ptr("hierarchy_root"), local.old());
        assert!(merge(&file, &doc, path, &[u64::MAX], Mode::Append).is_err());
        Ok(())
    }
    #[test]
    fn catalogs_preserve_paths_and_names() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("blender_assets.cats.txt"),
            "# library\nVERSION 1\n11111111-2222-3333-4444-555555555555:Materials/Stone:Tiles\n",
        )?;
        let entries = catalogs(&dir.path().join("sample.blend"))?;
        assert_eq!(entries[0].path, "Materials/Stone");
        assert_eq!(entries[0].simple_name, "Tiles");
        Ok(())
    }
}
#[cfg(test)]
mod review5_checks {
    use super::*;
    use crate::{Compression, writer};

    fn triangle() -> writer::Geometry {
        writer::Geometry {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            edges: vec![[0, 1], [1, 2], [2, 0]],
            face_offsets: vec![0, 3],
            corner_verts: vec![0, 1, 2],
            material_indices: vec![0],
            ..Default::default()
        }
    }

    fn material_scene() -> writer::Scene {
        writer::Scene {
            materials: vec![writer::Shader::default()],
            ..Default::default()
        }
    }

    fn mesh_scene(name: &str) -> writer::Scene {
        writer::Scene {
            materials: vec![writer::Shader::default()],
            meshes: vec![writer::MeshObject {
                name: name.into(),
                geometry: triangle(),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn default_bytes() -> Result<Vec<u8>> {
        writer::Scene::default().encode(Compression::Raw)
    }

    #[test]
    fn override_shares_plain_mesh_and_keeps_object_overrides() -> Result<()> {
        let target_bytes = default_bytes()?;
        let target = Blend::parse(&target_bytes)?;
        let source_bytes = mesh_scene("Prop").encode(Compression::Raw)?;
        let source = Blend::parse(&source_bytes)?;
        let object = source
            .ids("OB")
            .find(|v| v.id_name() == "Prop")
            .unwrap()
            .old();
        let base_me = target.ids("ME").count();
        let base_ma = target.ids("MA").count();
        let mut bytes = target_bytes.clone();
        for _ in 0..2 {
            let merged = merge_with(
                &Blend::parse(&bytes)?,
                &source,
                "/libs/props.blend",
                "/libs/props.blend",
                &[object],
                Mode::Override,
                |_| Err(Error::Invalid("unexpected library path")),
            )?;
            bytes = merged.bytes;
        }
        let doc = Blend::parse(&bytes)?;
        assert_eq!(
            doc.ids("ME").count(),
            base_me + 1,
            "plain ME stays one linked block"
        );
        assert_eq!(
            doc.ids("MA").count(),
            base_ma + 1,
            "plain MA stays one linked block"
        );
        let linked_obs: Vec<_> = doc
            .ids("OB")
            .filter(|v| v.id_name().starts_with("Prop") && v.ptr("id.lib") != 0)
            .collect();
        assert_eq!(linked_obs.len(), 1, "one shared linked OB reference");
        let local: Vec<_> = doc
            .ids("OB")
            .filter(|v| v.id_name().starts_with("Prop") && v.ptr("id.lib") == 0)
            .collect();
        assert_eq!(local.len(), 2);
        let linked_mesh = doc.ids("ME").find(|v| v.ptr("id.lib") != 0).unwrap();
        for ob in local {
            let mesh = ob.follow("data").expect("mesh");
            assert_eq!(
                mesh.old(),
                linked_mesh.old(),
                "override data points at shared ME"
            );
            assert_ne!(mesh.ptr("id.lib"), 0);
        }
        Ok(())
    }

    #[test]
    fn nested_relative_library_paths_stay_relative() -> Result<()> {
        let master = mesh_scene("Root").encode(Compression::Raw)?;
        let master_doc = Blend::parse(&master)?;
        let root = master_doc
            .ids("OB")
            .find(|v| v.id_name() == "Root")
            .unwrap()
            .old();
        let base_bytes = default_bytes()?;
        let base = Blend::parse(&base_bytes)?;
        let mid_bytes = merge_with(
            &base,
            &master_doc,
            "/proj/assets/a/master.blend",
            "//../../assets/a/master.blend",
            &[root],
            Mode::Override,
            |_| Err(Error::Invalid("unexpected library path")),
        )?
        .bytes;
        let mid = Blend::parse(&mid_bytes)?;
        let mid_root = mid
            .ids("OB")
            .find(|v| v.id_name() == "Root" && v.ptr("id.lib") == 0)
            .unwrap()
            .old();
        let shot_bytes = merge_with(
            &base,
            &mid,
            "/proj/sets/b/mid.blend",
            "//../../sets/b/mid.blend",
            &[mid_root],
            Mode::Override,
            |path| match path {
                "/proj/assets/a/master.blend" => Ok(master.clone()),
                _ => Err(Error::Invalid("unexpected library path")),
            },
        )?
        .bytes;
        let shot = Blend::parse(&shot_bytes)?;
        let paths: Vec<_> = shot.libraries().map(|lib| lib.path).collect();
        assert!(
            paths.iter().all(|path| path.starts_with("//")),
            "nested paths must stay relative: {paths:?}"
        );
        assert!(
            paths
                .iter()
                .any(|path| path == "//../../assets/a/master.blend"),
            "master path stays relative to destination: {paths:?}"
        );
        assert!(
            paths.iter().any(|path| path == "//../../sets/b/mid.blend"),
            "mid path stays relative to destination: {paths:?}"
        );
        let master_li = shot
            .libraries()
            .find(|lib| lib.path == "//../../assets/a/master.blend")
            .unwrap();
        assert_eq!(
            crate::linked::resolve_library_path(Some("/proj/shots/d/shot.blend"), &master_li.path),
            "/proj/assets/a/master.blend"
        );
        Ok(())
    }

    fn parented_child_master() -> Result<Vec<u8>> {
        let scene = writer::Scene {
            materials: vec![writer::Shader::default()],
            meshes: vec![
                writer::MeshObject {
                    name: "Root".into(),
                    geometry: triangle(),
                    ..Default::default()
                },
                writer::MeshObject {
                    name: "ChildB".into(),
                    geometry: triangle(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let mut bytes = scene.encode(Compression::Raw)?;
        let parsed = Blend::parse(&bytes)?;
        let root = parsed
            .ids("OB")
            .find(|v| v.id_name() == "Root")
            .unwrap()
            .old();
        let child = parsed
            .ids("OB")
            .find(|v| v.id_name() == "ChildB")
            .unwrap()
            .old();
        let child_block = parsed.blocks().iter().find(|b| b.old == child).unwrap();
        let offset = parsed
            .dna()
            .field(child_block.sdna, "parent")
            .unwrap()
            .offset;
        let start = child_block.start;
        let ptr_size = parsed.header().pointer_size;
        drop(parsed);
        bytes[start + offset..start + offset + ptr_size]
            .copy_from_slice(&root.to_le_bytes()[..ptr_size]);
        Ok(bytes)
    }

    #[test]
    fn reload_nested_override_keeps_distinct_addresses_and_is_deterministic() -> Result<()> {
        let master_bytes = mesh_scene("Root").encode(Compression::Raw)?;
        let master = Blend::parse(&master_bytes)?;
        let root = master
            .ids("OB")
            .find(|v| v.id_name() == "Root")
            .unwrap()
            .old();
        let base_bytes = default_bytes()?;
        let base = Blend::parse(&base_bytes)?;
        let mid_bytes = merge_with(
            &base,
            &master,
            "/proj/assets/a/master.blend",
            "/proj/assets/a/master.blend",
            &[root],
            Mode::Override,
            |_| Err(Error::Invalid("unexpected library path")),
        )?
        .bytes;
        let mid = Blend::parse(&mid_bytes)?;
        let mid_root = mid
            .ids("OB")
            .find(|v| v.id_name() == "Root" && v.ptr("id.lib") == 0)
            .unwrap()
            .old();
        let shot_bytes = merge_with(
            &base,
            &mid,
            "/proj/sets/b/mid.blend",
            "/proj/sets/b/mid.blend",
            &[mid_root],
            Mode::Override,
            |path| match path {
                "/proj/assets/a/master.blend" => Ok(master_bytes.clone()),
                _ => Err(Error::Invalid("unexpected library path")),
            },
        )?
        .bytes;
        let shot = Blend::parse(&shot_bytes)?;
        assert_eq!(shot.libraries().count(), 2);
        let load = |path: &str| match path {
            "/proj/assets/a/master.blend" => Ok(Some(master_bytes.clone())),
            "/proj/sets/b/mid.blend" => Ok(Some(mid_bytes.clone())),
            _ => Err(Error::Invalid("unexpected library path")),
        };
        let doc_path = Some(Path::new("/proj/shots/c/shot.blend"));
        let first = reload_libraries_with(&shot, doc_path, |path| load(path))?
            .expect("nested libraries reload");
        let again = reload_libraries_with(&shot, doc_path, |path| load(path))?
            .expect("nested libraries reload again");
        assert_eq!(first, again, "nested reload must be deterministic");
        let reloaded = Blend::parse(&first)?;
        assert_eq!(reloaded.libraries().count(), 2);
        let mut seen = HashSet::new();
        for block in reloaded.blocks() {
            if block.code != *b"DATA" && block.old != 0 {
                assert!(seen.insert(block.old), "duplicate ID address {}", block.old);
            }
        }
        let second = reload_libraries_with(&reloaded, doc_path, |path| load(path))?
            .expect("nested libraries reload again");
        let reparsed = Blend::parse(&second)?;
        assert_eq!(reparsed.blocks().len(), reloaded.blocks().len());
        Ok(())
    }

    #[test]
    fn reload_adds_new_master_child_override_and_removes_deleted_child() -> Result<()> {
        let v1_bytes = mesh_scene("Root").encode(Compression::Raw)?;
        let v1 = Blend::parse(&v1_bytes)?;
        let v1_root = v1.ids("OB").find(|v| v.id_name() == "Root").unwrap().old();
        let base_bytes = default_bytes()?;
        let base = Blend::parse(&base_bytes)?;
        let shot_bytes = merge(&base, &v1, "/proj/master.blend", &[v1_root], Mode::Override)?.bytes;
        let shot = Blend::parse(&shot_bytes)?;
        let v2_bytes = parented_child_master()?;
        let v2 = Blend::parse(&v2_bytes)?;
        let v2_root = v2.ids("OB").find(|v| v.id_name() == "Root").unwrap().old();
        let v2_child = v2
            .ids("OB")
            .find(|v| v.id_name() == "ChildB")
            .unwrap()
            .old();
        let reloaded_bytes = reload_libraries_with(&shot, None, |_| Ok(Some(v2_bytes.clone())))?
            .expect("added child reload");
        let reloaded = Blend::parse(&reloaded_bytes)?;
        let root_ov = reloaded
            .ids("OB")
            .find(|v| v.id_name() == "Root" && v.ptr("id.lib") == 0)
            .expect("Root override");
        let child_ov = reloaded
            .ids("OB")
            .find(|v| v.id_name() == "ChildB" && v.ptr("id.lib") == 0)
            .expect("new local ChildB override");
        let child_linked = reloaded
            .ids("OB")
            .find(|v| v.id_name() == "ChildB" && v.ptr("id.lib") != 0)
            .expect("new linked ChildB reference");
        let root_linked = reloaded
            .ids("OB")
            .find(|v| v.id_name() == "Root" && v.ptr("id.lib") != 0)
            .expect("linked Root reference");
        assert_eq!(child_ov.ptr("parent"), root_ov.old());
        assert_eq!(child_linked.ptr("parent"), root_linked.old());
        let ov = child_ov.follow("id.override_library").unwrap();
        assert_eq!(ov.ptr("reference"), child_linked.old());
        assert_eq!(ov.ptr("hierarchy_root"), root_ov.old());
        assert!(
            reloaded
                .ids("ME")
                .any(|v| v.id_name().starts_with("ChildB") && v.ptr("id.lib") != 0),
            "new child mesh linked"
        );
        let deterministic =
            reload_libraries_with(&shot, None, |_| Ok(Some(v2_bytes.clone())))?.unwrap();
        assert_eq!(reloaded_bytes, deterministic);

        // Now reload a shot containing ChildB against a master without ChildB.
        let shot_v2_bytes = merge(
            &base,
            &v2,
            "/proj/master.blend",
            &[v2_root, v2_child],
            Mode::Override,
        )?
        .bytes;
        let shot_v2 = Blend::parse(&shot_v2_bytes)?;
        let removed_bytes = reload_libraries_with(&shot_v2, None, |_| Ok(Some(v1_bytes.clone())))?
            .expect("removed child reload");
        let removed = Blend::parse(&removed_bytes)?;
        assert!(
            removed
                .ids("OB")
                .all(|v| !v.id_name().starts_with("ChildB")),
            "removed master child and its override must disappear"
        );
        assert!(
            removed
                .ids("OB")
                .any(|v| v.id_name() == "Root" && v.ptr("id.lib") == 0),
            "surviving Root override remains"
        );
        assert!(
            reload_libraries_with(&shot_v2, None, |_| Ok(None))?.is_none(),
            "missing master preserves blocks"
        );
        assert!(
            reload_libraries_with(&shot_v2, None, |_| Ok(Some(vec![0u8; 8]))).is_err(),
            "corrupt master must fail closed"
        );
        Ok(())
    }

    #[test]
    fn override_emits_local_overrides_before_linked_references() -> Result<()> {
        let target_bytes = default_bytes()?;
        let target = Blend::parse(&target_bytes)?;
        let source_bytes = mesh_scene("Prop").encode(Compression::Raw)?;
        let source = Blend::parse(&source_bytes)?;
        let object = source
            .ids("OB")
            .find(|v| v.id_name() == "Prop")
            .unwrap()
            .old();
        let merged = merge(
            &target,
            &source,
            "/libs/props.blend",
            &[object],
            Mode::Override,
        )?;
        let doc = Blend::parse(&merged.bytes)?;
        let local = doc
            .ids("OB")
            .find(|v| v.id_name() == "Prop" && v.ptr("id.lib") == 0)
            .unwrap();
        let linked = doc
            .ids("OB")
            .find(|v| v.id_name() == "Prop" && v.ptr("id.lib") != 0)
            .unwrap();
        let local_pos = doc
            .blocks()
            .iter()
            .position(|b| b.old == local.old())
            .unwrap();
        let linked_pos = doc
            .blocks()
            .iter()
            .position(|b| b.old == linked.old())
            .unwrap();
        assert!(
            local_pos < linked_pos,
            "local override emitted after linked reference"
        );
        let ov = local.follow("id.override_library").unwrap();
        assert_eq!(ov.ptr("reference"), linked.old());
        assert_eq!(ov.ptr("hierarchy_root"), local.old());
        Ok(())
    }

    #[test]
    fn id_codes_map_to_blender_collection_plurals() {
        for (code, plural) in [
            ("PL", "palettes"),
            ("VO", "volumes"),
            ("PT", "pointclouds"),
            ("CV", "hair_curves"),
            ("LT", "lattices"),
            ("SP", "speakers"),
            ("MS", "masks"),
            ("GP", "grease_pencils"),
            ("SN", "screens"),
            ("SR", "screens"),
        ] {
            assert_eq!(plural_for_code(code), plural, "{code}");
        }
        assert_eq!(plural_for_code("HA"), "");
        assert_eq!(plural_for_code("VS"), "");
    }

    #[test]
    fn nested_link_resolves_two_hop_linked_ids() -> Result<()> {
        let c_bytes = material_scene().encode(Compression::Raw)?;
        let c = Blend::parse(&c_bytes)?;
        let c_mat = c.ids("MA").next().unwrap().old();
        let base_bytes = default_bytes()?;
        let base = Blend::parse(&base_bytes)?;
        let b_bytes = merge(&base, &c, "/libs/C.blend", &[c_mat], Mode::Link)?.bytes;
        let b = Blend::parse(&b_bytes)?;
        assert!(b.ids("MA").any(|v| v.ptr("id.lib") != 0));
        let a_bytes = merge(&base, &c, "/libs/B.blend", &[c_mat], Mode::Link)?.bytes;
        let a = Blend::parse(&a_bytes)?;
        let a_mat = a.ids("MA").find(|v| v.ptr("id.lib") != 0).unwrap().old();
        let merged = merge_with(
            &base,
            &a,
            "/libs/A.blend",
            "/libs/A.blend",
            &[a_mat],
            Mode::Link,
            |path| match path {
                "/libs/B.blend" => Ok(b_bytes.clone()),
                "/libs/C.blend" => Ok(c_bytes.clone()),
                _ => Err(Error::Invalid("unexpected library path")),
            },
        )?;
        let doc = Blend::parse(&merged.bytes)?;
        let mat = doc.get(merged.roots[0]).unwrap();
        assert_eq!(mat.id_name(), "Material");
        let lib = doc
            .libraries()
            .find(|l| l.old == mat.ptr("id.lib"))
            .unwrap();
        assert_eq!(lib.path, "/libs/C.blend");
        Ok(())
    }

    #[test]
    fn diamond_import_reuses_library_and_linked_ids() -> Result<()> {
        let c_bytes = mesh_scene("SourceMesh").encode(Compression::Raw)?;
        let c = Blend::parse(&c_bytes)?;
        let c_mat = c.ids("MA").find(|v| v.ptr("id.lib") == 0).unwrap().old();
        let c_object = c
            .ids("OB")
            .find(|v| v.id_name() == "SourceMesh")
            .unwrap()
            .old();

        let base_bytes = default_bytes()?;
        let base = Blend::parse(&base_bytes)?;
        let b0_bytes = mesh_scene("BridgeMesh").encode(Compression::Raw)?;
        let b0 = Blend::parse(&b0_bytes)?;
        let b1_bytes = merge(&b0, &c, "/libs/C.blend", &[c_mat], Mode::Link)?.bytes;
        let mut b1 = Blend::parse(&b1_bytes)?;
        let linked_mat = b1.ids("MA").find(|v| v.ptr("id.lib") != 0).unwrap().old();
        let bridge = b1.ids("OB").find(|v| v.id_name() == "BridgeMesh").unwrap();
        let bridge_mesh = bridge.follow("data").unwrap();
        let mat_array = bridge_mesh.ptr("mat");
        let slot = &mut b1.data_mut_in(bridge_mesh.old(), mat_array)?[..8];
        slot.copy_from_slice(&linked_mat.to_le_bytes());
        let b_bytes = b1.as_bytes().to_vec();
        let b = Blend::parse(&b_bytes)?;
        let bridge_old = b
            .ids("OB")
            .find(|v| v.id_name() == "BridgeMesh")
            .unwrap()
            .old();

        let a1_bytes = merge_with(
            &base,
            &b,
            "/libs/B.blend",
            "/libs/B.blend",
            &[bridge_old],
            Mode::Link,
            |path| match path {
                "/libs/C.blend" => Ok(c_bytes.clone()),
                _ => Err(Error::Invalid("unexpected library path")),
            },
        )?
        .bytes;
        let a1 = Blend::parse(&a1_bytes)?;
        let a_bytes = merge_with(
            &a1,
            &c,
            "/libs/C.blend",
            "/libs/C.blend",
            &[c_object],
            Mode::Link,
            |_| Err(Error::Invalid("unexpected library path")),
        )?
        .bytes;
        let a = Blend::parse(&a_bytes)?;
        let roots: Vec<u64> = a
            .ids("OB")
            .filter(|v| v.ptr("id.lib") != 0 && matches!(v.id_name(), "BridgeMesh" | "SourceMesh"))
            .map(|v| v.old())
            .collect();
        assert_eq!(roots.len(), 2);

        let merged = merge_with(
            &base,
            &a,
            "/libs/A.blend",
            "/libs/A.blend",
            &roots,
            Mode::Link,
            |path| match path {
                "/libs/B.blend" => Ok(b_bytes.clone()),
                "/libs/C.blend" => Ok(c_bytes.clone()),
                _ => Err(Error::Invalid("unexpected library path")),
            },
        )?;
        let doc = Blend::parse(&merged.bytes)?;
        let c_libs: Vec<_> = doc
            .libraries()
            .filter(|l| l.path == "/libs/C.blend")
            .collect();
        assert_eq!(c_libs.len(), 1);
        let mats: Vec<_> = doc
            .linked_ids_from(c_libs[0].old)
            .filter(|l| l.code == "MA")
            .collect();
        assert_eq!(mats.len(), 1);
        assert_eq!(doc.ids("MA").count(), 1);
        Ok(())
    }

    #[test]
    fn reload_libraries_propagates_mesh_and_material_while_keeping_ob_override() -> Result<()> {
        let mut master_v1 = writer::Scene::default();
        master_v1.materials.push(writer::Shader {
            name: "HeroMat".into(),
            base_color: [0.05, 0.15, 0.92, 1.0],
            ..Default::default()
        });
        master_v1.meshes.push(writer::MeshObject {
            name: "Hero".into(),
            geometry: writer::Geometry {
                positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                edges: vec![[0, 1], [1, 2], [2, 0]],
                face_offsets: vec![0, 3],
                corner_verts: vec![0, 1, 2],
                material_indices: vec![0],
                ..Default::default()
            },
            ..Default::default()
        });
        let v1_bytes = master_v1.encode(Compression::Raw)?;
        let v1 = Blend::parse(&v1_bytes)?;
        let v1_hero = v1.ids("OB").find(|v| v.id_name() == "Hero").unwrap().old();

        let base_bytes = default_bytes()?;
        let base = Blend::parse(&base_bytes)?;
        let merged = merge(
            &base,
            &v1,
            "//assets/hero.blend",
            &[v1_hero],
            Mode::Override,
        )?;
        let mut shot = Blend::parse(&merged.bytes)?;

        // Locally move the override OB Hero to [3.0, 4.0, 5.0].
        let ov_hero_old = merged.roots[0];
        let loc_off = shot
            .dna()
            .field(
                shot.blocks()
                    .iter()
                    .find(|b| b.old == ov_hero_old)
                    .unwrap()
                    .sdna,
                "loc",
            )
            .unwrap()
            .offset;
        let mut shot_bytes = merged.bytes.clone();
        let ob_start = shot
            .blocks()
            .iter()
            .find(|b| b.old == ov_hero_old)
            .unwrap()
            .start;
        for (k, val) in [3.0f32, 4.0, 5.0].iter().enumerate() {
            shot_bytes[ob_start + loc_off + k * 4..ob_start + loc_off + (k + 1) * 4]
                .copy_from_slice(&val.to_le_bytes());
        }
        shot = Blend::parse(&shot_bytes)?;

        // Update master to v2: wider geometry AND brand new red material.
        let mut master_v2 = writer::Scene::default();
        master_v2.materials.push(writer::Shader {
            name: "HeroRed".into(),
            base_color: [0.95, 0.05, 0.05, 1.0],
            ..Default::default()
        });
        master_v2.meshes.push(writer::MeshObject {
            name: "Hero".into(),
            geometry: writer::Geometry {
                positions: vec![[0., 0., 0.], [5., 0., 0.], [0., 6., 0.]],
                edges: vec![[0, 1], [1, 2], [2, 0]],
                face_offsets: vec![0, 3],
                corner_verts: vec![0, 1, 2],
                material_indices: vec![0],
                ..Default::default()
            },
            ..Default::default()
        });
        let v2_bytes = master_v2.encode(Compression::Raw)?;

        let reloaded_bytes =
            reload_libraries_with(&shot, Some(Path::new("/proj/shot.blend")), |p| {
                assert_eq!(p, "/proj/assets/hero.blend");
                Ok(Some(v2_bytes.clone()))
            })?
            .expect("reload must return updated bytes");

        let reloaded = Blend::parse(&reloaded_bytes)?;
        let ob = reloaded
            .get(ov_hero_old)
            .expect("override Hero preserved at same addr");
        assert_eq!(
            ob.floats::<3>("loc"),
            [3.0, 4.0, 5.0],
            "local OB.loc override preserved"
        );
        let mesh = ob.follow("data").expect("Hero mesh");
        let mat_ptrs: Vec<u64> = mesh.pointers("mat").collect();
        let mat = reloaded.get(mat_ptrs[0]).expect("updated material");
        assert_eq!(mat.id_name(), "HeroRed", "new master material propagated");
        Ok(())
    }

    /// Reloading must not depend on hash order: new addresses are bytes of the document.
    #[test]
    fn reload_libraries_gives_the_same_bytes_every_time() -> Result<()> {
        let mut master = writer::Scene::default();
        let names: Vec<String> = (0..12).map(|i| format!("Pine.{i:03}")).collect();
        for name in &names {
            master.materials.push(writer::Shader {
                name: name.clone(),
                ..Default::default()
            });
            master.meshes.push(writer::MeshObject {
                name: name.clone(),
                geometry: writer::Geometry {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                    edges: vec![[0, 1], [1, 2], [2, 0]],
                    face_offsets: vec![0, 3],
                    corner_verts: vec![0, 1, 2],
                    material_indices: vec![master.materials.len() as i32 - 1],
                    ..Default::default()
                },
                ..Default::default()
            });
        }
        let master_bytes = master.encode(Compression::Raw)?;
        let source = Blend::parse(&master_bytes)?;
        let roots: Vec<u64> = source
            .ids("OB")
            .filter(|v| names.iter().any(|name| name == v.id_name()))
            .map(|v| v.old())
            .collect();
        assert_eq!(roots.len(), names.len());
        let base_bytes = default_bytes()?;
        let base = Blend::parse(&base_bytes)?;
        let merged = merge(&base, &source, "/proj/pines.blend", &roots, Mode::Override)?;
        let shot = Blend::parse(&merged.bytes)?;
        let reload = || -> Result<Vec<u8>> {
            Ok(
                reload_libraries_with(&shot, None, |_| Ok(Some(master_bytes.clone())))?
                    .expect("the library was read"),
            )
        };
        let first = reload()?;
        for _ in 0..8 {
            assert!(reload()? == first, "a reload gave other bytes");
        }
        Ok(())
    }
}
#[cfg(test)]
mod closure_checks {
    use super::*;
    use crate::{Compression, writer};
    #[test]
    fn material_table_is_relocated_but_opaque_bytes_are_not() -> Result<()> {
        let scene = writer::Scene {
            meshes: vec![writer::MeshObject {
                name: "Tri".into(),
                geometry: writer::Geometry {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                    edges: vec![[0, 1], [1, 2], [2, 0]],
                    corner_verts: vec![0, 1, 2],
                    face_offsets: vec![0, 3],
                    material_indices: vec![0],
                    ..Default::default()
                },
                ..Default::default()
            }],
            materials: vec![writer::Shader::default()],
            ..Default::default()
        };
        let bytes = scene.encode(Compression::Raw)?;
        let mut source = Blend::parse(&bytes)?;
        let object = source
            .ids("OB")
            .find(|o| o.id_name() == "Tri")
            .unwrap()
            .old();
        let address = source.ids("LA").next().unwrap().old();
        let mesh = source.get(object).unwrap().follow("data").unwrap();
        let (owner, opaque) = (mesh.old(), mesh.ptr("poly_offset_indices"));
        // The two packed face offsets are arbitrary bytes to the linker.
        // Make them look *exactly* like an unrelated light pointer.
        let collision = address.to_le_bytes();
        let offsets = source.data_mut_in(owner, opaque)?;
        assert_eq!(offsets.len(), 8);
        offsets.copy_from_slice(&collision);
        let target_bytes = writer::Scene::default().encode(Compression::Raw)?;
        let target = Blend::parse(&target_bytes)?;
        let result = merge(&target, &source, "//library.blend", &[object], Mode::Append)?;
        let merged = Blend::parse(&result.bytes)?;
        assert_eq!(merged.ids("LA").count(), 1);
        let mesh = merged.get(result.roots[0]).unwrap().follow("data").unwrap();
        assert_eq!(mesh.data("poly_offset_indices"), Some(collision.as_slice()));
        let slot = mesh.pointers("mat").next().unwrap();
        let material = merged.get(slot).unwrap();
        assert_eq!(material.id_name(), "Material");
        assert_eq!(
            material.follow("nodetree").unwrap().list("nodes").count(),
            5
        );
        Ok(())
    }
}
#[cfg(test)]
mod linked_fixture {
    use super::*;
    #[test]
    fn follows_a_linked_mesh_into_a_sibling_library() -> Result<()> {
        let track = Blend::parse(include_bytes!(
            "../../ba-core/tests/fixtures/eval/track4.blend"
        ))?;
        let nested = include_bytes!("../../ba-core/tests/fixtures/eval/eval.blend");
        let root = track.ids("OB").find(|ob| ob.id_name() == "Skin").unwrap();
        for mode in [Mode::Append, Mode::Link, Mode::Override] {
            let merged = merge_with(
                &track,
                &track,
                "/fixtures/track4.blend",
                "//track4.blend",
                &[root.old()],
                mode,
                |path| {
                    assert_eq!(path, "/fixtures/eval.blend");
                    Ok(nested.to_vec())
                },
            )?;
            let result = Blend::parse(&merged.bytes)?;
            let object = result.get(merged.roots[0]).unwrap();
            let mesh = object.follow("data").unwrap();
            assert_eq!(mesh.ty(), "Mesh");
            assert!(!result.mesh(mesh.old())?.positions.is_empty());
            assert_eq!(mesh.ptr("id.lib") == 0, mode == Mode::Append);
        }
        Ok(())
    }
}
