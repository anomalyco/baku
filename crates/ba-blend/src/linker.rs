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
        let mut linked = HashMap::new();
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
            if mode == Mode::Override {
                let mut ov_missing = Vec::new();
                let mut ov_targets = Vec::new();
                let mut lk_missing = Vec::new();
                let mut lk_targets = Vec::new();
                for ((i, name), target) in missing.into_iter().zip(targets) {
                    if matches!(&name[..2], "OB" | "GR") {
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
                        &resolved,
                        &ov_targets,
                        Mode::Override,
                    )?;
                    for ((i, name), address) in ov_missing.into_iter().zip(assigned) {
                        self.imported.insert((resolved.clone(), name), address);
                        linked.insert(i, address);
                    }
                }
                if !lk_targets.is_empty() {
                    let assigned =
                        self.import(out, &nested, &resolved, &resolved, &lk_targets, Mode::Link)?;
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
                let assigned =
                    self.import(out, &nested, &resolved, &resolved, &targets, nested_mode)?;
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
            let (local_map, local_copied) = plan.allocate(out, external_ids)?;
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
        if overrides.is_some() {
            for &(owner, _) in copied {
                override_addrs.insert(owner, out.alloc()?);
            }
        }
        for &(owner, root) in copied {
            let override_addr = override_addrs.get(&owner).copied().unwrap_or(0);
            for i in self.group(owner) {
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
    let mut loaded_libs: Vec<(u64, Vec<u8>)> = Vec::new();
    for lib in &libs {
        let resolved = crate::linked::resolve_library_path(doc_str, &lib.path);
        if resolved.is_empty() {
            continue;
        }
        if let Some(bytes) = read(&resolved)? {
            loaded_libs.push((lib.old, bytes));
        }
    }
    if loaded_libs.is_empty() {
        return Ok(None);
    }

    let h = target.header();
    let dna = target.dna();

    let mut parsed_libs: Vec<(u64, Blend<'_>)> = Vec::new();
    for (lib_old, bytes) in &loaded_libs {
        let Ok(src) = Blend::parse(bytes) else {
            continue;
        };
        if src.header().pointer_size != h.pointer_size || src.header().endian != h.endian {
            continue;
        }
        parsed_libs.push((*lib_old, src));
    }
    if parsed_libs.is_empty() {
        return Ok(None);
    }

    // Index existing linked IDs belonging to loaded libraries and local overrides referencing them.
    let loaded_set: HashSet<u64> = parsed_libs.iter().map(|(old, _)| *old).collect();
    let mut linked_by_lib: HashMap<u64, HashMap<(String, String), usize>> = HashMap::new();
    let mut linked_owner_by_addr: HashMap<u64, (u64, usize)> = HashMap::new();
    // (lib_old, hierarchy_root) -> Vec<(target_ov_idx, target_ref_idx, code, name)>
    #[allow(clippy::type_complexity)]
    let mut overrides_by_hierarchy: HashMap<(u64, u64), Vec<(usize, usize, String, String)>> =
        HashMap::new();

    for (i, b) in target.blocks().iter().enumerate() {
        if b.code == *b"DATA" {
            continue;
        }
        let Some(id) = id_value(target, b) else {
            continue;
        };
        let lib_ptr = id.ptr("lib");
        if lib_ptr != 0 && loaded_set.contains(&lib_ptr) {
            let full = id.string("name");
            if full.len() > 2 && full.as_bytes()[..2].is_ascii() {
                let code = full[..2].to_owned();
                let name = full[2..].to_owned();
                linked_by_lib
                    .entry(lib_ptr)
                    .or_default()
                    .insert((code, name), i);
                linked_owner_by_addr.insert(b.old, (lib_ptr, i));
            }
        }
    }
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
    let mut override_blocks_out: Vec<u8> = Vec::new();
    let mut linked_blocks_out: Vec<u8> = Vec::new();
    let mut target_layouts: HashMap<usize, Vec<Pointer>> = HashMap::new();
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

    for (lib_old, source) in &parsed_libs {
        let Some(existing_linked) = linked_by_lib.get(lib_old) else {
            continue;
        };
        // Match existing linked IDs in `target` to fresh IDs in `source`.
        let mut matched_roots: Vec<usize> = Vec::new();
        for (code, name) in existing_linked.keys() {
            let found = source
                .blocks()
                .iter()
                .enumerate()
                .find(|(_, b)| {
                    b.code != *b"DATA"
                        && id_value(source, b).is_some_and(|id| {
                            id.ptr("lib") == 0
                                && id.string("name").starts_with(code.as_str())
                                && &id.string("name")[2..] == name.as_str()
                        })
                })
                .or_else(|| {
                    source.blocks().iter().enumerate().find(|(_, b)| {
                        b.code != *b"DATA"
                            && id_value(source, b).is_some_and(|id| {
                                id.string("name").starts_with(code.as_str())
                                    && &id.string("name")[2..] == name.as_str()
                            })
                    })
                })
                .map(|(idx, _)| idx);
            if let Some(src_idx) = found
                && !matched_roots.contains(&src_idx)
            {
                matched_roots.push(src_idx);
            }
        }
        if matched_roots.is_empty() {
            continue;
        }
        let mut plan = Plan::new(source);
        plan.collect(&matched_roots)?;
        let mut checked = HashSet::new();

        // Build linked_map: reuse existing linked ID addresses in `target` for address stability.
        let mut linked_map: HashMap<usize, u64> = HashMap::new();
        for &src_owner in plan.owners.keys() {
            let full = plan.name(src_owner)?;
            let key = (full[..2].to_owned(), full[2..].to_owned());
            let owner_addr = if let Some(&t_idx) = existing_linked.get(&key) {
                replaced_target_owners.insert(t_idx);
                target.blocks()[t_idx].old
            } else {
                alloc()?
            };
            linked_map.insert(src_owner, owner_addr);
            for d in plan.group(src_owner).skip(1) {
                linked_map.insert(d, alloc()?);
            }
        }

        // Emit fresh linked reference blocks.
        for &src_owner in plan.owners.keys() {
            for i in plan.group(src_owner) {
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
                emit_block(
                    &mut linked_blocks_out,
                    b.code,
                    linked_map[&i],
                    sdna,
                    b.count,
                    &payload,
                )?;
            }
        }

        // Resync every local override hierarchy referencing this library.
        let mut hier_keys: Vec<(u64, u64)> = overrides_by_hierarchy
            .keys()
            .copied()
            .filter(|(l, _)| l == lib_old)
            .collect();
        hier_keys.sort_unstable();

        // Index all existing local overrides for this library so cross-hierarchy references
        // (e.g. a shared material or a separately-rooted parent from the same library) reuse
        // their existing local override instead of being duplicated into every hierarchy.
        let mut lib_ov_by_name: HashMap<(String, String), Vec<u64>> = HashMap::new();
        for &hk in &hier_keys {
            for &(t_ov_idx, _, ref code, ref name) in &overrides_by_hierarchy[&hk] {
                lib_ov_by_name
                    .entry((code.clone(), name.clone()))
                    .or_default()
                    .push(target.blocks()[t_ov_idx].old);
            }
        }
        let mut src_owner_by_name: HashMap<(String, String), usize> = HashMap::new();
        for &src_owner in plan.owners.keys() {
            let full = plan.name(src_owner)?;
            src_owner_by_name.insert((full[..2].to_owned(), full[2..].to_owned()), src_owner);
        }

        for hier_key in hier_keys {
            let hier_root_old = hier_key.1;
            let entries = &overrides_by_hierarchy[&hier_key];
            // Map (code, name) -> (target_ov_idx, target_ref_idx)
            let mut ov_by_name: HashMap<(String, String), (usize, usize)> = HashMap::new();
            let mut ref_to_ov_addr: HashMap<u64, u64> = HashMap::new();
            for &(t_ov_idx, t_ref_idx, ref code, ref name) in entries {
                ov_by_name.insert((code.clone(), name.clone()), (t_ov_idx, t_ref_idx));
                ref_to_ov_addr.insert(
                    target.blocks()[t_ref_idx].old,
                    target.blocks()[t_ov_idx].old,
                );
            }

            // Collect only `src_owner`s belonging to this hierarchy plus any newly-added
            // transitive dependencies in the updated master.
            let mut hier_emit: Vec<usize> = Vec::new();
            let mut hier_seen: HashSet<usize> = HashSet::new();
            let mut hier_queue: VecDeque<usize> = VecDeque::new();
            let mut local_map: HashMap<usize, u64> = HashMap::new();
            // The queue's order is the order of the new addresses: seed it in file order, so
            // reloading the same files always gives the same bytes.
            let mut seeds: Vec<usize> = ov_by_name
                .keys()
                .filter_map(|key| src_owner_by_name.get(key).copied())
                .collect();
            seeds.sort_unstable();
            for src_owner in seeds {
                if hier_seen.insert(src_owner) {
                    hier_queue.push_back(src_owner);
                }
            }
            while let Some(src_owner) = hier_queue.pop_front() {
                let full = plan.name(src_owner)?;
                let key = (full[..2].to_owned(), full[2..].to_owned());
                if let Some(&(t_ov_idx, _)) = ov_by_name.get(&key) {
                    local_map.insert(src_owner, target.blocks()[t_ov_idx].old);
                } else if let Some(others) = lib_ov_by_name.get(&key)
                    && others.len() == 1
                {
                    // Owned by a sibling override hierarchy of the same library; point to it
                    // without emitting a duplicate copy here.
                    local_map.insert(src_owner, others[0]);
                    continue;
                } else {
                    local_map.insert(src_owner, alloc()?);
                }
                hier_emit.push(src_owner);
                for d in plan.group(src_owner).skip(1) {
                    local_map.insert(d, alloc()?);
                }
                for i in plan.group(src_owner) {
                    if let Some(reloc) = plan.reloc.get(&i) {
                        for &(_, dest) in reloc {
                            if let Some(dep) = dest
                                && plan.owners.contains_key(&dep)
                                && hier_seen.insert(dep)
                            {
                                hier_queue.push_back(dep);
                            }
                        }
                    }
                }
            }
            hier_emit.sort_unstable();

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

                // Preserve existing local override ID name if present.
                let local_name = existing
                    .and_then(|(t_ov_idx, _)| id_value(target, &target.blocks()[t_ov_idx]))
                    .map(|id| id.string("name").to_owned())
                    .unwrap_or_else(|| full.to_owned());
                write_text_field(dna, owner_sdna, &mut owner_payload, "id.name", &local_name)?;
                write_ptr_field(dna, owner_sdna, &mut owner_payload, "id.lib", 0, h)?;

                let mut extra_data: Vec<(u64, usize, usize, Vec<u8>)> = Vec::new();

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
                        if ov_parent != expected_parent {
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
                    let ov_payload =
                        make_override_payload(dna, h, linked_map[&src_owner], hier_root_old)?;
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
                for d in plan.group(src_owner).skip(1) {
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

    // Reassemble the target `.blend` stream: keep all non-replaced block groups verbatim,
    // emit refreshed local overrides before refreshed linked references, then append DNA1..ENDB.
    let blocks = target.blocks();
    let Some(dna_idx) = blocks.iter().position(|b| b.code == *b"DNA1") else {
        return Err(Error::Invalid("missing DNA1 block"));
    };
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
        if !replaced_target_owners.contains(&idx) {
            let start_byte = blocks[idx].start - h.block_size();
            let last = &blocks[group_end - 1];
            let end_byte = last.start + last.len;
            result.extend_from_slice(&raw[start_byte..end_byte]);
        }
        idx = group_end;
    }
    result.extend_from_slice(&override_blocks_out);
    result.extend_from_slice(&linked_blocks_out);
    result.extend_from_slice(&raw[dna_start..]);
    Ok(Some(result))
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
            Ok(reload_libraries_with(&shot, None, |_| Ok(Some(master_bytes.clone())))?
                .expect("the library was read"))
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
