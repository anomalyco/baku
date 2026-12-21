//! Native .blend library access: listing, append/link/override loading and
//! reopen-loss reporting. This replaces the shim's ba_library_json on the
//! native DOM and writes through ba_blend::linker::merge.

#[cfg(test)]
use super::Edit;
use super::{Key, NativeEngine, Result, ShimError};
use ba_blend::Blend;
use ba_blend::linker::{self, Mode};
use serde_json::{Map, Value as Json, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

/// Linkable ID codes in the order Blender's ID type table reports them,
/// paired with their bpy.data collection names.
const LINKABLE: &[(&str, &str)] = &[
    ("SC", "scenes"),
    ("OB", "objects"),
    ("ME", "meshes"),
    ("CU", "curves"),
    ("CV", "hair_curves"),
    ("MB", "metaballs"),
    ("LA", "lights"),
    ("CA", "cameras"),
    ("TE", "textures"),
    ("IM", "images"),
    ("BR", "brushes"),
    ("LT", "lattices"),
    ("AR", "armatures"),
    ("AC", "actions"),
    ("NT", "node_groups"),
    ("MA", "materials"),
    ("WO", "worlds"),
    ("GR", "collections"),
    ("SN", "screens"),
    ("WS", "workspaces"),
    ("PL", "palettes"),
    ("PA", "particles"),
    ("PC", "particle_settings"),
    ("PT", "pointclouds"),
    ("CF", "cache_files"),
    ("TX", "texts"),
    ("SO", "sounds"),
    ("SP", "speakers"),
    ("MC", "movieclips"),
    ("MS", "masks"),
    ("LS", "linestyles"),
    ("VF", "fonts"),
    ("GP", "grease_pencils"),
    ("VO", "volumes"),
];

fn plural_for_code(code: &str) -> Option<&'static str> {
    LINKABLE
        .iter()
        .find_map(|&(c, plural)| (c == code).then_some(plural))
}

fn code_for_plural(plural: &str) -> Option<&'static str> {
    LINKABLE
        .iter()
        .find_map(|&(code, p)| (p == plural).then_some(code))
}

fn linkable_plurals() -> String {
    LINKABLE
        .iter()
        .map(|&(_, plural)| plural)
        .collect::<Vec<_>>()
        .join(", ")
}

fn unknown_type(name: &str) -> ShimError {
    ShimError::invalid(format!(
        "Unknown data-block type '{name}'; one of: {}",
        linkable_plurals()
    ))
}

fn io_library_error(path: &str) -> ShimError {
    ShimError::from(std::io::Error::other(format!(
        "Cannot read .blend library: {path}"
    )))
}

fn read_library(path: &str) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|_| io_library_error(path))
}

fn parse_library<'a>(bytes: &'a [u8], path: &str) -> Result<Blend<'a>> {
    Blend::parse(bytes).map_err(|_| io_library_error(path))
}

/// Resolve a path payload the way Blender's BLI_path_abs/normalize does:
/// `//` is relative to the open .blend, anything else relative is relative
/// to the current directory, and `.`/`..` are folded lexically.
fn absolute_path(document: &str, raw: &str) -> String {
    let path = Path::new(raw);
    let joined = if let Some(rest) = raw.strip_prefix("//") {
        let base = Path::new(document);
        let dir = if base.as_os_str().is_empty() {
            std::env::current_dir().unwrap_or_default()
        } else {
            base.parent().unwrap_or_else(|| Path::new("")).to_path_buf()
        };
        dir.join(rest)
    } else if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    };
    lexical_normalize(joined)
}

fn lexical_normalize(path: PathBuf) -> String {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() && !out.has_root() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out.to_string_lossy().into_owned()
}

/// A library path as stored in the target file; relative stores `//...`.
fn storage_path(document: &str, absolute: &str, relative: bool) -> String {
    if !relative {
        return absolute.to_string();
    }
    let base = Path::new(document);
    if base.as_os_str().is_empty() {
        return absolute.to_string();
    }
    let base_dir = base.parent().unwrap_or_else(|| Path::new(""));
    let base_parts: Vec<String> = Path::new(&lexical_normalize(base_dir.to_path_buf()))
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    let target_parts: Vec<String> = Path::new(absolute)
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    if base_parts.first() != target_parts.first() {
        return absolute.to_string();
    }
    let common = base_parts
        .iter()
        .zip(&target_parts)
        .take_while(|(a, b)| a == b)
        .count();
    let mut parts: Vec<String> = Vec::new();
    for _ in common..base_parts.len() {
        parts.push("..".into());
    }
    parts.extend(target_parts.into_iter().skip(common));
    if parts.is_empty() {
        return "//.".into();
    }
    format!("//{}", parts.join("/"))
}

/// Resolve a stored Library.filepath into the absolute form reported in load results.
fn stored_library_path(document: &str, stored: &str) -> String {
    if stored.starts_with("//") {
        absolute_path(document, stored)
    } else if Path::new(stored).is_absolute() {
        lexical_normalize(PathBuf::from(stored))
    } else if stored.is_empty() {
        String::new()
    } else {
        absolute_path(document, stored)
    }
}

fn asset_json(plural: &str, name: &str, meta: &linker::Entry) -> Json {
    json!({
        "type": plural,
        "name": name,
        "description": meta.description,
        "author": meta.author,
        "license": meta.license,
        "catalog_id": meta.catalog_id,
        "catalog": meta.catalog,
        "tags": meta.tags,
    })
}

fn payload_object(payload: &str) -> Result<Map<String, Json>> {
    let value: Json = serde_json::from_str(payload)?;
    Ok(value.as_object().cloned().unwrap_or_default())
}

fn list_library(engine: &NativeEngine, payload: &Map<String, Json>) -> Result<String> {
    let raw_path = payload.get("path").and_then(Json::as_str).unwrap_or("");
    let path = absolute_path(&engine.file_path(), raw_path);
    let assets_only = payload
        .get("assets_only")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let mut only_types: HashSet<&'static str> = HashSet::new();
    if let Some(types) = payload.get("types").and_then(Json::as_array) {
        for value in types {
            let Some(name) = value.as_str() else {
                continue;
            };
            let code = code_for_plural(name).ok_or_else(|| unknown_type(name))?;
            only_types.insert(code);
        }
    }

    let bytes = read_library(&path)?;
    let file = parse_library(&bytes, &path)?;
    let version = file.header().version;
    let mut datablocks: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut assets = Vec::new();
    let mut total = 0usize;
    let mut asset_total = 0usize;

    for entry in linker::inspect(&file, false) {
        let code = entry.code.trim_end_matches('\0');
        let Some(plural) = plural_for_code(code) else {
            continue;
        };
        if !only_types.is_empty() && !only_types.contains(code) {
            continue;
        }
        if assets_only && !entry.asset {
            continue;
        }
        datablocks
            .entry(plural.to_string())
            .or_default()
            .push(entry.name.clone());
        total += 1;
        if entry.asset {
            assets.push(asset_json(plural, &entry.name, &entry));
            asset_total += 1;
        }
    }

    let mut blocks = Map::new();
    for (plural, names) in datablocks {
        blocks.insert(
            plural,
            Json::Array(names.into_iter().map(Json::String).collect()),
        );
    }
    Ok(json!({
        "path": path,
        "version": [version / 100, version % 100, 0],
        "datablocks": Json::Object(blocks),
        "assets": assets,
        "datablock_count": total,
        "asset_count": asset_total,
    })
    .to_string())
}

#[derive(Clone)]
struct Request {
    plural: String,
    code: &'static str,
    name: String,
    resolution: Resolution,
    root: Option<u64>,
}

#[derive(Clone, Copy)]
enum Resolution {
    Missing,
    Reused,
    Merge(usize),
}

#[derive(Clone)]
struct Root {
    old: u64,
    code: &'static str,
}

fn local_named(file: &Blend<'_>, code: &str, name: &str) -> Option<u64> {
    file.ids(code).find_map(|v| {
        (v.id_name() == name && v.ptr("id.lib") == 0 && v.ptr("id.override_library") == 0)
            .then_some(v.old())
    })
}

fn scene_membership(file: &Blend<'_>) -> (HashSet<u64>, HashSet<u64>) {
    let mut objects = HashSet::new();
    let mut collections = HashSet::new();
    for scene in file.ids("SC") {
        if scene.field("master_collection").is_some() {
            let Some(root) = scene.follow("master_collection") else {
                continue;
            };
            let mut pending = vec![root];
            let mut visited = HashSet::new();
            let mut budget = file.blocks().len().saturating_mul(2).max(64);
            while let Some(collection) = pending.pop() {
                if budget == 0 || !visited.insert(collection.old()) {
                    continue;
                }
                budget -= 1;
                collections.insert(collection.old());
                for link in collection.list("gobject") {
                    let object = link.ptr("ob");
                    if object != 0 {
                        objects.insert(object);
                    }
                }
                for child in collection.list("children") {
                    if let Some(child) = child
                        .follow("collection")
                        .or_else(|| file.get(child.ptr("collection")))
                    {
                        pending.push(child);
                    }
                }
            }
        } else if scene.field("base").is_some() {
            for base in scene.list("base") {
                let object = base.ptr("object");
                if object != 0 {
                    objects.insert(object);
                }
            }
        }
    }
    (objects, collections)
}

fn load_library(engine: &mut NativeEngine, payload: &Map<String, Json>) -> Result<String> {
    let raw_path = payload.get("path").and_then(Json::as_str).unwrap_or("");
    let document_path = engine.file_path();
    let path = absolute_path(&document_path, raw_path);
    if !document_path.is_empty() {
        let own = absolute_path("", &document_path);
        let candidate = if Path::new(&path).is_absolute() {
            path.clone()
        } else {
            absolute_path("", &path)
        };
        let canonical = matches!(
            (
                std::fs::canonicalize(&document_path),
                std::fs::canonicalize(&path)
            ),
            (Ok(own), Ok(candidate)) if own == candidate
        );
        if own == candidate || canonical {
            return Err(ShimError::invalid(format!(
                "'{path}': cannot use current file as library"
            )));
        }
    }
    let link = payload.get("link").and_then(Json::as_bool).unwrap_or(false);
    let make_override = payload
        .get("override")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let relative = payload
        .get("relative")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let assets_only = payload
        .get("assets_only")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let reuse_local = payload
        .get("reuse_local")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    if make_override && !link {
        return Err(ShimError::invalid(
            "override needs link: an appended data-block is local already",
        ));
    }
    let selection = payload
        .get("datablocks")
        .and_then(Json::as_object)
        .ok_or_else(|| {
            ShimError::invalid(
                "datablocks required: names per bpy.data collection, e.g. {\"objects\": [\"Hero\"]}",
            )
        })?;

    let mut requests: Vec<Request> = Vec::new();
    for (plural, listed) in selection {
        let code = code_for_plural(plural).ok_or_else(|| unknown_type(plural))?;
        let names = listed.as_array().ok_or_else(|| {
            ShimError::invalid(format!("datablocks.{plural} must be an array of names"))
        })?;
        for value in names {
            if let Some(name) = value.as_str() {
                requests.push(Request {
                    plural: plural.clone(),
                    code,
                    name: name.to_string(),
                    resolution: Resolution::Missing,
                    root: None,
                });
            }
        }
    }
    if requests.is_empty() {
        return Err(ShimError::invalid("No data-block names to load"));
    }

    let bytes = read_library(&path)?;
    let source = parse_library(&bytes, &path)?;
    let mut index: HashMap<(&'static str, String), (u64, bool, bool)> = HashMap::new();
    for entry in linker::inspect(&source, false) {
        let raw_code = entry.code.trim_end_matches('\0');
        let Some(&(code, _)) = LINKABLE.iter().find(|&&(c, _)| c == raw_code) else {
            continue;
        };
        let local = entry.library == 0;
        let slot = index
            .entry((code, entry.name))
            .or_insert((entry.old, entry.asset, local));
        if local && !slot.2 {
            *slot = (entry.old, entry.asset, local);
        }
    }

    let mut roots: Vec<Root> = Vec::new();
    let mut root_index: HashMap<u64, usize> = HashMap::new();
    for request in &mut requests {
        let Some(&(old, has_asset, _)) = index.get(&(request.code, request.name.clone())) else {
            continue;
        };
        if assets_only && !has_asset {
            continue;
        }
        if reuse_local
            && !link
            && !make_override
            && let Some(existing) = local_named(engine.document(), request.code, &request.name)
        {
            request.resolution = Resolution::Reused;
            request.root = Some(existing);
            continue;
        }
        let merged = *root_index.entry(old).or_insert_with(|| {
            let position = roots.len();
            roots.push(Root {
                old,
                code: request.code,
            });
            position
        });
        request.resolution = Resolution::Merge(merged);
    }

    let unordered_roots = roots.iter().map(|root| root.old).collect::<Vec<_>>();
    let merged_roots = if unordered_roots.is_empty() {
        Vec::new()
    } else {
        let mode = if make_override {
            Mode::Override
        } else if link {
            Mode::Link
        } else {
            Mode::Append
        };
        let stored_path = storage_path(&document_path, &path, relative);
        let merged = linker::merge_with(
            engine.document(),
            &source,
            &path,
            &stored_path,
            &unordered_roots,
            mode,
            |path| Ok(std::fs::read(path)?),
        )?;
        let merged_roots = merged.roots.clone();
        let linked_kinds: Vec<(u64, &'static str)> = merged_roots
            .iter()
            .enumerate()
            .map(|(index, &old)| (old, roots.get(index).map_or("", |root| root.code)))
            .collect();
        let bytes = merged.bytes;
        engine.transaction(|staged| {
            staged.replace_bytes(bytes)?;
            if make_override {
                let scene = staged.active_scene()?;
                let master = staged
                    .ptr(scene, "master_collection")?
                    .ok_or_else(|| ShimError::missing("scene has no master collection"))?;
                for (old, code) in &linked_kinds {
                    let handle = staged.handle(Key::id(*old))?;
                    match *code {
                        "GR" => staged.link_child(master, handle)?,
                        "OB" => staged.link_object(master, handle)?,
                        _ => {}
                    }
                }
            }
            Ok(())
        })?;
        merged_roots
    };

    for request in &mut requests {
        if let Resolution::Merge(index) = request.resolution {
            let old = *merged_roots
                .get(index)
                .ok_or_else(|| ShimError::unsupported("library merge omitted a requested root"))?;
            request.root = Some(old);
        }
    }

    let file = engine.document();
    let (in_scene_objects, in_scene_collections) = scene_membership(file);
    let mut datablocks: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut missing = Vec::new();
    let mut shadowed = Vec::new();
    let mut not_in_scene = Vec::new();
    let mut loaded: Vec<(String, &'static str, u64, String)> = Vec::new();
    for request in &requests {
        let Some(old) = request.root else {
            missing.push(json!({"type": request.plural, "name": request.name}));
            continue;
        };
        let name = file
            .get(old)
            .map(|value| value.id_name().to_string())
            .unwrap_or_else(|| request.name.clone());
        datablocks
            .entry(request.plural.clone())
            .or_default()
            .push(name.clone());
        loaded.push((request.plural.clone(), request.code, old, name));
    }
    for (plural, code, old, name) in &loaded {
        if file
            .ids(code)
            .any(|value| value.old() != *old && value.id_name() == name)
        {
            shadowed.push(json!({"type": plural, "name": name}));
        }
        let outside = match *code {
            "GR" => !in_scene_collections.contains(old),
            "OB" => !in_scene_objects.contains(old),
            _ => false,
        };
        if outside {
            not_in_scene.push(json!({"type": plural, "name": name}));
        }
    }
    let libraries: Vec<String> = file
        .ids("LI")
        .map(|value| {
            let stored = if value.field("filepath").is_some() {
                value.string("filepath")
            } else {
                value.string("name")
            };
            stored_library_path(&document_path, stored)
        })
        .collect();
    let mut blocks = Map::new();
    for (plural, names) in datablocks {
        blocks.insert(
            plural,
            Json::Array(names.into_iter().map(Json::String).collect()),
        );
    }
    let missing_count = missing.len();
    let loaded_count = loaded.len();
    Ok(json!({
        "path": path,
        "link": link,
        "override": make_override,
        "datablocks": Json::Object(blocks),
        "loaded_count": loaded_count,
        "missing": missing,
        "missing_count": missing_count,
        "shadowed": shadowed,
        "not_in_scene": not_in_scene,
        "libraries": libraries,
    })
    .to_string())
}

/// What a reopen loses from library override data. The shim's full property and
/// stale-rule analysis lives in Blender's override evaluator; the native DOM
/// reports the parts it can determine from the authored blocks here.
fn reopen_losses(engine: &NativeEngine, payload: &Map<String, Json>) -> Result<String> {
    let limit = payload.get("limit").and_then(Json::as_u64).unwrap_or(3) as usize;
    let file = engine.document();
    let document_path = engine.file_path();
    let mut out = Map::new();

    type OverrideEntry = (u64, i64, String, String, i64);
    let mut override_groups: HashMap<(u64, u64), Vec<OverrideEntry>> = HashMap::new();
    for code in LINKABLE.iter().map(|&(code, _)| code) {
        for value in file.ids(code) {
            if value.ptr("id.lib") != 0 {
                continue;
            }
            let Some(over) = value.follow("id.override_library") else {
                continue;
            };
            let reference = over.ptr("reference");
            let root = over.ptr("hierarchy_root");
            if reference == 0 {
                continue;
            }
            let plural = plural_for_code(code).unwrap_or("other");
            let name = value.id_name().to_string();
            let uid = value.int("id.session_uid");
            let users = value.int("id.us");
            override_groups.entry((root, reference)).or_default().push((
                value.old(),
                uid,
                name,
                plural.to_string(),
                users,
            ));
        }
    }
    let mut copies: Vec<(String, String, String)> = Vec::new();
    for group in override_groups.values() {
        let used = group.iter().any(|entry| entry.4 > 0);
        let active: Vec<&OverrideEntry> = if used {
            group.iter().filter(|entry| entry.4 > 0).collect()
        } else {
            group.iter().collect()
        };
        if active.len() < 2 {
            continue;
        }
        let kept = active.iter().min_by_key(|entry| entry.1).unwrap();
        for entry in &active {
            if entry.0 != kept.0 {
                copies.push((entry.3.clone(), entry.2.clone(), kept.2.clone()));
            }
        }
    }
    if !copies.is_empty() {
        let total = copies.len();
        let items: Vec<Json> = copies
            .iter()
            .take(limit)
            .map(|(plural, name, copy_of)| {
                json!({
                    "type": plural_name_singular(plural),
                    "collection": plural,
                    "name": name,
                    "copy_of": copy_of,
                })
            })
            .collect();
        out.insert(
            "override_copies".into(),
            json!({"total": total, "items": items}),
        );
    }

    let mut used_libraries: HashSet<u64> = HashSet::new();
    let mut codes: Vec<String> = Vec::new();
    for block in file.blocks() {
        if block.code == *b"DATA" || block.code[2..] != [0, 0] {
            continue;
        }
        let code = String::from_utf8_lossy(&block.code[..2]).into_owned();
        if !codes.contains(&code) {
            codes.push(code);
        }
    }
    for code in codes {
        for value in file.ids(&code) {
            let (lib, users) = if value.ty() == "ID" {
                (value.ptr("lib"), value.int("us"))
            } else if let Some(id) = value.field("id").filter(|id| id.ty() == "ID") {
                (id.ptr("lib"), id.int("us"))
            } else {
                continue;
            };
            if lib != 0 && (value.ty() == "ID" || users > 0) {
                used_libraries.insert(lib);
            }
        }
    }
    let mut missing_libraries = Vec::new();
    let mut total_missing = 0usize;
    for library in file.ids("LI") {
        if !used_libraries.contains(&library.old()) {
            continue;
        }
        let stored = if library.field("filepath").is_some() {
            library.string("filepath")
        } else {
            library.string("name")
        };
        let resolved = stored_library_path(&document_path, stored);
        if resolved.is_empty() || Path::new(&resolved).exists() {
            continue;
        }
        total_missing += 1;
        if missing_libraries.len() < limit {
            let name = Path::new(&resolved)
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| library.id_name().to_string());
            missing_libraries.push(json!({"name": name, "filepath": resolved}));
        }
    }
    if total_missing > 0 {
        out.insert(
            "missing_libraries".into(),
            json!({"total": total_missing, "items": missing_libraries}),
        );
    }

    Ok(Json::Object(out).to_string())
}

fn plural_name_singular(plural: &str) -> &'static str {
    match plural {
        "collections" => "Collection",
        "objects" => "Object",
        "meshes" => "Mesh",
        "materials" => "Material",
        "node_groups" => "NodeTree",
        "armatures" => "Armature",
        "actions" => "Action",
        "images" => "Image",
        "worlds" => "World",
        "texts" => "Text",
        "scenes" => "Scene",
        _ => "ID",
    }
}

impl NativeEngine {
    pub fn library_json(&mut self, op: &str, payload: &str) -> Result<String> {
        let payload = payload_object(payload)?;
        match op {
            "list" => list_library(self, &payload),
            "load" => load_library(self, &payload),
            "reopen_losses" => reopen_losses(self, &payload),
            other => Err(ShimError::invalid(format!("Unknown library op: {other}"))),
        }
    }
}

impl NativeEngine {
    /// Import a batch as one publication. Returned handles preserve selection
    /// order, including aliases when a caller requests the same root twice.
    pub fn load_ids(
        &mut self,
        source: &Blend<'_>,
        path: &str,
        roots: &[u64],
        mode: Mode,
    ) -> Result<Vec<super::Handle>> {
        let merged = linker::merge(self.document(), source, path, roots, mode)?;
        self.transaction(|engine| {
            engine.replace_bytes(merged.bytes)?;
            merged
                .roots
                .into_iter()
                .map(|old| engine.handle(Key::id(old)))
                .collect()
        })
    }

    pub fn library_read_action_names(&self, filepath: &str) -> Result<Json> {
        let path = absolute_path(&self.file_path(), filepath);
        let bytes = read_library(&path)?;
        let source = parse_library(&bytes, &path)?;
        let names: Vec<Json> = linker::inspect(&source, false)
            .into_iter()
            .filter(|entry| entry.code == "AC")
            .map(|entry| json!({"name": entry.name, "is_asset": entry.asset}))
            .collect();
        Ok(Json::Array(names))
    }
    pub fn library_append_single_action(&mut self, filepath: &str, name: &str) -> Result<String> {
        let path = absolute_path(&self.file_path(), filepath);
        let bytes = read_library(&path)?;
        let source = parse_library(&bytes, &path)?;
        let old = source
            .ids("AC")
            .filter(|v| v.id_name() == name)
            .min_by_key(|v| v.ptr("id.lib") != 0)
            .ok_or_else(|| ShimError::missing(name))?
            .old();
        let merged = linker::merge_with(
            self.document(),
            &source,
            &path,
            &path,
            &[old],
            Mode::Append,
            |path| Ok(std::fs::read(path)?),
        )?;
        let root = *merged
            .roots
            .first()
            .ok_or_else(|| ShimError::unsupported("library merge omitted the action root"))?;
        let imported = self.transaction(move |engine| {
            engine.replace_bytes(merged.bytes)?;
            engine.handle(Key::id(root))
        })?;
        Ok(self.value(imported)?.id_name().to_owned())
    }
    pub fn library_write_action(&self, name: &str, filepath: &str) -> Result<()> {
        let path = absolute_path(&self.file_path(), filepath);
        let action = self.find(super::Kind::Action, name)?;
        let source = self.document();
        let h = source.header();
        let mut empty = h.encode()?;
        for b in source
            .blocks()
            .iter()
            .filter(|b| matches!(&b.code, b"DNA1" | b"ENDB"))
        {
            empty.extend(b.encode(h)?);
            empty.extend_from_slice(source.payload(b));
        }
        let merged = linker::merge(
            &Blend::parse(&empty)?,
            source,
            "",
            &[action.old()],
            Mode::Append,
        )?;
        super::write_file(Path::new(&path), &merged.bytes)?;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn action_library_retains_layer_and_keys_without_unrelated_ids() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("actions.blend");
        let path = path.to_str().unwrap();
        let mut engine = NativeEngine::new()?;
        let actor = engine.create_object("Actor", None)?;
        engine.set_vec(actor, "location", &[2., 0., 0.])?;
        engine.keyframe_insert(actor, "location", 0, Some(4.))?;
        let action = engine.items(Kind::Action)[0];
        let name = engine.value(action)?.id_name().to_owned();
        engine.library_write_action(&name, path)?;
        assert_eq!(
            engine.library_read_action_names(path)?,
            json!([{"name": name, "is_asset": false}])
        );
        let imported = engine.library_append_single_action(path, &name)?;
        assert_ne!(imported, name);
        assert_eq!(engine.items(Kind::Object), vec![actor]);
        let action = engine
            .document()
            .actions()
            .find(|a| a.name == imported)
            .unwrap();
        let curve = &action.layers[0].strips[0].channelbags[0].fcurves[0];
        assert_eq!(curve.rna_path, "location");
        assert_eq!(curve.keyframes.len(), 1);
        Ok(())
    }
    use super::*;
    use crate::dom::Kind;
    use ba_blend::Compression;
    use ba_blend::writer;

    fn source_scene(dir: &tempfile::TempDir) -> Result<String> {
        let path = dir.path().join("library.blend");
        let bytes = writer::Scene::default().encode(Compression::Raw)?;
        std::fs::write(&path, bytes)?;
        Ok(path.to_string_lossy().into_owned())
    }

    struct IdBlockSpec<'a> {
        code: &'a str,
        ty: &'a str,
        name: &'a str,
        lib: u64,
        us: i32,
        path: Option<&'a str>,
    }

    fn encode_id_blocks(specs: &[IdBlockSpec<'_>]) -> Result<Vec<u8>> {
        let base_bytes = writer::Scene::default().encode(Compression::Raw)?;
        let base = Blend::parse(&base_bytes)?;
        let header = base.header();
        let dna = base.dna();
        let endian = header.endian;
        let put_u32 = |value: u32| match endian {
            ba_blend::Endian::Little => value.to_le_bytes(),
            ba_blend::Endian::Big => value.to_be_bytes(),
        };
        let put_u64 = |value: u64| match endian {
            ba_blend::Endian::Little => value.to_le_bytes(),
            ba_blend::Endian::Big => value.to_be_bytes(),
        };
        let id_sdna = dna
            .find("ID")
            .ok_or_else(|| ShimError::missing("ID SDNA"))?;
        let id_name = dna
            .field(id_sdna, "name")
            .ok_or_else(|| ShimError::missing("ID.name"))?;
        let id_us = dna
            .field(id_sdna, "us")
            .ok_or_else(|| ShimError::missing("ID.us"))?;
        let id_lib = dna
            .field(id_sdna, "lib")
            .ok_or_else(|| ShimError::missing("ID.lib"))?;
        let mut bytes = header.encode()?;
        for (index, spec) in specs.iter().enumerate() {
            let sdna = dna
                .find(spec.ty)
                .ok_or_else(|| ShimError::missing(format!("SDNA type {}", spec.ty)))?;
            let len = dna
                .structure(sdna)
                .ok_or_else(|| ShimError::missing(format!("SDNA structure {}", spec.ty)))?
                .size;
            let mut data = vec![0u8; len];
            let id_base = if sdna == id_sdna {
                0
            } else {
                dna.field(sdna, "id").map_or(0, |field| field.offset)
            };
            let name_offset = id_base + id_name.offset;
            data[name_offset..name_offset + spec.name.len()].copy_from_slice(spec.name.as_bytes());
            let us_offset = id_base + id_us.offset;
            data[us_offset..us_offset + 4].copy_from_slice(&put_u32(spec.us as u32));
            let lib_offset = id_base + id_lib.offset;
            if header.pointer_size == 8 {
                data[lib_offset..lib_offset + 8].copy_from_slice(&put_u64(spec.lib));
            } else {
                data[lib_offset..lib_offset + 4].copy_from_slice(&put_u32(spec.lib as u32));
            }
            if let Some(path) = spec.path {
                let field = dna
                    .field(sdna, "filepath")
                    .or_else(|| dna.field(sdna, "name"))
                    .ok_or_else(|| ShimError::missing("Library.filepath"))?;
                data[field.offset..field.offset + path.len()].copy_from_slice(path.as_bytes());
            }
            let mut code = [0u8; 4];
            code[..spec.code.len()].copy_from_slice(spec.code.as_bytes());
            let old = 0x1000 + (index as u64 + 1) * 0x100;
            let block = ba_blend::Block {
                code,
                old,
                sdna,
                count: 1,
                len,
                start: 0,
            };
            bytes.extend(block.encode(header)?);
            bytes.extend(data);
        }
        for block in base
            .blocks()
            .iter()
            .filter(|block| matches!(&block.code, b"DNA1" | b"ENDB"))
        {
            bytes.extend(block.encode(header)?);
            bytes.extend(base.payload(block));
        }
        Ok(bytes)
    }

    #[test]
    fn action_library_resolves_relative_paths_and_reports_assets() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let scene_path = dir.path().join("scene.blend");
        let scene_path = scene_path.to_string_lossy().into_owned();
        let actions_path = dir.path().join("actions.blend");
        let mut engine = NativeEngine::new()?;
        let actor = engine.create_object("Actor", None)?;
        engine.set_vec(actor, "location", &[2., 0., 0.])?;
        engine.keyframe_insert(actor, "location", 0, Some(4.))?;
        let action = engine.items(Kind::Action)[0];
        let action_old = action.old();
        let name = engine.value(action)?.id_name().to_owned();
        engine.edit(|e| -> Result<()> {
            let meta = e.add(action_old, "AssetMetaData", 1)?;
            e.ptr(Key::id(action_old), "id.asset_data", meta.old)?;
            Ok(())
        })?;
        engine.file_save_exact(&scene_path)?;
        engine.file_set_filepath(Some(&scene_path))?;
        engine.library_write_action(&name, "//actions.blend")?;
        assert!(actions_path.is_file());
        assert_eq!(
            engine.library_read_action_names("//actions.blend")?,
            json!([{"name": name, "is_asset": true}])
        );
        let imported = engine.library_append_single_action("//actions.blend", &name)?;
        assert_ne!(imported, name);
        Ok(())
    }

    #[test]
    fn list_includes_palette_volume_and_pointcloud_ids() -> Result<()> {
        let bytes = encode_id_blocks(&[
            IdBlockSpec {
                code: "VO",
                ty: "Volume",
                name: "VOFluid",
                lib: 0,
                us: 1,
                path: None,
            },
            IdBlockSpec {
                code: "PL",
                ty: "Palette",
                name: "PLInk",
                lib: 0,
                us: 1,
                path: None,
            },
            IdBlockSpec {
                code: "PT",
                ty: "PointCloud",
                name: "PTPoints",
                lib: 0,
                us: 1,
                path: None,
            },
        ])?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("ids.blend");
        std::fs::write(&path, bytes)?;
        let mut engine = NativeEngine::new()?;
        let listed: Json = serde_json::from_str(
            &engine.library_json("list", &json!({"path": path.to_string_lossy()}).to_string())?,
        )?;
        assert_eq!(listed["datablocks"]["volumes"], json!(["Fluid"]));
        assert_eq!(listed["datablocks"]["palettes"], json!(["Ink"]));
        assert_eq!(listed["datablocks"]["pointclouds"], json!(["Points"]));
        let filtered: Json = serde_json::from_str(
            &engine.library_json(
                "list",
                &json!({
                    "path": path.to_string_lossy(),
                    "types": ["volumes", "palettes", "pointclouds"],
                })
                .to_string(),
            )?,
        )?;
        assert_eq!(filtered["datablocks"]["volumes"], json!(["Fluid"]));
        assert_eq!(filtered["datablocks"]["palettes"], json!(["Ink"]));
        assert_eq!(filtered["datablocks"]["pointclouds"], json!(["Points"]));
        Ok(())
    }

    #[test]
    fn library_load_refuses_the_current_file() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let own = dir.path().join("own.blend");
        let mut engine =
            NativeEngine::from_bytes(&writer::Scene::default().encode(Compression::Raw)?)?;
        engine.save(&own)?;
        let own_str = own.to_string_lossy().into_owned();
        for flags in [
            json!({"link": true}),
            json!({"link": true, "override": true}),
            json!({}),
        ] {
            let mut request = json!({
                "path": "//own.blend",
                "datablocks": {"objects": ["Camera"]},
            });
            if let (Some(request), Some(flags)) = (request.as_object_mut(), flags.as_object()) {
                request.extend(flags.clone());
            }
            let err = engine
                .library_json("load", &request.to_string())
                .unwrap_err();
            assert!(
                err.message.contains("cannot use current file as library"),
                "{err:?}"
            );
            let request = json!({
                "path": own_str,
                "datablocks": {"objects": ["Camera"]},
            });
            let err = engine
                .library_json("load", &request.to_string())
                .unwrap_err();
            assert!(
                err.message.contains("cannot use current file as library"),
                "{err:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn reopen_losses_reports_missing_library_from_id_placeholders() -> Result<()> {
        let bytes = encode_id_blocks(&[
            IdBlockSpec {
                code: "LI",
                ty: "Library",
                name: "LIGone",
                lib: 0,
                us: 1,
                path: Some("//gone.blend"),
            },
            IdBlockSpec {
                code: "ID",
                ty: "ID",
                name: "OBCube",
                lib: 0x1100,
                us: 1,
                path: None,
            },
        ])?;
        let mut engine = NativeEngine::from_bytes(&bytes)?;
        let dir = tempfile::tempdir()?;
        let scene = dir.path().join("scene.blend");
        let scene = scene.to_string_lossy().into_owned();
        engine.file_set_filepath(Some(&scene))?;
        let losses: Json = serde_json::from_str(&engine.library_json("reopen_losses", "{}")?)?;
        assert_eq!(losses["missing_libraries"]["total"], json!(1), "{losses}");
        assert_eq!(
            losses["missing_libraries"]["items"][0]["name"],
            json!("gone.blend"),
            "{losses}"
        );
        Ok(())
    }

    #[test]
    fn reopen_losses_skips_zero_user_override_copies() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let library = dir.path().join("props.blend");
        let mut source = writer::Scene::default();
        source.meshes.push(writer::MeshObject {
            name: "Prop".into(),
            geometry: writer::Geometry {
                positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                face_offsets: vec![0, 3],
                corner_verts: vec![0, 1, 2],
                ..Default::default()
            },
            ..Default::default()
        });
        std::fs::write(&library, source.encode(Compression::Raw)?)?;
        let mut engine = NativeEngine::new()?;
        let _: Json = serde_json::from_str(
            &engine.library_json(
                "load",
                &json!({
                    "path": library.to_string_lossy(),
                    "link": true,
                    "override": true,
                    "datablocks": {"objects": ["Prop"]},
                })
                .to_string(),
            )?,
        )?;
        let local = engine
            .document()
            .ids("OB")
            .find(|value| {
                value.id_name() == "Prop"
                    && value.ptr("id.lib") == 0
                    && value.ptr("id.override_library") != 0
            })
            .map(|value| value.old())
            .expect("local override");
        engine.edit(|e| -> Result<()> {
            let (reference, root, uid) = {
                let value = e.value(Key::id(local))?;
                let over = value
                    .follow("id.override_library")
                    .ok_or_else(|| ShimError::missing("override library"))?;
                (
                    over.ptr("reference"),
                    over.ptr("hierarchy_root"),
                    value.int("id.session_uid"),
                )
            };
            e.int(Key::id(local), "id.us", 1)?;
            let copy = e.add_id(Kind::Object, "PropCopy")?;
            let copy_over = e.add(copy.old, "IDOverrideLibrary", 1)?;
            e.ptr(copy_over, "reference", reference)?;
            e.ptr(copy_over, "hierarchy_root", root)?;
            e.ptr(copy, "id.override_library", copy_over.old)?;
            e.int(copy, "id.session_uid", uid + 1)?;
            e.int(copy, "id.us", 0)?;
            Ok(())
        })?;
        let losses: Json = serde_json::from_str(&engine.library_json("reopen_losses", "{}")?)?;
        assert!(losses.get("override_copies").is_none(), "{losses}");
        Ok(())
    }

    #[test]
    fn list_reports_linkable_types_and_filters() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = source_scene(&dir)?;
        let mut engine = NativeEngine::new()?;
        let listed: Json = serde_json::from_str(
            &engine.library_json("list", &json!({"path": path}).to_string())?,
        )?;
        assert_eq!(listed["path"], json!(path));
        assert_eq!(listed["version"], json!([5, 3, 0]));
        assert_eq!(listed["datablocks"]["objects"], json!(["Camera", "Light"]));
        // A scene master collection is embedded, not a linkable GR record.
        assert!(listed["datablocks"].get("collections").is_none());
        assert!(listed["datablocks"].get("materials").is_none());
        let total: usize = listed["datablocks"]
            .as_object()
            .unwrap()
            .values()
            .map(|names| names.as_array().unwrap().len())
            .sum();
        assert_eq!(listed["datablock_count"], json!(total));
        assert_eq!(listed["asset_count"], json!(0));

        let typed: Json = serde_json::from_str(&engine.library_json(
            "list",
            &json!({"path": path, "types": ["objects"]}).to_string(),
        )?)?;
        assert_eq!(typed["datablocks"], json!({"objects": ["Camera", "Light"]}));
        assert!(typed["datablocks"].get("collections").is_none());

        let err = engine
            .library_json(
                "list",
                &json!({"path": path, "types": ["object"]}).to_string(),
            )
            .unwrap_err();
        assert!(err.message.contains("object"), "{}", err.message);
        assert!(err.message.contains("objects"), "{}", err.message);
        Ok(())
    }

    #[test]
    fn list_reads_asset_metadata() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let library = dir.path().join("assets.blend");
        let mut author =
            NativeEngine::from_bytes(&writer::Scene::default().encode(Compression::Raw)?)?;
        let object = author
            .document()
            .ids("OB")
            .find(|value| value.id_name() == "Camera")
            .map(|value| value.old())
            .unwrap();
        author.edit(|e: &mut Edit<'_>| {
            let meta = e.add(object, "AssetMetaData", 1)?;
            let description = e.raw(object, b"Hero camera\0")?;
            let tag_a = e.add(object, "AssetTag", 1)?;
            let tag_b = e.add(object, "AssetTag", 1)?;
            e.ptr(meta, "description", description.old)?;
            e.string(tag_a, "name", "show")?;
            e.string(tag_b, "name", "hero")?;
            e.push(meta, "tags", tag_a)?;
            e.push(meta, "tags", tag_b)?;
            e.int(meta, "catalog_id.time_low", 0x1234_5678)?;
            e.ptr(Key::id(object), "id.asset_data", meta.old)?;
            Ok(())
        })?;
        author.file_save_exact(&library)?;
        let mut reader = NativeEngine::new()?;
        let listed: Json = serde_json::from_str(&reader.library_json(
            "list",
            &json!({"path": library.to_string_lossy()}).to_string(),
        )?)?;
        assert_eq!(listed["asset_count"], json!(1));
        assert_eq!(listed["assets"][0]["name"], json!("Camera"));
        assert_eq!(listed["assets"][0]["type"], json!("objects"));
        assert_eq!(listed["assets"][0]["description"], json!("Hero camera"));
        assert_eq!(listed["assets"][0]["tags"], json!(["show", "hero"]));
        assert_eq!(
            listed["assets"][0]["catalog_id"],
            json!("12345678-0000-0000-0000-000000000000")
        );
        let only: Json = serde_json::from_str(&reader.library_json(
            "list",
            &json!({"path": library.to_string_lossy(), "assets_only": true}).to_string(),
        )?)?;
        assert_eq!(only["datablocks"], json!({"objects": ["Camera"]}));
        assert_eq!(only["asset_count"], json!(1));
        Ok(())
    }

    #[test]
    fn load_append_and_link_report_loaded_roots() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = source_scene(&dir)?;
        let mut engine = NativeEngine::new()?;
        let appended: Json = serde_json::from_str(&engine.library_json(
            "load",
            &json!({"path": path, "datablocks": {"objects": ["Light"]}}).to_string(),
        )?)?;
        assert_eq!(appended["link"], json!(false));
        assert_eq!(appended["override"], json!(false));
        assert_eq!(appended["datablocks"]["objects"], json!(["Light"]));
        assert_eq!(appended["loaded_count"], json!(1));
        assert_eq!(appended["libraries"], json!([]));
        assert_eq!(
            appended["not_in_scene"],
            json!([{"type": "objects", "name": "Light"}])
        );
        assert!(engine.find(Kind::Object, "Light").is_ok());

        let mut linked = NativeEngine::new()?;
        let result: Json = serde_json::from_str(
            &linked.library_json(
                "load",
                &json!({
                    "path": path,
                    "link": true,
                    "datablocks": {"objects": ["Light"]},
                })
                .to_string(),
            )?,
        )?;
        assert_eq!(result["link"], json!(true));
        assert_eq!(result["datablocks"]["objects"], json!(["Light"]));
        assert_eq!(result["libraries"], json!([path]));
        Ok(())
    }

    #[test]
    fn append_suffixes_duplicates_and_override_links_into_scene() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let library = dir.path().join("props.blend");
        let mut source = writer::Scene::default();
        source.meshes.push(writer::MeshObject {
            name: "Prop".into(),
            geometry: writer::Geometry {
                positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                face_offsets: vec![0, 3],
                corner_verts: vec![0, 1, 2],
                ..Default::default()
            },
            ..Default::default()
        });
        std::fs::write(&library, source.encode(Compression::Raw)?)?;
        let path = library.to_string_lossy().into_owned();

        let mut engine = NativeEngine::new()?;
        let req = json!({"path": path, "datablocks": {"objects": ["Prop"]}}).to_string();
        let first: Json = serde_json::from_str(&engine.library_json("load", &req)?)?;
        assert_eq!(first["datablocks"]["objects"], json!(["Prop"]));
        let second: Json = serde_json::from_str(&engine.library_json("load", &req)?)?;
        assert_eq!(second["datablocks"]["objects"], json!(["Prop.001"]));

        let mut overridden = NativeEngine::new()?;
        let result: Json = serde_json::from_str(
            &overridden.library_json(
                "load",
                &json!({
                    "path": path,
                    "link": true,
                    "override": true,
                    "datablocks": {"objects": ["Prop"]},
                })
                .to_string(),
            )?,
        )?;
        assert_eq!(result["override"], json!(true));
        assert_eq!(result["datablocks"]["objects"], json!(["Prop"]));
        assert_eq!(result["not_in_scene"], json!([]));
        let file = overridden.document();
        let local = file
            .ids("OB")
            .find(|value| {
                value.id_name() == "Prop"
                    && value.ptr("id.lib") == 0
                    && value.ptr("id.override_library") != 0
            })
            .map(|value| value.old())
            .expect("local override object");
        let (in_scene, _) = scene_membership(file);
        assert!(in_scene.contains(&local));
        Ok(())
    }

    #[test]
    fn reuse_local_and_missing_names() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = source_scene(&dir)?;
        let mut engine = NativeEngine::new()?;
        let req = json!({"path": path, "datablocks": {"objects": ["Camera"]}}).to_string();
        let _: Json = serde_json::from_str(&engine.library_json("load", &req)?)?;
        let reuse: Json = serde_json::from_str(
            &engine.library_json(
                "load",
                &json!({
                    "path": path,
                    "reuse_local": true,
                    "datablocks": {"objects": ["Camera"]},
                })
                .to_string(),
            )?,
        )?;
        assert_eq!(reuse["datablocks"]["objects"], json!(["Camera"]));
        assert_eq!(reuse["loaded_count"], json!(1));

        let missing: Json = serde_json::from_str(
            &engine.library_json(
                "load",
                &json!({
                    "path": path,
                    "datablocks": {"objects": ["DoesNotExist"]},
                })
                .to_string(),
            )?,
        )?;
        assert_eq!(missing["loaded_count"], json!(0));
        assert_eq!(missing["missing_count"], json!(1));
        assert_eq!(
            missing["missing"],
            json!([{"type": "objects", "name": "DoesNotExist"}])
        );
        Ok(())
    }
}
