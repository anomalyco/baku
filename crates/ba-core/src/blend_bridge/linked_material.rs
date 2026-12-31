//! Resolve shader IDs in the declaring file's address space. Libraries are
//! data, never search paths: only packed and confined // sources are eligible.
use super::{Material, MaterialGraph, NodeTree, groups};
use crate::blend_bridge::rigs::ObjectNames;
use ba_data_abi::blend::{Blend, Value};
use ba_data_abi::scene_graph::{Id, Scene, wire};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::{Component, Path, PathBuf},
};

struct Library {
    file: Blend<'static>,
    base: PathBuf,
    ids: HashMap<(String, String), u64>,
}

impl Library {
    fn open(file: &Blend<'_>, base: &Path, old: u64) -> Option<Self> {
        let lib = file.libraries().find(|l| l.old == old)?;
        let root = base.canonicalize().ok()?;
        let path = lib.path.strip_prefix("//").map(Path::new).filter(|p| {
            p.components()
                .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
                && p.extension().is_some_and(|e| e == "blend")
        });
        let (file, base) = if let Some(bytes) = lib.packed_bytes(file) {
            let dir = path
                .and_then(Path::parent)
                .and_then(|parent| root.join(parent).canonicalize().ok())
                .filter(|p| p.starts_with(&root));
            // A packed library remains usable even when its original directory
            // is absent. In that case only embedded image data is available.
            (
                Blend::from_reader(bytes, usize::MAX)
                    .ok()?
                    .with_root_bound(Some(root.clone())),
                dir.unwrap_or_default(),
            )
        } else {
            let path = root.join(path?).canonicalize().ok()?;
            if !path.starts_with(&root) || !path.is_file() {
                return None;
            }
            let input = std::fs::File::open(&path).ok()?;
            (
                Blend::from_reader(input, usize::MAX)
                    .ok()?
                    .with_root_bound(Some(root.clone())),
                path.parent()?.to_owned(),
            )
        };
        let mut ids = HashMap::new();
        for code in ["MA", "ME", "NT", "IM"] {
            for v in file.ids(code).filter(|v| v.ptr("id.lib") == 0) {
                ids.entry((code.to_owned(), v.id_name().to_owned()))
                    .and_modify(|old| *old = 0)
                    .or_insert(v.old());
            }
        }
        Some(Self { file, base, ids })
    }

    fn resolve(&self, code: &str, name: &str) -> Option<Value<'_>> {
        let old = *self.ids.get(&(code.to_owned(), name.to_owned()))?;
        self.file.get(old)
    }
}

fn placeholder<'a>(file: &'a Blend<'_>, old: u64, code: &str) -> Option<Value<'a>> {
    file.get(old)
        .filter(|v| v.ty() == "ID" && v.string("name").starts_with(code))
}

fn record_path(v: Value<'_>) -> String {
    if v.field("filepath").is_some() {
        let path = v.string("filepath");
        if !path.is_empty() {
            return path.to_owned();
        }
    }
    v.string("name").to_owned()
}

// A local override keeps its master's `//`-relative filepath until edited
// locally; resolve it against the owning library, matching the input scanner.
fn override_library(file: &Blend<'_>, old: u64) -> Option<u64> {
    let rec = file.get(old)?;
    if rec.ptr("id.lib") != 0 {
        return None;
    }
    let over = rec.follow("id.override_library")?;
    let reference = over.follow("reference")?;
    let lib = reference.ptr("id.lib");
    (lib != 0 && record_path(rec) == record_path(reference)).then_some(lib)
}

#[derive(Default)]
pub(super) struct Sources {
    libs: BTreeMap<u64, Library>,
    owners: HashMap<u64, u64>,
}

impl Sources {
    pub(super) fn for_tree(file: &Blend<'_>, base: &Path, tree: &NodeTree) -> Self {
        let mut sources = Self::default();
        let mut seen = HashSet::new();
        for node in &tree.nodes {
            let code = match node.idname.as_str() {
                "ShaderNodeGroup" => "NT",
                "ShaderNodeTexImage" | "ShaderNodeTexEnvironment" => "IM",
                _ => continue,
            };
            let lib = if let Some(id) = placeholder(file, node.id, code) {
                id.ptr("lib")
            } else if code == "IM"
                && let Some(lib) = override_library(file, node.id)
            {
                lib
            } else {
                continue;
            };
            if seen.insert(lib)
                && let Some(source) = Library::open(file, base, lib)
            {
                sources.libs.insert(lib, source);
            }
        }
        sources
    }

    pub(super) fn image<'a>(
        &'a self,
        file: &Blend<'_>,
        old: u64,
    ) -> Option<(&'a Blend<'static>, &'a Path, u64)> {
        let v = placeholder(file, old, "IM")?;
        let lib = self.libs.get(&v.ptr("lib"))?;
        Some((&lib.file, &lib.base, lib.resolve("IM", v.id_name())?.old()))
    }

    pub(super) fn override_base(&self, file: &Blend<'_>, old: u64) -> Option<&Path> {
        let lib = override_library(file, old)?;
        Some(&self.libs.get(&lib)?.base)
    }

    // Inline each library's instances in its own address space. Protect
    // unrelated groups during each pass, without changing their socket links.
    // The normal flatten pass then resolves remaining local groups.
    pub(super) fn flatten(
        &mut self,
        file: &Blend<'_>,
        tree: &NodeTree,
        root: u64,
    ) -> Option<groups::Flat> {
        if self.libs.is_empty() {
            return groups::flatten(file, tree, root);
        }
        let mut flat = groups::Flat {
            tree: tree.clone(),
            original: HashMap::new(),
        };
        let mut expanded = false;
        for (&lib_id, lib) in &self.libs {
            let mut masked = HashSet::new();
            let mut external = false;
            for node in flat
                .tree
                .nodes
                .iter_mut()
                .filter(|n| n.idname == "ShaderNodeGroup" && n.flag & 512 == 0)
            {
                if let Some(v) = placeholder(file, node.id, "NT")
                    && v.ptr("lib") == lib_id
                    && let Some(group) = lib.resolve("NT", v.id_name())
                {
                    node.id = group.old();
                    external = true;
                } else {
                    masked.insert(node.old);
                    node.flag |= 512;
                }
            }
            if external {
                let pass = groups::flatten(&lib.file, &flat.tree, root)?;
                self.owners
                    .extend(pass.original.keys().map(|&id| (id, lib_id)));
                flat.original.extend(pass.original);
                flat.tree = pass.tree;
                expanded = true;
            }
            for node in &mut flat.tree.nodes {
                if masked.contains(&node.old) {
                    node.flag &= !512;
                }
            }
        }
        if !expanded {
            return groups::flatten(file, tree, root);
        }
        if flat
            .tree
            .nodes
            .iter()
            .any(|node| node.idname == "ShaderNodeGroup")
        {
            let pass = groups::flatten(file, &flat.tree, root)?;
            for id in pass.original.keys() {
                self.owners.remove(id);
            }
            flat.original.extend(pass.original);
            flat.tree = pass.tree;
        }
        Some(flat)
    }

    pub(super) fn owner(&self, node: u64) -> Option<(&Blend<'static>, &Path)> {
        let lib = self.libs.get(self.owners.get(&node)?)?;
        Some((&lib.file, &lib.base))
    }
}

// The compact mesh stores a neutral slot for a library placeholder. Carry
// its replacement by object and slot, guarded by the original graph hash,
// so edits to a real material take precedence over the import binding.
pub(super) fn stage(file: &Blend<'_>, scene: &mut Scene, dir: &Path) -> anyhow::Result<()> {
    if file.libraries().next().is_none() {
        return Ok(());
    }
    let objects: Vec<_> = file.objects().collect();
    let names = ObjectNames::from_file(file);
    let mut bindings = BTreeMap::<(&str, usize), Id>::new();
    for library in file.libraries() {
        let references =
            |old, code| placeholder(file, old, code).filter(|v| v.ptr("lib") == library.old);
        if !objects.iter().any(|o| {
            references(o.data, "ME").is_some()
                || o.material_slots
                    .iter()
                    .any(|s| references(s.material, "MA").is_some())
        }) {
            continue;
        }
        let Some(lib) = Library::open(file, dir, library.old) else {
            continue;
        };
        let mut resolved = HashMap::new();
        for obj in &objects {
            if obj.name.is_empty() || !names.unique(file, &obj.name, obj.old) {
                continue;
            }
            let mesh = references(obj.data, "ME").and_then(|v| lib.resolve("ME", v.id_name()));
            let slots: Vec<_> = mesh
                .into_iter()
                .flat_map(|m| m.pointers("mat").take(obj.material_slots.len()))
                .collect();
            let mut needs_uv = false;
            for slot in &obj.material_slots {
                let material = if slot.material != 0 {
                    references(slot.material, "MA").and_then(|v| lib.resolve("MA", v.id_name()))
                } else if !slot.linked_to_object {
                    slots.get(slot.index).and_then(|&old| lib.file.get(old))
                } else {
                    None
                };
                let Some(v) = material.filter(|v| v.ty() == "Material") else {
                    continue;
                };
                let id = if let Some(&id) = resolved.get(&v.old()) {
                    id
                } else {
                    let m = Material::from_value(v);
                    let graph = super::material_graph(&lib.file, &m, scene, &lib.base)?;
                    let scope = super::super::key(scene.document_id, b"library", library.old);
                    let id = super::super::key(scope, b"MA", m.old);
                    scene.materials.insert(id, graph);
                    resolved.insert(m.old, id);
                    id
                };
                let graph = &scene.materials[&id];
                needs_uv |= graph
                    .nodes
                    .values()
                    .any(|n| matches!(n.ty, "image_texture" | "normal_map"))
                    || graph.links.iter().any(|l| l.out == "UV");
                bindings.insert((&obj.name, slot.index), id);
            }
            if needs_uv {
                let source = mesh.map_or((file, obj.data), |v| (&lib.file, v.old()));
                stage_uv(source, &obj.name, scene);
            }
        }
    }
    if !bindings.is_empty() {
        let mut data = b"BALINK01".to_vec();
        data.extend(
            scene
                .resources
                .material(&MaterialGraph::principled([0.8; 3]))?,
        );
        for ((name, index), id) in bindings {
            data.extend(u32::try_from(name.len())?.to_le_bytes());
            data.extend(name.as_bytes());
            data.extend(u32::try_from(index)?.to_le_bytes());
            data.extend(id);
        }
        let hash = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
        scene.assets.0.insert(hash[..16].try_into().unwrap(), data);
    }
    Ok(())
}

// The editor's render projection can discard a UV layer when all local
// slots are neutral placeholders. Preserve it with a topology guard so
// deformation keeps the binding, but a topology edit cannot reuse it.
fn stage_uv((file, old): (&Blend<'_>, u64), name: &str, scene: &mut Scene) -> Option<()> {
    let v = file.get(old)?;
    let corners = usize::try_from(v.int("corners_num").max(v.int("totloop"))).ok()?;
    if corners == 0 {
        return None;
    }
    let source = file.mesh(old).ok()?;
    if source.uvs.is_empty() {
        return None;
    }
    let mesh = super::super::geometry::lower(&source, vec![[1; 16]]).ok()?;
    if mesh.uv.is_empty() || mesh.uv.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let mut data = b"BALUV001".to_vec();
    let indices: Vec<_> = mesh
        .indices
        .iter()
        .flatten()
        .copied()
        .flat_map(u32::to_le_bytes)
        .collect();
    data.extend(wire::slab_hash(
        13,
        9,
        12,
        mesh.indices.len() as u64,
        &indices,
    ));
    data.extend(u32::try_from(name.len()).ok()?.to_le_bytes());
    data.extend(name.as_bytes());
    data.extend(
        mesh.uv
            .into_iter()
            .flatten()
            .flat_map(super::super::geometry::color_bytes),
    );
    let hash = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
    scene.assets.0.insert(hash[..16].try_into().unwrap(), data);
    Some(())
}
