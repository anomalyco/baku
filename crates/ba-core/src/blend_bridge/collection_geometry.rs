//! Collection instances evaluate each member once in its own coordinates
//! and emit one BSG1 entity per occurrence. A member that is itself a scene
//! object shares its evaluated mesh; linked or off-scene members get one
//! prototype mesh in the defining document's address space.
use crate::blend_bridge::{
    animation, eval, geometry, key, legacy, matrix, shapes, surface, visibility, world_transform,
};
use anyhow::Result;
use ba_blend::{
    Blend, Value,
    material::{Material, NodeTree},
    mesh::Mesh,
    scene::{
        Instance, InstanceLimits, InstanceMode, LinkedFiles, MaterialSlot, Object, Visibility,
    },
};
use ba_scene_graph::{Attribute, Entity, Id, MaterialGraph, Scene, shader};
use glam::Mat4;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::{Path, PathBuf},
};

const OB_DUPLIVERTS: i64 = 1 << 4;
const OB_DUPLIFACES: i64 = 1 << 9;
const OB_DUPLICOLLECTION: i16 = 1 << 8;
const OB_DUPLI: i16 = (1 << 4) | OB_DUPLICOLLECTION | (1 << 9) | (1 << 11);
const OB_DUPLI_FLAG_RENDER: u8 = 1 << 1;

fn prototypes(file: &Blend<'_>, objects: &[Object]) -> BTreeMap<u64, Vec<Instance>> {
    if !objects.iter().any(Object::is_collection_instance) {
        return BTreeMap::new();
    }
    let scene = file
        .ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| file.ids("SC").next());
    let Some(direct) = scene.and_then(crate::blend_bridge::members) else {
        return BTreeMap::new();
    };
    let mut seen = HashSet::new();
    let roots: HashSet<_> = objects
        .iter()
        .filter(|o| {
            o.is_collection_instance()
                && direct.contains(&o.old)
                && !o.hide_render
                && Mat4::from_cols_array_2d(&o.matrix_world)
                    .inverse()
                    .is_finite()
                && seen.insert(o.instance_collection)
        })
        .map(|o| o.old)
        .collect();
    let mut groups = BTreeMap::new();
    if roots.is_empty() {
        return groups;
    }
    if let Ok(instances) = file.collection_instances_with(
        objects,
        &roots,
        InstanceMode::Render,
        InstanceLimits::default(),
    ) {
        for instance in instances {
            if instance.object.object_type == 1 {
                groups
                    .entry(instance.path[1])
                    .or_insert_with(Vec::new)
                    .push(instance);
            }
        }
    }
    // The current editable sidecar has no way to propagate an edit of
    // a direct source into its baked copies. Only realize self-contained
    // prototypes. The raw instance API still exposes the complete graph.
    let parents: HashMap<_, _> = objects.iter().map(|o| (o.old, o.parent_old)).collect();
    let self_contained = |mut old: u64| {
        let mut seen = HashSet::new();
        loop {
            if old == 0 {
                return true;
            }
            if direct.contains(&old) || !seen.insert(old) {
                return false;
            }
            let Some(&parent) = parents.get(&old) else {
                return false;
            };
            old = parent;
        }
    };
    groups.retain(|_, members| {
        members.iter().all(|m| {
            m.path
                .iter()
                .skip(2)
                .step_by(2)
                .copied()
                .all(self_contained)
        })
    });
    groups
}

fn materials(members: &[Instance]) -> Vec<MaterialSlot> {
    let mut slots = Vec::new();
    let mut seen = HashSet::new();
    for member in members {
        for slot in &member.object.material_slots {
            if seen.insert(slot.material) {
                let mut slot = slot.clone();
                slot.index = slots.len();
                slot.linked_to_object = false;
                slots.push(slot);
            }
        }
        if member.object.material_slots.is_empty() && seen.insert(0) {
            slots.push(MaterialSlot {
                index: slots.len(),
                material: 0,
                name: String::new(),
                linked_to_object: false,
            });
        }
    }
    slots
}

pub(super) fn bind(file: &Blend<'_>, objects: &mut [Object]) {
    let groups: HashMap<_, _> = prototypes(file, objects)
        .into_iter()
        .map(|(key, members)| (key, materials(&members)))
        .collect();
    for o in objects {
        if o.is_collection_instance()
            && let Some(slots) = groups.get(&o.instance_collection)
        {
            o.ty = ba_blend::scene::ObjectType::Mesh;
            o.data = o.instance_collection;
            o.material_slots = slots.clone();
        }
    }
}

pub(super) fn collect(file: &Blend<'_>, objects: &[Object], out: &mut BTreeMap<u64, Mesh>) {
    let groups = prototypes(file, objects);
    if groups.is_empty() {
        return;
    }
    let roots: HashMap<_, _> = objects
        .iter()
        .filter(|o| o.is_collection_instance())
        .map(|o| (o.old, o))
        .collect();
    for (key, members) in groups {
        let Some(root) = roots.get(&members[0].path[0]) else {
            continue;
        };
        if root.data != key {
            continue;
        }
        let inverse = Mat4::from_cols_array_2d(&root.matrix_world).inverse();
        if !inverse.is_finite() {
            continue;
        }
        let slots: HashMap<_, _> = root
            .material_slots
            .iter()
            .map(|s| (s.material, s.index as i32))
            .collect();
        let mut mesh = Mesh {
            old: key,
            face_offsets: vec![0],
            name: root.name.clone(),
            ..Default::default()
        };
        let mut uv = Vec::new();
        let mut has_uv = false;
        for member in members {
            let matrix = inverse * Mat4::from_cols_array_2d(&member.matrix);
            let det = matrix.determinant();
            if !matrix.is_finite() || !det.is_finite() || det == 0. {
                continue;
            }
            let Some(data) = file
                .get(member.object.old)
                .and_then(|v| v.follow("data"))
                .filter(|v| v.ty() == "Mesh")
            else {
                continue;
            };
            let cost = data
                .int("verts_num")
                .max(data.int("totvert"))
                .max(data.int("corners_num"))
                .max(data.int("totloop"));
            let Ok(cost) = usize::try_from(cost) else {
                continue;
            };
            if cost == 0 {
                continue;
            }
            let Ok(src) = file.mesh(data.old()) else {
                continue;
            };
            if src.positions.len().max(src.corner_verts.len()) > cost {
                continue;
            }
            let base = mesh.positions.len() as i32;
            mesh.positions.extend(
                src.positions
                    .iter()
                    .map(|&p| matrix.transform_point3(p.into()).to_array()),
            );
            has_uv |= !src.uvs.is_empty();
            for (f, pair) in src.face_offsets.windows(2).enumerate() {
                let first = pair[0] as usize;
                let end = pair[1] as usize;
                for i in first..end {
                    let j = if det < 0. && i > first {
                        end - (i - first)
                    } else {
                        i
                    };
                    mesh.corner_verts.push(src.corner_verts[j] + base);
                    uv.push(src.uvs.get(j).copied().unwrap_or_default());
                }
                mesh.face_offsets.push(mesh.corner_verts.len() as i32);
                mesh.sharp_face
                    .push(src.sharp_face.get(f).copied().unwrap_or(false));
                let index = src.material_indices.get(f).copied().unwrap_or(0) as usize;
                let old = member
                    .object
                    .material_slots
                    .get(index)
                    .map_or(0, |s| s.material);
                mesh.material_indices
                    .push(slots.get(&old).copied().unwrap_or(0));
            }
        }
        if !mesh.corner_verts.is_empty() && mesh.positions.iter().flatten().all(|v| v.is_finite()) {
            if has_uv {
                mesh.uvs = uv.into();
            }
            out.insert(key, mesh);
        }
    }
}

fn base_dir(dir: &Path, linked: &LinkedFiles<'_>, file: usize) -> PathBuf {
    if file == 0 {
        return dir.to_path_buf();
    }
    let Some(path) = linked.path(file) else {
        return dir.to_path_buf();
    };
    dir.join(path)
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map_or_else(|| dir.to_path_buf(), Path::to_path_buf)
}

fn fallback_material(namespace: Id, scene: &mut Scene) -> Id {
    let id = key(namespace, b"MA", 0);
    scene
        .materials
        .entry(id)
        .or_insert_with(|| MaterialGraph::principled([0.8; 3]));
    id
}

fn material_id(
    dir: &Path,
    linked: &LinkedFiles<'_>,
    namespace: Id,
    scene: &mut Scene,
    cache: &mut HashMap<(usize, u64), Id>,
    file: usize,
    old: u64,
) -> Result<Id> {
    if old == 0 {
        return Ok(fallback_material(namespace, scene));
    }
    let Some((defining, address)) = linked.resolve(file, old) else {
        return Ok(fallback_material(namespace, scene));
    };
    if let Some(&id) = cache.get(&(defining, address)) {
        return Ok(id);
    }
    let id = if defining == 0 {
        key(namespace, b"MA", address)
    } else {
        key(key(namespace, b"library", defining as u64), b"MA", address)
    };
    if !scene.materials.contains_key(&id) {
        let Some(doc) = linked.blend(defining) else {
            return Ok(fallback_material(namespace, scene));
        };
        let Some(value) = doc.get(address).filter(|v| v.ty() == "Material") else {
            return Ok(fallback_material(namespace, scene));
        };
        let material = Material::from_value(value);
        let base = base_dir(dir, linked, defining);
        let graph = surface::lower(doc, &material, scene, &base)?;
        scene.materials.insert(id, graph);
    }
    cache.insert((defining, address), id);
    Ok(id)
}

#[derive(Default)]
struct Prototypes {
    materials: HashMap<(usize, u64), Id>,
    geometries: HashMap<(usize, u64), Option<Id>>,
}

fn prototype(
    dir: &Path,
    linked: &LinkedFiles<'_>,
    namespace: Id,
    scene: &mut Scene,
    cache: &mut Prototypes,
    file: usize,
    member: &Object,
) -> Result<Option<Id>> {
    let entry = (file, member.old);
    if let Some(&geometry) = cache.geometries.get(&entry) {
        return Ok(geometry);
    }
    let result = (|| -> Result<Option<Id>> {
        if member.object_type != 1 {
            return Ok(None);
        }
        let Some(doc) = linked.blend(file) else {
            return Ok(None);
        };
        let Some(raw) = doc.get(member.old).filter(|v| v.ty() == "Object") else {
            return Ok(None);
        };
        let data = raw.ptr("data");
        let Some((mesh_file, mesh_old)) = linked.resolve(file, data) else {
            return Ok(None);
        };
        let Some(mesh_doc) = linked.blend(mesh_file) else {
            return Ok(None);
        };
        let Some(raw_mesh) = mesh_doc.get(mesh_old).filter(|v| v.ty() == "Mesh") else {
            return Ok(None);
        };
        let mut mesh = mesh_doc.mesh(mesh_old)?;
        legacy::restore(mesh_doc, &mut mesh)?;
        let frame = scene.frame as f32 + scene.subframe;
        if raw_mesh.ptr("key") != 0
            && let Ok(positions) = shapes::positions(mesh_doc, &mesh, frame)
        {
            mesh.positions = positions;
            mesh.normals.clear();
            mesh.custom_normals = None;
        }
        let mut slots = Vec::new();
        for slot in &member.material_slots {
            slots.push(material_id(
                dir,
                linked,
                namespace,
                scene,
                &mut cache.materials,
                file,
                slot.material,
            )?);
        }
        if slots.is_empty() {
            slots.push(fallback_material(namespace, scene));
        }
        let mut remaining = usize::MAX;
        let mut eval_cage = None;
        let mut lowered = if member.modifiers.iter().any(|m| m.show_render) {
            match eval::lower_with_cage(
                mesh_doc,
                &mut mesh,
                member,
                &slots,
                None,
                &mut remaining,
                Some(&mut eval_cage),
            ) {
                Ok(result) => result,
                Err(_) => geometry::lower(&mesh, slots.clone())?,
            }
        } else {
            geometry::lower(&mesh, slots.clone())?
        };
        if lowered.uv.is_empty()
            && slots.iter().any(|slot| {
                let Some(material) = scene.materials.get(slot) else {
                    return false;
                };
                material
                    .nodes
                    .values()
                    .any(|n| matches!(n.ty, "image_texture" | "normal_map"))
                    || material.links.iter().any(|link| link.out == "UV")
            })
        {
            lowered.uv.resize(lowered.indices.len() * 3, [0.; 2]);
        }
        let color_src = eval_cage.as_ref().unwrap_or(&mesh);
        if !color_src.colors.is_empty() {
            geometry::colors(color_src, &mut lowered, scene)?;
        }
        let geometry = key(
            key(namespace, b"collection", file as u64),
            b"ME",
            member.old,
        );
        scene.meshes.insert(geometry, lowered);
        Ok(Some(geometry))
    })();
    cache
        .geometries
        .insert(entry, result.as_ref().copied().ok().flatten());
    result
}

fn rot(value: u32, bits: u32) -> u32 {
    value.rotate_left(bits)
}

fn hash_final(a: &mut u32, b: &mut u32, c: &mut u32) {
    *c ^= *b;
    *c = c.wrapping_sub(rot(*b, 14));
    *a ^= *c;
    *a = a.wrapping_sub(rot(*c, 11));
    *b ^= *a;
    *b = b.wrapping_sub(rot(*a, 25));
    *c ^= *b;
    *c = c.wrapping_sub(rot(*b, 16));
    *a ^= *c;
    *a = a.wrapping_sub(rot(*c, 4));
    *b ^= *a;
    *b = b.wrapping_sub(rot(*a, 14));
    *c ^= *b;
    *c = c.wrapping_sub(rot(*b, 24));
}

fn hash_int_2d(kx: u32, ky: u32) -> u32 {
    let base = 0xdead_beefu32.wrapping_add(2 << 2).wrapping_add(13);
    let mut a = base.wrapping_add(kx);
    let mut b = base.wrapping_add(ky);
    let mut c = base;
    hash_final(&mut a, &mut b, &mut c);
    c
}

fn hash_int(k: u32) -> u32 {
    hash_int_2d(k, 0)
}

fn hash_string(text: &str) -> u32 {
    let mut hash = 0u32;
    for byte in text.bytes() {
        hash = hash.wrapping_mul(37).wrapping_add(u32::from(byte));
    }
    hash
}

fn random_id(member: &str, indices: &[u32], root: &str, self_instance: bool) -> u32 {
    let mut id = hash_string(member);
    if indices.is_empty() {
        id = hash_int_2d(id, 0);
    } else {
        for &index in indices.iter().rev() {
            id = hash_int_2d(id, index);
        }
    }
    if !self_instance {
        id ^= hash_int(hash_string(root));
    }
    id
}

fn object_color(value: Option<Value<'_>>) -> Option<[f32; 4]> {
    let value = value?;
    let field = value.field("color").or_else(|| value.field("col"))?;
    if field.bytes().len() != 16 {
        return None;
    }
    let color = field.floats::<4>("");
    color.iter().all(|v| v.is_finite()).then_some(color)
}

fn instanced(doc: &Blend<'_>, object: &Object) -> bool {
    object.parent_old != 0
        && doc
            .get(object.parent_old)
            .filter(|v| v.ty() == "Object")
            .is_none_or(|v| v.int("transflag") & (OB_DUPLIVERTS | OB_DUPLIFACES) != 0)
}

/// Object flags as `blo_do_versions_300` leaves them for a file older than
/// 3.0.17: the three restriction bits, then ray visibility, holdout and
/// shadow catcher from the Cycles ID properties. `None` when a stored value
/// is not the integer 0 or 1, which the name-bound ray settings read alike.
fn versioned(file: &Blend<'_>, o: &Object) -> Option<Visibility> {
    fn named<'a>(group: Option<Value<'a>>, name: &str) -> Option<Value<'a>> {
        group?.list("data.group").find(|p| p.string("name") == name)
    }
    let root = file.get(o.old).and_then(|v| v.follow("id.properties"));
    let group = |name| named(root, name).filter(|p| p.int("type") == 6);
    let flag = |group, name, default| match named(group, name) {
        Some(p) => match (p.int("type"), p.int("data.val")) {
            (1, 0) => Some(false),
            (1, 1) => Some(true),
            (1 | 2 | 8 | 10, _) => None,
            _ => Some(default),
        },
        None => Some(default),
    };
    let (rays, cycles) = (group("cycles_visibility"), group("cycles"));
    Some(Visibility {
        hide_viewport: o.hide_viewport,
        hide_select: o.hide_select,
        hide_render: o.hide_render,
        hide_camera: o.object_type == 10 || !flag(rays, "camera", true)?,
        hide_diffuse: !flag(rays, "diffuse", true)?,
        hide_glossy: !flag(rays, "glossy", true)?,
        hide_transmission: !flag(rays, "transmission", true)?,
        hide_volume_scatter: !flag(rays, "scatter", true)?,
        hide_shadow: !flag(rays, "shadow", true)?,
        holdout: flag(cycles, "is_holdout", false)?,
        shadow_catcher: o.object_type == 10 || flag(cycles, "is_shadow_catcher", false)?,
        ..Visibility::default()
    })
}

/// Whether a shader tree of `material` reads a value Blender gives every
/// copy anew: Object Info's Random (`make_dupli`) or the Generated
/// coordinate taken from the instancer (`BlenderSync::sync_object`). The
/// worker derives both from the name a copy shares with its prototype.
fn per_copy(file: &Blend<'_>, material: Value<'_>) -> bool {
    let mut pending = vec![material.ptr("nodetree")];
    let mut seen = HashSet::new();
    while let Some(old) = pending.pop() {
        let Some(tree) = file.get(old).filter(|v| v.ty() == "bNodeTree") else {
            // A group linked from a library cannot be read here.
            if old != 0 {
                return true;
            }
            continue;
        };
        if !seen.insert(old) {
            continue;
        }
        let tree = NodeTree::from_value(tree);
        for node in &tree.nodes {
            let output = match node.idname.as_str() {
                "ShaderNodeObjectInfo" => "Random",
                "ShaderNodeTexCoord" if node.custom1 != 0 => "Generated",
                "ShaderNodeGroup" => {
                    pending.push(node.id);
                    continue;
                }
                _ => continue,
            };
            let socket = node
                .outputs
                .iter()
                .find(|s| s.identifier == output)
                .or_else(|| node.outputs.iter().find(|s| s.name == output));
            if socket.is_some_and(|s| tree.links.iter().any(|l| l.from_socket == s.old)) {
                return true;
            }
        }
    }
    false
}

/// Expand collection-instancing Empties for the render scene. Linked
/// libraries are resolved through the same confined graph as the rest of
/// the bridge; members without a scene entity receive one shared prototype
/// mesh evaluated in their defining document.
#[allow(dead_code)]
pub(in crate::blend_bridge) fn render_instances(
    file: &Blend<'_>,
    dir: &Path,
    scene: &mut Scene,
    namespace: Id,
    posed: impl Fn(u64) -> bool,
) -> Result<()> {
    let mut unused = HashMap::new();
    render_instances_ordered(file, dir, scene, namespace, posed, &mut unused)
}

pub(in crate::blend_bridge) fn render_instances_ordered(
    file: &Blend<'_>,
    dir: &Path,
    scene: &mut Scene,
    namespace: Id,
    posed: impl Fn(u64) -> bool,
    dupli_order: &mut HashMap<u64, Vec<Id>>,
) -> Result<()> {
    if scene.render.shutter[0] < scene.render.shutter[1]
        || file.evaluation() != InstanceMode::Render
    {
        return Ok(());
    }
    let mut objects: Vec<_> = file.objects().collect();
    if !objects.iter().any(Object::is_collection_instance) {
        return Ok(());
    }
    if file.ids("OB").any(|o| {
        o.follow("light_linking")
            .is_some_and(|l| l.ptr("receiver_collection") != 0 || l.ptr("blocker_collection") != 0)
    }) {
        return Ok(());
    }
    let version = (
        file.header().version,
        file.ids("GLOB").next().map_or(0, |v| v.int("subversion")),
    );
    let mut unread = HashSet::new();
    if version < (300, 17) {
        for o in &mut objects {
            if let Some(flags) = versioned(file, o) {
                o.visibility = flags;
                o.hide_camera = flags.hide_camera;
                o.holdout = flags.holdout;
                o.shadow_catcher = flags.shadow_catcher;
            } else {
                unread.insert(o.old);
            }
        }
    }
    animation::sample(file, &mut objects, scene.frame as f32 + scene.subframe);
    let id = |old: u64| key(namespace, b"OB", old);
    let mut roots = HashMap::new();
    let mut merged_roots = HashSet::new();
    for o in &mut objects {
        let entity = scene.entities.get(&id(o.old));
        if let Some(entity) = entity
            && o.is_collection_instance()
            && entity.visibility != 0
        {
            let indirect = o.visibility.hide_camera && !o.hide_camera;
            roots.insert(o.old, (indirect, o.visibility.holdout));
            if entity.geometry != [0; 16] {
                merged_roots.insert(o.old);
            }
        }
        o.visibility.hide_render = o.hide_render;
        o.visibility.hide_camera = o.hide_camera;
        o.visibility.holdout = o.holdout;
        if let Some(entity) = entity
            && Mat4::from_cols_array_2d(&o.matrix_world).determinant() != 0.
        {
            o.matrix_world = matrix(entity.transform).to_cols_array_2d();
        }
    }
    let starts: HashSet<_> = roots.keys().copied().collect();
    let linked = file.open_linked_files(dir);
    let Ok(found) = linked.collection_instances_with(
        &objects,
        &starts,
        InstanceMode::Render,
        InstanceLimits::default(),
    ) else {
        return Ok(());
    };
    let authored: HashMap<_, _> = objects
        .iter()
        .filter(|o| !unread.contains(&o.old))
        .map(|o| (o.old, o.clone()))
        .collect();
    let color_label = scene.resources.string("color")?;
    let dupli_label = scene.resources.string("dupli")?;
    let mut prototypes = Prototypes::default();
    let mut linked_objects = HashMap::new();
    let mut copied_roots = HashSet::new();
    for instance in found {
        let Some(empty) = authored.get(&instance.path[0]) else {
            continue;
        };
        let Some(&(indirect, holdout)) = roots.get(&instance.path[0]) else {
            continue;
        };
        let member = if instance.file == 0 {
            let Some(member) = authored.get(&instance.object.old) else {
                continue;
            };
            member.clone()
        } else {
            let entry = (instance.file, instance.object.old);
            let cached = linked_objects.entry(entry).or_insert_with(|| {
                let doc = linked.blend(instance.file)?;
                let mut raw = doc.object(instance.object.old);
                if let Some(object) = raw.as_mut() {
                    let doc_version = (
                        doc.header().version,
                        doc.ids("GLOB").next().map_or(0, |v| v.int("subversion")),
                    );
                    if doc_version < (300, 17) {
                        if let Some(flags) = versioned(doc, object) {
                            object.visibility = flags;
                            object.hide_camera = flags.hide_camera;
                            object.holdout = flags.holdout;
                            object.shadow_catcher = flags.shadow_catcher;
                        } else {
                            raw = None;
                        }
                    }
                    if let Some(object) = raw.as_mut() {
                        object.visibility.hide_render = object.hide_render;
                        object.visibility.hide_camera = object.hide_camera;
                        object.visibility.holdout = object.holdout;
                    }
                }
                raw
            });
            let Some(member) = cached else {
                continue;
            };
            member.clone()
        };
        if member.object_type == 5 {
            continue;
        }
        let Some(member_doc) = linked.blend(instance.file) else {
            continue;
        };
        if instanced(member_doc, &member) || instanced(file, empty) {
            continue;
        }
        let mut instancer = member.transflag & OB_DUPLI;
        if version < (300, 39)
            && member.object_type != 0
            && member_doc.get(member.instance_collection).is_some()
        {
            instancer &= !OB_DUPLICOLLECTION;
        }
        if member.duplicator_visibility_flag & OB_DUPLI_FLAG_RENDER == 0
            && (instancer != 0
                || member_doc
                    .get(member.old)
                    .is_some_and(|v| v.list("particlesystem").next().is_some()))
        {
            continue;
        }
        let mut path_ok = true;
        for (index, &old) in instance.path.iter().enumerate().step_by(2) {
            let defining = *instance.path_files.get(index).unwrap_or(&0);
            let ok = if defining == 0 && scene.entities.contains_key(&id(old)) {
                posed(old)
            } else {
                let parented = |doc: &Blend<'_>| {
                    let mut current = old;
                    let mut seen = HashSet::new();
                    while seen.insert(current) {
                        let Some(value) = doc.get(current).filter(|v| v.ty() == "Object") else {
                            return false;
                        };
                        if value.ptr("constraints.first") != 0 {
                            return false;
                        }
                        let parent = value.ptr("parent");
                        if parent == 0 {
                            return true;
                        }
                        current = parent;
                    }
                    false
                };
                linked.blend(defining).is_some_and(parented)
            };
            if !ok {
                path_ok = false;
                break;
            }
        }
        if !path_ok {
            continue;
        }
        if holdout != member.holdout || empty.shadow_catcher && !member.shadow_catcher {
            continue;
        }
        let mut rays = visibility(&member) & visibility(empty);
        if indirect && !holdout {
            rays &= !1;
        }
        if rays == 0 {
            continue;
        }
        let transform = world_transform(&instance.object);
        let pose = matrix(transform);
        if !pose.is_finite() || pose.determinant() == 0. {
            continue;
        }
        let mut geometry = [0u8; 16];
        let mut override_slots: ba_scene_graph::H = ba_scene_graph::NULL;
        let mut light_data = None;
        if member.object_type == 10 {
            let Some(raw) = member_doc.get(member.old) else {
                continue;
            };
            let Some((light_file, light_old)) = linked.resolve(instance.file, raw.ptr("data"))
            else {
                continue;
            };
            let Some(doc) = linked.blend(light_file) else {
                continue;
            };
            let Some(light) = doc.light(light_old) else {
                continue;
            };
            light_data = Some((doc, light_file, light));
        } else {
            let source = if instance.file == 0 {
                scene
                    .entities
                    .get(&id(member.old))
                    .filter(|entity| entity.geometry != [0; 16])
                    .map(|entity| (entity.geometry, entity.override_slots))
            } else {
                None
            };
            if let Some((source_geometry, slots)) = source {
                geometry = source_geometry;
                override_slots = slots;
            } else {
                let Some(prototype_geometry) = prototype(
                    dir,
                    &linked,
                    namespace,
                    scene,
                    &mut prototypes,
                    instance.file,
                    &member,
                )?
                else {
                    continue;
                };
                geometry = prototype_geometry;
            }
        }
        let name = if member.name.is_empty() {
            ba_scene_graph::NULL
        } else {
            scene.resources.string(&member.name)?
        };
        let mut attrs = Vec::new();
        if let Some(color) = object_color(file.get(empty.old)).filter(|c| *c != [1.; 4]) {
            let data = scene.resources.raw(
                8,
                color.into_iter().flat_map(geometry::color_bytes).collect(),
            )?;
            attrs.push(Attribute {
                name: color_label,
                domain: 9,
                format: 8,
                semantic: 0,
                flags: 0,
                count: 1,
                data,
            });
        }
        let self_instance = instance.file == 0 && member.old == empty.old;
        let dupli = random_id(&member.name, &instance.indices, &empty.name, self_instance);
        // Entity attributes are validated as canonical float streams. Split
        // the 32-bit Blender random id into two exact 16-bit floats.
        let split = [
            f32::from(u16::try_from(dupli & 0xffff)?),
            f32::from(u16::try_from(dupli >> 16)?),
            0.,
            0.,
        ];
        let data = scene.resources.raw(
            8,
            split.into_iter().flat_map(geometry::color_bytes).collect(),
        )?;
        attrs.push(Attribute {
            name: dupli_label,
            domain: 9,
            format: 8,
            semantic: 0,
            flags: 0,
            count: 1,
            data,
        });
        let attrs = scene.resources.attributes(&mut attrs)?;
        let mut entity = Entity::new(
            instance.path[1..]
                .iter()
                .fold(id(instance.path[0]), |scope, &old| {
                    key(scope, b"instance", old)
                }),
        );
        entity.name = name;
        entity.geometry = geometry;
        entity.override_slots = override_slots;
        entity.visibility = rays;
        entity.transform = transform;
        entity.attrs = attrs;
        let entity_id = entity.id;
        if !scene.entities.contains_key(&entity_id) {
            copied_roots.insert(instance.path[0]);
        }
        dupli_order
            .entry(instance.path[0])
            .or_default()
            .push(entity_id);
        scene.entities.entry(entity_id).or_insert(entity);
        if let Some((doc, light_file, light)) = light_data {
            let base = base_dir(dir, &linked, light_file);
            let record =
                crate::blend_bridge::lower_light(doc, entity_id, &light, pose, scene, &base)?;
            scene.lights.insert(entity_id, record);
        }
    }
    for old in merged_roots {
        if copied_roots.contains(&old)
            && let Some(entity) = scene.entities.get_mut(&id(old))
        {
            entity.visibility = 0;
        }
    }
    Ok(())
}

/// Blender draws a collection member once for every enclosing Empty and
/// shares the member's evaluated geometry between the copies. A prototype
/// that is itself a scene object already owns that geometry, so each
/// occurrence becomes one more entity bound to it. `posed` tells whether
/// an object's entity holds its evaluated world matrix.
pub(in crate::blend_bridge) fn instances(
    file: &Blend<'_>,
    scene: &mut Scene,
    id: &impl Fn(u64) -> Id,
    posed: impl Fn(u64) -> bool,
) {
    // Instance motion has no shutter samples.
    if scene.render.shutter[0] < scene.render.shutter[1]
        || file.evaluation() != InstanceMode::Render
    {
        return;
    }
    let mut objects: Vec<_> = file.objects().collect();
    if !objects.iter().any(Object::is_collection_instance) {
        return;
    }
    // A copy takes its light sets from the Empty or the member; the ray
    // settings the worker binds by name only describe the member.
    if file.ids("OB").any(|o| {
        o.follow("light_linking")
            .is_some_and(|l| l.ptr("receiver_collection") != 0 || l.ptr("blocker_collection") != 0)
    }) {
        return;
    }
    let version = (
        file.header().version,
        file.ids("GLOB").next().map_or(0, |v| v.int("subversion")),
    );
    let mut unread = HashSet::new();
    if version < (300, 17) {
        for o in &mut objects {
            if let Some(flags) = versioned(file, o) {
                o.visibility = flags;
                o.hide_camera = flags.hide_camera;
                o.holdout = flags.holdout;
                o.shadow_catcher = flags.shadow_catcher;
            } else {
                unread.insert(o.old);
            }
        }
    }
    animation::sample(file, &mut objects, scene.frame as f32 + scene.subframe);
    // Cycles reads Indirect Only and Holdout from the base of the Empty
    // that starts an expansion, never from a member's or nested Empty's.
    let mut roots = HashMap::new();
    for o in &mut objects {
        let entity = scene.entities.get(&id(o.old));
        if let Some(entity) = entity
            && o.is_collection_instance()
            && entity.visibility != 0
            && entity.geometry == [0; 16]
        {
            let indirect = o.visibility.hide_camera && !o.hide_camera;
            roots.insert(o.old, (indirect, o.visibility.holdout));
        }
        o.visibility.hide_render = o.hide_render;
        o.visibility.hide_camera = o.hide_camera;
        o.visibility.holdout = o.holdout;
        // Constraints and moved parents are resolved on the entity.
        if let Some(entity) = entity
            && Mat4::from_cols_array_2d(&o.matrix_world).determinant() != 0.
        {
            o.matrix_world = matrix(entity.transform).to_cols_array_2d();
        }
    }
    let starts = roots.keys().copied().collect();
    let Ok(found) = file.collection_instances_with(
        &objects,
        &starts,
        InstanceMode::Render,
        InstanceLimits::default(),
    ) else {
        return;
    };
    let authored: HashMap<_, _> = objects
        .iter()
        .filter(|o| !unread.contains(&o.old))
        .map(|o| (o.old, o))
        .collect();
    // A library material is bound by object name once it is lowered, so a
    // slot without a local material may hold any graph of the scene.
    let foreign = file.libraries().next().is_some()
        && scene.materials.values().any(|graph| {
            graph.links.iter().any(|l| {
                graph.nodes.get(&l.src).is_some_and(|n| match n.ty {
                    "object_info" => l.out == "random",
                    "texture_coordinate" => {
                        l.out == "generated"
                            && n.params.get("from_dupli") == Some(&shader::Value::Bool(true))
                    }
                    _ => false,
                })
            })
        });
    let mut shading = HashMap::new();
    // `deg_object_hide_original`: a render hides an object its parent
    // instances on vertices or faces, as a copy and as an instancer.
    let instanced = |o: &Object| {
        o.parent_old != 0
            && file
                .get(o.parent_old)
                .filter(|v| v.ty() == "Object")
                .is_none_or(|v| v.int("transflag") & (OB_DUPLIVERTS | OB_DUPLIFACES) != 0)
    };
    // A copy is drawn in the object colour of its Empty.
    let white = |old: u64| {
        file.get(old)
            .and_then(|v| v.field("color").or_else(|| v.field("col")))
            .is_none_or(|v| v.bytes().len() != 16 || v.floats::<4>("") == [1.; 4])
    };
    for instance in found {
        let (Some(source), Some(&member), Some(&empty)) = (
            scene
                .entities
                .get(&id(instance.object.old))
                .filter(|e| e.geometry != [0; 16]),
            authored.get(&instance.object.old),
            authored.get(&instance.path[0]),
        ) else {
            continue;
        };
        // Blender never draws a metaball as a copy (`no_draw` in
        // `make_dupli`, `DEG_iterator_dupli_is_visible`).
        if member.object_type == 5 {
            continue;
        }
        if member.material_slots.iter().any(|s| {
            *shading.entry(s.material).or_insert_with(|| {
                match file.get(s.material).filter(|v| v.ty() == "Material") {
                    Some(material) => per_copy(file, material),
                    None => foreign,
                }
            })
        }) {
            continue;
        }
        // Whether a stack evaluates is only known after this point; one
        // that does not leaves the copy with the authored mesh.
        if member.modifiers.iter().any(|m| m.show_render) {
            continue;
        }
        if instanced(member) || instanced(empty) {
            continue;
        }
        // Before 3.0.39 `do_versions_after_linking_280` takes the collection
        // and its flag from anything but an Empty.
        let mut instancer = member.transflag & OB_DUPLI;
        if version < (300, 39)
            && member.object_type != 0
            && file.get(member.instance_collection).is_some()
        {
            instancer &= !OB_DUPLICOLLECTION;
        }
        // `BKE_object_visibility`: an emitter or instancer whose Show
        // Instancer is off for renders is not drawn itself.
        if member.duplicator_visibility_flag & OB_DUPLI_FLAG_RENDER == 0
            && (instancer != 0
                || file
                    .get(member.old)
                    .is_some_and(|v| v.list("particlesystem").next().is_some()))
        {
            continue;
        }
        // The path alternates Empties and collections and ends at the member.
        // An Empty outside the scene has no entity to hold a solved pose.
        if !instance.path.iter().step_by(2).all(|&old| {
            if scene.entities.contains_key(&id(old)) {
                posed(old)
            } else {
                file.get(old)
                    .is_some_and(|v| v.ptr("parent") == 0 && v.ptr("constraints.first") == 0)
            }
        }) {
            continue;
        }
        let (indirect, holdout) = roots[&empty.old];
        if holdout != member.holdout
            || empty.shadow_catcher && !member.shadow_catcher
            || !white(empty.old)
        {
            continue;
        }
        let mut entity = Entity::new(
            instance.path[1..]
                .iter()
                .fold(id(instance.path[0]), |scope, &old| {
                    key(scope, b"instance", old)
                }),
        );
        entity.name = source.name;
        entity.geometry = source.geometry;
        entity.override_slots = source.override_slots;
        entity.visibility = visibility(member) & visibility(empty);
        if indirect && !holdout {
            entity.visibility &= !1;
        }
        entity.transform = world_transform(&instance.object);
        let pose = matrix(entity.transform);
        if entity.visibility != 0 && pose.is_finite() && pose.determinant() != 0. {
            scene.entities.entry(entity.id).or_insert(entity);
        }
    }
}
