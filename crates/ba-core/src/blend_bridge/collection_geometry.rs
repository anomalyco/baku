//! A collection prototype lives in the Empty's local coordinates. Repeated
//! Empties reference one BSG1 mesh, while the sidecar keeps their authored
//! transforms and the original off-scene source objects.
use crate::blend_bridge::{animation, key, matrix, visibility, world_transform};
use ba_blend::{
    Blend, Value,
    material::NodeTree,
    mesh::Mesh,
    scene::{Instance, InstanceLimits, InstanceMode, MaterialSlot, Object, Visibility},
};
use ba_scene_graph::{Entity, Id, Scene, shader};
use glam::Mat4;
use std::collections::{BTreeMap, HashMap, HashSet};

const OB_DUPLIVERTS: i64 = 1 << 4;
const OB_DUPLIFACES: i64 = 1 << 9;
const OB_DUPLICOLLECTION: i16 = 1 << 8;
const OB_DUPLI: i16 = (1 << 4) | OB_DUPLICOLLECTION | (1 << 9) | (1 << 11);
const OB_DUPLI_FLAG_RENDER: u8 = 1 << 1;
const LIMITS: InstanceLimits = InstanceLimits {
    max_instances: 16_384,
    max_depth: 8,
    max_work: 250_000,
};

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
    if let Ok(instances) =
        file.collection_instances_with(objects, &roots, InstanceMode::Render, LIMITS)
    {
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
        for _ in 0..64 {
            if old == 0 {
                return true;
            }
            if direct.contains(&old) {
                return false;
            }
            let Some(&parent) = parents.get(&old) else {
                return false;
            };
            old = parent;
        }
        false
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
    let mut remaining = 250_000usize;
    for o in objects {
        if o.is_collection_instance()
            && let Some(slots) = groups.get(&o.instance_collection)
            && slots.len() <= remaining.min(4096)
        {
            remaining -= slots.len();
            o.ty = ba_blend::scene::ObjectType::Mesh;
            o.data = o.instance_collection;
            o.material_slots = slots.clone();
        }
    }
}

pub(super) fn collect(
    file: &Blend<'_>,
    objects: &[Object],
    out: &mut BTreeMap<u64, Mesh>,
    remaining: &mut usize,
) {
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
            if cost == 0 || cost > *remaining {
                continue;
            }
            *remaining -= cost;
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
        hide_camera: !flag(rays, "camera", true)?,
        hide_diffuse: !flag(rays, "diffuse", true)?,
        hide_glossy: !flag(rays, "glossy", true)?,
        hide_transmission: !flag(rays, "transmission", true)?,
        hide_volume_scatter: !flag(rays, "scatter", true)?,
        hide_shadow: !flag(rays, "shadow", true)?,
        holdout: flag(cycles, "is_holdout", false)?,
        shadow_catcher: flag(cycles, "is_shadow_catcher", false)?,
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
    let Ok(found) = file.collection_instances_with(&objects, &starts, InstanceMode::Render, LIMITS)
    else {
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
