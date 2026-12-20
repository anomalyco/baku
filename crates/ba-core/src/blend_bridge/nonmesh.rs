//! Project renderable data into the existing per-frame mesh bindings. Work
//! on the sampled object list only: the file still contains the original
//! data pointers and editable polygon cages.
#[path = "collection_geometry.rs"]
mod collection_geometry;
#[path = "polygon_caps.rs"]
pub(super) mod polygon_caps;

use ba_blend::{
    Blend,
    mesh::Mesh,
    scene::{Object, ObjectType},
};
use std::collections::{BTreeMap, HashMap};

/// Reserve one evaluated data key per shared cage. Object and mesh ID
/// blocks have distinct global addresses. Use the first user's OB address
/// so the ME entry is still available to users with modifiers.
pub(in crate::blend_bridge) fn prepare(file: &Blend<'_>, objects: &mut [Object]) {
    collection_geometry::bind(file, objects);
    let mut bindings = HashMap::new();
    let mut remaining = 1_000_000usize;
    for o in objects {
        // Geometry generated from an empty input has no authored slots.
        // Bind the single supported Set Material before allocating BSG1 IDs.
        if o.material_slots.is_empty()
            && let Some(m) = o.modifiers.iter().find(|m| m.show_render)
            && m.kind == "NODES"
            && let Some(group) = file.get(m.old).and_then(|v| v.follow("node_group"))
        {
            use ba_blend::material::{NodeTree, SocketValue};
            let tree = NodeTree::from_value(group);
            let mut nodes = tree
                .nodes
                .iter()
                .filter(|n| n.idname == "GeometryNodeSetMaterial");
            if let Some(node) = nodes.next()
                && nodes.next().is_none()
                && let Some(SocketValue::Material(old)) = node
                    .inputs
                    .iter()
                    .find(|s| s.name == "Material")
                    .map(|s| &s.default)
                && *old != 0
            {
                o.material_slots.push(ba_blend::scene::MaterialSlot {
                    index: 0,
                    material: *old,
                    name: String::new(),
                    linked_to_object: true,
                });
            }
        }
        match o.ty {
            ObjectType::Mesh if !o.modifiers.iter().any(|m| m.show_render) => {
                let key = bindings.entry(o.data).or_insert_with(|| {
                    let data = file.get(o.data)?;
                    let corners =
                        usize::try_from(data.int("corners_num").max(data.int("totloop"))).ok()?;
                    let verts =
                        usize::try_from(data.int("verts_num").max(data.int("totvert"))).ok()?;
                    let cost = corners.max(verts);
                    if corners == 0 || cost > remaining || !polygon_caps::has_ngons(data) {
                        return None;
                    }
                    remaining -= cost;
                    Some(o.old)
                });
                if let Some(address) = key {
                    o.data = *address;
                }
            }
            ObjectType::Font
            | ObjectType::Curve
            | ObjectType::Curves
            | ObjectType::PointCloud
            | ObjectType::Metaball => o.ty = ObjectType::Mesh,
            _ => {}
        }
    }
}

pub(in crate::blend_bridge) fn collect(
    file: &Blend<'_>,
    objects: &[Object],
    out: &mut BTreeMap<u64, Mesh>,
) {
    let mut remaining = 2_000_000usize;
    collection_geometry::collect(file, objects, out, &mut remaining);
    let mut visited = std::collections::HashSet::new();
    for o in objects {
        if o.ty != ObjectType::Mesh || !visited.insert(o.data) {
            continue;
        }
        let Some(data) = file.get(o.data) else {
            continue;
        };
        let mesh = match data.ty() {
            "Object" if data.int("type") == 1 => {
                let Ok(mut mesh) = file.mesh(data.ptr("data")) else {
                    continue;
                };
                polygon_caps::split(&mut mesh);
                mesh.old = o.data;
                out.insert(o.data, mesh);
                continue;
            }
            _ if remaining == 0 => continue,

            "Curve" if o.object_type == 4 => ba_blend::font::tessellate(file, o.data),
            "Curve" => ba_blend::curves::tessellate(file, o.data),
            "Curves" | "PointCloud" => ba_blend::strands::tessellate(file, o.data),
            "MetaBall" => ba_blend::metaballs::tessellate(file, o.data),
            _ => continue,
        };
        let Some(mut mesh) = mesh else { continue };
        if mesh.corner_verts.is_empty() {
            continue;
        }
        let work = mesh.corner_verts.len().max(mesh.positions.len());
        if work > remaining {
            remaining = 0;
            continue;
        }
        remaining -= work;
        mesh.old = o.data;
        mesh.name = data.id_name().to_owned();
        out.insert(o.data, mesh);
    }
}
