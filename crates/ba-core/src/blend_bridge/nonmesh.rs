//! Project renderable data into the existing per-frame mesh bindings. Work
//! on the sampled object list only: the file still contains the original
//! data pointers and editable polygon cages.
#[path = "collection_geometry.rs"]
mod collection_geometry;
#[allow(unused_imports)]
pub(in crate::blend_bridge) use collection_geometry::{
    instances, render_instances, render_instances_ordered,
};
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
    let render = file.evaluation() == ba_blend::scene::InstanceMode::Render;
    if render {
        collection_geometry::bind(file, objects);
        super::particle_geometry::bind(file, objects);
    }
    super::nodes_geometry::bind(file, objects);
    let mut bindings = HashMap::new();
    // Shared data with a stack may fall back to the original ME binding.
    // Keep that same cage for every unmodified user in this case.
    let stacked: std::collections::HashSet<_> = objects
        .iter()
        .filter(|o| o.modifiers.iter().any(|m| m.show_render))
        .map(|o| o.data)
        .collect();
    let mut nodes_budget = usize::MAX;
    for o in objects {
        if !render && o.ty != ObjectType::Mesh {
            continue;
        }
        // Resolve material bindings only for a supported complete generator.
        let mut active = o.modifiers.iter().filter(|m| m.show_render);
        if let Some(m) = active.next()
            && m.kind == "NODES"
            && active.next().is_none()
            && let Some((_, old)) = super::node_curve::evaluate(file, m.old, &mut nodes_budget)
            && !o.material_slots.iter().any(|slot| slot.material == old)
        {
            o.material_slots.push(ba_blend::scene::MaterialSlot {
                index: o.material_slots.len(),
                material: old,
                name: String::new(),
                linked_to_object: true,
            });
        }
        match o.ty {
            ObjectType::Mesh if !stacked.contains(&o.data) => {
                let key = bindings.entry(o.data).or_insert_with(|| {
                    let data = file.get(o.data)?;
                    let corners =
                        usize::try_from(data.int("corners_num").max(data.int("totloop"))).ok()?;
                    let verts =
                        usize::try_from(data.int("verts_num").max(data.int("totvert"))).ok()?;
                    if corners == 0 || verts == 0 || !polygon_caps::has_ngons(data) {
                        return None;
                    }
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
    if file.evaluation() == ba_blend::scene::InstanceMode::Render {
        collection_geometry::collect(file, objects, out);
    }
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
            "Curve" if o.object_type == 4 => ba_blend::font::tessellate(file, o.data),
            "Curve" => ba_blend::curves::tessellate(file, o.data),
            "Curves" => crate::blend_bridge::surface::strand_proxy::get(file, o.data)
                .map(|proxy| proxy.mesh.clone()),
            "PointCloud" => ba_blend::strands::tessellate(file, o.data),
            "MetaBall" => ba_blend::metaballs::tessellate(file, o.data),
            _ => continue,
        };
        let Some(mut mesh) = mesh else { continue };
        if mesh.corner_verts.is_empty() {
            continue;
        }
        mesh.old = o.data;
        mesh.name = data.id_name().to_owned();
        out.insert(o.data, mesh);
    }
}
