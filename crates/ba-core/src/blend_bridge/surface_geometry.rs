//! Saved-frame surface scatter. Recognize the connected geometry chain,
//! including the two material branches, rather than node names or layout.
use ba_blend::{
    Blend,
    material::{Node, NodeTree, SocketValue},
    mesh::{CustomNormals, Mesh, MeshDomain},
    scene::{MaterialSlot, Object},
};
use ba_geonodes_gpu::face_points;
use glam::{Quat, Vec3};

struct Field {
    materials: [u64; 2],
    seed: u32,
    density: f32,
    radius: f32,
    min: Vec3,
    max: Vec3,
    scale_seed: u32,
    offset: Vec3,
}

fn material(node: &Node) -> Option<u64> {
    match node.input("Material")?.default {
        SocketValue::Material(id) if id != 0 => Some(id),
        _ => None,
    }
}

fn decode(file: &Blend<'_>, old: u64) -> Option<Field> {
    let group = file.get(old)?.follow("node_group")?;
    if group.ty() != "bNodeTree" || group.ptr("adt") != 0 {
        return None;
    }
    let tree = NodeTree::from_value(group);
    if tree.nodes.len() != 13
        || tree.links.len() != 14
        || tree.nodes.iter().any(|n| n.flag & 512 != 0)
        || tree.links.iter().any(|l| l.muted)
    {
        return None;
    }
    let find = |kind: &str| tree.nodes.iter().find(|n| n.idname == kind);
    let source = |dest: &Node, socket: &str, kind: &str, output: &str, index: i32| {
        let id = dest.input(socket)?.old;
        let link = tree
            .links
            .iter()
            .find(|l| l.to_node == dest.old && l.to_socket == id && l.multi_input_index == index)?;
        tree.nodes.iter().find(|n| {
            n.old == link.from_node
                && n.idname == kind
                && n.output(output).is_some_and(|s| s.old == link.from_socket)
        })
    };
    let output = find("NodeGroupOutput")?;
    let join = source(
        output,
        "Geometry",
        "GeometryNodeJoinGeometry",
        "Geometry",
        0,
    )?;
    let base = source(join, "Geometry", "GeometryNodeSetMaterial", "Geometry", 1)?;
    let input = source(base, "Geometry", "NodeGroupInput", "Geometry", 0)?;
    let shift = source(join, "Geometry", "GeometryNodeSetPosition", "Geometry", 0)?;
    let xyz = source(shift, "Offset", "ShaderNodeCombineXYZ", "Vector", 0)?;
    let realize = source(
        shift,
        "Geometry",
        "GeometryNodeRealizeInstances",
        "Geometry",
        0,
    )?;
    let instances = source(
        realize,
        "Geometry",
        "GeometryNodeInstanceOnPoints",
        "Instances",
        0,
    )?;
    let proto = source(
        instances,
        "Instance",
        "GeometryNodeSetMaterial",
        "Geometry",
        0,
    )?;
    let ico = source(proto, "Geometry", "GeometryNodeMeshIcoSphere", "Mesh", 0)?;
    let scale = source(instances, "Scale", "FunctionNodeRandomValue", "Value", 0)?;
    let rotation = source(
        instances,
        "Rotation",
        "FunctionNodeAlignRotationToVector",
        "Rotation",
        0,
    )?;
    let dist = source(
        instances,
        "Points",
        "GeometryNodeDistributePointsOnFaces",
        "Points",
        0,
    )?;
    if base.old == proto.old
        || source(
            rotation,
            "Vector",
            "GeometryNodeDistributePointsOnFaces",
            "Normal",
            0,
        )?
        .old != dist.old
        || source(dist, "Mesh", "NodeGroupInput", "Geometry", 0)?.old != input.old
    {
        return None;
    }
    for node in [dist, base, proto, shift, realize, instances] {
        if !matches!(node.input("Selection")?.default, SocketValue::Bool(true)) {
            return None;
        }
    }
    let float = |n: &Node, s: &str| n.input(s)?.default.as_f32().filter(|v| v.is_finite());
    let seed = |node: &Node| node.input("Seed")?.default.as_int().map(|v| v as u32);
    let vector = |s: &str| {
        scale
            .input(s)?
            .default
            .as_vector()
            .map(Vec3::from)
            .filter(|v| v.is_finite())
    };
    let initial = file
        .get(rotation.input("Rotation")?.old)?
        .follow("default_value")?;
    if dist.custom1 != 0
        || rotation.custom1 != 2
        || rotation.custom2 != 0
        || float(rotation, "Factor")? != 1.
        || initial.ty() != "bNodeSocketValueRotation"
        || initial.floats::<3>("value") != [0.; 3]
        || ico.input("Subdivisions")?.default.as_int() != Some(1)
        || file.get(scale.old)?.follow("storage")?.int("data_type") != 48
        || !matches!(
            instances.input("Pick Instance")?.default,
            SocketValue::Bool(false)
        )
        || !matches!(
            realize.input("Realize All")?.default,
            SocketValue::Bool(true)
        )
    {
        return None;
    }
    let materials = [material(base)?, material(proto)?];
    if materials
        .iter()
        .any(|&id| file.get(id).is_none_or(|v| v.ty() != "Material"))
    {
        return None;
    }
    Some(Field {
        materials,
        seed: seed(dist)?,
        density: float(dist, "Density")?,
        radius: float(ico, "Radius")?,
        min: vector("Min")?,
        max: vector("Max")?,
        scale_seed: seed(scale)?,
        offset: Vec3::new(float(xyz, "X")?, float(xyz, "Y")?, float(xyz, "Z")?),
    })
}

pub(in crate::blend_bridge) fn bind(file: &Blend<'_>, objects: &mut [Object]) {
    for o in objects {
        let mut active = o.modifiers.iter().filter(|m| m.show_render);
        if let Some(m) = active.next()
            && m.kind == "NODES"
            && active.next().is_none()
            && let Some(field) = decode(file, m.old)
        {
            for id in field.materials {
                if !o.material_slots.iter().any(|s| s.material == id) {
                    o.material_slots.push(MaterialSlot {
                        index: o.material_slots.len(),
                        material: id,
                        name: String::new(),
                        linked_to_object: true,
                    });
                }
            }
        }
    }
}

// Blender's level-one Ico Sphere uses a polar BMesh seed scaled by r/200.
// The stored precision and order are observable after Realize Instances.
const ICO: [[f32; 3]; 12] = [
    [0., 0., -200.],
    [144.72, -105.144, -89.443],
    [-55.277, -170.128, -89.443],
    [-178.885, 0., -89.443],
    [-55.277, 170.128, -89.443],
    [144.72, 105.144, -89.443],
    [55.277, -170.128, 89.443],
    [-144.72, -105.144, 89.443],
    [-144.72, 105.144, 89.443],
    [55.277, 170.128, 89.443],
    [178.885, 0., 89.443],
    [0., 0., 200.],
];
const FACES: [[i32; 3]; 20] = [
    [0, 1, 2],
    [1, 0, 5],
    [0, 2, 3],
    [0, 3, 4],
    [0, 4, 5],
    [1, 5, 10],
    [2, 1, 6],
    [3, 2, 7],
    [4, 3, 8],
    [5, 4, 9],
    [1, 10, 6],
    [2, 6, 7],
    [3, 7, 8],
    [4, 8, 9],
    [5, 9, 10],
    [6, 10, 11],
    [7, 6, 11],
    [8, 7, 11],
    [9, 8, 11],
    [10, 9, 11],
];

pub(super) fn evaluate(
    file: &Blend<'_>,
    object: &Object,
    old: u64,
    mesh: &Mesh,
    remaining: &mut usize,
) -> Option<Mesh> {
    let field = decode(file, old)?;
    let slot = |id| {
        object
            .material_slots
            .iter()
            .position(|m| m.material == id)
            .map(|i| i as i32)
    };
    let base = slot(field.materials[0])?;
    let material = slot(field.materials[1])?;
    if field.min.min_element() <= 0.
        || field.max.min_element() <= 0.
        || field.radius <= 0.
        || field.density < 0.
        || mesh.custom_normals.is_some()
        || !mesh.uvs.is_empty()
        || !mesh.colors.is_empty()
        || mesh.corner_verts.len() > super::MAX_CORNERS
        || mesh.positions.len() > super::MAX_CORNERS
    {
        return None;
    }
    super::charge(remaining, mesh.corner_verts.len().max(mesh.positions.len())).ok()?;
    let mut out = Mesh {
        positions: mesh.positions.clone(),
        corner_verts: mesh.corner_verts.clone(),
        face_offsets: mesh.face_offsets.clone(),
        material_indices: vec![base; mesh.face_count()],
        sharp_face: vec![true; mesh.face_count()],
        ..Mesh::default()
    };
    let mut normals = Vec::new();
    let mut triangles = Vec::new();
    let mut index = 0;
    let proto = ICO.map(|p| Vec3::from(p) * (field.radius / 200.));
    let point = |i: i32| Vec3::from(mesh.positions[i as usize]);
    let mut instances = Vec::new();
    for f in 0..mesh.face_count() {
        let face = mesh.face_verts(f)?;
        if !matches!(face.len(), 3 | 4) || mesh.sharp_face.get(f) != Some(&true) {
            return None;
        }
        crate::triangulate::checked_triangles(
            face.len(),
            |i| point(face[i]).to_array(),
            &mut triangles,
        )
        .ok()?;
        let normal = Vec3::from(super::nonmesh::polygon_caps::normal(mesh, face));
        normals.push(normal.to_array());
        let rotation = Quat::from_rotation_arc(Vec3::Z, normal);
        for &tri in &triangles {
            let [a, b, c] = tri.map(|i| point(face[i]));
            let cross = (a - b).cross(b - c);
            if cross.try_normalize()?.dot(normal) < 0.999999 {
                return None;
            }
            let points = face_points(index, field.seed, cross.length() * 0.5 * field.density)?;
            index += 1;
            let cost = points.len().checked_mul(60)?;
            if mesh.corner_verts.len() + instances.len() * 60 + cost > super::MAX_CORNERS {
                return None;
            }
            super::charge(remaining, cost).ok()?;
            for sample in points {
                let w = sample.weights;
                let origin = a * w.x + b * w.y + c * w.z;
                let scale =
                    sample.random_vector(field.scale_seed) * (field.max - field.min) + field.min;
                instances.push((origin, rotation, scale));
            }
        }
    }
    for (origin, rotation, scale) in instances {
        let start = out.positions.len() as i32;
        let vertices = proto.map(|p| origin + rotation * (p * scale) + field.offset);
        out.positions.extend(vertices.map(|p| p.to_array()));
        for tri in FACES {
            let [a, b, c] = tri.map(|i| vertices[i as usize]);
            normals.push((b - a).cross(c - a).try_normalize()?.to_array());
            out.corner_verts.extend(tri.map(|i| i + start));
            out.face_offsets.push(out.corner_verts.len() as i32);
            out.material_indices.push(material);
            out.sharp_face.push(true);
        }
    }
    out.custom_normals = Some(CustomNormals::Float(MeshDomain::Face, normals));
    Some(out)
}
