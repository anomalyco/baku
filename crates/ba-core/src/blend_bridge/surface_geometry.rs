//! Saved-frame surface scatter. Recognize the connected geometry chain,
//! including the two material branches, rather than node names or layout.
use ba_blend::{
    Blend,
    material::{Node, NodeTree, SocketValue},
    mesh::{CustomNormals, Mesh, MeshDomain},
    scene::{MaterialSlot, Object},
};
use ba_geonodes_gpu::face_points;

type F3 = [f32; 3];
type Mat4 = [F3; 4];
type Quat = [f32; 4];

struct Field {
    materials: [u64; 2],
    seed: u32,
    density: f32,
    radius: f32,
    min: F3,
    max: F3,
    scale_seed: u32,
    offset: F3,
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
            .filter(|v| v.iter().all(|x| x.is_finite()))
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
        offset: [float(xyz, "X")?, float(xyz, "Y")?, float(xyz, "Z")?],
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
            let [base, proto] = field.materials;
            for id in [base, proto] {
                if !o.material_slots.iter().any(|s| s.material == id) {
                    if id == proto && !o.material_slots.iter().any(|s| s.material == 0) {
                        // The generated icosphere starts with Blender's default empty
                        // material slot. Joining it after the base branch keeps the
                        // scatter faces on material index 2, as in the depsgraph mesh.
                        o.material_slots.push(MaterialSlot {
                            index: o.material_slots.len(),
                            material: 0,
                            name: String::new(),
                            linked_to_object: true,
                        });
                    }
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
pub(super) const ICO: [F3; 12] = [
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
pub(super) const FACES: [[i32; 3]; 20] = [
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

fn sub(a: F3, b: F3) -> F3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: F3, b: F3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: F3, b: F3) -> F3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn cross_high_precision(a: F3, b: F3) -> F3 {
    [
        (f64::from(a[1]) * f64::from(b[2]) - f64::from(a[2]) * f64::from(b[1])) as f32,
        (f64::from(a[2]) * f64::from(b[0]) - f64::from(a[0]) * f64::from(b[2])) as f32,
        (f64::from(a[0]) * f64::from(b[1]) - f64::from(a[1]) * f64::from(b[0])) as f32,
    ]
}

fn length(a: F3) -> f32 {
    dot(a, a).sqrt()
}

// math::normalize: vector / length.
fn normalize_div(a: F3) -> F3 {
    let d = dot(a, a);
    if d > 1.0e-35 {
        let l = d.sqrt();
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.; 3]
    }
}

// normalize_v3: vector * (1 / length).
fn normalize_mul(a: F3) -> F3 {
    let d = dot(a, a);
    if d > 1.0e-35 {
        let mul = 1.0 / d.sqrt();
        [a[0] * mul, a[1] * mul, a[2] * mul]
    } else {
        [0.; 3]
    }
}

// bke::mesh::face_normal_calc.
fn face_normal(positions: &[F3], face: &[i32]) -> F3 {
    let p = |i: usize| positions[face[i] as usize];
    let mut normal = match face.len() {
        4 => normalize_mul(cross(sub(p(0), p(2)), sub(p(1), p(3)))),
        3 => normalize_div(cross(sub(p(0), p(1)), sub(p(1), p(2)))),
        n => {
            let mut normal = [0.0f32; 3];
            let mut prev = p(n - 1);
            for i in 0..n {
                let curr = p(i);
                normal[0] += (prev[1] - curr[1]) * (prev[2] + curr[2]);
                normal[1] += (prev[2] - curr[2]) * (prev[0] + curr[0]);
                normal[2] += (prev[0] - curr[0]) * (prev[1] + curr[1]);
                prev = curr;
            }
            let normal = normalize_mul(normal);
            if normal == [0.; 3] {
                [0., 0., 1.]
            } else {
                normal
            }
        }
    };
    if normal == [0.; 3] {
        normal = [0., 0., 1.];
    }
    normal
}

fn safe_asinf(x: f32) -> f32 {
    x.clamp(-1.0, 1.0).asin()
}

// angle_normalized_v3v3.
fn angle_normalized_v3v3(a: F3, b: F3) -> f32 {
    if dot(a, b) >= 0.0 {
        2.0 * safe_asinf(length(sub(a, b)) / 2.0)
    } else {
        let neg = [-b[0], -b[1], -b[2]];
        std::f32::consts::PI - 2.0 * safe_asinf(length(sub(a, neg)) / 2.0)
    }
}

fn quat_mul(a: Quat, b: Quat) -> Quat {
    let t0 = ((a[0] * b[0] - a[1] * b[1]) - a[2] * b[2]) - a[3] * b[3];
    let t1 = ((a[0] * b[1] + a[1] * b[0]) + a[2] * b[3]) - a[3] * b[2];
    let t2 = ((a[0] * b[2] + a[2] * b[0]) + a[3] * b[1]) - a[1] * b[3];
    let t3 = ((a[0] * b[3] + a[3] * b[0]) + a[1] * b[2]) - a[2] * b[1];
    [t0, t1, t2, t3]
}

// FunctionNodeAlignRotationToVector, axis Z, pivot AUTO, factor 1,
// with the default identity input rotation.
fn align_rotation_to_vector(vector: F3) -> Quat {
    const IDENTITY: Quat = [1., 0., 0., 0.];
    if vector == [0.; 3] {
        return IDENTITY;
    }
    let old_axis = [0., 0., 1.];
    let new_axis = normalize_div(vector);
    let mut rotation_axis = cross_high_precision(old_axis, new_axis);
    if rotation_axis == [0.; 3] {
        rotation_axis = cross_high_precision(old_axis, [1., 0., 0.]);
        if rotation_axis == [0.; 3] {
            rotation_axis = cross_high_precision(old_axis, [0., 1., 0.]);
        }
    }
    let angle = 1.0 * angle_normalized_v3v3(old_axis, new_axis);
    let axis = normalize_div(rotation_axis);
    let phi = 0.5 * angle;
    let si = phi.sin();
    let co = phi.cos();
    let aligned = [co, axis[0] * si, axis[1] * si, axis[2] * si];
    quat_mul(aligned, IDENTITY)
}

// math::from_rotation<float4x4>(Quaternion), computed in double precision
// before the final float cast. Columns are x, y, z, location.
fn rotation_matrix(q: Quat) -> [F3; 3] {
    let s = std::f64::consts::SQRT_2;
    let q0 = s * f64::from(q[0]);
    let q1 = s * f64::from(q[1]);
    let q2 = s * f64::from(q[2]);
    let q3 = s * f64::from(q[3]);
    let qda = q0 * q1;
    let qdb = q0 * q2;
    let qdc = q0 * q3;
    let qaa = q1 * q1;
    let qab = q1 * q2;
    let qac = q1 * q3;
    let qbb = q2 * q2;
    let qbc = q2 * q3;
    let qcc = q3 * q3;
    [
        [
            (1.0 - qbb - qcc) as f32,
            (qdc + qab) as f32,
            (-qdb + qac) as f32,
        ],
        [
            (-qdc + qab) as f32,
            (1.0 - qaa - qcc) as f32,
            (qda + qbc) as f32,
        ],
        [
            (qdb + qac) as f32,
            (-qda + qbc) as f32,
            (1.0 - qaa - qbb) as f32,
        ],
    ]
}

// math::from_loc_rot_scale: from_rotation(quat) * from_scale(scale) with
// location placed in the last column.
fn from_loc_rot_scale(location: F3, rotation: Quat, scale: F3) -> Mat4 {
    let r = rotation_matrix(rotation);
    let scale_col = |c: usize| [r[c][0] * scale[c], r[c][1] * scale[c], r[c][2] * scale[c]];
    [scale_col(0), scale_col(1), scale_col(2), location]
}

// math::transform_point(float4x4, float3): mat * point + location.
fn transform_point(matrix: &Mat4, point: F3) -> F3 {
    let mut result = [0.0f32; 3];
    for c in 0..3 {
        result[0] += point[c] * matrix[c][0];
        result[1] += point[c] * matrix[c][1];
        result[2] += point[c] * matrix[c][2];
    }
    [
        result[0] + matrix[3][0],
        result[1] + matrix[3][1],
        result[2] + matrix[3][2],
    ]
}

fn mix3(weights: F3, v0: F3, v1: F3, v2: F3) -> F3 {
    [
        v0[0] * weights[0] + v1[0] * weights[1] + v2[0] * weights[2],
        v0[1] * weights[0] + v1[1] * weights[1] + v2[1] * weights[2],
        v0[2] * weights[0] + v1[2] * weights[1] + v2[2] * weights[2],
    ]
}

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
    if field.min.iter().any(|&v| v <= 0.)
        || field.max.iter().any(|&v| v <= 0.)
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
    let mut index = 0u32;
    let radius_div = field.radius / 200.0;
    let proto = ICO.map(|p| [p[0] * radius_div, p[1] * radius_div, p[2] * radius_div]);
    let point = |i: i32| mesh.positions[i as usize];
    let mut instances = Vec::new();
    for f in 0..mesh.face_count() {
        let face = mesh.face_verts(f)?;
        if !matches!(face.len(), 3 | 4) || mesh.sharp_face.get(f) != Some(&true) {
            return None;
        }
        crate::triangulate::checked_triangles(face.len(), |i| point(face[i]), &mut triangles)
            .ok()?;
        let normal = face_normal(&mesh.positions, face);
        normals.push(normal);
        let rotation = align_rotation_to_vector(normal);
        for &tri in &triangles {
            let [a, b, c] = tri.map(|i| point(face[i]));
            let cross = cross(sub(a, b), sub(b, c));
            if dot(normalize_div(cross), normal) < 0.999999 {
                return None;
            }
            let area = length(cross) * 0.5;
            let points = face_points(index, field.seed, area * field.density)?;
            index = index.wrapping_add(1);
            let cost = points.len().checked_mul(60)?;
            if mesh.corner_verts.len() + instances.len() * 60 + cost > super::MAX_CORNERS {
                return None;
            }
            super::charge(remaining, cost).ok()?;
            for sample in points {
                let weights = sample.weights.to_array();
                let origin = mix3(weights, a, b, c);
                let random = sample.random_vector(field.scale_seed).to_array();
                let scale = [
                    random[0] * (field.max[0] - field.min[0]) + field.min[0],
                    random[1] * (field.max[1] - field.min[1]) + field.min[1],
                    random[2] * (field.max[2] - field.min[2]) + field.min[2],
                ];
                instances.push((origin, rotation, scale));
            }
        }
    }
    for (origin, rotation, scale) in instances {
        let start = out.positions.len() as i32;
        let matrix = from_loc_rot_scale(origin, rotation, scale);
        let vertices: Vec<_> = proto
            .iter()
            .map(|&p| {
                let q = transform_point(&matrix, p);
                [
                    q[0] + field.offset[0],
                    q[1] + field.offset[1],
                    q[2] + field.offset[2],
                ]
            })
            .collect();
        out.positions.extend_from_slice(&vertices);
        for tri in FACES {
            let [a, b, c] = tri.map(|i| vertices[i as usize]);
            let normal = normalize_div(cross(sub(a, b), sub(b, c)));
            if normal == [0.; 3] {
                return None;
            }
            normals.push(normal);
            out.corner_verts.extend(tri.map(|i| i + start));
            out.face_offsets.push(out.corner_verts.len() as i32);
            out.material_indices.push(material);
            out.sharp_face.push(true);
        }
    }
    out.custom_normals = Some(CustomNormals::Float(MeshDomain::Face, normals));
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blender_face_normals_match_quad_and_triangle_rules() {
        let quad = [
            [-5.4, -3.0, 0.0],
            [-4.5, -3.0, 0.0],
            [-4.5, -2.142_857, 0.0],
            [-5.4, -2.142_857, 0.0],
        ];
        assert_eq!(face_normal(&quad, &[0, 1, 2, 3]), [0.0, 0.0, 1.0]);
        let tri = [
            [-4.907_149_3, -2.920_235_2, -0.512_486_64],
            [-4.805_684_6, -3.024_484_9, -0.218_136_01],
            [-4.945_904_7, -3.088_916, -0.218_136_01],
        ];
        assert_eq!(
            face_normal(&tri, &[0, 1, 2]),
            [0.378_492_8, -0.823_705_43, -0.422_199_7]
        );
    }

    #[test]
    fn align_rotation_matches_blender_quaternion() {
        assert_eq!(
            align_rotation_to_vector([0.0, 0.0, 1.0]),
            [1.0, 0.0, 0.0, 0.0]
        );
        let q = align_rotation_to_vector([0.378_492_8, -0.823_705_43, -0.422_199_7]);
        let expected = [0.537_494_2, 0.766_245_7, 0.352_090_1];
        for (a, b) in q[..3].iter().zip(expected) {
            assert!((a - b).abs() < 1e-6, "{a} != {b}");
        }
        assert_eq!(q[3].abs(), 0.0);
        assert_eq!(
            rotation_matrix([1.0, 0.0, 0.0, 0.0]),
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        );
    }

    #[test]
    fn realizer_uses_blender_matrix_order_and_offset() {
        let matrix = from_loc_rot_scale(
            [-4.907_149_3, -2.920_235_2, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.904_657_24, 1.279_347, 3.435_397_6],
        );
        let p = transform_point(&matrix, [0.0, 0.0, -0.155]);
        let q = [p[0], p[1], p[2] + 0.02];
        assert_eq!(q, [-4.907_149_3, -2.920_235_2, -0.512_486_64]);
    }
}
