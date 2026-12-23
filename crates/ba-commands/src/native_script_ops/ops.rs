//! `bpy.ops` operators the host runs itself, on the document engine: the mesh primitives and
//! the object operators a program builds a scene with. An operator not listed here runs in the
//! `bl_ops` module when it has a body there, and is otherwise refused by name.

use super::origin::canonical_operator;
use super::rna::{not_serving, refused, thrown};
use super::scope::{Run, with_run};
use ba_core::dom::{Handle, Kind, NativeEngine, ShimError, mesh::MeshGeometry};
use ba_protocol::CommandError;
use psychoscript::HostValue;
use serde_json::{Map, Value, json};
use std::f32::consts::{PI, TAU};
use std::time::Instant;

type Rna<T> = Result<T, ShimError>;

/// The operators with a native body, each with the keywords it takes.
const NATIVE: &[(&str, &[&str])] = &[
    ("mesh.primitive_plane_add", &["size"]),
    ("mesh.primitive_cube_add", &["size"]),
    (
        "mesh.primitive_uv_sphere_add",
        &["segments", "ring_count", "radius"],
    ),
    (
        "mesh.primitive_cylinder_add",
        &["vertices", "radius", "depth", "end_fill_type"],
    ),
    (
        "mesh.primitive_cone_add",
        &["vertices", "radius1", "radius2", "depth", "end_fill_type"],
    ),
    (
        "mesh.primitive_grid_add",
        &["x_subdivisions", "y_subdivisions", "size"],
    ),
    (
        "mesh.primitive_circle_add",
        &["vertices", "radius", "fill_type"],
    ),
    (
        "mesh.primitive_ico_sphere_add",
        &["subdivisions", "radius"],
    ),
    (
        "mesh.primitive_torus_add",
        &[
            "major_segments",
            "minor_segments",
            "mode",
            "major_radius",
            "minor_radius",
            "abso_major_rad",
            "abso_minor_rad",
            "generate_uvs",
        ],
    ),
    ("mesh.primitive_monkey_add", &["size"]),
    ("object.empty_add", &["type", "radius"]),
    ("object.armature_add", &["radius"]),
    ("object.camera_add", &[]),
    ("object.light_add", &["type", "radius"]),
    ("object.volume_import", &["filepath", "relative_path", "use_sequence_detection"]),
    ("object.mode_set", &["mode", "toggle"]),
    ("object.select_all", &["action"]),
    ("object.delete", &["use_global", "confirm"]),
    ("object.join", &[]),
    ("object.shade_smooth", &["keep_sharp_edges"]),
    ("object.shade_flat", &["keep_sharp_edges"]),
    ("image.new", &["name", "width", "height", "color", "alpha", "generated_type", "float", "use_stereo_3d", "tiled"]),
    ("file.make_paths_relative", &[]),
    ("file.make_paths_absolute", &[]),
    ("file.pack_all", &[]),
    ("outliner.orphans_purge", &["num_deleted", "do_local_ids", "do_linked_ids", "do_recursive"]),
];

/// The keywords every operator that adds an object takes.
const PLACEMENT: &[&str] = &[
    "location",
    "rotation",
    "scale",
    "align",
    "enter_editmode",
    "calc_uvs",
];

fn spec(canonical: &str) -> Option<&'static [&'static str]> {
    NATIVE
        .iter()
        .find(|(id, _)| *id == canonical)
        .map(|(_, keys)| *keys)
}

fn name_of(args: &[HostValue]) -> Option<String> {
    match args.first() {
        Some(HostValue::String(s)) => Some(canonical_operator(&s.to_string_lossy())),
        _ => None,
    }
}

/// `__rna.hasop(id)`: whether the host has a native body for the operator.
pub(super) fn has(args: Vec<HostValue>) -> Result<HostValue, HostValue> {
    Ok(HostValue::Bool(
        name_of(&args).is_some_and(|id| spec(&id).is_some()),
    ))
}

fn number(kwargs: &Map<String, Value>, key: &str, default: f64, min: f64, max: f64) -> Rna<f32> {
    match kwargs.get(key) {
        None => Ok(default as f32),
        Some(value) => match value.as_f64() {
            Some(n) if n.is_finite() && (min..=max).contains(&n) => Ok(n as f32),
            Some(_) => Err(ShimError::range(format!("'{key}' is outside {min}..{max}"))),
            None => Err(ShimError::value(format!("'{key}' expects a number"))),
        },
    }
}

fn count(kwargs: &Map<String, Value>, key: &str, default: u32, min: u32, max: u32) -> Rna<usize> {
    let n = number(
        kwargs,
        key,
        f64::from(default),
        f64::from(min),
        f64::from(max),
    )?;
    if n.fract() != 0. {
        return Err(ShimError::value(format!("'{key}' expects a whole number")));
    }
    Ok(n as usize)
}

fn choice<'a>(
    kwargs: &'a Map<String, Value>,
    key: &str,
    default: &'a str,
    items: &[&str],
) -> Rna<&'a str> {
    let value = match kwargs.get(key) {
        None => default,
        Some(Value::String(s)) => s.as_str(),
        Some(_) => return Err(ShimError::value(format!("'{key}' expects a string"))),
    };
    if !items.contains(&value) {
        return Err(ShimError::value(format!(
            "'{value}' is not an enum item of '{key}' (use {})",
            items.join(", ")
        )));
    }
    Ok(value)
}

/// Blender's own ranges for an added object's sizes and a primitive's vertex counts.
const SIZE_MAX: f64 = 1.0e12;
const VERTICES_MAX: u32 = 10_000_000;

/// A primitive's keywords multiply: its vertices and face corners must be ones a mesh's 32-bit
/// indices can address. No other bound is put on its size.
fn addressable(vertices: usize) -> Rna<()> {
    if vertices.saturating_mul(4) > i32::MAX as usize {
        return Err(ShimError::range(format!(
            "the primitive would have {vertices} vertices, more than a mesh's indices can address"
        )));
    }
    Ok(())
}

struct Shape {
    positions: Vec<[f32; 3]>,
    faces: Vec<Vec<i32>>,
    edges: Vec<[i32; 2]>,
    uvs: Vec<[f32; 2]>,
}

fn spherical_uv(point: [f32; 3]) -> [f32; 2] {
    let [x, y, z] = point;
    let length = (x * x + y * y + z * z).sqrt();
    if length <= 1e-12 {
        return [0.5, 0.5];
    }
    let u = (y.atan2(x) / TAU + 0.5).clamp(0.0, 1.0);
    let v = (0.5 + (z / length).clamp(-1.0, 1.0).asin() / PI).clamp(0.0, 1.0);
    [u, v]
}

fn planar_uvs(positions: &[[f32; 3]], faces: &[Vec<i32>]) -> Vec<[f32; 2]> {
    let mut min = [f32::INFINITY; 2];
    let mut max = [f32::NEG_INFINITY; 2];
    for point in positions {
        min[0] = min[0].min(point[0]);
        max[0] = max[0].max(point[0]);
        min[1] = min[1].min(point[1]);
        max[1] = max[1].max(point[1]);
    }
    let width = (max[0] - min[0]).max(1e-12);
    let height = (max[1] - min[1]).max(1e-12);
    faces
        .iter()
        .flat_map(|face| {
            face.iter().map(|&vertex| {
                let point = positions[vertex as usize];
                [
                    ((point[0] - min[0]) / width).clamp(0.0, 1.0),
                    ((point[1] - min[1]) / height).clamp(0.0, 1.0),
                ]
            })
        })
        .collect()
}

fn ring(count: usize, radius: f32, z: f32) -> impl Iterator<Item = [f32; 3]> {
    (0..count).map(move |i| {
        let angle = TAU * i as f32 / count as f32;
        [radius * angle.cos(), radius * angle.sin(), z]
    })
}

fn plane(size: f32) -> Shape {
    let h = size / 2.;
    Shape {
        positions: vec![[-h, -h, 0.], [h, -h, 0.], [-h, h, 0.], [h, h, 0.]],
        faces: vec![vec![0, 1, 3, 2]],
        edges: Vec::new(),
        uvs: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]],
    }
}

fn cube(size: f32) -> Shape {
    let h = size / 2.;
    let positions = (0..8)
        .map(|i| {
            let sign = |bit: i32| if i & bit != 0 { h } else { -h };
            [sign(4), sign(2), sign(1)]
        })
        .collect();
    let faces = vec![
        vec![0, 1, 3, 2],
        vec![2, 3, 7, 6],
        vec![6, 7, 5, 4],
        vec![4, 5, 1, 0],
        vec![2, 6, 4, 0],
        vec![7, 3, 1, 5],
    ];
    let mut uvs = Vec::with_capacity(faces.len() * 4);
    for (face, _) in faces.iter().enumerate() {
        let column = (face % 3) as f32;
        let row = (face / 3) as f32;
        let u0 = column / 3.0;
        let u1 = (column + 1.0) / 3.0;
        let v0 = row / 2.0;
        let v1 = (row + 1.0) / 2.0;
        uvs.extend([[u0, v0], [u1, v0], [u1, v1], [u0, v1]]);
    }
    Shape {
        positions,
        faces,
        edges: Vec::new(),
        uvs,
    }
}

fn uv_sphere(segments: usize, rings: usize, radius: f32) -> Shape {
    let mut positions = vec![[0., 0., radius]];
    for i in 1..rings {
        let polar = PI * i as f32 / rings as f32;
        positions.extend(ring(segments, radius * polar.sin(), radius * polar.cos()));
    }
    positions.push([0., 0., -radius]);
    let at = |ring: usize, segment: usize| (1 + (ring - 1) * segments + segment % segments) as i32;
    let bottom = (positions.len() - 1) as i32;
    let mut faces = Vec::with_capacity(segments * rings);
    let mut uvs = Vec::with_capacity(segments * rings * 4);
    let segments_f = segments as f32;
    let rings_f = rings as f32;
    for j in 0..segments {
        faces.push(vec![0, at(1, j), at(1, j + 1)]);
        let u0 = j as f32 / segments_f;
        let u1 = (j + 1) as f32 / segments_f;
        let pole_u = (j as f32 + 0.5) / segments_f;
        let ring_v = 1.0 - 1.0 / rings_f;
        uvs.extend([[pole_u, 1.0], [u0, ring_v], [u1, ring_v]]);
    }
    for i in 1..rings - 1 {
        let v0 = 1.0 - i as f32 / rings_f;
        let v1 = 1.0 - (i + 1) as f32 / rings_f;
        for j in 0..segments {
            faces.push(vec![at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]);
            let u0 = j as f32 / segments_f;
            let u1 = (j + 1) as f32 / segments_f;
            uvs.extend([[u0, v0], [u0, v1], [u1, v1], [u1, v0]]);
        }
    }
    for j in 0..segments {
        faces.push(vec![bottom, at(rings - 1, j + 1), at(rings - 1, j)]);
        let u0 = j as f32 / segments_f;
        let u1 = (j + 1) as f32 / segments_f;
        let pole_u = (j as f32 + 0.5) / segments_f;
        let ring_v = 1.0 / rings_f;
        uvs.extend([[pole_u, 0.0], [u1, ring_v], [u0, ring_v]]);
    }
    Shape {
        positions,
        faces,
        edges: Vec::new(),
        uvs,
    }
}

/// Close a ring of `n` vertices starting at `first`: one n-gon, or a fan of triangles around a
/// new centre vertex. `up` is whether the cap faces +Z.
fn cap(shape: &mut Shape, first: i32, n: i32, z: f32, up: bool, fill: &str) {
    let ring = |j: i32| first + j % n;
    let ring_uv = |j: i32| -> [f32; 2] {
        let angle = TAU * j as f32 / n as f32;
        [0.5 + 0.5 * angle.cos(), 0.5 + 0.5 * angle.sin()]
    };
    match fill {
        "NGON" => {
            let indices: Vec<i32> = (0..n).collect();
            let ordered: Vec<i32> = if up {
                indices
            } else {
                indices.into_iter().rev().collect()
            };
            let uvs: Vec<[f32; 2]> = ordered.iter().map(|&j| ring_uv(j)).collect();
            shape.faces.push(ordered.iter().map(|&j| ring(j)).collect());
            shape.uvs.extend(uvs);
        }
        "TRIFAN" => {
            let centre = shape.positions.len() as i32;
            shape.positions.push([0., 0., z]);
            for j in 0..n {
                if up {
                    shape.faces.push(vec![centre, ring(j), ring(j + 1)]);
                    shape.uvs.extend([[0.5, 0.5], ring_uv(j), ring_uv(j + 1)]);
                } else {
                    shape.faces.push(vec![centre, ring(j + 1), ring(j)]);
                    shape.uvs.extend([[0.5, 0.5], ring_uv(j + 1), ring_uv(j)]);
                }
            }
        }
        _ => {}
    }
}

/// A cylinder, or a cone when one radius is zero: a ring where a radius is not zero, a single
/// apex where it is.
fn frustum(vertices: usize, bottom: f32, top: f32, depth: f32, caps: &str) -> Shape {
    let n = vertices as i32;
    let h = depth / 2.;
    let next = |j: i32| (j + 1) % n;
    let mut shape = Shape {
        positions: Vec::new(),
        faces: Vec::new(),
        edges: Vec::new(),
        uvs: Vec::new(),
    };
    let nf = n as f32;
    match (bottom == 0., top == 0.) {
        // An apex below, a ring above.
        (true, _) => {
            shape.positions.push([0., 0., -h]);
            shape.positions.extend(ring(vertices, top, h));
            for j in 0..n {
                shape.faces.push(vec![0, 1 + next(j), 1 + j]);
                let u0 = j as f32 / nf;
                let u1 = (j + 1) as f32 / nf;
                shape.uvs.extend([[(j as f32 + 0.5) / nf, 0.0], [u1, 1.0], [u0, 1.0]]);
            }
            cap(&mut shape, 1, n, h, true, caps);
        }
        // A ring below, an apex above.
        (false, true) => {
            shape.positions.extend(ring(vertices, bottom, -h));
            shape.positions.push([0., 0., h]);
            for j in 0..n {
                shape.faces.push(vec![j, next(j), n]);
                let u0 = j as f32 / nf;
                let u1 = (j + 1) as f32 / nf;
                shape.uvs.extend([[u0, 0.0], [u1, 0.0], [(j as f32 + 0.5) / nf, 1.0]]);
            }
            cap(&mut shape, 0, n, -h, false, caps);
        }
        (false, false) => {
            shape.positions.extend(ring(vertices, bottom, -h));
            shape.positions.extend(ring(vertices, top, h));
            for j in 0..n {
                shape.faces.push(vec![j, next(j), n + next(j), n + j]);
                let u0 = j as f32 / nf;
                let u1 = (j + 1) as f32 / nf;
                shape.uvs.extend([[u0, 0.0], [u1, 0.0], [u1, 1.0], [u0, 1.0]]);
            }
            cap(&mut shape, 0, n, -h, false, caps);
            cap(&mut shape, n, n, h, true, caps);
        }
    }
    shape
}

fn grid(xs: usize, ys: usize, size: f32) -> Shape {
    let mut positions = Vec::with_capacity((xs + 1) * (ys + 1));
    for y in 0..=ys {
        for x in 0..=xs {
            positions.push([
                size * (x as f32 / xs as f32 - 0.5),
                size * (y as f32 / ys as f32 - 0.5),
                0.,
            ]);
        }
    }
    let at = |x: usize, y: usize| (y * (xs + 1) + x) as i32;
    let mut faces = Vec::with_capacity(xs * ys);
    let mut uvs = Vec::with_capacity(xs * ys * 4);
    let xf = xs as f32;
    let yf = ys as f32;
    for y in 0..ys {
        for x in 0..xs {
            faces.push(vec![at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y + 1)]);
            let u0 = x as f32 / xf;
            let u1 = (x + 1) as f32 / xf;
            let v0 = y as f32 / yf;
            let v1 = (y + 1) as f32 / yf;
            uvs.extend([[u0, v0], [u1, v0], [u1, v1], [u0, v1]]);
        }
    }
    Shape {
        positions,
        faces,
        edges: Vec::new(),
        uvs,
    }
}

fn circle(vertices: usize, radius: f32, fill: &str) -> Shape {
    let n = vertices as i32;
    let mut shape = Shape {
        positions: ring(vertices, radius, 0.).collect(),
        faces: Vec::new(),
        edges: Vec::new(),
        uvs: Vec::new(),
    };
    if fill == "NOTHING" {
        shape.edges = (0..n).map(|j| [j, (j + 1) % n]).collect();
    } else {
        cap(&mut shape, 0, n, 0., true, fill);
    }
    shape
}

fn ico_sphere(subdivisions: usize, radius: f32) -> Shape {
    let t = (1.0_f32 + 5.0_f32.sqrt()) * 0.5;
    let norm = |p: [f32; 3]| -> [f32; 3] {
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if len > 0.0 {
            [p[0] / len, p[1] / len, p[2] / len]
        } else {
            [0.0, 0.0, 1.0]
        }
    };
    let mut positions: Vec<[f32; 3]> = [
        [-1., t, 0.],
        [1., t, 0.],
        [-1., -t, 0.],
        [1., -t, 0.],
        [0., -1., t],
        [0., 1., t],
        [0., -1., -t],
        [0., 1., -t],
        [t, 0., -1.],
        [t, 0., 1.],
        [-t, 0., -1.],
        [-t, 0., 1.],
    ]
    .into_iter()
    .map(norm)
    .collect();
    let mut tris: Vec<[i32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 1..subdivisions {
        let mut cache = std::collections::HashMap::<(i32, i32), i32>::new();
        let mut mid = |a: i32, b: i32, pos: &mut Vec<[f32; 3]>| -> i32 {
            let key = (a.min(b), a.max(b));
            if let Some(&idx) = cache.get(&key) {
                return idx;
            }
            let pa = pos[a as usize];
            let pb = pos[b as usize];
            let idx = pos.len() as i32;
            pos.push(norm([
                (pa[0] + pb[0]) * 0.5,
                (pa[1] + pb[1]) * 0.5,
                (pa[2] + pb[2]) * 0.5,
            ]));
            cache.insert(key, idx);
            idx
        };
        let mut next = Vec::with_capacity(tris.len() * 4);
        for [a, b, c] in tris {
            let ab = mid(a, b, &mut positions);
            let bc = mid(b, c, &mut positions);
            let ca = mid(c, a, &mut positions);
            next.push([a, ab, ca]);
            next.push([b, bc, ab]);
            next.push([c, ca, bc]);
            next.push([ab, bc, ca]);
        }
        tris = next;
    }
    for p in &mut positions {
        p[0] *= radius;
        p[1] *= radius;
        p[2] *= radius;
    }
    let faces: Vec<Vec<i32>> = tris.into_iter().map(|t| t.to_vec()).collect();
    let uvs = faces
        .iter()
        .flat_map(|face| face.iter().map(|&v| spherical_uv(positions[v as usize])))
        .collect();
    Shape {
        positions,
        faces,
        edges: Vec::new(),
        uvs,
    }
}

fn torus(
    major_segments: usize,
    minor_segments: usize,
    major_radius: f32,
    minor_radius: f32,
) -> Shape {
    let total = major_segments * minor_segments;
    let mut positions = Vec::with_capacity(total);
    let mut faces = Vec::with_capacity(total);
    let mut uvs = Vec::with_capacity(total * 4);
    let major_f = major_segments as f32;
    let minor_f = minor_segments as f32;
    for i in 0..major_segments {
        let phi = TAU * i as f32 / major_f;
        let (sp, cp) = phi.sin_cos();
        for j in 0..minor_segments {
            let theta = TAU * j as f32 / minor_f;
            let (st, ct) = theta.sin_cos();
            let r = major_radius + ct * minor_radius;
            positions.push([r * cp, r * sp, st * minor_radius]);
            let i_next = (i + 1) % major_segments;
            let j_next = (j + 1) % minor_segments;
            let v0 = (i * minor_segments + j) as i32;
            let v1 = (i_next * minor_segments + j) as i32;
            let v2 = (i_next * minor_segments + j_next) as i32;
            let v3 = (i * minor_segments + j_next) as i32;
            faces.push(vec![v0, v1, v2, v3]);
            let u0 = i as f32 / major_f;
            let u1 = (i + 1) as f32 / major_f;
            let w0 = j as f32 / minor_f;
            let w1 = (j + 1) as f32 / minor_f;
            uvs.extend([[u0, w0], [u1, w0], [u1, w1], [u0, w1]]);
        }
    }
    Shape {
        positions,
        faces,
        edges: Vec::new(),
        uvs,
    }
}

fn monkey(size: f32) -> Shape {
    // Closed orientable 2-manifold head mesh: 3x3x3 subdivided cube surface with
    // sculpted cranium/brow/sockets plus clean quad extrusions for snout and ears.
    let mut idx_map = std::collections::HashMap::<(usize, usize, usize), i32>::new();
    let mut positions = Vec::new();
    for iz in 0..=3 {
        for iy in 0..=3 {
            for ix in 0..=3 {
                if ix == 0 || ix == 3 || iy == 0 || iy == 3 || iz == 0 || iz == 3 {
                    let x = (ix as f32 / 1.5) - 1.0;
                    let y = (iy as f32 / 1.5) - 1.0;
                    let z = (iz as f32 / 1.5) - 1.0;
                    let len = (x * x + y * y + z * z).sqrt().max(1e-6);
                    let sx = x / len;
                    let sy = y / len;
                    let sz = z / len;
                    // Blend cube and sphere for a rounded cranium, tapered chin, and brow ridge.
                    let mut px = 0.45 * x + 0.55 * sx;
                    let mut py = 0.45 * y + 0.55 * sy;
                    let pz = 0.45 * z + 0.55 * sz;
                    if iz == 0 {
                        px *= 0.72;
                        py *= 0.80;
                    }
                    if iy == 0 && iz == 2 && (ix == 1 || ix == 2) {
                        py += 0.14; // recessed eye sockets
                    }
                    if iy == 0 && iz == 3 && (ix == 1 || ix == 2) {
                        py -= 0.12; // brow ridge
                    }
                    let id = positions.len() as i32;
                    positions.push([px * 0.72, py * 0.68, pz * 0.75]);
                    idx_map.insert((ix, iy, iz), id);
                }
            }
        }
    }
    let at = |ix: usize, iy: usize, iz: usize| idx_map[&(ix, iy, iz)];
    let mut faces = Vec::with_capacity(66);
    let mut snout_face = 0usize;
    let mut left_ear_face = 0usize;
    let mut right_ear_face = 0usize;
    // -Y front face (outward normal -Y)
    for iz in 0..3 {
        for ix in 0..3 {
            if ix == 1 && iz == 0 {
                snout_face = faces.len();
            }
            faces.push(vec![at(ix, 0, iz), at(ix + 1, 0, iz), at(ix + 1, 0, iz + 1), at(ix, 0, iz + 1)]);
        }
    }
    // +Y back face (outward normal +Y)
    for iz in 0..3 {
        for ix in 0..3 {
            faces.push(vec![at(ix + 1, 3, iz), at(ix, 3, iz), at(ix, 3, iz + 1), at(ix + 1, 3, iz + 1)]);
        }
    }
    // -X left face (outward normal -X)
    for iz in 0..3 {
        for iy in 0..3 {
            if iy == 1 && iz == 1 {
                left_ear_face = faces.len();
            }
            faces.push(vec![at(0, iy + 1, iz), at(0, iy, iz), at(0, iy, iz + 1), at(0, iy + 1, iz + 1)]);
        }
    }
    // +X right face (outward normal +X)
    for iz in 0..3 {
        for iy in 0..3 {
            if iy == 1 && iz == 1 {
                right_ear_face = faces.len();
            }
            faces.push(vec![at(3, iy, iz), at(3, iy + 1, iz), at(3, iy + 1, iz + 1), at(3, iy, iz + 1)]);
        }
    }
    // -Z bottom face (outward normal -Z)
    for iy in 0..3 {
        for ix in 0..3 {
            faces.push(vec![at(ix, iy + 1, 0), at(ix + 1, iy + 1, 0), at(ix + 1, iy, 0), at(ix, iy, 0)]);
        }
    }
    // +Z top face (outward normal +Z)
    for iy in 0..3 {
        for ix in 0..3 {
            faces.push(vec![at(ix, iy, 3), at(ix + 1, iy, 3), at(ix + 1, iy + 1, 3), at(ix, iy + 1, 3)]);
        }
    }
    let mut extrude = |fi: usize, offset: [f32; 3], taper: f32| {
        let q = faces[fi].clone();
        let mut center = [0.0_f32; 3];
        for &v in &q {
            for k in 0..3 {
                center[k] += positions[v as usize][k] * 0.25;
            }
        }
        let mut nq = Vec::with_capacity(4);
        for &v in &q {
            let p = positions[v as usize];
            let id = positions.len() as i32;
            positions.push([
                center[0] + (p[0] - center[0]) * taper + offset[0],
                center[1] + (p[1] - center[1]) * taper + offset[1],
                center[2] + (p[2] - center[2]) * taper + offset[2],
            ]);
            nq.push(id);
        }
        faces[fi] = nq.clone();
        for k in 0..4 {
            let k1 = (k + 1) % 4;
            faces.push(vec![q[k], q[k1], nq[k1], nq[k]]);
        }
    };
    extrude(snout_face, [0.0, -0.34, -0.06], 0.78);
    extrude(left_ear_face, [-0.28, 0.04, 0.05], 0.82);
    extrude(right_ear_face, [0.28, 0.04, 0.05], 0.82);
    let scale = size * 0.5;
    for p in &mut positions {
        p[0] *= scale;
        p[1] *= scale;
        p[2] *= scale;
    }
    let uvs = planar_uvs(&positions, &faces);
    Shape {
        positions,
        faces,
        edges: Vec::new(),
        uvs,
    }
}

fn vector3(kwargs: &Map<String, Value>, key: &str) -> Rna<Option<Value>> {
    match kwargs.get(key) {
        None => Ok(None),
        Some(Value::Array(items))
            if items.len() == 3 && items.iter().all(|v| v.as_f64().is_some_and(f64::is_finite)) =>
        {
            Ok(Some(Value::Array(items.clone())))
        }
        Some(_) => Err(ShimError::value(format!("'{key}' expects 3 numbers"))),
    }
}

/// Where an operator that adds an object puts it, checked before anything is made.
struct Placement {
    location: Option<Value>,
    rotation: Option<Value>,
    scale: Option<Value>,
}

impl Placement {
    fn of(kwargs: &Map<String, Value>) -> Rna<Self> {
        if kwargs.get("enter_editmode") == Some(&Value::Bool(true)) {
            return Err(ShimError::unsupported(
                "enter_editmode: this engine has no edit mode; edit the mesh data directly",
            ));
        }
        if let Some(align) = kwargs.get("align")
            && align != "WORLD"
        {
            return Err(ShimError::unsupported(
                "align: this engine places a new object in world space only",
            ));
        }
        Ok(Self {
            location: vector3(kwargs, "location")?,
            rotation: vector3(kwargs, "rotation")?,
            scale: vector3(kwargs, "scale")?,
        })
    }
}

/// A new object of `data`, placed, selected and active alone.
fn add_object(
    engine: &mut NativeEngine,
    name: &str,
    data: Option<Handle>,
    placement: &Placement,
) -> Rna<Handle> {
    let object = engine.create_object(name, data)?;
    for (value, property) in [
        (&placement.location, "location"),
        (&placement.rotation, "rotation_euler"),
        (&placement.scale, "scale"),
    ] {
        if let Some(value) = value {
            engine.set_json(object, property, value.clone())?;
        }
    }
    engine.select(&[object], Some(object))?;
    Ok(object)
}

fn add_mesh(
    engine: &mut NativeEngine,
    name: &str,
    shape: Shape,
    placement: &Placement,
    calc_uvs: bool,
) -> Rna<()> {
    let mesh = engine.create(Kind::Mesh, name)?;
    let mut face_offsets = Vec::with_capacity(shape.faces.len() + 1);
    let mut corner_verts = Vec::new();
    if !shape.faces.is_empty() {
        face_offsets.push(0);
        for face in &shape.faces {
            corner_verts.extend_from_slice(face);
            face_offsets.push(corner_verts.len() as i32);
        }
    }
    let geometry = MeshGeometry {
        positions: shape.positions,
        edges: shape.edges,
        sharp_face: vec![true; shape.faces.len()],
        face_offsets,
        corner_verts,
        uvs: if calc_uvs {
            shape.uvs
        } else {
            Vec::new()
        },
        ..MeshGeometry::default()
    };
    engine.mesh_replace(mesh, &geometry)?;
    add_object(engine, name, Some(mesh), placement)?;
    Ok(())
}

/// The objects an operator works on: the context override's when it names them, else the view
/// layer's selection.
struct Targets {
    selected: Option<Vec<Handle>>,
    explicit_selected: bool,
    active: Option<Handle>,
}

impl Targets {
    /// The override an operator call may carry: `selected_objects`, `active_object` and
    /// `object`, each the object itself (the program's own reference to it) or a local
    /// object's name. Any other member is refused rather than ignored.
    fn of(run: &Run<'_>, overrides: &Map<String, Value>) -> Rna<Self> {
        let not_object = || ShimError::value("a context override names objects");
        let named = |value: &Value| -> Rna<Handle> {
            let handle = match value {
                Value::String(name) => run.engine.find(Kind::Object, name)?,
                Value::Object(fields) => {
                    let id = fields.get("__r").and_then(Value::as_f64);
                    run.refs.record(id.ok_or_else(not_object)?)?
                }
                _ => return Err(not_object()),
            };
            // A reference to an object that is gone fails as any other use of it does.
            run.engine.value(handle)?;
            if run.engine.kind(handle)? != Kind::Object {
                return Err(not_object());
            }
            Ok(handle)
        };
        let mut selected: Option<Vec<Handle>> = None;
        let mut active = None;
        for (key, value) in overrides {
            match key.as_str() {
                "selected_objects" | "selected_editable_objects" => {
                    let list = value.as_array().ok_or_else(|| {
                        ShimError::value("selected_objects: expected a list of objects")
                    })?;
                    let mut objects = Vec::new();
                    for object in list.iter().map(named) {
                        let object = object?;
                        if !objects.contains(&object) {
                            objects.push(object);
                        }
                    }
                    selected = Some(objects);
                }
                "active_object" | "object" => active = Some(named(value)?),
                other => {
                    return Err(ShimError::unsupported(format!(
                        "context override '{other}': this operator takes selected_objects, active_object and object"
                    )));
                }
            }
        }
        let explicit_selected = selected.is_some();
        // An override of the active object alone is the object the operator works on.
        if selected.is_none() {
            selected = active.map(|object| vec![object]);
        }
        Ok(Self {
            selected,
            explicit_selected,
            active,
        })
    }

    fn selected(&self, engine: &NativeEngine) -> Rna<Vec<Handle>> {
        match &self.selected {
            Some(selected) => Ok(selected.clone()),
            None => engine.selected_objects(),
        }
    }
}

fn scene_objects(engine: &NativeEngine) -> Rna<Vec<Handle>> {
    let scene = engine.active_scene()?;
    engine.collection_items(scene, "objects")
}

/// Remove objects as Blender's delete does: what pointed at one (a scene's camera, a child's
/// parent, a constraint's target, a modifier's object, a driver's variable) lets go of it.
fn delete(engine: &mut NativeEngine, doomed: &[Handle]) -> Rna<()> {
    for object in doomed {
        engine.remove_object_unlinking(*object)?;
    }
    Ok(())
}

fn object_world_dmat4(engine: &NativeEngine, handle: Handle) -> Rna<glam::DMat4> {
    let raw = engine.get_json(handle, "matrix_world")?;
    let arr = raw
        .as_array()
        .filter(|a| a.len() == 16)
        .ok_or_else(|| ShimError::invalid("invalid object matrix_world"))?;
    let mut cols = [0.0_f64; 16];
    for (slot, item) in cols.iter_mut().zip(arr) {
        *slot = item
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| ShimError::invalid("non-finite object matrix_world"))?;
    }
    Ok(glam::DMat4::from_cols_array(&cols))
}

fn join_objects(engine: &mut NativeEngine, targets: &Targets) -> Rna<&'static str> {
    use ba_core::dom::{MeshAttributeDomain, MeshAttributeType, MeshAttributeValues};
    use std::collections::{HashMap, HashSet};

    let active = targets
        .active
        .or_else(|| engine.active_object())
        .ok_or_else(|| ShimError::invalid("object.join: no active mesh object to join into"))?;
    let active_val = engine.value(active)?;
    if active_val.int("type") != 1 {
        return Err(ShimError::invalid(
            "object.join: active object is not a mesh",
        ));
    }
    let active_mesh_handle = engine
        .ptr(active, "data")?
        .ok_or_else(|| ShimError::invalid("object.join: active object has no mesh data"))?;

    // If selected_objects was explicitly provided in context override, use it;
    // otherwise use the scene's current selected objects (even if only `object` /
    // `active_object` was overridden, matching Blender's temp_override).
    let selected_raw = if targets.explicit_selected {
        targets.selected(engine)?
    } else {
        engine.selected_objects()?
    };

    let mut mesh_objects: Vec<Handle> = Vec::new();
    let mut seen_objs: HashSet<Handle> = HashSet::new();
    // Ensure active is first if it is in the selected set or if selected_objects was overridden
    // without active, matching Blender: active must be selected (or explicit active_object).
    let mut selected_meshes: Vec<Handle> = Vec::new();
    for obj in selected_raw {
        if seen_objs.insert(obj)
            && engine.value(obj).is_ok_and(|v| v.int("type") == 1)
            && engine.ptr(obj, "data")?.is_some()
        {
            selected_meshes.push(obj);
        }
    }
    if selected_meshes.is_empty() {
        return Ok("CANCELLED");
    }
    if !selected_meshes.contains(&active) {
        if targets.active.is_some() {
            mesh_objects.push(active);
        } else {
            return Ok("CANCELLED");
        }
    } else {
        mesh_objects.push(active);
    }
    for obj in selected_meshes {
        if obj != active {
            mesh_objects.push(obj);
        }
    }
    if mesh_objects.len() == 1 {
        return Ok("FINISHED");
    }

    let active_world = object_world_dmat4(engine, active)?;
    let det = active_world.determinant();
    if !det.is_finite() || det.abs() <= 1e-30 {
        return Err(ShimError::value(
            "object.join: active object transform is not invertible",
        ));
    }
    let active_inv = active_world.inverse();

    #[derive(Clone)]
    enum AttrData {
        Floats(Vec<f32>),
        Ints(Vec<i32>),
    }

    struct SourceAttr {
        name: String,
        domain: MeshAttributeDomain,
        ty: MeshAttributeType,
        data: AttrData,
    }

    struct SourceSnapshot {
        object: Handle,
        rel: glam::DMat4,
        mesh: ba_blend::mesh::Mesh,
        materials: Vec<Option<Handle>>,
        uv_layers: Vec<(String, Vec<[f32; 2]>)>,
        attrs: Vec<SourceAttr>,
    }

    let active_mesh_val = engine.value(active_mesh_handle)?;
    let active_uv_attr = active_mesh_val.string("active_uv_map_attribute").to_owned();
    let default_uv_attr = active_mesh_val.string("default_uv_map_attribute").to_owned();
    let active_color_attr = active_mesh_val.string("active_color_attribute").to_owned();
    let default_color_attr = active_mesh_val.string("default_color_attribute").to_owned();

    let mut snapshots: Vec<SourceSnapshot> = Vec::with_capacity(mesh_objects.len());
    for &obj in &mesh_objects {
        let world = object_world_dmat4(engine, obj)?;
        let rel = if obj == active {
            glam::DMat4::IDENTITY
        } else {
            active_inv * world
        };
        let mesh = engine.mesh_read(obj)?;
        let materials = engine.material_slots(obj)?;
        let uv_layers: Vec<(String, Vec<[f32; 2]>)> = mesh
            .uv_maps
            .iter()
            .map(|u| (u.name.clone(), u.values.as_ref().to_vec()))
            .collect();
        let uv_names: HashSet<&str> = uv_layers.iter().map(|(n, _)| n.as_str()).collect();
        let mut attrs = Vec::new();
        for info in engine.mesh_attributes(obj)? {
            let name = info.name.as_str();
            if name.starts_with('.')
                || matches!(
                    name,
                    "position" | "material_index" | "sharp_face" | "sharp_edge"
                )
                || uv_names.contains(name)
            {
                continue;
            }
            let Some(domain) = MeshAttributeDomain::from_name(info.domain) else {
                continue;
            };
            let Some(ty) = MeshAttributeType::from_name(info.data_type) else {
                continue;
            };
            let coll = format!("attributes.{name}");
            let data = match ty {
                MeshAttributeType::Int | MeshAttributeType::Bool => {
                    AttrData::Ints(engine.foreach_get_ints(obj, &coll, "value", 1)?)
                }
                MeshAttributeType::Float => {
                    AttrData::Floats(engine.foreach_get_floats(obj, &coll, "value", 1)?)
                }
                MeshAttributeType::Float2 => {
                    AttrData::Floats(engine.foreach_get_floats(obj, &coll, "vector", 2)?)
                }
                MeshAttributeType::FloatVector => {
                    AttrData::Floats(engine.foreach_get_floats(obj, &coll, "vector", 3)?)
                }
                MeshAttributeType::Quaternion => {
                    AttrData::Floats(engine.foreach_get_floats(obj, &coll, "value", 4)?)
                }
                MeshAttributeType::FloatColor | MeshAttributeType::ByteColor => {
                    AttrData::Floats(engine.foreach_get_floats(obj, &coll, "color", 4)?)
                }
            };
            attrs.push(SourceAttr {
                name: info.name,
                domain,
                ty,
                data,
            });
        }
        snapshots.push(SourceSnapshot {
            object: obj,
            rel,
            mesh,
            materials,
            uv_layers,
            attrs,
        });
    }

    // Merge materials (preserve active's slots first, deduplicate joined materials).
    let mut merged_materials: Vec<Option<Handle>> = snapshots[0].materials.clone();
    let mut slot_remaps: Vec<Vec<i32>> = Vec::with_capacity(snapshots.len());
    for (idx, snap) in snapshots.iter().enumerate() {
        if idx == 0 {
            slot_remaps.push((0..snap.materials.len() as i32).collect());
            continue;
        }
        let mut remap = Vec::with_capacity(snap.materials.len());
        for &mat_opt in &snap.materials {
            if let Some(existing) = merged_materials.iter().position(|&m| m == mat_opt) {
                remap.push(existing as i32);
            } else {
                let slot = merged_materials.len() as i32;
                merged_materials.push(mat_opt);
                remap.push(slot);
            }
        }
        slot_remaps.push(remap);
    }

    // Merge geometry: positions, edges, polygons, corners, sharp flags, material_indices.
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut edges: Vec<[i32; 2]> = Vec::new();
    let mut sharp_edge: Vec<bool> = Vec::new();
    let mut corner_verts: Vec<i32> = Vec::new();
    let mut face_offsets: Vec<i32> = Vec::new();
    let mut material_indices: Vec<i32> = Vec::new();
    let mut sharp_face: Vec<bool> = Vec::new();
    let any_sharp_edge = snapshots.iter().any(|s| !s.mesh.sharp_edge.is_empty());
    let any_sharp_face = snapshots.iter().any(|s| !s.mesh.sharp_face.is_empty());
    let any_materials = !merged_materials.is_empty();

    for (snap_idx, snap) in snapshots.iter().enumerate() {
        let v_offset = i32::try_from(positions.len())
            .map_err(|_| ShimError::range("object.join: too many vertices"))?;
        for &p in &snap.mesh.positions {
            let world_p = snap
                .rel
                .transform_point3(glam::DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64));
            positions.push([world_p.x as f32, world_p.y as f32, world_p.z as f32]);
        }
        for &[a, b] in &snap.mesh.edges {
            edges.push([a + v_offset, b + v_offset]);
        }
        if any_sharp_edge {
            if snap.mesh.sharp_edge.len() == snap.mesh.edges.len() {
                sharp_edge.extend_from_slice(&snap.mesh.sharp_edge);
            } else {
                sharp_edge.resize(sharp_edge.len() + snap.mesh.edges.len(), false);
            }
        }
        let flip_winding = snap.rel.determinant() < 0.0;
        let nfaces = snap.mesh.face_count();
        for face in 0..nfaces {
            if face_offsets.is_empty() {
                face_offsets.push(0);
            }
            let start = snap.mesh.face_offsets[face] as usize;
            let end = snap.mesh.face_offsets[face + 1] as usize;
            if flip_winding {
                for &v in snap.mesh.corner_verts[start..end].iter().rev() {
                    corner_verts.push(v + v_offset);
                }
            } else {
                for &v in &snap.mesh.corner_verts[start..end] {
                    corner_verts.push(v + v_offset);
                }
            }
            face_offsets.push(
                i32::try_from(corner_verts.len())
                    .map_err(|_| ShimError::range("object.join: too many corners"))?,
            );
            if any_materials {
                let raw_mat = snap.mesh.material_indices.get(face).copied().unwrap_or(0);
                let remapped = slot_remaps[snap_idx]
                    .get(raw_mat.max(0) as usize)
                    .copied()
                    .unwrap_or(0);
                material_indices.push(remapped);
            }
            if any_sharp_face {
                sharp_face.push(snap.mesh.sharp_face.get(face).copied().unwrap_or(false));
            }
        }
    }

    // Collect union of UV layer names in order (active's first).
    let mut uv_order: Vec<String> = Vec::new();
    let mut uv_seen: HashSet<String> = HashSet::new();
    for snap in &snapshots {
        for (name, _) in &snap.uv_layers {
            if uv_seen.insert(name.clone()) {
                uv_order.push(name.clone());
            }
        }
    }
    let merged_uvs: Vec<(String, Vec<f32>)> = uv_order
        .iter()
        .map(|name| {
            let mut flat = Vec::with_capacity(corner_verts.len() * 2);
            for snap in &snapshots {
                let ncorners = snap.mesh.corner_verts.len();
                if let Some((_, vals)) = snap.uv_layers.iter().find(|(n, _)| n == name)
                    && vals.len() == ncorners
                {
                    for &[u, v] in vals {
                        flat.push(u);
                        flat.push(v);
                    }
                } else {
                    flat.resize(flat.len() + ncorners * 2, 0.0);
                }
            }
            (name.clone(), flat)
        })
        .collect();

    // Collect union of custom & color attributes by name (active's first).
    let mut attr_order: Vec<(String, MeshAttributeDomain, MeshAttributeType)> = Vec::new();
    let mut attr_index: HashMap<String, usize> = HashMap::new();
    for snap in &snapshots {
        for a in &snap.attrs {
            if !attr_index.contains_key(&a.name) {
                attr_index.insert(a.name.clone(), attr_order.len());
                attr_order.push((a.name.clone(), a.domain, a.ty));
            }
        }
    }

    // Apply merged materials to active mesh BEFORE mesh_replace so material_indices validate cleanly.
    if any_materials {
        engine.clear_materials(active_mesh_handle)?;
        for mat in merged_materials.iter().flatten() {
            engine.append_material(active_mesh_handle, *mat)?;
        }
    }

    // Replace geometry on active's mesh datablock.
    let geometry = MeshGeometry {
        positions,
        edges,
        corner_verts,
        face_offsets,
        uvs: Vec::new(),
        material_indices,
        sharp_face,
        sharp_edge,
    };
    engine.mesh_replace_dropping_attrs(active_mesh_handle, &geometry)?;

    // Write merged UV layers.
    for (name, flat) in &merged_uvs {
        engine.mesh_attribute_set(
            active_mesh_handle,
            name,
            MeshAttributeDomain::Corner,
            MeshAttributeType::Float2,
            MeshAttributeValues::Floats(flat),
        )?;
    }
    if !active_uv_attr.is_empty() && uv_seen.contains(&active_uv_attr) {
        let _ = engine.set_json(active_mesh_handle, "active_uv_map_attribute", json!(active_uv_attr));
    }
    if !default_uv_attr.is_empty() && uv_seen.contains(&default_uv_attr) {
        let _ = engine.set_json(active_mesh_handle, "default_uv_map_attribute", json!(default_uv_attr));
    }

    // Write merged color & custom attributes across all domains.
    for (name, domain, ty) in &attr_order {
        let width = ty.width();
        let count_of = |snap: &SourceSnapshot| match domain {
            MeshAttributeDomain::Point => snap.mesh.positions.len(),
            MeshAttributeDomain::Edge => snap.mesh.edges.len(),
            MeshAttributeDomain::Face => snap.mesh.face_count(),
            MeshAttributeDomain::Corner => snap.mesh.corner_verts.len(),
        };
        match ty {
            MeshAttributeType::Int | MeshAttributeType::Bool => {
                let mut merged = Vec::new();
                for snap in &snapshots {
                    let n = count_of(snap);
                    if let Some(src) = snap.attrs.iter().find(|a| a.name == *name && a.domain == *domain) {
                        match &src.data {
                            AttrData::Ints(vals) if vals.len() == n => merged.extend_from_slice(vals),
                            AttrData::Floats(vals) if vals.len() == n => {
                                merged.extend(vals.iter().map(|&f| f as i32));
                            }
                            _ => merged.resize(merged.len() + n, 0),
                        }
                    } else {
                        merged.resize(merged.len() + n, 0);
                    }
                }
                engine.mesh_attribute_set(
                    active_mesh_handle,
                    name,
                    *domain,
                    *ty,
                    MeshAttributeValues::Ints(&merged),
                )?;
            }
            _ => {
                let mut merged = Vec::new();
                for snap in &snapshots {
                    let n = count_of(snap) * width;
                    if let Some(src) = snap.attrs.iter().find(|a| a.name == *name && a.domain == *domain) {
                        match &src.data {
                            AttrData::Floats(vals) if vals.len() == n => {
                                merged.extend_from_slice(vals);
                            }
                            AttrData::Ints(vals) if vals.len() == n => {
                                merged.extend(vals.iter().map(|&v| v as f32));
                            }
                            _ => merged.resize(merged.len() + n, 0.0),
                        }
                    } else {
                        merged.resize(merged.len() + n, 0.0);
                    }
                }
                engine.mesh_attribute_set(
                    active_mesh_handle,
                    name,
                    *domain,
                    *ty,
                    MeshAttributeValues::Floats(&merged),
                )?;
            }
        }
    }
    if !active_color_attr.is_empty() && attr_index.contains_key(&active_color_attr) {
        let _ = engine.set_json(active_mesh_handle, "active_color_attribute", json!(active_color_attr));
    }
    if !default_color_attr.is_empty() && attr_index.contains_key(&default_color_attr) {
        let _ = engine.set_json(active_mesh_handle, "default_color_attribute", json!(default_color_attr));
    }

    // Remove consumed non-active source objects and leave active selected.
    let consumed: Vec<Handle> = snapshots[1..].iter().map(|s| s.object).collect();
    delete(engine, &consumed)?;
    engine.select(&[active], Some(active))?;
    Ok("FINISHED")
}

/// Run one operator on a staged document: an operator that fails leaves nothing of itself.
fn execute(
    engine: &mut NativeEngine,
    op: &str,
    kwargs: &Map<String, Value>,
    targets: &Targets,
    warnings: &mut Vec<String>,
) -> Rna<&'static str> {
    const FILL: &[&str] = &["NOTHING", "NGON", "TRIFAN"];
    if op.starts_with("mesh.primitive_") {
        let placement = Placement::of(kwargs)?;
        let (name, shape) = match op {
            "mesh.primitive_plane_add" => {
                ("Plane", plane(number(kwargs, "size", 2., 0., SIZE_MAX)?))
            }
            "mesh.primitive_cube_add" => ("Cube", cube(number(kwargs, "size", 2., 0., SIZE_MAX)?)),
            "mesh.primitive_uv_sphere_add" => {
                let segments = count(kwargs, "segments", 32, 3, 100_000)?;
                let rings = count(kwargs, "ring_count", 16, 3, 100_000)?;
                addressable(segments.saturating_mul(rings))?;
                (
                    "Sphere",
                    uv_sphere(segments, rings, number(kwargs, "radius", 1., 0., SIZE_MAX)?),
                )
            }
            "mesh.primitive_cylinder_add" => {
                let radius = number(kwargs, "radius", 1., 0., SIZE_MAX)?;
                (
                    "Cylinder",
                    frustum(
                        count(kwargs, "vertices", 32, 3, VERTICES_MAX)?,
                        radius,
                        radius,
                        number(kwargs, "depth", 2., 0., SIZE_MAX)?,
                        choice(kwargs, "end_fill_type", "NGON", FILL)?,
                    ),
                )
            }
            "mesh.primitive_cone_add" => {
                let bottom = number(kwargs, "radius1", 1., 0., SIZE_MAX)?;
                let top = number(kwargs, "radius2", 0., 0., SIZE_MAX)?;
                if bottom == 0. && top == 0. {
                    return Err(ShimError::value(
                        "radius1 and radius2 are both 0: the cone has no surface",
                    ));
                }
                (
                    "Cone",
                    frustum(
                        count(kwargs, "vertices", 32, 3, VERTICES_MAX)?,
                        bottom,
                        top,
                        number(kwargs, "depth", 2., 0., SIZE_MAX)?,
                        choice(kwargs, "end_fill_type", "NGON", FILL)?,
                    ),
                )
            }
            "mesh.primitive_grid_add" => {
                let xs = count(kwargs, "x_subdivisions", 10, 1, VERTICES_MAX)?;
                let ys = count(kwargs, "y_subdivisions", 10, 1, VERTICES_MAX)?;
                addressable((xs + 1).saturating_mul(ys + 1))?;
                (
                    "Grid",
                    grid(xs, ys, number(kwargs, "size", 2., 0., SIZE_MAX)?),
                )
            }
            "mesh.primitive_circle_add" => (
                "Circle",
                circle(
                    count(kwargs, "vertices", 32, 3, VERTICES_MAX)?,
                    number(kwargs, "radius", 1., 0., SIZE_MAX)?,
                    choice(kwargs, "fill_type", "NOTHING", FILL)?,
                ),
            ),
            "mesh.primitive_ico_sphere_add" => {
                let subs = count(kwargs, "subdivisions", 2, 1, 10)?;
                let radius = number(kwargs, "radius", 1., 0., SIZE_MAX)?;
                ("Icosphere", ico_sphere(subs, radius))
            }
            "mesh.primitive_torus_add" => {
                let major_seg = count(kwargs, "major_segments", 48, 3, 10_000)?;
                let minor_seg = count(kwargs, "minor_segments", 12, 3, 10_000)?;
                addressable(major_seg.saturating_mul(minor_seg))?;
                let mode = choice(kwargs, "mode", "MAJOR_MINOR", &["MAJOR_MINOR", "EXT_INT"])?;
                let (major_rad, minor_rad) = if mode == "EXT_INT" {
                    let ext = number(kwargs, "abso_major_rad", 1.25, 0., SIZE_MAX)?;
                    let int = number(kwargs, "abso_minor_rad", 0.75, 0., SIZE_MAX)?;
                    let minor = (ext - int) * 0.5;
                    (int + minor, minor)
                } else {
                    (
                        number(kwargs, "major_radius", 1., 0., SIZE_MAX)?,
                        number(kwargs, "minor_radius", 0.25, 0., SIZE_MAX)?,
                    )
                };
                ("Torus", torus(major_seg, minor_seg, major_rad, minor_rad))
            }
            "mesh.primitive_monkey_add" => {
                let size = number(kwargs, "size", 2., 0., SIZE_MAX)?;
                ("Suzanne", monkey(size))
            }
            other => {
                return Err(ShimError::unsupported(format!(
                    "bpy.ops.{other} has no native body"
                )));
            }
        };
        let calc_uvs = kwargs.get("calc_uvs") != Some(&Value::Bool(false))
            && kwargs.get("generate_uvs") != Some(&Value::Bool(false));
        if !calc_uvs {
            warnings.push("the new mesh has no UV map (calc_uvs is false)".into());
        }
        add_mesh(engine, name, shape, &placement, calc_uvs)?;
        return Ok("FINISHED");
    }
    match op {
        "object.empty_add" => {
            let placement = Placement::of(kwargs)?;
            choice(kwargs, "type", "PLAIN_AXES", &["PLAIN_AXES"]).map_err(|_| {
                ShimError::unsupported("type: this engine adds a PLAIN_AXES empty only")
            })?;
            let size = number(kwargs, "radius", 1., 0.0001, 1000.)?;
            let object = add_object(engine, "Empty", None, &placement)?;
            engine.set_json(object, "empty_display_size", json!(size))?;
        }
        "object.armature_add" => {
            let placement = Placement::of(kwargs)?;
            let _radius = number(kwargs, "radius", 1., 0., SIZE_MAX)?;
            let arm = engine.create(Kind::Armature, "Armature")?;
            engine.create_bone(arm, "Bone", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)?;
            let ob = add_object(engine, "Armature", Some(arm), &placement)?;
            let _ = engine.ensure_object_pose(ob)?;
            if kwargs.get("enter_editmode") == Some(&Value::Bool(true)) {
                // Caller mode map will also track if mode_set is used; single bone is ready.
            }
        }
        "object.camera_add" => {
            let placement = Placement::of(kwargs)?;
            let camera = engine.create(Kind::Camera, "Camera")?;
            add_object(engine, "Camera", Some(camera), &placement)?;
        }
        "object.volume_import" => {
            let placement = Placement::of(kwargs)?;
            let raw = kwargs
                .get("filepath")
                .and_then(Value::as_str)
                .ok_or_else(|| ShimError::value("filepath expects a string"))?;
            if raw.is_empty() {
                return Err(ShimError::value("filepath cannot be empty"));
            }
            let resolved = super::rna::resolve_operator_media_path(engine, raw, "object.volume_import")?;
            let stem = resolved
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("Volume");
            let vol = engine.create(Kind::Volume, stem)?;
            let stored = if kwargs.get("relative_path") == Some(&Value::Bool(true))
                && !engine.file_path().is_empty()
            {
                raw.to_owned()
            } else {
                resolved.to_string_lossy().into_owned()
            };
            engine.set_volume_filepath(vol, &stored)?;
            add_object(engine, stem, Some(vol), &placement)?;
        }
        "image.new" => {
            let name = kwargs
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("Untitled");
            let w = count(kwargs, "width", 1024, 1, 32768)? as u32;
            let h = count(kwargs, "height", 1024, 1, 32768)? as u32;
            let alpha = kwargs.get("alpha").and_then(Value::as_bool).unwrap_or(true);
            let float_buf = kwargs.get("float").and_then(Value::as_bool).unwrap_or(false);
            let tiled = kwargs.get("tiled").and_then(Value::as_bool).unwrap_or(false);
            let mut color = [0.0_f32, 0.0, 0.0, 1.0];
            if let Some(arr) = kwargs.get("color").and_then(Value::as_array) {
                if arr.len() != 3 && arr.len() != 4 {
                    return Err(ShimError::value("color expects 3 or 4 numbers"));
                }
                for (i, item) in arr.iter().enumerate() {
                    color[i] = item
                        .as_f64()
                        .filter(|n| n.is_finite())
                        .ok_or_else(|| ShimError::value("color expects finite numbers"))?
                        as f32;
                }
            }
            let img = engine.create(Kind::Image, name)?;
            engine.set_image_generated_meta(img, w, h, color, float_buf, alpha)?;
            if tiled {
                engine.set_str(img, "source", "TILED")?;
            }
        }
        "file.make_paths_relative" => {
            let blend_path = engine.file_path();
            if !blend_path.is_empty()
                && let Some(base) = std::path::Path::new(&blend_path).parent()
                && let Ok(canon_base) = std::fs::canonicalize(base)
            {
                let to_rel = |raw: &str| -> Option<String> {
                    if raw.is_empty() || raw.starts_with("//") {
                        return None;
                    }
                    let p = std::path::Path::new(raw);
                    let canon = std::fs::canonicalize(p).unwrap_or_else(|_| {
                        if p.is_absolute() {
                            p.to_path_buf()
                        } else {
                            canon_base.join(p)
                        }
                    });
                    let base_comps: Vec<_> = canon_base.components().collect();
                    let tgt_comps: Vec<_> = canon.components().collect();
                    if base_comps.first() != tgt_comps.first() {
                        return None;
                    }
                    let mut common = 0;
                    while common < base_comps.len()
                        && common < tgt_comps.len()
                        && base_comps[common] == tgt_comps[common]
                    {
                        common += 1;
                    }
                    let mut rel = String::from("//");
                    let mut first = true;
                    for _ in common..base_comps.len() {
                        if !first {
                            rel.push('/');
                        }
                        rel.push_str("..");
                        first = false;
                    }
                    for comp in &tgt_comps[common..] {
                        if !first {
                            rel.push('/');
                        }
                        rel.push_str(&comp.as_os_str().to_string_lossy());
                        first = false;
                    }
                    Some(rel)
                };
                for img in engine.items(Kind::Image) {
                    if engine.value(img).is_ok_and(|v| v.ptr("id.lib") == 0)
                        && let Ok(fp) = engine.image_filepath(img)
                        && let Some(rel) = to_rel(&fp)
                    {
                        let _ = engine.set_image_filepath(img, &rel);
                    }
                }
                for vol in engine.items(Kind::Volume) {
                    if engine.value(vol).is_ok_and(|v| v.ptr("id.lib") == 0)
                        && let Ok(fp) = engine.volume_filepath(vol)
                        && let Some(rel) = to_rel(&fp)
                    {
                        let _ = engine.set_volume_filepath(vol, &rel);
                    }
                }
            }
        }
        "file.make_paths_absolute" => {
            let blend_path = engine.file_path();
            if !blend_path.is_empty() {
                for img in engine.items(Kind::Image) {
                    if engine.value(img).is_ok_and(|v| v.ptr("id.lib") == 0)
                        && let Ok(fp) = engine.image_filepath(img)
                        && fp.starts_with("//")
                        && let Ok(exp) = crate::expand_path(&fp, &blend_path)
                    {
                        let _ = engine.set_image_filepath(img, &exp);
                    }
                }
                for vol in engine.items(Kind::Volume) {
                    if engine.value(vol).is_ok_and(|v| v.ptr("id.lib") == 0)
                        && let Ok(fp) = engine.volume_filepath(vol)
                        && fp.starts_with("//")
                        && let Ok(exp) = crate::expand_path(&fp, &blend_path)
                    {
                        let _ = engine.set_volume_filepath(vol, &exp);
                    }
                }
            }
        }
        "file.pack_all" => {
            for img in engine.items(Kind::Image) {
                if engine.value(img).is_ok_and(|v| v.ptr("id.lib") == 0)
                    && engine.image_packed_bytes(img).ok().flatten().is_none()
                {
                    if let Ok(px) = engine.image_pixels(img) {
                        let is_float = engine.value(img).is_ok_and(|v| v.int("gen_flag") & 1 != 0);
                        let _ = engine.set_image_pixels_as(img, &px, if is_float { "OPEN_EXR" } else { "PNG" });
                        engine.image_clear_dirty(img, true);
                    } else if let Ok(raw) = engine.image_filepath(img)
                        && !raw.is_empty()
                        && let Ok(resolved) = super::rna::resolve_operator_media_path(engine, &raw, "file.pack_all")
                        && let Ok(bytes) = std::fs::read(&resolved)
                    {
                        let _ = engine.set_image_packed_bytes(img, &bytes);
                        engine.image_clear_dirty(img, true);
                    }
                }
            }
        }
        "outliner.orphans_purge" => {
            let do_local = kwargs.get("do_local_ids").and_then(Value::as_bool).unwrap_or(true);
            let do_linked = kwargs.get("do_linked_ids").and_then(Value::as_bool).unwrap_or(true);
            let do_rec = kwargs.get("do_recursive").and_then(Value::as_bool).unwrap_or(false);
            engine.orphans_purge(do_local, do_linked, do_rec)?;
        }
        "object.light_add" => {
            let placement = Placement::of(kwargs)?;
            let kind = choice(kwargs, "type", "POINT", &["POINT", "SUN", "SPOT", "AREA"])?;
            let radius = number(kwargs, "radius", 1., 0., SIZE_MAX)?;
            let name = match kind {
                "SUN" => "Sun",
                "SPOT" => "Spot",
                "AREA" => "Area",
                _ => "Point",
            };
            let light = engine.create(Kind::Light, name)?;
            engine.set_json(light, "type", json!(kind))?;
            if kwargs.contains_key("radius") {
                engine.set_json(light, "shadow_soft_size", json!(radius))?;
            }
            add_object(engine, name, Some(light), &placement)?;
        }
        "object.select_all" => {
            let action = choice(
                kwargs,
                "action",
                "TOGGLE",
                &["TOGGLE", "SELECT", "DESELECT", "INVERT"],
            )?;
            let all = scene_objects(engine)?;
            let selected = engine.selected_objects()?;
            let next: Vec<Handle> = match action {
                "SELECT" => all,
                "DESELECT" => Vec::new(),
                "INVERT" => all
                    .into_iter()
                    .filter(|object| !selected.contains(object))
                    .collect(),
                _ if selected.is_empty() => all,
                _ => Vec::new(),
            };
            let active = engine.active_object();
            engine.select(&next, active)?;
        }
        "object.delete" => {
            let doomed = targets.selected(engine)?;
            if doomed.is_empty() {
                return Ok("CANCELLED");
            }
            delete(engine, &doomed)?;
        }
        "object.join" => {
            return join_objects(engine, targets);
        }
        "object.shade_smooth" | "object.shade_flat" => {
            let smooth = op == "object.shade_smooth";
            let mut any = false;
            for object in targets.selected(engine)? {
                let (is_mesh, faces) = {
                    let value = engine.value(object)?;
                    let is_mesh = value.int("type") == 1;
                    let faces = if is_mesh {
                        engine.mesh_read(object)?.face_count()
                    } else {
                        0
                    };
                    (is_mesh, faces)
                };
                if is_mesh && faces > 0 {
                    // By handle: a linked object may share the name.
                    engine.foreach_set_ints(
                        object,
                        "polygons",
                        "use_smooth",
                        &vec![i32::from(smooth); faces],
                    )?;
                }
                any |= is_mesh;
            }
            if !any {
                return Ok("CANCELLED");
            }
        }
        other => {
            return Err(ShimError::unsupported(format!(
                "bpy.ops.{other} has no native body"
            )));
        }
    }
    Ok("FINISHED")
}

fn object_of(name: &str, value: Option<&HostValue>) -> Result<Map<String, Value>, HostValue> {
    match value {
        Some(HostValue::String(text)) => serde_json::from_str::<Value>(&text.to_string_lossy())
            .ok()
            .and_then(|value| value.as_object().cloned())
            .ok_or_else(|| {
                thrown(&ShimError::invalid(format!(
                    "{name}: its arguments are not a JSON object"
                )))
            }),
        _ => Ok(Map::new()),
    }
}

/// `__rna.op(id, kwargs_json | null, override_json | null)`: poll (null kwargs) or run a native
/// operator.
pub(super) fn call(args: Vec<HostValue>) -> Result<HostValue, HostValue> {
    let Some(op) = name_of(&args) else {
        return Err(thrown(&ShimError::invalid(
            "bpy.ops: expected an operator id",
        )));
    };
    let name = format!("bpy.ops.{op}");
    let poll = !matches!(args.get(1), Some(HostValue::String(_)));
    let kwargs = object_of(&name, args.get(1))?;
    let overrides = object_of(&name, args.get(2))?;
    let outcome = with_run(|run| {
        if run.cancelled() {
            return Err(HostValue::Interrupt);
        }
        let refusal = run.policy.operator_arguments_refusal(&op, &kwargs);
        let keys = spec(&op);
        let host_io = super::host_io::binding(&op);
        // A poll answers; it does not throw for an operator this run cannot call.
        if poll {
            let served = keys.is_some() || host_io.is_some_and(|binding| binding.bound.is_some());
            return Ok(HostValue::Bool(refusal.is_none() && served));
        }
        if let Some(error) = refusal {
            return Err(refused(run, error));
        }
        // An operator whose body is the session's file reader or writer.
        if let Some(binding) = host_io {
            let Some(entry) = binding.bound else {
                return Err(thrown(&ShimError::unsupported(binding.unavailable())));
            };
            let started = Instant::now();
            let jail = std::sync::Arc::clone(&run.jail);
            fn resolve_override_value(run: &super::scope::Run<'_>, v: &Value) -> Value {
                match v {
                    Value::Object(map) if map.len() == 1 && map.contains_key("__r") => map["__r"]
                        .as_f64()
                        .and_then(|id| run.refs.record(id).ok())
                        .and_then(|h| run.engine.value(h).ok())
                        .map(|rec| Value::String(rec.id_name().to_owned()))
                        .unwrap_or_else(|| v.clone()),
                    Value::Array(items) => Value::Array(
                        items
                            .iter()
                            .map(|item| resolve_override_value(run, item))
                            .collect(),
                    ),
                    _ => v.clone(),
                }
            }
            let resolved_overrides = if overrides.is_empty() {
                Value::Null
            } else {
                Value::Object(
                    overrides
                        .iter()
                        .map(|(k, v)| (k.clone(), resolve_override_value(run, v)))
                        .collect(),
                )
            };
            let result = entry(&mut super::host_io::HostIoCall {
                engine: &mut *run.engine,
                jail: &jail,
                files: run.commands.files(),
                kwargs: &kwargs,
                overrides: resolved_overrides,
            });
            run.stats.record(&name, &result, None, started);
            if run.cancelled() {
                return Err(HostValue::Interrupt);
            }
            return match result {
                Ok(value) => {
                    run.touched = true;
                    let status = value["status"].as_str().unwrap_or("FINISHED").to_owned();
                    Ok(HostValue::array([HostValue::from(status)]))
                }
                Err(error) => Err(super::rna::command_thrown(&name, &error)),
            };
        }
        let Some(keys) = keys else {
            let error = ShimError::unsupported(format!(
                "{name} is not available: this engine runs the mesh primitives, object.select_all, object.delete, object.shade_smooth/shade_flat, object.empty_add, object.camera_add and object.light_add natively, and the operators of the bl_ops module; use D, C or a ba command for the rest"
            ));
            return Err(thrown(&error));
        };
        let adds = op.starts_with("mesh.primitive_") || op.ends_with("_add");
        if let Some(unknown) = kwargs.keys().find(|key| {
            !keys.contains(&key.as_str()) && !(adds && PLACEMENT.contains(&key.as_str()))
        }) {
            let error =
                ShimError::invalid(format!("{name}: Unknown operator argument '{unknown}'"));
            return Err(thrown(&error));
        }
        let targets = match Targets::of(run, &overrides) {
            Ok(targets) => targets,
            Err(mut error) => {
                error.message = format!("{name}: {}", error.message);
                return Err(thrown(&error));
            }
        };
        if op == "object.mode_set" {
            let started = Instant::now();
            let step = (|| -> Rna<&'static str> {
                let target = targets
                    .active
                    .or_else(|| run.engine.active_object())
                    .ok_or_else(|| ShimError::invalid("context has no active object"))?;
                let requested = choice(
                    &kwargs,
                    "mode",
                    "OBJECT",
                    &[
                        "OBJECT",
                        "EDIT",
                        "POSE",
                        "SCULPT",
                        "VERTEX_PAINT",
                        "WEIGHT_PAINT",
                        "TEXTURE_PAINT",
                    ],
                )?;
                let toggle = match kwargs.get("toggle") {
                    None => false,
                    Some(Value::Bool(b)) => *b,
                    Some(_) => return Err(ShimError::value("'toggle' expects a boolean")),
                };
                let next = if toggle && run.object_mode(target) == requested {
                    "OBJECT"
                } else {
                    requested
                };
                let ob_type = run.engine.value(target)?.int("type");
                let ok = match next {
                    "OBJECT" => true,
                    "POSE" => ob_type == 25,
                    "EDIT" => matches!(ob_type, 1 | 2 | 3 | 4 | 5 | 22 | 25),
                    "SCULPT" | "VERTEX_PAINT" | "WEIGHT_PAINT" | "TEXTURE_PAINT" => ob_type == 1,
                    _ => false,
                };
                if !ok {
                    return Err(ShimError::value(format!(
                        "object cannot enter mode '{next}'"
                    )));
                }
                if ob_type == 25 && run.engine.value(target)?.ptr("id.lib") == 0 {
                    let _ = run.engine.ensure_object_pose(target)?;
                }
                let mode_bits: i32 = match next {
                    "OBJECT" => 0,
                    "EDIT" => 1,
                    "SCULPT" => 2,
                    "VERTEX_PAINT" => 4,
                    "WEIGHT_PAINT" => 8,
                    "TEXTURE_PAINT" => 16,
                    "POSE" => 64,
                    _ => 0,
                };
                let mut affected = vec![target];
                if next == "EDIT" {
                    for sel in targets.selected(run.engine).unwrap_or_default() {
                        if sel != target
                            && run.engine.value(sel).is_ok_and(|v| v.int("type") == ob_type)
                        {
                            affected.push(sel);
                        }
                    }
                } else if next == "OBJECT" {
                    for sel in run.engine.items(Kind::Object) {
                        if sel != target && run.object_mode(sel) == "EDIT" {
                            affected.push(sel);
                        }
                    }
                }
                for ob in affected {
                    if run.engine.value(ob).is_ok_and(|v| v.ptr("id.lib") == 0) {
                        let _ = run.engine.set_i32(ob, "mode", mode_bits);
                    }
                    if next == "OBJECT" {
                        run.modes.remove(&ob.old());
                    } else {
                        run.modes.insert(ob.old(), next.to_owned());
                    }
                }
                Ok("FINISHED")
            })()
            .map_err(|mut error| {
                error.message = format!("{name}: {}", error.message);
                error
            });
            let recorded: Result<(), CommandError> = match &step {
                Ok(_) => Ok(()),
                Err(error) => Err(super::rna::shim_command_error(error.clone())),
            };
            run.stats.record(&name, &recorded, None, started);
            return match step {
                Ok(status) => Ok(HostValue::array([HostValue::from(status)])),
                Err(error) => Err(thrown(&error)),
            };
        }
        let started = Instant::now();
        let mut warnings = Vec::new();
        let result = run
            .engine
            .transaction(|engine| execute(engine, &op, &kwargs, &targets, &mut warnings))
            .map_err(|mut error| {
                error.message = format!("{name}: {}", error.message);
                error
            });
        let recorded: Result<(), CommandError> = match &result {
            Ok(_) => Ok(()),
            Err(error) => Err(super::rna::shim_command_error(error.clone())),
        };
        run.stats.record(&name, &recorded, None, started);
        match result {
            Ok(status) => {
                run.touched = true;
                for warning in warnings {
                    let line = format!("{name}: {warning}");
                    if run.warnings.len() < 20 && !run.warnings.contains(&line) {
                        run.warnings.push(line);
                    }
                }
                Ok(HostValue::array([HostValue::from(status)]))
            }
            Err(error) => Err(thrown(&error)),
        }
    });
    outcome.unwrap_or_else(|| Err(not_serving(&name)))
}
