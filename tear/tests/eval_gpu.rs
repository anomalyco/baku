//! P-EVAL-GPU: seeded properties of the headless GPU modifier evaluator.
//!
//! Every property acquires a real hardware wgpu adapter through `evaluate`;
//! when no adapter exists the property prints a notice and returns cleanly.
//!
//! Covers:
//! - **P-EVAL-GPU-1**: Weighted Normal modes/weights/thresholds preserve planar
//!   normals, give cube corner diagonals, favor large/small faces for weight
//!   100/1, and rotate with the mesh.
//! - **P-EVAL-GPU-2**: Linear blend skinning matches an analytic weighted
//!   affine blend across frames and leaves unweighted vertices at rest.
//! - **P-EVAL-GPU-3**: Dual-quaternion skinning matches rigid transforms for
//!   one bone, preserves volume for opposing rotations and differs from LBS.
//! - **P-EVAL-GPU-4**: Shrinkwrap projects to the exact nearest point and keeps
//!   the requested signed offset along the surface side.
//! - **P-EVAL-GPU-5**: Catmull-Clark subdivision has exact quad topology and
//!   vertex counts, stays in the convex hull, preserves planes and rigidly
//!   moves with the input.
//! - **P-EVAL-GPU-6**: Repeated evaluation of a full stack and multi-frame
//!   pose batch is bit-identical.
//! - **P-EVAL-GPU-7**: Over-budget requests fail closed and a roomy budget
//!   evaluates the expected topology.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};

use ba_eval_gpu::{Mesh, Modifier, Output, evaluate};
use glam::{EulerRot, Mat4, Quat, Vec3};
use tear_pbt::prelude::*;

const LARGE_BUDGET: u64 = 1 << 30;

fn skip_notice() {
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        eprintln!("[P-EVAL-GPU] no hardware wgpu adapter; skipping GPU properties");
    }
}

fn no_adapter(error: &anyhow::Error) -> bool {
    let text = format!("{error:#}").to_ascii_lowercase();
    [
        "no adapter",
        "no gpu adapter",
        "no wgpu adapter",
        "compatible wgpu adapter",
        "no suitable",
        "adapters found",
        "request_adapter",
        "no available adapter",
        "adapter not found",
        "software adapter",
    ]
    .iter()
    .any(|needle| text.contains(needle))
}

fn gpu_eval(mesh: &Mesh, stack: &[Modifier], frames: usize) -> Option<Output> {
    match evaluate(mesh, stack, frames, LARGE_BUDGET) {
        Ok(out) => Some(out),
        Err(error) if no_adapter(&error) => {
            skip_notice();
            None
        }
        Err(error) => panic!("evaluate failed: {error:#}"),
    }
}

fn edges_for(faces: &[Vec<u32>]) -> Vec<[u32; 2]> {
    let mut seen = HashSet::new();
    let mut edges = Vec::new();
    for face in faces {
        for k in 0..face.len() {
            let a = face[k];
            let b = face[(k + 1) % face.len()];
            let edge = if a < b { [a, b] } else { [b, a] };
            if seen.insert(edge) {
                edges.push(edge);
            }
        }
    }
    edges
}

fn make_mesh(positions: Vec<[f32; 3]>, faces: Vec<Vec<u32>>) -> Mesh {
    let edges = edges_for(&faces);
    Mesh {
        positions,
        faces,
        edges,
    }
}

fn cube() -> Mesh {
    make_mesh(
        vec![
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        vec![
            vec![0, 3, 2, 1],
            vec![4, 5, 6, 7],
            vec![0, 1, 5, 4],
            vec![1, 2, 6, 5],
            vec![2, 3, 7, 6],
            vec![3, 0, 4, 7],
        ],
    )
}

fn planar_quads() -> Mesh {
    make_mesh(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.5, 0.0, 0.0],
            [2.5, 1.0, 0.0],
        ],
        vec![vec![0, 1, 2, 3], vec![1, 4, 5, 2]],
    )
}

/// Two non-coplanar triangles sharing edge 0-1: big +Z area 4.5, small +Y area 0.75.
fn wedge() -> Mesh {
    make_mesh(
        vec![
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [1.0, 0.0, 0.5],
        ],
        vec![vec![0, 1, 2], vec![1, 0, 3]],
    )
}

fn rotation(x: f32, y: f32, z: f32) -> Mat4 {
    Mat4::from_quat(Quat::from_euler(EulerRot::XYZ, x, y, z))
}

fn near(a: [f32; 3], b: Vec3, tolerance: f32) -> bool {
    (Vec3::from_array(a) - b).length() <= tolerance
}

fn is_unit(v: [f32; 3]) -> bool {
    let len = Vec3::from_array(v).length();
    (len - 1.0).abs() <= 2e-3
}

fn check_layout(out: &Output, frames: usize, vertices: usize) {
    assert!(!out.adapter.is_empty(), "adapter name must be reported");
    assert_eq!(out.positions.len(), frames * vertices);
    assert_eq!(out.normals.len(), frames * vertices);
    assert!(
        out.positions
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite()))
    );
    assert!(out.normals.iter().all(|n| n.iter().all(|v| v.is_finite())));
}

fn cube_topology(levels: u32) -> (usize, usize) {
    let (mut v, mut e, mut f) = (8usize, 12usize, 6usize);
    for _ in 0..levels {
        v = v + e + f;
        e = 2 * e + 4 * f;
        f *= 4;
    }
    (v, f)
}

fn quad_topology(levels: u32) -> usize {
    let (mut v, mut e, mut f) = (4usize, 4usize, 1usize);
    for _ in 0..levels {
        v = v + e + f;
        e = 2 * e + 4 * f;
        f *= 4;
    }
    v
}

fn shrink_plane() -> Vec<[[f32; 3]; 3]> {
    vec![
        [[-4.0, -4.0, 0.0], [4.0, -4.0, 0.0], [4.0, 4.0, 0.0]],
        [[-4.0, -4.0, 0.0], [4.0, 4.0, 0.0], [-4.0, 4.0, 0.0]],
    ]
}

fn oracle_triangles() -> Vec<[[f32; 3]; 3]> {
    vec![
        [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0]],
        [[-2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 1.5]],
    ]
}

fn closest_on_tri(p: Vec3, tri: [[f32; 3]; 3]) -> Vec3 {
    let a = Vec3::from_array(tri[0]);
    let b = Vec3::from_array(tri[1]);
    let c = Vec3::from_array(tri[2]);
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        return a + ab * if denom != 0.0 { d1 / denom } else { 0.0 };
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        return a + ac * if denom != 0.0 { d2 / denom } else { 0.0 };
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom != 0.0 { (d4 - d3) / denom } else { 0.0 };
        return b + (c - b) * w;
    }
    let denom = va + vb + vc;
    if denom == 0.0 {
        return a;
    }
    let v = vb / denom;
    let w = vc / denom;
    a + ab * v + ac * w
}

fn nearest_on_triangles(p: Vec3, triangles: &[[[f32; 3]; 3]]) -> Vec3 {
    let mut best = Vec3::ZERO;
    let mut best_d2 = f32::INFINITY;
    for &tri in triangles {
        let q = closest_on_tri(p, tri);
        let d2 = q.distance_squared(p);
        if d2 < best_d2 {
            best_d2 = d2;
            best = q;
        }
    }
    best
}

fn distance_to_triangles(p: Vec3, triangles: &[[[f32; 3]; 3]]) -> f32 {
    triangles
        .iter()
        .map(|&tri| p.distance(closest_on_tri(p, tri)))
        .fold(f32::INFINITY, f32::min)
}

#[test]
fn p_eval_weighted_normals() {
    // Fixed weight-bias check: weight 100 favors the large +Z face, 1 the small +Y face.
    let geometry = wedge();
    for (weight, expected) in [(100u32, Vec3::Z), (1u32, Vec3::Y)] {
        let stack = [Modifier::WeightedNormal {
            weight,
            threshold: 0.0,
            mode: 0,
        }];
        let Some(out) = gpu_eval(&geometry, &stack, 1) else {
            return;
        };
        check_layout(&out, 1, geometry.positions.len());
        let normal = Vec3::from_array(out.normals[0]);
        assert!(
            normal.dot(expected) > 0.999,
            "weight {weight} normal {normal:?} should follow {expected:?}"
        );
    }

    property(
        r#gen::tuple((
            r#gen::u32_range(1..=100),
            r#gen::f32_range(0.0..=0.5),
            r#gen::u8_range(0..=2),
            r#gen::f32_range(-1.5..=1.5),
            r#gen::f32_range(-1.5..=1.5),
            r#gen::f32_range(-1.5..=1.5),
        )),
        |_cx, (weight, threshold, mode, rx, ry, rz)| {
            let stack = [Modifier::WeightedNormal {
                weight,
                threshold,
                mode: mode as u32,
            }];

            let plane = planar_quads();
            let Some(out) = gpu_eval(&plane, &stack, 1) else {
                return;
            };
            check_layout(&out, 1, plane.positions.len());
            prop_assert_eq!(&out.faces, &plane.faces);
            for (got, want) in out.positions.iter().zip(&plane.positions) {
                prop_assert!(near(*got, Vec3::from_array(*want), 1e-6));
            }
            for normal in &out.normals {
                prop_assert!(near(*normal, Vec3::Z, 2e-4), "planar normal {normal:?}");
            }

            let cube = cube();
            let Some(out) = gpu_eval(&cube, &stack, 1) else {
                return;
            };
            check_layout(&out, 1, cube.positions.len());
            for (position, normal) in cube.positions.iter().zip(&out.normals) {
                let expected = Vec3::from_array(*position).normalize();
                prop_assert!(
                    near(*normal, expected, 2e-4),
                    "cube normal {normal:?} != {expected:?} for mode {mode}"
                );
            }

            let r = rotation(rx, ry, rz);
            let mut moved = geometry.clone();
            for position in &mut moved.positions {
                *position = r.transform_point3(Vec3::from_array(*position)).to_array();
            }
            let Some(base) = gpu_eval(&geometry, &stack, 1) else {
                return;
            };
            let Some(turned) = gpu_eval(&moved, &stack, 1) else {
                return;
            };
            check_layout(&base, 1, geometry.positions.len());
            check_layout(&turned, 1, geometry.positions.len());
            for (before, after) in base.normals.iter().zip(&turned.normals) {
                let expected = r.transform_vector3(Vec3::from_array(*before));
                prop_assert!(
                    near(*after, expected, 4e-4),
                    "weighted normal did not rotate: {before:?} -> {after:?}, want {expected:?}"
                );
            }
        },
    )
    .property_id("P-EVAL-GPU-1")
    .title("Weighted normals keep planes, cube diagonals, face bias and rigid rotation")
    .seed(0xE7A1_0001)
    .runs(100)
    .check();
}

#[test]
fn p_eval_lbs() {
    property(
        r#gen::tuple((
            r#gen::f32_range(-1.2..=1.2),
            r#gen::f32_range(-1.2..=1.2),
            r#gen::f32_range(-1.2..=1.2),
            r#gen::f32_range(-1.5..=1.5),
            r#gen::f32_range(-1.5..=1.5),
            r#gen::f32_range(-1.5..=1.5),
            r#gen::f32_range(0.05..=0.95),
        )),
        |_cx, (ax, ay, az, tx, ty, tz, w)| {
            let bone0 = Mat4::from_translation(Vec3::new(tx, ty, tz)) * rotation(ax, ay, az);
            let bone1 = Mat4::from_translation(Vec3::new(-ty, tx, -tz))
                * rotation(-ay, az, ax)
                * Mat4::from_scale(Vec3::new(1.15, 0.85, 1.05));
            let poses = vec![vec![bone0, bone1], vec![bone1, bone0]];
            let geometry = cube();
            let vertices = geometry.positions.len();
            let weights: Vec<Vec<(u32, f32)>> = (0..vertices)
                .map(|i| {
                    if i == 0 {
                        Vec::new()
                    } else {
                        vec![(0, w), (1, 1.0 - w)]
                    }
                })
                .collect();
            let stack = [Modifier::Armature {
                rig_to_mesh: vec![],
                weights,
                poses: poses.clone(),
                preserve_volume: false,
            }];
            let Some(out) = gpu_eval(&geometry, &stack, 2) else {
                return;
            };
            check_layout(&out, 2, vertices);
            prop_assert_eq!(&out.faces, &geometry.faces);
            for (frame, palette) in poses.iter().enumerate() {
                for (i, position) in geometry.positions.iter().enumerate() {
                    let p = Vec3::from_array(*position);
                    let expected = if i == 0 {
                        p
                    } else {
                        w * palette[0].transform_point3(p)
                            + (1.0 - w) * palette[1].transform_point3(p)
                    };
                    let actual = out.positions[frame * vertices + i];
                    prop_assert!(
                        near(actual, expected, 2e-4),
                        "LBS frame {frame} vertex {i}: {actual:?} != {expected:?}"
                    );
                }
            }
            for normal in &out.normals {
                prop_assert!(is_unit(*normal), "non-unit normal {normal:?}");
            }
        },
    )
    .property_id("P-EVAL-GPU-2")
    .title(
        "LBS matches the analytic weighted affine blend per frame and leaves empty weights at rest",
    )
    .seed(0xE7A1_0002)
    .runs(100)
    .check();
}

#[test]
fn p_eval_dq() {
    property(
        r#gen::tuple((
            r#gen::u8_range(0..=2),
            r#gen::f32_range(0.1..=1.3),
            r#gen::f32_range(-1.5..=1.5),
            r#gen::f32_range(-1.5..=1.5),
            r#gen::f32_range(-1.5..=1.5),
        )),
        |_cx, (axis_kind, theta, tx, ty, tz)| {
            let axis = match axis_kind % 3 {
                0 => Vec3::X,
                1 => Vec3::Y,
                _ => Vec3::Z,
            };
            let plus = Mat4::from_quat(Quat::from_axis_angle(axis, theta));
            let minus = Mat4::from_quat(Quat::from_axis_angle(axis, -theta));
            let rigid = Mat4::from_translation(Vec3::new(tx, ty, tz)) * plus;
            let geometry = cube();
            let vertices = geometry.positions.len();

            let single = vec![vec![(0, 1.0)]; vertices];
            let stack = [Modifier::Armature {
                rig_to_mesh: vec![],
                weights: single,
                poses: vec![vec![rigid]],
                preserve_volume: true,
            }];
            let Some(out) = gpu_eval(&geometry, &stack, 1) else {
                return;
            };
            check_layout(&out, 1, vertices);
            for (i, position) in geometry.positions.iter().enumerate() {
                let expected = rigid.transform_point3(Vec3::from_array(*position));
                prop_assert!(
                    near(out.positions[i], expected, 2e-4),
                    "DQ rigid bone vertex {i}: {:?} != {expected:?}",
                    out.positions[i]
                );
            }

            let opposite = vec![vec![(0, 0.5), (1, 0.5)]; vertices];
            let poses = vec![vec![plus, minus]];
            let dq_stack = [Modifier::Armature {
                rig_to_mesh: vec![],
                weights: opposite.clone(),
                poses: poses.clone(),
                preserve_volume: true,
            }];
            let Some(dq) = gpu_eval(&geometry, &dq_stack, 1) else {
                return;
            };
            check_layout(&dq, 1, vertices);
            for (i, position) in geometry.positions.iter().enumerate() {
                let expected = Vec3::from_array(*position);
                prop_assert!(
                    near(dq.positions[i], expected, 3e-4),
                    "DQ opposing rotations should preserve vertex {i}: {:?} != {expected:?}",
                    dq.positions[i]
                );
            }

            let lbs_stack = [Modifier::Armature {
                rig_to_mesh: vec![],
                weights: opposite,
                poses,
                preserve_volume: false,
            }];
            let Some(lbs) = gpu_eval(&geometry, &lbs_stack, 1) else {
                return;
            };
            check_layout(&lbs, 1, vertices);
            let cosine = theta.cos();
            for (i, position) in geometry.positions.iter().enumerate() {
                let p = Vec3::from_array(*position);
                let parallel = axis * p.dot(axis);
                let expected = parallel + (p - parallel) * cosine;
                prop_assert!(
                    near(lbs.positions[i], expected, 2e-4),
                    "LBS opposing rotations vertex {i}: {:?} != {expected:?}",
                    lbs.positions[i]
                );
            }
        },
    )
    .property_id("P-EVAL-GPU-3")
    .title("DQ matches rigid single-bone transforms and preserves volume where LBS contracts")
    .seed(0xE7A1_0003)
    .runs(100)
    .check();
}

#[test]
fn p_eval_shrinkwrap() {
    property(
        r#gen::tuple((
            r#gen::f32_range(-1.0..=1.0),
            r#gen::f32_range(0.2..=2.0),
            r#gen::f32_range(-1.5..=1.5),
            r#gen::f32_range(-1.5..=1.5),
            r#gen::f32_range(-1.5..=1.5),
        )),
        |_cx, (offset, height, qx, qy, qz)| {
            let source = make_mesh(
                vec![
                    [-1.0, -1.0, height],
                    [1.0, -0.5, height],
                    [0.0, 1.5, height],
                ],
                vec![vec![0, 1, 2]],
            );
            let stack = [Modifier::Shrinkwrap {
                triangles: shrink_plane(),
                offset,
            }];
            let Some(out) = gpu_eval(&source, &stack, 1) else {
                return;
            };
            check_layout(&out, 1, source.positions.len());
            for (i, position) in source.positions.iter().enumerate() {
                let expected = Vec3::new(position[0], position[1], offset);
                prop_assert!(
                    near(out.positions[i], expected, 3e-4),
                    "shrink offset vertex {i}: {:?} != {expected:?}",
                    out.positions[i]
                );
            }

            let query = Vec3::new(qx, qy, qz);
            let probe = make_mesh(
                vec![
                    query.to_array(),
                    (query + Vec3::X * 10.0).to_array(),
                    (query + Vec3::Y * 10.0).to_array(),
                ],
                vec![vec![0, 1, 2]],
            );
            let target = oracle_triangles();
            let nearest_stack = [Modifier::Shrinkwrap {
                triangles: target.clone(),
                offset: 0.0,
            }];
            let Some(projected) = gpu_eval(&probe, &nearest_stack, 1) else {
                return;
            };
            check_layout(&projected, 1, probe.positions.len());
            let actual = Vec3::from_array(projected.positions[0]);
            let oracle = nearest_on_triangles(query, &target);
            prop_assert!(
                (actual.distance(query) - oracle.distance(query)).abs() <= 4e-4,
                "nearest distance mismatch: actual {actual:?}, oracle {oracle:?}, query {query:?}"
            );
            prop_assert!(
                distance_to_triangles(actual, &target) <= 4e-4,
                "projected point {actual:?} is not on the target surface"
            );
        },
    )
    .property_id("P-EVAL-GPU-4")
    .title("Shrinkwrap finds the nearest surface point and applies the signed offset")
    .seed(0xE7A1_0004)
    .runs(100)
    .check();
}

#[test]
fn p_eval_subsurf() {
    property(
        r#gen::tuple((
            r#gen::u32_range(1..=3),
            r#gen::bool(),
            r#gen::bool(),
            r#gen::f32_range(-1.5..=1.5),
            r#gen::f32_range(-1.5..=1.5),
            r#gen::f32_range(-1.5..=1.5),
            r#gen::f32_range(-1.5..=1.5),
            r#gen::f32_range(-1.5..=1.5),
        )),
        |_cx, (levels, keep_corners, limit, rx, ry, rz, tx, ty)| {
            let stack = [Modifier::Subsurf {
                levels,
                keep_corners,
                limit,
            }];

            let base = cube();
            let Some(out) = gpu_eval(&base, &stack, 1) else {
                return;
            };
            let (vertices, faces) = cube_topology(levels);
            check_layout(&out, 1, vertices);
            prop_assert_eq!(out.faces.len(), faces);
            for face in &out.faces {
                prop_assert_eq!(face.len(), 4, "subdivision output faces are quads");
                for &index in face {
                    prop_assert!((index as usize) < vertices);
                }
            }
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for position in &out.positions {
                for axis in 0..3 {
                    prop_assert!(position[axis].abs() <= 0.5 + 3e-4, "left cube hull");
                    min[axis] = min[axis].min(position[axis]);
                    max[axis] = max[axis].max(position[axis]);
                }
            }
            for axis in 0..3 {
                let extent = max[axis] - min[axis];
                prop_assert!(
                    (min[axis] + max[axis]).abs() <= 3e-4,
                    "cube subdivision stays centered on axis {axis}"
                );
                prop_assert!(
                    extent > 0.05 && extent <= 1.0 + 3e-4,
                    "cube subdivision extent {extent} on axis {axis}"
                );
            }
            for (position, normal) in out.positions.iter().zip(&out.normals) {
                prop_assert!(is_unit(*normal), "non-unit subdivided normal {normal:?}");
                prop_assert!(
                    Vec3::from_array(*normal).dot(Vec3::from_array(*position)) > 0.0,
                    "normal {normal:?} should point outward at {position:?}"
                );
            }

            let plane = make_mesh(
                vec![
                    [-1.0, -1.0, 0.37],
                    [1.0, -1.0, 0.37],
                    [1.0, 1.0, 0.37],
                    [-1.0, 1.0, 0.37],
                ],
                vec![vec![0, 1, 2, 3]],
            );
            let Some(flat) = gpu_eval(&plane, &stack, 1) else {
                return;
            };
            check_layout(&flat, 1, quad_topology(levels));
            for position in &flat.positions {
                prop_assert!(
                    (position[2] - 0.37).abs() <= 3e-4,
                    "planar subdivision left its plane: {position:?}"
                );
            }

            let transform = Mat4::from_translation(Vec3::new(tx, ty, 0.3 * tx - 0.5 * ty))
                * rotation(rx, ry, rz);
            let mut moved = base.clone();
            for position in &mut moved.positions {
                *position = transform
                    .transform_point3(Vec3::from_array(*position))
                    .to_array();
            }
            let Some(turned) = gpu_eval(&moved, &stack, 1) else {
                return;
            };
            check_layout(&turned, 1, vertices);
            prop_assert_eq!(&turned.faces, &out.faces);
            for (before, after) in out.positions.iter().zip(&turned.positions) {
                let expected = transform.transform_point3(Vec3::from_array(*before));
                prop_assert!(
                    near(*after, expected, 5e-4),
                    "subdivision is not rigid-equivariant: {after:?} != {expected:?}"
                );
            }
        },
    )
    .property_id("P-EVAL-GPU-5")
    .title("Subdivision keeps exact Catmull-Clark topology, convex hull, planes and rigid motion")
    .seed(0xE7A1_0005)
    .runs(100)
    .check();
}

#[test]
fn p_eval_deterministic() {
    property(
        r#gen::tuple((
            r#gen::f32_range(-0.2..=0.2),
            r#gen::f32_range(-0.5..=0.5),
            r#gen::f32_range(0.0..=0.8),
            r#gen::u32_range(1..=3),
            r#gen::u32_range(1..=100),
            r#gen::f32_range(0.0..=0.2),
            r#gen::u8_range(0..=2),
            r#gen::bool(),
        )),
        |_cx, (dist, offset, factor, iterations, weight, threshold, mode, corrective)| {
            let geometry = cube();
            let vertices = geometry.positions.len();
            let weights: Vec<Vec<(u32, f32)>> = (0..vertices)
                .map(|i| {
                    if i % 4 == 0 {
                        vec![(0, 1.0)]
                    } else {
                        vec![(0, 0.5), (1, 0.5)]
                    }
                })
                .collect();
            let a0 = Mat4::from_translation(Vec3::new(dist, offset, factor))
                * rotation(factor, offset, dist);
            let a1 = Mat4::from_translation(Vec3::new(-offset, dist, -factor))
                * rotation(-offset, factor, dist * 2.0);
            let b0 = Mat4::from_translation(Vec3::new(factor, -dist, offset))
                * rotation(offset, -factor, dist);
            let b1 = Mat4::from_translation(Vec3::new(dist, offset, -factor))
                * rotation(factor, dist, offset);
            let poses = vec![vec![a0, a1], vec![b0, b1]];
            let levels = 1 + (iterations % 2);
            let axes = if corrective {
                [true; 3]
            } else {
                [(mode & 1) == 0, (mode & 2) == 0, true]
            };
            let stack = [
                Modifier::Armature {
                    rig_to_mesh: vec![],
                    weights,
                    poses,
                    preserve_volume: corrective,
                },
                Modifier::Subsurf {
                    levels,
                    keep_corners: mode == 2,
                    limit: dist > 0.0,
                },
                Modifier::Displace {
                    axis: if mode % 2 == 0 {
                        Some([0.3, -0.2, 0.1])
                    } else {
                        None
                    },
                    distance: dist,
                },
                Modifier::Shrinkwrap {
                    triangles: shrink_plane(),
                    offset,
                },
                Modifier::Smooth {
                    factor,
                    iterations,
                    axes,
                    corrective,
                    only_smooth: corrective,
                },
                Modifier::WeightedNormal {
                    weight,
                    threshold,
                    mode: mode as u32,
                },
            ];
            let (expected_vertices, expected_faces) = cube_topology(levels);
            let Some(first) = gpu_eval(&geometry, &stack, 2) else {
                return;
            };
            let Some(second) = gpu_eval(&geometry, &stack, 2) else {
                return;
            };
            check_layout(&first, 2, expected_vertices);
            check_layout(&second, 2, expected_vertices);
            prop_assert_eq!(first.faces.len(), expected_faces);
            prop_assert_eq!(&first.faces, &second.faces);
            prop_assert_eq!(&first.adapter, &second.adapter);
            for (a, b) in first.positions.iter().zip(&second.positions) {
                for axis in 0..3 {
                    prop_assert_eq!(
                        a[axis].to_bits(),
                        b[axis].to_bits(),
                        "position not bit-identical between runs"
                    );
                }
            }
            for (a, b) in first.normals.iter().zip(&second.normals) {
                for axis in 0..3 {
                    prop_assert_eq!(
                        a[axis].to_bits(),
                        b[axis].to_bits(),
                        "normal not bit-identical between runs"
                    );
                }
            }
        },
    )
    .property_id("P-EVAL-GPU-6")
    .title("A full multi-frame modifier stack is bit-identical across repeated evaluations")
    .seed(0xE7A1_0006)
    .runs(100)
    .check();
}

#[test]
fn p_eval_vram_budget() {
    property(
        r#gen::tuple((
            r#gen::u64_range(0..=1023),
            r#gen::u32_range(1..=4),
            r#gen::u32_range(1..=2),
        )),
        |_cx, (tiny, frames, levels)| {
            let geometry = cube();
            let stack = [Modifier::Subsurf {
                levels,
                keep_corners: false,
                limit: false,
            }];
            match evaluate(&geometry, &stack, frames as usize, tiny) {
                Ok(_) => prop_assert!(
                    false,
                    "evaluate accepted {tiny} bytes for {frames} frames and {levels} subsurf levels"
                ),
                Err(error) if no_adapter(&error) => {
                    skip_notice();
                    return;
                }
                Err(error) => {
                    let text = format!("{error:#}").to_ascii_lowercase();
                    prop_assert!(
                        text.contains("budget")
                            || text.contains("vram")
                            || text.contains("memory")
                            || text.contains("storage"),
                        "tiny budget failed for a non-budget reason: {error:#}"
                    );
                }
            }
            match evaluate(&geometry, &stack, frames as usize, LARGE_BUDGET) {
                Ok(out) => {
                    let (vertices, faces) = cube_topology(levels);
                    check_layout(&out, frames as usize, vertices);
                    prop_assert_eq!(out.faces.len(), faces);
                    prop_assert!(out.normals.iter().all(|n| is_unit(*n)));
                }
                Err(error) if no_adapter(&error) => {
                    skip_notice();
                }
                Err(error) => panic!("roomy budget evaluation failed: {error:#}"),
            }
        },
    )
    .property_id("P-EVAL-GPU-7")
    .title("Tiny VRAM budgets fail closed while a roomy budget returns the expected topology")
    .seed(0xE7A1_0007)
    .runs(100)
    .check();
}
