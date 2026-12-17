//! P-REMESH-GPU: properties of the GPU voxel remesher, CSG boolean and QEM simplifier.
//!
//! Hardware properties share the process-wide `ba-fluid-gpu` `GpuContext` device and
//! skip cleanly when no wgpu adapter exists (the Baku GPU opt-in convention). The QEM
//! simplifier is CPU-facing in the crate API, so its properties still run without an adapter.
//!
//! Covers:
//! - **P-REMESH-GPU-1**: remeshing closed box and sphere inputs in both modes yields a finite,
//!   valid, outward-wound closed 2-manifold.
//! - **P-REMESH-GPU-2**: remeshing preserves enclosed volume within voxel-scaled error.
//! - **P-REMESH-GPU-3**: the symmetric Chamfer distance and maximum deviation between input
//!   and remeshed surface stay within voxel-scaled bounds.
//! - **P-REMESH-GPU-4**: boolean union, difference and intersection match analytic box volumes;
//!   union and intersection commute, inclusion-exclusion holds, and smooth variants stay within
//!   their sharp counterparts' monotone volume bounds.
//! - **P-REMESH-GPU-5**: geometrically empty boolean results return `Ok` with an empty mesh.
//! - **P-REMESH-GPU-6**: over-budget settings are rejected by remesh and boolean while the
//!   default budget with ample headroom succeeds.
//! - **P-REMESH-GPU-7**: QEM decimation reaches the triangle budget while keeping closedness,
//!   corner UVs and every UV seam edge.
//! - **P-REMESH-GPU-8**: QEM decimation with boundary preservation keeps the open mesh's
//!   boundary edge set and reaches its triangle budget.
//! - **P-REMESH-GPU-9**: repeated remesh, boolean and decimate calls are bit-identical.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use ba_fluid_gpu::gpu_context::{GpuContext, gpu_available};
use ba_remesh_gpu::{Decimate, Mesh, Mode, Op, Settings, boolean, check_closed, decimate, remesh};
use glam::DVec3;
use tear_pbt::prelude::*;

fn gpu() -> Option<Arc<GpuContext>> {
    static GPU: OnceLock<Option<Arc<GpuContext>>> = OnceLock::new();
    GPU.get_or_init(|| {
        if gpu_available() {
            Some(GpuContext::acquire().expect("hardware adapter initialization failed"))
        } else {
            None
        }
    })
    .clone()
}

fn mode_from(tag: u8) -> Mode {
    if tag.is_multiple_of(2) {
        Mode::DualContour
    } else {
        Mode::SurfaceNets
    }
}

fn op_from(tag: u8) -> Op {
    match tag % 5 {
        0 => Op::Union,
        1 => Op::Difference,
        2 => Op::Intersect,
        3 => Op::SmoothUnion,
        _ => Op::SmoothDifference,
    }
}

fn base_settings(voxel_size: f32, mode: Mode) -> Settings {
    Settings {
        voxel_size,
        mode,
        ..Default::default()
    }
}

fn dpos(p: [f32; 3]) -> DVec3 {
    DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)
}

fn signed_volume(mesh: &Mesh) -> f64 {
    mesh.triangles
        .iter()
        .map(|&[i, j, k]| {
            let a = dpos(mesh.positions[i as usize]);
            let b = dpos(mesh.positions[j as usize]);
            let c = dpos(mesh.positions[k as usize]);
            a.dot(b.cross(c)) / 6.0
        })
        .sum()
}

fn surface_area(mesh: &Mesh) -> f64 {
    mesh.triangles
        .iter()
        .map(|&[i, j, k]| {
            let a = dpos(mesh.positions[i as usize]);
            let b = dpos(mesh.positions[j as usize]);
            let c = dpos(mesh.positions[k as usize]);
            0.5 * (b - a).cross(c - a).length()
        })
        .sum()
}

fn oriented(positions: Vec<[f32; 3]>, triangles: Vec<[u32; 3]>) -> Mesh {
    let mut mesh = Mesh {
        positions,
        triangles,
        ..Mesh::default()
    };
    if signed_volume(&mesh) < 0.0 {
        for triangle in &mut mesh.triangles {
            triangle.swap(1, 2);
        }
    }
    mesh
}

fn box_mesh(center: [f64; 3], half: [f64; 3]) -> Mesh {
    let signs = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let positions = signs
        .iter()
        .map(|s| {
            [
                (center[0] + s[0] * half[0]) as f32,
                (center[1] + s[1] * half[1]) as f32,
                (center[2] + s[2] * half[2]) as f32,
            ]
        })
        .collect();
    let triangles = vec![
        [4, 5, 6],
        [4, 6, 7],
        [1, 0, 3],
        [1, 3, 2],
        [5, 1, 2],
        [5, 2, 6],
        [0, 4, 7],
        [0, 7, 3],
        [7, 6, 2],
        [7, 2, 3],
        [0, 1, 5],
        [0, 5, 4],
    ];
    oriented(positions, triangles)
}

fn midpoint(
    u: u32,
    v: u32,
    vertices: &mut Vec<DVec3>,
    cache: &mut HashMap<(u32, u32), u32>,
) -> u32 {
    let key = if u < v { (u, v) } else { (v, u) };
    if let Some(&id) = cache.get(&key) {
        return id;
    }
    let p = ((vertices[u as usize] + vertices[v as usize]) * 0.5).normalize();
    let id = vertices.len() as u32;
    vertices.push(p);
    cache.insert(key, id);
    id
}

fn sphere_mesh(center: [f64; 3], radius: f64) -> Mesh {
    let mut vertices = vec![
        DVec3::X,
        DVec3::NEG_X,
        DVec3::Y,
        DVec3::NEG_Y,
        DVec3::Z,
        DVec3::NEG_Z,
    ];
    let base: [[u32; 3]; 8] = [
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];
    let mut cache = HashMap::new();
    let mut triangles = Vec::with_capacity(32);
    for [a, b, c] in base {
        let ab = midpoint(a, b, &mut vertices, &mut cache);
        let bc = midpoint(b, c, &mut vertices, &mut cache);
        let ca = midpoint(c, a, &mut vertices, &mut cache);
        triangles.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
    }
    let positions = vertices
        .iter()
        .map(|v| {
            let p = *v * radius + DVec3::from_array(center);
            [p.x as f32, p.y as f32, p.z as f32]
        })
        .collect();
    oriented(positions, triangles)
}

fn shape_mesh(kind: u8, size: f64) -> Mesh {
    if kind.is_multiple_of(2) {
        box_mesh([0.0; 3], [size, size * 0.8, size * 0.65])
    } else {
        sphere_mesh([0.0; 3], size)
    }
}

fn grid_mesh(n: usize, size: f64) -> Mesh {
    let mut positions = Vec::with_capacity((n + 1) * (n + 1));
    for j in 0..=n {
        for i in 0..=n {
            let x = (i as f64 / n as f64 - 0.5) * size;
            let y = (j as f64 / n as f64 - 0.5) * size;
            positions.push([x as f32, y as f32, 0.0]);
        }
    }
    let index = |i: usize, j: usize| -> u32 { (j * (n + 1) + i) as u32 };
    let mut triangles = Vec::with_capacity(2 * n * n);
    for j in 0..n {
        for i in 0..n {
            let a = index(i, j);
            let b = index(i + 1, j);
            let c = index(i + 1, j + 1);
            let d = index(i, j + 1);
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    Mesh {
        positions,
        triangles,
        ..Mesh::default()
    }
}

fn cube_lattice(face: usize, i: usize, j: usize, n: usize) -> (usize, usize, usize) {
    match face {
        0 => (i, j, n),
        1 => (i, n - j, 0),
        2 => (n, i, j),
        3 => (0, j, i),
        4 => (j, n, i),
        _ => (i, 0, j),
    }
}

/// Closed subdivided cube with one UV island per face, so every cube edge is a UV seam.
fn cube_uv_mesh(half: f64, n: usize) -> Mesh {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut lookup: HashMap<(usize, usize, usize), u32> = HashMap::new();
    let mut triangles = Vec::new();
    let mut uvs = Vec::new();
    for face in 0..6 {
        let col = (face % 3) as f64 / 3.0;
        let row = (face / 3) as f64 / 2.0;
        let cell_w = 1.0 / 3.0;
        let cell_h = 1.0 / 2.0;
        let uv = |i: usize, j: usize| -> [f32; 2] {
            let u = i as f64 / n as f64;
            let v = j as f64 / n as f64;
            [
                (col + (0.08 + 0.84 * u) * cell_w) as f32,
                (row + (0.08 + 0.84 * v) * cell_h) as f32,
            ]
        };
        let mut vertex = |i: usize, j: usize| -> u32 {
            let key = cube_lattice(face, i, j, n);
            if let Some(&id) = lookup.get(&key) {
                return id;
            }
            let id = positions.len() as u32;
            let p = [
                ((key.0 as f64 / n as f64) * 2.0 - 1.0) * half,
                ((key.1 as f64 / n as f64) * 2.0 - 1.0) * half,
                ((key.2 as f64 / n as f64) * 2.0 - 1.0) * half,
            ];
            positions.push([p[0] as f32, p[1] as f32, p[2] as f32]);
            lookup.insert(key, id);
            id
        };
        for j in 0..n {
            for i in 0..n {
                let a = vertex(i, j);
                let b = vertex(i + 1, j);
                let c = vertex(i + 1, j + 1);
                let d = vertex(i, j + 1);
                triangles.push([a, b, c]);
                uvs.push([uv(i, j), uv(i + 1, j), uv(i + 1, j + 1)]);
                triangles.push([a, c, d]);
                uvs.push([uv(i, j), uv(i + 1, j + 1), uv(i, j + 1)]);
            }
        }
    }
    let mut mesh = Mesh {
        positions,
        triangles,
        uvs,
        ..Mesh::default()
    };
    if signed_volume(&mesh) < 0.0 {
        for triangle in &mut mesh.triangles {
            triangle.swap(1, 2);
        }
        for uv in &mut mesh.uvs {
            uv.swap(1, 2);
        }
    }
    mesh
}

fn assert_nonempty_mesh_ok(mesh: &Mesh, label: &str) {
    mesh.validate()
        .unwrap_or_else(|error| panic!("{label}: validate failed: {error:#}"));
    check_closed(mesh).unwrap_or_else(|error| panic!("{label}: check_closed failed: {error:#}"));
    let mut edges: HashMap<(u32, u32), (u32, i32)> = HashMap::new();
    for &[a, b, c] in &mesh.triangles {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            let entry = edges.entry(key).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += if u < v { 1 } else { -1 };
        }
    }
    for (edge, (count, balance)) in edges {
        assert!(
            count == 2 && balance == 0,
            "{label}: non-manifold edge {edge:?} with {count} incident triangles and orientation balance {balance}"
        );
    }
}

fn result_volume(mesh: &Mesh, label: &str) -> f64 {
    if mesh.triangles.is_empty() {
        assert!(
            mesh.positions.is_empty(),
            "{label}: empty boolean result carries {} unused vertices",
            mesh.positions.len()
        );
        return 0.0;
    }
    assert_nonempty_mesh_ok(mesh, label);
    let volume = signed_volume(mesh);
    assert!(
        volume > 0.0,
        "{label}: non-empty closed result has non-positive volume {volume}"
    );
    volume
}

fn assert_empty_boolean(mesh: &Mesh, label: &str) {
    assert!(
        mesh.triangles.is_empty(),
        "{label}: expected an empty result, got {} triangles",
        mesh.triangles.len()
    );
    assert!(
        mesh.positions.is_empty(),
        "{label}: empty result carries {} unused vertices",
        mesh.positions.len()
    );
}

fn point_tri_distance(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length();
    }
    let denom = va + vb + vc;
    if denom.abs() < 1e-30 {
        return ap.length().min(bp.length()).min(cp.length());
    }
    let v = vb / denom;
    let w = vc / denom;
    (p - (a + ab * v + ac * w)).length()
}

fn surface_samples(mesh: &Mesh) -> Vec<DVec3> {
    let mut out: Vec<DVec3> = mesh.positions.iter().map(|&p| dpos(p)).collect();
    for &[i, j, k] in &mesh.triangles {
        let a = dpos(mesh.positions[i as usize]);
        let b = dpos(mesh.positions[j as usize]);
        let c = dpos(mesh.positions[k as usize]);
        out.push((a + b + c) / 3.0);
        out.push((a + b) * 0.5);
        out.push((b + c) * 0.5);
        out.push((c + a) * 0.5);
    }
    out
}

fn directed_distance(samples: &[DVec3], target: &Mesh) -> (f64, f64) {
    let mut sum = 0.0;
    let mut max = 0.0f64;
    for &p in samples {
        let mut best = f64::INFINITY;
        for &[i, j, k] in &target.triangles {
            let a = dpos(target.positions[i as usize]);
            let b = dpos(target.positions[j as usize]);
            let c = dpos(target.positions[k as usize]);
            let d = point_tri_distance(p, a, b, c);
            if d < best {
                best = d;
            }
        }
        sum += best;
        max = max.max(best);
    }
    let mean = if samples.is_empty() {
        f64::INFINITY
    } else {
        sum / samples.len() as f64
    };
    (mean, max)
}

fn chamfer_stats(a: &Mesh, b: &Mesh) -> (f64, f64) {
    let sa = surface_samples(a);
    let sb = surface_samples(b);
    let (ma, xa) = directed_distance(&sa, b);
    let (mb, xb) = directed_distance(&sb, a);
    (0.5 * (ma + mb), xa.max(xb))
}

type PosEdge = ([u32; 3], [u32; 3]);

fn pos_key(p: [f32; 3]) -> [u32; 3] {
    p.map(|v| {
        let v = if v == 0.0 { 0.0f32 } else { v };
        v.to_bits()
    })
}

fn pos_edge(a: [f32; 3], b: [f32; 3]) -> PosEdge {
    let ka = pos_key(a);
    let kb = pos_key(b);
    if ka <= kb { (ka, kb) } else { (kb, ka) }
}

fn uv_diff(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).abs().max((a[1] - b[1]).abs())
}

fn uv_seam_edges(mesh: &Mesh) -> HashSet<PosEdge> {
    type UVPair = ([f32; 2], [f32; 2]);
    let mut incident: HashMap<(u32, u32), Vec<UVPair>> = HashMap::new();
    for (ti, &tri) in mesh.triangles.iter().enumerate() {
        let uv = if mesh.uvs.len() == mesh.triangles.len() {
            mesh.uvs[ti]
        } else {
            [[0.0f32; 2]; 3]
        };
        for (i, j, ci, cj) in [
            (tri[0], tri[1], 0usize, 1usize),
            (tri[1], tri[2], 1, 2),
            (tri[2], tri[0], 2, 0),
        ] {
            let key = if i < j { (i, j) } else { (j, i) };
            let pair = if i < j {
                (uv[ci], uv[cj])
            } else {
                (uv[cj], uv[ci])
            };
            incident.entry(key).or_default().push(pair);
        }
    }
    let mut out = HashSet::new();
    for ((i, j), pairs) in incident {
        let seam = if pairs.len() != 2 {
            true
        } else {
            uv_diff(pairs[0].0, pairs[1].0) > 1e-5 || uv_diff(pairs[0].1, pairs[1].1) > 1e-5
        };
        if seam {
            out.insert(pos_edge(
                mesh.positions[i as usize],
                mesh.positions[j as usize],
            ));
        }
    }
    out
}

fn boundary_edges(mesh: &Mesh) -> HashSet<PosEdge> {
    let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
    for tri in &mesh.triangles {
        let [a, b, c] = *tri;
        for (i, j) in [(a, b), (b, c), (c, a)] {
            let key = if i < j { (i, j) } else { (j, i) };
            *counts.entry(key).or_default() += 1;
        }
    }
    counts
        .into_iter()
        .filter(|&(_, count)| count == 1)
        .map(|((i, j), _)| pos_edge(mesh.positions[i as usize], mesh.positions[j as usize]))
        .collect()
}

fn mesh_bits_equal(a: &Mesh, b: &Mesh) -> bool {
    a.triangles == b.triangles
        && a.materials == b.materials
        && a.positions.len() == b.positions.len()
        && a.uvs.len() == b.uvs.len()
        && a.positions
            .iter()
            .zip(&b.positions)
            .all(|(x, y)| x.iter().zip(y).all(|(u, v)| u.to_bits() == v.to_bits()))
        && a.uvs.iter().zip(&b.uvs).all(|(x, y)| {
            x.iter()
                .zip(y)
                .all(|(u, v)| u.iter().zip(v).all(|(p, q)| p.to_bits() == q.to_bits()))
        })
}

#[test]
fn p_remesh_manifold() {
    let Some(gpu) = gpu() else {
        eprintln!("[P-REMESH-GPU-1] no wgpu adapter; skipping the real-GPU property");
        return;
    };
    property(
        r#gen::tuple((
            r#gen::u8_range(0..=1),
            r#gen::u8_range(0..=1),
            r#gen::f64_range(0.08..=0.12),
            r#gen::f64_range(0.55..=0.65),
        )),
        |_cx, (kind, mode_tag, voxel, size)| {
            let input = shape_mesh(kind, size);
            let settings = base_settings(voxel as f32, mode_from(mode_tag));
            let out =
                remesh(&gpu.device, &gpu.queue, &input, settings).expect("remesh must succeed");
            assert_nonempty_mesh_ok(&out, "remesh");
        },
    )
    .property_id("P-REMESH-GPU-1")
    .title("Remeshed closed boxes and spheres are finite closed manifolds in both modes")
    .seed(0xBA4E_0001)
    .runs(12)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[test]
fn p_remesh_volume() {
    let Some(gpu) = gpu() else {
        eprintln!("[P-REMESH-GPU-2] no wgpu adapter; skipping the real-GPU property");
        return;
    };
    property(
        r#gen::tuple((
            r#gen::u8_range(0..=1),
            r#gen::u8_range(0..=1),
            r#gen::f64_range(0.024..=0.032),
            r#gen::f64_range(0.55..=0.65),
        )),
        |_cx, (kind, mode_tag, voxel, size)| {
            let input = shape_mesh(kind, size);
            let input_volume = signed_volume(&input);
            let area = surface_area(&input);
            prop_assert!(input_volume > 0.0 && area > 0.0);
            let settings = base_settings(voxel as f32, mode_from(mode_tag));
            let out =
                remesh(&gpu.device, &gpu.queue, &input, settings).expect("remesh must succeed");
            let volume = result_volume(&out, "remesh volume");
            let tolerance = 0.02 * input_volume.abs();
            prop_assert!(
                (volume - input_volume).abs() <= tolerance,
                "remeshed volume {volume} differs from {input_volume} by more than {tolerance}"
            );
        },
    )
    .property_id("P-REMESH-GPU-2")
    .title("Remeshing preserves enclosed volume within voxel-scaled error")
    .seed(0xBA4E_0002)
    .runs(12)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[test]
fn p_remesh_chamfer() {
    let Some(gpu) = gpu() else {
        eprintln!("[P-REMESH-GPU-3] no wgpu adapter; skipping the real-GPU property");
        return;
    };
    property(
        r#gen::tuple((
            r#gen::u8_range(0..=1),
            r#gen::u8_range(0..=1),
            r#gen::f64_range(0.08..=0.12),
            r#gen::f64_range(0.55..=0.65),
        )),
        |_cx, (kind, mode_tag, voxel, size)| {
            let input = shape_mesh(kind, size);
            let settings = base_settings(voxel as f32, mode_from(mode_tag));
            let out =
                remesh(&gpu.device, &gpu.queue, &input, settings).expect("remesh must succeed");
            result_volume(&out, "remesh chamfer");
            let (mean, max) = chamfer_stats(&input, &out);
            prop_assert!(
                mean.is_finite() && max.is_finite(),
                "non-finite Chamfer: {mean}, {max}"
            );
            prop_assert!(
                max < voxel,
                "maximum surface deviation {max} exceeds one voxel of {voxel}"
            );
            prop_assert!(
                mean < 0.5 * voxel,
                "mean Chamfer {mean} exceeds 0.5 voxels of {voxel}"
            );
        },
    )
    .property_id("P-REMESH-GPU-3")
    .title("Input-to-remesh and remesh-to-input Chamfer stay within voxel-scaled bounds")
    .seed(0xBA4E_0003)
    .runs(12)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[test]
fn p_remesh_csg_algebra() {
    let Some(gpu) = gpu() else {
        eprintln!("[P-REMESH-GPU-4] no wgpu adapter; skipping the real-GPU property");
        return;
    };
    property(
        r#gen::tuple((
            r#gen::f64_range(-0.55..=0.55),
            r#gen::f64_range(-0.55..=0.55),
            r#gen::f64_range(-0.55..=0.55),
            r#gen::f64_range(0.024..=0.031),
            r#gen::u8_range(0..=1),
            r#gen::f64_range(0.10..=0.20),
        )),
        |_cx, (dx, dy, dz, voxel, mode_tag, radius)| {
            let a = box_mesh([0.0; 3], [0.5, 0.5, 0.5]);
            let b = box_mesh([dx, dy, dz], [0.35, 0.35, 0.35]);
            let va = 1.0;
            let vb = 0.7f64.powi(3);
            let axis_overlap = |d: f64| (0.85 - d.abs()).clamp(0.0, 0.7);
            let vi = axis_overlap(dx) * axis_overlap(dy) * axis_overlap(dz);
            let v_union = va + vb - vi;
            let v_intersect = vi;
            let v_difference = va - vi;
            let mode = mode_from(mode_tag);
            let base = base_settings(voxel as f32, mode);
            let mut smooth = base;
            smooth.smooth_radius = radius as f32;
            let tol = |expected: f64| {
                0.07 * expected
                    + 0.7 * voxel * expected.max(0.01).powf(2.0 / 3.0)
                    + 0.002
            };
            let run = |op: Op, swap: bool, settings: Settings| -> f64 {
                let (left, right) = if swap { (&b, &a) } else { (&a, &b) };
                let out = boolean(&gpu.device, &gpu.queue, left, right, op, settings)
                    .expect("boolean must succeed");
                result_volume(&out, "boolean")
            };
            let union = run(Op::Union, false, base);
            let union_swapped = run(Op::Union, true, base);
            let intersect = run(Op::Intersect, false, base);
            let intersect_swapped = run(Op::Intersect, true, base);
            let difference = run(Op::Difference, false, base);
            let smooth_union = run(Op::SmoothUnion, false, smooth);
            let smooth_difference = run(Op::SmoothDifference, false, smooth);
            prop_assert!(
                (union - v_union).abs() <= tol(v_union),
                "union volume {union} vs analytic {v_union}"
            );
            prop_assert!(
                (intersect - v_intersect).abs() <= tol(v_intersect),
                "intersection volume {intersect} vs analytic {v_intersect}"
            );
            prop_assert!(
                (difference - v_difference).abs() <= tol(v_difference),
                "difference volume {difference} vs analytic {v_difference}"
            );
            prop_assert!(
                (union - union_swapped).abs() < 0.001 * v_union,
                "union is not commutative in volume: {union} vs {union_swapped}"
            );
            prop_assert!(
                (intersect - intersect_swapped).abs() < 0.001 * v_intersect,
                "intersection is not commutative in volume: {intersect} vs {intersect_swapped}"
            );
            let identity = union + intersect - (va + vb);
            prop_assert!(
                identity.abs() < 0.02 * (va + vb),
                "inclusion-exclusion residual {identity} for union {union} and intersection {intersect}"
            );
            prop_assert!(
                smooth_union >= v_union - tol(v_union),
                "smooth union {smooth_union} shrank below sharp union {v_union}"
            );
            prop_assert!(
                smooth_union <= 1.5 * (va + vb) + tol(va + vb),
                "smooth union {smooth_union} expanded implausibly beyond both operands"
            );
            prop_assert!(
                smooth_difference <= v_difference + tol(v_difference),
                "smooth difference {smooth_difference} exceeded sharp difference {v_difference}"
            );
            prop_assert!(smooth_difference >= 0.0);
        },
    )
    .property_id("P-REMESH-GPU-4")
    .title("Boolean volumes match analytic box CSG and union/intersection commute with smooth bounds")
    .seed(0xBA4E_0004)
    .runs(8)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[test]
fn p_remesh_empty_boolean() {
    let Some(gpu) = gpu() else {
        eprintln!("[P-REMESH-GPU-5] no wgpu adapter; skipping the real-GPU property");
        return;
    };
    property(
        r#gen::tuple((r#gen::f64_range(0.08..=0.12), r#gen::u8_range(0..=1))),
        |_cx, (voxel, mode_tag)| {
            let settings = base_settings(voxel as f32, mode_from(mode_tag));
            let a = box_mesh([0.0; 3], [0.5, 0.5, 0.5]);
            let containing = box_mesh([0.0; 3], [0.8, 0.8, 0.8]);
            let far = box_mesh([2.0, 0.0, 0.0], [0.4, 0.4, 0.4]);
            let self_difference = boolean(
                &gpu.device,
                &gpu.queue,
                &a,
                &a,
                Op::Difference,
                settings,
            )
            .expect("difference with self must return an empty mesh, not an error");
            assert_empty_boolean(&self_difference, "difference self");
            let contained = boolean(
                &gpu.device,
                &gpu.queue,
                &a,
                &containing,
                Op::Difference,
                settings,
            )
            .expect("difference by a containing solid must return an empty mesh, not an error");
            assert_empty_boolean(&contained, "difference contained");
            let disjoint = boolean(
                &gpu.device,
                &gpu.queue,
                &a,
                &far,
                Op::Intersect,
                settings,
            )
            .expect("disjoint intersection must return an empty mesh, not an error");
            assert_empty_boolean(&disjoint, "intersect disjoint");
        },
    )
    .property_id("P-REMESH-GPU-5")
    .title("Empty boolean results are Ok empty meshes for self/contained differences and disjoint intersection")
    .seed(0xBA4E_0005)
    .runs(3)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[test]
fn p_remesh_budget() {
    let Some(gpu) = gpu() else {
        eprintln!("[P-REMESH-GPU-6] no wgpu adapter; skipping the real-GPU property");
        return;
    };
    property(
        r#gen::tuple((r#gen::u64_range(0..=63), r#gen::u8_range(0..=1))),
        |_cx, (budget, mode_tag)| {
            let mode = mode_from(mode_tag);
            let a = box_mesh([0.0; 3], [0.5, 0.5, 0.5]);
            let b = box_mesh([0.2, 0.0, 0.0], [0.4, 0.4, 0.4]);
            let mut over = base_settings(0.15, mode);
            over.budget_bytes = budget;
            prop_assert!(
                remesh(&gpu.device, &gpu.queue, &a, over).is_err(),
                "remesh accepted an over-budget setting of {budget} bytes"
            );
            prop_assert!(
                boolean(&gpu.device, &gpu.queue, &a, &b, Op::Union, over).is_err(),
                "boolean accepted an over-budget setting of {budget} bytes"
            );
            let roomy = base_settings(0.15, mode);
            let remeshed = remesh(&gpu.device, &gpu.queue, &a, roomy)
                .expect("remesh must accept a setting with ample default budget");
            prop_assert!(result_volume(&remeshed, "remesh budget headroom") > 0.0);
            let combined = boolean(&gpu.device, &gpu.queue, &a, &b, Op::Union, roomy)
                .expect("boolean must accept a setting with ample default budget");
            prop_assert!(result_volume(&combined, "boolean budget headroom") > 0.0);
        },
    )
    .property_id("P-REMESH-GPU-6")
    .title("Tiny budgets are rejected by remesh/boolean and ample default budget succeeds")
    .seed(0xBA4E_0006)
    .runs(3)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[test]
fn p_remesh_qem_target_and_seams() {
    property(
        r#gen::tuple((r#gen::u8_range(3..=4), r#gen::f64_range(0.75..=0.90))),
        |_cx, (n, ratio)| {
            let input = cube_uv_mesh(0.5, n as usize);
            let seams = uv_seam_edges(&input);
            prop_assert_eq!(seams.len(), 12 * n as usize);
            // With a fixed boundary each allowed collapse removes exactly two faces.
            let target = 2 * ((input.triangles.len() as f64 * ratio / 2.).round() as usize);
            prop_assert!(
                decimate(
                    &input,
                    Decimate {
                        target_tris: target - 1,
                        preserve_uv_seams: true,
                        preserve_boundaries: true,
                        preserve_sharp: true
                    }
                )
                .is_err()
            );
            prop_assert!(target < input.triangles.len());
            let out = decimate(
                &input,
                Decimate {
                    target_tris: target,
                    preserve_uv_seams: true,
                    preserve_boundaries: true,
                    preserve_sharp: true,
                },
            )
            .expect("decimate must succeed");
            out.validate().expect("decimated mesh must validate");
            prop_assert!(
                !out.triangles.is_empty(),
                "decimation produced no triangles"
            );
            prop_assert!(
                out.triangles.len() == target,
                "decimated to {} triangles, expected target {target}",
                out.triangles.len()
            );
            prop_assert_eq!(
                out.uvs.len(),
                out.triangles.len(),
                "decimation with UV seams must preserve per-corner UVs"
            );
            let out_seams = uv_seam_edges(&out);
            for edge in &seams {
                prop_assert!(
                    out_seams.contains(edge),
                    "UV seam edge {edge:?} was lost by seam-preserving decimation"
                );
            }
        },
    )
    .property_id("P-REMESH-GPU-7")
    .title("QEM decimation meets target_tris while keeping UV seam edges and corner UVs")
    .seed(0xBA4E_0007)
    .runs(12)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[test]
fn p_remesh_qem_boundaries() {
    property(
        r#gen::tuple((
            r#gen::u8_range(4..=5),
            r#gen::f64_range(0.50..=0.75),
            r#gen::f64_range(0.8..=1.2),
        )),
        |_cx, (n, ratio, size)| {
            let input = grid_mesh(n as usize, size);
            let boundary = boundary_edges(&input);
            prop_assert_eq!(boundary.len(), 4 * n as usize);
            // With a fixed boundary each allowed collapse removes exactly two faces.
            let target = 2 * ((input.triangles.len() as f64 * ratio / 2.).round() as usize);
            prop_assert!(
                decimate(
                    &input,
                    Decimate {
                        target_tris: target - 1,
                        preserve_uv_seams: true,
                        preserve_boundaries: true,
                        preserve_sharp: true
                    }
                )
                .is_err()
            );
            prop_assert!(target < input.triangles.len());
            let out = decimate(
                &input,
                Decimate {
                    target_tris: target,
                    preserve_uv_seams: true,
                    preserve_boundaries: true,
                    preserve_sharp: true,
                },
            )
            .expect("decimate of an open grid must succeed");
            out.validate().expect("decimated grid must validate");
            prop_assert!(
                !out.triangles.is_empty(),
                "decimation produced no triangles"
            );
            prop_assert!(
                out.triangles.len() == target,
                "decimated to {} triangles, expected target {target}",
                out.triangles.len()
            );
            let out_boundary = boundary_edges(&out);
            prop_assert_eq!(
                out_boundary,
                boundary,
                "boundary-preserving decimation changed the open mesh boundary edge set"
            );
        },
    )
    .property_id("P-REMESH-GPU-8")
    .title("Boundary-preserving QEM meets target_tris and keeps every boundary edge")
    .seed(0xBA4E_0008)
    .runs(12)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[test]
fn p_remesh_determinism() {
    let Some(gpu) = gpu() else {
        eprintln!("[P-REMESH-GPU-9] no wgpu adapter; skipping the real-GPU property");
        return;
    };
    property(
        r#gen::tuple((
            r#gen::u8_range(0..=1),
            r#gen::u8_range(0..=1),
            r#gen::f64_range(0.08..=0.12),
            r#gen::u8_range(0..=4),
        )),
        |_cx, (kind, mode_tag, voxel, op_tag)| {
            let a = shape_mesh(kind, 0.55);
            let b = box_mesh([0.25, 0.15, -0.1], [0.35, 0.3, 0.4]);
            let settings = base_settings(voxel as f32, mode_from(mode_tag));
            let first =
                remesh(&gpu.device, &gpu.queue, &a, settings).expect("first remesh must succeed");
            let second =
                remesh(&gpu.device, &gpu.queue, &a, settings).expect("second remesh must succeed");
            prop_assert!(
                mesh_bits_equal(&first, &second),
                "repeated remesh calls diverged bitwise"
            );
            let op = op_from(op_tag);
            let first = boolean(&gpu.device, &gpu.queue, &a, &b, op, settings)
                .expect("first boolean must succeed");
            let second = boolean(&gpu.device, &gpu.queue, &a, &b, op, settings)
                .expect("second boolean must succeed");
            prop_assert!(
                mesh_bits_equal(&first, &second),
                "repeated boolean calls diverged bitwise for {op:?}"
            );
            let source = cube_uv_mesh(0.5, 3);
            let request = Decimate {
                target_tris: 2 * (source.triangles.len() * 3 / 8),
                preserve_uv_seams: true,
                preserve_boundaries: true,
                preserve_sharp: true,
            };
            let first = decimate(&source, request).expect("first decimate must succeed");
            let second = decimate(&source, request).expect("second decimate must succeed");
            prop_assert!(
                mesh_bits_equal(&first, &second),
                "repeated decimate calls diverged bitwise"
            );
        },
    )
    .property_id("P-REMESH-GPU-9")
    .title("Repeated remesh, boolean and decimate calls are bit-identical")
    .seed(0xBA4E_0009)
    .runs(3)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}
