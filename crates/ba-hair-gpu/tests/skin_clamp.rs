//! Generic BVH under-skin hair clamp tests: closed sphere head + thin ear fin.

use ba_hair_gpu::{
    ChildBinding, FurLayer, Groom, MeshCollider, SkinMesh, SurfaceMaps,
    clamp_strands_outside_mesh, closest_point_triangle,
};
use glam::Vec3;
use std::f32::consts::{PI, TAU};
use std::time::Instant;

fn uv_sphere(
    center: Vec3,
    radius: f32,
    rings: u32,
    sectors: u32,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    for r in 0..=rings {
        let phi = PI * r as f32 / rings as f32;
        let (sp, cp) = phi.sin_cos();
        for s in 0..=sectors {
            let theta = TAU * s as f32 / sectors as f32;
            let (st, ct) = theta.sin_cos();
            let p = center + Vec3::new(sp * ct, sp * st, cp) * radius;
            verts.push(p.to_array());
        }
    }
    let stride = sectors + 1;
    for r in 0..rings {
        for s in 0..sectors {
            let a = r * stride + s;
            let b = a + stride;
            let c = b + 1;
            let d = a + 1;
            if r != 0 {
                tris.push([a, b, d]);
            }
            if r + 1 != rings {
                tris.push([d, b, c]);
            }
        }
    }
    (verts, tris)
}

fn box_mesh(lo: Vec3, hi: Vec3) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let verts = vec![
        [lo.x, lo.y, lo.z],
        [hi.x, lo.y, lo.z],
        [hi.x, hi.y, lo.z],
        [lo.x, hi.y, lo.z],
        [lo.x, lo.y, hi.z],
        [hi.x, lo.y, hi.z],
        [hi.x, hi.y, hi.z],
        [lo.x, hi.y, hi.z],
    ];
    let tris = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    (verts, tris)
}

fn combine(
    a: (Vec<[f32; 3]>, Vec<[u32; 3]>),
    b: (Vec<[f32; 3]>, Vec<[u32; 3]>),
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let (mut va, mut ta) = a;
    let (vb, tb) = b;
    let base = va.len() as u32;
    va.extend(vb);
    ta.extend(tb.into_iter().map(|t| [t[0] + base, t[1] + base, t[2] + base]));
    (va, ta)
}

/// Independent brute-force signed distance (positive outside the closed mesh).
fn signed_distance(mesh: &MeshCollider, p: [f32; 3]) -> f32 {
    let pv = Vec3::from(p);
    let mut best = f32::INFINITY;
    let mut signed = 0.0f32;
    for &[i0, i1, i2] in &mesh.triangles {
        let a = Vec3::from(mesh.positions[i0 as usize]);
        let b = Vec3::from(mesh.positions[i1 as usize]);
        let c = Vec3::from(mesh.positions[i2 as usize]);
        let raw = (b - a).cross(c - a);
        let n2 = raw.length_squared();
        if n2 < 1e-24 {
            continue;
        }
        let fnorm = raw * n2.sqrt().recip();
        let (q, _, _, _) = closest_point_triangle(pv, a, b, c);
        let diff = pv - q;
        let dist = diff.length();
        if dist < best {
            best = dist;
            signed = if diff.dot(fnorm) < 0.0 { -dist } else { dist };
        }
    }
    signed
}

fn closest_surface_point(mesh: &MeshCollider, p: Vec3) -> Vec3 {
    let mut best_q = p;
    let mut best = f32::INFINITY;
    for &[i0, i1, i2] in &mesh.triangles {
        let a = Vec3::from(mesh.positions[i0 as usize]);
        let b = Vec3::from(mesh.positions[i1 as usize]);
        let c = Vec3::from(mesh.positions[i2 as usize]);
        let (q, _, _, _) = closest_point_triangle(p, a, b, c);
        let d2 = (q - p).length_squared();
        if d2 < best {
            best = d2;
            best_q = q;
        }
    }
    best_q
}

fn head_and_ear_mesh() -> MeshCollider {
    let head = uv_sphere(Vec3::ZERO, 0.1, 24, 32);
    // Thin closed ear-like fin just off the right side of the head.
    let ear = box_mesh(
        Vec3::new(0.1005, -0.025, -0.018),
        Vec3::new(0.1065, 0.025, 0.018),
    );
    let (verts, tris) = combine(head, ear);
    MeshCollider::new(verts, tris, false).unwrap()
}

fn build_strands(mesh: &MeshCollider) -> (Vec<u32>, Vec<[f32; 3]>, Vec<f32>) {
    const STRANDS: usize = 680;
    const SEGS: usize = 8;
    let r = 0.1f32;
    let mut offsets = Vec::with_capacity(STRANDS + 1);
    let mut positions = Vec::with_capacity(STRANDS * (SEGS + 1));
    let mut radii = Vec::with_capacity(STRANDS * (SEGS + 1));
    offsets.push(0);
    for s in 0..STRANDS {
        let kind = s % 3;
        let root;
        let mut pts = Vec::with_capacity(SEGS + 1);
        if kind == 2 {
            // Strands rooted on the outer face of the ear fin, dipping shallowly
            // into the thin fin (< half thickness) so no point can be pulled to
            // the far face.
            let z0 = ((s as f32 * 0.618_034).fract() - 0.5) * 0.020;
            let y0 = -0.008 + ((s as f32 * 0.381_966).fract() - 0.5) * 0.004;
            root = Vec3::new(0.1065, y0, z0);
            for j in 0..=SEGS {
                let u = j as f32 / SEGS as f32;
                let p = root
                    + Vec3::new(
                        -0.0012 * (PI * u).sin(),
                        0.002 * j as f32,
                        0.0006 * (TAU * u).sin(),
                    );
                pts.push(p);
            }
        } else {
            // Fibonacci-sphere roots on the scalp/head surface.
            let z = 1.0 - 2.0 * (s as f32 + 0.5) / STRANDS as f32;
            let rad = (1.0 - z * z).max(0.0).sqrt();
            let theta = TAU * s as f32 * 0.618_034;
            let mut n = Vec3::new(rad * theta.cos(), rad * theta.sin(), z).normalize();
            // Keep non-ear roots away from the right-side ear fin so radial/tangent
            // strands only test the closed head (ear strands cover the fin).
            if n.x > 0.55 {
                n = Vec3::new(-n.x, -n.y, n.z).normalize();
            }
            root = closest_surface_point(mesh, n * r);
            let alt = if n.x.abs() < 0.8 { Vec3::X } else { Vec3::Y };
            let t = n.cross(alt).normalize();
            for j in 0..=SEGS {
                let u = j as f32 / SEGS as f32;
                let p = if kind == 0 {
                    // Straight radial inward (severe clamping collapse case).
                    root - n * (0.024 * u)
                } else {
                    // Curved strand grazing along the head and sinking into it.
                    root + t * (0.035 * u) - n * (0.012 * (PI * u).sin())
                };
                pts.push(p);
            }
        }
        for &p in &pts {
            positions.push(p.to_array());
            radii.push(40e-6);
        }
        offsets.push(positions.len() as u32);
    }
    (offsets, positions, radii)
}

#[test]
fn clamp_680_strands_outside_head_and_ear_fin() {
    let mesh = head_and_ear_mesh();
    let (offsets, mut positions, radii) = build_strands(&mesh);
    let strands = offsets.len() - 1;
    assert_eq!(strands, 680);
    let original = positions.clone();

    let before_under = positions
        .iter()
        .filter(|&&p| signed_distance(&mesh, p) < -1e-7)
        .count();
    assert!(
        before_under > 680,
        "test setup must have many under-skin points, got {before_under}"
    );

    let clearance = 2e-4;
    let max_depth = 0.03;
    let lifted = clamp_strands_outside_mesh(
        &offsets,
        &mut positions,
        &radii,
        &mesh,
        clearance,
        max_depth,
        true,
        true,
    );
    assert!(lifted > 0, "expected points to be lifted");

    // 0 under-skin points remain.
    let after_under = positions
        .iter()
        .filter(|&&p| signed_distance(&mesh, p) < -1e-7)
        .count();
    assert_eq!(after_under, 0, "{after_under} points still under skin");

    // Roots are unchanged when keep_roots is true.
    for (s, &root) in offsets.iter().enumerate().take(strands) {
        let root_idx = root as usize;
        assert_eq!(
            positions[root_idx], original[root_idx],
            "root of strand {s} moved"
        );
    }

    // Segment lengths are preserved root->tip.
    let mut worst_rel = 0.0f32;
    for pair in offsets.windows(2) {
        let a = pair[0] as usize;
        let b = pair[1] as usize;
        for i in a..b - 1 {
            let l0 = Vec3::from(original[i + 1]).distance(Vec3::from(original[i]));
            let l1 = Vec3::from(positions[i + 1]).distance(Vec3::from(positions[i]));
            let rel = (l1 - l0).abs() / l0.max(1e-9);
            worst_rel = worst_rel.max(rel);
        }
    }
    assert!(
        worst_rel < 2e-3,
        "segment length drift too large: {worst_rel:.6}"
    );
}

/// Large full-body-style collider (tens of thousands of far triangles) must not
/// change scalp clamping and must stay fast (regression guard for collider size
/// blowups when hair only touches the head/neck region).
#[test]
fn large_collider_scalp_clamp_matches_head_only_and_is_fast() {
    let head = head_and_ear_mesh();
    let (mut verts, mut tris) = {
        let sphere = uv_sphere(Vec3::ZERO, 0.1, 24, 32);
        let ear = box_mesh(
            Vec3::new(0.1005, -0.025, -0.018),
            Vec3::new(0.1065, 0.025, 0.018),
        );
        combine(sphere, ear)
    };
    let body = uv_sphere(Vec3::new(0.0, 0.0, -0.55), 0.22, 110, 160);
    assert!(body.1.len() > 30_000);
    let base = verts.len() as u32;
    verts.extend(body.0);
    tris.extend(
        body.1
            .into_iter()
            .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
    );
    let large = MeshCollider::new(verts, tris, false).unwrap();

    let (offsets, mut large_pos, radii) = build_strands(&head);
    let mut head_pos = large_pos.clone();
    let clearance = 2e-4;
    let max_depth = 0.03;

    let t0 = Instant::now();
    let large_lifted = clamp_strands_outside_mesh(
        &offsets,
        &mut large_pos,
        &radii,
        &large,
        clearance,
        max_depth,
        true,
        true,
    );
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_secs_f32() < 5.0,
        "large-collider scalp clamp took {elapsed:?}"
    );
    let head_lifted = clamp_strands_outside_mesh(
        &offsets,
        &mut head_pos,
        &radii,
        &head,
        clearance,
        max_depth,
        true,
        true,
    );
    assert_eq!(large_lifted, head_lifted);
    let mut worst = 0.0f32;
    for (a, b) in large_pos.iter().zip(&head_pos) {
        let d = Vec3::from(*a).distance(Vec3::from(*b));
        worst = worst.max(d);
    }
    assert!(worst < 1e-6, "far collider changed scalp clamp by {worst}");
}

#[test]
fn clamp_respects_max_depth_and_never_pulls_through_thin_fin() {
    // Closed thin fin, thickness 8 mm along X.
    let fin = box_mesh(
        Vec3::new(-0.004, -0.02, -0.02),
        Vec3::new(0.004, 0.02, 0.02),
    );
    let mesh = MeshCollider::new(fin.0, fin.1, false).unwrap();
    let offsets = vec![0u32, 5];
    let original = vec![
        [-0.005, 0.0, 0.0],  // outside left
        [-0.0035, 0.0, 0.0], // just inside left half
        [0.0, 0.0, 0.0],     // deep centre (> max_depth) -> untouched
        [0.0035, 0.0, 0.0],  // just inside right half
        [0.005, 0.0, 0.0],   // outside right
    ];
    let mut positions = original.clone();
    let radii = vec![40e-6; 5];
    let clearance = 1e-4;
    let max_depth = 0.0015; // smaller than half-thickness 0.004
    let lifted = clamp_strands_outside_mesh(
        &offsets,
        &mut positions,
        &radii,
        &mesh,
        clearance,
        max_depth,
        false,
        false,
    );
    assert_eq!(lifted, 2, "only the two shallow interior points lift");
    assert_eq!(positions[0], original[0], "left outside point moved");
    assert!(
        positions[1][0] < -0.004,
        "left interior point must exit left, got {:?}",
        positions[1]
    );
    assert_eq!(
        positions[2], original[2],
        "deep point beyond max_depth must not be pulled through"
    );
    assert!(
        positions[3][0] > 0.004,
        "right interior point must exit right, got {:?}",
        positions[3]
    );
    assert_eq!(positions[4], original[4], "right outside point moved");
}

#[test]
fn interpolated_children_clamp_outside_skin() {
    let (verts, tris) = uv_sphere(Vec3::ZERO, 0.1, 16, 24);
    let skin = SkinMesh::new(verts.clone(), tris.clone()).unwrap();
    let mesh = MeshCollider::new(verts, tris, false).unwrap();
    // One guide starting at the north pole and driving straight down through the head.
    let guide_root = Vec3::new(0.0, 0.0, 0.1);
    let guide_points: Vec<[f32; 3]> = (0..=8)
        .map(|i| {
            (guide_root - Vec3::Z * (0.05 * i as f32 / 8.0)).to_array()
        })
        .collect();
    let groom = Groom::new(vec![0, 9], guide_points.clone(), vec![40e-6; 9]).unwrap();
    let mut layer = FurLayer::hair(96);
    layer.segments = 6;
    layer.length_scale = 1.0;
    layer.length_jitter = 0.0;
    layer.clump = 0.0;
    layer.frizz = 0.0;
    layer.kink_amplitude = 0.0;
    layer.curl_amplitude = 0.0;
    let maps = SurfaceMaps::default();
    let binding = ChildBinding::build(&groom, &guide_points, &skin, &maps, &[layer]).unwrap();
    let mut curves = binding.eval_cpu(&guide_points).unwrap();
    let before = curves
        .points
        .iter()
        .filter(|&&p| signed_distance(&mesh, p) < -1e-7)
        .count();
    assert!(before > 0, "test setup should put children under skin");
    let lifted = curves.clamp_outside_skin(&skin, 2e-4, 0.03).unwrap();
    assert!(lifted > 0);
    let after = curves
        .points
        .iter()
        .filter(|&&p| signed_distance(&mesh, p) < -1e-7)
        .count();
    assert_eq!(after, 0, "{after} child points remain under skin");
}
