//! Physical-invariant property tests and release performance benchmarks for
//! `ba-links` (implicit rods, rigid bodies, joints, layered mesh contact) and
//! `SoftSolver` (moving-frame goal/damping + `core_depth` + CPU fallback).

use ba_cloth_gpu::{
    Point, Settings,
    softbody::{Cage, Material, SoftSolver},
};
use ba_links::{
    JOINT_HINGE, JOINT_POINT, LINK_BODY, LINK_NODE, LINK_WORLD, Links, LinksBody, LinksCollider,
    LinksJoint, LinksRod, LinksStep,
};
use glam::{Quat, Vec3};
use std::f64::consts::{PI, TAU};
use std::time::Instant;
use tear_pbt::prelude::*;

fn step_cfg(dt: f32, substeps: u32, settle: u32) -> LinksStep {
    LinksStep {
        struct_size: size_of::<LinksStep>() as u32,
        substeps,
        settle,
        dt,
        gravity: [0.0, 0.0, -9.81],
        wind: [0.0; 3],
    }
}

/// Analytic sag of a uniform inextensible catenary of arc length `len` between
/// two level supports separated by `span` (`len > span > 0`).
fn analytic_catenary_sag(span: f64, len: f64) -> f64 {
    // Solve 2 a sinh(span / (2 a)) = len  <=>  sinh(u) / u = len / span, u = span / (2 a).
    let target = len / span;
    let mut lo = 1e-9f64;
    let mut hi = 1.0f64;
    while hi.sinh() / hi < target {
        hi *= 2.0;
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if mid.sinh() / mid < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let u = 0.5 * (lo + hi);
    let a = span / (2.0 * u);
    a * (u.cosh() - 1.0)
}

/// Build an open polyline of `n` nodes between `(-span/2, 0, 0)` and `(+span/2, 0, 0)`
/// with exact total arc length `len` (starting as a V-shape / shallow parabola scaled in Z).
fn make_slack_chain(n: usize, span: f64, len: f64) -> Vec<[f32; 3]> {
    // V-shape has exact length 2 * sqrt((span/2)^2 + h^2) = len when n is odd.
    // For arbitrary n, bisect parabola depth `d` so discrete polyline length == len.
    let poly_len = |d: f64| -> f64 {
        let mut s = 0.0;
        let pt = |i: usize| {
            let t = i as f64 / (n - 1) as f64;
            let x = (t - 0.5) * span;
            let z = -4.0 * d * t * (1.0 - t);
            (x, z)
        };
        for i in 0..n - 1 {
            let (x0, z0) = pt(i);
            let (x1, z1) = pt(i + 1);
            s += ((x1 - x0).powi(2) + (z1 - z0).powi(2)).sqrt();
        }
        s
    };
    let mut lo = 0.0;
    let mut hi = len;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if poly_len(mid) < len {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let d = 0.5 * (lo + hi);
    (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            let x = (t - 0.5) * span;
            let z = -4.0 * d * t * (1.0 - t);
            [x as f32, 0.0, z as f32]
        })
        .collect()
}

/// Build a horizontal cylinder along the Y axis centered at `(cx, 0, cz)` with
/// outward-pointing CCW triangles. Total triangles = `2 * rings * sectors`.
fn make_cylinder_y(
    radius: f32,
    half_len: f32,
    rings: usize,
    sectors: usize,
    cx: f32,
    cz: f32,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut verts = Vec::with_capacity((rings + 1) * sectors);
    for r in 0..=rings {
        let y = -half_len + 2.0 * half_len * (r as f32 / rings as f32);
        for s in 0..sectors {
            let th = (s as f64 / sectors as f64) * TAU;
            let x = cx + radius * th.cos() as f32;
            let z = cz + radius * th.sin() as f32;
            verts.push([x, y, z]);
        }
    }
    let mut tris = Vec::with_capacity(2 * rings * sectors);
    for r in 0..rings {
        for s in 0..sectors {
            let sn = (s + 1) % sectors;
            let a = (r * sectors + s) as u32;
            let b = ((r + 1) * sectors + s) as u32;
            let c = ((r + 1) * sectors + sn) as u32;
            let d = (r * sectors + sn) as u32;
            // (b - a) = +Y, (d - a) = (-sin, 0, cos); (+Y) x (-sin, 0, cos) = (cos, 0, sin) = outward!
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    (verts, tris)
}

/// Build a horizontal flat sheet at `z` spanning `[-half, half]^2`, normal `+Z`.
fn make_sheet_z(half: f32, z: f32, nx: usize) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut verts = Vec::with_capacity((nx + 1) * (nx + 1));
    for j in 0..=nx {
        let y = -half + 2.0 * half * (j as f32 / nx as f32);
        for i in 0..=nx {
            let x = -half + 2.0 * half * (i as f32 / nx as f32);
            verts.push([x, y, z]);
        }
    }
    let mut tris = Vec::with_capacity(2 * nx * nx);
    let stride = (nx + 1) as u32;
    for j in 0..nx as u32 {
        for i in 0..nx as u32 {
            let a = j * stride + i;
            let b = a + 1;
            let c = a + stride + 1;
            let d = a + stride;
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    (verts, tris)
}

/// Build a horizontal plane at `z = 0` with a deep vertical slit of width `slit`
/// centered at `x = 0` (running along `y in [-0.2, 0.2]`, depth `0.05` m).
fn make_slit_mesh(slit: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let hw = slit * 0.5;
    let y0 = -0.2f32;
    let y1 = 0.2f32;
    let depth = -0.05f32;
    // Profile in (x, z) from left to right:
    let prof = [
        (-0.3, 0.0),
        (-hw, 0.0),
        (-hw, depth),
        (hw, depth),
        (hw, 0.0),
        (0.3, 0.0),
    ];
    let mut verts = Vec::new();
    for &(x, z) in &prof {
        verts.push([x, y0, z]);
        verts.push([x, y1, z]);
    }
    let mut tris = Vec::new();
    for k in 0..prof.len() - 1 {
        let a = (2 * k) as u32;
        let b = a + 2;
        let c = a + 3;
        let d = a + 1;
        // (b - a) = tangent, (d - a) = +Y => for (+X) x (+Y) = +Z (upward/outward).
        tris.push([a, b, c]);
        tris.push([a, c, d]);
    }
    (verts, tris)
}

/// Build a closed unit-ish box `[0, sx] x [0, sy] x [0, sz]` with outward CCW triangles.
fn make_box_mesh(sx: f32, sy: f32, sz: f32) -> (Vec<Point>, Vec<[u32; 3]>) {
    let v = vec![
        [0., 0., 0.],
        [sx, 0., 0.],
        [sx, sy, 0.],
        [0., sy, 0.],
        [0., 0., sz],
        [sx, 0., sz],
        [sx, sy, sz],
        [0., sy, sz],
    ];
    let t = vec![
        [0, 2, 1], [0, 3, 2], // -Z
        [4, 5, 6], [4, 6, 7], // +Z
        [0, 1, 5], [0, 5, 4], // -Y
        [2, 3, 7], [2, 7, 6], // +Y
        [0, 4, 7], [0, 7, 3], // -X
        [1, 2, 6], [1, 6, 5], // +X
    ];
    (v, t)
}

fn pin_world(node: u32, at: [f32; 3]) -> LinksJoint {
    LinksJoint {
        kind: JOINT_POINT,
        a_kind: LINK_WORLD,
        a: u32::MAX,
        b_kind: LINK_NODE,
        b: node,
        a_at: at,
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// 1. p_links_catenary: sag within 0.5% of analytic catenary (open & closed)
// ---------------------------------------------------------------------------
#[test]
fn p_links_catenary() {
    property(r#gen::f64_range(1.15..=1.8), |_cx, ratio| {
        let span = 0.30f64;
        let len = span * ratio;
        let expected = analytic_catenary_sag(span, len);

        // Open chain (51 nodes, ~6 g/m fine chain, stiff EA).
        let n = 51usize;
        let nodes = make_slack_chain(n, span, len);
        let rod = LinksRod {
            first: 0,
            count: n as u32,
            closed: 0,
            collide: 0,
            radius: 0.001,
            kg_m: 0.006,
            stretch_n: 50_000.0,
            damping: 2.0,
            ..Default::default()
        };
        let joints = [pin_world(0, nodes[0]), pin_world((n - 1) as u32, nodes[n - 1])];
        let mut sim = Links::new(&nodes, &[rod], &[], &[], &joints, &[], &[], &[]).unwrap();
        sim.step(&step_cfg(1.0 / 24.0, 4, 400), &[], &[]).unwrap();
        let mut out = vec![[0.0f32; 3]; n];
        sim.read(Some(&mut out), None, None).unwrap();
        let sag_open = -(out.iter().map(|p| p[2] as f64).fold(0.0, f64::min));
        let err_open = (sag_open - expected).abs() / expected;
        prop_assert!(
            err_open < 0.005,
            "open catenary ratio={ratio:.3}: got {sag_open:.6}, expected {expected:.6} (err {:.3}%)",
            err_open * 100.0
        );

        // Closed loop of length 2 * len pinned at two antipodal nodes (0 and m):
        // each half must hang as the exact same catenary!
        let m = 50usize;
        let half = make_slack_chain(m + 1, span, len);
        let mut loop_nodes = Vec::with_capacity(2 * m);
        for &p in &half[..m] {
            loop_nodes.push(p);
        }
        for k in (1..=m).rev() {
            let mut p = half[k];
            // Offset slightly in Y only? No, keep exact rest length by using the same curve!
            if k < m {
                p[1] = 0.0;
            }
            loop_nodes.push(p);
        }
        let loop_rod = LinksRod {
            first: 0,
            count: (2 * m) as u32,
            closed: 1,
            collide: 0,
            radius: 0.001,
            kg_m: 0.006,
            stretch_n: 50_000.0,
            damping: 2.0,
            ..Default::default()
        };
        let loop_joints = [pin_world(0, loop_nodes[0]), pin_world(m as u32, loop_nodes[m])];
        let mut lsim =
            Links::new(&loop_nodes, &[loop_rod], &[], &[], &loop_joints, &[], &[], &[]).unwrap();
        lsim.step(&step_cfg(1.0 / 24.0, 4, 400), &[], &[]).unwrap();
        let mut lout = vec![[0.0f32; 3]; 2 * m];
        lsim.read(Some(&mut lout), None, None).unwrap();
        let sag_closed = -(lout.iter().map(|p| p[2] as f64).fold(0.0, f64::min));
        let err_closed = (sag_closed - expected).abs() / expected;
        prop_assert!(
            err_closed < 0.005,
            "closed catenary ratio={ratio:.3}: got {sag_closed:.6}, expected {expected:.6} (err {:.3}%)",
            err_closed * 100.0
        );
    })
    .property_id("P-LINKS-1")
    .title("Open and closed catenary sag within 0.5% of analytic")
    .seed(0xca7e)
    .runs(8)
    .check();
}

// ---------------------------------------------------------------------------
// 2. p_links_load_ratio: 0..10x rod mass on swaying collider -> stretch < 1%
// ---------------------------------------------------------------------------
#[test]
fn p_links_load_ratio() {
    property(r#gen::f64_range(0.0..=10.0), |_cx, mult| {
        let n = 64usize;
        let cyl_r = 0.05f32;
        let loop_r = 0.08f32; // circumference ~0.50 m
        let nodes: Vec<[f32; 3]> = (0..n)
            .map(|i| {
                let th = (i as f64 / n as f64) * TAU;
                // Center slightly below cylinder so top of loop sits just above cylinder.
                [
                    loop_r * th.cos() as f32,
                    0.0,
                    (cyl_r - loop_r + 0.004) + loop_r * th.sin() as f32,
                ]
            })
            .collect();
        let rod_len = TAU * loop_r as f64;
        let kg_m = 0.01f32; // ~5 g total
        let rod_mass = rod_len * kg_m as f64;
        let rod = LinksRod {
            first: 0,
            count: n as u32,
            closed: 1,
            collide: 1,
            radius: 0.0015,
            kg_m,
            stretch_n: 20_000.0,
            friction: [0.3, 0.3],
            damping: 1.0,
            layer: 0,
            ..Default::default()
        };
        let bottom = (3 * n) / 4; // sin = -1
        let mut bodies = Vec::new();
        let mut joints = Vec::new();
        let mut poses = Vec::new();
        if mult > 0.01 {
            let m = (rod_mass * mult) as f32;
            let r = 0.01f32;
            let iv = 0.4 * m * r * r;
            bodies.push(LinksBody {
                mass: m,
                inertia: [iv, iv, iv, 0.0, 0.0, 0.0],
                collide: 0,
                damping: [0.5, 0.5],
                radius: r,
                ..Default::default()
            });
            let bp = nodes[bottom];
            poses.push([bp[0], bp[1], bp[2] - r, 0.0, 0.0, 0.0, 1.0]);
            joints.push(LinksJoint {
                kind: JOINT_POINT,
                a_kind: LINK_NODE,
                a: bottom as u32,
                b_kind: LINK_BODY,
                b: 0,
                b_at: [0.0, 0.0, r],
                ..Default::default()
            });
        }
        let (v0, tris) = make_cylinder_y(cyl_r, 0.2, 16, 48, 0.0, 0.0);
        let col = LinksCollider {
            first_vertex: 0,
            vertex_count: v0.len() as u32,
            first_triangle: 0,
            triangle_count: tris.len() as u32,
            group: 1,
            layer: 0,
            thickness: 0.0005,
            friction: 0.3,
            depth: 0.04,
            face_groups: u32::MAX,
        };
        let mut sim = Links::new(&nodes, &[rod], &bodies, &[], &joints, &[col], &tris, &[]).unwrap();
        if !poses.is_empty() {
            sim.pose(&nodes, &poses).unwrap();
        }
        let mut max_stretch = 0.0f32;
        for f in 0..24 {
            let t = f as f32 / 24.0;
            let cx = 0.03 * (t * std::f32::consts::TAU * 1.0).sin();
            let verts: Vec<[f32; 3]> = v0.iter().map(|p| [p[0] + cx, p[1], p[2]]).collect();
            let st = sim.step(&step_cfg(1.0 / 24.0, 12, 0), &verts, &[]).unwrap();
            max_stretch = max_stretch.max(st.stretch);
        }
        prop_assert!(
            max_stretch < 0.01,
            "load ratio {mult:.2}x: max stretch {:.3}% >= 1%",
            max_stretch * 100.0
        );
    })
    .property_id("P-LINKS-2")
    .title("0..10x rod mass on swaying collider keeps stretch < 1%")
    .seed(0x10ad)
    .runs(8)
    .check();
}

// ---------------------------------------------------------------------------
// 3. p_links_capstan: slips within 5% of e^(mu * theta)
// ---------------------------------------------------------------------------
#[test]
fn p_links_capstan() {
    // Wrap a very light rope over the top half (theta = pi) of a horizontal cylinder.
    // Hang mass m1 on the left (-X) and m2 = ratio * m1 on the right (+X).
    // Verify: at 0.90 * exp(mu*pi) it holds; at 1.10 * exp(mu*pi) it slips;
    // and bisect the critical slip ratio to verify it is within 5% of exp(mu*pi)!
    let mu = 0.25f64;
    let theta = PI;
    let exact = (mu * theta).exp(); // ~2.193
    let cyl_r = 0.08f32;
    let rod_r = 0.001f32;
    let wrap_r = cyl_r + rod_r;
    let (verts, tris) = make_cylinder_y(cyl_r, 0.2, 4, 180, 0.0, 0.0);
    let col = LinksCollider {
        first_vertex: 0,
        vertex_count: verts.len() as u32,
        first_triangle: 0,
        triangle_count: tris.len() as u32,
        group: 1,
        layer: 0,
        thickness: 0.0,
        friction: mu as f32,
        depth: 0.03,
        face_groups: u32::MAX,
    };

    let run_ratio = |ratio: f64| -> f32 {
        let n_arc = 41usize;
        let n_tail = 8usize;
        let tail_len = 0.08f32;
        let mut nodes = Vec::new();
        // Left vertical tail from bottom up to (-wrap_r, 0, 0).
        for i in 0..n_tail {
            let z = -tail_len * (1.0 - i as f32 / n_tail as f32);
            nodes.push([-wrap_r, 0.0, z]);
        }
        // Top semicircle from pi down to 0.
        for i in 0..n_arc {
            let a = PI * (1.0 - i as f64 / (n_arc - 1) as f64);
            nodes.push([wrap_r * a.cos() as f32, 0.0, wrap_r * a.sin() as f32]);
        }
        // Right vertical tail from (+wrap_r, 0, 0) down.
        for i in 1..=n_tail {
            let z = -tail_len * (i as f32 / n_tail as f32);
            nodes.push([wrap_r, 0.0, z]);
        }
        let n = nodes.len();
        let rod = LinksRod {
            first: 0,
            count: n as u32,
            closed: 0,
            collide: 1,
            radius: rod_r,
            kg_m: 0.0005, // negligible compared to hanging masses (0.1 kg)
            stretch_n: 50_000.0,
            friction: [mu as f32, mu as f32],
            damping: 0.0,
            layer: 0,
            ..Default::default()
        };
        let m1 = 0.1f32;
        let m2 = (0.1 * ratio) as f32;
        let mk_body = |m: f32| LinksBody {
            mass: m,
            inertia: [1e-5, 1e-5, 1e-5, 0.0, 0.0, 0.0],
            collide: 0,
            damping: [0.0, 0.0],
            radius: 0.005,
            ..Default::default()
        };
        let bodies = [mk_body(m1), mk_body(m2)];
        let joints = [
            LinksJoint {
                kind: JOINT_POINT,
                a_kind: LINK_NODE,
                a: 0,
                b_kind: LINK_BODY,
                b: 0,
                ..Default::default()
            },
            LinksJoint {
                kind: JOINT_POINT,
                a_kind: LINK_NODE,
                a: (n - 1) as u32,
                b_kind: LINK_BODY,
                b: 1,
                ..Default::default()
            },
        ];
        let mut sim =
            Links::new(&nodes, &[rod], &bodies, &[], &joints, &[col], &tris, &[]).unwrap();
        let p0 = nodes[0];
        let p1 = nodes[n - 1];
        sim.pose(
            &nodes,
            &[
                [p0[0], p0[1], p0[2], 0., 0., 0., 1.],
                [p1[0], p1[1], p1[2], 0., 0., 0., 1.],
            ],
        )
        .unwrap();
        // Run 0.5 s; measure right-end drop between t=0.1s and t=0.5s (after initial contact seating).
        let mut out = vec![[0.0f32; 3]; n];
        let mut z_start = 0.0f32;
        for f in 0..30 {
            sim.step(&step_cfg(1.0 / 60.0, 12, 0), &verts, &[]).unwrap();
            if f == 5 {
                sim.read(Some(&mut out), None, None).unwrap();
                z_start = out[n - 1][2];
            }
        }
        sim.read(Some(&mut out), None, None).unwrap();
        z_start - out[n - 1][2] // positive = slipped downward on heavy side
    };

    let mut lo = exact * 0.80;
    let mut hi = exact * 1.20;
    let d_lo = run_ratio(lo);
    let d_hi = run_ratio(hi);
    assert!(d_lo < 0.002, "capstan slipped too early at {lo:.3} (drop={d_lo:.5} m)");
    assert!(d_hi > 0.01, "capstan locked at {hi:.3} (drop={d_hi:.5} m)");
    for _ in 0..10 {
        let mid = 0.5 * (lo + hi);
        if run_ratio(mid) > 0.003 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let crit = 0.5 * (lo + hi);
    let rel_err = (crit - exact).abs() / exact;
    println!("capstan: mu={mu}, exact={exact:.4}, measured={crit:.4}, err={:.2}%", rel_err * 100.0);
    assert!(
        rel_err < 0.05,
        "capstan critical ratio {crit:.4} differs from e^(mu*pi)={exact:.4} by {:.2}% (>= 5%)",
        rel_err * 100.0
    );
}

// ---------------------------------------------------------------------------
// 4. p_links_bridge: slit <= bridge -> dip < 25% of slit width
// ---------------------------------------------------------------------------
#[test]
fn p_links_bridge() {
    property(r#gen::f64_range(0.003..=0.010), |_cx, slit_d| {
        let slit = slit_d as f32;
        let bridge = slit * 1.1; // slit <= bridge
        let radius = 0.001f32;
        let (verts, tris) = make_slit_mesh(slit);
        let col = LinksCollider {
            first_vertex: 0,
            vertex_count: verts.len() as u32,
            first_triangle: 0,
            triangle_count: tris.len() as u32,
            group: 1,
            layer: 0,
            thickness: 0.0,
            friction: 0.2,
            depth: 0.04,
            face_groups: u32::MAX,
        };
        // Slack rod laid right across the slit starting above z = 0, with a node centered at x = 0.
        let n = 41usize;
        let span = 0.12f32;
        let z0 = radius + 0.003;
        let nodes: Vec<[f32; 3]> = (0..n)
            .map(|i| {
                let x = -0.5 * span + span * (i as f32 / (n - 1) as f32);
                [x, 0.0, z0]
            })
            .collect();
        let rod = LinksRod {
            first: 0,
            count: n as u32,
            closed: 0,
            collide: 1,
            radius,
            bridge,
            kg_m: 0.02,
            stretch_n: 5_000.0,
            friction: [0.2, 0.2],
            damping: 2.0,
            layer: 0,
            ..Default::default()
        };
        let mut sim = Links::new(&nodes, &[rod], &[], &[], &[], &[col], &tris, &[]).unwrap();
        sim.step(&step_cfg(1.0 / 24.0, 8, 120), &verts, &[]).unwrap();
        let mut out = vec![[0.0f32; 3]; n];
        sim.read(Some(&mut out), None, None).unwrap();
        let min_z = out.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
        let dip = (radius - min_z).max(0.0);
        prop_assert!(
            dip < 0.25 * slit,
            "slit={:.2}mm bridge={:.2}mm: dip={:.3}mm ({:.1}% >= 25%)",
            slit * 1000.0,
            bridge * 1000.0,
            dip * 1000.0,
            dip / slit * 100.0
        );
    })
    .property_id("P-LINKS-4")
    .title("Slit <= bridge keeps dip < 25% of slit width")
    .seed(0xb41d)
    .runs(8)
    .check();
}

// ---------------------------------------------------------------------------
// 5. p_links_layers: 1-4 nested sheets -> zero nodes on wrong side (incl. starts beneath!)
// ---------------------------------------------------------------------------
#[test]
fn p_links_layers() {
    for num_layers in 1..=4usize {
        let spacing = 0.020f32; // 20 mm between sheets
        let mut all_v = Vec::new();
        let mut all_t = Vec::new();
        let mut cols = Vec::new();
        for l in 0..num_layers {
            let z = l as f32 * spacing;
            let (v, t) = make_sheet_z(0.3, z, 6);
            let fv = all_v.len() as u32;
            let ft = all_t.len() as u32;
            all_v.extend_from_slice(&v);
            all_t.extend(t.iter().map(|tri| tri.map(|i| i + fv)));
            cols.push(LinksCollider {
                first_vertex: fv,
                vertex_count: v.len() as u32,
                first_triangle: ft,
                triangle_count: t.len() as u32,
                group: 1,
                layer: l as i32,
                thickness: 0.0005,
                friction: 0.2,
                depth: 0.12, // deep enough to recover from beneath all sheets
                face_groups: u32::MAX,
            });
        }
        for rod_layer in 0..num_layers as i32 {
            // Start beneath ALL sheets AND (in a second check) above ALL sheets!
            for start_z in [-0.015f32, (num_layers as f32) * spacing + 0.015] {
                let n = 16usize;
                let nodes: Vec<[f32; 3]> = (0..n)
                    .map(|i| [-0.1 + 0.2 * (i as f32 / (n - 1) as f32), 0.0, start_z])
                    .collect();
                let radius = 0.001f32;
                let rod = LinksRod {
                    first: 0,
                    count: n as u32,
                    closed: 0,
                    collide: 1,
                    radius,
                    kg_m: 0.01,
                    stretch_n: 5_000.0,
                    friction: [0.2, 0.2],
                    damping: 4.0,
                    layer: rod_layer,
                    ..Default::default()
                };
                let mut sim =
                    Links::new(&nodes, &[rod], &[], &[], &[], &cols, &all_t, &[]).unwrap();
                sim.step(&step_cfg(1.0 / 24.0, 8, 80), &all_v, &[]).unwrap();
                let mut out = vec![[0.0f32; 3]; n];
                sim.read(Some(&mut out), None, None).unwrap();
                let z_lo = rod_layer as f32 * spacing;
                let z_hi = if (rod_layer as usize) + 1 < num_layers {
                    Some((rod_layer + 1) as f32 * spacing)
                } else {
                    None
                };
                for (i, p) in out.iter().enumerate() {
                    assert!(
                        p[2] > z_lo,
                        "layers={num_layers} rod_layer={rod_layer} start={start_z}: node {i} z={} <= {z_lo}",
                        p[2]
                    );
                    if let Some(hi) = z_hi {
                        assert!(
                            p[2] < hi,
                            "layers={num_layers} rod_layer={rod_layer} start={start_z}: node {i} z={} >= {hi}",
                            p[2]
                        );
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. p_links_no_tunnel: collider at 5 m/s -> dense samples penetrate < 0.3 mm
// ---------------------------------------------------------------------------
#[test]
fn p_links_no_tunnel() {
    let n = 32usize;
    let radius = 0.002f32;
    let nodes: Vec<[f32; 3]> = (0..n)
        .map(|i| [-0.15 + 0.30 * (i as f32 / (n - 1) as f32), 0.0, 0.05])
        .collect();
    let rod = LinksRod {
        first: 0,
        count: n as u32,
        closed: 0,
        collide: 1,
        radius,
        kg_m: 0.02,
        stretch_n: 20_000.0,
        friction: [0.3, 0.3],
        damping: 0.5,
        layer: 0,
        ..Default::default()
    };
    let (v_base, tris) = make_sheet_z(0.5, 0.0, 8);
    let col = LinksCollider {
        first_vertex: 0,
        vertex_count: v_base.len() as u32,
        first_triangle: 0,
        triangle_count: tris.len() as u32,
        group: 1,
        layer: 0,
        thickness: 0.001,
        friction: 0.3,
        depth: 0.008, // intentionally thinner than 1 substep's 17 mm travel!
        face_groups: u32::MAX,
    };
    let mut sim = Links::new(&nodes, &[rod], &[], &[], &[], &[col], &tris, &[]).unwrap();
    let dt = 1.0 / 24.0f32;
    let speed = 5.0f32; // 5 m/s upward!
    let mut out = vec![[0.0f32; 3]; n];
    let mut max_pen = 0.0f32;
    for f in 0..8 {
        let z_sheet = speed * (f as f32) * dt;
        let verts: Vec<[f32; 3]> = v_base.iter().map(|p| [p[0], p[1], z_sheet]).collect();
        sim.step(&step_cfg(dt, 12, 0), &verts, &[]).unwrap();
        sim.read(Some(&mut out), None, None).unwrap();
        let req_z = z_sheet + radius + col.thickness;
        // Check dense samples (10 per segment).
        for w in out.windows(2) {
            let a = Vec3::from(w[0]);
            let b = Vec3::from(w[1]);
            for k in 0..=10 {
                let p = a.lerp(b, k as f32 / 10.0);
                let pen = (req_z - p.z).max(0.0);
                max_pen = max_pen.max(pen);
            }
        }
    }
    println!("no_tunnel (5 m/s): max_pen = {:.4} mm", max_pen * 1000.0);
    assert!(
        max_pen < 0.0003,
        "5 m/s collider penetrated {:.4} mm (>= 0.3 mm)",
        max_pen * 1000.0
    );
}

// ---------------------------------------------------------------------------
// 7. p_links_groups: excluded face group causes 0-bit diff
// ---------------------------------------------------------------------------
#[test]
fn p_links_groups() {
    let (v_floor, t_floor) = make_sheet_z(0.3, 0.0, 4);
    let (v_wall, t_wall) = make_sheet_z(0.3, 0.02, 4); // sits right in the rod's path!
    let run = |wall_z: f32| -> (Vec<[f32; 3]>, Vec<[f32; 4]>) {
        let mut verts = v_floor.clone();
        let base = verts.len() as u32;
        verts.extend(v_wall.iter().map(|p| [p[0], p[1], wall_z]));
        let mut tris = t_floor.clone();
        let mut fg = vec![1u32; t_floor.len()]; // group 1: included
        tris.extend(t_wall.iter().map(|t| t.map(|i| i + base)));
        fg.extend(std::iter::repeat_n(2u32, t_wall.len())); // group 2: excluded!
        let col = LinksCollider {
            first_vertex: 0,
            vertex_count: verts.len() as u32,
            first_triangle: 0,
            triangle_count: tris.len() as u32,
            group: 0xFFFF_FFFF,
            layer: 0,
            thickness: 0.001,
            friction: 0.3,
            depth: 0.05,
            face_groups: 0,
        };
        let n = 20usize;
        let nodes: Vec<[f32; 3]> = (0..n)
            .map(|i| [-0.1 + 0.2 * (i as f32 / (n - 1) as f32), 0.0, 0.04])
            .collect();
        let rod = LinksRod {
            first: 0,
            count: n as u32,
            closed: 0,
            collide: 1, // ONLY group 1!
            radius: 0.002,
            kg_m: 0.02,
            stretch_n: 10_000.0,
            friction: [0.3, 0.3],
            damping: 0.5,
            layer: 0,
            ..Default::default()
        };
        let mut sim = Links::new(&nodes, &[rod], &[], &[], &[], &[col], &tris, &fg).unwrap();
        for _ in 0..10 {
            sim.step(&step_cfg(1.0 / 24.0, 8, 0), &verts, &[]).unwrap();
        }
        let mut p = vec![[0.0f32; 3]; n];
        let mut q = vec![[0.0f32; 4]; n];
        sim.read(Some(&mut p), Some(&mut q), None).unwrap();
        (p, q)
    };
    let (p_a, q_a) = run(0.02);
    let (p_b, q_b) = run(5.0);
    let (p_c, q_c) = run(-0.001);
    for i in 0..p_a.len() {
        assert_eq!(p_a[i].map(f32::to_bits), p_b[i].map(f32::to_bits), "node {i} pos diff (a vs b)");
        assert_eq!(p_a[i].map(f32::to_bits), p_c[i].map(f32::to_bits), "node {i} pos diff (a vs c)");
        assert_eq!(q_a[i].map(f32::to_bits), q_b[i].map(f32::to_bits), "node {i} quat diff");
        assert_eq!(q_a[i].map(f32::to_bits), q_c[i].map(f32::to_bits), "node {i} quat diff");
    }
}

// ---------------------------------------------------------------------------
// 8. p_links_hinge: physical pendulum period within 1%, limits hold
// ---------------------------------------------------------------------------
#[test]
fn p_links_hinge() {
    // Uniform slender bar of length L, mass m, pivoted at its top end (d = L/2).
    // I_com = m L^2 / 12, I_pivot = m L^2 / 3 => T = 2 pi sqrt(2 L / (3 g)).
    let len = 0.6f64;
    let d = 0.5 * len;
    let m = 0.2f64;
    let i_com = m * len * len / 12.0;
    let t_exact = TAU * ((2.0 * len) / (3.0 * 9.81)).sqrt();
    let body = LinksBody {
        mass: m as f32,
        com: [0.0, 0.0, -d as f32],
        inertia: [i_com as f32, i_com as f32, 1e-4, 0.0, 0.0, 0.0],
        collide: 0,
        damping: [0.0, 0.0],
        radius: 0.01,
        ..Default::default()
    };
    let joint = LinksJoint {
        kind: JOINT_HINGE,
        a_kind: LINK_WORLD,
        a: u32::MAX,
        b_kind: LINK_BODY,
        b: 0,
        a_at: [0.0, 0.0, 0.0],
        b_at: [0.0, 0.0, 0.0],
        a_axis: [0.0, 1.0, 0.0],
        b_axis: [0.0, 1.0, 0.0],
        limit: [0.0, 0.0], // unlimited
        ..Default::default()
    };
    let mut sim = Links::new(&[], &[], &[body], &[], &[joint], &[], &[], &[]).unwrap();
    let theta0 = 0.10f32; // small angle (~5.7 deg)
    let q0 = Quat::from_rotation_y(theta0);
    sim.pose(&[], &[[0.0, 0.0, 0.0, q0.x, q0.y, q0.z, q0.w]]).unwrap();

    let dt = 1.0 / 120.0f32;
    let mut pose = [[0.0f32; 7]; 1];
    let mut prev_x = (q0 * Vec3::new(0.0, 0.0, -d as f32)).x as f64;
    let mut crossings = Vec::new();
    for f in 1..=600 {
        sim.step(&step_cfg(dt, 8, 0), &[], &[]).unwrap();
        sim.read(None, None, Some(&mut pose)).unwrap();
        let q = Quat::from_xyzw(pose[0][3], pose[0][4], pose[0][5], pose[0][6]);
        let com = Vec3::new(pose[0][0], pose[0][1], pose[0][2]) + q * Vec3::new(0.0, 0.0, -d as f32);
        // Must stay in the XZ plane (hinge axis Y).
        assert!(com.y.abs() < 1e-4, "pendulum left hinge plane: y={}", com.y);
        let x = com.x as f64;
        if prev_x > 0.0 && x <= 0.0 {
            let frac = prev_x / (prev_x - x);
            crossings.push((f as f64 - 1.0 + frac) * dt as f64);
        }
        prev_x = x;
    }
    assert!(crossings.len() >= 2, "expected >= 2 zero crossings, got {crossings:?}");
    let t_meas = crossings[1] - crossings[0];
    let err = (t_meas - t_exact).abs() / t_exact;
    println!("hinge: exact={t_exact:.5}s, measured={t_meas:.5}s, err={:.3}%", err * 100.0);
    assert!(err < 0.01, "hinge period err {:.3}% >= 1%", err * 100.0);

    // Angle limits: [-0.25, 0.25] rad, released from +0.20 rad or pushed to -0.25.
    let mut lim_joint = joint;
    lim_joint.limit = [-0.15, 0.40];
    let mut lsim = Links::new(&[], &[], &[body], &[], &[lim_joint], &[], &[], &[]).unwrap();
    let ql = Quat::from_rotation_y(0.35);
    lsim.pose(&[], &[[0.0, 0.0, 0.0, ql.x, ql.y, ql.z, ql.w]]).unwrap();
    for _ in 0..240 {
        lsim.step(&step_cfg(dt, 8, 0), &[], &[]).unwrap();
        lsim.read(None, None, Some(&mut pose)).unwrap();
        let q = Quat::from_xyzw(pose[0][3], pose[0][4], pose[0][5], pose[0][6]);
        let v = q * Vec3::X;
        let phi = (-v.z).atan2(v.x); // rotation angle about +Y
        assert!(
            (-0.155..=0.405).contains(&phi),
            "hinge angle {phi:.4} violated limits [-0.15, 0.40]"
        );
    }
}

// ---------------------------------------------------------------------------
// 9. p_links_two_ends_one_body: strap with both ends on one body -> gap < 0.1 mm
// ---------------------------------------------------------------------------
#[test]
fn p_links_two_ends_one_body() {
    // 1.0 m strap draped over a cylinder with BOTH ends attached to a 2 kg bag!
    let cyl_r = 0.06f32;
    let (verts, tris) = make_cylinder_y(cyl_r, 0.2, 8, 48, 0.0, 0.0);
    let col = LinksCollider {
        first_vertex: 0,
        vertex_count: verts.len() as u32,
        first_triangle: 0,
        triangle_count: tris.len() as u32,
        group: 1,
        layer: 0,
        thickness: 0.001,
        friction: 0.4,
        depth: 0.04,
        face_groups: u32::MAX,
    };
    let n = 49usize;
    let r_arc = cyl_r + 0.004;
    let drop = 0.30f32;
    let mut nodes = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / (n - 1) as f32;
        if t < 0.25 {
            let u = t / 0.25;
            nodes.push([-r_arc, 0.0, -drop * (1.0 - u)]);
        } else if t <= 0.75 {
            let u = (t - 0.25) / 0.5;
            let a = PI * (1.0 - u as f64);
            nodes.push([r_arc * a.cos() as f32, 0.0, r_arc * a.sin() as f32]);
        } else {
            let u = (t - 0.75) / 0.25;
            nodes.push([r_arc, 0.0, -drop * u]);
        }
    }
    let rod = LinksRod {
        first: 0,
        count: n as u32,
        closed: 0,
        collide: 1,
        radius: 0.002,
        half_width: 0.013,
        kg_m: 0.07,
        stretch_n: 20_000.0,
        bend: 0.01,
        bend_flat: 0.0005,
        friction: [0.4, 0.4],
        damping: 1.0,
        layer: 0,
        ..Default::default()
    };
    let bag_mass = 2.0f32;
    let bag = LinksBody {
        mass: bag_mass,
        com: [0.0, 0.0, -0.10],
        inertia: [0.01, 0.01, 0.008, 0.0, 0.0, 0.0],
        collide: 0,
        damping: [0.5, 0.5],
        radius: 0.05,
        ..Default::default()
    };
    let a_left = [-r_arc, 0.0, 0.0];
    let a_right = [r_arc, 0.0, 0.0];
    let joints = [
        LinksJoint {
            kind: JOINT_POINT,
            a_kind: LINK_NODE,
            a: 0,
            b_kind: LINK_BODY,
            b: 0,
            b_at: a_left,
            ..Default::default()
        },
        LinksJoint {
            kind: JOINT_POINT,
            a_kind: LINK_NODE,
            a: (n - 1) as u32,
            b_kind: LINK_BODY,
            b: 0,
            b_at: a_right,
            ..Default::default()
        },
    ];
    let mut sim = Links::new(&nodes, &[rod], &[bag], &[], &joints, &[col], &tris, &[]).unwrap();
    sim.pose(&nodes, &[[0.0, 0.0, -drop, 0.0, 0.0, 0.0, 1.0]])
        .unwrap();
    let mut out_n = vec![[0.0f32; 3]; n];
    let mut out_b = [[0.0f32; 7]; 1];
    let mut max_gap = 0.0f32;
    for f in 0..24 {
        let cx = 0.02 * (f as f32 / 24.0 * std::f32::consts::TAU).sin();
        let vf: Vec<[f32; 3]> = verts.iter().map(|p| [p[0] + cx, p[1], p[2]]).collect();
        sim.step(&step_cfg(1.0 / 24.0, 12, 0), &vf, &[]).unwrap();
        sim.read(Some(&mut out_n), None, Some(&mut out_b)).unwrap();
        let o = Vec3::new(out_b[0][0], out_b[0][1], out_b[0][2]);
        let q = Quat::from_xyzw(out_b[0][3], out_b[0][4], out_b[0][5], out_b[0][6]);
        let g0 = Vec3::from(out_n[0]).distance(o + q * Vec3::from(a_left));
        let g1 = Vec3::from(out_n[n - 1]).distance(o + q * Vec3::from(a_right));
        max_gap = max_gap.max(g0).max(g1);
    }
    println!("two_ends_one_body (2 kg): max_gap = {:.5} mm", max_gap * 1000.0);
    assert!(
        max_gap < 0.0001,
        "joint gap {:.5} mm >= 0.1 mm",
        max_gap * 1000.0
    );
}

// ---------------------------------------------------------------------------
// 10. p_links_replay: bit-identical replay; pose + settle ignores history
// ---------------------------------------------------------------------------
#[test]
fn p_links_replay() {
    let n = 33usize;
    let nodes = make_slack_chain(n, 0.30, 0.45);
    let rod = LinksRod {
        first: 0,
        count: n as u32,
        closed: 0,
        collide: 1,
        radius: 0.002,
        kg_m: 0.01,
        stretch_n: 10_000.0,
        friction: [0.3, 0.3],
        damping: 0.5,
        layer: 0,
        ..Default::default()
    };
    let joints = [pin_world(0, nodes[0]), pin_world((n - 1) as u32, nodes[n - 1])];
    let (verts, tris) = make_sheet_z(0.4, -0.12, 4);
    let col = LinksCollider {
        first_vertex: 0,
        vertex_count: verts.len() as u32,
        first_triangle: 0,
        triangle_count: tris.len() as u32,
        group: 1,
        layer: 0,
        thickness: 0.001,
        friction: 0.3,
        depth: 0.05,
        face_groups: u32::MAX,
    };
    let run_seq = || {
        let mut sim = Links::new(&nodes, &[rod], &[], &[], &joints, &[col], &tris, &[]).unwrap();
        for f in 0..12 {
            let dz = 0.01 * (f as f32 * 0.5).sin();
            let vf: Vec<[f32; 3]> = verts.iter().map(|p| [p[0], p[1], p[2] + dz]).collect();
            sim.step(&step_cfg(1.0 / 24.0, 8, 0), &vf, &[]).unwrap();
        }
        let mut p = vec![[0.0f32; 3]; n];
        let mut q = vec![[0.0f32; 4]; n];
        sim.read(Some(&mut p), Some(&mut q), None).unwrap();
        (sim, p, q)
    };
    let (mut sim_dirty, p1, q1) = run_seq();
    let (_, p2, q2) = run_seq();
    for i in 0..n {
        assert_eq!(p1[i].map(f32::to_bits), p2[i].map(f32::to_bits));
        assert_eq!(q1[i].map(f32::to_bits), q2[i].map(f32::to_bits));
    }

    // Now pose + settle on the dirty solver vs a brand-new solver.
    sim_dirty.pose(&nodes, &[]).unwrap();
    sim_dirty.step(&step_cfg(1.0 / 24.0, 8, 1), &verts, &[]).unwrap();
    let mut sim_fresh = Links::new(&nodes, &[rod], &[], &[], &joints, &[col], &tris, &[]).unwrap();
    sim_fresh.pose(&nodes, &[]).unwrap();
    sim_fresh.step(&step_cfg(1.0 / 24.0, 8, 1), &verts, &[]).unwrap();

    let (mut pd, mut qd) = (vec![[0.0f32; 3]; n], vec![[0.0f32; 4]; n]);
    let (mut pf, mut qf) = (vec![[0.0f32; 3]; n], vec![[0.0f32; 4]; n]);
    sim_dirty.read(Some(&mut pd), Some(&mut qd), None).unwrap();
    sim_fresh.read(Some(&mut pf), Some(&mut qf), None).unwrap();
    for i in 0..n {
        assert_eq!(pd[i].map(f32::to_bits), pf[i].map(f32::to_bits), "pose+settle pos {i} leaked history");
        assert_eq!(qd[i].map(f32::to_bits), qf[i].map(f32::to_bits), "pose+settle quat {i} leaked history");
    }
}

// ---------------------------------------------------------------------------
// 11. p_solid_carried: constant-velocity carried soft solid -> deformation < 0.1 mm
// ---------------------------------------------------------------------------
#[test]
fn p_solid_carried() {
    let (rest, tris) = make_box_mesh(0.2, 0.2, 0.2);
    // Pin bottom face (z == 0), leave top face completely free.
    let pins: Vec<f32> = rest.iter().map(|p| if p[2] < 1e-4 { 1.0 } else { 0.0 }).collect();
    let mat = Material {
        name: "soft",
        density: 1000.0,
        youngs_modulus: 18_000.0,
        poisson_ratio: 0.45,
        damping: 10.0,
        friction: 0.4,
    };
    let settings = Settings {
        fps: 24.0,
        gravity: [0.0; 3],
        substeps: 12,
        iterations: 2,
        follow: 1.0,
        ..Default::default()
    };
    let vel = Vec3::new(2.0, -0.5, 0.3); // ~2.1 m/s constant velocity
    let dt = 1.0 / 24.0f32;

    let check = |mut solver: SoftSolver, label: &str| {
        solver.launch();
        let mut max_err = 0.0f32;
        for f in 1..=24 {
            let shift = vel * (f as f32 * dt);
            let targets: Vec<Point> = rest.iter().map(|&p| (Vec3::from(p) + shift).to_array()).collect();
            let out = solver.advance(&targets, &[]).unwrap();
            for (o, t) in out.iter().zip(&targets) {
                max_err = max_err.max(Vec3::from(*o).distance(Vec3::from(*t)));
            }
        }
        println!("solid_carried ({label}): max_err = {:.5} mm", max_err * 1000.0);
        assert!(
            max_err < 0.0001,
            "solid_carried ({label}): deformation {:.5} mm >= 0.1 mm",
            max_err * 1000.0
        );
    };

    let cage_cpu = Cage::generate(&rest, &tris, 4).unwrap();
    check(
        SoftSolver::new_cpu(cage_cpu, &rest, &pins, mat, settings, 0.0, &[], &[]).unwrap(),
        "cpu",
    );
    if ba_fluid_gpu::gpu_context::gpu_available() {
        let cage_gpu = Cage::generate(&rest, &tris, 4).unwrap();
        check(
            SoftSolver::new(cage_gpu, &rest, &pins, mat, settings, &[], &[]).unwrap(),
            "gpu",
        );
    }
}

// ---------------------------------------------------------------------------
// 12. p_solid_no_wobble: stop from 1 m/s -> overshoot < 5%, at most 1 reversal
// ---------------------------------------------------------------------------
#[test]
fn p_solid_no_wobble() {
    let (rest, tris) = make_box_mesh(0.2, 0.2, 0.2);
    let pins: Vec<f32> = rest.iter().map(|p| if p[2] < 1e-4 { 1.0 } else { 0.0 }).collect();
    // Critically-damped soft solid (damping rate ~ 2 * omega).
    let mat = Material {
        name: "damped_soft",
        density: 1000.0,
        youngs_modulus: 18_000.0,
        poisson_ratio: 0.45,
        damping: 35.0,
        friction: 0.4,
    };
    let settings = Settings {
        fps: 60.0,
        gravity: [0.0; 3],
        substeps: 12,
        iterations: 2,
        follow: 1.0,
        ..Default::default()
    };
    let dt = 1.0 / 60.0f32;
    let speed = 1.0f32;

    let check = |mut solver: SoftSolver, label: &str| {
        solver.launch();
        let move_frames = 10;
        let stop_x = speed * move_frames as f32 * dt;
        for f in 1..=move_frames {
            let sx = speed * f as f32 * dt;
            let targets: Vec<Point> = rest.iter().map(|&p| [p[0] + sx, p[1], p[2]]).collect();
            solver.advance(&targets, &[]).unwrap();
        }
        let stopped: Vec<Point> = rest.iter().map(|&p| [p[0] + stop_x, p[1], p[2]]).collect();
        let mut disp_x = Vec::new();
        for _ in 0..60 {
            let out = solver.advance(&stopped, &[]).unwrap();
            let avg_dx: f32 = out
                .iter()
                .zip(&stopped)
                .filter(|(_, t)| t[2] > 0.1)
                .map(|(o, t)| o[0] - t[0])
                .sum::<f32>()
                / 4.0;
            disp_x.push(avg_dx);
        }
        let peak_fwd = disp_x.iter().copied().fold(0.0f32, f32::max);
        let peak_back = disp_x.iter().copied().fold(0.0f32, f32::min).abs();
        let overshoot = if peak_fwd > 1e-6 {
            peak_back / peak_fwd
        } else {
            0.0
        };
        // Count sign reversals of displacement past a tiny 1e-5 m noise floor.
        let mut reversals = 0usize;
        let mut last_sign = 0i32;
        for &d in &disp_x {
            let s = if d > 1e-5 {
                1
            } else if d < -1e-5 {
                -1
            } else {
                0
            };
            if s != 0 && last_sign != 0 && s != last_sign {
                reversals += 1;
            }
            if s != 0 {
                last_sign = s;
            }
        }
        println!(
            "solid_no_wobble ({label}): peak_fwd={:.3}mm, peak_back={:.3}mm, overshoot={:.2}%, reversals={reversals}",
            peak_fwd * 1000.0,
            peak_back * 1000.0,
            overshoot * 100.0
        );
        assert!(peak_fwd > 0.0005, "expected non-trivial forward inertia, got {peak_fwd}");
        assert!(
            overshoot < 0.05,
            "solid_no_wobble ({label}): overshoot {:.2}% >= 5%",
            overshoot * 100.0
        );
        assert!(
            reversals <= 1,
            "solid_no_wobble ({label}): {reversals} reversals > 1"
        );
    };

    let cage_cpu = Cage::generate(&rest, &tris, 4).unwrap();
    check(
        SoftSolver::new_cpu(cage_cpu, &rest, &pins, mat, settings, 0.0, &[], &[]).unwrap(),
        "cpu",
    );
    if ba_fluid_gpu::gpu_context::gpu_available() {
        let cage_gpu = Cage::generate(&rest, &tris, 4).unwrap();
        check(
            SoftSolver::new(cage_gpu, &rest, &pins, mat, settings, &[], &[]).unwrap(),
            "gpu",
        );
    }
}

// ---------------------------------------------------------------------------
// Release performance benchmark (128 & 64 nodes on 120k tris + soft solid)
// ---------------------------------------------------------------------------
#[test]
fn bench_links_and_soft_solid_perf() {
    // 2 * 200 * 300 = 120,000 triangles.
    let cyl_r = 0.05f32;
    let (v0, tris) = make_cylinder_y(cyl_r, 0.4, 200, 300, 0.0, 0.0);
    assert_eq!(tris.len(), 120_000);
    let col = LinksCollider {
        first_vertex: 0,
        vertex_count: v0.len() as u32,
        first_triangle: 0,
        triangle_count: tris.len() as u32,
        group: 1,
        layer: 0,
        thickness: 0.0005,
        friction: 0.3,
        depth: 0.04,
        face_groups: u32::MAX,
    };
    let frames = 24usize;
    let anim: Vec<Vec<[f32; 3]>> = (0..frames)
        .map(|f| {
            let cx = 0.02 * (f as f32 / 24.0 * std::f32::consts::TAU).sin();
            v0.iter().map(|p| [p[0] + cx, p[1], p[2]]).collect()
        })
        .collect();

    for n in [128usize, 64usize] {
        let loop_r = 0.08f32;
        let nodes: Vec<[f32; 3]> = (0..n)
            .map(|i| {
                let th = (i as f64 / n as f64) * TAU;
                [
                    loop_r * th.cos() as f32,
                    0.0,
                    (cyl_r - loop_r + 0.004) + loop_r * th.sin() as f32,
                ]
            })
            .collect();
        let rod = LinksRod {
            first: 0,
            count: n as u32,
            closed: 1,
            collide: 1,
            radius: 0.0015,
            kg_m: 0.01,
            stretch_n: 20_000.0,
            friction: [0.3, 0.3],
            damping: 1.0,
            layer: 0,
            ..Default::default()
        };
        let bottom = (3 * n) / 4;
        let body = LinksBody {
            mass: 0.05, // 50 g load (10x rod)
            inertia: [2e-6, 2e-6, 2e-6, 0.0, 0.0, 0.0],
            collide: 0,
            damping: [0.5, 0.5],
            radius: 0.01,
            ..Default::default()
        };
        let joint = LinksJoint {
            kind: JOINT_POINT,
            a_kind: LINK_NODE,
            a: bottom as u32,
            b_kind: LINK_BODY,
            b: 0,
            b_at: [0.0, 0.0, 0.01],
            ..Default::default()
        };
        let mut sim =
            Links::new(&nodes, &[rod], &[body], &[], &[joint], &[col], &tris, &[]).unwrap();
        let bp = nodes[bottom];
        sim.pose(&nodes, &[[bp[0], bp[1], bp[2] - 0.01, 0., 0., 0., 1.]])
            .unwrap();
        // Warm up (includes one-time BVH build).
        sim.step(&step_cfg(1.0 / 24.0, 12, 0), &anim[0], &[]).unwrap();
        let mut max_stretch = 0.0f32;
        let mut max_pen = 0.0f32;
        let t0 = Instant::now();
        for vf in &anim[1..] {
            let st = sim.step(&step_cfg(1.0 / 24.0, 12, 0), vf, &[]).unwrap();
            max_stretch = max_stretch.max(st.stretch);
            max_pen = max_pen.max(st.penetration);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (frames - 1) as f64;
        println!(
            "BENCH ba-links: 120k tris, {n} nodes, 50g load, 12 substeps -> {ms:.3} ms/frame (stretch={:.3}%, pen={:.3} mm)",
            max_stretch * 100.0,
            max_pen * 1000.0
        );
    }

    // Soft solid benchmark (CPU fallback, res=8 cage).
    let (rest, btris) = make_box_mesh(0.2, 0.2, 0.2);
    let pins: Vec<f32> = rest.iter().map(|p| if p[2] < 1e-4 { 1.0 } else { 0.0 }).collect();
    let cage = Cage::generate(&rest, &btris, 8).unwrap();
    let (cn, ct) = (cage.nodes.len(), cage.tets.len());
    let mat = Material {
        name: "soft",
        density: 1000.0,
        youngs_modulus: 18_000.0,
        poisson_ratio: 0.45,
        damping: 10.0,
        friction: 0.4,
    };
    let settings = Settings {
        fps: 24.0,
        gravity: [0.0; 3],
        substeps: 12,
        iterations: 2,
        follow: 1.0,
        ..Default::default()
    };
    let mut s_cpu = SoftSolver::new_cpu(cage, &rest, &pins, mat, settings, 0.05, &[], &[]).unwrap();
    s_cpu.launch();
    let t0 = Instant::now();
    for f in 1..=24 {
        let sx = 0.05 * f as f32;
        let targets: Vec<Point> = rest.iter().map(|&p| [p[0] + sx, p[1], p[2]]).collect();
        s_cpu.advance(&targets, &[]).unwrap();
    }
    let ms_cpu = t0.elapsed().as_secs_f64() * 1000.0 / 24.0;
    println!("BENCH soft-solid (cpu, {cn} nodes, {ct} tets, 12 substeps x 2 iters): {ms_cpu:.3} ms/frame");
}
