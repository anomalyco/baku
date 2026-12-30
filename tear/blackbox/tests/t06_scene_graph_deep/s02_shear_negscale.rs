//! Deep scene-graph tests: non-uniform scale + rotation shear across chains,
//! negative scale determinant sign patterns, world-space volume/winding,
//! export handedness, validate/lint and render parity.

use crate::common::{
    arg_f, arg_s, bounds_near_inspect, dmat4_near, dist3, export_glb_info, export_obj_mesh,
    exr_channel, exr_rgb_mean, find_object, frame_row, inspect_mesh, inspect_object, json_num,
    json_vec3, local_trs_dmat4, near, near_rel, render_cycles_exr, render_workbench_png, rpc_ok,
    run_blood, vec3_near, world_aabb_dmat4,
};
use ba_tear_bb::oracles::{GlbInfo, ImageStats, TriMesh, file_sha256, read_glb};
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use glam::{DMat4, DVec3};
use serde_json::{Value, json};
use std::fs;
use tear_pbt::prelude::*;

const SHEAR4_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a0 = baku.arg_f32("a0", 0.0)
    let a1 = baku.arg_f32("a1", 0.0)
    let a2 = baku.arg_f32("a2", 0.0)
    let a3 = baku.arg_f32("a3", 0.0)
    let a4 = baku.arg_f32("a4", 0.0)
    let a5 = baku.arg_f32("a5", 0.0)
    let a6 = baku.arg_f32("a6", 1.0)
    let a7 = baku.arg_f32("a7", 1.0)
    let a8 = baku.arg_f32("a8", 1.0)
    let b0 = baku.arg_f32("b0", 0.0)
    let b1 = baku.arg_f32("b1", 0.0)
    let b2 = baku.arg_f32("b2", 0.0)
    let b3 = baku.arg_f32("b3", 0.0)
    let b4 = baku.arg_f32("b4", 0.0)
    let b5 = baku.arg_f32("b5", 0.0)
    let b6 = baku.arg_f32("b6", 1.0)
    let b7 = baku.arg_f32("b7", 1.0)
    let b8 = baku.arg_f32("b8", 1.0)
    let c0 = baku.arg_f32("c0", 0.0)
    let c1 = baku.arg_f32("c1", 0.0)
    let c2 = baku.arg_f32("c2", 0.0)
    let c3 = baku.arg_f32("c3", 0.0)
    let c4 = baku.arg_f32("c4", 0.0)
    let c5 = baku.arg_f32("c5", 0.0)
    let c6 = baku.arg_f32("c6", 1.0)
    let c7 = baku.arg_f32("c7", 1.0)
    let c8 = baku.arg_f32("c8", 1.0)
    let d0 = baku.arg_f32("d0", 0.0)
    let d1 = baku.arg_f32("d1", 0.0)
    let d2 = baku.arg_f32("d2", 0.0)
    let d3 = baku.arg_f32("d3", 0.0)
    let d4 = baku.arg_f32("d4", 0.0)
    let d5 = baku.arg_f32("d5", 0.0)
    let d6 = baku.arg_f32("d6", 1.0)
    let d7 = baku.arg_f32("d7", 1.0)
    let d8 = baku.arg_f32("d8", 1.0)
    let a = s.box("A", 1.0, 1.0, 1.0)?.at(a0, a1, a2)?.rot(a3, a4, a5)?.scale(a6, a7, a8)?
    let b = s.box("B", 1.0, 1.0, 1.0)?.at(b0, b1, b2)?.rot(b3, b4, b5)?.scale(b6, b7, b8)?
    let _ = b.parent(a)?
    let c = s.box("C", 1.0, 1.0, 1.0)?.at(c0, c1, c2)?.rot(c3, c4, c5)?.scale(c6, c7, c8)?
    let _ = c.parent(b)?
    let d = s.box("D", 1.0, 1.0, 1.0)?.at(d0, d1, d2)?.rot(d3, d4, d5)?.scale(d6, d7, d8)?
    let _ = d.parent(c)?
}
"#;

const NEG3_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a0 = baku.arg_f32("a0", 0.0)
    let a1 = baku.arg_f32("a1", 0.0)
    let a2 = baku.arg_f32("a2", 0.0)
    let a3 = baku.arg_f32("a3", 0.0)
    let a4 = baku.arg_f32("a4", 0.0)
    let a5 = baku.arg_f32("a5", 0.0)
    let a6 = baku.arg_f32("a6", -1.0)
    let a7 = baku.arg_f32("a7", 1.0)
    let a8 = baku.arg_f32("a8", 1.0)
    let b0 = baku.arg_f32("b0", 0.0)
    let b1 = baku.arg_f32("b1", 0.0)
    let b2 = baku.arg_f32("b2", 0.0)
    let b3 = baku.arg_f32("b3", 0.0)
    let b4 = baku.arg_f32("b4", 0.0)
    let b5 = baku.arg_f32("b5", 0.0)
    let b6 = baku.arg_f32("b6", 1.0)
    let b7 = baku.arg_f32("b7", -1.0)
    let b8 = baku.arg_f32("b8", 1.0)
    let c0 = baku.arg_f32("c0", 0.0)
    let c1 = baku.arg_f32("c1", 0.0)
    let c2 = baku.arg_f32("c2", 0.0)
    let c3 = baku.arg_f32("c3", 0.0)
    let c4 = baku.arg_f32("c4", 0.0)
    let c5 = baku.arg_f32("c5", 0.0)
    let c6 = baku.arg_f32("c6", -1.0)
    let c7 = baku.arg_f32("c7", -1.0)
    let c8 = baku.arg_f32("c8", -1.0)
    let a = s.box("A", 1.0, 1.0, 1.0)?.at(a0, a1, a2)?.rot(a3, a4, a5)?.scale(a6, a7, a8)?
    let b = s.box("B", 1.0, 1.0, 1.0)?.at(b0, b1, b2)?.rot(b3, b4, b5)?.scale(b6, b7, b8)?
    let _ = b.parent(a)?
    let c = s.box("C", 1.0, 1.0, 1.0)?.at(c0, c1, c2)?.rot(c3, c4, c5)?.scale(c6, c7, c8)?
    let _ = c.parent(b)?
}
"#;

const MIRRORED_SHEAR_TETRA_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p = s.mesh("P", [0.0,0.0,0.0, 2.0,0.0,0.0, 0.0,1.5,0.0, 0.0,0.0,1.0], [0u32,2u32,1u32, 0u32,1u32,3u32, 1u32,2u32,3u32, 2u32,0u32,3u32])?.at(0.5,-1.0,0.25)?.rot(0.3,-0.2,0.55)?.scale(-2.0,1.5,0.75)?
    let c = s.mesh("C", [0.0,0.0,0.0, 2.0,0.0,0.0, 0.0,1.5,0.0, 0.0,0.0,1.0], [0u32,2u32,1u32, 0u32,1u32,3u32, 1u32,2u32,3u32, 2u32,0u32,3u32])?.at(0.25,0.5,-0.1)?.rot(0.65,0.25,-0.35)?.scale(1.2,2.0,0.8)?
    let _ = c.parent(p)?
}
"#;

const SAVE3_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let path = baku.arg_str("save", "shear.blend")
    let a = s.box("A", 1.0, 1.0, 1.0)?.at(1.0,2.0,3.0)?.rot(0.2,-0.3,0.4)?.scale(3.0,0.5,2.0)?
    let b = s.box("B", 1.0, 1.0, 1.0)?.at(0.5,0.0,0.0)?.rot(0.7,0.2,-0.5)?.scale(1.5,2.0,0.75)?
    let c = s.box("C", 1.0, 1.0, 1.0)?.at(0.0,-0.4,0.25)?.rot(-0.4,0.9,0.3)?.scale(0.5,3.0,1.25)?
    let _ = b.parent(a)?
    let _ = c.parent(b)?
    s.save_blend_current(path)?
}
"#;

const TETRA_GLB_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p = s.box("P", 1.0, 1.0, 1.0)?.at(0.2,-0.3,0.5)?.rot(0.35,0.15,-0.4)?.scale(2.0,0.6,1.4)?
    let t = s.mesh("T", [0.0,0.0,0.0, 1.0,0.0,0.0, 0.0,1.5,0.0, 0.0,0.0,2.0], [0u32,2u32,1u32, 0u32,1u32,3u32, 1u32,2u32,3u32, 2u32,0u32,3u32])?.at(0.1,0.2,-0.1)?.rot(0.5,-0.35,0.25)?.scale(1.0,1.2,0.8)?
    let _ = t.parent(p)?
}
"#;

const MIRROR_VALIDATE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let paint = s.material("Paint", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box("Mirror", 1.0, 1.0, 1.0)?.at(-2.0,0.0,0.5)?.scale(-1.5,2.0,1.0)?.mat(paint)?
    let _ = s.box("Single", 1.0, 1.0, 1.0)?.at(0.0,0.0,0.5)?.scale(-1.0,1.0,1.0)?.mat(paint)?
    let _ = s.box("Triple", 1.0, 1.0, 1.0)?.at(2.0,0.0,0.5)?.scale(-1.0,-1.0,-1.0)?.mat(paint)?
    let _ = s.light(baku.point(500.0, 0.2).at(0.0,0.0,4.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0,-6.0,3.0).look_at(0.0,0.0,0.5) })?
}
"#;

const MIRROR_TARGET_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let paint = s.material("Paint", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.plane("Floor", 10.0, 10.0)?.at(0.0,0.0,0.0)?.mat(paint)?
    let _ = s.box("Single", 1.0, 1.0, 1.0)?.at(0.0,0.0,0.5)?.scale(-1.0,1.0,1.0)?.mat(paint)?
    let _ = s.light(baku.point(500.0, 0.2).at(0.0,0.0,4.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0,-6.0,3.0).look_at(0.0,0.0,0.5) })?
}
"#;

const MIRRORED_SUPPORT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let paint = s.material("Paint", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box("Floor", 10.0, 10.0, 0.5)?.at(0.0,0.0,-0.25)?.scale(-1.5,1.0,1.0)?.mat(paint)?
    let _ = s.box("Cube", 1.0, 1.0, 1.0)?.at(0.0,0.0,0.5)?.mat(paint)?
    let _ = s.light(baku.point(500.0, 0.2).at(0.0,0.0,4.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0,-6.0,3.0).look_at(0.0,0.0,0.5) })?
}
"#;

const RENDER_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    s.sky(0.05, 0.06, 0.08)?
    let m = s.material("Clay", baku.pbr(0.8, 0.4, 0.25, 0.0, 0.5))?
    let _ = s.light(baku.area(120.0, 2.0).at(0.0,-3.0,2.5).look_at(0.0,0.0,0.5))?
    let _ = s.box("Box", 1.0, 1.0, 1.0)?.at(0.0,0.0,0.5)?.scale(sx, sy, sz)?.mat(m)?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(35.0).at(0.0,-5.0,1.2).look_at(0.0,0.0,0.5) })?
}
"#;

type Trs = ((f32, f32, f32), (f32, f32, f32), (f32, f32, f32));
type DecodedTrs = ([f64; 3], [f64; 3], [f64; 3]);

fn r4(value: f32) -> f64 {
    (f64::from(value) * 1e4).round() / 1e4
}

fn decode_trs(trs: &Trs) -> DecodedTrs {
    (
        [r4(trs.0.0), r4(trs.0.1), r4(trs.0.2)],
        [r4(trs.1.0), r4(trs.1.1), r4(trs.1.2)],
        [r4(trs.2.0), r4(trs.2.1), r4(trs.2.2)],
    )
}

fn transform_args(prefixes: &[&str], trs_list: &[DecodedTrs]) -> Vec<(String, String)> {
    let mut args = Vec::with_capacity(prefixes.len() * 9);
    for (prefix, (loc, rot, scale)) in prefixes.iter().zip(trs_list.iter()) {
        let values = [
            loc[0], loc[1], loc[2], rot[0], rot[1], rot[2], scale[0], scale[1], scale[2],
        ];
        for (index, value) in values.into_iter().enumerate() {
            args.push(arg_f(&format!("{prefix}{index}"), value));
        }
    }
    args
}

fn inspect_rows(sb: &Sandbox, session: &str, names: &[&str], prop: &str) -> Value {
    rpc_ok(
        sb,
        session,
        "scene.object_inspect",
        json!({ "objects": names, "frames": [1] }),
        prop,
    )
}

fn object_row<'a>(rows: &'a Value, name: &str) -> &'a Value {
    find_object(&frame_row(rows, 1)["objects"], name)
}

fn col_dots(m: &DMat4) -> [f64; 3] {
    let x = m.x_axis.truncate();
    let y = m.y_axis.truncate();
    let z = m.z_axis.truncate();
    [x.dot(y), x.dot(z), y.dot(z)]
}

fn det3(m: &DMat4) -> f64 {
    let x = m.x_axis.truncate();
    let y = m.y_axis.truncate();
    let z = m.z_axis.truncate();
    x.dot(y.cross(z))
}

fn max_normalized_dot(m: &DMat4) -> f64 {
    let cols = [m.x_axis.truncate(), m.y_axis.truncate(), m.z_axis.truncate()];
    let mut best = 0.0f64;
    for (i, j) in [(0usize, 1usize), (0, 2), (1, 2)] {
        let denom = cols[i].length() * cols[j].length();
        if denom > 0.0 {
            best = best.max(cols[i].dot(cols[j]).abs() / denom);
        }
    }
    best
}

fn assert_rows_oracle(prop: &str, rows: &Value, name: &str, want: &DMat4, tol: f64) -> DMat4 {
    let row = object_row(rows, name);
    let got = crate::common::json_mat4_row_major(
        prop,
        &format!("{name}.matrix_world"),
        &row["matrix_world"],
    );
    dmat4_near(prop, &format!("{name}.matrix_world"), &got, want, tol);
    let want_dots = col_dots(want);
    let got_dots = col_dots(&got);
    for (index, (g, w)) in got_dots.iter().zip(want_dots.iter()).enumerate() {
        near(
            prop,
            &format!("{name}.col_dot[{index}]"),
            *g,
            *w,
            5e-4,
        );
    }
    got
}

fn assert_row_bbox(prop: &str, name: &str, row: &Value, w: &DMat4, tol: f64) {
    let (want_min, want_max) = world_aabb_dmat4([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], w);
    vec3_near(
        prop,
        &format!("{name}.world_bbox.min"),
        json_vec3(&row["world_bbox"]["min"]),
        want_min,
        tol,
    );
    vec3_near(
        prop,
        &format!("{name}.world_bbox.max"),
        json_vec3(&row["world_bbox"]["max"]),
        want_max,
        tol,
    );
}

fn assert_rows_scale_convention(prop: &str, what: &str, m: &DMat4, row: &Value) {
    let scale = json_vec3(&row["scale"]);
    let det = det3(m);
    let cols = [m.x_axis.truncate(), m.y_axis.truncate(), m.z_axis.truncate()];
    for (axis, col) in cols.iter().enumerate() {
        let want_norm = col.length();
        near(
            prop,
            &format!("{what}.scale[{axis}] magnitude"),
            scale[axis].abs(),
            want_norm,
            2e-3,
        );
        if det < 0.0 {
            assert!(
                scale[axis] < 0.0,
                "{prop}: {what}: mirrored matrix must report negative scale[{axis}], got {}",
                scale[axis]
            );
        } else {
            assert!(
                scale[axis] > 0.0,
                "{prop}: {what}: positive-det matrix must report positive scale[{axis}], got {}",
                scale[axis]
            );
        }
    }
}

fn assert_cube_inspect(
    prop: &str,
    what: &str,
    inspect: &Value,
    w: &DMat4,
    want_volume: f64,
    rel: f64,
) {
    assert_eq!(
        inspect["watertight"].as_bool(),
        Some(true),
        "{prop}: {what}: not watertight: {inspect}"
    );
    assert_eq!(
        inspect["vertices"].as_u64(),
        Some(8),
        "{prop}: {what}: cube vertices: {inspect}"
    );
    assert_eq!(
        inspect["triangles"].as_u64(),
        Some(12),
        "{prop}: {what}: cube triangles: {inspect}"
    );
    assert_eq!(
        inspect["connected_components"].as_u64(),
        Some(1),
        "{prop}: {what}: cube components: {inspect}"
    );
    assert_eq!(
        inspect["boundary_edges"].as_u64(),
        Some(0),
        "{prop}: {what}: boundary edges: {inspect}"
    );
    assert_eq!(
        inspect["non_manifold_edges"].as_u64(),
        Some(0),
        "{prop}: {what}: non-manifold edges: {inspect}"
    );
    let vol = json_num(&inspect["signed_volume"]);
    assert!(vol > 0.0, "{prop}: {what}: signed_volume must be positive: {inspect}");
    near_rel(
        prop,
        &format!("{what}.signed_volume"),
        vol,
        want_volume,
        rel,
        1e-4,
    );
    let (mn, mx) = world_aabb_dmat4([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], w);
    bounds_near_inspect(prop, what, inspect, mn, mx, 2e-3);
}

fn transform_points(w: &DMat4, points: &[[f64; 3]]) -> Vec<[f64; 3]> {
    points
        .iter()
        .map(|p| w.transform_point3(DVec3::from_array(*p)).to_array())
        .collect()
}

fn points_aabb(points: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut mn = points[0];
    let mut mx = points[0];
    for p in &points[1..] {
        for axis in 0..3 {
            mn[axis] = mn[axis].min(p[axis]);
            mx[axis] = mx[axis].max(p[axis]);
        }
    }
    (mn, mx)
}

fn yup_point(p: [f64; 3]) -> [f64; 3] {
    [p[0], p[2], -p[1]]
}

fn yup_bounds(mn: [f64; 3], mx: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    (
        [mn[0], mn[2], -mx[1]],
        [mx[0], mx[2], -mn[1]],
    )
}

fn unique_positions(points: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let mut unique: Vec<[f64; 3]> = Vec::new();
    for &p in points {
        if !unique.iter().any(|&q| dist3(p, q) < 1e-5) {
            unique.push(p);
        }
    }
    unique
}

fn assert_point_set(prop: &str, what: &str, got: &[[f64; 3]], want: &[[f64; 3]], eps: f64) {
    let unique = unique_positions(got);
    assert_eq!(
        unique.len(),
        want.len(),
        "{prop}: {what}: unique vertex count mismatch: got {unique:?}, want {want:?}"
    );
    for w in want {
        let best = unique
            .iter()
            .map(|&g| dist3(g, *w))
            .fold(f64::INFINITY, f64::min);
        near(prop, &format!("{what}.vertex_near"), best, 0.0, eps);
    }
    for g in &unique {
        let best = want
            .iter()
            .map(|&w| dist3(*g, w))
            .fold(f64::INFINITY, f64::min);
        near(prop, &format!("{what}.vertex_extra"), best, 0.0, eps);
    }
}

fn assert_mesh_normals(prop: &str, what: &str, mesh: &TriMesh) {
    assert!(mesh.all_finite(), "{prop}: {what}: non-finite mesh");
    if mesh.normals.is_empty() {
        return;
    }
    assert_eq!(
        mesh.normals.len(),
        mesh.positions.len(),
        "{prop}: {what}: normal count mismatch"
    );
    assert!(
        mesh.unit_normals_ok(1e-3),
        "{prop}: {what}: non-unit normals"
    );
    for &[i0, i1, i2] in &mesh.indices {
        let p0 = DVec3::from_array(mesh.positions[i0 as usize]);
        let p1 = DVec3::from_array(mesh.positions[i1 as usize]);
        let p2 = DVec3::from_array(mesh.positions[i2 as usize]);
        let geo = (p1 - p0).cross(p2 - p0);
        if geo.length() <= 1e-12 {
            continue;
        }
        let gn = geo.normalize();
        for idx in [i0, i1, i2] {
            let normal = DVec3::from_array(mesh.normals[idx as usize]);
            assert!(
                normal.dot(gn) >= 0.5,
                "{prop}: {what}: stored normal not aligned with outward winding: {} vs {}",
                normal,
                gn
            );
        }
    }
}

fn assert_exported_mesh(
    prop: &str,
    what: &str,
    mesh: &TriMesh,
    want_volume: f64,
    want_min: [f64; 3],
    want_max: [f64; 3],
) {
    assert!(mesh.all_finite(), "{prop}: {what}: non-finite exported mesh");
    let welded = mesh.welded(1e-5);
    assert!(
        welded.is_watertight_closed(),
        "{prop}: {what}: exported mesh not closed: {:?}",
        welded.edge_stats()
    );
    let volume = mesh.signed_volume();
    assert!(
        volume > 0.0,
        "{prop}: {what}: exported signed_volume not positive: {volume}"
    );
    near_rel(
        prop,
        &format!("{what}.signed_volume"),
        volume,
        want_volume,
        3e-3,
        1e-4,
    );
    let (mn, mx) = mesh
        .bounds()
        .unwrap_or_else(|| panic!("{prop}: {what}: exported mesh has no bounds"));
    vec3_near(prop, &format!("{what}.bounds.min"), mn, want_min, 2e-3);
    vec3_near(prop, &format!("{what}.bounds.max"), mx, want_max, 2e-3);
    if !mesh.normals.is_empty() {
        assert!(
            mesh.unit_normals_ok(1e-3),
            "{prop}: {what}: non-unit exported normals"
        );
    }
}

fn glb_node_mesh(info: &GlbInfo, name: &str) -> TriMesh {
    let node = info.json["nodes"]
        .as_array()
        .and_then(|nodes| nodes.iter().find(|node| node["name"].as_str() == Some(name)))
        .unwrap_or_else(|| panic!("GLB node {name} missing"));
    let mesh_idx = node["mesh"]
        .as_u64()
        .unwrap_or_else(|| panic!("GLB node {name} has no mesh"))
        as usize;
    info.extract_mesh(mesh_idx).expect("extract GLB mesh")
}

fn cube_corners() -> [[f64; 3]; 8] {
    let mut out = [[0.0f64; 3]; 8];
    let mut index = 0usize;
    for x in [-0.5f64, 0.5] {
        for y in [-0.5f64, 0.5] {
            for z in [-0.5f64, 0.5] {
                out[index] = [x, y, z];
                index += 1;
            }
        }
    }
    out
}

fn diff_stats(a: &ImageStats, b: &ImageStats) -> (f64, f64) {
    assert_eq!(
        (a.width, a.height),
        (b.width, b.height),
        "image size mismatch"
    );
    let mut sum = 0.0f64;
    let mut changed = 0usize;
    for (pa, pb) in a.rgba.as_chunks::<4>().0.iter().zip(b.rgba.as_chunks::<4>().0.iter()) {
        let mut pixel_changed = false;
        for (ca, cb) in pa.iter().zip(pb.iter()) {
            let d = f64::from(ca.abs_diff(*cb));
            if d > 0.0 {
                pixel_changed = true;
            }
            sum += d;
        }
        if pixel_changed {
            changed += 1;
        }
    }
    let pixels = (a.width as usize) * (a.height as usize);
    let mae = sum / (pixels as f64 * 4.0);
    let changed_frac = changed as f64 / pixels as f64;
    (mae, changed_frac)
}

// ---------------------------------------------------------------------------
// P-BB-06D-S02-1: 4-level sheared chain invariants (dots, det, volume, detail)
// ---------------------------------------------------------------------------

#[test]
fn t06d_s02_shear_four_level_chain_invariants() {
    let prop = "P-BB-06D-S02-1";
    let sb = Sandbox::new("t06-s02-1").expect("sandbox");
    let a = ([1.0, 2.0, 3.0], [0.2, -0.3, 0.4], [3.0, 0.5, 2.0]);
    let b = ([0.5, 0.0, 0.0], [0.7, 0.2, -0.5], [1.5, 2.0, 0.75]);
    let c = ([0.0, -0.4, 0.25], [-0.4, 0.9, 0.3], [0.5, 3.0, 1.25]);
    let d = ([0.0, 0.25, 0.0], [0.1, -0.2, 0.6], [2.0, 0.25, 1.0]);
    let args = transform_args(&["a", "b", "c", "d"], &[a, b, c, d]);
    run_blood(&sb, "s", SHEAR4_SCRIPT, true, &args, prop);

    let la = local_trs_dmat4(a.0, a.1, a.2);
    let lb = local_trs_dmat4(b.0, b.1, b.2);
    let lc = local_trs_dmat4(c.0, c.1, c.2);
    let ld = local_trs_dmat4(d.0, d.1, d.2);
    let wa = la;
    let wb = wa * lb;
    let wc = wb * lc;
    let wd = wc * ld;
    dmat4_near(prop, "oracle WB", &wb, &(wa * lb), 1e-4);
    dmat4_near(prop, "oracle WC", &wc, &(wb * lc), 1e-4);
    dmat4_near(prop, "oracle WD", &wd, &(wc * ld), 1e-4);

    let rows = inspect_rows(&sb, "s", &["A", "B", "C", "D"], prop);
    let worlds = [("A", wa), ("B", wb), ("C", wc), ("D", wd)];
    let expected_det = [3.0, 6.75, 12.65625, 6.328_125];
    for ((name, w), want_det) in worlds.iter().zip(expected_det.iter()) {
        let got = assert_rows_oracle(prop, &rows, name, w, 1e-3);
        let row = object_row(&rows, name);
        let det = det3(&got);
        near_rel(prop, &format!("{name}.det"), det, *want_det, 1e-3, 1e-5);
        if *name != "A" {
            let shear = max_normalized_dot(&got);
            assert!(
                shear > 0.05,
                "{prop}: {name}: chain must be genuinely sheared, max normalized col dot {shear}"
            );
            near(prop, &format!("{name}.oracle shear"), shear, max_normalized_dot(w), 5e-4);
        }
        assert_row_bbox(prop, name, row, w, 2e-3);
        let inspect = inspect_mesh(&sb, "s", name, prop);
        assert_cube_inspect(prop, name, &inspect, w, det.abs(), 2e-3);
    }

    // Rows local fields and world location agree with the authored chain.
    for (name, (loc, rot, scale)) in [("A", a), ("B", b), ("C", c), ("D", d)] {
        let row = object_row(&rows, name);
        vec3_near(prop, &format!("{name}.local_location"), json_vec3(&row["local_location"]), loc, 5e-4);
        vec3_near(prop, &format!("{name}.local_rotation"), json_vec3(&row["local_rotation_euler"]), rot, 5e-4);
        vec3_near(prop, &format!("{name}.local_scale"), json_vec3(&row["local_scale"]), scale, 5e-4);
    }

    // Detail mode for C agrees with rows and mesh.inspect.
    let detail = inspect_object(&sb, "s", "C", prop);
    let detail_matrix = crate::common::json_mat4_row_major(prop, "C.detail.world_matrix", &detail["world_matrix"]);
    let rows_c = crate::common::json_mat4_row_major(prop, "C.rows.matrix_world", &object_row(&rows, "C")["matrix_world"]);
    dmat4_near(prop, "C detail vs rows world matrix", &detail_matrix, &rows_c, 1e-4);
    dmat4_near(prop, "C detail vs oracle", &detail_matrix, &wc, 1e-3);
    let detail_bbox_min = json_vec3(&detail["world_bbox"]["min"]);
    let detail_bbox_max = json_vec3(&detail["world_bbox"]["max"]);
    let mesh_c = inspect_mesh(&sb, "s", "C", prop);
    vec3_near(prop, "C detail vs mesh bbox min", detail_bbox_min, json_vec3(&mesh_c["bbox"]["min"]), 1e-3);
    vec3_near(prop, "C detail vs mesh bbox max", detail_bbox_max, json_vec3(&mesh_c["bbox"]["max"]), 1e-3);
    vec3_near(prop, "C detail transform.location", json_vec3(&detail["transform"]["location"]), c.0, 5e-4);
    vec3_near(prop, "C detail transform.rotation_euler", json_vec3(&detail["transform"]["rotation_euler"]), c.1, 5e-4);
    vec3_near(prop, "C detail transform.scale", json_vec3(&detail["transform"]["scale"]), c.2, 5e-4);
}

// ---------------------------------------------------------------------------
// P-BB-06D-S02-2: PBT over random 4-level sheared chains
// ---------------------------------------------------------------------------

#[test]
fn t06d_s02_shear_chain_pbt() {
    let prop = "P-BB-06D-S02-2";
    let sb = Sandbox::new("t06-s02-2").expect("sandbox");
    let trs_a = gens::tuple((
        gens::tuple((gens::f32_range(-2.0..=2.0), gens::f32_range(-2.0..=2.0), gens::f32_range(-2.0..=2.0))),
        gens::tuple((gens::f32_range(-1.2..=1.2), gens::f32_range(-1.2..=1.2), gens::f32_range(-1.2..=1.2))),
        gens::tuple((gens::f32_range(0.5..=1.0), gens::f32_range(1.5..=2.5), gens::f32_range(0.5..=1.5))),
    ));
    let trs_b = gens::tuple((
        gens::tuple((gens::f32_range(-2.0..=2.0), gens::f32_range(-2.0..=2.0), gens::f32_range(-2.0..=2.0))),
        gens::tuple((gens::f32_range(-1.2..=1.2), gens::f32_range(-1.2..=1.2), gens::f32_range(-1.2..=1.2))),
        gens::tuple((gens::f32_range(0.5..=2.0), gens::f32_range(0.5..=2.0), gens::f32_range(0.5..=2.0))),
    ));
    let trs_c = gens::tuple((
        gens::tuple((gens::f32_range(-2.0..=2.0), gens::f32_range(-2.0..=2.0), gens::f32_range(-2.0..=2.0))),
        gens::tuple((gens::f32_range(-1.2..=1.2), gens::f32_range(-1.2..=1.2), gens::f32_range(-1.2..=1.2))),
        gens::tuple((gens::f32_range(1.5..=2.5), gens::f32_range(0.5..=1.2), gens::f32_range(1.0..=2.0))),
    ));
    let trs_d = gens::tuple((
        gens::tuple((gens::f32_range(-2.0..=2.0), gens::f32_range(-2.0..=2.0), gens::f32_range(-2.0..=2.0))),
        gens::tuple((gens::f32_range(-1.2..=1.2), gens::f32_range(-1.2..=1.2), gens::f32_range(-1.2..=1.2))),
        gens::tuple((gens::f32_range(0.5..=2.0), gens::f32_range(0.5..=2.0), gens::f32_range(0.5..=2.0))),
    ));
    bb_property(
        prop,
        6,
        gens::tuple((trs_a, trs_b, trs_c, trs_d)),
        |_cx, (sa, sbv, sc, sd)| {
            let a = decode_trs(&sa);
            let b = decode_trs(&sbv);
            let c = decode_trs(&sc);
            let d = decode_trs(&sd);
            let args = transform_args(&["a", "b", "c", "d"], &[a, b, c, d]);
            run_blood(&sb, "s", SHEAR4_SCRIPT, true, &args, prop);

            let la = local_trs_dmat4(a.0, a.1, a.2);
            let lb = local_trs_dmat4(b.0, b.1, b.2);
            let lc = local_trs_dmat4(c.0, c.1, c.2);
            let ld = local_trs_dmat4(d.0, d.1, d.2);
            let wa = la;
            let wb = wa * lb;
            let wc = wb * lc;
            let wd = wc * ld;
            let scale_product = |scale: [f64; 3]| scale[0] * scale[1] * scale[2];
            let chain_det = [
                scale_product(a.2),
                scale_product(a.2) * scale_product(b.2),
                scale_product(a.2) * scale_product(b.2) * scale_product(c.2),
                scale_product(a.2) * scale_product(b.2) * scale_product(c.2) * scale_product(d.2),
            ];

            let rows = inspect_rows(&sb, "s", &["A", "B", "C", "D"], prop);
            let worlds = [("A", wa), ("B", wb), ("C", wc), ("D", wd)];
            let mut max_det_d = 0.0f64;
            for (index, (name, w)) in worlds.iter().enumerate() {
                let got = assert_rows_oracle(prop, &rows, name, w, 1e-3);
                let det = det3(&got);
                near_rel(
                    prop,
                    &format!("{name}.det vs scale product"),
                    det,
                    chain_det[index],
                    2e-3,
                    1e-5,
                );
                near_rel(
                    prop,
                    &format!("{name}.det vs oracle"),
                    det,
                    det3(w),
                    1e-3,
                    1e-5,
                );
                assert_row_bbox(prop, name, object_row(&rows, name), w, 3e-3);
                if *name == "D" {
                    max_det_d = max_normalized_dot(&got);
                }
            }
            near(
                prop,
                "D oracle shear",
                max_det_d,
                max_normalized_dot(&wd),
                5e-4,
            );

            let mesh_d = inspect_mesh(&sb, "s", "D", prop);
            assert_cube_inspect(prop, "D", &mesh_d, &wd, det3(&wd).abs(), 4e-3);
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-06D-S02-3: PBT over negative-scale chains (1-neg, parent*child neg, 3-neg)
// ---------------------------------------------------------------------------

#[test]
fn t06d_s02_negative_scale_chain_pbt() {
    let prop = "P-BB-06D-S02-3";
    let sb = Sandbox::new("t06-s02-3").expect("sandbox");
    let trs_a = gens::tuple((
        gens::tuple((gens::f32_range(-2.0..=2.0), gens::f32_range(-2.0..=2.0), gens::f32_range(-2.0..=2.0))),
        gens::tuple((gens::f32_range(-1.0..=1.0), gens::f32_range(-1.0..=1.0), gens::f32_range(-1.0..=1.0))),
        gens::tuple((gens::f32_range(0.5..=1.8), gens::f32_range(0.5..=1.8), gens::f32_range(0.5..=1.8))),
    ));
    let trs_b = gens::tuple((
        gens::tuple((gens::f32_range(-2.0..=2.0), gens::f32_range(-2.0..=2.0), gens::f32_range(-2.0..=2.0))),
        gens::tuple((gens::f32_range(-1.0..=1.0), gens::f32_range(-1.0..=1.0), gens::f32_range(-1.0..=1.0))),
        gens::tuple((gens::f32_range(0.5..=1.8), gens::f32_range(0.5..=1.8), gens::f32_range(0.5..=1.8))),
    ));
    let trs_c = gens::tuple((
        gens::tuple((gens::f32_range(-2.0..=2.0), gens::f32_range(-2.0..=2.0), gens::f32_range(-2.0..=2.0))),
        gens::tuple((gens::f32_range(-1.0..=1.0), gens::f32_range(-1.0..=1.0), gens::f32_range(-1.0..=1.0))),
        gens::tuple((gens::f32_range(0.5..=1.8), gens::f32_range(0.5..=1.8), gens::f32_range(0.5..=1.8))),
    ));
    bb_property(
        prop,
        6,
        gens::tuple((trs_a, trs_b, trs_c)),
        |_cx, (sa, sbv, sc)| {
            let mut a = decode_trs(&sa);
            let mut b = decode_trs(&sbv);
            let mut c = decode_trs(&sc);
            a.2[0] = -a.2[0];
            b.2[1] = -b.2[1];
            c.2 = [-c.2[0], -c.2[1], -c.2[2]];
            let args = transform_args(&["a", "b", "c"], &[a, b, c]);
            run_blood(&sb, "s", NEG3_SCRIPT, true, &args, prop);

            let wa = local_trs_dmat4(a.0, a.1, a.2);
            let wb = wa * local_trs_dmat4(b.0, b.1, b.2);
            let wc = wb * local_trs_dmat4(c.0, c.1, c.2);
            let rows = inspect_rows(&sb, "s", &["A", "B", "C"], prop);
            let worlds = [("A", wa, true), ("B", wb, false), ("C", wc, true)];
            let locals = [a, b, c];
            for ((name, w, neg), local) in worlds.into_iter().zip(locals) {
                let got = assert_rows_oracle(prop, &rows, name, &w, 2e-3);
                let det = det3(&got);
                near_rel(prop, &format!("{name}.det"), det, det3(&w), 1e-3, 1e-5);
                assert_eq!(
                    det < 0.0,
                    neg,
                    "{prop}: {name}: determinant sign must be {neg}, det={det}"
                );
                let row = object_row(&rows, name);
                assert_rows_scale_convention(prop, name, &got, row);
                vec3_near(prop, &format!("{name}.local_location"), json_vec3(&row["local_location"]), local.0, 5e-4);
                vec3_near(prop, &format!("{name}.local_rotation"), json_vec3(&row["local_rotation_euler"]), local.1, 5e-4);
                vec3_near(prop, &format!("{name}.local_scale"), json_vec3(&row["local_scale"]), local.2, 5e-4);
                let inspect = inspect_mesh(&sb, "s", name, prop);
                assert_cube_inspect(prop, name, &inspect, &got, det.abs(), 3e-3);
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-06D-S02-4: mirrored parent shear on an asymmetric tetra + export handedness
// ---------------------------------------------------------------------------

#[test]
fn t06d_s02_mirrored_shear_tetra_convention() {
    let prop = "P-BB-06D-S02-4";
    let sb = Sandbox::new("t06-s02-4").expect("sandbox");
    run_blood(&sb, "s", MIRRORED_SHEAR_TETRA_SCRIPT, true, &[], prop);

    let p_loc = [0.5, -1.0, 0.25];
    let p_rot = [0.3, -0.2, 0.55];
    let p_scale = [-2.0, 1.5, 0.75];
    let c_loc = [0.25, 0.5, -0.1];
    let c_rot = [0.65, 0.25, -0.35];
    let c_scale = [1.2, 2.0, 0.8];
    let wp = local_trs_dmat4(p_loc, p_rot, p_scale);
    let wc = wp * local_trs_dmat4(c_loc, c_rot, c_scale);
    near_rel(prop, "wp det", det3(&wp), -2.25, 1e-6, 1e-9);
    near_rel(prop, "wc det", det3(&wc), -4.32, 1e-6, 1e-9);
    assert!(max_normalized_dot(&wp) < 1e-9);
    assert!(max_normalized_dot(&wc) > 0.05, "C must be sheared");

    let rows = inspect_rows(&sb, "s", &["P", "C"], prop);
    let local_tetra = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.5, 0.0],
        [0.0, 0.0, 1.0],
    ];
    for (name, w, loc, rot, scale, want_vol) in [
        ("P", wp, p_loc, p_rot, p_scale, 1.125),
        ("C", wc, c_loc, c_rot, c_scale, 2.16),
    ] {
        let got = assert_rows_oracle(prop, &rows, name, &w, 1e-3);
        let row = object_row(&rows, name);
        let det = det3(&got);
        assert!(det < 0.0, "{prop}: {name}: det must be negative, got {det}");
        near_rel(prop, &format!("{name}.det"), det, det3(&w), 1e-3, 1e-5);
        assert_rows_scale_convention(prop, name, &got, row);
        vec3_near(prop, &format!("{name}.local_location"), json_vec3(&row["local_location"]), loc, 5e-4);
        vec3_near(prop, &format!("{name}.local_rotation"), json_vec3(&row["local_rotation_euler"]), rot, 5e-4);
        vec3_near(prop, &format!("{name}.local_scale"), json_vec3(&row["local_scale"]), scale, 5e-4);
        let world_loc = [got.w_axis.x, got.w_axis.y, got.w_axis.z];
        vec3_near(prop, &format!("{name}.row.location"), json_vec3(&row["location"]), world_loc, 1e-4);

        let inspect = inspect_mesh(&sb, "s", name, prop);
        assert_eq!(inspect["watertight"].as_bool(), Some(true), "{prop}: {name}: watertight");
        assert_eq!(inspect["vertices"].as_u64(), Some(4), "{prop}: {name}: vertices");
        assert_eq!(inspect["triangles"].as_u64(), Some(4), "{prop}: {name}: triangles");
        assert_eq!(inspect["connected_components"].as_u64(), Some(1), "{prop}: {name}: components");
        assert_eq!(inspect["boundary_edges"].as_u64(), Some(0), "{prop}: {name}: boundary");
        assert_eq!(inspect["non_manifold_edges"].as_u64(), Some(0), "{prop}: {name}: non-manifold");
        let vol = json_num(&inspect["signed_volume"]);
        assert!(vol > 0.0, "{prop}: {name}: mirrored volume must be positive, got {vol}");
        near_rel(prop, &format!("{name}.signed_volume"), vol, want_vol, 1e-3, 1e-4);
        let world_pts = transform_points(&got, &local_tetra);
        let (mn, mx) = points_aabb(&world_pts);
        bounds_near_inspect(prop, name, &inspect, mn, mx, 1e-3);
    }

    // Mirrored P exported to GLB/OBJ must have positive outward winding.
    let (ymin, ymax) = {
        let p_pts = transform_points(&wp, &local_tetra);
        let (mn, mx) = points_aabb(&p_pts);
        yup_bounds(mn, mx)
    };
    let glb = export_glb_info(&sb, "s", &["P"], "mirror_p.glb", true, prop);
    let glb_mesh = glb_node_mesh(&glb, "P");
    assert_eq!(glb_mesh.indices.len(), 4, "{prop}: GLB tetra triangles");
    assert_exported_mesh(prop, "GLB P", &glb_mesh, 1.125, ymin, ymax);
    assert_mesh_normals(prop, "GLB P", &glb_mesh);

    let obj = export_obj_mesh(&sb, "s", &["P"], "mirror_p.obj", true, prop);
    assert_eq!(obj.indices.len(), 4, "{prop}: OBJ tetra triangles");
    assert_exported_mesh(prop, "OBJ P", &obj, 1.125, ymin, ymax);
}

// ---------------------------------------------------------------------------
// P-BB-06D-S02-5: shear save/reopen roundtrip + GLB/OBJ world baking + reimport
// ---------------------------------------------------------------------------

#[test]
fn t06d_s02_shear_save_reopen_and_exports() {
    let prop = "P-BB-06D-S02-5";
    let sb = Sandbox::new("t06-s02-5").expect("sandbox");
    run_blood(&sb, "s", SAVE3_SCRIPT, true, &[arg_s("save", "shear.blend")], prop);

    let a = ([1.0, 2.0, 3.0], [0.2, -0.3, 0.4], [3.0, 0.5, 2.0]);
    let b = ([0.5, 0.0, 0.0], [0.7, 0.2, -0.5], [1.5, 2.0, 0.75]);
    let c = ([0.0, -0.4, 0.25], [-0.4, 0.9, 0.3], [0.5, 3.0, 1.25]);
    let la = local_trs_dmat4(a.0, a.1, a.2);
    let lb = local_trs_dmat4(b.0, b.1, b.2);
    let lc = local_trs_dmat4(c.0, c.1, c.2);
    let wa = la;
    let wb = wa * lb;
    let wc = wb * lc;
    near_rel(prop, "wc det", det3(&wc), 12.656_25, 1e-6, 1e-9);
    assert!(max_normalized_dot(&wc) > 0.05, "C must be sheared");

    let before_rows = inspect_rows(&sb, "s", &["A", "B", "C"], prop);
    for (name, w) in [("A", wa), ("B", wb), ("C", wc)] {
        assert_rows_oracle(prop, &before_rows, name, &w, 1e-3);
    }
    let before_mesh = inspect_mesh(&sb, "s", "C", prop);
    let before_vol = json_num(&before_mesh["signed_volume"]);
    near_rel(prop, "C volume before", before_vol, 12.656_25, 1e-3, 1e-4);

    let blend_path = sb.path("shear.blend");
    assert!(blend_path.exists(), "{prop}: blend file missing");
    let opened = rpc_ok(
        &sb,
        "r",
        "session.open",
        json!({ "path": blend_path.to_string_lossy().into_owned() }),
        prop,
    );
    assert_eq!(opened["object_count"].as_u64(), Some(3), "{prop}: reopened object count");

    let after_rows = inspect_rows(&sb, "r", &["A", "B", "C"], prop);
    for (name, w) in [("A", wa), ("B", wb), ("C", wc)] {
        let before_row = object_row(&before_rows, name);
        let after_row = object_row(&after_rows, name);
        let before_m = crate::common::json_mat4_row_major(prop, "before matrix", &before_row["matrix_world"]);
        let after_m = crate::common::json_mat4_row_major(prop, "after matrix", &after_row["matrix_world"]);
        dmat4_near(prop, &format!("{name} reopen matrix"), &after_m, &before_m, 1e-4);
        dmat4_near(prop, &format!("{name} reopen oracle"), &after_m, &w, 1e-3);
        vec3_near(prop, &format!("{name} reopen local_location"), json_vec3(&after_row["local_location"]), json_vec3(&before_row["local_location"]), 1e-4);
        vec3_near(prop, &format!("{name} reopen local_scale"), json_vec3(&after_row["local_scale"]), json_vec3(&before_row["local_scale"]), 1e-4);
    }
    let after_c = crate::common::json_mat4_row_major(prop, "C reopened matrix", &object_row(&after_rows, "C")["matrix_world"]);
    let after_shear = max_normalized_dot(&after_c);
    assert!(after_shear > 0.05, "{prop}: reopened C still non-orthogonal, got {after_shear}");
    near(prop, "reopened C shear preserved", after_shear, max_normalized_dot(&wc), 1e-4);
    near_rel(prop, "reopened C det", det3(&after_c), 12.656_25, 1e-3, 1e-5);

    let after_mesh = inspect_mesh(&sb, "r", "C", prop);
    assert_cube_inspect(prop, "C reopened", &after_mesh, &wc, 12.656_25, 2e-3);
    near(prop, "C reopened volume preserved", json_num(&after_mesh["signed_volume"]), before_vol, 1e-4);
    vec3_near(prop, "C reopened bbox min", json_vec3(&after_mesh["bbox"]["min"]), json_vec3(&before_mesh["bbox"]["min"]), 1e-3);
    vec3_near(prop, "C reopened bbox max", json_vec3(&after_mesh["bbox"]["max"]), json_vec3(&before_mesh["bbox"]["max"]), 1e-3);

    // Export all three nodes to GLB from the reopened session.
    let glb_path = sb.path("shear.glb");
    let export = rpc_ok(
        &sb,
        "r",
        "export.glb",
        json!({ "path": glb_path.to_string_lossy().into_owned(), "objects": ["A", "B", "C"], "apply_modifiers": true }),
        prop,
    );
    let glb_len = fs::metadata(&glb_path).expect("glb metadata").len();
    assert_eq!(export["bytes"].as_u64(), Some(glb_len), "{prop}: export.glb bytes");
    assert_eq!(export["objects"].as_u64(), Some(3), "{prop}: export.glb object count");
    assert_eq!(export["triangles"].as_u64(), Some(36), "{prop}: export.glb triangles");
    assert_eq!(export["degenerate_tris"].as_u64(), Some(0), "{prop}: export.glb degenerate");
    assert_eq!(export["non_manifold_edges"].as_u64(), Some(0), "{prop}: export.glb non-manifold");

    let mut union_min = [f64::INFINITY; 3];
    let mut union_max = [f64::NEG_INFINITY; 3];
    for w in [&wa, &wb, &wc] {
        let (mn, mx) = world_aabb_dmat4([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], w);
        for axis in 0..3 {
            union_min[axis] = union_min[axis].min(mn[axis]);
            union_max[axis] = union_max[axis].max(mx[axis]);
        }
    }
    let (yup_min, yup_max) = yup_bounds(union_min, union_max);
    vec3_near(prop, "export.glb bounds_yup.min", json_vec3(&export["bounds_yup"]["min"]), yup_min, 2e-3);
    vec3_near(prop, "export.glb bounds_yup.max", json_vec3(&export["bounds_yup"]["max"]), yup_max, 2e-3);
    let want_size = [
        yup_max[0] - yup_min[0],
        yup_max[1] - yup_min[1],
        yup_max[2] - yup_min[2],
    ];
    vec3_near(prop, "export.glb bounds_yup.size", json_vec3(&export["bounds_yup"]["size"]), want_size, 2e-3);

    let glb = read_glb(&glb_path).expect("read_glb");
    let corners = cube_corners();
    for (name, w) in [("A", &wa), ("B", &wb), ("C", &wc)] {
        let mesh = glb_node_mesh(&glb, name);
        assert_eq!(mesh.indices.len(), 12, "{prop}: {name}: GLB cube triangles");
        let (mn, mx) = world_aabb_dmat4([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], w);
        let (node_min, node_max) = yup_bounds(mn, mx);
        assert_exported_mesh(prop, &format!("GLB {name}"), &mesh, det3(w).abs(), node_min, node_max);
        assert_mesh_normals(prop, &format!("GLB {name}"), &mesh);
        let want_points: Vec<[f64; 3]> = transform_points(w, &corners)
            .into_iter()
            .map(yup_point)
            .collect();
        assert_point_set(prop, &format!("GLB {name}"), &mesh.positions, &want_points, 2e-3);
    }

    // OBJ export of C uses the same Y-up world-baked geometry.
    let obj = export_obj_mesh(&sb, "r", &["C"], "shear_c.obj", true, prop);
    assert_eq!(obj.indices.len(), 12, "{prop}: OBJ C triangles");
    let (c_min, c_max) = world_aabb_dmat4([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], &wc);
    let (obj_min, obj_max) = yup_bounds(c_min, c_max);
    assert_exported_mesh(prop, "OBJ C", &obj, 12.656_25, obj_min, obj_max);

    // Reimport the GLB into a fresh scene: world geometry preserved, object baked to identity.
    let _ = rpc_ok(&sb, "i", "asset.import", json!({ "path": glb_path.to_string_lossy().into_owned() }), prop);
    let imported_rows = inspect_rows(&sb, "i", &["C"], prop);
    let imported_matrix = crate::common::json_mat4_row_major(prop, "imported C matrix", &object_row(&imported_rows, "C")["matrix_world"]);
    dmat4_near(prop, "imported C matrix identity", &imported_matrix, &DMat4::IDENTITY, 1e-3);
    let imported_mesh = inspect_mesh(&sb, "i", "C", prop);
    near_rel(prop, "imported C volume", json_num(&imported_mesh["signed_volume"]), 12.656_25, 2e-3, 1e-4);
    bounds_near_inspect(prop, "imported C", &imported_mesh, c_min, c_max, 2e-3);
}

// ---------------------------------------------------------------------------
// P-BB-06D-S02-6: asymmetric tetra world vertices (mesh.inspect + GLB POSITION)
// ---------------------------------------------------------------------------

#[test]
fn t06d_s02_asymmetric_tetra_world_vertices_glb() {
    let prop = "P-BB-06D-S02-6";
    let sb = Sandbox::new("t06-s02-6").expect("sandbox");
    run_blood(&sb, "s", TETRA_GLB_SCRIPT, true, &[], prop);

    let p_loc = [0.2, -0.3, 0.5];
    let p_rot = [0.35, 0.15, -0.4];
    let p_scale = [2.0, 0.6, 1.4];
    let t_loc = [0.1, 0.2, -0.1];
    let t_rot = [0.5, -0.35, 0.25];
    let t_scale = [1.0, 1.2, 0.8];
    let wp = local_trs_dmat4(p_loc, p_rot, p_scale);
    let wt = wp * local_trs_dmat4(t_loc, t_rot, t_scale);
    near_rel(prop, "wt det", det3(&wt), 1.6128, 1e-5, 1e-9);
    assert!(max_normalized_dot(&wt) > 0.05, "T must be sheared");

    let rows = inspect_rows(&sb, "s", &["P", "T"], prop);
    assert_rows_oracle(prop, &rows, "P", &wp, 1e-3);
    let got_t = assert_rows_oracle(prop, &rows, "T", &wt, 1e-3);
    near_rel(prop, "T det", det3(&got_t), 1.6128, 1e-3, 1e-5);

    let local_tetra = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.5, 0.0],
        [0.0, 0.0, 2.0],
    ];
    let world_pts = transform_points(&wt, &local_tetra);
    let (mn, mx) = points_aabb(&world_pts);
    let inspect = inspect_mesh(&sb, "s", "T", prop);
    assert_eq!(inspect["watertight"].as_bool(), Some(true), "{prop}: T watertight");
    assert_eq!(inspect["vertices"].as_u64(), Some(4), "{prop}: T vertices");
    assert_eq!(inspect["triangles"].as_u64(), Some(4), "{prop}: T triangles");
    assert_eq!(inspect["connected_components"].as_u64(), Some(1), "{prop}: T components");
    assert_eq!(inspect["boundary_edges"].as_u64(), Some(0), "{prop}: T boundary");
    assert_eq!(inspect["non_manifold_edges"].as_u64(), Some(0), "{prop}: T non-manifold");
    let vol = json_num(&inspect["signed_volume"]);
    near_rel(prop, "T signed_volume", vol, 0.5 * det3(&wt).abs(), 1e-3, 1e-4);
    bounds_near_inspect(prop, "T", &inspect, mn, mx, 1e-3);

    let glb = export_glb_info(&sb, "s", &["T"], "tetra.glb", true, prop);
    let mesh = glb_node_mesh(&glb, "T");
    assert!(mesh.all_finite(), "{prop}: GLB T non-finite");
    assert_eq!(mesh.indices.len(), 4, "{prop}: GLB T triangles");
    let want_points: Vec<[f64; 3]> = world_pts.into_iter().map(yup_point).collect();
    assert_point_set(prop, "GLB T", &mesh.positions, &want_points, 2e-3);
    assert_mesh_normals(prop, "GLB T", &mesh);
    let (yup_min, yup_max) = yup_bounds(mn, mx);
    let (got_min, got_max) = mesh.bounds().expect("GLB T bounds");
    vec3_near(prop, "GLB T bbox min", got_min, yup_min, 2e-3);
    vec3_near(prop, "GLB T bbox max", got_max, yup_max, 2e-3);
}

// ---------------------------------------------------------------------------
// P-BB-06D-S02-7: negative-scale mesh.inspect, scene.validate, lint, target
// ---------------------------------------------------------------------------

#[test]
fn t06d_s02_negative_scale_validate_lint_targets() {
    let prop = "P-BB-06D-S02-7";
    let sb = Sandbox::new("t06-s02-7").expect("sandbox");
    run_blood(&sb, "s", MIRROR_VALIDATE_SCRIPT, true, &[], prop);

    type ShearCase = (&'static str, [f64; 3], [f64; 3], [f64; 3], f64);
    let cases: [ShearCase; 3] = [
        ("Mirror", [-2.75, -1.0, 0.0], [-1.25, 1.0, 1.0], [-0.75, 1.0, 0.5], 3.0),
        ("Single", [-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], [0.0, 0.0, 0.5], 1.0),
        ("Triple", [1.5, -0.5, 0.0], [2.5, 0.5, 1.0], [0.0, 0.0, 0.5], 1.0),
    ];
    for (name, want_min, want_max, _center, want_vol) in cases {
        let inspect = inspect_mesh(&sb, "s", name, prop);
        assert_eq!(inspect["watertight"].as_bool(), Some(true), "{prop}: {name}: watertight");
        assert_eq!(inspect["boundary_edges"].as_u64(), Some(0), "{prop}: {name}: boundary");
        assert_eq!(inspect["non_manifold_edges"].as_u64(), Some(0), "{prop}: {name}: non-manifold");
        let vol = json_num(&inspect["signed_volume"]);
        assert!(vol > 0.0, "{prop}: {name}: signed volume must be positive, got {vol}");
        near(prop, &format!("{name}.signed_volume"), vol, want_vol, 1e-3);
        bounds_near_inspect(prop, name, &inspect, want_min, want_max, 1e-3);
    }

    let validate = rpc_ok(&sb, "s", "scene.validate", json!({}), prop);
    assert_eq!(validate["ok"], true, "{prop}: clean mirrored scene must validate: {validate}");
    assert_eq!(validate["error_count"], 0, "{prop}: validate error_count: {validate}");
    let issues = validate["issues"].as_array().cloned().unwrap_or_default();
    for issue in &issues {
        assert_ne!(
            issue["code"].as_str(),
            Some("zero_scale"),
            "{prop}: negative scale must not be flagged as zero_scale: {issue}"
        );
    }

    let lint = rpc_ok(&sb, "s", "scene.lint", json!({ "include_static": true }), prop);
    assert_eq!(lint["errors"], 0, "{prop}: lint errors on mirrored boxes: {lint}");
    assert_eq!(lint["warnings"], 0, "{prop}: lint warnings on mirrored boxes: {lint}");
    assert!(
        lint["findings"].as_array().is_none_or(Vec::is_empty),
        "{prop}: mirrored boxes must not produce lint findings: {lint}"
    );

    // Mirrored subject resting on an unmirrored support works.
    run_blood(&sb, "s", MIRROR_TARGET_SCRIPT, true, &[], prop);
    let targeted = rpc_ok(
        &sb,
        "s",
        "scene.validate",
        json!({ "targets": [{ "subject": "Single", "support": "Floor" }] }),
        prop,
    );
    assert_eq!(targeted["ok"], true, "{prop}: target validate ok: {targeted}");
    let target = &targeted["targets"][0];
    assert_eq!(target["state"], "resting", "{prop}: mirrored subject resting: {target}");
    near(prop, "target clearance", json_num(&target["clearance"]), 0.0, 1e-6);
    near(prop, "target penetration", json_num(&target["penetration"]), 0.0, 1e-6);
    near(prop, "target tolerance", json_num(&target["tolerance"]), 0.001, 1e-9);
    near(prop, "target support_hit_ratio", json_num(&target["support_hit_ratio"]), 1.0, 1e-6);
    near(prop, "target contact_ratio", json_num(&target["contact_ratio"]), 1.0, 1e-6);
}

// ---------------------------------------------------------------------------
// P-BB-06D-S02-8: isolated suspected scene.validate mirrored-support bug
// ---------------------------------------------------------------------------

#[test]
fn t06d_s02_mirrored_support_target_isolated() {
    let prop = "P-BB-06D-S02-8";
    let sb = Sandbox::new("t06-s02-8").expect("sandbox");
    run_blood(&sb, "s", MIRRORED_SUPPORT_SCRIPT, true, &[], prop);
    let validate = rpc_ok(
        &sb,
        "s",
        "scene.validate",
        json!({ "targets": [{ "subject": "Cube", "support": "Floor" }] }),
        prop,
    );
    let target = &validate["targets"][0];
    assert_eq!(
        target["state"], "resting",
        "{prop}: a closed mirrored support must still classify a resting cube as resting: {validate}"
    );
    near(prop, "mirrored support clearance", json_num(&target["clearance"]), 0.0, 1e-6);
    near(prop, "mirrored support penetration", json_num(&target["penetration"]), 0.0, 1e-6);
    near(prop, "mirrored support hit ratio", json_num(&target["support_hit_ratio"]), 1.0, 1e-6);
}

// ---------------------------------------------------------------------------
// P-BB-06D-S02-9: negative-scale Workbench PNG and Cycles CPU EXR parity
// ---------------------------------------------------------------------------

#[test]
fn t06d_s02_negative_scale_render_parity() {
    let prop = "P-BB-06D-S02-9";
    let sb = Sandbox::new("t06-s02-9").expect("sandbox");

    let args_pos = [arg_f("sx", 1.0), arg_f("sy", 1.0), arg_f("sz", 1.0)];
    let args_mx = [arg_f("sx", -1.0), arg_f("sy", 1.0), arg_f("sz", 1.0)];
    let args_tn = [arg_f("sx", -1.0), arg_f("sy", -1.0), arg_f("sz", -1.0)];

    run_blood(&sb, "s", RENDER_SCRIPT, true, &args_pos, prop);
    let (_, wb_pos) = render_workbench_png(&sb, "s", "wb_pos.png", 0, 48, 48, prop);
    let (_, wb_pos2) = render_workbench_png(&sb, "s", "wb_pos2.png", 0, 48, 48, prop);
    run_blood(&sb, "s", RENDER_SCRIPT, true, &args_mx, prop);
    let (_, wb_mx) = render_workbench_png(&sb, "s", "wb_mx.png", 0, 48, 48, prop);
    run_blood(&sb, "s", RENDER_SCRIPT, true, &args_tn, prop);
    let (_, wb_tn) = render_workbench_png(&sb, "s", "wb_tn.png", 0, 48, 48, prop);

    for (label, img) in [("pos", &wb_pos), ("mx", &wb_mx), ("tn", &wb_tn)] {
        assert_eq!((img.width, img.height), (48, 48), "{prop}: {label}: size");
        assert!(img.non_black_frac > 0.005, "{prop}: {label}: blank workbench render");
        assert!(img.mean_luma > 0.001, "{prop}: {label}: dark workbench render");
    }
    let (repeat_mae, repeat_changed) = diff_stats(&wb_pos, &wb_pos2);
    assert!(
        repeat_mae <= 1e-9 && repeat_changed == 0.0,
        "{prop}: workbench repeat not deterministic: mae={repeat_mae} changed={repeat_changed}"
    );
    for (label, img) in [("mirror_x", &wb_mx), ("triple_neg", &wb_tn)] {
        let (mae, changed) = diff_stats(&wb_pos, img);
        assert!(mae <= 1.5, "{prop}: {label}: workbench mae {mae} too high");
        assert!(changed <= 0.01, "{prop}: {label}: workbench changed_frac {changed} too high");
    }

    // Optional CPU Cycles EXR parity when the worker is available.
    let Some(_w) = require_cycles(prop) else {
        return;
    };
    let cyc_pos_args = [arg_f("sx", 1.0), arg_f("sy", 1.5), arg_f("sz", 0.75)];
    let cyc_neg_args = [arg_f("sx", -1.0), arg_f("sy", 1.5), arg_f("sz", 0.75)];
    run_blood(&sb, "s", RENDER_SCRIPT, true, &cyc_pos_args, prop);
    let (res_pos, exr_pos) = render_cycles_exr(&sb, "s", "cyc_pos.exr", 0, 16, 16, 16, prop);
    run_blood(&sb, "s", RENDER_SCRIPT, true, &cyc_neg_args, prop);
    let (res_neg, exr_neg) = render_cycles_exr(&sb, "s", "cyc_neg.exr", 0, 16, 16, 16, prop);

    for (label, res, name) in [("pos", &res_pos, "cyc_pos.exr"), ("neg", &res_neg, "cyc_neg.exr")] {
        assert_eq!(res["file_format"], "OPEN_EXR", "{prop}: cycles {label}: file_format");
        let path = sb.path(name);
        let sha = file_sha256(&path).expect("sha256 EXR");
        assert_eq!(
            res["sha256"].as_str(),
            Some(sha.as_str()),
            "{prop}: cycles {label}: result sha256 mismatch"
        );
    }
    for (label, info) in [("pos", &exr_pos), ("neg", &exr_neg)] {
        assert_eq!((info.width, info.height), (16, 16), "{prop}: EXR {label}: size");
        let mean = exr_rgb_mean(info);
        assert!(
            mean.iter().all(|v| v.is_finite() && *v > 0.001),
            "{prop}: EXR {label}: dark mean {mean:?}"
        );
        for leaf in ["R", "G", "B"] {
            let ch = exr_channel(info, leaf);
            assert_eq!(ch.samples.len(), 256, "{prop}: EXR {label}: {leaf} sample count");
            assert_eq!(ch.nan_count, 0, "{prop}: EXR {label}: {leaf} nan");
            assert_eq!(ch.inf_count, 0, "{prop}: EXR {label}: {leaf} inf");
            assert!(ch.max > 0.02, "{prop}: EXR {label}: {leaf} max {}", ch.max);
            assert!(ch.nonzero_count > 0, "{prop}: EXR {label}: {leaf} all zero");
        }
    }
    for leaf in ["R", "G", "B"] {
        let ch_pos = exr_channel(&exr_pos, leaf);
        let ch_neg = exr_channel(&exr_neg, leaf);
        let mut sum = 0.0f64;
        let mut max_diff = 0.0f64;
        for (a, b) in ch_pos.samples.iter().zip(ch_neg.samples.iter()) {
            let d = (f64::from(*a) - f64::from(*b)).abs();
            sum += d;
            max_diff = max_diff.max(d);
        }
        let mean_abs = sum / ch_pos.samples.len() as f64;
        let mean_diff = (ch_pos.mean - ch_neg.mean).abs();
        assert!(
            mean_diff <= 0.02,
            "{prop}: cycles {leaf} channel mean diff {mean_diff} too high ({} vs {})",
            ch_pos.mean,
            ch_neg.mean
        );
        assert!(
            mean_abs <= 0.08,
            "{prop}: cycles {leaf} mean abs pixel diff {mean_abs} too high"
        );
        assert!(
            max_diff <= 0.30,
            "{prop}: cycles {leaf} max pixel diff {max_diff} too high"
        );
    }
}
