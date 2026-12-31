use ba_tear_bb::{Sandbox, bb_property};
use serde_json::{Value, json};
use tear_pbt::prelude::*;

use crate::common::{
    arg_f, arg_u, assert_closed_inspect, assert_daemon_alive, bounds_near_inspect, inspect_mesh,
    inspect_object, json_num, json_vec3, near, near_rel, reset_scene, rpc_ok, run_blood,
    run_blood_err, vec3_near,
};

fn round_dec(value: f64, scale: f64) -> f64 {
    (value * scale).round() / scale
}

fn eval_row(sb: &Sandbox, session: &str, name: &str, prop: &str) -> Value {
    let out = rpc_ok(
        sb,
        session,
        "mesh.evaluate",
        json!({ "objects": [name], "solver": "BLENDER" }),
        prop,
    );
    out["results"]
        .as_array()
        .and_then(|rows| {
            rows.iter()
                .find(|r| r["object"].as_str() == Some(name))
                .cloned()
        })
        .unwrap_or_else(|| panic!("{prop}: mesh.evaluate missing {name}: {out}"))
}

fn positions_of(row: &Value, prop: &str) -> Vec<[f64; 3]> {
    row["positions"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: positions missing: {row}"))
        .iter()
        .map(json_vec3)
        .collect()
}

fn assert_reflection_bijection(
    prop: &str,
    what: &str,
    positions: &[[f64; 3]],
    axis: usize,
    plane: f64,
    tol: f64,
) {
    for (i, p) in positions.iter().enumerate() {
        let mut want = *p;
        want[axis] = 2.0 * plane - want[axis];
        let matches = positions
            .iter()
            .filter(|q| {
                q.iter()
                    .zip(want.iter())
                    .all(|(a, b)| (a - b).abs() <= tol)
            })
            .count();
        assert_eq!(
            matches, 1,
            "{prop}: {what}: vertex {i} {p:?} reflected to {want:?} matched {matches} vertices"
        );
    }
}

fn assert_no_modifiers(sb: &Sandbox, session: &str, name: &str, prop: &str) {
    let obj = inspect_object(sb, session, name, prop);
    let mods = obj["modifiers"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {name}: modifiers missing/not array: {obj}"));
    assert!(
        mods.is_empty(),
        "{prop}: {name}: expected no stack modifiers, got {mods:?}"
    );
}

const MIRROR_HALFBOX_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let d = baku.arg_f32("d", 0.0)
    let x0 = d
    let x1 = d + 1.0
    let xyz = [x0, -0.5, -0.5, x0, 0.5, -0.5, x0, 0.5, 0.5, x0, -0.5, 0.5, x1, -0.5, -0.5, x1, 0.5, -0.5, x1, 0.5, 0.5, x1, -0.5, 0.5]
    let idx = [1u32, 2u32, 6u32, 1u32, 6u32, 5u32, 0u32, 4u32, 7u32, 0u32, 7u32, 3u32, 3u32, 7u32, 6u32, 3u32, 6u32, 2u32, 0u32, 1u32, 5u32, 0u32, 5u32, 4u32, 4u32, 5u32, 6u32, 4u32, 6u32, 7u32]
    let _ = s.mesh("M", xyz, idx)?.mirror_axes(baku.BA_AXIS_X)?
}"#;

#[test]
fn t07d_s05_mirror_axes_seam_weld_pbt() {
    const PROP: &str = "P-BB-07D-S05-1";
    const SESSION: &str = "s";
    let sb = Sandbox::new("t07-s05-1").expect("sandbox");
    let _ = run_blood(
        &sb,
        SESSION,
        MIRROR_HALFBOX_SCRIPT,
        true,
        &[arg_f("d", 0.0)],
        PROP,
    );
    let generator = gens::tuple((gens::bool(), gens::f32_range(0.0..=1.0)));
    bb_property(PROP, 6, generator, |_cx, val| {
        let (welded, t) = val;
        let t = f64::from(t);
        let d = if welded {
            round_dec(t * 0.00009, 1e5)
        } else {
            round_dec(0.0002 + t * 0.0198, 1e5)
        };
        reset_scene(&sb, SESSION, PROP);
        let _ = run_blood(
            &sb,
            SESSION,
            MIRROR_HALFBOX_SCRIPT,
            false,
            &[arg_f("d", d)],
            PROP,
        );
        let m = inspect_mesh(&sb, SESSION, "M", PROP);
        assert_eq!(
            m["triangles"].as_u64(),
            Some(20),
            "{PROP}: d={d}: triangles: {m}"
        );
        assert_eq!(
            m["non_manifold_edges"].as_u64(),
            Some(0),
            "{PROP}: d={d}: non-manifold: {m}"
        );
        if welded {
            assert_eq!(
                m["vertices"].as_u64(),
                Some(12),
                "{PROP}: d={d}: welded vertices: {m}"
            );
            assert_closed_inspect(PROP, &format!("welded d={d}"), &m);
            assert_eq!(m["connected_components"].as_u64(), Some(1), "{PROP}: {m}");
            assert_eq!(m["genus"].as_u64(), Some(0), "{PROP}: {m}");
            near(
                PROP,
                &format!("welded d={d} volume"),
                json_num(&m["signed_volume"]),
                2.0 * (1.0 + d),
                1e-3,
            );
            bounds_near_inspect(
                PROP,
                &format!("welded d={d}"),
                &m,
                [-(1.0 + d), -0.5, -0.5],
                [1.0 + d, 0.5, 0.5],
                3e-4,
            );
            let row = eval_row(&sb, SESSION, "M", PROP);
            let pos = positions_of(&row, PROP);
            assert_eq!(pos.len(), 12, "{PROP}: d={d}: eval positions");
            assert!(
                pos.iter().flatten().all(|c| c.is_finite()),
                "{PROP}: d={d}: non-finite positions"
            );
            let on_plane = pos.iter().filter(|p| p[0].abs() <= 1e-6).count();
            assert_eq!(
                on_plane, 4,
                "{PROP}: d={d}: expected 4 seam vertices at x=0, got {on_plane}: {pos:?}"
            );
            let max_x = pos.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
            near(
                PROP,
                &format!("welded d={d} far face"),
                max_x,
                1.0 + d,
                3e-4,
            );
        } else {
            assert_eq!(
                m["vertices"].as_u64(),
                Some(16),
                "{PROP}: d={d}: separated vertices: {m}"
            );
            assert_eq!(
                m["watertight"].as_bool(),
                Some(false),
                "{PROP}: d={d}: separated should not be watertight: {m}"
            );
            assert_eq!(
                m["boundary_edges"].as_u64(),
                Some(8),
                "{PROP}: d={d}: separated boundary edges: {m}"
            );
            assert_eq!(
                m["connected_components"].as_u64(),
                Some(2),
                "{PROP}: d={d}: separated components: {m}"
            );
            assert!(m["genus"].is_null(), "{PROP}: d={d}: open genus: {m}");
            bounds_near_inspect(
                PROP,
                &format!("separated d={d}"),
                &m,
                [-(1.0 + d), -0.5, -0.5],
                [1.0 + d, 0.5, 0.5],
                3e-4,
            );
        }
    })
    .check();
}

const MIRROR_BOX_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let off = baku.arg_f32("off", 0.1)
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let mask = baku.arg_u32("mask", 1u32)
    let x0 = off
    let y0 = off
    let z0 = off
    let x1 = off + sx
    let y1 = off + sy
    let z1 = off + sz
    let xyz = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1]
    let idx = [0u32, 3u32, 2u32, 0u32, 2u32, 1u32, 4u32, 5u32, 6u32, 4u32, 6u32, 7u32, 0u32, 1u32, 5u32, 0u32, 5u32, 4u32, 3u32, 7u32, 6u32, 3u32, 6u32, 2u32, 0u32, 4u32, 7u32, 0u32, 7u32, 3u32, 1u32, 2u32, 6u32, 1u32, 6u32, 5u32]
    let _ = s.mesh("M", xyz, idx)?.mirror_axes(mask)?
}"#;

#[test]
fn t07d_s05_mirror_axes_multi_axis_pbt() {
    const PROP: &str = "P-BB-07D-S05-2";
    const SESSION: &str = "s";
    let sb = Sandbox::new("t07-s05-2").expect("sandbox");
    let _ = run_blood(
        &sb,
        SESSION,
        MIRROR_BOX_SCRIPT,
        true,
        &[
            arg_f("off", 0.2),
            arg_f("sx", 1.0),
            arg_f("sy", 1.0),
            arg_f("sz", 1.0),
            arg_u("mask", 1),
        ],
        PROP,
    );
    let generator = gens::tuple((
        gens::u32_range(1..=7),
        gens::f32_range(0.02..=0.8),
        gens::f32_range(0.4..=1.5),
        gens::f32_range(0.4..=1.5),
        gens::f32_range(0.4..=1.5),
    ));
    bb_property(PROP, 6, generator, |_cx, val| {
        let (mask, f_off, f_sx, f_sy, f_sz) = val;
        let off = round_dec(f64::from(f_off), 1e3);
        let sx = round_dec(f64::from(f_sx), 1e3);
        let sy = round_dec(f64::from(f_sy), 1e3);
        let sz = round_dec(f64::from(f_sz), 1e3);
        reset_scene(&sb, SESSION, PROP);
        let _ = run_blood(
            &sb,
            SESSION,
            MIRROR_BOX_SCRIPT,
            false,
            &[
                arg_f("off", off),
                arg_f("sx", sx),
                arg_f("sy", sy),
                arg_f("sz", sz),
                arg_u("mask", mask),
            ],
            PROP,
        );
        let m = inspect_mesh(&sb, SESSION, "M", PROP);
        let copies = 1u64 << mask.count_ones();
        assert_eq!(
            m["vertices"].as_u64(),
            Some(8 * copies),
            "{PROP}: mask={mask}: vertices: {m}"
        );
        assert_eq!(
            m["triangles"].as_u64(),
            Some(12 * copies),
            "{PROP}: mask={mask}: triangles: {m}"
        );
        assert_eq!(
            m["connected_components"].as_u64(),
            Some(copies),
            "{PROP}: mask={mask}: components: {m}"
        );
        assert_eq!(m["genus"].as_u64(), Some(0), "{PROP}: mask={mask}: {m}");
        assert_closed_inspect(PROP, &format!("mask={mask}"), &m);
        let want_vol = copies as f64 * sx * sy * sz;
        near_rel(
            PROP,
            &format!("mask={mask} volume"),
            json_num(&m["signed_volume"]),
            want_vol,
            2e-3,
            2e-4,
        );
        let sizes = [sx, sy, sz];
        let mut want_min = [0.0; 3];
        let mut want_max = [0.0; 3];
        for axis in 0..3 {
            if mask & (1u32 << axis) != 0 {
                want_min[axis] = -(off + sizes[axis]);
                want_max[axis] = off + sizes[axis];
            } else {
                want_min[axis] = off;
                want_max[axis] = off + sizes[axis];
            }
        }
        bounds_near_inspect(
            PROP,
            &format!("mask={mask} off={off}"),
            &m,
            want_min,
            want_max,
            5e-4,
        );
    })
    .check();
}

const MIRROR_TETRA_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mask = baku.arg_u32("mask", 1u32)
    let xyz = [0.2f32, 0.1, 0.1, 1.2, 0.1, 0.1, 0.2, 1.0, 0.1, 0.2, 0.1, 0.9]
    let idx = [0u32, 2u32, 1u32, 0u32, 1u32, 3u32, 0u32, 3u32, 2u32, 1u32, 2u32, 3u32]
    let _ = s.mesh("T", xyz, idx)?.mirror_axes(mask)?
}"#;

const MIRROR_QUAD_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let xyz = [0.0f32, -0.5, 0.0, 0.0, 0.5, 0.0, 1.0, 0.5, 0.0, 1.0, -0.5, 0.0]
    let idx = [0u32, 2u32, 1u32, 0u32, 3u32, 2u32]
    let _ = s.mesh("P", xyz, idx)?.mirror_axes(baku.BA_AXIS_X)?
}"#;

#[test]
fn t07d_s05_mirror_axes_symmetry_winding_and_plane_weld() {
    const PROP: &str = "P-BB-07D-S05-3";
    const SESSION: &str = "s";
    let sb = Sandbox::new("t07-s05-3").expect("sandbox");
    let cases: [(u32, u64, [f64; 3], [f64; 3]); 3] = [
        (1, 2, [-1.2, 0.1, 0.1], [1.2, 1.0, 0.9]),
        (3, 4, [-1.2, -1.0, 0.1], [1.2, 1.0, 0.9]),
        (7, 8, [-1.2, -1.0, -0.9], [1.2, 1.0, 0.9]),
    ];
    for (i, (mask, copies, want_min, want_max)) in cases.into_iter().enumerate() {
        if i == 0 {
            let _ = run_blood(
                &sb,
                SESSION,
                MIRROR_TETRA_SCRIPT,
                true,
                &[arg_u("mask", mask)],
                PROP,
            );
        } else {
            reset_scene(&sb, SESSION, PROP);
            let _ = run_blood(
                &sb,
                SESSION,
                MIRROR_TETRA_SCRIPT,
                false,
                &[arg_u("mask", mask)],
                PROP,
            );
        }
        let m = inspect_mesh(&sb, SESSION, "T", PROP);
        assert_eq!(
            m["vertices"].as_u64(),
            Some(4 * copies),
            "{PROP}: mask={mask}: vertices: {m}"
        );
        assert_eq!(
            m["triangles"].as_u64(),
            Some(4 * copies),
            "{PROP}: mask={mask}: triangles: {m}"
        );
        assert_eq!(
            m["connected_components"].as_u64(),
            Some(copies),
            "{PROP}: mask={mask}: components: {m}"
        );
        assert_eq!(m["genus"].as_u64(), Some(0), "{PROP}: mask={mask}: {m}");
        assert_closed_inspect(PROP, &format!("tetra mask={mask}"), &m);
        near(
            PROP,
            &format!("tetra mask={mask} volume"),
            json_num(&m["signed_volume"]),
            0.12 * copies as f64,
            5e-4,
        );
        bounds_near_inspect(
            PROP,
            &format!("tetra mask={mask}"),
            &m,
            want_min,
            want_max,
            3e-4,
        );
        let row = eval_row(&sb, SESSION, "T", PROP);
        let pos = positions_of(&row, PROP);
        assert_eq!(pos.len() as u64, 4 * copies, "{PROP}: mask={mask}: eval pos");
        let faces = row["faces"]
            .as_array()
            .unwrap_or_else(|| panic!("{PROP}: mask={mask}: faces missing: {row}"));
        assert_eq!(
            faces.len() as u64,
            4 * copies,
            "{PROP}: mask={mask}: eval faces"
        );
        for face in faces {
            let verts = face
                .as_array()
                .unwrap_or_else(|| panic!("{PROP}: mask={mask}: bad face {face}"));
            assert!(
                verts.len() >= 3,
                "{PROP}: mask={mask}: short face {verts:?}"
            );
            for idx in verts {
                let idx = idx
                    .as_u64()
                    .unwrap_or_else(|| panic!("{PROP}: mask={mask}: bad index {idx}"));
                assert!(
                    idx < pos.len() as u64,
                    "{PROP}: mask={mask}: face index {idx} out of range {}",
                    pos.len()
                );
            }
        }
        for axis in 0..3 {
            if mask & (1u32 << axis) != 0 {
                assert!(
                    pos.iter().all(|p| p[axis].abs() > 1e-4),
                    "{PROP}: mask={mask}: vertex unexpectedly near plane: {pos:?}"
                );
                assert_reflection_bijection(
                    PROP,
                    &format!("tetra mask={mask} axis={axis}"),
                    &pos,
                    axis,
                    0.0,
                    1e-4,
                );
            }
        }
    }
    assert_no_modifiers(&sb, SESSION, "T", PROP);

    reset_scene(&sb, SESSION, PROP);
    let _ = run_blood(&sb, SESSION, MIRROR_QUAD_SCRIPT, false, &[], PROP);
    let qm = inspect_mesh(&sb, SESSION, "P", PROP);
    assert_eq!(qm["vertices"].as_u64(), Some(6), "{PROP}: quad verts: {qm}");
    assert_eq!(
        qm["triangles"].as_u64(),
        Some(4),
        "{PROP}: quad tris: {qm}"
    );
    assert_eq!(
        qm["connected_components"].as_u64(),
        Some(1),
        "{PROP}: quad comps: {qm}"
    );
    assert_eq!(
        qm["non_manifold_edges"].as_u64(),
        Some(0),
        "{PROP}: quad non-manifold: {qm}"
    );
    assert_eq!(
        qm["boundary_edges"].as_u64(),
        Some(6),
        "{PROP}: quad boundary: {qm}"
    );
    assert_eq!(
        qm["watertight"].as_bool(),
        Some(false),
        "{PROP}: quad watertight: {qm}"
    );
    assert!(qm["genus"].is_null(), "{PROP}: quad genus: {qm}");
    near(
        PROP,
        "quad signed_volume",
        json_num(&qm["signed_volume"]),
        0.0,
        1e-6,
    );
    bounds_near_inspect(
        PROP,
        "quad",
        &qm,
        [-1.0, -0.5, 0.0],
        [1.0, 0.5, 0.0],
        1e-5,
    );
    let qrow = eval_row(&sb, SESSION, "P", PROP);
    let qpos = positions_of(&qrow, PROP);
    assert_eq!(qpos.len(), 6, "{PROP}: quad eval pos");
    let seam = qpos.iter().filter(|p| p[0].abs() <= 1e-6).count();
    assert_eq!(
        seam, 2,
        "{PROP}: expected 2 seam vertices at x=0, got {seam}: {qpos:?}"
    );
    assert!(
        qpos.iter().all(|p| p[2].abs() <= 1e-9),
        "{PROP}: quad z not 0: {qpos:?}"
    );
    assert_reflection_bijection(PROP, "quad", &qpos, 0, 0.0, 1e-4);
}

const MIRROR_ABOUT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("DisX", 1.0, 1.0, 1.0)?.mirror("x", 2.0)?
    let _ = s.box("DisY", 1.0, 1.0, 1.0)?.mirror("y", 1.5)?
    let _ = s.box("Ovl", 1.0, 1.0, 1.0)?.mirror("x", 0.25)?
}"#;

#[test]
fn t07d_s05_mirror_about_join_union_and_errors() {
    const PROP: &str = "P-BB-07D-S05-4";
    const SESSION: &str = "s";
    let sb = Sandbox::new("t07-s05-4").expect("sandbox");
    let _ = run_blood(&sb, SESSION, MIRROR_ABOUT_SCRIPT, true, &[], PROP);

    let disx = inspect_mesh(&sb, SESSION, "DisX", PROP);
    assert_closed_inspect(PROP, "DisX", &disx);
    assert_eq!(disx["vertices"].as_u64(), Some(16), "{PROP}: {disx}");
    assert_eq!(disx["triangles"].as_u64(), Some(24), "{PROP}: {disx}");
    assert_eq!(
        disx["connected_components"].as_u64(),
        Some(2),
        "{PROP}: {disx}"
    );
    assert_eq!(disx["genus"].as_u64(), Some(0), "{PROP}: {disx}");
    near(PROP, "DisX volume", json_num(&disx["signed_volume"]), 2.0, 1e-3);
    bounds_near_inspect(
        PROP,
        "DisX",
        &disx,
        [-0.5, -0.5, -0.5],
        [4.5, 0.5, 0.5],
        3e-4,
    );
    let disx_pos = positions_of(&eval_row(&sb, SESSION, "DisX", PROP), PROP);
    assert_eq!(disx_pos.len(), 16, "{PROP}: DisX eval pos");
    assert_reflection_bijection(PROP, "DisX", &disx_pos, 0, 2.0, 1e-4);

    let disy = inspect_mesh(&sb, SESSION, "DisY", PROP);
    assert_closed_inspect(PROP, "DisY", &disy);
    assert_eq!(disy["vertices"].as_u64(), Some(16), "{PROP}: {disy}");
    assert_eq!(disy["triangles"].as_u64(), Some(24), "{PROP}: {disy}");
    assert_eq!(
        disy["connected_components"].as_u64(),
        Some(2),
        "{PROP}: {disy}"
    );
    near(PROP, "DisY volume", json_num(&disy["signed_volume"]), 2.0, 1e-3);
    bounds_near_inspect(
        PROP,
        "DisY",
        &disy,
        [-0.5, -0.5, -0.5],
        [0.5, 3.5, 0.5],
        3e-4,
    );

    let ovl = inspect_mesh(&sb, SESSION, "Ovl", PROP);
    assert_closed_inspect(PROP, "Ovl", &ovl);
    assert_eq!(ovl["connected_components"].as_u64(), Some(1), "{PROP}: {ovl}");
    assert_eq!(ovl["genus"].as_u64(), Some(0), "{PROP}: {ovl}");
    near(PROP, "Ovl volume", json_num(&ovl["signed_volume"]), 1.5, 2e-3);
    bounds_near_inspect(
        PROP,
        "Ovl",
        &ovl,
        [-0.5, -0.5, -0.5],
        [1.0, 0.5, 0.5],
        3e-4,
    );

    let bad_axis = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("E", 1.0, 1.0, 1.0)?.mirror("w", 0.0)?
}"#;
    let _ = run_blood_err(&sb, SESSION, bad_axis, true, &[], PROP);
    let bad_mask0 = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("E", 1.0, 1.0, 1.0)?.mirror_axes(0u32)?
}"#;
    let _ = run_blood_err(&sb, SESSION, bad_mask0, true, &[], PROP);
    let bad_mask8 = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("E", 1.0, 1.0, 1.0)?.mirror_axes(8u32)?
}"#;
    let _ = run_blood_err(&sb, SESSION, bad_mask8, true, &[], PROP);
    assert_daemon_alive(&sb, SESSION, PROP);
}

const ARRAY_CONST_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("I", 1.0, 1.0, 1.0)?.array(1u32, [2.0, -3.0, 4.0])?
    let _ = s.box("B", 1.0, 2.0, 3.0)?.array(4u32, [1.25, -0.75, 2.5])?
    let _ = s.plane("P", 2.0, 1.0)?.array(5u32, [0.25, 0.0, 0.0])?
    let _ = s.box("C", 1.0, 1.0, 1.0)?.array(2u32, [1.0, 0.0, 0.0])?.array(2u32, [0.0, 1.5, 0.0])?
}"#;

#[test]
fn t07d_s05_array_constant_identity_bounds_volume() {
    const PROP: &str = "P-BB-07D-S05-5";
    const SESSION: &str = "s";
    let sb = Sandbox::new("t07-s05-5").expect("sandbox");
    let _ = run_blood(&sb, SESSION, ARRAY_CONST_SCRIPT, true, &[], PROP);

    let i = inspect_mesh(&sb, SESSION, "I", PROP);
    assert_closed_inspect(PROP, "I", &i);
    assert_eq!(i["vertices"].as_u64(), Some(8), "{PROP}: {i}");
    assert_eq!(i["triangles"].as_u64(), Some(12), "{PROP}: {i}");
    assert_eq!(i["connected_components"].as_u64(), Some(1), "{PROP}: {i}");
    assert_eq!(i["genus"].as_u64(), Some(0), "{PROP}: {i}");
    near(PROP, "I volume", json_num(&i["signed_volume"]), 1.0, 1e-4);
    bounds_near_inspect(PROP, "I", &i, [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], 1e-4);

    let b = inspect_mesh(&sb, SESSION, "B", PROP);
    assert_closed_inspect(PROP, "B", &b);
    assert_eq!(b["vertices"].as_u64(), Some(32), "{PROP}: {b}");
    assert_eq!(b["triangles"].as_u64(), Some(48), "{PROP}: {b}");
    assert_eq!(b["connected_components"].as_u64(), Some(4), "{PROP}: {b}");
    assert_eq!(b["genus"].as_u64(), Some(0), "{PROP}: {b}");
    near(PROP, "B volume", json_num(&b["signed_volume"]), 24.0, 1e-3);
    bounds_near_inspect(PROP, "B", &b, [-0.5, -3.25, -1.5], [4.25, 1.0, 9.0], 1e-3);

    let p = inspect_mesh(&sb, SESSION, "P", PROP);
    assert_eq!(p["vertices"].as_u64(), Some(20), "{PROP}: {p}");
    assert_eq!(p["triangles"].as_u64(), Some(10), "{PROP}: {p}");
    assert_eq!(p["connected_components"].as_u64(), Some(5), "{PROP}: {p}");
    assert_eq!(p["non_manifold_edges"].as_u64(), Some(0), "{PROP}: {p}");
    assert_eq!(p["boundary_edges"].as_u64(), Some(20), "{PROP}: {p}");
    assert_eq!(p["watertight"].as_bool(), Some(false), "{PROP}: {p}");
    assert!(p["genus"].is_null(), "{PROP}: {p}");
    near(PROP, "P signed_volume", json_num(&p["signed_volume"]), 0.0, 1e-5);
    bounds_near_inspect(PROP, "P", &p, [-1.0, -0.5, 0.0], [2.0, 0.5, 0.0], 1e-3);

    let c = inspect_mesh(&sb, SESSION, "C", PROP);
    assert_closed_inspect(PROP, "C", &c);
    assert_eq!(c["vertices"].as_u64(), Some(32), "{PROP}: {c}");
    assert_eq!(c["triangles"].as_u64(), Some(48), "{PROP}: {c}");
    assert_eq!(c["connected_components"].as_u64(), Some(4), "{PROP}: {c}");
    assert_eq!(c["genus"].as_u64(), Some(0), "{PROP}: {c}");
    near(PROP, "C volume", json_num(&c["signed_volume"]), 4.0, 1e-3);
    bounds_near_inspect(PROP, "C", &c, [-0.5, -0.5, -0.5], [1.5, 2.0, 0.5], 1e-3);

    for name in ["I", "B", "P", "C"] {
        assert_no_modifiers(&sb, SESSION, name, PROP);
    }
}

#[test]
fn t07d_s05_array_validation_atomic_rollback() {
    const PROP: &str = "P-BB-07D-S05-6";
    const SESSION: &str = "s";
    let sb = Sandbox::new("t07-s05-6").expect("sandbox");
    let err_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let b = s.box("B", 1.0, 1.0, 1.0)?
    let _ = try { b.array(0u32, [1.0, 0.0, 0.0])? } catch { baku.BaError { .. } => b }
    let _ = try { b.array(4294967295u32, [1.0, 0.0, 0.0])? } catch { baku.BaError { .. } => b }
    let _ = s.box("I", 1.0, 1.0, 1.0)?.array(1u32, [100.0, -50.0, 7.0])?
}"#;
    let _ = run_blood(&sb, SESSION, err_script, true, &[], PROP);

    let b = inspect_mesh(&sb, SESSION, "B", PROP);
    assert_closed_inspect(PROP, "B after failed arrays", &b);
    assert_eq!(b["vertices"].as_u64(), Some(8), "{PROP}: {b}");
    assert_eq!(b["triangles"].as_u64(), Some(12), "{PROP}: {b}");
    assert_eq!(b["connected_components"].as_u64(), Some(1), "{PROP}: {b}");
    assert_eq!(b["genus"].as_u64(), Some(0), "{PROP}: {b}");
    near(PROP, "B volume", json_num(&b["signed_volume"]), 1.0, 1e-4);
    bounds_near_inspect(PROP, "B", &b, [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], 1e-4);

    let i = inspect_mesh(&sb, SESSION, "I", PROP);
    assert_closed_inspect(PROP, "I count=1", &i);
    assert_eq!(i["vertices"].as_u64(), Some(8), "{PROP}: {i}");
    assert_eq!(i["triangles"].as_u64(), Some(12), "{PROP}: {i}");
    near(PROP, "I volume", json_num(&i["signed_volume"]), 1.0, 1e-4);
    bounds_near_inspect(PROP, "I", &i, [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], 1e-4);

    let uncaught_zero = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("X", 1.0, 1.0, 1.0)?.array(0u32, [1.0, 0.0, 0.0])?
}"#;
    let _ = run_blood_err(&sb, SESSION, uncaught_zero, true, &[], PROP);
    assert_daemon_alive(&sb, SESSION, PROP);
}

const ARRAY_LOCAL_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("M", baku.Pbr { base_color: [0.8, 0.8, 0.8] })?
    let _ = s.box("R", 1.0, 1.0, 1.0)?.at(5.0, -2.0, 1.0)?.rot(0.0, 0.0, 1.5707964)?.array(3u32, [1.0, 0.0, 0.0])?
    let _ = s.box("S", 1.0, 1.0, 1.0)?.scale(2.0, 1.0, 1.0)?.array(3u32, [1.0, 0.0, 0.0])?
    let q = s.mesh("Q", [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.uv([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0])?.mat(m)?.array(3u32, [2.0, 0.0, 0.0])?
    let qm = q.read_mesh()?
    let _ = s.mesh("Q0", [qm.uvs[0], qm.uvs[1], 0.0, qm.uvs[2], qm.uvs[3], 0.0, qm.uvs[4], qm.uvs[5], 0.0, qm.uvs[6], qm.uvs[7], 0.0, qm.uvs[8], qm.uvs[9], 0.0, qm.uvs[10], qm.uvs[11], 0.0], [0u32, 1u32, 2u32, 3u32, 4u32, 5u32])?
    let _ = s.mesh("Q1", [qm.uvs[12], qm.uvs[13], 0.0, qm.uvs[14], qm.uvs[15], 0.0, qm.uvs[16], qm.uvs[17], 0.0, qm.uvs[18], qm.uvs[19], 0.0, qm.uvs[20], qm.uvs[21], 0.0, qm.uvs[22], qm.uvs[23], 0.0], [0u32, 1u32, 2u32, 3u32, 4u32, 5u32])?
    let _ = s.mesh("Q2", [qm.uvs[24], qm.uvs[25], 0.0, qm.uvs[26], qm.uvs[27], 0.0, qm.uvs[28], qm.uvs[29], 0.0, qm.uvs[30], qm.uvs[31], 0.0, qm.uvs[32], qm.uvs[33], 0.0, qm.uvs[34], qm.uvs[35], 0.0], [0u32, 1u32, 2u32, 3u32, 4u32, 5u32])?
    let _ = s.mesh("K", [0.25, -0.5, -0.5, 0.75, -0.5, -0.5, 0.75, 0.5, -0.5, 0.25, 0.5, -0.5, 0.25, -0.5, 0.5, 0.75, -0.5, 0.5, 0.75, 0.5, 0.5, 0.25, 0.5, 0.5], [0u32, 3u32, 2u32, 0u32, 2u32, 1u32, 4u32, 5u32, 6u32, 4u32, 6u32, 7u32, 0u32, 1u32, 5u32, 0u32, 5u32, 4u32, 3u32, 7u32, 6u32, 3u32, 6u32, 2u32, 0u32, 4u32, 7u32, 0u32, 7u32, 3u32, 1u32, 2u32, 6u32, 1u32, 6u32, 5u32])?.array(2u32, [1.25, 0.0, 0.0])?.mirror_axes(baku.BA_AXIS_X)?
}"#;

#[test]
fn t07d_s05_array_local_offset_transform_composition() {
    const PROP: &str = "P-BB-07D-S05-7";
    const SESSION: &str = "s";
    let sb = Sandbox::new("t07-s05-7").expect("sandbox");
    let _ = run_blood(&sb, SESSION, ARRAY_LOCAL_SCRIPT, true, &[], PROP);

    let r = inspect_mesh(&sb, SESSION, "R", PROP);
    assert_closed_inspect(PROP, "R", &r);
    assert_eq!(r["vertices"].as_u64(), Some(24), "{PROP}: {r}");
    assert_eq!(r["triangles"].as_u64(), Some(36), "{PROP}: {r}");
    assert_eq!(r["connected_components"].as_u64(), Some(3), "{PROP}: {r}");
    assert_eq!(r["genus"].as_u64(), Some(0), "{PROP}: {r}");
    near(PROP, "R volume", json_num(&r["signed_volume"]), 3.0, 1e-3);
    bounds_near_inspect(
        PROP,
        "R",
        &r,
        [4.5, -2.5, 0.5],
        [5.5, 0.5, 1.5],
        2e-3,
    );
    let r_obj = inspect_object(&sb, SESSION, "R", PROP);
    vec3_near(
        PROP,
        "R.location",
        json_vec3(&r_obj["transform"]["location"]),
        [5.0, -2.0, 1.0],
        2e-4,
    );
    vec3_near(
        PROP,
        "R.rotation_euler",
        json_vec3(&r_obj["transform"]["rotation_euler"]),
        [0.0, 0.0, 1.5707964],
        2e-4,
    );
    assert_no_modifiers(&sb, SESSION, "R", PROP);

    let sc = inspect_mesh(&sb, SESSION, "S", PROP);
    assert_closed_inspect(PROP, "S", &sc);
    assert_eq!(sc["vertices"].as_u64(), Some(24), "{PROP}: {sc}");
    assert_eq!(sc["triangles"].as_u64(), Some(36), "{PROP}: {sc}");
    assert_eq!(sc["connected_components"].as_u64(), Some(3), "{PROP}: {sc}");
    assert_eq!(sc["genus"].as_u64(), Some(0), "{PROP}: {sc}");
    near(PROP, "S volume", json_num(&sc["signed_volume"]), 6.0, 2e-3);
    bounds_near_inspect(
        PROP,
        "S",
        &sc,
        [-1.0, -0.5, -0.5],
        [5.0, 0.5, 0.5],
        2e-3,
    );
    let s_obj = inspect_object(&sb, SESSION, "S", PROP);
    vec3_near(
        PROP,
        "S.scale",
        json_vec3(&s_obj["transform"]["scale"]),
        [2.0, 1.0, 1.0],
        2e-4,
    );
    assert_no_modifiers(&sb, SESSION, "S", PROP);

    let q = inspect_mesh(&sb, SESSION, "Q", PROP);
    assert_eq!(q["vertices"].as_u64(), Some(12), "{PROP}: {q}");
    assert_eq!(q["triangles"].as_u64(), Some(6), "{PROP}: {q}");
    assert_eq!(q["connected_components"].as_u64(), Some(3), "{PROP}: {q}");
    assert_eq!(q["non_manifold_edges"].as_u64(), Some(0), "{PROP}: {q}");
    assert_eq!(q["boundary_edges"].as_u64(), Some(12), "{PROP}: {q}");
    assert_eq!(q["watertight"].as_bool(), Some(false), "{PROP}: {q}");
    assert!(q["genus"].is_null(), "{PROP}: {q}");
    near(PROP, "Q signed_volume", json_num(&q["signed_volume"]), 0.0, 1e-5);
    bounds_near_inspect(
        PROP,
        "Q",
        &q,
        [-1.0, -1.0, 0.0],
        [5.0, 1.0, 0.0],
        1e-4,
    );
    let want_q = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    for probe in ["Q0", "Q1", "Q2"] {
        let pos = positions_of(&eval_row(&sb, SESSION, probe, PROP), PROP);
        assert_eq!(pos.len(), 6, "{PROP}: {probe} eval pos");
        for (idx, want) in want_q.iter().enumerate() {
            vec3_near(
                PROP,
                &format!("{probe}.uv[{idx}]"),
                pos[idx],
                *want,
                1e-5,
            );
        }
    }
    let q_obj = inspect_object(&sb, SESSION, "Q", PROP);
    assert_eq!(
        q_obj["mesh"]["has_uv"].as_bool(),
        Some(true),
        "{PROP}: Q uv layer lost: {q_obj}"
    );
    assert_no_modifiers(&sb, SESSION, "Q", PROP);

    let k = inspect_mesh(&sb, SESSION, "K", PROP);
    assert_closed_inspect(PROP, "K", &k);
    assert_eq!(k["vertices"].as_u64(), Some(32), "{PROP}: {k}");
    assert_eq!(k["triangles"].as_u64(), Some(48), "{PROP}: {k}");
    assert_eq!(k["connected_components"].as_u64(), Some(4), "{PROP}: {k}");
    assert_eq!(k["genus"].as_u64(), Some(0), "{PROP}: {k}");
    near(PROP, "K volume", json_num(&k["signed_volume"]), 2.0, 1e-3);
    bounds_near_inspect(
        PROP,
        "K",
        &k,
        [-2.0, -0.5, -0.5],
        [2.0, 0.5, 0.5],
        3e-4,
    );
    assert_no_modifiers(&sb, SESSION, "K", PROP);
}

const ARRAY_PBT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 1.0)
    let y = baku.arg_f32("y", 1.0)
    let z = baku.arg_f32("z", 1.0)
    let count = baku.arg_u32("count", 1u32)
    let ox = baku.arg_f32("ox", 0.0)
    let oy = baku.arg_f32("oy", 0.0)
    let oz = baku.arg_f32("oz", 0.0)
    let _ = s.box("A", x, y, z)?.array(count, [ox, oy, oz])?
}"#;

#[test]
fn t07d_s05_array_constant_volume_bounds_pbt() {
    const PROP: &str = "P-BB-07D-S05-8";
    const SESSION: &str = "s";
    let sb = Sandbox::new("t07-s05-8").expect("sandbox");
    let _ = run_blood(
        &sb,
        SESSION,
        ARRAY_PBT_SCRIPT,
        true,
        &[
            arg_f("x", 1.0),
            arg_f("y", 1.0),
            arg_f("z", 1.0),
            arg_u("count", 2),
            arg_f("ox", 1.0),
            arg_f("oy", 0.0),
            arg_f("oz", 0.0),
        ],
        PROP,
    );
    let generator = gens::tuple((
        gens::f32_range(0.5..=2.5),
        gens::f32_range(0.5..=2.5),
        gens::f32_range(0.5..=2.5),
        gens::u32_range(1..=6),
        gens::f32_range(-2.0..=2.0),
        gens::f32_range(-2.0..=2.0),
        gens::f32_range(-2.0..=2.0),
    ));
    bb_property(PROP, 6, generator, |_cx, val| {
        let (fx, fy, fz, count, fox, foy, foz) = val;
        let x = round_dec(f64::from(fx), 1e3);
        let y = round_dec(f64::from(fy), 1e3);
        let z = round_dec(f64::from(fz), 1e3);
        let ox = round_dec(f64::from(fox), 1e3);
        let oy = round_dec(f64::from(foy), 1e3);
        let oz = round_dec(f64::from(foz), 1e3);
        reset_scene(&sb, SESSION, PROP);
        let _ = run_blood(
            &sb,
            SESSION,
            ARRAY_PBT_SCRIPT,
            false,
            &[
                arg_f("x", x),
                arg_f("y", y),
                arg_f("z", z),
                arg_u("count", count),
                arg_f("ox", ox),
                arg_f("oy", oy),
                arg_f("oz", oz),
            ],
            PROP,
        );
        let m = inspect_mesh(&sb, SESSION, "A", PROP);
        let n = u64::from(count);
        assert_eq!(
            m["vertices"].as_u64(),
            Some(8 * n),
            "{PROP}: count={count}: vertices: {m}"
        );
        assert_eq!(
            m["triangles"].as_u64(),
            Some(12 * n),
            "{PROP}: count={count}: triangles: {m}"
        );
        assert_eq!(
            m["connected_components"].as_u64(),
            Some(n),
            "{PROP}: count={count}: components: {m}"
        );
        assert_eq!(m["genus"].as_u64(), Some(0), "{PROP}: count={count}: {m}");
        assert_closed_inspect(PROP, &format!("count={count}"), &m);
        let want_vol = n as f64 * x * y * z;
        near_rel(
            PROP,
            &format!("count={count} volume"),
            json_num(&m["signed_volume"]),
            want_vol,
            3e-3,
            2e-4,
        );
        let dims = [x, y, z];
        let offs = [ox, oy, oz];
        let mut want_min = [0.0; 3];
        let mut want_max = [0.0; 3];
        for axis in 0..3 {
            let span = (n as f64 - 1.0) * offs[axis];
            want_min[axis] = -dims[axis] / 2.0 + span.min(0.0);
            want_max[axis] = dims[axis] / 2.0 + span.max(0.0);
        }
        bounds_near_inspect(
            PROP,
            &format!("count={count} o=({ox},{oy},{oz})"),
            &m,
            want_min,
            want_max,
            5e-4,
        );
    })
    .check();
}

const ARRAY_UV_SEAM_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let q = s.mesh("Q", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 3u32, 1u32])?.uv([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.25, 0.25, 0.75, 0.25, 0.5, 1.0])?
    let _ = q.array(2u32, [2.0, 0.0, 0.0])?
    let am = q.read_mesh()?
    let _ = s.mesh("Probe0", [am.uvs[0], am.uvs[1], 0.0, am.uvs[2], am.uvs[3], 0.0, am.uvs[4], am.uvs[5], 0.0, am.uvs[6], am.uvs[7], 0.0, am.uvs[8], am.uvs[9], 0.0, am.uvs[10], am.uvs[11], 0.0], [0u32, 1u32, 2u32, 3u32, 4u32, 5u32])?
    let _ = s.mesh("Probe1", [am.uvs[12], am.uvs[13], 0.0, am.uvs[14], am.uvs[15], 0.0, am.uvs[16], am.uvs[17], 0.0, am.uvs[18], am.uvs[19], 0.0, am.uvs[20], am.uvs[21], 0.0, am.uvs[22], am.uvs[23], 0.0], [0u32, 1u32, 2u32, 3u32, 4u32, 5u32])?
}"#;

#[test]
#[ignore = "known-bug: crates/ba-ffi/src/engine/mesh_ops.rs:744 — to_gn_mesh collapses per-corner UVs to one per-vertex UV (last corner wins), losing UV seams in array/mirror"]
fn t07d_s05_array_uv_seam_preservation_suspected_bug() {
    const PROP: &str = "P-BB-07D-S05-9";
    const SESSION: &str = "s";
    let sb = Sandbox::new("t07-s05-9").expect("sandbox");
    let _ = run_blood(&sb, SESSION, ARRAY_UV_SEAM_SCRIPT, true, &[], PROP);

    let q = inspect_mesh(&sb, SESSION, "Q", PROP);
    assert_eq!(q["vertices"].as_u64(), Some(8), "{PROP}: {q}");
    assert_eq!(q["triangles"].as_u64(), Some(4), "{PROP}: {q}");
    assert_eq!(q["connected_components"].as_u64(), Some(2), "{PROP}: {q}");
    assert_eq!(q["non_manifold_edges"].as_u64(), Some(0), "{PROP}: {q}");
    assert_eq!(q["boundary_edges"].as_u64(), Some(8), "{PROP}: {q}");
    assert_eq!(q["watertight"].as_bool(), Some(false), "{PROP}: {q}");
    assert!(q["genus"].is_null(), "{PROP}: {q}");
    near(PROP, "Q signed_volume", json_num(&q["signed_volume"]), 0.0, 1e-6);
    bounds_near_inspect(
        PROP,
        "Q",
        &q,
        [0.0, 0.0, 0.0],
        [3.0, 1.0, 0.0],
        1e-4,
    );

    let want = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.25, 0.25, 0.0],
        [0.75, 0.25, 0.0],
        [0.5, 1.0, 0.0],
    ];
    for probe in ["Probe0", "Probe1"] {
        let pos = positions_of(&eval_row(&sb, SESSION, probe, PROP), PROP);
        assert_eq!(pos.len(), 6, "{PROP}: {probe} eval pos");
        for (idx, want_p) in want.iter().enumerate() {
            vec3_near(
                PROP,
                &format!("{probe}.corner[{idx}]"),
                pos[idx],
                *want_p,
                1e-5,
            );
        }
    }
}
