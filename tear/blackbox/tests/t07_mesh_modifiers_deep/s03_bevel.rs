//! T07 deep s03: Bevel modeller/bmesh/modifier geometry, profile and clamp
//! invariants, affect modes and parameter validation.

use crate::common::{
    arg_b, arg_f, arg_s, arg_u, assert_closed_inspect, bounds_near_inspect, dist3,
    inspect_mesh, inspect_object, json_num, json_vec3, near, reset_scene, rpc_err_code, rpc_ok,
    run_blood, run_blood_err, vec3_near,
};
use ba_tear_bb::{Sandbox, bb_property};
use serde_json::{Value, json};
use tear_pbt::prelude::*;

const BEVEL_CUBE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("A", 1.0, 1.0, 1.0)?.bevel(baku.arg_f32("w", 0.1), baku.arg_u32("segs", 1u32))?
}
"#;

const PROFILE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let off = baku.arg_f32("offset", 0.1)
    let segs = baku.arg_u32("segs", 2u32)
    let p1 = baku.arg_f32("p1", 0.15)
    let p2 = baku.arg_f32("p2", 0.5)
    let p3 = baku.arg_f32("p3", 0.85)
    let _ = s.box("A", 1.0, 1.0, 1.0)?.bevel_ex(off, segs, p1, false)?
    let _ = s.box("B", 1.0, 1.0, 1.0)?.bevel_ex(off, segs, p2, false)?
    let _ = s.box("C", 1.0, 1.0, 1.0)?.bevel_ex(off, segs, p3, false)?
}
"#;

const CREATE_BOX_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box(baku.arg_str("name", "Clamped"), 1.0, 1.0, 1.0)?
}
"#;

const BUILD_MOD_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("M", 1.0, 1.0, 1.0)?.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: 0.1, count: 2u32 })?
    let _ = s.cylinder("Cy", 0.5, 1.0, 16u32)?.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: 0.02, count: 1u32 })?
    let _ = s.box("Big", 1.0, 1.0, 1.0)?.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: 2.0, count: 1u32 })?
    let _ = s.box("H", 1.0, 1.0, 1.0)?.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: 0.1, count: 2u32 })?
    let _ = s.box("V", 1.0, 1.0, 1.0)?.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: 0.1, count: 2u32, flags: 1u32 })?
}
"#;

const STEP_MOD_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object(baku.arg_str("obj", "M"))?.set_modifier_param(baku.arg_str("mod", "Bev"), baku.arg_str("param", "profile"), baku.arg_f32("value", 0.5))?
}
"#;

const BEVEL_EX_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("B", 1.0, 1.0, 1.0)?.bevel_ex(baku.arg_f32("width", 0.1), baku.arg_u32("segs", 2u32), baku.arg_f32("profile", 0.5), baku.arg_bool("affect", false))?
}
"#;

struct EvalMesh {
    positions: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
    row: Value,
}

fn tri_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cx = u[1] * v[2] - u[2] * v[1];
    let cy = u[2] * v[0] - u[0] * v[2];
    let cz = u[0] * v[1] - u[1] * v[0];
    0.5 * (cx * cx + cy * cy + cz * cz).sqrt()
}

fn assert_face_geometry(
    prop: &str,
    what: &str,
    positions: &[[f64; 3]],
    faces: &[Vec<usize>],
    min_area: f64,
) {
    assert!(!positions.is_empty(), "{prop}: {what}: no positions");
    for p in positions {
        assert!(
            p.iter().all(|v| v.is_finite()),
            "{prop}: {what}: non-finite position {p:?}"
        );
    }
    assert!(!faces.is_empty(), "{prop}: {what}: no faces");
    for face in faces {
        assert!(
            face.len() >= 3,
            "{prop}: {what}: face with fewer than 3 corners: {face:?}"
        );
        for &idx in face {
            assert!(
                idx < positions.len(),
                "{prop}: {what}: face index {idx} out of range {}",
                positions.len()
            );
        }
        let a = positions[face[0]];
        for pair in face[1..].windows(2) {
            let b = positions[pair[0]];
            let c = positions[pair[1]];
            let area = tri_area(a, b, c);
            assert!(
                area >= min_area,
                "{prop}: {what}: degenerate triangle area {area} < {min_area}: face {face:?}"
            );
        }
    }
}

fn eval_objects(
    sb: &Sandbox,
    session: &str,
    names: &[&str],
    prop: &str,
) -> Vec<(String, EvalMesh)> {
    let out = rpc_ok(
        sb,
        session,
        "mesh.evaluate",
        json!({"objects": names, "solver": "BLENDER"}),
        prop,
    );
    let rows = out["results"].as_array().cloned().unwrap_or_default();
    assert_eq!(
        rows.len(),
        names.len(),
        "{prop}: evaluate result rows for {names:?}: {out}"
    );
    names
        .iter()
        .map(|name| {
            let row = rows
                .iter()
                .find(|r| r["object"].as_str() == Some(*name))
                .unwrap_or_else(|| panic!("{prop}: evaluate row for {name} missing: {out}"));
            assert_eq!(
                row["solver"].as_str(),
                Some("BLENDER"),
                "{prop}: {name}: unexpected solver: {row}"
            );
            let positions = row["positions"]
                .as_array()
                .map(|items| items.iter().map(json_vec3).collect::<Vec<_>>())
                .unwrap_or_default();
            let faces = row["faces"]
                .as_array()
                .map(|items| {
                    items
                        .iter()
                        .map(|face| {
                            face.as_array()
                                .map(|idx| {
                                    idx.iter()
                                        .filter_map(|v| v.as_u64().map(|n| n as usize))
                                        .collect::<Vec<_>>()
                                })
                                .unwrap_or_default()
                        })
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            (
                (*name).to_owned(),
                EvalMesh {
                    positions,
                    faces,
                    row: row.clone(),
                },
            )
        })
        .collect()
}

fn eval_object(sb: &Sandbox, session: &str, name: &str, prop: &str) -> EvalMesh {
    let mut rows = eval_objects(sb, session, &[name], prop);
    rows.remove(0).1
}

fn assert_octahedral_symmetry(prop: &str, what: &str, positions: &[[f64; 3]], tol: f64) {
    assert!(
        positions.len() >= 24,
        "{prop}: {what}: too few positions for octahedral check: {}",
        positions.len()
    );
    let perms = [
        [0usize, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut checked = 0usize;
    for perm in perms {
        for mask in 0..8u32 {
            let signs = [
                if (mask & 1) == 0 { 1.0 } else { -1.0 },
                if (mask & 2) == 0 { 1.0 } else { -1.0 },
                if (mask & 4) == 0 { 1.0 } else { -1.0 },
            ];
            for p in positions {
                let q = [
                    signs[0] * p[perm[0]],
                    signs[1] * p[perm[1]],
                    signs[2] * p[perm[2]],
                ];
                let best = positions
                    .iter()
                    .map(|c| dist3(q, *c))
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    best <= tol,
                    "{prop}: {what}: octahedral symmetry broken perm={perm:?} mask={mask}: \
                     transformed point {q:?} nearest error {best} > {tol}"
                );
            }
            checked += 1;
        }
    }
    assert_eq!(
        checked, 48,
        "{prop}: {what}: expected 48 octahedral transforms"
    );
}

fn closed_unit_volume(
    sb: &Sandbox,
    session: &str,
    name: &str,
    prop: &str,
    what: &str,
) -> f64 {
    let v = inspect_mesh(sb, session, name, prop);
    assert_closed_inspect(prop, what, &v);
    assert_eq!(v["genus"].as_u64(), Some(0), "{prop}: {what}: genus: {v}");
    let vol = json_num(&v["signed_volume"]);
    assert!(
        (0.0..1.0 + 1e-4).contains(&vol),
        "{prop}: {what}: volume {vol} outside (0, 1]: {v}"
    );
    vol
}

fn assert_centered_bounds(prop: &str, what: &str, v: &Value, half: f64) {
    let bmin = json_vec3(&v["bbox"]["min"]);
    let bmax = json_vec3(&v["bbox"]["max"]);
    for (axis, (&lo, &hi)) in bmin.iter().zip(bmax.iter()).enumerate() {
        assert!(
            lo.is_finite() && hi.is_finite() && lo >= -half && hi <= half,
            "{prop}: {what}: bbox axis {axis} outside +/-{half}: [{lo}, {hi}]"
        );
    }
}

fn max_abs_bbox(v: &Value) -> f64 {
    let bmin = json_vec3(&v["bbox"]["min"]);
    let bmax = json_vec3(&v["bbox"]["max"]);
    bmin.iter()
        .chain(bmax.iter())
        .map(|x| x.abs())
        .fold(0.0, f64::max)
}

fn assert_extents_at_most(prop: &str, what: &str, v: &Value, max_extent: f64) {
    let bmin = json_vec3(&v["bbox"]["min"]);
    let bmax = json_vec3(&v["bbox"]["max"]);
    for (axis, (&lo, &hi)) in bmin.iter().zip(bmax.iter()).enumerate() {
        assert!(
            lo.is_finite() && hi.is_finite(),
            "{prop}: {what}: non-finite bbox axis {axis}: [{lo}, {hi}]"
        );
        let extent = hi - lo;
        assert!(
            extent <= max_extent,
            "{prop}: {what}: bbox axis {axis} extent {extent} > {max_extent}"
        );
    }
}

fn assert_bevel_modifier_row(prop: &str, name: &str, info: &Value) {
    let mods = info["modifiers"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {name}: modifiers missing: {info}"));
    let row = mods
        .iter()
        .find(|m| m["name"].as_str() == Some("Bev"))
        .unwrap_or_else(|| panic!("{prop}: {name}: Bev modifier missing: {mods:?}"));
    assert_eq!(
        row["type"].as_str(),
        Some("BEVEL"),
        "{prop}: {name}: modifier row {row}"
    );
    assert_eq!(
        row["show_viewport"].as_bool(),
        Some(true),
        "{prop}: {name}: modifier row {row}"
    );
    assert_eq!(
        row["show_render"].as_bool(),
        Some(true),
        "{prop}: {name}: modifier row {row}"
    );
}

fn set_mod_param(
    sb: &Sandbox,
    session: &str,
    name: &str,
    param: &str,
    value: f64,
    prop: &str,
) {
    let args = [
        arg_s("obj", name),
        arg_s("mod", "Bev"),
        arg_s("param", param),
        arg_f("value", value),
    ];
    run_blood(sb, session, STEP_MOD_SCRIPT, false, &args, prop);
}

fn bevel_ex_args(width: f64, segs: u32, profile: f64, affect: bool) -> Vec<(String, String)> {
    vec![
        arg_f("width", width),
        arg_u("segs", segs),
        arg_f("profile", profile),
        arg_b("affect", affect),
    ]
}

fn assert_normals_valid(prop: &str, what: &str, row: &Value, positions: &[[f64; 3]]) {
    let normals = row["normals"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: normals missing: {row}"));
    assert_eq!(
        normals.len(),
        positions.len(),
        "{prop}: {what}: normal count {} != position count {}",
        normals.len(),
        positions.len()
    );
    for (i, n) in normals.iter().enumerate() {
        let v = json_vec3(n);
        assert!(
            v.iter().all(|x| x.is_finite()),
            "{prop}: {what}: non-finite normal {i}: {v:?}"
        );
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!(
            (0.5..=1.5).contains(&len),
            "{prop}: {what}: normal {i} length {len} outside [0.5, 1.5]: {v:?}"
        );
    }
    if let Some(arr) = row.get("corner_normals").and_then(Value::as_array) {
        for (i, n) in arr.iter().enumerate() {
            let v = json_vec3(n);
            assert!(
                v.iter().all(|x| x.is_finite()),
                "{prop}: {what}: non-finite corner normal {i}: {v:?}"
            );
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            assert!(
                (len - 1.0).abs() <= 1e-3,
                "{prop}: {what}: corner normal {i} length {len} not unit: {v:?}"
            );
        }
    }
}

#[test]
fn t07d_s03_p1_bevel_rounded_cube_exact_chamfer_volume_and_symmetry() {
    const PROP: &str = "P-BB-07D-S03-1";
    let sb = Sandbox::new("t07-s03-1").expect("sandbox");
    let mut vols = Vec::new();

    for segs in 1u32..=4 {
        let args = [arg_f("w", 0.1), arg_u("segs", segs)];
        run_blood(&sb, "s", BEVEL_CUBE_SCRIPT, true, &args, PROP);
        let inv = inspect_mesh(&sb, "s", "A", PROP);
        let what = format!("bevel L=1 r=0.1 segs={segs}");
        assert_closed_inspect(PROP, &what, &inv);
        assert_eq!(inv["genus"].as_u64(), Some(0), "{PROP}: {what}: genus: {inv}");
        bounds_near_inspect(
            PROP,
            &what,
            &inv,
            [-0.5, -0.5, -0.5],
            [0.5, 0.5, 0.5],
            1e-4,
        );
        let want_v = 4 * (segs + 1) * (segs + 2);
        let want_t = 8 * segs * segs + 24 * segs + 12;
        assert_eq!(
            inv["vertices"].as_u64(),
            Some(u64::from(want_v)),
            "{PROP}: {what}: vertices: {inv}"
        );
        assert_eq!(
            inv["triangles"].as_u64(),
            Some(u64::from(want_t)),
            "{PROP}: {what}: triangles: {inv}"
        );
        let vol = json_num(&inv["signed_volume"]);
        if segs == 1 {
            let exact = 1.0 - 6.0 * 0.1 * 0.1 + (16.0 / 3.0) * 0.001;
            near(PROP, "s=1 exact chamfer volume", vol, exact, 1e-4);
        }
        if segs == 2 {
            let ev = eval_object(&sb, "s", "A", PROP);
            assert_face_geometry(PROP, &what, &ev.positions, &ev.faces, 1e-10);
            assert_octahedral_symmetry(PROP, &what, &ev.positions, 2e-5);
        }
        vols.push(vol);
    }

    for pair in vols.windows(2) {
        assert!(
            pair[0] + 1e-6 < pair[1],
            "{PROP}: volume must increase with segments: {vols:?}"
        );
    }
    let limit = 0.8_f64.powi(3)
        + 6.0 * 0.8_f64.powi(2) * 0.1
        + 3.0 * std::f64::consts::PI * 0.8 * 0.01
        + (4.0 / 3.0) * std::f64::consts::PI * 0.001;
    assert!(
        vols[3] > 0.94 && vols[3] <= limit + 1e-4,
        "{PROP}: s=4 volume {} outside (0.94, rounded-box limit {} + 1e-4]",
        vols[3],
        limit
    );
}

#[test]
fn t07d_s03_p2_bmesh_bevel_profile_ordering_and_segment_scaling() {
    const PROP: &str = "P-BB-07D-S03-2";
    let sb = Sandbox::new("t07-s03-2").expect("sandbox");

    // At one segment there are no interior arc samples, so profile is inert.
    let seg1_args = [
        arg_f("offset", 0.1),
        arg_u("segs", 1),
        arg_f("p1", 0.15),
        arg_f("p2", 0.5),
        arg_f("p3", 0.85),
    ];
    run_blood(&sb, "s", PROFILE_SCRIPT, true, &seg1_args, PROP);
    let mut seg1_vols = Vec::new();
    let mut seg1_tris = Vec::new();
    for name in ["A", "B", "C"] {
        let v = inspect_mesh(&sb, "s", name, PROP);
        assert_closed_inspect(PROP, &format!("seg1 {name}"), &v);
        seg1_vols.push(json_num(&v["signed_volume"]));
        seg1_tris.push(v["triangles"].as_u64().unwrap_or(0));
    }
    near(
        PROP,
        "seg1 profile 0.15 vs 0.5",
        seg1_vols[0],
        seg1_vols[1],
        1e-6,
    );
    near(
        PROP,
        "seg1 profile 0.5 vs 0.85",
        seg1_vols[1],
        seg1_vols[2],
        1e-6,
    );
    assert!(
        seg1_tris.iter().all(|&t| t == seg1_tris[0]),
        "{PROP}: seg1 triangle counts must all be equal: {seg1_tris:?}"
    );

    bb_property(
        PROP,
        8,
        gens::tuple((gens::f32_range(0.05..=0.18), gens::u32_range(2..=4))),
        |_cx, (offset, segs)| {
            reset_scene(&sb, "s", PROP);
            let args = [
                arg_f("offset", f64::from(offset)),
                arg_u("segs", segs),
                arg_f("p1", 0.15),
                arg_f("p2", 0.5),
                arg_f("p3", 0.85),
            ];
            run_blood(&sb, "s", PROFILE_SCRIPT, false, &args, PROP);
            let tag = format!("offset={offset} segs={segs}");
            let mut vols = Vec::new();
            for name in ["A", "B", "C"] {
                let what = format!("{tag} {name}");
                let v = inspect_mesh(&sb, "s", name, PROP);
                assert_closed_inspect(PROP, &what, &v);
                assert_eq!(v["genus"].as_u64(), Some(0), "{PROP}: {what}: genus: {v}");
                assert_centered_bounds(PROP, &what, &v, 0.5 + 1e-4);
                let vol = json_num(&v["signed_volume"]);
                assert!(
                    (0.0..1.0 + 1e-4).contains(&vol),
                    "{PROP}: {what}: volume {vol} outside (0, 1]: {v}"
                );
                vols.push(vol);
            }
            assert!(
                vols[0] < vols[1] - 1e-5,
                "{PROP}: {tag}: profile ordering volume(0.15)={} must be < volume(0.5)={} - 1e-5",
                vols[0],
                vols[1]
            );
            assert!(
                vols[1] < vols[2] - 1e-5,
                "{PROP}: {tag}: profile ordering volume(0.5)={} must be < volume(0.85)={} - 1e-5",
                vols[1],
                vols[2]
            );
            let evals = eval_objects(&sb, "s", &["A", "B", "C"], PROP);
            for (name, ev) in &evals {
                assert_face_geometry(
                    PROP,
                    &format!("{tag} {name}"),
                    &ev.positions,
                    &ev.faces,
                    1e-10,
                );
            }
        },
    )
    .check();
}

#[test]
fn t07d_s03_p3_bmesh_ops_bevel_clamp_overlap_prevents_self_intersection() {
    const PROP: &str = "P-BB-07D-S03-3";
    let sb = Sandbox::new("t07-s03-3").expect("sandbox");
    run_blood(
        &sb,
        "s",
        CREATE_BOX_SCRIPT,
        true,
        &[arg_s("name", "Clamped")],
        PROP,
    );
    let clamped_out = rpc_ok(
        &sb,
        "s",
        "mesh.bmesh_ops",
        json!({
            "object": "Clamped",
            "ops": [{
                "op": "bevel",
                "offset": 2.0,
                "segments": 1,
                "affect": "EDGES",
                "profile": 0.5,
                "clamp_overlap": true
            }]
        }),
        PROP,
    );
    assert_eq!(clamped_out["object"].as_str(), Some("Clamped"));
    assert_eq!(clamped_out["ops_applied"], json!(["bevel"]));
    for key in ["vertices", "edges", "polygons"] {
        let n = clamped_out[key].as_u64().unwrap_or(0);
        assert!(
            n > 0,
            "{PROP}: clamped bmesh_ops response missing positive {key}: {clamped_out}"
        );
    }
    assert!(
        clamped_out["bbox"]["center"].as_array().is_some(),
        "{PROP}: clamped response bbox center missing: {clamped_out}"
    );
    let rmin = json_vec3(&clamped_out["bbox"]["min"]);
    let rmax = json_vec3(&clamped_out["bbox"]["max"]);
    let dims = json_vec3(&clamped_out["bbox"]["dimensions"]);
    for (axis, ((&lo, &hi), &dim)) in rmin
        .iter()
        .zip(rmax.iter())
        .zip(dims.iter())
        .enumerate()
    {
        assert!(
            lo.is_finite() && hi.is_finite() && dim.is_finite(),
            "{PROP}: clamped response non-finite bbox axis {axis}: {clamped_out}"
        );
        assert!(
            lo >= -0.5 - 1e-4 && hi <= 0.5 + 1e-4,
            "{PROP}: clamped bbox axis {axis} escaped cube: [{lo}, {hi}]"
        );
        assert!(
            dim <= 1.0 + 2e-4,
            "{PROP}: clamped bbox axis {axis} dimension {dim} > 1"
        );
    }
    let clamped = inspect_mesh(&sb, "s", "Clamped", PROP);
    assert_closed_inspect(PROP, "Clamped", &clamped);
    assert_eq!(
        clamped["genus"].as_u64(),
        Some(0),
        "{PROP}: Clamped genus: {clamped}"
    );
    let cvol = json_num(&clamped["signed_volume"]);
    assert!(
        (0.0..1.0).contains(&cvol),
        "{PROP}: Clamped volume {cvol} should be in (0, 1): {clamped}"
    );
    assert_centered_bounds(PROP, "Clamped", &clamped, 0.5 + 1e-4);
    let cev = eval_object(&sb, "s", "Clamped", PROP);
    assert_face_geometry(PROP, "Clamped", &cev.positions, &cev.faces, 1e-9);
    for p in &cev.positions {
        for (axis, &coord) in p.iter().enumerate() {
            assert!(
                (-0.5 - 1e-4..=0.5 + 1e-4).contains(&coord),
                "{PROP}: Clamped evaluated vertex axis {axis} escaped cube: {p:?}"
            );
        }
    }

    run_blood(
        &sb,
        "s",
        CREATE_BOX_SCRIPT,
        false,
        &[arg_s("name", "Free")],
        PROP,
    );
    let free_out = rpc_ok(
        &sb,
        "s",
        "mesh.bmesh_ops",
        json!({
            "object": "Free",
            "ops": [{
                "op": "bevel",
                "offset": 2.0,
                "segments": 1,
                "affect": "EDGES",
                "profile": 0.5,
                "clamp_overlap": false
            }]
        }),
        PROP,
    );
    assert_eq!(free_out["object"].as_str(), Some("Free"));
    let free_min = json_vec3(&free_out["bbox"]["min"]);
    let free_max = json_vec3(&free_out["bbox"]["max"]);
    let free_dims = json_vec3(&free_out["bbox"]["dimensions"]);
    for value in free_min
        .iter()
        .chain(free_max.iter())
        .chain(free_dims.iter())
    {
        assert!(
            value.is_finite(),
            "{PROP}: unclamped bbox non-finite: {free_out}"
        );
    }
    let free_max_abs = free_min
        .iter()
        .chain(free_max.iter())
        .map(|x| x.abs())
        .fold(0.0, f64::max);
    assert!(
        free_max_abs > 0.55,
        "{PROP}: unclamped width=2.0 bevel should extend past cube bounds; max abs {free_max_abs}: {free_out}"
    );
    let clamped_dim = dims.iter().copied().fold(0.0, f64::max);
    let free_dim = free_dims.iter().copied().fold(0.0, f64::max);
    assert!(
        free_dim > clamped_dim + 1e-3,
        "{PROP}: unclamped max dimension {free_dim} should exceed clamped {clamped_dim}"
    );
}

#[test]
fn t07d_s03_p4_bevel_modifier_profile_angle_clamp_harden_and_vertex_affect() {
    const PROP: &str = "P-BB-07D-S03-4";
    let sb = Sandbox::new("t07-s03-4").expect("sandbox");
    run_blood(&sb, "s", BUILD_MOD_SCRIPT, true, &[], PROP);

    for name in ["M", "Cy", "Big", "H", "V"] {
        let info = inspect_object(&sb, "s", name, PROP);
        assert_bevel_modifier_row(PROP, name, &info);
    }

    // Profile ordering on M.
    let v_mid = closed_unit_volume(&sb, "s", "M", PROP, "M default profile 0.5");
    set_mod_param(&sb, "s", "M", "profile", 0.15, PROP);
    let v15 = closed_unit_volume(&sb, "s", "M", PROP, "M profile 0.15");
    set_mod_param(&sb, "s", "M", "profile", 0.25, PROP);
    let v25 = closed_unit_volume(&sb, "s", "M", PROP, "M profile 0.25");
    set_mod_param(&sb, "s", "M", "profile", 0.85, PROP);
    let v85 = closed_unit_volume(&sb, "s", "M", PROP, "M profile 0.85");
    assert!(
        v15 < v25 - 1e-5 && v25 < v_mid - 1e-5,
        "{PROP}: profile ordering volume(0.15)={v15} < volume(0.25)={v25} < volume(0.5)={v_mid} expected"
    );
    assert!(
        v_mid < v85 - 1e-5,
        "{PROP}: profile ordering volume(0.5)={v_mid} must be < volume(0.85)={v85} - 1e-5"
    );

    // Angle limit on the 16-gon cylinder is in radians.
    let cy0 = inspect_mesh(&sb, "s", "Cy", PROP);
    assert_closed_inspect(PROP, "Cy default angle limit", &cy0);
    assert_eq!(
        cy0["genus"].as_u64(),
        Some(0),
        "{PROP}: Cy default genus: {cy0}"
    );
    assert_extents_at_most(PROP, "Cy default", &cy0, 1.04);
    let cy_min0 = json_vec3(&cy0["bbox"]["min"]);
    let cy_max0 = json_vec3(&cy0["bbox"]["max"]);
    let t0 = cy0["triangles"].as_u64().unwrap_or(0);
    set_mod_param(&sb, "s", "Cy", "angle_limit", 0.0872665, PROP);
    let cy1 = inspect_mesh(&sb, "s", "Cy", PROP);
    assert_closed_inspect(PROP, "Cy 5deg angle limit", &cy1);
    assert_eq!(
        cy1["genus"].as_u64(),
        Some(0),
        "{PROP}: Cy 5deg genus: {cy1}"
    );
    assert_extents_at_most(PROP, "Cy 5deg", &cy1, 1.04);
    let t1 = cy1["triangles"].as_u64().unwrap_or(0);
    assert!(
        t1 >= t0 + 8,
        "{PROP}: angle_limit 5deg should bevel side edges of 16-gon: triangles {t0} -> {t1}"
    );
    vec3_near(
        PROP,
        "Cy bbox min preserved",
        json_vec3(&cy1["bbox"]["min"]),
        cy_min0,
        0.02,
    );
    vec3_near(
        PROP,
        "Cy bbox max preserved",
        json_vec3(&cy1["bbox"]["max"]),
        cy_max0,
        0.02,
    );

    // Clamp overlap boolean on Big (width 2.0 on a unit cube).
    closed_unit_volume(&sb, "s", "Big", PROP, "Big clamped");
    let big0_inv = inspect_mesh(&sb, "s", "Big", PROP);
    assert_centered_bounds(PROP, "Big clamped", &big0_inv, 0.5 + 1e-4);
    set_mod_param(&sb, "s", "Big", "use_clamp_overlap", 0.0, PROP);
    let big1 = inspect_mesh(&sb, "s", "Big", PROP);
    assert!(
        max_abs_bbox(&big1) > 0.55,
        "{PROP}: unclamped Big modifier bbox should exceed 0.55: {big1}"
    );

    // Harden normals on H must leave geometry unchanged and keep normals valid.
    let h0 = inspect_mesh(&sb, "s", "H", PROP);
    assert_closed_inspect(PROP, "H before harden", &h0);
    let h0_vol = json_num(&h0["signed_volume"]);
    let e0 = eval_object(&sb, "s", "H", PROP);
    assert_normals_valid(PROP, "H before harden", &e0.row, &e0.positions);
    set_mod_param(&sb, "s", "H", "harden_normals", 1.0, PROP);
    let h1 = inspect_mesh(&sb, "s", "H", PROP);
    assert_closed_inspect(PROP, "H after harden", &h1);
    near(
        PROP,
        "H harden volume unchanged",
        json_num(&h1["signed_volume"]),
        h0_vol,
        1e-5,
    );
    let e1 = eval_object(&sb, "s", "H", PROP);
    assert_normals_valid(PROP, "H after harden", &e1.row, &e1.positions);
    assert_eq!(
        e0.faces, e1.faces,
        "{PROP}: harden_normals changed evaluated faces"
    );
    assert_eq!(
        e0.positions.len(),
        e1.positions.len(),
        "{PROP}: harden_normals changed evaluated vertex count"
    );
    for (i, (a, b)) in e0.positions.iter().zip(e1.positions.iter()).enumerate() {
        vec3_near(PROP, &format!("H harden pos {i}"), *a, *b, 1e-5);
    }

    // Vertex affect (flags bit 0) on V is distinct from edge affect on M.
    let vinfo = inspect_mesh(&sb, "s", "V", PROP);
    assert_closed_inspect(PROP, "V vertex affect", &vinfo);
    assert_eq!(
        vinfo["genus"].as_u64(),
        Some(0),
        "{PROP}: V vertex affect genus: {vinfo}"
    );
    let vtris = vinfo["triangles"].as_u64().unwrap_or(0);
    assert!(
        vtris > 12,
        "{PROP}: V vertex affect triangles {vtris} should exceed base cube 12"
    );
    let v_vol = json_num(&vinfo["signed_volume"]);
    assert!(
        (v_vol - v_mid).abs() > 1e-3,
        "{PROP}: vertex-affect volume {v_vol} should differ from edge baseline {v_mid}"
    );
}

#[test]
#[ignore = "known-bug: crates/ba-core/src/blend_bridge/bevel_vmesh.rs:468-478 — tri_corner_test takes offset_l from b.edges (which can be an unbeveled diagonal on a triangulated cube) and falls back to adj_vmesh (line 540), so profile=1.0 seg=2 overshoots the unit cube (bbox max 0.505656, vol 1.0001646 vs Blender 5.3 max 0.5, vol 1.0)"]
fn t07d_s03_p4c_bevel_modifier_profile_one_stays_within_cube() {
    const PROP: &str = "P-BB-07D-S03-4C";
    let sb = Sandbox::new("t07-s03-4c").expect("sandbox");
    run_blood(&sb, "s", BUILD_MOD_SCRIPT, true, &[], PROP);
    set_mod_param(&sb, "s", "M", "profile", 1.0, PROP);
    let v = inspect_mesh(&sb, "s", "M", PROP);
    assert_centered_bounds(PROP, "M profile 1.0", &v, 0.5 + 1e-4);
    closed_unit_volume(&sb, "s", "M", PROP, "M profile 1.0");
}

#[test]
fn t07d_s03_p4b_bevel_modifier_profile_zero_square_in_parity() {
    // On a triangulated unit cube with width=0.1, segments=2, profile=0.0
    // (square-in), stock Blender 5.3 yields 56 verts, 108 tris, 0 boundary and
    // 0 non-manifold edges, bbox [-0.5, 0.5]^3, and exact volume
    // 1 - 12*(0.1^2*0.8) - 8*(0.1^3) = 0.896 (with 8 zero-area corner tris).
    const PROP: &str = "P-BB-07D-S03-4B";
    let sb = Sandbox::new("t07-s03-4b").expect("sandbox");
    run_blood(&sb, "s", BUILD_MOD_SCRIPT, true, &[], PROP);
    set_mod_param(&sb, "s", "M", "profile", 0.15, PROP);
    let v15 = closed_unit_volume(&sb, "s", "M", PROP, "M profile 0.15");
    set_mod_param(&sb, "s", "M", "profile", 0.0, PROP);
    let info = inspect_mesh(&sb, "s", "M", PROP);
    assert_eq!(info["boundary_edges"].as_u64(), Some(0), "{PROP}: boundary edges: {info}");
    assert_eq!(info["non_manifold_edges"].as_u64(), Some(0), "{PROP}: non-manifold: {info}");
    assert_eq!(info["vertices"].as_u64(), Some(56), "{PROP}: vertices: {info}");
    assert_eq!(info["triangles"].as_u64(), Some(108), "{PROP}: triangles: {info}");
    assert_centered_bounds(PROP, "M profile 0.0", &info, 0.5 + 1e-4);
    let v0 = json_num(&info["signed_volume"]);
    near(PROP, "M profile 0.0 exact square-in volume", v0, 0.896, 1e-4);
    assert!(
        v0 < v15 - 1e-6,
        "{PROP}: profile 0.0 volume {v0} should be smaller than profile 0.15 volume {v15}"
    );
}

#[test]
fn t07d_s03_p5_bevel_ex_affect_modes_and_parameter_validation() {
    const PROP: &str = "P-BB-07D-S03-5";
    let sb = Sandbox::new("t07-s03-5").expect("sandbox");

    let edge_args = bevel_ex_args(0.1, 2, 0.5, false);
    run_blood(&sb, "s", BEVEL_EX_SCRIPT, true, &edge_args, PROP);
    let edge = inspect_mesh(&sb, "s", "B", PROP);
    assert_closed_inspect(PROP, "bevel_ex edge", &edge);
    assert_eq!(
        edge["genus"].as_u64(),
        Some(0),
        "{PROP}: bevel_ex edge genus: {edge}"
    );
    assert!(
        edge["triangles"].as_u64().unwrap_or(0) > 12,
        "{PROP}: bevel_ex edge triangles: {edge}"
    );
    assert_centered_bounds(PROP, "bevel_ex edge", &edge, 0.5 + 1e-4);
    let v_edge = json_num(&edge["signed_volume"]);
    assert!(
        (0.85..1.0).contains(&v_edge),
        "{PROP}: bevel_ex edge volume {v_edge} outside (0.85, 1.0)"
    );
    let eval_edge = eval_object(&sb, "s", "B", PROP);
    assert_face_geometry(
        PROP,
        "bevel_ex edge",
        &eval_edge.positions,
        &eval_edge.faces,
        1e-10,
    );

    let vert_args = bevel_ex_args(0.1, 2, 0.5, true);
    run_blood(&sb, "s", BEVEL_EX_SCRIPT, true, &vert_args, PROP);
    let vert = inspect_mesh(&sb, "s", "B", PROP);
    assert_closed_inspect(PROP, "bevel_ex vertex", &vert);
    assert_eq!(
        vert["genus"].as_u64(),
        Some(0),
        "{PROP}: bevel_ex vertex genus: {vert}"
    );
    assert!(
        vert["triangles"].as_u64().unwrap_or(0) > 12,
        "{PROP}: bevel_ex vertex triangles: {vert}"
    );
    assert_centered_bounds(PROP, "bevel_ex vertex", &vert, 0.5 + 1e-4);
    let v_vertex = json_num(&vert["signed_volume"]);
    assert!(
        (0.80..1.0).contains(&v_vertex),
        "{PROP}: bevel_ex vertex volume {v_vertex} outside (0.80, 1.0)"
    );
    assert!(
        (v_edge - v_vertex).abs() > 1e-3,
        "{PROP}: edge volume {v_edge} and vertex volume {v_vertex} must differ by > 1e-3"
    );
    let eval_vert = eval_object(&sb, "s", "B", PROP);
    assert_face_geometry(
        PROP,
        "bevel_ex vertex",
        &eval_vert.positions,
        &eval_vert.faces,
        1e-10,
    );

    // Vertex mode profile ordering.
    let a15 = bevel_ex_args(0.1, 2, 0.15, true);
    run_blood(&sb, "s", BEVEL_EX_SCRIPT, true, &a15, PROP);
    let p15 = inspect_mesh(&sb, "s", "B", PROP);
    assert_closed_inspect(PROP, "bevel_ex vertex profile 0.15", &p15);
    let vp15 = json_num(&p15["signed_volume"]);
    let a85 = bevel_ex_args(0.1, 2, 0.85, true);
    run_blood(&sb, "s", BEVEL_EX_SCRIPT, true, &a85, PROP);
    let p85 = inspect_mesh(&sb, "s", "B", PROP);
    assert_closed_inspect(PROP, "bevel_ex vertex profile 0.85", &p85);
    let vp85 = json_num(&p85["signed_volume"]);
    assert!(
        vp15 < vp85 - 1e-5,
        "{PROP}: vertex profile ordering volume(0.15)={vp15} must be < volume(0.85)={vp85} - 1e-5"
    );

    // Blood-level parameter validation on bevel_ex and bevel.
    for args in [
        bevel_ex_args(0.0, 2, 0.5, false),
        bevel_ex_args(-0.05, 2, 0.5, false),
        bevel_ex_args(0.1, 0, 0.5, false),
        bevel_ex_args(0.1, 2, -0.01, false),
        bevel_ex_args(0.1, 2, 1.01, false),
    ] {
        let _ = run_blood_err(&sb, "s", BEVEL_EX_SCRIPT, true, &args, PROP);
    }
    let _ = run_blood_err(
        &sb,
        "s",
        BEVEL_CUBE_SCRIPT,
        true,
        &[arg_f("w", 0.5), arg_u("segs", 1)],
        PROP,
    );

    // CLI schema validation on mesh.bmesh_ops bevel, transactional rollback.
    run_blood(&sb, "s", BEVEL_EX_SCRIPT, true, &edge_args, PROP);
    let baseline = inspect_mesh(&sb, "s", "B", PROP);
    let base_verts = baseline["vertices"].as_u64();
    let base_tris = baseline["triangles"].as_u64();
    let base_vol = json_num(&baseline["signed_volume"]);
    let bad_ops = [
        json!({"op": "bevel", "offset": -0.1, "segments": 1, "affect": "EDGES", "profile": 0.5, "clamp_overlap": true}),
        json!({"op": "bevel", "offset": 0.1, "segments": 0, "affect": "EDGES", "profile": 0.5, "clamp_overlap": true}),
        json!({"op": "bevel", "offset": 0.1, "segments": 33, "affect": "EDGES", "profile": 0.5, "clamp_overlap": true}),
        json!({"op": "bevel", "offset": 0.1, "segments": 1, "affect": "EDGES", "profile": 1.5, "clamp_overlap": true}),
        json!({"op": "bevel", "offset": 0.1, "segments": 1, "affect": "EDGES", "profile": -0.01, "clamp_overlap": true}),
        json!({"op": "bevel", "offset": 0.1, "segments": 1, "affect": "BOTH", "profile": 0.5, "clamp_overlap": true}),
    ];
    for op in bad_ops {
        let _ = rpc_err_code(
            &sb,
            "s",
            "mesh.bmesh_ops",
            json!({"object": "B", "ops": [op]}),
            "VALIDATION_ERROR",
            PROP,
        );
        let after = inspect_mesh(&sb, "s", "B", PROP);
        assert_eq!(
            after["vertices"].as_u64(),
            base_verts,
            "{PROP}: rejected bmesh_ops bevel changed vertices: {after}"
        );
        assert_eq!(
            after["triangles"].as_u64(),
            base_tris,
            "{PROP}: rejected bmesh_ops bevel changed triangles: {after}"
        );
        near(
            PROP,
            "rejected bmesh_ops bevel left volume unchanged",
            json_num(&after["signed_volume"]),
            base_vol,
            1e-6,
        );
    }
}

#[test]
#[ignore = "known-bug: crates/ba-core/src/bmesh/bevel.rs:137 — bmesh_ops bevel ignores schema defaults: offset defaults to 0.0 (no-op instead of 0.05) and clamp_overlap defaults to false at line 139 (instead of true)"]
fn t07d_s03_p6_bmesh_ops_bevel_default_omission_spec_mismatch() {
    const PROP: &str = "P-BB-07D-S03-6";
    let sb = Sandbox::new("t07-s03-6").expect("sandbox");

    // Schema documents offset default 0.05; omitting it must still bevel.
    run_blood(
        &sb,
        "s",
        CREATE_BOX_SCRIPT,
        true,
        &[arg_s("name", "Def")],
        PROP,
    );
    let _ = rpc_ok(
        &sb,
        "s",
        "mesh.bmesh_ops",
        json!({
            "object": "Def",
            "ops": [{"op": "bevel", "segments": 1, "affect": "EDGES", "profile": 0.5}]
        }),
        PROP,
    );
    let def = inspect_mesh(&sb, "s", "Def", PROP);
    assert_closed_inspect(PROP, "Def default offset", &def);
    let dv = def["vertices"].as_u64().unwrap_or(0);
    let dt = def["triangles"].as_u64().unwrap_or(0);
    assert!(
        dv > 8 && dt > 12,
        "{PROP}: schema default offset=0.05 should bevel the cube, got vertices={dv} triangles={dt}: {def}"
    );
    let dvol = json_num(&def["signed_volume"]);
    assert!(
        dvol < 1.0 - 1e-3,
        "{PROP}: schema default offset=0.05 should cut cube volume, got {dvol}: {def}"
    );

    // Schema documents clamp_overlap default true; omitting it must clamp width 2.0.
    run_blood(
        &sb,
        "s",
        CREATE_BOX_SCRIPT,
        false,
        &[arg_s("name", "DefClamp")],
        PROP,
    );
    let _ = rpc_ok(
        &sb,
        "s",
        "mesh.bmesh_ops",
        json!({
            "object": "DefClamp",
            "ops": [{"op": "bevel", "offset": 2.0, "segments": 1, "affect": "EDGES", "profile": 0.5}]
        }),
        PROP,
    );
    let clamped = inspect_mesh(&sb, "s", "DefClamp", PROP);
    assert_closed_inspect(PROP, "DefClamp default clamp", &clamped);
    assert_centered_bounds(PROP, "DefClamp default clamp", &clamped, 0.5 + 1e-4);
}
