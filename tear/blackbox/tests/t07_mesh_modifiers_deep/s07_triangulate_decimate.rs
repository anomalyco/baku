//! Wave 2 deep black-box coverage for Triangulate and Decimate:
//! quad-mesh triangulation, concave n-gon OBJ ear clipping, ratio/target
//! decimation, preserve flags, Blood Obj.decimate and two property tests.

use crate::common::{
    arg_f, arg_u, assert_closed_inspect, inspect_mesh, inspect_object, json_num, json_vec3, near,
    near_rel, rpc_err_code, rpc_ok, run_blood, run_blood_err, vec3_near,
};
use ba_tear_bb::{Sandbox, bb_property};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use tear_pbt::prelude::*;

const TRI_PLANES_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.plane("Q0", 1.0, 1.0)?
    let _ = s.plane("Q1", 1.0, 1.0)?
    let _ = s.plane("Q2", 1.0, 1.0)?
    let _ = s.plane("Q3", 1.0, 1.0)?
    let _ = s.plane("Q4", 1.0, 1.0)?
    let _ = s.plane("QP", 1.0, 1.0)?
}
"#;

const SEED_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.plane("Seed", 0.1, 0.1)?
}
"#;

const SPHERES_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = baku.arg_f32("r", 1.0)
    let segs = baku.arg_u32("segs", 24u32)
    let _ = s.sphere("S0", r, segs)?
    let _ = s.sphere("S1", r, segs)?
    let _ = s.sphere("S2", r, segs)?
    let _ = s.sphere("S3", r, segs)?
    let _ = s.sphere("S4", r, segs)?
    let st = s.sphere("ST", r, segs)?
    let _ = st.at(2.0, -1.0, 0.5)?
}
"#;

const DECIMATE_SDK_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = baku.arg_f32("r", 1.0)
    let segs = baku.arg_u32("segs", 24u32)
    let ratio = baku.arg_f32("ratio", 0.5)
    let _ = s.sphere("D", r, segs)?.decimate(ratio)?
}
"#;

const BOXES_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("B", 1.0, 1.0, 1.0)?
    let _ = s.box("B2", 1.0, 1.0, 1.0)?
    let _ = s.box("B3", 1.0, 1.0, 1.0)?
}
"#;

const QUAD_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 1.0)
    let y = baku.arg_f32("y", 1.0)
    let _ = s.plane("Q", x, y)?
}
"#;

const SPHERE_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = baku.arg_f32("r", 1.0)
    let _ = s.sphere("S", r, 24u32)?
}
"#;

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn path_string<P: AsRef<std::path::Path>>(p: P) -> String {
    p.as_ref().to_string_lossy().into_owned()
}

fn eval_mesh(
    sb: &Sandbox,
    session: &str,
    name: &str,
    prop: &str,
) -> (Vec<[f64; 3]>, Vec<Vec<usize>>) {
    let result = rpc_ok(
        sb,
        session,
        "mesh.evaluate",
        json!({"objects": [name], "solver": "BLENDER"}),
        prop,
    );
    let row = &result["results"][0];
    assert_eq!(
        row["object"].as_str(),
        Some(name),
        "{prop}: evaluate object mismatch\n{row}"
    );
    let positions: Vec<[f64; 3]> = row["positions"]
        .as_array()
        .expect("evaluate positions array")
        .iter()
        .map(json_vec3)
        .collect();
    let faces: Vec<Vec<usize>> = row["faces"]
        .as_array()
        .expect("evaluate faces array")
        .iter()
        .map(|face| {
            face.as_array()
                .expect("face array")
                .iter()
                .map(|i| i.as_u64().expect("face index integer") as usize)
                .collect()
        })
        .collect();
    (positions, faces)
}

fn tri_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    0.5 * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt()
}

fn tri_signed_volume(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    (a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0]))
        / 6.0
}

fn tri_area_volume(
    prop: &str,
    what: &str,
    positions: &[[f64; 3]],
    faces: &[Vec<usize>],
) -> (f64, f64, f64) {
    let mut area = 0.0;
    let mut signed_volume = 0.0;
    let mut min_area = f64::INFINITY;
    for (fi, face) in faces.iter().enumerate() {
        assert_eq!(
            face.len(),
            3,
            "{prop}: {what}: face {fi} has {} corners",
            face.len()
        );
        for &idx in face {
            assert!(
                idx < positions.len(),
                "{prop}: {what}: face {fi} index {idx} >= {}",
                positions.len()
            );
        }
        let a = positions[face[0]];
        let b = positions[face[1]];
        let c = positions[face[2]];
        let ta = tri_area(a, b, c);
        min_area = min_area.min(ta);
        area += ta;
        signed_volume += tri_signed_volume(a, b, c);
    }
    (area, signed_volume, min_area)
}

fn assert_topology(prop: &str, what: &str, v: &Value, vertices: u64, triangles: u64) {
    assert_eq!(
        v["vertices"].as_u64(),
        Some(vertices),
        "{prop}: {what}: vertices\n{v}"
    );
    assert_eq!(
        v["triangles"].as_u64(),
        Some(triangles),
        "{prop}: {what}: triangles\n{v}"
    );
    assert_eq!(
        v["genus"].as_i64(),
        Some(0),
        "{prop}: {what}: genus\n{v}"
    );
    assert_eq!(
        v["connected_components"].as_u64(),
        Some(1),
        "{prop}: {what}: connected_components\n{v}"
    );
    assert_closed_inspect(prop, what, v);
}

fn max_position_diff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    assert_eq!(a.len(), b.len(), "position count changed");
    a.iter().zip(b.iter()).fold(0.0_f64, |acc, (p, q)| {
        let d = (p[0] - q[0])
            .abs()
            .max((p[1] - q[1]).abs())
            .max((p[2] - q[2]).abs());
        acc.max(d)
    })
}

fn quant(p: [f64; 3]) -> [i64; 3] {
    [
        (p[0] * 10_000.0).round() as i64,
        (p[1] * 10_000.0).round() as i64,
        (p[2] * 10_000.0).round() as i64,
    ]
}

fn canonical_tri_set(positions: &[[f64; 3]], faces: &[Vec<usize>]) -> Vec<[[i64; 3]; 3]> {
    let mut tris: Vec<[[i64; 3]; 3]> = faces
        .iter()
        .map(|face| {
            assert_eq!(face.len(), 3, "expected triangle face");
            let mut tri = [
                quant(positions[face[0]]),
                quant(positions[face[1]]),
                quant(positions[face[2]]),
            ];
            tri.sort();
            tri
        })
        .collect();
    tris.sort();
    tris
}

fn boundary_edges(
    positions: &[[f64; 3]],
    faces: &[Vec<usize>],
) -> BTreeSet<([i64; 3], [i64; 3])> {
    let mut counts: BTreeMap<([i64; 3], [i64; 3]), usize> = BTreeMap::new();
    for face in faces {
        for (&i, &j) in face.iter().zip(face.iter().cycle().skip(1)) {
            let a = quant(positions[i]);
            let b = quant(positions[j]);
            let key = if a <= b { (a, b) } else { (b, a) };
            *counts.entry(key).or_insert(0) += 1;
        }
    }
    counts
        .into_iter()
        .filter_map(|(key, count)| (count == 1).then_some(key))
        .collect()
}

#[test]
fn t07d_s07_01_triangulate_quad_cube_methods_and_selection() {
    const PROP: &str = "P-BB-07D-S07-1";
    let sb = Sandbox::new("t07-s07-1").expect("sandbox");
    let _ = run_blood(&sb, "s", TRI_PLANES_SCRIPT, true, &[], PROP);

    let methods = ["BEAUTY", "FIXED", "ALTERNATE", "SHORT_EDGE", "LONG_EDGE"];
    let mut triangulated_sets: Vec<(&str, Vec<[[i64; 3]; 3]>)> = Vec::new();
    for (i, method) in methods.iter().enumerate() {
        let name = format!("Q{i}");
        let extrude = rpc_ok(
            &sb,
            "s",
            "mesh.bmesh_ops",
            json!({"object": name, "ops": [{"op": "extrude", "offset": [0.0, 0.0, 1.0]}]}),
            PROP,
        );
        assert_eq!(
            extrude["vertices"].as_u64(),
            Some(8),
            "{PROP}: extrude {name} vertices\n{extrude}"
        );
        assert_eq!(
            extrude["edges"].as_u64(),
            Some(12),
            "{PROP}: extrude {name} edges\n{extrude}"
        );
        assert_eq!(
            extrude["polygons"].as_u64(),
            Some(6),
            "{PROP}: extrude {name} polygons\n{extrude}"
        );
        vec3_near(
            PROP,
            "extruded bbox min",
            json_vec3(&extrude["bbox"]["min"]),
            [-0.5, -0.5, 0.0],
            2e-4,
        );
        vec3_near(
            PROP,
            "extruded bbox max",
            json_vec3(&extrude["bbox"]["max"]),
            [0.5, 0.5, 1.0],
            2e-4,
        );

        let tri = rpc_ok(
            &sb,
            "s",
            "mesh.bmesh_ops",
            json!({
                "object": name,
                "ops": [{
                    "op": "triangulate",
                    "quad_method": method,
                    "ngon_method": "EAR_CLIP"
                }]
            }),
            PROP,
        );
        assert_eq!(
            tri["object"].as_str(),
            Some(name.as_str()),
            "{PROP}: triangulate {name} response\n{tri}"
        );
        assert_eq!(
            tri["ops_applied"],
            json!(["triangulate"]),
            "{PROP}: triangulate {name} ops_applied\n{tri}"
        );
        assert_eq!(
            tri["vertices"].as_u64(),
            Some(8),
            "{PROP}: triangulate {name} vertices\n{tri}"
        );
        assert_eq!(
            tri["edges"].as_u64(),
            Some(18),
            "{PROP}: triangulate {name} edges\n{tri}"
        );
        assert_eq!(
            tri["polygons"].as_u64(),
            Some(12),
            "{PROP}: triangulate {name} polygons\n{tri}"
        );
        vec3_near(
            PROP,
            "triangulated bbox min",
            json_vec3(&tri["bbox"]["min"]),
            [-0.5, -0.5, 0.0],
            2e-4,
        );
        vec3_near(
            PROP,
            "triangulated bbox max",
            json_vec3(&tri["bbox"]["max"]),
            [0.5, 0.5, 1.0],
            2e-4,
        );

        let inspect = inspect_mesh(&sb, "s", &name, PROP);
        assert_topology(
            PROP,
            &format!("{name} {method}"),
            &inspect,
            8,
            12,
        );
        near(
            PROP,
            "triangulated cube signed volume",
            json_num(&inspect["signed_volume"]),
            1.0,
            1e-4,
        );

        let (positions, faces) = eval_mesh(&sb, "s", &name, PROP);
        assert_eq!(
            positions.len(),
            8,
            "{PROP}: {name} evaluated positions"
        );
        assert_eq!(faces.len(), 12, "{PROP}: {name} evaluated faces");
        let (area, face_vol, min_area) =
            tri_area_volume(PROP, &name, &positions, &faces);
        near(PROP, "triangulated cube area", area, 6.0, 1e-4);
        near(PROP, "faces signed volume", face_vol, 1.0, 1e-4);
        assert!(
            min_area > 1e-8,
            "{PROP}: {name}: degenerate triangle area {min_area}"
        );
        triangulated_sets.push((*method, canonical_tri_set(&positions, &faces)));
    }

    let fixed_set = triangulated_sets
        .iter()
        .find(|(m, _)| *m == "FIXED")
        .map(|(_, s)| s)
        .expect("FIXED triangulation set");
    let alternate_set = triangulated_sets
        .iter()
        .find(|(m, _)| *m == "ALTERNATE")
        .map(|(_, s)| s)
        .expect("ALTERNATE triangulation set");
    assert_ne!(
        fixed_set, alternate_set,
        "{PROP}: FIXED and ALTERNATE must choose opposite diagonals"
    );

    let extrude_qp = rpc_ok(
        &sb,
        "s",
        "mesh.bmesh_ops",
        json!({"object": "QP", "ops": [{"op": "extrude", "offset": [0.0, 0.0, 1.0]}]}),
        PROP,
    );
    assert_eq!(
        extrude_qp["polygons"].as_u64(),
        Some(6),
        "{PROP}: QP extrude polygons\n{extrude_qp}"
    );
    let partial = rpc_ok(
        &sb,
        "s",
        "mesh.bmesh_ops",
        json!({"object": "QP", "ops": [{"op": "triangulate", "selection": {"faces": [0, 2]}}]}),
        PROP,
    );
    assert_eq!(
        partial["vertices"].as_u64(),
        Some(8),
        "{PROP}: partial vertices\n{partial}"
    );
    assert_eq!(
        partial["edges"].as_u64(),
        Some(14),
        "{PROP}: partial edges\n{partial}"
    );
    assert_eq!(
        partial["polygons"].as_u64(),
        Some(8),
        "{PROP}: partial polygons\n{partial}"
    );
    assert_eq!(
        partial["ops_applied"],
        json!(["triangulate"]),
        "{PROP}: partial ops_applied\n{partial}"
    );
    let inspect_partial = inspect_mesh(&sb, "s", "QP", PROP);
    assert_topology(PROP, "partial triangulated cube", &inspect_partial, 8, 12);
    near(
        PROP,
        "partial triangulated signed volume",
        json_num(&inspect_partial["signed_volume"]),
        1.0,
        1e-4,
    );
    let (_, partial_faces) = eval_mesh(&sb, "s", "QP", PROP);
    assert_eq!(
        partial_faces.len(),
        8,
        "{PROP}: partial evaluated face count"
    );
    let n3 = partial_faces.iter().filter(|f| f.len() == 3).count();
    let n4 = partial_faces.iter().filter(|f| f.len() == 4).count();
    assert_eq!(n3, 4, "{PROP}: partial selection should triangulate 4 faces");
    assert_eq!(n4, 4, "{PROP}: partial selection should keep 4 quads");

    let full = rpc_ok(
        &sb,
        "s",
        "mesh.bmesh_ops",
        json!({"object": "QP", "ops": [{"op": "triangulate"}]}),
        PROP,
    );
    assert_eq!(
        full["edges"].as_u64(),
        Some(18),
        "{PROP}: QP full edges\n{full}"
    );
    assert_eq!(
        full["polygons"].as_u64(),
        Some(12),
        "{PROP}: QP full polygons\n{full}"
    );
    let (full_pos, full_faces) = eval_mesh(&sb, "s", "QP", PROP);
    assert_eq!(
        full_faces.len(),
        12,
        "{PROP}: QP full evaluated faces"
    );
    let (full_area, full_vol, _) =
        tri_area_volume(PROP, "QP full", &full_pos, &full_faces);
    near(PROP, "QP full area", full_area, 6.0, 1e-4);
    near(PROP, "QP full face volume", full_vol, 1.0, 1e-4);

    let (before_pos, _) = eval_mesh(&sb, "s", "Q0", PROP);
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.bmesh_ops",
        json!({"object": "Q0", "ops": [{"op": "triangulate", "quad_method": "DIAGONAL"}]}),
        "VALIDATION_ERROR",
        PROP,
    );
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.bmesh_ops",
        json!({"object": "Q0", "ops": [{"op": "triangulate", "selection": {"edges": [0]}}]}),
        "VALIDATION_ERROR",
        PROP,
    );
    let (after_pos, after_faces) = eval_mesh(&sb, "s", "Q0", PROP);
    assert_eq!(
        after_faces.len(),
        12,
        "{PROP}: failed ops changed Q0 face count"
    );
    assert!(
        max_position_diff(&before_pos, &after_pos) < 1e-6,
        "{PROP}: failed triangulate mutated Q0 positions"
    );
}

#[test]
fn t07d_s07_02_triangulate_concave_prism_conserves_surface() {
    const PROP: &str = "P-BB-07D-S07-2";
    let sb = Sandbox::new("t07-s07-2").expect("sandbox");

    let outline = [
        (0, 0),
        (3, 0),
        (3, 3),
        (2, 3),
        (2, 1),
        (1, 1),
        (1, 3),
        (0, 3),
    ];
    let mut obj = String::new();
    let mut base = 0usize;
    for name in ["UBeauty", "UEarClip"] {
        obj.push_str(&format!("o {name}\n"));
        for &(x, y) in &outline {
            obj.push_str(&format!("v {x}.0 {y}.0 0.0\n"));
        }
        for &(x, y) in &outline {
            obj.push_str(&format!("v {x}.0 {y}.0 1.0\n"));
        }
        obj.push('f');
        for i in (0..8).rev() {
            obj.push_str(&format!(" {}", base + i + 1));
        }
        obj.push('\n');
        obj.push('f');
        for i in 0..8 {
            obj.push_str(&format!(" {}", base + 8 + i + 1));
        }
        obj.push('\n');
        for i in 0..8 {
            let j = (i + 1) % 8;
            obj.push_str(&format!(
                "f {} {} {} {}\n",
                base + i + 1,
                base + j + 1,
                base + 8 + j + 1,
                base + 8 + i + 1
            ));
        }
        base += 16;
    }
    let _ = sb.write_file("u_prism.obj", obj.as_bytes());
    let _ = run_blood(&sb, "s", SEED_SCRIPT, true, &[], PROP);
    let imported = rpc_ok(
        &sb,
        "s",
        "asset.import",
        json!({"path": path_string(sb.path("u_prism.obj"))}),
        PROP,
    );
    let names: Vec<&str> = imported["datablocks"]["objects"]
        .as_array()
        .expect("imported objects array")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for want in ["UBeauty", "UEarClip"] {
        assert!(
            names.contains(&want),
            "{PROP}: imported objects {names:?} missing {want}"
        );
    }

    for (name, ngon_method) in [("UBeauty", "BEAUTY"), ("UEarClip", "EAR_CLIP")] {
        let (_, pre_faces) = eval_mesh(&sb, "s", name, PROP);
        assert_eq!(
            pre_faces.len(),
            10,
            "{PROP}: {name} OBJ import should keep 10 polygons"
        );
        let n8 = pre_faces.iter().filter(|f| f.len() == 8).count();
        let n4 = pre_faces.iter().filter(|f| f.len() == 4).count();
        assert_eq!(n8, 2, "{PROP}: {name} pre faces with 8 corners");
        assert_eq!(n4, 8, "{PROP}: {name} pre faces with 4 corners");
        let f_tri: usize = pre_faces.iter().map(|f| f.len() - 2).sum();
        assert_eq!(f_tri, 28, "{PROP}: {name} sum(n_i - 2)");

        let pre = inspect_mesh(&sb, "s", name, PROP);
        assert_topology(PROP, &format!("{name} pre"), &pre, 16, 28);
        near(
            PROP,
            "concave prism pre volume",
            json_num(&pre["signed_volume"]),
            7.0,
            1e-3,
        );
        vec3_near(
            PROP,
            "concave prism pre bbox min",
            json_vec3(&pre["bbox"]["min"]),
            [0.0, -1.0, 0.0],
            1e-3,
        );
        vec3_near(
            PROP,
            "concave prism pre bbox max",
            json_vec3(&pre["bbox"]["max"]),
            [3.0, 0.0, 3.0],
            1e-3,
        );

        let tri = rpc_ok(
            &sb,
            "s",
            "mesh.bmesh_ops",
            json!({
                "object": name,
                "ops": [{"op": "triangulate", "ngon_method": ngon_method}]
            }),
            PROP,
        );
        assert_eq!(
            tri["object"].as_str(),
            Some(name),
            "{PROP}: {name} triangulate response\n{tri}"
        );
        assert_eq!(
            tri["ops_applied"],
            json!(["triangulate"]),
            "{PROP}: {name} ops_applied\n{tri}"
        );
        assert_eq!(
            tri["vertices"].as_u64(),
            Some(16),
            "{PROP}: {name} triangulated vertices\n{tri}"
        );
        assert_eq!(
            tri["edges"].as_u64(),
            Some(42),
            "{PROP}: {name} triangulated edges\n{tri}"
        );
        assert_eq!(
            tri["polygons"].as_u64(),
            Some(28),
            "{PROP}: {name} triangulated polygons\n{tri}"
        );
        vec3_near(
            PROP,
            "concave prism triangulated bbox min",
            json_vec3(&tri["bbox"]["min"]),
            [0.0, -1.0, 0.0],
            1e-3,
        );
        vec3_near(
            PROP,
            "concave prism triangulated bbox max",
            json_vec3(&tri["bbox"]["max"]),
            [3.0, 0.0, 3.0],
            1e-3,
        );

        let post = inspect_mesh(&sb, "s", name, PROP);
        assert_topology(
            PROP,
            &format!("{name} {ngon_method} post"),
            &post,
            16,
            28,
        );
        near(
            PROP,
            "concave prism triangulated volume",
            json_num(&post["signed_volume"]),
            7.0,
            1e-3,
        );

        let (positions, faces) = eval_mesh(&sb, "s", name, PROP);
        assert_eq!(
            positions.len(),
            16,
            "{PROP}: {name} triangulated position count"
        );
        assert_eq!(
            faces.len(),
            28,
            "{PROP}: {name} triangulated face count"
        );
        let (area, face_vol, min_area) =
            tri_area_volume(PROP, &format!("{name} {ngon_method}"), &positions, &faces);
        near(
            PROP,
            "concave prism surface area",
            area,
            30.0,
            1e-3,
        );
        near(
            PROP,
            "concave prism face signed volume",
            face_vol,
            7.0,
            1e-3,
        );
        assert!(
            min_area > 1e-6,
            "{PROP}: {name} {ngon_method}: degenerate triangle area {min_area}"
        );
    }
}

#[test]
fn t07d_s07_03_decimate_ratio_monotonicity_transform_and_errors() {
    const PROP: &str = "P-BB-07D-S07-3";
    let sb = Sandbox::new("t07-s07-3").expect("sandbox");
    let sphere_volume = (4.0 / 3.0) * std::f64::consts::PI;

    let args = [arg_f("r", 1.0), arg_u("segs", 24)];
    let _ = run_blood(&sb, "s", SPHERES_SCRIPT, true, &args, PROP);
    let base = inspect_mesh(&sb, "s", "S0", PROP);
    let base_n = base["triangles"].as_u64().expect("base triangles");
    let base_v = base["vertices"].as_u64().expect("base vertices");
    assert!(
        base_n > 100 && base_n.is_multiple_of(2),
        "{PROP}: base sphere triangle count {base_n}"
    );
    assert_eq!(
        base_v,
        base_n / 2 + 2,
        "{PROP}: base sphere Euler vertices"
    );
    assert_topology(PROP, "base sphere", &base, base_v, base_n);
    let base_vol = json_num(&base["signed_volume"]);
    let base_min = json_vec3(&base["bbox"]["min"]);
    let base_max = json_vec3(&base["bbox"]["max"]);

    let ratios = [1.0, 0.75, 0.5, 0.25, 0.1];
    let mut targets = Vec::new();
    for (i, &ratio) in ratios.iter().enumerate() {
        let name = format!("S{i}");
        let out = rpc_ok(
            &sb,
            "s",
            "mesh.decimate",
            json!({"object": name, "ratio": ratio}),
            PROP,
        );
        assert_eq!(
            out["object"].as_str(),
            Some(name.as_str()),
            "{PROP}: {name} decimate response\n{out}"
        );
        let requested = ((base_n as f64 * ratio).round() as u64).max(1);
        let expected = base_n - ((base_n - requested) & !1);
        let actual = out["triangles"].as_u64().expect("decimate triangles");
        assert!(
            actual > 0 && actual.is_multiple_of(2) && actual >= expected && actual <= base_n,
            "{PROP}: {name} ratio {ratio} triangles {actual} should lie in best-effort range [{expected}, {base_n}]\n{out}"
        );
        if ratio == 1.0 {
            assert_eq!(
                actual, base_n,
                "{PROP}: {name} ratio 1.0 must be a no-op\n{out}"
            );
        } else {
            assert!(
                actual < base_n,
                "{PROP}: {name} ratio {ratio} did not reduce below {base_n}\n{out}"
            );
        }
        assert_eq!(
            out["vertices"].as_u64(),
            Some(actual / 2 + 2),
            "{PROP}: {name} ratio {ratio} vertices\n{out}"
        );
        let insp = inspect_mesh(&sb, "s", &name, PROP);
        assert_topology(
            PROP,
            &format!("{name} ratio {ratio}"),
            &insp,
            actual / 2 + 2,
            actual,
        );
        let vol = json_num(&insp["signed_volume"]);
        let bbox_tol = match ratio {
            1.0 | 0.75 | 0.5 => 0.08,
            0.25 => 0.12,
            _ => 0.18,
        };
        if ratio == 1.0 {
            near(PROP, "ratio 1.0 volume", vol, base_vol, 1e-4);
            vec3_near(
                PROP,
                "ratio 1.0 bbox min",
                json_vec3(&insp["bbox"]["min"]),
                base_min,
                1e-4,
            );
            vec3_near(
                PROP,
                "ratio 1.0 bbox max",
                json_vec3(&insp["bbox"]["max"]),
                base_max,
                1e-4,
            );
        } else {
            let vol_rel = match ratio {
                0.75 => 0.06,
                0.5 => 0.08,
                0.25 => 0.12,
                _ => 0.15,
            };
            near_rel(
                PROP,
                &format!("{name} ratio {ratio} volume"),
                vol,
                base_vol,
                vol_rel,
                1e-6,
            );
            vec3_near(
                PROP,
                &format!("{name} ratio {ratio} bbox min"),
                json_vec3(&insp["bbox"]["min"]),
                base_min,
                bbox_tol,
            );
            vec3_near(
                PROP,
                &format!("{name} ratio {ratio} bbox max"),
                json_vec3(&insp["bbox"]["max"]),
                base_max,
                bbox_tol,
            );
        }
        let (positions, faces) = eval_mesh(&sb, "s", &name, PROP);
        assert_eq!(
            faces.len() as u64,
            actual,
            "{PROP}: {name} evaluated face count"
        );
        let (area, face_vol, min_area) =
            tri_area_volume(PROP, &name, &positions, &faces);
        assert!(
            area > 0.0 && min_area > 0.0 && face_vol > 0.0,
            "{PROP}: {name}: area {area}, min_area {min_area}, volume {face_vol}"
        );
        targets.push(actual);
    }
    assert!(
        targets.windows(2).all(|w| w[0] >= w[1]),
        "{PROP}: targets not monotonically non-increasing: {targets:?}"
    );
    assert!(
        targets[1] < targets[0],
        "{PROP}: ratio 0.75 must reduce below ratio 1.0: {targets:?}"
    );
    assert_eq!(targets[0], base_n, "{PROP}: ratio 1.0 must be a no-op");
    assert!(
        targets.iter().all(|t| t.is_multiple_of(2)),
        "{PROP}: targets must be even: {targets:?}"
    );

    // Ratio decimation is best-effort when preserve flags lock sharp edges and
    // UV seams; disabling them must unlock further reduction on the same mesh.
    let tight = rpc_ok(
        &sb,
        "s",
        "mesh.decimate",
        json!({
            "object": "S3",
            "ratio": 0.5,
            "preserve_sharp": false,
            "preserve_uv_seams": false
        }),
        PROP,
    );
    let tight_actual = tight["triangles"].as_u64().expect("tight decimate triangles");
    let tight_req = ((targets[3] as f64 * 0.5).round() as u64).max(1);
    let tight_target = targets[3] - ((targets[3] - tight_req) & !1);
    assert!(
        tight_actual > 0
            && tight_actual.is_multiple_of(2)
            && tight_actual >= tight_target
            && tight_actual < targets[3],
        "{PROP}: S3 preserve_sharp=false ratio 0.5 triangles {tight_actual} should reach [{tight_target}, {}) from {}\n{tight}",
        targets[3],
        targets[3]
    );

    let requested_half = ((base_n as f64 * 0.5).round() as u64).max(1);
    let expected_half = base_n - ((base_n - requested_half) & !1);
    let st_out = rpc_ok(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "ST", "ratio": 0.5}),
        PROP,
    );
    assert_eq!(
        st_out["object"].as_str(),
        Some("ST"),
        "{PROP}: ST decimate object\n{st_out}"
    );
    assert_eq!(
        st_out["triangles"].as_u64(),
        Some(expected_half),
        "{PROP}: ST decimate triangles\n{st_out}"
    );
    let st_insp = inspect_mesh(&sb, "s", "ST", PROP);
    assert_topology(
        PROP,
        "ST decimated sphere",
        &st_insp,
        expected_half / 2 + 2,
        expected_half,
    );
    let st_min = json_vec3(&st_insp["bbox"]["min"]);
    let st_max = json_vec3(&st_insp["bbox"]["max"]);
    let st_center = [
        (st_min[0] + st_max[0]) * 0.5,
        (st_min[1] + st_max[1]) * 0.5,
        (st_min[2] + st_max[2]) * 0.5,
    ];
    vec3_near(
        PROP,
        "ST world bbox center",
        st_center,
        [2.0, -1.0, 0.5],
        0.1,
    );
    near_rel(
        PROP,
        "ST decimated volume",
        json_num(&st_insp["signed_volume"]),
        sphere_volume,
        0.08,
        1e-6,
    );
    let st_obj = inspect_object(&sb, "s", "ST", PROP);
    vec3_near(
        PROP,
        "ST location",
        json_vec3(&st_obj["transform"]["location"]),
        [2.0, -1.0, 0.5],
        1e-5,
    );
    vec3_near(
        PROP,
        "ST rotation_degrees",
        json_vec3(&st_obj["transform"]["rotation_degrees"]),
        [0.0, 0.0, 0.0],
        1e-5,
    );
    vec3_near(
        PROP,
        "ST scale",
        json_vec3(&st_obj["transform"]["scale"]),
        [1.0, 1.0, 1.0],
        1e-5,
    );

    let (before_pos, _) = eval_mesh(&sb, "s", "S0", PROP);
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "S0", "ratio": 0.5, "mode": "planar"}),
        "VALIDATION_ERROR",
        PROP,
    );
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "S0"}),
        "VALIDATION_ERROR",
        PROP,
    );
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "S0", "ratio": 0.5, "target_tris": 100}),
        "VALIDATION_ERROR",
        PROP,
    );
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "S0", "ratio": 0.0}),
        "VALIDATION_ERROR",
        PROP,
    );
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "S0", "ratio": 1.5}),
        "VALIDATION_ERROR",
        PROP,
    );
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "S0", "target_tris": 0}),
        "VALIDATION_ERROR",
        PROP,
    );
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "S0", "ratio": 0.5, "preserve_sharp": "yes"}),
        "VALIDATION_ERROR",
        PROP,
    );
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "S0", "target_tris": base_n + 2}),
        "INVALID_STATE",
        PROP,
    );
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "S0", "target_tris": base_n - 1}),
        "INVALID_STATE",
        PROP,
    );
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "NoSuch", "ratio": 0.5}),
        "NOT_FOUND",
        PROP,
    );
    let (after_pos, _) = eval_mesh(&sb, "s", "S0", PROP);
    assert!(
        max_position_diff(&before_pos, &after_pos) < 1e-6,
        "{PROP}: failed decimate mutated S0 positions"
    );

    let sdk_args = [arg_f("r", 1.0), arg_u("segs", 24), arg_f("ratio", 0.5)];
    let _ = run_blood(&sb, "s", DECIMATE_SDK_SCRIPT, true, &sdk_args, PROP);
    let sdk = inspect_mesh(&sb, "s", "D", PROP);
    assert_eq!(
        sdk["genus"].as_i64(),
        Some(0),
        "{PROP}: Blood decimate genus\n{sdk}"
    );
    assert_eq!(
        sdk["connected_components"].as_u64(),
        Some(1),
        "{PROP}: Blood decimate components\n{sdk}"
    );
    assert_closed_inspect(PROP, "Blood Obj.decimate D", &sdk);
    let sdk_n = sdk["triangles"].as_u64().expect("sdk triangles");
    assert!(
        sdk_n < base_n,
        "{PROP}: Blood decimate did not reduce: {sdk_n} vs {base_n}"
    );
    near_rel(
        PROP,
        "Blood Obj.decimate volume",
        json_num(&sdk["signed_volume"]),
        sphere_volume,
        0.1,
        1e-6,
    );

    let bad_zero = [arg_f("r", 1.0), arg_u("segs", 24), arg_f("ratio", 0.0)];
    let _ = run_blood_err(&sb, "s", DECIMATE_SDK_SCRIPT, true, &bad_zero, PROP);
    let bad_high = [arg_f("r", 1.0), arg_u("segs", 24), arg_f("ratio", 1.5)];
    let _ = run_blood_err(&sb, "s", DECIMATE_SDK_SCRIPT, true, &bad_high, PROP);
}

#[test]
fn t07d_s07_04_decimate_coplanar_dense_cube_preserve_sharp_off() {
    const PROP: &str = "P-BB-07D-S07-4";
    let sb = Sandbox::new("t07-s07-4").expect("sandbox");
    let _ = run_blood(&sb, "s", BOXES_SCRIPT, true, &[], PROP);

    for name in ["B", "B2", "B3"] {
        let sub = rpc_ok(
            &sb,
            "s",
            "mesh.bmesh_ops",
            json!({"object": name, "ops": [{"op": "subdivide", "cuts": 4}]}),
            PROP,
        );
        assert_eq!(
            sub["polygons"].as_u64(),
            Some(300),
            "{PROP}: {name} subdivided polygons\n{sub}"
        );
        let insp = inspect_mesh(&sb, "s", name, PROP);
        assert_eq!(
            insp["triangles"].as_u64(),
            Some(300),
            "{PROP}: {name} subdivided triangles\n{insp}"
        );
        assert!(
            insp["vertices"].as_u64().expect("vertices") > 8,
            "{PROP}: {name} subdivided vertices {insp}"
        );
        assert_eq!(
            insp["genus"].as_i64(),
            Some(0),
            "{PROP}: {name} subdivided genus\n{insp}"
        );
        assert_eq!(
            insp["connected_components"].as_u64(),
            Some(1),
            "{PROP}: {name} subdivided components\n{insp}"
        );
        assert_closed_inspect(PROP, &format!("{name} subdivided cube"), &insp);
        near(
            PROP,
            "subdivided cube volume",
            json_num(&insp["signed_volume"]),
            1.0,
            1e-4,
        );
        vec3_near(
            PROP,
            "subdivided cube bbox min",
            json_vec3(&insp["bbox"]["min"]),
            [-0.5, -0.5, -0.5],
            1e-4,
        );
        vec3_near(
            PROP,
            "subdivided cube bbox max",
            json_vec3(&insp["bbox"]["max"]),
            [0.5, 0.5, 0.5],
            1e-4,
        );
    }

    let out_b = rpc_ok(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "B", "ratio": 0.5, "preserve_sharp": false}),
        PROP,
    );
    assert_eq!(
        out_b["object"].as_str(),
        Some("B"),
        "{PROP}: B decimate object\n{out_b}"
    );
    assert_eq!(
        out_b["triangles"].as_u64(),
        Some(150),
        "{PROP}: B ratio 0.5 triangles\n{out_b}"
    );
    assert_eq!(
        out_b["vertices"].as_u64(),
        Some(77),
        "{PROP}: B ratio 0.5 vertices\n{out_b}"
    );
    let ins_b = inspect_mesh(&sb, "s", "B", PROP);
    assert_topology(PROP, "B decimated ratio 0.5", &ins_b, 77, 150);
    near_rel(
        PROP,
        "B decimated volume",
        json_num(&ins_b["signed_volume"]),
        1.0,
        0.02,
        1e-6,
    );
    vec3_near(
        PROP,
        "B decimated bbox min",
        json_vec3(&ins_b["bbox"]["min"]),
        [-0.5, -0.5, -0.5],
        0.02,
    );
    vec3_near(
        PROP,
        "B decimated bbox max",
        json_vec3(&ins_b["bbox"]["max"]),
        [0.5, 0.5, 0.5],
        0.02,
    );
    let (bp, bf) = eval_mesh(&sb, "s", "B", PROP);
    assert_eq!(bf.len(), 150, "{PROP}: B evaluated face count");
    let (b_area, b_vol, b_min) = tri_area_volume(PROP, "B", &bp, &bf);
    assert!(
        b_area > 0.0 && b_vol > 0.0 && b_min > 0.0,
        "{PROP}: B metrics area {b_area}, vol {b_vol}, min {b_min}"
    );

    let out_b2 = rpc_ok(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "B2", "target_tris": 12, "preserve_sharp": false}),
        PROP,
    );
    assert_eq!(
        out_b2["object"].as_str(),
        Some("B2"),
        "{PROP}: B2 decimate object\n{out_b2}"
    );
    assert_eq!(
        out_b2["triangles"].as_u64(),
        Some(12),
        "{PROP}: B2 target 12 triangles\n{out_b2}"
    );
    assert_eq!(
        out_b2["vertices"].as_u64(),
        Some(8),
        "{PROP}: B2 target 12 vertices\n{out_b2}"
    );
    let ins_b2 = inspect_mesh(&sb, "s", "B2", PROP);
    assert_topology(PROP, "B2 target 12", &ins_b2, 8, 12);
    near_rel(
        PROP,
        "B2 target 12 volume",
        json_num(&ins_b2["signed_volume"]),
        1.0,
        0.05,
        1e-6,
    );
    vec3_near(
        PROP,
        "B2 target 12 bbox min",
        json_vec3(&ins_b2["bbox"]["min"]),
        [-0.5, -0.5, -0.5],
        0.05,
    );
    vec3_near(
        PROP,
        "B2 target 12 bbox max",
        json_vec3(&ins_b2["bbox"]["max"]),
        [0.5, 0.5, 0.5],
        0.05,
    );
    let (b2p, b2f) = eval_mesh(&sb, "s", "B2", PROP);
    assert_eq!(b2f.len(), 12, "{PROP}: B2 evaluated face count");
    let (b2_area, b2_vol, b2_min) = tri_area_volume(PROP, "B2", &b2p, &b2f);
    assert!(
        b2_area > 0.0 && b2_vol > 0.0 && b2_min > 0.0,
        "{PROP}: B2 metrics area {b2_area}, vol {b2_vol}, min {b2_min}"
    );

    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "B3", "target_tris": 12}),
        "INVALID_STATE",
        PROP,
    );
    let ins_b3 = inspect_mesh(&sb, "s", "B3", PROP);
    assert_eq!(
        ins_b3["triangles"].as_u64(),
        Some(300),
        "{PROP}: failed B3 decimate mutated triangles\n{ins_b3}"
    );

    for name in ["B", "B2"] {
        let obj_info = inspect_object(&sb, "s", name, PROP);
        vec3_near(
            PROP,
            "decimated box scale",
            json_vec3(&obj_info["transform"]["scale"]),
            [1.0, 1.0, 1.0],
            1e-5,
        );
        vec3_near(
            PROP,
            "decimated box location",
            json_vec3(&obj_info["transform"]["location"]),
            [0.0, 0.0, 0.0],
            1e-5,
        );
    }
}

#[test]
fn t07d_s07_05_decimate_preserve_boundaries_and_quad_noop() {
    const PROP: &str = "P-BB-07D-S07-5";
    let sb = Sandbox::new("t07-s07-5").expect("sandbox");

    let mut obj = String::new();
    obj.push_str("o QuadCube\n");
    let cube_verts = [
        (-0.5, -0.5, -0.5),
        (0.5, -0.5, -0.5),
        (0.5, 0.5, -0.5),
        (-0.5, 0.5, -0.5),
        (-0.5, -0.5, 0.5),
        (0.5, -0.5, 0.5),
        (0.5, 0.5, 0.5),
        (-0.5, 0.5, 0.5),
    ];
    for (x, y, z) in cube_verts {
        obj.push_str(&format!("v {x} {y} {z}\n"));
    }
    for face in [
        "f 1 4 3 2",
        "f 5 6 7 8",
        "f 1 2 6 5",
        "f 4 8 7 3",
        "f 1 5 8 4",
        "f 2 3 7 6",
    ] {
        obj.push_str(face);
        obj.push('\n');
    }
    let mut base = 8usize;
    for name in ["OpenKeep", "OpenRelax"] {
        obj.push_str(&format!("o {name}\n"));
        for j in 0..6 {
            for i in 0..6 {
                obj.push_str(&format!("v {i}.0 {j}.0 0.0\n"));
            }
        }
        for j in 0..5 {
            for i in 0..5 {
                let idx = |ii: usize, jj: usize| base + jj * 6 + ii + 1;
                obj.push_str(&format!(
                    "f {} {} {} {}\n",
                    idx(i, j),
                    idx(i + 1, j),
                    idx(i + 1, j + 1),
                    idx(i, j + 1)
                ));
            }
        }
        base += 36;
    }
    let _ = sb.write_file("quads.obj", obj.as_bytes());
    let _ = run_blood(&sb, "s", SEED_SCRIPT, true, &[], PROP);
    let imported = rpc_ok(
        &sb,
        "s",
        "asset.import",
        json!({"path": path_string(sb.path("quads.obj"))}),
        PROP,
    );
    let names: Vec<&str> = imported["datablocks"]["objects"]
        .as_array()
        .expect("imported objects array")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for want in ["QuadCube", "OpenKeep", "OpenRelax"] {
        assert!(
            names.contains(&want),
            "{PROP}: imported objects {names:?} missing {want}"
        );
    }

    let noop = rpc_ok(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "QuadCube", "ratio": 1.0}),
        PROP,
    );
    assert_eq!(
        noop["object"].as_str(),
        Some("QuadCube"),
        "{PROP}: QuadCube no-op response\n{noop}"
    );
    assert_eq!(
        noop["triangles"].as_u64(),
        Some(12),
        "{PROP}: QuadCube no-op triangles\n{noop}"
    );
    assert_eq!(
        noop["vertices"].as_u64(),
        Some(8),
        "{PROP}: QuadCube no-op vertices\n{noop}"
    );
    let cube_insp = inspect_mesh(&sb, "s", "QuadCube", PROP);
    assert_topology(PROP, "QuadCube ratio 1.0", &cube_insp, 8, 12);
    near(
        PROP,
        "QuadCube volume",
        json_num(&cube_insp["signed_volume"]),
        1.0,
        1e-4,
    );
    let (cube_pos, cube_faces) = eval_mesh(&sb, "s", "QuadCube", PROP);
    assert_eq!(cube_pos.len(), 8, "{PROP}: QuadCube positions");
    assert_eq!(
        cube_faces.len(),
        6,
        "{PROP}: no-op decimate should preserve 6 quads, got {cube_faces:?}"
    );
    assert!(
        cube_faces.iter().all(|f| f.len() == 4),
        "{PROP}: ratio 1.0 rewrote quads: {cube_faces:?}"
    );

    let (pre_pos, pre_faces) = eval_mesh(&sb, "s", "OpenKeep", PROP);
    assert_eq!(pre_pos.len(), 36, "{PROP}: OpenKeep positions");
    assert_eq!(pre_faces.len(), 25, "{PROP}: OpenKeep quads");
    let pre_insp = inspect_mesh(&sb, "s", "OpenKeep", PROP);
    assert_eq!(
        pre_insp["vertices"].as_u64(),
        Some(36),
        "{PROP}: OpenKeep pre vertices\n{pre_insp}"
    );
    assert_eq!(
        pre_insp["triangles"].as_u64(),
        Some(50),
        "{PROP}: OpenKeep pre triangles\n{pre_insp}"
    );
    assert_eq!(
        pre_insp["watertight"].as_bool(),
        Some(false),
        "{PROP}: OpenKeep pre watertight\n{pre_insp}"
    );
    assert_eq!(
        pre_insp["boundary_edges"].as_u64(),
        Some(20),
        "{PROP}: OpenKeep pre boundary edges\n{pre_insp}"
    );
    assert_eq!(
        pre_insp["non_manifold_edges"].as_u64(),
        Some(0),
        "{PROP}: OpenKeep pre non-manifold edges\n{pre_insp}"
    );
    assert_eq!(
        pre_insp["connected_components"].as_u64(),
        Some(1),
        "{PROP}: OpenKeep pre components\n{pre_insp}"
    );
    let pre_boundary = boundary_edges(&pre_pos, &pre_faces);
    assert_eq!(
        pre_boundary.len(),
        20,
        "{PROP}: OpenKeep computed boundary edges"
    );

    let keep = rpc_ok(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "OpenKeep", "ratio": 0.5, "preserve_boundaries": true}),
        PROP,
    );
    let keep_n = keep["triangles"].as_u64().expect("keep triangles");
    let keep_v = keep["vertices"].as_u64().expect("keep vertices");
    assert!(
        keep_n < 50 && (18..50).contains(&keep_n),
        "{PROP}: OpenKeep triangle count {keep_n}"
    );
    assert!(
        keep_n.is_multiple_of(2),
        "{PROP}: OpenKeep preserve_boundaries target must stay even: {keep_n}"
    );
    let keep_insp = inspect_mesh(&sb, "s", "OpenKeep", PROP);
    assert_eq!(
        keep_insp["triangles"].as_u64(),
        Some(keep_n),
        "{PROP}: OpenKeep post triangles\n{keep_insp}"
    );
    assert_eq!(
        keep_insp["vertices"].as_u64(),
        Some(keep_v),
        "{PROP}: OpenKeep post vertices\n{keep_insp}"
    );
    assert_eq!(
        keep_insp["watertight"].as_bool(),
        Some(false),
        "{PROP}: OpenKeep post watertight\n{keep_insp}"
    );
    assert_eq!(
        keep_insp["boundary_edges"].as_u64(),
        Some(20),
        "{PROP}: preserve_boundaries changed boundary edge count\n{keep_insp}"
    );
    assert_eq!(
        keep_insp["non_manifold_edges"].as_u64(),
        Some(0),
        "{PROP}: OpenKeep post non-manifold\n{keep_insp}"
    );
    assert_eq!(
        keep_insp["connected_components"].as_u64(),
        Some(1),
        "{PROP}: OpenKeep post components\n{keep_insp}"
    );
    let (keep_pos, keep_faces) = eval_mesh(&sb, "s", "OpenKeep", PROP);
    let post_boundary = boundary_edges(&keep_pos, &keep_faces);
    assert_eq!(
        post_boundary, pre_boundary,
        "{PROP}: preserve_boundaries altered the boundary loop"
    );
    let (keep_area, _, keep_min) = tri_area_volume(PROP, "OpenKeep", &keep_pos, &keep_faces);
    near(PROP, "OpenKeep planar area", keep_area, 25.0, 1e-3);
    assert!(
        keep_min > 1e-8,
        "{PROP}: OpenKeep degenerate triangle area {keep_min}"
    );

    let relax = rpc_ok(
        &sb,
        "s",
        "mesh.decimate",
        json!({"object": "OpenRelax", "ratio": 0.5, "preserve_boundaries": false}),
        PROP,
    );
    let relax_n = relax["triangles"].as_u64().expect("relax triangles");
    assert!(
        relax_n > 0 && relax_n < 50,
        "{PROP}: OpenRelax triangle count {relax_n}"
    );
    let relax_insp = inspect_mesh(&sb, "s", "OpenRelax", PROP);
    assert_eq!(
        relax_insp["triangles"].as_u64(),
        Some(relax_n),
        "{PROP}: OpenRelax post triangles\n{relax_insp}"
    );
    assert_eq!(
        relax_insp["watertight"].as_bool(),
        Some(false),
        "{PROP}: OpenRelax post watertight\n{relax_insp}"
    );
    assert_eq!(
        relax_insp["non_manifold_edges"].as_u64(),
        Some(0),
        "{PROP}: OpenRelax post non-manifold\n{relax_insp}"
    );
    assert_eq!(
        relax_insp["connected_components"].as_u64(),
        Some(1),
        "{PROP}: OpenRelax post components\n{relax_insp}"
    );
    let (relax_pos, relax_faces) = eval_mesh(&sb, "s", "OpenRelax", PROP);
    assert_eq!(
        relax_faces.len() as u64,
        relax_n,
        "{PROP}: OpenRelax evaluated face count"
    );
    let (relax_area, _, relax_min) =
        tri_area_volume(PROP, "OpenRelax", &relax_pos, &relax_faces);
    assert!(
        relax_area > 0.0 && relax_min > 1e-8,
        "{PROP}: OpenRelax area {relax_area}, min area {relax_min}"
    );
}

#[test]
fn t07d_s07_06_prop_triangulate_quad_box_invariants() {
    const PROP: &str = "P-BB-07D-S07-6";
    let sb = Sandbox::new("t07-s07-6").expect("sandbox");
    let methods = ["BEAUTY", "FIXED", "ALTERNATE", "SHORT_EDGE", "LONG_EDGE"];
    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::f32_range(0.3..=2.0),
            gens::f32_range(0.3..=2.0),
            gens::f32_range(0.2..=2.5),
            gens::u32_range(0..=4),
        )),
        |_cx, (x, y, z, mi)| {
            let x = round4(f64::from(x));
            let y = round4(f64::from(y));
            let z = round4(f64::from(z));
            let method = methods[mi as usize];
            let args = [arg_f("x", x), arg_f("y", y)];
            let _ = run_blood(&sb, "s", QUAD_SCRIPT, true, &args, PROP);
            let out = rpc_ok(
                &sb,
                "s",
                "mesh.bmesh_ops",
                json!({
                    "object": "Q",
                    "ops": [
                        {"op": "extrude", "offset": [0.0, 0.0, z]},
                        {"op": "triangulate", "quad_method": method, "ngon_method": "EAR_CLIP"}
                    ]
                }),
                PROP,
            );
            assert_eq!(
                out["object"].as_str(),
                Some("Q"),
                "{PROP}: object\n{out}"
            );
            assert_eq!(
                out["ops_applied"],
                json!(["extrude", "triangulate"]),
                "{PROP}: ops_applied\n{out}"
            );
            assert_eq!(
                out["vertices"].as_u64(),
                Some(8),
                "{PROP}: vertices\n{out}"
            );
            assert_eq!(out["edges"].as_u64(), Some(18), "{PROP}: edges\n{out}");
            assert_eq!(
                out["polygons"].as_u64(),
                Some(12),
                "{PROP}: polygons\n{out}"
            );
            vec3_near(
                PROP,
                "bmesh_ops bbox min",
                json_vec3(&out["bbox"]["min"]),
                [-x / 2.0, -y / 2.0, 0.0],
                5e-4,
            );
            vec3_near(
                PROP,
                "bmesh_ops bbox max",
                json_vec3(&out["bbox"]["max"]),
                [x / 2.0, y / 2.0, z],
                5e-4,
            );

            let insp = inspect_mesh(&sb, "s", "Q", PROP);
            assert_eq!(
                insp["vertices"].as_u64(),
                Some(8),
                "{PROP}: inspect vertices\n{insp}"
            );
            assert_eq!(
                insp["triangles"].as_u64(),
                Some(12),
                "{PROP}: inspect triangles\n{insp}"
            );
            assert_eq!(
                insp["genus"].as_i64(),
                Some(0),
                "{PROP}: inspect genus\n{insp}"
            );
            assert_eq!(
                insp["connected_components"].as_u64(),
                Some(1),
                "{PROP}: inspect components\n{insp}"
            );
            assert_closed_inspect(PROP, "PBT quad box", &insp);
            near_rel(
                PROP,
                "PBT volume inspect",
                json_num(&insp["signed_volume"]),
                x * y * z,
                5e-4,
                1e-6,
            );

            let (positions, faces) = eval_mesh(&sb, "s", "Q", PROP);
            assert_eq!(
                positions.len(),
                8,
                "{PROP}: evaluated positions count"
            );
            assert_eq!(faces.len(), 12, "{PROP}: evaluated faces count");
            let (area, face_vol, min_area) =
                tri_area_volume(PROP, "PBT quad box", &positions, &faces);
            near_rel(
                PROP,
                "PBT surface area",
                area,
                2.0 * (x * y + x * z + y * z),
                5e-4,
                1e-6,
            );
            near_rel(
                PROP,
                "PBT face signed volume",
                face_vol,
                x * y * z,
                5e-4,
                1e-6,
            );
            assert!(
                min_area > 1e-8,
                "{PROP}: degenerate triangle area {min_area}"
            );
            assert!(
                face_vol > 0.0,
                "{PROP}: inverted triangulation volume {face_vol}"
            );
        },
    )
    .check();
}

#[test]
fn t07d_s07_07_prop_decimate_sphere_target_volume_euler() {
    const PROP: &str = "P-BB-07D-S07-7";
    let sb = Sandbox::new("t07-s07-7").expect("sandbox");
    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::f32_range(0.5..=2.0),
            gens::f32_range(0.5..=0.9),
        )),
        |_cx, (r, ratio)| {
            let r = round4(f64::from(r));
            let ratio = round4(f64::from(ratio));
            let args = [arg_f("r", r)];
            let _ = run_blood(&sb, "s", SPHERE_SCRIPT, true, &args, PROP);
            let base = inspect_mesh(&sb, "s", "S", PROP);
            let base_n = base["triangles"].as_u64().expect("base triangles");
            assert!(
                base_n > 16 && base_n.is_multiple_of(2),
                "{PROP}: base sphere triangle count {base_n}"
            );
            assert_closed_inspect(PROP, "base sphere", &base);
            let base_vol = json_num(&base["signed_volume"]);
            let base_min = json_vec3(&base["bbox"]["min"]);
            let base_max = json_vec3(&base["bbox"]["max"]);
            let (base_pos, base_faces) = eval_mesh(&sb, "s", "S", PROP);
            let (base_area, base_face_vol, _) =
                tri_area_volume(PROP, "base sphere", &base_pos, &base_faces);
            near_rel(
                PROP,
                "base face volume",
                base_face_vol,
                base_vol,
                1e-4,
                1e-6,
            );

            let requested = ((base_n as f64 * ratio).round() as u64).max(1);
            let expected = base_n - ((base_n - requested) & !1);
            assert!(
                expected < base_n,
                "{PROP}: expected {expected} not below base {base_n}"
            );
            assert!(
                expected > 0 && expected.is_multiple_of(2),
                "{PROP}: expected triangle count {expected}"
            );
            let out = rpc_ok(
                &sb,
                "s",
                "mesh.decimate",
                json!({"object": "S", "ratio": ratio}),
                PROP,
            );
            assert_eq!(
                out["object"].as_str(),
                Some("S"),
                "{PROP}: decimate response\n{out}"
            );
            assert_eq!(
                out["triangles"].as_u64(),
                Some(expected),
                "{PROP}: decimate triangles\n{out}"
            );
            assert_eq!(
                out["vertices"].as_u64(),
                Some(expected / 2 + 2),
                "{PROP}: decimate vertices\n{out}"
            );
            let insp = inspect_mesh(&sb, "s", "S", PROP);
            assert_eq!(
                insp["vertices"].as_u64(),
                Some(expected / 2 + 2),
                "{PROP}: inspect vertices\n{insp}"
            );
            assert_eq!(
                insp["triangles"].as_u64(),
                Some(expected),
                "{PROP}: inspect triangles\n{insp}"
            );
            assert_eq!(
                insp["genus"].as_i64(),
                Some(0),
                "{PROP}: inspect genus\n{insp}"
            );
            assert_eq!(
                insp["connected_components"].as_u64(),
                Some(1),
                "{PROP}: inspect components\n{insp}"
            );
            assert_closed_inspect(PROP, "decimated sphere", &insp);
            let vol = json_num(&insp["signed_volume"]);
            let vol_rel = 0.04 + 0.12 * (1.0 - ratio);
            near_rel(
                PROP,
                "decimated sphere volume",
                vol,
                base_vol,
                vol_rel,
                1e-6,
            );
            let after_min = json_vec3(&insp["bbox"]["min"]);
            let after_max = json_vec3(&insp["bbox"]["max"]);
            let bbox_tol = r * (0.06 + 0.20 * (1.0 - ratio));
            for ((&amin, &bmin), (&amax, &bmax)) in after_min
                .iter()
                .zip(base_min.iter())
                .zip(after_max.iter().zip(base_max.iter()))
            {
                assert!(
                    (amin - bmin).abs() <= bbox_tol,
                    "{PROP}: bbox min drift {amin} vs {bmin}, tol {bbox_tol}"
                );
                assert!(
                    (amax - bmax).abs() <= bbox_tol,
                    "{PROP}: bbox max drift {amax} vs {bmax}, tol {bbox_tol}"
                );
                let after_ext = amax - amin;
                let base_ext = bmax - bmin;
                assert!(
                    after_ext > 0.5 * base_ext,
                    "{PROP}: bbox extent shrank {after_ext} vs {base_ext}"
                );
            }
            let (positions, faces) = eval_mesh(&sb, "s", "S", PROP);
            assert_eq!(
                faces.len() as u64,
                expected,
                "{PROP}: evaluated face count"
            );
            let (area, face_vol, min_area) =
                tri_area_volume(PROP, "decimated sphere", &positions, &faces);
            assert!(
                min_area > 0.0,
                "{PROP}: degenerate triangle area {min_area}"
            );
            near_rel(
                PROP,
                "decimated sphere area",
                area,
                base_area,
                0.35,
                1e-6,
            );
            assert!(
                face_vol > 0.0,
                "{PROP}: negative face volume {face_vol}"
            );
            near_rel(
                PROP,
                "face volume vs inspect",
                face_vol,
                vol,
                1e-4,
                1e-6,
            );
        },
    )
    .check();
}
