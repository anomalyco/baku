//! T07 modifiers deep suite, track `t07-s02` (Wave 2): Subdivision Surface
//! modifier levels 1-3, topology/Euler invariants, volume/hull shrinkage,
//! lifecycle/parameters, destructive `subsurf`, creases contract, evaluated UV
//! continuity, and export `apply_modifiers` paths.

use crate::common::*;
use ba_tear_bb::oracles::read_glb;
use ba_tear_bb::{Sandbox, bb_property};
use serde_json::{Value, json};
use std::collections::HashSet;
use tear_pbt::prelude::*;

fn round4(value: f32) -> f64 {
    (f64::from(value) * 10_000.0).round() / 10_000.0
}

fn eval_row(sb: &Sandbox, session: &str, name: &str, prop: &str) -> Value {
    let result = rpc_ok(
        sb,
        session,
        "mesh.evaluate",
        json!({ "objects": [name], "solver": "BLENDER" }),
        prop,
    );
    result["results"][0].clone()
}

fn parse_positions(prop: &str, what: &str, row: &Value) -> Vec<[f64; 3]> {
    let arr = row["positions"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: positions missing: {row}"));
    assert!(!arr.is_empty(), "{prop}: {what}: empty positions");
    arr.iter()
        .map(|p| {
            let q = json_vec3(p);
            assert!(
                q.iter().all(|v| v.is_finite()),
                "{prop}: {what}: non-finite position {q:?}"
            );
            q
        })
        .collect()
}

fn check_normals(prop: &str, what: &str, row: &Value, want: usize) {
    let arr = row["normals"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: normals missing: {row}"));
    assert_eq!(arr.len(), want, "{prop}: {what}: normals count");
    for (idx, n) in arr.iter().enumerate() {
        let v = json_vec3(n);
        assert!(
            v.iter().all(|x| x.is_finite()),
            "{prop}: {what}: non-finite normal[{idx}] {v:?}"
        );
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!(
            len > 0.5,
            "{prop}: {what}: normal[{idx}] too short: len={len} {v:?}"
        );
    }
}

fn parse_quad_faces(
    prop: &str,
    what: &str,
    row: &Value,
    verts: usize,
    want: usize,
) -> Vec<[usize; 4]> {
    let arr = row["faces"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: faces missing: {row}"));
    assert_eq!(arr.len(), want, "{prop}: {what}: face count");
    arr.iter()
        .enumerate()
        .map(|(fi, face)| {
            let ids = face
                .as_array()
                .unwrap_or_else(|| panic!("{prop}: {what}: face[{fi}] not an array: {face}"));
            assert_eq!(
                ids.len(),
                4,
                "{prop}: {what}: face[{fi}] not a quad: {ids:?}"
            );
            let mut out = [0usize; 4];
            for (k, id) in ids.iter().enumerate() {
                let v = id
                    .as_u64()
                    .unwrap_or_else(|| panic!("{prop}: {what}: face[{fi}] bad index {id}"))
                    as usize;
                assert!(v < verts, "{prop}: {what}: face[{fi}] index {v} out of range");
                out[k] = v;
            }
            let unique: HashSet<usize> = out.iter().copied().collect();
            assert_eq!(
                unique.len(),
                4,
                "{prop}: {what}: face[{fi}] has repeated indices {out:?}"
            );
            out
        })
        .collect()
}

/// Parses an evaluated BLENDER polygon row, asserts all quads/normals/finite
/// positions, and returns `(positions, faces, (V, E, F, V-E+F))`.
type QuadTopology = (Vec<[f64; 3]>, Vec<[usize; 4]>, (usize, usize, usize, i64));

fn quad_topology(
    prop: &str,
    what: &str,
    row: &Value,
    want_v: usize,
    want_f: usize,
) -> QuadTopology {
    let positions = parse_positions(prop, what, row);
    assert_eq!(positions.len(), want_v, "{prop}: {what}: vertex count");
    check_normals(prop, what, row, want_v);
    let faces = parse_quad_faces(prop, what, row, want_v, want_f);
    let mut edges: HashSet<(usize, usize)> = HashSet::new();
    let mut used_verts: HashSet<usize> = HashSet::new();
    for face in &faces {
        for (k, &a) in face.iter().enumerate() {
            let b = face[(k + 1) % 4];
            used_verts.insert(a);
            edges.insert(if a < b { (a, b) } else { (b, a) });
        }
    }
    let v = used_verts.len();
    let e = edges.len();
    let f = faces.len();
    assert_eq!(v, want_v, "{prop}: {what}: referenced vertex count");
    let chi = v as i64 - e as i64 + f as i64;
    (positions, faces, (v, e, f, chi))
}

fn modifier_names(prop: &str, what: &str, detail: &Value) -> Vec<String> {
    detail["modifiers"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: modifiers missing: {detail}"))
        .iter()
        .map(|m| {
            m["name"]
                .as_str()
                .unwrap_or_else(|| panic!("{prop}: {what}: modifier name missing: {m}"))
                .to_owned()
        })
        .collect()
}

fn assert_nested(prop: &str, what: &str, inner: &[[f64; 3]], outer: &[[f64; 3]], tol: f64) {
    for (idx, p) in inner.iter().enumerate() {
        let best = outer
            .iter()
            .map(|q| dist3(*p, *q))
            .fold(f64::INFINITY, f64::min);
        assert!(
            best <= tol,
            "{prop}: {what}: inner vertex[{idx}] {p:?} has no outer match within {tol} (best {best})"
        );
    }
}

fn quads_signed_volume(positions: &[[f64; 3]], faces: &[[usize; 4]]) -> f64 {
    let mut total = 0.0;
    for f in faces {
        for &(i, j, k) in &[(f[0], f[1], f[2]), (f[0], f[2], f[3])] {
            let a = positions[i];
            let b = positions[j];
            let c = positions[k];
            total += a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]);
        }
    }
    total / 6.0
}

const SUBSURF_TOPOLOGY_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let lvl = baku.arg_u32("level", 1u32)
    let q = s.plane("QCube", 1.0, 1.0)?.solidify(1.0, 0.0)?
    let _ = q.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: lvl })?
    let p = s.plane("Open", 1.0, 1.0)?
    let _ = p.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: lvl })?
    let t = s.box("TriBox", 1.0, 1.0, 1.0)?
    let _ = t.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: lvl })?
}
"#;

#[test]
fn t07d_s02_subsurf_levels_1_3_topology_and_euler() {
    let prop = "P-BB-07D-S02-1";
    let sb = Sandbox::new("t07-s02-1").expect("sandbox");
    let session = "s";
    let quad_v = [26usize, 98, 386];
    let quad_tris = [48u64, 192, 768];
    let open_v = [9usize, 25, 81];
    let open_tris = [8u64, 32, 128];
    let open_bound = [8u64, 16, 32];
    let tri_v = [38usize, 146, 578];
    let tri_tris = [72u64, 288, 1152];

    for (idx, lvl) in [1u32, 2, 3].into_iter().enumerate() {
        let _ = run_blood(
            &sb,
            session,
            SUBSURF_TOPOLOGY_SCRIPT,
            true,
            &[arg_u("level", lvl)],
            prop,
        );

        // Closed all-quad cube (plane solidified into 6 quads).
        let q_detail = inspect_object(&sb, session, "QCube", prop);
        assert_eq!(q_detail["mesh"]["vertices"].as_u64(), Some(8), "{prop}: QCube authored verts");
        assert_eq!(q_detail["mesh"]["polygons"].as_u64(), Some(6), "{prop}: QCube authored polys");
        assert_eq!(modifier_names(prop, "QCube", &q_detail), vec!["Sub".to_owned()]);
        let q_inspect = inspect_mesh(&sb, session, "QCube", prop);
        assert_closed_inspect(prop, "QCube", &q_inspect);
        assert_eq!(q_inspect["vertices"].as_u64(), Some(quad_v[idx] as u64), "{prop}: QCube verts L{lvl}");
        assert_eq!(q_inspect["triangles"].as_u64(), Some(quad_tris[idx]), "{prop}: QCube tris L{lvl}");
        assert_eq!(q_inspect["genus"].as_i64(), Some(0), "{prop}: QCube genus L{lvl}");
        assert_eq!(q_inspect["connected_components"].as_u64(), Some(1), "{prop}: QCube comps");
        let q_row = eval_row(&sb, session, "QCube", prop);
        assert_eq!(q_row["solver"].as_str(), Some("BLENDER"), "{prop}: QCube solver");
        let want_qf = 6usize * 4usize.pow(lvl);
        let (_qp, _qfaces, (v, e, f, chi)) =
            quad_topology(prop, "QCube", &q_row, quad_v[idx], want_qf);
        assert_eq!(f, want_qf, "{prop}: QCube quad faces L{lvl}");
        assert_eq!(v, quad_v[idx], "{prop}: QCube eval verts L{lvl}");
        assert_eq!(chi, 2, "{prop}: QCube Euler L{lvl} V={v} E={e} F={f}");
        assert_eq!(e, quad_v[idx] + want_qf - 2, "{prop}: QCube edge count L{lvl}");

        // Open single-quad plane: one disk boundary, pinned to z=0.
        let o_detail = inspect_object(&sb, session, "Open", prop);
        assert_eq!(o_detail["mesh"]["vertices"].as_u64(), Some(4), "{prop}: Open authored verts");
        assert_eq!(o_detail["mesh"]["polygons"].as_u64(), Some(1), "{prop}: Open authored polys");
        assert_eq!(modifier_names(prop, "Open", &o_detail), vec!["Sub".to_owned()]);
        let o_inspect = inspect_mesh(&sb, session, "Open", prop);
        assert_eq!(o_inspect["watertight"].as_bool(), Some(false), "{prop}: Open watertight");
        assert_eq!(o_inspect["boundary_edges"].as_u64(), Some(open_bound[idx]), "{prop}: Open boundary L{lvl}");
        assert_eq!(o_inspect["non_manifold_edges"].as_u64(), Some(0), "{prop}: Open non-manifold");
        assert!(o_inspect["genus"].is_null(), "{prop}: Open genus should be null: {o_inspect}");
        assert_eq!(o_inspect["connected_components"].as_u64(), Some(1), "{prop}: Open comps");
        assert_eq!(o_inspect["vertices"].as_u64(), Some(open_v[idx] as u64), "{prop}: Open verts L{lvl}");
        assert_eq!(o_inspect["triangles"].as_u64(), Some(open_tris[idx]), "{prop}: Open tris L{lvl}");
        let o_row = eval_row(&sb, session, "Open", prop);
        assert_eq!(o_row["solver"].as_str(), Some("BLENDER"), "{prop}: Open solver");
        let want_of = 4usize.pow(lvl);
        let (opos, _ofaces, (v, e, f, chi)) =
            quad_topology(prop, "Open", &o_row, open_v[idx], want_of);
        assert_eq!(f, want_of, "{prop}: Open quad faces L{lvl}");
        assert_eq!(chi, 1, "{prop}: Open Euler L{lvl} V={v} E={e} F={f}");
        for p in &opos {
            assert!(p[2].abs() <= 1.0e-6, "{prop}: Open vertex off z=0: {p:?}");
            for axis in 0..2 {
                assert!(
                    p[axis] >= -0.5 - 1.0e-5 && p[axis] <= 0.5 + 1.0e-5,
                    "{prop}: Open vertex outside authored square: {p:?}"
                );
            }
        }

        // Closed triangulated box: Catmull-Clark turns each triangle into 3 quads.
        let t_detail = inspect_object(&sb, session, "TriBox", prop);
        assert_eq!(t_detail["mesh"]["vertices"].as_u64(), Some(8), "{prop}: TriBox authored verts");
        assert_eq!(t_detail["mesh"]["polygons"].as_u64(), Some(12), "{prop}: TriBox authored polys");
        assert_eq!(modifier_names(prop, "TriBox", &t_detail), vec!["Sub".to_owned()]);
        let t_inspect = inspect_mesh(&sb, session, "TriBox", prop);
        assert_closed_inspect(prop, "TriBox", &t_inspect);
        assert_eq!(t_inspect["vertices"].as_u64(), Some(tri_v[idx] as u64), "{prop}: TriBox verts L{lvl}");
        assert_eq!(t_inspect["triangles"].as_u64(), Some(tri_tris[idx]), "{prop}: TriBox tris L{lvl}");
        assert_eq!(t_inspect["genus"].as_i64(), Some(0), "{prop}: TriBox genus L{lvl}");
        assert_eq!(t_inspect["connected_components"].as_u64(), Some(1), "{prop}: TriBox comps");
        let t_row = eval_row(&sb, session, "TriBox", prop);
        assert_eq!(t_row["solver"].as_str(), Some("BLENDER"), "{prop}: TriBox solver");
        let want_tf = 3usize * 12usize * 4usize.pow(lvl - 1);
        let (_tp, _tfaces, (v, e, f, chi)) =
            quad_topology(prop, "TriBox", &t_row, tri_v[idx], want_tf);
        assert_eq!(f, want_tf, "{prop}: TriBox quad faces L{lvl}");
        assert_eq!(chi, 2, "{prop}: TriBox Euler L{lvl} V={v} E={e} F={f}");
    }
}

const SUBSURF_BOX_PBT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let bx = baku.arg_f32("bx", 1.0)
    let by = baku.arg_f32("by", 1.0)
    let bz = baku.arg_f32("bz", 1.0)
    let a = s.plane("L1", bx, by)?.solidify(bz, 0.0)?
    let _ = a.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    let b = s.plane("L2", bx, by)?.solidify(bz, 0.0)?
    let _ = b.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 2u32 })?
    let c = s.plane("L3", bx, by)?.solidify(bz, 0.0)?
    let _ = c.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 3u32 })?
}
"#;

#[test]
fn t07d_s02_subsurf_volume_bounds_and_hull_pbt() {
    let prop = "P-BB-07D-S02-2";
    let sb = Sandbox::new("t07-s02-2").expect("sandbox");
    let session = "s";
    bb_property(
        prop,
        6,
        gens::tuple((
            gens::f32_range(0.5..=2.0),
            gens::f32_range(0.5..=2.0),
            gens::f32_range(0.5..=2.0),
        )),
        |_cx, val| {
            let (bx_raw, by_raw, bz_raw) = val;
            let bx = round4(bx_raw);
            let by = round4(by_raw);
            let bz = round4(bz_raw);
            let dims = [bx, by, bz];
            let max_dim = bx.max(by).max(bz);
            let tol = 2.0e-3 * max_dim.max(1.0);
            let _ = run_blood(
                &sb,
                session,
                SUBSURF_BOX_PBT_SCRIPT,
                true,
                &[arg_f("bx", bx), arg_f("by", by), arg_f("bz", bz)],
                prop,
            );

            let want_v = [26usize, 98, 386];
            let want_f = [24usize, 96, 384];
            let want_tris = [48u64, 192, 768];
            let names = ["L1", "L2", "L3"];
            let mut vols = [0.0f64; 3];
            let mut all_positions: Vec<Vec<[f64; 3]>> = Vec::new();

            for (idx, name) in names.iter().enumerate() {
                let what = format!("{name} dims=({bx},{by},{bz})");
                let inspect = inspect_mesh(&sb, session, name, prop);
                assert_closed_inspect(prop, &what, &inspect);
                assert_eq!(inspect["genus"].as_i64(), Some(0), "{prop}: {what}: genus");
                assert_eq!(inspect["connected_components"].as_u64(), Some(1), "{prop}: {what}: comps");
                assert_eq!(inspect["vertices"].as_u64(), Some(want_v[idx] as u64), "{prop}: {what}: verts");
                assert_eq!(inspect["triangles"].as_u64(), Some(want_tris[idx]), "{prop}: {what}: tris");
                let limit = [
                    34.0 * bx / 81.0,
                    34.0 * by / 81.0,
                    34.0 * bz / 81.0,
                ];
                bounds_near_inspect(
                    prop,
                    &what,
                    &inspect,
                    [-limit[0], -limit[1], -limit[2]],
                    limit,
                    tol,
                );

                let row = eval_row(&sb, session, name, prop);
                assert_eq!(row["solver"].as_str(), Some("BLENDER"), "{prop}: {what}: solver");
                let (positions, _faces, (v, _e, f, chi)) =
                    quad_topology(prop, &what, &row, want_v[idx], want_f[idx]);
                assert_eq!(v, want_v[idx], "{prop}: {what}: eval verts");
                assert_eq!(f, want_f[idx], "{prop}: {what}: eval quads");
                assert_eq!(chi, 2, "{prop}: {what}: Euler");
                for p in &positions {
                    for axis in 0..3 {
                        assert!(
                            p[axis].abs() <= limit[axis] + tol,
                            "{prop}: {what}: vertex {p:?} escapes limit bbox axis {axis} limit {} tol {tol}",
                            limit[axis]
                        );
                        assert!(
                            p[axis].abs() < dims[axis] / 2.0,
                            "{prop}: {what}: vertex {p:?} escapes authored half-extent axis {axis}"
                        );
                    }
                }
                let vol = json_num(&inspect["signed_volume"]);
                assert!(vol.is_finite() && vol > 0.0, "{prop}: {what}: bad volume {vol}");
                vols[idx] = vol;
                all_positions.push(positions);
            }

            let v0 = bx * by * bz;
            for (idx, &vol) in vols.iter().enumerate() {
                assert!(
                    vol > 0.15 * v0 && vol < 0.95 * v0,
                    "{prop}: L{} volume {vol} outside (0.15,0.95)*V0 {v0}",
                    idx + 1
                );
            }
            assert!(
                vols[0] < v0 * (1.0 - 1.0e-3),
                "{prop}: L1 volume {} did not shrink vs V0 {v0}",
                vols[0]
            );
            assert!(
                vols[1] >= vols[0] - 1.0e-4 * v0,
                "{prop}: L2 volume {} shrank below L1 {}",
                vols[1],
                vols[0]
            );
            assert!(
                vols[2] >= vols[1] - 1.0e-4 * v0,
                "{prop}: L3 volume {} shrank below L2 {}",
                vols[2],
                vols[1]
            );
            assert!(
                vols[2] < v0 * (1.0 - 1.0e-3),
                "{prop}: L3 volume {} did not stay below V0 {v0}",
                vols[2]
            );

            let nest_tol = 1.0e-3 * max_dim.max(1.0);
            assert_nested(prop, "L1 in L2", &all_positions[0], &all_positions[1], nest_tol);
            assert_nested(prop, "L2 in L3", &all_positions[1], &all_positions[2], nest_tol);
        },
    )
    .check();
}

const SUBSURF_LIFECYCLE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let step = baku.arg_i32("step", 0i32)
    if step == 0 {
        let c = s.plane("Cube", 1.0, 1.0)?.solidify(1.0, 0.0)?
        let _ = c.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    }
    if step == 1 {
        let o = s.object("Cube")?
        let _ = o.set_modifier_param("Sub", "levels", 0.0)?
        let _ = o.set_modifier_param("Sub", "render_levels", 0.0)?
    }
    if step == 2 {
        let o = s.object("Cube")?
        let _ = o.set_modifier_param("Sub", "levels", 3.0)?
        let _ = o.set_modifier_param("Sub", "render_levels", 3.0)?
    }
    if step == 3 {
        let o = s.object("Cube")?
        let _ = o.remove_modifier("Sub")?
    }
    if step == 4 {
        let o = s.object("Cube")?
        let _ = o.add_modifier("Sub0", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 0u32 })?
    }
}
"#;

#[test]
fn t07d_s02_subsurf_level0_identity_and_modifier_lifecycle() {
    let prop = "P-BB-07D-S02-3";
    let sb = Sandbox::new("t07-s02-3").expect("sandbox");
    let session = "s";

    // Step 0: create quad cube with Sub surf count=1.
    let _ = run_blood(&sb, session, SUBSURF_LIFECYCLE_SCRIPT, true, &[arg_i("step", 0)], prop);
    let d = inspect_object(&sb, session, "Cube", prop);
    assert_eq!(modifier_names(prop, "Cube", &d), vec!["Sub".to_owned()]);
    let m = inspect_mesh(&sb, session, "Cube", prop);
    assert_closed_inspect(prop, "Cube L1", &m);
    assert_eq!(m["triangles"].as_u64(), Some(48));
    assert_eq!(m["vertices"].as_u64(), Some(26));
    assert_eq!(m["genus"].as_i64(), Some(0));

    // Step 1: levels=0 and render_levels=0 -> exact authored-base identity.
    let _ = run_blood(&sb, session, SUBSURF_LIFECYCLE_SCRIPT, false, &[arg_i("step", 1)], prop);
    let d0 = inspect_object(&sb, session, "Cube", prop);
    assert_eq!(modifier_names(prop, "Cube", &d0), vec!["Sub".to_owned()], "{prop}: modifier still listed at level0");
    let m0 = inspect_mesh(&sb, session, "Cube", prop);
    assert_closed_inspect(prop, "Cube L0", &m0);
    assert_eq!(m0["triangles"].as_u64(), Some(12), "{prop}: L0 tris");
    assert_eq!(m0["vertices"].as_u64(), Some(8), "{prop}: L0 verts");
    near(prop, "L0 volume", json_num(&m0["signed_volume"]), 1.0, 1.0e-4);
    bounds_near_inspect(
        prop,
        "Cube L0",
        &m0,
        [-0.5, -0.5, -0.5],
        [0.5, 0.5, 0.5],
        1.0e-4,
    );
    let row0 = eval_row(&sb, session, "Cube", prop);
    let pos0 = parse_positions(prop, "Cube L0", &row0);
    assert_eq!(pos0.len(), 8, "{prop}: L0 eval verts");
    let faces0 = parse_quad_faces(prop, "Cube L0", &row0, 8, 6);
    assert_eq!(faces0.len(), 6, "{prop}: L0 eval quads");

    // Step 2: levels=3 and render_levels=3 -> level-3 limit surface.
    let _ = run_blood(&sb, session, SUBSURF_LIFECYCLE_SCRIPT, false, &[arg_i("step", 2)], prop);
    let d3 = inspect_object(&sb, session, "Cube", prop);
    assert_eq!(modifier_names(prop, "Cube", &d3), vec!["Sub".to_owned()]);
    let m3 = inspect_mesh(&sb, session, "Cube", prop);
    assert_closed_inspect(prop, "Cube L3", &m3);
    assert_eq!(m3["triangles"].as_u64(), Some(768), "{prop}: L3 tris");
    assert_eq!(m3["vertices"].as_u64(), Some(386), "{prop}: L3 verts");
    assert_eq!(m3["genus"].as_i64(), Some(0));

    // Step 3: remove_modifier -> back to authored base.
    let _ = run_blood(&sb, session, SUBSURF_LIFECYCLE_SCRIPT, false, &[arg_i("step", 3)], prop);
    let dr = inspect_object(&sb, session, "Cube", prop);
    assert!(modifier_names(prop, "Cube", &dr).is_empty(), "{prop}: modifiers after remove");
    let mr = inspect_mesh(&sb, session, "Cube", prop);
    assert_eq!(mr["triangles"].as_u64(), Some(12), "{prop}: removed tris");
    assert_eq!(mr["vertices"].as_u64(), Some(8), "{prop}: removed verts");
    near(prop, "removed volume", json_num(&mr["signed_volume"]), 1.0, 1.0e-4);
    bounds_near_inspect(
        prop,
        "Cube removed",
        &mr,
        [-0.5, -0.5, -0.5],
        [0.5, 0.5, 0.5],
        1.0e-4,
    );

    // Step 4: add_modifier count=0 clamps to level 1.
    let _ = run_blood(&sb, session, SUBSURF_LIFECYCLE_SCRIPT, false, &[arg_i("step", 4)], prop);
    let dz = inspect_object(&sb, session, "Cube", prop);
    assert_eq!(modifier_names(prop, "Cube", &dz), vec!["Sub0".to_owned()], "{prop}: Sub0 listed");
    let mz = inspect_mesh(&sb, session, "Cube", prop);
    assert_closed_inspect(prop, "Cube Sub0", &mz);
    assert_eq!(mz["triangles"].as_u64(), Some(48), "{prop}: count=0 must clamp to level1");
    assert_eq!(mz["vertices"].as_u64(), Some(26));
}

const SUBSURF_DESTRUCTIVE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let b = s.box("Dest", 1.0, 1.0, 1.0)?
    let _ = b.subsurf(1u32)?
    let p = s.plane("Sheet", 1.0, 1.0)?.uv_named("UVMap", [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])?
    let _ = p.subsurf(1u32)?
    let m = s.box("Mod", 1.0, 1.0, 1.0)?
    let _ = m.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
}
"#;

#[test]
fn t07d_s02_subsurf_destructive_subsurf_versus_modifier() {
    let prop = "P-BB-07D-S02-4";
    let sb = Sandbox::new("t07-s02-4").expect("sandbox");
    let session = "s";
    let _ = run_blood(&sb, session, SUBSURF_DESTRUCTIVE_SCRIPT, true, &[], prop);

    // Destructive .subsurf() on closed tri box: applied immediately, no modifier.
    let dest_detail = inspect_object(&sb, session, "Dest", prop);
    assert!(
        modifier_names(prop, "Dest", &dest_detail).is_empty(),
        "{prop}: destructive subsurf must leave no modifier stack"
    );
    assert!(
        dest_detail["mesh"]["vertices"].as_u64().unwrap_or(0) > 8,
        "{prop}: Dest authored mesh not subdivided: {dest_detail}"
    );
    assert!(
        dest_detail["mesh"]["polygons"].as_u64().unwrap_or(0) > 12,
        "{prop}: Dest authored polygons not subdivided: {dest_detail}"
    );
    let dest = inspect_mesh(&sb, session, "Dest", prop);
    assert_closed_inspect(prop, "Dest", &dest);
    assert_eq!(dest["genus"].as_i64(), Some(0), "{prop}: Dest genus");
    assert_eq!(dest["connected_components"].as_u64(), Some(1), "{prop}: Dest comps");
    assert!(dest["triangles"].as_u64().unwrap_or(0) > 12, "{prop}: Dest tris");
    assert!(dest["vertices"].as_u64().unwrap_or(0) > 8, "{prop}: Dest verts");
    let dv = json_num(&dest["signed_volume"]);
    assert!(
        dv.is_finite() && dv > 0.1 && dv < 0.99,
        "{prop}: Dest volume {dv} outside (0.1,0.99) for unit box"
    );

    // Destructive .subsurf() on open UV plane drops UVs and keeps boundary.
    let sheet_detail = inspect_object(&sb, session, "Sheet", prop);
    assert!(
        modifier_names(prop, "Sheet", &sheet_detail).is_empty(),
        "{prop}: Sheet modifiers"
    );
    assert_eq!(
        sheet_detail["mesh"]["has_uv"].as_bool(),
        Some(false),
        "{prop}: destructive subsurf on changed topology must drop UVs: {sheet_detail}"
    );
    assert!(
        sheet_detail["mesh"]["vertices"].as_u64().unwrap_or(0) > 4,
        "{prop}: Sheet authored verts not subdivided: {sheet_detail}"
    );
    assert!(
        sheet_detail["mesh"]["polygons"].as_u64().unwrap_or(0) > 2,
        "{prop}: Sheet authored polys not subdivided: {sheet_detail}"
    );
    let sheet = inspect_mesh(&sb, session, "Sheet", prop);
    assert_eq!(sheet["watertight"].as_bool(), Some(false), "{prop}: Sheet watertight");
    assert!(sheet["boundary_edges"].as_u64().unwrap_or(0) > 0, "{prop}: Sheet boundary");
    assert_eq!(sheet["non_manifold_edges"].as_u64(), Some(0), "{prop}: Sheet non-manifold");
    assert_eq!(sheet["connected_components"].as_u64(), Some(1), "{prop}: Sheet comps");
    assert!(sheet["triangles"].as_u64().unwrap_or(0) > 2, "{prop}: Sheet tris");

    // Modifier Subsurf level1 on the same box: non-destructive, limit surface.
    let mod_detail = inspect_object(&sb, session, "Mod", prop);
    assert_eq!(modifier_names(prop, "Mod", &mod_detail), vec!["Sub".to_owned()]);
    assert_eq!(mod_detail["mesh"]["vertices"].as_u64(), Some(8), "{prop}: Mod authored verts");
    assert_eq!(mod_detail["mesh"]["polygons"].as_u64(), Some(12), "{prop}: Mod authored polys");
    let mm = inspect_mesh(&sb, session, "Mod", prop);
    assert_closed_inspect(prop, "Mod", &mm);
    assert_eq!(mm["triangles"].as_u64(), Some(72), "{prop}: Mod tris");
    assert_eq!(mm["vertices"].as_u64(), Some(38), "{prop}: Mod verts");
}

const SUBSURF_CREASE_BASE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.plane("Sheet", 1.0, 1.0)?
}
"#;

const SUBSURF_CREASE_MODE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mode = baku.arg_i32("mode", 0i32)
    let o = s.object("Sheet")?
    if mode == 1 {
        let _ = o.creases([0.5, 0.5, 0.5])?
    }
    if mode == 2 {
        let _ = o.creases([0.5, 0.5, 0.5, 0.5, 0.5])?
    }
    if mode == 3 {
        let _ = o.creases([1.2, 1.2, 1.2, 1.2])?
    }
    if mode == 4 {
        let _ = o.creases([-0.1, -0.1, -0.1, -0.1])?
    }
    if mode == 5 {
        let _ = o.creases([0.8, 0.8, 0.8, 0.8])?
        let _ = o.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    }
}
"#;

#[test]
fn t07d_s02_subsurf_creases_validation_and_rollback() {
    let prop = "P-BB-07D-S02-5";
    let sb = Sandbox::new("t07-s02-5").expect("sandbox");
    let session = "s";
    let _ = run_blood(&sb, session, SUBSURF_CREASE_BASE_SCRIPT, true, &[], prop);

    let base_detail = inspect_object(&sb, session, "Sheet", prop);
    assert_eq!(base_detail["mesh"]["vertices"].as_u64(), Some(4), "{prop}: Sheet authored verts");
    assert_eq!(base_detail["mesh"]["polygons"].as_u64(), Some(1), "{prop}: Sheet authored polys");
    let base = inspect_mesh(&sb, session, "Sheet", prop);
    assert_eq!(base["watertight"].as_bool(), Some(false));
    assert_eq!(base["boundary_edges"].as_u64(), Some(4));
    assert_eq!(base["triangles"].as_u64(), Some(2));
    assert_eq!(base["vertices"].as_u64(), Some(4));

    for (mode, label) in [(1, "short"), (2, "long"), (3, "high"), (4, "neg")] {
        let _ = run_blood_err(
            &sb,
            session,
            SUBSURF_CREASE_MODE_SCRIPT,
            false,
            &[arg_i("mode", mode)],
            prop,
        );
        let detail = inspect_object(&sb, session, "Sheet", prop);
        assert_eq!(detail["mesh"]["vertices"].as_u64(), Some(4), "{prop}: {label}: mutated verts");
        assert_eq!(detail["mesh"]["polygons"].as_u64(), Some(1), "{prop}: {label}: mutated polys");
        assert!(
            modifier_names(prop, label, &detail).is_empty(),
            "{prop}: {label}: unexpected modifier"
        );
        let insp = inspect_mesh(&sb, session, "Sheet", prop);
        assert_eq!(insp["triangles"].as_u64(), Some(2), "{prop}: {label}: mutated tris");
        assert_eq!(insp["vertices"].as_u64(), Some(4), "{prop}: {label}: mutated mesh verts");
        assert_eq!(insp["boundary_edges"].as_u64(), Some(4), "{prop}: {label}: mutated boundary");
    }

    // Valid crease vector accepted, then Subsurf evaluates normally.
    let _ = run_blood(&sb, session, SUBSURF_CREASE_MODE_SCRIPT, false, &[arg_i("mode", 5)], prop);
    let detail = inspect_object(&sb, session, "Sheet", prop);
    assert_eq!(modifier_names(prop, "Sheet", &detail), vec!["Sub".to_owned()]);
    let insp = inspect_mesh(&sb, session, "Sheet", prop);
    assert_eq!(insp["triangles"].as_u64(), Some(8), "{prop}: valid crease subsurf tris");
    assert_eq!(insp["vertices"].as_u64(), Some(9), "{prop}: valid crease subsurf verts");
    assert_eq!(insp["boundary_edges"].as_u64(), Some(8), "{prop}: valid crease boundary");
    assert_eq!(insp["watertight"].as_bool(), Some(false), "{prop}: valid crease watertight");
    assert_eq!(insp["non_manifold_edges"].as_u64(), Some(0), "{prop}: valid crease non-manifold");
    assert!(insp["genus"].is_null(), "{prop}: valid crease genus null");
    assert_eq!(insp["connected_components"].as_u64(), Some(1), "{prop}: valid crease comps");
    let row = eval_row(&sb, session, "Sheet", prop);
    let (_pos, _faces, (v, _e, f, chi)) = quad_topology(prop, "Sheet creased", &row, 9, 4);
    assert_eq!(v, 9, "{prop}: creased eval verts");
    assert_eq!(f, 4, "{prop}: creased eval quads");
    assert_eq!(chi, 1, "{prop}: creased eval Euler");
}

const SUBSURF_SHARP_CREASE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let smooth = s.plane("Smooth", 1.0, 1.0)?.solidify(1.0, 0.0)?
    let _ = smooth.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 2u32 })?
    let sharp = s.plane("Sharp", 1.0, 1.0)?.solidify(1.0, 0.0)?
    let _ = sharp.creases([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])?
    let _ = sharp.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 2u32 })?
}
"#;

#[test]
#[ignore = "known-bug: crates/ba-geonodes-gpu/src/modifiers/subsurf.rs:202 — Subsurf ignores edge crease weights"]
fn t07d_s02_subsurf_creases_sharpen_limit_surface() {
    let prop = "P-BB-07D-S02-6";
    let sb = Sandbox::new("t07-s02-6").expect("sandbox");
    let session = "s";
    let _ = run_blood(&sb, session, SUBSURF_SHARP_CREASE_SCRIPT, true, &[], prop);
    let smooth = parse_positions(prop, "Smooth", &eval_row(&sb, session, "Smooth", prop));
    let sharp = parse_positions(prop, "Sharp", &eval_row(&sb, session, "Sharp", prop));
    let max_extent = |pts: &[[f64; 3]]| -> f64 {
        pts.iter()
            .flat_map(|p| p.iter())
            .fold(0.0f64, |acc, v| acc.max(v.abs()))
    };
    let smooth_extent = max_extent(&smooth);
    let sharp_extent = max_extent(&sharp);
    assert!(
        smooth_extent <= 34.0 / 81.0 + 2.0e-3,
        "{prop}: uncreased limit cube extent {smooth_extent} exceeds 34/81"
    );
    assert!(
        sharp_extent > 0.47,
        "{prop}: all-edge crease weight 1.0 did not sharpen Subsurf limit surface: sharp extent {sharp_extent}, smooth extent {smooth_extent}"
    );
    assert!(
        sharp_extent > smooth_extent + 0.02,
        "{prop}: creased geometry did not differ from smooth: sharp {sharp_extent} smooth {smooth_extent}"
    );
}

const SUBSURF_UV_SCRIPT: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let lvl = baku.arg_u32("level", 1u32)
    let plane = s.plane("UVPlane", 1.0, 1.0)?.uv_named("UVMap", [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])?
    let _ = plane.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: lvl })?
    let box = s.box("UVBox", 1.0, 1.0, 1.0)?.uv_unwrap("UVMap", "box", 0.0)?
    let _ = box.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: lvl })?
    let m = plane.read_evaluated_mesh()?
    let corners = m.info.corners
    let i = 0u64
    let min_u = m.uvs[0]
    let max_u = m.uvs[0]
    let min_v = m.uvs[1]
    let max_v = m.uvs[1]
    let center = 0i32
    let bad = 0i32
    while i < corners {
        let u = m.uvs[2u64 * i]
        let v = m.uvs[2u64 * i + 1u64]
        if u != u || v != v { bad = bad + 1i32 }
        if u < -0.0001f32 || u > 1.0001f32 || v < -0.0001f32 || v > 1.0001f32 { bad = bad + 1i32 }
        if u < min_u { min_u = u }
        if u > max_u { max_u = u }
        if v < min_v { min_v = v }
        if v > max_v { max_v = v }
        let du = u - 0.5f32
        let dv = v - 0.5f32
        if du > -0.0002f32 && du < 0.0002f32 && dv > -0.0002f32 && dv < 0.0002f32 { center = 1i32 }
        i = i + 1u64
    }
    let a = 0u64
    let max_disc = 0.0f32
    while a < corners {
        let b = a + 1u64
        while b < corners {
            if m.corner_points[a] == m.corner_points[b] {
                let du = m.uvs[2u64 * a] - m.uvs[2u64 * b]
                let dv = m.uvs[2u64 * a + 1u64] - m.uvs[2u64 * b + 1u64]
                if du > max_disc { max_disc = du }
                if du < 0.0f32 - max_disc { max_disc = 0.0f32 - du }
                if dv > max_disc { max_disc = dv }
                if dv < 0.0f32 - max_disc { max_disc = 0.0f32 - dv }
            }
            b = b + 1u64
        }
        a = a + 1u64
    }
    let mb = box.read_evaluated_mesh()?
    let bc = mb.info.corners
    let j = 0u64
    let box_bad = 0i32
    let box_zero = 0i32
    let box_one = 0i32
    while j < bc {
        let u = mb.uvs[2u64 * j]
        let v = mb.uvs[2u64 * j + 1u64]
        if u != u || v != v { box_bad = box_bad + 1i32 }
        if u < -0.0001f32 || u > 1.0001f32 || v < -0.0001f32 || v > 1.0001f32 { box_bad = box_bad + 1i32 }
        if u < 0.0001f32 { box_zero = 1i32 }
        if u > 0.9999f32 { box_one = 1i32 }
        j = j + 1u64
    }
    say("uv ${min_u} ${max_u} ${min_v} ${max_v} ${center} ${max_disc} ${bad} ${box_zero} ${box_one} ${box_bad} ${m.info.faces} ${corners} ${m.info.uvs} ${m.uvs.len()} ${mb.info.faces} ${bc} ${mb.info.uvs} ${mb.uvs.len()}")
}
"#;

#[test]
fn t07d_s02_subsurf_uv_continuity_and_bounds() {
    let prop = "P-BB-07D-S02-7";
    let sb = Sandbox::new("t07-s02-7").expect("sandbox");
    let session = "s";

    for lvl in [1u32, 2, 3] {
        let res = run_blood(&sb, session, SUBSURF_UV_SCRIPT, true, &[arg_u("level", lvl)], prop);
        let out = blood_stdout(&res);
        let line = out
            .lines()
            .find(|l| l.starts_with("uv "))
            .unwrap_or_else(|| panic!("{prop}: missing uv output line in: {out:?}"));
        let vals: Vec<f64> = line
            .split_whitespace()
            .skip(1)
            .map(|t| {
                t.parse::<f64>()
                    .unwrap_or_else(|e| panic!("{prop}: bad uv token {t:?}: {e}"))
            })
            .collect();
        assert_eq!(vals.len(), 18, "{prop}: uv token count: {line}");

        let min_u = vals[0];
        let max_u = vals[1];
        let min_v = vals[2];
        let max_v = vals[3];
        let center = vals[4];
        let max_disc = vals[5];
        let bad = vals[6];
        let box_zero = vals[7];
        let box_one = vals[8];
        let box_bad = vals[9];
        let plane_faces = vals[10];
        let plane_corners = vals[11];
        let plane_uvs = vals[12];
        let plane_uv_len = vals[13];
        let box_faces = vals[14];
        let box_corners = vals[15];
        let box_uvs = vals[16];
        let box_uv_len = vals[17];

        let want_pf = 4usize.pow(lvl) as f64;
        assert_eq!(bad, 0.0, "{prop}: plane UV finite/bounds violations at L{lvl}: {line}");
        assert_eq!(center, 1.0, "{prop}: plane missing (0.5,0.5) UV at L{lvl}: {line}");
        assert!(min_u <= 1.0e-4, "{prop}: plane min_u {min_u} L{lvl}");
        assert!(max_u >= 1.0 - 1.0e-4, "{prop}: plane max_u {max_u} L{lvl}");
        assert!(min_v <= 1.0e-4, "{prop}: plane min_v {min_v} L{lvl}");
        assert!(max_v >= 1.0 - 1.0e-4, "{prop}: plane max_v {max_v} L{lvl}");
        assert!(
            max_disc <= 2.0e-4,
            "{prop}: plane UV discontinuity {max_disc} at shared corners L{lvl}"
        );
        assert_eq!(plane_faces, want_pf, "{prop}: plane faces L{lvl}");
        assert_eq!(plane_corners, 4.0 * want_pf, "{prop}: plane corners L{lvl}");
        assert_eq!(plane_uvs, plane_corners, "{prop}: plane uv elements L{lvl}");
        assert_eq!(plane_uv_len, 2.0 * plane_corners, "{prop}: plane uv floats L{lvl}");

        let want_bf = 36.0 * 4.0f64.powi((lvl - 1) as i32);
        assert_eq!(box_bad, 0.0, "{prop}: box UV violations at L{lvl}: {line}");
        assert_eq!(box_zero, 1.0, "{prop}: box UV did not reach u=0 L{lvl}");
        assert_eq!(box_one, 1.0, "{prop}: box UV did not reach u=1 L{lvl}");
        assert_eq!(box_faces, want_bf, "{prop}: box faces L{lvl}");
        assert_eq!(box_corners, 4.0 * want_bf, "{prop}: box corners L{lvl}");
        assert_eq!(box_uvs, box_corners, "{prop}: box uv elements L{lvl}");
        assert_eq!(box_uv_len, 2.0 * box_corners, "{prop}: box uv floats L{lvl}");

        let insp = inspect_mesh(&sb, session, "UVPlane", prop);
        assert_eq!(insp["triangles"].as_u64(), Some(2 * want_pf as u64), "{prop}: UVPlane tris L{lvl}");
        assert_eq!(insp["boundary_edges"].as_u64(), Some(4 * 2u64.pow(lvl)), "{prop}: UVPlane boundary L{lvl}");
        assert_eq!(insp["watertight"].as_bool(), Some(false), "{prop}: UVPlane watertight L{lvl}");
    }
}

const SUBSURF_READ_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let c = s.plane("Cube", 1.0, 1.0)?.solidify(1.0, 0.0)?
    let _ = c.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 2u32 })?
}
"#;

#[test]
fn t07d_s02_subsurf_export_apply_modifiers_and_evaluate_paths() {
    let prop = "P-BB-07D-S02-8";
    let sb = Sandbox::new("t07-s02-8").expect("sandbox");
    let session = "s";
    let _ = run_blood(&sb, session, SUBSURF_READ_SCRIPT, true, &[], prop);

    // 1. mesh.inspect on level-2 quad cube.
    let insp = inspect_mesh(&sb, session, "Cube", prop);
    assert_closed_inspect(prop, "Cube", &insp);
    assert_eq!(insp["triangles"].as_u64(), Some(192), "{prop}: inspect tris");
    assert_eq!(insp["vertices"].as_u64(), Some(98), "{prop}: inspect verts");
    assert_eq!(insp["genus"].as_i64(), Some(0), "{prop}: inspect genus");
    assert_eq!(insp["connected_components"].as_u64(), Some(1), "{prop}: inspect comps");
    let inspect_vol = json_num(&insp["signed_volume"]);
    let inspect_min = json_vec3(&insp["bbox"]["min"]);
    let inspect_max = json_vec3(&insp["bbox"]["max"]);

    // 2. mesh.evaluate BLENDER: 96 quads, positions/normals agree with inspect.
    let row = eval_row(&sb, session, "Cube", prop);
    assert_eq!(row["solver"].as_str(), Some("BLENDER"), "{prop}: eval solver");
    let (positions, faces, (v, _e, f, chi)) = quad_topology(prop, "Cube", &row, 98, 96);
    assert_eq!(v, 98, "{prop}: eval verts");
    assert_eq!(f, 96, "{prop}: eval quads");
    assert_eq!(chi, 2, "{prop}: eval Euler");
    let mut local_min = [f64::INFINITY; 3];
    let mut local_max = [f64::NEG_INFINITY; 3];
    for p in &positions {
        for axis in 0..3 {
            local_min[axis] = local_min[axis].min(p[axis]);
            local_max[axis] = local_max[axis].max(p[axis]);
        }
    }
    vec3_near(prop, "eval local bbox min vs inspect", local_min, inspect_min, 2.0e-4);
    vec3_near(prop, "eval local bbox max vs inspect", local_max, inspect_max, 2.0e-4);
    let eval_vol = quads_signed_volume(&positions, &faces);
    near_rel(prop, "fan-triangulated eval volume vs inspect", eval_vol, inspect_vol, 1.0e-3, 1.0e-6);

    // 3. apply:true snapshot object is modifier-free and geometry-identical.
    let applied = rpc_ok(
        &sb,
        session,
        "mesh.evaluate",
        json!({ "objects": ["Cube"], "solver": "BLENDER", "apply": true }),
        prop,
    );
    let arow = applied["results"][0].clone();
    assert_eq!(arow["created"].as_str(), Some("Cube.Evaluated"), "{prop}: created name: {arow}");
    let adetail = inspect_object(&sb, session, "Cube.Evaluated", prop);
    assert!(
        modifier_names(prop, "Cube.Evaluated", &adetail).is_empty(),
        "{prop}: evaluated snapshot must have no modifiers"
    );
    assert_eq!(adetail["mesh"]["vertices"].as_u64(), Some(98), "{prop}: snapshot verts");
    assert_eq!(adetail["mesh"]["polygons"].as_u64(), Some(96), "{prop}: snapshot polys");
    let erow = eval_row(&sb, session, "Cube.Evaluated", prop);
    let (epos, efaces, _et) = quad_topology(prop, "Cube.Evaluated", &erow, 98, 96);
    assert_eq!(efaces, faces, "{prop}: snapshot faces differ from evaluated source");
    for (idx, (a, b)) in positions.iter().zip(epos.iter()).enumerate() {
        assert!(
            dist3(*a, *b) <= 1.0e-4,
            "{prop}: snapshot vertex[{idx}] moved: {a:?} vs {b:?}"
        );
    }

    // 4. export.glb apply_modifiers=true: 192 tris, closed welded, limit bbox.
    let true_path = sb.path("sub_true.glb");
    let true_res = rpc_ok(
        &sb,
        session,
        "export.glb",
        json!({
            "path": true_path.to_string_lossy(),
            "objects": ["Cube"],
            "apply_modifiers": true,
        }),
        prop,
    );
    assert_eq!(true_res["objects"].as_u64(), Some(1), "{prop}: glb true objects");
    assert_eq!(true_res["triangles"].as_u64(), Some(192), "{prop}: glb true tris");
    assert_eq!(true_res["degenerate_tris"].as_u64(), Some(0), "{prop}: glb true degenerate");
    assert_eq!(true_res["non_manifold_edges"].as_u64(), Some(0), "{prop}: glb true non-manifold");
    assert!(true_res["vertices"].as_u64().unwrap_or(0) > 0, "{prop}: glb true verts");
    let limit = 34.0 / 81.0;
    vec3_near(
        prop,
        "glb true bounds min",
        json_vec3(&true_res["bounds_yup"]["min"]),
        [-limit, -limit, -limit],
        2.0e-3,
    );
    vec3_near(
        prop,
        "glb true bounds max",
        json_vec3(&true_res["bounds_yup"]["max"]),
        [limit, limit, limit],
        2.0e-3,
    );
    let glb_true = read_glb(&true_path).expect("read glb true");
    let mesh_true = glb_true.extract_mesh(0).expect("extract glb true mesh");
    assert!(mesh_true.all_finite(), "{prop}: glb true mesh non-finite");
    let welded = mesh_true.welded(1.0e-5);
    assert!(
        welded.is_watertight_closed(),
        "{prop}: glb true welded mesh not closed: {:?}",
        welded.edge_stats()
    );

    // 5. export.glb apply_modifiers=false: authored triangulated base, 12 tris.
    let false_path = sb.path("sub_false.glb");
    let false_res = rpc_ok(
        &sb,
        session,
        "export.glb",
        json!({
            "path": false_path.to_string_lossy(),
            "objects": ["Cube"],
            "apply_modifiers": false,
        }),
        prop,
    );
    assert_eq!(false_res["objects"].as_u64(), Some(1), "{prop}: glb false objects");
    assert_eq!(false_res["triangles"].as_u64(), Some(12), "{prop}: glb false tris");
    vec3_near(
        prop,
        "glb false bounds min",
        json_vec3(&false_res["bounds_yup"]["min"]),
        [-0.5, -0.5, -0.5],
        2.0e-3,
    );
    vec3_near(
        prop,
        "glb false bounds max",
        json_vec3(&false_res["bounds_yup"]["max"]),
        [0.5, 0.5, 0.5],
        2.0e-3,
    );
}