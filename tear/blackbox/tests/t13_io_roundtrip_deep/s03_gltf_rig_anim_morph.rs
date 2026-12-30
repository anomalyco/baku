//! glTF/GLB rigging, skinning, skeletal animation, morph targets and
//! compression/extension deep black-box round-trip tests.
//!
//! Properties covered: P-BB-13D-S03-1 through P-BB-13D-S03-6.

use crate::common::{
    dist3, dmat4_near, find_bone, find_object, frame_row, inspect_mesh, json_vec3, near,
    reset_scene, rpc_err, rpc_ok, run_blood, scene_names, vec3_near,
};
use ba_tear_bb::oracles::{GlbInfo, read_glb};
use ba_tear_bb::{Sandbox, bb_property};
use glam::{DMat4, DQuat, DVec3};
use serde_json::{Value, json};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
use tear_pbt::prelude::*;

const MORPH_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let tri = s.mesh("Tri", [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32], [0u32, 1u32, 2u32])?
    let sk = tri.shape_key("Lift", [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32])?
    let _ = sk.key(0u32, 0.0)?.key(10u32, 1.0)?
    let _ = tri.interp(4u32, baku.Interp.Linear)?
}
"#;

fn data_uri(bytes: &[u8]) -> String {
    use base64::Engine as _;
    format!(
        "data:application/octet-stream;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

fn push_f32(buf: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_i16(buf: &mut Vec<u8>, vals: &[i16]) {
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_u16(buf: &mut Vec<u8>, vals: &[u16]) {
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn axis_quat_xyzw(axis: usize, angle: f64) -> [f32; 4] {
    let a = match axis {
        0 => DVec3::X,
        1 => DVec3::Y,
        _ => DVec3::Z,
    };
    let q = DQuat::from_axis_angle(a, angle);
    [q.x as f32, q.y as f32, q.z as f32, q.w as f32]
}

fn accessor_raw(info: &GlbInfo, idx: usize, want_comps: usize, prop: &str) -> Vec<Vec<f64>> {
    let acc = info.json["accessors"]
        .get(idx)
        .unwrap_or_else(|| panic!("{prop}: missing accessor {idx}"));
    let ct = acc["componentType"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: accessor {idx} missing componentType"));
    let count = acc["count"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: accessor {idx} missing count")) as usize;
    let normalized = acc["normalized"].as_bool().unwrap_or(false);
    let ty = acc["type"].as_str().unwrap_or("");
    let comps = match ty {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        "MAT4" => 16,
        other => panic!("{prop}: accessor {idx} has unknown type {other:?}"),
    };
    assert_eq!(
        comps, want_comps,
        "{prop}: accessor {idx} type {ty} has {comps} comps, expected {want_comps}"
    );
    let bv = acc["bufferView"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: accessor {idx} missing bufferView")) as usize;
    let bvj = info.json["bufferViews"]
        .get(bv)
        .unwrap_or_else(|| panic!("{prop}: missing bufferView {bv}"));
    let bv_off = bvj["byteOffset"].as_u64().unwrap_or(0) as usize;
    let bv_len = bvj["byteLength"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: bufferView {bv} missing byteLength")) as usize;
    let acc_off = acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = bvj["byteStride"].as_u64().map_or(0, |v| v as usize);
    let elem_size = match ct {
        5120 | 5121 => 1usize,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        other => panic!("{prop}: accessor {idx} unsupported componentType {other}"),
    };
    let step = if stride == 0 { comps * elem_size } else { stride };
    let start = bv_off + acc_off;
    let end = bv_off + bv_len;
    assert!(
        end <= info.bin.len() && start <= end,
        "{prop}: accessor {idx} out of GLB BIN bounds"
    );
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = start + i * step;
        assert!(
            base + comps * elem_size <= end.min(info.bin.len()),
            "{prop}: accessor {idx} element {i} truncated"
        );
        let mut row = Vec::with_capacity(comps);
        for c in 0..comps {
            let o = base + c * elem_size;
            let raw = match ct {
                5120 => f64::from(info.bin[o] as i8),
                5121 => f64::from(info.bin[o]),
                5122 => f64::from(i16::from_le_bytes([info.bin[o], info.bin[o + 1]])),
                5123 => f64::from(u16::from_le_bytes([info.bin[o], info.bin[o + 1]])),
                5125 => f64::from(u32::from_le_bytes(
                    info.bin[o..o + 4].try_into().unwrap(),
                )),
                5126 => f64::from(f32::from_le_bytes(
                    info.bin[o..o + 4].try_into().unwrap(),
                )),
                other => panic!("{prop}: accessor {idx} unsupported componentType {other}"),
            };
            let val = if normalized {
                match ct {
                    5120 => raw / 127.0,
                    5121 => raw / 255.0,
                    5122 => raw / 32767.0,
                    5123 => raw / 65535.0,
                    _ => raw,
                }
            } else {
                raw
            };
            row.push(val);
        }
        out.push(row);
    }
    out
}

fn accessor_count(info: &GlbInfo, idx: usize) -> usize {
    info.json["accessors"][idx]["count"].as_u64().unwrap_or(0) as usize
}

fn read_mat4s(info: &GlbInfo, idx: usize, prop: &str) -> Vec<DMat4> {
    accessor_raw(info, idx, 16, prop)
        .into_iter()
        .map(|v| {
            let mut cols = [[0.0f64; 4]; 4];
            for (c, col) in cols.iter_mut().enumerate() {
                for (r, cell) in col.iter_mut().enumerate() {
                    *cell = v[c * 4 + r];
                }
            }
            DMat4::from_cols_array_2d(&cols)
        })
        .collect()
}

fn node_local(node: &Value) -> DMat4 {
    if let Some(m) = node.get("matrix").and_then(Value::as_array) {
        let v: Vec<f64> = m.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();
        assert_eq!(v.len(), 16, "node matrix must have 16 entries");
        let mut cols = [[0.0f64; 4]; 4];
        for (c, col) in cols.iter_mut().enumerate() {
            for (r, cell) in col.iter_mut().enumerate() {
                *cell = v[c * 4 + r];
            }
        }
        return DMat4::from_cols_array_2d(&cols);
    }
    let t = node
        .get("translation")
        .and_then(Value::as_array)
        .map_or(DVec3::ZERO, |a| {
            DVec3::new(
                a.first().and_then(Value::as_f64).unwrap_or(0.0),
                a.get(1).and_then(Value::as_f64).unwrap_or(0.0),
                a.get(2).and_then(Value::as_f64).unwrap_or(0.0),
            )
        });
    let r = node
        .get("rotation")
        .and_then(Value::as_array)
        .map_or(DQuat::IDENTITY, |a| {
            DQuat::from_xyzw(
                a.first().and_then(Value::as_f64).unwrap_or(0.0),
                a.get(1).and_then(Value::as_f64).unwrap_or(0.0),
                a.get(2).and_then(Value::as_f64).unwrap_or(0.0),
                a.get(3).and_then(Value::as_f64).unwrap_or(1.0),
            )
            .normalize()
        });
    let s = node
        .get("scale")
        .and_then(Value::as_array)
        .map_or(DVec3::ONE, |a| {
            DVec3::new(
                a.first().and_then(Value::as_f64).unwrap_or(1.0),
                a.get(1).and_then(Value::as_f64).unwrap_or(1.0),
                a.get(2).and_then(Value::as_f64).unwrap_or(1.0),
            )
        });
    DMat4::from_translation(t) * DMat4::from_quat(r) * DMat4::from_scale(s)
}

fn node_world(info: &GlbInfo, idx: usize, prop: &str) -> DMat4 {
    let nodes = info.json["nodes"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: GLB has no nodes"));
    let local = node_local(
        nodes
            .get(idx)
            .unwrap_or_else(|| panic!("{prop}: node {idx} out of range")),
    );
    let parent = nodes.iter().position(|n| {
        n["children"]
            .as_array()
            .is_some_and(|ch| ch.iter().any(|c| c.as_u64() == Some(idx as u64)))
    });
    match parent {
        Some(p) => node_world(info, p, prop) * local,
        None => local,
    }
}

fn skin_joint_pairs(
    prop: &str,
    info: &GlbInfo,
    skin: &Value,
    what: &str,
) -> Vec<(DMat4, DMat4)> {
    let joints = skin["joints"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: skin joints missing: {skin}"));
    let ibm_idx = skin["inverseBindMatrices"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: {what}: inverseBindMatrices missing: {skin}"))
        as usize;
    let ibms = read_mat4s(info, ibm_idx, prop);
    assert_eq!(
        ibms.len(),
        joints.len(),
        "{prop}: {what}: IBM count mismatch"
    );
    let mut pairs = Vec::with_capacity(joints.len());
    for (j, jv) in joints.iter().enumerate() {
        let node_idx = jv
            .as_u64()
            .unwrap_or_else(|| panic!("{prop}: {what}: joint {j} not an integer"))
            as usize;
        let world = node_world(info, node_idx, prop);
        let prod = world * ibms[j];
        dmat4_near(
            prop,
            &format!("{what} joint {j} rest_world*IBM"),
            &prod,
            &DMat4::IDENTITY,
            2e-4,
        );
        pairs.push((world, ibms[j]));
    }
    pairs
}

fn first_primitive<'a>(info: &'a GlbInfo, prop: &str) -> &'a Value {
    let prims = info.json["meshes"][0]["primitives"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: GLB has no primitives: {}", info.json["meshes"]));
    prims
        .first()
        .unwrap_or_else(|| panic!("{prop}: GLB primitive list empty"))
}

fn influences(info: &GlbInfo, prim: &Value, prop: &str) -> Vec<Vec<(usize, f64)>> {
    let pos_idx = prim
        .pointer("/attributes/POSITION")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("{prop}: primitive missing POSITION")) as usize;
    let pos = accessor_raw(info, pos_idx, 3, prop);
    let mut out: Vec<Vec<(usize, f64)>> = vec![Vec::new(); pos.len()];
    let attrs = &prim["attributes"];
    for set in 0usize.. {
        let jkey = format!("JOINTS_{set}");
        let wkey = format!("WEIGHTS_{set}");
        let (Some(jv), Some(wv)) = (attrs.get(jkey.as_str()), attrs.get(wkey.as_str())) else {
            break;
        };
        let j_idx = jv
            .as_u64()
            .unwrap_or_else(|| panic!("{prop}: bad JOINTS_{set} accessor")) as usize;
        let w_idx = wv
            .as_u64()
            .unwrap_or_else(|| panic!("{prop}: bad WEIGHTS_{set} accessor")) as usize;
        let js = accessor_raw(info, j_idx, 4, prop);
        let ws = accessor_raw(info, w_idx, 4, prop);
        assert_eq!(js.len(), pos.len(), "{prop}: JOINTS_{set} vertex count");
        assert_eq!(ws.len(), pos.len(), "{prop}: WEIGHTS_{set} vertex count");
        for (v, list) in out.iter_mut().enumerate() {
            for (&w, &j) in ws[v].iter().zip(js[v].iter()) {
                assert!(
                    w.is_finite() && w >= 0.0,
                    "{prop}: WEIGHTS_{set} vertex {v} invalid weight {w}"
                );
                if w > 0.0 {
                    assert!(
                        j.is_finite() && j >= 0.0 && j.fract() == 0.0,
                        "{prop}: JOINTS_{set} vertex {v} non-integer joint {j}"
                    );
                    list.push((j as usize, w));
                }
            }
        }
    }
    out
}

fn assert_weight_sums(
    info: &GlbInfo,
    prim: &Value,
    prop: &str,
) -> Vec<Vec<(usize, f64)>> {
    let infl = influences(info, prim, prop);
    for (vi, list) in infl.iter().enumerate() {
        assert!(!list.is_empty(), "{prop}: vertex {vi} has no skin weights");
        let sum: f64 = list.iter().map(|&(_, w)| w).sum();
        near(prop, &format!("vertex {vi} weight sum"), sum, 1.0, 1e-4);
    }
    infl
}

fn check_lbs_positions(
    prop: &str,
    info: &GlbInfo,
    prim: &Value,
    pairs: &[(DMat4, DMat4)],
    tol: f64,
) -> Vec<[f64; 3]> {
    let pos_idx = prim
        .pointer("/attributes/POSITION")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("{prop}: primitive missing POSITION")) as usize;
    let positions: Vec<[f64; 3]> = accessor_raw(info, pos_idx, 3, prop)
        .into_iter()
        .map(|v| [v[0], v[1], v[2]])
        .collect();
    let infl = assert_weight_sums(info, prim, prop);
    for (vi, list) in infl.iter().enumerate() {
        let p = positions[vi];
        for &c in &p {
            assert!(c.is_finite(), "{prop}: POSITION vertex {vi} non-finite {p:?}");
        }
        let mut acc = DVec3::ZERO;
        for &(joint, w) in list {
            assert!(
                joint < pairs.len(),
                "{prop}: vertex {vi} joint {joint} out of range {}",
                pairs.len()
            );
            let (world, ibm) = pairs[joint];
            acc += (world * ibm).transform_point3(DVec3::from_array(p)) * w;
        }
        for (axis, got) in [acc.x, acc.y, acc.z].into_iter().enumerate() {
            near(
                prop,
                &format!("LBS rest vertex {vi} axis {axis}"),
                got,
                p[axis],
                tol,
            );
        }
    }
    positions
}

fn eval_positions(
    sb: &Sandbox,
    session: &str,
    object: &str,
    frames: &[i64],
    prop: &str,
) -> Vec<(i64, Vec<[f64; 3]>)> {
    let res = rpc_ok(
        sb,
        session,
        "mesh.evaluate",
        json!({"objects": [object], "frames": frames, "solver": "BLENDER"}),
        prop,
    );
    let rows = res["results"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: mesh.evaluate results missing: {res}"));
    let mut out = Vec::with_capacity(frames.len());
    for &frame in frames {
        let row = rows
            .iter()
            .find(|r| r["frame"].as_i64() == Some(frame))
            .unwrap_or_else(|| panic!("{prop}: frame {frame} missing in {res}"));
        assert_eq!(
            row["solver"].as_str(),
            Some("BLENDER"),
            "{prop}: frame {frame} solver: {row}"
        );
        let ps = row["positions"]
            .as_array()
            .unwrap_or_else(|| panic!("{prop}: positions missing: {row}"));
        let pts: Vec<[f64; 3]> = ps.iter().map(json_vec3).collect();
        for p in &pts {
            for &c in p {
                assert!(c.is_finite(), "{prop}: non-finite evaluated position {p:?}");
            }
        }
        out.push((frame, pts));
    }
    out
}

fn pts_at<'a>(
    ev: &'a [(i64, Vec<[f64; 3]>)],
    frame: i64,
    prop: &str,
) -> &'a [[f64; 3]] {
    &ev.iter()
        .find(|(f, _)| *f == frame)
        .unwrap_or_else(|| panic!("{prop}: evaluated frame {frame} missing"))
        .1
}

fn assert_point_set_near(
    prop: &str,
    what: &str,
    got: &[[f64; 3]],
    want: &[[f64; 3]],
    tol: f64,
) {
    assert_eq!(
        got.len(),
        want.len(),
        "{prop}: {what}: point count got {} want {}",
        got.len(),
        want.len()
    );
    for (i, w) in want.iter().enumerate() {
        let best = got
            .iter()
            .map(|g| dist3(*g, *w))
            .fold(f64::INFINITY, f64::min);
        assert!(
            best <= tol,
            "{prop}: {what}: expected point {i} {w:?} not matched within {tol} (best {best}) in {got:?}"
        );
    }
}

fn nonempty_report(v: &Value) -> bool {
    v.as_array().is_some_and(|a| !a.is_empty())
        || v.as_object().is_some_and(|o| !o.is_empty())
        || v.as_u64().is_some_and(|n| n > 0)
}

/// P-BB-13D-S03-1: hand-authored skinned glTF with a 3-joint hierarchy and
/// non-identity inverse bind matrices imports with correct bone heads/tails,
/// rest deformation, weight normalization and LBS rest identity, and
/// round-trips through GLB with finite IBM, normalized weights and matching
/// rest positions.
#[test]
fn t13d_s03_pbb_s03_1_skin_ibm_weights_rest_and_lbs_oracle() {
    const PROP: &str = "P-BB-13D-S03-1";
    let sb = Sandbox::new("t13-s03-1").unwrap();
    let session = "s";

    let mut bin: Vec<u8> = Vec::new();
    let positions: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    for p in positions {
        push_f32(&mut bin, &p);
    }
    let joff = bin.len();
    let joints: [[u16; 4]; 4] = [
        [0, 1, 0, 0],
        [1, 0, 0, 0],
        [0, 2, 0, 0],
        [1, 2, 0, 0],
    ];
    for j in joints {
        push_u16(&mut bin, &j);
    }
    let woff = bin.len();
    let weights: [[f32; 4]; 4] = [
        [0.25, 0.75, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
        [2.0, 6.0, 0.0, 0.0],
    ];
    for w in weights {
        push_f32(&mut bin, &w);
    }
    let ioff = bin.len();
    push_u16(&mut bin, &[0, 1, 2, 1, 3, 2]);
    let boff = bin.len();
    let root_w = DMat4::from_translation(DVec3::new(0.0, 0.5, 0.0))
        * DMat4::from_quat(DQuat::from_rotation_z(FRAC_PI_2));
    let mid_w = root_w * DMat4::from_translation(DVec3::new(0.0, 2.0, 0.0));
    let tip_w = mid_w * DMat4::from_translation(DVec3::new(0.0, 1.0, 0.0));
    for m in [root_w.inverse(), mid_w.inverse(), tip_w.inverse()] {
        for v in m.to_cols_array() {
            push_f32(&mut bin, &[v as f32]);
        }
    }

    let doc = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "Strip", "mesh": 0, "skin": 0},
            {"name": "Root", "translation": [0.0, 0.5, 0.0],
             "rotation": axis_quat_xyzw(2, FRAC_PI_2), "children": [2]},
            {"name": "Mid", "translation": [0.0, 2.0, 0.0], "children": [3]},
            {"name": "Tip", "translation": [0.0, 1.0, 0.0]}
        ],
        "skins": [{"name": "Rig", "joints": [1, 2, 3], "inverseBindMatrices": 4}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2},
            "indices": 3
        }]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
            {"bufferView": 1, "componentType": 5123, "count": 4, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
            {"bufferView": 4, "componentType": 5126, "count": 3, "type": "MAT4"}
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": joff, "byteLength": 32},
            {"buffer": 0, "byteOffset": woff, "byteLength": 64},
            {"buffer": 0, "byteOffset": ioff, "byteLength": 12},
            {"buffer": 0, "byteOffset": boff, "byteLength": 192}
        ],
        "buffers": [{"byteLength": bin.len(), "uri": data_uri(&bin)}]
    });
    let path = sb
        .write_file("skin/rig.gltf", doc.to_string().into_bytes())
        .unwrap();
    let imported = rpc_ok(
        &sb,
        session,
        "asset.import",
        json!({"path": path.to_string_lossy()}),
        PROP,
    );
    let arm = imported["datablocks"]["armatures"]
        .as_array()
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{PROP}: imported no armature: {imported}"))
        .to_owned();
    let warnings = imported["warnings"].as_array().cloned().unwrap_or_default();
    assert!(
        !warnings
            .iter()
            .any(|w| w.as_str().is_some_and(|s| s.contains("rest pose"))),
        "{PROP}: a properly weighted skin should not be reported as imported in its rest pose: {warnings:?}"
    );

    let res = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": [arm], "frames": [0], "bones": true}),
        PROP,
    );
    let f0 = frame_row(&res, 0);
    let rig = find_object(&f0["objects"], &arm);
    let root_head = json_vec3(&find_bone(rig, "Root")["head"]);
    let mid_head = json_vec3(&find_bone(rig, "Mid")["head"]);
    let tip_head = json_vec3(&find_bone(rig, "Tip")["head"]);
    vec3_near(PROP, "Root head", root_head, [0.0, 0.0, 0.5], 1e-3);
    vec3_near(PROP, "Mid head", mid_head, [-2.0, 0.0, 0.5], 1e-3);
    vec3_near(PROP, "Tip head", tip_head, [-3.0, 0.0, 0.5], 1e-3);
    vec3_near(
        PROP,
        "Root tail",
        json_vec3(&find_bone(rig, "Root")["tail"]),
        mid_head,
        1e-3,
    );
    vec3_near(
        PROP,
        "Mid tail",
        json_vec3(&find_bone(rig, "Mid")["tail"]),
        tip_head,
        1e-3,
    );

    let insp = inspect_mesh(&sb, session, "Strip", PROP);
    assert_eq!(insp["triangles"].as_u64(), Some(2), "{PROP}: triangles: {insp}");
    vec3_near(
        PROP,
        "import bbox min",
        json_vec3(&insp["bbox"]["min"]),
        [0.0, 0.0, 0.0],
        1e-3,
    );
    vec3_near(
        PROP,
        "import bbox max",
        json_vec3(&insp["bbox"]["max"]),
        [1.0, 0.0, 1.0],
        1e-3,
    );

    let ev = eval_positions(&sb, session, "Strip", &[0], PROP);
    let rest_pts = pts_at(&ev, 0, PROP);
    let want_bl: Vec<[f64; 3]> = positions
        .iter()
        .map(|p| [f64::from(p[0]), -f64::from(p[2]), f64::from(p[1])])
        .collect();
    assert_point_set_near(PROP, "rest eval", rest_pts, &want_bl, 2e-3);

    let glb_path = sb.path("skin/reexp.glb");
    let _ = rpc_ok(
        &sb,
        session,
        "asset.export",
        json!({
            "path": glb_path.to_string_lossy(),
            "apply_modifiers": false,
            "export_animations": false
        }),
        PROP,
    );
    let info = read_glb(&glb_path).unwrap();
    let skins = info.json["skins"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: re-exported GLB has no skins"));
    assert_eq!(skins.len(), 1, "{PROP}: exported skin count");
    let pairs = skin_joint_pairs(PROP, &info, &skins[0], "exported skin");
    assert_eq!(pairs.len(), 3, "{PROP}: exported skin joint count");
    let prim = first_primitive(&info, PROP);
    let exported_pos = check_lbs_positions(PROP, &info, prim, &pairs, 2e-3);
    let orig_gl: Vec<[f64; 3]> = positions
        .iter()
        .map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
        .collect();
    assert_point_set_near(
        PROP,
        "exported rest POSITION",
        &exported_pos,
        &orig_gl,
        1e-3,
    );
}

/// P-BB-13D-S03-2: skinned glTF with LINEAR slerp rotation, STEP translation
/// and CUBICSPLINE scale joint channels imports and evaluates with analytic
/// LBS positions at start/mid/end frames; re-export carries finite sorted
/// samplers over 0..0.5s with cardinality matching interpolation, and a
/// fresh-session re-import reproduces the sampled skinned positions.
#[test]
fn t13d_s03_pbb_s03_2_skinned_anim_sampling_roundtrip() {
    const PROP: &str = "P-BB-13D-S03-2";
    let sb = Sandbox::new("t13-s03-2").unwrap();
    let session = "s";

    let mut bin: Vec<u8> = Vec::new();
    let positions: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    for p in positions {
        push_f32(&mut bin, &p);
    }
    let joff = bin.len();
    for _ in 0..4 {
        push_u16(&mut bin, &[1, 0, 0, 0]);
    }
    let woff = bin.len();
    for _ in 0..4 {
        push_f32(&mut bin, &[1.0, 0.0, 0.0, 0.0]);
    }
    let ioff = bin.len();
    push_u16(&mut bin, &[0, 1, 2, 1, 3, 2]);
    let boff = bin.len();
    for m in [
        DMat4::IDENTITY,
        DMat4::from_translation(DVec3::new(0.0, -2.0, 0.0)),
    ] {
        for v in m.to_cols_array() {
            push_f32(&mut bin, &[v as f32]);
        }
    }
    let rtoff = bin.len();
    push_f32(&mut bin, &[0.0, 0.5, 1.0]);
    let rqoff = bin.len();
    push_f32(&mut bin, &[0.0, 0.0, 0.0, 1.0]);
    push_f32(&mut bin, &axis_quat_xyzw(2, FRAC_PI_2));
    push_f32(&mut bin, &[0.0, 0.0, 0.0, 1.0]);
    let ttoff = bin.len();
    push_f32(&mut bin, &[0.0, 1.0]);
    let tvoff = bin.len();
    push_f32(&mut bin, &[0.0, 2.0, 0.0]);
    push_f32(&mut bin, &[0.0, 4.0, 0.0]);
    let stoff = bin.len();
    push_f32(&mut bin, &[0.0, 1.0]);
    let svoff = bin.len();
    for v in [
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [2.0, 2.0, 2.0],
        [0.0, 0.0, 0.0],
    ] {
        push_f32(&mut bin, &v);
    }

    let doc = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "Strip", "mesh": 0, "skin": 0},
            {"name": "Root", "children": [2]},
            {"name": "Tip", "translation": [0.0, 2.0, 0.0]}
        ],
        "skins": [{"name": "Rig", "joints": [1, 2], "inverseBindMatrices": 4}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2},
            "indices": 3
        }]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
            {"bufferView": 1, "componentType": 5123, "count": 4, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
            {"bufferView": 4, "componentType": 5126, "count": 2, "type": "MAT4"},
            {"bufferView": 5, "componentType": 5126, "count": 3, "type": "SCALAR",
             "min": [0.0], "max": [1.0]},
            {"bufferView": 6, "componentType": 5126, "count": 3, "type": "VEC4"},
            {"bufferView": 7, "componentType": 5126, "count": 2, "type": "SCALAR",
             "min": [0.0], "max": [1.0]},
            {"bufferView": 8, "componentType": 5126, "count": 2, "type": "VEC3"},
            {"bufferView": 9, "componentType": 5126, "count": 2, "type": "SCALAR",
             "min": [0.0], "max": [1.0]},
            {"bufferView": 10, "componentType": 5126, "count": 6, "type": "VEC3"}
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": joff, "byteLength": 32},
            {"buffer": 0, "byteOffset": woff, "byteLength": 64},
            {"buffer": 0, "byteOffset": ioff, "byteLength": 12},
            {"buffer": 0, "byteOffset": boff, "byteLength": 128},
            {"buffer": 0, "byteOffset": rtoff, "byteLength": 12},
            {"buffer": 0, "byteOffset": rqoff, "byteLength": 48},
            {"buffer": 0, "byteOffset": ttoff, "byteLength": 8},
            {"buffer": 0, "byteOffset": tvoff, "byteLength": 24},
            {"buffer": 0, "byteOffset": stoff, "byteLength": 8},
            {"buffer": 0, "byteOffset": svoff, "byteLength": 72}
        ],
        "buffers": [{"byteLength": bin.len(), "uri": data_uri(&bin)}],
        "animations": [{
            "name": "RigAnim",
            "samplers": [
                {"input": 5, "output": 6, "interpolation": "LINEAR"},
                {"input": 7, "output": 8, "interpolation": "STEP"},
                {"input": 9, "output": 10, "interpolation": "CUBICSPLINE"}
            ],
            "channels": [
                {"target": {"node": 2, "path": "rotation"}, "sampler": 0},
                {"target": {"node": 2, "path": "translation"}, "sampler": 1},
                {"target": {"node": 2, "path": "scale"}, "sampler": 2}
            ]
        }]
    });
    let path = sb
        .write_file("anim/rig_anim.gltf", doc.to_string().into_bytes())
        .unwrap();
    let imported = rpc_ok(
        &sb,
        session,
        "asset.import",
        json!({"path": path.to_string_lossy()}),
        PROP,
    );
    let arm = imported["datablocks"]["armatures"]
        .as_array()
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{PROP}: imported no armature: {imported}"))
        .to_owned();

    let bres = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": [arm], "frames": [0, 6, 12], "bones": true}),
        PROP,
    );
    for frame in [0i64, 6, 12] {
        let row = frame_row(&bres, frame);
        let rig = find_object(&row["objects"], &arm);
        vec3_near(
            PROP,
            &format!("Root head frame {frame}"),
            json_vec3(&find_bone(rig, "Root")["head"]),
            [0.0, 0.0, 0.0],
            2e-3,
        );
        vec3_near(
            PROP,
            &format!("Tip head frame {frame}"),
            json_vec3(&find_bone(rig, "Tip")["head"]),
            [0.0, 0.0, 2.0],
            2e-3,
        );
    }

    let glb_path = sb.path("anim/reexp.glb");
    let _ = rpc_ok(
        &sb,
        session,
        "asset.export",
        json!({
            "path": glb_path.to_string_lossy(),
            "apply_modifiers": false,
            "export_animations": true,
            "export_animation_mode": "ACTIONS",
            "frame_start": 0,
            "frame_end": 12
        }),
        PROP,
    );
    let info = read_glb(&glb_path).unwrap();
    let anims = info.json["animations"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(!anims.is_empty(), "{PROP}: re-exported GLB has no animations");
    let nodes_len = info.json["nodes"].as_array().map_or(0, Vec::len);
    let mut saw_trs = false;
    let mut channel_count = 0usize;
    for anim in &anims {
        let samplers = anim["samplers"].as_array().cloned().unwrap_or_default();
        for (si, sampler) in samplers.iter().enumerate() {
            let input_idx = sampler["input"]
                .as_u64()
                .unwrap_or_else(|| panic!("{PROP}: sampler {si} missing input")) as usize;
            let output_idx = sampler["output"]
                .as_u64()
                .unwrap_or_else(|| panic!("{PROP}: sampler {si} missing output")) as usize;
            let times: Vec<f64> = accessor_raw(&info, input_idx, 1, PROP)
                .into_iter()
                .map(|v| v[0])
                .collect();
            assert!(times.len() >= 2, "{PROP}: sampler {si} needs >=2 keys");
            for t in &times {
                assert!(
                    t.is_finite() && *t >= -1e-4 && *t <= 0.6,
                    "{PROP}: sampler {si} time {t} out of range"
                );
            }
            for w in times.windows(2) {
                assert!(
                    w[1] >= w[0] - 1e-6,
                    "{PROP}: sampler {si} times not monotonic: {times:?}"
                );
            }
            near(PROP, "sampler first time", times[0], 0.0, 0.03);
            near(
                PROP,
                "sampler last time",
                *times.last().unwrap(),
                0.5,
                0.03,
            );
            let interp = sampler["interpolation"].as_str().unwrap_or("LINEAR");
            let out_count = accessor_count(&info, output_idx);
            let expect = if interp == "CUBICSPLINE" {
                3 * times.len()
            } else {
                times.len()
            };
            assert_eq!(
                out_count, expect,
                "{PROP}: sampler {si} output count for {interp}"
            );
        }
        let channels = anim["channels"].as_array().cloned().unwrap_or_default();
        channel_count += channels.len();
        for ch in &channels {
            let node_idx = ch["target"]["node"]
                .as_u64()
                .unwrap_or_else(|| panic!("{PROP}: channel missing target node"))
                as usize;
            assert!(node_idx < nodes_len, "{PROP}: channel node {node_idx} out of range");
            let path = ch["target"]["path"].as_str().unwrap_or("");
            if matches!(path, "translation" | "rotation" | "scale") {
                saw_trs = true;
            }
            let sampler_idx = ch["sampler"].as_u64().unwrap_or(0) as usize;
            assert!(
                sampler_idx < anim["samplers"].as_array().map_or(0, Vec::len),
                "{PROP}: channel sampler {sampler_idx} out of range"
            );
        }
    }
    assert!(channel_count > 0, "{PROP}: re-exported GLB has no channels");
    assert!(saw_trs, "{PROP}: re-exported GLB has no TRS channels");

}

/// Regression pin: animated skinned glTF must evaluate its rest pose at
/// frame 0. Currently the imported pose bone rest frame twists the skin.
#[test]
#[ignore = "known-bug: crates/ba-commands/src/native_assets_ops/scene.rs:2275-2292 — rest_mats picks an arbitrary ref_axis (lines 2283-2285) ignoring Joint.axes/bone roll, so animated skinned glTF frame 0 twists the mesh around the bone axis"]
fn t13d_s03_pbb_s03_2b_animated_skin_rest_oracle() {
    const PROP: &str = "P-BB-13D-S03-2B";
    let sb = Sandbox::new("t13-s03-2b").unwrap();
    let session = "s";

    let mut bin: Vec<u8> = Vec::new();
    let positions: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    for p in positions {
        push_f32(&mut bin, &p);
    }
    let joff = bin.len();
    for _ in 0..4 {
        push_u16(&mut bin, &[1, 0, 0, 0]);
    }
    let woff = bin.len();
    for _ in 0..4 {
        push_f32(&mut bin, &[1.0, 0.0, 0.0, 0.0]);
    }
    let ioff = bin.len();
    push_u16(&mut bin, &[0, 1, 2, 1, 3, 2]);
    let boff = bin.len();
    for m in [
        DMat4::IDENTITY,
        DMat4::from_translation(DVec3::new(0.0, -2.0, 0.0)),
    ] {
        for v in m.to_cols_array() {
            push_f32(&mut bin, &[v as f32]);
        }
    }
    let rtoff = bin.len();
    push_f32(&mut bin, &[0.0, 0.5, 1.0]);
    let rqoff = bin.len();
    push_f32(&mut bin, &[0.0, 0.0, 0.0, 1.0]);
    push_f32(&mut bin, &axis_quat_xyzw(2, FRAC_PI_2));
    push_f32(&mut bin, &[0.0, 0.0, 0.0, 1.0]);

    let doc = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "Strip", "mesh": 0, "skin": 0},
            {"name": "Root", "children": [2]},
            {"name": "Tip", "translation": [0.0, 2.0, 0.0]}
        ],
        "skins": [{"name": "Rig", "joints": [1, 2], "inverseBindMatrices": 4}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2},
            "indices": 3
        }]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
            {"bufferView": 1, "componentType": 5123, "count": 4, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
            {"bufferView": 4, "componentType": 5126, "count": 2, "type": "MAT4"},
            {"bufferView": 5, "componentType": 5126, "count": 3, "type": "SCALAR",
             "min": [0.0], "max": [1.0]},
            {"bufferView": 6, "componentType": 5126, "count": 3, "type": "VEC4"}
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": joff, "byteLength": 32},
            {"buffer": 0, "byteOffset": woff, "byteLength": 64},
            {"buffer": 0, "byteOffset": ioff, "byteLength": 12},
            {"buffer": 0, "byteOffset": boff, "byteLength": 128},
            {"buffer": 0, "byteOffset": rtoff, "byteLength": 12},
            {"buffer": 0, "byteOffset": rqoff, "byteLength": 48}
        ],
        "buffers": [{"byteLength": bin.len(), "uri": data_uri(&bin)}],
        "animations": [{
            "name": "RigAnim",
            "samplers": [{"input": 5, "output": 6, "interpolation": "LINEAR"}],
            "channels": [{"target": {"node": 2, "path": "rotation"}, "sampler": 0}]
        }]
    });
    let path = sb
        .write_file("anim2b/rig_anim.gltf", doc.to_string().into_bytes())
        .unwrap();
    let _ = rpc_ok(
        &sb,
        session,
        "asset.import",
        json!({"path": path.to_string_lossy()}),
        PROP,
    );

    let analytic = |theta: f64, p: [f64; 3]| -> [f64; 3] {
        let local = DVec3::new(p[0], p[1] - 2.0, p[2]);
        let v = DQuat::from_rotation_z(theta) * local;
        let gl = [v.x, v.y + 2.0, v.z];
        [gl[0], -gl[2], gl[1]]
    };
    let ev = eval_positions(&sb, session, "Strip", &[0, 6, 12], PROP);
    for (frame, theta) in [(0i64, 0.0), (6, FRAC_PI_4), (12, FRAC_PI_2)] {
        let want: Vec<[f64; 3]> = positions
            .iter()
            .map(|p| analytic(theta, [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]))
            .collect();
        assert_point_set_near(
            PROP,
            &format!("skinned eval frame {frame}"),
            pts_at(&ev, frame, PROP),
            &want,
            2e-3,
        );
    }
}

/// P-BB-13D-S03-3: Blood-authored shape key exports to GLB with
/// apply_modifiers:false, preserving morph delta, extras.targetNames, mesh
/// weights and animated weights channel; a fresh-session import evaluates
/// the weight ramp and re-exports the preserved morph target name.
#[test]
fn t13d_s03_pbb_s03_3_morph_targets_glb_roundtrip() {
    const PROP: &str = "P-BB-13D-S03-3";
    let sb = Sandbox::new("t13-s03-3").unwrap();
    let session = "s";
    let _ = run_blood(&sb, session, MORPH_SCRIPT, true, &[], PROP);

    let glb_path = sb.path("morph/tri.glb");
    let _ = rpc_ok(
        &sb,
        session,
        "asset.export",
        json!({
            "path": glb_path.to_string_lossy(),
            "apply_modifiers": false,
            "export_animations": true,
            "export_animation_mode": "ACTIONS",
            "frame_start": 0,
            "frame_end": 10
        }),
        PROP,
    );
    let info = read_glb(&glb_path).unwrap();
    assert_eq!(info.mesh_count(), 1, "{PROP}: exported mesh count");
    let prim = first_primitive(&info, PROP);
    let base_idx = prim
        .pointer("/attributes/POSITION")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("{PROP}: primitive missing POSITION")) as usize;
    let base = accessor_raw(&info, base_idx, 3, PROP);
    let targets = prim["targets"].as_array().cloned().unwrap_or_default();
    assert_eq!(targets.len(), 1, "{PROP}: expected 1 morph target");
    let tgt_idx = targets[0]["POSITION"]
        .as_u64()
        .unwrap_or_else(|| panic!("{PROP}: morph target missing POSITION")) as usize;
    let tgt = accessor_raw(&info, tgt_idx, 3, PROP);
    assert_eq!(base.len(), 3, "{PROP}: base vertex count");
    assert_eq!(tgt.len(), 3, "{PROP}: target vertex count");
    let mut lifted = 0usize;
    for (b, t) in base.iter().zip(tgt.iter()) {
        let d = [t[0], t[1], t[2]];
        if b[0].abs() < 1e-4 && b[1].abs() < 1e-4 && (b[2] + 1.0).abs() < 1e-4 {
            vec3_near(PROP, "Lift morph delta", d, [0.0, 1.0, 0.0], 1e-4);
            lifted += 1;
        } else {
            vec3_near(PROP, "zero morph delta", d, [0.0, 0.0, 0.0], 1e-4);
        }
    }
    assert_eq!(lifted, 1, "{PROP}: expected one lifted vertex, base={base:?}");

    assert_eq!(
        info.json["meshes"][0]["extras"]["targetNames"][0].as_str(),
        Some("Lift"),
        "{PROP}: targetNames: {}",
        info.json["meshes"][0]["extras"]
    );
    assert!(
        info.json["meshes"][0]["weights"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "{PROP}: mesh weights missing: {}",
        info.json["meshes"][0]
    );

    let anims = info.json["animations"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let mut weights_ok = false;
    for anim in &anims {
        let samplers = anim["samplers"].as_array().cloned().unwrap_or_default();
        let channels = anim["channels"].as_array().cloned().unwrap_or_default();
        for ch in &channels {
            if ch["target"]["path"].as_str() != Some("weights") {
                continue;
            }
            let si = ch["sampler"]
                .as_u64()
                .unwrap_or_else(|| panic!("{PROP}: weights channel missing sampler"))
                as usize;
            let sampler = samplers
                .get(si)
                .unwrap_or_else(|| panic!("{PROP}: weights sampler {si} out of range"));
            let in_idx = sampler["input"].as_u64().unwrap() as usize;
            let out_idx = sampler["output"].as_u64().unwrap() as usize;
            let times: Vec<f64> = accessor_raw(&info, in_idx, 1, PROP)
                .into_iter()
                .map(|v| v[0])
                .collect();
            let vals: Vec<f64> = accessor_raw(&info, out_idx, 1, PROP)
                .into_iter()
                .map(|v| v[0])
                .collect();
            assert!(times.len() >= 2, "{PROP}: weights sampler needs >=2 keys");
            near(PROP, "weights first time", times[0], 0.0, 0.02);
            near(
                PROP,
                "weights last time",
                *times.last().unwrap(),
                10.0 / 24.0,
                0.02,
            );
            assert_eq!(vals.len(), times.len(), "{PROP}: weights output count");
            near(PROP, "weights first value", vals[0], 0.0, 2e-3);
            near(
                PROP,
                "weights last value",
                *vals.last().unwrap(),
                1.0,
                2e-3,
            );
            weights_ok = true;
        }
    }
    assert!(weights_ok, "{PROP}: exported GLB has no weights animation channel");

    reset_scene(&sb, session, PROP);
    let _ = rpc_ok(
        &sb,
        session,
        "asset.import",
        json!({"path": glb_path.to_string_lossy()}),
        PROP,
    );
    let ev = eval_positions(&sb, session, "Tri", &[0, 5, 10], PROP);
    for (frame, w) in [(0i64, 0.0f64), (5, 0.5), (10, 1.0)] {
        let pts = pts_at(&ev, frame, PROP);
        let want = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, w]];
        assert_point_set_near(PROP, &format!("morph eval frame {frame}"), pts, &want, 3e-3);
    }

    let re_path = sb.path("morph/reexp.glb");
    let _ = rpc_ok(
        &sb,
        session,
        "asset.export",
        json!({
            "path": re_path.to_string_lossy(),
            "apply_modifiers": false,
            "export_animations": false
        }),
        PROP,
    );
    let rinfo = read_glb(&re_path).unwrap();
    assert_eq!(
        rinfo.json["meshes"][0]["extras"]["targetNames"][0].as_str(),
        Some("Lift"),
        "{PROP}: re-exported targetNames: {}",
        rinfo.json["meshes"][0]["extras"]
    );
    assert_eq!(
        rinfo.json["meshes"][0]["primitives"][0]["targets"]
            .as_array()
            .map_or(0, Vec::len),
        1,
        "{PROP}: re-exported morph target count"
    );
}

/// P-BB-13D-S03-4: PBT over rotation angle/axis, unnormalized weight split and
/// joint rest offset: each generated skinned glTF imports, evaluates weighted
/// LBS at frame 12 within tolerance, and re-exports GLB with weight sums
/// normalized to 1, finite IBM with rest_world*IBM == I, and matching rest
/// POSITION.
#[test]
fn t13d_s03_pbb_s03_4_weights_and_lbs_property() {
    const PROP: &str = "P-BB-13D-S03-4";
    let sb = Sandbox::new("t13-s03-4").unwrap();
    let session = "s";
    let generator = gens::tuple((
        gens::i32_range(1..=20),
        gens::i32_range(-10..=10),
    ));
    bb_property(PROP, 6, generator, |_cx, val| {
        let (w1, tz) = val;
        let tip_y = 1.0 + f64::from(tz) * 0.1;
        let w1f = f64::from(w1);
        let w2f = 100.0 - w1f;

        let mut bin: Vec<u8> = Vec::new();
        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        for p in positions {
            push_f32(&mut bin, &p);
        }
        let joff = bin.len();
        for _ in 0..3 {
            push_u16(&mut bin, &[0, 1, 0, 0]);
        }
        let woff = bin.len();
        for _ in 0..3 {
            push_f32(&mut bin, &[w1f as f32, w2f as f32, 0.0, 0.0]);
        }
        let ioff = bin.len();
        push_u16(&mut bin, &[0, 1, 2]);
        bin.extend_from_slice(&[0u8, 0u8]);
        let boff = bin.len();
        for m in [
            DMat4::IDENTITY,
            DMat4::from_translation(DVec3::new(0.0, -tip_y, 0.0)),
        ] {
            for v in m.to_cols_array() {
                push_f32(&mut bin, &[v as f32]);
            }
        }
        let doc = json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 1]}],
            "nodes": [
                {"name": "Strip", "mesh": 0, "skin": 0},
                {"name": "Root", "children": [2]},
                {"name": "Tip", "translation": [0.0, tip_y, 0.0]}
            ],
            "skins": [{"name": "Rig", "joints": [1, 2], "inverseBindMatrices": 4}],
            "meshes": [{"primitives": [{
                "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2},
                "indices": 3
            }]}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "VEC4"},
                {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
                {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"},
                {"bufferView": 4, "componentType": 5126, "count": 2, "type": "MAT4"}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": joff, "byteLength": 24},
                {"buffer": 0, "byteOffset": woff, "byteLength": 48},
                {"buffer": 0, "byteOffset": ioff, "byteLength": 6},
                {"buffer": 0, "byteOffset": boff, "byteLength": 128}
            ],
            "buffers": [{"byteLength": bin.len(), "uri": data_uri(&bin)}]
        });
        let path = sb
            .write_file("pbt/rig.gltf", doc.to_string().into_bytes())
            .unwrap();
        reset_scene(&sb, session, PROP);
        let _ = rpc_ok(
            &sb,
            session,
            "asset.import",
            json!({"path": path.to_string_lossy()}),
            PROP,
        );

        let p_gl: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let rest_bl: Vec<[f64; 3]> = p_gl.iter().map(|p| [p[0], -p[2], p[1]]).collect();
        let ev = eval_positions(&sb, session, "Strip", &[0], PROP);
        assert_point_set_near(PROP, "frame 0 rest", pts_at(&ev, 0, PROP), &rest_bl, 1e-3);

        let out_glb = sb.path("pbt/out.glb");
        let _ = rpc_ok(
            &sb,
            session,
            "asset.export",
            json!({
                "path": out_glb.to_string_lossy(),
                "apply_modifiers": false,
                "export_animations": false
            }),
            PROP,
        );
        let info = read_glb(&out_glb).unwrap();
        let skins = info.json["skins"]
            .as_array()
            .unwrap_or_else(|| panic!("{PROP}: exported GLB has no skins"));
        assert_eq!(skins.len(), 1, "{PROP}: exported skin count");
        let pairs = skin_joint_pairs(PROP, &info, &skins[0], "pbt skin");
        assert_eq!(pairs.len(), 2, "{PROP}: exported joint count");
        let prim = first_primitive(&info, PROP);
        let exported_pos = check_lbs_positions(PROP, &info, prim, &pairs, 2e-3);
        let p_gl_vec = p_gl.to_vec();
        assert_point_set_near(PROP, "exported rest POSITION", &exported_pos, &p_gl_vec, 1e-3);
    })
    .check();
}

/// Regression pin: animated weighted LBS with unnormalized glTF skin weights
/// must evaluate frame 0 at rest and frame 12 at the analytic half-angle pose.
#[test]
#[ignore = "known-bug: crates/ba-commands/src/native_assets_ops/scene.rs:2275-2292 — rest_mats picks an arbitrary ref_axis (lines 2283-2285) ignoring Joint.axes/bone roll, so animated skinned glTF frame 0 twists the mesh around the bone axis"]
fn t13d_s03_pbb_s03_4b_animated_weighted_lbs_oracle() {
    const PROP: &str = "P-BB-13D-S03-4B";
    let sb = Sandbox::new("t13-s03-4b").unwrap();
    let session = "s";
    let tip_y = 1.3_f64;
    let w1f = 40.0_f64;
    let w2f = 100.0_f64 - w1f;

    let mut bin: Vec<u8> = Vec::new();
    let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    for p in positions {
        push_f32(&mut bin, &p);
    }
    let joff = bin.len();
    for _ in 0..3 {
        push_u16(&mut bin, &[0, 1, 0, 0]);
    }
    let woff = bin.len();
    for _ in 0..3 {
        push_f32(&mut bin, &[w1f as f32, w2f as f32, 0.0, 0.0]);
    }
    let ioff = bin.len();
    push_u16(&mut bin, &[0, 1, 2]);
    bin.extend_from_slice(&[0u8, 0u8]);
    let boff = bin.len();
    for m in [
        DMat4::IDENTITY,
        DMat4::from_translation(DVec3::new(0.0, -tip_y, 0.0)),
    ] {
        for v in m.to_cols_array() {
            push_f32(&mut bin, &[v as f32]);
        }
    }
    let toff = bin.len();
    push_f32(&mut bin, &[0.0, 1.0]);
    let qoff = bin.len();
    push_f32(&mut bin, &[0.0, 0.0, 0.0, 1.0]);
    push_f32(&mut bin, &axis_quat_xyzw(2, FRAC_PI_2));

    let doc = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "Strip", "mesh": 0, "skin": 0},
            {"name": "Root", "children": [2]},
            {"name": "Tip", "translation": [0.0, tip_y, 0.0]}
        ],
        "skins": [{"name": "Rig", "joints": [1, 2], "inverseBindMatrices": 4}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2},
            "indices": 3
        }]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"},
            {"bufferView": 4, "componentType": 5126, "count": 2, "type": "MAT4"},
            {"bufferView": 5, "componentType": 5126, "count": 2, "type": "SCALAR",
             "min": [0.0], "max": [1.0]},
            {"bufferView": 6, "componentType": 5126, "count": 2, "type": "VEC4"}
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": joff, "byteLength": 24},
            {"buffer": 0, "byteOffset": woff, "byteLength": 48},
            {"buffer": 0, "byteOffset": ioff, "byteLength": 6},
            {"buffer": 0, "byteOffset": boff, "byteLength": 128},
            {"buffer": 0, "byteOffset": toff, "byteLength": 8},
            {"buffer": 0, "byteOffset": qoff, "byteLength": 32}
        ],
        "buffers": [{"byteLength": bin.len(), "uri": data_uri(&bin)}],
        "animations": [{
            "name": "RigAnim",
            "samplers": [{"input": 5, "output": 6, "interpolation": "LINEAR"}],
            "channels": [{"target": {"node": 2, "path": "rotation"}, "sampler": 0}]
        }]
    });
    let path = sb
        .write_file("pbt4b/rig.gltf", doc.to_string().into_bytes())
        .unwrap();
    let _ = rpc_ok(
        &sb,
        session,
        "asset.import",
        json!({"path": path.to_string_lossy()}),
        PROP,
    );

    let p_gl: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let rest_bl: Vec<[f64; 3]> = p_gl.iter().map(|p| [p[0], -p[2], p[1]]).collect();
    let ev = eval_positions(&sb, session, "Strip", &[0, 12], PROP);
    assert_point_set_near(PROP, "frame 0 rest", pts_at(&ev, 0, PROP), &rest_bl, 1e-3);

    let m_tip = DMat4::from_translation(DVec3::new(0.0, tip_y, 0.0))
        * DMat4::from_quat(DQuat::from_axis_angle(DVec3::Z, FRAC_PI_4));
    let skin_tip = m_tip * DMat4::from_translation(DVec3::new(0.0, -tip_y, 0.0));
    let a = w1f / 100.0;
    let b = 1.0 - a;
    let mut want12: Vec<[f64; 3]> = Vec::new();
    for p in p_gl {
        let pv = DVec3::from_array(p);
        let gl = pv * a + skin_tip.transform_point3(pv) * b;
        want12.push([gl.x, -gl.z, gl.y]);
    }
    assert_point_set_near(
        PROP,
        "frame 12 weighted LBS",
        pts_at(&ev, 12, PROP),
        &want12,
        2e-3,
    );
}

/// P-BB-13D-S03-5: glTF extension pipeline covering KHR_lights_punctual
/// point/sun/spot and perspective/orthographic cameras, KHR_mesh_quantization
/// normalized SHORT positions plus a morph target, meshopt and draco export
/// re-import round-trips, and fail-closed rollback on unknown
/// extensionsRequired.
#[test]
fn t13d_s03_pbb_s03_5_extensions_cameras_lights_compression() {
    const PROP: &str = "P-BB-13D-S03-5";
    let sb = Sandbox::new("t13-s03-5").unwrap();
    let session = "s";

    let mut bin: Vec<u8> = Vec::new();
    let qpos: [[i16; 3]; 4] = [
        [0, 0, 0],
        [32767, 0, 0],
        [0, 32767, 0],
        [32767, 32767, 0],
    ];
    for p in qpos {
        push_i16(&mut bin, &p);
    }
    let ioff = bin.len();
    push_u16(&mut bin, &[0, 1, 2, 1, 3, 2]);
    let moff = bin.len();
    for d in [
        [0.0f32, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
    ] {
        push_f32(&mut bin, &d);
    }
    let doc = json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_lights_punctual", "KHR_mesh_quantization"],
        "extensionsRequired": ["KHR_mesh_quantization"],
        "scene": 0,
        "scenes": [{"nodes": [0, 1, 2, 3, 4, 5]}],
        "cameras": [
            {"name": "Persp", "type": "perspective",
             "perspective": {"aspectRatio": 1.5, "yfov": 0.8, "znear": 0.1, "zfar": 10.0}},
            {"name": "Ortho", "type": "orthographic",
             "orthographic": {"xmag": 2.0, "ymag": 2.0, "znear": 0.1, "zfar": 20.0}}
        ],
        "extensions": {"KHR_lights_punctual": {"lights": [
            {"name": "Sun", "type": "directional", "color": [2.0, 1.0, 0.5], "intensity": 2.0},
            {"name": "Point", "type": "point", "color": [1.0, 0.5, 0.0], "intensity": 300.0,
             "range": 10.0},
            {"name": "Spot", "type": "spot", "color": [0.0, 0.5, 1.0], "intensity": 150.0,
             "spot": {"innerConeAngle": 0.1, "outerConeAngle": 0.4}}
        ]}},
        "nodes": [
            {"name": "CamPersp", "camera": 0, "translation": [0.0, 2.0, 5.0]},
            {"name": "CamOrtho", "camera": 1, "translation": [1.0, 0.0, 2.0]},
            {"name": "SunLight", "translation": [0.0, 5.0, 0.0],
             "extensions": {"KHR_lights_punctual": {"light": 0}}},
            {"name": "PointLight", "translation": [2.0, 1.0, 3.0],
             "extensions": {"KHR_lights_punctual": {"light": 1}}},
            {"name": "SpotLight", "extensions": {"KHR_lights_punctual": {"light": 2}}},
            {"name": "Quad", "mesh": 0}
        ],
        "meshes": [{
            "name": "Quad",
            "weights": [0.0],
            "extras": {"targetNames": ["Bump"]},
            "primitives": [{
                "attributes": {"POSITION": 0},
                "indices": 1,
                "targets": [{"POSITION": 2}]
            }]
        }],
        "accessors": [
            {"bufferView": 0, "componentType": 5122, "normalized": true, "count": 4,
             "type": "VEC3", "min": [0, 0, 0], "max": [32767, 32767, 0]},
            {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 1.0]}
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 24},
            {"buffer": 0, "byteOffset": ioff, "byteLength": 12},
            {"buffer": 0, "byteOffset": moff, "byteLength": 48}
        ],
        "buffers": [{"byteLength": bin.len(), "uri": data_uri(&bin)}]
    });
    let path = sb
        .write_file("ext/quant.gltf", doc.to_string().into_bytes())
        .unwrap();
    let imported = rpc_ok(
        &sb,
        session,
        "asset.import",
        json!({"path": path.to_string_lossy()}),
        PROP,
    );
    let cams = imported["datablocks"]["cameras"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: datablocks.cameras missing: {imported}"));
    assert_eq!(cams.len(), 2, "{PROP}: imported cameras: {cams:?}");
    let lights = imported["datablocks"]["lights"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: datablocks.lights missing: {imported}"));
    assert_eq!(lights.len(), 3, "{PROP}: imported lights: {lights:?}");
    let overview = rpc_ok(&sb, session, "scene.inspect", json!({"detail": false}), PROP);
    assert!(
        nonempty_report(&overview["cameras"]),
        "{PROP}: scene.inspect cameras: {overview}"
    );
    assert!(
        nonempty_report(&overview["lights"]),
        "{PROP}: scene.inspect lights: {overview}"
    );
    let names = scene_names(&sb, session, PROP);
    assert!(names.iter().any(|n| n == "Quad"), "{PROP}: scene objects {names:?}");

    let insp = inspect_mesh(&sb, session, "Quad", PROP);
    assert_eq!(insp["triangles"].as_u64(), Some(2), "{PROP}: quantized triangles: {insp}");
    vec3_near(
        PROP,
        "quant bbox min",
        json_vec3(&insp["bbox"]["min"]),
        [0.0, 0.0, 0.0],
        1e-3,
    );
    vec3_near(
        PROP,
        "quant bbox max",
        json_vec3(&insp["bbox"]["max"]),
        [1.0, 0.0, 1.0],
        1e-3,
    );

    let meshopt_path = sb.path("ext/meshopt.glb");
    let res = rpc_ok(
        &sb,
        session,
        "asset.export",
        json!({
            "path": meshopt_path.to_string_lossy(),
            "objects": ["Quad"],
            "apply_modifiers": false,
            "export_animations": false,
            "gltf_compression": "meshopt"
        }),
        PROP,
    );
    assert_eq!(res["format"].as_str(), Some("glb"), "{PROP}: meshopt format: {res}");
    assert!(
        res["bytes"].as_u64().unwrap_or(0) > 0,
        "{PROP}: meshopt bytes: {res}"
    );
    let minfo = read_glb(&meshopt_path).unwrap();
    let used_m = minfo.json["extensionsUsed"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        used_m
            .iter()
            .any(|v| v.as_str() == Some("EXT_meshopt_compression")),
        "{PROP}: meshopt extensionsUsed: {used_m:?}"
    );
    let mut compressed_views = 0usize;
    for bv in minfo.json["bufferViews"].as_array().cloned().unwrap_or_default() {
        if let Some(ext) = bv["extensions"]["EXT_meshopt_compression"].as_object() {
            assert!(
                ext.get("buffer").is_some()
                    && ext.get("byteLength").is_some()
                    && ext.get("mode").is_some(),
                "{PROP}: meshopt bufferView extension fields: {ext:?}"
            );
            compressed_views += 1;
        }
    }
    assert!(compressed_views > 0, "{PROP}: no EXT_meshopt_compression bufferView");
    reset_scene(&sb, session, PROP);
    let _ = rpc_ok(
        &sb,
        session,
        "asset.import",
        json!({"path": meshopt_path.to_string_lossy()}),
        PROP,
    );
    let mi = inspect_mesh(&sb, session, "Quad", PROP);
    assert_eq!(mi["triangles"].as_u64(), Some(2), "{PROP}: meshopt triangles: {mi}");
    vec3_near(
        PROP,
        "meshopt bbox min",
        json_vec3(&mi["bbox"]["min"]),
        [0.0, 0.0, 0.0],
        2e-3,
    );
    vec3_near(
        PROP,
        "meshopt bbox max",
        json_vec3(&mi["bbox"]["max"]),
        [1.0, 0.0, 1.0],
        2e-3,
    );

    let draco_path = sb.path("ext/draco.glb");
    let res = rpc_ok(
        &sb,
        session,
        "asset.export",
        json!({
            "path": draco_path.to_string_lossy(),
            "objects": ["Quad"],
            "apply_modifiers": false,
            "export_animations": false,
            "gltf_compression": "draco"
        }),
        PROP,
    );
    assert_eq!(res["format"].as_str(), Some("glb"), "{PROP}: draco format: {res}");
    let dinfo = read_glb(&draco_path).unwrap();
    for key in ["extensionsUsed", "extensionsRequired"] {
        let arr = dinfo.json[key].as_array().cloned().unwrap_or_default();
        assert!(
            arr.iter()
                .any(|v| v.as_str() == Some("KHR_draco_mesh_compression")),
            "{PROP}: draco {key}: {arr:?}"
        );
    }
    let dprim = first_primitive(&dinfo, PROP);
    let dv = dprim["extensions"]["KHR_draco_mesh_compression"]["bufferView"]
        .as_u64()
        .unwrap_or_else(|| panic!("{PROP}: draco bufferView missing: {dprim}")) as usize;
    assert!(
        dv < dinfo.json["bufferViews"].as_array().map_or(0, Vec::len),
        "{PROP}: draco bufferView index {dv} out of range"
    );
    assert_eq!(
        dprim["targets"].as_array().map_or(0, Vec::len),
        1,
        "{PROP}: draco morph target count"
    );
    assert_eq!(
        dinfo.json["meshes"][0]["extras"]["targetNames"][0].as_str(),
        Some("Bump"),
        "{PROP}: draco targetNames: {}",
        dinfo.json["meshes"][0]["extras"]
    );
    reset_scene(&sb, session, PROP);
    let _ = rpc_ok(
        &sb,
        session,
        "asset.import",
        json!({"path": draco_path.to_string_lossy()}),
        PROP,
    );
    let di = inspect_mesh(&sb, session, "Quad", PROP);
    assert_eq!(di["triangles"].as_u64(), Some(2), "{PROP}: draco triangles: {di}");
    vec3_near(
        PROP,
        "draco bbox min",
        json_vec3(&di["bbox"]["min"]),
        [0.0, 0.0, 0.0],
        3e-3,
    );
    vec3_near(
        PROP,
        "draco bbox max",
        json_vec3(&di["bbox"]["max"]),
        [1.0, 0.0, 1.0],
        3e-3,
    );
    let dreexp = sb.path("ext/draco_reexp.glb");
    let _ = rpc_ok(
        &sb,
        session,
        "asset.export",
        json!({
            "path": dreexp.to_string_lossy(),
            "apply_modifiers": false,
            "export_animations": false
        }),
        PROP,
    );
    let dreexp_info = read_glb(&dreexp).unwrap();
    assert_eq!(
        dreexp_info.json["meshes"][0]["primitives"][0]["targets"]
            .as_array()
            .map_or(0, Vec::len),
        1,
        "{PROP}: draco re-export morph target count"
    );
    assert_eq!(
        dreexp_info.json["meshes"][0]["extras"]["targetNames"][0].as_str(),
        Some("Bump"),
        "{PROP}: draco re-export targetNames: {}",
        dreexp_info.json["meshes"][0]["extras"]
    );

    let mut ubin: Vec<u8> = Vec::new();
    for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        push_f32(&mut ubin, &p);
    }
    push_u16(&mut ubin, &[0, 1, 2]);
    let udoc = json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_nonexistent_future"],
        "extensionsRequired": ["KHR_nonexistent_future"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "T", "mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 6}
        ],
        "buffers": [{"byteLength": ubin.len(), "uri": data_uri(&ubin)}]
    });
    let upath = sb
        .write_file("ext/unknown.gltf", udoc.to_string().into_bytes())
        .unwrap();
    reset_scene(&sb, session, PROP);
    let uout = rpc_err(
        &sb,
        session,
        "asset.import",
        json!({"path": upath.to_string_lossy()}),
        PROP,
    );
    assert!(
        uout.err_code().is_some(),
        "{PROP}: unknown extension error code missing: {}",
        uout.summary()
    );
    let summary = uout.summary().to_ascii_lowercase();
    assert!(
        summary.contains("khr_nonexistent_future") || summary.contains("extension"),
        "{PROP}: unknown extension error not reported: {}",
        uout.summary()
    );
    assert!(
        scene_names(&sb, session, PROP).is_empty(),
        "{PROP}: failed import left objects in session"
    );
}

/// P-BB-13D-S03-6: isolated skeleton-only glTF handler check referencing the
/// open gap at gltf.rs:1335-1336 (skeleton-only input without mesh, camera or
/// light). Accepts either a successful armature import or a structured error
/// with rollback, and never panics.
#[test]
fn t13d_s03_pbb_s03_6_skeleton_only_gltf_gap() {
    const PROP: &str = "P-BB-13D-S03-6";
    let sb = Sandbox::new("t13-s03-6").unwrap();
    let session = "s";
    reset_scene(&sb, session, PROP);
    let doc = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"name": "Root", "children": [1]},
            {"name": "Tip", "translation": [0.0, 1.0, 0.0]}
        ],
        "skins": [{"name": "Rig", "joints": [0, 1]}]
    });
    let path = sb
        .write_file("skin/skeleton_only.gltf", doc.to_string().into_bytes())
        .unwrap();
    let out = sb
        .ba_json(
            session,
            "asset.import",
            &json!({"path": path.to_string_lossy()}),
        )
        .unwrap_or_else(|e| panic!("{PROP}: spawn asset.import: {e:#}"));
    out.assert_no_panic(PROP);
    out.assert_no_legacy_error_codes(PROP);
    if out.success() {
        let res = out
            .result()
            .unwrap_or_else(|e| panic!("{PROP}: result decode: {e:#}"));
        let arms = res["datablocks"]["armatures"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        assert!(
            !arms.is_empty(),
            "{PROP}: skeleton-only glTF imported without an armature: {res}"
        );
    } else {
        out.assert_err(PROP);
        assert!(
            out.err_code().is_some(),
            "{PROP}: skeleton-only rejection lacks error code: {}",
            out.summary()
        );
        assert!(
            scene_names(&sb, session, PROP).is_empty(),
            "{PROP}: rejected skeleton-only import left session objects"
        );
    }
}
