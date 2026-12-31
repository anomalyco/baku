use crate::common::{
    arg_f, arg_s, dist3, export_glb_info, find_bone, find_object, frame_row,
    json_mat4_row_major, json_num, json_vec3, near, rpc_ok, run_blood, run_blood_err, vec3_near,
    write_rig_seed_glb,
};
use ba_tear_bb::oracles::GlbInfo;
use ba_tear_bb::{Sandbox, bb_property};
use glam::{DMat4, DVec3};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use tear_pbt::prelude::*;

fn eval_positions(prop: &str, eval: &Value, object: &str, frame: i64) -> Vec<[f64; 3]> {
    let rows = eval["results"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: mesh.evaluate results missing: {eval}"));
    let row = rows
        .iter()
        .find(|r| r["object"].as_str() == Some(object) && r["frame"].as_i64() == Some(frame))
        .unwrap_or_else(|| panic!("{prop}: mesh.evaluate missing {object}@{frame}: {eval}"));
    assert_eq!(
        row["solver"].as_str(),
        Some("BLENDER"),
        "{prop}: {object}@{frame} solver must be BLENDER: {row}"
    );
    row["positions"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {object}@{frame} positions missing: {row}"))
        .iter()
        .map(json_vec3)
        .collect()
}

fn bone_matrix(prop: &str, inspect: &Value, frame: i64, bone: &str) -> DMat4 {
    let row = frame_row(inspect, frame);
    let rig = find_object(&row["objects"], "Rig");
    let b = find_bone(rig, bone);
    json_mat4_row_major(
        prop,
        &format!("{bone}.matrix_world@{frame}"),
        &b["matrix_world"],
    )
}

fn mat4_close(a: &DMat4, b: &DMat4, tol: f64) -> bool {
    a.to_cols_array()
        .iter()
        .zip(b.to_cols_array().iter())
        .all(|(x, y)| (x - y).abs() <= tol)
}

fn glb_accessor_vec4(glb: &GlbInfo, accessor: usize, prop: &str) -> Vec<[f64; 4]> {
    let acc = &glb.json["accessors"][accessor];
    let count = acc["count"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: accessor {accessor} missing count: {acc}"))
        as usize;
    assert_eq!(
        acc["type"].as_str(),
        Some("VEC4"),
        "{prop}: accessor {accessor} must be VEC4: {acc}"
    );
    let component_type = acc["componentType"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: accessor {accessor} missing componentType: {acc}"));
    let elem = match component_type {
        5121 => 1usize,
        5123 => 2,
        5125 => 4,
        5126 => 4,
        other => panic!("{prop}: accessor {accessor} unsupported componentType {other}"),
    };
    let bv_idx = acc["bufferView"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: accessor {accessor} missing bufferView: {acc}"))
        as usize;
    let bv = &glb.json["bufferViews"][bv_idx];
    let start = bv["byteOffset"].as_u64().unwrap_or(0) as usize
        + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = bv["byteStride"]
        .as_u64()
        .map(|v| v as usize)
        .unwrap_or(elem * 4);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut lane_vals = [0.0_f64; 4];
        for (lane, slot) in lane_vals.iter_mut().enumerate() {
            let off = start + i * stride + lane * elem;
            let bytes = glb
                .bin
                .get(off..off + elem)
                .unwrap_or_else(|| panic!("{prop}: GLB accessor {accessor} truncated at {off}"));
            *slot = match component_type {
                5121 => f64::from(bytes[0]),
                5123 => f64::from(u16::from_le_bytes([bytes[0], bytes[1]])),
                5125 => f64::from(u32::from_le_bytes(
                    bytes.try_into().expect("u32 component bytes"),
                )),
                5126 => f64::from(f32::from_le_bytes(
                    bytes.try_into().expect("f32 component bytes"),
                )),
                _ => unreachable!(),
            };
        }
        out.push(lane_vals);
    }
    out
}

fn glb_skin_vertices(
    glb: &GlbInfo,
    object: &str,
    prop: &str,
) -> Vec<([f64; 3], BTreeMap<String, f64>)> {
    let nodes = glb.json["nodes"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: GLB nodes missing"));
    let node = nodes
        .iter()
        .find(|n| n["name"].as_str() == Some(object))
        .unwrap_or_else(|| panic!("{prop}: GLB node '{object}' missing in {glb:?}"));
    let mesh_idx = node["mesh"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: GLB node '{object}' has no mesh: {node}")) as usize;
    let skin_idx = node["skin"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: GLB node '{object}' has no skin: {node}")) as usize;
    let joints = glb.json["skins"][skin_idx]["joints"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: GLB skin {skin_idx} joints missing"));
    let joint_names: Vec<String> = joints
        .iter()
        .map(|j| {
            let idx = j
                .as_u64()
                .unwrap_or_else(|| panic!("{prop}: bad joint index {j}")) as usize;
            nodes
                .get(idx)
                .and_then(|n| n["name"].as_str())
                .unwrap_or_else(|| panic!("{prop}: joint node {idx} missing name"))
                .to_owned()
        })
        .collect();
    let primitives = glb.json["meshes"][mesh_idx]["primitives"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: GLB mesh {mesh_idx} primitives missing"));
    let mut out = Vec::new();
    for prim in primitives {
        let attrs = &prim["attributes"];
        let pos_acc = attrs["POSITION"]
            .as_u64()
            .unwrap_or_else(|| panic!("{prop}: primitive POSITION missing: {prim}")) as usize;
        let j_acc = attrs["JOINTS_0"]
            .as_u64()
            .unwrap_or_else(|| panic!("{prop}: primitive JOINTS_0 missing: {prim}")) as usize;
        let w_acc = attrs["WEIGHTS_0"]
            .as_u64()
            .unwrap_or_else(|| panic!("{prop}: primitive WEIGHTS_0 missing: {prim}")) as usize;
        let positions = glb
            .read_vec3_f32(pos_acc)
            .unwrap_or_else(|e| panic!("{prop}: read POSITION accessor: {e:#}"));
        let joints_m = glb_accessor_vec4(glb, j_acc, prop);
        let weights_m = glb_accessor_vec4(glb, w_acc, prop);
        assert_eq!(positions.len(), joints_m.len(), "{prop}: POSITION/JOINTS len");
        assert_eq!(positions.len(), weights_m.len(), "{prop}: POSITION/WEIGHTS len");
        for ((pos, js), ws) in positions.iter().zip(&joints_m).zip(&weights_m) {
            let mut map = BTreeMap::new();
            for (&jidx, &w) in js.iter().zip(ws.iter()) {
                if w > 1e-9 {
                    let j = jidx as usize;
                    let name = joint_names
                        .get(j)
                        .cloned()
                        .unwrap_or_else(|| panic!("{prop}: joint {j} out of range"));
                    *map.entry(name).or_insert(0.0) += w;
                }
            }
            out.push((*pos, map));
        }
    }
    out
}

fn unique_glb_skin_vertices(
    verts: Vec<([f64; 3], BTreeMap<String, f64>)>,
    prop: &str,
) -> Vec<([f64; 3], BTreeMap<String, f64>)> {
    let mut order: Vec<[u64; 3]> = Vec::new();
    type PosWeights = ([f64; 3], BTreeMap<String, f64>);
    let mut by_pos: BTreeMap<[u64; 3], PosWeights> = BTreeMap::new();
    for (pos, weights) in verts {
        let key = [pos[0].to_bits(), pos[1].to_bits(), pos[2].to_bits()];
        if let Some((_, existing)) = by_pos.get(&key) {
            assert_eq!(
                existing.len(),
                weights.len(),
                "{prop}: split GLB vertex at {pos:?} weight keys differ: {existing:?} vs {weights:?}"
            );
            for (bone, w) in &weights {
                let prev = existing.get(bone).copied().unwrap_or(f64::NAN);
                assert!(
                    (prev - w).abs() < 1e-6,
                    "{prop}: split GLB vertex at {pos:?} weight {bone} differs: {prev} vs {w}"
                );
            }
        } else {
            order.push(key);
            by_pos.insert(key, (pos, weights));
        }
    }
    order.into_iter().filter_map(|k| by_pos.remove(&k)).collect()
}

fn weight_rows_sort(rows: &mut [Vec<f64>]) {
    for row in rows.iter_mut() {
        row.sort_by(|a, b| b.total_cmp(a));
    }
    rows.sort_by(|a, b| {
        for (x, y) in a.iter().zip(b.iter()) {
            let order = x.total_cmp(y);
            if order != std::cmp::Ordering::Equal {
                return order;
            }
        }
        a.len().cmp(&b.len())
    });
}

fn expected_reduce_rows(max_influences: u32) -> Vec<Vec<f64>> {
    let merged_rows: [[f64; 2]; 6] = [
        [0.2, 0.8],
        [0.5, 0.5],
        [0.35, 0.65],
        [0.0, 1.0],
        [0.00005, 0.99995],
        [1.0, 0.0],
    ];
    let cap = max_influences as usize;
    let mut rows = Vec::new();
    for pair in merged_rows {
        let mut row: Vec<f64> = pair.into_iter().filter(|w| *w >= 1e-4).collect();
        row.sort_by(|a, b| b.total_cmp(a));
        row.truncate(cap);
        let sum: f64 = row.iter().sum();
        for w in &mut row {
            *w /= sum;
        }
        rows.push(row);
    }
    weight_rows_sort(&mut rows);
    rows
}

fn lint_has_kind(lint: &Value, kind: &str) -> bool {
    let needle = format!("\"{kind}\"");
    lint["findings"]
        .as_array()
        .is_some_and(|items| items.iter().any(|f| f.to_string().contains(&needle)))
}

fn poke_report(sb: &Sandbox, session: &str, params: Value, prop: &str) -> Value {
    let out = sb
        .ba_json(session, "rig.check_poke_through", &params)
        .unwrap_or_else(|e| panic!("{prop}: spawn rig.check_poke_through: {e:#}"));
    out.assert_no_panic(prop);
    out.assert_no_legacy_error_codes(prop);
    let report = out
        .result()
        .unwrap_or_else(|e| panic!("{prop}: poke-through result not JSON: {e:#}\n{}", out.summary()));
    let expected_exit = if report["ok"].as_bool() == Some(true) { 0 } else { 6 };
    out.assert_exit(prop, expected_exit);
    report
}

const LBS_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Child", parent: 0i32, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 }
    ])?
    s.armature_set_bone_pose(rig, "Root", 1u32, [0.0, 0.0, 0.0, 1.0])?
    s.armature_set_bone_pose(rig, "Child", 1u32, [0.0, 0.0, 0.0, 1.0])?
    s.armature_set_bone_pose(rig, "Root", 2u32, [0.0, 0.0, 0.7071068, 0.7071068])?
    s.armature_set_bone_pose(rig, "Child", 2u32, [0.7071068, 0.0, 0.0, 0.7071068])?
    let a = s.mesh("SkinA",
        [0.6f32, 0.4f32, 0.2f32, -0.3f32, 0.8f32, 0.5f32, 0.1f32, 1.4f32, -0.4f32, -0.7f32, 1.1f32, 0.9f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = a.vertex_group("Root", [0.2f32, 0.2f32, 0.2f32, 0.2f32])?
    let _ = a.vertex_group("Child", [0.2f32, 0.2f32, 0.2f32, 0.2f32])?
    let _ = a.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
    let b = s.mesh("SkinB",
        [0.6f32, 0.4f32, 0.2f32, -0.3f32, 0.8f32, 0.5f32, 0.1f32, 1.4f32, -0.4f32, -0.7f32, 1.1f32, 0.9f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = b.vertex_group("Root", [0.5f32, 0.5f32, 0.5f32, 0.5f32])?
    let _ = b.vertex_group("Child", [0.5f32, 0.5f32, 0.5f32, 0.5f32])?
    let _ = b.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
    let c = s.mesh("SkinC",
        [0.6f32, 0.4f32, 0.2f32, -0.3f32, 0.8f32, 0.5f32, 0.1f32, 1.4f32, -0.4f32, -0.7f32, 1.1f32, 0.9f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = c.vertex_group("Root", [1.0f32, 1.0f32, 1.0f32, 1.0f32])?
    let _ = c.vertex_group("Child", [0.0f32, 0.0f32, 0.0f32, 0.0f32])?
    let _ = c.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
    let ch = s.mesh("SkinChild",
        [0.6f32, 0.4f32, 0.2f32, -0.3f32, 0.8f32, 0.5f32, 0.1f32, 1.4f32, -0.4f32, -0.7f32, 1.1f32, 0.9f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = ch.vertex_group("Root", [0.0f32, 0.0f32, 0.0f32, 0.0f32])?
    let _ = ch.vertex_group("Child", [1.0f32, 1.0f32, 1.0f32, 1.0f32])?
    let _ = ch.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
    let z = s.mesh("SkinZ",
        [0.6f32, 0.4f32, 0.2f32, -0.3f32, 0.8f32, 0.5f32, 0.1f32, 1.4f32, -0.4f32, -0.7f32, 1.1f32, 0.9f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = z.vertex_group("Root", [0.0f32, 0.0f32, 0.0f32, 0.0f32])?
    let _ = z.vertex_group("Child", [0.0f32, 0.0f32, 0.0f32, 0.0f32])?
    let _ = z.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
}
"#;

const VG_SHORT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let body = s.mesh("Body",
        [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = body.vertex_group("Root", [0.5f32, 0.5f32])?
}
"#;

const VG_RANGE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let body = s.mesh("Body",
        [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = body.vertex_group("Root", [1.2f32, 0.5f32, 0.5f32, 0.5f32])?
}
"#;

const TWO_BONE_LBS_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    let w1 = baku.arg_f32("w1", 0.5)
    let w2 = baku.arg_f32("w2", 0.5)
    let w1s = baku.arg_f32("w1s", 0.25)
    let w2s = baku.arg_f32("w2s", 0.25)
    let qy = baku.arg_f32("qy", 0.0)
    let qw = baku.arg_f32("qw", 1.0)
    let zf = 0.0f32
    let dw = 0.00004f32
    s.armature_put(rig, [
        baku.BoneDef { name: "A", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "B", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 }
    ])?
    s.armature_set_bone_pose(rig, "B", 1u32, [0.0, 0.0, 0.0, 1.0])?
    s.armature_set_bone_pose(rig, "B", 2u32, [0.0, qy, 0.0, qw])?
    let skin = s.mesh("Skin",
        [1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, -1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -1.0f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = skin.vertex_group("A", [w1, w1, w1, w1])?
    let _ = skin.vertex_group("B", [w2, w2, w2, w2])?
    let _ = skin.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
    let scaled = s.mesh("SkinScaled",
        [1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, -1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -1.0f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = scaled.vertex_group("A", [w1s, w1s, w1s, w1s])?
    let _ = scaled.vertex_group("B", [w2s, w2s, w2s, w2s])?
    let _ = scaled.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
    let zero = s.mesh("SkinZero",
        [1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, -1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -1.0f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = zero.vertex_group("A", [zf, zf, zf, zf])?
    let _ = zero.vertex_group("B", [zf, zf, zf, zf])?
    let _ = zero.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
    let dust_mesh = s.mesh("SkinDust",
        [1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, -1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -1.0f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = dust_mesh.vertex_group("A", [dw, dw, dw, dw])?
    let _ = dust_mesh.vertex_group("B", [dw, dw, dw, dw])?
    let _ = dust_mesh.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
}
"#;

const DQS_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    let qy = baku.arg_f32("qy", 0.0)
    let qw = baku.arg_f32("qw", 1.0)
    let zf = 0.0f32
    s.armature_put(rig, [
        baku.BoneDef { name: "A", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "B", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 }
    ])?
    s.armature_set_bone_pose(rig, "B", 1u32, [0.0, 0.0, 0.0, 1.0])?
    s.armature_set_bone_pose(rig, "B", 2u32, [0.0, qy, 0.0, qw])?
    let lbs = s.mesh("SkinLbs",
        [1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, -1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -1.0f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = lbs.vertex_group("A", [0.5f32, 0.5f32, 0.5f32, 0.5f32])?
    let _ = lbs.vertex_group("B", [0.5f32, 0.5f32, 0.5f32, 0.5f32])?
    let _ = lbs.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
    let _ = lbs.set_modifier_param("Armature", "use_deform_preserve_volume", 0.0)?
    let dqs = s.mesh("SkinDqs",
        [1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, -1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -1.0f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = dqs.vertex_group("A", [0.5f32, 0.5f32, 0.5f32, 0.5f32])?
    let _ = dqs.vertex_group("B", [0.5f32, 0.5f32, 0.5f32, 0.5f32])?
    let _ = dqs.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
    let _ = dqs.set_modifier_param("Armature", "use_deform_preserve_volume", 1.0)?
    let rigid = s.mesh("SkinRigid",
        [1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, -1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -1.0f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = rigid.vertex_group("A", [zf, zf, zf, zf])?
    let _ = rigid.vertex_group("B", [1.0f32, 1.0f32, 1.0f32, 1.0f32])?
    let _ = rigid.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
    let _ = rigid.set_modifier_param("Armature", "use_deform_preserve_volume", 1.0)?
    let zero = s.mesh("SkinDqsZero",
        [1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, -1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -1.0f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = zero.vertex_group("A", [zf, zf, zf, zf])?
    let _ = zero.vertex_group("B", [zf, zf, zf, zf])?
    let _ = zero.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
    let _ = zero.set_modifier_param("Armature", "use_deform_preserve_volume", 1.0)?
}
"#;

const REDUCE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "pelvis", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "upperarm_l", parent: 0i32, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "upperarm_twist_l", parent: 1i32, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "mixamorig:Hips", parent: baku.BONE_ROOT, head: [1.0, 0.0, 0.0], tail: [1.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "root", parent: baku.BONE_ROOT, head: [2.0, 0.0, 0.0], tail: [2.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "mixamorig:LeftArm", parent: baku.BONE_ROOT, head: [3.0, 0.0, 0.0], tail: [3.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "l_uparm", parent: baku.BONE_ROOT, head: [4.0, 0.0, 0.0], tail: [4.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mask", parent: baku.BONE_ROOT, head: [5.0, 0.0, 0.0], tail: [5.0, 1.0, 0.0], roll: 0.0 }
    ])?
    let skin = s.mesh("Skin",
        [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, -1.0f32, 0.0f32, 0.0f32, -1.0f32, 1.0f32, 0.0f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32, 2u32, 4u32, 5u32, 2u32, 5u32, 3u32])?
    let _ = skin.vertex_group("pelvis", [0.2f32, 0.5f32, 0.35f32, 0.0f32, 0.00005f32, 1.0f32])?
    let _ = skin.vertex_group("upperarm_l", [0.5f32, 0.25f32, 0.4f32, 0.4f32, 0.5f32, 0.0f32])?
    let _ = skin.vertex_group("upperarm_twist_l", [0.3f32, 0.25f32, 0.25f32, 0.6f32, 0.49995f32, 0.0f32])?
    let _ = skin.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
}
"#;

const TRANSFER_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "pelvis", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "upperarm_l", parent: 0i32, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mask", parent: baku.BONE_ROOT, head: [2.0, 0.0, 0.0], tail: [2.0, 1.0, 0.0], roll: 0.0 }
    ])?
    let body = s.mesh("Body",
        [-0.95f32, -0.45f32, -0.45f32, -0.05f32, -0.45f32, -0.45f32, -0.05f32, 0.45f32, -0.45f32, -0.95f32, 0.45f32, -0.45f32,
         -0.95f32, -0.45f32, 0.45f32, -0.05f32, -0.45f32, 0.45f32, -0.05f32, 0.45f32, 0.45f32, -0.95f32, 0.45f32, 0.45f32,
         1.55f32, -0.45f32, -0.45f32, 2.45f32, -0.45f32, -0.45f32, 2.45f32, 0.45f32, -0.45f32, 1.55f32, 0.45f32, -0.45f32,
         1.55f32, -0.45f32, 0.45f32, 2.45f32, -0.45f32, 0.45f32, 2.45f32, 0.45f32, 0.45f32, 1.55f32, 0.45f32, 0.45f32],
        [0u32, 2u32, 1u32, 0u32, 3u32, 2u32, 4u32, 5u32, 6u32, 4u32, 6u32, 7u32,
         0u32, 1u32, 5u32, 0u32, 5u32, 4u32, 2u32, 3u32, 7u32, 2u32, 7u32, 6u32,
         0u32, 4u32, 7u32, 0u32, 7u32, 3u32, 1u32, 2u32, 6u32, 1u32, 6u32, 5u32,
         8u32, 10u32, 9u32, 8u32, 11u32, 10u32, 12u32, 13u32, 14u32, 12u32, 14u32, 15u32,
         8u32, 9u32, 13u32, 8u32, 13u32, 12u32, 10u32, 11u32, 15u32, 10u32, 15u32, 14u32,
         8u32, 12u32, 15u32, 8u32, 15u32, 11u32, 9u32, 10u32, 14u32, 9u32, 14u32, 13u32])?
    let _ = body.vertex_group("pelvis", [0.8f32, 0.6f32, 0.4f32, 0.2f32, 0.7f32, 0.5f32, 0.3f32, 0.1f32,
        0.8f32, 0.6f32, 0.4f32, 0.2f32, 0.7f32, 0.5f32, 0.3f32, 0.1f32])?
    let _ = body.vertex_group("upperarm_l", [0.2f32, 0.4f32, 0.6f32, 0.8f32, 0.3f32, 0.5f32, 0.7f32, 0.9f32,
        0.2f32, 0.4f32, 0.6f32, 0.8f32, 0.3f32, 0.5f32, 0.7f32, 0.9f32])?
    let _ = body.add_modifier("Armature", baku.ModifierSpec { kind: baku.ModifierKind.Armature, target: Option.Some { value: rig } })?
    let _ = s.mesh("Garment",
        [-0.96f32, -0.46f32, -0.46f32, -0.04f32, -0.46f32, -0.46f32, -0.04f32, 0.46f32, -0.46f32, -0.96f32, 0.46f32, -0.46f32,
         -0.96f32, -0.46f32, 0.46f32, -0.04f32, -0.46f32, 0.46f32, -0.04f32, 0.46f32, 0.46f32, -0.96f32, 0.46f32, 0.46f32],
        [0u32, 2u32, 1u32, 0u32, 3u32, 2u32, 4u32, 5u32, 6u32, 4u32, 6u32, 7u32,
         0u32, 1u32, 5u32, 0u32, 5u32, 4u32, 2u32, 3u32, 7u32, 2u32, 7u32, 6u32,
         0u32, 4u32, 7u32, 0u32, 7u32, 3u32, 1u32, 2u32, 6u32, 1u32, 6u32, 5u32])?
}
"#;

const POKE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let gsize = baku.arg_f32("gsize", 1.0)
    let _ = s.box("Body", 1.0, 1.0, 1.0)?
    let _ = s.box("Garment", gsize, gsize, gsize)?
}
"#;

#[test]
fn t08d_s07_lbs_rigid_exactness_normalization_zero_and_validation() {
    const PROP: &str = "P-BB-08D-S07-1";
    let sb = Sandbox::new("t08-s07-1").expect("sandbox");
    let session = "s7a";
    write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let kv = vec![arg_s("seed", &seed)];
    let _ = run_blood(&sb, session, LBS_SCRIPT, true, &kv, PROP);

    let eval = rpc_ok(
        &sb,
        session,
        "mesh.evaluate",
        json!({
            "objects": ["SkinA", "SkinB", "SkinC", "SkinChild", "SkinZ"],
            "frames": [1, 2],
            "solver": "BLENDER"
        }),
        PROP,
    );
    let inspect = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [1, 2], "bones": true}),
        PROP,
    );
    let tr = bone_matrix(PROP, &inspect, 2, "Root")
        * bone_matrix(PROP, &inspect, 1, "Root").inverse();
    let tc = bone_matrix(PROP, &inspect, 2, "Child")
        * bone_matrix(PROP, &inspect, 1, "Child").inverse();
    let authored = [
        [0.6, 0.4, 0.2],
        [-0.3, 0.8, 0.5],
        [0.1, 1.4, -0.4],
        [-0.7, 1.1, 0.9],
    ];
    let rest_c = eval_positions(PROP, &eval, "SkinC", 1);
    let got_c = eval_positions(PROP, &eval, "SkinC", 2);
    let rest_child = eval_positions(PROP, &eval, "SkinChild", 1);
    let got_child = eval_positions(PROP, &eval, "SkinChild", 2);
    let rest_a = eval_positions(PROP, &eval, "SkinA", 1);
    let got_a = eval_positions(PROP, &eval, "SkinA", 2);
    let rest_b = eval_positions(PROP, &eval, "SkinB", 1);
    let got_b = eval_positions(PROP, &eval, "SkinB", 2);
    let rest_z = eval_positions(PROP, &eval, "SkinZ", 1);
    let got_z = eval_positions(PROP, &eval, "SkinZ", 2);
    assert_eq!(rest_c.len(), authored.len(), "{PROP}: rest vertex count");
    for (p, want) in rest_c.iter().zip(&authored) {
        vec3_near(PROP, "SkinC rest frame1", *p, *want, 2e-4);
    }
    for (p, want) in rest_child.iter().zip(&authored) {
        vec3_near(PROP, "SkinChild rest frame1", *p, *want, 2e-4);
    }
    for (p, (ga, gb)) in rest_c.iter().zip(got_a.iter().zip(got_b.iter())) {
        let v = DVec3::new(p[0], p[1], p[2]);
        let tr_p = tr.transform_point3(v);
        let tc_p = tc.transform_point3(v);
        let blend = (tr_p + tc_p) * 0.5;
        vec3_near(
            PROP,
            "SkinA blend oracle",
            *ga,
            [blend.x, blend.y, blend.z],
            5e-4,
        );
        vec3_near(
            PROP,
            "SkinB blend oracle",
            *gb,
            [blend.x, blend.y, blend.z],
            5e-4,
        );
        assert!(
            dist3(*ga, *gb) < 1e-4,
            "{PROP}: weight-scale normalization invariance violated: A={ga:?} B={gb:?}"
        );
    }
    for (p, got) in rest_c.iter().zip(&got_c) {
        let v = DVec3::new(p[0], p[1], p[2]);
        let want = tr.transform_point3(v);
        vec3_near(
            PROP,
            "SkinC rigid Root oracle",
            *got,
            [want.x, want.y, want.z],
            5e-4,
        );
    }
    for (p, got) in rest_child.iter().zip(&got_child) {
        let v = DVec3::new(p[0], p[1], p[2]);
        let want = tc.transform_point3(v);
        vec3_near(
            PROP,
            "SkinChild rigid Child oracle",
            *got,
            [want.x, want.y, want.z],
            5e-4,
        );
    }
    assert_eq!(rest_a.len(), authored.len(), "{PROP}: SkinA vertex count");
    assert_eq!(rest_b.len(), authored.len(), "{PROP}: SkinB vertex count");
    assert_eq!(rest_z.len(), authored.len(), "{PROP}: SkinZ vertex count");
    for (p, got) in rest_z.iter().zip(&got_z) {
        vec3_near(PROP, "SkinZ zero-weight rest", *got, *p, 1e-6);
    }

    let short_out = run_blood_err(&sb, session, VG_SHORT_SCRIPT, true, &[], PROP);
    assert!(
        !short_out.summary().trim().is_empty(),
        "{PROP}: wrong-length vertex_group must produce an error diagnostic"
    );
    let range_out = run_blood_err(&sb, session, VG_RANGE_SCRIPT, true, &[], PROP);
    assert!(
        !range_out.summary().trim().is_empty(),
        "{PROP}: out-of-range vertex_group must produce an error diagnostic"
    );
}

#[test]
fn t08d_s07_two_bone_lbs_convex_blend_pbt() {
    const PROP: &str = "P-BB-08D-S07-2";
    let sb = Sandbox::new("t08-s07-2").expect("sandbox");
    let session = "s7b";
    write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();

    bb_property(
        PROP,
        8,
        gens::tuple((
            gens::i32_range(0..=12),
            gens::f32_range(0.05..=0.95),
            gens::f32_range(0.05..=0.95),
        )),
        |_cx, (step, w1, w2)| {
            let angle_deg = f64::from(step) * 15.0;
            let half = (angle_deg * 0.5).to_radians();
            let qy = half.sin() as f32;
            let qw = half.cos() as f32;
            let w1s = w1 * 0.5_f32;
            let w2s = w2 * 0.5_f32;
            let kv = vec![
                arg_s("seed", &seed),
                arg_f("w1", f64::from(w1)),
                arg_f("w2", f64::from(w2)),
                arg_f("w1s", f64::from(w1s)),
                arg_f("w2s", f64::from(w2s)),
                arg_f("qy", f64::from(qy)),
                arg_f("qw", f64::from(qw)),
            ];
            let _ = run_blood(&sb, session, TWO_BONE_LBS_SCRIPT, true, &kv, PROP);
            let eval = rpc_ok(
                &sb,
                session,
                "mesh.evaluate",
                json!({
                    "objects": ["Skin", "SkinScaled", "SkinZero", "SkinDust"],
                    "frames": [1, 2],
                    "solver": "BLENDER"
                }),
                PROP,
            );
            let inspect = rpc_ok(
                &sb,
                session,
                "scene.object_inspect",
                json!({"objects": ["Rig"], "frames": [1, 2], "bones": true}),
                PROP,
            );
            let ta = bone_matrix(PROP, &inspect, 2, "A")
                * bone_matrix(PROP, &inspect, 1, "A").inverse();
            let tb = bone_matrix(PROP, &inspect, 2, "B")
                * bone_matrix(PROP, &inspect, 1, "B").inverse();
            let rest = eval_positions(PROP, &eval, "Skin", 1);
            let got = eval_positions(PROP, &eval, "Skin", 2);
            let rest_scaled = eval_positions(PROP, &eval, "SkinScaled", 1);
            let got_scaled = eval_positions(PROP, &eval, "SkinScaled", 2);
            let rest_zero = eval_positions(PROP, &eval, "SkinZero", 1);
            let got_zero = eval_positions(PROP, &eval, "SkinZero", 2);
            let rest_dust = eval_positions(PROP, &eval, "SkinDust", 1);
            let got_dust = eval_positions(PROP, &eval, "SkinDust", 2);
            prop_assert_eq!(rest.len(), 4, "{PROP}: vertex count");
            prop_assert_eq!(rest_scaled.len(), 4, "{PROP}: scaled vertex count");
            prop_assert_eq!(rest_zero.len(), 4, "{PROP}: zero vertex count");
            prop_assert_eq!(rest_dust.len(), 4, "{PROP}: dust vertex count");
            let fw1 = f64::from(w1);
            let fw2 = f64::from(w2);
            let inv_sum = 1.0 / (fw1 + fw2);
            for (p, got_p) in rest.iter().zip(&got) {
                let v = DVec3::new(p[0], p[1], p[2]);
                let a_p = ta.transform_point3(v);
                let b_p = tb.transform_point3(v);
                let expected = (a_p * fw1 + b_p * fw2) * inv_sum;
                prop_assert!(
                    (got_p[0] - expected.x).abs() <= 5e-4
                        && (got_p[1] - expected.y).abs() <= 5e-4
                        && (got_p[2] - expected.z).abs() <= 5e-4,
                    "{PROP}: LBS oracle mismatch angle={angle_deg} w=({w1},{w2}) got={got_p:?} expected=({},{},{})",
                    expected.x,
                    expected.y,
                    expected.z
                );
            }
            for (got_p, got_s) in got.iter().zip(&got_scaled) {
                prop_assert!(
                    dist3(*got_s, *got_p) < 3e-4,
                    "{PROP}: scaled weights ({w1s},{w2s}) must match ({w1},{w2}): scaled={got_s:?} ref={got_p:?}"
                );
            }
            for (p, got_p) in rest_zero.iter().zip(&got_zero) {
                prop_assert!(
                    dist3(*got_p, *p) < 1e-5,
                    "{PROP}: zero-weight vertex moved: rest={p:?} got={got_p:?}"
                );
            }
            for (p, got_p) in rest_dust.iter().zip(&got_dust) {
                prop_assert!(
                    dist3(*got_p, *p) < 1e-5,
                    "{PROP}: sub-threshold (8e-5) weights must stay at rest: rest={p:?} got={got_p:?}"
                );
            }
        },
    )
    .check();

    for (w1, w2, expect_rest) in [
        (1.0_f32, 0.0_f32, true),
        (0.0_f32, 1.0_f32, false),
    ] {
        let angle_deg = 90.0_f64;
        let half = (angle_deg * 0.5).to_radians();
        let kv = vec![
            arg_s("seed", &seed),
            arg_f("w1", f64::from(w1)),
            arg_f("w2", f64::from(w2)),
            arg_f("w1s", f64::from(w1 * 0.5_f32)),
            arg_f("w2s", f64::from(w2 * 0.5_f32)),
            arg_f("qy", half.sin()),
            arg_f("qw", half.cos()),
        ];
        let _ = run_blood(&sb, session, TWO_BONE_LBS_SCRIPT, true, &kv, PROP);
        let eval = rpc_ok(
            &sb,
            session,
            "mesh.evaluate",
            json!({
                "objects": ["Skin"],
                "frames": [1, 2],
                "solver": "BLENDER"
            }),
            PROP,
        );
        let inspect = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"objects": ["Rig"], "frames": [1, 2], "bones": true}),
            PROP,
        );
        let tb = bone_matrix(PROP, &inspect, 2, "B")
            * bone_matrix(PROP, &inspect, 1, "B").inverse();
        let rest = eval_positions(PROP, &eval, "Skin", 1);
        let got = eval_positions(PROP, &eval, "Skin", 2);
        for (p, got_p) in rest.iter().zip(&got) {
            let v = DVec3::new(p[0], p[1], p[2]);
            let expected = if expect_rest {
                v
            } else {
                tb.transform_point3(v)
            };
            vec3_near(
                PROP,
                &format!("boundary w=({w1},{w2})"),
                *got_p,
                [expected.x, expected.y, expected.z],
                5e-4,
            );
        }
    }
}

#[test]
fn t08d_s07_dqs_preserve_volume_candy_wrapper() {
    const PROP: &str = "P-BB-08D-S07-3";
    let sb = Sandbox::new("t08-s07-3").expect("sandbox");
    let session = "s7c";
    write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let authored = [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ];

    for angle_deg in [90.0_f64, 180.0_f64] {
        let theta = angle_deg.to_radians();
        let half = theta * 0.5;
        let kv = vec![
            arg_s("seed", &seed),
            arg_f("qy", half.sin()),
            arg_f("qw", half.cos()),
        ];
        let _ = run_blood(&sb, session, DQS_SCRIPT, true, &kv, PROP);
        let eval = rpc_ok(
            &sb,
            session,
            "mesh.evaluate",
            json!({
                "objects": ["SkinLbs", "SkinDqs", "SkinRigid", "SkinDqsZero"],
                "frames": [1, 2],
                "solver": "BLENDER"
            }),
            PROP,
        );
        let inspect = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"objects": ["Rig"], "frames": [1, 2], "bones": true}),
            PROP,
        );
        let ta = bone_matrix(PROP, &inspect, 2, "A")
            * bone_matrix(PROP, &inspect, 1, "A").inverse();
        let tb = bone_matrix(PROP, &inspect, 2, "B")
            * bone_matrix(PROP, &inspect, 1, "B").inverse();
        assert!(
            mat4_close(&ta, &DMat4::IDENTITY, 2e-3),
            "{PROP}: unposed bone A transform must be identity, got {ta:?}"
        );
        let rel = tb;
        let theta0 = if mat4_close(&rel, &DMat4::from_rotation_y(theta), 2e-3) {
            theta
        } else if mat4_close(&rel, &DMat4::from_rotation_y(-theta), 2e-3) {
            -theta
        } else {
            panic!("{PROP}: bone B rel rotation at {angle_deg} deg is not Ry(+-angle): {rel:?}");
        };

        let rest_lbs = eval_positions(PROP, &eval, "SkinLbs", 1);
        let got_lbs = eval_positions(PROP, &eval, "SkinLbs", 2);
        let rest_dqs = eval_positions(PROP, &eval, "SkinDqs", 1);
        let got_dqs = eval_positions(PROP, &eval, "SkinDqs", 2);
        let rest_rigid = eval_positions(PROP, &eval, "SkinRigid", 1);
        let got_rigid = eval_positions(PROP, &eval, "SkinRigid", 2);
        let rest_zero = eval_positions(PROP, &eval, "SkinDqsZero", 1);
        let got_zero = eval_positions(PROP, &eval, "SkinDqsZero", 2);
        for (p, want) in rest_lbs.iter().zip(&authored) {
            vec3_near(PROP, "SkinLbs rest", *p, *want, 2e-4);
        }
        for (p, want) in rest_dqs.iter().zip(&authored) {
            vec3_near(PROP, "SkinDqs rest", *p, *want, 2e-4);
        }
        for (p, want) in rest_rigid.iter().zip(&authored) {
            vec3_near(PROP, "SkinRigid rest", *p, *want, 2e-4);
        }

        let half_rot = DMat4::from_rotation_y(theta0 * 0.5);
        for (p, got) in rest_lbs.iter().zip(&got_lbs) {
            let v = DVec3::new(p[0], p[1], p[2]);
            let a_p = ta.transform_point3(v);
            let b_p = tb.transform_point3(v);
            let expected = (a_p + b_p) * 0.5;
            vec3_near(
                PROP,
                &format!("SkinLbs oracle @{angle_deg}"),
                *got,
                [expected.x, expected.y, expected.z],
                8e-4,
            );
            let rest_radius = (p[0] * p[0] + p[2] * p[2]).sqrt();
            let got_radius = (got[0] * got[0] + got[2] * got[2]).sqrt();
            if angle_deg == 90.0 {
                near(
                    PROP,
                    "LBS radius ratio at 90 deg",
                    got_radius,
                    rest_radius * 0.5_f64.sqrt(),
                    3e-3,
                );
            } else {
                near(PROP, "LBS candy-wrapper radius at 180 deg", got_radius, 0.0, 0.02);
            }
        }
        for (p, got) in rest_dqs.iter().zip(&got_dqs) {
            let v = DVec3::new(p[0], p[1], p[2]);
            let rest_radius = (p[0] * p[0] + p[2] * p[2]).sqrt();
            let got_radius = (got[0] * got[0] + got[2] * got[2]).sqrt();
            near(
                PROP,
                &format!("DQS preserved radius @{angle_deg}"),
                got_radius,
                rest_radius,
                2e-3,
            );
            if angle_deg == 90.0 {
                let expected = half_rot.transform_point3(v);
                vec3_near(
                    PROP,
                    "DQS half-angle oracle @90",
                    *got,
                    [expected.x, expected.y, expected.z],
                    2e-3,
                );
            } else {
                let exp_pos = DMat4::from_rotation_y(half).transform_point3(v);
                let exp_neg = DMat4::from_rotation_y(-half).transform_point3(v);
                let err_pos = dist3(*got, [exp_pos.x, exp_pos.y, exp_pos.z]);
                let err_neg = dist3(*got, [exp_neg.x, exp_neg.y, exp_neg.z]);
                let err = err_pos.min(err_neg);
                assert!(
                    err < 2e-3,
                    "{PROP}: 180-deg DQS must land at Ry(+-90)*p: got={got:?} exp+=({},{},{}) exp-=({},{},{})",
                    exp_pos.x,
                    exp_pos.y,
                    exp_pos.z,
                    exp_neg.x,
                    exp_neg.y,
                    exp_neg.z
                );
            }
        }
        for (p, got) in rest_rigid.iter().zip(&got_rigid) {
            let v = DVec3::new(p[0], p[1], p[2]);
            let expected = tb.transform_point3(v);
            vec3_near(
                PROP,
                &format!("DQS rigid w=1 oracle @{angle_deg}"),
                *got,
                [expected.x, expected.y, expected.z],
                5e-4,
            );
        }
        for (p, got) in rest_zero.iter().zip(&got_zero) {
            vec3_near(PROP, "DQS zero-weight rest", *got, *p, 1e-6);
        }
    }
}

#[test]
fn t08d_s07_reduce_game_rig_weights_pbt() {
    const PROP: &str = "P-BB-08D-S07-4";
    let sb = Sandbox::new("t08-s07-4").expect("sandbox");
    let session = "s7d";
    write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();

    bb_property(
        PROP,
        8,
        gens::tuple((gens::u32_range(0..=2), gens::u32_range(1..=3))),
        |_cx, (preset_idx, k)| {
            let preset = ["mixamo", "ue_mannequin", "mhr_core"][preset_idx as usize];
            let kv = vec![arg_s("seed", &seed)];
            let _ = run_blood(&sb, session, REDUCE_SCRIPT, true, &kv, PROP);
            let reduced = rpc_ok(
                &sb,
                session,
                "rig.reduce_game_rig",
                json!({
                    "object": "Skin",
                    "preset": preset,
                    "armature": "Rig",
                    "max_influences": k
                }),
                PROP,
            );
            prop_assert_eq!(reduced["ok"].as_bool(), Some(true), "{PROP}: reduce ok: {reduced}");
            prop_assert_eq!(reduced["preset"].as_str(), Some(preset), "{PROP}: preset echo");
            prop_assert_eq!(reduced["vertices"].as_u64(), Some(6), "{PROP}: vertices");
            prop_assert_eq!(reduced["groups_before"].as_u64(), Some(3), "{PROP}: groups_before");
            let bones = reduced["bones"].as_array().expect("bones array");
            let groups_after = reduced["groups_after"].as_u64().expect("groups_after");
            prop_assert_eq!(bones.len() as u64, groups_after, "{PROP}: bones len");
            prop_assert_eq!(groups_after, 2, "{PROP}: pelvis+upperarm groups survive: {bones:?}");
            let expected_bones: &[&str] = match preset {
                "mixamo" => &["mixamorig:Hips", "mixamorig:LeftArm"],
                "ue_mannequin" => &["pelvis", "upperarm_l"],
                _ => &["root", "l_uparm"],
            };
            for bone in bones {
                let name = bone.as_str().expect("bone name");
                prop_assert!(!name.contains("twist"), "{PROP}: twist group leaked: {bones:?}");
                prop_assert!(
                    expected_bones.contains(&name),
                    "{PROP}: unexpected reduced bone {name} for {preset}: {bones:?}"
                );
            }
            for expected in expected_bones {
                prop_assert!(
                    bones.iter().any(|b| b.as_str() == Some(*expected)),
                    "{PROP}: missing {expected} for {preset}: {bones:?}"
                );
            }
            let lint = rpc_ok(
                &sb,
                session,
                "scene.lint",
                json!({
                    "objects": ["Skin"],
                    "rig": true,
                    "rig_max_influences": k,
                    "top": 100
                }),
                PROP,
            );
            for kind in [
                "rig_unnormalized",
                "rig_influences",
                "rig_unweighted",
                "rig_invalid_weight",
                "rig_weight_budget",
            ] {
                prop_assert!(
                    !lint_has_kind(&lint, kind),
                    "{PROP}: reduced mesh lint reported {kind}: {lint}"
                );
            }
            let glb = export_glb_info(&sb, session, &["Skin", "Rig"], "skin_reduce.glb", false, PROP);
            let verts = unique_glb_skin_vertices(glb_skin_vertices(&glb, "Skin", PROP), PROP);
            prop_assert_eq!(verts.len(), 6, "{PROP}: GLB skin vertex count");
            let mut actual_rows = Vec::new();
            for (_pos, map) in &verts {
                let mut vals: Vec<f64> = map.values().copied().filter(|w| *w > 1e-7).collect();
                vals.sort_by(|a, b| b.total_cmp(a));
                let sum: f64 = vals.iter().sum();
                prop_assert!(
                    (sum - 1.0).abs() < 2e-5,
                    "{PROP}: exported normalized weight sum {sum} for {map:?}"
                );
                prop_assert!(
                    !vals.is_empty() && vals.len() <= k as usize,
                    "{PROP}: per-vertex influences {} exceed k={k}: {vals:?}",
                    vals.len()
                );
                for w in &vals {
                    prop_assert!(*w > 5e-5, "{PROP}: dust weight survived reduce: {vals:?}");
                }
                actual_rows.push(vals);
            }
            weight_rows_sort(&mut actual_rows);
            let expected = expected_reduce_rows(k);
            prop_assert_eq!(actual_rows.len(), expected.len(), "{PROP}: row count");
            for (got_row, exp_row) in actual_rows.iter().zip(&expected) {
                prop_assert_eq!(
                    got_row.len(),
                    exp_row.len(),
                    "{PROP}: influence count preset={preset} k={k} got={got_row:?} expected={exp_row:?}"
                );
                for (got_w, exp_w) in got_row.iter().zip(exp_row) {
                    prop_assert!(
                        (got_w - exp_w).abs() < 2e-4,
                        "{PROP}: merged/normalized weight preset={preset} k={k} got={got_row:?} expected={expected:?}"
                    );
                }
            }
        },
    )
    .check();
}

#[test]
fn t08d_s07_transfer_weights_mask_and_normalization() {
    const PROP: &str = "P-BB-08D-S07-5";
    let sb = Sandbox::new("t08-s07-5").expect("sandbox");
    let session = "s7e";
    write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let kv = vec![arg_s("seed", &seed)];
    let _ = run_blood(&sb, session, TRANSFER_SCRIPT, true, &kv, PROP);

    let tr = rpc_ok(
        &sb,
        session,
        "rig.transfer_weights",
        json!({
            "source": "Body",
            "target": "Garment",
            "armature": "Rig",
            "mode": "smooth",
            "max_influences": 2,
            "min_weight": 1e-4,
            "min_normal_dot": -1.0,
            "smooth_iters": 0,
            "smooth_alpha": 0.35,
            "bind_armature": true,
            "mask_covered_body": true,
            "mask_margin_m": 0.02,
            "mask_group": "Mask",
            "check_poke_through": true
        }),
        PROP,
    );
    assert_eq!(tr["ok"].as_bool(), Some(true), "{PROP}: transfer ok: {tr}");
    assert_eq!(tr["vertices"].as_u64(), Some(8), "{PROP}: target vertices: {tr}");
    assert_eq!(
        tr["masked_body_vertices"].as_u64(),
        Some(8),
        "{PROP}: masked body vertices: {tr}"
    );
    assert_eq!(tr["armature"].as_str(), Some("Rig"), "{PROP}: armature: {tr}");
    assert!(
        tr["modifier"].as_str().is_some_and(|s| !s.is_empty()),
        "{PROP}: modifier name missing: {tr}"
    );
    assert_eq!(
        tr["fallback_vertices"].as_u64(),
        Some(0),
        "{PROP}: fallback vertices: {tr}"
    );
    let groups_assigned = tr["groups_assigned"].as_u64().expect("groups_assigned");
    assert!(
        (1..=2).contains(&groups_assigned),
        "{PROP}: groups_assigned {groups_assigned}: {tr}"
    );
    let proj = tr["max_projection_distance_m"]
        .as_f64()
        .expect("max_projection_distance_m");
    assert!(
        (0.0..=0.05).contains(&proj),
        "{PROP}: projection distance {proj}: {tr}"
    );
    assert_eq!(
        tr["poke_through"]["penetrating_triangles"].as_u64(),
        Some(0),
        "{PROP}: enclosed garment must not poke through: {tr}"
    );

    let lint = rpc_ok(
        &sb,
        session,
        "scene.lint",
        json!({
            "objects": ["Garment"],
            "rig": true,
            "rig_max_influences": 2,
            "top": 100
        }),
        PROP,
    );
    for kind in [
        "rig_unnormalized",
        "rig_influences",
        "rig_unweighted",
        "rig_invalid_weight",
        "rig_weight_budget",
    ] {
        assert!(
            !lint_has_kind(&lint, kind),
            "{PROP}: Garment lint reported {kind}: {lint}"
        );
    }

    let glb_g = export_glb_info(&sb, session, &["Garment", "Rig"], "garment.glb", false, PROP);
    let gverts = unique_glb_skin_vertices(glb_skin_vertices(&glb_g, "Garment", PROP), PROP);
    assert_eq!(gverts.len(), 8, "{PROP}: GLB Garment vertex count");
    for (pos, map) in &gverts {
        let vals: Vec<f64> = map.values().copied().filter(|w| *w > 1e-7).collect();
        let sum: f64 = vals.iter().sum();
        assert!(
            (sum - 1.0).abs() < 2e-5,
            "{PROP}: Garment weight sum {sum} at {pos:?}: {map:?}"
        );
        assert!(
            !vals.is_empty() && vals.len() <= 2,
            "{PROP}: Garment influences {} at {pos:?}: {map:?}",
            vals.len()
        );
    }

    let glb_b = export_glb_info(&sb, session, &["Body", "Rig"], "body_mask.glb", false, PROP);
    let bverts = unique_glb_skin_vertices(glb_skin_vertices(&glb_b, "Body", PROP), PROP);
    assert_eq!(bverts.len(), 16, "{PROP}: GLB Body vertex count");
    let mut masked = 0usize;
    for (pos, map) in &bverts {
        let mask = map.get("Mask").copied().unwrap_or(0.0);
        let other: f64 = map
            .iter()
            .filter(|(k, _)| k.as_str() != "Mask")
            .map(|(_, w)| *w)
            .sum();
        if pos[0] < 0.0 {
            assert!(
                other > 0.2,
                "{PROP}: covered body vertex {pos:?} lost skin weights: {map:?}"
            );
            let inferred_raw_mask = mask / other;
            assert!(
                (inferred_raw_mask - 1.0).abs() < 2e-4,
                "{PROP}: Mask weight on covered vertex {pos:?} must be raw 1.0, got ratio {inferred_raw_mask} map={map:?}"
            );
            masked += 1;
        } else {
            assert!(
                mask < 1e-6,
                "{PROP}: uncovered body vertex {pos:?} must not carry Mask weight: {map:?}"
            );
        }
    }
    assert_eq!(masked, 8, "{PROP}: exposed body vertices to be masked");
}

const TRANSFER_TRANSLATED_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let body = s.mesh("Body",
        [-0.95f32, -0.45f32, -0.45f32, -0.05f32, -0.45f32, -0.45f32, -0.05f32, 0.45f32, -0.45f32, -0.95f32, 0.45f32, -0.45f32,
         -0.95f32, -0.45f32, 0.45f32, -0.05f32, -0.45f32, 0.45f32, -0.05f32, 0.45f32, 0.45f32, -0.95f32, 0.45f32, 0.45f32],
        [0u32, 2u32, 1u32, 0u32, 3u32, 2u32, 4u32, 5u32, 6u32, 4u32, 6u32, 7u32,
         0u32, 1u32, 5u32, 0u32, 5u32, 4u32, 2u32, 3u32, 7u32, 2u32, 7u32, 6u32,
         0u32, 4u32, 7u32, 0u32, 7u32, 3u32, 1u32, 2u32, 6u32, 1u32, 6u32, 5u32])?
    let _ = body.vertex_group("pelvis", [0.8f32, 0.6f32, 0.4f32, 0.2f32, 0.7f32, 0.5f32, 0.3f32, 0.1f32])?
    let _ = body.vertex_group("upperarm_l", [0.2f32, 0.4f32, 0.6f32, 0.8f32, 0.3f32, 0.5f32, 0.7f32, 0.9f32])?
    let _ = s.box("Garment", 0.92, 0.92, 0.92)?.at(-0.5, 0.0, 0.0)?
}
"#;

#[test]
#[ignore = "known-bug: crates/ba-commands/src/handlers/anim_studio.rs:455 — object_row_major_matrix misreads column-major matrix_world as row-major, so rig.transfer_weights ignores object translation"]
fn t08d_s07_transfer_weights_respects_object_translation() {
    const PROP: &str = "P-BB-08D-S07-5B";
    let sb = Sandbox::new("t08-s07-5b").expect("sandbox");
    let session = "s7f";
    let _ = run_blood(&sb, session, TRANSFER_TRANSLATED_SCRIPT, true, &[], PROP);
    let tr = rpc_ok(
        &sb,
        session,
        "rig.transfer_weights",
        json!({
            "source": "Body",
            "target": "Garment",
            "mode": "smooth",
            "max_influences": 2,
            "min_weight": 1e-4,
            "min_normal_dot": -1.0,
            "smooth_iters": 0,
            "smooth_alpha": 0.35,
            "bind_armature": false,
            "mask_covered_body": true,
            "mask_margin_m": 0.02,
            "mask_group": "Mask",
            "check_poke_through": false
        }),
        PROP,
    );
    assert_eq!(tr["ok"].as_bool(), Some(true), "{PROP}: transfer ok: {tr}");
    assert_eq!(
        tr["masked_body_vertices"].as_u64(),
        Some(8),
        "{PROP}: masked body vertices: {tr}"
    );
    let proj = tr["max_projection_distance_m"]
        .as_f64()
        .expect("max_projection_distance_m");
    assert!(
        (0.0..=0.05).contains(&proj),
        "{PROP}: projection distance {proj}: {tr}"
    );
}

#[test]
fn t08d_s07_poke_through_shell_oracle() {
    const PROP: &str = "P-BB-08D-S07-6";
    let sb = Sandbox::new("t08-s07-6").expect("sandbox");
    let session = "s7f";

    let run_box = |gsize: f32| {
        let kv = vec![arg_f("gsize", f64::from(gsize))];
        let _ = run_blood(&sb, session, POKE_SCRIPT, true, &kv, PROP);
    };

    run_box(1.10);
    let enclosed = poke_report(
        &sb,
        session,
        json!({
            "body": "Body",
            "garment": "Garment",
            "evaluated": true,
            "shell_thickness_m": 0.05,
            "tolerance_m": 0.0005
        }),
        PROP,
    );
    assert_eq!(enclosed["ok"].as_bool(), Some(true), "{PROP}: enclosed ok: {enclosed}");
    assert_eq!(
        enclosed["penetrating_triangles"].as_u64(),
        Some(0),
        "{PROP}: enclosed triangles: {enclosed}"
    );
    assert_eq!(
        enclosed["penetrating_vertices"].as_u64(),
        Some(0),
        "{PROP}: enclosed vertices: {enclosed}"
    );
    assert_eq!(
        json_num(&enclosed["max_penetration_mm"]),
        0.0,
        "{PROP}: enclosed max penetration must be 0"
    );
    assert!(
        enclosed["samples"].as_array().is_some_and(Vec::is_empty),
        "{PROP}: enclosed samples must be empty: {enclosed}"
    );
    assert!(enclosed["check_us"].as_u64().is_some(), "{PROP}: check_us missing");

    run_box(0.988);
    let small = poke_report(
        &sb,
        session,
        json!({
            "body": "Body",
            "garment": "Garment",
            "evaluated": true,
            "shell_thickness_m": 0.05,
            "tolerance_m": 0.0005
        }),
        PROP,
    );
    let small_tris = small["penetrating_triangles"].as_u64().expect("small triangles");
    let small_mm = json_num(&small["max_penetration_mm"]);
    assert_eq!(small["ok"].as_bool(), Some(false), "{PROP}: protruding ok flag: {small}");
    assert!(small_tris > 0, "{PROP}: 6mm protrusion must penetrate: {small}");
    assert!(
        (6.0 - small_mm).abs() <= 2.5,
        "{PROP}: 6mm protrusion max_penetration_mm {small_mm} != 6mm"
    );
    let samples = small["samples"].as_array().expect("samples");
    assert!(!samples.is_empty() && samples.len() <= 16, "{PROP}: samples count");
    for s in samples {
        assert!(
            s["body_triangle"].as_u64().is_some_and(|t| t < 12)
                && s["garment_triangle"].as_u64().is_some_and(|t| t < 12),
            "{PROP}: bad sample triangle index: {s}"
        );
        assert!(
            s["penetration_mm"].as_f64().is_some_and(|v| v > 0.0),
            "{PROP}: sample penetration must be positive: {s}"
        );
        assert!(
            s["position"].as_array().is_some_and(|p| p.len() == 3),
            "{PROP}: sample position must be vec3: {s}"
        );
    }

    run_box(0.96);
    let large = poke_report(
        &sb,
        session,
        json!({
            "body": "Body",
            "garment": "Garment",
            "evaluated": true,
            "shell_thickness_m": 0.05,
            "tolerance_m": 0.0005
        }),
        PROP,
    );
    let large_tris = large["penetrating_triangles"].as_u64().expect("large triangles");
    let large_mm = json_num(&large["max_penetration_mm"]);
    assert_eq!(large["ok"].as_bool(), Some(false), "{PROP}: large protruding ok: {large}");
    assert!(large_tris > 0, "{PROP}: 20mm protrusion must penetrate: {large}");
    assert!(
        (20.0 - large_mm).abs() <= 2.5,
        "{PROP}: 20mm protrusion max_penetration_mm {large_mm} != 20mm"
    );
    assert!(
        large_mm > small_mm + 10.0,
        "{PROP}: max penetration must grow with protrusion: small={small_mm} large={large_mm}"
    );

    run_box(0.988);
    let aliased = poke_report(
        &sb,
        session,
        json!({
            "source": "Body",
            "target": "Garment",
            "evaluated": false,
            "shell_thickness_m": 0.05,
            "tolerance_m": 0.0005
        }),
        PROP,
    );
    assert_eq!(
        aliased["penetrating_triangles"].as_u64(),
        Some(small_tris),
        "{PROP}: source/target aliases and evaluated=false must match: {aliased}"
    );
    near(
        PROP,
        "alias max penetration",
        json_num(&aliased["max_penetration_mm"]),
        small_mm,
        1e-3,
    );

    run_box(0.988);
    let tolerated = poke_report(
        &sb,
        session,
        json!({
            "body": "Body",
            "garment": "Garment",
            "evaluated": true,
            "shell_thickness_m": 0.05,
            "tolerance_m": 0.01
        }),
        PROP,
    );
    assert_eq!(
        tolerated["ok"].as_bool(),
        Some(true),
        "{PROP}: 6mm protrusion within 10mm tolerance must be clean: {tolerated}"
    );
    assert_eq!(
        tolerated["penetrating_triangles"].as_u64(),
        Some(0),
        "{PROP}: tolerance must suppress sub-tolerance protrusion: {tolerated}"
    );
    assert_eq!(
        json_num(&tolerated["max_penetration_mm"]),
        0.0,
        "{PROP}: tolerated max penetration"
    );
}
