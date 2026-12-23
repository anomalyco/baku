//! glTF 2.0 Skins (Armatures & inverseBindMatrices & JOINTS_n/WEIGHTS_n),
//! Morph Targets (Shape Keys), KHR_materials_variants, and skeletal/morph animations.

use super::failed;
use ba_core::dom::{Handle, Kind, NativeEngine};
use ba_protocol::CommandError;
use glam::{DMat4, DQuat, DVec3, Mat4, Vec3};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Info about one exported glTF skin so animation export can target its joint nodes.
#[derive(Clone, Debug)]
pub struct ExportedSkin {
    pub armature_obj: Handle,
    /// (joint_index_in_skin, gltf_node_index, bone_name, parent_joint_index)
    pub joints: Vec<(usize, usize, String, Option<usize>)>,
}

/// Info about one exported morphed mesh so animation export can target its node weights.
#[derive(Clone, Debug)]
pub struct ExportedMorph {
    pub mesh_data: Handle,
    pub gltf_node: usize,
    pub target_names: Vec<String>,
}

/// Everything `attach()` added to the glTF document, returned for animation export.
#[derive(Default)]
pub struct RigExports {
    pub skins: Vec<ExportedSkin>,
    pub morphs: Vec<ExportedMorph>,
    pub modified: bool,
}

fn z_to_y() -> DMat4 {
    DMat4::from_cols_array(&[
        1., 0., 0., 0., 0., 0., -1., 0., 0., 1., 0., 0., 0., 0., 0., 1.,
    ])
}

fn basis(y_up: bool) -> DMat4 {
    if y_up { z_to_y() } else { DMat4::IDENTITY }
}

fn push_array(root: &mut Value, key: &str, item: Value) -> usize {
    if !root[key].is_array() {
        root[key] = json!([]);
    }
    let list = root[key].as_array_mut().expect("array ensured");
    list.push(item);
    list.len() - 1
}

fn add_extension_used(root: &mut Value, name: &str) {
    if !root["extensionsUsed"].is_array() {
        root["extensionsUsed"] = json!([]);
    }
    let list = root["extensionsUsed"].as_array_mut().expect("array");
    if !list.iter().any(|v| v.as_str() == Some(name)) {
        list.push(json!(name));
    }
}

fn append_bytes(bin: &mut Vec<u8>, bytes: &[u8]) -> usize {
    bin.resize(bin.len().next_multiple_of(4), 0);
    let offset = bin.len();
    bin.extend_from_slice(bytes);
    offset
}

fn append_accessor_f32(
    json: &mut Value,
    bin: &mut Vec<u8>,
    values: &[f32],
    kind: &str,
    width: usize,
    bounds: bool,
    target: Option<u32>,
) -> usize {
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let offset = append_bytes(bin, &raw);
    let mut view = json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": raw.len()
    });
    if let Some(t) = target {
        view["target"] = json!(t);
    }
    let view_idx = push_array(json, "bufferViews", view);
    let count = values.len() / width;
    let mut acc = json!({
        "bufferView": view_idx,
        "componentType": 5126,
        "count": count,
        "type": kind
    });
    if bounds && count > 0 {
        let mut min = vec![f32::INFINITY; width];
        let mut max = vec![f32::NEG_INFINITY; width];
        for chunk in values.chunks_exact(width) {
            for (c, &v) in chunk.iter().enumerate() {
                if v.is_finite() {
                    min[c] = min[c].min(v);
                    max[c] = max[c].max(v);
                }
            }
        }
        acc["min"] = json!(min);
        acc["max"] = json!(max);
    }
    push_array(json, "accessors", acc)
}

fn append_accessor_u16_vec4(
    json: &mut Value,
    bin: &mut Vec<u8>,
    values: &[[u16; 4]],
) -> usize {
    let mut raw = Vec::with_capacity(values.len() * 8);
    for quad in values {
        for &v in quad {
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    let offset = append_bytes(bin, &raw);
    let view_idx = push_array(
        json,
        "bufferViews",
        json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": raw.len(),
            "target": 34962
        }),
    );
    push_array(
        json,
        "accessors",
        json!({
            "bufferView": view_idx,
            "componentType": 5123,
            "count": values.len(),
            "type": "VEC4"
        }),
    )
}

fn read_vec3_accessor(json: &Value, bin: &[u8], acc_idx: usize) -> Option<Vec<[f32; 3]>> {
    let acc = json["accessors"].get(acc_idx)?;
    if acc["componentType"].as_u64()? != 5126 || acc["type"].as_str()? != "VEC3" {
        return None;
    }
    let count = acc["count"].as_u64()? as usize;
    let view_idx = acc["bufferView"].as_u64()? as usize;
    let view = json["bufferViews"].get(view_idx)?;
    let v_off = view["byteOffset"].as_u64().unwrap_or(0) as usize;
    let a_off = acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = view["byteStride"].as_u64().unwrap_or(12) as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = v_off + a_off + i * stride;
        if base + 12 > bin.len() {
            return None;
        }
        let x = f32::from_le_bytes(bin[base..base + 4].try_into().ok()?);
        let y = f32::from_le_bytes(bin[base + 4..base + 8].try_into().ok()?);
        let z = f32::from_le_bytes(bin[base + 8..base + 12].try_into().ok()?);
        out.push([x, y, z]);
    }
    Some(out)
}

fn object_world_matrix(engine: &NativeEngine, object: Handle) -> DMat4 {
    let snapshot = engine.snapshot();
    if let Ok(scene) = ba_core::scene::rebuild(&snapshot) {
        let name = engine
            .value(object)
            .map(|v| v.id_name().to_owned())
            .unwrap_or_default();
        for ent in scene.entities.values() {
            if ent.name != ba_scene_graph::NULL
                && super::scene::resource_name(snapshot.bytes(ent.name)).as_deref() == Some(&name)
            {
                let t = ent.transform.map(f64::from);
                return DMat4::from_cols_array(&[
                    t[0], t[4], t[8], 0., t[1], t[5], t[9], 0., t[2], t[6], t[10], 0., t[3], t[7],
                    t[11], 1.,
                ]);
            }
        }
    }
    // Fallback to authored location/rotation/scale if entity not in BSG1 (e.g. armature).
    let loc = engine
        .get_json(object, "location")
        .ok()
        .and_then(|v| serde_json::from_value::<[f64; 3]>(v).ok())
        .unwrap_or([0.0; 3]);
    let rot = engine
        .get_json(object, "rotation_euler")
        .ok()
        .and_then(|v| serde_json::from_value::<[f64; 3]>(v).ok())
        .unwrap_or([0.0; 3]);
    let scl = engine
        .get_json(object, "scale")
        .ok()
        .and_then(|v| serde_json::from_value::<[f64; 3]>(v).ok())
        .unwrap_or([1.0; 3]);
    let q = DQuat::from_euler(glam::EulerRot::ZYX, rot[2], rot[1], rot[0]);
    DMat4::from_scale_rotation_translation(DVec3::from_array(scl), q, DVec3::from_array(loc))
}

fn bone_rest_matrix_armature_space(head: [f32; 3], tail: [f32; 3]) -> DMat4 {
    let h = DVec3::from_array(head.map(f64::from));
    let t = DVec3::from_array(tail.map(f64::from));
    let y = (t - h).normalize_or_zero();
    let y = if y.length_squared() < 1e-10 {
        DVec3::Y
    } else {
        y
    };
    let ref_axis = if y.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    let x = y.cross(ref_axis).normalize_or_zero();
    let z = x.cross(y).normalize_or_zero();
    DMat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), h.extend(1.0))
}

fn decompose_trs(m: DMat4) -> ([f64; 3], [f64; 4], [f64; 3]) {
    let (scale, rot, trans) = m.to_scale_rotation_translation();
    let rot = if rot.is_finite() {
        rot.normalize()
    } else {
        DQuat::IDENTITY
    };
    let trans = if trans.is_finite() { trans } else { DVec3::ZERO };
    let scale = if scale.is_finite() { scale } else { DVec3::ONE };
    (trans.to_array(), rot.to_array(), scale.to_array())
}

pub type ShapeKeyBlock = (String, Vec<[f32; 3]>, f32);
pub type ShapeKeysData = (Vec<[f32; 3]>, Vec<ShapeKeyBlock>);

/// Read all KeyBlocks of a mesh datablock: returns `(basis_points, Vec<(name, points, curval)>)`.
pub fn read_shape_keys(
    engine: &NativeEngine,
    mesh_data: Handle,
) -> Option<ShapeKeysData> {
    let data_rec = engine.value(mesh_data).ok()?;
    let key_old = data_rec.ptr("key");
    if key_old == 0 {
        return None;
    }
    let key_rec = data_rec.follow("key")?;
    let endian = engine.document().header().endian;
    let mut blocks = Vec::new();
    for block in key_rec.list("block") {
        let name = block.string("name").to_owned();
        let curval = block.float("curval");
        let count = usize::try_from(block.int("totelem").max(0)).unwrap_or(0);
        let Some(bytes) = block.data("data") else {
            continue;
        };
        let mut pts = Vec::with_capacity(count);
        for chunk in bytes.as_chunks::<12>().0.iter().take(count) {
            let rd = |b: [u8; 4]| match endian {
                ba_blend::Endian::Little => f32::from_le_bytes(b),
                ba_blend::Endian::Big => f32::from_be_bytes(b),
            };
            let x = rd([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let y = rd([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let z = rd([chunk[8], chunk[9], chunk[10], chunk[11]]);
            pts.push([x, y, z]);
        }
        if pts.len() == count {
            blocks.push((name, pts, curval));
        }
    }
    if blocks.len() < 2 {
        return None;
    }
    let (_, basis, _) = blocks.remove(0);
    Some((basis, blocks))
}

/// Map each glTF primitive vertex (in glTF world space) back to its authored Blender mesh vertex index.
fn map_prim_to_authored(
    prim_positions: &[[f32; 3]],
    authored_world_gltf: &[[f32; 3]],
) -> Vec<usize> {
    // Exact bit-pattern lookup first (fast O(1) for unposed vertices), nearest fallback if posed/deformed.
    let mut exact: HashMap<[u32; 3], usize> = HashMap::with_capacity(authored_world_gltf.len());
    for (i, p) in authored_world_gltf.iter().enumerate() {
        let key = p.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
        exact.entry(key).or_insert(i);
    }
    prim_positions
        .iter()
        .map(|p| {
            let key = p.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
            if let Some(&idx) = exact.get(&key) {
                return idx;
            }
            let pv = Vec3::from_array(*p);
            let mut best = 0usize;
            let mut best_d2 = f32::INFINITY;
            for (i, ap) in authored_world_gltf.iter().enumerate() {
                let d2 = pv.distance_squared(Vec3::from_array(*ap));
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = i;
                }
            }
            best
        })
        .collect()
}

/// Attach skins (armatures + inverseBindMatrices + JOINTS_n/WEIGHTS_n), morph targets (shape keys),
/// and KHR_materials_variants to a staged glTF document (`json`, `bin`).
pub fn attach(
    engine: &NativeEngine,
    json: &mut Value,
    bin: &mut Vec<u8>,
    y_up: bool,
) -> Result<RigExports, CommandError> {
    let mut out = RigExports::default();
    let to_gltf = basis(y_up);
    let node_count = json["nodes"].as_array().map_or(0, Vec::len);
    type JointMeta = (usize, usize, String, Option<usize>);
    type BoneMeta = (Handle, String, [f32; 3], [f32; 3], Option<Handle>);
    // Deduplicate exported skins per Armature object handle.
    let mut exported_skins_by_arm: HashMap<u64, (usize, Vec<JointMeta>)> = HashMap::new();
    // Track global KHR_materials_variants names -> variant index.
    let mut variant_names: Vec<String> = Vec::new();
    let mat_index_by_name: HashMap<String, usize> = json["materials"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .filter_map(|(i, m)| m["name"].as_str().map(|n| (n.to_owned(), i)))
        .collect();

    for node_idx in 0..node_count {
        let Some(mesh_idx) = json["nodes"][node_idx]["mesh"].as_u64().map(|m| m as usize) else {
            continue;
        };
        let Some(obj_name) = json["nodes"][node_idx]["name"].as_str().map(str::to_owned) else {
            continue;
        };
        let Ok(obj) = engine.find(Kind::Object, &obj_name) else {
            continue;
        };
        let Ok(Some(mesh_data)) = engine.ptr(obj, "data") else {
            continue;
        };
        let Ok(authored) = engine.mesh_read(obj) else {
            continue;
        };
        let obj_world = object_world_matrix(engine, obj);
        let obj_world_gltf = to_gltf * obj_world;
        let authored_world_gltf: Vec<[f32; 3]> = authored
            .positions
            .iter()
            .map(|p| {
                obj_world_gltf
                    .transform_point3(DVec3::from_array(p.map(f64::from)))
                    .as_vec3()
                    .to_array()
            })
            .collect();

        // --- 1. Armature / Skin export ---
        let arm_obj = engine.modifiers(obj).ok().and_then(|mods| {
            mods.into_iter().find_map(|m| {
                if engine.modifier_kind(m).ok()? == "ARMATURE" {
                    engine.ptr(m, "object").ok().flatten()
                } else {
                    None
                }
            })
        });
        if let Some(arm_obj) = arm_obj
            && let Ok(Some(arm_data)) = engine.ptr(arm_obj, "data")
            && let Ok(bones) = engine.bones(arm_data)
            && !bones.is_empty()
        {
            let arm_old = arm_obj.old();
            let (skin_idx, joint_info) = if let Some(existing) = exported_skins_by_arm.get(&arm_old)
            {
                existing.clone()
            } else {
                // Build ordered bone list (parents before children)
                let mut bone_handles = Vec::new();
                let mut bone_meta: Vec<BoneMeta> = Vec::new();
                for b in bones {
                    if let Ok((head, tail, _, _, _, parent)) = engine.edit_bone_info(b) {
                        let bname = engine
                            .value(b)
                            .map(|v| v.string("name").to_owned())
                            .unwrap_or_else(|_| "Bone".into());
                        bone_handles.push(b);
                        bone_meta.push((b, bname, head, tail, parent));
                    }
                }
                let index_of = |h: Handle| bone_handles.iter().position(|&x| x.old() == h.old());
                let arm_world = object_world_matrix(engine, arm_obj);
                let arm_world_gltf = to_gltf * arm_world;

                let mut world_mats_gltf = Vec::with_capacity(bone_meta.len());
                let mut parent_indices = Vec::with_capacity(bone_meta.len());
                for (_, _, head, tail, parent) in &bone_meta {
                    let rest_arm = bone_rest_matrix_armature_space(*head, *tail);
                    world_mats_gltf.push(arm_world_gltf * rest_arm);
                    parent_indices.push(parent.and_then(index_of));
                }

                // Allocate a glTF node for each joint
                let mut joint_node_indices = Vec::with_capacity(bone_meta.len());
                for (ji, (_, bname, _, _, _)) in bone_meta.iter().enumerate() {
                    let parent_world = parent_indices[ji]
                        .map_or(DMat4::IDENTITY, |pi| world_mats_gltf[pi]);
                    let local = parent_world.inverse() * world_mats_gltf[ji];
                    let (t, r, s) = decompose_trs(local);
                    let mut jnode = json!({"name": bname});
                    if t.iter().any(|&v| v.abs() > 1e-7) {
                        jnode["translation"] = json!(t);
                    }
                    if (r[0].abs() > 1e-7)
                        || (r[1].abs() > 1e-7)
                        || (r[2].abs() > 1e-7)
                        || (r[3] - 1.0).abs() > 1e-7
                    {
                        jnode["rotation"] = json!(r);
                    }
                    if s.iter().any(|&v| (v - 1.0).abs() > 1e-7) {
                        jnode["scale"] = json!(s);
                    }
                    let g_idx = push_array(json, "nodes", jnode);
                    joint_node_indices.push(g_idx);
                }
                // Wire parent->children & add root joints to scenes[0].nodes
                let mut root_joints = Vec::new();
                for (ji, &p_opt) in parent_indices.iter().enumerate() {
                    let child_g = joint_node_indices[ji];
                    if let Some(pi) = p_opt {
                        let parent_g = joint_node_indices[pi];
                        if !json["nodes"][parent_g]["children"].is_array() {
                            json["nodes"][parent_g]["children"] = json!([]);
                        }
                        json["nodes"][parent_g]["children"]
                            .as_array_mut()
                            .unwrap()
                            .push(json!(child_g));
                    } else {
                        root_joints.push(child_g);
                        if !json["scenes"][0]["nodes"].is_array() {
                            json["scenes"][0]["nodes"] = json!([]);
                        }
                        json["scenes"][0]["nodes"]
                            .as_array_mut()
                            .unwrap()
                            .push(json!(child_g));
                    }
                }
                // Compute inverseBindMatrices: joint_world_gltf.inverse() (mesh vertices are in glTF world space!)
                let mut ibm_floats = Vec::with_capacity(bone_meta.len() * 16);
                for wm in &world_mats_gltf {
                    let inv = wm.inverse();
                    for v in inv.to_cols_array() {
                        ibm_floats.push(v as f32);
                    }
                }
                let ibm_acc = append_accessor_f32(json, bin, &ibm_floats, "MAT4", 16, false, None);
                let arm_name = engine
                    .value(arm_obj)
                    .map(|v| v.id_name().to_owned())
                    .unwrap_or_else(|_| "Armature".into());
                let mut skin_obj = json!({
                    "name": arm_name,
                    "joints": joint_node_indices,
                    "inverseBindMatrices": ibm_acc,
                });
                if let Some(&first_root) = root_joints.first() {
                    skin_obj["skeleton"] = json!(first_root);
                }
                let skin_idx = push_array(json, "skins", skin_obj);
                let joint_info: Vec<(usize, usize, String, Option<usize>)> = bone_meta
                    .iter()
                    .enumerate()
                    .map(|(ji, (_, bname, _, _, _))| {
                        (ji, joint_node_indices[ji], bname.clone(), parent_indices[ji])
                    })
                    .collect();
                out.skins.push(ExportedSkin {
                    armature_obj: arm_obj,
                    joints: joint_info.clone(),
                });
                exported_skins_by_arm.insert(arm_old, (skin_idx, joint_info.clone()));
                (skin_idx, joint_info)
            };

            // Read vertex group weights per authored vertex matching joint names
            let bone_name_to_joint: HashMap<&str, u16> = joint_info
                .iter()
                .map(|(ji, _, bname, _)| (bname.as_str(), *ji as u16))
                .collect();
            let mut per_vert_weights: Vec<Vec<(u16, f32)>> = vec![Vec::new(); authored.positions.len()];
            if let Ok(vg_names) = engine.mesh_vertex_group_names(obj) {
                for vg in vg_names {
                    let Some(&joint_id) = bone_name_to_joint.get(vg.as_str()) else {
                        continue;
                    };
                    if let Ok(weights) = engine.mesh_vertex_group_weights(obj, &vg) {
                        for (v_idx, w) in weights.into_iter().enumerate() {
                            if v_idx < per_vert_weights.len() && w.is_finite() && w > 0.0 {
                                per_vert_weights[v_idx].push((joint_id, w));
                            }
                        }
                    }
                }
            }
            // Sort descending by weight and normalize per vertex
            let mut max_influences = 0usize;
            for list in &mut per_vert_weights {
                list.sort_by(|a, b| b.1.total_cmp(&a.1));
                let sum: f32 = list.iter().map(|(_, w)| *w).sum();
                if sum > 0.0 {
                    for (_, w) in list.iter_mut() {
                        *w /= sum;
                    }
                }
                max_influences = max_influences.max(list.len());
            }
            let num_sets = max_influences.div_ceil(4).max(1);
            // Attach JOINTS_n and WEIGHTS_n to every primitive of this mesh (and restore rest positions!)
            let prim_count = json["meshes"][mesh_idx]["primitives"]
                .as_array()
                .map_or(0, Vec::len);
            for p_idx in 0..prim_count {
                let Some(pos_acc) = json["meshes"][mesh_idx]["primitives"][p_idx]["attributes"]
                    ["POSITION"]
                    .as_u64()
                    .map(|i| i as usize)
                else {
                    continue;
                };
                let Some(prim_pos) = read_vec3_accessor(json, bin, pos_acc) else {
                    continue;
                };
                let vmap = map_prim_to_authored(&prim_pos, &authored_world_gltf);
                // Write rest-pose positions into a fresh POSITION accessor so the skin binds cleanly
                let rest_pos_flat: Vec<f32> = vmap
                    .iter()
                    .flat_map(|&av| authored_world_gltf[av])
                    .collect();
                let new_pos_acc =
                    append_accessor_f32(json, bin, &rest_pos_flat, "VEC3", 3, true, Some(34962));
                json["meshes"][mesh_idx]["primitives"][p_idx]["attributes"]["POSITION"] =
                    json!(new_pos_acc);

                for set in 0..num_sets {
                    let mut j_quads = Vec::with_capacity(vmap.len());
                    let mut w_floats = Vec::with_capacity(vmap.len() * 4);
                    for &av in &vmap {
                        let list = &per_vert_weights[av];
                        let mut jq = [0u16; 4];
                        let mut wq = [0.0f32; 4];
                        for lane in 0..4 {
                            if let Some(&(jid, w)) = list.get(set * 4 + lane) {
                                jq[lane] = jid;
                                wq[lane] = w;
                            }
                        }
                        if set == 0 && wq.iter().all(|&w| w == 0.0) {
                            wq[0] = 1.0;
                        }
                        j_quads.push(jq);
                        w_floats.extend_from_slice(&wq);
                    }
                    let j_acc = append_accessor_u16_vec4(json, bin, &j_quads);
                    let w_acc =
                        append_accessor_f32(json, bin, &w_floats, "VEC4", 4, false, Some(34962));
                    json["meshes"][mesh_idx]["primitives"][p_idx]["attributes"]
                        [format!("JOINTS_{set}")] = json!(j_acc);
                    json["meshes"][mesh_idx]["primitives"][p_idx]["attributes"]
                        [format!("WEIGHTS_{set}")] = json!(w_acc);
                }
            }
            json["nodes"][node_idx]["skin"] = json!(skin_idx);
            out.modified = true;
        }

        // --- 2. Morph Targets (Shape Keys) export ---
        if let Some((basis_pts, keys)) = read_shape_keys(engine, mesh_data)
            && basis_pts.len() == authored.positions.len()
        {
            let prim_count = json["meshes"][mesh_idx]["primitives"]
                .as_array()
                .map_or(0, Vec::len);
            let mut weights = Vec::with_capacity(keys.len());
            let mut names = Vec::with_capacity(keys.len());
            for (kname, _, curval) in &keys {
                names.push(kname.clone());
                weights.push(*curval);
            }
            for p_idx in 0..prim_count {
                let Some(pos_acc) = json["meshes"][mesh_idx]["primitives"][p_idx]["attributes"]
                    ["POSITION"]
                    .as_u64()
                    .map(|i| i as usize)
                else {
                    continue;
                };
                let Some(prim_pos) = read_vec3_accessor(json, bin, pos_acc) else {
                    continue;
                };
                let vmap = map_prim_to_authored(&prim_pos, &authored_world_gltf);
                // Restore Basis rest positions so morph deltas are relative to Basis!
                let basis_world_gltf: Vec<[f32; 3]> = basis_pts
                    .iter()
                    .map(|p| {
                        obj_world_gltf
                            .transform_point3(DVec3::from_array(p.map(f64::from)))
                            .as_vec3()
                            .to_array()
                    })
                    .collect();
                let basis_flat: Vec<f32> =
                    vmap.iter().flat_map(|&av| basis_world_gltf[av]).collect();
                let new_pos_acc =
                    append_accessor_f32(json, bin, &basis_flat, "VEC3", 3, true, Some(34962));
                json["meshes"][mesh_idx]["primitives"][p_idx]["attributes"]["POSITION"] =
                    json!(new_pos_acc);

                let mut targets = Vec::with_capacity(keys.len());
                for (_, kpts, _) in &keys {
                    let mut deltas = Vec::with_capacity(vmap.len() * 3);
                    for &av in &vmap {
                        let b = basis_pts[av];
                        let k = kpts.get(av).copied().unwrap_or(b);
                        let d_local = DVec3::new(
                            f64::from(k[0] - b[0]),
                            f64::from(k[1] - b[1]),
                            f64::from(k[2] - b[2]),
                        );
                        let d_gltf = obj_world_gltf.transform_vector3(d_local).as_vec3();
                        deltas.extend_from_slice(&d_gltf.to_array());
                    }
                    let d_acc =
                        append_accessor_f32(json, bin, &deltas, "VEC3", 3, true, Some(34962));
                    targets.push(json!({"POSITION": d_acc}));
                }
                json["meshes"][mesh_idx]["primitives"][p_idx]["targets"] = Value::Array(targets);
            }
            json["meshes"][mesh_idx]["weights"] = json!(weights);
            if !json["meshes"][mesh_idx]["extras"].is_object() {
                json["meshes"][mesh_idx]["extras"] = json!({});
            }
            json["meshes"][mesh_idx]["extras"]["targetNames"] = json!(names);
            out.morphs.push(ExportedMorph {
                mesh_data,
                gltf_node: node_idx,
                target_names: names,
            });
            out.modified = true;
        }

        // --- 3. KHR_materials_variants export ---
        if let Ok(Value::Object(vmap)) = engine.idprop_get(mesh_data, "gltf2_variants")
            && !vmap.is_empty()
        {
            let prim_count = json["meshes"][mesh_idx]["primitives"]
                .as_array()
                .map_or(0, Vec::len);
            let mut prim_mappings: Vec<BTreeMap<usize, Vec<usize>>> = vec![BTreeMap::new(); prim_count];
            let mut any_mapping = false;
            for (vname, val) in vmap {
                let vi = match variant_names.iter().position(|n| n == &vname) {
                    Some(i) => i,
                    None => {
                        variant_names.push(vname.clone());
                        variant_names.len() - 1
                    }
                };
                if let Some(arr) = val.as_array() {
                    for (slot_idx, item) in arr.iter().enumerate().take(prim_count) {
                        if let Some(mname) = item.as_str()
                            && let Some(&mat_idx) = mat_index_by_name.get(mname)
                        {
                            prim_mappings[slot_idx].entry(mat_idx).or_default().push(vi);
                            any_mapping = true;
                        }
                    }
                }
            }
            if any_mapping {
                for (p_idx, m_map) in prim_mappings.into_iter().enumerate() {
                    if m_map.is_empty() {
                        continue;
                    }
                    let mappings: Vec<Value> = m_map
                        .into_iter()
                        .map(|(mat_idx, variants)| {
                            json!({"material": mat_idx, "variants": variants})
                        })
                        .collect();
                    if !json["meshes"][mesh_idx]["primitives"][p_idx]["extensions"].is_object() {
                        json["meshes"][mesh_idx]["primitives"][p_idx]["extensions"] = json!({});
                    }
                    json["meshes"][mesh_idx]["primitives"][p_idx]["extensions"]
                        ["KHR_materials_variants"] = json!({"mappings": mappings});
                }
                out.modified = true;
            }
        }
    }

    if !variant_names.is_empty() {
        let variants_json: Vec<Value> = variant_names
            .iter()
            .map(|n| json!({"name": n}))
            .collect();
        if !json["extensions"].is_object() {
            json["extensions"] = json!({});
        }
        json["extensions"]["KHR_materials_variants"] = json!({"variants": variants_json});
        add_extension_used(json, "KHR_materials_variants");
    }

    if out.modified {
        bin.resize(bin.len().next_multiple_of(4), 0);
        if !json["buffers"].is_array() {
            json["buffers"] = json!([{}]);
        }
        json["buffers"][0]["byteLength"] = json!(bin.len());
    }
    Ok(out)
}

/// Sample skeletal bone poses and shape key weights over `first..=last` and append
/// joint TRS + morph `weights` channels to `json["animations"]`.
pub fn append_rig_animations(
    engine: &mut NativeEngine,
    json: &mut Value,
    bin: &mut Vec<u8>,
    rig: &RigExports,
    (first, last): (i64, i64),
    y_up: bool,
) -> Result<bool, CommandError> {
    if rig.skins.is_empty() && rig.morphs.is_empty() {
        return Ok(false);
    }
    let dom = |e: ba_core::dom::ShimError| failed(format!("glTF rig animation failed: {}", e.message));
    let scene = engine.active_scene().map_err(dom)?;
    let fps = engine
        .get_json(scene, "render.fps")
        .ok()
        .and_then(|v| v.as_f64())
        .unwrap_or(24.0)
        / engine
            .get_json(scene, "render.fps_base")
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
    let to_gltf = basis(y_up);
    let frame_count = (last - first + 1).max(0) as usize;
    if frame_count == 0 {
        return Ok(false);
    }

    // Sample evaluated bone poses and shape key values across frames!
    let checkpoint = engine.checkpoint();
    let mut bone_samples: Vec<Vec<HashMap<String, DMat4>>> =
        vec![Vec::with_capacity(frame_count); rig.skins.len()];
    let mut morph_samples: Vec<Vec<Vec<f32>>> =
        vec![Vec::with_capacity(frame_count); rig.morphs.len()];

    let sampled: Result<(), CommandError> = (first..=last).try_for_each(|f| {
        let fi = i32::try_from(f).map_err(|_| failed("frame out of range"))?;
        engine.frame_set(fi).map_err(dom)?;
        for (si, skin) in rig.skins.iter().enumerate() {
            let mut map = HashMap::new();
            if let Ok(pose) = engine.evaluated_bone_matrices(skin.armature_obj) {
                let arm_world = pose.world.as_dmat4();
                for eb in pose.bones {
                    map.insert(eb.name, to_gltf * arm_world * eb.matrix.as_dmat4());
                }
            }
            bone_samples[si].push(map);
        }
        for (mi, morph) in rig.morphs.iter().enumerate() {
            let weights = sample_morph_weights_at(engine, morph.mesh_data, &morph.target_names, f as f64);
            morph_samples[mi].push(weights);
        }
        Ok(())
    });
    engine.restore(&checkpoint).map_err(dom)?;
    sampled?;

    let origin = first.min(0);
    let times: Vec<f32> = (first..=last)
        .map(|f| ((f - origin) as f64 / fps) as f32)
        .collect();
    let mut times_acc: Option<usize> = None;
    let mut get_times_acc = |json: &mut Value, bin: &mut Vec<u8>| -> usize {
        *times_acc
            .get_or_insert_with(|| append_accessor_f32(json, bin, &times, "SCALAR", 1, true, None))
    };

    let mut new_channels: Vec<Value> = Vec::new();
    let mut new_samplers: Vec<Value> = Vec::new();

    // Ensure animation[0] exists if we add channels
    let existing_samplers = json["animations"][0]["samplers"]
        .as_array()
        .map_or(0, Vec::len);

    // 1. Skeletal bone TRS channels
    for (si, skin) in rig.skins.iter().enumerate() {
        let frames = &bone_samples[si];
        if frames.is_empty() {
            continue;
        }
        let name_of_joint: HashMap<usize, &str> = skin
            .joints
            .iter()
            .map(|(ji, _, bname, _)| (*ji, bname.as_str()))
            .collect();
        for &(ji, gltf_node, ref bname, parent_ji) in &skin.joints {
            let mut trans = Vec::with_capacity(frames.len() * 3);
            let mut rots = Vec::with_capacity(frames.len() * 4);
            let mut scls = Vec::with_capacity(frames.len() * 3);
            let mut prev_q = DQuat::IDENTITY;
            let mut first_trs = None;
            let mut moved_t = false;
            let mut moved_r = false;
            let mut moved_s = false;
            for frame_map in frames {
                let Some(&bone_w) = frame_map.get(bname) else {
                    continue;
                };
                let parent_w = parent_ji
                    .and_then(|pi| name_of_joint.get(&pi).and_then(|pn| frame_map.get(*pn)))
                    .copied()
                    .unwrap_or(DMat4::IDENTITY);
                let local = parent_w.inverse() * bone_w;
                let (t, mut r, s) = decompose_trs(local);
                let mut q = DQuat::from_array(r);
                if first_trs.is_some() && q.dot(prev_q) < 0.0 {
                    q = -q;
                    r = q.to_array();
                }
                prev_q = q;
                if let Some((ft, fq, fs)) = first_trs {
                    if t.iter().zip(ft).any(|(a, b): (&f64, f64)| (a - b).abs() > 1e-5) {
                        moved_t = true;
                    }
                    if q.dot(fq).abs() < 1.0 - 1e-7 {
                        moved_r = true;
                    }
                    if s.iter().zip(fs).any(|(a, b): (&f64, f64)| (a - b).abs() > 1e-5) {
                        moved_s = true;
                    }
                } else {
                    first_trs = Some((t, q, s));
                }
                trans.extend(t.map(|v| v as f32));
                rots.extend(r.map(|v| v as f32));
                scls.extend(s.map(|v| v as f32));
            }
            if trans.len() != frames.len() * 3 {
                continue;
            }
            let _ = ji;
            for (path, kind, width, moved, vals) in [
                ("translation", "VEC3", 3, moved_t, trans),
                ("rotation", "VEC4", 4, moved_r, rots),
                ("scale", "VEC3", 3, moved_s, scls),
            ] {
                if !moved {
                    continue;
                }
                let in_acc = get_times_acc(json, bin);
                let out_acc = append_accessor_f32(json, bin, &vals, kind, width, false, None);
                let sampler_id = existing_samplers + new_samplers.len();
                new_samplers.push(json!({
                    "input": in_acc,
                    "output": out_acc,
                    "interpolation": "LINEAR"
                }));
                new_channels.push(json!({
                    "sampler": sampler_id,
                    "target": {"node": gltf_node, "path": path}
                }));
            }
        }
    }

    // 2. Morph target weight channels
    for (mi, morph) in rig.morphs.iter().enumerate() {
        let frames = &morph_samples[mi];
        let k = morph.target_names.len();
        if frames.is_empty() || k == 0 {
            continue;
        }
        let first_w = &frames[0];
        let changed = frames.iter().skip(1).any(|w| {
            w.iter()
                .zip(first_w)
                .any(|(a, b)| (a - b).abs() > 1e-5)
        });
        if !changed {
            continue;
        }
        let flat: Vec<f32> = frames.iter().flatten().copied().collect();
        let in_acc = get_times_acc(json, bin);
        let out_acc = append_accessor_f32(json, bin, &flat, "SCALAR", 1, false, None);
        let sampler_id = existing_samplers + new_samplers.len();
        new_samplers.push(json!({
            "input": in_acc,
            "output": out_acc,
            "interpolation": "LINEAR"
        }));
        new_channels.push(json!({
            "sampler": sampler_id,
            "target": {"node": morph.gltf_node, "path": "weights"}
        }));
    }

    if new_channels.is_empty() {
        return Ok(false);
    }

    if !json["animations"].is_array() || json["animations"].as_array().unwrap().is_empty() {
        json["animations"] = json!([{"name": "Animation", "channels": [], "samplers": []}]);
    }
    json["animations"][0]["channels"]
        .as_array_mut()
        .unwrap()
        .extend(new_channels);
    json["animations"][0]["samplers"]
        .as_array_mut()
        .unwrap()
        .extend(new_samplers);
    bin.resize(bin.len().next_multiple_of(4), 0);
    if !json["buffers"].is_array() {
        json["buffers"] = json!([{}]);
    }
    json["buffers"][0]["byteLength"] = json!(bin.len());
    Ok(true)
}

/// Evaluate shape key weights at frame `frame` (reading evaluated KeyBlock `curval` and
/// Key datablock FCurves if present).
pub fn sample_morph_weights_at(
    engine: &NativeEngine,
    mesh_data: Handle,
    target_names: &[String],
    frame: f64,
) -> Vec<f32> {
    let mut out = vec![0.0f32; target_names.len()];
    let Ok(data_rec) = engine.value(mesh_data) else {
        return out;
    };
    let Some(key_rec) = data_rec.follow("key") else {
        return out;
    };
    // Read base curval from each KeyBlock
    let mut by_name: HashMap<String, f32> = HashMap::new();
    for block in key_rec.list("block") {
        by_name.insert(block.string("name").to_owned(), block.float("curval"));
    }
    for (i, tname) in target_names.iter().enumerate() {
        if let Some(&v) = by_name.get(tname) {
            out[i] = v;
        }
    }
    // Also evaluate any Key FCurves on `key_blocks["<name>"].value` at `frame`!
    let key_old = data_rec.ptr("key");
    if key_old != 0
        && let Ok(Some(key_h)) = engine.ptr(mesh_data, "key")
        && let Ok(Some((action, _))) = engine.bound_action(key_h)
        && let Ok(act_rec) = engine.value(action)
        && let Some(parsed) = ba_blend::rig::action(act_rec)
    {
        for fcu in parsed
            .layers
            .iter()
            .flat_map(|l| l.strips.iter())
            .flat_map(|s| s.channelbags.iter())
            .flat_map(|b| b.fcurves.iter())
            .chain(parsed.fcurves.iter())
        {
            let Some(rest) = fcu.rna_path.strip_prefix("key_blocks[\"") else {
                continue;
            };
            let Some(tname) = rest.strip_suffix("\"].value") else {
                continue;
            };
            let Some(ti) = target_names.iter().position(|n| n == tname) else {
                continue;
            };
            if let Some(val) = eval_keyframes_linear(&fcu.keyframes, frame as f32) {
                out[ti] = val;
            }
        }
    }
    let _ = BTreeSet::<usize>::new();
    out
}

fn eval_keyframes_linear(keys: &[ba_blend::rig::Keyframe], frame: f32) -> Option<f32> {
    if keys.is_empty() {
        return None;
    }
    if frame <= keys[0].co[0] {
        return Some(keys[0].co[1]);
    }
    if frame >= keys[keys.len() - 1].co[0] {
        return Some(keys[keys.len() - 1].co[1]);
    }
    let idx = keys
        .partition_point(|k| k.co[0] <= frame)
        .clamp(1, keys.len() - 1);
    let (t0, v0) = (keys[idx - 1].co[0], keys[idx - 1].co[1]);
    let (t1, v1) = (keys[idx].co[0], keys[idx].co[1]);
    let s = if t1 > t0 { (frame - t0) / (t1 - t0) } else { 0.0 };
    Some(v0 + (v1 - v0) * s)
}

/// Suppress dead_code warning if helpers are used by other modules.
#[allow(dead_code)]
fn _keep_types(_: BTreeMap<usize, usize>, _: Map<String, Value>, _: Mat4) {}