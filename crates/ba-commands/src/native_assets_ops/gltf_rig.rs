//! glTF 2.0 Skins (Armatures & inverseBindMatrices & JOINTS_n/WEIGHTS_n),
//! Morph Targets (Shape Keys), KHR_materials_variants, and skeletal/morph animations.

use super::{animation::KdTree3, failed};
use ba_core::dom::{Handle, Kind, NativeEngine};
use ba_protocol::CommandError;
use glam::{DMat4, DQuat, DVec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

/// Info about one exported glTF skin so animation export can target its joint nodes.
#[derive(Clone, Debug)]
pub struct ExportedSkin {
    pub armature_obj: Handle,
    pub armature_name: String,
    /// (joint_index_in_skin, gltf_node_index, bone_name, parent_joint_index)
    pub joints: Vec<(usize, usize, String, Option<usize>)>,
    /// Rest-pose local transform (relative to the parent joint) per joint index.
    pub rest_local: Vec<DMat4>,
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
    bin.resize(bin.len().next_multiple_of(4), 0);
    let offset = bin.len();
    bin.reserve(values.len() * 4);
    for &v in values {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    let byte_length = values.len() * 4;
    let mut view = json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": byte_length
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

fn append_accessor_u16_vec4(json: &mut Value, bin: &mut Vec<u8>, values: &[[u16; 4]]) -> usize {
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

fn object_world_matrix(
    engine: &NativeEngine,
    object: Handle,
    world: &HashMap<String, DMat4>,
) -> DMat4 {
    let name = engine
        .value(object)
        .map(|v| v.id_name().to_owned())
        .unwrap_or_default();
    if let Some(&matrix) = world.get(&name) {
        return matrix;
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
    let trans = if trans.is_finite() {
        trans
    } else {
        DVec3::ZERO
    };
    let scale = if scale.is_finite() { scale } else { DVec3::ONE };
    (trans.to_array(), rot.to_array(), scale.to_array())
}

pub type ShapeKeyBlock = (String, Vec<[f32; 3]>, f32);
pub type ShapeKeysData = (Vec<[f32; 3]>, Vec<ShapeKeyBlock>);

/// Read all KeyBlocks of a mesh datablock: returns `(basis_points, Vec<(name, points, curval)>)`.
pub fn read_shape_keys(engine: &NativeEngine, mesh_data: Handle) -> Option<ShapeKeysData> {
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

fn bit_key(p: [f32; 3]) -> [u32; 3] {
    p.map(|v| if v == 0.0 { 0 } else { v.to_bits() })
}

fn exact_positions(points: &[[f32; 3]]) -> HashMap<[u32; 3], usize> {
    let mut exact = HashMap::with_capacity(points.len());
    for (index, point) in points.iter().enumerate() {
        exact.entry(bit_key(*point)).or_insert(index);
    }
    exact
}

fn affine_gltf(affine: ba_scene_graph::Affine, to_gltf: DMat4) -> DMat4 {
    let t = affine.map(f64::from);
    let matrix = DMat4::from_cols_array(&[
        t[0], t[4], t[8], 0., t[1], t[5], t[9], 0., t[2], t[6], t[10], 0., t[3], t[7], t[11], 1.,
    ]);
    to_gltf * matrix
}

/// One per-mesh lookup mapping glTF primitive vertices back to authored Blender vertices.
struct MeshVertexLookup {
    authored: Vec<[f32; 3]>,
    authored_exact: HashMap<[u32; 3], usize>,
    authored_tree: KdTree3,
    evaluated: Option<(HashMap<[u32; 3], usize>, KdTree3)>,
    counts_match: bool,
}

impl MeshVertexLookup {
    fn new(authored: Vec<[f32; 3]>, evaluated: Option<Vec<[f32; 3]>>) -> Self {
        let counts_match = evaluated
            .as_ref()
            .is_some_and(|positions| positions.len() == authored.len());
        let evaluated = evaluated.map(|positions| {
            let exact = exact_positions(&positions);
            let tree = KdTree3::new(&positions);
            (exact, tree)
        });
        let authored_exact = exact_positions(&authored);
        let authored_tree = KdTree3::new(&authored);
        Self {
            authored,
            authored_exact,
            authored_tree,
            evaluated,
            counts_match,
        }
    }

    fn map(&self, prim_positions: &[[f32; 3]]) -> Vec<usize> {
        if self.authored.is_empty() {
            return Vec::new();
        }
        let last = self.authored.len() - 1;
        prim_positions
            .iter()
            .map(|&point| {
                let key = bit_key(point);
                if let Some((exact, tree)) = &self.evaluated {
                    let found = exact.get(&key).copied().or_else(|| tree.nearest(point));
                    if self.counts_match
                        && let Some(index) = found
                    {
                        return index.min(last);
                    }
                }
                if let Some(&index) = self.authored_exact.get(&key) {
                    return index;
                }
                self.authored_tree.nearest(point).unwrap_or(0)
            })
            .collect()
    }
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
    let world_matrices = super::animation::named_world_matrices(engine)?;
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
        let obj_world = object_world_matrix(engine, obj, &world_matrices);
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
        let evaluated = engine.evaluated_mesh_named(&obj_name).map_err(|e| {
            failed(format!(
                "glTF export failed to read evaluated mesh '{obj_name}': {}",
                e.message
            ))
        })?;
        let matrix = affine_gltf(evaluated.transform, to_gltf);
        let evaluated_world: Option<Vec<[f32; 3]>> = Some(
            evaluated
                .positions
                .iter()
                .map(|p| {
                    matrix
                        .transform_point3(DVec3::from_array(p.map(f64::from)))
                        .as_vec3()
                        .to_array()
                })
                .collect(),
        );
        let lookup = MeshVertexLookup::new(authored_world_gltf.clone(), evaluated_world);
        let prim_count = json["meshes"][mesh_idx]["primitives"]
            .as_array()
            .map_or(0, Vec::len);
        let vmaps: Vec<Option<Vec<usize>>> = (0..prim_count)
            .map(|p_idx| {
                let pos_acc =
                    json["meshes"][mesh_idx]["primitives"][p_idx]["attributes"]["POSITION"]
                        .as_u64()? as usize;
                let prim_pos = read_vec3_accessor(json, bin, pos_acc)?;
                Some(lookup.map(&prim_pos))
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
                let arm_world = object_world_matrix(engine, arm_obj, &world_matrices);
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
                let mut rest_locals = Vec::with_capacity(bone_meta.len());
                for (ji, (_, bname, _, _, _)) in bone_meta.iter().enumerate() {
                    let parent_world =
                        parent_indices[ji].map_or(DMat4::IDENTITY, |pi| world_mats_gltf[pi]);
                    let local = parent_world.inverse() * world_mats_gltf[ji];
                    rest_locals.push(local);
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
                        (
                            ji,
                            joint_node_indices[ji],
                            bname.clone(),
                            parent_indices[ji],
                        )
                    })
                    .collect();
                out.skins.push(ExportedSkin {
                    armature_obj: arm_obj,
                    armature_name: arm_name.clone(),
                    joints: joint_info.clone(),
                    rest_local: rest_locals,
                });
                exported_skins_by_arm.insert(arm_old, (skin_idx, joint_info.clone()));
                (skin_idx, joint_info)
            };

            // Read vertex group weights per authored vertex matching joint names
            let bone_name_to_joint: HashMap<&str, u16> = joint_info
                .iter()
                .map(|(ji, _, bname, _)| (bname.as_str(), *ji as u16))
                .collect();
            let mut per_vert_weights: Vec<Vec<(u16, f32)>> =
                vec![Vec::new(); authored.positions.len()];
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
            for p_idx in 0..prim_count {
                let Some(vmap) = vmaps.get(p_idx).and_then(Option::as_ref) else {
                    continue;
                };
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
                    for &av in vmap {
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
            let mut weights = Vec::with_capacity(keys.len());
            let mut names = Vec::with_capacity(keys.len());
            for (kname, _, curval) in &keys {
                names.push(kname.clone());
                weights.push(*curval);
            }
            let basis_world_gltf: Vec<[f32; 3]> = basis_pts
                .iter()
                .map(|p| {
                    obj_world_gltf
                        .transform_point3(DVec3::from_array(p.map(f64::from)))
                        .as_vec3()
                        .to_array()
                })
                .collect();
            for p_idx in 0..prim_count {
                let Some(vmap) = vmaps.get(p_idx).and_then(Option::as_ref) else {
                    continue;
                };
                let basis_flat: Vec<f32> =
                    vmap.iter().flat_map(|&av| basis_world_gltf[av]).collect();
                let new_pos_acc =
                    append_accessor_f32(json, bin, &basis_flat, "VEC3", 3, true, Some(34962));
                json["meshes"][mesh_idx]["primitives"][p_idx]["attributes"]["POSITION"] =
                    json!(new_pos_acc);

                let mut targets = Vec::with_capacity(keys.len());
                for (_, kpts, _) in &keys {
                    let mut deltas = Vec::with_capacity(vmap.len() * 3);
                    for &av in vmap {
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
            let mut prim_mappings: Vec<BTreeMap<usize, Vec<usize>>> =
                vec![BTreeMap::new(); prim_count];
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
                    json["meshes"][mesh_idx]["primitives"][p_idx]["extensions"]["KHR_materials_variants"] =
                        json!({"mappings": mappings});
                }
                out.modified = true;
            }
        }
    }

    attach_loose_armatures(
        engine,
        json,
        bin,
        y_up,
        &world_matrices,
        &exported_skins_by_arm,
        &mut out,
    )?;

    if !variant_names.is_empty() {
        let variants_json: Vec<Value> = variant_names.iter().map(|n| json!({"name": n})).collect();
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
    out
}

/// Export armatures that no mesh is bound to, so a clip library of joints
/// and actions can round-trip.
fn attach_loose_armatures(
    engine: &NativeEngine,
    json: &mut Value,
    bin: &mut Vec<u8>,
    y_up: bool,
    world_matrices: &HashMap<String, DMat4>,
    exported: &HashMap<u64, (usize, Vec<(usize, usize, String, Option<usize>)>)>,
    out: &mut RigExports,
) -> Result<(), CommandError> {
    let to_gltf = basis(y_up);
    for arm_obj in engine.items(Kind::Object) {
        let Ok(value) = engine.value(arm_obj) else {
            continue;
        };
        if value.int("type") != 25 || exported.contains_key(&arm_obj.old()) {
            continue;
        }
        let Ok(Some(arm_data)) = engine.ptr(arm_obj, "data") else {
            continue;
        };
        let Ok(bones) = engine.bones(arm_data) else {
            continue;
        };
        if bones.is_empty() {
            continue;
        }
        let mut bone_handles = Vec::new();
        let mut bone_meta = Vec::new();
        for bone in bones {
            if let Ok((head, tail, _, _, _, parent)) = engine.edit_bone_info(bone) {
                let name = engine
                    .value(bone)
                    .map(|v| v.string("name").to_owned())
                    .unwrap_or_else(|_| "Bone".into());
                bone_handles.push(bone);
                bone_meta.push((bone, name, head, tail, parent));
            }
        }
        if bone_meta.is_empty() {
            continue;
        }
        let index_of = |h: Handle| bone_handles.iter().position(|&x| x.old() == h.old());
        let arm_world = object_world_matrix(engine, arm_obj, world_matrices);
        let arm_world_gltf = to_gltf * arm_world;
        let mut world_mats_gltf = Vec::with_capacity(bone_meta.len());
        let mut parent_indices = Vec::with_capacity(bone_meta.len());
        for (_, _, head, tail, parent) in &bone_meta {
            let rest_arm = bone_rest_matrix_armature_space(*head, *tail);
            world_mats_gltf.push(arm_world_gltf * rest_arm);
            parent_indices.push(parent.and_then(index_of));
        }
        let mut joint_node_indices = Vec::with_capacity(bone_meta.len());
        let mut rest_locals = Vec::with_capacity(bone_meta.len());
        for (ji, (_, bname, _, _, _)) in bone_meta.iter().enumerate() {
            let parent_world = parent_indices[ji].map_or(DMat4::IDENTITY, |pi| world_mats_gltf[pi]);
            let local = parent_world.inverse() * world_mats_gltf[ji];
            rest_locals.push(local);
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
            joint_node_indices.push(push_array(json, "nodes", jnode));
        }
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
        let mut ibm_floats = Vec::with_capacity(bone_meta.len() * 16);
        for wm in &world_mats_gltf {
            let inv = wm.inverse();
            for v in inv.to_cols_array() {
                ibm_floats.push(v as f32);
            }
        }
        let ibm_acc = append_accessor_f32(json, bin, &ibm_floats, "MAT4", 16, false, None);
        let arm_name = value.id_name().to_owned();
        let mut skin_obj = json!({
            "name": arm_name,
            "joints": joint_node_indices,
            "inverseBindMatrices": ibm_acc,
        });
        if let Some(&first_root) = root_joints.first() {
            skin_obj["skeleton"] = json!(first_root);
        }
        push_array(json, "skins", skin_obj);
        let joint_info: Vec<(usize, usize, String, Option<usize>)> = bone_meta
            .iter()
            .enumerate()
            .map(|(ji, (_, bname, _, _, _))| {
                (
                    ji,
                    joint_node_indices[ji],
                    bname.clone(),
                    parent_indices[ji],
                )
            })
            .collect();
        out.skins.push(ExportedSkin {
            armature_obj: arm_obj,
            armature_name: arm_name,
            joints: joint_info,
            rest_local: rest_locals,
        });
        out.modified = true;
    }
    Ok(())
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
    let s = if t1 > t0 {
        (frame - t0) / (t1 - t0)
    } else {
        0.0
    };
    Some(v0 + (v1 - v0) * s)
}
