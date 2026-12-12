//! glTF skins: the rest-pose joint hierarchy and per-vertex joint weights.
//!
//! Mirrors `blender/exp/skins.py`, `joints.py` and `primitive_extract.__get_bone_data`:
//! joint nodes under the armature node hold the rest transforms, the skin lists them with
//! inverse bind matrices, and every mesh vertex carries its strongest bone influences.
//!
//! As in Blender, skinned vertices are in Y-up world space; inverse bind matrices map them to bone space.

use std::cmp::Ordering;
use std::collections::HashMap;

use glam::Mat4;
use serde_json::{Value, json};

use super::{Doc, Object, R, Result, trs};

/// Blender's exporter drops influences at or below this weight (`min_influence`).
const MIN_INFLUENCE: f32 = 0.0001;

/// A joint: its bone name, its glTF node and its rest transform in Blender armature space.
pub(super) struct Joint {
    pub name: String,
    pub node: usize,
    pub parent: Option<usize>,
    pub rest: Mat4,
}

/// A mesh's skin, with one joint set per mesh vertex (not per split loop vertex).
pub(super) struct Weights {
    pub skin: usize,
    pub matrices: Vec<f32>,
    pub influences: Vec<Vec<(u16, f32)>>,
    pub sets: usize,
}

/// Creates the rest-pose joint nodes under the armature's node `node` and returns them.
///
/// Order matches the exporter: root bones then their descendants, siblings by natural name.
/// An object that is not an armature, or an armature without bones, yields no joints.
pub(super) fn skeleton(doc: &mut Doc, ob: R, node: usize) -> Result<Vec<Joint>> {
    if ob.string("type")? != "ARMATURE" {
        return Ok(Vec::new());
    }
    let pose_bones = ob.ptr("pose")?.ptr("bones")?;
    let count = pose_bones.len()?;
    if count == 0 {
        return Ok(Vec::new());
    }

    struct Bone {
        name: String,
        parent: Option<String>,
        rest: Mat4,
        pose: Mat4,
    }
    let mut bones = Vec::with_capacity(count);
    for pose_bone in pose_bones.items()? {
        let parent = pose_bone
            .opt("parent")?
            .map(|bone| bone.string("name"))
            .transpose()?;
        bones.push(Bone {
            name: pose_bone.string("name")?,
            parent,
            rest: pose_bone.ptr("bone")?.matrix("matrix_local")?,
            pose: pose_bone.matrix("matrix")?,
        });
    }

    let by_name: HashMap<&str, usize> = bones
        .iter()
        .enumerate()
        .map(|(index, bone)| (bone.name.as_str(), index))
        .collect();
    let mut children = vec![Vec::new(); count];
    let mut roots = Vec::new();
    for (index, bone) in bones.iter().enumerate() {
        match bone
            .parent
            .as_deref()
            .and_then(|name| by_name.get(name))
            .copied()
        {
            Some(parent) if parent != index => children[parent].push(index),
            _ => roots.push(index),
        }
    }
    roots.sort_by(|&a, &b| natural(&bones[a].name, &bones[b].name));
    for siblings in &mut children {
        siblings.sort_by(|&a, &b| natural(&bones[a].name, &bones[b].name));
    }

    // Pre-order, so a parent's node exists before its children are attached to it.
    let mut order = Vec::with_capacity(count);
    let mut stack: Vec<usize> = roots.iter().rev().copied().collect();
    while let Some(index) = stack.pop() {
        order.push(index);
        stack.extend(children[index].iter().rev().copied());
    }

    let mut joints: Vec<Joint> = Vec::with_capacity(order.len());
    let mut placed: Vec<Option<usize>> = vec![None; count];
    let arm_world = ob.matrix("matrix_world")?;
    for index in order {
        let bone = &bones[index];
        let parent = bone
            .parent
            .as_deref()
            .and_then(|name| by_name.get(name))
            .copied()
            .filter(|&parent| parent != index);
        // Rest transforms are armature-space in Blender and node-local in glTF. A root bone
        // additionally carries the Z-up to Y-up basis, exactly like the exporter's bone
        // correction matrix, so rest and animated transforms agree; deeper bones are relative
        // to their parent bone.
        let rest = doc.opt("export_rest_position_armature", true);
        let world = |bone: &Bone| {
            product(
                product(arm_world, if rest { bone.rest } else { bone.pose }),
                super::AXIS,
            )
        };
        let parent_world = parent.map(|i| world(&bones[i])).unwrap_or(arm_world);
        let local = super::yup(product(inverse(parent_world), world(bone)));
        let mut value = json!({ "name": bone.name.as_str() });
        trs(&mut value, local);
        let (_, rotation, _) = super::decompose(local);
        if rotation != glam::Quat::IDENTITY && rotation.w >= 0. {
            value["rotation"] = json!(rotation.to_array());
        }
        if doc.opt("export_extras", false)
            && let Some(pose) = pose_bones.named(&bone.name)?
            && let Some(extras) = super::extras::extras(doc, pose)?
        {
            value["extras"] = extras;
        }
        let joint_node = doc.push("nodes", value);
        let attach_to = match parent.and_then(|parent| placed[parent]) {
            Some(parent) => joints[parent].node,
            None => node,
        };
        super::attach(doc, Some(attach_to), joint_node);
        placed[index] = Some(joints.len());
        joints.push(Joint {
            name: bone.name.clone(),
            node: joint_node,
            parent: parent.and_then(|parent| placed[parent]),
            rest: bone.rest,
        });
    }
    Ok(joints)
}

/// Creates the skin for mesh object `ob` from the armature's joints and the mesh's vertex groups.
pub(super) fn bind(doc: &mut Doc, ob: R, mesh: R, arm: &Object) -> Result<Weights> {
    if arm.joints.is_empty() {
        return Err(format!(
            "armature '{}' has no bones to bind a skin to",
            arm.name
        ));
    }
    let mut joint_of: HashMap<&str, u16> = HashMap::with_capacity(arm.joints.len());
    for (index, joint) in arm.joints.iter().enumerate() {
        let index = u16::try_from(index).map_err(|_| too_many_bones(&arm.name))?;
        joint_of.insert(joint.name.as_str(), index);
    }

    let armature_world = arm.ob.matrix("matrix_world")?;
    let to_joint_space = inverse(super::AXIS * armature_world);

    let mut group_to_joint = Vec::new();
    for group in ob.ptr("vertex_groups")?.items()? {
        let name = group.string("name")?;
        group_to_joint.push(joint_of.get(name.as_str()).copied());
    }

    let vertices = mesh.ptr("vertices")?.items()?;
    let limit = if doc.opt("export_all_influences", false) {
        usize::MAX
    } else {
        doc.setting("export_influence_nb", "4")
            .parse()
            .unwrap_or(4usize)
            .max(1)
    };
    let mut influences = Vec::with_capacity(vertices.len());
    let mut sets = 1;
    let mut unbound = vec![];
    for (vertex, element) in vertices.iter().enumerate() {
        let mut row = vec![];
        for group in element.ptr("groups")?.items()? {
            let weight = group.num("weight")?;
            if weight > MIN_INFLUENCE
                && let Some(Some(joint)) = group_to_joint.get(group.int("group")? as usize)
            {
                row.push((*joint, weight));
            }
        }
        row.sort_by(|a, b| b.1.total_cmp(&a.1));
        row.truncate(limit);
        let total: f32 = row.iter().map(|v| v.1).sum();
        if row.is_empty() {
            unbound.push(vertex);
        } else {
            for pair in &mut row {
                pair.1 /= total;
            }
        }
        sets = sets.max(row.len().div_ceil(4));
        influences.push(row);
    }

    let mut skin_joints: Vec<Value> = arm.joints.iter().map(|joint| json!(joint.node)).collect();
    // Vertices with no usable influence ride the armature's origin, like the exporter's
    // neutral bone: a joint holding the bare Z-up to Y-up basis.
    let neutral = if unbound.is_empty() {
        None
    } else {
        let mut value = json!({ "name": "neutral_bone" });
        trs(&mut value, super::AXIS);
        let neutral_node = doc.push("nodes", value);
        super::attach(doc, Some(arm.node), neutral_node);
        let index = u16::try_from(arm.joints.len()).map_err(|_| too_many_bones(&arm.name))?;
        skin_joints.push(json!(neutral_node));
        for &vertex in &unbound {
            influences[vertex].push((index, 1.0));
        }
        Some(index)
    };

    let mut matrices = Vec::with_capacity(16 * skin_joints.len());
    for joint in &arm.joints {
        matrices.extend_from_slice(&(inverse(joint.rest) * to_joint_space).to_cols_array());
    }
    if neutral.is_some() {
        matrices.extend_from_slice(&to_joint_space.to_cols_array());
    }
    // glTF requires the homogeneous row to be exactly [0,0,0,1].
    for m in matrices.as_chunks_mut::<16>().0 {
        m[3] = 0.;
        m[7] = 0.;
        m[11] = 0.;
        m[15] = 1.;
    }

    let skin = doc.push(
        "skins",
        json!({
            "name": arm.name.as_str(),
            "joints": skin_joints,

        }),
    );
    Ok(Weights {
        matrices,
        skin,
        influences,
        sets,
    })
}

fn too_many_bones(name: &str) -> String {
    format!("armature '{name}' has more than {} bones", u16::MAX)
}

/// A singular matrix has no usable inverse; identity keeps whatever is bound finite.
// mathutils multiplies matrices with a double accumulator. Rounding
// each intermediate sum changes equality of optimized two-key samples.
pub(super) fn product(a: Mat4, b: Mat4) -> Mat4 {
    Mat4::from_cols_array(&std::array::from_fn(|i| {
        let row = a.row(i % 4);
        let col = b.col(i / 4);
        (row * col).as_dvec4().element_sum() as f32
    }))
}

pub(super) fn inverse(matrix: Mat4) -> Mat4 {
    // mathutils forms the adjugate from column minors and divides each
    // coefficient by the determinant, rather than multiplying by its reciprocal.
    let a = matrix.to_cols_array_2d();
    let minor = |col: usize, row: usize| {
        let indices = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
        let [i, j, k] = indices[col];
        let [x, y, z] = indices[row];
        let value = a[i][x] * (a[j][y] * a[k][z] - a[k][y] * a[j][z])
            - a[i][y] * (a[j][x] * a[k][z] - a[k][x] * a[j][z])
            + a[i][z] * (a[j][x] * a[k][y] - a[k][x] * a[j][y]);
        if (col + row).is_multiple_of(2) {
            value
        } else {
            -value
        }
    };
    let det = (0..4).map(|r| a[0][r] * minor(0, r)).sum::<f32>();
    if det == 0. {
        return Mat4::IDENTITY;
    }
    Mat4::from_cols_array(&std::array::from_fn(|i| minor(i % 4, i / 4) / det))
}

/// Blender's natural name order (`_natural_sort_key`): case-insensitive, numbers compared as
/// numbers, so `Bone2` sorts before `Bone10`.
pub(super) fn natural(left: &str, right: &str) -> Ordering {
    let (left, right) = (left.as_bytes(), right.as_bytes());
    let (mut a, mut b) = (0, 0);
    loop {
        match (a < left.len(), b < right.len()) {
            (true, true) => {}
            (false, false) => return Ordering::Equal,
            (false, true) => return Ordering::Less,
            (true, false) => return Ordering::Greater,
        }
        if left[a].is_ascii_digit() && right[b].is_ascii_digit() {
            let (a_end, b_end) = (digits(left, a), digits(right, b));
            let (left_number, right_number) = (
                without_zeros(&left[a..a_end]),
                without_zeros(&right[b..b_end]),
            );
            let order = left_number
                .len()
                .cmp(&right_number.len())
                .then_with(|| left_number.cmp(right_number));
            if order != Ordering::Equal {
                return order;
            }
            a = a_end;
            b = b_end;
        } else {
            let order = left[a]
                .to_ascii_lowercase()
                .cmp(&right[b].to_ascii_lowercase());
            if order != Ordering::Equal {
                return order;
            }
            a += 1;
            b += 1;
        }
    }
}

/// The end of the digit run starting at `from`.
fn digits(bytes: &[u8], from: usize) -> usize {
    let mut end = from;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    end
}

fn without_zeros(mut number: &[u8]) -> &[u8] {
    while let [b'0', rest @ ..] = number {
        number = rest;
    }
    number
}
