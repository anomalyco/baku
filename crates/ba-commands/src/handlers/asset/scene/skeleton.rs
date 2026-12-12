//! Shared armature skeleton & vertex-weight extraction in Blender armature space.

use std::collections::HashMap;

use glam::{Mat4, Vec3};

use super::{Result, natural, rna::R};

/// One bone in natural-sorted pre-order, with its rest transform in armature space.
#[derive(Clone, Debug)]
pub struct BoneRest {
    pub name: String,
    pub parent: Option<usize>,
    pub rest: Mat4,
    pub length: f32,
    pub head_radius: f32,
    pub has_children: bool,
}

/// Reads an armature object's bone hierarchy in pre-order (natural-sorted for glTF,
/// or Blender collection order for FBX).
pub fn read_skeleton(ob: R, sort_natural: bool) -> Result<Vec<BoneRest>> {
    if ob.string("type")? != "ARMATURE" {
        return Ok(Vec::new());
    }
    let pose_bones = ob.ptr("pose")?.ptr("bones")?;
    let count = pose_bones.len()?;
    if count == 0 {
        return Ok(Vec::new());
    }

    struct RawBone {
        name: String,
        parent: Option<String>,
        rest: Mat4,
        length: f32,
        head_radius: f32,
    }

    let mut bones = Vec::with_capacity(count);
    for pose_bone in pose_bones.items()? {
        let parent = pose_bone
            .opt("parent")?
            .map(|bone| bone.string("name"))
            .transpose()?;
        let data_bone = pose_bone.ptr("bone")?;
        let head = data_bone.array("head_local").unwrap_or_default();
        let tail = data_bone.array("tail_local").unwrap_or_default();
        let length = if head.len() >= 3 && tail.len() >= 3 {
            (Vec3::new(tail[0], tail[1], tail[2]) - Vec3::new(head[0], head[1], head[2])).length()
        } else {
            data_bone.num("length").unwrap_or(0.1)
        };
        let head_radius = data_bone.num("head_radius").unwrap_or(0.05);
        bones.push(RawBone {
            name: pose_bone.string("name")?,
            parent,
            rest: data_bone.matrix("matrix_local")?,
            length,
            head_radius,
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
    if sort_natural {
        roots.sort_by(|&a, &b| natural(&bones[a].name, &bones[b].name));
        for siblings in &mut children {
            siblings.sort_by(|&a, &b| natural(&bones[a].name, &bones[b].name));
        }
    }

    let mut order = Vec::with_capacity(count);
    let mut stack: Vec<usize> = roots.iter().rev().copied().collect();
    while let Some(index) = stack.pop() {
        order.push(index);
        stack.extend(children[index].iter().rev().copied());
    }

    let mut out = Vec::with_capacity(order.len());
    let mut placed: Vec<Option<usize>> = vec![None; count];
    for index in order {
        let bone = &bones[index];
        let parent = bone
            .parent
            .as_deref()
            .and_then(|name| by_name.get(name))
            .copied()
            .filter(|&p| p != index)
            .and_then(|p| placed[p]);
        placed[index] = Some(out.len());
        out.push(BoneRest {
            name: bone.name.clone(),
            parent,
            rest: bone.rest,
            length: bone.length,
            head_radius: bone.head_radius,
            has_children: !children[index].is_empty(),
        });
    }
    Ok(out)
}

/// Reads per-vertex `(bone_index, weight)` influences for `mesh` against `bones`,
/// dropping non-finite weights or weights `<= min_influence`.
pub fn read_vertex_weights(
    ob: R,
    mesh: R,
    bone_names: &[&str],
    min_influence: f32,
) -> Result<Vec<Vec<(usize, f32)>>> {
    let bone_of: HashMap<&str, usize> = bone_names
        .iter()
        .enumerate()
        .map(|(i, &name)| (name, i))
        .collect();
    let mut group_to_bone = Vec::new();
    for group in ob.ptr("vertex_groups")?.items()? {
        let name = group.string("name")?;
        group_to_bone.push(bone_of.get(name.as_str()).copied());
    }
    let vertices = mesh.ptr("vertices")?.items()?;
    let mut per_vertex = vec![Vec::new(); vertices.len()];
    if !group_to_bone.iter().any(Option::is_some) {
        return Ok(per_vertex);
    }
    for (v_idx, element) in vertices.iter().enumerate() {
        let slot = &mut per_vertex[v_idx];
        for group in element.ptr("groups")?.items()? {
            let weight = group.num("weight")?;
            if !weight.is_finite() || weight <= min_influence {
                continue;
            }
            let Some(bone_idx) = group_to_bone
                .get(group.int("group")?.max(0) as usize)
                .copied()
                .flatten()
            else {
                continue;
            };
            slot.push((bone_idx, weight));
        }
    }
    Ok(per_vertex)
}
