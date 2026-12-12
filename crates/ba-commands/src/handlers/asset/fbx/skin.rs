//! FBX skeletons, leaf bones, skin deformers, clusters and bind poses,
//! built on the shared extractor in `asset::scene::skeleton`.

use glam::{DMat4, DVec3};
use ufbx_write::{BoneType, Mesh, Node, SkinningType};

use super::super::scene::{Result, rna::R, skeleton};
use super::{FbxCtx, FbxObject, dinverse, f32_to_dmat4, to_matrix};

pub(super) struct FbxJoint {
    pub name: String,
    pub node: Node,
    pub parent: Option<usize>,
    pub rest: DMat4,
    pub length: f32,
}

pub(super) fn build_skeleton(ctx: &mut FbxCtx<'_>, ob: R, arm_node: Node) -> Result<Vec<FbxJoint>> {
    let bones = skeleton::read_skeleton(ob, false)?;
    if bones.is_empty() {
        return Ok(Vec::new());
    }

    let pose_bones = ob.ptr("pose")?.ptr("bones")?;
    let mut pose_mats = Vec::with_capacity(bones.len());
    for bone in &bones {
        let pose_mat = pose_bones
            .named(&bone.name)?
            .and_then(|pb| pb.matrix("matrix").ok())
            .map(f32_to_dmat4)
            .unwrap_or_else(|| f32_to_dmat4(bone.rest));
        pose_mats.push(pose_mat);
    }

    let mut joints: Vec<FbxJoint> = Vec::with_capacity(bones.len());
    for (idx, bone) in bones.into_iter().enumerate() {
        let rest = f32_to_dmat4(bone.rest);
        let bone_node = ctx.fbx.create_node(&bone.name);
        let bone_attr = ctx
            .fbx
            .create_bone(BoneType::LimbNode, bone_node, &bone.name);
        ctx.fbx
            .set_real(bone_attr.0, "Size", (bone.head_radius as f64) * 33.0)?;

        let parent_node = match bone.parent {
            Some(p) => joints[p].node,
            None => arm_node,
        };
        ctx.fbx.node_set_parent(bone_node, parent_node);

        let local_pose = match bone.parent {
            Some(p) => dinverse(pose_mats[p]) * pose_mats[idx],
            None => pose_mats[idx],
        };
        ctx.set_node_trs(bone_node, local_pose);

        if !bone.has_children {
            let leaf_name = format!("{}_end", bone.name);
            let leaf_node = ctx.fbx.create_node(&leaf_name);
            let leaf_attr = ctx
                .fbx
                .create_bone(BoneType::LimbNode, leaf_node, &leaf_name);
            ctx.fbx.set_real(
                leaf_attr.0,
                "Size",
                (bone.head_radius as f64) * ctx.global_scale * 33.0,
            )?;
            ctx.fbx.node_set_parent(leaf_node, bone_node);
            ctx.set_node_trs(
                leaf_node,
                DMat4::from_translation(DVec3::new(0.0, bone.length as f64, 0.0)),
            );
        }

        joints.push(FbxJoint {
            name: bone.name,
            node: bone_node,
            parent: bone.parent,
            rest,
            length: bone.length,
        });
    }

    Ok(joints)
}

pub(super) fn write_armature_bind_pose(ctx: &mut FbxCtx<'_>, arm: &FbxObject) -> Result<()> {
    if arm.joints.is_empty() {
        return Ok(());
    }
    let arm_world_fbx = ctx.global_matrix * f32_to_dmat4(arm.ob.matrix("matrix_world")?);
    let bind_pose = ctx.fbx.create_bind_pose(&format!("BindPose_{}", arm.name));
    ctx.fbx
        .bind_pose_add_node(bind_pose, arm.node, to_matrix(arm_world_fbx));
    for joint in &arm.joints {
        let bone_world_fbx = arm_world_fbx * joint.rest;
        ctx.fbx
            .bind_pose_add_node(bind_pose, joint.node, to_matrix(bone_world_fbx));
    }
    Ok(())
}

pub(super) fn bind(
    ctx: &mut FbxCtx<'_>,
    ob: R,
    mesh_node: Node,
    mesh: R,
    fbx_mesh: Mesh,
    arm: &FbxObject,
) -> Result<()> {
    if arm.joints.is_empty() {
        return Ok(());
    }
    let bone_names: Vec<&str> = arm.joints.iter().map(|j| j.name.as_str()).collect();
    let per_vertex = skeleton::read_vertex_weights(ob, mesh, &bone_names, 0.0)?;

    let mut per_bone_idx: Vec<Vec<i32>> = vec![Vec::new(); arm.joints.len()];
    let mut per_bone_wt: Vec<Vec<f64>> = vec![Vec::new(); arm.joints.len()];
    for (v_idx, influences) in per_vertex.iter().enumerate() {
        for &(bone_idx, weight) in influences {
            per_bone_idx[bone_idx].push(v_idx as i32);
            per_bone_wt[bone_idx].push(weight as f64);
        }
    }

    let mesh_world_fbx = ctx.global_matrix * f32_to_dmat4(ob.matrix("matrix_world")?);
    let arm_world_fbx = ctx.global_matrix * f32_to_dmat4(arm.ob.matrix("matrix_world")?);

    let skin = ctx.fbx.create_skin_deformer(fbx_mesh, &arm.name);
    ctx.fbx
        .skin_deformer_set_skinning_type(skin, SkinningType::Linear);
    ctx.fbx
        .skin_deformer_set_mesh_bind_transform(skin, to_matrix(mesh_world_fbx));

    let mesh_name = ob
        .ptr("data")
        .and_then(|d| d.string("name"))
        .unwrap_or_else(|_| arm.name.clone());
    let bind_pose = ctx.fbx.create_bind_pose(&mesh_name);
    ctx.fbx
        .bind_pose_add_node(bind_pose, mesh_node, to_matrix(mesh_world_fbx));
    ctx.fbx
        .bind_pose_add_node(bind_pose, arm.node, to_matrix(arm_world_fbx));

    for (bone_idx, joint) in arm.joints.iter().enumerate() {
        let bone_world_fbx = arm_world_fbx * joint.rest;
        let mesh_to_bone = dinverse(bone_world_fbx) * mesh_world_fbx;

        ctx.fbx
            .bind_pose_add_node(bind_pose, joint.node, to_matrix(bone_world_fbx));

        let cluster = ctx.fbx.create_skin_cluster(skin, joint.node, &joint.name);
        if !per_bone_idx[bone_idx].is_empty() {
            ctx.fbx.skin_cluster_set_weights(
                cluster,
                &per_bone_idx[bone_idx],
                &per_bone_wt[bone_idx],
            );
        }
        ctx.fbx
            .skin_cluster_set_transform(cluster, to_matrix(mesh_to_bone));
        ctx.fbx
            .skin_cluster_set_link_transform(cluster, to_matrix(bone_world_fbx));
    }

    ctx.fbx.skin_deformer_set_bind_pose(skin, bind_pose);
    Ok(())
}
