//! Armature modifier extraction: per-vertex deform weights, channel
//! matrices in rig space and the dual-quaternion (preserve volume) mode.
//!
//! Mirrors `BKE_armature_deform_coords_with_mesh` for vertex-group deformation.
//! Configurations this model cannot represent (envelopes, modifier masks,
//! multi-modifier blending, B-Bones and envelope-multiplied weights) fail closed
//! instead of being approximated.

use std::collections::HashMap;

use glam::Mat4;

use crate::handlers::asset::rna::R;

type Result<T> = std::result::Result<T, String>;

enum GroupBinding {
    Ignored,
    Unsupported(String),
    Matrix(u32),
}

pub(super) struct Binding {
    target: String,
    pub(super) bones: Vec<String>,
}

impl Binding {
    /// Original object and bone names are stable across frame changes; evaluated
    /// RNA handles are not. Vertex memberships never need re-reading per frame.
    pub(super) fn visible(&self) -> Result<bool> {
        R::data()?
            .ptr("objects")?
            .named(&self.target)?
            .ok_or("missing armature")?
            .call_bool("visible_get")
    }

    pub(super) fn palette(&self, obj: R, graph: R) -> Result<(Vec<Mat4>, Mat4)> {
        let target = R::data()?
            .ptr("objects")?
            .named(&self.target)?
            .ok_or("missing armature")?
            .call("evaluated_get", &[graph])?;
        let pose = target.ptr("pose")?.ptr("bones")?;
        let world = obj
            .call("evaluated_get", &[graph])?
            .matrix("matrix_world")?;
        let to_mesh = world.inverse() * target.matrix("matrix_world")?;
        if !to_mesh.inverse().is_finite() {
            return Err("singular armature bind transform".into());
        }
        let palette = self
            .bones
            .iter()
            .map(|name| {
                let bone = pose.named(name)?.ok_or("missing pose bone")?;
                let matrix = bone.matrix("matrix_channel")?;
                if !matrix.is_finite() {
                    return Err("singular armature bind transform".into());
                }
                Ok(matrix)
            })
            .collect::<Result<_>>()?;
        Ok((palette, to_mesh))
    }
}

type Skin = (Vec<Vec<(u32, f32)>>, Binding, bool);
struct BoneInfo {
    deform: bool,
    unsupported: Option<String>,
}

/// Reads the armature modifier on `obj` at the depsgraph's current frame.
///
/// Returns one weight row per mesh vertex (matrix indices into the returned
/// matrices), the live pose binding, and whether Blender's preserve-volume (dual quaternion)
/// deformation is enabled.
pub(super) fn read(obj: R, modifier: R, graph: R) -> Result<Skin> {
    if modifier.string("type")? != "ARMATURE" {
        return Err("modifier is not an Armature modifier".into());
    }
    let preserve_volume = modifier.boolean("use_deform_preserve_volume")?;
    if obj.string("type")? != "MESH" {
        return Err("armature modifier requires a mesh object".into());
    }
    let mesh = obj.ptr("data")?;
    let vertices = mesh.ptr("vertices")?;
    let count = vertices.len()?;
    let no_deform = || {
        (
            vec![Vec::new(); count],
            Binding {
                target: String::new(),
                bones: vec![],
            },
            preserve_volume,
        )
    };

    if !modifier.boolean("show_viewport")? {
        return Ok(no_deform());
    }
    let Some(target) = modifier.opt("object")? else {
        return Ok(no_deform());
    };
    if target.string("type")? != "ARMATURE" {
        return Ok(no_deform());
    }
    if modifier.boolean("use_multi_modifier")? {
        return Err("armature modifier 'Multi Modifier' is not supported".into());
    }
    if !modifier.string("vertex_group")?.is_empty() || modifier.boolean("invert_vertex_group")? {
        return Err("armature modifier vertex group mask/invert is not supported".into());
    }
    let use_groups = modifier.boolean("use_vertex_groups")?;
    if modifier.boolean("use_bone_envelopes")? {
        return Err("armature bone envelopes are not supported".into());
    }
    if !use_groups {
        return Ok(no_deform());
    }

    let target_eval = target.call("evaluated_get", &[graph])?;
    if target_eval.ptr("data")?.opt("animation_data")?.is_some() {
        return Err("animated armature data can change bone membership; requires Blender".into());
    }
    if target_eval.ptr("data")?.boolean("is_editmode")? {
        return Ok(no_deform());
    }
    let Some(pose) = target_eval.opt("pose")? else {
        return Ok(no_deform());
    };
    let mut bones = HashMap::new();
    for pose_bone in pose.ptr("bones")?.items()? {
        let name = pose_bone.string("name")?;
        let bone = pose_bone.ptr("bone")?;
        let deform = bone.boolean("use_deform")?;
        let unsupported = if deform {
            if bone.int("bbone_segments")? > 1 {
                Some(format!(
                    "B-Bone deformation on bone '{name}' is not supported"
                ))
            } else if bone.boolean("use_envelope_multiply")? {
                Some(format!(
                    "bone '{name}' multiplies vertex weights by its envelope"
                ))
            } else {
                None
            }
        } else {
            None
        };
        bones.insert(
            name,
            BoneInfo {
                deform,
                unsupported,
            },
        );
    }

    let mut bindings = Vec::new();
    let mut names = Vec::new();
    for group in obj.ptr("vertex_groups")?.items()? {
        let name = group.string("name")?;
        let binding = match bones.get(&name) {
            Some(info) if info.deform => {
                if let Some(reason) = &info.unsupported {
                    GroupBinding::Unsupported(reason.clone())
                } else {
                    let slot = names.len() as u32;
                    names.push(name);
                    GroupBinding::Matrix(slot)
                }
            }
            _ => GroupBinding::Ignored,
        };
        bindings.push(binding);
    }

    let mut weights = Vec::with_capacity(count);
    for vertex in vertices.items()? {
        let mut row = Vec::new();
        for group in vertex.ptr("groups")?.items()? {
            let weight = group.num("weight")?;
            if !weight.is_finite() {
                return Err("armature vertex weight is not finite".into());
            }
            if weight == 0.0 {
                continue;
            }
            let index = group.int("group")?;
            match usize::try_from(index).ok().and_then(|i| bindings.get(i)) {
                Some(GroupBinding::Matrix(slot)) => row.push((*slot, weight)),
                Some(GroupBinding::Unsupported(reason)) => {
                    return Err(format!("armature modifier: {reason}"));
                }
                _ => {}
            }
        }
        weights.push(row);
    }
    Ok((
        weights,
        Binding {
            target: target.string("name")?,
            bones: names,
        },
        preserve_volume,
    ))
}
