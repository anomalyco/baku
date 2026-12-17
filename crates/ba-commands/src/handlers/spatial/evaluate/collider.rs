//! Fixed geometry and live pose bindings for a frame-by-frame collider sweep.
use super::{Mode, R, Result, armature, geometry, relative_transform, stack};
use crate::handlers::asset::action_fcurves;
use ba_eval_gpu::{Mesh, Modifier, Pose};
use glam::Mat4;

/// Valid under the caller's RNA Handles scope. The only retained handles are
/// originals; frame changes can invalidate every evaluated object and pose.
pub(crate) struct Collider {
    pub mute: Vec<R>,
    object: R,
    bindings: Vec<(usize, armature::Binding)>,
    targets: Vec<(R, Mat4)>,
}

impl Collider {
    pub(crate) fn read(obj: R, graph: R) -> Result<(Self, Mesh, Vec<Modifier>)> {
        check_mesh(obj)?;
        // Preserve static finishing stacks formerly classified as rigid.
        let enabled = obj
            .ptr("modifiers")?
            .items()?
            .into_iter()
            .filter(|m| m.boolean("show_viewport").unwrap_or(true))
            .collect::<Vec<_>>();
        if enabled
            .iter()
            .any(|m| matches!(m.string("type").as_deref(), Ok("BEVEL" | "SOLIDIFY")))
            && enabled.iter().all(|m| {
                matches!(
                    m.string("type").as_deref(),
                    Ok("BEVEL" | "SOLIDIFY" | "SUBSURF" | "WEIGHTED_NORMAL" | "COLLISION")
                )
            })
            && obj.opt("animation_data")?.is_none()
        {
            let mesh = geometry(obj.call("evaluated_get", &[graph])?.ptr("data")?)?;
            return Ok((
                Self {
                    object: obj,
                    bindings: vec![],
                    targets: vec![],
                    mute: enabled
                        .into_iter()
                        .filter(|m| m.string("type").as_deref() != Ok("COLLISION"))
                        .collect(),
                },
                mesh,
                vec![],
            ));
        }
        let mesh = geometry(obj.ptr("data")?)?;
        let captured = stack(obj, graph, Mode::Collider)?;
        Ok((
            Self {
                mute: captured.mute,
                object: obj,
                bindings: captured.bindings,
                targets: captured.targets,
            },
            mesh,
            captured.modifiers,
        ))
    }

    /// The caller supplies the current depsgraph after each seek. Both streams
    /// retain modifier order, omitting no-ops exactly as the compiled stack does.
    pub(crate) fn pose(&self, graph: R) -> Result<Pose> {
        let armatures = self
            .bindings
            .iter()
            .map(|(_, binding)| binding.palette(self.object, graph))
            .collect::<Result<_>>()?;
        let mut targets = Vec::with_capacity(self.targets.len());
        for &(target, initial) in &self.targets {
            let evaluated = target.call("evaluated_get", &[graph])?;
            let current = relative_transform(self.object, evaluated, graph)?;
            targets.push(target_motion(initial, current)?);
        }
        Ok(Pose { armatures, targets })
    }
}

// Transform the fixed BVH basis (identity or reflected X) into mesh space.
fn target_motion(initial: Mat4, current: Mat4) -> Result<Mat4> {
    if initial == current {
        return Ok(Mat4::IDENTITY);
    }
    let delta = current * initial.inverse();
    if !delta.is_finite() || delta.determinant() <= 0. {
        return Err("SHRINKWRAP target changed handedness or became singular".into());
    }
    Ok(delta)
}

fn local(id: R) -> Result<()> {
    if id.boolean("is_evaluated")?
        || id.opt("library")?.is_some()
        || id.opt("override_library")?.is_some()
    {
        return Err("collider capture requires original, local data".into());
    }
    Ok(())
}

/// Check the assigned slot of each action, not just active/unmuted F-curves:
/// even an initially disabled modifier can be switched on by a later strip.
fn animation_paths(obj: R) -> Result<Vec<String>> {
    let Some(anim) = obj.opt("animation_data")? else {
        return Ok(Vec::new());
    };
    let mut curves = anim.ptr("drivers")?.items()?;
    let mut append = |owner: R| -> Result<()> {
        if let Some(action) = owner.opt("action")? {
            curves.extend(
                action_fcurves(action, owner.opt("action_slot")?)
                    .ok_or("cannot verify collider action curves")?,
            );
        }
        Ok(())
    };
    append(anim)?;
    for track in anim.ptr("nla_tracks")?.items()? {
        for strip in track.ptr("strips")?.items()? {
            if strip.string("type")? != "CLIP" {
                return Err("unsupported collider NLA strip".into());
            }
            append(strip)?;
        }
    }
    curves.into_iter().map(|c| c.string("data_path")).collect()
}

fn transform_path(path: &str) -> bool {
    matches!(
        path,
        "hide_viewport"
            | "hide_render"
            | "location"
            | "rotation_euler"
            | "rotation_axis_angle"
            | "rotation_quaternion"
            | "rotation_mode"
            | "scale"
            | "delta_location"
            | "delta_rotation_euler"
            | "delta_rotation_quaternion"
            | "delta_scale"
    )
}

fn check_mesh(obj: R) -> Result<()> {
    local(obj)?;
    if obj.string("type")? != "MESH" {
        return Err("collider and SHRINKWRAP target must be meshes".into());
    }
    if obj.opt("parent")?.is_some()
        && !matches!(
            obj.string("parent_type")?.as_str(),
            "OBJECT" | "BONE" | "VERTEX" | "VERTEX_3"
        )
    {
        return Err("implicit parent deformation requires Blender".into());
    }
    let data = obj.ptr("data")?;
    local(data)?;
    if data.boolean("is_editmode")?
        || data.opt("shape_keys")?.is_some()
        || data.opt("animation_data")?.is_some()
    {
        return Err("edited mesh, shape keys or animated mesh data require Blender".into());
    }
    if let Some(path) = animation_paths(obj)?
        .iter()
        .find(|path| !transform_path(path))
    {
        return Err(format!(
            "only collider transform animation is supported: {path}"
        ));
    }
    Ok(())
}

/// Validate each dependency before snapshotting it. A hidden object may be
/// evaluated *only* through this modifier; keep the relation alive in that case.
pub(super) fn can_mute(m: R, kind: &str) -> Result<bool> {
    match kind {
        "ARMATURE" => {
            let Some(rig) = m.opt("object")? else {
                return Ok(true);
            };
            local(rig)?;
            local(rig.ptr("data")?)?;
            Ok(!rig.boolean("hide_viewport")?
                && rig.call_bool("visible_get").unwrap_or(false)
                && animation_paths(rig)
                    .is_ok_and(|paths| !paths.iter().any(|path| path == "hide_viewport")))
        }
        "SHRINKWRAP" => {
            let Some(target) = m.opt("target")? else {
                return Ok(true);
            };
            check_mesh(target)?;
            for modifier in target.ptr("modifiers")?.items()? {
                if modifier.boolean("show_viewport")?
                    && !matches!(
                        modifier.string("type")?.as_str(),
                        "COLLISION" | "WEIGHTED_NORMAL"
                    )
                {
                    return Err("SHRINKWRAP target must have fixed, undeformed geometry".into());
                }
            }
            Ok(!target.boolean("hide_viewport")?
                && target.call_bool("visible_get").unwrap_or(false)
                && !animation_paths(target)?
                    .iter()
                    .any(|path| path == "hide_viewport"))
        }
        _ => Ok(true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn moves_baked_triangles_in_mesh_space() -> Result<()> {
        let mirror = Mat4::from_scale(Vec3::new(-1., 1., 1.));
        let initial = Mat4::from_translation(Vec3::Y) * mirror;
        let current = Mat4::from_rotation_z(0.7) * Mat4::from_translation(Vec3::X) * mirror;
        let vertex = Vec3::new(0.3, 0.6, 0.2);
        let baked = initial.transform_point3(vertex);
        assert_eq!(target_motion(initial, initial)?, Mat4::IDENTITY);
        let moved = target_motion(initial, current)?.transform_point3(baked);
        assert!(moved.distance(current.transform_point3(vertex)) < 1e-6);
        assert!(target_motion(initial, Mat4::IDENTITY).is_err());
        Ok(())
    }
}
