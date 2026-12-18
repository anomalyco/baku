//! Fixed geometry and live pose bindings for a frame-by-frame collider sweep.
use super::{Mode, R, Result, armature, geometry, relative_transform, stack};
use crate::handlers::asset::action_fcurves;
use ba_eval_gpu::{Mesh, Modifier, Pose, TargetSpace};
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
        // Sampling an original linked ID is read-only. Muting its modifiers
        // is an optional speedup reserved for local stacks.
        let editable = obj.opt("library")?.is_none() && obj.opt("override_library")?.is_none();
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
                        .filter(|m| editable && m.string("type").as_deref() != Ok("COLLISION"))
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
                mute: if editable { captured.mute } else { vec![] },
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
            if initial.determinant().is_sign_negative() != current.determinant().is_sign_negative()
            {
                return Err("SHRINKWRAP target changed handedness".into());
            }
            let world = self
                .object
                .call("evaluated_get", &[graph])?
                .matrix("matrix_world")?;
            targets.push(TargetSpace::from_world(
                world,
                evaluated.matrix("matrix_world")?,
            ));
        }
        Ok(Pose { armatures, targets })
    }
}

fn original(id: R) -> Result<()> {
    if id.boolean("is_evaluated")? {
        return Err("collider capture requires original data".into());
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

pub(in crate::handlers::spatial) fn check_mesh(obj: R) -> Result<()> {
    original(obj)?;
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
    original(data)?;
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
            original(rig)?;
            original(rig.ptr("data")?)?;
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
