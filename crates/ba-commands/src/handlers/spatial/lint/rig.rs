//! Opt-in rig checks. Read original datablocks and the flushed depsgraph
//! side by side. Never put a live armature into rest mode or mute modifiers.
mod deformation;
mod weights;

use super::{Bounds, Frame, Hierarchy, Hit, Key};
use crate::handlers::asset::{rna::R, unit_scale_cm};
use blender_sys::BlenderEngine;
use glam::{DMat4, DQuat, DVec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashSet};

struct Report<'a> {
    frame: i64,
    object: &'a str,
    hits: &'a mut Vec<Hit>,
}

impl Report<'_> {
    fn issue(&mut self, kind: &str, error: bool, value: f64, hint: &str, mut details: Value) {
        // Reuse the baseline's optional sub-object identity. Two joints on
        // the same mesh must never mask each other in a sweep or baseline.
        let layer = details["modifier"].as_str().map(String::from).or_else(|| {
            details["bone"]
                .as_str()
                .map(|bone| match details["armature"].as_str() {
                    Some(armature) => json!([armature, bone]).to_string(),
                    None => bone.to_owned(),
                })
        });
        details["fix_hint"] = json!(hint);
        self.hits.push(Hit {
            samples: 1,
            key: Key {
                frame: self.frame,
                objects: vec![self.object.to_owned()],
                kind: kind.into(),
                triangle: None,
                layer,
            },
            value,
            error,
            bounds: Bounds(DVec3::ZERO, DVec3::ZERO),
            probes: vec![],
            details,
        });
    }

    fn scale(&mut self, object: R) -> Result<DMat4, String> {
        let scale = object.array("scale")?;
        let world = object.matrix("matrix_world")?.as_dmat4();
        let axes = [world.x_axis, world.y_axis, world.z_axis].map(|a| a.truncate().length());
        let uneven = |v: &[f64]| {
            let hi = v.iter().copied().fold(0., f64::max);
            v.iter()
                .any(|&x| !x.is_finite() || x <= 0. || hi - x > hi * 1e-5)
        };
        if !world.is_finite()
            || world.determinant() <= 0.
            || uneven(&axes)
            || uneven(&scale.iter().copied().map(f64::from).collect::<Vec<_>>())
        {
            self.issue(
                "rig_scale",
                false,
                1.,
                "Check parent scale and apply scale consistently to the mesh and rig before binding.",
                json!({"scale":scale,"world_axis_lengths":axes}),
            );
        }
        Ok(world)
    }
}

#[derive(Default)]
struct Armature {
    deform: HashSet<String>,
    world: DMat4,
    twists: BTreeMap<String, f64>,
    helpers: Vec<(String, String)>,
    weighted: HashSet<String>,
    bound: bool,
}

fn axial(m: DMat4) -> Option<f64> {
    if !m.is_finite() || m.determinant().abs() < 1e-15 {
        return None;
    }
    let (_, q, _) = m.to_scale_rotation_translation();
    let DQuat { w, y, .. } = if q.w < 0. { -q } else { q };
    // At exactly 180 degrees of swing the twist is undefined.
    (w.hypot(y) > 1e-7).then(|| 2. * y.atan2(w).to_degrees())
}

fn armature(ob: R, metres: f64, report: &mut Report<'_>) -> Result<Armature, String> {
    let world = report.scale(ob)?;
    let mut arm = Armature {
        world,
        ..Default::default()
    };
    if ob.ptr("data")?.string("pose_position")? == "REST" {
        report.issue(
            "rig_rest_mode",
            false,
            1.,
            "Switch the armature to Pose Position before reviewing deformation.",
            json!({}),
        );
    }
    let Some(pose) = ob.opt("pose")? else {
        return Ok(arm);
    };
    for pb in pose.ptr("bones")?.items()? {
        let b = pb.ptr("bone")?;
        let name = b.string("name")?;
        let deform = b.boolean("use_deform")?;
        if deform {
            arm.deform.insert(name.clone());
        }
        let rest = b.matrix("matrix_local")?.as_dmat4();
        let posed = pb.matrix("matrix")?.as_dmat4();
        let length = f64::from(b.num("length")?)
            * world.transform_vector3(rest.y_axis.truncate()).length()
            * metres;
        if !rest.is_finite()
            || !posed.is_finite()
            || !pb.matrix("matrix_basis")?.is_finite()
            || !length.is_finite()
        {
            report.issue(
                "rig_nonfinite_bone",
                true,
                1.,
                "Repair non-finite rest or pose transforms and inspect drivers.",
                json!({"bone":name}),
            );
            continue;
        }
        if length < 1e-4 {
            report.issue(
                "rig_short_bone",
                true,
                1e-4 - length,
                "Move the bone tail at least 0.1 mm from the head.",
                json!({"bone":name,"length_m":length}),
            );
        }
        if !deform {
            continue;
        }
        // Remove inherited motion and the bone's bind orientation, including
        // for constrained/IK bones whose matrix_basis can be identity.
        let mut local = rest.inverse();
        let parent = pb.opt("parent")?;
        if let Some(p) = parent {
            let bind = p.ptr("bone")?.matrix("matrix_local")?.as_dmat4();
            local *= bind * p.matrix("matrix")?.as_dmat4().inverse();
        }
        if let Some(angle) = axial(local * posed) {
            arm.twists.insert(name.clone(), angle);
            if let Some(p) = parent {
                let bind = p.ptr("bone")?.matrix("matrix_local")?.as_dmat4();
                let delta = bind.inverse() * rest;
                // Candidate overlapping, co-axial counter-rotator. Names
                // are arbitrary; require actual skin use before suppression.
                let y = delta.w_axis.y;
                let span = f64::from(p.ptr("bone")?.num("length")?);
                if delta.y_axis.y > 0.98
                    && y >= -0.01 * span
                    && y < 0.99 * span
                    && delta.w_axis.x.hypot(delta.w_axis.z) < 0.1 * span
                {
                    arm.helpers.push((p.string("name")?, name));
                }
            }
        }
    }
    Ok(arm)
}

impl Armature {
    fn check_twists(&self, report: &mut Report<'_>) {
        let mut split = HashSet::new();
        for (parent, child) in &self.helpers {
            if let (Some(a), Some(b)) = (self.twists.get(parent), self.twists.get(child))
                && self.weighted.contains(child)
                && (a * 0.5 + b).abs() <= 5.
            {
                split.insert(parent);
            }
        }
        for (name, &angle) in &self.twists {
            if angle.abs() > 90.00001
                && !split.contains(name)
                && (!self.bound || self.weighted.contains(name))
            {
                report.issue(
                    "rig_twist",
                    false,
                    angle.abs(),
                    "Distribute local Y roll across weighted twist bones or reduce rotation to avoid a candy-wrapper pinch.",
                    json!({"bone":name,"twist_deg":angle,"limit_deg":90}),
                );
            }
        }
    }
}

pub(super) fn check(
    engine: &BlenderEngine,
    params: &Value,
    hierarchy: &Hierarchy,
    selection: &Frame,
    frame: i64,
) -> Result<Vec<Hit>, String> {
    let context = R::context()?;
    let graph = context.call("evaluated_depsgraph_get", &[])?;
    let scene = context.ptr("scene")?;
    let objects = scene.ptr("objects")?;
    let metres = unit_scale_cm(scene) / 100.;
    let mut hits = vec![];
    let mut arms = BTreeMap::new();
    let mut names = BTreeSet::new();
    if let Some(list) = params["objects"].as_array() {
        names.extend(
            list.iter()
                .filter_map(Value::as_str)
                .filter(|n| hierarchy.kind(n) == Some("ARMATURE")),
        );
    } else {
        names.extend(
            hierarchy
                .nodes
                .iter()
                .filter(|(_, n)| n.kind == "ARMATURE")
                .map(|(n, _)| n.as_str()),
        );
    }
    for name in names {
        if let Some(ob) = objects.named(name)? {
            let mut report = Report {
                frame,
                object: name,
                hits: &mut hits,
            };
            arms.insert(
                name.to_owned(),
                armature(ob.call("evaluated_get", &[graph])?, metres, &mut report)?,
            );
        }
    }
    for src in selection.objects.iter().filter(|o| o.kind == "MESH") {
        let name = &src.name;
        let Some(original) = objects.named(name)? else {
            continue;
        };
        let ob = original.call("evaluated_get", &[graph])?;
        let mut targets = vec![];
        let mut skin = vec![];
        let mut report = Report {
            frame,
            object: name,
            hits: &mut hits,
        };
        let mut rigged = false;
        for m in ob.ptr("modifiers")?.items()? {
            if m.string("type")? != "ARMATURE" {
                continue;
            }
            rigged = true;
            let modifier = m.string("name")?;
            let Some(target) = m.opt("object")? else {
                report.issue(
                    "rig_missing_target",
                    true,
                    1.,
                    "Assign an armature object to this modifier or remove the unused modifier.",
                    json!({"modifier":modifier}),
                );
                continue;
            };
            let target_name = target.string("name")?;
            if target.string("type")? != "ARMATURE"
                || hierarchy.kind(&target_name) != Some("ARMATURE")
            {
                report.issue(
                    "rig_missing_target",
                    true,
                    1.,
                    "Relink the modifier to an armature in this scene.",
                    json!({"modifier":modifier,"target":target_name}),
                );
                continue;
            }
            if !arms.contains_key(&target_name) {
                let mut arm_report = Report {
                    frame,
                    object: &target_name,
                    hits: report.hits,
                };
                arms.insert(
                    target_name.clone(),
                    armature(target, metres, &mut arm_report)?,
                );
            }
            let enabled = m.boolean("show_viewport")?;
            if !enabled || !m.boolean("show_render")? {
                report.issue(
                    "rig_disabled",
                    false,
                    1.,
                    "Enable the armature modifier for viewport and render.",
                    json!({"modifier":modifier}),
                );
            }
            if !enabled {
                continue;
            }
            let groups = m.boolean("use_vertex_groups")?;
            let envelopes = m.boolean("use_bone_envelopes")?;
            if !groups && !envelopes {
                report.issue(
                    "rig_no_binding",
                    true,
                    1.,
                    "Enable vertex groups or bone envelopes on the armature modifier.",
                    json!({"modifier":modifier}),
                );
                continue;
            }
            arms.get_mut(&target_name).unwrap().bound = true;
            if groups {
                skin.push(weights::Binding {
                    target: target_name.clone(),
                    modifier: modifier.clone(),
                    mask: m.string("vertex_group")?,
                    inverted: m.boolean("invert_vertex_group")?,
                    envelopes,
                });
            }
            targets.push((modifier, target_name));
        }
        if !rigged {
            continue;
        }
        let world = report.scale(ob)?;
        if targets.is_empty() {
            continue;
        }
        for (modifier, target) in &targets {
            let offset = arms[target].world.inverse() * world;
            if !offset.abs_diff_eq(DMat4::IDENTITY, 1e-5) {
                report.issue(
                    "rig_bind_offset",
                    false,
                    1.,
                    "Verify the relative bind transform before export; apply unintended offsets in rest pose.",
                    json!({"modifier":modifier,"armature":target,"mesh_to_armature":offset.to_cols_array()}),
                );
            }
        }
        let rest = original.ptr("data")?;
        let n = rest.ptr("vertices")?.len()?;
        let weights = weights::read(engine, original, n, &skin, &mut arms, params, &mut report)?;
        deformation::check(rest, ob.ptr("data")?, &weights, params, &mut report)?;
    }
    for (name, arm) in arms {
        arm.check_twists(&mut Report {
            frame,
            object: &name,
            hits: &mut hits,
        });
    }
    Ok(hits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn twist_ignores_swing_wrap_and_invalid_matrices() {
        for (angle, expected) in [(0., 0.), (90., 90.), (140., 140.), (220., -140.)] {
            let rotation =
                DMat4::from_rotation_x(1.3) * DMat4::from_rotation_y(f64::to_radians(angle));
            assert!((axial(rotation).unwrap() - expected).abs() < 1e-8);
        }
        assert!(axial(DMat4::NAN).is_none());
        assert!(axial(DMat4::ZERO).is_none());
        assert!(axial(DMat4::from_rotation_x(std::f64::consts::PI)).is_none());
    }

    #[test]
    fn only_weighted_counter_rotation_splits_twist() {
        let mut arm = Armature::default();
        arm.twists.insert("a".into(), 120.);
        arm.twists.insert("b".into(), -60.);
        arm.helpers.push(("a".into(), "b".into()));
        let mut hits = vec![];
        let mut report = Report {
            frame: 1,
            object: "rig",
            hits: &mut hits,
        };
        arm.check_twists(&mut report);
        assert_eq!(report.hits.len(), 1);
        arm.weighted.insert("b".into());
        arm.check_twists(&mut report);
        assert_eq!(report.hits.len(), 1);
    }
}
