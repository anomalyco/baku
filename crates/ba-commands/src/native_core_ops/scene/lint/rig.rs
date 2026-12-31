//! Opt-in rig checks. Read the authored datablocks and the evaluated
//! modifier stack side by side. Never put an armature into rest mode or
//! mute modifiers.
mod deformation;
mod weights;

use super::geometry::Bounds;
use super::mesh::Sweep;
use super::pose::{self, driven, skeleton};
use super::selection::Entry;
use super::{Hit, Key, matrix, selection};
use crate::native_core_ops::geom::{self, ObjectInfo};
use ba_data_abi::blend::Value as Record;
use ba_core::dom::{Kind, NativeEngine};
use ba_core::engine_abi::CommandError;
use glam::{DMat4, DQuat, DVec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

pub(crate) const MAX_INFLUENCES: u64 = 4;
pub(crate) const MAX_EDGE_STRAIN: f64 = 1.65;
pub(crate) const MAX_AREA_RATIO: f64 = 2.2;

const DEFORM_GROUPS: i64 = 1;
const DEFORM_ENVELOPES: i64 = 2;
const DEFORM_INVERT_GROUP: i64 = 1 << 4;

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

    // `scale` is the object's own, as the frame evaluates it like the matrix.
    fn scale(&mut self, object: &ObjectInfo, scale: [f64; 3]) -> DMat4 {
        let world = matrix(&object.matrix_world);
        let axes = [world.x_axis, world.y_axis, world.z_axis].map(|a| a.truncate().length());
        let uneven = |v: &[f64]| {
            let hi = v.iter().copied().fold(0., f64::max);
            v.iter()
                .any(|&x| !x.is_finite() || x <= 0. || hi - x > hi * 1e-5)
        };
        if !world.is_finite() || world.determinant() <= 0. || uneven(&axes) || uneven(&scale) {
            self.issue(
                "rig_scale",
                false,
                1.,
                "Check parent scale and apply scale consistently to the mesh and rig before binding.",
                json!({"scale":scale,"world_axis_lengths":axes}),
            );
        }
        world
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

// A bone's turn about its own length since rest, without what it inherits:
// the parent's motion and the bone's bind orientation are taken out, also
// for a bone whose own channel is identity.
fn twist(bones: &[pose::Bone], index: usize) -> Option<f64> {
    let bone = &bones[index];
    let mut local = bone.rest.inverse();
    if let Some(parent) = bone.parent.map(|parent| &bones[parent]) {
        local *= parent.rest * parent.posed.inverse();
    }
    axial(local * bone.posed)
}

// An object's own scale at the frame the scene is at. Only animation or a
// driver moves it off what the document holds, and only then is the engine
// asked to sample it; a channel that samples to no number stays none.
fn local_scale(engine: &NativeEngine, object: &Entry) -> [f64; 3] {
    let animated = engine
        .document()
        .get(object.old)
        .is_some_and(|record| record.ptr("adt") != 0);
    let sampled = animated
        .then(|| engine.object_inspect(&object.info.name).ok())
        .flatten();
    match sampled
        .as_ref()
        .and_then(|detail| detail["transform"]["scale"].as_array())
    {
        Some(values) if values.len() == 3 => {
            std::array::from_fn(|axis| values[axis].as_f64().unwrap_or(f64::NAN))
        }
        _ => object.info.scale,
    }
}

// Poses `bones` as the scene evaluates the armature object at its frame, or
// says why it cannot. Either every bone takes its evaluated matrix or none.
fn evaluated(
    engine: &NativeEngine,
    object: &Entry,
    bones: &mut [pose::Bone],
) -> Result<(), String> {
    let handle = engine
        .items(Kind::Object)
        .into_iter()
        .find(|handle| handle.old() == object.old)
        .ok_or("the armature object is not in the document")?;
    let pose = engine
        .evaluated_bone_matrices(handle)
        .map_err(|error| error.message)?;
    let matrices: HashMap<&str, DMat4> = pose
        .bones
        .iter()
        .map(|bone| (bone.name.as_str(), bone.matrix.as_dmat4()))
        .collect();
    if let Some(bone) = bones
        .iter()
        .find(|bone| !matrices.contains_key(bone.name.as_str()))
    {
        return Err(format!("bone '{}' was not evaluated", bone.name));
    }
    for bone in bones {
        bone.posed = matrices[bone.name.as_str()];
        bone.solved = true;
    }
    Ok(())
}

fn armature(
    engine: &NativeEngine,
    record: Record<'_>,
    object: &Entry,
    metres: f64,
    report: &mut Report<'_>,
) -> Armature {
    let file = engine.document();
    let world = report.scale(&object.info, local_scale(engine, object));
    let mut arm = Armature {
        world,
        ..Default::default()
    };
    let Some(mut bones) = skeleton(file, record) else {
        return arm;
    };
    if bones.rest_position {
        report.issue(
            "rig_rest_mode",
            false,
            1.,
            "Switch the armature to Pose Position before reviewing deformation.",
            json!({}),
        );
    }
    // The stored channels are the pose only while nothing else moves the
    // bones. When an action, a driver or a constraint does, or a bone takes
    // its parent's scale in a way the stored pose is not composed for, the
    // pose is the one the scene evaluates at this frame. Where that cannot
    // be solved, twist is left unjudged rather than judged on a pose the
    // scene does not have: for the whole rig when it is animated or
    // constrained, else for the bones with such a scale inheritance.
    let mut driven = (!bones.rest_position).then(|| driven(record)).flatten();
    let inherited: Vec<String> = bones
        .bones
        .iter()
        .filter(|bone| bone.deform && !bone.solved)
        .map(|bone| bone.name.clone())
        .collect();
    if driven.is_some() || !inherited.is_empty() {
        match evaluated(engine, object, &mut bones.bones) {
            Ok(()) => driven = None,
            Err(reason) => {
                let constrained = driven
                    .as_ref()
                    .map_or(&[][..], |d| d.constrained.as_slice());
                report.issue(
                    "rig_pose_unsolved",
                    false,
                    1.,
                    "Bone twist was not checked: the pose that an action, a driver, a bone constraint or a scale inheritance mode gives this rig could not be evaluated. Review the twist of its bones at this frame, or bake the pose into the bones.",
                    json!({
                        "animated":driven.as_ref().is_some_and(|d| d.animated),
                        "constrained_bones":constrained,
                        "scale_inheritance_bones":inherited,
                        "reason":reason,
                        "skipped":["rig_twist"]
                    }),
                );
            }
        }
    }
    for (index, b) in bones.bones.iter().enumerate() {
        let name = b.name.clone();
        if b.deform {
            arm.deform.insert(name.clone());
        }
        let (rest, posed) = (b.rest, b.posed);
        let length = b.length * world.transform_vector3(rest.y_axis.truncate()).length() * metres;
        if !rest.is_finite() || !posed.is_finite() || !b.basis.is_finite() || !length.is_finite() {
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
        if !b.deform || !b.solved || driven.is_some() {
            continue;
        }
        if let Some(angle) = twist(&bones.bones, index) {
            arm.twists.insert(name.clone(), angle);
            if let Some(p) = b.parent.map(|parent| &bones.bones[parent]) {
                let delta = p.rest.inverse() * rest;
                // Candidate overlapping, co-axial counter-rotator. Names
                // are arbitrary; require actual skin use before suppression.
                let y = delta.w_axis.y;
                let span = p.length;
                if delta.y_axis.y > 0.98
                    && y >= -0.01 * span
                    && y < 0.99 * span
                    && delta.w_axis.x.hypot(delta.w_axis.z) < 0.1 * span
                {
                    arm.helpers.push((p.name.clone(), name));
                }
            }
        }
    }
    arm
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

/// The rig findings of one pose: armatures first, then each selected mesh
/// with an armature modifier, then twists once the skins are known.
pub(super) fn check(
    engine: &NativeEngine,
    params: &Value,
    objects: &[Entry],
    selection: &[Entry],
    surfaces: &HashMap<&str, &geom::Surface>,
    sweep: &mut Sweep,
    frame: i64,
) -> Result<Vec<Hit>, CommandError> {
    let file = engine.document();
    let metres = selection::metres(engine);
    // By name, each the object the scene holds.
    let scene: HashMap<&str, &Entry> = objects
        .iter()
        .filter(|o| o.info.in_scene)
        .map(|o| (o.info.name.as_str(), o))
        .collect();
    let is_armature = |name: &str| scene.get(name).is_some_and(|o| o.info.kind == "ARMATURE");
    let mut hits = vec![];
    let mut arms = BTreeMap::new();
    let mut names = BTreeSet::new();
    if let Some(list) = params["objects"].as_array() {
        names.extend(
            list.iter()
                .filter_map(Value::as_str)
                .filter(|n| is_armature(n)),
        );
    } else {
        names.extend(scene.keys().copied().filter(|n| is_armature(n)));
    }
    for name in names {
        if let Some(record) = file.get(scene[name].old) {
            let mut report = Report {
                frame,
                object: name,
                hits: &mut hits,
            };
            arms.insert(
                name.to_owned(),
                armature(engine, record, scene[name], metres, &mut report),
            );
        }
    }
    for src in selection.iter().filter(|o| o.info.kind == "MESH") {
        let name = &src.info.name;
        let Some(object) = file.object(src.old) else {
            continue;
        };
        let mut targets = vec![];
        let mut skin = vec![];
        let mut report = Report {
            frame,
            object: name,
            hits: &mut hits,
        };
        let mut rigged = false;
        for m in object.modifiers.iter().filter(|m| m.kind == "ARMATURE") {
            rigged = true;
            let modifier = m.name.clone();
            let raw = file.get(m.old);
            let Some(target) = m.target.and_then(|old| file.object(old)) else {
                report.issue(
                    "rig_missing_target",
                    true,
                    1.,
                    "Assign an armature object to this modifier or remove the unused modifier.",
                    json!({"modifier":modifier}),
                );
                continue;
            };
            let target_name = target.name.clone();
            if target.kind != "ARMATURE" || !is_armature(&target_name) {
                report.issue(
                    "rig_missing_target",
                    true,
                    1.,
                    "Relink the modifier to an armature in this scene.",
                    json!({"modifier":modifier,"target":target_name}),
                );
                continue;
            }
            if !arms.contains_key(&target_name)
                && let Some(record) = file.get(target.old)
            {
                let mut arm_report = Report {
                    frame,
                    object: &target_name,
                    hits: report.hits,
                };
                arms.insert(
                    target_name.clone(),
                    armature(
                        engine,
                        record,
                        scene[target_name.as_str()],
                        metres,
                        &mut arm_report,
                    ),
                );
            }
            if !m.show_viewport || !m.show_render {
                report.issue(
                    "rig_disabled",
                    false,
                    1.,
                    "Enable the armature modifier for viewport and render.",
                    json!({"modifier":modifier}),
                );
            }
            if !m.show_viewport {
                continue;
            }
            let flags = raw.map_or(0, |raw| raw.int("deformflag"));
            let groups = flags & DEFORM_GROUPS != 0;
            let envelopes = flags & DEFORM_ENVELOPES != 0;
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
            let Some(arm) = arms.get_mut(&target_name) else {
                continue;
            };
            arm.bound = true;
            if groups {
                skin.push(weights::Binding {
                    target: target_name.clone(),
                    modifier: modifier.clone(),
                    mask: raw.map_or_else(String::new, |raw| raw.string("defgrp_name").to_owned()),
                    inverted: flags & DEFORM_INVERT_GROUP != 0,
                    envelopes,
                });
            }
            targets.push((modifier, target_name));
        }
        if !rigged {
            continue;
        }
        let world = report.scale(&src.info, local_scale(engine, src));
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
        let Some(authored) = sweep.authored(file, object.data) else {
            continue;
        };
        // The object itself, not another one of its name.
        let Some(handle) = engine
            .items(Kind::Object)
            .into_iter()
            .find(|handle| handle.old() == src.old)
        else {
            continue;
        };
        let weights = weights::read(
            engine,
            handle,
            &authored.mesh,
            &skin,
            &mut arms,
            params,
            &mut report,
        )?;
        if let Some(surface) = surfaces.get(name.as_str()) {
            deformation::check(&authored, surface, &weights, params, &mut report);
        }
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

    #[test]
    fn strain_is_measured_against_the_authored_mesh() {
        use crate::native_core_ops::geom::{author, capture};
        use crate::native_core_ops::testkit::Harness;
        let mut h = Harness::empty();
        author::create_mesh_object(&mut h.engine, "Skin", &author::cube(1.), None).unwrap();
        let file = h.engine.document();
        let data = file.objects().find(|o| o.name == "Skin").unwrap().data;
        let authored = Sweep::new(vec![], false).authored(file, data).unwrap();
        let rest = capture::surface(&h.engine, "Skin").unwrap();
        let run = |posed: &geom::Surface, params: Value| {
            let mut hits = vec![];
            let mut report = Report {
                frame: 1,
                object: "Skin",
                hits: &mut hits,
            };
            let weights = weights::Weights::default();
            deformation::check(&authored, posed, &weights, &params, &mut report);
            hits
        };
        let kinds = |hits: &[Hit]| hits.iter().map(|h| h.key.kind.clone()).collect::<Vec<_>>();
        assert!(run(&rest, json!({})).is_empty());

        // The lid lifted by a unit doubles the eight upright edges; the side
        // triangles double in area, which is still within 2.2.
        let mut tall = rest.clone();
        for p in tall.local_positions.iter_mut().filter(|p| p[2] > 0.) {
            p[2] = 3.;
        }
        let hits = run(&tall, json!({}));
        assert_eq!(kinds(&hits), ["rig_edge_stretch"]);
        let row = &hits[0].details;
        assert_eq!(
            (row["ratio"].clone(), row["limit"].clone()),
            (json!(2.), json!(1.65))
        );
        assert_eq!(
            (row["count"].clone(), row["bone"].clone()),
            (json!(8), Value::Null)
        );
        assert!(hits[0].error && hits[0].value == 2.);
        assert!(!row["fix_hint"].as_str().unwrap().is_empty());
        assert!(run(&tall, json!({"rig_max_edge_strain": 2.})).is_empty());
        assert_eq!(
            kinds(&run(&tall, json!({"rig_max_area_ratio": 1.5}))),
            ["rig_edge_stretch", "rig_area_expansion"]
        );

        // Pressed nearly flat, edges and areas fall under their lower limits.
        let mut flat = rest.clone();
        for p in flat.local_positions.iter_mut().filter(|p| p[2] > 0.) {
            p[2] = -0.9;
        }
        let hits = run(&flat, json!({}));
        assert_eq!(kinds(&hits), ["rig_edge_compression", "rig_area_collapse"]);
        assert!((hits[0].details["ratio"].as_f64().unwrap() - 0.05).abs() < 1e-6);
        assert!((hits[0].value - 0.95).abs() < 1e-6 && hits[0].error);
        assert_eq!(hits[0].details["limit"], 0.45);
        assert_eq!(
            kinds(&run(
                &flat,
                json!({"rig_min_edge_ratio": 0.01, "rig_min_area_ratio": 0.01})
            )),
            Vec::<String>::new()
        );

        // A lid pushed through the floor turns the sides inside out.
        let mut inverted = rest.clone();
        for p in inverted.local_positions.iter_mut().filter(|p| p[2] > 0.) {
            p[2] = -3.;
        }
        assert!(kinds(&run(&inverted, json!({}))).contains(&"rig_local_inversion".to_owned()));

        // Without the authored vertices there is nothing to compare.
        let mut split = rest.clone();
        split.local_positions.push([0.; 3]);
        split.positions.push([0.; 3]);
        let hits = run(&split, json!({}));
        assert_eq!(kinds(&hits), ["rig_topology_changed"]);
        assert_eq!(
            hits[0].details,
            json!({"rest_vertices":8,"posed_vertices":9,"fix_hint":hits[0].details["fix_hint"]})
        );
    }

    #[test]
    fn a_quad_keeps_its_rest_diagonal_when_it_folds() {
        use crate::native_core_ops::geom::{author, capture};
        use crate::native_core_ops::testkit::Harness;
        let mut h = Harness::empty();
        let sheet = author::from_polygons(
            &[[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            &[vec![0, 1, 2, 3]],
        );
        author::create_mesh_object(&mut h.engine, "Sheet", &sheet, None).unwrap();
        let file = h.engine.document();
        let data = file.objects().find(|o| o.name == "Sheet").unwrap().data;
        let authored = Sweep::new(vec![], false).authored(file, data).unwrap();
        let rest = capture::surface(&h.engine, "Sheet").unwrap();
        assert_eq!(rest.triangles, [[0, 1, 2], [0, 2, 3]]);
        // The last corner folds over the diagonal, and evaluation splits the
        // folded quad along its other one.
        let mut folded = rest.clone();
        folded.local_positions[3] = [1.1, -0.1, 0.];
        folded.triangles = vec![[0, 1, 3], [1, 2, 3]];
        let mut hits = vec![];
        let mut report = Report {
            frame: 1,
            object: "Sheet",
            hits: &mut hits,
        };
        let weights = weights::Weights::default();
        deformation::check(&authored, &folded, &weights, &json!({}), &mut report);
        let fold = hits
            .iter()
            .find(|hit| hit.key.kind == "rig_local_inversion")
            .expect("the fold-over");
        assert_eq!(fold.details["edge"], json!([0, 2]));
        assert_eq!(fold.details["triangles"], json!([[0, 1, 2], [0, 2, 3]]));
        // Triangles that are no split of the polygon are no correspondence.
        let mut doubled = rest.clone();
        doubled.local_positions[3] = [0., 2., 0.];
        doubled.triangles = vec![[0, 1, 2], [0, 1, 2]];
        hits.clear();
        let mut report = Report {
            frame: 1,
            object: "Sheet",
            hits: &mut hits,
        };
        deformation::check(&authored, &doubled, &weights, &json!({}), &mut report);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].key.kind, "rig_topology_changed");
    }

    #[test]
    fn a_hinge_twists_against_the_parent_it_does_not_follow() {
        use pose::tests::{posed, record};
        let turned = [("Upper", [0.; 3], [0., 2.1, 0.], [1.; 3])];
        let angle = f64::from(2.1f32).to_degrees();
        let mut records = vec![
            record("Upper", None, [0., 0., 0.]),
            record("Lower", Some(0), [0., 0., 1.]),
        ];
        // Carried round by its parent, the lower bone has no twist of its own.
        let bones = posed(&records, &turned);
        assert!((twist(&bones, 0).unwrap() - angle).abs() < 1e-6);
        assert!(twist(&bones, 1).unwrap().abs() < 1e-6);
        // Left behind as a hinge, it is twisted back by what the parent turned.
        records[1].flag = 1 << 9;
        let bones = posed(&records, &turned);
        assert!((twist(&bones, 1).unwrap() + angle).abs() < 1e-6);
    }
}
