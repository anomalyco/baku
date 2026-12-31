//! The camera object's own transform: the space its location and rotation are in, the
//! animation and constraints that would replace a fit, and writing one.

use super::pose::{Deltas, Local, M3, euler_to_mat3, local_transform, m3_mul};
use crate::native_core_ops::geom::author::{Handle, object_handle};
use crate::native_core_ops::geom::capture;
use crate::native_core_ops::geom::math::{M4, V3, identity, invert, mat_mul};
use crate::native_core_ops::support::{invalid_state, shim};
use ba_data_abi::blend::Value;
use ba_data_abi::blend::rig::{Action, AnimData};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::CommandError;
use serde_json::json;

/// Parent types that place a child by the parent object's own matrix (object and armature
/// deform); a bone or vertex parent adds a matrix of its own.
const PARENT_OBJECT: [i64; 2] = [0, 4];
/// An F-curve that is muted, or a driver that is muted or disabled, sets nothing.
const FCURVE_MUTED: i64 = 1 << 4;
const FCURVE_DISABLED: i64 = 1 << 10;

/// A camera object's local transform at the frame it was read at.
pub(super) struct Own {
    name: String,
    /// World space to the space the object's location and rotation are in: the inverse of
    /// what its parent contributes.
    to_parent: M4,
    pub(super) mode: String,
    deltas: Deltas,
}

fn quat_to_mat3(q: [f64; 4]) -> M3 {
    let l = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !(l > 1e-300 && l.is_finite()) {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let [w, x, y, z] = q.map(|v| v / l);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

fn axis_angle_to_mat3(axis: V3, angle: f64) -> M3 {
    let l = axis.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !(l > 1e-300 && l.is_finite()) {
        return quat_to_mat3([1.0, 0.0, 0.0, 0.0]);
    }
    let (s, c) = (0.5 * angle).sin_cos();
    quat_to_mat3([c, axis[0] / l * s, axis[1] / l * s, axis[2] / l * s])
}

fn floats<const N: usize>(record: Value<'_>, key: &str) -> [f64; N] {
    record.floats::<N>(key).map(f64::from)
}

/// The delta transform the file holds. A delta scale of zero (a file from before delta
/// scales) and a delta quaternion of zero length stand for none.
fn stored_deltas(record: Value<'_>) -> (Deltas, V3) {
    let quaternion = floats::<4>(record, "dquat");
    let scale = floats::<3>(record, "dscale");
    (
        Deltas {
            location: floats(record, "dloc"),
            rotation_euler: floats(record, "drot"),
            rotation_quaternion: if quaternion.iter().any(|v| *v != 0.0) {
                quaternion
            } else {
                [1.0, 0.0, 0.0, 0.0]
            },
        },
        if scale == [0.0; 3] { [1.0; 3] } else { scale },
    )
}

/// What an object-parented child's own transform is in: the parent's evaluated world
/// matrix times the child's parent inverse. None for another kind of parent.
fn parent_space(engine: &NativeEngine, record: Value<'_>) -> Result<Option<M4>, CommandError> {
    let Some(parent) = engine.document().get(record.ptr("parent")) else {
        return Ok(Some(identity()));
    };
    if !PARENT_OBJECT.contains(&(record.int("partype") & 15)) {
        return Ok(None);
    }
    // An object is read by its name, which may stand for another than this parent.
    if object_handle(engine, parent.id_name())
        .map(|named| named.old())
        .ok()
        != Some(parent.old())
    {
        return Ok(None);
    }
    let world = capture::object(engine, parent.id_name())?.matrix_world;
    let stored = floats::<16>(record, "parentinv");
    // A parent inverse that was never set is stored as zeros and stands for none.
    let inverse = if stored == [0.0; 16] {
        identity()
    } else {
        let mut m = identity();
        for (r, row) in m.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = stored[c * 4 + r];
            }
        }
        m
    };
    Ok(Some(mat_mul(&world, &inverse)))
}

/// The object's local matrix at the frame the scene stands at: its evaluated location,
/// Euler rotation and scale, with the stored quaternion or axis and angle (which the engine
/// does not report evaluated) and the stored deltas.
fn basis(
    engine: &NativeEngine,
    name: &str,
    record: Value<'_>,
    mode: &str,
) -> Result<M4, CommandError> {
    let inspected = engine.object_inspect_at(name, None, true).map_err(shim)?;
    let evaluated = |key: &str, stored: V3| {
        let values: Vec<f64> = inspected["transform"][key]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(serde_json::Value::as_f64)
            .collect();
        <V3>::try_from(values).unwrap_or(stored)
    };
    let size_key = if record.field("scale").is_some() {
        "scale"
    } else {
        "size"
    };
    let location = evaluated("location", floats(record, "loc"));
    let size = evaluated("scale", floats(record, size_key));
    let (deltas, delta_size) = stored_deltas(record);
    let (own, delta) = match mode {
        "QUATERNION" => (
            quat_to_mat3(floats(record, "quat")),
            quat_to_mat3(deltas.rotation_quaternion),
        ),
        "AXIS_ANGLE" => (
            axis_angle_to_mat3(
                floats(record, "rotAxis"),
                f64::from(record.float("rotAngle")),
            ),
            axis_angle_to_mat3(
                floats(record, "drotAxis"),
                f64::from(record.float("drotAngle")),
            ),
        ),
        euler => (
            euler_to_mat3(evaluated("rotation_euler", floats(record, "rot")), euler),
            euler_to_mat3(deltas.rotation_euler, euler),
        ),
    };
    let rotation = m3_mul(&delta, &own);
    let mut basis = identity();
    for r in 0..3 {
        for c in 0..3 {
            basis[r][c] = rotation[r][c] * size[c] * delta_size[c];
        }
        basis[r][3] = location[r] + deltas.location[r];
    }
    Ok(basis)
}

impl Own {
    /// Reads the camera named `camera` where the scene stands; `world` is its evaluated
    /// world matrix there.
    ///
    /// The space of its own transform comes from its parent, so keys and drivers on the
    /// camera itself play no part. Only under a bone or vertex parent, whose matrix the
    /// engine does not expose, is it what the camera's local matrix leaves of `world`.
    pub(super) fn read(
        engine: &NativeEngine,
        camera: &str,
        world: &M4,
    ) -> Result<Self, CommandError> {
        let object = object_handle(engine, camera)?;
        let record = engine.value(object).map_err(shim)?;
        let mode = engine
            .get_json(object, "rotation_mode")
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_else(|| "XYZ".into());
        let singular = |what: &str| {
            invalid_state(format!(
                "Camera '{camera}' has {what} with a singular world matrix (zero scale)"
            ))
        };
        let to_parent = match parent_space(engine, record)? {
            Some(space) => invert(&space).ok_or_else(|| singular("a parent"))?,
            None => mat_mul(
                &basis(engine, camera, record, &mode)?,
                &invert(world).ok_or_else(|| singular("a camera object"))?,
            ),
        };
        Ok(Own {
            name: camera.to_string(),
            to_parent,
            mode,
            deltas: stored_deltas(record).0,
        })
    }

    /// The object's own location and rotation once its world matrix is `world`.
    pub(super) fn local(&self, world: &M4) -> Local {
        local_transform(&self.to_parent, world, &self.mode, &self.deltas)
    }

    /// Names of the object's constraints, which recompute its transform.
    pub(super) fn constraints(&self, engine: &NativeEngine) -> Vec<String> {
        object_handle(engine, &self.name)
            .ok()
            .and_then(|object| engine.value(object).ok())
            .map_or_else(Vec::new, |record| {
                record
                    .list("constraints")
                    .map(|c| c.string("name").to_string())
                    .collect()
            })
    }

    pub(super) fn set_location(
        &self,
        engine: &mut NativeEngine,
        location: V3,
    ) -> Result<(), CommandError> {
        let object = object_handle(engine, &self.name)?;
        engine
            .set_json(object, "location", json!(location))
            .map_err(shim)
    }

    /// Writes the solved location and rotation.
    pub(super) fn set_pose(
        &self,
        engine: &mut NativeEngine,
        local: &Local,
    ) -> Result<(), CommandError> {
        self.set_location(engine, local.location)?;
        let (property, value) = &local.rotation;
        let object = object_handle(engine, &self.name)?;
        let written = engine.set_json(object, property, json!(value));
        if *property == "rotation_axis_angle" && written.is_err() {
            // The engine takes Euler angles and quaternions only.
            return Err(invalid_state(format!(
                "Camera '{}' uses rotation_mode AXIS_ANGLE, which a solved pose cannot be written to",
                self.name
            ))
            .with_hint("Set the camera's rotation_mode to QUATERNION or an Euler order and apply again, or use the reported matrix_world."));
        }
        written.map_err(shim)
    }

    /// Writes the camera data's focal length or orthographic scale, within what the
    /// property accepts.
    pub(super) fn set_optics(
        &self,
        engine: &mut NativeEngine,
        property: &str,
        value: f64,
    ) -> Result<(), CommandError> {
        let object = object_handle(engine, &self.name)?;
        let data = engine
            .ptr(object, "data")
            .map_err(shim)?
            .ok_or_else(|| invalid_state("The camera object has no camera data"))?;
        let least = if property == "lens" { 1.0 } else { 1e-6 };
        engine
            .set_json(
                data,
                property,
                json!(value.clamp(least, f64::from(f32::MAX))),
            )
            .map_err(shim)
    }

    /// Channels among `object_props` (on the object) and `data_props` (on its camera data)
    /// that animation sets on every frame change: F-curves of the actions it plays and
    /// drivers, as "path[index] F-curve" or "path[index] driver".
    pub(super) fn animated(
        &self,
        engine: &NativeEngine,
        object_props: &[&str],
        data_props: &[&str],
    ) -> Vec<String> {
        let Ok(object) = object_handle(engine, &self.name) else {
            return Vec::new();
        };
        let mut out = animated_channels(engine, object, object_props);
        if !data_props.is_empty()
            && let Ok(Some(data)) = engine.ptr(object, "data")
        {
            out.extend(animated_channels(engine, data, data_props));
        }
        out
    }
}

/// The unmuted F-curves of `action` among `props` that the slot `slot` plays. An action
/// from before slots has no layers, and all of its curves play.
fn action_channels(action: &Action, slot: i32, props: &[&str], out: &mut Vec<String>) {
    let layered = action.slot_fcurves(slot);
    let curves: Vec<_> = if action.layers.is_empty() {
        action.fcurves.iter().collect()
    } else {
        layered.collect()
    };
    for curve in curves {
        let channel = format!("{}[{}] F-curve", curve.rna_path, curve.array_index);
        if i64::from(curve.flag) & FCURVE_MUTED == 0
            && props.contains(&curve.rna_path.as_str())
            && !out.contains(&channel)
        {
            out.push(channel);
        }
    }
}

/// The actions `animation` plays with their slots: the active one, then every strip's.
fn played(animation: &AnimData) -> Vec<(u64, i32)> {
    let mut out = vec![(animation.action, animation.slot_handle)];
    for strip in animation.tracks.iter().flat_map(|track| &track.strips) {
        if !out.contains(&(strip.action, strip.slot_handle)) {
            out.push((strip.action, strip.slot_handle));
        }
    }
    out.retain(|(action, _)| *action != 0);
    out
}

fn animated_channels(engine: &NativeEngine, owner: Handle, props: &[&str]) -> Vec<String> {
    let Ok(owner) = engine.value(owner) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(animation) = ba_data_abi::blend::rig::anim_data(owner) {
        let played = played(&animation);
        if !played.is_empty() {
            for action in engine.document().actions() {
                for (_, slot) in played.iter().filter(|(old, _)| *old == action.old) {
                    action_channels(&action, *slot, props, &mut out);
                }
            }
        }
    }
    for driver in owner
        .follow("adt")
        .into_iter()
        .flat_map(|a| a.list("drivers"))
    {
        let path = driver.string(if driver.field("rna_path").is_some() {
            "rna_path"
        } else {
            "rna_path_ptr"
        });
        if driver.int("flag") & (FCURVE_MUTED | FCURVE_DISABLED) == 0 && props.contains(&path) {
            out.push(format!("{path}[{}] driver", driver.int("array_index")));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::geom::author;
    use crate::native_core_ops::testkit::Harness;
    use ba_data_abi::blend::rig::{FCurve, NlaStrip, NlaTrack};

    fn curve(path: &str, index: i32, flag: i32) -> FCurve {
        FCurve {
            rna_path: path.into(),
            array_index: index,
            flag,
            ..FCurve::default()
        }
    }

    /// An action as a file from before action slots holds it: curves and no layers.
    fn unlayered(curves: Vec<FCurve>) -> Action {
        Action {
            old: 0x10,
            name: "Move".into(),
            frame_start: 0.0,
            frame_end: 0.0,
            idroot: 0,
            fcurves: curves,
            slots: Vec::new(),
            layers: Vec::new(),
        }
    }

    #[test]
    fn the_curves_of_an_action_without_layers_all_play() {
        let action = unlayered(vec![
            curve("location", 1, 0),
            curve("location", 1, 0),
            curve("location", 2, FCURVE_MUTED as i32),
            curve("scale", 0, 0),
            curve("lens", 0, 0),
        ]);
        let mut out = Vec::new();
        action_channels(&action, 0, &["location", "lens"], &mut out);
        assert_eq!(out, ["location[1] F-curve", "lens[0] F-curve"]);
        // Whatever slot the animation names: such an action has none.
        let mut other = Vec::new();
        action_channels(&action, 7, &["location", "lens"], &mut other);
        assert_eq!(other, out);
    }

    #[test]
    fn strips_play_their_actions_too() {
        let strip = |action, slot_handle| NlaStrip {
            action,
            slot_handle,
            ..NlaStrip::default()
        };
        let animation = AnimData {
            action: 0,
            slot_handle: 3,
            tracks: vec![NlaTrack {
                flags: 0,
                strips: vec![strip(0x10, 1), strip(0, 2), strip(0x10, 1), strip(0x20, 4)],
            }],
            ..AnimData::default()
        };
        assert_eq!(played(&animation), [(0x10, 1), (0x20, 4)]);
        let active = AnimData {
            action: 0x30,
            slot_handle: 3,
            ..AnimData::default()
        };
        assert_eq!(played(&active), [(0x30, 3)]);
        assert!(played(&AnimData::default()).is_empty());
    }

    #[test]
    fn the_local_matrix_and_the_parent_agree_on_the_cameras_space() {
        let mut h = Harness::factory();
        let rig = h.engine.create_object("Rig", None).unwrap();
        for (path, value) in [
            ("location", [1.0, -2.0, 0.5]),
            ("rotation_euler", [0.2, -0.3, 0.9]),
            ("scale", [2.0, 1.5, 0.5]),
        ] {
            h.engine.set_json(rig, path, json!(value)).unwrap();
        }
        let camera = author::object_handle(&h.engine, "Camera").unwrap();
        h.engine.set_ptr(camera, "parent", Some(rig)).unwrap();
        // A parent inverse that turns a quarter about Z and moves: column by column.
        let inverse = [
            0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, -1.5, 2.0, 1.0,
        ];
        h.engine
            .set_json(camera, "matrix_parent_inverse", json!(inverse))
            .unwrap();
        for (path, value) in [
            ("delta_location", [0.4, 0.1, -0.2]),
            ("delta_rotation_euler", [0.1, 0.0, -0.3]),
            ("delta_scale", [1.0, 2.0, 1.0]),
        ] {
            h.engine.set_json(camera, path, json!(value)).unwrap();
        }
        // Keys at this frame and the next: the stored values are the next frame's.
        let frame = h.engine.frame();
        for (at, location, rotation) in [
            (frame + 10, [3.0, 1.0, 8.0], [0.5, 0.2, -0.4]),
            (frame, [0.5, -1.0, 6.0], [0.1, -0.2, 0.3]),
        ] {
            h.engine
                .set_json(camera, "location", json!(location))
                .unwrap();
            h.engine
                .set_json(camera, "rotation_euler", json!(rotation))
                .unwrap();
            for path in ["location", "rotation_euler"] {
                h.engine
                    .keyframe_insert(camera, path, -1, Some(f64::from(at)))
                    .unwrap();
            }
        }
        h.engine
            .set_json(camera, "location", json!([9.0, 9.0, 9.0]))
            .unwrap();
        h.engine.frame_set(frame).unwrap();
        let record = h.engine.value(camera).unwrap();
        let world = capture::camera(&h.engine, None).unwrap().matrix_world;
        let by_parent = invert(&parent_space(&h.engine, record).unwrap().unwrap()).unwrap();
        let by_basis = mat_mul(
            &basis(&h.engine, "Camera", record, "XYZ").unwrap(),
            &invert(&world).unwrap(),
        );
        for r in 0..4 {
            for c in 0..4 {
                assert!(
                    (by_parent[r][c] - by_basis[r][c]).abs() < 1e-4,
                    "{by_parent:?} vs {by_basis:?}"
                );
            }
        }
    }

    #[test]
    fn missing_delta_values_stand_for_none() {
        let h = Harness::factory();
        let camera = author::object_handle(&h.engine, "Camera").unwrap();
        let (deltas, scale) = stored_deltas(h.engine.value(camera).unwrap());
        assert_eq!(scale, [1.0; 3]);
        assert_eq!(deltas.rotation_quaternion, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(quat_to_mat3([0.0; 4]), quat_to_mat3([1.0, 0.0, 0.0, 0.0]));
        assert_eq!(
            axis_angle_to_mat3([0.0; 3], 1.0),
            quat_to_mat3([1.0, 0.0, 0.0, 0.0])
        );
        assert_eq!(
            quat_to_mat3([f64::NAN, 0.0, 0.0, 1.0]),
            quat_to_mat3([1.0, 0.0, 0.0, 0.0])
        );
    }

    #[test]
    fn a_parent_outside_the_scene_is_not_taken_for_its_namesake() {
        let mut h = Harness::factory();
        // The camera hangs on the light, which leaves the scene and takes the cube's name.
        let camera = author::object_handle(&h.engine, "Camera").unwrap();
        let light = author::object_handle(&h.engine, "Light").unwrap();
        h.engine.set_ptr(camera, "parent", Some(light)).unwrap();
        author::set_transform(
            &mut h.engine,
            "Cube",
            Some([0.0, 2.0, 3.0]),
            Some([0.4, 0.0, 1.0]),
            Some([2.0, 2.0, 2.0]),
        )
        .unwrap();
        let scene = h.engine.active_scene().unwrap();
        let root = h.engine.ptr(scene, "collection").unwrap().unwrap();
        h.engine.unlink_object(root, light).unwrap();
        let engine = crate::native_core_ops::camera::project::fixtures::with_object_renamed(
            &h.engine, "Light", "Cube",
        );
        let camera = author::object_handle(&engine, "Camera").unwrap();
        let stored = floats::<3>(engine.value(camera).unwrap(), "loc");
        let world = capture::camera(&engine, None).unwrap().matrix_world;
        let own = Own::read(&engine, "Camera", &world).unwrap();
        let local = own.local(&world);
        for (found, expected) in local.location.iter().zip(stored) {
            assert!(
                (found - expected).abs() < 1e-4,
                "{:?} vs {stored:?}",
                local.location
            );
        }
    }
}
