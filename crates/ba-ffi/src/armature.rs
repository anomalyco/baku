//! Package B armature rig C ABI: bone listing, evaluated world bone matrices,
//! bone parenting, armature creation/replacement, batch bone keying and IK constraints.
//!
//! Every call operates on an engine-backed scene and stores real Blender data
//! (Bone records, pose channels, action/NLA strips and bKinematicConstraint
//! records) so saving and reopening a .blend keeps everything.

use super::*;
use ba_core::dom::frame_data::BoneSpec;
use ba_core::dom::{EvaluatedPose, Handle, Kind, NativeEngine};
use glam::{Mat3, Mat4, Quat, Vec3};
use std::collections::HashMap;
use std::ffi::c_char;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BaBoneDef {
    pub name_off: u32,
    pub name_len: u32,
    /// Index into the `bones` slice, or a negative value for a root bone.
    pub parent: i32,
    pub head: [f32; 3],
    pub tail: [f32; 3],
    pub roll: f32,
}

fn dom<T>(result: ba_core::dom::Result<T>) -> Result<T> {
    result.map_err(engine::shim_err)
}

fn require_armature(engine: &NativeEngine, object: Handle) -> Result<Handle> {
    let value = dom(engine.value(object))?;
    if value.ty() != "Object" {
        return Err(invalid("expected an Object"));
    }
    let data =
        dom(engine.ptr(object, "data"))?.ok_or_else(|| invalid("object is not an armature"))?;
    if dom(engine.kind(data))? != Kind::Armature {
        return Err(invalid("object is not an armature"));
    }
    Ok(data)
}

fn bone_names_of(engine: &NativeEngine, data: Handle) -> Result<Vec<String>> {
    let bones = dom(engine.bones(data))?;
    let mut names = Vec::with_capacity(bones.len());
    for bone in bones {
        let value = dom(engine.value(bone))?;
        names.push(value.string("name").to_owned());
    }
    Ok(names)
}

fn missing_bone(names: &[String], bone: &str) -> Failure {
    if names.is_empty() {
        invalid(&format!(
            "armature has no bone '{bone}' (armature has no bones)"
        ))
    } else {
        invalid(&format!(
            "armature has no bone '{bone}'; bones: {}",
            names.join(", ")
        ))
    }
}

unsafe fn optional_text(ptr: *const c_char) -> Result<String> {
    if ptr.is_null() {
        return Ok(String::new());
    }
    let s = unsafe { std::ffi::CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| invalid("non-UTF-8 string"))?;
    Ok(s.to_owned())
}

fn parse_bone_names(bytes: &[u8], count: usize) -> Result<Vec<String>> {
    if count == 0 {
        return Err(invalid("bone_count must be >= 1"));
    }
    let mut names = Vec::with_capacity(count);
    let mut rest = bytes;
    while names.len() < count {
        let Some(pos) = rest.iter().position(|&byte| byte == 0) else {
            if rest.is_empty() {
                return Err(invalid("bone_names has fewer names than bone_count"));
            }
            let name = std::str::from_utf8(rest).map_err(|_| invalid("non-UTF-8 bone name"))?;
            if name.is_empty() {
                return Err(invalid("empty bone name"));
            }
            names.push(name.to_owned());
            rest = &[];
            break;
        };
        let raw = &rest[..pos];
        if raw.is_empty() {
            return Err(invalid("empty bone name"));
        }
        let name = std::str::from_utf8(raw).map_err(|_| invalid("non-UTF-8 bone name"))?;
        names.push(name.to_owned());
        rest = &rest[pos + 1..];
    }
    if !rest.is_empty() {
        return Err(invalid("bone_names has more names than bone_count"));
    }
    Ok(names)
}

fn pose_bone_path(bone: &str, property: &str) -> String {
    format!(
        "pose.bones[\"{}\"].{property}",
        bone.replace('\\', "\\\\").replace('"', "\\\"")
    )
}

fn ensure_quaternion_channels(
    engine: &mut NativeEngine,
    object: Handle,
    names: &[String],
) -> Result {
    let pose = dom(engine.ensure_object_pose(object))?
        .ok_or_else(|| invalid("expected an armature object"))?;
    let mut found = 0usize;
    for channel in dom(engine.collection_items(pose, "bones"))? {
        let needs_quaternion = {
            let value = dom(engine.value(channel))?;
            let name = value.string("name").to_owned();
            if names.iter().any(|wanted| wanted == &name) {
                found += 1;
                value.int("rotmode") != 0
            } else {
                false
            }
        };
        if needs_quaternion {
            dom(engine.set_str(channel, "rotation_mode", "QUATERNION"))?;
        }
    }
    if found < names.len() {
        return Err(invalid("pose channel is missing for one or more bones"));
    }
    Ok(())
}

fn row_major_3x4(m: Mat4) -> [f32; 12] {
    [
        m.x_axis.x, m.y_axis.x, m.z_axis.x, m.w_axis.x, m.x_axis.y, m.y_axis.y, m.z_axis.y,
        m.w_axis.y, m.x_axis.z, m.y_axis.z, m.z_axis.z, m.w_axis.z,
    ]
}

/// List an armature object's bone names in depth-first parents-first order as
/// NUL-separated UTF-8 bytes. Follows the `BA_BUFFER_TOO_SMALL` protocol.
///
/// # Safety
/// When `out_cap > 0`, `out_ptr` must be writable for `out_cap` bytes and
/// `out_len` must point to a writable `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_armature_bones(
    scene: u64,
    object: u32,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        let out_len = pointer(out_len)?;
        if !engine::is_engine_scene(scene) {
            return Err(engine("ba_armature_bones requires an engine-backed scene"));
        }
        engine::with_engine(scene, |ctx| {
            let obj = ctx.resolve_object(object)?;
            let data = require_armature(ctx.engine, obj)?;
            let names = bone_names_of(ctx.engine, data)?;
            // SAFETY: validated pointer/length protocol.
            unsafe { engine::write_nul_list_buf(&names, out_ptr, out_cap, out_len.as_ptr()) }
        })
    })
}

/// World-space row-major 3x4 matrix of a bone at `frame` (fractional subframes included).
///
/// # Safety
/// `bone` must be a readable NUL-terminated UTF-8 string and `out_mat3x4` must
/// be writable for 12 floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_armature_bone_matrix(
    scene: u64,
    object: u32,
    bone: *const c_char,
    frame: f32,
    out_mat3x4: *mut f32,
) -> BaStatus {
    boundary(|| {
        if !frame.is_finite() {
            return Err(invalid("frame must be finite"));
        }
        let bone = unsafe { text(bone)? };
        let out = pointer(out_mat3x4)?;
        if !engine::is_engine_scene(scene) {
            return Err(engine(
                "ba_armature_bone_matrix requires an engine-backed scene",
            ));
        }
        engine::with_engine(scene, |ctx| {
            let obj = ctx.resolve_object(object)?;
            let data = require_armature(ctx.engine, obj)?;
            let names = bone_names_of(ctx.engine, data)?;
            if !names.iter().any(|name| name == &bone) {
                return Err(missing_bone(&names, &bone));
            }
            let pose: EvaluatedPose = dom(ctx.engine.evaluated_bone_matrices_at(obj.old(), frame))?;
            let Some(entry) = pose.bones.iter().find(|entry| entry.name == bone) else {
                return Err(missing_bone(&names, &bone));
            };
            let matrix = if crate::actor::rig_bones_enabled(ctx.engine, obj) {
                row_major_3x4(pose.world * entry.matrix)
            } else {
                row_major_3x4(entry.matrix)
            };
            // SAFETY: caller guarantees out_mat3x4 is writable for 12 floats.
            unsafe {
                std::ptr::copy_nonoverlapping(matrix.as_ptr(), out.as_ptr(), 12);
            }
            Ok(())
        })
    })
}

/// Parent `object` to a bone of armature `target` (PARBONE), keeping the same
/// position rule as `ba_scene_parent`.
///
/// # Safety
/// `bone` must be a readable NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_parent_bone(
    scene: u64,
    object: u32,
    target: u32,
    bone: *const c_char,
) -> BaStatus {
    boundary(|| {
        let bone = unsafe { text(bone)? };
        if !engine::is_engine_scene(scene) {
            return Err(engine(
                "ba_object_parent_bone requires an engine-backed scene",
            ));
        }
        engine::with_engine(scene, |ctx| {
            if object == target {
                return Err(invalid("an object cannot be its own parent"));
            }
            let child = ctx.resolve_object(object)?;
            let parent = ctx.resolve_object(target)?;
            let child_name = dom(ctx.engine.value(child))?.id_name().to_owned();
            let parent_name = dom(ctx.engine.value(parent))?.id_name().to_owned();
            let data = require_armature(ctx.engine, parent)?;
            let names = bone_names_of(ctx.engine, data)?;
            if !names.iter().any(|name| name == &bone) {
                return Err(missing_bone(&names, &bone));
            }
            let child_old = child.old();
            let mut current = Some(parent);
            let mut seen = std::collections::HashSet::new();
            while let Some(node) = current {
                if node.old() == child_old {
                    return Err(invalid(&format!(
                        "parenting '{child_name}' to '{parent_name}' would create a cycle: '{parent_name}' is a descendant of '{child_name}'"
                    )));
                }
                if !seen.insert(node.old()) {
                    return Err(invalid("existing parent chain has a cycle"));
                }
                current = dom(ctx.engine.ptr(node, "parent"))?;
            }
            dom(ctx.engine.set_ptr(child, "parent", Some(parent)))?;
            dom(ctx
                .engine
                .set_json(child, "parent_type", serde_json::json!("BONE")))?;
            dom(ctx
                .engine
                .set_json(child, "parent_bone", serde_json::json!(bone)))?;
            ctx.mark_edited();
            Ok(())
        })
    })
}

/// Convert an Empty object into an armature or replace an armature's bones,
/// preserving keys and poses of bones that keep their name.
///
/// # Safety
/// `bones` must be readable for `bone_count` records and `names` must be
/// readable for `names_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_armature_put(
    scene: u64,
    object: u32,
    bones: *const BaBoneDef,
    bone_count: usize,
    names: *const u8,
    names_len: usize,
) -> BaStatus {
    boundary(|| {
        if bone_count == 0 {
            return Err(invalid("armature needs at least one bone"));
        }
        let defs = unsafe { slice(bones, bone_count)? };
        let name_bytes = unsafe { slice(names, names_len)? };
        let mut specs = Vec::with_capacity(bone_count);
        for (index, def) in defs.iter().enumerate() {
            let start = def.name_off as usize;
            let end = start
                .checked_add(def.name_len as usize)
                .ok_or_else(|| invalid("bone name range overflow"))?;
            if end > name_bytes.len() {
                return Err(invalid("bone name range outside names buffer"));
            }
            let name = std::str::from_utf8(&name_bytes[start..end])
                .map_err(|_| invalid("non-UTF-8 bone name"))?
                .to_owned();
            if name.is_empty() {
                return Err(invalid("empty bone name"));
            }
            if name.contains('\0') {
                return Err(invalid("bone name contains NUL"));
            }
            let parent = if def.parent < 0 {
                None
            } else {
                let parent_index = def.parent as usize;
                if parent_index >= bone_count {
                    return Err(invalid(&format!(
                        "bone '{name}' has parent index {parent_index} out of range"
                    )));
                }
                if parent_index == index {
                    return Err(invalid(&format!("bone '{name}' is its own parent")));
                }
                Some(parent_index)
            };
            if !def.head.iter().all(|value| value.is_finite())
                || !def.tail.iter().all(|value| value.is_finite())
            {
                return Err(invalid(&format!(
                    "non-finite bone head or tail for '{name}'"
                )));
            }
            if !def.roll.is_finite() {
                return Err(invalid(&format!("non-finite bone roll for '{name}'")));
            }
            specs.push(BoneSpec {
                name,
                parent,
                head: def.head,
                tail: def.tail,
                roll: def.roll,
            });
        }
        if !engine::is_engine_scene(scene) {
            return Err(engine("ba_armature_put requires an engine-backed scene"));
        }
        engine::with_engine(scene, |ctx| {
            let obj = ctx.resolve_object(object)?;
            dom(ctx.engine.armature_put(obj.old(), &specs))?;
            ctx.mark_edited();
            Ok(())
        })
    })
}

/// Key many bone rotations (and optional locations) in one edit. `mode` is
/// 0 = Replace, 1 = Combine. An empty or NULL `layer` writes the object's own
/// action; otherwise creates/replaces a named NLA strip below it.
///
/// # Safety
/// `layer` when non-null must be a readable NUL-terminated string; `frames`,
/// `bone_names`, `quats_xyzw` and non-null `locations_opt` must be readable
/// for their declared counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_armature_key_bones(
    scene: u64,
    object: u32,
    layer: *const c_char,
    mode: u32,
    frames: *const f32,
    frame_count: usize,
    bone_names: *const u8,
    bone_names_len: usize,
    bone_count: usize,
    quats_xyzw: *const f32,
    locations_opt: *const f32,
) -> BaStatus {
    boundary(|| {
        if mode > 1 {
            return Err(invalid("mode must be 0 (Replace) or 1 (Combine)"));
        }
        if frame_count == 0 {
            return Err(invalid("frame_count must be >= 1"));
        }
        if bone_count == 0 {
            return Err(invalid("bone_count must be >= 1"));
        }
        let layer = unsafe { optional_text(layer)? };
        let frames = unsafe { slice(frames, frame_count)? };
        if frames.iter().any(|frame| !frame.is_finite()) {
            return Err(invalid("non-finite frame"));
        }
        for pair in frames.windows(2) {
            if pair[0] >= pair[1] {
                return Err(invalid("keyframes must rise strictly"));
            }
        }
        let name_bytes = unsafe { slice(bone_names, bone_names_len)? };
        let names = parse_bone_names(name_bytes, bone_count)?;
        for (i, name) in names.iter().enumerate() {
            if names[..i].contains(name) {
                return Err(invalid(&format!("duplicate bone name '{name}'")));
            }
        }
        let quat_count = frame_count
            .checked_mul(bone_count)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| invalid("too many bone keys"))?;
        let quats = unsafe { slice(quats_xyzw, quat_count)? };
        if quats.iter().any(|value| !value.is_finite()) {
            return Err(invalid("non-finite bone quaternion"));
        }
        let loc_count = frame_count
            .checked_mul(bone_count)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| invalid("too many bone keys"))?;
        let locations = if locations_opt.is_null() {
            None
        } else {
            let values = unsafe { slice(locations_opt, loc_count)? };
            if values.iter().any(|value| !value.is_finite()) {
                return Err(invalid("non-finite bone location"));
            }
            Some(values)
        };
        if !engine::is_engine_scene(scene) {
            return Err(engine(
                "ba_armature_key_bones requires an engine-backed scene",
            ));
        }
        engine::with_engine(scene, |ctx| {
            let obj = ctx.resolve_object(object)?;
            let data = require_armature(ctx.engine, obj)?;
            let available = bone_names_of(ctx.engine, data)?;
            for name in &names {
                if !available.iter().any(|candidate| candidate == name) {
                    return Err(missing_bone(&available, name));
                }
            }
            ensure_quaternion_channels(ctx.engine, obj, &names)?;
            let mut channels: BoneChannels = Vec::new();
            for (bone_index, name) in names.iter().enumerate() {
                let mut rotation = Vec::with_capacity(frame_count);
                let mut location = locations.map(|_| Vec::with_capacity(frame_count));
                for (frame_index, &frame) in frames.iter().enumerate() {
                    let q_base = ((frame_index * bone_count) + bone_index) * 4;
                    let raw = Quat::from_xyzw(
                        quats[q_base],
                        quats[q_base + 1],
                        quats[q_base + 2],
                        quats[q_base + 3],
                    );
                    let q = if raw.length_squared() > 1e-12 {
                        raw.normalize()
                    } else {
                        Quat::IDENTITY
                    };
                    rotation.push((f64::from(frame), vec![q.w, q.x, q.y, q.z]));
                    if let (Some(values), Some(location_keys)) = (locations, location.as_mut()) {
                        let l_base = ((frame_index * bone_count) + bone_index) * 3;
                        location_keys.push((
                            f64::from(frame),
                            vec![values[l_base], values[l_base + 1], values[l_base + 2]],
                        ));
                    }
                }
                channels.push((pose_bone_path(name, "rotation_quaternion"), rotation));
                if let Some(location_keys) = location {
                    channels.push((pose_bone_path(name, "location"), location_keys));
                }
            }
            if layer.is_empty() {
                dom(ctx.engine.keyframes_insert_batch(obj, &channels))?;
                let blend_mode = if mode == 1 { 4 } else { 0 };
                dom(ctx.engine.animation_data_set_blend_mode(obj, blend_mode))?;
            } else {
                let first = frames[0];
                let last = frames[frame_count - 1];
                dom(ctx.engine.upsert_nla_layer(
                    obj.old(),
                    &layer,
                    mode == 1,
                    first,
                    last,
                    &channels,
                ))?;
            }
            ctx.mark_edited();
            Ok(())
        })
    })
}

/// Add a real IK (`bKinematicConstraint`) to `bone`'s pose channel.
///
/// # Safety
/// `bone` must be a readable NUL-terminated string; `subtarget_opt` and
/// `pole_subtarget_opt` must be null or readable NUL-terminated strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_armature_add_ik(
    scene: u64,
    object: u32,
    bone: *const c_char,
    target: u32,
    subtarget_opt: *const c_char,
    pole_target: u32,
    pole_subtarget_opt: *const c_char,
    pole_angle: f32,
    chain_len: u32,
    iterations: u32,
) -> BaStatus {
    boundary(|| {
        let bone = unsafe { text(bone)? };
        let subtarget = unsafe { optional_text(subtarget_opt)? };
        let pole_subtarget = unsafe { optional_text(pole_subtarget_opt)? };
        if !pole_angle.is_finite() {
            return Err(invalid("pole_angle must be finite"));
        }
        if chain_len > 255 {
            return Err(invalid("chain_len must be <= 255"));
        }
        if iterations > 10_000 {
            return Err(invalid("iterations must be <= 10000"));
        }
        if pole_target == 0 && !pole_subtarget.is_empty() {
            return Err(invalid("pole_subtarget requires a pole_target"));
        }
        if !engine::is_engine_scene(scene) {
            return Err(engine("ba_armature_add_ik requires an engine-backed scene"));
        }
        engine::with_engine(scene, |ctx| {
            let obj = ctx.resolve_object(object)?;
            let data = require_armature(ctx.engine, obj)?;
            let names = bone_names_of(ctx.engine, data)?;
            if !names.iter().any(|name| name == &bone) {
                return Err(missing_bone(&names, &bone));
            }
            let target_obj = ctx
                .resolve_object(target)
                .map_err(|_| invalid("IK target object is not in this scene"))?;
            if !subtarget.is_empty() {
                let target_data = require_armature(ctx.engine, target_obj)?;
                let target_names = bone_names_of(ctx.engine, target_data)?;
                if !target_names.iter().any(|name| name == &subtarget) {
                    return Err(missing_bone(&target_names, &subtarget));
                }
            }
            let pole_obj = if pole_target == 0 {
                None
            } else {
                let pole_obj = ctx
                    .resolve_object(pole_target)
                    .map_err(|_| invalid("IK pole target object is not in this scene"))?;
                if !pole_subtarget.is_empty() {
                    let pole_data = require_armature(ctx.engine, pole_obj)?;
                    let pole_names = bone_names_of(ctx.engine, pole_data)?;
                    if !pole_names.iter().any(|name| name == &pole_subtarget) {
                        return Err(missing_bone(&pole_names, &pole_subtarget));
                    }
                }
                Some(pole_obj)
            };
            let pose = dom(ctx.engine.ensure_object_pose(obj))?
                .ok_or_else(|| invalid("expected an armature object"))?;
            let mut channel = None;
            for candidate in dom(ctx.engine.collection_items(pose, "bones"))? {
                let matches = {
                    let value = dom(ctx.engine.value(candidate))?;
                    value.string("name") == bone
                };
                if matches {
                    channel = Some(candidate);
                    break;
                }
            }
            let channel = channel.ok_or_else(|| missing_bone(&names, &bone))?;
            let constraint = dom(ctx.engine.create_constraint(channel, "IK", "IK"))?;
            dom(ctx.engine.set_ptr(constraint, "target", Some(target_obj)))?;
            dom(ctx
                .engine
                .set_json(constraint, "subtarget", serde_json::json!(subtarget)))?;
            dom(ctx.engine.set_json(
                constraint,
                "chain_count",
                serde_json::json!(i64::from(chain_len)),
            ))?;
            dom(ctx.engine.set_json(
                constraint,
                "iterations",
                serde_json::json!(i64::from(iterations)),
            ))?;
            dom(ctx
                .engine
                .set_json(constraint, "use_tail", serde_json::json!(true)))?;
            if let Some(pole_obj) = pole_obj {
                dom(ctx
                    .engine
                    .set_ptr(constraint, "pole_target", Some(pole_obj)))?;
                dom(ctx.engine.set_json(
                    constraint,
                    "pole_subtarget",
                    serde_json::json!(pole_subtarget),
                ))?;
                dom(ctx.engine.set_json(
                    constraint,
                    "pole_angle",
                    serde_json::json!(f64::from(pole_angle)),
                ))?;
            }
            ctx.mark_edited();
            Ok(())
        })
    })
}

type BoneChannels = Vec<(String, Vec<(f64, Vec<f32>)>)>;

fn matrix_rotation(m: Mat4) -> Quat {
    let x = m.x_axis.truncate();
    let y = m.y_axis.truncate();
    let z = m.z_axis.truncate();
    let x = if x.length_squared() > 1e-12 {
        x.normalize()
    } else {
        Vec3::X
    };
    let y = if y.length_squared() > 1e-12 {
        y.normalize()
    } else {
        Vec3::Y
    };
    let z = if z.length_squared() > 1e-12 {
        z.normalize()
    } else {
        Vec3::Z
    };
    Quat::from_mat3(&Mat3::from_cols(x, y, z)).normalize()
}

fn perpendicular(v: Vec3, axis: Vec3, fallback: Vec3) -> Vec3 {
    let project = v - axis * v.dot(axis);
    if project.length_squared() > 1e-10 {
        return project.normalize();
    }
    let alt = fallback - axis * fallback.dot(axis);
    if alt.length_squared() > 1e-10 {
        return alt.normalize();
    }
    let seed = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let side = axis.cross(seed);
    if side.length_squared() > 1e-10 {
        side.normalize()
    } else {
        Vec3::Z
    }
}

struct IkBoneMeta {
    parent: Option<String>,
    length: f32,
    rest: Quat,
}

fn bone_meta(engine: &NativeEngine, data: Handle) -> Result<HashMap<String, IkBoneMeta>> {
    let bones = dom(engine.bones(data))?;
    let mut raw = Vec::with_capacity(bones.len());
    let mut old_to_name = HashMap::new();
    for bone in bones {
        let (name, parent_old, length, rest) = {
            let value = dom(engine.value(bone))?;
            let name = value.string("name").to_owned();
            let parent_old = value.ptr("parent");
            let length = value.float("length");
            let values = value.floats::<16>("arm_mat");
            let x = Vec3::new(values[0], values[1], values[2]);
            let y = Vec3::new(values[4], values[5], values[6]);
            let z = Vec3::new(values[8], values[9], values[10]);
            let mat = Mat3::from_cols(
                if x.length_squared() > 1e-12 {
                    x.normalize()
                } else {
                    Vec3::X
                },
                if y.length_squared() > 1e-12 {
                    y.normalize()
                } else {
                    Vec3::Y
                },
                if z.length_squared() > 1e-12 {
                    z.normalize()
                } else {
                    Vec3::Z
                },
            );
            let rest = Quat::from_mat3(&mat).normalize();
            (name, parent_old, length, rest)
        };
        old_to_name.insert(bone.old(), name.clone());
        raw.push((name, parent_old, length, rest));
    }
    let mut out = HashMap::new();
    for (name, parent_old, length, rest) in raw {
        let parent = if parent_old == 0 {
            None
        } else {
            old_to_name.get(&parent_old).cloned()
        };
        out.insert(
            name,
            IkBoneMeta {
                parent,
                length: if length.is_finite() && length > 1e-6 {
                    length
                } else {
                    0.0
                },
                rest,
            },
        );
    }
    Ok(out)
}

/// Engine-backed full-body IK: solves `end_bone`'s ancestor chain toward the
/// world-space target and keys the resulting pose quaternions at `frame`.
/// Two-bone chains use the smooth soft-extension analytic solve; other lengths
/// use iterative FABRIK with an optional pole plane.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_fullbody_ik_engine(
    ctx: &mut engine::EngineCtx<'_>,
    object_id: u32,
    frame: u32,
    end_bone: &str,
    chain_len: u32,
    target_world: Vec3,
    pole_world: Option<Vec3>,
    iterations: u32,
) -> Result {
    let obj = ctx.resolve_object(object_id)?;
    let data = require_armature(ctx.engine, obj)?;
    let names = bone_names_of(ctx.engine, data)?;
    if !names.iter().any(|name| name == end_bone) {
        return Err(missing_bone(&names, end_bone));
    }
    let pose = dom(ctx
        .engine
        .evaluated_bone_matrices_at(obj.old(), frame as f32))?;
    let mut matrices: HashMap<String, Mat4> = HashMap::new();
    for bone in &pose.bones {
        matrices.insert(bone.name.clone(), bone.matrix);
    }
    let meta = bone_meta(ctx.engine, data)?;
    let world = pose.world;
    let inverse = world.inverse();
    if !inverse.is_finite() {
        return Err(invalid("armature world matrix is not invertible"));
    }
    let target = inverse.transform_point3(target_world);
    let pole = pole_world.map(|point| inverse.transform_point3(point));

    let mut chain = Vec::new();
    let mut current = end_bone.to_owned();
    for _ in 0..chain_len.max(1) {
        if !matrices.contains_key(&current) {
            break;
        }
        chain.push(current.clone());
        let Some(info) = meta.get(&current) else {
            break;
        };
        let Some(parent) = &info.parent else {
            break;
        };
        current = parent.clone();
    }
    if chain.is_empty() {
        return Err(missing_bone(&names, end_bone));
    }
    chain.reverse();
    let n = chain.len();
    let mut points = Vec::with_capacity(n + 1);
    for name in &chain {
        let Some(matrix) = matrices.get(name) else {
            return Err(invalid(&format!("bone '{name}' was not evaluated")));
        };
        points.push(matrix.w_axis.truncate());
    }
    let end_info = meta
        .get(&chain[n - 1])
        .ok_or_else(|| invalid("end bone information is missing"))?;
    let end_len = if end_info.length > 0.0 {
        end_info.length
    } else {
        1e-4
    };
    let end_matrix = *matrices
        .get(&chain[n - 1])
        .ok_or_else(|| invalid("end bone matrix is missing"))?;
    points.push(end_matrix.transform_point3(Vec3::Y * end_len));
    let mut lengths = Vec::with_capacity(n);
    for i in 0..n {
        let length = (points[i + 1] - points[i]).length();
        lengths.push(if length.is_finite() && length > 1e-6 {
            length
        } else {
            if i + 1 == n { end_len } else { 1e-4 }
        });
    }
    let root_position = points[0];

    if n == 1 {
        let direction = (target - root_position).normalize_or_zero();
        let direction = if direction.length_squared() > 1e-8 {
            direction
        } else {
            let fallback = matrix_rotation(*matrices.get(&chain[0]).unwrap()) * Vec3::Y;
            if fallback.length_squared() > 1e-8 {
                fallback.normalize()
            } else {
                Vec3::Y
            }
        };
        points[1] = root_position + direction * lengths[0];
    } else if n == 2 {
        let a = lengths[0];
        let b = lengths[1];
        let delta = target - points[0];
        let raw = delta.length();
        let axis = if raw > 1e-6 {
            delta / raw
        } else {
            let fallback = (points[1] - points[0]).normalize_or_zero();
            if fallback.length_squared() > 1e-8 {
                fallback
            } else {
                Vec3::Y
            }
        };
        let soft = 0.01_f32;
        let full = (a + b) * (1.0 - 0.0005_f32.min(0.25 * soft));
        let knee = full * (1.0 - soft);
        let ease = full - knee;
        let reach = if raw > knee && ease > 1e-6 {
            knee + ease * (1.0 - (-(raw - knee) / ease).exp())
        } else {
            raw.max((a - b).abs() + 0.01)
        };
        let side = match pole {
            Some(pole_point) => {
                let fallback = points[1] - points[0];
                let fallback_axis = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
                perpendicular(pole_point - points[0], axis, perpendicular(
                    fallback,
                    axis,
                    fallback_axis,
                ))
            }
            None => {
                let fallback = points[1] - points[0];
                let fallback_axis = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
                perpendicular(fallback, axis, fallback_axis)
            }
        };
        let cos_a = ((a * a + reach * reach - b * b) / (2.0 * a * reach)).clamp(-1.0, 1.0);
        let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
        let up = axis * cos_a + side * sin_a;
        let mid_vector = up * a;
        let lower_vector = axis * reach - mid_vector;
        let lower = if lower_vector.length_squared() > 1e-10 {
            lower_vector.normalize()
        } else {
            axis
        };
        points[1] = points[0] + mid_vector;
        points[2] = points[1] + lower * b;
    } else {
        let iters = iterations.clamp(1, 10_000) as usize;
        let mut solved = points.clone();
        for _ in 0..iters {
            solved[n] = target;
            for i in (0..n).rev() {
                let delta = solved[i] - solved[i + 1];
                let direction = if delta.length_squared() > 1e-12 {
                    delta.normalize()
                } else {
                    Vec3::Y
                };
                solved[i] = solved[i + 1] + direction * lengths[i];
            }
            solved[0] = root_position;
            for i in 0..n {
                let delta = solved[i + 1] - solved[i];
                let direction = if delta.length_squared() > 1e-12 {
                    delta.normalize()
                } else {
                    Vec3::Y
                };
                solved[i + 1] = solved[i] + direction * lengths[i];
            }
            if let Some(pole_point) = pole {
                let axis = (solved[n] - solved[0]).normalize_or_zero();
                if axis.length_squared() > 0.5 {
                    let seed = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
                    let fallback = perpendicular(Vec3::Y, axis, seed);
                    let cur = perpendicular(solved[1] - solved[0], axis, fallback);
                    let want = perpendicular(pole_point - solved[0], axis, cur);
                    let turn = Quat::from_rotation_arc(cur, want);
                    let origin = solved[0];
                    for point in &mut solved[1..n] {
                        *point = origin + turn * (*point - origin);
                    }
                }
            }
            let err = (solved[n] - target).length();
            if err < 1e-5 {
                let max_joint = (0..=n)
                    .map(|i| (solved[i] - points[i]).length())
                    .fold(0.0_f32, f32::max);
                if max_joint < 1e-5 {
                    break;
                }
            }
            points.clone_from_slice(&solved);
        }
        points = solved;
    }

    let mut parent_final: HashMap<String, Quat> = HashMap::new();
    let mut quats = Vec::with_capacity(n);
    for i in 0..n {
        let name = &chain[i];
        let matrix = *matrices
            .get(name)
            .ok_or_else(|| invalid(&format!("bone '{name}' was not evaluated")))?;
        let rot_cur = matrix_rotation(matrix);
        let info = meta
            .get(name)
            .ok_or_else(|| invalid(&format!("bone '{name}' has no rest data")))?;
        let parent_old_rot = info
            .parent
            .as_ref()
            .and_then(|parent| matrices.get(parent))
            .map(|m| matrix_rotation(*m));
        let parent_delta = if i == 0 {
            Quat::IDENTITY
        } else {
            let prev = &chain[i - 1];
            let old = matrices
                .get(prev)
                .map(|m| matrix_rotation(*m))
                .unwrap_or(Quat::IDENTITY);
            let new = parent_final.get(prev).copied().unwrap_or(old);
            (new * old.inverse()).normalize()
        };
        let carried = (parent_delta * rot_cur).normalize();
        let desired = (points[i + 1] - points[i]).normalize_or_zero();
        let desired = if desired.length_squared() > 1e-8 {
            desired
        } else {
            (carried * Vec3::Y).normalize_or_zero()
        };
        let current_y = (carried * Vec3::Y).normalize_or_zero();
        let current_y = if current_y.length_squared() > 1e-8 {
            current_y
        } else {
            Vec3::Y
        };
        let turn = Quat::from_rotation_arc(current_y, desired).normalize();
        let rot_final = (turn * carried).normalize();
        let rest_child = info.rest;
        let rotscale = if let Some(parent_name) = &info.parent {
            let parent_rest = meta
                .get(parent_name)
                .map(|p| p.rest)
                .unwrap_or(Quat::IDENTITY);
            let offs = (parent_rest.inverse() * rest_child).normalize();
            let parent_new = if i > 0 {
                parent_final
                    .get(&chain[i - 1])
                    .copied()
                    .unwrap_or(Quat::IDENTITY)
            } else {
                parent_old_rot.unwrap_or(Quat::IDENTITY)
            };
            (parent_new * offs).normalize()
        } else {
            rest_child
        };
        let local = (rotscale.inverse() * rot_final).normalize();
        parent_final.insert(name.clone(), rot_final);
        quats.push(local);
    }

    let chain_names = chain.clone();
    ensure_quaternion_channels(ctx.engine, obj, &chain_names)?;
    let frame_value = f64::from(frame);
    let mut channels = Vec::with_capacity(n);
    for (name, q) in chain.iter().zip(quats) {
        channels.push((
            pose_bone_path(name, "rotation_quaternion"),
            vec![(frame_value, vec![q.w, q.x, q.y, q.z])],
        ));
    }
    dom(ctx.engine.keyframes_insert_batch(obj, &channels))?;
    ctx.mark_edited();
    Ok(())
}
