//! Posing the armatures of imported assets.
//!
//! A joint is called by its name in the file, and turned about the axes it has there. In a
//! `.blend` that is the bone itself. A glTF joint has axes of its own, so the import leaves
//! on the armature which bone stands for a joint and how the two lie to each other.

use super::spatial_render::{dom, push_len_str, take_len_str, take_u32};
use super::*;
use ba_anim::bmot::BmotClip;
use std::collections::BTreeMap;

const JOINTS_KEY: &str = "ba_joints";

/// By joint: the bone and the rotation from the joint's axes to those of the bone.
type Joints = BTreeMap<String, (String, [f32; 4])>;

/// Values of a property by frame.
type Keys = Vec<(f64, Vec<f32>)>;

/// What a clip writes to one rig.
struct Track<'a> {
    rig: Handle,
    channels: Vec<(String, Keys)>,
    bones: Vec<&'a str>,
}

struct Bone {
    rig: Handle,
    name: String,
    axes: Quat,
}

impl Bone {
    /// The rotation of the bone, w first, for a turn of the joint.
    fn rotation(&self, turn: Quat) -> Vec<f32> {
        let q = (self.axes * turn * self.axes.inverse()).normalize();
        vec![q.w, q.x, q.y, q.z]
    }

    fn path(&self) -> String {
        rotation_path(&self.name)
    }
}

fn bone_path(bone: &str) -> String {
    format!("pose.bones[\"{}\"]", bone.replace('\\', "\\\\").replace('"', "\\\""))
}

fn rotation_path(bone: &str) -> String {
    format!("{}.rotation_quaternion", bone_path(bone))
}

pub(super) fn store_joints(
    engine: &mut NativeEngine,
    rig: Handle,
    joints: Vec<crate::HostJoint>,
) -> Result {
    let mut buf = pack_count(joints.len())?;
    for (joint, bone, axes) in &joints {
        push_len_str(&mut buf, joint)?;
        push_len_str(&mut buf, bone)?;
        push_turn(&mut buf, *axes);
    }
    dom(engine.idprop_set_bytes(rig, JOINTS_KEY, &buf))
}

fn read_joints(engine: &NativeEngine, rig: Handle) -> Result<Joints> {
    unpack(engine, rig, JOINTS_KEY, |bytes, pos| {
        let joint = take_len_str(bytes, pos)?;
        Ok((joint, (take_len_str(bytes, pos)?, take_turn(bytes, pos)?)))
    })
}

/// The turns that joints of an asset are held at, as [`store_joints`] packs them.
pub(super) fn store_held(
    ctx: &mut EngineCtx<'_>,
    scene: Handle,
    key: &str,
    held: &BTreeMap<String, [f32; 4]>,
) -> Result {
    let mut buf = pack_count(held.len())?;
    for (joint, turn) in held {
        push_len_str(&mut buf, joint)?;
        push_turn(&mut buf, *turn);
    }
    dom(ctx.engine.idprop_set_bytes(scene, key, &buf))
}

pub(super) fn read_held(
    ctx: &EngineCtx<'_>,
    scene: Handle,
    key: &str,
) -> Result<BTreeMap<String, [f32; 4]>> {
    unpack(ctx.engine, scene, key, |bytes, pos| {
        Ok((take_len_str(bytes, pos)?, take_turn(bytes, pos)?))
    })
}

fn pack_count(count: usize) -> Result<Vec<u8>> {
    let count = u32::try_from(count).map_err(|_| invalid("too many joints"))?;
    Ok(count.to_le_bytes().to_vec())
}

fn push_turn(out: &mut Vec<u8>, turn: [f32; 4]) {
    out.extend(turn.iter().flat_map(|v| v.to_le_bytes()));
}

fn take_turn(bytes: &[u8], pos: &mut usize) -> Result<[f32; 4]> {
    let mut turn = [0.0; 4];
    for v in &mut turn {
        *v = f32::from_bits(take_u32(bytes, pos)?);
    }
    Ok(turn)
}

/// Entries by name from a packed property, none if it is not there.
fn unpack<T>(
    engine: &NativeEngine,
    owner: Handle,
    key: &str,
    entry: impl Fn(&[u8], &mut usize) -> Result<(String, T)>,
) -> Result<BTreeMap<String, T>> {
    let Ok(bytes) = engine.idprop_get_bytes(owner, key) else {
        return Ok(BTreeMap::new());
    };
    let mut pos = 0;
    (0..take_u32(&bytes, &mut pos)?)
        .map(|_| entry(&bytes, &mut pos))
        .collect()
}

/// The armature that an object is, or that moves it.
pub(super) fn rig_of(engine: &NativeEngine, object: Handle) -> Result<Option<Handle>> {
    if let Some(data) = dom(engine.ptr(object, "data"))?
        && dom(engine.kind(data))? == Kind::Armature
    {
        return Ok(Some(object));
    }
    for modifier in dom(engine.modifiers(object))? {
        if dom(engine.modifier_kind(modifier))? == "ARMATURE"
            && let Some(rig) = dom(engine.ptr(modifier, "object"))?
        {
            return Ok(Some(rig));
        }
    }
    Ok(None)
}

/// The bones that stand for the joints of an asset, by joint. Several armatures may have
/// the same joint.
fn bones(ctx: &EngineCtx<'_>, parts: &[Handle]) -> Result<BTreeMap<String, Vec<Bone>>> {
    let mut rigs = Vec::new();
    for &part in parts {
        if let Some(rig) = rig_of(ctx.engine, part)?
            && !rigs.contains(&rig)
        {
            rigs.push(rig);
        }
    }
    let mut out: BTreeMap<String, Vec<Bone>> = BTreeMap::new();
    for rig in rigs {
        let data = dom(ctx.engine.ptr(rig, "data"))?.ok_or_else(|| invalid("a rig has no bones"))?;
        let mut joints = read_joints(ctx.engine, rig)?;
        if joints.is_empty() {
            for bone in dom(ctx.engine.bones(data))? {
                let name = dom(ctx.engine.value(bone))?.string("name").to_owned();
                joints.insert(name.clone(), (name, Quat::IDENTITY.to_array()));
            }
        }
        for (joint, (name, axes)) in joints {
            let axes = Quat::from_array(axes);
            out.entry(joint).or_default().push(Bone { rig, name, axes });
        }
    }
    Ok(out)
}

/// Let bones turn by quaternions, the only rotation that is written here.
fn turn_by_quaternions(engine: &mut NativeEngine, rig: Handle, names: &[&str]) -> Result {
    let pose = dom(engine.ensure_object_pose(rig))?.ok_or_else(|| invalid("expected an armature object"))?;
    let mut known = 0;
    for channel in dom(engine.collection_items(pose, "bones"))? {
        let value = dom(engine.value(channel))?;
        if names.contains(&value.string("name")) {
            known += 1;
            if value.int("rotmode") != 0 {
                dom(engine.set_str(channel, "rotation_mode", "QUATERNION"))?;
            }
        }
    }
    if known < names.len() {
        return Err(invalid(&format!("the rig has no bone '{}'", names.join("' or '"))));
    }
    Ok(())
}

/// Hold a joint at one rotation, whatever moved it before.
fn hold(ctx: &mut EngineCtx<'_>, bone: &Bone, turn: Quat) -> Result {
    turn_by_quaternions(ctx.engine, bone.rig, &[&bone.name])?;
    let rotation = bone.rotation(turn);
    let pose = dom(ctx.engine.ensure_object_pose(bone.rig))?.ok_or_else(|| invalid("expected an armature object"))?;
    for channel in dom(ctx.engine.collection_items(pose, "bones"))? {
        if dom(ctx.engine.value(channel))?.string("name") == bone.name {
            dom(ctx.engine.set_vec(channel, "rotation_quaternion", &rotation))?;
        }
    }
    let path = bone.path();
    if animates(ctx.engine, bone.rig, &|curve| curve == path)? {
        dom(ctx.engine.keyframes_replace(bone.rig, &[(path, vec![(0.0, rotation)])], false))?;
    }
    Ok(())
}

/// Whether the object's action has a curve of a path.
pub(super) fn animates(engine: &NativeEngine, object: Handle, path: &dyn Fn(&str) -> bool) -> Result<bool> {
    let Some((action, slot)) = dom(engine.bound_action(object))? else {
        return Ok(false);
    };
    let action = ba_data_abi::blend::rig::action(dom(engine.value(action))?)
        .ok_or_else(|| invalid("invalid action data"))?;
    let found = action.slot_fcurves(slot).any(|curve| path(&curve.rna_path));
    Ok(found)
}

/// Turn a joint of an asset. `held` are the turns set so far.
pub(super) fn pose_joint(
    ctx: &mut EngineCtx<'_>,
    parts: &[Handle],
    held: &mut BTreeMap<String, [f32; 4]>,
    joint: &str,
    turn: Quat,
) -> Result {
    let bones = bones(ctx, parts)?;
    if bones.is_empty() {
        return Err(invalid("the asset has no rig"));
    }
    let bones = bones.get(joint).ok_or_else(|| invalid(&format!("unknown joint '{joint}'")))?;
    for bone in bones {
        hold(ctx, bone, turn)?;
    }
    held.insert(joint.to_owned(), turn.to_array());
    Ok(())
}

/// Play a clip on the joints of an asset from a frame on, instead of what moved them
/// before. A joint in `held` stays as it is. Returns how the clip moves the asset as a
/// whole, as keys, or nothing if it stays where it is.
pub(super) fn play(
    ctx: &mut EngineCtx<'_>,
    parts: &[Handle],
    held: &BTreeMap<String, [f32; 4]>,
    clip: &BmotClip,
    start: u32,
) -> Result<Option<Keys>> {
    let bones = bones(ctx, parts)?;
    if bones.is_empty() {
        return Err(invalid("the asset has no rig"));
    }
    let count = clip.frame_count();
    if count == 0 || !clip.joint_names.iter().all(|joint| bones.contains_key(joint)) {
        return Err(invalid("motion must target this rig's joint names"));
    }
    // A clip that repeats comes back to its first frame before it starts again.
    let frames: Vec<(f64, usize)> = (0..count + usize::from(clip.looping))
        .map(|i| (f64::from(start) + i as f64, i % count))
        .collect();
    let mut tracks: Vec<Track<'_>> = Vec::new();
    for (index, joint) in clip.joint_names.iter().enumerate() {
        if held.contains_key(joint) {
            continue;
        }
        for bone in &bones[joint] {
            let mut last: Option<Vec<f32>> = None;
            let mut keys = Vec::with_capacity(frames.len());
            for &(frame, i) in &frames {
                let turn = Quat::from_array(clip.joint_quat(i, index)).normalize();
                let mut rotation = bone.rotation(turn);
                // Both signs mean the same turn; between two keys the near one is right.
                if last.is_some_and(|last| last.iter().zip(&rotation).map(|(a, b)| a * b).sum::<f32>() < 0.0) {
                    rotation.iter_mut().for_each(|v| *v = -*v);
                }
                last = Some(rotation.clone());
                keys.push((frame, rotation));
            }
            let at = match tracks.iter().position(|track| track.rig == bone.rig) {
                Some(at) => at,
                None => {
                    let (channels, bones) = (Vec::new(), Vec::new());
                    tracks.push(Track { rig: bone.rig, channels, bones });
                    tracks.len() - 1
                }
            };
            tracks[at].channels.push((bone.path(), keys));
            tracks[at].bones.push(&bone.name);
        }
    }
    for Track { rig, channels, bones } in tracks {
        turn_by_quaternions(ctx.engine, rig, &bones)?;
        dom(ctx.engine.keyframes_replace(rig, &channels, clip.looping))?;
    }
    let first = Vec3::from(clip.root_pos[0]);
    let path: Vec<_> = (frames.iter())
        .map(|&(frame, i)| (frame, (Vec3::from(clip.root_pos[i]) - first).to_array().to_vec()))
        .collect();
    Ok(clip.root_pos.iter().any(|&p| Vec3::from(p) != first).then_some(path))
}

/// Key a bone of an armature, or of the armature that moves a mesh, at one frame. The
/// rotation, x first, and the offset are in the bone's own axes.
pub(super) fn key_bone(
    ctx: &mut EngineCtx<'_>,
    object: Handle,
    bone: &str,
    frame: u32,
    turn: Quat,
    offset: Option<[f32; 3]>,
) -> Result {
    let rig = rig_of(ctx.engine, object)?.ok_or_else(|| invalid("expected an armature object"))?;
    turn_by_quaternions(ctx.engine, rig, &[bone])?;
    let frame = f64::from(frame);
    let mut channels = vec![(rotation_path(bone), vec![(frame, vec![turn.w, turn.x, turn.y, turn.z])])];
    if let Some(offset) = offset {
        channels.push((format!("{}.location", bone_path(bone)), vec![(frame, offset.to_vec())]));
    }
    dom(ctx.engine.keyframes_insert_batch(rig, &channels))
}
