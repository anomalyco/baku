//! Keyable channels, stored as custom properties with ordinary F-curves.

use super::*;
use ba_data_abi::blend::rig::{Action, FCurve};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Integers above this are not exact in an F-curve.
const MAX_ID: u32 = 1 << 24;
const NO_CLIP: u32 = u32::MAX;

fn width(kind: ChannelKind) -> usize {
    match kind {
        ChannelKind::Float | ChannelKind::Int => 1,
        ChannelKind::Vec3 => 3,
        ChannelKind::Quat | ChannelKind::Clip => 4,
    }
}

fn steps(kind: ChannelKind) -> bool {
    matches!(kind, ChannelKind::Int | ChannelKind::Clip)
}

fn data_path(name: &str) -> String {
    format!("[\"{}\"]", name.replace('\\', "\\\\").replace('"', "\\\""))
}

fn unit(q: [f32; 4]) -> Option<[f32; 4]> {
    let q = glam::Quat::from_array(q);
    (q.is_finite() && q.length_squared() > 1e-12).then(|| q.normalize().to_array())
}

/// The object's own action, parsed once per sample.
fn own_action(blend: &ba_data_abi::blend::Blend<'_>, object: ba_data_abi::blend::Value<'_>) -> Option<(Action, i32)> {
    let data = ba_data_abi::blend::rig::anim_data(object)?;
    if data.action == 0 {
        return None;
    }
    let action = ba_data_abi::blend::rig::action(blend.get(data.action)?)?;
    Some((action, data.slot_handle))
}

fn curves<'a>(action: &'a (Action, i32), path: &str) -> Vec<&'a FCurve> {
    let mut found: Vec<&FCurve> = action
        .0
        .slot_fcurves(action.1)
        .filter(|c| c.rna_path == path)
        .collect();
    if found.is_empty() {
        found = action
            .0
            .fcurves
            .iter()
            .filter(|c| c.rna_path == path)
            .collect();
    }
    found.sort_by_key(|c| c.array_index);
    found
}

/// Key frames of a channel with every component and its interpolation.
fn keys(action: Option<&(Action, i32)>, path: &str, width: usize) -> Vec<(f32, [f32; 4], u8)> {
    let Some(action) = action else {
        return Vec::new();
    };
    let curves = curves(action, path);
    let Some(first) = curves.first() else {
        return Vec::new();
    };
    first
        .keyframes
        .iter()
        .map(|key| {
            let mut v = [0.; 4];
            for (i, value) in v.iter_mut().enumerate().take(width) {
                *value = curves
                    .iter()
                    .find(|c| c.array_index.max(0) as usize == i)
                    .and_then(|c| c.keyframes.iter().find(|k| k.frame == key.frame))
                    .map_or(0., |k| k.value);
            }
            (key.frame, v, key.interpolation)
        })
        .collect()
}

fn stored(object: ba_data_abi::blend::Value<'_>, name: &str, width: usize) -> Option<[f32; 4]> {
    let item = ["id.system_properties", "id.properties"]
        .into_iter()
        .filter_map(|field| object.follow(field))
        .flat_map(|root| root.list("data.group"))
        .find(|item| item.string("name") == name)?;
    let endian = item.header().endian;
    let mut out = [0.; 4];
    match (item.int("type"), item.int("subtype")) {
        (1, _) if width == 1 => out[0] = item.int("data.val") as f32,
        (2, _) if width == 1 => {
            out[0] = endian.f32(item.field("data.val")?.bytes().get(..4)?.try_into().ok()?);
        }
        (8, _) if width == 1 => {
            let bytes = [
                item.field("data.val")?.bytes(),
                item.field("data.val2")?.bytes(),
            ]
            .concat();
            out[0] = f64::from_bits(endian.u64(bytes.get(..8)?.try_into().ok()?)) as f32;
        }
        (5, subtype) if item.int("len") == width as i64 => {
            let bytes = item.data("data.pointer")?;
            for (i, value) in out.iter_mut().enumerate().take(width) {
                *value = match subtype {
                    1 => endian.u32(bytes.get(i * 4..i * 4 + 4)?.try_into().ok()?) as i32 as f32,
                    2 => endian.f32(bytes.get(i * 4..i * 4 + 4)?.try_into().ok()?),
                    8 => f64::from_bits(endian.u64(bytes.get(i * 8..i * 8 + 8)?.try_into().ok()?))
                        as f32,
                    _ => return None,
                };
            }
        }
        _ => return None,
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// Clip value `[id, start offset s, speed, blend-in s]` keyed at `at`, as time.
fn clip_time(key: &(f32, [f32; 4], u8), frame: f32, fps: f32) -> f32 {
    key.1[1] + (frame - key.0) / fps * key.1[2]
}

fn sample_clip(
    keys: &[(f32, [f32; 4], u8)],
    fallback: [f32; 4],
    frame: f32,
    fps: f32,
) -> ([f32; 4], u32, u32) {
    let resting = (0., fallback, 0);
    let at = keys.partition_point(|key| key.0 <= frame);
    // Before the first key its clip holds on the start offset.
    let Some(current) = at.checked_sub(1).map(|i| &keys[i]) else {
        let key = keys.first().unwrap_or(&resting);
        let time = if keys.is_empty() {
            clip_time(key, frame, fps)
        } else {
            key.1[1]
        };
        return ([time, 0., 1., key.1[2]], key.1[0] as u32, NO_CLIP);
    };
    let time = clip_time(current, frame, fps);
    let elapsed = (frame - current.0) / fps;
    let blend = current.1[3];
    let previous = at.checked_sub(2).map(|i| &keys[i]);
    if let Some(previous) = previous
        && elapsed < blend
    {
        return (
            [
                time,
                clip_time(previous, frame, fps),
                elapsed / blend,
                current.1[2],
            ],
            current.1[0] as u32,
            previous.1[0] as u32,
        );
    }
    ([time, 0., 1., current.1[2]], current.1[0] as u32, NO_CLIP)
}

pub(super) fn sample(
    blend: &ba_data_abi::blend::Blend<'_>,
    object: ba_data_abi::blend::Value<'_>,
    binding: &Binding,
    actor: &NativeActorInfo,
    frame: f32,
    fps: f32,
) -> DomResult<Vec<ChannelValue>> {
    let declared = actor
        .channels
        .iter()
        .map(|c| (c.name.as_str(), c.kind, c.value));
    let extra = binding.channels.iter().filter_map(|(name, kind)| {
        let known = actor.channels.iter().any(|c| &c.name == name);
        let kind = ChannelKind::from_code(*kind).filter(|_| !known)?;
        let rest = match kind {
            ChannelKind::Quat => [0., 0., 0., 1.],
            ChannelKind::Clip => [0., 0., 1., 0.],
            _ => [0.; 4],
        };
        Some((name.as_str(), kind, rest))
    });
    let action = own_action(blend, object);
    let mut values = None;
    let mut out = Vec::new();
    for (name, kind, default) in declared.chain(extra) {
        let n = width(kind);
        let rest = stored(object, name, n).unwrap_or(default);
        let path = data_path(name);
        let mut value = ChannelValue {
            name_hash: channel_hash(name),
            kind,
            v: rest,
            id: 0,
            previous_id: NO_CLIP,
        };
        if kind == ChannelKind::Clip {
            let keys = keys(action.as_ref(), &path, n);
            (value.v, value.id, value.previous_id) = sample_clip(&keys, rest, frame, fps);
            out.push(value);
            continue;
        }
        if let Some((action, _)) = &action
            && let Some(data) = ba_data_abi::blend::rig::anim_data(object)
        {
            if values.is_none() {
                let actions = std::slice::from_ref(action);
                // A strip of another action needs every action it names.
                let sampled = if data.tracks.is_empty() {
                    let stacks = ba_anim::fmodifier::stacks(blend, actions);
                    ba_anim::action::evaluate_with(
                        &data,
                        actions,
                        frame,
                        &ba_anim::action::Values::new(),
                        &stacks,
                    )
                } else {
                    let actions: Vec<_> = blend.actions().collect();
                    let stacks = ba_anim::fmodifier::stacks(blend, &actions);
                    ba_anim::action::evaluate_with(
                        &data,
                        &actions,
                        frame,
                        &ba_anim::action::Values::new(),
                        &stacks,
                    )
                };
                values = Some(sampled.map_err(|e| fail(format!("channel animation: {e:#}")))?);
            }
            let sampled = values.as_ref().expect("sampled above");
            for (i, slot) in value.v.iter_mut().enumerate().take(n) {
                if let Some(&v) = sampled.get(&(path.clone(), i as i32)) {
                    *slot = v;
                }
            }
        }
        match kind {
            ChannelKind::Quat => value.v = unit(value.v).unwrap_or([0., 0., 0., 1.]),
            ChannelKind::Int => value.id = value.v[0].round().max(0.) as u32,
            _ => {}
        }
        out.push(value);
    }
    if actor.flags & ba_data_abi::ext::eval_v3::BA_EXT_ACTOR_RIG != 0
        && object
            .follow("data")
            .is_some_and(|data| data.ty() == "bArmature")
    {
        bone_channels(blend, object, &mut out, frame)?;
    }
    if actor.flags & ba_data_abi::ext::eval_v3::BA_EXT_ACTOR_HEARS_HIDDEN != 0 {
        hidden_channels(blend, object, binding, &mut out);
    }
    Ok(out)
}

/// Extra `hidden:PART` float channels for parts hidden by the scene (not the
/// actor itself) or deleted, in part order then deletion order.
fn hidden_channels(
    blend: &ba_data_abi::blend::Blend<'_>,
    object: ba_data_abi::blend::Value<'_>,
    binding: &Binding,
    out: &mut Vec<ChannelValue>,
) {
    let mut names: Vec<String> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let resolved = super::parts::resolve(blend, object.old(), binding);
    for (part, target) in binding.parts.iter().zip(resolved) {
        let actor_hidden = binding
            .actor_hidden
            .iter()
            .any(|(name, kind)| name == &part.name && *kind == part.kind);
        if actor_hidden {
            continue;
        }
        let Some(part_object) = target.and_then(|old| blend.get(old)) else {
            continue;
        };
        // Blender keeps both visibility flags in Object.visibility_flag
        // (`restrictflag` in older 5.x files): 1 viewport, 4 render.
        let flag = if part_object.field("visibility_flag").is_some() {
            part_object.int("visibility_flag")
        } else {
            part_object.int("restrictflag")
        };
        let hide_render = flag & 4 != 0;
        let hide_viewport = flag & 1 != 0;
        let hidden_by_actor = part.hidden == Some(true);
        let user_hidden = hide_viewport || (hide_render && !hidden_by_actor);
        if user_hidden && seen.insert(part.name.clone()) {
            names.push(part.name.clone());
        }
    }
    for (name, _) in &binding.deleted {
        if seen.insert(name.clone()) {
            names.push(name.clone());
        }
    }
    for name in names {
        let full = format!("hidden:{name}");
        out.push(ChannelValue {
            name_hash: channel_hash(&full),
            kind: ChannelKind::Float,
            v: [1., 0., 0., 0.],
            id: 0,
            previous_id: NO_CLIP,
        });
    }
}

const NLASTRIP_MODE_COMBINE: i32 = 4;
const NLASTRIP_FLAG_USR_INFLUENCE: i32 = 1 << 5;
const NLASTRIP_FLAG_NO_TIME_MAP: i32 = 1 << 29;
const NLASTRIP_FLAG_MUTED: i32 = 1 << 12;
const NLASTRIP_FLAG_REVERSE: i32 = 1 << 11;
const NLASTRIP_EXTEND_HOLD: i32 = 0;
const NLASTRIP_EXTEND_HOLD_FORWARD: i32 = 1;
const NLASTRIP_EXTEND_NOTHING: i32 = 2;
const NLATRACK_MUTED: i32 = 1 << 2;
const NLATRACK_SOLO: i32 = 1 << 3;
const NLATRACK_DISABLED: i32 = 1 << 10;
const ADT_NLA_SOLO_TRACK: i32 = 1 << 0;
const ADT_NLA_EVAL_OFF: i32 = 1 << 1;
const ADT_NLA_EDIT_ON: i32 = 1 << 2;

/// Parse `pose.bones["NAME"].rotation_quaternion` / `.location`.
fn bone_property(path: &str) -> Option<(String, &str)> {
    let rest = path.strip_prefix("pose.bones[")?;
    let mut chars = rest.char_indices();
    let (_, first) = chars.next()?;
    if first != '"' {
        return None;
    }
    let mut name = String::new();
    let mut escaped = false;
    let mut end = None;
    for (i, ch) in chars {
        if escaped {
            name.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            end = Some(i);
            break;
        } else {
            name.push(ch);
        }
    }
    let end = end?;
    let tail = &rest[end + 1..];
    let prop = tail.strip_prefix("].")?;
    Some((name, prop))
}

fn raw_nla_strip_names(
    blend: &ba_data_abi::blend::Blend<'_>,
    object: ba_data_abi::blend::Value<'_>,
) -> Vec<Vec<String>> {
    let Some(adt) = object.follow("adt").filter(|a| a.ty() == "AnimData") else {
        return Vec::new();
    };
    let tracks: Vec<ba_data_abi::blend::Value<'_>> = if adt.field("track_array").is_some() {
        let count = adt.int("track_array_num").max(0) as usize;
        adt.pointers("track_array")
            .take(count)
            .filter_map(|old| adt.get(old).or_else(|| blend.get(old)))
            .collect()
    } else {
        adt.list("nla_tracks").collect()
    };
    tracks
        .into_iter()
        .map(|track| {
            let strips: Vec<ba_data_abi::blend::Value<'_>> = if track.field("strip_array").is_some() {
                let count = track.int("strip_array_num").max(0) as usize;
                track
                    .pointers("strip_array")
                    .take(count)
                    .filter_map(|old| track.get(old).or_else(|| blend.get(old)))
                    .collect()
            } else {
                track.list("strips").collect()
            };
            strips
                .into_iter()
                .map(|strip| {
                    if strip.field("name").is_some() {
                        strip.string("name").to_owned()
                    } else {
                        String::new()
                    }
                })
                .collect()
        })
        .collect()
}

fn nla_strip_influence(strip: &ba_data_abi::blend::rig::NlaStrip, cframe: f32) -> f32 {
    let blend_in = strip.blend_in.abs();
    let blend_out = strip.blend_out.abs();
    if blend_in != 0.0 && cframe <= strip.start + blend_in {
        return (cframe - strip.start).abs() / blend_in;
    }
    if blend_out != 0.0 && cframe >= strip.end - blend_out {
        return (strip.end - cframe).abs() / blend_out;
    }
    1.0
}

fn nla_strip_time(strip: &ba_data_abi::blend::rig::NlaStrip, frame: f32) -> f32 {
    let repeat = if strip.repeat == 0.0 { 1.0 } else { strip.repeat };
    let scale = if strip.scale == 0.0 {
        1.0
    } else {
        strip.scale.abs()
    };
    let act_length = if strip.actend <= strip.actstart {
        1.0
    } else {
        strip.actend - strip.actstart
    };
    if strip.flags & NLASTRIP_FLAG_REVERSE != 0 {
        if frame == strip.end && repeat == repeat.floor() {
            strip.actstart
        } else {
            strip.actend - ((frame - strip.start) % (act_length * scale)) / scale
        }
    } else if frame == strip.end && repeat == repeat.floor() {
        strip.actend
    } else {
        strip.actstart + ((frame - strip.start) % (act_length * scale)) / scale
    }
}

#[derive(Clone, Copy)]
struct SelectedStrip {
    strip: usize,
    time: f32,
    blend_mode: i32,
    influence: f32,
}

/// Blender's NLA strip selection for one track, after dropping `baku.made`.
fn select_strip(
    strips: &[ba_data_abi::blend::rig::NlaStrip],
    names: &[String],
    frame: f32,
) -> Option<SelectedStrip> {
    let indices: Vec<usize> = (0..strips.len())
        .filter(|&i| names.get(i).is_none_or(|name| name != "baku.made"))
        .collect();
    if indices.is_empty() {
        return None;
    }
    let mut chosen = None;
    for (position, &index) in indices.iter().enumerate() {
        let strip = &strips[index];
        let mut in_range = strip.start <= frame && frame <= strip.end;
        if strip.flags & NLASTRIP_FLAG_NO_TIME_MAP != 0 {
            match strip.extend_mode {
                NLASTRIP_EXTEND_HOLD => in_range = true,
                NLASTRIP_EXTEND_HOLD_FORWARD => in_range = frame >= strip.start,
                _ => {}
            }
        }
        if in_range {
            chosen = Some((position, 0u8));
            break;
        }
        if frame < strip.start {
            if position == 0 {
                if strip.extend_mode == NLASTRIP_EXTEND_HOLD {
                    chosen = Some((position, 1));
                }
            } else if strips[indices[position - 1]].extend_mode != NLASTRIP_EXTEND_NOTHING {
                chosen = Some((position - 1, 2));
            }
            break;
        }
        if frame > strip.end && position + 1 == indices.len() {
            if strip.extend_mode != NLASTRIP_EXTEND_NOTHING {
                chosen = Some((position, 2));
            }
            break;
        }
    }
    let (position, side) = chosen?;
    let index = indices[position];
    let strip = &strips[index];
    if strip.flags & NLASTRIP_FLAG_MUTED != 0 {
        return None;
    }
    let cframe = match side {
        0 => frame,
        1 => strip.start,
        _ => strip.end,
    };
    let influence = if strip.flags & NLASTRIP_FLAG_USR_INFLUENCE != 0 {
        strip.influence
    } else {
        nla_strip_influence(strip, cframe)
    };
    if influence <= 0.0 {
        return None;
    }
    let time = if strip.flags & NLASTRIP_FLAG_NO_TIME_MAP != 0 {
        cframe
    } else {
        nla_strip_time(strip, cframe)
    };
    Some(SelectedStrip {
        strip: index,
        time,
        blend_mode: strip.blend_mode,
        influence,
    })
}

#[derive(Clone, Copy, Default)]
struct LayerBone {
    quat: Option<glam::Quat>,
    loc: Option<[f32; 3]>,
}

fn layer_bones(
    action: &Action,
    slot: i32,
    time: f32,
    actions: &[Action],
    stacks: &ba_anim::fmodifier::Stacks,
) -> DomResult<HashMap<String, LayerBone>> {
    let data = ba_data_abi::blend::rig::AnimData {
        action: action.old,
        slot_handle: slot,
        influence: 1.0,
        blend_mode: 0,
        extend_mode: 0,
        flags: 0,
        tracks: Vec::new(),
    };
    let sampled = ba_anim::action::evaluate_with(
        &data,
        actions,
        time,
        &ba_anim::action::Values::new(),
        stacks,
    )
    .map_err(|e| fail(format!("bone animation: {e:#}")))?;
    struct Raw {
        q: Option<[f32; 4]>,
        l: Option<[f32; 3]>,
    }
    let mut raw: HashMap<String, Raw> = HashMap::new();
    for ((path, index), &value) in &sampled {
        if !value.is_finite() || !(0..4).contains(index) {
            continue;
        }
        let Some((bone, prop)) = bone_property(path) else {
            continue;
        };
        if prop == "rotation_quaternion" {
            let entry = raw.entry(bone).or_insert(Raw { q: None, l: None });
            let q = entry.q.get_or_insert([1., 0., 0., 0.]);
            q[*index as usize] = value;
        } else if prop == "location" && *index < 3 {
            let entry = raw.entry(bone).or_insert(Raw { q: None, l: None });
            let l = entry.l.get_or_insert([0.; 3]);
            l[*index as usize] = value;
        }
    }
    let mut out = HashMap::with_capacity(raw.len());
    for (name, Raw { q, l }) in raw {
        let quat = q.and_then(|[w, x, y, z]| {
            let q = glam::Quat::from_xyzw(x, y, z, w);
            (q.is_finite() && q.length_squared() > 1e-12).then(|| q.normalize())
        });
        out.insert(name, LayerBone { quat, loc: l });
    }
    Ok(out)
}

fn quat_pow(q: glam::Quat, influence: f32) -> glam::Quat {
    if influence == 1.0 {
        return q;
    }
    let w = q.w.clamp(-1., 1.);
    let angle = influence * w.acos();
    let (sin, cos) = angle.sin_cos();
    let xyz = glam::Vec3::new(q.x, q.y, q.z).normalize_or_zero() * sin;
    glam::Quat::from_xyzw(xyz.x, xyz.y, xyz.z, cos)
}

#[derive(Clone)]
struct BoneOut {
    combine_q: glam::Quat,
    combine_q_used: bool,
    combine_at: glam::Vec3,
    combine_at_used: bool,
    laid_q: Option<glam::Quat>,
    laid_at: Option<[f32; 3]>,
    share: Option<f32>,
    touched_q: bool,
    touched_at: bool,
}

impl Default for BoneOut {
    fn default() -> Self {
        Self {
            combine_q: glam::Quat::IDENTITY,
            combine_q_used: false,
            combine_at: glam::Vec3::ZERO,
            combine_at_used: false,
            laid_q: None,
            laid_at: None,
            share: None,
            touched_q: false,
            touched_at: false,
        }
    }
}

#[derive(Clone, Copy)]
struct BoneLayer {
    action_old: u64,
    slot: i32,
    time: f32,
    blend_mode: i32,
    influence: f32,
}

fn rotation_of(m: glam::Mat4) -> glam::Mat3 {
    glam::Mat3::from_cols(
        m.x_axis.truncate().normalize_or_zero(),
        m.y_axis.truncate().normalize_or_zero(),
        m.z_axis.truncate().normalize_or_zero(),
    )
}

fn ik_local_quat(
    armature: &ba_data_abi::blend::rig::Armature,
    matrices: &[glam::Mat4],
    index: usize,
) -> Option<glam::Quat> {
    let bone = armature.bones.get(index)?;
    let pose_rot = rotation_of(*matrices.get(index)?);
    let local = if let Some(parent) = bone.parent {
        let parent_rot = rotation_of(*matrices.get(parent)?);
        let offset = glam::Mat3::from_cols_array_2d(&bone.bone_mat);
        offset.transpose() * parent_rot.transpose() * pose_rot
    } else {
        let rest = glam::Mat4::from_cols_array_2d(&bone.rest);
        rotation_of(rest).transpose() * pose_rot
    };
    let q = glam::Quat::from_mat3(&local);
    (q.is_finite() && q.length_squared() > 1e-12).then(|| q.normalize())
}

/// Keyed and held armature bone movement as extra channels behind the
/// declared ones. Blender stores quaternions `[w, x, y, z]`; `BCI1`
/// `ChannelKind::Quat` is `[x, y, z, w]`.
fn bone_channels(
    blend: &ba_data_abi::blend::Blend<'_>,
    object: ba_data_abi::blend::Value<'_>,
    out: &mut Vec<ChannelValue>,
    frame: f32,
) -> DomResult<()> {
    let pose = ba_data_abi::blend::pose::pose(object)
        .map_err(|e| fail(format!("bind pose: {e}")))?
        .unwrap_or_default();
    let data = ba_data_abi::blend::rig::anim_data(object);
    let actions: Vec<Action> = blend.actions().collect();
    let stacks = ba_anim::fmodifier::stacks(blend, &actions);
    let mut layers: Vec<BoneLayer> = Vec::new();
    if let Some(data) = &data {
        let nla_enabled = !data.tracks.is_empty() && data.flags & ADT_NLA_EVAL_OFF == 0;
        if nla_enabled {
            let strip_names = raw_nla_strip_names(blend, object);
            let soloing = data.flags & ADT_NLA_SOLO_TRACK != 0;
            let tweaking = data.flags & ADT_NLA_EDIT_ON != 0;
            for (track_index, track) in data.tracks.iter().enumerate() {
                if tweaking {
                    continue;
                }
                if track.flags & NLATRACK_DISABLED != 0 {
                    continue;
                }
                let enabled = if soloing {
                    track.flags & NLATRACK_SOLO != 0
                } else {
                    track.flags & NLATRACK_MUTED == 0
                };
                if !enabled {
                    continue;
                }
                let names = strip_names
                    .get(track_index)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                if let Some(selected) = select_strip(&track.strips, names, frame) {
                    let strip = &track.strips[selected.strip];
                    if strip.action != 0 {
                        layers.push(BoneLayer {
                            action_old: strip.action,
                            slot: strip.slot_handle,
                            time: selected.time,
                            blend_mode: selected.blend_mode,
                            influence: selected.influence,
                        });
                    }
                }
            }
        }
        if data.action != 0
            && (!nla_enabled
                || (data.flags & ADT_NLA_SOLO_TRACK == 0
                    && data.flags & ADT_NLA_EDIT_ON == 0))
        {
            let influence = if nla_enabled
                && data.influence.is_finite()
                && data.influence > 0.0
            {
                data.influence.clamp(0.0, 1.0)
            } else {
                1.0
            };
            if influence > 0.0 {
                layers.push(BoneLayer {
                    action_old: data.action,
                    slot: data.slot_handle,
                    time: frame,
                    blend_mode: data.blend_mode,
                    influence,
                });
            }
        }
    }

    let mut bones: BTreeMap<String, BoneOut> = BTreeMap::new();
    for layer in layers {
        let Some(action) = actions.iter().find(|a| a.old == layer.action_old) else {
            continue;
        };
        let values = layer_bones(action, layer.slot, layer.time, &actions, &stacks)?;
        for (name, bone) in values {
            let state = bones.entry(name).or_default();
            let combine = layer.blend_mode == NLASTRIP_MODE_COMBINE;
            let full = layer.influence == 1.0;
            if let Some(q) = bone.quat {
                state.touched_q = true;
                if combine {
                    state.combine_q *= quat_pow(q, layer.influence);
                    state.combine_q_used = true;
                } else {
                    state.laid_q = Some(q);
                    if full {
                        state.combine_q = glam::Quat::IDENTITY;
                        state.combine_q_used = false;
                        state.share = None;
                    } else {
                        state.share = Some(layer.influence);
                    }
                }
            }
            if let Some(loc) = bone.loc {
                state.touched_at = true;
                if combine {
                    state.combine_at += glam::Vec3::from_array(loc) * layer.influence;
                    state.combine_at_used = true;
                } else {
                    state.laid_at = Some(loc);
                    if full {
                        state.combine_at = glam::Vec3::ZERO;
                        state.combine_at_used = false;
                        state.share = None;
                    } else {
                        state.share = Some(layer.influence);
                    }
                }
            }
        }
    }

    // A held pose turn/location with no key at all is sent on the combine side.
    for channel in &pose.channels {
        let [w, x, y, z] = channel.rotation_quaternion;
        let q = glam::Quat::from_xyzw(x, y, z, w);
        let held_q = q.is_finite()
            && q.length_squared() > 1e-12
            && (q.normalize().w - 1.0).abs() > 1e-6;
        let held_at = channel.location.iter().any(|v| v.abs() > 1e-6);
        let state = bones.entry(channel.name.clone()).or_default();
        if held_q && !state.touched_q {
            state.combine_q = q.normalize();
            state.combine_q_used = true;
        }
        if held_at && !state.touched_at {
            state.combine_at = glam::Vec3::from_array(channel.location);
            state.combine_at_used = true;
        }
    }

    // Standard armature IK constraints drive the actor: emit the IK-solved
    // local rotation of every chain bone as bone_laid:NAME (from rest).
    let mut ik_chains: Vec<Vec<usize>> = Vec::new();
    let mut chain_specs: Vec<(String, usize, i32)> = Vec::new();
    for channel in &pose.channels {
        for c in &channel.constraints {
            if c.kind != ba_data_abi::blend::pose::IK
                || c.flags & ((1 << 2) | (1 << 9)) != 0
                || c.influence <= 0.0
                || c.target == 0
            {
                continue;
            }
            chain_specs.push((channel.name.clone(), c.chain_length, c.data_flags));
        }
    }
    if !chain_specs.is_empty() {
        let name = object.id_name();
        if let Ok(rig) = ba_anim::rig::Rig::read(blend, name, &[])
            && let Ok(evaluated) = rig.evaluate(frame)
        {
                let armature = rig.pose().armature();
                for (bone_name, chain_length, data_flags) in &chain_specs {
                    let Some(&owner) = rig.pose().names().get(bone_name) else {
                        continue;
                    };
                    let mut next = if data_flags & 1 != 0 {
                        Some(owner)
                    } else {
                        armature.bones[owner].parent
                    };
                    let mut chain = Vec::new();
                    while let Some(index) = next {
                        chain.push(index);
                        if *chain_length != 0 && chain.len() == *chain_length {
                            break;
                        }
                        next = armature.bones[index].parent;
                    }
                    ik_chains.push(chain);
                }
                for chain in ik_chains {
                    for index in chain {
                        let Some(bone) = armature.bones.get(index) else {
                            continue;
                        };
                        let Some(q) = ik_local_quat(armature, &evaluated.bones, index) else {
                            continue;
                        };
                        let state = bones.entry(bone.name.clone()).or_default();
                        state.touched_q = true;
                        state.laid_q = Some(q);
                        state.combine_q = glam::Quat::IDENTITY;
                        state.combine_q_used = false;
                        state.share = None;
                    }
                }
        }
    }

    for (name, state) in bones {
        let mut push = |full: String, kind: ChannelKind, v: [f32; 4]| {
            out.push(ChannelValue {
                name_hash: channel_hash(&full),
                kind,
                v,
                id: 0,
                previous_id: NO_CLIP,
            });
        };
        if state.combine_q_used {
            let q = state.combine_q.normalize();
            push(
                format!("bone:{name}"),
                ChannelKind::Quat,
                [q.x, q.y, q.z, q.w],
            );
        }
        if state.combine_at_used {
            let v = state.combine_at;
            push(
                format!("bone_at:{name}"),
                ChannelKind::Vec3,
                [v.x, v.y, v.z, 0.],
            );
        }
        if let Some(q) = state.laid_q {
            let q = q.normalize();
            push(
                format!("bone_laid:{name}"),
                ChannelKind::Quat,
                [q.x, q.y, q.z, q.w],
            );
        }
        if let Some(v) = state.laid_at {
            push(
                format!("bone_laid_at:{name}"),
                ChannelKind::Vec3,
                [v[0], v[1], v[2], 0.],
            );
        }
        if let Some(share) = state.share {
            push(
                format!("bone_share:{name}"),
                ChannelKind::Float,
                [share, 0., 0., 0.],
            );
        }
    }
    Ok(())
}

fn check_value(kind: ChannelKind, v: [f32; 4], id: u32) -> Result<[f32; 4]> {
    if !v.iter().take(width(kind)).all(|v| v.is_finite()) {
        return Err(invalid("channel values must be finite"));
    }
    if steps(kind) && id > MAX_ID {
        return Err(invalid("channel ids above 2^24 cannot be keyed"));
    }
    match kind {
        ChannelKind::Quat => unit(v).ok_or_else(|| invalid("a quaternion channel needs a length")),
        ChannelKind::Int => Ok([id as f32, 0., 0., 0.]),
        ChannelKind::Clip if v[2] < 0. => Err(invalid("clip blend time must not be negative")),
        // The caller's [offset, speed, blend] moves over for the id.
        ChannelKind::Clip => Ok([id as f32, v[0], v[1], v[2]]),
        _ => Ok(v),
    }
}

/// The channel's kind must agree with the actor and with earlier keys.
fn claim(
    ctx: &mut EngineCtx<'_>,
    entity: &str,
    name: &str,
    kind: ChannelKind,
) -> Result<(Handle, Binding)> {
    let (object, mut binding) = bound(ctx, entity)?;
    if name.is_empty() || name == BINDING_KEY || name.starts_with("ba_ext") {
        return Err(invalid("reserved or empty channel name"));
    }
    let actor = describe(&binding.eval_id).map_err(shim_err)?;
    let known = actor
        .channels
        .iter()
        .find(|c| c.name == name)
        .map(|c| c.kind as u32)
        .or_else(|| {
            let found = binding.channels.iter().find(|c| c.0 == name);
            found.map(|c| c.1)
        });
    match known {
        Some(known) if known != kind as u32 => {
            return Err(invalid(&format!(
                "channel '{name}' on actor '{entity}' expects kind {}, got {}",
                kind_name(known),
                kind_name(kind as u32),
            )));
        }
        Some(_) => {}
        None if !actor.channels.is_empty() => {
            return Err(unknown_channel_error(
                entity,
                &binding.eval_id,
                name,
                &actor,
            ));
        }
        None => binding.channels.push((name.to_owned(), kind as u32)),
    }
    write_binding(ctx.engine, object, &binding).map_err(shim_err)?;
    Ok((object, binding))
}

fn store(engine: &mut NativeEngine, object: Handle, name: &str, v: &[f32]) -> DomResult<()> {
    let json = match v {
        [v] => serde_json::json!(f64::from(*v)),
        v => serde_json::json!(v.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()),
    };
    engine.idprop_set(object, name, json)
}

fn clear_keys(
    engine: &mut NativeEngine,
    object: Handle,
    name: &str,
    width: usize,
) -> DomResult<()> {
    let path = data_path(name);
    let frames: Vec<f32> = {
        let action = own_action(engine.document(), engine.value(object)?);
        keys(action.as_ref(), &path, width)
            .into_iter()
            .map(|key| key.0)
            .collect()
    };
    for frame in frames {
        engine.keyframe_delete(object, &path, -1, Some(f64::from(frame)))?;
    }
    Ok(())
}

fn kind_of(code: u32) -> Result<ChannelKind> {
    ChannelKind::from_code(code).ok_or_else(|| invalid("unknown channel kind"))
}

fn kind_name(code: u32) -> &'static str {
    match ChannelKind::from_code(code) {
        Some(ChannelKind::Float) => "float",
        Some(ChannelKind::Vec3) => "vec3",
        Some(ChannelKind::Quat) => "quat",
        Some(ChannelKind::Int) => "int",
        Some(ChannelKind::Clip) => "clip",
        None => "unknown",
    }
}

fn unknown_channel_error(
    entity: &str,
    eval_id: &str,
    name: &str,
    actor: &NativeActorInfo,
) -> (BaStatus, String) {
    let valid: Vec<&str> = actor.channels.iter().map(|c| c.name.as_str()).collect();
    invalid(&format!(
        "unknown channel '{name}' for actor '{entity}' (evaluator '{eval_id}'); valid channels: {}",
        valid.join(", ")
    ))
}

/// Hold a channel at one value and drop its keys.
///
/// # Safety
/// Strings are NUL-terminated UTF-8; v has four floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_actor_channel_set(
    scene: u64,
    entity: *const c_char,
    name: *const c_char,
    kind: u32,
    v: *const f32,
    id: u32,
) -> BaStatus {
    boundary(|| {
        engine_only(scene)?;
        let (entity, name) = unsafe { (text(entity)?, text(name)?) };
        let kind = kind_of(kind)?;
        let v: [f32; 4] = unsafe { slice(v, 4)? }.try_into().expect("four floats");
        engine::with_engine(scene, |ctx| hold(ctx, &entity, &name, kind, v, id))
    })
}

pub(super) fn hold(
    ctx: &mut EngineCtx<'_>,
    entity: &str,
    name: &str,
    kind: ChannelKind,
    v: [f32; 4],
    id: u32,
) -> Result {
    let v = check_value(kind, v, id)?;
    let (object, _) = claim(ctx, entity, name, kind)?;
    clear_keys(ctx.engine, object, name, width(kind)).map_err(shim_err)?;
    store(ctx.engine, object, name, &v[..width(kind)]).map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

/// Key a channel at many frames in one edit. interpolation: 0 linear, 1 bezier,
/// 2 constant; ids and clips always step.
///
/// # Safety
/// frames has count values, values has four per key, ids is null or has count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_actor_channel_keys(
    scene: u64,
    entity: *const c_char,
    name: *const c_char,
    kind: u32,
    frames: *const f32,
    values: *const f32,
    ids: *const u32,
    count: usize,
    interpolation: u32,
) -> BaStatus {
    boundary(|| {
        engine_only(scene)?;
        let (entity, name) = unsafe { (text(entity)?, text(name)?) };
        let kind = kind_of(kind)?;
        let (frames, values) = unsafe {
            (
                slice(frames, count)?,
                slice(values.cast::<[f32; 4]>(), count)?,
            )
        };
        let ids = if ids.is_null() {
            None
        } else {
            Some(unsafe { slice(ids, count)? })
        };
        let keys: Vec<_> = frames
            .iter()
            .zip(values)
            .enumerate()
            .map(|(i, (&frame, &v))| (frame, v, ids.map_or(0, |ids| ids[i])))
            .collect();
        engine::with_engine(scene, |ctx| {
            key(ctx, &entity, &name, kind, &keys, interpolation)
        })
    })
}

/// Insert `(frame, value, id)` keys.
pub(super) fn key(
    ctx: &mut EngineCtx<'_>,
    entity: &str,
    name: &str,
    kind: ChannelKind,
    rows: &[(f32, [f32; 4], u32)],
    interpolation: u32,
) -> Result {
    if interpolation > 2 {
        return Err(invalid("channel interpolation is 0..2"));
    }
    let ipo: u8 = if steps(kind) {
        0
    } else {
        match interpolation {
            0 => 1,
            1 => 2,
            _ => 0,
        }
    };
    if rows.is_empty() {
        return Err(invalid("no channel keys"));
    }
    if !rows.iter().all(|row| row.0.is_finite()) || rows.windows(2).any(|w| w[0].0 >= w[1].0) {
        return Err(invalid(
            "channel key frames must be finite and rise strictly",
        ));
    }
    let mut fresh = rows
        .iter()
        .map(|&(frame, v, id)| Ok((frame, check_value(kind, v, id)?, ipo)))
        .collect::<Result<Vec<_>>>()?;
    let (object, _) = claim(ctx, entity, name, kind)?;
    let n = width(kind);
    let path = data_path(name);
    let value = ctx.engine.value(object).map_err(shim_err)?;
    let action = own_action(ctx.engine.document(), value);
    let old = keys(action.as_ref(), &path, n);
    if stored(value, name, n).is_none() {
        store(ctx.engine, object, name, &fresh[0].1[..n]).map_err(shim_err)?;
    }
    if kind == ChannelKind::Quat {
        // Neighbouring keys take the short way round.
        let mut all: Vec<_> = old
            .iter()
            .filter(|k| fresh.iter().all(|f| f.0 != k.0))
            .map(|k| (*k, false))
            .chain(fresh.iter().map(|k| (*k, true)))
            .collect();
        all.sort_by(|a, b| a.0.0.total_cmp(&b.0.0));
        for i in 1..all.len() {
            let before = all[i - 1].0.1;
            let (key, rewrite) = &mut all[i];
            let dot: f32 = before.iter().zip(key.1).map(|(a, b)| a * b).sum();
            if dot < 0. {
                key.1 = key.1.map(|v| -v);
                *rewrite = true;
            }
        }
        fresh = all.into_iter().filter(|k| k.1).map(|k| k.0).collect();
    }
    let rows: Vec<(f64, Vec<f32>)> = fresh
        .iter()
        .map(|k| (f64::from(k.0), k.1[..n].to_vec()))
        .collect();
    ctx.engine
        .keyframes_insert(object, &path, &rows)
        .map_err(shim_err)?;
    interpolate(ctx.engine, object, &path, &fresh).map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

fn interpolate(
    engine: &mut NativeEngine,
    object: Handle,
    path: &str,
    keys: &[(f32, [f32; 4], u8)],
) -> DomResult<()> {
    if keys.iter().all(|key| key.2 == 1) {
        return Ok(());
    }
    let mut edits = engine.field_edits();
    let value = engine.value(object)?;
    let data =
        ba_data_abi::blend::rig::anim_data(value).ok_or_else(|| fail("keyed object lost its action"))?;
    let action = engine
        .document()
        .get(data.action)
        .ok_or_else(|| fail("keyed object lost its action"))?;
    let parsed = own_action(engine.document(), value)
        .ok_or_else(|| fail("keyed object has an unreadable action"))?;
    for curve in curves(&parsed, path) {
        let raw = action
            .get(curve.old)
            .ok_or_else(|| fail("action F-curve block is missing"))?;
        for (point, key) in raw.array("bezt").zip(&curve.keyframes) {
            if let Some(wanted) = keys.iter().find(|k| k.0 == key.frame) {
                let field = point
                    .field("ipo")
                    .ok_or_else(|| fail("BezTriple has no interpolation field"))?;
                edits.int(field, i64::from(wanted.2))?;
            }
        }
    }
    engine.apply_fields(edits)
}

/// Sampled channel, laid out like the evaluator inputs.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BaChannelValue {
    pub name_hash: u64,
    pub kind: u32,
    pub reserved: u32,
    pub v: [f32; 4],
    pub id: u32,
    pub previous_id: u32,
}

/// # Safety
/// Strings are NUL-terminated UTF-8; out is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_actor_channel_get(
    scene: u64,
    entity: *const c_char,
    name: *const c_char,
    frame: f32,
    out: *mut BaChannelValue,
) -> BaStatus {
    boundary(|| {
        engine_only(scene)?;
        let out = pointer(out)?;
        engine::check_finite(frame, "frame")?;
        let (entity, name) = unsafe { (text(entity)?, text(name)?) };
        let value = engine::with_engine(scene, |ctx| {
            let (object, binding) = bound(ctx, &entity)?;
            let actor = describe(&binding.eval_id).map_err(shim_err)?;
            let blend = ctx.engine.document();
            let value = ctx.engine.value(object).map_err(shim_err)?;
            let hash = channel_hash(&name);
            sample(blend, value, &binding, &actor, frame, scene_fps(blend))
                .map_err(shim_err)?
                .into_iter()
                .find(|c| c.name_hash == hash)
                .ok_or_else(|| {
                    if actor.channels.is_empty() {
                        invalid(&format!("actor '{entity}' has no channel '{name}'"))
                    } else {
                        unknown_channel_error(&entity, &binding.eval_id, &name, &actor)
                    }
                })
        })?;
        unsafe {
            out.write(BaChannelValue {
                name_hash: value.name_hash,
                kind: value.kind as u32,
                reserved: 0,
                v: value.v,
                id: value.id,
                previous_id: value.previous_id,
            });
        }
        Ok(())
    })
}

/// Drop a channel's keys and value; it returns to its declared default.
///
/// # Safety
/// Strings are NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_actor_channel_clear(
    scene: u64,
    entity: *const c_char,
    name: *const c_char,
) -> BaStatus {
    boundary(|| {
        engine_only(scene)?;
        let (entity, name) = unsafe { (text(entity)?, text(name)?) };
        engine::with_engine(scene, |ctx| {
            let (object, mut binding) = bound(ctx, &entity)?;
            if name.is_empty() || name == BINDING_KEY || name.starts_with("ba_ext") {
                return Err(invalid("reserved or empty channel name"));
            }
            let actor = describe(&binding.eval_id).map_err(shim_err)?;
            let known = actor.channels.iter().any(|c| c.name == name)
                || binding.channels.iter().any(|c| c.0 == name);
            if !known {
                return Err(if actor.channels.is_empty() {
                    invalid(&format!("actor '{entity}' has no channel '{name}'"))
                } else {
                    unknown_channel_error(&entity, &binding.eval_id, &name, &actor)
                });
            }
            clear_keys(ctx.engine, object, &name, 4).map_err(shim_err)?;
            let present = ctx.engine.idprop_keys(object).map_err(shim_err)?;
            if present.contains(&name) {
                ctx.engine.idprop_remove(object, &name).map_err(shim_err)?;
            }
            binding.channels.retain(|c| c.0 != name);
            write_binding(ctx.engine, object, &binding).map_err(shim_err)?;
            ctx.mark_edited();
            Ok(())
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_channels_report_only_scene_hidden_and_deleted_parts() {
        let mut engine = NativeEngine::new().unwrap();
        let actor = engine.create_object("Actor", None).unwrap();
        let body_mesh = engine.create(Kind::Mesh, "Body").unwrap();
        let body = engine.create_object("Body", Some(body_mesh)).unwrap();
        engine.set_ptr(body, "parent", Some(actor)).unwrap();
        let hat_mesh = engine.create(Kind::Mesh, "Hat").unwrap();
        let hat = engine.create_object("Hat", Some(hat_mesh)).unwrap();
        engine.set_ptr(hat, "parent", Some(actor)).unwrap();
        let mut binding = Binding {
            eval_id: "test.eval".into(),
            parts: vec![
                Part {
                    name: "Body".into(),
                    object: "Body".into(),
                    kind: PartKind::Mesh,
                    points: 0,
                    topology: 0,
                    extras: 0,
                    hidden: Some(false),
                    look: None,
                },
                Part {
                    name: "Hat".into(),
                    object: "Hat".into(),
                    kind: PartKind::Mesh,
                    points: 0,
                    topology: 0,
                    extras: 0,
                    hidden: Some(false),
                    look: None,
                },
            ],
            deleted: vec![("Coat".into(), PartKind::Mesh)],
            ..Binding::default()
        };
        // Actor-hidden parts are not scene-hidden parts.
        binding.actor_hidden.push(("Hat".into(), PartKind::Mesh));
        engine.set_json(body, "hide_viewport", serde_json::json!(true)).unwrap();
        engine.set_json(body, "hide_render", serde_json::json!(true)).unwrap();
        engine.set_json(hat, "hide_render", serde_json::json!(true)).unwrap();
        engine.flush_deferred().unwrap();
        let mut out = Vec::new();
        let blend = engine.document();
        let value = blend.get(actor.old()).unwrap();
        hidden_channels(blend, value, &binding, &mut out);
        let names: Vec<String> = out
            .iter()
            .map(|c| format!("{:016x}", c.name_hash))
            .collect();
        assert_eq!(names.len(), 2, "names={names:?}");
        assert_eq!(names[0], format!("{:016x}", channel_hash("hidden:Body")));
        assert_eq!(names[1], format!("{:016x}", channel_hash("hidden:Coat")));
        assert_eq!(out[0].kind, ChannelKind::Float);
        assert_eq!(out[0].v, [1., 0., 0., 0.]);
        assert_eq!(out[0].previous_id, NO_CLIP);
    }

    #[test]
    fn rig_bone_channels_follow_replace_combine_and_skip_baku_made() {
        let mut engine = NativeEngine::new().unwrap();
        let arm = engine.create(Kind::Armature, "Rig").unwrap();
        let object = engine.create_object("Rig", Some(arm)).unwrap();
        let root = engine.create_bone(arm, "Root", [0., 0., 0.], [0., 0., 1.], None).unwrap();
        engine.create_bone(arm, "Mid", [0., 0., 1.], [0., 0., 2.], Some(root)).unwrap();
        engine.ensure_object_pose(object).unwrap();
        let q30 = (30.0f32.to_radians() * 0.5).sin();
        let c30 = (30.0f32.to_radians() * 0.5).cos();
        let q90 = (90.0f32.to_radians() * 0.5).sin();
        let c90 = (90.0f32.to_radians() * 0.5).cos();
        let chan = |name: &str, w: f32, z: f32| {
            (
                format!("pose.bones[\"{name}\"].rotation_quaternion"),
                vec![
                    (0.0, vec![w, 0., 0., z]),
                    (90.0, vec![w, 0., 0., z]),
                ],
            )
        };
        engine
            .upsert_nla_layer(
                object.old(),
                "base",
                false,
                0.0,
                90.0,
                &[chan("Root", c30, q30)],
            )
            .unwrap();
        engine
            .upsert_nla_layer(
                object.old(),
                "add",
                true,
                0.0,
                90.0,
                &[chan("Root", c30, q30)],
            )
            .unwrap();
        engine
            .upsert_nla_layer(
                object.old(),
                "baku.made",
                false,
                0.0,
                90.0,
                &[chan("Mid", c90, q90)],
            )
            .unwrap();
        engine.flush_deferred().unwrap();
        let actor = NativeActorInfo {
            eval_id: "test.eval".into(),
            flags: BA_EXT_ACTOR_RIG,
            channels: Vec::new(),
        };
        let binding = Binding {
            eval_id: "test.eval".into(),
            ..Binding::default()
        };
        let blend = engine.document();
        let value = blend.get(object.old()).unwrap();
        let out = sample(blend, value, &binding, &actor, 45.0, 24.0).unwrap();
        let find = |name: &str| {
            let hash = channel_hash(name);
            out.iter().find(|c| c.name_hash == hash)
        };
        let combine = find("bone:Root").expect("combine");
        let laid = find("bone_laid:Root").expect("replace");
        assert_eq!(combine.kind, ChannelKind::Quat);
        assert!(
            (combine.v[2] - q30).abs() < 1e-4,
            "combine={:?} expected z={q30} w={c30}",
            combine.v
        );
        assert!((combine.v[3] - c30).abs() < 1e-4, "combine={:?}", combine.v);
        assert_eq!(laid.kind, ChannelKind::Quat);
        assert!(
            (laid.v[2] - q30).abs() < 1e-4,
            "laid={:?} expected z={q30}",
            laid.v
        );
        assert!((laid.v[3] - c30).abs() < 1e-4, "laid={:?}", laid.v);
        assert!(find("bone:Mid").is_none() && find("bone_laid:Mid").is_none());
    }

    #[test]
    fn rig_ik_constraint_emits_bone_laid_for_chain_bones() {
        let mut engine = NativeEngine::new().unwrap();
        let arm = engine.create(Kind::Armature, "Rig").unwrap();
        let object = engine.create_object("Rig", Some(arm)).unwrap();
        let root = engine
            .create_bone(arm, "Root", [0., 0., 0.], [0., 1., 0.], None)
            .unwrap();
        let mid = engine
            .create_bone(arm, "Mid", [0., 1., 0.], [0., 2., 0.], Some(root))
            .unwrap();
        engine
            .create_bone(arm, "Tip", [0., 2., 0.], [0., 3., 0.], Some(mid))
            .unwrap();
        let pose = engine.ensure_object_pose(object).unwrap().unwrap();
        let target = engine.create_object("Target", None).unwrap();
        engine
            .set_json(target, "location", serde_json::json!([1.0, 1.0, 0.0]))
            .unwrap();
        let tip_channel = engine
            .collection_items(pose, "bones")
            .unwrap()
            .into_iter()
            .find(|&ch| engine.value(ch).unwrap().string("name") == "Tip")
            .unwrap();
        let constraint = engine
            .create_constraint(tip_channel, "IK", "IK")
            .unwrap();
        engine.set_ptr(constraint, "target", Some(target)).unwrap();
        engine
            .set_json(constraint, "chain_count", serde_json::json!(2i64))
            .unwrap();
        engine
            .set_json(constraint, "iterations", serde_json::json!(64i64))
            .unwrap();
        engine
            .set_json(constraint, "use_tail", serde_json::json!(true))
            .unwrap();
        engine.flush_deferred().unwrap();
        let actor = NativeActorInfo {
            eval_id: "test.eval".into(),
            flags: BA_EXT_ACTOR_RIG,
            channels: Vec::new(),
        };
        let binding = Binding {
            eval_id: "test.eval".into(),
            ..Binding::default()
        };
        let blend = engine.document();
        let value = blend.get(object.old()).unwrap();
        let out = sample(blend, value, &binding, &actor, 0.0, 24.0).unwrap();
        let find = |name: &str| {
            let hash = channel_hash(name);
            out.iter().find(|c| c.name_hash == hash)
        };
        let tip = find("bone_laid:Tip").expect("tip solved");
        let mid = find("bone_laid:Mid").expect("mid solved");
        assert!(find("bone_laid:Root").is_none());
        assert!(
            (tip.v[3] - 1.0).abs() > 1e-4 || tip.v[0].abs() + tip.v[1].abs() > 1e-4
        );
        assert!(
            (mid.v[3] - 1.0).abs() > 1e-4 || mid.v[0].abs() + mid.v[1].abs() > 1e-4
        );
    }

    #[test]
    fn clips_hold_run_and_cross_fade() {
        let keys = [(10., [3., 0.5, 1., 0.], 0), (34., [7., 0., 2., 0.5], 0)];
        let rest = [0., 0., 1., 0.];
        let (v, id, previous) = sample_clip(&keys, rest, 4., 24.);
        assert_eq!((v[0], id, previous), (0.5, 3, NO_CLIP));
        let (v, id, previous) = sample_clip(&keys, rest, 22., 24.);
        assert_eq!((v[0], id, previous), (1., 3, NO_CLIP));
        let (v, id, previous) = sample_clip(&keys, rest, 40., 24.);
        assert_eq!((v[0], v[1], v[2], id, previous), (0.5, 1.75, 0.5, 7, 3));
        let (v, _, previous) = sample_clip(&keys, rest, 58., 24.);
        assert_eq!((v[0], v[2], previous), (2., 1., NO_CLIP));
    }
}
