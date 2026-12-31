//! Blender 5.3 layered Action and NLA evaluation.
//!
//! Layered actions are evaluated through their layers, keyframe strips and
//! per-slot channel bags, mirroring animrig::evaluate_action(). NLA stacks
//! mirror Blender's anim_sys NLA evaluation for action clips: track/strip
//! selection and extrapolation, time mapping, influence blending, and the
//! active-action track layered on top of the stack.
//!
//! Channels are scalar (RNA path, array index) values. The map is seeded from
//! the caller's base values; channels evaluated by animation replace their base
//! entry. For NLA channel defaults, supplied base values are used when present
//! (with proportional properties defaulting to 1.0 instead of 0.0).

use crate::fcurve;
use crate::fmodifier::Stacks;
use anyhow::{Context, Result, ensure};
use ba_data_abi::blend::rig::{Action, ActionLayer, AnimData, FCurve, NlaStrip, NlaTrack};
use std::collections::{BTreeMap, BTreeSet};
use std::slice;

/// Evaluated scalar animation channels keyed by RNA path and array index.
pub type Values = BTreeMap<(String, i32), f32>;

type Key = (String, i32);

const FCURVE_MUTED: i32 = 1 << 4;

/* AnimData flags (eAnimData_Flag). */
const ADT_NLA_SOLO_TRACK: i32 = 1 << 0;
const ADT_NLA_EVAL_OFF: i32 = 1 << 1;
const ADT_NLA_EDIT_ON: i32 = 1 << 2;
const ADT_NLA_EDIT_NOMAP: i32 = 1 << 3;

/* NlaTrack flags (eNlaTrack_Flag). */
const NLATRACK_MUTED: i32 = 1 << 2;
const NLATRACK_SOLO: i32 = 1 << 3;
const NLATRACK_DISABLED: i32 = 1 << 10;

/* NlaStrip flags (eNlaStrip_Flag). */
const NLASTRIP_FLAG_ACTIVE: i32 = 1 << 0;
const NLASTRIP_FLAG_USR_INFLUENCE: i32 = 1 << 5;
const NLASTRIP_FLAG_USR_TIME: i32 = 1 << 6;
const NLASTRIP_FLAG_SYNC_LENGTH: i32 = 1 << 9;
const NLASTRIP_FLAG_REVERSE: i32 = 1 << 11;
const NLASTRIP_FLAG_MUTED: i32 = 1 << 12;
const NLASTRIP_FLAG_NO_TIME_MAP: i32 = 1 << 29;

/* eNlaStrip_Blend_Mode. */
#[cfg(test)]
const NLASTRIP_MODE_REPLACE: i32 = 0;
const NLASTRIP_MODE_ADD: i32 = 1;
const NLASTRIP_MODE_SUBTRACT: i32 = 2;
const NLASTRIP_MODE_MULTIPLY: i32 = 3;
const NLASTRIP_MODE_COMBINE: i32 = 4;

/* eNlaStrip_Extrapolate_Mode. */
const NLASTRIP_EXTEND_HOLD: i32 = 0;
const NLASTRIP_EXTEND_HOLD_FORWARD: i32 = 1;
const NLASTRIP_EXTEND_NOTHING: i32 = 2;

/* Layer::MixMode. */
const LAYER_MIX_REPLACE: i32 = 0;
const LAYER_MIX_OFFSET: i32 = 1;
const LAYER_MIX_ADD: i32 = 2;
const LAYER_MIX_SUBTRACT: i32 = 3;
const LAYER_MIX_MULTIPLY: i32 = 4;

const MINAFRAMEF: f32 = -1_048_574.0;
const MAXFRAMEF: f32 = 1_048_574.0;

/// Read AnimData from an ID block (or directly from an AnimData block).
pub fn anim_data(owner: ba_data_abi::blend::Value<'_>) -> Option<AnimData> {
    ba_data_abi::blend::rig::anim_data(owner)
}

/// Evaluate all animation on an ID: its NLA stack and active action, or the
/// active action alone when no NLA tracks exist (or NLA evaluation is off).
pub fn evaluate(data: &AnimData, actions: &[Action], frame: f32, base: &Values) -> Result<Values> {
    evaluate_with(data, actions, frame, base, &Stacks::new())
}

/// [`evaluate`] with the value F-Modifier stacks of the evaluated curves.
pub fn evaluate_with(
    data: &AnimData,
    actions: &[Action],
    frame: f32,
    base: &Values,
    stacks: &Stacks,
) -> Result<Values> {
    ensure!(frame.is_finite(), "non-finite animation frame");

    ensure!(
        data.influence.is_finite()
            && data.tracks.iter().flat_map(|t| &t.strips).all(|s| [
                s.influence,
                s.start,
                s.end,
                s.scale,
                s.repeat,
                s.actstart,
                s.actend,
                s.blend_in,
                s.blend_out
            ]
            .iter()
            .all(|x| x.is_finite())),
        "nonfinite NLA data"
    );
    let nla_enabled = !data.tracks.is_empty() && !has_flag(data.flags, ADT_NLA_EVAL_OFF);
    if !nla_enabled {
        if data.action == 0 {
            return Ok(base.clone());
        }
        let action = find_action(actions, data.action)?;
        return action_values(action, data.slot_handle, frame, base, stacks);
    }

    evaluate_nla(data, actions, frame, base, stacks)
}

/// Evaluate one layered action slot at frame, overlaid on base.
pub fn evaluate_action(action: &Action, slot: i32, frame: f32, base: &Values) -> Result<Values> {
    action_values(action, slot, frame, base, &Stacks::new())
}

fn action_values(
    action: &Action,
    slot: i32,
    frame: f32,
    base: &Values,
    stacks: &Stacks,
) -> Result<Values> {
    ensure!(frame.is_finite(), "non-finite animation frame");
    ensure!(
        action.layers.iter().all(|l| l.influence.is_finite()),
        "nonfinite layer influence"
    );
    let evaluated = evaluate_layers(action, slot, frame, stacks)?;
    let mut values = base.clone();
    values.extend(evaluated);
    ensure!(
        values.values().all(|x| x.is_finite()),
        "nonfinite animation result"
    );
    Ok(values)
}

fn find_action(actions: &[Action], old: u64) -> Result<&Action> {
    if actions.len() >= 16
        && let Ok(idx) = actions.binary_search_by_key(&old, |a| a.old)
    {
        return Ok(&actions[idx]);
    }
    actions
        .iter()
        .find(|action| action.old == old)
        .with_context(|| format!("missing action {old:#x}"))
}

fn has_flag(flags: i32, mask: i32) -> bool {
    flags & mask != 0
}

fn equalf(a: f32, b: f32) -> bool {
    (a - b).abs() < f32::EPSILON
}

fn evaluatable(curve: &FCurve, stacks: &Stacks) -> bool {
    !curve.rna_path.is_empty()
        && !has_flag(curve.flag, FCURVE_MUTED)
        && (!curve.keyframes.is_empty() || stacks.contains_key(&curve.old))
}

fn curve_value(curve: &FCurve, frame: f32, stacks: &Stacks) -> Result<f32> {
    if let Some(stack) = stacks.get(&curve.old) {
        stack.evaluate(curve, frame)
    } else {
        fcurve::evaluate(curve, frame)
    }
}

fn evaluate_fcurves(curves: &[FCurve], frame: f32, stacks: &Stacks) -> Result<Values> {
    let mut values = Values::new();
    for curve in curves {
        if !evaluatable(curve, stacks) {
            continue;
        }
        let value = curve_value(curve, frame, stacks)?;
        values.insert((curve.rna_path.clone(), curve.array_index), value);
    }
    ensure!(
        values.values().all(|x| x.is_finite()),
        "nonfinite animation result"
    );
    Ok(values)
}

/* ------------------------------------------------------------------------- */
/* Layered Actions                                                           */
/* ------------------------------------------------------------------------- */

fn evaluate_layers(action: &Action, slot: i32, frame: f32, stacks: &Stacks) -> Result<Values> {
    if slot == 0 {
        return Ok(Values::new());
    }
    let mut result = Values::new();
    for layer in &action.layers {
        if layer.influence <= 0.0 {
            continue;
        }
        let layer_result = evaluate_layer(layer, slot, frame, stacks)?;
        if layer_result.is_empty() {
            continue;
        }
        if result.is_empty() {
            /* No previous result: use this layer as-is, ignoring influence. */
            result = layer_result;
            continue;
        }
        blend_layer_results(&mut result, &layer_result, layer.influence, layer.mix_mode);
    }
    Ok(result)
}

fn evaluate_layer(layer: &ActionLayer, slot: i32, frame: f32, stacks: &Stacks) -> Result<Values> {
    let mut weak_result = Values::new();
    for strip in &layer.strips {
        if strip.strip_type != 0 {
            continue;
        }
        if !(strip.frame_start <= frame && frame <= strip.frame_end) {
            continue;
        }
        let Some(bag) = strip.channelbags.iter().find(|bag| bag.slot_handle == slot) else {
            continue;
        };
        let strip_result = evaluate_fcurves(&bag.fcurves, frame - strip.frame_offset, stacks)?;
        if strip_result.is_empty() {
            continue;
        }
        /* A result from the last frame of a strip is weak; keep looking for a
         * strong result from a following overlapping strip. */
        if strip.frame_end == frame {
            weak_result = strip_result;
            continue;
        }
        return Ok(strip_result);
    }
    Ok(weak_result)
}

fn blend_layer_results(result: &mut Values, layer_result: &Values, influence: f32, mix_mode: i32) {
    for (key, &value) in layer_result {
        match result.get(key).copied() {
            None => {
                result.insert(key.clone(), value * influence);
            }
            Some(last) => {
                let blended = match mix_mode {
                    LAYER_MIX_REPLACE => value * influence,
                    LAYER_MIX_OFFSET => influence * (1.0 - value) + last * value,
                    LAYER_MIX_ADD => last + value * influence,
                    LAYER_MIX_SUBTRACT => last - value * influence,
                    LAYER_MIX_MULTIPLY => last * (value * influence),
                    _ => last,
                };
                result.insert(key.clone(), blended);
            }
        }
    }
}

/* ------------------------------------------------------------------------- */
/* NLA Evaluation                                                            */
/* ------------------------------------------------------------------------- */

#[derive(Clone, Copy)]
enum Side {
    Within,
    Before,
    After,
}

struct SelectedStrip {
    action: u64,
    slot_handle: i32,
    blend_mode: i32,
    influence: f32,
    strip_time: f32,
}

fn evaluate_nla(
    data: &AnimData,
    actions: &[Action],
    frame: f32,
    base: &Values,
    stacks: &Stacks,
) -> Result<Values> {
    let tweaking = has_flag(data.flags, ADT_NLA_EDIT_ON);
    let tweaked_track = if tweaking {
        data.tracks
            .iter()
            .position(|track| has_flag(track.flags, NLATRACK_DISABLED))
    } else {
        None
    };
    let soloing = has_flag(data.flags, ADT_NLA_SOLO_TRACK);

    let mut has_strips = false;
    let mut selected = Vec::new();
    for (index, track) in data.tracks.iter().enumerate() {
        let is_tweaked = tweaked_track == Some(index);
        if !track_evaluatable(data, track, is_tweaked) {
            continue;
        }
        if !track.strips.is_empty() {
            has_strips = true;
        }
        if is_tweaked {
            if let Some(tweaked) = tweaked_strip(data, actions, track)?
                && let Some(strip) = select_strip(slice::from_ref(&tweaked), frame)
            {
                selected.push(strip);
            }
        } else if let Some(strip) = select_strip(&track.strips, frame) {
            selected.push(strip);
        }
    }

    if is_action_track_evaluated_without_nla(data, has_strips) {
        let action = find_action(actions, data.action)?;
        return action_values(action, data.slot_handle, frame, base, stacks);
    }

    /* The active Action is appended as the top-most NLA strip, unless soloing
     * or tweaking (where the tweaked strip above stands in for it). */
    if !tweaking && !soloing && data.action != 0 {
        let action = find_action(actions, data.action)?;
        let (actstart, actend) = action_key_range(action);
        let action_strip = NlaStrip {
            action: data.action,
            slot_handle: data.slot_handle,
            start: actstart,
            end: actend,
            actstart,
            actend,
            repeat: 1.0,
            scale: 1.0,
            influence: data.influence,
            blend_mode: data.blend_mode,
            extend_mode: data.extend_mode,
            flags: NLASTRIP_FLAG_USR_INFLUENCE | NLASTRIP_FLAG_NO_TIME_MAP,
            blend_in: 0.0,
            blend_out: 0.0,
        };
        if let Some(strip) = select_strip(slice::from_ref(&action_strip), frame) {
            selected.push(strip);
        }
    }

    let mut domain = BTreeSet::new();
    collect_domain(data, actions, &mut domain)?;

    let mut snapshot = Values::new();
    for strip in &selected {
        let action = find_action(actions, strip.action)?;
        let mut upper = Values::new();
        for curve in nla_slot_fcurves(action, strip.slot_handle) {
            if !evaluatable(curve, stacks) {
                continue;
            }
            let value = curve_value(curve, strip.strip_time, stacks)?;
            upper.insert((curve.rna_path.clone(), curve.array_index), value);
        }
        if strip.blend_mode == NLASTRIP_MODE_COMBINE {
            combine_rotations(
                &mut snapshot,
                &mut upper,
                &mut domain,
                base,
                strip.influence,
            );
        }
        for (key, upper_value) in upper {
            let default = base_default(base, &key);
            let lower = snapshot.get(&key).copied().unwrap_or(default);
            let blended = blend_nla(
                strip.blend_mode,
                lower,
                upper_value,
                strip.influence,
                &key,
                default,
            );
            snapshot.insert(key, blended);
        }
    }

    let mut values = base.clone();
    for key in domain {
        let value = snapshot
            .get(&key)
            .copied()
            .unwrap_or_else(|| base_default(base, &key));
        values.insert(key, value);
    }
    // Drop only non-finite channels (e.g. NLA COMBINE on negative scale with
    // fractional influence) so sibling channels on the same ID still evaluate.
    values.retain(|_, x| x.is_finite());
    Ok(values)
}

fn track_enabled(data: &AnimData, track: &NlaTrack) -> bool {
    if has_flag(data.flags, ADT_NLA_SOLO_TRACK) {
        has_flag(track.flags, NLATRACK_SOLO)
    } else {
        !has_flag(track.flags, NLATRACK_MUTED)
    }
}

fn track_evaluatable(data: &AnimData, track: &NlaTrack, tweaked: bool) -> bool {
    if has_flag(track.flags, NLATRACK_DISABLED) && !tweaked {
        return false;
    }
    track_enabled(data, track)
}

fn is_action_track_evaluated_without_nla(data: &AnimData, has_strips: bool) -> bool {
    data.action != 0 && !has_strips && !has_flag(data.flags, ADT_NLA_SOLO_TRACK | ADT_NLA_EDIT_ON)
}

fn tweaked_strip(
    data: &AnimData,
    actions: &[Action],
    track: &NlaTrack,
) -> Result<Option<NlaStrip>> {
    let Some(strip) = track
        .strips
        .iter()
        .find(|strip| has_flag(strip.flags, NLASTRIP_FLAG_ACTIVE))
        .or_else(|| {
            track
                .strips
                .iter()
                .find(|strip| strip.action == data.action && strip.slot_handle == data.slot_handle)
        })
    else {
        return Ok(None);
    };
    let mut tweaked = strip.clone();
    if has_flag(tweaked.flags, NLASTRIP_FLAG_SYNC_LENGTH)
        && let Some(action) = actions.iter().find(|action| action.old == tweaked.action)
    {
        let previous_actstart = tweaked.actstart;
        let (start, end) = action_slot_key_range(action, tweaked.slot_handle);
        tweaked.actstart = start;
        tweaked.actend = end;
        if tweaked.actend <= tweaked.actstart {
            tweaked.actend = tweaked.actstart + 1.0;
        }
        tweaked.start += (tweaked.actstart - previous_actstart) * tweaked.scale;
        let mapping = tweaked.scale * tweaked.repeat;
        if !equalf(mapping, 0.0) {
            let act_length = if tweaked.actend <= tweaked.actstart {
                1.0
            } else {
                tweaked.actend - tweaked.actstart
            };
            tweaked.end = act_length * mapping + tweaked.start;
        }
    }
    let in_place = !has_flag(data.flags, ADT_NLA_EDIT_NOMAP)
        && !has_flag(tweaked.flags, NLASTRIP_FLAG_USR_TIME);
    if !in_place {
        tweaked.extend_mode = NLASTRIP_EXTEND_HOLD;
        tweaked.flags |= NLASTRIP_FLAG_NO_TIME_MAP;
    }
    Ok(Some(tweaked))
}

fn collect_domain(data: &AnimData, actions: &[Action], domain: &mut BTreeSet<Key>) -> Result<()> {
    if !has_flag(data.flags, ADT_NLA_EDIT_ON) && data.action != 0 {
        let action = find_action(actions, data.action)?;
        add_action_domain(action, data.slot_handle, domain);
    }
    for track in &data.tracks {
        if !track_enabled(data, track) {
            continue;
        }
        for strip in &track.strips {
            if strip.action == 0 {
                continue;
            }
            let action = find_action(actions, strip.action)?;
            add_action_domain(action, strip.slot_handle, domain);
        }
    }
    Ok(())
}

fn add_action_domain(action: &Action, slot: i32, domain: &mut BTreeSet<Key>) {
    for curve in nla_slot_fcurves(action, slot) {
        if !curve.rna_path.is_empty() && !has_flag(curve.flag, FCURVE_MUTED) && !curve.keyframes.is_empty() {
            domain.insert((curve.rna_path.clone(), curve.array_index));
        }
    }
}

/// Channel bag lookup used by the NLA code: the first channel bag for a slot
/// across the action's layers and strips (Blender's fcurves_for_action_slot).
fn nla_slot_fcurves(action: &Action, slot: i32) -> &[FCurve] {
    if slot == 0 {
        return &[];
    }
    for layer in &action.layers {
        for strip in &layer.strips {
            if strip.strip_type != 0 {
                continue;
            }
            for bag in &strip.channelbags {
                if bag.slot_handle == slot {
                    return &bag.fcurves;
                }
            }
        }
    }
    &[]
}

fn select_strip(strips: &[NlaStrip], frame: f32) -> Option<SelectedStrip> {
    if strips.is_empty() {
        return None;
    }

    let mut chosen = None;
    for (index, strip) in strips.iter().enumerate() {
        let mut in_range = strip.start <= frame && frame <= strip.end;
        if has_flag(strip.flags, NLASTRIP_FLAG_NO_TIME_MAP) {
            match strip.extend_mode {
                NLASTRIP_EXTEND_HOLD => in_range = true,
                NLASTRIP_EXTEND_HOLD_FORWARD => in_range = frame >= strip.start,
                _ => {}
            }
        }
        if in_range {
            chosen = Some((index, Side::Within));
            break;
        }
        if frame < strip.start {
            if index == 0 {
                if strip.extend_mode == NLASTRIP_EXTEND_HOLD {
                    chosen = Some((index, Side::Before));
                }
            } else if strips[index - 1].extend_mode != NLASTRIP_EXTEND_NOTHING {
                chosen = Some((index - 1, Side::After));
            }
            break;
        }
        if frame > strip.end && index + 1 == strips.len() {
            if strip.extend_mode != NLASTRIP_EXTEND_NOTHING {
                chosen = Some((index, Side::After));
            }
            break;
        }
    }

    let (index, side) = chosen?;
    let strip = &strips[index];
    if has_flag(strip.flags, NLASTRIP_FLAG_MUTED) {
        return None;
    }
    let cframe = match side {
        Side::Within => frame,
        Side::Before => strip.start,
        Side::After => strip.end,
    };
    let influence = if has_flag(strip.flags, NLASTRIP_FLAG_USR_INFLUENCE) {
        strip.influence
    } else {
        nla_strip_influence(strip, cframe)
    };
    if influence <= 0.0 {
        return None;
    }
    let strip_time = if has_flag(strip.flags, NLASTRIP_FLAG_NO_TIME_MAP) {
        cframe
    } else {
        /* Strip-local F-Curves and the stored strip_time field are not part of
         * the snapshot, so time mapping is always analytic. */
        nla_strip_time(strip, cframe)
    };
    if strip.action == 0 {
        return None;
    }
    Some(SelectedStrip {
        action: strip.action,
        slot_handle: strip.slot_handle,
        blend_mode: strip.blend_mode,
        influence,
        strip_time,
    })
}

fn nla_strip_influence(strip: &NlaStrip, cframe: f32) -> f32 {
    let blend_in = strip.blend_in.abs();
    let blend_out = strip.blend_out.abs();
    if !equalf(blend_in, 0.0) && cframe <= strip.start + blend_in {
        return (cframe - strip.start).abs() / blend_in;
    }
    if !equalf(blend_out, 0.0) && cframe >= strip.end - blend_out {
        return (strip.end - cframe).abs() / blend_out;
    }
    1.0
}

fn nla_strip_time(strip: &NlaStrip, frame: f32) -> f32 {
    let repeat = if equalf(strip.repeat, 0.0) {
        1.0
    } else {
        strip.repeat
    };
    let scale = {
        let scale = if equalf(strip.scale, 0.0) {
            1.0
        } else {
            strip.scale
        };
        scale.abs()
    };
    let act_length = if strip.actend <= strip.actstart {
        1.0
    } else {
        strip.actend - strip.actstart
    };

    if has_flag(strip.flags, NLASTRIP_FLAG_REVERSE) {
        if equalf(frame, strip.end) && equalf(repeat, repeat.floor()) {
            strip.actstart
        } else {
            strip.actend - ((frame - strip.start) % (act_length * scale)) / scale
        }
    } else if equalf(frame, strip.end) && equalf(repeat, repeat.floor()) {
        strip.actend
    } else {
        strip.actstart + ((frame - strip.start) % (act_length * scale)) / scale
    }
}

#[derive(Clone, Copy)]
enum MixMode {
    Add,
    Multiply,
    Quaternion,
    AxisAngle,
}

/// RNA property mix mode as detected by Blender's NLA code.
fn property_mix_mode(path: &str) -> MixMode {
    let last = path.rsplit('.').next().unwrap_or(path);
    match last {
        "scale" | "delta_scale" | "custom_shape_scale_xyz" | "bbone_scalein" | "bbone_scaleout" => {
            MixMode::Multiply
        }
        "rotation_quaternion" | "delta_rotation_quaternion" => MixMode::Quaternion,
        "rotation_axis_angle" | "delta_rotation_axis_angle" => MixMode::AxisAngle,
        _ => MixMode::Add,
    }
}

fn base_default(base: &Values, key: &Key) -> f32 {
    let mode = property_mix_mode(&key.0);
    let fallback = match mode {
        MixMode::Multiply => 1.0,
        MixMode::Quaternion if key.1 == 0 => 1.0,
        _ => match key.0.as_str() {
            "lens" => 50.0,
            "sensor_width" => 36.0,
            "sensor_height" => 24.0,
            "clip_start" => 0.1,
            "clip_end" => 1000.0,
            "ortho_scale" => 6.0,
            "energy" => 10.0,
            "spot_size" => std::f32::consts::FRAC_PI_4,
            "spot_blend" => 0.15,
            "temperature" => 6500.0,
            _ if key.0.ends_with(".influence") => 1.0,
            _ => 0.0,
        },
    };
    let mut value = base.get(key).copied().unwrap_or(fallback);
    if matches!(mode, MixMode::Multiply) && equalf(value, 0.0) {
        value = 1.0;
    }
    value
}

/// NLA COMBINE accumulates rotations as lower * upper^influence. Scalar
/// addition changes both the rotation axis and the norm for partial tracks.
fn combine_rotations(
    snapshot: &mut Values,
    upper: &mut Values,
    domain: &mut BTreeSet<Key>,
    base: &Values,
    influence: f32,
) {
    use glam::{Quat, Vec3};
    let paths: BTreeSet<_> = upper
        .keys()
        .filter(|(path, _)| matches!(property_mix_mode(path), MixMode::Quaternion))
        .map(|(path, _)| path.clone())
        .collect();
    for path in paths {
        let mut lower = [0.; 4];
        let mut strip = [0.; 4];
        for i in 0..4 {
            let key = (path.clone(), i as i32);
            lower[i] = snapshot
                .get(&key)
                .copied()
                .unwrap_or_else(|| base_default(base, &key));
            strip[i] = upper
                .remove(&key)
                .unwrap_or_else(|| base_default(base, &key));
        }
        let normalized = |[w, x, y, z]: [f32; 4]| {
            let q = Quat::from_xyzw(x, y, z, w);
            if q.length_squared() > 0.0 {
                q.normalize()
            } else {
                Quat::IDENTITY
            }
        };
        let q = normalized(strip);
        let angle = influence * q.w.clamp(-1., 1.).acos();
        let (sin, cos) = angle.sin_cos();
        let xyz = Vec3::new(q.x, q.y, q.z).normalize_or_zero() * sin;
        let result = normalized(lower) * Quat::from_xyzw(xyz.x, xyz.y, xyz.z, cos);
        for (i, value) in [result.w, result.x, result.y, result.z]
            .into_iter()
            .enumerate()
        {
            let key = (path.clone(), i as i32);
            domain.insert(key.clone());
            snapshot.insert(key, value);
        }
    }
}
fn blend_nla(blend_mode: i32, lower: f32, upper: f32, influence: f32, key: &Key, base: f32) -> f32 {
    if equalf(influence, 0.0) {
        return lower;
    }
    match blend_mode {
        NLASTRIP_MODE_ADD => lower + (upper * influence),
        NLASTRIP_MODE_SUBTRACT => lower - (upper * influence),
        NLASTRIP_MODE_MULTIPLY => influence * (lower * upper) + (1.0 - influence) * lower,
        NLASTRIP_MODE_COMBINE => match property_mix_mode(&key.0) {
            MixMode::Multiply => {
                let base = if equalf(base, 0.0) { 1.0 } else { base };
                lower * (upper / base).powf(influence)
            }
            MixMode::Add | MixMode::AxisAngle | MixMode::Quaternion => {
                lower + (upper - base) * influence
            }
        },
        /* REPLACE and unknown blend modes fall back to linear interpolation. */
        _ => lower * (1.0 - influence) + (upper * influence),
    }
}

/* ------------------------------------------------------------------------- */
/* Action Key Range                                                          */
/* ------------------------------------------------------------------------- */

fn include_curve_range(
    curve: &FCurve,
    include_modifiers: bool,
    min: &mut f32,
    max: &mut f32,
    found: &mut bool,
) {
    if let (Some(first), Some(last)) = (curve.keyframes.first(), curve.keyframes.last()) {
        *min = min.min(first.frame);
        *max = max.max(last.frame);
        *found = true;
    }
    if include_modifiers && let Some(cycles) = curve.cycles {
        if cycles.before_mode != 0 {
            *min = MINAFRAMEF;
        }
        if cycles.after_mode != 0 {
            *max = MAXFRAMEF;
        }
        *found = true;
    }
}

fn finish_range(min: f32, max: f32, found: bool) -> (f32, f32) {
    if found {
        (min.max(MINAFRAMEF), max.min(MAXFRAMEF))
    } else {
        (0.0, 0.0)
    }
}

fn key_range<'a>(curves: impl Iterator<Item = &'a FCurve>, include_modifiers: bool) -> (f32, f32) {
    let mut min = 999_999_999.0_f32;
    let mut max = -999_999_999.0_f32;
    let mut found = false;
    for curve in curves {
        include_curve_range(curve, include_modifiers, &mut min, &mut max, &mut found);
    }
    finish_range(min, max, found)
}

/// Frame range of all keys in the action (all layers, strips, slots and
/// bags), including modifier extents, with a non-zero length ensured.
fn action_key_range(action: &Action) -> (f32, f32) {
    let mut min = 999_999_999.0_f32;
    let mut max = -999_999_999.0_f32;
    let mut found = false;
    for layer in &action.layers {
        for strip in &layer.strips {
            if strip.strip_type != 0 {
                continue;
            }
            for bag in &strip.channelbags {
                for curve in &bag.fcurves {
                    include_curve_range(curve, true, &mut min, &mut max, &mut found);
                }
            }
        }
    }
    let (start, mut end) = finish_range(min, max, found);
    if end <= start {
        end = start + 1.0;
    }
    (start, end)
}

fn action_slot_key_range(action: &Action, slot: i32) -> (f32, f32) {
    key_range(nla_slot_fcurves(action, slot).iter(), false)
}

/* ------------------------------------------------------------------------- */
/* Tests                                                                     */
/* ------------------------------------------------------------------------- */

#[cfg(test)]
mod tests {
    use super::*;
    use ba_data_abi::blend::rig::{ActionChannelBag, ActionSlot, ActionStrip, Keyframe};

    fn linear(path: &str, index: i32, points: &[(f32, f32)]) -> FCurve {
        let keyframes = points
            .iter()
            .map(|&(frame, value)| Keyframe {
                frame,
                value,
                co: [frame, value],
                interpolation: 1,
                ..Keyframe::default()
            })
            .collect();
        FCurve {
            rna_path: path.to_owned(),
            array_index: index,
            keyframes,
            ..FCurve::default()
        }
    }

    fn constant(path: &str, index: i32, value: f32) -> FCurve {
        linear(path, index, &[(0.0, value), (10.0, value)])
    }

    fn strip(start: f32, end: f32, offset: f32, slot: i32, curves: Vec<FCurve>) -> ActionStrip {
        ActionStrip {
            old: 0,
            strip_type: 0,
            data_index: 0,
            frame_start: start,
            frame_end: end,
            frame_offset: offset,
            channelbags: vec![ActionChannelBag {
                old: 0,
                name: "OBTest".into(),
                slot_handle: slot,
                groups: Vec::new(),
                fcurves: curves,
            }],
        }
    }

    fn layer(name: &str, influence: f32, mix_mode: i32, strips: Vec<ActionStrip>) -> ActionLayer {
        ActionLayer {
            old: 0,
            name: name.into(),
            influence,
            flags: 1,
            mix_mode,
            strips,
        }
    }

    fn action(old: u64, slot: i32, curves: Vec<FCurve>) -> Action {
        let strips = vec![strip(f32::NEG_INFINITY, f32::INFINITY, 0.0, slot, curves)];
        Action {
            old,
            name: "Test".into(),
            frame_start: 0.0,
            frame_end: 10.0,
            idroot: 0,
            fcurves: Vec::new(),
            slots: vec![ActionSlot {
                old: old + 1,
                name: "OBTest".into(),
                idtype: 1,
                handle: slot,
                flag: 0,
            }],
            layers: vec![layer("Layer", 1.0, 0, strips)],
        }
    }

    fn nla_strip(
        action: u64,
        slot: i32,
        start: f32,
        end: f32,
        actstart: f32,
        actend: f32,
    ) -> NlaStrip {
        NlaStrip {
            action,
            slot_handle: slot,
            start,
            end,
            actstart,
            actend,
            repeat: 1.0,
            scale: 1.0,
            influence: 1.0,
            blend_mode: NLASTRIP_MODE_REPLACE,
            extend_mode: NLASTRIP_EXTEND_NOTHING,
            flags: 0,
            blend_in: 0.0,
            blend_out: 0.0,
        }
    }

    fn anim_data(action: u64, slot: i32, tracks: Vec<NlaTrack>) -> AnimData {
        AnimData {
            action,
            slot_handle: slot,
            influence: 1.0,
            blend_mode: NLASTRIP_MODE_REPLACE,
            extend_mode: NLASTRIP_EXTEND_HOLD,
            flags: 0,
            tracks,
        }
    }

    fn key(path: &str, index: i32) -> Key {
        (path.to_owned(), index)
    }

    #[track_caller]
    fn check(values: &Values, path: &str, index: i32, expected: f32) {
        let key = key(path, index);
        let actual = *values
            .get(&key)
            .unwrap_or_else(|| panic!("missing channel {path}[{index}]"));
        assert!(
            (actual - expected).abs() < 1.0e-5,
            "{path}[{index}] = {actual}, expected {expected}"
        );
    }

    #[test]
    fn layered_slot_offset_and_base() {
        let mut action = action(
            0x100,
            7,
            vec![linear("location", 0, &[(0.0, 0.0), (10.0, 10.0)])],
        );
        action.layers[0].strips[0].frame_start = 0.0;
        action.layers[0].strips[0].frame_end = 10.0;
        action.layers[0].strips[0].frame_offset = 2.0;
        action.slots.push(ActionSlot {
            old: 0x102,
            name: "OBOther".into(),
            idtype: 1,
            handle: 9,
            flag: 0,
        });
        action.layers[0].strips[0]
            .channelbags
            .push(ActionChannelBag {
                old: 0,
                name: "OBOther".into(),
                slot_handle: 9,
                groups: Vec::new(),
                fcurves: vec![constant("location", 1, 99.0)],
            });

        let mut base = Values::new();
        base.insert(key("location", 0), 50.0);
        base.insert(key("other", 0), 3.0);

        let values = evaluate_action(&action, 7, 5.0, &base).unwrap();
        check(&values, "location", 0, 3.0);
        check(&values, "other", 0, 3.0);
        assert!(!values.contains_key(&key("location", 1)));

        let values = evaluate_action(&action, 9, 5.0, &base).unwrap();
        check(&values, "location", 1, 99.0);
        check(&values, "location", 0, 50.0);
    }

    #[test]
    fn layered_blending_first_layer_ignores_influence() {
        let mut action = action(0x100, 7, Vec::new());
        action.layers = vec![
            layer(
                "First",
                0.25,
                0,
                vec![strip(
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                    0.0,
                    7,
                    vec![constant("a", 0, 10.0)],
                )],
            ),
            layer(
                "Blend",
                0.5,
                LAYER_MIX_ADD,
                vec![strip(
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                    0.0,
                    7,
                    vec![constant("a", 0, 4.0), constant("b", 0, 8.0)],
                )],
            ),
            layer(
                "Multiply",
                0.5,
                LAYER_MIX_MULTIPLY,
                vec![strip(
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                    0.0,
                    7,
                    vec![constant("a", 0, 3.0)],
                )],
            ),
            layer(
                "Replace",
                0.25,
                LAYER_MIX_REPLACE,
                vec![strip(
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                    0.0,
                    7,
                    vec![constant("a", 0, 20.0)],
                )],
            ),
        ];
        let values = evaluate_action(&action, 7, 5.0, &Values::new()).unwrap();
        /* a: 10 -> +4*0.5=12 -> *3*0.5=18 -> replace 20*0.25=5 */
        check(&values, "a", 0, 5.0);
        check(&values, "b", 0, 4.0);
    }

    #[test]
    fn layered_subtract_and_weak_last_frame() {
        let mut action = action(0x100, 7, Vec::new());
        action.layers = vec![
            layer(
                "Base",
                1.0,
                0,
                vec![strip(0.0, 5.0, 0.0, 7, vec![constant("v", 0, 10.0)])],
            ),
            layer(
                "Next",
                1.0,
                0,
                vec![strip(5.0, 10.0, 0.0, 7, vec![constant("v", 0, 20.0)])],
            ),
            layer(
                "Sub",
                0.5,
                LAYER_MIX_SUBTRACT,
                vec![strip(
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                    0.0,
                    7,
                    vec![constant("v", 0, 2.0)],
                )],
            ),
        ];
        /* At frame 5 both strips contain 5: first is weak (last frame), second
         * is strong, then subtract 2*0.5. */
        let values = evaluate_action(&action, 7, 5.0, &Values::new()).unwrap();
        check(&values, "v", 0, 19.0);
        /* Frame 4 is strong in the first strip. */
        let values = evaluate_action(&action, 7, 4.0, &Values::new()).unwrap();
        check(&values, "v", 0, 9.0);
    }

    #[test]
    fn nla_fallback_and_eval_off() {
        let action = action(0x100, 7, vec![linear("x", 0, &[(0.0, 0.0), (10.0, 10.0)])]);
        let actions = vec![action];
        let mut data = anim_data(0x100, 7, Vec::new());
        data.influence = 0.25;
        let values = evaluate(&data, &actions, 4.0, &Values::new()).unwrap();
        check(&values, "x", 0, 4.0);

        data.flags = ADT_NLA_EVAL_OFF;
        data.tracks.push(NlaTrack {
            flags: 0,
            strips: vec![nla_strip(0x100, 7, 0.0, 10.0, 0.0, 10.0)],
        });
        let values = evaluate(&data, &actions, 4.0, &Values::new()).unwrap();
        check(&values, "x", 0, 4.0);
    }

    #[test]
    fn nla_clip_mapping_extrapolation_and_domain_reset() {
        let action = action(0x100, 7, vec![linear("x", 0, &[(0.0, 0.0), (10.0, 10.0)])]);
        let actions = vec![action];
        let mut data = anim_data(
            0,
            0,
            vec![NlaTrack {
                flags: 0,
                strips: vec![nla_strip(0x100, 7, 0.0, 10.0, 0.0, 10.0)],
            }],
        );
        let values = evaluate(&data, &actions, 5.0, &Values::new()).unwrap();
        check(&values, "x", 0, 5.0);

        /* Outside the strip with Extend Nothing: touched channel resets. */
        let mut base = Values::new();
        base.insert(key("x", 0), 3.0);
        let values = evaluate(&data, &actions, 11.0, &base).unwrap();
        check(&values, "x", 0, 3.0);
        let values = evaluate(&data, &actions, 11.0, &Values::new()).unwrap();
        check(&values, "x", 0, 0.0);

        /* Extend Hold before/after, Hold Forward before first. */
        data.tracks[0].strips[0].extend_mode = NLASTRIP_EXTEND_HOLD;
        let values = evaluate(&data, &actions, 11.0, &Values::new()).unwrap();
        check(&values, "x", 0, 10.0);
        let values = evaluate(&data, &actions, -2.0, &Values::new()).unwrap();
        check(&values, "x", 0, 0.0);
        data.tracks[0].strips[0].extend_mode = NLASTRIP_EXTEND_HOLD_FORWARD;
        let values = evaluate(&data, &actions, -2.0, &Values::new()).unwrap();
        check(&values, "x", 0, 0.0);
        let values = evaluate(&data, &actions, 11.0, &Values::new()).unwrap();
        check(&values, "x", 0, 10.0);
    }

    #[test]
    fn nla_reverse_repeat_and_scale_mapping() {
        let action = action(0x100, 7, vec![linear("x", 0, &[(0.0, 0.0), (10.0, 10.0)])]);
        let actions = vec![action];
        let mut data = anim_data(
            0,
            0,
            vec![NlaTrack {
                flags: 0,
                strips: vec![nla_strip(0x100, 7, 0.0, 10.0, 0.0, 10.0)],
            }],
        );
        data.tracks[0].strips[0].flags = NLASTRIP_FLAG_REVERSE;
        let values = evaluate(&data, &actions, 2.0, &Values::new()).unwrap();
        check(&values, "x", 0, 8.0);
        let values = evaluate(&data, &actions, 10.0, &Values::new()).unwrap();
        check(&values, "x", 0, 0.0);

        data.tracks[0].strips[0].flags = 0;
        data.tracks[0].strips[0].repeat = 2.0;
        data.tracks[0].strips[0].end = 20.0;
        let values = evaluate(&data, &actions, 15.0, &Values::new()).unwrap();
        check(&values, "x", 0, 5.0);

        data.tracks[0].strips[0].repeat = 1.0;
        data.tracks[0].strips[0].scale = 2.0;
        data.tracks[0].strips[0].end = 20.0;
        let values = evaluate(&data, &actions, 6.0, &Values::new()).unwrap();
        check(&values, "x", 0, 3.0);
    }

    #[test]
    fn nla_blend_inout_user_influence_and_blend_modes() {
        let action = action(0x100, 7, vec![constant("x", 0, 2.0)]);
        let actions = vec![action];
        let mut data = anim_data(
            0,
            0,
            vec![NlaTrack {
                flags: 0,
                strips: vec![nla_strip(0x100, 7, 0.0, 10.0, 0.0, 10.0)],
            }],
        );
        data.tracks[0].strips[0].extend_mode = NLASTRIP_EXTEND_HOLD;
        data.tracks[0].strips[0].blend_in = 2.0;
        data.tracks[0].strips[0].blend_out = 0.0;
        let values = evaluate(&data, &actions, 1.0, &Values::new()).unwrap();
        check(&values, "x", 0, 1.0); /* 2 * 0.5 */
        let values = evaluate(&data, &actions, 0.0, &Values::new()).unwrap();
        check(&values, "x", 0, 0.0); /* influence 0 -> reset default */

        data.tracks[0].strips[0].blend_in = 0.0;
        data.tracks[0].strips[0].blend_out = 2.0;
        let values = evaluate(&data, &actions, 9.0, &Values::new()).unwrap();
        check(&values, "x", 0, 1.0); /* 2 * 0.5 */

        data.tracks[0].strips[0].blend_out = 0.0;
        data.tracks[0].strips[0].flags = NLASTRIP_FLAG_USR_INFLUENCE;
        data.tracks[0].strips[0].influence = 0.25;
        let values = evaluate(&data, &actions, 5.0, &Values::new()).unwrap();
        check(&values, "x", 0, 0.5);

        data.tracks[0].strips[0].influence = 1.0;
        data.tracks[0].strips[0].blend_mode = NLASTRIP_MODE_ADD;
        let values = evaluate(&data, &actions, 5.0, &Values::new()).unwrap();
        check(&values, "x", 0, 2.0);
        data.tracks[0].strips[0].blend_mode = NLASTRIP_MODE_SUBTRACT;
        let values = evaluate(&data, &actions, 5.0, &Values::new()).unwrap();
        check(&values, "x", 0, -2.0);

        /* Proportional property (scale) defaults to 1 and multiplies/combines. */
        let scale_action = self::action(0x200, 7, vec![constant("scale", 0, 2.0)]);
        let scale_actions = vec![scale_action];
        let mut scale_data = anim_data(
            0,
            0,
            vec![NlaTrack {
                flags: 0,
                strips: vec![nla_strip(0x200, 7, 0.0, 10.0, 0.0, 10.0)],
            }],
        );
        scale_data.tracks[0].strips[0].blend_mode = NLASTRIP_MODE_MULTIPLY;
        let values = evaluate(&scale_data, &scale_actions, 5.0, &Values::new()).unwrap();
        check(&values, "scale", 0, 2.0);
        scale_data.tracks[0].strips[0].blend_mode = NLASTRIP_MODE_COMBINE;
        let values = evaluate(&scale_data, &scale_actions, 5.0, &Values::new()).unwrap();
        check(&values, "scale", 0, 2.0);

        /* Quaternion properties default to the unit quaternion. */
        let quat_action = self::action(0x300, 7, vec![constant("rotation_quaternion", 0, 0.5)]);
        let quat_actions = vec![quat_action];
        let mut quat_data = anim_data(
            0,
            0,
            vec![NlaTrack {
                flags: 0,
                strips: vec![{
                    let mut strip = nla_strip(0x300, 7, 0.0, 10.0, 0.0, 10.0);
                    strip.flags = NLASTRIP_FLAG_USR_INFLUENCE;
                    strip.influence = 0.5;
                    strip
                }],
            }],
        );
        let values = evaluate(&quat_data, &quat_actions, 5.0, &Values::new()).unwrap();
        check(&values, "rotation_quaternion", 0, 0.75);
        quat_data.tracks[0].strips[0].flags |= NLASTRIP_FLAG_MUTED;
        let values = evaluate(&quat_data, &quat_actions, 5.0, &Values::new()).unwrap();
        check(&values, "rotation_quaternion", 0, 1.0);
    }

    #[test]
    fn nla_track_stacking_solo_mute_and_active_action_track() {
        let base_action = action(0x100, 7, vec![constant("x", 0, 5.0)]);
        let top_action = action(0x200, 7, vec![constant("x", 0, 2.0)]);
        let actions = vec![base_action, top_action];
        let mut data = anim_data(
            0,
            0,
            vec![
                NlaTrack {
                    flags: 0,
                    strips: vec![nla_strip(0x100, 7, 0.0, 10.0, 0.0, 10.0)],
                },
                NlaTrack {
                    flags: 0,
                    strips: vec![{
                        let mut strip = nla_strip(0x200, 7, 0.0, 10.0, 0.0, 10.0);
                        strip.blend_mode = NLASTRIP_MODE_ADD;
                        strip
                    }],
                },
            ],
        );
        let values = evaluate(&data, &actions, 5.0, &Values::new()).unwrap();
        check(&values, "x", 0, 7.0);

        /* Muted top track leaves the lower track's value. */
        data.tracks[1].flags = NLATRACK_MUTED;
        let values = evaluate(&data, &actions, 5.0, &Values::new()).unwrap();
        check(&values, "x", 0, 5.0);

        /* Solo only evaluates the soloed track. */
        data.flags = ADT_NLA_SOLO_TRACK;
        data.tracks[1].flags = NLATRACK_SOLO;
        data.tracks[1].strips[0].blend_mode = NLASTRIP_MODE_REPLACE;
        let values = evaluate(&data, &actions, 5.0, &Values::new()).unwrap();
        check(&values, "x", 0, 2.0);

        /* Active action track on top of an NLA stack with an inactive strip. */
        let active = action(0x300, 7, vec![linear("y", 0, &[(0.0, 0.0), (10.0, 10.0)])]);
        let actions = vec![active];
        let mut data = anim_data(
            0x300,
            7,
            vec![NlaTrack {
                flags: 0,
                strips: vec![nla_strip(0x300, 7, 100.0, 200.0, 100.0, 200.0)],
            }],
        );
        data.influence = 0.5;
        let values = evaluate(&data, &actions, 5.0, &Values::new()).unwrap();
        check(&values, "y", 0, 2.5);
    }

    #[test]
    fn nla_combine_rotates_about_the_lower_frame() {
        let path = "rotation_quaternion";
        let q = std::f32::consts::FRAC_1_SQRT_2;
        let mut lower = Values::from([((path.into(), 0), q), ((path.into(), 1), q)]);
        let mut upper = Values::from([((path.into(), 0), 0.), ((path.into(), 2), 1.)]);
        combine_rotations(
            &mut lower,
            &mut upper,
            &mut BTreeSet::new(),
            &Values::new(),
            0.5,
        );
        // Rx(90) followed by a local Ry(90).
        for i in 0..4 {
            check(&lower, path, i, 0.5);
        }
        assert!(upper.is_empty());
    }
    #[test]
    fn unslotted_legacy_fcurves_are_ignored() {
        let legacy = Action {
            old: 0x100,
            name: "Legacy".into(),
            frame_start: 0.0,
            frame_end: 10.0,
            idroot: 0,
            fcurves: vec![constant("location", 0, 42.0)],
            slots: Vec::new(),
            layers: Vec::new(),
        };
        let mut base = Values::new();
        base.insert(key("location", 0), 3.0);

        let direct = evaluate_action(&legacy, 7, 5.0, &base).unwrap();
        check(&direct, "location", 0, 3.0);

        let nla = anim_data(
            0x100,
            7,
            vec![NlaTrack {
                flags: 0,
                strips: vec![nla_strip(0x100, 7, 0.0, 10.0, 0.0, 10.0)],
            }],
        );
        let stacked = evaluate(&nla, &[legacy], 5.0, &base).unwrap();
        check(&stacked, "location", 0, 3.0);
    }

    #[test]
    fn missing_action_is_an_error() {
        let data = anim_data(0x999, 7, Vec::new());
        assert!(evaluate(&data, &[], 0.0, &Values::new()).is_err());
    }
}
