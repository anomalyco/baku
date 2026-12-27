//! Keyable channels, stored as custom properties with ordinary F-curves.

use super::*;
use ba_blend::rig::{Action, FCurve};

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
fn own_action(blend: &ba_blend::Blend<'_>, object: ba_blend::Value<'_>) -> Option<(Action, i32)> {
    let data = ba_blend::rig::anim_data(object)?;
    if data.action == 0 {
        return None;
    }
    let action = ba_blend::rig::action(blend.get(data.action)?)?;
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

fn stored(object: ba_blend::Value<'_>, name: &str, width: usize) -> Option<[f32; 4]> {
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
    blend: &ba_blend::Blend<'_>,
    object: ba_blend::Value<'_>,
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
            && let Some(data) = ba_blend::rig::anim_data(object)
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
    Ok(out)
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
        ba_blend::rig::anim_data(value).ok_or_else(|| fail("keyed object lost its action"))?;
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
