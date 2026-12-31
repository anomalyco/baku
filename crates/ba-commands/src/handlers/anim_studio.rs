//! Anim Studio handlers: full-body IK and timeline provenance commands.

use crate::CommandContext;
use ba_anim::fullbody_ik::{FullBodyIkRequest, solve_fullbody_ik};
use ba_anim::key_author::{
    AuthoredKey, KeyAuthor, KeyEase, KeyLockError, SCHEMA as TIMELINE_SCHEMA, StudioTimelineMeta,
    TrackClipMeta, compute_sparkline,
};
use crate::HandlerRegistry;
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Value, json};

pub const TIMELINE_PROP: &str = "baku_anim_studio";

fn invalid(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message.into())
}

fn internal(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InternalError, message.into())
}

fn lock_error(error: KeyLockError) -> CommandError {
    match error {
        KeyLockError::AnimatorLocked {
            actor,
            clip,
            frame,
        } => CommandError::new(
            ErrorCode::InvalidState,
            format!("keyframe {frame} of {actor}/{clip} is locked by an animator"),
        )
        .with_hint("Set respect_animator_locks=false only when intentionally overriding an animator key."),
        KeyLockError::InvalidInput(message) => invalid(message),
    }
}

fn active_scene(ctx: &mut CommandContext<'_>) -> Result<ba_core::dom::Handle, CommandError> {
    ctx.engine
        .active_scene()
        .map_err(|e| internal(format!("reading the active scene: {e}")))
}

fn load_meta(engine: &NativeEngine) -> StudioTimelineMeta {
    let Some(scene) = engine.active_scene().ok() else {
        return StudioTimelineMeta::default();
    };
    let Some(text) = engine
        .idprop_get(scene, TIMELINE_PROP)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
    else {
        return StudioTimelineMeta::default();
    };
    let mut meta: StudioTimelineMeta =
        serde_json::from_str(&text).unwrap_or_else(|_| StudioTimelineMeta::default());
    meta.schema = TIMELINE_SCHEMA.to_string();
    meta
}

fn store_meta(ctx: &mut CommandContext<'_>, meta: &StudioTimelineMeta) -> Result<(), CommandError> {
    let scene = active_scene(ctx)?;
    let text = serde_json::to_string(meta)
        .map_err(|e| internal(format!("encoding timeline metadata: {e}")))?;
    ctx.engine
        .idprop_set(scene, TIMELINE_PROP, Value::String(text))
        .map_err(|e| internal(format!("storing timeline metadata: {e}")))
}

fn scene_frame_end(engine: &NativeEngine) -> i32 {
    engine
        .active_scene()
        .ok()
        .and_then(|scene| engine.value(scene).ok().map(|s| s.int("r.efra") as i32))
        .unwrap_or(250)
        .max(1)
}

fn scene_fps(engine: &NativeEngine) -> f32 {
    engine
        .active_scene()
        .ok()
        .and_then(|scene| {
            engine.value(scene).ok().map(|s| {
                let num = s.int("r.frs_sec").max(1) as f32;
                let base = s.float("r.frs_sec_base");
                let base = if base.is_finite() && base > 0.0 { base } else { 1.0 };
                num / base
            })
        })
        .unwrap_or(24.0)
}

fn action_for_actor<'a>(
    doc: &'a ba_data_abi::blend::Blend<'_>,
    actor: &str,
) -> Option<(ba_data_abi::blend::Value<'a>, ba_data_abi::blend::rig::Action)> {
    let ob = doc.ids("OB").find(|o| o.id_name() == actor)?;
    let anim = ba_data_abi::blend::rig::anim_data(ob)?;
    if anim.action == 0 {
        return None;
    }
    let raw = doc.get(anim.action)?;
    let action = ba_data_abi::blend::rig::action(raw)?;
    Some((raw, action))
}

fn actor_samples(engine: &NativeEngine, actor: &str, length: i32) -> Vec<(i32, Vec<f32>)> {
    let doc = engine.document();
    let Some((_raw, action)) = action_for_actor(doc, actor) else {
        return Vec::new();
    };
    let curves: Vec<&ba_data_abi::blend::rig::FCurve> = action
        .fcurves
        .iter()
        .chain(action.channelbags().flat_map(|bag| bag.fcurves.iter()))
        .collect();
    if curves.is_empty() {
        return Vec::new();
    }
    let len = length.clamp(1, 512);
    let mut samples = Vec::with_capacity(len as usize);
    for frame in 1..=len {
        let mut values = Vec::with_capacity(curves.len());
        for curve in &curves {
            values.push(ba_anim::fcurve::evaluate(curve, frame as f32).unwrap_or(0.0));
        }
        samples.push((frame, values));
    }
    samples
}

fn enrich_tracks(engine: &NativeEngine) -> Vec<TrackClipMeta> {
    let mut tracks = Vec::new();
    let scene_len = scene_frame_end(engine);
    let fps = scene_fps(engine);
    let doc = engine.document();
    for ob in doc.ids("OB") {
        let actor = ob.id_name().to_string();
        let Some(anim) = ba_data_abi::blend::rig::anim_data(ob) else {
            continue;
        };
        if anim.action == 0 {
            continue;
        }
        let Some(raw) = doc.get(anim.action) else {
            continue;
        };
        let Some(action) = ba_data_abi::blend::rig::action(raw) else {
            continue;
        };
        let mut frames = std::collections::BTreeSet::new();
        for curve in action
            .fcurves
            .iter()
            .chain(action.slot_fcurves(anim.slot_handle))
        {
            for key in curve.keys() {
                if key.frame.is_finite() {
                    frames.insert(key.frame.round() as i32);
                }
            }
        }
        let keys: Vec<AuthoredKey> = frames
            .into_iter()
            .map(|frame| AuthoredKey {
                frame,
                author: KeyAuthor::Animator,
                ease_in: KeyEase::Auto,
                ease_out: KeyEase::Auto,
            })
            .collect();
        let (start, end) = if action.frame_end > action.frame_start {
            (
                action.frame_start.round() as i32,
                action.frame_end.round() as i32,
            )
        } else {
            let max = keys.iter().map(|k| k.frame).max().unwrap_or(scene_len);
            (1, max)
        };
        let length = (end - start + 1).max(1);
        tracks.push(TrackClipMeta {
            actor,
            clip: action.name,
            length,
            fps,
            looping: false,
            keys,
            sparkline: Vec::new(),
        });
    }
    tracks
}

fn require_str<'a>(params: &'a Value, key: &str) -> Result<&'a str, CommandError> {
    params
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid(format!("invalid parameters for '{key}': expected non-empty string")))
}

fn require_i32(params: &Value, key: &str) -> Result<i32, CommandError> {
    params
        .get(key)
        .and_then(Value::as_i64)
        .and_then(|v| i32::try_from(v).ok())
        .ok_or_else(|| invalid(format!("invalid parameters for '{key}': expected integer")))
}

fn parse_author(value: Option<&Value>, default: KeyAuthor) -> Result<KeyAuthor, CommandError> {
    match value {
        None | Some(Value::Null) => Ok(default),
        Some(Value::String(s)) => match s.as_str() {
            "animator" => Ok(KeyAuthor::Animator),
            "agent" => Ok(KeyAuthor::Agent),
            _ => Err(invalid("author must be 'animator' or 'agent'")),
        },
        _ => Err(invalid("author must be 'animator' or 'agent'")),
    }
}

fn parse_ease(value: Option<&Value>, field: &str) -> Result<Option<KeyEase>, CommandError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Ok(Some(KeyEase::Auto)),
            "linear" => Ok(Some(KeyEase::Linear)),
            "step" => Ok(Some(KeyEase::Step)),
            "ease" => Ok(Some(KeyEase::Ease)),
            _ => Err(invalid(format!(
                "{field} must be one of auto, linear, step, ease"
            ))),
        },
        _ => Err(invalid(format!(
            "{field} must be one of auto, linear, step, ease"
        ))),
    }
}

fn resolved_clip(meta: &StudioTimelineMeta, clip: Option<&str>) -> String {
    match clip {
        Some(c) if !c.trim().is_empty() => c.to_string(),
        _ => {
            if meta.active_clip.trim().is_empty() {
                "default".to_string()
            } else {
                meta.active_clip.clone()
            }
        }
    }
}

pub fn handle_fullbody_ik(
    _ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let params = if params.is_null() { json!({}) } else { params.clone() };
    let request: FullBodyIkRequest = serde_json::from_value(params)
        .map_err(|e| invalid(format!("Invalid anim.fullbody_ik parameters: {e}")))?;
    let result = solve_fullbody_ik(&request)
        .map_err(|e| invalid(format!("anim.fullbody_ik failed: {e}")))?;
    serde_json::to_value(result).map_err(|e| internal(format!("encoding IK result: {e}")))
}

pub fn handle_keys_list(
    ctx: &mut CommandContext<'_>,
    _params: &Value,
) -> Result<Value, CommandError> {
    let mut meta = load_meta(ctx.engine);
    if meta.tracks.is_empty() {
        meta.tracks = enrich_tracks(ctx.engine);
    }
    for track in &mut meta.tracks {
        if track.sparkline.is_empty() {
            let length = track.length.max(1);
            let samples = actor_samples(ctx.engine, &track.actor, length);
            track.sparkline = compute_sparkline(length, &samples);
        }
    }
    serde_json::to_value(meta).map_err(|e| internal(format!("encoding timeline: {e}")))
}

pub fn handle_keys_set(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let actor = require_str(params, "actor")?.to_string();
    let clip = params.get("clip").and_then(Value::as_str);
    let frame = require_i32(params, "frame")?;
    let author = parse_author(params.get("author"), KeyAuthor::Animator)?;
    let ease_in = parse_ease(params.get("ease_in"), "ease_in")?;
    let ease_out = parse_ease(params.get("ease_out"), "ease_out")?;
    let respect = params
        .get("respect_animator_locks")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mut meta = load_meta(ctx.engine);
    let key = meta
        .set_key(&actor, clip, frame, author, ease_in, ease_out, respect)
        .map_err(lock_error)?;
    store_meta(ctx, &meta)?;
    Ok(json!({
        "ok": true,
        "actor": actor,
        "clip": resolved_clip(&meta, clip),
        "frame": key.frame,
        "author": key.author,
        "ease_in": key.ease_in,
        "ease_out": key.ease_out,
        "key": key
    }))
}

pub fn handle_keys_delete(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let actor = require_str(params, "actor")?.to_string();
    let clip = params.get("clip").and_then(Value::as_str);
    let frame = require_i32(params, "frame")?;
    let author = parse_author(params.get("author"), KeyAuthor::Agent)?;
    let respect = params
        .get("respect_animator_locks")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mut meta = load_meta(ctx.engine);
    let removed = meta
        .delete_key(&actor, clip, frame, author, respect)
        .map_err(lock_error)?;
    store_meta(ctx, &meta)?;
    Ok(json!({
        "ok": true,
        "removed": removed,
        "actor": actor,
        "clip": resolved_clip(&meta, clip),
        "frame": frame
    }))
}

pub fn handle_track_add(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let actor = require_str(params, "actor")?.to_string();
    let clip = params.get("clip").and_then(Value::as_str);
    let length = match params.get("length") {
        None | Some(Value::Null) => 120,
        Some(v) => v
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| invalid("invalid parameters for 'length': expected integer"))?,
    };
    let fps = match params.get("fps") {
        None | Some(Value::Null) => 60.0,
        Some(v) => v
            .as_f64()
            .ok_or_else(|| invalid("invalid parameters for 'fps': expected number"))?
            as f32,
    };
    let looping = params
        .get("loop")
        .or_else(|| params.get("looping"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mut meta = load_meta(ctx.engine);
    let track = meta
        .add_track(&actor, clip, length, fps, looping)
        .map_err(lock_error)?
        .clone();
    store_meta(ctx, &meta)?;
    Ok(json!({
        "ok": true,
        "actor": track.actor,
        "clip": track.clip,
        "length": track.length,
        "fps": track.fps,
        "loop": track.looping,
        "track": track
    }))
}

pub fn handle_clip_set_length(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let length = require_i32(params, "length")?;
    let sync_scene = params
        .get("sync_scene")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let clip = params.get("clip").and_then(Value::as_str);
    let actor = params
        .get("actor")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty());
    let mut meta = load_meta(ctx.engine);
    let length = meta
        .set_clip_length(actor, clip, length)
        .map_err(lock_error)?;
    store_meta(ctx, &meta)?;
    if sync_scene {
        let scene = active_scene(ctx)?;
        ctx.engine
            .set_i32(scene, "frame_end", length)
            .map_err(|e| internal(format!("setting scene frame_end: {e}")))?;
    }
    Ok(json!({
        "ok": true,
        "clip": resolved_clip(&meta, clip),
        "length": length,
        "scene_synced": sync_scene
    }))
}

pub fn handle_clip_set_loop(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let looping = params
        .get("loop")
        .or_else(|| params.get("looping"))
        .and_then(Value::as_bool)
        .ok_or_else(|| invalid("invalid parameters for 'loop': expected boolean"))?;
    let clip = params.get("clip").and_then(Value::as_str);
    let actor = params
        .get("actor")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty());
    let mut meta = load_meta(ctx.engine);
    let looping = meta
        .set_clip_loop(actor, clip, looping)
        .map_err(lock_error)?;
    store_meta(ctx, &meta)?;
    Ok(json!({
        "ok": true,
        "clip": resolved_clip(&meta, clip),
        "loop": looping
    }))
}

fn not_found(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::NotFound, message.into())
}

fn find_mesh_object(
    engine: &NativeEngine,
    name: &str,
    param_name: &str,
) -> Result<ba_core::dom::Handle, CommandError> {
    let h = engine
        .find(ba_core::dom::Kind::Object, name)
        .map_err(|_| not_found(format!("{param_name} object '{name}' not found")))?;
    let v = engine
        .value(h)
        .map_err(|e| internal(format!("reading object '{name}': {e}")))?;
    if v.ty() != "Object" || v.int("type") != 1 {
        return Err(invalid(format!(
            "{param_name} object '{name}' is not a MESH object"
        )));
    }
    Ok(h)
}

/// Reads `matrix_world`, which `get_json` returns as a column-major flat array
/// (`flat[col * 4 + row]`), and returns it in row-major form (`m[row][col]`).
fn object_row_major_matrix(engine: &NativeEngine, object: ba_core::dom::Handle) -> [[f32; 4]; 4] {
    if let Ok(mw) = engine.get_json(object, "matrix_world")
        && let Some(arr) = mw.as_array()
        && arr.len() >= 16
    {
        let at = |i: usize| arr[i].as_f64().unwrap_or(0.0) as f32;
        let mut rows = [[0.0_f32; 4]; 4];
        for (r, row) in rows.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = at(c * 4 + r);
            }
        }
        return rows;
    }
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn transform_pos(m: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

fn triangulate_blend_mesh(
    mesh: &ba_data_abi::blend::mesh::Mesh,
    world_mat: &[[f32; 4]; 4],
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let positions: Vec<[f32; 3]> = mesh
        .positions
        .iter()
        .map(|&p| transform_pos(world_mat, p))
        .collect();
    let face_count = mesh.face_count();
    let mut triangles = Vec::with_capacity(face_count * 2);
    let n_verts = positions.len();
    for fi in 0..face_count {
        let start = mesh.face_offsets[fi] as usize;
        let end = mesh.face_offsets[fi + 1] as usize;
        if end < start + 3 || end > mesh.corner_verts.len() {
            continue;
        }
        let v0 = mesh.corner_verts[start];
        if v0 < 0 || (v0 as usize) >= n_verts {
            continue;
        }
        for k in (start + 1)..(end - 1) {
            let v1 = mesh.corner_verts[k];
            let v2 = mesh.corner_verts[k + 1];
            if v1 >= 0 && v2 >= 0 && (v1 as usize) < n_verts && (v2 as usize) < n_verts {
                triangles.push([v0 as u32, v1 as u32, v2 as u32]);
            }
        }
    }
    (positions, triangles)
}

type WorldSurface = (ba_core::dom::Handle, Vec<[f32; 3]>, Vec<[u32; 3]>);

fn surface_world_triangles(
    engine: &NativeEngine,
    name: &str,
    param_name: &str,
    evaluated: bool,
) -> Result<WorldSurface, CommandError> {
    let handle = find_mesh_object(engine, name, param_name)?;
    if evaluated {
        let snapshot = engine.snapshot();
        let ev = match engine.object_entity_id(name) {
            Some(id) => ba_core::dom::eval::evaluated_mesh(&snapshot, id),
            None => ba_core::dom::eval::evaluated_mesh_named(&snapshot, name),
        };
        if let Ok(ev_mesh) = ev
            && !ev_mesh.positions.is_empty()
            && !ev_mesh.triangles.is_empty()
        {
            let world = ba_core::dom::geom::math::from_affine(&ev_mesh.transform);
            let positions: Vec<[f32; 3]> = ev_mesh
                .positions
                .iter()
                .map(|&p| {
                    let wp = ba_core::dom::geom::math::transform_point(
                        &world,
                        ba_core::dom::geom::math::v3(p),
                    );
                    [wp[0] as f32, wp[1] as f32, wp[2] as f32]
                })
                .collect();
            return Ok((handle, positions, ev_mesh.triangles));
        }
    }
    let mesh = engine
        .mesh_read(handle)
        .map_err(|e| internal(format!("reading mesh '{name}': {e}")))?;
    let world_mat = object_row_major_matrix(engine, handle);
    let (positions, triangles) = triangulate_blend_mesh(&mesh, &world_mat);
    Ok((handle, positions, triangles))
}

fn resolve_armature_handle(
    engine: &NativeEngine,
    source_obj: ba_core::dom::Handle,
    explicit_name: Option<&str>,
) -> Result<Option<(ba_core::dom::Handle, String)>, CommandError> {
    if let Some(name) = explicit_name.filter(|s| !s.trim().is_empty()) {
        let h = engine
            .find(ba_core::dom::Kind::Object, name)
            .map_err(|_| not_found(format!("armature object '{name}' not found")))?;
        let v = engine
            .value(h)
            .map_err(|e| internal(format!("reading armature '{name}': {e}")))?;
        if v.ty() != "Object" || v.int("type") != 25 {
            return Err(invalid(format!("object '{name}' is not an ARMATURE")));
        }
        return Ok(Some((h, name.to_string())));
    }
    // Auto-discover from source object's ARMATURE modifier or ARMATURE parent.
    if let Ok(mods) = engine.modifiers(source_obj) {
        for m in mods {
            if engine.modifier_kind(m).ok() == Some("ARMATURE")
                && let Ok(Some(target)) = engine.ptr(m, "object")
                && let Ok(tv) = engine.value(target)
                && tv.ty() == "Object"
                && tv.int("type") == 25
            {
                return Ok(Some((target, tv.id_name().to_string())));
            }
        }
    }
    if let Ok(Some(parent)) = engine.ptr(source_obj, "parent")
        && let Ok(pv) = engine.value(parent)
        && pv.ty() == "Object"
        && pv.int("type") == 25
    {
        return Ok(Some((parent, pv.id_name().to_string())));
    }
    Ok(None)
}

fn read_bone_parent_indices(
    engine: &NativeEngine,
    armature_obj: Option<ba_core::dom::Handle>,
    group_names: &[String],
) -> Option<Vec<Option<usize>>> {
    let arm_obj = armature_obj?;
    let arm_data = engine.ptr(arm_obj, "data").ok().flatten()?;
    let bones = engine.bones(arm_data).ok()?;
    let mut parent_name_by_bone: std::collections::HashMap<String, String> =
        std::collections::HashMap::with_capacity(bones.len());
    for b in bones {
        let Ok(bv) = engine.value(b) else { continue };
        let bname = bv.string("name").to_string();
        if let Some(pv) = bv.follow("parent").filter(|p| p.ty() == "Bone") {
            parent_name_by_bone.insert(bname, pv.string("name").to_string());
        }
    }
    let idx_by_name: std::collections::HashMap<&str, usize> = group_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    Some(
        group_names
            .iter()
            .map(|n| {
                parent_name_by_bone
                    .get(n)
                    .and_then(|pn| idx_by_name.get(pn.as_str()).copied())
            })
            .collect(),
    )
}

fn bind_armature_modifier(
    engine: &mut NativeEngine,
    target_obj: ba_core::dom::Handle,
    armature_obj: ba_core::dom::Handle,
) -> Result<String, CommandError> {
    let existing = engine
        .modifiers(target_obj)
        .map_err(|e| internal(format!("listing target modifiers: {e}")))?
        .into_iter()
        .find(|&m| engine.modifier_kind(m).ok() == Some("ARMATURE"));
    let modifier = match existing {
        Some(m) => m,
        None => engine
            .create_modifier(target_obj, "ARMATURE", "Armature")
            .map_err(|e| internal(format!("creating ARMATURE modifier: {e}")))?,
    };
    engine
        .set_ptr(modifier, "object", Some(armature_obj))
        .map_err(|e| internal(format!("binding ARMATURE modifier target: {e}")))?;
    let mod_name = engine
        .value(modifier)
        .ok()
        .map(|v| v.string("modifier.name").to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Armature".to_string());
    Ok(mod_name)
}

pub fn handle_rig_transfer_weights(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    use ba_anim::weight_transfer::{
        GameRigPreset, TransferMode, WeightTransferOptions, check_poke_through, transfer_weights,
    };

    let source_name = require_str(params, "source")?;
    let target_name = require_str(params, "target")?;
    if source_name == target_name {
        return Err(invalid("source and target must be distinct mesh objects"));
    }

    let mode = match params.get("mode").and_then(Value::as_str) {
        None | Some("smooth") => TransferMode::Smooth,
        Some("rigid_islands") => TransferMode::RigidIslands,
        Some("single_bone") => TransferMode::SingleBone,
        Some(other) => {
            return Err(invalid(format!(
                "mode must be 'smooth', 'rigid_islands' or 'single_bone', got '{other}'"
            )));
        }
    };
    let max_influences = match params.get("max_influences") {
        None | Some(Value::Null) => 4usize,
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| (1..=32).contains(&n))
            .ok_or_else(|| invalid("max_influences must be an integer in 1..=32"))?,
    };
    let min_weight = params
        .get("min_weight")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(1e-4);
    let min_normal_dot = params
        .get("min_normal_dot")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(-0.15);
    let smooth_iters = match params.get("smooth_iters") {
        None | Some(Value::Null) => 2usize,
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n <= 32)
            .ok_or_else(|| invalid("smooth_iters must be an integer in 0..=32"))?,
    };
    let smooth_alpha = params
        .get("smooth_alpha")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(0.35);
    let single_bone = params
        .get("single_bone")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let reduce_to = match params.get("reduce_to").and_then(Value::as_str) {
        None => None,
        Some(s) if s.trim().is_empty() => None,
        Some(s) => Some(GameRigPreset::parse(s).map_err(|e| invalid(e.to_string()))?),
    };
    let mask_covered_body = params
        .get("mask_covered_body")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mask_margin_m = params
        .get("mask_margin_m")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(0.012);
    let mask_group = params
        .get("mask_group")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("Mask");
    let bind_armature = params
        .get("bind_armature")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let run_poke_audit = params
        .get("check_poke_through")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let source_h = find_mesh_object(ctx.engine, source_name, "source")?;
    let target_h = find_mesh_object(ctx.engine, target_name, "target")?;
    let explicit_arm = params.get("armature").and_then(Value::as_str);
    let arm_resolved = resolve_armature_handle(ctx.engine, source_h, explicit_arm)?;

    let source_mesh = ctx
        .engine
        .mesh_read(source_h)
        .map_err(|e| internal(format!("reading source mesh '{source_name}': {e}")))?;
    let target_mesh = ctx
        .engine
        .mesh_read(target_h)
        .map_err(|e| internal(format!("reading target mesh '{target_name}': {e}")))?;

    let source_world = object_row_major_matrix(ctx.engine, source_h);
    let target_world = object_row_major_matrix(ctx.engine, target_h);
    let (source_pos, source_tris) = triangulate_blend_mesh(&source_mesh, &source_world);
    let (target_pos, target_tris) = triangulate_blend_mesh(&target_mesh, &target_world);

    let source_bone_names = ctx
        .engine
        .mesh_vertex_group_names(source_h)
        .map_err(|e| internal(format!("reading source vertex groups: {e}")))?;
    if source_bone_names.is_empty() {
        return Err(invalid(format!(
            "source mesh '{source_name}' has no vertex groups to transfer"
        )));
    }
    let mut source_weights = source_mesh.weights;
    if source_weights.len() < source_pos.len() {
        source_weights.resize_with(source_pos.len(), Vec::new);
    } else if source_weights.len() > source_pos.len() {
        source_weights.truncate(source_pos.len());
    }
    let bone_parents =
        read_bone_parent_indices(ctx.engine, arm_resolved.as_ref().map(|(h, _)| *h), &source_bone_names);

    let opts = WeightTransferOptions {
        mode,
        max_influences,
        min_weight,
        min_normal_dot,
        smooth_iters,
        smooth_alpha,
        single_bone,
        reduce_to,
        mask_covered_body,
        mask_margin_m,
    };

    let output = transfer_weights(
        &source_pos,
        &source_tris,
        &source_bone_names,
        bone_parents.as_deref(),
        &source_weights,
        &target_pos,
        &target_tris,
        &opts,
    )
    .map_err(|e| invalid(format!("rig.transfer_weights failed: {e}")))?;

    // Write normalized weights onto target mesh cleanly.
    ctx.engine
        .vertex_groups_remove(target_h, &[], true)
        .map_err(|e| internal(format!("clearing target vertex groups: {e}")))?;
    for group in &output.groups {
        ctx.engine
            .vertex_group_assign(target_h, &group.name, &group.indices, &group.weights, 0)
            .map_err(|e| {
                internal(format!(
                    "assigning vertex group '{}' on '{}': {e}",
                    group.name, target_name
                ))
            })?;
    }

    let mut bound_armature = None;
    let mut modifier_name = None;
    if bind_armature
        && let Some((arm_h, arm_name)) = &arm_resolved
    {
        modifier_name = Some(bind_armature_modifier(ctx.engine, target_h, *arm_h)?);
        bound_armature = Some(arm_name.clone());
    }

    if mask_covered_body && !output.covered_body_vertices.is_empty() {
        let ones = vec![1.0_f32; output.covered_body_vertices.len()];
        ctx.engine
            .vertex_group_assign(source_h, mask_group, &output.covered_body_vertices, &ones, 0)
            .map_err(|e| internal(format!("writing covered body mask '{mask_group}': {e}")))?;
    }

    let poke_through = if run_poke_audit {
        let report = check_poke_through(
            &source_pos,
            &source_tris,
            &target_pos,
            &target_tris,
            0.025,
            0.0005,
        )
        .map_err(|e| invalid(format!("poke-through check failed: {e}")))?;
        Some(report)
    } else {
        None
    };

    Ok(json!({
        "ok": true,
        "source": source_name,
        "target": target_name,
        "armature": bound_armature,
        "modifier": modifier_name,
        "mode": opts.mode,
        "vertices": target_pos.len(),
        "groups_assigned": output.groups.len(),
        "max_influences": max_influences,
        "island_count": output.island_count,
        "fallback_vertices": output.fallback_vertices,
        "max_projection_distance_m": output.max_projection_distance_m,
        "masked_body_vertices": output.covered_body_vertices.len(),
        "poke_through": poke_through,
        "transfer_us": output.transfer_us,
    }))
}

pub fn handle_rig_reduce_game_rig(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    use ba_anim::weight_transfer::{
        GameRigPreset, pack_weight_groups, reduce_weights_to_game_rig,
    };

    let obj_name = require_str(params, "object")?;
    let preset_str = params
        .get("preset")
        .or_else(|| params.get("reduce_to"))
        .and_then(Value::as_str)
        .unwrap_or("ue_mannequin");
    let preset = GameRigPreset::parse(preset_str).map_err(|e| invalid(e.to_string()))?;
    let max_influences = match params.get("max_influences") {
        None | Some(Value::Null) => 4usize,
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| (1..=32).contains(&n))
            .ok_or_else(|| invalid("max_influences must be an integer in 1..=32"))?,
    };
    let min_weight = params
        .get("min_weight")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(1e-4);

    let obj_h = find_mesh_object(ctx.engine, obj_name, "object")?;
    let explicit_arm = params.get("armature").and_then(Value::as_str);
    let arm_resolved = resolve_armature_handle(ctx.engine, obj_h, explicit_arm)?;
    let mesh = ctx
        .engine
        .mesh_read(obj_h)
        .map_err(|e| internal(format!("reading mesh '{obj_name}': {e}")))?;
    let n_verts = mesh.positions.len();
    let group_names = ctx
        .engine
        .mesh_vertex_group_names(obj_h)
        .map_err(|e| internal(format!("reading vertex groups on '{obj_name}': {e}")))?;
    if group_names.is_empty() {
        return Err(invalid(format!(
            "mesh '{obj_name}' has no vertex groups to reduce"
        )));
    }
    let groups_before = group_names.len();
    let mut weights = mesh.weights;
    if weights.len() < n_verts {
        weights.resize_with(n_verts, Vec::new);
    } else if weights.len() > n_verts {
        weights.truncate(n_verts);
    }
    let bone_parents =
        read_bone_parent_indices(ctx.engine, arm_resolved.as_ref().map(|(h, _)| *h), &group_names);

    let (new_names, reduced_weights) = reduce_weights_to_game_rig(
        &group_names,
        bone_parents.as_deref(),
        &weights,
        preset,
        max_influences,
        min_weight,
    );
    let packed = pack_weight_groups(&new_names, &reduced_weights);

    ctx.engine
        .vertex_groups_remove(obj_h, &[], true)
        .map_err(|e| internal(format!("clearing vertex groups on '{obj_name}': {e}")))?;
    for group in &packed {
        ctx.engine
            .vertex_group_assign(obj_h, &group.name, &group.indices, &group.weights, 0)
            .map_err(|e| internal(format!("assigning reduced group '{}': {e}", group.name)))?;
    }

    Ok(json!({
        "ok": true,
        "object": obj_name,
        "preset": preset,
        "vertices": n_verts,
        "groups_before": groups_before,
        "groups_after": packed.len(),
        "max_influences": max_influences,
        "bones": packed.iter().map(|g| &g.name).collect::<Vec<_>>(),
    }))
}

pub fn handle_rig_check_poke_through(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    use ba_anim::weight_transfer::check_poke_through;

    let body_name = params
        .get("body")
        .or_else(|| params.get("source"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid("expected non-empty 'body' (or 'source') object name"))?;
    let garment_name = params
        .get("garment")
        .or_else(|| params.get("target"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid("expected non-empty 'garment' (or 'target') object name"))?;
    let evaluated = params
        .get("evaluated")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let shell_thickness_m = params
        .get("shell_thickness_m")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(0.025);
    let tolerance_m = params
        .get("tolerance_m")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(0.0005);

    let (_, body_pos, body_tris) =
        surface_world_triangles(ctx.engine, body_name, "body", evaluated)?;
    let (_, garment_pos, garment_tris) =
        surface_world_triangles(ctx.engine, garment_name, "garment", evaluated)?;

    let report = check_poke_through(
        &body_pos,
        &body_tris,
        &garment_pos,
        &garment_tris,
        shell_thickness_m,
        tolerance_m,
    )
    .map_err(|e| invalid(format!("rig.check_poke_through failed: {e}")))?;

    serde_json::to_value(report).map_err(|e| internal(format!("encoding poke-through report: {e}")))
}

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("anim.fullbody_ik", handle_fullbody_ik);
    reg.register("anim.keys.list", handle_keys_list);
    reg.register("anim.keys.set", handle_keys_set);
    reg.register("anim.keys.delete", handle_keys_delete);
    reg.register("anim.track.add", handle_track_add);
    reg.register("anim.clip.set_length", handle_clip_set_length);
    reg.register("anim.clip.set_loop", handle_clip_set_loop);
    reg.register("rig.transfer_weights", handle_rig_transfer_weights);
    reg.register("rig.reduce_game_rig", handle_rig_reduce_game_rig);
    reg.register("rig.check_poke_through", handle_rig_check_poke_through);
}
