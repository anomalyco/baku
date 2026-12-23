//! Generic `ba-ext` v2 native extension command handlers (`ext.v2.*`).
//!
//! 100% domain-agnostic: dispatches ops, binary state slots (persisted in `NativeEngine`
//! via raw `IDP_STRING_SUB_BYTE` IDProperties so `.blend` save/load round-trips losslessly),
//! realtime evaluators (`BEV2`), declarative binary panels (`BPN2`), and 3D overlays (`BOV1`).

use crate::HandlerRegistry;
use ba_core::dom::{Kind, NativeEngine};
use ba_ext::native_v2::NativeExtInfo;
use ba_ffi::ext::native_ext_registry;
use ba_ffi::host::ext_state_idprop_key;
use ba_protocol::{CommandError, ErrorCode};
use base64::Engine as _;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn ext_info_json(info: &NativeExtInfo) -> Value {
    json!({
        "id": info.ext_id,
        "version": info.version,
        "name": info.name,
        "summary": info.summary,
        "library_path": info.library_path,
        "ops": info.ops.iter().map(|o| json!({
            "name": o.name,
            "doc": o.doc,
            "req_schema_tag": o.req_schema_tag,
            "resp_schema_tag": o.resp_schema_tag,
            "flags": o.flags,
        })).collect::<Vec<_>>(),
        "state_slots": info.state_slots.iter().map(|s| json!({
            "slot_id": s.slot_id,
            "magic": s.magic,
            "version": s.version,
            "byte_size": s.byte_size,
            "blendable": s.blendable,
        })).collect::<Vec<_>>(),
        "evaluators": info.evaluators.iter().map(|e| json!({
            "eval_id": e.eval_id,
            "slot_id": e.slot_id,
            "flags": e.flags,
        })).collect::<Vec<_>>(),
        "panels": info.panels.iter().map(|p| json!({
            "panel_id": p.panel_id,
            "title": p.title,
            "slot_id": p.slot_id,
            "flags": p.flags,
        })).collect::<Vec<_>>(),
        "overlays": info.overlays.iter().map(|o| json!({
            "overlay_id": o.overlay_id,
            "slot_id": o.slot_id,
            "flags": o.flags,
        })).collect::<Vec<_>>(),
    })
}

/// Ensure installed native v2 extensions from default search paths (+ optional project dir)
/// are loaded into the shared registry. Returns any load/ABI errors explicitly.
pub fn ensure_discovered(
    extra_dirs: &[PathBuf],
    project_dir: Option<&Path>,
) -> Result<Vec<NativeExtInfo>, CommandError> {
    let reg = native_ext_registry();
    let host_api = ba_ffi::ba_host_api().cast();
    let (_loaded, errors) = unsafe { reg.discover_and_load(extra_dirs, project_dir, host_api) };
    if let Some(first) = errors.into_iter().next() {
        return Err(CommandError::new(ErrorCode::InvalidState, first.to_string()));
    }
    Ok(reg.list())
}

/// Read raw binary `state_slot` bytes from `NativeEngine` (`IDP_STRING_SUB_BYTE`), returning
/// `Ok(None)` if not set on the target entity (or scene root when `entity` is empty).
pub fn read_engine_state_slot(
    engine: &NativeEngine,
    entity: &str,
    slot_id: &str,
) -> Result<Option<Vec<u8>>, CommandError> {
    let target_h = if entity.is_empty() {
        engine
            .active_scene()
            .map_err(|e| CommandError::new(ErrorCode::InternalError, e.to_string()))?
    } else {
        match engine.find(Kind::Object, entity) {
            Ok(h) => h,
            Err(_) => return Ok(None),
        }
    };
    let key = ext_state_idprop_key(slot_id);
    match engine.idprop_get_bytes(target_h, &key) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.protocol_code() == ErrorCode::NotFound => Ok(None),
        Err(e) => Err(CommandError::new(ErrorCode::InternalError, e.to_string())),
    }
}

/// Write raw binary `state_slot` bytes into `NativeEngine` (`IDP_STRING_SUB_BYTE`), validating
/// through the registered `ba-ext` v2 slot validator when loaded.
pub fn write_engine_state_slot(
    engine: &mut NativeEngine,
    entity: &str,
    slot_id: &str,
    bytes: &[u8],
) -> Result<[u8; 32], CommandError> {
    let reg = native_ext_registry();
    match reg.validate_state(slot_id, bytes) {
        Ok(()) => {}
        Err(ba_ext::native_v2::NativeExtError::NotFound { .. }) => {}
        Err(err) => {
            return Err(CommandError::new(
                ErrorCode::ValidationError,
                err.to_string(),
            ));
        }
    }
    let target_h = if entity.is_empty() {
        engine
            .active_scene()
            .map_err(|e| CommandError::new(ErrorCode::InternalError, e.to_string()))?
    } else {
        match engine.find(Kind::Object, entity) {
            Ok(h) => h,
            Err(_) => engine
                .active_scene()
                .map_err(|e| CommandError::new(ErrorCode::InternalError, e.to_string()))?,
        }
    };
    let key = ext_state_idprop_key(slot_id);
    engine
        .idprop_set_bytes(target_h, &key, bytes)
        .map_err(|e| CommandError::new(ErrorCode::InternalError, e.to_string()))?;
    Ok(*blake3::hash(bytes).as_bytes())
}

fn decode_bytes_param(v: &Value) -> Result<Vec<u8>, CommandError> {
    if v.is_null() {
        return Ok(Vec::new());
    }
    if let Some(s) = v.as_str() {
        // Support hex ("hex:...") or raw base64 for CLI/RPC convenience.
        if let Some(hex_str) = s.strip_prefix("hex:") {
            return decode_hex(hex_str);
        }
        return base64::engine::general_purpose::STANDARD
            .decode(s)
            .map_err(|e| {
                CommandError::new(
                    ErrorCode::ValidationError,
                    format!("invalid base64 bytes: {e}"),
                )
            });
    }
    if let Some(arr) = v.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let n = item.as_u64().ok_or_else(|| {
                CommandError::new(ErrorCode::ValidationError, "byte array elements must be 0..=255")
            })?;
            let b = u8::try_from(n).map_err(|_| {
                CommandError::new(ErrorCode::ValidationError, "byte array element out of range")
            })?;
            out.push(b);
        }
        return Ok(out);
    }
    Err(CommandError::new(
        ErrorCode::ValidationError,
        "expected binary payload as base64 string, 'hex:...' string, or byte array",
    ))
}

fn decode_hex(s: &str) -> Result<Vec<u8>, CommandError> {
    let bytes = s.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return Err(CommandError::new(ErrorCode::ValidationError, "hex string must have even length"));
    }
    let hex_val = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = hex_val(pair[0]).ok_or_else(|| CommandError::new(ErrorCode::ValidationError, "invalid hex digit"))?;
        let lo = hex_val(pair[1]).ok_or_else(|| CommandError::new(ErrorCode::ValidationError, "invalid hex digit"))?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

/// Return true if `cmd` is one of the internal `ext.v2.*` native extension commands.
pub fn is_ext_v2_command(cmd: &str) -> bool {
    matches!(
        cmd,
        "ext.v2.discover"
            | "ext.v2.load"
            | "ext.v2.list"
            | "ext.v2.call"
            | "ext.v2.state_get"
            | "ext.v2.state_set"
            | "ext.v2.eval"
            | "ext.v2.panel"
            | "ext.v2.overlay"
    )
}

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("ext.v2.discover", |ctx, p| {
        let mut extra = Vec::new();
        if let Some(arr) = p.get("dirs").and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item.as_str().filter(|s| !s.is_empty()) {
                    extra.push(PathBuf::from(s));
                }
            }
        }
        let exts = ensure_discovered(&extra, ctx.state.extensions_project.as_deref())?;
        Ok(json!({
            "extensions": exts.iter().map(ext_info_json).collect::<Vec<_>>(),
            "count": exts.len(),
        }))
    });

    reg.register("ext.v2.load", |_ctx, p| {
        let path = p["path"].as_str().filter(|s| !s.is_empty()).ok_or_else(|| {
            CommandError::new(ErrorCode::ValidationError, "ext.v2.load requires 'path'")
        })?;
        let registry = native_ext_registry();
        let host_api = ba_ffi::ba_host_api().cast();
        let info = unsafe { registry.load_path(Path::new(path), host_api) }
            .map_err(|e| CommandError::new(ErrorCode::InvalidState, e.to_string()))?;
        Ok(ext_info_json(&info))
    });

    reg.register("ext.v2.list", |ctx, _p| {
        let registry = native_ext_registry();
        if registry.list().is_empty() {
            let _ = ensure_discovered(&[], ctx.state.extensions_project.as_deref());
        }
        let exts = registry.list();
        Ok(json!({
            "extensions": exts.iter().map(ext_info_json).collect::<Vec<_>>(),
            "count": exts.len(),
        }))
    });

    reg.register("ext.v2.call", |ctx, p| {
        let op = p["op"].as_str().filter(|s| !s.is_empty()).ok_or_else(|| {
            CommandError::new(ErrorCode::ValidationError, "ext.v2.call requires 'op'")
        })?;
        let req = decode_bytes_param(&p["bytes"])?;
        let registry = native_ext_registry();
        if registry.list().is_empty() {
            let _ = ensure_discovered(&[], ctx.state.extensions_project.as_deref());
        }
        let scene_handle = if let Some(bs) = ctx.state.blood_scene.as_ref() {
            bs.scene.handle()
        } else {
            let scene = ba_ffi::LiveScene::new()
                .map_err(|m| CommandError::new(ErrorCode::InternalError, m))?;
            let h = scene.handle();
            let digest = *blake3::hash(ctx.engine.exact_save()).as_bytes();
            ctx.state.blood_scene = Some(super::blood::BloodSceneState {
                scene,
                synced_engine_digest: digest,
            });
            h
        };
        let resp = registry
            .call_op(op, scene_handle, &req)
            .map_err(|e| CommandError::new(ErrorCode::InvalidState, e.to_string()))?;
        if let Some(bs) = ctx.state.blood_scene.as_mut() {
            let _ = bs.scene.sync_to_engine(ctx.engine);
            bs.synced_engine_digest = *blake3::hash(ctx.engine.exact_save()).as_bytes();
        }
        ctx.state.dirty = true;
        let b3 = blake3::hash(&resp).to_hex().to_string();
        Ok(json!({
            "ok": true,
            "op": op,
            "byte_len": resp.len(),
            "blake3": b3,
            "bytes_b64": base64::engine::general_purpose::STANDARD.encode(&resp),
        }))
    });

    reg.register("ext.v2.state_get", |ctx, p| {
        let entity = p["entity"].as_str().unwrap_or("");
        let slot_id = p["slot_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CommandError::new(
                    ErrorCode::ValidationError,
                    "ext.v2.state_get requires 'slot_id'",
                )
            })?;
        let found = read_engine_state_slot(ctx.engine, entity, slot_id)?;
        match found {
            Some(bytes) => {
                let b3 = blake3::hash(&bytes).to_hex().to_string();
                Ok(json!({
                    "found": true,
                    "entity": entity,
                    "slot_id": slot_id,
                    "byte_len": bytes.len(),
                    "blake3": b3,
                    "bytes_b64": base64::engine::general_purpose::STANDARD.encode(&bytes),
                }))
            }
            None => Ok(json!({
                "found": false,
                "entity": entity,
                "slot_id": slot_id,
                "byte_len": 0,
            })),
        }
    });

    reg.register("ext.v2.state_set", |ctx, p| {
        let entity = p["entity"].as_str().unwrap_or("");
        let slot_id = p["slot_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CommandError::new(
                    ErrorCode::ValidationError,
                    "ext.v2.state_set requires 'slot_id'",
                )
            })?;
        let bytes = decode_bytes_param(&p["bytes"])?;
        let b3 = write_engine_state_slot(ctx.engine, entity, slot_id, &bytes)?;
        if let Some(bs) = ctx.state.blood_scene.as_ref() {
            let c_ent = std::ffi::CString::new(entity).unwrap_or_default();
            let c_slot = std::ffi::CString::new(slot_id).unwrap_or_default();
            unsafe {
                let _ = ba_ffi::ba_ext_state_set(
                    bs.scene.handle(),
                    c_ent.as_ptr(),
                    c_slot.as_ptr(),
                    bytes.as_ptr(),
                    bytes.len(),
                );
            }
        }
        ctx.state.dirty = true;
        Ok(json!({
            "ok": true,
            "entity": entity,
            "slot_id": slot_id,
            "byte_len": bytes.len(),
            "blake3": blake3::Hash::from_bytes(b3).to_hex().to_string(),
        }))
    });

    reg.register("ext.v2.panel", |ctx, p| {
        let panel_id = p["panel_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CommandError::new(ErrorCode::ValidationError, "ext.v2.panel requires 'panel_id'")
            })?;
        let entity = p["entity"].as_str().unwrap_or("");
        let registry = native_ext_registry();
        let slot_bytes = if let Some(slot_id) = registry.slot_id_for_panel(panel_id) {
            match read_engine_state_slot(ctx.engine, entity, &slot_id)? {
                Some(b) => b,
                None => registry.default_state(&slot_id).unwrap_or_default(),
            }
        } else {
            Vec::new()
        };
        let bpn2 = registry
            .build_panel(panel_id, &slot_bytes)
            .map_err(|e| CommandError::new(ErrorCode::InvalidState, e.to_string()))?;
        Ok(json!({
            "panel_id": panel_id,
            "byte_len": bpn2.len(),
            "blake3": blake3::hash(&bpn2).to_hex().to_string(),
            "bytes_b64": base64::engine::general_purpose::STANDARD.encode(&bpn2),
        }))
    });

    reg.register("ext.v2.overlay", |ctx, p| {
        let overlay_id = p["overlay_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CommandError::new(
                    ErrorCode::ValidationError,
                    "ext.v2.overlay requires 'overlay_id'",
                )
            })?;
        let entity = p["entity"].as_str().unwrap_or("");
        let frame = p["frame"].as_f64().unwrap_or(ctx.engine.frame() as f64) as f32;
        let registry = native_ext_registry();
        let slot_bytes = if let Some(slot_id) = registry.slot_id_for_overlay(overlay_id) {
            match read_engine_state_slot(ctx.engine, entity, &slot_id)? {
                Some(b) => b,
                None => registry.default_state(&slot_id).unwrap_or_default(),
            }
        } else {
            Vec::new()
        };
        let bov1 = registry
            .build_overlay(overlay_id, &slot_bytes, frame)
            .map_err(|e| CommandError::new(ErrorCode::InvalidState, e.to_string()))?;
        Ok(json!({
            "overlay_id": overlay_id,
            "byte_len": bov1.len(),
            "blake3": blake3::hash(&bov1).to_hex().to_string(),
            "bytes_b64": base64::engine::general_purpose::STANDARD.encode(&bov1),
        }))
    });

    reg.register("ext.v2.eval", |ctx, p| {
        let eval_id = p["eval_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CommandError::new(ErrorCode::ValidationError, "ext.v2.eval requires 'eval_id'")
            })?;
        let frame = p["frame"].as_f64().unwrap_or(ctx.engine.frame() as f64) as f32;
        let slot_bytes = decode_bytes_param(&p["slot_bytes"])?;
        let inputs = decode_bytes_param(&p["inputs"])?;
        let registry = native_ext_registry();
        let bev2 = registry
            .eval(eval_id, &slot_bytes, frame, &inputs)
            .map_err(|e| CommandError::new(ErrorCode::InvalidState, e.to_string()))?;
        Ok(json!({
            "eval_id": eval_id,
            "byte_len": bev2.len(),
            "blake3": blake3::hash(&bev2).to_hex().to_string(),
            "bytes_b64": base64::engine::general_purpose::STANDARD.encode(&bev2),
        }))
    });
}