//! Browsable extension presets and applying one to an actor.

use super::*;
use ba_data_abi::ext::eval_v3::ApplyResult;

/// Key the item's channels at the given frame instead of holding them.
pub const BA_APPLY_KEY: u32 = 1;

/// Packed `BLB1` listing of one extension library.
///
/// # Safety
/// Length-query protocol: out may be null; out_len is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_ext_library(
    library_id: *const c_char,
    out: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        let id = unsafe { text(library_id)? };
        let (bytes, _) = native_ext_registry()
            .library_listing(&id)
            .map_err(crate::engine)?;
        unsafe { engine::write_bytes_buf(&bytes, out, cap, out_len) }
    })
}

/// Apply a library item to a bound actor: its state, then its channels.
///
/// # Safety
/// Strings are NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_actor_apply(
    scene: u64,
    entity: *const c_char,
    library_id: *const c_char,
    item_id: *const c_char,
    frame: f32,
    flags: u32,
) -> BaStatus {
    boundary(|| {
        engine_only(scene)?;
        engine::check_finite(frame, "frame")?;
        if flags & !BA_APPLY_KEY != 0 {
            return Err(invalid("unknown apply flags"));
        }
        let (entity, library_id, item_id) =
            unsafe { (text(entity)?, text(library_id)?, text(item_id)?) };
        let registry = native_ext_registry();
        let info = registry.library_info(&library_id).map_err(crate::engine)?;
        let state = engine::with_engine(scene, |ctx| {
            let (object, binding) = bound(ctx, &entity)?;
            if !info.slot_id.is_empty() && info.slot_id != binding.slot_id {
                return Err(invalid(&format!(
                    "library '{library_id}' edits '{}', but '{entity}' uses '{}'",
                    info.slot_id, binding.slot_id
                )));
            }
            let value = ctx.engine.value(object).map_err(shim_err)?;
            Ok(id_bytes(value, &host::ext_state_idprop_key(&binding.slot_id)).unwrap_or_default())
        })?;
        let ApplyResult { state, channels } = registry
            .library_apply(&library_id, &item_id, &state)
            .map_err(crate::engine)?;
        if let Some(state) = state {
            let slot = engine::with_engine(scene, |ctx| {
                let (object, binding) = bound(ctx, &entity)?;
                registry
                    .validate_state(&binding.slot_id, &state)
                    .map_err(crate::engine)?;
                let key = host::ext_state_idprop_key(&binding.slot_id);
                ctx.engine
                    .idprop_set_bytes(object, &key, &state)
                    .map_err(shim_err)?;
                ctx.mark_edited();
                Ok(binding.slot_id)
            })?;
            state_changed(scene, &entity, &slot, &state)?;
        }
        engine::with_engine(scene, |ctx| {
            for c in &channels {
                if flags & BA_APPLY_KEY != 0 {
                    channels::key(ctx, &entity, &c.name, c.kind, &[(frame, c.v, c.id)], 0)?;
                } else {
                    channels::hold(ctx, &entity, &c.name, c.kind, c.v, c.id)?;
                }
            }
            Ok(())
        })
    })
}
