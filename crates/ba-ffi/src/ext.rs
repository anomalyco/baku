//! Generic Native Extension API (`ba-ext` v2) & Armature Pose / Full-Body IK C ABI for `ba-ffi`.
//!
//! Zero domain hardcoding: every extension capability (ops, binary state slots, realtime
//! evaluators, `baku.panel/2`, `baku.overlay/1`) dispatches generically through
//! `ba_ext::native_v2::NativeExtRegistry`. Works identically for standalone compiled Blood
//! films linking `libba_ffi`, warm-session `ba run *.blood` (`BaHostApi`), `ba-daemon`,
//! and `ext.v2.*` RPC.

use super::*;
use ba_ext::native_v2::NativeExtRegistry;
use glam::{Quat, Vec3};
use std::ffi::{c_char, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

static NATIVE_EXT_REGISTRY: OnceLock<NativeExtRegistry> = OnceLock::new();

/// Process-wide generic `ba-ext` v2 registry shared by `libba_ffi`, `ba-daemon`,
/// `ba run *.blood`, and `ext.v2.*` RPC.
pub fn native_ext_registry() -> &'static NativeExtRegistry {
    NATIVE_EXT_REGISTRY.get_or_init(|| {
        actor::install_actors();
        ba_ext::native_v2::set_default_host_lookup(host::ba_host_lookup);
        NativeExtRegistry::with_host_lookup(host::ba_host_lookup)
    })
}

/// Paths that load this process's extensions again in another one, such as a
/// render replica: the package directory, or a library loaded on its own.
pub fn loaded_extension_paths() -> Vec<PathBuf> {
    native_ext_registry()
        .list()
        .into_iter()
        .map(|info| {
            if info.root_dir.join("extension.toml").is_file() {
                info.root_dir
            } else {
                PathBuf::from(info.library_path)
            }
        })
        .collect()
}

/// Load extensions by path, keeping those already loaded.
pub fn load_extension_paths(paths: &[PathBuf]) -> std::result::Result<(), String> {
    for path in paths {
        // SAFETY: the host API table is static.
        unsafe { native_ext_registry().load_path(path, ext_host_api_ptr()) }
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

pub(crate) fn ext_host_api_ptr() -> *const c_void {
    (&host::BA_HOST_API as *const host::BaHostApi).cast::<c_void>()
}

unsafe fn opt_text(ptr: *const c_char) -> Result<String> {
    if ptr.is_null() {
        return Ok(String::new());
    }
    unsafe { std::ffi::CStr::from_ptr(ptr) }
        .to_str()
        .map(str::to_owned)
        .map_err(|_| invalid("non-UTF-8 string"))
}

/// Write a byte slice into a caller-supplied C buffer following Baku's `BA_BUFFER_TOO_SMALL`
/// length-query protocol (`out_ptr == NULL` or `out_cap < bytes.len()` writes `*out_len` and
/// returns `BA_BUFFER_TOO_SMALL`).
fn copy_out_bytes(
    bytes: &[u8],
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> Result<()> {
    let out_len = pointer(out_len)?;
    unsafe { out_len.write(bytes.len()) };
    if bytes.is_empty() {
        return Ok(());
    }
    if out_ptr.is_null() || out_cap < bytes.len() {
        return Err((
            BaStatus::BufferTooSmall,
            format!("output buffer too small: need {} bytes, have {out_cap}", bytes.len()),
        ));
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_ptr, bytes.len());
    }
    Ok(())
}

/// Discover and load all installed `abi_version = 2` native extensions from `search_dirs_opt`
/// (optional OS-path-list separated directories) plus standard Baku extension search paths.
///
/// # Safety
/// `search_dirs_opt` may be NULL or a valid NUL-terminated UTF-8 C string; `out_count` may be
/// NULL or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_ext_discover(
    search_dirs_opt: *const c_char,
    out_count: *mut u32,
) -> BaStatus {
    boundary(|| {
        let mut extra: Vec<PathBuf> = Vec::new();
        if !search_dirs_opt.is_null() {
            let raw = unsafe { opt_text(search_dirs_opt) }?;
            if !raw.is_empty() {
                for p in std::env::split_paths(&raw) {
                    if !p.as_os_str().is_empty() {
                        extra.push(p);
                    }
                }
            }
        }
        let reg = native_ext_registry();
        let (_loaded, errors) =
            unsafe { reg.discover_and_load(&extra, None, ext_host_api_ptr()) };
        if !out_count.is_null() {
            let count = u32::try_from(reg.list().len()).unwrap_or(u32::MAX);
            unsafe { out_count.write(count) };
        }
        if let Some(first_err) = errors.into_iter().next() {
            // Never silently swallow load/ABI errors if caller explicitly requested discovery.
            return Err(engine(first_err));
        }
        Ok(())
    })
}

/// Load a single native `ba-ext` v2 extension from an `extension.toml` manifest path, extension
/// directory, or compiled shared library path. Writes its UTF-8 `ext_id` into `out_id_buf`.
///
/// # Safety
/// `manifest_or_lib_path` must be a readable NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_ext_load(
    manifest_or_lib_path: *const c_char,
    out_id_buf: *mut u8,
    out_id_cap: usize,
    out_id_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        let path = unsafe { path_text(manifest_or_lib_path) }?;
        let reg = native_ext_registry();
        let info = unsafe { reg.load_path(std::path::Path::new(&path), ext_host_api_ptr()) }
            .map_err(engine)?;
        if !out_id_len.is_null() {
            copy_out_bytes(info.ext_id.as_bytes(), out_id_buf, out_id_cap, out_id_len)?;
        }
        Ok(())
    })
}

/// Absolute package root of a loaded extension: the directory of its `extension.toml`.
///
/// # Safety
/// `ext_id` is a readable UTF-8 C string; `out_len` is writable and `out_ptr` may be NULL to query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_ext_root(
    ext_id: *const c_char,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        let id = unsafe { text(ext_id) }?;
        let info = native_ext_registry()
            .get_extension(&id)
            .ok_or_else(|| invalid(&format!("extension '{id}' is not loaded")))?;
        copy_out_bytes(info.root_dir.to_string_lossy().as_bytes(), out_ptr, out_cap, out_len)
    })
}

/// Invoke any registered `ba-ext` v2 typed operation (`op_name`) with packed binary `req_ptr`.
/// The operation runs once, also when its reply has to be asked for again with more room.
///
/// # Safety
/// `op_name` must be a readable UTF-8 C string. `req_ptr` must be valid for `req_len` bytes when
/// `req_len > 0`. `out_len` must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_ext_call(
    scene: u64,
    op_name: *const c_char,
    req_ptr: *const u8,
    req_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        let op = unsafe { text(op_name) }?;
        let req = if req_len == 0 {
            &[][..]
        } else {
            unsafe { slice(req_ptr, req_len) }?
        };
        pointer(out_len)?;
        let run = || {
            // Do not borrow the active engine (or SCENES table) across call_op:
            // native extensions may call back into ba_* on the same scene/thread.
            let resp = native_ext_registry()
                .call_op(&op, scene, req)
                .map_err(engine)?;
            if scene != 0 {
                if engine::is_engine_scene(scene) {
                    let _ = engine::with_engine(scene, |ctx| {
                        ctx.mark_edited();
                        Ok(())
                    });
                } else {
                    let _ = with(&SCENES, scene, |d| {
                        d.edited = true;
                        Ok(())
                    });
                }
            }
            Ok(resp)
        };
        reply::once(
            reply::call("ba_ext_call", scene, &[op.as_bytes(), req]),
            run,
            |resp: &Vec<u8>| copy_out_bytes(resp, out_ptr, out_cap, out_len),
        )
    })
}

/// Read binary `state_slot` bytes attached to `(entity_name, slot_id)` in `scene`.
///
/// # Safety
/// `entity_name` and `slot_id` must be readable UTF-8 C strings; `out_len` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_ext_state_get(
    scene: u64,
    entity_name: *const c_char,
    slot_id: *const c_char,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        let entity = unsafe { opt_text(entity_name) }?;
        let slot = unsafe { text(slot_id) }?;
        let bytes = if engine::is_engine_scene(scene) {
            engine::with_engine(scene, |ctx| {
                engine::spatial_render::ext_state_get(ctx, &entity, &slot)
            })?
        } else {
            with(&SCENES, scene, |d| {
                Ok(d.ext_states
                    .get(&(entity.clone(), slot.clone()))
                    .cloned())
            })?
        }
        .ok_or_else(|| {
            (
                BaStatus::InvalidArgument,
                format!("state slot '{slot}' not set on entity '{entity}'"),
            )
        })?;
        copy_out_bytes(&bytes, out_ptr, out_cap, out_len)
    })
}

/// Set binary `state_slot` bytes on `(entity_name, slot_id)` in `scene`.
/// Validates against the registered `ba-ext` v2 slot validator if the slot is currently loaded.
///
/// # Safety
/// `entity_name` and `slot_id` must be readable UTF-8 C strings. `bytes_ptr` must be valid for
/// `bytes_len` bytes when `bytes_len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_ext_state_set(
    scene: u64,
    entity_name: *const c_char,
    slot_id: *const c_char,
    bytes_ptr: *const u8,
    bytes_len: usize,
) -> BaStatus {
    boundary(|| {
        let entity = unsafe { opt_text(entity_name) }?;
        let slot = unsafe { text(slot_id) }?;
        let data = if bytes_len == 0 {
            &[][..]
        } else {
            unsafe { slice(bytes_ptr, bytes_len) }?
        };
        // Validate if a native extension owns this slot_id.
        let reg = native_ext_registry();
        match reg.validate_state(&slot, data) {
            Ok(()) => {}
            Err(ba_ext::native_v2::NativeExtError::NotFound { .. }) => {}
            Err(err) => return Err(engine(err)),
        }
        if engine::is_engine_scene(scene) {
            engine::with_engine(scene, |ctx| {
                engine::spatial_render::ext_state_set(ctx, &entity, &slot, data)
            })?;
            return actor::state_changed(scene, &entity, &slot, data);
        }
        with(&SCENES, scene, |d| {
            d.ext_states.insert((entity, slot), data.to_vec());
            d.edited = true;
            Ok(())
        })
    })
}

/// Evaluate a registered `ba-ext` v2 realtime deterministic evaluator (`eval_id`), returning
/// packed `BEV2` binary bytes.
///
/// # Safety
/// `eval_id` must be a readable UTF-8 C string; buffers must be valid for their declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_ext_eval(
    eval_id: *const c_char,
    slot_ptr: *const u8,
    slot_len: usize,
    frame: f32,
    inputs_ptr: *const u8,
    inputs_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        if !frame.is_finite() {
            return Err(invalid("frame must be finite"));
        }
        let id = unsafe { text(eval_id) }?;
        let slot = if slot_len == 0 {
            &[][..]
        } else {
            unsafe { slice(slot_ptr, slot_len) }?
        };
        let inputs = if inputs_len == 0 {
            &[][..]
        } else {
            unsafe { slice(inputs_ptr, inputs_len) }?
        };
        let reg = native_ext_registry();
        let out = reg.eval(&id, slot, frame, inputs).map_err(engine)?;
        copy_out_bytes(&out, out_ptr, out_cap, out_len)
    })
}

/// Build a declarative packed binary `baku.panel/2` (`BPN2`) descriptor from a native extension.
///
/// # Safety
/// `panel_id` must be a readable UTF-8 C string; `out_len` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_ext_panel(
    panel_id: *const c_char,
    slot_ptr: *const u8,
    slot_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        let id = unsafe { text(panel_id) }?;
        let slot = if slot_len == 0 {
            &[][..]
        } else {
            unsafe { slice(slot_ptr, slot_len) }?
        };
        let reg = native_ext_registry();
        let out = reg.build_panel(&id, slot).map_err(engine)?;
        copy_out_bytes(&out, out_ptr, out_cap, out_len)
    })
}

/// Build a packed binary `baku.overlay/1` (`BOV1`) 3D viewport overlay from a native extension.
///
/// # Safety
/// `overlay_id` must be a readable UTF-8 C string; `out_len` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_ext_overlay(
    overlay_id: *const c_char,
    slot_ptr: *const u8,
    slot_len: usize,
    frame: f32,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        if !frame.is_finite() {
            return Err(invalid("frame must be finite"));
        }
        let id = unsafe { text(overlay_id) }?;
        let slot = if slot_len == 0 {
            &[][..]
        } else {
            unsafe { slice(slot_ptr, slot_len) }?
        };
        let reg = native_ext_registry();
        let out = reg.build_overlay(&id, slot, frame).map_err(engine)?;
        copy_out_bytes(&out, out_ptr, out_cap, out_len)
    })
}

// =============================================================================
// Direct Armature Bone Pose & Full-Body IK (`baku.h` Blind Test #3 Gap Fixes)
// =============================================================================

/// Set a direct pose bone quaternion (`[x, y, z, w]`) and optional local offset (`loc_xyz_opt`)
/// on an armature or rigged asset at `frame`.
///
/// # Safety
/// `bone_name` must be a readable UTF-8 C string; `quat_xyzw` must point to 4 readable floats;
/// `loc_xyz_opt` may be NULL or point to 3 readable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_armature_set_bone_pose(
    scene: u64,
    object_id: u32,
    bone_name: *const c_char,
    frame: u32,
    quat_xyzw: *const f32,
    loc_xyz_opt: *const f32,
) -> BaStatus {
    boundary(|| {
        let bone = unsafe { text(bone_name) }?;
        if bone.is_empty() {
            return Err(invalid("bone_name must not be empty"));
        }
        let q_slice = unsafe { slice(quat_xyzw, 4) }?;
        if !q_slice.iter().all(|v| v.is_finite()) {
            return Err(invalid("non-finite bone quaternion"));
        }
        let q = Quat::from_xyzw(q_slice[0], q_slice[1], q_slice[2], q_slice[3]);
        let q = if q.length_squared() > 1e-12 {
            q.normalize()
        } else {
            Quat::IDENTITY
        };
        let loc = if loc_xyz_opt.is_null() {
            None
        } else {
            let l = unsafe { slice(loc_xyz_opt, 3) }?;
            if !l.iter().all(|v| v.is_finite()) {
                return Err(invalid("non-finite bone location"));
            }
            Some([l[0], l[1], l[2]])
        };
        if engine::is_engine_scene(scene) {
            return engine::with_engine(scene, |ctx| {
                engine::spatial_render::armature_set_bone_pose(
                    ctx,
                    object_id,
                    &bone,
                    frame,
                    q.to_array(),
                    loc,
                )
            });
        }
        with(&SCENES, scene, |d| {
            // If `object_id` belongs to a rigged asset with this joint, update its live pose immediately.
            for a in &mut d.film.assets {
                if a.contains(object_id) && a.has_joint(&bone) {
                    a.set_joint_quat(&bone, q);
                }
            }
            d.bone_poses.insert((object_id, bone, frame), (q.to_array(), loc));
            d.edited = true;
            Ok(())
        })
    })
}

/// Solve an analytical / FABRIK kinematic chain ending at `end_bone` toward `target_xyz`
/// (with optional `pole_xyz_opt` bias) and store the solved pose bone rotations on `scene` at
/// `frame`.
///
/// # Safety
/// `end_bone` must be a readable UTF-8 C string; `target_xyz` must point to 3 readable floats;
/// `pole_xyz_opt` may be NULL or point to 3 readable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_anim_solve_fullbody_ik(
    scene: u64,
    object_id: u32,
    frame: u32,
    end_bone: *const c_char,
    chain_len: u32,
    target_xyz: *const f32,
    pole_xyz_opt: *const f32,
    iterations: u32,
) -> BaStatus {
    boundary(|| {
        let bone = unsafe { text(end_bone) }?;
        if bone.is_empty() {
            return Err(invalid("end_bone must not be empty"));
        }
        if chain_len == 0 {
            return Err(invalid("chain_len must be >= 1"));
        }
        let t_slice = unsafe { slice(target_xyz, 3) }?;
        if !t_slice.iter().all(|v| v.is_finite()) {
            return Err(invalid("non-finite IK target"));
        }
        let target = Vec3::from_slice(t_slice);
        let pole = if pole_xyz_opt.is_null() {
            None
        } else {
            let p = unsafe { slice(pole_xyz_opt, 3) }?;
            if !p.iter().all(|v| v.is_finite()) {
                return Err(invalid("non-finite IK pole"));
            }
            Some(Vec3::from_slice(p))
        };
        let iters = iterations.max(1);

        if engine::is_engine_scene(scene) {
            return Err(engine(
                "ba_anim_solve_fullbody_ik requires a standalone document scene with a rigged asset; engine-backed scene IK is not yet supported",
            ));
        }
        with(&SCENES, scene, |d| {
            // Try solving against a rigged asset's live skeleton hierarchy if present.
            let mut solved_any = false;
            for a in &mut d.film.assets {
                if a.contains(object_id) && a.has_joint(&bone) {
                    let solved = a.solve_chain_ik(&bone, chain_len as usize, target, pole, iters)?;
                    for (bname, q) in solved {
                        a.set_joint_quat(&bname, q);
                        d.bone_poses.insert((object_id, bname, frame), (q.to_array(), None));
                    }
                    solved_any = true;
                    break;
                }
            }
            if !solved_any {
                // Fallback: record direct aim rotation toward target for custom/extension skeletons.
                let dir = if target.length_squared() > 1e-8 {
                    target.normalize()
                } else {
                    Vec3::Y
                };
                let mut q = Quat::from_rotation_arc(Vec3::Y, dir);
                if let Some(p) = pole {
                    let twist_axis = dir;
                    let ref_x = q * Vec3::X;
                    let proj_p = (p - twist_axis * p.dot(twist_axis)).normalize_or_zero();
                    if proj_p.length_squared() > 1e-6 {
                        let angle = ref_x.angle_between(proj_p);
                        let sign = if ref_x.cross(proj_p).dot(twist_axis) >= 0.0 {
                            1.0
                        } else {
                            -1.0
                        };
                        q = Quat::from_axis_angle(twist_axis, sign * angle) * q;
                    }
                }
                d.bone_poses
                    .insert((object_id, bone, frame), (q.normalize().to_array(), Some(target.to_array())));
            }
            d.edited = true;
            Ok(())
        })
    })
}