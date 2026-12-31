//! Package A5 + Package C integration: pure-Blood ABI v3 two-bone actor fixture
//! exercising hidden-part channels, keyed bone channels, returned actor bones,
//! placed world matrix inputs, actor dependency ordering and cycle rejection.

use ba_core::dom::{Kind, NativeEngine, frame_data};
use ba_data_abi::ext::native_v2::{host_target_triple, target_lib_filenames};
use ba_ffi::*;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const EVAL_FLAGGED: &str = "baku.test_rig_c.eval";
const EVAL_PLAIN: &str = "baku.test_rig_c.plain";

const BLOOD_SOURCE: &str = r#"namespace rig_c_ext

// Pure-Blood ABI v3 2-bone actor fixture: root -> tip with Body and Coat meshes.
// Encodes every observed input channel and the BCI1 placed 3x4 matrix into the
// Body mesh vertices and returns a rotated/translated tip bone in BEV2.

pub const ABI_BLOOD: u32 = 3u32
pub const OK: i32 = 0i32
pub const ERR_INVALID_ARG: i32 = 1i32
pub const ERR_INVALID_HANDLE: i32 = 2i32
pub const ERR_ENGINE: i32 = 5i32
pub const ERR_VALIDATION: i32 = 7i32

pub const MAGIC_EVAL_V2: u32 = 0x32564542u32
pub const MAGIC_INPUTS_V1: u32 = 0x31494342u32
pub const EVAL_VERSION: u16 = 3u16
pub const MESH_TOPOLOGY: u32 = 1u32
pub const MESH_QUADS: u32 = 2u32
pub const TIP_OFFSET_X: f32 = 0.25f32
pub const TIP_BASE_Z: f32 = 1.0f32

pub extern service HostRaw {
    @indirect fn lookup(fp: u64, name: [u8]) -> u64;
    @indirect fn reg_meta(fp: u64, reg_ctx: u64, ext_id: [u8], version: [u8], name: [u8], summary: [u8], ext_ctx: u64) -> i32;
    @indirect fn reg_shutdown(fp: u64, reg_ctx: u64, shutdown: u64) -> i32;
    @indirect fn reg_eval(fp: u64, reg_ctx: u64, eval_id: [u8], slot_id: [u8], flags: u32, eval: u64) -> i32;
    @indirect fn reg_actor(fp: u64, reg_ctx: u64, eval_id: [u8], flags: u32, setup: u64) -> i32;
    @indirect fn buf_clear(fp: u64, buf: u64) -> i32;
    @indirect fn buf_write(fp: u64, buf: u64, data: [u8]) -> i32;
}

pub extern service SelfSyms {
    @c_symbol("bext_shutdown")
    fn shutdown_sym() -> std.ffi.CFn<fn(u64)>;
    @c_symbol("bext_eval")
    fn eval_sym() -> std.ffi.CFn<fn(u64, [u8], f32, [u8], u64) -> i32>;
    @c_symbol("bext_eval_plain")
    fn eval_plain_sym() -> std.ffi.CFn<fn(u64, [u8], f32, [u8], u64) -> i32>;
    @c_symbol("bext_actor_setup")
    fn setup_sym() -> std.ffi.CFn<fn(u64, u64, u64, [u8]) -> i32>;
}

@derive(Copy)
pub struct Addrs {
    pub buf_clear: u64
    pub buf_write: u64
}

pub struct ExtBox {
    pub addrs: Addrs
    pub counter: std.sync.Shared<std.sync.Mutex<u64>>
}

priv fn drop_ext(move b: ExtBox) {
    std.sync.Shared.release_mutex<u64>(move b.counter)
}

priv fn lookup_addr(host_lookup: u64, name: str) -> u64 needs { HostRaw, std.Unsafe } {
    let nb = std.bytes.of_str(name)
    HostRaw.lookup(host_lookup, nb.view_of())
}

priv fn box_addrs(ctx: u64) -> Option<Addrs> {
    loop (tries: u64 = 0u64) {
        let got = std.hot.try_with_box<ExtBox, Addrs>(ctx, |b| -> Addrs { b.addrs })
        if got is .Some(a) {
            return .Some(a)
        }
        if tries >= 10000000u64 {
            return .None
        }
        continue(tries + 1u64)
    }
}

priv fn box_bump_counter(ctx: u64) -> Option<u64> {
    loop (tries: u64 = 0u64) {
        let got = std.hot.try_with_box<ExtBox, u64>(ctx, |b| -> u64 {
            let h = b.counter.share()
            let nv = std.sync.Shared.with_mutex<u64, u64>(h, |mut v: u64| -> u64 {
                v = v + 1u64
                v
            })
            std.sync.Shared.release_mutex<u64>(move h)
            nv
        })
        if got is .Some(n) {
            return .Some(n)
        }
        if tries >= 10000000u64 {
            return .None
        }
        continue(tries + 1u64)
    }
}

priv fn out_clear_write(addrs: Addrs, out: u64, data: [u8]) -> i32 needs { HostRaw, std.Unsafe } {
    let st = HostRaw.buf_clear(addrs.buf_clear, out)
    if st != OK {
        return st
    }
    HostRaw.buf_write(addrs.buf_write, out, data)
}

priv fn push_f32(mut v: Vec<u8>, x: f32) {
    v.push_u32_le(std.f32.to_bits(x))
}

priv fn push_i32(mut v: Vec<u8>, x: i32) {
    v.push_u32_le(x.to_u32())
}

priv fn push_vec3(mut v: Vec<u8>, x: f32, y: f32, z: f32) {
    push_f32(mut v, x)
    push_f32(mut v, y)
    push_f32(mut v, z)
}

priv fn pad4(mut v: Vec<u8>) {
    while (v.len() % 4u64) != 0u64 {
        v.push_byte(0u8)
    }
}

priv fn push_str(mut v: Vec<u8>, s: str) {
    v.push_u32_le(s.len().to_u32())
    v.push_str(s)
    pad4(mut v)
}

priv fn patch_u32(mut v: Vec<u8>, at: u64, value: u32) {
    let s = v.slice_mut(at, at + 4u64)
    std.bytes.store_u32_le_slice(mut s, 0u64, value)
}

priv fn hash64(name: str) -> u64 {
    let acc: u64 = 0xcbf29ce484222325u64
    let b = std.bytes.of_str(name)
    loop (i: u64 = 0u64) {
        if i >= b.len() {
            break
        }
        acc = (acc ^ b[i].to_u64()).wrapping_mul(0x100000001b3u64)
        continue(i + 1u64)
    }
    acc
}

priv fn in_f32(inputs: [u8], off: u64) -> f32 {
    std.f32.from_bits(std.bytes.load_u32_le(inputs, off))
}

priv fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let ax = a[0u64]; let ay = a[1u64]; let az = a[2u64]; let aw = a[3u64]
    let bx = b[0u64]; let by = b[1u64]; let bz = b[2u64]; let bw = b[3u64]
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

priv fn tip_matrix(q: [f32; 4], loc: [f32; 3]) -> [f32; 12] {
    let qx = q[0u64]; let qy = q[1u64]; let qz = q[2u64]; let qw = q[3u64]
    let n = std.f32.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    let inv = if n > 0.000001f32 { 1.0f32 / n } else { 1.0f32 }
    let x = qx * inv; let y = qy * inv; let z = qz * inv; let w = qw * inv
    let xx = x*x; let yy = y*y; let zz = z*z
    let xy = x*y; let xz = x*z; let yz = y*z
    let wx = w*x; let wy = w*y; let wz = w*z
    let m00 = 1.0f32 - 2.0f32*(yy + zz)
    let m01 = 2.0f32*(xy - wz)
    let m02 = 2.0f32*(xz + wy)
    let m10 = 2.0f32*(xy + wz)
    let m11 = 1.0f32 - 2.0f32*(xx + zz)
    let m12 = 2.0f32*(yz - wx)
    let m20 = 2.0f32*(xz - wy)
    let m21 = 2.0f32*(yz + wx)
    let m22 = 1.0f32 - 2.0f32*(xx + yy)
    // Left-multiply by a half-turn around X so the actor pose is never bare.
    let tx = TIP_OFFSET_X + loc[0u64]
    let ty = loc[1u64]
    let tz = TIP_BASE_Z + loc[2u64]
    [m00, m01, m02, tx, -m10, -m11, -m12, ty, -m20, -m21, -m22, tz]
}

priv fn init_impl(abi_version: u32, assets_dir: [u8], host_lookup: u64, reg_ctx: u64) -> i32 needs { HostRaw, SelfSyms, std.Unsafe } {
    if abi_version != ABI_BLOOD {
        return ERR_INVALID_ARG
    }
    let assets = std.text.from_utf8_lossy(assets_dir)
    let f_meta = lookup_addr(host_lookup, "ba_ext_reg_meta")
    let f_shutdown = lookup_addr(host_lookup, "ba_ext_reg_shutdown")
    let f_eval = lookup_addr(host_lookup, "ba_ext_reg_eval")
    let f_actor = lookup_addr(host_lookup, "ba_ext_reg_actor")
    let a = Addrs {
        buf_clear: lookup_addr(host_lookup, "ba_ext_buf_clear")
        buf_write: lookup_addr(host_lookup, "ba_ext_buf_write")
    }
    if f_meta == 0u64 || f_shutdown == 0u64 || f_eval == 0u64 || f_actor == 0u64 || a.buf_clear == 0u64 || a.buf_write == 0u64 {
        return ERR_INVALID_ARG
    }
    let s = std.hot.try_box_new_shared<ExtBox>(ExtBox {
        addrs: a
        counter: std.sync.Shared.new_mutex<u64>(0u64)
    })
    let h = 0u64
    match move s {
        .Ok(v) => { h = v },
        .Err(b) => {
            drop_ext(move b)
            return ERR_ENGINE
        }
    }
    if h == 0u64 {
        return ERR_ENGINE
    }
    let st_meta = HostRaw.reg_meta(f_meta, reg_ctx, "baku.test_rig_c", "1.0.0", "Rig C actor", "Two-bone actor fixture", h)
    if st_meta != OK {
        if std.hot.try_box_into_inner<ExtBox>(h) is .Some(b) {
            drop_ext(move b)
        }
        return st_meta
    }
    let st = HostRaw.reg_shutdown(f_shutdown, reg_ctx, SelfSyms.shutdown_sym().raw())
    if st != OK { return st }
    let st = HostRaw.reg_eval(f_eval, reg_ctx, "baku.test_rig_c.eval", "", 1u32, SelfSyms.eval_sym().raw())
    if st != OK { return st }
    let st = HostRaw.reg_eval(f_eval, reg_ctx, "baku.test_rig_c.plain", "", 1u32, SelfSyms.eval_plain_sym().raw())
    if st != OK { return st }
    let st = HostRaw.reg_actor(f_actor, reg_ctx, "baku.test_rig_c.eval", 15u32, SelfSyms.setup_sym().raw())
    if st != OK { return st }
    let st = HostRaw.reg_actor(f_actor, reg_ctx, "baku.test_rig_c.plain", 0u32, SelfSyms.setup_sym().raw())
    if st != OK { return st }
    let _ = assets
    OK
}

@export("ba_ext_init_blood")
pub fn ba_ext_init_blood(abi_version: u32, assets_dir: [u8], host_lookup: u64, reg_ctx: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw, SelfSyms } {
            init_impl(abi_version, assets_dir, host_lookup, reg_ctx)
        }
    }
}

@export("bext_shutdown")
pub fn bext_shutdown(ctx: u64) {
    let got = std.hot.try_box_into_inner<ExtBox>(ctx)
    match move got {
        .Some(b) => { drop_ext(move b) },
        .None => ()
    }
}

@export("bext_actor_setup")
pub fn bext_actor_setup(ctx: u64, scene: u64, entity: u64, slot: [u8]) -> i32 {
    let _ = ctx
    let _ = scene
    let _ = entity
    let _ = slot
    OK
}

priv fn eval_impl(ctx: u64, slot: [u8], frame: f32, inputs: [u8], out: u64) -> i32 needs { HostRaw, std.Unsafe } {
    let a = box_addrs(ctx) ?? return ERR_INVALID_HANDLE
    let run = box_bump_counter(ctx) ?? return ERR_INVALID_HANDLE
    let _ = slot
    if !std.f32.is_finite(frame) {
        return ERR_INVALID_ARG
    }
    let hidden_count = 0.0f32
    let hidden_body = 0.0f32
    let hidden_coat = 0.0f32
    let channel_count = 0.0f32
    let bone_count = 0.0f32
    let placed = 0.0f32
    let has_cq = 0.0f32
    let has_lq = 0.0f32
    let share = 1.0f32
    let cq: [f32; 4] = [0.0f32, 0.0f32, 0.0f32, 1.0f32]
    let lq: [f32; 4] = [0.0f32, 0.0f32, 0.0f32, 1.0f32]
    let ca: [f32; 3] = [0.0f32, 0.0f32, 0.0f32]
    let la: [f32; 3] = [0.0f32, 0.0f32, 0.0f32]
    let world: [f32; 12] = [0.0f32; 12]

    let h_hidden_body = hash64("hidden:Body")
    let h_hidden_coat = hash64("hidden:Coat")
    let h_bone = hash64("bone:tip")
    let h_bone_at = hash64("bone_at:tip")
    let h_bone_laid = hash64("bone_laid:tip")
    let h_bone_laid_at = hash64("bone_laid_at:tip")
    let h_bone_share = hash64("bone_share:tip")

    if inputs.len() >= 24u64 && std.bytes.load_u32_le(inputs, 0u64) == MAGIC_INPUTS_V1 {
        let word = std.bytes.load_u32_le(inputs, 4u64)
        let flags = word >> 16u32
        let placed_bit = (flags & 1u32) != 0u32
        if placed_bit {
            placed = 1.0f32
        }
        let nchan = std.bytes.load_u32_le(inputs, 16u64)
        let nres = std.bytes.load_u32_le(inputs, 20u64)
        channel_count = nchan.to_f32()
        let max_channels = (inputs.len() - 24u64) / 40u64
        let count = if nchan.to_u64() > max_channels { 0u32 } else { nchan }
        if nchan.to_u64() > max_channels {
            return ERR_VALIDATION
        }
        loop (i: u32 = 0u32) {
            if i >= count {
                break
            }
            let base = 24u64 + i.to_u64() * 40u64
            let h = std.bytes.load_u64_le(inputs, base)
            let kind = std.bytes.load_u32_le(inputs, base + 8u64)
            let v0 = in_f32(inputs, base + 16u64)
            let v1 = in_f32(inputs, base + 20u64)
            let v2 = in_f32(inputs, base + 24u64)
            let v3 = in_f32(inputs, base + 28u64)
            if h == h_hidden_body && kind == 0u32 {
                hidden_count = hidden_count + 1.0f32
                hidden_body = v0
            }
            if h == h_hidden_coat && kind == 0u32 {
                hidden_count = hidden_count + 1.0f32
                hidden_coat = v0
            }
            if h == h_bone && kind == 2u32 {
                cq[0u64] = v0; cq[1u64] = v1; cq[2u64] = v2; cq[3u64] = v3
                has_cq = 1.0f32
                bone_count = bone_count + 1.0f32
            }
            if h == h_bone_at && kind == 1u32 {
                ca[0u64] = v0; ca[1u64] = v1; ca[2u64] = v2
                bone_count = bone_count + 1.0f32
            }
            if h == h_bone_laid && kind == 2u32 {
                lq[0u64] = v0; lq[1u64] = v1; lq[2u64] = v2; lq[3u64] = v3
                has_lq = 1.0f32
                bone_count = bone_count + 1.0f32
            }
            if h == h_bone_laid_at && kind == 1u32 {
                la[0u64] = v0; la[1u64] = v1; la[2u64] = v2
                bone_count = bone_count + 1.0f32
            }
            if h == h_bone_share && kind == 0u32 {
                share = v0
                bone_count = bone_count + 1.0f32
            }
            continue(i + 1u32)
        }
        let at = 24u64 + nchan.to_u64() * 40u64 + nres.to_u64() * 8u64
        if placed_bit && inputs.len() >= at + 48u64 {
            loop (j: u64 = 0u64) {
                if j >= 12u64 {
                    break
                }
                world[j] = in_f32(inputs, at + j * 4u64)
                continue(j + 1u64)
            }
        }
    }

    let baseq: [f32; 4] = [0.0f32, 0.0f32, 0.0f32, 1.0f32]
    if has_lq > 0.5f32 {
        baseq[0u64] = lq[0u64]; baseq[1u64] = lq[1u64]; baseq[2u64] = lq[2u64]; baseq[3u64] = lq[3u64]
    }
    let q = quat_mul(cq, baseq)
    let loc: [f32; 3] = [la[0u64] + ca[0u64], la[1u64] + ca[1u64], la[2u64] + ca[2u64]]
    let tm = tip_matrix(q, loc)
    let runf = run.to_f32()

    let payload = Vec.with_capacity<u8>(4096u64)
    payload.push_u32_le(MAGIC_EVAL_V2)
    payload.push_u16_le(EVAL_VERSION)
    payload.push_u16_le(0u16)
    payload.push_u64_le(0u64)
    payload.push_u32_le(2u32)
    payload.push_u32_le(0u32)
    payload.push_u32_le(2u32)
    payload.push_u32_le(0u32)
    payload.push_u32_le(0u32)
    payload.push_u32_le(0u32)

    // Body: twelve vertices; one quad uses vertices 0..3.
    let body_start = payload.len()
    payload.push_u32_le(0u32)
    payload.push_u32_le(MESH_TOPOLOGY | MESH_QUADS)
    payload.push_u64_le(hash64("rig_c.body.v1"))
    payload.push_u32_le(12u32)
    payload.push_u32_le(1u32)
    payload.push_u32_le(4u32)
    payload.push_u32_le(0u32)
    payload.push_u32_le(0u32)
    payload.push_u32_le(0u32)
    payload.push_u32_le(0u32)
    payload.push_u32_le(0u32)
    payload.push_byte(200u8); payload.push_byte(200u8)
    payload.push_byte(200u8); payload.push_byte(255u8)
    push_f32(mut payload, 0.5f32)
    push_f32(mut payload, 0.0f32)
    push_str(mut payload, "Body")
    push_vec3(mut payload, hidden_count, hidden_coat, hidden_body)
    push_vec3(mut payload, channel_count, bone_count, placed)
    push_vec3(mut payload, cq[0u64], cq[1u64], cq[2u64])
    push_vec3(mut payload, cq[3u64], lq[0u64], lq[1u64])
    push_vec3(mut payload, lq[2u64], lq[3u64], share)
    push_vec3(mut payload, runf, loc[0u64], loc[1u64])
    push_vec3(mut payload, loc[2u64], has_cq, has_lq)
    push_vec3(mut payload, world[0u64], world[1u64], world[2u64])
    push_vec3(mut payload, world[3u64], world[4u64], world[5u64])
    push_vec3(mut payload, world[6u64], world[7u64], world[8u64])
    push_vec3(mut payload, world[9u64], world[10u64], world[11u64])
    push_vec3(mut payload, frame, 0.0f32, 0.0f32)
    payload.push_u32_le(0u32)
    payload.push_u32_le(1u32)
    payload.push_u32_le(2u32)
    payload.push_u32_le(3u32)
    pad4(mut payload)
    let body_size = payload.len() - body_start
    patch_u32(mut payload, body_start, body_size.to_u32())

    // Coat: four vertices, one quad.
    let coat_start = payload.len()
    payload.push_u32_le(0u32)
    payload.push_u32_le(MESH_TOPOLOGY | MESH_QUADS)
    payload.push_u64_le(hash64("rig_c.coat.v1"))
    payload.push_u32_le(4u32)
    payload.push_u32_le(1u32)
    payload.push_u32_le(4u32)
    payload.push_u32_le(0u32)
    payload.push_u32_le(0u32)
    payload.push_u32_le(0u32)
    payload.push_u32_le(0u32)
    payload.push_u32_le(0u32)
    payload.push_byte(120u8); payload.push_byte(150u8)
    payload.push_byte(200u8); payload.push_byte(255u8)
    push_f32(mut payload, 0.7f32)
    push_f32(mut payload, 0.0f32)
    push_str(mut payload, "Coat")
    push_vec3(mut payload, -0.5f32, -0.5f32, 0.1f32)
    push_vec3(mut payload, 0.5f32, -0.5f32, 0.1f32)
    push_vec3(mut payload, 0.5f32, 0.5f32, 0.1f32)
    push_vec3(mut payload, -0.5f32, 0.5f32, 0.1f32)
    payload.push_u32_le(0u32)
    payload.push_u32_le(1u32)
    payload.push_u32_le(2u32)
    payload.push_u32_le(3u32)
    pad4(mut payload)
    let coat_size = payload.len() - coat_start
    patch_u32(mut payload, coat_start, coat_size.to_u32())

    // root bone.
    let root_start = payload.len()
    payload.push_u32_le(0u32)
    push_str(mut payload, "root")
    push_i32(mut payload, -1i32)
    push_vec3(mut payload, 0.0f32, 0.0f32, 0.0f32)
    push_vec3(mut payload, 0.0f32, 0.0f32, 1.0f32)
    push_f32(mut payload, 1.0f32); push_f32(mut payload, 0.0f32); push_f32(mut payload, 0.0f32); push_f32(mut payload, 0.0f32)
    push_f32(mut payload, 0.0f32); push_f32(mut payload, 1.0f32); push_f32(mut payload, 0.0f32); push_f32(mut payload, 0.0f32)
    push_f32(mut payload, 0.0f32); push_f32(mut payload, 0.0f32); push_f32(mut payload, 1.0f32); push_f32(mut payload, 0.0f32)
    pad4(mut payload)
    let root_size = payload.len() - root_start
    patch_u32(mut payload, root_start, root_size.to_u32())

    // tip bone: rotated/translated actor pose.
    let tip_start = payload.len()
    payload.push_u32_le(0u32)
    push_str(mut payload, "tip")
    push_i32(mut payload, 0i32)
    push_vec3(mut payload, 0.0f32, 0.0f32, 1.0f32)
    push_vec3(mut payload, 0.0f32, 0.0f32, 2.0f32)
    loop (i: u64 = 0u64) {
        if i >= 12u64 {
            break
        }
        push_f32(mut payload, tm[i])
        continue(i + 1u64)
    }
    pad4(mut payload)
    let tip_size = payload.len() - tip_start
    patch_u32(mut payload, tip_start, tip_size.to_u32())

    out_clear_write(a, out, payload.view_of())
}

@export("bext_eval")
pub fn bext_eval(ctx: u64, slot: [u8], frame: f32, inputs: [u8], out: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw } {
            eval_impl(ctx, slot, frame, inputs, out)
        }
    }
}

@export("bext_eval_plain")
pub fn bext_eval_plain(ctx: u64, slot: [u8], frame: f32, inputs: [u8], out: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw } {
            eval_impl(ctx, slot, frame, inputs, out)
        }
    }
}
"#;

fn blood_version(path: &Path) -> (u32, u32, u32) {
    let out = Command::new(path)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("failed to run {} --version: {e}", path.display()));
    assert!(
        out.status.success(),
        "{} --version failed: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("blood "))
        .unwrap_or_else(|| panic!("unexpected blood --version output: {text:?}"));
    let token = line
        .trim_start_matches("blood")
        .split_whitespace()
        .next()
        .expect("missing version token");
    let mut parts = token.split('.');
    let major = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .expect("major version");
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .expect("minor version");
    let patch = parts
        .next()
        .map(|s| s.split(|c: char| !c.is_ascii_digit()).next().unwrap_or(""))
        .and_then(|s| s.parse::<u32>().ok())
        .expect("patch version");
    (major, minor, patch)
}

fn find_blood() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("BLOOD_BIN").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(explicit);
        assert!(
            path.is_file(),
            "BLOOD_BIN points to a missing file: {}",
            path.display()
        );
        let version = blood_version(&path);
        assert!(
            version >= (0, 0, 26),
            "BLOOD_BIN {} is blood {}.{}.{}, require >= 0.0.28",
            path.display(),
            version.0,
            version.1,
            version.2
        );
        return Some(path);
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(if cfg!(windows) { "blood.exe" } else { "blood" });
        if candidate.is_file() && blood_version(&candidate) >= (0, 0, 26) {
            return Some(candidate);
        }
    }
    None
}

fn write_file(path: &Path, text: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(path, text).unwrap();
}

fn build_fixture(out: &Path, blood: &Path) -> PathBuf {
    let root = out.join("rig_c_ext");
    write_file(
        &root.join("package.blood"),
        "Package {\n    name: \"rig_c_ext\"\n    version: \"1.0.0\"\n    toolchain: \"0.0.28\"\n    ffi: Ffi { symbols: [\"@indirect\", \"ba_ext_*\", \"bext_*\"] }\n}\n",
    );
    write_file(
        &root.join("extension.toml"),
        "[extension]\nschema = \"baku.extension/2\"\nid = \"baku.test_rig_c\"\nversion = \"1.0.0\"\nname = \"Rig C test actor\"\nsummary = \"Two-bone actor fixture for A5 and package C\"\nlicense = \"Apache-2.0\"\n\n[native]\nabi_version = 3\nlibrary = \"baku_test_rig_c\"\n",
    );
    write_file(&root.join("src/rig_c.blood"), BLOOD_SOURCE);
    let target = host_target_triple();
    let filename = target_lib_filenames("baku_test_rig_c", &target)
        .into_iter()
        .next()
        .expect("host target library filename");
    let out_lib = root.join("lib").join(&target).join(filename);
    std::fs::create_dir_all(out_lib.parent().unwrap()).unwrap();
    let output = Command::new(blood)
        .args([
            "--no-color",
            "build",
            "rig_c_ext",
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&out_lib)
        .current_dir(&root)
        .env("BLOOD_TOOLCHAIN", "local")
        .output()
        .expect("spawn blood build");
    assert!(
        output.status.success(),
        "blood build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        out_lib.is_file(),
        "blood build did not produce {}",
        out_lib.display()
    );
    root
}

/// Load the fixture extension once: the registry is process-wide.
fn extensions() -> &'static Path {
    static DIR: OnceLock<tempfile::TempDir> = OnceLock::new();
    DIR.get_or_init(|| {
        let blood = find_blood().expect("blood >= 0.0.28 not found via BLOOD_BIN or PATH");
        let dir = tempfile::tempdir().unwrap();
        let root = build_fixture(dir.path(), &blood);
        let package = CString::new(root.to_str().unwrap()).unwrap();
        let mut id = [0u8; 64];
        let mut len = 0;
        ok(unsafe { ba_ext_load(package.as_ptr(), id.as_mut_ptr(), id.len(), &mut len) });
        dir
    })
    .path()
}

fn ok(status: BaStatus) {
    assert_eq!(status, BaStatus::Ok, "{}", last_error_string());
}

fn c(text: &str) -> CString {
    CString::new(text).unwrap()
}

fn on<T>(engine: &mut NativeEngine, f: impl FnOnce(u64) -> T) -> T {
    with_engine_scene(engine, f).0
}

fn find_object(scene: u64, name: &str) -> u32 {
    let name = c(name);
    let mut id = 0u32;
    ok(unsafe { ba_scene_find_object(scene, name.as_ptr(), &mut id) });
    id
}

fn scene_part(scene: u64, actor: &str, part: &str) -> u32 {
    let actor = c(actor);
    let part = c(part);
    let mut id = 0u32;
    ok(unsafe { ba_actor_part(scene, actor.as_ptr(), part.as_ptr(), &mut id) });
    id
}

fn bind(engine: &mut NativeEngine, name: &str, eval_id: &str) {
    extensions();
    let name = c(name);
    let eval_id = c(eval_id);
    on(engine, |scene| {
        ok(unsafe {
            ba_actor_bind(
                scene,
                name.as_ptr(),
                eval_id.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
            )
        })
    });
}

fn cube_geometry() -> ba_core::dom::mesh::MeshGeometry {
    let positions = vec![
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let faces = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let corner_verts = faces.iter().flatten().copied().collect();
    let face_offsets = (0..=faces.len() as i32).map(|i| i * 4).collect();
    ba_core::dom::mesh::MeshGeometry {
        positions,
        edges: Vec::new(),
        face_offsets,
        corner_verts,
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: Vec::new(),
        sharp_edge: Vec::new(),
    }
}

fn cube_mesh_object(engine: &mut NativeEngine, name: &str) -> ba_core::dom::Handle {
    let mesh = engine.create(Kind::Mesh, &format!("{name}Mesh")).unwrap();
    engine.mesh_replace(mesh, &cube_geometry()).unwrap();
    engine.create_object(name, Some(mesh)).unwrap()
}

type BoneDesc<'a> = (&'a str, i32, [f32; 3], [f32; 3], f32);

fn build_bones(bones: &[BoneDesc<'_>]) -> (Vec<BaBoneDef>, Vec<u8>) {
    let mut names = Vec::new();
    let mut defs = Vec::new();
    for (name, parent, head, tail, roll) in bones {
        let offset = names.len() as u32;
        names.extend_from_slice(name.as_bytes());
        names.push(0);
        defs.push(BaBoneDef {
            name_off: offset,
            name_len: name.len() as u32,
            parent: *parent,
            head: *head,
            tail: *tail,
            roll: *roll,
        });
    }
    (defs, names)
}

fn two_bones() -> [BoneDesc<'static>; 2] {
    [
        ("root", -1, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0),
        ("tip", 0, [0.0, 0.0, 1.0], [0.0, 0.0, 2.0], 0.0),
    ]
}

fn put_armature(scene: u64, object: u32, bones: &[BoneDesc<'_>]) {
    let (defs, names) = build_bones(bones);
    ok(unsafe {
        ba_armature_put(
            scene,
            object,
            defs.as_ptr(),
            defs.len(),
            names.as_ptr(),
            names.len(),
        )
    });
}

#[allow(clippy::too_many_arguments)]
fn key_bones(
    scene: u64,
    object: u32,
    layer: &str,
    mode: u32,
    frames: &[f32],
    bones: &[&str],
    quats: &[f32],
    locations: Option<&[f32]>,
) {
    let layer = c(layer);
    let mut names = Vec::new();
    for bone in bones {
        names.extend_from_slice(bone.as_bytes());
        names.push(0);
    }
    ok(unsafe {
        ba_armature_key_bones(
            scene,
            object,
            layer.as_ptr(),
            mode,
            frames.as_ptr(),
            frames.len(),
            names.as_ptr(),
            names.len(),
            bones.len(),
            quats.as_ptr(),
            locations.map_or(std::ptr::null(), |values| values.as_ptr()),
        )
    });
}

fn quat_z(degrees: f32) -> [f32; 4] {
    let half = degrees.to_radians() * 0.5;
    [0.0, 0.0, half.sin(), half.cos()]
}

fn flat2(a: [f32; 4], b: [f32; 4]) -> [f32; 8] {
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

fn bone_matrix(scene: u64, object: u32, bone: &str, frame: f32) -> [f32; 12] {
    let bone = c(bone);
    let mut out = [0.0f32; 12];
    ok(unsafe { ba_armature_bone_matrix(scene, object, bone.as_ptr(), frame, out.as_mut_ptr()) });
    out
}

fn bone_names(scene: u64, object: u32) -> Vec<String> {
    let mut needed = 0usize;
    assert_eq!(
        unsafe { ba_armature_bones(scene, object, std::ptr::null_mut(), 0, &mut needed) },
        BaStatus::BufferTooSmall,
        "length query: {}",
        last_error_string()
    );
    let mut buffer = vec![0u8; needed];
    let mut length = 0usize;
    ok(unsafe {
        ba_armature_bones(scene, object, buffer.as_mut_ptr(), buffer.len(), &mut length)
    });
    buffer[..length]
        .split(|&byte| byte == 0)
        .filter(|item| !item.is_empty())
        .map(|item| String::from_utf8(item.to_vec()).unwrap())
        .collect()
}

fn body_vertices(engine: &mut NativeEngine, actor: &str) -> Vec<[f32; 3]> {
    let name = on(engine, |scene| {
        let id = scene_part(scene, actor, "Body");
        let mut buf = [0u8; 128];
        let mut len = 0usize;
        ok(unsafe { ba_object_name(scene, id, buf.as_mut_ptr(), buf.len(), &mut len) });
        String::from_utf8(buf[..len].to_vec()).unwrap()
    });
    let object = engine.find(Kind::Object, &name).unwrap();
    let mesh = engine.ptr(object, "data").unwrap().unwrap();
    engine.mesh_geometry(mesh).unwrap().positions
}

struct Obs {
    hidden_count: f32,
    hidden_coat: f32,
    hidden_body: f32,
    channel_count: f32,
    bone_channel_count: f32,
    placed: f32,
    cq: [f32; 4],
    lq: [f32; 4],
    share: f32,
    run: f32,
    loc: [f32; 3],
    has_cq: bool,
    has_lq: bool,
    world: [f32; 12],
}

fn observe(engine: &mut NativeEngine, actor: &str) -> Obs {
    let p = body_vertices(engine, actor);
    assert_eq!(p.len(), 12, "Body fixture vertex count");
    let mut world = [0.0f32; 12];
    world[0..3].copy_from_slice(&p[7]);
    world[3..6].copy_from_slice(&p[8]);
    world[6..9].copy_from_slice(&p[9]);
    world[9..12].copy_from_slice(&p[10]);
    Obs {
        hidden_count: p[0][0],
        hidden_coat: p[0][1],
        hidden_body: p[0][2],
        channel_count: p[1][0],
        bone_channel_count: p[1][1],
        placed: p[1][2],
        cq: [p[2][0], p[2][1], p[2][2], p[3][0]],
        lq: [p[3][1], p[3][2], p[4][0], p[4][1]],
        share: p[4][2],
        run: p[5][0],
        loc: [p[5][1], p[5][2], p[6][0]],
        has_cq: p[6][1] > 0.5,
        has_lq: p[6][2] > 0.5,
        world,
    }
}

fn approx(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

fn approx_slice<const N: usize>(a: [f32; N], b: [f32; N], tol: f32) -> bool {
    a.iter().zip(b.iter()).all(|(x, y)| approx(*x, *y, tol))
}

fn actor_tip_matrix(q: [f32; 4], loc: [f32; 3]) -> [f32; 12] {
    let q = glam::Quat::from_xyzw(q[0], q[1], q[2], q[3]).normalize();
    let m = glam::Mat3::from_quat(q);
    let row0 = [m.x_axis.x, m.y_axis.x, m.z_axis.x];
    let row1 = [m.x_axis.y, m.y_axis.y, m.z_axis.y];
    let row2 = [m.x_axis.z, m.y_axis.z, m.z_axis.z];
    [
        row0[0],
        row0[1],
        row0[2],
        0.25 + loc[0],
        -row1[0],
        -row1[1],
        -row1[2],
        loc[1],
        -row2[0],
        -row2[1],
        -row2[2],
        1.0 + loc[2],
    ]
}

fn object_center(scene: u64, object: u32) -> [f32; 3] {
    let mut bounds = BaBounds::default();
    ok(unsafe { ba_object_bounds(scene, object, 1, &mut bounds) });
    [
        0.5 * (bounds.min[0] + bounds.max[0]),
        0.5 * (bounds.min[1] + bounds.max[1]),
        0.5 * (bounds.min[2] + bounds.max[2]),
    ]
}

#[test]
fn a5_hears_hidden_reports_hide_show_and_delete_with_reevaluation() {
    extensions();
    let mut engine = NativeEngine::new().unwrap();
    bind(&mut engine, "Cloak", EVAL_FLAGGED);
    engine.flush_deferred().unwrap();

    let initial = observe(&mut engine, "Cloak");
    assert_eq!(initial.hidden_count, 0.0);
    assert_eq!(initial.hidden_coat, 0.0);
    assert_eq!(initial.hidden_body, 0.0);
    let mut last_run = initial.run;
    assert!(last_run > 0.0);

    on(&mut engine, |scene| {
        let coat = scene_part(scene, "Cloak", "Coat");
        ok(ba_object_set_hidden(scene, coat, 1))
    });
    engine.flush_deferred().unwrap();
    let hidden = observe(&mut engine, "Cloak");
    assert_eq!(hidden.hidden_count, 1.0, "hidden:Coat must be emitted");
    assert_eq!(hidden.hidden_coat, 1.0);
    assert_eq!(hidden.hidden_body, 0.0);
    assert!(hidden.run > last_run, "hide must re-evaluate the actor");
    last_run = hidden.run;

    on(&mut engine, |scene| {
        let coat = scene_part(scene, "Cloak", "Coat");
        ok(ba_object_set_hidden(scene, coat, 0))
    });
    engine.flush_deferred().unwrap();
    let shown = observe(&mut engine, "Cloak");
    assert_eq!(shown.hidden_count, 0.0, "hidden:Coat must disappear when shown");
    assert_eq!(shown.hidden_coat, 0.0);
    assert!(shown.run > last_run, "show must re-evaluate the actor");
    last_run = shown.run;

    on(&mut engine, |scene| {
        let coat = scene_part(scene, "Cloak", "Coat");
        ok(ba_object_delete(scene, coat))
    });
    engine.flush_deferred().unwrap();
    let deleted = observe(&mut engine, "Cloak");
    assert_eq!(deleted.hidden_count, 1.0, "deleted Coat reports hidden:Coat");
    assert_eq!(deleted.hidden_coat, 1.0);
    assert!(deleted.run > last_run, "delete must re-evaluate the actor");
    assert_ne!(on(&mut engine, |scene| {
        let name = c("Cloak.Coat");
        let mut id = 0u32;
        unsafe { ba_scene_find_object(scene, name.as_ptr(), &mut id) }
    }), BaStatus::Ok);

    engine.frame_set(10).unwrap();
    let later = observe(&mut engine, "Cloak");
    assert_eq!(later.hidden_count, 1.0, "deleted Coat stays reported");
}

#[test]
fn unflagged_actor_gets_no_extra_channels_and_no_placed_bit() {
    extensions();
    let mut engine = NativeEngine::new().unwrap();
    engine.create_object("Plain", None).unwrap();
    engine.flush_deferred().unwrap();
    with_engine_scene(&mut engine, |scene| {
        let plain = find_object(scene, "Plain");
        put_armature(scene, plain, &two_bones());
    });
    bind(&mut engine, "Plain", EVAL_PLAIN);
    engine.flush_deferred().unwrap();

    with_engine_scene(&mut engine, |scene| {
        let plain = find_object(scene, "Plain");
        let coat = scene_part(scene, "Plain", "Coat");
        let q = quat_z(90.0);
        key_bones(
            scene,
            plain,
            "",
            0,
            &[0.0, 10.0],
            &["tip"],
            &flat2(q, q),
            None,
        );
        ok(ba_object_set_hidden(scene, coat, 1));
        ok(ba_scene_pose(scene, plain, 0, 0, 2.0, 3.0, 4.0));
    });
    engine.frame_set(5).unwrap();
    engine.flush_deferred().unwrap();

    let obs = observe(&mut engine, "Plain");
    assert_eq!(obs.channel_count, 0.0, "no extra channels for unordered flags");
    assert_eq!(obs.bone_channel_count, 0.0);
    assert_eq!(obs.hidden_count, 0.0);
    assert_eq!(obs.placed, 0.0, "BA_INPUTS_PLACED must not be set");
    assert_eq!(obs.world, [0.0f32; 12], "no world matrix is sent");

    let plain_h = engine.find(Kind::Object, "Plain").unwrap();
    assert!(
        frame_data::actor_bones(engine.value(plain_h).unwrap()).is_none(),
        "RIG flag off must not store actor bone overrides"
    );
    with_engine_scene(&mut engine, |scene| {
        let plain = find_object(scene, "Plain");
        let tip = bone_matrix(scene, plain, "tip", 5.0);
        assert!(tip[3].abs() < 1e-4, "bare armature tip head x: {tip:?}");
    });
}

#[test]
fn c1_keyed_bones_reach_actor_combine_replace_and_baku_made_ignored() {
    extensions();
    let mut engine = NativeEngine::new().unwrap();
    engine.create_object("Rig", None).unwrap();
    engine.flush_deferred().unwrap();
    with_engine_scene(&mut engine, |scene| {
        let rig = find_object(scene, "Rig");
        put_armature(scene, rig, &two_bones());
    });
    bind(&mut engine, "Rig", EVAL_FLAGGED);
    engine.flush_deferred().unwrap();

    with_engine_scene(&mut engine, |scene| {
        let rig = find_object(scene, "Rig");
        // Own action keyed in Combine mode at 12 and 13.
        key_bones(
            scene,
            rig,
            "",
            1,
            &[12.0, 13.0],
            &["tip"],
            &flat2(quat_z(30.0), quat_z(150.0)),
            None,
        );
        // NLA Replace strip starting at 48, holding through 60.
        key_bones(
            scene,
            rig,
            "fall",
            0,
            &[48.0, 60.0],
            &["tip"],
            &flat2(quat_z(120.0), quat_z(120.0)),
            None,
        );
        // Strip that must be ignored by the actor channel sampler.
        key_bones(
            scene,
            rig,
            "baku.made",
            0,
            &[0.0, 100.0],
            &["tip"],
            &flat2(quat_z(170.0), quat_z(170.0)),
            None,
        );
    });

    engine.frame_set(12).unwrap();
    let at12 = observe(&mut engine, "Rig");
    let q30 = quat_z(30.0);
    assert!(
        at12.has_cq,
        "own action Combine must emit bone:tip (got laid={}, bone channels={})",
        at12.has_lq,
        at12.bone_channel_count
    );
    assert!(approx_slice(at12.cq, q30, 2e-3), "frame 12 cq={:?}", at12.cq);
    assert_eq!(at12.share, 1.0);
    assert!(!at12.has_lq, "baku.made and fall must not emit laid at 12");

    engine.frame_set_subframe(12, 0.5).unwrap();
    let at125 = observe(&mut engine, "Rig");
    let q90 = quat_z(90.0);
    assert!(approx_slice(at125.cq, q90, 2e-3), "frame 12.5 cq={:?}", at125.cq);
    assert!(!at125.has_lq, "fractional frame stays on own action only");

    engine.frame_set(47).unwrap();
    let at47 = observe(&mut engine, "Rig");
    let q150 = quat_z(150.0);
    assert!(approx_slice(at47.cq, q150, 2e-3), "frame 47 cq={:?}", at47.cq);
    assert!(
        !at47.has_lq && (at47.lq == [0.0, 0.0, 0.0, 1.0]),
        "frame 47 untouched by Replace from 48; lq={:?} has={}",
        at47.lq,
        at47.has_lq
    );

    engine.frame_set(48).unwrap();
    let at48 = observe(&mut engine, "Rig");
    let q120 = quat_z(120.0);
    assert!(at48.has_lq, "Replace strip must emit bone_laid:tip at 48");
    assert!(approx_slice(at48.lq, q120, 2e-3), "frame 48 lq={:?}", at48.lq);
    assert!(
        approx_slice(at48.cq, q150, 2e-3),
        "own Combine remains on top at 48: {:?}",
        at48.cq
    );

    engine.frame_set(60).unwrap();
    let at60 = observe(&mut engine, "Rig");
    assert!(approx_slice(at60.lq, q120, 2e-3), "frame 60 lq={:?}", at60.lq);
}

#[test]
fn c2_actor_bones_out_matrix_parent_bone_and_farm_capture() {
    extensions();
    let mut engine = NativeEngine::new().unwrap();
    engine.create_object("Rig", None).unwrap();
    engine.create_object("Bare", None).unwrap();
    cube_mesh_object(&mut engine, "Cup");
    engine.flush_deferred().unwrap();

    with_engine_scene(&mut engine, |scene| {
        let rig = find_object(scene, "Rig");
        let bare = find_object(scene, "Bare");
        put_armature(scene, rig, &two_bones());
        put_armature(scene, bare, &two_bones());
        let q = quat_z(90.0);
        let quats = flat2(q, q);
        let locs = [0.0f32, 0.0, 0.0, 0.0, 0.0, 1.0];
        key_bones(scene, rig, "", 0, &[0.0, 10.0], &["tip"], &quats, Some(&locs));
        key_bones(scene, bare, "", 0, &[0.0, 10.0], &["tip"], &quats, Some(&locs));
    });
    bind(&mut engine, "Rig", EVAL_FLAGGED);
    engine.flush_deferred().unwrap();

    with_engine_scene(&mut engine, |scene| {
        let rig = find_object(scene, "Rig");
        let cup = find_object(scene, "Cup");
        let tip = c("tip");
        ok(unsafe { ba_object_parent_bone(scene, cup, rig, tip.as_ptr()) });
    });
    engine.frame_set(10).unwrap();
    engine.flush_deferred().unwrap();

    let rig_obs = observe(&mut engine, "Rig");
    assert!(approx_slice(rig_obs.loc, [0.0, 0.0, 1.0], 3e-3));
    let expected = actor_tip_matrix(quat_z(90.0), [0.0, 0.0, 1.0]);
    with_engine_scene(&mut engine, |scene| {
        let rig = find_object(scene, "Rig");
        let bare = find_object(scene, "Bare");
        let cup = find_object(scene, "Cup");
        assert_eq!(bone_names(scene, rig), ["root", "tip"]);
        let bare_tip = bone_matrix(scene, bare, "tip", 10.0);
        let actor_tip = bone_matrix(scene, rig, "tip", 10.0);
        assert!(
            approx_slice(actor_tip, expected, 3e-3),
            "actor pose {actor_tip:?} expected {expected:?}"
        );
        assert!(
            !approx_slice(actor_tip, bare_tip, 3e-3),
            "actor pose must replace the bare armature pose ({actor_tip:?} vs {bare_tip:?})"
        );
        let center = object_center(scene, cup);
        let expected_head = [expected[3], expected[7], expected[11]];
        assert!(
            approx_slice(center, expected_head, 3e-3),
            "cube on tip center {center:?} expected {expected_head:?}"
        );
    });

    // Save and reopen the .blend: armature, parent_bone and actor pose survive.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c2_rig.blend");
    let c_path = c(path.to_str().unwrap());
    with_engine_scene(&mut engine, |scene| {
        ok(unsafe { ba_scene_save_blend(scene, c_path.as_ptr()) });
    });
    let mut opened = NativeEngine::open(&path).unwrap();
    opened.flush_deferred().unwrap();
    let rig_h = opened.find(Kind::Object, "Rig").unwrap();
    let cup_h = opened.find(Kind::Object, "Cup").unwrap();
    let data_h = opened.ptr(rig_h, "data").unwrap().unwrap();
    assert_eq!(opened.kind(data_h).unwrap(), Kind::Armature);
    let cup_value = opened.value(cup_h).unwrap();
    assert_eq!(cup_value.int("partype") & 15, 7);
    assert_eq!(cup_value.string("parsubstr"), "tip");
    assert!(frame_data::binding(opened.value(rig_h).unwrap()).is_some());
    opened.frame_set(10).unwrap();
    opened.flush_deferred().unwrap();
    with_engine_scene(&mut opened, |scene| {
        let rig_open = find_object(scene, "Rig");
        let cup_open = find_object(scene, "Cup");
        assert_eq!(bone_names(scene, rig_open), ["root", "tip"]);
        let actor_tip = bone_matrix(scene, rig_open, "tip", 10.0);
        assert!(
            approx_slice(actor_tip, expected, 3e-3),
            "reopened actor pose {actor_tip:?} expected {expected:?}"
        );
        let center = object_center(scene, cup_open);
        let expected_head = [expected[3], expected[7], expected[11]];
        assert!(
            approx_slice(center, expected_head, 3e-3),
            "reopened cube center {center:?} expected {expected_head:?}"
        );
    });

    // Farm capture: stale binding at frame 0 produces a payload; applying it
    // removes ba_actor but keeps the actor bones (ba_actor_bones).
    let payload = ba_ffi::capture_frame_eval(&engine, "Rig", 0)
        .unwrap()
        .expect("frame 0 is stale relative to applied frame 10");
    ba_ffi::apply_captured_eval(&mut engine, "Rig", Some(&payload)).unwrap();
    engine.flush_deferred().unwrap();
    let rig_after = engine.find(Kind::Object, "Rig").unwrap();
    let value_after = engine.value(rig_after).unwrap();
    assert!(
        frame_data::binding(value_after).is_none(),
        "apply_captured_eval removes ba_actor"
    );
    assert!(
        frame_data::actor_bones(value_after).is_some(),
        "apply_captured_eval keeps ba_actor_bones"
    );
    let captured_expected = actor_tip_matrix(quat_z(90.0), [0.0, 0.0, 0.0]);
    with_engine_scene(&mut engine, |scene| {
        let rig = find_object(scene, "Rig");
        let cup = find_object(scene, "Cup");
        let captured_tip = bone_matrix(scene, rig, "tip", 0.0);
        assert!(
            approx_slice(captured_tip, captured_expected, 3e-3),
            "captured pose {captured_tip:?} expected {captured_expected:?}"
        );
        let center = object_center(scene, cup);
        let expected_head = [
            captured_expected[3],
            captured_expected[7],
            captured_expected[11],
        ];
        assert!(
            approx_slice(center, expected_head, 3e-3),
            "captured cube center {center:?} expected {expected_head:?}"
        );
    });
}

#[test]
fn c3_placed_world_matrix_follows_move_keys_parent_and_stationary_cache() {
    extensions();
    let mut engine = NativeEngine::new().unwrap();
    engine.create_object("Mover", None).unwrap();
    engine.flush_deferred().unwrap();
    with_engine_scene(&mut engine, |scene| {
        let mover = find_object(scene, "Mover");
        put_armature(scene, mover, &two_bones());
    });
    bind(&mut engine, "Mover", EVAL_FLAGGED);
    engine.flush_deferred().unwrap();

    let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let initial = observe(&mut engine, "Mover");
    assert_eq!(initial.placed, 1.0, "PLACED must set BA_INPUTS_PLACED");
    assert_eq!(initial.world, identity);

    // Stationary actor stays cached: no evaluator call, no vertex change.
    let c0 = initial.run;
    engine.flush_deferred().unwrap();
    let same = observe(&mut engine, "Mover");
    assert_eq!(same.run, c0, "stationary flush must not re-evaluate");
    assert_eq!(same.world, identity);

    // Moving after binding delivers the exact object->world row-major 3x4.
    let moved_world = [1.0, 0.0, 0.0, 1.5, 0.0, 1.0, 0.0, -2.0, 0.0, 0.0, 1.0, 3.0];
    with_engine_scene(&mut engine, |scene| {
        let mover = find_object(scene, "Mover");
        ok(ba_scene_pose(scene, mover, 0, 0, 1.5, -2.0, 3.0));
    });
    engine.flush_deferred().unwrap();
    let moved = observe(&mut engine, "Mover");
    assert_eq!(moved.world, moved_world);
    assert!(moved.run > c0, "moving must re-evaluate");
    let c1 = moved.run;
    engine.flush_deferred().unwrap();
    assert_eq!(observe(&mut engine, "Mover").run, c1);

    // Keying the actor: exact matrix at keyed frames and re-eval on seek.
    with_engine_scene(&mut engine, |scene| {
        let mover = find_object(scene, "Mover");
        ok(ba_scene_pose(scene, mover, 0, 0, 0.0, 0.0, 0.0));
        ok(ba_scene_pose(scene, mover, 3, 10, 2.0, 4.0, -1.0));
        ok(ba_scene_pose(scene, mover, 3, 20, 4.0, 8.0, -2.0));
    });
    engine.frame_set(10).unwrap();
    let keyed10 = observe(&mut engine, "Mover");
    let keyed10_world = [1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 4.0, 0.0, 0.0, 1.0, -1.0];
    assert_eq!(keyed10.world, keyed10_world);
    assert!(keyed10.run > c1, "keyed frame must re-evaluate");
    engine.frame_set(20).unwrap();
    let keyed20 = observe(&mut engine, "Mover");
    let keyed20_world = [1.0, 0.0, 0.0, 4.0, 0.0, 1.0, 0.0, 8.0, 0.0, 0.0, 1.0, -2.0];
    assert_eq!(keyed20.world, keyed20_world);

    // Parented actor follows a moved parent object and re-evaluates.
    let mut parented = NativeEngine::new().unwrap();
    parented.create_object("Truck", None).unwrap();
    parented.create_object("Rider", None).unwrap();
    parented.flush_deferred().unwrap();
    with_engine_scene(&mut parented, |scene| {
        let rider = find_object(scene, "Rider");
        put_armature(scene, rider, &two_bones());
    });
    bind(&mut parented, "Rider", EVAL_FLAGGED);
    parented.flush_deferred().unwrap();
    with_engine_scene(&mut parented, |scene| {
        let rider = find_object(scene, "Rider");
        let truck = find_object(scene, "Truck");
        ok(ba_scene_parent(scene, rider, truck));
        ok(ba_scene_pose(scene, truck, 0, 0, 0.5, 1.0, -0.25));
        ok(ba_scene_pose(scene, rider, 0, 0, 1.0, 2.0, 3.0));
    });
    parented.flush_deferred().unwrap();
    let before_move = observe(&mut parented, "Rider");
    let parent_world = [1.0, 0.0, 0.0, 1.5, 0.0, 1.0, 0.0, 3.0, 0.0, 0.0, 1.0, 2.75];
    assert_eq!(before_move.world, parent_world);
    let cr = before_move.run;
    with_engine_scene(&mut parented, |scene| {
        let truck = find_object(scene, "Truck");
        ok(ba_scene_pose(scene, truck, 0, 0, 1.5, 2.0, 0.75));
    });
    parented.flush_deferred().unwrap();
    let after_move = observe(&mut parented, "Rider");
    let parent_moved_world =
        [1.0, 0.0, 0.0, 2.5, 0.0, 1.0, 0.0, 4.0, 0.0, 0.0, 1.0, 3.75];
    assert_eq!(after_move.world, parent_moved_world);
    assert!(after_move.run > cr, "parent move must re-evaluate the child actor");
}

#[test]
fn c4_actor_on_actor_bone_follows_and_dependency_cycle_names_both() {
    extensions();
    let mut engine = NativeEngine::new().unwrap();
    // Document order deliberately puts B before A.
    engine.create_object("ActorB", None).unwrap();
    engine.create_object("ActorA", None).unwrap();
    engine.flush_deferred().unwrap();
    with_engine_scene(&mut engine, |scene| {
        let b = find_object(scene, "ActorB");
        let a = find_object(scene, "ActorA");
        put_armature(scene, b, &two_bones());
        put_armature(scene, a, &two_bones());
    });
    bind(&mut engine, "ActorB", EVAL_FLAGGED);
    bind(&mut engine, "ActorA", EVAL_FLAGGED);
    engine.flush_deferred().unwrap();

    with_engine_scene(&mut engine, |scene| {
        let b = find_object(scene, "ActorB");
        let a = find_object(scene, "ActorA");
        let tip = c("tip");
        ok(unsafe { ba_object_parent_bone(scene, b, a, tip.as_ptr()) });
        ok(ba_scene_pose(scene, a, 0, 0, 2.0, 0.0, 0.0));
    });
    engine.flush_deferred().unwrap();

    // B is parented to A's tip bone; A's actor tip is at (0.25, 0, 1) local.
    let b_obs = observe(&mut engine, "ActorB");
    let a_obs = observe(&mut engine, "ActorA");
    let expected_a_world = [1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    assert_eq!(a_obs.world, expected_a_world);
    let expected_parent = [2.25, 0.0, 1.0];
    assert!(
        approx_slice(
            [b_obs.world[3], b_obs.world[7], b_obs.world[11]],
            expected_parent,
            3e-3
        ),
        "actor B world should follow actor A tip; world={:?}",
        b_obs.world
    );

    // Ring: A also parented to B's tip bone makes the actor dependency cycle
    // A -> B -> A, rejected with an error naming both actors.
    with_engine_scene(&mut engine, |scene| {
        let a = find_object(scene, "ActorA");
        let b = find_object(scene, "ActorB");
        let tip = c("tip");
        let status = unsafe { ba_object_parent_bone(scene, a, b, tip.as_ptr()) };
        assert_eq!(status, BaStatus::InvalidArgument);
        let message = last_error_string();
        assert!(
            message.contains("ActorA") && message.contains("ActorB"),
            "cycle error must name both actors: {message}"
        );
        assert!(
            message.contains("cycle"),
            "cycle error should mention cycle: {message}"
        );
    });
}
