//! Adversarial model-based tests for bound extension actors as scene objects:
//! look preservation, linked overrides, part deletion/re-emit, visibility/hide
//! undo, and multi-actor isolation. All assertions drive the real ba-ffi C ABI
//! against an engine-backed scene and real native eval-v3 extension output.

use ba_core::dom::{Kind, NativeEngine};
use ba_data_abi::ext::native_v2::{host_target_triple, target_lib_filenames};
use ba_ffi::*;
use std::ffi::{CString, c_char};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const PROBE_EVAL: *const c_char = c"baku.tear.probe.eval".as_ptr();
const PROBE_SLOT: &str = "baku.tear.probe.v1";
const PROBE_MAGIC: u32 = 0x3145_4250;

const PROBE_TOML: &str = r#"[extension]
schema = "baku.extension/2"
id = "baku.tear.probe"
version = "1.0.0"
name = "Tear actor probe"
summary = "Animated mesh and strands with frame-varying attributes"
license = "Apache-2.0"

[native]
abi_version = 3
library = "baku_tear_probe"
"#;

const PROBE_PKG: &str = r#"Package {
    name: "baku_tear_probe"
    version: "1.0.0"
    toolchain: "0.0.28"
    ffi: Ffi { symbols: ["@indirect", "ba_ext_*", "bprobe_*"] }
}
"#;

const PROBE_BLOOD: &str = r#"namespace baku_tear_probe

// Pure-Blood native extension probe for ba-ext ABI v3 (ba_ext_init_blood).

pub const OK: i32 = 0i32
pub const ERR_INVALID_ARG: i32 = 1i32
pub const ERR_INVALID_HANDLE: i32 = 2i32
pub const ERR_VALIDATION: i32 = 7i32

pub const PROBE_MAGIC: u32 = 0x31454250u32
pub const MAGIC_EVAL_V2: u32 = 0x32564542u32
pub const MAGIC_INPUTS_V1: u32 = 0x31494342u32
pub const EVAL_VERSION: u16 = 3u16

pub const MESH_TOPOLOGY: u32 = 1u32
pub const MESH_HIDDEN: u32 = 64u32
pub const CURVES_TOPOLOGY: u32 = 1u32

pub const DOMAIN_POINT: u8 = 0u8
pub const DOMAIN_CORNER: u8 = 1u8
pub const DOMAIN_STRAND: u8 = 3u8

pub const CHANNEL_FLOAT: u32 = 0u32
pub const CHANNEL_INT: u32 = 3u32

pub extern service HostRaw {
    @indirect fn lookup(fp: u64, name: [u8]) -> u64;
    @indirect fn reg_meta(fp: u64, reg_ctx: u64, ext_id: [u8], version: [u8], name: [u8], summary: [u8], ext_ctx: u64) -> i32;
    @indirect fn reg_shutdown(fp: u64, reg_ctx: u64, shutdown: u64) -> i32;
    @indirect fn reg_slot(fp: u64, reg_ctx: u64, slot_id: [u8], magic: u32, version: u32, byte_size: u32, default_bytes: u64, validate: u64, blend: u64) -> i32;
    @indirect fn reg_eval(fp: u64, reg_ctx: u64, eval_id: [u8], slot_id: [u8], flags: u32, eval: u64) -> i32;
    @indirect fn reg_actor(fp: u64, reg_ctx: u64, eval_id: [u8], flags: u32, setup: u64) -> i32;
    @indirect fn reg_channel(fp: u64, reg_ctx: u64, eval_id: [u8], name: [u8], kind: u32, flags: u32, v0: f32, v1: f32, v2: f32, v3: f32, min: f32, max: f32) -> i32;
    @indirect fn buf_clear(fp: u64, buf: u64) -> i32;
    @indirect fn buf_write(fp: u64, buf: u64, data: [u8]) -> i32;
    @indirect fn scene_materials(fp: u64, scene: u64, mut ids: [u32], mut n: u64) -> i32;
    @indirect fn material_name(fp: u64, scene: u64, id: u32, mut text: [u8], mut len: u64) -> i32;
    @indirect fn scene_pbr(fp: u64, scene: u64, name: std.ffi.CStr, @ptr pbr: [ProbePbr], mut id: u32) -> i32;
}

pub extern service SelfSyms {
    @c_symbol("bprobe_shutdown")
    fn shutdown_sym() -> std.ffi.CFn<fn(u64)>;
    @c_symbol("bprobe_slot_default")
    fn slot_default_sym() -> std.ffi.CFn<fn(u64, u64) -> i32>;
    @c_symbol("bprobe_slot_validate")
    fn slot_validate_sym() -> std.ffi.CFn<fn(u64, [u8]) -> i32>;
    @c_symbol("bprobe_eval")
    fn eval_sym() -> std.ffi.CFn<fn(u64, [u8], f32, [u8], u64) -> i32>;
    @c_symbol("bprobe_actor_setup")
    fn actor_setup_sym() -> std.ffi.CFn<fn(u64, u64, u64, [u8]) -> i32>;
}

@derive(Copy)
pub struct Addrs {
    pub buf_clear: u64
    pub buf_write: u64
}

@derive(Copy)
pub struct HostFns {
    pub scene_materials: u64
    pub material_name: u64
    pub scene_pbr: u64
}

@repr(C)
pub struct ProbePbr {
    pub base_color: [f32; 3]
    pub metallic: f32
    pub roughness: f32
    pub ior: f32
    pub specular: f32
    pub coat: f32
    pub coat_roughness: f32
    pub transmission: f32
    pub sss: f32
    pub aniso: f32
    pub emission: [f32; 3]
    pub emission_strength: f32
    pub volume_absorption_color: [f32; 3]
    pub volume_absorption_density: f32
    pub volume_scatter_color: [f32; 3]
    pub volume_scatter_density: f32
    pub volume_anisotropy: f32
    pub thin_wall: u32
    pub bump: f32
    pub noise_scale: f32
}

pub struct ProbeBox {
    pub addrs: Addrs
    pub host: HostFns
}

@derive(Copy)
pub struct State {
    pub magic: u32
    pub mode: u32
    pub strands: u32
    pub keys: u32
}

priv fn lookup_addr(host_lookup: u64, name: str) -> u64 needs { HostRaw, std.Unsafe } {
    let nb = std.bytes.of_str(name)
    HostRaw.lookup(host_lookup, nb.view_of())
}

priv fn box_addrs(ctx: u64) -> Option<Addrs> {
    loop (tries: u64 = 0u64) {
        let got = std.hot.try_with_box<ProbeBox, Addrs>(ctx, |b| -> Addrs { b.addrs })
        if got is .Some(a) {
            return .Some(a)
        }
        if tries >= 10000000u64 {
            return .None
        }
        continue(tries + 1u64)
    }
}

priv fn box_host(ctx: u64) -> Option<HostFns> {
    loop (tries: u64 = 0u64) {
        let got = std.hot.try_with_box<ProbeBox, HostFns>(ctx, |b| -> HostFns { b.host })
        if got is .Some(h) {
            return .Some(h)
        }
        if tries >= 10000000u64 {
            return .None
        }
        continue(tries + 1u64)
    }
}

priv fn push_f32(mut v: Vec<u8>, x: f32) {
    v.push_u32_le(std.f32.to_bits(x))
}

priv fn push_str_pad(mut v: Vec<u8>, s: str) {
    v.push_u32_le(s.len().to_u32())
    v.push_str(s)
    while (v.len() % 4u64) != 0u64 {
        v.push_byte(0u8)
    }
}

priv fn append_record(mut out: Vec<u8>, body: Vec<u8>) {
    out.push_u32_le((4u64 + body.len()).to_u32())
    out.push_bytes(body.view_of())
}

@overflow(wrap)
priv fn fnv1a64(s: str) -> u64 {
    let h = 0xcbf29ce484222325u64
    let bytes = std.bytes.of_str(s)
    for b in bytes {
        h = (h ^ b.to_u64()) * 0x100000001b3u64
    }
    h
}

priv fn parse_slot(p: [u8]) -> Option<State> {
    if p.len() != 16u64 {
        return .None
    }
    let magic = std.bytes.load_u32_le(p, 0u64)
    let mode = std.bytes.load_u32_le(p, 4u64)
    let strands = std.bytes.load_u32_le(p, 8u64)
    let keys = std.bytes.load_u32_le(p, 12u64)
    if magic != PROBE_MAGIC || mode > 1u32 {
        return .None
    }
    if keys < 2u32 || keys > 8u32 || strands > 32u32 {
        return .None
    }
    if mode == 0u32 && strands < 1u32 {
        return .None
    }
    .Some(State { magic: magic, mode: mode, strands: strands, keys: keys })
}

priv fn out_clear_write(addrs: Addrs, out: u64, data: [u8]) -> i32 needs { HostRaw, std.Unsafe } {
    let st = HostRaw.buf_clear(addrs.buf_clear, out)
    if st != OK {
        return st
    }
    HostRaw.buf_write(addrs.buf_write, out, data)
}

priv fn init_impl(abi_version: u32, assets_dir: [u8], host_lookup: u64, reg_ctx: u64) -> i32 needs { HostRaw, SelfSyms, std.Unsafe } {
    let _ = assets_dir
    if abi_version != 3u32 {
        return ERR_INVALID_ARG
    }
    let f_meta = lookup_addr(host_lookup, "ba_ext_reg_meta")
    let f_shutdown = lookup_addr(host_lookup, "ba_ext_reg_shutdown")
    let f_slot = lookup_addr(host_lookup, "ba_ext_reg_slot")
    let f_eval = lookup_addr(host_lookup, "ba_ext_reg_eval")
    let f_actor = lookup_addr(host_lookup, "ba_ext_reg_actor")
    let f_channel = lookup_addr(host_lookup, "ba_ext_reg_channel")
    let a = Addrs {
        buf_clear: lookup_addr(host_lookup, "ba_ext_buf_clear")
        buf_write: lookup_addr(host_lookup, "ba_ext_buf_write")
    }
    let hf = HostFns {
        scene_materials: lookup_addr(host_lookup, "scene_materials")
        material_name: lookup_addr(host_lookup, "material_name")
        scene_pbr: lookup_addr(host_lookup, "scene_pbr")
    }
    if f_meta == 0u64 || f_shutdown == 0u64 || f_slot == 0u64 || f_eval == 0u64 || f_actor == 0u64 || f_channel == 0u64 {
        return ERR_INVALID_ARG
    }
    if a.buf_clear == 0u64 || a.buf_write == 0u64 {
        return ERR_INVALID_ARG
    }
    if hf.scene_materials == 0u64 || hf.material_name == 0u64 || hf.scene_pbr == 0u64 {
        return ERR_INVALID_ARG
    }
    let h = match move std.hot.try_box_new_shared<ProbeBox>(ProbeBox { addrs: a, host: hf }) {
        .Ok(v) => v,
        .Err(_) => return ERR_INVALID_HANDLE
    }
    if h == 0u64 {
        return ERR_INVALID_HANDLE
    }
    let st = HostRaw.reg_meta(f_meta, reg_ctx, "baku.tear.probe", "1.0.0", "Tear actor probe", "Animated mesh and strands with frame-varying attributes", h)
    if st != OK { return st }
    let st = HostRaw.reg_shutdown(f_shutdown, reg_ctx, SelfSyms.shutdown_sym().raw())
    if st != OK { return st }
    let st = HostRaw.reg_slot(f_slot, reg_ctx, "baku.tear.probe.v1", PROBE_MAGIC, 1u32, 16u32, SelfSyms.slot_default_sym().raw(), SelfSyms.slot_validate_sym().raw(), 0u64)
    if st != OK { return st }
    let st = HostRaw.reg_eval(f_eval, reg_ctx, "baku.tear.probe.eval", "baku.tear.probe.v1", 1u32, SelfSyms.eval_sym().raw())
    if st != OK { return st }
    let st = HostRaw.reg_actor(f_actor, reg_ctx, "baku.tear.probe.eval", 0u32, SelfSyms.actor_setup_sym().raw())
    if st != OK { return st }
    let st = HostRaw.reg_channel(f_channel, reg_ctx, "baku.tear.probe.eval", "shift", CHANNEL_FLOAT, 0u32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -20.0f32, 20.0f32)
    if st != OK { return st }
    let st = HostRaw.reg_channel(f_channel, reg_ctx, "baku.tear.probe.eval", "bend", CHANNEL_FLOAT, 0u32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, -20.0f32, 20.0f32)
    if st != OK { return st }
    let st = HostRaw.reg_channel(f_channel, reg_ctx, "baku.tear.probe.eval", "omit", CHANNEL_INT, 0u32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
    if st != OK { return st }
    let st = HostRaw.reg_channel(f_channel, reg_ctx, "baku.tear.probe.eval", "hide_shell", CHANNEL_INT, 0u32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
    if st != OK { return st }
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

@export("bprobe_shutdown")
pub fn bprobe_shutdown(ctx: u64) {
    match move std.hot.try_box_into_inner<ProbeBox>(ctx) {
        .Some(_b) => ()
        .None => ()
    }
}

priv fn slot_default_impl(ctx: u64, out: u64) -> i32 needs { HostRaw, std.Unsafe } {
    let a = box_addrs(ctx) ?? return ERR_INVALID_HANDLE
    let payload = Vec.new<u8>()
    payload.push_u32_le(PROBE_MAGIC)
    payload.push_u32_le(0u32)
    payload.push_u32_le(4u32)
    payload.push_u32_le(3u32)
    return out_clear_write(a, out, payload.view_of())
}

@export("bprobe_slot_default")
pub fn bprobe_slot_default(ctx: u64, out: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw } {
            slot_default_impl(ctx, out)
        }
    }
}

priv fn slot_validate_impl(bytes: [u8]) -> i32 {
    match parse_slot(bytes) {
        .Some(_s) => OK,
        .None => ERR_VALIDATION
    }
}

@export("bprobe_slot_validate")
pub fn bprobe_slot_validate(ctx: u64, bytes: [u8]) -> i32 {
    let _ = ctx
    slot_validate_impl(bytes)
}

priv fn find_material(ctx: u64, scene: u64, name: str) -> Option<u32> needs { HostRaw, std.Unsafe } {
    let h = box_host(ctx) ?? return .None
    let ids = Vec.filled<u32>(128u64, 0u32)
    let n = 0u64
    let st = HostRaw.scene_materials(h.scene_materials, scene, mut ids.view_of_mut(), mut n)
    if st != OK {
        return .None
    }
    let nb = std.bytes.of_str(name)
    let limit = if n > 128u64 { 128u64 } else { n }
    for i in 0..limit {
        let text = Vec.filled<u8>(128u64, 0u8)
        let len = 0u64
        let got = HostRaw.material_name(h.material_name, scene, ids[i], mut text.view_of_mut(), mut len)
        if got == OK && len == name.len() {
            let same = true
            for j in 0..len {
                if text[j] != nb[j] {
                    same = false
                }
            }
            if same {
                return .Some(ids[i])
            }
        }
    }
    .None
}

priv fn make_material(ctx: u64, scene: u64, name: str, cname: std.ffi.CStr, r: f32, g: f32, b: f32) -> i32 needs { HostRaw, std.Unsafe } {
    match find_material(ctx, scene, name) {
        .Some(_id) => { return OK },
        .None => ()
    }
    let h = box_host(ctx) ?? return ERR_INVALID_HANDLE
    let pbr = ProbePbr {
        base_color: [r, g, b]
        metallic: 0.0f32
        roughness: 0.45f32
        ior: 1.45f32
        specular: 0.5f32
        coat: 0.0f32
        coat_roughness: 0.0f32
        transmission: 0.0f32
        sss: 0.0f32
        aniso: 0.0f32
        emission: [0.0f32, 0.0f32, 0.0f32]
        emission_strength: 0.0f32
        volume_absorption_color: [0.0f32, 0.0f32, 0.0f32]
        volume_absorption_density: 0.0f32
        volume_scatter_color: [0.0f32, 0.0f32, 0.0f32]
        volume_scatter_density: 0.0f32
        volume_anisotropy: 0.0f32
        thin_wall: 0u32
        bump: 0.0f32
        noise_scale: 0.0f32
    }
    let specs: [ProbePbr; 1] = [pbr]
    let mat = 0u32
    HostRaw.scene_pbr(h.scene_pbr, scene, cname, specs, mut mat)
}

priv fn setup_impl(ctx: u64, scene: u64, entity: u64, slot: [u8]) -> i32 needs { HostRaw, std.Unsafe } {
    let _ = entity
    match parse_slot(slot) {
        .Some(_s) => ()
        .None => return ERR_VALIDATION
    }
    let st = make_material(ctx, scene, "Probe.Skin", c"Probe.Skin", 0.55f32, 0.42f32, 0.30f32)
    if st != OK {
        return st
    }
    make_material(ctx, scene, "Probe.Hair", c"Probe.Hair", 0.28f32, 0.32f32, 0.48f32)
}

@export("bprobe_actor_setup")
pub fn bprobe_actor_setup(ctx: u64, scene: u64, entity: u64, slot: [u8]) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw } {
            setup_impl(ctx, scene, entity, slot)
        }
    }
}

priv fn append_mesh(mut out: Vec<u8>, frame: f32, shift: f32, bend: f32, hide_shell: u32) {
    let body = Vec.new<u8>()
    let flags = if hide_shell != 0u32 { MESH_TOPOLOGY | MESH_HIDDEN } else { MESH_TOPOLOGY }
    body.push_u32_le(flags)
    body.push_u64_le(fnv1a64("probe.shell.v1"))
    body.push_u32_le(9u32)
    body.push_u32_le(8u32)
    body.push_u32_le(24u32)
    body.push_u32_le(0u32)
    body.push_u32_le(2u32)
    body.push_u32_le(1u32)
    body.push_u32_le(0u32)
    body.push_u32_le(0u32)
    body.push_byte(210u8)
    body.push_byte(190u8)
    body.push_byte(170u8)
    body.push_byte(255u8)
    push_f32(mut body, 0.45f32)
    push_f32(mut body, 0.0f32)
    push_str_pad(mut body, "Shell")
    push_str_pad(mut body, "Probe.Skin")
    for iy in 0..3u32 {
        for ix in 0..3u32 {
            let v = iy * 3u32 + ix
            let vf = v.to_f32()
            let ixf = ix.to_f32()
            let iyf = iy.to_f32()
            let x = ixf * 0.5f32 - 0.5f32 + shift + 0.03f32 * frame + 0.05f32 * std.f32.sin(frame * 0.37f32 + vf)
            let y = iyf * 0.5f32 - 0.5f32 + bend
            let z = 0.08f32 * std.f32.sin(frame * 0.5f32 + (ix + iy).to_f32())
            push_f32(mut body, x)
            push_f32(mut body, y)
            push_f32(mut body, z)
        }
    }
    for iy in 0..2u32 {
        for ix in 0..2u32 {
            let a = iy * 3u32 + ix
            let b = a + 1u32
            let d = a + 3u32
            let e = d + 1u32
            body.push_u32_le(a)
            body.push_u32_le(b)
            body.push_u32_le(e)
            body.push_u32_le(a)
            body.push_u32_le(e)
            body.push_u32_le(d)
        }
    }
    push_str_pad(mut body, "frame_w")
    body.push_byte(DOMAIN_POINT)
    body.push_byte(1u8)
    body.push_byte(0u8)
    body.push_byte(0u8)
    for v in 0..9u32 {
        push_f32(mut body, frame + 0.125f32 * v.to_f32() + shift)
    }
    push_str_pad(mut body, "pick")
    body.push_byte(DOMAIN_CORNER)
    body.push_byte(1u8)
    body.push_byte(0u8)
    body.push_byte(0u8)
    for j in 0..24u32 {
        push_f32(mut body, frame * 0.25f32 + (j % 5u32).to_f32() * 0.1f32)
    }
    append_record(mut out, body)
}

priv fn append_curves(mut out: Vec<u8>, s: State, frame: f32, shift: f32, bend: f32) {
    let body = Vec.new<u8>()
    let points = s.strands * s.keys
    let strands = s.strands
    let keys = s.keys
    let label = "probe.fibre.v1.${strands}.${keys}"
    body.push_u32_le(CURVES_TOPOLOGY)
    body.push_u64_le(fnv1a64(label))
    body.push_u32_le(points)
    body.push_u32_le(strands)
    body.push_u32_le(2u32)
    body.push_byte(190u8)
    body.push_byte(170u8)
    body.push_byte(230u8)
    body.push_byte(255u8)
    push_f32(mut body, 0.35f32)
    push_str_pad(mut body, "Fibre")
    push_str_pad(mut body, "Probe.Hair")
    for i in 0..strands {
        let if_ = i.to_f32()
        for k in 0..keys {
            let t = k.to_f32() / (keys - 1u32).to_f32()
            let x = shift * 0.25f32 + 0.15f32 * if_ + 0.02f32 * std.f32.sin(frame * 0.6f32 + 3.0f32 * t + if_)
            let y = bend * 0.25f32 + 0.04f32 * t * std.f32.cos(frame * 0.4f32 + if_)
            let z = 0.1f32 * k.to_f32() + 0.05f32 * std.f32.sin(frame * 0.3f32 + 0.5f32 * if_)
            push_f32(mut body, x)
            push_f32(mut body, y)
            push_f32(mut body, z)
        }
    }
    for i in 0..strands {
        let if_ = i.to_f32()
        for k in 0..keys {
            let t = k.to_f32() / (keys - 1u32).to_f32()
            push_f32(mut body, 0.012f32 * (1.0f32 - 0.5f32 * t))
        }
    }
    body.push_u32_le(0u32)
    for i in 0..strands {
        body.push_u32_le((i + 1u32) * keys)
    }
    push_str_pad(mut body, "frame_t")
    body.push_byte(DOMAIN_POINT)
    body.push_byte(1u8)
    body.push_byte(0u8)
    body.push_byte(0u8)
    for p in 0..points {
        push_f32(mut body, frame * 0.1f32 + 0.01f32 * p.to_f32() + bend)
    }
    push_str_pad(mut body, "curl")
    body.push_byte(DOMAIN_STRAND)
    body.push_byte(1u8)
    body.push_byte(0u8)
    body.push_byte(0u8)
    for i in 0..strands {
        push_f32(mut body, frame * 0.05f32 + 0.5f32 * i.to_f32())
    }
    append_record(mut out, body)
}

priv fn append_metric(mut out: Vec<u8>, omit: u32) {
    let body = Vec.new<u8>()
    push_str_pad(mut body, "parts")
    push_f32(mut body, if omit != 0u32 { 1.0f32 } else { 2.0f32 })
    append_record(mut out, body)
}

priv fn eval_impl(ctx: u64, slot: [u8], frame: f32, inputs: [u8], out: u64) -> i32 needs { HostRaw, std.Unsafe } {
    let a = box_addrs(ctx) ?? return ERR_INVALID_HANDLE
    let s = match parse_slot(slot) {
        .Some(v) => v
        .None => return ERR_VALIDATION
    }
    if !std.f32.is_finite(frame) {
        return ERR_INVALID_ARG
    }
    let shift = 0.0f32
    let bend = 0.0f32
    let omit = 0u32
    let hide_shell = 0u32
    if inputs.len() >= 24u64 && std.bytes.load_u32_le(inputs, 0u64) == MAGIC_INPUTS_V1 {
        let channels = std.bytes.load_u32_le(inputs, 16u64)
        if channels >= 4u32 && channels.to_u64() <= (inputs.len() - 24u64) / 40u64 {
            shift = std.f32.from_bits(std.bytes.load_u32_le(inputs, 40u64))
            bend = std.f32.from_bits(std.bytes.load_u32_le(inputs, 80u64))
            omit = std.bytes.load_u32_le(inputs, 136u64)
            hide_shell = std.bytes.load_u32_le(inputs, 176u64)
        }
    }
    let payload = Vec.new<u8>()
    payload.push_u32_le(MAGIC_EVAL_V2)
    payload.push_u16_le(EVAL_VERSION)
    payload.push_u16_le(0u16)
    payload.push_u64_le(0u64)
    let mesh_count: u32 = if s.mode == 0u32 { 1u32 } else { 0u32 }
    let curves_count: u32 = if s.mode == 0u32 && omit == 0u32 { 1u32 } else { 0u32 }
    let metric_count: u32 = if s.mode == 0u32 { 1u32 } else { 0u32 }
    payload.push_u32_le(mesh_count)
    payload.push_u32_le(curves_count)
    payload.push_u32_le(0u32)
    payload.push_u32_le(metric_count)
    payload.push_u32_le(0u32)
    payload.push_u32_le(0u32)
    if s.mode == 0u32 {
        append_mesh(mut payload, frame, shift, bend, hide_shell)
        if omit == 0u32 {
            append_curves(mut payload, s, frame, shift, bend)
        }
        append_metric(mut payload, omit)
    }
    return out_clear_write(a, out, payload.view_of())
}

@export("bprobe_eval")
pub fn bprobe_eval(ctx: u64, slot: [u8], frame: f32, inputs: [u8], out: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw } {
            eval_impl(ctx, slot, frame, inputs, out)
        }
    }
}
"#;

fn ok(status: BaStatus) {
    assert_eq!(status, BaStatus::Ok, "{}", last_error_string());
}

fn c(text: &str) -> CString {
    CString::new(text).unwrap()
}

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
        .find(|line| line.trim_start().starts_with("blood "))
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

fn find_blood_0026() -> Option<PathBuf> {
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

fn probe_extension() -> &'static Path {
    static DIR: OnceLock<tempfile::TempDir> = OnceLock::new();
    DIR.get_or_init(|| {
        let blood = find_blood_0026().expect(
            "pure-Blood extension probe requires blood >= 0.0.28 (set BLOOD_BIN or put blood on PATH)",
        );
        let dir = tempfile::tempdir().unwrap();
        let package = dir.path().join("baku_tear_probe");
        std::fs::create_dir_all(package.join("src")).unwrap();
        std::fs::write(package.join("extension.toml"), PROBE_TOML).unwrap();
        std::fs::write(package.join("package.blood"), PROBE_PKG).unwrap();
        std::fs::write(
            package.join("src").join("baku_tear_probe.blood"),
            PROBE_BLOOD,
        )
        .unwrap();
        let target = host_target_triple();
        let filename = target_lib_filenames("baku_tear_probe", &target)
            .into_iter()
            .next()
            .expect("host target library filename");
        let library = package.join("lib").join(&target).join(filename);
        std::fs::create_dir_all(library.parent().unwrap()).unwrap();
        let cache = dir.path().join("blood-cache");
        std::fs::create_dir_all(&cache).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&cache, std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        let mut command = Command::new(&blood);
        command
            .args([
                "--no-color",
                "build",
                "baku_tear_probe",
                "--release",
                "--emit",
                "cdylib",
                "-o",
            ])
            .arg(&library)
            .current_dir(&package)
            .env("BLOOD_TOOLCHAIN", "local");
        if std::env::var_os("BLOOD_CACHE_DIR").is_none() {
            command.env("BLOOD_CACHE_DIR", &cache);
        }
        let output = command.output().expect("spawn blood build");
        assert!(
            output.status.success(),
            "probe extension build failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let package_c = c(package.to_str().unwrap());
        let mut id = [0u8; 64];
        let mut len = 0;
        ok(unsafe { ba_ext_load(package_c.as_ptr(), id.as_mut_ptr(), id.len(), &mut len) });
        assert_eq!(&id[..len], b"baku.tear.probe");
        dir
    })
    .path()
}

fn on<T>(engine: &mut NativeEngine, f: impl FnOnce(u64) -> T) -> T {
    with_engine_scene(engine, f).0
}

fn probe_state(mode: u32, strands: u32, keys: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(16);
    for value in [PROBE_MAGIC, mode, strands, keys] {
        bytes.extend(value.to_le_bytes());
    }
    bytes
}

fn bind_probe(engine: &mut NativeEngine, name: &str, mode: u32, strands: u32, keys: u32) {
    probe_extension();
    let state = probe_state(mode, strands, keys);
    let entity = c(name);
    on(engine, |s| {
        ok(unsafe {
            ba_actor_bind(
                s,
                entity.as_ptr(),
                PROBE_EVAL,
                state.as_ptr(),
                state.len(),
                std::ptr::null_mut(),
            )
        });
    });
}

fn update_probe_state(engine: &mut NativeEngine, name: &str, mode: u32, strands: u32, keys: u32) {
    let state = probe_state(mode, strands, keys);
    let (entity, slot) = (c(name), c(PROBE_SLOT));
    on(engine, |s| {
        ok(unsafe {
            ba_ext_state_set(
                s,
                entity.as_ptr(),
                slot.as_ptr(),
                state.as_ptr(),
                state.len(),
            )
        });
        ok(unsafe { ba_actor_update(s, entity.as_ptr()) });
    });
}

fn key_channel(
    engine: &mut NativeEngine,
    actor: &str,
    name: &str,
    kind: u32,
    frames: &[f32],
    values: &[[f32; 4]],
    ids: &[u32],
) {
    let (entity, channel) = (c(actor), c(name));
    on(engine, |s| {
        ok(unsafe {
            ba_actor_channel_keys(
                s,
                entity.as_ptr(),
                channel.as_ptr(),
                kind,
                frames.as_ptr(),
                values.as_flattened().as_ptr(),
                if ids.is_empty() {
                    std::ptr::null()
                } else {
                    ids.as_ptr()
                },
                frames.len(),
                0,
            )
        });
    });
}

fn channel_get(engine: &mut NativeEngine, actor: &str, name: &str, frame: f32) -> BaChannelValue {
    let (entity, channel) = (c(actor), c(name));
    let mut out = BaChannelValue::default();
    on(engine, |s| {
        ok(unsafe { ba_actor_channel_get(s, entity.as_ptr(), channel.as_ptr(), frame, &mut out) });
    });
    out
}

fn create_material(engine: &mut NativeEngine, name: &str) -> u32 {
    let name_c = c(name);
    on(engine, |s| {
        let pbr = BaPbr {
            base_color: [0.72, 0.18, 0.31],
            roughness: 0.62,
            metallic: 0.15,
            ior: 1.5,
            specular: 0.5,
            ..Default::default()
        };
        let mut id = 0;
        ok(unsafe { ba_scene_pbr(s, name_c.as_ptr(), &pbr, &mut id) });
        id
    })
}

fn object_name_of(s: u64, id: u32) -> String {
    let mut buf = [0u8; 128];
    let mut len = 0;
    ok(unsafe { ba_object_name(s, id, buf.as_mut_ptr(), buf.len(), &mut len) });
    String::from_utf8(buf[..len].to_vec()).unwrap()
}

fn part_object_name(engine: &mut NativeEngine, actor: &str, part: &str) -> String {
    let (actor_c, part_c) = (c(actor), c(part));
    on(engine, |s| unsafe {
        let mut id = 0;
        ok(ba_actor_part(s, actor_c.as_ptr(), part_c.as_ptr(), &mut id));
        object_name_of(s, id)
    })
}

fn find_object_id(s: u64, name: &str) -> u32 {
    let name_c = c(name);
    let mut id = 0;
    ok(unsafe { ba_scene_find_object(s, name_c.as_ptr(), &mut id) });
    id
}

fn material_names_on_part(engine: &NativeEngine, object_name: &str) -> Vec<Option<String>> {
    let object = engine.find(Kind::Object, object_name).unwrap(); // object
    let data = engine.ptr(object, "data").unwrap().unwrap();
    engine
        .material_slots(data)
        .unwrap()
        .into_iter()
        .map(|slot| slot.map(|m| engine.value(m).unwrap().id_name().to_owned()))
        .collect()
}

fn assign_material_to_part(engine: &mut NativeEngine, object_name: &str, material: &str) {
    let material_c = c(material);
    on(engine, |s| unsafe {
        let object_id = find_object_id(s, object_name);
        let mut mat_id = 0;
        ok(ba_scene_find_material(s, material_c.as_ptr(), &mut mat_id));
        ok(ba_object_clear_materials(s, object_id));
        ok(ba_object_set_material_slot(s, object_id, 0, mat_id));
    });
}

fn set_color_attribute(engine: &mut NativeEngine, object_name: &str, attr: &str, rgba: &[f32]) {
    assert_eq!(rgba.len() % 4, 0);
    let attr_c = c(attr);
    on(engine, |s| unsafe {
        let object_id = find_object_id(s, object_name);
        ok(ba_mesh_attr_add(s, object_id, attr_c.as_ptr(), 0, 5));
        ok(ba_mesh_attr_set_colors(
            s,
            object_id,
            attr_c.as_ptr(),
            0,
            rgba.as_ptr(),
            rgba.len() / 4,
        ));
    });
}

fn read_color_attribute(engine: &mut NativeEngine, object_name: &str, attr: &str) -> Vec<f32> {
    let attr_c = c(attr);
    on(engine, |s| unsafe {
        let object_id = find_object_id(s, object_name);
        let mut cap = 256usize;
        loop {
            let mut out = vec![0.0f32; cap];
            let mut needed = 0usize;
            let status = ba_mesh_attr_read_colors(
                s,
                object_id,
                attr_c.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                &mut needed,
            );
            if status == BaStatus::BufferTooSmall {
                cap = needed.max(cap * 2);
                continue;
            }
            ok(status);
            out.truncate(needed);
            return out;
        }
    })
}

fn mesh_attribute_names(engine: &NativeEngine, object_name: &str) -> Vec<String> {
    let object = engine.find(Kind::Object, object_name).unwrap();
    let data = engine.ptr(object, "data").unwrap().unwrap();
    engine
        .mesh_attributes(data)
        .unwrap()
        .into_iter()
        .map(|a| a.name)
        .collect()
}

fn mesh_attr_values(engine: &NativeEngine, object_name: &str, attr: &str) -> Vec<f32> {
    let object = engine.find(Kind::Object, object_name).unwrap();
    let data = engine.ptr(object, "data").unwrap().unwrap();
    engine
        .foreach_get_floats(data, &format!("attributes.{attr}"), "value", 1)
        .unwrap()
}

fn curves_attr_values(engine: &NativeEngine, object_name: &str, attr: &str) -> Vec<f32> {
    let object = engine.find(Kind::Object, object_name).unwrap();
    let data = engine.ptr(object, "data").unwrap().unwrap();
    engine.curves_attribute_get_floats(data, attr, 1).unwrap()
}

fn positions(engine: &NativeEngine, object_name: &str) -> Vec<[f32; 3]> {
    let object = engine.find(Kind::Object, object_name).unwrap();
    let data = engine.ptr(object, "data").unwrap().unwrap();
    engine.mesh_geometry(data).unwrap().positions
}

fn curve_points(engine: &NativeEngine, object_name: &str) -> Vec<f32> {
    let object = engine.find(Kind::Object, object_name).unwrap();
    let data = engine.ptr(object, "data").unwrap().unwrap();
    engine
        .curves_attribute_get_floats(data, "position", 3)
        .unwrap()
}

fn set_hidden(engine: &mut NativeEngine, name: &str, hidden: bool) -> BaStatus {
    on(engine, |s| {
        let id = find_object_id(s, name);
        ba_object_set_hidden(s, id, u32::from(hidden))
    })
}

fn object_hidden(engine: &mut NativeEngine, name: &str) -> bool {
    on(engine, |s| unsafe {
        let id = find_object_id(s, name);
        let mut hidden = 0u32;
        ok(ba_object_is_hidden(s, id, &mut hidden));
        hidden != 0
    })
}

fn delete_object_named(engine: &mut NativeEngine, name: &str) -> BaStatus {
    on(engine, |s| {
        let id = find_object_id(s, name);
        ba_object_delete(s, id)
    })
}

fn actor_parts_names(engine: &mut NativeEngine, actor: &str) -> Vec<String> {
    let actor_c = c(actor);
    on(engine, |s| unsafe {
        let mut ids = [0u32; 16];
        let mut n = 0usize;
        ok(ba_actor_parts(
            s,
            actor_c.as_ptr(),
            ids.as_mut_ptr(),
            ids.len(),
            &mut n,
        ));
        ids[..n].iter().map(|&id| object_name_of(s, id)).collect()
    })
}

fn part_lookup_status(engine: &mut NativeEngine, actor: &str, part: &str) -> (BaStatus, String) {
    let (actor_c, part_c) = (c(actor), c(part));
    on(engine, |s| unsafe {
        let mut id = 0;
        let status = ba_actor_part(s, actor_c.as_ptr(), part_c.as_ptr(), &mut id);
        (status, last_error_string())
    })
}

fn set_flags_both(engine: &mut NativeEngine, object_name: &str, hidden: bool) {
    assert_eq!(set_hidden(engine, object_name, hidden), BaStatus::Ok);
}

#[test]
fn foreign_material_survives_animated_attributes_and_blend_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    bind_probe(&mut engine, "Canvas", 0, 3, 2);

    let shell = part_object_name(&mut engine, "Canvas", "Shell");
    let fibre = part_object_name(&mut engine, "Canvas", "Fibre");
    assert_eq!(
        material_names_on_part(&engine, &shell),
        vec![Some("Probe.Skin".into())]
    );
    assert_eq!(
        material_names_on_part(&engine, &fibre),
        vec![Some("Probe.Hair".into())]
    );

    create_material(&mut engine, "UserVelvet");
    assign_material_to_part(&mut engine, &shell, "UserVelvet");
    assign_material_to_part(&mut engine, &fibre, "UserVelvet");
    assert_eq!(
        material_names_on_part(&engine, &shell),
        vec![Some("UserVelvet".into())]
    );
    assert_eq!(
        material_names_on_part(&engine, &fibre),
        vec![Some("UserVelvet".into())]
    );

    key_channel(
        &mut engine,
        "Canvas",
        "shift",
        0,
        &[0.0, 25.0],
        &[[0.0; 4], [3.0, 0.0, 0.0, 0.0]],
        &[],
    );
    key_channel(
        &mut engine,
        "Canvas",
        "bend",
        0,
        &[0.0, 25.0],
        &[[0.0; 4], [-1.0, 0.0, 0.0, 0.0]],
        &[],
    );

    let mut previous_mesh_attr = f32::NAN;
    let mut previous_curve_attr = f32::NAN;
    let mut previous_x = f32::NAN;
    for frame in 0..=11 {
        engine.frame_set(frame).unwrap();
        engine.flush_deferred().unwrap();
        assert_eq!(
            material_names_on_part(&engine, &shell),
            vec![Some("UserVelvet".into())],
            "mesh material clobbered at frame {frame}"
        );
        assert_eq!(
            material_names_on_part(&engine, &fibre),
            vec![Some("UserVelvet".into())],
            "curves material clobbered at frame {frame}"
        );
        let mesh_attr = mesh_attr_values(&engine, &shell, "frame_w");
        let curve_attr = curves_attr_values(&engine, &fibre, "frame_t");
        assert!(
            mesh_attr.iter().all(|v| v.is_finite()),
            "mesh attrs must be finite at frame {frame}"
        );
        assert!(
            curve_attr.iter().all(|v| v.is_finite()),
            "curve attrs must be finite at frame {frame}"
        );
        if frame > 0 {
            assert!(
                (mesh_attr[0] - previous_mesh_attr).abs() > 0.5,
                "mesh attr did not animate at frame {frame}: {mesh_attr:?}"
            );
            assert!(
                (curve_attr[0] - previous_curve_attr).abs() > 0.05,
                "curve attr did not animate at frame {frame}: {curve_attr:?}"
            );
        }
        let x = positions(&engine, &shell)[0][0];
        if frame > 0 {
            assert!(
                x > previous_x + 0.05,
                "mesh geometry did not advance at frame {frame}"
            );
        }
        previous_mesh_attr = mesh_attr[0];
        previous_curve_attr = curve_attr[0];
        previous_x = x;
    }

    // Re-emit with a different strand layout: the curves data-block is replaced
    // while the look and foreign material must survive on both parts.
    update_probe_state(&mut engine, "Canvas", 0, 5, 2);
    engine.frame_set(12).unwrap();
    engine.flush_deferred().unwrap();
    assert_eq!(curves_attr_values(&engine, &fibre, "frame_t").len(), 10);
    assert_eq!(
        material_names_on_part(&engine, &shell),
        vec![Some("UserVelvet".into())]
    );
    assert_eq!(
        material_names_on_part(&engine, &fibre),
        vec![Some("UserVelvet".into())]
    );

    for frame in 13..=28 {
        engine.frame_set(frame).unwrap();
        engine.flush_deferred().unwrap();
        assert_eq!(
            material_names_on_part(&engine, &shell),
            vec![Some("UserVelvet".into())],
            "mesh material clobbered after re-emit at frame {frame}"
        );
        assert_eq!(
            material_names_on_part(&engine, &fibre),
            vec![Some("UserVelvet".into())],
            "curves material clobbered after re-emit at frame {frame}"
        );
    }

    let blend_path = dir.path().join("foreign_material.blend");
    engine.frame_set(28).unwrap();
    engine.flush_deferred().unwrap();
    engine.save(&blend_path).unwrap();

    let mut reopened = NativeEngine::open(&blend_path).unwrap();
    reopened.frame_set(28).unwrap();
    reopened.flush_deferred().unwrap();
    assert_eq!(
        material_names_on_part(&reopened, &shell),
        vec![Some("UserVelvet".into())]
    );
    assert_eq!(
        material_names_on_part(&reopened, &fibre),
        vec![Some("UserVelvet".into())]
    );
    let attrs_before = mesh_attr_values(&reopened, &shell, "frame_w");
    for frame in 29..=36 {
        reopened.frame_set(frame).unwrap();
        reopened.flush_deferred().unwrap();
        assert_eq!(
            material_names_on_part(&reopened, &shell),
            vec![Some("UserVelvet".into())],
            "mesh material clobbered after reopen at frame {frame}"
        );
        assert_eq!(
            material_names_on_part(&reopened, &fibre),
            vec![Some("UserVelvet".into())],
            "curves material clobbered after reopen at frame {frame}"
        );
    }
    let attrs_after = mesh_attr_values(&reopened, &shell, "frame_w");
    assert!(
        (attrs_after[0] - attrs_before[0]).abs() > 0.5,
        "attributes stopped animating after reopen"
    );
    assert!(
        curve_points(&reopened, &fibre)
            .iter()
            .all(|v| v.is_finite())
    );
}

fn probe_master(dir: &Path) -> (PathBuf, Vec<u8>) {
    let master_path = dir.join("probe_master.blend");
    let mut master = NativeEngine::new().unwrap();
    bind_probe(&mut master, "Orbit", 0, 4, 3);
    master.flush_deferred().unwrap();
    master.save(&master_path).unwrap();
    let bytes = std::fs::read(&master_path).unwrap();
    (master_path, bytes)
}

#[test]
fn linked_actor_override_edits_survive_frames_and_blend() {
    let dir = tempfile::tempdir().unwrap();
    let (master_path, master_bytes) = probe_master(dir.path());

    // --- make_override = 1: local part/attr/material edits survive scrubbing and reopen.
    let mut shot = NativeEngine::new().unwrap();
    let master_c = c(master_path.to_str().unwrap());
    on(&mut shot, |s| unsafe {
        let mut ids = [0u32; 16];
        let mut count = 0usize;
        ok(ba_scene_link_asset(
            s,
            master_c.as_ptr(),
            c("Orbit").as_ptr(),
            1,
            ids.as_mut_ptr(),
            ids.len(),
            &mut count,
        ));
        assert!(!ids[..count].is_empty());
    });
    let actor = shot.find(Kind::Object, "Orbit").unwrap();
    assert_eq!(
        shot.value(actor).unwrap().ptr("id.lib"),
        0,
        "override actor must be local"
    );
    let shell = part_object_name(&mut shot, "Orbit", "Shell");
    let fibre = part_object_name(&mut shot, "Orbit", "Fibre");
    let shell_obj = shot.find(Kind::Object, &shell).unwrap();
    let shell_data = shot.ptr(shell_obj, "data").unwrap().unwrap();
    assert_eq!(
        shot.value(shell_data).unwrap().ptr("id.lib"),
        0,
        "override part data must be local"
    );

    update_probe_state(&mut shot, "Orbit", 0, 5, 3);
    create_material(&mut shot, "ShotVelvet");
    assign_material_to_part(&mut shot, &shell, "ShotVelvet");
    assign_material_to_part(&mut shot, &fibre, "ShotVelvet");
    let mut rgba = Vec::with_capacity(9 * 4);
    for i in 0..9 {
        rgba.extend_from_slice(&[0.1 + i as f32 * 0.05, 0.2, 0.9 - i as f32 * 0.03, 1.0]);
    }
    set_color_attribute(&mut shot, &shell, "shot_mask", &rgba);
    key_channel(
        &mut shot,
        "Orbit",
        "shift",
        0,
        &[0.0, 10.0],
        &[[0.0; 4], [2.0, 0.0, 0.0, 0.0]],
        &[],
    );

    for frame in 1..=8 {
        shot.frame_set(frame).unwrap();
        shot.flush_deferred().unwrap();
        assert_eq!(
            material_names_on_part(&shot, &shell),
            vec![Some("ShotVelvet".into())],
            "override mesh material lost at frame {frame}"
        );
        assert_eq!(
            material_names_on_part(&shot, &fibre),
            vec![Some("ShotVelvet".into())],
            "override curves material lost at frame {frame}"
        );
        let colors = read_color_attribute(&mut shot, &shell, "shot_mask");
        assert_eq!(colors.len(), rgba.len(), "local attr lost at frame {frame}");
        for (a, b) in colors.iter().zip(&rgba) {
            assert!((a - b).abs() < 1e-5, "local attr changed at frame {frame}");
        }
        let shift = channel_get(&mut shot, "Orbit", "shift", frame as f32).v[0];
        assert!(
            (shift - 0.2 * frame as f32).abs() < 1e-4,
            "override keyed channel wrong at frame {frame}: {shift}"
        );
    }
    assert_eq!(
        std::fs::read(&master_path).unwrap(),
        master_bytes,
        "master mutated by override edit"
    );

    let shot_path = dir.path().join("override_shot.blend");
    shot.frame_set(8).unwrap();
    shot.flush_deferred().unwrap();
    shot.save(&shot_path).unwrap();

    let mut reopened = NativeEngine::open(&shot_path).unwrap();
    reopened.frame_set(8).unwrap();
    reopened.flush_deferred().unwrap();
    let reopened_actor = reopened.find(Kind::Object, "Orbit").unwrap();
    assert_eq!(reopened.value(reopened_actor).unwrap().ptr("id.lib"), 0);
    assert_eq!(
        material_names_on_part(&reopened, &shell),
        vec![Some("ShotVelvet".into())],
        "local mesh material must survive override save/reopen"
    );
    assert_eq!(
        material_names_on_part(&reopened, &fibre),
        vec![Some("ShotVelvet".into())],
        "local curves material must survive override save/reopen"
    );
    let colors = read_color_attribute(&mut reopened, &shell, "shot_mask");
    assert_eq!(colors, rgba);
    assert!((channel_get(&mut reopened, "Orbit", "shift", 4.0).v[0] - 0.8).abs() < 1e-4);
    for frame in 9..=12 {
        reopened.frame_set(frame).unwrap();
        reopened.flush_deferred().unwrap();
        assert_eq!(
            material_names_on_part(&reopened, &shell),
            vec![Some("ShotVelvet".into())],
            "override material lost after reopen at frame {frame}"
        );
        let colors = read_color_attribute(&mut reopened, &shell, "shot_mask");
        assert_eq!(colors, rgba);
    }
    assert_eq!(std::fs::read(&master_path).unwrap(), master_bytes);
}

#[test]
fn linked_actor_without_override_stays_strictly_bound() {
    let dir = tempfile::tempdir().unwrap();
    let (master_path, master_bytes) = probe_master(dir.path());
    let master_c = c(master_path.to_str().unwrap());

    // --- make_override = 0: strictly bound to master, edits refused, frames reject.
    let mut strict = NativeEngine::new().unwrap();
    on(&mut strict, |s| unsafe {
        let mut ids = [0u32; 16];
        let mut count = 0usize;
        ok(ba_scene_link_asset(
            s,
            master_c.as_ptr(),
            c("Orbit").as_ptr(),
            0,
            ids.as_mut_ptr(),
            ids.len(),
            &mut count,
        ));
        assert!(!ids[..count].is_empty());
    });
    let strict_actor = strict.find(Kind::Object, "Orbit").unwrap();
    assert_ne!(
        strict.value(strict_actor).unwrap().ptr("id.lib"),
        0,
        "strict actor must stay linked"
    );
    let strict_shell = part_object_name(&mut strict, "Orbit", "Shell");
    let strict_fibre = part_object_name(&mut strict, "Orbit", "Fibre");
    let base_frame = strict.frame();
    strict.flush_deferred().unwrap();
    let original_positions = positions(&strict, &strict_shell);
    let original_curve_points = curve_points(&strict, &strict_fibre);
    assert_eq!(
        material_names_on_part(&strict, &strict_shell),
        vec![Some("Probe.Skin".into())]
    );

    let err = strict.frame_set(base_frame + 1).unwrap_err();
    assert!(
        err.message.contains("linked datablock"),
        "strict linked actor frame advance must fail loudly, got: {}",
        err.message
    );

    create_material(&mut strict, "StrictPaint");
    let (status, message) = on(&mut strict, |s| unsafe {
        let object_id = find_object_id(s, &strict_shell);
        let mut mat_id = 0;
        ok(ba_scene_find_material(
            s,
            c("StrictPaint").as_ptr(),
            &mut mat_id,
        ));
        let st = ba_object_clear_materials(s, object_id);
        (st, last_error_string())
    });
    assert_eq!(
        status,
        BaStatus::InvalidArgument,
        "clear on linked part must fail: {message}"
    );
    assert!(
        message.contains("linked datablock"),
        "unexpected error: {message}"
    );
    let (status, message) = on(&mut strict, |s| unsafe {
        let object_id = find_object_id(s, &strict_shell);
        let mut mat_id = 0;
        ok(ba_scene_find_material(
            s,
            c("StrictPaint").as_ptr(),
            &mut mat_id,
        ));
        let st = ba_object_set_material_slot(s, object_id, 0, mat_id);
        (st, last_error_string())
    });
    assert_eq!(
        status,
        BaStatus::InvalidArgument,
        "slot edit on linked part must fail: {message}"
    );
    assert!(
        message.contains("linked datablock"),
        "unexpected error: {message}"
    );
    let (status, message) = on(&mut strict, |s| unsafe {
        let object_id = find_object_id(s, &strict_shell);
        let st = ba_mesh_attr_add(s, object_id, c("sneaky").as_ptr(), 0, 0);
        (st, last_error_string())
    });
    assert_eq!(
        status,
        BaStatus::InvalidArgument,
        "attr add on linked part must fail: {message}"
    );
    assert!(
        message.contains("linked datablock"),
        "unexpected error: {message}"
    );
    let (status, message) = on(&mut strict, |s| {
        let actor_id = find_object_id(s, "Orbit");
        let st = ba_object_set_hidden(s, actor_id, 1);
        (st, last_error_string())
    });
    assert_eq!(
        status,
        BaStatus::InvalidArgument,
        "hide on linked actor must fail: {message}"
    );
    assert!(
        message.contains("linked datablock"),
        "unexpected error: {message}"
    );
    let (status, message) = on(&mut strict, |s| unsafe {
        let actor_c = c("Orbit");
        let frames = [0.0f32, 2.0];
        let values = [[0.0f32; 4]; 2];
        let st = ba_actor_channel_keys(
            s,
            actor_c.as_ptr(),
            c("shift").as_ptr(),
            0,
            frames.as_ptr(),
            values.as_flattened().as_ptr(),
            std::ptr::null(),
            2,
            0,
        );
        (st, last_error_string())
    });
    assert_eq!(
        status,
        BaStatus::InvalidArgument,
        "channel key on linked actor must fail: {message}"
    );
    assert!(
        message.contains("linked datablock"),
        "unexpected error: {message}"
    );
    let status = delete_object_named(&mut strict, &strict_fibre);
    let message = last_error_string();
    assert_eq!(
        status,
        BaStatus::InvalidArgument,
        "delete linked part must fail: {message}"
    );
    assert!(
        message.contains("linked datablock"),
        "unexpected error: {message}"
    );

    // The failed frame advance and refused edits never corrupted linked part data.
    strict.frame_set(base_frame).unwrap();
    strict.flush_deferred().unwrap();
    assert_eq!(positions(&strict, &strict_shell), original_positions);
    assert_eq!(curve_points(&strict, &strict_fibre), original_curve_points);
    assert_eq!(
        material_names_on_part(&strict, &strict_shell),
        vec![Some("Probe.Skin".into())]
    );
    assert!(!mesh_attribute_names(&strict, &strict_shell).contains(&"sneaky".to_string()));
    assert_eq!(actor_parts_names(&mut strict, "Orbit").len(), 2);
    assert_eq!(std::fs::read(&master_path).unwrap(), master_bytes);
}

#[test]
fn deleted_part_stays_deleted_and_reemit_recovers_siblings() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    bind_probe(&mut engine, "Hollow", 0, 4, 3);
    let shell = part_object_name(&mut engine, "Hollow", "Shell");
    let fibre = part_object_name(&mut engine, "Hollow", "Fibre");

    key_channel(
        &mut engine,
        "Hollow",
        "omit",
        3,
        &[0.0, 30.0, 32.0],
        &[[0.0; 4]; 3],
        &[0, 1, 0],
    );
    key_channel(
        &mut engine,
        "Hollow",
        "shift",
        0,
        &[0.0, 35.0],
        &[[0.0; 4], [3.5, 0.0, 0.0, 0.0]],
        &[],
    );

    assert_eq!(delete_object_named(&mut engine, &fibre), BaStatus::Ok);
    assert!(engine.find(Kind::Object, &fibre).is_err());
    assert_eq!(
        actor_parts_names(&mut engine, "Hollow"),
        vec![shell.clone()]
    );
    let (status, message) = part_lookup_status(&mut engine, "Hollow", "Fibre");
    assert_eq!(status, BaStatus::InvalidArgument);
    assert!(
        message.contains("Hollow") && message.contains("Fibre"),
        "got: {message}"
    );

    let mut previous_x = f32::NAN;
    for frame in 1..=15 {
        engine.frame_set(frame).unwrap();
        engine.flush_deferred().unwrap();
        assert!(
            engine.find(Kind::Object, &fibre).is_err(),
            "deleted part resurrected at frame {frame}"
        );
        assert!(
            engine.items(Kind::Curves).is_empty(),
            "deleted curves data recreated at frame {frame}"
        );
        assert_eq!(
            material_names_on_part(&engine, &shell),
            vec![Some("Probe.Skin".into())],
            "sibling material changed at frame {frame}"
        );
        let x = positions(&engine, &shell)[0][0];
        if frame > 1 {
            assert!(
                x > previous_x + 0.02,
                "sibling stopped animating at frame {frame}"
            );
        }
        previous_x = x;
    }

    let blend_path = dir.path().join("deleted_part.blend");
    engine.frame_set(15).unwrap();
    engine.flush_deferred().unwrap();
    engine.save(&blend_path).unwrap();
    let mut reopened = NativeEngine::open(&blend_path).unwrap();
    for frame in 16..=25 {
        reopened.frame_set(frame).unwrap();
        reopened.flush_deferred().unwrap();
        assert!(
            reopened.find(Kind::Object, &fibre).is_err(),
            "deleted part resurrected after reopen at {frame}"
        );
        assert!(reopened.items(Kind::Curves).is_empty());
        assert!(reopened.find(Kind::Object, &shell).is_ok());
    }

    let shell_obj2 = reopened.find(Kind::Object, &shell).unwrap();
    let shell_data_before_reemit = reopened.ptr(shell_obj2, "data").unwrap().unwrap();
    // Evaluator omits Fibre at frame 31: deletion note clears without creating anything.
    reopened.frame_set(31).unwrap();
    reopened.flush_deferred().unwrap();
    assert!(reopened.find(Kind::Object, &fibre).is_err());
    assert!(reopened.items(Kind::Curves).is_empty());

    // Evaluator sends Fibre again at frame 32: it returns while Shell stays intact.
    reopened.frame_set(32).unwrap();
    reopened.flush_deferred().unwrap();
    assert!(reopened.find(Kind::Object, &fibre).is_ok());
    let shell_obj3 = reopened.find(Kind::Object, &shell).unwrap();
    assert_eq!(
        reopened.ptr(shell_obj3, "data").unwrap().unwrap(),
        shell_data_before_reemit
    );
    assert_eq!(actor_parts_names(&mut reopened, "Hollow").len(), 2);
    assert_eq!(
        material_names_on_part(&reopened, &shell),
        vec![Some("Probe.Skin".into())]
    );
    assert_eq!(
        material_names_on_part(&reopened, &fibre),
        vec![Some("Probe.Hair".into())]
    );
    assert_eq!(curve_points(&reopened, &fibre).len(), 4 * 3 * 3);
    assert!(mesh_attribute_names(&reopened, &shell).contains(&"frame_w".to_string()));

    for frame in 33..=36 {
        reopened.frame_set(frame).unwrap();
        reopened.flush_deferred().unwrap();
        assert!(reopened.find(Kind::Object, &fibre).is_ok());
        assert!(reopened.find(Kind::Object, &shell).is_ok());
        assert_eq!(
            reopened
                .ptr(reopened.find(Kind::Object, &shell).unwrap(), "data")
                .unwrap()
                .unwrap(),
            shell_data_before_reemit
        );
    }
}

#[test]
fn actor_hide_show_delete_and_snapshot_undo_exact() {
    let mut engine = NativeEngine::new().unwrap();
    let baseline_objects = engine.items(Kind::Object).len();
    let baseline_meshes = engine.items(Kind::Mesh).len();
    let baseline_curves = engine.items(Kind::Curves).len();
    let baseline_materials = engine.items(Kind::Material).len();

    bind_probe(&mut engine, "Stage", 0, 4, 2);
    let shell = part_object_name(&mut engine, "Stage", "Shell");
    let fibre = part_object_name(&mut engine, "Stage", "Fibre");
    key_channel(
        &mut engine,
        "Stage",
        "shift",
        0,
        &[0.0, 10.0],
        &[[0.0; 4], [1.0, 0.0, 0.0, 0.0]],
        &[],
    );

    // Scene hides Fibre by hand, then actor hides; showing actor must leave Fibre hidden.
    set_flags_both(&mut engine, &fibre, true);
    set_flags_both(&mut engine, "Stage", true);
    assert!(object_hidden(&mut engine, "Stage"));
    assert!(object_hidden(&mut engine, &shell));
    assert!(object_hidden(&mut engine, &fibre));
    for frame in 1..=4 {
        engine.frame_set(frame).unwrap();
        engine.flush_deferred().unwrap();
        assert!(object_hidden(&mut engine, "Stage"));
        assert!(object_hidden(&mut engine, &shell));
        assert!(object_hidden(&mut engine, &fibre));
    }
    set_flags_both(&mut engine, "Stage", false);
    assert!(!object_hidden(&mut engine, "Stage"));
    assert!(!object_hidden(&mut engine, &shell));
    assert!(
        object_hidden(&mut engine, &fibre),
        "manually hidden part must stay hidden"
    );
    for frame in 5..=6 {
        engine.frame_set(frame).unwrap();
        engine.flush_deferred().unwrap();
        assert!(!object_hidden(&mut engine, &shell));
        assert!(object_hidden(&mut engine, &fibre));
    }
    set_flags_both(&mut engine, &fibre, false);
    assert!(!object_hidden(&mut engine, &fibre));

    engine.frame_set(6).unwrap();
    engine.flush_deferred().unwrap();
    let shell_obj = engine.find(Kind::Object, &shell).unwrap();
    let shell_data_pre = engine.ptr(shell_obj, "data").unwrap().unwrap();
    let shell_geo_pre = positions(&engine, &shell);
    let fibre_geo_pre = curve_points(&engine, &fibre);
    let stage_obj = engine.find(Kind::Object, "Stage").unwrap();

    // Undo a material swap plus an added attribute across a frame scrub.
    let saved = engine.exact_save().to_vec();
    let checkpoint = engine.checkpoint();
    create_material(&mut engine, "UndoPaint");
    assign_material_to_part(&mut engine, &shell, "UndoPaint");
    let rgba = vec![0.5f32; 9 * 4];
    set_color_attribute(&mut engine, &shell, "undo_attr", &rgba);
    engine.frame_set(7).unwrap();
    engine.flush_deferred().unwrap();
    assert_eq!(
        material_names_on_part(&engine, &shell),
        vec![Some("UndoPaint".into())]
    );
    engine.restore(&checkpoint).unwrap();
    assert_eq!(engine.exact_save(), saved);
    assert_eq!(
        material_names_on_part(&engine, &shell),
        vec![Some("Probe.Skin".into())]
    );
    assert!(!mesh_attribute_names(&engine, &shell).contains(&"undo_attr".to_string()));
    assert!(engine.find(Kind::Material, "UndoPaint").is_err());
    assert_eq!(positions(&engine, &shell), shell_geo_pre);
    assert_eq!(curve_points(&engine, &fibre), fibre_geo_pre);

    // Undo a hide/shown mutation and frame advance.
    let saved_hide = engine.exact_save().to_vec();
    let cp_hide = engine.checkpoint();
    set_flags_both(&mut engine, "Stage", true);
    engine.frame_set(8).unwrap();
    engine.flush_deferred().unwrap();
    assert!(object_hidden(&mut engine, &shell));
    engine.restore(&cp_hide).unwrap();
    assert_eq!(engine.exact_save(), saved_hide);
    assert!(!object_hidden(&mut engine, "Stage"));
    assert!(!object_hidden(&mut engine, &shell));
    assert!(!object_hidden(&mut engine, &fibre));
    assert_eq!(positions(&engine, &shell), shell_geo_pre);

    // Undo whole-actor deletion; deletion removes parts and actor-made materials cleanly.
    let saved_delete = engine.exact_save().to_vec();
    let cp_delete = engine.checkpoint();
    assert_eq!(delete_object_named(&mut engine, "Stage"), BaStatus::Ok);
    assert!(engine.find(Kind::Object, "Stage").is_err());
    assert!(engine.find(Kind::Object, &shell).is_err());
    assert!(engine.find(Kind::Object, &fibre).is_err());
    assert!(
        engine.value(stage_obj).is_err(),
        "actor handle must be removed"
    );
    assert!(
        engine.value(shell_data_pre).is_err(),
        "part data handle must be removed"
    );
    assert_eq!(engine.items(Kind::Object).len(), baseline_objects);
    assert_eq!(engine.items(Kind::Mesh).len(), baseline_meshes);
    assert_eq!(engine.items(Kind::Curves).len(), baseline_curves);
    assert_eq!(engine.items(Kind::Material).len(), baseline_materials);
    assert!(engine.find(Kind::Material, "Probe.Skin").is_err());
    assert!(engine.find(Kind::Material, "Probe.Hair").is_err());
    assert!(bound_entities(&engine).iter().all(|name| name != "Stage"));
    let rebuilt = ba_core::scene::rebuild(&engine.snapshot()).unwrap();
    assert!(
        rebuilt
            .entities
            .values()
            .all(|e| !e.name.starts_with(b"Stage"))
    );
    let count_code = |engine: &NativeEngine, code: &str| engine.document().ids(code).count();
    let before_purge: Vec<(&str, usize)> = ["OB", "ME", "CV", "MA"]
        .into_iter()
        .map(|code| (code, count_code(&engine, code)))
        .collect();
    let actions_before = count_code(&engine, "AC");
    let removed = on(&mut engine, |s| {
        let mut removed = u32::MAX;
        unsafe { ok(ba_scene_purge_orphans(s, &mut removed)) };
        removed
    });
    for (code, before) in &before_purge {
        assert_eq!(
            count_code(&engine, code),
            *before,
            "deleting the actor left an orphan {code} datablock"
        );
    }
    let actions_after = count_code(&engine, "AC");
    assert_eq!(
        actions_before.saturating_sub(actions_after),
        removed as usize,
        "only the keyed action may be left for purge, got {removed} removed"
    );

    engine.restore(&cp_delete).unwrap();
    assert_eq!(engine.exact_save(), saved_delete);
    assert!(engine.find(Kind::Object, "Stage").is_ok());
    assert!(engine.find(Kind::Object, &shell).is_ok());
    assert!(engine.find(Kind::Object, &fibre).is_ok());
    assert!(bound_entities(&engine).iter().any(|name| name == "Stage"));
    assert_eq!(actor_parts_names(&mut engine, "Stage").len(), 2);
    assert_eq!(
        material_names_on_part(&engine, &shell),
        vec![Some("Probe.Skin".into())]
    );
    assert_eq!(
        material_names_on_part(&engine, &fibre),
        vec![Some("Probe.Hair".into())]
    );
    assert_eq!(positions(&engine, &shell), shell_geo_pre);
    assert_eq!(curve_points(&engine, &fibre), fibre_geo_pre);
    engine.frame_set(7).unwrap();
    engine.flush_deferred().unwrap();
    assert_ne!(positions(&engine, &shell), shell_geo_pre);
}

#[test]
fn multi_actor_isolation_boundaries_and_errors() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    bind_probe(&mut engine, "Alpha", 0, 4, 3);
    bind_probe(&mut engine, "Beta", 0, 4, 3);
    let alpha_shell = part_object_name(&mut engine, "Alpha", "Shell");
    let alpha_fibre = part_object_name(&mut engine, "Alpha", "Fibre");
    let beta_shell = part_object_name(&mut engine, "Beta", "Shell");
    let beta_fibre = part_object_name(&mut engine, "Beta", "Fibre");
    assert_ne!(alpha_shell, beta_shell);
    assert_ne!(alpha_fibre, beta_fibre);

    key_channel(
        &mut engine,
        "Alpha",
        "shift",
        0,
        &[0.0, 12.0],
        &[[0.0; 4], [2.0, 0.0, 0.0, 0.0]],
        &[],
    );
    key_channel(
        &mut engine,
        "Beta",
        "shift",
        0,
        &[0.0, 12.0],
        &[[0.0; 4], [-2.0, 0.0, 0.0, 0.0]],
        &[],
    );

    create_material(&mut engine, "AlphaOnly");
    assign_material_to_part(&mut engine, &alpha_shell, "AlphaOnly");
    let mut alpha_rgba = Vec::with_capacity(9 * 4);
    for i in 0..9 {
        alpha_rgba.extend_from_slice(&[0.9, 0.1 + i as f32 * 0.04, 0.2, 1.0]);
    }
    set_color_attribute(&mut engine, &alpha_shell, "alpha_mask", &alpha_rgba);
    assert_eq!(delete_object_named(&mut engine, &alpha_fibre), BaStatus::Ok);
    set_flags_both(&mut engine, "Beta", true);

    let mut previous_alpha = f32::NAN;
    let mut previous_beta = f32::NAN;
    for frame in 0..=12 {
        engine.frame_set(frame).unwrap();
        engine.flush_deferred().unwrap();

        // Interleaved edits while frames advance.
        if frame == 2 {
            create_material(&mut engine, "BetaPaint");
            assign_material_to_part(&mut engine, &beta_fibre, "BetaPaint");
        }
        if frame == 4 {
            set_hidden(&mut engine, &alpha_shell, true); // intentionally hidden by scene
        }
        if frame == 5 {
            set_hidden(&mut engine, &alpha_shell, false);
        }

        assert!(
            engine.find(Kind::Object, &alpha_fibre).is_err(),
            "Alpha deletion leaked frame {frame}"
        );
        assert!(
            engine.find(Kind::Object, &beta_fibre).is_ok(),
            "Alpha deletion affected Beta frame {frame}"
        );
        assert_eq!(
            material_names_on_part(&engine, &alpha_shell),
            vec![Some("AlphaOnly".into())],
            "Alpha material changed frame {frame}"
        );
        assert_eq!(
            material_names_on_part(&engine, &beta_shell),
            vec![Some("Probe.Skin".into())],
            "Beta material contaminated frame {frame}"
        );
        let expected_beta_fibre = if frame >= 2 {
            "BetaPaint"
        } else {
            "Probe.Hair"
        };
        assert_eq!(
            material_names_on_part(&engine, &beta_fibre),
            vec![Some(expected_beta_fibre.into())],
            "Beta fibre material wrong frame {frame}"
        );
        assert!(!mesh_attribute_names(&engine, &beta_shell).contains(&"alpha_mask".to_string()));
        assert_eq!(
            read_color_attribute(&mut engine, &alpha_shell, "alpha_mask"),
            alpha_rgba
        );

        assert!(
            object_hidden(&mut engine, "Beta"),
            "Beta must stay hidden frame {frame}"
        );
        assert!(object_hidden(&mut engine, &beta_shell));
        assert!(object_hidden(&mut engine, &beta_fibre));
        assert!(!object_hidden(&mut engine, "Alpha"));
        let alpha_hidden_expected = frame == 4;
        assert_eq!(
            object_hidden(&mut engine, &alpha_shell),
            alpha_hidden_expected
        );

        let alpha_x = positions(&engine, &alpha_shell)
            .iter()
            .map(|p| p[0])
            .fold(f32::MIN, f32::max);
        let beta_x = positions(&engine, &beta_shell)
            .iter()
            .map(|p| p[0])
            .fold(f32::MIN, f32::max);
        if frame > 0 {
            assert!(
                alpha_x > previous_alpha,
                "Alpha did not move right frame {frame}"
            );
            assert!(
                beta_x < previous_beta,
                "Beta did not move left frame {frame}"
            );
            assert!(
                alpha_x - beta_x > 0.15 * frame as f32,
                "actors collapsed frame {frame}"
            );
        }
        previous_alpha = alpha_x;
        previous_beta = beta_x;
    }
    let read_alpha = positions(&engine, &alpha_shell)
        .iter()
        .map(|p| p[0])
        .fold(f32::MIN, f32::max);
    let read_beta = positions(&engine, &beta_shell)
        .iter()
        .map(|p| p[0])
        .fold(f32::MIN, f32::max);
    assert!(
        read_alpha - read_beta > 3.0,
        "opposing shifts must separate actors"
    );

    // Save/reopen keeps both actors' independent local edits.
    let blend_path = dir.path().join("multi_actor.blend");
    engine.frame_set(12).unwrap();
    engine.flush_deferred().unwrap();
    engine.save(&blend_path).unwrap();
    let mut reopened = NativeEngine::open(&blend_path).unwrap();
    reopened.frame_set(12).unwrap();
    reopened.flush_deferred().unwrap();
    assert!(reopened.find(Kind::Object, &alpha_fibre).is_err());
    assert!(reopened.find(Kind::Object, &beta_fibre).is_ok());
    assert_eq!(
        material_names_on_part(&reopened, &alpha_shell),
        vec![Some("AlphaOnly".into())]
    );
    assert_eq!(
        material_names_on_part(&reopened, &beta_fibre),
        vec![Some("BetaPaint".into())]
    );
    assert_eq!(
        read_color_attribute(&mut reopened, &alpha_shell, "alpha_mask"),
        alpha_rgba
    );
    assert!(object_hidden(&mut reopened, "Beta"));
    for frame in 13..=16 {
        reopened.frame_set(frame).unwrap();
        reopened.flush_deferred().unwrap();
        assert_eq!(
            material_names_on_part(&reopened, &alpha_shell),
            vec![Some("AlphaOnly".into())]
        );
        assert_eq!(
            material_names_on_part(&reopened, &beta_fibre),
            vec![Some("BetaPaint".into())]
        );
        assert!(object_hidden(&mut reopened, "Beta"));
        assert!(!object_hidden(&mut reopened, "Alpha"));
    }

    // Empty/0-part actor: no part objects, no crash across frames, recovers on state change.
    bind_probe(&mut engine, "Void", 1, 4, 3);
    assert!(engine.find(Kind::Object, "Void").is_ok());
    assert!(actor_parts_names(&mut engine, "Void").is_empty());
    let (status, message) = part_lookup_status(&mut engine, "Void", "Shell");
    assert_eq!(status, BaStatus::InvalidArgument);
    assert!(
        message.contains("Void") && message.contains("Shell"),
        "got: {message}"
    );
    for frame in 13..=16 {
        engine.frame_set(frame).unwrap();
        engine.flush_deferred().unwrap();
        assert!(engine.find(Kind::Object, "Void.Shell").is_err());
        assert!(engine.find(Kind::Object, "Void.Fibre").is_err());
        assert!(actor_parts_names(&mut engine, "Void").is_empty());
    }
    let void_blend = dir.path().join("void.blend");
    engine.save(&void_blend).unwrap();
    let mut void_reopen = NativeEngine::open(&void_blend).unwrap();
    void_reopen.frame_set(16).unwrap();
    void_reopen.flush_deferred().unwrap();
    assert!(actor_parts_names(&mut void_reopen, "Void").is_empty());
    update_probe_state(&mut void_reopen, "Void", 0, 2, 3);
    void_reopen.frame_set(16).unwrap();
    void_reopen.flush_deferred().unwrap();
    assert_eq!(actor_parts_names(&mut void_reopen, "Void").len(), 2);
    assert_eq!(curve_points(&void_reopen, "Void.Fibre").len(), 2 * 3 * 3);

    // Unbinding an empty actor removes its binding but leaves the host object.
    bind_probe(&mut engine, "Void2", 1, 4, 3);
    on(&mut engine, |s| {
        ok(unsafe { ba_actor_unbind(s, c("Void2").as_ptr(), 0) });
    });
    assert!(engine.find(Kind::Object, "Void2").is_ok());
    let (status, message) = on(&mut engine, |s| unsafe {
        let mut ids = [0u32; 4];
        let mut n = 0;
        let st = ba_actor_parts(s, c("Void2").as_ptr(), ids.as_mut_ptr(), ids.len(), &mut n);
        (st, last_error_string())
    });
    assert_eq!(status, BaStatus::InvalidArgument);
    assert!(message.contains("Void2"), "got: {message}");

    // Unknown actor / part / channel errors are loud and do not mutate the scene.
    let (status, message) = part_lookup_status(&mut engine, "Ghost", "Shell");
    assert_eq!(status, BaStatus::InvalidArgument, "{message}");
    assert!(message.contains("Ghost"), "{message}");
    let (status, message) = on(&mut engine, |s| unsafe {
        let mut ids = [0u32; 4];
        let mut n = 0;
        let st = ba_actor_parts(s, c("Ghost").as_ptr(), ids.as_mut_ptr(), ids.len(), &mut n);
        (st, last_error_string())
    });
    assert_eq!(status, BaStatus::InvalidArgument);
    assert!(message.contains("Ghost"), "got: {message}");
    let (status, message) = on(&mut engine, |s| unsafe {
        let st = ba_actor_bind(
            s,
            c("").as_ptr(),
            PROBE_EVAL,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
        );
        (st, last_error_string())
    });
    assert_eq!(status, BaStatus::InvalidArgument);
    assert!(message.contains("empty"), "got: {message}");
    let (status, message) = on(&mut engine, |s| unsafe {
        let frames = [0.0f32];
        let values = [[0.0f32; 4]];
        let st = ba_actor_channel_keys(
            s,
            c("Alpha").as_ptr(),
            c("bogus_channel").as_ptr(),
            0,
            frames.as_ptr(),
            values.as_flattened().as_ptr(),
            std::ptr::null(),
            1,
            0,
        );
        (st, last_error_string())
    });
    assert_eq!(status, BaStatus::InvalidArgument);
    assert!(message.contains("bogus_channel"), "got: {message}");
    for valid in ["shift", "bend", "omit", "hide_shell"] {
        assert!(
            message.contains(valid),
            "valid channel {valid} missing from: {message}"
        );
    }
}
