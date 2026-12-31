//! T24-deep / P-BB-24D-05: farm extension re-keying, URL extension fetch
//! recovery, multi-MB remote-run transfer, symlink confinement, and parked
//! linked-master deterministic farm renders.

use crate::farm_deep_common::*;
use anyhow::{Context, Result, anyhow, bail, ensure};
use ba_tear_bb::locks::fnv1a64;
use ba_tear_bb::oracles::{ImageStats, image_diff, read_image};
use ba_tear_bb::{
    Client, CmdOut, Daemon, DaemonOpts, ErrorBody, ErrorCode, FarmCluster, FarmNode, HttpAction,
    HttpResponse, MockHttpServer, Sandbox, bb_property, require_blood, require_cycles, run_command,
    wait_until,
};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;
use tear_pbt::prelude::*;

const FRAME_W: u32 = 128;
const FRAME_H: u32 = 128;
const FRAME_WAIT: Duration = Duration::from_secs(120);

const PROBE_EXTENSION_TOML: &str = r#"[extension]
schema = "baku.extension/2"
id = "baku.probe_ext"
version = "1.0.0"
name = "Probe Extension"
summary = "Minimal pure-Blood actor extension for farm sharing tests."

[native]
abi_version = 3
library = "probe_ext"

[capabilities]
state_slots = ["baku.probe_ext.slot"]
evaluators = ["baku.probe_ext.eval"]
"#;

const PROBE_PACKAGE_BLOOD: &str = r#"Package {
    name: "probe_ext"
    version: "1.0.0"
    toolchain: "0.0.26"
    ffi: Ffi { symbols: ["@indirect", "ba_ext_*", "probe_*"] }
}
"#;

const PROBE_ACTOR_BLOOD: &str = r#"namespace probe_ext

pub const ABI_BLOOD: u32 = 3u32
pub const OK: i32 = 0i32
pub const ERR_INVALID_ARG: i32 = 1i32
pub const ERR_INVALID_HANDLE: i32 = 2i32
pub const ERR_ENGINE: i32 = 5i32
pub const ERR_VALIDATION: i32 = 7i32
pub const MAGIC_EVAL_V2: u32 = 0x32564542u32
pub const EVAL_OUTPUTS_MESH: u32 = 1u32

pub extern service HostRaw {
    @indirect fn lookup(fp: u64, name: [u8]) -> u64;
    @indirect fn reg_meta(fp: u64, reg_ctx: u64, ext_id: [u8], version: [u8], name: [u8], summary: [u8], ext_ctx: u64) -> i32;
    @indirect fn reg_shutdown(fp: u64, reg_ctx: u64, shutdown: u64) -> i32;
    @indirect fn reg_slot(fp: u64, reg_ctx: u64, slot_id: [u8], magic: u32, version: u32, byte_size: u32, default_bytes: u64, validate: u64, blend: u64) -> i32;
    @indirect fn reg_eval(fp: u64, reg_ctx: u64, eval_id: [u8], slot_id: [u8], flags: u32, eval: u64) -> i32;
    @indirect fn reg_actor(fp: u64, reg_ctx: u64, eval_id: [u8], flags: u32, setup: u64) -> i32;
    @indirect fn buf_clear(fp: u64, buf: u64) -> i32;
    @indirect fn buf_write(fp: u64, buf: u64, data: [u8]) -> i32;
}

pub extern service SelfSyms {
    @c_symbol("probe_shutdown")
    fn shutdown_sym() -> std.ffi.CFn<fn(u64)>;
    @c_symbol("probe_slot_default")
    fn slot_default_sym() -> std.ffi.CFn<fn(u64, u64) -> i32>;
    @c_symbol("probe_slot_validate")
    fn slot_validate_sym() -> std.ffi.CFn<fn(u64, [u8]) -> i32>;
    @c_symbol("probe_eval")
    fn eval_sym() -> std.ffi.CFn<fn(u64, [u8], f32, [u8], u64) -> i32>;
    @c_symbol("probe_actor_setup")
    fn actor_setup_sym() -> std.ffi.CFn<fn(u64, u64, u64, [u8]) -> i32>;
}

@derive(Copy)
pub struct Addrs {
    pub buf_clear: u64
    pub buf_write: u64
}

pub struct ProbeExt {
    pub addrs: Addrs
}

priv fn drop_ext(move b: ProbeExt) {
    let _ = b
}

priv fn push_f32(mut v: Vec<u8>, x: f32) {
    v.push_u32_le(std.f32.to_bits(x))
}

priv fn push_str(mut v: Vec<u8>, s: str) {
    v.push_u32_le(s.len().to_u32())
    v.push_str(s)
}

priv fn lookup_addr(host_lookup: u64, name: str) -> u64 needs { HostRaw, std.Unsafe } {
    let nb = std.bytes.of_str(name)
    HostRaw.lookup(host_lookup, nb.view_of())
}

priv fn probe_addrs(ctx: u64) -> Option<Addrs> {
    loop (tries: u64 = 0u64) {
        let got = std.hot.try_with_box<ProbeExt, Addrs>(ctx, |b| -> Addrs { b.addrs })
        if got is .Some(a) {
            return .Some(a)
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

priv fn init_impl(abi_version: u32, assets_dir: [u8], host_lookup: u64, reg_ctx: u64) -> i32 needs { HostRaw, SelfSyms, std.Unsafe } {
    let _ = assets_dir
    if abi_version != ABI_BLOOD {
        return ERR_INVALID_ARG
    }
    let f_meta = lookup_addr(host_lookup, "ba_ext_reg_meta")
    let f_shutdown = lookup_addr(host_lookup, "ba_ext_reg_shutdown")
    let f_slot = lookup_addr(host_lookup, "ba_ext_reg_slot")
    let f_eval = lookup_addr(host_lookup, "ba_ext_reg_eval")
    let f_actor = lookup_addr(host_lookup, "ba_ext_reg_actor")
    let a = Addrs {
        buf_clear: lookup_addr(host_lookup, "ba_ext_buf_clear")
        buf_write: lookup_addr(host_lookup, "ba_ext_buf_write")
    }
    if f_meta == 0u64 || f_shutdown == 0u64 || f_slot == 0u64 || f_eval == 0u64 || f_actor == 0u64 {
        return ERR_INVALID_ARG
    }
    if a.buf_clear == 0u64 || a.buf_write == 0u64 {
        return ERR_INVALID_ARG
    }
    let s = std.hot.try_box_new_shared<ProbeExt>(ProbeExt { addrs: a })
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
    let st_meta = HostRaw.reg_meta(f_meta, reg_ctx, "baku.probe_ext", "1.0.0", "Probe Extension", "Minimal pure-Blood actor extension.", h)
    if st_meta != OK {
        if std.hot.try_box_into_inner<ProbeExt>(h) is .Some(b) {
            drop_ext(move b)
        }
        return st_meta
    }
    let st_shutdown = HostRaw.reg_shutdown(f_shutdown, reg_ctx, SelfSyms.shutdown_sym().raw())
    if st_shutdown != OK { return st_shutdown }
    let st = HostRaw.reg_slot(f_slot, reg_ctx, "baku.probe_ext.slot", 0x31584550u32, 1u32, 1u32, SelfSyms.slot_default_sym().raw(), SelfSyms.slot_validate_sym().raw(), 0u64)
    if st != OK { return st }
    let st = HostRaw.reg_eval(f_eval, reg_ctx, "baku.probe_ext.eval", "baku.probe_ext.slot", EVAL_OUTPUTS_MESH, SelfSyms.eval_sym().raw())
    if st != OK { return st }
    let st = HostRaw.reg_actor(f_actor, reg_ctx, "baku.probe_ext.eval", 0u32, SelfSyms.actor_setup_sym().raw())
    if st != OK { return st }
    OK
}

@export("probe_marker")
pub fn probe_marker() -> i32 {
    41i32
}

@export("ba_ext_init_blood")
pub fn ba_ext_init_blood(abi_version: u32, assets_dir: [u8], host_lookup: u64, reg_ctx: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw, SelfSyms } {
            init_impl(abi_version, assets_dir, host_lookup, reg_ctx)
        }
    }
}

@export("probe_shutdown")
pub fn probe_shutdown(ctx: u64) {
    let got = std.hot.try_box_into_inner<ProbeExt>(ctx)
    match move got {
        .Some(b) => { drop_ext(move b) },
        .None => ()
    }
}

priv fn slot_default_impl(ctx: u64, out: u64) -> i32 needs { HostRaw, std.Unsafe } {
    let a = probe_addrs(ctx) ?? return ERR_INVALID_HANDLE
    let payload: [u8; 1] = [1u8]
    out_clear_write(a, out, payload)
}

@export("probe_slot_default")
pub fn probe_slot_default(ctx: u64, out: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw } {
            slot_default_impl(ctx, out)
        }
    }
}

priv fn slot_validate_impl(bytes: [u8]) -> i32 {
    if bytes.len() != 1u64 {
        return ERR_VALIDATION
    }
    if bytes[0] == 0u8 {
        return ERR_VALIDATION
    }
    OK
}

@export("probe_slot_validate")
pub fn probe_slot_validate(ctx: u64, bytes: [u8]) -> i32 {
    let _ = ctx
    slot_validate_impl(bytes)
}

priv fn actor_setup_impl(ctx: u64, scene: u64, entity: u64, slot: [u8]) -> i32 {
    let _ = ctx
    let _ = scene
    let _ = entity
    if slot.len() == 0u64 {
        return OK
    }
    slot_validate_impl(slot)
}

@export("probe_actor_setup")
pub fn probe_actor_setup(ctx: u64, scene: u64, entity: u64, slot: [u8]) -> i32 {
    actor_setup_impl(ctx, scene, entity, slot)
}

priv fn eval_impl(ctx: u64, slot: [u8], frame: f32, inputs: [u8], out: u64) -> i32 needs { HostRaw, std.Unsafe } {
    let _ = inputs
    let _ = slot
    let addrs = probe_addrs(ctx) ?? return ERR_INVALID_HANDLE
    let hx = __HX__f32
    let hz = __HZ__f32 + frame * 0.01f32
    let payload = Vec.new<u8>()
    payload.push_u32_le(MAGIC_EVAL_V2)
    payload.push_u16_le(2u16)
    payload.push_u16_le(EVAL_OUTPUTS_MESH.to_u16())
    payload.push_u64_le(5000u64)
    payload.push_u16_le(1u16)
    payload.push_u16_le(0u16)
    payload.push_u32_le(0u32)
    payload.push_u32_le(0u32)
    push_str(mut payload, "ProbeBox")
    payload.push_u32_le(8u32)
    payload.push_u32_le(12u32)
    payload.push_byte(0u8)
    payload.push_byte(0u8)
    payload.push_byte(0u8)
    payload.push_byte(229u8)
    payload.push_byte(72u8)
    payload.push_byte(77u8)
    payload.push_byte(255u8)
    push_f32(mut payload, 0.35f32)
    push_f32(mut payload, 0.0f32)
    let verts: [[f32; 3]; 8] = [
        [-hx, -hx, -hz], [hx, -hx, -hz], [hx, hx, -hz], [-hx, hx, -hz],
        [-hx, -hx, hz], [hx, -hx, hz], [hx, hx, hz], [-hx, hx, hz]
    ]
    for v in verts {
        push_f32(mut payload, v[0])
        push_f32(mut payload, v[1])
        push_f32(mut payload, v[2])
    }
    let tris: [[u32; 3]; 12] = [
        [0u32, 2u32, 1u32], [0u32, 3u32, 2u32], [4u32, 5u32, 6u32], [4u32, 6u32, 7u32],
        [0u32, 1u32, 5u32], [0u32, 5u32, 4u32], [2u32, 3u32, 7u32], [2u32, 7u32, 6u32],
        [0u32, 4u32, 7u32], [0u32, 7u32, 3u32], [1u32, 2u32, 6u32], [1u32, 6u32, 5u32]
    ]
    for tri in tris {
        payload.push_u32_le(tri[0])
        payload.push_u32_le(tri[1])
        payload.push_u32_le(tri[2])
    }
    out_clear_write(addrs, out, payload.view_of())
}

@export("probe_eval")
pub fn probe_eval(ctx: u64, slot: [u8], frame: f32, inputs: [u8], out: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw } {
            eval_impl(ctx, slot, frame, inputs, out)
        }
    }
}
"#;

const OP_EXTENSION_TOML: &str = r#"[extension]
schema = "baku.extension/2"
id = "baku.probe_ext"
version = "1.0.0"
name = "Probe Op Extension"
summary = "Minimal pure-Blood ABI v3 op extension for remote-run transfer tests."

[native]
abi_version = 3
library = "probe_ext_op"

[capabilities]
ops = ["baku.probe_ext.op"]
"#;

const OP_PACKAGE_BLOOD: &str = r#"Package {
    name: "probe_ext_op"
    version: "1.0.0"
    toolchain: "0.0.26"
    ffi: Ffi { symbols: ["@indirect", "ba_ext_*", "probe_*"] }
}
"#;

const OP_EXTENSION_BLOOD: &str = r#"namespace probe_ext_op

pub const OK: i32 = 0i32

pub extern service HostRaw {
    @indirect fn lookup(fp: u64, name: [u8]) -> u64;
    @indirect fn reg_meta(fp: u64, reg_ctx: u64, ext_id: [u8], version: [u8], name: [u8], summary: [u8], ext_ctx: u64) -> i32;
    @indirect fn reg_op(fp: u64, reg_ctx: u64, name: [u8], doc: [u8], req_schema_tag: u32, resp_schema_tag: u32, flags: u32, call: u64) -> i32;
    @indirect fn buf_clear(fp: u64, buf: u64) -> i32;
    @indirect fn buf_write(fp: u64, buf: u64, data: [u8]) -> i32;
}

pub extern service SelfSyms {
    @c_symbol("probe_ext_op")
    fn marker_sym() -> std.ffi.CFn<fn(u64, u64, [u8], u64) -> i32>;
}

@derive(Copy)
pub struct Addrs {
    pub buf_clear: u64
    pub buf_write: u64
}

priv fn lookup_addr(host_lookup: u64, name: str) -> u64 needs { HostRaw, std.Unsafe } {
    let nb = std.bytes.of_str(name)
    HostRaw.lookup(host_lookup, nb.view_of())
}

priv fn get_addrs(ctx: u64) -> Option<Addrs> {
    loop (tries: u64 = 0u64) {
        let got = std.hot.try_with_box<Addrs, Addrs>(ctx, |a| -> Addrs { a })
        if got is .Some(a) {
            return .Some(a)
        }
        if tries >= 1000000u64 {
            return .None
        }
        continue(tries + 1u64)
    }
}

priv fn marker_impl(ctx: u64, out: u64) -> i32 needs { HostRaw, std.Unsafe } {
    let a = get_addrs(ctx) ?? return 2i32
    let st = HostRaw.buf_clear(a.buf_clear, out)
    if st != OK { return st }
    let marker: [u8] = [66u8, 73u8, 71u8, 95u8, 69u8, 88u8, 84u8, 95u8, 79u8, 75u8]
    HostRaw.buf_write(a.buf_write, out, marker)
}

@export("probe_ext_op")
pub fn probe_ext_op(ctx: u64, scene: u64, req: [u8], out: u64) -> i32 {
    let _ = scene
    let _ = req
    provide { std.Unsafe } {
        provide { HostRaw } {
            marker_impl(ctx, out)
        }
    }
}

@export("ba_ext_init_blood")
pub fn ba_ext_init_blood(abi_version: u32, assets_dir: [u8], host_lookup: u64, reg_ctx: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw, SelfSyms } {
            let _ = assets_dir
            if abi_version != 3u32 { return 1i32 }
            let f_meta = lookup_addr(host_lookup, "ba_ext_reg_meta")
            let f_op = lookup_addr(host_lookup, "ba_ext_reg_op")
            let f_clear = lookup_addr(host_lookup, "ba_ext_buf_clear")
            let f_write = lookup_addr(host_lookup, "ba_ext_buf_write")
            if f_meta == 0u64 || f_op == 0u64 || f_clear == 0u64 || f_write == 0u64 { return 1i32 }
            let h = 0u64
            match move std.hot.try_box_new_shared<Addrs>(Addrs { buf_clear: f_clear, buf_write: f_write }) {
                .Ok(v) => { h = v },
                .Err(b) => { return 2i32 }
            }
            let st = HostRaw.reg_meta(f_meta, reg_ctx, "baku.probe_ext", "1.0.0", "Probe Op Extension", "Minimal pure-Blood ABI v3 op extension", h)
            if st != OK { return st }
            let st = HostRaw.reg_op(f_op, reg_ctx, "baku.probe_ext.op", "Return BIG_EXT_OK marker bytes.", 0u32, 0u32, 0u32, SelfSyms.marker_sym().raw())
            if st != OK { return st }
            OK
        }
    }
}
"#;

const BIG_EXT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt, std.sys.Stdio } fails { baku.BaError } {
    s.frame_range(1i32, 2i32)?
    s.sky(0.05, 0.06, 0.09)?
    let req: Vec<u8> = Vec.new<u8>()
    let marker = s.ext_call("baku.probe_ext.op", req.view_of())?
    let name = std.text.from_utf8_lossy(marker.view_of())
    std.sys.Stdio.write_out(std.bytes.of_str("P05_BIG=${name}\n")) ?? ()
    let _ = s.box(name, 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?
}
"#;

const MASTER_ANIM_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    let m = s.material("MasterGreen", baku.pbr(0.08, 0.72, 0.12, 0.0, 0.5))?
    let hero = s.box("Hero", 1.4, 1.4, 1.4)?.at(-0.45, 0.0, 0.5)?.mat(m)?
    let _ = hero.key_loc(1u32, -0.45, 0.0, 0.5)?
    let _ = hero.key_loc(2u32, 0.45, 0.0, 0.5)?
    s.save_blend_ex("master.blend", baku.SaveBlendOptions { relative_remap: true, autopack: false, compress: false, copy: false })?
}
"#;

const SHOT_STAGE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    s.sky(0.05, 0.05, 0.06)?
    let _ = s.light(baku.point(900.0, 0.2).at(2.0, -2.5, 3.0))?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(45.0).at(0.0, -4.2, 1.0).look_at(0.0, 0.0, 0.5) })?
    s.save_blend_ex("shot.blend", baku.SaveBlendOptions { relative_remap: true, autopack: false, compress: false, copy: false })?
}
"#;

const OVERRIDE_RED_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("ShotRed", baku.pbr(0.85, 0.08, 0.06, 0.0, 0.5))?
    let _ = s.object("Hero")?.mat(m)?
}
"#;

// ---------------------------------------------------------------------------
// Small shared helpers
// ---------------------------------------------------------------------------

fn target_triple() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

fn ext_lib_filename(lib_name: &str) -> String {
    format!(
        "{}{lib_name}.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    )
}

fn compile_ext(
    blood: &Path,
    ext_dir: &Path,
    cache: &Path,
    package: &str,
    lib_name: &str,
) -> Result<()> {
    let target = target_triple();
    let out_lib = ext_dir
        .join("lib")
        .join(&target)
        .join(ext_lib_filename(lib_name));
    fs::create_dir_all(out_lib.parent().context("lib parent")?)?;
    mkdir_0700(cache)?;
    let output = Command::new(blood)
        .args([
            "--no-color",
            "build",
            package,
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&out_lib)
        .current_dir(ext_dir)
        .env_remove("BLOOD_DB")
        .env("BLOOD_TOOLCHAIN", "local")
        .env("BLOOD_CACHE_DIR", cache)
        .output()
        .with_context(|| format!("spawn {} to compile extension", blood.display()))?;
    ensure!(
        output.status.success(),
        "blood build {package} failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    ensure!(
        out_lib.is_file(),
        "blood build did not produce {}",
        out_lib.display()
    );
    Ok(())
}

fn write_probe_actor_source(dir: &Path, hx: &str, hz: &str, marker: &[u8]) -> Result<()> {
    fs::create_dir_all(dir.join("src"))?;
    fs::create_dir_all(dir.join("assets"))?;
    fs::write(dir.join("extension.toml"), PROBE_EXTENSION_TOML)?;
    fs::write(dir.join("package.blood"), PROBE_PACKAGE_BLOOD)?;
    let source = PROBE_ACTOR_BLOOD
        .replace("__HX__", hx)
        .replace("__HZ__", hz);
    fs::write(dir.join("src/probe.blood"), source)?;
    fs::write(dir.join("assets/marker.bin"), marker)?;
    Ok(())
}

fn write_op_ext(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir.join("src"))?;
    fs::create_dir_all(dir.join("assets"))?;
    fs::write(dir.join("extension.toml"), OP_EXTENSION_TOML)?;
    fs::write(dir.join("package.blood"), OP_PACKAGE_BLOOD)?;
    fs::write(dir.join("src/op.blood"), OP_EXTENSION_BLOOD)?;
    Ok(())
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_str(out: &mut Vec<u8>, text: &str) {
    put_u32(out, text.len() as u32);
    out.extend_from_slice(text.as_bytes());
}

fn bundle_bytes(
    id: &str,
    version: &str,
    target: &str,
    kind: u8,
    files: &mut [(String, Vec<u8>, u32)],
) -> Vec<u8> {
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = Vec::new();
    out.extend_from_slice(b"BAEXTB01");
    put_u32(&mut out, 1);
    out.push(kind);
    put_str(&mut out, id);
    put_str(&mut out, version);
    put_str(&mut out, target);
    put_u32(&mut out, files.len() as u32);
    for (rel, data, mode) in files.iter() {
        put_str(&mut out, rel);
        put_u32(&mut out, *mode);
        put_u64(&mut out, data.len() as u64);
        out.extend_from_slice(data);
    }
    out
}

fn pack_actor_binary_bundle(ext_dir: &Path) -> Result<Vec<u8>> {
    let target = target_triple();
    let lib_rel = format!("lib/{target}/{}", ext_lib_filename("probe_ext"));
    let mut files = vec![
        (
            "extension.toml".to_owned(),
            fs::read(ext_dir.join("extension.toml"))?,
            0o644,
        ),
        (
            "package.blood".to_owned(),
            fs::read(ext_dir.join("package.blood"))?,
            0o644,
        ),
        (
            "src/probe.blood".to_owned(),
            fs::read(ext_dir.join("src/probe.blood"))?,
            0o644,
        ),
        (
            "assets/marker.bin".to_owned(),
            fs::read(ext_dir.join("assets/marker.bin"))?,
            0o644,
        ),
        (lib_rel.clone(), fs::read(ext_dir.join(lib_rel))?, 0o755),
    ];
    Ok(bundle_bytes(
        "baku.probe_ext",
        "1.0.0",
        &target,
        1,
        files.as_mut_slice(),
    ))
}

fn pack_actor_source_bundle(ext_dir: &Path) -> Result<Vec<u8>> {
    let mut files = vec![
        (
            "extension.toml".to_owned(),
            fs::read(ext_dir.join("extension.toml"))?,
            0o644,
        ),
        (
            "package.blood".to_owned(),
            fs::read(ext_dir.join("package.blood"))?,
            0o644,
        ),
        (
            "src/probe.blood".to_owned(),
            fs::read(ext_dir.join("src/probe.blood"))?,
            0o644,
        ),
        (
            "assets/marker.bin".to_owned(),
            fs::read(ext_dir.join("assets/marker.bin"))?,
            0o644,
        ),
    ];
    Ok(bundle_bytes(
        "baku.probe_ext",
        "1.0.0",
        "source",
        2,
        files.as_mut_slice(),
    ))
}

fn actor_scene_blood(manifest: &Path) -> String {
    format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku, baku.BakuExt }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    let _ = baku.ext_load("{}")?
    s.sky(0.2, 0.2, 0.25)?
    let a = s.actor("ExtBox", "baku.probe_ext.eval", [])?
    let _ = a.obj().at(0.0, 0.0, 0.5)?
    a.update()?
    let _ = s.light(baku.point(600.0, 0.2).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot {{ frame: 1u32, name: "Main", camera: baku.camera(45.0).at(0.0, -4.0, 1.5).look_at(0.0, 0.0, 0.5) }})?
}}
"#,
        blood_lit(&path_str(manifest))
    )
}

fn copy_tree_p05(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst).with_context(|| format!("mkdir {}", dst.display()))?;
    fs::set_permissions(dst, fs::Permissions::from_mode(0o700))?;
    for entry in fs::read_dir(src).with_context(|| format!("readdir {}", src.display()))? {
        let entry = entry?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        let meta = fs::symlink_metadata(&from)?;
        if meta.is_dir() {
            copy_tree_p05(&from, &to)?;
        } else if meta.is_file() {
            fs::copy(&from, &to).with_context(|| format!("copy {}", from.display()))?;
            let mode = meta.permissions().mode() & 0o777;
            fs::set_permissions(&to, fs::Permissions::from_mode(mode))?;
        } else {
            bail!("unexpected non-regular file {}", from.display());
        }
    }
    Ok(())
}

fn restore_tree_p05(backup: &Path, dst: &Path) -> Result<()> {
    if dst.exists() {
        fs::remove_dir_all(dst).with_context(|| format!("remove {}", dst.display()))?;
    }
    copy_tree_p05(backup, dst)
}

fn render_sequence_cli(
    sb: &Sandbox,
    session: &str,
    out: &Path,
    worker: &str,
    extra: &[&str],
    prop: &str,
) -> CmdOut {
    let mut cmd = sb.ba_cmd();
    cmd.arg("--session")
        .arg(session)
        .arg("render.sequence")
        .arg("--out_dir")
        .arg(out)
        .arg("--frames")
        .arg("1,2")
        .args([
            "--engine",
            "CYCLES",
            "--device",
            "CPU",
            "--width",
            "128",
            "--height",
            "128",
            "--samples",
            "1",
            "--farm-calibration",
            "off",
        ])
        .arg("--worker")
        .arg(worker)
        .args(extra);
    run_command(cmd, None, FRAME_WAIT)
        .unwrap_or_else(|e| panic!("{prop}: spawn render.sequence: {e:#}"))
}

fn expect_missing_ext(out: &CmdOut, prop: &str, needles: &[&str]) -> Value {
    let env = err_envelope_code(out, prop, "INVALID_STATE", 5);
    assert_eq!(
        env.pointer("/error/details/reason").and_then(Value::as_str),
        Some("missing_extension"),
        "{prop}: expected missing_extension detail: {env}"
    );
    let msg = env
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    for needle in needles {
        assert!(
            msg.contains(needle),
            "{prop}: error message missing {needle:?}: {env}"
        );
    }
    env
}

fn job_lane_verified(job: &Value, worker_id: &str) -> Option<u64> {
    job.get("lanes")
        .and_then(Value::as_array)
        .and_then(|lanes| {
            lanes.iter().find_map(|lane| {
                (lane.get("id").and_then(Value::as_str) == Some(worker_id))
                    .then(|| lane.get("verified").and_then(Value::as_u64).unwrap_or(0))
            })
        })
}

fn wait_complete_jobs(home: &FarmNode, session: &str, min_count: usize, prop: &str) -> Vec<Value> {
    let session_owned = session.to_owned();
    let status = home
        .wait_status(
            BOOT_WAIT,
            &format!("{prop}: {min_count} complete job(s) for session {session_owned}"),
            |st| {
                let Some(jobs) = st.pointer("/farm/jobs").and_then(Value::as_array) else {
                    return false;
                };
                let done = jobs
                    .iter()
                    .filter(|j| {
                        j.get("session").and_then(Value::as_str) == Some(session_owned.as_str())
                            && j.get("stage").and_then(Value::as_str) == Some("complete")
                            && j.get("total")
                                .and_then(Value::as_u64)
                                .is_some_and(|t| t >= 2)
                            && j.get("verified") == j.get("total")
                    })
                    .count();
                done >= min_count
            },
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    status
        .pointer("/farm/jobs")
        .and_then(Value::as_array)
        .map(|jobs| {
            jobs.iter()
                .filter(|j| {
                    j.get("session").and_then(Value::as_str) == Some(session_owned.as_str())
                        && j.get("stage").and_then(Value::as_str) == Some("complete")
                        && j.get("total")
                            .and_then(Value::as_u64)
                            .is_some_and(|t| t >= 2)
                        && j.get("verified") == j.get("total")
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

fn count_complete_jobs(home: &FarmNode, session: &str) -> usize {
    home.status()
        .ok()
        .and_then(|st| {
            st.pointer("/farm/jobs")
                .and_then(Value::as_array)
                .map(|jobs| {
                    jobs.iter()
                        .filter(|j| {
                            j.get("session").and_then(Value::as_str) == Some(session)
                                && j.get("stage").and_then(Value::as_str) == Some("complete")
                        })
                        .count()
                })
        })
        .unwrap_or(0)
}

fn read_frames_p05(out: &Path, frames: &[u32], prop: &str) -> Result<Vec<ImageStats>> {
    let mut stats = Vec::new();
    for &frame in frames {
        let path = out.join(format!("frame_{frame:04}.png"));
        ensure!(
            path.is_file(),
            "{prop}: missing rendered frame {frame} at {}",
            path.display()
        );
        let img =
            read_image(&path).map_err(|e| anyhow!("{prop}: decode {}: {e:#}", path.display()))?;
        ensure!(
            (img.width, img.height) == (FRAME_W, FRAME_H),
            "{prop}: frame {frame} geometry {}x{}",
            img.width,
            img.height
        );
        ensure!(
            img.non_black_frac > 0.05,
            "{prop}: frame {frame} nearly blank (non_black_frac={})",
            img.non_black_frac
        );
        ensure!(
            img.distinct_colors > 2,
            "{prop}: frame {frame} has too few colors ({})",
            img.distinct_colors
        );
        stats.push(img);
    }
    Ok(stats)
}

fn assert_frames_close(
    a: &[ImageStats],
    b: &[ImageStats],
    max_mae: f64,
    max_err: u8,
    prop: &str,
) -> Result<()> {
    ensure!(a.len() == b.len(), "{prop}: frame stats length mismatch");
    for (idx, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let diff = image_diff(x, y)?;
        ensure!(
            diff.mae <= max_mae && diff.max_err <= max_err,
            "{prop}: frame {} differs (mae={:.3}, max_err={}, changed_frac={:.4})",
            idx + 1,
            diff.mae,
            diff.max_err,
            diff.changed_frac
        );
    }
    Ok(())
}

fn render_local_actor_oracle(manifest: &Path, prop: &str) -> Result<Vec<ImageStats>> {
    let sb = Sandbox::new("p05-local-oracle")?;
    let script = actor_scene_blood(manifest);
    let out = sb
        .run_blood("local", &script, &["--no-qa"])?;
    ensure!(
        out.success(),
        "{prop}: local scene author failed:\n{}",
        out.summary()
    );
    let out_dir = sb.path("local_out");
    let cmd_out = sb
        .ba_json(
            "local",
            "render.sequence",
            &json!({
                "out_dir": path_str(&out_dir),
                "frames": [1, 2],
                "width": FRAME_W,
                "height": FRAME_H,
                "samples": 1,
                "engine": "CYCLES",
                "device": "CPU",
            }),
        )?;
    let res = ok_json(&cmd_out, prop);
    ensure!(
        res["frames_rendered"].as_u64() == Some(2),
        "{prop}: local frames_rendered: {res}"
    );
    read_frames_p05(&out_dir, &[1, 2], prop)
}

// ---------------------------------------------------------------------------
// Parked-session helpers
// ---------------------------------------------------------------------------

fn checkpoint_logical_dir(sb: &Sandbox, session: &str) -> PathBuf {
    sb.runtime_dir
        .join("sessions")
        .join("logical")
        .join(session)
}

fn start_parking_daemon(sb: &Sandbox, session: &str) -> Result<Daemon> {
    // Give the direct daemon its own mode-0700 BLOOD_DB so `program.run` does
    // not collide with the `ws-direct` workspace previously bound by `ba run`.
    let bdb = sb.root.join(format!("bdb-daemon-{session}"));
    mkdir_0700(&bdb)?;
    let opts = DaemonOpts::direct(session)
        .idle_shutdown(1)
        .park_on_idle(true)
        .env("BLOOD_DB", path_str(&bdb));
    Daemon::start_in(sb, opts).map_err(anyhow::Error::from)
}

fn wait_park_and_finish(daemon: &mut Daemon, manifest_path: &Path, prop: &str) -> Result<()> {
    ensure!(
        daemon.wait_exit(Duration::from_secs(20)),
        "{prop}: daemon did not park; log:\n{}",
        daemon.log_text()
    );
    wait_until(
        Duration::from_secs(5),
        Duration::from_millis(20),
        "parked manifest",
        || manifest_path.is_file(),
    )
    .map_err(|e| anyhow!("{prop}: {e:#}"))?;
    daemon.finish().map_err(anyhow::Error::from)
}

fn verify_parked_checkpoint(
    sb: &Sandbox,
    session: &str,
    expected_digest: &str,
    prop: &str,
) -> Result<()> {
    let logical = checkpoint_logical_dir(sb, session);
    let manifest_path = logical.join("manifest.json");
    ensure!(manifest_path.is_file(), "{prop}: parked manifest missing");
    let manifest_meta = fs::symlink_metadata(&manifest_path)?;
    ensure!(
        manifest_meta.permissions().mode() & 0o077 == 0,
        "{prop}: manifest is not owner-private"
    );
    let manifest = read_json(&manifest_path);
    ensure!(
        manifest["format"] == 1,
        "{prop}: manifest format: {manifest}"
    );
    ensure!(
        manifest["state"] == "parked",
        "{prop}: manifest state: {manifest}"
    );
    ensure!(
        manifest["id"].as_str() == Some(session),
        "{prop}: manifest names wrong session: {manifest}"
    );
    let generation = manifest["generation"]
        .as_u64()
        .with_context(|| format!("{prop}: manifest generation missing: {manifest}"))?;
    let checkpoint_rel = manifest["checkpoint"]
        .as_str()
        .with_context(|| format!("{prop}: manifest checkpoint missing: {manifest}"))?;
    ensure!(
        checkpoint_rel == format!("checkpoints/{generation}"),
        "{prop}: unexpected checkpoint reference {checkpoint_rel:?}"
    );
    let checkpoint_dir = logical.join(checkpoint_rel);
    let files = manifest["files"]
        .as_array()
        .with_context(|| format!("{prop}: manifest files missing: {manifest}"))?;
    ensure!(!files.is_empty(), "{prop}: manifest files empty");
    let mut total = 0u64;
    let mut saw_scene = false;
    let mut saw_state = false;
    let mut saw_libraries = false;
    for entry in files {
        let rel = entry["path"]
            .as_str()
            .with_context(|| format!("{prop}: manifest entry without path: {entry}"))?;
        ensure!(
            !rel.is_empty()
                && !rel.starts_with('/')
                && !rel
                    .split('/')
                    .any(|part| part.is_empty() || part == "." || part == ".."),
            "{prop}: unsafe checkpoint path {rel:?}"
        );
        if rel == "scene.blend" {
            saw_scene = true;
        }
        if rel == "state.json" {
            saw_state = true;
        }
        let file = checkpoint_dir.join(rel);
        let meta = fs::symlink_metadata(&file)
            .with_context(|| format!("{prop}: stat {}", file.display()))?;
        ensure!(
            meta.is_file(),
            "{prop}: checkpoint entry is not a file: {}",
            file.display()
        );
        ensure!(
            meta.permissions().mode() & 0o077 == 0,
            "{prop}: checkpoint file is not owner-private: {}",
            file.display()
        );
        ensure!(
            meta.len() == entry["size"].as_u64().unwrap_or(u64::MAX),
            "{prop}: size mismatch for {rel}"
        );
        let bytes = fs::read(&file)?;
        let checksum = entry["checksum"].as_str().unwrap_or("");
        ensure!(
            checksum == format!("{:016x}", fnv1a64(&bytes)),
            "{prop}: checksum mismatch for {rel}"
        );
        if rel == "libraries.blrc" {
            ensure!(
                bytes.len() >= 12,
                "{prop}: libraries.blrc truncated ({} bytes)",
                bytes.len()
            );
            ensure!(
                &bytes[..4] == b"BLRC",
                "{prop}: libraries.blrc magic mismatch"
            );
            let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
            ensure!(version == 1, "{prop}: libraries.blrc version {version}");
            saw_libraries = entry["size"].as_u64().unwrap_or(0) > 12;
        }
        total = total.saturating_add(meta.len());
    }
    ensure!(
        saw_scene && saw_state,
        "{prop}: manifest missing scene.blend or state.json"
    );
    ensure!(
        saw_libraries,
        "{prop}: manifest missing non-empty libraries.blrc sidecar"
    );
    ensure!(
        manifest["total_bytes"].as_u64() == Some(total),
        "{prop}: manifest total_bytes does not match entries"
    );
    let state = read_json(&checkpoint_dir.join("state.json"));
    ensure!(
        state["digest"]["scene"].as_str() == Some(expected_digest),
        "{prop}: checkpoint digest {:?} != {expected_digest}",
        state["digest"]["scene"]
    );
    ensure!(
        state["dirty"].as_bool() == Some(true),
        "{prop}: checkpoint dirty flag: {state}"
    );
    Ok(())
}

fn author_linked_studio(sb: &Sandbox, prop: &str) -> Result<()> {
    let master = sb
        .run_blood("p05_master_author", MASTER_ANIM_BLOOD, &["--no-qa"])?;
    ensure!(
        master.success(),
        "{prop}: master.blend authoring failed:\n{}",
        master.summary()
    );
    let shot = sb
        .run_blood("p05_shot_author", SHOT_STAGE_BLOOD, &["--no-qa"])?;
    ensure!(
        shot.success(),
        "{prop}: shot.blend authoring failed:\n{}",
        shot.summary()
    );
    ensure!(
        sb.work_dir.join("master.blend").is_file() && sb.work_dir.join("shot.blend").is_file(),
        "{prop}: authored master.blend/shot.blend missing in {}",
        sb.work_dir.display()
    );
    Ok(())
}

fn same_abs_path(reported: &str, canonical: &Path) -> bool {
    let path = Path::new(reported);
    path == canonical
        || fs::canonicalize(path)
            .ok()
            .as_deref()
            .is_some_and(|p| p == canonical)
}

fn inspect_hero_locations(client: &mut Client, prop: &str) -> Result<Vec<[f64; 3]>> {
    let scene = client
        .ok(
            "scene.object_inspect",
            json!({"objects": ["Hero"], "frames": [1, 2]}),
        )
        .map_err(anyhow::Error::from)?;
    let frames = scene["frames"]
        .as_array()
        .with_context(|| format!("{prop}: object_inspect missing frames: {scene}"))?;
    let mut out = Vec::new();
    for want in [1i64, 2i64] {
        let row = frames
            .iter()
            .find(|r| r["frame"].as_i64() == Some(want))
            .with_context(|| format!("{prop}: missing frame {want} in {scene}"))?;
        let obj = row["objects"]
            .as_array()
            .and_then(|rows| rows.iter().find(|r| r["name"].as_str() == Some("Hero")))
            .with_context(|| format!("{prop}: Hero missing at frame {want}: {scene}"))?;
        let loc = obj["location"]
            .as_array()
            .with_context(|| format!("{prop}: Hero location missing: {obj}"))?;
        ensure!(loc.len() == 3, "{prop}: Hero location length: {obj}");
        out.push([
            loc[0].as_f64().context("location[0]")?,
            loc[1].as_f64().context("location[1]")?,
            loc[2].as_f64().context("location[2]")?,
        ]);
    }
    Ok(out)
}

fn assert_locations_close(a: &[[f64; 3]], b: &[[f64; 3]], prop: &str) -> Result<()> {
    ensure!(a.len() == b.len(), "{prop}: location length mismatch");
    for (row_a, row_b) in a.iter().zip(b.iter()) {
        for (x, y) in row_a.iter().zip(row_b.iter()) {
            ensure!(
                (*x - *y).abs() < 1e-6,
                "{prop}: restored location {row_b:?} != baseline {row_a:?}"
            );
        }
    }
    Ok(())
}

fn open_linked_override_session(
    client: &mut Client,
    shot: &Path,
    master: &Path,
    prop: &str,
) -> Result<(String, Vec<[f64; 3]>)> {
    client
        .ok("session.reset", json!({}))
        .map_err(anyhow::Error::from)?;
    client
        .ok("session.open", json!({"path": path_str(shot)}))
        .map_err(anyhow::Error::from)?;
    let loaded = client
        .ok(
            "asset.load",
            json!({
                "path": path_str(master),
                "link": true,
                "override": true,
                "relative": true,
                "datablocks": {"objects": ["Hero"]},
            }),
        )
        .map_err(anyhow::Error::from)?;
    ensure!(
        loaded["loaded_count"].as_u64().is_some_and(|n| n >= 1),
        "{prop}: asset.load loaded nothing: {loaded}"
    );
    ensure!(
        loaded["override"].as_bool() == Some(true),
        "{prop}: asset.load override flag: {loaded}"
    );
    let canonical_master =
        fs::canonicalize(master).with_context(|| format!("canonicalize {}", master.display()))?;
    let libs = loaded["libraries"].as_array().cloned().unwrap_or_default();
    ensure!(
        libs.iter().any(|v| v
            .as_str()
            .is_some_and(|s| same_abs_path(s, &canonical_master))),
        "{prop}: asset.load libraries missing {}: {libs:?}",
        master.display()
    );
    let run = client
        .ok(
            "program.run",
            json!({"code": OVERRIDE_RED_BLOOD, "include_qa": false}),
        )
        .map_err(anyhow::Error::from)?;
    ensure!(
        run["ok"] == json!(true),
        "{prop}: override program.run failed: {run}"
    );
    let scene = client
        .ok("scene.inspect", json!({"detail": true}))
        .map_err(anyhow::Error::from)?;
    let scene_libs = scene["libraries"].as_array().cloned().unwrap_or_default();
    ensure!(
        scene_libs.iter().any(|v| {
            v.as_str().is_some_and(|s| {
                same_abs_path(s, &canonical_master)
                    || s.strip_prefix("//").is_some_and(|rel| {
                        shot.parent().is_some_and(|dir| {
                            same_abs_path(&path_str(&dir.join(rel)), &canonical_master)
                        })
                    })
            })
        }),
        "{prop}: scene.inspect libraries missing master: {scene_libs:?}"
    );
    ensure!(
        scene["actions"].as_array().is_some_and(|a| !a.is_empty()),
        "{prop}: scene.inspect actions empty: {scene}"
    );
    let locs = inspect_hero_locations(client, prop)?;
    ensure!(
        (locs[0][0] + 0.45).abs() < 0.05 && (locs[1][0] - 0.45).abs() < 0.05,
        "{prop}: Hero keyed locations unexpected: {locs:?}"
    );
    ensure!(
        (locs[1][0] - locs[0][0]).abs() > 0.5,
        "{prop}: Hero action did not animate across frames: {locs:?}"
    );
    let info = client
        .ok("session.info", json!({"digest": true}))
        .map_err(anyhow::Error::from)?;
    ensure!(
        info["dirty"].as_bool() == Some(true),
        "{prop}: session not dirty after override: {info}"
    );
    let digest = info["digest"]["scene"].as_str().unwrap_or("").to_owned();
    ensure!(
        digest.len() == 16 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
        "{prop}: invalid digest: {info}"
    );
    Ok((digest, locs))
}

fn render_sequence_params(out_dir: &Path, worker_id: &str) -> Value {
    json!({
        "out_dir": path_str(out_dir),
        "frames": [1, 2],
        "engine": "CYCLES",
        "device": "CPU",
        "width": FRAME_W,
        "height": FRAME_H,
        "samples": 1,
        "farm_calibration": "off",
        "worker": worker_id,
    })
}

fn rpc_render_sequence(client: &mut Client, out_dir: &Path, worker_id: &str) -> Result<Value> {
    client
        .ok(
            "render.sequence",
            render_sequence_params(out_dir, worker_id),
        )
        .map_err(anyhow::Error::from)
}

fn render_expect_invalid_state(
    client: &mut Client,
    out_dir: &Path,
    worker_id: &str,
    prop: &str,
) -> Result<ErrorBody> {
    let reply = client
        .call(
            "render.sequence",
            render_sequence_params(out_dir, worker_id),
        )
        .map_err(anyhow::Error::from)?;
    let Some(err) = reply.error else {
        bail!(
            "{prop}: render.sequence unexpectedly succeeded: {}",
            reply.result
        );
    };
    ensure!(
        err.code == ErrorCode::InvalidState,
        "{prop}: expected INVALID_STATE, got {}: {}",
        err.code,
        err.message
    );
    Ok(err)
}

// ---------------------------------------------------------------------------
// Test 1: same-id/same-version rebuilt extension re-keys worker by full BLAKE3
// ---------------------------------------------------------------------------

/// Same extension id/version rebuilt with different source (and asset-only
/// mutation) must re-key the warm worker by full bundle BLAKE3 and execute the
/// new bundle instead of a worker-preinstalled same-version copy.
#[test]
fn p_bb_24d_05_same_version_rebuilt_ext_rekeys_by_blake3() {
    let prop = "P-BB-24D-05";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    let blood = require_blood(prop);
    let mut cluster = FarmCluster::new("p05-ext-rekey", 1).expect("cluster");
    let home_ext = cluster.home.sb.root.join("home_ext");
    write_probe_actor_source(&home_ext, "0.5", "0.5", b"BAKU_EXT_ASSET_V1")
        .expect("write actor ext v1");
    compile_ext(
        &blood,
        &home_ext,
        &cluster.home.sb.blood_cache,
        "probe_ext",
        "probe_ext",
    )
    .expect("compile actor ext v1");
    let v1_hash = blake3::hash(&pack_actor_binary_bundle(&home_ext).expect("pack v1"))
        .to_hex()
        .to_string();

    // Preinstall the exact v1 build on worker W0 through its extension search dir.
    let worker_exts = cluster.workers[0].sb.root.join("exts");
    fs::create_dir_all(&worker_exts).expect("mkdir worker exts");
    copy_tree_p05(&home_ext, &worker_exts.join("baku.probe_ext")).expect("copy v1 to worker");
    let worker_exts_s = path_str(&worker_exts);
    cluster.workers[0]
        .sb
        .extra_env
        .push(("BA_EXTENSIONS_DIR".into(), worker_exts_s));

    let cfg = cluster.home.sb.root.join("farm-extensions.toml");
    let cfg_s = path_str(&cfg);
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_EXT_CONFIG".into(), cfg_s.clone()));
    cluster.workers[0]
        .sb
        .extra_env
        .push(("BAKU_FARM_EXT_CONFIG".into(), cfg_s));
    let home_ext_s = path_str(&home_ext);
    let add = cluster
        .home
        .sb
        .ba(&[
            "farm",
            "ext",
            "add",
            "baku.probe_ext",
            "--source",
            &home_ext_s,
        ])
        .expect("farm ext add");
    add.assert_ok(prop);

    cluster.pair_all("shot", BOOT_WAIT).expect("pair worker");
    let wid = cluster.worker_ids[0].clone();
    let manifest = home_ext.join("extension.toml");
    install_scene(
        &cluster.home.sb,
        "shot",
        prop,
        &actor_scene_blood(&manifest),
    );

    let out_v1 = cluster.home.sb.path("out_v1");
    let rendered_v1 = render_sequence_cli(&cluster.home.sb, "shot", &out_v1, &wid, &[], prop);
    rendered_v1.assert_ok(prop);
    let frames_v1 = read_frames_p05(&out_v1, &[1, 2], prop).expect("v1 frames");
    let jobs_v1 = wait_complete_jobs(&cluster.home, "shot", 1, prop);
    assert!(
        jobs_v1
            .iter()
            .all(|j| job_lane_verified(j, &wid).is_some_and(|v| v >= 2)),
        "{prop}: v1 worker lane did not verify: {jobs_v1:?}"
    );

    // Same id and version, new geometry: rebuilt bundle has a new full-bundle BLAKE3.
    write_probe_actor_source(&home_ext, "0.25", "0.25", b"BAKU_EXT_ASSET_V2")
        .expect("write actor ext v2");
    compile_ext(
        &blood,
        &home_ext,
        &cluster.home.sb.blood_cache,
        "probe_ext",
        "probe_ext",
    )
    .expect("compile actor ext v2");
    let v2_hash = blake3::hash(&pack_actor_binary_bundle(&home_ext).expect("pack v2"))
        .to_hex()
        .to_string();
    assert_ne!(
        v1_hash, v2_hash,
        "{prop}: rebuilt v2 bundle hash must change"
    );
    assert!(
        find_files_containing(&cluster.workers[0].sb.state_dir, b"BAKU_EXT_ASSET_V2").is_empty(),
        "{prop}: v2 marker appeared on worker before transfer"
    );

    cluster.pair_all("shot2", BOOT_WAIT).expect("pair shot2");
    install_scene(
        &cluster.home.sb,
        "shot2",
        prop,
        &actor_scene_blood(&manifest),
    );
    let out_v2 = cluster.home.sb.path("out_v2");
    let rendered_v2 = render_sequence_cli(&cluster.home.sb, "shot2", &out_v2, &wid, &[], prop);
    rendered_v2.assert_ok(prop);
    let frames_v2 = read_frames_p05(&out_v2, &[1, 2], prop).expect("v2 frames");
    for (idx, (a, b)) in frames_v1.iter().zip(frames_v2.iter()).enumerate() {
        let diff = image_diff(a, b).expect("v1/v2 diff");
        assert!(
            diff.changed_frac > 0.01 || diff.mae > 0.5,
            "{prop}: frame {} identical after same-version rebuild (changed_frac={}, mae={})",
            idx + 1,
            diff.changed_frac,
            diff.mae
        );
    }
    let oracle_b = render_local_actor_oracle(&manifest, prop).expect("local oracle B");
    assert_frames_close(&frames_v2, &oracle_b, 1.0, 32, prop).expect("v2 farm vs local");
    let v2_matches = find_files_containing(&cluster.workers[0].sb.state_dir, b"BAKU_EXT_ASSET_V2");
    assert!(
        !v2_matches.is_empty(),
        "{prop}: v2 asset marker never arrived in worker state"
    );
    assert!(
        find_files_containing(&cluster.workers[0].sb.state_dir, b"BAKU_EXT_ASSET_V3").is_empty(),
        "{prop}: v3 marker present before v3 transfer"
    );
    let v2_snapshot: Vec<(PathBuf, Vec<u8>)> = v2_matches
        .iter()
        .map(|p| {
            (
                p.clone(),
                fs::read(p).unwrap_or_else(|e| panic!("{prop}: read {}: {e}", p.display())),
            )
        })
        .collect();
    let jobs_v2 = wait_complete_jobs(&cluster.home, "shot2", 1, prop);
    assert!(
        jobs_v2
            .iter()
            .all(|j| job_lane_verified(j, &wid).is_some_and(|v| v >= 2)),
        "{prop}: v2 worker lane did not verify: {jobs_v2:?}"
    );

    // Asset-only mutation keeps the same manifest/source/version and must re-key too.
    fs::write(home_ext.join("assets/marker.bin"), b"BAKU_EXT_ASSET_V3").expect("write asset v3");
    let v3_hash = blake3::hash(&pack_actor_binary_bundle(&home_ext).expect("pack v3"))
        .to_hex()
        .to_string();
    assert_ne!(
        v2_hash, v3_hash,
        "{prop}: asset-only mutation must change bundle hash"
    );
    assert_ne!(v1_hash, v3_hash, "{prop}: asset-only hash collides with v1");

    cluster.pair_all("shot3", BOOT_WAIT).expect("pair shot3");
    install_scene(
        &cluster.home.sb,
        "shot3",
        prop,
        &actor_scene_blood(&manifest),
    );
    let out_v3 = cluster.home.sb.path("out_v3");
    let rendered_v3 = render_sequence_cli(&cluster.home.sb, "shot3", &out_v3, &wid, &[], prop);
    rendered_v3.assert_ok(prop);
    let frames_v3 = read_frames_p05(&out_v3, &[1, 2], prop).expect("v3 frames");
    assert_frames_close(&frames_v2, &frames_v3, 0.5, 2, prop).expect("v3 pixels unchanged");
    assert!(
        !find_files_containing(&cluster.workers[0].sb.state_dir, b"BAKU_EXT_ASSET_V3").is_empty(),
        "{prop}: v3 asset marker never arrived in worker state"
    );
    for (path, bytes) in &v2_snapshot {
        let now = fs::read(path)
            .unwrap_or_else(|e| panic!("{prop}: old cache {} removed: {e}", path.display()));
        assert_eq!(
            &now,
            bytes,
            "{prop}: old v2 worker cache {} was mutated",
            path.display()
        );
    }
    let jobs_v3 = wait_complete_jobs(&cluster.home, "shot3", 1, prop);
    assert!(
        jobs_v3
            .iter()
            .all(|j| job_lane_verified(j, &wid).is_some_and(|v| v >= 2)),
        "{prop}: v3 worker lane did not verify: {jobs_v3:?}"
    );
}

// ---------------------------------------------------------------------------
// Test 2: URL extension 404, digest mismatch, SSRF refusal, clean retries
// ---------------------------------------------------------------------------

/// Worker-side URL extension fetches fail cleanly on HTTP 404, digest mismatch,
/// and loopback refusal, leaving no frames or cached bad bytes; retrying the
/// same URL/pin after the server flips to authentic bytes succeeds.
#[test]
fn p_bb_24d_05_url_ext_404_digest_mismatch_and_clean_retry() {
    let prop = "P-BB-24D-05";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    let blood = require_blood(prop);
    let mut cluster = FarmCluster::new("p05-ext-url", 2).expect("cluster");
    let ext_dir = cluster.home.sb.root.join("probe_ext");
    write_probe_actor_source(&ext_dir, "0.5", "0.5", b"BAKU_EXT_ASSET_OK")
        .expect("write probe ext");
    compile_ext(
        &blood,
        &ext_dir,
        &cluster.home.sb.blood_cache,
        "probe_ext",
        "probe_ext",
    )
    .expect("compile probe ext");
    let good_bundle = pack_actor_source_bundle(&ext_dir).expect("pack source bundle");
    let good_hash = blake3::hash(&good_bundle).to_hex().to_string();

    let missing_mode = Arc::new(AtomicU8::new(0));
    let wrong_mode = Arc::new(AtomicU8::new(0));
    let good_body = good_bundle.clone();
    let good_body_good = good_body.clone();
    let missing_mode_srv = Arc::clone(&missing_mode);
    let wrong_mode_srv = Arc::clone(&wrong_mode);
    let server = MockHttpServer::start(move |req| {
        if req.method != "GET" {
            return HttpAction::Reply(HttpResponse::empty(404));
        }
        match req.path.as_str() {
            "/missing.baext" => {
                if missing_mode_srv.load(Ordering::Acquire) == 0 {
                    HttpAction::Reply(HttpResponse::empty(404))
                } else {
                    HttpAction::Reply(HttpResponse::bytes(
                        200,
                        "application/octet-stream",
                        good_body.clone(),
                    ))
                }
            }
            "/wrong.baext" => {
                if wrong_mode_srv.load(Ordering::Acquire) == 0 {
                    let mut corrupted = good_body_good.clone();
                    corrupted.push(b'X');
                    HttpAction::Reply(HttpResponse::bytes(
                        200,
                        "application/octet-stream",
                        corrupted,
                    ))
                } else {
                    HttpAction::Reply(HttpResponse::bytes(
                        200,
                        "application/octet-stream",
                        good_body_good.clone(),
                    ))
                }
            }
            "/good.baext" => HttpAction::Reply(HttpResponse::bytes(
                200,
                "application/octet-stream",
                good_body_good.clone(),
            )),
            _ => HttpAction::Reply(HttpResponse::empty(404)),
        }
    })
    .expect("mock http server");

    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_EXT_ALLOW_LOOPBACK".into(), "1".into()));
    cluster.workers[0]
        .sb
        .extra_env
        .push(("BAKU_EXT_ALLOW_LOOPBACK".into(), "1".into()));
    cluster.pair_all("shot", BOOT_WAIT).expect("pair workers");
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let manifest = ext_dir.join("extension.toml");
    install_scene(
        &cluster.home.sb,
        "shot",
        prop,
        &actor_scene_blood(&manifest),
    );

    let oracle = render_local_actor_oracle(&manifest, prop).expect("local oracle");

    let missing_url = format!("{}/missing.baext#blake3={good_hash}", server.url());
    let missing_flag = format!("baku.probe_ext={missing_url}");
    let out_404 = cluster.home.sb.path("out_404");
    let first_404 = render_sequence_cli(
        &cluster.home.sb,
        "shot",
        &out_404,
        &wid0,
        &["--ext-source", missing_flag.as_str()],
        prop,
    );
    let _ = expect_missing_ext(&first_404, prop, &["HTTP status 404", "/missing.baext"]);
    assert!(
        snapshot_pngs(&out_404).is_empty(),
        "{prop}: 404 failure wrote frames"
    );
    assert_eq!(
        count_complete_jobs(&cluster.home, "shot"),
        0,
        "{prop}: 404 failure created a complete job"
    );
    let missing_hits = server
        .requests()
        .iter()
        .filter(|r| r.path == "/missing.baext")
        .count();
    assert!(
        missing_hits >= 1,
        "{prop}: worker never requested /missing.baext"
    );

    missing_mode.store(1, Ordering::Release);
    let out_retry_404 = cluster.home.sb.path("out_retry_404");
    let retry_404 = render_sequence_cli(
        &cluster.home.sb,
        "shot",
        &out_retry_404,
        &wid0,
        &["--ext-source", missing_flag.as_str()],
        prop,
    );
    retry_404.assert_ok(prop);
    let retry_frames = read_frames_p05(&out_retry_404, &[1, 2], prop).expect("retry frames");
    assert_frames_close(&retry_frames, &oracle, 1.0, 32, prop).expect("retry vs oracle");
    let missing_hits_after = server
        .requests()
        .iter()
        .filter(|r| r.path == "/missing.baext")
        .count();
    assert!(
        missing_hits_after > missing_hits,
        "{prop}: retry did not refetch /missing.baext (before={missing_hits}, after={missing_hits_after})"
    );
    assert_eq!(
        wait_complete_jobs(&cluster.home, "shot", 1, prop).len(),
        1,
        "{prop}: 404 retry did not record one complete job"
    );

    let wrong_url = format!("{}/wrong.baext#blake3={good_hash}", server.url());
    let wrong_flag = format!("baku.probe_ext={wrong_url}");
    let out_wrong = cluster.home.sb.path("out_wrong");
    let first_wrong = render_sequence_cli(
        &cluster.home.sb,
        "shot",
        &out_wrong,
        &wid0,
        &["--ext-source", wrong_flag.as_str()],
        prop,
    );
    let _ = expect_missing_ext(
        &first_wrong,
        prop,
        &["blake3 digest mismatch", "/wrong.baext"],
    );
    assert!(
        snapshot_pngs(&out_wrong).is_empty(),
        "{prop}: digest mismatch wrote frames"
    );
    assert_eq!(
        count_complete_jobs(&cluster.home, "shot"),
        1,
        "{prop}: digest mismatch created a complete job"
    );
    let wrong_hits = server
        .requests()
        .iter()
        .filter(|r| r.path == "/wrong.baext")
        .count();
    assert!(
        wrong_hits >= 1,
        "{prop}: worker never requested /wrong.baext"
    );

    wrong_mode.store(1, Ordering::Release);
    let out_retry_wrong = cluster.home.sb.path("out_retry_wrong");
    let retry_wrong = render_sequence_cli(
        &cluster.home.sb,
        "shot",
        &out_retry_wrong,
        &wid0,
        &["--ext-source", wrong_flag.as_str()],
        prop,
    );
    retry_wrong.assert_ok(prop);
    let retry_wrong_frames =
        read_frames_p05(&out_retry_wrong, &[1, 2], prop).expect("retry wrong frames");
    assert_frames_close(&retry_wrong_frames, &oracle, 1.0, 32, prop)
        .expect("digest retry vs oracle");
    let wrong_hits_after = server
        .requests()
        .iter()
        .filter(|r| r.path == "/wrong.baext")
        .count();
    assert!(
        wrong_hits_after > wrong_hits,
        "{prop}: retry did not refetch /wrong.baext"
    );
    assert_eq!(
        wait_complete_jobs(&cluster.home, "shot", 2, prop).len(),
        2,
        "{prop}: digest retry did not record one complete job"
    );

    let good_url = format!("{}/good.baext#blake3={good_hash}", server.url());
    let good_flag = format!("baku.probe_ext={good_url}");
    let good_hits_before = server
        .requests()
        .iter()
        .filter(|r| r.path == "/good.baext")
        .count();
    let out_ssrf = cluster.home.sb.path("out_ssrf");
    let ssrf = render_sequence_cli(
        &cluster.home.sb,
        "shot",
        &out_ssrf,
        &wid1,
        &["--ext-source", good_flag.as_str()],
        prop,
    );
    let _ = expect_missing_ext(&ssrf, prop, &["SSRF blocked", "loopback address"]);
    assert!(
        snapshot_pngs(&out_ssrf).is_empty(),
        "{prop}: SSRF refusal wrote frames"
    );
    let good_hits_after = server
        .requests()
        .iter()
        .filter(|r| r.path == "/good.baext")
        .count();
    assert_eq!(
        good_hits_after, good_hits_before,
        "{prop}: SSRF-blocked worker connected to the blocked URL"
    );
    assert_eq!(
        count_complete_jobs(&cluster.home, "shot"),
        2,
        "{prop}: SSRF refusal created a complete job"
    );
}

// ---------------------------------------------------------------------------
// Test 3: multi-MB extension bundle transfer over pinned remote run
// ---------------------------------------------------------------------------

/// A ~5 MiB incompressible extension asset transfers over a pinned remote run
/// without ACK-loss hangs, produces the expected marker output, and is reused
/// from the worker input cache on a warm repeat run.
#[test]
fn p_bb_24d_05_remote_run_multi_mb_ext_transfer() {
    let prop = "P-BB-24D-05";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    let blood = require_blood(prop);
    let cluster = FarmCluster::new("p05-ext-big", 1).expect("cluster");
    let ext_dir = cluster.home.sb.root.join("big_ext");
    write_op_ext(&ext_dir).expect("write op ext");
    compile_ext(
        &blood,
        &ext_dir,
        &cluster.home.sb.blood_cache,
        "probe_ext_op",
        "probe_ext_op",
    )
    .expect("compile op ext");

    const WEIGHTS_LEN: usize = 5 * 1024 * 1024;
    let mut weights = vec![0u8; WEIGHTS_LEN];
    let mut state = 0x517C_C1B7_2722_0A95u64;
    for chunk in weights.as_chunks_mut::<8>().0 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        *chunk = z.to_le_bytes();
    }
    fs::write(ext_dir.join("assets/weights.bin"), &weights).expect("write weights asset");

    cluster.pair_all("s", BOOT_WAIT).expect("pair worker");
    let wid = cluster.worker_ids[0].clone();
    let flag = format!("baku.probe_ext={}", path_str(&ext_dir));
    let args = [
        "--worker",
        wid.as_str(),
        "--ext-source",
        flag.as_str(),
        "--width",
        "128",
        "--height",
        "128",
        "--samples",
        "1",
        "--reset",
        "--no-qa",
    ];

    let out1 = cluster
        .home
        .sb
        .run_blood("s", BIG_EXT_BLOOD, &args)
        .expect("remote run 1");
    let res1 = ok_json(&out1, prop);
    assert_eq!(
        res1["schema"].as_str(),
        Some("baku.run/1"),
        "{prop}: {res1}"
    );
    assert_eq!(res1["ok"].as_bool(), Some(true), "{prop}: {res1}");
    assert_eq!(res1["remote"].as_bool(), Some(true), "{prop}: {res1}");
    assert_eq!(
        res1["seeder"].as_str(),
        Some(wid.as_str()),
        "{prop}: {res1}"
    );
    assert_eq!(
        res1["stdout"].as_str(),
        Some("P05_BIG=BIG_EXT_OK\n"),
        "{prop}: remote stdout: {res1}"
    );
    let artifact = res1["artifact_hash"].as_str().unwrap_or("");
    assert!(
        is_lower_hex(artifact, 64),
        "{prop}: artifact_hash not 64 hex: {res1}"
    );
    assert!(
        res1["logical_bytes"].as_u64().unwrap_or(0) >= WEIGHTS_LEN as u64,
        "{prop}: logical_bytes does not include multi-MB extension: {res1}"
    );
    assert!(
        res1["input_bytes_uploaded"].as_u64().unwrap_or(0) >= WEIGHTS_LEN as u64,
        "{prop}: input_bytes_uploaded below extension size: {res1}"
    );
    assert!(
        res1["input_bundle_bytes"].as_u64().unwrap_or(0) > 0,
        "{prop}: input_bundle_bytes missing: {res1}"
    );
    cluster
        .wait_remote_workers_idle(BOOT_WAIT)
        .unwrap_or_else(|e| panic!("{prop}: worker idle after run 1: {e:#}"));

    let out2 = cluster
        .home
        .sb
        .run_blood("s", BIG_EXT_BLOOD, &args)
        .expect("remote run 2");
    let res2 = ok_json(&out2, prop);
    assert_eq!(res2["ok"].as_bool(), Some(true), "{prop}: warm run: {res2}");
    assert_eq!(
        res2["stdout"].as_str(),
        Some("P05_BIG=BIG_EXT_OK\n"),
        "{prop}: warm stdout: {res2}"
    );
    let up1 = res1["input_bytes_uploaded"].as_u64().unwrap_or(0);
    let up2 = res2["input_bytes_uploaded"].as_u64().unwrap_or(0);
    let hit2 = res2["input_cache_hit_bytes"].as_u64().unwrap_or(0);
    assert!(
        hit2 > 0 || up2 < up1,
        "{prop}: warm run did not reuse cached extension input (hit2={hit2}, up1={up1}, up2={up2})"
    );
    cluster
        .wait_remote_workers_idle(BOOT_WAIT)
        .unwrap_or_else(|e| panic!("{prop}: worker idle after run 2: {e:#}"));
}

// ---------------------------------------------------------------------------
// Test 4: symlink escape in extension source fails closed during packing
// ---------------------------------------------------------------------------

/// Symlinks that escape the extension root (asset, dangling asset, manifest,
/// library) are refused during farm extension packing before any worker job or
/// frame exists, and the outside canary never enters worker/home state.
#[test]
fn p_bb_24d_05_ext_symlink_escape_fails_closed() {
    let prop = "P-BB-24D-05";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    let blood = require_blood(prop);
    let cluster = FarmCluster::new("p05-ext-symlink", 1).expect("cluster");
    let ref_ext = cluster.home.sb.root.join("ref_ext");
    write_probe_actor_source(&ref_ext, "0.5", "0.5", b"BAKU_EXT_ASSET_OK").expect("write ref ext");
    compile_ext(
        &blood,
        &ref_ext,
        &cluster.home.sb.blood_cache,
        "probe_ext",
        "probe_ext",
    )
    .expect("compile ref ext");
    let target = target_triple();
    let lib_name = ext_lib_filename("probe_ext");

    cluster.pair_all("shot", BOOT_WAIT).expect("pair worker");
    let wid = cluster.worker_ids[0].clone();
    let manifest = ref_ext.join("extension.toml");
    install_scene(
        &cluster.home.sb,
        "shot",
        prop,
        &actor_scene_blood(&manifest),
    );

    let outside = cluster.home.sb.root.join("outside");
    fs::create_dir_all(&outside).expect("mkdir outside");
    const CANARY: &[u8] = b"OUTSIDE_SECRET_P05_CANARY_MUST_NOT_ENTER_CACHE";
    let secret = outside.join("secret.bin");
    fs::write(&secret, CANARY).expect("write canary");
    fs::write(outside.join("extension.toml"), PROBE_EXTENSION_TOML).expect("write outside toml");
    let outside_lib_dir = outside.join("lib").join(&target);
    fs::create_dir_all(&outside_lib_dir).expect("mkdir outside lib dir");
    let outside_lib = outside_lib_dir.join(&lib_name);
    fs::copy(
        ref_ext.join("lib").join(&target).join(&lib_name),
        &outside_lib,
    )
    .expect("copy outside lib");

    for kind in 0..4u32 {
        let mut_dir = cluster.home.sb.root.join(format!("mut_{kind}"));
        copy_tree_p05(&ref_ext, &mut_dir).expect("copy mutated ext");
        match kind {
            0 => {
                symlink(&secret, mut_dir.join("assets/leak.bin")).expect("symlink asset leak");
            }
            1 => {
                symlink(
                    outside.join("missing.bin"),
                    mut_dir.join("assets/dangling.bin"),
                )
                .expect("symlink dangling asset");
            }
            2 => {
                fs::remove_file(mut_dir.join("extension.toml")).expect("remove manifest");
                symlink(
                    outside.join("extension.toml"),
                    mut_dir.join("extension.toml"),
                )
                .expect("symlink manifest");
            }
            _ => {
                let lib_path = mut_dir.join("lib").join(&target).join(&lib_name);
                fs::remove_file(&lib_path).expect("remove lib");
                symlink(&outside_lib, &lib_path).expect("symlink lib");
            }
        }
        let flag = format!("baku.probe_ext={}", path_str(&mut_dir));
        let out_dir = cluster.home.sb.path(format!("out_mut_{kind}"));
        let refused = render_sequence_cli(
            &cluster.home.sb,
            "shot",
            &out_dir,
            &wid,
            &["--ext-source", flag.as_str()],
            prop,
        );
        let env = expect_missing_ext(&refused, prop, &["symlink"]);
        let msg = env
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(
            msg.contains("escape") || msg.contains("dangling") || msg.contains("outside"),
            "{prop}: symlink refusal kind {kind} lacks confinement detail: {env}"
        );
        assert!(
            snapshot_pngs(&out_dir).is_empty(),
            "{prop}: symlink refusal kind {kind} wrote frames"
        );
        assert_eq!(
            count_complete_jobs(&cluster.home, "shot"),
            0,
            "{prop}: symlink refusal kind {kind} created a farm job"
        );
        assert_eq!(
            fs::read(&secret).expect("read canary"),
            CANARY,
            "{prop}: outside canary changed for kind {kind}"
        );
    }
    scan_no_secret(
        &[
            &cluster.workers[0].sb.state_dir,
            &cluster.home.sb.state_dir,
            &cluster.workers[0].sb.tmp_dir,
            &cluster.home.sb.tmp_dir,
        ],
        &[CANARY],
        &[],
        prop,
    );
}

// ---------------------------------------------------------------------------
// Test 5: parked linked-master scene renders deterministically on a farm worker
// ---------------------------------------------------------------------------

/// A linked master with an animation action plus a shot-level material override
/// parks and wakes three consecutive times with the same scene digest and
/// renders pixel-identical animated frames on the paired worker after each wake.
#[test]
fn p_bb_24d_05_parked_linked_scene_farm_render_deterministic() {
    let prop = "P-BB-24D-05";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let mut cluster = FarmCluster::new("p05-park", 1).expect("cluster");
    let studio = cluster.home.sb.work_dir.clone();
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_ASSET_ROOT".into(), path_str(&studio)));
    author_linked_studio(&cluster.home.sb, prop).expect("author linked studio");
    let master = studio.join("master.blend");
    let shot = studio.join("shot.blend");
    cluster.pair_all("parked", BOOT_WAIT).expect("pair worker");
    let wid = cluster.worker_ids[0].clone();
    let manifest_path = checkpoint_logical_dir(&cluster.home.sb, "parked").join("manifest.json");

    let out_base = cluster.home.sb.path("out_base");
    let mut daemon = start_parking_daemon(&cluster.home.sb, "parked").expect("start parked daemon");
    let mut client = daemon
        .client()
        .map_err(anyhow::Error::from)
        .expect("client");
    let (_, base_locs) =
        open_linked_override_session(&mut client, &shot, &master, prop).expect("session setup");
    let base_val = rpc_render_sequence(&mut client, &out_base, &wid).expect("baseline render");
    assert_eq!(
        base_val["frames_rendered"].as_u64(),
        Some(2),
        "{prop}: baseline frames_rendered: {base_val}"
    );
    let base_frames = read_frames_p05(&out_base, &[1, 2], prop).expect("baseline frames");
    let anim = image_diff(&base_frames[0], &base_frames[1]).expect("baseline animation diff");
    assert!(
        anim.changed_frac > 0.01 || anim.mae > 0.5,
        "{prop}: baseline animation did not change pixels (changed_frac={}, mae={})",
        anim.changed_frac,
        anim.mae
    );
    for img in &base_frames {
        let roi = img.roi_mean(24, 24, 104, 104);
        assert!(
            roi[0] > roi[1] * 1.2 && roi[0] > roi[2] * 1.2 && roi[0] > 5.0,
            "{prop}: override material not red-dominant (roi {:.1},{:.1},{:.1})",
            roi[0],
            roi[1],
            roi[2]
        );
    }
    let post_info = client
        .ok("session.info", json!({"digest": true}))
        .map_err(anyhow::Error::from)
        .expect("post-baseline info");
    let digest = post_info["digest"]["scene"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    assert!(
        is_lower_hex(&digest, 16),
        "{prop}: post-baseline digest invalid: {post_info}"
    );
    drop(client);
    wait_park_and_finish(&mut daemon, &manifest_path, prop).expect("baseline park");
    verify_parked_checkpoint(&cluster.home.sb, "parked", &digest, prop)
        .expect("baseline checkpoint");

    for cycle in 0..3u32 {
        let out_cycle = cluster.home.sb.path(format!("out_cycle_{cycle}"));
        let mut daemon =
            start_parking_daemon(&cluster.home.sb, "parked").expect("start wake daemon");
        assert!(
            !manifest_path.exists(),
            "{prop}: wake cycle {cycle} did not consume manifest"
        );
        let mut client = daemon
            .client()
            .map_err(anyhow::Error::from)
            .expect("wake client");
        let info = client
            .ok("session.info", json!({"digest": true}))
            .map_err(anyhow::Error::from)
            .expect("wake info");
        assert_eq!(
            info["dirty"].as_bool(),
            Some(true),
            "{prop}: wake cycle {cycle} dirty: {info}"
        );
        assert_eq!(
            info["digest"]["scene"].as_str(),
            Some(digest.as_str()),
            "{prop}: wake cycle {cycle} digest changed: {info}"
        );
        let wake_locs = inspect_hero_locations(&mut client, prop).expect("wake inspect");
        assert_locations_close(&base_locs, &wake_locs, prop).expect("wake locations");
        let rendered =
            rpc_render_sequence(&mut client, &out_cycle, &wid).expect("wake farm render");
        assert_eq!(
            rendered["frames_rendered"].as_u64(),
            Some(2),
            "{prop}: wake cycle {cycle} frames_rendered: {rendered}"
        );
        let cycle_frames = read_frames_p05(&out_cycle, &[1, 2], prop).expect("wake cycle frames");
        assert_frames_close(&base_frames, &cycle_frames, 0.5, 4, prop)
            .unwrap_or_else(|e| panic!("{prop}: wake cycle {cycle}: {e:#}"));
        let cycle_anim = image_diff(&cycle_frames[0], &cycle_frames[1]).expect("wake anim diff");
        assert!(
            cycle_anim.changed_frac > 0.01 || cycle_anim.mae > 0.5,
            "{prop}: wake cycle {cycle} lost animation"
        );
        drop(client);
        wait_park_and_finish(&mut daemon, &manifest_path, prop)
            .unwrap_or_else(|e| panic!("{prop}: wake cycle {cycle} park: {e:#}"));
        verify_parked_checkpoint(&cluster.home.sb, "parked", &digest, prop)
            .unwrap_or_else(|e| panic!("{prop}: wake cycle {cycle} checkpoint: {e:#}"));
    }

    let jobs = wait_complete_jobs(&cluster.home, "parked", 4, prop);
    assert!(
        jobs.len() >= 4,
        "{prop}: expected baseline + 3 wake farm jobs, got {}",
        jobs.len()
    );
    for job in &jobs {
        assert_eq!(
            job["total"].as_u64(),
            Some(2),
            "{prop}: expected 2-frame job: {job}"
        );
        assert!(
            job_lane_verified(job, &wid).is_some_and(|v| v >= 2),
            "{prop}: worker lane did not verify both frames: {job}"
        );
    }
}

// ---------------------------------------------------------------------------
// Test 6: PBT — master mutation while parked
// ---------------------------------------------------------------------------

/// PBT over master state while parked: wake always restores from parked bytes
/// with the exact digest and animation; unchanged master renders pixel-equal to
/// baseline, while edited or deleted master makes farm render refuse stale with
/// zero frames and zero new farm jobs, and the session re-parks cleanly.
#[test]
fn p_bb_24d_05_pbt_parked_linked_master_mutation_while_parked() {
    let prop = "P-BB-24D-05";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let mut cluster = FarmCluster::new("p05-park-mut", 1).expect("cluster");
    let studio = cluster.home.sb.work_dir.clone();
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_ASSET_ROOT".into(), path_str(&studio)));
    author_linked_studio(&cluster.home.sb, prop).expect("author linked studio");
    let master = studio.join("master.blend");
    let shot = studio.join("shot.blend");
    cluster
        .pair_all("parkedmut", BOOT_WAIT)
        .expect("pair worker");
    let wid = cluster.worker_ids[0].clone();
    let logical = checkpoint_logical_dir(&cluster.home.sb, "parkedmut");
    let manifest_path = logical.join("manifest.json");
    let out_base = cluster.home.sb.path("pbt_base");
    let mut base_daemon =
        start_parking_daemon(&cluster.home.sb, "parkedmut").expect("start base daemon");
    let mut base_client = base_daemon
        .client()
        .map_err(anyhow::Error::from)
        .expect("base client");
    let (_, base_locs) = open_linked_override_session(&mut base_client, &shot, &master, prop)
        .expect("session setup");
    let base_val = rpc_render_sequence(&mut base_client, &out_base, &wid).expect("baseline render");
    assert_eq!(
        base_val["frames_rendered"].as_u64(),
        Some(2),
        "{prop}: baseline frames_rendered: {base_val}"
    );
    let _ = wait_complete_jobs(&cluster.home, "parkedmut", 1, prop);
    let base_frames = read_frames_p05(&out_base, &[1, 2], prop).expect("baseline frames");
    let post_info = base_client
        .ok("session.info", json!({"digest": true}))
        .map_err(anyhow::Error::from)
        .expect("post-baseline info");
    let parked_digest = post_info["digest"]["scene"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    assert!(
        is_lower_hex(&parked_digest, 16),
        "{prop}: post-baseline digest invalid: {post_info}"
    );
    drop(base_client);
    wait_park_and_finish(&mut base_daemon, &manifest_path, prop).expect("base park");
    verify_parked_checkpoint(&cluster.home.sb, "parkedmut", &parked_digest, prop)
        .expect("base checkpoint");
    let backup = cluster.home.sb.path("backup_logical");
    copy_tree_p05(&logical, &backup).expect("backup logical");
    let original_master = fs::read(&master).expect("read master bytes");

    let mut trial = 0u32;
    bb_property(
        "P-BB-24D-05",
        3,
        gens::u8_range(0..=2),
        |_cx, kind| -> Result<(), String> {
            let idx = trial;
            trial += 1;
            let run = || -> Result<()> {
                restore_tree_p05(&backup, &logical)?;
                fs::write(&master, &original_master)?;
                match kind {
                    0 => {}
                    1 => {
                        let mut edited = original_master.clone();
                        edited.push(0);
                        fs::write(&master, edited)?;
                    }
                    _ => {
                        fs::remove_file(&master)?;
                    }
                }
                let jobs_before = farm_job_ids(&cluster.home);
                let out_dir = cluster.home.sb.path(format!("pbt_out_{idx}"));
                let mut daemon = start_parking_daemon(&cluster.home.sb, "parkedmut")
                    .map_err(|e| anyhow!("{prop}: trial {idx} wake failed: {e:#}"))?;
                ensure!(
                    !manifest_path.exists(),
                    "{prop}: trial {idx} wake did not consume manifest"
                );
                let mut client = daemon.client().map_err(anyhow::Error::from)?;
                let info = client
                    .ok("session.info", json!({"digest": true}))
                    .map_err(anyhow::Error::from)?;
                ensure!(
                    info["digest"]["scene"].as_str() == Some(parked_digest.as_str()),
                    "{prop}: trial {idx} wake digest changed: {info}"
                );
                ensure!(
                    info["dirty"].as_bool() == Some(true),
                    "{prop}: trial {idx} wake not dirty: {info}"
                );
                let wake_locs = inspect_hero_locations(&mut client, prop)?;
                assert_locations_close(&base_locs, &wake_locs, prop)?;
                if kind == 0 {
                    let rendered = rpc_render_sequence(&mut client, &out_dir, &wid)?;
                    ensure!(
                        rendered["frames_rendered"].as_u64() == Some(2),
                        "{prop}: trial {idx} frames_rendered: {rendered}"
                    );
                    let frames = read_frames_p05(&out_dir, &[1, 2], prop)?;
                    assert_frames_close(&base_frames, &frames, 0.5, 4, prop)
                        .map_err(|e| anyhow!("{prop}: trial {idx} unchanged render: {e:#}"))?;
                    let new_job = wait_new_complete_job(
                        &cluster.home,
                        "parkedmut",
                        &jobs_before,
                        Duration::from_secs(20),
                        prop,
                    );
                    ensure!(
                        new_job["verified"] == new_job["total"]
                            && new_job["total"].as_u64() == Some(2),
                        "{prop}: trial {idx} job counters: {new_job}"
                    );
                    ensure!(
                        job_lane_verified(&new_job, &wid).is_some_and(|v| v >= 2),
                        "{prop}: trial {idx} lane not verified: {new_job}"
                    );
                } else {
                    let err = render_expect_invalid_state(&mut client, &out_dir, &wid, prop)?;
                    ensure!(
                        err.message
                            .contains("linked library changed or missing; reopen the shot"),
                        "{prop}: trial {idx} refusal message: {}",
                        err.message
                    );
                    let details = err
                        .details
                        .as_ref()
                        .with_context(|| format!("{prop}: trial {idx} missing refusal details"))?;
                    let inputs = details["inputs"]
                        .as_array()
                        .with_context(|| format!("{prop}: trial {idx} missing details.inputs"))?;
                    ensure!(
                        inputs.iter().any(|row| {
                            row["path"]
                                .as_str()
                                .is_some_and(|p| Path::new(p).ends_with("master.blend"))
                                && row["reason"].as_str().is_some_and(|r| {
                                    r.contains("linked library changed or missing")
                                })
                        }),
                        "{prop}: trial {idx} details.inputs missing master receipt: {details}"
                    );
                    ensure!(
                        snapshot_pngs(&out_dir).is_empty(),
                        "{prop}: trial {idx} stale-master render wrote frames"
                    );
                    let jobs_after = farm_job_ids(&cluster.home);
                    ensure!(
                        jobs_after == jobs_before,
                        "{prop}: trial {idx} stale-master render created a farm job"
                    );
                }
                drop(client);
                wait_park_and_finish(&mut daemon, &manifest_path, prop)?;
                verify_parked_checkpoint(&cluster.home.sb, "parkedmut", &parked_digest, prop)?;
                Ok(())
            };
            run().map_err(|e| format!("{e:#}"))
        },
    )
    .check();
}
