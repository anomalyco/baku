#![cfg(unix)]

//! T24: Baku Farm content-addressed sync (BSG1/CAS/P2P, shared cache recovery,
//! linked assets, farm extension sharing, synthetic sim bundles, and worker
//! lifecycle). Every assertion drives real ba/ba-daemon processes and
//! filesystem outputs through public external boundaries.

use ba_tear_bb::oracles::{ImageStats, image_diff, read_image, write_solid_png};
use ba_tear_bb::{
    CmdOut, FarmCluster, FarmNode, HttpAction, HttpResponse, MockHttpServer, Sandbox, SandboxOpts,
    bb_property, require_blood, require_cycles, require_gpu, run_command, wait_until,
    wait_until_some,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tear_pbt::prelude::*;

const FRAME_W: u32 = 128;
const FRAME_H: u32 = 128;
const BOOT_WAIT: Duration = Duration::from_secs(60);

const CUBE_SCENE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    let m = s.material("RedMat", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box("Box", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(m)?
    let _ = s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.sky(0.15, 0.15, 0.18)?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5) })?
    s.save_blend_ex("scene.blend", baku.SaveBlendOptions { relative_remap: true, autopack: false, compress: false, copy: false })?
}
"#;

const MASTER_TEX_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    let m = s.material("GreenMat", baku.pbr(0.6, 0.6, 0.6, 0.0, 0.5))?.albedo_map("green.png")?
    let _ = s.box("Hero", 1.8, 1.8, 1.8)?.at(0.0, 0.0, 0.0)?.mat(m)?
    s.save_blend_ex("master.blend", baku.SaveBlendOptions { relative_remap: true, autopack: false, compress: false, copy: false })?
}
"#;

fn stage_scene_blood(save_name: &str) -> String {
    format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    s.sky(0.05, 0.05, 0.06)?
    let _ = s.light(baku.point(1200.0, 0.2).at(2.0, -2.5, 3.0))?
    s.shot(baku.Shot {{ frame: 1u32, name: "Main", camera: baku.camera(45.0).at(0.0, -4.0, 0.2).look_at(0.0, 0.0, 0.0) }})?
    s.save_blend_ex("{}", baku.SaveBlendOptions {{ relative_remap: true, autopack: false, compress: false, copy: false }})?
}}
"#,
        blood_lit(save_name)
    )
}

fn load_linked_asset(
    sb: &Sandbox,
    session: &str,
    prop: &str,
    blend_path: &Path,
    asset_path: &Path,
    object: &str,
) {
    open_blend(sb, session, prop, blend_path);
    let load = json!({
        "path": pstr(asset_path),
        "link": true,
        "override": true,
        "relative": true,
        "datablocks": { "objects": [object] },
    })
    .to_string();
    let out = sb
        .ba_session(session, &["asset.load", "--json", load.as_str()])
        .unwrap_or_else(|e| panic!("{prop}: spawn asset.load: {e:#}"));
    out.assert_ok(prop);
    let save = json!({ "path": pstr(blend_path) }).to_string();
    let out = sb
        .ba_session(session, &["session.save", "--json", save.as_str()])
        .unwrap_or_else(|e| panic!("{prop}: spawn session.save: {e:#}"));
    out.assert_ok(prop);
}

const OUTSIDE_MASTER_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    let m = s.material("RedMat", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box("Hero", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.0)?.mat(m)?
    s.save_blend_ex("master.blend", baku.SaveBlendOptions { relative_remap: true, autopack: false, compress: false, copy: false })?
}
"#;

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
    toolchain: "0.0.30"
    ffi: Ffi { symbols: ["@indirect", "ba_ext_*", "probe_*"] }
}
"#;

const PROBE_EXTENSION_BLOOD: &str = r#"namespace probe_ext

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
    let hx = 0.5f32
    let hz = 0.5f32 + frame * 0.01f32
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

fn pstr(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

fn blood_lit(raw: &str) -> String {
    raw.replace('\\', "\\\\").replace('"', "\\\"")
}

fn target_triple() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

fn lib_filename() -> String {
    format!(
        "{}probe_ext.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    )
}

fn render_cmd(
    sb: &Sandbox,
    session: &str,
    out: &Path,
    worker: Option<&str>,
    frames: &str,
    samples: &str,
    extra: &[&str],
) -> std::process::Command {
    let mut cmd = sb.ba_cmd();
    cmd.arg("--session")
        .arg(session)
        .arg("render.sequence")
        .arg("--out_dir")
        .arg(out)
        .arg("--frames")
        .arg(frames)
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
            samples,
            "--farm-calibration",
            "off",
        ]);
    if let Some(w) = worker {
        cmd.args(["--worker", w]);
    }
    cmd.args(extra);
    cmd
}

fn render_sequence(
    sb: &Sandbox,
    session: &str,
    prop: &str,
    out: &Path,
    worker: Option<&str>,
    extra: &[&str],
) -> CmdOut {
    let cmd = render_cmd(sb, session, out, worker, "1,2", "1", extra);
    run_command(cmd, None, Duration::from_secs(120))
        .unwrap_or_else(|e| panic!("{prop}: spawn render.sequence: {e:#}"))
}

fn write_script(sb: &Sandbox, name: &str, script: &str) -> PathBuf {
    let path = sb.path(name);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create script parent");
    }
    fs::write(&path, script.as_bytes()).expect("write script");
    path
}

fn run_script_in(
    sb: &Sandbox,
    session: &str,
    prop: &str,
    cwd: &Path,
    script: &Path,
) {
    let mut cmd = sb.ba_cmd();
    cmd.current_dir(cwd)
        .arg("run")
        .arg(script)
        .args(["--session", session, "--no-qa"]);
    let out = run_command(cmd, None, Duration::from_secs(120))
        .unwrap_or_else(|e| panic!("{prop}: spawn ba run: {e:#}"));
    out.assert_ok(prop);
}

fn install_scene(sb: &Sandbox, session: &str, prop: &str, script: &str) {
    let path = write_script(sb, &format!("{session}.blood"), script);
    let out = sb
        .run_blood_file(session, &path, &["--no-qa"])
        .unwrap_or_else(|e| panic!("{prop}: spawn ba run: {e:#}"));
    out.assert_ok(prop);
}

fn open_blend(sb: &Sandbox, session: &str, prop: &str, blend: &Path) {
    let params = json!({ "path": pstr(blend) }).to_string();
    let out = sb
        .ba_session(session, &["session.open", "--json", params.as_str()])
        .unwrap_or_else(|e| panic!("{prop}: spawn session.open: {e:#}"));
    out.assert_ok(prop);
}

fn complete_jobs(home: &FarmNode, session: &str, min_count: usize, prop: &str) -> Vec<Value> {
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
                            && j.get("total").and_then(Value::as_u64).is_some_and(|t| t >= 2)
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
                        && j.get("total").and_then(Value::as_u64).is_some_and(|t| t >= 2)
                        && j.get("verified") == j.get("total")
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default()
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

fn frame_path(out: &Path, frame: u32) -> PathBuf {
    out.join(format!("frame_{frame:04}.png"))
}

fn verify_frames(out: &Path, frames: &[u32], prop: &str) -> Vec<ImageStats> {
    let mut stats = Vec::new();
    for &frame in frames {
        let path = frame_path(out, frame);
        assert!(
            path.is_file(),
            "{prop}: missing rendered frame {frame} at {}",
            path.display()
        );
        let img = read_image(&path)
            .unwrap_or_else(|e| panic!("{prop}: cannot decode {}: {e:#}", path.display()));
        assert_eq!(
            (img.width, img.height),
            (FRAME_W, FRAME_H),
            "{prop}: frame {frame} has wrong geometry {}x{}",
            img.width,
            img.height
        );
        assert!(
            img.non_black_frac > 0.05,
            "{prop}: frame {frame} is nearly blank (non_black_frac={})",
            img.non_black_frac
        );
        stats.push(img);
    }
    stats
}

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            walk_files(&path, out);
        } else {
            out.push(path);
        }
    }
}

fn cas_suffix_count(dir: &Path, suffix: &str) -> usize {
    fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .filter(|e| {
                    e.file_name().to_string_lossy().ends_with(suffix)
                        && e.file_type().is_ok_and(|t| t.is_file())
                })
                .count()
        })
        .unwrap_or(0)
}

fn cas_layout_counts(cache: &Path) -> (usize, usize) {
    let manifests = cas_suffix_count(&cache.join("manifests"), ".bkmf");
    let chunks = fs::read_dir(cache)
        .map(|rd| {
            rd.flatten()
                .filter(|e| {
                    let name = e.file_name().to_string_lossy().into_owned();
                    name.len() == 2
                        && name.bytes().all(|b| b.is_ascii_hexdigit())
                        && e.file_type().is_ok_and(|t| t.is_dir())
                })
                .map(|e| cas_suffix_count(&e.path(), ".chunk"))
                .sum::<usize>()
        })
        .unwrap_or(0);
    (manifests, chunks)
}

fn check_shared_cas(root: &Path) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let mut files = Vec::new();
    walk_files(root, &mut files);
    let mut map = BTreeMap::new();
    for path in files {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_owned();
        if name.starts_with(".tmp.") {
            return Err(format!("orphan shared CAS temp file {}", path.display()));
        }
        if !name.ends_with(".chunk") {
            continue;
        }
        let stem = name.trim_end_matches(".chunk");
        if stem.len() != 64 || !stem.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid shared CAS chunk name {name}"));
        }
        let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let actual = blake3::hash(&bytes).to_hex().to_string();
        if actual != stem {
            return Err(format!(
                "shared CAS chunk {} BLAKE3 mismatch: name {stem}, bytes {actual}",
                path.display()
            ));
        }
        let bucket = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if bucket != &actual[..2] {
            return Err(format!(
                "shared CAS chunk {} in bucket {bucket}, expected {}",
                path.display(),
                &actual[..2]
            ));
        }
        map.insert(actual, bytes);
    }
    Ok(map)
}

fn wait_shared_settled(root: &Path, prop: &str) -> BTreeMap<String, Vec<u8>> {
    let mut last_len = usize::MAX;
    let mut stable = 0u32;
    wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(50),
        &format!("{prop}: shared CAS publication settles"),
        || {
            let Ok(map) = check_shared_cas(root) else {
                stable = 0;
                last_len = usize::MAX;
                return None;
            };
            if map.is_empty() {
                stable = 0;
                last_len = 0;
                return None;
            }
            if map.len() == last_len {
                stable += 1;
            } else {
                last_len = map.len();
                stable = 0;
            }
            (stable >= 2).then_some(map)
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"))
}

fn restart_worker(cluster: &FarmCluster, idx: usize, wipe_cache: bool, prop: &str) {
    let worker = &cluster.workers[idx];
    worker.kill_broker(libc::SIGKILL);
    if wipe_cache {
        let cache = worker.sb.state_dir.join("farm/cache");
        if cache.exists() {
            fs::remove_dir_all(&cache)
                .unwrap_or_else(|e| panic!("{prop}: remove worker CAS cache: {e:#}"));
        }
    }
    worker
        .resume_worker(&[])
        .unwrap_or_else(|e| panic!("{prop}: resume worker: {e:#}"));
    cluster
        .wait_remote_workers_idle(BOOT_WAIT)
        .unwrap_or_else(|e| panic!("{prop}: worker did not return idle: {e:#}"));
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

fn write_probe_ext_source(dir: &Path) {
    fs::create_dir_all(dir.join("src")).expect("create ext src");
    fs::create_dir_all(dir.join("assets")).expect("create ext assets");
    fs::write(dir.join("extension.toml"), PROBE_EXTENSION_TOML).expect("write extension.toml");
    fs::write(dir.join("package.blood"), PROBE_PACKAGE_BLOOD).expect("write package.blood");
    fs::write(dir.join("src/probe.blood"), PROBE_EXTENSION_BLOOD).expect("write probe.blood");
    fs::write(dir.join("assets/marker.bin"), b"BAKU_EXT_ASSET_OK").expect("write marker");
}

fn compile_probe_ext(blood: &Path, ext_dir: &Path, cache: &Path) {
    let target = target_triple();
    let out_lib = ext_dir.join("lib").join(&target).join(lib_filename());
    fs::create_dir_all(out_lib.parent().expect("lib parent")).expect("create lib dir");
    let _ = fs::create_dir_all(cache);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(cache, fs::Permissions::from_mode(0o700));
    }
    let output = std::process::Command::new(blood)
        .args([
            "--no-color",
            "build",
            "probe_ext",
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
        .unwrap_or_else(|e| panic!("spawn {} to compile probe ext: {e}", blood.display()));
    assert!(
        output.status.success(),
        "P-BB-24-3: blood build probe_ext failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        out_lib.is_file(),
        "P-BB-24-3: blood build did not produce {}",
        out_lib.display()
    );
}

fn pack_probe_binary_bundle(ext_dir: &Path) -> Vec<u8> {
    let target = target_triple();
    let mut files = vec![
        (
            "extension.toml".to_owned(),
            fs::read(ext_dir.join("extension.toml")).expect("read toml"),
            0o644,
        ),
        (
            "package.blood".to_owned(),
            fs::read(ext_dir.join("package.blood")).expect("read package"),
            0o644,
        ),
        (
            "src/probe.blood".to_owned(),
            fs::read(ext_dir.join("src/probe.blood")).expect("read source"),
            0o644,
        ),
        (
            "assets/marker.bin".to_owned(),
            fs::read(ext_dir.join("assets/marker.bin")).expect("read marker"),
            0o644,
        ),
        (
            format!("lib/{target}/{}", lib_filename()),
            fs::read(ext_dir.join("lib").join(&target).join(lib_filename()))
                .expect("read library"),
            0o755,
        ),
    ];
    bundle_bytes(
        "baku.probe_ext",
        "1.0.0",
        &target,
        1,
        files.as_mut_slice(),
    )
}

fn pack_probe_source_bundle(ext_dir: &Path) -> Vec<u8> {
    let mut files = vec![
        (
            "extension.toml".to_owned(),
            fs::read(ext_dir.join("extension.toml")).expect("read toml"),
            0o644,
        ),
        (
            "package.blood".to_owned(),
            fs::read(ext_dir.join("package.blood")).expect("read package"),
            0o644,
        ),
        (
            "src/probe.blood".to_owned(),
            fs::read(ext_dir.join("src/probe.blood")).expect("read source"),
            0o644,
        ),
        (
            "assets/marker.bin".to_owned(),
            fs::read(ext_dir.join("assets/marker.bin")).expect("read marker"),
            0o644,
        ),
    ];
    bundle_bytes("baku.probe_ext", "1.0.0", "source", 2, files.as_mut_slice())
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
        blood_lit(&pstr(manifest))
    )
}

fn verify_actor_frames(out: &Path, prop: &str) -> Vec<ImageStats> {
    let stats = verify_frames(out, &[1, 2], prop);
    for (idx, img) in stats.iter().enumerate() {
        assert!(
            img.distinct_colors > 2,
            "{prop}: actor frame {} has too few colors ({})",
            idx + 1,
            img.distinct_colors
        );
    }
    stats
}

// ---------------------------------------------------------------------------
// P-BB-24-1: ba farm ext registry round-trip/model.
// ---------------------------------------------------------------------------

/// P-BB-24-1: random add/list/rm sequences against BAKU_FARM_EXT_CONFIG match an
/// independent TOML/JSON model, including upserts, digest fragments, target
/// matching, removal counts, and structured validation errors.
#[test]
fn p_bb_24_1_farm_ext_registry_model() {
    let sb = Sandbox::new("t24-ext-pbt").expect("sandbox");
    let cfg = sb.root.join("farm-extensions.toml");
    let cfg_s = pstr(&cfg);
    let env = [("BAKU_FARM_EXT_CONFIG", Some(cfg_s.as_str()))];
    const IDS: [&str; 3] = ["baku.a", "baku.b.c", "x-y"];
    const TARGETS: [Option<&str>; 3] = [None, Some("linux-x86_64"), Some("source")];
    const HEX_A: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const HEX_B: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

    bb_property(
        "P-BB-24-1",
        10,
        gens::vec(
            gens::tuple((
                gens::u8_range(0..=3),
                gens::u8_range(0..=2),
                gens::u8_range(0..=2),
                gens::u8_range(0..=3),
                gens::u8_range(0..=6),
            )),
            1..=4,
        ),
        |_cx, ops| {
            let _ = fs::remove_file(&cfg);
            let mut model: BTreeMap<(String, Option<String>), String> = BTreeMap::new();
            for (verb, id_idx, target_idx, source_idx, digest_idx) in ops {
                let id = IDS[usize::from(id_idx % 3)];
                let target = TARGETS[usize::from(target_idx % 3)];
                let mut args: Vec<String> = Vec::new();
                if verb == 1 {
                    args.push("farm".into());
                    args.push("ext".into());
                    args.push("rm".into());
                    args.push(id.into());
                    if let Some(t) = target {
                        args.push("--target".into());
                        args.push(t.into());
                    }
                    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
                    let out = sb.ba_env(&refs, &env).expect("run rm");
                    out.assert_ok("P-BB-24-1");
                    let json_out = out.result().expect("rm json");
                    let before = model.len();
                    match target {
                        Some(t) => {
                            model.retain(|(k_id, k_t), _| {
                                k_id.as_str() != id || k_t.as_deref() != Some(t)
                            });
                        }
                        None => model.retain(|(k_id, _), _| k_id.as_str() != id),
                    }
                    let removed = before - model.len();
                    prop_assert_eq!(
                        json_out.get("removed").and_then(Value::as_u64),
                        Some(removed as u64),
                        "P-BB-24-1: rm removed count mismatch"
                    );
                } else if verb == 2 {
                    let out = sb
                        .ba_env(&["farm", "ext", "list"], &env)
                        .expect("run list");
                    out.assert_ok("P-BB-24-1");
                    let list = out.result().expect("list json");
                    let sources = list
                        .get("sources")
                        .and_then(Value::as_array)
                        .expect("sources array");
                    prop_assert_eq!(
                        sources.len(),
                        model.len(),
                        "P-BB-24-1: list length mismatch"
                    );
                    for (slot, ((id, target), source)) in model.iter().enumerate() {
                        let row = &sources[slot];
                        prop_assert_eq!(
                            row.get("id").and_then(Value::as_str),
                            Some(id.as_str()),
                            "P-BB-24-1: list id order mismatch"
                        );
                        prop_assert_eq!(
                            row.get("target").and_then(Value::as_str),
                            target.as_deref(),
                            "P-BB-24-1: list target mismatch"
                        );
                        prop_assert_eq!(
                            row.get("source").and_then(Value::as_str),
                            Some(source.as_str()),
                            "P-BB-24-1: list source mismatch"
                        );
                    }
                    if cfg.is_file() {
                        let raw = fs::read_to_string(&cfg).expect("read config");
                        let doc: toml::Value = toml::from_str(&raw).expect("parse config TOML");
                        let arr = doc
                            .get("source")
                            .and_then(toml::Value::as_array)
                            .cloned()
                            .unwrap_or_default();
                        prop_assert_eq!(
                            arr.len(),
                            model.len(),
                            "P-BB-24-1: TOML source count mismatch"
                        );
                        for (slot, ((id, target), source)) in model.iter().enumerate() {
                            let row = &arr[slot];
                            prop_assert_eq!(
                                row.get("id").and_then(toml::Value::as_str),
                                Some(id.as_str()),
                                "P-BB-24-1: TOML id mismatch"
                            );
                            prop_assert_eq!(
                                row.get("source").and_then(toml::Value::as_str),
                                Some(source.as_str()),
                                "P-BB-24-1: TOML source mismatch"
                            );
                            let target_toml = row.get("target").and_then(toml::Value::as_str);
                            prop_assert_eq!(
                                target_toml,
                                target.as_deref(),
                                "P-BB-24-1: TOML target mismatch"
                            );
                        }
                    }
                } else {
                    // verb 0 valid add, verb 3 invalid add
                    let source_base = match source_idx % 4 {
                        0 => "/opt/ext/a",
                        1 => "https://example.com/a.tar.gz",
                        2 => "https://example.com/b.tar.zst#ref=main",
                        _ => "/opt/ext/b",
                    };
                    let url = source_base.starts_with("http");
                    let (base, existing) = match source_base.split_once('#') {
                        Some((b, f)) => (b, f.to_owned()),
                        None => (source_base, String::new()),
                    };
                    let mut source = source_base.to_owned();
                    let mut invalid = false;
                    let mut extra_flags: Vec<String> = Vec::new();
                    match digest_idx {
                        0 => {}
                        1 if url => {
                            let fragment = if existing.is_empty() {
                                format!("sha256={HEX_A}")
                            } else {
                                format!("{existing}&sha256={HEX_A}")
                            };
                            source = format!("{base}#{fragment}");
                            extra_flags.push("--sha256".into());
                            extra_flags.push(HEX_A.into());
                        }
                        2 if url => {
                            let fragment = if existing.is_empty() {
                                format!("blake3={HEX_B}")
                            } else {
                                format!("{existing}&blake3={HEX_B}")
                            };
                            source = format!("{base}#{fragment}");
                            extra_flags.push("--blake3".into());
                            extra_flags.push(HEX_B.into());
                        }
                        3 => {
                            invalid = true;
                            extra_flags.push("--sha256".into());
                            extra_flags.push("abc123".into());
                        }
                        4 => {
                            invalid = true;
                            source = "/opt/ext/non-http".to_owned();
                            extra_flags.push("--blake3".into());
                            extra_flags.push(HEX_A.into());
                        }
                        5 if url => {
                            let fragment = if existing.is_empty() {
                                format!("sha256={HEX_A}&blake3={HEX_B}")
                            } else {
                                format!("{existing}&sha256={HEX_A}&blake3={HEX_B}")
                            };
                            source = format!("{base}#{fragment}");
                            extra_flags.push("--sha256".into());
                            extra_flags.push(HEX_A.into());
                            extra_flags.push("--blake3".into());
                            extra_flags.push(HEX_B.into());
                        }
                        _ => {
                            invalid = true;
                            source = base.to_owned();
                            extra_flags.push("--source".into());
                            extra_flags.push("/duplicate".into());
                        }
                    }
                    if verb == 3 {
                        invalid = true;
                        extra_flags.push("--unknown-flag".into());
                    }
                    args.push("farm".into());
                    args.push("ext".into());
                    args.push("add".into());
                    args.push(id.into());
                    args.push("--source".into());
                    args.push(source.clone());
                    if let Some(t) = target {
                        args.push("--target".into());
                        args.push(t.into());
                    }
                    args.extend(extra_flags);
                    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
                    let out = sb.ba_env(&refs, &env).expect("run add");
                    if invalid {
                        let err = out.assert_err("P-BB-24-1").err_json().expect("err json");
                        prop_assert_eq!(
                            err.pointer("/error/code").and_then(Value::as_str),
                            Some("VALIDATION_ERROR"),
                            "P-BB-24-1: invalid add must return VALIDATION_ERROR"
                        );
                        prop_assert_eq!(out.code, Some(2), "P-BB-24-1: validation exit code");
                        prop_assert!(
                            err.pointer("/error/message")
                                .and_then(Value::as_str)
                                .is_some_and(|m| !m.is_empty()),
                            "P-BB-24-1: validation error needs a message"
                        );
                    } else {
                        out.assert_ok("P-BB-24-1");
                        let saved = out.result().expect("add json");
                        prop_assert_eq!(
                            saved.pointer("/source/source").and_then(Value::as_str),
                            Some(source.as_str()),
                            "P-BB-24-1: add echo source mismatch"
                        );
                        model.insert((id.to_owned(), target.map(str::to_owned)), source.clone());
                        let raw = fs::read_to_string(&cfg).expect("read config");
                        let doc: toml::Value = toml::from_str(&raw).expect("parse config");
                        let arr = doc
                            .get("source")
                            .and_then(toml::Value::as_array)
                            .cloned()
                            .unwrap_or_default();
                        prop_assert_eq!(
                            arr.len(),
                            model.len(),
                            "P-BB-24-1: add TOML row count mismatch"
                        );
                    }
                    let leftovers: Vec<_> = fs::read_dir(&sb.root)
                        .map(|rd| {
                            rd.flatten()
                                .map(|e| e.file_name().to_string_lossy().into_owned())
                                .filter(|name| name.contains(".tmp."))
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    prop_assert!(
                        leftovers.is_empty(),
                        "P-BB-24-1: atomic save left temp files {leftovers:?}"
                    );
                }
            }
            Ok::<(), String>(())
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-24-2: --ext-source coercion and farm extension preflight validation.
// ---------------------------------------------------------------------------

/// P-BB-24-2: random malformed --ext-source specs and the --bake-actors /
/// --require-extensions conflict fail fast with structured VALIDATION_ERROR
/// before any render or worker staging side effect.
#[test]
fn p_bb_24_2_ext_source_flag_validation() {
    let sb = Sandbox::new("t24-extsrc-pbt").expect("sandbox");
    let reset = sb
        .ba_session(
            "t24p",
            &["session.reset", "--width", "128", "--height", "128"],
        )
        .expect("session reset");
    reset.assert_ok("P-BB-24-2");
    let out_dir = sb.path("out");
    let out_s = pstr(&out_dir);

    bb_property(
        "P-BB-24-2",
        8,
        gens::tuple((
            gens::u8_range(0..=4),
            gens::string_of(gens::char_range('a'..='z'), 1..=5),
            gens::bool(),
        )),
        |_cx, (variant, word, conflict)| {
            let spec = match variant {
                0 => word.clone(),
                1 => format!("{word}="),
                2 => format!("={word}"),
                3 => format!("{word}@={word}"),
                _ => format!("@{word}={word}"),
            };
            let mut cmd = sb.ba_cmd();
            cmd.arg("--session")
                .arg("t24p")
                .arg("render.sequence")
                .arg("--out_dir")
                .arg(&out_s)
                .args([
                    "--frames",
                    "1,2",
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
                .arg("--ext-source")
                .arg(&spec);
            if conflict {
                cmd.args(["--bake-actors", "--require-extensions"]);
            }
            let out = run_command(cmd, None, Duration::from_secs(60)).expect("run render.sequence");
            let err = out
                .assert_err("P-BB-24-2")
                .err_json()
                .expect("structured error JSON");
            prop_assert_eq!(
                err.pointer("/error/code").and_then(Value::as_str),
                Some("VALIDATION_ERROR"),
                "P-BB-24-2: invalid ext source/conflict must be VALIDATION_ERROR"
            );
            prop_assert_eq!(out.code, Some(2), "P-BB-24-2: validation exit code");
            prop_assert!(
                err.pointer("/error/message")
                    .and_then(Value::as_str)
                    .is_some_and(|m| !m.is_empty()),
                "P-BB-24-2: validation error needs a message"
            );
            prop_assert!(
                !frame_path(&out_dir, 1).exists(),
                "P-BB-24-2: validation failure must not render frames"
            );
            Ok::<(), String>(())
        },
    )
    .check();
}


#[derive(Default, Deserialize)]
struct CfgOracle {
    #[serde(default)]
    source: Vec<CfgRow>,
}

#[derive(Deserialize)]
struct CfgRow {
    id: String,
    source: String,
    #[serde(default)]
    target: Option<String>,
}

/// P-BB-24-1: random farm-extensions.toml documents are parsed through the real
/// ba farm ext list CLI and checked against an independent TOML/serde model:
/// valid configs echo exact rows, malformed TOML fails with VALIDATION_ERROR.
#[test]
fn p_bb_24_1_ext_config_toml_oracle() {
    let sb = Sandbox::new("t24-extcfg-pbt").expect("sandbox");
    let cfg = sb.root.join("farm-extensions.toml");
    let cfg_s = pstr(&cfg);
    let env = [("BAKU_FARM_EXT_CONFIG", Some(cfg_s.as_str()))];
    bb_property(
        "P-BB-24-1",
        10,
        gens::vec(
            gens::tuple((
                gens::u8_range(0..=4),
                gens::alphanumeric().min_len(1).max_len(5),
                gens::alphanumeric().min_len(1).max_len(5),
                gens::option(gens::alphanumeric().min_len(1).max_len(6)),
            )),
            1..=3,
        ),
        |_cx, entries| {
            let mut text = String::new();
            for (kind, id, src, target) in entries {
                match kind {
                    0 => {
                        text.push_str(&format!(
                            "[[source]]\nid = \"{id}\"\nsource = \"/opt/{src}\"\n"
                        ));
                    }
                    1 => {
                        text.push_str(&format!(
                            "[[source]]\nid = \"{id}\"\nsource = \"https://example.com/{src}.tar.gz\"\n"
                        ));
                        if let Some(t) = &target {
                            text.push_str(&format!("target = \"{t}\"\n"));
                        }
                    }
                    2 => {
                        let t = target.unwrap_or_else(|| "source".to_owned());
                        text.push_str(&format!(
                            "[[source]]\nid = \"{id}\"\nsource = \"/opt/{src}\"\ntarget = \"{t}\"\n"
                        ));
                    }
                    3 => {
                        text.push_str("[[source]\nid = \"broken\"\n");
                    }
                    _ => {
                        text.push_str(&format!(
                            "[[source]]\nid = \"{id}\"\nsource = \"/opt/{src}\"\nid = \"dup-{src}\"\n"
                        ));
                    }
                }
            }
            fs::write(&cfg, text.as_bytes()).expect("write config");
            let oracle = toml::from_str::<CfgOracle>(&text);
            let out = sb
                .ba_env(&["farm", "ext", "list"], &env)
                .expect("run list");
            match oracle {
                Ok(cfg_expected) => {
                    out.assert_ok("P-BB-24-1");
                    let list = out.result().expect("list json");
                    let rows = list
                        .get("sources")
                        .and_then(Value::as_array)
                        .expect("sources array");
                    prop_assert_eq!(
                        rows.len(),
                        cfg_expected.source.len(),
                        "P-BB-24-1: TOML oracle row count mismatch"
                    );
                    for (slot, expected) in cfg_expected.source.iter().enumerate() {
                        let row = &rows[slot];
                        prop_assert_eq!(
                            row.get("id").and_then(Value::as_str),
                            Some(expected.id.as_str()),
                            "P-BB-24-1: TOML oracle id mismatch"
                        );
                        prop_assert_eq!(
                            row.get("source").and_then(Value::as_str),
                            Some(expected.source.as_str()),
                            "P-BB-24-1: TOML oracle source mismatch"
                        );
                        prop_assert_eq!(
                            row.get("target").and_then(Value::as_str),
                            expected.target.as_deref(),
                            "P-BB-24-1: TOML oracle target mismatch"
                        );
                    }
                }
                Err(_) => {
                    let err = out
                        .assert_err("P-BB-24-1")
                        .err_json()
                        .expect("validation error json");
                    prop_assert_eq!(
                        err.pointer("/error/code").and_then(Value::as_str),
                        Some("VALIDATION_ERROR"),
                        "P-BB-24-1: malformed TOML must be VALIDATION_ERROR"
                    );
                    prop_assert_eq!(out.code, Some(2), "P-BB-24-1: malformed TOML exit code");
                }
            }
            Ok::<(), String>(())
        },
    )
    .check();
}

/// P-BB-24-2: random farm ext add flag spellings (inline/separate, order,
/// target, URL fragments, uppercase digest pins) normalize to the exact
/// independent source model, and rm removes the matching (id,target) row.
#[test]
fn p_bb_24_2_ext_add_flag_forms_model() {
    let sb = Sandbox::new("t24-extflags-pbt").expect("sandbox");
    let cfg = sb.root.join("farm-extensions.toml");
    let cfg_s = pstr(&cfg);
    let env = [("BAKU_FARM_EXT_CONFIG", Some(cfg_s.as_str()))];
    const HEX_A: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const HEX_B: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
    bb_property(
        "P-BB-24-2",
        10,
        gens::tuple((
            gens::u8_range(0..=2),
            gens::alphanumeric().min_len(1).max_len(5),
            gens::option(gens::alphanumeric().min_len(1).max_len(6)),
            gens::bool(),
            gens::bool(),
            gens::u8_range(0..=2),
            gens::bool(),
        )),
        |_cx, (source_kind, id, target, inline, target_first, digest_kind, uppercase)| {
            let _ = fs::remove_file(&cfg);
            let source_kind = if digest_kind != 0 && source_kind == 0 {
                1
            } else {
                source_kind
            };
            let (base, existing) = match source_kind {
                0 => (format!("/opt/ext/{id}"), String::new()),
                1 => (format!("https://example.com/{id}.tar.gz"), String::new()),
                _ => (
                    format!("https://example.com/{id}.tar.zst"),
                    "ref=main".to_owned(),
                ),
            };
            let (digest_flag, raw_hex, norm_hex) = match digest_kind {
                1 => {
                    let raw = if uppercase {
                        HEX_A.to_ascii_uppercase()
                    } else {
                        HEX_A.to_owned()
                    };
                    ("--sha256", raw, HEX_A.to_owned())
                }
                2 => {
                    let raw = if uppercase {
                        HEX_B.to_ascii_uppercase()
                    } else {
                        HEX_B.to_owned()
                    };
                    ("--blake3", raw, HEX_B.to_owned())
                }
                _ => ("", String::new(), String::new()),
            };
            let mut expected_source = base.clone();
            let mut fragments: Vec<String> = Vec::new();
            if !existing.is_empty() {
                fragments.push(existing.clone());
            }
            if digest_kind == 1 {
                fragments.push(format!("sha256={norm_hex}"));
            } else if digest_kind == 2 {
                fragments.push(format!("blake3={norm_hex}"));
            }
            if !fragments.is_empty() {
                expected_source = format!("{base}#{}", fragments.join("&"));
            }
            let mut args: Vec<String> = vec![
                "farm".into(),
                "ext".into(),
                "add".into(),
                id.clone(),
            ];
            let source_flag = if inline {
                format!("--source={expected_source}")
            } else {
                "--source".to_owned()
            };
            let target_arg = if inline {
                target.as_ref().map(|t| format!("--target={t}"))
            } else {
                target.as_ref().map(|_| "--target".to_owned())
            };
            let digest_arg = if digest_flag.is_empty() {
                None
            } else if inline {
                Some(format!("{digest_flag}={raw_hex}"))
            } else {
                Some(digest_flag.to_owned())
            };
            if target_first {
                if let Some(flag) = &target_arg {
                    args.push(flag.clone());
                    if !inline && let Some(t) = &target {
                        args.push(t.clone());
                    }
                }
                args.push(source_flag);
                if !inline {
                    args.push(expected_source.clone());
                }
            } else {
                args.push(source_flag);
                if !inline {
                    args.push(expected_source.clone());
                }
                if let Some(flag) = &target_arg {
                    args.push(flag.clone());
                    if !inline && let Some(t) = &target {
                        args.push(t.clone());
                    }
                }
            }
            if let Some(flag) = &digest_arg {
                args.push(flag.clone());
                if !inline {
                    args.push(raw_hex.clone());
                }
            }
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let out = sb.ba_env(&refs, &env).expect("run add");
            out.assert_ok("P-BB-24-2");
            let saved = out.result().expect("add json");
            prop_assert_eq!(
                saved.pointer("/source/id").and_then(Value::as_str),
                Some(id.as_str()),
                "P-BB-24-2: normalized id mismatch"
            );
            prop_assert_eq!(
                saved.pointer("/source/target").and_then(Value::as_str),
                target.as_deref(),
                "P-BB-24-2: normalized target mismatch"
            );
            prop_assert_eq!(
                saved.pointer("/source/source").and_then(Value::as_str),
                Some(expected_source.as_str()),
                "P-BB-24-2: normalized source/fragment mismatch"
            );
            let raw = fs::read_to_string(&cfg).expect("read config");
            let parsed = toml::from_str::<CfgOracle>(&raw).expect("parse config TOML");
            prop_assert_eq!(parsed.source.len(), 1, "P-BB-24-2: expected one config row");
            prop_assert_eq!(
                parsed.source[0].source.as_str(),
                expected_source.as_str(),
                "P-BB-24-2: TOML stored source mismatch"
            );
            let mut rm_args: Vec<String> = vec![
                "farm".into(),
                "ext".into(),
                "rm".into(),
                id.clone(),
            ];
            if let Some(t) = &target {
                rm_args.push("--target".into());
                rm_args.push(t.clone());
            }
            let rm_refs: Vec<&str> = rm_args.iter().map(String::as_str).collect();
            let rm_out = sb.ba_env(&rm_refs, &env).expect("run rm");
            rm_out.assert_ok("P-BB-24-2");
            let removed = rm_out
                .result()
                .expect("rm json")
                .get("removed")
                .and_then(Value::as_u64);
            prop_assert_eq!(removed, Some(1), "P-BB-24-2: rm should remove the added row");
            Ok::<(), String>(())
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-24-3: pure-Blood ABI v3 extension compile, bundle identity, dlopen.
// ---------------------------------------------------------------------------

/// P-BB-24-3: a pure-Blood ABI v3 extension compiles with Blood to a cdylib,
/// exports a callable marker symbol, and packs into a deterministic BAEXTB01
/// content-addressed bundle whose BLAKE3 is computed independently.
#[test]
fn t_bb_24_3_pure_blood_ext_compile_bundle_and_dlopen() {
    let blood = require_blood("P-BB-24-3");
    let sb = Sandbox::new("t24-ext-compile").expect("sandbox");
    let ext_dir = sb.path("probe_ext");
    write_probe_ext_source(&ext_dir);
    compile_probe_ext(&blood, &ext_dir, &sb.blood_cache);

    let lib_path = ext_dir
        .join("lib")
        .join(target_triple())
        .join(lib_filename());
    let c_path = CString::new(pstr(&lib_path)).expect("path cstring");
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        let detail = unsafe {
            let err = libc::dlerror();
            if err.is_null() {
                "unknown".to_owned()
            } else {
                std::ffi::CStr::from_ptr(err).to_string_lossy().into_owned()
            }
        };
        panic!(
            "P-BB-24-3: dlopen failed for {}: {detail}",
            lib_path.display()
        );
    }
    let sym_name = CString::new("probe_marker").expect("symbol cstring");
    let sym = unsafe { libc::dlsym(handle, sym_name.as_ptr()) };
    assert!(
        !sym.is_null(),
        "P-BB-24-3: compiled extension lacks probe_marker export"
    );
    let marker: extern "C" fn() -> i32 = unsafe { std::mem::transmute(sym) };
    assert_eq!(
        marker(),
        41,
        "P-BB-24-3: pure-Blood extension probe_marker returned wrong value"
    );
    unsafe {
        libc::dlclose(handle);
    }

    let source_bundle = pack_probe_source_bundle(&ext_dir);
    let source_hash = blake3::hash(&source_bundle).to_hex().to_string();
    let source_again = pack_probe_source_bundle(&ext_dir);
    assert_eq!(
        source_hash,
        blake3::hash(&source_again).to_hex().to_string(),
        "P-BB-24-3: BAEXTB01 source bundle hash is not deterministic"
    );
    let binary_bundle = pack_probe_binary_bundle(&ext_dir);
    let binary_hash = blake3::hash(&binary_bundle).to_hex().to_string();
    assert_ne!(
        source_hash, binary_hash,
        "P-BB-24-3: source and binary bundles must have distinct content hashes"
    );
    assert_eq!(
        &binary_bundle[..8],
        b"BAEXTB01",
        "P-BB-24-3: binary bundle magic mismatch"
    );
    assert_eq!(
        &source_bundle[..8],
        b"BAEXTB01",
        "P-BB-24-3: source bundle magic mismatch"
    );
    assert_eq!(
        binary_bundle[12], 1,
        "P-BB-24-3: binary bundle kind must be Binary"
    );
    assert_eq!(
        source_bundle[12], 2,
        "P-BB-24-3: source bundle kind must be Source"
    );
}

/// P-BB-24-3 / P-BB-24-12: a local pure-Blood extension registered with
/// ba farm ext add is resolved from BAKU_FARM_EXT_CONFIG, installed into the
/// worker CAS cache ext/<safe_id>/<blake3>/, and executed by a farm actor render.
#[test]
fn t_bb_24_3_farm_local_ext_actor_render() {
    if require_cycles("P-BB-24-3").is_none() {
        return;
    }
    let blood = require_blood("P-BB-24-3");
    let mut cluster = FarmCluster::new("t24-ext-local", 1).expect("cluster");
    let ext_dir = cluster.home.sb.root.join("probe_ext");
    write_probe_ext_source(&ext_dir);
    compile_probe_ext(&blood, &ext_dir, &cluster.home.sb.blood_cache);
    let ext_dir = fs::canonicalize(&ext_dir).expect("canonical ext dir");
    let expected_hash = blake3::hash(&pack_probe_binary_bundle(&ext_dir))
        .to_hex()
        .to_string();

    let cfg = cluster.home.sb.root.join("farm-extensions.toml");
    let cfg_s = pstr(&cfg);
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_EXT_CONFIG".into(), cfg_s.clone()));
    cluster.workers[0]
        .sb
        .extra_env
        .push(("BAKU_FARM_EXT_CONFIG".into(), cfg_s));
    let ext_dir_s = pstr(&ext_dir);
    let add_out = cluster
        .home
        .sb
        .ba(&[
            "farm",
            "ext",
            "add",
            "baku.probe_ext",
            "--source",
            ext_dir_s.as_str(),
        ])
        .expect("farm ext add");
    add_out.assert_ok("P-BB-24-3");
    let list_out = cluster
        .home
        .sb
        .ba(&["farm", "ext", "list"])
        .expect("farm ext list");
    list_out.assert_ok("P-BB-24-3");
    let listed = list_out.result().expect("list json");
    assert!(
        listed
            .get("sources")
            .and_then(Value::as_array)
            .is_some_and(|rows| rows
                .iter()
                .any(|r| r.get("id").and_then(Value::as_str) == Some("baku.probe_ext"))),
        "P-BB-24-3: farm ext list missing baku.probe_ext: {listed}"
    );

    cluster.pair_all("shot", BOOT_WAIT).expect("pair worker");
    let manifest = ext_dir.join("extension.toml");
    let script = actor_scene_blood(&manifest);
    install_scene(&cluster.home.sb, "shot", "P-BB-24-3", &script);
    let wid = cluster.worker_ids[0].clone();
    let out_dir = cluster.home.sb.path("out_ext");
    let out = render_sequence(
        &cluster.home.sb,
        "shot",
        "P-BB-24-3",
        &out_dir,
        Some(&wid),
        &[],
    );
    out.assert_ok("P-BB-24-3");
    let jobs = complete_jobs(&cluster.home, "shot", 1, "P-BB-24-3");
    let job = &jobs[0];
    assert!(
        job_lane_verified(job, &wid).is_some_and(|v| v >= 1),
        "P-BB-24-3: worker lane did not render actor frames: {job}"
    );
    let _ = verify_actor_frames(&out_dir, "P-BB-24-3");

    let worker_ext = cluster.workers[0]
        .sb
        .state_dir
        .join("farm/cache/ext/baku.probe_ext")
        .join(&expected_hash);
    assert!(
        worker_ext.join(".ready").is_file(),
        "P-BB-24-3: worker ext cache was not marked ready at {}",
        worker_ext.display()
    );
    assert!(
        worker_ext.join("extension.toml").is_file()
            && worker_ext.join("assets/marker.bin").is_file(),
        "P-BB-24-3: worker ext cache missing manifest/assets at {}",
        worker_ext.display()
    );
    assert_eq!(
        fs::read(worker_ext.join("assets/marker.bin")).expect("read marker"),
        b"BAKU_EXT_ASSET_OK",
        "P-BB-24-3: worker extension asset bytes were corrupted"
    );
}

/// P-BB-24-10: URL extension source with a BLAKE3 digest pin is fetched from a
/// loopback MockHttpServer (BAKU_EXT_ALLOW_LOOPBACK=1), compiled only on the
/// worker, installed under ext-builds/<blake3>-<host_abi>/, and executed.
#[test]
fn t_bb_24_10_farm_url_ext_fetch_and_compile() {
    if require_cycles("P-BB-24-10").is_none() {
        return;
    }
    let blood = require_blood("P-BB-24-10");
    let mut cluster = FarmCluster::new("t24-ext-url", 1).expect("cluster");
    let ext_dir = cluster.home.sb.root.join("probe_ext");
    write_probe_ext_source(&ext_dir);
    compile_probe_ext(&blood, &ext_dir, &cluster.home.sb.blood_cache);
    let ext_dir = fs::canonicalize(&ext_dir).expect("canonical ext dir");
    let bundle = pack_probe_source_bundle(&ext_dir);
    let bundle_hash = blake3::hash(&bundle).to_hex().to_string();
    let body = bundle.clone();
    let server = MockHttpServer::start(move |req| {
        if req.method == "GET" && req.path == "/probe_ext.baext" {
            HttpAction::Reply(HttpResponse::bytes(
                200,
                "application/octet-stream",
                body.clone(),
            ))
        } else {
            HttpAction::Reply(HttpResponse::empty(404))
        }
    })
    .expect("mock http server");
    let url = format!("http://{}/probe_ext.baext", server.host_port());

    let cfg = cluster.home.sb.root.join("farm-extensions.toml");
    let cfg_s = pstr(&cfg);
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_EXT_CONFIG".into(), cfg_s.clone()));
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_EXT_ALLOW_LOOPBACK".into(), "1".into()));
    cluster.workers[0]
        .sb
        .extra_env
        .push(("BAKU_FARM_EXT_CONFIG".into(), cfg_s));
    cluster.workers[0]
        .sb
        .extra_env
        .push(("BAKU_EXT_ALLOW_LOOPBACK".into(), "1".into()));
    let add_out = cluster
        .home
        .sb
        .ba(&[
            "farm",
            "ext",
            "add",
            "baku.probe_ext",
            "--source",
            url.as_str(),
            "--blake3",
            bundle_hash.as_str(),
        ])
        .expect("farm ext add url");
    add_out.assert_ok("P-BB-24-10");
    let saved = add_out.result().expect("add json");
    assert!(
        saved
            .pointer("/source/source")
            .and_then(Value::as_str)
            .is_some_and(|v| v.ends_with(&format!("#blake3={bundle_hash}"))),
        "P-BB-24-10: digest pin not merged into URL fragment: {saved}"
    );

    cluster.pair_all("shot", BOOT_WAIT).expect("pair worker");
    let manifest = ext_dir.join("extension.toml");
    let script = actor_scene_blood(&manifest);
    install_scene(&cluster.home.sb, "shot", "P-BB-24-10", &script);
    let wid = cluster.worker_ids[0].clone();
    let out_dir = cluster.home.sb.path("out_ext_url");
    let out = render_sequence(
        &cluster.home.sb,
        "shot",
        "P-BB-24-10",
        &out_dir,
        Some(&wid),
        &[],
    );
    out.assert_ok("P-BB-24-10");
    let jobs = complete_jobs(&cluster.home, "shot", 1, "P-BB-24-10");
    assert!(
        job_lane_verified(&jobs[0], &wid).is_some_and(|v| v >= 1),
        "P-BB-24-10: worker lane did not render URL extension frames: {}",
        jobs[0]
    );
    let _ = verify_actor_frames(&out_dir, "P-BB-24-10");

    let requests = server.requests();
    assert!(
        !requests.is_empty(),
        "P-BB-24-10: worker never fetched the extension URL"
    );
    assert!(
        requests
            .iter()
            .all(|r| r.method == "GET" && r.path == "/probe_ext.baext"),
        "P-BB-24-10: unexpected HTTP requests to extension server: {:?}",
        requests
            .iter()
            .map(|r| (r.method.clone(), r.path.clone()))
            .collect::<Vec<_>>()
    );
    let builds = cluster.workers[0]
        .sb
        .state_dir
        .join("farm/cache/ext-builds");
    let mut built_dir = None;
    if let Ok(entries) = fs::read_dir(&builds) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with(&format!("{bundle_hash}-"))
                && entry.path().join(".ready").is_file()
            {
                built_dir = Some(entry.path());
                break;
            }
        }
    }
    let built_dir = built_dir.unwrap_or_else(|| {
        panic!(
            "P-BB-24-10: worker ext-builds cache missing {bundle_hash}-*/.ready under {}",
            builds.display()
        )
    });
    assert!(
        built_dir.join("extension.toml").is_file()
            && built_dir.join("assets/marker.bin").is_file(),
        "P-BB-24-10: compiled extension cache missing manifest/assets at {}",
        built_dir.display()
    );
    let mut leftovers = Vec::new();
    walk_files(
        &cluster.workers[0].sb.state_dir.join("farm/cache"),
        &mut leftovers,
    );
    assert!(
        !leftovers.iter().any(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.starts_with(".tmp-ext-"))
        }),
        "P-BB-24-10: extension unpack left a temp directory behind"
    );
}

// ---------------------------------------------------------------------------
// P-BB-24-4 / P-BB-24-11 / P-BB-24-16: cold vs warm CAS dedup and cross-session reuse.
// ---------------------------------------------------------------------------

/// P-BB-24-4: cold vs warm pinned-worker sequence renders on a paired LAN
/// cluster: the warm pass reports cache_hit_bytes > 0 and less Home upload,
/// identical pixels, complete job counters, and full 64-hex worker lanes.
#[test]
fn t_bb_24_4_cold_warm_and_cross_session_dedup() {
    if require_cycles("P-BB-24-4").is_none() {
        return;
    }
    let cluster = FarmCluster::new("t24-dedup", 1).expect("cluster");
    cluster.pair_all("s1", BOOT_WAIT).expect("pair worker");
    install_scene(&cluster.home.sb, "s1", "P-BB-24-4", CUBE_SCENE_BLOOD);
    let wid = cluster.worker_ids[0].clone();
    let scene_blend = cluster.home.sb.work_dir.join("scene.blend");
    assert!(
        scene_blend.is_file(),
        "P-BB-24-4: scene script did not save {}",
        scene_blend.display()
    );

    let out_cold = cluster.home.sb.path("out_cold");
    let cold = render_sequence(
        &cluster.home.sb,
        "s1",
        "P-BB-24-4",
        &out_cold,
        Some(&wid),
        &[],
    );
    cold.assert_ok("P-BB-24-4");
    let jobs = complete_jobs(&cluster.home, "s1", 1, "P-BB-24-4");
    let cold_job = jobs[0].clone();
    let cold_input = cold_job
        .get("home_bytes_sent")
        .and_then(Value::as_u64)
        .expect("cold home_bytes_sent");
    assert!(
        cold_input > 0,
        "P-BB-24-4: cold job sent no Home bytes: {cold_job}"
    );
    assert!(
        job_lane_verified(&cold_job, &wid).is_some_and(|v| v >= 2),
        "P-BB-24-4: cold job worker lane missing: {cold_job}"
    );
    let cold_stats = verify_frames(&out_cold, &[1, 2], "P-BB-24-4");
    let worker_cache = cluster.workers[0].sb.state_dir.join("farm/cache");
    let (cas_manifests, cas_chunks) = cas_layout_counts(&worker_cache);
    assert!(
        cas_manifests >= 1 && cas_chunks >= 1,
        "P-BB-24-4: worker local CAS missing manifests/chunks under {} (manifests={cas_manifests}, chunks={cas_chunks})",
        worker_cache.display()
    );

    let out_warm = cluster.home.sb.path("out_warm");
    let warm = render_sequence(
        &cluster.home.sb,
        "s1",
        "P-BB-24-4",
        &out_warm,
        Some(&wid),
        &[],
    );
    warm.assert_ok("P-BB-24-4");
    let jobs = complete_jobs(&cluster.home, "s1", 2, "P-BB-24-4");
    let warm_job = jobs[0].clone();
    let warm_hits = warm_job
        .get("cache_hit_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let warm_input = warm_job
        .get("home_bytes_sent")
        .and_then(Value::as_u64)
        .unwrap_or(u64::MAX);
    assert!(
        warm_hits > 0,
        "P-BB-24-4: warm job reported no cache_hit_bytes: {warm_job}"
    );
    assert!(
        warm_input < cold_input,
        "P-BB-24-4: warm Home upload {warm_input} not below cold {cold_input}: {warm_job}"
    );
    let warm_stats = verify_frames(&out_warm, &[1, 2], "P-BB-24-4");
    for (cold_img, warm_img) in cold_stats.iter().zip(&warm_stats) {
        let diff = image_diff(cold_img, warm_img).expect("image diff");
        assert!(
            diff.mae <= 2.0 && diff.max_err <= 32,
            "P-BB-24-4: warm render diverged from cold: MAE={} max={}",
            diff.mae,
            diff.max_err
        );
    }

    cluster.pair_all("s2", BOOT_WAIT).expect("grant s2");
    open_blend(&cluster.home.sb, "s2", "P-BB-24-4", &scene_blend);
    let out_s2 = cluster.home.sb.path("out_s2");
    let s2 = render_sequence(
        &cluster.home.sb,
        "s2",
        "P-BB-24-4",
        &out_s2,
        Some(&wid),
        &[],
    );
    s2.assert_ok("P-BB-24-4");
    let s2_jobs = complete_jobs(&cluster.home, "s2", 1, "P-BB-24-4");
    let s2_job = &s2_jobs[0];
    assert!(
        s2_job
            .get("cache_hit_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0,
        "P-BB-24-16: cross-session render had no worker CAS hits: {s2_job}"
    );
    assert!(
        s2_job
            .get("home_bytes_sent")
            .and_then(Value::as_u64)
            .unwrap_or(u64::MAX)
            < cold_input,
        "P-BB-24-16: cross-session render re-uploaded the whole scene: {s2_job}"
    );
    let s2_stats = verify_frames(&out_s2, &[1, 2], "P-BB-24-16");
    for (cold_img, s2_img) in cold_stats.iter().zip(&s2_stats) {
        let diff = image_diff(cold_img, s2_img).expect("image diff");
        assert!(
            diff.mae <= 2.0,
            "P-BB-24-16: cross-session pixels diverged: MAE={}",
            diff.mae
        );
    }

    let status = cluster.home.status().expect("home status");
    assert_eq!(
        status.pointer("/farm/role").and_then(Value::as_str),
        Some("home"),
        "P-BB-24-11: status snapshot missing home role: {status}"
    );
    assert_eq!(
        status.pointer("/farm/stale").and_then(Value::as_bool),
        Some(false),
        "P-BB-24-11: live status snapshot marked stale: {status}"
    );
    let worker_row = status
        .pointer("/farm/workers")
        .and_then(Value::as_array)
        .and_then(|rows| {
            rows.iter()
                .find(|w| w.get("id").and_then(Value::as_str) == Some(wid.as_str()))
        })
        .unwrap_or_else(|| panic!("P-BB-24-11: worker row missing: {status}"));
    assert_eq!(
        worker_row.get("id").and_then(Value::as_str).map(str::len),
        Some(64),
        "P-BB-24-11: local CLI status must expose full 64-hex worker id"
    );
    for key in ["token", "ticket", "secret", "key", "socket"] {
        assert!(
            !status_has_key(&status, key),
            "P-BB-24-11: status snapshot leaked denied key {key}: {status}"
        );
    }
}

fn status_has_key(value: &Value, needle: &str) -> bool {
    match value {
        Value::Object(map) => map
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case(needle) || status_has_key(v, needle)),
        Value::Array(items) => items.iter().any(|v| status_has_key(v, needle)),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// P-BB-24-4 / kill mid-sync on multi-worker staging.
// ---------------------------------------------------------------------------

fn write_noise_png(path: &Path, dim: u32) -> u64 {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create noise parent");
    }
    let img = image::RgbImage::from_fn(dim, dim, |x, y| {
        let mut v = (u64::from(x) << 32) | u64::from(y);
        v = v.wrapping_add(0x9E37_79B9_7F4A_7C15);
        v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        v ^= v >> 31;
        image::Rgb([v as u8, (v >> 8) as u8, (v >> 16) as u8])
    });
    img.save(path).expect("save noise png");
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn worker_has_staged_chunk(sb: &Sandbox) -> bool {
    let (manifests, chunks) = cas_layout_counts(&sb.state_dir.join("farm/cache"));
    manifests + chunks > 0
}

fn wait_child_exit(
    child: &mut std::process::Child,
    timeout: Duration,
    prop: &str,
) -> std::process::ExitStatus {
    let mut exit_status: Option<std::process::ExitStatus> = None;
    let waited = wait_until(
        timeout,
        Duration::from_millis(20),
        &format!("{prop}: child exits"),
        || {
            exit_status = child.try_wait().ok().flatten();
            exit_status.is_some()
        },
    );
    if let Err(e) = waited {
        let _ = child.kill();
        panic!("{prop}: {e:#}");
    }
    exit_status.expect("child exit status")
}

/// P-BB-24-4: a multi-worker sequence render survives SIGKILL of one worker
/// broker while it is still syncing input chunks; the surviving worker
/// completes every requested frame with valid pixels and lane accounting.
#[test]
fn t_bb_24_4_multi_worker_kill_mid_sync_completes_on_survivor() {
    if require_cycles("P-BB-24-4").is_none() {
        return;
    }
    let mut cluster = FarmCluster::new("t24-kill", 2).expect("cluster");
    let studio = cluster.home.sb.work_dir.clone();
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_ASSET_ROOT".into(), pstr(&studio)));
    let assets = studio.join("assets");
    fs::create_dir_all(&assets).expect("create studio assets");
    let png_bytes = write_noise_png(&assets.join("green.png"), 1024);
    assert!(
        png_bytes > 512 * 1024,
        "P-BB-24-4: kill fixture noise texture too small ({png_bytes} bytes)"
    );
    let master = write_script(&cluster.home.sb, "master.blood", MASTER_TEX_BLOOD);
    run_script_in(&cluster.home.sb, "author", "P-BB-24-4", &assets, &master);
    let stage = write_script(
        &cluster.home.sb,
        "shot_stage.blood",
        &stage_scene_blood("shot.blend"),
    );
    run_script_in(&cluster.home.sb, "shot", "P-BB-24-4", &studio, &stage);
    let shot_blend = studio.join("shot.blend");
    assert!(
        shot_blend.is_file(),
        "P-BB-24-4: linked shot.blend missing at {}",
        shot_blend.display()
    );
    cluster.pair_all("kill", BOOT_WAIT).expect("pair workers");
    load_linked_asset(
        &cluster.home.sb,
        "kill",
        "P-BB-24-4",
        &shot_blend,
        &assets.join("master.blend"),
        "Hero",
    );

    let out_dir = cluster.home.sb.path("out_kill");
    let log_path = cluster.home.sb.root.join("render_kill.log");
    let mut cmd = render_cmd(
        &cluster.home.sb,
        "kill",
        &out_dir,
        None,
        "1,2,3,4",
        "1",
        &[],
    );
    let log = fs::File::create(&log_path).expect("create render log");
    cmd.stdout(Stdio::from(log.try_clone().expect("clone log")))
        .stderr(Stdio::from(log));
    let mut child = cmd.spawn().expect("spawn render");
    let victim = wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(1),
        "P-BB-24-4: worker begins syncing chunks",
        || {
            cluster
                .workers
                .iter()
                .position(|w| worker_has_staged_chunk(&w.sb))
        },
    )
    .unwrap_or_else(|e| {
        let _ = child.kill();
        panic!("P-BB-24-4: no worker staged input before job finished: {e:#}");
    });
    let survivor = 1 - victim;
    let killed_pids = cluster.workers[victim].kill_broker(libc::SIGKILL);
    assert!(
        !killed_pids.is_empty(),
        "P-BB-24-4: failed to find and SIGKILL worker w{victim} broker"
    );
    let dead_id = cluster.worker_ids[victim].clone();
    let revoke = cluster
        .home
        .sb
        .ba(&["worker", "revoke", dead_id.as_str()])
        .expect("revoke killed worker");
    revoke.assert_ok("P-BB-24-4");
    let status = wait_child_exit(&mut child, Duration::from_secs(90), "P-BB-24-4");
    let log_text = fs::read_to_string(&log_path).unwrap_or_default();
    assert!(
        status.success(),
        "P-BB-24-4: render failed after killing worker w{victim} mid-sync (status={status:?}):\n{log_text}"
    );
    let jobs = complete_jobs(&cluster.home, "kill", 1, "P-BB-24-4");
    let job = &jobs[0];
    assert_eq!(
        job.get("total").and_then(Value::as_u64),
        Some(4),
        "P-BB-24-4: kill job must account for all 4 frames: {job}"
    );
    let survivor_id = cluster.worker_ids[survivor].clone();
    assert!(
        job_lane_verified(job, &survivor_id).is_some_and(|v| v >= 1),
        "P-BB-24-4: surviving worker {survivor_id} did not complete frames after w{victim} died: {job}"
    );
    let _ = verify_frames(&out_dir, &[1, 2, 3, 4], "P-BB-24-4");
}

// ---------------------------------------------------------------------------
// P-BB-24-5: shared CAS corruption recovery.
// ---------------------------------------------------------------------------

/// P-BB-24-5: worker CAS blobs on the shared volume are dual-hash checked;
/// same-length corruption and truncation are rejected as misses, the worker
/// cleanly re-fetches from Home on a fresh local cache, repairs atomically, and
/// serves identical pixels with no orphan temp files.
#[test]
fn t_bb_24_5_shared_cas_corruption_recovery() {
    if require_cycles("P-BB-24-5").is_none() {
        return;
    }
    let mut cluster = FarmCluster::new("t24-cas-repair", 1).expect("cluster");
    let shared = cluster.home.sb.root.join("shared-cas");
    fs::create_dir_all(&shared).expect("create shared cas root");
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&shared, fs::Permissions::from_mode(0o700));
    }
    cluster.workers[0]
        .sb
        .extra_env
        .push(("BAKU_SHARED_CACHE_DIR".into(), pstr(&shared)));
    cluster.pair_all("shot", BOOT_WAIT).expect("pair worker");
    install_scene(&cluster.home.sb, "shot", "P-BB-24-5", CUBE_SCENE_BLOOD);
    let wid = cluster.worker_ids[0].clone();
    let out_cold = cluster.home.sb.path("out_cold");
    let cold = render_sequence(
        &cluster.home.sb,
        "shot",
        "P-BB-24-5",
        &out_cold,
        Some(&wid),
        &[],
    );
    cold.assert_ok("P-BB-24-5");
    let _ = complete_jobs(&cluster.home, "shot", 1, "P-BB-24-5");
    let cold_stats = verify_frames(&out_cold, &[1, 2], "P-BB-24-5");
    let baseline = wait_shared_settled(&shared, "P-BB-24-5");
    assert!(
        !baseline.is_empty(),
        "P-BB-24-5: worker never published chunks to the shared CAS"
    );
    let (hash0, bytes0) = {
        let (h, b) = baseline.iter().next().expect("first chunk");
        (h.clone(), b.clone())
    };
    let chunk0 = shared.join(&hash0[..2]).join(format!("{hash0}.chunk"));
    let mut corrupt = bytes0.clone();
    corrupt[0] ^= 0xff;
    fs::write(&chunk0, &corrupt).expect("corrupt shared chunk");
    assert!(
        check_shared_cas(&shared).is_err(),
        "P-BB-24-5: same-length corrupted chunk must fail dual-hash validation"
    );
    restart_worker(&cluster, 0, true, "P-BB-24-5");
    let out_repair = cluster.home.sb.path("out_repair");
    let repair = render_sequence(
        &cluster.home.sb,
        "shot",
        "P-BB-24-5",
        &out_repair,
        Some(&wid),
        &[],
    );
    repair.assert_ok("P-BB-24-5");
    let _ = complete_jobs(&cluster.home, "shot", 2, "P-BB-24-5");
    let repaired = wait_shared_settled(&shared, "P-BB-24-5");
    assert_eq!(
        repaired.get(&hash0),
        Some(&bytes0),
        "P-BB-24-5: corrupt chunk {hash0} was not repaired to its original bytes"
    );
    let repair_stats = verify_frames(&out_repair, &[1, 2], "P-BB-24-5");
    for (base_img, repair_img) in cold_stats.iter().zip(&repair_stats) {
        let diff = image_diff(base_img, repair_img).expect("image diff");
        assert!(
            diff.mae <= 2.0,
            "P-BB-24-5: repair render pixels diverged: MAE={}",
            diff.mae
        );
    }

    let (hash1, bytes1) = {
        let (h, b) = repaired.iter().next_back().expect("last chunk");
        (h.clone(), b.clone())
    };
    let chunk1 = shared.join(&hash1[..2]).join(format!("{hash1}.chunk"));
    let truncated = bytes1[..bytes1.len() / 2].to_vec();
    fs::write(&chunk1, &truncated).expect("truncate shared chunk");
    assert!(
        check_shared_cas(&shared).is_err(),
        "P-BB-24-5: truncated shared chunk must fail dual-hash validation"
    );
    restart_worker(&cluster, 0, true, "P-BB-24-5");
    let out_trunc = cluster.home.sb.path("out_trunc");
    let trunc = render_sequence(
        &cluster.home.sb,
        "shot",
        "P-BB-24-5",
        &out_trunc,
        Some(&wid),
        &[],
    );
    trunc.assert_ok("P-BB-24-5");
    let _ = complete_jobs(&cluster.home, "shot", 3, "P-BB-24-5");
    let repaired2 = wait_shared_settled(&shared, "P-BB-24-5");
    assert_eq!(
        repaired2.get(&hash1),
        Some(&bytes1),
        "P-BB-24-5: truncated chunk {hash1} was not repaired to its original bytes"
    );
    let trunc_stats = verify_frames(&out_trunc, &[1, 2], "P-BB-24-5");
    for (base_img, trunc_img) in cold_stats.iter().zip(&trunc_stats) {
        let diff = image_diff(base_img, trunc_img).expect("image diff");
        assert!(
            diff.mae <= 2.0,
            "P-BB-24-5: truncated-chunk repair pixels diverged: MAE={}",
            diff.mae
        );
    }
}

/// P-BB-24-5: a symlinked shared CAS root is refused without writing through
/// the symlink; the worker falls back to its local CAS and completes the job.
#[test]
fn t_bb_24_5_shared_cas_symlink_root_falls_back_local() {
    if require_cycles("P-BB-24-5").is_none() {
        return;
    }
    let mut cluster = FarmCluster::new("t24-cas-symlink", 1).expect("cluster");
    let real = cluster.home.sb.root.join("shared-real");
    let link = cluster.home.sb.root.join("shared-link");
    fs::create_dir_all(&real).expect("create real shared dir");
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&real, fs::Permissions::from_mode(0o700));
    }
    std::os::unix::fs::symlink(&real, &link).expect("symlink shared root");
    cluster.workers[0]
        .sb
        .extra_env
        .push(("BAKU_SHARED_CACHE_DIR".into(), pstr(&link)));
    cluster.pair_all("shot", BOOT_WAIT).expect("pair worker");
    install_scene(&cluster.home.sb, "shot", "P-BB-24-5", CUBE_SCENE_BLOOD);
    let wid = cluster.worker_ids[0].clone();
    let out_dir = cluster.home.sb.path("out_symlink");
    let out = render_sequence(
        &cluster.home.sb,
        "shot",
        "P-BB-24-5",
        &out_dir,
        Some(&wid),
        &[],
    );
    out.assert_ok("P-BB-24-5");
    let _ = complete_jobs(&cluster.home, "shot", 1, "P-BB-24-5");
    let _ = verify_frames(&out_dir, &[1, 2], "P-BB-24-5");
    let mut written = Vec::new();
    walk_files(&real, &mut written);
    assert!(
        written.is_empty(),
        "P-BB-24-5: symlinked shared CAS root accepted writes through symlink: {written:?}"
    );
    let local_cache = cluster.workers[0].sb.state_dir.join("farm/cache");
    let (local_manifests, local_chunks) = cas_layout_counts(&local_cache);
    assert!(
        local_manifests >= 1 && local_chunks >= 1,
        "P-BB-24-5: worker did not fall back to local CAS on refused shared root (manifests={local_manifests}, chunks={local_chunks})"
    );
}

// ---------------------------------------------------------------------------
// P-BB-24-6 / P-BB-24-16: worker restart, torn journal tail, warm cache reuse.
// ---------------------------------------------------------------------------

/// P-BB-24-6: a torn manifest tail is ignored on worker restart, orphan
/// manifest temp files are swept, the valid cached chunks survive and avoid
/// re-upload, and the warm render matches the cold pixels.
#[test]
fn t_bb_24_6_worker_restart_torn_journal_and_cache_reuse() {
    if require_cycles("P-BB-24-6").is_none() {
        return;
    }
    let cluster = FarmCluster::new("t24-journal", 1).expect("cluster");
    cluster.pair_all("shot", BOOT_WAIT).expect("pair worker");
    install_scene(&cluster.home.sb, "shot", "P-BB-24-6", CUBE_SCENE_BLOOD);
    let wid = cluster.worker_ids[0].clone();
    let out_cold = cluster.home.sb.path("out_cold");
    let cold = render_sequence(
        &cluster.home.sb,
        "shot",
        "P-BB-24-6",
        &out_cold,
        Some(&wid),
        &[],
    );
    cold.assert_ok("P-BB-24-6");
    let jobs = complete_jobs(&cluster.home, "shot", 1, "P-BB-24-6");
    let cold_input = jobs[0]
        .get("home_bytes_sent")
        .and_then(Value::as_u64)
        .expect("cold home_bytes_sent");
    assert!(
        cold_input > 0,
        "P-BB-24-6: cold job uploaded no bytes: {}",
        jobs[0]
    );
    let cold_stats = verify_frames(&out_cold, &[1, 2], "P-BB-24-6");

    cluster.workers[0].kill_broker(libc::SIGKILL);
    let manifests_dir = cluster.workers[0]
        .sb
        .state_dir
        .join("farm/cache/manifests");
    let manifest = fs::read_dir(&manifests_dir)
        .expect("read worker manifests dir")
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.ends_with(".bkmf"))
                && p.is_file()
        })
        .expect("P-BB-24-6: cold job left no .bkmf manifest");
    let manifest_len = fs::metadata(&manifest).expect("stat manifest").len();
    assert!(
        manifest_len >= 64,
        "P-BB-24-6: cold job left no manifest records (len={manifest_len})"
    );
    {
        use std::io::Write;
        let mut file = fs::OpenOptions::new()
            .append(true)
            .open(&manifest)
            .expect("open manifest append");
        file.write_all(&[0xff_u8; 17]).expect("append torn tail");
    }
    let orphan = manifests_dir.join(".tmp.999");
    fs::write(&orphan, b"orphan manifest temp").expect("write orphan manifest temp");
    cluster.workers[0]
        .resume_worker(&[])
        .expect("resume worker after torn manifest");
    cluster
        .wait_remote_workers_idle(BOOT_WAIT)
        .expect("worker idle after resume");
    let out_warm = cluster.home.sb.path("out_warm");
    let warm = render_sequence(
        &cluster.home.sb,
        "shot",
        "P-BB-24-6",
        &out_warm,
        Some(&wid),
        &[],
    );
    warm.assert_ok("P-BB-24-6");
    let jobs = complete_jobs(&cluster.home, "shot", 2, "P-BB-24-6");
    let warm_job = &jobs[0];
    assert!(
        warm_job
            .get("cache_hit_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0,
        "P-BB-24-6: warm restart lost cached chunks after torn journal: {warm_job}"
    );
    assert!(
        warm_job
            .get("home_bytes_sent")
            .and_then(Value::as_u64)
            .unwrap_or(u64::MAX)
            < cold_input,
        "P-BB-24-6: warm restart re-uploaded the scene: {warm_job}"
    );
    let warm_stats = verify_frames(&out_warm, &[1, 2], "P-BB-24-6");
    for (cold_img, warm_img) in cold_stats.iter().zip(&warm_stats) {
        let diff = image_diff(cold_img, warm_img).expect("image diff");
        assert!(
            diff.mae <= 2.0,
            "P-BB-24-6: restarted worker pixels diverged: MAE={}",
            diff.mae
        );
    }
    let leftovers: Vec<String> = fs::read_dir(&manifests_dir)
        .expect("read manifests dir after warm render")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(".tmp."))
        .collect();
    assert!(
        !orphan.exists() && leftovers.is_empty(),
        "P-BB-24-6: worker restart left orphan manifest temp files: {leftovers:?}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-24-12: linked assets + external PNG texture sync + outside-root refusal.
// ---------------------------------------------------------------------------

/// P-BB-24-12: a linked .blend master and its external PNG texture under
/// BAKU_FARM_ASSET_ROOT are staged to a remote worker (green pixel oracle), and
/// an asset outside that root is refused cleanly before any farm job exists.
#[test]
fn t_bb_24_12_linked_assets_texture_sync_and_outside_root_refused() {
    if require_cycles("P-BB-24-12").is_none() {
        return;
    }
    let mut cluster = FarmCluster::new("t24-linked", 1).expect("cluster");
    let studio = cluster.home.sb.work_dir.clone();
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_ASSET_ROOT".into(), pstr(&studio)));
    let assets = studio.join("assets");
    fs::create_dir_all(&assets).expect("create studio assets");
    write_solid_png(&assets.join("green.png"), 64, 64, [10, 240, 20, 255])
        .expect("write green texture png");
    let master = write_script(&cluster.home.sb, "master.blood", MASTER_TEX_BLOOD);
    run_script_in(&cluster.home.sb, "author", "P-BB-24-12", &assets, &master);
    let stage = write_script(
        &cluster.home.sb,
        "shot_stage.blood",
        &stage_scene_blood("shot.blend"),
    );
    run_script_in(&cluster.home.sb, "shot", "P-BB-24-12", &studio, &stage);
    let shot_blend = studio.join("shot.blend");
    assert!(
        shot_blend.is_file(),
        "P-BB-24-12: shot.blend missing at {}",
        shot_blend.display()
    );

    cluster.pair_all("render", BOOT_WAIT).expect("pair worker");
    load_linked_asset(
        &cluster.home.sb,
        "render",
        "P-BB-24-12",
        &shot_blend,
        &assets.join("master.blend"),
        "Hero",
    );
    let wid = cluster.worker_ids[0].clone();
    let out_linked = cluster.home.sb.path("out_linked");
    let rendered = render_sequence(
        &cluster.home.sb,
        "render",
        "P-BB-24-12",
        &out_linked,
        Some(&wid),
        &[],
    );
    rendered.assert_ok("P-BB-24-12");
    let jobs = complete_jobs(&cluster.home, "render", 1, "P-BB-24-12");
    let job = &jobs[0];
    assert!(
        job.get("home_bytes_sent")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0,
        "P-BB-24-12: linked bundle upload not accounted: {job}"
    );
    assert!(
        job_lane_verified(job, &wid).is_some_and(|v| v >= 2),
        "P-BB-24-12: worker lane did not render linked scene: {job}"
    );
    let stats = verify_frames(&out_linked, &[1, 2], "P-BB-24-12");
    for (idx, img) in stats.iter().enumerate() {
        let roi = img.roi_mean(24, 24, 104, 104);
        assert!(
            roi[1] > roi[0] * 1.35 && roi[1] > roi[2] * 1.35 && roi[1] > 5.0,
            "P-BB-24-12: frame {} remote pixels not green-dominant (mean rgb {:.1},{:.1},{:.1})",
            idx + 1,
            roi[0],
            roi[1],
            roi[2]
        );
    }

    // Baku allows regular sibling assets outside BAKU_FARM_ASSET_ROOT by
    // rewriting them into a sandboxed `_ext/` slot, but refuses sensitive
    // credential/system paths (including `.ssh`) with `asset_outside_root`
    // before a worker job is created.
    let outside = cluster.home.sb.root.join(".ssh");
    fs::create_dir_all(&outside).expect("create denied asset dir");
    let outside_master = write_script(
        &cluster.home.sb,
        "outside_master.blood",
        OUTSIDE_MASTER_BLOOD,
    );
    run_script_in(
        &cluster.home.sb,
        "outside_author",
        "P-BB-24-12",
        &outside,
        &outside_master,
    );
    assert!(
        outside.join("master.blend").is_file(),
        "P-BB-24-12: outside master.blend was not authored"
    );
    let bad_stage = write_script(
        &cluster.home.sb,
        "bad_stage.blood",
        &stage_scene_blood("bad.blend"),
    );
    run_script_in(
        &cluster.home.sb,
        "bad_author",
        "P-BB-24-12",
        &studio,
        &bad_stage,
    );
    let bad_blend = studio.join("bad.blend");
    assert!(
        bad_blend.is_file(),
        "P-BB-24-12: bad.blend missing at {}",
        bad_blend.display()
    );
    cluster.pair_all("bad", BOOT_WAIT).expect("grant bad session");
    load_linked_asset(
        &cluster.home.sb,
        "bad",
        "P-BB-24-12",
        &bad_blend,
        &outside.join("master.blend"),
        "Hero",
    );
    let out_bad = cluster.home.sb.path("out_bad");
    let refused = render_sequence(
        &cluster.home.sb,
        "bad",
        "P-BB-24-12",
        &out_bad,
        Some(&wid),
        &[],
    );
    let err = refused
        .assert_err("P-BB-24-12")
        .err_json()
        .expect("structured render error");
    assert_eq!(
        err.pointer("/error/code").and_then(Value::as_str),
        Some("INVALID_STATE"),
        "P-BB-24-12: outside-root asset must fail with INVALID_STATE: {err}"
    );
    assert_eq!(
        err.pointer("/error/details/reason").and_then(Value::as_str),
        Some("asset_outside_root"),
        "P-BB-24-12: expected asset_outside_root detail: {err}"
    );
    assert!(
        !frame_path(&out_bad, 1).exists() && !frame_path(&out_bad, 2).exists(),
        "P-BB-24-12: refused outside-root render wrote frames"
    );
    let status = cluster.home.status().expect("home status");
    let bad_jobs = status
        .pointer("/farm/jobs")
        .and_then(Value::as_array)
        .map(|jobs| {
            jobs.iter()
                .filter(|j| j.get("session").and_then(Value::as_str) == Some("bad"))
                .count()
        })
        .unwrap_or(0);
    assert_eq!(
        bad_jobs, 0,
        "P-BB-24-12: refused outside-root render created a farm job: {status}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-24-9: synthetic BSNOW002 / BFLUID01 simulation bundle staging.
// ---------------------------------------------------------------------------

fn read_u32_le_at(bytes: &[u8], pos: usize) -> Option<u32> {
    let raw: [u8; 4] = bytes.get(pos..pos + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(raw))
}

fn read_str_at(bytes: &[u8], pos: usize) -> Option<(String, usize)> {
    let len = read_u32_le_at(bytes, pos)? as usize;
    let start = pos + 4;
    let raw = bytes.get(start..start + len)?;
    Some((std::str::from_utf8(raw).ok()?.to_owned(), start + len))
}

fn parse_basimsrc(blend: &[u8]) -> Option<(Vec<String>, Vec<String>)> {
    let magic = b"BASIMSRC";
    let start = blend
        .windows(magic.len())
        .position(|window| window == magic)?;
    let mut pos = start + 8;
    if read_u32_le_at(blend, pos)? != 1 {
        return None;
    }
    pos += 4;
    let snow_count = read_u32_le_at(blend, pos)? as usize;
    pos += 4;
    let mut snow_dirs = Vec::new();
    for _ in 0..snow_count {
        pos += 4;
        let (dir, next) = read_str_at(blend, pos)?;
        pos = next;
        snow_dirs.push(dir);
        pos += 4;
        pos += 4;
        let flags = read_u32_le_at(blend, pos)?;
        pos += 4;
        pos += 8;
        for _ in 0..3 {
            let (_, next) = read_str_at(blend, pos)?;
            pos = next;
        }
        if flags & 2 != 0 {
            let targets = read_u32_le_at(blend, pos)? as usize;
            pos += 4;
            for _ in 0..targets {
                pos += 4;
                let (_, next) = read_str_at(blend, pos)?;
                pos = next;
                pos += 8;
            }
        }
    }
    let liquid_count = read_u32_le_at(blend, pos)? as usize;
    pos += 4;
    let mut liquid_dirs = Vec::new();
    for _ in 0..liquid_count {
        pos += 4;
        let (dir, next) = read_str_at(blend, pos)?;
        pos = next;
        liquid_dirs.push(dir);
        pos += 4;
        for _ in 0..3 {
            let (_, next) = read_str_at(blend, pos)?;
            pos = next;
        }
    }
    Some((snow_dirs, liquid_dirs))
}

fn put_u32_at(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_f32_at(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64_at(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn write_snow_frame(dir: &Path, frame: u32, shift: f32, z: f32) {
    const PAD: u8 = 0xa5;
    let chunks_dir = dir.join("chunks");
    fs::create_dir_all(&chunks_dir).expect("create snow chunks dir");
    let mut v1 = vec![PAD; 256];
    let positions = 128usize;
    let normals = 176usize;
    let surface = 192usize;
    let velocities = 208usize;
    let indices = 240usize;
    let verts = [
        [-1.0_f32 + shift, -1.0_f32, z],
        [1.0_f32 + shift, -1.0_f32, z],
        [shift, 1.0_f32, z + 0.2_f32],
    ];
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for point in &verts {
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    for axis in 0..3 {
        put_f32_at(&mut v1, positions + axis * 4, min[axis]);
        put_f32_at(&mut v1, positions + 12 + axis * 4, max[axis]);
    }
    let mut scale = [0.0_f32; 3];
    for axis in 0..3 {
        let extent = max[axis] - min[axis];
        if extent > 0.0 {
            scale[axis] = 65535.0 / extent;
        }
    }
    for (idx, point) in verts.iter().enumerate() {
        let base = positions + 24 + idx * 6;
        for axis in 0..3 {
            let q = if scale[axis] > 0.0 {
                ((point[axis] - min[axis]) * scale[axis])
                    .round()
                    .clamp(0.0, 65535.0) as u16
            } else {
                0u16
            };
            v1[base + axis * 2..base + axis * 2 + 2].copy_from_slice(&q.to_le_bytes());
        }
    }
    for idx in 0..3 {
        let nb = normals + idx * 4;
        v1[nb..nb + 4].fill(0);
        let sb = surface + idx * 4;
        v1[sb..sb + 4].copy_from_slice(&[230, 230, 230, 255]);
    }
    v1[velocities..velocities + 18].fill(0);
    for (idx, value) in [0u32, 1, 2].iter().enumerate() {
        put_u32_at(&mut v1, indices + idx * 4, *value);
    }
    let checksum = blake3::hash(&v1[128..256]);
    v1[112..128].copy_from_slice(&checksum.as_bytes()[..16]);
    v1[0..8].copy_from_slice(b"BSNOW001");
    put_u32_at(&mut v1, 8, 1);
    put_u32_at(&mut v1, 12, 0);
    put_u32_at(&mut v1, 16, frame);
    put_u32_at(&mut v1, 20, 3);
    put_u32_at(&mut v1, 24, 3);
    put_u32_at(&mut v1, 28, 0);
    put_u32_at(&mut v1, 32, 1);
    put_u32_at(&mut v1, 36, frame);
    for axis in 0..3 {
        put_f32_at(&mut v1, 40 + axis * 4, min[axis]);
        put_f32_at(&mut v1, 52 + axis * 4, max[axis]);
    }
    put_u64_at(&mut v1, 64, 128);
    put_u64_at(&mut v1, 72, 176);
    put_u64_at(&mut v1, 80, 192);
    put_u64_at(&mut v1, 88, 208);
    put_u64_at(&mut v1, 96, 240);
    put_u64_at(&mut v1, 104, 256);

    let ranges = [(128usize, 176usize), (176, 192), (192, 208), (208, 240), (240, 256)];
    let mut records: Vec<([u8; 32], u32)> = Vec::new();
    for (start, end) in ranges {
        let slice = &v1[start..end];
        let hash = *blake3::hash(slice).as_bytes();
        let blob_path = chunks_dir.join(format!("{}.bchk", hex_bytes(&hash)));
        if !blob_path.is_file() {
            let mut blob = Vec::with_capacity(1 + slice.len());
            blob.push(0u8);
            blob.extend_from_slice(slice);
            fs::write(&blob_path, &blob).expect("write snow chunk blob");
        }
        records.push((hash, slice.len() as u32));
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"BSNOW002");
    put_u32(&mut out, 2);
    put_u32(&mut out, 1);
    put_u32(&mut out, frame);
    put_u32(&mut out, records.len() as u32);
    put_u64(&mut out, 256);
    out.extend_from_slice(&v1[..128]);
    for (hash, len) in records {
        out.extend_from_slice(&hash);
        put_u32(&mut out, len);
    }
    fs::write(dir.join(format!("snow_{frame:06}.bsnow")), &out).expect("write snow frame");
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn quant_vec3(out: &mut Vec<u8>, vals: &[[f32; 3]]) {
    put_u32(out, vals.len() as u32);
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for v in vals {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(v[axis]);
            hi[axis] = hi[axis].max(v[axis]);
        }
    }
    for v in &lo {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in &hi {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let inv = [
        if hi[0] > lo[0] { 65535.0 / (hi[0] - lo[0]) } else { 0.0 },
        if hi[1] > lo[1] { 65535.0 / (hi[1] - lo[1]) } else { 0.0 },
        if hi[2] > lo[2] { 65535.0 / (hi[2] - lo[2]) } else { 0.0 },
    ];
    for axis in 0..3 {
        for v in vals {
            let q = ((v[axis] - lo[axis]) * inv[axis])
                .clamp(0.0, 65535.0)
                .round() as u16;
            out.extend_from_slice(&q.to_le_bytes());
        }
    }
}

fn encode_fluid_mesh(out: &mut Vec<u8>, positions: &[[f32; 3]]) {
    out.push(0u8);
    put_u32(out, 1);
    out.extend_from_slice(&0.0_f64.to_le_bytes());
    quant_vec3(out, positions);
    put_u32(out, 3);
    for _ in 0..3 {
        out.extend_from_slice(&0i16.to_le_bytes());
        out.extend_from_slice(&0i16.to_le_bytes());
    }
    let zeros = [[0.0_f32; 3]; 3];
    quant_vec3(out, &zeros);
    put_u32(out, 3);
    let indices = [0u32, 1, 2];
    let mut prev = 0i64;
    let mut zigzag = Vec::new();
    for idx in indices {
        let delta = i64::from(idx) - prev;
        prev = i64::from(idx);
        let d32 = delta as i32;
        zigzag.push(((d32 << 1) ^ (d32 >> 31)) as u32);
    }
    for lane in 0..4 {
        for value in &zigzag {
            out.push((value >> (lane * 8)) as u8);
        }
    }
}

fn write_bfluid_frame(dir: &Path, frame: u32, shift: f32, z: f32) {
    fs::create_dir_all(dir).expect("create liquid cache dir");
    let positions = [
        [shift - 0.5, -0.5, z],
        [shift + 0.5, -0.5, z],
        [shift, 0.5, z + 0.2],
    ];
    let mut raw = Vec::new();
    let presence = 0u8;
    raw.push(presence);
    encode_fluid_mesh(&mut raw, &positions);
    let digest = blake3::hash(&raw);
    let mut out = Vec::new();
    out.extend_from_slice(b"BFLUID01");
    put_u32(&mut out, 1);
    put_u32(&mut out, 1);
    put_u32(&mut out, frame);
    put_u32(&mut out, 0);
    put_u64(&mut out, raw.len() as u64);
    out.extend_from_slice(&digest.as_bytes()[..16]);
    out.extend_from_slice(&raw);
    fs::write(dir.join(format!("fluid_{frame:06}.bfluid")), &out).expect("write liquid frame");
}

/// P-BB-24-9: synthetic BSNOW002 (deduplicated chunk) and BFLUID01 frames are
/// attached to a saved Blood snow+liquid scene via BASIMSRC, then staged across
/// the farm as a BASIM001 sim bundle; the worker renders distinct valid frames
/// and the job reports positive fluid sample bytes.
#[test]
fn t_bb_24_9_synthetic_snow_fluid_sim_bundle_farm() {
    if require_cycles("P-BB-24-9").is_none() {
        return;
    }
    let cluster = FarmCluster::new("t24-sim", 1).expect("cluster");
    let snow_root = cluster.home.sb.path("snow_cache");
    fs::create_dir_all(&snow_root).expect("create snow root");
    let script = format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    let _ = s.snow(baku.Snow {{ cache: "{}", last_frame: 2u32, fps: 24.0f32, solids: [baku.SnowSolid.plane_z(0.0)] }})?
    s.liquid(baku.Fluid {{ min: [-0.6, -0.6, 0.0], max: [0.6, 0.6, 1.2], grid: [16u32, 16u32, 16u32], fps: 24.0f32, first: 1u32, last: 2u32, particles_per_cell: 2u32, max_particles: 2000u32, radius: 0.05f32 }})?
    let _ = s.light(baku.point(600.0, 0.2).at(2.0, -2.0, 3.0))?
    s.sky(0.25, 0.25, 0.3)?
    s.shot(baku.Shot {{ frame: 1u32, name: "Main", camera: baku.camera(45.0).at(0.0, -4.0, 2.0).look_at(0.0, 0.0, 0.4) }})?
    s.save_blend_ex("sim.blend", baku.SaveBlendOptions {{ relative_remap: true, autopack: false, compress: false, copy: false }})?
}}
"#,
        blood_lit(&pstr(&snow_root))
    );
    install_scene(&cluster.home.sb, "sim_author", "P-BB-24-9", &script);
    let blend_path = cluster.home.sb.work_dir.join("sim.blend");
    let blend = fs::read(&blend_path).unwrap_or_else(|e| {
        panic!(
            "P-BB-24-9: cannot read saved sim scene {}: {e}",
            blend_path.display()
        )
    });
    let (snow_dirs, liquid_dirs) = parse_basimsrc(&blend).unwrap_or_else(|| {
        panic!(
            "P-BB-24-9: saved scene {} carries no parsable BASIMSRC trailer",
            blend_path.display()
        )
    });
    assert_eq!(
        snow_dirs.len(),
        1,
        "P-BB-24-9: expected one persisted snow source, got {snow_dirs:?}"
    );
    assert_eq!(
        liquid_dirs.len(),
        1,
        "P-BB-24-9: expected one persisted liquid source, got {liquid_dirs:?}"
    );
    let snow_dir = PathBuf::from(&snow_dirs[0]);
    let liquid_dir = PathBuf::from(&liquid_dirs[0]);
    write_snow_frame(&snow_dir, 1, 0.0, 0.1);
    write_snow_frame(&snow_dir, 2, 0.75, 0.1);
    write_bfluid_frame(&liquid_dir, 1, 0.0, 0.2);
    write_bfluid_frame(&liquid_dir, 2, 0.75, 0.2);

    cluster.pair_all("sim", BOOT_WAIT).expect("pair worker");
    open_blend(&cluster.home.sb, "sim", "P-BB-24-9", &blend_path);
    let wid = cluster.worker_ids[0].clone();
    let out_dir = cluster.home.sb.path("out_sim");
    let rendered = render_sequence(
        &cluster.home.sb,
        "sim",
        "P-BB-24-9",
        &out_dir,
        Some(&wid),
        &[],
    );
    rendered.assert_ok("P-BB-24-9");
    let jobs = complete_jobs(&cluster.home, "sim", 1, "P-BB-24-9");
    let job = &jobs[0];
    assert!(
        job.get("fluid_sample_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0,
        "P-BB-24-9: sim job did not account fluid_sample_bytes: {job}"
    );
    assert!(
        job.get("max_fluid_slice_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0,
        "P-BB-24-9: sim job did not account max_fluid_slice_bytes: {job}"
    );
    assert!(
        job.get("home_bytes_sent")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0,
        "P-BB-24-9: sim job uploaded no bytes: {job}"
    );
    let stats = verify_frames(&out_dir, &[1, 2], "P-BB-24-9");
    let diff = image_diff(&stats[0], &stats[1]).expect("image diff between sim frames");
    assert!(
        diff.changed_frac > 0.01 || diff.mae > 0.5,
        "P-BB-24-9: per-frame synthetic sim geometry did not change rendered pixels (MAE={}, changed={})",
        diff.mae,
        diff.changed_frac
    );
}

// ---------------------------------------------------------------------------
// P-BB-24-18: GPU fluid/snow farm sequence (opt-in --gpu).
// ---------------------------------------------------------------------------

/// P-BB-24-18: live GPU snow/fluid farm sequence on paired GPU home+worker;
/// tiny grid/frames only. Ignored unless BA_TEAR_GPU=1.
#[test]
#[ignore = "gpu"]
fn gpu_bb_24_18_live_gpu_snow_farm_sequence() {
    require_gpu("P-BB-24-18");
    if require_cycles("P-BB-24-18").is_none() {
        return;
    }
    let policy = json!({ "loopback": true, "device": "GPU" });
    let home = FarmNode::with_policy(
        "t24-gpu",
        "home",
        &policy,
        SandboxOpts {
            gpu: true,
            ..SandboxOpts::default()
        },
    )
    .expect("gpu home");
    let worker = FarmNode::with_policy(
        "t24-gpu",
        "w0",
        &policy,
        SandboxOpts {
            gpu: true,
            ..SandboxOpts::default()
        },
    )
    .expect("gpu worker");
    let wid = worker.id().expect("worker id");
    let host_out = home
        .sb
        .ba_session("gpu", &["worker", "host", wid.as_str()])
        .expect("worker host");
    host_out.assert_ok("P-BB-24-18");
    let ticket = host_out.stdout.trim().to_owned();
    if !ticket.is_empty() {
        let mut stdin = ticket.into_bytes();
        stdin.push(b'\n');
        let join_out = worker
            .sb
            .ba_stdin(&["worker", "join", "-"], &stdin)
            .expect("worker join");
        join_out.assert_ok("P-BB-24-18");
    }
    home.wait_status(BOOT_WAIT, "P-BB-24-18: gpu worker idle", |st| {
        st.pointer("/farm/workers")
            .and_then(Value::as_array)
            .is_some_and(|rows| {
                rows.iter()
                    .any(|w| w.get("id").and_then(Value::as_str) == Some(wid.as_str())
                        && w.get("state").and_then(Value::as_str) == Some("idle"))
            })
    })
    .expect("gpu worker idle");
    let cache = home.sb.path("gpu_snow_cache");
    fs::create_dir_all(&cache).expect("create gpu snow cache");
    let script = format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    let snow = s.snow(baku.Snow {{
        cache: "{}",
        cell: 0.05f32,
        min: [-0.5, -0.5, -0.05],
        max: [0.5, 0.5, 0.6],
        last_frame: 2u32,
        solids: [baku.SnowSolid.plane_z(0.0)],
    }})?
    s.snow_apply_contact(snow, 2u32)?
    let _ = s.light(baku.point(600.0, 0.2).at(2.0, -2.0, 3.0))?
    s.sky(0.25, 0.25, 0.3)?
    s.shot(baku.Shot {{ frame: 1u32, name: "Main", camera: baku.camera(45.0).at(0.0, -4.0, 2.0).look_at(0.0, 0.0, 0.3) }})?
}}
"#,
        blood_lit(&pstr(&cache))
    );
    let script_path = home.sb.path("gpu_scene.blood");
    fs::write(&script_path, script.as_bytes()).expect("write gpu script");
    let run_out = home
        .sb
        .run_blood_file("gpu", &script_path, &["--no-qa"])
        .expect("run gpu snow script");
    run_out.assert_ok("P-BB-24-18");
    let out_dir = home.sb.path("out_gpu_sim");
    let out_s = pstr(&out_dir);
    let out = home
        .sb
        .ba_session(
            "gpu",
            &[
                "render.sequence",
                "--out_dir",
                out_s.as_str(),
                "--frames",
                "1,2",
                "--engine",
                "CYCLES",
                "--device",
                "GPU",
                "--width",
                "128",
                "--height",
                "128",
                "--samples",
                "1",
                "--farm-calibration",
                "off",
                "--worker",
                wid.as_str(),
            ],
        )
        .expect("spawn gpu render.sequence");
    out.assert_ok("P-BB-24-18");
    let _ = complete_jobs(&home, "gpu", 1, "P-BB-24-18");
    let _ = verify_frames(&out_dir, &[1, 2], "P-BB-24-18");
}
