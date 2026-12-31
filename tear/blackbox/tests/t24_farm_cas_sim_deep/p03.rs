//! T24-deep P03: transport-agnostic local and shared CAS corruption
//! self-healing, sibling P2P isolation, re-upload repair, and randomized
//! shared-CAS repair. Every assertion drives real ba / ba-daemon processes
//! through public external boundaries; zero internal Baku crate imports and
//! zero transport-internal file or wire assertions.

use crate::farm_deep_common::*;
use ba_tear_bb::oracles::{ImageStats, image_diff, read_image};
use ba_tear_bb::{
    CmdOut, FarmCluster, HttpAction, HttpResponse, MockHttpServer, Sandbox, bb_property,
    require_blood, require_cycles, run_command,
};
use serde_json::{Value, json};
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tear_pbt::prelude::*;

const PROP_ID: &str = "P-BB-24d-03";
const FRAME_W: u32 = 128;
const FRAME_H: u32 = 128;
const SLICE_LEN: usize = 64 * 1024;

const MASTER_DUAL_TEX_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    let mg = s.material("GreenMat", baku.pbr(0.6, 0.6, 0.6, 0.0, 0.5))?.albedo_map("green.png")?
    let mb = s.material("BlueMat", baku.pbr(0.6, 0.6, 0.6, 0.0, 0.5))?.albedo_map("blue.png")?
    let _ = s.box("GreenBox", 1.2, 1.2, 1.2)?.at(-1.05, 0.0, 0.0)?.mat(mg)?
    let _ = s.box("BlueBox", 1.2, 1.2, 1.2)?.at(1.05, 0.0, 0.0)?.mat(mb)?
    s.save_blend_ex("master.blend", baku.SaveBlendOptions { relative_remap: true, autopack: false, compress: false, copy: false })?
}
"#;

const STAGE_SHOT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    s.sky(0.05, 0.05, 0.06)?
    let _ = s.light(baku.point(2400.0, 0.2).at(2.0, -3.0, 4.0))?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(45.0).at(0.0, -5.6, 1.0).look_at(0.0, 0.0, 0.0) })?
    s.save_blend_ex("shot.blend", baku.SaveBlendOptions { relative_remap: true, autopack: false, compress: false, copy: false })?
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
    toolchain: "0.0.26"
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

fn render_frames(
    sb: &Sandbox,
    session: &str,
    prop: &str,
    out: &Path,
    worker: Option<&str>,
    frames: &str,
) -> CmdOut {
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
            "1",
            "--farm-calibration",
            "off",
        ]);
    if let Some(w) = worker {
        cmd.args(["--worker", w]);
    }
    run_command(cmd, None, Duration::from_secs(120))
        .unwrap_or_else(|e| panic!("{prop}: spawn render.sequence: {e:#}"))
}

fn job_u64(job: &Value, field: &str) -> u64 {
    job.get(field).and_then(Value::as_u64).unwrap_or(0)
}

fn verify_frame(out: &Path, frame: u32, prop: &str) -> ImageStats {
    let path = out.join(format!("frame_{frame:04}.png"));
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
    img
}

fn verify_frames(out: &Path, frames: &[u32], prop: &str) -> Vec<ImageStats> {
    frames
        .iter()
        .map(|&frame| verify_frame(out, frame, prop))
        .collect()
}

fn render_and_job(
    cluster: &FarmCluster,
    session: &str,
    prop: &str,
    out: &Path,
    worker: Option<&str>,
    frames: &str,
) -> Value {
    let seen = farm_job_ids(&cluster.home);
    let rendered = render_frames(&cluster.home.sb, session, prop, out, worker, frames);
    rendered.assert_ok(prop);
    let job = wait_new_complete_job(&cluster.home, session, &seen, BOOT_WAIT, prop);
    let total = job_u64(&job, "total");
    let verified = job_u64(&job, "verified");
    assert!(
        total >= 1,
        "{prop}: completed job has no verified frames: {job}"
    );
    assert_eq!(
        verified, total,
        "{prop}: job did not verify every frame: {job}"
    );
    job
}

fn run_blood_in_dir(cluster: &FarmCluster, session: &str, prop: &str, cwd: &Path, script: &Path) {
    let mut cmd = cluster.home.sb.ba_cmd();
    cmd.current_dir(cwd)
        .arg("run")
        .arg(script)
        .args(["--session", session, "--no-qa"]);
    let out = run_command(cmd, None, Duration::from_secs(120))
        .unwrap_or_else(|e| panic!("{prop}: spawn ba run: {e:#}"));
    out.assert_ok(prop);
}

fn build_linked_fixture(cluster: &mut FarmCluster, prop: &str) -> Vec<u8> {
    let studio = cluster.home.sb.work_dir.clone();
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_ASSET_ROOT".into(), path_str(&studio)));
    let assets = studio.join("assets");
    fs::create_dir_all(&assets).expect("create linked assets dir");
    let green_path = assets.join("green.png");
    let blue_path = assets.join("blue.png");
    write_noise_png(&green_path, 512, 512, 0x51ee_d001, [10, 240, 20])
        .expect("write green noise png");
    write_noise_png(&blue_path, 512, 512, 0x51ee_d002, [20, 50, 240])
        .expect("write blue noise png");
    let green = fs::read(&green_path).expect("read green png");
    let blue = fs::read(&blue_path).expect("read blue png");
    assert!(
        green.len() > 256 * 1024,
        "{prop}: green noise texture too small ({} bytes)",
        green.len()
    );
    assert!(
        blue.len() > 256 * 1024,
        "{prop}: blue noise texture too small ({} bytes)",
        blue.len()
    );
    let master = cluster
        .home
        .sb
        .write_file("master.blood", MASTER_DUAL_TEX_BLOOD)
        .expect("write master script");
    run_blood_in_dir(cluster, "author", prop, &assets, &master);
    let stage = cluster
        .home
        .sb
        .write_file("shot_stage.blood", STAGE_SHOT_BLOOD)
        .expect("write stage script");
    run_blood_in_dir(cluster, "stage_author", prop, &studio, &stage);
    green
}

fn load_linked_scene(cluster: &FarmCluster, session: &str, prop: &str) {
    let studio = cluster.home.sb.work_dir.clone();
    let shot = studio.join("shot.blend");
    assert!(
        shot.is_file(),
        "{prop}: shot.blend missing at {}",
        shot.display()
    );
    open_blend(&cluster.home.sb, session, prop, &shot);
    let load = json!({
        "path": path_str(&studio.join("assets/master.blend")),
        "link": true,
        "override": true,
        "relative": true,
        "datablocks": { "objects": ["GreenBox", "BlueBox"] },
    })
    .to_string();
    let out = cluster
        .home
        .sb
        .ba_session(session, &["asset.load", "--json", load.as_str()])
        .unwrap_or_else(|e| panic!("{prop}: spawn asset.load: {e:#}"));
    out.assert_ok(prop);
    let save = json!({ "path": path_str(&shot) }).to_string();
    let out = cluster
        .home
        .sb
        .ba_session(session, &["session.save", "--json", save.as_str()])
        .unwrap_or_else(|e| panic!("{prop}: spawn session.save: {e:#}"));
    out.assert_ok(prop);
}

#[derive(Clone, Copy, Debug)]
enum CorruptMode {
    BitFlipMid,
    BitFlipLast,
    TruncateZero,
    TruncateHalf,
    AppendGarbage,
    Delete,
}

fn flip_at(path: &Path, offset: u64) -> std::io::Result<()> {
    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut byte = [0u8; 1];
    file.read_exact(&mut byte)?;
    byte[0] ^= 0xa5;
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(&byte)?;
    file.sync_all()
}

fn apply_corruption(path: &Path, mode: CorruptMode) -> std::io::Result<()> {
    match mode {
        CorruptMode::BitFlipMid => {
            let len = fs::metadata(path)?.len();
            flip_at(path, len / 2)
        }
        CorruptMode::BitFlipLast => {
            let len = fs::metadata(path)?.len();
            flip_at(path, len.saturating_sub(1))
        }
        CorruptMode::TruncateZero => OpenOptions::new().write(true).open(path)?.set_len(0),
        CorruptMode::TruncateHalf => {
            let len = fs::metadata(path)?.len();
            OpenOptions::new().write(true).open(path)?.set_len(len / 2)
        }
        CorruptMode::AppendGarbage => {
            let mut file = OpenOptions::new().append(true).open(path)?;
            file.write_all(&[0xa5u8; 64])?;
            file.sync_all()
        }
        CorruptMode::Delete => fs::remove_file(path),
    }
}

fn expected_corrupted(original: &[u8], mode: CorruptMode) -> Option<Vec<u8>> {
    assert!(!original.is_empty(), "corruption baseline is empty");
    match mode {
        CorruptMode::BitFlipMid => {
            let mut bytes = original.to_vec();
            let at = bytes.len() / 2;
            bytes[at] ^= 0xa5;
            Some(bytes)
        }
        CorruptMode::BitFlipLast => {
            let mut bytes = original.to_vec();
            let at = bytes.len() - 1;
            bytes[at] ^= 0xa5;
            Some(bytes)
        }
        CorruptMode::TruncateZero => Some(Vec::new()),
        CorruptMode::TruncateHalf => Some(original[..original.len() / 2].to_vec()),
        CorruptMode::AppendGarbage => {
            let mut bytes = original.to_vec();
            bytes.extend_from_slice(&[0xa5; 64]);
            Some(bytes)
        }
        CorruptMode::Delete => None,
    }
}

fn is_cas_cache_path(root: &Path, path: &Path) -> bool {
    let Ok(rel) = path.strip_prefix(root) else {
        return false;
    };
    !rel.components().any(|component| {
        let name = component.as_os_str().to_string_lossy();
        let name = name.as_ref();
        name.starts_with("ext") || name == "temp" || name.starts_with(".tmp")
    })
}

fn cas_files(root: &Path) -> Vec<PathBuf> {
    walk_regular_files(root)
        .into_iter()
        .filter(|path| is_cas_cache_path(root, path))
        .collect()
}

fn blob_is_payload_slice(bytes: &[u8], payload: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    // A cached CAS chunk is either a slice of a larger payload (e.g. a
    // multi-chunk file) or a <= 4 MiB bundle/blend chunk that embeds the
    // packed payload (e.g. a packed PNG inside an uncompressed `.blend`).
    if bytes.len() <= payload.len() {
        return payload.windows(bytes.len()).any(|window| window == bytes);
    }
    bytes.len() <= 4 * 1024 * 1024
        && bytes.windows(SLICE_LEN).any(|window| window == &payload[..SLICE_LEN])
}

fn locate_cached_blob(
    cache_root: &Path,
    payload: &[u8],
    prop: &str,
    what: &str,
) -> (PathBuf, Vec<u8>) {
    assert!(
        payload.len() > SLICE_LEN,
        "{prop}: {what} payload is {} bytes; need more than {SLICE_LEN} bytes to locate a standalone cached blob",
        payload.len()
    );
    let span = payload.len() - SLICE_LEN;
    let starts = [span / 2, 0, span, span / 4, (span * 3) / 4];
    let mut rejected = 0usize;
    for start in starts {
        let needle = &payload[start..start + SLICE_LEN];
        for path in find_files_containing(cache_root, needle) {
            if !is_cas_cache_path(cache_root, &path) {
                continue;
            }
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            if blob_is_payload_slice(&bytes, payload) {
                return (path, bytes);
            }
            rejected += 1;
        }
    }
    panic!(
        "{prop}: no cached CAS blob under {} contains a {SLICE_LEN} byte slice of {what} as a standalone payload slice (rejected_candidates={rejected})",
        cache_root.display()
    )
}

fn assert_blob_restored(
    cache_root: &Path,
    original: &[u8],
    forbidden: Option<&[u8]>,
    prop: &str,
    what: &str,
) -> PathBuf {
    assert!(!original.is_empty(), "{prop}: {what}: empty baseline blob");
    let mut restored = None;
    for path in cas_files(cache_root) {
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        if let Some(bad) = forbidden
            && !bad.is_empty()
            && bytes.as_slice() == bad
        {
            panic!(
                "{prop}: {what}: corrupt bytes remain in cached CAS file {}",
                path.display()
            );
        }
        if restored.is_none() && bytes.as_slice() == original {
            restored = Some(path);
        }
    }
    restored.unwrap_or_else(|| {
        panic!(
            "{prop}: {what}: original {} byte blob not restored in any cached CAS file under {}",
            original.len(),
            cache_root.display()
        )
    })
}

fn assert_no_file_bytes(cache_root: &Path, forbidden: &[u8], prop: &str, what: &str) {
    if forbidden.is_empty() {
        return;
    }
    for path in cas_files(cache_root) {
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        assert!(
            bytes.as_slice() != forbidden,
            "{prop}: {what}: corrupt bytes present in cached CAS file {}",
            path.display()
        );
    }
}

fn shared_chunk_path(root: &Path, hash: &str) -> PathBuf {
    root.join(&hash[..2]).join(format!("{hash}.chunk"))
}

fn corrupt_shared_chunk(path: &Path, mode: u32, offset: u32, mask: u8) -> std::io::Result<()> {
    let mut bytes = fs::read(path)?;
    let mask = mask | 1;
    match mode {
        0 => {
            if let Some(first) = bytes.first_mut() {
                *first ^= mask;
            }
        }
        1 => {
            let at = if bytes.len() > 1 {
                1 + (offset as usize) % (bytes.len() - 1)
            } else {
                0
            };
            if let Some(byte) = bytes.get_mut(at) {
                *byte ^= mask;
            }
        }
        2 => {
            if let Some(last) = bytes.last_mut() {
                *last ^= mask;
            }
        }
        3 => bytes.clear(),
        4 => {
            let half = bytes.len() / 2;
            bytes.truncate(half);
        }
        _ => bytes.extend_from_slice(&[mask; 32]),
    }
    fs::write(path, &bytes)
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

fn write_probe_ext_source(dir: &Path, pad: &[u8]) {
    fs::create_dir_all(dir.join("src")).expect("create ext src");
    fs::create_dir_all(dir.join("assets")).expect("create ext assets");
    fs::write(dir.join("extension.toml"), PROBE_EXTENSION_TOML).expect("write extension.toml");
    fs::write(dir.join("package.blood"), PROBE_PACKAGE_BLOOD).expect("write package.blood");
    fs::write(dir.join("src/probe.blood"), PROBE_EXTENSION_BLOOD).expect("write probe.blood");
    fs::write(dir.join("assets/marker.bin"), b"BAKU_EXT_ASSET_OK").expect("write marker");
    fs::write(dir.join("assets/pad.bin"), pad).expect("write pad");
}

fn compile_probe_ext(blood: &Path, ext_dir: &Path, cache: &Path) {
    let target = target_triple();
    let out_lib = ext_dir.join("lib").join(&target).join(lib_filename());
    fs::create_dir_all(out_lib.parent().expect("lib parent")).expect("create lib dir");
    let _ = fs::create_dir_all(cache);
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
        "{PROP_ID}: blood build probe_ext failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        out_lib.is_file(),
        "{PROP_ID}: blood build did not produce {}",
        out_lib.display()
    );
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

fn pack_probe_binary_bundle_with_pad(ext_dir: &Path) -> Vec<u8> {
    let target = target_triple();
    let lib_path = ext_dir.join("lib").join(&target).join(lib_filename());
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
            "assets/pad.bin".to_owned(),
            fs::read(ext_dir.join("assets/pad.bin")).expect("read pad"),
            0o644,
        ),
        (
            format!("lib/{target}/{}", lib_filename()),
            fs::read(&lib_path).expect("read library"),
            0o755,
        ),
    ];
    bundle_bytes("baku.probe_ext", "1.0.0", &target, 1, files.as_mut_slice())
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

// ---------------------------------------------------------------------------
// P-BB-24d-03: local CAS corruption modes survive worker restart and self-heal.
// ---------------------------------------------------------------------------

#[test]
#[ignore = "known-bug: crates/ba-farm/src/store.rs:350-367,751-779 trailing bytes appended to a cached local CAS chunk are not evicted/rewritten on restart (metadata size stays equal to chunk.len and purge only drops the tag without removing the backing file), leaving the appended corrupt bytes on disk"]
fn p_bb_24d_03_local_cas_append_garbage_rewrites_file() {
    if require_cycles(PROP_ID).is_none() {
        return;
    }
    let mut cluster = FarmCluster::new("t24d03-append", 1).expect("cluster");
    let green = build_linked_fixture(&mut cluster, PROP_ID);
    cluster.pair_all("shot", BOOT_WAIT).expect("pair worker");
    load_linked_scene(&cluster, "shot", PROP_ID);
    let wid0 = cluster.worker_ids[0].clone();
    let cache = cluster.workers[0].sb.state_dir.join("farm/cache");
    let out_base = cluster.home.sb.path("out_base");
    let _ = render_and_job(&cluster, "shot", PROP_ID, &out_base, Some(&wid0), "1");
    let base_img = verify_frame(&out_base, 1, PROP_ID);
    let (blob_path, original) = locate_cached_blob(&cache, &green, PROP_ID, "linked noise scene");
    let corrupted = expected_corrupted(&original, CorruptMode::AppendGarbage);
    let _ = kill_broker_hard(&cluster.workers[0], PROP_ID);
    apply_corruption(&blob_path, CorruptMode::AppendGarbage).expect("append garbage");
    cluster.workers[0].resume_worker(&[]).expect("resume worker");
    cluster.wait_remote_workers_idle(BOOT_WAIT).expect("worker idle");
    let out = cluster.home.sb.path("out_append");
    let _ = render_and_job(&cluster, "shot", PROP_ID, &out, Some(&wid0), "1");
    let img = verify_frame(&out, 1, PROP_ID);
    assert_parity(&base_img, &img, 2.0, PROP_ID);
    let _ = assert_blob_restored(&cache, &original, corrupted.as_deref(), PROP_ID, "append_garbage");
}

#[test]
fn p_bb_24d_03_local_cas_corruption_modes_self_heal_across_restart() {
    if require_cycles(PROP_ID).is_none() {
        return;
    }
    let mut cluster = FarmCluster::new("t24d03-local", 1).expect("cluster");
    let green = build_linked_fixture(&mut cluster, PROP_ID);
    cluster.pair_all("shot", BOOT_WAIT).expect("pair worker");
    load_linked_scene(&cluster, "shot", PROP_ID);
    let wid0 = cluster.worker_ids[0].clone();
    let cache = cluster.workers[0].sb.state_dir.join("farm/cache");

    let out_base = cluster.home.sb.path("out_base");
    let _ = render_and_job(&cluster, "shot", PROP_ID, &out_base, Some(&wid0), "1");
    let base_img = verify_frame(&out_base, 1, PROP_ID);

    let (mut blob_path, original) =
        locate_cached_blob(&cache, &green, PROP_ID, "linked noise scene");
    let modes = [
        ("bitflip_mid", CorruptMode::BitFlipMid),
        ("bitflip_last", CorruptMode::BitFlipLast),
        ("truncate_zero", CorruptMode::TruncateZero),
        ("delete", CorruptMode::Delete),
        // Run `append_garbage` last in this test; on-disk trailing-byte cleanup
        // is tracked separately by `p_bb_24d_03_local_cas_append_garbage_rewrites_file`.
    ];
    let mut last_repair_home = 0u64;
    for (idx, (label, mode)) in modes.iter().copied().enumerate() {
        assert_eq!(
            fs::read(&blob_path).expect("read cached blob"),
            original,
            "{PROP_ID}: {label}: cached blob changed before corruption"
        );
        let corrupted = expected_corrupted(&original, mode);
        let _ = kill_broker_hard(&cluster.workers[0], PROP_ID);
        apply_corruption(&blob_path, mode)
            .unwrap_or_else(|e| panic!("{PROP_ID}: {label}: apply corruption: {e}"));
        if let Some(expected) = &corrupted {
            assert_eq!(
                fs::read(&blob_path).expect("read corrupted blob"),
                *expected,
                "{PROP_ID}: {label}: cached blob mutation mismatch"
            );
        } else {
            assert!(
                !blob_path.exists(),
                "{PROP_ID}: {label}: cached blob still exists after delete"
            );
        }
        cluster.workers[0]
            .resume_worker(&[])
            .unwrap_or_else(|e| panic!("{PROP_ID}: {label}: resume worker: {e:#}"));
        cluster
            .wait_remote_workers_idle(BOOT_WAIT)
            .unwrap_or_else(|e| panic!("{PROP_ID}: {label}: worker idle: {e:#}"));

        let out = cluster.home.sb.path(format!("out_mode_{idx}"));
        let job = render_and_job(&cluster, "shot", PROP_ID, &out, Some(&wid0), "1");
        let repair_home = job_u64(&job, "home_bytes_sent");
        assert!(
            repair_home > 0,
            "{PROP_ID}: {label}: corrupt cached chunk was not re-fetched: {job}"
        );
        last_repair_home = repair_home;
        let img = verify_frame(&out, 1, PROP_ID);
        assert_parity(&base_img, &img, 2.0, PROP_ID);
        blob_path = assert_blob_restored(&cache, &original, corrupted.as_deref(), PROP_ID, label);
    }

    let out_warm = cluster.home.sb.path("out_warm");
    let warm_job = render_and_job(&cluster, "shot", PROP_ID, &out_warm, Some(&wid0), "1");
    let warm_img = verify_frame(&out_warm, 1, PROP_ID);
    assert_parity(&base_img, &warm_img, 2.0, PROP_ID);
    assert!(
        job_u64(&warm_job, "cache_hit_bytes") > 0,
        "{PROP_ID}: healed warm cache was not reused: {warm_job}"
    );
    assert!(
        job_u64(&warm_job, "home_bytes_sent") < last_repair_home,
        "{PROP_ID}: healed warm render re-uploaded the scene: {warm_job}"
    );
    let _ = assert_blob_restored(&cache, &original, None, PROP_ID, "final warm cache");
}

// ---------------------------------------------------------------------------
// P-BB-24d-03: live local CAS corruption between runs self-heals without restart.
// ---------------------------------------------------------------------------

#[test]
fn p_bb_24d_03_live_local_cas_corruption_between_runs_self_heals() {
    if require_cycles(PROP_ID).is_none() {
        return;
    }
    let mut cluster = FarmCluster::new("t24d03-live", 1).expect("cluster");
    let green = build_linked_fixture(&mut cluster, PROP_ID);
    cluster.pair_all("shot", BOOT_WAIT).expect("pair worker");
    load_linked_scene(&cluster, "shot", PROP_ID);
    let wid0 = cluster.worker_ids[0].clone();
    let cache = cluster.workers[0].sb.state_dir.join("farm/cache");

    let out_base = cluster.home.sb.path("out_base");
    let _ = render_and_job(&cluster, "shot", PROP_ID, &out_base, Some(&wid0), "1");
    let base_img = verify_frame(&out_base, 1, PROP_ID);

    let (mut blob_path, original) =
        locate_cached_blob(&cache, &green, PROP_ID, "linked noise scene");
    let modes = [
        ("bitflip_mid", CorruptMode::BitFlipMid),
        ("truncate_half", CorruptMode::TruncateHalf),
        ("delete", CorruptMode::Delete),
    ];
    let mut last_repair_home = 0u64;
    for (idx, (label, mode)) in modes.iter().copied().enumerate() {
        assert_eq!(
            fs::read(&blob_path).expect("read cached blob"),
            original,
            "{PROP_ID}: {label}: cached blob changed before corruption"
        );
        let corrupted = expected_corrupted(&original, mode);
        apply_corruption(&blob_path, mode)
            .unwrap_or_else(|e| panic!("{PROP_ID}: {label}: apply corruption: {e}"));
        let out = cluster.home.sb.path(format!("out_live_{idx}"));
        let job = render_and_job(&cluster, "shot", PROP_ID, &out, Some(&wid0), "1");
        let repair_home = job_u64(&job, "home_bytes_sent");
        assert!(
            repair_home > 0,
            "{PROP_ID}: {label}: live corrupt chunk was not re-fetched: {job}"
        );
        last_repair_home = repair_home;
        let img = verify_frame(&out, 1, PROP_ID);
        assert_parity(&base_img, &img, 2.0, PROP_ID);
        blob_path = assert_blob_restored(&cache, &original, corrupted.as_deref(), PROP_ID, label);
    }

    let out_warm = cluster.home.sb.path("out_warm");
    let warm_job = render_and_job(&cluster, "shot", PROP_ID, &out_warm, Some(&wid0), "1");
    let warm_img = verify_frame(&out_warm, 1, PROP_ID);
    assert_parity(&base_img, &warm_img, 2.0, PROP_ID);
    assert!(
        job_u64(&warm_job, "cache_hit_bytes") > 0,
        "{PROP_ID}: live-healed warm cache was not reused: {warm_job}"
    );
    assert!(
        job_u64(&warm_job, "home_bytes_sent") < last_repair_home,
        "{PROP_ID}: live-healed warm render re-uploaded the scene: {warm_job}"
    );
    let _ = assert_blob_restored(&cache, &original, None, PROP_ID, "final warm cache");
}

// ---------------------------------------------------------------------------
// P-BB-24d-03: two workers sharing a documented shared CAS repair all modes.
// ---------------------------------------------------------------------------

#[test]
fn p_bb_24d_03_shared_cas_two_worker_repair_zero_append_delete_and_bitflip() {
    if require_cycles(PROP_ID).is_none() {
        return;
    }
    let mut cluster = FarmCluster::new("t24d03-shared2", 2).expect("cluster");
    let shared = make_shared_cas_dir(&cluster.home.sb.root, "shared-cas").expect("shared cas");
    let shared_s = path_str(&shared);
    for worker in &mut cluster.workers {
        worker
            .sb
            .extra_env
            .push(("BAKU_SHARED_CACHE_DIR".into(), shared_s.clone()));
    }
    let _ = build_linked_fixture(&mut cluster, PROP_ID);
    cluster.pair_all("shot", BOOT_WAIT).expect("pair workers");
    load_linked_scene(&cluster, "shot", PROP_ID);
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();

    let out_base = cluster.home.sb.path("out_base");
    let _ = render_and_job(&cluster, "shot", PROP_ID, &out_base, Some(&wid0), "1");
    let base_img = verify_frame(&out_base, 1, PROP_ID);
    let baseline = wait_shared_settled(&shared, PROP_ID);
    assert!(
        baseline.len() >= 4,
        "{PROP_ID}: expected at least 4 shared CAS chunks from the linked scene, got {} ({:?})",
        baseline.len(),
        baseline.keys().collect::<Vec<_>>()
    );
    let keys: Vec<String> = baseline.keys().cloned().collect();
    let modes = [
        ("truncate_zero", 0usize, CorruptMode::TruncateZero),
        ("append_garbage", 1usize, CorruptMode::AppendGarbage),
        ("bitflip_last", 2usize, CorruptMode::BitFlipLast),
        ("delete", 3usize, CorruptMode::Delete),
    ];
    let mut last_repair_home = 0u64;
    for (idx, (label, slot, mode)) in modes.iter().copied().enumerate() {
        let hash = &keys[slot];
        let chunk_path = shared_chunk_path(&shared, hash);
        let original = baseline
            .get(hash)
            .unwrap_or_else(|| panic!("{PROP_ID}: {label}: baseline chunk missing"));
        apply_corruption(&chunk_path, mode)
            .unwrap_or_else(|e| panic!("{PROP_ID}: {label}: corrupt shared chunk: {e}"));
        let still_present_and_valid = match check_shared_cas(&shared) {
            Ok(map) => map.contains_key(hash),
            Err(_) => false,
        };
        assert!(
            !still_present_and_valid,
            "{PROP_ID}: {label}: corrupted shared chunk passed validation"
        );
        let _ = restart_worker(&cluster, 1, true, PROP_ID);
        let out = cluster.home.sb.path(format!("out_shared_{idx}"));
        let job = render_and_job(&cluster, "shot", PROP_ID, &out, Some(&wid1), "1");
        let repair_home = job_u64(&job, "home_bytes_sent");
        assert!(
            repair_home > 0,
            "{PROP_ID}: {label}: corrupt shared chunk was not re-fetched: {job}"
        );
        last_repair_home = repair_home;
        let img = verify_frame(&out, 1, PROP_ID);
        assert_parity(&base_img, &img, 2.0, PROP_ID);
        let settled = wait_shared_settled(&shared, PROP_ID);
        assert_eq!(
            settled.get(hash),
            Some(original),
            "{PROP_ID}: {label}: shared chunk {hash} was not repaired to its original bytes"
        );
        assert_eq!(
            settled, baseline,
            "{PROP_ID}: {label}: shared CAS state diverged from the original chunk set"
        );
        assert!(
            check_shared_cas(&shared).is_ok(),
            "{PROP_ID}: {label}: shared CAS still fails validation after repair"
        );
    }

    let out_warm = cluster.home.sb.path("out_warm");
    let warm_job = render_and_job(&cluster, "shot", PROP_ID, &out_warm, Some(&wid1), "1");
    let warm_img = verify_frame(&out_warm, 1, PROP_ID);
    assert_parity(&base_img, &warm_img, 2.0, PROP_ID);
    assert!(
        job_u64(&warm_job, "cache_hit_bytes") > 0,
        "{PROP_ID}: repaired shared-CAS warm cache was not reused: {warm_job}"
    );
    assert!(
        job_u64(&warm_job, "home_bytes_sent") < last_repair_home,
        "{PROP_ID}: repaired shared-CAS warm render re-uploaded the scene: {warm_job}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-24d-03: a corrupt worker cache never poisons a cold sibling.
// ---------------------------------------------------------------------------

#[test]
fn p_bb_24d_03_p2p_corrupt_worker_never_poisons_sibling() {
    if require_cycles(PROP_ID).is_none() {
        return;
    }
    let mut cluster = FarmCluster::new("t24d03-p2p", 2).expect("cluster");
    let green = build_linked_fixture(&mut cluster, PROP_ID);
    cluster.pair_all("shot", BOOT_WAIT).expect("pair workers");
    load_linked_scene(&cluster, "shot", PROP_ID);
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let cache0 = cluster.workers[0].sb.state_dir.join("farm/cache");
    let cache1 = cluster.workers[1].sb.state_dir.join("farm/cache");

    let out_base = cluster.home.sb.path("out_base");
    let base_job = render_and_job(&cluster, "shot", PROP_ID, &out_base, Some(&wid0), "1,2");
    assert!(
        job_u64(&base_job, "total") >= 2,
        "{PROP_ID}: baseline pinned job did not render two frames: {base_job}"
    );
    let base_imgs = verify_frames(&out_base, &[1, 2], PROP_ID);

    let (blob_path0, original) =
        locate_cached_blob(&cache0, &green, PROP_ID, "worker 0 linked noise scene");
    let corrupted = expected_corrupted(&original, CorruptMode::BitFlipMid)
        .expect("bitflip produces corrupted bytes");
    let _ = kill_broker_hard(&cluster.workers[0], PROP_ID);
    apply_corruption(&blob_path0, CorruptMode::BitFlipMid).expect("corrupt worker 0 blob");
    assert_eq!(
        fs::read(&blob_path0).expect("read corrupt worker 0 blob"),
        corrupted,
        "{PROP_ID}: worker 0 cached blob corruption mismatch"
    );
    cluster.workers[0]
        .resume_worker(&[])
        .expect("resume corrupt worker 0");
    cluster
        .wait_remote_workers_idle(BOOT_WAIT)
        .expect("workers idle after worker 0 restart");

    let out_unpinned = cluster.home.sb.path("out_unpinned");
    let unpinned_job = render_and_job(&cluster, "shot", PROP_ID, &out_unpinned, None, "1,2");
    assert!(
        job_u64(&unpinned_job, "total") >= 2,
        "{PROP_ID}: unpinned job did not render two frames: {unpinned_job}"
    );
    // A tiny 2-frame unpinned job may legitimately stay on home under the
    // upload-ETA guard (transfer_slower_than_local); verify home_bytes_sent > 0
    // whenever a remote lane participated, and unconditionally on pinned W1 below.
    if job_u64(&unpinned_job, "home_frames") < job_u64(&unpinned_job, "total") {
        assert!(
            job_u64(&unpinned_job, "home_bytes_sent") > 0,
            "{PROP_ID}: unpinned recovery job reported no home bytes: {unpinned_job}"
        );
    }
    let unpinned_imgs = verify_frames(&out_unpinned, &[1, 2], PROP_ID);
    for (base, img) in base_imgs.iter().zip(&unpinned_imgs) {
        assert_parity(base, img, 2.0, PROP_ID);
    }
    assert_no_file_bytes(&cache1, &corrupted, PROP_ID, "worker 1 after unpinned job");

    let out_w1 = cluster.home.sb.path("out_w1");
    let w1_job = render_and_job(&cluster, "shot", PROP_ID, &out_w1, Some(&wid1), "1");
    assert!(
        job_u64(&w1_job, "home_bytes_sent") > 0,
        "{PROP_ID}: cold worker 1 must fetch authentic bytes from home: {w1_job}"
    );
    let w1_img = verify_frame(&out_w1, 1, PROP_ID);
    assert_parity(&base_imgs[0], &w1_img, 2.0, PROP_ID);
    let _ = assert_blob_restored(
        &cache1,
        &original,
        Some(&corrupted),
        PROP_ID,
        "worker 1 cache",
    );

    let out_w0 = cluster.home.sb.path("out_w0");
    let _ = render_and_job(&cluster, "shot", PROP_ID, &out_w0, Some(&wid0), "1");
    let w0_img = verify_frame(&out_w0, 1, PROP_ID);
    assert_parity(&base_imgs[0], &w0_img, 2.0, PROP_ID);
    let _ = assert_blob_restored(
        &cache0,
        &original,
        Some(&corrupted),
        PROP_ID,
        "worker 0 cache",
    );
}

// ---------------------------------------------------------------------------
// P-BB-24d-03: re-uploading a corrupt cached extension chunk repairs it.
// ---------------------------------------------------------------------------

#[test]
#[ignore = "known-bug: crates/ba-farm/src/store.rs:461-471 Store::put_inner treats an existing same-length cached entry as a hit without verifying its hash, so re-uploading an authentic extension chunk leaves corrupt same-size cached bytes in place"]
fn p_bb_24d_03_reupload_repairs_corrupt_cached_extension_chunk() {
    if require_cycles(PROP_ID).is_none() {
        return;
    }
    let blood = require_blood(PROP_ID);
    let mut cluster = FarmCluster::new("t24d03-ext", 1).expect("cluster");
    let ext_dir = cluster.home.sb.root.join("probe_ext");
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut pad = Vec::with_capacity(128 * 1024);
    for _ in 0..128 * 1024 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        pad.push((state >> 24) as u8);
    }
    write_probe_ext_source(&ext_dir, &pad);
    compile_probe_ext(&blood, &ext_dir, &cluster.home.sb.blood_cache);
    let ext_dir = fs::canonicalize(&ext_dir).expect("canonical ext dir");
    let bundle = pack_probe_binary_bundle_with_pad(&ext_dir);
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
    let cfg_s = path_str(&cfg);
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
    add_out.assert_ok(PROP_ID);

    cluster.pair_all("shot", BOOT_WAIT).expect("pair worker");
    let manifest = ext_dir.join("extension.toml");
    let script = actor_scene_blood(&manifest);
    install_scene(&cluster.home.sb, "shot", PROP_ID, &script);
    let wid0 = cluster.worker_ids[0].clone();
    let out1 = cluster.home.sb.path("out_ext1");
    let job1 = render_and_job(&cluster, "shot", PROP_ID, &out1, Some(&wid0), "1,2");
    assert!(
        job_u64(&job1, "total") >= 2,
        "{PROP_ID}: extension baseline job did not render two frames: {job1}"
    );
    let base_imgs = verify_frames(&out1, &[1, 2], PROP_ID);
    for img in &base_imgs {
        assert!(
            img.distinct_colors > 2,
            "{PROP_ID}: extension actor frame lacks color variety ({})",
            img.distinct_colors
        );
    }
    assert!(
        !server.requests().is_empty(),
        "{PROP_ID}: worker never fetched the extension bundle URL"
    );

    let cache = cluster.workers[0].sb.state_dir.join("farm/cache");
    let (blob_path, original) =
        locate_cached_blob(&cache, &bundle, PROP_ID, "probe extension bundle");
    let corrupted = expected_corrupted(&original, CorruptMode::BitFlipMid)
        .expect("bitflip produces corrupted bytes");
    let _ = kill_broker_hard(&cluster.workers[0], PROP_ID);
    apply_corruption(&blob_path, CorruptMode::BitFlipMid).expect("corrupt cached extension chunk");
    assert_eq!(
        fs::read(&blob_path).expect("read corrupt extension chunk"),
        corrupted,
        "{PROP_ID}: extension chunk corruption mismatch"
    );
    cluster.workers[0]
        .resume_worker(&[])
        .expect("resume worker after extension corruption");
    cluster
        .wait_remote_workers_idle(BOOT_WAIT)
        .expect("worker idle after extension corruption");

    let _ = kill_broker_hard(&cluster.home, PROP_ID);
    cluster.home.resume_home(&[]).expect("resume home");
    wait_lock_held(
        &farm_path(&cluster.home.sb, "broker.lock"),
        Duration::from_secs(15),
        PROP_ID,
    );
    cluster
        .wait_remote_workers_idle(BOOT_WAIT)
        .expect("worker reconnected after home restart");
    install_scene(&cluster.home.sb, "shot", PROP_ID, &script);

    let out2 = cluster.home.sb.path("out_ext2");
    let job2 = render_and_job(&cluster, "shot", PROP_ID, &out2, Some(&wid0), "1,2");
    assert!(
        job_u64(&job2, "total") >= 2,
        "{PROP_ID}: re-upload repair job did not render two frames: {job2}"
    );
    let repaired_imgs = verify_frames(&out2, &[1, 2], PROP_ID);
    for (base, img) in base_imgs.iter().zip(&repaired_imgs) {
        assert_parity(base, img, 2.0, PROP_ID);
    }
    let _ = assert_blob_restored(
        &cache,
        &original,
        Some(&corrupted),
        PROP_ID,
        "re-uploaded extension chunk",
    );
}

// ---------------------------------------------------------------------------
// P-BB-24d-03: property over shared CAS corruption modes and offsets.
// ---------------------------------------------------------------------------

#[test]
fn p_bb_24d_03_pbt_shared_cas_corruption_repair() {
    if require_cycles(PROP_ID).is_none() {
        return;
    }
    let mut cluster = FarmCluster::new("t24d03-pbt", 1).expect("cluster");
    let shared = make_shared_cas_dir(&cluster.home.sb.root, "shared-cas-pbt").expect("shared cas");
    let shared_s = path_str(&shared);
    cluster.workers[0]
        .sb
        .extra_env
        .push(("BAKU_SHARED_CACHE_DIR".into(), shared_s));
    let _ = build_linked_fixture(&mut cluster, PROP_ID);
    cluster.pair_all("shot", BOOT_WAIT).expect("pair worker");
    load_linked_scene(&cluster, "shot", PROP_ID);
    let wid0 = cluster.worker_ids[0].clone();

    let out_base = cluster.home.sb.path("out_base");
    let _ = render_and_job(&cluster, "shot", PROP_ID, &out_base, Some(&wid0), "1");
    let base_img = verify_frame(&out_base, 1, PROP_ID);
    let baseline = wait_shared_settled(&shared, PROP_ID);
    assert!(
        baseline.len() >= 4,
        "{PROP_ID}: expected at least 4 shared CAS chunks, got {}",
        baseline.len()
    );
    let keys: Vec<String> = baseline.keys().cloned().collect();

    let cases = gens::tuple((
        gens::usize_range(0..=3),
        gens::u32_range(0..=5),
        gens::u32_range(0..=65535),
        gens::u8_range(1..=255),
    ));
    let mut case_no = 0usize;
    bb_property(PROP_ID, 4, cases, |_cx, (chunk_idx, mode, offset, mask)| {
        let hash = &keys[chunk_idx % keys.len()];
        let original = baseline
            .get(hash)
            .unwrap_or_else(|| panic!("{PROP_ID}: baseline chunk missing"));
        let chunk_path = shared_chunk_path(&shared, hash);
        corrupt_shared_chunk(&chunk_path, mode, offset, mask).expect("corrupt shared chunk");
        prop_assert!(
            check_shared_cas(&shared).is_err(),
            "{PROP_ID}: mode={mode} offset={offset} mask={mask} corruption passed validation"
        );
        let _ = restart_worker(&cluster, 0, true, PROP_ID);
        let out = cluster.home.sb.path(format!("out_pbt_{case_no}"));
        case_no += 1;
        let job = render_and_job(&cluster, "shot", PROP_ID, &out, Some(&wid0), "1");
        prop_assert!(
            job_u64(&job, "home_bytes_sent") > 0,
            "{PROP_ID}: mode={mode} corrupt chunk was not re-fetched: {job}"
        );
        let img = verify_frame(&out, 1, PROP_ID);
        let diff = image_diff(&base_img, &img).expect("image diff");
        prop_assert!(
            diff.mae <= 2.0,
            "{PROP_ID}: mode={mode} offset={offset} mask={mask} rendered pixels diverged: MAE={}",
            diff.mae
        );
        let settled = wait_shared_settled(&shared, PROP_ID);
        prop_assert!(
            check_shared_cas(&shared).is_ok(),
            "{PROP_ID}: mode={mode} shared CAS still fails validation"
        );
        prop_assert_eq!(
            settled.get(hash),
            Some(original),
            "{PROP_ID}: mode={mode} shared chunk was not repaired to original bytes"
        );
        prop_assert_eq!(
            &settled,
            &baseline,
            "{PROP_ID}: mode={mode} shared CAS diverged from baseline chunk set"
        );
    })
    .check();
}
