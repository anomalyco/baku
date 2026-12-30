//! T10 deep (s05): deterministic checkpoint park/wake with linked masters (#720).
//!
//! Properties: P-BB-10D-S05-1 .. P-BB-10D-S05-5. Everything runs against the
//! public ba CLI / Blood 0.0.26 SDK with zero internal crate imports.

use crate::common::{
    arg_f, arg_s, arg_u, assert_exr_finite, exr_rgb_mean, exr_rgb_pixel, json_vec3, near,
    park_data_dir, reset_scene, rpc_ok, run_blood, vec3_near, wait_parked,
};
use anyhow::{Result, bail};
use ba_tear_bb::oracles::{ExrInfo, read_exr};
use ba_tear_bb::{Client, Daemon, DaemonOpts, ErrorCode, Sandbox, bb_property, require_cycles};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tear_pbt::prelude::*;

const MASTER_C_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let size = baku.arg_f32("size", 1.0)
    let r = baku.arg_f32("r", 0.8)
    let g = baku.arg_f32("g", 0.1)
    let b = baku.arg_f32("b", 0.1)
    let m = s.material("CMat", baku.pbr(r, g, b, 0.0, 0.4))?
    let _ = s.box("CBox", size, size, size)?.at(0.0, 0.0, size * 0.5)?.mat(m)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const B_LOCAL_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let size = baku.arg_f32("size", 0.7)
    let m = s.find_material("CMat")?
    let _ = s.box("BObj", size, size, size)?.at(1.2, 0.0, 0.35)?.mat(m)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const SHOT_CHAIN_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 1.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.35)
    let o = s.object("BObj")?
    let _ = o.at(x, y, z)?
    s.sky(0.2, 0.2, 0.2)?
    s.light(baku.point(900.0, 0.5).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.0, 1.5).look_at(0.7, 0.0, 0.35) })?
}
"#;

const MASTER_ROOT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let size = baku.arg_f32("size", 1.0)
    let r = baku.arg_f32("r", 0.9)
    let g = baku.arg_f32("g", 0.05)
    let b = baku.arg_f32("b", 0.05)
    let m = s.material("MasterMat", baku.pbr(r, g, b, 0.0, 0.5))?
    let _ = s.box("Root", size, size, size)?.at(0.0, 0.0, size * 0.5)?.mat(m)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const MOVE_OBJ_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Root")
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.5)
    let o = s.object(name)?
    let _ = o.at(x, y, z)?
}
"#;

const SHOT_CAMERA_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.02, 0.02, 0.02)?
    s.light(baku.point(900.0, 0.5).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.0, 1.5).look_at(0.0, 0.0, 0.5) })?
}
"#;

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn read_le_u32(bytes: &[u8], offset: usize, prop: &str) -> u32 {
    let end = offset + 4;
    assert!(end <= bytes.len(), "{prop}: BLRC truncated at offset {offset}");
    u32::from_le_bytes(bytes[offset..end].try_into().expect("4-byte slice"))
}

fn parse_blrc(bytes: &[u8], prop: &str) -> Vec<(String, String)> {
    assert!(bytes.len() >= 12, "{prop}: BLRC too short: {}", bytes.len());
    assert_eq!(&bytes[..4], b"BLRC", "{prop}: BLRC magic mismatch");
    assert_eq!(read_le_u32(bytes, 4, prop), 1, "{prop}: BLRC version");
    let count = read_le_u32(bytes, 8, prop) as usize;
    let mut offset = 12usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let path_len = read_le_u32(bytes, offset, prop) as usize;
        offset += 4;
        let path_end = offset
            .checked_add(path_len)
            .unwrap_or_else(|| panic!("{prop}: BLRC path length overflow"));
        assert!(path_end <= bytes.len(), "{prop}: BLRC truncated path");
        let path = std::str::from_utf8(&bytes[offset..path_end])
            .unwrap_or_else(|e| panic!("{prop}: BLRC path is not UTF-8: {e}"))
            .to_owned();
        offset = path_end;
        let hash_len = read_le_u32(bytes, offset, prop) as usize;
        offset += 4;
        let hash_end = offset
            .checked_add(hash_len)
            .unwrap_or_else(|| panic!("{prop}: BLRC hash length overflow"));
        assert!(hash_end <= bytes.len(), "{prop}: BLRC truncated hash");
        let hash = std::str::from_utf8(&bytes[offset..hash_end])
            .unwrap_or_else(|e| panic!("{prop}: BLRC hash is not UTF-8: {e}"))
            .to_owned();
        offset = hash_end;
        out.push((path, hash));
    }
    assert_eq!(offset, bytes.len(), "{prop}: BLRC trailing bytes");
    out
}

fn copy_tree(src: &Path, dst: &Path, prop: &str) {
    if dst.exists() {
        fs::remove_dir_all(dst)
            .unwrap_or_else(|e| panic!("{prop}: remove {}: {e}", dst.display()));
    }
    copy_dir(src, dst, prop);
}

fn copy_dir(src: &Path, dst: &Path, prop: &str) {
    fs::create_dir_all(dst).unwrap_or_else(|e| panic!("{prop}: mkdir {}: {e}", dst.display()));
    let mut entries: Vec<_> = fs::read_dir(src)
        .unwrap_or_else(|e| panic!("{prop}: read_dir {}: {e}", src.display()))
        .map(|entry| entry.unwrap_or_else(|e| panic!("{prop}: dir entry: {e}")))
        .collect();
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let from = entry.path();
        let to = dst.join(entry.file_name());
        let meta = fs::symlink_metadata(&from)
            .unwrap_or_else(|e| panic!("{prop}: stat {}: {e}", from.display()));
        if meta.is_dir() {
            copy_dir(&from, &to, prop);
        } else {
            let bytes = fs::read(&from)
                .unwrap_or_else(|e| panic!("{prop}: read {}: {e}", from.display()));
            fs::write(&to, bytes)
                .unwrap_or_else(|e| panic!("{prop}: write {}: {e}", to.display()));
            let mode = meta.permissions().mode() & 0o777;
            fs::set_permissions(&to, fs::Permissions::from_mode(mode))
                .unwrap_or_else(|e| panic!("{prop}: chmod {}: {e}", to.display()));
        }
    }
}

fn check_parked_manifest(
    sb: &Sandbox,
    session: &str,
    manifest_path: &Path,
    prop: &str,
) -> (Value, Value, PathBuf) {
    let manifest_meta = fs::symlink_metadata(manifest_path)
        .unwrap_or_else(|e| panic!("{prop}: stat manifest: {e}"));
    assert_eq!(
        manifest_meta.permissions().mode() & 0o077,
        0,
        "{prop}: manifest is not owner-private"
    );
    let raw =
        fs::read(manifest_path).unwrap_or_else(|e| panic!("{prop}: read manifest: {e}"));
    let manifest: Value =
        serde_json::from_slice(&raw).unwrap_or_else(|e| panic!("{prop}: parse manifest: {e}"));
    assert_eq!(manifest["format"], json!(1), "{prop}: manifest format: {manifest}");
    assert_eq!(manifest["state"], json!("parked"), "{prop}: manifest state: {manifest}");
    assert_eq!(manifest["id"], json!(session), "{prop}: manifest session: {manifest}");
    let checkpoint_rel = manifest["checkpoint"]
        .as_str()
        .unwrap_or_else(|| panic!("{prop}: manifest checkpoint missing: {manifest}"));
    let checkpoint_dir = park_data_dir(sb, session).join(checkpoint_rel);
    let files = manifest["files"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: manifest files missing: {manifest}"));
    let mut total = 0u64;
    let mut saw_sidecar = false;
    for entry in files {
        let rel = entry["path"]
            .as_str()
            .unwrap_or_else(|| panic!("{prop}: file entry without path: {entry}"));
        let file = checkpoint_dir.join(rel);
        let meta = fs::symlink_metadata(&file)
            .unwrap_or_else(|e| panic!("{prop}: stat {}: {e}", file.display()));
        assert!(meta.is_file(), "{prop}: checkpoint entry is not a file: {rel}");
        assert_eq!(
            meta.permissions().mode() & 0o077,
            0,
            "{prop}: checkpoint file is not owner-private: {rel}"
        );
        let bytes = fs::read(&file)
            .unwrap_or_else(|e| panic!("{prop}: read {}: {e}", file.display()));
        assert_eq!(
            entry["size"].as_u64(),
            Some(bytes.len() as u64),
            "{prop}: manifest size mismatch for {rel}"
        );
        assert_eq!(
            entry["checksum"],
            json!(format!("{:016x}", fnv1a64(&bytes))),
            "{prop}: manifest checksum mismatch for {rel}"
        );
        if rel == "libraries.blrc" {
            assert!(bytes.len() >= 12, "{prop}: libraries.blrc too short");
            saw_sidecar = true;
        }
        total = total.saturating_add(bytes.len() as u64);
    }
    assert!(saw_sidecar, "{prop}: linked checkpoint has no libraries.blrc sidecar");
    assert_eq!(
        manifest["total_bytes"].as_u64(),
        Some(total),
        "{prop}: manifest total_bytes mismatch"
    );
    let state_path = checkpoint_dir.join("state.json");
    let state_raw =
        fs::read(&state_path).unwrap_or_else(|e| panic!("{prop}: read state.json: {e}"));
    let state: Value =
        serde_json::from_slice(&state_raw).unwrap_or_else(|e| panic!("{prop}: parse state.json: {e}"));
    assert_eq!(state["format"], json!(1), "{prop}: state format: {state}");
    (manifest, state, checkpoint_dir)
}

fn rewrite_manifest_entry(
    checkpoint_dir: &Path,
    manifest_path: &Path,
    manifest: &mut Value,
    rel: &str,
) -> Result<()> {
    let bytes = fs::read(checkpoint_dir.join(rel))?;
    let size = bytes.len() as u64;
    let checksum = format!("{:016x}", fnv1a64(&bytes));
    let total: u64 = {
        let files = manifest["files"]
            .as_array_mut()
            .ok_or_else(|| anyhow::anyhow!("manifest files array missing"))?;
        let entry = files
            .iter_mut()
            .find(|entry| entry["path"] == rel)
            .ok_or_else(|| anyhow::anyhow!("manifest has no entry for {rel}"))?;
        entry["size"] = json!(size);
        entry["checksum"] = json!(checksum);
        files.iter().filter_map(|entry| entry["size"].as_u64()).sum()
    };
    manifest["total_bytes"] = json!(total);
    fs::write(manifest_path, serde_json::to_vec_pretty(manifest)?)?;
    Ok(())
}

fn client_ok(client: &mut Client, cmd: &str, params: Value, prop: &str) -> Value {
    client
        .ok(cmd, params)
        .unwrap_or_else(|e| panic!("{prop}: {cmd} failed: {e}"))
}

fn client_program(
    client: &mut Client,
    script: &str,
    args: &[(String, String)],
    prop: &str,
) -> Value {
    let args: Vec<String> = args
        .iter()
        .map(|(key, value)| format!("{key}={value}"))
        .collect();
    let result = client_ok(
        client,
        "program.run",
        json!({"code": script, "args": args, "include_qa": false}),
        prop,
    );
    assert_eq!(
        result["ok"],
        json!(true),
        "{prop}: program.run failed: {result}"
    );
    result
}

fn client_digest(client: &mut Client, prop: &str) -> String {
    let info = client_ok(client, "session.info", json!({"digest": true}), prop);
    let digest = info["digest"]["scene"]
        .as_str()
        .unwrap_or_else(|| panic!("{prop}: session.info digest missing: {info}"))
        .to_owned();
    assert!(
        digest.len() == 16 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
        "{prop}: invalid scene digest {digest:?}"
    );
    digest
}

fn client_ping(client: &mut Client, prop: &str) {
    let _ = client_ok(client, "session.ping", json!({}), prop);
}

fn client_inspect_object(client: &mut Client, name: &str, prop: &str) -> Value {
    client_ok(client, "scene.object_inspect", json!({"name": name}), prop)
}

fn client_invalid_state(client: &mut Client, cmd: &str, params: Value, prop: &str) -> String {
    let err = client
        .err(prop, cmd, params, ErrorCode::InvalidState)
        .unwrap_or_else(|e| panic!("{prop}: {cmd}: expected INVALID_STATE: {e}"));
    assert_eq!(err.code, ErrorCode::InvalidState, "{prop}: {cmd}");
    err.message
}

fn direct_opts(sb: &Sandbox, session: &str) -> Result<DaemonOpts> {
    let db = sb.root.join(format!("bdb_direct_{session}"));
    fs::create_dir_all(&db)?;
    fs::set_permissions(&db, fs::Permissions::from_mode(0o700))?;
    let db_s = db.to_string_lossy().into_owned();
    Ok(DaemonOpts::direct(session).env("BLOOD_DB", db_s))
}

fn wake_daemon(sb: &Sandbox, session: &str) -> Result<Daemon> {
    Daemon::start_in(
        sb,
        direct_opts(sb, session)?.env("BAKU_REQUIRE_CHECKPOINT", "1"),
    )
    .map_err(anyhow::Error::from)
}

fn park_and_check(
    sb: &Sandbox,
    session: &str,
    mut daemon: Daemon,
    prop: &str,
) -> (Value, Value, PathBuf) {
    let manifest_path = wait_parked(sb, session, &mut daemon, prop);
    daemon
        .finish()
        .map_err(anyhow::Error::from)
        .unwrap_or_else(|e| panic!("{prop}: finish parked daemon: {e:#}"));
    check_parked_manifest(sb, session, &manifest_path, prop)
}

fn stop_daemon(mut daemon: Daemon, prop: &str) {
    {
        let mut client = daemon
            .client()
            .map_err(anyhow::Error::from)
            .unwrap_or_else(|e| panic!("{prop}: stop client: {e:#}"));
        let _ = client_ok(&mut client, "session.shutdown", json!({}), prop);
    }
    assert!(
        daemon.wait_exit(Duration::from_secs(10)),
        "{prop}: daemon did not exit"
    );
    daemon
        .finish()
        .map_err(anyhow::Error::from)
        .unwrap_or_else(|e| panic!("{prop}: finish daemon: {e:#}"));
}

fn png_rgba(path: &Path, prop: &str) -> Vec<u8> {
    image::open(path)
        .unwrap_or_else(|e| panic!("{prop}: open png {}: {e}", path.display()))
        .to_rgba8()
        .into_raw()
}

fn diff_pixels(prop: &str, what: &str, a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len(), "{prop}: {what}: png buffer length");
    a.as_chunks::<4>().0.iter()
        .zip(b.as_chunks::<4>().0.iter())
        .filter(|pair| pair.0 != pair.1)
        .count()
}

fn opaque_pixels(rgba: &[u8]) -> usize {
    rgba.as_chunks::<4>().0.iter().filter(|pixel| pixel[3] > 0).count()
}

const WB_RENDER_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let w = baku.arg_u32("w", 40u32)
    let h = baku.arg_u32("h", 40u32)
    let f = baku.arg_u32("f", 0u32)
    let out = baku.arg_str("out", "wb.png")
    s.frame(f)?
    s.render(baku.Film { width: w, height: h, samples: 1u32, device: "CPU", engine: "WORKBENCH" }, out, f)?
}
"#;

fn render_wb(client: &mut Client, path: &Path, prop: &str) {
    let path_s = path.to_string_lossy().into_owned();
    let args = [
        arg_u("w", 40),
        arg_u("h", 40),
        arg_u("f", 0),
        arg_s("out", &path_s),
    ];
    let _ = client_program(client, WB_RENDER_BLOOD, &args, prop);
}

fn cycles_params(path: &Path) -> Value {
    let path_s = path.to_string_lossy().into_owned();
    json!({
        "engine": "CYCLES",
        "device": "CPU",
        "file_format": "OPEN_EXR",
        "width": 16,
        "height": 16,
        "samples": 4,
        "denoise": false,
        "strict_warnings": false,
        "attach": "none",
        "frame": 0,
        "path": path_s,
    })
}

fn cycles_png_params(path: &Path) -> Value {
    let path_s = path.to_string_lossy().into_owned();
    json!({
        "engine": "CYCLES",
        "device": "CPU",
        "file_format": "PNG",
        "width": 24,
        "height": 24,
        "samples": 1,
        "denoise": false,
        "strict_warnings": false,
        "attach": "none",
        "frame": 0,
        "path": path_s,
    })
}

fn render_cycles_exr_client(client: &mut Client, path: &Path, prop: &str) -> (Value, ExrInfo) {
    let res = client_ok(client, "render.frame", cycles_params(path), prop);
    let info = read_exr(path)
        .unwrap_or_else(|e| panic!("{prop}: read_exr {}: {e:#}", path.display()));
    assert_exr_finite(&info, prop);
    (res, info)
}

fn obj_location(obj: &Value) -> [f64; 3] {
    json_vec3(&obj["transform"]["location"])
}

fn obj_extents(obj: &Value) -> [f64; 3] {
    let min = json_vec3(&obj["world_bbox"]["min"]);
    let max = json_vec3(&obj["world_bbox"]["max"]);
    [max[0] - min[0], max[1] - min[1], max[2] - min[2]]
}

fn file_blake3_hex(path: &Path) -> String {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    blake3::hash(&bytes).to_hex().to_string()
}

/// P-BB-10D-S05-1: nested A(shot)->B->C relative masters with local override survive
/// park/wake byte-identically; masters edited while parked wake to parked bytes and refuse
/// rendering until the exact master bytes and checkpoint are restored.
#[test]
fn t10d_s05_park_wake_nested_chain_relative_masters_and_pixels() {
    let prop = "P-BB-10D-S05-1";
    let Some(_w) = require_cycles(prop) else {
        return;
    };
    let run = || -> Result<()> {
        let sb = Sandbox::new("t10-s05-1")?;
        let c_path = sb.path("proj/lib/c/c.blend");
        let b_path = sb.path("proj/lib/b/b.blend");
        let a_path = sb.path("proj/shots/a.blend");
        let c_s = c_path.to_string_lossy().into_owned();
        let b_s = b_path.to_string_lossy().into_owned();
        let a_s = a_path.to_string_lossy().into_owned();

        // Author C (material CMat + CBox), B (local BObj using linked CMat), A (shot linking BObj).
        let _ = run_blood(
            &sb,
            "auth",
            MASTER_C_BLOOD,
            true,
            &[
                arg_f("size", 1.0),
                arg_f("r", 0.8),
                arg_f("g", 0.15),
                arg_f("b", 0.1),
            ],
            prop,
        );
        let _ = rpc_ok(&sb, "auth", "session.save", json!({"path": c_s}), prop);
        reset_scene(&sb, "auth", prop);
        let _ = rpc_ok(&sb, "auth", "session.save", json!({"path": b_s}), prop);
        let _ = rpc_ok(
            &sb,
            "auth",
            "asset.load",
            json!({
                "path": c_s,
                "datablocks": {"materials": ["CMat"]},
                "link": true,
                "relative": true,
            }),
            prop,
        );
        let _ = run_blood(&sb, "auth", B_LOCAL_BLOOD, false, &[arg_f("size", 0.7)], prop);
        let _ = rpc_ok(&sb, "auth", "session.save", json!({"path": b_s}), prop);
        reset_scene(&sb, "auth", prop);
        let _ = rpc_ok(&sb, "auth", "session.save", json!({"path": a_s}), prop);
        let _ = rpc_ok(
            &sb,
            "auth",
            "asset.load",
            json!({
                "path": b_s,
                "datablocks": {"objects": ["BObj"]},
                "link": true,
                "override": true,
                "relative": true,
            }),
            prop,
        );
        let _ = run_blood(
            &sb,
            "auth",
            SHOT_CHAIN_BLOOD,
            false,
            &[arg_f("x", 1.0), arg_f("y", 0.0), arg_f("z", 0.35)],
            prop,
        );
        let _ = rpc_ok(&sb, "auth", "session.save", json!({"path": a_s}), prop);

        let c_bytes = fs::read(&c_path)?;
        let b_bytes = fs::read(&b_path)?;
        let c_hash = file_blake3_hex(&c_path);
        let b_hash = file_blake3_hex(&b_path);

        let d = Daemon::start_in(
            &sb,
            direct_opts(&sb, "chain")?.idle_shutdown(2).park_on_idle(true),
        )
        .map_err(anyhow::Error::from)?;
        let mut c = d.client().map_err(anyhow::Error::from)?;
        let _ = client_ok(&mut c, "session.open", json!({"path": a_s}), prop);
        // Unsaved local override edit after opening the saved linked shot.
        let _ = client_program(
            &mut c,
            MOVE_OBJ_BLOOD,
            &[
                arg_s("name", "BObj"),
                arg_f("x", 1.25),
                arg_f("y", 0.0),
                arg_f("z", 0.35),
            ],
            prop,
        );
        let digest0 = client_digest(&mut c, prop);
        let insp = client_ok(&mut c, "scene.inspect", json!({}), prop);
        let libs: Vec<String> = insp["libraries"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        assert!(
            libs.len() >= 2,
            "{prop}: expected nested libraries >= 2, got {libs:?}"
        );
        // Direct B master keeps its relative spelling. The transitive C master is
        // present but currently stored as an absolute path: the linker.rs:427
        // transitive relative-path bug is pinned in t10d_s03.
        assert!(
            libs.iter().any(|p| p == "//../lib/b/b.blend"),
            "{prop}: missing relative B library in {libs:?}"
        );
        assert!(
            libs.iter().any(|p| p.ends_with("proj/lib/c/c.blend")),
            "{prop}: missing transitive C library in {libs:?}"
        );
        let before = client_inspect_object(&mut c, "BObj", prop);
        let before_loc = obj_location(&before);
        vec3_near(
            prop,
            "BObj pre-park location",
            before_loc,
            [1.25, 0.0, 0.35],
            1e-4,
        );
        let before_ext = obj_extents(&before);
        vec3_near(prop, "BObj pre-park extents", before_ext, [0.7, 0.7, 0.7], 1e-4);
        let p0 = sb.path("p0.png");
        render_wb(&mut c, &p0, prop);
        let px0 = png_rgba(&p0, prop);
        assert!(opaque_pixels(&px0) > 20, "{prop}: baseline workbench render blank");
        assert_eq!(file_blake3_hex(&c_path), c_hash, "{prop}: C master rewritten by link/render");
        assert_eq!(file_blake3_hex(&b_path), b_hash, "{prop}: B master rewritten by link/render");
        drop(c);

        let (manifest, state, ckpt) = park_and_check(&sb, "chain", d, prop);
        assert_eq!(manifest["protected"], json!(true), "{prop}: dirty scene not protected: {manifest}");
        assert_eq!(state["digest"]["scene"], json!(digest0), "{prop}: parked digest mismatch");
        assert_eq!(state["dirty"], json!(true), "{prop}: unsaved override edit not dirty: {state}");
        let sidecar = fs::read(ckpt.join("libraries.blrc"))?;
        let entries = parse_blrc(&sidecar, prop);
        assert!(entries.len() >= 2, "{prop}: expected nested receipts, got {entries:?}");
        for (path, hash) in &entries {
            assert!(
                path.ends_with("lib/b/b.blend") || path.ends_with("lib/c/c.blend"),
                "{prop}: unexpected receipt path {path:?}"
            );
            assert!(
                hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
                "{prop}: receipt hash for {path:?} is not 64 hex: {hash:?}"
            );
        }
        let backup = sb.path("backup-chain");
        copy_tree(&park_data_dir(&sb, "chain"), &backup, prop);

        // Unchanged masters: wake restores exact digest, transform and pixels.
        let d1 = wake_daemon(&sb, "chain")?;
        let mut c1 = d1.client().map_err(anyhow::Error::from)?;
        assert_eq!(client_digest(&mut c1, prop), digest0, "{prop}: unchanged wake digest");
        client_ping(&mut c1, prop);
        let after = client_inspect_object(&mut c1, "BObj", prop);
        vec3_near(prop, "BObj post-wake location", obj_location(&after), before_loc, 1e-4);
        vec3_near(prop, "BObj post-wake extents", obj_extents(&after), before_ext, 1e-4);
        let p1 = sb.path("p1.png");
        render_wb(&mut c1, &p1, prop);
        let px1 = png_rgba(&p1, prop);
        let changed = diff_pixels(prop, "unchanged park/wake render", &px0, &px1);
        assert_eq!(changed, 0, "{prop}: unchanged wake changed {changed} pixels");
        drop(c1);
        stop_daemon(d1, prop);

        // Edit both C material and B geometry while parked.
        copy_tree(&backup, &park_data_dir(&sb, "chain"), prop);
        let _ = run_blood(
            &sb,
            "edit",
            MASTER_C_BLOOD,
            true,
            &[
                arg_f("size", 1.0),
                arg_f("r", 0.05),
                arg_f("g", 0.05),
                arg_f("b", 0.9),
            ],
            prop,
        );
        let _ = rpc_ok(&sb, "edit", "session.save", json!({"path": c_s}), prop);
        reset_scene(&sb, "edit", prop);
        let _ = rpc_ok(&sb, "edit", "session.save", json!({"path": b_s}), prop);
        let _ = rpc_ok(
            &sb,
            "edit",
            "asset.load",
            json!({
                "path": c_s,
                "datablocks": {"materials": ["CMat"]},
                "link": true,
                "relative": true,
            }),
            prop,
        );
        let _ = run_blood(&sb, "edit", B_LOCAL_BLOOD, false, &[arg_f("size", 1.4)], prop);
        let _ = rpc_ok(&sb, "edit", "session.save", json!({"path": b_s}), prop);

        let d2 = wake_daemon(&sb, "chain")?;
        let mut c2 = d2.client().map_err(anyhow::Error::from)?;
        assert_eq!(client_digest(&mut c2, prop), digest0, "{prop}: edited-master wake digest");
        let edited_obj = client_inspect_object(&mut c2, "BObj", prop);
        vec3_near(prop, "edited-master wake location", obj_location(&edited_obj), before_loc, 1e-4);
        vec3_near(prop, "edited-master wake extents", obj_extents(&edited_obj), before_ext, 1e-4);
        let p3 = sb.path("p3.png");
        let stale = client_invalid_state(&mut c2, "render.frame", cycles_png_params(&p3), prop);
        assert!(
            stale.contains("linked library changed"),
            "{prop}: stale render refusal message: {stale}"
        );
        assert!(!p3.exists(), "{prop}: refused render wrote an image");
        client_ping(&mut c2, prop);
        drop(c2);
        stop_daemon(d2, prop);

        // Restore exact master bytes and checkpoint: fresh wake renders byte-identical.
        fs::write(&c_path, &c_bytes)?;
        fs::write(&b_path, &b_bytes)?;
        copy_tree(&backup, &park_data_dir(&sb, "chain"), prop);
        let d3 = wake_daemon(&sb, "chain")?;
        let mut c3 = d3.client().map_err(anyhow::Error::from)?;
        assert_eq!(client_digest(&mut c3, prop), digest0, "{prop}: restored wake digest");
        let p4 = sb.path("p4.png");
        render_wb(&mut c3, &p4, prop);
        let px4 = png_rgba(&p4, prop);
        let changed_restored = diff_pixels(prop, "restored master render", &px0, &px4);
        assert_eq!(
            changed_restored, 0,
            "{prop}: restored masters render differs by {changed_restored} pixels"
        );
        drop(c3);
        stop_daemon(d3, prop);
        assert_eq!(file_blake3_hex(&c_path), c_hash, "{prop}: C master bytes changed");
        assert_eq!(file_blake3_hex(&b_path), b_hash, "{prop}: B master bytes changed");
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("{prop}: {error:#}"));
}

/// P-BB-10D-S05-2: deleting a linked master while parked still wakes with exact digest and
/// liveness, reports missing_library on save(copy), refuses render without output, and
/// recovers when the exact bytes are restored (while an edit is refused as stale).
#[test]
fn t10d_s05_park_wake_missing_master_liveness_and_recovery() {
    let prop = "P-BB-10D-S05-2";
    let Some(_w) = require_cycles(prop) else {
        return;
    };
    let run = || -> Result<()> {
        let sb = Sandbox::new("t10-s05-2")?;
        let master = sb.path("proj/lib/master.blend");
        let shot = sb.path("proj/shots/shot.blend");
        let master_s = master.to_string_lossy().into_owned();
        let shot_s = shot.to_string_lossy().into_owned();

        let _ = run_blood(
            &sb,
            "auth2",
            MASTER_ROOT_BLOOD,
            true,
            &[
                arg_f("size", 1.0),
                arg_f("r", 0.9),
                arg_f("g", 0.05),
                arg_f("b", 0.05),
            ],
            prop,
        );
        let _ = rpc_ok(&sb, "auth2", "session.save", json!({"path": master_s}), prop);
        reset_scene(&sb, "auth2", prop);
        let _ = rpc_ok(&sb, "auth2", "session.save", json!({"path": shot_s}), prop);
        let _ = rpc_ok(
            &sb,
            "auth2",
            "asset.load",
            json!({
                "path": master_s,
                "datablocks": {"objects": ["Root"]},
                "link": true,
                "override": true,
                "relative": true,
            }),
            prop,
        );
        let _ = run_blood(
            &sb,
            "auth2",
            MOVE_OBJ_BLOOD,
            false,
            &[
                arg_s("name", "Root"),
                arg_f("x", 1.25),
                arg_f("y", 0.0),
                arg_f("z", 0.25),
            ],
            prop,
        );
        let _ = run_blood(&sb, "auth2", SHOT_CAMERA_BLOOD, false, &[], prop);
        let _ = rpc_ok(&sb, "auth2", "session.save", json!({"path": shot_s}), prop);
        let master_bytes = fs::read(&master)?;
        let master_hash = file_blake3_hex(&master);

        let d = Daemon::start_in(
            &sb,
            direct_opts(&sb, "miss")?.idle_shutdown(2).park_on_idle(true),
        )
        .map_err(anyhow::Error::from)?;
        let mut c = d.client().map_err(anyhow::Error::from)?;
        let _ = client_ok(&mut c, "session.open", json!({"path": shot_s}), prop);
        let digest0 = client_digest(&mut c, prop);
        let pre = client_inspect_object(&mut c, "Root", prop);
        let pre_loc = obj_location(&pre);
        vec3_near(prop, "pre-park Root location", pre_loc, [1.25, 0.0, 0.25], 1e-4);
        let pre_ext = obj_extents(&pre);
        vec3_near(prop, "pre-park Root extents", pre_ext, [1.0, 1.0, 1.0], 1e-4);
        let p0 = sb.path("miss0.png");
        render_wb(&mut c, &p0, prop);
        let px0 = png_rgba(&p0, prop);
        assert!(opaque_pixels(&px0) > 20, "{prop}: baseline render blank");
        // render_wb runs a program (s.frame + s.render), which marks the session dirty;
        // re-save so the parked checkpoint represents the clean saved shot.
        let _ = client_ok(&mut c, "session.save", json!({"path": shot_s}), prop);
        let info_pre = client_ok(&mut c, "session.info", json!({}), prop);
        assert_eq!(info_pre["dirty"], json!(false), "{prop}: shot dirty before park: {info_pre}");
        assert_eq!(file_blake3_hex(&master), master_hash, "{prop}: master changed before park");
        drop(c);

        let (_m, state, _ckpt) = park_and_check(&sb, "miss", d, prop);
        assert_eq!(state["digest"]["scene"], json!(digest0), "{prop}: parked digest mismatch");
        let backup = sb.path("backup-miss");
        copy_tree(&park_data_dir(&sb, "miss"), &backup, prop);
        fs::remove_file(&master)?;

        let d1 = wake_daemon(&sb, "miss")?;
        let mut c1 = d1.client().map_err(anyhow::Error::from)?;
        client_ping(&mut c1, prop);
        assert_eq!(client_digest(&mut c1, prop), digest0, "{prop}: missing-master wake digest");
        let info = client_ok(&mut c1, "session.info", json!({}), prop);
        assert_eq!(info["dirty"], json!(false), "{prop}: saved shot dirty after wake: {info}");
        let obj = client_inspect_object(&mut c1, "Root", prop);
        vec3_near(prop, "missing-master wake location", obj_location(&obj), pre_loc, 1e-4);
        vec3_near(prop, "missing-master wake extents", obj_extents(&obj), pre_ext, 1e-4);
        let insp = client_ok(&mut c1, "scene.inspect", json!({}), prop);
        let libs: Vec<String> = insp["libraries"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        assert!(
            libs.iter().any(|p| p.ends_with("lib/master.blend")),
            "{prop}: library missing from inspect: {libs:?}"
        );

        let probe = sb.path("probe.blend");
        let probe_s = probe.to_string_lossy().into_owned();
        let saved = client_ok(
            &mut c1,
            "session.save",
            json!({"path": probe_s, "copy": true}),
            prop,
        );
        let codes: Vec<String> = saved["problems"]["top"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|p| p["code"].as_str().map(str::to_owned))
            .collect();
        assert!(
            codes.iter().any(|c| c == "missing_library"),
            "{prop}: save did not report missing_library: {saved}"
        );
        let info_after = client_ok(&mut c1, "session.info", json!({}), prop);
        assert_eq!(
            info_after["filepath"], info["filepath"],
            "{prop}: copy save changed active filepath"
        );

        let stale_path = sb.path("miss-stale.png");
        let stale = client_invalid_state(&mut c1, "render.frame", cycles_png_params(&stale_path), prop);
        assert!(
            stale.contains("missing") || stale.contains("linked library changed"),
            "{prop}: missing master refusal message: {stale}"
        );
        assert!(!stale_path.exists(), "{prop}: refused render wrote an image");
        client_ping(&mut c1, prop);
        assert_eq!(client_digest(&mut c1, prop), digest0, "{prop}: refused render mutated digest");

        fs::write(&master, &master_bytes)?;
        let p1 = sb.path("miss1.png");
        render_wb(&mut c1, &p1, prop);
        let px1 = png_rgba(&p1, prop);
        assert!(opaque_pixels(&px1) > 20, "{prop}: restored master render blank");
        let changed = diff_pixels(prop, "restored master render", &px0, &px1);
        assert_eq!(changed, 0, "{prop}: restored master render differs by {changed} pixels");

        let mut edited = master_bytes.clone();
        edited.push(0);
        fs::write(&master, edited)?;
        let stale_path2 = sb.path("miss-stale2.png");
        let stale2 = client_invalid_state(
            &mut c1,
            "render.frame",
            cycles_png_params(&stale_path2),
            prop,
        );
        assert!(
            stale2.contains("linked library changed"),
            "{prop}: edited master refusal message: {stale2}"
        );
        assert!(!stale_path2.exists(), "{prop}: edited-master refusal wrote an image");
        client_ping(&mut c1, prop);
        drop(c1);
        stop_daemon(d1, prop);
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("{prop}: {error:#}"));
}

/// P-BB-10D-S05-3: parked libraries.blrc layout (BLRC magic, version 1, count, entries) and
/// malformed sidecars with matching manifest checksums all fail wake closed with the matching
/// receipt error while leaving manifest, scene.blend and checkpoint untouched.
#[test]
fn t10d_s05_parked_library_receipts_magic_version_trailing_integrity() {
    let prop = "P-BB-10D-S05-3";
    let run = || -> Result<()> {
        let sb = Sandbox::new("t10-s05-3")?;
        let master = sb.path("proj/lib/master.blend");
        let shot = sb.path("proj/shots/shot.blend");
        let master_s = master.to_string_lossy().into_owned();
        let shot_s = shot.to_string_lossy().into_owned();

        let _ = run_blood(
            &sb,
            "rcpta",
            MASTER_ROOT_BLOOD,
            true,
            &[
                arg_f("size", 1.0),
                arg_f("r", 0.9),
                arg_f("g", 0.05),
                arg_f("b", 0.05),
            ],
            prop,
        );
        let _ = rpc_ok(&sb, "rcpta", "session.save", json!({"path": master_s}), prop);
        reset_scene(&sb, "rcpta", prop);
        let _ = rpc_ok(&sb, "rcpta", "session.save", json!({"path": shot_s}), prop);
        let _ = rpc_ok(
            &sb,
            "rcpta",
            "asset.load",
            json!({
                "path": master_s,
                "datablocks": {"objects": ["Root"]},
                "link": true,
                "override": true,
                "relative": true,
            }),
            prop,
        );
        let _ = run_blood(
            &sb,
            "rcpta",
            MOVE_OBJ_BLOOD,
            false,
            &[
                arg_s("name", "Root"),
                arg_f("x", 1.25),
                arg_f("y", 0.0),
                arg_f("z", 0.25),
            ],
            prop,
        );
        let _ = rpc_ok(&sb, "rcpta", "session.save", json!({"path": shot_s}), prop);

        let d = Daemon::start_in(
            &sb,
            direct_opts(&sb, "rcpt")?.idle_shutdown(2).park_on_idle(true),
        )
        .map_err(anyhow::Error::from)?;
        let mut c = d.client().map_err(anyhow::Error::from)?;
        let _ = client_ok(&mut c, "session.open", json!({"path": shot_s}), prop);
        let digest0 = client_digest(&mut c, prop);
        drop(c);
        let (_m, state, ckpt) = park_and_check(&sb, "rcpt", d, prop);
        assert_eq!(state["digest"]["scene"], json!(digest0), "{prop}: parked digest mismatch");

        let sidecar = ckpt.join("libraries.blrc");
        let pristine = fs::read(&sidecar)?;
        let entries = parse_blrc(&pristine, prop);
        assert_eq!(entries.len(), 1, "{prop}: expected one library receipt, got {entries:?}");
        assert!(
            entries[0].0.ends_with("lib/master.blend"),
            "{prop}: receipt path {:?}",
            entries[0].0
        );
        assert_eq!(
            entries[0].1.len(),
            64,
            "{prop}: receipt hash is not 64 hex: {:?}",
            entries[0].1
        );
        assert!(
            entries[0].1.bytes().all(|b| b.is_ascii_hexdigit()),
            "{prop}: receipt hash is not hex: {:?}",
            entries[0].1
        );

        let backup = sb.path("backup-rcpt");
        copy_tree(&park_data_dir(&sb, "rcpt"), &backup, prop);
        let manifest_path = park_data_dir(&sb, "rcpt").join("manifest.json");
        let scene_path = ckpt.join("scene.blend");
        let cases: [(&str, &str); 5] = [
            ("wrong_magic", "unsupported library receipts"),
            ("wrong_version", "unsupported library receipts"),
            ("trailing_byte", "trailing bytes in library receipts"),
            ("truncated", "truncated library receipts"),
            ("oversized_len", "truncated library receipts"),
        ];
        for (kind, expected) in cases {
            copy_tree(&backup, &park_data_dir(&sb, "rcpt"), prop);
            let mut bytes = pristine.clone();
            match kind {
                "wrong_magic" => bytes[0..4].copy_from_slice(b"BAD!"),
                "wrong_version" => bytes[4..8].copy_from_slice(&2u32.to_le_bytes()),
                "trailing_byte" => bytes.push(0),
                "truncated" => {
                    let kept = bytes.len() - 1;
                    bytes.truncate(kept);
                }
                "oversized_len" => bytes[12..16].copy_from_slice(&u32::MAX.to_le_bytes()),
                other => bail!("{prop}: unknown mutation kind {other}"),
            }
            fs::write(&sidecar, &bytes)?;
            fs::set_permissions(&sidecar, fs::Permissions::from_mode(0o600))?;
            let mut manifest: Value = serde_json::from_slice(&fs::read(&manifest_path)?)?;
            rewrite_manifest_entry(&ckpt, &manifest_path, &mut manifest, "libraries.blrc")?;
            let manifest_before = fs::read(&manifest_path)?;
            let scene_before = fs::read(&scene_path)?;
            let opts = direct_opts(&sb, "rcpt")?.env("BAKU_REQUIRE_CHECKPOINT", "1");
            let message = match Daemon::start_in(&sb, opts) {
                Ok(mut daemon) => {
                    let _ = daemon.finish();
                    bail!("{prop}: malformed {kind} receipt was accepted on wake");
                }
                Err(failure) => format!("{:#}", anyhow::Error::from(failure)),
            };
            assert!(
                message.contains("SESSION_RESTORE_FAILED"),
                "{prop}: {kind} error lacked SESSION_RESTORE_FAILED: {message}"
            );
            assert!(
                message.contains(expected),
                "{prop}: {kind} expected {expected:?}, got: {message}"
            );
            assert_eq!(
                fs::read(&manifest_path)?,
                manifest_before,
                "{prop}: {kind} wake modified manifest"
            );
            assert_eq!(
                fs::read(&scene_path)?,
                scene_before,
                "{prop}: {kind} wake modified scene.blend"
            );
            assert!(ckpt.is_dir(), "{prop}: {kind} wake removed checkpoint dir");
            assert!(manifest_path.is_file(), "{prop}: {kind} wake consumed manifest");
        }

        copy_tree(&backup, &park_data_dir(&sb, "rcpt"), prop);
        let d1 = wake_daemon(&sb, "rcpt")?;
        let mut c1 = d1.client().map_err(anyhow::Error::from)?;
        assert_eq!(client_digest(&mut c1, prop), digest0, "{prop}: pristine control wake digest");
        client_ping(&mut c1, prop);
        drop(c1);
        stop_daemon(d1, prop);
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("{prop}: {error:#}"));
}

/// P-BB-10D-S05-4: property test over override transforms, master size and relative vs
/// absolute linking: park/wake preserves digest, override transform, bbox extents and
/// stored library spelling while never rewriting the master bytes.
#[test]
fn t10d_s05_park_wake_linked_override_transform_pbt() {
    let prop = "P-BB-10D-S05-4";
    let sb = Sandbox::new("t10-s05-4").expect("P-BB-10D-S05-4: sandbox");
    bb_property(
        prop,
        4,
        gens::tuple((
            gens::f32_range(-2.0..=2.0),
            gens::f32_range(-2.0..=2.0),
            gens::f32_range(-1.0..=1.5),
            gens::f32_range(0.5..=1.8),
            gens::bool(),
        )),
        |_cx, (x, y, z, size, relative)| {
            let outcome = (|| -> Result<()> {
                let master = sb.path("proj/lib/m/master.blend");
                let shot = sb.path("proj/shots/shot.blend");
                let master_s = master.to_string_lossy().into_owned();
                let shot_s = shot.to_string_lossy().into_owned();
                let _ = run_blood(
                    &sb,
                    "auth4",
                    MASTER_ROOT_BLOOD,
                    true,
                    &[
                        arg_f("size", f64::from(size)),
                        arg_f("r", 0.8),
                        arg_f("g", 0.2),
                        arg_f("b", 0.1),
                    ],
                    prop,
                );
                let _ = rpc_ok(&sb, "auth4", "session.save", json!({"path": master_s}), prop);
                reset_scene(&sb, "auth4", prop);
                let _ = rpc_ok(&sb, "auth4", "session.save", json!({"path": shot_s}), prop);
                let _ = rpc_ok(
                    &sb,
                    "auth4",
                    "asset.load",
                    json!({
                        "path": master_s,
                        "datablocks": {"objects": ["Root"]},
                        "link": true,
                        "override": true,
                        "relative": relative,
                    }),
                    prop,
                );
                let _ = run_blood(
                    &sb,
                    "auth4",
                    MOVE_OBJ_BLOOD,
                    false,
                    &[
                        arg_s("name", "Root"),
                        arg_f("x", f64::from(x)),
                        arg_f("y", f64::from(y)),
                        arg_f("z", f64::from(z)),
                    ],
                    prop,
                );
                let _ = rpc_ok(&sb, "auth4", "session.save", json!({"path": shot_s}), prop);
                let hash_before = file_blake3_hex(&master);

                let d = Daemon::start_in(
                    &sb,
                    direct_opts(&sb, "pbt")?.idle_shutdown(2).park_on_idle(true),
                )
                .map_err(anyhow::Error::from)?;
                let mut c = d.client().map_err(anyhow::Error::from)?;
                let _ = client_ok(&mut c, "session.open", json!({"path": shot_s}), prop);
                let digest0 = client_digest(&mut c, prop);
                let pre = client_inspect_object(&mut c, "Root", prop);
                let pre_loc = obj_location(&pre);
                let pre_ext = obj_extents(&pre);
                vec3_near(
                    prop,
                    "pre-park override location",
                    pre_loc,
                    [f64::from(x), f64::from(y), f64::from(z)],
                    1e-4,
                );
                vec3_near(prop, "pre-park override extents", pre_ext, [f64::from(size); 3], 1e-4);
                let insp = client_ok(&mut c, "scene.inspect", json!({}), prop);
                let libs: Vec<String> = insp["libraries"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect();
                assert_eq!(libs.len(), 1, "{prop}: expected one library, got {libs:?}");
                if relative {
                    assert!(
                        libs[0].starts_with("//") && libs[0].ends_with("lib/m/master.blend"),
                        "{prop}: relative stored library {libs:?}"
                    );
                } else {
                    assert!(
                        Path::new(&libs[0]).is_absolute()
                            && libs[0].ends_with("lib/m/master.blend"),
                        "{prop}: absolute stored library {libs:?}"
                    );
                }

                drop(c);
                let (_m, state, _ckpt) = park_and_check(&sb, "pbt", d, prop);
                assert_eq!(state["digest"]["scene"], json!(digest0), "{prop}: parked digest mismatch");

                let d1 = wake_daemon(&sb, "pbt")?;
                let mut c1 = d1.client().map_err(anyhow::Error::from)?;
                assert_eq!(client_digest(&mut c1, prop), digest0, "{prop}: woken digest mismatch");
                client_ping(&mut c1, prop);
                let post = client_inspect_object(&mut c1, "Root", prop);
                vec3_near(prop, "post-wake override location", obj_location(&post), pre_loc, 1e-4);
                vec3_near(prop, "post-wake override extents", obj_extents(&post), pre_ext, 1e-4);
                let insp1 = client_ok(&mut c1, "scene.inspect", json!({}), prop);
                let libs1: Vec<String> = insp1["libraries"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect();
                assert_eq!(libs1, libs, "{prop}: libraries changed across park/wake");
                assert_eq!(file_blake3_hex(&master), hash_before, "{prop}: master bytes rewritten");
                drop(c1);
                stop_daemon(d1, prop);
                Ok(())
            })();
            if let Err(error) = outcome {
                panic!("{prop}: {error:#}");
            }
        },
    )
    .check();
}

/// P-BB-10D-S05-5: Cycles CPU EXR render of a linked master material is linear-parity exact
/// across park/wake. Editing the master while parked still wakes to parked bytes and refuses
/// render; session.open reloads the edited blue master, and restoring the original bytes and
/// checkpoint reproduces the red baseline EXR.
#[test]
fn t10d_s05_park_wake_cycles_linked_material_linear_exr() {
    let prop = "P-BB-10D-S05-5";
    let Some(_w) = require_cycles(prop) else {
        return;
    };
    let run = || -> Result<()> {
        let sb = Sandbox::new("t10-s05-5")?;
        let master = sb.path("proj/lib/master.blend");
        let shot = sb.path("proj/shots/shot.blend");
        let master_s = master.to_string_lossy().into_owned();
        let shot_s = shot.to_string_lossy().into_owned();

        let _ = run_blood(
            &sb,
            "cycauth",
            MASTER_ROOT_BLOOD,
            true,
            &[
                arg_f("size", 1.0),
                arg_f("r", 0.9),
                arg_f("g", 0.05),
                arg_f("b", 0.05),
            ],
            prop,
        );
        let _ = rpc_ok(&sb, "cycauth", "session.save", json!({"path": master_s}), prop);
        reset_scene(&sb, "cycauth", prop);
        let _ = rpc_ok(&sb, "cycauth", "session.save", json!({"path": shot_s}), prop);
        let _ = rpc_ok(
            &sb,
            "cycauth",
            "asset.load",
            json!({
                "path": master_s,
                "datablocks": {"objects": ["Root"]},
                "link": true,
                "override": true,
                "relative": true,
            }),
            prop,
        );
        let _ = run_blood(&sb, "cycauth", SHOT_CAMERA_BLOOD, false, &[], prop);
        let _ = rpc_ok(&sb, "cycauth", "session.save", json!({"path": shot_s}), prop);
        let master_bytes = fs::read(&master)?;
        let master_hash = file_blake3_hex(&master);

        let d = Daemon::start_in(
            &sb,
            direct_opts(&sb, "cyc")?.idle_shutdown(2).park_on_idle(true),
        )
        .map_err(anyhow::Error::from)?;
        let mut c = d.client().map_err(anyhow::Error::from)?;
        let _ = client_ok(&mut c, "session.open", json!({"path": shot_s}), prop);
        let digest0 = client_digest(&mut c, prop);
        let exr0_path = sb.path("s05_exr0.exr");
        let (_r0, exr0) = render_cycles_exr_client(&mut c, &exr0_path, prop);
        let mean0 = exr_rgb_mean(&exr0);
        assert!(
            mean0[0] > 4.0 * mean0[1] && mean0[0] > 4.0 * mean0[2],
            "{prop}: baseline EXR is not red-dominated: {mean0:?}"
        );
        assert!(mean0[0] > 0.002, "{prop}: baseline EXR too dark: {mean0:?}");
        drop(c);

        let (_m, state, ckpt) = park_and_check(&sb, "cyc", d, prop);
        assert_eq!(state["digest"]["scene"], json!(digest0), "{prop}: parked digest mismatch");
        let sidecar = fs::read(ckpt.join("libraries.blrc"))?;
        let entries = parse_blrc(&sidecar, prop);
        assert_eq!(entries.len(), 1, "{prop}: expected one library receipt");
        assert!(
            entries[0].0.ends_with("lib/master.blend"),
            "{prop}: receipt path {:?}",
            entries[0].0
        );
        let backup = sb.path("backup-cyc");
        copy_tree(&park_data_dir(&sb, "cyc"), &backup, prop);

        // Rewrite the master material to blue while parked.
        let _ = run_blood(
            &sb,
            "edit5",
            MASTER_ROOT_BLOOD,
            true,
            &[
                arg_f("size", 1.0),
                arg_f("r", 0.05),
                arg_f("g", 0.05),
                arg_f("b", 0.9),
            ],
            prop,
        );
        let _ = rpc_ok(&sb, "edit5", "session.save", json!({"path": master_s}), prop);

        let d1 = wake_daemon(&sb, "cyc")?;
        let mut c1 = d1.client().map_err(anyhow::Error::from)?;
        assert_eq!(client_digest(&mut c1, prop), digest0, "{prop}: edited-master wake digest");
        client_ping(&mut c1, prop);
        let exr1_path = sb.path("s05_exr1.exr");
        let stale = client_invalid_state(
            &mut c1,
            "render.frame",
            cycles_params(&exr1_path),
            prop,
        );
        assert!(
            stale.contains("linked library changed"),
            "{prop}: stale EXR refusal message: {stale}"
        );
        assert!(!exr1_path.exists(), "{prop}: refused EXR render wrote output");
        client_ping(&mut c1, prop);

        // Fresh session.open reloads the edited blue master from disk.
        let _ = client_ok(&mut c1, "session.open", json!({"path": shot_s}), prop);
        let exr_fresh_path = sb.path("s05_exr_fresh.exr");
        let (_rf, exr_fresh) = render_cycles_exr_client(&mut c1, &exr_fresh_path, prop);
        let fresh_mean = exr_rgb_mean(&exr_fresh);
        assert!(
            fresh_mean[2] > 4.0 * fresh_mean[0] && fresh_mean[2] > 4.0 * fresh_mean[1],
            "{prop}: fresh reopen EXR is not blue-dominated: {fresh_mean:?}"
        );
        drop(c1);
        stop_daemon(d1, prop);

        // Restore exact master bytes and checkpoint; wake must reproduce the baseline EXR.
        fs::write(&master, &master_bytes)?;
        copy_tree(&backup, &park_data_dir(&sb, "cyc"), prop);
        let d2 = wake_daemon(&sb, "cyc")?;
        let mut c2 = d2.client().map_err(anyhow::Error::from)?;
        assert_eq!(client_digest(&mut c2, prop), digest0, "{prop}: restored wake digest");
        let exr2_path = sb.path("s05_exr2.exr");
        let (_r2, exr2) = render_cycles_exr_client(&mut c2, &exr2_path, prop);
        let mean2 = exr_rgb_mean(&exr2);
        for (got, want) in mean2.iter().zip(mean0.iter()) {
            near(prop, "restored EXR mean parity", *got, *want, 1e-5);
        }
        let mut max_diff = 0.0_f64;
        for y in 0..exr0.height {
            for x in 0..exr0.width {
                let a = exr_rgb_pixel(&exr0, x, y);
                let b = exr_rgb_pixel(&exr2, x, y);
                for (av, bv) in a.iter().zip(b.iter()) {
                    max_diff = max_diff.max((av - bv).abs());
                }
            }
        }
        assert!(max_diff <= 1e-3, "{prop}: restored EXR pixel drift {max_diff}");
        assert_eq!(file_blake3_hex(&master), master_hash, "{prop}: restored master bytes differ");
        drop(c2);
        stop_daemon(d2, prop);
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("{prop}: {error:#}"));
}
