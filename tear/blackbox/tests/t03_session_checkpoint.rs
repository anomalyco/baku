#![cfg(unix)]

//! T03 — session parking, checkpoints, open/save/reset, linked libraries, request keys,
//! multi-session isolation and checkpoint tamper refusal (P-BB-03-1..P-BB-03-9).

use anyhow::{Context, Result, anyhow, bail, ensure};
use ba_tear_bb::locks::{
    fnv1a64, life_lock_path, socket_path_for, wait_lock_gone,
};
use ba_tear_bb::oracles::{image_diff, read_blend, read_image};
use ba_tear_bb::{
    Client, Daemon, DaemonOpts, ErrorCode, Sandbox, bb_property, require_gpu, wait_path_gone,
    wait_until,
};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tear_pbt::prelude::*;

/// One Blood program used for scene edits. Parameterized through host arguments so the
/// compiled Blood plugin is reused across property trials.
const EDIT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Box")
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let mat = baku.arg_str("mat", "Red")
    let frame = baku.arg_u32("frame", 0u32)
    let m = match s.try_material(mat)? {
        .Some(existing) => existing,
        .None => s.material(mat, baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?,
    }
    let _ = s.box(name, 1.0, 1.0, 1.0)?.at(x, y, z)?.mat(m)?
    s.frame(frame)?
}
"#;

struct Parked {
    logical_dir: PathBuf,
    checkpoint_dir: PathBuf,
    manifest_path: PathBuf,
    manifest: Value,
    state: Value,
    digest: String,
    scene_path: PathBuf,
    scene_bytes: Vec<u8>,
}

fn data_dir(sb: &Sandbox, session: &str) -> PathBuf {
    sb.runtime_dir
        .join("sessions")
        .join("logical")
        .join(session)
}

fn manifest_path(sb: &Sandbox, session: &str) -> PathBuf {
    data_dir(sb, session).join("manifest.json")
}

fn owner_private(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|meta| meta.permissions().mode() & 0o077 == 0)
        .unwrap_or(false)
}

fn set_private(path: &Path, mode: u32) {
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
}

fn read_json(path: &Path) -> Result<Value> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    fs::write(path, serde_json::to_vec(value)?).with_context(|| format!("write {}", path.display()))?;
    set_private(path, 0o600);
    Ok(())
}

fn copy_tree(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst).with_context(|| format!("mkdir {}", dst.display()))?;
    set_private(dst, 0o700);
    for entry in fs::read_dir(src).with_context(|| format!("readdir {}", src.display()))? {
        let entry = entry?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        let meta = fs::symlink_metadata(&from)?;
        if meta.is_dir() {
            copy_tree(&from, &to)?;
        } else if meta.is_file() {
            fs::copy(&from, &to).with_context(|| format!("copy {}", from.display()))?;
            set_private(&to, 0o600);
        } else {
            bail!("unexpected non-regular file in backup: {}", from.display());
        }
    }
    Ok(())
}

fn restore_tree(backup: &Path, dst: &Path) -> Result<()> {
    if dst.exists() {
        fs::remove_dir_all(dst).with_context(|| format!("remove {}", dst.display()))?;
    }
    copy_tree(backup, dst)
}

fn start_daemon(sb: &Sandbox, session: &str, idle_secs: Option<u64>, park: bool) -> Result<Daemon> {
    let mut opts = DaemonOpts::direct(session);
    if let Some(secs) = idle_secs {
        opts = opts.idle_shutdown(secs);
    }
    if park {
        opts = opts.park_on_idle(true);
    }
    Daemon::start_in(sb, opts).map_err(anyhow::Error::from)
}

fn start_reset(sb: &Sandbox, session: &str, idle_secs: Option<u64>) -> Result<(Daemon, Client)> {
    let daemon = start_daemon(sb, session, idle_secs, idle_secs.is_some())?;
    let mut client = daemon.client().map_err(anyhow::Error::from)?;
    client
        .ok("session.reset", json!({}))
        .map_err(anyhow::Error::from)?;
    Ok((daemon, client))
}

fn program_edit(
    client: &mut Client,
    name: &str,
    pos: (f64, f64, f64),
    mat: &str,
    frame: u32,
) -> Result<()> {
    let args = vec![
        format!("name={name}"),
        format!("x={:.4}", pos.0),
        format!("y={:.4}", pos.1),
        format!("z={:.4}", pos.2),
        format!("mat={mat}"),
        format!("frame={frame}"),
    ];
    let result = client
        .ok(
            "program.run",
            json!({"code": EDIT_SCRIPT, "args": args, "include_qa": false}),
        )
        .map_err(anyhow::Error::from)?;
    ensure!(result["ok"] == true, "program.run failed: {result}");
    Ok(())
}

fn scene_digest(client: &mut Client) -> Result<String> {
    let info = client
        .ok("session.info", json!({"digest": true}))
        .map_err(anyhow::Error::from)?;
    let digest = info["digest"]["scene"].as_str().unwrap_or("");
    ensure!(
        digest.len() == 16 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid scene digest in {info}"
    );
    Ok(digest.to_owned())
}

fn check_manifest_files(logical: &Path, manifest: &Value) -> Result<PathBuf> {
    ensure!(manifest["format"] == 1, "manifest format: {manifest}");
    ensure!(manifest["state"] == "parked", "manifest state: {manifest}");
    let generation = manifest["generation"]
        .as_u64()
        .ok_or_else(|| anyhow!("manifest generation missing: {manifest}"))?;
    let checkpoint_rel = manifest["checkpoint"]
        .as_str()
        .ok_or_else(|| anyhow!("manifest checkpoint missing: {manifest}"))?;
    ensure!(
        checkpoint_rel == format!("checkpoints/{generation}"),
        "unexpected checkpoint reference {checkpoint_rel:?}"
    );
    let checkpoint_dir = logical.join(checkpoint_rel);
    let files = manifest["files"]
        .as_array()
        .ok_or_else(|| anyhow!("manifest files missing: {manifest}"))?;
    ensure!(!files.is_empty() && files.len() <= 4096, "manifest file count");
    let mut total = 0u64;
    let mut saw_scene = false;
    let mut saw_state = false;
    for entry in files {
        let rel = entry["path"]
            .as_str()
            .ok_or_else(|| anyhow!("file entry without path: {entry}"))?;
        ensure!(
            !rel.is_empty()
                && !rel.starts_with('/')
                && !rel.split('/').any(|part| part.is_empty() || part == "." || part == ".."),
            "unsafe checkpoint path {rel:?}"
        );
        if rel == "scene.blend" {
            saw_scene = true;
        }
        if rel == "state.json" {
            saw_state = true;
        }
        let file = checkpoint_dir.join(rel);
        let meta = fs::symlink_metadata(&file).with_context(|| format!("stat {}", file.display()))?;
        ensure!(meta.is_file(), "checkpoint entry is not a file: {}", file.display());
        ensure!(owner_private(&file), "checkpoint file is not owner-private: {}", file.display());
        let size = entry["size"].as_u64().unwrap_or(u64::MAX);
        ensure!(meta.len() == size, "size mismatch for {rel}");
        let bytes = fs::read(&file)?;
        let checksum = entry["checksum"].as_str().unwrap_or("");
        ensure!(
            checksum == format!("{:016x}", fnv1a64(&bytes)),
            "checksum mismatch for {rel}"
        );
        total = total.saturating_add(size);
    }
    ensure!(saw_scene && saw_state, "manifest missing scene.blend or state.json");
    ensure!(
        manifest["total_bytes"].as_u64() == Some(total),
        "manifest total_bytes does not match its entries"
    );
    Ok(checkpoint_dir)
}

fn park_daemon(sb: &Sandbox, session: &str, daemon: &mut Daemon) -> Result<Parked> {
    ensure!(
        daemon.wait_exit(Duration::from_secs(20)),
        "daemon did not park and exit; log:\n{}",
        daemon.log_text()
    );
    wait_until(
        Duration::from_secs(5),
        Duration::from_millis(20),
        "parked manifest",
        || manifest_path(sb, session).is_file(),
    )?;
    let logical_dir = data_dir(sb, session);
    let manifest_path = logical_dir.join("manifest.json");
    ensure!(owner_private(&manifest_path), "manifest is not owner-private");
    let manifest = read_json(&manifest_path)?;
    ensure!(manifest["id"] == session, "manifest names wrong session: {manifest}");
    let checkpoint_dir = check_manifest_files(&logical_dir, &manifest)?;
    let state = read_json(&checkpoint_dir.join("state.json"))?;
    let scene_name = state["scene_file"].as_str().unwrap_or("scene.blend");
    let scene_path = checkpoint_dir.join(scene_name);
    let scene_bytes = fs::read(&scene_path)?;
    let blend = read_blend(&scene_path).context("checkpoint scene.blend oracle")?;
    ensure!(
        blend.version == 503 && blend.has_dna1 && blend.has_endb,
        "checkpoint scene.blend is not a valid Blender 5.3 document"
    );
    let digest = state["digest"]["scene"]
        .as_str()
        .context("checkpoint metadata digest.scene")?
        .to_owned();
    let scratch = sb
        .runtime_dir
        .join("scratch")
        .join(format!("{session}-{}", daemon.pid()));
    ensure!(
        !scratch.exists(),
        "parked daemon scratch dir survived: {}",
        scratch.display()
    );
    daemon.finish().map_err(anyhow::Error::from)?;
    Ok(Parked {
        logical_dir,
        checkpoint_dir,
        manifest_path,
        manifest,
        state,
        digest,
        scene_path,
        scene_bytes,
    })
}

fn park_simple_scene(sb: &Sandbox, session: &str) -> Result<Parked> {
    let (mut daemon, mut client) = start_reset(sb, session, Some(1))?;
    program_edit(&mut client, "TamperBox", (1.0, 2.0, 3.0), "Red", 5)?;
    let _ = scene_digest(&mut client)?;
    let parked = park_daemon(sb, session, &mut daemon)?;
    ensure!(parked.state["dirty"] == true, "dirty scene must park protected");
    ensure!(parked.state["file"] == "", "unsaved scene file path: {}", parked.state["file"]);
    ensure!(parked.state["frame"] == 5, "checkpoint frame: {}", parked.state["frame"]);
    ensure!(parked.state["objects"] == 1, "checkpoint object count: {}", parked.state["objects"]);
    Ok(parked)
}

fn rewrite_manifest_entry(
    checkpoint_dir: &Path,
    manifest_path: &Path,
    manifest: &mut Value,
    rel: &str,
) -> Result<()> {
    let bytes = fs::read(checkpoint_dir.join(rel))
        .with_context(|| format!("read checkpoint entry {rel}"))?;
    let size = bytes.len() as u64;
    let checksum = format!("{:016x}", fnv1a64(&bytes));
    {
        let files = manifest["files"]
            .as_array_mut()
            .ok_or_else(|| anyhow!("manifest files array missing"))?;
        let entry = files
            .iter_mut()
            .find(|entry| entry["path"] == rel)
            .ok_or_else(|| anyhow!("manifest has no entry for {rel}"))?;
        entry["size"] = json!(size);
        entry["checksum"] = json!(checksum);
    }
    let total: u64 = manifest["files"]
        .as_array()
        .map(|files| files.iter().filter_map(|f| f["size"].as_u64()).sum())
        .unwrap_or(0);
    manifest["total_bytes"] = json!(total);
    write_json(manifest_path, manifest)
}

fn apply_tamper(logical: &Path, kind: &str) -> Result<()> {
    let manifest_path = logical.join("manifest.json");
    let mut manifest = read_json(&manifest_path)?;
    let checkpoint_dir = check_manifest_files(logical, &manifest)?;
    match kind {
        "manifest_format" => {
            manifest["format"] = json!(2);
            write_json(&manifest_path, &manifest)?;
        }
        "manifest_id" => {
            manifest["id"] = json!("other-session");
            write_json(&manifest_path, &manifest)?;
        }
        "manifest_checkpoint" => {
            manifest["checkpoint"] = json!("checkpoints/999");
            write_json(&manifest_path, &manifest)?;
        }
        "manifest_checksum" => {
            let scene_path = checkpoint_dir.join("scene.blend");
            let mut bytes = fs::read(&scene_path)?;
            let index = bytes.len() / 2;
            bytes[index] ^= 0xff;
            fs::write(&scene_path, bytes)?;
            set_private(&scene_path, 0o600);
        }
        _ => {
            let state_path = checkpoint_dir.join("state.json");
            let mut state = read_json(&state_path)?;
            match kind {
                "state_digest" => {
                    state["digest"]["scene"] = json!("0000000000000000");
                }
                "state_format" => state["format"] = json!(2),
                "state_scene_file" => state["scene_file"] = json!("../escape.blend"),
                "state_objects" => {
                    let objects = state["objects"].as_i64().unwrap_or(0) + 1;
                    state["objects"] = json!(objects);
                }
                "state_snapshots_missing" => {
                    state
                        .as_object_mut()
                        .ok_or_else(|| anyhow!("checkpoint metadata is not an object"))?
                        .remove("snapshots");
                }
                "state_snapshots_session" => {
                    state["snapshots"]["session"] = json!("other-session");
                }
                other => bail!("unknown tamper case {other}"),
            }
            write_json(&state_path, &state)?;
            rewrite_manifest_entry(&checkpoint_dir, &manifest_path, &mut manifest, "state.json")?;
        }
    }
    Ok(())
}

fn wake_refused(sb: &Sandbox, session: &str, expected: &str) -> Result<String> {
    let message = match start_daemon(sb, session, None, false) {
        Ok(mut daemon) => {
            let _ = daemon.finish();
            bail!("wake succeeded although {expected:?} should have been refused");
        }
        Err(error) => format!("{error:#}"),
    };
    ensure!(
        message.contains(expected),
        "wake error did not contain {expected:?}:\n{message}"
    );
    ensure!(
        manifest_path(sb, session).exists(),
        "refused wake consumed the parked manifest"
    );
    Ok(message)
}

/// P-BB-03-1: session.reset replies exactly and writes an empty Blender 5.3 document for
/// random in-range (width, height, samples, fps); independent oracle reads the saved .blend.
#[test]
fn p_bb_03_1_reset_contract_pbt() {
    let sb = Sandbox::new("t03-reset-pbt").expect("P-BB-03-1: sandbox");
    let mut daemon = start_daemon(&sb, "reset", None, false).expect("P-BB-03-1: daemon");
    let mut client = daemon.client().expect("P-BB-03-1: client");
    bb_property(
        "P-BB-03-1",
        12,
        gens::tuple((
            gens::u32_range(4..=1024),
            gens::u32_range(4..=1024),
            gens::u32_range(1..=64),
            gens::u32_range(1..=120),
        )),
        |_cx, (width, height, samples, fps)| -> Result<(), String> {
            let mut run = || -> Result<()> {
                let result = client
                    .ok(
                        "session.reset",
                        json!({"width": width, "height": height, "samples": samples, "fps": fps}),
                    )
                    .map_err(anyhow::Error::from)?;
                ensure!(result["object_count"].as_u64() == Some(0), "reset result: {result}");
                ensure!(result["engine"] == "BLENDER_EEVEE", "reset result: {result}");
                ensure!(
                    result["resolution"] == json!([width, height, 100]),
                    "reset resolution: {result}"
                );
                ensure!(result["fps"].as_u64() == Some(u64::from(fps)), "reset fps: {result}");
                let scene = client
                    .ok("scene.inspect", json!({"detail": true}))
                    .map_err(anyhow::Error::from)?;
                ensure!(scene["frame_current"].as_i64() == Some(1), "reset frame: {scene}");
                ensure!(scene["resolution"] == json!([width, height, 100]), "scene res: {scene}");
                ensure!(scene["fps"].as_u64() == Some(u64::from(fps)), "scene fps: {scene}");
                ensure!(scene["engine"] == "BLENDER_EEVEE", "scene engine: {scene}");
                ensure!(
                    scene["objects_total"].as_u64() == Some(0)
                        && scene["objects"].as_array().is_some_and(Vec::is_empty),
                    "reset must leave no objects: {scene}"
                );
                let path = sb.path("pbt-reset.blend");
                let path_s = path.to_string_lossy().into_owned();
                let saved = client
                    .ok("session.save", json!({"path": path_s}))
                    .map_err(anyhow::Error::from)?;
                let file_len = fs::metadata(&path)?.len();
                ensure!(saved["bytes"].as_u64() == Some(file_len), "save bytes: {saved}");
                let blend = read_blend(&path)?;
                ensure!(blend.version == 503, "blend version: {}", blend.version);
                ensure!(blend.compressed == "none", "blend compression: {}", blend.compressed);
                ensure!(
                    blend.has_dna1 && blend.has_endb && blend.block_count > 0,
                    "blend structure invalid"
                );
                let info = client
                    .ok("session.info", json!({}))
                    .map_err(anyhow::Error::from)?;
                ensure!(info["dirty"].as_bool() == Some(false), "reset dirty: {info}");
                ensure!(info["filepath"].as_str() == Some(path_s.as_str()), "reset filepath: {info}");
                ensure!(info["snapshots_count"].as_u64() == Some(0), "reset snapshots: {info}");
                ensure!(info["blender_version"] == "5.3.0", "blender version: {info}");
                Ok(())
            };
            run().map_err(|error| format!("P-BB-03-1: {error:#}"))
        },
    )
    .check();
    let _ = client
        .ok("session.shutdown", json!({}))
        .expect("P-BB-03-1: shutdown");
    assert!(
        daemon.wait_exit(Duration::from_secs(10)),
        "P-BB-03-1: daemon did not exit"
    );
    daemon.finish().expect("P-BB-03-1: clean finish");
}

/// P-BB-03-1: session.reset accepts integral floats, rejects out-of-range/overflow/wrong-type
/// parameters without touching the scene, and keeps snapshots unless clear_snapshots=true.
#[test]
fn p_bb_03_1_reset_validation_and_clear_snapshots() {
    let run = || -> Result<()> {
        let sb = Sandbox::new("t03-reset-val")?;
        let (mut daemon, mut client) = start_reset(&sb, "resetval", None)?;
        program_edit(&mut client, "KeepBox", (0.5, 0.25, 1.5), "Red", 0)?;
        let snap = client
            .ok("snapshot.save", json!({"name": "keep", "note": "before validation"}))
            .map_err(anyhow::Error::from)?;
        let snap_path = PathBuf::from(snap["path"].as_str().context("snapshot path")?);
        assert!(snap_path.is_file(), "snapshot file missing at {}", snap_path.display());
        let digest = scene_digest(&mut client)?;

        for params in [
            json!({"width": 3}),
            json!({"height": 65_537}),
            json!({"samples": 0}),
            json!({"fps": 0}),
            json!({"width": 4_294_967_296u64}),
            json!({"width": 10.5}),
            json!({"height": "abc"}),
            json!({"fps": true}),
            json!({"unknown_param": 1}),
        ] {
            let body = client
                .err(
                    "P-BB-03-1",
                    "session.reset",
                    params.clone(),
                    ErrorCode::ValidationError,
                )
                .map_err(anyhow::Error::from)?;
            assert!(body.message.contains("params"), "P-BB-03-1: error should name params: {body:?}");
            assert_eq!(scene_digest(&mut client)?, digest, "P-BB-03-1: invalid reset changed scene for {params}");
        }

        let info = client.ok("session.info", json!({})).map_err(anyhow::Error::from)?;
        assert!(info["dirty"].as_bool() == Some(true), "P-BB-03-1: invalid reset changed dirty: {info}");
        assert_eq!(info["snapshots_count"].as_u64(), Some(1), "P-BB-03-1: snapshot lost after invalid reset");

        let integral = client
            .ok(
                "session.reset",
                json!({"width": 640.0, "height": 480.0, "samples": 8.0, "fps": 30.0}),
            )
            .map_err(anyhow::Error::from)?;
        assert_eq!(
            integral["resolution"],
            json!([640, 480, 100]),
            "P-BB-03-1: integral floats were not accepted: {integral}"
        );
        assert_eq!(integral["fps"].as_u64(), Some(30), "P-BB-03-1: fps mismatch");

        let kept = client.ok("session.info", json!({})).map_err(anyhow::Error::from)?;
        assert_eq!(kept["snapshots_count"].as_u64(), Some(1), "P-BB-03-1: reset dropped snapshot by default");
        assert!(snap_path.is_file(), "P-BB-03-1: snapshot file deleted without clear_snapshots");

        let defaults = client
            .ok("session.reset", json!({"clear_snapshots": true}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(
            defaults,
            json!({"object_count": 0, "engine": "BLENDER_EEVEE", "resolution": [1920, 1080, 100], "fps": 24}),
            "P-BB-03-1: default reset result"
        );
        assert!(!snap_path.exists(), "P-BB-03-1: clear_snapshots left snapshot blob");
        let cleared = client.ok("session.info", json!({})).map_err(anyhow::Error::from)?;
        assert_eq!(cleared["snapshots_count"].as_u64(), Some(0), "P-BB-03-1: snapshots not cleared");
        assert!(cleared["current_snapshot"].is_null(), "P-BB-03-1: current snapshot not cleared");
        client
            .err(
                "P-BB-03-1",
                "snapshot.restore",
                json!({"name": "keep"}),
                ErrorCode::NotFound,
            )
            .map_err(anyhow::Error::from)?;

        let _ = client.ok("session.shutdown", json!({})).map_err(anyhow::Error::from)?;
        assert!(daemon.wait_exit(Duration::from_secs(10)), "P-BB-03-1: daemon did not exit");
        daemon.finish().map_err(anyhow::Error::from)?;
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("P-BB-03-1: {error:#}"));
}

/// P-BB-03-2: save/open roundtrip, zstd compression, copy semantics and independent .blend
/// oracle over random object names, transforms and flag combinations.
#[test]
fn p_bb_03_2_save_open_roundtrip_pbt() {
    let run_property = || -> Result<()> {
        let sb = Sandbox::new("t03-save-pbt")?;
        let mut daemon = start_daemon(&sb, "save", None, false)?;
        let mut client = daemon.client().map_err(anyhow::Error::from)?;
        bb_property(
            "P-BB-03-2",
            10,
            gens::tuple((
                gens::u32_range(1..=99),
                gens::f32_range(-4.0..=4.0),
                gens::f32_range(-4.0..=4.0),
                gens::f32_range(-4.0..=4.0),
                gens::bool(),
            )),
            |_cx, (index, x, y, z, compress)| -> Result<(), String> {
                let mut run = || -> Result<()> {
                    client
                        .ok("session.reset", json!({}))
                        .map_err(anyhow::Error::from)?;
                    let name = format!("Box{index}");
                    let name2 = format!("Box{index}Extra");
                    program_edit(&mut client, &name, (f64::from(x), f64::from(y), f64::from(z)), "Red", 0)?;
                    let digest_one = scene_digest(&mut client)?;
                    let plain = sb.path("pbt-plain.blend");
                    let plain_s = plain.to_string_lossy().into_owned();
                    let copied = client
                        .ok("session.save", json!({"path": plain_s, "copy": true}))
                        .map_err(anyhow::Error::from)?;
                    let plain_len = fs::metadata(&plain)?.len();
                    ensure!(copied["bytes"].as_u64() == Some(plain_len), "copy bytes: {copied}");
                    let plain_blend = read_blend(&plain)?;
                    ensure!(plain_blend.version == 503, "plain version");
                    ensure!(plain_blend.compressed == "none", "plain compressed: {}", plain_blend.compressed);
                    ensure!(plain_blend.has_dna1 && plain_blend.has_endb, "plain structure");
                    let info = client.ok("session.info", json!({})).map_err(anyhow::Error::from)?;
                    ensure!(info["dirty"].as_bool() == Some(true), "copy changed dirty: {info}");
                    ensure!(info["filepath"].as_str() == Some(""), "copy changed filepath: {info}");

                    let saved = sb.path("pbt-saved.blend");
                    let saved_s = saved.to_string_lossy().into_owned();
                    let active = client
                        .ok("session.save", json!({"path": saved_s, "compress": compress}))
                        .map_err(anyhow::Error::from)?;
                    let saved_len = fs::metadata(&saved)?.len();
                    ensure!(active["bytes"].as_u64() == Some(saved_len), "active bytes: {active}");
                    let saved_blend = read_blend(&saved)?;
                    ensure!(saved_blend.version == 503, "saved version");
                    let expected_compression = if compress { "zstd" } else { "none" };
                    ensure!(
                        saved_blend.compressed == expected_compression,
                        "compression {} != {expected_compression}",
                        saved_blend.compressed
                    );
                    if compress {
                        ensure!(saved_len < plain_len, "compressed {saved_len} >= plain {plain_len}");
                    }
                    let info = client.ok("session.info", json!({})).map_err(anyhow::Error::from)?;
                    ensure!(info["dirty"].as_bool() == Some(false), "save did not clear dirty: {info}");
                    ensure!(info["filepath"].as_str() == Some(saved_s.as_str()), "save filepath: {info}");
                    ensure!(
                        info["file"]["size"].as_u64() == Some(saved_len),
                        "file stat: {info}"
                    );

                    program_edit(&mut client, &name2, (f64::from(x) + 0.5, f64::from(y), f64::from(z)), "Blue", 0)?;
                    let digest_two = scene_digest(&mut client)?;
                    ensure!(digest_two != digest_one, "edit did not change digest");

                    let second = sb.path("pbt-second.blend");
                    let second_s = second.to_string_lossy().into_owned();
                    let copy2 = client
                        .ok("session.save", json!({"path": second_s, "copy": true, "compress": compress}))
                        .map_err(anyhow::Error::from)?;
                    let second_len = fs::metadata(&second)?.len();
                    ensure!(copy2["bytes"].as_u64() == Some(second_len), "second copy bytes");
                    let second_blend = read_blend(&second)?;
                    ensure!(second_blend.version == 503, "second version");
                    ensure!(second_blend.compressed == expected_compression, "second compression");
                    let info = client.ok("session.info", json!({})).map_err(anyhow::Error::from)?;
                    ensure!(info["dirty"].as_bool() == Some(true), "second copy changed dirty: {info}");
                    ensure!(info["filepath"].as_str() == Some(saved_s.as_str()), "second copy changed filepath: {info}");

                    client.ok("session.reset", json!({})).map_err(anyhow::Error::from)?;
                    let empty_digest = scene_digest(&mut client)?;
                    ensure!(empty_digest != digest_two && empty_digest != digest_one, "reset digest");

                    let opened = client
                        .ok("session.open", json!({"path": saved_s}))
                        .map_err(anyhow::Error::from)?;
                    ensure!(opened["object_count"].as_u64() == Some(1), "open saved count: {opened}");
                    ensure!(opened["dirty"].as_bool() == Some(false), "open dirty: {opened}");
                    ensure!(scene_digest(&mut client)? == digest_one, "reopened saved digest");

                    let opened2 = client
                        .ok("session.open", json!({"path": second_s}))
                        .map_err(anyhow::Error::from)?;
                    ensure!(opened2["object_count"].as_u64() == Some(2), "open second count: {opened2}");
                    ensure!(scene_digest(&mut client)? == digest_two, "reopened second digest");
                    Ok(())
                };
                run().map_err(|error| format!("P-BB-03-2: {error:#}"))
            },
        )
        .check();
        let _ = client
            .ok("session.shutdown", json!({}))
            .map_err(anyhow::Error::from)?;
        assert!(daemon.wait_exit(Duration::from_secs(10)), "P-BB-03-2: daemon did not exit");
        daemon.finish().map_err(anyhow::Error::from)?;
        Ok(())
    };
    run_property().unwrap_or_else(|error| panic!("P-BB-03-2: {error:#}"));
}

/// P-BB-03-2: save schema rejects undocumented handler keys, relative paths remap by default
/// on save-as, missing libraries report problems, and open rejects missing/corrupt/legacy
/// files without changing the session and honours read_only.
#[test]
fn p_bb_03_2_save_flags_remap_and_open_rejections() {
    let run = || -> Result<()> {
        let sb = Sandbox::new("t03-save-open")?;
        let (mut daemon, mut client) = start_reset(&sb, "saveopen", None)?;
        program_edit(&mut client, "CheckBox", (1.0, 0.0, 0.0), "Red", 0)?;
        let digest = scene_digest(&mut client)?;

        let refused = sb.path("refused.blend");
        let refused_s = refused.to_string_lossy().into_owned();
        client
            .err(
                "P-BB-03-2",
                "session.save",
                json!({"path": refused_s, "check_existing": true}),
                ErrorCode::ValidationError,
            )
            .map_err(anyhow::Error::from)?;
        assert!(!refused.exists(), "P-BB-03-2: check_existing validation still wrote file");
        client
            .err(
                "P-BB-03-2",
                "session.save",
                json!({"path": refused_s, "relative_remap": false}),
                ErrorCode::ValidationError,
            )
            .map_err(anyhow::Error::from)?;
        assert!(!refused.exists(), "P-BB-03-2: relative_remap validation still wrote file");

        let blocker = sb.write_file("blocker", b"not a directory")?;
        let unwritable = blocker.join("child").join("scene.blend");
        client
            .err(
                "P-BB-03-2",
                "session.save",
                json!({"path": unwritable.to_string_lossy()}),
                ErrorCode::BlenderError,
            )
            .map_err(anyhow::Error::from)?;
        assert!(blocker.is_file(), "P-BB-03-2: failed save replaced blocker file");
        assert!(!blocker.join("child").exists(), "P-BB-03-2: failed save created a directory");
        let info = client.ok("session.info", json!({})).map_err(anyhow::Error::from)?;
        assert_eq!(info["dirty"].as_bool(), Some(true), "P-BB-03-2: failed save changed dirty");
        assert_eq!(scene_digest(&mut client)?, digest, "P-BB-03-2: failed save changed scene");

        let lib = sb.path("proj/a/lib.blend");
        let lib_s = lib.to_string_lossy().into_owned();
        let scene = sb.path("proj/a/scene.blend");
        let scene_s = scene.to_string_lossy().into_owned();
        let copy = sb.path("proj/b/copy.blend");
        let copy_s = copy.to_string_lossy().into_owned();
        client.ok("session.reset", json!({})).map_err(anyhow::Error::from)?;
        program_edit(&mut client, "Hero", (0.0, 0.0, 0.0), "Red", 0)?;
        client
            .ok("session.save", json!({"path": lib_s}))
            .map_err(anyhow::Error::from)?;
        client.ok("session.reset", json!({})).map_err(anyhow::Error::from)?;
        client
            .ok("session.save", json!({"path": scene_s}))
            .map_err(anyhow::Error::from)?;
        let loaded = client
            .ok(
                "asset.load",
                json!({
                    "path": lib_s,
                    "link": true,
                    "override": true,
                    "relative": true,
                    "datablocks": {"objects": ["Hero"]},
                }),
            )
            .map_err(anyhow::Error::from)?;
        assert!(
            loaded["loaded_count"].as_u64().is_some_and(|n| n >= 1),
            "P-BB-03-2: asset.load loaded nothing: {loaded}"
        );
        let libraries = loaded["libraries"].as_array().cloned().unwrap_or_default();
        let canonical_lib = fs::canonicalize(&lib)?;
        assert!(
            libraries.iter().any(|v| {
                v.as_str().is_some_and(|s| {
                    Path::new(s) == canonical_lib.as_path()
                        || fs::canonicalize(s).ok().as_deref() == Some(canonical_lib.as_path())
                })
            }),
            "P-BB-03-2: asset.load did not name {canonical_lib:?}: {libraries:?}"
        );
        client
            .ok("session.save", json!({"path": scene_s}))
            .map_err(anyhow::Error::from)?;
        client.ok("session.reset", json!({})).map_err(anyhow::Error::from)?;
        client
            .ok("session.open", json!({"path": scene_s}))
            .map_err(anyhow::Error::from)?;
        let linked_digest = scene_digest(&mut client)?;
        let copied = client
            .ok("session.save", json!({"path": copy_s, "copy": true}))
            .map_err(anyhow::Error::from)?;
        assert!(
            copied.get("problems").is_none(),
            "P-BB-03-2: remapped copy reported problems: {copied}"
        );
        client.ok("session.reset", json!({})).map_err(anyhow::Error::from)?;
        let opened_copy = client
            .ok("session.open", json!({"path": copy_s}))
            .map_err(anyhow::Error::from)?;
        let copy_digest = scene_digest(&mut client)?;
        // The library is referenced by path in the digest, and copy-save remapped
        // //lib.blend -> //../a/lib.blend; save a copy back beside the library to verify the
        // linked scene's content hashes identically again.
        let back = sb.path("proj/a/back.blend");
        let back_s = back.to_string_lossy().into_owned();
        let back_saved = client
            .ok("session.save", json!({"path": back_s, "copy": true}))
            .map_err(anyhow::Error::from)?;
        assert!(
            back_saved.get("problems").is_none(),
            "P-BB-03-2: remapping the copy back reported problems: {back_saved}"
        );
        client.ok("session.reset", json!({})).map_err(anyhow::Error::from)?;
        client
            .ok("session.open", json!({"path": back_s}))
            .map_err(anyhow::Error::from)?;
        let back_digest = scene_digest(&mut client)?;
        assert_eq!(
            back_digest, linked_digest,
            "P-BB-03-2: copy content differs from the linked scene (copy digest {copy_digest}, opened {opened_copy})"
        );
        client.ok("session.reset", json!({})).map_err(anyhow::Error::from)?;
        client
            .ok("session.open", json!({"path": copy_s}))
            .map_err(anyhow::Error::from)?;
        let round = sb.path("proj/b/round.blend");
        let round_s = round.to_string_lossy().into_owned();
        let round_saved = client
            .ok("session.save", json!({"path": round_s, "copy": true}))
            .map_err(anyhow::Error::from)?;
        assert!(
            round_saved.get("problems").is_none(),
            "P-BB-03-2: default relative remap lost the library on reopen: {round_saved}"
        );
        assert!(
            opened_copy["object_count"].as_u64().is_some_and(|n| n >= 1),
            "P-BB-03-2: opened remapped copy has no objects: {opened_copy}"
        );

        fs::remove_file(&lib)?;
        let after_delete = sb.path("proj/b/after_delete.blend");
        let after_delete_s = after_delete.to_string_lossy().into_owned();
        let missing = client
            .ok("session.save", json!({"path": after_delete_s, "copy": true}))
            .map_err(anyhow::Error::from)?;
        let top = missing["problems"]["top"].as_array().cloned().unwrap_or_default();
        assert!(
            top.iter().any(|issue| issue["code"] == "missing_library"),
            "P-BB-03-2: missing library not reported in problems: {missing}"
        );

        // open rejection, read_only, open replaces the scene
        client.ok("session.reset", json!({})).map_err(anyhow::Error::from)?;
        program_edit(&mut client, "ValidBox", (1.0, 2.0, 3.0), "Red", 0)?;
        let valid = sb.path("valid.blend");
        let valid_s = valid.to_string_lossy().into_owned();
        client
            .ok("session.save", json!({"path": valid_s}))
            .map_err(anyhow::Error::from)?;
        let valid_digest = scene_digest(&mut client)?;
        program_edit(&mut client, "ExtraBox", (0.0, -1.0, 0.5), "Blue", 0)?;
        let changed = scene_digest(&mut client)?;
        assert_ne!(changed, valid_digest, "P-BB-03-2: second edit did not change digest");

        let missing_path = sb.path("does-not-exist.blend");
        client
            .err(
                "P-BB-03-2",
                "session.open",
                json!({"path": missing_path.to_string_lossy()}),
                ErrorCode::NotFound,
            )
            .map_err(anyhow::Error::from)?;
        assert_eq!(scene_digest(&mut client)?, changed, "P-BB-03-2: missing open changed scene");

        let corrupt = sb.write_file("corrupt.blend", b"not a blend")?;
        let corrupt_err = client
            .err(
                "P-BB-03-2",
                "session.open",
                json!({"path": corrupt.to_string_lossy()}),
                ErrorCode::BlenderError,
            )
            .map_err(anyhow::Error::from)?;
        assert!(
            corrupt_err.message.contains("invalid blend"),
            "P-BB-03-2: corrupt open message: {corrupt_err:?}"
        );
        assert_eq!(scene_digest(&mut client)?, changed, "P-BB-03-2: corrupt open changed scene");

        let legacy = sb.write_file("legacy.blend", b"BLENDER-v402")?;
        assert!(read_blend(&legacy).is_err(), "P-BB-03-2: oracle accepted legacy blend");
        let legacy_err = client
            .err(
                "P-BB-03-2",
                "session.open",
                json!({"path": legacy.to_string_lossy()}),
                ErrorCode::BlenderError,
            )
            .map_err(anyhow::Error::from)?;
        assert!(
            legacy_err.message.contains("Blender < 5.0")
                && legacy_err.message.contains("re-save in Blender 5.0+"),
            "P-BB-03-2: legacy open message: {legacy_err:?}"
        );
        assert_eq!(scene_digest(&mut client)?, changed, "P-BB-03-2: legacy open changed scene");
        let info = client.ok("session.info", json!({})).map_err(anyhow::Error::from)?;
        assert_eq!(info["dirty"].as_bool(), Some(true), "P-BB-03-2: rejected open changed dirty");

        let ro = client
            .ok("session.open", json!({"path": valid_s, "read_only": true}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(ro["dirty"].as_bool(), Some(false), "P-BB-03-2: read_only open dirty: {ro}");
        assert_eq!(scene_digest(&mut client)?, valid_digest, "P-BB-03-2: read_only open digest");
        let info = client.ok("session.info", json!({})).map_err(anyhow::Error::from)?;
        assert_eq!(info["read_only"], true, "P-BB-03-2: read_only flag not reported: {info}");
        assert_eq!(
            info["snapshots_count"].as_u64(),
            Some(0),
            "P-BB-03-2: open preserved nothing unexpected"
        );
        let ro_save = sb.path("ro-attempt.blend");
        let ro_save_s = ro_save.to_string_lossy().into_owned();
        client
            .err(
                "P-BB-03-2",
                "session.save",
                json!({"path": ro_save_s}),
                ErrorCode::InvalidState,
            )
            .map_err(anyhow::Error::from)?;
        assert!(!ro_save.exists(), "P-BB-03-2: read-only save wrote a file");

        let normal = client
            .ok("session.open", json!({"path": valid_s}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(normal["object_count"].as_u64(), Some(1), "P-BB-03-2: open valid count: {normal}");
        let info = client.ok("session.info", json!({})).map_err(anyhow::Error::from)?;
        assert!(
            info.get("read_only").is_none_or(Value::is_null),
            "P-BB-03-2: read_only survived a normal open: {info}"
        );
        assert_eq!(info["filepath"].as_str(), Some(valid_s.as_str()), "P-BB-03-2: open filepath");
        let scene = client
            .ok("scene.inspect", json!({"detail": true}))
            .map_err(anyhow::Error::from)?;
        let names: Vec<&str> = scene["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|row| row["name"].as_str())
            .collect();
        assert_eq!(names, vec!["ValidBox"], "P-BB-03-2: open did not replace the scene");

        let _ = client.ok("session.shutdown", json!({})).map_err(anyhow::Error::from)?;
        assert!(daemon.wait_exit(Duration::from_secs(10)), "P-BB-03-2: daemon did not exit");
        daemon.finish().map_err(anyhow::Error::from)?;
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("P-BB-03-2: {error:#}"));
}

/// P-BB-03-3: idle parking with --park-on-idle preserves dirty edits, transforms, materials,
/// frame, snapshots (including the reserved name "scene"), command_count and checkpoint files;
/// waking restores them exactly and snapshot.restore rewinds through the preserved parent chain.
#[test]
fn p_bb_03_3_idle_park_wake_exactness() {
    let run = || -> Result<()> {
        let sb = Sandbox::new("t03-park")?;
        let session = "park";
        let (mut daemon1, mut client1) = start_reset(&sb, session, Some(1))?;
        let reset = client1
            .ok(
                "session.reset",
                json!({"width": 320, "height": 180, "samples": 8, "fps": 30}),
            )
            .map_err(anyhow::Error::from)?;
        assert_eq!(reset["resolution"], json!([320, 180, 100]), "P-BB-03-3: reset resolution");
        program_edit(&mut client1, "ParkedBox", (1.25, -0.5, 2.75), "Red", 17)?;
        program_edit(&mut client1, "SecondBox", (-2.0, 1.5, 0.75), "Blue", 17)?;
        let digest_two = scene_digest(&mut client1)?;
        let snap_scene = client1
            .ok("snapshot.save", json!({"name": "scene", "note": "base"}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(snap_scene["name"], "scene", "P-BB-03-3: reserved snapshot name: {snap_scene}");
        assert!(snap_scene["parent"].is_null(), "P-BB-03-3: first snapshot parent: {snap_scene}");
        assert_eq!(snap_scene["object_count"].as_u64(), Some(2), "P-BB-03-3: first snapshot count");
        program_edit(&mut client1, "ExtraBox", (0.5, 0.25, 1.0), "Red", 17)?;
        let digest_three = scene_digest(&mut client1)?;
        assert_ne!(digest_three, digest_two, "P-BB-03-3: edit did not change digest");
        let snap_draft = client1
            .ok("snapshot.save", json!({"name": "draft", "note": "after extra"}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(snap_draft["parent"], "scene", "P-BB-03-3: second snapshot parent: {snap_draft}");
        assert_eq!(snap_draft["object_count"].as_u64(), Some(3), "P-BB-03-3: second snapshot count");

        let scene = client1
            .ok("scene.inspect", json!({"detail": true}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(scene["frame_current"].as_i64(), Some(17), "P-BB-03-3: frame: {scene}");
        assert_eq!(scene["resolution"], json!([320, 180, 100]), "P-BB-03-3: resolution");
        assert_eq!(scene["fps"].as_u64(), Some(30), "P-BB-03-3: fps");
        assert_eq!(scene["objects_total"].as_u64(), Some(3), "P-BB-03-3: objects");
        let parked_row = scene["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|row| row["name"] == "ParkedBox")
            .context("ParkedBox missing from live scene")?;
        let loc = parked_row["location"].as_array().cloned().unwrap_or_default();
        assert_eq!(loc.len(), 3, "P-BB-03-3: ParkedBox location: {parked_row}");
        let got = [
            loc[0].as_f64().unwrap_or(0.0),
            loc[1].as_f64().unwrap_or(0.0),
            loc[2].as_f64().unwrap_or(0.0),
        ];
        for (got, want) in got.iter().zip([1.25, -0.5, 2.75]) {
            assert!((got - want).abs() < 1e-4, "P-BB-03-3: ParkedBox location {got} != {want}");
        }

        let info_before = client1
            .ok("session.info", json!({"digest": true}))
            .map_err(anyhow::Error::from)?;
        let count_before = info_before["command_count"].as_u64().context("command_count")?;
        assert_eq!(info_before["dirty"].as_bool(), Some(true), "P-BB-03-3: dirty before park");
        assert_eq!(info_before["filepath"].as_str(), Some(""), "P-BB-03-3: filepath before park");
        let snapshot_rows = info_before["snapshots"].as_array().cloned().unwrap_or_default();
        assert_eq!(snapshot_rows.len(), 2, "P-BB-03-3: snapshots before park");
        assert_eq!(snapshot_rows[0]["name"], "scene", "P-BB-03-3: snapshot order");
        assert_eq!(snapshot_rows[1]["name"], "draft", "P-BB-03-3: snapshot order");
        assert_eq!(info_before["current_snapshot"], "draft", "P-BB-03-3: current snapshot");
        assert_eq!(info_before["digest"]["scene"], json!(digest_three), "P-BB-03-3: digest before park");
        drop(client1);

        let parked = park_daemon(&sb, session, &mut daemon1)?;
        assert_eq!(parked.state["dirty"].as_bool(), Some(true), "P-BB-03-3: checkpoint dirty");
        assert_eq!(parked.state["file"].as_str(), Some(""), "P-BB-03-3: checkpoint file");
        assert_eq!(parked.state["frame"].as_i64(), Some(17), "P-BB-03-3: checkpoint frame");
        assert_eq!(parked.state["objects"].as_i64(), Some(3), "P-BB-03-3: checkpoint objects");
        assert_eq!(parked.state["digest"]["scene"], json!(digest_three), "P-BB-03-3: checkpoint digest");
        assert_eq!(
            parked.state["command_count"].as_u64(),
            Some(count_before + 1),
            "P-BB-03-3: checkpoint command_count must include only the pre-park info command"
        );
        assert_eq!(parked.state["gpu_capable"], false, "P-BB-03-3: gpu_capable");
        assert_eq!(parked.manifest["protected"], true, "P-BB-03-3: dirty checkpoint must be protected");
        assert_eq!(parked.manifest["metadata"]["dirty"], true, "P-BB-03-3: manifest dirty summary");
        assert_eq!(parked.manifest["metadata"]["file"], "", "P-BB-03-3: manifest file summary");
        assert_eq!(parked.manifest["metadata"]["gpu_capable"], false, "P-BB-03-3: manifest gpu summary");
        assert_eq!(parked.state["snapshots"]["format"], "baku.snapshots/1", "P-BB-03-3: snapshot manifest format");
        assert_eq!(parked.state["snapshots"]["session"], session, "P-BB-03-3: snapshot manifest session");
        assert_eq!(parked.state["snapshots"]["order"], json!(["scene", "draft"]), "P-BB-03-3: snapshot order in checkpoint");
        assert_eq!(parked.state["snapshots"]["current"], "draft", "P-BB-03-3: snapshot current in checkpoint");
        let snap_rows = parked.state["snapshots"]["snapshots"].as_array().cloned().unwrap_or_default();
        assert_eq!(snap_rows.len(), 2, "P-BB-03-3: checkpoint snapshot rows");
        let files = parked.manifest["files"].as_array().cloned().unwrap_or_default();
        let snapshot_entries: Vec<&Value> = files
            .iter()
            .filter(|entry| entry["path"].as_str().is_some_and(|p| p.starts_with("snapshots/")))
            .collect();
        assert_eq!(snapshot_entries.len(), 2, "P-BB-03-3: snapshot blobs not in checkpoint");
        for row in &snap_rows {
            let file = row["file"].as_str().context("snapshot row file")?;
            let blob = parked.checkpoint_dir.join("snapshots").join(file);
            assert!(blob.is_file(), "P-BB-03-3: snapshot blob missing {}", blob.display());
            let blend = read_blend(&blob)?;
            assert_eq!(blend.version, 503, "P-BB-03-3: snapshot blob is not 5.3");
            let expected_entry = format!("snapshots/{file}");
            assert!(
                files
                    .iter()
                    .any(|entry| entry["path"].as_str() == Some(expected_entry.as_str())),
                "P-BB-03-3: snapshot {file} not listed in manifest"
            );
        }
        assert!(
            parked.scene_path != parked.checkpoint_dir.join("snapshots/scene.blend"),
            "P-BB-03-3: snapshot named scene collides with scene.blend"
        );
        assert_eq!(parked.state["bytes"].as_u64(), Some(parked.scene_bytes.len() as u64), "P-BB-03-3: checkpoint bytes");

        let mut daemon2 = start_daemon(&sb, session, None, false)?;
        assert!(!parked.manifest_path.exists(), "P-BB-03-3: wake did not consume manifest");
        assert!(!parked.checkpoint_dir.exists(), "P-BB-03-3: wake left checkpoint payload");
        let mut client2 = daemon2.client().map_err(anyhow::Error::from)?;
        let info_after = client2
            .ok("session.info", json!({"digest": true}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(info_after["dirty"].as_bool(), Some(true), "P-BB-03-3: dirty after wake: {info_after}");
        assert_eq!(info_after["filepath"].as_str(), Some(""), "P-BB-03-3: filepath after wake");
        assert_eq!(info_after["digest"], info_before["digest"], "P-BB-03-3: digest changed across park/wake");
        assert_eq!(
            info_after["command_count"].as_u64(),
            Some(count_before + 1),
            "P-BB-03-3: wake replayed or lost commands"
        );
        let rows_after = info_after["snapshots"].as_array().cloned().unwrap_or_default();
        assert_eq!(rows_after.len(), snapshot_rows.len(), "P-BB-03-3: snapshot count after wake");
        for (before, after) in snapshot_rows.iter().zip(rows_after.iter()) {
            for key in ["name", "note", "bytes", "object_count", "current"] {
                assert_eq!(before[key], after[key], "P-BB-03-3: snapshot field {key} changed across wake");
            }
        }
        assert_eq!(info_after["current_snapshot"], "draft", "P-BB-03-3: current snapshot after wake");

        let scene_after = client2
            .ok("scene.inspect", json!({"detail": true}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(scene_after["frame_current"].as_i64(), Some(17), "P-BB-03-3: frame after wake");
        assert_eq!(scene_after["objects_total"].as_u64(), Some(3), "P-BB-03-3: objects after wake");
        assert_eq!(scene_after["resolution"], json!([320, 180, 100]), "P-BB-03-3: resolution after wake");

        let restored = client2
            .ok("snapshot.restore", json!({"name": "scene"}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(restored["name"], "scene", "P-BB-03-3: restore name: {restored}");
        assert_eq!(restored["object_count"].as_u64(), Some(2), "P-BB-03-3: restore count: {restored}");
        let info_restored = client2
            .ok("session.info", json!({"digest": true}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(info_restored["digest"]["scene"], json!(digest_two), "P-BB-03-3: restored digest");
        assert_eq!(info_restored["dirty"].as_bool(), Some(false), "P-BB-03-3: restore dirty");
        assert_eq!(info_restored["current_snapshot"], "scene", "P-BB-03-3: restore current snapshot");

        let draft = client2
            .ok("snapshot.restore", json!({"name": "draft"}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(draft["object_count"].as_u64(), Some(3), "P-BB-03-3: draft restore count");
        let parent = client2
            .ok("snapshot.restore", json!({"steps": -1}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(parent["name"], "scene", "P-BB-03-3: parent chain lost across wake: {parent}");
        assert_eq!(parent["object_count"].as_u64(), Some(2), "P-BB-03-3: parent restore count");
        assert_eq!(
            scene_digest(&mut client2)?,
            digest_two,
            "P-BB-03-3: parent restore digest"
        );

        let _ = client2.ok("session.shutdown", json!({})).map_err(anyhow::Error::from)?;
        assert!(daemon2.wait_exit(Duration::from_secs(10)), "P-BB-03-3: daemon2 did not exit");
        daemon2.finish().map_err(anyhow::Error::from)?;
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("P-BB-03-3: {error:#}"));
}

struct LinkedParked {
    parked: Parked,
    master: PathBuf,
}

fn park_linked_scene(sb: &Sandbox, session: &str) -> Result<LinkedParked> {
    let (mut daemon, mut client) = start_reset(sb, session, Some(1))?;
    let lib = sb.path("proj/a/lib.blend");
    let lib_s = lib.to_string_lossy().into_owned();
    let scene = sb.path("proj/a/scene.blend");
    let scene_s = scene.to_string_lossy().into_owned();
    program_edit(&mut client, "Hero", (0.0, 0.0, 0.0), "Red", 0)?;
    client
        .ok("session.save", json!({"path": lib_s}))
        .map_err(anyhow::Error::from)?;
    client.ok("session.reset", json!({})).map_err(anyhow::Error::from)?;
    client
        .ok("session.save", json!({"path": scene_s}))
        .map_err(anyhow::Error::from)?;
    let loaded = client
        .ok(
            "asset.load",
            json!({
                "path": lib_s,
                "link": true,
                "override": true,
                "relative": true,
                "datablocks": {"objects": ["Hero"]},
            }),
        )
        .map_err(anyhow::Error::from)?;
    ensure!(
        loaded["loaded_count"].as_u64().is_some_and(|n| n >= 1),
        "asset.load loaded nothing: {loaded}"
    );
    let digest = scene_digest(&mut client)?;
    let parked = park_daemon(sb, session, &mut daemon)?;
    let files = parked.manifest["files"].as_array().cloned().unwrap_or_default();
    let has_libraries = files
        .iter()
        .any(|entry| entry["path"] == "libraries.blrc" && entry["size"].as_u64().is_some_and(|n| n > 0));
    ensure!(has_libraries, "linked scene checkpoint has no libraries.blrc sidecar");
    ensure!(
        parked.digest == digest,
        "parked checkpoint digest {} != live digest {digest}",
        parked.digest
    );
    Ok(LinkedParked { parked, master: lib })
}

/// P-BB-03-4: a linked scene wakes from its parked bytes with the exact digest even after the
/// linked library was edited or deleted; a changed or missing library is refused on render.
#[test]
fn p_bb_03_4_linked_library_park_wake_and_stale_refusal() {
    let run = || -> Result<()> {
        let sb = Sandbox::new("t03-linked")?;
        let session = "linked";
        let linked = park_linked_scene(&sb, session)?;
        let backup = sb.path("backup-logical");
        copy_tree(&linked.parked.logical_dir, &backup)?;
        let render_path = sb.path("stale.png");
        let render_s = render_path.to_string_lossy().into_owned();
        let render_params = json!({
            "preset": "workbench",
            "width": 32,
            "height": 32,
            "attach": "none",
            "path": render_s,
            "view": {"location": [2.5, -2.5, 2.0], "target": [0.0, 0.0, 0.0]},
        });

        // Library unchanged after park: wake preserves exact document, and a reopened copy saves cleanly.
        restore_tree(&backup, &linked.parked.logical_dir)?;
        let mut daemon = start_daemon(&sb, session, None, false)?;
        let mut client = daemon.client().map_err(anyhow::Error::from)?;
        let info = client.ok("session.info", json!({"digest": true})).map_err(anyhow::Error::from)?;
        assert_eq!(info["digest"]["scene"], json!(linked.parked.digest), "P-BB-03-4: unknown library wake digest");
        let scene = client.ok("scene.inspect", json!({"detail": true})).map_err(anyhow::Error::from)?;
        assert!(scene["objects_total"].as_u64().is_some_and(|n| n >= 1), "P-BB-03-4: linked scene lost objects");
        let check = sb.path("check-unchanged.blend");
        let check_s = check.to_string_lossy().into_owned();
        let saved = client
            .ok("session.save", json!({"path": check_s, "copy": true}))
            .map_err(anyhow::Error::from)?;
        assert!(saved.get("problems").is_none(), "P-BB-03-4: unchanged library reported problems: {saved}");
        let _ = client.ok("session.shutdown", json!({})).map_err(anyhow::Error::from)?;
        assert!(daemon.wait_exit(Duration::from_secs(10)), "P-BB-03-4: daemon did not exit");
        daemon.finish().map_err(anyhow::Error::from)?;

        // Library edited while parked: wake still restores parked bytes, then render refuses stale.
        restore_tree(&backup, &linked.parked.logical_dir)?;
        let mut edited = fs::read(&linked.master)?;
        edited.push(0);
        fs::write(&linked.master, edited)?;
        let mut daemon = start_daemon(&sb, session, None, false)?;
        let mut client = daemon.client().map_err(anyhow::Error::from)?;
        let info = client.ok("session.info", json!({"digest": true})).map_err(anyhow::Error::from)?;
        assert_eq!(info["digest"]["scene"], json!(linked.parked.digest), "P-BB-03-4: edited library wake digest");
        let stale = client
            .err("P-BB-03-4", "render.frame", render_params.clone(), ErrorCode::InvalidState)
            .map_err(anyhow::Error::from)?;
        assert!(
            stale.message.contains("linked library changed"),
            "P-BB-03-4: stale library refusal message: {stale:?}"
        );
        let _ = client.ok("session.shutdown", json!({})).map_err(anyhow::Error::from)?;
        assert!(daemon.wait_exit(Duration::from_secs(10)), "P-BB-03-4: daemon did not exit");
        daemon.finish().map_err(anyhow::Error::from)?;

        // Library deleted while parked: wake still restores, then render refuses stale/missing.
        restore_tree(&backup, &linked.parked.logical_dir)?;
        fs::remove_file(&linked.master)?;
        let mut daemon = start_daemon(&sb, session, None, false)?;
        let mut client = daemon.client().map_err(anyhow::Error::from)?;
        let info = client.ok("session.info", json!({"digest": true})).map_err(anyhow::Error::from)?;
        assert_eq!(info["digest"]["scene"], json!(linked.parked.digest), "P-BB-03-4: deleted library wake digest");
        let stale = client
            .err("P-BB-03-4", "render.frame", render_params, ErrorCode::InvalidState)
            .map_err(anyhow::Error::from)?;
        assert!(
            stale.message.contains("linked library changed") || stale.message.contains("missing"),
            "P-BB-03-4: deleted library refusal message: {stale:?}"
        );
        assert!(!render_path.exists(), "P-BB-03-4: refused render wrote an image");
        let _ = client.ok("session.shutdown", json!({})).map_err(anyhow::Error::from)?;
        assert!(daemon.wait_exit(Duration::from_secs(10)), "P-BB-03-4: daemon did not exit");
        daemon.finish().map_err(anyhow::Error::from)?;
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("P-BB-03-4: {error:#}"));
}

/// P-BB-03-4: a truncated libraries.blrc sidecar (with a matching manifest checksum) is
/// refused on wake with "truncated library receipts" and the checkpoint remains retained.
#[test]
fn p_bb_03_4_truncated_library_receipts_refused() {
    let run = || -> Result<()> {
        let sb = Sandbox::new("t03-linked-cut")?;
        let session = "linkedcut";
        let linked = park_linked_scene(&sb, session)?;
        let sidecar = linked.parked.checkpoint_dir.join("libraries.blrc");
        let mut bytes = fs::read(&sidecar)?;
        bytes.pop();
        fs::write(&sidecar, &bytes)?;
        set_private(&sidecar, 0o600);
        let mut manifest = read_json(&linked.parked.manifest_path)?;
        rewrite_manifest_entry(
            &linked.parked.checkpoint_dir,
            &linked.parked.manifest_path,
            &mut manifest,
            "libraries.blrc",
        )?;
        let manifest_before = fs::read(&linked.parked.manifest_path)?;
        let scene_before = fs::read(&linked.parked.scene_path)?;
        let message = wake_refused(&sb, session, "SESSION_RESTORE_FAILED")?;
        ensure!(
            message.contains("truncated library receipts"),
            "truncated library sidecar was not detected: {message}"
        );
        ensure!(
            message.contains("checkpoint retained at"),
            "refusal did not report the retained checkpoint: {message}"
        );
        assert_eq!(
            fs::read(&linked.parked.manifest_path)?,
            manifest_before,
            "P-BB-03-4: refused wake modified the manifest"
        );
        assert_eq!(
            fs::read(&linked.parked.scene_path)?,
            scene_before,
            "P-BB-03-4: refused wake modified scene.blend"
        );
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("P-BB-03-4: {error:#}"));
}

/// P-BB-03-5: tampering any manifest or checkpoint metadata field is refused on wake with the
/// matching integrity/restore error, never starts an empty scene, and retains the checkpoint.
#[test]
fn p_bb_03_5_checkpoint_tamper_pbt() {
    let run_property = || -> Result<()> {
        let sb = Sandbox::new("t03-tamper")?;
        let session = "tamper";
        let parked = park_simple_scene(&sb, session)?;
        let backup = sb.path("backup-tamper");
        copy_tree(&parked.logical_dir, &backup)?;
        bb_property(
            "P-BB-03-5",
            8,
            gens::constant_from(vec![
                "manifest_format",
                "manifest_id",
                "manifest_checkpoint",
                "manifest_checksum",
                "state_digest",
                "state_format",
                "state_scene_file",
                "state_objects",
                "state_snapshots_missing",
                "state_snapshots_session",
            ]),
            |_cx, kind| -> Result<(), String> {
                let run = || -> Result<()> {
                    restore_tree(&backup, &parked.logical_dir)?;
                    apply_tamper(&parked.logical_dir, kind)?;
                    let expected = match kind {
                        "manifest_format" => "uses manifest format 2",
                        "manifest_id" => "names 'other-session'",
                        "manifest_checkpoint" => "unexpected checkpoint reference",
                        "manifest_checksum" => "does not match its manifest",
                        "state_digest" => "the restored scene's digest",
                        "state_format" => "unsupported metadata format",
                        "state_scene_file" => "must be a plain file name",
                        "state_objects" => "objects, the checkpoint recorded",
                        "state_snapshots_missing" => "no 'snapshots' manifest",
                        "state_snapshots_session" => "belongs to a different session",
                        other => bail!("unknown tamper kind {other}"),
                    };
                    let manifest_before = fs::read(&parked.manifest_path)?;
                    let scene_before = fs::read(&parked.scene_path)?;
                    let message = wake_refused(&sb, session, expected)?;
                    ensure!(
                        message.contains("parked") || message.contains("checkpoint") || message.contains("SESSION_RESTORE_FAILED"),
                        "refusal message lacks context for {kind}: {message}"
                    );
                    ensure!(
                        fs::read(&parked.manifest_path)? == manifest_before,
                        "refused wake modified manifest for {kind}"
                    );
                    ensure!(
                        fs::read(&parked.scene_path)? == scene_before,
                        "refused wake modified scene.blend for {kind}"
                    );
                    Ok(())
                };
                run().map_err(|error| format!("P-BB-03-5: {error:#}"))
            },
        )
        .check();
        Ok(())
    };
    run_property().unwrap_or_else(|error| panic!("P-BB-03-5: {error:#}"));
}

/// P-BB-03-5: BAKU_REQUIRE_CHECKPOINT fails a fresh daemon with the required error, a corrupt
/// manifest is refused without silently starting an empty scene, and a valid checkpoint still
/// restores when the flag is set.
#[test]
fn p_bb_03_5_require_checkpoint_and_corrupt_manifest() {
    let run = || -> Result<()> {
        let sb = Sandbox::new("t03-require")?;

        let missing_err = match Daemon::start_in(
            &sb,
            DaemonOpts::direct("need-cp")
                .idle_shutdown(0)
                .env("BAKU_REQUIRE_CHECKPOINT", "1"),
        ) {
            Ok(mut daemon) => {
                let _ = daemon.finish();
                bail!("daemon started without a checkpoint although BAKU_REQUIRE_CHECKPOINT was set");
            }
            Err(error) => format!("{error:#}"),
        };
        assert!(
            missing_err.contains("SESSION_RESTORE_FAILED: the requested checkpoint is no longer available"),
            "P-BB-03-5: missing checkpoint error: {missing_err}"
        );
        assert!(
            wait_lock_gone(&life_lock_path(&sb.runtime_dir, "need-cp"), Duration::from_secs(2)),
            "P-BB-03-5: failed daemon still holds the life lock"
        );

        let session = "corrupt";
        let parked = park_simple_scene(&sb, session)?;
        fs::write(&parked.manifest_path, b"{not a json manifest")?;
        set_private(&parked.manifest_path, 0o600);
        let garbage = fs::read(&parked.manifest_path)?;
        let message = wake_refused(&sb, session, "corrupt")?;
        assert!(
            message.contains("manifest") || message.contains("INVALID_STATE"),
            "P-BB-03-5: corrupt manifest refusal context: {message}"
        );
        assert_eq!(fs::read(&parked.manifest_path)?, garbage, "P-BB-03-5: corrupt manifest was rewritten");
        assert_eq!(fs::read(&parked.scene_path)?, parked.scene_bytes, "P-BB-03-5: corrupt manifest wake modified scene");

        // A valid checkpoint with BAKU_REQUIRE_CHECKPOINT set restores normally.
        let ok_session = "need-ok";
        let (mut daemon1, mut client1) = start_reset(&sb, ok_session, Some(1))?;
        program_edit(&mut client1, "FlagBox", (0.25, 0.5, 0.75), "Red", 0)?;
        let digest = scene_digest(&mut client1)?;
        let _ = park_daemon(&sb, ok_session, &mut daemon1)?;
        let mut daemon2 = Daemon::start_in(
            &sb,
            DaemonOpts::direct(ok_session)
                .idle_shutdown(0)
                .env("BAKU_REQUIRE_CHECKPOINT", "1"),
        )
        .map_err(anyhow::Error::from)?;
        let mut client2 = daemon2.client().map_err(anyhow::Error::from)?;
        let info = client2.ok("session.info", json!({"digest": true})).map_err(anyhow::Error::from)?;
        assert_eq!(info["digest"]["scene"], json!(digest), "P-BB-03-5: required checkpoint wake digest");
        let _ = client2.ok("session.shutdown", json!({})).map_err(anyhow::Error::from)?;
        assert!(daemon2.wait_exit(Duration::from_secs(10)), "P-BB-03-5: daemon did not exit");
        daemon2.finish().map_err(anyhow::Error::from)?;
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("P-BB-03-5: {error:#}"));
}

/// P-BB-03-7: --request-key idempotency replays session.reset without executing it again,
/// rejects key misuse with the documented error codes, and shutdown tombstones the key.
#[test]
fn p_bb_03_7_request_key_idempotency() {
    let run = || -> Result<()> {
        let sb = Sandbox::new("t03-key")?;
        let session = "keyed";
        let reset_args = [
            "--request-key",
            "key-a",
            "session.reset",
            "--width",
            "320",
            "--height",
            "180",
            "--samples",
            "4",
            "--fps",
            "24",
        ];
        let first = sb.ba_session(session, &reset_args)?;
        first.assert_ok("P-BB-03-7");
        let r1 = first.result()?;
        assert_eq!(r1["object_count"].as_u64(), Some(0), "P-BB-03-7: keyed reset: {r1}");
        assert_eq!(r1["resolution"], json!([320, 180, 100]), "P-BB-03-7: keyed reset resolution: {r1}");
        assert_eq!(r1["fps"].as_u64(), Some(24), "P-BB-03-7: keyed reset fps: {r1}");

        let blood = sb.run_blood_args(
            session,
            EDIT_SCRIPT,
            &[],
            &[
                ("name", "KeyedBox"),
                ("x", "1.0000"),
                ("y", "2.0000"),
                ("z", "3.0000"),
                ("mat", "Red"),
                ("frame", "6"),
            ],
        )?;
        blood.assert_ok("P-BB-03-7");
        let info = sb.ba_json(session, "session.info", &json!({"digest": true}))?;
        info.assert_ok("P-BB-03-7");
        let info_before = info.result()?;
        let digest = info_before["digest"]["scene"]
            .as_str()
            .context("session.info digest")?
            .to_owned();
        assert_eq!(info_before["dirty"].as_bool(), Some(true), "P-BB-03-7: edit must dirty: {info_before}");

        let replay = sb.ba_session(session, &reset_args)?;
        replay.assert_ok("P-BB-03-7");
        assert_eq!(replay.result()?, r1, "P-BB-03-7: replay result differs from first keyed reset");
        let after_replay = sb.ba_json(session, "session.info", &json!({"digest": true}))?;
        after_replay.assert_ok("P-BB-03-7");
        let info_after = after_replay.result()?;
        assert_eq!(info_after["digest"]["scene"], json!(digest), "P-BB-03-7: keyed replay reset the scene");
        assert_eq!(info_after["dirty"].as_bool(), Some(true), "P-BB-03-7: keyed replay cleared dirty");
        let scene = sb.ba_json(session, "scene.inspect", &json!({"detail": true}))?;
        scene.assert_ok("P-BB-03-7");
        let names: Vec<String> = scene.result()?["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|row| row["name"].as_str().map(str::to_owned))
            .collect();
        assert_eq!(names, vec!["KeyedBox".to_owned()], "P-BB-03-7: keyed replay changed objects");

        let reused = sb.ba_session(
            session,
            &[
                "--request-key",
                "key-a",
                "session.reset",
                "--width",
                "640",
                "--height",
                "180",
            ],
        )?;
        reused.assert_exit("P-BB-03-7", 5);
        assert_eq!(
            reused.err_code().as_deref(),
            Some("INVALID_STATE"),
            "P-BB-03-7: reused key error code: {}",
            reused.summary()
        );

        let misuse = sb.ba_session(
            session,
            &["--request-key", "other", "session.info", "--json", "{}"],
        )?;
        misuse.assert_exit("P-BB-03-7", 2);
        assert_eq!(
            misuse.err_code().as_deref(),
            Some("VALIDATION_ERROR"),
            "P-BB-03-7: request-key on info error: {}",
            misuse.summary()
        );

        let bye = sb.ba_session(session, &["session.shutdown"])?;
        bye.assert_ok("P-BB-03-7");
        let bye_json = bye.result()?;
        assert_eq!(bye_json["bye"], true, "P-BB-03-7: shutdown result: {bye_json}");
        assert_eq!(bye_json["session_id"], session, "P-BB-03-7: shutdown session id: {bye_json}");
        assert!(
            wait_lock_gone(&life_lock_path(&sb.runtime_dir, session), Duration::from_secs(10)),
            "P-BB-03-7: daemon did not exit after shutdown"
        );
        wait_path_gone(&socket_path_for(&sb.runtime_dir, session), Duration::from_secs(5))?;

        let after_close = sb.ba_session(session, &reset_args)?;
        after_close.assert_exit("P-BB-03-7", 3);
        assert_eq!(
            after_close.err_code().as_deref(),
            Some("NOT_FOUND"),
            "P-BB-03-7: closed session key error: {}",
            after_close.summary()
        );
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("P-BB-03-7: {error:#}"));
}

/// P-BB-03-7: ping/info fields, digest/producer semantics, idle clock unaffected by ping polling,
/// and scratch ownership/cleanup across a second session's sweep and shutdown.
#[test]
fn p_bb_03_7_ping_info_producer_and_idle_clock() {
    let run = || -> Result<()> {
        let sb = Sandbox::new("t03-info")?;
        let mut daemon = start_daemon(&sb, "clock", None, false)?;
        let mut client = daemon.client().map_err(anyhow::Error::from)?;
        client.ok("session.reset", json!({})).map_err(anyhow::Error::from)?;

        wait_until(
            Duration::from_secs(6),
            Duration::from_millis(100),
            "ping idle_seconds reaches 2 while polling",
            || {
                client
                    .ok("session.ping", json!({}))
                    .ok()
                    .and_then(|pong| pong["idle_seconds"].as_f64())
                    .is_some_and(|idle| idle >= 2.0)
            },
        )?;
        let pong = client.ok("session.ping", json!({})).map_err(anyhow::Error::from)?;
        assert_eq!(pong["pong"], true, "P-BB-03-7: ping pong: {pong}");
        assert_eq!(pong["session_id"], "clock", "P-BB-03-7: ping session_id: {pong}");
        assert_eq!(pong["blender_version"], "5.3.0", "P-BB-03-7: ping version: {pong}");
        assert_eq!(pong["protocol"].as_u64(), Some(6), "P-BB-03-7: ping protocol: {pong}");
        assert_eq!(pong["stopping"].as_bool(), Some(false), "P-BB-03-7: ping stopping: {pong}");
        assert_eq!(pong["gpu"]["enabled"].as_bool(), Some(false), "P-BB-03-7: ping gpu: {pong}");
        assert!(pong["uptime_s"].as_f64().is_some_and(|value| value >= 0.0), "P-BB-03-7: uptime: {pong}");
        assert!(pong["idle_seconds"].as_f64().is_some_and(|value| value >= 0.0), "P-BB-03-7: idle: {pong}");

        let info0 = client
            .ok("session.info", json!({"digest": true, "producer": true}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(info0["session_id"], "clock", "P-BB-03-7: info session: {info0}");
        assert_eq!(info0["pid"].as_u64(), Some(u64::from(daemon.pid())), "P-BB-03-7: info pid: {info0}");
        assert_eq!(info0["blender_version"], "5.3.0", "P-BB-03-7: info version: {info0}");
        assert_eq!(info0["dirty"].as_bool(), Some(false), "P-BB-03-7: info dirty: {info0}");
        assert_eq!(info0["filepath"].as_str(), Some(""), "P-BB-03-7: info filepath: {info0}");
        assert_eq!(info0["snapshots_count"].as_u64(), Some(0), "P-BB-03-7: info snapshots: {info0}");
        assert!(info0["current_snapshot"].is_null(), "P-BB-03-7: info current snapshot: {info0}");
        assert_eq!(info0["build"]["lib"].as_str(), Some(""), "P-BB-03-7: build lib: {info0}");
        assert!(info0["build"]["lib_patch"].is_null(), "P-BB-03-7: build lib_patch: {info0}");
        assert!(info0["build"]["version"].as_str().is_some_and(|v| !v.is_empty()), "P-BB-03-7: build version: {info0}");
        let digest0 = info0["digest"]["scene"].as_str().context("digest.scene")?;
        assert_eq!(digest0.len(), 16, "P-BB-03-7: digest length");
        assert!(digest0.bytes().all(|b| b.is_ascii_hexdigit()), "P-BB-03-7: digest hex");
        assert!(info0["digest"]["cameras"].is_object(), "P-BB-03-7: digest cameras");
        let producer0 = &info0["producer"];
        for key in ["content", "gpu", "fence"] {
            let value = producer0[key].as_str().unwrap_or("");
            assert!(
                value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit()),
                "P-BB-03-7: producer {key} must be 64 hex: {producer0}"
            );
        }
        assert_eq!(producer0["renderer"], "cpu session", "P-BB-03-7: producer renderer: {producer0}");

        program_edit(&mut client, "DigestBox", (1.0, 0.0, 0.0), "Red", 0)?;
        let edited = client
            .ok("session.info", json!({"digest": true, "producer": true}))
            .map_err(anyhow::Error::from)?;
        assert_ne!(edited["digest"]["scene"].as_str(), Some(digest0), "P-BB-03-7: edit did not change digest");
        assert_ne!(edited["producer"]["content"], producer0["content"], "P-BB-03-7: edit did not change producer content");
        assert_eq!(edited["producer"]["gpu"], producer0["gpu"], "P-BB-03-7: edit changed producer gpu class");
        assert_ne!(edited["producer"]["fence"], producer0["fence"], "P-BB-03-7: edit did not fence producer generation");
        assert_eq!(edited["dirty"].as_bool(), Some(true), "P-BB-03-7: edit dirty");

        let saved = sb.path("digest-saved.blend");
        let saved_s = saved.to_string_lossy().into_owned();
        let save_result = client
            .ok("session.save", json!({"path": saved_s}))
            .map_err(anyhow::Error::from)?;
        let saved_len = fs::metadata(&saved)?.len();
        let fenced = client
            .ok("session.info", json!({"digest": true, "producer": true}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(fenced["digest"]["scene"], edited["digest"]["scene"], "P-BB-03-7: save changed content digest");
        assert_ne!(fenced["producer"]["content"], edited["producer"]["content"], "P-BB-03-7: active save must change producer content (filepath is in its context)");
        assert_ne!(fenced["producer"]["fence"], edited["producer"]["fence"], "P-BB-03-7: save did not fence producer");
        assert_eq!(fenced["filepath"].as_str(), Some(saved_s.as_str()), "P-BB-03-7: saved filepath");
        assert_eq!(fenced["file"]["size"].as_u64(), Some(saved_len), "P-BB-03-7: file size stat");
        assert!(fenced["file"]["mtime"].as_f64().is_some(), "P-BB-03-7: file mtime stat");
        assert_eq!(fenced["dirty"].as_bool(), Some(false), "P-BB-03-7: save did not clear dirty");
        assert_eq!(save_result["bytes"].as_u64(), Some(saved_len), "P-BB-03-7: save result bytes");

        let _ = client.ok("session.shutdown", json!({})).map_err(anyhow::Error::from)?;
        assert!(daemon.wait_exit(Duration::from_secs(10)), "P-BB-03-7: daemon did not exit");
        daemon.finish().map_err(anyhow::Error::from)?;
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("P-BB-03-7: {error:#}"));
}

/// P-BB-03-7: two sessions in one runtime stay isolated, a live owner's scratch directory
/// survives another daemon's stale-scratch sweep and its shutdown, and is removed on exit.
#[test]
fn p_bb_03_7_multi_session_isolation_and_scratch_ownership() {
    let run = || -> Result<()> {
        let sb = Sandbox::new("t03-multi")?;
        let (mut daemon_a, mut client_a) = start_reset(&sb, "iso-a", None)?;
        program_edit(&mut client_a, "OnlyA", (1.0, 2.0, 3.0), "Red", 0)?;
        let snap_a = client_a
            .ok("snapshot.save", json!({"name": "only-a"}))
            .map_err(anyhow::Error::from)?;
        let snap_path = PathBuf::from(snap_a["path"].as_str().context("snapshot path")?);
        let digest_a = scene_digest(&mut client_a)?;
        let pid_a = daemon_a.pid();
        let scratch_a = sb
            .runtime_dir
            .join("scratch")
            .join(format!("iso-a-{pid_a}"));
        assert!(scratch_a.is_dir(), "P-BB-03-7: live scratch dir missing at {}", scratch_a.display());
        fs::write(scratch_a.join("owned.txt"), b"live-owner")?;

        let (mut daemon_b, mut client_b) = start_reset(&sb, "iso-b", None)?;
        program_edit(&mut client_b, "OnlyB", (0.0, 0.0, 0.0), "Blue", 0)?;
        let digest_b = scene_digest(&mut client_b)?;
        assert_ne!(digest_a, digest_b, "P-BB-03-7: sessions shared scene content");
        assert!(
            scratch_a.is_dir() && scratch_a.join("owned.txt").is_file(),
            "P-BB-03-7: live owner's scratch dir did not survive another daemon's sweep"
        );
        let scratch_b = sb
            .runtime_dir
            .join("scratch")
            .join(format!("iso-b-{}", daemon_b.pid()));
        assert!(scratch_b.is_dir() && scratch_b != scratch_a, "P-BB-03-7: second scratch dir wrong");

        let info_a = client_a.ok("session.info", json!({})).map_err(anyhow::Error::from)?;
        let info_b = client_b.ok("session.info", json!({})).map_err(anyhow::Error::from)?;
        assert_eq!(info_a["snapshots_count"].as_u64(), Some(1), "P-BB-03-7: session A snapshots: {info_a}");
        assert_eq!(info_b["snapshots_count"].as_u64(), Some(0), "P-BB-03-7: session B saw A's snapshots: {info_b}");
        let scene_a = client_a.ok("scene.inspect", json!({"detail": true})).map_err(anyhow::Error::from)?;
        let scene_b = client_b.ok("scene.inspect", json!({"detail": true})).map_err(anyhow::Error::from)?;
        let names = |value: &Value| -> Vec<String> {
            value["objects"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|row| row["name"].as_str().map(str::to_owned))
                .collect()
        };
        assert_eq!(names(&scene_a), vec!["OnlyA".to_owned()], "P-BB-03-7: session A objects");
        assert_eq!(names(&scene_b), vec!["OnlyB".to_owned()], "P-BB-03-7: session B objects");

        let _ = client_b.ok("session.shutdown", json!({})).map_err(anyhow::Error::from)?;
        assert!(daemon_b.wait_exit(Duration::from_secs(10)), "P-BB-03-7: daemon B did not exit");
        daemon_b.finish().map_err(anyhow::Error::from)?;
        assert!(scratch_a.join("owned.txt").is_file(), "P-BB-03-7: daemon B shutdown touched A's scratch");

        let pong_a = client_a.ok("session.ping", json!({})).map_err(anyhow::Error::from)?;
        assert_eq!(pong_a["session_id"], "iso-a", "P-BB-03-7: session A disturbed by B shutdown: {pong_a}");
        assert_eq!(scene_digest(&mut client_a)?, digest_a, "P-BB-03-7: session A digest changed after B shutdown");
        assert!(snap_path.is_file(), "P-BB-03-7: session A snapshot removed after B shutdown");

        let _ = client_a.ok("session.shutdown", json!({})).map_err(anyhow::Error::from)?;
        assert!(daemon_a.wait_exit(Duration::from_secs(10)), "P-BB-03-7: daemon A did not exit");
        assert!(
            wait_path_gone(&scratch_a, Duration::from_secs(5)).is_ok(),
            "P-BB-03-7: owner scratch dir survived its exit"
        );
        daemon_a.finish().map_err(anyhow::Error::from)?;
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("P-BB-03-7: {error:#}"));
}

/// P-BB-03-8: when parking is disabled (max_parked_bytes=0) an idle worker still exits cleanly
/// without a manifest, and session.shutdown loses unsaved edits while leaving saved files.
#[test]
fn p_bb_03_8_idle_exit_parking_disabled_and_shutdown() {
    let run = || -> Result<()> {
        let sb = Sandbox::new("t03-nopark")?;
        let cfg_path = sb.config_home.join("baku/config.json");
        if let Some(parent) = cfg_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&cfg_path, br#"{"max_parked_bytes":0}"#)?;
        set_private(&cfg_path, 0o600);

        let (mut daemon_np, mut client_np) = start_reset(&sb, "nopark", Some(1))?;
        program_edit(&mut client_np, "NoParkBox", (1.0, 1.0, 1.0), "Red", 0)?;
        drop(client_np);
        assert!(
            daemon_np.wait_exit(Duration::from_secs(20)),
            "P-BB-03-8: refused-park daemon did not exit; log:\n{}",
            daemon_np.log_text()
        );
        assert!(
            !manifest_path(&sb, "nopark").exists(),
            "P-BB-03-8: parking-disabled exit wrote a manifest"
        );
        daemon_np.finish().map_err(anyhow::Error::from)?;

        let session = "bye";
        let (mut daemon, mut client) = start_reset(&sb, session, None)?;
        program_edit(&mut client, "SavedBox", (0.5, 0.5, 0.5), "Red", 0)?;
        let snapshot = client
            .ok("snapshot.save", json!({"name": "keep"}))
            .map_err(anyhow::Error::from)?;
        let snapshot_path = PathBuf::from(snapshot["path"].as_str().context("snapshot path")?);
        let saved_file = sb.path("shutdown-saved.blend");
        let saved_s = saved_file.to_string_lossy().into_owned();
        client
            .ok("session.save", json!({"path": saved_s}))
            .map_err(anyhow::Error::from)?;
        let saved_bytes = fs::read(&saved_file)?;
        let saved_digest = scene_digest(&mut client)?;
        program_edit(&mut client, "UnsavedBox", (1.5, 0.0, 0.0), "Blue", 0)?;
        let unsaved_digest = scene_digest(&mut client)?;
        assert_ne!(unsaved_digest, saved_digest, "P-BB-03-8: unsaved edit did not change digest");

        let bye = client
            .ok("session.shutdown", json!({}))
            .map_err(anyhow::Error::from)?;
        assert_eq!(bye["bye"], true, "P-BB-03-8: shutdown reply: {bye}");
        assert_eq!(bye["session_id"], session, "P-BB-03-8: shutdown session: {bye}");
        assert_eq!(bye["pid"].as_u64(), Some(u64::from(daemon.pid())), "P-BB-03-8: shutdown pid: {bye}");
        drop(client);
        assert!(daemon.wait_exit(Duration::from_secs(10)), "P-BB-03-8: shutdown did not exit");
        assert!(!snapshot_path.exists(), "P-BB-03-8: shutdown left snapshot file");
        assert_eq!(fs::read(&saved_file)?, saved_bytes, "P-BB-03-8: shutdown modified saved file");
        daemon.finish().map_err(anyhow::Error::from)?;

        let mut fresh = start_daemon(&sb, session, None, false)?;
        let mut fresh_client = fresh.client().map_err(anyhow::Error::from)?;
        let info = fresh_client.ok("session.info", json!({"digest": true})).map_err(anyhow::Error::from)?;
        assert_eq!(info["dirty"].as_bool(), Some(false), "P-BB-03-8: fresh session dirty: {info}");
        assert_eq!(info["filepath"].as_str(), Some(""), "P-BB-03-8: fresh session filepath: {info}");
        assert_eq!(info["snapshots_count"].as_u64(), Some(0), "P-BB-03-8: fresh session snapshots: {info}");
        assert_ne!(info["digest"]["scene"], json!(saved_digest), "P-BB-03-8: shutdown/save leaked a checkpoint restore");
        assert_ne!(info["digest"]["scene"], json!(unsaved_digest), "P-BB-03-8: fresh session restored unsaved edits");
        let _ = fresh_client.ok("session.shutdown", json!({})).map_err(anyhow::Error::from)?;
        assert!(fresh.wait_exit(Duration::from_secs(10)), "P-BB-03-8: fresh daemon did not exit");
        fresh.finish().map_err(anyhow::Error::from)?;
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("P-BB-03-8: {error:#}"));
}

/// P-BB-03-8: a live scratch output that cannot be relocated refuses the park, yet the idle
/// worker still exits cleanly with no manifest and releases its scratch directory.
#[test]
fn p_bb_03_8_refused_park_live_scratch_output() {
    let run = || -> Result<()> {
        let sb = Sandbox::new("t03-scratchout")?;
        let session = "scratchout";
        let (mut daemon, mut client) = start_reset(&sb, session, Some(1))?;
        program_edit(&mut client, "OutBox", (0.0, 0.0, 0.5), "Red", 0)?;
        let scratch = sb
            .runtime_dir
            .join("scratch")
            .join(format!("{session}-{}", daemon.pid()));
        assert!(scratch.is_dir(), "P-BB-03-8: scratch dir missing at {}", scratch.display());
        fs::write(scratch.join("render-out.png"), b"live output")?;
        drop(client);
        assert!(
            daemon.wait_exit(Duration::from_secs(20)),
            "P-BB-03-8: refused-park daemon did not exit; log:\n{}",
            daemon.log_text()
        );
        assert!(
            !manifest_path(&sb, session).exists(),
            "P-BB-03-8: live scratch output was parked anyway"
        );
        assert!(
            wait_path_gone(&scratch, Duration::from_secs(5)).is_ok(),
            "P-BB-03-8: refused park left its owned scratch dir"
        );
        daemon.finish().map_err(anyhow::Error::from)?;
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("P-BB-03-8: {error:#}"));
}

/// P-BB-03-9 (GPU-required): a GPU-capable checkpoint preserves the exact scene digest and
/// deterministic workbench render across park and a CPU-capable wake.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_03_9_park_wake_preserves_render_digest() {
    require_gpu("P-BB-03-9");
    let run = || -> Result<()> {
        let sb = Sandbox::new_gpu("t03-gpu9")?;
        let session = "gpu9";
        let opts = DaemonOpts::direct(session)
            .gpu(true)
            .idle_shutdown(1)
            .park_on_idle(true);
        let mut daemon1 = Daemon::start_in(&sb, opts).map_err(anyhow::Error::from)?;
        let mut client1 = daemon1.client().map_err(anyhow::Error::from)?;
        client1
            .ok(
                "session.reset",
                json!({"width": 64, "height": 48, "samples": 2, "fps": 24}),
            )
            .map_err(anyhow::Error::from)?;
        program_edit(&mut client1, "GpuBox", (0.5, -0.5, 1.0), "Red", 0)?;
        let digest = scene_digest(&mut client1)?;
        let pre = sb.path("gpu-pre.png");
        let pre_s = pre.to_string_lossy().into_owned();
        let render_params = json!({
            "preset": "workbench",
            "width": 32,
            "height": 24,
            "attach": "none",
            "path": pre_s,
            "view": {"location": [3.0, -3.0, 2.5], "target": [0.5, -0.5, 1.0]},
        });
        client1
            .ok("render.frame", render_params.clone())
            .map_err(anyhow::Error::from)?;
        let pre_stats = read_image(&pre)?;
        assert_eq!((pre_stats.width, pre_stats.height), (32, 24), "P-BB-03-9: pre render size");
        assert!(pre_stats.non_black_frac > 0.0, "P-BB-03-9: pre render blank");
        drop(client1);
        let parked = park_daemon(&sb, session, &mut daemon1)?;
        assert_eq!(parked.state["gpu_capable"], true, "P-BB-03-9: GPU checkpoint not marked gpu_capable");

        let mut daemon2 = start_daemon(&sb, session, None, false)?;
        let mut client2 = daemon2.client().map_err(anyhow::Error::from)?;
        let info = client2.ok("session.info", json!({"digest": true})).map_err(anyhow::Error::from)?;
        assert_eq!(info["digest"]["scene"], json!(digest), "P-BB-03-9: digest changed across GPU park/wake");
        let post = sb.path("gpu-post.png");
        let post_s = post.to_string_lossy().into_owned();
        let mut post_params = render_params;
        post_params["path"] = json!(post_s);
        client2
            .ok("render.frame", post_params)
            .map_err(anyhow::Error::from)?;
        let post_stats = read_image(&post)?;
        let diff = image_diff(&pre_stats, &post_stats)?;
        assert!(
            diff.mae < 2.0 && post_stats.mean_luma > 1.0,
            "P-BB-03-9: resumed render differs: mae={} luma={}",
            diff.mae,
            post_stats.mean_luma
        );
        let _ = client2.ok("session.shutdown", json!({})).map_err(anyhow::Error::from)?;
        assert!(daemon2.wait_exit(Duration::from_secs(10)), "P-BB-03-9: daemon2 did not exit");
        daemon2.finish().map_err(anyhow::Error::from)?;
        Ok(())
    };
    run().unwrap_or_else(|error| panic!("P-BB-03-9: {error:#}"));
}
