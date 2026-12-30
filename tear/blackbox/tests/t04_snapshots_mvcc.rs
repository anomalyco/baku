//! T04 — Snapshots, undo/redo, datablock diffs, session lifecycle and MVCC consistency.
//!
//! Every test drives the real `ba` CLI / v6 RPC / BKU1 socket / Blood program surface of an
//! isolated sandbox. No internal Baku crate is imported; independent oracles (exact save
//! schema, sorted/partitioned diff lists, safe-filename mapping, .blend header inspection,
//! analytic transform deltas, PNG decoding, blake3 mesh hashes) decide correctness.
#![cfg(unix)]

use ba_tear_bb::oracles::{image_diff, read_blend, read_image};
use ba_tear_bb::{
    Bku1Client, Bku1Reader, Bku1Writer, Client, Daemon, DaemonOpts, ErrorCode, Sandbox,
    bb_property, wait_path_gone,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tear_pbt::prelude::*;

const BLOOD_BASE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a = s.box("A", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?
    let b = s.box("B", 1.0, 1.0, 1.0)?.at(2.0, 0.0, 0.5)?
    let m = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = a.mat(m)?
    let _ = b.mat(m)?
}
"#;

const BLOOD_BUILD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 0.0)
    let r = baku.arg_f32("r", 0.5)
    let a = s.box("A", 1.0, 1.0, 1.0)?.at(x, 0.0, 0.5)?
    let b = s.sphere("B", 0.5, 16u32)?.at(2.0, 0.0, 0.5)?
    let m = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.0, r))?
    let _ = a.mat(m)?
    let _ = b.mat(m)?
}
"#;

const BLOOD_EDIT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let op = baku.arg_str("op", "none")
    let name = baku.arg_str("name", "A")
    let target = baku.arg_str("target", "A")
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let r = baku.arg_f32("r", 0.5)
    if op == "move" {
        let o = s.object(name)?
        let _ = o.at(x, y, 0.5)?
    } else if op == "add" {
        let _ = s.box(name, 1.0, 1.0, 1.0)?.at(x, 0.0, 0.5)?
    } else if op == "delete" {
        let o = s.object(name)?
        o.delete()?
    } else if op == "hide" {
        let o = s.object(name)?
        let _ = o.set_hidden(true)?
    } else if op == "parent" {
        let o = s.object(name)?
        let t = s.object(target)?
        let _ = o.parent(t)?
    } else if op == "mat_rough" {
        let m = s.find_material(name)?
        let _ = m.update(baku.pbr(0.8, 0.1, 0.1, 0.0, r))?
    } else if op == "mat_add" {
        let _ = s.material(name, baku.pbr(0.2, 0.7, 0.3, 0.0, r))?
    } else if op == "remesh" {
        let o = s.object(name)?
        let _ = o.update_mesh([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0], [], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    }
}
"#;

const BLOOD_FAIL: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Temp", 1.0, 1.0, 1.0)?.at(1.0, 1.0, 1.0)?
    let _ = s.object("NoSuchObject")?
}
"#;

const BLOOD_LIVE_MAT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Live")
    let r = baku.arg_f32("r", 0.5)
    let _ = s.material(name, baku.pbr(0.1, 0.2, 0.3, 0.0, r))?
}
"#;

const BLOOD_CONCURRENT_A: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Alpha1", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?
    let _ = s.sphere("Alpha2", 0.5, 12u32)?.at(2.0, 0.0, 0.5)?
}
"#;

const BLOOD_CONCURRENT_B: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Beta1", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?
    let _ = s.sphere("Beta2", 0.5, 12u32)?.at(2.0, 0.0, 0.5)?
}
"#;

const BLOOD_NOP: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.scene_info()?
}
"#;

const BLOOD_GPU: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a = s.box("A", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?
    let b = s.box("B", 1.0, 1.0, 1.0)?.at(2.0, 0.0, 0.5)?
    let m = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = a.mat(m)?
    let _ = b.mat(m)?
    s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5) })?
}
"#;

const DATABLOCK_KINDS: [&str; 10] = [
    "scenes",
    "lights",
    "cameras",
    "meshes",
    "actions",
    "worlds",
    "collections",
    "armatures",
    "node_trees",
    "other",
];

// ---------------------------------------------------------------------------
// Independent oracles & helpers
// ---------------------------------------------------------------------------

fn safe_filename_oracle(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut last_was_sep = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            out.push(ch);
            last_was_sep = false;
        } else if !last_was_sep {
            out.push('_');
            last_was_sep = true;
        }
    }
    let trimmed = out.trim_matches(|c| c == '.' || c == '_');
    if trimmed.is_empty() {
        "snap".to_string()
    } else {
        trimmed.to_string()
    }
}

fn assert_rfc3339_utc(prop: &str, text: &str) {
    let b = text.as_bytes();
    assert_eq!(b.len(), 20, "{prop}: timestamp is not RFC3339 UTC: {text}");
    for (i, &c) in b.iter().enumerate() {
        match i {
            4 | 7 => assert_eq!(c, b'-', "{prop}: timestamp format: {text}"),
            10 => assert_eq!(c, b'T', "{prop}: timestamp format: {text}"),
            13 | 16 => assert_eq!(c, b':', "{prop}: timestamp format: {text}"),
            19 => assert_eq!(c, b'Z', "{prop}: timestamp must be UTC: {text}"),
            _ => assert!(c.is_ascii_digit(), "{prop}: timestamp digit: {text}"),
        }
    }
}

fn string_list(prop: &str, v: &Value) -> Vec<String> {
    let arr = v
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: expected an array, got {v}"));
    arr.iter()
        .map(|item| {
            item.as_str()
                .unwrap_or_else(|| panic!("{prop}: expected a string in {v}"))
                .to_string()
        })
        .collect()
}

fn sorted_unique(list: &[String]) -> bool {
    list.windows(2).all(|w| w[0] < w[1])
}

fn assert_diff_schema(prop: &str, diff: &Value) {
    assert!(diff.is_object(), "{prop}: snapshot.diff result is not an object: {diff}");
    assert!(
        diff["snapshot"].as_str().is_some_and(|s| !s.is_empty()),
        "{prop}: snapshot.diff has no snapshot name: {diff}"
    );
    let mut totals = [0u64; 3];
    for kind in ["objects", "materials"] {
        for (index, list_name) in ["added", "removed", "changed"].iter().copied().enumerate() {
            let list = string_list(prop, &diff[kind][list_name]);
            assert!(
                sorted_unique(&list),
                "{prop}: {kind}.{list_name} must be sorted and duplicate-free: {list:?}"
            );
            totals[index] += list.len() as u64;
        }
    }
    let dbs = diff["datablocks"]
        .as_object()
        .unwrap_or_else(|| panic!("{prop}: datablocks is not an object: {diff}"));
    for kind in DATABLOCK_KINDS {
        let block = dbs
            .get(kind)
            .unwrap_or_else(|| panic!("{prop}: datablocks missing category {kind}"));
        for (index, list_name) in ["added", "removed", "changed"].iter().copied().enumerate() {
            let count = block[list_name]
                .as_u64()
                .unwrap_or_else(|| panic!("{prop}: {kind}.{list_name} is not a count: {block}"));
            let names_key = format!("{list_name}_names");
            match block.get(&names_key) {
                Some(names) => {
                    let list = string_list(prop, names);
                    assert_eq!(
                        list.len() as u64,
                        count,
                        "{prop}: {kind}.{names_key} length != count"
                    );
                    assert!(
                        sorted_unique(&list),
                        "{prop}: {kind}.{names_key} must be sorted and duplicate-free: {list:?}"
                    );
                }
                None => assert_eq!(
                    count, 0,
                    "{prop}: {kind}.{list_name} has count {count} but no names"
                ),
            }
            totals[index] += count;
        }
    }
    let summary = &diff["summary"];
    assert_eq!(summary["added"].as_u64(), Some(totals[0]), "{prop}: summary.added");
    assert_eq!(
        summary["removed"].as_u64(),
        Some(totals[1]),
        "{prop}: summary.removed"
    );
    assert_eq!(
        summary["changed"].as_u64(),
        Some(totals[2]),
        "{prop}: summary.changed"
    );
    let unchanged = diff["unchanged"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: unchanged is not a count: {diff}"));
    assert_eq!(
        summary["unchanged"].as_u64(),
        Some(unchanged),
        "{prop}: summary.unchanged must equal unchanged"
    );
}

fn assert_diff_empty(prop: &str, diff: &Value) {
    assert_diff_schema(prop, diff);
    assert_eq!(diff["summary"]["added"], json!(0), "{prop}: diff must be empty: {diff}");
    assert_eq!(diff["summary"]["removed"], json!(0), "{prop}: diff must be empty: {diff}");
    assert_eq!(diff["summary"]["changed"], json!(0), "{prop}: diff must be empty: {diff}");
    assert!(
        diff["unchanged"].as_u64().is_some_and(|n| n > 0),
        "{prop}: unchanged count must be positive: {diff}"
    );
    for kind in ["objects", "materials"] {
        for list_name in ["added", "removed", "changed"] {
            assert!(
                string_list(prop, &diff[kind][list_name]).is_empty(),
                "{prop}: {kind}.{list_name} must be empty: {diff}"
            );
        }
    }
    for kind in DATABLOCK_KINDS {
        for list_name in ["added", "removed", "changed"] {
            assert_eq!(
                diff["datablocks"][kind][list_name],
                json!(0),
                "{prop}: {kind}.{list_name} must be zero in an empty diff"
            );
        }
    }
}

fn verify_blend_blob(prop: &str, path: &Path, expected_bytes: u64) {
    let meta = fs::metadata(path).unwrap_or_else(|e| panic!("{prop}: blob metadata: {e}"));
    assert_eq!(
        meta.len(),
        expected_bytes,
        "{prop}: snapshot bytes field must match the blob length"
    );
    let raw = fs::read(path).unwrap_or_else(|e| panic!("{prop}: read blob: {e}"));
    assert!(raw.starts_with(b"BLENDER"), "{prop}: blob must be a .blend stream");
    assert!(
        raw.len() >= 17,
        "{prop}: blob must carry the 17-byte Blender 5.0+ header"
    );
    assert_eq!(
        &raw[7..13],
        b"17-01v",
        "{prop}: blob must use the Blender 5.0+ 17-byte header (64-bit pointers, little-endian)"
    );
    let version: u16 = std::str::from_utf8(&raw[13..17])
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(0);
    assert!(version >= 500, "{prop}: blob header version must be Blender 5.0+: {version}");
    let info = read_blend(path).unwrap_or_else(|e| panic!("{prop}: parse blob: {e:#}"));
    assert_eq!(info.pointer_size, 8, "{prop}: parsed pointer size");
    assert!(info.has_dna1, "{prop}: blob must carry DNA1");
    assert!(info.has_endb, "{prop}: blob must carry ENDB");
}

fn write_file_atomically(path: &Path, bytes: &[u8]) {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes).unwrap_or_else(|e| panic!("write {}: {e}", tmp.display()));
    fs::rename(&tmp, path).unwrap_or_else(|e| panic!("replace {}: {e}", path.display()));
}

fn blend_files_in(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read scratch dir {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            (name.ends_with(".blend") && entry.path().is_file()).then_some(name)
        })
        .collect();
    out.sort();
    out
}

fn approx(prop: &str, label: &str, actual: f64, expected: f64, eps: f64) {
    assert!(
        (actual - expected).abs() <= eps,
        "{prop}: {label}: {actual} != {expected} (eps {eps})"
    );
}

fn diff_object_names(prop: &str, v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap_or_else(|| panic!("{prop}: expected object list, got {v}"))
        .iter()
        .map(|item| {
            item["name"]
                .as_str()
                .unwrap_or_else(|| panic!("{prop}: object entry has no name: {item}"))
                .to_string()
        })
        .collect()
}

/// CLI façade over one sandbox session. Commands go through the real `ba` binary.
struct Cli<'a> {
    sb: &'a Sandbox,
    session: &'a str,
}

impl<'a> Cli<'a> {
    fn new(sb: &'a Sandbox, session: &'a str) -> Self {
        Self { sb, session }
    }

    fn ok(&self, args: &[&str], prop: &str) -> Value {
        let out = self
            .sb
            .ba_session(self.session, args)
            .unwrap_or_else(|e| panic!("{prop}: spawn ba: {e:#}"));
        out.assert_ok(prop);
        out.assert_no_legacy_error_codes(prop);
        out.result()
            .unwrap_or_else(|e| panic!("{prop}: parse stdout: {e:#}\n{}", out.summary()))
    }

    fn call(&self, cmd: &str, params: &Value, prop: &str) -> Value {
        let out = self
            .sb
            .ba_json(self.session, cmd, params)
            .unwrap_or_else(|e| panic!("{prop}: spawn ba: {e:#}"));
        out.assert_ok(prop);
        out.assert_no_legacy_error_codes(prop);
        out.result()
            .unwrap_or_else(|e| panic!("{prop}: parse stdout: {e:#}\n{}", out.summary()))
    }

    fn expect_err(
        &self,
        cmd: &str,
        params: &Value,
        prop: &str,
        exit: i32,
        code: &str,
    ) -> Value {
        let out = self
            .sb
            .ba_json(self.session, cmd, params)
            .unwrap_or_else(|e| panic!("{prop}: spawn ba: {e:#}"));
        out.assert_exit(prop, exit);
        out.assert_no_legacy_error_codes(prop);
        let env = out
            .err_json()
            .unwrap_or_else(|e| panic!("{prop}: parse stderr: {e:#}\n{}", out.summary()));
        assert_eq!(
            env["error"]["code"], json!(code),
            "{prop}: {cmd} error code mismatch: {env}"
        );
        env
    }

    fn blood(&self, code: &str, args: &[(&str, &str)], prop: &str) -> Value {
        let out = self
            .sb
            .run_blood_args(self.session, code, &[], args)
            .unwrap_or_else(|e| panic!("{prop}: spawn ba run: {e:#}"));
        out.assert_ok(prop);
        out.assert_no_legacy_error_codes(prop);
        out.result()
            .unwrap_or_else(|e| panic!("{prop}: parse run stdout: {e:#}\n{}", out.summary()))
    }

    fn blood_err(&self, code: &str, args: &[(&str, &str)], prop: &str) -> Value {
        let out = self
            .sb
            .run_blood_args(self.session, code, &[], args)
            .unwrap_or_else(|e| panic!("{prop}: spawn ba run: {e:#}"));
        out.assert_exit(prop, 1);
        let env = out
            .err_json()
            .unwrap_or_else(|e| panic!("{prop}: parse run stderr: {e:#}\n{}", out.summary()));
        assert_eq!(
            env["error"]["code"], json!("SCRIPT_ERROR"),
            "{prop}: failed Blood program must report SCRIPT_ERROR: {env}"
        );
        env
    }

    fn reset(&self, clear_snapshots: bool, prop: &str) -> Value {
        self.call(
            "session.reset",
            &json!({"clear_snapshots": clear_snapshots}),
            prop,
        )
    }

    fn digest(&self, prop: &str) -> Value {
        self.call("session.info", &json!({"digest": true}), prop)["digest"].clone()
    }
}

fn rpc_call(c: &mut Client, cmd: &str, params: Value, prop: &str) -> Value {
    let reply = c
        .call(cmd, params)
        .unwrap_or_else(|e| panic!("{prop}: {cmd} transport: {}", e.message));
    reply
        .expect_ok(prop)
        .unwrap_or_else(|e| panic!("{prop}: {cmd} failed: {}", e.message))
}

fn program_run(
    c: &mut Client,
    code: &str,
    args: &[(&str, &str)],
    prop: &str,
) -> Result<Value, ErrorCode> {
    let kv: Vec<String> = args
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    let reply = c
        .call(
            "program.run",
            json!({"code": code, "args": kv, "include_qa": false}),
        )
        .unwrap_or_else(|e| panic!("{prop}: program.run transport: {}", e.message));
    if let Some(error) = reply.error {
        Err(error.code)
    } else {
        Ok(reply.result)
    }
}

// ---------------------------------------------------------------------------
// P-BB-04-1: snapshot core roundtrip & diff zero after restore
// ---------------------------------------------------------------------------

/// P-BB-04-1: save -> zero diff -> edits detected -> restore by name and by current restore the
/// exact scene (digest equal, dirty false), and the snapshot blob is a valid 64-bit LE .blend.
#[test]
fn p_bb_04_1_snapshot_save_restore_diff_roundtrip_cli() {
    let prop = "P-BB-04-1";
    let sb = Sandbox::new("t04-roundtrip").expect("sandbox");
    let cli = Cli::new(&sb, "s1");
    let reset = cli.reset(true, prop);
    assert_eq!(reset["object_count"], json!(0), "{prop}: reset starts empty");

    cli.blood(BLOOD_BASE, &[], prop);
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["dirty"], json!(true), "{prop}: Blood edit dirties the scene");

    let digest_before = cli.digest(prop);
    let saved = cli.ok(
        &["snapshot.save", "--name", "base", "--note", "first checkpoint"],
        prop,
    );
    assert_eq!(saved["name"], json!("base"), "{prop}: saved name");
    assert_eq!(saved["parent"], Value::Null, "{prop}: first snapshot has no parent");
    assert_eq!(saved["note"], json!("first checkpoint"), "{prop}: note");
    assert_eq!(saved["object_count"], json!(2), "{prop}: two objects in snapshot");
    assert_rfc3339_utc(prop, saved["created_at"].as_str().expect("created_at"));
    let blob_path = PathBuf::from(saved["path"].as_str().expect("path"));
    let blob_bytes = saved["bytes"].as_u64().expect("bytes");
    assert!(blob_bytes > 0, "{prop}: snapshot bytes must be positive");
    assert_eq!(
        blob_path.file_name().and_then(|n| n.to_str()),
        Some("base.blend"),
        "{prop}: safe filename"
    );
    verify_blend_blob(prop, &blob_path, blob_bytes);

    // Saving a snapshot is not a scene edit.
    let after_save = cli.call("session.info", &json!({}), prop);
    assert_eq!(after_save["dirty"], json!(true), "{prop}: snapshot.save must not clear dirty");
    assert_eq!(after_save["current_snapshot"], json!("base"), "{prop}: current snapshot");
    assert_eq!(after_save["snapshots_count"], json!(1), "{prop}: snapshot count");
    assert_eq!(cli.digest(prop), digest_before, "{prop}: snapshot.save must not change the scene");

    let clean = cli.call("snapshot.diff", &json!({}), prop);
    assert_eq!(clean["snapshot"], json!("base"), "{prop}: diff defaults to current");
    assert_diff_empty(prop, &clean);

    // Three edits: move, add, material value.
    cli.blood(BLOOD_EDIT, &[("op", "move"), ("name", "A"), ("x", "1.5")], prop);
    cli.blood(BLOOD_EDIT, &[("op", "add"), ("name", "C"), ("x", "4.0")], prop);
    cli.blood(BLOOD_EDIT, &[("op", "mat_rough"), ("name", "Red"), ("r", "0.9")], prop);
    let diff = cli.call("snapshot.diff", &json!({"name": "base"}), prop);
    assert_diff_schema(prop, &diff);
    assert_eq!(
        string_list(prop, &diff["objects"]["changed"]),
        vec!["A"],
        "{prop}: moved object appears in objects.changed"
    );
    assert_eq!(
        string_list(prop, &diff["objects"]["added"]),
        vec!["C"],
        "{prop}: added object appears in objects.added"
    );
    assert!(
        string_list(prop, &diff["objects"]["removed"]).is_empty(),
        "{prop}: no removed objects"
    );
    assert_eq!(
        string_list(prop, &diff["materials"]["changed"]),
        vec!["Red"],
        "{prop}: material value change appears in materials.changed"
    );
    assert_eq!(
        diff["datablocks"]["meshes"]["added"],
        json!(1),
        "{prop}: added box brings one mesh datablock"
    );
    assert_eq!(
        string_list(prop, &diff["datablocks"]["meshes"]["added_names"]),
        vec!["C"],
        "{prop}: mesh datablock name"
    );

    let restored = cli.call("snapshot.restore", &json!({"name": "base"}), prop);
    assert_eq!(restored["name"], json!("base"), "{prop}: restored target");
    assert_eq!(restored["object_count"], json!(2), "{prop}: restored object count");
    let after_restore = cli.call("session.info", &json!({}), prop);
    assert_eq!(after_restore["dirty"], json!(false), "{prop}: restore clears dirty");
    assert_eq!(after_restore["current_snapshot"], json!("base"), "{prop}: current after restore");
    assert_eq!(cli.digest(prop), digest_before, "{prop}: restored digest must match saved scene");
    assert_diff_empty(prop, &cli.call("snapshot.diff", &json!({}), prop));

    // Edit again, then restore the current snapshot with no params.
    cli.blood(BLOOD_EDIT, &[("op", "move"), ("name", "A"), ("x", "2.0")], prop);
    let dirty_diff = cli.call("snapshot.diff", &json!({}), prop);
    assert_eq!(
        string_list(prop, &dirty_diff["objects"]["changed"]),
        vec!["A"],
        "{prop}: edit after restore detected"
    );
    let current_restore = cli.call("snapshot.restore", &json!({}), prop);
    assert_eq!(current_restore["name"], json!("base"), "{prop}: current restore target");
    assert_eq!(current_restore["object_count"], json!(2), "{prop}: current restore count");
    assert_eq!(cli.digest(prop), digest_before, "{prop}: current restore digest");
    assert_diff_empty(prop, &cli.call("snapshot.diff", &json!({}), prop));
    verify_blend_blob(prop, &blob_path, blob_bytes);
}

// ---------------------------------------------------------------------------
// P-BB-04-2: naming, auto counter, parent/order, validation
// ---------------------------------------------------------------------------

/// P-BB-04-2 / P-BB-04-9: auto naming skips existing names and never spends a counter on a
/// failed save; re-saving keeps parent and order position; branching history walks parents then
/// creation order; every invalid/unknown snapshot request returns its documented code without
/// touching state; session.info rows mirror snapshots in creation order with RFC3339 UTC times.
#[test]
fn p_bb_04_2_naming_auto_counter_history_and_validation() {
    let prop = "P-BB-04-2";
    let sb = Sandbox::new("t04-naming").expect("sandbox");
    let cli = Cli::new(&sb, "s2");
    cli.reset(true, prop);
    cli.blood(BLOOD_BASE, &[], prop);

    // Blank and non-string names.
    let blank = cli.expect_err(
        "snapshot.save",
        &json!({"name": "   "}),
        prop,
        2,
        "VALIDATION_ERROR",
    );
    assert!(
        blank["error"]["fix_hint"].as_str().is_some_and(|h| !h.is_empty()),
        "{prop}: validation error needs a fix_hint: {blank}"
    );
    cli.expect_err(
        "snapshot.save",
        &json!({"name": 7}),
        prop,
        2,
        "VALIDATION_ERROR",
    );

    let first = cli.call(
        "snapshot.save",
        &json!({"name": "base pass/1", "note": "blockout"}),
        prop,
    );
    assert_eq!(first["name"], json!("base pass/1"), "{prop}: name preserved verbatim");
    assert_eq!(first["parent"], Value::Null, "{prop}: first parent");
    assert_eq!(first["note"], json!("blockout"), "{prop}: note stored");
    assert_eq!(first["object_count"], json!(2), "{prop}: object count");
    let first_path = PathBuf::from(first["path"].as_str().expect("path"));
    assert_eq!(
        first_path.file_name().and_then(|n| n.to_str()),
        Some("base_pass_1.blend"),
        "{prop}: safe filename mapping"
    );
    verify_blend_blob(prop, &first_path, first["bytes"].as_u64().expect("bytes"));

    // A different name mapping to the same file is refused with details.
    let clash = cli.expect_err(
        "snapshot.save",
        &json!({"name": "base pass?1"}),
        prop,
        2,
        "VALIDATION_ERROR",
    );
    assert_eq!(
        clash["error"]["details"]["conflict"],
        json!("base pass/1"),
        "{prop}: collision names the existing snapshot"
    );
    assert_eq!(
        clash["error"]["details"]["name"],
        json!("base pass?1"),
        "{prop}: collision names the refused snapshot"
    );

    // Auto names: snap-0001, snap-0002...
    let auto1 = cli.call("snapshot.save", &json!({}), prop);
    assert_eq!(auto1["name"], json!("snap-0001"), "{prop}: first auto name");
    assert_eq!(auto1["parent"], json!("base pass/1"), "{prop}: auto parent is previous current");
    assert_eq!(auto1["note"], Value::Null, "{prop}: omitted note is null");
    let auto2 = cli.call("snapshot.save", &json!({}), prop);
    assert_eq!(auto2["name"], json!("snap-0002"), "{prop}: second auto name");
    assert_eq!(auto2["parent"], json!("snap-0001"), "{prop}: chained parent");

    // Explicit save then auto must skip the taken name.
    let explicit3 = cli.call("snapshot.save", &json!({"name": "snap-0003"}), prop);
    assert_eq!(explicit3["parent"], json!("snap-0002"), "{prop}: explicit parent");
    let auto4 = cli.call("snapshot.save", &json!({}), prop);
    assert_eq!(auto4["name"], json!("snap-0004"), "{prop}: auto skips existing snap-0003");
    assert_eq!(auto4["parent"], json!("snap-0003"), "{prop}: auto4 parent");

    // Failed saves must not consume the counter.
    cli.expect_err(
        "snapshot.save",
        &json!({"name": "base pass?1"}),
        prop,
        2,
        "VALIDATION_ERROR",
    );
    let auto5 = cli.call("snapshot.save", &json!({}), prop);
    assert_eq!(auto5["name"], json!("snap-0005"), "{prop}: failed save must not spend a name");

    // Re-saving an existing name keeps parent and order, updates note and current.
    let resaved = cli.call(
        "snapshot.save",
        &json!({"name": "snap-0001", "note": "again"}),
        prop,
    );
    assert_eq!(resaved["name"], json!("snap-0001"), "{prop}: re-save name");
    assert_eq!(resaved["parent"], json!("base pass/1"), "{prop}: re-save keeps parent");
    assert_eq!(resaved["note"], json!("again"), "{prop}: re-save note");

    let info = cli.call("session.info", &json!({}), prop);
    let order: Vec<String> = info["snapshots"]
        .as_array()
        .expect("rows")
        .iter()
        .map(|row| row["name"].as_str().expect("name").to_string())
        .collect();
    assert_eq!(
        order,
        vec![
            "base pass/1",
            "snap-0001",
            "snap-0002",
            "snap-0003",
            "snap-0004",
            "snap-0005"
        ],
        "{prop}: session.info rows keep creation order after re-save"
    );
    assert_eq!(info["current_snapshot"], json!("snap-0001"), "{prop}: re-save becomes current");
    assert_eq!(info["snapshots_count"], json!(6), "{prop}: snapshots_count");
    let rows = info["snapshots"].as_array().expect("rows");
    for (i, row) in rows.iter().enumerate() {
        let name = order[i].as_str();
        assert_eq!(row["name"], json!(name), "{prop}: row name");
        assert_rfc3339_utc(prop, row["created_at"].as_str().expect("created_at"));
        assert!(row["bytes"].as_u64().is_some_and(|b| b > 0), "{prop}: row bytes");
        assert_eq!(row["object_count"], json!(2), "{prop}: row object_count");
        assert_eq!(row["current"], json!(name == "snap-0001"), "{prop}: only current is true");
        if i > 0 {
            let prev = rows[i - 1]["created_at"].as_str().expect("prev created_at");
            let cur = row["created_at"].as_str().expect("cur created_at");
            assert!(prev <= cur, "{prop}: timestamps must not go backwards");
        }
    }
    assert_eq!(rows[0]["note"], json!("blockout"), "{prop}: base note");
    assert_eq!(rows[1]["note"], json!("again"), "{prop}: re-saved note");
    assert_eq!(rows[2]["note"], Value::Null, "{prop}: auto note is null");

    // Branching history: branch-a under snap-0001, branch-b under snap-0002.
    cli.blood(BLOOD_EDIT, &[("op", "move"), ("name", "A"), ("x", "3.0")], prop);
    let branch_a = cli.call("snapshot.save", &json!({"name": "branch-a"}), prop);
    assert_eq!(branch_a["parent"], json!("snap-0001"), "{prop}: branch-a parent");
    cli.call("snapshot.restore", &json!({"name": "snap-0002"}), prop);
    let branch_b = cli.call("snapshot.save", &json!({"name": "branch-b"}), prop);
    assert_eq!(branch_b["parent"], json!("snap-0002"), "{prop}: branch-b parent");

    // Steps follow the parent chain, then creation order.
    assert_eq!(
        cli.call("snapshot.restore", &json!({"steps": -1}), prop)["name"],
        json!("snap-0002"),
        "{prop}: steps -1 from branch-b"
    );
    assert_eq!(
        cli.call("snapshot.restore", &json!({"steps": -1}), prop)["name"],
        json!("snap-0001"),
        "{prop}: steps -1 from snap-0002"
    );
    assert_eq!(
        cli.call("snapshot.restore", &json!({"steps": -1}), prop)["name"],
        json!("base pass/1"),
        "{prop}: steps -1 from snap-0001"
    );
    let past = cli.expect_err("snapshot.restore", &json!({"steps": -1}), prop, 3, "NOT_FOUND");
    assert_eq!(
        past["error"]["details"]["current_snapshot"],
        json!("base pass/1"),
        "{prop}: past-root details name the current snapshot"
    );
    assert_eq!(past["error"]["details"]["steps"], json!(1), "{prop}: past-root steps");
    cli.expect_err("snapshot.restore", &json!({"steps": -100}), prop, 3, "NOT_FOUND");

    // Unknown names carry the available list.
    let unknown = cli.expect_err(
        "snapshot.restore",
        &json!({"name": "nope"}),
        prop,
        3,
        "NOT_FOUND",
    );
    assert_eq!(unknown["error"]["details"]["name"], json!("nope"), "{prop}: unknown name");
    let available = unknown["error"]["details"]["available"]
        .as_array()
        .expect("available list");
    assert!(
        available.iter().any(|v| v == "branch-b"),
        "{prop}: available list must include existing snapshots: {available:?}"
    );
    let diff_unknown = cli.expect_err(
        "snapshot.diff",
        &json!({"name": "nope"}),
        prop,
        3,
        "NOT_FOUND",
    );
    assert_eq!(
        diff_unknown["error"]["details"]["name"],
        json!("nope"),
        "{prop}: diff unknown name"
    );

    // Invalid argument combinations and ranges are validation errors leaving state untouched.
    for params in [
        json!({"name": "snap-0001", "steps": -1}),
        json!({"steps": 0}),
        json!({"steps": 3}),
        json!({"steps": -101}),
        json!({"steps": "nope"}),
        json!({"name": 7}),
    ] {
        cli.expect_err("snapshot.restore", &params, prop, 2, "VALIDATION_ERROR");
    }
    cli.expect_err("snapshot.diff", &json!({"name": 7}), prop, 2, "VALIDATION_ERROR");
    let after_bad = cli.call("session.info", &json!({}), prop);
    assert_eq!(
        after_bad["current_snapshot"],
        json!("base pass/1"),
        "{prop}: refused requests must not move current"
    );

    // An empty session reports INVALID_STATE / NOT_FOUND as documented.
    let empty = Cli::new(&sb, "empty2");
    empty.reset(true, prop);
    let none_diff = empty.expect_err("snapshot.diff", &json!({}), prop, 5, "INVALID_STATE");
    assert_eq!(
        none_diff["error"]["details"]["current_snapshot"],
        Value::Null,
        "{prop}: no current snapshot detail"
    );
    assert_eq!(
        none_diff["error"]["details"]["snapshots"],
        json!([]),
        "{prop}: no snapshots detail"
    );
    let none_restore = empty.expect_err("snapshot.restore", &json!({}), prop, 5, "INVALID_STATE");
    assert_eq!(
        none_restore["error"]["details"]["snapshots"],
        json!([]),
        "{prop}: restore empty details"
    );
    empty.expect_err("snapshot.restore", &json!({"steps": -1}), prop, 3, "NOT_FOUND");
    let none_named = empty.expect_err(
        "snapshot.diff",
        &json!({"name": "ghost"}),
        prop,
        3,
        "NOT_FOUND",
    );
    assert_eq!(
        none_named["error"]["details"]["available"],
        json!([]),
        "{prop}: empty available list"
    );
}

/// P-BB-04-2: PBT over arbitrary names — independent safe-filename oracle, trimming, and
/// refusal of a second distinct name mapping to the same snapshot file.
#[test]
fn p_bb_04_2_safe_filename_and_collision_oracle() {
    let prop = "P-BB-04-2";
    let sb = Sandbox::new("t04-pbt-names").expect("sandbox");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::direct("pbt04")).expect("daemon");
    let chars = gens::constant_from(vec!['a', 'b', '7', ' ', '.', '_', '-', '/', '?', 'é', '\\']);
    bb_property(prop, 16, gens::string_of(chars, 1..=8), |_cx, name| {
        let mut c = daemon
            .client()
            .unwrap_or_else(|e| panic!("{prop}: connect: {}", e.message));
        rpc_call(&mut c, "session.reset", json!({"clear_snapshots": true}), prop);
        let trimmed = name.trim();
        if trimmed.is_empty() {
            let reply = c
                .call("snapshot.save", json!({"name": name}))
                .unwrap_or_else(|e| panic!("{prop}: transport: {}", e.message));
            reply
                .expect_err(prop, ErrorCode::ValidationError)
                .unwrap_or_else(|e| panic!("{prop}: blank name must be refused: {}", e.message));
            let info = rpc_call(&mut c, "session.info", json!({}), prop);
            assert_eq!(info["snapshots_count"], json!(0), "{prop}: refused save must add nothing");
            assert_eq!(info["current_snapshot"], Value::Null, "{prop}: no current");
            return;
        }

        let saved = rpc_call(&mut c, "snapshot.save", json!({"name": name}), prop);
        assert_eq!(saved["name"], json!(trimmed), "{prop}: saved name is trimmed");
        let expected_file = format!("{}.blend", safe_filename_oracle(trimmed));
        let path = PathBuf::from(saved["path"].as_str().expect("path"));
        assert_eq!(
            path.file_name().and_then(|n| n.to_str()),
            Some(expected_file.as_str()),
            "{prop}: safe filename oracle mismatch for {name:?}"
        );
        assert!(path.is_file(), "{prop}: snapshot blob must exist");
        let bytes = saved["bytes"].as_u64().expect("bytes");
        assert!(bytes > 0, "{prop}: bytes");
        verify_blend_blob(prop, &path, bytes);

        // A distinct name that maps to the same file must be refused with details.
        let clash_name = format!("{trimmed}_");
        let reply = c
            .call("snapshot.save", json!({"name": clash_name}))
            .unwrap_or_else(|e| panic!("{prop}: transport: {}", e.message));
        let err = reply
            .expect_err(prop, ErrorCode::ValidationError)
            .unwrap_or_else(|e| {
                panic!("{prop}: collision name {clash_name:?} was not refused: {}", e.message)
            });
        let details = err.details.expect("collision details");
        assert_eq!(details["conflict"], json!(trimmed), "{prop}: collision conflict");
        assert_eq!(details["name"], json!(clash_name), "{prop}: collision name");
        let info = rpc_call(&mut c, "session.info", json!({}), prop);
        assert_eq!(info["snapshots_count"], json!(1), "{prop}: refused collision keeps 1 snapshot");
        assert_eq!(info["current_snapshot"], json!(trimmed), "{prop}: current unchanged");
        assert!(path.is_file(), "{prop}: original blob still present");
    })
    .check();
    daemon.finish().expect("finish daemon");
}

// ---------------------------------------------------------------------------
// P-BB-04-3: diff property suite via single generated edits
// ---------------------------------------------------------------------------

/// P-BB-04-3 / P-BB-04-1: each generated edit (transform, add, delete, material value, new
/// material, parent, hide, mesh topology) is reported in exactly the right object/material
/// lists; a delete/remesh/move round-trips through snapshot.restore to the saved digest and an
/// empty diff; diff lists stay sorted, duplicate-free and consistent with the summary.
#[test]
fn p_bb_04_3_single_edit_diff_and_restore_roundtrip() {
    let prop = "P-BB-04-3";
    let sb = Sandbox::new("t04-pbt-edit").expect("sandbox");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::direct("pbt03")).expect("daemon");
    let generator = gens::tuple((
        gens::u32_range(0..=7),
        gens::i32_range(-4..=4),
        gens::u32_range(1..=4),
    ));
    bb_property(prop, 8, generator, |_cx, (kind, raw_x, r)| {
        let mut c = daemon
            .client()
            .unwrap_or_else(|e| panic!("{prop}: connect: {}", e.message));
        rpc_call(&mut c, "session.reset", json!({"clear_snapshots": true}), prop);
        program_run(&mut c, BLOOD_BASE, &[], prop)
            .unwrap_or_else(|e| panic!("{prop}: base program failed: {e}"));
        rpc_call(&mut c, "snapshot.save", json!({"name": "base"}), prop);
        let base_digest = rpc_call(&mut c, "session.info", json!({"digest": true}), prop)["digest"]
            .clone();
        let x = if raw_x == 0 { 1 } else { raw_x };
        let xs = format!("{x}.0");
        let rs = format!("0.{r}");
        match kind {
            0 => {
                program_run(&mut c, BLOOD_EDIT, &[("op", "move"), ("name", "A"), ("x", xs.as_str())], prop)
                    .unwrap_or_else(|e| panic!("{prop}: move: {e}"));
            }
            1 => {
                program_run(&mut c, BLOOD_EDIT, &[("op", "add"), ("name", "C"), ("x", xs.as_str())], prop)
                    .unwrap_or_else(|e| panic!("{prop}: add: {e}"));
            }
            2 => {
                program_run(&mut c, BLOOD_EDIT, &[("op", "delete"), ("name", "B")], prop)
                    .unwrap_or_else(|e| panic!("{prop}: delete: {e}"));
            }
            3 => {
                program_run(
                    &mut c,
                    BLOOD_EDIT,
                    &[("op", "mat_rough"), ("name", "Red"), ("r", rs.as_str())],
                    prop,
                )
                .unwrap_or_else(|e| panic!("{prop}: mat_rough: {e}"));
            }
            4 => {
                program_run(
                    &mut c,
                    BLOOD_EDIT,
                    &[("op", "mat_add"), ("name", "Green"), ("r", rs.as_str())],
                    prop,
                )
                .unwrap_or_else(|e| panic!("{prop}: mat_add: {e}"));
            }
            5 => {
                program_run(
                    &mut c,
                    BLOOD_EDIT,
                    &[("op", "parent"), ("name", "B"), ("target", "A")],
                    prop,
                )
                .unwrap_or_else(|e| panic!("{prop}: parent: {e}"));
            }
            6 => {
                program_run(&mut c, BLOOD_EDIT, &[("op", "hide"), ("name", "A")], prop)
                    .unwrap_or_else(|e| panic!("{prop}: hide: {e}"));
            }
            _ => {
                program_run(&mut c, BLOOD_EDIT, &[("op", "remesh"), ("name", "A")], prop)
                    .unwrap_or_else(|e| panic!("{prop}: remesh: {e}"));
            }
        }
        let diff = rpc_call(&mut c, "snapshot.diff", json!({"name": "base"}), prop);
        assert_diff_schema(prop, &diff);
        let objects_changed = string_list(prop, &diff["objects"]["changed"]);
        let objects_added = string_list(prop, &diff["objects"]["added"]);
        let objects_removed = string_list(prop, &diff["objects"]["removed"]);
        let materials_changed = string_list(prop, &diff["materials"]["changed"]);
        let materials_added = string_list(prop, &diff["materials"]["added"]);
        let materials_removed = string_list(prop, &diff["materials"]["removed"]);
        match kind {
            0 | 6 => {
                assert_eq!(objects_changed, vec!["A"], "{prop}: {kind} changes A");
                assert!(objects_added.is_empty() && objects_removed.is_empty(), "{prop}: no add/remove");
                assert!(materials_changed.is_empty() && materials_added.is_empty(), "{prop}: no material edits");
                assert_eq!(diff["summary"]["changed"].as_u64(), Some(1), "{prop}: one changed datablock");
                assert_eq!(diff["summary"]["added"].as_u64(), Some(0), "{prop}: no adds");
                assert_eq!(diff["summary"]["removed"].as_u64(), Some(0), "{prop}: no removes");
            }
            1 => {
                assert_eq!(objects_added, vec!["C"], "{prop}: added object C");
                assert!(objects_removed.is_empty() && objects_changed.is_empty(), "{prop}: only C added");
                assert_eq!(diff["datablocks"]["meshes"]["added"], json!(1), "{prop}: mesh added");
                assert_eq!(
                    string_list(prop, &diff["datablocks"]["meshes"]["added_names"]),
                    vec!["C"],
                    "{prop}: added mesh name"
                );
                assert!(
                    diff["summary"]["added"].as_u64().is_some_and(|n| n >= 2),
                    "{prop}: object + mesh added"
                );
                assert!(
                    diff["summary"]["changed"].as_u64().is_some_and(|n| n >= 1),
                    "{prop}: collection link changed"
                );
                assert_eq!(diff["summary"]["removed"].as_u64(), Some(0), "{prop}: no removes");
            }
            2 => {
                assert_eq!(objects_removed, vec!["B"], "{prop}: removed object B");
                assert!(objects_added.is_empty() && objects_changed.is_empty(), "{prop}: only B removed");
                assert!(
                    diff["summary"]["removed"].as_u64().is_some_and(|n| n >= 1),
                    "{prop}: removed count"
                );
                assert_eq!(diff["summary"]["added"].as_u64(), Some(0), "{prop}: no adds");
            }
            3 => {
                assert_eq!(materials_changed, vec!["Red"], "{prop}: material value changed");
                assert!(objects_changed.is_empty() && objects_added.is_empty() && objects_removed.is_empty(), "{prop}: objects untouched");
                assert!(
                    diff["summary"]["changed"].as_u64().is_some_and(|n| n >= 1),
                    "{prop}: material change detected"
                );
                assert_eq!(diff["summary"]["added"].as_u64(), Some(0), "{prop}: no adds");
                assert_eq!(diff["summary"]["removed"].as_u64(), Some(0), "{prop}: no removes");
            }
            4 => {
                assert_eq!(materials_added, vec!["Green"], "{prop}: new material added");
                assert!(materials_changed.is_empty() && materials_removed.is_empty(), "{prop}: only added material");
                assert!(objects_changed.is_empty() && objects_added.is_empty(), "{prop}: objects untouched");
                assert!(
                    diff["summary"]["added"].as_u64().is_some_and(|n| n >= 1),
                    "{prop}: new material datablock added"
                );
                assert_eq!(diff["summary"]["changed"].as_u64(), Some(0), "{prop}: nothing changed");
                assert_eq!(diff["summary"]["removed"].as_u64(), Some(0), "{prop}: nothing removed");
            }
            5 => {
                assert_eq!(objects_changed, vec!["B"], "{prop}: parented child changed");
                assert!(objects_added.is_empty() && objects_removed.is_empty(), "{prop}: no add/remove");
                assert_eq!(diff["summary"]["changed"].as_u64(), Some(1), "{prop}: one changed datablock");
                assert_eq!(diff["summary"]["added"].as_u64(), Some(0), "{prop}: no adds");
                assert_eq!(diff["summary"]["removed"].as_u64(), Some(0), "{prop}: no removes");
            }
            _ => {
                assert!(objects_changed.is_empty() && objects_added.is_empty() && objects_removed.is_empty(), "{prop}: topology edit leaves object hashes");
                assert_eq!(diff["datablocks"]["meshes"]["changed"], json!(1), "{prop}: mesh changed");
                assert_eq!(
                    string_list(prop, &diff["datablocks"]["meshes"]["changed_names"]),
                    vec!["A"],
                    "{prop}: changed mesh name"
                );
                assert!(
                    diff["summary"]["changed"].as_u64().is_some_and(|n| n >= 1),
                    "{prop}: changed count"
                );
                assert_eq!(diff["summary"]["added"].as_u64(), Some(0), "{prop}: no adds");
                assert_eq!(diff["summary"]["removed"].as_u64(), Some(0), "{prop}: no removes");
            }
        }
        assert!(materials_removed.is_empty(), "{prop}: no material removed by any generated edit");

        let restored = rpc_call(&mut c, "snapshot.restore", json!({"name": "base"}), prop);
        assert_eq!(restored["name"], json!("base"), "{prop}: restored name");
        let after = rpc_call(&mut c, "session.info", json!({"digest": true}), prop);
        assert_eq!(after["digest"], base_digest, "{prop}: restore returns the saved scene digest");
        assert_eq!(after["dirty"], json!(false), "{prop}: restore clears dirty");
        let empty = rpc_call(&mut c, "snapshot.diff", json!({}), prop);
        assert_diff_empty(prop, &empty);
    })
    .check();
    daemon.finish().expect("finish daemon");
}

// ---------------------------------------------------------------------------
// P-BB-04-4 / P-BB-04-12: digest determinism, sensitivity and scratch hygiene
// ---------------------------------------------------------------------------

/// P-BB-04-4 / P-BB-04-12: digest is deterministic across save/re-save/restore/reset/save+open
/// cycles; semantic edits (move, add, material value) are detected; scratch holds exactly one
/// .blend per snapshot with no stray temp files.
#[test]
fn p_bb_04_4_pbt_digest_determinism_and_sensitivity() {
    let prop = "P-BB-04-4";
    let sb = Sandbox::new("t04-pbt-digest").expect("sandbox");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::direct("pbt05")).expect("daemon");
    let generator = gens::tuple((
        gens::i32_range(-3..=3),
        gens::u32_range(1..=4),
        gens::u32_range(0..=2),
    ));
    bb_property(prop, 5, generator, |_cx, (x, r, kind)| {
        let mut c = daemon
            .client()
            .unwrap_or_else(|e| panic!("{prop}: connect: {}", e.message));
        rpc_call(&mut c, "session.reset", json!({"clear_snapshots": true}), prop);
        let xs = format!("{x}.0");
        let rs = format!("0.{r}");
        program_run(&mut c, BLOOD_BUILD, &[("x", xs.as_str()), ("r", rs.as_str())], prop)
            .unwrap_or_else(|e| panic!("{prop}: build: {e}"));
        let d0 = rpc_call(&mut c, "session.info", json!({"digest": true}), prop)["digest"].clone();
        assert!(
            d0["scene"]
                .as_str()
                .is_some_and(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit())),
            "{prop}: scene digest is 16-hex: {d0}"
        );

        let base = rpc_call(&mut c, "snapshot.save", json!({"name": "base"}), prop);
        let base_path = PathBuf::from(base["path"].as_str().expect("path"));
        let base_bytes = base["bytes"].as_u64().expect("bytes");
        verify_blend_blob(prop, &base_path, base_bytes);
        let empty = rpc_call(&mut c, "snapshot.diff", json!({}), prop);
        assert_diff_empty(prop, &empty);

        // Re-saving the same state keeps the digest and scratch inventory bounded.
        let again = rpc_call(&mut c, "snapshot.save", json!({"name": "base"}), prop);
        assert_eq!(again["name"], json!("base"), "{prop}: re-save name");
        assert_eq!(rpc_call(&mut c, "session.info", json!({"digest": true}), prop)["digest"], d0, "{prop}: digest stable across saves");
        let scratch = base_path.parent().expect("scratch parent");
        assert_eq!(
            blend_files_in(scratch),
            vec!["base.blend".to_string()],
            "P-BB-04-12: {prop}: scratch must hold one .blend per snapshot"
        );

        // session.save copy=true leaves filepath/dirty alone; session.open restores the digest.
        let copy_path = sb.path(format!("pbt_{x}_{r}_{kind}.blend"));
        let copy_s = copy_path.to_string_lossy().into_owned();
        let saved = rpc_call(
            &mut c,
            "session.save",
            json!({"path": copy_s, "copy": true}),
            prop,
        );
        assert_eq!(saved["path"], json!(copy_s), "{prop}: session.save path");
        assert!(saved["bytes"].as_u64().is_some_and(|b| b > 0), "{prop}: session.save bytes");
        assert!(copy_path.is_file(), "{prop}: saved .blend exists");
        let info = rpc_call(&mut c, "session.info", json!({}), prop);
        assert_eq!(info["dirty"], json!(true), "{prop}: copy=true keeps dirty");
        assert_eq!(info["filepath"], json!(""), "{prop}: copy=true keeps filepath");

        let opened = rpc_call(&mut c, "session.open", json!({"path": copy_s}), prop);
        assert_eq!(opened["path"], json!(copy_s), "{prop}: session.open path");
        assert_eq!(opened["dirty"], json!(false), "{prop}: open clears dirty");
        let after_open = rpc_call(&mut c, "session.info", json!({"digest": true}), prop);
        assert_eq!(after_open["digest"], d0, "{prop}: digest survives save/open");
        assert_eq!(after_open["snapshots_count"], json!(1), "{prop}: snapshots survive open");

        // Reset keeps snapshots by default; restore brings back the saved digest.
        rpc_call(&mut c, "session.reset", json!({"clear_snapshots": false}), prop);
        let empty_scene = rpc_call(&mut c, "session.info", json!({"digest": true}), prop);
        assert_ne!(empty_scene["digest"], d0, "{prop}: reset scene digest differs");
        assert_eq!(empty_scene["snapshots_count"], json!(1), "{prop}: reset keeps snapshots");
        assert_eq!(empty_scene["current_snapshot"], json!("base"), "{prop}: reset keeps current");
        rpc_call(&mut c, "snapshot.restore", json!({"name": "base"}), prop);
        assert_eq!(
            rpc_call(&mut c, "session.info", json!({"digest": true}), prop)["digest"],
            d0,
            "{prop}: restore brings back the saved digest"
        );
        assert_diff_empty(prop, &rpc_call(&mut c, "snapshot.diff", json!({}), prop));

        // Sensitivity: one semantic edit must be visible in the diff.
        match kind {
            0 => {
                let x2 = format!("{}.0", x + 2);
                program_run(&mut c, BLOOD_EDIT, &[("op", "move"), ("name", "A"), ("x", x2.as_str())], prop)
                    .unwrap_or_else(|e| panic!("{prop}: move: {e}"));
                let diff = rpc_call(&mut c, "snapshot.diff", json!({"name": "base"}), prop);
                assert_diff_schema(prop, &diff);
                assert_eq!(
                    string_list(prop, &diff["objects"]["changed"]),
                    vec!["A"],
                    "{prop}: transform edit changes A"
                );
                assert_eq!(diff["summary"]["changed"].as_u64(), Some(1), "{prop}: exactly one changed");
                assert_eq!(diff["summary"]["added"].as_u64(), Some(0), "{prop}: no adds");
            }
            1 => {
                let x2 = format!("{}.0", x + 1);
                program_run(&mut c, BLOOD_EDIT, &[("op", "add"), ("name", "C"), ("x", x2.as_str())], prop)
                    .unwrap_or_else(|e| panic!("{prop}: add: {e}"));
                let diff = rpc_call(&mut c, "snapshot.diff", json!({"name": "base"}), prop);
                assert_diff_schema(prop, &diff);
                assert_eq!(
                    string_list(prop, &diff["objects"]["added"]),
                    vec!["C"],
                    "{prop}: add edit reports C"
                );
                assert_eq!(
                    diff["datablocks"]["meshes"]["added_names"],
                    json!(["C"]),
                    "{prop}: mesh added with C"
                );
                assert!(diff["summary"]["added"].as_u64().is_some_and(|n| n >= 2), "{prop}: object + mesh added");
            }
            _ => {
                let r2 = if r == 4 { "0.1" } else { "0.9" };
                program_run(
                    &mut c,
                    BLOOD_EDIT,
                    &[("op", "mat_rough"), ("name", "Red"), ("r", r2)],
                    prop,
                )
                .unwrap_or_else(|e| panic!("{prop}: mat_rough: {e}"));
                let diff = rpc_call(&mut c, "snapshot.diff", json!({"name": "base"}), prop);
                assert_diff_schema(prop, &diff);
                assert_eq!(
                    string_list(prop, &diff["materials"]["changed"]),
                    vec!["Red"],
                    "{prop}: material edit reports Red"
                );
                assert!(
                    diff["summary"]["changed"].as_u64().is_some_and(|n| n >= 1),
                    "{prop}: material edit changes datablocks"
                );
                assert_eq!(diff["summary"]["added"].as_u64(), Some(0), "{prop}: no adds");
                assert_eq!(diff["summary"]["removed"].as_u64(), Some(0), "{prop}: no removes");
            }
        }
        rpc_call(&mut c, "snapshot.restore", json!({"name": "base"}), prop);
        assert_diff_empty(prop, &rpc_call(&mut c, "snapshot.diff", json!({}), prop));
        assert_eq!(
            rpc_call(&mut c, "session.info", json!({"digest": true}), prop)["digest"],
            d0,
            "{prop}: restore after sensitivity edit"
        );
        assert_eq!(
            blend_files_in(scratch),
            vec!["base.blend".to_string()],
            "P-BB-04-12: {prop}: scratch inventory after restore"
        );
    })
    .check();
    daemon.finish().expect("finish daemon");
}

// ---------------------------------------------------------------------------
// P-BB-04-5: file rollback on snapshot.restore & corrupt snapshot atomicity
// ---------------------------------------------------------------------------

/// P-BB-04-5: files overwritten by Baku after a snapshot are put back byte-exactly on restore,
/// files created since stay (kept_new), files changed outside Baku stay (changed_outside), a
/// clean restore omits the files object, and a corrupt snapshot blob changes no file, scene,
/// dirty flag or current snapshot.
#[test]
fn p_bb_04_5_file_rollback_and_corrupt_restore_atomicity() {
    let prop = "P-BB-04-5";
    let sb = Sandbox::new("t04-rollback").expect("sandbox");
    let cli = Cli::new(&sb, "s5");
    cli.reset(true, prop);
    cli.blood(BLOOD_BASE, &[], prop);

    let restored_file = sb.path("out_restored.glb");
    let outside_file = sb.path("out_outside.glb");
    let created_file = sb.path("out_created.glb");
    fs::write(&restored_file, b"OLD-RESTORED").unwrap();
    fs::write(&outside_file, b"OLD-OUTSIDE").unwrap();

    let saved = cli.call("snapshot.save", &json!({"name": "base"}), prop);
    let blob_path = PathBuf::from(saved["path"].as_str().expect("path"));
    let original_blob = fs::read(&blob_path).expect("read snapshot blob");

    // Overwrite two pre-existing files and create one new file through journaled commands.
    cli.blood(BLOOD_EDIT, &[("op", "move"), ("name", "A"), ("x", "3.0")], prop);
    for path in [&restored_file, &outside_file, &created_file] {
        let p = path.to_string_lossy().into_owned();
        cli.call("export.glb", &json!({"path": p}), prop);
    }
    assert!(created_file.is_file(), "{prop}: export created the new file");
    let new_created_bytes = fs::read(&created_file).expect("read created glb");
    assert!(
        new_created_bytes.starts_with(b"glTF"),
        "{prop}: new file is a valid GLB"
    );
    fs::write(&outside_file, b"EXTERNAL-CHANGE").unwrap();

    let restored = cli.call("snapshot.restore", &json!({"name": "base"}), prop);
    assert_eq!(restored["name"], json!("base"), "{prop}: restore target");
    assert_eq!(
        fs::read(&restored_file).expect("read restored file"),
        b"OLD-RESTORED",
        "{prop}: overwritten file put back byte-exactly"
    );
    assert_eq!(
        fs::read(&outside_file).expect("read outside file"),
        b"EXTERNAL-CHANGE",
        "{prop}: externally changed file left alone"
    );
    assert_eq!(
        fs::read(&created_file).expect("read created file"),
        new_created_bytes,
        "{prop}: file created since the snapshot stays"
    );
    let files = &restored["files"];
    let restored_list = string_list(prop, &files["restored"]);
    assert_eq!(restored_list.len(), 1, "{prop}: one file restored: {files}");
    assert!(
        restored_list[0].ends_with("out_restored.glb"),
        "{prop}: restored list names out_restored.glb: {restored_list:?}"
    );
    let changed_list = string_list(prop, &files["changed_outside"]);
    assert!(
        changed_list.iter().any(|p| p.ends_with("out_outside.glb")),
        "{prop}: changed_outside names out_outside.glb: {changed_list:?}"
    );
    let kept_list = string_list(prop, &files["kept_new"]);
    assert!(
        kept_list.iter().any(|p| p.ends_with("out_created.glb")),
        "{prop}: kept_new names out_created.glb: {kept_list:?}"
    );
    assert!(files.get("removed").is_none(), "{prop}: restore never removes files: {files}");
    assert_diff_empty(prop, &cli.call("snapshot.diff", &json!({}), prop));

    // A second restore with nothing new written since puts nothing else back: restored is
    // omitted while still-new files stay reported, and the restored file keeps its bytes.
    let second = cli.call("snapshot.restore", &json!({}), prop);
    if let Some(files) = second.get("files") {
        assert!(
            files.get("restored").is_none(),
            "{prop}: repeated restore must not restore again: {files}"
        );
        assert!(
            files.get("removed").is_none(),
            "{prop}: repeated restore removes nothing: {files}"
        );
    }
    assert_eq!(
        fs::read(&restored_file).expect("read restored file"),
        b"OLD-RESTORED",
        "{prop}: repeated restore keeps file"
    );

    // Corrupt blob: restore must not touch files, scene, dirty or current.
    cli.blood(BLOOD_EDIT, &[("op", "move"), ("name", "A"), ("x", "4.0")], prop);
    let p = restored_file.to_string_lossy().into_owned();
    cli.call("export.glb", &json!({"path": p}), prop);
    let latest_export = fs::read(&restored_file).expect("read latest export");
    assert_ne!(latest_export, b"OLD-RESTORED", "{prop}: export replaced the file");
    let digest_before = cli.digest(prop);
    let info_before = cli.call("session.info", &json!({}), prop);
    assert_eq!(info_before["dirty"], json!(true), "{prop}: dirty before corrupt restore");

    write_file_atomically(&blob_path, b"not a blend");
    let out = sb
        .ba_json("s5", "snapshot.restore", &json!({"name": "base"}))
        .expect("run corrupt restore");
    out.assert_err(prop);
    let env = out.err_json().expect("error envelope");
    assert_ne!(
        env["error"]["code"],
        json!("INTERNAL_ERROR"),
        "{prop}: corrupt blob must not surface INTERNAL_ERROR: {env}"
    );
    let hint = env["error"]["fix_hint"].as_str().unwrap_or("");
    assert!(
        hint.contains("corrupt"),
        "{prop}: corrupt restore hint should mention corrupt: {env}"
    );
    assert_eq!(
        fs::read(&restored_file).expect("read file after failed restore"),
        latest_export,
        "{prop}: corrupt restore must not put files back"
    );
    assert_eq!(cli.digest(prop), digest_before, "{prop}: corrupt restore must not change scene");
    let info_after = cli.call("session.info", &json!({}), prop);
    assert_eq!(info_after["dirty"], json!(true), "{prop}: corrupt restore keeps dirty");
    assert_eq!(
        info_after["current_snapshot"],
        json!("base"),
        "{prop}: corrupt restore keeps current snapshot"
    );

    // The journal and blob recover: restoring the original blob makes restore succeed.
    write_file_atomically(&blob_path, &original_blob);
    let ok = cli.call("snapshot.restore", &json!({"name": "base"}), prop);
    assert_eq!(ok["name"], json!("base"), "{prop}: repaired restore target");
    assert_eq!(
        fs::read(&restored_file).expect("read restored file"),
        b"OLD-RESTORED",
        "{prop}: repaired restore puts the file back"
    );
    assert_diff_empty(prop, &cli.call("snapshot.diff", &json!({}), prop));
    assert_eq!(
        cli.call("session.info", &json!({}), prop)["dirty"],
        json!(false),
        "{prop}: repaired restore clears dirty"
    );
}

// ---------------------------------------------------------------------------
// P-BB-04-6: save failure atomicity & legacy format refusal
// ---------------------------------------------------------------------------

/// P-BB-04-6: a write failure (a directory sitting at the target path) records nothing, spends
/// no automatic name and leaves existing snapshots intact; a non-64-bit-LE document is refused
/// with INVALID_STATE naming bitness/endianness, leaving existing snapshot files untouched.
#[test]
fn p_bb_04_6_save_failure_atomicity_and_format_refusal() {
    let prop = "P-BB-04-6";
    let sb = Sandbox::new("t04-savefail").expect("sandbox");
    let cli = Cli::new(&sb, "s6");
    cli.reset(true, prop);
    cli.blood(BLOOD_BASE, &[], prop);

    let keep = cli.call(
        "snapshot.save",
        &json!({"name": "keep", "note": "kept"}),
        prop,
    );
    let keep_path = PathBuf::from(keep["path"].as_str().expect("path"));
    let keep_bytes = keep["bytes"].as_u64().expect("bytes");
    let original_blob = fs::read(&keep_path).expect("read keep blob");
    let scratch = keep_path.parent().expect("scratch").to_path_buf();

    // A directory at the auto target makes the write fail without touching state or counter.
    let blocker = scratch.join("snap-0001.blend");
    fs::create_dir_all(&blocker).unwrap();
    let out = sb
        .ba_json("s6", "snapshot.save", &json!({}))
        .expect("run blocked auto save");
    out.assert_err(prop);
    let env = out.err_json().expect("error envelope");
    assert_ne!(
        env["error"]["code"],
        json!("INTERNAL_ERROR"),
        "{prop}: failed write must not be INTERNAL_ERROR: {env}"
    );
    assert_ne!(
        env["error"]["code"],
        json!("VALIDATION_ERROR"),
        "{prop}: failed write is not a param error: {env}"
    );
    assert_eq!(
        blend_files_in(&scratch),
        vec!["keep.blend".to_string()],
        "{prop}: failed write must leave no orphan .blend file"
    );
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["snapshots_count"], json!(1), "{prop}: failed save adds no snapshot");
    assert_eq!(info["current_snapshot"], json!("keep"), "{prop}: current unchanged");
    assert_eq!(info["snapshots"][0]["name"], json!("keep"), "{prop}: existing row unchanged");
    fs::remove_dir(&blocker).unwrap();
    // The automatic name was not spent by the failure.
    let auto = cli.call("snapshot.save", &json!({}), prop);
    assert_eq!(auto["name"], json!("snap-0001"), "{prop}: failed save must not spend the auto name");
    assert_eq!(auto["parent"], json!("keep"), "{prop}: auto parent");
    // The failed named save over the existing snapshot also records nothing.
    let blocked_keep = scratch.join("keep.blend");
    let preserve = scratch.join("keep.blend.bak");
    fs::rename(&blocked_keep, &preserve).unwrap();
    fs::create_dir_all(&blocked_keep).unwrap();
    let out2 = sb
        .ba_json("s6", "snapshot.save", &json!({"name": "keep", "note": "changed"}))
        .expect("run blocked named save");
    out2.assert_err(prop);
    fs::remove_dir(&blocked_keep).unwrap();
    fs::rename(&preserve, &blocked_keep).unwrap();
    assert_eq!(
        fs::read(&keep_path).expect("read keep blob"),
        original_blob,
        "{prop}: failed named save keeps the existing blob"
    );
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["snapshots_count"], json!(2), "{prop}: snap-0001 added, keep kept");
    assert_eq!(info["current_snapshot"], json!("snap-0001"), "{prop}: current is auto snapshot");
    assert_eq!(info["snapshots"][0]["note"], json!("kept"), "{prop}: keep note untouched");

    // Legacy formats: pre-5.0 32-bit LE and 64-bit BE documents are refused at open
    // (strict Blender 5.0+ parity), leaving scene, snapshots, current and blobs untouched.
    let digest_before_legacy = cli.digest(prop);
    for (pointer_size, big_endian, format, file_name) in [
        (4usize, false, "32-bit little-endian", "legacy32le.blend"),
        (8usize, true, "64-bit big-endian", "legacy64be.blend"),
    ] {
        let legacy = old_format_blend(pointer_size, big_endian);
        let path = sb.write_file(file_name, &legacy).expect("write legacy blend");
        let path_s = path.to_string_lossy().into_owned();
        let env = cli.expect_err(
            "session.open",
            &json!({"path": path_s}),
            prop,
            1,
            "BLENDER_ERROR",
        );
        let message = env["error"]["message"].as_str().unwrap_or("");
        assert!(
            message.contains("Blender < 5.0")
                && message.contains("re-save in Blender 5.0+"),
            "{prop}: {format} open must be refused as a pre-5.0 blend: {env}"
        );
        assert!(
            env["error"]["fix_hint"].as_str().is_some_and(|h| !h.is_empty()),
            "{prop}: format refusal needs a fix_hint: {env}"
        );
        assert_eq!(
            cli.digest(prop),
            digest_before_legacy,
            "{prop}: refused {format} open must not change the scene"
        );
        assert_eq!(
            fs::read(&keep_path).expect("read keep blob"),
            original_blob,
            "{prop}: refused format never rewrites an existing blob"
        );
        let info = cli.call("session.info", &json!({}), prop);
        assert_eq!(info["snapshots_count"], json!(2), "{prop}: refused open records no snapshot");
        assert_eq!(info["current_snapshot"], json!("snap-0001"), "{prop}: current unchanged after refusal");
        verify_blend_blob(prop, &keep_path, keep_bytes);
    }
}

// ---------------------------------------------------------------------------
// P-BB-04-7: lifecycle — reset keep/clear, clean shutdown cleanup, crash recovery
// ---------------------------------------------------------------------------

/// P-BB-04-7 / P-BB-04-9: session.reset keeps snapshots and current by default and clears
/// blobs/rows/current/counter with clear_snapshots=true (so the next auto name is snap-0001);
/// clean session.shutdown removes snapshot blobs, scratch dir, socket, lock and record; the
/// next session on the same id starts with no snapshots.
#[test]
fn p_bb_04_7_session_lifecycle_reset_and_shutdown_cleanup() {
    let prop = "P-BB-04-7";
    let sb = Sandbox::new("t04-lifecycle").expect("sandbox");
    let cli = Cli::new(&sb, "s7");
    cli.reset(true, prop);
    cli.blood(BLOOD_BASE, &[], prop);
    let base = cli.call("snapshot.save", &json!({"name": "base", "note": "b"}), prop);
    let auto = cli.call("snapshot.save", &json!({}), prop);
    assert_eq!(auto["name"], json!("snap-0001"), "{prop}: auto name");
    let base_path = PathBuf::from(base["path"].as_str().expect("path"));
    let auto_path = PathBuf::from(auto["path"].as_str().expect("path"));
    let scratch = base_path.parent().expect("scratch").to_path_buf();
    assert!(base_path.is_file() && auto_path.is_file(), "{prop}: snapshot blobs exist");
    assert_eq!(
        blend_files_in(&scratch),
        vec!["base.blend".to_string(), "snap-0001.blend".to_string()],
        "{prop}: two blobs in scratch"
    );

    // Default reset keeps snapshots, current target and files; the scene becomes empty.
    let reset = cli.reset(false, prop);
    assert_eq!(reset["object_count"], json!(0), "{prop}: reset scene is empty");
    assert!(base_path.is_file() && auto_path.is_file(), "{prop}: reset keeps snapshot blobs");
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["snapshots_count"], json!(2), "{prop}: reset keeps snapshot rows");
    assert_eq!(info["current_snapshot"], json!("snap-0001"), "{prop}: reset keeps current");
    assert_eq!(info["filepath"], json!(""), "{prop}: reset clears filepath");
    let empty_scene_diff = cli.call("snapshot.diff", &json!({"name": "base"}), prop);
    assert_diff_schema(prop, &empty_scene_diff);
    assert_eq!(
        string_list(prop, &empty_scene_diff["objects"]["removed"]),
        vec!["A", "B"],
        "{prop}: reset scene differs from saved snapshot"
    );

    // Restoring after reset works and brings back the saved scene.
    cli.call("snapshot.restore", &json!({"name": "base"}), prop);
    assert_diff_empty(prop, &cli.call("snapshot.diff", &json!({}), prop));
    assert_eq!(cli.call("session.info", &json!({}), prop)["current_snapshot"], json!("base"), "{prop}: restored current");

    // clear_snapshots=true deletes the blobs, rows, current and counter.
    let cleared = cli.reset(true, prop);
    assert_eq!(cleared["object_count"], json!(0), "{prop}: cleared reset empty");
    for path in [&base_path, &auto_path] {
        assert!(!path.exists(), "{prop}: clear_snapshots deletes {}", path.display());
    }
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["snapshots_count"], json!(0), "{prop}: clear_snapshots clears rows");
    assert_eq!(info["current_snapshot"], Value::Null, "{prop}: clear_snapshots clears current");
    assert_eq!(info["snapshots"], json!([]), "{prop}: clear_snapshots row list");
    cli.blood(BLOOD_BASE, &[], prop);
    let fresh_auto = cli.call("snapshot.save", &json!({}), prop);
    assert_eq!(fresh_auto["name"], json!("snap-0001"), "{prop}: clear_snapshots resets the counter");
    let kept = cli.call("snapshot.save", &json!({"name": "keepme"}), prop);
    let kept_path = PathBuf::from(kept["path"].as_str().expect("path"));
    let auto_path = PathBuf::from(fresh_auto["path"].as_str().expect("path"));
    assert_eq!(
        blend_files_in(&scratch),
        vec!["keepme.blend".to_string(), "snap-0001.blend".to_string()],
        "{prop}: scratch after clear and re-save"
    );

    // Clean shutdown removes session artifacts.
    let bye = cli.call("session.shutdown", &json!({}), prop);
    assert_eq!(bye["bye"], json!(true), "{prop}: shutdown acknowledged");
    let record_path = ba_tear_bb::locks::session_record_path(&sb.runtime_dir, "s7");
    let lock_path = ba_tear_bb::locks::life_lock_path(&sb.runtime_dir, "s7");
    let socket_path = ba_tear_bb::locks::socket_path_for(&sb.runtime_dir, "s7");
    wait_path_gone(&kept_path, Duration::from_secs(10)).expect("kept blob removed on shutdown");
    wait_path_gone(&auto_path, Duration::from_secs(10)).expect("auto blob removed on shutdown");
    wait_path_gone(&scratch, Duration::from_secs(10)).expect("scratch dir removed on shutdown");
    wait_path_gone(&socket_path, Duration::from_secs(10)).expect("socket removed on shutdown");
    wait_path_gone(&lock_path, Duration::from_secs(10)).expect("lock removed on shutdown");
    wait_path_gone(&record_path, Duration::from_secs(10)).expect("record removed on shutdown");

    // A fresh session on the same id starts clean with no snapshots.
    cli.reset(true, prop);
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["snapshots_count"], json!(0), "{prop}: fresh session has no snapshots");
    assert_eq!(info["current_snapshot"], Value::Null, "{prop}: fresh session has no current");
    assert_eq!(info["filepath"], json!(""), "{prop}: fresh session has no file");
}

/// P-BB-04-7: after SIGKILL, the next CLI call recovers the session opening the last saved
/// snapshot: scene digest matches the pre-crash snapshot, dirty is false and the snapshot file
/// is valid; the recovered session accepts new snapshots/restores and clean stop removes the
/// crashed scratch directory.
#[test]
fn p_bb_04_7_crash_recovery_restores_last_snapshot() {
    let prop = "P-BB-04-7";
    let sb = Sandbox::new("t04-crash").expect("sandbox");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::supervised("s10")).expect("daemon");
    let old_pid = daemon.pid();
    let (top_path, top_bytes, top_digest) = {
        let mut c = daemon.client().expect("client");
        rpc_call(&mut c, "session.reset", json!({"clear_snapshots": true}), prop);
        program_run(&mut c, BLOOD_BASE, &[], prop)
            .unwrap_or_else(|e| panic!("{prop}: base: {e}"));
        let base = rpc_call(&mut c, "snapshot.save", json!({"name": "base"}), prop);
        assert_eq!(base["parent"], Value::Null, "{prop}: base parent");
        program_run(
            &mut c,
            BLOOD_EDIT,
            &[("op", "move"), ("name", "A"), ("x", "3.0")],
            prop,
        )
        .unwrap_or_else(|e| panic!("{prop}: move: {e}"));
        let top = rpc_call(&mut c, "snapshot.save", json!({"name": "top"}), prop);
        assert_eq!(top["parent"], json!("base"), "{prop}: top parent");
        let top_path = PathBuf::from(top["path"].as_str().expect("path"));
        let top_bytes = top["bytes"].as_u64().expect("bytes");
        verify_blend_blob(prop, &top_path, top_bytes);
        let digest = rpc_call(&mut c, "session.info", json!({"digest": true}), prop)["digest"]
            .clone();
        (top_path, top_bytes, digest)
    };

    daemon.kill_hard();
    assert!(!daemon.alive(), "{prop}: daemon must be dead after SIGKILL");

    // The next CLI call auto-recovers the session from the last saved snapshot.
    let info = {
        let out = sb
            .ba_session("s10", &["session.info", "--digest", "true"])
            .expect("recover session.info");
        out.assert_ok(prop);
        out.result().expect("parse recovered info")
    };
    assert_eq!(info["dirty"], json!(false), "{prop}: recovered scene is clean");
    assert_eq!(
        info["digest"], top_digest,
        "{prop}: recovered digest equals the last snapshot"
    );
    let filepath = info["filepath"].as_str().expect("filepath");
    assert_eq!(
        Path::new(filepath).file_name().and_then(|n| n.to_str()),
        Some("top.blend"),
        "{prop}: recovered session opens the tracked snapshot file: {filepath}"
    );
    assert!(Path::new(filepath).is_file(), "{prop}: recovered filepath exists");
    assert!(top_path.is_file(), "{prop}: crash recovery preserves the snapshot blob");
    verify_blend_blob(prop, &top_path, top_bytes);

    // The recovered session is fully usable: save a new snapshot and restore it.
    let after = {
        let out = sb
            .ba_json("s10", "snapshot.save", &json!({"name": "after", "note": "recovered"}))
            .expect("save after recovery");
        out.assert_ok(prop);
        out.result().expect("save result")
    };
    assert_eq!(after["name"], json!("after"), "{prop}: save after recovery");
    assert_eq!(after["object_count"], json!(2), "{prop}: recovered scene objects");
    let restored = {
        let out = sb
            .ba_json("s10", "snapshot.restore", &json!({"name": "after"}))
            .expect("restore after recovery");
        out.assert_ok(prop);
        out.result().expect("restore result")
    };
    assert_eq!(restored["object_count"], json!(2), "{prop}: restore after recovery");

    daemon.refresh();
    let new_pid = daemon.pid();
    assert_ne!(
        new_pid, old_pid,
        "{prop}: supervisor restarted the daemon with a new pid"
    );
    daemon.finish().expect("finish after crash recovery");
    wait_path_gone(&top_path, Duration::from_secs(10)).expect("stop removes crashed blob");
}

// ---------------------------------------------------------------------------
// P-BB-04-8: session save/open filepath, read-only snapshots
// ---------------------------------------------------------------------------

/// P-BB-04-8 / P-BB-04-9: session.save copy=true keeps dirty/filepath, copy=false updates them;
/// snapshot.restore keeps the session's own filepath (or none after reset); session.open
/// replaces the scene, clears dirty and preserves snapshots; a snapshot taken in a read-only
/// session restores with read_only=true.
#[test]
fn p_bb_04_8_session_save_open_filepath_and_read_only_snapshot() {
    let prop = "P-BB-04-8";
    let sb = Sandbox::new("t04-saveopen").expect("sandbox");
    let cli = Cli::new(&sb, "s11");
    cli.reset(true, prop);
    cli.blood(BLOOD_BASE, &[], prop);

    let final_file = sb.path("final.blend").to_string_lossy().into_owned();
    let saved = cli.call("session.save", &json!({"path": final_file}), prop);
    assert_eq!(saved["path"], json!(final_file), "{prop}: session.save path");
    assert!(saved["bytes"].as_u64().is_some_and(|b| b > 0), "{prop}: save bytes");
    assert!(Path::new(&final_file).is_file(), "{prop}: saved blend exists");
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["filepath"], json!(final_file), "{prop}: copy=false sets filepath");
    assert_eq!(info["dirty"], json!(false), "{prop}: copy=false clears dirty");
    let digest_before = cli.digest(prop);

    cli.call("snapshot.save", &json!({"name": "before"}), prop);
    cli.blood(BLOOD_EDIT, &[("op", "move"), ("name", "A"), ("x", "5.0")], prop);
    let digest_edited = cli.digest(prop);
    assert_ne!(digest_edited, digest_before, "{prop}: edit changed digest");

    // copy=true leaves dirty and filepath alone.
    let copy_file = sb.path("copy.blend").to_string_lossy().into_owned();
    let copied = cli.call(
        "session.save",
        &json!({"path": copy_file, "copy": true}),
        prop,
    );
    assert_eq!(copied["path"], json!(copy_file), "{prop}: copy save path");
    assert!(Path::new(&copy_file).is_file(), "{prop}: copy exists");
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["filepath"], json!(final_file), "{prop}: copy=true keeps filepath");
    assert_eq!(info["dirty"], json!(true), "{prop}: copy=true keeps dirty");
    let digest_copy = cli.digest(prop);
    assert_eq!(digest_copy, digest_edited, "{prop}: saving does not change scene");

    // Restore keeps the session's own filepath and clears dirty.
    let restored = cli.call("snapshot.restore", &json!({"name": "before"}), prop);
    assert_eq!(restored["object_count"], json!(2), "{prop}: restore object count");
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["filepath"], json!(final_file), "{prop}: restore keeps session filepath");
    assert_eq!(info["dirty"], json!(false), "{prop}: restore clears dirty");
    assert_eq!(cli.digest(prop), digest_before, "{prop}: restore restores digest");
    assert_diff_empty(prop, &cli.call("snapshot.diff", &json!({}), prop));

    // After reset the session has no filepath; restoring a snapshot keeps that (empty).
    cli.reset(false, prop);
    assert_eq!(cli.call("session.info", &json!({}), prop)["filepath"], json!(""), "{prop}: reset clears filepath");
    cli.call("snapshot.restore", &json!({"name": "before"}), prop);
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["filepath"], json!(""), "{prop}: restore keeps an empty filepath");
    assert_eq!(info["snapshots_count"], json!(1), "{prop}: snapshots survived reset");
    assert_eq!(cli.digest(prop), digest_before, "{prop}: restore after reset digest");

    // session.open replaces the scene and clears dirty while snapshots survive.
    let opened = cli.call("session.open", &json!({"path": copy_file}), prop);
    assert_eq!(opened["path"], json!(copy_file), "{prop}: open path");
    assert_eq!(opened["dirty"], json!(false), "{prop}: open clears dirty");
    assert_eq!(opened["object_count"], json!(2), "{prop}: open object count");
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["filepath"], json!(copy_file), "{prop}: open updates filepath");
    assert_eq!(info["snapshots_count"], json!(1), "{prop}: snapshots survive open");
    assert_eq!(cli.digest(prop), digest_copy, "{prop}: open loads the saved digest");
    cli.call("snapshot.restore", &json!({"name": "before"}), prop);
    assert_eq!(cli.digest(prop), digest_before, "{prop}: restore after open");
    assert_diff_empty(prop, &cli.call("snapshot.diff", &json!({}), prop));

    // Read-only open: snapshot.save records the policy and restore reports read_only=true.
    let ro = cli.call(
        "session.open",
        &json!({"path": copy_file, "read_only": true}),
        prop,
    );
    assert_eq!(ro["read_only"], json!(true), "{prop}: read-only open reports policy");
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["read_only"], json!(true), "{prop}: info reports read_only");
    assert_eq!(info["filepath"], json!(copy_file), "{prop}: read-only filepath");
    let ro_saved = cli.call("snapshot.save", &json!({"name": "ro"}), prop);
    assert_eq!(ro_saved["name"], json!("ro"), "{prop}: snapshot save works read-only");
    let ro_restore = cli.call("snapshot.restore", &json!({}), prop);
    assert_eq!(ro_restore["name"], json!("ro"), "{prop}: read-only restore target");
    assert_eq!(ro_restore["read_only"], json!(true), "{prop}: restore reports read_only");
    assert_eq!(ro_restore["object_count"], json!(2), "{prop}: read-only restore count");
    assert_eq!(
        cli.call("session.info", &json!({}), prop)["read_only"],
        json!(true),
        "{prop}: read-only survives restore"
    );

    // Reopening writable clears the read-only policy.
    cli.call("session.open", &json!({"path": final_file}), prop);
    let writable = cli.call("session.info", &json!({}), prop);
    assert!(
        writable.get("read_only").is_none(),
        "{prop}: writable open clears read_only: {writable}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-04-9: session.info snapshot rows and reset views
// ---------------------------------------------------------------------------

/// P-BB-04-9: session.info reports one row per snapshot in creation order with exactly
/// name/note/created_at/bytes/object_count/current; reset validates its settings without
/// touching snapshots, keeps rows/current by default, and clear_snapshots=true resets rows,
/// current and the automatic counter.
#[test]
fn p_bb_04_9_session_info_rows_and_reset_views() {
    let prop = "P-BB-04-9";
    let sb = Sandbox::new("t04-info-rows").expect("sandbox");
    let cli = Cli::new(&sb, "s9info");
    let reset = cli.reset(true, prop);
    assert_eq!(reset["object_count"], json!(0), "{prop}: empty factory reset");
    assert_eq!(reset["resolution"], json!([1920, 1080, 100]), "{prop}: default resolution");
    assert_eq!(reset["fps"], json!(24), "{prop}: default fps");

    let first = cli.call("snapshot.save", &json!({"name": "z", "note": "first"}), prop);
    assert_eq!(first["object_count"], json!(0), "{prop}: empty scene object count");
    cli.call("snapshot.save", &json!({"name": "a"}), prop);
    cli.call("snapshot.save", &json!({"name": "m", "note": "third"}), prop);

    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["snapshots_count"], json!(3), "{prop}: snapshots_count");
    assert_eq!(info["current_snapshot"], json!("m"), "{prop}: current snapshot");
    let rows = info["snapshots"].as_array().expect("rows");
    assert_eq!(rows.len(), 3, "{prop}: one row per snapshot");
    for (index, (name, note)) in [("z", Some("first")), ("a", None), ("m", Some("third"))]
        .iter()
        .enumerate()
    {
        let row = &rows[index];
        assert_eq!(row["name"], json!(name), "{prop}: row name");
        match note {
            Some(note) => assert_eq!(row["note"], json!(note), "{prop}: row note"),
            None => assert_eq!(row["note"], Value::Null, "{prop}: omitted note is null"),
        }
        assert_eq!(
            row["current"],
            json!(*name == "m"),
            "{prop}: only the current snapshot is marked"
        );
        assert_rfc3339_utc(prop, row["created_at"].as_str().expect("created_at"));
        assert!(
            row["bytes"].as_u64().is_some_and(|bytes| bytes > 0),
            "{prop}: row bytes must be positive"
        );
        assert_eq!(row["object_count"], json!(0), "{prop}: row object_count");
        let fields = row.as_object().expect("row object");
        assert_eq!(fields.len(), 6, "{prop}: row has exactly six fields: {fields:?}");
        for key in ["name", "note", "created_at", "bytes", "object_count", "current"] {
            assert!(fields.contains_key(key), "{prop}: row missing {key}");
        }
    }

    // Invalid reset settings are refused without touching snapshots or scene.
    for params in [
        json!({"width": 3}),
        json!({"height": 70_000}),
        json!({"fps": 0}),
        json!({"samples": 0}),
    ] {
        cli.expect_err("session.reset", &params, prop, 2, "VALIDATION_ERROR");
    }
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["snapshots_count"], json!(3), "{prop}: refused reset keeps snapshots");
    assert_eq!(info["current_snapshot"], json!("m"), "{prop}: refused reset keeps current");

    // Valid reset without clear applies settings, keeps rows and current.
    let kept = cli.call(
        "session.reset",
        &json!({"width": 640, "height": 360, "samples": 4, "fps": 30}),
        prop,
    );
    assert_eq!(kept["resolution"], json!([640, 360, 100]), "{prop}: reset resolution");
    assert_eq!(kept["fps"], json!(30), "{prop}: reset fps");
    assert_eq!(kept["object_count"], json!(0), "{prop}: reset empty");
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["snapshots_count"], json!(3), "{prop}: reset keeps rows");
    assert_eq!(info["current_snapshot"], json!("m"), "{prop}: reset keeps current");
    let scene = cli.call("scene.inspect", &json!({}), prop);
    assert_eq!(scene["resolution"], json!([640, 360, 100]), "{prop}: scene resolution");
    assert_eq!(scene["fps"], json!(30), "{prop}: scene fps");

    // clear_snapshots resets rows, current and the automatic counter.
    cli.reset(true, prop);
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["snapshots_count"], json!(0), "{prop}: clear resets rows");
    assert_eq!(info["current_snapshot"], Value::Null, "{prop}: clear resets current");
    assert_eq!(info["snapshots"], json!([]), "{prop}: clear row list empty");
    let auto = cli.call("snapshot.save", &json!({}), prop);
    assert_eq!(auto["name"], json!("snap-0001"), "{prop}: counter resets to snap-0001");
}

// ---------------------------------------------------------------------------
// P-BB-04-10: visual diff CLI/RPC classification using snapshots
// ---------------------------------------------------------------------------

/// P-BB-04-10: ba spatial.visual_diff classifies added/removed/moved objects from snapshot names,
/// honours the tolerance boundary, renders a non-blank workbench contact sheet PNG, and rejects
/// invalid params/unknown snapshots with the documented CLI errors.
#[test]
fn p_bb_04_10_visual_diff_cli_snapshot_classification() {
    let prop = "P-BB-04-10";
    let sb = Sandbox::new("t04-visdiff").expect("sandbox");
    let cli = Cli::new(&sb, "s12");
    cli.reset(true, prop);
    cli.blood(BLOOD_BASE, &[], prop);
    cli.call("snapshot.save", &json!({"name": "before"}), prop);
    cli.blood(BLOOD_EDIT, &[("op", "move"), ("name", "A"), ("x", "1.0")], prop);
    cli.blood(BLOOD_EDIT, &[("op", "delete"), ("name", "B")], prop);
    cli.blood(BLOOD_EDIT, &[("op", "add"), ("name", "C"), ("x", "4.0")], prop);
    cli.call("snapshot.save", &json!({"name": "after"}), prop);

    let diff = cli.ok(
        &[
            "spatial.visual_diff",
            "--before",
            "before",
            "--after",
            "after",
            "--no-render",
        ],
        prop,
    );
    assert_eq!(diff["identical"], json!(false), "{prop}: scenes differ");
    assert_eq!(diff["rendered"], json!(false), "{prop}: --no-render");
    assert!(diff["out_image"].is_null(), "{prop}: no render means out_image null");
    assert_eq!(
        diff_object_names(prop, &diff["added_objects"]),
        vec!["C"],
        "{prop}: added object C"
    );
    assert_eq!(
        diff_object_names(prop, &diff["removed_objects"]),
        vec!["B"],
        "{prop}: removed object B"
    );
    assert_eq!(
        diff_object_names(prop, &diff["moved_objects"]),
        vec!["A"],
        "{prop}: moved object A"
    );
    let moved = &diff["moved_objects"][0];
    approx(prop, "delta_pos.x", moved["delta_pos"][0].as_f64().expect("dx"), 1.0, 1e-4);
    approx(prop, "delta_distance_m", moved["delta_distance_m"].as_f64().expect("dist"), 1.0, 1e-4);
    assert!(
        diff["deformed_objects"].as_array().is_some_and(|a| a.is_empty()),
        "{prop}: no deformed objects"
    );

    // Self diff is identical with no changes.
    let same = cli.ok(
        &[
            "spatial.visual_diff",
            "--before",
            "before",
            "--after",
            "before",
            "--no-render",
        ],
        prop,
    );
    assert_eq!(same["identical"], json!(true), "{prop}: self diff identical");
    assert_eq!(same["unchanged_count"], json!(2), "{prop}: self diff unchanged count");
    assert!(diff_object_names(prop, &same["moved_objects"]).is_empty(), "{prop}: self diff no moved");

    // Workbench contact sheet render produces a readable non-blank PNG.
    let out_png = sb.path("vd_sheet.png");
    let out_s = out_png.to_string_lossy().into_owned();
    let rendered = cli.ok(
        &[
            "spatial.visual_diff",
            "--before",
            "before",
            "--after",
            "after",
            "--out",
            &out_s,
            "--render",
            "true",
            "--preset",
            "workbench",
            "--views",
            "front,side",
            "--size",
            "64x64",
            "--spp",
            "1",
            "--device",
            "CPU",
        ],
        prop,
    );
    assert_eq!(rendered["rendered"], json!(true), "{prop}: rendered flag");
    assert_eq!(
        rendered["out_image"],
        json!(out_s),
        "{prop}: out_image returns the rendered path"
    );
    assert!(out_png.is_file(), "{prop}: contact sheet file exists");
    let img = read_image(&out_png).expect("decode workbench contact sheet PNG");
    assert!(img.width >= 64 && img.height >= 64, "{prop}: sheet dimensions {}x{}", img.width, img.height);
    assert!(img.non_black_frac > 0.01, "{prop}: sheet must not be blank");
    assert!(img.distinct_colors >= 2, "{prop}: sheet has content colors");

    // Tolerance boundary: a 1 mm move is unchanged at 10 mm tolerance, moved at 0.5 mm.
    let boundary = Cli::new(&sb, "s12b");
    boundary.reset(true, prop);
    boundary.blood(BLOOD_BASE, &[], prop);
    boundary.call("snapshot.save", &json!({"name": "m0"}), prop);
    boundary.blood(BLOOD_EDIT, &[("op", "move"), ("name", "A"), ("x", "0.001")], prop);
    boundary.call("snapshot.save", &json!({"name": "m1"}), prop);
    let strict = boundary.ok(
        &[
            "spatial.visual_diff",
            "--before",
            "m0",
            "--after",
            "m1",
            "--no-render",
        ],
        prop,
    );
    assert_eq!(strict["identical"], json!(false), "{prop}: 1mm move exceeds 0.5mm default tolerance");
    assert_eq!(
        diff_object_names(prop, &strict["moved_objects"]),
        vec!["A"],
        "{prop}: strict tolerance classifies A moved"
    );
    approx(
        prop,
        "strict delta",
        strict["moved_objects"][0]["delta_distance_m"]
            .as_f64()
            .expect("dist"),
        0.001,
        1e-5,
    );
    let loose = boundary.ok(
        &[
            "spatial.visual_diff",
            "--before",
            "m0",
            "--after",
            "m1",
            "--tolerance",
            "0.01",
            "--no-render",
        ],
        prop,
    );
    assert_eq!(loose["identical"], json!(true), "{prop}: loose tolerance treats 1mm as identical");
    assert!(diff_object_names(prop, &loose["moved_objects"]).is_empty(), "{prop}: loose tolerance no moved");

    // Invalid params, unknown flags and unknown snapshots.
    cli.expect_err(
        "spatial.visual_diff",
        &json!({}),
        prop,
        2,
        "VALIDATION_ERROR",
    );
    let bad_flag = sb
        .ba_session(
            "s12",
            &["spatial.visual_diff", "--before", "before", "--bogus", "x"],
        )
        .expect("run bad flag");
    bad_flag.assert_exit(prop, 2);
    assert_eq!(
        bad_flag.err_code().as_deref(),
        Some("VALIDATION_ERROR"),
        "{prop}: unknown option must be VALIDATION_ERROR"
    );
    cli.expect_err(
        "spatial.visual_diff",
        &json!({"before": "ghost_snapshot", "after": "after", "render": false}),
        prop,
        3,
        "NOT_FOUND",
    );
}

/// P-BB-04-10: PBT over arbitrary translations — visual_diff reports the analytic delta and
/// distance in moved_objects, or identical when the delta is zero, with unchanged_count exact.
#[test]
fn p_bb_04_10_pbt_visual_diff_moved_objects() {
    let prop = "P-BB-04-10";
    let sb = Sandbox::new("t04-pbt-visdiff").expect("sandbox");
    let cli = Cli::new(&sb, "pbt14");
    bb_property(
        prop,
        8,
        gens::tuple((gens::i32_range(-3..=3), gens::i32_range(-2..=2))),
        |_cx, (dx, dy)| {
            cli.reset(true, prop);
            cli.blood(BLOOD_BASE, &[], prop);
            cli.call("snapshot.save", &json!({"name": "b"}), prop);
            let xs = format!("{dx}.0");
            let ys = format!("{dy}.0");
            cli.blood(
                BLOOD_EDIT,
                &[("op", "move"), ("name", "A"), ("x", xs.as_str()), ("y", ys.as_str())],
                prop,
            );
            cli.call("snapshot.save", &json!({"name": "a"}), prop);
            let diff = cli.ok(
                &[
                    "spatial.visual_diff",
                    "--before",
                    "b",
                    "--after",
                    "a",
                    "--no-render",
                ],
                prop,
            );
            let dist = ((dx * dx + dy * dy) as f64).sqrt();
            if dist == 0.0 {
                assert_eq!(diff["identical"], json!(true), "{prop}: zero move identical");
                assert_eq!(diff["unchanged_count"], json!(2), "{prop}: both objects unchanged");
                assert!(diff_object_names(prop, &diff["moved_objects"]).is_empty(), "{prop}: no moved");
            } else {
                assert_eq!(diff["identical"], json!(false), "{prop}: nonzero move differs");
                assert_eq!(
                    diff_object_names(prop, &diff["moved_objects"]),
                    vec!["A"],
                    "{prop}: moved object A"
                );
                let moved = &diff["moved_objects"][0];
                approx(
                    prop,
                    "delta_pos.x",
                    moved["delta_pos"][0].as_f64().expect("dx"),
                    f64::from(dx),
                    1e-4,
                );
                approx(
                    prop,
                    "delta_pos.y",
                    moved["delta_pos"][1].as_f64().expect("dy"),
                    f64::from(dy),
                    1e-4,
                );
                approx(
                    prop,
                    "delta_distance_m",
                    moved["delta_distance_m"].as_f64().expect("dist"),
                    dist,
                    1e-4,
                );
                assert_eq!(diff["unchanged_count"], json!(1), "{prop}: B unchanged");
                assert!(
                    diff_object_names(prop, &diff["added_objects"]).is_empty()
                        && diff_object_names(prop, &diff["removed_objects"]).is_empty()
                        && diff["deformed_objects"].as_array().is_some_and(|a| a.is_empty()),
                    "{prop}: pure translation adds/removes/deforms nothing"
                );
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-04-13: concurrent readers + writers never observe torn state
// ---------------------------------------------------------------------------

fn check_snapshot_object_set(names: &BTreeSet<String>, prop: &str) -> Result<(), String> {
    let state_a: BTreeSet<String> = ["Alpha1", "Alpha2"].iter().map(|s| (*s).to_string()).collect();
    let state_b: BTreeSet<String> = ["Beta1", "Beta2"].iter().map(|s| (*s).to_string()).collect();
    if *names == state_a || *names == state_b {
        Ok(())
    } else {
        Err(format!(
            "{prop}: reader observed a torn/partial object set: {names:?}"
        ))
    }
}

fn row_object_names(prop: &str, value: &Value) -> Result<BTreeSet<String>, String> {
    let rows = value["objects"]
        .as_array()
        .ok_or_else(|| format!("{prop}: scene.inspect rows missing objects: {value}"))?;
    let mut names = BTreeSet::new();
    for row in rows {
        let name = row["name"]
            .as_str()
            .ok_or_else(|| format!("{prop}: scene.inspect row without name: {row}"))?;
        names.insert(name.to_string());
    }
    Ok(names)
}

/// Parse the BKU1 0x83 Scene reply metadata and verify every mesh payload matches its blake3
/// hash descriptor. Returns (object names, all mesh hashes valid).
fn parse_bku1_scene(prop: &str, body: &[u8]) -> Result<(BTreeSet<String>, bool), String> {
    let mut r = Bku1Reader::new(body);
    let map_err = |e: anyhow::Error| format!("{prop}: {e:#}");
    let _revision = r.u64().map_err(map_err)?;
    let _frame = r.i32().map_err(map_err)?;
    let _start = r.i32().map_err(map_err)?;
    let _end = r.i32().map_err(map_err)?;
    let _fps = r.f32().map_err(map_err)?;
    let has_camera = r.bool().map_err(map_err)?;
    let sections = r.u32().map_err(map_err)?;
    let string_count = r.u32().map_err(map_err)?;
    let mut strings = Vec::with_capacity(string_count as usize);
    for _ in 0..string_count {
        strings.push(r.str().map_err(map_err)?);
    }
    if has_camera {
        r.take(89).map_err(map_err)?;
    }
    let camera_count = r.u32().map_err(map_err)?;
    for _ in 0..camera_count {
        r.take(89).map_err(map_err)?;
    }
    let object_count = r.u32().map_err(map_err)?;
    let mut names = BTreeSet::new();
    for _ in 0..object_count {
        let sid = r.u32().map_err(map_err)?;
        let flags = r.u8().map_err(map_err)?;
        if flags & 1 != 0 {
            r.take(64).map_err(map_err)?;
        }
        if flags & 2 != 0 {
            r.take(32).map_err(map_err)?;
        }
        if flags & 4 != 0 {
            r.take(16).map_err(map_err)?;
        }
        if flags & 16 != 0 {
            r.take(4).map_err(map_err)?;
        }
        let name = strings
            .get(sid as usize)
            .ok_or_else(|| format!("{prop}: object string id {sid} out of range"))?;
        names.insert(name.clone());
    }
    let removed_count = r.u32().map_err(map_err)?;
    for _ in 0..removed_count {
        let _ = r.u32().map_err(map_err)?;
    }
    if sections & 1 != 0 {
        let entity_count = r.u32().map_err(map_err)?;
        for _ in 0..entity_count {
            let _name = r.u32().map_err(map_err)?;
            let _kind = r.u8().map_err(map_err)?;
            let _parent = r.u32().map_err(map_err)?;
            let collections = r.u32().map_err(map_err)?;
            for _ in 0..collections {
                let _ = r.u32().map_err(map_err)?;
            }
        }
    }
    if sections & 128 != 0 {
        let _ = r.u32().map_err(map_err)?;
    }
    if sections & 256 != 0 {
        let _ = r.u64().map_err(map_err)?;
    }
    let meshes = r.u32().map_err(map_err)?;
    let meta_len = body.len() - r.remaining();
    let mut pos = meta_len;
    let mut hashes_ok = true;
    for index in 0..meshes {
        if pos + 36 > body.len() {
            return Err(format!("{prop}: mesh descriptor {index} truncated"));
        }
        let hash = &body[pos..pos + 32];
        let len = u32::from_le_bytes(
            body[pos + 32..pos + 36]
                .try_into()
                .map_err(|_| format!("{prop}: mesh length bytes"))?,
        ) as usize;
        pos += 36;
        if pos + len > body.len() {
            return Err(format!("{prop}: mesh payload {index} truncated"));
        }
        let raw = &body[pos..pos + len];
        pos += len;
        if &blake3::hash(raw).as_bytes()[..] != hash {
            hashes_ok = false;
        }
    }
    if pos != body.len() {
        return Err(format!("{prop}: {} trailing bytes in BKU1 scene", body.len() - pos));
    }
    Ok((names, hashes_ok))
}

fn writer_restore(socket: &Path, token: Option<String>, prop: &str) -> Result<(), String> {
    let mut c = Client::connect(socket, token).map_err(|e| format!("{prop}: connect: {}", e.message))?;
    for i in 0usize..16 {
        let name = if i.is_multiple_of(2) { "stateA" } else { "stateB" };
        let reply = c
            .call("snapshot.restore", json!({"name": name}))
            .map_err(|e| format!("{prop}: restore transport: {}", e.message))?;
        let result = reply
            .expect_ok(prop)
            .map_err(|e| format!("{prop}: restore {name}: {}", e.message))?;
        if result["name"] != json!(name) {
            return Err(format!("{prop}: restore returned {} for {name}", result["name"]));
        }
    }
    Ok(())
}

fn writer_program(socket: &Path, token: Option<String>, prop: &str) -> Result<(), String> {
    let mut c = Client::connect(socket, token).map_err(|e| format!("{prop}: connect: {}", e.message))?;
    for i in 0..12 {
        let r = format!("0.{}", 1 + (i % 8));
        let reply = c
            .call(
                "program.run",
                json!({
                    "code": BLOOD_LIVE_MAT,
                    "args": [format!("name=Live{i}"), format!("r={r}")],
                    "include_qa": false
                }),
            )
            .map_err(|e| format!("{prop}: program.run transport: {}", e.message))?;
        reply
            .expect_ok(prop)
            .map_err(|e| format!("{prop}: program.run failed: {}", e.message))?;
    }
    Ok(())
}

fn reader_mixed(
    socket: &Path,
    token: Option<String>,
    session: &str,
    prop: &str,
) -> Result<(), String> {
    let mut c = Client::connect(socket, token.clone()).map_err(|e| format!("{prop}: connect: {}", e.message))?;
    for i in 0..18 {
        match i % 3 {
            0 => {
                let reply = c
                    .call("scene.inspect", json!({"type_filter": ["MESH"], "limit": 100}))
                    .map_err(|e| format!("{prop}: inspect transport: {}", e.message))?;
                let value = reply
                    .expect_ok(prop)
                    .map_err(|e| format!("{prop}: inspect: {}", e.message))?;
                let names = row_object_names(prop, &value)?;
                check_snapshot_object_set(&names, prop)?;
            }
            1 => {
                let reply = c
                    .call("session.info", json!({}))
                    .map_err(|e| format!("{prop}: info transport: {}", e.message))?;
                let value = reply
                    .expect_ok(prop)
                    .map_err(|e| format!("{prop}: info: {}", e.message))?;
                let current = value["current_snapshot"]
                    .as_str()
                    .ok_or_else(|| format!("{prop}: session.info current_snapshot: {value}"))?;
                if current != "stateA" && current != "stateB" {
                    return Err(format!("{prop}: impossible current snapshot {current}"));
                }
                if value["snapshots_count"] != json!(2) {
                    return Err(format!("{prop}: snapshots_count changed during reads: {value}"));
                }
            }
            _ => {
                let mut b = Bku1Client::connect(socket, None)
                    .map_err(|e| format!("{prop}: BKU1 connect: {e:#}"))?;
                let mut writer = Bku1Writer::new();
                writer.str(session);
                let payload = writer.finish();
                b.send(0x03, 1, token.as_deref(), &payload)
                    .map_err(|e| format!("{prop}: BKU1 send: {e:#}"))?;
                let frame = b
                    .recv()
                    .map_err(|e| format!("{prop}: BKU1 recv: {e:#}"))?
                    .ok_or_else(|| format!("{prop}: BKU1 EOF"))?;
                if frame.op == 0x80 {
                    let mut r = Bku1Reader::new(&frame.body);
                    let code = r.str().unwrap_or_default();
                    let message = r.str().unwrap_or_default();
                    return Err(format!("{prop}: BKU1 error {code}: {message}"));
                }
                if frame.op != 0x83 {
                    return Err(format!("{prop}: unexpected BKU1 op 0x{:02x}", frame.op));
                }
                let (names, hashes_ok) = parse_bku1_scene(prop, &frame.body)?;
                check_snapshot_object_set(&names, prop)?;
                if !hashes_ok {
                    return Err(format!("{prop}: BKU1 mesh hash does not match blake3(bytes)"));
                }
            }
        }
    }
    Ok(())
}

/// P-BB-04-13: concurrent snapshot.restore (alternating two snapshot states) and program.run
/// writers with scene.inspect, session.info and BKU1 SceneSnapshot readers: every reply is ok
/// (never INTERNAL_ERROR), every reader observes exactly one complete state (never torn,
/// partial or mixed), and BKU1 mesh payload hashes equal blake3(bytes).
#[test]
fn p_bb_04_13_concurrent_read_write_snapshot_consistency() {
    let prop = "P-BB-04-13";
    let sb = Sandbox::new("t04-concurrent").expect("sandbox");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::direct("s13")).expect("daemon");
    {
        let mut c = daemon.client().expect("client");
        rpc_call(&mut c, "session.reset", json!({"clear_snapshots": true}), prop);
        program_run(&mut c, BLOOD_CONCURRENT_A, &[], prop)
            .unwrap_or_else(|e| panic!("{prop}: stateA program: {e}"));
        rpc_call(&mut c, "snapshot.save", json!({"name": "stateA"}), prop);
        rpc_call(&mut c, "session.reset", json!({"clear_snapshots": false}), prop);
        program_run(&mut c, BLOOD_CONCURRENT_B, &[], prop)
            .unwrap_or_else(|e| panic!("{prop}: stateB program: {e}"));
        rpc_call(&mut c, "snapshot.save", json!({"name": "stateB"}), prop);
    }
    let socket = daemon.socket().to_path_buf();
    let token = daemon.token().map(str::to_owned);
    let results = std::thread::scope(|scope| {
        let h1 = scope.spawn(|| writer_restore(&socket, token.clone(), prop));
        let h2 = scope.spawn(|| writer_program(&socket, token.clone(), prop));
        let h3 = scope.spawn(|| reader_mixed(&socket, token.clone(), "s13", prop));
        let h4 = scope.spawn(|| reader_mixed(&socket, token.clone(), "s13", prop));
        vec![
            h1.join().expect("join writer_restore"),
            h2.join().expect("join writer_program"),
            h3.join().expect("join reader1"),
            h4.join().expect("join reader2"),
        ]
    });
    for result in results {
        if let Err(message) = result {
            panic!("{prop}: {message}");
        }
    }

    // After the race the session is in one coherent snapshot state and restores cleanly.
    let mut c = daemon.client().expect("client");
    let info = rpc_call(&mut c, "session.info", json!({}), prop);
    let current = info["current_snapshot"].as_str().expect("current_snapshot");
    assert!(
        current == "stateA" || current == "stateB",
        "{prop}: post-race current_snapshot {current}"
    );
    rpc_call(&mut c, "snapshot.restore", json!({"name": "stateA"}), prop);
    let diff = rpc_call(&mut c, "snapshot.diff", json!({}), prop);
    assert_diff_empty(prop, &diff);
    let inspect = rpc_call(&mut c, "scene.inspect", json!({"type_filter": ["MESH"], "limit": 100}), prop);
    let names = row_object_names(prop, &inspect).expect("inspect names");
    assert_eq!(
        names,
        ["Alpha1", "Alpha2"]
            .iter()
            .map(|s| (*s).to_string())
            .collect::<BTreeSet<_>>(),
        "{prop}: restored stateA object set"
    );
    daemon.finish().expect("finish daemon");
}

// ---------------------------------------------------------------------------
// Atomic rollback leaving snapshot history intact
// ---------------------------------------------------------------------------

/// P-BB-04-1 / P-BB-04-7: a Blood program that fails after mutating rolls back the scene and
/// leaves the dirty flag, snapshot rows, current snapshot and blob bytes intact; restoring the
/// snapshot afterwards returns the pre-edit scene and digest.
#[test]
fn p_bb_04_1_failed_program_rolls_back_and_keeps_snapshot_history() {
    let prop = "P-BB-04-1";
    let sb = Sandbox::new("t04-rollback-prog").expect("sandbox");
    let cli = Cli::new(&sb, "s16");
    cli.reset(true, prop);
    cli.blood(BLOOD_BASE, &[], prop);
    let base = cli.call("snapshot.save", &json!({"name": "base", "note": "clean"}), prop);
    let mid = cli.call("snapshot.save", &json!({"name": "mid"}), prop);
    let base_path = PathBuf::from(base["path"].as_str().expect("path"));
    let mid_path = PathBuf::from(mid["path"].as_str().expect("path"));
    let base_blob = fs::read(&base_path).expect("read base blob");
    let mid_blob = fs::read(&mid_path).expect("read mid blob");
    let digest_clean = cli.digest(prop);

    cli.blood(BLOOD_EDIT, &[("op", "move"), ("name", "A"), ("x", "4.0")], prop);
    let digest_edited = cli.digest(prop);
    assert_ne!(digest_edited, digest_clean, "{prop}: edit changed digest");

    // The failing program creates Temp and then fails resolving a missing object.
    cli.blood_err(BLOOD_FAIL, &[], prop);
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["dirty"], json!(true), "{prop}: failed program keeps dirty");
    assert_eq!(info["current_snapshot"], json!("mid"), "{prop}: current snapshot intact");
    assert_eq!(info["snapshots_count"], json!(2), "{prop}: snapshot count intact");
    assert_eq!(
        info["snapshots"][0]["name"],
        json!("base"),
        "{prop}: order intact"
    );
    assert_eq!(
        info["snapshots"][1]["name"],
        json!("mid"),
        "{prop}: order intact"
    );
    assert_eq!(cli.digest(prop), digest_edited, "{prop}: failed program rolled back Temp");
    assert_eq!(fs::read(&base_path).expect("base blob"), base_blob, "{prop}: base blob intact");
    assert_eq!(fs::read(&mid_path).expect("mid blob"), mid_blob, "{prop}: mid blob intact");

    let diff = cli.call("snapshot.diff", &json!({"name": "base"}), prop);
    assert_diff_schema(prop, &diff);
    assert_eq!(
        string_list(prop, &diff["objects"]["changed"]),
        vec!["A"],
        "{prop}: only the successful move is visible"
    );
    assert!(
        string_list(prop, &diff["objects"]["added"]).is_empty(),
        "{prop}: rolled-back Temp must not appear in diff: {diff}"
    );
    assert_eq!(diff["summary"]["changed"].as_u64(), Some(1), "{prop}: one changed object");

    // Restoring base returns the clean scene and clears dirty; history remains intact.
    cli.call("snapshot.restore", &json!({"name": "base"}), prop);
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["dirty"], json!(false), "{prop}: restore clears dirty");
    assert_eq!(info["current_snapshot"], json!("base"), "{prop}: current is base");
    assert_eq!(info["snapshots_count"], json!(2), "{prop}: both snapshots remain");
    assert_eq!(cli.digest(prop), digest_clean, "{prop}: base digest restored");
    assert_diff_empty(prop, &cli.call("snapshot.diff", &json!({}), prop));

    // A failing program on a clean scene leaves dirty false and the digest unchanged.
    cli.blood_err(BLOOD_FAIL, &[], prop);
    let info = cli.call("session.info", &json!({}), prop);
    assert_eq!(info["dirty"], json!(false), "{prop}: failed program must not dirty a clean scene");
    assert_eq!(cli.digest(prop), digest_clean, "{prop}: failed program on clean scene");
}

// ---------------------------------------------------------------------------
// Legacy .blend fixture (32-bit / big-endian) builder
// ---------------------------------------------------------------------------

fn old_format_blend(pointer_size: usize, big_endian: bool) -> Vec<u8> {
    let u16b = |v: u16| {
        if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    };
    let u32b = |v: u32| {
        if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    };
    let pad = |bytes: &mut Vec<u8>| bytes.resize(bytes.len().next_multiple_of(4), 0);
    let mut dna = b"SDNANAME".to_vec();
    dna.extend_from_slice(&u32b(1));
    dna.extend_from_slice(b"value\0");
    pad(&mut dna);
    dna.extend_from_slice(b"TYPE");
    dna.extend_from_slice(&u32b(2));
    dna.extend_from_slice(b"int\0Thing\0");
    pad(&mut dna);
    dna.extend_from_slice(b"TLEN");
    dna.extend_from_slice(&u16b(4));
    dna.extend_from_slice(&u16b(4));
    pad(&mut dna);
    dna.extend_from_slice(b"STRC");
    dna.extend_from_slice(&u32b(1));
    for value in [1u16, 1, 0, 0] {
        dna.extend_from_slice(&u16b(value));
    }
    let block = |code: &[u8; 4], payload: &[u8]| {
        let mut out = code.to_vec();
        out.extend_from_slice(&u32b(payload.len() as u32));
        out.resize(out.len() + pointer_size, 0);
        out.extend_from_slice(&u32b(0));
        out.extend_from_slice(&u32b(1));
        out.extend_from_slice(payload);
        out
    };
    let mut file = b"BLENDER".to_vec();
    file.push(if pointer_size == 4 { b'_' } else { b'-' });
    file.push(if big_endian { b'V' } else { b'v' });
    file.extend_from_slice(b"300");
    file.extend(block(b"DNA1", &dna));
    file.extend(block(b"ENDB", &[]));
    file
}

// ---------------------------------------------------------------------------
// P-BB-04-14: GPU snapshot restore render parity
// ---------------------------------------------------------------------------

/// P-BB-04-14: rendering a tiny scene, editing it, snapshot.restore and rendering again gives
/// the same pixels on GPU.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_04_14_snapshot_restore_render_parity() {
    let prop = "P-BB-04-14";
    ba_tear_bb::require_gpu(prop);
    let sb = Sandbox::new_gpu("t04-gpu").expect("gpu sandbox");
    let cli = Cli::new(&sb, "gpu14");
    cli.reset(true, prop);
    cli.blood(BLOOD_GPU, &[], prop);
    cli.call("snapshot.save", &json!({"name": "base"}), prop);

    let before_png = sb.path("before.png");
    let after_png = sb.path("after.png");
    let before_s = before_png.to_string_lossy().into_owned();
    let after_s = after_png.to_string_lossy().into_owned();
    let render_args = |out: &str| -> Vec<String> {
        vec![
            "--render".into(),
            out.into(),
            "--size".into(),
            "48x48".into(),
            "--spp".into(),
            "1".into(),
            "--device".into(),
            "GPU".into(),
            "--no-denoise".into(),
        ]
    };
    let args_before = render_args(&before_s);
    let refs_before: Vec<&str> = args_before.iter().map(String::as_str).collect();
    let out = sb
        .run_blood("gpu14", BLOOD_NOP, &refs_before)
        .expect("render baseline");
    out.assert_ok(prop);
    assert!(before_png.is_file(), "{prop}: baseline render exists");

    cli.blood(BLOOD_EDIT, &[("op", "move"), ("name", "A"), ("x", "2.5")], prop);
    cli.blood(BLOOD_EDIT, &[("op", "mat_rough"), ("name", "Red"), ("r", "0.9")], prop);
    cli.call("snapshot.restore", &json!({"name": "base"}), prop);

    let args_after = render_args(&after_s);
    let refs_after: Vec<&str> = args_after.iter().map(String::as_str).collect();
    let out = sb
        .run_blood("gpu14", BLOOD_NOP, &refs_after)
        .expect("render after restore");
    out.assert_ok(prop);
    assert!(after_png.is_file(), "{prop}: restored render exists");

    let a = read_image(&before_png).expect("decode baseline png");
    let b = read_image(&after_png).expect("decode restored png");
    assert_eq!((a.width, a.height), (b.width, b.height), "{prop}: dimensions match");
    assert!(a.non_black_frac > 0.01, "{prop}: baseline render is not blank");
    let diff = image_diff(&a, &b).expect("image diff");
    assert!(
        diff.rmse <= 0.5,
        "{prop}: restored render diverged: rmse={} max={} changed={}",
        diff.rmse,
        diff.max_err,
        diff.changed_frac
    );
}
