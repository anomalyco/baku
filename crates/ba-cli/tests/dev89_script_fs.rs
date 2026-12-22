//! Cold `ba script` sessions expose the confined `fs` global like the daemon:
//! the same path rules, byte API and transactional rollback on a failed run.

use serde_json::Value;
use std::path::Path;
use std::process::{Command, Output};

fn ba(dir: &Path, runtime: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ba"))
        .args(args)
        .current_dir(dir)
        .env("HOME", runtime)
        .env("USERPROFILE", runtime)
        .env("BAKU_CONFIG", runtime.join("config.json"))
        .env("BAKU_GPU", "0")
        .env("BAKU_RUNTIME_DIR", runtime)
        .env_remove("BAKU_SCRIPT_MODULE_PATHS")
        .output()
        .unwrap()
}

fn result_of(value: &Value) -> &Value {
    value
        .get("result")
        .and_then(|r| r.get("result"))
        .or_else(|| value.get("result"))
        .unwrap_or(value)
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

#[test]
fn fresh_cold_script_has_fs_with_daemon_api() {
    let base = ba_test_support::test_root().join(format!("ba-dev89-fs-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let (root, runtime) = (base.join("root"), base.join("rt"));
    for dir in [&root, &runtime] {
        std::fs::create_dir_all(dir).unwrap();
    }
    std::fs::write(
        root.join("t.js"),
        r#"
return {
  typeof_fs: typeof fs,
  is_object: typeof fs === "object",
  write: fs.write("sub/a.txt", "hello"),
  read: fs.read("sub/a.txt"),
  exists: fs.exists("sub/a.txt"),
  missing: fs.exists("nope.txt"),
  list_root: fs.list(),
  list_sub: fs.list("sub"),
  stat_file: fs.stat("sub/a.txt"),
  stat_dir: fs.stat("sub"),
  bytes_write: fs.write_bytes("sub/b.bin", new Uint8Array([1, 2, 3, 4, 5])),
  bytes_all: Array.from(fs.read_bytes("sub/b.bin")),
  bytes_range: Array.from(fs.read_bytes("sub/b.bin", {offset: 1, length: 3})),
  bytes_array: (() => { const input = [7, 8, 9]; fs.write_bytes("sub/c.bin", input); return Array.from(fs.read_bytes("sub/c.bin")); })(),
  typed: fs.read_bytes("sub/b.bin") instanceof Uint8Array,
};
"#,
    )
    .unwrap();

    let out = ba(
        &root,
        &runtime,
        &["--session", "fresh1", "script", "t.js", "--root", "."],
    );
    assert!(out.status.success(), "{}", text(&out));
    let value: Value = serde_json::from_slice(&out.stdout).unwrap();
    let result = result_of(&value);
    let root = std::fs::canonicalize(&root).unwrap();
    assert_eq!(result["typeof_fs"], "object");
    assert_eq!(result["is_object"], true);
    assert_eq!(
        result["write"],
        root.join("sub/a.txt").to_string_lossy().as_ref()
    );
    assert_eq!(result["read"], "hello");
    assert_eq!(result["exists"], true);
    assert_eq!(result["missing"], false);
    assert_eq!(result["list_root"], serde_json::json!(["sub/", "t.js"]));
    assert_eq!(result["list_sub"], serde_json::json!(["a.txt"]));
    assert_eq!(
        result["stat_file"]["path"],
        root.join("sub/a.txt").to_string_lossy().as_ref()
    );
    assert_eq!(result["stat_file"]["kind"], "file");
    assert_eq!(result["stat_file"]["bytes"], 5);
    assert!(result["stat_file"]["modified_at"].as_f64().is_some());
    assert_eq!(
        result["stat_dir"]["path"],
        root.join("sub").to_string_lossy().as_ref()
    );
    assert_eq!(result["stat_dir"]["kind"], "dir");
    assert_eq!(result["stat_dir"]["bytes"], Value::Null);
    assert_eq!(
        result["bytes_write"],
        root.join("sub/b.bin").to_string_lossy().as_ref()
    );
    assert_eq!(result["bytes_all"], serde_json::json!([1, 2, 3, 4, 5]));
    assert_eq!(result["bytes_range"], serde_json::json!([2, 3, 4]));
    assert_eq!(result["bytes_array"], serde_json::json!([7, 8, 9]));
    assert_eq!(result["typed"], true);
    assert_eq!(
        std::fs::read(root.join("sub/b.bin")).unwrap(),
        vec![1, 2, 3, 4, 5]
    );

    // Without --root the global exists, but every access names the missing confinement.
    std::fs::write(root.join("t.js"), "return typeof fs;").unwrap();
    let out = ba(&root, &runtime, &["--session", "fresh2", "script", "t.js"]);
    assert!(out.status.success(), "{}", text(&out));
    let value: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(result_of(&value), "object");

    std::fs::write(root.join("t.js"), r#"fs.read("x.txt");"#).unwrap();
    let out = ba(&root, &runtime, &["--session", "fresh3", "script", "t.js"]);
    assert!(!out.status.success(), "{}", text(&out));
    let all = text(&out);
    assert!(all.contains("no root"), "{all}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn fs_confinement_and_failed_run_roll_back_writes() {
    let base =
        ba_test_support::test_root().join(format!("ba-dev89-rollback-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let (root, runtime) = (base.join("root"), base.join("rt"));
    for dir in [&root, &runtime] {
        std::fs::create_dir_all(dir).unwrap();
    }
    std::fs::write(base.join("outside.txt"), "outside").unwrap();
    std::fs::write(root.join("kept.txt"), "before").unwrap();
    std::fs::write(
        root.join("t.js"),
        r#"
let deniedWrite = false;
let deniedRead = false;
let extDenied = false;
try { fs.write("../outside.txt", "bad"); } catch (e) { deniedWrite = true; }
try { fs.read("../outside.txt"); } catch (e) { deniedRead = true; }
try { fs.write(".baku/extensions/x.js", "bad"); } catch (e) { extDenied = true; }
if (!deniedWrite) throw new Error("escape write was not refused");
if (!deniedRead) throw new Error("escape read was not refused");
if (!extDenied) throw new Error("extension store write was not refused");
fs.write("kept.txt", "after");
fs.write("made/new.txt", "new");
fs.write_bytes("made/deep.bin", new Uint8Array([9, 8, 7]));
throw new Error("boom after fs writes");
"#,
    )
    .unwrap();

    let out = ba(
        &root,
        &runtime,
        &["--session", "fresh1", "script", "t.js", "--root", "."],
    );
    assert!(!out.status.success(), "{}", text(&out));
    let all = text(&out);
    assert!(all.contains("boom after fs writes"), "{all}");
    assert_eq!(
        std::fs::read_to_string(base.join("outside.txt")).unwrap(),
        "outside"
    );
    assert_eq!(
        std::fs::read_to_string(root.join("kept.txt")).unwrap(),
        "before"
    );
    assert!(!root.join("made").exists());
    assert!(!root.join(".baku").exists());

    // A read-only module path is readable but not writable.
    let modules = base.join("modules");
    std::fs::create_dir_all(modules.join("extra")).unwrap();
    std::fs::write(modules.join("extra/data.txt"), "module").unwrap();
    let module_file = modules.join("extra/data.txt");
    std::fs::write(
        root.join("t.js"),
        format!(
            r#"
const read = fs.read("extra/data.txt");
let writeDenied = false;
try {{ fs.write({}, "bad"); }} catch (e) {{ writeDenied = true; }}
return [read, writeDenied];
"#,
            serde_json::to_string(&module_file.to_string_lossy()).unwrap()
        ),
    )
    .unwrap();
    let out = ba(
        &root,
        &runtime,
        &[
            "--session",
            "fresh1",
            "script",
            "t.js",
            "--root",
            ".",
            "--module_paths",
            modules.to_str().unwrap(),
        ],
    );
    assert!(out.status.success(), "{}", text(&out));
    let value: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(result_of(&value), &serde_json::json!(["module", true]));

    let _ = std::fs::remove_dir_all(&base);
}
