//! CLI integration tests for `ba extension <install|list|describe|verify|remove>`
//! and `ba mcp --extensions <dir>`.

use ba_ext::archive::write_tar_bytes;
use ba_ext::{blake3_hex, build_integrity_table};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ba-cli-ext-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn ba_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ba")
}

fn run_ba(args: &[&str]) -> (i32, Value) {
    let out = Command::new(ba_bin())
        .args(args)
        .output()
        .expect("spawn ba");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let text = if !stdout.trim().is_empty() {
        stdout.trim()
    } else {
        stderr.trim()
    };
    let val: Value = serde_json::from_str(text).unwrap_or_else(|e| {
        panic!("non-JSON output (exit {code}): {e}\nstdout={stdout}\nstderr={stderr}")
    });
    (code, val)
}

fn sample_pkg(id: &str, op: &str, tag: &str) -> BTreeMap<String, Vec<u8>> {
    let mut files = BTreeMap::new();
    files.insert(
        "esm/index.js".into(),
        b"export async function run(ctx) { return { ok: true, phase: ctx.phase }; }\n".to_vec(),
    );
    files.insert(
        "schemas/op.json".into(),
        serde_json::to_vec(&json!({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "additionalProperties": false
        }))
        .unwrap(),
    );
    let integrity = build_integrity_table(&files).unwrap();
    files.insert(
        "integrity.json".into(),
        serde_json::to_vec(&integrity).unwrap(),
    );
    let manifest = json!({
        "schema": "baku.extension/1",
        "id": id,
        "version": "1.0.0",
        "summary": format!("CLI test extension {id}."),
        "keywords": ["cli", "sample", tag],
        "tags": [tag],
        "capabilities": [op],
        "cards": {
            op: {
                "cap": op,
                "usage": format!("Run {op} action."),
                "example": {"name": "demo"}
            }
        },
        "runtime": {"abi": "baku.ps-esm/1", "blender": "5.3"},
        "operations": {
            op: {
                "entry": "esm/index.js#run",
                "schema": "schemas/op.json",
                "effects": ["scene"]
            }
        }
    });
    files.insert(
        "extension.json".into(),
        serde_json::to_vec(&manifest).unwrap(),
    );
    files
}

#[test]
fn cli_extension_install_list_describe_verify_remove_and_mcp_stdio() {
    let tmp = TempDir::new("cli");
    let proj = tmp.path().join("project");
    fs::create_dir_all(&proj).unwrap();
    let proj_s = proj.to_str().unwrap();

    // 1. Install from directory.
    let pkg_dir = tmp.path().join("pkg1");
    let files1 = sample_pkg("acme.cam", "cam.orbit", "camera");
    for (rel, bytes) in &files1 {
        let p = pkg_dir.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, bytes).unwrap();
    }
    let (code, inst1) = run_ba(&[
        "extension",
        "install",
        pkg_dir.to_str().unwrap(),
        "--project",
        proj_s,
    ]);
    assert_eq!(code, 0, "{inst1}");
    assert_eq!(inst1["id"], "acme.cam");
    assert_eq!(inst1["generation"], 1);

    // 2. Install from .tar archive.
    let files2 = sample_pkg("acme.light", "light.rig", "lighting");
    let tar_path = tmp.path().join("acme.light.tar");
    fs::write(&tar_path, write_tar_bytes(&files2).unwrap()).unwrap();
    let (code, inst2) = run_ba(&[
        "extension",
        "install",
        tar_path.to_str().unwrap(),
        "--project",
        proj_s,
    ]);
    assert_eq!(code, 0, "{inst2}");
    assert_eq!(inst2["id"], "acme.light");
    assert_eq!(inst2["generation"], 2);

    // 3. An explicitly empty query still fails with QUERY_REQUIRED (exit 2).
    let (code, inventory) = run_ba(&["ext", "list", "--project", proj_s]);
    assert_eq!(code, 0);
    assert!(
        inventory["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["origin"] == "default" && i["enabled"] == true)
    );
    let (code, no_q) = run_ba(&["extension", "list", "--project", proj_s, "--query", ""]);
    assert_eq!(code, 2, "{no_q}");
    assert_eq!(no_q["error"]["code"], "QUERY_REQUIRED");

    // 4. `ba extension list --query ... --limit 3` returns ranked card.
    let (code, listed) = run_ba(&[
        "extension",
        "list",
        "--query",
        "tag:camera",
        "--limit",
        "3",
        "--project",
        proj_s,
    ]);
    assert_eq!(code, 0, "{listed}");
    assert_eq!(listed["items"].as_array().unwrap().len(), 1);
    assert_eq!(listed["items"][0]["id"], "acme.cam");
    let sel = listed["items"][0]["module"].as_str().unwrap().to_string();

    // 5. `ba extension describe` by selector with --full.
    let (code, desc) = run_ba(&["extension", "describe", &sel, "--full", "--project", proj_s]);
    assert_eq!(code, 0, "{desc}");
    assert_eq!(desc["id"], "acme.cam");
    assert!(desc["schema"]["properties"]["name"].is_object());

    // 6. `ba extension verify` passes, then detects tampering fail-closed.
    let (code, ver) = run_ba(&["extension", "verify", "--project", proj_s]);
    assert_eq!(code, 0, "{ver}");
    assert_eq!(ver["ok"], true);
    assert_eq!(ver["extensions_verified"], 2);

    let b3 = blake3_hex(&files1["esm/index.js"]);
    let blob = proj.join(".baku/extensions/blobs").join(&b3[..2]).join(&b3);
    let orig = fs::read(&blob).unwrap();
    let mut bad = orig.clone();
    bad[0] ^= 0x55;
    fs::write(&blob, &bad).unwrap();
    let (code, bad_ver) = run_ba(&["extension", "verify", "--project", proj_s]);
    assert_ne!(code, 0, "{bad_ver}");
    assert_eq!(bad_ver["error"]["code"], "HASH_MISMATCH");
    fs::write(&blob, &orig).unwrap();

    // 7. `ba mcp --extensions <proj>` serves ba_describe {topic:"extensions",query} over stdio.
    let mut child = Command::new(ba_bin())
        .args(["mcp", "--extensions", proj_s])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn ba mcp");
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ba_describe","arguments":{"topic":"extensions","query":"tag:lighting"}}})
        )
        .unwrap();
    }
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let lines: Vec<Value> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[1]["result"]["isError"], false);
    assert_eq!(
        lines[1]["result"]["structuredContent"]["items"][0]["id"],
        "acme.light"
    );

    // 8. `ba extension remove <id>` removes cleanly.
    let (code, rem) = run_ba(&["extension", "remove", "acme.cam", "--project", proj_s]);
    assert_eq!(code, 0, "{rem}");
    assert_eq!(rem["removed"], "acme.cam");
    let (code, after) = run_ba(&[
        "extension",
        "list",
        "--query",
        "tag:camera",
        "--project",
        proj_s,
    ]);
    assert_eq!(code, 0, "{after}");
    assert!(after["items"].as_array().unwrap().is_empty());
}

#[test]
fn cli_mcp_extensions_propagates_to_preexisting_daemon() {
    let tmp = TempDir::new("preexisting-daemon");
    let proj = tmp.path().join("project");
    let runtime = tmp.path().join("runtime");
    fs::create_dir_all(&proj).unwrap();
    fs::create_dir_all(&runtime).unwrap();
    let proj_s = proj.to_str().unwrap();
    let runtime_s = runtime.to_str().unwrap();
    let session_name = format!("ext-pre-{}", std::process::id());

    // 1. Install an extension into `proj`.
    let pkg_dir = tmp.path().join("pkg");
    let files = sample_pkg("acme.ping", "ping.run", "ping");
    for (rel, bytes) in &files {
        let p = pkg_dir.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, bytes).unwrap();
    }
    let (code, inst) = run_ba(&[
        "extension",
        "install",
        pkg_dir.to_str().unwrap(),
        "--project",
        proj_s,
    ]);
    assert_eq!(code, 0, "{inst}");

    // 2. Start a daemon WITHOUT BAKU_EXTENSIONS / BAKU_EXTENSIONS_PROJECT in its env!
    let start = Command::new(ba_bin())
        .env_remove("BAKU_EXTENSIONS")
        .env_remove("BAKU_EXTENSIONS_PROJECT")
        .env("BAKU_GPU", "0")
        .args([
            "--runtime-dir",
            runtime_s,
            "--session",
            &session_name,
            "daemon",
            "start",
        ])
        .output()
        .expect("start daemon");
    assert!(
        start.status.success(),
        "daemon start failed: {}",
        String::from_utf8_lossy(&start.stderr)
    );

    // 3. Connect `ba mcp --extensions <proj>` to that ALREADY-RUNNING daemon, search via
    //    `ba_describe`, and invoke `script_run` using `ba.extensions.use`!
    let mut child = Command::new(ba_bin())
        .env_remove("BAKU_EXTENSIONS")
        .env_remove("BAKU_EXTENSIONS_PROJECT")
        .env("BAKU_GPU", "0")
        .args([
            "--runtime-dir",
            runtime_s,
            "--session",
            &session_name,
            "mcp",
            "--extensions",
            proj_s,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ba mcp");
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ba_describe","arguments":{"topic":"extensions","query":"tag:ping"}}})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"script_run","arguments":{"code":"const hit = ba.extensions.list({query: 'tag:ping'}).items[0]; return await ba.extensions.use({module: hit.module, input: {name: 'ok'}});"}}})
        )
        .unwrap();
    }
    let output = child.wait_with_output().unwrap();

    // Always stop the daemon cleanly.
    let _ = Command::new(ba_bin())
        .args([
            "--runtime-dir",
            runtime_s,
            "--session",
            &session_name,
            "daemon",
            "stop",
        ])
        .output();

    assert!(
        output.status.success(),
        "ba mcp exited non-zero: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let lines: Vec<Value> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(
        lines.len(),
        3,
        "stdout={}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert_eq!(lines[1]["result"]["isError"], false, "{}", lines[1]);
    assert!(
        lines[1]["result"]["structuredContent"]["notice"]
            .as_str()
            .is_some_and(|n| n.contains("Untrusted")),
        "missing untrusted-data notice: {}",
        lines[1]
    );
    assert_eq!(
        lines[2]["result"]["isError"], false,
        "script_run on pre-existing daemon failed: {}",
        lines[2]
    );
    assert_eq!(
        lines[2]["result"]["structuredContent"]["result"]["output"]["ok"], true,
        "{}",
        lines[2]
    );
}

#[test]
fn cli_mcp_extensions_does_not_leak_to_other_clients_on_same_daemon() {
    let tmp = TempDir::new("no-env-leak");
    let proj = tmp.path().join("project");
    let runtime = tmp.path().join("runtime");
    fs::create_dir_all(&proj).unwrap();
    fs::create_dir_all(&runtime).unwrap();
    let proj_s = proj.to_str().unwrap();
    let runtime_s = runtime.to_str().unwrap();
    let session_name = format!("ext-noleak-{}", std::process::id());

    // 1. Install extension into `proj`.
    let pkg_dir = tmp.path().join("pkg");
    let files = sample_pkg("acme.secret", "secret.run", "secret");
    for (rel, bytes) in &files {
        let p = pkg_dir.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, bytes).unwrap();
    }
    let (code, inst) = run_ba(&[
        "extension",
        "install",
        pkg_dir.to_str().unwrap(),
        "--project",
        proj_s,
    ]);
    assert_eq!(code, 0, "{inst}");

    // 2. Client A runs `ba mcp --extensions <proj>` on a brand-new session (Client A's MCP
    //    spawns the daemon!). Start the daemon via Client A's script_run, keep it alive by
    //    attaching an external daemon start or using a second concurrent client before Client A exits.
    let mut client_a = Command::new(ba_bin())
        .env_remove("BAKU_EXTENSIONS")
        .env_remove("BAKU_EXTENSIONS_PROJECT")
        .env("BAKU_GPU", "0")
        .args([
            "--runtime-dir",
            runtime_s,
            "--session",
            &session_name,
            "mcp",
            "--extensions",
            proj_s,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn client A");

    use std::io::{BufRead, BufReader};
    let mut a_in = client_a.stdin.take().unwrap();
    let mut a_out = BufReader::new(client_a.stdout.take().unwrap());
    let mut send_recv = |line: Value| -> Value {
        writeln!(a_in, "{line}").unwrap();
        a_in.flush().unwrap();
        let mut buf = String::new();
        a_out.read_line(&mut buf).unwrap();
        serde_json::from_str(&buf).unwrap()
    };

    let _ = send_recv(json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}));
    let search_a = send_recv(json!({
        "jsonrpc":"2.0","id":2,"method":"tools/call",
        "params":{"name":"ba_describe","arguments":{"topic":"extensions","query":"tag:secret"}}
    }));
    assert_eq!(search_a["result"]["isError"], false, "{search_a}");
    let sel = search_a["result"]["structuredContent"]["items"][0]["module"]
        .as_str()
        .unwrap()
        .to_string();
    let run_a = send_recv(json!({
        "jsonrpc":"2.0","id":3,"method":"tools/call",
        "params":{"name":"script_run","arguments":{"code":"return await ba.extensions.use(params);","params":{"module":sel,"input":{"name":"fromA"}}}}
    }));
    assert_eq!(run_a["result"]["isError"], false, "{run_a}");
    assert_eq!(
        run_a["result"]["structuredContent"]["result"]["output"]["ok"],
        true
    );

    // 3. While Client A's spawned daemon is running, Client B connects to the SAME session
    //    WITHOUT `--extensions` and WITHOUT `BAKU_EXTENSIONS*`. Client B MUST NOT inherit Client A's binding!
    let mut client_b = Command::new(ba_bin())
        .env_remove("BAKU_EXTENSIONS")
        .env_remove("BAKU_EXTENSIONS_PROJECT")
        .env("BAKU_GPU", "0")
        .args([
            "--runtime-dir",
            runtime_s,
            "--session",
            &session_name,
            "mcp",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn client B");
    {
        let b_in = client_b.stdin.as_mut().unwrap();
        writeln!(
            b_in,
            "{}",
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})
        )
        .unwrap();
        writeln!(
            b_in,
            "{}",
            json!({
                "jsonrpc":"2.0","id":2,"method":"tools/call",
                "params":{"name":"script_run","arguments":{"code":"return ba.extensions.list({query:'tag:secret'});"}}
            })
        )
        .unwrap();
        writeln!(
            b_in,
            "{}",
            json!({
                "jsonrpc":"2.0","id":3,"method":"tools/call",
                "params":{"name":"script_run","arguments":{"code":"return await ba.extensions.use(params);","params":{"module":sel,"input":{"name":"fromB"}}}}
            })
        )
        .unwrap();
    }
    let out_b = client_b.wait_with_output().unwrap();
    drop(a_in);
    let _ = client_a.wait();
    let _ = Command::new(ba_bin())
        .args([
            "--runtime-dir",
            runtime_s,
            "--session",
            &session_name,
            "daemon",
            "stop",
        ])
        .output();

    assert!(
        out_b.status.success(),
        "client B failed: {}",
        String::from_utf8_lossy(&out_b.stderr)
    );
    let b_lines: Vec<Value> = String::from_utf8_lossy(&out_b.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(b_lines.len(), 3);
    // Client B sees NO extensions from Client A!
    assert_eq!(b_lines[1]["result"]["isError"], false, "{}", b_lines[1]);
    assert!(
        b_lines[1]["result"]["structuredContent"]["result"]["items"]
            .as_array()
            .unwrap()
            .is_empty(),
        "Client A's binding leaked to Client B: {}",
        b_lines[1]
    );
    // Client B attempting to invoke Client A's selector fails closed!
    assert_eq!(b_lines[2]["result"]["isError"], true, "{}", b_lines[2]);
    let msg = b_lines[2]["result"]["structuredContent"]["message"]
        .as_str()
        .unwrap_or_default();
    assert!(
        msg.contains("EXT_NOT_INSTALLED") || msg.contains("no extension project"),
        "expected EXT_NOT_INSTALLED for unbound Client B, got: {}",
        b_lines[2]
    );
}

#[test]
fn default_policy_is_scoped_to_each_client_on_one_daemon() {
    const ID: &str = "baku.blood-motion";
    let tmp = TempDir::new("policy");
    let invoke = |args: &[&str], env: Option<(&str, &str)>, ok: bool| {
        let mut cmd = Command::new(ba_bin());
        cmd.env("BAKU_RUNTIME_DIR", tmp.path().join("runtime"))
            .env("XDG_CONFIG_HOME", tmp.path())
            .env("APPDATA", tmp.path())
            .env("BAKU_CONFIG", tmp.path().join("settings.json"))
            .env_remove("BAKU_EXTENSIONS")
            .env_remove("BAKU_EXTENSIONS_PROJECT")
            .env_remove("BAKU_DISABLE_EXTENSIONS")
            .env_remove("BAKU_NO_DEFAULT_EXTENSIONS")
            .env("BAKU_GPU", "0")
            .args(["--session", "defext"])
            .args(args);
        if let Some((key, val)) = env {
            cmd.env(key, val);
        }
        let result = cmd.output().unwrap();
        let body: Value = serde_json::from_slice(if result.status.success() {
            &result.stdout
        } else {
            &result.stderr
        })
        .unwrap_or_else(|_| panic!("{result:?}"));
        assert_eq!(result.status.success(), ok, "{args:?} {body}");
        if !ok {
            assert_eq!(body["error"]["code"], "EXT_DISABLED", "{body}");
            let msg = body["error"]["message"].as_str().unwrap();
            assert!(msg.contains(ID) && msg.contains("ba ext enable"), "{msg}");
        }
        body
    };
    let script = [
        "script.run",
        "--code",
        r#"return typeof (await ba.extensions.use("baku.blood-motion")).renderTake;"#,
    ];
    invoke(&script, Some(("BAKU_NO_DEFAULT_EXTENSIONS", "1")), false);
    assert_eq!(invoke(&script, None, true)["result"], "function");
    invoke(
        &script,
        Some(("BAKU_DISABLE_EXTENSIONS", "abc,baku.blood-motion")),
        false,
    );
    invoke(
        &[
            &script[..],
            &[
                "--disable-extension",
                "test.other",
                "--disable-extension",
                ID,
            ],
        ]
        .concat(),
        None,
        false,
    );
    invoke(
        &[&script[..], &["--no-default-extensions"]].concat(),
        None,
        false,
    );
    invoke(&["ext", "disable", ID], None, true);
    invoke(&script, None, false);
    assert_eq!(
        invoke(&["ext", "list"], None, true)["items"][0]["enabled"],
        false
    );
    invoke(&["ext", "enable", ID], None, true);
    invoke(&script, None, true);
    invoke(&["ext", "disable", "--all-defaults"], None, true);
    invoke(&script, None, false);
    invoke(&["ext", "enable", "--all-defaults"], None, true);
    let project = tmp.path().to_str().unwrap();
    invoke(&["ext", "disable", ID, "--project", project], None, true);
    invoke(&script, Some(("BAKU_EXTENSIONS", project)), false);
    invoke(&script, None, true);
    invoke(&["session.shutdown"], None, true);
}

#[cfg(feature = "farm")]
#[test]
fn offline_prewarm_and_load_png_in_headless_session() {
    let tmp = TempDir::new("png");
    let dir = tmp.path();
    let project = dir.join("project");
    let package = dir.join("pkg");
    let runtime = dir.join("rt");
    let mut png = std::io::Cursor::new(vec![]);
    image::RgbaImage::from_pixel(2, 3, image::Rgba([31, 47, 63, 255]))
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let png = png.into_inner();
    let hash = blake3_hex(&png);
    let data = dir.join("data");
    let shared = data.join("baku/assets/blobs").join(&hash[..2]).join(&hash);
    let mut files = sample_pkg("demo.image", "image.load", "image");
    let mut manifest: Value =
        serde_json::from_slice(&files.remove("extension.json").unwrap()).unwrap();
    manifest["assets"] = json!({"pixel":{"type":"png","url":"https://assets.example.org/test.png","bytes":png.len(),"blake3":hash,"license":"MIT"}});
    files.remove("integrity.json");
    files.insert(
        "esm/index.js".into(),
        br#"import bpy from 'bpy';
export async function run(ctx){
    if(ctx.phase==='plan') return {kind:'load'};
    const path=ctx.asset('pixel');
    const im=bpy.data.images.load(path);
    return {path,width:im.size[0],height:im.size[1]};
}"#
        .to_vec(),
    );
    let integrity = build_integrity_table(&files).unwrap();
    files.insert(
        "integrity.json".into(),
        serde_json::to_vec(&integrity).unwrap(),
    );
    files.insert(
        "extension.json".into(),
        serde_json::to_vec(&manifest).unwrap(),
    );
    for (rel, bytes) in files {
        let path = package.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }
    let run = |args: &[&str]| {
        Command::new(ba_bin())
            .env("XDG_DATA_HOME", &data)
            .env("BA_OFFLINE", "1")
            .env("BAKU_SESSION_EXTENSIONS", &project)
            .env("BAKU_GPU", "0")
            .args([
                "--runtime-dir",
                runtime.to_str().unwrap(),
                "--session",
                "teartest-png",
            ])
            .args(args)
            .output()
            .unwrap()
    };
    let install = [
        "ext",
        "install",
        package.to_str().unwrap(),
        "--project",
        project.to_str().unwrap(),
        "--fetch-assets",
    ];
    let missing = run(&install);
    assert!(!missing.status.success());
    assert!(
        String::from_utf8_lossy(&missing.stderr).contains("PACK_MISSING"),
        "{missing:?}"
    );
    assert!(ba_ext::load_lockfile(&project).unwrap().is_none());
    fs::create_dir_all(shared.parent().unwrap()).unwrap();
    fs::write(shared, &png).unwrap();
    let installed = run(&install);
    assert!(installed.status.success(), "{installed:?}");
    let receipt: Value = serde_json::from_slice(&installed.stdout).unwrap();
    assert_eq!(receipt["assets"][0]["license"], "MIT");
    let fetched = run(&[
        "ext",
        "fetch",
        "demo.image",
        "--project",
        project.to_str().unwrap(),
    ]);
    assert!(fetched.status.success(), "{fetched:?}");
    // Start the session with a second, cold pin. Only the user cache is
    // available. The same operation must stage and load it without a retry.
    let cold = dir.join("cold");
    let ordinary = run(&[
        "ext",
        "install",
        package.to_str().unwrap(),
        "--project",
        cold.to_str().unwrap(),
    ]);
    assert!(ordinary.status.success(), "{ordinary:?}");
    let cold_blob = ba_ext::lock::blob_path(&cold, &hash).unwrap();
    assert!(!cold_blob.exists());
    let start = run(&["daemon", "start"]);
    assert!(start.status.success(), "{start:?}");
    let out = ba_ui_rpc::call(
        &runtime,
        None,
        &ba_ui_rpc::Query::ExtInvoke {
            session: "teartest-png".into(),
            id: "demo.image".into(),
            operation: "image.load".into(),
            input: json!({}),
        },
    );
    let lazy = (|| -> std::io::Result<Value> {
        let query = ba_ui_rpc::Query::ExtInvoke {
            session: "teartest-png".into(),
            id: "demo.image".into(),
            operation: "image.load".into(),
            input: json!({}),
        };
        let manager = ba_supervisor::SessionManager::new(Some(runtime.clone()), Default::default());
        let record = manager.read_record("teartest-png").unwrap();
        let mut stream = ba_protocol::transport::connect(&record.socket_path)?;
        let req = query
            .request(None)
            .with_token(record.token)
            .with_extensions(cold.to_str().unwrap());
        ba_protocol::write_frame(&mut stream, &req)?;
        loop {
            let reply = ba_ui_rpc::Frame::read(&mut stream)?.header;
            if reply["idle"] != true {
                return Ok(reply);
            }
        }
    })();
    run(&["daemon", "stop"]);
    let lazy = lazy.unwrap();
    assert_eq!(lazy["result"]["width"], 2, "{lazy}");
    assert_eq!(fs::read(cold_blob).unwrap(), png);
    let out = out.unwrap();
    assert_eq!(out["result"]["width"], 2, "{out}");
    assert_eq!(out["result"]["height"], 3);
    assert!(
        Path::new(out["result"]["path"].as_str().unwrap())
            .ends_with(format!("asset-views/{hash}.png"))
    );
}
