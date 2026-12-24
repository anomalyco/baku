//! MCP surface for program.run: listed tool, CLI bridge for code/path,
//! previews attachment, and compact ba_run blood flag.

use ba_mcp::client::{ClientError, RpcClient, SessionClientOptions};
use ba_mcp::compact::CliOutput;
use ba_mcp::tools::ToolPolicy;
use ba_mcp::McpServer;
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

struct NeverRpc;

impl RpcClient for NeverRpc {
    fn call(&mut self, method: &str, _params: Value) -> Result<Value, ClientError> {
        Err(ClientError::new(
            "UNEXPECTED_RPC",
            format!("unexpected daemon RPC: {method}"),
        ))
    }

    fn close(&mut self) {}
}

type SeenCalls = Arc<std::sync::Mutex<Vec<(Vec<String>, Option<String>)>>>;

const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01";

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ba-mcp-blood-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn initialize_legacy(mcp: &mut McpServer) {
    let init = mcp
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": ba_mcp::DEFAULT_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
        }))
        .unwrap();
    assert!(init["result"]["serverInfo"].is_object(), "{init}");
}

fn modern_meta() -> Value {
    json!({
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientInfo": {"name": "blood-test", "version": "1"},
        "io.modelcontextprotocol/clientCapabilities": {}
    })
}

fn modern_call(id: i64, name: &str, arguments: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments, "_meta": modern_meta()}
    })
}

fn has_window(args: &[String], window: &[&str]) -> bool {
    args.windows(window.len())
        .any(|w| w.iter().zip(window).all(|(arg, expected)| arg.as_str() == *expected))
}

fn image_blocks(result: &Value) -> Vec<&Value> {
    result["content"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|block| block["type"] == "image")
        .collect()
}

#[test]
fn program_run_spec_is_listed_and_classified() {
    let registry = SpecRegistry::load_all();
    assert!(registry.get("script.run").is_none(), "script.run must be removed");
    assert!(registry.get("script.run_blood").is_none(), "script.run_blood must be removed");
    let spec = registry.get("program.run").expect("program.run");
    assert_eq!(spec.category, "program");
    assert!(spec.mutating);
    assert!(spec.returns_image);
    assert!(ba_mcp::tools::classified("program.run"));
    assert_eq!(
        ba_mcp::tools::policy("program.run"),
        ToolPolicy::Existing
    );
    assert!(
        registry
            .mcp_commands()
            .iter()
            .any(|s| s.name == "program.run"),
        "program.run must be a listed MCP command"
    );
}

#[test]
fn legacy_blood_code_runs_cli_and_attaches_render_preview() {
    let dir = temp_dir("legacy");
    let png = dir.join("render.png");
    fs::write(&png, PNG).unwrap();
    let png_str = png.display().to_string();

    let seen: SeenCalls =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_c = seen.clone();
    let png_reply = png_str.clone();
    let mut mcp = McpServer::try_new(Box::new(NeverRpc), SpecRegistry::load_all()).unwrap();
    mcp.set_cli_exec(Arc::new(move |args, stdin, _cwd| {
        seen_c
            .lock()
            .unwrap()
            .push((args.to_vec(), stdin.map(str::to_owned)));
        Ok(CliOutput {
            exit: 0,
            stdout: json!({
                "ok": true,
                "backend": "direct-engine",
                "blood": {
                    "cache_hit": true,
                    "compile_ms": 1.5,
                    "dlopen_exec_ms": 2.0,
                    "sync_ms": 0.5,
                    "worker_pid": 42
                },
                "elapsed_ms": {"script": 2.0, "sync": 0.5, "render": 3.0},
                "worker_render_ms": 3.0,
                "artifacts": {"render": {"path": png_reply}},
                "qa": {"objects": 1}
            })
            .to_string(),
            stderr: String::new(),
        })
    }));
    initialize_legacy(&mut mcp);

    let code = "use baku\npub fn run(s: baku.Scene) { let _ = s }";
    let response = mcp
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "program_run",
                "arguments": {"code": code, "render": png_str}
            }
        }))
        .unwrap();
    let result = &response["result"];
    assert_eq!(result["isError"], false, "{response}");
    let calls = seen.lock().unwrap();
    assert_eq!(calls.len(), 1);
    let (args, stdin) = &calls[0];
    assert!(has_window(args, &["run", "--blood", "-"]), "{args:?}");
    assert!(has_window(args, &["--render", png_str.as_str()]), "{args:?}");
    assert_eq!(stdin.as_deref(), Some(code));

    let structured = &result["structuredContent"];
    assert_eq!(structured["ok"], true);
    assert_eq!(structured["backend"], "direct-engine");
    assert_eq!(structured["cache_hit"], true);
    assert_eq!(structured["compile_ms"], json!(1.5));
    assert_eq!(structured["worker_pid"], json!(42));
    assert_eq!(structured["previews"], json!([png_str]));
    let images = image_blocks(result);
    assert_eq!(images.len(), 1, "{result}");
    assert_eq!(images[0]["mimeType"], "image/png");

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn modern_blood_path_forwards_session_and_attaches_contact_sheet() {
    let dir = temp_dir("modern");
    let png = dir.join("sheet.png");
    fs::write(&png, PNG).unwrap();
    let png_str = png.display().to_string();

    let seen: Arc<std::sync::Mutex<Vec<Vec<String>>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_c = seen.clone();
    let png_reply = png_str.clone();
    let mut mcp = McpServer::try_new(Box::new(NeverRpc), SpecRegistry::load_all()).unwrap();
    mcp.set_cli_exec(Arc::new(move |args, _stdin, _cwd| {
        seen_c.lock().unwrap().push(args.to_vec());
        Ok(CliOutput {
            exit: 0,
            stdout: json!({
                "ok": true,
                "backend": "direct-engine",
                "blood": {"cache_hit": false, "compile_ms": 4.0},
                "elapsed_ms": {"script": 5.0, "sync": 0.2, "render": 6.0},
                "artifacts": {"contact_sheet": {"path": png_reply, "views": "four_angles"}},
                "qa": {"objects": 2}
            })
            .to_string(),
            stderr: String::new(),
        })
    }));
    mcp.enable_routing(SessionClientOptions {
        session_id: "hero".to_string(),
        runtime_dir: Some(dir.clone()),
        autostart: false,
        respect_env: false,
        ..SessionClientOptions::default()
    });

    let script_path = dir.join("scene.blood");
    fs::write(&script_path, "use baku\npub fn run(s: baku.Scene) { let _ = s }").unwrap();
    let script_str = script_path.display().to_string();
    let response = mcp
        .handle_message(modern_call(
            2,
            "program_run",
            json!({"session": "hero", "path": script_str, "views": "four_angles"}),
        ))
        .unwrap();
    let result = &response["result"];
    assert_eq!(result["isError"], false, "{response}");
    let calls = seen.lock().unwrap();
    assert_eq!(calls.len(), 1);
    let args = &calls[0];
    assert!(has_window(args, &["--session", "hero"]), "{args:?}");
    assert!(
        has_window(args, &["run", "--blood", script_str.as_str()]),
        "{args:?}"
    );
    assert!(
        has_window(args, &["--views", "four_angles"]),
        "{args:?}"
    );
    assert!(
        has_window(args, &["--runtime-dir", dir.to_str().unwrap(), "--session"]),
        "{args:?}"
    );

    let structured = &result["structuredContent"];
    assert_eq!(structured["ok"], true);
    assert_eq!(structured["previews"], json!([png_str]));
    assert_eq!(image_blocks(result).len(), 1, "{result}");

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn modern_blood_missing_session_is_a_validation_error() {
    let called = Arc::new(AtomicBool::new(false));
    let called_c = called.clone();
    let mut mcp = McpServer::try_new(Box::new(NeverRpc), SpecRegistry::load_all()).unwrap();
    mcp.set_cli_exec(Arc::new(move |_args, _stdin, _cwd| {
        called_c.store(true, Ordering::SeqCst);
        Ok(CliOutput {
            exit: 0,
            stdout: "{}".into(),
            stderr: String::new(),
        })
    }));
    let dir = temp_dir("modern-missing-session");
    mcp.enable_routing(SessionClientOptions {
        session_id: "hero".to_string(),
        runtime_dir: Some(dir.clone()),
        autostart: false,
        respect_env: false,
        ..SessionClientOptions::default()
    });
    let response = mcp
        .handle_message(modern_call(
            2,
            "program_run",
            json!({"code": "use baku\npub fn run(s: baku.Scene) {}"}),
        ))
        .unwrap();
    let result = &response["result"];
    assert_eq!(result["isError"], true, "{response}");
    assert_eq!(result["structuredContent"]["code"], "VALIDATION_ERROR");
    assert!(
        result["structuredContent"]["message"]
            .as_str()
            .unwrap()
            .contains("needs session"),
        "{response}"
    );
    assert!(!called.load(Ordering::SeqCst));
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn compact_ba_run_forwards_blood_and_keeps_tools_list_under_2560_bytes() {
    let dir = temp_dir("compact");
    let png = dir.join("render.png");
    fs::write(&png, PNG).unwrap();
    let png_str = png.display().to_string();

    let seen: SeenCalls =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_c = seen.clone();
    let png_reply = png_str.clone();
    let mut mcp = McpServer::new(Box::new(NeverRpc));
    mcp.set_cli_exec(Arc::new(move |args, stdin, _cwd| {
        seen_c
            .lock()
            .unwrap()
            .push((args.to_vec(), stdin.map(str::to_owned)));
        Ok(CliOutput {
            exit: 0,
            stdout: json!({"ok": true, "artifacts": {"render": {"path": png_reply}}}).to_string(),
            stderr: String::new(),
        })
    }));
    initialize_legacy(&mut mcp);

    let list = mcp
        .handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
        .unwrap();
    let raw = list.to_string();
    assert!(
        raw.len() <= 2560,
        "compact tools/list exceeded 2560 bytes: {}\n{raw}",
        raw.len()
    );
    let tools = list["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 4);
    assert!(tools[0]["inputSchema"]["properties"]["blood"].is_object());

    let code = "use baku\npub fn run(s: baku.Scene) {}";
    let response = mcp
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "ba_run",
                "arguments": {
                    "code": code,
                    "blood": true,
                    "session": "hero",
                    "root": dir.display().to_string(),
                    "render": png_str
                }
            }
        }))
        .unwrap();
    let result = &response["result"];
    assert_eq!(result["isError"], false, "{response}");
    let calls = seen.lock().unwrap();
    assert_eq!(calls.len(), 1);
    let (args, stdin) = &calls[0];
    assert!(has_window(args, &["--session", "hero"]), "{args:?}");
    assert!(has_window(args, &["run", "--blood", "-"]), "{args:?}");
    assert_eq!(stdin.as_deref(), Some(code));
    assert_eq!(image_blocks(result).len(), 1, "{response}");
    assert!(result["content"][0]["text"].as_str().unwrap().contains("artifacts"));

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn program_run_rejects_bad_source_combinations_before_exec() {
    let called = Arc::new(AtomicBool::new(false));
    let called_c = called.clone();
    let mut mcp = McpServer::try_new(Box::new(NeverRpc), SpecRegistry::load_all()).unwrap();
    mcp.set_cli_exec(Arc::new(move |_args, _stdin, _cwd| {
        called_c.store(true, Ordering::SeqCst);
        Ok(CliOutput {
            exit: 0,
            stdout: "{}".into(),
            stderr: String::new(),
        })
    }));
    initialize_legacy(&mut mcp);

    for arguments in [
        json!({"code": "use baku\npub fn run(s: baku.Scene) {}", "path": "scene.blood"}),
        json!({"code": "use baku\npub fn run(s: baku.Scene) {}", "plugin": "/tmp/cache/x.dll"}),
        json!({"path": "scene.blood", "plugin": "/tmp/cache/x.dll"}),
        json!({}),
        json!({"render": "/tmp/out.png"}),
    ] {
        let response = mcp
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "program_run", "arguments": arguments}
            }))
            .unwrap();
        let result = &response["result"];
        assert_eq!(result["isError"], true, "{arguments}: {response}");
        assert_eq!(
            result["structuredContent"]["code"], "VALIDATION_ERROR",
            "{arguments}: {response}"
        );
    }
    assert!(!called.load(Ordering::SeqCst), "no CLI call on rejected params");
}