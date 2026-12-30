//! Tests for the compact 4-tool MCP surface (default for `ba mcp` and `McpServer::new`).
use ba_mcp::client::{ClientError, RpcClient};
use ba_mcp::compact::{CliOutput, TOOL_NAMES};
use ba_mcp::McpServer;
use ba_protocol::BaConfig;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};

struct NeverRpc;
impl RpcClient for NeverRpc {
    fn call(&mut self, method: &str, _params: Value) -> Result<Value, ClientError> {
        Err(ClientError::new("UNEXPECTED_RPC", format!("unexpected daemon RPC: {method}")))
    }
    fn close(&mut self) {}
}

#[test]
fn default_tools_list_is_4_tools_and_under_4kb() {
    let mut srv = McpServer::new(Box::new(NeverRpc));
    let init = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": ba_mcp::DEFAULT_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}))
        .unwrap();
    let instr = init["result"]["instructions"].as_str().unwrap();
    assert!(instr.len() < 780, "instructions too large: {} bytes", instr.len());

    let list = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
        .unwrap();
    let raw = list.to_string();
    let tools = list["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(names, TOOL_NAMES);
    assert!(raw.len() <= 2560, "tools/list exceeded 2.5 KB: {} bytes\n{raw}", raw.len());
}

#[test]
fn ba_run_saves_script_rejects_traversal_and_attaches_png() {
    let tmp = std::env::temp_dir().join(format!("ba-mcp-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let png_path = tmp.join("out.png");
    let fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01";
    std::fs::write(&png_path, fake_png).unwrap();

    let seen: Arc<Mutex<Vec<Vec<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_c = seen.clone();
    let mut srv = McpServer::new(Box::new(NeverRpc));
    srv.set_cli_exec(Arc::new(move |args, _stdin, _cwd| {
        seen_c.lock().unwrap().push(args.to_vec());
        Ok(CliOutput {
            exit: 0,
            stdout: json!({"ok": true, "artifacts": {"render": {"path": "out.png"}}}).to_string(),
            stderr: String::new(),
        })
    }));
    let _ = srv.handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": ba_mcp::DEFAULT_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}));

    // Reject save_script path traversal
    let bad = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "ba_run", "arguments": {"code": "1", "root": tmp, "save_script": "../escape.js"}}}))
        .unwrap();
    assert_eq!(bad["result"]["isError"], true);

    // Valid run saves script and attaches PNG block
    let good = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "ba_run", "arguments": {"code": "ba.shape.box(1);", "root": tmp, "save_script": "scene.js", "render": "out.png", "device": "GPU"}}}))
        .unwrap();
    assert_eq!(good["result"]["isError"], false, "{good}");
    let content = good["result"]["content"].as_array().unwrap();
    assert_eq!(content.len(), 2);
    assert_eq!(content[1]["type"], "image");
    assert_eq!(content[1]["mimeType"], "image/png");
    assert_eq!(std::fs::read_to_string(tmp.join("scene.js")).unwrap(), "ba.shape.box(1);");

    // ba_status ls + read + image
    let ls = srv.handle_message(json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "ba_status", "arguments": {"action": "ls", "root": tmp}}})).unwrap();
    assert!(ls["result"]["content"][0]["text"].as_str().unwrap().contains("scene.js"));
    let rd = srv.handle_message(json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "ba_status", "arguments": {"action": "read", "root": tmp, "path": "scene.js"}}})).unwrap();
    assert_eq!(rd["result"]["content"][0]["text"], "ba.shape.box(1);");
    let im = srv.handle_message(json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "ba_status", "arguments": {"action": "image", "root": tmp, "path": "out.png"}}})).unwrap();
    assert_eq!(im["result"]["content"][1]["type"], "image");
    // Reject non-image via ba_status image
    let bad_im = srv.handle_message(json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "ba_status", "arguments": {"action": "image", "root": tmp, "path": "scene.js"}}})).unwrap();
    assert_eq!(bad_im["result"]["isError"], true);

    // ba_call forwards command + args + params
    let call_res = srv.handle_message(json!({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "ba_call", "arguments": {"command": "fluid presets", "args": ["--json"], "params": {"foo": 1}}}})).unwrap();
    assert_eq!(call_res["result"]["isError"], false);
    let last_args = seen.lock().unwrap().last().unwrap().clone();
    assert!(last_args.contains(&"fluid".to_string()) && last_args.contains(&"presets".to_string()));

    // Reject unconfined image outside root and dangling/live symlink escapes
    let outside = std::env::temp_dir().join(format!("ba-mcp-outside-{}.png", std::process::id()));
    std::fs::write(&outside, fake_png).unwrap();
    let esc = srv.handle_message(json!({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "ba_status", "arguments": {"action": "image", "root": tmp, "path": outside}}})).unwrap();
    assert_eq!(esc["result"]["isError"], true);
    #[cfg(unix)]
    {
        let link = tmp.join("evil.png");
        let _ = std::os::unix::fs::symlink(&outside, &link);
        let sym = srv.handle_message(json!({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "ba_status", "arguments": {"action": "image", "root": tmp, "path": "evil.png"}}})).unwrap();
        assert_eq!(sym["result"]["isError"], true);
        let sym_w = srv.handle_message(json!({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "ba_run", "arguments": {"code": "1", "root": tmp, "save_script": "evil.png"}}})).unwrap();
        assert_eq!(sym_w["result"]["isError"], true);
    }
    let in_res = srv.handle_message(json!({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "ba_run", "arguments": {"in": ["a.blend", "b.glb"], "root": tmp, "render": "out.png"}}})).unwrap();
    assert_eq!(in_res["result"]["isError"], false, "{in_res}");
    let in_args = seen.lock().unwrap().last().unwrap().clone();
    assert_eq!(in_args.iter().filter(|a| a.as_str() == "--in").count(), 2, "{in_args:?}");
    assert!(!in_args.contains(&"-".to_string()), "should not pass stdin '-' when code omitted: {in_args:?}");
    let _ = std::fs::remove_file(&outside);
    let _ = std::fs::remove_dir_all(&tmp);
}
#[test]
fn ba_call_surfaces_and_attaches_qa_contact_sheet_and_diff_images() {
    let tmp = std::env::temp_dir().join(format!("ba-mcp-qa-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01";
    std::fs::write(tmp.join("sheet.png"), fake_png).unwrap();
    std::fs::write(tmp.join("diff.png"), fake_png).unwrap();
    // 13 MiB PNG exceeds the 12 MiB MCP frame budget -> verify graceful omission (isError: false)
    let mut huge = fake_png.to_vec();
    huge.resize(13 << 20, 0);
    std::fs::write(tmp.join("huge.png"), &huge).unwrap();

    let mut srv = McpServer::new(Box::new(NeverRpc));
    srv.set_cli_exec(Arc::new(move |args, _stdin, _cwd| {
        let joined = args.join(" ");
        let body = if joined.contains("render.contact_sheet") {
            json!({"ok": true, "path": "sheet.png", "preview": {"path": "sheet.png"}})
        } else if joined.contains("image.diff") {
            json!({"ok": true, "psnr": 34.2, "ssim": 0.98, "diff_path": "diff.png"})
        } else if joined.contains("scene.lint") {
            json!({"ok": true, "issues": []})
        } else if joined.contains("mesh.compare") {
            json!({"ok": true, "hausdorff_mm": 0.12})
        } else if joined.contains("spatial.clearance") {
            json!({"ok": true, "gap_mm": 0.0, "status": "CONTACT"})
        } else if joined.contains("snapshot.diff") {
            json!({"ok": true, "changed": ["Shade"]})
        } else if joined.contains("render.frame") {
            json!({"ok": true, "path": "huge.png"})
        } else {
            json!({"ok": true})
        };
        Ok(CliOutput { exit: 0, stdout: body.to_string(), stderr: String::new() })
    }));
    let init = srv.handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": ba_mcp::DEFAULT_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}})).unwrap();
    let instr = init["result"]["instructions"].as_str().unwrap();
    for kw in ["render.contact_sheet", "image.diff", "scene.lint", "spatial.clearance", "mesh.compare", "snapshot.save/diff/restore"] {
        assert!(instr.contains(kw), "instructions missing {kw}");
    }
    let list = srv.handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})).unwrap();
    assert!(list.to_string().len() <= 4096, "tools/list exceeded 4 KB: {}", list.to_string().len());
    let call_desc = list["result"]["tools"][1]["description"].as_str().unwrap();
    assert!(call_desc.contains("render.contact_sheet") && call_desc.contains("scene.lint"));

    for (id, cmd) in [(3, "render.contact_sheet"), (4, "image.diff")] {
        let r = srv.handle_message(json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": "ba_call", "arguments": {"command": cmd, "root": tmp}}})).unwrap();
        assert_eq!(r["result"]["isError"], false, "{cmd}: {r}");
        let blocks = r["result"]["content"].as_array().unwrap();
        assert!(blocks.iter().any(|b| b["type"] == "image"), "{cmd} missing attached image: {r}");
    }
    for (id, cmd) in [(5, "scene.lint"), (6, "mesh.compare"), (7, "spatial.clearance"), (8, "snapshot.diff")] {
        let r = srv.handle_message(json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": "ba_call", "arguments": {"command": cmd, "root": tmp}}})).unwrap();
        assert_eq!(r["result"]["isError"], false, "{cmd}: {r}");
    }
    let huge_r = srv.handle_message(json!({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "ba_call", "arguments": {"command": "render.frame", "root": tmp}}})).unwrap();
    assert_eq!(huge_r["result"]["isError"], false, "{huge_r}");
    let hblocks = huge_r["result"]["content"].as_array().unwrap();
    assert!(!hblocks.iter().any(|b| b["type"] == "image"));
    assert!(hblocks.iter().any(|b| b["text"].as_str().is_some_and(|s| s.contains("not attached") && s.contains("huge.png"))), "{huge_r}");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn ba_run_attaches_canonical_temp_sibling_dedups_and_handles_qa_false() {
    let tmp = std::env::temp_dir().join(format!("ba-mcp-reg-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01";
    std::fs::write(tmp.join("raw.png"), fake_png).unwrap();

    let mut srv = McpServer::new(Box::new(NeverRpc));
    srv.set_cli_exec(Arc::new(move |args, _stdin, _cwd| {
        if let Some(pos) = args.iter().position(|a| a == "--render")
            && let Some(rp) = args.get(pos + 1)
        {
            let p = std::path::Path::new(rp);
            if rp.ends_with("render.png")
                && let Some(dir) = p.parent()
            {
                let sheet = dir.join("sheet.png");
                std::fs::write(&sheet, fake_png).unwrap();
                let canon = std::fs::canonicalize(&sheet).unwrap();
                return Ok(CliOutput {
                    exit: 0,
                    stdout: json!({"ok": true, "artifacts": {"contact_sheet": {"path": canon}}}).to_string(),
                    stderr: String::new(),
                });
            }
        }
        Ok(CliOutput { exit: 0, stdout: "plain stdout without json".into(), stderr: String::new() })
    }));
    let _ = srv.handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": ba_mcp::DEFAULT_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}));

    // Temp-dir sibling contact sheet with canonicalized path (covers macOS /var -> /private/var & views)
    let v = srv.handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "ba_run", "arguments": {"code": "1", "root": tmp, "views": "four_angles"}}})).unwrap();
    assert_eq!(v["result"]["isError"], false, "{v}");
    let v_imgs = v["result"]["content"].as_array().unwrap().iter().filter(|b| b["type"] == "image").count();
    assert_eq!(v_imgs, 1, "expected 1 attached temp-dir sibling sheet: {v}");

    // Explicit render path with non-JSON stdout (e.g. qa: false or print)
    let q = srv.handle_message(json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "ba_run", "arguments": {"code": "1", "root": tmp, "render": "raw.png", "qa": false}}})).unwrap();
    let q_imgs = q["result"]["content"].as_array().unwrap().iter().filter(|b| b["type"] == "image").count();
    assert_eq!(q_imgs, 1, "expected 1 attached image under non-JSON stdout: {q}");

    // Duplicate spellings ("raw.png", "./raw.png", canonical abs) attach only once
    let abs = std::fs::canonicalize(tmp.join("raw.png")).unwrap();
    srv.set_cli_exec(Arc::new(move |_args, _stdin, _cwd| {
        Ok(CliOutput {
            exit: 0,
            stdout: json!({"ok": true, "path": "raw.png", "diff_path": "./raw.png", "preview": {"path": abs}}).to_string(),
            stderr: String::new(),
        })
    }));
    let d = srv.handle_message(json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "ba_call", "arguments": {"command": "image.diff", "root": tmp}}})).unwrap();
    let d_imgs = d["result"]["content"].as_array().unwrap().iter().filter(|b| b["type"] == "image").count();
    assert_eq!(d_imgs, 1, "expected deduplicated single image: {d}");

    let _ = std::fs::remove_dir_all(&tmp);
}
#[test]
fn ba_status_wait_forwards_timeout_ms_not_timeout_s() {
    let seen: Arc<Mutex<Vec<Vec<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_c = seen.clone();
    let mut srv = McpServer::new(Box::new(NeverRpc));
    srv.set_cli_exec(Arc::new(move |args, _stdin, _cwd| {
        seen_c.lock().unwrap().push(args.to_vec());
        Ok(CliOutput { exit: 0, stdout: json!({"ok": true}).to_string(), stderr: String::new() })
    }));
    let _ = srv.handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": ba_mcp::DEFAULT_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}));

    let payload = |seen: &Arc<Mutex<Vec<Vec<String>>>>| -> (String, Value) {
        let args = seen.lock().unwrap().last().unwrap().clone();
        let json_pos = args.iter().position(|a| a == "--json").expect("--json flag");
        assert!(json_pos >= 1, "expected command before --json in {args:?}");
        (
            args[json_pos - 1].clone(),
            serde_json::from_str(&args[json_pos + 1]).unwrap(),
        )
    };

    let w = srv.handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "ba_status", "arguments": {"action": "wait", "job_id": "job-1", "timeout_ms": 2500}}})).unwrap();
    assert_eq!(w["result"]["isError"], false, "{w}");
    let (cmd, p) = payload(&seen);
    assert_eq!(cmd, "job.wait");
    assert_eq!(p["timeout_ms"], 2500);
    assert!(p.get("timeout_s").is_none(), "{p}");

    let w = srv.handle_message(json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "ba_status", "arguments": {"action": "wait", "job_id": "job-1", "timeout_ms": 0}}})).unwrap();
    assert_eq!(w["result"]["isError"], false, "{w}");
    let (cmd, p) = payload(&seen);
    assert_eq!(cmd, "job.wait");
    assert_eq!(p["timeout_ms"], 0);
    assert!(p.get("timeout_s").is_none(), "{p}");

    let w = srv.handle_message(json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "ba_status", "arguments": {"action": "wait", "job_id": "job-1"}}})).unwrap();
    assert_eq!(w["result"]["isError"], false, "{w}");
    let (cmd, p) = payload(&seen);
    assert_eq!(cmd, "job.wait");
    assert!(p.get("timeout_ms").is_none(), "{p}");
    assert!(p.get("timeout_s").is_none(), "{p}");

    let c = srv.handle_message(json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "ba_status", "arguments": {"action": "cancel", "job_id": "job-1", "timeout_ms": 2500}}})).unwrap();
    assert_eq!(c["result"]["isError"], false, "{c}");
    let (cmd, p) = payload(&seen);
    assert_eq!(cmd, "job.cancel");
    assert!(p.get("timeout_ms").is_none(), "{p}");
    assert!(p.get("timeout_s").is_none(), "{p}");
}

#[test]
fn compact_tools_list_includes_edit_and_honors_output_schema_toggle() {
    let dir = std::env::temp_dir().join(format!("ba-mcp-edit-list-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut srv = McpServer::new(Box::new(NeverRpc));
    srv.enable_edit(dir.clone());
    let _ = srv.handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": ba_mcp::DEFAULT_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}));

    let list = srv.handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})).unwrap();
    let tools = list["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["ba_run", "ba_call", "ba_guide", "ba_status", "edit"]);
    let edit = tools.iter().find(|t| t["name"] == "edit").unwrap();
    assert!(edit.get("outputSchema").is_some(), "{edit}");

    srv.set_output_schema(false);
    let list = srv.handle_message(json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}})).unwrap();
    let tools = list["result"]["tools"].as_array().unwrap();
    let edit = tools.iter().find(|t| t["name"] == "edit").unwrap();
    assert!(edit.get("outputSchema").is_none(), "{edit}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn compact_tools_list_includes_task_tools_without_duplicates() {
    let root = std::env::temp_dir().join(format!("ba-mcp-task-list-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let mut srv = McpServer::new(Box::new(NeverRpc));
    srv.enable_tasks(root.clone(), BaConfig::default());
    let _ = srv.handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": ba_mcp::DEFAULT_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}));

    let list = srv.handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})).unwrap();
    let tools = list["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["ba_run", "ba_call", "ba_guide", "ba_status", "task", "put", "wait", "status"]);

    srv.enable_edit(root.clone());
    let list = srv.handle_message(json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}})).unwrap();
    let tools = list["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["ba_run", "ba_call", "ba_guide", "ba_status", "task", "put", "wait", "status", "edit"]);
    let sorted: std::collections::BTreeSet<&str> = names.iter().copied().collect();
    assert_eq!(sorted.len(), names.len(), "duplicate tool names: {names:?}");

    let _ = std::fs::remove_dir_all(&root);
}

