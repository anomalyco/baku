//! Compact 4-tool MCP surface (`ba_run`, `ba_call`, `ba_guide`, `ba_status`).
//!
//! Cuts `tools/list` from ~52 KB (43 per-command schemas) to ~2.3 KB while keeping
//! 100% of Baku's modeling, lookdev, rendering, animation, physics, texture, edit,
//! asset, discovery, and runtime capabilities directly accessible inside MCP with
//! automatic PNG image attachment.

use crate::result::{MAX_REPLY_BYTES, error_catalog};
use crate::tools::describe_value;
use base64::{Engine, engine::general_purpose::STANDARD};
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::fs::{self, DirBuilder, File};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub const TOOL_RUN: &str = "ba_run";
pub const TOOL_CALL: &str = "ba_call";
pub const TOOL_GUIDE: &str = "ba_guide";
pub const TOOL_STATUS: &str = "ba_status";
pub const TOOL_NAMES: [&str; 4] = [TOOL_RUN, TOOL_CALL, TOOL_GUIDE, TOOL_STATUS];

pub const COMPACT_INSTRUCTIONS: &str = "Baku 3D MCP (4 tools, native ba-core). Start with ba_guide({topic:'shape'|'shaders'|'rig'|'scene'|'qa'}). Use ba_run({code,in,render,views:'four_angles'|'orbit'|'ortho3',device:'GPU'}) to import (.blend/.glb/.obj/.stl), build, run native GPU cloth/fluid/rigid, QA, and render (attaches PNG). Use ba_call({command,params,args}) for QA/diff/lint (render.contact_sheet, image.diff, image.stats, scene.lint, scene.overlaps, scene.validate, scene.inspect, spatial.clearance, spatial.section, mesh.compare, mesh.inspect, snapshot.save/diff/restore, camera.fit/project) plus asset/fluid/cloth/rigid/softbody/bake/texture/edit/farm/ext/session. Use ba_status for status/sessions/gpu/jobs/wait/cancel/image/ls/read.";

#[derive(Debug, Clone)]
pub struct CliOutput {
    pub exit: i32,
    pub stdout: String,
    pub stderr: String,
}

/// Pluggable executor invoking the `ba` CLI (defaults to `std::env::current_exe()`).
pub type CliExec =
    Arc<dyn Fn(&[String], Option<&str>, Option<&Path>) -> Result<CliOutput, String> + Send + Sync>;

pub fn default_exec() -> CliExec {
    Arc::new(|args, stdin_text, cwd| {
        let exe = std::env::current_exe().map_err(|e| format!("resolve ba binary: {e}"))?;
        let mut cmd = Command::new(exe);
        ba_protocol::platform::suppress_console_window(&mut cmd);
        cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }
        if stdin_text.is_some() {
            cmd.stdin(Stdio::piped());
        } else {
            cmd.stdin(Stdio::null());
        }
        let mut child = cmd.spawn().map_err(|e| format!("spawn ba: {e}"))?;
        let stdin_pipe = child.stdin.take();
        let out = std::thread::scope(|scope| {
            let writer = stdin_text.zip(stdin_pipe).map(|(text, mut pipe)| {
                scope.spawn(move || match pipe.write_all(text.as_bytes()) {
                    Ok(()) => Ok(()),
                    Err(e) if e.kind() == ErrorKind::BrokenPipe => Ok(()),
                    Err(e) => Err(format!("write stdin: {e}")),
                })
            });
            let waited = child
                .wait_with_output()
                .map_err(|e| format!("wait ba: {e}"));
            if let Some(handle) = writer {
                let write_res = handle
                    .join()
                    .unwrap_or_else(|_| Err("stdin writer panicked".into()));
                if waited.is_ok()
                    && waited.as_ref().is_ok_and(|o| o.status.success())
                {
                    write_res?;
                }
            }
            waited
        })?;
        Ok(CliOutput {
            exit: out.status.code().unwrap_or(1),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        })
    })
}

pub fn is_compact_tool(name: &str) -> bool {
    TOOL_NAMES.contains(&name)
}

/// Exactly 4 lean tool definitions (~2.3 KB compact JSON total).
pub fn definitions() -> Vec<Value> {
    vec![
        json!({
            "name": TOOL_RUN,
            "description": "Run a Blood 0.0.26 program (code or path), return inline QA JSON + optional attached PNG.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "path": {"type": "string"},
                    "blood": {"type": "boolean"},
                    "in": {"type": ["string", "array"]},
                    "session": {"type": "string"},
                    "root": {"type": "string"},
                    "params": {"type": "object"},
                    "save_script": {"type": "string"},
                    "render": {"type": ["string", "boolean"]},
                    "preview": {"type": "boolean"},
                    "views": {"type": "string", "enum": ["four_angles", "orbit", "ortho3"]},
                    "size": {"type": "string"},
                    "spp": {"type": "integer", "minimum": 1},
                    "device": {"type": "string", "enum": ["GPU", "CPU", "AUTO"]},
                    "denoise": {"type": "boolean"},
                    "out": {"type": "string"},
                    "save": {"type": "string"},
                    "frames": {"type": "integer", "minimum": 1},
                    "out_dir": {"type": "string"},
                    "frame_size": {"type": "string"},
                    "frame_spp": {"type": "integer", "minimum": 1},
                    "attach": {"type": "boolean"},
                    "qa": {"type": "boolean"}
                }
            }
        }),
        json!({
            "name": TOOL_CALL,
            "description": "Run any Baku command (attaches returned PNGs/sheets/diffs): render.contact_sheet, image.diff/stats, scene.lint/overlaps/validate/inspect, spatial.clearance/section, mesh.compare/inspect, snapshot.save/diff/restore, camera.fit/project, asset, fluid/cloth/rigid/softbody, bake, texture, edit, farm, ext, session, config. Discover via ba_guide.",
            "inputSchema": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {"type": "string"},
                    "params": {"type": "object"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "session": {"type": "string"},
                    "root": {"type": "string"},
                    "attach": {"type": "boolean"}
                }
            }
        }),
        json!({
            "name": TOOL_GUIDE,
            "description": "Tiered docs and command discovery (shape, materials, scene, qa, run, commands, errors, search, describe).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "search": {"type": "string"},
                    "describe": {"type": "string"},
                    "full": {"type": "boolean"},
                    "errors": {"type": "boolean"}
                }
            }
        }),
        json!({
            "name": TOOL_STATUS,
            "description": "Runtime status/jobs or read/view workspace files without leaving MCP.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["status", "sessions", "gpu", "jobs", "wait", "cancel", "image", "ls", "read"]},
                    "session": {"type": "string"},
                    "job_id": {"type": "string"},
                    "path": {"type": "string"},
                    "root": {"type": "string"},
                    "timeout_ms": {"type": "integer", "minimum": 1}
                }
            }
        }),
    ]
}

fn attach_result_images(
    parsed: &Value,
    extra: &[&str],
    base: &Path,
    exempt_dir: Option<&Path>,
    content: &mut Vec<Value>,
) {
    let mut raw_paths = crate::image::preview_paths(parsed);
    for key in ["path", "diff_path", "heatmap_path", "out_path", "sheet_path", "image_path"] {
        if let Some(s) = parsed.get(key).and_then(Value::as_str)
            && !raw_paths.iter().any(|p| p == s)
        {
            raw_paths.push(s.to_owned());
        }
    }
    for &p in extra {
        if !raw_paths.iter().any(|seen| seen == p) {
            raw_paths.push(p.to_owned());
        }
    }
    let mut confined = Vec::new();
    for cand in raw_paths {
        let p = match confine_under(base, &cand) {
            Ok(c) => c,
            Err(_) => {
                let Some(ex_dir) = exempt_dir.filter(|_| Path::new(&cand).is_absolute()) else {
                    continue;
                };
                let Ok(c) = confine_under(ex_dir, &cand) else {
                    continue;
                };
                c
            }
        };
        let is_img = File::open(&p).ok().and_then(|mut f| {
            let mut hdr = [0u8; 12];
            let n = f.read(&mut hdr).ok()?;
            detect_image_mime(&hdr[..n])
        });
        if is_img.is_some() {
            let s = p.display().to_string();
            if !confined.contains(&s) {
                confined.push(s);
            }
        }
    }
    if confined.is_empty() {
        return;
    }
    const RESERVE: usize = 128 << 10;
    let budget = MAX_REPLY_BYTES.saturating_sub(RESERVE);
    let base_len = serde_json::to_vec(content).map_or(0, |v| v.len());
    let attached = crate::image::attach(&confined, budget, base_len);
    for (_path, block) in attached.images {
        content.push(block);
    }
    if !attached.omitted.is_empty() {
        content.push(json!({"type": "text", "text": crate::image::omitted_warning(&attached.omitted, confined.len())}));
    }
}

fn ok_text(text: String) -> Value {
    json!({"content": [{"type": "text", "text": text}], "isError": false})
}

fn err_text(code: &str, msg: &str) -> Value {
    let payload = json!({"ok": false, "error": {"code": code, "message": msg}});
    json!({"content": [{"type": "text", "text": payload.to_string()}], "isError": true})
}

fn detect_image_mime(buf: &[u8]) -> Option<&'static str> {
    if buf.len() >= 8 && &buf[..8] == b"\x89PNG\r\n\x1a\n" {
        Some("image/png")
    } else if buf.len() >= 3 && &buf[..3] == b"\xff\xd8\xff" {
        Some("image/jpeg")
    } else if buf.len() >= 12 && &buf[..4] == b"RIFF" && &buf[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

fn read_image_block(path: &Path) -> Result<(Value, u64), String> {
    let meta = fs::metadata(path).map_err(|e| format!("cannot stat '{}': {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("'{}' is not a regular file", path.display()));
    }
    let max_raw = ((MAX_REPLY_BYTES - (128 << 10)) / 4) * 3;
    if meta.len() as usize > max_raw {
        return Err(format!(
            "image '{}' ({} bytes) exceeds MCP frame reply budget ({max_raw} bytes)",
            path.display(),
            meta.len()
        ));
    }
    let mut header = [0u8; 12];
    let mut file = File::open(path).map_err(|e| format!("cannot open '{}': {e}", path.display()))?;
    let n = file.read(&mut header).map_err(|e| format!("read header: {e}"))?;
    let mime = detect_image_mime(&header[..n])
        .ok_or_else(|| format!("'{}' is not a PNG, JPEG, or WebP image", path.display()))?;
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    bytes.extend_from_slice(&header[..n]);
    file.read_to_end(&mut bytes)
        .map_err(|e| format!("read image: {e}"))?;
    Ok((
        json!({"type": "image", "data": STANDARD.encode(&bytes), "mimeType": mime}),
        meta.len(),
    ))
}

fn confine_under(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let base = fs::canonicalize(root).map_err(|e| format!("invalid root '{}': {e}", root.display()))?;
    let candidate = if Path::new(rel).is_absolute() {
        PathBuf::from(rel)
    } else {
        base.join(rel)
    };
    let parent = candidate
        .parent()
        .ok_or_else(|| format!("invalid path '{rel}'"))?;
    let canon_parent = fs::canonicalize(parent)
        .map_err(|e| format!("parent directory missing for '{rel}': {e}"))?;
    if !canon_parent.starts_with(&base) {
        return Err(format!("path '{rel}' escapes root '{}'", base.display()));
    }
    let file_name = candidate
        .file_name()
        .ok_or_else(|| format!("missing filename in '{rel}'"))?;
    let resolved = canon_parent.join(file_name);
    match fs::symlink_metadata(&resolved) {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(resolved),
        Err(e) => Err(format!("cannot inspect '{rel}': {e}")),
        Ok(_) => {
            let canon_target = fs::canonicalize(&resolved)
                .map_err(|e| format!("cannot resolve '{rel}': {e}"))?;
            if !canon_target.starts_with(&base) {
                return Err(format!("symlink '{rel}' escapes root '{}'", base.display()));
            }
            Ok(canon_target)
        }
    }
}

fn push_runtime(cmd: &mut Vec<String>, runtime_dir: Option<&Path>, session: Option<&str>) {
    if let Some(rt) = runtime_dir {
        cmd.push("--runtime-dir".into());
        cmd.push(rt.display().to_string());
    }
    if let Some(s) = session
        && !s.is_empty()
    {
        cmd.push("--session".into());
        cmd.push(s.to_owned());
    }
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn create_private_temp_dir() -> Result<TempDirGuard, String> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let base = std::env::temp_dir();
    let pid = std::process::id();
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut builder = DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    for _ in 0..64 {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("baku-mcp-{pid}-{n}"));
        match builder.create(&dir) {
            Ok(()) => return Ok(TempDirGuard(dir)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create temp dir: {e}")),
        }
    }
    Err("could not allocate exclusive temp directory".into())
}

pub fn call(
    name: &str,
    arguments: Option<&Value>,
    exec: &CliExec,
    runtime_dir: Option<&Path>,
    default_session: Option<&str>,
) -> Value {
    let args = match arguments {
        None | Some(Value::Null) => json!({}),
        Some(v @ Value::Object(_)) => v.clone(),
        Some(_) => return err_text("VALIDATION_ERROR", "arguments must be a JSON object"),
    };
    let mut result = match name {
        TOOL_RUN => handle_run(&args, exec, runtime_dir),
        TOOL_CALL => handle_call(&args, exec, runtime_dir, default_session),
        TOOL_GUIDE => handle_guide(&args, exec),
        TOOL_STATUS => handle_status(&args, exec, runtime_dir, default_session),
        _ => return err_text("UNKNOWN_TOOL", &format!("unknown tool '{name}'")),
    };
    const RESERVE: usize = 64 << 10;
    let budget = MAX_REPLY_BYTES.saturating_sub(RESERVE);
    if serde_json::to_vec(&result).is_ok_and(|v| v.len() > budget) {
        if let Some(items) = result.get_mut("content").and_then(Value::as_array_mut) {
            let had_img = items.iter().any(|b| b.get("type") == Some(&json!("image")));
            if had_img {
                items.retain(|b| b.get("type") != Some(&json!("image")));
                items.push(json!({"type": "text", "text": "note: image attachment omitted because serialized reply exceeded the 12 MiB MCP frame budget; the rendered file remains on disk."}));
            }
        }
        if serde_json::to_vec(&result).is_ok_and(|v| v.len() > budget) {
            return err_text("REPLY_TOO_LARGE", "reply exceeds MCP JSON-RPC frame budget (12 MiB)");
        }
    }
    result
}

fn handle_run(args: &Value, exec: &CliExec, runtime_dir: Option<&Path>) -> Value {
    let code = args.get("code").and_then(Value::as_str);
    let path = args.get("path").and_then(Value::as_str);
    let inputs: Vec<String> = match args.get("in") {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr.iter().filter_map(Value::as_str).filter(|s| !s.is_empty()).map(str::to_owned).collect(),
        _ => Vec::new(),
    };
    if code.is_some() && path.is_some() {
        return err_text("VALIDATION_ERROR", "ba_run accepts either 'code' or 'path', not both");
    }
    if code.is_none() && path.is_none() && inputs.is_empty() {
        return err_text("VALIDATION_ERROR", "ba_run requires 'code', 'path', or 'in'");
    }
    let root = args.get("root").and_then(Value::as_str).map(PathBuf::from);
    if let (Some(text), Some(save_rel)) = (code, args.get("save_script").and_then(Value::as_str)) {
        let base = root.clone().unwrap_or_else(|| PathBuf::from("."));
        match confine_under(&base, save_rel).and_then(|dest| {
            fs::write(&dest, text.as_bytes())
                .map_err(|e| format!("write '{}': {e}", dest.display()))
        }) {
            Ok(()) => {}
            Err(e) => return err_text("IO_ERROR", &e),
        }
    }

    let is_blood = args.get("blood").and_then(Value::as_bool) == Some(true)
        || path.is_some_and(|p| p.ends_with(".blood"))
        || args
            .get("save_script")
            .and_then(Value::as_str)
            .is_some_and(|p| p.ends_with(".blood"));
    let mut cli = Vec::new();
    push_runtime(&mut cli, runtime_dir, args.get("session").and_then(Value::as_str));
    cli.push("run".into());
    if is_blood {
        cli.push("--blood".into());
    }
    if let Some(p) = path {
        cli.push(p.to_owned());
    } else if code.is_some() {
        cli.push("-".into());
    }
    for inp in &inputs {
        cli.push("--in".into());
        cli.push(inp.clone());
    }
    if let Some(r) = &root {
        cli.push("--root".into());
        cli.push(r.display().to_string());
    }
    if let Some(params) = args.get("params").and_then(Value::as_object) {
        for (k, v) in params {
            cli.push("--set".into());
            let encoded = match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            cli.push(format!("{k}={encoded}"));
        }
    }

    let mut temp_dir: Option<TempDirGuard> = None;
    let mut temp_png: Option<PathBuf> = None;
    let preview = args.get("preview").and_then(Value::as_bool).unwrap_or(false);
    let views = args.get("views").and_then(Value::as_str);
    if preview {
        cli.push("--preview".into());
    }
    if let Some(v) = views {
        cli.push("--views".into());
        cli.push(v.to_owned());
    }
    let want_temp = matches!(args.get("render"), Some(Value::Bool(true)))
        || (args.get("render").is_none() && (preview || views.is_some()));
    if let Some(Value::String(p)) = args.get("render")
        && !p.is_empty()
    {
        cli.push("--render".into());
        cli.push(p.clone());
    } else if want_temp {
        match create_private_temp_dir() {
            Ok(guard) => {
                let tp = guard.0.join("render.png");
                cli.push("--render".into());
                cli.push(tp.display().to_string());
                temp_png = Some(tp);
                temp_dir = Some(guard);
            }
            Err(e) => return err_text("IO_ERROR", &e),
        }
    }
    let temp_guard = temp_dir;
    for (key, flag) in [
        ("size", "--size"),
        ("device", "--device"),
        ("out", "--out"),
        ("save", "--save"),
        ("out_dir", "--out-dir"),
        ("frame_size", "--frame-size"),
    ] {
        if let Some(v) = args.get(key).and_then(Value::as_str)
            && !v.is_empty()
        {
            cli.push(flag.into());
            cli.push(v.to_owned());
        }
    }
    for (key, flag) in [("spp", "--spp"), ("frames", "--frames"), ("frame_spp", "--frame-spp")] {
        if let Some(n) = args.get(key).and_then(Value::as_u64) {
            cli.push(flag.into());
            cli.push(n.to_string());
        }
    }
    if args.get("denoise").and_then(Value::as_bool) == Some(false) {
        cli.push("--no-denoise".into());
    }
    if args.get("qa").and_then(Value::as_bool) == Some(false) {
        cli.push("--no-qa".into());
    }

    let out = match exec(&cli, code, root.as_deref()) {
        Ok(o) => o,
        Err(e) => return err_text("EXEC_ERROR", &e),
    };
    let text = if !out.stdout.trim().is_empty() {
        out.stdout.trim().to_owned()
    } else {
        out.stderr.trim().to_owned()
    };
    let mut content = vec![json!({"type": "text", "text": text})];
    let attach = args.get("attach").and_then(Value::as_bool).unwrap_or(true);
    if out.exit == 0 && attach {
        let base = root.as_deref().unwrap_or_else(|| Path::new("."));
        let parsed = serde_json::from_str::<Value>(&text).unwrap_or(Value::Null);
        let mut extra: Vec<String> = Vec::new();
        for ptr in ["/artifacts/render/path", "/artifacts/contact_sheet/path"] {
            if let Some(s) = parsed.pointer(ptr).and_then(Value::as_str) {
                extra.push(s.to_owned());
            }
        }
        if let Some(files) = parsed
            .pointer("/artifacts/sequence/files")
            .and_then(Value::as_array)
        {
            for s in files.iter().filter_map(Value::as_str) {
                extra.push(s.to_owned());
            }
        }
        if extra.is_empty()
            && let Some(r) = args.get("render").and_then(Value::as_str).filter(|s| !s.is_empty())
        {
            extra.push(r.to_owned());
        }
        let temp_str = temp_png.as_ref().map(|p| p.display().to_string());
        if extra.is_empty()
            && let Some(ref ts) = temp_str
        {
            extra.push(ts.clone());
        }
        let extra_refs: Vec<&str> = extra.iter().map(String::as_str).collect();
        let exempt_dir = temp_guard.as_ref().map(|g| g.0.as_path());
        attach_result_images(&parsed, &extra_refs, base, exempt_dir, &mut content);
    }
    json!({"content": content, "isError": out.exit != 0})
}

fn handle_call(
    args: &Value,
    exec: &CliExec,
    runtime_dir: Option<&Path>,
    default_session: Option<&str>,
) -> Value {
    let Some(command) = args.get("command").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
        return err_text("VALIDATION_ERROR", "ba_call requires a non-empty 'command' string");
    };
    if command.starts_with('-') {
        return err_text("VALIDATION_ERROR", "command cannot start with '-'");
    }
    let root = args.get("root").and_then(Value::as_str).map(PathBuf::from);
    let session = args
        .get("session")
        .and_then(Value::as_str)
        .or(default_session);
    let mut cli = Vec::new();
    push_runtime(&mut cli, runtime_dir, session);
    for token in command.split_whitespace() {
        cli.push(token.to_owned());
    }
    if let Some(extra) = args.get("args").and_then(Value::as_array) {
        for item in extra {
            if let Some(s) = item.as_str() {
                cli.push(s.to_owned());
            } else {
                return err_text("VALIDATION_ERROR", "ba_call 'args' entries must be strings");
            }
        }
    }
    if let Some(params) = args.get("params")
        && params.is_object()
        && !params.as_object().is_some_and(serde_json::Map::is_empty)
    {
        cli.push("--json".into());
        cli.push(params.to_string());
    }
    let out = match exec(&cli, None, root.as_deref()) {
        Ok(o) => o,
        Err(e) => return err_text("EXEC_ERROR", &e),
    };
    let text = if !out.stdout.trim().is_empty() {
        out.stdout.trim().to_owned()
    } else {
        out.stderr.trim().to_owned()
    };
    let mut content = vec![json!({"type": "text", "text": text})];
    let attach = args.get("attach").and_then(Value::as_bool).unwrap_or(true);
    if out.exit == 0
        && attach
        && let Ok(parsed) = serde_json::from_str::<Value>(&text)
    {
        let base = root.as_deref().unwrap_or_else(|| Path::new("."));
        attach_result_images(&parsed, &[], base, None, &mut content);
    }
    json!({"content": content, "isError": out.exit != 0})
}

fn handle_guide(args: &Value, exec: &CliExec) -> Value {
    if args.get("errors").and_then(Value::as_bool) == Some(true)
        || args.get("topic").and_then(Value::as_str) == Some("errors")
    {
        return ok_text(error_catalog().to_string());
    }
    if let Some(cmd) = args.get("describe").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        let full = args.get("full").and_then(Value::as_bool).unwrap_or(false);
        let registry = SpecRegistry::load_all();
        if full && let Some(spec) = registry.get(cmd) {
            return ok_text(describe_value(spec).to_string());
        }
        let mut cli = vec!["describe".into(), cmd.to_owned()];
        if full {
            cli.push("--full".into());
        }
        return match exec(&cli, None, None) {
            Ok(o) if o.exit == 0 => ok_text(o.stdout),
            Ok(o) => err_text("UNKNOWN_COMMAND", if o.stderr.is_empty() { &o.stdout } else { &o.stderr }),
            Err(e) => err_text("EXEC_ERROR", &e),
        };
    }
    if let Some(q) = args.get("search").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        let cli = vec!["search".into(), q.to_owned()];
        let mut out_text = match exec(&cli, None, None) {
            Ok(o) => if o.stdout.trim().is_empty() { o.stderr } else { o.stdout },
            Err(e) => return err_text("EXEC_ERROR", &e),
        };
        // Also scan native ba.shape guide topics so script APIs (mat.graph, rig, dof, cloth, sky) are searchable!
        if let Ok(g) = exec(&["guide".into(), "all".into()], None, None) && g.exit == 0 {
            let ql = q.to_ascii_lowercase();
            let hits: Vec<&str> = g.stdout.lines().filter(|l| l.to_ascii_lowercase().contains(&ql)).take(32).collect();
            if !hits.is_empty() {
                out_text.push_str("
--- ba.shape guide matches (call ba_guide with topic: shape|materials|shaders|rig|scene|qa|run) ---
");
                out_text.push_str(&hits.join("
"));
            }
        }
        return ok_text(out_text);
    }
    let topic = args.get("topic").and_then(Value::as_str).unwrap_or("list");
    let cli = match topic {
        "" | "list" => vec!["guide".into(), "--list".into()],
        "commands" => vec!["commands".into()],
        other => vec!["guide".into(), other.to_owned()],
    };
    match exec(&cli, None, None) {
        Ok(o) if o.exit == 0 => ok_text(o.stdout),
        Ok(o) => err_text("UNKNOWN_TOPIC", if o.stderr.is_empty() { &o.stdout } else { &o.stderr }),
        Err(e) => err_text("EXEC_ERROR", &e),
    }
}

fn handle_status(
    args: &Value,
    exec: &CliExec,
    runtime_dir: Option<&Path>,
    default_session: Option<&str>,
) -> Value {
    let action = args.get("action").and_then(Value::as_str).unwrap_or("status");
    let root = args.get("root").and_then(Value::as_str).map(PathBuf::from);
    let session = args
        .get("session")
        .and_then(Value::as_str)
        .or(default_session);
    match action {
        "image" => {
            let Some(rel) = args.get("path").and_then(Value::as_str) else {
                return err_text("VALIDATION_ERROR", "ba_status action 'image' requires 'path'");
            };
            let base = root.as_deref().unwrap_or_else(|| Path::new("."));
            let resolved = match confine_under(base, rel) {
                Ok(p) => p,
                Err(e) => return err_text("PERMISSION_DENIED", &e),
            };
            match read_image_block(&resolved) {
                Ok((block, bytes)) => json!({
                    "content": [
                        {"type": "text", "text": json!({"ok": true, "path": resolved, "bytes": bytes}).to_string()},
                        block
                    ],
                    "isError": false
                }),
                Err(e) => err_text("IO_ERROR", &e),
            }
        }
        "ls" => {
            let base = root.unwrap_or_else(|| PathBuf::from("."));
            let target = match args.get("path").and_then(Value::as_str) {
                Some(rel) if !rel.is_empty() && rel != "." => match confine_under(&base, rel) {
                    Ok(p) => p,
                    Err(e) => return err_text("PERMISSION_DENIED", &e),
                },
                _ => match fs::canonicalize(&base) {
                    Ok(p) => p,
                    Err(e) => return err_text("IO_ERROR", &format!("cannot read '{}': {e}", base.display())),
                },
            };
            let mut entries = Vec::new();
            match fs::read_dir(&target) {
                Ok(iter) => {
                    for entry in iter.flatten() {
                        let meta = entry.metadata().ok();
                        let name = entry.file_name().to_string_lossy().into_owned();
                        let kind = if meta.as_ref().is_some_and(|m| m.is_dir()) { "dir" } else { "file" };
                        let bytes = meta.as_ref().map_or(0, |m| m.len());
                        entries.push(json!({"name": name, "kind": kind, "bytes": bytes}));
                    }
                    entries.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
                    ok_text(json!({"ok": true, "path": target, "entries": entries}).to_string())
                }
                Err(e) => err_text("IO_ERROR", &format!("read_dir: {e}")),
            }
        }
        "read" => {
            let Some(rel) = args.get("path").and_then(Value::as_str) else {
                return err_text("VALIDATION_ERROR", "ba_status action 'read' requires 'path'");
            };
            let Some(r) = &root else {
                return err_text("VALIDATION_ERROR", "ba_status action 'read' requires 'root' to confine file access");
            };
            let resolved = match confine_under(r, rel) {
                Ok(p) => p,
                Err(e) => return err_text("PERMISSION_DENIED", &e),
            };
            let max_bytes = MAX_REPLY_BYTES;
            let file = match File::open(&resolved) {
                Ok(f) => f,
                Err(e) => return err_text("IO_ERROR", &format!("open: {e}")),
            };
            let mut buf = Vec::new();
            if let Err(e) = file.take(max_bytes as u64 + 1).read_to_end(&mut buf) {
                return err_text("IO_ERROR", &format!("read: {e}"));
            }
            if buf.len() > max_bytes {
                return err_text("REPLY_TOO_LARGE", "file exceeds MCP JSON-RPC reply frame budget");
            }
            let text = String::from_utf8_lossy(&buf).into_owned();
            ok_text(text)
        }
        _ => {
            let mut cli = Vec::new();
            push_runtime(&mut cli, runtime_dir, if matches!(action, "sessions" | "gpu") { None } else { session });
            match action {
                "status" => cli.push("status".into()),
                "sessions" => cli.push("session.list".into()),
                "gpu" => {
                    cli.push("gpu".into());
                    cli.push("status".into());
                }
                "jobs" => cli.push("job.list".into()),
                "wait" | "cancel" => {
                    let Some(jid) = args.get("job_id").and_then(Value::as_str) else {
                        return err_text("VALIDATION_ERROR", &format!("ba_status action '{action}' requires 'job_id'"));
                    };
                    cli.push(if action == "wait" { "job.wait" } else { "job.cancel" }.into());
                    let mut p = json!({"job_id": jid});
                    if action == "wait"
                        && let Some(ms) = args.get("timeout_ms").and_then(Value::as_u64)
                    {
                        p["timeout_s"] = json!(ms as f64 / 1000.0);
                    }
                    cli.push("--json".into());
                    cli.push(p.to_string());
                }
                other => return err_text("VALIDATION_ERROR", &format!("unknown ba_status action '{other}'")),
            }
            match exec(&cli, None, root.as_deref()) {
                Ok(o) => {
                    let text = if !o.stdout.trim().is_empty() { o.stdout.trim().to_owned() } else { o.stderr.trim().to_owned() };
                    json!({"content": [{"type": "text", "text": text}], "isError": o.exit != 0})
                }
                Err(e) => err_text("EXEC_ERROR", &e),
            }
        }
    }
}