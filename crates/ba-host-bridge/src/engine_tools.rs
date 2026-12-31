//! Thin stateless engine-tool opcodes (50..=62) for the pure-Blood control plane.
//!
//! Wire conventions: lp(x) is u32 LE len + bytes; BSL1 is
//! u32 LE count + lp(item)*. Return codes follow the bridge contract:
//! 0 success (TLS_OUT carries the payload), 1 structured engine/domain
//! error, -1 malformed bridge payload or internal failure.

use crate::{decode_bsl, encode_bsl, read_lp, set_err, set_err_vec, set_out, set_out_vec};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

const RT_STATIC_DATA: u32 = 50;
const RT_EDIT_OP: u32 = 51;
const RT_EDIT_MEDIA_OP: u32 = 52;
const RT_IMAGE_OP: u32 = 53;
const RT_TEXTURE_OP: u32 = 54;
const RT_FLUID_OP: u32 = 55;
const RT_VISUAL_DIFF_OP: u32 = 56;
const RT_NATIVE_FRAME_OP: u32 = 57;
const RT_EXT_GUIDE_OP: u32 = 58;
const RT_REMOTE_BUNDLE_OP: u32 = 59;
const RT_COMPILE_LEGACY_BLOOD: u32 = 60;
const RT_CLI_ENGINE_INIT: u32 = 61;
const RT_ENGINE_SNAPSHOT: u32 = 62;

#[allow(dead_code)]
struct Entry {
    version: &'static str,
    markdown: &'static str,
}

const CHANGELOG: &[Entry] = include!(concat!(env!("OUT_DIR"), "/changelog.rs"));

fn as_utf8(bytes: &[u8]) -> Result<&str, String> {
    std::str::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 argument: {e}"))
}

fn parse_json(bytes: &[u8]) -> Result<Value, String> {
    serde_json::from_slice(bytes).map_err(|e| e.to_string())
}

fn json_bytes(value: &Value) -> Result<Vec<u8>, String> {
    serde_json::to_vec(value).map_err(|e| e.to_string())
}

fn error_body(
    code: &str,
    message: impl Into<String>,
    hint: Option<&str>,
    details: Option<Value>,
) -> Vec<u8> {
    let body = json!({
        "code": code,
        "message": message.into(),
        "fix_hint": hint,
        "details": details,
    });
    serde_json::to_vec(&body).unwrap_or_else(|_| b"{\"code\":\"INTERNAL_ERROR\",\"message\":\"serialize error\",\"fix_hint\":null,\"details\":null}".to_vec())
}

fn fail_err_json(
    code: &str,
    message: impl Into<String>,
    hint: Option<&str>,
    details: Option<Value>,
) -> i32 {
    set_out_vec(error_body(code, message, hint, details));
    1
}

fn command_error_json(err: &ba_core::engine_abi::CommandError) -> Vec<u8> {
    error_body(
        err.code.as_str(),
        err.message.clone(),
        err.fix_hint.as_deref(),
        err.details.clone(),
    )
}

fn read_u8(data: &[u8]) -> Result<u8, String> {
    data.first()
        .copied()
        .ok_or_else(|| "truncated u8".to_string())
}

fn read_u64_le(data: &[u8]) -> Result<(u64, &[u8]), String> {
    if data.len() < 8 {
        return Err("truncated u64 LE".to_string());
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&data[..8]);
    Ok((u64::from_le_bytes(b), &data[8..]))
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_lp_bytes(out: &mut Vec<u8>, data: &[u8]) {
    push_u32(out, data.len() as u32);
    out.extend_from_slice(data);
}

fn hex64(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    let bytes = s.as_bytes();
    for (i, pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
        let digit = |b: u8| -> Option<u8> {
            match b {
                b'0'..=b'9' => Some(b - b'0'),
                b'a'..=b'f' => Some(b - b'a' + 10),
                b'A'..=b'F' => Some(b - b'A' + 10),
                _ => None,
            }
        };
        out[i] = (digit(pair[0])? << 4) | digit(pair[1])?;
    }
    Some(out)
}

fn is_hex64(s: &str) -> bool {
    hex64(s).is_some()
}

fn decode_hex_any(s: &str) -> Option<Vec<u8>> {
    let raw = s.strip_prefix("hex:").unwrap_or(s);
    if !raw.len().is_multiple_of(2) || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let d = |b: u8| -> u8 {
            match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => 0,
            }
        };
        out.push((d(pair[0]) << 4) | d(pair[1]));
    }
    Some(out)
}

pub(crate) fn dispatch(op: u32, payload: &[u8]) -> i32 {
    match op {
        RT_STATIC_DATA => rt_static_data(payload),
        RT_EDIT_OP => rt_edit_op(payload),
        RT_EDIT_MEDIA_OP => rt_edit_media_op(payload),
        RT_IMAGE_OP => rt_image_op(payload),
        RT_TEXTURE_OP => rt_texture_op(payload),
        RT_FLUID_OP => rt_fluid_op(payload),
        RT_VISUAL_DIFF_OP => rt_visual_diff_op(payload),
        RT_NATIVE_FRAME_OP => rt_native_frame_op(payload),
        RT_EXT_GUIDE_OP => rt_ext_guide_op(payload),
        RT_REMOTE_BUNDLE_OP => rt_remote_bundle_op(payload),
        RT_COMPILE_LEGACY_BLOOD => rt_compile_legacy_blood(payload),
        RT_CLI_ENGINE_INIT => rt_cli_engine_init(payload),
        RT_ENGINE_SNAPSHOT => rt_engine_snapshot(payload),
        other => {
            set_err(format!("unknown engine_tools opcode {other}"));
            -1
        }
    }
}

// ---------------------------------------------------------------------------
// 50 RT_STATIC_DATA
// ---------------------------------------------------------------------------

const GUIDE_MD: &str = include_str!("../../../blood/ba-spec/guide.md");
const SIGNING_PUB: &str = include_str!("../../../.github/release/signing.pub");

fn rt_static_data(payload: &[u8]) -> i32 {
    let sub = match read_u8(payload) {
        Ok(s) => s,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    match sub {
        1 => {
            set_out(GUIDE_MD.as_bytes());
            0
        }
        2 => {
            let mut items: Vec<&[u8]> = Vec::with_capacity(CHANGELOG.len() * 2);
            for entry in CHANGELOG {
                items.push(entry.version.as_bytes());
                items.push(entry.markdown.as_bytes());
            }
            match encode_bsl(items) {
                Ok(buf) => {
                    set_out_vec(buf);
                    0
                }
                Err(e) => {
                    set_err(e);
                    -1
                }
            }
        }
        3 => {
            set_out(SIGNING_PUB.as_bytes());
            0
        }
        4 => match serde_json::to_vec(&json!(ba_cloth_gpu::PRESETS)) {
            Ok(bytes) => {
                set_out_vec(bytes);
                0
            }
            Err(e) => {
                set_err(e.to_string());
                -1
            }
        },
        5 => match serde_json::to_vec(&json!(ba_cloth_gpu::softbody::PRESETS)) {
            Ok(bytes) => {
                set_out_vec(bytes);
                0
            }
            Err(e) => {
                set_err(e.to_string());
                -1
            }
        },
        6 => {
            let items = [
                env!("BA_BUILD_VERSION"),
                env!("BA_BUILD_COMMIT"),
                env!("BA_BUILD_DATE"),
                env!("BA_COMMIT_TIME"),
                option_env!("BA_FARM_COMMIT").unwrap_or(""),
            ];
            match encode_bsl(items) {
                Ok(buf) => {
                    set_out_vec(buf);
                    0
                }
                Err(e) => {
                    set_err(e);
                    -1
                }
            }
        }
        7 => match encode_bsl(ba_edit::ACTIONS.iter().copied()) {
            Ok(buf) => {
                set_out_vec(buf);
                0
            }
            Err(e) => {
                set_err(e);
                -1
            }
        },
        8 => match crate::bku2_session::build_ext_list_bytes() {
            Ok(bytes) => {
                set_out_vec(bytes);
                0
            }
            Err(e) => {
                set_err(e.to_string());
                -1
            }
        },
        other => {
            set_err(format!("unknown RT_STATIC_DATA subopcode {other}"));
            -1
        }
    }
}

// ---------------------------------------------------------------------------
// 51 RT_EDIT_OP
// ---------------------------------------------------------------------------

fn rt_edit_op(payload: &[u8]) -> i32 {
    let sub = match read_u8(payload) {
        Ok(s) => s,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    let rest = &payload[1..];
    let result = match sub {
        1 => edit_op_request(rest),
        2 => edit_op_export(rest),
        3 => edit_op_snapshot_rev(rest),
        4 => edit_op_directory(rest),
        5 => edit_op_contact_sheet(rest),
        6 => edit_op_mcp_request(rest),
        other => Err(format!("unknown RT_EDIT_OP subopcode {other}")),
    };
    match result {
        Ok(bytes) => {
            set_out_vec(bytes);
            0
        }
        Err(e) => {
            set_err(e);
            1
        }
    }
}

fn edit_op_request(rest: &[u8]) -> Result<Vec<u8>, String> {
    let value = parse_json(rest)?;
    let obj = value
        .as_object()
        .ok_or("edit request expects a JSON object")?;
    let project = obj
        .get("project")
        .and_then(Value::as_str)
        .ok_or("edit request requires 'project'")?;
    let request = obj
        .get("request")
        .cloned()
        .ok_or("edit request requires 'request'")?;
    let response = if request["action"] == "build" && request["args"].get("conform").is_some() {
        let cwd = std::env::current_dir().ok();
        ba_edit::request_with_media_root(Path::new(project), cwd.as_deref(), request)
    } else {
        ba_edit::request(Path::new(project), request)
    }
    .map_err(|e| format!("{e:#}"))?;
    json_bytes(&response)
}

fn edit_op_export(rest: &[u8]) -> Result<Vec<u8>, String> {
    let value = parse_json(rest)?;
    let obj = value
        .as_object()
        .ok_or("edit export expects a JSON object")?;
    let project = obj
        .get("project")
        .and_then(Value::as_str)
        .ok_or("edit export requires 'project'")?;
    let options = obj.get("options").cloned().unwrap_or_else(|| json!({}));
    let opts = options
        .as_object()
        .ok_or("edit export 'options' must be an object")?;
    if opts.get("id").is_some_and(|v| !v.is_null()) {
        return Err("export does not accept --id".to_string());
    }
    let output = obj
        .get("output")
        .and_then(Value::as_str)
        .or_else(|| opts.get("out").and_then(Value::as_str))
        .ok_or("export requires --out DIR")?;
    let out = ba_core::engine_abi::platform::expand_home(output);
    let rev = obj
        .get("rev")
        .and_then(Value::as_u64)
        .or_else(|| opts.get("rev").and_then(Value::as_u64));
    let gpu = match opts.get("gpu") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => match s.to_ascii_lowercase().as_str() {
            "auto" => true,
            "true" => true,
            "false" => false,
            other => {
                return Err(format!(
                    "--gpu requires auto, true or false (got '{other}')"
                ));
            }
        },
        Some(_) => return Err("--gpu requires auto, true or false".to_string()),
    };
    let audio_only = opts
        .get("audio_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut stems: Vec<String> = Vec::new();
    match opts.get("stems") {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => {
            for item in items {
                let s = item.as_str().ok_or("--stems expects strings")?;
                stems.push(s.to_string());
            }
        }
        Some(Value::String(s)) => {
            for item in s.split(',').map(str::trim).filter(|x| !x.is_empty()) {
                stems.push(item.to_string());
            }
        }
        Some(_) => return Err("--stems expects strings".to_string()),
    }
    if !audio_only && !stems.is_empty() {
        return Err("--stem and --stems require --audio-only".to_string());
    }
    let p = ba_edit::Project::open(project)
        .map_err(|e| format!("{e:#}"))?
        .with_gpu(gpu);
    let response = if audio_only {
        p.export_audio(&out, rev, &stems)
    } else {
        p.export_take(&out, rev)
    }
    .map_err(|e| format!("{e:#}"))?;
    json_bytes(&response)
}

fn edit_op_snapshot_rev(rest: &[u8]) -> Result<Vec<u8>, String> {
    let dir = as_utf8(rest)?;
    let p = ba_edit::Project::open(dir).map_err(|e| format!("{e:#}"))?;
    let revision = p.snapshot().map_err(|e| format!("{e:#}"))?.revision;
    Ok(revision.to_le_bytes().to_vec())
}

fn edit_resolve_directory(raw: &str) -> Result<PathBuf, String> {
    let mut path = if raw.trim().is_empty() {
        std::env::current_dir().map_err(|e| e.to_string())?
    } else {
        ba_core::engine_abi::platform::expand_home(raw)
    };
    if path.file_name().is_some_and(|name| name == "project.json")
        && let Some(parent) = path.parent()
    {
        path = if parent.as_os_str().is_empty() {
            PathBuf::from(".")
        } else {
            parent.to_path_buf()
        };
    }
    let path = ba_edit::lineage::edit_directory(&path).map_err(|e| format!("{e:#}"))?;
    let resolved = std::fs::canonicalize(&path)
        .or_else(|_| std::path::absolute(&path))
        .map_err(|e| e.to_string())?;
    Ok(resolved)
}

fn edit_op_directory(rest: &[u8]) -> Result<Vec<u8>, String> {
    let raw = as_utf8(rest)?;
    let dir = edit_resolve_directory(raw)?;
    Ok(dir.to_string_lossy().into_owned().into_bytes())
}

fn edit_op_contact_sheet(rest: &[u8]) -> Result<Vec<u8>, String> {
    use ba_imaging::sequence::{frame_from_file_name, wildcard_match};
    use ba_imaging::{ContactSheetOptions, ContactSheetTile, compose_contact_sheet_with};

    let value = parse_json(rest)?;
    let obj = value
        .as_object()
        .ok_or("contact_sheet expects a JSON object")?;
    let project_raw = obj.get("project").and_then(Value::as_str).unwrap_or(".");
    let mut project = ba_core::engine_abi::platform::expand_home(project_raw);
    if project
        .file_name()
        .is_some_and(|name| name == "project.json")
        && let Some(parent) = project.parent()
    {
        project = if parent.as_os_str().is_empty() {
            PathBuf::from(".")
        } else {
            parent.to_path_buf()
        };
    }
    let images = obj
        .get("images")
        .and_then(Value::as_str)
        .ok_or("contact_sheet requires 'images'")?
        .to_string();
    let cols = obj.get("cols").and_then(Value::as_u64).unwrap_or(0) as usize;
    let rows = match obj.get("rows") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .ok_or("contact_sheet 'rows' must be an unsigned integer")? as usize,
        ),
    };
    let labels = match obj.get("labels") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => s != "false",
        Some(_) => true,
    };
    let out = obj
        .get("out")
        .and_then(Value::as_str)
        .map(ba_core::engine_abi::platform::expand_home)
        .unwrap_or_else(|| PathBuf::from("contact.png"));

    let raw = Path::new(&images);
    let (dir, pattern) = if raw.is_absolute() {
        let parent = raw.parent().unwrap_or(Path::new("/")).to_path_buf();
        let pat = raw
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("*")
            .to_owned();
        (parent, pat)
    } else if let Some((d, pat)) = images.rsplit_once('/') {
        let base = project.join(d);
        let dir = if base.is_dir() {
            base
        } else {
            PathBuf::from(d)
        };
        (dir, pat.to_owned())
    } else {
        (project.clone(), images.clone())
    };
    let mut matches: Vec<(Option<i64>, String, PathBuf)> = Vec::new();
    let entries = std::fs::read_dir(&dir)
        .map_err(|e| format!("edit failed: reading '{}': {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("edit failed: {e}"))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if wildcard_match(&pattern, &name) {
            let frame = frame_from_file_name(&path).map(i64::from);
            matches.push((frame, name, path));
        }
    }
    matches.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    if matches.is_empty() {
        return Err(format!(
            "edit failed: no images matched '{}' in '{}'",
            images,
            dir.display()
        ));
    }
    if let Some(rows) = rows
        && cols > 0
    {
        let cap = cols.saturating_mul(rows).max(1);
        if matches.len() > cap {
            let total = matches.len();
            let sampled: Vec<_> = (0..cap)
                .map(|idx| {
                    let pos = if cap == 1 {
                        0
                    } else {
                        idx * (total - 1) / (cap - 1)
                    };
                    matches[pos].clone()
                })
                .collect();
            matches = sampled;
        }
    }
    let tiles: Vec<ContactSheetTile> = matches
        .into_iter()
        .map(|(_, name, path)| ContactSheetTile::with_label(path, name))
        .collect();
    let opts = ContactSheetOptions {
        cols,
        border: 4,
        draw_labels: labels,
        ..ContactSheetOptions::default()
    };
    let info = compose_contact_sheet_with(&tiles, &opts, &out)
        .map_err(|e| format!("edit failed: {e:#}"))?;
    let result = json!({
        "ok": true,
        "contact": info.path,
        "out": info.path,
        "width": info.width,
        "height": info.height,
        "cols": info.cols,
        "rows": info.rows,
        "tiles": info.tiles,
        "bytes": info.bytes,
    });
    json_bytes(&result)
}

fn edit_op_mcp_request(rest: &[u8]) -> Result<Vec<u8>, String> {
    let value = parse_json(rest)?;
    let obj = value
        .as_object()
        .ok_or("mcp_request expects a JSON object")?;
    let project = obj
        .get("project")
        .and_then(Value::as_str)
        .ok_or("mcp_request requires 'project'")?;
    let arguments = if let Some(Value::Object(args)) = obj.get("arguments") {
        Value::Object(args.clone())
    } else {
        let mut input = Map::new();
        if let Some(action) = obj.get("action") {
            input.insert("action".into(), action.clone());
        }
        if let Some(rev) = obj.get("rev") {
            input.insert("rev".into(), rev.clone());
        }
        if let Some(id) = obj.get("id") {
            input.insert("id".into(), id.clone());
        }
        if let Some(args) = obj.get("args") {
            input.insert("args".into(), args.clone());
        } else if let Some(params) = obj.get("params") {
            if let Value::Object(p) = params {
                if p.contains_key("action")
                    || p.contains_key("args")
                    || p.contains_key("rev")
                    || p.contains_key("id")
                {
                    for key in ["action", "rev", "id", "args"] {
                        if let Some(v) = p.get(key) {
                            input.entry(key.to_string()).or_insert_with(|| v.clone());
                        }
                    }
                } else {
                    input.insert("args".into(), params.clone());
                }
            } else if !params.is_null() {
                input.insert("args".into(), params.clone());
            }
        }
        Value::Object(input)
    };
    let response =
        ba_edit::request(Path::new(project), arguments).map_err(|e| format!("edit failed: {e}"))?;
    json_bytes(&response)
}

// ---------------------------------------------------------------------------
// 58 RT_EXT_GUIDE_OP
// ---------------------------------------------------------------------------

fn rt_ext_guide_op(payload: &[u8]) -> i32 {
    let sub = match read_u8(payload) {
        Ok(s) => s,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    let rest = &payload[1..];
    match sub {
        1 => {
            let (cwd_bytes, _) = if rest.is_empty() {
                (&[][..], &[][..])
            } else {
                match read_lp(rest) {
                    Ok(v) => v,
                    Err(e) => {
                        set_err(e);
                        return -1;
                    }
                }
            };
            let cwd_raw = match as_utf8(cwd_bytes) {
                Ok(s) => s,
                Err(e) => {
                    set_err(e);
                    return -1;
                }
            };
            let cwd = ext_guide_cwd(cwd_raw);
            let guides = ba_data_abi::ext::native_v2::discover_guides(&[], cwd.as_deref());
            let arr: Vec<Value> = guides
                .iter()
                .map(|g| {
                    json!({
                        "id": g.id,
                        "dir_name": g.dir_name,
                        "summary": g.summary,
                        "root_dir": g.root_dir.to_string_lossy(),
                        "path": g.path.to_string_lossy(),
                        "subguides": g.subguides.iter().map(|s| json!({
                            "topic": s.topic,
                            "path": s.path.to_string_lossy(),
                        })).collect::<Vec<_>>(),
                    })
                })
                .collect();
            match json_bytes(&Value::Array(arr)) {
                Ok(bytes) => {
                    set_out_vec(bytes);
                    0
                }
                Err(e) => {
                    set_err(e);
                    -1
                }
            }
        }
        2 => ext_guide_read_topic(rest),
        3 => ext_guide_search(rest),
        other => {
            set_err(format!("unknown RT_EXT_GUIDE_OP subopcode {other}"));
            -1
        }
    }
}

fn ext_guide_cwd(cwd_raw: &str) -> Option<PathBuf> {
    if cwd_raw.trim().is_empty() {
        std::env::current_dir().ok()
    } else {
        Some(PathBuf::from(cwd_raw))
    }
}

fn ext_guide_render_root(
    guide: &ba_data_abi::ext::native_v2::ExtensionGuide,
) -> Result<String, (u8, String)> {
    let body = std::fs::read_to_string(&guide.path).map_err(|err| {
        (
            2u8,
            format!(
                "Failed to read guide for extension '{}' at {}: {err}",
                guide.id,
                guide.path.display()
            ),
        )
    })?;
    let mut out = format!(
        "Extension directory: {}\n\n{body}",
        guide.root_dir.display()
    );
    let topics = ba_data_abi::ext::native_v2::guide_topic_names(guide, &body);
    if !topics.is_empty() {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&format!(
            "\nTopics (run: ba guide {} <topic>): {}\n",
            guide.id,
            topics.join(", ")
        ));
    }
    Ok(out)
}

fn ext_guide_render_topic(
    guide: &ba_data_abi::ext::native_v2::ExtensionGuide,
    topic: &str,
) -> Result<String, (u8, String)> {
    let trimmed = topic.trim();
    let io_err = |path: &Path, err: std::io::Error| {
        (
            2u8,
            format!(
                "Failed to read guide for extension '{}' at {}: {err}",
                guide.id,
                path.display()
            ),
        )
    };
    if trimmed.eq_ignore_ascii_case("all") {
        let body = std::fs::read_to_string(&guide.path).map_err(|e| io_err(&guide.path, e))?;
        let mut out = format!(
            "Extension directory: {}\n\n{body}",
            guide.root_dir.display()
        );
        for sub in &guide.subguides {
            let sub_body = std::fs::read_to_string(&sub.path).map_err(|e| io_err(&sub.path, e))?;
            if !out.ends_with('\n') {
                out.push('\n');
            }
            out.push('\n');
            out.push_str(&sub_body);
        }
        return Ok(out);
    }
    if let Some(sub) = ba_data_abi::ext::native_v2::find_subguide(guide, trimmed) {
        return std::fs::read_to_string(&sub.path).map_err(|e| io_err(&sub.path, e));
    }
    let body = std::fs::read_to_string(&guide.path).map_err(|e| io_err(&guide.path, e))?;
    if let Some(section) = ba_data_abi::ext::native_v2::find_guide_section(&body, trimmed) {
        return Ok(section);
    }
    let valid = ba_data_abi::ext::native_v2::guide_topic_names(guide, &body);
    let hint = if valid.is_empty() {
        format!(
            "Extension '{}' has no sub-topics. Run: ba guide {}.",
            guide.id, guide.id
        )
    } else {
        format!(
            "Valid topics for {}: {} (or all). Run: ba guide {} <topic>.",
            guide.id,
            valid.join(", "),
            guide.id
        )
    };
    Err((
        1u8,
        format!(
            "extension '{}' has no guide topic '{}' | fix: {}",
            guide.id, trimmed, hint
        ),
    ))
}

fn ext_guide_read_topic(rest: &[u8]) -> i32 {
    let parse = || -> Result<(String, String, Option<String>), String> {
        let (cwd_b, rest) = read_lp(rest)?;
        let (spec_b, tail) = read_lp(rest)?;
        let cwd = as_utf8(cwd_b)?.to_string();
        let spec = as_utf8(spec_b)?.trim().to_string();
        let explicit = if tail.is_empty() {
            None
        } else {
            let (topic_b, _) = read_lp(tail)?;
            Some(as_utf8(topic_b)?.to_string())
        };
        Ok((cwd, spec, explicit))
    };
    let (cwd_raw, spec, explicit_topic) = match parse() {
        Ok(v) => v,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    let cwd = ext_guide_cwd(&cwd_raw);
    let guides = ba_data_abi::ext::native_v2::discover_guides(&[], cwd.as_deref());
    let mut topic = explicit_topic;
    let mut guide = if topic.is_some() {
        ba_data_abi::ext::native_v2::find_guide(&guides, &spec).cloned()
    } else if let Some(found) = ba_data_abi::ext::native_v2::find_guide(&guides, &spec).cloned() {
        Some(found)
    } else if let Some((a, b)) = spec.split_once(' ') {
        match ba_data_abi::ext::native_v2::find_guide(&guides, a).cloned() {
            Some(found) => {
                topic = Some(b.trim().to_string());
                Some(found)
            }
            None => None,
        }
    } else {
        None
    };
    if guide.is_none() && topic.is_none() {
        guide = ba_data_abi::ext::native_v2::find_guide(&guides, &spec).cloned();
    }
    let guide = match guide {
        Some(g) => g,
        None => {
            set_err(format!("unknown extension guide '{}'", spec));
            return 1;
        }
    };
    let result = match topic.as_deref() {
        Some(t) if !t.is_empty() => ext_guide_render_topic(&guide, t),
        _ => ext_guide_render_root(&guide),
    };
    match result {
        Ok(text) => {
            set_out(text.into_bytes());
            0
        }
        Err((rc, msg)) => {
            set_err(msg);
            rc as i32
        }
    }
}

fn search_guide_text(
    label: &str,
    id_lower: &str,
    topic_lower: Option<&str>,
    text: &str,
    words: &[String],
    hits: &mut Vec<String>,
) -> bool {
    let mut section = String::new();
    let mut section_lower = String::new();
    let mut matched_line = false;
    for (idx, raw_line) in text.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let is_heading = trimmed.starts_with('#');
        if is_heading {
            let heading = trimmed.trim_start_matches('#').trim();
            if !heading.is_empty() {
                section = heading.to_owned();
                section_lower = section.to_ascii_lowercase();
            }
        }
        let line_lower = trimmed.to_ascii_lowercase();
        let line_has_any = words.iter().any(|w| line_lower.contains(w.as_str()));
        let all_match = words.iter().all(|w| {
            line_lower.contains(w.as_str())
                || section_lower.contains(w.as_str())
                || id_lower.contains(w.as_str())
                || topic_lower.is_some_and(|t| t.contains(w.as_str()))
        });
        if line_has_any && all_match {
            matched_line = true;
            let line_no = idx + 1;
            if !is_heading && !section.is_empty() {
                hits.push(format!(
                    "ba guide {label}\textension-guide\t{label}:{line_no} [{section}] {trimmed}"
                ));
            } else {
                hits.push(format!(
                    "ba guide {label}\textension-guide\t{label}:{line_no} {trimmed}"
                ));
            }
        }
    }
    matched_line
}

fn ext_guide_search(rest: &[u8]) -> i32 {
    let parse = || -> Result<(String, String), String> {
        let (cwd_b, rest) = read_lp(rest)?;
        let (query_b, _) = read_lp(rest)?;
        Ok((as_utf8(cwd_b)?.to_string(), as_utf8(query_b)?.to_string()))
    };
    let (cwd_raw, query) = match parse() {
        Ok(v) => v,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    let words: Vec<String> = query
        .split_whitespace()
        .map(str::to_ascii_lowercase)
        .collect();
    if words.is_empty() {
        set_out(b"[]");
        return 0;
    }
    let cwd = ext_guide_cwd(&cwd_raw);
    let guides = ba_data_abi::ext::native_v2::discover_guides(&[], cwd.as_deref());
    let mut hits: Vec<String> = Vec::new();
    for guide in &guides {
        let Ok(text) = std::fs::read_to_string(&guide.path) else {
            continue;
        };
        let id_lower = guide.id.to_ascii_lowercase();
        let mut matched_any =
            search_guide_text(&guide.id, &id_lower, None, &text, &words, &mut hits);
        for sub in &guide.subguides {
            let Ok(sub_text) = std::fs::read_to_string(&sub.path) else {
                continue;
            };
            let label = format!("{} {}", guide.id, sub.topic);
            let sub_matched = search_guide_text(
                &label,
                &id_lower,
                Some(sub.topic.as_str()),
                &sub_text,
                &words,
                &mut hits,
            );
            if sub_matched {
                matched_any = true;
            } else if words.iter().any(|w| sub.topic.contains(w.as_str()))
                && words
                    .iter()
                    .all(|w| sub.topic.contains(w.as_str()) || id_lower.contains(w.as_str()))
            {
                matched_any = true;
                hits.push(format!("ba guide {label}\textension-guide\t{label}"));
            }
        }
        if !matched_any && words.iter().all(|w| id_lower.contains(w.as_str())) {
            let desc = if guide.summary.is_empty() {
                guide.id.as_str()
            } else {
                guide.summary.as_str()
            };
            hits.push(format!("ba guide {}\textension-guide\t{desc}", guide.id));
        }
    }
    match json_bytes(&json!(hits)) {
        Ok(bytes) => {
            set_out_vec(bytes);
            0
        }
        Err(e) => {
            set_err(e);
            -1
        }
    }
}

// ---------------------------------------------------------------------------
// 57 RT_VISUAL_DIFF_OP
// ---------------------------------------------------------------------------

fn rt_visual_diff_op(payload: &[u8]) -> i32 {
    let params: Value = match parse_json(payload) {
        Ok(v) => v,
        Err(e) => {
            set_err(format!("invalid JSON: {e}"));
            return 1;
        }
    };
    if let Err(e) = ba_commands::native_core_ops::spatial::visual_diff::validate(&params) {
        set_err(e.message);
        return 1;
    }
    let temp = match tempfile::tempdir() {
        Ok(t) => t,
        Err(e) => {
            set_err(format!("cannot create diff scratch directory: {e}"));
            return 1;
        }
    };
    let owned = match ba_commands::engine_os::OwnedDir::create(&temp.path().join("ba-diff")) {
        Ok(o) => o,
        Err(e) => {
            set_err(format!("cannot create diff scratch directory: {e}"));
            return 1;
        }
    };
    let mut state = ba_commands::SessionState::in_dir("ba-diff", owned);
    let mut engine = match ba_commands::NativeEngine::init_default(false) {
        Ok(e) => e,
        Err(e) => {
            set_err(format!("{e:#}"));
            return 1;
        }
    };
    let mut config = ba_core::engine_abi::BaConfig::default();
    let specs = ba_commands::spec_abi::SpecRegistry::load_all();
    let handlers = ba_commands::HandlerRegistry::new();
    let names = handlers.names();
    let mut ctx = ba_commands::CommandContext {
        engine: &mut engine,
        state: &mut state,
        config: &mut config,
        registry: &specs,
        registered_commands: &names,
    };
    match ba_commands::native_core_ops::spatial::visual_diff::handle(&mut ctx, &params) {
        Ok(value) => match json_bytes(&value) {
            Ok(bytes) => {
                set_out_vec(bytes);
                0
            }
            Err(e) => {
                set_err(e);
                -1
            }
        },
        Err(e) => {
            set_err(e.message);
            1
        }
    }
}

// ---------------------------------------------------------------------------
// 60 RT_COMPILE_LEGACY_BLOOD
// ---------------------------------------------------------------------------

fn rt_compile_legacy_blood(payload: &[u8]) -> i32 {
    let items = match decode_bsl(payload) {
        Ok(v) => v,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    if items.len() < 4 {
        set_err(format!(
            "RT_COMPILE_LEGACY_BLOOD expects BSL1 [runtime_root, source, display_name, project_cwd, mod_k, mod_v, ...], got {} items",
            items.len()
        ));
        return -1;
    }
    if (items.len() - 4) % 2 != 0 {
        set_err("RT_COMPILE_LEGACY_BLOOD module key/value list has an odd item count");
        return -1;
    }
    let runtime_root = Path::new(&items[0]);
    let source = &items[1];
    let display_name = &items[2];
    let project_cwd = (!items[3].is_empty()).then(|| Path::new(&items[3]));
    let mut modules: Vec<(String, String)> = Vec::new();
    let mut i = 4;
    while i + 1 < items.len() {
        modules.push((items[i].clone(), items[i + 1].clone()));
        i += 2;
    }
    match ba_commands::blood_compile::compile_or_cached_with_modules_in(
        runtime_root,
        source,
        display_name,
        &modules,
        project_cwd,
    ) {
        Ok(c) => {
            let hit = if c.cache_hit { "1" } else { "0" };
            let compile_ms = format!("{:.2}", c.compile_ms);
            let path = c.plugin_path.to_string_lossy().into_owned();
            match encode_bsl([
                path.as_str(),
                c.artifact_hash.as_str(),
                compile_ms.as_str(),
                hit,
            ]) {
                Ok(buf) => {
                    set_out_vec(buf);
                    0
                }
                Err(e) => {
                    set_err(e);
                    -1
                }
            }
        }
        Err(err) => {
            if let Some(ce) = err.downcast_ref::<ba_commands::blood_compile::BloodCompileError>() {
                set_err(ce.diagnostics.clone());
                1
            } else if let Some(te) =
                err.downcast_ref::<ba_commands::blood_compile::BloodToolchainError>()
            {
                match encode_bsl([te.message.as_str(), te.fix_hint.as_str()]) {
                    Ok(buf) => {
                        set_out_vec(buf);
                        2
                    }
                    Err(e) => {
                        set_err(e);
                        -1
                    }
                }
            } else {
                set_err(format!("{err:#}"));
                1
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 61 RT_CLI_ENGINE_INIT
// ---------------------------------------------------------------------------

struct GateGuard {
    handle: u64,
}

impl Drop for GateGuard {
    fn drop(&mut self) {
        let _ = ba_core::engine_abi::cp_hook::call(
            ba_core::engine_abi::cp_hook::CP_GPU_SLOT_RELEASE,
            &self.handle.to_le_bytes(),
        );
    }
}

fn rt_cli_engine_init(_payload: &[u8]) -> i32 {
    ba_commands::handlers::blood::set_direct_host_info(true, crate::common::direct_abi_tag());
    ba_core::dom::gpu_gate::install(move |workload| {
        let mut input = Vec::new();
        ba_core::engine_abi::cp_hook::push_lp_str(&mut input, workload);
        match ba_core::engine_abi::cp_hook::call(
            ba_core::engine_abi::cp_hook::CP_GPU_GATE_ENTER,
            &input,
        ) {
            None => Ok(None),
            Some((0, out)) => {
                if out.len() < 8 {
                    anyhow::bail!("malformed GPU gate admission payload");
                }
                let handle = u64::from_le_bytes(out[0..8].try_into().unwrap());
                if handle == 0 {
                    Ok(None)
                } else {
                    Ok(Some(
                        Box::new(GateGuard { handle }) as ba_core::dom::gpu_gate::Guard
                    ))
                }
            }
            Some((_rc, out)) => {
                let msg = String::from_utf8_lossy(&out).into_owned();
                if msg.is_empty() {
                    anyhow::bail!("GPU gate admission refused")
                } else {
                    anyhow::bail!("{msg}")
                }
            }
        }
    });
    0
}

// ---------------------------------------------------------------------------
// 62 RT_ENGINE_SNAPSHOT
// ---------------------------------------------------------------------------

fn rt_engine_snapshot(payload: &[u8]) -> i32 {
    let sub = match read_u8(payload) {
        Ok(s) => s,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    let rest = &payload[1..];
    match sub {
        1 => {
            let (json_b, _) = match read_lp(rest) {
                Ok(v) => v,
                Err(e) => {
                    set_err(e);
                    return -1;
                }
            };
            let cfg: ba_core::engine_abi::BaConfig = match serde_json::from_slice(json_b) {
                Ok(c) => c,
                Err(e) => {
                    set_err(e.to_string());
                    return 1;
                }
            };
            let value = ba_commands::handlers::config::get_result(&cfg);
            match json_bytes(&value) {
                Ok(bytes) => {
                    set_out_vec(bytes);
                    0
                }
                Err(e) => {
                    set_err(e);
                    -1
                }
            }
        }
        2 => {
            let value = ba_commands::handlers::gpu::queue_status();
            match json_bytes(&value) {
                Ok(bytes) => {
                    set_out_vec(bytes);
                    0
                }
                Err(e) => {
                    set_err(e);
                    -1
                }
            }
        }
        3 => {
            let (cmd_b, rest) = match read_lp(rest) {
                Ok(v) => v,
                Err(e) => {
                    set_err(e);
                    return -1;
                }
            };
            let (params_b, _) = match read_lp(rest) {
                Ok(v) => v,
                Err(e) => {
                    set_err(e);
                    return -1;
                }
            };
            let cmd = match as_utf8(cmd_b) {
                Ok(s) => s,
                Err(e) => {
                    set_err(e);
                    return -1;
                }
            };
            let params: Value = match serde_json::from_slice(params_b) {
                Ok(v) => v,
                Err(e) => {
                    let err = ba_core::engine_abi::CommandError::new(
                        ba_core::engine_abi::ErrorCode::ParseError,
                        format!("invalid JSON: {e}"),
                    );
                    let body = serde_json::to_vec(&err.to_body()).unwrap_or_default();
                    let mut out = vec![2u8];
                    push_lp_bytes(&mut out, &body);
                    set_out_vec(out);
                    return 0;
                }
            };
            let special: Result<Option<Value>, ba_core::engine_abi::CommandError> = if cmd
                == "program.run"
            {
                ba_commands::handlers::blood::validate(&params)
                    .map(|clean| Some(ba_commands::handlers::jobs::extract_job_options(&clean).1))
            } else if matches!(cmd, "spatial.visual_diff" | "diff.visual") {
                ba_commands::native_core_ops::spatial::visual_diff::validate(&params)
                    .map(|clean| Some(ba_commands::handlers::jobs::extract_job_options(&clean).1))
            } else if ba_commands::handlers::ext_v2::is_ext_v2_command(cmd) {
                Ok(Some(
                    ba_commands::handlers::jobs::extract_job_options(&params).1,
                ))
            } else if ba_commands::HandlerRegistry::shared()
                .handler(cmd)
                .is_none()
            {
                Err(ba_core::engine_abi::CommandError::new(
                    ba_core::engine_abi::ErrorCode::UnknownCommand,
                    format!("Handler not registered for '{cmd}'"),
                ))
            } else {
                Ok(None)
            };
            let mut out = Vec::new();
            match special {
                Ok(Some(clean)) => {
                    out.push(1u8);
                    let bytes = match json_bytes(&clean) {
                        Ok(b) => b,
                        Err(e) => {
                            set_err(e);
                            return -1;
                        }
                    };
                    push_lp_bytes(&mut out, &bytes);
                }
                Ok(None) => out.push(0u8),
                Err(e) => {
                    out.push(2u8);
                    let body = match serde_json::to_vec(&e.to_body()) {
                        Ok(b) => b,
                        Err(ser) => {
                            set_err(ser.to_string());
                            return -1;
                        }
                    };
                    push_lp_bytes(&mut out, &body);
                }
            }
            set_out_vec(out);
            0
        }
        4 => {
            let (status_b, _) = match read_lp(rest) {
                Ok(v) => v,
                Err(e) => {
                    set_err(e);
                    return -1;
                }
            };
            let status: Value = match serde_json::from_slice(status_b) {
                Ok(v) => v,
                Err(e) => {
                    set_err(format!("invalid status JSON: {e}"));
                    return 1;
                }
            };
            let gpu_enabled = status
                .get("gpu")
                .and_then(Value::as_bool)
                .or_else(|| status.get("gpu_enabled").and_then(Value::as_bool))
                .unwrap_or(false);
            let cache = ba_commands::handlers::session::cache_fallback().cloned();
            let mut gpu_state = ba_commands::handlers::gpu::state(gpu_enabled, false);
            if let Some(cache) = &cache
                && let Some(obj) = gpu_state.as_object_mut()
            {
                obj.entry("cache_fallback".to_string())
                    .or_insert_with(|| cache.clone());
            }
            let value = json!({
                "idle_seconds": ba_commands::handlers::session::idle_seconds(),
                "gpu_state": gpu_state,
                "cache_fallback": cache,
                "runtime_fs": ba_commands::handlers::session::runtime_fs(),
                "build": env!("BA_BUILD_COMMIT"),
                "pid": std::process::id(),
            });
            match json_bytes(&value) {
                Ok(bytes) => {
                    set_out_vec(bytes);
                    0
                }
                Err(e) => {
                    set_err(e);
                    -1
                }
            }
        }
        other => {
            set_err(format!("unknown RT_ENGINE_SNAPSHOT subopcode {other}"));
            -1
        }
    }
}

// ---------------------------------------------------------------------------
// 59 RT_REMOTE_BUNDLE_OP
// ---------------------------------------------------------------------------

#[cfg(feature = "farm")]
fn parse_remote_spec(
    value: &Value,
) -> Result<ba_commands::farm_abi::remote_run::RemoteRunSpec, String> {
    use ba_commands::farm_abi::remote_run::{EntryMode, RemoteRunSpec};
    let obj = value
        .as_object()
        .ok_or_else(|| "remote bundle spec must be a JSON object".to_string())?;
    let s = |k: &str| -> Option<String> { obj.get(k).and_then(Value::as_str).map(str::to_string) };
    let b =
        |k: &str, default: bool| -> bool { obj.get(k).and_then(Value::as_bool).unwrap_or(default) };
    let entry_mode = match obj.get("entry_mode") {
        None | Some(Value::Null) => EntryMode::Code,
        Some(Value::String(s)) => match s.as_str() {
            "path" | "Path" | "PATH" => EntryMode::Path,
            "code" | "Code" | "CODE" => EntryMode::Code,
            other => return Err(format!("unknown remote-run entry mode {other}")),
        },
        Some(Value::Number(n)) => EntryMode::from_u8(
            n.as_u64()
                .and_then(|v| u8::try_from(v).ok())
                .ok_or("unknown remote-run entry mode")?,
        )?,
        Some(_) => return Err("remote-run entry_mode must be string or integer".to_string()),
    };
    let strings = |k: &str| -> Vec<String> {
        obj.get(k)
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    };
    let inputs = strings("inputs");
    let mut args: Vec<(String, String)> = Vec::new();
    match obj.get("args") {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => {
            for item in items {
                match item {
                    Value::Array(pair) if pair.len() == 2 => {
                        let k = pair[0]
                            .as_str()
                            .ok_or("remote bundle args pair key must be a string")?;
                        let v = pair[1]
                            .as_str()
                            .ok_or("remote bundle args pair value must be a string")?;
                        args.push((k.to_string(), v.to_string()));
                    }
                    Value::Object(map) => {
                        for (k, v) in map {
                            let v = v
                                .as_str()
                                .ok_or("remote bundle args value must be a string")?;
                            args.push((k.clone(), v.to_string()));
                        }
                    }
                    _ => return Err("remote bundle args must be pairs or maps".to_string()),
                }
            }
        }
        Some(Value::Object(map)) => {
            for (k, v) in map {
                let v = v
                    .as_str()
                    .ok_or("remote bundle args value must be a string")?;
                args.push((k.clone(), v.to_string()));
            }
        }
        Some(_) => return Err("remote bundle args must be an array or object".to_string()),
    }
    let frames: Vec<i32> = obj
        .get("frames")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_i64().and_then(|n| i32::try_from(n).ok()))
                .collect()
        })
        .unwrap_or_default();
    let opt_u32 = |k: &str| -> Result<Option<u32>, String> {
        match obj.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .map(Some)
                .ok_or_else(|| format!("remote bundle {k} expects a u32")),
        }
    };
    let preferred_seeder = match obj.get("preferred_seeder") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            Some(hex64(s).ok_or("preferred_seeder must be 32-byte hex or array")?)
        }
        Some(Value::Array(items)) if items.len() == 32 => {
            let mut out = [0u8; 32];
            for (i, item) in items.iter().enumerate() {
                out[i] = item
                    .as_u64()
                    .and_then(|n| u8::try_from(n).ok())
                    .ok_or("preferred_seeder bytes must be 0..=255")?;
            }
            Some(out)
        }
        Some(_) => return Err("preferred_seeder must be 32-byte hex or array".to_string()),
    };
    let extensions: ba_core::engine_abi::ext_meta::ExtRunSpec = match obj.get("extensions") {
        None | Some(Value::Null) => Default::default(),
        Some(v) => serde_json::from_value(v.clone())
            .map_err(|e| format!("remote bundle extensions: {e}"))?,
    };
    Ok(RemoteRunSpec {
        session_id: s("session_id").unwrap_or_default(),
        keep_session: b("keep_session", false),
        reset: b("reset", false),
        entry_mode,
        entry: s("entry").unwrap_or_default(),
        rel_cwd: s("rel_cwd").unwrap_or_default(),
        inputs,
        args,
        denoise: b("denoise", true),
        include_qa: b("include_qa", true),
        bake_actors: b("bake_actors", false),
        frames,
        width: opt_u32("width")?,
        height: opt_u32("height")?,
        samples: opt_u32("samples")?,
        file_format: s("file_format"),
        film_transparent: obj.get("film_transparent").and_then(Value::as_bool),
        engine: s("engine"),
        preferred_seeder,
        require_preferred_seeder: b("require_preferred_seeder", false),
        provider: s("provider").unwrap_or_default(),
        preset: s("preset").unwrap_or_default(),
        volume_id: s("volume_id").unwrap_or_default(),
        extensions,
    })
}

#[cfg(feature = "farm")]
fn rt_remote_bundle_op(payload: &[u8]) -> i32 {
    use base64::Engine as _;
    let sub = match read_u8(payload) {
        Ok(s) => s,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    if sub != 1 {
        set_err(format!("unknown RT_REMOTE_BUNDLE_OP subopcode {sub}"));
        return -1;
    }
    let (json_b, _) = match read_lp(&payload[1..]) {
        Ok(v) => v,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    let value = match parse_json(json_b) {
        Ok(v) => v,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    let obj = match value.as_object() {
        Some(o) => o,
        None => {
            set_err("RT_REMOTE_BUNDLE_OP params must be a JSON object");
            return -1;
        }
    };
    let script = match obj.get("script").and_then(Value::as_str) {
        Some(s) => s,
        None => {
            set_err("RT_REMOTE_BUNDLE_OP requires 'script'");
            return -1;
        }
    };
    let inline_code = obj.get("inline_code").and_then(Value::as_str);
    let work_cwd = match obj.get("work_cwd").and_then(Value::as_str) {
        Some(s) => PathBuf::from(s),
        None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    };
    let asset_root = obj
        .get("asset_root")
        .and_then(Value::as_str)
        .map(PathBuf::from);
    let inputs: Vec<PathBuf> = obj
        .get("inputs")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default();
    let out_path = match obj.get("out_path").and_then(Value::as_str) {
        Some(s) => PathBuf::from(s),
        None => {
            set_err("RT_REMOTE_BUNDLE_OP requires 'out_path'");
            return -1;
        }
    };
    let spec_value = obj.get("spec").cloned().unwrap_or_else(|| json!({}));
    let spec = match parse_remote_spec(&spec_value) {
        Ok(s) => s,
        Err(e) => {
            set_err(e);
            return 1;
        }
    };
    let packed =
        match ba_commands::remote_bundle::pack_input_bundle(ba_commands::remote_bundle::PackInput {
            script,
            inline_code,
            work_cwd: &work_cwd,
            asset_root: asset_root.as_deref(),
            inputs: &inputs,
            spec,
            out_path: &out_path,
        }) {
            Ok(p) => p,
            Err(e) => {
                let msg = match &e.fix_hint {
                    Some(h) if !h.is_empty() => format!("{} | fix: {}", e.message, h),
                    _ => e.message.clone(),
                };
                set_err(msg);
                return 1;
            }
        };
    let spec_le = match packed.spec.encode_le() {
        Ok(v) => v,
        Err(e) => {
            set_err(e);
            return 1;
        }
    };
    let value = json!({
        "bundle_path": out_path.to_string_lossy(),
        "bytes": packed.bundle_bytes,
        "files": packed.file_count as u64,
        "file_names": packed.files,
        "spec_b64": base64::engine::general_purpose::STANDARD.encode(spec_le),
    });
    match json_bytes(&value) {
        Ok(bytes) => {
            set_out_vec(bytes);
            0
        }
        Err(e) => {
            set_err(e);
            -1
        }
    }
}

#[cfg(not(feature = "farm"))]
fn rt_remote_bundle_op(_payload: &[u8]) -> i32 {
    set_err("RT_REMOTE_BUNDLE_OP requires the farm feature");
    -1
}

// ---------------------------------------------------------------------------
// 53 RT_IMAGE_OP
// ---------------------------------------------------------------------------

fn rt_image_op(payload: &[u8]) -> i32 {
    let sub = match read_u8(payload) {
        Ok(s) => s,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    let (json_b, _) = match read_lp(&payload[1..]) {
        Ok(v) => v,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    match image_ops::run(sub, json_b) {
        Ok(bytes) => {
            set_out_vec(bytes);
            0
        }
        Err(msg) => fail_err_json("VALIDATION_ERROR", msg, None, None),
    }
}

mod image_ops {
    use super::*;
    use ba_imaging::stats::{Crop, DiffFrame, Stats, StatsOptions, stats_file, stats_file_serial};
    use std::path::PathBuf;
    use std::thread;

    fn resolve_local_path(raw: &str) -> Result<PathBuf, String> {
        if raw.starts_with("//") {
            return Err(format!(
                "{raw}: scene-relative paths are not supported here; pass a path relative to the working directory, or an absolute one"
            ));
        }
        Ok(if raw.starts_with('~') {
            ba_core::engine_abi::platform::expand_home(raw)
        } else {
            PathBuf::from(raw)
        })
    }

    fn resolve_measure_path(raw: &str) -> Result<PathBuf, String> {
        if raw.starts_with("//") {
            return Err(format!(
                "{raw}: scene-relative paths are not measured here; pass a path relative to the working directory, or an absolute one"
            ));
        }
        Ok(if raw.starts_with('~') {
            ba_core::engine_abi::platform::expand_home(raw)
        } else {
            PathBuf::from(raw)
        })
    }

    fn parse_crop(p: &Value) -> Result<Crop, String> {
        match &p["box"] {
            Value::Null => Ok(Crop::default()),
            Value::String(s) => s.parse(),
            Value::Array(v) => v
                .iter()
                .map(|n| n.as_f64().unwrap_or(f64::NAN).to_string())
                .collect::<Vec<_>>()
                .join(",")
                .parse(),
            _ => Err("Invalid box".into()),
        }
    }

    fn parse_layer(p: &Value) -> Result<Option<String>, String> {
        match &p["layer"] {
            Value::Null => Ok(None),
            Value::String(s) if !s.is_empty() => Ok(Some(s.clone())),
            _ => Err("layer expects a non-empty string".into()),
        }
    }

    fn parse_options(p: &Value) -> Result<StatsOptions, String> {
        Ok(StatsOptions {
            crop: parse_crop(p)?,
            luma_above: p["luma_above"].as_f64(),
            luma_below: p["luma_below"].as_f64(),
            mask: p["mask"].as_str().map(str::parse).transpose()?,
            layer: parse_layer(p)?,
        })
    }

    fn expand(pattern: &str) -> Result<Vec<PathBuf>, String> {
        ba_imaging::sequence::expand_checked(pattern, |_| Ok(()))
    }

    fn measure(files: &[PathBuf], options: &StatsOptions) -> Result<Vec<Stats>, String> {
        let batch = |paths: &[PathBuf]| {
            paths
                .iter()
                .map(|p| stats_file_serial(p, options))
                .collect::<Result<Vec<_>, String>>()
        };
        if files.len() == 1 {
            return Ok(vec![stats_file(&files[0], options)?]);
        }
        let workers = thread::available_parallelism().map_or(1, usize::from);
        thread::scope(|scope| {
            let handles: Vec<_> = files
                .chunks(files.len().div_ceil(workers))
                .map(|paths| scope.spawn(move || batch(paths)))
                .collect();
            let mut results = Vec::with_capacity(files.len());
            for handle in handles {
                results.extend(handle.join().map_err(|_| "image worker panicked")??);
            }
            Ok(results)
        })
    }

    fn stats_rows(files: &[PathBuf], options: &StatsOptions) -> Result<Vec<Value>, String> {
        let mut rows = Vec::new();
        for (path, result) in files.iter().zip(measure(files, options)?) {
            let mut value = serde_json::to_value(result).map_err(|e| e.to_string())?;
            value["path"] = path.to_string_lossy().as_ref().into();
            value["space"] = "srgb8".into();
            rows.push(value);
        }
        Ok(rows)
    }

    fn diff_rows(
        files: &[PathBuf],
        crop: Crop,
        threshold: u8,
        layer: Option<&str>,
    ) -> Result<Vec<Value>, String> {
        let workers = thread::available_parallelism()
            .map_or(1, usize::from)
            .min(files.len())
            .max(1);
        let mut rows = Vec::new();
        thread::scope(|scope| -> Result<(), String> {
            let mut lanes = Vec::new();
            for i in 0..workers {
                let (tx, rx) = std::sync::mpsc::sync_channel(0);
                let paths = &files[i..];
                scope.spawn(move || {
                    for path in paths.iter().step_by(workers) {
                        if tx.send(DiffFrame::load_layer(path, layer)).is_err() {
                            break;
                        }
                    }
                });
                lanes.push(rx);
            }
            let read = |i: usize| lanes[i % workers].recv().map_err(|e| e.to_string())?;
            let mut last = read(0)?;
            for (i, pair) in files.windows(2).enumerate() {
                let next = read(i + 1)?;
                let result = last
                    .compare(&next, crop, threshold)
                    .map_err(|e| format!("{} vs {}: {e}", pair[0].display(), pair[1].display()))?;
                let mut value = serde_json::to_value(result).map_err(|e| e.to_string())?;
                value["a"] = pair[0].to_string_lossy().as_ref().into();
                value["b"] = pair[1].to_string_lossy().as_ref().into();
                value["space"] = "srgb8".into();
                rows.push(value);
                last = next;
            }
            Ok(())
        })?;
        Ok(rows)
    }

    fn resize_target(
        model: bool,
        max_edge: Option<u32>,
        width: Option<u32>,
        height: Option<u32>,
    ) -> Result<ba_imaging::ResizeTarget, String> {
        let modes = usize::from(model)
            + usize::from(max_edge.is_some())
            + usize::from(width.is_some() || height.is_some());
        if modes != 1 {
            return Err(
                "resize requires exactly one of --model, --max-edge N, or --width W --height H"
                    .into(),
            );
        }
        if model {
            Ok(ba_imaging::ResizeTarget::Model)
        } else if let Some(edge) = max_edge {
            if edge == 0 {
                return Err("max_edge must be at least 1".into());
            }
            Ok(ba_imaging::ResizeTarget::MaxEdge(edge))
        } else {
            match (width, height) {
                (Some(w), Some(h)) if w >= 1 && h >= 1 => Ok(ba_imaging::ResizeTarget::Exact {
                    width: w,
                    height: h,
                }),
                (Some(_), Some(_)) => Err("width and height must be at least 1".into()),
                _ => Err("pass both --width and --height together".into()),
            }
        }
    }

    fn resize_result_json(out_path: &std::path::Path, r: &ba_imaging::ResizedImage) -> Value {
        json!({
            "path": out_path.to_string_lossy(),
            "width": r.width,
            "height": r.height,
            "source_width": r.source_width,
            "source_height": r.source_height,
            "mime": r.mime,
            "bytes": r.bytes.len(),
            "quality": r.quality,
        })
    }

    fn run_resize(p: &Value) -> Result<Vec<u8>, String> {
        let input_raw = p["path"]
            .as_str()
            .or_else(|| p["input"].as_str())
            .or_else(|| p["in"].as_str())
            .ok_or("Expected input path")?;
        let output_raw = p["out"]
            .as_str()
            .or_else(|| p["output"].as_str())
            .ok_or("Expected output path 'out'")?;
        let input = resolve_local_path(input_raw)?;
        let output = resolve_local_path(output_raw)?;
        let layer = match &p["layer"] {
            Value::Null => None,
            Value::String(s) if !s.is_empty() => Some(s.as_str()),
            _ => return Err("layer expects a non-empty string".into()),
        };
        let u32_opt = |key: &str| -> Result<Option<u32>, String> {
            match &p[key] {
                Value::Null => Ok(None),
                v => v
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .map(Some)
                    .ok_or_else(|| format!("{key} expects a positive integer")),
            }
        };
        let model = p["model"].as_bool().unwrap_or(false);
        let target = resize_target(
            model,
            u32_opt("max_edge")?,
            u32_opt("width")?,
            u32_opt("height")?,
        )?;
        let resized = ba_imaging::resize_image_file(&input, &output, target, layer)?;
        json_bytes(&resize_result_json(&output, &resized))
    }

    pub(super) fn run(sub: u8, params_json: &[u8]) -> Result<Vec<u8>, String> {
        let parsed = parse_json(params_json)?;
        let p = match sub {
            4 => {
                let out = match &parsed {
                    Value::String(s) => expand(s)?,
                    Value::Object(_) => {
                        if let Some(pattern) = parsed.get("pattern").and_then(Value::as_str) {
                            expand(pattern)?
                        } else if let Some(list) = parsed.get("patterns").and_then(Value::as_array)
                        {
                            let mut all = Vec::new();
                            for item in list {
                                let pat = item.as_str().ok_or("Expected image path")?;
                                all.extend(expand(pat)?);
                            }
                            all
                        } else {
                            return Err("Expected image path".into());
                        }
                    }
                    _ => return Err("Expected image path".into()),
                };
                let paths: Vec<Value> = out
                    .into_iter()
                    .map(|p| Value::String(p.to_string_lossy().into_owned()))
                    .collect();
                return json_bytes(&Value::Array(paths));
            }
            _ => parsed,
        };
        if !p.is_object() {
            return Err("image parameters must be a JSON object".into());
        }
        match sub {
            1 => {
                let options = parse_options(&p)?;
                let mut files: Vec<PathBuf> = Vec::new();
                if let Some(list) = p.get("files").and_then(Value::as_array) {
                    for item in list {
                        let raw = item.as_str().ok_or("Expected image path")?;
                        files.push(resolve_measure_path(raw)?);
                    }
                } else if let Some(list) = p.get("paths").and_then(Value::as_array) {
                    for item in list {
                        let raw = item.as_str().ok_or("Expected image path")?;
                        let path = resolve_measure_path(raw)?;
                        files.extend(expand(&path.to_string_lossy())?);
                    }
                } else if let Some(pattern) = p
                    .get("sequence")
                    .and_then(Value::as_str)
                    .or_else(|| p.get("pattern").and_then(Value::as_str))
                {
                    let path = resolve_measure_path(pattern)?;
                    files.extend(expand(&path.to_string_lossy())?);
                } else if let Some(raw) = p.get("path").and_then(Value::as_str) {
                    let path = resolve_measure_path(raw)?;
                    if p.get("expand").and_then(Value::as_bool).unwrap_or(false) {
                        files.extend(expand(&path.to_string_lossy())?);
                    } else {
                        files.push(path);
                    }
                } else {
                    return Err("Expected image path".into());
                }
                if files.is_empty() {
                    return Err("No image".into());
                }
                let rows = stats_rows(&files, &options)?;
                json_bytes(&Value::Array(rows))
            }
            2 => {
                let options = parse_options(&p)?;
                let threshold = p["threshold"]
                    .as_u64()
                    .map_or(Ok(0), u8::try_from)
                    .map_err(|_| "threshold expects an integer in 0..255")?;
                let mut files: Vec<PathBuf> = Vec::new();
                if let Some(list) = p.get("files").and_then(Value::as_array) {
                    for item in list {
                        let raw = item.as_str().ok_or("Expected image path")?;
                        files.push(resolve_measure_path(raw)?);
                    }
                } else if p.get("sequence").is_some() {
                    if p.get("a").is_some() || p.get("b").is_some() {
                        return Err("Pass either a and b, or sequence".into());
                    }
                    let raw = p["sequence"].as_str().ok_or("Expected image path")?;
                    let path = resolve_measure_path(raw)?;
                    files.extend(expand(&path.to_string_lossy())?);
                } else {
                    let a = p["a"].as_str().ok_or("Expected image path")?;
                    let b = p["b"].as_str().ok_or("Expected image path")?;
                    let a = resolve_measure_path(a)?;
                    let b = resolve_measure_path(b)?;
                    if p.get("expand").and_then(Value::as_bool).unwrap_or(false) {
                        files.extend(expand(&a.to_string_lossy())?);
                        files.extend(expand(&b.to_string_lossy())?);
                    } else {
                        files.push(a);
                        files.push(b);
                    }
                }
                if files.len() < 2 {
                    return Err("sequence needs at least two images".into());
                }
                let rows = diff_rows(&files, options.crop, threshold, options.layer.as_deref())?;
                json_bytes(&Value::Array(rows))
            }
            3 => run_resize(&p),
            other => Err(format!("unknown RT_IMAGE_OP subopcode {other}")),
        }
    }
}

// ---------------------------------------------------------------------------
// 54 RT_TEXTURE_OP
// ---------------------------------------------------------------------------

fn rt_texture_op(payload: &[u8]) -> i32 {
    let sub = match read_u8(payload) {
        Ok(s) => s,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    let (json_b, _) = match read_lp(&payload[1..]) {
        Ok(v) => v,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    match texture_ops::run(sub, json_b) {
        Ok(bytes) => {
            set_out_vec(bytes);
            0
        }
        Err(msg) => fail_err_json("VALIDATION_ERROR", msg, None, None),
    }
}

mod texture_ops {
    use super::*;
    use anyhow::{Context, Result, bail, ensure};
    use ba_imaging::texture::{self, Lighting, Mesh, PeriodHint, Region};
    use std::path::Path;
    use std::time::Instant;

    fn parse_size_value(value: &Value, allow_rect: bool) -> Result<((u32, u32), bool)> {
        let raw = match value {
            Value::String(s) => s.clone(),
            Value::Number(n) => n.to_string(),
            Value::Array(a) if a.len() == 2 && allow_rect => {
                let w = a[0]
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .context("invalid --size width")?;
                let h = a[1]
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .context("invalid --size height")?;
                return Ok(((w, h), true));
            }
            _ => bail!("invalid --size"),
        };
        if let Some((w, h)) = raw.split_once(['x', 'X']) {
            ensure!(allow_rect, "project --size expects a single integer");
            let w: u32 = w.parse().context("invalid --size width")?;
            let h: u32 = h.parse().context("invalid --size height")?;
            return Ok(((w, h), true));
        }
        let n: u32 = raw.parse().context("invalid --size")?;
        Ok(((n, n), false))
    }

    fn parse_period_value(value: &Value) -> Result<PeriodHint> {
        if let Value::String(raw) = value {
            if raw.eq_ignore_ascii_case("auto") {
                return Ok(PeriodHint::Auto);
            }
            let (px, py) = if let Some((w, h)) = raw.split_once(['x', 'X']) {
                (
                    w.parse::<f64>().context("invalid --period width")?,
                    h.parse::<f64>().context("invalid --period height")?,
                )
            } else {
                let n = raw.parse::<f64>().context("invalid --period")?;
                (n, n)
            };
            ensure!(
                px.is_finite()
                    && py.is_finite()
                    && (2.0..=4096.0).contains(&px)
                    && (2.0..=4096.0).contains(&py),
                "--period values must be in 2..=4096"
            );
            return Ok(PeriodHint::Fixed([px, py]));
        }
        let (px, py) = match value {
            Value::Number(n) => {
                let v = n.as_f64().context("invalid --period")?;
                (v, v)
            }
            Value::Array(a) if a.len() == 2 => {
                let x = a[0].as_f64().context("invalid --period width")?;
                let y = a[1].as_f64().context("invalid --period height")?;
                (x, y)
            }
            _ => bail!("invalid --period"),
        };
        ensure!(
            px.is_finite()
                && py.is_finite()
                && (2.0..=4096.0).contains(&px)
                && (2.0..=4096.0).contains(&py),
            "--period values must be in 2..=4096"
        );
        Ok(PeriodHint::Fixed([px, py]))
    }

    fn publish(
        dir: &Path,
        maps: &[(&str, Vec<u8>)],
        mut replace: impl FnMut(&Path, &Path) -> std::io::Result<()>,
    ) -> Result<()> {
        use std::fs;
        fs::create_dir_all(dir)?;
        let stage = tempfile::tempdir_in(dir)?;
        let mut entries = Vec::with_capacity(maps.len());
        for (name, data) in maps {
            let dest = dir.join(name);
            let tmp = stage.path().join(name);
            fs::write(&tmp, data)?;
            let backup = match fs::symlink_metadata(&dest) {
                Ok(meta) => {
                    ensure!(meta.is_file(), "{} is not a regular file", dest.display());
                    let old = stage.path().join(format!("{name}.old"));
                    fs::copy(&dest, &old)?;
                    Some(old)
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => return Err(e.into()),
            };
            entries.push((tmp, dest, backup));
        }
        for (i, (tmp, dest, _)) in entries.iter().enumerate() {
            if let Err(error) = replace(tmp, dest) {
                let mut failures = Vec::new();
                for (_, target, backup) in entries[..i].iter().rev() {
                    let restored = match backup {
                        Some(old) => ba_core::engine_abi::platform::replace_file(old, target),
                        None => fs::remove_file(target),
                    };
                    if let Err(e) = restored {
                        failures.push(format!("{}: {e}", target.display()));
                    }
                }
                if !failures.is_empty() {
                    bail!(
                        "{error}; rollback incomplete: {failures:?}; backups in {}",
                        stage.keep().display()
                    )
                }
                return Err(error.into());
            }
        }
        Ok(())
    }

    pub(super) fn run(sub: u8, params_json: &[u8]) -> std::result::Result<Vec<u8>, String> {
        let parsed = parse_json(params_json)?;
        let p = parsed
            .as_object()
            .ok_or("texture parameters must be a JSON object")?;
        let op: &str = match sub {
            1 => "project",
            2 => "extract",
            3 => match p
                .get("operation")
                .or_else(|| p.get("op"))
                .and_then(Value::as_str)
            {
                None | Some("delight") | Some("bake_maps") => "delight",
                Some(other) => return Err(format!("unknown texture operation '{other}'")),
            },
            other => return Err(format!("unknown RT_TEXTURE_OP subopcode {other}")),
        };
        texture_execute(op, p).map_err(|e| format!("{e:#}"))
    }

    fn texture_execute(op: &str, p: &Map<String, Value>) -> Result<Vec<u8>> {
        let start = Instant::now();
        let get_str = |key: &str| -> Option<String> {
            p.get(key).and_then(Value::as_str).map(str::to_string)
        };
        let src_raw = get_str("src")
            .or_else(|| get_str("input"))
            .or_else(|| get_str("image"))
            .or_else(|| get_str("mesh"));
        let out_raw = get_str("out").or_else(|| get_str("output"));
        let pbr_out_raw = get_str("pbr_out");
        ensure!(
            !(out_raw.is_some() && pbr_out_raw.is_some()),
            "supply one output directory"
        );
        let dir_raw = out_raw.clone().or_else(|| pbr_out_raw.clone());
        let mut pbr = p.get("pbr").and_then(Value::as_bool).unwrap_or(false);
        if pbr_out_raw.is_some() {
            pbr = true;
        }
        let mut lighting = op == "delight";
        if let Some(v) = p.get("delight").and_then(Value::as_bool) {
            lighting = v;
        }
        if let Some(v) = p.get("lighting").and_then(Value::as_bool) {
            lighting = v;
        }
        let mut settings = Lighting::default();
        let mut explicit_light_controls = false;
        let parse_f64 = |key: &str, v: &Value, context: &str| -> Result<f64> {
            match v {
                Value::Number(n) => n.as_f64().context("invalid number"),
                Value::String(s) => s.parse::<f64>().with_context(|| context.to_string()),
                _ => bail!("invalid {key}"),
            }
        };
        if let Some(v) = p.get("strength").filter(|v| !v.is_null()) {
            let f = parse_f64("strength", v, "invalid --strength")?;
            ensure!((0.0..=1.0).contains(&f), "expected --strength in 0..1");
            settings.strength = f as f32;
            explicit_light_controls = true;
        }
        if let Some(v) = p.get("specular_suppress").filter(|v| !v.is_null()) {
            let f = parse_f64("specular_suppress", v, "invalid --specular-suppress")?;
            ensure!(
                (0.0..=1.0).contains(&f),
                "expected --specular-suppress in 0..1"
            );
            settings.specular_suppress = f as f32;
            explicit_light_controls = true;
        }
        let mut size = if op == "project" {
            (2048u32, 2048u32)
        } else {
            (1024, 1024)
        };
        let mut explicit_rect = false;
        if let Some(v) = p.get("size").filter(|v| !v.is_null()) {
            let (parsed, rect) = parse_size_value(v, op == "extract")?;
            size = parsed;
            explicit_rect = rect;
        }
        let keep_aspect = p
            .get("keep_aspect")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let tile = p.get("tileable").and_then(Value::as_bool).unwrap_or(false)
            || p.get("tile").and_then(Value::as_bool).unwrap_or(false);
        let period = match p.get("period").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => Some(parse_period_value(v)?),
        };
        let mut meters_per_px: Option<f64> = None;
        if let Some(v) = p.get("meters_per_px").filter(|v| !v.is_null()) {
            let m = parse_f64("meters_per_px", v, "invalid --meters-per-px")?;
            ensure!(m.is_finite() && m > 0.0, "--meters-per-px must be > 0");
            meters_per_px = Some(m);
        }
        if let Some(v) = p.get("scale_points").filter(|v| !v.is_null()) {
            ensure!(
                meters_per_px.is_none(),
                "supply at most one of --meters-per-px or --scale-points"
            );
            let vals: Vec<f64> = match v {
                Value::Array(a) => a
                    .iter()
                    .map(|x| x.as_f64().context("invalid --scale-points"))
                    .collect::<Result<_>>()?,
                Value::String(s) => s
                    .split(',')
                    .map(str::parse::<f64>)
                    .collect::<Result<Vec<_>, _>>()
                    .context("invalid --scale-points")?,
                _ => bail!("invalid --scale-points"),
            };
            let &[x1, y1, x2, y2, meters] = vals.as_slice() else {
                bail!("expected --scale-points x1,y1,x2,y2,meters");
            };
            ensure!(
                vals.iter().all(|v| v.is_finite()) && meters > 0.0,
                "--scale-points values must be finite and meters > 0"
            );
            let dist = (x2 - x1).hypot(y2 - y1);
            ensure!(
                dist.is_finite() && dist > 1e-6,
                "--scale-points endpoints must be distinct finite points"
            );
            let mpp = meters / dist;
            ensure!(
                mpp.is_finite() && mpp > 0.0,
                "--scale-points physical scale out of finite range"
            );
            meters_per_px = Some(mpp);
        }
        let mut region: Option<Region> = None;
        let quad = p.get("quad").filter(|v| !v.is_null());
        let box_v = p.get("box").filter(|v| !v.is_null());
        ensure!(
            !(quad.is_some() && box_v.is_some()),
            "choose one box or quad"
        );
        if let Some((flag, v)) = quad
            .map(|v| ("--quad", v))
            .or_else(|| box_v.map(|v| ("--box", v)))
        {
            let coords: Vec<f64> = match v {
                Value::Array(a) => a
                    .iter()
                    .map(|x| x.as_f64().context("invalid coordinates"))
                    .collect::<Result<_>>()?,
                Value::String(s) => s
                    .split(',')
                    .map(str::parse::<f64>)
                    .collect::<Result<Vec<_>, _>>()?,
                _ => bail!("invalid {flag} coordinates"),
            };
            ensure!(
                coords.iter().all(|c| c.is_finite()),
                "invalid {flag} coordinates"
            );
            region = Some(match (flag, coords.as_slice()) {
                ("--quad", &[a, b, c, d, e, f, g, h]) => {
                    Region::Quad([[a, b], [c, d], [e, f], [g, h]])
                }
                ("--box", &[a, b, c, d]) => Region::Box([a, b, c, d]),
                _ => bail!("invalid {flag} coordinates"),
            });
        }
        let views = get_str("views");
        let material = get_str("material");
        let mask = get_str("mask");
        let gutter: u32 = match p.get("gutter").filter(|v| !v.is_null()) {
            None => 12,
            Some(Value::Number(n)) => n
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .context("invalid --gutter")?,
            Some(Value::String(s)) => s.parse().context("invalid --gutter")?,
            Some(_) => bail!("invalid --gutter"),
        };
        ensure!(
            lighting || !explicit_light_controls,
            "lighting controls require --delight"
        );
        ensure!(
            !(keep_aspect && explicit_rect),
            "--keep-aspect cannot be combined with explicit WxH --size"
        );
        ensure!(period.is_none() || tile, "--period requires --tileable");
        let dir = Path::new(
            dir_raw
                .as_deref()
                .context("expected --out DIR or --pbr-out DIR")?,
        );
        let src = Path::new(src_raw.as_deref().context("expected input path")?);
        let mut receipt = json!({"operation":op,"output":dir});
        let mut coverage = None;
        let image = if op == "project" {
            let mesh = Mesh::load(src, material.as_deref())?;
            let projected = texture::project(
                &mesh,
                Path::new(views.as_deref().context("expected --views")?),
                size.0,
                mask.as_deref().map(Path::new),
                lighting.then_some(settings),
                gutter,
            )?;
            receipt["coverage_pct"] = json!(projected.coverage_pct);
            receipt["seam_mae"] = json!(projected.seam_mae);
            coverage = Some(projected.coverage);
            projected.albedo
        } else {
            let decoded = texture::load_oriented(src)?;
            receipt["source_size"] = json!(decoded.image.dimensions());
            receipt["exif_orientation"] = json!(decoded.exif_orientation);
            let mut img = decoded.image;
            if op == "extract" {
                let (extracted, metrics) = texture::extract_region(
                    &img,
                    region.context("expected --quad or --box")?,
                    size,
                    keep_aspect,
                )?;
                let period_hint = period.unwrap_or_default();
                if tile {
                    texture::validate_period(period_hint, extracted.dimensions())?;
                }
                img = extracted;
                if lighting {
                    texture::delight(&mut img, settings);
                }
                let span_scale = if tile {
                    let tm = texture::tile_with(&mut img, period_hint);
                    receipt["seam_mae"] = json!(tm.seam_mae);
                    tm.span_scale
                } else {
                    [1.0, 1.0]
                };
                receipt["mean_srgb"] = json!(texture::mean_srgb(&img));
                receipt["source_px_per_texel"] = json!([
                    metrics.source_px_per_texel[0] * span_scale[0],
                    metrics.source_px_per_texel[1] * span_scale[1]
                ]);
                if let Some(mpp) = meters_per_px {
                    let w_m = metrics.source_span[0] * span_scale[0] * mpp;
                    let h_m = metrics.source_span[1] * span_scale[1] * mpp;
                    ensure!(
                        w_m.is_finite() && w_m > 0.0 && h_m.is_finite() && h_m > 0.0,
                        "tile_size_m out of finite positive range"
                    );
                    receipt["tile_size_m"] = json!([w_m, h_m]);
                }
            } else if lighting {
                texture::delight(&mut img, settings);
            }
            img
        };
        receipt["size"] = json!(image.dimensions());
        let maps = texture::png_maps(&image, coverage.as_ref(), pbr, tile)?;
        publish(dir, &maps, ba_core::engine_abi::platform::replace_file)?;
        receipt["maps"] = json!(maps.iter().map(|(name, _)| name).collect::<Vec<_>>());
        receipt["wall_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
        json_bytes(&receipt).map_err(|e| anyhow::anyhow!(e))
    }
}

// ---------------------------------------------------------------------------
// 55 RT_FLUID_OP
// ---------------------------------------------------------------------------

fn rt_fluid_op(payload: &[u8]) -> i32 {
    let sub = match read_u8(payload) {
        Ok(s) => s,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    let (json_b, _) = match read_lp(&payload[1..]) {
        Ok(v) => v,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    match fluid_ops::run(sub, json_b) {
        Ok(bytes) => {
            set_out_vec(bytes);
            0
        }
        Err(err) => fail_err_json(err.code, err.message, err.fix_hint.as_deref(), err.details),
    }
}

mod fluid_ops {
    use super::*;
    use ba_fluid_gpu::bench_scene;
    use ba_fluid_gpu::config::{GasConfig, GasPreset, LiquidPreset};
    use ba_fluid_gpu::precipitation::{RAIN_MANIFEST, RainConfig, RainSequence};
    use ba_fluid_gpu::sequence::{Layer, MANIFEST, Output, Sequence, Sidecar};
    use ba_fluid_gpu::session::FluidSession;
    use ba_fluid_gpu::{DomainConfig, FluidError, LiquidRecipe, MAX_GRID_RES, MIN_GRID_RES};
    use std::path::PathBuf;
    use std::time::Instant;

    const DEFAULT_SOLVE_FRAMES: u32 = 24;
    const DEFAULT_BENCH_FRAMES: u32 = 100;
    const DEFAULT_RESOLUTION: [u32; 3] = [128, 128, 128];
    const DEFAULT_PARTICLES: u32 = ba_fluid_gpu::DEFAULT_PARTICLES;

    pub(super) struct FErr {
        pub code: &'static str,
        pub message: String,
        pub fix_hint: Option<String>,
        pub details: Option<Value>,
    }

    impl FErr {
        fn parse(message: impl Into<String>, hint: Option<&str>) -> Self {
            Self {
                code: "PARSE_ERROR",
                message: message.into(),
                fix_hint: hint.map(str::to_string),
                details: None,
            }
        }
        fn internal(message: impl Into<String>) -> Self {
            Self {
                code: "INTERNAL_ERROR",
                message: message.into(),
                fix_hint: None,
                details: None,
            }
        }
    }

    fn fluid_err(error: FluidError) -> FErr {
        let (code, hint): (&'static str, Option<&'static str>) = match &error {
            FluidError::InvalidConfig(_) | FluidError::InvalidGeometry(_) => {
                ("VALIDATION_ERROR", None)
            }
            FluidError::InvalidState(_) | FluidError::Cancelled => ("INTERNAL_ERROR", None),
            FluidError::MemoryBudgetExceeded { .. } => (
                "INTERNAL_ERROR",
                Some("Lower --res or --particles, or raise the domain's memory budget."),
            ),
            FluidError::GpuUnavailable(_) => (
                "INTERNAL_ERROR",
                Some("Run it on the machine with a working Vulkan, Metal or DX12 adapter."),
            ),
            FluidError::GpuExecution(_) => ("INTERNAL_ERROR", None),
            FluidError::BufferOverflow { .. } => (
                "INTERNAL_ERROR",
                Some("Lower --res or --particles so the buffers fit the adapter."),
            ),
            FluidError::Io(_) => ("INTERNAL_ERROR", None),
        };
        let kind = match &error {
            FluidError::InvalidConfig(_) => "invalid_config",
            FluidError::InvalidState(_) => "invalid_state",
            FluidError::MemoryBudgetExceeded { .. } => "memory_budget_exceeded",
            FluidError::GpuUnavailable(_) => "gpu_unavailable",
            FluidError::GpuExecution(_) => "gpu_execution",
            FluidError::BufferOverflow { .. } => "buffer_overflow",
            FluidError::InvalidGeometry(_) => "invalid_geometry",
            FluidError::Cancelled => "cancelled",
            FluidError::Io(_) => "io",
        };
        FErr {
            code,
            message: error.to_string(),
            fix_hint: hint.map(str::to_string),
            details: Some(json!({"source": "ba-fluid-gpu", "kind": kind})),
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Scene {
        Scenario(bench_scene::ScenarioPreset),
        Blood,
        Adhesion,
    }

    impl Scene {
        fn parse(value: &str) -> Result<Self, FErr> {
            if let Some(preset) = bench_scene::ScenarioPreset::parse(value) {
                return Ok(Self::Scenario(preset));
            }
            match value {
                "blood" => Ok(Self::Blood),
                "adhesion" => Ok(Self::Adhesion),
                other => Err(FErr::parse(
                    format!(
                        "unknown fluid scene '{other}': expected rain, wall_splat_rivulets, lake_splash, swamp_plunge, blood_spray, fireball, smoke_plume (or legacy blood, adhesion)"
                    ),
                    Some("Example: ba fluid solve --scene wall_splat_rivulets"),
                )),
            }
        }

        fn is_gas(self) -> bool {
            matches!(self, Self::Scenario(s) if s.is_gas())
        }

        fn label(self) -> &'static str {
            match self {
                Self::Scenario(s) => s.name(),
                Self::Blood => "blood",
                Self::Adhesion => "adhesion",
            }
        }
    }

    struct ScenePlan {
        domain: DomainConfig,
        liquid: Vec<ba_fluid_gpu::emitter::LiquidEmitter>,
        gas: Vec<ba_fluid_gpu::emitter::GasEmitter>,
        colliders: Vec<ba_fluid_gpu::collider::Collider>,
        thin_film: Option<ba_fluid_gpu::thin_film::ThinFilmConfig>,
        shallow_water: Option<ba_fluid_gpu::shallow_water::ShallowWaterConfig>,
        preset: Value,
    }

    fn parse_liquid_preset(name: &str) -> Result<LiquidPreset, FErr> {
        LiquidPreset::parse(name).ok_or_else(|| {
            FErr::parse(
                format!("unknown liquid preset '{name}' for a liquid scene"),
                Some("Use water, blood (arterial_blood), thick_blood, slime, goo (ooze), honey, oil, milk, mercury or custom (ba fluid presets)."),
            )
        })
    }

    fn parse_gas_preset(name: &str) -> Result<GasPreset, FErr> {
        Ok(match name {
            "smoke" => GasPreset::Smoke,
            "fire" => GasPreset::Fire,
            "explosion" => GasPreset::Explosion,
            "steam" => GasPreset::Steam,
            "custom" => GasPreset::Custom,
            other => {
                return Err(FErr::parse(
                    format!("unknown gas preset '{other}' for the fireball scene"),
                    Some("Gas presets: smoke, fire, explosion, steam, custom (ba fluid presets)."),
                ));
            }
        })
    }

    impl ScenePlan {
        fn build(
            scene: Scene,
            resolution: Option<[u32; 3]>,
            particles: Option<u32>,
            preset: Option<&str>,
        ) -> Result<Self, FErr> {
            let mut plan = match scene {
                Scene::Scenario(s) => {
                    let res = resolution.unwrap_or(DEFAULT_RESOLUTION);
                    let parts = particles.unwrap_or(DEFAULT_PARTICLES);
                    let b = bench_scene::build_scenario(s, res, parts);
                    Self {
                        domain: b.domain,
                        liquid: b.liquid_emitters,
                        gas: b.gas_emitters,
                        colliders: b.colliders,
                        thin_film: b.thin_film,
                        shallow_water: b.shallow_water,
                        preset: Value::Null,
                    }
                }
                Scene::Blood => {
                    let resolution = resolution.unwrap_or(DEFAULT_RESOLUTION);
                    let particles = particles.unwrap_or(DEFAULT_PARTICLES);
                    let (domain, liquid, colliders) =
                        bench_scene::blood_wall_splat_and_crown_splash(resolution, particles);
                    Self {
                        domain,
                        liquid,
                        gas: Vec::new(),
                        colliders,
                        thin_film: None,
                        shallow_water: None,
                        preset: Value::Null,
                    }
                }
                Scene::Adhesion => {
                    let (domain, liquid, colliders) =
                        bench_scene::vertical_wall_adhesion_probe(true);
                    Self {
                        domain,
                        liquid,
                        gas: Vec::new(),
                        colliders,
                        thin_film: None,
                        shallow_water: None,
                        preset: Value::Null,
                    }
                }
            };
            if let Some(res) = resolution {
                plan.domain.resolution = res;
            }
            if !scene.is_gas() {
                if let Some(parts) = particles {
                    plan.domain.liquid.max_particles = parts;
                }
                if let Some(name) = preset {
                    let p = parse_liquid_preset(name)?;
                    let mut recipe = LiquidRecipe::from_preset(p);
                    recipe.physics.max_particles = plan.domain.liquid.max_particles;
                    recipe.apply(&mut plan.domain);
                }
                plan.preset = json!(plan.domain.liquid.preset);
            } else {
                if let Some(name) = preset {
                    plan.domain.gas = GasConfig::from_preset(parse_gas_preset(name)?);
                }
                plan.preset = json!(plan.domain.gas.preset);
            }
            plan.domain.validate().map_err(fluid_err)?;
            Ok(plan)
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum OutputFormat {
        Bfluid,
        Ply,
        Obj,
        Vdb,
    }

    impl OutputFormat {
        fn parse(value: &str) -> Result<Self, FErr> {
            Ok(match value {
                "bfluid" => Self::Bfluid,
                "ply" => Self::Ply,
                "obj" => Self::Obj,
                "vdb" => Self::Vdb,
                other => {
                    return Err(FErr::parse(
                        format!("unknown --format '{other}': expected bfluid, ply, obj or vdb"),
                        Some(
                            "Usage: ba fluid <presets|solve|bench> [OPTIONS] (see ba fluid --help).",
                        ),
                    ));
                }
            })
        }
        fn extension(self) -> &'static str {
            match self {
                Self::Bfluid => "bfluid",
                Self::Ply => "ply",
                Self::Obj => "obj",
                Self::Vdb => "vdb",
            }
        }
    }

    fn absolute(path: &str) -> PathBuf {
        let path = ba_core::engine_abi::platform::expand_home(path);
        if path.is_absolute() {
            path
        } else {
            std::path::absolute(&path).unwrap_or(path)
        }
    }

    fn resolve_out_dir(value: &str) -> Result<PathBuf, FErr> {
        let value = value.trim();
        if value.is_empty() {
            return Err(FErr::parse(
                "--out-dir expects a directory",
                Some("Usage: ba fluid <presets|solve|bench> [OPTIONS] (see ba fluid --help)."),
            ));
        }
        Ok(absolute(value))
    }

    fn parse_count_value(v: &Value, flag: &str) -> Result<u32, FErr> {
        let raw = match v {
            Value::Number(n) => n.to_string(),
            Value::String(s) => s.clone(),
            _ => format!("{}", v),
        };
        let hint = Some("Usage: ba fluid <presets|solve|bench> [OPTIONS] (see ba fluid --help).");
        let parsed: u32 = raw.parse().map_err(|_| {
            FErr::parse(
                format!("{flag} expects a positive integer, got '{raw}'"),
                hint,
            )
        })?;
        if parsed == 0 {
            return Err(FErr::parse(
                format!("{flag} expects a positive integer, got 0"),
                hint,
            ));
        }
        Ok(parsed)
    }

    fn parse_dimension_value(value: &str, whole: &str) -> Result<u32, FErr> {
        value
            .parse::<u32>()
            .ok()
            .filter(|&n| (MIN_GRID_RES..=MAX_GRID_RES).contains(&n))
            .ok_or_else(|| {
                FErr::parse(
                    format!(
                        "--res '{whole}': each axis must be in {MIN_GRID_RES}..={MAX_GRID_RES}"
                    ),
                    Some("Example: --res 128"),
                )
            })
    }

    fn parse_resolution_str(value: &str) -> Result<[u32; 3], FErr> {
        let parts: Vec<&str> = value
            .split(['x', ',', ' '])
            .filter(|part| !part.is_empty())
            .collect();
        match parts.as_slice() {
            [edge] => {
                let edge = parse_dimension_value(edge, value)?;
                Ok([edge, edge, edge])
            }
            [x, y, z] => Ok([
                parse_dimension_value(x, value)?,
                parse_dimension_value(y, value)?,
                parse_dimension_value(z, value)?,
            ]),
            _ => Err(FErr::parse(
                format!("--res expects N or NxNxN, got '{value}'"),
                Some("Example: --res 128 or --res 128x64x128"),
            )),
        }
    }

    fn parse_resolution_value(v: &Value) -> Result<[u32; 3], FErr> {
        match v {
            Value::String(s) => parse_resolution_str(s),
            Value::Array(a) => match a.as_slice() {
                [x] => {
                    let x = x
                        .as_u64()
                        .and_then(|n| u32::try_from(n).ok())
                        .ok_or_else(|| {
                            FErr::parse(
                                format!("--res expects N or NxNxN, got '{}'", v),
                                Some("Example: --res 128 or --res 128x64x128"),
                            )
                        })?;
                    if !(MIN_GRID_RES..=MAX_GRID_RES).contains(&x) {
                        return Err(FErr::parse(
                            format!(
                                "--res '{v}': each axis must be in {MIN_GRID_RES}..={MAX_GRID_RES}"
                            ),
                            Some("Example: --res 128"),
                        ));
                    }
                    Ok([x, x, x])
                }
                [x, y, z] => {
                    let mut out = [0u32; 3];
                    for (i, item) in [x, y, z].iter().enumerate() {
                        let n = item
                            .as_u64()
                            .and_then(|n| u32::try_from(n).ok())
                            .ok_or_else(|| {
                                FErr::parse(
                                    format!("--res expects N or NxNxN, got '{}'", v),
                                    Some("Example: --res 128 or --res 128x64x128"),
                                )
                            })?;
                        if !(MIN_GRID_RES..=MAX_GRID_RES).contains(&n) {
                            return Err(FErr::parse(
                                format!(
                                    "--res '{v}': each axis must be in {MIN_GRID_RES}..={MAX_GRID_RES}"
                                ),
                                Some("Example: --res 128"),
                            ));
                        }
                        out[i] = n;
                    }
                    Ok(out)
                }
                _ => Err(FErr::parse(
                    format!("--res expects N or NxNxN, got '{}'", v),
                    Some("Example: --res 128 or --res 128x64x128"),
                )),
            },
            _ => Err(FErr::parse(
                format!("--res expects N or NxNxN, got '{}'", v),
                Some("Example: --res 128 or --res 128x64x128"),
            )),
        }
    }

    struct SolveOptions {
        scene: ResultScene,
        preset: Option<String>,
        rain: Option<Map<String, Value>>,
        resolution: Option<[u32; 3]>,
        frames: u32,
        particles: Option<u32>,
        out_dir: Option<PathBuf>,
        format: OutputFormat,
        frame_start: u32,
        output: Output,
        thin_film: bool,
        shallow_water: bool,
        surface_scale: Option<u32>,
        recipe: Option<Value>,
        allow_coarse: bool,
        auto_receivers: bool,
        gpu_wait_ms: f64,
    }

    enum ResultScene {
        Session(Scene),
        Rain,
    }

    fn parse_solve_options(p: &Map<String, Value>) -> Result<SolveOptions, FErr> {
        let usage = Some("Usage: ba fluid <presets|solve|bench> [OPTIONS] (see ba fluid --help).");
        let has = |k: &str| p.get(k).is_some_and(|v| !v.is_null());
        let scene = match p.get("scene").and_then(Value::as_str) {
            None => ResultScene::Session(Scene::Blood),
            Some("rain") => ResultScene::Rain,
            Some(name) => ResultScene::Session(Scene::parse(name)?),
        };
        if matches!(scene, ResultScene::Rain) {
            for (key, flag) in [
                ("res", "--res"),
                ("layers", "--layers"),
                ("stride", "--stride"),
                ("preroll", "--preroll"),
                ("format", "--format"),
                ("no_mesh", "--no-mesh"),
                ("surface_scale", "--surface-scale"),
                ("recipe", "--recipe"),
                ("thin_film", "--thin-film"),
                ("shallow_water", "--shallow-water"),
                ("receivers", "--receivers"),
                ("allow_coarse", "--allow-coarse"),
            ] {
                if has(key) && p.get(key).and_then(Value::as_bool) != Some(false) {
                    return Err(FErr::parse(
                        format!("{flag} is not supported with --scene rain"),
                        Some(
                            "Use --rain JSON for rain settings, including shallow_water and thin_film.",
                        ),
                    ));
                }
            }
        }
        let preset = match p.get("preset") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => return Err(FErr::parse("--preset expects a value", usage)),
        };
        let rain = match p.get("rain") {
            None | Some(Value::Null) => None,
            Some(Value::Object(m)) => Some(m.clone()),
            Some(other) => {
                return Err(FErr::parse(
                    format!("--rain expects a JSON object: invalid type: {other}"),
                    None,
                ));
            }
        };
        let resolution = match p.get("res").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => Some(parse_resolution_value(v)?),
        };
        let frames = match p.get("frames").filter(|v| !v.is_null()) {
            None => DEFAULT_SOLVE_FRAMES,
            Some(v) => parse_count_value(v, "--frames")?,
        };
        let mut output = Output::default();
        if let Some(v) = p.get("layers").filter(|v| !v.is_null()) {
            let layers: Vec<String> = match v {
                Value::Array(a) => a
                    .iter()
                    .map(|x| {
                        x.as_str()
                            .map(str::to_string)
                            .ok_or_else(|| FErr::parse("--layers expects strings", usage))
                    })
                    .collect::<Result<_, _>>()?,
                Value::String(s) => s.split(',').map(|x| x.trim().to_string()).collect(),
                _ => return Err(FErr::parse("--layers expects strings", usage)),
            };
            output.layers = Some(
                serde_json::from_value(json!(layers))
                    .map_err(|e| FErr::parse(format!("--layers: {e}"), None))?,
            );
        }
        if let Some(v) = p.get("stride").filter(|v| !v.is_null()) {
            output.stride = parse_count_value(v, "--stride")?;
        }
        if let Some(v) = p.get("preroll").filter(|v| !v.is_null()) {
            output.preroll = v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| FErr::parse("--preroll expects a nonnegative integer", None))?;
        }
        let frame_start = match p.get("frame_start").filter(|v| !v.is_null()) {
            None => 1,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| FErr::parse("--frame-start expects a nonnegative integer", None))?,
        };
        let auto_receivers = match p.get("receivers") {
            None | Some(Value::Null) => true,
            Some(Value::String(s)) => match s.as_str() {
                "auto" => true,
                "none" => false,
                _ => return Err(FErr::parse("--receivers expects auto or none", None)),
            },
            Some(_) => return Err(FErr::parse("--receivers expects auto or none", None)),
        };
        let allow_coarse = p
            .get("allow_coarse")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let surface_scale = match p.get("surface_scale").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let scale = parse_count_value(v, "--surface-scale")?;
                if scale > 2 {
                    return Err(FErr::parse("--surface-scale expects 1 or 2", None));
                }
                Some(scale)
            }
        };
        let recipe = p.get("recipe").cloned();
        let thin_film = p.get("thin_film").and_then(Value::as_bool).unwrap_or(false);
        let shallow_water = p
            .get("shallow_water")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let particles = match p.get("particles").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => Some(parse_count_value(v, "--particles")?),
        };
        let out_dir = match p.get("out_dir").filter(|v| !v.is_null()) {
            None => None,
            Some(Value::String(s)) => Some(resolve_out_dir(s)?),
            Some(_) => return Err(FErr::parse("--out-dir expects a directory", usage)),
        };
        let format = match p.get("format").filter(|v| !v.is_null()) {
            None => None,
            Some(Value::String(s)) => Some(OutputFormat::parse(s)?),
            Some(_) => return Err(FErr::parse("--format expects a value", usage)),
        };
        output.no_mesh = p.get("no_mesh").and_then(Value::as_bool).unwrap_or(false);
        let gpu_wait_ms = p.get("gpu_wait_ms").and_then(Value::as_f64).unwrap_or(0.0);
        Ok(SolveOptions {
            scene,
            preset,
            rain,
            resolution,
            frames,
            particles,
            out_dir,
            format: format.unwrap_or(OutputFormat::Bfluid),
            frame_start,
            output,
            thin_film,
            shallow_water,
            surface_scale,
            recipe,
            allow_coarse,
            auto_receivers,
            gpu_wait_ms,
        })
    }

    fn solve_params(
        mut options: SolveOptions,
        explicit_format: Option<OutputFormat>,
    ) -> Result<SolveOptions, FErr> {
        let ResultScene::Session(scene) = options.scene else {
            return Ok(options);
        };
        if options.rain.is_some() {
            return Err(FErr::parse("--rain requires --scene rain", None));
        }
        let gas = scene.is_gas();
        options.format = match (gas, explicit_format) {
            (true, None | Some(OutputFormat::Vdb)) => OutputFormat::Vdb,
            (true, Some(other)) => {
                return Err(FErr::parse(
                    format!(
                        "--format {} is not a gas format: the fireball scene exports .vdb only",
                        other.extension()
                    ),
                    Some("Pipe the fireball scene through --format vdb, or pick --scene blood."),
                ));
            }
            (false, None) => OutputFormat::Bfluid,
            (false, Some(OutputFormat::Vdb)) => {
                return Err(FErr::parse(
                    "--format vdb needs a gas scene: blood and adhesion are liquid scenes",
                    Some("Use --format bfluid, ply or obj, or --scene fireball for .vdb."),
                ));
            }
            (false, Some(other)) => other,
        };
        options.output.sidecar = match options.format {
            OutputFormat::Ply => Some(Sidecar::Ply),
            OutputFormat::Obj => Some(Sidecar::Obj),
            _ => None,
        };
        if options.output.no_mesh && options.output.sidecar.is_some() {
            return Err(FErr::parse(
                format!(
                    "--no-mesh cannot write .{}: it is the surface mesh itself",
                    options.format.extension()
                ),
                Some("Drop --no-mesh or use --format bfluid."),
            ));
        }
        if (options.thin_film || options.shallow_water) && scene.is_gas() {
            return Err(FErr::parse(
                "--thin-film and --shallow-water require a liquid scene",
                None,
            ));
        }
        Ok(options)
    }

    fn run_rain(options: SolveOptions, end: u32) -> Result<Value, FErr> {
        if options.frame_start == 0 {
            return Err(FErr::parse(
                "--frame-start must be at least 1 for rain",
                None,
            ));
        }
        let mut fields = options.rain.unwrap_or_default();
        if let Some(name) = options.preset
            && fields.insert("preset".into(), name.into()).is_some()
        {
            return Err(FErr::parse(
                "supply the preset once with --preset or in --rain",
                None,
            ));
        }
        if let Some(drops) = options.particles
            && fields.insert("drops".into(), drops.into()).is_some()
        {
            return Err(FErr::parse(
                "supply drops once with --particles or in --rain",
                None,
            ));
        }
        let config = RainConfig::resolve(&Value::Object(fields)).map_err(fluid_err)?;
        let dir = options.out_dir.ok_or_else(|| {
            FErr::parse(
                "--scene rain requires --out-dir",
                Some("Choose a new or empty directory for the rain cache."),
            )
        })?;
        let started = Instant::now();
        let sequence = RainSequence::bake(&config, options.frame_start, end, &dir, || false)
            .map_err(fluid_err)?;
        let total_s = started.elapsed().as_secs_f64();
        Ok(json!({
            "ok": true,
            "command": "fluid.solve",
            "scene": "rain",
            "preset": config.preset,
            "particles": config.drops,
            "frames": options.frames,
            "gpu_wait_ms": options.gpu_wait_ms,
            "total_s": total_s,
            "avg_frame_ms": total_s * 1000.0 / f64::from(options.frames),
            "export": {
                "format": "rain",
                "out_dir": dir,
                "manifest": dir.join(RAIN_MANIFEST),
                "frame_start": sequence.first,
                "frame_end": sequence.last,
                "layers": sequence.summary(),
            },
        }))
    }

    fn run_solve(options: SolveOptions) -> Result<Value, FErr> {
        let end = options
            .frame_start
            .checked_add(options.frames - 1)
            .ok_or_else(|| FErr::parse("fluid frame range exceeds u32", None))?;
        let ResultScene::Session(scene) = options.scene else {
            return run_rain(options, end);
        };
        let gas = scene.is_gas();
        let mut plan = ScenePlan::build(
            scene,
            options.resolution,
            options.particles,
            options.preset.as_deref(),
        )?;
        let resolution = plan.domain.resolution;
        if let Some(fields) = options.recipe.clone() {
            if gas {
                return Err(FErr::parse("--recipe requires a liquid scene", None));
            }
            if options.preset.is_some()
                && (fields.get("preset").is_some() || fields.pointer("/physics/preset").is_some())
            {
                return Err(FErr::parse(
                    "supply the preset once with --preset or in --recipe",
                    None,
                ));
            }
            let base = options
                .preset
                .as_ref()
                .map(|_| LiquidRecipe::from_domain(&plan.domain));
            LiquidRecipe::resolve(base, fields)
                .map_err(fluid_err)?
                .apply(&mut plan.domain);
            plan.preset = json!(plan.domain.liquid.preset);
            if let Some(n) = options.particles {
                plan.domain.liquid.max_particles = n;
            }
        }
        if let Some(scale) = options.surface_scale {
            plan.domain.meshing.surface_scale = scale;
        }
        let requested_scale = plan.domain.meshing.surface_scale;
        plan.domain.validate().map_err(fluid_err)?;
        let voxel_mm = 1000.0 * plan.domain.voxel_size();
        let warning = plan.domain.resolution_warning();
        if let Some(issue) = &warning
            && !options.allow_coarse
        {
            return Err(FErr::parse(
                format!("{}: {}", issue.code, issue.message),
                Some(issue.fix_hint.as_str()),
            ));
        }
        let preset = plan.preset.clone();
        if options.thin_film {
            plan.thin_film.get_or_insert_default();
        }
        if options.shallow_water {
            plan.shallow_water.get_or_insert_default();
        }
        let mut session = FluidSession::new();
        session.init_domain(plan.domain).map_err(fluid_err)?;
        for emitter in plan.liquid {
            session.add_emitter(emitter).map_err(fluid_err)?;
        }
        for emitter in plan.gas {
            session.add_gas_emitter(emitter).map_err(fluid_err)?;
        }
        for collider in plan.colliders {
            session.add_obstacle(collider).map_err(fluid_err)?;
        }
        if !gas
            && (!options.auto_receivers
                || options.output.no_mesh
                || options
                    .output
                    .layers
                    .as_ref()
                    .is_some_and(|layers| !layers.contains(&Layer::Wetting)))
        {
            session.set_receivers(&[]).map_err(fluid_err)?;
        }
        if let Some(film) = plan.thin_film {
            session.attach_thin_film(film).map_err(fluid_err)?;
        }
        if let Some(sw) = plan.shallow_water {
            session.attach_shallow_water(sw).map_err(fluid_err)?;
        }
        let overlap_warnings = session.validate_scene().map_err(fluid_err)?.issues;
        let mut sequence =
            Sequence::new(&session, options.frame_start, end, options.output).map_err(fluid_err)?;
        let layers: Vec<_> = sequence.layers.keys().copied().collect();
        if let Some(dir) = &options.out_dir {
            std::fs::create_dir_all(dir).map_err(|error| {
                FErr::internal(format!(
                    "cannot create --out-dir '{}': {error}",
                    dir.display()
                ))
            })?;
        }
        let started = Instant::now();
        let mut step_ms_sum = 0.0f64;
        let mut mesh_ms_sum = 0.0f64;
        let mut peak_particles = 0u32;
        let mut peak_whitewater = 0u32;
        let mut speed_peak = 0f32;
        let mut speed_clamps = 0u64;
        let mut cfl_limited = 0u32;
        let mut rejected = 0u64;
        let mut peak_triangles = 0usize;
        let mut stuck_particles = 0u32;
        let mut peak_bricks = 0u32;
        let mut max_temp_k = 0.0f32;
        let steps = sequence.steps().map_err(fluid_err)?;
        for step in 0..steps {
            let telemetry = session.step_frame().map_err(fluid_err)?;
            if let Some(liquid) = &telemetry.liquid {
                step_ms_sum += liquid.step_ms;
                peak_particles = peak_particles.max(liquid.particle_count);
                peak_whitewater = peak_whitewater.max(liquid.whitewater_count);
                speed_peak = speed_peak.max(liquid.max_speed);
                speed_clamps += u64::from(liquid.primary_speed_clamps);
                cfl_limited += u32::from(liquid.requested_substeps > liquid.substeps);
                rejected += u64::from(liquid.whitewater_rejected);
                stuck_particles = liquid.stuck_particles;
            }
            if let Some(sw) = &telemetry.shallow_water {
                step_ms_sum += sw.step_ms;
            }
            if let Some(film) = &telemetry.thin_film {
                step_ms_sum += film.step_ms;
            }
            if let Some(gas) = &telemetry.gas {
                step_ms_sum += gas.step_ms;
                peak_bricks = peak_bricks.max(gas.active_bricks);
                max_temp_k = max_temp_k.max(gas.max_temp_k);
            }
            let Some(frame) = sequence.frame_at(step) else {
                continue;
            };
            for &layer in &layers {
                if let Some(surface) = sequence
                    .capture(&mut session, layer, frame, options.out_dir.as_deref())
                    .map_err(fluid_err)?
                {
                    mesh_ms_sum += surface.mesh.extract_ms;
                    if layer == Layer::Liquid {
                        peak_triangles = peak_triangles.max(surface.mesh.triangle_count());
                    }
                }
            }
        }
        if let Some(dir) = &options.out_dir {
            sequence.seal(dir).map_err(fluid_err)?;
        }
        let total_s = started.elapsed().as_secs_f64();
        let frame_count = f64::from(steps);
        let adapter = session.adapter_summary();
        let liquid_summary = (!gas).then(|| {
            json!({
                "particles_peak": peak_particles,
                "narrow_band":session.band_summary(),"reserved_bytes":session.liquid_buffer_bytes(),"live_buffer_bytes":session.liquid_live_bytes(),
                "whitewater_peak": peak_whitewater,
                "max_speed_m_s": speed_peak,
                "primary_speed_clamps": speed_clamps,
                "cfl_limited_frames": cfl_limited,
                "rejected_births": rejected,
                "triangles_peak": peak_triangles,
                "stuck_particles": stuck_particles,
            })
        });
        let gas_summary = gas.then(|| {
            json!({
                "active_bricks_peak": peak_bricks,
                "max_temp_k": max_temp_k,
            })
        });
        let export_summary = options.out_dir.as_ref().map(|dir| {
            let (files, bytes) = sequence.file_totals();
            json!({
                "format": options.format.extension(),
                "out_dir": dir.display().to_string(),
                "files": files,
                "bytes": bytes,
                "manifest": dir.join(MANIFEST),
                "layers": sequence.summary(),
                "frame_start": sequence.frame_start,
                "frame_end": sequence.frame_end,
                "stride": sequence.output.stride,
                "preroll": sequence.output.preroll,
            })
        });
        Ok(json!({
            "ok": true,
            "command": "fluid.solve",
            "voxel_mm": voxel_mm,
            "surface_mm": voxel_mm / session.surface_scale() as f32,
            "requested_surface_scale":requested_scale,"surface_scale":session.surface_scale(), "optics":sequence.optics,
            "warnings": warning
                .iter()
                .chain(overlap_warnings.iter())
                .map(|issue| json!(issue))
                .chain((session.surface_scale() < requested_scale).then(|| json!({
                    "code": "SURFACE_SCALE_FALLBACK",
                    "message": format!(
                        "meshing.surface_scale {requested_scale} did not fit the memory budget: the surface was built at scale {}",
                        session.surface_scale()
                    ),
                    "fix_hint": "Lower the resolution or raise memory_budget.max_vram_bytes.",
                })))
                .collect::<Vec<_>>(),
            "gpu_wait_ms": options.gpu_wait_ms,
            "scene": scene.label(),
            "preset": preset,
            "resolution": resolution,
            "frames": options.frames,
            "meshing": !gas && !sequence.output.no_mesh,
            "adapter": adapter.map(|summary| json!({
                "name": summary.name,
                "backend": summary.backend,
                "device_type": summary.device_type,
            })),
            "liquid": liquid_summary,
            "gas": gas_summary,
            "total_s": total_s,
            "avg_frame_ms": (total_s * 1000.0) / frame_count,
            "avg_step_ms": step_ms_sum / frame_count,
            "avg_mesh_ms": mesh_ms_sum / frame_count,
            "export": export_summary,
        }))
    }

    fn run_bench(p: &Map<String, Value>) -> Result<Value, FErr> {
        let usage = Some("Usage: ba fluid <presets|solve|bench> [OPTIONS] (see ba fluid --help).");
        let mut scene = Scene::Blood;
        let mut resolution = DEFAULT_RESOLUTION;
        let mut frames = DEFAULT_BENCH_FRAMES;
        let mut particles = DEFAULT_PARTICLES;
        let mut mesh = true;
        if let Some(name) = p.get("scene").and_then(Value::as_str) {
            if name == "rain" {
                return Err(FErr::parse("--scene rain requires ba fluid solve", None));
            }
            scene = Scene::parse(name)?;
        }
        if let Some(v) = p.get("res").filter(|v| !v.is_null()) {
            resolution = parse_resolution_value(v)?;
        }
        if let Some(v) = p.get("frames").filter(|v| !v.is_null()) {
            frames = parse_count_value(v, "--frames")?;
        }
        if let Some(v) = p.get("particles").filter(|v| !v.is_null()) {
            particles = parse_count_value(v, "--particles")?;
        }
        if p.get("no_mesh").and_then(Value::as_bool) == Some(true) {
            mesh = false;
        }
        if scene == Scene::Adhesion {
            return Err(FErr::parse(
                "--scene adhesion is a solve scene: ba fluid bench runs blood or fireball",
                Some(
                    "Use --scene blood or --scene fireball (see ba fluid solve --scene adhesion).",
                ),
            ));
        }
        let _ = usage;
        let gpu_wait_ms = p.get("gpu_wait_ms").and_then(Value::as_f64).unwrap_or(0.0);
        let report = if scene.is_gas() {
            bench_scene::run_gas_benchmark(resolution, frames)
        } else {
            bench_scene::run_liquid_benchmark(resolution, frames, particles, mesh)
        }
        .map_err(fluid_err)?;
        let mut value =
            serde_json::to_value(report).map_err(|error| FErr::internal(error.to_string()))?;
        value["gpu_wait_ms"] = json!(gpu_wait_ms);
        Ok(value)
    }

    pub(super) fn run(sub: u8, params_json: &[u8]) -> Result<Vec<u8>, FErr> {
        let parsed = parse_json(params_json).map_err(|e| FErr::parse(e, None))?;
        if sub == 4 {
            let value = ba_fluid_gpu::list_presets_json();
            return json_bytes(&value).map_err(FErr::internal);
        }
        let p = parsed
            .as_object()
            .ok_or_else(|| FErr::parse("fluid parameters must be a JSON object", None))?;
        match sub {
            1 => {
                let explicit_format = match p.get("format").filter(|v| !v.is_null()) {
                    None => None,
                    Some(Value::String(s)) => Some(OutputFormat::parse(s)?),
                    Some(_) => return Err(FErr::parse("--format expects a value", None)),
                };
                let options = parse_solve_options(p)?;
                let options = solve_params(options, explicit_format)?;
                let value = run_solve(options)?;
                json_bytes(&value).map_err(FErr::internal)
            }
            2 => {
                let mut options = parse_solve_options(p)?;
                options.scene = ResultScene::Rain;
                if options.rain.is_none() {
                    options.rain = Some(Map::new());
                }
                let end = options
                    .frame_start
                    .checked_add(options.frames - 1)
                    .ok_or_else(|| FErr::parse("fluid frame range exceeds u32", None))?;
                let value = run_rain(options, end)?;
                json_bytes(&value).map_err(FErr::internal)
            }
            3 => {
                let value = run_bench(p)?;
                json_bytes(&value).map_err(FErr::internal)
            }
            other => Err(FErr::parse(
                format!("unknown RT_FLUID_OP subopcode {other}"),
                None,
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// 52 RT_EDIT_MEDIA_OP
// ---------------------------------------------------------------------------

fn rt_edit_media_op(payload: &[u8]) -> i32 {
    let sub = match read_u8(payload) {
        Ok(s) => s,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    let rest = &payload[1..];
    match edit_media_ops::run(sub, rest) {
        Ok((rc, bytes)) => {
            if rc == 0 {
                set_out_vec(bytes);
            } else {
                set_err_vec(bytes);
            }
            rc
        }
        Err(e) => {
            set_err(e);
            -1
        }
    }
}

mod edit_media_ops {
    use super::*;
    use anyhow::{Context, Result, bail, ensure};
    use ba_edit::{Op, Project, Source};
    use std::io::Write as _;

    pub(super) fn run(sub: u8, rest: &[u8]) -> Result<(i32, Vec<u8>), String> {
        match sub {
            1 => match project_open_inspect(rest) {
                Ok(v) => Ok((0, v)),
                Err(e) => Ok((1, e.into_bytes())),
            },
            2 => match project_apply_resolved(rest) {
                Ok(v) => Ok((0, v)),
                Err(e) => Ok((1, e.into_bytes())),
            },
            3 => match read_scoped_or_blob(rest) {
                Ok(v) => Ok((0, v)),
                Err(e) => Ok((1, e.into_bytes())),
            },
            4 => match transcode_still_op(rest) {
                Ok(v) => Ok((0, v)),
                Err(e) => Ok((1, e.into_bytes())),
            },
            5 => match decode_audio_preview_op(rest) {
                Ok(v) => Ok((0, v)),
                Err(e) => Ok((1, e.into_bytes())),
            },
            6 => match render_frame_still_op(rest) {
                Ok(v) => Ok((0, v)),
                Err(e) => Ok((1, e.into_bytes())),
            },
            7 => match build_start(rest) {
                Ok(v) => Ok((0, v)),
                Err(e) => Ok((1, e.into_bytes())),
            },
            8 => match build_poll(rest) {
                Ok(v) => Ok((0, v)),
                Err(e) => Ok((1, e.into_bytes())),
            },
            9 => match build_cancel(rest) {
                Ok(v) => Ok((0, v)),
                Err(e) => Ok((1, e.into_bytes())),
            },
            other => Err(format!("unknown RT_EDIT_MEDIA_OP subopcode {other}")),
        }
    }

    fn open_remote(dir: &str) -> Result<Project, String> {
        Project::open(dir)
            .and_then(|p| p.for_remote())
            .map_err(|e| format!("{e:#}"))
    }

    fn collect_files(
        root: &Path,
        dir: &Path,
        rel: &str,
        out: &mut Vec<Value>,
    ) -> std::io::Result<()> {
        let mut entries: Vec<_> = std::fs::read_dir(dir)?.filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let name = entry.file_name();
            let name_str = name.to_string_lossy().into_owned();
            let path = entry.path();
            let ft = entry.file_type()?;
            if ft.is_symlink() {
                continue;
            }
            let child_rel = if rel.is_empty() {
                name_str.clone()
            } else {
                format!("{rel}/{name_str}")
            };
            if ft.is_dir() {
                if name_str == ".baku-edit" {
                    continue;
                }
                collect_files(root, &path, &child_rel, out)?;
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            let meta = match std::fs::symlink_metadata(&path) {
                Ok(m) => m,
                Err(_) => continue,
            };
            let len = meta.len();
            let mtime_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .and_then(|d| i64::try_from(d.as_nanos()).ok())
                .unwrap_or(0);
            let normalized = child_rel.replace('\\', "/");
            let sealed = normalized
                .strip_prefix("media/blobs/")
                .is_some_and(is_hex64);
            let hash = if sealed {
                normalized
                    .strip_prefix("media/blobs/")
                    .map(|h| h.to_ascii_lowercase())
            } else {
                None
            };
            out.push(json!({
                "path": normalized,
                "len": len,
                "mtime_ns": mtime_ns,
                "sealed": sealed,
                "hash": hash,
            }));
            let _ = root;
        }
        Ok(())
    }

    fn project_open_inspect(rest: &[u8]) -> Result<Vec<u8>, String> {
        let (dir_b, _) = read_lp(rest)?;
        let dir = as_utf8(dir_b)?;
        let project = open_remote(dir)?;
        let head_bytes = project
            .read_scoped("project.json", usize::MAX)
            .map_err(|e| format!("{e:#}"))?;
        let head = blake3::hash(&head_bytes).to_hex().to_string();
        let t = project.inspect().map_err(|e| format!("{e:#}"))?;
        let name = project
            .directory()
            .file_name()
            .context("missing label")
            .map_err(|e: anyhow::Error| format!("{e:#}"))?
            .to_string_lossy()
            .into_owned();
        let project_json: Value = serde_json::from_slice(&head_bytes).map_err(|e| e.to_string())?;
        let mut inspect = serde_json::to_value(&t).map_err(|e| e.to_string())?;
        if let Some(obj) = inspect.as_object_mut() {
            obj.entry("name".to_string())
                .or_insert_with(|| Value::String(t.name.clone()));
        }
        let mut files = Vec::new();
        collect_files(project.directory(), project.directory(), "", &mut files)
            .map_err(|e| e.to_string())?;
        let value = json!({
            "ok": true,
            "name": name,
            "revision": t.revision,
            "head": head,
            "fps_num": t.rate.num,
            "fps_den": t.rate.den,
            "width": t.canvas[0],
            "height": t.canvas[1],
            "duration_frames": t.end(),
            "project_json": project_json,
            "inspect": inspect,
            "files": files,
        });
        json_bytes(&value)
    }

    fn normalize_op(v: &Value) -> Result<Value, String> {
        let obj = v.as_object().ok_or("edit op must be an object")?;
        if obj.contains_key("op") {
            return Ok(v.clone());
        }
        if obj.len() == 1 {
            let (key, inner) = obj.iter().next().unwrap();
            if let Some(inner_obj) = inner.as_object() {
                let mut out = Map::new();
                out.insert("op".into(), Value::String(key.clone()));
                for (k, val) in inner_obj {
                    out.insert(k.clone(), val.clone());
                }
                return Ok(Value::Object(out));
            }
            if key == "take.pick" || key == "retake" {
                return Err(format!("edit op '{key}' needs an object body"));
            }
        }
        Err("edit op must be named (op + fields)".into())
    }

    fn parse_ops(params: &Value) -> Result<Vec<Op>, String> {
        let mut raw_ops: Vec<&Value> = Vec::new();
        match params {
            Value::Array(items) => raw_ops.extend(items.iter()),
            Value::Object(obj) => {
                if let Some(Value::Array(items)) = obj.get("ops") {
                    raw_ops.extend(items.iter());
                } else if obj.get("op").is_some() || obj.len() == 1 {
                    raw_ops.push(params);
                } else {
                    return Err("edit params require 'ops' or a single op".into());
                }
            }
            _ => return Err("edit params must be an object or array".into()),
        }
        let mut ops = Vec::with_capacity(raw_ops.len());
        for item in raw_ops {
            let norm = normalize_op(item)?;
            let op: Op =
                serde_json::from_value(norm).map_err(|e| format!("invalid edit op: {e}"))?;
            ops.push(op);
        }
        if ops.is_empty() {
            return Err("empty batch".into());
        }
        Ok(ops)
    }

    fn request_bytes(req: &Map<String, Value>) -> Vec<u8> {
        if let Some(Value::Array(items)) = req.get("request") {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                if let Some(n) = item.as_u64().and_then(|n| u8::try_from(n).ok()) {
                    out.push(n);
                }
            }
            return out;
        }
        if let Some(Value::String(s)) = req.get("request") {
            if let Some(bytes) = decode_hex_any(s) {
                return bytes;
            }
            return s.as_bytes().to_vec();
        }
        if let Some(Value::Object(o)) = req.get("request")
            && let Some(Value::Array(items)) = o.get("bytes")
        {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                if let Some(n) = item.as_u64().and_then(|n| u8::try_from(n).ok()) {
                    out.push(n);
                }
            }
            return out;
        }
        if let Some(Value::String(s)) = req.get("request_hash_hex") {
            if let Some(bytes) = decode_hex_any(s) {
                return bytes;
            }
            return s.as_bytes().to_vec();
        }
        Vec::new()
    }

    fn project_apply_resolved(rest: &[u8]) -> Result<Vec<u8>, String> {
        let (dir_b, rest) = read_lp(rest)?;
        let (req_b, _) = read_lp(rest)?;
        let dir = as_utf8(dir_b)?;
        let req_value = parse_json(req_b)?;
        let req = req_value
            .as_object()
            .ok_or("project_apply_resolved request must be a JSON object")?;
        let base_revision = match req.get("base_revision") {
            Some(Value::Number(n)) => n.as_u64().ok_or("base_revision must be a u64")?,
            Some(Value::String(s)) => s
                .parse::<u64>()
                .map_err(|_| "base_revision must be a u64")?,
            _ => return Err("base_revision is required".into()),
        };
        let request_id = req
            .get("request_id")
            .and_then(Value::as_str)
            .ok_or("request_id is required")?;
        let params = req.get("params").cloned().unwrap_or(Value::Null);
        let ops = parse_ops(&params)?;
        let bytes = request_bytes(req);
        let project = open_remote(dir)?;
        let receipt = project
            .apply_resolved(base_revision, request_id, &bytes, ops, || true)
            .map_err(|e| format!("{e:#}"))?;
        let value = json!({
            "revision": receipt.revision,
            "same_rev_update": false,
            "result": serde_json::to_value(&receipt).map_err(|e| e.to_string())?,
        });
        json_bytes(&value)
    }

    fn read_scoped_or_blob(rest: &[u8]) -> Result<Vec<u8>, String> {
        let (dir_b, rest) = read_lp(rest)?;
        let kind = *rest.first().ok_or("missing read kind byte")?;
        let (key_b, _) = read_lp(&rest[1..])?;
        let dir = as_utf8(dir_b)?;
        let key = as_utf8(key_b)?;
        let project = open_remote(dir)?;
        match kind {
            0 => project
                .read_scoped(key, usize::MAX)
                .map_err(|e| format!("{e:#}")),
            1 => {
                let blob = project.asset_blob(key).map_err(|e| format!("{e:#}"))?;
                project.check_blob(&blob).map_err(|e| format!("{e:#}"))?;
                project
                    .read_scoped(&blob.path, usize::MAX)
                    .map_err(|e| format!("{e:#}"))
            }
            other => Err(format!("unknown read kind {other}")),
        }
    }

    // ---- media transcode (ported from ba-remote-edit/src/media.rs) ----

    const MEDIA_MAX_BYTES: usize = 64 << 20;

    fn check_media_size(w: u32, h: u32) -> Result<()> {
        ensure!(
            w >= 1
                && h >= 1
                && usize::try_from(w)
                    .ok()
                    .and_then(|w| usize::try_from(h).ok().and_then(|h| w.checked_mul(h)))
                    .and_then(|p| p.checked_mul(4))
                    .is_some(),
            "frame dimensions out of range: {w}x{h}"
        );
        Ok(())
    }

    static MEDIA_SRGB: LazyLock<Vec<u8>> = LazyLock::new(|| {
        (0..=u16::MAX)
            .map(|i| {
                let v = f32::from(i) / 65535.;
                let encoded = if v <= 0.0031308 {
                    12.92 * v
                } else {
                    1.055 * v.powf(1. / 2.4) - 0.055
                };
                (encoded * 255.).round() as u8
            })
            .collect()
    });

    static MEDIA_LINEAR: LazyLock<[f32; 256]> = LazyLock::new(|| {
        std::array::from_fn(|i| {
            let v = i as f32 / 255.;
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        })
    });

    fn media_srgb(table: &[u8], v: f32) -> u8 {
        table[(v * 65535.).round() as u16 as usize]
    }

    fn decode_exr(input: &[u8]) -> Result<image::DynamicImage> {
        use exr::prelude::{Compression, MetaData, ReadChannels, ReadLayers, read};
        use image::{Rgba, RgbaImage};
        let meta = MetaData::read_from_buffered(&input[..input.len().min(256 << 10)], true)?;
        let [header] = meta.headers.as_slice() else {
            bail!("expected a single EXR frame");
        };
        let display = header.shared_attributes.display_window;
        for size in [
            display.size,
            header.layer_size,
            header.max_block_pixel_size(),
        ] {
            check_media_size(size.x().try_into()?, size.y().try_into()?)?;
        }
        ensure!(!header.deep, "unsupported EXR layout");
        ensure!(
            !matches!(
                header.compression,
                Compression::DWAA(_) | Compression::DWAB(_)
            ),
            "unsupported EXR compression"
        );
        let layer = header.own_attributes.layer_position;
        let offset = (
            i64::from(layer.x()) - i64::from(display.position.x()),
            i64::from(layer.y()) - i64::from(display.position.y()),
        );
        let (w, h) = (display.size.x() as u32, display.size.y() as u32);
        let table = &*MEDIA_SRGB;
        let frame = read()
            .no_deep_data()
            .largest_resolution_level()
            .rgba_channels(
                move |_, _| RgbaImage::new(w, h),
                move |out, pos, (r, g, b, a): (f32, f32, f32, f32)| {
                    let x = (pos.x() as i64 + offset.0) as u32;
                    let y = (pos.y() as i64 + offset.1) as u32;
                    if x < w && y < h {
                        out.put_pixel(
                            x,
                            y,
                            Rgba([
                                media_srgb(table, r),
                                media_srgb(table, g),
                                media_srgb(table, b),
                                (a * 255.).round() as u8,
                            ]),
                        );
                    }
                },
            )
            .first_valid_layer()
            .all_attributes()
            .non_parallel()
            .pedantic()
            .from_buffered(std::io::Cursor::new(input))?;
        Ok(image::DynamicImage::ImageRgba8(
            frame.layer_data.channel_data.pixels,
        ))
    }

    fn decode_media(input: &[u8]) -> Result<image::DynamicImage> {
        use image::{ImageDecoder, ImageFormat, ImageReader, Limits};
        let format = image::guess_format(input)?;
        match format {
            ImageFormat::OpenExr => return decode_exr(input),
            ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP => {}
            _ => bail!("expected a PNG, JPEG, WebP or EXR frame"),
        }
        let mut limits = Limits::no_limits();
        let mut reader = ImageReader::with_format(std::io::Cursor::new(input), format);
        reader.limits(limits.clone());
        let decoder = reader.into_decoder()?;
        let (w, h) = decoder.dimensions();
        check_media_size(w, h)?;
        limits.reserve(decoder.total_bytes())?;
        Ok(image::DynamicImage::from_decoder(decoder)?)
    }

    fn fit_size(w: u32, h: u32, max_width: u32, max_height: u32) -> (u32, u32) {
        if max_width == 0 {
            return (w, h);
        }
        let x = w.min(max_width);
        let y = if max_height == 0 {
            h
        } else {
            h.min(max_height)
        };
        if x * h <= y * w {
            (x, ((x * h + w / 2) / w).max(1))
        } else {
            (((y * w + h / 2) / h).max(1), y)
        }
    }

    fn coverage(i: u32, src: u32, dst: u32) -> impl Iterator<Item = (u32, u32)> + Clone {
        let lo = i * src;
        let hi = lo + src;
        (lo / dst..hi.div_ceil(dst)).map(move |p| (p, hi.min((p + 1) * dst) - lo.max(p * dst)))
    }

    fn half_rgb(src: &image::RgbImage, w: u32, h: u32) -> image::DynamicImage {
        use rayon::prelude::*;
        let mut out = image::RgbImage::new(w, h);
        let stride = w as usize * 6;
        let table = &*MEDIA_SRGB;
        let linear = &*MEDIA_LINEAR;
        out.par_chunks_exact_mut(stride / 2)
            .zip(src.par_chunks_exact(stride * 2))
            .for_each(|(row, rows)| {
                let (a, b) = rows.split_at(stride);
                for ((p, t), u) in row
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(a.as_chunks::<6>().0)
                    .zip(b.as_chunks::<6>().0)
                {
                    for i in 0..3 {
                        let sum = linear[t[i] as usize]
                            + linear[t[i + 3] as usize]
                            + linear[u[i] as usize]
                            + linear[u[i + 3] as usize];
                        p[i] = media_srgb(table, sum * 0.25);
                    }
                }
            });
        image::DynamicImage::ImageRgb8(out)
    }

    fn scale_image(src: image::RgbaImage, w: u32, h: u32) -> image::DynamicImage {
        use image::RgbaImage;
        use rayon::prelude::*;
        let (sw, sh) = image::GenericImageView::dimensions(&src);
        let mut out = RgbaImage::new(w, h);
        let linear = &*MEDIA_LINEAR;
        let table = &*MEDIA_SRGB;
        out.par_chunks_exact_mut(w as usize * 4)
            .enumerate()
            .for_each(|(y, row)| {
                let rows = coverage(y as u32, sh, h);
                for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let cols = coverage(x as u32, sw, w);
                    let mut sum = [0.; 3];
                    let mut alpha = 0.;
                    for (sy, dy) in rows.clone() {
                        for (sx, dx) in cols.clone() {
                            let rgba = image::GenericImageView::get_pixel(&src, sx, sy).0;
                            let weight = f64::from(dx * dy * u32::from(rgba[3]));
                            for c in 0..3 {
                                sum[c] += weight * f64::from(linear[rgba[c] as usize]);
                            }
                            alpha += weight;
                        }
                    }
                    if alpha > 0. {
                        for c in 0..3 {
                            pixel[c] = media_srgb(table, (sum[c] / alpha) as f32);
                        }
                        pixel[3] = (alpha / f64::from(sw * sh)).round() as u8;
                    }
                }
            });
        image::DynamicImage::ImageRgba8(out)
    }

    #[derive(Default)]
    struct Encoded {
        bytes: Vec<u8>,
        overflow: bool,
    }

    impl std::io::Write for Encoded {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.overflow || buf.len() > MEDIA_MAX_BYTES - self.bytes.len() {
                self.overflow = true;
                return Err(std::io::Error::other("encoded frame exceeds 64 MiB"));
            }
            self.bytes.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn encode_rgb_data(
        alpha: bool,
        pixels: &[u8],
        w: u32,
        h: u32,
        format: u8,
        quality: u8,
    ) -> Result<Vec<u8>> {
        let mut encoded = Encoded::default();
        if format == 2 {
            use jpeg_encoder::ColorType;
            let color = if alpha {
                ColorType::Rgba
            } else {
                ColorType::Rgb
            };
            let jpeg_w = u16::try_from(w).context("JPEG width exceeds 65535")?;
            let jpeg_h = u16::try_from(h).context("JPEG height exceeds 65535")?;
            jpeg_encoder::Encoder::new(&mut encoded, quality)
                .encode(pixels, jpeg_w, jpeg_h, color)?;
        } else {
            use png::ColorType;
            let mut encoder = png::Encoder::new(&mut encoded, w, h);
            encoder.set_color(if alpha {
                ColorType::Rgba
            } else {
                ColorType::Rgb
            });
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
            encoder.set_compression(png::Compression::Fast);
            let mut writer = encoder.write_header()?;
            let mut stream = writer.stream_writer_with_size(64 << 10)?;
            stream.write_all(pixels)?;
            stream.finish()?;
            writer.finish()?;
        }
        ensure!(!encoded.overflow, "encoded frame exceeds 64 MiB");
        Ok(encoded.bytes)
    }

    pub(super) fn media_transcode(
        input: &[u8],
        max_width: u32,
        max_height: u32,
        format: u8,
    ) -> Result<(u32, u32, Vec<u8>)> {
        ensure!(format <= 3, "unknown frame format: {format}");
        let mut frame = decode_media(input)?;
        let (w, h) = fit_size(
            image::GenericImageView::width(&frame),
            image::GenericImageView::height(&frame),
            max_width,
            max_height,
        );
        if image::GenericImageView::width(&frame) == w * 2
            && image::GenericImageView::height(&frame) == h * 2
            && let Some(rgb) = frame.as_rgb8()
        {
            frame = half_rgb(rgb, w, h);
        } else if w != image::GenericImageView::width(&frame)
            || h != image::GenericImageView::height(&frame)
        {
            frame = scale_image(frame.into_rgba8(), w, h);
        }
        match format {
            0 => return Ok((w, h, frame.into_rgb8().into_raw())),
            1 => return Ok((w, h, frame.into_rgba8().into_raw())),
            _ => {}
        }
        let alpha = frame.color().has_alpha();
        let pixels = if alpha {
            frame.into_rgba8().into_raw()
        } else {
            frame.into_rgb8().into_raw()
        };
        let bytes = encode_rgb_data(alpha, &pixels, w, h, format, 85)?;
        Ok((w, h, bytes))
    }

    fn transcode_still_op(rest: &[u8]) -> Result<Vec<u8>, String> {
        let (params_b, rest) = read_lp(rest)?;
        let (src, _) = read_lp(rest)?;
        let params = parse_json(params_b)?;
        let obj = params
            .as_object()
            .ok_or("transcode_still params must be a JSON object")?;
        let format = match obj.get("format") {
            Some(Value::String(s)) => match s.as_str() {
                "rgb" => 0u8,
                "rgba" => 1u8,
                "jpeg" | "jpg" => 2u8,
                "png" => 3u8,
                other => return Err(format!("unknown frame format: {other}")),
            },
            Some(Value::Number(n)) => n
                .as_u64()
                .and_then(|v| u8::try_from(v).ok())
                .filter(|v| *v <= 3)
                .ok_or("unknown frame format")?,
            _ => return Err("transcode_still requires 'format'".into()),
        };
        let max_w = obj
            .get("max_w")
            .or_else(|| obj.get("max_width"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let max_h = obj
            .get("max_h")
            .or_else(|| obj.get("max_height"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let (w, h, data) =
            media_transcode(src, max_w, max_h, format).map_err(|e| format!("{e:#}"))?;
        let mut out = Vec::with_capacity(9 + data.len());
        out.extend_from_slice(&w.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
        out.push(if format == 2 { 1 } else { 0 });
        out.extend_from_slice(&data);
        Ok(out)
    }

    // ---- audio preview (ported from ba-remote-edit/src/audio.rs) ----

    const AUDIO_MAX_BINS: usize = 512;

    fn audio_levels(bytes: &[u8]) -> Option<(u32, Vec<u8>)> {
        use hound::{SampleFormat, WavReader};
        if bytes.starts_with(b"ID3") || bytes.first() == Some(&0xff) {
            return mp3_levels(bytes);
        }
        let wav = WavReader::new(bytes).ok()?;
        let spec = wav.spec();
        let bytes_per_sample = usize::from(spec.bits_per_sample / 8);
        if spec.channels == 0
            || spec.sample_rate == 0
            || !matches!(spec.bits_per_sample, 8 | 16 | 24 | 32)
            || bytes_per_sample == 0
            || wav.len() as usize > bytes.len() / bytes_per_sample
        {
            return None;
        }
        let mut levels = vec![0; wav.duration() as usize];
        match spec.sample_format {
            SampleFormat::Int => {
                let scale = 1. / (1_u32 << (spec.bits_per_sample - 1)) as f32;
                let mut samples = wav.into_samples::<i32>();
                fold_channels(&mut levels, spec.channels, || {
                    Some(samples.next()?.ok()? as f32 * scale)
                })?;
            }
            SampleFormat::Float => {
                let mut samples = wav.into_samples::<f32>();
                fold_channels(&mut levels, spec.channels, || {
                    samples.next()?.ok().filter(|s| s.is_finite())
                })?;
            }
        }
        Some((spec.sample_rate, levels))
    }

    fn mp3_levels(mut bytes: &[u8]) -> Option<(u32, Vec<u8>)> {
        use std::io::Cursor;
        use symphonia::{
            core::{
                codecs::audio::{AudioDecoder, well_known::CODEC_ID_MP3},
                formats::FormatReader,
                io::MediaSourceStream,
            },
            default::{codecs::MpaDecoder, formats::MpaReader},
        };
        if bytes.starts_with(b"ID3") {
            let size = bytes.get(6..10)?.iter().try_fold(0usize, |n, &b| {
                (b < 128).then_some((n << 7) | usize::from(b))
            })?;
            bytes = bytes.get(10 + size..)?;
        }
        if bytes.len() >= 128 && bytes[bytes.len() - 128..].starts_with(b"TAG") {
            bytes = &bytes[..bytes.len() - 128];
        }
        let stream = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
        let mut reader = MpaReader::try_new(stream, Default::default()).ok()?;
        let track = reader.tracks().first()?;
        let params = track.codec_params.as_ref()?.audio()?;
        if params.codec != CODEC_ID_MP3 {
            return None;
        }
        let rate = params.sample_rate?;
        let channels = params.channels.as_ref()?.count();
        if !(1..=2).contains(&channels) || !(8_000..=48_000).contains(&rate) {
            return None;
        }
        let expected = track.delay.and(track.num_frames).filter(|&n| n > 0);
        let mut decoder = MpaDecoder::try_new(params, &Default::default()).ok()?;
        let mut levels = Vec::new();
        let mut last = None;
        let mut samples = [0_f32; 1152 * 2];
        while let Some(packet) = reader.next_packet().ok()? {
            let buf = decoder.decode(&packet).ok()?;
            if buf.spec().rate() != rate || buf.spec().channels().count() != channels {
                return None;
            }
            let pcm = samples.get_mut(..buf.samples_interleaved())?;
            buf.copy_to_slice_interleaved(&mut *pcm);
            let start = levels.len();
            levels.resize(start + pcm.len() / channels, 0);
            let mut iter = pcm.iter().copied();
            fold_channels(&mut levels[start..], channels as u16, || {
                iter.next().filter(|s| s.is_finite())
            })?;
            last = Some(packet.data);
        }
        if levels.is_empty() || !bytes.ends_with(&last?) {
            return None;
        }
        if let Some(n) = expected {
            let len = usize::try_from(n).ok()?;
            if len > levels.len() {
                return None;
            }
            levels.truncate(len);
        }
        Some((rate, levels))
    }

    fn fold_channels(
        levels: &mut [u8],
        channels: u16,
        mut next: impl FnMut() -> Option<f32>,
    ) -> Option<()> {
        if channels == 0 {
            return None;
        }
        for level in levels {
            let mut peak = 0_f32;
            for _ in 0..channels {
                peak = peak.max(next()?.abs());
            }
            *level = (peak * 255. + 0.5) as u8;
        }
        Some(())
    }

    fn audio_peaks(window: &[u8], bins: usize) -> Vec<u8> {
        let count = bins.min(window.len());
        if count == 0 {
            return Vec::new();
        }
        let boundary = |i: usize| (i as u64 * window.len() as u64 / count as u64) as usize;
        (0..count)
            .map(|i| {
                window[boundary(i)..boundary(i + 1)]
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or_default()
            })
            .collect()
    }

    fn decode_audio_preview_op(rest: &[u8]) -> Result<Vec<u8>, String> {
        let (params_b, rest) = read_lp(rest)?;
        let (src, _) = read_lp(rest)?;
        let params = parse_json(params_b)?;
        let obj = params
            .as_object()
            .ok_or("decode_audio_preview params must be a JSON object")?;
        let mode = obj.get("mode").and_then(Value::as_str).unwrap_or("peaks");
        let bins = obj
            .get("bins")
            .and_then(Value::as_u64)
            .unwrap_or(AUDIO_MAX_BINS as u64)
            .min(AUDIO_MAX_BINS as u64) as usize;
        let start_s = obj.get("start_s").and_then(Value::as_f64).unwrap_or(0.0);
        let dur_s = obj.get("dur_s").and_then(Value::as_f64).unwrap_or(0.0);
        match mode {
            "peaks" => {
                let (rate, levels) =
                    audio_levels(src).ok_or("invalid or unsupported audio source")?;
                let duration_ms = (levels.len() as u64 * 1000) / rate as u64;
                let peaks: Vec<u8> = if dur_s > 0.0 {
                    let start_48 = (start_s.max(0.0) * 48000.0).round() as u64;
                    let count_48 = (dur_s * 48000.0).round().max(0.0) as u64;
                    let frame_at = |sample: u64| -> u64 {
                        sample
                            .checked_mul(u64::from(rate))
                            .map(|n| n / 48000)
                            .unwrap_or(u64::MAX)
                    };
                    let start = frame_at(start_48) as usize;
                    if start >= levels.len() {
                        Vec::new()
                    } else {
                        let end_48 = start_48.saturating_add(count_48);
                        let end = frame_at(end_48) as usize;
                        let end = end.clamp(start + 1, levels.len());
                        audio_peaks(&levels[start..end], bins)
                    }
                } else {
                    audio_peaks(&levels, bins)
                };
                let mut out = Vec::with_capacity(16 + peaks.len());
                out.extend_from_slice(&rate.to_le_bytes());
                out.extend_from_slice(&1u32.to_le_bytes());
                out.extend_from_slice(&duration_ms.to_le_bytes());
                out.extend_from_slice(&peaks);
                Ok(out)
            }
            "pcm" => {
                let mut temp = tempfile::NamedTempFile::new().map_err(|e| e.to_string())?;
                temp.write_all(src)
                    .map_err(|e: std::io::Error| e.to_string())?;
                temp.flush().map_err(|e: std::io::Error| e.to_string())?;
                let pcm =
                    ba_edit::decode_audio_48k_stereo(temp.path()).map_err(|e| format!("{e:#}"))?;
                let total_frames = pcm.len() / 2;
                let (start_frame, frame_count) = if dur_s > 0.0 {
                    let start = (start_s.max(0.0) * 48000.0).round() as usize;
                    let count = (dur_s * 48000.0).round().max(0.0) as usize;
                    (
                        start.min(total_frames),
                        count.min(total_frames.saturating_sub(start.min(total_frames))),
                    )
                } else {
                    (0, total_frames)
                };
                let slice = &pcm[start_frame * 2..(start_frame + frame_count) * 2];
                let mut wav = std::io::Cursor::new(Vec::new());
                {
                    let spec = hound::WavSpec {
                        channels: 2,
                        sample_rate: 48000,
                        bits_per_sample: 24,
                        sample_format: hound::SampleFormat::Int,
                    };
                    let mut writer =
                        hound::WavWriter::new(&mut wav, spec).map_err(|e| e.to_string())?;
                    for &s in slice {
                        let q = (s.clamp(-1.0, 1.0) * 8_388_607.0).round() as i32;
                        writer.write_sample(q).map_err(|e| e.to_string())?;
                    }
                    writer.finalize().map_err(|e| e.to_string())?;
                }
                let wav_bytes = wav.into_inner();
                let duration_ms = (frame_count as u64 * 1000) / 48000;
                let mut out = Vec::with_capacity(16 + wav_bytes.len());
                out.extend_from_slice(&48000u32.to_le_bytes());
                out.extend_from_slice(&2u32.to_le_bytes());
                out.extend_from_slice(&duration_ms.to_le_bytes());
                out.extend_from_slice(&wav_bytes);
                Ok(out)
            }
            other => Err(format!("unknown audio preview mode '{other}'")),
        }
    }

    // ---- render_frame_still ----

    fn render_frame_still_op(rest: &[u8]) -> Result<Vec<u8>, String> {
        let (dir_b, rest) = read_lp(rest)?;
        let (params_b, _) = read_lp(rest)?;
        let dir = as_utf8(dir_b)?;
        let params = parse_json(params_b)?;
        let obj = params
            .as_object()
            .ok_or("render_frame_still params must be a JSON object")?;
        let project = Project::open(dir)
            .and_then(|p| p.for_remote())
            .map_err(|e| format!("{e:#}"))?;
        let t = project.snapshot().map_err(|e| format!("{e:#}"))?;
        let revision = obj
            .get("revision")
            .and_then(Value::as_u64)
            .unwrap_or(t.revision);
        if revision != t.revision {
            return Err(format!(
                "REV_CONFLICT: stale build revision (expected {revision}, current {})",
                t.revision
            ));
        }
        let frame_i = obj.get("frame").and_then(Value::as_i64).unwrap_or(0);
        if frame_i < 0 {
            return Err("invalid frame: must be non-negative".into());
        }
        let frame_idx = frame_i as u32;
        if frame_idx >= t.end() {
            return Err(format!("frame {frame_idx} out of range 0..{}", t.end()));
        }
        let max_w = obj.get("width").and_then(Value::as_u64).unwrap_or(0) as u32;
        let max_h = obj.get("height").and_then(Value::as_u64).unwrap_or(0) as u32;
        let format_str = obj.get("format").and_then(Value::as_str).unwrap_or("png");
        let format = match format_str {
            "png" => 3u8,
            "jpeg" | "jpg" => 2u8,
            other => return Err(format!("unknown frame format: {other}")),
        };
        let quality = obj
            .get("quality")
            .and_then(Value::as_u64)
            .unwrap_or(85)
            .clamp(1, 100) as u8;
        let build = project
            .build_with_progress(Some(t.revision), |_| Ok(()))
            .map_err(|e| format!("{e:#}"))?;
        let movie = build
            .movies
            .first()
            .context("missing master")
            .map_err(|e| format!("{e:#}"))?;
        let movie_path = project
            .directory()
            .join("masters")
            .join(&build.generation)
            .join(&movie.file);
        let video = movie.profile.video(&t);
        let frames = t.end();
        let samples = usize::try_from(t.samples().map_err(|e| format!("{e:#}"))?)
            .map_err(|e| e.to_string())?;
        let mut captured: Option<image::RgbImage> = None;
        let decode_result =
            ba_edit::codec::decode(&movie_path, video, frames, samples, |index, planes| {
                if index == frame_idx {
                    let image = ba_edit::color::to_rgb(video.size, planes, video.hdr)?;
                    captured = Some(image);
                    anyhow::bail!("__frame_captured__");
                }
                Ok(())
            });
        if captured.is_none() {
            if let Err(e) = decode_result {
                return Err(format!("{e:#}"));
            }
            return Err("frame was not decoded".into());
        }
        let mut frame = image::DynamicImage::ImageRgb8(captured.unwrap());
        let (w, h) = fit_size(
            image::GenericImageView::width(&frame),
            image::GenericImageView::height(&frame),
            max_w,
            max_h,
        );
        if w != image::GenericImageView::width(&frame)
            || h != image::GenericImageView::height(&frame)
        {
            frame = scale_image(frame.into_rgba8(), w, h);
        }
        let alpha = frame.color().has_alpha();
        let pixels = if alpha {
            frame.into_rgba8().into_raw()
        } else {
            frame.into_rgb8().into_raw()
        };
        let data =
            encode_rgb_data(alpha, &pixels, w, h, format, quality).map_err(|e| format!("{e:#}"))?;
        if let Some(path) = obj
            .get("path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            let path = ba_core::engine_abi::platform::expand_home(path);
            if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            std::fs::write(&path, &data).map_err(|e| e.to_string())?;
        }
        let mut out = Vec::with_capacity(9 + data.len());
        out.extend_from_slice(&w.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
        out.push(if format == 2 { 1 } else { 0 });
        out.extend_from_slice(&data);
        Ok(out)
    }

    // ---- background builds (ported from ba-remote-edit/src/build.rs) ----

    struct BuildState {
        state: String,
        progress: f64,
        message: String,
        output: String,
        bytes: u64,
        error: String,
    }

    struct BuildJob {
        state: Mutex<BuildState>,
        cancel: AtomicBool,
    }

    static BUILD_JOBS: LazyLock<Mutex<HashMap<u64, Arc<BuildJob>>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    static NEXT_BUILD_HANDLE: AtomicU64 = AtomicU64::new(1);
    static BUILD_SLOT: AtomicBool = AtomicBool::new(false);

    const BUILD_REVOKED: &str = "build access revoked";

    fn run_master_build(
        dir: String,
        revision: u64,
        cancel: Arc<BuildJob>,
    ) -> Result<(String, u64), String> {
        let project = Project::open(&dir)
            .and_then(|p| p.for_remote())
            .map_err(|_| "cannot inspect project".to_string())?;
        let timeline = project.inspect().map_err(|_| "cannot inspect project")?;
        if timeline.revision != revision {
            return Err("REV_CONFLICT: stale build revision".into());
        }
        if timeline.end() == 0 {
            return Err("empty cut".into());
        }
        let [w, h] = timeline.canvas;
        if w == 0
            || h == 0
            || u64::from(w)
                .checked_mul(u64::from(h))
                .and_then(|p| p.checked_mul(4))
                .is_none()
        {
            return Err("invalid cut".into());
        }
        timeline.samples().map_err(|_| "invalid duration")?;
        for clip in &timeline.clips {
            let take = timeline.selected(&clip.shot).map_err(|_| "invalid take")?;
            if !matches!(
                take.source,
                Source::Reel { .. }
                    | Source::RasterReel { .. }
                    | Source::Image { .. }
                    | Source::Solid { .. }
                    | Source::Card { .. }
            ) {
                return Err("unsupported remote build source".into());
            }
        }
        drop(timeline);
        if cancel.cancel.load(Ordering::SeqCst) {
            return Err(BUILD_REVOKED.into());
        }
        let build = project
            .build_with_progress(Some(revision), |progress| {
                if cancel.cancel.load(Ordering::SeqCst) {
                    anyhow::bail!("{BUILD_REVOKED}");
                }
                if let Ok(mut state) = cancel.state.lock() {
                    let _ = &mut state.message;
                    state.progress = progress as f64;
                }
                Ok(())
            })
            .map_err(|error| {
                let message = error
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| error.downcast_ref::<&str>().copied());
                match message {
                    Some(BUILD_REVOKED) => BUILD_REVOKED.to_string(),
                    Some(s) if s.starts_with("REV_CONFLICT:") => {
                        "REV_CONFLICT: superseded build".to_string()
                    }
                    _ => "master build failed".to_string(),
                }
            })?;
        let movie = build.movies.first().ok_or("missing master")?;
        let hash = blake3::Hash::from_hex(&movie.blake3).map_err(|_| "invalid master hash")?;
        Ok((hash.to_hex().to_string(), movie.bytes))
    }

    fn build_start(rest: &[u8]) -> Result<Vec<u8>, String> {
        let (dir_b, rest) = read_lp(rest)?;
        let (params_b, _) = read_lp(rest)?;
        let dir = as_utf8(dir_b)?.to_string();
        let params = parse_json(params_b)?;
        let revision = params
            .get("revision")
            .and_then(Value::as_u64)
            .ok_or("build_start requires revision")?;
        if BUILD_SLOT
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err("Busy".into());
        }
        let handle = NEXT_BUILD_HANDLE.fetch_add(1, Ordering::SeqCst);
        let job = Arc::new(BuildJob {
            state: Mutex::new(BuildState {
                state: "queued".into(),
                progress: 0.0,
                message: String::new(),
                output: String::new(),
                bytes: 0,
                error: String::new(),
            }),
            cancel: AtomicBool::new(false),
        });
        BUILD_JOBS.lock().unwrap().insert(handle, job.clone());
        let worker_job = job.clone();
        let spawn = std::thread::Builder::new()
            .name("remote-edit-build".into())
            .spawn(move || {
                {
                    let mut state = worker_job.state.lock().unwrap();
                    state.state = "running".into();
                }
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_master_build(dir, revision, worker_job.clone())
                }))
                .unwrap_or_else(|_| Err("build worker failed".to_string()));
                {
                    let mut state = worker_job.state.lock().unwrap();
                    match result {
                        Ok((hash, bytes)) => {
                            state.state = "done".into();
                            state.progress = 1000.0;
                            state.output = hash;
                            state.bytes = bytes;
                            state.error.clear();
                            state.message.clear();
                        }
                        Err(error) => {
                            state.state = if worker_job.cancel.load(Ordering::SeqCst) {
                                "cancelled".into()
                            } else {
                                "failed".into()
                            };
                            state.error = error.clone();
                            state.message = error;
                            state.output.clear();
                            state.bytes = 0;
                        }
                    }
                }
                BUILD_SLOT.store(false, Ordering::SeqCst);
            });
        if spawn.is_err() {
            BUILD_SLOT.store(false, Ordering::SeqCst);
            BUILD_JOBS.lock().unwrap().remove(&handle);
            return Err("cannot start build worker".into());
        }
        Ok(handle.to_le_bytes().to_vec())
    }

    fn build_poll(rest: &[u8]) -> Result<Vec<u8>, String> {
        let (handle, _) = read_u64_le(rest)?;
        let job = BUILD_JOBS
            .lock()
            .unwrap()
            .get(&handle)
            .cloned()
            .ok_or_else(|| format!("unknown build job handle {handle}"))?;
        let state = job.state.lock().unwrap();
        let value = json!({
            "state": state.state,
            "progress": state.progress,
            "message": state.message,
            "output": state.output,
            "bytes": state.bytes,
            "error": state.error,
        });
        drop(state);
        json_bytes(&value)
    }

    fn build_cancel(rest: &[u8]) -> Result<Vec<u8>, String> {
        let (handle, _) = read_u64_le(rest)?;
        if let Some(job) = BUILD_JOBS.lock().unwrap().get(&handle).cloned() {
            job.cancel.store(true, Ordering::SeqCst);
        }
        Ok(Vec::new())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn media_size_accepts_large_frames_and_checks_overflow() {
            assert!(check_media_size(7680, 4320).is_ok());
            assert!(check_media_size(16384, 8192).is_ok());
            assert!(check_media_size(0, 1080).is_err());
            assert!(check_media_size(1080, 0).is_err());
            assert!(check_media_size(u32::MAX, u32::MAX).is_err());
            #[cfg(target_pointer_width = "64")]
            assert!(check_media_size(65_536, 65_536).is_ok());
        }

        #[test]
        fn wav_levels_mix_any_channel_count_and_rate() {
            let mut bytes = std::io::Cursor::new(Vec::new());
            {
                let spec = hound::WavSpec {
                    channels: 3,
                    sample_rate: 3_000,
                    bits_per_sample: 16,
                    sample_format: hound::SampleFormat::Int,
                };
                let mut writer = hound::WavWriter::new(&mut bytes, spec).unwrap();
                for _ in 0..4 {
                    writer.write_sample(0_i16).unwrap();
                    writer.write_sample(16_384_i16).unwrap();
                    writer.write_sample(-32_768_i16).unwrap();
                }
                writer.finalize().unwrap();
            }
            let (rate, levels) = audio_levels(bytes.get_ref()).expect("3-channel wav");
            assert_eq!(rate, 3_000);
            assert_eq!(levels.len(), 4);
            assert!(levels.iter().all(|&level| level == 255));
        }
    }
}

// ---------------------------------------------------------------------------
// 57 RT_NATIVE_FRAME_OP
// ---------------------------------------------------------------------------

fn rt_native_frame_op(payload: &[u8]) -> i32 {
    let sub = match read_u8(payload) {
        Ok(s) => s,
        Err(e) => {
            set_err(e);
            return -1;
        }
    };
    native_frame_ops::run(sub, &payload[1..])
}

mod native_frame_ops {
    use super::*;
    use anyhow::{Context, Result, ensure};
    use ba_core::cycles_live::{LiveConfig, LiveFrame, StudioRenderer};
    use image::{DynamicImage, ImageFormat, Rgba32FImage, RgbaImage};
    use serde::{Deserialize, Serialize};
    use sha2::{Digest, Sha256};
    use std::fs;
    use std::io;
    use std::io::Write as _;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::time::Instant;

    const ALL_BLACK_WARNING: &str = "all_black: rendered frame is completely black (max_luma == 0); check scene lights, world/sky illumination, camera aim/clipping, and occlusion.";

    #[derive(Debug)]
    struct FallbackRequired {
        reason: String,
    }

    impl std::fmt::Display for FallbackRequired {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FallbackRequired: {}", self.reason)
        }
    }

    impl std::error::Error for FallbackRequired {}

    fn fallback(reason: impl Into<String>) -> anyhow::Error {
        FallbackRequired {
            reason: reason.into(),
        }
        .into()
    }

    fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
        let mut file = tempfile::NamedTempFile::new_in(path.parent().context("missing parent")?)?;
        file.write_all(bytes)?;
        file.as_file().sync_all()?;
        file.persist(path)?;
        Ok(())
    }

    fn worker() -> Result<Option<PathBuf>> {
        let exe = format!("ba-cycles-worker{}", std::env::consts::EXE_SUFFIX);
        let path = std::env::var_os("PATH").unwrap_or_default();
        let beside = std::env::current_exe().and_then(fs::canonicalize).ok();
        let installed = std::env::home_dir().map(|p| p.join(".local/share/baku/current"));
        let candidate = [
            std::env::var_os("BA_CYCLES_WORKER").map(PathBuf::from),
            beside.as_ref().map(|p| p.with_file_name(&exe)),
            beside
                .as_ref()
                .and_then(|p| Some(p.parent()?.parent()?.join("lib/cycles").join(&exe))),
            installed.as_ref().map(|p| p.join("bin").join(&exe)),
            installed.as_ref().map(|p| p.join("lib/cycles").join(&exe)),
        ]
        .into_iter()
        .flatten()
        .chain(
            std::env::split_paths(&path)
                .filter(|dir| dir.is_absolute())
                .map(|dir| dir.join(&exe)),
        )
        .find(|p| {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                p.metadata()
                    .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            }
            #[cfg(not(unix))]
            p.is_file()
        })
        .and_then(|p| fs::canonicalize(p).ok());
        if let Some(binary) = &candidate {
            probe_worker_binary(binary)?;
        }
        Ok(candidate)
    }

    fn worker_probe_cache_file() -> PathBuf {
        std::env::var_os("BAKU_RUNTIME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(ba_core::engine_abi::platform::runtime_dir)
            .join("cycles-worker-probe.json")
    }

    fn worker_stamp(binary: &Path) -> Option<(u64, String)> {
        let meta = match fs::metadata(binary) {
            Ok(meta) => meta,
            Err(error) => {
                eprintln!(
                    "ba: warning: could not read metadata for {}: {error}",
                    binary.display()
                );
                return None;
            }
        };
        let time = match meta.modified() {
            Ok(time) => time,
            Err(error) => {
                eprintln!(
                    "ba: warning: could not read modification time for {}: {error}",
                    binary.display()
                );
                return None;
            }
        };
        let mtime = match time.duration_since(std::time::UNIX_EPOCH) {
            Ok(duration) => duration.as_nanos().to_string(),
            Err(error) => {
                eprintln!(
                    "ba: warning: worker {} timestamp precedes the Unix epoch: {error}",
                    binary.display()
                );
                return None;
            }
        };
        Some((meta.len(), mtime))
    }

    fn read_worker_cache(binary: &Path) -> Option<Value> {
        let (size, mtime) = worker_stamp(binary)?;
        let cache_file = worker_probe_cache_file();
        let raw = match fs::read(&cache_file) {
            Ok(raw) => raw,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
            Err(error) => {
                eprintln!(
                    "ba: warning: could not read {}: {error}",
                    cache_file.display()
                );
                return None;
            }
        };
        let cached: Value = match serde_json::from_slice(&raw) {
            Ok(cached) => cached,
            Err(error) => {
                eprintln!(
                    "ba: warning: ignoring invalid {}: {error}",
                    cache_file.display()
                );
                return None;
            }
        };
        let path_str = binary.to_string_lossy();
        (cached["path"].as_str() == Some(path_str.as_ref())
            && cached["size"].as_u64() == Some(size)
            && cached["mtime_ns"].as_str() == Some(mtime.as_str()))
        .then_some(cached)
    }

    fn cached_worker_devices(binary: &Path) -> Option<Vec<String>> {
        let cached = read_worker_cache(binary)?;
        let entries = cached.get("devices")?.as_array()?;
        let mut devices = Vec::with_capacity(entries.len());
        for entry in entries {
            let device = entry.as_str()?;
            devices.push(device.to_ascii_uppercase());
        }
        (!devices.is_empty()).then_some(devices)
    }

    fn detect_worker_devices(binary: &Path) -> Vec<String> {
        let output = match Command::new(binary).arg("--list-devices").output() {
            Ok(output) => output,
            Err(error) => {
                eprintln!(
                    "ba: warning: could not run {} --list-devices: {error}; assuming CPU",
                    binary.display()
                );
                return vec!["CPU".to_owned()];
            }
        };
        if !output.status.success() {
            return vec!["CPU".to_owned()];
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let devices: Vec<String> = match stdout
            .lines()
            .find_map(|line| line.trim().strip_prefix("devices="))
        {
            Some(list) => list
                .split(',')
                .map(str::trim)
                .filter(|device| !device.is_empty())
                .map(str::to_ascii_uppercase)
                .collect(),
            None => Vec::new(),
        };
        if devices.is_empty() {
            vec!["CPU".to_owned()]
        } else {
            devices
        }
    }

    fn worker_devices(binary: &Path) -> Vec<String> {
        if let Some(devices) = cached_worker_devices(binary) {
            return devices;
        }
        if let Err(error) = probe_worker_binary(binary) {
            eprintln!(
                "ba: warning: could not probe {} for Cycles devices: {error:#}; using CPU",
                binary.display()
            );
        }
        cached_worker_devices(binary).unwrap_or_else(|| detect_worker_devices(binary))
    }

    fn resolve_cycles_device(binary: &Path, requested: Option<&str>) -> String {
        let requested = requested
            .map(str::trim)
            .unwrap_or("AUTO")
            .to_ascii_uppercase();
        match requested.as_str() {
            "CPU" => return "CPU".to_owned(),
            "METAL" | "OPTIX" | "CUDA" | "HIP" | "ONEAPI" => return requested,
            "AUTO" | "GPU" | "" => {}
            _ => return requested,
        }
        if std::env::var("BAKU_GPU").as_deref() == Ok("0") {
            return "CPU".to_owned();
        }
        let available = worker_devices(binary);
        let priority: &[&str] = if cfg!(target_os = "macos") {
            &["METAL"]
        } else {
            &["OPTIX", "CUDA", "HIP", "ONEAPI"]
        };
        for backend in priority {
            if available
                .iter()
                .any(|device| device.eq_ignore_ascii_case(backend))
            {
                return (*backend).to_owned();
            }
        }
        "CPU".to_owned()
    }

    fn probe_worker_binary(binary: &Path) -> Result<()> {
        let cache_file = worker_probe_cache_file();
        let path_str = binary.to_string_lossy();
        if let Some(cached) = read_worker_cache(binary)
            && cached
                .get("devices")
                .and_then(Value::as_array)
                .is_some_and(|devices| !devices.is_empty())
        {
            if cached["ok"] == true {
                return Ok(());
            }
            if let Some(err) = cached["error"].as_str() {
                anyhow::bail!("{err}");
            }
        }
        let probe = Command::new(binary)
            .args(["--version", "--features"])
            .output()
            .with_context(|| format!("probing {}", binary.display()));
        let (verdict, devices): (Result<(), String>, Vec<String>) = match probe {
            Ok(out) => {
                let stdout = String::from_utf8_lossy(&out.stdout);
                let features = stdout
                    .lines()
                    .find_map(|line| line.strip_prefix("features="))
                    .unwrap_or_default();
                if out.status.success()
                    && ["aovs", "bake", "serve"]
                        .iter()
                        .all(|key| features.split(',').any(|v| v == *key))
                {
                    (Ok(()), detect_worker_devices(binary))
                } else {
                    (
                        Err(format!(
                            "incompatible ba-cycles-worker at {}: expected --version --features with aovs,bake,serve; update the worker or set BA_CYCLES_WORKER",
                            binary.display()
                        )),
                        vec!["CPU".to_owned()],
                    )
                }
            }
            Err(e) => (Err(format!("{e:#}")), vec!["CPU".to_owned()]),
        };
        if let Some((size, mtime)) = worker_stamp(binary)
            && cache_file.parent().is_some_and(Path::is_dir)
        {
            let record = match &verdict {
                Ok(()) => {
                    json!({"path": path_str, "size": size, "mtime_ns": mtime, "ok": true, "devices": &devices})
                }
                Err(err) => {
                    json!({"path": path_str, "size": size, "mtime_ns": mtime, "ok": false, "error": err, "devices": &devices})
                }
            };
            match serde_json::to_vec(&record)
                .map_err(anyhow::Error::from)
                .and_then(|bytes| write_atomic(&cache_file, &bytes))
            {
                Ok(()) => {}
                Err(error) => eprintln!(
                    "ba: warning: could not write {}: {error:#}",
                    cache_file.display()
                ),
            }
        }
        verdict.map_err(anyhow::Error::msg)
    }

    fn bundled_dirs_from_exe() -> Vec<PathBuf> {
        let Ok(exe) = std::env::current_exe() else {
            return Vec::new();
        };
        let exe = fs::canonicalize(&exe).unwrap_or(exe);
        let mut dirs = Vec::new();
        if let Some(exe_dir) = exe.parent() {
            if let Some(prefix) = exe_dir.parent() {
                dirs.push(prefix.join("lib").join("cycles"));
            }
            dirs.push(exe_dir.to_path_buf());
        }
        dirs
    }

    fn round2(v: f64) -> f64 {
        (v * 100.0).round() / 100.0 + 0.0
    }

    fn frame_timing(calls: &[Vec<f64>]) -> (Value, Value, Value) {
        let Some(&first) = calls.iter().find(|c| !c.is_empty()).and_then(|c| c.first()) else {
            return (Value::Null, Value::Null, Value::Null);
        };
        let steady: Vec<f64> = calls
            .iter()
            .flat_map(|c| c.iter().skip(1).copied())
            .collect();
        let steady_ms =
            (!steady.is_empty()).then(|| steady.iter().sum::<f64>() / steady.len() as f64);
        (
            json!(round2(first)),
            steady_ms.map_or(Value::Null, |v| json!(round2(v))),
            steady_ms.map_or(Value::Null, |s| json!(round2((first - s).max(0.0)))),
        )
    }

    fn resolve_still_path(raw: Option<&str>, frame: i32, exr: bool) -> Result<PathBuf> {
        let ext = if exr { "exr" } else { "png" };
        match raw {
            None | Some("") => Ok(tempfile::Builder::new()
                .suffix(&format!(".{ext}"))
                .tempfile()?
                .into_temp_path()
                .keep()?),
            Some(raw) => {
                let path = PathBuf::from(raw);
                if raw.ends_with('/') || raw.ends_with('\\') || path.is_dir() {
                    Ok(path.join(format!("frame_{frame:04}.{ext}")))
                } else if path.extension().is_none() {
                    Ok(path.with_extension(ext))
                } else {
                    Ok(path)
                }
            }
        }
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct CameraMeta {
        pub name: String,
        pub source: String,
        pub auto_selected: bool,
        #[serde(default)]
        pub scene_path: Option<String>,
    }

    #[derive(Default)]
    struct RendererState {
        studio: StudioRenderer,
        rendered: bool,
    }

    static RENDERERS: LazyLock<Mutex<HashMap<u64, Arc<Mutex<RendererState>>>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    static NEXT_RENDERER: AtomicU64 = AtomicU64::new(1);

    fn publish(path: &Path, frame: LiveFrame, exr: bool) -> Result<(u64, Option<String>)> {
        let parent = path.parent().context("missing output directory")?;
        fs::create_dir_all(parent)?;
        let file = tempfile::NamedTempFile::new_in(parent)?;
        let (w, h) = (frame.width, frame.height);
        let (pixels, format) = if exr {
            let linear = frame.linear.into_flattened();
            ensure!(linear.iter().all(|x| x.is_finite()), "nonfinite EXR pixels");
            (
                DynamicImage::ImageRgba32F(
                    Rgba32FImage::from_raw(w, h, linear).context("short linear frame")?,
                ),
                ImageFormat::OpenExr,
            )
        } else {
            (
                DynamicImage::ImageRgba8(
                    RgbaImage::from_raw(w, h, frame.rgba8).context("short display frame")?,
                ),
                ImageFormat::Png,
            )
        };
        pixels.save_with_format(file.path(), format)?;
        let verified =
            image::ImageReader::with_format(io::BufReader::new(file.reopen()?), format).decode()?;
        ensure!(
            verified.as_bytes() == pixels.as_bytes(),
            "frame verification failed"
        );
        let sha256 = if exr {
            let mut hasher = Sha256::new();
            io::copy(&mut file.reopen()?, &mut hasher)?;
            Some(format!("{:x}", hasher.finalize()))
        } else {
            None
        };
        let len = file.as_file().metadata()?.len();
        file.persist(path)?;
        Ok((len, sha256))
    }

    fn renderer_run(
        renderer: &mut RendererState,
        binary: &Path,
        blend: &Path,
        cmd: &str,
        p: &Value,
        camera: Option<&CameraMeta>,
    ) -> Result<Value> {
        let sequence = cmd == "render.sequence";
        for (key, v) in p.as_object().context("expected render parameters")? {
            let supported = match key.as_str() {
                "width" | "height" | "percentage" | "samples" | "auto_bake" => true,
                "device" => v.as_str().is_some_and(|device| {
                    matches!(
                        device.trim().to_ascii_uppercase().as_str(),
                        "AUTO" | "GPU" | "CPU" | "METAL" | "OPTIX" | "CUDA" | "HIP" | "ONEAPI"
                    )
                }),
                "frame" | "path" => !sequence,
                "attach" => !sequence && matches!(v.as_str(), Some("full" | "small" | "none")),
                "out_dir" | "frame_start" | "frame_end" | "frame_step" | "detail" => sequence,
                "camera" => {
                    !sequence
                        && v.as_str()
                            .is_some_and(|c| c == camera.map_or("Camera", |m| m.name.as_str()))
                }
                "file_format" => !sequence && (v == "OPEN_EXR" || v == "PNG"),
                "engine" => v == "CYCLES",
                "preset" => !sequence && v == "scene",
                "background" | "bloom" | "strict_warnings" => v == false,
                "film_transparent" => !sequence && v == false,
                "denoise" => v.is_boolean(),
                _ => false,
            };
            if !supported {
                return Err(fallback(format!("unsupported {cmd} option {key}={v}")));
            }
        }
        let start = Instant::now();
        let number = |k: &str, default: i64| p[k].as_i64().unwrap_or(default);
        let raw_w = u32::try_from(number("width", 1920))?;
        let raw_h = u32::try_from(number("height", 1080))?;
        let pct = u32::try_from(number("percentage", 100))?;
        ensure!(
            raw_w > 0 && raw_h > 0 && pct > 0,
            "invalid render dimensions"
        );
        let scale = |n: u32| u32::try_from((u64::from(n) * u64::from(pct) / 100).max(1));
        let (w, h) = (scale(raw_w)?, scale(raw_h)?);
        if w > 65_536 || h > 65_536 {
            return Err(fallback(
                "requested dimensions exceed the live worker limits",
            ));
        }
        let samples = u32::try_from(number("samples", 16))?;
        ensure!(samples > 0, "invalid sample count");
        let chunk_size = 10usize;
        let device = resolve_cycles_device(binary, p["device"].as_str());
        let denoise = p["denoise"].as_bool().unwrap_or(false);
        let config = LiveConfig::new(binary.to_owned(), w, h, vec![samples])
            .with_device(device.clone())
            .with_denoise(denoise);
        let first = i32::try_from(number(if sequence { "frame_start" } else { "frame" }, 1))?;
        let last = i32::try_from(number(
            "frame_end",
            if sequence { 250 } else { i64::from(first) },
        ))?;
        let step = usize::try_from(number("frame_step", 1))?;
        ensure!(step > 0 && first <= last, "invalid frame range");
        let exr = !sequence
            && (p["file_format"] == "OPEN_EXR"
                || (p["file_format"].is_null()
                    && p["path"]
                        .as_str()
                        .is_some_and(|s| s.to_ascii_lowercase().ends_with(".exr"))));
        if sequence {
            ensure!(
                p["out_dir"].as_str().is_some_and(|s| !s.is_empty()),
                "'out_dir' is required for render.sequence"
            );
        }
        let dir = Path::new(p["out_dir"].as_str().unwrap_or("."));
        renderer.studio.load_at(blend, Some(first), config)?;
        let mut frames = Vec::new();
        let mut blank_frames = Vec::new();
        let mut all_black_count = 0usize;
        let mut timings = Vec::new();
        let mut mark = start;
        for frame in (first..=last).step_by(step) {
            let path = if sequence {
                dir.join(format!("frame_{frame:04}.png"))
            } else {
                let path = resolve_still_path(p["path"].as_str(), frame, exr)?;
                ensure!(
                    !exr || !path.as_os_str().as_encoded_bytes().contains(&b'#'),
                    "JPEG and EXR still paths cannot contain '#'."
                );
                path
            };
            let image = renderer.studio.next_frame_at(Some(frame), frame != first)?;
            ensure!(
                (image.width, image.height, image.samples_done) == (w, h, samples),
                "incorrect frame dimensions or sample count"
            );
            let stats = ba_imaging::compute_image_stats_from_pixels(
                w,
                h,
                &image.rgba8,
                ba_imaging::PngChannels::Rgba,
            )
            .map_err(anyhow::Error::msg)?;
            let render_ms = round2(image.elapsed_ms);
            let (bytes, sha256) = publish(&path, image, exr)?;
            let now = Instant::now();
            let interval_ms = now.saturating_duration_since(mark).as_secs_f64() * 1000.0;
            mark = now;
            if !sequence {
                let first_render_in_session = !std::mem::replace(&mut renderer.rendered, true);
                let (cam_name, cam_source, auto_cam) = if let Some(c) = p["camera"].as_str() {
                    (c, "override", false)
                } else if let Some(meta) = camera {
                    (meta.name.as_str(), meta.source.as_str(), meta.auto_selected)
                } else {
                    ("Camera", "scene", false)
                };
                if !exr
                    && let Some(snapshot) = renderer.studio.snapshot()
                    && let Some(panel) = ba_core::cam_sidecar::panel_from_snapshot(
                        &snapshot,
                        Some(cam_name),
                        [0, 0, w, h],
                    )
                {
                    let sidecar = ba_core::cam_sidecar::CamSidecar {
                        version: ba_core::cam_sidecar::CAM_SIDECAR_VERSION,
                        width: w,
                        height: h,
                        scene_path: camera.and_then(|m| m.scene_path.clone()),
                        frame,
                        panels: vec![panel],
                    };
                    ba_core::cam_sidecar::write_cam_sidecar(&path, &sidecar);
                }
                let mut warnings = renderer_warnings(renderer);
                if stats.width > 0 && stats.height > 0 && stats.max_luma == 0.0 {
                    warnings.push(ALL_BLACK_WARNING.to_owned());
                }
                let mut result = json!({
                    "path": path,
                    "frame": frame,
                    "width": w,
                    "height": h,
                    "bytes": bytes,
                    "render_ms": render_ms,
                    "first_render_in_session": first_render_in_session,
                    "elapsed_ms": round2(start.elapsed().as_secs_f64() * 1000.0),
                    "file_format": if exr { "OPEN_EXR" } else { "PNG" },
                    "preset": "scene",
                    "engine": "CYCLES",
                    "device": device,
                    "samples": samples,
                    "camera": cam_name,
                    "camera_source": cam_source,
                    "stats": serde_json::to_value(&stats)?,
                    "warnings": warnings,
                });
                if auto_cam {
                    result["auto_camera"] = json!(cam_name);
                }
                if let Some(sha256) = sha256 {
                    let bounds = [0, 0, i64::from(w) - 1, i64::from(h) - 1];
                    result["canvas"] = json!([w, h]);
                    result["border"] = json!([0.0, 0.0, 1.0, 1.0]);
                    result["render_window"] = json!([0, 0, w, h]);
                    result["dataWindow"] = json!(bounds);
                    result["displayWindow"] = json!(bounds);
                    result["sha256"] = json!(sha256);
                }
                return Ok(result);
            }
            if stats.is_blank {
                blank_frames.push(frame);
            }
            if stats.width > 0 && stats.height > 0 && stats.max_luma == 0.0 {
                all_black_count += 1;
            }
            timings.push((frame, interval_ms));
            frames.push(json!({
                "frame": frame,
                "path": path,
                "mean_luma": stats.mean_luma,
                "clipped_pct": stats.clipped_pct,
                "is_blank": stats.is_blank,
            }));
        }
        let mut chunks = Vec::new();
        let mut chunk_intervals = Vec::new();
        for slice in timings.chunks(chunk_size) {
            let intervals: Vec<f64> = slice.iter().map(|(_, ms)| *ms).collect();
            chunks.push(json!({
                "frame_start": slice[0].0,
                "frame_end": slice[slice.len() - 1].0,
                "frame_count": slice.len(),
                "elapsed_ms": round2(intervals.iter().sum()),
                "first_frame_ms": intervals.first().map(|v| round2(*v)),
            }));
            chunk_intervals.push(intervals);
        }
        let (first_frame_ms, steady_frame_ms, warmup_ms) = frame_timing(&chunk_intervals);
        let first_render_in_session = !std::mem::replace(&mut renderer.rendered, true);
        let mut warnings = renderer_warnings(renderer);
        if !blank_frames.is_empty() && all_black_count > 0 {
            warnings.push(format!(
                "all_black: {all_black_count} rendered frame(s) are completely black (max_luma == 0); check scene lights, world/sky illumination, camera aim/clipping, and occlusion."
            ));
        }
        let mut result = json!({
            "out_dir": dir,
            "frames_rendered": frames.len(),
            "frame_count": frames.len(),
            "chunk_size": chunk_size,
            "engine": "CYCLES",
            "samples": samples,
            "resolution": [raw_w, raw_h, pct],
            "device": device,
            "first_frame_ms": first_frame_ms,
            "steady_frame_ms": steady_frame_ms,
            "warmup_ms": warmup_ms,
            "first_render_in_session": first_render_in_session,
            "elapsed_ms": round2(start.elapsed().as_secs_f64() * 1000.0),
            "frame_reuse": {"enabled": false, "reason": "frame_store_disabled"},
        });
        if p["detail"] == true {
            result["frames"] = json!(frames);
            result["chunks"] = json!(chunks);
            result["video_path"] = Value::Null;
            result["warnings"] = json!(warnings);
        } else {
            if !blank_frames.is_empty() {
                result["blank_frames"] = json!(blank_frames);
            }
            if !warnings.is_empty() {
                result["warnings"] = json!(warnings);
            }
            let mut detail_params = p.clone();
            detail_params["detail"] = json!(true);
            result["more"] = json!({
                "omitted": "the per-frame rows (frame, path, luminance) and the per-chunk timings",
                "command": "render.sequence",
                "params": detail_params,
            });
        }
        Ok(result)
    }

    fn renderer_warnings(renderer: &RendererState) -> Vec<String> {
        renderer.studio.warnings().to_vec()
    }

    pub(super) fn run(sub: u8, rest: &[u8]) -> i32 {
        match sub {
            1 => {
                let handle = NEXT_RENDERER.fetch_add(1, Ordering::SeqCst);
                RENDERERS
                    .lock()
                    .unwrap()
                    .insert(handle, Arc::new(Mutex::new(RendererState::default())));
                set_out(handle.to_le_bytes());
                0
            }
            2 => {
                let (handle, rest) = match read_u64_le(rest) {
                    Ok(v) => v,
                    Err(e) => {
                        set_err(e);
                        return -1;
                    }
                };
                let (req_b, _) = match read_lp(rest) {
                    Ok(v) => v,
                    Err(e) => {
                        set_err(e);
                        return -1;
                    }
                };
                let req = match parse_json(req_b) {
                    Ok(v) => v,
                    Err(e) => {
                        set_out_vec(json!({"fallback": false, "message": format!("invalid renderer request: {e}")}).to_string().into_bytes());
                        return 1;
                    }
                };
                let obj = match req.as_object() {
                    Some(o) => o,
                    None => {
                        set_out_vec(json!({"fallback": false, "message": "renderer request must be a JSON object"}).to_string().into_bytes());
                        return 1;
                    }
                };
                let blend = match obj.get("blend").and_then(Value::as_str) {
                    Some(s) => PathBuf::from(s),
                    None => {
                        set_out_vec(json!({"fallback": false, "message": "renderer request requires 'blend'"}).to_string().into_bytes());
                        return 1;
                    }
                };
                let cmd = obj
                    .get("cmd")
                    .and_then(Value::as_str)
                    .unwrap_or("render.frame");
                let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));
                let camera: Option<CameraMeta> = match obj.get("camera").filter(|v| !v.is_null()) {
                    None => None,
                    Some(v) => match serde_json::from_value(v.clone()) {
                        Ok(c) => Some(c),
                        Err(e) => {
                            set_out_vec(json!({"fallback": false, "message": format!("invalid camera metadata: {e}")}).to_string().into_bytes());
                            return 1;
                        }
                    },
                };
                let renderer = RENDERERS.lock().unwrap().get(&handle).cloned();
                let Some(renderer) = renderer else {
                    set_out_vec(json!({"fallback": false, "message": format!("unknown renderer handle {handle}")}).to_string().into_bytes());
                    return 1;
                };
                let binary = match obj
                    .get("binary")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    Some(s) => PathBuf::from(s),
                    None => {
                        match worker() {
                            Ok(Some(path)) => path,
                            Ok(None) => {
                                set_out_vec(json!({"fallback": true, "message": "Cycles worker unavailable"}).to_string().into_bytes());
                                return 1;
                            }
                            Err(e) => {
                                set_out_vec(
                                    json!({"fallback": true, "message": format!("{e:#}")})
                                        .to_string()
                                        .into_bytes(),
                                );
                                return 1;
                            }
                        }
                    }
                };
                let mut guard = renderer.lock().unwrap();
                match renderer_run(&mut guard, &binary, &blend, cmd, &params, camera.as_ref()) {
                    Ok(value) => {
                        drop(guard);
                        match json_bytes(&value) {
                            Ok(bytes) => {
                                set_out_vec(bytes);
                                0
                            }
                            Err(e) => {
                                set_err(e);
                                -1
                            }
                        }
                    }
                    Err(e) => {
                        drop(guard);
                        let (fb, msg) = match e.downcast_ref::<FallbackRequired>() {
                            Some(f) => (true, f.reason.clone()),
                            None => (false, format!("{e:#}")),
                        };
                        set_out_vec(
                            json!({"fallback": fb, "message": msg})
                                .to_string()
                                .into_bytes(),
                        );
                        1
                    }
                }
            }
            3 => {
                let (handle, _) = match read_u64_le(rest) {
                    Ok(v) => v,
                    Err(e) => {
                        set_err(e);
                        return -1;
                    }
                };
                RENDERERS.lock().unwrap().remove(&handle);
                0
            }
            4 => {
                let (worker_path, ocio_path) = match worker() {
                    Ok(Some(path)) => {
                        let ocio = ba_core::cycles_live::resolve_ocio_config(
                            &path,
                            &bundled_dirs_from_exe(),
                        );
                        (
                            Some(path.to_string_lossy().into_owned()),
                            ocio.map(|p| p.to_string_lossy().into_owned()),
                        )
                    }
                    _ => (None, None),
                };
                let value = json!({"worker": worker_path, "ocio": ocio_path});
                match json_bytes(&value) {
                    Ok(bytes) => {
                        set_out_vec(bytes);
                        0
                    }
                    Err(e) => {
                        set_err(e);
                        -1
                    }
                }
            }
            5 => {
                let (params_b, _) = match read_lp(rest) {
                    Ok(v) => v,
                    Err(e) => {
                        set_err(e);
                        return -1;
                    }
                };
                let params: Value = match parse_json(params_b) {
                    Ok(v) => v,
                    Err(e) => {
                        let err = ba_core::engine_abi::CommandError::new(
                            ba_core::engine_abi::ErrorCode::ValidationError,
                            format!("invalid JSON: {e}"),
                        );
                        set_out_vec(command_error_json(&err));
                        return 1;
                    }
                };
                match ba_core::lasso::run_standalone_lasso(&params, None) {
                    Ok(value) => match json_bytes(&value) {
                        Ok(bytes) => {
                            set_out_vec(bytes);
                            0
                        }
                        Err(e) => {
                            set_err(e);
                            -1
                        }
                    },
                    Err(err) => {
                        set_out_vec(command_error_json(&err));
                        1
                    }
                }
            }
            other => {
                set_err(format!("unknown RT_NATIVE_FRAME_OP subopcode {other}"));
                -1
            }
        }
    }
}
