//! T13 (import_export): black-box round-trip, oracle and failure tests for
//! asset.export / asset.import / export.glb / session save-open / Blood asset SDK.
//!
//! Properties covered: P-BB-13-1 through P-BB-13-11.
#![cfg(unix)]

use ba_tear_bb::oracles::{TriMesh, read_blend, read_fbx, read_glb, read_obj, read_stl};
use ba_tear_bb::{CmdOut, Sandbox, bb_property};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::Path;
use tear_pbt::prelude::*;

const BOX_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let sx = baku.arg_f32("sx", 2.0)
    let sy = baku.arg_f32("sy", 2.0)
    let sz = baku.arg_f32("sz", 2.0)
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let m = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35))?
    let _ = s.box("Box", sx, sy, sz)?.at(x, y, z)?.mat(m)?
    s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5) })?
}
"#;

const ANIM_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35))?
    let _ = s.box("Box", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?.key_loc(0u32, 0.0, 0.0, 0.0)?.key_loc(4u32, 2.0, 0.0, 0.0)?.mat(m)?
}
"#;

const EXPORT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let sx = baku.arg_f32("sx", 2.0)
    let sy = baku.arg_f32("sy", 2.0)
    let sz = baku.arg_f32("sz", 2.0)
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let out = baku.arg_str("out", "out.glb")
    let m = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35))?
    let _ = s.box("Box", sx, sy, sz)?.at(x, y, z)?.mat(m)?
    s.export_asset(0u32, out)?
}
"#;

const IMPORT_GLB_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let path = baku.arg_str("path", "in.glb")
    let _ = s.import_glb(path)?
}
"#;

const HIERARCHY_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let parent = s.box("Parent", 1.0, 1.0, 1.0)?
    let _ = s.box("Child", 0.5, 0.5, 0.5)?.at(1.0, 0.0, 0.0)?.on(parent)?
}
"#;

fn cli_ok(sb: &Sandbox, session: &str, cmd: &str, params: &Value) -> Result<Value, String> {
    let out = sb
        .ba_json(session, cmd, params)
        .map_err(|e| format!("spawn `{cmd}`: {e:#}"))?;
    if out.signal().is_some() || out.stderr.contains("panicked at ") {
        return Err(format!("`{cmd}` crashed: {}", out.summary()));
    }
    if !out.success() {
        return Err(format!(
            "`{cmd}` failed (exit={:?}): {}",
            out.code,
            out.stderr.trim()
        ));
    }
    out.result()
        .map_err(|e| format!("`{cmd}` returned invalid JSON: {e}"))
}

fn err_envelope(out: &CmdOut, cmd: &str) -> Result<(String, Value), String> {
    if out.success() {
        return Err(format!(
            "`{cmd}` unexpectedly succeeded: {}",
            out.stdout.trim()
        ));
    }
    if out.signal().is_some()
        || out.stderr.contains("panicked at ")
        || out.stderr.contains("RUST_BACKTRACE")
    {
        return Err(format!("`{cmd}` crashed: {}", out.summary()));
    }
    let env = out
        .err_json()
        .map_err(|e| format!("`{cmd}` stderr is not a JSON error envelope: {e}"))?;
    if env.get("ok").and_then(Value::as_bool) != Some(false) {
        return Err(format!("`{cmd}` error envelope missing ok=false: {env}"));
    }
    let code = env
        .pointer("/error/code")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let msg = env
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    if code.is_empty() || msg.trim().is_empty() {
        return Err(format!("`{cmd}` error envelope incomplete: {env}"));
    }
    Ok((code, env))
}

fn cli_error(
    sb: &Sandbox,
    session: &str,
    cmd: &str,
    params: &Value,
) -> Result<(String, Value), String> {
    let out = sb
        .ba_json(session, cmd, params)
        .map_err(|e| format!("spawn `{cmd}`: {e:#}"))?;
    err_envelope(&out, cmd)
}

fn run_blood_ok(
    sb: &Sandbox,
    session: &str,
    script: &str,
    extra: &[&str],
    args: &[(&str, &str)],
) -> Result<Value, String> {
    let mut flags = extra.to_vec();
    flags.push("--no-qa");
    let out = sb
        .run_blood_args(session, script, &flags, args)
        .map_err(|e| format!("spawn ba run: {e:#}"))?;
    if out.signal().is_some() || out.stderr.contains("panicked at ") {
        return Err(format!("ba run crashed: {}", out.summary()));
    }
    if !out.success() {
        return Err(format!(
            "ba run failed (exit={:?}): {}",
            out.code,
            out.stderr.trim()
        ));
    }
    out.result()
        .map_err(|e| format!("ba run returned invalid JSON: {e}"))
}

fn jvec3(v: &Value) -> Result<[f64; 3], String> {
    let arr = v
        .as_array()
        .ok_or_else(|| format!("expected 3-number array, got {v}"))?;
    if arr.len() != 3 {
        return Err(format!("expected 3 numbers, got {v}"));
    }
    let mut out = [0.0; 3];
    for (slot, item) in out.iter_mut().zip(arr) {
        *slot = item
            .as_f64()
            .ok_or_else(|| format!("expected a number, got {item}"))?;
    }
    Ok(out)
}

fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= tol
}

fn approx_vec3(got: [f64; 3], want: [f64; 3], tol: f64) -> bool {
    got.iter().zip(want).all(|(g, w)| approx_eq(*g, w, tol))
}

fn assert_mesh_matches(
    mesh: &Value,
    center: [f64; 3],
    size: [f64; 3],
    tol: f64,
) -> Result<(), String> {
    if mesh["triangles"].as_u64() != Some(12) {
        return Err(format!("expected 12 triangles, got {}", mesh["triangles"]));
    }
    let want_vol = size[0] * size[1] * size[2];
    let vol = mesh["signed_volume"]
        .as_f64()
        .ok_or_else(|| format!("missing signed_volume in {mesh}"))?;
    if !approx_eq(vol, want_vol, tol * want_vol.max(1.0)) {
        return Err(format!("signed volume {vol} != {want_vol}"));
    }
    let bbox = &mesh["bbox"];
    let mn = jvec3(&bbox["min"])?;
    let mx = jvec3(&bbox["max"])?;
    let want_mn = [
        center[0] - size[0] / 2.0,
        center[1] - size[1] / 2.0,
        center[2] - size[2] / 2.0,
    ];
    let want_mx = [
        center[0] + size[0] / 2.0,
        center[1] + size[1] / 2.0,
        center[2] + size[2] / 2.0,
    ];
    if !approx_vec3(mn, want_mn, tol) || !approx_vec3(mx, want_mx, tol) {
        return Err(format!("bbox {mn:?}..{mx:?} != {want_mn:?}..{want_mx:?}"));
    }
    Ok(())
}

fn assert_mesh_matches_8(mesh: &Value, center: [f64; 3], size: f64) -> Result<(), String> {
    if mesh["triangles"].as_u64() != Some(12) {
        return Err(format!("expected 12 triangles, got {}", mesh["triangles"]));
    }
    let want_vol = size * size * size;
    let vol = mesh["signed_volume"]
        .as_f64()
        .ok_or_else(|| format!("missing signed_volume in {mesh}"))?;
    if !approx_eq(vol, want_vol, 1e-3) {
        return Err(format!("signed volume {vol} != {want_vol}"));
    }
    let bbox = &mesh["bbox"];
    let mn = jvec3(&bbox["min"])?;
    let mx = jvec3(&bbox["max"])?;
    let want_mn = [
        center[0] - size / 2.0,
        center[1] - size / 2.0,
        center[2] - size / 2.0,
    ];
    let want_mx = [
        center[0] + size / 2.0,
        center[1] + size / 2.0,
        center[2] + size / 2.0,
    ];
    if !approx_vec3(mn, want_mn, 1e-3) || !approx_vec3(mx, want_mx, 1e-3) {
        return Err(format!("bbox {mn:?}..{mx:?} != {want_mn:?}..{want_mx:?}"));
    }
    Ok(())
}

fn check_trimesh(mesh: &TriMesh, center: [f64; 3], size: [f64; 3], tol: f64) -> Result<(), String> {
    if mesh.indices.len() != 12 {
        return Err(format!("expected 12 triangles, got {}", mesh.indices.len()));
    }
    if !mesh.all_finite() {
        return Err("non-finite geometry".into());
    }
    let (mn, mx) = mesh.bounds().ok_or_else(|| "empty mesh".to_owned())?;
    let want_mn = [
        center[0] - size[0] / 2.0,
        center[1] - size[1] / 2.0,
        center[2] - size[2] / 2.0,
    ];
    let want_mx = [
        center[0] + size[0] / 2.0,
        center[1] + size[1] / 2.0,
        center[2] + size[2] / 2.0,
    ];
    if !approx_vec3(mn, want_mn, tol) || !approx_vec3(mx, want_mx, tol) {
        return Err(format!("bbox {mn:?}..{mx:?} != {want_mn:?}..{want_mx:?}"));
    }
    let want_vol = size[0] * size[1] * size[2];
    let vol = mesh.signed_volume();
    if !approx_eq(vol, want_vol, tol * want_vol.max(1.0)) {
        return Err(format!("signed volume {vol} != {want_vol}"));
    }
    Ok(())
}

fn scene_materials_has(sb: &Sandbox, session: &str, name: &str) -> Result<bool, String> {
    let scene = cli_ok(sb, session, "scene.inspect", &json!({ "detail": true }))?;
    Ok(scene["materials"].as_array().is_some_and(|list| {
        list.iter().any(|m| {
            m.as_str() == Some(name) || m.get("name").and_then(Value::as_str) == Some(name)
        })
    }))
}

fn has_string(list: &Value, wanted: &str) -> bool {
    list.as_array()
        .is_some_and(|items| items.iter().any(|item| item.as_str() == Some(wanted)))
}

fn list_dir(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

fn hidden_temp(dir: &Path) -> Vec<String> {
    list_dir(dir)
        .into_iter()
        .filter(|name| name.starts_with(".ba-"))
        .collect()
}

fn le_bytes<const N: usize>(chunk: &[u8]) -> Result<[u8; N], String> {
    chunk
        .try_into()
        .map_err(|_| format!("expected {N} bytes, got {}", chunk.len()))
}

fn ply_type_size(ty: &str) -> Result<usize, String> {
    match ty {
        "char" | "int8" | "uchar" | "uint8" => Ok(1),
        "short" | "int16" | "ushort" | "uint16" => Ok(2),
        "int" | "int32" | "uint" | "uint32" | "float" | "float32" => Ok(4),
        "double" | "float64" => Ok(8),
        other => Err(format!("PLY: unsupported property type {other}")),
    }
}

fn ply_scalar(bytes: &[u8], pos: &mut usize, ty: &str) -> Result<f64, String> {
    let size = ply_type_size(ty)?;
    let end = (*pos)
        .checked_add(size)
        .ok_or_else(|| "PLY: body offset overflow".to_owned())?;
    if end > bytes.len() {
        return Err("PLY: truncated binary body".into());
    }
    let chunk = &bytes[*pos..end];
    *pos = end;
    let value = match ty {
        "char" | "int8" => f64::from(i8::from_le_bytes(le_bytes::<1>(chunk)?)),
        "uchar" | "uint8" => f64::from(chunk[0]),
        "short" | "int16" => f64::from(i16::from_le_bytes(le_bytes::<2>(chunk)?)),
        "ushort" | "uint16" => f64::from(u16::from_le_bytes(le_bytes::<2>(chunk)?)),
        "int" | "int32" => f64::from(i32::from_le_bytes(le_bytes::<4>(chunk)?)),
        "uint" | "uint32" => f64::from(u32::from_le_bytes(le_bytes::<4>(chunk)?)),
        "float" | "float32" => f64::from(f32::from_le_bytes(le_bytes::<4>(chunk)?)),
        "double" | "float64" => f64::from_le_bytes(le_bytes::<8>(chunk)?),
        other => return Err(format!("PLY: unsupported scalar {other}")),
    };
    Ok(value)
}

fn parse_ply(path: &Path) -> Result<TriMesh, String> {
    let bytes = fs::read(path).map_err(|e| format!("read PLY {}: {e}", path.display()))?;
    let marker = b"end_header";
    let header_end = bytes
        .windows(marker.len())
        .position(|w| w == marker)
        .ok_or_else(|| "PLY: missing end_header".to_owned())?;
    let mut body = header_end + marker.len();
    if bytes.get(body) == Some(&b'\r') {
        body += 1;
    }
    if bytes.get(body) == Some(&b'\n') {
        body += 1;
    }
    let header =
        std::str::from_utf8(&bytes[..header_end]).map_err(|e| format!("PLY header: {e}"))?;
    let lines: Vec<&str> = header.lines().collect();
    if lines.first().map(|l| l.trim()) != Some("ply") {
        return Err("PLY: missing ply magic".into());
    }
    let mut format = String::new();
    let mut vertex_count: Option<usize> = None;
    let mut face_count: Option<usize> = None;
    let mut vertex_props: Vec<(String, String)> = Vec::new();
    let mut face_list: Option<(String, String)> = None;
    let mut section = "";
    for raw in lines.iter().skip(1) {
        let parts: Vec<&str> = raw.split_whitespace().collect();
        if parts.first() == Some(&"format") && parts.len() >= 2 {
            format = parts[1].to_owned();
        } else if parts.len() >= 3 && parts[0] == "element" && parts[1] == "vertex" {
            vertex_count = parts[2].parse().ok();
            section = "vertex";
        } else if parts.len() >= 3 && parts[0] == "element" && parts[1] == "face" {
            face_count = parts[2].parse().ok();
            section = "face";
        } else if parts.len() >= 5
            && parts[0] == "property"
            && parts[1] == "list"
            && section == "face"
        {
            face_list = Some((parts[2].to_owned(), parts[3].to_owned()));
        } else if parts.len() >= 3 && parts[0] == "property" && section == "vertex" {
            vertex_props.push((parts[1].to_owned(), parts[2].to_owned()));
        }
    }
    let vcount = vertex_count.ok_or_else(|| "PLY: missing element vertex".to_owned())?;
    let fcount = face_count.ok_or_else(|| "PLY: missing element face".to_owned())?;
    let (count_ty, item_ty) =
        face_list.ok_or_else(|| "PLY: missing face list property".to_owned())?;
    let mut xyz_slots = Vec::with_capacity(3);
    for wanted in ["x", "y", "z"] {
        let slot = vertex_props
            .iter()
            .position(|(_, name)| name == wanted)
            .ok_or_else(|| format!("PLY: missing vertex property {wanted}"))?;
        xyz_slots.push(slot);
    }
    let mut positions: Vec<[f64; 3]> = Vec::with_capacity(vcount);
    let mut faces: Vec<Vec<u32>> = Vec::with_capacity(fcount);
    match format.as_str() {
        "ascii" => {
            let text =
                std::str::from_utf8(&bytes[body..]).map_err(|e| format!("PLY ascii: {e}"))?;
            let mut rows = text.lines().filter(|l| !l.trim().is_empty());
            for _ in 0..vcount {
                let row = rows
                    .next()
                    .ok_or_else(|| "PLY: truncated ascii vertices".to_owned())?;
                let tokens: Vec<&str> = row.split_whitespace().collect();
                if tokens.len() < vertex_props.len() {
                    return Err(format!(
                        "PLY: vertex row has {} fields, need {}",
                        tokens.len(),
                        vertex_props.len()
                    ));
                }
                let mut p = [0.0; 3];
                for (axis, slot) in xyz_slots.iter().enumerate() {
                    p[axis] = tokens[*slot]
                        .parse()
                        .map_err(|e| format!("PLY vertex number: {e}"))?;
                }
                positions.push(p);
            }
            for _ in 0..fcount {
                let row = rows
                    .next()
                    .ok_or_else(|| "PLY: truncated ascii faces".to_owned())?;
                let tokens: Vec<&str> = row.split_whitespace().collect();
                let n: usize = tokens
                    .first()
                    .ok_or_else(|| "PLY: empty face row".to_owned())?
                    .parse()
                    .map_err(|e| format!("PLY face count: {e}"))?;
                if tokens.len() != n + 1 {
                    return Err("PLY: face row length mismatch".into());
                }
                let mut ring = Vec::with_capacity(n);
                for token in &tokens[1..] {
                    ring.push(
                        token
                            .parse::<u32>()
                            .map_err(|e| format!("PLY face index: {e}"))?,
                    );
                }
                faces.push(ring);
            }
        }
        "binary_little_endian" => {
            let mut pos = body;
            for _ in 0..vcount {
                let mut p = [0.0; 3];
                for (idx, (ty, _)) in vertex_props.iter().enumerate() {
                    let value = ply_scalar(&bytes, &mut pos, ty)?;
                    if let Some(axis) = xyz_slots.iter().position(|slot| *slot == idx) {
                        p[axis] = value;
                    }
                }
                positions.push(p);
            }
            for _ in 0..fcount {
                let n = ply_scalar(&bytes, &mut pos, &count_ty)? as usize;
                let mut ring = Vec::with_capacity(n);
                for _ in 0..n {
                    ring.push(ply_scalar(&bytes, &mut pos, &item_ty)? as u32);
                }
                faces.push(ring);
            }
        }
        other => return Err(format!("PLY: unsupported format {other}")),
    }
    let mut mesh = TriMesh::default();
    for face in faces {
        if face.len() < 3 {
            continue;
        }
        for &idx in &face {
            if idx as usize >= positions.len() {
                return Err("PLY: face index out of range".into());
            }
        }
        for i in 1..face.len() - 1 {
            mesh.indices.push([face[0], face[i], face[i + 1]]);
        }
    }
    mesh.positions = positions;
    Ok(mesh)
}

fn usda_array(rest: &str) -> Result<&str, String> {
    let end = rest
        .find(']')
        .ok_or_else(|| "USDA: unterminated array".to_owned())?;
    Ok(&rest[..end])
}

fn parse_usda_points(body: &str) -> Result<Vec<[f64; 3]>, String> {
    let mut points = Vec::new();
    for chunk in body.split(')') {
        let Some(start) = chunk.find('(') else {
            continue;
        };
        let inner = &chunk[start + 1..];
        let nums: Vec<f64> = inner
            .split(',')
            .map(|s| {
                s.trim()
                    .parse::<f64>()
                    .map_err(|e| format!("USDA point: {e}"))
            })
            .collect::<Result<_, _>>()?;
        if nums.len() != 3 {
            return Err(format!("USDA point has {} numbers", nums.len()));
        }
        points.push([nums[0], nums[1], nums[2]]);
    }
    Ok(points)
}

fn parse_usda_usize_list(body: &str) -> Result<Vec<usize>, String> {
    if body.trim().is_empty() {
        return Ok(Vec::new());
    }
    body.split(',')
        .map(|s| {
            s.trim()
                .parse::<usize>()
                .map_err(|e| format!("USDA int: {e}"))
        })
        .collect()
}

fn flush_usda_mesh(
    points: &mut Vec<[f64; 3]>,
    counts: &mut Vec<usize>,
    indices: &mut Vec<u32>,
    out: &mut TriMesh,
) -> Result<(), String> {
    if points.is_empty() && counts.is_empty() && indices.is_empty() {
        return Ok(());
    }
    let total: usize = counts.iter().sum();
    if total != indices.len() {
        return Err(format!(
            "USDA: face counts sum {total} != {} indices",
            indices.len()
        ));
    }
    let base = out.positions.len() as u32;
    out.positions.extend(points.iter().copied());
    let mut cursor = 0usize;
    for &count in counts.iter() {
        if count < 3 {
            cursor += count;
            continue;
        }
        let ring = &indices[cursor..cursor + count];
        for &idx in ring {
            if idx as usize >= points.len() {
                return Err("USDA: face index out of range".into());
            }
        }
        for i in 1..count - 1 {
            out.indices
                .push([base + ring[0], base + ring[i], base + ring[i + 1]]);
        }
        cursor += count;
    }
    points.clear();
    counts.clear();
    indices.clear();
    Ok(())
}

fn parse_usda(path: &Path) -> Result<TriMesh, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("read USDA {}: {e}", path.display()))?;
    if !text.starts_with("#usda 1.0") {
        return Err("USDA: missing #usda 1.0 header".into());
    }
    let mut out = TriMesh::default();
    let mut points: Vec<[f64; 3]> = Vec::new();
    let mut counts: Vec<usize> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("def Mesh \"") {
            flush_usda_mesh(&mut points, &mut counts, &mut indices, &mut out)?;
        } else if let Some(rest) = t.strip_prefix("point3f[] points = [") {
            points = parse_usda_points(usda_array(rest)?)?;
        } else if let Some(rest) = t.strip_prefix("int[] faceVertexCounts = [") {
            counts = parse_usda_usize_list(usda_array(rest)?)?;
        } else if let Some(rest) = t.strip_prefix("int[] faceVertexIndices = [") {
            let list = parse_usda_usize_list(usda_array(rest)?)?;
            indices = list
                .into_iter()
                .map(|v| u32::try_from(v).map_err(|_| "USDA: index overflow".to_owned()))
                .collect::<Result<_, _>>()?;
        }
    }
    flush_usda_mesh(&mut points, &mut counts, &mut indices, &mut out)?;
    if out.indices.is_empty() {
        return Err("USDA: no mesh faces".into());
    }
    Ok(out)
}

fn validate_gltf_document(path: &Path) -> Result<(Value, Vec<u8>), String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("read glTF {}: {e}", path.display()))?;
    let doc: Value = serde_json::from_str(&text).map_err(|e| format!("glTF JSON: {e}"))?;
    if doc["asset"]["version"] != "2.0" {
        return Err("glTF asset.version is not 2.0".into());
    }
    let buffers = doc["buffers"]
        .as_array()
        .ok_or_else(|| "glTF: missing buffers".to_owned())?;
    if buffers.len() != 1 {
        return Err(format!("glTF: expected one buffer, got {}", buffers.len()));
    }
    let uri = buffers[0]["uri"]
        .as_str()
        .ok_or_else(|| "glTF: buffers[0].uri missing".to_owned())?;
    if uri.contains("://") || uri.contains("..") || uri.starts_with('/') {
        return Err(format!("glTF: unexpected buffer uri {uri}"));
    }
    let bin_path = path.parent().unwrap_or(Path::new(".")).join(uri);
    let bin =
        fs::read(&bin_path).map_err(|e| format!("glTF sidecar {}: {e}", bin_path.display()))?;
    let declared = buffers[0]["byteLength"]
        .as_u64()
        .ok_or_else(|| "glTF: buffers[0].byteLength missing".to_owned())?;
    if declared != bin.len() as u64 {
        return Err(format!(
            "glTF: buffer byteLength {declared} != sidecar {}",
            bin.len()
        ));
    }
    let views = doc["bufferViews"]
        .as_array()
        .ok_or_else(|| "glTF: missing bufferViews".to_owned())?;
    for view in views {
        let off = view["byteOffset"].as_u64().unwrap_or(0);
        let len = view["byteLength"]
            .as_u64()
            .ok_or_else(|| "glTF: bufferView missing byteLength".to_owned())?;
        if off
            .checked_add(len)
            .is_none_or(|end| end > bin.len() as u64)
        {
            return Err("glTF: bufferView outside buffer".into());
        }
    }
    let accessors = doc["accessors"]
        .as_array()
        .ok_or_else(|| "glTF: missing accessors".to_owned())?;
    if accessors.is_empty() {
        return Err("glTF: no accessors".into());
    }
    for acc in accessors {
        let view_idx = acc["bufferView"]
            .as_u64()
            .ok_or_else(|| "glTF: accessor missing bufferView".to_owned())?
            as usize;
        let view = views
            .get(view_idx)
            .ok_or_else(|| "glTF: accessor bufferView out of range".to_owned())?;
        let count = acc["count"]
            .as_u64()
            .ok_or_else(|| "glTF: accessor missing count".to_owned())?;
        if count == 0 {
            return Err("glTF: accessor has count 0".into());
        }
        let ty = acc["type"]
            .as_str()
            .ok_or_else(|| "glTF: accessor missing type".to_owned())?;
        let components = match ty {
            "SCALAR" => 1u64,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT2" => 4,
            "MAT3" => 9,
            "MAT4" => 16,
            _ => return Err(format!("glTF: unexpected accessor type {ty}")),
        };
        let ct = acc["componentType"]
            .as_u64()
            .ok_or_else(|| "glTF: accessor missing componentType".to_owned())?;
        let comp = match ct {
            5120 | 5121 => 1u64,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            other => return Err(format!("glTF: bad componentType {other}")),
        };
        let elem_size = comp * components;
        let stride = view["byteStride"].as_u64().unwrap_or(elem_size);
        if stride < elem_size {
            return Err("glTF: byteStride smaller than element".into());
        }
        let acc_off = acc["byteOffset"].as_u64().unwrap_or(0);
        let view_len = view["byteLength"].as_u64().unwrap_or(0);
        let last = acc_off
            .checked_add(
                stride
                    .checked_mul(count - 1)
                    .ok_or_else(|| "glTF: accessor overflow".to_owned())?,
            )
            .and_then(|v| v.checked_add(elem_size))
            .ok_or_else(|| "glTF: accessor overflow".to_owned())?;
        if last > view_len {
            return Err("glTF: accessor overruns its bufferView".into());
        }
    }
    Ok((doc, bin))
}

fn read_gltf_f32_accessor(json: &Value, bin: &[u8], idx: usize) -> Result<Vec<f32>, String> {
    let acc = json["accessors"]
        .get(idx)
        .ok_or_else(|| format!("glTF accessor {idx} missing"))?;
    if acc["componentType"].as_u64() != Some(5126) {
        return Err("glTF: animation input is not FLOAT".into());
    }
    let count = acc["count"]
        .as_u64()
        .ok_or_else(|| "glTF: accessor count missing".to_owned())? as usize;
    let view_idx = acc["bufferView"]
        .as_u64()
        .ok_or_else(|| "glTF: accessor bufferView missing".to_owned())? as usize;
    let view = json["bufferViews"]
        .get(view_idx)
        .ok_or_else(|| "glTF: bufferView missing".to_owned())?;
    let off = view["byteOffset"].as_u64().unwrap_or(0) as usize
        + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = view["byteStride"].as_u64().map_or(4, |v| v as usize);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let start = off + i * stride;
        let end = start + 4;
        if end > bin.len() {
            return Err("glTF: accessor overruns buffer".into());
        }
        out.push(f32::from_le_bytes(le_bytes::<4>(&bin[start..end])?));
    }
    Ok(out)
}

/// P-BB-13-1: save/open a Blood scene as raw and zstd .blend, verify with the
/// independent `read_blend` oracle and fresh-session reopens, and confirm
/// pre-5.0/truncated/corrupt blends are refused without touching the scene.
#[test]
fn p_bb_13_1_blend_save_open_raw_compressed_and_malformed_refusals() {
    let sb = Sandbox::new("t13-blend").unwrap();
    run_blood_ok(&sb, "t13b", BOX_SCRIPT, &[], &[]).unwrap();

    let raw = sb.path("out/raw.blend");
    let saved_raw = cli_ok(
        &sb,
        "t13b",
        "session.save",
        &json!({"path": raw.to_string_lossy(), "compress": false}),
    )
    .unwrap();
    let raw_len = fs::metadata(&raw).unwrap().len();
    assert_eq!(
        saved_raw["bytes"].as_u64(),
        Some(raw_len),
        "P-BB-13-1: saved bytes must equal file size"
    );
    let raw_info = read_blend(&raw).unwrap();
    assert_eq!(raw_info.compressed, "none");
    assert!(raw_info.version >= 500);
    assert!(raw_info.block_count > 0 && raw_info.has_dna1 && raw_info.has_endb);

    let comp = sb.path("out/comp.blend");
    let saved_comp = cli_ok(
        &sb,
        "t13b",
        "session.save",
        &json!({"path": comp.to_string_lossy(), "compress": true}),
    )
    .unwrap();
    let comp_len = fs::metadata(&comp).unwrap().len();
    assert_eq!(
        saved_comp["bytes"].as_u64(),
        Some(comp_len),
        "P-BB-13-1: compressed saved bytes must equal file size"
    );
    let comp_info = read_blend(&comp).unwrap();
    assert_eq!(comp_info.compressed, "zstd");
    assert!(comp_info.version >= 500);
    assert!(comp_info.block_count > 0 && comp_info.has_dna1 && comp_info.has_endb);
    assert!(comp_info.raw_len > 100);

    assert_eq!(raw_info.pointer_size, 8);
    for (session, path) in [("t13open", &raw), ("t13open2", &comp)] {
        let opened = cli_ok(
            &sb,
            session,
            "session.open",
            &json!({"path": path.to_string_lossy()}),
        )
        .unwrap();
        assert!(opened["object_count"].as_u64().unwrap_or(0) >= 1);
        let mesh = cli_ok(&sb, session, "mesh.inspect", &json!({"object": "Box"})).unwrap();
        assert_eq!(mesh["watertight"].as_bool(), Some(true));
        assert_mesh_matches(&mesh, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-4).unwrap();
        assert!(scene_materials_has(&sb, session, "Red").unwrap());
    }

    let raw_bytes = fs::read(&raw).unwrap();
    let comp_bytes = fs::read(&comp).unwrap();
    let legacy = sb
        .write_file("bad/legacy.blend", b"BLENDER-v402\0garbage")
        .unwrap();
    let truncated = sb
        .write_file("bad/truncated.blend", &raw_bytes[..10])
        .unwrap();
    let ztruncated = sb
        .write_file("bad/ztruncated.blend", &comp_bytes[..12])
        .unwrap();
    let garbage = sb
        .write_file("bad/garbage.blend", b"not a blend at all")
        .unwrap();
    for bad in [&legacy, &truncated, &ztruncated, &garbage] {
        assert!(
            read_blend(bad).is_err(),
            "P-BB-13-1: oracle must reject {bad:?}"
        );
        let (code, env) = cli_error(
            &sb,
            "t13open",
            "session.open",
            &json!({"path": bad.to_string_lossy()}),
        )
        .unwrap();
        assert_eq!(code, "BLENDER_ERROR", "P-BB-13-1: {env}");
        assert!(
            !env.pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .is_empty()
        );
        let mesh = cli_ok(&sb, "t13open", "mesh.inspect", &json!({"object": "Box"})).unwrap();
        assert_eq!(mesh["watertight"].as_bool(), Some(true));
        assert_mesh_matches(&mesh, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-4).unwrap();
    }
}

/// P-BB-13-1: shrinkable malformed blend mutations (truncation offsets, legacy
/// headers, corrupt zstd streams, downgraded version digits) must be rejected
/// by both the independent oracle and session.open while the scene survives.
#[test]
fn p_bb_13_1_malformed_blend_mutations() {
    let sb = Sandbox::new("t13-blend-pbt").unwrap();
    run_blood_ok(&sb, "t13p", BOX_SCRIPT, &[], &[]).unwrap();
    let raw = sb.path("raw.blend");
    cli_ok(
        &sb,
        "t13p",
        "session.save",
        &json!({"path": raw.to_string_lossy()}),
    )
    .unwrap();
    let comp = sb.path("comp.blend");
    cli_ok(
        &sb,
        "t13p",
        "session.save",
        &json!({"path": comp.to_string_lossy(), "compress": true}),
    )
    .unwrap();
    let raw_bytes = fs::read(&raw).unwrap();
    let comp_bytes = fs::read(&comp).unwrap();

    bb_property(
        "P-BB-13-1",
        10,
        gens::tuple((
            gens::constant_from(vec![0u32, 1, 2, 3]),
            gens::u32_range(0..=48),
        )),
        |_cx, (kind, n)| -> Result<(), String> {
            let bad_path = sb.path("bad_case.blend");
            let n_usize = usize::try_from(n).map_err(|e| format!("P-BB-13-1: {e}"))?;
            let data: Vec<u8> = match kind {
                0 => {
                    let len = n_usize.min(raw_bytes.len());
                    raw_bytes[..len].to_vec()
                }
                1 => {
                    let mut v = b"BLENDER-v402\0".to_vec();
                    v.extend(std::iter::repeat_n(0xA5u8, n_usize));
                    v
                }
                2 => {
                    let len = (n_usize + 1).min(comp_bytes.len().saturating_sub(1));
                    comp_bytes[..len].to_vec()
                }
                _ => {
                    let mut v = raw_bytes.clone();
                    v[7..17].copy_from_slice(b"17-01v0401");
                    v
                }
            };
            fs::write(&bad_path, &data).map_err(|e| format!("P-BB-13-1: write case: {e}"))?;
            if read_blend(&bad_path).is_ok() {
                return Err(format!(
                    "P-BB-13-1: oracle accepted malformed blend kind={kind} n={n}"
                ));
            }
            let (code, env) = cli_error(
                &sb,
                "t13p",
                "session.open",
                &json!({"path": bad_path.to_string_lossy()}),
            )?;
            prop_assert_eq!(code.as_str(), "BLENDER_ERROR");
            prop_assert!(
                !env.pointer("/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .is_empty()
            );
            let mesh = cli_ok(&sb, "t13p", "mesh.inspect", &json!({"object": "Box"}))?;
            prop_assert_eq!(mesh["watertight"].as_bool(), Some(true));
            prop_assert!(approx_eq(
                mesh["signed_volume"].as_f64().unwrap_or(f64::NAN),
                8.0,
                1e-4
            ));
            Ok(())
        },
    )
    .check();
}

/// P-BB-13-2: a saved .blend library lists its datablocks, catalogs are
/// created idempotently as VERSION 1 UUID lines, and asset.load appends/links
/// named datablocks while missing names fail NOT_FOUND without scene changes.
#[test]
fn p_bb_13_2_blend_library_catalog_and_load_lifecycle() {
    let sb = Sandbox::new("t13-lib").unwrap();
    run_blood_ok(&sb, "t13lib", BOX_SCRIPT, &[], &[]).unwrap();
    let lib = sb.path("lib/library.blend");
    cli_ok(
        &sb,
        "t13lib",
        "session.save",
        &json!({"path": lib.to_string_lossy()}),
    )
    .unwrap();

    let listed = cli_ok(
        &sb,
        "t13lib",
        "asset.library",
        &json!({"path": lib.to_string_lossy()}),
    )
    .unwrap();
    assert!(has_string(&listed["datablocks"]["objects"], "Box"));
    assert!(has_string(&listed["datablocks"]["materials"], "Red"));
    assert_eq!(listed["asset_count"], 0);
    assert_eq!(listed["catalogs"], json!([]));
    assert_eq!(
        listed["version"].as_array().map(Vec::len),
        Some(3),
        "P-BB-13-2: library version must be [major, minor, subversion]"
    );

    let cats = lib.parent().unwrap().join("blender_assets.cats.txt");
    let create = json!({
        "path": lib.to_string_lossy(),
        "create": ["props/crates", "/props/crates/"]
    });
    let made = cli_ok(&sb, "t13lib", "asset.catalog", &create).unwrap();
    assert_eq!(made["created"], json!(["props/crates"]));
    let first = fs::read_to_string(&cats).unwrap();
    let meaningful: Vec<&str> = first
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect();
    assert_eq!(meaningful.first().copied(), Some("VERSION 1"));
    let line = meaningful.get(1).copied().unwrap_or("");
    let parts: Vec<&str> = line.split(':').collect();
    assert_eq!(parts.len(), 3, "P-BB-13-2: catalog line {line:?}");
    let id = parts[0];
    assert_eq!(id.len(), 36);
    assert!(
        id.chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    );
    assert_eq!(
        (
            id.as_bytes()[8],
            id.as_bytes()[13],
            id.as_bytes()[18],
            id.as_bytes()[23]
        ),
        (b'-', b'-', b'-', b'-')
    );
    assert_eq!((parts[1], parts[2]), ("props/crates", "props-crates"));

    let again = cli_ok(&sb, "t13lib", "asset.catalog", &create).unwrap();
    assert_eq!(again["created"], json!([]));
    assert_eq!(again["catalogs"], made["catalogs"]);
    assert_eq!(fs::read_to_string(&cats).unwrap(), first);

    let dir_path = lib.parent().unwrap().to_string_lossy().into_owned();
    let more = cli_ok(
        &sb,
        "t13lib",
        "asset.catalog",
        &json!({"path": dir_path, "create": ["sets"]}),
    )
    .unwrap();
    assert_eq!(more["created"], json!(["sets"]));
    let second = fs::read_to_string(&cats).unwrap();
    assert!(
        second.starts_with(&first) && second.len() > first.len(),
        "P-BB-13-2: catalog create must append and preserve prior lines"
    );

    let loaded = cli_ok(
        &sb,
        "t13load",
        "asset.load",
        &json!({"path": lib.to_string_lossy(), "datablocks": {"objects": ["Box"]}}),
    )
    .unwrap();
    assert_eq!(loaded["link"], false);
    assert_eq!(loaded["override"], false);
    assert!(loaded["loaded_count"].as_u64().unwrap_or(0) >= 1);
    assert!(has_string(&loaded["datablocks"]["objects"], "Box"));
    assert_eq!(
        loaded["not_in_scene"],
        json!([{"type": "objects", "name": "Box"}]),
        "P-BB-13-2: asset.load add is file-level until linked into a scene (as bpy.data.libraries.load)"
    );
    let (code, env) = cli_error(
        &sb,
        "t13load",
        "mesh.inspect",
        &json!({"object": "Box"}),
    )
    .unwrap();
    assert_eq!(code, "NOT_FOUND", "P-BB-13-2: {env}");
    assert!(
        env.pointer("/error/fix_hint")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase()
            .contains("link"),
        "P-BB-13-2: unlinked object error must explain how to link it: {env}"
    );

    let before = cli_ok(&sb, "t13load", "scene.inspect", &json!({"detail": true})).unwrap();
    let (code, env) = cli_error(
        &sb,
        "t13load",
        "asset.load",
        &json!({"path": lib.to_string_lossy(), "datablocks": {"objects": ["Nope"]}}),
    )
    .unwrap();
    assert_eq!(code, "NOT_FOUND", "P-BB-13-2: {env}");
    assert!(
        !env.pointer("/error/fix_hint")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .is_empty()
    );
    let after = cli_ok(&sb, "t13load", "scene.inspect", &json!({"detail": true})).unwrap();
    assert_eq!(before, after, "P-BB-13-2: failed load changed scene");

    let linked = cli_ok(
        &sb,
        "t13link",
        "asset.load",
        &json!({
            "path": lib.to_string_lossy(),
            "datablocks": {"objects": ["Box"]},
            "link": true
        }),
    )
    .unwrap();
    assert_eq!(linked["link"], true);
    let canonical_lib = fs::canonicalize(&lib).unwrap();
    assert!(linked["libraries"].as_array().is_some_and(|libs| {
        libs.iter().any(|p| {
            p.as_str()
                .and_then(|s| fs::canonicalize(s).ok())
                .is_some_and(|c| c == canonical_lib)
        })
    }));
    assert_eq!(
        linked["not_in_scene"],
        json!([{"type": "objects", "name": "Box"}]),
        "P-BB-13-2: linked load is still file-level without override"
    );
    let overridden = cli_ok(
        &sb,
        "t13over",
        "asset.load",
        &json!({
            "path": lib.to_string_lossy(),
            "datablocks": {"objects": ["Box"]},
            "link": true,
            "override": true
        }),
    )
    .unwrap();
    assert_eq!(overridden["link"], true);
    assert_eq!(overridden["override"], true);
    assert!(overridden.get("not_in_scene").is_none());
    let override_mesh = cli_ok(&sb, "t13over", "mesh.inspect", &json!({"object": "Box"})).unwrap();
    assert_mesh_matches(&override_mesh, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-4).unwrap();
}

/// P-BB-13-3: rich asset.export .glb/.gltf round-trips through independent glTF
/// oracles and fresh-session asset.import, preserving geometry, bounds,
/// transforms, materials and leaving the source scene untouched.
#[test]
fn p_bb_13_3_gltf_glb_roundtrip_oracle_and_reimport() {
    let sb = Sandbox::new("t13-gltf").unwrap();
    run_blood_ok(
        &sb,
        "t13g",
        BOX_SCRIPT,
        &[],
        &[("x", "3.0"), ("y", "-2.0"), ("z", "0.5")],
    )
    .unwrap();
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();
    let before = cli_ok(&sb, "t13g", "scene.inspect", &json!({"detail": true})).unwrap();

    let glb_path = out.join("scene.glb");
    let glb_export = cli_ok(
        &sb,
        "t13g",
        "asset.export",
        &json!({"path": glb_path.to_string_lossy()}),
    )
    .unwrap();
    assert_eq!(glb_export["format"].as_str(), Some("glb"));
    let glb_len = fs::metadata(&glb_path).unwrap().len();
    assert_eq!(glb_export["bytes"].as_u64(), Some(glb_len));
    assert!(has_string(&glb_export["objects"], "Box"));
    let receipt = &glb_export["gltf"];
    assert_eq!(receipt["triangles"].as_u64(), Some(12));
    assert_eq!(receipt["unique_triangles"].as_u64(), Some(12));
    assert_eq!(receipt["total_bytes"].as_u64(), Some(glb_len));
    assert!(receipt["primitives"].as_u64().unwrap_or(0) >= 1);
    assert!(receipt["materials"].as_u64().unwrap_or(0) >= 1);

    let info = read_glb(&glb_path).unwrap();
    assert_eq!(info.version, 2);
    assert_eq!(info.total_len as usize, glb_len as usize);
    assert_eq!(info.json["asset"]["version"], "2.0");
    assert_eq!(info.mesh_count(), 1);
    assert!(info.node_names().iter().any(|n| n == "Box"));
    assert!(info.material_names().iter().any(|n| n == "Red"));
    let mesh = info.extract_mesh(0).unwrap();
    assert!(mesh.all_finite());
    assert_eq!(mesh.indices.len(), 12);
    if !mesh.normals.is_empty() {
        assert_eq!(mesh.normals.len(), mesh.positions.len());
        assert!(mesh.unit_normals_ok(1e-3));
    }
    assert!(mesh.welded(1e-5).is_watertight_closed());
    assert!(approx_eq(mesh.signed_volume(), 8.0, 1e-3));
    // Z-up center (3, -2, 0.5) maps to Y-up (3, 0.5, 2.0).
    let (mn, mx) = mesh.bounds().unwrap();
    let want_mn = [2.0, -0.5, 1.0];
    let want_mx = [4.0, 1.5, 3.0];
    assert!(
        approx_vec3(mn, want_mn, 1e-4) && approx_vec3(mx, want_mx, 1e-4),
        "P-BB-13-3: glb bounds {mn:?}..{mx:?}"
    );

    let gltf_path = out.join("scene.gltf");
    let gltf_export = cli_ok(
        &sb,
        "t13g",
        "asset.export",
        &json!({"path": gltf_path.to_string_lossy()}),
    )
    .unwrap();
    assert_eq!(gltf_export["format"].as_str(), Some("gltf"));
    let gltf_len = fs::metadata(&gltf_path).unwrap().len();
    assert_eq!(gltf_export["bytes"].as_u64(), Some(gltf_len));
    let (doc, bin) = validate_gltf_document(&gltf_path).unwrap();
    let sidecar = out.join("scene.bin");
    assert_eq!(bin.len() as u64, fs::metadata(&sidecar).unwrap().len());
    assert_eq!(
        gltf_export["gltf"]["total_bytes"].as_u64(),
        Some(gltf_len + bin.len() as u64)
    );
    assert_eq!(gltf_export["gltf"]["triangles"].as_u64(), Some(12));
    assert!(
        doc["materials"]
            .as_array()
            .is_some_and(|mats| { mats.iter().any(|m| m["name"].as_str() == Some("Red")) })
    );

    let after = cli_ok(&sb, "t13g", "scene.inspect", &json!({"detail": true})).unwrap();
    assert_eq!(before, after, "P-BB-13-3: export mutated the source scene");

    for (session, path) in [("t13g2", &glb_path), ("t13g3", &gltf_path)] {
        let imported = cli_ok(
            &sb,
            session,
            "asset.import",
            &json!({"path": path.to_string_lossy()}),
        )
        .unwrap();
        assert!(imported["loaded_count"].as_u64().unwrap_or(0) >= 1);
        assert_eq!(imported["link"], false);
        assert!(has_string(&imported["datablocks"]["objects"], "Box"));
        let mesh_in = cli_ok(&sb, session, "mesh.inspect", &json!({"object": "Box"})).unwrap();
        assert_mesh_matches(&mesh_in, [3.0, -2.0, 0.5], [2.0, 2.0, 2.0], 1e-3).unwrap();
        assert!(
            scene_materials_has(&sb, session, "Red").unwrap(),
            "P-BB-13-3: imported material missing for {session}"
        );
    }
}

/// P-BB-13-4: export.glb reports measured QA fields matching an independent GLB
/// oracle, validates selection errors without writing, and a shrinkable PBT
/// checks random box transform mapping (Z-up -> Y-up) into bounds_yup.
#[test]
fn p_bb_13_4_export_glb_qa_and_property() {
    let sb = Sandbox::new("t13-glb-pbt").unwrap();
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();

    bb_property(
        "P-BB-13-4",
        5,
        gens::tuple((
            gens::i32_range(2..=8),
            gens::i32_range(-6..=6),
            gens::i32_range(-6..=6),
            gens::i32_range(-6..=6),
        )),
        |_cx, (s, xi, yi, zi)| -> Result<(), String> {
            let size = f64::from(s) * 0.25;
            let cx = f64::from(xi) * 0.25;
            let cy = f64::from(yi) * 0.25;
            let cz = f64::from(zi) * 0.25;
            let sx = format!("{size:.4}");
            let sy = format!("{size:.4}");
            let sz = format!("{size:.4}");
            let fx = format!("{cx:.4}");
            let fy = format!("{cy:.4}");
            let fz = format!("{cz:.4}");
            run_blood_ok(
                &sb,
                "t13glbp",
                BOX_SCRIPT,
                &["--reset"],
                &[
                    ("sx", sx.as_str()),
                    ("sy", sy.as_str()),
                    ("sz", sz.as_str()),
                    ("x", fx.as_str()),
                    ("y", fy.as_str()),
                    ("z", fz.as_str()),
                ],
            )?;
            let path = out.join("case.glb");
            let report = cli_ok(
                &sb,
                "t13glbp",
                "export.glb",
                &json!({"path": path.to_string_lossy()}),
            )?;
            prop_assert_eq!(report["triangles"].as_u64(), Some(12));
            prop_assert_eq!(report["objects"].as_u64(), Some(1));
            prop_assert_eq!(report["degenerate_tris"].as_u64(), Some(0));
            prop_assert_eq!(report["non_manifold_edges"].as_u64(), Some(0));
            let len = fs::metadata(&path)
                .map_err(|e| format!("P-BB-13-4: metadata: {e}"))?
                .len();
            prop_assert_eq!(report["bytes"].as_u64(), Some(len));
            let want_center = [cx, cz, -cy];
            let want_size = [size, size, size];
            let bounds = &report["bounds_yup"];
            let mn = jvec3(&bounds["min"])?;
            let mx = jvec3(&bounds["max"])?;
            let want_mn = [
                want_center[0] - want_size[0] / 2.0,
                want_center[1] - want_size[1] / 2.0,
                want_center[2] - want_size[2] / 2.0,
            ];
            let want_mx = [
                want_center[0] + want_size[0] / 2.0,
                want_center[1] + want_size[1] / 2.0,
                want_center[2] + want_size[2] / 2.0,
            ];
            prop_assert!(
                approx_vec3(mn, want_mn, 1e-3) && approx_vec3(mx, want_mx, 1e-3),
                "P-BB-13-4: bounds_yup {mn:?}..{mx:?} != {want_mn:?}..{want_mx:?}"
            );
            let info = read_glb(&path).map_err(|e| format!("P-BB-13-4: oracle: {e:#}"))?;
            prop_assert_eq!(info.version, 2);
            prop_assert_eq!(info.mesh_count(), 1);
            let mesh = info
                .extract_mesh(0)
                .map_err(|e| format!("P-BB-13-4: extract: {e:#}"))?;
            prop_assert!(mesh.all_finite());
            prop_assert_eq!(mesh.indices.len(), 12);
            prop_assert!(approx_eq(mesh.signed_volume(), size * size * size, 2e-3));
            Ok(())
        },
    )
    .check();

    let session = "t13qa";
    run_blood_ok(&sb, session, BOX_SCRIPT, &[], &[]).unwrap();
    let before = cli_ok(&sb, session, "scene.inspect", &json!({"detail": true})).unwrap();
    let qa = out.join("qa.glb");
    let report = cli_ok(
        &sb,
        session,
        "export.glb",
        &json!({"path": qa.to_string_lossy()}),
    )
    .unwrap();
    assert_eq!(report["triangles"].as_u64(), Some(12));
    assert_eq!(report["objects"].as_u64(), Some(1));
    assert_eq!(report["degenerate_tris"].as_u64(), Some(0));
    assert_eq!(report["non_manifold_edges"].as_u64(), Some(0));
    assert_eq!(
        report["bytes"].as_u64(),
        Some(fs::metadata(&qa).unwrap().len())
    );
    assert!(report["vertices"].as_u64().unwrap_or(0) >= 8);
    assert_eq!(report["bounds_yup"]["size"], json!([2.0, 2.0, 2.0]));
    let info = read_glb(&qa).unwrap();
    assert_eq!(info.version, 2);
    assert_eq!(
        info.total_len as usize,
        fs::metadata(&qa).unwrap().len() as usize
    );
    let after = cli_ok(&sb, session, "scene.inspect", &json!({"detail": true})).unwrap();
    assert_eq!(before, after, "P-BB-13-4: export.glb mutated the scene");
    assert!(
        hidden_temp(&out).is_empty(),
        "P-BB-13-4: staging file left behind"
    );

    let bad_ext = out.join("bad.gltf");
    let (code, env) = cli_error(
        &sb,
        session,
        "export.glb",
        &json!({"path": bad_ext.to_string_lossy()}),
    )
    .unwrap();
    assert_eq!(code, "VALIDATION_ERROR", "P-BB-13-4: {env}");
    assert!(!bad_ext.exists());
    let conflict = out.join("conflict.glb");
    let (code, _) = cli_error(
        &sb,
        session,
        "export.glb",
        &json!({"path": conflict.to_string_lossy(), "objects": ["Box"], "selected_only": true}),
    )
    .unwrap();
    assert_eq!(code, "VALIDATION_ERROR");
    assert!(!conflict.exists());
    let unknown_path = out.join("unknown.glb");
    let (code, _) = cli_error(
        &sb,
        session,
        "export.glb",
        &json!({"path": unknown_path.to_string_lossy(), "objects": ["Nope"]}),
    )
    .unwrap();
    assert_eq!(code, "NOT_FOUND");
    assert!(!unknown_path.exists());
    let empty_path = out.join("empty.glb");
    let (code, env) = cli_error(
        &sb,
        session,
        "export.glb",
        &json!({"path": empty_path.to_string_lossy(), "objects": ["Camera"]}),
    )
    .unwrap();
    assert_eq!(code, "BLENDER_ERROR", "P-BB-13-4: {env}");
    assert!(!empty_path.exists());

    // Pre-existing GLB is preserved when staging fails in a read-only directory.
    let ro = out.join("ro");
    fs::create_dir_all(&ro).unwrap();
    let keep = ro.join("keep.glb");
    fs::write(&keep, b"OLD-GLB").unwrap();
    fs::set_permissions(&ro, fs::Permissions::from_mode(0o555)).unwrap();
    let ro_result = cli_error(
        &sb,
        session,
        "export.glb",
        &json!({"path": keep.to_string_lossy()}),
    );
    fs::set_permissions(&ro, fs::Permissions::from_mode(0o755)).unwrap();
    let (code, _) = ro_result.unwrap();
    assert_eq!(code, "BLENDER_ERROR");
    assert_eq!(fs::read(&keep).unwrap(), b"OLD-GLB");
    assert!(hidden_temp(&ro).is_empty());
}

/// P-BB-13-9: multi-file glTF publication rolls back byte-for-byte on failure
/// (read-only directory, aliased sidecar, dangling symlink, hard-linked write
/// failure mid-batch) and leaves no staging files behind.
#[test]
fn p_bb_13_9_gltf_atomic_publish_and_rollback() {
    let sb = Sandbox::new("t13-publish").unwrap();
    run_blood_ok(&sb, "t13pub", BOX_SCRIPT, &[], &[]).unwrap();
    let root = sb.path("pub");
    fs::create_dir_all(&root).unwrap();

    // Read-only directory: both pre-existing outputs stay intact, nothing stages.
    let ro = root.join("ro");
    fs::create_dir_all(&ro).unwrap();
    let ro_gltf = ro.join("scene.gltf");
    let ro_bin = ro.join("scene.bin");
    fs::write(&ro_gltf, b"OLD-GLTF").unwrap();
    fs::write(&ro_bin, b"OLD-BIN").unwrap();
    fs::set_permissions(&ro, fs::Permissions::from_mode(0o555)).unwrap();
    let ro_result = cli_error(
        &sb,
        "t13pub",
        "asset.export",
        &json!({"path": ro_gltf.to_string_lossy()}),
    );
    fs::set_permissions(&ro, fs::Permissions::from_mode(0o755)).unwrap();
    let (code, _) = ro_result.unwrap();
    assert_eq!(code, "BLENDER_ERROR");
    assert_eq!(fs::read(&ro_gltf).unwrap(), b"OLD-GLTF");
    assert_eq!(fs::read(&ro_bin).unwrap(), b"OLD-BIN");
    assert!(hidden_temp(&ro).is_empty());

    // Aliased sidecar (symlink to the .gltf itself): rejected before any write.
    let alias = root.join("alias");
    fs::create_dir_all(&alias).unwrap();
    let alias_gltf = alias.join("scene.gltf");
    let alias_bin = alias.join("scene.bin");
    fs::write(&alias_gltf, b"OLD-ALIAS").unwrap();
    symlink("scene.gltf", &alias_bin).unwrap();
    let (code, env) = cli_error(
        &sb,
        "t13pub",
        "asset.export",
        &json!({"path": alias_gltf.to_string_lossy()}),
    )
    .unwrap();
    assert_eq!(code, "VALIDATION_ERROR", "P-BB-13-9: {env}");
    assert_eq!(fs::read(&alias_gltf).unwrap(), b"OLD-ALIAS");
    assert!(hidden_temp(&alias).is_empty());

    // Dangling .bin symlink: refused, no .gltf written, no staging files.
    let dangle = root.join("dangle");
    fs::create_dir_all(&dangle).unwrap();
    let dangle_gltf = dangle.join("scene.gltf");
    let dangle_bin = dangle.join("scene.bin");
    symlink("missing.bin", &dangle_bin).unwrap();
    let (code, env) = cli_error(
        &sb,
        "t13pub",
        "asset.export",
        &json!({"path": dangle_gltf.to_string_lossy()}),
    )
    .unwrap();
    assert_eq!(code, "BLENDER_ERROR", "P-BB-13-9: {env}");
    assert!(!dangle_gltf.exists());
    assert!(
        fs::symlink_metadata(&dangle_bin)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(hidden_temp(&dangle).is_empty());

    // Mid-batch failure: a hard-linked read-only .bin makes fs::write fail after
    // the .gltf was already replaced; rollback must restore the old .gltf.
    let mid = root.join("mid");
    fs::create_dir_all(&mid).unwrap();
    let mid_gltf = mid.join("scene.gltf");
    let mid_bin = mid.join("scene.bin");
    let backing = mid.join("backing.bin");
    fs::write(&mid_gltf, b"OLD-GLTF").unwrap();
    fs::write(&backing, b"OLD-BIN").unwrap();
    fs::hard_link(&backing, &mid_bin).unwrap();
    fs::set_permissions(&mid_bin, fs::Permissions::from_mode(0o444)).unwrap();
    let mid_result = cli_error(
        &sb,
        "t13pub",
        "asset.export",
        &json!({"path": mid_gltf.to_string_lossy()}),
    );
    fs::set_permissions(&mid_bin, fs::Permissions::from_mode(0o644)).unwrap();
    let (code, env) = mid_result.unwrap();
    assert_eq!(code, "BLENDER_ERROR", "P-BB-13-9: {env}");
    assert_eq!(fs::read(&mid_gltf).unwrap(), b"OLD-GLTF");
    assert_eq!(fs::read(&mid_bin).unwrap(), b"OLD-BIN");
    assert_eq!(fs::read(&backing).unwrap(), b"OLD-BIN");
    assert!(hidden_temp(&mid).is_empty());
    assert_eq!(list_dir(&mid), ["backing.bin", "scene.bin", "scene.gltf"]);

    // A subsequent clean export replaces both outputs atomically.
    let exported = cli_ok(
        &sb,
        "t13pub",
        "asset.export",
        &json!({"path": mid_gltf.to_string_lossy()}),
    )
    .unwrap();
    assert_eq!(exported["format"].as_str(), Some("gltf"));
    let (doc, bin) = validate_gltf_document(&mid_gltf).unwrap();
    assert_eq!(doc["asset"]["version"], "2.0");
    assert_eq!(bin.len() as u64, fs::metadata(&mid_bin).unwrap().len());
    assert!(hidden_temp(&mid).is_empty());
    assert_eq!(list_dir(&mid), ["backing.bin", "scene.bin", "scene.gltf"]);
}

/// P-BB-13-5: FBX export (magic/version 7400, ufbx oracle geometry/bounds/
/// materials) round-trips through fresh-session asset.import, and malformed
/// imports of every supported extension fail cleanly with structured errors
/// and no scene mutation.
#[test]
fn p_bb_13_5_fbx_roundtrip_and_malformed_imports() {
    let sb = Sandbox::new("t13-fbx").unwrap();
    run_blood_ok(&sb, "t13fbx", BOX_SCRIPT, &[], &[("x", "1.0")]).unwrap();
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();
    let fbx = out.join("scene.fbx");
    let exported = cli_ok(
        &sb,
        "t13fbx",
        "asset.export",
        &json!({"path": fbx.to_string_lossy()}),
    )
    .unwrap();
    assert_eq!(exported["format"].as_str(), Some("fbx"));
    let fbx_len = fs::metadata(&fbx).unwrap().len();
    assert_eq!(exported["bytes"].as_u64(), Some(fbx_len));
    assert!(has_string(&exported["objects"], "Box"));

    let bytes = fs::read(&fbx).unwrap();
    assert!(bytes.starts_with(b"Kaydara FBX Binary  \x00\x1a\x00"));
    assert_eq!(u32::from_le_bytes(bytes[23..27].try_into().unwrap()), 7400);
    let info = read_fbx(&fbx).unwrap();
    assert_eq!(info.mesh_count, 1);
    assert_eq!(info.total_triangles, 12);
    assert!(info.total_vertices >= 8);
    assert!(info.all_finite);
    assert!(info.node_names.iter().any(|n| n == "Box"));
    assert!(info.material_names.iter().any(|n| n == "Red"));
    let (mn, mx) = info.bounds.unwrap();
    // Z-up center (1, 0, 0), size 2 -> Y-up cm (100, 0, 0), half extent 100.
    assert!(
        approx_vec3(mn, [0.0, -100.0, -100.0], 0.5) && approx_vec3(mx, [200.0, 100.0, 100.0], 0.5),
        "P-BB-13-5: fbx bounds {mn:?}..{mx:?}"
    );

    let imported = cli_ok(
        &sb,
        "t13fbx2",
        "asset.import",
        &json!({"path": fbx.to_string_lossy()}),
    )
    .unwrap();
    assert!(imported["loaded_count"].as_u64().unwrap_or(0) >= 1);
    assert!(has_string(&imported["datablocks"]["objects"], "Box"));
    let mesh = cli_ok(&sb, "t13fbx2", "mesh.inspect", &json!({"object": "Box"})).unwrap();
    assert_mesh_matches(&mesh, [1.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-3).unwrap();
    assert!(scene_materials_has(&sb, "t13fbx2", "Red").unwrap());

    let before = cli_ok(&sb, "t13fbx2", "scene.inspect", &json!({"detail": true})).unwrap();
    let truncated_glb = sb.write_file("bad/trunc.glb", b"glTF\x02\0\0\0").unwrap();
    let bad_fbx = sb.write_file("bad/bad.fbx", b"not an fbx file").unwrap();
    let bad_obj = sb.write_file("bad/bad.obj", b"v 0 0 0\nf 1 2 3\n").unwrap();
    let bad_stl = sb
        .write_file("bad/bad.stl", b"solid empty\nendsolid\n")
        .unwrap();
    let bad_ply = sb.write_file("bad/bad.ply", b"not a ply\n").unwrap();
    let bad_usd = sb
        .write_file("bad/bad.usda", b"#usda 1.0\nnot valid usda\n")
        .unwrap();
    let missing = sb.path("bad/missing.glb");
    let cases: [(&Path, &str); 6] = [
        (&truncated_glb, "BLENDER_ERROR"),
        (&bad_fbx, "BLENDER_ERROR"),
        (&bad_obj, "BLENDER_ERROR"),
        (&bad_stl, "BLENDER_ERROR"),
        (&bad_ply, "BLENDER_ERROR"),
        (&bad_usd, "BLENDER_ERROR"),
    ];
    let missing_out = cli_error(
        &sb,
        "t13fbx2",
        "asset.import",
        &json!({"path": missing.to_string_lossy()}),
    )
    .unwrap();
    assert_eq!(missing_out.0, "NOT_FOUND", "P-BB-13-5: {}", missing_out.1);
    for (path, expected) in cases {
        let (code, env) = cli_error(
            &sb,
            "t13fbx2",
            "asset.import",
            &json!({"path": path.to_string_lossy()}),
        )
        .unwrap();
        assert_eq!(code, expected, "P-BB-13-5: {} -> {env}", path.display());
        assert!(
            !env.pointer("/error/fix_hint")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .is_empty(),
            "P-BB-13-5: malformed import needs a fix_hint: {env}"
        );
    }
    let after = cli_ok(&sb, "t13fbx2", "scene.inspect", &json!({"detail": true})).unwrap();
    assert_eq!(before, after, "P-BB-13-5: failed imports changed the scene");
    let mesh_still = cli_ok(&sb, "t13fbx2", "mesh.inspect", &json!({"object": "Box"})).unwrap();
    assert_mesh_matches(&mesh_still, [1.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-3).unwrap();
}

fn skinned_gltf_bytes() -> Vec<u8> {
    use base64::Engine as _;
    let mut data: Vec<u8> = Vec::new();
    for v in [
        [0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ] {
        for c in v {
            data.extend_from_slice(&c.to_le_bytes());
        }
    }
    data.extend_from_slice(&[0u8, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
    for _ in 0..4 {
        data.extend_from_slice(&1f32.to_le_bytes());
        data.extend_from_slice(&0f32.to_le_bytes());
        data.extend_from_slice(&0f32.to_le_bytes());
        data.extend_from_slice(&0f32.to_le_bytes());
    }
    for idx in [0u16, 1, 2, 1, 3, 2] {
        data.extend_from_slice(&idx.to_le_bytes());
    }
    let identity: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let lowered: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0,
    ];
    for c in identity.iter().chain(&lowered) {
        data.extend_from_slice(&c.to_le_bytes());
    }
    let doc = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"mesh": 0, "skin": 0, "name": "Strip"},
            {"name": "Root", "children": [2]},
            {"name": "Tip", "translation": [0.0, 2.0, 0.0]}
        ],
        "skins": [{"name": "Rig", "joints": [1, 2], "inverseBindMatrices": 4}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}, "indices": 3}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
            {"bufferView": 1, "componentType": 5121, "count": 4, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
            {"bufferView": 4, "componentType": 5126, "count": 2, "type": "MAT4"}
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": 48, "byteLength": 16},
            {"buffer": 0, "byteOffset": 64, "byteLength": 64},
            {"buffer": 0, "byteOffset": 128, "byteLength": 12},
            {"buffer": 0, "byteOffset": 140, "byteLength": 128}
        ],
        "buffers": [{"byteLength": data.len(), "uri": format!(
            "data:application/octet-stream;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&data)
        )}]
    });
    doc.to_string().into_bytes()
}

/// P-BB-13-7: FBX preserves world-transformed mesh nodes and armature
/// bones/skins (with bone hierarchy) through read_fbx and fresh-session re-import.
#[test]
fn p_bb_13_7_fbx_hierarchy_and_skin_bones_roundtrip() {
    let sb = Sandbox::new("t13-fbx-rig").unwrap();
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();

    run_blood_ok(&sb, "t13hier", HIERARCHY_SCRIPT, &[], &[]).unwrap();
    let hierarchy_fbx = out.join("hierarchy.fbx");
    cli_ok(
        &sb,
        "t13hier",
        "asset.export",
        &json!({"path": hierarchy_fbx.to_string_lossy()}),
    )
    .unwrap();
    let info = read_fbx(&hierarchy_fbx).unwrap();
    assert!(info.node_names.iter().any(|n| n == "Parent"));
    assert!(info.node_names.iter().any(|n| n == "Child"));
    assert_eq!(info.mesh_count, 2);
    assert!(info.all_finite);
    let reimported = cli_ok(
        &sb,
        "t13hier2",
        "asset.import",
        &json!({"path": hierarchy_fbx.to_string_lossy()}),
    )
    .unwrap();
    assert!(has_string(&reimported["datablocks"]["objects"], "Child"));
    let parent_mesh = cli_ok(
        &sb,
        "t13hier2",
        "mesh.inspect",
        &json!({"object": "Parent"}),
    )
    .unwrap();
    assert_mesh_matches_8(&parent_mesh, [0.0, 0.0, 0.0], 1.0).unwrap();
    let mesh = cli_ok(&sb, "t13hier2", "mesh.inspect", &json!({"object": "Child"})).unwrap();
    assert_mesh_matches_8(&mesh, [1.0, 0.0, 0.0], 0.5).unwrap();

    let skin_gltf = sb
        .write_file("skin/strip.gltf", skinned_gltf_bytes())
        .unwrap();
    let imported = cli_ok(
        &sb,
        "t13skin",
        "asset.import",
        &json!({"path": skin_gltf.to_string_lossy()}),
    )
    .unwrap();
    assert!(
        imported["datablocks"]["armatures"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "P-BB-13-7: skinned glTF import created no armature: {imported}"
    );
    let skin_fbx = out.join("skin.fbx");
    cli_ok(
        &sb,
        "t13skin",
        "asset.export",
        &json!({"path": skin_fbx.to_string_lossy()}),
    )
    .unwrap();
    let info = read_fbx(&skin_fbx).unwrap();
    assert_eq!(info.bone_count, 2, "P-BB-13-7: FBX bone count");
    assert!(info.node_names.iter().any(|n| n == "Root"));
    assert!(info.node_names.iter().any(|n| n == "Tip"));
    assert!(info.all_finite);
    let reimported = cli_ok(
        &sb,
        "t13skin2",
        "asset.import",
        &json!({"path": skin_fbx.to_string_lossy()}),
    )
    .unwrap();
    assert!(
        reimported["datablocks"]["armatures"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "P-BB-13-7: FBX import lost the armature: {reimported}"
    );
    let probe = out.join("skin_probe.glb");
    cli_ok(
        &sb,
        "t13skin2",
        "asset.export",
        &json!({"path": probe.to_string_lossy()}),
    )
    .unwrap();
    let probe_info = read_glb(&probe).unwrap();
    let skins = probe_info.json["skins"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        !skins.is_empty(),
        "P-BB-13-7: re-exported FBX lost the skin"
    );
    assert_eq!(skins[0]["joints"].as_array().map(Vec::len), Some(2));
    let nodes = probe_info.json["nodes"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let root_idx = nodes
        .iter()
        .position(|n| n["name"].as_str() == Some("Root"))
        .expect("P-BB-13-7: Root node missing");
    let tip_idx = nodes
        .iter()
        .position(|n| n["name"].as_str() == Some("Tip"))
        .expect("P-BB-13-7: Tip node missing");
    assert!(
        nodes[root_idx]["children"]
            .as_array()
            .is_some_and(|kids| kids.iter().any(|k| k.as_u64() == Some(tip_idx as u64))),
        "P-BB-13-7: Root does not parent Tip in the re-exported skin"
    );
    let has_skin_attrs = probe_info.json["meshes"].as_array().is_some_and(|meshes| {
        meshes.iter().any(|mesh| {
            mesh["primitives"].as_array().is_some_and(|prims| {
                prims.iter().any(|prim| {
                    let attrs = &prim["attributes"];
                    attrs.get("JOINTS_0").is_some() && attrs.get("WEIGHTS_0").is_some()
                })
            })
        })
    });
    assert!(
        has_skin_attrs,
        "P-BB-13-7: re-exported GLB has no JOINTS_0/WEIGHTS_0 attributes"
    );
}

/// P-BB-13-5: keyframed object motion survives GLB animation sampling (times,
/// channels targeting Box) and FBX animation stacks, and re-import restores
/// actions that can be re-exported as animation.
#[test]
fn p_bb_13_5_animations_roundtrip_gltf_and_fbx() {
    let sb = Sandbox::new("t13-anim").unwrap();
    run_blood_ok(&sb, "t13anim", ANIM_SCRIPT, &[], &[]).unwrap();
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();

    let glb = out.join("anim.glb");
    let exported = cli_ok(
        &sb,
        "t13anim",
        "asset.export",
        &json!({
            "path": glb.to_string_lossy(),
            "frame_start": 0,
            "frame_end": 4,
            "export_animations": true
        }),
    )
    .unwrap();
    assert_eq!(exported["format"].as_str(), Some("glb"));
    let info = read_glb(&glb).unwrap();
    assert!(
        info.animation_count() >= 1,
        "P-BB-13-5: GLB animation missing"
    );
    let anim = &info.json["animations"][0];
    let nodes = info.json["nodes"].as_array().cloned().unwrap_or_default();
    let channels = anim["channels"].as_array().cloned().unwrap_or_default();
    assert!(!channels.is_empty());
    let mut targets_box = false;
    for channel in &channels {
        let node_idx = channel["target"]["node"]
            .as_u64()
            .expect("channel target node") as usize;
        assert!(
            node_idx < nodes.len(),
            "P-BB-13-5: channel node out of range"
        );
        if nodes[node_idx]["name"].as_str() == Some("Box") {
            targets_box = true;
        }
        let sampler = channel["sampler"].as_u64().expect("channel sampler") as usize;
        assert!(
            sampler < anim["samplers"].as_array().map_or(0, Vec::len),
            "P-BB-13-5: channel sampler out of range"
        );
    }
    assert!(targets_box, "P-BB-13-5: animation does not target Box");
    let input = anim["samplers"][0]["input"]
        .as_u64()
        .expect("sampler input");
    let times = read_gltf_f32_accessor(&info.json, &info.bin, input as usize).unwrap();
    assert!(times.len() >= 2);
    let first = f64::from(times[0]);
    let last = f64::from(*times.last().unwrap());
    assert!(approx_eq(first, 0.0, 1e-4), "P-BB-13-5: first time {first}");
    assert!(
        approx_eq(last, 4.0 / 24.0, 0.02),
        "P-BB-13-5: last time {last} (expected 4 frames at 24 fps)"
    );

    let imported = cli_ok(
        &sb,
        "t13anim2",
        "asset.import",
        &json!({"path": glb.to_string_lossy()}),
    )
    .unwrap();
    assert!(
        imported["datablocks"]["actions"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "P-BB-13-5: GLB import created no actions: {imported}"
    );
    let reexport = out.join("anim_reexport.glb");
    cli_ok(
        &sb,
        "t13anim2",
        "asset.export",
        &json!({
            "path": reexport.to_string_lossy(),
            "frame_start": 0,
            "frame_end": 4,
            "export_animations": true
        }),
    )
    .unwrap();
    let re_info = read_glb(&reexport).unwrap();
    assert!(
        re_info.animation_count() >= 1,
        "P-BB-13-5: re-exported GLB lost animation"
    );

    let fbx = out.join("anim.fbx");
    let fbx_export = cli_ok(
        &sb,
        "t13anim",
        "asset.export",
        &json!({
            "path": fbx.to_string_lossy(),
            "frame_start": 0,
            "frame_end": 4,
            "export_animations": true
        }),
    )
    .unwrap();
    assert_eq!(fbx_export["format"].as_str(), Some("fbx"));
    let fbx_info = read_fbx(&fbx).unwrap();
    assert!(
        fbx_info.anim_stack_count >= 1,
        "P-BB-13-5: FBX animation stack missing"
    );
    let fbx_imported = cli_ok(
        &sb,
        "t13anim3",
        "asset.import",
        &json!({"path": fbx.to_string_lossy()}),
    )
    .unwrap();
    assert!(
        fbx_imported["datablocks"]["actions"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "P-BB-13-5: FBX import created no actions: {fbx_imported}"
    );
}

/// P-BB-13-6 / P-BB-13-8: the export/import negotiation matrix for OBJ/MTL,
/// STL, PLY and USD/USDA with independent parsers, fresh-session re-imports,
/// the explicit format:"PLY" spec behavior, and unsupported .abc/.usdc/.usdz
/// refusing INVALID_STATE without stray files or scene changes.
#[test]
fn p_bb_13_6_obj_stl_ply_usd_matrix_and_unsupported_refusals() {
    let sb = Sandbox::new("t13-matrix").unwrap();
    run_blood_ok(&sb, "t13m", BOX_SCRIPT, &[], &[]).unwrap();
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();

    for ext in ["obj", "stl", "ply", "usda", "usd"] {
        let path = out.join(format!("box.{ext}"));
        let exported = cli_ok(
            &sb,
            "t13m",
            "asset.export",
            &json!({"path": path.to_string_lossy()}),
        )
        .unwrap();
        let want_format = if ext == "usd" || ext == "usda" {
            "usd"
        } else {
            ext
        };
        assert_eq!(
            exported["format"].as_str(),
            Some(want_format),
            "P-BB-13-8: {ext}"
        );
        let len = fs::metadata(&path).unwrap().len();
        assert_eq!(exported["bytes"].as_u64(), Some(len), "P-BB-13-8: {ext}");
        assert!(has_string(&exported["objects"], "Box"), "P-BB-13-8: {ext}");
        let (import_name, expected_material) = match ext {
            "obj" => {
                let obj_text = fs::read_to_string(&path).unwrap();
                assert!(obj_text.starts_with("# Baku OBJ\n"));
                assert!(obj_text.lines().any(|l| l == "o Box"));
                let mtl = out.join("box.mtl");
                let mtl_text = fs::read_to_string(&mtl).unwrap();
                assert!(mtl_text.lines().any(|l| l == "newmtl Red"));
                assert!(obj_text.lines().any(|l| l == "usemtl Red"));
                let mesh = read_obj(&path).unwrap();
                check_trimesh(&mesh, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-3).unwrap();
                ("Box", true)
            }
            "stl" => {
                let bytes = fs::read(&path).unwrap();
                assert!(bytes.starts_with(b"Baku binary STL"));
                let count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
                assert_eq!(84 + count * 50, bytes.len());
                assert_eq!(count, 12);
                let mesh = read_stl(&path).unwrap();
                check_trimesh(&mesh, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-3).unwrap();
                ("box", false)
            }
            "ply" => {
                let bytes = fs::read(&path).unwrap();
                assert!(bytes.starts_with(b"ply\n"));
                let mesh = parse_ply(&path).unwrap();
                check_trimesh(&mesh, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-3).unwrap();
                ("box", false)
            }
            _ => {
                let text = fs::read_to_string(&path).unwrap();
                assert!(text.starts_with("#usda 1.0"));
                assert!(text.contains("upAxis = \"Z\""));
                assert!(text.contains("metersPerUnit = 1"));
                assert!(text.contains("UsdPreviewSurface"));
                assert!(text.contains("def Mesh \"Box\""));
                let mesh = parse_usda(&path).unwrap();
                check_trimesh(&mesh, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-3).unwrap();
                ("Box", false)
            }
        };
        cli_ok(&sb, "t13imp", "session.reset", &json!({})).unwrap();
        let imported = cli_ok(
            &sb,
            "t13imp",
            "asset.import",
            &json!({"path": path.to_string_lossy()}),
        )
        .unwrap();
        assert!(imported["loaded_count"].as_u64().unwrap_or(0) >= 1);
        assert!(has_string(&imported["datablocks"]["objects"], import_name));
        let rows = cli_ok(
            &sb,
            "t13imp",
            "scene.inspect",
            &json!({"type_filter": "MESH"}),
        )
        .unwrap();
        assert_eq!(
            rows["objects"].as_array().map(Vec::len),
            Some(1),
            "P-BB-13-8: {ext}"
        );
        assert_eq!(rows["objects"][0]["name"].as_str(), Some(import_name));
        let mesh = cli_ok(
            &sb,
            "t13imp",
            "mesh.inspect",
            &json!({"object": import_name}),
        )
        .unwrap();
        assert_mesh_matches(&mesh, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-3).unwrap();
        if expected_material {
            assert!(
                scene_materials_has(&sb, "t13imp", "Red").unwrap(),
                "P-BB-13-8: imported {ext} material missing"
            );
        }
    }

    // The spec enum lists PLY: explicit format:"PLY" matches the extension-based
    // .ply export, while explicit format:"ALEMBIC" is refused VALIDATION_ERROR
    // and writes nothing (extension-based .abc is refused INVALID_STATE below).
    let ply_ext = out.join("box.ply");
    let ply_explicit = out.join("explicit.ply");
    let ply_export = cli_ok(
        &sb,
        "t13m",
        "asset.export",
        &json!({"path": ply_explicit.to_string_lossy(), "format": "PLY"}),
    )
    .unwrap();
    assert_eq!(ply_export["format"].as_str(), Some("ply"), "P-BB-13-8: PLY");
    let explicit_bytes = fs::read(&ply_explicit).unwrap();
    assert!(!explicit_bytes.is_empty());
    assert!(explicit_bytes.starts_with(b"ply\n"));
    let explicit_mesh = parse_ply(&ply_explicit).unwrap();
    check_trimesh(&explicit_mesh, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-3).unwrap();
    let ext_mesh = parse_ply(&ply_ext).unwrap();
    assert_eq!(
        explicit_mesh.positions.len(),
        ext_mesh.positions.len(),
        "P-BB-13-8: explicit PLY vertex count differs from extension-based .ply"
    );
    assert_eq!(
        explicit_mesh.indices.len(),
        ext_mesh.indices.len(),
        "P-BB-13-8: explicit PLY face count differs from extension-based .ply"
    );
    assert_eq!(
        ply_export["bytes"].as_u64(),
        Some(explicit_bytes.len() as u64),
        "P-BB-13-8: explicit PLY bytes"
    );
    assert!(hidden_temp(&out).is_empty());

    let abc_explicit = out.join("explicit.abc");
    let (code, env) = cli_error(
        &sb,
        "t13m",
        "asset.export",
        &json!({"path": abc_explicit.to_string_lossy(), "format": "ALEMBIC"}),
    )
    .unwrap();
    assert_eq!(code, "VALIDATION_ERROR", "P-BB-13-8: ALEMBIC: {env}");
    assert!(!abc_explicit.exists());
    assert!(hidden_temp(&out).is_empty());

    let desc = sb
        .ba(&["describe", "asset.export", "--full", "--json"])
        .expect("describe asset.export");
    desc.assert_ok("P-BB-13-8");
    let export_schema = desc.result().expect("describe asset.export json");
    let format_enum = export_schema["params_schema"]["properties"]["format"]["enum"]
        .as_array()
        .expect("asset.export format enum");
    let formats: Vec<&str> = format_enum.iter().filter_map(Value::as_str).collect();
    assert_eq!(
        formats,
        ["GLB", "GLTF", "USD", "OBJ", "STL", "PLY", "FBX"],
        "P-BB-13-8: asset.export format enum"
    );
    assert!(formats.contains(&"PLY"));
    assert!(!formats.contains(&"ALEMBIC"));
    assert!(!formats.contains(&"BLEND"));

    // Unsupported export formats fail INVALID_STATE, hint the supported ones
    // and write nothing.
    let before_names = list_dir(&out);
    for ext in ["abc", "usdc", "usdz"] {
        let path = out.join(format!("unsupported.{ext}"));
        let (code, env) = cli_error(
            &sb,
            "t13m",
            "asset.export",
            &json!({"path": path.to_string_lossy()}),
        )
        .unwrap();
        assert_eq!(code, "INVALID_STATE", "P-BB-13-8: {ext}: {env}");
        assert!(
            !env.pointer("/error/fix_hint")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .is_empty()
        );
        assert!(!path.exists());
        assert!(hidden_temp(&out).is_empty());
    }
    assert_eq!(list_dir(&out), before_names);

    // Unsupported imports fail INVALID_STATE and leave the scene untouched.
    for ext in ["abc", "usdc", "usdz"] {
        let path = sb.write_file(format!("unsup/file.{ext}"), b"x").unwrap();
        let (code, env) = cli_error(
            &sb,
            "t13imp",
            "asset.import",
            &json!({"path": path.to_string_lossy()}),
        )
        .unwrap();
        assert_eq!(code, "INVALID_STATE", "P-BB-13-8: {ext}: {env}");
        assert!(
            !env.pointer("/error/fix_hint")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .is_empty()
        );
        assert_eq!(fs::read(&path).unwrap(), b"x");
    }
    let still = cli_ok(&sb, "t13imp", "mesh.inspect", &json!({"object": "Box"})).unwrap();
    assert_mesh_matches(&still, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-3).unwrap();

    let txt = sb.write_file("unsup/file.txt", b"x").unwrap();
    let (code, env) = cli_error(
        &sb,
        "t13imp",
        "asset.import",
        &json!({"path": txt.to_string_lossy()}),
    )
    .unwrap();
    assert_eq!(code, "VALIDATION_ERROR", "P-BB-13-8: {env}");
    assert!(
        !env.pointer("/error/fix_hint")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .is_empty()
    );
}

/// P-BB-13-8 / P-BB-13-11: shrinkable PBT over random box dimensions/positions
/// exported through the Blood SDK `s.export_asset` boundary to OBJ/STL/PLY/USDA,
/// verified by independent format parsers and re-imported into a fresh session.
#[test]
fn p_bb_13_8_format_roundtrip_property() {
    let sb = Sandbox::new("t13-fmt-pbt").unwrap();
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();

    bb_property(
        "P-BB-13-8",
        6,
        gens::tuple((
            gens::constant_from(vec!["obj", "stl", "ply", "usda"]),
            gens::i32_range(1..=6),
            gens::i32_range(-4..=4),
            gens::i32_range(-4..=4),
            gens::i32_range(-4..=4),
        )),
        |_cx, (fmt_name, si, xi, yi, zi)| -> Result<(), String> {
            let size = f64::from(si) * 0.25;
            let cx = f64::from(xi) * 0.25;
            let cy = f64::from(yi) * 0.25;
            let cz = f64::from(zi) * 0.25;
            let sx = format!("{size:.4}");
            let sy = format!("{size:.4}");
            let sz = format!("{size:.4}");
            let fx = format!("{cx:.4}");
            let fy = format!("{cy:.4}");
            let fz = format!("{cz:.4}");
            let path = out.join(format!("case.{fmt_name}"));
            let path_str = path.to_string_lossy().into_owned();
            run_blood_ok(
                &sb,
                "t13fmt",
                EXPORT_SCRIPT,
                &["--reset"],
                &[
                    ("sx", sx.as_str()),
                    ("sy", sy.as_str()),
                    ("sz", sz.as_str()),
                    ("x", fx.as_str()),
                    ("y", fy.as_str()),
                    ("z", fz.as_str()),
                    ("out", path_str.as_str()),
                ],
            )?;
            let center = [cx, cy, cz];
            let dims = [size, size, size];
            match fmt_name {
                "obj" => {
                    let mesh = read_obj(&path).map_err(|e| format!("P-BB-13-8: obj: {e:#}"))?;
                    check_trimesh(&mesh, center, dims, 1e-3)?;
                }
                "stl" => {
                    let mesh = read_stl(&path).map_err(|e| format!("P-BB-13-8: stl: {e:#}"))?;
                    check_trimesh(&mesh, center, dims, 1e-3)?;
                }
                "ply" => {
                    let mesh = parse_ply(&path)?;
                    check_trimesh(&mesh, center, dims, 1e-3)?;
                }
                _ => {
                    let mesh = parse_usda(&path)?;
                    check_trimesh(&mesh, center, dims, 1e-3)?;
                }
            }

            cli_ok(&sb, "t13fmtimp", "session.reset", &json!({}))?;
            let imported = cli_ok(&sb, "t13fmtimp", "asset.import", &json!({"path": path_str}))?;
            prop_assert!(
                imported["loaded_count"].as_u64().unwrap_or(0) >= 1,
                "P-BB-13-8: import loaded nothing for {fmt_name}"
            );
            let rows = cli_ok(
                &sb,
                "t13fmtimp",
                "scene.inspect",
                &json!({"type_filter": "MESH"}),
            )?;
            prop_assert_eq!(rows["objects"].as_array().map(Vec::len), Some(1));
            let name = rows["objects"][0]["name"]
                .as_str()
                .ok_or_else(|| "P-BB-13-8: missing mesh name".to_owned())?;
            let mesh = cli_ok(&sb, "t13fmtimp", "mesh.inspect", &json!({"object": name}))?;
            // The plain SDK OBJ writer stays Z-up while the rich importer reads
            // OBJ as Y-up, so its imported box is rotated: (x, y, z) -> (x, -z, y).
            let (want_center, want_dims) = if fmt_name == "obj" {
                ([cx, -cz, cy], [size, size, size])
            } else {
                (center, dims)
            };
            assert_mesh_matches(&mesh, want_center, want_dims, 1e-3)?;
            Ok(())
        },
    )
    .check();
}

/// P-BB-13-10: shrinkable PBT over invalid export parameter combinations:
/// every case must fail with its documented error code and fix_hint, write no
/// output or staging file, and leave the directory untouched.
#[test]
fn p_bb_13_10_invalid_export_property() {
    let sb = Sandbox::new("t13-val-pbt").unwrap();
    run_blood_ok(&sb, "t13v", BOX_SCRIPT, &[], &[]).unwrap();
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();

    bb_property(
        "P-BB-13-10",
        8,
        gens::tuple((
            gens::constant_from(vec![
                "both",
                "missing",
                "inverted",
                "range_noanim",
                "stl_anim",
                "bad_compression",
                "usd_anim",
                "budget",
                "format_mismatch",
                "bad_budget",
            ]),
            gens::alphanumeric().min_len(1).max_len(6),
        )),
        |_cx, (kind, suffix)| -> Result<(), String> {
            let (ext, expected, mut params) = match kind {
                "both" => (
                    "glb",
                    "VALIDATION_ERROR",
                    json!({"path": "", "objects": ["Box"], "selected_only": true}),
                ),
                "missing" => (
                    "glb",
                    "NOT_FOUND",
                    json!({"path": "", "objects": ["Nope"]}),
                ),
                "inverted" => (
                    "glb",
                    "VALIDATION_ERROR",
                    json!({"path": "", "frame_start": 4, "frame_end": 1}),
                ),
                "range_noanim" => (
                    "glb",
                    "VALIDATION_ERROR",
                    json!({"path": "", "frame_start": 0, "frame_end": 2, "export_animations": false}),
                ),
                "stl_anim" => (
                    "stl",
                    "VALIDATION_ERROR",
                    json!({"path": "", "export_animations": true}),
                ),
                "bad_compression" => (
                    "obj",
                    "VALIDATION_ERROR",
                    json!({"path": "", "gltf_compression": "draco"}),
                ),
                "usd_anim" => (
                    "usda",
                    "INVALID_STATE",
                    json!({"path": "", "frame_start": 0, "frame_end": 2}),
                ),
                "budget" => (
                    "glb",
                    "VALIDATION_ERROR",
                    json!({"path": "", "budget": {"triangles": 1}}),
                ),
                "bad_budget" => (
                    "glb",
                    "VALIDATION_ERROR",
                    json!({"path": "", "budget": {"triangles": 0}}),
                ),
                _ => (
                    "glb",
                    "VALIDATION_ERROR",
                    json!({"path": "", "format": "FBX"}),
                ),
            };
            let path = out.join(format!("{suffix}.{ext}"));
            params["path"] = json!(path.to_string_lossy());
            let (code, env) = cli_error(&sb, "t13v", "asset.export", &params)?;
            prop_assert_eq!(code.as_str(), expected);
            prop_assert!(
                !env.pointer("/error/fix_hint")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .is_empty(),
                "P-BB-13-10: missing fix_hint for {kind}: {env}"
            );
            prop_assert!(!path.exists(), "P-BB-13-10: {kind} wrote {}", path.display());
            prop_assert!(
                hidden_temp(&out).is_empty(),
                "P-BB-13-10: {kind} left staging files"
            );
            Ok(())
        },
    )
    .check();
}

/// P-BB-13-10: export validation matrix (selection conflicts, unknown objects,
/// frame ranges, STL/USD animation, compression, budgets with details, format
/// mismatch, unknown extensions) preserves scene state and writes nothing;
/// object selection and multi-frame OBJ sequences succeed with valid output.
#[test]
fn p_bb_13_10_export_validation_options_and_obj_sequence() {
    let sb = Sandbox::new("t13-validate").unwrap();
    run_blood_ok(&sb, "t13val", BOX_SCRIPT, &[], &[]).unwrap();
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();
    let before_scene = cli_ok(&sb, "t13val", "scene.inspect", &json!({"detail": true})).unwrap();
    let before_info = cli_ok(&sb, "t13val", "session.info", &json!({})).unwrap();
    let before_producer = before_info["producer_generation"].as_u64();
    let before_dirty = before_info["dirty"].as_bool();

    let invalid = |name: &str, params: Value, expected: &str, expect_violations: bool| {
        let (code, env) = cli_error(&sb, "t13val", "asset.export", &params).unwrap_or_else(|e| {
            panic!("P-BB-13-10: {name}: {e}");
        });
        assert_eq!(code, expected, "P-BB-13-10: {name}: {env}");
        assert!(
            !env.pointer("/error/fix_hint")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .is_empty(),
            "P-BB-13-10: {name} missing fix_hint: {env}"
        );
        if expect_violations {
            let violations = env
                .pointer("/error/details/violations")
                .and_then(Value::as_array)
                .unwrap_or_else(|| panic!("P-BB-13-10: {name}: missing violations: {env}"));
            assert!(!violations.is_empty());
            assert_eq!(violations[0]["limit"].as_str(), Some("triangles"));
            assert_eq!(violations[0]["max"].as_u64(), Some(11));
            assert_eq!(violations[0]["actual"].as_u64(), Some(12));
        }
    };

    invalid(
        "both",
        json!({"path": out.join("both.glb").to_string_lossy(), "objects": ["Box"], "selected_only": true}),
        "VALIDATION_ERROR",
        false,
    );
    invalid(
        "missing",
        json!({"path": out.join("missing.glb").to_string_lossy(), "objects": ["Nope"]}),
        "NOT_FOUND",
        false,
    );
    invalid(
        "inverted",
        json!({"path": out.join("inverted.glb").to_string_lossy(), "frame_start": 5, "frame_end": 2}),
        "VALIDATION_ERROR",
        false,
    );
    invalid(
        "range_noanim",
        json!({"path": out.join("range_noanim.glb").to_string_lossy(), "frame_start": 0, "frame_end": 2, "export_animations": false}),
        "VALIDATION_ERROR",
        false,
    );
    invalid(
        "stl_anim",
        json!({"path": out.join("stl_anim.stl").to_string_lossy(), "export_animations": true}),
        "VALIDATION_ERROR",
        false,
    );
    invalid(
        "usd_anim",
        json!({"path": out.join("usd_anim.usda").to_string_lossy(), "frame_start": 0, "frame_end": 2}),
        "INVALID_STATE",
        false,
    );
    invalid(
        "usd_modifiers",
        json!({"path": out.join("usd_modifiers.usda").to_string_lossy(), "apply_modifiers": false}),
        "VALIDATION_ERROR",
        false,
    );
    invalid(
        "obj_draco",
        json!({"path": out.join("obj_draco.obj").to_string_lossy(), "gltf_compression": "draco"}),
        "VALIDATION_ERROR",
        false,
    );
    invalid(
        "obj_budget",
        json!({"path": out.join("obj_budget.obj").to_string_lossy(), "budget": {"triangles": 1}}),
        "VALIDATION_ERROR",
        false,
    );
    invalid(
        "budget",
        json!({"path": out.join("budget.glb").to_string_lossy(), "budget": {"triangles": 11}}),
        "VALIDATION_ERROR",
        true,
    );
    invalid(
        "mismatch",
        json!({"path": out.join("mismatch.glb").to_string_lossy(), "format": "FBX"}),
        "VALIDATION_ERROR",
        false,
    );
    invalid(
        "unknown_ext",
        json!({"path": out.join("unknown.mesh").to_string_lossy()}),
        "VALIDATION_ERROR",
        false,
    );
    invalid(
        "bad_compression",
        json!({"path": out.join("bad_comp.glb").to_string_lossy(), "gltf_compression": "lz4"}),
        "VALIDATION_ERROR",
        false,
    );

    assert!(
        list_dir(&out).is_empty(),
        "P-BB-13-10: failed exports wrote files"
    );
    assert!(
        hidden_temp(&out).is_empty(),
        "P-BB-13-10: staging leftovers"
    );
    let after_scene = cli_ok(&sb, "t13val", "scene.inspect", &json!({"detail": true})).unwrap();
    assert_eq!(before_scene, after_scene, "P-BB-13-10: scene changed");
    let after_info = cli_ok(&sb, "t13val", "session.info", &json!({})).unwrap();
    assert_eq!(after_info["producer_generation"].as_u64(), before_producer);
    assert_eq!(after_info["dirty"].as_bool(), before_dirty);

    let only = out.join("only.glb");
    let selected = cli_ok(
        &sb,
        "t13val",
        "asset.export",
        &json!({"path": only.to_string_lossy(), "objects": ["Box"]}),
    )
    .unwrap();
    assert_eq!(selected["objects"], json!(["Box"]));
    assert_eq!(selected["format"].as_str(), Some("glb"));
    let info = read_glb(&only).unwrap();
    assert_eq!(info.node_names(), vec!["Box".to_owned()]);

    let seq_dir = out.join("seq");
    let seq_obj = seq_dir.join("board.obj");
    let seq = cli_ok(
        &sb,
        "t13val",
        "asset.export",
        &json!({"path": seq_obj.to_string_lossy(), "frame_start": 0, "frame_end": 2}),
    )
    .unwrap();
    assert_eq!(seq["format"].as_str(), Some("obj"));
    let files = seq["files"].as_array().cloned().unwrap_or_default();
    assert_eq!(files.len(), 3, "P-BB-13-10: OBJ sequence frame count");
    let mut sum_bytes = 0u64;
    for (i, file) in files.iter().enumerate() {
        let path = Path::new(file.as_str().expect("sequence path"));
        let text = fs::read_to_string(path).unwrap();
        assert!(
            text.starts_with("# Baku OBJ"),
            "P-BB-13-10: frame {i} header"
        );
        sum_bytes += fs::metadata(path).unwrap().len();
        let mtl = seq_dir.join(format!("board_{i:04}.mtl"));
        assert!(mtl.is_file(), "P-BB-13-10: missing sidecar {mtl:?}");
        assert!(fs::read_to_string(&mtl).unwrap().contains("newmtl Red"));
    }
    assert_eq!(seq["bytes"].as_u64(), Some(sum_bytes));
    assert_eq!(hidden_temp(&seq_dir), Vec::<String>::new());
}

/// P-BB-13-11: the Blood SDK asset boundary: s.export_asset writes a valid GLB,
/// s.import_glb loads it into a fresh session, malformed imports fail
/// transactionally with SCRIPT_ERROR and rollback, and unsupported export
/// extensions fail cleanly without writing files.
#[test]
fn p_bb_13_11_blood_sdk_export_asset_and_import_glb() {
    let sb = Sandbox::new("t13-sdk").unwrap();
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();

    let src = out.join("src.glb");
    let src_str = src.to_string_lossy().into_owned();
    run_blood_ok(
        &sb,
        "t13sdk1",
        EXPORT_SCRIPT,
        &[],
        &[("out", src_str.as_str())],
    )
    .unwrap();
    let info = read_glb(&src).unwrap();
    assert_eq!(info.version, 2);
    let mut total_tris = 0usize;
    for idx in 0..info.mesh_count() {
        total_tris += info.extract_mesh(idx).unwrap().indices.len();
    }
    assert_eq!(total_tris, 12, "P-BB-13-11: s.export_asset glb triangles");

    let src_str2 = src.to_string_lossy().into_owned();
    run_blood_ok(
        &sb,
        "t13sdk2",
        IMPORT_GLB_SCRIPT,
        &[],
        &[("path", src_str2.as_str())],
    )
    .unwrap();
    let mesh = cli_ok(&sb, "t13sdk2", "mesh.inspect", &json!({"object": "Box"})).unwrap();
    assert_mesh_matches(&mesh, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-3).unwrap();

    // Malformed GLB: s.import_glb fails with a structured SCRIPT_ERROR and the
    // session transaction rolls back cleanly.
    cli_ok(&sb, "t13sdk3", "session.reset", &json!({})).unwrap();
    let clean_scene = cli_ok(&sb, "t13sdk3", "scene.inspect", &json!({"detail": true})).unwrap();
    let trunc = sb
        .write_file("bad/trunc.glb", &fs::read(&src).unwrap()[..12])
        .unwrap();
    let trunc_str = trunc.to_string_lossy().into_owned();
    let failed = sb
        .run_blood_args(
            "t13sdk3",
            IMPORT_GLB_SCRIPT,
            &["--no-qa"],
            &[("path", trunc_str.as_str())],
        )
        .unwrap();
    failed.assert_err("P-BB-13-11");
    failed.assert_no_panic("P-BB-13-11");
    assert_eq!(
        failed.err_code().as_deref(),
        Some("SCRIPT_ERROR"),
        "P-BB-13-11: {}",
        failed.summary()
    );
    let env = failed.err_json().unwrap();
    assert!(
        !env.pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .is_empty()
    );
    let after_scene = cli_ok(&sb, "t13sdk3", "scene.inspect", &json!({"detail": true})).unwrap();
    assert_eq!(
        clean_scene, after_scene,
        "P-BB-13-11: failed Blood import left edits"
    );

    let bad_ext = sb
        .run_blood_args(
            "t13sdk4",
            EXPORT_SCRIPT,
            &["--no-qa"],
            &[("out", "out/unsupported.xyz")],
        )
        .unwrap();
    bad_ext.assert_err("P-BB-13-11");
    bad_ext.assert_no_panic("P-BB-13-11");
    assert_eq!(
        bad_ext.err_code().as_deref(),
        Some("SCRIPT_ERROR"),
        "P-BB-13-11: {}",
        bad_ext.summary()
    );
    let env = bad_ext.err_json().unwrap();
    assert!(
        !env.pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .is_empty()
    );
    assert!(!sb.path("out/unsupported.xyz").exists());
    assert!(!out.join("unsupported.xyz").exists());
}
