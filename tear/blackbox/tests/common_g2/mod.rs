//! Shared helpers for the Group 2 deep black-box suites (`t06`, `t07`, `t08`,
//! `t09`, `t10`, `t13`). Zero internal Baku crate dependencies; uses
//! bounded readiness polling instead of fixed sleeps.
#![allow(dead_code)]

use ba_tear_bb::oracles::{
    ExrChannelStats, ExrInfo, GlbInfo, ImageStats, TriMesh, read_exr, read_glb, read_image,
    read_obj,
};
use ba_tear_bb::{CmdOut, Daemon, Sandbox, wait_until};
use glam::{DMat4, DVec3};
use image::RgbaImage;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Format a finite float without `-0.0` and without scientific notation so
/// `baku.arg_f32` parses it deterministically.
pub fn fmt_f64(value: f64) -> String {
    let mut s = format!("{value:.6}");
    while s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.push('0');
    }
    if s == "-0.0" {
        "0.0".to_owned()
    } else {
        s
    }
}

pub fn arg_f(key: &str, value: f64) -> (String, String) {
    (key.to_owned(), fmt_f64(value))
}

pub fn arg_s(key: &str, value: &str) -> (String, String) {
    (key.to_owned(), value.to_owned())
}

pub fn arg_u(key: &str, value: u32) -> (String, String) {
    (key.to_owned(), value.to_string())
}

pub fn arg_i(key: &str, value: i32) -> (String, String) {
    (key.to_owned(), value.to_string())
}

pub fn arg_b(key: &str, value: bool) -> (String, String) {
    (key.to_owned(), if value { "true" } else { "false" }.to_owned())
}

pub fn run_blood(
    sb: &Sandbox,
    session: &str,
    script: &str,
    reset: bool,
    args: &[(String, String)],
    prop: &str,
) -> Value {
    let out = run_blood_raw(sb, session, script, reset, &[], args);
    out.assert_ok(prop);
    out.assert_no_panic(prop);
    out.assert_no_legacy_error_codes(prop);
    out.result()
        .unwrap_or_else(|e| panic!("{prop}: ba run result not JSON: {e:#}\n{}", out.summary()))
}

pub fn run_blood_raw(
    sb: &Sandbox,
    session: &str,
    script: &str,
    reset: bool,
    extra: &[&str],
    args: &[(String, String)],
) -> CmdOut {
    let root = sb.work_dir.to_string_lossy().into_owned();
    let mut flags: Vec<&str> = vec!["--root", &root];
    if reset {
        flags.push("--reset");
    }
    flags.extend_from_slice(extra);
    let refs: Vec<(&str, &str)> = args.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    sb.run_blood_args(session, script, &flags, &refs)
        .unwrap_or_else(|e| panic!("spawn ba run: {e:#}"))
}

pub fn run_blood_err(
    sb: &Sandbox,
    session: &str,
    script: &str,
    reset: bool,
    args: &[(String, String)],
    prop: &str,
) -> CmdOut {
    let out = run_blood_raw(sb, session, script, reset, &[], args);
    out.assert_err(prop);
    out.assert_no_panic(prop);
    out.assert_no_legacy_error_codes(prop);
    out
}

pub fn blood_stdout(result: &Value) -> &str {
    result.get("stdout").and_then(Value::as_str).unwrap_or("")
}

pub fn rpc_ok(sb: &Sandbox, session: &str, cmd: &str, params: Value, prop: &str) -> Value {
    let out = sb
        .ba_json(session, cmd, &params)
        .unwrap_or_else(|e| panic!("{prop}: spawn {cmd}: {e:#}"));
    out.assert_ok(prop);
    out.assert_no_panic(prop);
    out.assert_no_legacy_error_codes(prop);
    out.result()
        .unwrap_or_else(|e| panic!("{prop}: {cmd} result not JSON: {e:#}\n{}", out.summary()))
}

pub fn rpc_err(sb: &Sandbox, session: &str, cmd: &str, params: Value, prop: &str) -> CmdOut {
    let out = sb
        .ba_json(session, cmd, &params)
        .unwrap_or_else(|e| panic!("{prop}: spawn {cmd}: {e:#}"));
    out.assert_err(prop);
    out.assert_no_panic(prop);
    out.assert_no_legacy_error_codes(prop);
    out
}

pub fn rpc_err_code(
    sb: &Sandbox,
    session: &str,
    cmd: &str,
    params: Value,
    expected_code: &str,
    prop: &str,
) -> CmdOut {
    let out = rpc_err(sb, session, cmd, params, prop);
    assert_eq!(
        out.err_code().as_deref(),
        Some(expected_code),
        "{prop}: {cmd}: expected error code {expected_code}\n{}",
        out.summary()
    );
    out
}

pub fn reset_scene(sb: &Sandbox, session: &str, prop: &str) {
    let _ = rpc_ok(sb, session, "session.reset", json!({}), prop);
}

pub fn assert_daemon_alive(sb: &Sandbox, session: &str, prop: &str) {
    let _ = rpc_ok(sb, session, "session.ping", json!({}), prop);
}

pub fn json_num(value: &Value) -> f64 {
    value.as_f64().unwrap_or(f64::NAN)
}

pub fn json_vec3(value: &Value) -> [f64; 3] {
    let Some(items) = value.as_array() else {
        return [f64::NAN; 3];
    };
    [
        items.first().map_or(f64::NAN, json_num),
        items.get(1).map_or(f64::NAN, json_num),
        items.get(2).map_or(f64::NAN, json_num),
    ]
}

/// Parse a row-major `4x4` JSON array (`rows[r][c]`) into a `glam::DMat4`.
pub fn json_mat4_row_major(prop: &str, what: &str, value: &Value) -> DMat4 {
    let rows = value
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: expected 4x4 array, got {value}"));
    assert_eq!(rows.len(), 4, "{prop}: {what}: expected 4 rows");
    let mut cols = [[0.0f64; 4]; 4];
    for (r, row) in rows.iter().enumerate() {
        let cells = row
            .as_array()
            .unwrap_or_else(|| panic!("{prop}: {what}: row {r} not array: {row}"));
        assert_eq!(cells.len(), 4, "{prop}: {what}: row {r} expected 4 cols");
        for (c, cell) in cells.iter().enumerate() {
            let v = json_num(cell);
            assert!(v.is_finite(), "{prop}: {what}[{r}][{c}] not finite: {cell}");
            cols[c][r] = v;
        }
    }
    DMat4::from_cols_array_2d(&cols)
}

pub fn near(prop: &str, what: &str, got: f64, want: f64, tol: f64) {
    assert!(
        got.is_finite() && (got - want).abs() <= tol,
        "{prop}: {what}: got {got}, want {want} (diff {}, tol {tol})",
        (got - want).abs()
    );
}

pub fn near_rel(prop: &str, what: &str, got: f64, want: f64, rel: f64, abs_floor: f64) {
    near(prop, what, got, want, (want.abs() * rel).max(abs_floor));
}

pub fn vec3_near(prop: &str, what: &str, got: [f64; 3], want: [f64; 3], tol: f64) {
    for axis in 0..3 {
        near(prop, &format!("{what}[{axis}]"), got[axis], want[axis], tol);
    }
}

pub fn dmat4_near(prop: &str, what: &str, got: &DMat4, want: &DMat4, tol: f64) {
    let gc = got.to_cols_array_2d();
    let wc = want.to_cols_array_2d();
    for r in 0..4 {
        for c in 0..4 {
            near(prop, &format!("{what}[{r}][{c}]"), gc[c][r], wc[c][r], tol);
        }
    }
}

/// Blender/Baku local TRS matrix for XYZ Euler radians: `T * Rz * Ry * Rx * S`.
pub fn local_trs_dmat4(loc: [f64; 3], rot_xyz: [f64; 3], scale: [f64; 3]) -> DMat4 {
    DMat4::from_translation(DVec3::from_array(loc))
        * DMat4::from_rotation_z(rot_xyz[2])
        * DMat4::from_rotation_y(rot_xyz[1])
        * DMat4::from_rotation_x(rot_xyz[0])
        * DMat4::from_scale(DVec3::from_array(scale))
}

pub fn world_aabb_dmat4(
    local_min: [f64; 3],
    local_max: [f64; 3],
    matrix: &DMat4,
) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for mask in 0..8u8 {
        let corner = DVec3::new(
            if mask & 1 != 0 { local_max[0] } else { local_min[0] },
            if mask & 2 != 0 { local_max[1] } else { local_min[1] },
            if mask & 4 != 0 { local_max[2] } else { local_min[2] },
        );
        let p = matrix.transform_point3(corner);
        for (axis, v) in [p.x, p.y, p.z].into_iter().enumerate() {
            lo[axis] = lo[axis].min(v);
            hi[axis] = hi[axis].max(v);
        }
    }
    (lo, hi)
}

pub fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

pub fn inspect_mesh(sb: &Sandbox, session: &str, name: &str, prop: &str) -> Value {
    rpc_ok(sb, session, "mesh.inspect", json!({ "object": name }), prop)
}

pub fn inspect_object(sb: &Sandbox, session: &str, name: &str, prop: &str) -> Value {
    rpc_ok(
        sb,
        session,
        "scene.object_inspect",
        json!({ "name": name }),
        prop,
    )
}

pub fn scene_names(sb: &Sandbox, session: &str, prop: &str) -> Vec<String> {
    let detail = rpc_ok(sb, session, "scene.inspect", json!({ "detail": true }), prop);
    detail["objects"]
        .as_array()
        .map(|rows| {
            rows.iter()
                .filter_map(|r| r["name"].as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

pub fn find_object<'a>(objects: &'a Value, name: &str) -> &'a Value {
    objects
        .as_array()
        .and_then(|rows| rows.iter().find(|r| r["name"].as_str() == Some(name)))
        .unwrap_or_else(|| panic!("object '{name}' missing in {objects}"))
}

pub fn frame_row(result: &Value, frame: i64) -> &Value {
    result["frames"]
        .as_array()
        .and_then(|rows| rows.iter().find(|r| r["frame"].as_i64() == Some(frame)))
        .unwrap_or_else(|| panic!("frame row {frame} missing in {result}"))
}

pub fn find_bone<'a>(rig_row: &'a Value, name: &str) -> &'a Value {
    rig_row["bones"]
        .as_array()
        .and_then(|bones| bones.iter().find(|b| b["name"].as_str() == Some(name)))
        .unwrap_or_else(|| panic!("bone '{name}' missing in {rig_row}"))
}

pub fn assert_closed_inspect(prop: &str, what: &str, v: &Value) {
    assert_eq!(
        v["watertight"].as_bool(),
        Some(true),
        "{prop}: {what}: not watertight: {v}"
    );
    assert_eq!(
        v["boundary_edges"].as_u64(),
        Some(0),
        "{prop}: {what}: boundary edges: {v}"
    );
    assert_eq!(
        v["non_manifold_edges"].as_u64(),
        Some(0),
        "{prop}: {what}: non-manifold edges: {v}"
    );
    let vol = json_num(&v["signed_volume"]);
    assert!(
        vol.is_finite() && vol > 0.0,
        "{prop}: {what}: non-positive signed_volume {vol}: {v}"
    );
}

pub fn bounds_near_inspect(
    prop: &str,
    what: &str,
    v: &Value,
    want_min: [f64; 3],
    want_max: [f64; 3],
    tol: f64,
) {
    vec3_near(
        prop,
        &format!("{what}.bbox.min"),
        json_vec3(&v["bbox"]["min"]),
        want_min,
        tol,
    );
    vec3_near(
        prop,
        &format!("{what}.bbox.max"),
        json_vec3(&v["bbox"]["max"]),
        want_max,
        tol,
    );
}

/// Compute `(V, E, F, V - E + F)` over the referenced vertices and undirected
/// edges of a `TriMesh` (call `mesh.welded(eps)` first for split-seam exports).
pub fn euler_characteristic(mesh: &TriMesh) -> (usize, usize, usize, i64) {
    let mut verts = HashSet::new();
    let mut edges = HashSet::new();
    for &[a, b, c] in &mesh.indices {
        verts.insert(a);
        verts.insert(b);
        verts.insert(c);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            edges.insert(if u < v { (u, v) } else { (v, u) });
        }
    }
    let v = verts.len();
    let e = edges.len();
    let f = mesh.indices.len();
    let chi = v as i64 - e as i64 + f as i64;
    (v, e, f, chi)
}

/// Maximum nearest-neighbor distance between each point and its reflection
/// across the coordinate plane `p[axis] = 0`.
pub fn symmetry_error(positions: &[[f64; 3]], axis: usize) -> f64 {
    assert!(axis < 3, "axis must be 0, 1, or 2");
    if positions.is_empty() {
        return 0.0;
    }
    let mut worst = 0.0f64;
    for &p in positions {
        let mut m = p;
        m[axis] = -m[axis];
        let best = positions
            .iter()
            .map(|&q| dist3(m, q))
            .fold(f64::INFINITY, f64::min);
        worst = worst.max(best);
    }
    worst
}

pub fn export_obj_mesh(
    sb: &Sandbox,
    session: &str,
    objects: &[&str],
    rel_path: &str,
    apply_modifiers: bool,
    prop: &str,
) -> TriMesh {
    let path = sb.path(rel_path);
    let _ = rpc_ok(
        sb,
        session,
        "asset.export",
        json!({
            "path": path,
            "objects": objects,
            "apply_modifiers": apply_modifiers,
            "export_animations": false,
        }),
        prop,
    );
    read_obj(&path).unwrap_or_else(|e| panic!("{prop}: read_obj {}: {e:#}", path.display()))
}

pub fn export_glb_info(
    sb: &Sandbox,
    session: &str,
    objects: &[&str],
    rel_path: &str,
    apply_modifiers: bool,
    prop: &str,
) -> GlbInfo {
    let path = sb.path(rel_path);
    let _ = rpc_ok(
        sb,
        session,
        "asset.export",
        json!({
            "path": path,
            "objects": objects,
            "apply_modifiers": apply_modifiers,
            "export_animations": false,
        }),
        prop,
    );
    read_glb(&path).unwrap_or_else(|e| panic!("{prop}: read_glb {}: {e:#}", path.display()))
}

/// Write a minimal valid glTF 2.0 `.glb` containing a single-joint skin named
/// `Rig` (plus `RigSeedMesh`), suitable for `s.import_glb(seed)?` followed by
/// `s.armature_put(s.object("Rig")?, [...])?`.
pub fn write_rig_seed_glb(sb: &Sandbox, rel_name: &str) -> PathBuf {
    let mut bin: Vec<u8> = [0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    bin.extend([0u8; 12]);
    for _ in 0..3 {
        bin.extend([1f32, 0.0, 0.0, 0.0].into_iter().flat_map(f32::to_le_bytes));
    }
    bin.extend([0f32, 0.0, 1.0, 0.0, 0.0, 1.0].into_iter().flat_map(f32::to_le_bytes));
    let mut doc = serde_json::to_vec(&json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "Joint"},
            {"name": "RigSeedMesh", "mesh": 0, "skin": 0}
        ],
        "skins": [{"name": "Rig", "joints": [0]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 12},
            {"buffer": 0, "byteOffset": 48, "byteLength": 48},
            {"buffer": 0, "byteOffset": 96, "byteLength": 24}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"}
        ],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2, "TEXCOORD_0": 3}
            }]
        }]
    }))
    .expect("encode rig seed glb json");
    doc.resize(doc.len().next_multiple_of(4), b' ');
    let mut bytes = b"glTF".to_vec();
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(((28 + doc.len() + bin.len()) as u32).to_le_bytes());
    for (tag, chunk) in [(b"JSON", doc), (b"BIN\0", bin)] {
        bytes.extend((chunk.len() as u32).to_le_bytes());
        bytes.extend(tag);
        bytes.extend(chunk);
    }
    sb.write_file(rel_name, bytes).expect("write rig seed glb")
}

pub fn render_workbench_png(
    sb: &Sandbox,
    session: &str,
    rel_path: &str,
    frame: i64,
    width: u32,
    height: u32,
    prop: &str,
) -> (Value, ImageStats) {
    // In GPU-free daemon sessions (`BAKU_GPU=0`), `render.frame` with
    // `preset: "workbench"` is rejected by `admit_render`, whereas the Blood
    // `Scene.render` WORKBENCH CPU path runs the native CPU preview rasterizer
    // (same mechanism as `t12_rendering`).
    const WB_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let w = baku.arg_u32("w", 64u32)
    let h = baku.arg_u32("h", 48u32)
    let f = baku.arg_u32("f", 0u32)
    let out = baku.arg_str("out", "wb.png")
    s.frame(f)?
    s.render(baku.Film { width: w, height: h, samples: 1u32, device: "CPU", engine: "WORKBENCH" }, out, f)?
}
"#;
    assert!(frame >= 0, "{prop}: render_workbench_png requires frame >= 0, got {frame}");
    let path = sb.path(rel_path);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir workbench output parent");
    }
    let path_s = path.to_string_lossy().into_owned();
    let args = [
        arg_u("w", width),
        arg_u("h", height),
        arg_u("f", frame as u32),
        arg_s("out", &path_s),
    ];
    let out = run_blood_raw(sb, session, WB_SCRIPT, false, &["--no-qa"], &args);
    out.assert_ok(prop);
    out.assert_no_panic(prop);
    out.assert_no_legacy_error_codes(prop);
    let res = out
        .result()
        .unwrap_or_else(|e| panic!("{prop}: workbench render result not JSON: {e:#}\n{}", out.summary()));
    let img = read_image(&path)
        .unwrap_or_else(|e| panic!("{prop}: read_image {}: {e:#}", path.display()));
    (res, img)
}

#[allow(clippy::too_many_arguments)]
pub fn render_cycles_png(
    sb: &Sandbox,
    session: &str,
    rel_path: &str,
    frame: i64,
    width: u32,
    height: u32,
    samples: u32,
    prop: &str,
) -> (Value, ImageStats) {
    let path = sb.path(rel_path);
    let res = rpc_ok(
        sb,
        session,
        "render.frame",
        json!({
            "frame": frame,
            "path": path,
            "engine": "CYCLES",
            "device": "CPU",
            "file_format": "PNG",
            "width": width,
            "height": height,
            "samples": samples,
            "denoise": false,
            "strict_warnings": false,
            "attach": "none",
        }),
        prop,
    );
    let img = read_image(&path)
        .unwrap_or_else(|e| panic!("{prop}: read_image {}: {e:#}", path.display()));
    (res, img)
}

#[allow(clippy::too_many_arguments)]
pub fn render_cycles_exr(
    sb: &Sandbox,
    session: &str,
    rel_path: &str,
    frame: i64,
    width: u32,
    height: u32,
    samples: u32,
    prop: &str,
) -> (Value, ExrInfo) {
    let path = sb.path(rel_path);
    let res = rpc_ok(
        sb,
        session,
        "render.frame",
        json!({
            "frame": frame,
            "path": path,
            "engine": "CYCLES",
            "device": "CPU",
            "file_format": "OPEN_EXR",
            "width": width,
            "height": height,
            "samples": samples,
            "denoise": false,
            "strict_warnings": false,
            "attach": "none",
        }),
        prop,
    );
    let info =
        read_exr(&path).unwrap_or_else(|e| panic!("{prop}: read_exr {}: {e:#}", path.display()));
    assert_exr_finite(&info, prop);
    (res, info)
}

pub fn exr_channel<'a>(info: &'a ExrInfo, leaf: &str) -> &'a ExrChannelStats {
    info.channels
        .get(leaf)
        .or_else(|| {
            info.channels
                .iter()
                .find(|(name, _)| name.ends_with(&format!(".{leaf}")))
                .map(|(_, ch)| ch)
        })
        .unwrap_or_else(|| {
            let keys: Vec<&String> = info.channels.keys().collect();
            panic!("EXR missing channel '{leaf}'; available: {keys:?}")
        })
}

pub fn assert_exr_finite(info: &ExrInfo, prop: &str) {
    for (name, ch) in &info.channels {
        assert_eq!(ch.nan_count, 0, "{prop}: NaN in EXR channel {name}");
        assert_eq!(ch.inf_count, 0, "{prop}: Inf in EXR channel {name}");
    }
}

pub fn exr_rgb_pixel(info: &ExrInfo, x: usize, y: usize) -> [f64; 3] {
    assert!(x < info.width && y < info.height, "EXR pixel ({x},{y}) OOB");
    let idx = y * info.width + x;
    [
        f64::from(exr_channel(info, "R").samples[idx]),
        f64::from(exr_channel(info, "G").samples[idx]),
        f64::from(exr_channel(info, "B").samples[idx]),
    ]
}

pub fn exr_rgb_mean(info: &ExrInfo) -> [f64; 3] {
    [
        exr_channel(info, "R").mean,
        exr_channel(info, "G").mean,
        exr_channel(info, "B").mean,
    ]
}

pub fn exr_rgb_roi_mean(info: &ExrInfo, x0: usize, y0: usize, x1: usize, y1: usize) -> [f64; 3] {
    assert!(x0 < x1 && x1 <= info.width && y0 < y1 && y1 <= info.height);
    let r = &exr_channel(info, "R").samples;
    let g = &exr_channel(info, "G").samples;
    let b = &exr_channel(info, "B").samples;
    let mut sum = [0.0f64; 3];
    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = y * info.width + x;
            sum[0] += f64::from(r[idx]);
            sum[1] += f64::from(g[idx]);
            sum[2] += f64::from(b[idx]);
            count += 1;
        }
    }
    let denom = count as f64;
    [sum[0] / denom, sum[1] / denom, sum[2] / denom]
}

pub fn exr_rgb_stddev(info: &ExrInfo) -> [f64; 3] {
    let mean = exr_rgb_mean(info);
    let mut out = [0.0f64; 3];
    for (i, leaf) in ["R", "G", "B"].into_iter().enumerate() {
        let samples = &exr_channel(info, leaf).samples;
        if samples.is_empty() {
            continue;
        }
        let var = samples
            .iter()
            .map(|&v| (f64::from(v) - mean[i]).powi(2))
            .sum::<f64>()
            / samples.len() as f64;
        out[i] = var.sqrt();
    }
    out
}

pub fn write_rgba_png(path: &Path, width: u32, height: u32, pixels: &[[u8; 4]]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir png parent");
    }
    let raw: Vec<u8> = pixels.iter().flatten().copied().collect();
    let img = RgbaImage::from_raw(width, height, raw).expect("rgba buffer length");
    img.save(path).expect("save rgba png");
}

pub fn park_data_dir(sb: &Sandbox, session: &str) -> PathBuf {
    sb.runtime_dir
        .join("sessions")
        .join("logical")
        .join(session)
}

pub fn park_manifest_path(sb: &Sandbox, session: &str) -> PathBuf {
    park_data_dir(sb, session).join("manifest.json")
}

/// Wait for an idle-parking daemon to exit and publish its checkpoint manifest.
pub fn wait_parked(sb: &Sandbox, session: &str, daemon: &mut Daemon, prop: &str) -> PathBuf {
    assert!(
        daemon.wait_exit(Duration::from_secs(25)),
        "{prop}: daemon did not park and exit; log:\n{}",
        daemon.log_text()
    );
    let manifest = park_manifest_path(sb, session);
    wait_until(
        Duration::from_secs(5),
        Duration::from_millis(20),
        "parked checkpoint manifest",
        || manifest.is_file(),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    manifest
}