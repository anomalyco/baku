//! T13D (roundtrip_deep) model-based test: black-box multi-object, hierarchy,
//! material and animated scene with multi-format round-trip export/import checks.
//!
//! Property: M-BB-13D-1 (deep import/export round-trip state machine, planted bug
//! mbb13d-corrupt-scale-or-skip-export).

use ba_tear_bb::oracles::{TriMesh, read_blend, read_fbx, read_glb, read_obj, read_stl};
use ba_tear_bb::{AppTest, Choice, Client, Ctx, Daemon, DaemonOpts, Sandbox, gpu_enabled, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "mbb13d-corrupt-scale-or-skip-export";
const PROP: &str = "M-BB-13D-1";
const SESSION: &str = "t13d";

const INIT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("MatA", baku.pbr(0.85, 0.2, 0.15, 0.1, 0.4))?
    let o = s.box("Box1", 1.5, 1.0, 2.0)?.at(0.75, -0.5, 0.25)?.rot(0.0, 0.0, 0.3926991)?.scale(1.0, 1.25, 0.75)?.mat(m)?
    let _ = o.key_loc(0u32, 0.75, -0.5, 0.25)?
    let _ = o.key_loc(12u32, 1.25, -0.25, 0.75)?
    s.frame(0u32)?
}
"#;

const ADD_ROOT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Box")
    let mat = baku.arg_str("mat", "Mat")
    let dx = baku.arg_f32("dx", 1.0)
    let dy = baku.arg_f32("dy", 1.0)
    let dz = baku.arg_f32("dz", 1.0)
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let rx = baku.arg_f32("rx", 0.0)
    let ry = baku.arg_f32("ry", 0.0)
    let rz = baku.arg_f32("rz", 0.0)
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let mr = baku.arg_f32("mr", 0.5)
    let mg = baku.arg_f32("mg", 0.5)
    let mb = baku.arg_f32("mb", 0.5)
    let met = baku.arg_f32("met", 0.0)
    let rough = baku.arg_f32("rough", 0.5)
    let m = s.material(mat, baku.pbr(mr, mg, mb, met, rough))?
    let o = s.box(name, dx, dy, dz)?.at(x, y, z)?.rot(rx, ry, rz)?.scale(sx, sy, sz)?.mat(m)?
    let _ = o
}
"#;

const ADD_CHILD_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Box")
    let mat = baku.arg_str("mat", "Mat")
    let parent = baku.arg_str("parent", "Box1")
    let dx = baku.arg_f32("dx", 1.0)
    let dy = baku.arg_f32("dy", 1.0)
    let dz = baku.arg_f32("dz", 1.0)
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let rx = baku.arg_f32("rx", 0.0)
    let ry = baku.arg_f32("ry", 0.0)
    let rz = baku.arg_f32("rz", 0.0)
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let mr = baku.arg_f32("mr", 0.5)
    let mg = baku.arg_f32("mg", 0.5)
    let mb = baku.arg_f32("mb", 0.5)
    let met = baku.arg_f32("met", 0.0)
    let rough = baku.arg_f32("rough", 0.5)
    let m = s.material(mat, baku.pbr(mr, mg, mb, met, rough))?
    let o = s.box(name, dx, dy, dz)?.at(x, y, z)?.rot(rx, ry, rz)?.scale(sx, sy, sz)?.mat(m)?
    let _ = o.parent(s.object(parent)?)?
}
"#;

const TRANSFORM_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Box")
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let o = s.object(name)?
    let _ = o.at(x, y, z)?.scale(sx, sy, sz)?
}
"#;

const DELETE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Box")
    let o = s.object(name)?
    s.object_remove(o)?
}
"#;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum Fmt {
    Glb,
    Obj,
    Stl,
    Ply,
    Usda,
    Fbx,
}

impl Fmt {
    fn ext(self) -> &'static str {
        match self {
            Self::Glb => "glb",
            Self::Obj => "obj",
            Self::Stl => "stl",
            Self::Ply => "ply",
            Self::Usda => "usda",
            Self::Fbx => "fbx",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Glb => "glb",
            Self::Obj => "obj",
            Self::Stl => "stl",
            Self::Ply => "ply",
            Self::Usda => "usd",
            Self::Fbx => "fbx",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    AddBox {
        d: i64,
        x: i64,
        y: i64,
        z: i64,
        rx: i64,
        ry: i64,
        rz: i64,
        sc: i64,
        parent: bool,
    },
    Transform {
        slot: i64,
        x: i64,
        y: i64,
        z: i64,
        sc: i64,
    },
    DeleteBox {
        slot: i64,
    },
    RoundtripBlend {
        compress: bool,
    },
    ExportOracle {
        format: Fmt,
    },
    CorruptImport {
        format: Fmt,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct BoxModel {
    name: String,
    dims: [f64; 3],
    pos: [f64; 3],
    rot: [f64; 3],
    scale: [f64; 3],
    material: String,
    parent: Option<usize>,
    keyed: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ExportRec {
    path: String,
    format: String,
    bytes: u64,
}

#[derive(Default, Serialize, Deserialize)]
struct St {
    boxes: Vec<BoxModel>,
    next_id: u32,
    last_export: Option<ExportRec>,
}

struct ModelApp {
    daemon: Daemon,
    _sb: Sandbox,
    cwd: String,
    work: PathBuf,
}

struct RoundtripDeepModel;

struct Expected {
    volume: f64,
    min: [f64; 3],
    max: [f64; 3],
    triangles: usize,
    boxes: usize,
    names: Vec<String>,
    materials: Vec<String>,
}

fn fnum(v: f64) -> String {
    let v = if v == 0.0 { 0.0 } else { v };
    format!("{v:.6}")
}

fn pos_from(x: i64, y: i64, z: i64) -> [f64; 3] {
    [
        x as f64 * 0.5 + 0.25,
        y as f64 * 0.5 + 0.25,
        z as f64 * 0.5 + 0.25,
    ]
}

fn dims_from(d: i64) -> [f64; 3] {
    let d = d as f64;
    [1.0 + d * 0.5, 0.5 + d * 0.25, 1.5 + d * 0.375]
}

fn scale_from(sc: i64) -> [f64; 3] {
    let base = sc.rem_euclid(5);
    [
        0.5 + (base % 5) as f64 * 0.25,
        0.5 + ((base + 1) % 5) as f64 * 0.25,
        0.5 + ((base + 2) % 5) as f64 * 0.25,
    ]
}

fn rot_from(r: i64) -> f64 {
    r as f64 * std::f64::consts::FRAC_PI_8
}

fn run_program(app: &ModelApp, code: &str, args: &[(&str, String)]) -> Result<Value, Failure> {
    let mut client = app.daemon.client()?;
    let encoded: Vec<String> = args.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let reply = client.call(
        "program.run",
        json!({
            "code": code,
            "cwd": app.cwd.as_str(),
            "args": encoded,
            "include_qa": false,
        }),
    )?;
    reply.expect_ok(&format!("{PROP}@program.run"))
}

fn rpc_ok(c: &mut Client, cmd: &str, params: Value) -> Result<Value, Failure> {
    let reply = c.call(cmd, params)?;
    reply.expect_ok(&format!("{PROP}@{cmd}"))
}

fn parse_world_matrix(value: &Value) -> Result<[[f64; 4]; 4], Failure> {
    let fail = |msg: String| Failure::assert(format!("{PROP}@world-matrix"), msg);
    let mut m = [[0.0; 4]; 4];
    let Some(rows) = value.as_array() else {
        return Err(fail(format!("world_matrix is not an array: {value}")));
    };
    if rows.len() == 4 && rows.iter().all(|r| r.as_array().is_some_and(|a| a.len() == 4)) {
        for (i, row) in rows.iter().enumerate() {
            let cells = row.as_array().ok_or_else(|| fail("row not array".into()))?;
            for (j, cell) in cells.iter().enumerate() {
                m[i][j] = cell
                    .as_f64()
                    .ok_or_else(|| fail(format!("world_matrix[{i}][{j}] not number: {cell}")))?;
            }
        }
    } else if rows.len() == 16 {
        for (idx, cell) in rows.iter().enumerate() {
            m[idx / 4][idx % 4] = cell
                .as_f64()
                .ok_or_else(|| fail(format!("world_matrix[{idx}] not number: {cell}")))?;
        }
    } else {
        return Err(fail(format!(
            "world_matrix has unexpected shape: {value}"
        )));
    }
    if !m.iter().flatten().all(|v| v.is_finite()) {
        return Err(fail(format!("world_matrix has non-finite cells: {value}")));
    }
    Ok(m)
}

fn fetch_world_matrices(c: &mut Client, state: &St) -> Result<Vec<[[f64; 4]; 4]>, Failure> {
    let mut out = Vec::with_capacity(state.boxes.len());
    for b in &state.boxes {
        let detail = rpc_ok(c, "scene.object_inspect", json!({"name": b.name}))?;
        out.push(parse_world_matrix(&detail["world_matrix"])?);
    }
    Ok(out)
}

fn apply_mat(m: &[[f64; 4]; 4], p: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

fn det3(m: &[[f64; 4]; 4]) -> f64 {
    let a = m[0][0];
    let b = m[0][1];
    let c = m[0][2];
    let d = m[1][0];
    let e = m[1][1];
    let f = m[1][2];
    let g = m[2][0];
    let h = m[2][1];
    let i = m[2][2];
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

fn local_scale_prod(scale: [f64; 3]) -> f64 {
    scale[0] * scale[1] * scale[2]
}

fn chain_scale_prod(state: &St, idx: usize) -> f64 {
    let mut prod = local_scale_prod(state.boxes[idx].scale);
    let mut parent = state.boxes[idx].parent;
    let mut depth = 0usize;
    while let Some(p) = parent {
        if p >= state.boxes.len() || depth > 8 {
            break;
        }
        prod *= local_scale_prod(state.boxes[p].scale);
        parent = state.boxes[p].parent;
        depth += 1;
    }
    prod
}

fn expected_total_volume(state: &St) -> f64 {
    state
        .boxes
        .iter()
        .enumerate()
        .map(|(i, b)| b.dims[0] * b.dims[1] * b.dims[2] * chain_scale_prod(state, i))
        .sum()
}

fn build_expected(state: &St, matrices: &[[[f64; 4]; 4]]) -> Result<Expected, Failure> {
    if matrices.len() != state.boxes.len() {
        return Err(Failure::assert(
            format!("{PROP}@expected"),
            format!(
                "world matrix count {} != boxes {}",
                matrices.len(),
                state.boxes.len()
            ),
        ));
    }
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for (box_idx, b) in state.boxes.iter().enumerate() {
        let m = &matrices[box_idx];
        let h = [b.dims[0] * 0.5, b.dims[1] * 0.5, b.dims[2] * 0.5];
        for &sx in &[-1.0_f64, 1.0] {
            for &sy in &[-1.0_f64, 1.0] {
                for &sz in &[-1.0_f64, 1.0] {
                    let w = apply_mat(m, [sx * h[0], sy * h[1], sz * h[2]]);
                    for ((mn, mx), val) in min.iter_mut().zip(max.iter_mut()).zip(w.iter()) {
                        *mn = mn.min(*val);
                        *mx = mx.max(*val);
                    }
                }
            }
        }
    }
    Ok(Expected {
        volume: expected_total_volume(state),
        min,
        max,
        triangles: state.boxes.len() * 12,
        boxes: state.boxes.len(),
        names: state.boxes.iter().map(|b| b.name.clone()).collect(),
        materials: state.boxes.iter().map(|b| b.material.clone()).collect(),
    })
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= tol
}

fn vec_close(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
    a.iter().zip(b.iter()).all(|(x, y)| close(*x, *y, tol))
}

fn assert_volume(tag: &str, got: f64, want: f64) -> Result<(), Failure> {
    let tol = 0.01 * want.abs().max(1.0);
    if !got.is_finite() || (got - want).abs() > tol {
        return Err(Failure::assert(
            format!("{PROP}@{tag}"),
            format!("signed volume {got} != expected {want} (tol {tol})"),
        ));
    }
    Ok(())
}

fn assert_bounds(
    tag: &str,
    got: Option<([f64; 3], [f64; 3])>,
    want_min: [f64; 3],
    want_max: [f64; 3],
) -> Result<(), Failure> {
    let Some((mn, mx)) = got else {
        return Err(Failure::assert(
            format!("{PROP}@{tag}"),
            "geometry has no bounds (empty positions)".to_owned(),
        ));
    };
    if !vec_close(mn, want_min, 0.01) || !vec_close(mx, want_max, 0.01) {
        return Err(Failure::assert(
            format!("{PROP}@{tag}"),
            format!("bounds {mn:?}..{mx:?} != expected {want_min:?}..{want_max:?}"),
        ));
    }
    Ok(())
}

fn assert_triangles(tag: &str, got: usize, want: usize) -> Result<(), Failure> {
    if got != want {
        return Err(Failure::assert(
            format!("{PROP}@{tag}"),
            format!("triangle count {got} != expected {want}"),
        ));
    }
    Ok(())
}

fn same_set(got: &[String], want: &[String]) -> bool {
    let g: BTreeSet<&str> = got.iter().map(String::as_str).collect();
    let w: BTreeSet<&str> = want.iter().map(String::as_str).collect();
    g == w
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
        for pair in ring[1..].windows(2) {
            out.indices
                .push([base + ring[0], base + pair[0], base + pair[1]]);
        }
        cursor += count;
    }
    points.clear();
    counts.clear();
    indices.clear();
    Ok(())
}

fn parse_usda(path: &Path) -> Result<(TriMesh, usize), String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("read USDA {}: {e}", path.display()))?;
    if !text.starts_with("#usda 1.0") {
        return Err("USDA: missing #usda 1.0 header".into());
    }
    let mut out = TriMesh::default();
    let mut points: Vec<[f64; 3]> = Vec::new();
    let mut counts: Vec<usize> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut mesh_count = 0usize;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("def Mesh \"") {
            if mesh_count > 0 {
                flush_usda_mesh(&mut points, &mut counts, &mut indices, &mut out)?;
            }
            mesh_count += 1;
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
    Ok((out, mesh_count))
}

fn verify_export_file(path: &Path, format: &str, exp: &Expected) -> Result<(), Failure> {
    let fail = |tag: &str, msg: String| Failure::assert(format!("{PROP}@{tag}"), msg);
    match format {
        "glb" => {
            let info = read_glb(path).map_err(|e| fail("glb-oracle", format!("{e:#}")))?;
            let mut triangles = 0usize;
            for idx in 0..info.mesh_count() {
                let mesh = info
                    .extract_mesh(idx)
                    .map_err(|e| fail("glb-mesh", format!("{e:#}")))?;
                if !mesh.all_finite() {
                    return Err(fail("glb-finite", "non-finite GLB geometry".into()));
                }
                triangles += mesh.indices.len();
            }
            assert_triangles("glb-triangles", triangles, exp.triangles)?;
            let nodes = info.node_names();
            if !exp.names.iter().all(|n| nodes.iter().any(|x| x == n)) {
                return Err(fail(
                    "glb-nodes",
                    format!("GLB nodes {nodes:?} missing expected names {:?}", exp.names),
                ));
            }
            let mats = info.material_names();
            if !same_set(&mats, &exp.materials) {
                return Err(fail(
                    "glb-materials",
                    format!("GLB materials {mats:?} != expected {:?}", exp.materials),
                ));
            }
            Ok(())
        }
        "obj" => {
            let mesh = read_obj(path).map_err(|e| fail("obj-oracle", format!("{e:#}")))?;
            assert_triangles("obj-triangles", mesh.indices.len(), exp.triangles)?;
            let positions: Vec<[f64; 3]> = mesh
                .positions
                .iter()
                .map(|p| [p[0], -p[2], p[1]])
                .collect();
            let zup = TriMesh {
                positions,
                normals: Vec::new(),
                indices: mesh.indices,
            };
            if !zup.all_finite() {
                return Err(fail("obj-finite", "non-finite OBJ geometry".into()));
            }
            assert_volume("obj-volume", zup.signed_volume(), exp.volume)?;
            assert_bounds("obj-bounds", zup.bounds(), exp.min, exp.max)?;
            Ok(())
        }
        "stl" => {
            let mesh = read_stl(path).map_err(|e| fail("stl-oracle", format!("{e:#}")))?;
            assert_triangles("stl-triangles", mesh.indices.len(), exp.triangles)?;
            if !mesh.all_finite() {
                return Err(fail("stl-finite", "non-finite STL geometry".into()));
            }
            assert_volume("stl-volume", mesh.signed_volume(), exp.volume)?;
            assert_bounds("stl-bounds", mesh.bounds(), exp.min, exp.max)?;
            Ok(())
        }
        "ply" => {
            let bytes = fs::read(path).map_err(|e| fail("ply-file", format!("{e}")))?;
            let header_len = bytes
                .windows(b"end_header".len())
                .position(|w| w == b"end_header")
                .ok_or_else(|| fail("ply-header", "PLY end_header missing".into()))?;
            let header = std::str::from_utf8(&bytes[..header_len])
                .map_err(|e| fail("ply-header", format!("PLY header: {e}")))?;
            let lines: Vec<&str> = header.lines().collect();
            if lines.first().map(|l| l.trim()) != Some("ply") {
                return Err(fail("ply-magic", "PLY magic missing".into()));
            }
            if !lines
                .iter()
                .any(|l| l.trim() == "format binary_little_endian 1.0")
            {
                return Err(fail("ply-format", "PLY format line missing".into()));
            }
            let faces: Vec<usize> = lines
                .iter()
                .filter_map(|line| {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() == 3 && parts[0] == "element" && parts[1] == "face" {
                        parts[2].parse().ok()
                    } else {
                        None
                    }
                })
                .collect();
            let quad_faces = exp.boxes * 6;
            let tri_faces = exp.boxes * 12;
            if faces != vec![quad_faces] && faces != vec![tri_faces] {
                return Err(fail(
                    "ply-faces",
                    format!("PLY faces {faces:?}, expected {quad_faces} or {tri_faces}"),
                ));
            }
            Ok(())
        }
        "usd" => {
            let (mesh, mesh_count) =
                parse_usda(path).map_err(|e| fail("usda-oracle", e))?;
            if mesh_count != exp.boxes {
                return Err(fail(
                    "usda-meshes",
                    format!("USDA mesh count {mesh_count} != {}", exp.boxes),
                ));
            }
            assert_triangles("usda-triangles", mesh.indices.len(), exp.triangles)?;
            if !mesh.all_finite() {
                return Err(fail("usda-finite", "non-finite USDA points".into()));
            }
            assert_volume("usda-volume", mesh.signed_volume(), exp.volume)?;
            assert_bounds("usda-bounds", mesh.bounds(), exp.min, exp.max)?;
            Ok(())
        }
        "fbx" => {
            let info = read_fbx(path).map_err(|e| fail("fbx-oracle", format!("{e:#}")))?;
            if info.mesh_count != exp.boxes {
                return Err(fail(
                    "fbx-meshes",
                    format!("FBX mesh count {} != {}", info.mesh_count, exp.boxes),
                ));
            }
            assert_triangles("fbx-triangles", info.total_triangles, exp.triangles)?;
            if !info.all_finite {
                return Err(fail("fbx-finite", "non-finite FBX geometry".into()));
            }
            if !exp
                .names
                .iter()
                .all(|n| info.node_names.iter().any(|x| x == n))
            {
                return Err(fail(
                    "fbx-nodes",
                    format!("FBX nodes {:?} missing {:?}", info.node_names, exp.names),
                ));
            }
            if !same_set(&info.material_names, &exp.materials) {
                return Err(fail(
                    "fbx-materials",
                    format!(
                        "FBX materials {:?} != expected {:?}",
                        info.material_names, exp.materials
                    ),
                ));
            }
            let zup_bounds = info.bounds.map(|(mn, mx)| {
                (
                    [mn[0] / 100.0, -mx[2] / 100.0, mn[1] / 100.0],
                    [mx[0] / 100.0, -mn[2] / 100.0, mx[1] / 100.0],
                )
            });
            assert_bounds("fbx-bounds", zup_bounds, exp.min, exp.max)?;
            Ok(())
        }
        other => Err(fail("export-format", format!("unknown format {other}"))),
    }
}

fn corrupt_bytes(fmt: Fmt) -> Vec<u8> {
    match fmt {
        Fmt::Glb => b"glTF\x02\x00\x00\x00\xff\xff\xff\xff".to_vec(),
        Fmt::Obj => b"v 1.0 2.0\nv x y z\nf 1 2 3 4\n".to_vec(),
        Fmt::Stl => b"Baku binary STL truncated".to_vec(),
        Fmt::Ply => {
            b"ply\nformat binary_little_endian 1.0\nelement vertex 999999\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_vec()
        }
        Fmt::Usda => b"#usda 1.0\nnot valid usda\n".to_vec(),
        Fmt::Fbx => b"Kaydara FBX Binary  \x00\x1a\x00".to_vec(),
    }
}

impl AppTest for RoundtripDeepModel {
    type App = ModelApp;
    type Action = Op;
    type Reply = Value;
    type State = St;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t13_roundtrip_deep".into(),
            description: Some(
                "Stateful multi-object/hierarchy/material scene with .blend, .glb, .obj, .stl, .ply, .usda and .fbx round-trip oracles plus corrupt import rejection (M-BB-13D-1)."
                    .into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("bb-t13d")
            .map_err(|e| Failure::assert(format!("{PROP}@open"), format!("{e:#}")))?;
        fs::create_dir_all(sb.path("out"))
            .map_err(|e| Failure::assert(format!("{PROP}@open"), format!("{e}")))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::direct(SESSION))?;
        let mut c = daemon.client()?;
        let _ = rpc_ok(&mut c, "session.reset", json!({}))?;
        let work = sb.work_dir.clone();
        let cwd = sb.work_dir.to_string_lossy().into_owned();
        let app = ModelApp {
            daemon,
            _sb: sb,
            cwd,
            work,
        };
        let _ = run_program(&app, INIT_SCRIPT, &[])?;
        ctx.state = St {
            boxes: vec![BoxModel {
                name: "Box1".into(),
                dims: [1.5, 1.0, 2.0],
                pos: [0.75, -0.5, 0.25],
                rot: [0.0, 0.0, std::f64::consts::FRAC_PI_8],
                scale: [1.0, 1.25, 0.75],
                material: "MatA".into(),
                parent: None,
                keyed: true,
            }],
            next_id: 1,
            last_export: None,
        };
        Ok(app)
    }

    fn choices(&self, _app: &ModelApp, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let state = &ctx.state;
        let mut out = Vec::new();
        if state.boxes.len() < 4 {
            out.push(
                Choice::generated(
                    "add_box",
                    g::object([
                        ("op", g::constant("AddBox")),
                        ("d", g::int(1, 3)),
                        ("x", g::int(-4, 4)),
                        ("y", g::int(-4, 4)),
                        ("z", g::int(-4, 4)),
                        ("rx", g::int(-2, 2)),
                        ("ry", g::int(-2, 2)),
                        ("rz", g::int(-2, 2)),
                        ("sc", g::int(0, 4)),
                        ("parent", g::boolean()),
                    ]),
                )
                .weight(5),
            );
        }
        let eligible = state
            .boxes
            .iter()
            .filter(|b| !b.keyed)
            .count();
        if eligible > 0 {
            out.push(
                Choice::generated(
                    "transform",
                    g::object([
                        ("op", g::constant("Transform")),
                        ("slot", g::int(0, eligible as i64 - 1)),
                        ("x", g::int(-4, 4)),
                        ("y", g::int(-4, 4)),
                        ("z", g::int(-4, 4)),
                        ("sc", g::int(0, 4)),
                    ]),
                )
                .weight(6),
            );
        }
        if state.boxes.len() > 1 {
            out.push(
                Choice::generated(
                    "delete_box",
                    g::object([
                        ("op", g::constant("DeleteBox")),
                        ("slot", g::int(0, state.boxes.len() as i64 - 1)),
                    ]),
                )
                .weight(2),
            );
        }
        out.push(
            Choice::generated(
                "roundtrip_blend",
                g::object([
                    ("op", g::constant("RoundtripBlend")),
                    ("compress", g::boolean()),
                ]),
            )
            .weight(5),
        );
        out.push(
            Choice::generated(
                "export_oracle",
                g::object([
                    ("op", g::constant("ExportOracle")),
                    ("format", g::element(["Glb", "Obj", "Stl", "Ply", "Usda", "Fbx"])),
                ]),
            )
            .weight(8),
        );
        out.push(
            Choice::generated(
                "corrupt_import",
                g::object([
                    ("op", g::constant("CorruptImport")),
                    ("format", g::element(["Glb", "Obj", "Stl", "Ply", "Usda", "Fbx"])),
                ]),
            )
            .weight(3),
        );
        out
    }

    fn act(&self, app: &mut ModelApp, action: Op, ctx: &mut Ctx<Self::State>) -> Result<Value, Failure> {
        // Any scene-mutating action makes a previously recorded export stale.
        let prev_export = ctx.state.last_export.take();
        match action {
            Op::AddBox {
                d,
                x,
                y,
                z,
                rx,
                ry,
                rz,
                sc,
                parent,
            } => {
                ctx.state.next_id += 1;
                let id = ctx.state.next_id;
                let name = format!("Box{id}");
                let material = format!("Mat{id}");
                let dims = dims_from(d);
                let pos = pos_from(x, y, z);
                let rot = [rot_from(rx), rot_from(ry), rot_from(rz)];
                let scale = scale_from(sc);
                let mf = id as f64;
                let mr = 0.15 + 0.2 * (mf % 4.0);
                let mg = 0.2 + 0.15 * ((mf + 1.0) % 4.0);
                let mb = 0.25 + 0.1 * ((mf + 2.0) % 4.0);
                let met = 0.1 + 0.2 * (mf % 4.0);
                let rough = 0.25 + 0.125 * ((mf + 1.0) % 5.0);
                let parent_idx = if parent { Some(0) } else { None };
                let parent_name = parent_idx.map(|p| ctx.state.boxes[p].name.clone());
                if !ctx.bug(BUG) {
                    let mut args: Vec<(&str, String)> = vec![
                        ("name", name.clone()),
                        ("mat", material.clone()),
                        ("dx", fnum(dims[0])),
                        ("dy", fnum(dims[1])),
                        ("dz", fnum(dims[2])),
                        ("x", fnum(pos[0])),
                        ("y", fnum(pos[1])),
                        ("z", fnum(pos[2])),
                        ("rx", fnum(rot[0])),
                        ("ry", fnum(rot[1])),
                        ("rz", fnum(rot[2])),
                        ("sx", fnum(scale[0])),
                        ("sy", fnum(scale[1])),
                        ("sz", fnum(scale[2])),
                        ("mr", fnum(mr)),
                        ("mg", fnum(mg)),
                        ("mb", fnum(mb)),
                        ("met", fnum(met)),
                        ("rough", fnum(rough)),
                    ];
                    if let Some(pn) = parent_name {
                        args.push(("parent", pn));
                        let _ = run_program(app, ADD_CHILD_SCRIPT, &args)?;
                    } else {
                        let _ = run_program(app, ADD_ROOT_SCRIPT, &args)?;
                    }
                }
                ctx.state.boxes.push(BoxModel {
                    name: name.clone(),
                    dims,
                    pos,
                    rot,
                    scale,
                    material,
                    parent: parent_idx,
                    keyed: false,
                });
                Ok(json!({"added": name}))
            }
            Op::Transform {
                slot,
                x,
                y,
                z,
                sc,
            } => {
                let eligible: Vec<usize> = ctx
                    .state
                    .boxes
                    .iter()
                    .enumerate()
                    .filter_map(|(i, b)| (!b.keyed).then_some(i))
                    .collect();
                if eligible.is_empty() {
                    return Err(Failure::assert(
                        format!("{PROP}@transform"),
                        "transform action with no eligible box".to_owned(),
                    ));
                }
                let idx = eligible[(slot.rem_euclid(eligible.len() as i64)) as usize];
                let old_pos = ctx.state.boxes[idx].pos;
                let old_scale = ctx.state.boxes[idx].scale;
                let mut new_pos = pos_from(x, y, z);
                let new_scale = scale_from(sc);
                if ctx.bug(BUG) {
                    if new_pos.iter().zip(old_pos.iter()).all(|(a, b)| a == b)
                        && new_scale.iter().zip(old_scale.iter()).all(|(a, b)| a == b)
                    {
                        new_pos[0] += 0.5;
                    }
                } else {
                    let name = ctx.state.boxes[idx].name.clone();
                    let args: Vec<(&str, String)> = vec![
                        ("name", name),
                        ("x", fnum(new_pos[0])),
                        ("y", fnum(new_pos[1])),
                        ("z", fnum(new_pos[2])),
                        ("sx", fnum(new_scale[0])),
                        ("sy", fnum(new_scale[1])),
                        ("sz", fnum(new_scale[2])),
                    ];
                    let _ = run_program(app, TRANSFORM_SCRIPT, &args)?;
                }
                ctx.state.boxes[idx].pos = new_pos;
                ctx.state.boxes[idx].scale = new_scale;
                Ok(json!({"transformed": ctx.state.boxes[idx].name.clone()}))
            }
            Op::DeleteBox { slot } => {
                let candidates: Vec<usize> = ctx
                    .state
                    .boxes
                    .iter()
                    .enumerate()
                    .filter_map(|(i, _)| {
                        let has_child = ctx
                            .state
                            .boxes
                            .iter()
                            .any(|other| other.parent == Some(i));
                        (!has_child).then_some(i)
                    })
                    .collect();
                if candidates.is_empty() {
                    return Err(Failure::assert(
                        format!("{PROP}@delete"),
                        "no deletable leaf box".to_owned(),
                    ));
                }
                let idx = candidates[(slot.rem_euclid(candidates.len() as i64)) as usize];
                let name = ctx.state.boxes[idx].name.clone();
                let args: Vec<(&str, String)> = vec![("name", name.clone())];
                let _ = run_program(app, DELETE_SCRIPT, &args)?;
                ctx.state.boxes.remove(idx);
                for b in &mut ctx.state.boxes {
                    if let Some(p) = b.parent {
                        b.parent = if p == idx {
                            None
                        } else if p > idx {
                            Some(p - 1)
                        } else {
                            Some(p)
                        };
                    }
                }
                Ok(json!({"deleted": name}))
            }
            Op::RoundtripBlend { compress } => {
                let out_dir = app.work.join("out");
                fs::create_dir_all(&out_dir)
                    .map_err(|e| Failure::assert(format!("{PROP}@mkdir"), format!("{e}")))?;
                let path = out_dir.join("saved.blend");
                let path_str = path.to_string_lossy().into_owned();
                let mut c = app.daemon.client()?;
                let saved = rpc_ok(
                    &mut c,
                    "session.save",
                    json!({"path": path_str, "compress": compress}),
                )?;
                let bytes = saved["bytes"].as_u64().ok_or_else(|| {
                    Failure::assert(
                        format!("{PROP}@save-bytes"),
                        format!("session.save missing bytes: {saved}"),
                    )
                })?;
                let actual = fs::metadata(&path)
                    .map_err(|e| {
                        Failure::assert(
                            format!("{PROP}@blend-file"),
                            format!("{}: {e}", path.display()),
                        )
                    })?
                    .len();
                if actual != bytes {
                    return Err(Failure::assert(
                        format!("{PROP}@save-bytes"),
                        format!("session.save bytes {bytes} != file len {actual}"),
                    ));
                }
                let info = read_blend(&path)
                    .map_err(|e| Failure::assert(format!("{PROP}@blend-oracle"), format!("{e:#}")))?;
                let want = if compress { "zstd" } else { "none" };
                if info.compressed != want {
                    return Err(Failure::assert(
                        format!("{PROP}@blend-compression"),
                        format!("blend compressed={} expected {want}", info.compressed),
                    ));
                }
                if info.version < 500 || !info.has_dna1 || !info.has_endb {
                    return Err(Failure::assert(
                        format!("{PROP}@blend-structure"),
                        format!(
                            "version={} dna={} endb={}",
                            info.version, info.has_dna1, info.has_endb
                        ),
                    ));
                }
                let _ = rpc_ok(&mut c, "session.reset", json!({}))?;
                let opened = rpc_ok(&mut c, "session.open", json!({"path": path_str}))?;
                let count = opened["object_count"].as_u64().unwrap_or(u64::MAX);
                let expected = ctx.state.boxes.len() as u64;
                if count != expected {
                    return Err(Failure::assert(
                        format!("{PROP}@open-count"),
                        format!("opened object_count {count} != expected {expected}"),
                    ));
                }
                Ok(json!({"saved": bytes, "compress": compress}))
            }
            Op::ExportOracle { format } => {
                let out_dir = app.work.join("out");
                fs::create_dir_all(&out_dir)
                    .map_err(|e| Failure::assert(format!("{PROP}@mkdir"), format!("{e}")))?;
                let path = out_dir.join(format!("export.{}", format.ext()));
                let path_str = path.to_string_lossy().into_owned();
                let mut c = app.daemon.client()?;
                let res = rpc_ok(
                    &mut c,
                    "asset.export",
                    json!({"path": path_str, "export_animations": false}),
                )?;
                let want_format = format.name();
                if res["format"].as_str() != Some(want_format) {
                    return Err(Failure::assert(
                        format!("{PROP}@export-format"),
                        format!("export format {} != {want_format}", res["format"]),
                    ));
                }
                let bytes = res["bytes"].as_u64().ok_or_else(|| {
                    Failure::assert(
                        format!("{PROP}@export-bytes"),
                        format!("asset.export result missing bytes: {res}"),
                    )
                })?;
                let actual = fs::metadata(&path)
                    .map_err(|e| {
                        Failure::assert(
                            format!("{PROP}@export-file"),
                            format!("{}: {e}", path.display()),
                        )
                    })?
                    .len();
                if actual != bytes {
                    return Err(Failure::assert(
                        format!("{PROP}@export-bytes"),
                        format!("export bytes {bytes} != file len {actual}"),
                    ));
                }
                if ctx.bug(BUG) {
                    fs::write(&path, b"BROKEN")
                        .map_err(|e| Failure::assert(format!("{PROP}@inject"), format!("{e}")))?;
                } else {
                    let matrices = fetch_world_matrices(&mut c, &ctx.state)?;
                    let exp = build_expected(&ctx.state, &matrices)?;
                    verify_export_file(&path, want_format, &exp)?;
                }
                ctx.state.last_export = Some(ExportRec {
                    path: path_str,
                    format: want_format.to_owned(),
                    bytes,
                });
                Ok(json!({"format": want_format, "bytes": bytes}))
            }
            Op::CorruptImport { format } => {
                let out_dir = app.work.join("out");
                fs::create_dir_all(&out_dir)
                    .map_err(|e| Failure::assert(format!("{PROP}@mkdir"), format!("{e}")))?;
                let path = out_dir.join(format!("corrupt.{}", format.ext()));
                let path_str = path.to_string_lossy().into_owned();
                fs::write(&path, corrupt_bytes(format))
                    .map_err(|e| Failure::assert(format!("{PROP}@corrupt-write"), format!("{e}")))?;
                let mut c = app.daemon.client()?;
                let matrices = fetch_world_matrices(&mut c, &ctx.state)?;
                let exp = build_expected(&ctx.state, &matrices)?;
                let reply = c.call("asset.import", json!({"path": path_str}))?;
                if reply.is_ok() {
                    return Err(Failure::assert(
                        format!("{PROP}@corrupt-import"),
                        format!(
                            "corrupt {} import unexpectedly succeeded: {}",
                            format.ext(),
                            reply.result
                        ),
                    ));
                }
                let after_path = out_dir.join("after_corrupt.glb");
                let report = rpc_ok(
                    &mut c,
                    "export.glb",
                    json!({"path": after_path.to_string_lossy()}),
                )?;
                let tris = report["triangles"].as_u64().unwrap_or(u64::MAX);
                if tris != exp.triangles as u64 {
                    return Err(Failure::assert(
                        format!("{PROP}@corrupt-scene-triangles"),
                        format!("scene changed after corrupt import: triangles {tris} != {}", exp.triangles),
                    ));
                }
                let yup_min = [exp.min[0], exp.min[2], -exp.max[1]];
                let yup_max = [exp.max[0], exp.max[2], -exp.min[1]];
                let got_min = report["bounds_yup"]["min"]
                    .as_array()
                    .filter(|a| a.len() == 3)
                    .and_then(|a| {
                        Some([
                            a[0].as_f64()?,
                            a[1].as_f64()?,
                            a[2].as_f64()?,
                        ])
                    })
                    .ok_or_else(|| {
                        Failure::assert(
                            format!("{PROP}@corrupt-bounds"),
                            format!("export.glb bounds_yup.min malformed: {report}"),
                        )
                    })?;
                let got_max = report["bounds_yup"]["max"]
                    .as_array()
                    .filter(|a| a.len() == 3)
                    .and_then(|a| {
                        Some([
                            a[0].as_f64()?,
                            a[1].as_f64()?,
                            a[2].as_f64()?,
                        ])
                    })
                    .ok_or_else(|| {
                        Failure::assert(
                            format!("{PROP}@corrupt-bounds"),
                            format!("export.glb bounds_yup.max malformed: {report}"),
                        )
                    })?;
                if !vec_close(got_min, yup_min, 0.01) || !vec_close(got_max, yup_max, 0.01) {
                    return Err(Failure::assert(
                        format!("{PROP}@corrupt-scene-bounds"),
                        format!(
                            "scene bounds changed after corrupt import: {got_min:?}..{got_max:?} != {yup_min:?}..{yup_max:?}"
                        ),
                    ));
                }
                // Corrupt import must leave the scene untouched, so a prior export stays valid.
                ctx.state.last_export = prev_export;
                Ok(json!({"corrupt_rejected": format.ext()}))
            }
        }
    }

    fn check(&self, app: &ModelApp, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let state = &ctx.state;
        if state.boxes.is_empty() {
            return Err(Failure::assert(
                format!("{PROP}@empty"),
                "scene model lost all boxes".to_owned(),
            ));
        }
        let mut c = app.daemon.client()?;
        let matrices = fetch_world_matrices(&mut c, state)?;
        for (i, b) in state.boxes.iter().enumerate() {
            let mesh = rpc_ok(&mut c, "mesh.inspect", json!({"object": b.name}))
                .map_err(|e| {
                    Failure::assert(
                        format!("{PROP}@mesh-inspect"),
                        format!("{}: {}", b.name, e.message),
                    )
                })?;
            if mesh["triangles"].as_u64() != Some(12) {
                return Err(Failure::assert(
                    format!("{PROP}@mesh-triangles"),
                    format!("{} triangles {} != 12", b.name, mesh["triangles"]),
                ));
            }
            let want_vol = b.dims[0] * b.dims[1] * b.dims[2] * chain_scale_prod(state, i);
            let got_vol = mesh["signed_volume"].as_f64().unwrap_or(f64::NAN);
            assert_volume("mesh-volume", got_vol, want_vol)?;
            if mesh["watertight"].as_bool() != Some(true) {
                return Err(Failure::assert(
                    format!("{PROP}@mesh-watertight"),
                    format!("{} watertight {} != true", b.name, mesh["watertight"]),
                ));
            }
            let bbox = &mesh["bbox"];
            let mn = bbox["min"]
                .as_array()
                .filter(|a| a.len() == 3)
                .and_then(|a| Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?]))
                .ok_or_else(|| {
                    Failure::assert(
                        format!("{PROP}@mesh-bbox"),
                        format!("{} bbox min malformed: {bbox}", b.name),
                    )
                })?;
            let mx = bbox["max"]
                .as_array()
                .filter(|a| a.len() == 3)
                .and_then(|a| Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?]))
                .ok_or_else(|| {
                    Failure::assert(
                        format!("{PROP}@mesh-bbox"),
                        format!("{} bbox max malformed: {bbox}", b.name),
                    )
                })?;
            let m = &matrices[i];
            let h = [b.dims[0] * 0.5, b.dims[1] * 0.5, b.dims[2] * 0.5];
            let mut want_min = [f64::INFINITY; 3];
            let mut want_max = [f64::NEG_INFINITY; 3];
            for &sx in &[-1.0_f64, 1.0] {
                for &sy in &[-1.0_f64, 1.0] {
                    for &sz in &[-1.0_f64, 1.0] {
                        let w = apply_mat(m, [sx * h[0], sy * h[1], sz * h[2]]);
                        for ((wmn, wmx), val) in want_min
                            .iter_mut()
                            .zip(want_max.iter_mut())
                            .zip(w.iter())
                        {
                            *wmn = wmn.min(*val);
                            *wmx = wmx.max(*val);
                        }
                    }
                }
            }
            if !vec_close(mn, want_min, 5e-3) || !vec_close(mx, want_max, 5e-3) {
                return Err(Failure::assert(
                    format!("{PROP}@mesh-bbox"),
                    format!(
                        "{} world bbox {mn:?}..{mx:?} != {want_min:?}..{want_max:?}",
                        b.name
                    ),
                ));
            }
            let want_det = chain_scale_prod(state, i);
            let got_det = det3(m);
            if !close(got_det, want_det, 5e-3) {
                return Err(Failure::assert(
                    format!("{PROP}@world-det"),
                    format!(
                        "{} world determinant {got_det} != expected scale product {want_det}",
                        b.name
                    ),
                ));
            }
            let want_translation = if let Some(p) = b.parent {
                if p >= matrices.len() {
                    return Err(Failure::assert(
                        format!("{PROP}@world-translation"),
                        format!("{} parent index {p} out of range", b.name),
                    ));
                }
                apply_mat(&matrices[p], b.pos)
            } else {
                b.pos
            };
            let got_translation = [m[0][3], m[1][3], m[2][3]];
            if !vec_close(got_translation, want_translation, 5e-3) {
                return Err(Failure::assert(
                    format!("{PROP}@world-translation"),
                    format!(
                        "{} world translation {got_translation:?} != expected {want_translation:?}",
                        b.name
                    ),
                ));
            }
        }
        let exp = build_expected(state, &matrices)?;
        if let Some(rec) = &state.last_export {
            let path = Path::new(&rec.path);
            let meta = fs::metadata(path).map_err(|e| {
                Failure::assert(
                    format!("{PROP}@export-file"),
                    format!("{}: {e}", rec.path),
                )
            })?;
            if meta.len() != rec.bytes {
                return Err(Failure::assert(
                    format!("{PROP}@export-bytes"),
                    format!(
                        "{} file len {} != recorded {}",
                        rec.path,
                        meta.len(),
                        rec.bytes
                    ),
                ));
            }
            verify_export_file(path, &rec.format, &exp)?;
        }
        Ok(())
    }

    fn daemons<'a>(&self, app: &'a mut Self::App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(RoundtripDeepModel)]
}
