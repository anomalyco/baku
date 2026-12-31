//! T13 (import_export) model-based test: black-box stateful import/export,
//! round-trip verification, validation and rollback against real daemons.
//!
//! Property: M-BB-13-1 (import-export session model, planted bug
//! `skip-roundtrip-check`).

use ba_tear_bb::oracles::{read_blend, read_fbx, read_glb, read_obj, read_stl};
use ba_tear_bb::{
    AppTest, Choice, Client, Ctx, Daemon, DaemonOpts, ErrorCode, Sandbox, gpu_enabled, test,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "skip-roundtrip-check";
const SESSION: &str = "t13";
const FRESH_SESSION: &str = "t13fresh";

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum Fmt {
    Glb,
    Gltf,
    Fbx,
    Obj,
    Stl,
    Ply,
    Usda,
}

impl Fmt {
    fn ext(self) -> &'static str {
        match self {
            Self::Glb => "glb",
            Self::Gltf => "gltf",
            Self::Fbx => "fbx",
            Self::Obj => "obj",
            Self::Stl => "stl",
            Self::Ply => "ply",
            Self::Usda => "usda",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Glb => "glb",
            Self::Gltf => "gltf",
            Self::Fbx => "fbx",
            Self::Obj => "obj",
            Self::Stl => "stl",
            Self::Ply => "ply",
            Self::Usda => "usd",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum BadExport {
    BothObjectsAndSelected,
    UnknownObject,
    InvertedRange,
    RangeWithoutAnimation,
    BadCompression,
    UnsupportedAbc,
    StlAnimation,
    FormatMismatch,
}

impl BadExport {
    fn tag(self) -> &'static str {
        match self {
            Self::BothObjectsAndSelected => "both",
            Self::UnknownObject => "unknown",
            Self::InvertedRange => "inverted",
            Self::RangeWithoutAnimation => "range_noanim",
            Self::BadCompression => "bad_compression",
            Self::UnsupportedAbc => "unsupported_abc",
            Self::StlAnimation => "stl_animation",
            Self::FormatMismatch => "format_mismatch",
        }
    }

    fn case(self, first_object: &str) -> (&'static str, Value, ErrorCode) {
        match self {
            Self::BothObjectsAndSelected => (
                "glb",
                json!({"path": "", "objects": [first_object], "selected_only": true}),
                ErrorCode::ValidationError,
            ),
            Self::UnknownObject => (
                "glb",
                json!({"path": "", "objects": ["__missing__"]}),
                ErrorCode::NotFound,
            ),
            Self::InvertedRange => (
                "glb",
                json!({"path": "", "frame_start": 9, "frame_end": 2}),
                ErrorCode::ValidationError,
            ),
            Self::RangeWithoutAnimation => (
                "glb",
                json!({"path": "", "frame_start": 0, "frame_end": 2, "export_animations": false}),
                ErrorCode::ValidationError,
            ),
            Self::BadCompression => (
                "obj",
                json!({"path": "", "gltf_compression": "draco"}),
                ErrorCode::ValidationError,
            ),
            Self::UnsupportedAbc => ("abc", json!({"path": ""}), ErrorCode::InvalidState),
            Self::StlAnimation => (
                "stl",
                json!({"path": "", "export_animations": true}),
                ErrorCode::ValidationError,
            ),
            Self::FormatMismatch => (
                "glb",
                json!({"path": "", "format": "OBJ"}),
                ErrorCode::ValidationError,
            ),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    AddBox { size: i64, x: i64, y: i64, z: i64 },
    ExportRoundtrip { format: Fmt },
    ReimportVerify,
    SaveOpenBlend { compress: bool },
    InvalidExport { kind: BadExport },
}

#[derive(Clone, Debug, Serialize)]
struct ObjModel {
    name: String,
    center: [f64; 3],
    size: [f64; 3],
}

#[derive(Clone, Debug, Serialize)]
struct ExportModel {
    path: String,
    format: String,
    bytes: u64,
    objects: Vec<ObjModel>,
}

#[derive(Default, Serialize)]
struct St {
    objects: Vec<ObjModel>,
    last_export: Option<ExportModel>,
    next_id: u32,
}

struct ModelApp {
    daemon: Daemon,
    fresh: Option<Daemon>,
    sb: Sandbox,
    work: PathBuf,
}

struct ImportExportModel;

fn rpc_ok(c: &mut Client, cmd: &str, params: Value) -> Result<Value, Failure> {
    let reply = c.call(cmd, params)?;
    reply.expect_ok("M-BB-13-1")
}

fn rpc_err(c: &mut Client, cmd: &str, params: Value, expected: ErrorCode) -> Result<(), Failure> {
    let body = c.err("M-BB-13-1", cmd, params, expected)?;
    if body
        .fix_hint
        .as_deref()
        .is_none_or(|hint| hint.trim().is_empty())
    {
        return Err(Failure::assert(
            "M-BB-13-1@fix-hint",
            format!("{cmd} error has no fix_hint"),
        ));
    }
    Ok(())
}

fn vec3_json(v: &Value, prop: &str) -> Result<[f64; 3], Failure> {
    let arr = v
        .as_array()
        .ok_or_else(|| Failure::assert(prop, format!("expected array, got {v}")))?;
    if arr.len() != 3 {
        return Err(Failure::assert(
            prop,
            format!("expected 3 numbers, got {v}"),
        ));
    }
    let mut out = [0.0; 3];
    for (slot, item) in out.iter_mut().zip(arr) {
        *slot = item
            .as_f64()
            .ok_or_else(|| Failure::assert(prop, format!("not a number: {item}")))?;
    }
    Ok(out)
}

fn vec3_close(got: [f64; 3], want: [f64; 3], tol: f64) -> bool {
    (0..3).all(|axis| got[axis].is_finite() && (got[axis] - want[axis]).abs() <= tol)
}

/// One generated OBJ box, written in Y-up coordinates so that the rich native
/// OBJ importer (which converts Y-up to Z-up) restores the modeled Z-up box.
fn box_obj_text(name: &str, size: f64, center: [f64; 3]) -> String {
    let h = size / 2.0;
    // Z-up (cx, cy, cz) corresponds to Y-up (cx, cz, -cy).
    let c = [center[0], center[2], -center[1]];
    let corners = [
        [-h, -h, -h],
        [h, -h, -h],
        [h, h, -h],
        [-h, h, -h],
        [-h, -h, h],
        [h, -h, h],
        [h, h, h],
        [-h, h, h],
    ];
    let mut out = format!("o {name}\n");
    for corner in corners {
        out.push_str(&format!(
            "v {:.6} {:.6} {:.6}\n",
            c[0] + corner[0],
            c[1] + corner[1],
            c[2] + corner[2]
        ));
    }
    for face in [
        [1, 4, 3, 2],
        [5, 6, 7, 8],
        [1, 2, 6, 5],
        [4, 8, 7, 3],
        [1, 5, 8, 4],
        [2, 3, 7, 6],
    ] {
        out.push_str(&format!(
            "f {} {} {} {}\n",
            face[0], face[1], face[2], face[3]
        ));
    }
    out
}

fn check_mesh(prop: &str, mesh: &Value, model: &ObjModel) -> Result<(), Failure> {
    if mesh["triangles"].as_u64() != Some(12) {
        return Err(Failure::assert(
            format!("{prop}@mesh-triangles"),
            format!(
                "{} has {} triangles, expected 12",
                model.name, mesh["triangles"]
            ),
        ));
    }
    let want_volume = model.size[0] * model.size[1] * model.size[2];
    let volume = mesh["signed_volume"].as_f64().unwrap_or(f64::NAN);
    if !volume.is_finite() || (volume - want_volume).abs() > 0.01 * want_volume.max(1.0) {
        return Err(Failure::mismatch(
            format!("{prop}@mesh-volume"),
            want_volume,
            volume,
        ));
    }
    let bbox = &mesh["bbox"];
    let mn = vec3_json(&bbox["min"], &format!("{prop}@mesh-bbox"))?;
    let mx = vec3_json(&bbox["max"], &format!("{prop}@mesh-bbox"))?;
    let want_mn = [
        model.center[0] - model.size[0] / 2.0,
        model.center[1] - model.size[1] / 2.0,
        model.center[2] - model.size[2] / 2.0,
    ];
    let want_mx = [
        model.center[0] + model.size[0] / 2.0,
        model.center[1] + model.size[1] / 2.0,
        model.center[2] + model.size[2] / 2.0,
    ];
    if !vec3_close(mn, want_mn, 0.005) || !vec3_close(mx, want_mx, 0.005) {
        return Err(Failure::assert(
            format!("{prop}@mesh-bbox"),
            format!(
                "{} bbox {mn:?}..{mx:?} != {want_mn:?}..{want_mx:?}",
                model.name
            ),
        ));
    }
    Ok(())
}

fn verify_export_oracle(path: &Path, format: &str, objects: usize) -> Result<(), Failure> {
    let fail = |msg: String| Failure::assert("M-BB-13-1@export-file", msg);
    let triangles = objects * 12;
    match format {
        "glb" => {
            let info = read_glb(path).map_err(|e| fail(format!("{e:#}")))?;
            let mut count = 0usize;
            for idx in 0..info.mesh_count() {
                let mesh = info.extract_mesh(idx).map_err(|e| fail(format!("{e:#}")))?;
                if !mesh.all_finite() {
                    return Err(fail("non-finite GLB geometry".into()));
                }
                count += mesh.indices.len();
            }
            if count != triangles {
                return Err(Failure::mismatch(
                    "M-BB-13-1@glb-triangles",
                    triangles,
                    count,
                ));
            }
            Ok(())
        }
        "gltf" => {
            let text = fs::read_to_string(path).map_err(|e| fail(format!("{e}")))?;
            let doc: Value =
                serde_json::from_str(&text).map_err(|e| fail(format!("gltf JSON: {e}")))?;
            if doc["asset"]["version"] != "2.0" {
                return Err(fail("gltf asset.version is not 2.0".into()));
            }
            let uri = doc["buffers"][0]["uri"]
                .as_str()
                .ok_or_else(|| fail("gltf buffers[0].uri missing".into()))?;
            let bin = path.with_file_name(uri);
            let meta = fs::metadata(&bin).map_err(|e| fail(format!("gltf sidecar {uri}: {e}")))?;
            let declared = doc["buffers"][0]["byteLength"].as_u64().unwrap_or(u64::MAX);
            if meta.len() != declared {
                return Err(Failure::mismatch(
                    "M-BB-13-1@gltf-bin-size",
                    declared,
                    meta.len(),
                ));
            }
            let mut count = 0u64;
            if let Some(meshes) = doc["meshes"].as_array() {
                for mesh in meshes {
                    if let Some(prims) = mesh["primitives"].as_array() {
                        for prim in prims {
                            if let Some(idx) = prim["indices"].as_u64() {
                                let accessor = doc["accessors"][idx as usize]["count"]
                                    .as_u64()
                                    .unwrap_or(0);
                                count += accessor / 3;
                            }
                        }
                    }
                }
            }
            if count != triangles as u64 {
                return Err(Failure::mismatch(
                    "M-BB-13-1@gltf-triangles",
                    triangles,
                    count,
                ));
            }
            Ok(())
        }
        "fbx" => {
            let bytes = fs::read(path).map_err(|e| fail(format!("{e}")))?;
            const MAGIC: &[u8] = b"Kaydara FBX Binary  \x00\x1a\x00";
            if !bytes.starts_with(MAGIC) {
                return Err(fail("FBX magic missing".into()));
            }
            let info = read_fbx(path).map_err(|e| fail(format!("{e:#}")))?;
            if info.mesh_count != objects {
                return Err(Failure::mismatch(
                    "M-BB-13-1@fbx-meshes",
                    objects,
                    info.mesh_count,
                ));
            }
            if info.total_triangles != triangles {
                return Err(Failure::mismatch(
                    "M-BB-13-1@fbx-triangles",
                    triangles,
                    info.total_triangles,
                ));
            }
            if !info.all_finite {
                return Err(fail("FBX non-finite geometry".into()));
            }
            Ok(())
        }
        "obj" => {
            let bytes = fs::read(path).map_err(|e| fail(format!("{e}")))?;
            if !bytes.starts_with(b"# Baku OBJ") {
                return Err(fail("OBJ header missing".into()));
            }
            let mesh = read_obj(path).map_err(|e| fail(format!("{e:#}")))?;
            if !mesh.all_finite() {
                return Err(fail("OBJ non-finite geometry".into()));
            }
            if mesh.indices.len() != triangles {
                return Err(Failure::mismatch(
                    "M-BB-13-1@obj-triangles",
                    triangles,
                    mesh.indices.len(),
                ));
            }
            Ok(())
        }
        "stl" => {
            let bytes = fs::read(path).map_err(|e| fail(format!("{e}")))?;
            if bytes.len() < 84 || !bytes.starts_with(b"Baku binary STL") {
                return Err(fail("STL binary header missing".into()));
            }
            let mesh = read_stl(path).map_err(|e| fail(format!("{e:#}")))?;
            if !mesh.all_finite() {
                return Err(fail("STL non-finite geometry".into()));
            }
            if mesh.indices.len() != triangles {
                return Err(Failure::mismatch(
                    "M-BB-13-1@stl-triangles",
                    triangles,
                    mesh.indices.len(),
                ));
            }
            Ok(())
        }
        "ply" => {
            let bytes = fs::read(path).map_err(|e| fail(format!("{e}")))?;
            let end = bytes
                .windows(b"end_header".len())
                .position(|w| w == b"end_header")
                .ok_or_else(|| fail("PLY end_header missing".into()))?;
            let header =
                std::str::from_utf8(&bytes[..end]).map_err(|e| fail(format!("PLY header: {e}")))?;
            let lines: Vec<&str> = header.lines().collect();
            if lines.first().map(|l| l.trim()) != Some("ply") {
                return Err(fail("PLY magic missing".into()));
            }
            if !lines
                .iter()
                .any(|l| l.trim() == "format binary_little_endian 1.0")
            {
                return Err(fail("PLY format line missing".into()));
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
            let quad_faces = objects * 6;
            let tri_faces = objects * 12;
            if faces != vec![quad_faces] && faces != vec![tri_faces] {
                return Err(Failure::assert(
                    "M-BB-13-1@ply-faces",
                    format!("PLY faces {faces:?}, expected {quad_faces} or {tri_faces}"),
                ));
            }
            Ok(())
        }
        "usd" | "usda" => {
            let text = fs::read_to_string(path).map_err(|e| fail(format!("{e}")))?;
            if !text.starts_with("#usda 1.0") {
                return Err(fail("USDA header missing".into()));
            }
            let has = |needle: &str| text.lines().any(|line| line.trim() == needle);
            if !has("upAxis = \"Z\"") || !has("metersPerUnit = 1") {
                return Err(fail("USDA upAxis/metersPerUnit defaults missing".into()));
            }
            let meshes = text
                .lines()
                .filter(|line| line.trim_start().starts_with("def Mesh \""))
                .count();
            if meshes != objects {
                return Err(Failure::mismatch("M-BB-13-1@usda-meshes", objects, meshes));
            }
            Ok(())
        }
        other => Err(fail(format!("unknown export format {other}"))),
    }
}

fn staging_leftovers(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let path = entry.path();
            if name.starts_with(".ba-export-") || name.starts_with(".ba-previous-") {
                out.push(path);
                continue;
            }
            if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                stack.push(path);
            }
        }
    }
    out.sort();
    out
}

fn dir_names(dir: &Path) -> Vec<String> {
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

fn mesh_of(c: &mut Client, name: &str) -> Result<Value, Failure> {
    rpc_ok(c, "mesh.inspect", json!({"object": name}))
}

impl AppTest for ImportExportModel {
    type App = ModelApp;
    type Action = Op;
    type Reply = Value;
    type State = St;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t13_import_export".into(),
            description: Some(
                "Import/export round-trips, validation, atomic publish and scene preservation (M-BB-13-1)."
                    .into(),
            ),
            max_steps: Some(12),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("bb-t13")
            .map_err(|e| Failure::assert("M-BB-13-1@open", format!("{e:#}")))?;
        fs::create_dir_all(sb.path("imports"))
            .map_err(|e| Failure::assert("M-BB-13-1@open", format!("{e}")))?;
        fs::create_dir_all(sb.path("out"))
            .map_err(|e| Failure::assert("M-BB-13-1@open", format!("{e}")))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::supervised(SESSION))?;
        let work = sb.work_dir.clone();
        Ok(ModelApp {
            daemon,
            fresh: None,
            sb,
            work,
        })
    }

    fn choices(&self, _app: &Self::App, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let mut choices = vec![
            Choice::generated(
                "AddBox",
                g::object([
                    ("op", g::constant("AddBox")),
                    ("size", g::int(1, 4)),
                    ("x", g::int(-4, 4)),
                    ("y", g::int(-4, 4)),
                    ("z", g::int(-4, 4)),
                ]),
            )
            .weight(6),
            Choice::generated(
                "InvalidExport",
                g::object([
                    ("op", g::constant("InvalidExport")),
                    (
                        "kind",
                        g::element([
                            "BothObjectsAndSelected",
                            "UnknownObject",
                            "InvertedRange",
                            "RangeWithoutAnimation",
                            "BadCompression",
                            "UnsupportedAbc",
                            "StlAnimation",
                            "FormatMismatch",
                        ]),
                    ),
                ]),
            )
            .weight(4),
            Choice::generated(
                "SaveOpenBlend",
                g::object([
                    ("op", g::constant("SaveOpenBlend")),
                    ("compress", g::boolean()),
                ]),
            )
            .weight(3),
        ];
        if !ctx.state.objects.is_empty() {
            choices.push(
                Choice::generated(
                    "ExportRoundtrip",
                    g::object([
                        ("op", g::constant("ExportRoundtrip")),
                        (
                            "format",
                            g::element(["Glb", "Gltf", "Fbx", "Obj", "Stl", "Ply", "Usda"]),
                        ),
                    ]),
                )
                .weight(8),
            );
        }
        if ctx.state.last_export.is_some() {
            choices.push(Choice::exact(Op::ReimportVerify).weight(2));
        }
        choices
    }

    fn act(
        &self,
        app: &mut ModelApp,
        action: Op,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Value, Failure> {
        match action {
            Op::AddBox { size, x, y, z } => {
                ctx.state.next_id += 1;
                let name = format!("Box{}", ctx.state.next_id);
                let side = size as f64 * 0.5;
                let center = [x as f64 * 0.25, y as f64 * 0.25, z as f64 * 0.25];
                let path = app.work.join("imports").join(format!("{name}.obj"));
                fs::write(&path, box_obj_text(&name, side, center))
                    .map_err(|e| Failure::assert("M-BB-13-1@write-obj", format!("{e}")))?;
                let mut c = app.daemon.client()?;
                let imported = rpc_ok(
                    &mut c,
                    "asset.import",
                    json!({"path": path.to_string_lossy()}),
                )?;
                let names = imported["datablocks"]["objects"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default();
                if !names.iter().any(|n| n.as_str() == Some(name.as_str())) {
                    return Err(Failure::assert(
                        "M-BB-13-1@import-name",
                        format!("imported objects {names:?} do not contain {name}"),
                    ));
                }
                ctx.state.objects.push(ObjModel {
                    name: name.clone(),
                    center,
                    size: [side, side, side],
                });
                Ok(json!({"imported": name}))
            }
            Op::ExportRoundtrip { format } => {
                let out_dir = app.work.join("out");
                fs::create_dir_all(&out_dir)
                    .map_err(|e| Failure::assert("M-BB-13-1@mkdir", format!("{e}")))?;
                let path = out_dir.join(format!("roundtrip.{}", format.ext()));
                let path_str = path.to_string_lossy().into_owned();
                let mut c = app.daemon.client()?;
                let res = rpc_ok(&mut c, "asset.export", json!({"path": path_str}))?;
                let want_format = format.name();
                if res["format"].as_str() != Some(want_format) {
                    return Err(Failure::mismatch(
                        "M-BB-13-1@export-format",
                        want_format,
                        res["format"].clone(),
                    ));
                }
                let bytes = res["bytes"].as_u64().ok_or_else(|| {
                    Failure::assert(
                        "M-BB-13-1@export-bytes",
                        format!("asset.export result missing bytes: {res}"),
                    )
                })?;
                let actual = fs::metadata(&path)
                    .map_err(|e| {
                        Failure::assert("M-BB-13-1@export-file", format!("{}: {e}", path.display()))
                    })?
                    .len();
                if actual != bytes {
                    return Err(Failure::mismatch("M-BB-13-1@export-bytes", bytes, actual));
                }
                let objects = ctx.state.objects.len();
                if ctx.bug(BUG) {
                    // Planted fault: the app skips its own round-trip check and
                    // leaves a corrupted artifact behind.
                    fs::write(&path, b"BROKEN")
                        .map_err(|e| Failure::assert("M-BB-13-1@inject", format!("{e}")))?;
                } else {
                    verify_export_oracle(&path, want_format, objects)?;
                }
                ctx.state.last_export = Some(ExportModel {
                    path: path_str,
                    format: want_format.to_owned(),
                    bytes,
                    objects: ctx.state.objects.clone(),
                });
                Ok(json!({"format": want_format, "bytes": bytes}))
            }
            Op::ReimportVerify => {
                let Some(export) = ctx.state.last_export.clone() else {
                    return Ok(json!({"skipped": true}));
                };
                if app.fresh.is_none() {
                    let fresh_daemon =
                        Daemon::start_in(&app.sb, DaemonOpts::supervised(FRESH_SESSION))?;
                    app.fresh = Some(fresh_daemon);
                }
                let fresh = app.fresh.as_ref().ok_or_else(|| {
                    Failure::assert("M-BB-13-1@fresh", "fresh daemon missing".to_owned())
                })?;
                let mut c = fresh.client()?;
                let _ = rpc_ok(&mut c, "session.reset", json!({}))?;
                let imported = rpc_ok(&mut c, "asset.import", json!({"path": export.path}))?;
                if imported["loaded_count"].as_u64().unwrap_or(0) == 0 {
                    return Err(Failure::assert(
                        "M-BB-13-1@reimport-empty",
                        format!("fresh import loaded nothing: {imported}"),
                    ));
                }
                let verify_path = app.work.join("out").join("verify.glb");
                let report = rpc_ok(
                    &mut c,
                    "export.glb",
                    json!({"path": verify_path.to_string_lossy()}),
                )?;
                let triangles = export.objects.len() as u64 * 12;
                if report["triangles"].as_u64() != Some(triangles) {
                    return Err(Failure::mismatch(
                        "M-BB-13-1@reimport-triangles",
                        triangles,
                        report["triangles"].clone(),
                    ));
                }
                let (mut want_min, mut want_max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                for object in &export.objects {
                    let center = [object.center[0], object.center[2], -object.center[1]];
                    let half = [
                        object.size[0] / 2.0,
                        object.size[2] / 2.0,
                        object.size[1] / 2.0,
                    ];
                    for ((min_slot, max_slot), (c, h)) in want_min
                        .iter_mut()
                        .zip(want_max.iter_mut())
                        .zip(center.into_iter().zip(half))
                    {
                        *min_slot = (*min_slot).min(c - h);
                        *max_slot = (*max_slot).max(c + h);
                    }
                }
                let got_min = vec3_json(&report["bounds_yup"]["min"], "M-BB-13-1@reimport-bounds")?;
                let got_max = vec3_json(&report["bounds_yup"]["max"], "M-BB-13-1@reimport-bounds")?;
                if !vec3_close(got_min, want_min, 0.01) || !vec3_close(got_max, want_max, 0.01) {
                    return Err(Failure::assert(
                        "M-BB-13-1@reimport-bounds",
                        format!(
                            "reimport bounds {got_min:?}..{got_max:?} != {want_min:?}..{want_max:?}"
                        ),
                    ));
                }
                Ok(json!({"reimported": export.format, "triangles": triangles}))
            }
            Op::SaveOpenBlend { compress } => {
                let path = app.work.join("out").join("saved.blend");
                let path_str = path.to_string_lossy().into_owned();
                let mut c = app.daemon.client()?;
                let saved = rpc_ok(
                    &mut c,
                    "session.save",
                    json!({"path": path_str, "compress": compress}),
                )?;
                let bytes = saved["bytes"].as_u64().ok_or_else(|| {
                    Failure::assert(
                        "M-BB-13-1@save-bytes",
                        format!("session.save missing bytes: {saved}"),
                    )
                })?;
                let actual = fs::metadata(&path)
                    .map_err(|e| {
                        Failure::assert("M-BB-13-1@blend-file", format!("{}: {e}", path.display()))
                    })?
                    .len();
                if actual != bytes {
                    return Err(Failure::mismatch("M-BB-13-1@save-bytes", bytes, actual));
                }
                let info = read_blend(&path)
                    .map_err(|e| Failure::assert("M-BB-13-1@blend-oracle", format!("{e:#}")))?;
                let want = if compress { "zstd" } else { "none" };
                if info.compressed != want {
                    return Err(Failure::mismatch(
                        "M-BB-13-1@blend-compression",
                        want,
                        info.compressed,
                    ));
                }
                if info.version < 500 || !info.has_dna1 || !info.has_endb {
                    return Err(Failure::assert(
                        "M-BB-13-1@blend-structure",
                        format!(
                            "version={} dna={} endb={}",
                            info.version, info.has_dna1, info.has_endb
                        ),
                    ));
                }
                let opened = rpc_ok(&mut c, "session.open", json!({"path": path_str}))?;
                let count = opened["object_count"].as_u64().unwrap_or(u64::MAX);
                let expected = ctx.state.objects.len() as u64;
                if count != expected {
                    return Err(Failure::mismatch("M-BB-13-1@open-count", expected, count));
                }
                Ok(json!({"saved": bytes, "compress": compress}))
            }
            Op::InvalidExport { kind } => {
                let out_dir = app.work.join("out");
                fs::create_dir_all(&out_dir)
                    .map_err(|e| Failure::assert("M-BB-13-1@mkdir", format!("{e}")))?;
                let before = dir_names(&out_dir);
                let first = ctx.state.objects.first().map_or("Box", |o| o.name.as_str());
                let (ext, mut params, expected) = kind.case(first);
                let target = out_dir.join(format!("invalid_{}.{ext}", kind.tag()));
                if target.exists() {
                    return Err(Failure::assert(
                        "M-BB-13-1@invalid-preexisting",
                        format!("{} unexpectedly exists", target.display()),
                    ));
                }
                params["path"] = json!(target.to_string_lossy());
                let mut c = app.daemon.client()?;
                rpc_err(&mut c, "asset.export", params, expected)?;
                if target.exists() {
                    return Err(Failure::assert(
                        "M-BB-13-1@invalid-wrote",
                        format!("failed export wrote {}", target.display()),
                    ));
                }
                let after = dir_names(&out_dir);
                if before != after {
                    return Err(Failure::mismatch("M-BB-13-1@invalid-dir", before, after));
                }
                Ok(json!({"invalid": kind.tag()}))
            }
        }
    }

    fn check(&self, app: &ModelApp, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let mut c = app.daemon.client()?;
        for object in &ctx.state.objects {
            let mesh = mesh_of(&mut c, &object.name).map_err(|e| {
                Failure::assert(
                    "M-BB-13-1@object-missing",
                    format!("{}: {}", object.name, e.message),
                )
            })?;
            check_mesh("M-BB-13-1", &mesh, object)?;
        }
        if let Some(export) = &ctx.state.last_export {
            let path = Path::new(&export.path);
            let meta = fs::metadata(path).map_err(|e| {
                Failure::assert("M-BB-13-1@export-file", format!("{}: {e}", export.path))
            })?;
            if meta.len() != export.bytes {
                return Err(Failure::mismatch(
                    "M-BB-13-1@export-bytes",
                    export.bytes,
                    meta.len(),
                ));
            }
            verify_export_oracle(path, &export.format, export.objects.len())?;
        }
        let leftovers = staging_leftovers(&app.work);
        if !leftovers.is_empty() {
            return Err(Failure::assert(
                "M-BB-13-1@staging-leftover",
                format!("staging files survived: {leftovers:?}"),
            ));
        }
        Ok(())
    }

    fn daemons<'a>(&self, app: &'a mut ModelApp) -> Vec<&'a mut Daemon> {
        let ModelApp { daemon, fresh, .. } = app;
        let mut daemons = vec![daemon];
        if let Some(fresh) = fresh {
            daemons.push(fresh);
        }
        daemons
    }
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(ImportExportModel)]
}
