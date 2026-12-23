//! `ba spatial.visual_diff` and `ba diff.visual`: pure-Rust 3D BVH geometry diff
//! and multi-view Cycles contact-sheet renderer.

use crate::{client, error::CliError, native, output, session};
use anyhow::{Context, Result, bail, ensure};
use ba_cli::args::Globals;
use ba_core::dom::eval::{EvaluatedMesh, evaluated_meshes};
use ba_core::dom::geom::math::{
    M4, V3, aabb_of, add, column, cross, dot, from_affine, length, normalize, scale, sub,
    transform_point,
};
use ba_core::dom::NativeEngine;
use ba_protocol::Request;
use image::{ImageBuffer, Rgba, RgbaImage};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_TOLERANCE_M: f64 = 0.0005;
const DEFAULT_TILE_W: u32 = 480;
const DEFAULT_TILE_H: u32 = 420;
const DEFAULT_SPP: u32 = 24;

const SRGB_UNCHANGED: [u8; 3] = [0xc8, 0xcc, 0xd4];
const SRGB_REF_CLAY: [u8; 3] = [0xd4, 0xd8, 0xe0];
const SRGB_ADDED: [u8; 3] = [0x2e, 0xcc, 0x71];
const SRGB_MOVED: [u8; 3] = [0xf3, 0x9c, 0x12];
const SRGB_REMOVED: [u8; 3] = [0xe8, 0x43, 0x93];
const SRGB_BG_DARK: [u8; 4] = [20, 24, 31, 255];
const SRGB_PANEL_BG: [u8; 3] = [34, 39, 48];

const HELP: &str = "\
ba spatial.visual_diff (alias: ba diff.visual) — Visual 3D Geometry Diff & Contact Sheet
Usage:
  ba spatial.visual_diff --before <FILE|SNAPSHOT> [--after <FILE|SNAPSHOT>] [--out <DIFF.png>] [OPTIONS]
  ba spatial.visual_diff --json '{\"before\":\"before.blend\",\"after\":\"after.blend\",\"out\":\"diff.png\"}'

Options:
  --before <PATH|SNAP>   Baseline .blend/.glb/.gltf/.obj/.stl path or session snapshot name (required)
  --after <PATH|SNAP>    Candidate .blend/.glb/.gltf/.obj/.stl path or snapshot (defaults to active session)
  --out, -o <PATH.png>   Output multi-view Visual 3D Diff Contact Sheet PNG (default: visual_diff.png)
  --tolerance <METERS>   Surface & transform tolerance in meters (default: 0.0005 = 0.5 mm)
  --views <LIST>         Comma-separated or JSON array of views (before,after,3/4,rear_3/4,front,side,top,diff_3q,diff_ortho)
  --mode <MODE>          overlay (default: color-coded clay + translucent removed ghost) | heatmap | both
  --device <DEV>         GPU | CPU | AUTO (default: GPU on macOS Metal, AUTO elsewhere)
  --spp <N>              Cycles samples per pixel per tile (default: 24)
  --size <WxH>           Per-tile resolution (default: 480x420)
  --render <true|false>  Render contact sheet PNG (default: true; --no-render skips rendering)
  --preset <PRESET>      cycles (default) | workbench (fast pure-Rust rasterizer, no Cycles)
";

pub fn handles(cmd: &str) -> bool {
    matches!(cmd, "spatial.visual_diff" | "diff.visual")
}

pub fn matches_describe(list: &[String]) -> bool {
    list.iter()
        .any(|s| matches!(s.as_str(), "spatial.visual_diff" | "diff.visual"))
}

pub fn describe(globals: &Globals, list: &[String]) -> i32 {
    let full = list.iter().any(|s| s == "--full");
    let name = list
        .iter()
        .find(|s| handles(s))
        .map_or("spatial.visual_diff", String::as_str);
    let mut doc = json!({
        "name": name,
        "aliases": ["spatial.visual_diff", "diff.visual"],
        "category": "spatial",
        "summary": "Pure-Rust 3D BVH geometry diff classifying added, removed, moved, and deformed objects with a multi-view color-coded Cycles contact sheet.",
        "params": {
            "before": "string (required) — path to .blend/.glb/.obj/.stl or snapshot name",
            "after": "string (optional) — path to .blend/.glb/.obj/.stl or snapshot name; defaults to current active session",
            "out": "string (optional, default 'visual_diff.png') — output PNG contact sheet path",
            "tolerance": "number (optional, default 0.0005 = 0.5 mm) — surface/transform tolerance in meters",
            "views": "string[] (optional) — views such as ['before','after','3/4','rear_3/4','side','top'] or ['3/4','front','side','top']",
            "mode": "'overlay' | 'heatmap' | 'both' (default 'overlay')",
            "device": "'GPU' | 'CPU' | 'AUTO'",
            "spp": "integer (default 24)",
            "render": "boolean (default true) — set false to return pure geometry/object diff without rendering",
            "contact_sheet": "boolean (alias for render)",
            "preset": "'cycles' | 'workbench' (default 'cycles') — 'workbench' renders via fast pure-Rust rasterizer without launching Cycles"
        },
        "returns": {
            "identical": "boolean",
            "tolerance_m": "number",
            "out_image": "string",
            "added_objects": "array (emerald green #2ecc71)",
            "removed_objects": "array (translucent magenta ghost #e84393)",
            "moved_objects": "array with exact delta_pos, delta_rot_deg, delta_scale (amber #f39c12)",
            "deformed_objects": "array with exact max_disp_m, mean_disp_m, changed_area_pct, changed_bbox, max_disp_world",
            "unchanged_count": "integer",
            "summary": "string"
        }
    });
    if full {
        doc["examples"] = json!([
            {"before": "before.blend", "after": "after.blend", "out": "diff.png"},
            {"before": "base_snap", "out": "live_diff.png", "tolerance": 0.0005, "mode": "both"}
        ]);
    }
    output::print_json(&doc, globals.pretty);
    0
}

pub fn run(globals: &Globals, cmd: &str, args: &[String]) -> i32 {
    if args.iter().any(|a| matches!(a.as_str(), "-h" | "--help")) {
        output::print_text(HELP);
        return 0;
    }

    let params = match parse_cli_args(args) {
        Ok(p) => p,
        Err(msg) => {
            let err = CliError::validation(msg).with_hint("Run `ba spatial.visual_diff --help`.");
            output::print_error(&err, globals.pretty);
            return err.exit;
        }
    };

    // If active session is needed (omitted `after` or snapshot name) and owned by a live ba-daemon, forward RPC.
    if let Some(daemon_res) = maybe_forward_to_daemon(globals, cmd, &params) {
        return match daemon_res {
            Ok(val) => {
                output::print_json(&val, globals.pretty);
                0
            }
            Err(err) => {
                output::print_error(&err, globals.pretty);
                err.exit
            }
        };
    }

    match execute_local(globals, &params) {
        Ok(val) => {
            output::print_json(&val, globals.pretty);
            0
        }
        Err(e) => {
            let err = CliError::validation(format!("{e:#}"));
            output::print_error(&err, globals.pretty);
            err.exit
        }
    }
}

fn parse_cli_args(args: &[String]) -> std::result::Result<Value, String> {
    let mut map = Map::new();
    let mut positionals: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if tok == "--json" {
            i += 1;
            let raw = args
                .get(i)
                .ok_or_else(|| "--json requires a JSON object string".to_owned())?;
            let parsed: Value =
                serde_json::from_str(raw).map_err(|e| format!("invalid --json payload: {e}"))?;
            let obj = parsed
                .as_object()
                .ok_or_else(|| "--json payload must be a JSON object".to_owned())?;
            for (k, v) in obj {
                map.insert(k.clone(), v.clone());
            }
            i += 1;
            continue;
        }
        if let Some(flag) = tok.strip_prefix("--") {
            if matches!(flag, "no-render" | "no_render" | "no-contact-sheet" | "no_contact_sheet") {
                map.insert("render".into(), Value::Bool(false));
                i += 1;
                continue;
            }
            let (k, inline_v) = flag
                .split_once('=')
                .map_or((flag, None), |(f, v)| (f, Some(v.to_owned())));
            let val_str = match inline_v {
                Some(v) => v,
                None => {
                    i += 1;
                    args.get(i)
                        .cloned()
                        .ok_or_else(|| format!("--{k} expects a value"))?
                }
            };
            apply_flag(&mut map, k, &val_str)?;
            i += 1;
            continue;
        }
        if tok == "-o" {
            i += 1;
            let v = args
                .get(i)
                .cloned()
                .ok_or_else(|| "-o expects an output PNG path".to_owned())?;
            map.insert("out".into(), Value::String(v));
            i += 1;
            continue;
        }
        if tok.starts_with('-') {
            return Err(format!("unknown flag '{tok}'"));
        }
        positionals.push(tok.to_owned());
        i += 1;
    }

    if !positionals.is_empty() && !map.contains_key("before") {
        map.insert("before".into(), Value::String(positionals.remove(0)));
    }
    if !positionals.is_empty() && !map.contains_key("after") {
        map.insert("after".into(), Value::String(positionals.remove(0)));
    }
    if !positionals.is_empty() && !map.contains_key("out") {
        map.insert("out".into(), Value::String(positionals.remove(0)));
    }
    if !positionals.is_empty() {
        return Err(format!("unexpected extra argument '{}'", positionals[0]));
    }

    Ok(Value::Object(map))
}

fn apply_flag(map: &mut Map<String, Value>, key: &str, val: &str) -> std::result::Result<(), String> {
    match key {
        "before" => {
            map.insert("before".into(), Value::String(val.to_owned()));
        }
        "after" => {
            map.insert("after".into(), Value::String(val.to_owned()));
        }
        "out" | "path" => {
            map.insert("out".into(), Value::String(val.to_owned()));
        }
        "tolerance" | "tol" => {
            let n: f64 = val
                .parse()
                .map_err(|_| format!("--{key} expects a float in meters"))?;
            map.insert("tolerance".into(), json!(n));
        }
        "views" => {
            if val.trim_start().starts_with('[') {
                let arr: Value = serde_json::from_str(val)
                    .map_err(|e| format!("invalid --views JSON array: {e}"))?;
                map.insert("views".into(), arr);
            } else {
                let list: Vec<Value> = val
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| Value::String(s.to_owned()))
                    .collect();
                map.insert("views".into(), Value::Array(list));
            }
        }
        "mode" => {
            map.insert("mode".into(), Value::String(val.to_owned()));
        }
        "device" => {
            map.insert("device".into(), Value::String(val.to_owned()));
        }
        "spp" | "samples" => {
            let n: u64 = val
                .parse()
                .map_err(|_| format!("--{key} expects a positive integer"))?;
            map.insert("spp".into(), json!(n));
        }
        "tile-width" | "tile_width" | "width" => {
            let n: u64 = val
                .parse()
                .map_err(|_| format!("--{key} expects a positive integer"))?;
            map.insert("tile_width".into(), json!(n));
        }
        "tile-height" | "tile_height" | "height" => {
            let n: u64 = val
                .parse()
                .map_err(|_| format!("--{key} expects a positive integer"))?;
            map.insert("tile_height".into(), json!(n));
        }
        "size" => {
            let (w_s, h_s) = val
                .split_once('x')
                .or_else(|| val.split_once('X'))
                .ok_or_else(|| "--size expects WxH (e.g. 480x420)".to_owned())?;
            let w: u64 = w_s.parse().map_err(|_| "invalid width in --size")?;
            let h: u64 = h_s.parse().map_err(|_| "invalid height in --size")?;
            map.insert("tile_width".into(), json!(w));
            map.insert("tile_height".into(), json!(h));
        }
        "render" | "contact-sheet" | "contact_sheet" => {
            let b = match val.to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" => true,
                "false" | "0" | "no" => false,
                _ => return Err(format!("--{key} expects true or false")),
            };
            map.insert("render".into(), Value::Bool(b));
        }
        "preset" => {
            map.insert("preset".into(), Value::String(val.to_owned()));
        }
        other => return Err(format!("unknown option '--{other}'")),
    }
    Ok(())
}

fn expand_tilde(raw: &str) -> PathBuf {
    if raw == "~" || raw.starts_with("~/") || (cfg!(windows) && raw.starts_with("~\\")) {
        ba_protocol::platform::expand_home(raw)
    } else {
        PathBuf::from(raw)
    }
}

fn looks_like_snapshot(s: &str) -> bool {
    let p = expand_tilde(s);
    !p.is_file() && !s.contains(['/', '\\', '.'])
}

fn maybe_forward_to_daemon(
    globals: &Globals,
    cmd: &str,
    params: &Value,
) -> Option<std::result::Result<Value, CliError>> {
    let needs_session = params.get("after").is_none_or(Value::is_null)
        || params["before"].as_str().is_some_and(looks_like_snapshot)
        || params["after"].as_str().is_some_and(looks_like_snapshot);
    if !needs_session || globals.native_strict {
        return None;
    }

    // Check if native ba-core store owns this session
    let native_dir = session::runtime_root(globals)
        .join("native")
        .join(format!("session-{}", globals.session_name()));
    if native_dir.join("scene.bin").is_file() || native_dir.join("snapshots").is_dir() {
        let owner_is_daemon = fs::read(native_dir.join("session.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .is_some_and(|v| v["owner"] == "ba-daemon");
        if !owner_is_daemon {
            return None;
        }
    }

    let resolved = session::resolve_for_call(globals, session::Start::Disabled).ok()?;
    let mut conn = client::Client::connect(&resolved.socket_path).ok()?;
    let mut forwarded = params.clone();
    if let Some(obj) = forwarded.as_object_mut() {
        for key in ["before", "after", "out", "path"] {
            if let Some(s) = obj.get(key).and_then(Value::as_str) {
                let p = expand_tilde(s);
                if (key == "out" || key == "path" || p.exists())
                    && let Ok(abs) = std::path::absolute(&p)
                {
                    obj.insert(key.into(), Value::String(abs.to_string_lossy().into_owned()));
                }
            }
        }
    }
    let req = Request {
        id: Some("cli-diff".into()),
        cmd: cmd.to_owned(),
        params: forwarded,
        token: resolved.token,
        protocol: ba_protocol::PROTOCOL_VERSION,
        extensions: None,
    };
    Some(match conn.exchange(&req) {
        Ok(resp) => {
            if let Some(err) = resp.error {
                Err(CliError::new(err.code.as_str(), err.message))
            } else {
                Ok(resp.result.unwrap_or(Value::Null))
            }
        }
        Err(e) => Err(e.into_error()),
    })
}

// ---------------------------------------------------------------------------
// Local Pure-Rust Execution (`NativeEngine` + Parallel `TriBvh` + `ba-cycles-worker`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiffMode {
    Overlay,
    Heatmap,
    Both,
}

impl DiffMode {
    fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.unwrap_or("overlay").to_ascii_lowercase().as_str() {
            "overlay" => Ok(Self::Overlay),
            "heatmap" => Ok(Self::Heatmap),
            "both" => Ok(Self::Both),
            other => bail!("invalid mode '{other}': expected 'overlay', 'heatmap', or 'both'"),
        }
    }
}

struct DiffRequest {
    before: String,
    after: Option<String>,
    out: PathBuf,
    tolerance_m: f64,
    views: Option<Vec<String>>,
    mode: DiffMode,
    device: String,
    spp: u32,
    tile_w: u32,
    tile_h: u32,
    render: bool,
    preset: String,
}

fn parse_request(params: &Value) -> Result<DiffRequest> {
    let obj = params
        .as_object()
        .context("spatial.visual_diff parameters must be a JSON object")?;
    for key in obj.keys() {
        ensure!(
            matches!(
                key.as_str(),
                "before"
                    | "after"
                    | "out"
                    | "path"
                    | "tolerance"
                    | "views"
                    | "mode"
                    | "device"
                    | "spp"
                    | "samples"
                    | "tile_width"
                    | "tile_height"
                    | "width"
                    | "height"
                    | "render"
                    | "contact_sheet"
                    | "preset"
                    | "session"
            ),
            "unknown parameter '{key}' for spatial.visual_diff"
        );
    }

    let before = params
        .get("before")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .context("spatial.visual_diff requires non-empty 'before' path or snapshot name")?
        .to_owned();

    let after = match params.get("after") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
        Some(Value::String(_)) => None,
        Some(_) => bail!("'after' must be a string path or snapshot name"),
    };

    let out_raw = match params.get("out").or_else(|| params.get("path")) {
        None | Some(Value::Null) => "visual_diff.png".to_owned(),
        Some(Value::String(s)) if !s.trim().is_empty() => s.trim().to_owned(),
        Some(_) => bail!("'out' must be a non-empty output PNG path"),
    };
    let out = expand_tilde(&out_raw);

    let tolerance_m = match params.get("tolerance") {
        None | Some(Value::Null) => DEFAULT_TOLERANCE_M,
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite() && *x >= 0.0)
            .context("'tolerance' must be a finite non-negative float in meters")?,
    };

    let views = match params.get("views") {
        None | Some(Value::Null) => None,
        Some(Value::Array(items)) => {
            ensure!(!items.is_empty(), "'views' array must not be empty");
            let mut list = Vec::with_capacity(items.len());
            for item in items {
                let s = item
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("each entry in 'views' must be a non-empty string")?;
                list.push(s.to_owned());
            }
            Some(list)
        }
        Some(Value::String(s)) if !s.trim().is_empty() => Some(
            s.split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(str::to_owned)
                .collect(),
        ),
        Some(_) => bail!("'views' must be an array of view names"),
    };
    if let Some(ref list) = views {
        let _ = expand_views(Some(list))?;
    }

    let mode = DiffMode::parse(params.get("mode").and_then(Value::as_str))?;
    let default_dev = if cfg!(target_os = "macos") {
        "GPU"
    } else {
        "AUTO"
    };
    let device = match params.get("device").and_then(Value::as_str) {
        None => default_dev.to_owned(),
        Some(d) => {
            let up = d.trim().to_ascii_uppercase();
            ensure!(
                matches!(up.as_str(), "AUTO" | "CPU" | "GPU" | "METAL" | "OPTIX"),
                "'device' must be AUTO, CPU, GPU, METAL, or OPTIX"
            );
            up
        }
    };

    let spp = match params.get("spp").or_else(|| params.get("samples")) {
        None | Some(Value::Null) => DEFAULT_SPP,
        Some(v) => v
            .as_u64()
            .filter(|&n| (1..=4096).contains(&n))
            .context("'spp' must be in 1..=4096")? as u32,
    };

    let tile_w = match params.get("tile_width").or_else(|| params.get("width")) {
        None | Some(Value::Null) => DEFAULT_TILE_W,
        Some(v) => v
            .as_u64()
            .filter(|&n| (64..=4096).contains(&n))
            .context("'tile_width' must be in 64..=4096")? as u32,
    };
    let tile_h = match params.get("tile_height").or_else(|| params.get("height")) {
        None | Some(Value::Null) => DEFAULT_TILE_H,
        Some(v) => v
            .as_u64()
            .filter(|&n| (64..=4096).contains(&n))
            .context("'tile_height' must be in 64..=4096")? as u32,
    };

    let render_flag = match params.get("render") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(_) => bail!("'render' must be a boolean"),
    };
    let sheet_flag = match params.get("contact_sheet") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(_) => bail!("'contact_sheet' must be a boolean"),
    };
    let render = render_flag.or(sheet_flag).unwrap_or(true);
    let preset = match params.get("preset") {
        None | Some(Value::Null) => "cycles".to_owned(),
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "cycles" | "default" => "cycles".to_owned(),
            "workbench" | "fast" | "preview" | "software" => "workbench".to_owned(),
            other => bail!("invalid preset '{other}': expected 'cycles' or 'workbench'"),
        },
        Some(_) => bail!("'preset' must be a string ('cycles' or 'workbench')"),
    };

    Ok(DiffRequest {
        before,
        after,
        out,
        tolerance_m,
        views,
        mode,
        device,
        spp,
        tile_w,
        tile_h,
        render,
        preset,
    })
}

#[derive(Clone, Debug)]
struct WorldSurface {
    name: String,
    matrix_world: M4,
    positions: Vec<V3>,
    local_positions: Vec<V3>,
    triangles: Vec<[u32; 3]>,
}

impl WorldSurface {
    fn from_eval(mesh: EvaluatedMesh) -> Self {
        let matrix_world = from_affine(&mesh.transform);
        let local_positions: Vec<V3> = mesh
            .positions
            .iter()
            .map(|&p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
            .collect();
        let positions: Vec<V3> = local_positions
            .iter()
            .map(|&p| transform_point(&matrix_world, p))
            .collect();
        Self {
            name: mesh.name,
            matrix_world,
            positions,
            local_positions,
            triangles: mesh.triangles,
        }
    }

    fn mirrored(&self) -> bool {
        dot(
            column(&self.matrix_world, 0),
            cross(column(&self.matrix_world, 1), column(&self.matrix_world, 2)),
        ) < 0.0
    }

    fn tri(&self, i: usize) -> [V3; 3] {
        self.triangles[i].map(|v| self.positions[v as usize])
    }

    fn tri_normal(&self, i: usize) -> V3 {
        let [a, b, c] = self.tri(i);
        let n = normalize(cross(sub(b, a), sub(c, a)));
        if self.mirrored() {
            scale(n, -1.0)
        } else {
            n
        }
    }

    fn aabb(&self) -> Option<(V3, V3)> {
        aabb_of(&self.positions)
    }

    fn bvh(&self) -> ba_core::dom::geom::TriBvh {
        ba_core::dom::geom::TriBvh::build(&self.positions, &self.triangles)
    }
}

fn is_studio_ground(name: &str) -> bool {
    name == "Studio Ground"
        || name
            .strip_prefix("Studio Ground.")
            .is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
}

fn extract_surfaces(engine: &NativeEngine) -> Result<Vec<WorldSurface>> {
    let snapshot = engine.snapshot();
    let mut seen = std::collections::HashSet::new();
    let mut list: Vec<WorldSurface> = evaluated_meshes(&snapshot)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .into_iter()
        .filter(|m| {
            !m.triangles.is_empty()
                && engine.object_entity_id(&m.name).is_none_or(|id| id == m.entity)
                && seen.insert(m.name.clone())
        })
        .map(WorldSurface::from_eval)
        .collect();
    list.sort_by(|a, b| a.name.cmp(&b.name));
    let has_non_ground = list.iter().any(|s| !is_studio_ground(&s.name));
    if has_non_ground {
        list.retain(|s| !is_studio_ground(&s.name));
    }
    Ok(list)
}

fn native_session_dir(globals: &Globals) -> PathBuf {
    session::runtime_root(globals)
        .join("native")
        .join(format!("session-{}", globals.session_name()))
}

fn load_surfaces_from_session_bin(scene_bin: &Path) -> Result<Vec<WorldSurface>> {
    let tmp = tempfile::Builder::new()
        .prefix("baku-diff-snap-")
        .tempdir()?;
    let sdir = tmp.path().join("sess");
    fs::create_dir_all(&sdir)?;
    fs::copy(scene_bin, sdir.join("scene.bin"))?;
    let blend_path = tmp.path().join("eval.blend");
    native::run_export(&sdir, "session.save", &blend_path)?;
    let engine = NativeEngine::open(&blend_path).map_err(|e| anyhow::anyhow!("{e}"))?;
    extract_surfaces(&engine)
}

fn load_source_surfaces(globals: &Globals, source: Option<&str>) -> Result<Vec<WorldSurface>> {
    let sdir = native_session_dir(globals);
    let Some(raw) = source else {
        let live_bin = sdir.join("scene.bin");
        ensure!(
            live_bin.is_file(),
            "active session '{}' has no open scene; pass --after <file> or open/run a scene first",
            globals.session_name()
        );
        return load_surfaces_from_session_bin(&live_bin);
    };

    if !raw.contains(['/', '\\']) {
        let snap_bin = sdir.join("snapshots").join(format!("{raw}.bin"));
        if snap_bin.is_file() {
            return load_surfaces_from_session_bin(&snap_bin);
        }
    }

    let path = expand_tilde(raw);
    ensure!(
        path.is_file(),
        "scene or snapshot '{}' not found",
        path.display()
    );
    let abs = std::path::absolute(&path)?;
    let ext = abs
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();

    match ext.as_str() {
        "blend" => {
            let engine = NativeEngine::open(&abs).map_err(|e| anyhow::anyhow!("{e}"))?;
            extract_surfaces(&engine)
        }
        "glb" | "gltf" | "obj" | "stl" => {
            let tmp = tempfile::Builder::new()
                .prefix("baku-diff-imp-")
                .tempdir()?;
            let imp_session = tmp.path().join("sess");
            fs::create_dir_all(&imp_session)?;
            let parent = abs
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            native::run_script(
                &imp_session,
                &json!({
                    "code": "ba.shape.doc.clear(); ba.shape.import(params.path);",
                    "params": { "path": abs },
                    "root": parent,
                }),
            )?;
            let blend_path = tmp.path().join("imported.blend");
            native::run_export(&imp_session, "session.save", &blend_path)?;
            let engine = NativeEngine::open(&blend_path).map_err(|e| anyhow::anyhow!("{e}"))?;
            extract_surfaces(&engine)
        }
        other => bail!(
            "unsupported file format '.{other}' for '{}': expected .blend, .glb, .gltf, .obj, or .stl",
            abs.display()
        ),
    }
}

fn execute_local(globals: &Globals, params: &Value) -> Result<Value> {
    let req = parse_request(params)?;
    let t_compute = Instant::now();

    let before_surfaces = load_source_surfaces(globals, Some(&req.before))?;
    let after_surfaces = load_source_surfaces(globals, req.after.as_deref())?;

    let analysis = analyze_scenes(&before_surfaces, &after_surfaces, req.tolerance_m);
    let compute_ms = round3_scalar(t_compute.elapsed().as_secs_f64() * 1000.0);

    if !req.render {
        return Ok(build_json_report(
            &analysis,
            req.tolerance_m,
            None,
            "none",
            compute_ms,
            0.0,
        ));
    }

    let t_render = Instant::now();
    let renderer_used = render_contact_sheet(
        globals,
        &req,
        &before_surfaces,
        &after_surfaces,
        &analysis,
        &req.out,
    )?;
    let render_ms = round3_scalar(t_render.elapsed().as_secs_f64() * 1000.0);

    let out_str = req.out.to_string_lossy().into_owned();
    Ok(build_json_report(
        &analysis,
        req.tolerance_m,
        Some(out_str.as_str()),
        renderer_used,
        compute_ms,
        render_ms,
    ))
}

// ---------------------------------------------------------------------------
// Exact 3D BVH Geometry Classification (Thread-Parallel Pure Rust)
// ---------------------------------------------------------------------------

type Mat3 = [[f64; 3]; 3]; // column-major: m[col][row]

const MAT3_IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn mat3_mul_vec(m: &Mat3, v: V3) -> V3 {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    [
        mat3_mul_vec(a, b[0]),
        mat3_mul_vec(a, b[1]),
        mat3_mul_vec(a, b[2]),
    ]
}

fn mat3_transpose(m: &Mat3) -> Mat3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

fn mat3_det(m: &Mat3) -> f64 {
    dot(m[0], cross(m[1], m[2]))
}

fn mat3_to_euler_xyz_deg(r: &Mat3) -> V3 {
    let sy = (-r[0][2]).clamp(-1.0, 1.0);
    let ry = sy.asin();
    let (rx, rz) = if sy.abs() < 0.999_999 {
        (r[1][2].atan2(r[2][2]), r[0][1].atan2(r[0][0]))
    } else {
        ((-r[2][1]).atan2(r[1][1]), 0.0)
    };
    [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
}

fn rotation_angle_deg(r: &Mat3) -> f64 {
    let trace = r[0][0] + r[1][1] + r[2][2];
    let cos_t = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    cos_t.acos().to_degrees()
}

fn symmetric_eigen_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], Mat3) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let (mut p, mut q) = (0, 1);
        let mut max_off = a[0][1].abs();
        for &(i, j) in &pairs[1..] {
            if a[i][j].abs() > max_off {
                max_off = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let evals = [
        a[order[0]][order[0]].max(0.0),
        a[order[1]][order[1]].max(0.0),
        a[order[2]][order[2]].max(0.0),
    ];
    let col = |idx: usize| normalize([v[0][idx], v[1][idx], v[2][idx]]);
    let c0 = col(order[0]);
    let c1 = col(order[1]);
    let mut c2 = col(order[2]);
    if dot(cross(c0, c1), c2) < 0.0 {
        c2 = scale(c2, -1.0);
    }
    (evals, [c0, c1, c2])
}

fn any_unit_perp(u: V3) -> V3 {
    let axis = if u[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    normalize(cross(u, axis))
}

fn try_fit_similarity(a_pos: &[V3], b_pos: &[V3], fit_eps: f64) -> Option<(Mat3, f64)> {
    if a_pos.len() != b_pos.len() || a_pos.is_empty() {
        return None;
    }
    let inv_n = 1.0 / (a_pos.len() as f64);

    let mut mean_shift = [0.0; 3];
    for (&pa, &pb) in a_pos.iter().zip(b_pos) {
        mean_shift = add(mean_shift, sub(pb, pa));
    }
    mean_shift = scale(mean_shift, inv_n);
    let trans_err = a_pos
        .iter()
        .zip(b_pos)
        .map(|(&pa, &pb)| length(sub(sub(pb, pa), mean_shift)))
        .fold(0.0_f64, f64::max);
    if trans_err <= fit_eps {
        return Some((MAT3_IDENTITY, 1.0));
    }

    let ca = scale(
        a_pos.iter().fold([0.0; 3], |acc, &p| add(acc, p)),
        inv_n,
    );
    let cb = scale(
        b_pos.iter().fold([0.0; 3], |acc, &p| add(acc, p)),
        inv_n,
    );

    let mut var_a = 0.0;
    let mut var_b = 0.0;
    let mut m: Mat3 = [[0.0; 3]; 3];
    for (&pa, &pb) in a_pos.iter().zip(b_pos) {
        let da = sub(pa, ca);
        let db = sub(pb, cb);
        var_a += dot(da, da);
        var_b += dot(db, db);
        for col_i in 0..3 {
            for row_i in 0..3 {
                m[col_i][row_i] += db[row_i] * da[col_i];
            }
        }
    }
    if var_a <= 1e-18 || var_b <= 1e-18 {
        return None;
    }
    let s = (var_b / var_a).sqrt();

    let mt = mat3_transpose(&m);
    let mtm = mat3_mul(&mt, &m);
    let mtm_rows = [
        [mtm[0][0], mtm[1][0], mtm[2][0]],
        [mtm[0][1], mtm[1][1], mtm[2][1]],
        [mtm[0][2], mtm[1][2], mtm[2][2]],
    ];
    let (evals, v_mat) = symmetric_eigen_3x3(mtm_rows);
    let sigmas = [evals[0].sqrt(), evals[1].sqrt(), evals[2].sqrt()];
    if sigmas[0] <= 1e-15 {
        return None;
    }
    let rank_eps = sigmas[0] * 1e-9;
    let u0 = scale(mat3_mul_vec(&m, v_mat[0]), 1.0 / sigmas[0]);
    let u1 = if sigmas[1] > rank_eps {
        let raw = scale(mat3_mul_vec(&m, v_mat[1]), 1.0 / sigmas[1]);
        normalize(sub(raw, scale(u0, dot(u0, raw))))
    } else {
        any_unit_perp(u0)
    };
    if dot(u1, u1) < 0.5 {
        return None;
    }
    let mut u2 = normalize(cross(u0, u1));
    if sigmas[2] > rank_eps {
        let raw2 = scale(mat3_mul_vec(&m, v_mat[2]), 1.0 / sigmas[2]);
        if dot(raw2, u2) < 0.0 {
            u2 = scale(u2, -1.0);
        }
    }
    let u_mat = [u0, u1, u2];
    let vt = mat3_transpose(&v_mat);
    let mut r_mat = mat3_mul(&u_mat, &vt);
    if mat3_det(&r_mat) < 0.0 {
        let u_fixed = [u0, u1, scale(u2, -1.0)];
        r_mat = mat3_mul(&u_fixed, &vt);
    }

    let max_res = a_pos
        .iter()
        .zip(b_pos)
        .map(|(&pa, &pb)| {
            let pred = add(cb, scale(mat3_mul_vec(&r_mat, sub(pa, ca)), s));
            length(sub(pred, pb))
        })
        .fold(0.0_f64, f64::max);

    (max_res <= fit_eps).then_some((r_mat, s))
}

fn matrices_differ(a: &M4, b: &M4) -> bool {
    for c in 0..4 {
        for r in 0..4 {
            if (a[c][r] - b[c][r]).abs() > 1e-7 {
                return true;
            }
        }
    }
    false
}

fn decompose_world_matrices(ma: &M4, mb: &M4) -> Option<(Mat3, V3)> {
    let mut axes_a = [column(ma, 0), column(ma, 1), column(ma, 2)];
    let mut axes_b = [column(mb, 0), column(mb, 1), column(mb, 2)];
    let sa = [length(axes_a[0]), length(axes_a[1]), length(axes_a[2])];
    let sb = [length(axes_b[0]), length(axes_b[1]), length(axes_b[2])];
    if sa.iter().chain(&sb).any(|&l| l <= 1e-10) {
        return None;
    }
    for i in 0..3 {
        axes_a[i] = scale(axes_a[i], 1.0 / sa[i]);
        axes_b[i] = scale(axes_b[i], 1.0 / sb[i]);
    }
    let mut delta_scale = [sb[0] / sa[0], sb[1] / sa[1], sb[2] / sa[2]];
    if mat3_det(&axes_a) < 0.0 {
        axes_a[0] = scale(axes_a[0], -1.0);
        delta_scale[0] = -delta_scale[0];
    }
    if mat3_det(&axes_b) < 0.0 {
        axes_b[0] = scale(axes_b[0], -1.0);
        delta_scale[0] = -delta_scale[0];
    }
    let r_rel = mat3_mul(&axes_b, &mat3_transpose(&axes_a));
    Some((r_rel, delta_scale))
}

#[derive(Clone, Debug)]
struct ObjectAddedRemoved {
    name: String,
    vertices: usize,
    triangles: usize,
    area_m2: f64,
    centroid: V3,
    bbox_min: V3,
    bbox_max: V3,
}

#[derive(Clone, Debug)]
struct ObjectMoved {
    name: String,
    delta_pos: V3,
    delta_distance_m: f64,
    delta_rot_deg: f64,
    delta_rot_euler_deg: V3,
    delta_scale: V3,
    before_centroid: V3,
    after_centroid: V3,
    bbox_min: V3,
    bbox_max: V3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TriClass {
    Unchanged,
    Expanded,
    Shrunk,
}

#[derive(Clone, Debug)]
struct ObjectDeformed {
    name: String,
    max_disp_m: f64,
    mean_disp_m: f64,
    changed_area_pct: f64,
    changed_bbox_min: V3,
    changed_bbox_max: V3,
    max_disp_world: V3,
    change_kind: &'static str,
    max_expand_m: f64,
    max_shrink_m: f64,
    after_tri_class: Vec<TriClass>,
    after_tri_signed: Vec<f64>,
    removed_ghost_tris: Vec<[V3; 3]>,
}

enum PairOutcome {
    Unchanged { name: String },
    Moved { info: ObjectMoved },
    Deformed { info: ObjectDeformed },
}

struct DiffAnalysis {
    identical: bool,
    added: Vec<ObjectAddedRemoved>,
    removed: Vec<ObjectAddedRemoved>,
    moved: Vec<ObjectMoved>,
    deformed: Vec<ObjectDeformed>,
    unchanged_names: Vec<String>,
    max_global_disp_m: f64,
}

fn surface_centroid_and_bounds(s: &WorldSurface) -> (V3, V3, V3, f64) {
    let (min, max) = s.aabb().unwrap_or(([0.0; 3], [0.0; 3]));
    let mut area_sum = 0.0;
    let mut weighted = [0.0; 3];
    for i in 0..s.triangles.len() {
        let [a, b, c] = s.tri(i);
        let area = 0.5 * length(cross(sub(b, a), sub(c, a)));
        let cent = scale(add(add(a, b), c), 1.0 / 3.0);
        area_sum += area;
        weighted = add(weighted, scale(cent, area));
    }
    let centroid = if area_sum > 1e-16 {
        scale(weighted, 1.0 / area_sum)
    } else if !s.positions.is_empty() {
        let sum = s.positions.iter().fold([0.0; 3], |acc, &p| add(acc, p));
        scale(sum, 1.0 / (s.positions.len() as f64))
    } else {
        scale(add(min, max), 0.5)
    };
    (centroid, min, max, area_sum)
}

fn summarize_added_removed(s: &WorldSurface) -> ObjectAddedRemoved {
    let (centroid, bbox_min, bbox_max, area_m2) = surface_centroid_and_bounds(s);
    ObjectAddedRemoved {
        name: s.name.clone(),
        vertices: s.positions.len(),
        triangles: s.triangles.len(),
        area_m2,
        centroid,
        bbox_min,
        bbox_max,
    }
}

struct WeldedTopology {
    unique_points: Vec<V3>,
    closed: bool,
}

fn weld_topology(s: &WorldSurface) -> WeldedTopology {
    let mut map: HashMap<[u64; 3], u32> = HashMap::with_capacity(s.positions.len());
    let mut unique_points: Vec<V3> = Vec::with_capacity(s.positions.len());
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(s.triangles.len() * 2);
    let mut non_degen = 0usize;

    for tri in &s.triangles {
        let mut w = [0u32; 3];
        for (k, &vi) in tri.iter().enumerate() {
            let p = s.positions[vi as usize].map(|x| x + 0.0);
            let key = p.map(f64::to_bits);
            w[k] = *map.entry(key).or_insert_with(|| {
                let id = unique_points.len() as u32;
                unique_points.push(p);
                id
            });
        }
        if w[0] != w[1] && w[1] != w[2] && w[2] != w[0] {
            non_degen += 1;
            for &(u, v) in &[(w[0], w[1]), (w[1], w[2]), (w[2], w[0])] {
                let e = (u.min(v), u.max(v));
                *edge_counts.entry(e).or_insert(0) += 1;
            }
        }
    }

    let closed = non_degen >= 4
        && !edge_counts.is_empty()
        && edge_counts.values().all(|&cnt| cnt >= 2 && cnt % 2 == 0);
    WeldedTopology {
        unique_points,
        closed,
    }
}

fn classify_pair(a: &WorldSurface, b: &WorldSurface, tol: f64) -> PairOutcome {
    let (before_centroid, _, _, _) = surface_centroid_and_bounds(a);
    let (after_centroid, bbox_min, bbox_max, _) = surface_centroid_and_bounds(b);

    if a.triangles == b.triangles && a.positions.len() == b.positions.len() && !a.positions.is_empty() {
        let max_world_diff = a
            .positions
            .iter()
            .zip(&b.positions)
            .map(|(&pa, &pb)| length(sub(pb, pa)))
            .fold(0.0_f64, f64::max);

        if max_world_diff <= tol {
            return PairOutcome::Unchanged {
                name: b.name.clone(),
            };
        }

        let max_local_diff = a
            .local_positions
            .iter()
            .zip(&b.local_positions)
            .map(|(&pa, &pb)| length(sub(pb, pa)))
            .fold(0.0_f64, f64::max);

        if matrices_differ(&a.matrix_world, &b.matrix_world)
            && max_local_diff <= 1e-5
            && let Some((r_rel, delta_scale)) =
                decompose_world_matrices(&a.matrix_world, &b.matrix_world)
        {
            let delta_pos = sub(after_centroid, before_centroid);
            return PairOutcome::Moved {
                info: ObjectMoved {
                    name: b.name.clone(),
                    delta_pos,
                    delta_distance_m: length(delta_pos),
                    delta_rot_deg: rotation_angle_deg(&r_rel),
                    delta_rot_euler_deg: mat3_to_euler_xyz_deg(&r_rel),
                    delta_scale,
                    before_centroid,
                    after_centroid,
                    bbox_min,
                    bbox_max,
                },
            };
        }

        let fit_eps = (tol * 0.35).clamp(1e-5, 0.00025);
        if let Some((r_rel, uniform_scale)) = try_fit_similarity(&a.positions, &b.positions, fit_eps)
        {
            let delta_pos = sub(after_centroid, before_centroid);
            return PairOutcome::Moved {
                info: ObjectMoved {
                    name: b.name.clone(),
                    delta_pos,
                    delta_distance_m: length(delta_pos),
                    delta_rot_deg: rotation_angle_deg(&r_rel),
                    delta_rot_euler_deg: mat3_to_euler_xyz_deg(&r_rel),
                    delta_scale: [uniform_scale, uniform_scale, uniform_scale],
                    before_centroid,
                    after_centroid,
                    bbox_min,
                    bbox_max,
                },
            };
        }
    }

    let bvh_a = a.bvh();
    let bvh_b = b.bvh();
    let weld_a = weld_topology(a);
    let weld_b = weld_topology(b);

    let mut max_disp_m = 0.0_f64;
    let mut max_disp_world = after_centroid;

    for &p in &weld_b.unique_points {
        if let Some(h) = bvh_a.closest_point(p)
            && h.distance > max_disp_m
        {
            max_disp_m = h.distance;
            max_disp_world = p;
        }
    }
    for &q in &weld_a.unique_points {
        if let Some(h) = bvh_b.closest_point(q)
            && h.distance > max_disp_m
        {
            max_disp_m = h.distance;
            max_disp_world = q;
        }
    }

    let mut after_tri_class = Vec::with_capacity(b.triangles.len());
    let mut after_tri_signed = Vec::with_capacity(b.triangles.len());
    let mut weighted_disp_sum = 0.0_f64;
    let mut total_after_area = 0.0_f64;
    let mut changed_after_area = 0.0_f64;
    let mut max_expand_m = 0.0_f64;
    let mut max_shrink_m = 0.0_f64;
    let mut changed_min = [f64::INFINITY; 3];
    let mut changed_max = [f64::NEG_INFINITY; 3];
    let mut has_changed_bounds = false;

    let mut note_pt = |pt: V3| {
        has_changed_bounds = true;
        for k in 0..3 {
            changed_min[k] = changed_min[k].min(pt[k]);
            changed_max[k] = changed_max[k].max(pt[k]);
        }
    };

    for i in 0..b.triangles.len() {
        let [p0, p1, p2] = b.tri(i);
        let cent = scale(add(add(p0, p1), p2), 1.0 / 3.0);
        let area = 0.5 * length(cross(sub(p1, p0), sub(p2, p0)));
        total_after_area += area;

        let samples = [p0, p1, p2, cent];
        let mut best_d = 0.0_f64;
        let mut best_pt = cent;
        let mut best_hit = None;
        let mut sum_d = 0.0_f64;
        for &sp in &samples {
            if let Some(hit) = bvh_a.closest_point(sp) {
                sum_d += hit.distance;
                if hit.distance >= best_d {
                    best_d = hit.distance;
                    best_pt = sp;
                    best_hit = Some(hit);
                }
            }
        }
        if best_d > max_disp_m {
            max_disp_m = best_d;
            max_disp_world = best_pt;
        }
        weighted_disp_sum += area * (sum_d * 0.25);

        if best_d <= tol {
            after_tri_class.push(TriClass::Unchanged);
            after_tri_signed.push(0.0);
        } else {
            changed_after_area += area;
            for &sp in &[p0, p1, p2] {
                if bvh_a.closest_point(sp).is_some_and(|h| h.distance > tol) {
                    note_pt(sp);
                }
            }
            note_pt(best_pt);

            let inside_before = if weld_a.closed {
                bvh_a.contains(best_pt)
            } else if let Some(hit) = best_hit {
                dot(sub(best_pt, hit.point), a.tri_normal(hit.triangle as usize)) < 0.0
            } else {
                false
            };

            if inside_before {
                max_shrink_m = max_shrink_m.max(best_d);
                after_tri_class.push(TriClass::Shrunk);
                after_tri_signed.push(-best_d);
            } else {
                max_expand_m = max_expand_m.max(best_d);
                after_tri_class.push(TriClass::Expanded);
                after_tri_signed.push(best_d);
            }
        }
    }

    let mut removed_ghost_tris = Vec::new();
    let mut removed_ghost_area = 0.0_f64;
    let mut rev_weighted_disp_sum = 0.0_f64;
    let mut total_before_area = 0.0_f64;

    for i in 0..a.triangles.len() {
        let [q0, q1, q2] = a.tri(i);
        let cent = scale(add(add(q0, q1), q2), 1.0 / 3.0);
        let area = 0.5 * length(cross(sub(q1, q0), sub(q2, q0)));
        total_before_area += area;

        let samples = [q0, q1, q2, cent];
        let mut best_d = 0.0_f64;
        let mut best_pt = cent;
        let mut best_hit = None;
        let mut sum_d = 0.0_f64;
        for &sq in &samples {
            if let Some(hit) = bvh_b.closest_point(sq) {
                sum_d += hit.distance;
                if hit.distance >= best_d {
                    best_d = hit.distance;
                    best_pt = sq;
                    best_hit = Some(hit);
                }
            }
        }
        if best_d > max_disp_m {
            max_disp_m = best_d;
            max_disp_world = best_pt;
        }
        rev_weighted_disp_sum += area * (sum_d * 0.25);

        if best_d > tol {
            let outside_after = if weld_b.closed {
                !bvh_b.contains(best_pt)
            } else if let Some(hit) = best_hit {
                dot(sub(best_pt, hit.point), b.tri_normal(hit.triangle as usize)) >= 0.0
            } else {
                true
            };
            if outside_after {
                max_shrink_m = max_shrink_m.max(best_d);
                let mut moved_corners = 0usize;
                for &sq in &[q0, q1, q2] {
                    if bvh_b.closest_point(sq).is_some_and(|h| h.distance > tol) {
                        note_pt(sq);
                        moved_corners += 1;
                    }
                }
                note_pt(best_pt);
                if moved_corners > 0 {
                    removed_ghost_area += area;
                    removed_ghost_tris.push(if a.mirrored() {
                        [q0, q2, q1]
                    } else {
                        [q0, q1, q2]
                    });
                }
            }
        }
    }

    if max_disp_m <= tol {
        return PairOutcome::Unchanged {
            name: b.name.clone(),
        };
    }

    if !has_changed_bounds {
        changed_min = max_disp_world;
        changed_max = max_disp_world;
    }

    let denom_area = (total_after_area + total_before_area).max(1e-16);
    let mean_disp_m = (weighted_disp_sum + rev_weighted_disp_sum) / denom_area;
    let changed_area_pct = if total_after_area > 1e-16 || removed_ghost_area > 1e-16 {
        let num = changed_after_area.max(removed_ghost_area);
        let den = total_after_area.max(total_before_area).max(1e-16);
        ((num / den) * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let change_kind = match (max_expand_m > tol, max_shrink_m > tol) {
        (true, true) => "mixed",
        (true, false) => "expanded",
        (false, true) => "shrunk",
        (false, false) => "deformed",
    };

    PairOutcome::Deformed {
        info: ObjectDeformed {
            name: b.name.clone(),
            max_disp_m,
            mean_disp_m,
            changed_area_pct,
            changed_bbox_min: changed_min,
            changed_bbox_max: changed_max,
            max_disp_world,
            change_kind,
            max_expand_m,
            max_shrink_m,
            after_tri_class,
            after_tri_signed,
            removed_ghost_tris,
        },
    }
}

fn analyze_scenes(before: &[WorldSurface], after: &[WorldSurface], tol: f64) -> DiffAnalysis {
    let before_map: HashMap<&str, &WorldSurface> =
        before.iter().map(|s| (s.name.as_str(), s)).collect();
    let after_map: HashMap<&str, &WorldSurface> =
        after.iter().map(|s| (s.name.as_str(), s)).collect();

    let mut added: Vec<ObjectAddedRemoved> = after
        .iter()
        .filter(|s| !before_map.contains_key(s.name.as_str()))
        .map(summarize_added_removed)
        .collect();
    added.sort_by(|a, b| a.name.cmp(&b.name));

    let mut removed: Vec<ObjectAddedRemoved> = before
        .iter()
        .filter(|s| !after_map.contains_key(s.name.as_str()))
        .map(summarize_added_removed)
        .collect();
    removed.sort_by(|a, b| a.name.cmp(&b.name));

    let mut common_pairs: Vec<(&WorldSurface, &WorldSurface)> = after
        .iter()
        .filter_map(|b| before_map.get(b.name.as_str()).map(|&a| (a, b)))
        .collect();
    common_pairs.sort_by(|(a, _), (b, _)| a.name.cmp(&b.name));

    // Parallelize across hardware cores using std::thread::scope
    let n_threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(common_pairs.len().max(1));
    let mut outcomes: Vec<Option<PairOutcome>> = (0..common_pairs.len()).map(|_| None).collect();
    if n_threads <= 1 || common_pairs.len() <= 2 {
        for (slot, &(a, b)) in outcomes.iter_mut().zip(&common_pairs) {
            *slot = Some(classify_pair(a, b, tol));
        }
    } else {
        let chunk_len = common_pairs.len().div_ceil(n_threads);
        std::thread::scope(|scope| {
            for (pairs_chunk, out_chunk) in common_pairs
                .chunks(chunk_len)
                .zip(outcomes.chunks_mut(chunk_len))
            {
                scope.spawn(move || {
                    for (slot, &(a, b)) in out_chunk.iter_mut().zip(pairs_chunk) {
                        *slot = Some(classify_pair(a, b, tol));
                    }
                });
            }
        });
    }

    let mut moved = Vec::new();
    let mut deformed = Vec::new();
    let mut unchanged_names = Vec::new();
    let mut max_global_disp_m = 0.0_f64;

    for outcome in outcomes.into_iter().flatten() {
        match outcome {
            PairOutcome::Unchanged { name } => unchanged_names.push(name),
            PairOutcome::Moved { info } => {
                max_global_disp_m = max_global_disp_m.max(info.delta_distance_m);
                moved.push(info);
            }
            PairOutcome::Deformed { info } => {
                max_global_disp_m = max_global_disp_m.max(info.max_disp_m);
                deformed.push(info);
            }
        }
    }

    let identical =
        added.is_empty() && removed.is_empty() && moved.is_empty() && deformed.is_empty();

    DiffAnalysis {
        identical,
        added,
        removed,
        moved,
        deformed,
        unchanged_names,
        max_global_disp_m,
    }
}

fn round6(v: f64) -> f64 {
    let r = (v * 1_000_000.0).round() / 1_000_000.0;
    if r == 0.0 { 0.0 } else { r }
}
fn round4(v: f64) -> f64 {
    let r = (v * 10_000.0).round() / 10_000.0;
    if r == 0.0 { 0.0 } else { r }
}
fn round3_scalar(v: f64) -> f64 {
    let r = (v * 1_000.0).round() / 1_000.0;
    if r == 0.0 { 0.0 } else { r }
}
fn round6_v3(v: V3) -> [f64; 3] {
    [round6(v[0]), round6(v[1]), round6(v[2])]
}
fn round4_v3(v: V3) -> [f64; 3] {
    [round4(v[0]), round4(v[1]), round4(v[2])]
}

fn build_json_report(
    analysis: &DiffAnalysis,
    tolerance_m: f64,
    out_image: Option<&str>,
    renderer: &str,
    compute_ms: f64,
    render_ms: f64,
) -> Value {
    let added_json: Vec<Value> = analysis
        .added
        .iter()
        .map(|o| {
            json!({
                "name": o.name,
                "vertices": o.vertices,
                "triangles": o.triangles,
                "area_m2": round6(o.area_m2),
                "centroid": round6_v3(o.centroid),
                "bbox": { "min": round6_v3(o.bbox_min), "max": round6_v3(o.bbox_max) }
            })
        })
        .collect();

    let removed_json: Vec<Value> = analysis
        .removed
        .iter()
        .map(|o| {
            json!({
                "name": o.name,
                "vertices": o.vertices,
                "triangles": o.triangles,
                "area_m2": round6(o.area_m2),
                "centroid": round6_v3(o.centroid),
                "bbox": { "min": round6_v3(o.bbox_min), "max": round6_v3(o.bbox_max) }
            })
        })
        .collect();

    let moved_json: Vec<Value> = analysis
        .moved
        .iter()
        .map(|m| {
            json!({
                "name": m.name,
                "delta_pos": round6_v3(m.delta_pos),
                "delta_distance_m": round6(m.delta_distance_m),
                "delta_rot_deg": round4(m.delta_rot_deg),
                "delta_rot_euler_deg": round4_v3(m.delta_rot_euler_deg),
                "delta_scale": round6_v3(m.delta_scale),
                "before_centroid": round6_v3(m.before_centroid),
                "after_centroid": round6_v3(m.after_centroid),
                "bbox": { "min": round6_v3(m.bbox_min), "max": round6_v3(m.bbox_max) }
            })
        })
        .collect();

    let deformed_json: Vec<Value> = analysis
        .deformed
        .iter()
        .map(|d| {
            json!({
                "name": d.name,
                "change_kind": d.change_kind,
                "max_disp_m": round6(d.max_disp_m),
                "mean_disp_m": round6(d.mean_disp_m),
                "max_expand_m": round6(d.max_expand_m),
                "max_shrink_m": round6(d.max_shrink_m),
                "changed_area_pct": round4(d.changed_area_pct),
                "changed_bbox": {
                    "min": round6_v3(d.changed_bbox_min),
                    "max": round6_v3(d.changed_bbox_max),
                },
                "max_disp_world": round6_v3(d.max_disp_world),
            })
        })
        .collect();

    let summary = if analysis.identical {
        format!(
            "Identical within {:.3} mm tolerance ({} unchanged objects).",
            tolerance_m * 1000.0,
            analysis.unchanged_names.len()
        )
    } else {
        format!(
            "Diff @ {:.3} mm tol: {} added, {} removed, {} moved, {} deformed, {} unchanged (max delta {:.2} mm).",
            tolerance_m * 1000.0,
            analysis.added.len(),
            analysis.removed.len(),
            analysis.moved.len(),
            analysis.deformed.len(),
            analysis.unchanged_names.len(),
            analysis.max_global_disp_m * 1000.0,
        )
    };

    json!({
        "identical": analysis.identical,
        "tolerance_m": tolerance_m,
        "out_image": out_image,
        "diff_path": out_image,
        "rendered": out_image.is_some(),
        "added_objects": added_json,
        "removed_objects": removed_json,
        "moved_objects": moved_json,
        "deformed_objects": deformed_json,
        "unchanged_count": analysis.unchanged_names.len(),
        "summary": summary,
        "renderer": renderer,
        "compute_ms": compute_ms,
        "render_ms": render_ms,
    })
}

// ---------------------------------------------------------------------------
// Multi-View Contact Sheet Rendering (`ba-cycles-worker` + 2x2 SSAA Fallback)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PanelSceneKind {
    BeforeRef,
    AfterRef,
    OverlayDiff,
    HeatmapDiff,
}

#[derive(Clone, Debug)]
struct PanelSpec {
    label: String,
    kind: PanelSceneKind,
    azimuth_deg: f32,
    elevation_deg: f32,
}

type RawViewTuple = (String, PanelSceneKind, f32, f32, bool);
type TriF32 = [[f32; 3]; 3];
type EdgeKey = ([i64; 3], [i64; 3]);
type EdgeEntry = ([f32; 3], [f32; 3], Vec<Vec3f>);

fn expand_views(raw: Option<&[String]>) -> Result<Vec<RawViewTuple>> {
    let default_list: Vec<String> = vec![
        "before".into(),
        "after".into(),
        "3/4".into(),
        "rear_3/4".into(),
        "side".into(),
        "top".into(),
    ];
    let tokens = raw.unwrap_or(&default_list);
    let mut out = Vec::new();
    let mut has_before = false;
    let mut has_after = false;

    for tok in tokens {
        match tok.to_ascii_lowercase().as_str() {
            "before" => {
                has_before = true;
                out.push(("BEFORE (REF 3/4)".into(), PanelSceneKind::BeforeRef, 38.0, 24.0, false));
            }
            "after" => {
                has_after = true;
                out.push(("AFTER (REF 3/4)".into(), PanelSceneKind::AfterRef, 38.0, 24.0, false));
            }
            "3/4" | "diff_3q" | "hero" | "front_3/4" => {
                out.push(("DIFF 3/4 FRONT-RIGHT".into(), PanelSceneKind::OverlayDiff, 38.0, 24.0, false));
            }
            "rear_3/4" | "back_3/4" | "back_3q" | "rear_3q" => {
                out.push(("DIFF 3/4 REAR-LEFT".into(), PanelSceneKind::OverlayDiff, -142.0, 24.0, false));
            }
            "front" => {
                out.push(("DIFF FRONT".into(), PanelSceneKind::OverlayDiff, 0.0, 6.0, false));
            }
            "back" | "rear" => {
                out.push(("DIFF REAR".into(), PanelSceneKind::OverlayDiff, 180.0, 6.0, false));
            }
            "side" | "right" => {
                out.push(("DIFF RIGHT SIDE".into(), PanelSceneKind::OverlayDiff, 90.0, 6.0, false));
            }
            "left" => {
                out.push(("DIFF LEFT SIDE".into(), PanelSceneKind::OverlayDiff, -90.0, 6.0, false));
            }
            "top" => {
                out.push(("DIFF TOP".into(), PanelSceneKind::OverlayDiff, 0.0, 88.0, false));
            }
            "bottom" => {
                out.push(("DIFF BOTTOM".into(), PanelSceneKind::OverlayDiff, 0.0, -88.0, false));
            }
            "diff_ortho" => {
                out.push(("DIFF FRONT".into(), PanelSceneKind::OverlayDiff, 0.0, 6.0, false));
                out.push(("DIFF RIGHT SIDE".into(), PanelSceneKind::OverlayDiff, 90.0, 6.0, false));
                out.push(("DIFF TOP".into(), PanelSceneKind::OverlayDiff, 0.0, 88.0, false));
            }
            other => bail!(
                "unknown view '{other}': expected before, after, 3/4, rear_3/4, front, back, side, left, top, bottom, diff_3q, or diff_ortho"
            ),
        }
    }

    if !has_before || !has_after {
        let mut refs = Vec::new();
        if !has_before {
            refs.push(("BEFORE (REF 3/4)".into(), PanelSceneKind::BeforeRef, 38.0, 24.0, false));
        }
        if !has_after {
            refs.push(("AFTER (REF 3/4)".into(), PanelSceneKind::AfterRef, 38.0, 24.0, false));
        }
        refs.extend(out);
        out = refs;
    }
    Ok(out)
}

fn build_panels(req: &DiffRequest) -> Result<Vec<PanelSpec>> {
    let base = expand_views(req.views.as_deref())?;
    let mut panels = Vec::new();
    match req.mode {
        DiffMode::Overlay => {
            for (label, kind, az, el, _ortho) in base {
                panels.push(PanelSpec {
                    label,
                    kind,
                    azimuth_deg: az,
                    elevation_deg: el,
                });
            }
        }
        DiffMode::Heatmap => {
            for (label, kind, az, el, _ortho) in base {
                let (kind, label) = if kind == PanelSceneKind::OverlayDiff {
                    (PanelSceneKind::HeatmapDiff, label.replacen("DIFF", "HEATMAP", 1))
                } else {
                    (kind, label)
                };
                panels.push(PanelSpec {
                    label,
                    kind,
                    azimuth_deg: az,
                    elevation_deg: el,
                });
            }
        }
        DiffMode::Both => {
            for (label, kind, az, el, _ortho) in &base {
                panels.push(PanelSpec {
                    label: label.clone(),
                    kind: *kind,
                    azimuth_deg: *az,
                    elevation_deg: *el,
                });
            }
            for (label, kind, az, el, _ortho) in base {
                if kind == PanelSceneKind::OverlayDiff {
                    panels.push(PanelSpec {
                        label: label.replacen("DIFF", "HEATMAP", 1),
                        kind: PanelSceneKind::HeatmapDiff,
                        azimuth_deg: az,
                        elevation_deg: el,
                    });
                }
            }
        }
    }
    Ok(panels)
}

#[derive(Clone)]
struct RenderBucket {
    tris: Vec<[[f32; 3]; 3]>,
    srgb: [u8; 3],
    alpha: f32,
    roughness: f32,
    emission: f32,
    wireframe_overlay: bool,
}

fn srgb_u8_to_linear(c: [u8; 3]) -> [f32; 3] {
    c.map(|b| {
        let s = f32::from(b) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    })
}

fn linear_to_srgb_u8(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
}

fn hex_of(rgb: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])
}

fn surface_world_tris_f32(s: &WorldSurface) -> Vec<[[f32; 3]; 3]> {
    let flip = s.mirrored();
    let mut out = Vec::with_capacity(s.triangles.len());
    for i in 0..s.triangles.len() {
        let [a, b, c] = s.tri(i);
        let fa = [a[0] as f32, a[1] as f32, a[2] as f32];
        let fb = [b[0] as f32, b[1] as f32, b[2] as f32];
        let fc = [c[0] as f32, c[1] as f32, c[2] as f32];
        out.push(if flip { [fa, fc, fb] } else { [fa, fb, fc] });
    }
    out
}

fn aabbs_overlap(a: (V3, V3), b: (V3, V3), pad: f64) -> bool {
    (0..3).all(|k| a.0[k] - pad <= b.1[k] && b.0[k] - pad <= a.1[k])
}

fn collect_changed_aabbs(
    before_map: &HashMap<&str, &WorldSurface>,
    analysis: &DiffAnalysis,
) -> Vec<(V3, V3)> {
    let mut boxes = Vec::new();
    for item in &analysis.added {
        boxes.push((item.bbox_min, item.bbox_max));
    }
    for item in &analysis.removed {
        boxes.push((item.bbox_min, item.bbox_max));
    }
    for item in &analysis.moved {
        boxes.push((item.bbox_min, item.bbox_max));
        if let Some(old_s) = before_map.get(item.name.as_str())
            && let Some(bb) = old_s.aabb()
        {
            boxes.push(bb);
        }
    }
    for item in &analysis.deformed {
        boxes.push((item.changed_bbox_min, item.changed_bbox_max));
    }
    boxes
}

fn build_ref_buckets(surfaces: &[WorldSurface]) -> Vec<RenderBucket> {
    let mut tris = Vec::new();
    for s in surfaces {
        tris.extend(surface_world_tris_f32(s));
    }
    if tris.is_empty() {
        return Vec::new();
    }
    vec![RenderBucket {
        tris,
        srgb: SRGB_REF_CLAY,
        alpha: 1.0,
        roughness: 0.58,
        emission: 0.02,
        wireframe_overlay: false,
    }]
}

fn build_overlay_buckets(
    before: &[WorldSurface],
    after: &[WorldSurface],
    analysis: &DiffAnalysis,
) -> Vec<RenderBucket> {
    let before_map: HashMap<&str, &WorldSurface> =
        before.iter().map(|s| (s.name.as_str(), s)).collect();
    let after_map: HashMap<&str, &WorldSurface> =
        after.iter().map(|s| (s.name.as_str(), s)).collect();
    let changed_boxes = collect_changed_aabbs(&before_map, analysis);

    let mut unchanged_solid = Vec::new();
    let mut unchanged_xray = Vec::new();
    let mut added_tris = Vec::new();
    let mut moved_new_tris = Vec::new();
    let mut moved_ghost_tris = Vec::new();
    let mut shrunk_solid_tris = Vec::new();
    let mut removed_ghost_tris = Vec::new();

    for name in &analysis.unchanged_names {
        if let Some(s) = after_map.get(name.as_str()) {
            let overlaps_change = !analysis.identical
                && s.aabb()
                    .is_some_and(|bb| changed_boxes.iter().any(|&cb| aabbs_overlap(bb, cb, 0.002)));
            if overlaps_change {
                unchanged_xray.extend(surface_world_tris_f32(s));
            } else {
                unchanged_solid.extend(surface_world_tris_f32(s));
            }
        }
    }
    for item in &analysis.added {
        if let Some(s) = after_map.get(item.name.as_str()) {
            added_tris.extend(surface_world_tris_f32(s));
        }
    }
    for item in &analysis.removed {
        if let Some(s) = before_map.get(item.name.as_str()) {
            removed_ghost_tris.extend(surface_world_tris_f32(s));
        }
    }
    for item in &analysis.moved {
        if let Some(s_new) = after_map.get(item.name.as_str()) {
            moved_new_tris.extend(surface_world_tris_f32(s_new));
        }
        if let Some(s_old) = before_map.get(item.name.as_str()) {
            moved_ghost_tris.extend(surface_world_tris_f32(s_old));
        }
    }
    for def in &analysis.deformed {
        if let Some(s_after) = after_map.get(def.name.as_str()) {
            for (tri, &cls) in surface_world_tris_f32(s_after)
                .into_iter()
                .zip(&def.after_tri_class)
            {
                match cls {
                    TriClass::Unchanged => unchanged_solid.push(tri),
                    TriClass::Expanded => added_tris.push(tri),
                    TriClass::Shrunk => shrunk_solid_tris.push(tri),
                }
            }
        }
        for &[a, b, c] in &def.removed_ghost_tris {
            removed_ghost_tris.push([
                [a[0] as f32, a[1] as f32, a[2] as f32],
                [b[0] as f32, b[1] as f32, b[2] as f32],
                [c[0] as f32, c[1] as f32, c[2] as f32],
            ]);
        }
    }

    let mut buckets = Vec::new();
    let push_if = |buckets: &mut Vec<RenderBucket>, b: RenderBucket| {
        if !b.tris.is_empty() {
            buckets.push(b);
        }
    };
    push_if(
        &mut buckets,
        RenderBucket {
            tris: unchanged_solid,
            srgb: SRGB_UNCHANGED,
            alpha: if analysis.identical { 1.0 } else { 0.88 },
            roughness: 0.62,
            emission: 0.02,
            wireframe_overlay: false,
        },
    );
    push_if(
        &mut buckets,
        RenderBucket {
            tris: unchanged_xray,
            srgb: SRGB_UNCHANGED,
            alpha: 0.22,
            roughness: 0.58,
            emission: 0.02,
            wireframe_overlay: false,
        },
    );
    push_if(
        &mut buckets,
        RenderBucket {
            tris: added_tris,
            srgb: SRGB_ADDED,
            alpha: 1.0,
            roughness: 0.46,
            emission: 0.38,
            wireframe_overlay: false,
        },
    );
    push_if(
        &mut buckets,
        RenderBucket {
            tris: moved_new_tris,
            srgb: SRGB_MOVED,
            alpha: 1.0,
            roughness: 0.46,
            emission: 0.42,
            wireframe_overlay: false,
        },
    );
    push_if(
        &mut buckets,
        RenderBucket {
            tris: shrunk_solid_tris,
            srgb: SRGB_REMOVED,
            alpha: 1.0,
            roughness: 0.46,
            emission: 0.42,
            wireframe_overlay: false,
        },
    );
    push_if(
        &mut buckets,
        RenderBucket {
            tris: moved_ghost_tris,
            srgb: SRGB_MOVED,
            alpha: 0.24,
            roughness: 0.45,
            emission: 0.12,
            wireframe_overlay: true,
        },
    );
    push_if(
        &mut buckets,
        RenderBucket {
            tris: removed_ghost_tris,
            srgb: SRGB_REMOVED,
            alpha: 0.36,
            roughness: 0.42,
            emission: 0.14,
            wireframe_overlay: true,
        },
    );
    buckets
}

fn heatmap_color(signed_m: f64, tol_m: f64, max_m: f64) -> [u8; 3] {
    if signed_m.abs() <= tol_m {
        return SRGB_UNCHANGED;
    }
    let denom = (max_m - tol_m).max(1e-6);
    let t = ((signed_m.abs() - tol_m) / denom).clamp(0.0, 1.0) as f32;
    let lerp_rgb = |a: [u8; 3], b: [u8; 3], u: f32| -> [u8; 3] {
        let u = u.clamp(0.0, 1.0);
        [
            (f32::from(a[0]) * (1.0 - u) + f32::from(b[0]) * u).round() as u8,
            (f32::from(a[1]) * (1.0 - u) + f32::from(b[1]) * u).round() as u8,
            (f32::from(a[2]) * (1.0 - u) + f32::from(b[2]) * u).round() as u8,
        ]
    };
    if signed_m > 0.0 {
        if t < 0.33 {
            lerp_rgb([45, 212, 191], SRGB_ADDED, t / 0.33)
        } else if t < 0.67 {
            lerp_rgb(SRGB_ADDED, [250, 204, 21], (t - 0.33) / 0.34)
        } else {
            lerp_rgb([250, 204, 21], [255, 87, 34], (t - 0.67) / 0.33)
        }
    } else if t < 0.5 {
        lerp_rgb([96, 165, 250], [129, 140, 248], t / 0.5)
    } else {
        lerp_rgb([129, 140, 248], SRGB_REMOVED, (t - 0.5) / 0.5)
    }
}

fn build_heatmap_buckets(
    before: &[WorldSurface],
    after: &[WorldSurface],
    analysis: &DiffAnalysis,
    tol_m: f64,
) -> Vec<RenderBucket> {
    let before_map: HashMap<&str, &WorldSurface> =
        before.iter().map(|s| (s.name.as_str(), s)).collect();
    let after_map: HashMap<&str, &WorldSurface> =
        after.iter().map(|s| (s.name.as_str(), s)).collect();
    let max_m = analysis.max_global_disp_m.max(tol_m * 2.0);

    let mut unchanged = Vec::new();
    let mut bins: BTreeMap<i32, (Vec<TriF32>, [u8; 3])> = BTreeMap::new();
    let mut ghosts = Vec::new();

    for name in &analysis.unchanged_names {
        if let Some(s) = after_map.get(name.as_str()) {
            unchanged.extend(surface_world_tris_f32(s));
        }
    }
    for item in &analysis.added {
        if let Some(s) = after_map.get(item.name.as_str()) {
            bins.entry(7)
                .or_insert_with(|| (Vec::new(), [255, 87, 34]))
                .0
                .extend(surface_world_tris_f32(s));
        }
    }
    for item in &analysis.removed {
        if let Some(s) = before_map.get(item.name.as_str()) {
            ghosts.extend(surface_world_tris_f32(s));
        }
    }
    for item in &analysis.moved {
        if let Some(s) = after_map.get(item.name.as_str()) {
            let bin = (((item.delta_distance_m - tol_m) / (max_m - tol_m).max(1e-6))
                .clamp(0.0, 1.0)
                * 6.0)
                .round() as i32
                + 1;
            let col = heatmap_color(item.delta_distance_m, tol_m, max_m);
            bins.entry(bin)
                .or_insert_with(|| (Vec::new(), col))
                .0
                .extend(surface_world_tris_f32(s));
        }
    }
    for def in &analysis.deformed {
        if let Some(s_after) = after_map.get(def.name.as_str()) {
            for (tri, &sd) in surface_world_tris_f32(s_after)
                .into_iter()
                .zip(&def.after_tri_signed)
            {
                if sd.abs() <= tol_m {
                    unchanged.push(tri);
                } else {
                    let mag =
                        (((sd.abs() - tol_m) / (max_m - tol_m).max(1e-6)).clamp(0.0, 1.0) * 6.0)
                            .round() as i32
                            + 1;
                    let idx = if sd > 0.0 { mag } else { -mag };
                    let col = heatmap_color(sd, tol_m, max_m);
                    bins.entry(idx).or_insert_with(|| (Vec::new(), col)).0.push(tri);
                }
            }
        }
        for &[a, b, c] in &def.removed_ghost_tris {
            ghosts.push([
                [a[0] as f32, a[1] as f32, a[2] as f32],
                [b[0] as f32, b[1] as f32, b[2] as f32],
                [c[0] as f32, c[1] as f32, c[2] as f32],
            ]);
        }
    }

    let mut out = Vec::new();
    if !unchanged.is_empty() {
        out.push(RenderBucket {
            tris: unchanged,
            srgb: SRGB_UNCHANGED,
            alpha: 0.86,
            roughness: 0.62,
            emission: 0.02,
            wireframe_overlay: false,
        });
    }
    for (_idx, (tris, srgb)) in bins {
        if !tris.is_empty() {
            out.push(RenderBucket {
                tris,
                srgb,
                alpha: 1.0,
                roughness: 0.40,
                emission: 0.16,
                wireframe_overlay: false,
            });
        }
    }
    if !ghosts.is_empty() {
        out.push(RenderBucket {
            tris: ghosts,
            srgb: SRGB_REMOVED,
            alpha: 0.30,
            roughness: 0.45,
            emission: 0.12,
            wireframe_overlay: true,
        });
    }
    out
}

#[derive(Clone, Copy)]
struct Vec3f([f32; 3]);

impl Vec3f {
    fn new(x: f32, y: f32, z: f32) -> Self {
        Self([x, y, z])
    }
    fn splat(v: f32) -> Self {
        Self([v, v, v])
    }
    fn add(self, o: Self) -> Self {
        Self([self.0[0] + o.0[0], self.0[1] + o.0[1], self.0[2] + o.0[2]])
    }
    fn sub(self, o: Self) -> Self {
        Self([self.0[0] - o.0[0], self.0[1] - o.0[1], self.0[2] - o.0[2]])
    }
    fn scale(self, s: f32) -> Self {
        Self([self.0[0] * s, self.0[1] * s, self.0[2] * s])
    }
    fn dot(self, o: Self) -> f32 {
        self.0[0] * o.0[0] + self.0[1] * o.0[1] + self.0[2] * o.0[2]
    }
    fn cross(self, o: Self) -> Self {
        Self([
            self.0[1] * o.0[2] - self.0[2] * o.0[1],
            self.0[2] * o.0[0] - self.0[0] * o.0[2],
            self.0[0] * o.0[1] - self.0[1] * o.0[0],
        ])
    }
    fn len(self) -> f32 {
        self.dot(self).sqrt()
    }
    fn norm(self) -> Self {
        let l = self.len();
        if l > 1e-12 {
            self.scale(1.0 / l)
        } else {
            Self([0.0, 0.0, 0.0])
        }
    }
    fn max(self, o: Self) -> Self {
        Self([
            self.0[0].max(o.0[0]),
            self.0[1].max(o.0[1]),
            self.0[2].max(o.0[2]),
        ])
    }
}

#[derive(Clone, Copy)]
struct FramedCamera {
    eye: Vec3f,
    target: Vec3f,
    right: Vec3f,
    up: Vec3f,
    forward: Vec3f,
    fov_deg: f32,
    fov_y_rad: f32,
    near: f32,
    far: f32,
}

impl FramedCamera {
    fn from_bounds(min: Vec3f, max: Vec3f, az_deg: f32, el_deg: f32, aspect: f32) -> Self {
        let target = min.add(max).scale(0.5);
        let ext = max.sub(min).max(Vec3f::splat(0.02));
        let radius = (ext.len() * 0.5).max(0.02);

        let az = az_deg.to_radians();
        let el = el_deg.to_radians();
        let dir_from_target = Vec3f::new(
            az.sin() * el.cos(),
            -az.cos() * el.cos(),
            el.sin(),
        )
        .norm();

        let lens_mm = 50.0_f32;
        let sensor_x = 36.0_f32;
        let sensor_y = sensor_x / aspect.max(0.25);
        let fov_x_rad = 2.0 * (0.5 * sensor_x / lens_mm).atan();
        let fov_y_rad = 2.0 * (0.5 * sensor_y / lens_mm).atan();
        let half_min_fov = (fov_y_rad.min(fov_x_rad) * 0.5).max(0.15);

        let dist = (radius / half_min_fov.sin()) * 1.16;
        let eye = target.add(dir_from_target.scale(dist));
        let forward = target.sub(eye).norm();
        let world_up = if forward.0[2].abs() > 0.97 {
            Vec3f::new(0.0, 1.0, 0.0)
        } else {
            Vec3f::new(0.0, 0.0, 1.0)
        };
        let right = forward.cross(world_up).norm();
        let up = right.cross(forward).norm();

        Self {
            eye,
            target,
            right,
            up,
            forward,
            fov_deg: fov_x_rad.to_degrees(),
            fov_y_rad,
            near: (dist - radius * 3.0).max(0.001),
            far: dist + radius * 8.0 + 10.0,
        }
    }

    fn project_point(&self, p: Vec3f, width: u32, height: u32) -> Option<(f32, f32)> {
        let rel = p.sub(self.eye);
        let depth = rel.dot(self.forward);
        if depth <= self.near * 0.5 {
            return None;
        }
        let x_cam = rel.dot(self.right);
        let y_cam = rel.dot(self.up);
        let aspect = width as f32 / (height.max(1) as f32);
        let tan_half_y = (self.fov_y_rad * 0.5).tan();
        let tan_half_x = tan_half_y * aspect;
        let ndc_x = x_cam / (depth * tan_half_x);
        let ndc_y = y_cam / (depth * tan_half_y);
        Some((
            (ndc_x * 0.5 + 0.5) * (width as f32),
            (0.5 - ndc_y * 0.5) * (height as f32),
        ))
    }
}

fn unified_scene_bounds(before: &[WorldSurface], after: &[WorldSurface]) -> (Vec3f, Vec3f) {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    let mut any = false;
    for s in before.iter().chain(after.iter()) {
        if let Some((lo, hi)) = s.aabb() {
            any = true;
            for k in 0..3 {
                min[k] = min[k].min(lo[k]);
                max[k] = max[k].max(hi[k]);
            }
        }
    }
    if !any {
        (Vec3f::splat(-0.5), Vec3f::splat(0.5))
    } else {
        (
            Vec3f::new(min[0] as f32, min[1] as f32, min[2] as f32),
            Vec3f::new(max[0] as f32, max[1] as f32, max[2] as f32),
        )
    }
}

/// Render a set of panels using `ba-cycles-worker` via `native::run_script` + `native::run_render`.
fn try_render_kind_cycles(
    buckets: &[RenderBucket],
    cams: &[(usize, FramedCamera)],
    width: u32,
    height: u32,
    spp: u32,
    device: &str,
) -> Result<Vec<(usize, RgbaImage)>> {
    if cams.is_empty() {
        return Ok(Vec::new());
    }
    struct StopGuard(PathBuf);
    impl Drop for StopGuard {
        fn drop(&mut self) {
            native::run_stop(&self.0);
        }
    }
    let tmp = tempfile::Builder::new()
        .prefix("baku-vdiff-render-")
        .tempdir()?;
    let sdir = tmp.path().join("session");
    fs::create_dir_all(&sdir)?;
    let _stop = StopGuard(sdir.clone());

    let mut mesh_specs = Vec::with_capacity(buckets.len());
    for (bi, b) in buckets.iter().enumerate() {
        let mut positions = Vec::with_capacity(b.tris.len() * 3);
        let mut indices = Vec::with_capacity(b.tris.len());
        for (ti, tri) in b.tris.iter().enumerate() {
            let base = (ti * 3) as u32;
            positions.push(tri[0]);
            positions.push(tri[1]);
            positions.push(tri[2]);
            indices.push([base, base + 1, base + 2]);
        }
        mesh_specs.push(json!({
            "name": format!("DiffMesh_{bi}"),
            "positions": positions,
            "indices": indices,
            "hex": hex_of(b.srgb),
            "alpha": b.alpha,
            "roughness": b.roughness,
            "emission": b.emission,
        }));
    }

    let setup_js = r##"
        const { doc, mat, studio, world, box } = ba.shape;
        doc.clear();
        ba.shape._setRes(params.w, params.h);
        if (params.buckets.length === 0) {
            box(0.0001, 0.0001, 0.0001).at([0, 0, -1000]).mat("#222730").put("_EmptyAnchor");
        }
        for (const b of params.buckets) {
            ba.mesh.from_buffers({ name: b.name, positions: b.positions, indices: b.indices });
            const m = mat("matte_plastic", {
                color: b.hex,
                roughness: b.roughness,
                alpha: b.alpha,
                ior: 1.0,
                bump: 0,
                emission: b.emission > 0 ? { color: b.hex, strength: b.emission } : 0,
            });
            doc.toShape(b.name).flat().mat(m).set(b.name);
        }
        studio("clay", { floor: false });
        world({ top: "#1e232d", horizon: "#262c38", bottom: "#161a22", strength: 0.9 });
    "##;
    native::run_script(
        &sdir,
        &json!({
            "code": setup_js,
            "params": { "w": width, "h": height, "buckets": mesh_specs },
        }),
    )?;

    let worker_dev = match device {
        "CPU" => "CPU",
        "GPU" | "METAL" | "OPTIX" => "GPU",
        _ => {
            if cfg!(target_os = "macos") {
                "GPU"
            } else {
                "CPU"
            }
        }
    };

    let mut rendered = Vec::with_capacity(cams.len());
    for (ci, &(panel_idx, cam)) in cams.iter().enumerate() {
        native::run_script(
            &sdir,
            &json!({
                "code": "ba.shape._setRes(params.w, params.h); ba.shape.camera({ at: params.eye, look: params.target, fov: params.fov });",
                "params": {
                    "w": width,
                    "h": height,
                    "eye": cam.eye.0,
                    "target": cam.target.0,
                    "fov": cam.fov_deg,
                }
            }),
        )?;
        let out_tile = tmp.path().join(format!("tile_{ci}.png"));
        native::run_render(
            &sdir,
            "render.frame",
            &json!({
                "path": out_tile,
                "width": width,
                "height": height,
                "samples": spp,
                "device": worker_dev,
                "denoise": spp >= 16,
            }),
        )?;
        let img = image::open(&out_tile)?.to_rgba8();
        rendered.push((panel_idx, img));
    }
    Ok(rendered)
}

fn render_panel_software_ssaa(
    buckets: &[RenderBucket],
    cam: &FramedCamera,
    width: u32,
    height: u32,
) -> RgbaImage {
    let sw = (width * 2) as usize;
    let sh = (height * 2) as usize;
    let bg_lin = srgb_u8_to_linear(SRGB_PANEL_BG);
    let mut color_buf = vec![bg_lin; sw * sh];
    let mut depth_buf = vec![f32::INFINITY; sw * sh];

    let aspect = width as f32 / (height.max(1) as f32);
    let tan_half_y = (cam.fov_y_rad * 0.5).tan();
    let tan_half_x = tan_half_y * aspect;

    let key_dir = cam
        .right
        .scale(-0.45)
        .add(cam.up.scale(0.72))
        .sub(cam.forward.scale(0.52))
        .norm();
    let fill_dir = cam
        .right
        .scale(0.68)
        .add(cam.up.scale(0.30))
        .sub(cam.forward.scale(0.66))
        .norm();
    let rim_dir = cam.up.scale(0.58).add(cam.forward.scale(0.81)).norm();

    let shade_tri = |tri: &[[f32; 3]; 3], bucket: &RenderBucket| -> [f32; 3] {
        let a = Vec3f(tri[0]);
        let b = Vec3f(tri[1]);
        let c = Vec3f(tri[2]);
        let mut n = b.sub(a).cross(c.sub(a)).norm();
        let view_dir = cam.eye.sub(a.add(b).add(c).scale(1.0 / 3.0)).norm();
        if n.dot(view_dir) < 0.0 {
            n = n.scale(-1.0);
        }
        let base = srgb_u8_to_linear(bucket.srgb);
        let k = n.dot(key_dir).max(0.0);
        let f = n.dot(fill_dir).max(0.0);
        let r = n.dot(rim_dir).max(0.0).powi(2);
        let lit = (0.24 + bucket.emission) + 0.72 * k + 0.30 * f + 0.22 * r;
        let h_vec = key_dir.add(view_dir).norm();
        let spec = n.dot(h_vec).max(0.0).powf(24.0) * (1.0 - bucket.roughness) * 0.18;
        [
            base[0] * lit + spec,
            base[1] * lit + spec,
            base[2] * lit + spec,
        ]
    };

    let mut raster_tri = |tri: &[[f32; 3]; 3], lit: [f32; 3], alpha: f32, write_depth: bool| {
        let mut scr = [[0.0f32; 3]; 3];
        for (k, &pt) in tri.iter().enumerate() {
            let rel = Vec3f(pt).sub(cam.eye);
            let z_cam = rel.dot(cam.forward);
            if z_cam <= cam.near * 0.5 {
                return;
            }
            let x_cam = rel.dot(cam.right);
            let y_cam = rel.dot(cam.up);
            let ndc_x = x_cam / (z_cam * tan_half_x);
            let ndc_y = y_cam / (z_cam * tan_half_y);
            let z_norm = (z_cam - cam.near) / (cam.far - cam.near).max(1e-3);
            scr[k] = [
                (ndc_x * 0.5 + 0.5) * (sw as f32),
                (0.5 - ndc_y * 0.5) * (sh as f32),
                z_norm,
            ];
        }
        let min_x = scr[0][0].min(scr[1][0]).min(scr[2][0]).floor().max(0.0) as i32;
        let max_x = scr[0][0]
            .max(scr[1][0])
            .max(scr[2][0])
            .ceil()
            .min((sw - 1) as f32) as i32;
        let min_y = scr[0][1].min(scr[1][1]).min(scr[2][1]).floor().max(0.0) as i32;
        let max_y = scr[0][1]
            .max(scr[1][1])
            .max(scr[2][1])
            .ceil()
            .min((sh - 1) as f32) as i32;
        if min_x > max_x || min_y > max_y {
            return;
        }
        let edge = |a: [f32; 3], b: [f32; 3], px: f32, py: f32| -> f32 {
            (px - a[0]) * (b[1] - a[1]) - (py - a[1]) * (b[0] - a[0])
        };
        let area = edge(scr[0], scr[1], scr[2][0], scr[2][1]);
        if area.abs() < 1e-6 {
            return;
        }
        let inv_area = 1.0 / area;

        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let w0 = edge(scr[1], scr[2], px, py) * inv_area;
                let w1 = edge(scr[2], scr[0], px, py) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                    let z = w0 * scr[0][2] + w1 * scr[1][2] + w2 * scr[2][2];
                    if (0.0..=1.0).contains(&z) {
                        let idx = (y as usize) * sw + (x as usize);
                        if z <= depth_buf[idx] {
                            if write_depth {
                                depth_buf[idx] = z;
                                color_buf[idx] = lit;
                            } else {
                                let dst = color_buf[idx];
                                color_buf[idx] = [
                                    dst[0] * (1.0 - alpha) + lit[0] * alpha,
                                    dst[1] * (1.0 - alpha) + lit[1] * alpha,
                                    dst[2] * (1.0 - alpha) + lit[2] * alpha,
                                ];
                            }
                        }
                    }
                }
            }
        }
    };

    for bucket in buckets.iter().filter(|b| b.alpha >= 0.999) {
        for tri in &bucket.tris {
            raster_tri(tri, shade_tri(tri, bucket), 1.0, true);
        }
    }

    let mut trans_tris: Vec<(f32, &TriF32, [f32; 3], f32)> = Vec::new();
    for bucket in buckets.iter().filter(|b| b.alpha < 0.999) {
        for tri in &bucket.tris {
            let cent = Vec3f(tri[0])
                .add(Vec3f(tri[1]))
                .add(Vec3f(tri[2]))
                .scale(1.0 / 3.0);
            let dist = cent.sub(cam.eye).dot(cam.forward);
            trans_tris.push((dist, tri, shade_tri(tri, bucket), bucket.alpha));
        }
    }
    trans_tris.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, tri, lit, alpha) in trans_tris {
        raster_tri(tri, lit, alpha, false);
    }

    let mut img = RgbaImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let sx = (x * 2) as usize;
            let sy = (y * 2) as usize;
            let c00 = color_buf[sy * sw + sx];
            let c10 = color_buf[sy * sw + sx + 1];
            let c01 = color_buf[(sy + 1) * sw + sx];
            let c11 = color_buf[(sy + 1) * sw + sx + 1];
            let avg = [
                (c00[0] + c10[0] + c01[0] + c11[0]) * 0.25,
                (c00[1] + c10[1] + c01[1] + c11[1]) * 0.25,
                (c00[2] + c10[2] + c01[2] + c11[2]) * 0.25,
            ];
            img.put_pixel(
                x,
                y,
                Rgba([
                    linear_to_srgb_u8(avg[0]),
                    linear_to_srgb_u8(avg[1]),
                    linear_to_srgb_u8(avg[2]),
                    255,
                ]),
            );
        }
    }
    img
}

fn overlay_ghost_wireframes(img: &mut RgbaImage, buckets: &[RenderBucket], cam: &FramedCamera) {
    let (w, h) = img.dimensions();
    let quant = |p: [f32; 3]| -> [i64; 3] {
        [
            (p[0] * 100_000.0).round() as i64,
            (p[1] * 100_000.0).round() as i64,
            (p[2] * 100_000.0).round() as i64,
        ]
    };

    for bucket in buckets.iter().filter(|b| b.wireframe_overlay) {
        let mut edge_normals: HashMap<EdgeKey, EdgeEntry> =
            HashMap::new();
        for tri in &bucket.tris {
            let n = Vec3f(tri[1]).sub(Vec3f(tri[0])).cross(Vec3f(tri[2]).sub(Vec3f(tri[0]))).norm();
            for &(p, q) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let (kp, kq) = (quant(p), quant(q));
                let key = if kp <= kq { (kp, kq) } else { (kq, kp) };
                edge_normals
                    .entry(key)
                    .or_insert_with(|| (p, q, Vec::with_capacity(2)))
                    .2
                    .push(n);
            }
        }
        let cos_crease = 24.0_f32.to_radians().cos();
        for (_k, (p, q, norms)) in edge_normals {
            let is_feature =
                norms.len() == 1 || (norms.len() >= 2 && norms[0].dot(norms[1]) < cos_crease);
            if !is_feature {
                continue;
            }
            if let (Some((x0, y0)), Some((x1, y1))) = (
                cam.project_point(Vec3f(p), w, h),
                cam.project_point(Vec3f(q), w, h),
            ) {
                draw_line_blend(img, x0, y0, x1, y1, bucket.srgb, 0.72);
            }
        }
    }
}

fn draw_line_blend(
    img: &mut RgbaImage,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    rgb: [u8; 3],
    alpha: f32,
) {
    let (w, h) = img.dimensions();
    let dx = x1 - x0;
    let dy = y1 - y0;
    let steps = dx.abs().max(dy.abs()).ceil() as i32;
    if steps <= 0 || steps > 8192 {
        return;
    }
    for i in 0..=steps {
        let t = (i as f32) / (steps as f32);
        let px = (x0 + dx * t).round() as i32;
        let py = (y0 + dy * t).round() as i32;
        if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
            blend_pixel(img, px as u32, py as u32, rgb, alpha);
        }
    }
}

fn blend_pixel(img: &mut RgbaImage, x: u32, y: u32, rgb: [u8; 3], alpha: f32) {
    let dst = img.get_pixel(x, y).0;
    let a = alpha.clamp(0.0, 1.0);
    img.put_pixel(
        x,
        y,
        Rgba([
            (f32::from(dst[0]) * (1.0 - a) + f32::from(rgb[0]) * a).round() as u8,
            (f32::from(dst[1]) * (1.0 - a) + f32::from(rgb[1]) * a).round() as u8,
            (f32::from(dst[2]) * (1.0 - a) + f32::from(rgb[2]) * a).round() as u8,
            255,
        ]),
    );
}

fn fill_rect(img: &mut RgbaImage, x0: u32, y0: u32, rw: u32, rh: u32, rgba: [u8; 4]) {
    let (w, h) = img.dimensions();
    for y in y0..y0.saturating_add(rh).min(h) {
        for x in x0..x0.saturating_add(rw).min(w) {
            if rgba[3] == 255 {
                img.put_pixel(x, y, Rgba(rgba));
            } else {
                blend_pixel(
                    img,
                    x,
                    y,
                    [rgba[0], rgba[1], rgba[2]],
                    f32::from(rgba[3]) / 255.0,
                );
            }
        }
    }
}

fn render_contact_sheet(
    globals: &Globals,
    req: &DiffRequest,
    before: &[WorldSurface],
    after: &[WorldSurface],
    analysis: &DiffAnalysis,
    out_path: &Path,
) -> Result<&'static str> {
    let panels = build_panels(req)?;
    let (b_min, b_max) = unified_scene_bounds(before, after);
    let aspect = req.tile_w as f32 / (req.tile_h.max(1) as f32);

    let before_buckets = build_ref_buckets(before);
    let after_buckets = build_ref_buckets(after);
    let overlay_buckets = build_overlay_buckets(before, after, analysis);
    let heatmap_buckets = if matches!(req.mode, DiffMode::Heatmap | DiffMode::Both) {
        build_heatmap_buckets(before, after, analysis, req.tolerance_m)
    } else {
        Vec::new()
    };

    let mut cams = Vec::with_capacity(panels.len());
    let mut by_before = Vec::new();
    let mut by_after = Vec::new();
    let mut by_overlay = Vec::new();
    let mut by_heatmap = Vec::new();

    for (idx, p) in panels.iter().enumerate() {
        let cam = FramedCamera::from_bounds(b_min, b_max, p.azimuth_deg, p.elevation_deg, aspect);
        cams.push(cam);
        match p.kind {
            PanelSceneKind::BeforeRef => by_before.push((idx, cam)),
            PanelSceneKind::AfterRef => by_after.push((idx, cam)),
            PanelSceneKind::OverlayDiff => by_overlay.push((idx, cam)),
            PanelSceneKind::HeatmapDiff => by_heatmap.push((idx, cam)),
        }
    }

    let render_software = || -> Vec<RgbaImage> {
        let mut tiles = Vec::with_capacity(panels.len());
        for (idx, p) in panels.iter().enumerate() {
            let buckets = match p.kind {
                PanelSceneKind::BeforeRef => &before_buckets,
                PanelSceneKind::AfterRef => &after_buckets,
                PanelSceneKind::OverlayDiff => &overlay_buckets,
                PanelSceneKind::HeatmapDiff => &heatmap_buckets,
            };
            tiles.push(render_panel_software_ssaa(
                buckets,
                &cams[idx],
                req.tile_w,
                req.tile_h,
            ));
        }
        tiles
    };

    let (mut rendered_tiles, renderer_label) = if req.preset == "workbench" {
        (render_software(), "workbench")
    } else {
        let slot_held = std::env::var_os("BA_GPU_SLOT_HELD").is_some_and(|s| !s.is_empty());
        let _gpu_guard = if req.device != "CPU" && !slot_held {
            crate::gpu_cmd::acquire(globals, "spatial.visual_diff").ok().flatten()
        } else {
            None
        };

        let cycles_attempt = (|| -> Result<Vec<RgbaImage>> {
            let mut slots: Vec<Option<RgbaImage>> = (0..panels.len()).map(|_| None).collect();
            for (buckets, group) in [
                (&before_buckets, &by_before),
                (&after_buckets, &by_after),
                (&overlay_buckets, &by_overlay),
                (&heatmap_buckets, &by_heatmap),
            ] {
                for (idx, img) in
                    try_render_kind_cycles(buckets, group, req.tile_w, req.tile_h, req.spp, &req.device)?
                {
                    slots[idx] = Some(img);
                }
            }
            slots
                .into_iter()
                .map(|s| s.context("missing rendered tile"))
                .collect()
        })();

        match cycles_attempt {
            Ok(tiles) => (tiles, "cycles"),
            Err(_) => (render_software(), "software_ssaa"),
        }
    };

    for (idx, (tile, spec)) in rendered_tiles.iter_mut().zip(&panels).enumerate() {
        let buckets = match spec.kind {
            PanelSceneKind::BeforeRef => &before_buckets,
            PanelSceneKind::AfterRef => &after_buckets,
            PanelSceneKind::OverlayDiff => &overlay_buckets,
            PanelSceneKind::HeatmapDiff => &heatmap_buckets,
        };
        overlay_ghost_wireframes(tile, buckets, &cams[idx]);
        let badge_w = ((spec.label.len() as u32) * 12 + 20).min(req.tile_w.saturating_sub(8));
        fill_rect(tile, 8, 8, badge_w, 26, [15, 18, 25, 215]);
        draw_text(tile, 16, 14, &spec.label, [234, 240, 248], 2);
    }

    let cols = if panels.len() <= 2 {
        panels.len().max(1)
    } else if panels.len() == 4 {
        2
    } else {
        3
    };
    let rows = panels.len().div_ceil(cols);
    let gutter = 6u32;
    let header_h = 44u32;
    let legend_h = if matches!(req.mode, DiffMode::Heatmap | DiffMode::Both) {
        76u32
    } else {
        48u32
    };

    let grid_w = (cols as u32) * req.tile_w + gutter * ((cols as u32).saturating_sub(1));
    let grid_h = (rows as u32) * req.tile_h + gutter * ((rows as u32).saturating_sub(1));
    let canvas_w = grid_w + gutter * 2;
    let canvas_h = header_h + grid_h + legend_h + gutter * 2;

    let mut canvas: RgbaImage = ImageBuffer::from_pixel(canvas_w, canvas_h, Rgba(SRGB_BG_DARK));

    fill_rect(&mut canvas, 0, 0, canvas_w, header_h, [14, 18, 24, 255]);
    let status_word = if analysis.identical {
        "IDENTICAL"
    } else {
        "CHANGED"
    };
    let header_text = format!(
        "VISUAL 3D GEOMETRY DIFF [{}]  |  TOL {:.2} MM  |  +{} ADDED  -{} REMOVED  ~{} MOVED  *{} DEFORMED  ={} UNCHANGED",
        status_word,
        req.tolerance_m * 1000.0,
        analysis.added.len(),
        analysis.removed.len(),
        analysis.moved.len(),
        analysis.deformed.len(),
        analysis.unchanged_names.len()
    );
    draw_text(&mut canvas, 14, 15, &header_text, [235, 241, 250], 2);

    for (idx, tile) in rendered_tiles.iter().enumerate() {
        let r = (idx / cols) as u32;
        let c = (idx % cols) as u32;
        let ox = gutter + c * (req.tile_w + gutter);
        let oy = header_h + gutter + r * (req.tile_h + gutter);
        for ty in 0..req.tile_h {
            for tx in 0..req.tile_w {
                canvas.put_pixel(ox + tx, oy + ty, *tile.get_pixel(tx, ty));
            }
        }
    }

    let ly = header_h + grid_h + gutter * 2;
    fill_rect(&mut canvas, 0, ly, canvas_w, legend_h, [14, 18, 24, 255]);
    let legend_items: [([u8; 3], &str); 4] = [
        (SRGB_UNCHANGED, "Gray = Unchanged"),
        (SRGB_ADDED, "Green = Added/Expanded"),
        (SRGB_MOVED, "Amber = Moved"),
        (SRGB_REMOVED, "Magenta = Removed/Shrunk"),
    ];
    let mut lx = 16u32;
    for (swatch, text) in legend_items {
        fill_rect(&mut canvas, lx, ly + 13, 20, 20, [255, 255, 255, 255]);
        fill_rect(
            &mut canvas,
            lx + 2,
            ly + 15,
            16,
            16,
            [swatch[0], swatch[1], swatch[2], 255],
        );
        draw_text(&mut canvas, lx + 28, ly + 16, text, [226, 232, 240], 2);
        lx += 28 + (text.len() as u32) * 12 + 28;
    }

    if matches!(req.mode, DiffMode::Heatmap | DiffMode::Both) {
        let hy = ly + 44;
        let max_mm = (analysis.max_global_disp_m.max(req.tolerance_m * 2.0)) * 1000.0;
        let left_lbl = format!("SIGNED DIST  -{max_mm:.2} MM");
        draw_text(&mut canvas, 16, hy + 4, &left_lbl, [203, 213, 225], 2);
        let bar_x = 16 + (left_lbl.len() as u32) * 12 + 14;
        let bar_w = 320u32.min(canvas_w.saturating_sub(bar_x + 180));
        let max_m = analysis.max_global_disp_m.max(req.tolerance_m * 2.0);
        for bx in 0..bar_w {
            let u = (bx as f64 / (bar_w.max(1) as f64)) * 2.0 - 1.0;
            let c = heatmap_color(u * max_m, req.tolerance_m, max_m);
            fill_rect(&mut canvas, bar_x + bx, hy + 2, 1, 18, [c[0], c[1], c[2], 255]);
        }
        let right_lbl = format!("+{max_mm:.2} MM");
        draw_text(
            &mut canvas,
            bar_x + bar_w + 12,
            hy + 4,
            &right_lbl,
            [203, 213, 225],
            2,
        );
    }

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    canvas.save(out_path)?;
    Ok(renderer_label)
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '*' => [0b00000, 0b10101, 0b01110, 0b11111, 0b01110, 0b10101, 0b00000],
        '~' => [0b00000, 0b00000, 0b01001, 0b10101, 0b10010, 0b00000, 0b00000],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        '(' | '[' => [0b00110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b00110],
        ')' | ']' => [0b01100, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01100],
        _ => [0; 7],
    }
}

fn draw_text(img: &mut RgbaImage, x: u32, y: u32, text: &str, rgb: [u8; 3], scale_px: u32) {
    let (w, h) = img.dimensions();
    let mut cx = x;
    for ch in text.chars() {
        let rows = glyph_5x7(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if (bits >> (4 - rx)) & 1 != 0 {
                    for sy in 0..scale_px {
                        for sx in 0..scale_px {
                            let px = cx + rx * scale_px + sx;
                            let py = y + (ry as u32) * scale_px + sy;
                            if px < w && py < h {
                                img.put_pixel(px, py, Rgba([rgb[0], rgb[1], rgb[2], 255]));
                            }
                        }
                    }
                }
            }
        }
        cx += 6 * scale_px;
        if cx >= w.saturating_sub(6 * scale_px) {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_flags_and_json_parse_cleanly() {
        let args: Vec<String> = vec![
            "--before".into(),
            "a.blend".into(),
            "--after".into(),
            "b.blend".into(),
            "--out".into(),
            "diff.png".into(),
            "--tolerance".into(),
            "0.001".into(),
            "--views".into(),
            "3/4,front,side,top".into(),
            "--mode".into(),
            "both".into(),
        ];
        let parsed = parse_cli_args(&args).unwrap();
        let req = parse_request(&parsed).unwrap();
        assert_eq!(req.before, "a.blend");
        assert_eq!(req.after.as_deref(), Some("b.blend"));
        assert!((req.tolerance_m - 0.001).abs() < 1e-9);
        assert_eq!(req.mode, DiffMode::Both);
        assert_eq!(
            req.views.unwrap(),
            vec!["3/4", "front", "side", "top"]
        );
    }

    #[test]
    fn local_visual_diff_classifies_added_removed_moved_and_deformed() {
        let tmp = tempfile::tempdir().unwrap();
        let rt_dir = tmp.path().join("rt");
        fs::create_dir_all(&rt_dir).unwrap();
        let sdir = tmp.path().join("build");
        fs::create_dir_all(&sdir).unwrap();

        let before_blend = tmp.path().join("before.blend");
        let after_blend = tmp.path().join("after.blend");
        let out_png = tmp.path().join("sheet.png");

        native::run_script(
            &sdir,
            &json!({
                "code": r#"
                    const { box, sphere, cyl, doc } = ba.shape;
                    doc.clear();
                    box(0.4, 0.4, 0.4).at([-0.6, 0, 0.2]).put("UnchangedBox");
                    sphere(0.2).at([0.6, 0, 0.2]).put("RemovedBall");
                    cyl(0.12, 0.4).at([0, -0.5, 0.2]).put("MovedCyl");
                    box(0.3, 0.3, 0.3).at([0, 0.5, 0.15]).put("CarvedBlock");
                "#
            }),
        )
        .unwrap();
        native::run_export(&sdir, "session.save", &before_blend).unwrap();

        native::run_script(
            &sdir,
            &json!({
                "code": r#"
                    const { box, cyl, doc } = ba.shape;
                    doc.clear();
                    box(0.4, 0.4, 0.4).at([-0.6, 0, 0.2]).put("UnchangedBox");
                    box(0.2, 0.2, 0.2).at([0.6, 0.5, 0.1]).put("AddedCube");
                    cyl(0.12, 0.4).at([0.010, -0.5, 0.2]).put("MovedCyl");
                    box(0.3, 0.3, 0.3).at([0, 0.5, 0.15])
                        .cut(box(0.12, 0.12, 0.04).at([0, 0.5, 0.30]))
                        .put("CarvedBlock");
                "#
            }),
        )
        .unwrap();
        native::run_export(&sdir, "session.save", &after_blend).unwrap();

        let parsed = ba_cli::args::parse(&[
            "--runtime-dir".into(),
            rt_dir.display().to_string(),
            "spatial.visual_diff".into(),
        ])
        .unwrap();

        let report = execute_local(
            &parsed.globals,
            &json!({
                "before": before_blend,
                "after": after_blend,
                "out": out_png,
                "device": "CPU",
                "tile_width": 200,
                "tile_height": 160,
                "spp": 4,
            }),
        )
        .unwrap();

        assert_eq!(report["identical"], false, "{report}");
        assert_eq!(report["unchanged_count"], 1, "{report}");
        assert_eq!(report["added_objects"][0]["name"], "AddedCube");
        assert_eq!(report["removed_objects"][0]["name"], "RemovedBall");
        assert_eq!(report["moved_objects"][0]["name"], "MovedCyl");
        let dx = report["moved_objects"][0]["delta_pos"][0].as_f64().unwrap();
        assert!((dx - 0.010).abs() < 1e-4, "dx={dx}");
        assert_eq!(report["deformed_objects"][0]["name"], "CarvedBlock");
        let max_d = report["deformed_objects"][0]["max_disp_m"].as_f64().unwrap();
        assert!((max_d - 0.020).abs() < 1e-3, "max_disp_m={max_d}");
        assert!(out_png.is_file() && fs::metadata(&out_png).unwrap().len() > 1024);
    }

    #[test]
    fn active_session_and_snapshot_diff_and_obj_inputs_work() {
        let tmp = tempfile::tempdir().unwrap();
        let rt_dir = tmp.path().join("rt");
        let sess_dir = rt_dir.join("native/session-default");
        fs::create_dir_all(&sess_dir).unwrap();

        // Build baseline scene and save snapshot 'base_v1'
        native::run_script(
            &sess_dir,
            &json!({
                "code": r#"
                    const { box, cyl, doc } = ba.shape;
                    doc.clear();
                    box(0.5, 0.4, 0.1).z0(0).put("Chassis");
                    cyl(0.08, 0.25).at([0.12, 0.0, 0.225]).put("Turret");
                "#
            }),
        )
        .unwrap();
        let snap_dir = sess_dir.join("snapshots");
        fs::create_dir_all(&snap_dir).unwrap();
        fs::copy(sess_dir.join("scene.bin"), snap_dir.join("base_v1.bin")).unwrap();

        // Edit live session: shift Turret by +8 mm on Y and add Antenna
        native::run_script(
            &sess_dir,
            &json!({
                "code": r#"
                    const { cyl, doc } = ba.shape;
                    doc.update("Turret", { move: [0, 0.008, 0] });
                    cyl(0.015, 0.3).at([-0.15, 0.1, 0.25]).put("Antenna");
                "#
            }),
        )
        .unwrap();

        let parsed = ba_cli::args::parse(&[
            "--runtime-dir".into(),
            rt_dir.display().to_string(),
            "spatial.visual_diff".into(),
        ])
        .unwrap();
        let out_png = tmp.path().join("snap_vs_live.png");
        let report = execute_local(
            &parsed.globals,
            &json!({
                "before": "base_v1",
                "out": out_png,
                "device": "CPU",
                "tile_width": 180,
                "tile_height": 140,
                "spp": 4,
            }),
        )
        .unwrap();

        assert_eq!(report["identical"], false, "{report}");
        assert_eq!(report["unchanged_count"], 1, "{report}");
        assert_eq!(report["added_objects"][0]["name"], "Antenna");
        assert_eq!(report["moved_objects"][0]["name"], "Turret");
        let dy = report["moved_objects"][0]["delta_pos"][1].as_f64().unwrap();
        assert!((dy - 0.008).abs() < 1e-4, "dy={dy}");

        // Also test OBJ before/after inputs
        let obj_a = tmp.path().join("a.obj");
        let obj_b = tmp.path().join("b.obj");
        fs::write(
            &obj_a,
            "o Plate
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f 1 2 3
f 1 3 4
",
        )
        .unwrap();
        fs::write(
            &obj_b,
            "o Plate
v 0 0 0.010
v 1 0 0.010
v 1 1 0.010
v 0 1 0.010
f 1 2 3
f 1 3 4
",
        )
        .unwrap();
        let out_obj_png = tmp.path().join("obj_diff.png");
        let obj_rep = execute_local(
            &parsed.globals,
            &json!({
                "before": obj_a,
                "after": obj_b,
                "out": out_obj_png,
                "device": "CPU",
                "tile_width": 160,
                "tile_height": 120,
                "spp": 2,
            }),
        )
        .unwrap();
        assert_eq!(obj_rep["moved_objects"].as_array().unwrap().len(), 1, "{obj_rep}");
        let dz = obj_rep["moved_objects"][0]["delta_pos"][2].as_f64().unwrap();
        assert!((dz - 0.010).abs() < 1e-4, "dz={dz}");
    }
}