//! spatial.visual_diff: pure-Rust 3D BVH geometry diff and multi-view Cycles contact sheet.

use crate::CommandContext;
use crate::native_assets_ops::files::DirectFiles;
use crate::native_assets_ops::{NativeContext, import as asset_import};
use crate::native_core_ops::geom::capture::{self, Surface};
use crate::native_core_ops::geom::math::{M4, V3, add, column, cross, dot, length, scale, sub};
use crate::native_core_ops::support::{not_found, shim, validation};
use ba_core::SceneStore;
use ba_core::cycles_live::{LiveConfig, LiveRenderer, discover_worker};
use ba_core::dom::{NativeEngine, ResetSpec};
use ba_protocol::{CommandError, ErrorCode};
use ba_scene_graph::{
    Affine, Camera as BsgCamera, Entity, Id, Light as BsgLight, MaterialGraph, Mesh as BsgMesh,
    NULL, Scene as BsgScene,
    shader::{Link as ShaderLink, Node as ShaderNode, Value as ShaderValue},
};
use glam::{DMat3, DVec3, Mat4, Vec3};
use image::{ImageBuffer, Rgba, RgbaImage};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const DEFAULT_TOLERANCE_M: f64 = 0.0005;
const DEFAULT_TILE_W: u32 = 480;
const DEFAULT_TILE_H: u32 = 420;
const DEFAULT_SPP: u32 = 24;

// Semantic sRGB colors from specification:
// Unchanged clay: #c8ccd4
// Added / expanded: #2ecc71
// Moved: #f39c12
// Removed / shrunk: #e84393
const SRGB_UNCHANGED: [u8; 3] = [0xc8, 0xcc, 0xd4];
const SRGB_REF_CLAY: [u8; 3] = [0xd4, 0xd8, 0xe0];
const SRGB_ADDED: [u8; 3] = [0x2e, 0xcc, 0x71];
const SRGB_MOVED: [u8; 3] = [0xf3, 0x9c, 0x12];
const SRGB_REMOVED: [u8; 3] = [0xe8, 0x43, 0x93];
const SRGB_BG_DARK: [u8; 4] = [20, 24, 31, 255];
const SRGB_PANEL_BG: [u8; 3] = [34, 39, 48];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffMode {
    Overlay,
    Heatmap,
    Both,
}

impl DiffMode {
    fn parse(raw: Option<&str>) -> Result<Self, CommandError> {
        match raw.unwrap_or("overlay").to_ascii_lowercase().as_str() {
            "overlay" => Ok(Self::Overlay),
            "heatmap" => Ok(Self::Heatmap),
            "both" => Ok(Self::Both),
            other => Err(validation(format!(
                "Invalid mode '{other}': expected 'overlay', 'heatmap', or 'both'"
            ))),
        }
    }
}

#[derive(Clone, Debug)]
pub struct DiffRequest {
    pub before: String,
    pub after: Option<String>,
    pub out: String,
    pub tolerance_m: f64,
    pub views: Option<Vec<String>>,
    pub mode: DiffMode,
    pub device: String,
    pub spp: u32,
    pub tile_w: u32,
    pub tile_h: u32,
    pub render: bool,
    pub preset: String,
}

pub fn validate(params: &Value) -> Result<Value, CommandError> {
    let obj = if params.is_null() {
        return Err(validation("spatial.visual_diff requires 'before'"));
    } else {
        params
            .as_object()
            .ok_or_else(|| validation("spatial.visual_diff parameters must be a JSON object"))?
    };

    for key in obj.keys() {
        if !matches!(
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
        ) {
            return Err(validation(format!(
                "Unknown parameter '{key}' for spatial.visual_diff"
            )));
        }
    }

    let _ = parse_request(params)?;
    Ok(params.clone())
}

fn parse_request(params: &Value) -> Result<DiffRequest, CommandError> {
    let before = params
        .get("before")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            validation("spatial.visual_diff requires non-empty 'before' path or snapshot name")
        })?
        .to_owned();

    let after = match params.get("after") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
        Some(Value::String(_)) => None,
        Some(_) => return Err(validation("'after' must be a string path or snapshot name")),
    };

    let out = match params.get("out").or_else(|| params.get("path")) {
        None | Some(Value::Null) => "visual_diff.png".to_owned(),
        Some(Value::String(s)) if !s.trim().is_empty() => s.trim().to_owned(),
        Some(_) => return Err(validation("'out' must be a non-empty output PNG path")),
    };

    let tolerance_m = match params.get("tolerance") {
        None | Some(Value::Null) => DEFAULT_TOLERANCE_M,
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite() && *x >= 0.0)
            .ok_or_else(|| validation("'tolerance' must be a finite non-negative number"))?,
    };

    let views = match params.get("views") {
        None | Some(Value::Null) => None,
        Some(Value::Array(items)) => {
            if items.is_empty() {
                return Err(validation("'views' array must not be empty"));
            }
            let mut parsed = Vec::with_capacity(items.len());
            for item in items {
                let s = item
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| validation("each entry in 'views' must be a non-empty string"))?;
                parsed.push(s.to_owned());
            }
            Some(parsed)
        }
        Some(Value::String(s)) if !s.trim().is_empty() => Some(
            s.split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(str::to_owned)
                .collect(),
        ),
        Some(_) => return Err(validation("'views' must be an array of view names")),
    };
    if let Some(ref list) = views {
        let _ = expand_views(Some(list))?;
    }

    let mode = DiffMode::parse(params.get("mode").and_then(Value::as_str))?;

    let device = match params.get("device").and_then(Value::as_str) {
        None => "AUTO".to_owned(),
        Some(d) => {
            let up = d.trim().to_ascii_uppercase();
            if !matches!(up.as_str(), "AUTO" | "CPU" | "GPU" | "METAL" | "OPTIX") {
                return Err(validation(
                    "'device' must be AUTO, CPU, GPU, METAL, or OPTIX",
                ));
            }
            up
        }
    };

    let spp = match params.get("spp").or_else(|| params.get("samples")) {
        None | Some(Value::Null) => DEFAULT_SPP,
        Some(v) => {
            let n = v
                .as_u64()
                .filter(|&n| (1..=4096).contains(&n))
                .ok_or_else(|| validation("'spp' must be an integer in 1..=4096"))?;
            n as u32
        }
    };

    let tile_w = match params.get("tile_width").or_else(|| params.get("width")) {
        None | Some(Value::Null) => DEFAULT_TILE_W,
        Some(v) => v
            .as_u64()
            .filter(|&n| (64..=4096).contains(&n))
            .ok_or_else(|| validation("'tile_width' must be in 64..=4096"))? as u32,
    };
    let tile_h = match params.get("tile_height").or_else(|| params.get("height")) {
        None | Some(Value::Null) => DEFAULT_TILE_H,
        Some(v) => v
            .as_u64()
            .filter(|&n| (64..=4096).contains(&n))
            .ok_or_else(|| validation("'tile_height' must be in 64..=4096"))? as u32,
    };

    let render_flag = match params.get("render") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(_) => return Err(validation("'render' must be a boolean")),
    };
    let sheet_flag = match params.get("contact_sheet") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(_) => return Err(validation("'contact_sheet' must be a boolean")),
    };
    let render = render_flag.or(sheet_flag).unwrap_or(true);
    let preset = match params.get("preset") {
        None | Some(Value::Null) => "cycles".to_owned(),
        Some(Value::String(s)) => {
            let low = s.trim().to_ascii_lowercase();
            match low.as_str() {
                "cycles" | "default" => "cycles".to_owned(),
                "workbench" | "fast" | "preview" | "software" => "workbench".to_owned(),
                other => {
                    return Err(validation(format!(
                        "Invalid preset '{other}': expected 'cycles' or 'workbench'"
                    )));
                }
            }
        }
        Some(_) => return Err(validation("'preset' must be a string ('cycles' or 'workbench')")),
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

pub fn handle(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let req = parse_request(params)?;
    let t_compute = Instant::now();

    let before_surfaces = load_source_surfaces(ctx, &req.before)?;
    let after_surfaces = match &req.after {
        Some(source) => load_source_surfaces(ctx, source)?,
        None => filter_studio_ground(capture::surfaces(ctx.engine)?),
    };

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

    let out_path = resolve_output_path(&req.out)?;
    let t_render = Instant::now();
    let renderer_used = render_contact_sheet(
        &req,
        &before_surfaces,
        &after_surfaces,
        &analysis,
        &out_path,
    )?;
    let render_ms = round3_scalar(t_render.elapsed().as_secs_f64() * 1000.0);

    let out_str = out_path.to_string_lossy().into_owned();
    Ok(build_json_report(
        &analysis,
        req.tolerance_m,
        Some(out_str.as_str()),
        renderer_used,
        compute_ms,
        render_ms,
    ))
}

fn resolve_source_path(raw: &str) -> Result<PathBuf, CommandError> {
    #[cfg(feature = "script")]
    if let Some(jail) = crate::native_script_ops::active_jail()
        .filter(|j| j.root.is_some() || !j.modules.is_empty())
    {
        return jail
            .resolve("spatial.visual_diff", raw, false)
            .map_err(|e| validation(e.to_string()));
    }
    Ok(PathBuf::from(raw))
}

fn resolve_output_path(raw: &str) -> Result<PathBuf, CommandError> {
    #[cfg(feature = "script")]
    if let Some(jail) = crate::native_script_ops::active_jail()
        .filter(|j| j.root.is_some() || !j.modules.is_empty())
    {
        return jail.output("spatial.visual_diff", raw);
    }
    Ok(PathBuf::from(raw))
}

fn is_studio_ground(name: &str) -> bool {
    name == "Studio Ground"
        || name
            .strip_prefix("Studio Ground.")
            .is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
}

fn filter_studio_ground(surfaces: Vec<Surface>) -> Vec<Surface> {
    let has_non_ground = surfaces.iter().any(|s| !is_studio_ground(&s.name));
    if has_non_ground {
        surfaces
            .into_iter()
            .filter(|s| !is_studio_ground(&s.name))
            .collect()
    } else {
        surfaces
    }
}

fn load_source_surfaces(
    ctx: &CommandContext<'_>,
    source: &str,
) -> Result<Vec<Surface>, CommandError> {
    // 1. Check active session snapshots first when source has no path separators and matches a snapshot.
    if !source.contains(['/', '\\'])
        && let Some(meta) = ctx.state.snapshots.get(source)
    {
        let engine = NativeEngine::open(&meta.path).map_err(shim)?;
        return Ok(filter_studio_ground(capture::surfaces(&engine)?));
    }

    let path = resolve_source_path(source)?;
    if !path.is_file() {
        if !source.contains(['/', '\\', '.']) {
            return Err(not_found(format!(
                "Snapshot or scene file '{source}' not found"
            ))
            .with_hint("Pass a valid .blend/.glb/.obj/.stl path or save a snapshot with snapshot.save."));
        }
        return Err(not_found(format!("Scene file '{}' not found", path.display())));
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();

    match ext.as_str() {
        "blend" => {
            let engine = NativeEngine::open(&path).map_err(shim)?;
            Ok(filter_studio_ground(capture::surfaces(&engine)?))
        }
        "glb" | "gltf" | "obj" | "stl" | "fbx" => {
            let mut engine = NativeEngine::new().map_err(shim)?;
            engine.reset(ResetSpec::default()).map_err(shim)?;
            let mut files = DirectFiles;
            let mut asset_ctx = NativeContext {
                engine: &mut engine,
                files: &mut files,
            };
            asset_import::asset_import(&mut asset_ctx, &json!({ "path": path }))?;
            Ok(filter_studio_ground(capture::surfaces(&engine)?))
        }
        other => Err(validation(format!(
            "Unsupported file extension '.{other}' for '{}': expected .blend, .glb, .gltf, .obj, or .stl",
            path.display()
        ))),
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust 3D BVH Geometry Diff Analysis
// ---------------------------------------------------------------------------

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
    Unchanged {
        name: String,
    },
    Moved {
        info: ObjectMoved,
    },
    Deformed {
        info: ObjectDeformed,
    },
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

fn surface_centroid_and_bounds(s: &Surface) -> (V3, V3, V3, f64) {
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

fn summarize_added_removed(s: &Surface) -> ObjectAddedRemoved {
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

fn analyze_scenes(before: &[Surface], after: &[Surface], tol: f64) -> DiffAnalysis {
    let before_map: HashMap<&str, &Surface> = before.iter().map(|s| (s.name.as_str(), s)).collect();
    let after_map: HashMap<&str, &Surface> = after.iter().map(|s| (s.name.as_str(), s)).collect();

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

    let mut common_pairs: Vec<(&Surface, &Surface)> = after
        .iter()
        .filter_map(|b| before_map.get(b.name.as_str()).map(|&a| (a, b)))
        .collect();
    common_pairs.sort_by(|(a, _), (b, _)| a.name.cmp(&b.name));

    let outcomes: Vec<PairOutcome> = common_pairs
        .par_iter()
        .map(|&(a, b)| classify_pair(a, b, tol))
        .collect();

    let mut moved = Vec::new();
    let mut deformed = Vec::new();
    let mut unchanged_names = Vec::new();
    let mut max_global_disp_m = 0.0_f64;

    for outcome in outcomes {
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

fn mat3_to_euler_xyz_deg(r: DMat3) -> V3 {
    // Extrinsic XYZ / intrinsic ZYX: R = Rz(z) * Ry(y) * Rx(x)
    let sy = (-r.col(0).z).clamp(-1.0, 1.0);
    let ry = sy.asin();
    let (rx, rz) = if sy.abs() < 0.999_999 {
        let rx = r.col(1).z.atan2(r.col(2).z);
        let rz = r.col(0).y.atan2(r.col(0).x);
        (rx, rz)
    } else {
        let rx = (-r.col(2).y).atan2(r.col(1).y);
        (rx, 0.0)
    };
    [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
}

fn rotation_angle_deg(r: DMat3) -> f64 {
    let trace = r.col(0).x + r.col(1).y + r.col(2).z;
    let cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    cos_theta.acos().to_degrees()
}

/// Exact 3x3 symmetric Jacobi eigendecomposition for `S = M^T M`.
fn symmetric_eigen_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], DMat3) {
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
    let col = |idx: usize| DVec3::new(v[0][idx], v[1][idx], v[2][idx]);
    let c0 = col(order[0]).normalize_or_zero();
    let c1 = col(order[1]).normalize_or_zero();
    let mut c2 = col(order[2]).normalize_or_zero();
    if c0.cross(c1).dot(c2) < 0.0 {
        c2 = -c2;
    }
    (evals, DMat3::from_cols(c0, c1, c2))
}

fn any_unit_perp(u: DVec3) -> DVec3 {
    let axis = if u.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
    u.cross(axis).normalize()
}

/// Fit `b_pos[i] ≈ cb + s * R * (a_pos[i] - ca)` for proper rotation `R in SO(3)` and `s > 0`.
fn try_fit_similarity(a_pos: &[V3], b_pos: &[V3], fit_eps: f64) -> Option<(DMat3, f64)> {
    if a_pos.len() != b_pos.len() || a_pos.is_empty() {
        return None;
    }
    let inv_n = 1.0 / (a_pos.len() as f64);

    // 1. Fast pure-translation check
    let mut mean_shift = DVec3::ZERO;
    for (&pa, &pb) in a_pos.iter().zip(b_pos) {
        mean_shift += DVec3::from_array(pb) - DVec3::from_array(pa);
    }
    mean_shift *= inv_n;
    let trans_err = a_pos
        .iter()
        .zip(b_pos)
        .map(|(&pa, &pb)| {
            ((DVec3::from_array(pb) - DVec3::from_array(pa)) - mean_shift).length()
        })
        .fold(0.0_f64, f64::max);
    if trans_err <= fit_eps {
        return Some((DMat3::IDENTITY, 1.0));
    }

    // 2. General Umeyama / Kabsch 3D similarity fit
    let ca = a_pos
        .iter()
        .fold(DVec3::ZERO, |s, &p| s + DVec3::from_array(p))
        * inv_n;
    let cb = b_pos
        .iter()
        .fold(DVec3::ZERO, |s, &p| s + DVec3::from_array(p))
        * inv_n;

    let mut var_a = 0.0;
    let mut var_b = 0.0;
    let mut m = DMat3::ZERO;
    for (&pa, &pb) in a_pos.iter().zip(b_pos) {
        let da = DVec3::from_array(pa) - ca;
        let db = DVec3::from_array(pb) - cb;
        var_a += da.length_squared();
        var_b += db.length_squared();
        m += DMat3::from_cols(db * da.x, db * da.y, db * da.z);
    }
    if var_a <= 1e-18 || var_b <= 1e-18 {
        return None;
    }
    let s = (var_b / var_a).sqrt();

    let mtm = m.transpose() * m;
    let mtm_arr = [
        [mtm.col(0).x, mtm.col(1).x, mtm.col(2).x],
        [mtm.col(0).y, mtm.col(1).y, mtm.col(2).y],
        [mtm.col(0).z, mtm.col(1).z, mtm.col(2).z],
    ];
    let (evals, v_mat) = symmetric_eigen_3x3(mtm_arr);
    let sigmas = [evals[0].sqrt(), evals[1].sqrt(), evals[2].sqrt()];
    if sigmas[0] <= 1e-15 {
        return None;
    }
    let rank_eps = sigmas[0] * 1e-9;
    let u0 = (m * v_mat.col(0)) / sigmas[0];
    let u1 = if sigmas[1] > rank_eps {
        let raw = (m * v_mat.col(1)) / sigmas[1];
        (raw - u0 * u0.dot(raw)).normalize_or_zero()
    } else {
        any_unit_perp(u0)
    };
    if u1.length_squared() < 0.5 {
        return None;
    }
    let mut u2 = u0.cross(u1).normalize_or_zero();
    if sigmas[2] > rank_eps {
        let raw2 = (m * v_mat.col(2)) / sigmas[2];
        if raw2.dot(u2) < 0.0 {
            u2 = -u2;
        }
    }
    let u_mat = DMat3::from_cols(u0, u1, u2);
    let mut r_mat = u_mat * v_mat.transpose();
    if r_mat.determinant() < 0.0 {
        let u_fixed = DMat3::from_cols(u0, u1, -u2);
        r_mat = u_fixed * v_mat.transpose();
    }

    let max_residual = a_pos
        .iter()
        .zip(b_pos)
        .map(|(&pa, &pb)| {
            let pred = cb + s * (r_mat * (DVec3::from_array(pa) - ca));
            (pred - DVec3::from_array(pb)).length()
        })
        .fold(0.0_f64, f64::max);

    (max_residual <= fit_eps).then_some((r_mat, s))
}

fn decompose_world_matrices(ma: &M4, mb: &M4) -> Option<(DMat3, V3)> {
    let col_vec = |m: &M4, i: usize| DVec3::from_array(column(m, i));
    let mut axes_a = [col_vec(ma, 0), col_vec(ma, 1), col_vec(ma, 2)];
    let mut axes_b = [col_vec(mb, 0), col_vec(mb, 1), col_vec(mb, 2)];
    let sa = [axes_a[0].length(), axes_a[1].length(), axes_a[2].length()];
    let sb = [axes_b[0].length(), axes_b[1].length(), axes_b[2].length()];
    if sa.iter().chain(&sb).any(|&len| len <= 1e-10) {
        return None;
    }
    for i in 0..3 {
        axes_a[i] /= sa[i];
        axes_b[i] /= sb[i];
    }
    let mut ra = DMat3::from_cols(axes_a[0], axes_a[1], axes_a[2]);
    let mut rb = DMat3::from_cols(axes_b[0], axes_b[1], axes_b[2]);
    let mut delta_scale = [sb[0] / sa[0], sb[1] / sa[1], sb[2] / sa[2]];
    if ra.determinant() < 0.0 {
        ra = DMat3::from_cols(-axes_a[0], axes_a[1], axes_a[2]);
        delta_scale[0] = -delta_scale[0];
    }
    if rb.determinant() < 0.0 {
        rb = DMat3::from_cols(-axes_b[0], axes_b[1], axes_b[2]);
        delta_scale[0] = -delta_scale[0];
    }
    let r_rel = rb * ra.transpose();
    Some((r_rel, delta_scale))
}

/// Weld duplicate UV/normal seam vertices and determine whether the triangle soup is watertight.
struct WeldedTopology {
    unique_points: Vec<V3>,
    closed: bool,
}

fn weld_topology(s: &Surface) -> WeldedTopology {
    let mut map: HashMap<[u64; 3], u32> = HashMap::with_capacity(s.positions.len());
    let mut unique_points: Vec<V3> = Vec::with_capacity(s.positions.len());
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(s.triangles.len() * 2);
    let mut non_degen_faces = 0usize;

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
            non_degen_faces += 1;
            for &(u, v) in &[(w[0], w[1]), (w[1], w[2]), (w[2], w[0])] {
                let e = (u.min(v), u.max(v));
                *edge_counts.entry(e).or_insert(0) += 1;
            }
        }
    }

    let closed = non_degen_faces >= 4
        && !edge_counts.is_empty()
        && edge_counts.values().all(|&cnt| cnt >= 2 && cnt % 2 == 0);

    WeldedTopology {
        unique_points,
        closed,
    }
}

fn classify_pair(a: &Surface, b: &Surface, tol: f64) -> PairOutcome {
    let (before_centroid, _, _, _) = surface_centroid_and_bounds(a);
    let (after_centroid, bbox_min, bbox_max, _) = surface_centroid_and_bounds(b);

    // 1. Same-topology fast checks (Unchanged or Rigid/Affine Move)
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
                    delta_rot_deg: rotation_angle_deg(r_rel),
                    delta_rot_euler_deg: mat3_to_euler_xyz_deg(r_rel),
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
                    delta_rot_deg: rotation_angle_deg(r_rel),
                    delta_rot_euler_deg: mat3_to_euler_xyz_deg(r_rel),
                    delta_scale: [uniform_scale, uniform_scale, uniform_scale],
                    before_centroid,
                    after_centroid,
                    bbox_min,
                    bbox_max,
                },
            };
        }
    }

    // 2. General BVH forward & reverse nearest-surface distance evaluation
    let bvh_a = a.bvh();
    let bvh_b = b.bvh();
    let weld_a = weld_topology(a);
    let weld_b = weld_topology(b);

    let fwd_vert_dists: Vec<(f64, V3)> = weld_b
        .unique_points
        .iter()
        .map(|&p| {
            let d = bvh_a.closest_point(p).map_or(0.0, |h| h.distance);
            (d, p)
        })
        .collect();

    let rev_vert_dists: Vec<(f64, V3)> = weld_a
        .unique_points
        .iter()
        .map(|&q| {
            let d = bvh_b.closest_point(q).map_or(0.0, |h| h.distance);
            (d, q)
        })
        .collect();

    // Per-triangle evaluation on `after` (forward)
    let mut max_disp_m = 0.0_f64;
    let mut max_disp_world = after_centroid;
    for &(d, p) in fwd_vert_dists.iter().chain(rev_vert_dists.iter()) {
        if d > max_disp_m {
            max_disp_m = d;
            max_disp_world = p;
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

    let mut note_changed_pt = |pt: V3| {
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
                    note_changed_pt(sp);
                }
            }
            note_changed_pt(best_pt);

            let inside_before = if weld_a.closed {
                bvh_a.contains(best_pt)
            } else if let Some(hit) = best_hit {
                let n_a = a.tri_normal(hit.triangle as usize);
                dot(sub(best_pt, hit.point), n_a) < 0.0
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

    // Reverse triangle pass on `before` to capture missing/shrunk outer ghost shell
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
                let n_b = b.tri_normal(hit.triangle as usize);
                dot(sub(best_pt, hit.point), n_b) >= 0.0
            } else {
                true
            };

            if outside_after {
                max_shrink_m = max_shrink_m.max(best_d);
                let mut moved_corners = 0usize;
                for &sq in &[q0, q1, q2] {
                    if bvh_b.closest_point(sq).is_some_and(|h| h.distance > tol) {
                        note_changed_pt(sq);
                        moved_corners += 1;
                    }
                }
                note_changed_pt(best_pt);
                if moved_corners > 0 {
                    removed_ghost_area += area;
                    removed_ghost_tris.push(if a.mirrored() { [q0, q2, q1] } else { [q0, q1, q2] });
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

// ---------------------------------------------------------------------------
// Compact Quantitative JSON Report
// ---------------------------------------------------------------------------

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
                "bbox": {
                    "min": round6_v3(o.bbox_min),
                    "max": round6_v3(o.bbox_max),
                }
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
                "bbox": {
                    "min": round6_v3(o.bbox_min),
                    "max": round6_v3(o.bbox_max),
                }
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
                "bbox": {
                    "min": round6_v3(m.bbox_min),
                    "max": round6_v3(m.bbox_max),
                }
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
// Multi-View Visual 3D Diff Contact Sheet Builder (Cycles + SSAA Fallback)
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
    ortho: bool,
}

type RawViewTuple = (String, PanelSceneKind, f32, f32, bool);
type TriF32 = [[f32; 3]; 3];
type EdgeKey = ([i64; 3], [i64; 3]);
type EdgeEntry = ([f32; 3], [f32; 3], Vec<Vec3>);

fn expand_views(raw: Option<&[String]>) -> Result<Vec<RawViewTuple>, CommandError> {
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
                out.push(("DIFF FRONT".into(), PanelSceneKind::OverlayDiff, 0.0, 0.0, true));
            }
            "back" | "rear" => {
                out.push(("DIFF REAR".into(), PanelSceneKind::OverlayDiff, 180.0, 0.0, true));
            }
            "side" | "right" => {
                out.push(("DIFF RIGHT SIDE".into(), PanelSceneKind::OverlayDiff, 90.0, 0.0, true));
            }
            "left" => {
                out.push(("DIFF LEFT SIDE".into(), PanelSceneKind::OverlayDiff, -90.0, 0.0, true));
            }
            "top" => {
                out.push(("DIFF TOP".into(), PanelSceneKind::OverlayDiff, 0.0, 89.0, true));
            }
            "bottom" => {
                out.push(("DIFF BOTTOM".into(), PanelSceneKind::OverlayDiff, 0.0, -89.0, true));
            }
            "diff_ortho" => {
                out.push(("DIFF FRONT".into(), PanelSceneKind::OverlayDiff, 0.0, 0.0, true));
                out.push(("DIFF RIGHT SIDE".into(), PanelSceneKind::OverlayDiff, 90.0, 0.0, true));
                out.push(("DIFF TOP".into(), PanelSceneKind::OverlayDiff, 0.0, 89.0, true));
            }
            other => {
                return Err(validation(format!(
                    "Unknown view '{other}': expected before, after, 3/4, rear_3/4, front, back, side, left, top, bottom, diff_3q, or diff_ortho"
                )));
            }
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

fn build_panels(req: &DiffRequest) -> Result<Vec<PanelSpec>, CommandError> {
    let base = expand_views(req.views.as_deref())?;
    let mut panels = Vec::new();
    match req.mode {
        DiffMode::Overlay => {
            for (label, kind, az, el, ortho) in base {
                panels.push(PanelSpec {
                    label,
                    kind,
                    azimuth_deg: az,
                    elevation_deg: el,
                    ortho,
                });
            }
        }
        DiffMode::Heatmap => {
            for (label, kind, az, el, ortho) in base {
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
                    ortho,
                });
            }
        }
        DiffMode::Both => {
            for (label, kind, az, el, ortho) in &base {
                panels.push(PanelSpec {
                    label: label.clone(),
                    kind: *kind,
                    azimuth_deg: *az,
                    elevation_deg: *el,
                    ortho: *ortho,
                });
            }
            for (label, kind, az, el, ortho) in base {
                if kind == PanelSceneKind::OverlayDiff {
                    panels.push(PanelSpec {
                        label: label.replacen("DIFF", "HEATMAP", 1),
                        kind: PanelSceneKind::HeatmapDiff,
                        azimuth_deg: az,
                        elevation_deg: el,
                        ortho,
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

fn surface_world_tris_f32(s: &Surface) -> Vec<[[f32; 3]; 3]> {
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
    before_map: &HashMap<&str, &Surface>,
    after_map: &HashMap<&str, &Surface>,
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
        let _ = after_map;
    }
    boxes
}

fn build_ref_buckets(surfaces: &[Surface]) -> Vec<RenderBucket> {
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
    before: &[Surface],
    after: &[Surface],
    analysis: &DiffAnalysis,
) -> Vec<RenderBucket> {
    let before_map: HashMap<&str, &Surface> = before.iter().map(|s| (s.name.as_str(), s)).collect();
    let after_map: HashMap<&str, &Surface> = after.iter().map(|s| (s.name.as_str(), s)).collect();
    let changed_boxes = collect_changed_aabbs(&before_map, &after_map, analysis);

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
                && s.aabb().is_some_and(|bb| {
                    changed_boxes
                        .iter()
                        .any(|&cb| aabbs_overlap(bb, cb, 0.002))
                });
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
            let all_tris = surface_world_tris_f32(s_after);
            for (tri, &cls) in all_tris.into_iter().zip(&def.after_tri_class) {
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
        // Positive / outward: teal -> emerald -> gold -> hot orange
        if t < 0.33 {
            lerp_rgb([45, 212, 191], SRGB_ADDED, t / 0.33)
        } else if t < 0.67 {
            lerp_rgb(SRGB_ADDED, [250, 204, 21], (t - 0.33) / 0.34)
        } else {
            lerp_rgb([250, 204, 21], [255, 87, 34], (t - 0.67) / 0.33)
        }
    } else {
        // Negative / inward: sky blue -> indigo -> magenta
        if t < 0.5 {
            lerp_rgb([96, 165, 250], [129, 140, 248], t / 0.5)
        } else {
            lerp_rgb([129, 140, 248], SRGB_REMOVED, (t - 0.5) / 0.5)
        }
    }
}

fn build_heatmap_buckets(
    before: &[Surface],
    after: &[Surface],
    analysis: &DiffAnalysis,
    tol_m: f64,
) -> Vec<RenderBucket> {
    let before_map: HashMap<&str, &Surface> = before.iter().map(|s| (s.name.as_str(), s)).collect();
    let after_map: HashMap<&str, &Surface> = after.iter().map(|s| (s.name.as_str(), s)).collect();
    let max_m = analysis.max_global_disp_m.max(tol_m * 2.0);

    let mut unchanged = Vec::new();
    // 15 quantized signed-distance color bins (-7..=+7 excluding 0)
    let mut bins: BTreeMap<i32, (Vec<TriF32>, [u8; 3])> = BTreeMap::new();
    let mut ghosts = Vec::new();

    for name in &analysis.unchanged_names {
        if let Some(s) = after_map.get(name.as_str()) {
            unchanged.extend(surface_world_tris_f32(s));
        }
    }
    for item in &analysis.added {
        if let Some(s) = after_map.get(item.name.as_str()) {
            let entry = bins.entry(7).or_insert_with(|| (Vec::new(), [255, 87, 34]));
            entry.0.extend(surface_world_tris_f32(s));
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
            let entry = bins.entry(bin).or_insert_with(|| (Vec::new(), col));
            entry.0.extend(surface_world_tris_f32(s));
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
struct FramedCamera {
    eye: Vec3,
    target: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    ortho: bool,
    ortho_scale: f32,
    fov_y_rad: f32,
    near: f32,
    far: f32,
}

impl FramedCamera {
    fn from_bounds(
        min: Vec3,
        max: Vec3,
        az_deg: f32,
        el_deg: f32,
        ortho: bool,
        aspect: f32,
    ) -> Self {
        let target = (min + max) * 0.5;
        let ext = (max - min).max(Vec3::splat(0.02));
        let radius = (ext.length() * 0.5).max(0.02);

        let az = az_deg.to_radians();
        let el = el_deg.to_radians();
        // Azimuth 0 looks from -Y toward +Y (Blender front view!), +90 looks from +X toward -X (right side)
        let dir_from_target = Vec3::new(
            az.sin() * el.cos(),
            -az.cos() * el.cos(),
            el.sin(),
        )
        .normalize();

        let lens_mm = 50.0_f32;
        let sensor_x = 36.0_f32;
        let sensor_y = sensor_x / aspect.max(0.25);
        let fov_y_rad = 2.0 * (0.5 * sensor_y / lens_mm).atan();
        let fov_x_rad = 2.0 * (0.5 * sensor_x / lens_mm).atan();
        let half_min_fov = (fov_y_rad.min(fov_x_rad) * 0.5).max(0.15);

        let dist = (radius / half_min_fov.sin()) * 1.16;
        let eye = target + dir_from_target * dist;
        let forward = (target - eye).normalize();
        let world_up = if forward.z.abs() > 0.97 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let right = forward.cross(world_up).normalize();
        let up = right.cross(forward).normalize();
        let ortho_scale = radius * 2.38 * aspect.max(1.0);

        Self {
            eye,
            target,
            right,
            up,
            forward,
            ortho,
            ortho_scale,
            fov_y_rad,
            near: (dist - radius * 3.0).max(0.001),
            far: dist + radius * 8.0 + 10.0,
        }
    }

    /// Blender camera local axes: +X = right, +Y = up, -Z = forward (so +Z = -forward).
    fn bsg_affine(&self) -> Affine {
        let back = -self.forward;
        [
            self.right.x,
            self.up.x,
            back.x,
            self.eye.x,
            self.right.y,
            self.up.y,
            back.y,
            self.eye.y,
            self.right.z,
            self.up.z,
            back.z,
            self.eye.z,
        ]
    }

    fn project_point(&self, p: Vec3, width: u32, height: u32) -> Option<(f32, f32, f32)> {
        let rel = p - self.eye;
        let depth = rel.dot(self.forward);
        if depth <= self.near * 0.5 {
            return None;
        }
        let x_cam = rel.dot(self.right);
        let y_cam = rel.dot(self.up);
        let aspect = width as f32 / (height.max(1) as f32);
        let (ndc_x, ndc_y) = if self.ortho {
            let half_w = self.ortho_scale * 0.5;
            let half_h = half_w / aspect;
            (x_cam / half_w, y_cam / half_h)
        } else {
            let tan_half_y = (self.fov_y_rad * 0.5).tan();
            let tan_half_x = tan_half_y * aspect;
            (x_cam / (depth * tan_half_x), y_cam / (depth * tan_half_y))
        };
        let sx = (ndc_x * 0.5 + 0.5) * (width as f32);
        let sy = (0.5 - ndc_y * 0.5) * (height as f32);
        Some((sx, sy, depth))
    }
}

fn unified_scene_bounds(before: &[Surface], after: &[Surface]) -> (Vec3, Vec3) {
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
        (Vec3::splat(-0.5), Vec3::splat(0.5))
    } else {
        (
            Vec3::new(min[0] as f32, min[1] as f32, min[2] as f32),
            Vec3::new(max[0] as f32, max[1] as f32, max[2] as f32),
        )
    }
}

fn bsg_id(tag: &[u8], index: u64) -> Id {
    let mut h = blake3::Hasher::new();
    h.update(b"visual_diff").update(tag).update(&index.to_le_bytes());
    h.finalize().as_bytes()[..16].try_into().unwrap()
}

fn build_bsg_scene_for_panel(
    buckets: &[RenderBucket],
    cam: &FramedCamera,
    width: u32,
    height: u32,
    spp: u32,
) -> anyhow::Result<BsgScene> {
    let mut scene = BsgScene::default();
    let bg_lin = srgb_u8_to_linear(SRGB_PANEL_BG);
    scene.world.shader = scene.resources.material(&MaterialGraph {
        nodes: BTreeMap::from([(
            1,
            ShaderNode {
                ty: "background_shader",
                params: BTreeMap::from([
                    ("color", ShaderValue::F3(bg_lin)),
                    ("strength", ShaderValue::F32(0.85)),
                ]),
            },
        )]),
        links: vec![ShaderLink {
            src: 1,
            out: "background",
            dst: 0,
            inlet: "surface",
        }],
    })?;

    for (idx, bucket) in buckets.iter().enumerate() {
        if bucket.tris.is_empty() {
            continue;
        }
        let mat_id = bsg_id(b"mat", idx as u64);
        let mesh_id = bsg_id(b"mesh", idx as u64);
        let ent_id = bsg_id(b"ent", idx as u64);

        let lin = srgb_u8_to_linear(bucket.srgb);
        let mut mat = MaterialGraph::principled(lin);
        if let Some(node) = mat.nodes.get_mut(&1) {
            node.params.insert("roughness", ShaderValue::F32(bucket.roughness));
            node.params.insert("alpha", ShaderValue::F32(bucket.alpha));
            node.params.insert("ior", ShaderValue::F32(1.0));
            if bucket.emission > 0.0 {
                node.params.insert("emission_color", ShaderValue::F3(lin));
                node.params
                    .insert("emission_strength", ShaderValue::F32(bucket.emission));
            }
        }
        scene.materials.insert(mat_id, mat);

        let mut positions = Vec::with_capacity(bucket.tris.len() * 3);
        let mut normals = Vec::with_capacity(bucket.tris.len() * 3);
        let mut indices = Vec::with_capacity(bucket.tris.len());
        for (ti, tri) in bucket.tris.iter().enumerate() {
            let a = Vec3::from_array(tri[0]);
            let b = Vec3::from_array(tri[1]);
            let c = Vec3::from_array(tri[2]);
            let n = (b - a).cross(c - a).normalize_or_zero().to_array();
            let base = (ti * 3) as u32;
            positions.push(tri[0]);
            positions.push(tri[1]);
            positions.push(tri[2]);
            normals.push(n);
            normals.push(n);
            normals.push(n);
            indices.push([base, base + 1, base + 2]);
        }
        let tri_count = indices.len();
        scene.meshes.insert(
            mesh_id,
            BsgMesh {
                positions,
                indices,
                normals,
                corner_normals: false,
                uv: Vec::new(),
                tri_material: vec![0; tri_count],
                tri_flags: vec![0; tri_count],
                attrs: Vec::new(),
                slots: vec![mat_id],
                author_topology: NULL,
                deform: NULL,
            },
        );
        let mut ent = Entity::new(ent_id);
        ent.geometry = mesh_id;
        ent.name = scene.resources.string(&format!("DiffBucket_{idx}"))?;
        scene.entities.insert(ent_id, ent);
    }

    // 3-point directional sun lighting rigged relative to camera basis so every view is evenly & crisply lit
    let sun_specs: [([f32; 3], [f32; 3], f32, f32); 3] = [
        ([-0.55, 0.75, -0.65], [1.0, 0.97, 0.93], 2.35, 0.14), // Key
        ([0.75, 0.35, -0.55], [0.85, 0.92, 1.0], 1.15, 0.28),  // Fill
        ([0.10, 0.65, 0.75], [1.0, 0.98, 0.95], 1.05, 0.18),   // Rim
    ];
    for (li, (local_dir, rgb, energy, angle)) in sun_specs.iter().enumerate() {
        let lid = bsg_id(b"light", li as u64);
        // Ray direction from light toward scene; Blender Sun points along local -Z, so local +Z = -ray_dir
        let ray_dir = (cam.right * local_dir[0]
            + cam.up * local_dir[1]
            + cam.forward * (-local_dir[2]))
            .normalize();
        let back = -ray_dir;
        let up_ref = if back.z.abs() > 0.95 { Vec3::Y } else { Vec3::Z };
        let lx = up_ref.cross(back).normalize();
        let ly = back.cross(lx).normalize();
        let pos = cam.target + back * 10.0;
        let mut lent = Entity::new(lid);
        lent.visibility = 62; // hidden from camera rays
        lent.transform = [
            lx.x, ly.x, back.x, pos.x, lx.y, ly.y, back.y, pos.y, lx.z, ly.z, back.z, pos.z,
        ];
        lent.name = scene.resources.string(&format!("Light_{li}"))?;
        scene.entities.insert(lid, lent);
        scene.lights.insert(
            lid,
            BsgLight {
                entity: lid,
                kind: 2, // Sun
                flags: 0,
                rgb: *rgb,
                energy: *energy,
                size_x: 1.0,
                size_y: 1.0,
                radius: 0.1,
                spot_angle: 0.78,
                blend: 0.15,
                sun_angle: *angle,
                shader: NULL,
                options: NULL,
            },
        );
    }

    let cam_id = bsg_id(b"cam", 0);
    let mut cam_ent = Entity::new(cam_id);
    cam_ent.transform = cam.bsg_affine();
    cam_ent.name = scene.resources.string("Camera")?;
    scene.entities.insert(cam_id, cam_ent);

    let aspect = width as f32 / (height.max(1) as f32);
    scene.cameras.insert(
        cam_id,
        BsgCamera {
            entity: cam_id,
            projection: if cam.ortho { 2 } else { 1 },
            fit: 1, // Horizontal
            lens_mm: 50.0,
            sensor_x_mm: 36.0,
            sensor_y_mm: 36.0 / aspect.max(0.25),
            shift_x: 0.0,
            shift_y: 0.0,
            ortho_scale: cam.ortho_scale,
            near: cam.near,
            far: cam.far,
            focus_m: 0.0,
            fstop: 0.0,
            aperture_ratio: 1.0,
            blade_rotation: 0.0,
            blades: 0,
            options: NULL,
        },
    );

    scene.render.width = width;
    scene.render.height = height;
    scene.render.samples = spp;
    scene.render.camera = cam_id;
    Ok(scene)
}

fn resolve_cycles_device(req_device: &str) -> &'static str {
    match req_device {
        "CPU" => "CPU",
        "METAL" => "METAL",
        "OPTIX" => "OPTIX",
        "GPU" | "AUTO" => {
            if cfg!(target_os = "macos") {
                "METAL"
            } else {
                "CPU"
            }
        }
        _ => "CPU",
    }
}

fn try_render_panels_cycles(
    worker_bin: &Path,
    panel_scenes: &[(&[RenderBucket], FramedCamera)],
    width: u32,
    height: u32,
    spp: u32,
    device: &str,
) -> anyhow::Result<Vec<RgbaImage>> {
    if panel_scenes.is_empty() {
        return Ok(Vec::new());
    }
    let first_bsg =
        build_bsg_scene_for_panel(panel_scenes[0].0, &panel_scenes[0].1, width, height, spp)?
            .build()?;
    let store = SceneStore::new(first_bsg);
    let config = LiveConfig::new(worker_bin.to_path_buf(), width, height, vec![spp])
        .with_device(resolve_cycles_device(device))
        .with_denoise(false);
    let renderer = LiveRenderer::start(&store, config)?;

    let mut out = Vec::with_capacity(panel_scenes.len());
    let first_frame = renderer.recv_timeout(Duration::from_secs(120))?;
    let first_img = RgbaImage::from_raw(width, height, first_frame.rgba8)
        .ok_or_else(|| anyhow::anyhow!("invalid LiveFrame dimensions"))?;
    out.push(first_img);

    for (idx, (buckets, cam)) in panel_scenes.iter().enumerate().skip(1) {
        let next_bsg = build_bsg_scene_for_panel(buckets, cam, width, height, spp)?.build()?;
        let base_rev = store.head().revision();
        let published = store.publish(base_rev, &format!("panel_{idx}"), next_bsg)?;
        loop {
            let frame = renderer.recv_timeout(Duration::from_secs(120))?;
            if frame.revision == published.revision && frame.samples_done == spp {
                let img = RgbaImage::from_raw(width, height, frame.rgba8)
                    .ok_or_else(|| anyhow::anyhow!("invalid LiveFrame dimensions"))?;
                out.push(img);
                break;
            }
        }
    }
    renderer.stop();
    Ok(out)
}

/// Pure-Rust 2x2 SSAA studio clay + alpha-sorted translucent ghost rasterizer fallback
/// when `ba-cycles-worker` is not installed on bare CI test hosts.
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
    let view = Mat4::look_at_rh(cam.eye, cam.target, cam.up);
    let proj = if cam.ortho {
        let hw = cam.ortho_scale * 0.5;
        let hh = hw / aspect;
        Mat4::orthographic_rh(-hw, hw, -hh, hh, cam.near, cam.far)
    } else {
        Mat4::perspective_rh(cam.fov_y_rad, aspect, cam.near, cam.far)
    };
    let vp = proj * view;

    let key_dir = (cam.right * -0.45 + cam.up * 0.72 - cam.forward * 0.52).normalize();
    let fill_dir = (cam.right * 0.68 + cam.up * 0.30 - cam.forward * 0.66).normalize();
    let rim_dir = (cam.up * 0.58 + cam.forward * 0.81).normalize();

    let shade_tri = |tri: &[[f32; 3]; 3], bucket: &RenderBucket| -> [f32; 3] {
        let a = Vec3::from_array(tri[0]);
        let b = Vec3::from_array(tri[1]);
        let c = Vec3::from_array(tri[2]);
        let mut n = (b - a).cross(c - a).normalize_or_zero();
        let view_dir = (cam.eye - (a + b + c) * (1.0 / 3.0)).normalize_or_zero();
        if n.dot(view_dir) < 0.0 {
            n = -n;
        }
        let base = srgb_u8_to_linear(bucket.srgb);
        let k = n.dot(key_dir).max(0.0);
        let f = n.dot(fill_dir).max(0.0);
        let r = n.dot(rim_dir).max(0.0).powi(2);
        let ambient = 0.24 + bucket.emission;
        let lit = ambient + 0.72 * k + 0.30 * f + 0.22 * r;
        let h_vec = (key_dir + view_dir).normalize_or_zero();
        let spec = n.dot(h_vec).max(0.0).powf(24.0) * (1.0 - bucket.roughness) * 0.18;
        [
            base[0] * lit + spec,
            base[1] * lit + spec,
            base[2] * lit + spec,
        ]
    };

    let mut raster_tri = |tri: &[[f32; 3]; 3], lit: [f32; 3], alpha: f32, write_depth: bool| {
        let clip: [glam::Vec4; 3] = [
            vp * Vec3::from_array(tri[0]).extend(1.0),
            vp * Vec3::from_array(tri[1]).extend(1.0),
            vp * Vec3::from_array(tri[2]).extend(1.0),
        ];
        if clip.iter().any(|c| c.w <= 1e-5) && !cam.ortho {
            return;
        }
        let ndc = clip.map(|c| c.truncate() / c.w);
        if ndc.iter().all(|p| p.z < 0.0) || ndc.iter().all(|p| p.z > 1.0) {
            return;
        }
        let scr = ndc.map(|p| {
            [
                (p.x * 0.5 + 0.5) * (sw as f32),
                (0.5 - p.y * 0.5) * (sh as f32),
                p.z,
            ]
        });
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

    // Pass 1: Opaque buckets
    for bucket in buckets.iter().filter(|b| b.alpha >= 0.999) {
        for tri in &bucket.tris {
            let lit = shade_tri(tri, bucket);
            raster_tri(tri, lit, 1.0, true);
        }
    }

    // Pass 2: Translucent buckets sorted back-to-front
    let mut trans_tris: Vec<(f32, &TriF32, [f32; 3], f32)> = Vec::new();
    for bucket in buckets.iter().filter(|b| b.alpha < 0.999) {
        for tri in &bucket.tris {
            let cent = (Vec3::from_array(tri[0])
                + Vec3::from_array(tri[1])
                + Vec3::from_array(tri[2]))
                * (1.0 / 3.0);
            let dist = (cent - cam.eye).dot(cam.forward);
            trans_tris.push((dist, tri, shade_tri(tri, bucket), bucket.alpha));
        }
    }
    trans_tris.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, tri, lit, alpha) in trans_tris {
        raster_tri(tri, lit, alpha, false);
    }

    // 2x2 box resolve to sRGB RGBA8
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

/// Extract sharp crease & boundary feature edges of a ghost shell and overlay crisp 1px lines.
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
            let a = Vec3::from_array(tri[0]);
            let b = Vec3::from_array(tri[1]);
            let c = Vec3::from_array(tri[2]);
            let n = (b - a).cross(c - a).normalize_or_zero();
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
            let is_feature = norms.len() == 1
                || (norms.len() >= 2 && norms[0].dot(norms[1]) < cos_crease);
            if !is_feature {
                continue;
            }
            if let (Some((x0, y0, _)), Some((x1, y1, _))) = (
                cam.project_point(Vec3::from_array(p), w, h),
                cam.project_point(Vec3::from_array(q), w, h),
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
    let out = [
        (f32::from(dst[0]) * (1.0 - a) + f32::from(rgb[0]) * a).round() as u8,
        (f32::from(dst[1]) * (1.0 - a) + f32::from(rgb[1]) * a).round() as u8,
        (f32::from(dst[2]) * (1.0 - a) + f32::from(rgb[2]) * a).round() as u8,
        255,
    ];
    img.put_pixel(x, y, Rgba(out));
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
    req: &DiffRequest,
    before: &[Surface],
    after: &[Surface],
    analysis: &DiffAnalysis,
    out_path: &Path,
) -> Result<&'static str, CommandError> {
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

    let mut panel_inputs: Vec<(&[RenderBucket], FramedCamera)> = Vec::with_capacity(panels.len());
    for p in &panels {
        let buckets: &[RenderBucket] = match p.kind {
            PanelSceneKind::BeforeRef => &before_buckets,
            PanelSceneKind::AfterRef => &after_buckets,
            PanelSceneKind::OverlayDiff => &overlay_buckets,
            PanelSceneKind::HeatmapDiff => &heatmap_buckets,
        };
        let cam = FramedCamera::from_bounds(
            b_min,
            b_max,
            p.azimuth_deg,
            p.elevation_deg,
            p.ortho,
            aspect,
        );
        panel_inputs.push((buckets, cam));
    }

    let (mut rendered_tiles, renderer_label) = if req.preset == "workbench" {
        (
            panel_inputs
                .iter()
                .map(|(b, c)| render_panel_software_ssaa(b, c, req.tile_w, req.tile_h))
                .collect(),
            "workbench",
        )
    } else {
        match discover_worker(&[]) {
            Ok(worker_bin) => match try_render_panels_cycles(
                &worker_bin,
                &panel_inputs,
                req.tile_w,
                req.tile_h,
                req.spp,
                &req.device,
            ) {
                Ok(imgs) => (imgs, "cycles"),
                Err(_) => (
                    panel_inputs
                        .iter()
                        .map(|(b, c)| render_panel_software_ssaa(b, c, req.tile_w, req.tile_h))
                        .collect(),
                    "software_ssaa",
                ),
            },
            Err(_) => (
                panel_inputs
                    .iter()
                    .map(|(b, c)| render_panel_software_ssaa(b, c, req.tile_w, req.tile_h))
                    .collect(),
                "software_ssaa",
            ),
        }
    };

    for ((tile, (buckets, cam)), spec) in rendered_tiles
        .iter_mut()
        .zip(&panel_inputs)
        .zip(&panels)
    {
        overlay_ghost_wireframes(tile, buckets, cam);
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

    // Top Summary Header Strip
    fill_rect(&mut canvas, 0, 0, canvas_w, header_h, [14, 18, 24, 255]);
    let status_word = if analysis.identical { "IDENTICAL" } else { "CHANGED" };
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

    // Tile Panels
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

    // Bottom Baked Color-Swatch Legend Strip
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
        fs::create_dir_all(parent).map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("Failed to create output directory '{}': {e}", parent.display()),
            )
        })?;
    }
    canvas.save(out_path).map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Failed to write diff contact sheet '{}': {e}", out_path.display()),
        )
    })?;

    Ok(renderer_label)
}

// Crisp built-in 5x7 ASCII pixel font (zero external font dependencies)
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

// ---------------------------------------------------------------------------
// Unit & Integration Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HandlerRegistry;
    use crate::SessionState;
    use crate::native_core_ops::geom::author::{
        MeshGeometry, create_mesh_object, cube, from_polygons, uv_sphere,
    };
    use ba_protocol::BaConfig;
    use ba_spec::SpecRegistry;

    fn cylinder_mesh(radius: f32, height: f32, segs: u32) -> MeshGeometry {
        let mut positions = Vec::new();
        let half = height * 0.5;
        for i in 0..segs {
            let a = std::f32::consts::TAU * (i as f32) / (segs as f32);
            let (x, y) = (radius * a.cos(), radius * a.sin());
            positions.push([x, y, -half]);
            positions.push([x, y, half]);
        }
        let bot_center = positions.len() as u32;
        positions.push([0.0, 0.0, -half]);
        let top_center = positions.len() as u32;
        positions.push([0.0, 0.0, half]);

        let mut faces = Vec::new();
        for i in 0..segs {
            let j = (i + 1) % segs;
            let b0 = i * 2;
            let t0 = i * 2 + 1;
            let b1 = j * 2;
            let t1 = j * 2 + 1;
            faces.push(vec![b0, b1, t1, t0]);
            faces.push(vec![bot_center, b1, b0]);
            faces.push(vec![top_center, t0, t1]);
        }
        from_polygons(&positions, &faces)
    }

    fn dispatch_visual_diff(
        engine: &mut NativeEngine,
        state: &mut SessionState,
        params: Value,
    ) -> Value {
        let reg = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut cfg = BaConfig::default();
        reg.dispatch("spatial.visual_diff", &params, engine, state, &mut cfg, &specs)
            .expect("spatial.visual_diff dispatch")
    }

    #[test]
    fn identical_scenes_report_true_and_render_png() {
        let dir = tempfile::tempdir().unwrap();
        let before_path = dir.path().join("before.blend");
        let after_path = dir.path().join("after.blend");
        let out_png = dir.path().join("identical_diff.png");

        let mut eng = NativeEngine::new().unwrap();
        eng.reset(ResetSpec::default()).unwrap();
        create_mesh_object(&mut eng, "BaseBlock", &cube(0.4), Some([0.0, 0.0, 0.4])).unwrap();
        eng.file_save_exact(&before_path).unwrap();
        eng.file_save_exact(&after_path).unwrap();

        let mut state = SessionState::new("test-identical");
        let res = dispatch_visual_diff(
            &mut eng,
            &mut state,
            json!({
                "before": before_path,
                "after": after_path,
                "out": out_png,
                "tile_width": 240,
                "tile_height": 200,
                "spp": 4
            }),
        );

        assert_eq!(res["identical"], true, "{res}");
        assert_eq!(res["unchanged_count"], 1, "{res}");
        assert_eq!(res["added_objects"].as_array().unwrap().len(), 0);
        assert_eq!(res["removed_objects"].as_array().unwrap().len(), 0);
        assert_eq!(res["moved_objects"].as_array().unwrap().len(), 0);
        assert_eq!(res["deformed_objects"].as_array().unwrap().len(), 0);
        let decoded = image::open(&out_png).expect("valid diff PNG");
        assert!(decoded.width() >= 240 && decoded.height() >= 200);
    }

    #[test]
    fn detects_added_cube_removed_sphere_and_10mm_shifted_cylinder() {
        let dir = tempfile::tempdir().unwrap();
        let before_path = dir.path().join("before.blend");
        let out_png = dir.path().join("assembly_diff.png");

        // Build BEFORE scene: KeepBox + RemovedSphere + ShiftedCyl
        let mut eng = NativeEngine::new().unwrap();
        eng.reset(ResetSpec::default()).unwrap();
        create_mesh_object(&mut eng, "KeepBox", &cube(0.25), Some([-0.6, 0.0, 0.25])).unwrap();
        create_mesh_object(
            &mut eng,
            "RemovedSphere",
            &uv_sphere(0.2, 24, 16),
            Some([0.6, 0.0, 0.2]),
        )
        .unwrap();
        create_mesh_object(
            &mut eng,
            "ShiftedCyl",
            &cylinder_mesh(0.15, 0.5, 24),
            Some([0.0, 0.0, 0.25]),
        )
        .unwrap();
        eng.file_save_exact(&before_path).unwrap();

        // Mutate live session into AFTER (omitting `after` to test active-session evaluation!):
        // 1) Remove RemovedSphere, 2) Add AddedCube, 3) Shift ShiftedCyl by +10 mm (+0.010 m) on X
        let mut after_eng = NativeEngine::new().unwrap();
        after_eng.reset(ResetSpec::default()).unwrap();
        create_mesh_object(&mut after_eng, "KeepBox", &cube(0.25), Some([-0.6, 0.0, 0.25]))
            .unwrap();
        create_mesh_object(&mut after_eng, "AddedCube", &cube(0.18), Some([0.0, 0.6, 0.18]))
            .unwrap();
        create_mesh_object(
            &mut after_eng,
            "ShiftedCyl",
            &cylinder_mesh(0.15, 0.5, 24),
            Some([0.010, 0.0, 0.25]),
        )
        .unwrap();

        let mut state = SessionState::new("test-classify");
        let res = dispatch_visual_diff(
            &mut after_eng,
            &mut state,
            json!({
                "before": before_path,
                "out": out_png,
                "tile_width": 240,
                "tile_height": 200,
                "spp": 4
            }),
        );

        assert_eq!(res["identical"], false, "{res}");
        assert_eq!(res["unchanged_count"], 1, "{res}");

        let added = res["added_objects"].as_array().unwrap();
        assert_eq!(added.len(), 1, "{res}");
        assert_eq!(added[0]["name"], "AddedCube");

        let removed = res["removed_objects"].as_array().unwrap();
        assert_eq!(removed.len(), 1, "{res}");
        assert_eq!(removed[0]["name"], "RemovedSphere");

        let moved = res["moved_objects"].as_array().unwrap();
        assert_eq!(moved.len(), 1, "{res}");
        assert_eq!(moved[0]["name"], "ShiftedCyl");
        let dp = moved[0]["delta_pos"].as_array().unwrap();
        assert!((dp[0].as_f64().unwrap() - 0.010).abs() < 1e-4, "delta_pos={dp:?}");
        assert!(dp[1].as_f64().unwrap().abs() < 1e-4, "delta_pos={dp:?}");
        assert!(dp[2].as_f64().unwrap().abs() < 1e-4, "delta_pos={dp:?}");

        assert!(fs::metadata(&out_png).unwrap().len() > 1024);
    }

    #[test]
    fn detects_locally_dented_mesh_with_exact_max_disp_and_world_coords() {
        let dir = tempfile::tempdir().unwrap();
        let before_path = dir.path().join("sphere_before.blend");
        let after_path = dir.path().join("sphere_after.blend");
        let out_png = dir.path().join("dent_diff.png");

        let base_sphere = uv_sphere(0.5, 48, 32);
        let mut eng_before = NativeEngine::new().unwrap();
        eng_before.reset(ResetSpec::default()).unwrap();
        create_mesh_object(&mut eng_before, "Shell", &base_sphere, Some([0.0, 0.0, 0.5])).unwrap();
        eng_before.file_save_exact(&before_path).unwrap();

        // Push the north-pole vertex (local [0, 0, 0.5], world [0, 0, 1.0]) inward by 12 mm (0.012 m)
        let mut dented = base_sphere.clone();
        let mut found_pole = false;
        for p in &mut dented.positions {
            if (p[2] - 0.5).abs() < 1e-5 && p[0].abs() < 1e-5 && p[1].abs() < 1e-5 {
                p[2] -= 0.012;
                found_pole = true;
            }
        }
        assert!(found_pole, "expected north pole vertex on UV sphere");

        let mut eng_after = NativeEngine::new().unwrap();
        eng_after.reset(ResetSpec::default()).unwrap();
        create_mesh_object(&mut eng_after, "Shell", &dented, Some([0.0, 0.0, 0.5])).unwrap();
        eng_after.file_save_exact(&after_path).unwrap();

        let mut state = SessionState::new("test-dent");
        let res = dispatch_visual_diff(
            &mut eng_after,
            &mut state,
            json!({
                "before": before_path,
                "after": after_path,
                "out": out_png,
                "mode": "both",
                "tile_width": 240,
                "tile_height": 200,
                "spp": 4
            }),
        );

        assert_eq!(res["identical"], false, "{res}");
        assert_eq!(res["moved_objects"].as_array().unwrap().len(), 0, "{res}");
        let deformed = res["deformed_objects"].as_array().unwrap();
        assert_eq!(deformed.len(), 1, "{res}");
        assert_eq!(deformed[0]["name"], "Shell");
        assert_eq!(deformed[0]["change_kind"], "shrunk", "{res}");

        let max_disp = deformed[0]["max_disp_m"].as_f64().unwrap();
        assert!(
            (max_disp - 0.012).abs() < 1e-3,
            "expected max_disp_m ~ 0.012, got {max_disp}"
        );

        let world = deformed[0]["max_disp_world"].as_array().unwrap();
        let wx = world[0].as_f64().unwrap();
        let wy = world[1].as_f64().unwrap();
        let wz = world[2].as_f64().unwrap();
        assert!(wx.abs() < 1e-3 && wy.abs() < 1e-3, "world={world:?}");
        // True max-displacement witness lies at either the dented vertex [0,0,0.988] or original pole [0,0,1.0]
        assert!(
            (wz - 0.988).abs() < 1e-3 || (wz - 1.0).abs() < 1e-3,
            "expected wz near 0.988..1.000, got {wz}"
        );

        let pct = deformed[0]["changed_area_pct"].as_f64().unwrap();
        assert!(pct > 0.1 && pct < 25.0, "unexpected changed_area_pct={pct}");

        let decoded = image::open(&out_png).expect("valid dent diff PNG");
        assert!(decoded.width() > 400 && decoded.height() > 400);
    }
}