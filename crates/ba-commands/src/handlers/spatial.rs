//! Spatial queries: camera projection, visibility and framing, and object overlaps.
//!
//! The shim gathers evaluated facts in one call per query (per-frame camera data, object world
//! matrices and local bounds, camera-space extents of evaluated mesh vertices) and runs the BVH
//! queries (ray casts, triangle intersection). Projection follows Blender's camera view plane
//! (sensor fit, pixel aspect, lens shift, perspective/orthographic) and, like
//! `bpy_extras.object_utils.world_to_camera_view`, maps the frame to 0..1 with (0, 0) at the
//! bottom-left. Framing, overlap and placement logic is Rust.
#![allow(dead_code)]

use crate::shots;
use crate::{CommandContext, HandlerRegistry};
use ba_imaging::align::Luma;
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::BlenderEngine;
use serde_json::{Map, Value, json};
use std::collections::HashMap;

use super::scene::{
    as_vec3, gather_scene_full, identity4, invert4, matrix_to_rna, r5, rna_key, round_json_value,
    round_vec3, shim_err,
};

pub(super) mod boolean;
mod compare;
pub(crate) mod evaluate;
mod evaluated;
mod inspect;
mod lint;
mod pose;
mod section;

#[cfg(feature = "script")]
pub(super) use lint::mesh_distances;

type V3 = [f64; 3];
type M4 = [[f64; 4]; 4];

// Shared with the registry default checks in spec_defaults.
pub(super) const RIG_MAX_INFLUENCES: u64 = 4;
pub(super) const RIG_MAX_EDGE_STRAIN: f64 = 1.65;
pub(super) const RIG_MAX_AREA_RATIO: f64 = 2.2;

/// Frame counts above this are rejected: every frame is a full scene evaluation.
const MAX_FRAMES: usize = 10_000;
const EPS: f64 = 1e-9;

// ---------------------------------------------------------------------------
// Small math
// ---------------------------------------------------------------------------

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn length(a: V3) -> f64 {
    dot(a, a).sqrt()
}

fn normalize(a: V3) -> V3 {
    let l = length(a);
    if l > EPS { scale(a, 1.0 / l) } else { a }
}

fn transform_point(m: &M4, p: V3) -> V3 {
    let mut out = [0.0; 3];
    for (r, o) in out.iter_mut().enumerate() {
        *o = m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3];
    }
    out
}

fn column(m: &M4, c: usize) -> V3 {
    [m[0][c], m[1][c], m[2][c]]
}

fn translation(m: &M4) -> V3 {
    column(m, 3)
}

/// The world matrix with unit-length axes (Blender's `matrix_world.normalized()`).
fn normalized_axes(m: &M4) -> M4 {
    let mut out = *m;
    for c in 0..3 {
        let axis = normalize(column(m, c));
        for (r, row) in out.iter_mut().enumerate().take(3) {
            row[c] = axis[r];
        }
    }
    out
}

fn with_translation(m: &M4, t: V3) -> M4 {
    let mut out = *m;
    for (r, row) in out.iter_mut().enumerate().take(3) {
        row[3] = t[r];
    }
    out
}

fn translation_matrix(t: V3) -> M4 {
    with_translation(&identity4(), t)
}

/// Rotation taking unit vector `from` onto unit vector `to` (Rodrigues).
fn rotation_between(from: V3, to: V3) -> M4 {
    let v = cross(from, to);
    let c = dot(from, to);
    let mut m = identity4();
    if c < -1.0 + 1e-9 {
        // Opposite: half turn around an axis perpendicular to from.
        let axis = normalize(if from[0].abs() < 0.9 {
            cross(from, [1.0, 0.0, 0.0])
        } else {
            cross(from, [0.0, 1.0, 0.0])
        });
        for (r, row) in m.iter_mut().enumerate().take(3) {
            for (col, x) in row.iter_mut().enumerate().take(3) {
                *x = 2.0 * axis[r] * axis[col] - if r == col { 1.0 } else { 0.0 };
            }
        }
        return m;
    }
    let k = 1.0 / (1.0 + c);
    let vx = [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]];
    for r in 0..3 {
        for col in 0..3 {
            let vx2: f64 = (0..3).map(|i| vx[r][i] * vx[i][col]).sum();
            m[r][col] += vx[r][col] + vx2 * k;
        }
    }
    m
}

fn box_corners(min: V3, max: V3) -> [V3; 8] {
    let mut out = [[0.0; 3]; 8];
    for (i, c) in out.iter_mut().enumerate() {
        *c = [
            if i & 4 != 0 { max[0] } else { min[0] },
            if i & 2 != 0 { max[1] } else { min[1] },
            if i & 1 != 0 { max[2] } else { min[2] },
        ];
    }
    out
}

/// The 12 edges of a box from `box_corners` (corner indices differing in one bit).
fn box_edges() -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for i in 0..8usize {
        for bit in [1usize, 2, 4] {
            if i & bit == 0 {
                out.push((i, i | bit));
            }
        }
    }
    out
}

fn aabb_of(points: &[V3]) -> (V3, V3) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in points {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    (lo, hi)
}

// ---------------------------------------------------------------------------
// Params
// ---------------------------------------------------------------------------

fn validation(msg: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, msg)
}

fn vec3_param(params: &Value, key: &str) -> Result<Option<V3>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => super::scene::as_vec3(v)
            .map(Some)
            .ok_or_else(|| validation(format!("'{key}' must be [x, y, z]"))),
    }
}

fn str_list(params: &Value, key: &str) -> Option<Vec<String>> {
    params.get(key).and_then(Value::as_array).map(|a| {
        a.iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect()
    })
}

fn bool_param(params: &Value, key: &str) -> bool {
    params.get(key).and_then(Value::as_bool).unwrap_or(false)
}

/// Frames to evaluate: `frame`, a `frame_start`..`frame_end` range (a missing end defaults to the
/// scene range) every `frame_step` frames, or None for the current frame.
fn frames_param(engine: &BlenderEngine, params: &Value) -> Result<Option<Vec<i64>>, CommandError> {
    let frame = params.get("frame").and_then(Value::as_i64);
    let start = params.get("frame_start").and_then(Value::as_i64);
    let end = params.get("frame_end").and_then(Value::as_i64);
    if frame.is_some() && (start.is_some() || end.is_some()) {
        return Err(validation(
            "pass either 'frame' or 'frame_start'/'frame_end', not both",
        ));
    }
    if let Some(f) = frame {
        return Ok(Some(vec![f]));
    }
    if start.is_none() && end.is_none() {
        return Ok(None);
    }
    let scene: Value = engine
        .scene_inspect_json()
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or(Value::Null);
    let start = start
        .or_else(|| scene.get("frame_start").and_then(Value::as_i64))
        .unwrap_or(1);
    let end = end
        .or_else(|| scene.get("frame_end").and_then(Value::as_i64))
        .unwrap_or(start);
    let step = params
        .get("frame_step")
        .and_then(Value::as_i64)
        .unwrap_or(1)
        .max(1);
    if end < start {
        return Err(validation(format!(
            "frame_end ({end}) is before frame_start ({start})"
        )));
    }
    let count = ((end - start) / step + 1) as usize;
    if count > MAX_FRAMES {
        return Err(
            validation(format!("{count} frames requested; at most {MAX_FRAMES}"))
                .with_hint("Use a larger frame_step or a shorter range."),
        );
    }
    Ok(Some((start..=end).step_by(step as usize).collect()))
}

// ---------------------------------------------------------------------------
// Gathered facts
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Camera {
    matrix: M4,
    view: M4,
    kind: String,
    lens: f64,
    ortho_scale: f64,
    clip_start: f64,
    clip_end: f64,
    /// View plane at depth 1 (perspective) or in scene units (orthographic): xmin, xmax,
    /// ymin, ymax.
    plane: [f64; 4],
}

impl Camera {
    fn perspective(&self) -> bool {
        self.kind != "ORTHO"
    }

    fn location(&self) -> V3 {
        translation(&self.matrix)
    }

    fn forward(&self) -> V3 {
        scale(normalize(column(&self.matrix, 2)), -1.0)
    }

    /// Frame coordinates (0..1, bottom-left origin) of a camera-space ratio: x/depth and
    /// y/depth for perspective cameras, x and y for orthographic ones.
    fn to_frame(&self, rx: f64, ry: f64) -> (f64, f64) {
        let [x0, x1, y0, y1] = self.plane;
        ((rx - x0) / (x1 - x0), (ry - y0) / (y1 - y0))
    }

    /// The same camera moved to `location` (rotation and scale unchanged).
    fn moved_to(&self, location: V3) -> Camera {
        let matrix = with_translation(&self.matrix, location);
        Camera {
            view: invert4(normalized_axes(&matrix)).unwrap_or_else(identity4),
            matrix,
            ..self.clone()
        }
    }

    /// The same camera with every projected offset from the principal point scaled by `k`:
    /// focal length times k (perspective) or ortho_scale divided by k (orthographic).
    fn zoomed(&self, k: f64) -> Camera {
        let persp = self.perspective();
        Camera {
            plane: self.plane.map(|x| x / k),
            lens: if persp { self.lens * k } else { self.lens },
            ortho_scale: if persp {
                self.ortho_scale
            } else {
                self.ortho_scale / k
            },
            ..self.clone()
        }
    }
}

struct Exact {
    front: u64,
    behind: u64,
    min: V3,
    max: V3,
}

struct Obj {
    name: String,
    kind: String,
    matrix: M4,
    bbox: Option<(V3, V3)>,
    exact: Option<Exact>,
}

impl Obj {
    /// World-space bounding-box corners, or the origin for objects without bounds.
    fn corners(&self) -> Vec<V3> {
        match self.bbox {
            Some((lo, hi)) => box_corners(lo, hi)
                .iter()
                .map(|c| transform_point(&self.matrix, *c))
                .collect(),
            None => vec![translation(&self.matrix)],
        }
    }

    fn world_aabb(&self) -> Option<(V3, V3)> {
        self.bbox.map(|_| aabb_of(&self.corners()))
    }
}

struct Frame {
    frame: i64,
    /// Name of the camera object the frame was projected through.
    camera_name: Option<String>,
    camera: Option<Camera>,
    /// The camera's optics and matrix_world as the result echoes them (camera_info).
    camera_info: Value,
    objects: Vec<Obj>,
}

struct Gathered {
    camera: Option<String>,
    /// Render size in pixels (resolution times percentage).
    width: i64,
    height: i64,
    frames: Vec<Frame>,
}

fn num(v: &Value, key: &str) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or(0.0)
}

fn v3_of(v: Option<&Value>) -> Option<V3> {
    v.and_then(super::scene::as_vec3)
}

fn m4_of(v: Option<&Value>) -> Option<M4> {
    let flat: Vec<f64> = v?.as_array()?.iter().filter_map(Value::as_f64).collect();
    if flat.len() != 16 {
        return None;
    }
    let mut m = [[0.0; 4]; 4];
    for (r, row) in m.iter_mut().enumerate() {
        row.copy_from_slice(&flat[r * 4..r * 4 + 4]);
    }
    Some(m)
}

/// Blender's camera view plane (BKE_camera_params_compute_viewplane, Camera.view_frame): AUTO
/// sensor fit follows the wider side of the pixel-aspect-corrected frame, the sensor size is
/// sensor_height only for VERTICAL fit, and lens shift is in units of the fitted side.
fn view_plane(cam: &Value, kind: &str, aspect_x: f64, aspect_y: f64) -> [f64; 4] {
    let fit = cam
        .get("sensor_fit")
        .and_then(Value::as_str)
        .unwrap_or("AUTO");
    let horizontal = match fit {
        "HORIZONTAL" => true,
        "VERTICAL" => false,
        _ => aspect_x >= aspect_y,
    };
    let sensor = if fit == "VERTICAL" {
        num(cam, "sensor_height")
    } else {
        num(cam, "sensor_width")
    };
    // Full size of the fitted side at depth 1 (perspective) or in scene units (orthographic).
    let size = if kind == "ORTHO" {
        num(cam, "ortho_scale")
    } else {
        sensor / num(cam, "lens").max(EPS)
    };
    let (half_x, half_y) = if horizontal {
        (0.5 * size, 0.5 * size * aspect_y / aspect_x)
    } else {
        (0.5 * size * aspect_x / aspect_y, 0.5 * size)
    };
    let (sx, sy) = (num(cam, "shift_x") * size, num(cam, "shift_y") * size);
    [sx - half_x, sx + half_x, sy - half_y, sy + half_y]
}

fn parse_shim(raw: &str, op: &str) -> Result<Value, CommandError> {
    serde_json::from_str(raw)
        .map_err(|e| CommandError::new(ErrorCode::InternalError, format!("Invalid {op} JSON: {e}")))
}

/// Camera lookup failures name the 'camera' param and how to fix it, like the other
/// object lookups; everything else maps as usual.
fn gather_err(e: blender_sys::ShimError) -> CommandError {
    let err = shim_err(e);
    if let Some(name) = err.message.strip_prefix("Camera object not found: ") {
        return CommandError::new(ErrorCode::NotFound, format!("Camera '{name}' not found"))
            .with_hint("Pass an existing camera object in 'camera' (scene.inspect lists objects), or omit it to use the scene camera.")
            .with_details(json!({"camera": name}));
    }
    if err.message == "Scene has no active camera" {
        return CommandError::new(ErrorCode::NotFound, err.message)
            .with_hint("Pass 'camera', or name the camera object.");
    }
    err
}

fn check_missing(v: &Value) -> Result<(), CommandError> {
    match v.get("missing").and_then(Value::as_array) {
        Some(missing) if !missing.is_empty() => Err(CommandError::new(
            ErrorCode::NotFound,
            format!(
                "Object(s) not found: {}",
                missing
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )
        .with_hint("Run `scene.inspect` to list object names.")
        .with_details(json!({"missing": missing}))),
        _ => Ok(()),
    }
}

fn parse_camera(c: &Value, aspect_x: f64, aspect_y: f64) -> Camera {
    let kind = c
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("PERSP")
        .to_string();
    let matrix = m4_of(c.get("matrix_world")).unwrap_or_else(identity4);
    Camera {
        view: invert4(normalized_axes(&matrix)).unwrap_or_else(identity4),
        matrix,
        plane: view_plane(c, &kind, aspect_x, aspect_y),
        lens: num(c, "lens"),
        ortho_scale: num(c, "ortho_scale"),
        clip_start: num(c, "clip_start"),
        clip_end: num(c, "clip_end"),
        kind,
    }
}

/// What the projection used of the camera, by bpy's names: its type, lens or ortho_scale, the
/// fitted sensor side, shift and clip range, and matrix_world (row-major).
fn camera_info(c: &Value) -> Value {
    let ortho = c.get("type").and_then(Value::as_str) == Some("ORTHO");
    let vertical = c.get("sensor_fit").and_then(Value::as_str) == Some("VERTICAL");
    let mut info = Map::new();
    for key in [
        "type",
        if ortho { "ortho_scale" } else { "lens" },
        "sensor_fit",
        if vertical {
            "sensor_height"
        } else {
            "sensor_width"
        },
        "shift_x",
        "shift_y",
        "clip_start",
        "clip_end",
    ] {
        if let Some(value) = c.get(key) {
            info.insert(key.into(), value.clone());
        }
    }
    if let Some(m) = m4_of(c.get("matrix_world")) {
        info.insert("matrix_world".into(), json!(m));
    }
    let mut info = Value::Object(info);
    round_json_value(&mut info);
    info
}

fn parse_object(o: &Value) -> Obj {
    let text = |k: &str| o.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    Obj {
        name: text("name"),
        kind: text("type"),
        matrix: m4_of(o.get("matrix_world")).unwrap_or_else(identity4),
        bbox: v3_of(o.get("bbox_min")).zip(v3_of(o.get("bbox_max"))),
        exact: o.get("exact").filter(|e| e.is_object()).map(|e| Exact {
            front: e.get("front").and_then(Value::as_u64).unwrap_or(0),
            behind: e.get("behind").and_then(Value::as_u64).unwrap_or(0),
            min: v3_of(e.get("min")).unwrap_or([0.0; 3]),
            max: v3_of(e.get("max")).unwrap_or([0.0; 3]),
        }),
    }
}

/// One shim call: per frame the camera and every object's world matrix and local bounds
/// (plus camera-space mesh extents with exact=true).
fn gather(engine: &BlenderEngine, payload: Value) -> Result<Gathered, CommandError> {
    let raw = engine
        .inspect_op_json("spatial_gather", &payload.to_string())
        .map_err(gather_err)?;
    let v = parse_shim(&raw, "spatial_gather")?;
    check_missing(&v)?;
    let (res_x, res_y) = (num(&v, "res_x"), num(&v, "res_y"));
    let pct = v.get("res_pct").and_then(Value::as_i64).unwrap_or(100);
    let aspect_x = res_x * num(&v, "pixel_aspect_x");
    let aspect_y = res_y * num(&v, "pixel_aspect_y");
    let camera = v.get("camera").and_then(Value::as_str).map(str::to_string);
    let frames = v
        .get("frames")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|fr| Frame {
            frame: fr.get("frame").and_then(Value::as_i64).unwrap_or(0),
            camera_name: camera.clone(),
            camera: fr
                .get("camera")
                .filter(|c| c.is_object())
                .map(|c| parse_camera(c, aspect_x, aspect_y)),
            camera_info: fr
                .get("camera")
                .filter(|c| c.is_object())
                .map(camera_info)
                .unwrap_or(Value::Null),
            objects: fr
                .get("objects")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .map(parse_object)
                .collect(),
        })
        .collect();
    Ok(Gathered {
        camera,
        width: res_x as i64 * pct / 100,
        height: res_y as i64 * pct / 100,
        frames,
    })
}

fn current_frame(engine: &BlenderEngine) -> Vec<i64> {
    shots::rna_value(engine, "scene.frame_current")
        .and_then(|v| v.as_i64())
        .into_iter()
        .collect()
}

/// Without 'camera', the camera Blender renders each of `frames` with when timeline markers
/// bind cameras (the shot rule), as (camera, frames) groups in first-use order. None
/// when 'camera' is passed or no marker binds a camera (the scene camera is used).
fn marker_cameras(
    engine: &BlenderEngine,
    params: &Value,
    frames: &[i64],
) -> Option<Vec<(String, Vec<i64>)>> {
    if params.get("camera").is_some() {
        return None;
    }
    let (lo, hi) = (*frames.iter().min()?, *frames.iter().max()?);
    let (shots, _) = shots::scene_shots(engine, lo as i32, hi as i32);
    let mut groups: Vec<(String, Vec<i64>)> = Vec::new();
    for &f in frames {
        let shot = shots
            .iter()
            .find(|s| (i64::from(s.start)..=i64::from(s.end)).contains(&f))?;
        match groups.iter_mut().find(|(c, _)| *c == shot.camera) {
            Some((_, fs)) => fs.push(f),
            None => groups.push((shot.camera.clone(), vec![f])),
        }
    }
    Some(groups)
}

/// gather() at `frames` (None: the current frame), one call per camera when markers switch
/// cameras over them (see marker_cameras); frames come back in order.
fn gather_frames(
    engine: &BlenderEngine,
    params: &Value,
    mut payload: Map<String, Value>,
    frames: Option<Vec<i64>>,
) -> Result<Gathered, CommandError> {
    let list = frames.clone().unwrap_or_else(|| current_frame(engine));
    let Some(groups) = marker_cameras(engine, params, &list) else {
        if let Some(f) = frames {
            payload.insert("frames".into(), json!(f));
        }
        return gather(engine, Value::Object(payload));
    };
    let mut out: Option<Gathered> = None;
    for (camera, fs) in groups {
        let mut p = payload.clone();
        p.insert("camera".into(), json!(camera));
        p.insert("frames".into(), json!(fs));
        let g = gather(engine, Value::Object(p))?;
        match &mut out {
            Some(o) => o.frames.extend(g.frames),
            None => out = Some(g),
        }
    }
    let mut g = out.ok_or_else(|| validation("no frames to evaluate"))?;
    g.frames.sort_by_key(|f| f.frame);
    g.camera = g.frames.first().and_then(|f| f.camera_name.clone());
    Ok(g)
}

// ---------------------------------------------------------------------------
// Hierarchies (include_children / ignore_same_hierarchy)
// ---------------------------------------------------------------------------

/// Object types with evaluated geometry; other descendants (armatures, empties, lights,
/// cameras) only carry the hierarchy.
const GEOMETRY_TYPES: [&str; 9] = [
    "MESH",
    "CURVE",
    "SURFACE",
    "FONT",
    "META",
    "VOLUME",
    "POINTCLOUD",
    "CURVES",
    "GREASEPENCIL",
];

struct Node {
    kind: String,
    parent: Option<String>,
    children: Vec<String>,
    geometry: bool,
    hide_render: bool,
}

/// Parent links of every scene object, from one scene_full gather.
struct Hierarchy {
    nodes: HashMap<String, Node>,
}

impl Hierarchy {
    fn gather(engine: &BlenderEngine) -> Result<Self, CommandError> {
        Ok(Self::from_scene(&gather_scene_full(engine)?))
    }

    fn from_scene(full: &Value) -> Self {
        let mut nodes = HashMap::new();
        let rows = full.get("objects").and_then(Value::as_array);
        for o in rows.into_iter().flatten() {
            let Some(name) = o.get("name").and_then(Value::as_str) else {
                continue;
            };
            let kind = o.get("type").and_then(Value::as_str).unwrap_or("");
            nodes.insert(
                name.to_string(),
                Node {
                    kind: kind.to_string(),
                    parent: o.get("parent").and_then(Value::as_str).map(str::to_string),
                    children: Vec::new(),
                    geometry: GEOMETRY_TYPES.contains(&kind),
                    hide_render: o.get("hide_render").and_then(Value::as_bool) == Some(true),
                },
            );
        }
        let mut links: Vec<(String, String)> = nodes
            .iter()
            .filter_map(|(n, node)| node.parent.clone().map(|p| (p, n.clone())))
            .collect();
        links.sort();
        for (parent, child) in links {
            if let Some(p) = nodes.get_mut(&parent) {
                p.children.push(child);
            }
        }
        Hierarchy { nodes }
    }

    fn kind(&self, name: &str) -> Option<&str> {
        self.nodes.get(name).map(|n| n.kind.as_str())
    }

    /// The object and its ancestors, nearest first.
    fn chain<'a>(&'a self, name: &'a str) -> Vec<&'a str> {
        let mut out = vec![name];
        while let Some(p) = self
            .nodes
            .get(out[out.len() - 1])
            .and_then(|n| n.parent.as_deref())
        {
            if out.contains(&p) {
                break;
            }
            out.push(p);
        }
        out
    }

    /// What a listed object stands for with include_children: itself when it has geometry, plus
    /// every descendant with geometry that renders (hide_render off). An object with no
    /// geometry anywhere below it stands for itself.
    fn members(&self, name: &str) -> Vec<String> {
        let Some(root) = self.nodes.get(name) else {
            return vec![name.to_string()];
        };
        let mut out = Vec::new();
        if root.geometry {
            out.push(name.to_string());
        }
        let mut stack: Vec<&str> = root.children.iter().rev().map(String::as_str).collect();
        while let Some(n) = stack.pop() {
            let Some(node) = self.nodes.get(n) else {
                continue;
            };
            if node.geometry && !node.hide_render && n != name && !out.iter().any(|o| o == n) {
                out.push(n.to_string());
            }
            stack.extend(node.children.iter().rev().map(String::as_str));
        }
        if out.is_empty() {
            out.push(name.to_string());
        }
        out
    }

    /// The hierarchy an object belongs to for ignore_same_hierarchy: its nearest ancestor (or
    /// itself) among `listed` when given, otherwise its top-level ancestor.
    fn unit<'a>(&'a self, name: &'a str, listed: Option<&[String]>) -> &'a str {
        let chain = self.chain(name);
        listed
            .and_then(|l| chain.iter().find(|n| l.iter().any(|x| x == *n)))
            .unwrap_or(&chain[chain.len() - 1])
    }
}

/// Unique names of every listed object's members, in order.
fn expand_members(h: &Hierarchy, names: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for n in names {
        for m in h.members(n) {
            if !out.contains(&m) {
                out.push(m);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Projection
// ---------------------------------------------------------------------------

/// Where a set of world points lands in a camera frame.
struct Projection {
    /// u0, v0, u1, v1 in frame units; None when nothing is in front of the near plane.
    bounds: Option<[f64; 4]>,
    /// The camera's view plane (see `Camera::plane`) when it is a perspective one.
    persp_plane: Option<[f64; 4]>,
    depth: Option<(f64, f64)>,
    behind: bool,
    near_clipped: bool,
    far_clipped: bool,
    beyond_far: bool,
}

impl Projection {
    fn behind_camera() -> Self {
        Projection {
            bounds: None,
            persp_plane: None,
            depth: None,
            behind: true,
            near_clipped: false,
            far_clipped: false,
            beyond_far: false,
        }
    }

    /// Share of the projected extent inside the frame (0 when behind or past clip_end).
    ///
    /// Geometry crossing a perspective camera's near plane projects to an extent that grows
    /// without bound near the camera, so its share is taken over view angles instead
    /// (`angular_fraction`).
    fn visible_fraction(&self) -> f64 {
        let Some([u0, v0, u1, v1]) = self.bounds.filter(|_| !self.beyond_far) else {
            return 0.0;
        };
        if let Some(plane) = self.persp_plane.filter(|_| self.near_clipped) {
            return angular_fraction([u0, v0, u1, v1], plane);
        }
        let iu = (u1.min(1.0) - u0.max(0.0)).max(0.0);
        let iv = (v1.min(1.0) - v0.max(0.0)).max(0.0);
        let (w, h) = (u1 - u0, v1 - v0);
        let inside_u = u0 <= 1.0 && u1 >= 0.0;
        let inside_v = v0 <= 1.0 && v1 >= 0.0;
        match (w > EPS, h > EPS) {
            (true, true) => iu * iv / (w * h),
            (true, false) if inside_v => iu / w,
            (false, true) if inside_u => iv / h,
            (false, false) if inside_u && inside_v => 1.0,
            _ => 0.0,
        }
    }

    /// Share of the frame area the projected extent covers.
    fn coverage(&self) -> f64 {
        match self.bounds {
            Some([u0, v0, u1, v1]) if !self.beyond_far => {
                (u1.min(1.0) - u0.max(0.0)).max(0.0) * (v1.min(1.0) - v0.max(0.0)).max(0.0)
            }
            _ => 0.0,
        }
    }

    fn cropped(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if let Some([u0, v0, u1, v1]) = self.bounds
            && self.visible_fraction() > 0.0
        {
            for (cut, edge) in [
                (u0 < -EPS, "left"),
                (u1 > 1.0 + EPS, "right"),
                (v0 < -EPS, "bottom"),
                (v1 > 1.0 + EPS, "top"),
            ] {
                if cut {
                    out.push(edge);
                }
            }
        }
        out
    }

    /// Geometry crossing a perspective camera's near plane projects without bound near the
    /// camera, so its bounds run past the frame.
    fn near_bounds_unbounded(&self) -> bool {
        self.near_clipped && self.persp_plane.is_some()
    }

    fn clipped(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.near_clipped {
            out.push("near");
        }
        if self.far_clipped {
            out.push("far");
        }
        out
    }

    #[cfg(test)]
    fn fill(&self) -> Option<f64> {
        self.bounds.map(|[u0, v0, u1, v1]| (u1 - u0).max(v1 - v0))
    }

    /// One projection for several: the union of the in-front extents, behind or past clip_end
    /// only when every part is.
    fn union(cam: &Camera, parts: &[Projection]) -> Projection {
        let front: Vec<&Projection> = parts.iter().filter(|p| !p.behind).collect();
        if front.is_empty() {
            return Projection::behind_camera();
        }
        let mut out = Projection {
            bounds: None,
            persp_plane: cam.perspective().then_some(cam.plane),
            depth: None,
            behind: false,
            near_clipped: parts.iter().any(|p| p.near_clipped),
            far_clipped: front.iter().any(|p| p.far_clipped),
            beyond_far: front.iter().all(|p| p.beyond_far),
        };
        for p in front {
            if let Some(b) = p.bounds {
                out.bounds = Some(match out.bounds {
                    Some(u) => [
                        u[0].min(b[0]),
                        u[1].min(b[1]),
                        u[2].max(b[2]),
                        u[3].max(b[3]),
                    ],
                    None => b,
                });
            }
            if let Some((a, b)) = p.depth {
                widen(&mut out.depth, a, b);
            }
        }
        out
    }
}

/// Share of the view-angle extent of `bounds` (frame units) inside the frame of a perspective
/// view plane: each axis maps through atan(x / depth), which stays finite up to the near plane.
fn angular_fraction(bounds: [f64; 4], plane: [f64; 4]) -> f64 {
    let [x0, x1, y0, y1] = plane;
    let angle = |t: f64, lo: f64, hi: f64| (lo + t * (hi - lo)).atan();
    let axis = |a0: f64, a1: f64, lo: f64, hi: f64| {
        let (f0, f1) = (lo.atan(), hi.atan());
        let inside = (a1.min(f1) - a0.max(f0)).max(0.0);
        if a1 - a0 > EPS {
            Some(inside / (a1 - a0))
        } else {
            (a0 >= f0 && a0 <= f1).then_some(1.0)
        }
    };
    let h = axis(angle(bounds[0], x0, x1), angle(bounds[2], x0, x1), x0, x1);
    let v = axis(angle(bounds[1], y0, y1), angle(bounds[3], y0, y1), y0, y1);
    h.zip(v).map_or(0.0, |(h, v)| h * v)
}

/// Project world points; `edges` (index pairs) are clipped against the near plane so a box
/// crossing it keeps its in-front part instead of projecting through the camera.
fn project_points(cam: &Camera, world: &[V3], edges: &[(usize, usize)]) -> Projection {
    let near = cam.clip_start;
    let local: Vec<V3> = world
        .iter()
        .map(|p| transform_point(&cam.view, *p))
        .collect();
    let mut front: Vec<V3> = local.iter().copied().filter(|c| -c[2] >= near).collect();
    let behind_count = local.len() - front.len();
    if front.is_empty() {
        return Projection::behind_camera();
    }
    if behind_count > 0 {
        for &(a, b) in edges {
            let (pa, pb) = (local[a], local[b]);
            let (da, db) = (-pa[2], -pb[2]);
            if (da >= near) != (db >= near) {
                let t = (near - da) / (db - da);
                front.push(add(pa, scale(sub(pb, pa), t)));
            }
        }
    }
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let (mut dmin, mut dmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for c in &front {
        let d = -c[2];
        let (rx, ry) = if cam.perspective() {
            (c[0] / d, c[1] / d)
        } else {
            (c[0], c[1])
        };
        let (u, v) = cam.to_frame(rx, ry);
        b = [b[0].min(u), b[1].min(v), b[2].max(u), b[3].max(v)];
        dmin = dmin.min(d);
        dmax = dmax.max(d);
    }
    Projection {
        bounds: Some(b),
        persp_plane: cam.perspective().then_some(cam.plane),
        depth: Some((dmin, dmax)),
        behind: false,
        near_clipped: behind_count > 0,
        far_clipped: dmax > cam.clip_end,
        beyond_far: dmin > cam.clip_end,
    }
}

/// Projection of evaluated mesh vertices from the shim's camera-space extent.
fn project_exact(cam: &Camera, e: &Exact) -> Projection {
    if e.front == 0 {
        return Projection::behind_camera();
    }
    let (u0, v0) = cam.to_frame(e.min[0], e.min[1]);
    let (u1, v1) = cam.to_frame(e.max[0], e.max[1]);
    Projection {
        bounds: Some([u0, v0, u1, v1]),
        persp_plane: cam.perspective().then_some(cam.plane),
        depth: Some((e.min[2], e.max[2])),
        behind: false,
        near_clipped: e.behind > 0,
        far_clipped: e.max[2] > cam.clip_end,
        beyond_far: e.min[2] > cam.clip_end,
    }
}

struct Row {
    name: String,
    kind: String,
    proj: Projection,
    distance: f64,
    source: &'static str,
    /// Objects projected as one unit (include_children).
    included: Option<usize>,
}

impl Row {
    fn in_frame(&self) -> bool {
        self.proj.visible_fraction() > 0.0
    }
}

fn project_object(cam: &Camera, obj: &Obj) -> Row {
    let corners = obj.corners();
    let center = scale(
        corners.iter().fold([0.0; 3], |acc, c| add(acc, *c)),
        1.0 / corners.len() as f64,
    );
    let (proj, source) = match &obj.exact {
        Some(e) => (project_exact(cam, e), "mesh"),
        None if corners.len() == 8 => (project_points(cam, &corners, &box_edges()), "bounds"),
        None => (project_points(cam, &corners, &[]), "origin"),
    };
    Row {
        name: obj.name.clone(),
        kind: obj.kind.clone(),
        proj,
        distance: length(sub(center, cam.location())),
        source,
        included: None,
    }
}

/// A listed object and its members (include_children) projected as one unit.
fn project_group(cam: &Camera, name: &str, kind: &str, members: &[&Obj], exact: bool) -> Row {
    let parts: Vec<Projection> = members
        .iter()
        .map(|o| project_object(cam, o).proj)
        .collect();
    let corners: Vec<V3> = members.iter().flat_map(|o| o.corners()).collect();
    let (lo, hi) = aabb_of(&corners);
    Row {
        name: name.to_string(),
        kind: kind.to_string(),
        proj: Projection::union(cam, &parts),
        distance: length(sub(scale(add(lo, hi), 0.5), cam.location())),
        source: if exact {
            "hierarchy_exact"
        } else {
            "hierarchy_bounds"
        },
        included: Some(members.len()),
    }
}

/// camera.project's note on a row whose geometry crosses a perspective camera's near plane.
const NEAR_PLANE_NOTE: &str = "Crosses the near plane: part of it is behind the camera, so bounds and pixels extend past the frame; use visible_fraction and frame_coverage.";

/// Pixel rectangle [x0, y0, x1, y1] with the image's top-left origin.
fn pixels(b: [f64; 4], width: i64, height: i64) -> Value {
    let (w, h) = (width as f64, height as f64);
    json!([
        r5(b[0] * w),
        r5((1.0 - b[3]) * h),
        r5(b[2] * w),
        r5((1.0 - b[1]) * h)
    ])
}

fn row_json(row: &Row, width: i64, height: i64) -> Value {
    let p = &row.proj;
    let mut out = json!({
        "name": row.name,
        "type": row.kind,
        "in_frame": row.in_frame(),
        "visible_fraction": r5(p.visible_fraction()),
        "frame_coverage": r5(p.coverage()),
        "bounds": p.bounds.map(round_vec3),
        "pixels": p.bounds.map(|b| pixels(b, width, height)),
        "cropped": p.cropped(),
        "distance": r5(row.distance),
        "depth": p.depth.map(|(a, b)| json!([r5(a), r5(b)])),
        "behind_camera": p.behind,
        "clipped": p.clipped(),
        "source": row.source,
    });
    if let Some(n) = row.included {
        out["included_count"] = json!(n);
    }
    if p.near_bounds_unbounded() {
        out["note"] = json!(NEAR_PLANE_NOTE);
    }
    out
}

/// Min/max summary of one object's rows over a frame range.
#[derive(Default)]
struct Summary {
    kind: String,
    source: &'static str,
    included: Option<usize>,
    frames_in_frame: u64,
    frames_behind: u64,
    visible: Option<(f64, f64)>,
    coverage: Option<(f64, f64)>,
    distance: Option<(f64, f64)>,
    depth: Option<(f64, f64)>,
    bounds: Option<[f64; 4]>,
    cropped: Vec<&'static str>,
    clipped: Vec<&'static str>,
    near_note: bool,
}

fn widen(range: &mut Option<(f64, f64)>, lo: f64, hi: f64) {
    *range = Some(match *range {
        Some((a, b)) => (a.min(lo), b.max(hi)),
        None => (lo, hi),
    });
}

fn union(into: &mut Vec<&'static str>, items: Vec<&'static str>) {
    for item in items {
        if !into.contains(&item) {
            into.push(item);
        }
    }
}

impl Summary {
    fn add(&mut self, row: &Row) {
        let p = &row.proj;
        self.kind = row.kind.clone();
        self.source = row.source;
        self.included = row.included;
        self.frames_in_frame += u64::from(row.in_frame());
        self.frames_behind += u64::from(p.behind);
        widen(
            &mut self.visible,
            p.visible_fraction(),
            p.visible_fraction(),
        );
        widen(&mut self.coverage, p.coverage(), p.coverage());
        widen(&mut self.distance, row.distance, row.distance);
        if let Some((a, b)) = p.depth {
            widen(&mut self.depth, a, b);
        }
        if let Some(b) = p.bounds {
            self.bounds = Some(match self.bounds {
                Some(u) => [
                    u[0].min(b[0]),
                    u[1].min(b[1]),
                    u[2].max(b[2]),
                    u[3].max(b[3]),
                ],
                None => b,
            });
        }
        union(&mut self.cropped, p.cropped());
        union(&mut self.clipped, p.clipped());
        self.near_note |= p.near_bounds_unbounded();
    }

    fn json(&self, name: &str, width: i64, height: i64) -> Value {
        let range = |r: Option<(f64, f64)>| {
            r.map(|(a, b)| json!({"min": r5(a), "max": r5(b)}))
                .unwrap_or(Value::Null)
        };
        let mut out = json!({
            "name": name,
            "type": self.kind,
            "in_frame": self.frames_in_frame > 0,
            "frames_in_frame": self.frames_in_frame,
            "frames_behind": self.frames_behind,
            "visible_fraction": range(self.visible),
            "frame_coverage": range(self.coverage),
            "bounds": self.bounds.map(round_vec3),
            "pixels": self.bounds.map(|b| pixels(b, width, height)),
            "cropped": self.cropped,
            "distance": range(self.distance),
            "depth": self.depth.map(|(a, b)| json!([r5(a), r5(b)])),
            "clipped": self.clipped,
            "source": self.source,
        });
        if let Some(n) = self.included {
            out["included_count"] = json!(n);
        }
        if self.near_note {
            out["note"] = json!(NEAR_PLANE_NOTE);
        }
        out
    }
}

/// The frame's camera, which must be a perspective or orthographic camera.
fn frame_camera<'a>(frame: &'a Frame, name: &str) -> Result<&'a Camera, CommandError> {
    let cam = frame.camera.as_ref().ok_or_else(|| {
        CommandError::new(ErrorCode::NotFound, "Scene has no active camera")
            .with_hint("Pass 'camera', or name the camera object.")
    })?;
    if cam.kind != "PERSP" && cam.kind != "ORTHO" {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Camera '{name}' is {}; only PERSP and ORTHO cameras project to a flat frame",
                cam.kind
            ),
        )
        .with_hint("Use another camera object."));
    }
    Ok(cam)
}

fn camera_payload(params: &Value) -> Map<String, Value> {
    let mut payload = Map::new();
    payload.insert("camera_required".into(), json!(true));
    if let Some(c) = params.get("camera").and_then(Value::as_str) {
        payload.insert("camera".into(), json!(c));
    }
    payload.insert("exact".into(), json!(bool_param(params, "exact")));
    payload
}

// ---------------------------------------------------------------------------
// Occlusion (occlusion=true)
// ---------------------------------------------------------------------------

/// Long side of the occlusion buffer in pixels when occlusion_resolution is not given.
const OCCLUSION_RESOLUTION: i64 = 512;
/// Occluders listed per row, most hiding first.
const MAX_OCCLUDERS: usize = 5;

/// One target's pixels at one frame from the shim's depth + object-index pass.
#[derive(Clone, Default)]
struct OccCount {
    pixels: u64,
    visible: u64,
    /// Pixels hidden per occluder, most first.
    occluders: Vec<(String, u64)>,
}

impl OccCount {
    fn parse(v: &Value) -> Self {
        let n = |k: &str| v.get(k).and_then(Value::as_u64).unwrap_or(0);
        OccCount {
            pixels: n("pixels"),
            visible: n("visible"),
            occluders: v
                .get("occluders")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .map(|o| {
                    let name = o.get("name").and_then(Value::as_str).unwrap_or("");
                    let px = o.get("pixels").and_then(Value::as_u64).unwrap_or(0);
                    (name.to_string(), px)
                })
                .collect(),
        }
    }

    /// Share of the target's in-frame pixels not hidden by other objects; None out of frame.
    fn unoccluded(&self) -> Option<f64> {
        (self.pixels > 0).then(|| self.visible as f64 / self.pixels as f64)
    }

    fn share(&self, px: u64) -> f64 {
        px as f64 / self.pixels.max(1) as f64
    }

    fn json(&self) -> Value {
        json!({
            "unoccluded_fraction": self.unoccluded().map(r5),
            "pixels": self.pixels,
            "occluders": self.occluders.iter().take(MAX_OCCLUDERS)
                .map(|(name, px)| json!({"name": name, "fraction": r5(self.share(*px))}))
                .collect::<Vec<_>>(),
        })
    }
}

/// Occlusion of one row at one frame; parts are the members of an include_children group, each
/// hidden by anything else, its own group included.
#[derive(Clone, Default)]
struct OccRow {
    whole: OccCount,
    parts: Vec<(String, OccCount)>,
}

impl OccRow {
    fn json(&self) -> Value {
        let mut out = self.whole.json();
        if self.parts.is_empty() {
            return out;
        }
        let mut parts: Vec<&(String, OccCount)> = self
            .parts
            .iter()
            .filter(|(_, c)| c.unoccluded().is_some_and(|f| f < 1.0))
            .collect();
        parts.sort_by(|a, b| {
            let f = |c: &OccCount| c.unoccluded().unwrap_or(1.0);
            f(&a.1).total_cmp(&f(&b.1))
        });
        out["parts"] = parts
            .iter()
            .map(|(name, c)| {
                let mut p = c.json();
                p["name"] = json!(name);
                p
            })
            .collect();
        out
    }
}

/// An occluder over a frame range: its largest share, where, and the frames it hides anything in.
struct OccSpan {
    name: String,
    fraction: f64,
    peak_frame: i64,
    frames: u64,
    frame_start: i64,
    frame_end: i64,
}

/// Occlusion of one row over a frame range.
#[derive(Default)]
struct OccSummary {
    unoccluded: Option<(f64, f64)>,
    min_frame: Option<i64>,
    pixels: Option<(f64, f64)>,
    occluders: Vec<OccSpan>,
    parts: Vec<(String, OccSummary)>,
}

impl OccSummary {
    fn add_count(&mut self, frame: i64, c: &OccCount) {
        let Some(f) = c.unoccluded() else {
            return;
        };
        if self.unoccluded.is_none_or(|(lo, _)| f < lo) {
            self.min_frame = Some(frame);
        }
        widen(&mut self.unoccluded, f, f);
        widen(&mut self.pixels, c.pixels as f64, c.pixels as f64);
        for (name, px) in &c.occluders {
            let share = c.share(*px);
            match self.occluders.iter_mut().find(|s| s.name == *name) {
                Some(s) => {
                    if share > s.fraction {
                        s.fraction = share;
                        s.peak_frame = frame;
                    }
                    s.frames += 1;
                    s.frame_end = frame;
                }
                None => self.occluders.push(OccSpan {
                    name: name.clone(),
                    fraction: share,
                    peak_frame: frame,
                    frames: 1,
                    frame_start: frame,
                    frame_end: frame,
                }),
            }
        }
    }

    fn add(&mut self, frame: i64, row: &OccRow) {
        self.add_count(frame, &row.whole);
        for (i, (name, c)) in row.parts.iter().enumerate() {
            if self.parts.len() <= i {
                self.parts.push((name.clone(), OccSummary::default()));
            }
            self.parts[i].1.add_count(frame, c);
        }
    }

    fn json(&self) -> Value {
        let range = |r: Option<(f64, f64)>| {
            r.map(|(a, b)| json!({"min": r5(a), "max": r5(b)}))
                .unwrap_or(Value::Null)
        };
        let mut occluders: Vec<&OccSpan> = self.occluders.iter().collect();
        occluders.sort_by(|a, b| b.fraction.total_cmp(&a.fraction));
        let mut out = json!({
            "unoccluded_fraction": range(self.unoccluded),
            "min_frame": self.min_frame,
            "pixels": range(self.pixels),
            "occluders": occluders.iter().take(MAX_OCCLUDERS).map(|s| json!({
                "name": s.name,
                "fraction": r5(s.fraction),
                "peak_frame": s.peak_frame,
                "frames": s.frames,
                "frame_start": s.frame_start,
                "frame_end": s.frame_end,
            })).collect::<Vec<_>>(),
        });
        if !self.parts.is_empty() {
            let mut parts: Vec<&(String, OccSummary)> = self
                .parts
                .iter()
                .filter(|(_, s)| s.unoccluded.is_some_and(|(lo, _)| lo < 1.0))
                .collect();
            parts.sort_by(|a, b| {
                let lo = |s: &OccSummary| s.unoccluded.map_or(1.0, |(lo, _)| lo);
                lo(&a.1).total_cmp(&lo(&b.1))
            });
            out["parts"] = parts
                .iter()
                .map(|(name, s)| {
                    let mut p = s.json();
                    p["name"] = json!(name);
                    p
                })
                .collect();
        }
        out
    }
}

/// Occlusion pass result: rows per frame (in the targets' order) and the buffer size.
struct Occlusion {
    frames: HashMap<i64, Vec<OccRow>>,
    buffer: [i64; 2],
}

fn occlusion_resolution(params: &Value) -> i64 {
    params
        .get("occlusion_resolution")
        .and_then(Value::as_i64)
        .unwrap_or(OCCLUSION_RESOLUTION)
}

/// Rasterize the scene's renderable geometry into a depth + object-index buffer at each frame
/// (through the frame's camera, marker switches included) and measure how much of each target
/// (a list of member objects) is hidden and by what.
fn occlusion(
    engine: &BlenderEngine,
    params: &Value,
    targets: &[Vec<String>],
    frames: &[i64],
) -> Result<Occlusion, CommandError> {
    let groups = marker_cameras(engine, params, frames).unwrap_or_else(|| {
        let camera = params.get("camera").and_then(Value::as_str).unwrap_or("");
        vec![(camera.to_string(), frames.to_vec())]
    });
    let mut out = Occlusion {
        frames: HashMap::new(),
        buffer: [0, 0],
    };
    for (camera, fs) in groups {
        let mut payload = json!({
            "targets": targets,
            "frames": fs,
            "resolution": occlusion_resolution(params),
        });
        if !camera.is_empty() {
            payload["camera"] = json!(camera);
        }
        let raw = engine
            .inspect_op_json("spatial_occlusion", &payload.to_string())
            .map_err(gather_err)?;
        let v = parse_shim(&raw, "spatial_occlusion")?;
        check_missing(&v)?;
        out.buffer = [
            v.get("width").and_then(Value::as_i64).unwrap_or(0),
            v.get("height").and_then(Value::as_i64).unwrap_or(0),
        ];
        for fr in v
            .get("frames")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let rows = fr
                .get("targets")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .map(|t| OccRow {
                    whole: OccCount::parse(t),
                    parts: t
                        .get("parts")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .map(|p| {
                            let name = p.get("name").and_then(Value::as_str).unwrap_or("");
                            (name.to_string(), OccCount::parse(p))
                        })
                        .collect(),
                })
                .collect();
            let frame = fr.get("frame").and_then(Value::as_i64).unwrap_or(0);
            out.frames.insert(frame, rows);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// camera.project
// ---------------------------------------------------------------------------

pub fn handle_project(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let mut payload = camera_payload(params);
    let listed = str_list(params, "objects");
    // include_children: one (name, type, members) group per listed object.
    let mut groups = Vec::new();
    if bool_param(params, "include_children") {
        let listed = listed.as_ref().filter(|l| !l.is_empty()).ok_or_else(|| {
            validation("include_children needs the objects to project in 'objects'")
        })?;
        let h = Hierarchy::gather(ctx.engine)?;
        for n in listed {
            let kind = h.kind(n).unwrap_or("").to_string();
            groups.push((n.clone(), kind, h.members(n)));
        }
        payload.insert("objects".into(), json!(expand_members(&h, listed)));
    } else if let Some(objects) = &listed {
        payload.insert("objects".into(), json!(objects));
    }
    let frames = frames_param(ctx.engine, params)?;
    let g = gather_frames(ctx.engine, params, payload, frames)?;
    let camera = g.camera.clone().unwrap_or_default();
    let exact = bool_param(params, "exact");
    let per_frame = bool_param(params, "per_frame");
    let range = g.frames.len() > 1;
    let occ = if bool_param(params, "occlusion") {
        let targets: Vec<Vec<String>> = if groups.is_empty() {
            g.frames
                .first()
                .map(|f| f.objects.iter().map(|o| vec![o.name.clone()]).collect())
                .unwrap_or_default()
        } else {
            groups.iter().map(|(_, _, m)| m.clone()).collect()
        };
        let frames: Vec<i64> = g.frames.iter().map(|f| f.frame).collect();
        Some(occlusion(ctx.engine, params, &targets, &frames)?)
    } else {
        None
    };
    let mut occ_summaries: Vec<OccSummary> = Vec::new();
    let mut summaries: Vec<(String, Summary)> = Vec::new();
    let mut objects = Vec::new();
    let mut frame_rows = Vec::new();
    // Consecutive frames through the same camera: (camera, first, last).
    let mut cameras: Vec<(String, i64, i64)> = Vec::new();
    for frame in &g.frames {
        let name = frame.camera_name.clone().unwrap_or_default();
        match cameras.last_mut() {
            Some((c, _, last)) if *c == name => *last = frame.frame,
            _ => cameras.push((name.clone(), frame.frame, frame.frame)),
        }
        let cam = frame_camera(frame, &name)?;
        let projected: Vec<Row> = if groups.is_empty() {
            frame
                .objects
                .iter()
                .map(|o| project_object(cam, o))
                .collect()
        } else {
            groups
                .iter()
                .map(|(name, kind, members)| {
                    let objs: Vec<&Obj> = frame
                        .objects
                        .iter()
                        .filter(|o| members.contains(&o.name))
                        .collect();
                    project_group(cam, name, kind, &objs, exact)
                })
                .collect()
        };
        let mut rows = Vec::new();
        let occ_rows = occ.as_ref().and_then(|o| o.frames.get(&frame.frame));
        for (i, row) in projected.iter().enumerate() {
            let occ_row = occ_rows.and_then(|r| r.get(i));
            if range {
                if summaries.len() <= i {
                    summaries.push((row.name.clone(), Summary::default()));
                    occ_summaries.push(OccSummary::default());
                }
                summaries[i].1.add(row);
                if let Some(o) = occ_row {
                    occ_summaries[i].add(frame.frame, o);
                }
            }
            if per_frame || !range {
                let mut j = row_json(row, g.width, g.height);
                if occ.is_some() {
                    j["occlusion"] = occ_row.map(OccRow::json).unwrap_or(Value::Null);
                }
                rows.push(j);
            }
        }
        if per_frame {
            frame_rows.push(json!({"frame": frame.frame, "camera": name, "objects": rows.clone()}));
        }
        if !range {
            objects = rows;
        }
    }
    if range {
        objects = summaries
            .iter()
            .zip(&occ_summaries)
            .map(|((name, s), o)| {
                let mut j = s.json(name, g.width, g.height);
                if occ.is_some() {
                    j["occlusion"] = o.json();
                }
                j
            })
            .collect();
    }
    // Without objects: what the camera sees, largest first.
    let shot = listed.is_none().then(|| {
        let candidates = objects.len();
        let visible = in_shot(&mut objects, params);
        for frame in &mut frame_rows {
            if let Some(rows) = frame["objects"].as_array_mut() {
                in_shot(rows, params);
            }
        }
        (candidates, visible)
    });
    let mut out = json!({
        "camera": camera,
        "resolution": [g.width, g.height],
        "frame_start": g.frames.first().map(|f| f.frame).unwrap_or(0),
        "frame_end": g.frames.last().map(|f| f.frame).unwrap_or(0),
        "frame_count": g.frames.len(),
        "objects": objects,
    });
    if let Some(info) = g
        .frames
        .first()
        .map(|f| &f.camera_info)
        .filter(|i| !i.is_null())
    {
        out["camera_info"] = info.clone();
    }
    if let Some((candidates, visible)) = shot {
        out["candidates"] = json!(candidates);
        out["visible_count"] = json!(visible);
    }
    if cameras.len() > 1 {
        out["cameras"] = cameras
            .iter()
            .map(|(c, a, b)| json!({"camera": c, "frame_start": a, "frame_end": b}))
            .collect();
    }
    if per_frame {
        out["per_frame"] = Value::Array(frame_rows);
    }
    if let Some(o) = &occ {
        out["occlusion_buffer"] = json!(o.buffer);
    }
    if !exact && !g.frames.is_empty() && out["objects"].as_array().is_some_and(|o| !o.is_empty()) {
        out["hint"] = json!(
            "Bounding-box corners: exact=true projects the evaluated mesh vertices for tight bounds              (as camera.fit exact=true measures)."
        );
    }
    Ok(out)
}

/// Keep the rows in frame (at any evaluated frame) that cover at least min_coverage of it,
/// largest coverage first (ties: nearest), at most limit; returns how many were in frame.
/// Range rows compare their largest coverage and smallest distance.
fn in_shot(rows: &mut Vec<Value>, params: &Value) -> usize {
    let value = |row: &Value, key: &str, end: &str| {
        let v = &row[key];
        v.as_f64().or_else(|| v[end].as_f64()).unwrap_or(0.0)
    };
    let min_coverage = params
        .get("min_coverage")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    rows.retain(|r| r["in_frame"] == true && value(r, "frame_coverage", "max") >= min_coverage);
    rows.sort_by(|a, b| {
        value(b, "frame_coverage", "max")
            .total_cmp(&value(a, "frame_coverage", "max"))
            .then_with(|| value(a, "distance", "min").total_cmp(&value(b, "distance", "min")))
    });
    let visible = rows.len();
    if let Some(limit) = params.get("limit").and_then(Value::as_u64) {
        rows.truncate(limit as usize);
    }
    visible
}

// ---------------------------------------------------------------------------
// camera.fit
// ---------------------------------------------------------------------------

/// What camera.fit's fill measures: the group's share of the frame width, of its height, or
/// the larger of the two.
#[derive(Clone, Copy, PartialEq, Debug)]
enum FillAxis {
    Width,
    Height,
    Max,
}

impl FillAxis {
    fn parse(params: &Value) -> Result<Self, CommandError> {
        match params.get("fill_axis").and_then(Value::as_str) {
            None | Some("max") => Ok(Self::Max),
            Some("width") => Ok(Self::Width),
            Some("height") => Ok(Self::Height),
            Some(other) => Err(validation(format!(
                "fill_axis must be width, height or max (got '{other}')"
            ))),
        }
    }

    fn extent(self, [u0, v0, u1, v1]: [f64; 4]) -> f64 {
        match self {
            Self::Width => u1 - u0,
            Self::Height => v1 - v0,
            Self::Max => (u1 - u0).max(v1 - v0),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Width => "width",
            Self::Height => "height",
            Self::Max => "max",
        }
    }
}

/// What camera.fit's fill applies to over several frames: the union of the frames, or every
/// frame on its own (min_frame: the smallest frame reaches fill while the union stays in frame).
#[derive(Clone, Copy, PartialEq, Debug)]
enum FillMode {
    Union,
    MinFrame,
}

impl FillMode {
    fn parse(params: &Value) -> Result<Self, CommandError> {
        match params.get("fill_mode").and_then(Value::as_str) {
            None | Some("union") => Ok(Self::Union),
            Some("min_frame") => Ok(Self::MinFrame),
            Some(other) => Err(validation(format!(
                "fill_mode must be union or min_frame (got '{other}')"
            ))),
        }
    }

    /// The extent the fit drives to `fill`: the union's along `axis`, or (min_frame) the
    /// smallest frame's, raised so that reaching fill never pushes the union past the frame
    /// (its larger side above 1). None when a frame has nothing in front of the camera.
    fn extent(
        self,
        axis: FillAxis,
        fill: f64,
        union: &Projection,
        per_frame: &[Projection],
    ) -> Option<f64> {
        let outer = union.bounds?;
        match self {
            Self::Union => Some(axis.extent(outer)),
            Self::MinFrame => {
                Some(least_extent(axis, per_frame)?.max(FillAxis::Max.extent(outer) * fill))
            }
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Union => "union",
            Self::MinFrame => "min_frame",
        }
    }
}

/// The smallest frame's extent along `axis`; None when a frame has nothing in front of the camera.
fn least_extent(axis: FillAxis, per_frame: &[Projection]) -> Option<f64> {
    per_frame
        .iter()
        .map(|p| p.bounds.map(|b| axis.extent(b)))
        .try_fold(f64::INFINITY, |least, e| Some(least.min(e?)))
}

/// The largest zoom about the principal point that keeps `bounds` inside the frame.
fn in_frame_zoom(cam: &Camera, [u0, v0, u1, v1]: [f64; 4]) -> f64 {
    let (cu, cv) = cam.to_frame(0.0, 0.0);
    let limit = |lo: f64, hi: f64, c: f64| {
        let low = if lo < c - EPS {
            c / (c - lo)
        } else {
            f64::INFINITY
        };
        let high = if hi > c + EPS {
            (1.0 - c) / (hi - c)
        } else {
            f64::INFINITY
        };
        low.min(high)
    };
    limit(u0, u1, cu).min(limit(v0, v1, cv))
}

fn fit_state(cam: &Camera, p: &Projection, axis: FillAxis) -> Value {
    json!({
        "location": round_vec3(cam.location()),
        "lens": r5(cam.lens),
        "ortho_scale": r5(cam.ortho_scale),
        "fill": p.bounds.map(|b| r5(axis.extent(b))),
        "bounds": p.bounds.map(round_vec3),
        "cropped": p.cropped(),
        "near_clipped": p.near_clipped,
    })
}

/// One object's projection: evaluated vertices when gathered (exact) and `exact`, otherwise
/// its world bounding-box corners.
fn object_projection(cam: &Camera, obj: &Obj, exact: bool) -> Projection {
    if exact {
        return project_object(cam, obj).proj;
    }
    let corners = obj.corners();
    let edges = if corners.len() == 8 {
        box_edges()
    } else {
        Vec::new()
    };
    project_points(cam, &corners, &edges)
}

/// The group's projection at every frame, through that frame's camera moved by `offset` and
/// zoomed by `k`, and the union over the frames.
fn fit_measure(frames: &[Frame], offset: V3, k: f64, exact: bool) -> (Projection, Vec<Projection>) {
    let mut per_frame = Vec::new();
    let mut first = None;
    for f in frames {
        let Some(cam) = &f.camera else { continue };
        let cam = cam.moved_to(add(cam.location(), offset)).zoomed(k);
        let parts: Vec<Projection> = f
            .objects
            .iter()
            .map(|o| object_projection(&cam, o, exact))
            .collect();
        per_frame.push(Projection::union(&cam, &parts));
        first.get_or_insert(cam);
    }
    let union = match &first {
        Some(cam) => Projection::union(cam, &per_frame),
        None => Projection::behind_camera(),
    };
    (union, per_frame)
}

pub fn handle_fit(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    match (params.get("points"), params.get("reference")) {
        (Some(_), Some(_)) => {
            return Err(validation("pass either points or reference, not both"));
        }
        (Some(_), None) => return handle_fit_points(ctx, params),
        (None, Some(_)) => return handle_fit_reference(ctx, params),
        (None, None) => {}
    }
    for key in ["solve", "render"] {
        if params.get(key).is_some() {
            return Err(validation(format!(
                "{key} applies to a points or reference solve; pass points or reference"
            )));
        }
    }
    let mut objects = str_list(params, "objects").unwrap_or_default();
    if objects.is_empty() {
        return Err(validation(
            "camera.fit needs at least one name in 'objects'",
        ));
    }
    if bool_param(params, "include_children") {
        objects = expand_members(&Hierarchy::gather(ctx.engine)?, &objects);
    }
    let fill = params.get("fill").and_then(Value::as_f64).unwrap_or(0.8);
    let axis = FillAxis::parse(params)?;
    let fill_mode = FillMode::parse(params)?;
    // None: distance for a perspective camera, lens for an orthographic one (decided below).
    let mode = match params.get("mode").and_then(Value::as_str) {
        None => None,
        Some("distance") => Some(false),
        Some("lens") => Some(true),
        Some(other) => {
            return Err(validation(format!(
                "mode must be distance or lens (got '{other}')"
            )));
        }
    };
    let center = params
        .get("center")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let apply = bool_param(params, "apply");
    let mut payload = camera_payload(params);
    payload.insert("objects".into(), json!(objects));
    let frames = frames_param(ctx.engine, params)?;
    // One camera for every frame: 'camera', or the one Blender renders the frames with.
    let list = frames.clone().unwrap_or_else(|| current_frame(ctx.engine));
    if let Some(groups) = marker_cameras(ctx.engine, params, &list) {
        if groups.len() > 1 {
            let used: Vec<String> = groups
                .iter()
                .map(|(c, fs)| format!("{c} at frames {}-{}", fs[0], fs[fs.len() - 1]))
                .collect();
            return Err(validation(format!(
                "Timeline markers switch cameras over these frames ({}); camera.fit frames one camera",
                used.join(", ")
            ))
            .with_hint("Pass 'camera', or fit each shot's frames separately (scene.inspect lists the objects)."));
        }
        payload.insert("camera".into(), json!(groups[0].0));
    }
    if let Some(f) = &frames {
        payload.insert("frames".into(), json!(f));
    }
    let g = gather(ctx.engine, Value::Object(payload.clone()))?;
    let camera = g.camera.clone().unwrap_or_default();
    let mut cam = None;
    for frame in &g.frames {
        let c = frame_camera(frame, &camera)?;
        cam.get_or_insert_with(|| c.clone());
    }
    let cam = cam.ok_or_else(|| validation("no frames to evaluate"))?;
    // An orthographic camera cannot frame by distance, so an omitted mode means lens there.
    let lens_mode = mode.unwrap_or(!cam.perspective());
    let exact = bool_param(params, "exact")
        && g.frames
            .iter()
            .any(|f| f.objects.iter().any(|o| o.exact.is_some()));
    let (before, _before_frames) = fit_measure(&g.frames, [0.0; 3], 1.0, exact);

    let (fitted, converged, after, per_frame) = if lens_mode {
        // A zoom scales every frame's extent about the principal point, so one factor fits
        // the union exactly (exact silhouettes too: they are measured as view ratios); min_frame
        // zooms until the smallest frame reaches fill, at most until the union meets an edge.
        // An orthographic zoom keeps the camera where it is, so centring shifts it sideways
        // first (direction unchanged: an isometric angle stays), in scene units equal
        // to the union's frame midpoint distance from the axes.
        let centre_ortho = center && !cam.perspective();
        let shift = if centre_ortho {
            let Some(bounds) = before
                .bounds
                .filter(|_| !before.near_clipped && !before.behind)
            else {
                return Err(CommandError::new(
                    ErrorCode::InvalidState,
                    "The objects are not entirely in front of the camera, so a lens change cannot frame them",
                )
                .with_hint("Aim the camera at the objects first, or use mode \"distance\" on a perspective camera."));
            };
            let [x0, x1, y0, y1] = cam.plane;
            let (cu, cv) = cam.to_frame(0.0, 0.0);
            let dx = ((bounds[0] + bounds[2]) * 0.5 - cu) * (x1 - x0);
            let dy = ((bounds[1] + bounds[3]) * 0.5 - cv) * (y1 - y0);
            let right = normalize(column(&cam.matrix, 0));
            let up = normalize(column(&cam.matrix, 1));
            add(scale(right, dx), scale(up, dy))
        } else {
            [0.0; 3]
        };
        // Exact extents come from the shim in camera space, so they are re-measured from the
        // shifted camera rather than translated after the fact.
        let remeasure = |offset: V3| -> Result<Vec<Frame>, CommandError> {
            if !exact {
                return Ok(Vec::new());
            }
            let mut p = payload.clone();
            p.insert("camera".into(), json!(camera));
            p.insert("camera_offset".into(), json!(offset));
            Ok(gather(ctx.engine, Value::Object(p))?.frames)
        };
        let shifted_cam = cam.moved_to(add(cam.location(), shift));
        let (aligned, aligned_frames) = if exact {
            fit_measure(&remeasure(shift)?, [0.0; 3], 1.0, true)
        } else {
            fit_measure(&g.frames, shift, 1.0, false)
        };
        let current = match fill_mode {
            FillMode::Union => aligned.bounds.map(|b| axis.extent(b)),
            FillMode::MinFrame => least_extent(axis, &aligned_frames)
                .zip(aligned.bounds)
                .map(|(least, b)| least.max(fill / in_frame_zoom(&shifted_cam, b))),
        }
        .filter(|e| *e > EPS && !aligned.near_clipped && !aligned.behind);
        let Some(current) = current else {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                "The objects are not entirely in front of the camera, so a lens change cannot frame them",
            )
            .with_hint("Use mode \"distance\" (moves the camera along its view axis) or aim the camera at the objects first."));
        };
        let k = fill / current;
        let (after, per_frame) = if exact {
            fit_measure(&remeasure(shift)?, [0.0; 3], k, true)
        } else {
            fit_measure(&g.frames, shift, k, false)
        };
        (shifted_cam.zoomed(k), true, after, per_frame)
    } else {
        if !cam.perspective() {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!("Camera '{camera}' is orthographic; distance does not change its framing"),
            )
            .with_hint("Use mode \"lens\", which sets ortho_scale for orthographic cameras."));
        }
        let corners: Vec<V3> = g
            .frames
            .iter()
            .flat_map(|f| f.objects.iter().flat_map(Obj::corners))
            .collect();
        let origin = cam.location();
        let start = fit_start(&cam, &corners, fill, center);
        let extent = |(union, frames): (Projection, Vec<Projection>)| {
            let e = fill_mode.extent(axis, fill, &union, &frames);
            (union, e)
        };
        let (mut loc, mut converged) =
            fit_distance(&cam, start, &corners, fill, center, 200, 1e-7, |l| {
                Ok(extent(fit_measure(&g.frames, sub(l, origin), 1.0, false)))
            })?;
        if exact {
            // Silhouette extents change with the camera position: refine from the bounds
            // solution, re-measuring the vertices from each candidate position.
            let regather = |l: V3| {
                let mut p = payload.clone();
                p.insert("camera".into(), json!(camera));
                p.insert("camera_offset".into(), json!(sub(l, origin)));
                gather(ctx.engine, Value::Object(p))
            };
            (loc, converged) = fit_distance(&cam, loc, &corners, fill, center, 12, 1e-5, |l| {
                Ok(extent(fit_measure(
                    &regather(l)?.frames,
                    [0.0; 3],
                    1.0,
                    true,
                )))
            })?;
            let (after, per_frame) = fit_measure(&regather(loc)?.frames, [0.0; 3], 1.0, true);
            (cam.moved_to(loc), converged, after, per_frame)
        } else {
            let (after, per_frame) = fit_measure(&g.frames, sub(loc, origin), 1.0, false);
            (cam.moved_to(loc), converged, after, per_frame)
        }
    };

    // min_frame: the frame with the smallest fill after the fit, and whether it falls short.
    let binding = (fill_mode == FillMode::MinFrame && g.frames.len() > 1)
        .then(|| {
            g.frames
                .iter()
                .zip(&per_frame)
                .filter_map(|(f, p)| p.bounds.map(|b| (f.frame, axis.extent(b))))
                .min_by(|a, b| a.1.total_cmp(&b.1))
        })
        .flatten();
    let short_of_fill = binding.is_some_and(|(_, least)| least < fill - 1e-4);

    // Animation re-evaluates fitted channels on the next frame change, replacing the fit.
    let key = rna_key(&camera);
    let fitted_props: Vec<&str> = match (lens_mode, cam.perspective()) {
        (false, _) => vec!["location"],
        (true, true) => vec!["lens"],
        // An orthographic lens fit that centres writes the location too.
        (true, false) if center => vec!["ortho_scale", "location"],
        (true, false) => vec!["ortho_scale"],
    };
    let data_props: Vec<String> = fitted_props.iter().map(|p| format!("data.{p}")).collect();
    let mut paths: Vec<&str> = fitted_props.clone();
    paths.extend(data_props.iter().map(String::as_str));
    let mut animated = animated_channels(ctx.engine, &key, &paths);
    if lens_mode {
        animated.extend(animated_channels(
            ctx.engine,
            &format!("{key}.data"),
            &fitted_props,
        ));
    }
    if apply {
        let mirror = &mut ctx.state.mirror;
        let channel = lens_mode.then_some(if cam.perspective() {
            "lens"
        } else {
            "ortho_scale"
        });
        let journal = if mirror.active()
            && !crate::handlers::script::rna_active()
            && blender_sys::rna::begin().is_ok()
        {
            let result = mirror.camera(ctx.engine, &camera, channel);
            blender_sys::rna::end();
            result
        } else {
            None
        };
        if journal.is_none() {
            mirror.invalidate()
        }

        if lens_mode {
            if !cam.perspective() && center {
                ctx.engine
                    .rna_set_f32_array(
                        &format!("{key}.matrix_world"),
                        &matrix_to_rna(fitted.matrix),
                    )
                    .map_err(shim_err)?;
            }
            let (prop, value) = if cam.perspective() {
                ("lens", fitted.lens)
            } else {
                ("ortho_scale", fitted.ortho_scale)
            };
            ctx.engine
                .rna_set_f64(&format!("{key}.data.{prop}"), value)
                .map_err(shim_err)?;
        } else {
            ctx.engine
                .rna_set_f32_array(
                    &format!("{key}.matrix_world"),
                    &matrix_to_rna(fitted.matrix),
                )
                .map_err(shim_err)?;
        }
        ctx.engine.depsgraph_update().map_err(shim_err)?;
        if let Some(ids) = journal {
            ctx.state.mirror.finish(ctx.engine, &ids)
        }
    }
    let mut out = json!({
        "camera": camera,
        "mode": if lens_mode { "lens" } else { "distance" },
        "frame": g.frames[0].frame,
        "frame_count": g.frames.len(),
        "source": if exact { "mesh" } else { "bounds" },
        "fill_target": r5(fill),
        "fill_axis": axis.name(),
        "fill_mode": fill_mode.name(),
        "applied": apply,
        "converged": converged && !short_of_fill,
        "before": fit_state(&cam, &before, axis),
        "after": fit_state(&fitted, &after, axis),
    });
    let mut warnings = Vec::new();
    if !animated.is_empty() {
        let names = fitted_props.join(" and ");
        let verb = if fitted_props.len() > 1 { "are" } else { "is" };
        warnings.push(format!(
            "Camera '{camera}' {names} {verb} animated ({}): the next frame change re-evaluates it and loses the fit. Key the fitted value at the frames you need, or remove the animation.",
            animated.join(", ")
        ));
    }
    if let Some((frame, least)) = binding.filter(|_| short_of_fill) {
        warnings.push(format!(
            "fill_mode min_frame: frame {frame} reaches only {} of fill {}; more would push the group out of the frame.",
            r5(least),
            r5(fill)
        ));
    }
    if !warnings.is_empty() {
        out["warnings"] = json!(warnings);
    }
    if let Some((frame, _)) = binding {
        out["binding_frame"] = json!(frame);
    }
    if g.frames.len() > 1 {
        out["per_frame"] = g
            .frames
            .iter()
            .zip(&per_frame)
            .map(|(f, p)| {
                json!({
                    "frame": f.frame,
                    "fill": p.bounds.map(|b| r5(axis.extent(b))),
                    "visible_fraction": r5(p.visible_fraction()),
                    "cropped": p.cropped(),
                })
            })
            .collect();
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// camera.fit points: the camera from 2D-3D correspondences
// ---------------------------------------------------------------------------

/// Parameters that frame objects, which a correspondence solve does not take.
const FRAMING_PARAMS: [&str; 11] = [
    "objects",
    "include_children",
    "fill",
    "fill_axis",
    "fill_mode",
    "mode",
    "center",
    "exact",
    "frame_start",
    "frame_end",
    "frame_step",
];

/// A correspondence as given: a world point or an object's origin or mesh vertex, and a pixel.
enum PointRef {
    World(V3),
    Object(String, Option<usize>),
}

fn parse_points(params: &Value) -> Result<Vec<(PointRef, [f64; 2])>, CommandError> {
    let list = params
        .get("points")
        .and_then(Value::as_array)
        .ok_or_else(|| validation("points must be a list of {world | object, vertex, pixel}"))?;
    list.iter()
        .enumerate()
        .map(|(i, p)| {
            let pixel = p
                .get("pixel")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .and_then(|a| Some([a[0].as_f64()?, a[1].as_f64()?]))
                .ok_or_else(|| validation(format!("points[{i}].pixel must be [x, y] in pixels")))?;
            let point =
                match (p.get("world"), p.get("object").and_then(Value::as_str)) {
                    (Some(w), None) => PointRef::World(as_vec3(w).ok_or_else(|| {
                        validation(format!("points[{i}].world must be [x, y, z]"))
                    })?),
                    (None, Some(object)) => {
                        let vertex = match p.get("vertex") {
                            None => None,
                            Some(v) => Some(v.as_u64().ok_or_else(|| {
                                validation(format!("points[{i}].vertex must be a vertex index"))
                            })? as usize),
                        };
                        PointRef::Object(object.to_string(), vertex)
                    }
                    _ => {
                        return Err(validation(format!(
                            "points[{i}] needs either world or object (with an optional vertex)"
                        )));
                    }
                };
            Ok((point, pixel))
        })
        .collect()
}

/// camera.fit with points: the least-squares camera (pose, pose and lens, or lens) for 2D-3D
/// correspondences, starting from the current camera.
fn handle_fit_points(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let solve = solve_param(params, "points")?;
    let points = parse_points(params)?;
    let apply = bool_param(params, "apply");
    let mut names: Vec<String> = Vec::new();
    for (p, _) in &points {
        if let PointRef::Object(name, _) = p
            && !names.contains(name)
        {
            names.push(name.clone());
        }
    }
    let (g, camera) = gather_solve_camera(ctx.engine, params, &names)?;
    let frame = &g.frames[0];
    let cam = frame_camera(frame, &camera)?;
    let mut pairs = Vec::with_capacity(points.len());
    for (i, (point, pixel)) in points.iter().enumerate() {
        let world = match point {
            PointRef::World(w) => *w,
            PointRef::Object(name, vertex) => {
                let obj = frame
                    .objects
                    .iter()
                    .find(|o| &o.name == name)
                    .ok_or_else(|| {
                        CommandError::new(ErrorCode::NotFound, format!("Object '{name}' not found"))
                    })?;
                match vertex {
                    None => translation(&obj.matrix),
                    Some(v) => {
                        let path = format!("{}.data.vertices[{v}].co", rna_key(name));
                        let co = super::scene::rna_opt(ctx.engine, &path)
                            .as_ref()
                            .and_then(as_vec3)
                            .ok_or_else(|| {
                                validation(format!("points[{i}]: '{name}' has no mesh vertex {v}"))
                            })?;
                        transform_point(&obj.matrix, co)
                    }
                }
            }
        };
        pairs.push(pose::Pair {
            world,
            pixel: *pixel,
        });
    }
    let image = render_image(&g);
    let before = pose::residuals_px(cam, image, &pairs);
    let solution = pose::solve(cam, image, &pairs, solve).map_err(|pose::Refusal(reason)| {
        CommandError::new(
            ErrorCode::InvalidState,
            format!("camera.fit points: {reason}"),
        )
        .with_hint("Check each pixel against its point (camera.project reports where points land now), or change the points.")
    })?;
    let mut out = solved_camera(ctx, &camera, cam, frame.frame, &solution, solve, apply)?;
    out["points"] = json!(pairs.len());
    out["rms_px_before"] = json!(before.as_deref().map(|r| r5(pose::rms(r))));
    out["residual_px"] = json!(
        solution
            .residual_px
            .iter()
            .map(|r| r5(*r))
            .collect::<Vec<_>>()
    );
    Ok(out)
}

/// The matching patch, in pyramid-level pixels: each level searches half a patch around the
/// shift the coarser level's pose predicts.
const REFERENCE_PATCH: u32 = 32;
/// The coarsest pyramid level keeps at least this many pixels on its long side (4 patches).
const REFERENCE_LEVEL_MIN: u32 = 128;
/// Cells along a level's long side: one per patch, at most 16 (256 on a square render).
const REFERENCE_CELLS_MAX: u32 = 16;

/// camera.fit with reference: block-match a render of the current camera against a reference
/// image, ray-cast the matched cells from the camera's near clip plane for their world points,
/// and solve the camera that shows those points where the reference does; coarse to fine over
/// an image pyramid, each level matched where the coarser level's pose predicts.
fn handle_fit_reference(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let solve = solve_param(params, "reference")?;
    let apply = bool_param(params, "apply");
    let load = |key: &str| {
        let path = params.get(key).and_then(Value::as_str).ok_or_else(|| {
            validation(format!(
                "camera.fit reference needs '{key}', the path of an image"
            ))
        })?;
        ba_imaging::align::read_reference(std::path::Path::new(path)).map_err(|e| {
            CommandError::new(ErrorCode::NotFound, format!("{key} '{path}': {e}"))
                .with_hint("Pass the path of a PNG or JPEG image.")
        })
    };
    let reference = load("reference")?;
    let render = load("render")?;
    let (g, camera) = gather_solve_camera(ctx.engine, params, &[])?;
    let frame = &g.frames[0];
    let cam = frame_camera(frame, &camera)?;
    let image = render_image(&g);
    // The render is the camera's frame: the scene's render size, or that size scaled.
    let (rw, rh) = (f64::from(render.width()), f64::from(render.height()));
    let factor = image.width / rw;
    if (rh * factor - image.height).abs() > factor.max(1.0) {
        return Err(validation(format!(
            "render is {}x{}, but camera '{camera}' renders {}x{}: pass a render of this camera",
            render.width(),
            render.height(),
            g.width,
            g.height
        )));
    }
    let (fitted, fit) =
        ba_imaging::align::fit_reference(&reference, render.width(), render.height());
    let (render_l, reference_l) = (Luma::from_rgb8(&render), Luma::from_rgb8(&fitted));
    let refuse = |reason: String| {
        CommandError::new(
            ErrorCode::InvalidState,
            format!("camera.fit reference: {reason}"),
        )
        .with_hint("Pass a render of the current camera and a reference of the same scene, or solve from points.")
    };
    // Pyramid levels, coarsest first: the images box-filtered by 2^k while the long side keeps
    // at least REFERENCE_LEVEL_MIN pixels.
    let long = render.width().max(render.height());
    let mut factors = vec![1u32];
    while long / (factors[factors.len() - 1] * 2) >= REFERENCE_LEVEL_MIN {
        factors.push(factors[factors.len() - 1] * 2);
    }
    factors.reverse();
    let depth_range = cam.clip_end - cam.clip_start;
    // World points of render pixels (in the scene's image): the rays cover the depths the
    // render draws, from the near clip plane (the direction has unit depth, so the ray
    // parameter is depth) to the far one.
    let cast = |pixels: &[[f64; 2]]| -> Result<Vec<Option<V3>>, CommandError> {
        let rays: Vec<[f64; 6]> = pixels
            .iter()
            .map(|p| {
                let (o, d) = pose::ray_px(cam, image, *p);
                let o = add(o, scale(d, cam.clip_start));
                [o[0], o[1], o[2], d[0], d[1], d[2]]
            })
            .collect();
        let raw = ctx
            .engine
            .inspect_op_json("spatial_raycast", &json!({"rays": rays}).to_string())
            .map_err(gather_err)?;
        let hits = parse_shim(&raw, "spatial_raycast")?;
        Ok(hits["hits"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|h| {
                let near = h.get("distance").and_then(Value::as_f64)? <= depth_range;
                near.then(|| h.get("position").and_then(as_vec3)).flatten()
            })
            .collect())
    };
    let quarter = f64::from(REFERENCE_PATCH) / 4.0;
    let offsets = [
        [0.0, 0.0],
        [-quarter, 0.0],
        [quarter, 0.0],
        [0.0, -quarter],
        [0.0, quarter],
    ];
    let mut estimate = cam.clone();
    let mut levels = Vec::new();
    let mut last = None;
    let mut index = 0;
    while index < factors.len() {
        let f = factors[index];
        let finest = index + 1 == factors.len();
        let (r, b) = (render_l.box_down(f), reference_l.box_down(f));
        let level_long = r.width.max(r.height);
        let cells_long = (level_long / REFERENCE_PATCH).clamp(1, REFERENCE_CELLS_MAX);
        let cols = ((cells_long * r.width) as f64 / level_long as f64)
            .round()
            .max(1.0) as u32;
        let rows = ((cells_long * r.height) as f64 / level_long as f64)
            .round()
            .max(1.0) as u32;
        // Level pixels to the scene image's pixels.
        let to_image = f64::from(f) * factor;
        let candidates_of = |center: [f64; 2]| -> Vec<[f64; 2]> {
            offsets
                .iter()
                .map(|o| [(center[0] + o[0]) * to_image, (center[1] + o[1]) * to_image])
                .collect()
        };
        // The cells where match_cells puts them, their points, and each cell's expected shift:
        // at the coarsest level the images' gross shift, at a finer one where the pose solved
        // at a coarser level puts the cell's point.
        let centers = grid_centers(r.width, r.height, cols, rows, REFERENCE_PATCH);
        let pixels: Vec<[f64; 2]> = centers.iter().flat_map(|c| candidates_of(*c)).collect();
        let points = cast(&pixels)?;
        let fallback;
        let predicted: Vec<Option<[f64; 2]>> = if index == 0 {
            let gross = ba_imaging::align::coarse_shift(&r, &b);
            fallback = [gross[0].round(), gross[1].round()];
            vec![None; centers.len()]
        } else {
            let predicted: Vec<Option<[f64; 2]>> = centers
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let p = points[i * offsets.len()]?;
                    let q = pose::project_px(&estimate, image, p)?;
                    Some([q[0] / to_image - c[0], q[1] / to_image - c[1]])
                })
                .collect();
            // A cell without a point (sky) is expected to move as the median cell does.
            let median = |k: usize| {
                let mut v: Vec<f64> = predicted.iter().flatten().map(|s| s[k]).collect();
                v.sort_by(f64::total_cmp);
                v.get(v.len() / 2).copied().unwrap_or(0.0)
            };
            fallback = [median(0), median(1)];
            predicted
        };
        let priors: Vec<ba_imaging::align::CellPrior> = centers
            .iter()
            .zip(&predicted)
            .enumerate()
            .map(|(i, (c, s))| ba_imaging::align::CellPrior {
                cell: [i as u32 % cols, i as u32 / cols],
                center: *c,
                shift: s.unwrap_or(fallback),
            })
            .collect();
        let matches = ba_imaging::align::match_cells(&r, &b, &priors, REFERENCE_PATCH);
        // A cell stands for the candidates with a surface behind them, its centre first; one
        // without a centre point, or without correlation (a weight of zero), carries nothing.
        let correlated = matches.iter().filter(|m| m.response > 0.0).count();
        let mut cells = Vec::new();
        let mut shifts = Vec::new();
        for (i, m) in matches.iter().enumerate() {
            let pts = &points[i * offsets.len()..(i + 1) * offsets.len()];
            if m.response <= 0.0 || pts[0].is_none() {
                continue;
            }
            let candidates: Vec<pose::Pair> = pts
                .iter()
                .zip(&offsets)
                .filter_map(|(p, o)| {
                    Some(pose::Pair {
                        world: (*p)?,
                        pixel: [
                            (m.center[0] + o[0] + m.shift[0]) * to_image,
                            (m.center[1] + o[1] + m.shift[1]) * to_image,
                        ],
                    })
                })
                .collect();
            cells.push(pose::Cell {
                candidates,
                weight: m.response,
            });
            shifts.push(m.shift[0].hypot(m.shift[1]) * to_image);
        }
        // The lens trades off against the distance; the few cells of a coarse level do not
        // determine both, so the coarse levels solve the pose and the finest one the lens too.
        let level_solve = if finest || solve != pose::Solve::PoseLens {
            solve
        } else {
            pose::Solve::Pose
        };
        let solved = if cells.is_empty() {
            Err(pose::Refusal(if correlated == 0 {
                format!(
                    "no cell of the {cols}x{rows} grid correlates with the reference (it has no texture to match)"
                )
            } else {
                "no matched cell has a surface behind it in the scene".to_string()
            }))
        } else {
            pose::solve_cells(&estimate, image, &cells, level_solve)
        };
        // A level's pose replaces the estimate only when it explains the level's matches better
        // than the estimate does: a lower median residual over the cells' chosen points. Else
        // the level keeps the camera it started from (at the optimum, or when the views differ
        // too much to match), and its rms_px says which.
        let solved = solved.and_then(|(solution, chosen, outlier)| {
            let median = |cam: &Camera| {
                let mut r: Vec<f64> = cells
                    .iter()
                    .zip(&chosen)
                    .map(|(c, &k)| {
                        let p = c.candidates[k];
                        pose::project_px(cam, image, p.world).map_or(f64::INFINITY, |q| {
                            (q[0] - p.pixel[0]).hypot(q[1] - p.pixel[1])
                        })
                    })
                    .collect();
                r.sort_by(f64::total_cmp);
                r[r.len() / 2]
            };
            let (before, after) = (median(&estimate), median(&solution.camera));
            if after < before {
                return Ok((solution, chosen, outlier));
            }
            let pairs: Vec<pose::Pair> = cells
                .iter()
                .zip(&chosen)
                .map(|(c, &k)| c.candidates[k])
                .collect();
            let (kept, outlier) = pose::evaluate(&estimate, image, &pairs, solution.converged)
                .ok_or_else(|| {
                    pose::Refusal("a matched point is behind the current camera".to_string())
                })?;
            Ok((kept, chosen, outlier))
        });
        match solved {
            Ok((solution, _, outlier)) => {
                let used: Vec<usize> = (0..cells.len()).filter(|&i| !outlier[i]).collect();
                levels.push(json!({
                    "scale": f,
                    "cells": matches.len(),
                    "used": used.len(),
                    "rms_px": r5(pose::rms(&used.iter().map(|&i| solution.residual_px[i]).collect::<Vec<_>>())),
                }));
                estimate = solution.camera.clone();
                // The level's inliers lie within its outlier limit of where its pose puts them,
                // so its pose predicts the finer levels' cells to that limit (in full-resolution
                // pixels, times its factor). The next level is the finest whose matcher reaches
                // that far (MATCH_REACH of a patch at its scale), so a start
                // near the reference skips the levels between.
                let off =
                    pose::outlier_limit(pose::robust_sigma(&solution.residual_px), cells.len())
                        * f64::from(f);
                index = (index + 1..factors.len())
                    .rev()
                    .find(|&k| {
                        off <= f64::from(factors[k] * REFERENCE_PATCH)
                            * ba_imaging::align::MATCH_REACH
                    })
                    .unwrap_or(index + 1);
                if finest {
                    last = Some((
                        solution,
                        used,
                        shifts,
                        matches.len(),
                        correlated,
                        cells.len(),
                    ));
                }
            }
            // A coarse level that cannot solve leaves the estimate to the finer ones.
            Err(pose::Refusal(reason)) if finest => {
                return Err(refuse(format!(
                    "{reason} ({} cells matched with a surface behind them)",
                    cells.len()
                )));
            }
            Err(_) => index += 1,
        }
    }
    let (solution, used, shifts, cell_count, correlated, surface) =
        last.expect("the finest level solved or refused");
    let mut out = solved_camera(ctx, &camera, cam, frame.frame, &solution, solve, apply)?;
    let rms_of = |v: Vec<f64>| r5(pose::rms(&v));
    out["rms_px_before"] = json!(rms_of(used.iter().map(|&i| shifts[i]).collect()));
    out["rms_px"] = json!(rms_of(
        used.iter().map(|&i| solution.residual_px[i]).collect()
    ));
    out["matches"] = json!({
        "cells": cell_count,
        "correlated": correlated,
        "surface": surface,
        "used": used.len(),
        "rejected": surface - used.len(),
    });
    out["levels"] = json!(levels);
    if fit.aspect_differs {
        out["reference_crop"] = json!(fit.crop);
    }
    Ok(out)
}

/// The centres of a cols x rows grid's patches as ba_imaging::align puts them: the cell centre,
/// moved inward so a patch x patch patch stays inside the image.
fn grid_centers(width: u32, height: u32, cols: u32, rows: u32, patch: u32) -> Vec<[f64; 2]> {
    let place = |c: f64, extent: u32| {
        let p = f64::from(patch.min(extent));
        let o = (c - p / 2.0)
            .round()
            .clamp(0.0, (f64::from(extent) - p).max(0.0));
        o + p / 2.0
    };
    (0..rows)
        .flat_map(|row| (0..cols).map(move |col| (col, row)))
        .map(|(col, row)| {
            let cx = f64::from(col * width / cols + (col + 1) * width / cols) / 2.0;
            let cy = f64::from(row * height / rows + (row + 1) * height / rows) / 2.0;
            [place(cx, width), place(cy, height)]
        })
        .collect()
}
fn solve_param(params: &Value, mode: &str) -> Result<pose::Solve, CommandError> {
    if let Some(key) = FRAMING_PARAMS.iter().find(|k| params.get(**k).is_some()) {
        return Err(validation(format!(
            "'{key}' frames objects; a {mode} solve takes {mode}, solve, camera, frame and apply"
        )));
    }
    match params.get("solve").and_then(Value::as_str) {
        None => Ok(pose::Solve::Pose),
        Some(name) => pose::Solve::parse(name).ok_or_else(|| {
            validation(format!(
                "solve must be pose, pose_lens or lens (got '{name}')"
            ))
        }),
    }
}

/// The camera (perspective) and `objects` at the one frame a solve works at.
fn gather_solve_camera(
    engine: &BlenderEngine,
    params: &Value,
    objects: &[String],
) -> Result<(Gathered, String), CommandError> {
    let mut payload = camera_payload(params);
    payload.insert("objects".into(), json!(objects));
    if let Some(frames) = frames_param(engine, params)? {
        payload.insert("frames".into(), json!(frames));
    }
    let g = gather(engine, Value::Object(payload))?;
    let camera = g.camera.clone().unwrap_or_default();
    let frame = g
        .frames
        .first()
        .ok_or_else(|| validation("no frame to evaluate"))?;
    if !frame_camera(frame, &camera)?.perspective() {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!("Camera '{camera}' is orthographic; a pose solve fits perspective cameras"),
        )
        .with_hint("Use a perspective camera, or frame with objects and mode \"lens\"."));
    }
    Ok((g, camera))
}

fn render_image(g: &Gathered) -> pose::Image {
    pose::Image {
        width: g.width as f64,
        height: g.height as f64,
    }
}

/// The solved camera as camera.fit reports it (the camera object's own properties as setting
/// matrix_world writes them, and data.lens), written to the camera with apply.
fn solved_camera(
    ctx: &mut CommandContext<'_>,
    camera: &str,
    cam: &Camera,
    frame: i64,
    solution: &pose::Solution,
    solve: pose::Solve,
    apply: bool,
) -> Result<Value, CommandError> {
    let key = rna_key(camera);
    let read = |prop: &str| super::scene::rna_opt(ctx.engine, &format!("{key}.{prop}"));
    let basis = read("matrix_basis")
        .as_ref()
        .and_then(super::scene::matrix_from_flat)
        .unwrap_or_else(identity4);
    let mode = read("rotation_mode")
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| "XYZ".into());
    let deltas = pose::Deltas {
        location: read("delta_location")
            .as_ref()
            .and_then(as_vec3)
            .unwrap_or([0.0; 3]),
        rotation_euler: read("delta_rotation_euler")
            .as_ref()
            .and_then(as_vec3)
            .unwrap_or([0.0; 3]),
        rotation_quaternion: read("delta_rotation_quaternion")
            .and_then(|v| {
                let a: Vec<f64> = v.as_array()?.iter().filter_map(Value::as_f64).collect();
                (a.len() == 4).then(|| [a[0], a[1], a[2], a[3]])
            })
            .unwrap_or([1.0, 0.0, 0.0, 0.0]),
    };
    let local = pose::local_transform(&basis, &cam.matrix, &solution.camera.matrix, &mode, &deltas)
        .ok_or_else(|| {
            CommandError::new(
                ErrorCode::InvalidState,
                format!("Camera '{camera}' has a singular world matrix (zero scale)"),
            )
        })?;
    let solves_lens = solve != pose::Solve::Pose;
    let solves_pose = solve != pose::Solve::Lens;

    let mut warnings = Vec::new();
    let mut channels: Vec<&str> = Vec::new();
    if solves_pose {
        channels.extend(["location", local.rotation.0]);
    }
    let mut animated = animated_channels(ctx.engine, &key, &channels);
    if solves_lens {
        animated.extend(animated_channels(
            ctx.engine,
            &format!("{key}.data"),
            &["lens"],
        ));
    }
    if !animated.is_empty() {
        warnings.push(format!(
            "Camera '{camera}' is animated ({}): the next frame change re-evaluates it and loses the fit. Key the solved values at the frames you need, or remove the animation.",
            animated.join(", ")
        ));
    }
    if solves_pose
        && let Some(constraints) = read("constraints")
            .and_then(|v| v.as_array().cloned())
            .filter(|c| !c.is_empty())
    {
        let names: Vec<&str> = constraints.iter().filter_map(Value::as_str).collect();
        warnings.push(format!(
            "Camera '{camera}' has constraints ({}) that recompute its transform: the solved pose holds only without them.",
            names.join(", ")
        ));
    }
    if apply {
        if solves_pose {
            ctx.engine
                .rna_set_f32_array(
                    &format!("{key}.matrix_world"),
                    &matrix_to_rna(solution.camera.matrix),
                )
                .map_err(shim_err)?;
        }
        if solves_lens {
            ctx.engine
                .rna_set_f64(&format!("{key}.data.lens"), solution.camera.lens)
                .map_err(shim_err)?;
        }
        ctx.engine.depsgraph_update().map_err(shim_err)?;
    }
    let matrix: Vec<Value> = solution
        .camera
        .matrix
        .iter()
        .map(|row| round_vec3(row.iter().copied()))
        .collect();
    let mut out = json!({
        "camera": camera,
        "solve": solve.name(),
        "frame": frame,
        "applied": apply,
        "converged": solution.converged,
        "rms_px": r5(solution.rms_px),
        "location": round_vec3(local.location),
        "rotation_mode": mode,
        "lens": r5(solution.camera.lens),
        "matrix_world": matrix,
    });
    out[local.rotation.0] = json!(local.rotation.1.iter().map(|v| r5(*v)).collect::<Vec<_>>());
    if !warnings.is_empty() {
        out["warnings"] = json!(warnings);
    }
    Ok(out)
}
/// Channels of the datablock at `id_path` among `props` that animation sets on every frame
/// change: F-curves in its action slot (layered actions) and drivers, as "path[index] F-curve"
/// or "path[index] driver".
fn animated_channels(engine: &BlenderEngine, id_path: &str, props: &[&str]) -> Vec<String> {
    let get = |path: &str| shots::rna_value(engine, path);
    let mut out = Vec::new();
    let mut check = |curve: &str, kind: &str| -> bool {
        let Some(path) = get(&format!("{curve}.data_path")) else {
            return false;
        };
        if let Some(path) = path.as_str().filter(|p| props.contains(p)) {
            let index = get(&format!("{curve}.array_index")).and_then(|v| v.as_i64());
            out.push(format!("{path}[{}] {kind}", index.unwrap_or(0)));
        }
        true
    };
    let adt = format!("{id_path}.animation_data");
    let slot = get(&format!("{adt}.action_slot_handle"));
    for l in 0.. {
        let layer = format!("{adt}.action.layers[{l}]");
        if get(&format!("{layer}.name")).is_none() {
            break;
        }
        for s in 0.. {
            let strip = format!("{layer}.strips[{s}]");
            if get(&format!("{strip}.type")).is_none() {
                break;
            }
            for c in 0.. {
                let bag = format!("{strip}.channelbags[{c}]");
                let Some(handle) = get(&format!("{bag}.slot_handle")) else {
                    break;
                };
                if Some(&handle) == slot.as_ref() {
                    (0..)
                        .take_while(|f| check(&format!("{bag}.fcurves[{f}]"), "F-curve"))
                        .count();
                }
            }
        }
    }
    (0..)
        .take_while(|d| check(&format!("{adt}.drivers[{d}]"), "driver"))
        .count();
    out
}

/// Where the distance solve starts: on the view axis through the group centre, far enough to
/// see all of it (`center`), or at the camera.
fn fit_start(cam: &Camera, corners: &[V3], fill: f64, center: bool) -> V3 {
    if !center {
        return cam.location();
    }
    let (lo, hi) = aabb_of(corners);
    let radius = (length(sub(hi, lo)) * 0.5).max(1e-6);
    let [x0, x1, y0, y1] = cam.plane;
    let d0 = radius / (fill * 0.5 * (x1 - x0).min(y1 - y0)).max(EPS) + radius + cam.clip_start;
    sub(scale(add(lo, hi), 0.5), scale(cam.forward(), d0))
}

/// Move a perspective camera along its own axes (direction unchanged) from `start` until
/// `measure` (the group's projection with the camera at a location, and the extent to drive:
/// [`FillMode::extent`]) reaches `fill`, centred when `center`, within `tol`. Fixed-point
/// iteration on the depth of the centre of `corners` (the group's world bounds).
#[allow(clippy::too_many_arguments)]
fn fit_distance(
    cam: &Camera,
    start: V3,
    corners: &[V3],
    fill: f64,
    center: bool,
    iterations: usize,
    tol: f64,
    mut measure: impl FnMut(V3) -> Result<(Projection, Option<f64>), CommandError>,
) -> Result<(V3, bool), CommandError> {
    let (lo, hi) = aabb_of(corners);
    let c = scale(add(lo, hi), 0.5);
    let radius = (length(sub(hi, lo)) * 0.5).max(1e-6);
    let forward = cam.forward();
    let right = normalize(column(&cam.matrix, 0));
    let up = normalize(column(&cam.matrix, 1));
    let [x0, x1, y0, y1] = cam.plane;
    let (pw, ph) = (x1 - x0, y1 - y0);
    let mut loc = start;
    let min_depth = cam.clip_start + radius * 1e-3;
    for _ in 0..iterations {
        let (p, e) = measure(loc)?;
        let (Some([u0, v0, u1, v1]), Some(e)) = (p.bounds.filter(|_| !p.near_clipped), e) else {
            loc = sub(loc, scale(forward, radius));
            continue;
        };
        let (du, dv) = ((u0 + u1) * 0.5 - 0.5, (v0 + v1) * 0.5 - 0.5);
        if (e - fill).abs() < tol && (!center || (du.abs() < tol && dv.abs() < tol)) {
            return Ok((loc, true));
        }
        let depth = dot(sub(c, loc), forward).max(min_depth);
        if center {
            loc = add(
                loc,
                add(scale(right, du * pw * depth), scale(up, dv * ph * depth)),
            );
        }
        let target = (depth * e / fill).max(min_depth);
        loc = add(loc, scale(forward, depth - target));
    }
    Ok((loc, false))
}

struct Candidate {
    a: usize,
    b: usize,
    lo: V3,
    hi: V3,
    volume: f64,
    fraction: f64,
}

fn box_volume(lo: V3, hi: V3) -> f64 {
    (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])
}

fn aabb_row(objs: &[Obj], c: &Candidate) -> Map<String, Value> {
    let row = json!({
        "a": objs[c.a].name,
        "b": objs[c.b].name,
        "aabb_overlap": {"min": round_vec3(c.lo), "max": round_vec3(c.hi)},
        "aabb_overlap_volume": r5(c.volume),
        "aabb_overlap_fraction": r5(c.fraction),
    });
    match row {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

fn exact_pairs(
    engine: &BlenderEngine,
    pairs: Vec<[&str; 2]>,
    frame: Option<i64>,
) -> Result<Vec<Value>, CommandError> {
    #[derive(serde::Serialize)]
    struct Request<'a> {
        pairs: &'a [[&'a str; 2]],
        #[serde(skip_serializing_if = "Option::is_none")]
        frame: Option<i64>,
    }
    let req = serde_json::to_string(&Request {
        pairs: &pairs,
        frame,
    })
    .unwrap();
    let raw = engine
        .inspect_op_json("spatial_overlap", &req)
        .map_err(shim_err)?;
    let mut v = parse_shim(&raw, "spatial_overlap")?;
    match v["pairs"].take() {
        Value::Array(rows) if rows.len() == pairs.len() => Ok(rows),
        _ => Err(CommandError::new(
            ErrorCode::BlenderError,
            "Incomplete spatial_overlap results",
        )),
    }
}

pub fn handle_overlaps(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let exact = bool_param(params, "exact");
    let mut objects = str_list(params, "objects");
    let mut against = str_list(params, "against");
    let include_children = bool_param(params, "include_children");
    let ignore_same = bool_param(params, "ignore_same_hierarchy");
    let gap = bool_param(params, "gap");
    let hierarchy = if include_children || ignore_same {
        Some(Hierarchy::gather(ctx.engine)?)
    } else {
        None
    };
    // With include_children the listed objects are the hierarchies; otherwise top-level roots.
    let mut listed: Option<Vec<String>> = None;
    if let Some(h) = hierarchy.as_ref().filter(|_| include_children) {
        let mut all = objects.clone().unwrap_or_default();
        all.extend(against.iter().flatten().cloned());
        listed = Some(all);
        objects = objects.map(|o| expand_members(h, &o));
        against = against.map(|a| expand_members(h, &a));
    }
    let mut payload = Map::new();
    // Gather the union of both sets; without 'objects' the shim lists every renderable object.
    if let Some(objects) = &objects {
        let mut all = objects.clone();
        for a in against.iter().flatten() {
            if !all.contains(a) {
                all.push(a.clone());
            }
        }
        payload.insert("objects".into(), json!(all));
    }
    let frame = params.get("frame").and_then(Value::as_i64);
    if let Some(frame) = frame {
        payload.insert("frames".into(), json!([frame]));
    }
    let mut g = gather(ctx.engine, Value::Object(payload))?;
    if objects.is_none()
        && let Some(against) = &against
    {
        let listed: Vec<String> = g.frames[0].objects.iter().map(|o| o.name.clone()).collect();
        let extra: Vec<&String> = against.iter().filter(|a| !listed.contains(a)).collect();
        if !extra.is_empty() {
            let mut more = json!({"objects": extra});
            if let Some(frame) = frame {
                more["frames"] = json!([frame]);
            }
            let extra_objs = gather(ctx.engine, more)?.frames.remove(0).objects;
            g.frames[0].objects.extend(extra_objs);
        }
    }
    let objs = &g.frames[0].objects;
    let boxes: Vec<Option<(V3, V3)>> = objs.iter().map(Obj::world_aabb).collect();
    let in_objects = |n: &str| objects.as_ref().is_none_or(|s| s.iter().any(|x| x == n));
    let in_against = |n: &str| against.as_ref().is_some_and(|s| s.iter().any(|x| x == n));
    let mut candidates = Vec::new();
    // gap: checked pairs whose boxes do not overlap, with the distance between the boxes.
    let mut gaps: Vec<(usize, usize, f64)> = Vec::new();
    let mut skipped_same = 0;
    for i in 0..objs.len() {
        for j in (i + 1)..objs.len() {
            let (a, b) = (objs[i].name.as_str(), objs[j].name.as_str());
            let wanted = if against.is_some() {
                (in_objects(a) && in_against(b)) || (in_against(a) && in_objects(b))
            } else {
                true
            };
            let (Some((alo, ahi)), Some((blo, bhi))) = (boxes[i], boxes[j]) else {
                continue;
            };
            if !wanted {
                continue;
            }
            let lo = [alo[0].max(blo[0]), alo[1].max(blo[1]), alo[2].max(blo[2])];
            let hi = [ahi[0].min(bhi[0]), ahi[1].min(bhi[1]), ahi[2].min(bhi[2])];
            let apart = (0..3).any(|k| hi[k] < lo[k]);
            if apart && !gap {
                continue;
            }
            if let Some(h) = hierarchy.as_ref().filter(|_| ignore_same)
                && h.unit(a, listed.as_deref()) == h.unit(b, listed.as_deref())
            {
                skipped_same += u64::from(!apart);
                continue;
            }
            if apart {
                gaps.push((i, j, length(sub(lo, hi).map(|d| d.max(0.0)))));
                continue;
            }
            let volume = box_volume(lo, hi);
            let smaller = box_volume(alo, ahi).min(box_volume(blo, bhi));
            candidates.push(Candidate {
                a: i,
                b: j,
                lo,
                hi,
                volume,
                fraction: if smaller > EPS { volume / smaller } else { 1.0 },
            });
        }
    }
    let mut rows = Vec::new();
    if !exact {
        rows = candidates
            .iter()
            .map(|c| Value::Object(aabb_row(objs, c)))
            .collect();
    } else if !candidates.is_empty() {
        let pairs = candidates
            .iter()
            .map(|c| [objs[c.a].name.as_str(), objs[c.b].name.as_str()])
            .collect();
        let results = exact_pairs(ctx.engine, pairs, frame)?;
        for (c, res) in candidates.iter().zip(results.iter()) {
            let tris = res
                .get("intersecting_tris")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let contained = res.get("contained").cloned().unwrap_or(Value::Null);
            if tris == 0 && contained.is_null() {
                gaps.push((c.a, c.b, 0.0));
                continue;
            }
            let mut row = aabb_row(objs, c);
            row.insert("intersecting_tris".into(), json!(tris));
            row.insert(
                "intersection".into(),
                v3_of(res.get("intersection_min"))
                    .zip(v3_of(res.get("intersection_max")))
                    .map(|(a, b)| json!({"min": round_vec3(a), "max": round_vec3(b)}))
                    .unwrap_or(Value::Null),
            );
            row.insert("contained".into(), contained);
            rows.push(Value::Object(row));
        }
    }
    let overlap_count = rows.len();
    if let Some(limit) = params.get("limit").and_then(Value::as_u64) {
        rows.truncate(limit as usize);
    }
    let mut out = json!({
        "mode": if exact { "exact" } else { "aabb" },
        "frame": g.frames[0].frame,
        "objects_checked": objs.len(),
        "aabb_candidates": candidates.len(),
        "overlap_count": overlap_count,
        "pairs": rows,
    });
    if ignore_same {
        out["skipped_same_hierarchy"] = json!(skipped_same);
    }
    if gap {
        gaps.sort_by(|x, y| x.2.total_cmp(&y.2));
        if let Some(limit) = params.get("limit").and_then(Value::as_u64) {
            gaps.truncate(limit as usize);
        }
        out["gaps"] = gaps
            .iter()
            .map(|(a, b, d)| json!({"a": objs[*a].name, "b": objs[*b].name, "distance": r5(*d)}))
            .collect();
    }
    Ok(out)
}

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("mesh.inspect", inspect::handle);
    reg.register("mesh.compare", compare::handle);
    reg.register("mesh.evaluate", evaluate::handle);
    reg.register("camera.project", handle_project);
    reg.register("camera.fit", handle_fit);
    reg.register("scene.lint", lint::handle);
    reg.register("spatial.clearance", evaluated::clearance);
    reg.register("spatial.section", section::handle);
    reg.register("scene.overlaps", handle_overlaps);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn persp_camera(lens: f64, aspect: (f64, f64), fit: &str, shift: (f64, f64)) -> Camera {
        let c = json!({"type": "PERSP", "lens": lens, "sensor_width": 36.0, "sensor_height": 24.0,
            "sensor_fit": fit, "shift_x": shift.0, "shift_y": shift.1, "clip_start": 0.1,
            "clip_end": 100.0, "ortho_scale": 7.0});
        parse_camera(&c, aspect.0, aspect.1)
    }

    #[test]
    fn view_plane_follows_blender_sensor_fit_rules() {
        // 50 mm on a 36 mm sensor, 16:9 AUTO: horizontal half extent 0.36 at depth 1.
        let cam = persp_camera(50.0, (1920.0, 1080.0), "AUTO", (0.0, 0.0));
        assert!((cam.plane[1] - 0.36).abs() < 1e-12);
        assert!((cam.plane[3] - 0.36 * 1080.0 / 1920.0).abs() < 1e-12);
        // Portrait AUTO: sensor_width spans the height.
        let cam = persp_camera(50.0, (1080.0, 1920.0), "AUTO", (0.0, 0.0));
        assert!((cam.plane[3] - 0.36).abs() < 1e-12);
        // VERTICAL fit uses sensor_height.
        let cam = persp_camera(50.0, (1920.0, 1080.0), "VERTICAL", (0.0, 0.0));
        assert!((cam.plane[3] - 0.24).abs() < 1e-12);
        // Shift moves the frame by a fraction of the fitted side.
        let cam = persp_camera(50.0, (1920.0, 1080.0), "AUTO", (0.25, 0.0));
        assert!((cam.plane[0] - (0.18 - 0.36)).abs() < 1e-12);
    }

    #[test]
    fn projection_centre_near_clipping_and_behind() {
        let cam = persp_camera(50.0, (1920.0, 1080.0), "AUTO", (0.0, 0.0));
        let p = project_points(&cam, &[[0.0, 0.0, -5.0]], &[]);
        let b = p.bounds.unwrap();
        assert!((b[0] - 0.5).abs() < 1e-12 && (b[1] - 0.5).abs() < 1e-12);
        // A 2 m cube around the camera: half is behind; the clipped part overfills the frame.
        let corners = box_corners([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        let p = project_points(&cam, &corners, &box_edges());
        assert!(p.near_clipped && !p.behind);
        assert_eq!(p.cropped(), vec!["left", "right", "bottom", "top"]);
        assert!((p.coverage() - 1.0).abs() < 1e-12);
        let p = project_points(&cam, &[[0.0, 0.0, 5.0]], &[]);
        assert!(p.behind && p.bounds.is_none() && p.visible_fraction() == 0.0);
    }

    #[test]
    fn ground_plane_crossing_the_near_plane() {
        // Camera 2 m above a 200 m floor, looking along it: the floor's far edge (depth 100)
        // sits just below the horizon, its near part is clipped at clip_start 0.1.
        let cam = persp_camera(50.0, (1920.0, 1080.0), "AUTO", (0.0, 0.0));
        let corners = box_corners([-100.0, -2.0, -100.0], [100.0, -2.0, 100.0]);
        let p = project_points(&cam, &corners, &box_edges());
        let [u0, v0, u1, v1] = p.bounds.unwrap();
        let (hx, hy) = (0.36, 0.36 * 1080.0 / 1920.0);
        assert!(
            (v1 - (0.5 - 0.02 / (2.0 * hy))).abs() < 1e-9,
            "horizon edge v {v1}"
        );
        assert!(u0 < 0.0 && u1 > 1.0 && v0 < 0.0);
        assert!(
            (p.coverage() - v1).abs() < 1e-9,
            "covers the frame below the far edge"
        );
        // Over view angles: the floor spans atan(+-1000) across and atan(-20)..atan(-0.02) up.
        let across = (2.0 * f64::atan(hx)) / (2.0 * f64::atan(1000.0));
        let up = (f64::atan(-0.02) - f64::atan(-hy)) / (f64::atan(-0.02) - f64::atan(-20.0));
        assert!((p.visible_fraction() - across * up).abs() < 1e-9);
        assert!(p.visible_fraction() > 0.01, "{}", p.visible_fraction());
        // The exact path agrees once the shim adds the near-plane crossings to the extent.
        let e = Exact {
            front: 2,
            behind: 2,
            min: [-1000.0, -20.0, 0.1],
            max: [1000.0, -0.02, 100.0],
        };
        let x = project_exact(&cam, &e);
        assert!((x.coverage() - p.coverage()).abs() < 1e-9);
        assert!((x.visible_fraction() - p.visible_fraction()).abs() < 1e-9);
    }

    #[test]
    fn zoom_scales_fill_exactly() {
        let cam = persp_camera(50.0, (1000.0, 1000.0), "AUTO", (0.0, 0.0));
        let pts = box_corners([-0.5, -0.5, -10.5], [0.5, 0.5, -9.5]);
        let before = project_points(&cam, &pts, &box_edges());
        let k = 0.5 / before.fill().unwrap();
        let after = project_points(&cam.zoomed(k), &pts, &box_edges());
        assert!((after.fill().unwrap() - 0.5).abs() < 1e-9);
    }

    /// The distance solve on one box's corners through one camera.
    fn fit_bounds(
        cam: &Camera,
        pts: &[V3],
        fill: f64,
        axis: FillAxis,
        center: bool,
    ) -> (Camera, bool) {
        let start = fit_start(cam, pts, fill, center);
        let (loc, converged) = fit_distance(cam, start, pts, fill, center, 200, 1e-7, |l| {
            let p = project_points(&cam.moved_to(l), pts, &box_edges());
            let e = p.bounds.map(|b| axis.extent(b));
            Ok((p, e))
        })
        .unwrap();
        (cam.moved_to(loc), converged)
    }

    fn frame_of(frame: i64, cam: &Camera, lo: V3, hi: V3) -> Frame {
        Frame {
            frame,
            camera_name: Some("Camera".into()),
            camera: Some(cam.clone()),
            camera_info: Value::Null,
            objects: vec![Obj {
                name: "Ball".into(),
                kind: "MESH".into(),
                matrix: identity4(),
                bbox: Some((lo, hi)),
                exact: None,
            }],
        }
    }

    #[test]
    fn fit_over_frames_frames_the_union() {
        // A ball moving sideways between two frames: one camera position frames both, the
        // union spans the fill and each frame is fully in frame.
        let cam = persp_camera(50.0, (1920.0, 1080.0), "AUTO", (0.0, 0.0));
        let frames = [
            frame_of(1, &cam, [-4.0, -0.5, -20.5], [-3.0, 0.5, -19.5]),
            frame_of(48, &cam, [3.0, -0.5, -20.5], [4.0, 0.5, -19.5]),
        ];
        let corners: Vec<V3> = frames
            .iter()
            .flat_map(|f| f.objects.iter().flat_map(Obj::corners))
            .collect();
        let start = fit_start(&cam, &corners, 0.7, true);
        let (loc, converged) = fit_distance(&cam, start, &corners, 0.7, true, 200, 1e-7, |l| {
            let (union, per_frame) = fit_measure(&frames, sub(l, cam.location()), 1.0, false);
            let e = FillMode::Union.extent(FillAxis::Width, 0.7, &union, &per_frame);
            Ok((union, e))
        })
        .unwrap();
        assert!(converged);
        let (union, per_frame) = fit_measure(&frames, sub(loc, cam.location()), 1.0, false);
        let [u0, _, u1, _] = union.bounds.unwrap();
        assert!((u1 - u0 - 0.7).abs() < 1e-6 && ((u0 + u1) * 0.5 - 0.5).abs() < 1e-6);
        assert_eq!(per_frame.len(), 2);
        for p in &per_frame {
            assert!((p.visible_fraction() - 1.0).abs() < 1e-12 && p.cropped().is_empty());
        }
        // Lens mode: one zoom factor scales the union to the target.
        let (before, _) = fit_measure(&frames, [0.0; 3], 1.0, false);
        let k = 0.5 / FillAxis::Max.extent(before.bounds.unwrap());
        let (after, _) = fit_measure(&frames, [0.0; 3], k, false);
        assert!((FillAxis::Max.extent(after.bounds.unwrap()) - 0.5).abs() < 1e-9);
        // min_frame: each frame reaches 0.1 of the width (the union, eight box widths wide,
        // stays inside the frame).
        let (loc, converged) = fit_distance(&cam, start, &corners, 0.1, true, 200, 1e-7, |l| {
            let (union, per_frame) = fit_measure(&frames, sub(l, cam.location()), 1.0, false);
            let e = FillMode::MinFrame.extent(FillAxis::Width, 0.1, &union, &per_frame);
            Ok((union, e))
        })
        .unwrap();
        assert!(converged);
        let (union, per_frame) = fit_measure(&frames, sub(loc, cam.location()), 1.0, false);
        let least = least_extent(FillAxis::Width, &per_frame).unwrap();
        assert!((least - 0.1).abs() < 1e-6, "{least}");
        assert!(FillAxis::Max.extent(union.bounds.unwrap()) <= 1.0);
        // The zoom that keeps a centred extent in frame: half width 0.25 about 0.5 doubles.
        let k = in_frame_zoom(&cam, [0.25, 0.4, 0.75, 0.6]);
        assert!((k - 2.0).abs() < 1e-9, "{k}");
    }

    #[test]
    fn fit_measures_exact_extents_when_asked() {
        // A unit cube's bounds versus a smaller measured silhouette inside them.
        let cam = persp_camera(50.0, (1000.0, 1000.0), "AUTO", (0.0, 0.0));
        let mut frame = frame_of(1, &cam, [-0.5, -0.5, -10.5], [0.5, 0.5, -9.5]);
        frame.objects[0].exact = Some(Exact {
            front: 8,
            behind: 0,
            min: [-0.03, -0.03, 9.6],
            max: [0.03, 0.03, 10.4],
        });
        let frames = [frame];
        let (bounds, _) = fit_measure(&frames, [0.0; 3], 1.0, false);
        let (exact, _) = fit_measure(&frames, [0.0; 3], 1.0, true);
        let fill = |p: &Projection| FillAxis::Max.extent(p.bounds.unwrap());
        assert!((fill(&exact) - 0.06 / 0.72).abs() < 1e-9);
        assert!(fill(&bounds) > fill(&exact));
    }

    #[test]
    fn fit_distance_converges_and_centres() {
        let cam = persp_camera(35.0, (1920.0, 1080.0), "AUTO", (0.1, 0.0));
        let pts = box_corners([2.0, 1.0, -30.0], [3.0, 4.0, -28.0]);
        let (fitted, converged) = fit_bounds(&cam, &pts, 0.6, FillAxis::Max, true);
        assert!(converged);
        let [u0, v0, u1, v1] = project_points(&fitted, &pts, &box_edges()).bounds.unwrap();
        assert!(((u1 - u0).max(v1 - v0) - 0.6).abs() < 1e-5);
        assert!(((u0 + u1) * 0.5 - 0.5).abs() < 1e-5 && ((v0 + v1) * 0.5 - 0.5).abs() < 1e-5);
        // Dolly only: the camera stays on its own view axis.
        let (dolly, converged) = fit_bounds(&cam, &pts, 0.3, FillAxis::Max, false);
        assert!(converged);
        let moved = dolly.location();
        assert!(moved[0].abs() < 1e-9 && moved[1].abs() < 1e-9);
    }

    #[test]
    fn fill_axis_picks_the_measured_share() {
        // A tall box in a 16:9 frame: max binds on its height, width measures the width.
        let cam = persp_camera(35.0, (1920.0, 1080.0), "AUTO", (0.0, 0.0));
        let pts = box_corners([-1.0, -2.0, -30.0], [1.0, 2.0, -28.0]);
        for (axis, share) in [
            (FillAxis::Width, 0.6),
            (FillAxis::Height, 0.6),
            (FillAxis::Max, 0.6),
        ] {
            let (fitted, converged) = fit_bounds(&cam, &pts, share, axis, true);
            assert!(converged, "{axis:?}");
            let bounds = project_points(&fitted, &pts, &box_edges()).bounds.unwrap();
            assert!((axis.extent(bounds) - share).abs() < 1e-5, "{axis:?}");
        }
        let [u0, v0, u1, v1] = [0.2, 0.1, 0.4, 0.9];
        assert_eq!(FillAxis::Max.extent([u0, v0, u1, v1]), v1 - v0);
        assert_eq!(FillAxis::Width.extent([u0, v0, u1, v1]), u1 - u0);
        assert!(FillAxis::parse(&json!({"fill_axis": "diagonal"})).is_err());
        assert_eq!(FillAxis::parse(&json!({})).unwrap(), FillAxis::Max);
    }

    #[test]
    fn hierarchy_members_and_units() {
        // Set > Rig (armature) > Body, Head > Hat; Set > Desk; Widget is hidden from render.
        let o = |name: &str, kind: &str, parent: Option<&str>| json!({"name": name, "type": kind, "parent": parent, "hide_render": name == "Widget"});
        let h = Hierarchy::from_scene(&json!({"objects": [
            o("Set", "EMPTY", None),
            o("Rig", "ARMATURE", Some("Set")),
            o("Body", "MESH", Some("Rig")),
            o("Head", "MESH", Some("Rig")),
            o("Hat", "MESH", Some("Head")),
            o("Widget", "MESH", Some("Rig")),
            o("Bone", "EMPTY", Some("Rig")),
            o("Desk", "MESH", Some("Set")),
            o("Lamp", "LIGHT", None),
        ]}));
        assert_eq!(h.members("Rig"), vec!["Body", "Head", "Hat"]);
        assert_eq!(h.members("Head"), vec!["Head", "Hat"]);
        assert_eq!(h.members("Lamp"), vec!["Lamp"]);
        assert_eq!(h.members("Missing"), vec!["Missing"]);
        assert_eq!(
            expand_members(&h, &["Head".into(), "Rig".into()]),
            vec!["Head", "Hat", "Body"]
        );
        // Top-level roots: everything under Set is one hierarchy.
        assert_eq!(h.unit("Hat", None), "Set");
        assert_eq!(h.unit("Desk", None), "Set");
        assert_eq!(h.unit("Lamp", None), "Lamp");
        // Listed objects split it: the nearest listed ancestor wins.
        let listed = ["Rig".to_string(), "Desk".to_string(), "Head".to_string()];
        assert_eq!(h.unit("Body", Some(&listed)), "Rig");
        assert_eq!(h.unit("Hat", Some(&listed)), "Head");
        assert_eq!(h.unit("Desk", Some(&listed)), "Desk");
        assert_eq!(h.unit("Lamp", Some(&listed)), "Lamp");
    }

    #[test]
    fn group_projection_is_the_union_of_its_parts() {
        let cam = persp_camera(50.0, (1000.0, 1000.0), "AUTO", (0.0, 0.0));
        let a = project_points(
            &cam,
            &box_corners([-1.0, -1.0, -11.0], [0.0, 0.0, -10.0]),
            &box_edges(),
        );
        let b = project_points(
            &cam,
            &box_corners([0.0, 0.0, -21.0], [1.0, 2.0, -20.0]),
            &box_edges(),
        );
        let (ab, bb) = (a.bounds.unwrap(), b.bounds.unwrap());
        let u = Projection::union(&cam, &[a, b, Projection::behind_camera()]);
        assert_eq!(
            u.bounds.unwrap(),
            [
                ab[0].min(bb[0]),
                ab[1].min(bb[1]),
                ab[2].max(bb[2]),
                ab[3].max(bb[3])
            ]
        );
        assert_eq!(u.depth, Some((10.0, 21.0)));
        assert!(!u.behind && !u.near_clipped);
        let behind = Projection::union(&cam, &[Projection::behind_camera()]);
        assert!(behind.behind && behind.bounds.is_none());
    }

    #[test]
    fn rotation_between_maps_from_onto_to() {
        for to in [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            normalize([1.0, 2.0, 3.0]),
        ] {
            let m = rotation_between([0.0, 0.0, 1.0], to);
            let r = transform_point(&m, [0.0, 0.0, 1.0]);
            assert!(length(sub(r, to)) < 1e-9, "{r:?} != {to:?}");
        }
    }
}
