//! Pure-Rust 2D lasso -> 3D surface coordinate & crop resolver (`spatial.lasso`).

use crate::cam_sidecar::{
    CamPanel, CamProjection, CamSidecar, cam_sidecar_path, discover_cam_sidecar,
    parse_cam_meta_value,
};
use crate::dom::NativeEngine;
use crate::dom::geom::TriBvh;
use crate::dom::geom::math::{
    M4, V3, add, box_corners, column, cross, distance, dot, from_affine, identity, length,
    normalize, scale, sub, transform_point, translation, v3, with_translation,
};
use ba_data_abi::blend::{Blend, Value as BlendValue};
use crate::engine_abi::{CommandError, ErrorCode};
use ba_data_abi::scene_graph::{Affine, Entity, Id, NULL, Snapshot};
use image::{ImageReader, Rgba, RgbaImage};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

const MAX_GRID_SIDE: usize = 48;
const MIN_GRID_SIDE: usize = 16;
const MIN_CROP_MARGIN_PX: f64 = 24.0;
const DEFAULT_MARGIN: f64 = 0.35;
const FRUSTUM_EPS: f64 = 1e-6;
type Poly2D = Vec<[f64; 2]>;

/// Input 2D lasso region in normalized `[0..1]` or pixel coordinates (top-left origin).
#[derive(Debug, Clone)]
pub enum LassoRegion {
    Polygon(Vec<[f64; 2]>),
    PolygonPx(Vec<[f64; 2]>),
    Rect([f64; 4]),
}

/// Validated `spatial.lasso` execution parameters.
#[derive(Debug, Clone)]
pub struct LassoRequest {
    pub image: PathBuf,
    pub region: LassoRegion,
    pub cam_meta: Option<Value>,
    pub frame: Option<i32>,
    pub out_crop: Option<PathBuf>,
    pub margin: f64,
    pub note: Option<String>,
}

/// 6-plane convex frustum enclosing all rays of a 2D lasso bbox within one camera panel.
/// A point `p` is inside when `dot(normal, p) + offset >= -FRUSTUM_EPS` for all 6 planes.
#[derive(Clone, Copy, Debug)]
pub struct PanelFrustum {
    planes: [(V3, f64); 6],
}

impl PanelFrustum {
    fn from_panel_and_bbox(panel: &CamPanel, [min_x, min_y, max_x, max_y]: [f64; 4]) -> Option<Self> {
        let [rx, ry, rw, rh] = panel.rect_px.map(f64::from);
        if rw <= 0.0 || rh <= 0.0 {
            return None;
        }
        if max_x < rx || min_x > rx + rw || max_y < ry || min_y > ry + rh {
            return None;
        }
        // Only apply exact plane culling when camera basis axes are orthonormal.
        let ortho_err = dot(panel.right, panel.up).abs()
            + dot(panel.right, panel.forward).abs()
            + dot(panel.up, panel.forward).abs()
            + (length(panel.right) - 1.0).abs()
            + (length(panel.up) - 1.0).abs()
            + (length(panel.forward) - 1.0).abs();
        if !ortho_err.is_finite() || ortho_err > 1e-4 {
            return None;
        }

        let u0 = ((min_x - rx) / rw).clamp(0.0, 1.0);
        let u1 = ((max_x - rx) / rw).clamp(0.0, 1.0);
        let vp0 = ((min_y - ry) / rh).clamp(0.0, 1.0);
        let vp1 = ((max_y - ry) / rh).clamp(0.0, 1.0);
        let vf0 = 1.0 - vp1;
        let vf1 = 1.0 - vp0;

        let (cx_min, cx_max, cy_min, cy_max) = match (panel.projection, panel.view_plane) {
            (_, Some([x0, x1, y0, y1])) => (
                x0 + u0 * (x1 - x0),
                x0 + u1 * (x1 - x0),
                y0 + vf0 * (y1 - y0),
                y0 + vf1 * (y1 - y0),
            ),
            (CamProjection::Perspective, None) => {
                let fov_y = panel.fov_y_rad?;
                let tan_y = (0.5 * fov_y).tan();
                let tan_x = tan_y * (rw / rh);
                (
                    (2.0 * u0 - 1.0) * tan_x,
                    (2.0 * u1 - 1.0) * tan_x,
                    (2.0 * vf0 - 1.0) * tan_y,
                    (2.0 * vf1 - 1.0) * tan_y,
                )
            }
            (CamProjection::Ortho, None) => {
                let s = panel.ortho_scale?;
                let (half_w, half_h) = if rw >= rh {
                    (0.5 * s, 0.5 * s * (rh / rw))
                } else {
                    (0.5 * s * (rw / rh), 0.5 * s)
                };
                (
                    (2.0 * u0 - 1.0) * half_w,
                    (2.0 * u1 - 1.0) * half_w,
                    (2.0 * vf0 - 1.0) * half_h,
                    (2.0 * vf1 - 1.0) * half_h,
                )
            }
        };

        let pos = panel.camera_pos;
        let r = panel.right;
        let u = panel.up;
        let f = panel.forward;
        let plane = |n: V3, c_cam: f64| -> (V3, f64) { (n, c_cam - dot(n, pos)) };

        let planes = match panel.projection {
            CamProjection::Perspective => [
                plane(f, -panel.near),
                plane(scale(f, -1.0), panel.far),
                plane(sub(r, scale(f, cx_min)), 0.0),
                plane(sub(scale(f, cx_max), r), 0.0),
                plane(sub(u, scale(f, cy_min)), 0.0),
                plane(sub(scale(f, cy_max), u), 0.0),
            ],
            CamProjection::Ortho => [
                plane(f, -panel.near),
                plane(scale(f, -1.0), panel.far),
                plane(r, -cx_min),
                plane(scale(r, -1.0), cx_max),
                plane(u, -cy_min),
                plane(scale(u, -1.0), cy_max),
            ],
        };
        Some(Self { planes })
    }

    #[inline]
    pub fn overlaps_aabb(&self, (lo, hi): (V3, V3)) -> bool {
        for &(n, off) in &self.planes {
            let support = [
                if n[0] >= 0.0 { hi[0] } else { lo[0] },
                if n[1] >= 0.0 { hi[1] } else { lo[1] },
                if n[2] >= 0.0 { hi[2] } else { lo[2] },
            ];
            if dot(n, support) + off < -FRUSTUM_EPS {
                return false;
            }
        }
        true
    }

    #[inline]
    pub fn overlaps_tri(&self, a: V3, b: V3, c: V3) -> bool {
        for &(n, off) in &self.planes {
            if dot(n, a) + off < -FRUSTUM_EPS
                && dot(n, b) + off < -FRUSTUM_EPS
                && dot(n, c) + off < -FRUSTUM_EPS
            {
                return false;
            }
        }
        true
    }
}

/// Active frustum set across all panels overlapped by the lasso (`None` = unconstrained).
pub type FrustumFilter = Option<Vec<PanelFrustum>>;

/// Build the union frustum filter for all camera panels overlapped by `bbox_px`.
pub fn build_frustum_filter(panels: &[CamPanel], bbox_px: [f64; 4]) -> FrustumFilter {
    let mut out = Vec::new();
    for p in panels {
        let [rx, ry, rw, rh] = p.rect_px.map(f64::from);
        if bbox_px[2] < rx || bbox_px[0] > rx + rw || bbox_px[3] < ry || bbox_px[1] > ry + rh {
            continue;
        }
        out.push(PanelFrustum::from_panel_and_bbox(p, bbox_px)?);
    }
    Some(out)
}

/// Render-visible solid surface with world AABB and lazy BVH builder.
pub struct LassoSurface {
    pub name: String,
    pub bounds: (V3, V3),
    bvh: Option<TriBvh>,
    builder: Option<Box<dyn FnOnce() -> TriBvh>>,
}

impl LassoSurface {
    pub fn lazy(
        name: String,
        bounds: (V3, V3),
        build: impl FnOnce() -> TriBvh + 'static,
    ) -> Option<Self> {
        if !bounds.0.iter().chain(&bounds.1).all(|x| x.is_finite()) {
            return None;
        }
        Some(Self {
            name,
            bounds,
            bvh: None,
            builder: Some(Box::new(build)),
        })
    }

    pub fn from_bvh(name: String, bvh: TriBvh) -> Option<Self> {
        let bounds = bvh.bounds()?;
        if bvh.is_empty() {
            return None;
        }
        Some(Self {
            name,
            bounds,
            bvh: Some(bvh),
            builder: None,
        })
    }

    fn bvh_mut(&mut self) -> &TriBvh {
        if self.bvh.is_none()
            && let Some(build) = self.builder.take()
        {
            self.bvh = Some(build());
        }
        self.bvh.as_ref().expect("bvh initialized")
    }
}

fn invalid(msg: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, msg).with_hint(hint)
}

fn not_found(msg: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::NotFound, msg).with_hint(hint)
}

/// Round to `digits` decimals without `-0.0`.
fn round_n(v: f64, digits: i32) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let f = 10f64.powi(digits);
    let r = (v * f).round() / f;
    if r == 0.0 { 0.0 } else { r }
}

fn r6(v: f64) -> f64 {
    round_n(v, 6)
}

fn r2(v: f64) -> f64 {
    round_n(v, 2)
}

fn vec3_json(v: V3) -> Value {
    json!([r6(v[0]), r6(v[1]), r6(v[2])])
}

/// Read image dimensions (and decode full RGBA pixels only when `decode_pixels` is true).
pub fn load_lasso_image_or_dims(
    path: &Path,
    decode_pixels: bool,
) -> Result<([u32; 2], Option<RgbaImage>), CommandError> {
    if !path.exists() {
        return Err(not_found(
            format!("Image '{}' not found", path.display()),
            "Pass an existing rendered PNG path in 'image'.",
        ));
    }
    let reader = ImageReader::open(path)
        .and_then(ImageReader::with_guessed_format)
        .map_err(|e| {
            invalid(
                format!("Could not open image '{}': {e}", path.display()),
                "Pass a valid PNG image in 'image'.",
            )
        })?;
    if decode_pixels {
        let dyn_img = reader.decode().map_err(|e| {
            invalid(
                format!("Could not decode image '{}': {e}", path.display()),
                "Pass a valid PNG image in 'image'.",
            )
        })?;
        let rgba = dyn_img.to_rgba8();
        let (w, h) = rgba.dimensions();
        if w == 0 || h == 0 {
            return Err(invalid(
                format!("Image '{}' has zero dimensions", path.display()),
                "Pass a non-empty rendered PNG image.",
            ));
        }
        Ok(([w, h], Some(rgba)))
    } else {
        let (w, h) = reader.into_dimensions().map_err(|e| {
            invalid(
                format!("Could not read image header '{}': {e}", path.display()),
                "Pass a valid PNG image in 'image'.",
            )
        })?;
        if w == 0 || h == 0 {
            return Err(invalid(
                format!("Image '{}' has zero dimensions", path.display()),
                "Pass a non-empty rendered PNG image.",
            ));
        }
        Ok(([w, h], None))
    }
}

/// Load or parse `cam_meta` (inline JSON, explicit JSON file path, or `<image>.cam.json` /
/// `<stem>.cam.json` auto-discovery).
pub fn resolve_cam_meta(
    image_path: &Path,
    cam_meta_param: Option<&Value>,
    img_size: [u32; 2],
) -> Result<CamSidecar, CommandError> {
    let raw_value = match cam_meta_param {
        None | Some(Value::Null) => {
            let sidecar_path = discover_cam_sidecar(image_path).ok_or_else(|| {
                let expected = cam_sidecar_path(image_path);
                not_found(
                    format!(
                        "Camera sidecar '{}' not found for image '{}'",
                        expected.display(),
                        image_path.display()
                    ),
                    "Render the PNG with render.frame or render.contact_sheet to emit <image>.cam.json, or pass 'cam_meta' explicitly.",
                )
            })?;
            let bytes = std::fs::read(&sidecar_path).map_err(|e| {
                not_found(
                    format!(
                        "Could not read camera sidecar '{}': {e}",
                        sidecar_path.display()
                    ),
                    "Check that the .cam.json file exists and is readable.",
                )
            })?;
            serde_json::from_slice::<Value>(&bytes).map_err(|e| {
                invalid(
                    format!(
                        "Invalid JSON in camera sidecar '{}': {e}",
                        sidecar_path.display()
                    ),
                    "Pass valid camera metadata JSON matching the .cam.json v1 schema.",
                )
            })?
        }
        Some(Value::String(s)) => {
            let p = Path::new(s);
            if !p.exists() {
                return Err(not_found(
                    format!("Camera metadata file '{}' not found", p.display()),
                    "Pass an existing .cam.json path or inline camera metadata object in 'cam_meta'.",
                ));
            }
            let bytes = std::fs::read(p).map_err(|e| {
                not_found(
                    format!("Could not read camera metadata '{}': {e}", p.display()),
                    "Check that the camera metadata file is readable.",
                )
            })?;
            serde_json::from_slice::<Value>(&bytes).map_err(|e| {
                invalid(
                    format!("Invalid JSON in camera metadata '{}': {e}", p.display()),
                    "Pass valid camera metadata JSON matching the .cam.json v1 schema.",
                )
            })?
        }
        Some(obj @ Value::Object(_)) => obj.clone(),
        Some(_) => {
            return Err(invalid(
                "'cam_meta' must be a file path string or inline JSON object",
                "Omit 'cam_meta' to auto-load <image>.cam.json, or pass a path or object.",
            ));
        }
    };

    parse_cam_meta_value(&raw_value, img_size).map_err(|msg| {
        invalid(
            format!("Invalid camera metadata: {msg}"),
            "Provide valid camera panel fields (projection, camera_pos, forward, right, up, and view_plane or fov_y_rad/ortho_scale).",
        )
    })
}

/// Default margin validation (`0.0..=10.0`, default `0.35`).
pub fn parse_margin(val: Option<&Value>) -> Result<f64, CommandError> {
    match val {
        None | Some(Value::Null) => Ok(DEFAULT_MARGIN),
        Some(v) => {
            let m = v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
                invalid(
                    "Parameter 'margin' must be a finite number",
                    "Pass a non-negative number such as 0.35.",
                )
            })?;
            if !(0.0..=10.0).contains(&m) {
                return Err(invalid(
                    format!("Parameter 'margin' must be between 0.0 and 10.0, got {m}"),
                    "Use a margin fraction in 0.0..=10.0 (default 0.35).",
                ));
            }
            Ok(m)
        }
    }
}

/// Parse one of `polygon`, `polygon_px`, or `rect` from command parameters.
pub fn parse_region_params(params: &Value) -> Result<LassoRegion, CommandError> {
    let has_poly = params.get("polygon").is_some_and(|v| !v.is_null());
    let has_poly_px = params.get("polygon_px").is_some_and(|v| !v.is_null());
    let has_rect = params.get("rect").is_some_and(|v| !v.is_null());
    let count = usize::from(has_poly) + usize::from(has_poly_px) + usize::from(has_rect);
    if count != 1 {
        return Err(invalid(
            "Pass exactly one of 'polygon', 'polygon_px', or 'rect'",
            "Example: {\"image\": \"hero.png\", \"rect\": [0.35, 0.35, 0.65, 0.65]}.",
        ));
    }
    if has_poly {
        Ok(LassoRegion::Polygon(parse_xy_list(
            &params["polygon"],
            "polygon",
        )?))
    } else if has_poly_px {
        Ok(LassoRegion::PolygonPx(parse_xy_list(
            &params["polygon_px"],
            "polygon_px",
        )?))
    } else {
        let arr = params["rect"]
            .as_array()
            .filter(|a| a.len() == 4)
            .ok_or_else(|| {
                invalid(
                    "'rect' must be a 4-number array [u0, v0, u1, v1]",
                    "Pass normalized bounds [u0, v0, u1, v1] with top-left origin.",
                )
            })?;
        let mut r = [0.0f64; 4];
        for (i, item) in arr.iter().enumerate() {
            r[i] = item.as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
                invalid(
                    format!("rect[{i}] must be a finite number"),
                    "Pass four finite numbers in 'rect'.",
                )
            })?;
        }
        Ok(LassoRegion::Rect(r))
    }
}

fn parse_xy_list(val: &Value, name: &str) -> Result<Vec<[f64; 2]>, CommandError> {
    let arr = val.as_array().ok_or_else(|| {
        invalid(
            format!("'{name}' must be an array of [x, y] vertices"),
            format!("Pass at least 3 vertices in '{name}'."),
        )
    })?;
    if arr.len() < 3 {
        return Err(invalid(
            format!("'{name}' requires at least 3 vertices, got {}", arr.len()),
            format!("Pass at least 3 non-collinear [x, y] points in '{name}'."),
        ));
    }
    let mut pts = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let pair = item.as_array().filter(|p| p.len() == 2).ok_or_else(|| {
            invalid(
                format!("{name}[{i}] must be a 2-number [x, y] array"),
                format!("Pass [x, y] coordinate pairs in '{name}'."),
            )
        })?;
        let x = pair[0].as_f64().filter(|v| v.is_finite()).ok_or_else(|| {
            invalid(
                format!("{name}[{i}][0] must be a finite number"),
                "All polygon coordinates must be finite numbers.",
            )
        })?;
        let y = pair[1].as_f64().filter(|v| v.is_finite()).ok_or_else(|| {
            invalid(
                format!("{name}[{i}][1] must be a finite number"),
                "All polygon coordinates must be finite numbers.",
            )
        })?;
        pts.push([x, y]);
    }
    Ok(pts)
}

/// Convert `LassoRegion` into `(poly_px, poly_norm)` and validate non-degeneracy.
pub fn convert_region(
    region: &LassoRegion,
    img_w: u32,
    img_h: u32,
) -> Result<(Poly2D, Poly2D), CommandError> {
    let (w, h) = (f64::from(img_w), f64::from(img_h));
    let (poly_px, poly_norm) = match region {
        LassoRegion::Polygon(norm) => {
            if norm.len() < 3 || norm.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
                return Err(invalid(
                    "'polygon' must contain at least 3 finite [u, v] vertices",
                    "Pass at least 3 finite normalized vertices.",
                ));
            }
            let px: Vec<[f64; 2]> = norm.iter().map(|&[u, v]| [u * w, v * h]).collect();
            (px, norm.clone())
        }
        LassoRegion::PolygonPx(px) => {
            if px.len() < 3 || px.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
                return Err(invalid(
                    "'polygon_px' must contain at least 3 finite [x, y] vertices",
                    "Pass at least 3 finite pixel vertices.",
                ));
            }
            let norm: Vec<[f64; 2]> = px.iter().map(|&[x, y]| [x / w, y / h]).collect();
            (px.clone(), norm)
        }
        LassoRegion::Rect([a0, b0, a1, b1]) => {
            if ![a0, b0, a1, b1].iter().all(|v| v.is_finite()) {
                return Err(invalid(
                    "'rect' coordinates must be finite numbers",
                    "Pass four finite numbers [u0, v0, u1, v1].",
                ));
            }
            let (lo_x, hi_x) = (a0.min(*a1), a0.max(*a1));
            let (lo_y, hi_y) = (b0.min(*b1), b0.max(*b1));
            if (hi_x - lo_x) <= 1e-9 || (hi_y - lo_y) <= 1e-9 {
                return Err(invalid(
                    "'rect' is degenerate (zero width or height)",
                    "Pass a rectangle with u0 != u1 and v0 != v1.",
                ));
            }
            let is_pixel_rect = (hi_x > 1.0 || hi_y > 1.0)
                && (hi_x - lo_x) >= 2.0
                && (hi_y - lo_y) >= 2.0
                && lo_x >= 0.0
                && lo_y >= 0.0
                && hi_x <= w
                && hi_y <= h;
            if is_pixel_rect {
                let px = vec![[lo_x, lo_y], [hi_x, lo_y], [hi_x, hi_y], [lo_x, hi_y]];
                let norm = px.iter().map(|&[x, y]| [x / w, y / h]).collect();
                (px, norm)
            } else {
                let norm = vec![[lo_x, lo_y], [hi_x, lo_y], [hi_x, hi_y], [lo_x, hi_y]];
                let px = norm.iter().map(|&[u, v]| [u * w, v * h]).collect();
                (px, norm)
            }
        }
    };

    if !polygon_non_collinear(&poly_px) {
        return Err(invalid(
            "Lasso polygon is degenerate (vertices are collinear or coincident)",
            "Pass a polygon with at least 3 non-collinear vertices.",
        ));
    }
    Ok((poly_px, poly_norm))
}

fn polygon_non_collinear(poly: &[[f64; 2]]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let p0 = poly[0];
    for i in 1..poly.len() {
        let dx1 = poly[i][0] - p0[0];
        let dy1 = poly[i][1] - p0[1];
        for p in poly.iter().skip(i + 1) {
            let dx2 = p[0] - p0[0];
            let dy2 = p[1] - p0[1];
            let cross2 = (dx1 * dy2 - dy1 * dx2).abs();
            if cross2 > 1e-9 {
                return true;
            }
        }
    }
    false
}

fn point_to_segment_dist_sq(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let ap = [p[0] - a[0], p[1] - a[1]];
    let len_sq = ab[0] * ab[0] + ab[1] * ab[1];
    let t = if len_sq > 1e-18 {
        ((ap[0] * ab[0] + ap[1] * ab[1]) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = ap[0] - t * ab[0];
    let dy = ap[1] - t * ab[1];
    dx * dx + dy * dy
}

/// Even-odd point-in-polygon test with boundary inclusion tolerance.
fn point_in_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if point_to_segment_dist_sq(p, a, b) <= 1e-12 {
            return true;
        }
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x_cross = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x_cross {
                inside = !inside;
            }
        }
    }
    inside
}

fn polygon_centroid(poly: &[[f64; 2]]) -> [f64; 2] {
    let n = poly.len();
    let mut area2 = 0.0;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let cross = a[0] * b[1] - b[0] * a[1];
        area2 += cross;
        cx += (a[0] + b[0]) * cross;
        cy += (a[1] + b[1]) * cross;
    }
    if area2.abs() > 1e-9 {
        [cx / (3.0 * area2), cy / (3.0 * area2)]
    } else {
        let sum = poly
            .iter()
            .fold([0.0, 0.0], |acc, p| [acc[0] + p[0], acc[1] + p[1]]);
        [sum[0] / n as f64, sum[1] / n as f64]
    }
}

pub fn bbox_2d(pts: &[[f64; 2]]) -> [f64; 4] {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in pts {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    [min_x, min_y, max_x, max_y]
}

fn sample_polygon_pixels(
    poly_px: &[[f64; 2]],
    [min_x, min_y, max_x, max_y]: [f64; 4],
    img_w: u32,
    img_h: u32,
) -> (bool, Vec<[f64; 2]>) {
    let (w, h) = (f64::from(img_w), f64::from(img_h));
    if max_x <= 0.0 || min_x >= w || max_y <= 0.0 || min_y >= h {
        return (false, Vec::new());
    }
    let cx0 = min_x.clamp(0.0, w);
    let cx1 = max_x.clamp(0.0, w);
    let cy0 = min_y.clamp(0.0, h);
    let cy1 = max_y.clamp(0.0, h);
    let span_x = cx1 - cx0;
    let span_y = cy1 - cy0;
    if span_x <= 0.0 && span_y <= 0.0 {
        return (false, Vec::new());
    }

    let nx = (span_x.ceil() as usize).clamp(MIN_GRID_SIDE, MAX_GRID_SIDE);
    let ny = (span_y.ceil() as usize).clamp(MIN_GRID_SIDE, MAX_GRID_SIDE);
    let mut samples = Vec::with_capacity(nx * ny + poly_px.len() + 4);
    for iy in 0..ny {
        let py = cy0 + (iy as f64 + 0.5) / (ny as f64) * span_y;
        for ix in 0..nx {
            let px = cx0 + (ix as f64 + 0.5) / (nx as f64) * span_x;
            if px >= 0.0 && px <= w && py >= 0.0 && py <= h && point_in_polygon([px, py], poly_px) {
                samples.push([px, py]);
            }
        }
    }

    let push_anchor = |samples: &mut Vec<[f64; 2]>, pt: [f64; 2]| {
        if pt[0] >= 0.0
            && pt[0] <= w
            && pt[1] >= 0.0
            && pt[1] <= h
            && point_in_polygon(pt, poly_px)
            && !samples
                .iter()
                .any(|s| (s[0] - pt[0]).abs() < 1e-4 && (s[1] - pt[1]).abs() < 1e-4)
        {
            samples.push(pt);
        }
    };

    let centroid = polygon_centroid(poly_px);
    push_anchor(&mut samples, centroid);
    let vertex_mean = {
        let s = poly_px
            .iter()
            .fold([0.0, 0.0], |a, p| [a[0] + p[0], a[1] + p[1]]);
        [s[0] / poly_px.len() as f64, s[1] / poly_px.len() as f64]
    };
    push_anchor(&mut samples, vertex_mean);
    let step = (poly_px.len() / 32).max(1);
    for i in (0..poly_px.len()).step_by(step) {
        let a = poly_px[i];
        let b = poly_px[(i + 1) % poly_px.len()];
        push_anchor(&mut samples, [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])]);
        if samples.len() < 16 {
            push_anchor(&mut samples, a);
            let c = poly_px[(i + 2) % poly_px.len()];
            push_anchor(
                &mut samples,
                [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0],
            );
        }
    }

    (!samples.is_empty() || (span_x > 0.0 && span_y > 0.0), samples)
}

fn find_panel_for_pixel(panels: &[CamPanel], px: f64, py: f64) -> Option<usize> {
    for (idx, p) in panels.iter().enumerate() {
        let [rx, ry, rw, rh] = p.rect_px.map(f64::from);
        if px >= rx && px < rx + rw && py >= ry && py < ry + rh {
            return Some(idx);
        }
    }
    for (idx, p) in panels.iter().enumerate() {
        let [rx, ry, rw, rh] = p.rect_px.map(f64::from);
        if px >= rx && px <= rx + rw && py >= ry && py <= ry + rh {
            return Some(idx);
        }
    }
    None
}

struct PanelRay {
    origin: V3,
    dir: V3,
    max_t: f64,
    perspective: bool,
}

fn panel_ray(panel: &CamPanel, px: f64, py: f64) -> Option<PanelRay> {
    let [rx, ry, rw, rh] = panel.rect_px.map(f64::from);
    if rw <= 0.0 || rh <= 0.0 {
        return None;
    }
    let u_p = (px - rx) / rw;
    let v_p = (py - ry) / rh;
    let v_frame = 1.0 - v_p;

    match (panel.projection, panel.view_plane) {
        (CamProjection::Perspective, Some([x0, x1, y0, y1])) => {
            let cx = x0 + u_p * (x1 - x0);
            let cy = y0 + v_frame * (y1 - y0);
            let raw_dir = add(
                panel.forward,
                add(scale(panel.right, cx), scale(panel.up, cy)),
            );
            let len = length(raw_dir);
            if !len.is_finite() || len <= 1e-12 {
                return None;
            }
            let dir = scale(raw_dir, 1.0 / len);
            let t_near = (panel.near * len).max(0.0);
            let t_far = (panel.far * len).max(t_near);
            Some(PanelRay {
                origin: add(panel.camera_pos, scale(dir, t_near)),
                dir,
                max_t: (t_far - t_near).max(0.0),
                perspective: true,
            })
        }
        (CamProjection::Ortho, Some([x0, x1, y0, y1])) => {
            let cx = x0 + u_p * (x1 - x0);
            let cy = y0 + v_frame * (y1 - y0);
            let origin = add(
                panel.camera_pos,
                add(
                    scale(panel.right, cx),
                    add(scale(panel.up, cy), scale(panel.forward, panel.near)),
                ),
            );
            Some(PanelRay {
                origin,
                dir: panel.forward,
                max_t: (panel.far - panel.near).max(0.0),
                perspective: false,
            })
        }
        (CamProjection::Perspective, None) => {
            let fov_y = panel.fov_y_rad?;
            let ndc_x = 2.0 * u_p - 1.0;
            let ndc_y = 1.0 - 2.0 * v_p;
            let tan_y = (0.5 * fov_y).tan();
            let tan_x = tan_y * (rw / rh);
            let raw_dir = add(
                panel.forward,
                add(
                    scale(panel.right, ndc_x * tan_x),
                    scale(panel.up, ndc_y * tan_y),
                ),
            );
            let len = length(raw_dir);
            if !len.is_finite() || len <= 1e-12 {
                return None;
            }
            let dir = scale(raw_dir, 1.0 / len);
            let t_near = (panel.near * len).max(0.0);
            let t_far = (panel.far * len).max(t_near);
            Some(PanelRay {
                origin: add(panel.camera_pos, scale(dir, t_near)),
                dir,
                max_t: (t_far - t_near).max(0.0),
                perspective: true,
            })
        }
        (CamProjection::Ortho, None) => {
            let ortho_scale = panel.ortho_scale?;
            let ndc_x = 2.0 * u_p - 1.0;
            let ndc_y = 1.0 - 2.0 * v_p;
            let (half_w, half_h) = if rw >= rh {
                (0.5 * ortho_scale, 0.5 * ortho_scale * (rh / rw))
            } else {
                (0.5 * ortho_scale * (rw / rh), 0.5 * ortho_scale)
            };
            let origin = add(
                panel.camera_pos,
                add(
                    scale(panel.right, ndc_x * half_w),
                    add(
                        scale(panel.up, ndc_y * half_h),
                        scale(panel.forward, panel.near),
                    ),
                ),
            );
            Some(PanelRay {
                origin,
                dir: panel.forward,
                max_t: (panel.far - panel.near).max(0.0),
                perspective: false,
            })
        }
    }
}

#[inline]
fn ray_hits_aabb(origin: V3, dir: V3, max_t: f64, (lo, hi): (V3, V3)) -> bool {
    let mut tmin = 0.0f64;
    let mut tmax = max_t;
    for k in 0..3 {
        if dir[k].abs() < 1e-15 {
            if origin[k] < lo[k] || origin[k] > hi[k] {
                return false;
            }
        } else {
            let inv = 1.0 / dir[k];
            let mut t1 = (lo[k] - origin[k]) * inv;
            let mut t2 = (hi[k] - origin[k]) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}

struct CropReceipt {
    path: String,
    rect_px: [u32; 4],
    width: u32,
    height: u32,
    bytes: u64,
}

fn write_lasso_crop(
    src: &RgbaImage,
    poly_px: &[[f64; 2]],
    [min_x, min_y, max_x, max_y]: [f64; 4],
    margin: f64,
    out_path: &Path,
) -> Result<CropReceipt, CommandError> {
    let (img_w, img_h) = src.dimensions();
    let (w_f, h_f) = (f64::from(img_w), f64::from(img_h));
    let bx0 = min_x.clamp(0.0, w_f);
    let bx1 = max_x.clamp(0.0, w_f);
    let by0 = min_y.clamp(0.0, h_f);
    let by1 = max_y.clamp(0.0, h_f);
    let max_dim = (bx1 - bx0).max(by1 - by0).max(1.0);
    let pad = (margin * max_dim).max(MIN_CROP_MARGIN_PX);

    let cx0 = (bx0 - pad).floor().clamp(0.0, (img_w - 1) as f64) as u32;
    let cy0 = (by0 - pad).floor().clamp(0.0, (img_h - 1) as f64) as u32;
    let cx1 = (bx1 + pad).ceil().clamp(f64::from(cx0 + 1), w_f) as u32;
    let cy1 = (by1 + pad).ceil().clamp(f64::from(cy0 + 1), h_f) as u32;
    let cw = (cx1 - cx0).max(1);
    let ch = (cy1 - cy0).max(1);

    let mut crop = RgbaImage::from_fn(cw, ch, |x, y| *src.get_pixel(cx0 + x, cy0 + y));
    let local_poly: Vec<[f64; 2]> = poly_px
        .iter()
        .map(|&[x, y]| [x - f64::from(cx0), y - f64::from(cy0)])
        .collect();

    let mut crossings = Vec::with_capacity(local_poly.len());
    for y in 0..ch {
        let py = f64::from(y) + 0.5;
        crossings.clear();
        for i in 0..local_poly.len() {
            let a = local_poly[i];
            let b = local_poly[(i + 1) % local_poly.len()];
            if (a[1] > py) != (b[1] > py) {
                let x = a[0] + (py - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
                crossings.push(x);
            }
        }
        crossings.sort_by(|a, b| a.total_cmp(b));
        for x in 0..cw {
            let px = f64::from(x) + 0.5;
            let count = crossings.partition_point(|&cx| cx <= px);
            if count % 2 == 0 {
                let p = crop.get_pixel_mut(x, y);
                p[0] = ((u16::from(p[0]) * 199) / 255) as u8;
                p[1] = ((u16::from(p[1]) * 199) / 255) as u8;
                p[2] = ((u16::from(p[2]) * 199) / 255) as u8;
            }
        }
    }

    draw_polygon_stroke(&mut crop, &local_poly, 2.5, [12, 16, 22], 0.88);
    draw_polygon_stroke(&mut crop, &local_poly, 1.35, [0, 229, 255], 1.0);

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("Could not create crop directory '{}': {e}", parent.display()),
            )
            .with_hint("Check that the output directory is writable.")
        })?;
    }
    crop.save_with_format(out_path, image::ImageFormat::Png)
        .map_err(|e| {
            let _ = std::fs::remove_file(out_path);
            CommandError::new(
                ErrorCode::InternalError,
                format!("Could not write crop PNG '{}': {e}", out_path.display()),
            )
            .with_hint("Check that 'out_crop' is a writable file path.")
        })?;
    let bytes = std::fs::metadata(out_path).map_or(0, |m| m.len());
    let abs_out = if out_path.is_absolute() {
        out_path.to_path_buf()
    } else {
        std::path::absolute(out_path).unwrap_or_else(|_| out_path.to_path_buf())
    };
    Ok(CropReceipt {
        path: abs_out.to_string_lossy().into_owned(),
        rect_px: [cx0, cy0, cw, ch],
        width: cw,
        height: ch,
        bytes,
    })
}

fn draw_polygon_stroke(
    img: &mut RgbaImage,
    poly: &[[f64; 2]],
    radius: f64,
    rgb: [u8; 3],
    max_alpha: f64,
) {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return;
    }
    let pad = radius.ceil() + 1.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let x0 = (a[0].min(b[0]) - pad).floor().clamp(0.0, f64::from(w - 1)) as u32;
        let x1 = (a[0].max(b[0]) + pad).ceil().clamp(0.0, f64::from(w - 1)) as u32;
        let y0 = (a[1].min(b[1]) - pad).floor().clamp(0.0, f64::from(h - 1)) as u32;
        let y1 = (a[1].max(b[1]) + pad).ceil().clamp(0.0, f64::from(h - 1)) as u32;
        for y in y0..=y1 {
            let py = f64::from(y) + 0.5;
            for x in x0..=x1 {
                let px = f64::from(x) + 0.5;
                let d = point_to_segment_dist_sq([px, py], a, b).sqrt();
                if d < radius {
                    let coverage = ((radius - d).clamp(0.0, 1.0) * max_alpha).clamp(0.0, 1.0);
                    let cur = img.get_pixel(x, y).0;
                    let blend = |c_old: u8, c_new: u8| -> u8 {
                        (f64::from(c_old) * (1.0 - coverage) + f64::from(c_new) * coverage)
                            .round()
                            .clamp(0.0, 255.0) as u8
                    };
                    img.put_pixel(
                        x,
                        y,
                        Rgba([
                            blend(cur[0], rgb[0]),
                            blend(cur[1], rgb[1]),
                            blend(cur[2], rgb[2]),
                            cur[3].max((coverage * 255.0).round() as u8),
                        ]),
                    );
                }
            }
        }
    }
}

/// Core pure-Rust lasso evaluation against image dimensions (plus optional decoded RGBA for crop),
/// camera panels, and lazy solid surface BVHs.
pub fn evaluate_lasso(
    req: &LassoRequest,
    [img_w, img_h]: [u32; 2],
    rgba: Option<&RgbaImage>,
    cam_meta: &CamSidecar,
    eval_frame: i32,
    surfaces: &mut [LassoSurface],
    started: Instant,
) -> Result<Value, CommandError> {
    let (poly_px, poly_norm) = convert_region(&req.region, img_w, img_h)?;
    let bbox_px = bbox_2d(&poly_px);
    let bbox_norm = bbox_2d(&poly_norm);

    let (image_overlap, samples) = sample_polygon_pixels(&poly_px, bbox_px, img_w, img_h);

    let mut rays_cast = 0usize;
    let mut total_hits = 0usize;
    let mut obj_hits = vec![0usize; surfaces.len()];
    let mut panel_rays = vec![0usize; cam_meta.panels.len()];
    let mut panel_hits = vec![0usize; cam_meta.panels.len()];

    let mut sum_pos = [0.0f64; 3];
    let mut sum_normal = [0.0f64; 3];
    let mut bbox_min = [f64::INFINITY; 3];
    let mut bbox_max = [f64::NEG_INFINITY; 3];
    let mut nearest_key = (f64::INFINITY, f64::INFINITY);
    let mut nearest_pos = [0.0f64; 3];
    let mut nearest_normal = [0.0f64; 3];
    let mut hit_points: Vec<V3> = Vec::with_capacity(samples.len());

    for &[px, py] in &samples {
        let Some(p_idx) = find_panel_for_pixel(&cam_meta.panels, px, py) else {
            continue;
        };
        let panel = &cam_meta.panels[p_idx];
        let Some(ray) = panel_ray(panel, px, py) else {
            continue;
        };
        rays_cast += 1;
        panel_rays[p_idx] += 1;
        if ray.max_t <= 0.0 || surfaces.is_empty() {
            continue;
        }

        let mut best_t = ray.max_t;
        let mut winner = None;
        for (s_idx, surf) in surfaces.iter_mut().enumerate() {
            if !ray_hits_aabb(ray.origin, ray.dir, best_t, surf.bounds) {
                continue;
            }
            if let Some(hit) = surf.bvh_mut().raycast(ray.origin, ray.dir, best_t)
                && hit.t <= best_t
            {
                best_t = hit.t;
                winner = Some((s_idx, hit));
            }
        }

        if let Some((s_idx, hit)) = winner {
            total_hits += 1;
            obj_hits[s_idx] += 1;
            panel_hits[p_idx] += 1;
            sum_pos = add(sum_pos, hit.point);
            let oriented_n = if dot(hit.normal, ray.dir) > 0.0 {
                scale(hit.normal, -1.0)
            } else {
                hit.normal
            };
            sum_normal = add(sum_normal, oriented_n);
            for k in 0..3 {
                bbox_min[k] = bbox_min[k].min(hit.point[k]);
                bbox_max[k] = bbox_max[k].max(hit.point[k]);
            }
            let euclid = distance(hit.point, panel.camera_pos);
            let primary_dist = if ray.perspective {
                euclid
            } else {
                panel.near + hit.t
            };
            let key = (primary_dist, euclid);
            if key < nearest_key {
                nearest_key = key;
                nearest_pos = hit.point;
                nearest_normal = oriented_n;
            }
            hit_points.push(hit.point);
        }
    }

    let primary_panel: Option<String> = if total_hits > 0 {
        panel_hits
            .iter()
            .enumerate()
            .filter(|(_, h)| **h > 0)
            .max_by_key(|(idx, h)| (**h, std::cmp::Reverse(*idx)))
            .map(|(idx, _)| cam_meta.panels[idx].name.clone())
    } else {
        panel_rays
            .iter()
            .enumerate()
            .filter(|(_, r)| **r > 0)
            .max_by_key(|(idx, r)| (**r, std::cmp::Reverse(*idx)))
            .map(|(idx, _)| cam_meta.panels[idx].name.clone())
    };

    let mut panels_hit_idx: Vec<usize> = (0..cam_meta.panels.len())
        .filter(|&i| panel_hits[i] > 0)
        .collect();
    panels_hit_idx.sort_by(|&a, &b| panel_hits[b].cmp(&panel_hits[a]).then_with(|| a.cmp(&b)));
    let panels_hit: Vec<String> = panels_hit_idx
        .into_iter()
        .map(|i| cam_meta.panels[i].name.clone())
        .collect();

    let crop_receipt = if let (Some(out_crop), Some(src)) = (&req.out_crop, rgba)
        && image_overlap
    {
        Some(write_lasso_crop(
            src,
            &poly_px,
            bbox_px,
            req.margin,
            out_crop,
        )?)
    } else {
        None
    };

    let abs_image = if req.image.is_absolute() {
        req.image.clone()
    } else {
        std::path::absolute(&req.image).unwrap_or_else(|_| req.image.clone())
    };

    let mut ranked_objs: Vec<(usize, usize)> = obj_hits
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, c)| *c > 0)
        .collect();
    ranked_objs.sort_by(|&(ia, ca), &(ib, cb)| {
        cb.cmp(&ca)
            .then_with(|| surfaces[ia].name.cmp(&surfaces[ib].name))
    });

    let hit_objects_json: Vec<Value> = ranked_objs
        .iter()
        .map(|&(idx, count)| {
            let coverage_pct = (count as f64 / rays_cast.max(1) as f64) * 100.0;
            let hit_share_pct = (count as f64 / total_hits.max(1) as f64) * 100.0;
            json!({
                "name": surfaces[idx].name,
                "coverage_pct": r2(coverage_pct),
                "hit_share_pct": r2(hit_share_pct),
                "hit_count": count,
            })
        })
        .collect();

    let (hit, center_val, nearest_val, normal_val, bbox_val, radius, agent_prompt) =
        if total_hits > 0 {
            let inv = 1.0 / (total_hits as f64);
            let center = scale(sum_pos, inv);
            let avg_n_len = length(sum_normal);
            let normal = if avg_n_len > 1e-9 {
                scale(sum_normal, 1.0 / avg_n_len)
            } else {
                normalize(nearest_normal)
            };
            let max_rad = hit_points
                .iter()
                .map(|&p| distance(p, center))
                .fold(0.0f64, f64::max);

            let prompt = build_hit_prompt(
                req.note.as_deref(),
                primary_panel.as_deref(),
                eval_frame,
                &ranked_objs,
                surfaces,
                rays_cast,
                total_hits,
                center,
                nearest_pos,
                normal,
                (bbox_min, bbox_max),
                max_rad,
                crop_receipt.as_ref().map(|c| c.path.as_str()),
            );
            (
                true,
                vec3_json(center),
                vec3_json(nearest_pos),
                vec3_json(normal),
                json!({
                    "min": vec3_json(bbox_min),
                    "max": vec3_json(bbox_max),
                }),
                r6(max_rad),
                prompt,
            )
        } else {
            let prompt = build_miss_prompt(
                req.note.as_deref(),
                primary_panel.as_deref(),
                eval_frame,
                rays_cast,
                image_overlap,
                crop_receipt.as_ref().map(|c| c.path.as_str()),
            );
            (
                false,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                0.0,
                prompt,
            )
        };

    let elapsed_ms = r2(started.elapsed().as_secs_f64() * 1000.0);
    let mut out = json!({
        "hit": hit,
        "rays_cast": rays_cast,
        "hit_count": total_hits,
        "hit_objects": hit_objects_json,
        "center": center_val,
        "nearest": nearest_val,
        "normal": normal_val,
        "bbox": bbox_val,
        "radius": radius,
        "panel": primary_panel,
        "panels_hit": panels_hit,
        "frame": eval_frame,
        "image": abs_image.to_string_lossy(),
        "image_size": [img_w, img_h],
        "lasso_bbox_px": bbox_px.map(r2),
        "lasso_bbox_norm": bbox_norm.map(r6),
        "crop": match &crop_receipt {
            Some(c) => json!({
                "path": c.path,
                "rect_px": c.rect_px,
                "width": c.width,
                "height": c.height,
                "bytes": c.bytes,
            }),
            None => Value::Null,
        },
        "agent_prompt": agent_prompt,
        "elapsed_ms": elapsed_ms,
    });
    if let Some(note) = &req.note {
        out["note"] = json!(note);
    }
    if let Some(c) = &crop_receipt {
        out["out_path"] = json!(c.path);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn build_hit_prompt(
    note: Option<&str>,
    panel: Option<&str>,
    frame: i32,
    ranked_objs: &[(usize, usize)],
    surfaces: &[LassoSurface],
    rays_cast: usize,
    total_hits: usize,
    center: V3,
    nearest: V3,
    normal: V3,
    (bmin, bmax): (V3, V3),
    radius: f64,
    crop_path: Option<&str>,
) -> String {
    let mut lines = Vec::with_capacity(10);
    lines.push("[Lasso 3D Target]".to_owned());
    if let Some(n) = note.filter(|s| !s.trim().is_empty()) {
        lines.push(format!("Note: {}", n.trim()));
    }
    lines.push(format!(
        "Panel: {} (frame {frame})",
        panel.unwrap_or("Camera")
    ));
    let obj_summary: Vec<String> = ranked_objs
        .iter()
        .take(5)
        .map(|&(idx, count)| {
            let cov = (count as f64 / rays_cast.max(1) as f64) * 100.0;
            let share = (count as f64 / total_hits.max(1) as f64) * 100.0;
            format!(
                "{} ({cov:.1}% of lasso rays, {share:.1}% hit share)",
                surfaces[idx].name
            )
        })
        .collect();
    lines.push(format!("Objects: {}", obj_summary.join(", ")));
    lines.push(format!(
        "Surface Hit Center: [{:.4}, {:.4}, {:.4}] m",
        center[0], center[1], center[2]
    ));
    lines.push(format!(
        "Nearest Surface Hit: [{:.4}, {:.4}, {:.4}] m",
        nearest[0], nearest[1], nearest[2]
    ));
    lines.push(format!(
        "Surface Normal: [{:.4}, {:.4}, {:.4}]",
        normal[0], normal[1], normal[2]
    ));
    lines.push(format!(
        "Surface Hit BBox: min [{:.4}, {:.4}, {:.4}] .. max [{:.4}, {:.4}, {:.4}] m",
        bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]
    ));
    lines.push(format!(
        "Surface Hit Radius: {:.4} m ({:.1} mm)",
        radius,
        radius * 1000.0
    ));
    if let Some(cp) = crop_path {
        lines.push(format!("Crop: {cp}"));
    }
    lines.join("\n")
}

fn build_miss_prompt(
    note: Option<&str>,
    panel: Option<&str>,
    frame: i32,
    rays_cast: usize,
    image_overlap: bool,
    crop_path: Option<&str>,
) -> String {
    let mut lines = Vec::with_capacity(6);
    lines.push("[Lasso 3D Target]".to_owned());
    if let Some(n) = note.filter(|s| !s.trim().is_empty()) {
        lines.push(format!("Note: {}", n.trim()));
    }
    lines.push(format!(
        "Panel: {} (frame {frame})",
        panel.unwrap_or("none")
    ));
    if !image_overlap {
        lines.push("Hits: 0 geometry hits (lasso region is outside image bounds)".to_owned());
    } else {
        lines.push(format!(
            "Hits: 0 geometry hits (0 / {rays_cast} rays hit renderable surfaces)"
        ));
    }
    if let Some(cp) = crop_path {
        lines.push(format!("Crop: {cp}"));
    }
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// Fast zero-copy BSG1 MeshView + frustum-culled solid surface extraction
// ---------------------------------------------------------------------------

const NODE_DO_OUTPUT: i64 = 1 << 6;
const NODE_MUTED: i64 = 1 << 9;
const NODE_LINK_MUTED: i64 = 1 << 4;
const COLLECTION_HIDE_RENDER: i64 = 1 << 3;
const LAYER_COLLECTION_EXCLUDE: i64 = 1 << 4;

fn volume_only_material(file: &Blend<'_>, material: u64) -> bool {
    let Some(tree) = file.get(material).and_then(|ma| ma.follow("nodetree")) else {
        return false;
    };
    let mut outputs = tree
        .list("nodes")
        .filter(|node| node.string("idname") == "ShaderNodeOutputMaterial");
    let first = outputs.next();
    let active = first
        .into_iter()
        .chain(outputs)
        .find(|node| node.int("flag") & NODE_DO_OUTPUT != 0);
    let Some(out) = active.or(first).filter(|n| n.int("flag") & NODE_MUTED == 0) else {
        return false;
    };
    let mut volume = false;
    for link in tree.list("links") {
        if link.int("flag") & NODE_LINK_MUTED != 0 || link.ptr("tonode") != out.old() {
            continue;
        }
        match link
            .follow("tosock")
            .map(|socket| socket.string("identifier"))
        {
            Some("Surface") => return false,
            Some("Volume") => volume = true,
            _ => {}
        }
    }
    volume
}

fn evaluated_id(namespace: &Id, domain: &[u8], address: u64) -> Id {
    let mut hasher = blake3::Hasher::new();
    hasher
        .update(namespace)
        .update(domain)
        .update(&address.to_le_bytes());
    let mut id = [0; 16];
    id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
    id
}

fn snapshot_entity_name<'a>(snapshot: &'a Snapshot, entity: &Entity) -> Option<&'a str> {
    let bytes = snapshot.bytes(entity.name)?;
    let length = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
    let text = bytes.get(8..)?;
    (length == text.len())
        .then(|| std::str::from_utf8(text).ok())
        .flatten()
}

fn mat4_of_blend(m: &ba_data_abi::blend::scene::Mat4) -> M4 {
    let mut out = identity();
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = f64::from(m[c][r]);
        }
    }
    out
}

fn determinant_3x3(m: &M4) -> f64 {
    dot(column(m, 0), cross(column(m, 1), column(m, 2)))
}

fn unit_axes_3x3(m: &M4) -> bool {
    (0..3).all(|r| (0..3).all(|c| m[r][c] == if r == c { 1.0 } else { 0.0 }))
}

const ZERO_SCALE: M4 = [[0.0; 4], [0.0; 4], [0.0; 4], [0.0, 0.0, 0.0, 1.0]];

fn entity_world_matrix(
    transform: &Affine,
    visibility: u32,
    flags: u32,
    file: &Blend<'_>,
    object_old: u64,
) -> M4 {
    let matrix = from_affine(transform);
    if visibility != 0 || flags & Entity::AUTHORED_HIDDEN != 0 || !unit_axes_3x3(&matrix) {
        return matrix;
    }
    if let Some(obj) = file.object(object_old) {
        let authored = mat4_of_blend(&obj.matrix_world);
        if determinant_3x3(&authored) == 0.0 {
            return with_translation(&authored, translation(&matrix));
        }
        if file.object_world(object_old).is_some() {
            return matrix;
        }
    }
    with_translation(&ZERO_SCALE, translation(&matrix))
}

fn scene_members(scene: Option<BlendValue<'_>>) -> Option<HashSet<u64>> {
    let scene = scene?;
    let mut out = HashSet::new();
    if scene.field("master_collection").is_none() {
        scene.field("base")?;
        out.extend(scene.list("base").map(|base| base.ptr("object")));
    } else {
        let mut pending = vec![scene.follow("master_collection")?];
        let mut visited = HashSet::new();
        while let Some(collection) = pending.pop() {
            if !visited.insert(collection.old()) {
                continue;
            }
            if collection.ty() != "Collection" {
                return None;
            }
            out.extend(collection.list("gobject").map(|link| link.ptr("ob")));
            for child in collection.list("children") {
                pending.push(child.follow("collection")?);
            }
        }
    }
    (!out.contains(&0)).then_some(out)
}

fn render_enabled_objects(engine: &NativeEngine) -> Option<HashSet<u64>> {
    let scene_val = engine
        .active_scene()
        .ok()
        .and_then(|s| engine.value(s).ok())?;
    let master = scene_val.ptr("master_collection");
    let layer = engine.value(engine.view_layer().ok()?).ok()?;
    let mut enabled = HashSet::new();
    let mut seen = HashSet::new();
    let mut pending: Vec<_> = layer
        .list("layer_collections")
        .map(|node| (node, false))
        .collect();
    while let Some((node, restricted)) = pending.pop() {
        if !seen.insert(node.old()) {
            continue;
        }
        let Some(collection) = node.follow("collection") else {
            continue;
        };
        let restricted = restricted
            || (collection.old() != master && collection.int("flag") & COLLECTION_HIDE_RENDER != 0);
        if !restricted && node.int("flag") & LAYER_COLLECTION_EXCLUDE == 0 {
            enabled.extend(collection.list("gobject").map(|member| member.ptr("ob")));
        }
        pending.extend(
            node.list("layer_collections")
                .map(|child| (child, restricted)),
        );
    }
    Some(enabled)
}

#[inline]
fn decode_pos_le(raw: &[u8; 12]) -> [f32; 3] {
    [
        f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
        f32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        f32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
    ]
}

#[inline]
fn decode_tri_le(raw: &[u8; 12]) -> [u32; 3] {
    [
        u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
        u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
    ]
}

/// Extract camera-visible solid [`LassoSurface`] entries directly from BSG1 `MeshView` slabs,
/// skipping normal/UV allocation and pre-culling objects and triangles against `frustums`.
pub fn surfaces_from_engine_culled(
    engine: &NativeEngine,
    objects: Option<&[String]>,
    exclude: Option<&[String]>,
    frustums: &FrustumFilter,
) -> Result<Vec<LassoSurface>, CommandError> {
    if let Some(fs) = frustums
        && fs.is_empty()
    {
        return Ok(Vec::new());
    }
    let include_set: Option<HashSet<&str>> =
        objects.map(|list| list.iter().map(String::as_str).collect());
    let exclude_set: HashSet<&str> = exclude
        .map(|list| list.iter().map(String::as_str).collect())
        .unwrap_or_default();

    let file = engine.document();
    let active_sc = engine
        .active_scene()
        .ok()
        .and_then(|s| engine.value(s).ok());
    let members = scene_members(active_sc);
    let render_enabled = render_enabled_objects(engine);

    let mut best_obj: HashMap<String, ((bool, bool), ba_data_abi::blend::scene::Object)> = HashMap::new();
    for ob in file.objects() {
        let rank = (
            members.as_ref().is_some_and(|m| !m.contains(&ob.old)),
            file.get(ob.old).is_some_and(|v| v.ptr("id.lib") != 0),
        );
        match best_obj.get(&ob.name) {
            Some((held_rank, _)) if *held_rank <= rank => {}
            _ => {
                best_obj.insert(ob.name.clone(), (rank, ob));
            }
        }
    }

    let snapshot = engine.snapshot();
    let hazy_addrs: Vec<u64> = file
        .ids("MA")
        .map(|ma| ma.old())
        .filter(|&ma| volume_only_material(file, ma))
        .collect();
    let namespace = evaluated_id(&snapshot.root_record().document_id, b"import", 0);
    let proven = !hazy_addrs.is_empty()
        && file.ids("OB").any(|ob| {
            snapshot
                .entity(evaluated_id(&namespace, b"OB", ob.old()))
                .is_some()
        });
    let hazy_ids: HashSet<Id> = if proven {
        hazy_addrs
            .iter()
            .map(|&ma| evaluated_id(&namespace, b"MA", ma))
            .collect()
    } else {
        HashSet::new()
    };

    // Collect mesh entities; only invoke engine.object_entity_id when multiple BSG1 entities
    // share the same object name (e.g. collection instancing).
    let all_entities: Vec<Entity> = crate::scene::entities(&snapshot)
        .filter(|e| e.geometry != [0; 16])
        .collect();
    let mut name_counts: HashMap<&str, usize> = HashMap::with_capacity(all_entities.len());
    for ent in &all_entities {
        if let Some(name) = snapshot_entity_name(&snapshot, ent) {
            *name_counts.entry(name).or_default() += 1;
        }
    }

    let mut seen = HashSet::new();
    let mut out = Vec::new();

    for entity in all_entities {
        let Some(name) = snapshot_entity_name(&snapshot, &entity) else {
            continue;
        };
        if include_set.as_ref().is_some_and(|set| !set.contains(name))
            || exclude_set.contains(name)
        {
            continue;
        }
        let Some((_, obj)) = best_obj.get(name) else {
            continue;
        };
        let in_scene = members.as_ref().is_none_or(|m| m.contains(&obj.old));
        let renders = in_scene
            && !obj.hide_render
            && render_enabled
                .as_ref()
                .is_none_or(|en| en.contains(&obj.old));
        if !renders || obj.hide_camera {
            continue;
        }
        if name_counts.get(name).copied().unwrap_or(0) > 1
            && !engine
                .object_entity_id(name)
                .is_none_or(|direct| direct == entity.id)
        {
            continue;
        }
        let Some(view) = snapshot.mesh_view(entity.geometry) else {
            continue;
        };
        if view.positions.is_empty() || view.indices.is_empty() || !seen.insert(name.to_owned()) {
            continue;
        }

        let matrix_world =
            entity_world_matrix(&entity.transform, entity.visibility, entity.flags, file, obj.old);

        // Compute conservative world AABB from local vertex min/max in one pass over raw LE f32s
        // without allocating or matrix-multiplying vertices of objects outside the lasso frustum!
        let mut lmin = [f32::INFINITY; 3];
        let mut lmax = [f32::NEG_INFINITY; 3];
        let mut any_finite = false;
        for raw_p in view.positions {
            let p = decode_pos_le(raw_p);
            if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                any_finite = true;
                for k in 0..3 {
                    lmin[k] = lmin[k].min(p[k]);
                    lmax[k] = lmax[k].max(p[k]);
                }
            }
        }
        if !any_finite {
            continue;
        }
        let corners = box_corners(v3(lmin), v3(lmax)).map(|c| transform_point(&matrix_world, c));
        let mut wmin = [f64::INFINITY; 3];
        let mut wmax = [f64::NEG_INFINITY; 3];
        for c in &corners {
            for k in 0..3 {
                wmin[k] = wmin[k].min(c[k]);
                wmax[k] = wmax[k].max(c[k]);
            }
        }
        let world_aabb = (wmin, wmax);
        if let Some(fs) = frustums
            && !fs.iter().any(|f| f.overlaps_aabb(world_aabb))
        {
            continue;
        }

        // Object AABB intersects the lasso frustum: transform vertices and filter triangles
        // against haze materials and the 6-plane lasso frustum!
        let haze_slots: Vec<bool> = if hazy_addrs.is_empty() {
            Vec::new()
        } else {
            let overridden = (entity.override_slots != NULL)
                .then(|| snapshot.bytes(entity.override_slots))
                .flatten();
            let slots: Vec<Id> = match overridden {
                Some(bytes) => bytes.as_chunks::<16>().0.to_vec(),
                None => view.slots.to_vec(),
            };
            if proven {
                slots.iter().map(|id| hazy_ids.contains(id)).collect()
            } else if obj.material_slots.len() == slots.len() {
                obj.material_slots
                    .iter()
                    .map(|s| hazy_addrs.contains(&s.material))
                    .collect()
            } else {
                Vec::new()
            }
        };
        let has_haze = haze_slots.contains(&true);

        let positions: Vec<V3> = view
            .positions
            .iter()
            .map(|raw| transform_point(&matrix_world, v3(decode_pos_le(raw))))
            .collect();
        let n_pos = positions.len();

        let mut kept_tris: Vec<[u32; 3]> = Vec::new();
        let mut tight_min = [f64::INFINITY; 3];
        let mut tight_max = [f64::NEG_INFINITY; 3];

        for (t_idx, raw_tri) in view.indices.iter().enumerate() {
            if has_haze {
                let slot = view
                    .tri_material
                    .get(t_idx)
                    .map(|b| u32::from_le_bytes(*b))
                    .unwrap_or(0);
                if usize::try_from(slot)
                    .ok()
                    .and_then(|s| haze_slots.get(s))
                    .copied()
                    .unwrap_or(false)
                {
                    continue;
                }
            }
            let tri = decode_tri_le(raw_tri);
            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if ia >= n_pos || ib >= n_pos || ic >= n_pos {
                continue;
            }
            let (pa, pb, pc) = (positions[ia], positions[ib], positions[ic]);
            if let Some(fs) = frustums
                && !fs.iter().any(|f| f.overlaps_tri(pa, pb, pc))
            {
                continue;
            }
            for p in [pa, pb, pc] {
                for k in 0..3 {
                    tight_min[k] = tight_min[k].min(p[k]);
                    tight_max[k] = tight_max[k].max(p[k]);
                }
            }
            kept_tris.push(tri);
        }
        if kept_tris.is_empty() {
            continue;
        }
        let bounds = (tight_min, tight_max);
        let obj_name = name.to_owned();
        if let Some(ls) = LassoSurface::lazy(obj_name, bounds, move || {
            TriBvh::build(&positions, &kept_tris)
        }) {
            out.push(ls);
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

/// Extract all camera-visible solid [`LassoSurface`] entries without frustum culling.
pub fn surfaces_from_engine(
    engine: &NativeEngine,
    objects: Option<&[String]>,
    exclude: Option<&[String]>,
) -> Result<Vec<LassoSurface>, CommandError> {
    surfaces_from_engine_culled(engine, objects, exclude, &None)
}

/// Run `spatial.lasso` standalone (used by `ba-cli` when a `.blend` path or `cam_meta.scene_path`
/// or `ba-core` session checkpoint is available).
pub fn run_standalone_lasso(
    params: &Value,
    session_blend_fallback: Option<&Path>,
) -> Result<Value, CommandError> {
    let started = Instant::now();
    let image_str = params
        .get("image")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            invalid(
                "Parameter 'image' is required",
                "Pass the rendered PNG path in 'image'.",
            )
        })?;
    let image_path = PathBuf::from(image_str);
    let region = parse_region_params(params)?;
    let margin = parse_margin(params.get("margin"))?;
    let frame_param = match params.get("frame") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| {
                    invalid(
                        "Parameter 'frame' must be an i32 integer",
                        "Pass 'frame' as an integer.",
                    )
                })?,
        ),
    };
    let out_crop = params
        .get("out_crop")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let note = params
        .get("note")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let objects = parse_opt_str_list(params, "objects")?;
    let exclude = parse_opt_str_list(params, "exclude")?;

    let (img_dims, rgba) = load_lasso_image_or_dims(&image_path, out_crop.is_some())?;
    let (poly_px, _) = convert_region(&region, img_dims[0], img_dims[1])?;
    let bbox_px = bbox_2d(&poly_px);
    let cam_meta = resolve_cam_meta(&image_path, params.get("cam_meta"), img_dims)?;
    let frustums = build_frustum_filter(&cam_meta.panels, bbox_px);

    let explicit_scene = params
        .get("scene")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);

    let open_blend = |p: &Path| -> Result<NativeEngine, CommandError> {
        NativeEngine::open(p).map_err(|e| {
            CommandError::new(
                ErrorCode::BlenderError,
                format!("Could not open scene '{}': {e}", p.display()),
            )
        })
    };
    let mut engine = if let Some(sc) = explicit_scene {
        if !sc.exists() {
            return Err(not_found(
                format!("Scene file '{}' not found", sc.display()),
                "Pass an existing .blend file path in 'scene'.",
            ));
        }
        open_blend(&sc)?
    } else if let Some(session_path) = session_blend_fallback {
        let session_eng = open_blend(session_path)?;
        let has_meshes = session_eng.document().ids("OB").any(|ob| ob.int("type") == 1);
        if has_meshes {
            session_eng
        } else if let Some(meta_scene) = cam_meta.scene_path.as_deref().map(Path::new)
            && meta_scene.is_file()
        {
            open_blend(meta_scene)?
        } else {
            session_eng
        }
    } else if let Some(meta_scene) = cam_meta.scene_path.as_deref().map(Path::new)
        && meta_scene.is_file()
    {
        open_blend(meta_scene)?
    } else {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "No scene geometry available for spatial.lasso (no active session and no 'scene' or cam_meta.scene_path on disk)",
        )
        .with_hint("Pass --scene /path/to/scene.blend, save the scene before rendering so <image>.cam.json records scene_path, or run within an active session."));
    };

    let eval_frame = frame_param.unwrap_or(cam_meta.frame);
    if engine.frame() != eval_frame {
        engine.frame_set(eval_frame).map_err(|e| {
            CommandError::new(
                ErrorCode::BlenderError,
                format!("Could not seek frame {eval_frame}: {e}"),
            )
        })?;
    }
    let mut surfaces =
        surfaces_from_engine_culled(&engine, objects.as_deref(), exclude.as_deref(), &frustums)?;
    let req = LassoRequest {
        image: image_path,
        region,
        cam_meta: params.get("cam_meta").cloned(),
        frame: frame_param,
        out_crop,
        margin,
        note,
    };
    evaluate_lasso(
        &req,
        img_dims,
        rgba.as_ref(),
        &cam_meta,
        eval_frame,
        &mut surfaces,
        started,
    )
}

fn parse_opt_str_list(params: &Value, key: &str) -> Result<Option<Vec<String>>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| {
                invalid(
                    format!("Parameter '{key}' must be an array of object names"),
                    format!("Pass '{key}' as an array of strings."),
                )
            })?;
            let mut out = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                let s = item.as_str().filter(|s| !s.is_empty()).ok_or_else(|| {
                    invalid(
                        format!("{key}[{i}] must be a non-empty string"),
                        format!("Pass non-empty object names in '{key}'."),
                    )
                })?;
                out.push(s.to_owned());
            }
            Ok(Some(out))
        }
    }
}