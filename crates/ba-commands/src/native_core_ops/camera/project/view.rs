//! The camera a frame is projected through and where objects land in its frame.
//!
//! Frame coordinates run 0..1 from the bottom-left corner, like
//! `bpy_extras.object_utils.world_to_camera_view`; values outside are off-frame.

use crate::native_core_ops::geom::math::{
    M4, V3, add, box_corners, column, identity, invert, lerp, normalize, normalized_axes, scale,
    sub, transform_point, translation, with_translation,
};
use crate::native_core_ops::geom::{CameraView, SensorFit};
use crate::native_core_ops::support::{invalid_state, round};
use ba_core::engine_abi::CommandError;
use serde_json::{Map, Value, json};
use std::sync::Arc;

pub(crate) const EPS: f64 = 1e-9;

/// Five decimals, as results report numbers; a non-finite value becomes zero.
pub(crate) fn r5(x: f64) -> f64 {
    if x.is_finite() { round(x, 5) } else { 0.0 }
}

pub(crate) fn rounded(values: impl IntoIterator<Item = f64>) -> Value {
    Value::Array(values.into_iter().map(|x| json!(r5(x))).collect())
}

/// A camera as it projects: its pose, optics and view plane.
#[derive(Clone)]
pub(crate) struct Camera {
    pub(crate) matrix: M4,
    pub(crate) view: M4,
    pub(crate) kind: String,
    pub(crate) lens: f64,
    pub(crate) ortho_scale: f64,
    pub(crate) clip_start: f64,
    pub(crate) clip_end: f64,
    /// View plane at depth 1 (perspective) or in scene units (orthographic): xmin, xmax,
    /// ymin, ymax.
    pub(crate) plane: [f64; 4],
}

impl Camera {
    pub(crate) fn of(view: &CameraView) -> Self {
        Camera {
            matrix: view.matrix_world,
            view: view.view,
            kind: view.kind.clone(),
            lens: view.lens_mm,
            ortho_scale: view.ortho_scale,
            clip_start: view.clip_start,
            clip_end: view.clip_end,
            plane: view.view_plane(),
        }
    }

    pub(crate) fn perspective(&self) -> bool {
        self.kind != "ORTHO"
    }

    pub(crate) fn location(&self) -> V3 {
        translation(&self.matrix)
    }

    pub(crate) fn forward(&self) -> V3 {
        scale(normalize(column(&self.matrix, 2)), -1.0)
    }

    /// Frame coordinates of a camera-space ratio: x/depth and y/depth for perspective
    /// cameras, x and y for orthographic ones.
    pub(crate) fn to_frame(&self, rx: f64, ry: f64) -> (f64, f64) {
        let [x0, x1, y0, y1] = self.plane;
        ((rx - x0) / (x1 - x0), (ry - y0) / (y1 - y0))
    }

    /// The same camera moved to `location` (rotation and scale unchanged).
    pub(crate) fn moved_to(&self, location: V3) -> Camera {
        let matrix = with_translation(&self.matrix, location);
        Camera {
            view: invert(&normalized_axes(&matrix)).unwrap_or_else(identity),
            matrix,
            ..self.clone()
        }
    }

    /// The same camera with every projected offset from the principal point scaled by `k`:
    /// focal length times k (perspective) or ortho_scale divided by k (orthographic).
    pub(crate) fn zoomed(&self, k: f64) -> Camera {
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

    /// Only perspective and orthographic cameras project to a flat frame, and only one
    /// with a frame of some size, optics a camera can have (a camera outside the scene is
    /// read as the file stores it), a clip range and a world matrix that can be inverted
    /// projects at all.
    pub(crate) fn check_flat(&self, name: &str) -> Result<(), CommandError> {
        if self.kind != "PERSP" && self.kind != "ORTHO" {
            return Err(invalid_state(format!(
                "Camera '{name}' is {}; only PERSP and ORTHO cameras project to a flat frame",
                self.kind
            ))
            .with_hint("Use another camera object."));
        }
        let [x0, x1, y0, y1] = self.plane;
        let framed = self.plane.iter().all(|x| x.is_finite()) && x1 > x0 && y1 > y0;
        // A pinhole sees nothing at or behind itself; an orthographic view has none.
        let optics = if self.perspective() {
            self.lens.is_finite() && self.lens > 0.0 && self.clip_start > 0.0
        } else {
            self.ortho_scale.is_finite() && self.ortho_scale > 0.0
        };
        let clipped = self.clip_start.is_finite()
            && self.clip_end.is_finite()
            && self.clip_end > self.clip_start;
        if !(framed && optics && clipped) {
            return Err(invalid_state(format!(
                "Camera '{name}' has no frame to project to: its lens, sensor, orthographic scale or clip range is zero, negative, reversed or not a number"
            ))
            .with_hint("Set the camera data's lens, sensor size, ortho_scale and clip range."));
        }
        if invert(&normalized_axes(&self.matrix)).is_none() {
            return Err(invalid_state(format!(
                "Camera '{name}' has a singular world matrix (zero scale)"
            ))
            .with_hint("Give the camera object, and what parents it, a scale other than zero."));
        }
        Ok(())
    }
}

/// What the projection used of the camera, by bpy's names: its type, lens or ortho_scale, the
/// fitted sensor side, shift and clip range, and matrix_world (row-major).
pub(crate) fn camera_info(view: &CameraView) -> Value {
    let ortho = view.kind == "ORTHO";
    let vertical = view.sensor_fit == SensorFit::Vertical;
    let mut info = Map::new();
    info.insert("type".into(), json!(view.kind));
    if ortho {
        info.insert("ortho_scale".into(), json!(r5(view.ortho_scale)));
    } else {
        info.insert("lens".into(), json!(r5(view.lens_mm)));
    }
    info.insert("sensor_fit".into(), json!(view.sensor_fit.as_str()));
    if vertical {
        info.insert("sensor_height".into(), json!(r5(view.sensor_y_mm)));
    } else {
        info.insert("sensor_width".into(), json!(r5(view.sensor_x_mm)));
    }
    for (key, value) in [
        ("shift_x", view.shift_x),
        ("shift_y", view.shift_y),
        ("clip_start", view.clip_start),
        ("clip_end", view.clip_end),
    ] {
        info.insert(key.into(), json!(r5(value)));
    }
    let rows: Vec<Value> = view
        .matrix_world
        .iter()
        .map(|row| rounded(row.iter().copied()))
        .collect();
    info.insert("matrix_world".into(), Value::Array(rows));
    Value::Object(info)
}

/// The evaluated vertices and triangles of an object, in world space.
pub(crate) struct Mesh {
    pub(crate) positions: Vec<V3>,
    pub(crate) triangles: Vec<[u32; 3]>,
}

/// An object as a frame sees it.
pub(crate) struct Obj {
    pub(crate) name: String,
    pub(crate) kind: String,
    pub(crate) matrix: M4,
    /// Object-space bounds.
    pub(crate) bbox: Option<(V3, V3)>,
    /// Present when the request measures the evaluated mesh.
    pub(crate) mesh: Option<Arc<Mesh>>,
}

impl Obj {
    /// World-space bounding-box corners, or the origin for objects without bounds.
    pub(crate) fn corners(&self) -> Vec<V3> {
        match self.bbox {
            Some((lo, hi)) => box_corners(lo, hi)
                .iter()
                .map(|c| transform_point(&self.matrix, *c))
                .collect(),
            None => vec![translation(&self.matrix)],
        }
    }
}

/// The 12 edges of a box from `box_corners` (corner indices differing in one bit).
const BOX_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (0, 2),
    (0, 4),
    (1, 3),
    (1, 5),
    (2, 3),
    (2, 6),
    (3, 7),
    (4, 5),
    (4, 6),
    (5, 7),
    (6, 7),
];

/// Where a set of world points lands in a camera frame.
pub(crate) struct Projection {
    /// u0, v0, u1, v1 in frame units; None when nothing is in front of the near plane.
    pub(crate) bounds: Option<[f64; 4]>,
    /// The camera's view plane when it is a perspective one.
    persp_plane: Option<[f64; 4]>,
    pub(crate) depth: Option<(f64, f64)>,
    pub(crate) behind: bool,
    pub(crate) near_clipped: bool,
    far_clipped: bool,
    beyond_far: bool,
}

pub(crate) fn widen(range: &mut Option<(f64, f64)>, lo: f64, hi: f64) {
    *range = Some(match *range {
        Some((a, b)) => (a.min(lo), b.max(hi)),
        None => (lo, hi),
    });
}

pub(crate) fn union_bounds(into: &mut Option<[f64; 4]>, b: [f64; 4]) {
    *into = Some(match *into {
        Some(u) => [
            u[0].min(b[0]),
            u[1].min(b[1]),
            u[2].max(b[2]),
            u[3].max(b[3]),
        ],
        None => b,
    });
}

impl Projection {
    pub(crate) fn behind_camera() -> Self {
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
    /// without bound near the camera, so its share is taken over view angles instead.
    pub(crate) fn visible_fraction(&self) -> f64 {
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
    pub(crate) fn coverage(&self) -> f64 {
        match self.bounds {
            Some([u0, v0, u1, v1]) if !self.beyond_far => {
                (u1.min(1.0) - u0.max(0.0)).max(0.0) * (v1.min(1.0) - v0.max(0.0)).max(0.0)
            }
            _ => 0.0,
        }
    }

    pub(crate) fn cropped(&self) -> Vec<&'static str> {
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
    pub(crate) fn near_bounds_unbounded(&self) -> bool {
        self.near_clipped && self.persp_plane.is_some()
    }

    pub(crate) fn clipped(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.near_clipped {
            out.push("near");
        }
        if self.far_clipped {
            out.push("far");
        }
        out
    }

    /// One projection for several: the union of the in-front extents, behind or past clip_end
    /// only when every part is.
    pub(crate) fn union(cam: &Camera, parts: &[Projection]) -> Projection {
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
                union_bounds(&mut out.bounds, b);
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

fn finite(p: &V3) -> bool {
    p.iter().all(|x| x.is_finite())
}

/// Project world points; `edges` (index pairs) are clipped against the near plane so a box
/// crossing it keeps its in-front part instead of projecting through the camera. A point
/// that is not a number is nowhere: it and the edges to it are left out.
fn project_points(cam: &Camera, world: &[V3], edges: &[(usize, usize)]) -> Projection {
    let near = cam.clip_start;
    let local: Vec<V3> = world
        .iter()
        .map(|p| transform_point(&cam.view, *p))
        .collect();
    let mut front: Vec<V3> = local
        .iter()
        .copied()
        .filter(|c| finite(c) && -c[2] >= near)
        .collect();
    let behind_count = local.iter().filter(|c| finite(c) && -c[2] < near).count();
    if behind_count > 0 && !front.is_empty() {
        for &(a, b) in edges {
            let (pa, pb) = (local[a], local[b]);
            let (da, db) = (-pa[2], -pb[2]);
            if finite(&pa) && finite(&pb) && (da >= near) != (db >= near) {
                let t = (near - da) / (db - da);
                front.push(add(pa, scale(sub(pb, pa), t)));
            }
        }
    }
    let mut bounds = None;
    let mut depth = None;
    for c in &front {
        let d = -c[2];
        let (rx, ry) = if cam.perspective() {
            (c[0] / d, c[1] / d)
        } else {
            (c[0], c[1])
        };
        let (u, v) = cam.to_frame(rx, ry);
        if u.is_finite() && v.is_finite() {
            union_bounds(&mut bounds, [u, v, u, v]);
            widen(&mut depth, d, d);
        }
    }
    let Some((dmin, dmax)) = depth else {
        return Projection::behind_camera();
    };
    Projection {
        bounds,
        persp_plane: cam.perspective().then_some(cam.plane),
        depth,
        behind: false,
        near_clipped: behind_count > 0,
        far_clipped: dmax > cam.clip_end,
        beyond_far: dmin > cam.clip_end,
    }
}

/// Project evaluated mesh vertices. A perspective camera sees the vertices in front of its
/// near plane, plus where triangle edges cross that plane, so geometry passing under or
/// beside the camera keeps its in-front extent; an orthographic one sees every vertex. A
/// vertex that is not a number is nowhere: it and the edges to it are left out.
fn project_mesh(cam: &Camera, mesh: &Mesh) -> Projection {
    let perspective = cam.perspective();
    let near = cam.clip_start;
    let local: Vec<V3> = mesh
        .positions
        .iter()
        .map(|p| transform_point(&cam.view, *p))
        .collect();
    // Camera-space extent: x and y as view ratios, z as depth.
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    // Whether the point was taken into the extent.
    let mut take = |q: V3| {
        let taken = finite(&q);
        if taken {
            for i in 0..3 {
                lo[i] = lo[i].min(q[i]);
                hi[i] = hi[i].max(q[i]);
            }
        }
        taken
    };
    let (mut front, mut behind) = (0usize, 0usize);
    for c in local.iter().filter(|c| finite(c)) {
        let depth = -c[2];
        if perspective && depth < near {
            behind += 1;
            continue;
        }
        front += usize::from(take(if perspective {
            [c[0] / depth, c[1] / depth, depth]
        } else {
            [c[0], c[1], depth]
        }));
    }
    if front == 0 {
        return Projection::behind_camera();
    }
    if behind > 0 {
        for tri in &mesh.triangles {
            for k in 0..3 {
                let (Some(&a), Some(&b)) = (
                    local.get(tri[k] as usize),
                    local.get(tri[(k + 1) % 3] as usize),
                ) else {
                    continue;
                };
                let (da, db) = (-a[2], -b[2]);
                if !(finite(&a) && finite(&b)) || (da < near) == (db < near) {
                    continue;
                }
                let c = lerp(a, b, (near - da) / (db - da));
                take([c[0] / near, c[1] / near, near]);
            }
        }
    }
    let (u0, v0) = cam.to_frame(lo[0], lo[1]);
    let (u1, v1) = cam.to_frame(hi[0], hi[1]);
    if ![u0, v0, u1, v1].iter().all(|x| x.is_finite()) {
        return Projection::behind_camera();
    }
    Projection {
        bounds: Some([u0, v0, u1, v1]),
        persp_plane: perspective.then_some(cam.plane),
        depth: Some((lo[2], hi[2])),
        behind: false,
        near_clipped: behind > 0,
        far_clipped: hi[2] > cam.clip_end,
        beyond_far: lo[2] > cam.clip_end,
    }
}

/// An object's projection and what was projected: its evaluated mesh when `exact` and the
/// frame carries it, else its bounding-box corners, else its origin.
pub(crate) fn measure(cam: &Camera, obj: &Obj, exact: bool) -> (Projection, &'static str) {
    if let Some(mesh) = obj.mesh.as_ref().filter(|_| exact) {
        return (project_mesh(cam, mesh), "mesh");
    }
    let corners = obj.corners();
    if corners.len() == 8 {
        (project_points(cam, &corners, &BOX_EDGES), "bounds")
    } else {
        (project_points(cam, &corners, &[]), "origin")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_core::engine_abi::ErrorCode;

    fn camera() -> Camera {
        Camera {
            matrix: identity(),
            view: identity(),
            kind: "PERSP".into(),
            lens: 50.0,
            ortho_scale: 6.0,
            clip_start: 0.1,
            clip_end: 100.0,
            plane: [-0.36, 0.36, -0.2, 0.2],
        }
    }

    #[test]
    fn a_camera_without_a_frame_or_a_pose_is_refused() {
        assert!(camera().check_flat("Camera").is_ok());
        let mut flat = identity();
        flat[0][0] = 0.0;
        flat[1][0] = 0.0;
        flat[2][0] = 0.0;
        let mut not_a_number = identity();
        not_a_number[1][3] = f64::NAN;
        for broken in [
            Camera {
                kind: "PANO".into(),
                ..camera()
            },
            Camera {
                plane: [0.0, 0.0, -0.2, 0.2],
                ..camera()
            },
            Camera {
                plane: [-0.36, 0.36, 0.2, -0.2],
                ..camera()
            },
            Camera {
                plane: [f64::NEG_INFINITY, f64::INFINITY, -0.2, 0.2],
                ..camera()
            },
            Camera {
                plane: [-0.36, 0.36, f64::NAN, 0.2],
                ..camera()
            },
            Camera {
                clip_start: f64::NAN,
                ..camera()
            },
            Camera {
                clip_end: f64::INFINITY,
                ..camera()
            },
            Camera {
                matrix: flat,
                ..camera()
            },
            Camera {
                matrix: not_a_number,
                ..camera()
            },
        ] {
            let err = broken.check_flat("Camera").unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidState, "{}", err.message);
        }
    }

    #[test]
    fn optics_no_camera_has_are_refused() {
        let ortho = Camera {
            kind: "ORTHO".into(),
            plane: [-3.0, 3.0, -1.7, 1.7],
            ..camera()
        };
        assert!(ortho.check_flat("Camera").is_ok());
        // An orthographic view has no pinhole for its near plane to be in front of.
        let behind = Camera {
            clip_start: -5.0,
            ..ortho.clone()
        };
        assert!(behind.check_flat("Camera").is_ok());
        for broken in [
            Camera {
                lens: 0.0,
                ..camera()
            },
            Camera {
                lens: -50.0,
                ..camera()
            },
            Camera {
                lens: f64::NAN,
                ..camera()
            },
            Camera {
                lens: f64::INFINITY,
                ..camera()
            },
            Camera {
                clip_start: 0.0,
                ..camera()
            },
            Camera {
                clip_start: -5.0,
                ..camera()
            },
            Camera {
                clip_start: 10.0,
                clip_end: 1.0,
                ..camera()
            },
            Camera {
                clip_start: 2.0,
                clip_end: 2.0,
                ..camera()
            },
            Camera {
                ortho_scale: 0.0,
                ..ortho.clone()
            },
            Camera {
                ortho_scale: -6.0,
                ..ortho.clone()
            },
            Camera {
                ortho_scale: f64::NAN,
                ..ortho.clone()
            },
            Camera {
                clip_start: 10.0,
                clip_end: 1.0,
                ..ortho
            },
        ] {
            let err = broken.check_flat("Camera").unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidState, "{}", err.message);
            assert!(
                err.message.contains("no frame to project to"),
                "{}",
                err.message
            );
        }
    }

    fn at(point: V3) -> Obj {
        let mut matrix = identity();
        for (row, value) in matrix.iter_mut().zip(point) {
            row[3] = value;
        }
        Obj {
            name: "Point".into(),
            kind: "EMPTY".into(),
            matrix,
            bbox: None,
            mesh: None,
        }
    }

    fn ordered(p: &Projection) {
        let [u0, v0, u1, v1] = p.bounds.unwrap();
        let (near, far) = p.depth.unwrap();
        for x in [u0, v0, u1, v1, near, far] {
            assert!(x.is_finite(), "{:?} {:?}", p.bounds, p.depth);
        }
        assert!(u0 <= u1 && v0 <= v1 && near <= far);
    }

    #[test]
    fn points_that_are_not_numbers_are_not_projected() {
        for cam in [
            camera(),
            Camera {
                kind: "ORTHO".into(),
                plane: [-3.0, 3.0, -1.7, 1.7],
                ..camera()
            },
        ] {
            // Nothing of an object that is nowhere lands in the frame.
            for nowhere in [
                [f64::NEG_INFINITY, 0.0, -5.0],
                [0.0, 0.0, f64::NEG_INFINITY],
                [0.0, f64::NAN, -5.0],
                [f64::INFINITY, f64::INFINITY, f64::INFINITY],
            ] {
                let (p, source) = measure(&cam, &at(nowhere), false);
                assert_eq!(source, "origin");
                assert!(p.behind && p.bounds.is_none() && p.depth.is_none());
                assert_eq!(p.visible_fraction(), 0.0);
                assert_eq!(p.coverage(), 0.0);
                assert!(p.clipped().is_empty() && p.cropped().is_empty());
            }
            // A box with one side at infinity is measured by its corners that are somewhere.
            let boxed = Obj {
                bbox: Some(([f64::NEG_INFINITY, -1.0, -1.0], [1.0, 1.0, 1.0])),
                ..at([0.0, 0.0, -5.0])
            };
            let (p, source) = measure(&cam, &boxed, false);
            assert_eq!(source, "bounds");
            ordered(&p);
            assert_eq!(p.depth, Some((4.0, 6.0)));
            assert!(p.clipped().is_empty() && !p.behind);

            // So is a mesh: by its vertices that are somewhere, edges to the others left out.
            let mesh = |positions: Vec<V3>| Obj {
                mesh: Some(Arc::new(Mesh {
                    positions,
                    triangles: vec![[0, 1, 2], [1, 2, 3]],
                })),
                ..at([0.0, 0.0, -5.0])
            };
            let whole = mesh(vec![
                [0.0, 0.0, -4.0],
                [1.0, 0.0, -6.0],
                [0.0, 1.0, -5.0],
                [0.5, 0.5, -5.5],
            ]);
            for broken in [
                [f64::NEG_INFINITY, 0.0, 0.0],
                [0.0, 0.0, f64::NEG_INFINITY],
                [0.0, 0.0, f64::INFINITY],
                [f64::NAN, 0.0, -5.0],
            ] {
                let mut positions =
                    vec![[0.0, 0.0, -4.0], [1.0, 0.0, -6.0], [0.0, 1.0, -5.0], broken];
                let (p, source) = measure(&cam, &mesh(positions.clone()), true);
                assert_eq!(source, "mesh");
                ordered(&p);
                assert_eq!(p.depth, Some((4.0, 6.0)), "{broken:?}");
                assert!(p.clipped().is_empty() && !p.behind, "{broken:?}");
                let (reference, _) = measure(&cam, &whole, true);
                assert_eq!(p.bounds, reference.bounds);
                // With a vertex behind the camera, edges are cut at the near plane.
                positions[1] = [1.0, 0.0, 3.0];
                let (p, _) = measure(&cam, &mesh(positions), true);
                ordered(&p);
                assert_eq!(
                    p.clipped(),
                    if cam.perspective() {
                        vec!["near"]
                    } else {
                        vec![]
                    }
                );
            }
            let (p, _) = measure(&cam, &mesh(vec![[f64::NAN; 3]; 4]), true);
            assert!(p.behind && p.bounds.is_none() && p.depth.is_none());
        }
    }
}
