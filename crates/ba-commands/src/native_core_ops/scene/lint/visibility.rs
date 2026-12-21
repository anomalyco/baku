//! What the camera sees of a finding: where its bounds land in the frame,
//! whether rays from the near plane reach actual points on the defect, and
//! whether anything of a whole object shows in a depth buffer of the scene.
use super::Hit;
use crate::native_core_ops::camera::project::surfaces::Shown;
use crate::native_core_ops::geom::{CameraView, TriBvh, math::V3};
use crate::native_core_ops::support::round;
use glam::DVec3;
use serde_json::{Value, json};
use std::{cell::OnceCell, collections::HashSet};

const EPS: f64 = 1e-9;
/// Long side of the whole-object depth buffer in pixels.
const RESOLUTION: f64 = 512.;
/// How far outside a triangle, in barycentric units, a pixel centre still counts as on it.
const EDGE: f64 = 1e-9;

/// A perspective camera places nothing nearer than this, whatever its near plane says.
const NEAR: f64 = 1e-6;

/// The surfaces a render through the camera shows, in name order. Faces
/// whose material renders only as a volume are haze: they are in the way of
/// nothing.
pub(super) struct Occluders<'a> {
    surfaces: Vec<&'a Shown>,
    hierarchies: Vec<OnceCell<TriBvh>>,
}

// The depth in front of which the camera sees nothing.
fn near(camera: &CameraView) -> f64 {
    if camera.perspective {
        camera.clip_start.max(NEAR)
    } else {
        camera.clip_start
    }
}

// Whether the view plane has a width and a height to place a point in.
fn has_extent(plane: [f64; 4]) -> bool {
    [plane[1] - plane[0], plane[3] - plane[2]]
        .iter()
        .all(|side| side.is_finite() && *side > 0.)
}

impl<'a> Occluders<'a> {
    pub fn new(surfaces: Vec<&'a Shown>) -> Self {
        Self {
            hierarchies: surfaces.iter().map(|_| OnceCell::new()).collect(),
            surfaces,
        }
    }

    /// The first surface a ray meets and the ray parameter there.
    fn nearest(&self, origin: V3, dir: V3) -> Option<(&'a str, f64)> {
        let mut best = None;
        let mut limit = f64::INFINITY;
        for (shown, hierarchy) in self.surfaces.iter().zip(&self.hierarchies) {
            let hierarchy = hierarchy.get_or_init(|| shown.bvh());
            if let Some(hit) = hierarchy.raycast(origin, dir, limit)
                && hit.t < limit
            {
                limit = hit.t;
                best = Some((shown.surface.name.as_str(), hit.t));
            }
        }
        best
    }
}

/// Whether the camera is one whose frame a world point can be placed in.
pub(super) fn frames_points(camera: &CameraView) -> bool {
    matches!(camera.kind.as_str(), "PERSP" | "ORTHO")
}

/// Where a world box lands in the frame.
pub(super) struct Framing {
    /// u0, v0, u1, v1 in frame units; `None` when nothing is in front of the near plane.
    pub bounds: Option<[f64; 4]>,
    /// Share of the projected extent inside the frame.
    pub visible_fraction: f64,
}

// Share of the view-angle extent of `bounds` (frame units) inside the frame
// of a perspective view plane: each axis maps through atan(x / depth), which
// stays finite up to the near plane.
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

/// Project the corners of a box. Its edges are clipped against the near
/// plane, so a box crossing it keeps its in-front part instead of projecting
/// through the camera.
pub(super) fn frame_box(camera: &CameraView, lo: DVec3, hi: DVec3) -> Framing {
    const NOWHERE: Framing = Framing {
        bounds: None,
        visible_fraction: 0.,
    };
    let near = near(camera);
    let plane = camera.view_plane();
    if !has_extent(plane) {
        return NOWHERE;
    }
    let local: Vec<DVec3> = (0..8)
        .map(|i| {
            let pick = |bit: usize, axis: usize| if i & bit != 0 { hi[axis] } else { lo[axis] };
            DVec3::from(camera.to_camera([pick(4, 0), pick(2, 1), pick(1, 2)]))
        })
        .collect();
    let mut front: Vec<DVec3> = local.iter().copied().filter(|c| -c.z >= near).collect();
    let behind = local.len() - front.len();
    if front.is_empty() {
        return NOWHERE;
    }
    if behind > 0 {
        for i in 0..8usize {
            for bit in [1usize, 2, 4] {
                let (a, b) = (local[i], local[i | bit]);
                let (da, db) = (-a.z, -b.z);
                if i & bit == 0 && (da >= near) != (db >= near) {
                    front.push(a + (b - a) * ((near - da) / (db - da)));
                }
            }
        }
    }
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut nearest = f64::INFINITY;
    for c in &front {
        let d = -c.z;
        let (rx, ry) = if camera.perspective {
            (c.x / d, c.y / d)
        } else {
            (c.x, c.y)
        };
        let (u, v) = (
            (rx - plane[0]) / (plane[1] - plane[0]),
            (ry - plane[2]) / (plane[3] - plane[2]),
        );
        b = [b[0].min(u), b[1].min(v), b[2].max(u), b[3].max(v)];
        nearest = nearest.min(d);
    }
    if b.iter().any(|edge| !edge.is_finite()) {
        return NOWHERE;
    }
    let [u0, v0, u1, v1] = b;
    let visible_fraction = if nearest > camera.clip_end {
        0.
    } else if camera.perspective && behind > 0 {
        angular_fraction(b, plane)
    } else {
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
    };
    Framing {
        bounds: Some(b),
        visible_fraction: if visible_fraction.is_finite() {
            visible_fraction.clamp(0., 1.)
        } else {
            0.
        },
    }
}

/// Pixel rectangle [x0, y0, x1, y1] with the image's top-left origin.
pub(super) fn pixels(b: [f64; 4], [width, height]: [i64; 2]) -> Value {
    let (w, h) = (width as f64, height as f64);
    let r5 = |x: f64| if x.is_finite() { round(x, 5) } else { 0. };
    json!([
        r5(b[0] * w),
        r5((1.0 - b[3]) * h),
        r5(b[2] * w),
        r5((1.0 - b[1]) * h)
    ])
}

/// Cast from the camera's near plane to actual points on each defect. A
/// finding is visible when a ray reaches one of its probes on one of its own
/// objects; a nearer face of the very same object is also an occluder.
pub(super) fn check(occluders: &Occluders<'_>, camera: &CameraView, hits: &mut [Hit]) {
    let forward = DVec3::from(camera.forward());
    let eye = DVec3::from(camera.location());
    for hit in hits {
        // No local defect.
        if hit.key.kind == "uv_missing" {
            continue;
        }
        let seen = hit.probes.iter().any(|&p| {
            let Some([u, v, depth]) = camera.project(p.to_array()) else {
                return false;
            };
            if !(camera.clip_start..=camera.clip_end).contains(&depth)
                || !(0.0..=1.).contains(&u)
                || !(0.0..=1.).contains(&v)
            {
                return false;
            }
            let dir = if camera.perspective {
                (p - eye) / depth
            } else {
                forward
            };
            let distance = depth - camera.clip_start;
            let origin = p - dir * distance;
            let tolerance = 16. * f64::from(f32::EPSILON) * distance.max(1.);
            occluders
                .nearest(origin.to_array(), dir.to_array())
                .is_some_and(|(name, t)| {
                    (t - distance).abs() <= tolerance && hit.key.objects.iter().any(|o| o == name)
                })
        });
        hit.details["visible"] = json!(seen);
    }
}

struct Raster<'a> {
    camera: &'a CameraView,
    plane: [f64; 4],
    width: usize,
    height: usize,
}

impl Raster<'_> {
    // Calls `put` with the pixel and view depth of every pixel centre the
    // solid faces of a surface cover between the clip planes.
    fn draw(&self, shown: &Shown, mut put: impl FnMut(usize, f64)) {
        let near = near(self.camera);
        let surface = &shown.surface;
        let points: Vec<DVec3> = surface
            .positions
            .iter()
            .map(|&p| DVec3::from(self.camera.to_camera(p)))
            .collect();
        let mut polygon = Vec::with_capacity(4);
        for (index, triangle) in surface.triangles.iter().enumerate() {
            if !shown.solid(index) {
                continue;
            }
            let [Some(a), Some(b), Some(c)] = triangle.map(|v| points.get(v as usize).copied())
            else {
                continue;
            };
            let corners = [a, b, c];
            polygon.clear();
            for k in 0..3 {
                let (a, b) = (corners[k], corners[(k + 1) % 3]);
                let (da, db) = (-a.z, -b.z);
                if da >= near {
                    polygon.push(a);
                }
                if (da >= near) != (db >= near) {
                    polygon.push(a + (b - a) * ((near - da) / (db - da)));
                }
            }
            for k in 1..polygon.len().saturating_sub(1) {
                self.fill([polygon[0], polygon[k], polygon[k + 1]], &mut put);
            }
        }
    }

    fn fill(&self, corners: [DVec3; 3], put: &mut impl FnMut(usize, f64)) {
        let [x0, x1, y0, y1] = self.plane;
        let persp = self.camera.perspective;
        let screen = corners.map(|c| {
            let d = -c.z;
            let (rx, ry) = if persp {
                (c.x / d, c.y / d)
            } else {
                (c.x, c.y)
            };
            (
                (rx - x0) / (x1 - x0) * self.width as f64,
                (1. - (ry - y0) / (y1 - y0)) * self.height as f64,
                d,
            )
        });
        let [a, b, c] = screen;
        let area = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
        if !area.is_finite() || area == 0. {
            return;
        }
        let span = |lo: f64, hi: f64, size: usize| {
            let first = (lo - 0.5).ceil().max(0.) as usize;
            let last = ((hi - 0.5).floor().min(size as f64 - 1.)) as i64;
            (last >= 0).then_some(first..=last as usize)
        };
        let (Some(columns), Some(rows)) = (
            span(a.0.min(b.0).min(c.0), a.0.max(b.0).max(c.0), self.width),
            span(a.1.min(b.1).min(c.1), a.1.max(b.1).max(c.1), self.height),
        ) else {
            return;
        };
        for row in rows {
            let y = row as f64 + 0.5;
            for column in columns.clone() {
                let x = column as f64 + 0.5;
                let wa = ((b.0 - x) * (c.1 - y) - (b.1 - y) * (c.0 - x)) / area;
                let wb = ((c.0 - x) * (a.1 - y) - (c.1 - y) * (a.0 - x)) / area;
                let wc = 1. - wa - wb;
                // A pixel centre on an edge two triangles share belongs to
                // both: rounding must not leave a crack between them.
                if wa < -EDGE || wb < -EDGE || wc < -EDGE {
                    continue;
                }
                // Depth is linear in the frame for a parallel view and its
                // reciprocal is for a perspective one.
                let depth = if persp {
                    1. / (wa / a.2 + wb / b.2 + wc / c.2)
                } else {
                    wa * a.2 + wb * b.2 + wc * c.2
                };
                if depth <= self.camera.clip_end {
                    put(row * self.width + column, depth);
                }
            }
        }
    }
}

/// The targets of which at least one pixel is the front surface of a depth
/// buffer of everything the camera renders, or which cover no pixel at all.
/// Geometric only: materials and transparency are ignored.
pub(super) fn whole<'n>(
    occluders: &Occluders<'_>,
    camera: &CameraView,
    targets: &[(&'n str, &Shown)],
) -> HashSet<&'n str> {
    let plane = camera.view_plane();
    // A camera with no frame to draw in sees no object in front of another.
    if !has_extent(plane) {
        return targets.iter().map(|&(name, _)| name).collect();
    }
    let aspect = f64::from(camera.resolution_base[0]) * camera.pixel_aspect[0]
        / (f64::from(camera.resolution_base[1]) * camera.pixel_aspect[1]).max(1e-6);
    let (width, height) = if aspect >= 1. {
        (RESOLUTION, (RESOLUTION / aspect).round().max(1.))
    } else {
        ((RESOLUTION * aspect).round().max(1.), RESOLUTION)
    };
    let raster = Raster {
        camera,
        plane,
        width: width as usize,
        height: height as usize,
    };
    let count = raster.width * raster.height;
    let mut front = vec![(f64::INFINITY, usize::MAX); count];
    for (id, surface) in occluders.surfaces.iter().enumerate() {
        raster.draw(surface, |pixel, depth| {
            if depth < front[pixel].0 {
                front[pixel] = (depth, id);
            }
        });
    }
    let mut own = vec![f64::INFINITY; count];
    let mut touched = Vec::new();
    let mut shown = HashSet::new();
    for &(name, surface) in targets {
        raster.draw(surface, |pixel, depth| {
            if own[pixel] == f64::INFINITY {
                touched.push(pixel);
            }
            own[pixel] = own[pixel].min(depth);
        });
        let id = occluders
            .surfaces
            .iter()
            .position(|s| s.surface.name == name);
        let visible = touched.iter().any(|&pixel| {
            let (depth, owner) = front[pixel];
            let tolerance = 1e-5 * own[pixel].abs().max(1.);
            owner == usize::MAX || Some(owner) == id || depth >= own[pixel] - tolerance
        });
        if visible || touched.is_empty() {
            shown.insert(name);
        }
        for pixel in touched.drain(..) {
            own[pixel] = f64::INFINITY;
        }
    }
    shown
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::camera::project::surfaces::shown;
    use crate::native_core_ops::geom::{author, capture};
    use crate::native_core_ops::testkit::Harness;

    #[test]
    fn a_depth_buffer_hides_what_is_behind_every_pixel() {
        let mut h = Harness::factory();
        author::create_mesh_object(&mut h.engine, "Crate", &author::cube(3.), None).unwrap();
        let mut surfaces = shown(&h.engine).unwrap();
        let camera = capture::camera(&h.engine, None).unwrap();
        let cube = surfaces.iter().find(|s| s.surface.name == "Cube").unwrap();
        let occluders = Occluders::new(surfaces.iter().collect());
        let targets = [("Cube", cube)];
        // The crate around the cube hides it, also where the diagonals of its
        // faces run through pixel centres.
        assert!(whole(&occluders, &camera, &targets).is_empty());
        // However often the crate is drawn over itself, the buffer is finished.
        let crates = surfaces.iter().find(|s| s.surface.name == "Crate").unwrap();
        let mut stacked = vec![crates; 400];
        stacked.push(cube);
        assert!(whole(&Occluders::new(stacked), &camera, &targets).is_empty());
        assert!(whole(&Occluders::new(vec![cube]), &camera, &targets).contains("Cube"));

        // A triangle that names a vertex the surface does not have is not drawn.
        let broken = surfaces
            .iter_mut()
            .find(|s| s.surface.name == "Cube")
            .unwrap();
        broken.surface.triangles.push([0, 1, 4_000_000]);
        let broken = &*broken;
        let occluders = Occluders::new(vec![broken]);
        assert!(whole(&occluders, &camera, &[("Cube", broken)]).contains("Cube"));
    }

    #[test]
    fn a_camera_without_a_near_plane_or_a_frame_gives_finite_ordered_boxes() {
        let h = Harness::factory();
        let camera = capture::camera(&h.engine, None).unwrap();
        // Looking down from z = 6: a box that reaches up to the camera's own plane.
        let (lo, hi) = (DVec3::new(0.2, -0.2, 0.), DVec3::new(0.5, 0.2, 6.));
        let boxes = |camera: &CameraView| {
            let framing = frame_box(camera, lo, hi);
            assert!(
                (0. ..=1.).contains(&framing.visible_fraction),
                "{}",
                framing.visible_fraction
            );
            framing.bounds.map(|bounds| {
                assert!(bounds.iter().all(|x| x.is_finite()), "{bounds:?}");
                let [x0, y0, x1, y1]: [f64; 4] =
                    serde_json::from_value(pixels(bounds, [1920, 1080])).unwrap();
                assert!(x0 <= x1 && y0 <= y1, "{x0} {y0} {x1} {y1}");
            })
        };
        for near in [0., -1., f32::MIN_POSITIVE as f64, f64::NAN] {
            let mut open = camera.clone();
            open.clip_start = near;
            boxes(&open);
            // The depth buffer draws nothing it cannot place.
            let surfaces = shown(&h.engine).unwrap();
            let all: Vec<_> = surfaces.iter().collect();
            let seen = whole(&Occluders::new(all.clone()), &open, &[("Cube", all[0])]);
            assert!(seen.contains("Cube"));
        }
        // No extent to place a point in: nothing is framed.
        let mut flat = camera.clone();
        flat.sensor_x_mm = 0.;
        assert!(boxes(&flat).is_none());
        let mut flat = camera.clone();
        flat.perspective = false;
        flat.ortho_scale = 0.;
        assert!(boxes(&flat).is_none());
        let surfaces = shown(&h.engine).unwrap();
        let all: Vec<_> = surfaces.iter().collect();
        assert!(whole(&Occluders::new(all.clone()), &flat, &[("Cube", all[0])]).contains("Cube"));
        assert!(boxes(&camera).is_some());
    }
}
