//! Silhouettes of two meshes from the same view.
//!
//! Double-sided coverage at pixel centers. Triangles are clipped in camera space before the
//! division by depth; there is no backface culling, shading or depth sorting.

use super::{Mesh, stats};
use crate::native_core_ops::support::validation;
use ba_core::engine_abi::{CommandError, ErrorCode};
use glam::{DMat3, DMat4, DQuat, DVec2, DVec3, DVec4};
use serde_json::{Value, json};

/// Sensor height a vertical field of view is measured against, in millimetres.
const SENSOR_HEIGHT: f64 = 24.;
/// The smallest orthographic frame, as for a camera's.
const MIN_ORTHO_SCALE: f64 = 1e-6;

fn invalid(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message).with_hint(hint)
}

/// The world matrix of a view given as `matrix_world`, `view_matrix` or `location`, `target`
/// and `up`, at the single precision a camera object stores.
fn pose(value: &Value, path: &str) -> Result<DMat4, CommandError> {
    if value.get("matrix_world").is_some() || value.get("view_matrix").is_some() {
        let bad = || {
            invalid(
                format!("{path}: invalid or conflicting camera matrix"),
                "Use one finite, invertible column-major affine matrix_world or view_matrix (16 numbers), without location, target or up.",
            )
        };
        if ["location", "target", "up"]
            .iter()
            .any(|k| value.get(k).is_some())
            || (value.get("matrix_world").is_some() && value.get("view_matrix").is_some())
        {
            return Err(bad());
        }
        let inverse = value.get("view_matrix").is_some();
        let key = if inverse {
            "view_matrix"
        } else {
            "matrix_world"
        };
        let cols = serde_json::from_value::<[f64; 16]>(value[key].clone()).map_err(|_| bad())?;
        let matrix = DMat4::from_cols_array(&cols);
        if !matrix.is_finite()
            || matrix.determinant() == 0.
            || !matrix.row(3).abs_diff_eq(DVec4::W, 1e-8)
        {
            return Err(bad());
        }
        let world = if inverse { matrix.inverse() } else { matrix };
        let world = world.as_mat4();
        if !world.is_finite() || world.determinant() == 0. || !world.inverse().is_finite() {
            return Err(bad());
        }
        return Ok(world.as_dmat4());
    }
    let vector = |key: &str| {
        serde_json::from_value::<[f64; 3]>(value[key].clone())
            .ok()
            .filter(|v| v.iter().all(|n| n.is_finite()))
            .map(DVec3::from_array)
            .ok_or_else(|| {
                invalid(
                    format!("{path}.{key} must be a finite XYZ vector"),
                    format!(
                        "Pass three finite world-space numbers for {path}.{key}, e.g. [0,-5,2]."
                    ),
                )
            })
    };
    let location = vector("location")?;
    let target = vector("target")?;
    let coincident = || {
        invalid(
            format!("{path}.location and {path}.target coincide"),
            format!(
                "Move {path}.location away from {path}.target, e.g. location:[0,-5,2], target:[0,0,0]."
            ),
        )
    };
    // Compare the caller's values before quantizing only the eye. A decimal point such as 0.1
    // otherwise acquires a spurious direction.
    if location == target {
        return Err(coincident());
    }
    let location = location.as_vec3().as_dvec3();
    if !location.is_finite() {
        return Err(invalid(
            format!("{path}.location outside float range"),
            "Use smaller world coordinates.",
        ));
    }
    // Local -Z looks forward. Project up onto the image plane. At the poles use +Y (or +X) to
    // give a top-down view a stable roll.
    let z = (location - target).try_normalize().ok_or_else(coincident)?;
    let up = if value.get("up").is_some() {
        vector("up")?
    } else {
        DVec3::Z
    };
    let up = up.try_normalize().ok_or_else(|| {
        invalid(
            format!("{path}.up is zero"),
            "Use a nonzero up vector, e.g. [0,0,1].",
        )
    })?;
    let x = up.cross(z);
    let x = if x.length_squared() < 1e-16 {
        (if z.y.abs() < 0.9 { DVec3::Y } else { DVec3::X }).cross(z)
    } else {
        x
    }
    .normalize();
    let q = DQuat::from_mat3(&DMat3::from_cols(x, z.cross(x), z)).normalize();
    let [w, x, y, z] = [q.w, q.x, q.y, q.z].map(|n| f64::from(n as f32));
    Ok(DMat4::from_rotation_translation(
        DQuat::from_xyzw(x, y, z, w).normalize(),
        location,
    ))
}

/// A view's world-to-camera matrix, focal length over sensor size, and clipping distances.
/// `fov_v` is measured over the sensor height; a lens spans the 36 mm sensor width.
fn software_view(value: &Value, path: &str) -> Result<(DMat4, f64, f64, f64), CommandError> {
    let world = pose(value, path)?;
    let number = |key: &str, default: f64| {
        value
            .get(key)
            .map_or(default, |v| v.as_f64().unwrap_or(f64::NAN)) as f32
    };
    let vertical = value.get("fov_v").is_some();
    let lens = if vertical {
        let angle = value["fov_v"].as_f64().unwrap_or(f64::NAN);
        if value.get("lens").is_some() || !(0. < angle && angle < 180.) {
            return Err(invalid(
                format!("{path}.fov_v must be between 0 and 180 degrees and replaces lens"),
                "Pass fov_v:45 without lens.",
            ));
        }
        (SENSOR_HEIGHT / (2. * (angle.to_radians() * 0.5).tan())) as f32
    } else {
        number("lens", 50.)
    };
    if !lens.is_finite() || lens < 1. {
        if vertical {
            return Err(invalid(
                format!("{path}.fov_v produces an unsupported lens"),
                "Use a vertical FOV above 0 and at most 170.47 degrees (1 mm minimum lens).",
            ));
        }
        return Err(invalid(
            format!("{path}.lens must be at least 1 mm"),
            format!("Use a finite {path}.lens in millimetres (minimum 1), or omit it for 50 mm."),
        ));
    }
    let near = number("clip_start", 0.1);
    let far = number("clip_end", 1000.);
    if !near.is_finite() || !far.is_finite() || near < 1e-6 || far <= near {
        return Err(invalid(
            format!("{path} has an invalid clipping range"),
            "Use finite distances with 0.000001 <= clip_start < clip_end, e.g. 0.1 and 1000.",
        ));
    }
    Ok((
        world.inverse(),
        f64::from(lens) / if vertical { SENSOR_HEIGHT } else { 36. },
        f64::from(near),
        f64::from(far),
    ))
}

pub(super) struct Camera {
    name: String,
    view: DMat4,
    scale: f64,
    perspective: bool,
    near: f64,
    far: f64,
}

/// The cameras the request's `views` describe.
pub(super) fn requested(views: &[Value]) -> Result<Vec<Camera>, CommandError> {
    views
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let (view, focal, near, far) = software_view(v, "views")?;
            let ortho = v.get("ortho_scale").map(|x| x.as_f64().unwrap_or(0.));
            // A smaller frame magnifies coordinates past what the edge tests can hold.
            if ortho.is_some_and(|x| {
                !(x >= MIN_ORTHO_SCALE && x.is_finite())
                    || v.get("fov_v").is_some()
                    || v.get("lens").is_some()
            }) {
                return Err(validation(
                    "expected ortho_scale of at least 0.000001 without lens or fov_v",
                ));
            }
            Ok(Camera {
                name: v["name"]
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| i.to_string()),
                view,
                scale: ortho.map_or(focal, f64::recip),
                perspective: ortho.is_none(),
                near,
                far,
            })
        })
        .collect()
}

/// Front, side and quarter orthographic views that frame both meshes together.
pub(super) fn framing(a: &Mesh, b: &Mesh) -> Vec<Camera> {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = -lo;
    for &q in a.points.iter().chain(&b.points) {
        let q = DVec3::from_array(q);
        lo = lo.min(q);
        hi = hi.max(q)
    }
    let center = (lo + hi) * 0.5;
    let span = (hi - lo).length().max(1e-12) * 1.05;
    [
        ("front", -DVec3::Y),
        ("side", DVec3::X),
        ("quarter", DVec3::new(1., -1., 0.5).normalize()),
    ]
    .map(|(name, d)| Camera {
        name: name.into(),
        view: DMat4::look_to_rh(center + d * span, -d, DVec3::Z),
        scale: 1. / span,
        perspective: false,
        near: 0.,
        far: f64::INFINITY,
    })
    .into()
}

fn triangle(mask: &mut [u8], n: usize, [a, b, c]: [DVec2; 3]) {
    // Coordinates that are not numbers bound no pixels.
    if !(a.is_finite() && b.is_finite() && c.is_finite()) {
        return;
    }
    let ab = b - a;
    let bc = c - b;
    let ca = a - c;
    if ab.perp_dot(c - a) == 0. {
        return;
    }
    let lo = (a.min(b).min(c) - 0.5).ceil();
    let hi = (a.max(b).max(c) + 0.5).floor();
    let left = lo.x as usize;
    let right = (hi.x as usize).min(n);
    if left >= right {
        return;
    }
    for y in lo.y as usize..(hi.y as usize).min(n) {
        let py = y as f64 + 0.5;
        let h1 = ab.x * (py - a.y);
        let h2 = bc.x * (py - b.y);
        let h3 = ca.x * (py - c.y);
        // Evaluate at each center directly: incremental edge sums drift along shared edges.
        let row = &mut mask[y * n + left..y * n + right];
        for (i, cell) in row.iter_mut().enumerate() {
            let x = (left + i) as f64 + 0.5;
            let u = h1 - ab.y * (x - a.x);
            let v = h2 - bc.y * (x - b.x);
            let w = h3 - ca.y * (x - c.x);
            // Written out, so that an edge value that overflowed to no number is on no side.
            if (u >= 0. && v >= 0. && w >= 0.) || (u <= 0. && v <= 0. && w <= 0.) {
                *cell = 1
            }
        }
    }
}

fn clip(input: &[DVec3], out: &mut [DVec3; 6], plane: f64, near: bool) -> usize {
    let mut count = 0;
    let inside = |p: DVec3| if near { -p.z >= plane } else { -p.z <= plane };
    let mut a = input[input.len() - 1];
    for &b in input {
        if inside(a) != inside(b) {
            let t = (-plane - a.z) / (b.z - a.z);
            out[count] = a.lerp(b, t);
            out[count].z = -plane;
            count += 1
        }
        if inside(b) {
            out[count] = b;
            count += 1
        }
        a = b;
    }
    count
}

impl Camera {
    fn mask(
        &self,
        mesh: &Mesh,
        n: usize,
        mask: &mut Vec<u8>,
        points: &mut Vec<DVec3>,
        pixels: &mut Vec<DVec2>,
    ) {
        mask.resize(n * n, 0);
        mask.fill(0);
        let project = |p: DVec3| {
            let factor = n as f64 * self.scale / if self.perspective { -p.z } else { 1. };
            DVec2::new(p.x, -p.y) * factor + (n as f64 * 0.5)
        };
        points.clear();
        pixels.clear();
        points.extend(
            mesh.points
                .iter()
                .map(|&v| self.view.transform_point3(DVec3::from_array(v))),
        );
        pixels.extend(points.iter().copied().map(project));
        for &f in &mesh.faces {
            let f = f.map(|i| i as usize);
            let t = f.map(|i| points[i]);
            if t.iter().all(|p| -p.z >= self.near && -p.z <= self.far) {
                triangle(mask, n, f.map(|i| pixels[i]));
                continue;
            }
            let mut tmp = [DVec3::ZERO; 6];
            let mut poly = tmp;
            let len = clip(&t, &mut tmp, self.near, true);
            if len < 3 {
                continue;
            }
            let len = clip(&tmp[..len], &mut poly, self.far, false);
            for k in 2..len {
                triangle(mask, n, [poly[0], poly[k - 1], poly[k]].map(project))
            }
        }
    }
}

// Lower envelope of equal-curvature parabolas. Each finite site is pushed once and popped at
// most once. Empty lines stay at infinity.
fn line(f: &[f64], out: &mut [f64], sites: &mut [usize], starts: &mut [f64]) {
    let mut len = 0;
    for (q, &v) in f.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let mut start = f64::NEG_INFINITY;
        while len > 0 {
            let r = sites[len - 1];
            start = ((v - f[r]) + (q * q) as f64 - (r * r) as f64) / (2. * (q - r) as f64);
            if start > starts[len - 1] {
                break;
            }
            len -= 1;
        }
        sites[len] = q;
        starts[len] = start;
        len += 1
    }
    if len == 0 {
        out.fill(f64::INFINITY);
        return;
    }
    let mut k = 0;
    for (i, x) in out.iter_mut().enumerate() {
        while k + 1 < len && starts[k + 1] <= i as f64 {
            k += 1
        }
        let q = sites[k];
        let d = i.abs_diff(q);
        *x = f[q] + (d * d) as f64;
    }
}

/// Exact squared Euclidean distance to the nearest of a set of pixels.
#[derive(Default)]
struct Transform {
    field: Vec<f64>,
    tmp: Vec<f64>,
    sites: Vec<usize>,
    starts: Vec<f64>,
    row: Vec<f64>,
}

impl Transform {
    fn edt(&mut self, n: usize, boundary: &[usize]) -> &[f64] {
        let Self {
            field: f,
            tmp,
            sites,
            starts,
            row,
        } = self;
        f.resize(n * n, 0.);
        f.fill(f64::INFINITY);
        for &i in boundary {
            f[i] = 0.
        }
        tmp.resize(n * n, 0.);
        sites.resize(n, 0);
        starts.resize(n, 0.);
        row.resize(n, 0.);
        for _ in 0..2 {
            for y in 0..n {
                line(&f[y * n..(y + 1) * n], row, sites, starts);
                for x in 0..n {
                    tmp[x * n + y] = row[x]
                }
            }
            std::mem::swap(f, tmp)
        }
        f
    }
}

fn contour(mask: &[u8], n: usize, out: &mut Vec<usize>) {
    out.clear();
    out.extend((0..mask.len()).filter(|&i| {
        mask[i] != 0
            && (i < n
                || i + n >= mask.len()
                || i.is_multiple_of(n)
                || i % n == n - 1
                || mask[i - 1] == 0
                || mask[i + 1] == 0
                || mask[i - n] == 0
                || mask[i + n] == 0)
    }))
}

/// Buffers reused from one view to the next.
#[derive(Default)]
pub(super) struct Scratch {
    x: Vec<u8>,
    y: Vec<u8>,
    points: Vec<DVec3>,
    pixels: Vec<DVec2>,
    left: Vec<usize>,
    right: Vec<usize>,
    distances: Vec<f64>,
    transform: Transform,
}

impl Scratch {
    /// How the silhouettes of `a` and `b` differ in an `n` by `n` image from `cam`. `heat`
    /// receives the two coverages at the given left and top pixel.
    pub(super) fn measure(
        &mut self,
        cam: &Camera,
        a: &Mesh,
        b: &Mesh,
        n: usize,
        mut heat: Option<(&mut image::RgbImage, usize, usize)>,
    ) -> Value {
        let Self {
            x,
            y,
            points,
            pixels,
            left,
            right,
            distances,
            transform,
        } = self;
        cam.mask(a, n, x, points, pixels);
        cam.mask(b, n, y, points, pixels);
        let mut union = 0usize;
        let mut changed = 0usize;
        for (i, (&u, &v)) in x.iter().zip(y.iter()).enumerate() {
            union += (u | v) as usize;
            changed += (u ^ v) as usize;
            if let Some((img, l, t)) = &mut heat {
                let rgb = match (u, v) {
                    (1, 1) => [22, 151, 80],
                    (1, 0) => [0, 224, 255],
                    (0, 1) => [255, 78, 24],
                    _ => [12, 15, 22],
                };
                img.put_pixel((*l + i % n) as u32, (*t + i / n) as u32, image::Rgb(rgb));
            }
        }
        distances.clear();
        let contour = if changed == 0 {
            stats(distances)
        } else {
            contour(x, n, left);
            contour(y, n, right);
            if left.is_empty() != right.is_empty() {
                Value::Null
            } else {
                for (from, to) in [(&*left, &*right), (&*right, &*left)] {
                    let d = transform.edt(n, to);
                    for &i in from {
                        distances.push(d[i].sqrt())
                    }
                }
                stats(distances)
            }
        };
        json!({
            "view": cam.name,
            "silhouette_iou": if union == 0 { 1. } else { (union - changed) as f64 / union as f64 },
            "changed_silhouette_pixels": changed,
            "total_union_pixels": union,
            "contour_displacement_px": contour,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_transform_including_empty_lines() {
        let mut scratch = Transform::default();
        let mut seed = 17u64;
        for n in [1, 9, 16, 5, 23] {
            for _ in 0..32 {
                let sites: Vec<_> = (0..n * n)
                    .filter(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        seed >> 60 == 0
                    })
                    .collect();
                for (i, &got) in scratch.edt(n, &sites).iter().enumerate() {
                    let want = sites
                        .iter()
                        .map(|&q| {
                            ((q / n).abs_diff(i / n).pow(2) + (q % n).abs_diff(i % n).pow(2)) as f64
                        })
                        .fold(f64::INFINITY, f64::min);
                    assert_eq!(got, want)
                }
            }
        }
    }

    #[test]
    fn all_pixel_centers_match_edge_reference() {
        let mut mask = vec![0; 32 * 32];
        let mut seed = 37u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as f64 / 4. - 16.
        };
        for _ in 0..300 {
            let t = std::array::from_fn(|_| DVec2::new(next(), next()));
            mask.fill(0);
            triangle(&mut mask, 32, t);
            let [a, b, c] = t;
            for (i, &v) in mask.iter().enumerate() {
                let p = DVec2::new((i % 32) as f64 + 0.5, (i / 32) as f64 + 0.5);
                let e = [(a, b), (b, c), (c, a)].map(|(x, y)| (y - x).perp_dot(p - x));
                let hit = (b - a).perp_dot(c - a) != 0.
                    && (e.iter().all(|&s| s >= 0.) || e.iter().all(|&s| s <= 0.));
                assert_eq!(v != 0, hit, "{p:?} {t:?}");
            }
        }
    }

    #[test]
    fn edges_past_the_number_range_cover_nothing() {
        let mut mask = vec![0; 16 * 16];
        // The frame is outside this triangle, whose edge products overflow.
        let far = 1e202;
        let t = [
            DVec2::new(-far, -far),
            DVec2::new(far, -far),
            DVec2::new(far, 0.9 * far),
        ];
        triangle(&mut mask, 16, t);
        assert!(mask.iter().all(|&cell| cell == 0));
        triangle(&mut mask, 16, [t[0], t[1], DVec2::new(f64::NAN, 1.0)]);
        triangle(&mut mask, 16, [t[0], t[1], DVec2::new(f64::INFINITY, 1.0)]);
        assert!(mask.iter().all(|&cell| cell == 0));
        // The same shape within range covers what it holds.
        let near = t.map(|p| p * (32.0 / far));
        triangle(&mut mask, 16, near);
        assert_eq!(mask[0], 0);
        assert_eq!(mask[15], 1);
    }

    #[test]
    fn views_are_read_as_the_renderer_reads_them() {
        let look = json!({"location": [0.0, -5.0, 0.0], "target": [0.0, 0.0, 0.0]});
        let (view, focal, near, far) = software_view(&look, "views").unwrap();
        let ahead = view.transform_point3(DVec3::ZERO);
        assert!((ahead - DVec3::new(0.0, 0.0, -5.0)).length() < 1e-6);
        let above = view.transform_point3(DVec3::Z);
        assert!(above.y > 0.99);
        assert!((focal - 50.0 / 36.0).abs() < 1e-9);
        assert!((near - 0.1).abs() < 1e-6 && (far - 1000.0).abs() < 1e-6);

        let matrix = view.to_cols_array();
        let same = json!({"view_matrix": matrix, "fov_v": 90.0});
        let (again, focal, _, _) = software_view(&same, "views").unwrap();
        assert!(again.abs_diff_eq(view, 1e-6));
        assert!((focal - 0.5).abs() < 1e-6);

        for bad in [
            json!({"location": [0, 0, 0], "target": [0, 0, 0]}),
            json!({"location": [0, 0, 1]}),
            json!({"location": [0, -5, 0], "target": [0, 0, 0], "lens": 0.5}),
            json!({"location": [0, -5, 0], "target": [0, 0, 0], "fov_v": 45, "lens": 50}),
            json!({"location": [0, -5, 0], "target": [0, 0, 0], "clip_start": 2, "clip_end": 1}),
            json!({"view_matrix": matrix, "location": [0, 0, 1]}),
            json!({"matrix_world": vec![0; 16]}),
        ] {
            let error = software_view(&bad, "views").unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{bad}");
        }
        let ortho = requested(&[json!({
            "location": [0, -5, 0], "target": [0, 0, 0], "ortho_scale": 4.0, "name": "flat"
        })])
        .unwrap();
        assert!(!ortho[0].perspective);
        assert_eq!((ortho[0].name.as_str(), ortho[0].scale), ("flat", 0.25));
        let conflict = requested(&[json!({
            "location": [0, -5, 0], "target": [0, 0, 0], "ortho_scale": 4.0, "lens": 35.0
        })]);
        assert_eq!(conflict.err().unwrap().code, ErrorCode::ValidationError);
    }
}
