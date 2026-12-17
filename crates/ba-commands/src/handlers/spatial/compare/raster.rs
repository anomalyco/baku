//! Double-sided coverage at pixel centers. Clip in camera space before
//! dividing by depth; no backface culling, shading or depth sorting.
use super::{Mesh, stats, validation};
use ba_protocol::CommandError;
use glam::{DMat4, DVec2, DVec3};
use serde_json::{Value, json};

pub(super) struct Camera {
    name: String,
    view: DMat4,
    scale: f64,
    perspective: bool,
    near: f64,
    far: f64,
}
pub(super) fn cameras(p: &Value, a: &Mesh, b: &Mesh) -> Result<Vec<Camera>, CommandError> {
    if let Some(views) = p["views"].as_array() {
        return views
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let (view, focal, near, far) = crate::handlers::render::views::software_view(v)?;
                let ortho = v.get("ortho_scale").map(|x| x.as_f64().unwrap_or(0.));
                if ortho.is_some_and(|x| {
                    x <= 0.
                        || !x.recip().is_finite()
                        || v.get("fov_v").is_some()
                        || v.get("lens").is_some()
                }) {
                    return Err(validation(
                        "expected positive ortho_scale without lens or fov_v",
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
            .collect();
    }
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = -lo;
    for &q in a.points.iter().chain(&b.points) {
        lo = lo.min(q);
        hi = hi.max(q)
    }
    let center = (lo + hi) * 0.5;
    let span = (hi - lo).length().max(1e-12) * 1.05;
    Ok([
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
    .into())
}

fn triangle(mask: &mut [u8], n: usize, [a, b, c]: [DVec2; 3]) {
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
        // Evaluate at each center directly: incremental edge sums drift along
        // shared edges. Hoist the row terms, preserving the reference rounding.
        let row = &mut mask[y * n + left..y * n + right];
        for (i, cell) in row.iter_mut().enumerate() {
            let x = (left + i) as f64 + 0.5;
            let u = h1 - ab.y * (x - a.x);
            let v = h2 - bc.y * (x - b.x);
            let w = h3 - ca.y * (x - c.x);
            if u.min(v).min(w) >= 0. || u.max(v).max(w) <= 0. {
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
        points.extend(mesh.points.iter().map(|&v| self.view.transform_point3(v)));
        pixels.extend(points.iter().copied().map(project));
        for &f in &mesh.faces {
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

// Lower envelope of equal-curvature parabolas. Each finite site is
// pushed once and popped at most once. Empty lines stay at infinity.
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
        json!({"view":cam.name,"silhouette_iou":if union==0{1.}else{(union-changed)as f64/union as f64},"changed_silhouette_pixels":changed,"total_union_pixels":union,"contour_displacement_px":contour})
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
}
