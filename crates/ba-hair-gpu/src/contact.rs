//! Exact closed segment/triangle feature distances. The rear-facing atlas is
//! the broad contact predictor for garments, not the continuous certificate.
use crate::{Contact, Error};
use glam::{DVec3, Vec3};

pub type Triangle = [DVec3; 3];
pub type Edge = [DVec3; 2];

pub fn closest_edge(p: DVec3, [a, b]: Edge) -> DVec3 {
    let d = b - a;
    a + d * ((p - a).dot(d) / d.length_squared().max(1e-32)).clamp(0., 1.)
}
pub fn closest_triangle(p: DVec3, [a, b, c]: Triangle) -> DVec3 {
    let ab = b - a;
    let ac = c - a;
    let n = ab.cross(ac);
    let n2 = n.length_squared();
    if n2 > 1e-30 {
        let q = p - n * ((p - a).dot(n) / n2);
        if ab.cross(q - a).dot(n) >= 0.
            && (c - b).cross(q - b).dot(n) >= 0.
            && (a - c).cross(q - c).dot(n) >= 0.
        {
            return q;
        }
    }
    let x = closest_edge(p, [a, b]);
    let y = closest_edge(p, [b, c]);
    let z = closest_edge(p, [c, a]);
    let r = if x.distance_squared(p) < y.distance_squared(p) {
        x
    } else {
        y
    };
    if r.distance_squared(p) < z.distance_squared(p) {
        r
    } else {
        z
    }
}
pub fn signed_distance(p: DVec3, t: Triangle) -> (f64, DVec3) {
    let q = closest_triangle(p, t);
    let n = (t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero();
    let d = p - q;
    let s = if n.dot(d) < 0. { -1. } else { 1. };
    (s * d.length(), d.try_normalize().map_or(n, |v| s * v))
}
pub fn edge_distance(a: Edge, b: Edge) -> f64 {
    let u = a[1] - a[0];
    let v = b[1] - b[0];
    let w = a[0] - b[0];
    let (aa, ab, bb) = (u.length_squared(), u.dot(v), v.length_squared());
    let (aw, bw) = (u.dot(w), v.dot(w));
    let det = aa * bb - ab * ab;
    if det > 1e-16 * aa * bb {
        let s = (ab * bw - bb * aw) / det;
        let t = (aa * bw - ab * aw) / det;
        if (0.0..=1.).contains(&s) && (0.0..=1.).contains(&t) {
            return (w + s * u - t * v).length();
        }
    }
    a.into_iter()
        .map(|x| x.distance_squared(closest_edge(x, b)))
        .chain(
            b.into_iter()
                .map(|y| y.distance_squared(closest_edge(y, a))),
        )
        .fold(f64::INFINITY, f64::min)
        .sqrt()
}
pub fn edge_triangle_distance(e: Edge, t: Triangle) -> f64 {
    let [a, b, c] = t;
    let n = (b - a).cross(c - a);
    let u = (e[0] - a).dot(n);
    let v = (e[1] - a).dot(n);
    if u * v <= 0. && (u - v).abs() > 1e-30 {
        let p = e[0].lerp(e[1], u / (u - v));
        if (b - a).cross(p - a).dot(n) >= 0.
            && (c - b).cross(p - b).dot(n) >= 0.
            && (a - c).cross(p - c).dot(n) >= 0.
        {
            return 0.;
        }
    }
    let d = e[0]
        .distance(closest_triangle(e[0], t))
        .min(e[1].distance(closest_triangle(e[1], t)));
    d.min(edge_distance(e, [a, b]))
        .min(edge_distance(e, [a, c]))
        .min(edge_distance(e, [b, c]))
}
// All barycentric trajectories are convex combinations of the vertex
// trajectories. The relative speed bound therefore covers *all* features,
// even when the closest point changes face or leaves an endpoint.
fn swept<const N: usize>(
    e: [Edge; 2],
    t: [[DVec3; N]; 2],
    radius: f64,
    dist: fn(Edge, [DVec3; N]) -> f64,
) -> Contact {
    if !radius.is_finite()
        || radius < 0.
        || e.iter()
            .flatten()
            .chain(t.iter().flatten())
            .any(|p| !p.is_finite())
    {
        return Contact::Unresolved;
    }
    let mut speed: f64 = 0.;
    for (x, y) in e[0].iter().zip(e[1]) {
        let travel = y - *x;
        for (a, b) in t[0].iter().zip(t[1]) {
            speed = speed.max(travel.distance(b - *a));
        }
    }
    let mut pending = vec![(0., 1., 0)];
    while let Some((a, b, depth)) = pending.pop() {
        let f = (a + b) * 0.5;
        let d = dist(
            std::array::from_fn(|i| e[0][i].lerp(e[1][i], f)),
            std::array::from_fn(|j| t[0][j].lerp(t[1][j], f)),
        );
        if d <= radius {
            return Contact::Hit;
        }
        if d > radius + speed * (b - a) * 0.5 {
            continue;
        }
        if depth >= 20 {
            return Contact::Unresolved;
        }
        pending.push((a, f, depth + 1));
        pending.push((f, b, depth + 1));
    }
    Contact::Clear
}
pub fn swept_triangle(edge: [Edge; 2], face: [Triangle; 2], radius: f64) -> Contact {
    swept(edge, face, radius, edge_triangle_distance)
}
pub fn swept_capsule(edge: [Edge; 2], axis: [Edge; 2], radius: f64) -> Contact {
    swept(edge, axis, radius, edge_distance)
}

pub fn friction_response(
    velocity: DVec3,
    surface: DVec3,
    normal: DVec3,
    mu_s: f64,
    mu_k: f64,
) -> DVec3 {
    let relative = velocity - surface;
    let incoming = (-relative.dot(normal)).max(0.);
    let tangent = relative + incoming * normal;
    let speed = tangent.length();
    if speed <= mu_s * incoming {
        return surface;
    }
    surface + tangent * (1. - mu_k * incoming / speed)
}

/// Contact plane n·x >= height. Tangential velocity is specified separately.
#[derive(Clone, Copy, Debug)]
pub struct Plane {
    pub normal: [f32; 3],
    pub height: f32,
    pub velocity: [f32; 3],
}

/// Sampled outer envelope of the evaluated torso in a Y-outward collision
/// chart. Every active sample is a barycentric point on an actual triangle.
/// A narrow neighbourhood stores vertical depth and the material velocity.
#[derive(Debug, Clone)]
pub struct Surface {
    pub min_x: f32,
    pub min_z: f32,
    pub pitch: f32,
    pub width: usize,
    pub height: usize,
    pub field: Vec<[f32; 4]>,
}
impl Surface {
    pub fn new(
        min_x: f32,
        min_z: f32,
        pitch: f32,
        width: usize,
        height: usize,
    ) -> Result<Self, Error> {
        if !min_x.is_finite()
            || !min_z.is_finite()
            || !pitch.is_finite()
            || pitch <= 0.0
            || width < 2
            || height < 2
        {
            return Err(Error::Invalid("invalid contact atlas"));
        }
        let cells = width
            .checked_mul(height)
            .ok_or(Error::Invalid("contact atlas size overflow"))?;
        Ok(Self {
            min_x,
            min_z,
            pitch,
            width,
            height,
            field: vec![[-1000., 0., 0., 0.]; cells],
        })
    }
    pub fn stamp(&mut self, tri: [Vec3; 3], vel: [Vec3; 3]) {
        let a = tri[0];
        let b = tri[1] - a;
        let c = tri[2] - a;
        let det = b.x * c.z - c.x * b.z;
        if det.abs() < 1e-14 {
            return;
        }
        let lo = a.min(tri[1]).min(tri[2]);
        let hi = a.max(tri[1]).max(tri[2]);
        let iz = ((lo.z - self.min_z) / self.pitch).ceil().max(0.) as usize;
        let ix = ((lo.x - self.min_x) / self.pitch).ceil().max(0.) as usize;
        let ez = (((hi.z - self.min_z) / self.pitch).floor() as i32 + 1)
            .clamp(0, self.height as i32) as usize;
        let ex = (((hi.x - self.min_x) / self.pitch).floor() as i32 + 1).clamp(0, self.width as i32)
            as usize;
        for i in iz..ez {
            let z = self.min_z + i as f32 * self.pitch - a.z;
            for j in ix..ex {
                let x = self.min_x + j as f32 * self.pitch - a.x;
                let u = (x * c.z - z * c.x) / det;
                let v = (z * b.x - x * b.z) / det;
                if u < -1e-5 || v < -1e-5 || u + v > 1.00001 {
                    continue;
                }
                let y = a.y + u * b.y + v * c.y;
                let p = &mut self.field[i * self.width + j];
                if y > p[0] {
                    let w = vel[0] * (1. - u - v) + vel[1] * u + vel[2] * v;
                    *p = [y, w.x, w.y, w.z];
                }
            }
        }
    }
    pub fn sample(&self, p: Vec3) -> Option<(f32, Vec3)> {
        let x = (p.x - self.min_x) / self.pitch;
        let z = (p.z - self.min_z) / self.pitch;
        if x < 0. || z < 0. || x >= self.width as f32 - 1. || z >= self.height as f32 - 1. {
            return None;
        }
        let k = z as usize * self.width + x as usize;
        let [a, b, c, d] = [k, k + 1, k + self.width, k + self.width + 1].map(|j| self.field[j][0]);
        if a.min(b).min(c).min(d) < -500. {
            return None;
        }
        let (u, v) = (x.fract(), z.fract());
        let dx = ((1. - v) * (b - a) + v * (d - c)) / self.pitch;
        let dz = ((1. - u) * (c - a) + u * (d - b)) / self.pitch;
        let h = (1. - v) * ((1. - u) * a + u * b) + v * ((1. - u) * c + u * d);
        let n = Vec3::new(-dx, 1., -dz).normalize();
        Some(((p.y - h) * n.y, n))
    }
}

/// Number of straight chords needed to bound circular arc error. Takes
/// *unwrapped* angular travel: endpoint quaternions cannot encode a turn.
pub fn arc_subdivisions(angle: f64, lever: f64, budget: f64) -> Result<usize, Error> {
    if !angle.is_finite()
        || !lever.is_finite()
        || !budget.is_finite()
        || budget <= 0.
        || lever <= 0.
    {
        return Err(Error::Invalid("invalid arc or tolerance"));
    }
    let step = 2. * (1. - budget.min(lever) / lever).acos();
    let n = (angle.abs() / step).ceil().max(1.);
    if !n.is_finite() || n > u32::MAX as f64 {
        return Err(Error::Invalid("motion requires smaller pose intervals"));
    }
    Ok(n as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_atlas_accepts_large_and_steep_grids() {
        let wide = Surface::new(0.0, 0.0, 0.2, 4096, 2).unwrap();
        assert_eq!(wide.field.len(), 4096 * 2);
        let tall = Surface::new(0.0, 0.0, 1e-5, 2, 4096).unwrap();
        assert_eq!(tall.field.len(), 2 * 4096);
        assert!(Surface::new(0.0, 0.0, 0.0, 2, 2).is_err());
        assert!(Surface::new(0.0, 0.0, f32::NAN, 2, 2).is_err());
        assert!(Surface::new(0.0, 0.0, 0.1, usize::MAX, 2).is_err());
    }

    #[test]
    fn arc_subdivisions_scales_past_old_chord_cap() {
        let n = arc_subdivisions(1000.0, 1.0, 1e-6).unwrap();
        assert!(n > 65536);
        assert!(arc_subdivisions(f64::INFINITY, 1.0, 1e-6).is_err());
    }
}
