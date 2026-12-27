//! Project an embedded skin after transferring reduced displacements.
//! A free boundary may move, but zero mobility is an exact Dirichlet condition.
//! The reference and moving surfaces have identical winding and topology.
use crate::{Face, Point, Result};
use glam::Vec3A as Vec3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Constraint {
    /// Desired relative motion (m), pressure mobility in [0,1].
    pub delta: [f32; 4],
    /// Local half-space n.x >= w. A zero normal disables contact.
    pub plane: [f32; 4],
    /// Independently conserved region; zero means fixed.
    pub region: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Capsule {
    pub a: Point,
    pub radius: f32,
    pub b: Point,
    /// Apply to this region; zero applies to every movable vertex.
    pub region: u32,
}

fn contact(mut p: Vec3, c: Constraint, obstacles: &[Capsule]) -> Vec3 {
    let n = Vec3::from_slice(&c.plane);
    if n.length_squared() > 0. {
        p += n * ((c.plane[3] - n.dot(p)).max(0.) / n.length_squared());
    }
    for cap in obstacles {
        if cap.region != 0 && cap.region != c.region {
            continue;
        }
        let a = Vec3::from(cap.a);
        let ab = Vec3::from(cap.b) - a;
        let t = if ab.length_squared() > 0. {
            ((p - a).dot(ab) / ab.length_squared()).clamp(0., 1.)
        } else {
            0.
        };
        let origin = a + t * ab;
        let d = p - origin;
        if d.length_squared() < cap.radius * cap.radius {
            let fallback = ab
                .try_normalize()
                .map_or(Vec3::X, |u| u.any_orthonormal_vector());
            p = origin + cap.radius * d.try_normalize().unwrap_or(fallback);
        }
    }
    p
}

/// Exact signed swept volume per triangle from Simpson integration of
/// its quadratic area vector. Assign each corner its own share of flux;
/// unlike origin-based wedge volumes this works on an open, fixed rim.
fn flux(a: [Vec3; 3], b: [Vec3; 3]) -> Vec3 {
    let (x, y) = (a[1] - a[0], a[2] - a[0]);
    let (u, v) = (b[1] - b[0], b[2] - b[0]);
    (x.cross(y) + (x + u).cross(y + v) + u.cross(v)) * (1. / 36.)
}

pub fn project(
    points: &[Point],
    faces: &[Face],
    constraints: &[Constraint],
    capsules: &[Capsule],
) -> Result<Vec<Point>> {
    let count = points.len();
    if count != constraints.len()
        || points.iter().flatten().any(|x| !x.is_finite())
        || constraints.iter().any(|c| {
            !c.delta.iter().chain(&c.plane).all(|x| x.is_finite())
                || !(0.0..=1.0).contains(&c.delta[3])
                || c.region as usize > count
        })
        || capsules.iter().any(|c| {
            !c.a.iter().chain(&c.b).all(|x| x.is_finite()) || !c.radius.is_finite() || c.radius < 0.
        })
    {
        return Err("invalid embedded skin".into());
    }
    let mobile = |i: usize| constraints[i].region != 0 && constraints[i].delta[3] > 0.;
    let mut active = Vec::with_capacity(faces.len());
    for &face in faces {
        let ids = face.map(|v| v as usize);
        if ids.iter().any(|&i| i >= count) {
            return Err("skin face index".into());
        }
        if ids.into_iter().any(mobile) {
            active.push(ids);
        }
    }
    let mut moved = points.to_vec();
    let mut grad = vec![Vec3::ZERO; count];
    let mut groups = vec![
        (0f64, 0f64);
        constraints
            .iter()
            .map(|c| c.region as usize)
            .max()
            .unwrap_or(0)
            + 1
    ];
    let mut free = Vec::with_capacity(count);
    for (i, &c) in constraints.iter().enumerate() {
        if !mobile(i) {
            continue;
        }
        let p = Vec3::from(points[i]) + Vec3::from_slice(&c.delta);
        moved[i] = contact(p, c, capsules).to_array();
        free.push(i);
    }
    // Project volume in the space of admissible pressure displacements.
    // Stop at the spatial resolution of the skin or when blocked contact
    // prevents any further reduction. Keep the best feasible iterate.
    let mut previous = f64::INFINITY;
    let mut best = Vec::with_capacity(free.len());
    loop {
        groups.fill((0., 0.));
        for &face in &active {
            let a = face.map(|i| Vec3::from(points[i]));
            let b = face.map(|i| Vec3::from(moved[i]));
            let area = flux(a, b);
            let normal = (b[1] - b[0]).cross(b[2] - b[0]) * (1. / 6.);
            let [i, j, k] = face;
            let group = constraints[i].region;
            if group == constraints[j].region && group == constraints[k].region {
                let sum = (b[0] - a[0]) + (b[1] - a[1]) + (b[2] - a[2]);
                groups[group as usize].0 += f64::from(area.dot(sum));
            } else {
                for (corner, v) in face.into_iter().enumerate() {
                    groups[constraints[v].region as usize].0 +=
                        f64::from(area.dot(b[corner] - a[corner]));
                }
            }
            grad[i] += normal;
            grad[j] += normal;
            grad[k] += normal;
        }
        let residual: f64 = groups.iter().map(|g| g.0.abs()).sum();
        if !residual.is_finite() {
            return Err("nonfinite surface flux".into());
        }
        if residual >= previous {
            for (&i, p) in free.iter().zip(best) {
                moved[i] = p;
            }
            break;
        }
        if residual == 0. {
            break;
        }
        previous = residual;
        let mut largest = 0f64;
        for &i in &free {
            let c = constraints[i];
            let g = &mut groups[c.region as usize];
            // Use a unit length pressure direction, so refinement does not
            // change how much the region spreads under compression.
            let n = Vec3::from_slice(&c.plane);
            let length = grad[i].length();
            let mut area = length;
            // Active half-space: only the tangential pressure response
            // contributes to the volume derivative on a platen.
            let dot = grad[i].dot(n);
            if length > 0.
                && dot * g.0.signum() as f32 > 0.
                && n.dot(Vec3::from(moved[i])) <= c.plane[3] + f32::EPSILON
            {
                area = (length - dot * dot / (n.length_squared() * length)).max(0.);
            }
            g.1 += f64::from(c.delta[3] * area);
        }
        for g in &mut groups {
            g.0 = if g.1 > 0. { g.0 / g.1 } else { 0. };
            largest = largest.max(g.0.abs());
        }
        // Require both ten-micrometre pressure resolution and less than
        // one cubic centimetre of residual across the active regions.
        if largest == 0. || (largest <= 1e-5 && residual < 1e-6) {
            break;
        }
        best.clear();
        for &i in &free {
            best.push(moved[i]);
            let c = constraints[i];
            let offset = c.delta[3] * groups[c.region as usize].0 as f32;
            let p = Vec3::from(moved[i]) - grad[i].normalize_or_zero() * offset;
            moved[i] = contact(p, c, capsules).to_array();
            grad[i] = Vec3::ZERO;
        }
    }
    Ok(moved)
}
