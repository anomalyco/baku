//! Project an embedded skin after transferring reduced displacements.
//! A free boundary may move, but zero mobility is an exact Dirichlet condition.
//! The reference and moving surfaces have identical winding and topology.
use crate::{Face, Point, Result};
use glam::Vec3A as Vec3;
use std::cell::RefCell;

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

#[derive(Clone, Copy)]
struct PreparedCapsule {
    a: Vec3,
    ab: Vec3,
    min: Vec3,
    max: Vec3,
    ab_len2: f32,
    radius: f32,
    r2: f32,
}

#[derive(Clone, Copy)]
struct ActiveFace {
    x: Vec3,
    y: Vec3,
    xy: Vec3,
    i: u32,
    j: u32,
    k: u32,
    /// Shared region id when all three corners belong to the same region,
    /// otherwise `u32::MAX` (look up per-corner regions in `regions`).
    region: u32,
}

#[derive(Clone, Copy)]
struct FreeVert {
    plane_n: Vec3,
    plane_w: f32,
    plane_len2: f32,
    mobility: f32,
    idx: u32,
    region: u32,
}

const MAX_PROJECTION_ITERS: usize = 256;

#[inline]
fn prepare_plane(plane_n: Vec3, plane_w: f32) -> (Vec3, f32, f32) {
    let len2 = plane_n.length_squared();
    if len2 > 0. && len2.is_finite() {
        return (plane_n, plane_w, len2);
    }
    if !plane_n.is_finite() || plane_n == Vec3::ZERO {
        return (plane_n, plane_w, len2);
    }
    let nx = f64::from(plane_n.x);
    let ny = f64::from(plane_n.y);
    let nz = f64::from(plane_n.z);
    let l2 = nx * nx + ny * ny + nz * nz;
    if !(l2 > 0. && l2.is_finite()) {
        return (plane_n, plane_w, len2);
    }
    let l = l2.sqrt();
    let u = Vec3::from([(nx / l) as f32, (ny / l) as f32, (nz / l) as f32]);
    let w = (f64::from(plane_w) / l) as f32;
    if u.is_finite() && u != Vec3::ZERO && w.is_finite() {
        (u, w, u.length_squared())
    } else {
        (plane_n, plane_w, len2)
    }
}

#[derive(Default)]
struct Scratch {
    rest: Vec<Vec3>,
    moved: Vec<Vec3>,
    disp: Vec<Vec3>,
    grad: Vec<Vec3>,
    regions: Vec<u32>,
    active: Vec<ActiveFace>,
    free: Vec<FreeVert>,
    best: Vec<Vec3>,
    groups: Vec<(f64, f64)>,
    caps: Vec<PreparedCapsule>,
    cap_offsets: Vec<u32>,
    cap_indices: Vec<u32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

#[inline]
fn contact(
    mut p: Vec3,
    plane_n: Vec3,
    plane_w: f32,
    plane_len2: f32,
    cap_ids: &[u32],
    caps: &[PreparedCapsule],
) -> Result<Vec3> {
    if !p.is_finite() {
        return Err("nonfinite embedded skin".into());
    }
    if plane_len2 > 0. && plane_len2.is_finite() {
        let pen = plane_w - plane_n.dot(p);
        if pen > 0. {
            let corr = pen / plane_len2;
            let q = p + plane_n * corr;
            if corr.is_finite() && q.is_finite() {
                p = q;
            } else {
                // Scale-invariant fallback on a very small or very large plane
                // normal so contact still resolves without non-finite points.
                let nx = f64::from(plane_n.x);
                let ny = f64::from(plane_n.y);
                let nz = f64::from(plane_n.z);
                let px = f64::from(p.x);
                let py = f64::from(p.y);
                let pz = f64::from(p.z);
                let len2 = nx * nx + ny * ny + nz * nz;
                let gap = f64::from(plane_w) - (nx * px + ny * py + nz * pz);
                if !(len2 > 0. && len2.is_finite() && gap > 0. && gap.is_finite()) {
                    return Err("nonfinite skin contact".into());
                }
                let scale = gap / len2;
                let q = Vec3::from([
                    (px + nx * scale) as f32,
                    (py + ny * scale) as f32,
                    (pz + nz * scale) as f32,
                ]);
                if !q.is_finite() {
                    return Err("nonfinite skin contact".into());
                }
                p = q;
            }
        }
    }
    for &ci in cap_ids {
        let cap = &caps[ci as usize];
        if p.cmplt(cap.min).any() || p.cmpgt(cap.max).any() {
            continue;
        }
        let t = if cap.ab_len2 > 0. {
            let t = (p - cap.a).dot(cap.ab) / cap.ab_len2;
            if t.is_finite() { t.clamp(0., 1.) } else { 0. }
        } else {
            0.
        };
        let origin = cap.a + t * cap.ab;
        if !origin.is_finite() {
            return Err("nonfinite skin contact".into());
        }
        let d = p - origin;
        if !d.is_finite() {
            return Err("nonfinite skin contact".into());
        }
        if d.length_squared() < cap.r2 {
            let dir = d.try_normalize().unwrap_or_else(|| {
                cap.ab
                    .try_normalize()
                    .map_or(Vec3::X, |u| u.any_orthonormal_vector())
            });
            if !dir.is_finite() {
                return Err("nonfinite skin contact".into());
            }
            let q = origin + cap.radius * dir;
            if !q.is_finite() {
                return Err("nonfinite skin contact".into());
            }
            p = q;
        }
    }
    Ok(p)
}

fn run(
    s: &mut Scratch,
    points: &[Point],
    faces: &[Face],
    constraints: &[Constraint],
    capsules: &[Capsule],
) -> Result<()> {
    let count = points.len();
    if count != constraints.len()
        || count >= u32::MAX as usize
        || u32::try_from(capsules.len()).is_err()
    {
        return Err("invalid embedded skin".into());
    }
    s.caps.clear();
    s.caps.reserve(capsules.len());
    for c in capsules {
        if !c.a.iter().chain(&c.b).all(|x| x.is_finite()) || !c.radius.is_finite() || c.radius < 0. {
            return Err("invalid embedded skin".into());
        }
        let a = Vec3::from(c.a);
        let b = Vec3::from(c.b);
        let ab = b - a;
        let ab_len2 = ab.length_squared();
        let r2 = c.radius * c.radius;
        // Conservative AABB pad so rounding never rejects a point with |d|² < r².
        let pad = Vec3::splat(c.radius * (1. + 8. * f32::EPSILON) + 1e-6);
        let min = a.min(b) - pad;
        let max = a.max(b) + pad;
        if !(ab.is_finite()
            && ab_len2.is_finite()
            && r2.is_finite()
            && pad.is_finite()
            && min.is_finite()
            && max.is_finite())
        {
            return Err("invalid embedded skin".into());
        }
        s.caps.push(PreparedCapsule {
            a,
            ab,
            min,
            max,
            ab_len2,
            radius: c.radius,
            r2,
        });
    }

    s.rest.clear();
    s.rest.reserve(count);
    s.moved.clear();
    s.moved.reserve(count);
    s.disp.clear();
    s.disp.resize(count, Vec3::ZERO);
    s.grad.clear();
    s.grad.resize(count, Vec3::ZERO);
    s.regions.clear();
    s.regions.reserve(count);
    s.free.clear();

    let mut max_region = 0usize;
    for (i, (&pt, c)) in points.iter().zip(constraints).enumerate() {
        if !(pt[0].is_finite()
            && pt[1].is_finite()
            && pt[2].is_finite()
            && c.delta[0].is_finite()
            && c.delta[1].is_finite()
            && c.delta[2].is_finite()
            && (0.0..=1.0).contains(&c.delta[3])
            && c.plane[0].is_finite()
            && c.plane[1].is_finite()
            && c.plane[2].is_finite()
            && c.plane[3].is_finite()
            && (c.region as usize) <= count)
        {
            return Err("invalid embedded skin".into());
        }
        let r = Vec3::from(pt);
        s.rest.push(r);
        s.moved.push(r);
        s.regions.push(c.region);
        let reg = c.region as usize;
        if reg > max_region {
            max_region = reg;
        }
        if c.region != 0 && c.delta[3] > 0. {
            let (plane_n, plane_w, plane_len2) =
                prepare_plane(Vec3::from_slice(&c.plane), c.plane[3]);
            s.free.push(FreeVert {
                plane_n,
                plane_w,
                plane_len2,
                mobility: c.delta[3],
                idx: i as u32,
                region: c.region,
            });
        }
    }

    let num_groups = max_region + 1;
    // Build per-region capsule index lists (CSR), preserving the caller's exact
    // capsule order for every region (including wildcard region == 0 capsules).
    s.cap_offsets.clear();
    s.cap_offsets.resize(num_groups + 1, 0);
    s.cap_indices.clear();
    if !capsules.is_empty() {
        let mut wild = 0u32;
        for c in capsules {
            if c.region == 0 {
                wild += 1;
            } else if (c.region as usize) < num_groups {
                s.cap_offsets[c.region as usize + 1] += 1;
            }
        }
        for r in 1..num_groups {
            s.cap_offsets[r + 1] += s.cap_offsets[r] + wild;
        }
        let total = s.cap_offsets[num_groups] as usize;
        s.cap_indices.resize(total, 0);
        // Advance `cap_offsets[r]` as the write cursor, then shift back below.
        for (ci, c) in capsules.iter().enumerate() {
            let ci = ci as u32;
            if c.region == 0 {
                for r in 1..num_groups {
                    let at = s.cap_offsets[r] as usize;
                    s.cap_indices[at] = ci;
                    s.cap_offsets[r] += 1;
                }
            } else {
                let r = c.region as usize;
                if r < num_groups {
                    let at = s.cap_offsets[r] as usize;
                    s.cap_indices[at] = ci;
                    s.cap_offsets[r] += 1;
                }
            }
        }
        for r in (1..num_groups).rev() {
            s.cap_offsets[r] = s.cap_offsets[r - 1];
        }
        s.cap_offsets[0] = 0;
    }

    let mobile = |i: usize| constraints[i].region != 0 && constraints[i].delta[3] > 0.;
    s.active.clear();
    s.active.reserve(faces.len());
    for &[i, j, k] in faces {
        let (iu, ju, ku) = (i as usize, j as usize, k as usize);
        if iu >= count || ju >= count || ku >= count {
            return Err("skin face index".into());
        }
        if mobile(iu) || mobile(ju) || mobile(ku) {
            let a0 = s.rest[iu];
            let x = s.rest[ju] - a0;
            let y = s.rest[ku] - a0;
            let xy = x.cross(y);
            if !(x.is_finite() && y.is_finite() && xy.is_finite()) {
                return Err("invalid embedded skin".into());
            }
            let ri = s.regions[iu];
            let region = if ri == s.regions[ju] && ri == s.regions[ku] {
                ri
            } else {
                u32::MAX
            };
            s.active.push(ActiveFace {
                x,
                y,
                xy,
                i,
                j,
                k,
                region,
            });
        }
    }

    for fv in &s.free {
        let i = fv.idx as usize;
        let r = fv.region as usize;
        let cap_ids = &s.cap_indices[s.cap_offsets[r] as usize..s.cap_offsets[r + 1] as usize];
        let p = s.rest[i] + Vec3::from_slice(&constraints[i].delta);
        if !p.is_finite() {
            return Err("nonfinite embedded skin".into());
        }
        let m = contact(p, fv.plane_n, fv.plane_w, fv.plane_len2, cap_ids, &s.caps)?;
        s.moved[i] = m;
        s.disp[i] = m - s.rest[i];
    }

    s.groups.clear();
    s.groups.resize(num_groups, (0., 0.));
    s.best.clear();
    s.best.reserve(s.free.len());

    // Project volume in the space of admissible pressure displacements.
    // Stop at the spatial resolution of the skin or when blocked contact
    // prevents any further reduction. Keep the best feasible iterate.
    let mut previous = f64::INFINITY;
    let mut iterations = 0usize;
    loop {
        s.groups.fill((0., 0.));
        // Exact signed swept volume per triangle from Simpson integration of
        // its quadratic area vector. Assign each corner its own share of flux;
        // unlike origin-based wedge volumes this works on an open, fixed rim.
        for f in &s.active {
            let (i, j, k) = (f.i as usize, f.j as usize, f.k as usize);
            let b0 = s.moved[i];
            let u = s.moved[j] - b0;
            let v = s.moved[k] - b0;
            let uv = u.cross(v);
            let area = (f.xy + (f.x + u).cross(f.y + v) + uv) * (1. / 36.);
            let normal = uv * (1. / 6.);
            if !(u.is_finite()
                && v.is_finite()
                && uv.is_finite()
                && area.is_finite()
                && normal.is_finite())
            {
                return Err("nonfinite surface flux".into());
            }
            if f.region != u32::MAX {
                let sum = s.disp[i] + s.disp[j] + s.disp[k];
                s.groups[f.region as usize].0 += f64::from(area.dot(sum));
            } else {
                s.groups[s.regions[i] as usize].0 += f64::from(area.dot(s.disp[i]));
                s.groups[s.regions[j] as usize].0 += f64::from(area.dot(s.disp[j]));
                s.groups[s.regions[k] as usize].0 += f64::from(area.dot(s.disp[k]));
            }
            s.grad[i] += normal;
            s.grad[j] += normal;
            s.grad[k] += normal;
        }
        let residual: f64 = s.groups.iter().map(|g| g.0.abs()).sum();
        if !residual.is_finite() {
            return Err("nonfinite surface flux".into());
        }
        if residual >= previous {
            for (fv, &p) in s.free.iter().zip(&s.best) {
                s.moved[fv.idx as usize] = p;
            }
            break;
        }
        if residual == 0. {
            break;
        }
        if iterations >= MAX_PROJECTION_ITERS {
            break;
        }
        previous = residual;
        iterations += 1;
        let mut largest = 0f64;
        for fv in &s.free {
            let i = fv.idx as usize;
            let g = &mut s.groups[fv.region as usize];
            // Use a unit length pressure direction, so refinement does not
            // change how much the region spreads under compression.
            let gi = s.grad[i];
            if !gi.is_finite() || !gi.length_squared().is_finite() {
                return Err("nonfinite surface flux".into());
            }
            let length = gi.length();
            if !length.is_finite() {
                return Err("nonfinite surface flux".into());
            }
            let mut area = length;
            // Active half-space: only the tangential pressure response
            // contributes to the volume derivative on a platen.
            if length > 0. && fv.plane_len2 > 0. {
                let dot = gi.dot(fv.plane_n);
                if dot * g.0.signum() as f32 > 0.
                    && fv.plane_n.dot(s.moved[i]) <= fv.plane_w + f32::EPSILON
                {
                    let tangent = dot * dot / (fv.plane_len2 * length);
                    area = if tangent.is_finite() {
                        (length - tangent).max(0.)
                    } else {
                        0.
                    };
                }
            }
            g.1 += f64::from(fv.mobility * area);
        }
        for g in &mut s.groups {
            g.0 = if g.1 > 0. { g.0 / g.1 } else { 0. };
            if !(g.0 as f32).is_finite() {
                return Err("nonfinite surface flux".into());
            }
            largest = largest.max(g.0.abs());
        }
        // Require both ten-micrometre pressure resolution and less than
        // one cubic centimetre of residual across the active regions.
        if largest == 0. || (largest <= 1e-5 && residual < 1e-6) {
            break;
        }
        s.best.clear();
        for fv in &s.free {
            let i = fv.idx as usize;
            let cur = s.moved[i];
            s.best.push(cur);
            let r = fv.region as usize;
            let offset = fv.mobility * s.groups[r].0 as f32;
            let p = cur - s.grad[i].normalize_or_zero() * offset;
            if !offset.is_finite() || !p.is_finite() {
                return Err("nonfinite surface flux".into());
            }
            let cap_ids = &s.cap_indices[s.cap_offsets[r] as usize..s.cap_offsets[r + 1] as usize];
            let m = contact(p, fv.plane_n, fv.plane_w, fv.plane_len2, cap_ids, &s.caps)?;
            s.moved[i] = m;
            s.disp[i] = m - s.rest[i];
            s.grad[i] = Vec3::ZERO;
        }
    }
    Ok(())
}

/// Project `points` in place using thread-local scratch storage.
/// On error, `points` is left unmodified.
pub fn project_in_place(
    points: &mut [Point],
    faces: &[Face],
    constraints: &[Constraint],
    capsules: &[Capsule],
) -> Result<()> {
    SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        run(&mut s, points, faces, constraints, capsules)?;
        for fv in &s.free {
            let i = fv.idx as usize;
            points[i] = s.moved[i].to_array();
        }
        Ok(())
    })
}

pub fn project(
    points: &[Point],
    faces: &[Face],
    constraints: &[Constraint],
    capsules: &[Capsule],
) -> Result<Vec<Point>> {
    let mut out = points.to_vec();
    project_in_place(&mut out, faces, constraints, capsules)?;
    Ok(out)
}