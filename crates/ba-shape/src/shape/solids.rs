//! Solid and turned-surface builders for `ba.shape`.
//! All packaged solids are bbox-centered at the origin; freeform builders keep verbatim coords.
use super::{check_size, count, diag, num, orient, positive};
use crate::Geometry;
use anyhow::{Context, Result, ensure};
use glam::{Quat, Vec3};
use serde_json::{Value, json};
use std::f32::consts::{PI, TAU};

pub(super) fn orient_axis(g: &mut Geometry, axis: Option<&str>) -> Result<()> {
    match axis {
        None | Some("z") => Ok(()),
        Some("x") => {
            for p in &mut g.positions {
                p.rotate_right(1);
            }
            Ok(())
        }
        Some("y") => {
            for p in &mut g.positions {
                p.rotate_left(1);
            }
            Ok(())
        }
        Some(other) => Err(diag::unknown(
            "axis",
            other,
            &["x", "y", "z"],
            |h| format!("{{ axis: \"{h}\" }}"),
        )),
    }
}

/// Turn `[radius, z]` points around Z.
pub(crate) fn revolve(
    mut profile: Vec<[f32; 2]>,
    segments: usize,
    closed: bool,
    flutes: usize,
    flute_depth: f32,
) -> Result<Geometry> {
    ensure!(
        profile.len() >= 2,
        "the profile has {} points | fix: pass at least 2 [radius, z] points",
        profile.len()
    );
    for (i, &[r, z]) in profile.iter().enumerate() {
        ensure!(
            r >= 0. && r.is_finite() && z.is_finite(),
            "profile point {i} is [{r}, {z}] | fix: pass a radius of 0 or more and a finite height"
        );
    }
    profile.dedup();
    if profile.first() == profile.last() {
        profile.pop();
    }
    let mut contour = profile.clone();
    if !closed {
        if contour[0][0] > 0. {
            contour.insert(0, [0., contour[0][1]]);
        }
        let last = *contour.last().unwrap();
        if last[0] > 0. {
            contour.push([0., last[1]]);
        }
    }
    super::extrude::triangulate(&contour).map_err(|_| {
        anyhow::anyhow!("the profile crosses itself or encloses no area | fix: list [radius, z] points in order along the outline")
    })?;
    lathe(profile, segments, closed, flutes, flute_depth)
}

fn lathe(mut profile: Vec<[f32; 2]>, n: usize, mut closed: bool, flutes: usize, flute_depth: f32) -> Result<Geometry> {
    ensure!(profile.len() >= 2, "the profile has one distinct point | fix: pass at least 2 [radius, z] points");
    if closed && profile.iter().any(|p| p[0] == 0.) {
        let start = (0..profile.len())
            .find(|&i| profile[i][0] == 0. && profile[(i + 1) % profile.len()][0] > 0.)
            .context("every profile radius is 0 | fix: give at least one point a radius above 0")?;
        profile.rotate_left(start);
        ensure!(
            profile.last().unwrap()[0] == 0.,
            "the closed profile touches the axis at one point | fix: give it two neighbouring points with radius 0, or keep every radius above 0"
        );
        closed = false;
    }
    if closed {
        ensure!(profile.len() >= 3, "the closed profile has fewer than 3 distinct points | fix: pass at least 3");
    } else {
        let first = profile[0];
        let last = *profile.last().unwrap();
        if first[0] > 0. {
            profile.insert(0, [0., first[1]]);
        }
        if last[0] > 0. {
            profile.push([0., last[1]]);
        }
        ensure!(
            profile.len() >= 3 && profile[1..profile.len() - 1].iter().all(|p| p[0] > 0.),
            "a point between the profile ends has radius 0 | fix: use radius 0 only for the first and last points"
        );
    }
    ensure!(
        profile.windows(2).all(|w| w[0] != w[1]),
        "two neighbouring profile points are the same | fix: remove one of them"
    );
    let rings = profile.len() - usize::from(!closed);
    let max_r = profile.iter().map(|p| p[0]).fold(0.0f32, f32::max);
    let effective_n = if flutes > 0 && flute_depth != 0. {
        n.max(flutes * 8)
    } else {
        n
    };
    let v_cnt = effective_n.checked_mul(rings).and_then(|x| x.checked_add(2)).context("revolve vertex count overflow")?;
    let t_cnt = effective_n.checked_mul(rings).and_then(|x| x.checked_mul(2)).context("revolve triangle count overflow")?;
    check_size(v_cnt, t_cnt)?;
    let z_min = profile.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let z_max = profile.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    let z_span = (z_max - z_min).max(1e-6);

    let mut g = Geometry::default();
    let mut starts = Vec::with_capacity(profile.len());
    for &[radius, z] in &profile {
        starts.push(g.positions.len() as u32);
        if radius == 0. {
            g.positions.push([0., 0., z]);
        } else {
            // Taper flutes cleanly near bottom/top rims so caps remain flat and watertight.
            let t = ((z - z_min) / z_span).clamp(0., 1.);
            let env = if flutes > 0 && flute_depth != 0. {
                let s = (t * 10.).min(1.) * ((1. - t) * 10.).min(1.);
                s * s * (3. - 2. * s)
            } else {
                0.
            };
            for i in 0..effective_n {
                let theta = TAU * i as f32 / effective_n as f32;
                let (s, c) = theta.sin_cos();
                let mut r = radius;
                if env > 0. {
                    let wave = (theta * flutes as f32).cos();
                    let delta = flute_depth * env * wave;
                    r = (r + delta).max(max_r * 0.05).max(1e-5);
                }
                g.positions.push([r * c, r * s, z]);
            }
        }
    }
    let en = effective_n as u32;
    for i in 0..profile.len() - usize::from(!closed) {
        let j = (i + 1) % profile.len();
        let (a, b) = (starts[i], starts[j]);
        for k in 0..en {
            let l = (k + 1) % en;
            if profile[i][0] == 0. {
                g.indices.push([a, b + l, b + k]);
            } else if profile[j][0] == 0. {
                g.indices.push([a + k, a + l, b]);
            } else {
                g.indices.extend([[a + k, a + l, b + l], [a + k, b + l, b + k]]);
            }
        }
    }
    orient(&mut g);
    Ok(g)
}

fn rounded_rect_ring(w: f32, d: f32, r: f32, corner_segs: usize) -> Vec<[f32; 2]> {
    let r = r.min(w * 0.499).min(d * 0.499).max(0.);
    let hx = w * 0.5 - r;
    let hy = d * 0.5 - r;
    let mut pts = Vec::with_capacity(4 * (corner_segs + 1));
    for c in 0..4 {
        let (cx, cy) = match c {
            0 => (hx, hy),
            1 => (-hx, hy),
            2 => (-hx, -hy),
            _ => (hx, -hy),
        };
        let a0 = c as f32 * PI * 0.5;
        for k in 0..=corner_segs {
            if r == 0. && k > 0 {
                continue;
            }
            let a = a0 + (PI * 0.5) * (k as f32 / corner_segs as f32);
            let p = [cx + r * a.cos(), cy + r * a.sin()];
            if pts.last().is_none_or(|&prev: &[f32; 2]| (prev[0] - p[0]).hypot(prev[1] - p[1]) > 1e-6) {
                pts.push(p);
            }
        }
    }
    if pts.len() > 2 && (pts[0][0] - pts.last().unwrap()[0]).hypot(pts[0][1] - pts.last().unwrap()[1]) <= 1e-6 {
        pts.pop();
    }
    pts
}

fn skin_rings_closed(rings: &[Vec<[f32; 3]>]) -> Result<Geometry> {
    let m = rings.len();
    ensure!(m >= 2, "need at least 2 rings");
    let n = rings[0].len();
    ensure!(n >= 3 && rings.iter().all(|r| r.len() == n), "mismatched ring lengths");
    let v_cnt = m.checked_add(2).and_then(|x| x.checked_mul(n)).and_then(|x| x.checked_add(2)).context("rbox vertex count overflow")?;
    let t_cnt = (m + 2).checked_mul(n).and_then(|x| x.checked_mul(2)).context("rbox triangle count overflow")?;
    check_size(v_cnt, t_cnt)?;
    let mut g = Geometry::default();
    for ring in rings {
        g.positions.extend_from_slice(ring);
    }
    let nu = n as u32;
    for i in 0..(m - 1) as u32 {
        let a = i * nu;
        let b = (i + 1) * nu;
        for k in 0..nu {
            let l = (k + 1) % nu;
            g.indices.extend([[a + k, a + l, b + l], [a + k, b + l, b + k]]);
        }
    }
    // Flat centroid caps with a tight coplanar inset ring (96%) so vertex normals
    // stay strictly planar across the interior instead of bending into the fillet.
    let bot_c: [f32; 3] = [
        rings[0].iter().map(|p| p[0]).sum::<f32>() / n as f32,
        rings[0].iter().map(|p| p[1]).sum::<f32>() / n as f32,
        rings[0][0][2],
    ];
    let top_c: [f32; 3] = [
        rings[m - 1].iter().map(|p| p[0]).sum::<f32>() / n as f32,
        rings[m - 1].iter().map(|p| p[1]).sum::<f32>() / n as f32,
        rings[m - 1][0][2],
    ];
    let bi_ring = g.positions.len() as u32;
    for p in &rings[0] {
        g.positions.push([bot_c[0] + (p[0] - bot_c[0]) * 0.96, bot_c[1] + (p[1] - bot_c[1]) * 0.96, bot_c[2]]);
    }
    let ti_ring = g.positions.len() as u32;
    for p in &rings[m - 1] {
        g.positions.push([top_c[0] + (p[0] - top_c[0]) * 0.96, top_c[1] + (p[1] - top_c[1]) * 0.96, top_c[2]]);
    }
    let bi = g.positions.len() as u32;
    g.positions.push(bot_c);
    let ti = g.positions.len() as u32;
    g.positions.push(top_c);
    let top_off = ((m - 1) * n) as u32;
    for k in 0..nu {
        let l = (k + 1) % nu;
        g.indices.extend([[l, k, bi_ring + k], [l, bi_ring + k, bi_ring + l], [bi, bi_ring + l, bi_ring + k]]);
        g.indices.extend([[top_off + k, top_off + l, ti_ring + l], [top_off + k, ti_ring + l, ti_ring + k], [ti, ti_ring + k, ti_ring + l]]);
    }
    orient(&mut g);
    Ok(g)
}

/// Rounded box supporting scalar radius or independent `{xy, top, bottom}` rolled edges.
fn rbox(w: f32, d: f32, h: f32, r_val: &Value, segs: usize) -> Result<Geometry> {
    if let Some(obj) = r_val.as_object() {
        if let Some(xz) = obj.get("xz") {
            let mut inner = serde_json::Map::new();
            inner.insert("xy".into(), xz.clone());
            if let Some(f) = obj.get("front") { inner.insert("bottom".into(), f.clone()); }
            if let Some(b) = obj.get("back") { inner.insert("top".into(), b.clone()); }
            if let Some(t) = obj.get("top") { inner.entry("top").or_insert_with(|| t.clone()); }
            if let Some(b) = obj.get("bottom") { inner.entry("bottom").or_insert_with(|| b.clone()); }
            let mut g = rbox(w, h, d, &Value::Object(inner), segs)?;
            // Rotate +90 deg about X so XY becomes XZ (front=-Y, back=+Y).
            for p in &mut g.positions {
                let (y, z) = (p[1], p[2]);
                p[1] = -z;
                p[2] = y;
            }
            orient(&mut g);
            return Ok(g);
        }
        if let Some(yz) = obj.get("yz") {
            let mut inner = serde_json::Map::new();
            inner.insert("xy".into(), yz.clone());
            if let Some(l) = obj.get("left") { inner.insert("bottom".into(), l.clone()); }
            if let Some(r) = obj.get("right") { inner.insert("top".into(), r.clone()); }
            if let Some(t) = obj.get("top") { inner.entry("top").or_insert_with(|| t.clone()); }
            if let Some(b) = obj.get("bottom") { inner.entry("bottom").or_insert_with(|| b.clone()); }
            let mut g = rbox(h, d, w, &Value::Object(inner), segs)?;
            for p in &mut g.positions {
                let (x, z) = (p[0], p[2]);
                p[0] = z;
                p[2] = -x;
            }
            orient(&mut g);
            return Ok(g);
        }
    }
    let (r_xy, r_top, r_bot) = if let Some(obj) = r_val.as_object() {
        let xy = obj.get("xy").map(|v| num(v, "r.xy")).transpose()?.unwrap_or(0.);
        let top = obj.get("top").map(|v| num(v, "r.top")).transpose()?.unwrap_or(0.);
        let bot = obj.get("bottom").map(|v| num(v, "r.bottom")).transpose()?.unwrap_or(0.);
        (xy, top, bot)
    } else {
        let r = num(r_val, "radius")?;
        (r, r, r)
    };
    ensure!(
        r_xy >= 0. && r_top >= 0. && r_bot >= 0.,
        "rbox radii must be nonnegative"
    );
    if r_xy == 0. && r_top == 0. && r_bot == 0. {
        let mut g = crate::unit_cube();
        for [x, y, z] in &mut g.positions {
            *x *= w;
            *y *= d;
            *z *= h;
        }
        return Ok(g);
    }
    let max_xy = w.min(d) * 0.495;
    if r_xy > max_xy {
        if r_val.is_object() && d < w * 0.3 && r_xy <= w.min(h) * 0.48 {
            return Err(diag::err(format!("rbox xy radius {r_xy} exceeds half shortest horizontal side ({max_xy:.4})"), Some(&r_xy.to_string()), "for a thin front-facing upright panel use { xz: r } (or { yz: r } for side-facing)", Some(&format!("rbox({w}, {d}, {h}, {{ xz: {r_xy} }})"))));
        }
        let safe = (max_xy * 0.92).max(1e-5);
        return Err(diag::err(format!("rbox radius {r_xy} exceeds half shortest horizontal side ({max_xy:.4})"), Some(&r_xy.to_string()), format!("radius must be <= {max_xy:.4} (for upright panels pass {{ xz: r }} or {{ yz: r }})"), Some(&format!("rbox({w}, {d}, {h}, {safe:.5})"))));
    }
    ensure!(r_top + r_bot < h * 0.99, "rbox top+bottom radii ({:.4}) exceed height ({h:.4})", r_top + r_bot);
    // Exact constant-radius octant cube when all three match.
    if (r_xy - r_top).abs() < 1e-6 && (r_xy - r_bot).abs() < 1e-6 {
        let mut g = crate::unit_cube();
        for [x, y, z] in &mut g.positions {
            *x *= w;
            *y *= d;
            *z *= h;
        }
        return super::round::rounded(&g, r_xy, segs.max(2));
    }
    let cseg = segs.max(2);
    let rseg = (segs / 2).max(2);
    let mut levels: Vec<(f32, f32)> = Vec::new(); // (inset, z)
    let mut push_level = |inset: f32, z: f32| {
        if levels.last().is_none_or(|&(pi, pz)| (pi - inset).abs() + (pz - z).abs() > 1e-6) {
            levels.push((inset, z));
        }
    };
    if r_bot > 0. {
        for i in 0..=rseg {
            let a = (PI * 0.5) * (i as f32 / rseg as f32);
            push_level(r_bot * (1. - a.sin()), -h * 0.5 + r_bot * (1. - a.cos()));
        }
    } else {
        push_level(0., -h * 0.5);
    }
    if r_top > 0. {
        for i in 0..=rseg {
            let a = (PI * 0.5) * (i as f32 / rseg as f32);
            push_level(r_top * (1. - a.cos()), h * 0.5 - r_top * (1. - a.sin()));
        }
    } else {
        push_level(0., h * 0.5);
    }
    let rings: Vec<Vec<[f32; 3]>> = levels
        .iter()
        .map(|&(inset, z)| {
            let rw = (w - 2. * inset).max(1e-4);
            let rd = (d - 2. * inset).max(1e-4);
            let rr = (r_xy - inset * 0.6).max(if r_xy == 0. { rw.min(rd) * 0.005 } else { rw.min(rd) * 0.02 }).min(rw.min(rd) * 0.49);
            rounded_rect_ring(rw, rd, rr, cseg)
                .into_iter()
                .map(|[x, y]| [x, y, z])
                .collect()
        })
        .collect();
    // Ensure equal vertex count across all rings (guaranteed since rr > 0 and cseg fixed).
    let n = rings[0].len();
    let uniform: Vec<Vec<[f32; 3]>> = rings
        .into_iter()
        .map(|r| {
            if r.len() == n {
                r
            } else {
                (0..n).map(|i| r[i * r.len() / n]).collect()
            }
        })
        .collect();
    skin_rings_closed(&uniform)
}

/// Pillowed, pinch-free closed cushion built on a subdivided superellipsoid grid (no pole fans!).
fn cushion(w: f32, d: f32, h: f32, puff: f32, bottom_flat: bool, segs: usize) -> Result<Geometry> {
    let n = segs.max(6);
    let nx = n;
    let ny = n;
    let nz = (n / 3).max(4);
    // Start from a subdivided unit cube [-1, 1]^3 mapped onto a smooth superellipsoid!
    // Quad-sphere / subdivided cube eliminates all pole pinching cleanly.
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut map = std::collections::HashMap::<(i32, i32, i32), u32>::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();
    let sp = |x: f32, e: f32| x.signum() * x.abs().powf(e);
    let e_xy = (0.38 + puff.clamp(0., 1.) * 0.28).clamp(0.25, 0.85);
    let e_z = (0.42 + puff.clamp(0., 1.) * 0.35).clamp(0.25, 0.90);
    let mut vert = |ix: i32, iy: i32, iz: i32| -> u32 {
        if let Some(&id) = map.get(&(ix, iy, iz)) {
            return id;
        }
        let ux = ix as f32 / nx as f32 * 2. - 1.;
        let uy = iy as f32 / ny as f32 * 2. - 1.;
        let uz = iz as f32 / nz as f32 * 2. - 1.;
        // Smooth spherify (cube-to-sphere mapping without polar singularity).
        let x2 = ux * ux;
        let y2 = uy * uy;
        let z2 = uz * uz;
        let sx = ux * (1. - y2 * 0.5 - z2 * 0.5 + y2 * z2 / 3.).max(0.).sqrt();
        let sy = uy * (1. - z2 * 0.5 - x2 * 0.5 + z2 * x2 / 3.).max(0.).sqrt();
        let sz = uz * (1. - x2 * 0.5 - y2 * 0.5 + x2 * y2 / 3.).max(0.).sqrt();
        let mut px = sp(sx, e_xy) * (w * 0.5);
        let mut py = sp(sy, e_xy) * (d * 0.5);
        let mut pz = sp(sz, e_z) * (h * 0.5);
        // Gentle crown puff on top (and bottom unless bottom_flat).
        let edge_t = (1. - (ux.abs().powi(2) + uy.abs().powi(2)).min(1.)).max(0.);
        if pz > 0. {
            pz += h * 0.14 * puff.clamp(0., 1.) * edge_t;
        } else if bottom_flat {
            pz = (-h * 0.5).max(pz * 0.25 - h * 0.375);
        } else {
            pz -= h * 0.10 * puff.clamp(0., 1.) * edge_t;
        }
        // Subtle seam tuck along waist.
        let _ = (&mut px, &mut py);
        let id = positions.len() as u32;
        positions.push([px, py, pz]);
        map.insert((ix, iy, iz), id);
        id
    };
    let nxi = nx as i32;
    let nyi = ny as i32;
    let nzi = nz as i32;
    let mut quad = |a: u32, b: u32, c: u32, d: u32| {
        indices.push([a, b, c]);
        indices.push([a, c, d]);
    };
    for i in 0..nxi {
        for j in 0..nyi {
            let (a, b, c, d) = (vert(i, j, nzi), vert(i + 1, j, nzi), vert(i + 1, j + 1, nzi), vert(i, j + 1, nzi));
            quad(a, b, c, d);
            let (a, b, c, d) = (vert(i, j, 0), vert(i, j + 1, 0), vert(i + 1, j + 1, 0), vert(i + 1, j, 0));
            quad(a, b, c, d);
        }
    }
    for i in 0..nxi {
        for k in 0..nzi {
            let (a, b, c, d) = (vert(i, 0, k), vert(i + 1, 0, k), vert(i + 1, 0, k + 1), vert(i, 0, k + 1));
            quad(a, b, c, d);
            let (a, b, c, d) = (vert(i, nyi, k), vert(i, nyi, k + 1), vert(i + 1, nyi, k + 1), vert(i + 1, nyi, k));
            quad(a, b, c, d);
        }
    }
    for j in 0..nyi {
        for k in 0..nzi {
            let (a, b, c, d) = (vert(0, j, k), vert(0, j, k + 1), vert(0, j + 1, k + 1), vert(0, j + 1, k));
            quad(a, b, c, d);
            let (a, b, c, d) = (vert(nxi, j, k), vert(nxi, j + 1, k), vert(nxi, j + 1, k + 1), vert(nxi, j, k + 1));
            quad(a, b, c, d);
        }
    }
    // Re-center exact bbox so cushion conforms strictly to bbox-centered contract.
    let mut g = Geometry { positions, indices };
    let (lo, hi) = super::bounds(&g);
    let mid = (lo + hi) * 0.5;
    let cur = hi - lo;
    let sx = w / cur.x.max(1e-6);
    let sy = d / cur.y.max(1e-6);
    let sz = h / cur.z.max(1e-6);
    for p in &mut g.positions {
        p[0] = (p[0] - mid.x) * sx;
        p[1] = (p[1] - mid.y) * sy;
        p[2] = (p[2] - mid.z) * sz;
    }
    orient(&mut g);
    Ok(g)
}

fn gear(teeth: usize, module: f32, h: f32, bore: f32) -> Result<Geometry> {
    let r_pitch = module * teeth as f32 * 0.5;
    let r_add = r_pitch + module;
    let r_ded = (r_pitch - 1.25 * module).max(module * 0.5);
    ensure!(bore < r_ded * 0.9, "gear bore ({bore}) must be smaller than root radius ({r_ded:.4})");
    let mut outer = Vec::with_capacity(teeth * 4);
    for i in 0..teeth {
        let base = TAU * i as f32 / teeth as f32;
        let step = TAU / teeth as f32;
        for (frac, r) in [(0.0, r_ded), (0.18, r_ded), (0.30, r_add), (0.58, r_add), (0.70, r_ded)] {
            let a = base + step * frac;
            outer.push(json!([r * a.cos(), r * a.sin()]));
        }
    }
    let mut opts = serde_json::Map::new();
    if bore > 0. {
        let segs = teeth.saturating_mul(2).max(16);
        let hole: Vec<Value> = (0..segs)
            .rev()
            .map(|i| {
                let a = TAU * i as f32 / segs as f32;
                json!([bore * a.cos(), bore * a.sin()])
            })
            .collect();
        opts.insert("holes".into(), Value::Array(vec![Value::Array(hole)]));
    }
    super::extrude::build(&[Value::Array(outer), json!(-h * 0.5), json!(h * 0.5)], &Value::Object(opts))
}

fn strut(a: Vec3, b: Vec3, r: f32, segs: usize) -> Result<Geometry> {
    let diff = b - a;
    let len = diff.length();
    ensure!(len > 1e-6, "strut endpoints must be distinct");
    let mut g = lathe(vec![[r, -len * 0.5], [r, len * 0.5]], segs, false, 0, 0.)?;
    let dir = diff / len;
    let q = Quat::from_rotation_arc(Vec3::Z, dir);
    let mid = (a + b) * 0.5;
    for p in &mut g.positions {
        *p = (mid + q * Vec3::from_array(*p)).to_array();
    }
    orient(&mut g);
    Ok(g)
}

fn wedge(w: f32, d: f32, h: f32) -> Result<Geometry> {
    // Low edge at front (-Y, z=-h/2), full height at back (+Y, z=+h/2), bbox-centered.
    let (hx, hy, hz) = (w * 0.5, d * 0.5, h * 0.5);
    let positions = vec![
        [-hx, -hy, -hz], // 0 front-left-bottom
        [hx, -hy, -hz],  // 1 front-right-bottom
        [hx, hy, -hz],   // 2 back-right-bottom
        [-hx, hy, -hz],  // 3 back-left-bottom
        [hx, hy, hz],    // 4 back-right-top
        [-hx, hy, hz],   // 5 back-left-top
    ];
    let indices = vec![
        [0, 3, 2], [0, 2, 1], // bottom
        [3, 5, 4], [3, 4, 2], // back
        [0, 1, 4], [0, 4, 5], // slope
        [0, 5, 3],            // left
        [1, 2, 4],            // right
    ];
    let mut g = Geometry { positions, indices };
    orient(&mut g);
    Ok(g)
}

fn sheet(grid_val: &Value, thickness: f32, wrap_u: bool) -> Result<Geometry> {
    let rows = grid_val.as_array().context("sheet expects a 2D array of [x,y,z] points")?;
    let m = rows.len();
    ensure!(m >= 2, "sheet needs at least 2 rows");
    let mut pts = Vec::with_capacity(m);
    let mut n = 0usize;
    for (ri, row) in rows.iter().enumerate() {
        let cols = row.as_array().with_context(|| format!("sheet row {ri} must be an array"))?;
        if ri == 0 {
            n = cols.len();
            ensure!(n >= 2 + usize::from(wrap_u), "sheet needs at least 2 columns");
        } else {
            ensure!(cols.len() == n, "sheet row {ri} has mismatched column count");
        }
        let mut r = Vec::with_capacity(n);
        for c in cols {
            r.push(super::point(c, "sheet point")?.to_array());
        }
        pts.push(r);
    }
    check_size(m * n * 2, m * n * 4)?;
    let mut positions = Vec::with_capacity(m * n);
    for r in &pts {
        positions.extend_from_slice(r);
    }
    let mut indices = Vec::new();
    let u_end = if wrap_u { n } else { n - 1 };
    for i in 0..(m - 1) {
        let a = (i * n) as u32;
        let b = ((i + 1) * n) as u32;
        for j in 0..u_end {
            let k = ((j + 1) % n) as u32;
            let ju = j as u32;
            indices.extend([[a + ju, a + k, b + k], [a + ju, b + k, b + ju]]);
        }
    }
    let base = Geometry { positions, indices };
    if thickness <= 0. {
        return Ok(base);
    }
    super::modify::apply(&base, "solidify", &[json!(thickness)], &json!({}))
}

pub fn build(kind: &str, a: &[Value], o: &Value) -> Result<Geometry> {
    let n = count(&o["segs"], 48, 3, usize::MAX, "segs")?;
    let rings = count(&o["rings"], 24, 3, usize::MAX, "rings")?;
    match kind {
        "box" => {
            let sx = positive(&a[0], "width")?;
            let sy = a.get(1).map(|v| positive(v, "depth")).transpose()?.unwrap_or(sx);
            let sz = a.get(2).map(|v| positive(v, "height")).transpose()?.unwrap_or(sy);
            let mut g = crate::unit_cube();
            for [x, y, z] in &mut g.positions {
                *x *= sx;
                *y *= sy;
                *z *= sz;
            }
            Ok(g)
        }
        "plane" => {
            let sx = positive(&a[0], "width")?;
            let sy = a.get(1).map(|v| positive(v, "depth")).transpose()?.unwrap_or(sx);
            let nx = if !o["nx"].is_null() {
                count(&o["nx"], 1, 1, usize::MAX, "nx")?
            } else {
                count(&o["segs"], 1, 1, usize::MAX, "segs")?
            };
            let ny = if !o["ny"].is_null() {
                count(&o["ny"], 1, 1, usize::MAX, "ny")?
            } else {
                count(&o["segs"], 1, 1, usize::MAX, "segs")?
            };
            if nx == 1 && ny == 1 {
                let mut g = crate::unit_plane();
                for [x, y, _] in &mut g.positions {
                    *x *= sx;
                    *y *= sy;
                }
                return Ok(g);
            }
            let vx = nx.checked_add(1).context("plane nx overflow")?;
            let vy = ny.checked_add(1).context("plane ny overflow")?;
            let total_v = vx.checked_mul(vy).context("plane vertex count overflow")?;
            ensure!(u32::try_from(total_v).is_ok(), "plane exceeds u32 vertex index space");
            let mut positions = Vec::with_capacity(total_v);
            for iy in 0..vy {
                let y = -0.5 * sy + (iy as f32 / ny as f32) * sy;
                for ix in 0..vx {
                    let x = -0.5 * sx + (ix as f32 / nx as f32) * sx;
                    positions.push([x, y, 0.0]);
                }
            }
            let mut indices = Vec::with_capacity(nx * ny * 2);
            for iy in 0..ny {
                for ix in 0..nx {
                    let i0 = (iy * vx + ix) as u32;
                    let i1 = i0 + 1;
                    let i2 = ((iy + 1) * vx + ix) as u32;
                    let i3 = i2 + 1;
                    indices.push([i0, i1, i3]);
                    indices.push([i0, i3, i2]);
                }
            }
            Ok(Geometry { positions, indices })
        }
        "rbox" => {
            let sx = positive(&a[0], "width")?;
            let sy = positive(&a[1], "depth")?;
            let sz = positive(&a[2], "height")?;
            let cseg = count(&o["segs"], 10, 2, usize::MAX, "segs")?;
            rbox(sx, sy, sz, &a[3], cseg)
        }
        "wedge" => {
            let sx = positive(&a[0], "width")?;
            let sy = a.get(1).map(|v| positive(v, "depth")).transpose()?.unwrap_or(sx);
            let sz = a.get(2).map(|v| positive(v, "height")).transpose()?.unwrap_or(sy);
            wedge(sx, sy, sz)
        }
        "dome" => {
            let r = positive(&a[0], "radius")?;
            let h = a.get(1).map(|v| positive(v, "height")).transpose()?.unwrap_or(r);
            let mut profile = vec![[r, -h * 0.5]];
            for i in 1..rings {
                let ang = (PI * 0.5) * (i as f32 / rings as f32);
                profile.push([r * ang.cos(), -h * 0.5 + h * ang.sin()]);
            }
            profile.push([0., h * 0.5]);
            lathe(profile, n, false, 0, 0.)
        }
        "capsule" => {
            let r = positive(&a[0], "radius")?;
            let h = positive(&a[1], "height")?;
            ensure!(h >= r * 2. - 1e-6, "capsule height ({h}) must be >= 2 * radius ({})", r * 2.);
            let half_cyl = (h * 0.5 - r).max(0.);
            let cap_rings = (rings / 2).max(4);
            let mut profile = Vec::with_capacity(cap_rings * 2 + 2);
            profile.push([0., -h * 0.5]);
            for i in 1..=cap_rings {
                let ang = -PI * 0.5 + (PI * 0.5) * (i as f32 / cap_rings as f32);
                profile.push([r * ang.cos(), -half_cyl + r * ang.sin()]);
            }
            for i in 0..cap_rings {
                let ang = (PI * 0.5) * (i as f32 / cap_rings as f32);
                let p = [r * ang.cos(), half_cyl + r * ang.sin()];
                if profile.last().is_none_or(|&prev| (prev[0] - p[0]).abs() + (prev[1] - p[1]).abs() > 1e-6) {
                    profile.push(p);
                }
            }
            profile.push([0., h * 0.5]);
            let mut g = lathe(profile, n, false, 0, 0.)?;
            orient_axis(&mut g, o.get("axis").and_then(Value::as_str))?;
            Ok(g)
        }
        "cushion" => {
            let w = positive(&a[0], "width")?;
            let d = positive(&a[1], "depth")?;
            let h = positive(&a[2], "height")?;
            let puff = o.get("puff").map(|v| num(v, "puff")).transpose()?.unwrap_or(0.25);
            let flat = o.get("bottomFlat").and_then(Value::as_bool).unwrap_or(true);
            let cseg = count(&o["segs"], 20, 6, usize::MAX, "segs")?;
            cushion(w, d, h, puff, flat, cseg)
        }
        "gear" => {
            let teeth = count(&a[0], 12, 5, usize::MAX, "teeth")?;
            let module = o.get("module").map(|v| positive(v, "module")).transpose()?.unwrap_or(0.01);
            let h = o.get("h").map(|v| positive(v, "h")).transpose()?.unwrap_or(0.02);
            let bore = o.get("bore").map(|v| num(v, "bore")).transpose()?.unwrap_or(0.);
            gear(teeth, module, h, bore)
        }
        "strut" => {
            let pa = super::point(&a[0], "pointA")?;
            let pb = super::point(&a[1], "pointB")?;
            let r = positive(&a[2], "radius")?;
            strut(pa, pb, r, n)
        }
        "sheet" => {
            let t = o.get("thickness").map(|v| num(v, "thickness")).transpose()?.unwrap_or(0.01);
            let wrap_u = o.get("wrapU").and_then(Value::as_bool).unwrap_or(false);
            sheet(&a[0], t, wrap_u)
        }
        "icosphere" => {
            let radius = positive(&a[0], "radius")?;
            let subdiv = count(a.get(1).unwrap_or(&Value::Null), 2, 1, 16, "subdiv")?;
            let faces = 20usize.checked_shl((subdiv as u32) * 2).context("icosphere triangle count overflow")?;
            check_size(faces / 2 + 2, faces)?;
            Ok(crate::primitives::primitive("mesh.primitive_ico_sphere_add", &json!({"radius": radius, "subdivisions": subdiv}))?.1)
        }
        "sphere" => {
            let r = positive(&a[0], "radius")?;
            let mut profile = vec![[0., -r]];
            for i in 1..rings {
                let (s, c) = (PI * i as f32 / rings as f32).sin_cos();
                profile.push([r * s, -r * c]);
            }
            profile.push([0., r]);
            lathe(profile, n, false, 0, 0.)
        }
        "torus" => {
            let major = positive(&a[0], "major radius")?;
            let minor = positive(&a[1], "minor radius")?;
            ensure!(major > minor, "torus major radius ({major}) must exceed minor radius ({minor})");
            let profile = (0..rings)
                .map(|i| {
                    let (s, c) = (TAU * i as f32 / rings as f32).sin_cos();
                    [major + minor * c, minor * s]
                })
                .collect();
            let mut g = lathe(profile, n, true, 0, 0.)?;
            orient_axis(&mut g, o.get("axis").and_then(Value::as_str))?;
            Ok(g)
        }
        "pipe" => {
            let ro = positive(&a[0], "outer radius")?;
            let ri = positive(&a[1], "inner radius")?;
            let z = positive(&a[2], "height")? * 0.5;
            ensure!(ro > ri, "pipe outer radius ({ro}) must exceed inner radius ({ri})");
            let mut g = lathe(vec![[ro, -z], [ro, z], [ri, z], [ri, -z]], n, true, 0, 0.)?;
            orient_axis(&mut g, o.get("axis").and_then(Value::as_str))?;
            Ok(g)
        }
        "polygon" | "cyl" => {
            let skip = usize::from(kind == "polygon");
            let sides = if skip == 1 { count(&a[0], 6, 3, usize::MAX, "sides")? } else { n };
            let r = positive(&a[skip], "radius")?;
            let z = positive(&a[skip + 1], "height")? * 0.5;
            let mut g = lathe(vec![[r, -z], [r, z]], sides, false, 0, 0.)?;
            orient_axis(&mut g, o.get("axis").and_then(Value::as_str))?;
            Ok(g)
        }
        "cone" => {
            let r0 = num(&a[0], "bottom radius")?;
            let r1 = num(&a[1], "top radius")?;
            let z = positive(&a[2], "height")? * 0.5;
            ensure!(r0 >= 0. && r1 >= 0. && r0 + r1 > 0., "cone radii must be nonnegative with at least one positive");
            let mut g = lathe(vec![[r0, -z], [r1, z]], n, false, 0, 0.)?;
            orient_axis(&mut g, o.get("axis").and_then(Value::as_str))?;
            Ok(g)
        }
        "revolve" => {
            let pts = a[0].as_array().context("revolve expects [[radius, z], ...]")?;
            let mut profile = Vec::with_capacity(pts.len());
            for p in pts {
                let (r, z) = if let Some(arr) = p.as_array().filter(|v| v.len() == 2) {
                    (num(&arr[0], "radius")?, num(&arr[1], "z")?)
                } else if let Some(obj) = p.as_object() {
                    (num(&obj["r"], "r")?, num(&obj["z"], "z")?)
                } else {
                    anyhow::bail!("revolve points must be [radius, z] or {{ r, z }}");
                };
                profile.push([r, z]);
            }
            let closed = o.get("closed").and_then(Value::as_bool).unwrap_or_else(|| profile.first() == profile.last());
            let flutes = count(&o["flutes"], 0, 0, usize::MAX, "flutes")?;
            let flute_depth = o.get("fluteDepth").map(|v| num(v, "fluteDepth")).transpose()?.unwrap_or(0.);
            revolve(profile, n, closed, flutes, flute_depth)
        }
        "text3d" => {
            let text = a[0].as_str().context("text3d expects a string")?;
            let size = o.get("size").map(|v| positive(v, "size")).transpose()?.unwrap_or(0.1);
            let depth = o.get("depth").map(|v| positive(v, "depth")).transpose()?.unwrap_or(0.02);
            let align = o.get("align").and_then(Value::as_str).unwrap_or("center").to_ascii_uppercase();
            let fields = json!({
                "body": text,
                "size": size,
                "extrude": depth * 0.5,
                "align_x": match align.as_str() { "LEFT" => "LEFT", "RIGHT" => "RIGHT", _ => "CENTER" },
                "align_y": "CENTER",
            });
            let mut g = crate::text::geometry(&fields)?;
            if g.positions.is_empty() {
                anyhow::bail!("text3d produced empty geometry for '{text}'");
            }
            let (lo, hi) = super::bounds(&g);
            let mid = (lo + hi) * 0.5;
            for p in &mut g.positions {
                p[0] -= mid.x;
                p[1] -= mid.y;
                p[2] -= mid.z;
            }
            orient(&mut g);
            Ok(g)
        }
        other => Err(diag::unknown("solid", other, &["box","rbox","cyl","cone","sphere","icosphere","capsule","dome","wedge","torus","pipe","polygon","plane","cushion","gear","text3d","strut","revolve","sheet"], |h| format!("{h}(...)"))),
    }
}