//! Tubes, sweeps and lofts with parallel-transported cross-sections.
use super::{check_size, count, flag, num, orient, point, positive};
use crate::Geometry;
use anyhow::{Result, anyhow, bail, ensure};
use glam::{DVec3, Vec3};
use serde_json::{Value, json};

const DEFAULT_RADIUS: f32 = 0.08;
const DEFAULT_SEGS: usize = 24;
const MAX_PATH: usize = 16_384;
const MAX_RINGS: usize = 2_048;
const MAX_RING_POINTS: usize = 4_096;
const MAX_SPLINE_POINTS: usize = 4_096;
const MAX_SPLINE_OUTPUT: usize = 262_144;
const MAX_DEGREES: f32 = 1.0e6;

#[derive(Clone, Copy)]
struct Frame {
    u: Vec3,
    v: Vec3,
    t: Vec3,
}

fn arg<'a>(a: &'a [Value], index: usize, label: &str) -> Result<&'a Value> {
    a.get(index)
        .ok_or_else(|| anyhow!("{label}: missing argument"))
}

fn opt_count(o: &Value, key: &str, default: usize, min: usize, max: usize) -> Result<usize> {
    count(o.get(key).unwrap_or(&Value::Null), default, min, max, key)
}

fn opt_flag(o: &Value, key: &str, default: bool) -> Result<bool> {
    match o.get(key) {
        None => Ok(default),
        Some(v) => flag(v, default, key),
    }
}

fn opt_num(o: &Value, key: &str, default: f32) -> Result<f32> {
    match o.get(key) {
        None => Ok(default),
        Some(v) if v.is_null() => Ok(default),
        Some(v) => num(v, key),
    }
}

fn parse_points3(v: &Value, label: &str, min: usize, max: usize) -> Result<Vec<Vec3>> {
    let items = v
        .as_array()
        .ok_or_else(|| anyhow!("{label}: use an array of [x,y,z] points"))?;
    ensure!(
        (min..=max).contains(&items.len()),
        "{label}: provide {min}..={max} [x,y,z] points"
    );
    let mut points = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let name = format!("{label}[{i}]");
        points.push(point(item, &name)?);
    }
    Ok(points)
}

fn clean_path(points: Vec<Vec3>, values: Vec<f32>, closed: bool) -> Result<(Vec<Vec3>, Vec<f32>)> {
    let mut path = Vec::with_capacity(points.len());
    let mut attributes = Vec::with_capacity(points.len());
    for (p, v) in points.into_iter().zip(values) {
        if path.last() != Some(&p) {
            path.push(p);
            attributes.push(v);
        }
    }
    if closed && path.first() == path.last() {
        path.pop();
        attributes.pop();
    }
    let min = if closed { 3 } else { 2 };
    ensure!(
        path.len() >= min,
        "path: use at least {min} distinct points"
    );
    Ok((path, attributes))
}

fn newell_normal(ring: &[Vec3]) -> DVec3 {
    let origin = ring[0].as_dvec3();
    let mut normal = DVec3::ZERO;
    for i in 0..ring.len() {
        let a = ring[i].as_dvec3() - origin;
        let b = ring[(i + 1) % ring.len()].as_dvec3() - origin;
        normal += a.cross(b);
    }
    normal
}

fn extent3(points: &[Vec3]) -> f64 {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in points {
        let a = [p.x as f64, p.y as f64, p.z as f64];
        for k in 0..3 {
            lo[k] = lo[k].min(a[k]);
            hi[k] = hi[k].max(a[k]);
        }
    }
    let d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

fn initial_frame(t: Vec3) -> (Vec3, Vec3) {
    let (ax, ay, az) = (t.x.abs(), t.y.abs(), t.z.abs());
    let axis = if ax <= ay && ax <= az {
        Vec3::X
    } else if ay <= az {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let u = (axis - t * axis.dot(t)).normalize();
    (u, t.cross(u))
}

fn transport_frame(u: Vec3, from: Vec3, to: Vec3) -> (Vec3, Vec3) {
    let c = from.dot(to).clamp(-1., 1.);
    let rotated = if c > 1. - 1e-6 {
        u
    } else if c < -1. + 1e-6 {
        let axis = initial_frame(from).0;
        axis * (2. * u.dot(axis)) - u
    } else {
        let axis = from.cross(to);
        let s = axis.length();
        let k = axis / s;
        u * c + k.cross(u) * s + k * (k.dot(u)) * (1. - c)
    };
    let mut p = rotated - to * rotated.dot(to);
    if p.length_squared() < 1e-10 {
        p = initial_frame(to).0;
    } else {
        p = p.normalize();
    }
    (p, to.cross(p))
}

fn rotate_frame(u: Vec3, v: Vec3, angle: f32) -> (Vec3, Vec3) {
    let (s, c) = angle.sin_cos();
    (u * c + v * s, v * c - u * s)
}

fn to_vec3(v: DVec3) -> Vec3 {
    Vec3::new(v.x as f32, v.y as f32, v.z as f32)
}

fn build_frames(path: &[Vec3], closed: bool, twist_deg: f32, label: &str) -> Result<Vec<Frame>> {
    let n = path.len();
    ensure!(n >= 2, "{label}: use at least two distinct points");
    ensure!(
        twist_deg.is_finite() && twist_deg.abs() <= MAX_DEGREES,
        "twistDeg: use an angle within ±1e6 degrees"
    );
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let p = path[i].as_dvec3();
        let (prev, next) = if closed {
            (
                path[(i + n - 1) % n].as_dvec3(),
                path[(i + 1) % n].as_dvec3(),
            )
        } else if i == 0 {
            (path[0].as_dvec3(), path[1].as_dvec3())
        } else if i == n - 1 {
            (path[n - 2].as_dvec3(), path[n - 1].as_dvec3())
        } else {
            (path[i - 1].as_dvec3(), path[i + 1].as_dvec3())
        };
        let incoming = p - prev;
        let outgoing = next - p;
        let li = incoming.length();
        let lo = outgoing.length();
        let dir = if li == 0. && lo == 0. {
            bail!("{label}: remove duplicate points");
        } else if li == 0. {
            outgoing / lo
        } else if lo == 0. {
            incoming / li
        } else {
            let d = incoming / li + outgoing / lo;
            ensure!(d.length() > 1e-4, "{label}: avoid a 180-degree reversal");
            d.normalize()
        };
        ensure!(
            dir.length_squared().is_finite() && dir.length_squared() > 0.,
            "{label}: reduce coordinates to keep tangents finite"
        );
        tangents.push(to_vec3(dir));
    }
    let (u0, v0) = initial_frame(tangents[0]);
    let mut frames = Vec::with_capacity(n);
    frames.push(Frame {
        u: u0,
        v: v0,
        t: tangents[0],
    });
    for i in 1..n {
        let (u, v) = transport_frame(frames[i - 1].u, frames[i - 1].t, tangents[i]);
        frames.push(Frame {
            u,
            v,
            t: tangents[i],
        });
    }
    let mut seam = 0.;
    if closed {
        let (u_end, _) = transport_frame(frames[n - 1].u, frames[n - 1].t, tangents[0]);
        let u0 = frames[0].u;
        let t0 = tangents[0];
        seam = t0.dot(u0.cross(u_end)).atan2(u0.dot(u_end));
        let turns = twist_deg / 360.;
        ensure!(
            (turns - turns.round()).abs() <= 1e-4,
            "closed path: twistDeg must be a multiple of 360"
        );
    }
    let twist = twist_deg.to_radians();
    // Spread seam correction over arc length, even for uneven samples.
    let mut lengths = vec![0.; n];
    for i in 1..n {
        lengths[i] = lengths[i - 1] + path[i].as_dvec3().distance(path[i - 1].as_dvec3());
    }
    let total = lengths[n - 1]
        + (if closed {
            path[0].as_dvec3().distance(path[n - 1].as_dvec3())
        } else {
            0.
        });
    for (frame, distance) in frames.iter_mut().zip(lengths) {
        let angle = (twist - seam) * (distance / total) as f32;
        let (u, v) = rotate_frame(frame.u, frame.v, angle);
        frame.u = u;
        frame.v = v;
    }
    Ok(frames)
}

fn push_grid_faces(indices: &mut Vec<[u32; 3]>, rings: usize, sides: usize, closed: bool) {
    let segments = if closed { rings } else { rings - 1 };
    let n = sides as u32;
    for i in 0..segments {
        let next = (i + 1) % rings;
        let base = i as u32 * n;
        let next_base = next as u32 * n;
        for j in 0..n {
            let jn = (j + 1) % n;
            let a = base + j;
            let b = base + jn;
            let c = next_base + jn;
            let d = next_base + j;
            indices.push([a, b, c]);
            indices.push([a, c, d]);
        }
    }
}

fn finish(mut g: Geometry, sealed: bool) -> Result<Geometry> {
    ensure!(
        !g.positions.is_empty() && !g.indices.is_empty(),
        "shape has no faces; check points and caps"
    );
    ensure!(
        g.positions.iter().flatten().all(|v| v.is_finite()),
        "reduce dimensions to keep coordinates finite"
    );
    let len = g.positions.len();
    for tri in &g.indices {
        let [i, j, k] = *tri;
        ensure!(
            (i as usize) < len && (j as usize) < len && (k as usize) < len,
            "triangulation produced an invalid vertex index"
        );
        ensure!(
            i != j && j != k && i != k,
            "remove duplicate points to avoid degenerate triangles"
        );
        let a = Vec3::from_array(g.positions[i as usize]).as_dvec3();
        let b = Vec3::from_array(g.positions[j as usize]).as_dvec3();
        let c = Vec3::from_array(g.positions[k as usize]).as_dvec3();
        let n = (b - a).cross(c - a);
        let area2 = n.length_squared();
        ensure!(
            area2 > 0. && area2.is_finite(),
            "move points apart or closer to the origin to avoid degenerate triangles"
        );
    }
    if sealed {
        orient(&mut g);
    }
    Ok(g)
}

fn build_tube(
    points: &[Vec3],
    radii: &[f32],
    segs: usize,
    closed: bool,
    caps: bool,
    label: &str,
) -> Result<Geometry> {
    let frames = build_frames(points, closed, 0., label)?;
    let m = points.len();
    let n = segs;
    let segments = if closed { m } else { m - 1 };
    let verts = m * n;
    let side_tris = segments * n * 2;
    let add_caps = !closed && caps;
    let cap_tris = if add_caps { 2 * (n - 2) } else { 0 };
    check_size(verts, side_tris + cap_tris)?;
    let mut positions = Vec::with_capacity(verts);
    for i in 0..m {
        let frame = &frames[i];
        let center = points[i].as_dvec3();
        let radius = radii[i] as f64;
        let u = frame.u.as_dvec3();
        let v = frame.v.as_dvec3();
        for j in 0..n {
            let angle = std::f64::consts::TAU * j as f64 / n as f64;
            let (s, c) = angle.sin_cos();
            let p = center + (u * c + v * s) * radius;
            positions.push([p.x as f32, p.y as f32, p.z as f32]);
        }
    }
    let mut indices = Vec::with_capacity(side_tris + cap_tris);
    push_grid_faces(&mut indices, m, n, closed);
    if add_caps {
        let n = n as u32;
        let end = ((m - 1) * n as usize) as u32;
        for j in 1..n - 1 {
            let jn = j + 1;
            indices.push([0, jn, j]);
            indices.push([end, end + j, end + jn]);
        }
    }
    finish(Geometry { positions, indices }, closed || caps)
}

fn tube(a: &[Value], o: &Value) -> Result<Geometry> {
    let raw = parse_points3(arg(a, 0, "path")?, "path", 2, MAX_PATH)?;
    let closed = opt_flag(o, "closed", false)?;
    let caps = opt_flag(o, "caps", true)?;
    let segs = opt_count(o, "segs", DEFAULT_SEGS, 3, 4096)?;
    let raw_len = raw.len();
    let radii = match a.get(1) {
        None => vec![DEFAULT_RADIUS; raw_len],
        Some(v) if v.is_null() => vec![DEFAULT_RADIUS; raw_len],
        Some(v) => {
            if let Some(items) = v.as_array() {
                ensure!(
                    items.len() == raw_len,
                    "r: provide one positive radius per point"
                );
                let mut radii = Vec::with_capacity(raw_len);
                for item in items {
                    radii.push(positive(item, "r")?);
                }
                radii
            } else {
                vec![positive(v, "r")?; raw_len]
            }
        }
    };
    let (points, rs) = clean_path(raw, radii, closed)?;
    build_tube(&points, &rs, segs, closed, caps, "path")
}

fn arc_tube(a: &[Value], o: &Value) -> Result<Geometry> {
    let center = point(arg(a, 0, "center")?, "center")?;
    let rx = positive(arg(a, 1, "rx")?, "rx")?;
    let rz = positive(arg(a, 2, "rz")?, "rz")?;
    let start = num(arg(a, 3, "startDeg")?, "startDeg")?;
    let end = num(arg(a, 4, "endDeg")?, "endDeg")?;
    let r = match a.get(5) {
        None => DEFAULT_RADIUS,
        Some(v) if v.is_null() => DEFAULT_RADIUS,
        Some(v) => positive(v, "r")?,
    };
    ensure!(
        start.abs() <= MAX_DEGREES && end.abs() <= MAX_DEGREES,
        "startDeg/endDeg: use angles within ±1e6 degrees"
    );
    let sweep = end - start;
    ensure!(
        sweep.abs() > 1e-5,
        "arcTube: startDeg and endDeg must differ"
    );
    ensure!(
        sweep.abs() <= 360. + 1e-4,
        "arcTube: use a sweep of at most 360 degrees"
    );
    let full = (sweep.abs() - 360.).abs() <= 1e-4;
    let sweep = if full { 360_f32.copysign(sweep) } else { sweep };
    let segs = opt_count(o, "segs", 72, 3, 4096)?;
    let steps = if full {
        segs
    } else {
        ((sweep.abs() / 360.) * segs as f32).ceil().clamp(2., 4096.) as usize
    };
    let rings = if full { steps } else { steps + 1 };
    let mut points = Vec::with_capacity(rings);
    let c = center.as_dvec3();
    for i in 0..rings {
        let t = i as f64 / steps as f64;
        let angle = ((start as f64) + (sweep as f64) * t).to_radians();
        let (s, co) = angle.sin_cos();
        let p = c + DVec3::new(rx as f64 * co, 0., rz as f64 * s);
        points.push(to_vec3(p));
    }
    let radii = vec![r; rings];
    build_tube(
        &points,
        &radii,
        opt_count(o, "rings", DEFAULT_SEGS, 3, 1024)?,
        full,
        true,
        "arcTube",
    )
}

fn sweep_scales(v: Option<&Value>, n: usize) -> Result<Vec<f32>> {
    match v {
        None => Ok(vec![1.; n]),
        Some(v) if v.is_null() => Ok(vec![1.; n]),
        Some(v) => {
            if let Some(items) = v.as_array() {
                ensure!(
                    items.len() == n,
                    "scale: use one positive value per path point"
                );
                let mut scales = Vec::with_capacity(n);
                for item in items {
                    scales.push(positive(item, "scale")?);
                }
                Ok(scales)
            } else {
                let s = positive(v, "scale")?;
                Ok(vec![s; n])
            }
        }
    }
}

fn sweep(a: &[Value], o: &Value) -> Result<Geometry> {
    let mut profile = super::extrude::ring(&a[0])?;
    if super::extrude::area(&profile) < 0. {
        profile.reverse();
    }
    let tris = super::extrude::triangulate(&profile)?;
    let raw_path = parse_points3(arg(a, 1, "path")?, "path", 2, MAX_PATH)?;
    let closed = opt_flag(o, "closed", false)?;
    let scales = sweep_scales(o.get("scale"), raw_path.len())?;
    let (path, scales) = clean_path(raw_path, scales, closed)?;
    let twist_deg = opt_num(o, "twistDeg", 0.)?;
    ensure!(
        twist_deg.abs() <= MAX_DEGREES,
        "twistDeg: use an angle within ±1e6 degrees"
    );
    if closed {
        let turns = twist_deg / 360.;
        ensure!(
            (turns - turns.round()).abs() <= 1e-4,
            "closed path: twistDeg must be a multiple of 360"
        );
    }
    let frames = build_frames(&path, closed, twist_deg, "path")?;
    let m = path.len();
    let n = profile.len();
    let segments = if closed { m } else { m - 1 };
    let verts = m * n;
    let side_tris = segments * n * 2;
    let cap_est = if closed { 0 } else { 2 * (n - 2) };
    check_size(verts, side_tris + cap_est)?;
    let mut positions = Vec::with_capacity(verts);
    for i in 0..m {
        let frame = &frames[i];
        let center = path[i].as_dvec3();
        let u = frame.u.as_dvec3();
        let v = frame.v.as_dvec3();
        let scale = scales[i] as f64;
        for p in &profile {
            let q = center + (u * p[0] as f64 + v * p[1] as f64) * scale;
            positions.push([q.x as f32, q.y as f32, q.z as f32]);
        }
    }
    let mut indices = Vec::with_capacity(side_tris + cap_est);
    push_grid_faces(&mut indices, m, n, closed);
    if !closed {
        let end = ((m - 1) * n) as u32;
        for &[i, j, k] in &tris {
            indices.push([i, k, j]);
            indices.push([end + i, end + j, end + k]);
        }
    }
    finish(Geometry { positions, indices }, true)
}

fn parse_rings(v: &Value) -> Result<Vec<Vec<Vec3>>> {
    let items = v
        .as_array()
        .ok_or_else(|| anyhow!("rings: use an array of [x,y,z] rings"))?;
    ensure!(
        (2..=MAX_RINGS).contains(&items.len()),
        "rings: provide 2..={MAX_RINGS} [x,y,z] rings"
    );
    let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(items.len());
    let mut ring_points = 0;
    let mut total = 0usize;
    for (i, item) in items.iter().enumerate() {
        let label = format!("rings[{i}]");
        let raw_items = item
            .as_array()
            .ok_or_else(|| anyhow!("{label}: use an array of [x,y,z] points"))?;
        ensure!(
            (3..=MAX_RING_POINTS).contains(&raw_items.len()),
            "{label}: provide 3..={MAX_RING_POINTS} [x,y,z] points"
        );
        if !rings.is_empty() {
            ensure!(
                raw_items.len() == ring_points || raw_items.len() == ring_points + 1,
                "rings: every ring must have {ring_points} points"
            );
        }
        total = total
            .checked_add(raw_items.len())
            .ok_or_else(|| anyhow!("rings: reduce total ring points to at most 1000000"))?;
        ensure!(
            total <= 1_000_000,
            "rings: reduce total ring points to at most 1000000"
        );
        let raw = parse_points3(item, &label, 3, MAX_RING_POINTS)?;
        let mut ring = Vec::with_capacity(raw.len());
        for p in raw {
            if ring.last() != Some(&p) {
                ring.push(p);
            }
        }
        while ring.len() > 1 && ring.last() == ring.first() {
            ring.pop();
        }
        ensure!(ring.len() >= 3, "{label}: use at least 3 distinct points");
        let normal = newell_normal(&ring);
        let length = normal.length();
        let span = extent3(&ring);
        ensure!(
            span > 0. && length.is_finite() && length > 1e-12 * span * span,
            "{label}: use a nondegenerate ring"
        );
        if rings.is_empty() {
            ring_points = ring.len();
        } else {
            ensure!(
                ring.len() == ring_points,
                "rings: every ring must have {ring_points} points"
            );
        }
        check_size((i + 1) * ring_points, 0)?;
        rings.push(ring);
    }
    Ok(rings)
}

fn loft_cap_tris(ring: &[Vec3], label: &str) -> Result<Vec<[u32; 3]>> {
    let normal = newell_normal(ring);
    let length = normal.length();
    let span = extent3(ring);
    ensure!(
        span > 0. && length.is_finite() && length > 1e-12 * span * span,
        "{label}: use a nondegenerate ring"
    );
    let unit = normal / length;
    let (u, v) = initial_frame(to_vec3(unit));
    let centroid = ring.iter().fold(DVec3::ZERO, |acc, p| acc + p.as_dvec3()) / ring.len() as f64;
    let ud = u.as_dvec3();
    let vd = v.as_dvec3();
    let mut flat = Vec::with_capacity(ring.len());
    for p in ring {
        let d = p.as_dvec3() - centroid;
        flat.push([d.dot(ud) as f32, d.dot(vd) as f32]);
    }
    ensure!(
        flat.iter().flatten().all(|v| v.is_finite()),
        "{label}: reduce coordinates to keep the cap finite"
    );
    let tris = super::extrude::triangulate(&flat).map_err(|e| anyhow!("{label}: {e}"))?;
    ensure!(
        !tris.is_empty(),
        "{label}: triangulation produced no cap triangles"
    );
    for tri in &tris {
        ensure!(
            tri.iter().all(|&i| (i as usize) < ring.len()),
            "{label}: triangulation produced an invalid vertex index"
        );
    }
    Ok(tris)
}

fn loft(a: &[Value], o: &Value) -> Result<Geometry> {
    let rings = parse_rings(arg(a, 0, "rings")?)?;
    let closed = opt_flag(o, "closed", false)?;
    let cap_start = opt_flag(o, "capStart", true)?;
    let cap_end = opt_flag(o, "capEnd", true)?;
    if closed {
        ensure!(
            rings.len() >= 3,
            "rings: use at least three rings for a closed loft"
        );
    }
    let m = rings.len();
    let n = rings[0].len();
    let segments = if closed { m } else { m - 1 };
    let verts = m * n;
    let side_tris = segments * n * 2;
    let do_start = !closed && cap_start;
    let do_end = !closed && cap_end;
    let cap_tris = (usize::from(do_start) + usize::from(do_end)) * (n - 2);
    check_size(verts, side_tris + cap_tris)?;
    let mut positions = Vec::with_capacity(verts);
    for ring in &rings {
        for p in ring {
            positions.push(p.to_array());
        }
    }
    let mut indices = Vec::with_capacity(side_tris + cap_tris);
    push_grid_faces(&mut indices, m, n, closed);
    if do_start {
        let tris = loft_cap_tris(&rings[0], "rings[0]")?;
        for &[i, j, k] in &tris {
            indices.push([i, k, j]);
        }
    }
    if do_end {
        let label = format!("rings[{}]", m - 1);
        let tris = loft_cap_tris(&rings[m - 1], &label)?;
        let base = ((m - 1) * n) as u32;
        for &[i, j, k] in &tris {
            indices.push([base + i, base + j, base + k]);
        }
    }
    if !(closed || cap_start && cap_end) {
        let center = |r: &[Vec3]| r.iter().map(|p| p.as_dvec3()).sum::<DVec3>() / r.len() as f64;
        if newell_normal(&rings[0]).dot(center(&rings[1]) - center(&rings[0])) < 0. {
            for tri in &mut indices {
                tri.swap(1, 2);
            }
        }
    }
    check_size(positions.len(), indices.len())?;
    finish(
        Geometry { positions, indices },
        closed || (cap_start && cap_end),
    )
}

pub(super) fn build(kind: &str, a: &[Value], o: &Value) -> Result<Geometry> {
    match kind {
        "tube" => tube(a, o),
        "arcTube" => arc_tube(a, o),
        "sweep" => sweep(a, o),
        "loft" => loft(a, o),
        _ => bail!("unsupported shape builder {kind}"),
    }
}

pub(super) fn spline(a: &[Value]) -> Result<Value> {
    let items = arg(a, 0, "points")?
        .as_array()
        .ok_or_else(|| anyhow!("points: use an array of [x,y] or [x,y,z] points"))?;
    ensure!(
        (2..=MAX_SPLINE_POINTS).contains(&items.len()),
        "points: provide 2..={MAX_SPLINE_POINTS} points"
    );
    let dim = items[0]
        .as_array()
        .map(|p| p.len())
        .ok_or_else(|| anyhow!("points[0]: use [x,y] or [x,y,z]"))?;
    ensure!(dim == 2 || dim == 3, "points[0]: use [x,y] or [x,y,z]");
    let mut pts = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let label = format!("points[{i}]");
        let coords = item
            .as_array()
            .ok_or_else(|| anyhow!("{label}: use [x,y] or [x,y,z]"))?;
        ensure!(
            coords.len() == dim,
            "{label}: use the same dimension as the first point"
        );
        let mut p = [0.; 3];
        for (k, coord) in coords.iter().enumerate() {
            p[k] = num(coord, &label)? as f64;
        }
        pts.push(p);
    }
    let samples = count(a.get(1).unwrap_or(&Value::Null), 8, 1, 256, "samples")?;
    let total = (pts.len() - 1)
        .checked_mul(samples)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| anyhow!("spline: too many output points; reduce points or samples"))?;
    ensure!(
        total <= MAX_SPLINE_OUTPUT,
        "spline: reduce points or samples to stay under {MAX_SPLINE_OUTPUT} output points"
    );
    let mut out = Vec::with_capacity(total);
    for span in 0..pts.len() - 1 {
        let p0 = if span == 0 { pts[0] } else { pts[span - 1] };
        let p1 = pts[span];
        let p2 = pts[span + 1];
        let p3 = if span + 2 < pts.len() {
            pts[span + 2]
        } else {
            pts[pts.len() - 1]
        };
        for step in 0..samples {
            let t = step as f64 / samples as f64;
            let t2 = t * t;
            let t3 = t2 * t;
            let mut q = [0.; 3];
            for k in 0..dim {
                let v = 0.5
                    * ((2. * p1[k])
                        + (-p0[k] + p2[k]) * t
                        + (2. * p0[k] - 5. * p1[k] + 4. * p2[k] - p3[k]) * t2
                        + (-p0[k] + 3. * p1[k] - 3. * p2[k] + p3[k]) * t3);
                ensure!(
                    v.is_finite() && (v as f32).is_finite(),
                    "reduce control point coordinates to keep spline finite"
                );
                q[k] = v as f32;
            }
            out.push(if dim == 2 {
                json!([q[0], q[1]])
            } else {
                json!([q[0], q[1], q[2]])
            });
        }
    }
    let last = pts[pts.len() - 1];
    out.push(if dim == 2 {
        json!([last[0] as f32, last[1] as f32])
    } else {
        json!([last[0] as f32, last[1] as f32, last[2] as f32])
    });
    Ok(Value::Array(out))
}
