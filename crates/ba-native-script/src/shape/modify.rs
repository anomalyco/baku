//! Surface thickening, subdivision, deformation, plane cleave, mirror/flip, grid and datum detailing.
use super::{bounds, check_size, count, diag, flag, num, orient, positive};
use crate::{Geometry, boolean};
use anyhow::{Context, Result, ensure};
use glam::{DMat3, DVec3, Mat4, Vec3};
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn axis_index(s: &str) -> Result<usize> {
    match s {
        "x" | "X" => Ok(0),
        "y" | "Y" => Ok(1),
        "z" | "Z" => Ok(2),
        other => Err(diag::unknown("BA302", "axis", other, &["x", "y", "z"], |h| format!("\"{h}\""))),
    }
}

fn dir_vec(s: &str) -> Result<Vec3> {
    match s {
        "+x" | "x" | "right" => Ok(Vec3::X),
        "-x" | "left" => Ok(Vec3::NEG_X),
        "+y" | "y" | "back" => Ok(Vec3::Y),
        "-y" | "front" => Ok(Vec3::NEG_Y),
        "+z" | "z" | "top" => Ok(Vec3::Z),
        "-z" | "bottom" => Ok(Vec3::NEG_Z),
        other => Err(diag::unknown(
            "BA307",
            "direction",
            other,
            &["+x", "-x", "+y", "-y", "+z", "-z", "front", "back", "left", "right", "top", "bottom"],
            |h| format!("\"{h}\""),
        )),
    }
}

/// Simple midpoint subdivision on edges longer than `max_edge` so coarse boxes bend smoothly.
fn subdivide_long_edges(g: &Geometry, max_edge: f32) -> Result<Geometry> {
    let mut positions = g.positions.clone();
    let mut indices = g.indices.clone();
    for _pass in 0..5 {
        let mut any_long = false;
        for &[a, b, c] in &indices {
            let pa = Vec3::from_array(positions[a as usize]);
            let pb = Vec3::from_array(positions[b as usize]);
            let pc = Vec3::from_array(positions[c as usize]);
            if pa.distance(pb) > max_edge || pb.distance(pc) > max_edge || pc.distance(pa) > max_edge {
                any_long = true;
                break;
            }
        }
        if !any_long || indices.len().checked_mul(4).is_none_or(|n| u32::try_from(n).is_err()) {
            break;
        }
        let mut mids = std::collections::HashMap::<(u32, u32), u32>::new();
        let mut mid_of = |positions: &mut Vec<[f32; 3]>, u: u32, v: u32| -> u32 {
            let key = (u.min(v), u.max(v));
            if let Some(&m) = mids.get(&key) {
                return m;
            }
            let pu = Vec3::from_array(positions[u as usize]);
            let pv = Vec3::from_array(positions[v as usize]);
            let m = positions.len() as u32;
            positions.push(((pu + pv) * 0.5).to_array());
            mids.insert(key, m);
            m
        };
        let mut next = Vec::with_capacity(indices.len() * 4);
        for [a, b, c] in indices {
            let ab = mid_of(&mut positions, a, b);
            let bc = mid_of(&mut positions, b, c);
            let ca = mid_of(&mut positions, c, a);
            next.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
        }
        indices = next;
    }
    Ok(Geometry { positions, indices })
}

pub(super) fn deform(g: &Geometry, a: &[Value], o: &Value) -> Result<Geometry> {
    let kind = a.first().and_then(Value::as_str).unwrap_or_default();
    let ax = axis_index(o.get("axis").and_then(Value::as_str).unwrap_or("x"))?;
    let (lo, hi) = bounds(g);
    let span = (hi[ax] - lo[ax]).max(1e-6);
    let origin = o.get("origin").map(|v| num(v, "origin")).transpose()?.unwrap_or((lo[ax] + hi[ax]) * 0.5);
    match kind {
        "bend" => {
            let angle_deg = o.get("angle").map(|v| num(v, "angle")).transpose()?.unwrap_or(0.);
            if angle_deg.abs() < 1e-4 {
                return Ok(g.clone());
            }
            let towards = dir_vec(o.get("towards").and_then(Value::as_str).unwrap_or(if ax == 2 { "+x" } else { "+z" }))?;
            let up_ax = towards.abs().max_position();
            ensure!(up_ax != ax, "error[BA302]: bend 'towards' direction must be perpendicular to bend 'axis'");
            let sign = towards[up_ax].signum();
            let rad = angle_deg.to_radians();
            let radius = o.get("radius").map(|v| positive(v, "radius")).transpose()?.unwrap_or(span / rad.abs());
            let k = rad.signum() / radius;
            let refined = subdivide_long_edges(g, (span / 20.).max(radius * 0.08))?;
            let mid_up = (lo[up_ax] + hi[up_ax]) * 0.5;
            let mut out = refined;
            for p in &mut out.positions {
                let s = p[ax] - origin;
                let h = (p[up_ax] - mid_up) * sign;
                let theta = s * k;
                let r = (1. / k) - h;
                p[ax] = origin + r * theta.sin();
                p[up_ax] = mid_up + sign * ((1. / k) - r * theta.cos());
            }
            orient(&mut out);
            Ok(out)
        }
        "twist" => {
            let angle_deg = o.get("angle").map(|v| num(v, "angle")).transpose()?.unwrap_or(0.);
            if angle_deg.abs() < 1e-4 {
                return Ok(g.clone());
            }
            let (u, v) = ((ax + 1) % 3, (ax + 2) % 3);
            let cu = (lo[u] + hi[u]) * 0.5;
            let cv = (lo[v] + hi[v]) * 0.5;
            let mut out = subdivide_long_edges(g, (span / 18.).max(1e-3))?;
            let rad = angle_deg.to_radians();
            for p in &mut out.positions {
                let t = (p[ax] - origin) / span;
                let (s, c) = (rad * t).sin_cos();
                let du = p[u] - cu;
                let dv = p[v] - cv;
                p[u] = cu + du * c - dv * s;
                p[v] = cv + du * s + dv * c;
            }
            orient(&mut out);
            Ok(out)
        }
        "taper" => {
            let factor = o.get("factor").map(|v| num(v, "factor")).transpose()?.unwrap_or(1.);
            ensure!(factor > 0., "error[BA302]: taper factor must be positive");
            let (u, v) = ((ax + 1) % 3, (ax + 2) % 3);
            let cu = (lo[u] + hi[u]) * 0.5;
            let cv = (lo[v] + hi[v]) * 0.5;
            let mut out = g.clone();
            for p in &mut out.positions {
                let t = ((p[ax] - lo[ax]) / span).clamp(0., 1.);
                let s = 1. + (factor - 1.) * t;
                p[u] = cu + (p[u] - cu) * s;
                p[v] = cv + (p[v] - cv) * s;
            }
            orient(&mut out);
            Ok(out)
        }
        other => Err(diag::unknown("BA301", "deform kind", other, &["bend", "twist", "taper"], |h| format!(".deform(\"{h}\", {{ axis: \"x\", angle: 25 }})"))),
    }
}

pub(super) fn cleave(g: &Geometry, a: &[Value], o: &Value) -> Result<Geometry> {
    let ax = axis_index(a.first().and_then(Value::as_str).unwrap_or_default())?;
    let at = num(a.get(1).unwrap_or(&Value::Null), "at")?;
    let keep = o.get("keep").and_then(Value::as_str).unwrap_or("+");
    let keep_plus = match keep {
        "+" | "pos" | "positive" => true,
        "-" | "neg" | "negative" => false,
        other => return Err(diag::unknown("BA302", "keep side", other, &["+", "-"], |h| format!("{{ keep: \"{h}\" }}"))),
    };
    let mut n = Vec3::ZERO;
    n[ax] = 1.;
    boolean::trim_plane(g, n, at, keep_plus)
}

pub(super) fn flip(g: &Geometry, a: &[Value], o: &Value) -> Result<Geometry> {
    let ax = axis_index(a.first().and_then(Value::as_str).unwrap_or_default())?;
    let about = o.get("about").map(|v| num(v, "about")).transpose()?.unwrap_or(0.);
    let mut out = g.clone();
    for p in &mut out.positions {
        p[ax] = 2. * about - p[ax];
    }
    for t in &mut out.indices {
        t.swap(1, 2);
    }
    Ok(out)
}

/// Mirror returns original + reflected copy (the 90% modeling case), unioning overlapping halves.
pub(super) fn mirror_pair(g: &Geometry, a: &[Value], o: &Value) -> Result<Geometry> {
    let reflected = flip(g, a, o)?;
    let (a0, a1) = bounds(g);
    let (b0, b1) = bounds(&reflected);
    let overlap = a0.x <= b1.x + 1e-4 && b0.x <= a1.x + 1e-4
        && a0.y <= b1.y + 1e-4 && b0.y <= a1.y + 1e-4
        && a0.z <= b1.z + 1e-4 && b0.z <= a1.z + 1e-4;
    if overlap
        && let Ok(merged) = boolean::combine(g, &reflected, "add")
    {
        return Ok(merged);
    }
    super::placement::join(&[g, &reflected])
}

pub(super) fn grid(g: &Geometry, a: &[Value]) -> Result<Geometry> {
    let nx = count(a.first().unwrap_or(&Value::Null), 1, 1, usize::MAX, "nx")?;
    let ny = count(a.get(1).unwrap_or(&Value::Null), 1, 1, usize::MAX, "ny")?;
    let dx = num(a.get(2).unwrap_or(&Value::Null), "dx")?;
    let dy = num(a.get(3).unwrap_or(&Value::Null), "dy")?;
    let n = nx.checked_mul(ny).context("grid count overflow")?;
    check_size(g.positions.len().checked_mul(n).context("grid vertex overflow")?, g.indices.len().checked_mul(n).context("grid triangle overflow")?)?;
    let mut transforms = Vec::with_capacity(n);
    let ox = (nx as f32 - 1.) * 0.5 * dx;
    let oy = (ny as f32 - 1.) * 0.5 * dy;
    for ix in 0..nx {
        for iy in 0..ny {
            transforms.push(Mat4::from_translation(Vec3::new(ix as f32 * dx - ox, iy as f32 * dy - oy, 0.)));
        }
    }
    let groups = boolean::copy_groups(g, &transforms)?;
    let mut out = Geometry::default();
    let append = |out: &mut Geometry, src: &Geometry, m: Mat4| {
        let base = out.positions.len() as u32;
        out.positions.extend(src.positions.iter().map(|p| m.transform_point3(Vec3::from_array(*p)).to_array()));
        out.indices.extend(src.indices.iter().map(|t| t.map(|v| v + base)));
    };
    if groups.disjoint {
        for m in transforms {
            append(&mut out, g, m);
        }
    } else {
        for grp in groups.iter() {
            if let &[idx] = grp {
                append(&mut out, g, transforms[idx]);
            } else {
                let merged = boolean::union_copies(g, &transforms, grp)?;
                append(&mut out, &merged, Mat4::IDENTITY);
            }
        }
    }
    Ok(out)
}

/// Face basis (origin at bbox face center, u = right, v = up, n = outward normal).
pub(super) fn face_frame(g: &Geometry, side: &str) -> Result<(Vec3, Vec3, Vec3, Vec3, f32, f32)> {
    let (lo, hi) = bounds(g);
    let mid = (lo + hi) * 0.5;
    let sz = hi - lo;
    Ok(match side {
        "front" | "-y" => (Vec3::new(mid.x, lo.y, mid.z), Vec3::X, Vec3::Z, Vec3::NEG_Y, sz.x, sz.z),
        "back" | "+y" => (Vec3::new(mid.x, hi.y, mid.z), Vec3::NEG_X, Vec3::Z, Vec3::Y, sz.x, sz.z),
        "right" | "+x" => (Vec3::new(hi.x, mid.y, mid.z), Vec3::Y, Vec3::Z, Vec3::X, sz.y, sz.z),
        "left" | "-x" => (Vec3::new(lo.x, mid.y, mid.z), Vec3::NEG_Y, Vec3::Z, Vec3::NEG_X, sz.y, sz.z),
        "top" | "+z" => (Vec3::new(mid.x, mid.y, hi.z), Vec3::X, Vec3::Y, Vec3::Z, sz.x, sz.y),
        "bottom" | "-z" => (Vec3::new(mid.x, mid.y, lo.z), Vec3::X, Vec3::NEG_Y, Vec3::NEG_Z, sz.x, sz.y),
        other => return Err(diag::unknown(
            "BA307",
            "face",
            other,
            &["front", "back", "left", "right", "top", "bottom"],
            |h| format!("\"{h}\""),
        )),
    })
}

fn orient_to_frame(g: &mut Geometry, origin: Vec3, u: Vec3, v: Vec3, n: Vec3) {
    for p in &mut g.positions {
        let q = origin + u * p[0] + v * p[1] + n * p[2];
        *p = q.to_array();
    }
    orient(g);
}

pub(super) fn detail(g: &Geometry, kind: &str, a: &[Value], o: &Value) -> Result<Geometry> {
    let side = a.first().and_then(Value::as_str).unwrap_or_default();
    let (origin, u, v, n, fw, fh) = face_frame(g, side)?;
    let (lo, hi) = bounds(g);
    let sz = hi - lo;
    let thickness = n.abs().dot(sz).max(1e-4);
    let off = o.get("offset").and_then(Value::as_array).filter(|x| x.len() == 2);
    let ou = off.map(|x| num(&x[0], "offset[0]")).transpose()?.unwrap_or(0.);
    let ov = off.map(|x| num(&x[1], "offset[1]")).transpose()?.unwrap_or(0.);
    let center = origin + u * ou + v * ov;
    let pierce = (thickness * 0.05).max(0.002);
    match kind {
        "recess" | "hole" => {
            let shape = if kind == "hole" {
                "circle"
            } else {
                o.get("shape").and_then(Value::as_str).unwrap_or("rect")
            };
            let through = o.get("through").and_then(Value::as_bool).unwrap_or(false)
                || o.get("depth").and_then(Value::as_str) == Some("through")
                || (kind == "hole" && o.get("depth").is_none());
            let depth = if through {
                thickness + pierce * 2.
            } else {
                positive(&o["depth"], "depth")?
            };
            let cz = if through { -thickness * 0.5 } else { (pierce - depth) * 0.5 };
            let ch = if through { depth } else { depth + pierce };
            let mut cutter = match shape {
                "circle" => {
                    let r = positive(&o["r"], "r")?;
                    super::solids::build("cyl", &[json!(r), json!(ch)], &json!({"segs": 40}))?
                }
                "slot" => {
                    let w = o.get("w").or_else(|| o.get("len")).map(|v| positive(v, "w")).transpose()?.unwrap_or(fw * 0.4);
                    let h = positive(&o["h"], "h")?;
                    let r = w.min(h) * 0.49;
                    super::solids::build("rbox", &[json!(w), json!(h), json!(ch), json!({"xy": r, "top": 0, "bottom": 0})], &json!({"segs": 8}))?
                }
                _ => {
                    let w = positive(&o["w"], "w")?;
                    let h = positive(&o["h"], "h")?;
                    let r = o.get("r").map(|v| num(v, "r")).transpose()?.unwrap_or(0.);
                    if r > 0. {
                        super::solids::build("rbox", &[json!(w), json!(h), json!(ch), json!({"xy": r, "top": 0, "bottom": 0})], &json!({"segs": 8}))?
                    } else {
                        super::solids::build("box", &[json!(w), json!(h), json!(ch)], &json!({}))?
                    }
                }
            };
            orient_to_frame(&mut cutter, center + n * cz, u, v, n);
            boolean::combine(g, &cutter, "cut")
        }
        "louver" => {
            let cnt = count(&o["count"], 5, 1, usize::MAX, "count")?;
            let w = positive(&o["w"], "w")?;
            let h = positive(&o["h"], "h")?;
            let depth = o.get("depth").map(|v| positive(v, "depth")).transpose()?.unwrap_or((thickness * 0.25).min(0.015));
            let gap = o.get("gap").map(|v| positive(v, "gap")).transpose()?.unwrap_or(h * 1.4);
            let total_h = (cnt as f32 - 1.) * (h + gap) + h;
            let _ = fh;
            let r = (h * 0.45).min(w * 0.25);
            let slot_base = super::solids::build(
                "rbox",
                &[json!(w), json!(h), json!(depth + pierce), json!({"xy": r, "top": 0, "bottom": 0})],
                &json!({"segs": 6}),
            )?;
            let mut cur = g.clone();
            let mut all_slots = Geometry::default();
            for i in 0..cnt {
                let dv = -total_h * 0.5 + h * 0.5 + i as f32 * (h + gap);
                let mut s = slot_base.clone();
                orient_to_frame(&mut s, center + v * dv + n * ((pierce - depth) * 0.5), u, v, n);
                let base = all_slots.positions.len() as u32;
                all_slots.positions.extend(s.positions);
                all_slots.indices.extend(s.indices.into_iter().map(|t| t.map(|x| x + base)));
            }
            cur = boolean::combine(&cur, &all_slots, "cut")?;
            Ok(cur)
        }
        _ => anyhow::bail!("error[BA301]: unknown detail op '{kind}'"),
    }
}

pub(super) fn apply(g: &Geometry, kind: &str, a: &[Value], o: &Value) -> Result<Geometry> {
    if kind == "subsurf" {
        let levels = count(a.first().unwrap_or(&Value::Null), 1, 0, 16, "levels")?;
        return crate::modifiers::subdivide(g, levels as u32);
    }
    let thickness = positive(&a[0], "thickness")?;
    let open_face = o.get("open").and_then(Value::as_str);
    let open = kind == "shell"
        && open_face.map_or_else(|| flag(&o["openTop"], true, "openTop"), |s| Ok(s != "none"))?;
    let open_dir = match open_face.unwrap_or("top") {
        "none" => Vec3::ZERO,
        other => dir_vec(other)?,
    };
    let (lo, hi) = bounds(g);
    let extent = hi - lo;
    if kind == "shell" {
        ensure!(
            thickness * 2. < extent.x.min(extent.y).max(1e-5) * 1.001,
            "error[BA302]: shell thickness ({thickness}) is too large for extent ({:.4} x {:.4} x {:.4})",
            extent.x, extent.y, extent.z
        );
    }
    let ax = open_dir.abs().max_position();
    let target_ext = if open_dir[ax] >= 0. { hi[ax] } else { lo[ax] };
    let tol = extent[ax].max(1e-5) * 1e-4;
    let on_open = |i: u32| (g.positions[i as usize][ax] - target_ext).abs() <= tol;
    let planar = open && g.indices.iter().any(|t| t.iter().copied().all(on_open));
    let mut edges = BTreeMap::new();
    let mut planes = vec![(DMat3::ZERO, DVec3::ZERO); g.positions.len()];
    let mut faces = Vec::new();
    let mut normals = Vec::new();
    for &face in &g.indices {
        let [pa, pb, pc] = face.map(|i| Vec3::from_array(g.positions[i as usize]).as_dvec3());
        let Some(n) = (pb - pa).cross(pc - pa).try_normalize() else {
            anyhow::bail!("error[BA305]: remove degenerate triangles before thickening")
        };
        if open
            && (if planar {
                face.iter().copied().all(on_open)
            } else {
                n.dot(open_dir.as_dvec3()) > 0. && face.iter().copied().any(on_open)
            })
        {
            continue;
        }
        faces.push(face);
        normals.push(n);
        for j in 0..3 {
            let (x, y) = (face[j], face[(j + 1) % 3]);
            let entry = edges.entry((x.min(y), x.max(y))).or_insert((x, y, 0));
            entry.2 += 1;
            ensure!(entry.2 <= 2, "error[BA305]: use a manifold surface for thickening");
            let (lhs, rhs) = &mut planes[x as usize];
            *lhs += DMat3::from_cols(n * n.x, n * n.y, n * n.z);
            *rhs += n;
        }
    }
    ensure!(!faces.is_empty(), "error[BA302]: use solidify(t) for a flat surface");
    let boundary = edges.values().filter(|e| e.2 == 1).count();
    let layer = planes.iter().filter(|(m, _)| *m != DMat3::ZERO).count();
    check_size(layer * 2, faces.len() * 2 + boundary * 2)?;
    let mut remap = vec![0; planes.len()];
    let mut positions = vec![[0.; 3]; 2 * layer];
    let mut i = 0;
    for (idx, (lhs, rhs)) in planes.into_iter().enumerate() {
        if lhs == DMat3::ZERO {
            continue;
        }
        remap[idx] = i as u32;
        let shift = (lhs + DMat3::IDENTITY * 1e-8).inverse() * rhs;
        ensure!(shift.is_finite() && shift.length() <= 50., "error[BA305]: round sharp folds before thickening");
        let p = Vec3::from_array(g.positions[idx]).as_dvec3();
        positions[i] = g.positions[idx];
        positions[i + layer] = (p - shift * f64::from(thickness)).as_vec3().to_array();
        i += 1;
    }
    let layer = layer as u32;
    let mut indices = Vec::with_capacity(faces.len() * 2 + boundary * 2);
    let mut inner = Geometry { positions, indices: Vec::with_capacity(faces.len()) };
    for face in faces {
        let [pa, pb, pc] = face.map(|v| remap[v as usize]);
        indices.push([pa, pb, pc]);
        inner.indices.push([pa + layer, pb + layer, pc + layer]);
    }
    super::edges::retessellate(&mut inner, &normals)
        .context("reduce thickness below the local corner radius to avoid folding an inner wall")?;
    let positions = inner.positions;
    indices.extend(inner.indices.into_iter().map(|[pa, pb, pc]| [pc, pb, pa]));
    for (x, y, cnt) in edges.into_values() {
        if cnt == 1 {
            let (pa, pb) = (remap[x as usize], remap[y as usize]);
            indices.extend([[pa, pa + layer, pb + layer], [pa, pb + layer, pb]]);
        }
    }
    let mut out = Geometry { positions, indices };
    orient(&mut out);
    super::require_solid(out, "reduce thickness or remove self-intersections")
}