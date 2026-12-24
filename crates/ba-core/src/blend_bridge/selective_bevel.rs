//! Selective edge bevel for authored manifold cages.
//!
//! Only edges whose adjacent face normals exceed Blender's angle limit are
//! beveled. Face boundaries are offset by the requested width, selected
//! edges receive circular profile strips, and the remaining vertex holes are
//! capped. Anything outside this closed-manifold edge-mode domain is rejected
//! before producing a partial mesh.

use std::collections::{BTreeMap, HashMap};
use std::f32::consts::PI;

use anyhow::{Context, Result, anyhow, bail, ensure};
use ba_geonodes_gpu::{Bevel, BevelMode, Engine, Mesh as Cage, Topology};
use glam::{Vec2, Vec3, Vec4};

#[path = "bevel_geometry.rs"]
pub(super) mod bevel_geometry;
use bevel_geometry::{BevelGeometryOptions, BevelProfile, edge_weight_map};

type Uv = [f32; 2];

#[derive(Clone, Copy)]
struct EdgeOcc {
    face: usize,
    corner: usize,
    from: u32,
    to: u32,
}

struct Edge {
    a: u32,
    b: u32,
    occ: [Option<EdgeOcc>; 2],
    selected: bool,
}

impl Edge {
    fn other(&self, v: u32) -> u32 {
        if self.a == v { self.b } else { self.a }
    }
}

#[derive(Clone, Copy)]
struct QPoint {
    id: u32,
    t: f32,
}

struct OutFace {
    verts: Vec<u32>,
    uvs: Vec<Uv>,
    material: u32,
    smooth: u32,
}

fn face_normal(pos: &[Vec3], face: &[u32]) -> Result<Vec3> {
    let mut n = glam::DVec3::ZERO;
    let mut prev = pos[face[face.len() - 1] as usize].as_dvec3();
    for &v in face {
        let cur = pos[v as usize].as_dvec3();
        n.x += (prev.y - cur.y) * (prev.z + cur.z);
        n.y += (prev.z - cur.z) * (prev.x + cur.x);
        n.z += (prev.x - cur.x) * (prev.y + cur.y);
        prev = cur;
    }
    let n = n.normalize_or_zero().as_vec3();
    ensure!(
        n.is_finite() && n.length_squared() > 0.5,
        "degenerate bevel face"
    );
    Ok(n)
}

/// Intersect the inward-offset lines of the two face edges at one corner.
fn corner_point(
    pos: &[Vec3],
    face: &[u32],
    k: usize,
    normal: Vec3,
    off_in: f32,
    off_out: f32,
) -> Result<Vec3> {
    let n = face.len();
    let prev = pos[face[(k + n - 1) % n] as usize];
    let cur = pos[face[k] as usize];
    let next = pos[face[(k + 1) % n] as usize];
    let d_in = (cur - prev).normalize_or_zero();
    let d_out = (next - cur).normalize_or_zero();
    ensure!(
        d_in.length_squared() > 0.5 && d_out.length_squared() > 0.5,
        "degenerate bevel edge"
    );
    if off_in == 0.0 && off_out == 0.0 {
        return Ok(cur);
    }
    let n_in = normal.cross(d_in).normalize_or_zero();
    let n_out = normal.cross(d_out).normalize_or_zero();
    ensure!(
        n_in.length_squared() > 0.5 && n_out.length_squared() > 0.5,
        "degenerate bevel face normal"
    );
    let a = cur + n_in * off_in;
    let b = cur + n_out * off_out;
    let denom = d_in.cross(d_out).dot(normal);
    let out = if denom.abs() > 1e-6 {
        let t = (b - a).cross(d_out).dot(normal) / denom;
        a + d_in * t
    } else if n_in.dot(n_out) > 0.0 {
        // Straight collinear edges share one offset line; do not double the
        // width on a duplicated normal.
        cur + n_in * off_in.max(off_out)
    } else {
        cur + n_in * off_in + n_out * off_out
    };
    ensure!(out.is_finite(), "non-finite bevel offset");
    Ok(out)
}

fn project_to_edge_line(a: Vec3, b: Vec3, p0: Vec3, p1: Vec3) -> Vec3 {
    let d1 = b - a;
    let d2 = p1 - p0;
    let w0 = a - p0;
    let aa = d1.dot(d1);
    if aa <= 1e-16 {
        return a;
    }
    let bb = d1.dot(d2);
    let cc = d2.dot(d2);
    let dd = d1.dot(w0);
    let ee = d2.dot(w0);
    let denom = aa * cc - bb * bb;
    let t = if cc > 1e-16 && denom.abs() > 1e-12 {
        (bb * ee - cc * dd) / denom
    } else {
        let mid = (p0 + p1) * 0.5;
        (mid - a).dot(d1) / aa
    };
    a + d1 * t
}

fn lerp_uv(a: Uv, b: Uv, t: f32) -> Uv {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

// A corner travels linearly with width. Its signed projected area is
// quadratic. Limit at the *first* positive root, since a face can invert
// and invert again before the requested width.
fn turn_limit(triple: [(Vec3, Vec3); 3], normal: Vec3) -> f32 {
    let [(p, dp), (q, dq), (r, dr)] = triple.map(|(p, d)| (p.as_dvec3(), d.as_dvec3()));
    let (u, v) = (q - p, r - q);
    let (du, dv) = (dq - dp, dr - dq);
    let n = normal.as_dvec3();
    let a = du.cross(dv).dot(n);
    let b = (du.cross(v) + u.cross(dv)).dot(n);
    let c = u.cross(v).dot(n);
    let disc = b * b - 4. * a * c;
    if disc < 0. {
        return f32::INFINITY;
    }
    // Stable quadratic roots; zero denominators yield a non-finite
    // candidate and the other expression handles a linear polynomial.
    let h = -0.5 * (b + disc.sqrt().copysign(b));
    [h / a, c / h]
        .into_iter()
        .filter(|&w| w > 0. && w.is_finite())
        .fold(f64::INFINITY, f64::min) as f32
}

#[derive(Clone, Copy, Debug)]
pub(super) enum BevelLimit<'a> {
    Angle(f32),
    Weight { weights: &'a [(u32, u32, f32)] },
    None,
}

pub(super) fn apply(
    engine: &Engine,
    cage: &Cage,
    uv: &mut Vec<Uv>,
    bevel: &Bevel,
    angle: f32,
    remaining: &mut usize,
) -> Result<Cage> {
    apply_with_options(
        engine,
        cage,
        uv,
        bevel,
        &BevelGeometryOptions::default(),
        BevelLimit::Angle(angle),
        remaining,
    )
}

pub(super) fn apply_with_options(
    engine: &Engine,
    cage: &Cage,
    uv: &mut Vec<Uv>,
    bevel: &Bevel,
    options: &BevelGeometryOptions,
    limit: BevelLimit<'_>,
    remaining: &mut usize,
) -> Result<Cage> {
    ensure!(
        bevel.mode == BevelMode::Edges,
        "selective bevel requires edge mode"
    );
    ensure!(
        bevel.width.is_finite() && bevel.width > 0.0,
        "bevel width must be finite and positive"
    );
    ensure!(
        (1..=1000).contains(&bevel.segments),
        "bevel segments must be between 1 and 1000"
    );
    options.validate()?;
    if let BevelLimit::Angle(angle) = limit {
        ensure!(
            angle.is_finite() && (0.0..=PI).contains(&angle),
            "bevel angle out of range"
        );
    }
    let weight_map = match limit {
        BevelLimit::Weight { weights } => Some(edge_weight_map(weights)?),
        _ => None,
    };
    let profile = BevelProfile::new(options.profile, bevel.segments as usize)?;
    cage.validate()?;
    let has_uv = !uv.is_empty();
    ensure!(
        !has_uv || uv.len() == cage.topology.indices.len(),
        "invalid UV domain"
    );

    let vertex_count = cage.vertex_count();
    let face_count = cage.topology.face_count();
    if vertex_count == 0 || face_count == 0 {
        return Ok(cage.clone());
    }

    // Charge before building adjacency, output buffers, or profile tables.
    let size = vertex_count
        .max(cage.topology.indices.len())
        .max(face_count);
    let cost = size.saturating_mul(4 * (1 + bevel.segments as usize));
    super::charge(remaining, cost)?;

    let pos4 = cage.positions.cpu()?;
    ensure!(
        pos4.iter().all(|p| p.is_finite()),
        "non-finite bevel position"
    );
    let mut positions: Vec<Vec3> = pos4.iter().map(|p| p.truncate()).collect();
    let materials = cage.materials.cpu()?.to_vec();
    let smooth = cage.smooth.cpu()?.to_vec();
    let faces: Vec<&[u32]> = cage.topology.faces().collect();
    let offsets = &cage.topology.face_offsets;
    let input_uv: &[Uv] = if has_uv { uv.as_slice() } else { &[] };
    ensure!(
        input_uv.iter().flatten().all(|x| x.is_finite()),
        "non-finite bevel UV"
    );
    let corner_uv = |f: usize, k: usize| -> Uv {
        if has_uv {
            input_uv[offsets[f] as usize + k]
        } else {
            [0.0, 0.0]
        }
    };

    // Build oriented manifold edge adjacency.
    let mut edge_lookup: HashMap<(u32, u32), usize> = HashMap::new();
    let mut edges: Vec<Edge> = Vec::new();
    let mut seen = vec![false; vertex_count];
    let mut touched = Vec::new();
    for (f, face) in faces.iter().enumerate() {
        touched.clear();
        for &v in face.iter() {
            let idx = v as usize;
            ensure!(idx < vertex_count, "bevel topology index out of range");
            ensure!(!seen[idx], "bevel requires simple faces");
            seen[idx] = true;
            touched.push(idx);
        }
        for &v in touched.iter() {
            seen[v] = false;
        }
        let n = face.len();
        for k in 0..n {
            let from = face[k];
            let to = face[(k + 1) % n];
            ensure!(from != to, "bevel edge has zero length");
            let key = (from.min(to), from.max(to));
            let eid = if let Some(&id) = edge_lookup.get(&key) {
                id
            } else {
                let id = edges.len();
                edges.push(Edge {
                    a: key.0,
                    b: key.1,
                    occ: [None, None],
                    selected: false,
                });
                edge_lookup.insert(key, id);
                id
            };
            let edge = &mut edges[eid];
            let occ = EdgeOcc {
                face: f,
                corner: k,
                from,
                to,
            };
            if edge.occ[0].is_none() {
                edge.occ[0] = Some(occ);
            } else if edge.occ[1].is_none() {
                let first = edge.occ[0].unwrap();
                ensure!(
                    first.from == to && first.to == from,
                    "bevel requires consistently oriented manifold edges"
                );
                edge.occ[1] = Some(occ);
            } else {
                bail!("bevel requires manifold edges");
            }
        }
    }
    for edge in &edges {
        ensure!(
            edge.occ[0].is_some() && edge.occ[1].is_some(),
            "selective bevel requires closed manifold edges"
        );
    }

    // Verify each vertex link is one fan/cycle, not pinched islands.
    let mut vert_edges: Vec<Vec<usize>> = vec![Vec::new(); vertex_count];
    for (eid, edge) in edges.iter().enumerate() {
        vert_edges[edge.a as usize].push(eid);
        vert_edges[edge.b as usize].push(eid);
    }
    let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); vertex_count];
    for (f, face) in faces.iter().enumerate() {
        for &v in face.iter() {
            vert_faces[v as usize].push(f);
        }
    }
    for v in 0..vertex_count {
        let incident_faces = &vert_faces[v];
        if incident_faces.is_empty() {
            continue;
        }
        let first = incident_faces[0];
        let mut visited: Vec<usize> = vec![first];
        let mut cursor = 0;
        while cursor < visited.len() {
            let current = visited[cursor];
            cursor += 1;
            for &eid in &vert_edges[v] {
                let edge = &edges[eid];
                let pair = [edge.occ[0].unwrap().face, edge.occ[1].unwrap().face];
                if pair[0] != current && pair[1] != current {
                    continue;
                }
                let other = if pair[0] == current { pair[1] } else { pair[0] };
                if !visited.contains(&other) {
                    visited.push(other);
                }
            }
        }
        ensure!(
            visited.len() == incident_faces.len(),
            "selective bevel requires manifold vertices"
        );
    }

    let mut normals = Vec::with_capacity(face_count);
    for face in &faces {
        normals.push(face_normal(&positions, face)?);
    }
    let mut unit_width = vec![0.0f32; edges.len()];
    let mut selected_count = 0usize;
    for (eid, edge) in edges.iter_mut().enumerate() {
        let fa = edge.occ[0].unwrap().face;
        let fb = edge.occ[1].unwrap().face;
        let width = match limit {
            BevelLimit::Angle(angle) => {
                let threshold = (angle + 0.000000175_f32).cos();
                if normals[fa].dot(normals[fb]) < threshold {
                    1.0
                } else {
                    0.0
                }
            }
            BevelLimit::Weight { .. } => weight_map
                .as_ref()
                .and_then(|map| map.get(&(edge.a, edge.b)).copied())
                .unwrap_or(0.0),
            BevelLimit::None => 1.0,
        };
        edge.selected = width > 0.0;
        if edge.selected {
            unit_width[eid] = width;
            selected_count += 1;
        }
    }
    if selected_count == 0 {
        return Ok(cage.clone());
    }

    let mut has_selected = vec![false; vertex_count];
    for edge in &edges {
        if edge.selected {
            has_selected[edge.a as usize] = true;
            has_selected[edge.b as usize] = true;
        }
    }

    // Unselected incident edges at beveled vertices need one shared boundary
    // point, either where an adjacent face's offset meets the edge or slid
    // along the edge by the width when no selected edge is adjacent. Compute
    // each slide per unit width first so Blender's default overlap clamp can
    // reduce the offset globally before any vertices are emitted. Without the
    // paired endpoint constraint, two points on one unselected edge could
    // cross even though each looks valid individually.
    let mut q_specs: Vec<(u32, usize, f32)> = Vec::new();
    let mut edge_slide = vec![[0.0f32; 2]; edges.len()];
    for v in 0..vertex_count {
        if !has_selected[v] {
            continue;
        }
        for &eid in &vert_edges[v] {
            let edge = &edges[eid];
            if edge.selected {
                continue;
            }
            let v32 = v as u32;
            let w = edge.other(v32);
            let pv = positions[v];
            let pw = positions[w as usize];
            let len2 = (pw - pv).length_squared();
            ensure!(len2 > 1e-16, "bevel edge has zero length");
            let len = len2.sqrt();
            let mut ts = [0.0f32; 2];
            let mut tc = 0usize;
            for occurrence in [edge.occ[0].unwrap(), edge.occ[1].unwrap()] {
                let f = occurrence.face;
                let face = faces[f];
                let n = face.len();
                let k = if occurrence.from == v32 {
                    occurrence.corner
                } else {
                    (occurrence.corner + 1) % n
                };
                let prev = face[(k + n - 1) % n];
                let next = face[(k + 1) % n];
                let prev_key = (prev.min(v32), prev.max(v32));
                let next_key = (next.min(v32), next.max(v32));
                let prev_eid = *edge_lookup.get(&prev_key).context("missing bevel edge")?;
                let next_eid = *edge_lookup.get(&next_key).context("missing bevel edge")?;
                let other_eid = if prev_eid == eid { next_eid } else { prev_eid };
                ensure!(other_eid != eid, "degenerate bevel vertex");
                if !edges[other_eid].selected {
                    continue;
                }
                let p = corner_point(
                    &positions,
                    face,
                    k,
                    normals[f],
                    unit_width[prev_eid],
                    unit_width[next_eid],
                )?;
                let t = (p - pv).dot(pw - pv) / len2;
                ensure!(t.is_finite(), "bevel width overlaps an edge");
                ts[tc] = t;
                tc += 1;
            }
            let unit_t = if tc == 0 {
                1.0 / len
            } else {
                let mut sum = 0.0f32;
                for &value in &ts[..tc] {
                    sum += value;
                }
                sum / tc as f32
            };
            ensure!(
                unit_t.is_finite() && unit_t > 0.0,
                "bevel width overlaps an edge"
            );
            q_specs.push((v32, eid, unit_t));
            edge_slide[eid][usize::from(edge.b == v32)] = unit_t;
        }
    }
    const CLAMP_MARGIN: f32 = 1e-5;
    let mut max_width = bevel.width;
    for &[a, b] in &edge_slide {
        let sum = a + b;
        if sum == 0. {
            continue;
        }
        let limit = (1.0 - CLAMP_MARGIN) / sum;
        ensure!(
            limit.is_finite() && limit > 0.0,
            "bevel width overlaps an edge"
        );
        max_width = max_width.min(limit);
    }
    // Selected edges shorten from both ends. At acute corners the
    // projected slide can be greater than the bevel width itself.
    for edge in &edges {
        if edge.selected {
            for side in edge.occ.iter().flatten() {
                let face = faces[side.face];
                let n = face.len();
                let mut slide = 0.;
                for (i, j, other) in [
                    (
                        side.corner,
                        (side.corner + 1) % n,
                        (side.corner + n - 1) % n,
                    ),
                    ((side.corner + 1) % n, side.corner, (side.corner + 2) % n),
                ] {
                    let v = face[i];
                    let w = face[other];
                    let adjacent = edge_lookup[&(v.min(w), v.max(w))];
                    let p = positions[v as usize];
                    let prev_key = (face[(i + n - 1) % n].min(v), face[(i + n - 1) % n].max(v));
                    let next_key = (face[(i + 1) % n].min(v), face[(i + 1) % n].max(v));
                    let prev_eid = edge_lookup[&prev_key];
                    let next_eid = edge_lookup[&next_key];
                    let shift = if edges[adjacent].selected {
                        corner_point(
                            &positions,
                            face,
                            i,
                            normals[side.face],
                            unit_width[prev_eid],
                            unit_width[next_eid],
                        )? - p
                    } else {
                        // The mixed corner will use the shared point on
                        // its unselected neighbor. Its *averaged* travel
                        // must also fit along the selected edge.
                        let end = usize::from(edges[adjacent].b == v);
                        (positions[w as usize] - p) * edge_slide[adjacent][end]
                    };
                    let axis = positions[face[j] as usize] - p;
                    slide += (shift.dot(axis) / axis.length_squared()).max(0.);
                }
                if slide > 0. {
                    max_width = max_width.min((1. - CLAMP_MARGIN) / slide);
                }
            }
            let len = (positions[edge.b as usize] - positions[edge.a as usize]).length();
            ensure!(len > 1e-16, "bevel edge has zero length");
            let limit = len * 0.5 * (1.0 - CLAMP_MARGIN);
            ensure!(
                limit.is_finite() && limit > 0.0,
                "bevel width overlaps an edge"
            );
            max_width = max_width.min(limit);
        }
    }
    // A mixed corner slides along an unselected edge by an averaged
    // distance. This can rotate the shortened edge across its neighbor
    // without reversing its projection. Reconstruct the same boundary
    // paths used below, including the two-point splits at untouched fans.
    let mut motion = Vec::new();
    for (f, face) in faces.iter().enumerate() {
        let n = face.len();
        let side = |a: u32, b: u32| edge_lookup[&(a.min(b), a.max(b))];
        if !(0..n).any(|i| edges[side(face[i], face[(i + 1) % n])].selected) {
            continue;
        }
        motion.clear();
        for (i, &v) in face.iter().enumerate() {
            let p = positions[v as usize];
            let prev = face[(i + n - 1) % n];
            let next = face[(i + 1) % n];
            let (ep, en) = (side(v, prev), side(v, next));
            let (sp, sn) = (edges[ep].selected, edges[en].selected);
            if sp && sn {
                motion.push((
                    p,
                    corner_point(
                        &positions,
                        face,
                        i,
                        normals[f],
                        unit_width[ep],
                        unit_width[en],
                    )? - p,
                ));
            } else if has_selected[v as usize] {
                for (edge, w) in [(ep, prev), (en, next)] {
                    if !edges[edge].selected {
                        let t = edge_slide[edge][usize::from(edges[edge].b == v)];
                        motion.push((p, (positions[w as usize] - p) * t));
                    }
                }
            } else {
                motion.push((p, Vec3::ZERO));
            }
        }
        for i in 0..motion.len() {
            let triple = std::array::from_fn(|j| motion[(i + j) % motion.len()]);
            max_width = max_width.min((1. - CLAMP_MARGIN) * turn_limit(triple, normals[f]));
        }
    }
    let width = if options.clamp_overlap {
        bevel.width.min(max_width)
    } else {
        bevel.width
    };
    ensure!(
        width.is_finite() && width > 0.0,
        "bevel width overlaps an edge"
    );
    let mut q_points: HashMap<(u32, usize), QPoint> = HashMap::new();
    for &(v32, eid, unit_t) in &q_specs {
        let t = unit_t * width;
        ensure!(
            t.is_finite() && t > 0.0 && (!options.clamp_overlap || t < 1.0),
            "bevel width overlaps an edge"
        );
        let edge = &edges[eid];
        let pv = positions[v32 as usize];
        let pw = positions[edge.other(v32) as usize];
        let point = pv.lerp(pw, t);
        ensure!(point.is_finite(), "non-finite bevel point");
        let id = positions.len() as u32;
        positions.push(point);
        ensure!(
            q_points.insert((v32, eid), QPoint { id, t }).is_none(),
            "duplicate bevel edge point"
        );
    }

    let mut cap_order = vec![None; vertex_count];
    let mut selected_corner: Vec<Vec<Option<(u32, Uv)>>> =
        faces.iter().map(|face| vec![None; face.len()]).collect();
    let mut out_faces: Vec<OutFace> = Vec::new();

    // Rebuild every original face with offset corner chains.
    for (f, face) in faces.iter().enumerate() {
        let n = face.len();
        let mut verts = Vec::new();
        let mut uvs = Vec::new();
        for k in 0..n {
            let v = face[k];
            let prev = face[(k + n - 1) % n];
            let next = face[(k + 1) % n];
            let prev_key = (prev.min(v), prev.max(v));
            let next_key = (next.min(v), next.max(v));
            let ep = *edge_lookup.get(&prev_key).context("missing bevel edge")?;
            let en = *edge_lookup.get(&next_key).context("missing bevel edge")?;
            let sp = edges[ep].selected;
            let sn = edges[en].selected;
            if sp && sn {
                let p = corner_point(
                    &positions,
                    face,
                    k,
                    normals[f],
                    width * unit_width[ep],
                    width * unit_width[en],
                )?;
                let id = positions.len() as u32;
                positions.push(p);
                cap_order[v as usize] = Some(id);
                let c = (id, corner_uv(f, k));
                selected_corner[f][k] = Some(c);
                verts.push(id);
                uvs.push(c.1);
            } else if sp != sn {
                let (qe, neighbor_uv) = if sp {
                    (
                        q_points
                            .get(&(v, en))
                            .copied()
                            .context("missing bevel point on edge")?,
                        corner_uv(f, (k + 1) % n),
                    )
                } else {
                    (
                        q_points
                            .get(&(v, ep))
                            .copied()
                            .context("missing bevel point on edge")?,
                        corner_uv(f, (k + n - 1) % n),
                    )
                };
                let uv = lerp_uv(corner_uv(f, k), neighbor_uv, qe.t);
                let c = (qe.id, uv);
                selected_corner[f][k] = Some(c);
                verts.push(qe.id);
                uvs.push(uv);
            } else if !has_selected[v as usize] {
                let uv = corner_uv(f, k);
                verts.push(v);
                uvs.push(uv);
            } else {
                let qp = q_points
                    .get(&(v, ep))
                    .copied()
                    .context("missing bevel point on incoming edge")?;
                let qn = q_points
                    .get(&(v, en))
                    .copied()
                    .context("missing bevel point on outgoing edge")?;
                let up = lerp_uv(corner_uv(f, k), corner_uv(f, (k + n - 1) % n), qp.t);
                let un = lerp_uv(corner_uv(f, k), corner_uv(f, (k + 1) % n), qn.t);
                verts.push(qp.id);
                uvs.push(up);
                verts.push(qn.id);
                uvs.push(un);
            }
        }
        ensure!(verts.len() >= 3, "degenerate bevel face");
        out_faces.push(OutFace {
            verts,
            uvs,
            material: materials[f],
            smooth: smooth[f],
        });
    }

    // Selected edges become circular-profile strips connecting the two faces.
    for (eid, edge) in edges.iter().enumerate() {
        if !edge.selected {
            continue;
        }
        let occ0 = edge.occ[0].unwrap();
        let occ1 = edge.occ[1].unwrap();
        let fa = occ0.face;
        let fb = occ1.face;
        let fa_len = faces[fa].len();
        let fb_len = faces[fb].len();
        let u = occ0.from;
        let v = occ0.to;
        let fa_u_idx = occ0.corner;
        let fa_v_idx = (fa_u_idx + 1) % fa_len;
        let fb_v_idx = occ1.corner;
        let fb_u_idx = (fb_v_idx + 1) % fb_len;
        let a_u = selected_corner[fa][fa_u_idx].context("missing bevel face start")?;
        let a_v = selected_corner[fa][fa_v_idx].context("missing bevel face end")?;
        let b_u = selected_corner[fb][fb_u_idx].context("missing bevel face start")?;
        let b_v = selected_corner[fb][fb_v_idx].context("missing bevel face end")?;

        let seg = bevel.segments as usize;
        let profile_u = |r: usize, positions: &mut Vec<Vec3>| -> Result<(u32, Uv)> {
            if r == 0 {
                Ok(a_u)
            } else if r == seg {
                Ok(b_u)
            } else {
                let mid = project_to_edge_line(
                    positions[u as usize],
                    positions[v as usize],
                    positions[a_u.0 as usize],
                    positions[b_u.0 as usize],
                );
                let p = profile.point(positions[a_u.0 as usize], mid, positions[b_u.0 as usize], r);
                ensure!(p.is_finite(), "non-finite bevel profile");
                let id = positions.len() as u32;
                positions.push(p);
                Ok((id, lerp_uv(a_u.1, b_u.1, r as f32 / seg as f32)))
            }
        };
        let profile_v = |r: usize, positions: &mut Vec<Vec3>| -> Result<(u32, Uv)> {
            if r == 0 {
                Ok(a_v)
            } else if r == seg {
                Ok(b_v)
            } else {
                let mid = project_to_edge_line(
                    positions[u as usize],
                    positions[v as usize],
                    positions[a_v.0 as usize],
                    positions[b_v.0 as usize],
                );
                let p = profile.point(positions[a_v.0 as usize], mid, positions[b_v.0 as usize], r);
                ensure!(p.is_finite(), "non-finite bevel profile");
                let id = positions.len() as u32;
                positions.push(p);
                Ok((id, lerp_uv(a_v.1, b_v.1, r as f32 / seg as f32)))
            }
        };
        let mut row_u = Vec::with_capacity(seg + 1);
        let mut row_v = Vec::with_capacity(seg + 1);
        for r in 0..=seg {
            row_u.push(profile_u(r, &mut positions)?);
            row_v.push(profile_v(r, &mut positions)?);
        }
        for r in 0..seg {
            let k = r + 1;
            let source = if 2 * k <= seg + 1 { fa } else { fb };
            out_faces.push(OutFace {
                verts: vec![row_v[r].0, row_u[r].0, row_u[r + 1].0, row_v[r + 1].0],
                uvs: vec![row_v[r].1, row_u[r].1, row_u[r + 1].1, row_v[r + 1].1],
                material: materials[source],
                smooth: smooth[source],
            });
        }
        let _ = eid;
    }

    // Accumulate vertex UV hints for caps and the resident cage buffer.
    let mut uv_sum = vec![Vec2::ZERO; positions.len()];
    let mut uv_count = vec![0u32; positions.len()];
    for face in &out_faces {
        for (i, &vid) in face.verts.iter().enumerate() {
            uv_sum[vid as usize] += Vec2::from(face.uvs[i]);
            uv_count[vid as usize] += 1;
        }
    }

    // Close every remaining vertex hole with a reversed boundary polygon.
    let mut open: BTreeMap<(u32, u32), (u32, u32)> = BTreeMap::new();
    for face in &out_faces {
        let n = face.verts.len();
        for k in 0..n {
            let a = face.verts[k];
            let b = face.verts[(k + 1) % n];
            ensure!(a != b, "degenerate bevel edge");
            if open.remove(&(b, a)).is_none() {
                ensure!(
                    open.insert((a, b), (face.material, face.smooth)).is_none(),
                    "non-manifold bevel boundary"
                );
            }
        }
    }
    // Group reversed boundary half-edges per start vertex so pinch vertices
    // (multi-edge poles where two or more cap loops meet at one vertex) are
    // decomposed cleanly into simple cycles.
    let mut next: BTreeMap<u32, Vec<(u32, u32, u32)>> = BTreeMap::new();
    for ((a, b), (mat, sm)) in open {
        next.entry(b).or_default().push((a, mat, sm));
    }
    let mut emit_cap = |poly: Vec<u32>, mat: u32, sm: u32| -> Result<()> {
        ensure!(poly.len() >= 3, "degenerate bevel cap");
        let mut uvs = Vec::with_capacity(poly.len());
        for &vid in &poly {
            let count = uv_count[vid as usize];
            let uv = if count > 0 {
                let v = uv_sum[vid as usize] / count as f32;
                [v.x, v.y]
            } else {
                [0.0, 0.0]
            };
            ensure!(uv.iter().all(|x| x.is_finite()), "non-finite bevel UV");
            uvs.push(uv);
        }
        out_faces.push(OutFace {
            verts: poly,
            uvs,
            material: mat,
            smooth: sm,
        });
        Ok(())
    };
    while let Some((&first, list)) = next.first_key_value() {
        let (_, mat, sm) = list[0];
        let mut walk = vec![first];
        let mut cursor = first;
        let mut prev_pos: Option<Vec3> = None;
        loop {
            let (target, remove_key) = {
                let edges = next
                    .get_mut(&cursor)
                    .ok_or_else(|| anyhow!("open bevel boundary"))?;
                // Prefer the outgoing edge closest to continuing the current
                // cap loop (smallest turn away from the incoming chord) and
                // matching material when a pinch vertex splits two loops.
                let pick = if edges.len() == 1 {
                    0
                } else if let Some(pp) = prev_pos {
                    let cp = positions[cursor as usize];
                    let incoming = (cp - pp).normalize_or_zero();
                    edges
                        .iter()
                        .enumerate()
                        .max_by(|(_, (va, ma, _)), (_, (vb, mb, _))| {
                            let da = (positions[*va as usize] - cp).normalize_or_zero();
                            let db = (positions[*vb as usize] - cp).normalize_or_zero();
                            (*ma == mat)
                                .cmp(&(*mb == mat))
                                .then_with(|| incoming.dot(da).total_cmp(&incoming.dot(db)))
                        })
                        .map_or(0, |(idx, _)| idx)
                } else {
                    0
                };
                let (t, _, _) = edges.swap_remove(pick);
                (t, edges.is_empty())
            };
            if remove_key {
                next.remove(&cursor);
            }
            prev_pos = Some(positions[cursor as usize]);
            if let Some(pos) = walk.iter().position(|&v| v == target) {
                let cycle: Vec<u32> = walk.drain(pos..).collect();
                emit_cap(cycle, mat, sm)?;
                if walk.is_empty() {
                    break;
                }
                walk.push(target);
            } else {
                walk.push(target);
            }
            cursor = target;
        }
    }

    // Validate the generated closed oriented mesh before uploading.
    let mut closed: HashMap<(u32, u32), ((u32, u32), usize)> = HashMap::new();
    for face in &out_faces {
        ensure!(face.verts.len() >= 3, "degenerate bevel face");
        ensure!(
            face.verts.len() == face.uvs.len() && face.uvs.iter().flatten().all(|x| x.is_finite()),
            "invalid bevel UV domain"
        );
        for i in 0..face.verts.len() {
            let a = face.verts[i];
            ensure!((a as usize) < positions.len(), "bevel vertex out of range");
            let b = face.verts[(i + 1) % face.verts.len()];
            ensure!(a != b, "degenerate bevel edge");
            let key = (a.min(b), a.max(b));
            let entry = closed.entry(key).or_insert(((a, b), 0));
            if entry.1 == 0 {
                entry.0 = (a, b);
            } else {
                ensure!(entry.1 == 1 && entry.0 == (b, a), "non-manifold bevel edge");
            }
            entry.1 += 1;
        }
    }
    ensure!(
        closed.values().all(|&(_, count)| count == 2),
        "open bevel boundary"
    );

    // Compact away original vertices replaced completely by the bevel.
    let mut remap = vec![u32::MAX; positions.len()];
    let mut out_positions: Vec<Vec3> = Vec::new();
    let mut out_uvs_vertex: Vec<Vec2> = Vec::new();
    // Where precisely two selected edges meet, Blender emits the
    // cap inset and the point on the unselected edge in source order.
    if bevel.segments == 1
        && vert_edges
            .iter()
            .all(|e| e.len() == 3 && e.iter().filter(|&&i| edges[i].selected).count() == 2)
    {
        for (v, incident) in vert_edges.iter().enumerate() {
            let Some(&edge) = incident.iter().find(|&&i| !edges[i].selected) else {
                continue;
            };
            let Some(cap) = cap_order[v] else { continue };
            for vid in [cap, q_points[&(v as u32, edge)].id] {
                let idx = vid as usize;
                remap[idx] = out_positions.len() as u32;
                out_positions.push(positions[idx]);
                out_uvs_vertex.push(uv_sum[idx] / (uv_count[idx].max(1) as f32));
            }
        }
    }
    for face in &out_faces {
        for &vid in &face.verts {
            let slot = &mut remap[vid as usize];
            if *slot == u32::MAX {
                *slot = out_positions.len() as u32;
                out_positions.push(positions[vid as usize]);
                let count = uv_count[vid as usize];
                let uv = if count > 0 {
                    uv_sum[vid as usize] / count as f32
                } else {
                    Vec2::ZERO
                };
                out_uvs_vertex.push(uv);
            }
        }
    }
    let mut topology = Topology::default();
    let mut out_materials = Vec::with_capacity(out_faces.len());
    let mut out_smooth = Vec::with_capacity(out_faces.len());
    let mut out_uv_corner = if has_uv {
        Vec::with_capacity(cage.topology.indices.len())
    } else {
        Vec::new()
    };
    for face in &out_faces {
        let mut verts = Vec::with_capacity(face.verts.len());
        for &vid in &face.verts {
            verts.push(remap[vid as usize]);
        }
        topology.push(&verts);
        out_materials.push(face.material);
        out_smooth.push(face.smooth);
        if has_uv {
            out_uv_corner.extend_from_slice(&face.uvs);
        }
    }
    ensure!(
        !has_uv || out_uv_corner.len() == topology.indices.len(),
        "UV topology mismatch"
    );

    let position_data: Vec<Vec4> = out_positions.iter().map(|p| p.extend(1.0)).collect();
    let positions_buf = engine.upload(&position_data)?;
    let uvs_buf = engine.upload(&out_uvs_vertex)?;
    let materials_buf = engine.upload(&out_materials)?;
    let smooth_buf = engine.upload(&out_smooth)?;
    let mesh = Cage::from_parts(
        engine,
        positions_buf,
        uvs_buf,
        topology,
        materials_buf,
        smooth_buf,
    )?;
    mesh.validate()?;
    *uv = out_uv_corner;
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cage_from(positions: &[Vec3], faces: &[Vec<u32>], uvs: &[[f32; 2]]) -> Cage {
        let engine = Engine::cpu();
        let mut topology = Topology::default();
        for face in faces {
            topology.push(face);
        }
        let faces_n = faces.len();
        Cage::from_parts(
            &engine,
            engine
                .upload(
                    &positions
                        .iter()
                        .map(|p| p.extend(1.0))
                        .collect::<Vec<Vec4>>(),
                )
                .unwrap(),
            engine
                .upload(&uvs.iter().map(|uv| Vec2::from(*uv)).collect::<Vec<Vec2>>())
                .unwrap(),
            topology,
            engine.upload(&vec![0u32; faces_n]).unwrap(),
            engine.upload(&vec![1u32; faces_n]).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn acute_unselected_neighbor_cannot_invert_short_selected_edge() -> Result<()> {
        // Extrude a skew quadrilateral down 10 units. The first two
        // walls are vertical, the others slope outwards by 45 degrees.
        let a = 10. * 26f32.sqrt();
        let b = 918. + 10. * 185f32.sqrt();
        let y2 = (b - 8.) / 91.;
        let y3 = (b + 8. * a) / 51.;
        let positions = [
            [0., 0., 0.],
            [1., 0., 0.],
            [101., 10., 0.],
            [90., 18., 0.],
            [-a, 0., -10.],
            [1., 0., -10.],
            [1. + 10. * y2, y2, -10.],
            [5. * y3 - a, y3, -10.],
        ]
        .map(Vec3::from);
        let mut faces = vec![vec![0, 1, 2, 3], vec![7, 6, 5, 4]];
        for i in 0..4 {
            let j = (i + 1) % 4;
            faces.push(vec![i, i + 4, j + 4, j]);
        }
        let cage = cage_from(&positions, &faces, &[]);
        let out = apply(
            &Engine::cpu(),
            &cage,
            &mut Vec::new(),
            &Bevel::edges(0.4, 1),
            PI / 3.,
            &mut 100_000,
        )?;
        let top = out.topology.faces().next().unwrap();
        let points = out.positions.cpu()?;
        let (a, b) = (points[top[0] as usize], points[top[1] as usize]);
        assert!(a.x < b.x, "inverted top edge {a:?} -> {b:?}");
        assert!(a.y > 0. && b.y > 0.);
        let vertex = |i: usize| points[top[i % top.len()] as usize].truncate().as_dvec3();
        for i in 0..top.len() {
            let (prev, cur, next) = (vertex(i), vertex(i + 1), vertex(i + 2));
            let turn = (cur - prev).cross(next - cur).z;
            assert!(
                turn > 0.,
                "inverted top corner: {prev:?}, {cur:?}, {next:?}, turn={turn}"
            );
        }
        assert!(b.x > 5. * b.y, "crossed the unselected wall: {b:?}");
        Ok(())
    }

    #[test]
    fn cube_bevel_is_closed_and_matches_corner_offsets() -> Result<()> {
        let engine = Engine::cpu();
        let positions = vec![
            Vec3::new(0., 0., 0.),
            Vec3::new(1., 0., 0.),
            Vec3::new(1., 1., 0.),
            Vec3::new(0., 1., 0.),
            Vec3::new(0., 0., 1.),
            Vec3::new(1., 0., 1.),
            Vec3::new(1., 1., 1.),
            Vec3::new(0., 1., 1.),
        ];
        let faces = vec![
            vec![0, 3, 2, 1],
            vec![4, 5, 6, 7],
            vec![0, 1, 5, 4],
            vec![3, 7, 6, 2],
            vec![0, 4, 7, 3],
            vec![1, 2, 6, 5],
        ];
        let corner_uv: Vec<[f32; 2]> = (0..24)
            .map(|i| [(i % 4) as f32 * 0.25, (i / 4) as f32 * 0.2])
            .collect();
        let cage = cage_from(&positions, &faces, &[[0.0, 0.0]; 8]);
        let mut uv = corner_uv.clone();
        let mut budget = usize::MAX;
        let out = apply(
            &engine,
            &cage,
            &mut uv,
            &Bevel::edges(0.1, 1),
            30.0_f32.to_radians(),
            &mut budget,
        )?;
        assert!(budget < usize::MAX);
        assert_eq!(out.topology.face_count(), 26);
        assert_eq!(out.vertex_count(), 24);
        assert_eq!(uv.len(), out.topology.indices.len());
        let p = out.positions.cpu()?;
        let points: Vec<Vec3> = p.iter().map(|v| v.truncate()).collect();
        assert!(
            points
                .iter()
                .any(|p| p.distance(Vec3::new(0.1, 0.1, 1.0)) < 1e-5)
        );
        assert!(
            out.topology
                .indices
                .iter()
                .all(|&i| (i as usize) < out.vertex_count())
        );
        Ok(())
    }

    #[test]
    fn profile_uses_circular_midpoint() -> Result<()> {
        let a = Vec3::new(0.1, 0.1, 1.0);
        let mid = Vec3::new(0.1, 0.0, 1.0);
        let b = Vec3::new(0.1, 0.0, 0.9);
        let profile = BevelProfile::new(0.5, 2)?;
        let p = profile.point(a, mid, b, 1);
        let expected = Vec3::new(0.1, 0.1 - 0.07071068, 0.9 + 0.07071068);
        assert!(p.distance(expected) < 1e-5);
        Ok(())
    }

    #[test]
    fn rejects_non_manifold_vertex_mode_and_budget() {
        let engine = Engine::cpu();
        let positions = vec![
            Vec3::new(0., 0., 0.),
            Vec3::new(1., 0., 0.),
            Vec3::new(0., 1., 0.),
        ];
        let cage = cage_from(&positions, &[vec![0, 1, 2]], &[]);
        let mut uv = vec![[0.0, 0.0]; 3];
        let mut budget = usize::MAX;
        assert!(
            apply(
                &engine,
                &cage,
                &mut uv,
                &Bevel::edges(0.1, 1),
                30.0_f32.to_radians(),
                &mut budget
            )
            .is_err()
        );
        let cube = cage_from(
            &[
                Vec3::new(0., 0., 0.),
                Vec3::new(1., 0., 0.),
                Vec3::new(1., 1., 0.),
                Vec3::new(0., 1., 0.),
                Vec3::new(0., 0., 1.),
                Vec3::new(1., 0., 1.),
                Vec3::new(1., 1., 1.),
                Vec3::new(0., 1., 1.),
            ],
            &[
                vec![0, 3, 2, 1],
                vec![4, 5, 6, 7],
                vec![0, 1, 5, 4],
                vec![3, 7, 6, 2],
                vec![0, 4, 7, 3],
                vec![1, 2, 6, 5],
            ],
            &[],
        );
        cube.validate().unwrap();
        let mut no_uv = Vec::new();
        let mut budget = 0;
        assert!(
            apply(
                &engine,
                &cube,
                &mut no_uv,
                &Bevel::edges(0.1, 1),
                30.0_f32.to_radians(),
                &mut budget
            )
            .is_err()
        );
        let mut ok_uv = vec![[0.0, 0.0]; 1];
        let mut budget = 100_000;
        assert!(
            apply(
                &engine,
                &cube,
                &mut ok_uv,
                &Bevel::vertices(0.1, 1),
                30.0_f32.to_radians(),
                &mut budget
            )
            .is_err()
        );
    }

    fn subdivided_cube() -> (Vec<Vec3>, Vec<Vec<u32>>) {
        let mut points = Vec::new();
        let mut faces = Vec::new();
        let mut ids = std::collections::HashMap::new();
        let mut point_id = |p: [f32; 3], points: &mut Vec<Vec3>| -> u32 {
            let key = (
                (p[0] * 2.0).round() as i32,
                (p[1] * 2.0).round() as i32,
                (p[2] * 2.0).round() as i32,
            );
            *ids.entry(key).or_insert_with(|| {
                let id = points.len() as u32;
                points.push(Vec3::from(p));
                id
            })
        };
        // Build each cube side as a 2x2 grid with outward winding (du x dv).
        let sides = [
            ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ];
        for (origin, u, v) in sides {
            // u and v here encode axis directions at unit rate; normalize shape below.
            let axis = |a: [f32; 3]| Vec3::from(a);
            let (o, du, dv) = (axis(origin), axis(u), axis(v));
            let mut grid = [[0u32; 3]; 3];
            for (i, row) in grid.iter_mut().enumerate() {
                for (j, cell) in row.iter_mut().enumerate() {
                    let p = o + du * (i as f32 * 0.5) + dv * (j as f32 * 0.5);
                    *cell = point_id([p.x, p.y, p.z], &mut points);
                }
            }
            for i in 0..2 {
                for j in 0..2 {
                    faces.push(vec![
                        grid[i][j],
                        grid[i + 1][j],
                        grid[i + 1][j + 1],
                        grid[i][j + 1],
                    ]);
                }
            }
        }
        (points, faces)
    }

    #[test]
    fn angle_limit_skips_coplanar_grid_edges() -> Result<()> {
        let engine = Engine::cpu();
        let (positions, faces) = subdivided_cube();
        let cage = cage_from(&positions, &faces, &vec![[0.0, 0.0]; positions.len()]);
        let mut uv = Vec::new();
        let mut budget = usize::MAX;
        let out = apply(
            &engine,
            &cage,
            &mut uv,
            &Bevel::edges(0.1, 1),
            30.0_f32.to_radians(),
            &mut budget,
        )?;
        assert!(out.topology.face_count() > faces.len());
        let p = out.positions.cpu()?;
        // Interior face-center vertex at (0.5, 0.5, 1) is coplanar and untouched.
        assert!(
            p.iter()
                .any(|v| v.truncate().distance(Vec3::new(0.5, 0.5, 1.0)) < 1e-5)
        );
        Ok(())
    }

    #[test]
    fn high_angle_returns_original_cage() -> Result<()> {
        let engine = Engine::cpu();
        let (positions, faces) = subdivided_cube();
        let cage = cage_from(&positions, &faces, &vec![[0.0, 0.0]; positions.len()]);
        let mut uv = vec![[0.25, 0.75]; cage.topology.indices.len()];
        let expected_uv = uv.clone();
        let mut budget = usize::MAX;
        let out = apply(
            &engine,
            &cage,
            &mut uv,
            &Bevel::edges(0.1, 1),
            179.0_f32.to_radians(),
            &mut budget,
        )?;
        assert_eq!(out.topology.face_count(), cage.topology.face_count());
        assert_eq!(out.vertex_count(), cage.vertex_count());
        assert_eq!(uv, expected_uv);
        Ok(())
    }

    #[test]
    fn overlapping_and_tiny_widths_are_clamped_or_accepted() -> Result<()> {
        let engine = Engine::cpu();
        let (positions, faces) = subdivided_cube();
        let cage = cage_from(&positions, &faces, &vec![[0.0, 0.0]; positions.len()]);
        let mut uv = Vec::new();
        let mut budget = usize::MAX;
        let out = apply(
            &engine,
            &cage,
            &mut uv,
            &Bevel::edges(10.0, 2),
            30.0_f32.to_radians(),
            &mut budget,
        )?;
        out.validate()?;
        let p = out.positions.cpu()?;
        assert!(
            p.iter().all(|v| {
                v.x.is_finite() && v.y.is_finite() && v.z.is_finite() && v.w.is_finite()
            })
        );
        assert!(p.iter().all(|v| v.truncate().abs().max_element() < 2.0));
        let mut tiny_uv = Vec::new();
        let mut budget = usize::MAX;
        let tiny = apply(
            &engine,
            &cage,
            &mut tiny_uv,
            &Bevel::edges(1e-8, 1),
            30.0_f32.to_radians(),
            &mut budget,
        )?;
        tiny.validate()?;
        assert!(tiny.topology.face_count() > faces.len());
        Ok(())
    }

    #[test]
    fn preserves_corner_uv_seams_and_face_winding() -> Result<()> {
        let engine = Engine::cpu();
        let positions = vec![
            Vec3::new(0., 0., 0.),
            Vec3::new(1., 0., 0.),
            Vec3::new(1., 1., 0.),
            Vec3::new(0., 1., 0.),
            Vec3::new(0., 0., 1.),
            Vec3::new(1., 0., 1.),
            Vec3::new(1., 1., 1.),
            Vec3::new(0., 1., 1.),
        ];
        let faces = vec![
            vec![0, 3, 2, 1],
            vec![4, 5, 6, 7],
            vec![0, 1, 5, 4],
            vec![3, 7, 6, 2],
            vec![0, 4, 7, 3],
            vec![1, 2, 6, 5],
        ];
        let corner_uv: Vec<[f32; 2]> = (0..24)
            .map(|i| [i as f32 * 0.125 + 0.01, (i % 5) as f32 * 0.2])
            .collect();
        let cage = cage_from(&positions, &faces, &[[0.0, 0.0]; 8]);
        let mut uv = corner_uv.clone();
        let mut budget = usize::MAX;
        let out = apply(
            &engine,
            &cage,
            &mut uv,
            &Bevel::edges(0.1, 2),
            30.0_f32.to_radians(),
            &mut budget,
        )?;
        out.validate()?;
        assert_eq!(uv.len(), out.topology.indices.len());
        let p = out.positions.cpu()?;
        let points: Vec<Vec3> = p.iter().map(|v| v.truncate()).collect();
        // Rebuilt source faces keep their corner UV islands and winding.
        let out_faces: Vec<&[u32]> = out.topology.faces().collect();
        for (f, face) in faces.iter().enumerate() {
            let got = out_faces[f];
            assert_eq!(got.len(), face.len());
            for k in 0..face.len() {
                let offset = out.topology.face_offsets[f] as usize + k;
                assert_eq!(uv[offset], corner_uv[f * 4 + k]);
            }
            let original = face_normal(&positions, face)?;
            let rebuilt = face_normal(&points, got)?;
            assert!(original.dot(rebuilt) > 0.99);
        }
        Ok(())
    }

    fn unit_cube() -> (Vec<Vec3>, Vec<Vec<u32>>) {
        let positions = vec![
            Vec3::new(0., 0., 0.),
            Vec3::new(1., 0., 0.),
            Vec3::new(1., 1., 0.),
            Vec3::new(0., 1., 0.),
            Vec3::new(0., 0., 1.),
            Vec3::new(1., 0., 1.),
            Vec3::new(1., 1., 1.),
            Vec3::new(0., 1., 1.),
        ];
        let faces = vec![
            vec![0, 3, 2, 1],
            vec![4, 5, 6, 7],
            vec![0, 1, 5, 4],
            vec![3, 7, 6, 2],
            vec![0, 4, 7, 3],
            vec![1, 2, 6, 5],
        ];
        (positions, faces)
    }

    #[test]
    fn overlap_off_uses_full_width_without_global_clamp() -> Result<()> {
        let engine = Engine::cpu();
        let (positions, faces) = unit_cube();
        let cage = cage_from(&positions, &faces, &[]);
        let mut uv = Vec::new();
        let mut budget = usize::MAX;
        let clamped = apply(
            &engine,
            &cage,
            &mut uv,
            &Bevel::edges(0.6, 1),
            30.0_f32.to_radians(),
            &mut budget,
        )?;
        let clamped_points: Vec<Vec3> = clamped
            .positions
            .cpu()?
            .iter()
            .map(|p| p.truncate())
            .collect();
        assert!(!clamped_points.iter().any(|p| (p.x - 0.6).abs() < 1e-4
            || (p.y - 0.6).abs() < 1e-4
            || (p.z - 0.6).abs() < 1e-4));
        let mut uv = Vec::new();
        let mut budget = usize::MAX;
        let full = apply_with_options(
            &engine,
            &cage,
            &mut uv,
            &Bevel::edges(0.6, 1),
            &BevelGeometryOptions {
                profile: 0.5,
                clamp_overlap: false,
            },
            BevelLimit::None,
            &mut budget,
        )?;
        full.validate()?;
        let full_points: Vec<Vec3> = full.positions.cpu()?.iter().map(|p| p.truncate()).collect();
        assert!(
            full_points
                .iter()
                .any(|p| (p.x - 0.6).abs() < 1e-4 && (p.y - 0.6).abs() < 1e-4)
        );
        Ok(())
    }

    #[test]
    fn weight_limit_scales_and_selects_edges() -> Result<()> {
        let engine = Engine::cpu();
        let (positions, faces) = unit_cube();
        let cage = cage_from(&positions, &faces, &[]);
        let mut weights = Vec::new();
        for face in &faces {
            for k in 0..face.len() {
                let a = face[k];
                let b = face[(k + 1) % face.len()];
                let (za, zb) = (positions[a as usize].z, positions[b as usize].z);
                let weight = if za == 1.0 && zb == 1.0 {
                    0.5
                } else if za == 0.0 && zb == 0.0 {
                    1.0
                } else {
                    0.0
                };
                weights.push((a, b, weight));
            }
        }
        let mut uv = Vec::new();
        let mut budget = usize::MAX;
        let out = apply_with_options(
            &engine,
            &cage,
            &mut uv,
            &Bevel::edges(0.1, 1),
            &BevelGeometryOptions::default(),
            BevelLimit::Weight { weights: &weights },
            &mut budget,
        )?;
        out.validate()?;
        let points: Vec<Vec3> = out.positions.cpu()?.iter().map(|p| p.truncate()).collect();
        assert!(
            points
                .iter()
                .any(|p| p.distance(Vec3::new(0.05, 0.05, 1.0)) < 1e-5)
        );
        assert!(
            points
                .iter()
                .any(|p| p.distance(Vec3::new(0.1, 0.1, 0.0)) < 1e-5)
        );
        let zero = vec![(0u32, 1u32, 0.0f32); weights.len()];
        let mut uv = vec![[0.2, 0.4]; cage.topology.indices.len()];
        let before_uv = uv.clone();
        let mut budget = usize::MAX;
        let unchanged = apply_with_options(
            &engine,
            &cage,
            &mut uv,
            &Bevel::edges(0.1, 1),
            &BevelGeometryOptions::default(),
            BevelLimit::Weight { weights: &zero },
            &mut budget,
        )?;
        assert_eq!(unchanged.topology.face_count(), 6);
        assert_eq!(unchanged.vertex_count(), 8);
        assert_eq!(uv, before_uv);
        Ok(())
    }

    #[test]
    fn superellipse_profile_is_applied_to_bevel_strips() -> Result<()> {
        let engine = Engine::cpu();
        let (positions, faces) = unit_cube();
        let cage = cage_from(&positions, &faces, &[]);
        let mut uv = Vec::new();
        let mut budget = usize::MAX;
        let out = apply_with_options(
            &engine,
            &cage,
            &mut uv,
            &Bevel::edges(0.1, 2),
            &BevelGeometryOptions {
                profile: 0.7,
                clamp_overlap: true,
            },
            BevelLimit::Angle(30.0_f32.to_radians()),
            &mut budget,
        )?;
        out.validate()?;
        let points: Vec<Vec3> = out.positions.cpu()?.iter().map(|p| p.truncate()).collect();
        // Vertical edge at x=y=0 with mid profile 0.7: endpoints are
        // (0.1, 0.1, z/z-0.1) and the middle bulges toward the original edge.
        let expected = Vec3::new(0.0, 0.0, 1.0)
            + Vec3::new(
                0.1 * (1.0 - 0.7f32.sqrt()) + 0.1 * (1.0 - 0.7f32.sqrt()),
                0.0,
                0.0,
            );
        // Ensure the generated cloud differs from the circular profile and
        // contains the expected superellipse midpoint on an edge strip.
        assert!(
            points
                .iter()
                .any(|p| (p.x - 0.1 * (1.0 - 0.7f32.sqrt())).abs() < 1e-4
                    && (p.y - 0.1 * (1.0 - 0.7f32.sqrt())).abs() < 1e-4),
            "missing superellipse midpoint {expected:?}"
        );
        Ok(())
    }
}
