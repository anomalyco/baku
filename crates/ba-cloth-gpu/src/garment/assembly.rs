//! Garments joined into one indexed mesh, with everything stages need about
//! the cloth at rest. Vertex and triangle ids are global.
use super::{Garment, Material, Rest, RestFold};
use crate::{Face, Point, Result};
use glam::{DMat2, DMat3, DVec2, DVec3, Vec2, Vec3};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::SQRT_2;
use std::ops::Range;

/// Cloth folded under on each side of a seam, m. It doubles the cloth there.
const SEAM_ALLOWANCE: f32 = 0.01;

/// Two triangles sharing the edge `ids[0]`–`ids[1]`, with opposite corners
/// `ids[2]` in the first and `ids[3]` in the second.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hinge {
    pub ids: [u32; 4],
    pub triangles: [u32; 2],
    /// Signed fold angle at rest, radians.
    pub angle: f32,
    /// Bending rigidity relative to the fabric.
    pub stiffness: f32,
    /// Torque per radian where the cloth around bends alike, N·m, with
    /// `stiffness` applied.
    pub rigidity: f32,
    /// Width of cloth that bends in this fold, m: angle / width is a curvature.
    pub width: f32,
    /// Pressed by a `Crease`, so wear does not move its rest angle.
    pub pressed: bool,
}

/// Share of a fold in the moment around a vertex.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Spoke {
    pub hinge: u32,
    pub moment: Vec3,
}

/// Cloth around a vertex that bends as one.
#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub vertex: u32,
    pub spokes: Range<usize>,
    /// Relative growth of the moment M with |M|².
    pub hardening: f32,
    /// Damping time, s.
    pub damping: f32,
}

#[derive(Clone, Debug)]
#[allow(dead_code)] // Until every stage has landed.
pub(crate) struct SeamPair {
    pub ids: [u32; 2],
    /// Index over the seam pairs of all garments.
    pub index: u32,
    pub start_frame: u32,
    pub frames: u32,
    /// Gap that counts as closed, m.
    pub reach: f32,
}

/// A triangle along the longer edge of an open seam, and the rest shape that it
/// takes on while the seam closes.
#[derive(Clone, Debug)]
pub(crate) struct Ease {
    pub triangle: u32,
    pub corners: [Vec2; 3],
    pub start_frame: u32,
    pub frames: u32,
}

/// One side of an edge: a triangle of a garment and its opposite corner.
#[derive(Clone, Copy)]
struct Side {
    edge: [u32; 2],
    corner: u32,
    triangle: u32,
}

/// A closed seam is not a constraint: its vertices are one vertex here, with
/// their joint mass, and the cloth is continuous across it. `seams` holds the
/// pairs that are still apart.
pub(crate) struct Assembly {
    pub positions: Vec<Point>,
    pub triangles: Vec<Face>,
    pub ranges: Vec<Range<usize>>,
    /// Vertex here of every vertex of the garments as given.
    pub vertex_of: Vec<u32>,
    /// Given vertex whose target each vertex follows where it is held.
    pub target_of: Vec<u32>,
    /// Start index in `vertex_of` of each garment as given.
    pub given_starts: Vec<usize>,
    /// Worn order of each vertex (max of its incident triangles' layers).
    pub layers: Vec<u32>,
    /// Worn order of each triangle.
    pub triangle_layer: Vec<u32>,
    /// Generic collision-filter part ID of each triangle.
    pub triangle_part: Vec<u32>,
    pub pins: Vec<f32>,
    /// Physical soft-pin stiffness per vertex, N/m (0 when free or hard-pinned).
    pub pin_stiffness: Vec<f32>,
    /// Of the free vertex, also where a pin holds it.
    pub inverse_mass: Vec<f32>,
    pub materials: Vec<Material>,
    pub triangle_material: Vec<u32>,
    /// Flat rest shape of every triangle in metres, x weft, y warp, elastic applied.
    pub corners: Vec<[Vec2; 3]>,
    /// True for sliver triangles (tiny altitude) left out of the thread stages.
    pub thread_tri: Vec<bool>,
    /// Vertices excluded from the thread stages only because every incident
    /// triangle is a sliver, and not pinned by the caller. They follow their
    /// active neighbours' displacement after settling instead of staying frozen.
    pub sliver_only: Vec<bool>,
    pub hinges: Vec<Hinge>,
    /// In order of their vertices. Most have one, borders without folds none.
    pub nodes: Vec<Node>,
    pub spokes: Vec<Spoke>,
    pub seams: Vec<SeamPair>,
    pub eases: Vec<Ease>,
    pub chambers: Vec<super::Chamber>,
    pub attachments: Vec<super::Attachment>,
}

/// Signed dihedral angle over the edge `a`–`b`, with `c` left of it and `d`
/// right of it seen from the front of the cloth. 0 is flat. Positive bends
/// away from the front, like the edges of a box whose front is outside;
/// negative is a valley; at ±π the cloth is doubled over.
pub fn fold_angle(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> f32 {
    let e = b - a;
    let l = e.cross(c - a);
    let r = (d - a).cross(e);
    e.normalize_or_zero().dot(l.cross(r)).atan2(l.dot(r))
}

/// One side of a hinge in the grain of its triangle.
struct Flank {
    along: DVec2,
    /// Towards the first triangle on both sides.
    across: DVec2,
    length: f64,
    height: f64,
}

impl Flank {
    fn new(cloth: &Assembly, hinge: &Hinge, second: bool) -> Self {
        let t = hinge.triangles[usize::from(second)] as usize;
        let at = |id: u32| {
            let k = cloth.triangles[t].iter().position(|&i| i == id);
            cloth.corners[t][k.expect("a hinge joins its triangles")].as_dvec2()
        };
        let [a, b, ..] = hinge.ids;
        let (a, b, c) = (at(a), at(b), at(hinge.ids[2 + usize::from(second)]));
        let length = (b - a).length();
        let along = (b - a) / length;
        let to = c - a;
        let up = to - along * along.dot(to);
        let height = up.length();
        Self {
            along,
            across: up / if second { -height } else { height },
            length,
            height,
        }
    }
}

/// `n nᵀ` as (xx, yy, √2 xy), so that products are those of the tensors.
fn square(n: DVec2) -> DVec3 {
    DVec3::new(n.x * n.x, n.y * n.y, SQRT_2 * n.x * n.y)
}

/// Bending energy per area is ½ kᵀ C k with k = (Kxx, Kyy, √2 Kxy) and this
/// diagonal C. Bending along the bias mixes all three, which gives the twist.
fn plate(material: &Material) -> DVec3 {
    let [warp, weft, bias] = material.bend.map(f64::from);
    DVec3::new(weft, warp, 2. * bias - 0.5 * (warp + weft))
}

/// Seam pairs that need no closing, over all garments.
pub(crate) fn closed_from_start(garments: &[Garment]) -> Vec<bool> {
    let seams = garments.iter().flat_map(|g| &g.seams);
    seams
        .flat_map(|s| std::iter::repeat_n(s.start_frame + s.frames == 0, s.pairs.len()))
        .collect()
}

/// Numbers vertices joined by `pairs` alike, in input order.
pub(crate) fn join(n: usize, pairs: impl Iterator<Item = [u32; 2]>) -> (Vec<u32>, usize) {
    fn first(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    let mut parent: Vec<u32> = (0..n as u32).collect();
    for [a, b] in pairs {
        let (a, b) = (first(&mut parent, a), first(&mut parent, b));
        parent[a.max(b) as usize] = a.min(b);
    }
    let mut count = 0;
    let mut ids = vec![0; n];
    for i in 0..n {
        let k = first(&mut parent, i as u32) as usize;
        ids[i] = if k == i {
            count += 1;
            count as u32 - 1
        } else {
            ids[k]
        };
    }
    (ids, count)
}

impl Assembly {
    pub fn new(garments: &[Garment]) -> Result<Self> {
        Self::sewn(garments, &closed_from_start(garments))
    }

    /// `closed` tells for every seam pair whether it is one vertex by now.
    /// Triangles keep their numbers. A hinge keeps its two triangles, but one across
    /// a seam goes where a third panel joins it.
    pub fn sewn(garments: &[Garment], closed: &[bool]) -> Result<Self> {
        if garments.is_empty() {
            return Err("cloth needs a garment".into());
        }
        let mut out = Self {
            positions: vec![],
            triangles: vec![],
            ranges: vec![],
            vertex_of: vec![],
            target_of: vec![],
            given_starts: vec![],
            layers: vec![],
            triangle_layer: vec![],
            triangle_part: vec![],
            pins: vec![],
            pin_stiffness: vec![],
            inverse_mass: vec![],
            materials: vec![],
            triangle_material: vec![],
            corners: vec![],
            thread_tri: vec![],
            sliver_only: vec![],
            hinges: vec![],
            nodes: vec![],
            spokes: vec![],
            seams: vec![],
            eases: vec![],
            chambers: vec![],
            attachments: vec![],
        };
        let mut first = 0;
        let mut joints = vec![];
        let mut plates = vec![];
        for g in garments {
            g.validate()?;
            let pairs = g.seams.iter().map(|s| s.pairs.len()).sum::<usize>();
            joints.extend(out.add(g, first as u32, &closed[first..first + pairs])?);
            first += pairs;
            plates.extend(plates_of(g, &out.corners[plates.len()..]));
        }
        out.hinges.append(&mut joints);
        out.add_nodes(&plates);
        Ok(out)
    }

    /// Returns the hinges across closed seams.
    fn add(&mut self, g: &Garment, first_pair: u32, closed: &[bool]) -> Result<Vec<Hinge>> {
        let bad = |what: String| format!("garment '{}': {what}", g.name);
        let n = g.positions.len();
        let base = self.positions.len() as u32;
        let given = self.vertex_of.len() as u32;
        let first_triangle = self.triangles.len() as u32;
        let first_material = self.materials.len() as u32;
        let or_one = |values: &[f32], i: usize| values.get(i).copied().unwrap_or(1.);
        let pairs = || {
            g.seams
                .iter()
                .flat_map(|s| s.pairs.iter().map(move |p| (s, *p)))
        };
        let sewn = pairs().zip(closed).filter(|(_, closed)| **closed);
        let (own, count) = join(n, sewn.map(|((_, pair), _)| pair));
        let id = |i: u32| base + own[i as usize];
        let key = |a: u32, b: u32| [a.min(b), a.max(b)];
        let mut mass = vec![0f32; n];
        let sides: Vec<Side> = (first_triangle..)
            .zip(&g.triangles)
            .flat_map(|(t, face)| edges(face, t))
            .collect();
        let mut order: Vec<([u32; 2], u32)> = (0..)
            .zip(&sides)
            .map(|(k, s): (u32, _)| (key(s.edge[0], s.edge[1]), k))
            .collect();
        order.sort_unstable();
        let mut mates = vec![u32::MAX; sides.len()];
        for same in order.chunk_by(|a, b| a.0 == b.0) {
            match same {
                [_] => {}
                [first, second] => {
                    mates[first.1 as usize] = second.1;
                    mates[second.1 as usize] = first.1;
                }
                _ => {
                    let [a, b] = sides[same[2].1 as usize].edge;
                    return Err(bad(format!("edge {a}-{b} joins more than two triangles")));
                }
            }
        }
        let creases: HashMap<[u32; 2], &super::Crease> = g
            .creases
            .iter()
            .map(|c| (key(c.edge[0], c.edge[1]), c))
            .collect();
        let shape: &[Point] = match &g.rest {
            Rest::Shape { positions, .. } => positions,
            Rest::Pattern { .. } => &g.positions,
        };
        let at = |i: u32| Vec3::from(shape[i as usize]);
        let hinge = |first: &Side, second: &Side| {
            let ([a, b], [p, q]) = (second.edge, first.edge);
            let crease = creases.get(&key(a, b)).or(creases.get(&key(p, q)));
            // Panels that lie apart in the rest shape are sewn flat.
            let near = |i: u32, j: u32| {
                at(i).distance_squared(at(j)) <= 1e-6 * at(a).distance_squared(at(b))
            };
            let whole = near(p, a) && near(q, b) || near(p, b) && near(q, a);
            // The second triangle runs along the edge the other way round.
            let ids = [b, a, first.corner, second.corner];
            let angle = match (crease, g.folds) {
                (Some(crease), _) => crease.angle,
                (None, RestFold::FromShape) if whole => {
                    fold_angle(at(ids[0]), at(ids[1]), at(ids[2]), at(ids[3]))
                }
                (None, _) => 0.,
            };
            let own = 0.5 * (or_one(&g.stiffness, a as usize) + or_one(&g.stiffness, b as usize));
            Hinge {
                ids: ids.map(id),
                triangles: [first.triangle, second.triangle],
                angle,
                stiffness: own * crease.map_or(1., |c| c.stiffness),
                rigidity: 0.,
                width: 0.,
                pressed: crease.is_some(),
            }
        };
        // Of every edge as cut, before elastic pulls it in.
        let mut lengths: Vec<[f32; 3]> = Vec::with_capacity(g.triangles.len());
        let mut tri_areas: Vec<f32> = Vec::with_capacity(g.triangles.len());
        let mut vertex_layer = vec![0u32; count];
        let mut has_layer = vec![false; count];
        for (t, face) in g.triangles.iter().enumerate() {
            let mut flat = match &g.rest {
                Rest::Pattern { corners } => corners[t].map(Vec2::from),
                Rest::Shape { warp, .. } => {
                    let [a, b, c] = face.map(at);
                    let normal = (b - a).cross(c - a).normalize_or_zero();
                    let along = Vec3::from(*warp);
                    let project = |v: Vec3| v - normal * normal.dot(v);
                    let mut y = project(along);
                    if y.length_squared() < 1e-6 * along.length_squared() {
                        // The warp stands on this triangle. Any direction will do
                        // as long as its neighbours take the same one.
                        y = project(Vec3::new(along.y, along.z, along.x));
                        if y.length_squared() < 1e-6 * along.length_squared() {
                            y = project(Vec3::new(-along.y, along.x, along.z));
                        }
                    }
                    let y = y.normalize_or_zero();
                    let x = y.cross(normal);
                    [a, b, c].map(|p| Vec2::new((p - a).dot(x), (p - a).dot(y)))
                }
            };
            let area = 0.5 * (flat[1] - flat[0]).perp_dot(flat[2] - flat[0]).abs();
            if !(area > 1e-12) {
                return Err(bad(format!("triangle {t} has no area at rest")));
            }
            lengths.push([0, 1, 2].map(|k| flat[k].distance(flat[(k + 1) % 3])));
            tri_areas.push(area);
            let local = g.triangle_material.get(t).copied().unwrap_or(0);
            let density = g.materials[local as usize].kg_m2;
            for &i in face {
                mass[i as usize] += area * density / 3.;
            }
            if !g.elastic.is_empty() {
                let scale = face.iter().fold(Vec2::ZERO, |s, &i| {
                    let [warp, weft] = g.elastic[i as usize];
                    s + Vec2::new(weft, warp)
                }) / 3.;
                flat = flat.map(|p| p * scale);
            }
            self.corners.push(flat);
            let ids = face.map(id);
            if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
                return Err(bad(format!("a seam closes triangle {t} onto itself")));
            }
            self.triangles.push(ids);
            self.triangle_material.push(first_material + local);
            let tl = g.triangle_layer.get(t).copied().unwrap_or(g.layer);
            self.triangle_layer.push(tl);
            self.triangle_part
                .push(g.triangle_part.get(t).copied().unwrap_or(0));
            for &v in face {
                let k = own[v as usize] as usize;
                if has_layer[k] {
                    vertex_layer[k] = vertex_layer[k].max(tl);
                } else {
                    vertex_layer[k] = tl;
                    has_layer[k] = true;
                }
            }
            for k in 3 * t..3 * t + 3 {
                let mate = mates[k] as usize;
                if mate < k {
                    self.hinges.push(hinge(&sides[mate], &sides[k]));
                }
            }
        }
        // Sliver triangles: altitude too small against the longest edge or against the
        // typical edge (thin strips and tiny facets). Their thread gradients are near
        // singular, so the thread stages skip them.
        let mut all_lens: Vec<f32> = lengths.iter().flatten().copied().filter(|l| l.is_finite() && *l > 0.).collect();
        all_lens.sort_unstable_by(f32::total_cmp);
        let median_edge = all_lens.get(all_lens.len() / 2).copied().unwrap_or(0.);
        let mut sliver = Vec::with_capacity(g.triangles.len());
        for (t, lens) in lengths.iter().enumerate() {
            let longest = lens[0].max(lens[1]).max(lens[2]);
            let h = if longest > 0. { 2. * tri_areas[t] / longest } else { 0. };
            sliver.push(!(h >= 0.05 * longest) || h < 0.05 * median_edge);
        }
        self.thread_tri.extend_from_slice(&sliver);
        let mut k_thread = vec![false; count];
        for (t, face) in g.triangles.iter().enumerate() {
            if !sliver[t] {
                for &i in face {
                    k_thread[own[i as usize] as usize] = true;
                }
            }
        }
        let mut sewn = vec![false; n];
        for &i in g.seams.iter().flat_map(|s| s.pairs.iter().flatten()) {
            sewn[i as usize] = true;
        }
        for c in &g.creases {
            let [a, b] = c.edge;
            let seam = sewn[a as usize] && sewn[b as usize];
            let found = order.binary_search_by_key(&key(a, b), |e| e.0);
            let inner = |k: usize| seam || mates[order[k].1 as usize] != u32::MAX;
            if !found.is_ok_and(inner) {
                return Err(bad(format!("crease {a}-{b} is not between two triangles")));
            }
        }
        // Open edges in rows that a seam has joined, by the vertex numbers in `ids`.
        let rows = |ids: &[u32]| {
            let mut rows: Vec<Vec<Side>> = vec![];
            let mut row_of: HashMap<[u32; 2], usize> = HashMap::new();
            for (side, mate) in sides.iter().zip(&mates) {
                if *mate == u32::MAX {
                    let [a, b] = side.edge.map(|i| ids[i as usize]);
                    let row = *row_of.entry(key(a, b)).or_insert(rows.len());
                    if row == rows.len() {
                        rows.push(vec![]);
                    }
                    rows[row].push(*side);
                }
            }
            rows.retain(|row| row.len() > 1);
            rows
        };
        if !g.seams.is_empty() {
            self.ease(
                g,
                first_triangle,
                &rows(&join(n, pairs().map(|p| p.1)).0),
                &lengths,
                &own,
            );
        }
        let mut joints = vec![];
        if count < n {
            for row in rows(&own) {
                // Where three or more panels meet there is no single fold to resist.
                if let [first, second] = &row[..]
                    && id(first.corner) != id(second.corner)
                {
                    joints.push(hinge(first, second));
                }
            }
        }
        if let Some(i) = mass.iter().position(|m| !(*m > 0.)) {
            return Err(bad(format!("vertex {i} belongs to no triangle")));
        }
        // Derive mesh-independent physical soft-pin stiffness (N/m) for vertices
        // with `0 < pins[i] < 1` and no explicit `pin_stiffness[i]`.
        let raw_pin = |i: usize| g.pins.get(i).copied().unwrap_or(0.);
        let raw_k = |i: usize| g.pin_stiffness.get(i).copied().unwrap_or(0.);
        let is_hard = |i: usize| raw_pin(i) == 1. || raw_k(i).is_infinite();
        let needs_default_k = (0..n).any(|i| !is_hard(i) && raw_k(i) == 0. && raw_pin(i) > 0.);
        let (mut pinned_area, mut pinned_len) = (vec![0f32; n], vec![0f32; n]);
        if needs_default_k {
            let mut seen_edges = std::collections::HashSet::new();
            for (t, face) in g.triangles.iter().enumerate() {
                if face.iter().all(|&v| raw_pin(v as usize) > 0.) {
                    let share = tri_areas[t] / 3.;
                    for &v in face {
                        pinned_area[v as usize] += share;
                    }
                }
                for e in 0..3 {
                    let (a, b) = (face[e], face[(e + 1) % 3]);
                    if raw_pin(a as usize) > 0.
                        && raw_pin(b as usize) > 0.
                        && seen_edges.insert(key(a, b))
                    {
                        let half = 0.5 * lengths[t][e];
                        pinned_len[a as usize] += half;
                        pinned_len[b as usize] += half;
                    }
                }
            }
        }
        let vertex_k = |i: usize| -> f32 {
            if is_hard(i) {
                return 0.;
            }
            let explicit = raw_k(i);
            if explicit > 0. {
                return explicit;
            }
            let w = raw_pin(i);
            if !(w > 0.) {
                return 0.;
            }
            let s = w / (1. - w);
            if pinned_area[i] > 0. {
                super::DEFAULT_PIN_AREA_STIFFNESS * s * pinned_area[i]
            } else if pinned_len[i] > 0. {
                super::DEFAULT_PIN_STIFFNESS * s * pinned_len[i]
            } else {
                super::DEFAULT_PIN_STIFFNESS * s
            }
        };
        let mut total = vec![0f32; count];
        let mut center = vec![Vec3::ZERO; count];
        let mut holder = vec![u32::MAX; count];
        let mut merged_pin = vec![0f32; count];
        let mut merged_k = vec![0f32; count];
        for (i, &k) in own.iter().enumerate() {
            let k = k as usize;
            let ki = vertex_k(i);
            let pi = if is_hard(i) {
                1.
            } else if ki > 0. && raw_pin(i) == 0. {
                0.5
            } else {
                raw_pin(i)
            };
            if holder[k] == u32::MAX {
                holder[k] = i as u32;
                center[k] = g.positions[i].into();
            } else {
                let h = holder[k] as usize;
                let better = (is_hard(i) && !is_hard(h))
                    || (is_hard(i) == is_hard(h)
                        && (ki > vertex_k(h) || (ki == vertex_k(h) && raw_pin(i) > raw_pin(h))));
                if better {
                    holder[k] = i as u32;
                }
            }
            merged_pin[k] = merged_pin[k].max(pi);
            merged_k[k] += ki;
            total[k] += mass[i];
            // Exact where the points already agree.
            let away = Vec3::from(g.positions[i]) - center[k];
            center[k] += away * (mass[i] / total[k]);
        }
        for (p, k) in merged_pin.iter().zip(&mut merged_k) {
            if *p == 1. {
                *k = 0.;
            }
        }
        // Remember which vertices no caller held before slivers were pinned, so
        // they can ride along with the settled cloth instead of freezing in place.
        let caller_pinned: Vec<bool> = merged_pin.iter().map(|&p| p > 0.).collect();
        for (i, k) in k_thread.iter().enumerate() {
            if !*k {
                merged_pin[i] = 1.;
                merged_k[i] = 0.;
            }
        }
        self.sliver_only
            .extend((0..count).map(|i| !k_thread[i] && !caller_pinned[i]));
        self.given_starts.push(given as usize);
        self.inverse_mass.extend(total.iter().map(|m| 1. / m));
        self.positions.extend(center.iter().map(|p| p.to_array()));
        self.pins.extend(merged_pin);
        self.pin_stiffness.extend(merged_k);
        self.target_of.extend(holder.iter().map(|i| given + i));
        self.vertex_of.extend(own.iter().map(|i| base + i));
        self.ranges.push(base as usize..self.positions.len());
        self.layers.extend(vertex_layer);
        self.attachments
            .extend(g.attachments.iter().map(|a| super::Attachment {
                vertex: id(a.vertex),
                ..*a
            }));
        self.materials.extend(g.materials.iter().cloned());
        let thickest = g.materials.iter().fold(0f32, |t, m| t.max(m.thickness));
        for ((index, (seam, pair)), closed) in (first_pair..).zip(pairs()).zip(closed) {
            let ids = pair.map(id);
            if !closed && ids[0] != ids[1] {
                self.seams.push(SeamPair {
                    ids,
                    index,
                    start_frame: seam.start_frame,
                    frames: seam.frames,
                    reach: 0.5 * thickest,
                });
            }
        }
        self.chambers
            .extend(g.chambers.iter().map(|c| super::Chamber {
                triangles: c.triangles.iter().map(|t| first_triangle + t).collect(),
                ..c.clone()
            }));
        Ok(joints)
    }

    /// The stitches hold the longer edge of a seam in folds finer than the mesh. Its
    /// own length would push the shorter one apart instead. `lengths` are those of
    /// all edges as cut, `own` numbers vertices that have met alike.
    fn ease(
        &mut self,
        g: &Garment,
        first_triangle: u32,
        rows: &[Vec<Side>],
        lengths: &[[f32; 3]],
        own: &[u32],
    ) {
        // When the last seam at each vertex starts, and the frames it takes.
        let mut time = vec![[0u32; 2]; g.positions.len()];
        for s in &g.seams {
            for &i in s.pairs.iter().flatten() {
                let now = &mut time[i as usize];
                if s.start_frame + s.frames > now[0] + now[1] {
                    *now = [s.start_frame, s.frames];
                }
            }
        }
        let mut eased: BTreeMap<usize, Ease> = BTreeMap::new();
        for row in rows {
            let at = |side: &Side| {
                let t = (side.triangle - first_triangle) as usize;
                let k = g.triangles[t].iter().position(|&i| i == side.edge[0]);
                (t, k.expect("a side belongs to its triangle"))
            };
            let length = |side: &Side| {
                let (t, k) = at(side);
                lengths[t][k]
            };
            let shortest = row.iter().map(length).fold(f32::INFINITY, f32::min);
            let ends = |side: &Side| {
                let [a, b] = side.edge.map(|i| own[i as usize]);
                [a.min(b), a.max(b)]
            };
            let met = row.iter().all(|side| ends(side) == ends(&row[0]));
            for side in row {
                let (t, k) = at(side);
                if length(side) <= shortest {
                    continue;
                }
                let triangle = first_triangle as usize + t;
                let ease = eased.entry(triangle).or_insert(Ease {
                    triangle: triangle as u32,
                    corners: self.corners[triangle],
                    start_frame: 0,
                    frames: 0,
                });
                if !met {
                    let [start, frames] = time[side.edge[0] as usize];
                    if start + frames >= ease.start_frame + ease.frames {
                        (ease.start_frame, ease.frames) = (start, frames.max(1));
                    }
                }
                let flat = &mut ease.corners;
                let along = (flat[(k + 1) % 3] - flat[k]).normalize();
                let tip = flat[(k + 2) % 3];
                for i in [k, (k + 1) % 3] {
                    let past = (flat[i] - tip).dot(along);
                    flat[i] += along * past * (shortest / length(side) - 1.);
                }
            }
        }
        for (t, ease) in eased {
            if ease.frames == 0 {
                self.corners[t] = ease.corners;
            } else {
                self.eases.push(ease);
            }
        }
    }

    /// What resists bending. A stiffness per edge alone depends on how the mesh is
    /// cut, by up to three times. So the cloth bends by the mean curvature around
    /// each vertex, ½ Σ l θ n nᵀ over its edges per area, against the plate there.
    /// The energy is ½ |M|² with M = Σ θ `Spoke::moment`.
    fn add_nodes(&mut self, plates: &[DVec3]) {
        let count = self.hinges.len();
        let mut flanks = Vec::with_capacity(count);
        let mut scales = Vec::with_capacity(count);
        for id in 0..count {
            let h = self.hinges[id];
            let pair = [false, true].map(|second| Flank::new(self, &h, second));
            let [s, r] = &pair;
            let l = 0.5 * (s.length + r.length);
            // Each side bends in its own cloth with the same moment, so two
            // different cloths add their compliances, not their stiffnesses.
            let [p, q] = [0, 1].map(|i| {
                let k = square(pair[i].across);
                (plates[h.triangles[i] as usize] * k).dot(k)
            });
            let series = 4. * p * q / (p + q).powi(2).max(f64::MIN_POSITIVE);
            let scale = series * f64::from(h.stiffness);
            scales.push(scale.sqrt());
            let area = 0.5 * (s.length * s.height + r.length * r.height);
            self.hinges[id].rigidity = (0.5 * (p + q) * l * l / area * scale) as f32;
            self.hinges[id].width = (0.5 * (s.height + r.height)) as f32;
            flanks.push(pair);
        }
        let mut starts = vec![0; self.positions.len() + 1];
        for &i in self.hinges.iter().flat_map(|h| &h.ids[..2]) {
            starts[i as usize + 1] += 1;
        }
        for i in 0..self.positions.len() {
            starts[i + 1] += starts[i];
        }
        let mut next = starts.clone();
        let mut around = vec![0u32; 2 * count];
        for (h, id) in self.hinges.iter().zip(0..) {
            for &i in &h.ids[..2] {
                around[next[i as usize]] = id;
                next[i as usize] += 1;
            }
        }
        let mut left = vec![];
        let mut fan: Vec<(u32, DMat2)> = vec![];
        let mut turned = vec![];
        for v in 0..self.positions.len() {
            left.clear();
            left.extend_from_slice(&around[starts[v]..starts[v + 1]]);
            // Panels have their own grain, turned or mirrored. Going around the
            // vertex, every fold is brought into the grain of the first triangle.
            // Panels that meet in this point alone bend on their own.
            while let Some(&first) = left.first() {
                fan.clear();
                fan.push((self.hinges[first as usize].triangles[0], DMat2::IDENTITY));
                turned.clear();
                let mut grown = true;
                while std::mem::take(&mut grown) {
                    left.retain(|&id| {
                        let known = |t: u32| fan.iter().find(|f| f.0 == t).map(|f| f.1);
                        let [s, r] = &flanks[id as usize];
                        let [one, two] = self.hinges[id as usize].triangles;
                        let across = DMat2::from_cols(s.along, s.across)
                            * DMat2::from_cols(r.along, r.across).transpose();
                        let (grain, other) = match (known(one), known(two)) {
                            (None, None) => return true,
                            (Some(grain), _) => (grain, (two, grain * across)),
                            (_, Some(grain)) => {
                                let grain = grain * across.transpose();
                                (grain, (one, grain))
                            }
                        };
                        if known(other.0).is_none() {
                            fan.push(other);
                        }
                        grown = true;
                        let l = 0.5 * (s.length + r.length) * scales[id as usize];
                        turned.push((id, square(grain * s.across) * 0.5 * l));
                        false
                    });
                }
                let mut area = 0.;
                let mut plate = DMat3::ZERO;
                let (mut hardening, mut damping) = (0., 0.);
                for &(t, grain) in &fan {
                    let [a, b, c] = self.corners[t as usize].map(|p| p.as_dvec2());
                    let share = (b - a).perp_dot(c - a).abs() / 6.;
                    area += share;
                    let m = &self.materials[self.triangle_material[t as usize] as usize];
                    hardening += share * f64::from(m.bend_hardening);
                    damping += share * f64::from(m.damping[1]);
                    let c = plates[t as usize] * share;
                    // The columns are the threads and their diagonal.
                    let [x, y] = [grain.x_axis, grain.y_axis];
                    let bias = DVec3::new(x.x * y.x, x.y * y.y, 0.) * SQRT_2
                        + DVec3::Z * (x.x * y.y + x.y * y.x);
                    for (k, c) in [square(x), square(y), bias].into_iter().zip(c.to_array()) {
                        plate += DMat3::from_cols(k * k.x, k * k.y, k * k.z) * c;
                    }
                }
                let mean = 0.5 * (plate.x_axis.x + plate.y_axis.y);
                let root = root(plate * (1. / (area * area)));
                let first = self.spokes.len();
                self.spokes.extend(turned.iter().map(|&(hinge, k)| Spoke {
                    hinge,
                    moment: (root * k).as_vec3(),
                }));
                self.nodes.push(Node {
                    vertex: v as u32,
                    spokes: first..self.spokes.len(),
                    // The squared curvature is |M|² / mean here.
                    hardening: if mean > 0. {
                        hardening / area / mean
                    } else {
                        0.
                    } as f32,
                    damping: (damping / area) as f32,
                });
            }
        }
    }
}
fn edges(face: &Face, triangle: u32) -> [Side; 3] {
    [0, 1, 2].map(|k| Side {
        edge: [face[k], face[(k + 1) % 3]],
        corner: face[(k + 2) % 3],
        triangle,
    })
}

/// Bending stiffness of every triangle, with the cloth folded under at seams.
fn plates_of(g: &Garment, corners: &[[Vec2; 3]]) -> Vec<DVec3> {
    let plates: Vec<DVec3> = g.materials.iter().map(plate).collect();
    let own = |t: usize| plates[g.triangle_material.get(t).copied().unwrap_or(0) as usize];
    if g.seams.is_empty() {
        return (0..g.triangles.len()).map(own).collect();
    }
    let mut distance = vec![f32::INFINITY; g.positions.len()];
    for &i in g.seams.iter().flat_map(|s| s.pairs.iter().flatten()) {
        distance[i as usize] = 0.;
    }
    loop {
        let mut moved = false;
        for (face, flat) in g.triangles.iter().zip(corners) {
            for k in 0..3 {
                let [i, j] = [k, (k + 1) % 3];
                let [a, b] = [face[i] as usize, face[j] as usize];
                let l = flat[i].distance(flat[j]);
                for (from, to) in [(a, b), (b, a)] {
                    let d = distance[from] + l;
                    if distance[from] < SEAM_ALLOWANCE && d < distance[to] {
                        distance[to] = d;
                        moved = true;
                    }
                }
            }
        }
        if !moved {
            break;
        }
    }
    let share = |face: &Face| {
        let d = face.map(|i| distance[i as usize]);
        let near = d.into_iter().fold(f32::INFINITY, f32::min);
        let far = d.into_iter().fold(0., f32::max);
        if near >= SEAM_ALLOWANCE {
            0.
        } else if far <= SEAM_ALLOWANCE {
            1.
        } else {
            f64::from((SEAM_ALLOWANCE - near) / (far - near))
        }
    };
    let faces = g.triangles.iter().enumerate();
    faces.map(|(t, face)| own(t) * (1. + share(face))).collect()
}

/// R with Rᵀ R = `m`, for a symmetric `m` that has no negative direction.
fn root(m: DMat3) -> DMat3 {
    let mut l = [[0f64; 3]; 3];
    let least = 1e-12 * (m.x_axis.x + m.y_axis.y + m.z_axis.z);
    for k in 0..3 {
        let done = |i: usize| (0..k).map(|j| l[i][j] * l[k][j]).sum::<f64>();
        let column = [0, 1, 2].map(|i| m.col(k)[i] - done(i));
        if column[k] > least {
            for i in k..3 {
                l[i][k] = column[i] / column[k].sqrt();
            }
        }
    }
    DMat3::from_cols_array_2d(&l)
}
#[test]
fn a_closed_seam_is_one_row_of_vertices_with_a_fold_across() {
    let quad = |x: f32| [[x, 0., 0.], [x + 1., 0., 0.], [x + 1., 0., 1.], [x, 0., 1.]];
    let points = [quad(0.), quad(3.)].concat();
    let faces = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
    let mut g = Garment::new("panels", points, faces, super::testing::cotton());
    g.pins = vec![0., 0., 0., 0., 0., 0., 0., 0.5];
    g.seams = vec![super::Seam {
        pairs: vec![[1, 4], [2, 7]],
        start_frame: 2,
        frames: 10,
    }];
    let apart = Assembly::new(std::slice::from_ref(&g)).unwrap();
    assert_eq!((apart.positions.len(), apart.seams.len()), (8, 2));
    let sewn = Assembly::sewn(std::slice::from_ref(&g), &[true; 2]).unwrap();
    assert_eq!((sewn.positions.len(), sewn.seams.len()), (6, 0));
    assert_eq!(sewn.vertex_of, [0, 1, 2, 3, 1, 4, 5, 2]);
    assert_eq!((sewn.pins[2], sewn.target_of[2]), (0.5, 7));
    // A third and two thirds of a square metre meet at the row's ends.
    let mass = |i: usize| 1. / sewn.inverse_mass[i];
    assert!((mass(1) - 0.12 * (1. / 6. + 1. / 3.)).abs() < 1e-6);
    assert!((sewn.positions[1][0] - (1. + 2. * 2. / 3.)).abs() < 1e-6);
    assert_eq!(sewn.hinges.len(), 3);
    let across = sewn.hinges[2];
    assert_eq!((across.angle, across.triangles), (0., [0, 3]));

    let same = |a: &Hinge, b: &Hinge| a.triangles == b.triangles && a.angle == b.angle;
    assert!(
        apart
            .hinges
            .iter()
            .zip(&sewn.hinges)
            .all(|(a, b)| same(a, b))
    );

    g.seams[0].pairs = vec![[0, 1]];
    let error = Assembly::sewn(&[g], &[true]).err().unwrap();
    assert!(error.contains("triangle 0"), "{error}");
}
#[test]
fn a_longer_edge_is_eased_into_the_shorter_one() {
    let points = vec![
        [0., 0., 0.],
        [1., 0., 0.],
        [0.5, 0., 1.],
        [0., 0., -1.],
        [1.5, 0., -1.],
        [0.75, 0., -2.],
    ];
    let faces = vec![[0, 1, 2], [4, 3, 5]];
    let mut g = Garment::new("frill", points, faces, super::testing::cotton());
    g.elastic = vec![[1., 0.8], [1., 0.8], [1., 0.8], [1.; 2], [1.; 2], [1.; 2]];
    g.seams = vec![super::Seam {
        pairs: vec![[0, 3], [1, 4]],
        start_frame: 0,
        frames: 0,
    }];
    let cloth = Assembly::new(&[g]).unwrap();
    let edge = |t: usize| cloth.corners[t][0].distance(cloth.corners[t][1]);
    // Elastic pulls in its own cloth only.
    assert!((edge(0) - 0.8).abs() < 1e-6 && (edge(1) - 1.).abs() < 1e-6);
    let [a, b, c] = cloth.corners[1];
    assert!(((b - a).perp_dot(c - a).abs() - 1.).abs() < 1e-6);
    assert!(
        (1. / cloth.inverse_mass.iter().map(|w| 1. / w).sum::<f32>() * 0.12 * 1.25 - 1.).abs()
            < 1e-5
    );
}

#[test]
fn a_folded_pair_keeps_its_angle_and_a_crease_overrides_it() {
    let points = vec![[0., 0., 0.], [1., 0., 0.], [0.5, 1., 0.], [0.5, 0., 1.]];
    let mut g = Garment::new(
        "fold",
        points,
        vec![[0, 1, 2], [1, 0, 3]],
        super::testing::cotton(),
    );
    let folded = Assembly::new(std::slice::from_ref(&g)).unwrap().hinges[0];
    assert!((folded.angle.abs() - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
    g.folds = RestFold::Flat;
    assert_eq!(
        Assembly::new(std::slice::from_ref(&g)).unwrap().hinges[0].angle,
        0.
    );
    g.creases = vec![super::Crease {
        edge: [1, 0],
        angle: 2.,
        stiffness: 5.,
    }];
    let pressed = Assembly::new(&[g]).unwrap().hinges[0];
    assert_eq!((pressed.angle, pressed.stiffness), (2., 5.));
}

#[cfg(test)]
mod tests {
    use super::super::testing::{cotton, sheet};
    use super::*;

    /// Flat garment in the XY plane, warp along Y.
    fn flat(points: Vec<Point>, faces: Vec<Face>, material: Material) -> Garment {
        let mut g = Garment::new("flat", points.clone(), faces, material);
        g.rest = Rest::Shape {
            positions: points,
            warp: [0., 1., 0.],
        };
        g.folds = RestFold::Flat;
        g
    }

    fn shake(points: &mut [Point], amount: f32) {
        let mut seed = 7u32;
        for p in points {
            for v in &mut p[..2] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v += amount * ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5);
            }
        }
    }

    /// Bending energy per area at curvature 1 along `angle` from the weft.
    fn energy(mesh: &Assembly, angle: f64) -> f64 {
        let d = DVec2::new(angle.cos(), angle.sin());
        let z = |i: u32| {
            let p = mesh.positions[i as usize];
            0.5 * d.dot(DVec2::new(p[0].into(), p[1].into())).powi(2)
        };
        let at = |i: u32| {
            let p = mesh.positions[i as usize];
            DVec2::new(p[0].into(), p[1].into())
        };
        let mut sum = 0.;
        let mut folds = vec![];
        for h in &mesh.hinges {
            let [a, b, c, d] = h.ids;
            let e = at(b) - at(a);
            let slope = |c: u32| {
                let to = at(c) - at(a);
                let s = to.dot(e) / e.length_squared();
                (z(c) - (1. - s) * z(a) - s * z(b)) / (to - s * e).length()
            };
            folds.push(slope(c) + slope(d));
        }
        for node in &mesh.nodes {
            let spokes = mesh.spokes[node.spokes.clone()].iter();
            let moment = spokes.fold(DVec3::ZERO, |m, s| {
                m + s.moment.as_dvec3() * folds[s.hinge as usize]
            });
            sum += 0.5 * moment.length_squared();
        }
        let area: f64 = mesh
            .corners
            .iter()
            .map(|c| 0.5 * f64::from((c[1] - c[0]).perp_dot(c[2] - c[0]).abs()))
            .sum();
        sum / area
    }

    #[test]
    fn a_sheet_bends_with_the_rigidity_of_its_fabric_in_every_direction() {
        for bend in [[1e-5; 3], [2e-5, 8e-6, 9e-6], [6e-6, 4e-6, 3e-6]] {
            for (amount, diagonal) in [(0., 0), (0., 1), (0.004, 0), (0.004, 1)] {
                let (mut points, mut faces) = sheet(80, 80, [0.8, 0.8], 0.);
                if diagonal == 1 {
                    for (k, f) in faces.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                        let a = (k + k / 80) as u32;
                        f[0] = [a, a + 1, a + 82];
                        f[1] = [a, a + 82, a + 81];
                    }
                }
                shake(&mut points, amount);
                let mut cloth = cotton();
                cloth.bend = bend;
                let c = plate(&cloth);
                let mesh = Assembly::new(&[flat(points, faces, cloth)]).unwrap();
                for k in 0..8 {
                    let angle = f64::from(k) * std::f64::consts::PI / 8.;
                    let (s, co) = angle.sin_cos();
                    let q = DVec3::new(co * co, s * s, SQRT_2 * s * co);
                    let want = 0.5 * (c * q).dot(q);
                    let ratio = energy(&mesh, angle) / want;
                    // A square split one way or the other leans either way.
                    let most = if diagonal == 0 { 1.4 } else { 1.06 };
                    assert!(
                        (0.97..most).contains(&ratio),
                        "{bend:?} {amount} {diagonal} {k}: {ratio}"
                    );
                }
            }
        }
    }

    #[test]
    fn panels_cut_apart_or_mirrored_bend_like_whole_cloth() {
        let (points, faces) = sheet(6, 6, [0.06, 0.06], 0.);
        let mut cloth = cotton();
        cloth.bend = [2e-5, 8e-6, 9e-6];
        let whole = flat(points.clone(), faces.clone(), cloth);
        let mut cut = whole.clone();
        // Each triangle lies somewhere else on the cloth, every third face down.
        let corners = faces.iter().enumerate().map(|(t, face)| {
            face.map(|i| {
                let [x, y, _] = points[i as usize];
                let side = if t % 3 == 0 { -1. } else { 1. };
                [side * x + 0.1 * t as f32, y - 0.05 * t as f32]
            })
        });
        cut.rest = Rest::Pattern {
            corners: corners.collect(),
        };
        let [whole, cut] = [whole, cut].map(|g| Assembly::new(&[g]).unwrap());
        assert_eq!(whole.nodes.len(), cut.nodes.len());
        for (a, b) in whole.nodes.iter().zip(&cut.nodes) {
            // The moments may be turned, what folds do to each other may not.
            let pairs = |mesh: &Assembly, node: &Node| -> Vec<(u32, u32, f32)> {
                let own = &mesh.spokes[node.spokes.clone()];
                let with = |i: &Spoke| {
                    let i = *i;
                    own.iter()
                        .map(move |j| (i.hinge, j.hinge, i.moment.dot(j.moment)))
                };
                let mut out: Vec<_> = own.iter().flat_map(with).collect();
                out.sort_by_key(|p| (p.0, p.1));
                out
            };
            for (p, q) in pairs(&whole, a).iter().zip(pairs(&cut, b)) {
                assert_eq!((p.0, p.1), (q.0, q.1));
                assert!((p.2 - q.2).abs() < 2e-3 * 2e-5, "{p:?} {q:?}");
            }
        }
    }

    #[test]
    fn a_seam_doubles_the_cloth_beside_it() {
        // Two panels of 5 mm squares, sewn along x = 0.
        let (left, faces) = sheet(8, 8, [0.04, 0.04], 0.);
        let n = left.len() as u32;
        let shift = |x: f32| left.iter().map(move |p| [p[0] + x, p[1], 0.]);
        let points: Vec<Point> = shift(-0.02).chain(shift(0.02)).collect();
        let right = faces.iter().map(|f| f.map(|i| i + n));
        let faces = faces.iter().copied().chain(right).collect();
        let mut g = flat(points, faces, cotton());
        g.materials[0].bend = [1e-5; 3];
        let plain = Assembly::new(std::slice::from_ref(&g)).unwrap();
        g.seams = vec![super::super::Seam {
            pairs: (0..9).map(|j| [9 * j + 8, n + 9 * j]).collect(),
            start_frame: 0,
            frames: 0,
        }];
        let sewn = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let at = |i: u32| sewn.positions[i as usize];
        for (k, h) in sewn.hinges.iter().enumerate() {
            let [a, b] = [at(h.ids[0]), at(h.ids[1])];
            // Folds along the seam, away from the ends of the panel.
            if a[0] == b[0] && a[1].abs().max(b[1].abs()) < 0.015 {
                let away = a[0].abs();
                let want = if away < 0.0099 {
                    2.
                } else if away < 0.0101 {
                    1.33 // half of its cloth is doubled, and the soft half gives
                } else {
                    1.
                };
                let ratio = h.rigidity / 1e-5;
                assert!((ratio - want).abs() < 0.1 * want, "{away}: {ratio}");
            }
            if k < plain.hinges.len() {
                assert_eq!(h.triangles, plain.hinges[k].triangles);
            }
        }
        g.creases = vec![super::super::Crease {
            edge: [0, 20],
            angle: 1.,
            stiffness: 1.,
        }];
        let error = Assembly::new(&[g]).err().unwrap();
        assert!(error.contains("crease 0-20"), "{error}");
    }

    #[test]
    fn folds_away_from_the_front_are_positive() {
        let [a, b, c] = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let down = Vec3::new(0., -0.5, -0.5);
        let up = Vec3::new(0., -0.5, 0.5);
        let eighth = std::f32::consts::FRAC_PI_4;
        assert!((fold_angle(a, b, c, down) - eighth).abs() < 1e-6);
        assert!((fold_angle(a, b, c, up) + eighth).abs() < 1e-6);
    }
}
