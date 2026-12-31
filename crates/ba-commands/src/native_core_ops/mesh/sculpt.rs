//! mesh.sculpt_strokes: ordered pin and polyline brushes on a mesh's base coordinates.
//!
//! The mesh is read once, the strokes are computed in metres (f64), each seeing the edits
//! before it, and the coordinates are written once. Only positions change. No iteration over
//! hash tables or parallel floating-point reductions: a replay gives the same bits.

use crate::native_core_ops::geom::author::{self, MeshGeometry};
use crate::native_core_ops::geom::capture;
use crate::native_core_ops::support::{invalid_state, shim, str_param, validation};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_core::dom::{Handle, NativeEngine};
use ba_core::engine_abi::CommandError;
use glam::{DMat4, DVec3 as V, Vec3};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{cmp::Reverse, collections::BinaryHeap};
#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Op {
    Inflate,
    Deflate,
    Crease,
    Ridge,
    Flatten,
    Pinch,
    Grab,
    Smooth,
    Clay,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Falloff {
    #[default]
    Smooth,
    Sphere,
    Sharp,
    Constant,
}

#[derive(Deserialize)]
struct Stroke {
    op: Op,
    at: Option<[f64; 3]>,
    #[serde(default)]
    curve: Vec<[f64; 3]>,
    radius: f64,
    strength: Option<f64>,
    delta: Option<[f64; 3]>,
    #[serde(default)]
    falloff: Falloff,
    mirror: Option<String>,
    topology_aware: Option<bool>,
    mask_group: Option<String>,
    #[serde(default)]
    preserve_volume: bool,
}

impl Stroke {
    fn check(&self) -> Result<(), String> {
        if !matches!((self.at, self.curve.len()), (Some(_), 0) | (None, 2..)) {
            return Err("Specify exactly one of at or curve".into());
        }
        if self.op == Op::Grab {
            if self.delta.is_none() {
                return Err("grab requires delta".into());
            }
        } else if self.strength.is_none() {
            return Err("strength is required except for grab".into());
        }
        if matches!(self.op, Op::Flatten | Op::Pinch | Op::Smooth)
            && self.strength.is_some_and(|v| v > 1.)
        {
            return Err("flatten, pinch and smooth strength must be in 0..1".into());
        }
        // Keep squared lengths representable, including for remote/off-mesh pins.
        if !(1e-30..=1e30).contains(&self.radius)
            || self.strength.unwrap_or_default() > 1e30
            || self
                .curve
                .iter()
                .chain(&self.at)
                .chain(&self.delta)
                .flatten()
                .any(|v| v.abs() > 1e30)
        {
            return Err("Stroke exceeds numeric range".into());
        }
        Ok(())
    }

    fn weight(&self, d: f64) -> f64 {
        let t = (d / self.radius).min(1.);
        match self.falloff {
            Falloff::Smooth => (1. - t) * (1. - t) * (1. + 2. * t),
            Falloff::Sphere => (1. - t * t).sqrt(),
            Falloff::Sharp => (1. - t) * (1. - t),
            Falloff::Constant => 1.,
        }
    }
}

// One compact incidence table each for edge neighbours and incident polygons.
#[derive(Default)]
struct Rows {
    offsets: Vec<usize>,
    items: Vec<usize>,
}

impl Rows {
    fn new(n: usize, pairs: impl Iterator<Item = (usize, usize)> + Clone) -> Result<Self, String> {
        let mut offsets = vec![0; n + 1];
        for (i, _) in pairs.clone() {
            if i >= n {
                return Err("Invalid mesh vertex index".into());
            }
            offsets[i] += 1;
        }
        let mut total = 0;
        for end in &mut offsets {
            total += *end;
            *end = total;
        }
        let mut items = vec![0; total];
        for (i, j) in pairs {
            offsets[i] -= 1;
            items[offsets[i]] = j;
        }
        Ok(Self { offsets, items })
    }

    fn row(&self, i: usize) -> &[usize] {
        &self.items[self.offsets[i]..self.offsets[i + 1]]
    }
}

#[derive(Default)]
struct Topology {
    starts: Vec<i32>,
    corners: Vec<i32>,
    neighbours: Rows,
    faces: Rows,
}

impl Topology {
    fn new(geometry: &MeshGeometry) -> Result<Self, String> {
        let n = geometry.positions.len();
        let corners = geometry.corner_verts.clone();
        let starts = if geometry.face_offsets.is_empty() {
            vec![0]
        } else {
            geometry.face_offsets.clone()
        };
        if starts[0] != 0
            || starts.windows(2).any(|s| s[0] > s[1])
            || starts[starts.len() - 1] as usize != corners.len()
        {
            return Err("Invalid mesh face offsets".into());
        }
        let mut neighbours = Rows::new(
            n,
            geometry.edges.iter().flat_map(|e| {
                let (a, b) = (e[0] as usize, e[1] as usize);
                [(a, b), (b, a)]
            }),
        )?;
        // Edges may be enumerated differently on another host.
        // Canonicalise the order of the umbrella reduction once per topology.
        for span in neighbours.offsets.windows(2) {
            neighbours.items[span[0]..span[1]].sort_unstable();
        }
        let faces = Rows::new(
            n,
            starts.windows(2).enumerate().flat_map(|(f, s)| {
                corners[s[0] as usize..s[1] as usize]
                    .iter()
                    .map(move |&v| (v as usize, f))
            }),
        )?;
        Ok(Self {
            starts,
            corners,
            neighbours,
            faces,
        })
    }

    // Newell area vectors, with the query vertex as origin for precision. An isolated
    // point or a collapsed fan has no normal; normal-dependent tools leave it alone.
    fn area(&self, p: &[V], i: usize) -> V {
        let mut area = V::ZERO;
        for &f in self.faces.row(i) {
            let face = &self.corners[self.starts[f] as usize..self.starts[f + 1] as usize];
            let mut prev = p[face[face.len() - 1] as usize] - p[i];
            for &v in face {
                let next = p[v as usize] - p[i];
                area += prev.cross(next);
                prev = next;
            }
        }
        area
    }
}

#[derive(Clone, Copy)]
struct Bounds {
    lo: V,
    hi: V,
}

impl Bounds {
    const EMPTY: Self = Self {
        lo: V::INFINITY,
        hi: V::NEG_INFINITY,
    };
    fn join(self, b: Self) -> Self {
        Self {
            lo: self.lo.min(b.lo),
            hi: self.hi.max(b.hi),
        }
    }
    fn include(&mut self, v: V) {
        self.lo = self.lo.min(v);
        self.hi = self.hi.max(v);
    }
    fn distance2(self, q: V) -> f64 {
        q.distance_squared(q.max(self.lo).min(self.hi))
    }
}

// A linear-time BVH over contiguous mesh blocks. Refit only the ancestors of edited
// vertices. Conservative expansion between strokes is enough for radius pruning.
const BLOCK: usize = 32;
struct Index {
    boxes: Vec<Bounds>,
    base: usize,
}
impl Index {
    fn new(p: &[V]) -> Self {
        let base = p.len().div_ceil(BLOCK).next_power_of_two();
        let mut boxes = vec![Bounds::EMPTY; 2 * base];
        for (b, points) in boxes[base..].iter_mut().zip(p.chunks(BLOCK)) {
            for &q in points {
                b.include(q);
            }
        }
        for i in (1..base).rev() {
            boxes[i] = boxes[2 * i].join(boxes[2 * i + 1]);
        }
        Self { boxes, base }
    }

    fn include(&mut self, i: usize, q: V) {
        let mut node = self.base + i / BLOCK;
        while node > 0 {
            let b = &mut self.boxes[node];
            if q.cmpge(b.lo).all() && q.cmple(b.hi).all() {
                break;
            }
            b.include(q);
            node /= 2;
        }
    }

    fn query(&self, node: usize, region: Bounds, visit: &mut impl FnMut(usize)) {
        let b = self.boxes[node];
        if b.hi.cmplt(region.lo).any() || b.lo.cmpgt(region.hi).any() {
            return;
        }
        if node >= self.base {
            visit((node - self.base) * BLOCK);
        } else {
            self.query(node * 2, region, visit);
            self.query(node * 2 + 1, region, visit);
        }
    }

    fn exact(&self, p: &[V], q: V) -> Option<usize> {
        let mut id = None;
        self.query(1, Bounds { lo: q, hi: q }, &mut |start| {
            if id.is_none() {
                id = p[start..p.len().min(start + BLOCK)]
                    .iter()
                    .position(|&v| v == q)
                    .map(|k| start + k);
            }
        });
        id
    }

    fn nearest(
        &self,
        p: &[V],
        q: V,
        r: f64,
        sign: V,
        allowed: impl Fn(usize) -> bool,
    ) -> Option<usize> {
        let mut best = r * r;
        let mut id = None;
        let mut tie = [f64::INFINITY; 3];
        let extent = V::splat(r);
        self.query(
            1,
            Bounds {
                lo: q - extent,
                hi: q + extent,
            },
            &mut |start| {
                if self.boxes[self.base + start / BLOCK].distance2(q) > best {
                    return;
                }
                for (k, &v) in p[start..p.len().min(start + BLOCK)].iter().enumerate() {
                    let d = v.distance_squared(q);
                    // An equidistant candidate can only replace a real in-radius hit.
                    if (d < best || (id.is_some() && d == best && (v * sign).to_array() < tie))
                        && allowed(start + k)
                    {
                        best = d;
                        id = Some(start + k);
                        tie = (v * sign).to_array();
                    }
                }
            },
        );
        id
    }
}

fn closest(a: V, b: V, v: V) -> V {
    let edge = b - a;
    let len = edge.length_squared();
    if len == 0. {
        a
    } else {
        a + edge * ((v - a).dot(edge) / len).clamp(0., 1.)
    }
}

struct Brush<'a> {
    stroke: &'a Stroke,
    path: Vec<V>,
    sign: V,
    mask: Option<&'a [f32]>,
}

impl Brush<'_> {
    fn spine(&self, v: V) -> V {
        let mut best = self.path[0];
        for pair in self.path.windows(2) {
            let q = closest(pair[0], pair[1], v);
            if q.distance_squared(v) < best.distance_squared(v) {
                best = q;
            }
        }
        best
    }

    // The first contact can be anywhere. Subsequent contacts must be near
    // the prior seed along edges, even when the two folds share a component.
    fn footprint(&self, mesh: &Surface, dist: &mut [f64]) -> Result<Vec<(usize, f64)>, String> {
        let r = self.stroke.radius;
        let mut ids = Vec::new();
        let p = &mesh.p;
        if self.stroke.topology_aware.unwrap_or(true) {
            let mut heap = BinaryHeap::new();
            let mut seeds = Vec::<(usize, f64)>::new();
            let mut step_len = 0.;
            let mut seed = |q: V, step: f64| {
                let last = seeds.last().map(|&(i, _)| i);
                if let Some(i) = last {
                    // Several samples can snap to one vertex. Count arc length
                    // since the last advance so diagonal quad steps can pass
                    // through an intermediate corner. Cap it across misses so
                    // a long off-surface stretch never unlocks a distant fold.
                    step_len = (step_len + step).min(r);
                    mesh.walk(
                        [(i, 0.)],
                        (r + step_len).next_up(),
                        dist,
                        &mut ids,
                        &mut heap,
                    );
                }
                let hit = mesh.index.nearest(p, q, r, self.sign, |i| {
                    last.is_none() || dist[i].is_finite()
                });
                for i in ids.drain(..) {
                    dist[i] = f64::INFINITY;
                }
                if let Some(i) = hit
                    && last != Some(i)
                {
                    seeds.push((i, p[i].distance(self.spine(p[i])).min(p[i].distance(q))));
                    step_len = 0.;
                }
            };
            seed(self.path[0], 0.);
            let mut budget = 16384;
            for pair in self.path.windows(2) {
                let length = pair[0].distance(pair[1]);
                let steps = (length * 4. / r).ceil() as usize;
                if steps > budget {
                    return Err("Curve exceeds 16384 samples; shorten it or increase radius".into());
                }
                budget -= steps;
                for k in 1..=steps {
                    seed(
                        pair[0].lerp(pair[1], k as f64 / steps as f64),
                        length / steps as f64,
                    );
                }
            }
            // Apply the brush once, at minimum distance from any accepted seed.
            mesh.walk(seeds, r, dist, &mut ids, &mut heap);
        } else {
            let mut region = Bounds::EMPTY;
            for &q in &self.path {
                region.include(q);
            }
            region.lo -= V::splat(r);
            region.hi += V::splat(r);
            mesh.index.query(1, region, &mut |start| {
                for i in start..p.len().min(start + BLOCK) {
                    let d = p[i].distance(self.spine(p[i]));
                    if d < r {
                        ids.push(i);
                        dist[i] = d;
                    }
                }
            });
        }
        Ok(ids
            .into_iter()
            .filter_map(|i| {
                let d = std::mem::replace(&mut dist[i], f64::INFINITY);
                let w = self.stroke.weight(d) * self.mask.map_or(1., |m| m[i].clamp(0., 1.) as f64);
                (w > 0.).then_some((i, w))
            })
            .collect())
    }
}

struct Surface<'a> {
    p: Vec<V>,
    index: Index,
    topo: &'a Topology,
    orientation: f64,
}

struct Edit {
    i: usize,
    w: f64,
    displacement: V,
}

impl Surface<'_> {
    // Radius-limited Dijkstra. Reuse the same sparse scratch for each seed
    // neighbourhood and the final multi-source brush. Positive IEEE distances
    // sort as unsigned bits; vertex ids break heap ties.
    fn walk(
        &self,
        seeds: impl IntoIterator<Item = (usize, f64)>,
        limit: f64,
        dist: &mut [f64],
        ids: &mut Vec<usize>,
        heap: &mut BinaryHeap<Reverse<(u64, usize)>>,
    ) {
        let mut offer = |i: usize, d: f64, heap: &mut BinaryHeap<_>, dist: &mut [f64]| {
            if d < limit && d < dist[i] {
                if dist[i].is_infinite() {
                    ids.push(i);
                }
                dist[i] = d;
                heap.push(Reverse((d.to_bits(), i)));
            }
        };
        for (i, d) in seeds {
            offer(i, d, heap, dist);
        }
        while let Some(Reverse((bits, i))) = heap.pop() {
            let d = f64::from_bits(bits);
            if d != dist[i] {
                continue;
            }
            for &j in self.topo.neighbours.row(i) {
                offer(j, d + self.p[i].distance(self.p[j]), heap, dist);
            }
        }
    }

    // A reflection reverses polygon winding, not the object's exterior.
    fn area(&self, i: usize) -> V {
        self.topo.area(&self.p, i) * self.orientation
    }

    fn relax(&self, i: usize) -> V {
        let row = self.topo.neighbours.row(i);
        row.iter().map(|&j| self.p[j] - self.p[i]).sum::<V>() / row.len().max(1) as f64
    }

    fn edits(&self, brush: &Brush, dist: &mut [f64]) -> Result<Vec<Edit>, String> {
        let s = brush.stroke;
        let hits = brush.footprint(self, dist)?;
        let strength = s.strength.unwrap_or_default();
        let plane = if matches!(s.op, Op::Flatten | Op::Clay) {
            hits.iter()
                .map(|&(i, w)| self.area(i) * w)
                .sum::<V>()
                .normalize_or_zero()
        } else {
            V::ZERO
        };
        Ok(hits
            .into_iter()
            .map(|(i, w)| {
                let v = self.p[i];
                let displacement = match s.op {
                    Op::Grab => V::from(s.delta.unwrap()) * brush.sign,
                    Op::Smooth => {
                        self.relax(i) * strength * if s.preserve_volume { 0.5 } else { 1. }
                    }
                    Op::Flatten | Op::Clay => {
                        let height = (brush.spine(v) - v).dot(plane);
                        if s.op == Op::Flatten {
                            plane * (height * strength)
                        } else {
                            plane * (height + strength).max(0.)
                        }
                    }
                    op => {
                        let n = self.area(i).normalize_or_zero();
                        let tangent = || {
                            let toward = brush.spine(v) - v;
                            toward - n * toward.dot(n)
                        };
                        match op {
                            Op::Inflate => n * strength,
                            Op::Deflate => -n * strength,
                            Op::Pinch => tangent() * strength,
                            Op::Ridge | Op::Crease => {
                                let signed = if op == Op::Ridge { strength } else { -strength };
                                n * signed + tangent() * (0.5 * strength / s.radius).min(0.5)
                            }
                            _ => unreachable!(),
                        }
                    }
                };
                Edit {
                    i,
                    w,
                    displacement: displacement * w,
                }
            })
            .collect())
    }

    // Volume and its derivative must use exactly the same triangles. For
    // V6 = a · (b × c), the three derivatives are the cyclic cross products.
    // Use a fixed nearby origin: unchanged faces cancel in the volume difference.
    fn volume6(&self, faces: &[usize], origin: V, mut gradient: Option<&mut [V]>) -> f64 {
        let mut volume = 0.;
        for &f in faces {
            let face =
                &self.topo.corners[self.topo.starts[f] as usize..self.topo.starts[f + 1] as usize];
            if face.len() < 3 {
                continue;
            }
            let i = face[0] as usize;
            let a = self.p[i] - origin;
            for edge in face[1..].windows(2) {
                let (j, k) = (edge[0] as usize, edge[1] as usize);
                let b = self.p[j] - origin;
                let c = self.p[k] - origin;
                let bc = b.cross(c);
                volume += a.dot(bc);
                if let Some(g) = gradient.as_deref_mut() {
                    g[i] += bc;
                    g[j] += c.cross(a);
                    g[k] += a.cross(b);
                }
            }
        }
        volume
    }

    fn taubin(&mut self, edits: &mut [Edit], strength: f64, gradient: &mut Vec<V>) {
        if edits.is_empty() {
            return;
        }
        let origin = self.p[edits[0].i];
        let mut faces = Vec::new();
        // An open boundary does not enclose a volume. Only correct an interior
        // patch; never displace a locked or out-of-radius vertex to compensate.
        if edits
            .iter()
            .all(|e| self.topo.faces.row(e.i).len() == self.topo.neighbours.row(e.i).len())
        {
            for e in edits.iter() {
                faces.extend_from_slice(self.topo.faces.row(e.i));
            }
            faces.sort_unstable();
            faces.dedup();
        }
        let target = self.volume6(&faces, origin, None);
        let max_step = edits
            .iter()
            .map(|e| e.displacement.length())
            .fold(0., f64::max);
        // Umbrella λ/μ, with a Jacobi barrier between and within the two passes.
        for e in edits.iter() {
            self.p[e.i] += e.displacement;
        }
        for e in edits.iter_mut() {
            e.displacement = self.relax(e.i) * (-0.53 * strength * e.w);
        }
        for e in edits.iter() {
            self.p[e.i] += e.displacement;
        }
        if faces.is_empty() {
            return;
        }
        // Project the residual onto the masked gradient. Bound each correction
        // by the brush's own motion and backtrack on overshoot: a nearly collapsed
        // fan must not turn a tiny derivative into an unbounded displacement.
        // One scratch for the whole call, made by the first stroke that needs it: a local
        // stroke must not cost a pass over the mesh. Only this stroke's entries are read,
        // and each is cleared before the gradient is summed into it.
        if gradient.len() != self.p.len() {
            gradient.resize(self.p.len(), V::ZERO);
        }
        for _ in 0..8 {
            for e in edits.iter() {
                gradient[e.i] = V::ZERO;
            }
            let residual = target - self.volume6(&faces, origin, Some(gradient.as_mut_slice()));
            if residual.abs() <= target.abs() * 1e-10 {
                break;
            }
            let mut derivative = 0.;
            for e in edits.iter_mut() {
                let g = gradient[e.i];
                e.displacement = g.normalize_or_zero() * e.w;
                derivative += e.displacement.dot(g);
            }
            if derivative <= 0. {
                break;
            }
            let mut step = (residual / derivative).clamp(-max_step, max_step);
            let mut improved = false;
            for _ in 0..8 {
                for e in edits.iter() {
                    self.p[e.i] += e.displacement * step;
                }
                if (target - self.volume6(&faces, origin, None)).abs() < residual.abs() {
                    improved = true;
                    break;
                }
                for e in edits.iter() {
                    self.p[e.i] -= e.displacement * step;
                }
                step *= 0.5;
            }
            if !improved {
                break;
            }
        }
    }

    fn apply(
        &mut self,
        s: &Stroke,
        mask: Option<&[f32]>,
        dist: &mut [f64],
        gradient: &mut Vec<V>,
        changed: &mut Vec<usize>,
    ) -> Result<(), String> {
        let path = s.at.iter().chain(&s.curve).copied().map(V::from).collect();
        let mut brush = Brush {
            stroke: s,
            path,
            sign: V::ONE,
            mask,
        };
        let mut edits = self.edits(&brush, dist)?;
        let mut pairs = Vec::new();
        if let Some(axis) = match s.mirror.as_deref() {
            Some("x") => Some(0),
            Some("y") => Some(1),
            Some("z") => Some(2),
            _ => None,
        } {
            brush.sign[axis] = -1.;
            for q in &mut brush.path {
                q[axis] = -q[axis];
            }
            // Both copies read the same pre-stroke surface. Apply the stronger influence
            // once; equal weights average (including cancellation on the mirror plane).
            edits.extend(self.edits(&brush, dist)?);
            edits.sort_unstable_by_key(|e| e.i);
            edits.dedup_by(|b, a| {
                if a.i != b.i {
                    return false;
                }
                if (a.w - b.w).abs() <= 32. * f64::EPSILON {
                    a.displacement = (a.displacement + b.displacement) * 0.5;
                } else if b.w > a.w {
                    std::mem::swap(a, b);
                }
                true
            });
            // Even reflected fans can sum in different orders. Pin the seam and
            // pair exact counterparts on the *input* surface before moving either.
            // Do not create support or override an asymmetric group mask.
            for e in &edits {
                let i = e.i;
                if self.p[i][axis] == 0. {
                    pairs.push((i, i));
                } else if self.p[i][axis] > 0.
                    && let Some(j) = self.index.exact(&self.p, self.p[i] * brush.sign)
                    && edits.binary_search_by_key(&j, |edit| edit.i).is_ok()
                    && mask.is_none_or(|m| m[i] == m[j])
                {
                    pairs.push((i, j));
                }
            }
        }
        if s.op == Op::Smooth && s.preserve_volume {
            self.taubin(&mut edits, s.strength.unwrap(), gradient);
        } else {
            for e in &edits {
                self.p[e.i] += e.displacement;
            }
        }
        for (i, j) in pairs {
            let mean = (self.p[i] + self.p[j] * brush.sign) * 0.5;
            self.p[i] = mean;
            self.p[j] = mean * brush.sign;
        }
        for e in edits {
            let v = self.p[e.i];
            if !v.is_finite() || v.abs().max_element() > 1e60 {
                return Err("Non-finite or oversized sculpt result".into());
            }
            self.index.include(e.i, v);
            changed.push(e.i);
        }
        Ok(())
    }
}

fn invalid(message: impl std::fmt::Display) -> CommandError {
    validation(format!("mesh.sculpt_strokes: {message}"))
}

/// The object and its mesh when the base coordinates may be written: a local mesh without
/// shape keys.
fn editable_mesh(engine: &NativeEngine, name: &str) -> Result<(Handle, Handle), CommandError> {
    let object = author::object_handle(engine, name)?;
    let Ok(mesh) = author::mesh_handle(engine, name) else {
        return Err(invalid_state("Expected a mesh in object mode")
            .with_hint("Use a local mesh in the current view layer."));
    };
    if engine.value(mesh).map_err(shim)?.ptr("key") != 0 {
        return Err(invalid_state(format!(
            "Mesh '{name}' has shape keys that can overwrite the sculpt."
        ))
        .with_hint("Apply or remove shape keys on a local copy before sculpting."));
    }
    for id in [object, mesh] {
        let value = engine.value(id).map_err(shim)?;
        if value.ptr("id.lib") != 0 || value.ptr("id.override_library") != 0 {
            return Err(invalid_state(format!(
                "'{name}' uses linked, overridden or read-only data."
            ))
            .with_hint("Make both the object and its mesh local and editable before sculpting."));
        }
    }
    Ok((object, mesh))
}

/// Metres per scene unit: 1 without a unit system, else the scene's unit scale.
fn unit_scale(engine: &NativeEngine) -> f64 {
    let Some(scene) = engine
        .active_scene()
        .ok()
        .and_then(|scene| engine.value(scene).ok())
    else {
        return 1.0;
    };
    let scale = f64::from(scene.float("unit.scale_length"));
    if scene.int("unit.system") != 0 && scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

fn handle_sculpt_strokes(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let name = str_param(params, "object").ok_or_else(|| invalid("Expected object"))?;
    let (object, _) = editable_mesh(ctx.engine, name)?;
    let strokes: Vec<Stroke> =
        serde_json::from_value(params["strokes"].clone()).map_err(invalid)?;
    for (i, s) in strokes.iter().enumerate() {
        s.check()
            .map_err(|e| invalid(format!("strokes[{i}]: {e}")))?;
    }
    let geometry = author::read_mesh(ctx.engine, name)?;
    let mut positions = geometry.positions.clone();
    let n = positions.len();
    if n == 0 {
        return Err(invalid("Mesh has no vertices"));
    }
    let scale = unit_scale(ctx.engine);
    let world = if params["space"] == "world" {
        let rows = capture::object(ctx.engine, name)?.matrix_world;
        DMat4::from_cols_array_2d(&rows).transpose()
    } else {
        DMat4::IDENTITY
    };
    let determinant = world.determinant();
    if determinant == 0. || !world.is_finite() {
        return Err(invalid("Invalid or singular world transform"));
    }
    let inverse = world.inverse();
    let point = |v: [f32; 3]| {
        let p = Vec3::from(v).as_dvec3();
        if world == DMat4::IDENTITY {
            p * scale
        } else {
            world.transform_point3(p) * scale
        }
    };
    let p: Vec<_> = positions.iter().copied().map(point).collect();
    if p.iter()
        .any(|v| !v.is_finite() || v.abs().max_element() > 1e60)
    {
        return Err(invalid("Invalid input coordinates"));
    }
    let topo = Topology::new(&geometry).map_err(invalid)?;
    let index = Index::new(&p);
    let before = index.boxes[1];
    let mut surface = Surface {
        p,
        index,
        topo: &topo,
        orientation: determinant.signum(),
    };
    let mut dist = vec![f64::INFINITY; n];
    let mut gradient = Vec::new();
    let mut changed = Vec::new();
    for s in &strokes {
        let mask = s
            .mask_group
            .as_ref()
            .map(|group| {
                ctx.engine
                    .vertex_group_weights(object, group, n)
                    .map_err(|e| invalid(e.message))
            })
            .transpose()?;
        surface
            .apply(s, mask.as_deref(), &mut dist, &mut gradient, &mut changed)
            .map_err(invalid)?;
    }
    changed.sort_unstable();
    changed.dedup();
    let mut count = 0;
    let mut max2: f64 = 0.;
    for i in changed {
        let old = point(positions[i]);
        // Transform the displacement, not the position: avoid cancellation for translated
        // objects and keep untouched components bit-identical even at non-unit scales.
        let delta = inverse.transform_vector3((surface.p[i] - old) / scale);
        let out = (Vec3::from(positions[i]).as_dvec3() + delta).as_vec3();
        if !out.is_finite() {
            return Err(invalid("Result exceeds f32 coordinate range"));
        }
        if positions[i] != out.to_array() {
            positions[i] = out.to_array();
            count += 1;
        }
        surface.p[i] = point(positions[i]);
        max2 = max2.max(surface.p[i].distance_squared(old));
    }
    let mut after = Bounds::EMPTY;
    for &v in &surface.p {
        after.include(v);
    }
    if count != 0 {
        // Normals and bounds are derived when the scene is next evaluated, which every write
        // triggers: `recalc_normals` has nothing left to defer.
        ctx.engine
            .foreach_set_floats(object, "vertices", "co", positions.as_flattened())
            .map_err(shim)?;
    }
    Ok(json!({
        "object": name,
        "strokes_applied": strokes.len(),
        "vertices_affected": count,
        "max_displacement_mm": max2.sqrt() * 1000.,
        "bounds_delta": {
            "min": (after.lo - before.lo).to_array(),
            "max": (after.hi - before.hi).to_array(),
        },
    }))
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register("mesh.sculpt_strokes", handle_sculpt_strokes);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::testkit::Harness;
    use ba_core::engine_abi::ErrorCode;

    const CELLS: usize = 20;

    /// A flat grid over [-1, 1]² at z = 0 with 0.1 m cells, facing +Z, with one UV per corner.
    fn grid() -> MeshGeometry {
        // Mirrored coordinates are exact negatives of each other.
        let half = (CELLS / 2) as f32;
        let at = |k: usize| (k as f32 - half) / half;
        let mut positions = Vec::new();
        for j in 0..=CELLS {
            for i in 0..=CELLS {
                positions.push([at(i), at(j), 0.0]);
            }
        }
        let mut faces = Vec::new();
        for j in 0..CELLS {
            for i in 0..CELLS {
                let a = (j * (CELLS + 1) + i) as u32;
                let up = a + CELLS as u32 + 1;
                faces.push(vec![a, a + 1, up + 1, up]);
            }
        }
        let mut geometry = author::from_polygons(&positions, &faces);
        geometry.uvs = geometry
            .corner_verts
            .iter()
            .map(|&v| {
                let p = positions[v as usize];
                [(p[0] + 1.0) / 2.0, (p[1] + 1.0) / 2.0]
            })
            .collect();
        geometry
    }

    /// The grid vertex at cell coordinates (`i`, `j`) from the centre.
    fn vertex(i: isize, j: isize) -> usize {
        let half = (CELLS / 2) as isize;
        ((j + half) * (CELLS as isize + 1) + i + half) as usize
    }

    fn plane() -> Harness {
        let mut h = Harness::empty();
        author::create_mesh_object(&mut h.engine, "Plane", &grid(), None).unwrap();
        h
    }

    fn sphere(noise: f32) -> Harness {
        let mut h = Harness::empty();
        let mut geometry = author::uv_sphere(1.0, 32, 16);
        let mut state = 0x2545_f491_u32;
        for p in &mut geometry.positions {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = (state >> 8) as f32 / (1u32 << 24) as f32;
            let k = 1.0 + noise * (2.0 * unit - 1.0);
            *p = p.map(|x| x * k);
        }
        author::create_mesh_object(&mut h.engine, "Ball", &geometry, None).unwrap();
        h
    }

    fn positions(h: &Harness, object: &str) -> Vec<[f32; 3]> {
        author::read_mesh(&h.engine, object).unwrap().positions
    }

    fn bytes(h: &Harness) -> Vec<u8> {
        h.engine.document().as_bytes().to_vec()
    }

    fn sculpt(h: &mut Harness, object: &str, strokes: Value) -> Value {
        h.ok(
            "mesh.sculpt_strokes",
            json!({"object": object, "strokes": strokes}),
        )
    }

    fn falloff(kind: &str, t: f64) -> f64 {
        match kind {
            "smooth" => (1. - t) * (1. - t) * (1. + 2. * t),
            "sphere" => (1. - t * t).sqrt(),
            "sharp" => (1. - t) * (1. - t),
            _ => 1.,
        }
    }

    /// The volume a closed mesh encloses.
    fn volume(h: &Harness, object: &str) -> f64 {
        let mesh = author::read_mesh(&h.engine, object).unwrap();
        let p = |v: u32| Vec3::from(mesh.positions[v as usize]).as_dvec3();
        let mut volume = 0.0;
        for face in author::polygons(&mesh) {
            for pair in face[1..].windows(2) {
                volume += p(face[0]).dot(p(pair[0]).cross(p(pair[1]))) / 6.0;
            }
        }
        volume
    }

    /// How far the vertices' distances from the origin spread around their mean.
    fn roughness(h: &Harness, object: &str) -> f64 {
        let radii: Vec<f64> = positions(h, object)
            .iter()
            .map(|&p| Vec3::from(p).as_dvec3().length())
            .collect();
        let mean = radii.iter().sum::<f64>() / radii.len() as f64;
        (radii.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / radii.len() as f64).sqrt()
    }

    #[test]
    fn a_pin_moves_the_vertices_inside_its_radius_by_the_falloff() {
        for kind in ["smooth", "sphere", "sharp", "constant"] {
            let mut h = plane();
            let before = positions(&h, "Plane");
            let radius = 0.55;
            let out = sculpt(
                &mut h,
                "Plane",
                json!([{
                    "op": "inflate", "at": [0, 0, 0], "radius": radius, "strength": 0.1,
                    "falloff": kind, "topology_aware": false
                }]),
            );
            let after = positions(&h, "Plane");
            let mut moved = 0;
            for (i, (a, b)) in before.iter().zip(&after).enumerate() {
                let d = (f64::from(a[0]).powi(2) + f64::from(a[1]).powi(2)).sqrt();
                let lift = if d < radius {
                    0.1 * falloff(kind, d / radius)
                } else {
                    0.0
                };
                // Along the plane's normal only.
                assert_eq!(&a[..2], &b[..2], "{kind} vertex {i}");
                assert!((f64::from(b[2]) - lift).abs() < 1e-7, "{kind} vertex {i}");
                if d >= radius {
                    assert_eq!(a, b, "{kind} vertex {i}");
                } else {
                    moved += 1;
                }
            }
            // 97 grid points lie within 0.55 m of the centre.
            assert_eq!(moved, 97);
            assert_eq!(out["object"], "Plane");
            assert_eq!(out["strokes_applied"], 1);
            assert_eq!(out["vertices_affected"], 97, "{kind}");
            assert!((out["max_displacement_mm"].as_f64().unwrap() - 100.0).abs() < 1e-4);
            assert_eq!(out["bounds_delta"]["min"], json!([0.0, 0.0, 0.0]));
            let top = out["bounds_delta"]["max"][2].as_f64().unwrap();
            assert!((top - 0.1).abs() < 1e-7);
            assert_eq!(after[vertex(0, 0)][2], 0.1);
        }
    }

    #[test]
    fn topology_aware_distance_follows_the_edges() {
        let stroke = |aware: bool| {
            let mut h = plane();
            let mut stroke = json!({
                "op": "inflate", "at": [0, 0, 0], "radius": 0.55, "strength": 0.1
            });
            if !aware {
                stroke["topology_aware"] = json!(false);
            }
            sculpt(&mut h, "Plane", json!([stroke]));
            positions(&h, "Plane")
        };
        let (along, straight) = (stroke(true), stroke(false));
        // Along a grid line both distances agree.
        for k in 0..=6 {
            let i = vertex(k, 0);
            assert!((along[i][2] - straight[i][2]).abs() < 1e-6, "{k}");
            assert_eq!(along[i][2] > 0.0, k <= 5);
        }
        // Three cells along each axis: 0.42 m straight, 0.6 m along the edges.
        let diagonal = vertex(3, 3);
        assert!(straight[diagonal][2] > 0.0);
        assert_eq!(along[diagonal][2], 0.0);
        let near = vertex(2, 2);
        let t = 0.4 / 0.55;
        assert!((f64::from(along[near][2]) - 0.1 * falloff("smooth", t)).abs() < 1e-6);
    }

    #[test]
    fn a_polyline_brushes_along_its_segments() {
        let mut h = plane();
        let before = positions(&h, "Plane");
        let out = sculpt(
            &mut h,
            "Plane",
            json!([{
                "op": "grab", "curve": [[-0.5, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0]],
                "radius": 0.25, "delta": [0, 0, 0.05],
                "falloff": "constant", "topology_aware": false
            }]),
        );
        let after = positions(&h, "Plane");
        let to_segment = |p: [f32; 3], a: [f64; 2], b: [f64; 2]| {
            let (x, y) = (f64::from(p[0]), f64::from(p[1]));
            let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
            let t = (((x - a[0]) * ex + (y - a[1]) * ey) / (ex * ex + ey * ey)).clamp(0.0, 1.0);
            ((x - a[0] - ex * t).powi(2) + (y - a[1] - ey * t).powi(2)).sqrt()
        };
        let mut moved = 0;
        for (a, b) in before.iter().zip(&after) {
            let d =
                to_segment(*a, [-0.5, 0.0], [0.5, 0.0]).min(to_segment(*a, [0.5, 0.0], [0.5, 0.5]));
            if d < 0.25 {
                assert_eq!(*b, [a[0], a[1], 0.05]);
                moved += 1;
            } else {
                assert_eq!(a, b);
            }
        }
        assert!(moved > 60, "{moved}");
        assert_eq!(out["vertices_affected"], moved);
        assert!((out["max_displacement_mm"].as_f64().unwrap() - 50.0).abs() < 1e-4);

        // Following the surface, the stroke still covers its own spine and nothing far off.
        let mut h = plane();
        sculpt(
            &mut h,
            "Plane",
            json!([{
                "op": "grab", "curve": [[-0.5, 0, 0], [0.5, 0, 0]],
                "radius": 0.25, "delta": [0, 0, 0.05], "falloff": "constant"
            }]),
        );
        let after = positions(&h, "Plane");
        for k in -5..=5 {
            assert_eq!(after[vertex(k, 0)][2], 0.05, "{k}");
            assert_eq!(after[vertex(k, 2)][2], 0.05, "{k}");
            assert_eq!(after[vertex(k, 3)][2], 0.0, "{k}");
        }
        assert_eq!(after[vertex(9, 0)][2], 0.0);
    }

    #[test]
    fn taubin_smoothing_removes_noise_and_keeps_the_volume() {
        let strokes = |preserve: bool| {
            Value::Array(vec![
                json!({
                    "op": "smooth", "at": [0, 0, 0], "radius": 3, "strength": 1,
                    "falloff": "constant", "topology_aware": false,
                    "preserve_volume": preserve
                });
                6
            ])
        };
        let mut h = sphere(0.03);
        let (rough, full) = (roughness(&h, "Ball"), volume(&h, "Ball"));
        let out = sculpt(&mut h, "Ball", strokes(true));
        assert_eq!(out["strokes_applied"], 6);
        assert_eq!(out["vertices_affected"], 32 * 15 + 2);
        let (smoothed, kept) = (roughness(&h, "Ball"), volume(&h, "Ball"));
        assert!(smoothed < 0.5 * rough, "{rough} -> {smoothed}");
        assert!((kept - full).abs() < 1e-5 * full, "{full} -> {kept}");

        // The plain umbrella pass smooths as well but shrinks the ball.
        let mut plain = sphere(0.03);
        sculpt(&mut plain, "Ball", strokes(false));
        let shrunk = volume(&plain, "Ball");
        assert!(full - shrunk > 0.1 * full, "{full} -> {shrunk}");
    }

    fn recipe() -> Value {
        json!([
            {"op": "inflate", "at": [0.3, 0.2, 0.9], "radius": 0.4, "strength": 0.05, "mirror": "x"},
            {"op": "crease", "curve": [[-0.4, -0.6, 0.7], [0, -0.7, 0.7], [0.4, -0.6, 0.7]], "radius": 0.15, "strength": 0.02},
            {"op": "ridge", "curve": [[0, 0.9, -0.3], [0, 0.9, 0.3]], "radius": 0.2, "strength": 0.03, "falloff": "sharp"},
            {"op": "grab", "at": [1, 0, 0], "radius": 0.5, "delta": [0.1, 0, 0.05], "mirror": "y"},
            {"op": "pinch", "at": [0, 0, -1], "radius": 0.5, "strength": 0.5, "falloff": "sphere"},
            {"op": "flatten", "at": [-0.9, 0, 0.3], "radius": 0.3, "strength": 0.8},
            {"op": "clay", "at": [0.6, 0.6, 0.5], "radius": 0.3, "strength": 0.02, "topology_aware": false},
            {"op": "deflate", "at": [0, -1, 0], "radius": 0.3, "strength": 0.02, "falloff": "constant"},
            {"op": "smooth", "at": [0, 0, 1], "radius": 0.8, "strength": 0.7, "preserve_volume": true},
            {"op": "smooth", "curve": [[0.7, 0, 0.7], [0.7, 0.3, 0.6]], "radius": 0.3, "strength": 0.4}
        ])
    }

    #[test]
    fn a_replay_is_bit_identical() {
        let run = || {
            let mut h = sphere(0.01);
            let out = sculpt(&mut h, "Ball", recipe());
            let bits: Vec<[u32; 3]> = positions(&h, "Ball")
                .iter()
                .map(|p| p.map(f32::to_bits))
                .collect();
            (out, bits, bytes(&h))
        };
        let (first, bits, document) = run();
        let (second, replayed, replayed_document) = run();
        assert_eq!(first["strokes_applied"], 10);
        assert!(first["vertices_affected"].as_u64().unwrap() > 100);
        assert_eq!(first, second);
        assert_eq!(bits, replayed);
        assert_eq!(document, replayed_document);
        assert!(
            bits.iter()
                .flatten()
                .all(|&x| f32::from_bits(x).is_finite())
        );
    }

    #[test]
    fn only_positions_change() {
        let mut h = plane();
        let before = author::read_mesh(&h.engine, "Plane").unwrap();
        assert_eq!(before.uvs.len(), 4 * CELLS * CELLS);
        let out = sculpt(
            &mut h,
            "Plane",
            json!([
                {"op": "inflate", "at": [0.2, 0.1, 0], "radius": 0.4, "strength": 0.1},
                {"op": "smooth", "at": [0, 0, 0], "radius": 0.6, "strength": 0.5}
            ]),
        );
        assert!(out["vertices_affected"].as_u64().unwrap() > 0);
        let after = author::read_mesh(&h.engine, "Plane").unwrap();
        assert_ne!(after.positions, before.positions);
        assert_eq!(after.edges, before.edges);
        assert_eq!(after.face_offsets, before.face_offsets);
        assert_eq!(after.corner_verts, before.corner_verts);
        assert_eq!(after.uvs, before.uvs);
        assert_eq!(after.sharp_face, before.sharp_face);
        assert_eq!(after.material_indices, before.material_indices);
        // The evaluated surface shows the bump.
        let (_, max) = capture::surface(&h.engine, "Plane")
            .unwrap()
            .aabb()
            .unwrap();
        assert!(max[2] > 0.05);
    }

    #[test]
    fn each_brush_moves_the_surface_its_own_way() {
        let one = |stroke: Value| {
            let mut h = plane();
            let mut stroke = stroke;
            stroke["topology_aware"] = json!(false);
            sculpt(&mut h, "Plane", json!([stroke]));
            positions(&h, "Plane")
        };
        let flat = positions(&plane(), "Plane");
        let probe = vertex(2, 0);
        let w = falloff("smooth", 0.2 / 0.5);

        let up = one(json!({"op": "inflate", "at": [0, 0, 0], "radius": 0.5, "strength": 0.04}));
        let down = one(json!({"op": "deflate", "at": [0, 0, 0], "radius": 0.5, "strength": 0.04}));
        assert!((f64::from(up[probe][2]) - 0.04 * w).abs() < 1e-7);
        assert_eq!(down[probe][2], -up[probe][2]);

        // Towards the pin, within the surface.
        let pinch = one(json!({"op": "pinch", "at": [0, 0, 0], "radius": 0.5, "strength": 0.5}));
        assert_eq!(pinch[probe][2], 0.0);
        assert_eq!(pinch[probe][1], flat[probe][1]);
        assert!((f64::from(pinch[probe][0]) - 0.2 * (1.0 - 0.5 * w)).abs() < 1e-6);

        // Ridge and crease add half of strength / radius as pinch.
        for (op, sign) in [("ridge", 1.0), ("crease", -1.0)] {
            let moved = one(json!({"op": op, "at": [0, 0, 0], "radius": 0.5, "strength": 0.1}));
            assert!(
                (f64::from(moved[probe][2]) - sign * 0.1 * w).abs() < 1e-7,
                "{op}"
            );
            assert!(
                (f64::from(moved[probe][0]) - 0.2 * (1.0 - 0.1 * w)).abs() < 1e-6,
                "{op}"
            );
        }

        let grab =
            one(json!({"op": "grab", "at": [0, 0, 0], "radius": 0.5, "delta": [0.1, -0.2, 0.3]}));
        for (axis, delta) in [0.1, -0.2, 0.3].into_iter().enumerate() {
            let moved = f64::from(grab[probe][axis]) - f64::from(flat[probe][axis]);
            assert!((moved - delta * w).abs() < 1e-6);
        }

        // A flat surface is already flat; clay builds it up by its strength.
        let flatten = one(json!({"op": "flatten", "at": [0, 0, 0], "radius": 0.5, "strength": 1}));
        assert!(flatten == flat);
        let clay = one(json!({"op": "clay", "at": [0, 0, 0], "radius": 0.5, "strength": 0.02}));
        assert!((f64::from(clay[probe][2]) - 0.02 * w).abs() < 1e-7);
        let smooth = one(json!({"op": "smooth", "at": [0, 0, 0], "radius": 0.5, "strength": 1}));
        // Smoothing a flat, even grid only moves vertices by the rounding of its spacing.
        for (a, b) in smooth.iter().zip(&flat) {
            assert_eq!(a[2], 0.0);
            assert!((a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6);
        }

        // Flatten pulls a cap of the ball onto the plane through the pin.
        let mut h = sphere(0.0);
        let before = positions(&h, "Ball");
        sculpt(
            &mut h,
            "Ball",
            json!([{
                "op": "flatten", "at": [0, 0, 1], "radius": 0.5, "strength": 1,
                "falloff": "constant", "topology_aware": false
            }]),
        );
        let after = positions(&h, "Ball");
        let mut flattened = 0;
        for (a, b) in before.iter().zip(&after) {
            if Vec3::from(*a).distance(Vec3::Z) < 0.5 {
                assert!((b[2] - 1.0).abs() < 1e-5, "{b:?}");
                flattened += 1;
            } else {
                assert_eq!(a, b);
            }
        }
        assert_eq!(flattened, 32 * 2 + 1);
    }

    #[test]
    fn mirror_reflects_the_stroke() {
        let mut h = plane();
        sculpt(
            &mut h,
            "Plane",
            json!([
                {"op": "inflate", "at": [0.4, 0.2, 0], "radius": 0.3, "strength": 0.05, "mirror": "x"},
                {"op": "grab", "at": [0.5, -0.3, 0], "radius": 0.25, "delta": [0.02, 0.01, 0], "mirror": "x"}
            ]),
        );
        let after = positions(&h, "Plane");
        let mut lifted = 0;
        for j in -10..=10 {
            for i in 0..=10 {
                let (right, left) = (after[vertex(i, j)], after[vertex(-i, j)]);
                assert_eq!([-right[0], right[1], right[2]], left, "({i}, {j})");
                lifted += usize::from(right[2] > 0.0);
            }
        }
        assert!(lifted > 10, "{lifted}");
        // Without the mirror only one side moves.
        let mut h = plane();
        sculpt(
            &mut h,
            "Plane",
            json!([{"op": "inflate", "at": [0.4, 0.2, 0], "radius": 0.3, "strength": 0.05}]),
        );
        let after = positions(&h, "Plane");
        assert!(after[vertex(4, 2)][2] > 0.04);
        assert_eq!(after[vertex(-4, 2)][2], 0.0);
    }

    #[test]
    fn a_mask_group_scales_and_locks() {
        let mut h = plane();
        let object = author::object_handle(&h.engine, "Plane").unwrap();
        let weights: Vec<f32> = positions(&h, "Plane")
            .iter()
            .map(|p| {
                if p[0] > 0.05 {
                    1.0
                } else if p[0] > -0.05 {
                    0.5
                } else {
                    0.0
                }
            })
            .collect();
        h.engine
            .vertex_group_assign(object, "Mask", &[], &weights, 0)
            .unwrap();
        let stroke = json!({
            "op": "inflate", "at": [0, 0, 0], "radius": 0.55, "strength": 0.1,
            "falloff": "constant", "topology_aware": false, "mask_group": "Mask"
        });
        let out = sculpt(&mut h, "Plane", json!([stroke]));
        let after = positions(&h, "Plane");
        assert_eq!(after[vertex(2, 1)][2], 0.1);
        assert_eq!(after[vertex(0, 1)][2], 0.05);
        assert_eq!(after[vertex(-2, 1)][2], 0.0);
        assert!(out["vertices_affected"].as_u64().unwrap() < 97);

        // An unknown group is an error, and nothing of the call is written.
        let before = bytes(&h);
        let error = h.err(
            "mesh.sculpt_strokes",
            json!({"object": "Plane", "strokes": [
                {"op": "inflate", "at": [0, 0, 0], "radius": 0.5, "strength": 0.1},
                {"op": "inflate", "at": [0, 0, 0], "radius": 0.5, "strength": 0.1, "mask_group": "Nope"}
            ]}),
        );
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(
            error.message.starts_with("mesh.sculpt_strokes: "),
            "{}",
            error.message
        );
        assert_eq!(bytes(&h), before);
    }

    #[test]
    fn world_space_strokes_follow_the_object_transform() {
        let mut h = plane();
        author::set_transform(
            &mut h.engine,
            "Plane",
            Some([5.0, 0.0, 1.0]),
            None,
            Some([2.0, 2.0, 2.0]),
        )
        .unwrap();
        let out = h.ok(
            "mesh.sculpt_strokes",
            json!({"object": "Plane", "space": "world", "recalc_normals": false, "strokes": [{
                "op": "inflate", "at": [5, 0, 1], "radius": 1.1, "strength": 0.2,
                "topology_aware": false
            }]}),
        );
        let after = positions(&h, "Plane");
        // 0.2 m in the world is 0.1 in the object, at twice the distance.
        assert!((after[vertex(0, 0)][2] - 0.1).abs() < 1e-6);
        let w = falloff("smooth", 1.0 / 1.1);
        assert!((f64::from(after[vertex(5, 0)][2]) - 0.1 * w).abs() < 1e-6);
        assert_eq!(after[vertex(6, 0)][2], 0.0);
        assert!((out["max_displacement_mm"].as_f64().unwrap() - 200.0).abs() < 1e-3);
        assert!((out["bounds_delta"]["max"][2].as_f64().unwrap() - 0.2).abs() < 1e-6);
        let (_, max) = capture::surface(&h.engine, "Plane")
            .unwrap()
            .aabb()
            .unwrap();
        assert!((max[2] - 1.2).abs() < 1e-6);

        // In object space the same numbers name another place: nothing is within reach.
        let out = sculpt(
            &mut h,
            "Plane",
            json!([{"op": "inflate", "at": [5, 0, 1], "radius": 1.1, "strength": 0.2}]),
        );
        assert_eq!(out["vertices_affected"], 0);
        assert_eq!(out["max_displacement_mm"], 0.0);
        assert!(positions(&h, "Plane") == after);
    }

    #[test]
    fn invalid_requests_change_nothing() {
        let mut h = Harness::factory();
        author::create_mesh_object(&mut h.engine, "Plane", &grid(), None).unwrap();
        let before = bytes(&h);
        let pin = json!({"op": "inflate", "at": [0, 0, 0], "radius": 0.5, "strength": 0.1});

        let error = h.err(
            "mesh.sculpt_strokes",
            json!({"object": "Nope", "strokes": [pin]}),
        );
        assert_eq!(error.code, ErrorCode::NotFound);
        assert_eq!(error.message, "Object 'Nope' not found");
        let error = h.err(
            "mesh.sculpt_strokes",
            json!({"object": "Camera", "strokes": [pin]}),
        );
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(error.message, "Expected a mesh in object mode");

        for (stroke, says) in [
            (json!({"op": "inflate", "radius": 0.5, "strength": 0.1}), ""),
            (
                json!({"op": "inflate", "at": [0, 0, 0], "curve": [[0, 0, 0], [1, 0, 0]], "radius": 0.5, "strength": 0.1}),
                "",
            ),
            (json!({"op": "grab", "at": [0, 0, 0], "radius": 0.5}), ""),
            (json!({"op": "inflate", "at": [0, 0, 0], "radius": 0.5}), ""),
            (
                json!({"op": "smooth", "at": [0, 0, 0], "radius": 0.5, "strength": 2}),
                "",
            ),
            (
                json!({"op": "inflate", "at": [0, 0, 0], "radius": 0, "strength": 0.1}),
                "",
            ),
            (
                json!({"op": "twist", "at": [0, 0, 0], "radius": 0.5, "strength": 0.1}),
                "",
            ),
            (
                json!({"op": "inflate", "at": [0, 0, 0], "radius": 1e31, "strength": 0.1}),
                "strokes[1]: Stroke exceeds numeric range",
            ),
            (
                json!({"op": "inflate", "at": [0, 0, 2e30], "radius": 0.5, "strength": 0.1}),
                "strokes[1]: Stroke exceeds numeric range",
            ),
            (
                json!({"op": "inflate", "curve": [[0, 0, 0], [100, 0, 0]], "radius": 0.001, "strength": 0.1}),
                "Curve exceeds 16384 samples; shorten it or increase radius",
            ),
        ] {
            let error = h.err(
                "mesh.sculpt_strokes",
                json!({"object": "Plane", "strokes": [pin, stroke]}),
            );
            assert_eq!(error.code, ErrorCode::ValidationError, "{stroke}");
            if !says.is_empty() {
                assert_eq!(error.message, format!("mesh.sculpt_strokes: {says}"));
            }
            assert_eq!(bytes(&h), before, "{stroke}");
        }
    }

    /// `geometry` as the engine stores it: with its edges.
    fn stored(geometry: &MeshGeometry) -> MeshGeometry {
        let mut h = Harness::empty();
        author::create_mesh_object(&mut h.engine, "Stored", geometry, None).unwrap();
        author::read_mesh(&h.engine, "Stored").unwrap()
    }

    /// A surface over `geometry` in object space.
    fn surface_of<'a>(geometry: &MeshGeometry, topo: &'a Topology) -> Surface<'a> {
        let p: Vec<V> = geometry
            .positions
            .iter()
            .map(|&v| Vec3::from(v).as_dvec3())
            .collect();
        Surface {
            index: Index::new(&p),
            p,
            topo,
            orientation: 1.,
        }
    }

    fn stroke(value: Value) -> Stroke {
        let stroke: Stroke = serde_json::from_value(value).unwrap();
        stroke.check().unwrap();
        stroke
    }

    #[test]
    fn the_volume_scratch_is_made_once_and_only_when_a_stroke_needs_it() {
        let geometry = stored(&author::uv_sphere(1.0, 32, 16));
        let topo = Topology::new(&geometry).unwrap();
        let mut ball = surface_of(&geometry, &topo);
        let n = ball.p.len();
        let mut dist = vec![f64::INFINITY; n];
        let mut changed = Vec::new();
        let mut gradient = Vec::new();
        let mut apply = |ball: &mut Surface, gradient: &mut Vec<V>, value: Value| {
            ball.apply(&stroke(value), None, &mut dist, gradient, &mut changed)
                .unwrap();
        };

        // Brushes that keep no volume leave it unmade.
        apply(
            &mut ball,
            &mut gradient,
            json!({"op": "inflate", "at": [0, 0, 1], "radius": 0.4, "strength": 0.05}),
        );
        apply(
            &mut ball,
            &mut gradient,
            json!({"op": "smooth", "at": [0, 0, 1], "radius": 0.4, "strength": 0.5}),
        );
        assert_eq!(gradient.capacity(), 0);

        let taubin = |at: [f64; 3]| json!({"op": "smooth", "at": at, "radius": 0.4, "strength": 0.5, "preserve_volume": true});
        apply(&mut ball, &mut gradient, taubin([0.0, 0.0, 1.0]));
        assert_eq!(gradient.len(), n);
        let made = gradient.as_ptr();
        for at in [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]] {
            apply(&mut ball, &mut gradient, taubin(at));
            assert_eq!(gradient.as_ptr(), made);
            assert_eq!(gradient.len(), n);
        }

        // An open patch encloses no volume to keep.
        let geometry = stored(&grid());
        let topo = Topology::new(&geometry).unwrap();
        let mut sheet = surface_of(&geometry, &topo);
        let rest = sheet.p.clone();
        let mut dist = vec![f64::INFINITY; sheet.p.len()];
        let mut gradient = Vec::new();
        sheet
            .apply(
                &stroke(json!({
                    "op": "smooth", "at": [1, 1, 0], "radius": 0.5, "strength": 0.5,
                    "preserve_volume": true
                })),
                None,
                &mut dist,
                &mut gradient,
                &mut changed,
            )
            .unwrap();
        assert_eq!(gradient.capacity(), 0);
        assert!(sheet.p != rest);
    }

    #[test]
    fn a_shared_volume_scratch_gives_the_same_bits_as_a_fresh_one() {
        let mut geometry = author::uv_sphere(1.0, 24, 12);
        for (i, p) in geometry.positions.iter_mut().enumerate() {
            let k = 1.0 + 0.02 * ((i * 37 % 11) as f32 / 11.0 - 0.5);
            *p = p.map(|x| x * k);
        }
        let geometry = stored(&geometry);
        let topo = Topology::new(&geometry).unwrap();
        // Overlapping strokes: each reads entries the one before wrote.
        let strokes: Vec<Stroke> = [
            ([0.0, 0.0, 1.0], 0.6),
            ([0.3, 0.0, 0.9], 0.5),
            ([0.0, 0.0, 1.0], 0.9),
            ([-0.5, 0.5, 0.7], 0.7),
            ([0.0, 0.0, -1.0], 3.0),
            ([0.3, 0.0, 0.9], 0.2),
        ]
        .into_iter()
        .map(|(at, radius)| {
            stroke(json!({
                "op": "smooth", "at": at, "radius": radius, "strength": 0.8,
                "preserve_volume": true, "mirror": "x"
            }))
        })
        .collect();
        let run = |shared: bool| {
            let mut ball = surface_of(&geometry, &topo);
            let mut dist = vec![f64::INFINITY; ball.p.len()];
            let mut changed = Vec::new();
            let mut gradient = Vec::new();
            for s in &strokes {
                if !shared {
                    gradient = Vec::new();
                }
                ball.apply(s, None, &mut dist, &mut gradient, &mut changed)
                    .unwrap();
            }
            assert!(!changed.is_empty());
            ball.p
                .iter()
                .map(|v| v.to_array().map(f64::to_bits))
                .collect::<Vec<_>>()
        };
        let fresh = run(false);
        assert!(run(true) == fresh);
        let rest: Vec<_> = geometry
            .positions
            .iter()
            .map(|&v| Vec3::from(v).as_dvec3().to_array().map(f64::to_bits))
            .collect();
        assert!(fresh != rest);
    }
    #[test]
    fn a_curve_stays_on_the_fold_it_can_reach() {
        // Two sheets 2 mm apart, joined at x = 50 mm: one component, different folds.
        let mut p = Vec::new();
        let mut edges = Vec::new();
        for z in [0., 0.002] {
            for y in [-0.011, 0., 0.011] {
                for x in -10..=10 {
                    let i = p.len();
                    p.push(V::new(f64::from(x) * 0.005, y, z));
                    if x > -10 {
                        edges.push((i - 1, i));
                    }
                    if y > -0.011 {
                        edges.push((i - 21, i));
                    }
                }
            }
        }
        for i in [20, 41, 62] {
            edges.push((i, i + 63));
        }
        let topo = Topology {
            neighbours: Rows::new(p.len(), edges.iter().flat_map(|&(a, b)| [(a, b), (b, a)]))
                .unwrap(),
            ..Topology::default()
        };
        let mut dist = vec![f64::INFINITY; p.len()];
        let mut mesh = Surface {
            index: Index::new(&p),
            p,
            topo: &topo,
            orientation: 1.,
        };
        let stroke: Stroke = serde_json::from_value(json!({
            "op":"grab","curve":[[-0.02,0,0.002],[-0.015,0,0.0002],[0.015,0,0.0002]],
            "radius":0.02,"delta":[0,0,0.001],"falloff":"constant"
        }))
        .unwrap();
        let mut changed = Vec::new();
        mesh.apply(&stroke, None, &mut dist, &mut Vec::new(), &mut changed)
            .unwrap();
        assert_eq!(changed.iter().filter(|&&i| i < 63).count(), 0);
        assert_eq!(mesh.p[63 + 21 + 13].z, 0.003);
    }
}
