//! Ordered brushes on the base mesh. Read RNA once, compute in metres (f64), then commit
//! coordinates once. No iteration over hash tables or parallel floating-point reductions.
use super::asset::{rna::R, unit_scale_cm};
use crate::CommandContext;
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::BlenderEngine;
use glam::{DMat4, DVec3 as V, Vec3};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{cell::RefCell, cmp::Reverse, collections::BinaryHeap};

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
    edges: Vec<i32>,
    starts: Vec<i32>,
    corners: Vec<i32>,
    neighbours: Rows,
    faces: Rows,
}

impl Topology {
    // Only topology is reusable. Compare every index, even for a same-size replacement
    // or after script rollback. Never keep RNA handles or Blender-owned storage.
    fn load(&mut self, mesh: R, n: usize) -> Result<(), String> {
        let edges = mesh.ptr("edges")?.ints("vertices", 2)?;
        let mut starts = mesh.ptr("polygons")?.ints("loop_start", 1)?;
        let corners = mesh.ptr("loops")?.ints("vertex_index", 1)?;
        starts.push(corners.len() as i32);
        if self.neighbours.offsets.len() == n + 1
            && self.edges == edges
            && self.starts == starts
            && self.corners == corners
        {
            return Ok(());
        }
        if starts[0] != 0 || starts.windows(2).any(|s| s[0] > s[1]) {
            return Err("Invalid mesh face offsets".into());
        }
        let mut neighbours = Rows::new(
            n,
            edges.as_chunks::<2>().0.iter().flat_map(|e| {
                let (a, b) = (e[0] as usize, e[1] as usize);
                [(a, b), (b, a)]
            }),
        )?;
        // The edge builder may enumerate edges differently on another host.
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
        *self = Self {
            edges,
            starts,
            corners,
            neighbours,
            faces,
        };
        Ok(())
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

thread_local! {
    static LAST: RefCell<Topology> = RefCell::new(Topology::default());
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

    fn nearest(&self, p: &[V], q: V, r: f64, sign: V) -> Option<usize> {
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
                    if d < best || (d == best && (v * sign).to_array() < tie) {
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

    // Dijkstra from arc-length samples, not an accumulation of overlapping dabs.
    // Positive IEEE distances sort as unsigned bits; the vertex id breaks heap ties.
    fn footprint(&self, mesh: &Surface, dist: &mut [f64]) -> Result<Vec<(usize, f64)>, String> {
        let r = self.stroke.radius;
        let mut ids = Vec::new();
        let p = &mesh.p;
        if self.stroke.topology_aware.unwrap_or(true) {
            let mut seeds = Vec::new();
            let mut seed = |q: V| {
                if let Some(i) = mesh.index.nearest(p, q, r, self.sign) {
                    seeds.push(i);
                }
            };
            seed(self.path[0]);
            let mut budget = 16384;
            for pair in self.path.windows(2) {
                let steps = (pair[0].distance(pair[1]) * 4. / r).ceil() as usize;
                if steps > budget {
                    return Err("Curve exceeds 16384 samples; shorten it or increase radius".into());
                }
                budget -= steps;
                for k in 1..=steps {
                    seed(pair[0].lerp(pair[1], k as f64 / steps as f64));
                }
            }
            let Some(&start) = seeds.first() else {
                return Ok(Vec::new());
            };
            seeds.sort_unstable();
            seeds.dedup();
            // A later sample can snap across a gap if the opposite lip is more
            // densely tessellated. Activate it only once the brush can reach it
            // on this sheet. Shorter labels propagate again, including backwards.
            let mut heap = BinaryHeap::new();
            dist[start] = p[start].distance(self.spine(p[start]));
            if dist[start] >= r {
                dist[start] = f64::INFINITY;
                return Ok(Vec::new());
            }
            ids.push(start);
            heap.push(Reverse((dist[start].to_bits(), start)));
            while let Some(Reverse((bits, i))) = heap.pop() {
                let d = f64::from_bits(bits);
                if d != dist[i] {
                    continue;
                }
                for &j in mesh.topo.neighbours.row(i) {
                    let mut next = d + p[i].distance(p[j]);
                    if seeds.len() > 1 && dist[j].is_infinite() && seeds.binary_search(&j).is_ok() {
                        next = p[j].distance(self.spine(p[j]));
                    }
                    if next < r && next < dist[j] {
                        if dist[j].is_infinite() {
                            ids.push(j);
                        }
                        dist[j] = next;
                        heap.push(Reverse((next.to_bits(), j)));
                    }
                }
            }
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
}

struct Edit {
    i: usize,
    w: f64,
    displacement: V,
}

impl Surface<'_> {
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
                .map(|&(i, w)| self.topo.area(&self.p, i) * w)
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
                        let n = self.topo.area(&self.p, i).normalize_or_zero();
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

    // A Taubin pair suppresses shrinkage near its pass band, but on a coarse
    // closed mesh even the lowest frequencies can lie outside it. Account for
    // that residual on the edited patch only. Unchanged faces cancel in the
    // signed volume difference; triangulate each polygon about its centroid
    // so rotating the corner list does not choose a different diagonal.
    fn patch_volume(&self, faces: &[usize], origin: V) -> f64 {
        faces
            .iter()
            .map(|&f| {
                let face = &self.topo.corners
                    [self.topo.starts[f] as usize..self.topo.starts[f + 1] as usize];
                let mut prev = self.p[face[face.len() - 1] as usize] - origin;
                let mut center = V::ZERO;
                let mut area = V::ZERO;
                for &i in face {
                    let next = self.p[i as usize] - origin;
                    center += next;
                    area += prev.cross(next);
                    prev = next;
                }
                center.dot(area) / (6. * face.len() as f64)
            })
            .sum()
    }

    fn taubin(&mut self, edits: &mut [Edit], strength: f64) {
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
        let target = self.patch_volume(&faces, origin);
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
        // Project along area-weighted normals. On triangles the volume
        // gradient is one sixth of the sum of incident oriented area vectors.
        for _ in 0..5 {
            let residual = target - self.patch_volume(&faces, origin);
            if residual.abs() <= target.abs() * 1e-10 {
                break;
            }
            let mut derivative = 0.;
            for e in edits.iter_mut() {
                let area = self.topo.area(&self.p, e.i);
                e.displacement = area.normalize_or_zero() * e.w;
                derivative += e.displacement.dot(area) / 6.;
            }
            if derivative <= 0. {
                break;
            }
            for e in edits.iter() {
                self.p[e.i] += e.displacement * (residual / derivative);
            }
        }
    }

    fn apply(
        &mut self,
        s: &Stroke,
        mask: Option<&[f32]>,
        dist: &mut [f64],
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
                    && let Some(j) = self
                        .index
                        .nearest(&self.p, self.p[i] * brush.sign, 0., V::ONE)
                    && edits.binary_search_by_key(&j, |edit| edit.i).is_ok()
                    && mask.is_none_or(|m| m[i] == m[j])
                {
                    pairs.push((i, j));
                }
            }
        }
        if s.op == Op::Smooth && s.preserve_volume {
            self.taubin(&mut edits, s.strength.unwrap());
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

fn sculpt(engine: &BlenderEngine, params: &Value, topo: &mut Topology) -> Result<Value, String> {
    let name = params["object"].as_str().ok_or("Expected object")?;
    let strokes: Vec<Stroke> =
        serde_json::from_value(params["strokes"].clone()).map_err(|e| e.to_string())?;
    for (i, s) in strokes.iter().enumerate() {
        s.check().map_err(|e| format!("strokes[{i}]: {e}"))?;
    }
    let ob = R::data()?
        .ptr("objects")?
        .named(name)?
        .ok_or("Mesh object not found")?;
    if ob.string("type")? != "MESH" || ob.string("mode")? != "OBJECT" {
        return Err("Expected a mesh in object mode".into());
    }
    let mesh = ob.ptr("data")?;
    let vertices = mesh.ptr("vertices")?;
    let mut coords = vertices.floats("co", 3)?;
    let n = coords.len() / 3;
    if n == 0 {
        return Err("Mesh has no vertices".into());
    }
    let scale = unit_scale_cm(R::context()?.ptr("scene")?) / 100.;
    let world = if params["space"] == "world" {
        ob.matrix("matrix_world")?.as_dmat4()
    } else {
        DMat4::IDENTITY
    };
    if world.determinant() == 0. || !world.is_finite() {
        return Err("Invalid or singular world transform".into());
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
    let p: Vec<_> = coords
        .as_chunks::<3>()
        .0
        .iter()
        .copied()
        .map(point)
        .collect();
    if p.iter()
        .any(|v| !v.is_finite() || v.abs().max_element() > 1e60)
    {
        return Err("Invalid input coordinates".into());
    }
    topo.load(mesh, n)?;
    let index = Index::new(&p);
    let before = index.boxes[1];
    let mut surface = Surface { p, index, topo };
    let mut dist = vec![f64::INFINITY; n];
    let mut changed = Vec::new();
    for s in &strokes {
        let mask = s
            .mask_group
            .as_ref()
            .map(|group| {
                engine
                    .vertex_group_weights(name, group, n)
                    .map_err(|e| e.message)
            })
            .transpose()?;
        surface.apply(s, mask.as_deref(), &mut dist, &mut changed)?;
    }
    changed.sort_unstable();
    changed.dedup();
    let mut count = 0;
    let mut max2: f64 = 0.;
    let positions = coords.as_chunks_mut::<3>().0;
    for i in changed {
        let old = point(positions[i]);
        // Transform the displacement, not the position: avoid cancellation for translated
        // objects and keep untouched components bit-identical even at non-unit scales.
        let delta = inverse.transform_vector3((surface.p[i] - old) / scale);
        let out = (Vec3::from(positions[i]).as_dvec3() + delta).as_vec3();
        if !out.is_finite() {
            return Err("Result exceeds f32 coordinate range".into());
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
        // MeshVertex.co uses Blender’s per-element setter. The underlying POINT attribute
        // exposes the same span through the raw contiguous foreach_set fast path.
        mesh.ptr("attributes")?
            .named("position")?
            .ok_or("Missing position attribute")?
            .ptr("data")?
            .put("vector", &mut coords)?;
        if params["recalc_normals"] != false {
            mesh.invoke("update")?;
        }
    }
    Ok(
        json!({"object":name,"strokes_applied":strokes.len(),"vertices_affected":count,
        "max_displacement_mm":max2.sqrt()*1000.,
        "bounds_delta":{"min":(after.lo-before.lo).to_array(),"max":(after.hi-before.hi).to_array()}}),
    )
}

pub(super) fn handle(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let out = crate::mirror::with_scope(|| {
        LAST.with_borrow_mut(|topo| sculpt(ctx.engine, params, topo))
            .map_err(|e| {
                CommandError::new(
                    ErrorCode::ValidationError,
                    format!("mesh.sculpt_strokes: {e}"),
                )
            })
    })?;
    crate::eval::mark(ctx.state, crate::eval::Pending::Tagged);
    Ok(out)
}
