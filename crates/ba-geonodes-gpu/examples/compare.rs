//! Compare two triangle meshes from OBJ files.
//! Usage: compare <a.obj> <b.obj> [--samples N] [--seed N]

use std::collections::HashMap;
use std::env;
use std::fs;
use std::ops::{Add, Mul, Sub};
use std::process::ExitCode;

const DEFAULT_SAMPLES: usize = 50_000;
const DEFAULT_SEED: u64 = 0x5eed;
const LEAF_SIZE: usize = 4;

#[derive(Clone, Copy, Debug)]
struct V3 {
    x: f64,
    y: f64,
    z: f64,
}

impl V3 {
    fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    fn splat(value: f64) -> Self {
        Self::new(value, value, value)
    }

    fn length_sq(self) -> f64 {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    fn axis(self, axis: usize) -> f64 {
        match axis {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }
}

impl Add for V3 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl Sub for V3 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl Mul<f64> for V3 {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

#[derive(Clone, Copy)]
struct Aabb {
    min: V3,
    max: V3,
}

impl Aabb {
    fn empty() -> Self {
        Self {
            min: V3::splat(f64::INFINITY),
            max: V3::splat(f64::NEG_INFINITY),
        }
    }

    fn extend(&mut self, p: V3) {
        self.min.x = self.min.x.min(p.x);
        self.min.y = self.min.y.min(p.y);
        self.min.z = self.min.z.min(p.z);
        self.max.x = self.max.x.max(p.x);
        self.max.y = self.max.y.max(p.y);
        self.max.z = self.max.z.max(p.z);
    }

    fn distance_sq(&self, p: V3) -> f64 {
        let dx = (self.min.x - p.x).max(p.x - self.max.x).max(0.0);
        let dy = (self.min.y - p.y).max(p.y - self.max.y).max(0.0);
        let dz = (self.min.z - p.z).max(p.z - self.max.z).max(0.0);
        dx * dx + dy * dy + dz * dz
    }
}

struct Mesh {
    vertices: Vec<V3>,
    triangles: Vec<[u32; 3]>,
}

fn parse_face_index(token: &str, line: usize, vertex_count: usize) -> Result<u32, String> {
    let raw = token.split('/').next().unwrap_or("");
    let index: i64 = raw
        .parse()
        .map_err(|_| format!("line {line}: invalid face index `{token}`"))?;
    if index == 0 {
        return Err(format!("line {line}: face index 0 is invalid"));
    }
    let resolved = if index > 0 {
        usize::try_from(index - 1).map_err(|_| format!("line {line}: face index overflow"))?
    } else {
        let offset = usize::try_from(index.unsigned_abs())
            .map_err(|_| format!("line {line}: face index overflow"))?;
        if offset > vertex_count {
            return Err(format!(
                "line {line}: relative face index `{token}` is out of range"
            ));
        }
        vertex_count - offset
    };
    u32::try_from(resolved)
        .map_err(|_| format!("line {line}: face index `{token}` exceeds u32 range"))
}

fn parse_obj(src: &str) -> Result<Mesh, String> {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut face = Vec::new();

    for (line_index, raw_line) in src.lines().enumerate() {
        let line_no = line_index + 1;
        let line = if line_index == 0 {
            raw_line.strip_prefix('\u{feff}').unwrap_or(raw_line)
        } else {
            raw_line
        };
        let code = line
            .split_once('#')
            .map_or(line, |(before, _)| before)
            .trim();
        let mut parts = code.split_whitespace();
        let Some(kind) = parts.next() else {
            continue;
        };
        match kind {
            "v" => {
                let mut read = |what: &str| -> Result<f64, String> {
                    let token = parts
                        .next()
                        .ok_or_else(|| format!("line {line_no}: missing vertex {what}"))?;
                    let value: f64 = token
                        .parse()
                        .map_err(|_| format!("line {line_no}: invalid vertex {what} `{token}`"))?;
                    if !value.is_finite() {
                        return Err(format!("line {line_no}: non-finite vertex {what}"));
                    }
                    Ok(value)
                };
                let x = read("x")?;
                let y = read("y")?;
                let z = read("z")?;
                vertices.push(V3::new(x, y, z));
            }
            "f" => {
                face.clear();
                for token in parts {
                    face.push(parse_face_index(token, line_no, vertices.len())?);
                }
                if face.len() < 3 {
                    return Err(format!(
                        "line {line_no}: face needs at least three vertices"
                    ));
                }
                let first = face[0];
                for pair in face[1..].windows(2) {
                    triangles.push([first, pair[0], pair[1]]);
                }
            }
            _ => {}
        }
    }

    for triangle in &triangles {
        for &index in triangle {
            if index as usize >= vertices.len() {
                return Err(format!(
                    "face references vertex {} but the file has only {} vertices",
                    index + 1,
                    vertices.len()
                ));
            }
        }
    }
    Ok(Mesh {
        vertices,
        triangles,
    })
}

#[derive(Clone, Copy, Debug)]
struct Watertight {
    watertight: bool,
    boundary_edges: usize,
    non_manifold_edges: usize,
    inconsistent_edges: usize,
}

impl Watertight {
    fn compute(mesh: &Mesh) -> Self {
        let mut edges: HashMap<(u32, u32), (u32, i32)> = HashMap::new();
        let mut degenerate = false;
        for triangle in &mesh.triangles {
            let [a, b, c] = *triangle;
            if a == b || b == c || c == a {
                degenerate = true;
            }
            for (from, to) in [(a, b), (b, c), (c, a)] {
                if from == to {
                    continue;
                }
                let (key, direction) = if from < to {
                    ((from, to), 1)
                } else {
                    ((to, from), -1)
                };
                let entry = edges.entry(key).or_insert((0, 0));
                entry.0 += 1;
                entry.1 += direction;
            }
        }
        let mut boundary_edges = 0;
        let mut non_manifold_edges = 0;
        let mut inconsistent_edges = 0;
        for &(count, orientation) in edges.values() {
            match count {
                1 => boundary_edges += 1,
                2 => {
                    if orientation != 0 {
                        inconsistent_edges += 1;
                    }
                }
                _ => non_manifold_edges += 1,
            }
        }
        let watertight = !mesh.triangles.is_empty()
            && !degenerate
            && boundary_edges == 0
            && non_manifold_edges == 0
            && inconsistent_edges == 0;
        Self {
            watertight,
            boundary_edges,
            non_manifold_edges,
            inconsistent_edges,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct MeshStats {
    vertices: usize,
    triangles: usize,
    bounds: Option<(V3, V3)>,
    watertight: Watertight,
}

impl MeshStats {
    fn compute(mesh: &Mesh) -> Self {
        let mut bounds = Aabb::empty();
        for &vertex in &mesh.vertices {
            bounds.extend(vertex);
        }
        Self {
            vertices: mesh.vertices.len(),
            triangles: mesh.triangles.len(),
            bounds: (!mesh.vertices.is_empty()).then_some((bounds.min, bounds.max)),
            watertight: Watertight::compute(mesh),
        }
    }
}

fn closest_on_segment(p: V3, a: V3, b: V3) -> V3 {
    let ab = b - a;
    let length_sq = ab.length_sq();
    if length_sq <= 0.0 {
        return a;
    }
    let pa = p - a;
    let t = (pa.x * ab.x + pa.y * ab.y + pa.z * ab.z) / length_sq;
    a + ab * t.clamp(0.0, 1.0)
}

fn closest_on_triangle_edges(p: V3, a: V3, b: V3, c: V3) -> V3 {
    let candidates = [
        closest_on_segment(p, a, b),
        closest_on_segment(p, b, c),
        closest_on_segment(p, c, a),
    ];
    candidates
        .into_iter()
        .min_by(|left, right| (*left - p).length_sq().total_cmp(&(*right - p).length_sq()))
        .unwrap_or(a)
}

fn closest_point_on_triangle(p: V3, a: V3, b: V3, c: V3) -> V3 {
    let ab = b - a;
    let ac = c - a;
    let nx = ab.y * ac.z - ab.z * ac.y;
    let ny = ab.z * ac.x - ab.x * ac.z;
    let nz = ab.x * ac.y - ab.y * ac.x;
    let area_sq = nx * nx + ny * ny + nz * nz;
    if area_sq.is_nan() || area_sq <= f64::MIN_POSITIVE {
        return closest_on_triangle_edges(p, a, b, c);
    }
    let ap = p - a;
    let d1 = ab.x * ap.x + ab.y * ap.y + ab.z * ap.z;
    let d2 = ac.x * ap.x + ac.y * ap.y + ac.z * ap.z;
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.x * bp.x + ab.y * bp.y + ab.z * bp.z;
    let d4 = ac.x * bp.x + ac.y * bp.y + ac.z * bp.z;
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = ab.x * cp.x + ab.y * cp.y + ab.z * cp.z;
    let d6 = ac.x * cp.x + ac.y * cp.y + ac.z * cp.z;
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    let denom = va + vb + vc;
    if denom > 0.0 {
        let v = vb / denom;
        let w = vc / denom;
        a + ab * v + ac * w
    } else {
        closest_on_triangle_edges(p, a, b, c)
    }
}

struct Tri {
    verts: [V3; 3],
    centroid: V3,
}

impl Tri {
    fn distance_sq(&self, p: V3) -> f64 {
        let closest = closest_point_on_triangle(p, self.verts[0], self.verts[1], self.verts[2]);
        (p - closest).length_sq()
    }
}

struct Node {
    bounds: Aabb,
    left: u32,
    right: u32,
    start: u32,
    count: u32,
}

struct Bvh {
    tris: Vec<Tri>,
    order: Vec<u32>,
    nodes: Vec<Node>,
}

impl Bvh {
    fn new(mesh: &Mesh) -> Result<Self, String> {
        let count = mesh.triangles.len();
        if count == 0 {
            return Err("cannot build a BVH for a mesh with no triangles".to_string());
        }
        let count_u32 =
            u32::try_from(count).map_err(|_| "mesh has too many triangles".to_string())?;
        let tris: Vec<Tri> = mesh
            .triangles
            .iter()
            .map(|triangle| {
                let verts = [
                    mesh.vertices[triangle[0] as usize],
                    mesh.vertices[triangle[1] as usize],
                    mesh.vertices[triangle[2] as usize],
                ];
                let centroid = (verts[0] + verts[1] + verts[2]) * (1.0 / 3.0);
                Tri { verts, centroid }
            })
            .collect();
        let mut order: Vec<u32> = (0..count_u32).collect();
        let mut nodes = Vec::with_capacity(count);
        Self::build(&tris, &mut order, 0, &mut nodes)?;
        Ok(Self { tris, order, nodes })
    }

    fn build(
        tris: &[Tri],
        order: &mut [u32],
        base: usize,
        nodes: &mut Vec<Node>,
    ) -> Result<u32, String> {
        let mut bounds = Aabb::empty();
        let mut centroids = Aabb::empty();
        for &index in order.iter() {
            let tri = &tris[index as usize];
            for &vertex in &tri.verts {
                bounds.extend(vertex);
            }
            centroids.extend(tri.centroid);
        }
        let node_index =
            u32::try_from(nodes.len()).map_err(|_| "BVH node count exceeds u32".to_string())?;
        nodes.push(Node {
            bounds,
            left: 0,
            right: 0,
            start: 0,
            count: 0,
        });
        if order.len() <= LEAF_SIZE {
            nodes[node_index as usize].start =
                u32::try_from(base).map_err(|_| "BVH triangle offset exceeds u32".to_string())?;
            nodes[node_index as usize].count =
                u32::try_from(order.len()).map_err(|_| "BVH leaf size exceeds u32".to_string())?;
            return Ok(node_index);
        }

        let extent = centroids.max - centroids.min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        let mid = order.len() / 2;
        order.select_nth_unstable_by(mid, |&left, &right| {
            tris[left as usize]
                .centroid
                .axis(axis)
                .total_cmp(&tris[right as usize].centroid.axis(axis))
        });
        let (left_order, right_order) = order.split_at_mut(mid);
        let left = Self::build(tris, left_order, base, nodes)?;
        let right = Self::build(tris, right_order, base + mid, nodes)?;
        nodes[node_index as usize].left = left;
        nodes[node_index as usize].right = right;
        Ok(node_index)
    }

    fn nearest(&self, p: V3) -> (f64, u32) {
        let mut best_sq = f64::INFINITY;
        let mut best_tri = 0;
        let mut stack = [0u32; 64];
        let mut top = 1;
        stack[0] = 0;
        while top > 0 {
            top -= 1;
            let node_index = stack[top];
            let node = &self.nodes[node_index as usize];
            if node.bounds.distance_sq(p) >= best_sq {
                continue;
            }
            if node.count > 0 {
                let start = node.start as usize;
                let end = start + node.count as usize;
                for &tri_index in &self.order[start..end] {
                    let distance_sq = self.tris[tri_index as usize].distance_sq(p);
                    if distance_sq < best_sq {
                        best_sq = distance_sq;
                        best_tri = tri_index;
                    }
                }
            } else {
                let left = node.left;
                let right = node.right;
                let left_sq = self.nodes[left as usize].bounds.distance_sq(p);
                let right_sq = self.nodes[right as usize].bounds.distance_sq(p);
                let (near, far, near_sq, far_sq) = if left_sq <= right_sq {
                    (left, right, left_sq, right_sq)
                } else {
                    (right, left, right_sq, left_sq)
                };
                if far_sq < best_sq {
                    stack[top] = far;
                    top += 1;
                }
                if near_sq < best_sq {
                    stack[top] = near;
                    top += 1;
                }
            }
        }
        (best_sq.sqrt(), best_tri)
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn sample_indices(n: usize, limit: usize, seed: u64) -> Vec<usize> {
    if limit == 0 || n == 0 {
        return Vec::new();
    }
    if n <= limit {
        return (0..n).collect();
    }
    let mut state = seed;
    let mut sample = Vec::with_capacity(limit);
    for i in 0..n {
        if i < limit {
            sample.push(i);
        } else {
            let j = (splitmix64(&mut state) % (i as u64 + 1)) as usize;
            if j < limit {
                sample[j] = i;
            }
        }
    }
    sample
}

#[derive(Clone, Copy, Debug)]
struct Directed {
    samples: usize,
    max: f64,
    mean: f64,
}

fn directed(mesh: &Mesh, target: &Bvh, limit: usize, seed: u64) -> Directed {
    let samples = sample_indices(mesh.vertices.len(), limit, seed);
    let mut max: f64 = 0.0;
    let mut sum = 0.0;
    for &index in &samples {
        let (distance, _) = target.nearest(mesh.vertices[index]);
        max = max.max(distance);
        sum += distance;
    }
    let count = samples.len();
    let mean = if count == 0 { 0.0 } else { sum / count as f64 };
    Directed {
        samples: count,
        max,
        mean,
    }
}

struct Summary {
    a: MeshStats,
    b: MeshStats,
    a_to_b: Directed,
    b_to_a: Directed,
    hausdorff: f64,
    mean_displacement: f64,
}

fn compare(a: &Mesh, b: &Mesh, limit: usize, seed: u64) -> Result<Summary, String> {
    if limit == 0 {
        return Err("sample limit must be greater than zero".to_string());
    }
    if a.triangles.is_empty() {
        return Err("first mesh has no triangles".to_string());
    }
    if b.triangles.is_empty() {
        return Err("second mesh has no triangles".to_string());
    }
    let bvh_a = Bvh::new(a)?;
    let bvh_b = Bvh::new(b)?;
    let a_to_b = directed(a, &bvh_b, limit, seed);
    let b_to_a = directed(b, &bvh_a, limit, seed);
    let total = a_to_b.samples + b_to_a.samples;
    let mean_displacement = if total == 0 {
        0.0
    } else {
        (a_to_b.mean * a_to_b.samples as f64 + b_to_a.mean * b_to_a.samples as f64) / total as f64
    };
    Ok(Summary {
        a: MeshStats::compute(a),
        b: MeshStats::compute(b),
        a_to_b,
        b_to_a,
        hausdorff: a_to_b.max.max(b_to_a.max),
        mean_displacement,
    })
}

fn usage() -> &'static str {
    "usage: compare <a.obj> <b.obj> [--samples N] [--seed N]"
}

struct CliArgs {
    first: String,
    second: String,
    samples: usize,
    seed: u64,
}

fn parse_args<I: Iterator<Item = String>>(mut args: I) -> Result<Option<CliArgs>, String> {
    let mut paths = Vec::new();
    let mut samples = DEFAULT_SAMPLES;
    let mut seed = DEFAULT_SEED;
    let mut options = true;
    while let Some(arg) = args.next() {
        if options {
            match arg.as_str() {
                "-h" | "--help" => return Ok(None),
                "--" => {
                    options = false;
                    continue;
                }
                "--samples" => {
                    let value = args
                        .next()
                        .ok_or_else(|| "--samples requires a positive integer".to_string())?;
                    samples = value
                        .parse()
                        .map_err(|_| format!("invalid sample limit `{value}`"))?;
                    if samples == 0 {
                        return Err("sample limit must be greater than zero".to_string());
                    }
                    continue;
                }
                "--seed" => {
                    let value = args
                        .next()
                        .ok_or_else(|| "--seed requires an unsigned integer".to_string())?;
                    seed = value
                        .parse()
                        .map_err(|_| format!("invalid seed `{value}`"))?;
                    continue;
                }
                _ if arg.starts_with('-') => return Err(format!("unknown option `{arg}`")),
                _ => {}
            }
        }
        paths.push(arg);
        if paths.len() > 2 {
            return Err(format!("expected two OBJ files\n{}", usage()));
        }
    }
    if paths.len() != 2 {
        return Err(format!("expected two OBJ files\n{}", usage()));
    }
    let second = paths.pop().unwrap_or_default();
    let first = paths.pop().unwrap_or_default();
    Ok(Some(CliArgs {
        first,
        second,
        samples,
        seed,
    }))
}

fn load_obj(path: &str) -> Result<Mesh, String> {
    let source =
        fs::read_to_string(path).map_err(|error| format!("failed to read `{path}`: {error}"))?;
    parse_obj(&source).map_err(|error| format!("{path}: {error}"))
}

fn print_mesh_stats(label: &str, stats: &MeshStats) {
    println!("{label}:");
    println!("  vertices: {}", stats.vertices);
    println!("  triangles: {}", stats.triangles);
    match stats.bounds {
        Some((min, max)) => println!(
            "  bounds: [{:.6}, {:.6}, {:.6}] .. [{:.6}, {:.6}, {:.6}]",
            min.x, min.y, min.z, max.x, max.y, max.z
        ),
        None => println!("  bounds: none"),
    }
    println!("  watertight: {}", stats.watertight.watertight);
    println!(
        "  edge_checks: boundary={} non_manifold={} inconsistent={}",
        stats.watertight.boundary_edges,
        stats.watertight.non_manifold_edges,
        stats.watertight.inconsistent_edges
    );
}

fn print_summary(first_path: &str, second_path: &str, summary: &Summary) {
    print_mesh_stats(first_path, &summary.a);
    print_mesh_stats(second_path, &summary.b);
    println!("symmetric_hausdorff: {:.9}", summary.hausdorff);
    println!("mean_displacement: {:.9}", summary.mean_displacement);
    println!(
        "a_to_b: max={:.9} mean={:.9} samples={}",
        summary.a_to_b.max, summary.a_to_b.mean, summary.a_to_b.samples
    );
    println!(
        "b_to_a: max={:.9} mean={:.9} samples={}",
        summary.b_to_a.max, summary.b_to_a.mean, summary.b_to_a.samples
    );
}

fn run() -> Result<(), String> {
    let Some(args) = parse_args(env::args().skip(1))? else {
        println!(
            "{}\nCompares two OBJ meshes with symmetric vertex-to-surface distances via a BVH.\n  --samples N  maximum vertices sampled per direction (default {DEFAULT_SAMPLES})\n  --seed N     deterministic sampling seed (default {DEFAULT_SEED})",
            usage()
        );
        return Ok(());
    };
    let first = load_obj(&args.first)?;
    let second = load_obj(&args.second)?;
    let summary = compare(&first, &second, args.samples, args.seed)?;
    print_summary(&args.first, &args.second, &summary);
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("compare: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(left: f64, right: f64) {
        assert!((left - right).abs() < 1e-9, "expected {right}, got {left}");
    }

    fn plane(z: f64) -> Mesh {
        Mesh {
            vertices: vec![
                V3::new(-1.0, -1.0, z),
                V3::new(1.0, -1.0, z),
                V3::new(1.0, 1.0, z),
                V3::new(-1.0, 1.0, z),
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        }
    }

    #[test]
    fn known_parallel_plane_distance() {
        let first = plane(0.0);
        let second = plane(1.5);
        let summary = compare(&first, &second, 100, 0).expect("comparison should succeed");
        assert_close(summary.hausdorff, 1.5);
        assert_close(summary.mean_displacement, 1.5);
        assert_close(summary.a_to_b.max, 1.5);
        assert_close(summary.a_to_b.mean, 1.5);
        assert_close(summary.b_to_a.max, 1.5);
        assert_close(summary.b_to_a.mean, 1.5);
        assert_eq!(summary.a_to_b.samples, 4);
        assert_eq!(summary.b_to_a.samples, 4);
    }

    #[test]
    fn closest_point_projects_inside_triangle() {
        let a = V3::new(0.0, 0.0, 0.0);
        let b = V3::new(2.0, 0.0, 0.0);
        let c = V3::new(0.0, 2.0, 0.0);
        let closest = closest_point_on_triangle(V3::new(0.5, 0.5, 3.0), a, b, c);
        assert_close(closest.x, 0.5);
        assert_close(closest.y, 0.5);
        assert_close(closest.z, 0.0);
    }

    #[test]
    fn parses_faces_and_checks_watertightness() {
        let closed = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n";
        let mesh = parse_obj(closed).expect("tetrahedron should parse");
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.triangles.len(), 4);
        let stats = Watertight::compute(&mesh);
        assert!(stats.watertight);
        assert_eq!(stats.boundary_edges, 0);
        assert_eq!(stats.non_manifold_edges, 0);
        assert_eq!(stats.inconsistent_edges, 0);

        let open =
            parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n").expect("single face should parse");
        assert_eq!(open.triangles, vec![[0, 1, 2]]);
        let stats = Watertight::compute(&open);
        assert!(!stats.watertight);
        assert_eq!(stats.boundary_edges, 3);
    }

    #[test]
    fn sampling_respects_limit_and_determinism() {
        assert_eq!(sample_indices(10, 64, 7), (0..10).collect::<Vec<_>>());
        let first = sample_indices(100_000, 64, 42);
        let second = sample_indices(100_000, 64, 42);
        assert_eq!(first.len(), 64);
        assert_eq!(first, second);
        let mut unique = first.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 64);
        assert!(first.iter().any(|&index| index >= 10_000));
    }

    #[test]
    fn rejects_invalid_input() {
        assert!(parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 99\n").is_err());
        assert!(parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n").is_err());
        assert!(parse_obj("v 0 0 NaN\n").is_err());
        assert!(compare(&plane(0.0), &plane(0.0), 0, 0).is_err());
    }
}
