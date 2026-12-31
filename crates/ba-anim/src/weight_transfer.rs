//! Pure-Rust garment and accessory weight transfer, rigid-island binding,
//! game-skeleton reduction, covered body-face masking and posed poke-through QA.
//!
//! Uses a flat contiguous bounding-volume hierarchy (BVH) with normal-filtered
//! barycentric support-triangle projection so inner sleeves near the ribcage
//! or adjacent fingers/thighs never bleed across opposing surfaces.

use anyhow::{Result, bail, ensure};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

const DEFAULT_MAX_INFLUENCES: usize = 4;
const DEFAULT_MIN_WEIGHT: f32 = 1e-4;
const DEFAULT_MIN_NORMAL_DOT: f32 = -0.15;
const DEFAULT_SMOOTH_ITERS: usize = 2;
const DEFAULT_SMOOTH_ALPHA: f32 = 0.35;
const BVH_LEAF_SIZE: usize = 4;

fn default_max_influences() -> usize {
    DEFAULT_MAX_INFLUENCES
}

fn default_min_weight() -> f32 {
    DEFAULT_MIN_WEIGHT
}

fn default_min_normal_dot() -> f32 {
    DEFAULT_MIN_NORMAL_DOT
}

fn default_smooth_iters() -> usize {
    DEFAULT_SMOOTH_ITERS
}

fn default_smooth_alpha() -> f32 {
    DEFAULT_SMOOTH_ALPHA
}

fn default_mask_margin_m() -> f32 {
    0.012
}

fn default_poke_shell_m() -> f32 {
    0.025
}

fn default_poke_tol_m() -> f32 {
    0.0005
}

/// How projected weights are post-processed across the target mesh.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum TransferMode {
    /// Barycentric support-triangle interpolation followed by Laplacian edge smoothing.
    #[default]
    Smooth,
    /// Connected mesh components bind 100% to their single dominant bone (cuffs, buckles, armor).
    RigidIslands,
    /// Entire target mesh binds 100% to a single bone.
    SingleBone,
}

/// Target skeleton profile for optional game-engine bone reduction.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GameRigPreset {
    Mixamo,
    UeMannequin,
    MhrCore,
}

impl GameRigPreset {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mixamo" => Ok(Self::Mixamo),
            "ue_mannequin" | "ue5" | "ue" | "mannequin" => Ok(Self::UeMannequin),
            "mhr_core" | "core" => Ok(Self::MhrCore),
            other => bail!(
                "unknown game rig preset `{other}` (expected mixamo, ue_mannequin or mhr_core)"
            ),
        }
    }
}

/// Configuration for `transfer_weights`.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WeightTransferOptions {
    #[serde(default)]
    pub mode: TransferMode,
    #[serde(default = "default_max_influences")]
    pub max_influences: usize,
    #[serde(default = "default_min_weight")]
    pub min_weight: f32,
    #[serde(default = "default_min_normal_dot")]
    pub min_normal_dot: f32,
    #[serde(default = "default_smooth_iters")]
    pub smooth_iters: usize,
    #[serde(default = "default_smooth_alpha")]
    pub smooth_alpha: f32,
    #[serde(default)]
    pub single_bone: Option<String>,
    #[serde(default)]
    pub reduce_to: Option<GameRigPreset>,
    #[serde(default)]
    pub mask_covered_body: bool,
    #[serde(default = "default_mask_margin_m")]
    pub mask_margin_m: f32,
}

impl Default for WeightTransferOptions {
    fn default() -> Self {
        Self {
            mode: TransferMode::Smooth,
            max_influences: DEFAULT_MAX_INFLUENCES,
            min_weight: DEFAULT_MIN_WEIGHT,
            min_normal_dot: DEFAULT_MIN_NORMAL_DOT,
            smooth_iters: DEFAULT_SMOOTH_ITERS,
            smooth_alpha: DEFAULT_SMOOTH_ALPHA,
            single_bone: None,
            reduce_to: None,
            mask_covered_body: false,
            mask_margin_m: default_mask_margin_m(),
        }
    }
}

/// Per-group sparse output column ready for batch vertex-group assignment.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct BoneWeightGroup {
    pub name: String,
    pub indices: Vec<i32>,
    pub weights: Vec<f32>,
}

/// Result of pure-Rust weight transfer.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WeightTransferOutput {
    pub bone_names: Vec<String>,
    /// Normalized sparse `(bone_index, weight)` per target vertex (`1..=max_influences`, sum = 1.0).
    pub vertex_weights: Vec<Vec<(u32, f32)>>,
    pub groups: Vec<BoneWeightGroup>,
    pub island_count: usize,
    pub fallback_vertices: usize,
    pub max_projection_distance_m: f32,
    pub covered_body_vertices: Vec<i32>,
    pub transfer_us: u64,
}

/// One detected skin-through-garment penetration sample.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PokeThroughSample {
    pub body_triangle: usize,
    pub garment_triangle: usize,
    pub penetration_mm: f32,
    pub position: [f32; 3],
}

/// Result of a posed skin-vs-garment poke-through audit.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PokeThroughReport {
    pub ok: bool,
    pub penetrating_triangles: usize,
    pub penetrating_vertices: usize,
    pub max_penetration_mm: f32,
    pub samples: Vec<PokeThroughSample>,
    pub check_us: u64,
}

#[derive(Clone, Copy)]
struct PrimTri {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    normal: Vec3,
    verts: [u32; 3],
    orig_idx: usize,
}

#[derive(Clone, Copy)]
struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    #[inline]
    fn grow_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline]
    fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline]
    fn dist_sq(&self, p: Vec3) -> f32 {
        let clamped = p.clamp(self.min, self.max);
        p.distance_squared(clamped)
    }
}

#[derive(Clone, Copy)]
struct BvhNode {
    bounds: Aabb,
    /// If `count > 0`, `left_or_start` is the start index in `prims`;
    /// otherwise `left_or_start` is the left child index and `right` is the right child index.
    left_or_start: u32,
    right: u32,
    count: u32,
}

struct TriBvh {
    nodes: Vec<BvhNode>,
    prims: Vec<PrimTri>,
}

#[derive(Clone, Copy)]
struct TriHit {
    orig_idx: usize,
    verts: [u32; 3],
    closest: Vec3,
    normal: Vec3,
    bary: [f32; 3],
    dist_sq: f32,
}

/// Exact Voronoi-region closest point on triangle `(a, b, c)` with barycentric coordinates `(u, v, w)`.
#[inline]
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3], f32) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0], p.distance_squared(a));
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0], p.distance_squared(b));
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom.abs() > 1e-12 { d1 / denom } else { 0.0 };
        let pt = a + ab * v;
        return (pt, [1.0 - v, v, 0.0], p.distance_squared(pt));
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0], p.distance_squared(c));
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom.abs() > 1e-12 { d2 / denom } else { 0.0 };
        let pt = a + ac * w;
        return (pt, [1.0 - w, 0.0, w], p.distance_squared(pt));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() > 1e-12 {
            (d4 - d3) / denom
        } else {
            0.0
        };
        let pt = b + (c - b) * w;
        return (pt, [0.0, 1.0 - w, w], p.distance_squared(pt));
    }

    let sum = va + vb + vc;
    if sum.abs() <= 1e-12 {
        return (a, [1.0, 0.0, 0.0], p.distance_squared(a));
    }
    let inv_denom = 1.0 / sum;
    let v = (vb * inv_denom).clamp(0.0, 1.0);
    let w = (vc * inv_denom).clamp(0.0, 1.0);
    let u = (1.0 - v - w).max(0.0);
    let norm = u + v + w;
    let (u, v, w) = if norm > 1e-8 {
        (u / norm, v / norm, w / norm)
    } else {
        (1.0, 0.0, 0.0)
    };
    let pt = a * u + b * v + c * w;
    (pt, [u, v, w], p.distance_squared(pt))
}

impl TriBvh {
    fn build(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> Result<Self> {
        ensure!(
            !positions.is_empty() && !triangles.is_empty(),
            "BVH source mesh must contain vertices and triangles"
        );
        let n_verts = positions.len();
        let mut prims = Vec::with_capacity(triangles.len());
        let mut centroids = Vec::with_capacity(triangles.len());
        let mut tri_bounds = Vec::with_capacity(triangles.len());

        for (orig_idx, &tri) in triangles.iter().enumerate() {
            let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            ensure!(
                i0 < n_verts && i1 < n_verts && i2 < n_verts,
                "triangle index out of bounds"
            );
            let a = Vec3::from_array(positions[i0]);
            let b = Vec3::from_array(positions[i1]);
            let c = Vec3::from_array(positions[i2]);
            let n_raw = (b - a).cross(c - a);
            let normal = if n_raw.length_squared() > 1e-16 {
                n_raw.normalize()
            } else {
                Vec3::ZERO
            };
            let mut bb = Aabb::EMPTY;
            bb.grow_point(a);
            bb.grow_point(b);
            bb.grow_point(c);
            prims.push(PrimTri {
                a,
                b,
                c,
                normal,
                verts: tri,
                orig_idx,
            });
            centroids.push((a + b + c) * (1.0 / 3.0));
            tri_bounds.push(bb);
        }

        let mut indices: Vec<usize> = (0..prims.len()).collect();
        let mut nodes = Vec::with_capacity(prims.len() * 2);
        Self::build_recursive(&mut nodes, &mut indices, &centroids, &tri_bounds, 0, prims.len());

        let ordered_prims: Vec<PrimTri> = indices.into_iter().map(|i| prims[i]).collect();
        Ok(Self {
            nodes,
            prims: ordered_prims,
        })
    }

    fn build_recursive(
        nodes: &mut Vec<BvhNode>,
        indices: &mut [usize],
        centroids: &[Vec3],
        tri_bounds: &[Aabb],
        start: usize,
        end: usize,
    ) -> u32 {
        let node_idx = nodes.len() as u32;
        nodes.push(BvhNode {
            bounds: Aabb::EMPTY,
            left_or_start: 0,
            right: 0,
            count: 0,
        });

        let mut bounds = Aabb::EMPTY;
        let mut c_bounds = Aabb::EMPTY;
        for &idx in &indices[start..end] {
            bounds = bounds.union(tri_bounds[idx]);
            c_bounds.grow_point(centroids[idx]);
        }

        let count = end - start;
        if count <= BVH_LEAF_SIZE {
            nodes[node_idx as usize] = BvhNode {
                bounds,
                left_or_start: start as u32,
                right: 0,
                count: count as u32,
            };
            return node_idx;
        }

        let extent = c_bounds.max - c_bounds.min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };

        let mid = start + count / 2;
        if extent[axis] > 1e-7 {
            indices[start..end].select_nth_unstable_by(count / 2, |&a, &b| {
                centroids[a][axis].total_cmp(&centroids[b][axis])
            });
        }

        let left = Self::build_recursive(nodes, indices, centroids, tri_bounds, start, mid);
        let right = Self::build_recursive(nodes, indices, centroids, tri_bounds, mid, end);
        nodes[node_idx as usize] = BvhNode {
            bounds,
            left_or_start: left,
            right,
            count: 0,
        };
        node_idx
    }

    fn nearest_filtered(
        &self,
        p: Vec3,
        n_target: Option<Vec3>,
        min_normal_dot: f32,
        max_dist_sq: f32,
    ) -> Option<TriHit> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best: Option<TriHit> = None;
        let mut best_d2 = max_dist_sq;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.bounds.dist_sq(p) >= best_d2 {
                continue;
            }
            if node.count > 0 {
                let start = node.left_or_start as usize;
                let end = start + node.count as usize;
                for prim in &self.prims[start..end] {
                    if let Some(nt) = n_target
                        && prim.normal.length_squared() > 0.5
                        && nt.dot(prim.normal) <= min_normal_dot
                    {
                        continue;
                    }
                    let (closest, bary, d2) =
                        closest_point_on_triangle(p, prim.a, prim.b, prim.c);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best = Some(TriHit {
                            orig_idx: prim.orig_idx,
                            verts: prim.verts,
                            closest,
                            normal: prim.normal,
                            bary,
                            dist_sq: d2,
                        });
                    }
                }
            } else {
                let l_idx = node.left_or_start;
                let r_idx = node.right;
                let dl = self.nodes[l_idx as usize].bounds.dist_sq(p);
                let dr = self.nodes[r_idx as usize].bounds.dist_sq(p);
                // Push farther child first so nearer child is popped and tightens `best_d2` immediately.
                if dl <= dr {
                    if dr < best_d2 && sp < stack.len() {
                        stack[sp] = r_idx;
                        sp += 1;
                    }
                    if dl < best_d2 && sp < stack.len() {
                        stack[sp] = l_idx;
                        sp += 1;
                    }
                } else {
                    if dl < best_d2 && sp < stack.len() {
                        stack[sp] = l_idx;
                        sp += 1;
                    }
                    if dr < best_d2 && sp < stack.len() {
                        stack[sp] = r_idx;
                        sp += 1;
                    }
                }
            }
        }
        best
    }
}

/// Compute smooth area-weighted vertex normals for a triangle mesh.
pub fn compute_vertex_normals(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<Option<Vec3>> {
    let n = positions.len();
    let mut accum = vec![Vec3::ZERO; n];
    for &[i0, i1, i2] in triangles {
        let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
        if u0 >= n || u1 >= n || u2 >= n {
            continue;
        }
        let a = Vec3::from_array(positions[u0]);
        let b = Vec3::from_array(positions[u1]);
        let c = Vec3::from_array(positions[u2]);
        let fn_area = (b - a).cross(c - a);
        accum[u0] += fn_area;
        accum[u1] += fn_area;
        accum[u2] += fn_area;
    }
    accum
        .into_iter()
        .map(|v| {
            if v.length_squared() > 1e-14 {
                Some(v.normalize())
            } else {
                None
            }
        })
        .collect()
}

fn build_adjacency(n_verts: usize, triangles: &[[u32; 3]]) -> Vec<Vec<usize>> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
    for &[i0, i1, i2] in triangles {
        let (a, b, c) = (i0 as usize, i1 as usize, i2 as usize);
        if a >= n_verts || b >= n_verts || c >= n_verts {
            continue;
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u != v {
                adj[u].push(v);
                adj[v].push(u);
            }
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    adj
}

fn connected_islands(n_verts: usize, adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut visited = vec![false; n_verts];
    let mut islands = Vec::new();
    let mut queue = Vec::new();
    for start in 0..n_verts {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push(start);
        let mut comp = Vec::new();
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push(v);
                }
            }
        }
        islands.push(comp);
    }
    islands
}

#[inline]
fn add_sparse_weight(dst: &mut Vec<(u32, f32)>, bone: u32, w: f32) {
    if !w.is_finite() || w <= 0.0 {
        return;
    }
    if let Some(entry) = dst.iter_mut().find(|(b, _)| *b == bone) {
        entry.1 += w;
    } else {
        dst.push((bone, w));
    }
}

/// Prune dust `< min_weight`, keep top `max_influences`, and normalize to exact sum `1.0`.
pub fn prune_and_normalize_weights(
    weights: &mut [Vec<(u32, f32)>],
    max_influences: usize,
    min_weight: f32,
    fallback_bone: u32,
) {
    let cap = max_influences.max(1);
    for row in weights.iter_mut() {
        let best_before = row
            .iter()
            .copied()
            .filter(|(_, w)| w.is_finite() && *w > 0.0)
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(b, _)| b)
            .unwrap_or(fallback_bone);

        row.retain(|(_, w)| w.is_finite() && *w >= min_weight);
        row.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if row.len() > cap {
            row.truncate(cap);
        }
        let sum: f32 = row.iter().map(|(_, w)| *w).sum();
        if sum > 1e-12 {
            let inv = 1.0 / sum;
            for (_, w) in row.iter_mut() {
                *w *= inv;
            }
        } else {
            row.clear();
            row.push((best_before, 1.0));
        }
    }
}

fn laplacian_smooth_weights(
    weights: &mut [Vec<(u32, f32)>],
    adj: &[Vec<usize>],
    iters: usize,
    alpha: f32,
) {
    let alpha = alpha.clamp(0.0, 1.0);
    if iters == 0 || alpha <= 1e-6 {
        return;
    }
    let n = weights.len();
    let mut next: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
    for _ in 0..iters {
        for i in 0..n {
            let nbrs = &adj[i];
            let out = &mut next[i];
            out.clear();
            if nbrs.is_empty() {
                out.extend_from_slice(&weights[i]);
                continue;
            }
            let keep = 1.0 - alpha;
            for &(b, w) in &weights[i] {
                add_sparse_weight(out, b, w * keep);
            }
            let nbr_scale = alpha / (nbrs.len() as f32);
            for &nb in nbrs {
                for &(b, w) in &weights[nb] {
                    add_sparse_weight(out, b, w * nbr_scale);
                }
            }
        }
        weights.swap_with_slice(&mut next);
    }
}

fn normalize_token(name: &str) -> String {
    let mut s = name.trim().to_ascii_lowercase();
    if let Some((_, tail)) = s.rsplit_once(':') {
        s = tail.to_string();
    }
    if let Some((_, tail)) = s.rsplit_once('|') {
        s = tail.to_string();
    }
    s.replace([' ', '-', '.'], "_")
}

fn is_helper_bone_token(t: &str) -> bool {
    t == "body_world"
        || t.contains("_twist")
        || t.ends_with("_proc")
        || t.ends_with("_null")
        || t.ends_with("_end")
        || t.contains("talocrural")
        || t.contains("subtalar")
        || t.contains("transversetarsal")
        || t.contains("tongue")
        || t.contains("teeth")
        || t == "c_jaw"
        || t == "jaw"
        || t == "l_eye"
        || t == "r_eye"
        || t == "eye_l"
        || t == "eye_r"
}

fn canonical_game_bone_name(token: &str, preset: GameRigPreset) -> Option<&'static str> {
    if is_helper_bone_token(token) {
        return None;
    }

    // Finger mapping (5 digits x 3 phalanges per hand; metacarpal `*0` collapses to hand/wrist except thumb0->thumb1!).
    for (is_left, side_mix, side_ue, side_mhr) in [
        (true, "mixamorig:LeftHand", " L", "l_"),
        (false, "mixamorig:RightHand", " R", "r_"),
    ] {
        let matches_side = if is_left {
            token.starts_with("l_")
                || token.ends_with("_l")
                || token.starts_with("left")
        } else {
            token.starts_with("r_")
                || token.ends_with("_r")
                || token.starts_with("right")
        };
        if matches_side {
            for (digit, mix_d, ue_d, mhr_d) in [
                ("thumb", "Thumb", "thumb", "thumb"),
                ("index", "Index", "index", "index"),
                ("middle", "Middle", "middle", "middle"),
                ("ring", "Ring", "ring", "ring"),
                ("pinky", "Pinky", "pinky", "pinky"),
            ] {
                if token.contains(digit) {
                    // Metacarpal `pinky0`/`index0`/`ring0`/`middle0` collapse to wrist/hand; `thumb0`/`thumb1` -> phalanx 1.
                    let seg = if token.ends_with('0') || token.contains("0_") {
                        if digit == "thumb" { 1 } else { 0 }
                    } else if token.ends_with('3') || token.contains("3_") || token.contains("_03") {
                        3
                    } else if token.ends_with('2') || token.contains("2_") || token.contains("_02") {
                        2
                    } else {
                        1
                    };
                    if seg == 0 {
                        return Some(match (preset, is_left) {
                            (GameRigPreset::Mixamo, true) => "mixamorig:LeftHand",
                            (GameRigPreset::Mixamo, false) => "mixamorig:RightHand",
                            (GameRigPreset::UeMannequin, true) => "hand_l",
                            (GameRigPreset::UeMannequin, false) => "hand_r",
                            (GameRigPreset::MhrCore, true) => "l_wrist",
                            (GameRigPreset::MhrCore, false) => "r_wrist",
                        });
                    }
                    let _ = (side_mix, side_ue, side_mhr, mix_d, ue_d, mhr_d);
                    return Some(match (preset, is_left, digit, seg) {
                        (GameRigPreset::Mixamo, true, "thumb", 1) => "mixamorig:LeftHandThumb1",
                        (GameRigPreset::Mixamo, true, "thumb", 2) => "mixamorig:LeftHandThumb2",
                        (GameRigPreset::Mixamo, true, "thumb", _) => "mixamorig:LeftHandThumb3",
                        (GameRigPreset::Mixamo, true, "index", 1) => "mixamorig:LeftHandIndex1",
                        (GameRigPreset::Mixamo, true, "index", 2) => "mixamorig:LeftHandIndex2",
                        (GameRigPreset::Mixamo, true, "index", _) => "mixamorig:LeftHandIndex3",
                        (GameRigPreset::Mixamo, true, "middle", 1) => "mixamorig:LeftHandMiddle1",
                        (GameRigPreset::Mixamo, true, "middle", 2) => "mixamorig:LeftHandMiddle2",
                        (GameRigPreset::Mixamo, true, "middle", _) => "mixamorig:LeftHandMiddle3",
                        (GameRigPreset::Mixamo, true, "ring", 1) => "mixamorig:LeftHandRing1",
                        (GameRigPreset::Mixamo, true, "ring", 2) => "mixamorig:LeftHandRing2",
                        (GameRigPreset::Mixamo, true, "ring", _) => "mixamorig:LeftHandRing3",
                        (GameRigPreset::Mixamo, true, _, 1) => "mixamorig:LeftHandPinky1",
                        (GameRigPreset::Mixamo, true, _, 2) => "mixamorig:LeftHandPinky2",
                        (GameRigPreset::Mixamo, true, _, _) => "mixamorig:LeftHandPinky3",

                        (GameRigPreset::Mixamo, false, "thumb", 1) => "mixamorig:RightHandThumb1",
                        (GameRigPreset::Mixamo, false, "thumb", 2) => "mixamorig:RightHandThumb2",
                        (GameRigPreset::Mixamo, false, "thumb", _) => "mixamorig:RightHandThumb3",
                        (GameRigPreset::Mixamo, false, "index", 1) => "mixamorig:RightHandIndex1",
                        (GameRigPreset::Mixamo, false, "index", 2) => "mixamorig:RightHandIndex2",
                        (GameRigPreset::Mixamo, false, "index", _) => "mixamorig:RightHandIndex3",
                        (GameRigPreset::Mixamo, false, "middle", 1) => "mixamorig:RightHandMiddle1",
                        (GameRigPreset::Mixamo, false, "middle", 2) => "mixamorig:RightHandMiddle2",
                        (GameRigPreset::Mixamo, false, "middle", _) => "mixamorig:RightHandMiddle3",
                        (GameRigPreset::Mixamo, false, "ring", 1) => "mixamorig:RightHandRing1",
                        (GameRigPreset::Mixamo, false, "ring", 2) => "mixamorig:RightHandRing2",
                        (GameRigPreset::Mixamo, false, "ring", _) => "mixamorig:RightHandRing3",
                        (GameRigPreset::Mixamo, false, _, 1) => "mixamorig:RightHandPinky1",
                        (GameRigPreset::Mixamo, false, _, 2) => "mixamorig:RightHandPinky2",
                        (GameRigPreset::Mixamo, false, _, _) => "mixamorig:RightHandPinky3",

                        (GameRigPreset::UeMannequin, true, "thumb", 1) => "thumb_01_l",
                        (GameRigPreset::UeMannequin, true, "thumb", 2) => "thumb_02_l",
                        (GameRigPreset::UeMannequin, true, "thumb", _) => "thumb_03_l",
                        (GameRigPreset::UeMannequin, true, "index", 1) => "index_01_l",
                        (GameRigPreset::UeMannequin, true, "index", 2) => "index_02_l",
                        (GameRigPreset::UeMannequin, true, "index", _) => "index_03_l",
                        (GameRigPreset::UeMannequin, true, "middle", 1) => "middle_01_l",
                        (GameRigPreset::UeMannequin, true, "middle", 2) => "middle_02_l",
                        (GameRigPreset::UeMannequin, true, "middle", _) => "middle_03_l",
                        (GameRigPreset::UeMannequin, true, "ring", 1) => "ring_01_l",
                        (GameRigPreset::UeMannequin, true, "ring", 2) => "ring_02_l",
                        (GameRigPreset::UeMannequin, true, "ring", _) => "ring_03_l",
                        (GameRigPreset::UeMannequin, true, _, 1) => "pinky_01_l",
                        (GameRigPreset::UeMannequin, true, _, 2) => "pinky_02_l",
                        (GameRigPreset::UeMannequin, true, _, _) => "pinky_03_l",

                        (GameRigPreset::UeMannequin, false, "thumb", 1) => "thumb_01_r",
                        (GameRigPreset::UeMannequin, false, "thumb", 2) => "thumb_02_r",
                        (GameRigPreset::UeMannequin, false, "thumb", _) => "thumb_03_r",
                        (GameRigPreset::UeMannequin, false, "index", 1) => "index_01_r",
                        (GameRigPreset::UeMannequin, false, "index", 2) => "index_02_r",
                        (GameRigPreset::UeMannequin, false, "index", _) => "index_03_r",
                        (GameRigPreset::UeMannequin, false, "middle", 1) => "middle_01_r",
                        (GameRigPreset::UeMannequin, false, "middle", 2) => "middle_02_r",
                        (GameRigPreset::UeMannequin, false, "middle", _) => "middle_03_r",
                        (GameRigPreset::UeMannequin, false, "ring", 1) => "ring_01_r",
                        (GameRigPreset::UeMannequin, false, "ring", 2) => "ring_02_r",
                        (GameRigPreset::UeMannequin, false, "ring", _) => "ring_03_r",
                        (GameRigPreset::UeMannequin, false, _, 1) => "pinky_01_r",
                        (GameRigPreset::UeMannequin, false, _, 2) => "pinky_02_r",
                        (GameRigPreset::UeMannequin, false, _, _) => "pinky_03_r",

                        (GameRigPreset::MhrCore, true, "thumb", 1) => "l_thumb1",
                        (GameRigPreset::MhrCore, true, "thumb", 2) => "l_thumb2",
                        (GameRigPreset::MhrCore, true, "thumb", _) => "l_thumb3",
                        (GameRigPreset::MhrCore, true, "index", 1) => "l_index1",
                        (GameRigPreset::MhrCore, true, "index", 2) => "l_index2",
                        (GameRigPreset::MhrCore, true, "index", _) => "l_index3",
                        (GameRigPreset::MhrCore, true, "middle", 1) => "l_middle1",
                        (GameRigPreset::MhrCore, true, "middle", 2) => "l_middle2",
                        (GameRigPreset::MhrCore, true, "middle", _) => "l_middle3",
                        (GameRigPreset::MhrCore, true, "ring", 1) => "l_ring1",
                        (GameRigPreset::MhrCore, true, "ring", 2) => "l_ring2",
                        (GameRigPreset::MhrCore, true, "ring", _) => "l_ring3",
                        (GameRigPreset::MhrCore, true, _, 1) => "l_pinky1",
                        (GameRigPreset::MhrCore, true, _, 2) => "l_pinky2",
                        (GameRigPreset::MhrCore, true, _, _) => "l_pinky3",

                        (GameRigPreset::MhrCore, false, "thumb", 1) => "r_thumb1",
                        (GameRigPreset::MhrCore, false, "thumb", 2) => "r_thumb2",
                        (GameRigPreset::MhrCore, false, "thumb", _) => "r_thumb3",
                        (GameRigPreset::MhrCore, false, "index", 1) => "r_index1",
                        (GameRigPreset::MhrCore, false, "index", 2) => "r_index2",
                        (GameRigPreset::MhrCore, false, "index", _) => "r_index3",
                        (GameRigPreset::MhrCore, false, "middle", 1) => "r_middle1",
                        (GameRigPreset::MhrCore, false, "middle", 2) => "r_middle2",
                        (GameRigPreset::MhrCore, false, "middle", _) => "r_middle3",
                        (GameRigPreset::MhrCore, false, "ring", 1) => "r_ring1",
                        (GameRigPreset::MhrCore, false, "ring", 2) => "r_ring2",
                        (GameRigPreset::MhrCore, false, "ring", _) => "r_ring3",
                        (GameRigPreset::MhrCore, false, _, 1) => "r_pinky1",
                        (GameRigPreset::MhrCore, false, _, 2) => "r_pinky2",
                        (GameRigPreset::MhrCore, false, _, _) => "r_pinky3",
                    });
                }
            }
        }
    }

    // Core body role mapping.
    let role = crate::fullbody_ik::HumanoidRole::from_bone_name(token)?;
    use crate::fullbody_ik::HumanoidRole as R;
    Some(match (preset, role) {
        (GameRigPreset::Mixamo, R::Pelvis) => "mixamorig:Hips",
        (GameRigPreset::Mixamo, R::Spine) => "mixamorig:Spine",
        (GameRigPreset::Mixamo, R::Spine1) => "mixamorig:Spine1",
        (GameRigPreset::Mixamo, R::Chest) => "mixamorig:Spine2",
        (GameRigPreset::Mixamo, R::Neck) => "mixamorig:Neck",
        (GameRigPreset::Mixamo, R::Head) => "mixamorig:Head",
        (GameRigPreset::Mixamo, R::LShoulder) => "mixamorig:LeftShoulder",
        (GameRigPreset::Mixamo, R::LUpperArm) => "mixamorig:LeftArm",
        (GameRigPreset::Mixamo, R::LForearm) => "mixamorig:LeftForeArm",
        (GameRigPreset::Mixamo, R::LHand) => "mixamorig:LeftHand",
        (GameRigPreset::Mixamo, R::RShoulder) => "mixamorig:RightShoulder",
        (GameRigPreset::Mixamo, R::RUpperArm) => "mixamorig:RightArm",
        (GameRigPreset::Mixamo, R::RForearm) => "mixamorig:RightForeArm",
        (GameRigPreset::Mixamo, R::RHand) => "mixamorig:RightHand",
        (GameRigPreset::Mixamo, R::LThigh) => "mixamorig:LeftUpLeg",
        (GameRigPreset::Mixamo, R::LShin) => "mixamorig:LeftLeg",
        (GameRigPreset::Mixamo, R::LFoot) => "mixamorig:LeftFoot",
        (GameRigPreset::Mixamo, R::LToe) => "mixamorig:LeftToeBase",
        (GameRigPreset::Mixamo, R::RThigh) => "mixamorig:RightUpLeg",
        (GameRigPreset::Mixamo, R::RShin) => "mixamorig:RightLeg",
        (GameRigPreset::Mixamo, R::RFoot) => "mixamorig:RightFoot",
        (GameRigPreset::Mixamo, R::RToe) => "mixamorig:RightToeBase",

        (GameRigPreset::UeMannequin, R::Pelvis) => "pelvis",
        (GameRigPreset::UeMannequin, R::Spine) => "spine_01",
        (GameRigPreset::UeMannequin, R::Spine1) => "spine_02",
        (GameRigPreset::UeMannequin, R::Chest) => "spine_03",
        (GameRigPreset::UeMannequin, R::Neck) => "neck_01",
        (GameRigPreset::UeMannequin, R::Head) => "head",
        (GameRigPreset::UeMannequin, R::LShoulder) => "clavicle_l",
        (GameRigPreset::UeMannequin, R::LUpperArm) => "upperarm_l",
        (GameRigPreset::UeMannequin, R::LForearm) => "lowerarm_l",
        (GameRigPreset::UeMannequin, R::LHand) => "hand_l",
        (GameRigPreset::UeMannequin, R::RShoulder) => "clavicle_r",
        (GameRigPreset::UeMannequin, R::RUpperArm) => "upperarm_r",
        (GameRigPreset::UeMannequin, R::RForearm) => "lowerarm_r",
        (GameRigPreset::UeMannequin, R::RHand) => "hand_r",
        (GameRigPreset::UeMannequin, R::LThigh) => "thigh_l",
        (GameRigPreset::UeMannequin, R::LShin) => "calf_l",
        (GameRigPreset::UeMannequin, R::LFoot) => "foot_l",
        (GameRigPreset::UeMannequin, R::LToe) => "ball_l",
        (GameRigPreset::UeMannequin, R::RThigh) => "thigh_r",
        (GameRigPreset::UeMannequin, R::RShin) => "calf_r",
        (GameRigPreset::UeMannequin, R::RFoot) => "foot_r",
        (GameRigPreset::UeMannequin, R::RToe) => "ball_r",

        (GameRigPreset::MhrCore, R::Pelvis) => "root",
        (GameRigPreset::MhrCore, R::Spine) => "c_spine0",
        (GameRigPreset::MhrCore, R::Spine1) => "c_spine1",
        (GameRigPreset::MhrCore, R::Chest) => "c_spine3",
        (GameRigPreset::MhrCore, R::Neck) => "c_neck",
        (GameRigPreset::MhrCore, R::Head) => "c_head",
        (GameRigPreset::MhrCore, R::LShoulder) => "l_clavicle",
        (GameRigPreset::MhrCore, R::LUpperArm) => "l_uparm",
        (GameRigPreset::MhrCore, R::LForearm) => "l_lowarm",
        (GameRigPreset::MhrCore, R::LHand) => "l_wrist",
        (GameRigPreset::MhrCore, R::RShoulder) => "r_clavicle",
        (GameRigPreset::MhrCore, R::RUpperArm) => "r_uparm",
        (GameRigPreset::MhrCore, R::RForearm) => "r_lowarm",
        (GameRigPreset::MhrCore, R::RHand) => "r_wrist",
        (GameRigPreset::MhrCore, R::LThigh) => "l_upleg",
        (GameRigPreset::MhrCore, R::LShin) => "l_lowleg",
        (GameRigPreset::MhrCore, R::LFoot) => "l_foot",
        (GameRigPreset::MhrCore, R::LToe) => "l_ball",
        (GameRigPreset::MhrCore, R::RThigh) => "r_upleg",
        (GameRigPreset::MhrCore, R::RShin) => "r_lowleg",
        (GameRigPreset::MhrCore, R::RFoot) => "r_foot",
        (GameRigPreset::MhrCore, R::RToe) => "r_ball",
    })
}

fn infer_helper_fallback(token: &str, preset: GameRigPreset) -> &'static str {
    let left = token.starts_with("l_") || token.ends_with("_l") || token.contains("left");
    let stripped = if token.contains("uparm") || token.contains("upperarm") {
        if left { "l_uparm" } else { "r_uparm" }
    } else if token.contains("lowarm") || token.contains("forearm") || token.contains("lowerarm") {
        if left { "l_lowarm" } else { "r_lowarm" }
    } else if token.contains("wrist") {
        if left { "l_wrist" } else { "r_wrist" }
    } else if token.contains("upleg") || token.contains("thigh") {
        if left { "l_upleg" } else { "r_upleg" }
    } else if token.contains("lowleg") || token.contains("shin") || token.contains("calf") {
        if left { "l_lowleg" } else { "r_lowleg" }
    } else if token.contains("talocrural")
        || token.contains("subtalar")
        || token.contains("transversetarsal")
        || token.contains("foot")
        || token.contains("ankle")
    {
        if left { "l_foot" } else { "r_foot" }
    } else if token.contains("neck") {
        "c_neck"
    } else if token.contains("head")
        || token.contains("jaw")
        || token.contains("teeth")
        || token.contains("tongue")
        || token.contains("eye")
    {
        "c_head"
    } else {
        "root"
    };
    canonical_game_bone_name(stripped, preset).unwrap_or(match preset {
        GameRigPreset::Mixamo => "mixamorig:Hips",
        GameRigPreset::UeMannequin => "pelvis",
        GameRigPreset::MhrCore => "root",
    })
}

/// Collapse helper/twist/procedural bones into a clean game skeleton (`mixamo`, `ue_mannequin`,
/// or `mhr_core`), merging weights and re-normalizing to `max_influences` (default `4`).
pub fn reduce_weights_to_game_rig(
    bone_names: &[String],
    bone_parents: Option<&[Option<usize>]>,
    vertex_weights: &[Vec<(u32, f32)>],
    preset: GameRigPreset,
    max_influences: usize,
    min_weight: f32,
) -> (Vec<String>, Vec<Vec<(u32, f32)>>) {
    let tokens: Vec<String> = bone_names.iter().map(|n| normalize_token(n)).collect();
    let mut new_names: Vec<String> = Vec::new();
    let mut name_to_new: HashMap<String, u32> = HashMap::new();
    let mut old_to_new: Vec<u32> = Vec::with_capacity(bone_names.len());

    let mut intern = |target: &str| -> u32 {
        if let Some(&id) = name_to_new.get(target) {
            id
        } else {
            let id = new_names.len() as u32;
            new_names.push(target.to_string());
            name_to_new.insert(target.to_string(), id);
            id
        }
    };

    for i in 0..bone_names.len() {
        if let Some(canon) = canonical_game_bone_name(&tokens[i], preset) {
            old_to_new.push(intern(canon));
            continue;
        }
        // Walk parent hierarchy if provided to find nearest retained ancestor.
        let mut mapped = None;
        if let Some(parents) = bone_parents {
            let mut cur = parents.get(i).copied().flatten();
            let mut guard = 0usize;
            while let Some(p) = cur {
                if guard > bone_names.len() || p >= bone_names.len() {
                    break;
                }
                guard += 1;
                if let Some(canon) = canonical_game_bone_name(&tokens[p], preset) {
                    mapped = Some(canon);
                    break;
                }
                cur = parents.get(p).copied().flatten();
            }
        }
        let target = mapped.unwrap_or_else(|| infer_helper_fallback(&tokens[i], preset));
        old_to_new.push(intern(target));
    }

    if new_names.is_empty() {
        let root_name = match preset {
            GameRigPreset::Mixamo => "mixamorig:Hips",
            GameRigPreset::UeMannequin => "pelvis",
            GameRigPreset::MhrCore => "root",
        };
        new_names.push(root_name.to_string());
    }

    let mut out_weights: Vec<Vec<(u32, f32)>> = Vec::with_capacity(vertex_weights.len());
    for row in vertex_weights {
        let mut merged = Vec::with_capacity(row.len());
        for &(b, w) in row {
            if let Some(&nb) = old_to_new.get(b as usize) {
                add_sparse_weight(&mut merged, nb, w);
            }
        }
        out_weights.push(merged);
    }
    prune_and_normalize_weights(&mut out_weights, max_influences, min_weight, 0);
    (new_names, out_weights)
}

/// Pack per-vertex sparse weights into per-bone `BoneWeightGroup` columns, omitting empty groups.
pub fn pack_weight_groups(
    bone_names: &[String],
    vertex_weights: &[Vec<(u32, f32)>],
) -> Vec<BoneWeightGroup> {
    let mut cols: Vec<(Vec<i32>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); bone_names.len()];
    for (v_idx, row) in vertex_weights.iter().enumerate() {
        let vi = v_idx as i32;
        for &(b, w) in row {
            if w > 0.0
                && let Some(col) = cols.get_mut(b as usize)
            {
                col.0.push(vi);
                col.1.push(w);
            }
        }
    }
    bone_names
        .iter()
        .zip(cols)
        .filter(|(_, (indices, _))| !indices.is_empty())
        .map(|(name, (indices, weights))| BoneWeightGroup {
            name: name.clone(),
            indices,
            weights,
        })
        .collect()
}

fn boundary_vertices(n_verts: usize, triangles: &[[u32; 3]]) -> Vec<bool> {
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(triangles.len() * 2);
    for &[a, b, c] in triangles {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }
    let mut is_boundary = vec![false; n_verts];
    for ((u, v), count) in edge_counts {
        if count == 1 {
            if (u as usize) < n_verts {
                is_boundary[u as usize] = true;
            }
            if (v as usize) < n_verts {
                is_boundary[v as usize] = true;
            }
        }
    }
    is_boundary
}

/// Identify body vertices whose incident body triangles are all strictly enclosed beneath the
/// garment shell within `margin_m` (used to populate a `Mask` vertex group preventing poke-through).
pub fn compute_covered_body_mask(
    body_positions: &[[f32; 3]],
    body_triangles: &[[u32; 3]],
    garment_positions: &[[f32; 3]],
    garment_triangles: &[[u32; 3]],
    margin_m: f32,
) -> Result<Vec<i32>> {
    if body_positions.is_empty()
        || body_triangles.is_empty()
        || garment_positions.is_empty()
        || garment_triangles.is_empty()
    {
        return Ok(Vec::new());
    }
    let garment_bvh = TriBvh::build(garment_positions, garment_triangles)?;
    let garment_boundary = boundary_vertices(garment_positions.len(), garment_triangles);
    let body_normals = compute_vertex_normals(body_positions, body_triangles);
    let max_d2 = margin_m.max(0.001).powi(2);

    let n_body = body_positions.len();
    let mut vert_covered = vec![false; n_body];
    for i in 0..n_body {
        let p = Vec3::from_array(body_positions[i]);
        let Some(hit) = garment_bvh.nearest_filtered(p, body_normals[i], 0.1, max_d2) else {
            continue;
        };
        // Keep a safety collar around open garment borders (necklines, cuffs, hems) unmasked.
        let near_border = hit.verts.iter().enumerate().any(|(k, &gv)| {
            hit.bary[k] > 0.15
                && garment_boundary
                    .get(gv as usize)
                    .copied()
                    .unwrap_or(false)
        });
        if near_border {
            continue;
        }
        let signed = (p - hit.closest).dot(hit.normal);
        if signed <= 0.0015 {
            vert_covered[i] = true;
        }
    }

    // Only mask a vertex when every incident body triangle has all 3 corners covered,
    // guaranteeing no exposed hole appears at garment edges.
    let mut has_incident = vec![false; n_body];
    let mut all_tris_covered = vec![true; n_body];
    for &[a, b, c] in body_triangles {
        let (ua, ub, uc) = (a as usize, b as usize, c as usize);
        if ua >= n_body || ub >= n_body || uc >= n_body {
            continue;
        }
        let tri_cov = vert_covered[ua] && vert_covered[ub] && vert_covered[uc];
        for u in [ua, ub, uc] {
            has_incident[u] = true;
            if !tri_cov {
                all_tris_covered[u] = false;
            }
        }
    }

    Ok((0..n_body)
        .filter(|&i| has_incident[i] && all_tris_covered[i])
        .map(|i| i as i32)
        .collect())
}

/// Fast geometric audit detecting any body triangles poking outside a fitted garment shell.
///
/// Open garment boundary loops (necklines, sleeve cuffs, hems) are excluded automatically so
/// exposed skin emerging from a collar or cuff never triggers false positives.
pub fn check_poke_through(
    body_positions: &[[f32; 3]],
    body_triangles: &[[u32; 3]],
    garment_positions: &[[f32; 3]],
    garment_triangles: &[[u32; 3]],
    shell_thickness_m: f32,
    tolerance_m: f32,
) -> Result<PokeThroughReport> {
    let start = Instant::now();
    if body_positions.is_empty()
        || body_triangles.is_empty()
        || garment_positions.is_empty()
        || garment_triangles.is_empty()
    {
        return Ok(PokeThroughReport {
            ok: true,
            penetrating_triangles: 0,
            penetrating_vertices: 0,
            max_penetration_mm: 0.0,
            samples: Vec::new(),
            check_us: start.elapsed().as_micros() as u64,
        });
    }

    let shell = if shell_thickness_m > 0.0 {
        shell_thickness_m
    } else {
        default_poke_shell_m()
    };
    let tol = if tolerance_m >= 0.0 {
        tolerance_m
    } else {
        default_poke_tol_m()
    };
    let max_d2 = shell * shell;

    let garment_bvh = TriBvh::build(garment_positions, garment_triangles)?;
    let garment_boundary = boundary_vertices(garment_positions.len(), garment_triangles);
    let body_normals = compute_vertex_normals(body_positions, body_triangles);

    let mut garment_aabb = Aabb::EMPTY;
    for &gp in garment_positions {
        garment_aabb.grow_point(Vec3::from_array(gp));
    }
    garment_aabb.min -= Vec3::splat(shell);
    garment_aabb.max += Vec3::splat(shell);

    let n_body = body_positions.len();
    let mut bad_verts: HashSet<usize> = HashSet::new();
    let mut samples: Vec<PokeThroughSample> = Vec::new();
    let mut max_pen_mm = 0.0_f32;

    for (t_idx, &[i0, i1, i2]) in body_triangles.iter().enumerate() {
        let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
        if u0 >= n_body || u1 >= n_body || u2 >= n_body {
            continue;
        }
        let a = Vec3::from_array(body_positions[u0]);
        let b = Vec3::from_array(body_positions[u1]);
        let c = Vec3::from_array(body_positions[u2]);
        let centroid = (a + b + c) * (1.0 / 3.0);
        if centroid.x < garment_aabb.min.x
            || centroid.x > garment_aabb.max.x
            || centroid.y < garment_aabb.min.y
            || centroid.y > garment_aabb.max.y
            || centroid.z < garment_aabb.min.z
            || centroid.z > garment_aabb.max.z
        {
            continue;
        }
        let fn_raw = (b - a).cross(c - a);
        let tri_n = if fn_raw.length_squared() > 1e-16 {
            Some(fn_raw.normalize())
        } else {
            body_normals[u0]
        };

        let mut worst_sample: Option<(f32, usize, Vec3)> = None;
        for (pt, vn, v_opt) in [
            (centroid, tri_n, None),
            (a, body_normals[u0].or(tri_n), Some(u0)),
            (b, body_normals[u1].or(tri_n), Some(u1)),
            (c, body_normals[u2].or(tri_n), Some(u2)),
        ] {
            let Some(hit) = garment_bvh.nearest_filtered(pt, vn, 0.25, max_d2) else {
                continue;
            };
            // Ignore points clamped onto an open garment boundary edge (cuff/collar opening).
            let on_open_border = hit.verts.iter().enumerate().any(|(k, &gv)| {
                hit.bary[k] > 0.05
                    && garment_boundary
                        .get(gv as usize)
                        .copied()
                        .unwrap_or(false)
            });
            if on_open_border {
                continue;
            }
            let delta = pt - hit.closest;
            let signed_outward = delta.dot(hit.normal);
            let tangential = (delta - hit.normal * signed_outward).length();
            if signed_outward > tol && signed_outward <= shell && tangential <= 0.004 {
                if let Some(vi) = v_opt {
                    bad_verts.insert(vi);
                }
                let pen_mm = signed_outward * 1000.0;
                if worst_sample.is_none_or(|(w, _, _)| pen_mm > w) {
                    worst_sample = Some((pen_mm, hit.orig_idx, pt));
                }
            }
        }

        if let Some((pen_mm, g_tri, pos)) = worst_sample {
            max_pen_mm = max_pen_mm.max(pen_mm);
            samples.push(PokeThroughSample {
                body_triangle: t_idx,
                garment_triangle: g_tri,
                penetration_mm: pen_mm,
                position: pos.to_array(),
            });
        }
    }

    samples.sort_by(|a, b| b.penetration_mm.total_cmp(&a.penetration_mm));
    let penetrating_triangles = samples.len();
    if samples.len() > 16 {
        samples.truncate(16);
    }

    Ok(PokeThroughReport {
        ok: penetrating_triangles == 0,
        penetrating_triangles,
        penetrating_vertices: bad_verts.len(),
        max_penetration_mm: max_pen_mm,
        samples,
        check_us: start.elapsed().as_micros() as u64,
    })
}

/// Transfer skinning weights from a rigged source body mesh onto a target garment or accessory mesh.
#[allow(clippy::too_many_arguments)]
pub fn transfer_weights(
    source_positions: &[[f32; 3]],
    source_triangles: &[[u32; 3]],
    source_bone_names: &[String],
    source_bone_parents: Option<&[Option<usize>]>,
    source_weights: &[Vec<(u32, f32)>],
    target_positions: &[[f32; 3]],
    target_triangles: &[[u32; 3]],
    opts: &WeightTransferOptions,
) -> Result<WeightTransferOutput> {
    let start = Instant::now();
    ensure!(
        !source_positions.is_empty() && !source_triangles.is_empty(),
        "source mesh must have vertices and triangles"
    );
    ensure!(
        !source_bone_names.is_empty(),
        "source mesh has no bone vertex groups to transfer"
    );
    ensure!(
        source_weights.len() == source_positions.len(),
        "source_weights length ({}) must match source_positions ({})",
        source_weights.len(),
        source_positions.len()
    );
    ensure!(
        !target_positions.is_empty(),
        "target mesh must contain at least one vertex"
    );
    ensure!(
        opts.max_influences >= 1,
        "max_influences must be at least 1"
    );

    let n_bones = source_bone_names.len();
    let n_target = target_positions.len();

    // Fast path when explicit `single_bone` is requested in `SingleBone` mode.
    if opts.mode == TransferMode::SingleBone
        && let Some(explicit_name) = &opts.single_bone
    {
        let bone_idx = source_bone_names
            .iter()
            .position(|b| b == explicit_name)
            .ok_or_else(|| anyhow::anyhow!("single_bone `{explicit_name}` not found"))?
            as u32;
        let mut vertex_weights = vec![vec![(bone_idx, 1.0_f32)]; n_target];
        let mut bone_names = source_bone_names.to_vec();
        if let Some(preset) = opts.reduce_to {
            (bone_names, vertex_weights) = reduce_weights_to_game_rig(
                &bone_names,
                source_bone_parents,
                &vertex_weights,
                preset,
                opts.max_influences,
                opts.min_weight,
            );
        }
        let groups = pack_weight_groups(&bone_names, &vertex_weights);
        let covered_body_vertices = if opts.mask_covered_body {
            compute_covered_body_mask(
                source_positions,
                source_triangles,
                target_positions,
                target_triangles,
                opts.mask_margin_m,
            )?
        } else {
            Vec::new()
        };
        return Ok(WeightTransferOutput {
            bone_names,
            vertex_weights,
            groups,
            island_count: 1,
            fallback_vertices: 0,
            max_projection_distance_m: 0.0,
            covered_body_vertices,
            transfer_us: start.elapsed().as_micros() as u64,
        });
    }

    let bvh = TriBvh::build(source_positions, source_triangles)?;
    let target_normals = compute_vertex_normals(target_positions, target_triangles);

    let mut projected: Vec<Vec<(u32, f32)>> = Vec::with_capacity(n_target);
    let mut fallback_vertices = 0usize;
    let mut max_d2 = 0.0_f32;

    for (vi, &pos) in target_positions.iter().enumerate() {
        let p = Vec3::from_array(pos);
        let nt = target_normals[vi];
        let hit = match bvh.nearest_filtered(p, nt, opts.min_normal_dot, f32::INFINITY) {
            Some(h) => h,
            None => {
                fallback_vertices += 1;
                bvh.nearest_filtered(p, None, -2.0, f32::INFINITY)
                    .ok_or_else(|| anyhow::anyhow!("BVH projection found no source triangle"))?
            }
        };
        max_d2 = max_d2.max(hit.dist_sq);

        let mut row = Vec::with_capacity(8);
        for (corner, &sv) in hit.verts.iter().enumerate() {
            let bc = hit.bary[corner];
            if bc <= 1e-7 {
                continue;
            }
            if let Some(src_row) = source_weights.get(sv as usize) {
                for &(bone, wt) in src_row {
                    if (bone as usize) < n_bones {
                        add_sparse_weight(&mut row, bone, wt * bc);
                    }
                }
            }
        }
        projected.push(row);
    }

    let adj = build_adjacency(n_target, target_triangles);
    let mut island_count = 1usize;

    match opts.mode {
        TransferMode::Smooth => {
            laplacian_smooth_weights(&mut projected, &adj, opts.smooth_iters, opts.smooth_alpha);
        }
        TransferMode::RigidIslands => {
            let islands = connected_islands(n_target, &adj);
            island_count = islands.len();
            let mut totals = vec![0.0_f32; n_bones];
            for comp in islands {
                totals.fill(0.0);
                for &v in &comp {
                    for &(b, w) in &projected[v] {
                        if let Some(slot) = totals.get_mut(b as usize) {
                            *slot += w;
                        }
                    }
                }
                let dominant = totals
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                    .map(|(idx, _)| idx as u32)
                    .unwrap_or(0);
                for v in comp {
                    projected[v].clear();
                    projected[v].push((dominant, 1.0));
                }
            }
        }
        TransferMode::SingleBone => {
            let mut totals = vec![0.0_f32; n_bones];
            for row in &projected {
                for &(b, w) in row {
                    if let Some(slot) = totals.get_mut(b as usize) {
                        *slot += w;
                    }
                }
            }
            let dominant = totals
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(idx, _)| idx as u32)
                .unwrap_or(0);
            for row in &mut projected {
                row.clear();
                row.push((dominant, 1.0));
            }
        }
    }

    prune_and_normalize_weights(&mut projected, opts.max_influences, opts.min_weight, 0);

    let (bone_names, vertex_weights) = if let Some(preset) = opts.reduce_to {
        reduce_weights_to_game_rig(
            source_bone_names,
            source_bone_parents,
            &projected,
            preset,
            opts.max_influences,
            opts.min_weight,
        )
    } else {
        (source_bone_names.to_vec(), projected)
    };

    let groups = pack_weight_groups(&bone_names, &vertex_weights);
    let covered_body_vertices = if opts.mask_covered_body {
        compute_covered_body_mask(
            source_positions,
            source_triangles,
            target_positions,
            target_triangles,
            opts.mask_margin_m,
        )?
    } else {
        Vec::new()
    };

    Ok(WeightTransferOutput {
        bone_names,
        vertex_weights,
        groups,
        island_count,
        fallback_vertices,
        max_projection_distance_m: max_d2.sqrt(),
        covered_body_vertices,
        transfer_us: start.elapsed().as_micros() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a closed cylinder along Z centered at `(cx, cy)` with outward surface normals.
    fn make_cylinder(
        cx: f32,
        cy: f32,
        z0: f32,
        z1: f32,
        radius: f32,
        radial_segs: usize,
        height_segs: usize,
    ) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let mut pos = Vec::with_capacity(radial_segs * (height_segs + 1));
        let mut tris = Vec::with_capacity(radial_segs * height_segs * 2);
        for h in 0..=height_segs {
            let z = z0 + (z1 - z0) * (h as f32 / height_segs as f32);
            for r in 0..radial_segs {
                let a = (r as f32 / radial_segs as f32) * std::f32::consts::TAU;
                pos.push([cx + radius * a.cos(), cy + radius * a.sin(), z]);
            }
        }
        for h in 0..height_segs {
            for r in 0..radial_segs {
                let next_r = (r + 1) % radial_segs;
                let i0 = (h * radial_segs + r) as u32;
                let i1 = (h * radial_segs + next_r) as u32;
                let i2 = ((h + 1) * radial_segs + next_r) as u32;
                let i3 = ((h + 1) * radial_segs + r) as u32;
                // Counter-clockwise from outside -> outward normal (+cos a, +sin a, 0).
                tris.push([i0, i1, i2]);
                tris.push([i0, i2, i3]);
            }
        }
        (pos, tris)
    }

    fn append_mesh(
        dst_pos: &mut Vec<[f32; 3]>,
        dst_tris: &mut Vec<[u32; 3]>,
        src_pos: &[[f32; 3]],
        src_tris: &[[u32; 3]],
    ) -> std::ops::Range<usize> {
        let base = dst_pos.len();
        dst_pos.extend_from_slice(src_pos);
        let off = base as u32;
        for &[a, b, c] in src_tris {
            dst_tris.push([a + off, b + off, c + off]);
        }
        base..dst_pos.len()
    }

    #[test]
    fn sleeve_3mm_from_ribcage_receives_100_percent_arm_weights_zero_chest() {
        // Ribcage cylinder centered at (0, 0) with radius 0.160 m -> right wall at x = +0.160 m (+X outward normal).
        // Upper arm cylinder centered at (+0.203, 0) with radius 0.035 m -> medial arm skin at x = +0.168 m (-X outward normal).
        // Garment sleeve centered at (+0.203, 0) with radius 0.040 m -> medial sleeve at x = +0.163 m (-X outward normal):
        //   - Distance to ribcage wall (x = 0.160): ONLY 3.0 mm! (opposing normal: dot = -1.0)
        //   - Distance to arm skin     (x = 0.168): 5.0 mm!       (compatible normal: dot = +1.0)
        // Naive Euclidean closest-point picks ribcage (3 mm < 5 mm -> chest bleed!).
        // Normal-filtered barycentric projection must reject the ribcage and assign 100% arm, 0% chest!
        let mut body_pos = Vec::new();
        let mut body_tris = Vec::new();
        let (chest_p, chest_t) = make_cylinder(0.0, 0.0, 0.9, 1.4, 0.160, 32, 8);
        let chest_range = append_mesh(&mut body_pos, &mut body_tris, &chest_p, &chest_t);
        let (arm_p, arm_t) = make_cylinder(0.203, 0.0, 0.95, 1.35, 0.035, 24, 8);
        let arm_range = append_mesh(&mut body_pos, &mut body_tris, &arm_p, &arm_t);

        let bone_names = vec!["c_spine2".to_string(), "l_uparm".to_string()];
        let mut body_weights = vec![Vec::new(); body_pos.len()];
        for w in &mut body_weights[chest_range] {
            w.push((0, 1.0)); // 100% chest
        }
        for w in &mut body_weights[arm_range] {
            w.push((1, 1.0)); // 100% arm
        }

        let (sleeve_pos, sleeve_tris) = make_cylinder(0.203, 0.0, 1.00, 1.30, 0.040, 24, 6);
        let out = transfer_weights(
            &body_pos,
            &body_tris,
            &bone_names,
            None,
            &body_weights,
            &sleeve_pos,
            &sleeve_tris,
            &WeightTransferOptions::default(),
        )
        .unwrap();

        assert_eq!(out.fallback_vertices, 0);
        for (vi, row) in out.vertex_weights.iter().enumerate() {
            let chest_w: f32 = row.iter().filter(|(b, _)| *b == 0).map(|(_, w)| *w).sum();
            let arm_w: f32 = row.iter().filter(|(b, _)| *b == 1).map(|(_, w)| *w).sum();
            assert!(
                chest_w == 0.0 && (arm_w - 1.0).abs() < 1e-6,
                "sleeve vertex {vi} at {:?} bled onto chest: chest={chest_w}, arm={arm_w}",
                sleeve_pos[vi]
            );
        }
    }

    #[test]
    fn rigid_islands_bind_each_hardware_island_100_percent_to_single_bone() {
        // Forearm->wrist cylinder weighted smoothly from forearm (z=1.25) to wrist (z=1.00).
        let (arm_pos, arm_tris) = make_cylinder(0.35, 0.0, 1.00, 1.30, 0.032, 20, 12);
        let bone_names = vec![
            "l_uparm".to_string(),
            "l_lowarm".to_string(),
            "l_wrist".to_string(),
        ];
        let body_weights: Vec<Vec<(u32, f32)>> = arm_pos
            .iter()
            .map(|p| {
                let t = ((p[2] - 1.00) / 0.30).clamp(0.0, 1.0);
                // Smooth gradient spanning wrist -> forearm -> upper arm across the joint.
                if t > 0.7 {
                    vec![(0, (t - 0.7) / 0.3), (1, 1.0 - (t - 0.7) / 0.3)]
                } else {
                    vec![(1, t / 0.7), (2, 1.0 - t / 0.7)]
                }
            })
            .collect();

        // Target mesh with 2 disconnected rigid islands straddling blended weight zones:
        // Island 1: metal wrist cuff spanning z = 1.01..1.11 (straddles wrist/forearm blend!)
        // Island 2: forearm buckle spanning z = 1.15..1.25 (straddles forearm/uparm blend!)
        let mut hw_pos = Vec::new();
        let mut hw_tris = Vec::new();
        let (cuff_p, cuff_t) = make_cylinder(0.35, 0.0, 1.01, 1.11, 0.036, 16, 4);
        let cuff_range = append_mesh(&mut hw_pos, &mut hw_tris, &cuff_p, &cuff_t);
        let (buckle_p, buckle_t) = make_cylinder(0.35, 0.0, 1.15, 1.25, 0.036, 16, 4);
        let buckle_range = append_mesh(&mut hw_pos, &mut hw_tris, &buckle_p, &buckle_t);

        let opts = WeightTransferOptions {
            mode: TransferMode::RigidIslands,
            ..Default::default()
        };
        let out = transfer_weights(
            &arm_pos,
            &arm_tris,
            &bone_names,
            None,
            &body_weights,
            &hw_pos,
            &hw_tris,
            &opts,
        )
        .unwrap();

        assert_eq!(out.island_count, 2);
        let cuff_bone = out.vertex_weights[cuff_range.start][0].0;
        let buckle_bone = out.vertex_weights[buckle_range.start][0].0;
        assert_eq!(cuff_bone, 2, "wrist cuff should bind 100% to l_wrist");
        assert_eq!(buckle_bone, 1, "forearm buckle should bind 100% to l_lowarm");

        for vi in cuff_range {
            assert_eq!(out.vertex_weights[vi], vec![(cuff_bone, 1.0)]);
        }
        for vi in buckle_range {
            assert_eq!(out.vertex_weights[vi], vec![(buckle_bone, 1.0)]);
        }
    }

    #[test]
    fn transfers_20k_triangle_garment_under_25ms_with_strict_4_influences() {
        // Source body: 100 x 100 = 20,000 triangles with 6 overlapping bone influences per vertex!
        let (body_pos, body_tris) = make_cylinder(0.0, 0.0, 0.0, 1.7, 0.16, 100, 100);
        assert_eq!(body_tris.len(), 20_000);
        let bone_names: Vec<String> = [
            "root",
            "c_spine0",
            "c_spine1",
            "c_spine2",
            "c_spine3",
            "c_neck",
        ]
        .into_iter()
        .map(ToString::to_string)
        .collect();
        let body_weights: Vec<Vec<(u32, f32)>> = body_pos
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let z = p[2] / 1.7;
                // Deliberately 6 influences per source vertex + tiny dust weight.
                vec![
                    (0, (1.0 - z).max(0.05)),
                    (1, 0.45),
                    (2, 0.35 + 0.1 * ((i % 7) as f32)),
                    (3, 0.28),
                    (4, z.max(0.08)),
                    (5, 1e-6),
                ]
            })
            .collect();

        // Target garment: 100 x 100 = 20,000 triangles!
        let (garment_pos, garment_tris) = make_cylinder(0.0, 0.0, 0.05, 1.65, 0.166, 100, 100);
        assert_eq!(garment_tris.len(), 20_000);

        let out = transfer_weights(
            &body_pos,
            &body_tris,
            &bone_names,
            None,
            &body_weights,
            &garment_pos,
            &garment_tris,
            &WeightTransferOptions::default(),
        )
        .unwrap();

        for (vi, row) in out.vertex_weights.iter().enumerate() {
            assert!(
                !row.is_empty() && row.len() <= 4,
                "vertex {vi} has {} influences (expected 1..=4)",
                row.len()
            );
            let sum: f32 = row.iter().map(|(_, w)| *w).sum();
            assert!(
                (sum - 1.0).abs() <= 1e-6,
                "vertex {vi} weights sum to {sum} (expected 1.0 ± 1e-6)"
            );
            for &(_, w) in row {
                assert!(w >= DEFAULT_MIN_WEIGHT, "dust weight {w} survived pruning");
            }
        }

        // In release builds this runs in ~3-6 ms; allow generous headroom only when compiled unoptimized.
        let budget_us = if cfg!(debug_assertions) {
            150_000
        } else {
            25_000
        };
        assert!(
            out.transfer_us < budget_us,
            "20K-tri weight transfer took {} us (budget {} us)",
            out.transfer_us,
            budget_us
        );
    }

    #[test]
    fn game_rig_reducer_collapses_mhr_helpers_and_audit_catches_poke_through() {
        let mhr_bones = vec![
            "body_world".to_string(),
            "root".to_string(),
            "l_lowarm".to_string(),
            "l_lowarm_twist1_proc".to_string(),
            "l_lowarm_twist4_proc".to_string(),
            "l_wrist_twist".to_string(),
            "l_wrist".to_string(),
            "l_index1".to_string(),
            "l_index_null".to_string(),
        ];
        let parents = vec![
            None,
            Some(0),
            Some(1),
            Some(2),
            Some(2),
            Some(2),
            Some(5),
            Some(6),
            Some(7),
        ];
        let weights = vec![
            vec![(0, 0.2), (1, 0.8)],
            vec![(2, 0.25), (3, 0.25), (4, 0.25), (5, 0.15), (6, 0.10)],
            vec![(7, 0.7), (8, 0.3)],
        ];

        let (ue_bones, ue_weights) = reduce_weights_to_game_rig(
            &mhr_bones,
            Some(&parents),
            &weights,
            GameRigPreset::UeMannequin,
            4,
            1e-4,
        );
        assert!(ue_bones.contains(&"pelvis".to_string()));
        assert!(ue_bones.contains(&"lowerarm_l".to_string()));
        assert!(ue_bones.contains(&"hand_l".to_string()));
        assert!(ue_bones.contains(&"index_01_l".to_string()));
        assert_eq!(ue_bones.len(), 4);
        for row in &ue_weights {
            let s: f32 = row.iter().map(|(_, w)| *w).sum();
            assert!((s - 1.0).abs() < 1e-6);
        }

        // Covered body masking + poke-through check:
        // Body cylinder z = 0.5..1.5, r = 0.15; garment z = 0.8..1.2, r = 0.155 (clean fit, 0 poke-through, neck/legs stick out of open top/bottom!).
        let (mut body_pos, body_tris) = make_cylinder(0.0, 0.0, 0.5, 1.5, 0.150, 24, 20);
        let (garment_pos, garment_tris) = make_cylinder(0.0, 0.0, 0.8, 1.2, 0.155, 24, 10);

        let masked = compute_covered_body_mask(
            &body_pos,
            &body_tris,
            &garment_pos,
            &garment_tris,
            0.012,
        )
        .unwrap();
        assert!(
            !masked.is_empty() && masked.len() < body_pos.len(),
            "covered mask should include interior torso vertices without masking exposed ends: {}",
            masked.len()
        );

        let clean_report = check_poke_through(
            &body_pos,
            &body_tris,
            &garment_pos,
            &garment_tris,
            0.025,
            0.0005,
        )
        .unwrap();
        assert!(
            clean_report.ok && clean_report.penetrating_triangles == 0,
            "clean garment with open collar/hem must report 0 poke-through: {clean_report:?}"
        );

        // Bulge one mid-torso vertex 8 mm outward (to r = 0.158 > garment 0.155 -> +3 mm poke-through!).
        for p in &mut body_pos {
            if (p[2] - 1.0).abs() < 0.03 && p[0] > 0.14 {
                p[0] = 0.158;
            }
        }
        let poke_report = check_poke_through(
            &body_pos,
            &body_tris,
            &garment_pos,
            &garment_tris,
            0.025,
            0.0005,
        )
        .unwrap();
        assert!(!poke_report.ok);
        assert!(poke_report.penetrating_triangles > 0);
        assert!(poke_report.max_penetration_mm > 2.0);
    }

    #[test]
    fn transfer_accepts_more_than_32_influences() {
        let bone_names: Vec<String> = (0..40).map(|i| format!("bone_{i}")).collect();
        let row: Vec<(u32, f32)> = (0..40).map(|i| (i, 1.0 / 40.0)).collect();
        let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let triangles = vec![[0, 1, 2]];
        let weights = vec![row; 3];
        let opts = WeightTransferOptions {
            max_influences: 40,
            min_weight: 0.0,
            smooth_iters: 0,
            ..Default::default()
        };
        let out = transfer_weights(
            &positions,
            &triangles,
            &bone_names,
            None,
            &weights,
            &positions,
            &triangles,
            &opts,
        )
        .unwrap();
        assert_eq!(out.vertex_weights[0].len(), 40);
        let sum: f32 = out.vertex_weights[0].iter().map(|(_, w)| *w).sum();
        assert!((sum - 1.0).abs() < 1e-5, "weight sum {sum}");
    }
}