//! Shrinkwrap (Nearest Surface Point / On Surface) GPU evaluator.
//!
//! Evaluates the Blender Shrinkwrap modifier's default wrap method and mode on the
//! mesh's vertex positions against a target triangle soup in mesh-local space,
//! accelerating exact nearest-point queries with a static BVH.

use crate::{Mesh, Pass};
use anyhow::{Result, bail};

const LEAF_SIZE: usize = 4;
const HEADER_WORDS: usize = 4;
const TRI_WORDS: usize = 9;
const NODE_WORDS: usize = 8;
const INTERNAL_FLAG: u32 = 0x8000_0000;

#[derive(Clone, Copy)]
struct Node {
    min: [f32; 3],
    max: [f32; 3],
    a: u32,
    b: u32,
}

/// Build the single-pass shrinkwrap evaluation against `triangles`.
///
/// Output coordinates are `nearest_vertex + offset * direction` following Blender's
/// On Surface snap rule: the vertex keeps `offset` distance from the hit along the
/// line from the hit toward its original position (with Blender's normal blend near
/// the surface). With `offset == 0` the output is the exact nearest surface point.
pub(crate) fn build(mesh: &Mesh, triangles: &[[[f32; 3]; 3]], offset: f32) -> Result<Pass> {
    if triangles.is_empty() {
        bail!("shrink: target has no triangles");
    }
    if !offset.is_finite() {
        bail!("shrink: offset must be finite");
    }
    for (ti, tri) in triangles.iter().enumerate() {
        for (vi, p) in tri.iter().enumerate() {
            if !p.iter().all(|c| c.is_finite()) {
                bail!("shrink: target triangle {ti} vertex {vi} is not finite");
            }
        }
    }

    let tri_count = triangles.len();
    if tri_count > u32::MAX as usize {
        bail!("shrink: too many target triangles");
    }
    let max_nodes = tri_count
        .checked_mul(2)
        .and_then(|n| n.checked_sub(1))
        .ok_or_else(|| anyhow::anyhow!("shrink: target triangle count overflow"))?;
    if max_nodes >= INTERNAL_FLAG as usize {
        bail!("shrink: too many BVH nodes");
    }
    let tri_words = tri_count
        .checked_mul(TRI_WORDS)
        .ok_or_else(|| anyhow::anyhow!("shrink: target triangle data overflow"))?;
    let node_words = max_nodes
        .checked_mul(NODE_WORDS)
        .ok_or_else(|| anyhow::anyhow!("shrink: BVH data overflow"))?;
    let total_words = HEADER_WORDS
        .checked_add(tri_words)
        .and_then(|n| n.checked_add(node_words))
        .ok_or_else(|| anyhow::anyhow!("shrink: BVH data overflow"))?;
    if total_words > u32::MAX as usize {
        bail!("shrink: BVH data exceeds u32 addressing");
    }

    let mut centroids = Vec::with_capacity(tri_count);
    for tri in triangles {
        let mut c = [0.0f32; 3];
        for k in 0..3 {
            c[k] = tri[0][k] / 3.0 + tri[1][k] / 3.0 + tri[2][k] / 3.0;
        }
        centroids.push(c);
    }

    let mut order: Vec<u32> = (0..tri_count as u32).collect();
    let mut nodes: Vec<Node> = Vec::with_capacity(max_nodes.min(1 << 20));
    build_node(&mut order, 0, triangles, &centroids, &mut nodes)?;

    let mut data = Vec::with_capacity(HEADER_WORDS + tri_words + nodes.len() * NODE_WORDS);
    data.push(tri_count as u32);
    data.push(nodes.len() as u32);
    data.push(offset.to_bits());
    data.push(0);

    for &ti in &order {
        for p in triangles[ti as usize] {
            for c in p {
                data.push(c.to_bits());
            }
        }
    }
    for node in &nodes {
        for c in node.min {
            data.push(c.to_bits());
        }
        for c in node.max {
            data.push(c.to_bits());
        }
        data.push(node.a);
        data.push(node.b);
    }

    Ok(Pass {
        shader: concat!(include_str!("shrink.wgsl"), "\nfn ambiguous_hit() {}"),
        data,
        count: mesh.positions.len(),
        repeats: 1,
    })
}

pub(super) const STREAM: &str = concat!(
    include_str!("shrink.wgsl"),
    r#"
@group(0) @binding(4) var<storage,read_write> ambiguous:atomic<u32>;
fn ambiguous_hit(){ atomicStore(&ambiguous,1u); }
"#
);

/// Append a single initial-to-current target transform after the static BVH.
pub(super) fn add_transform(pass: &mut Pass) -> Result<u64> {
    pass.shader = STREAM;
    let start = pass.data.len();
    u32::try_from(start + 16)?;
    pass.data[3] = start as u32;
    pass.data
        .extend(glam::Mat4::IDENTITY.to_cols_array().map(f32::to_bits));
    Ok(4 * start as u64)
}

fn build_node(
    order: &mut [u32],
    start: usize,
    triangles: &[[[f32; 3]; 3]],
    centroids: &[[f32; 3]],
    nodes: &mut Vec<Node>,
) -> Result<u32> {
    let node_index = nodes.len();
    if node_index >= INTERNAL_FLAG as usize {
        bail!("shrink: too many BVH nodes");
    }
    nodes.push(Node {
        min: [0.0; 3],
        max: [0.0; 3],
        a: 0,
        b: 0,
    });

    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for &ti in order.iter() {
        for p in triangles[ti as usize] {
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
    }

    let len = order.len();
    if len <= LEAF_SIZE {
        nodes[node_index] = Node {
            min: mn,
            max: mx,
            a: start as u32,
            b: len as u32,
        };
        return Ok(node_index as u32);
    }

    let mut cmn = [f32::INFINITY; 3];
    let mut cmx = [f32::NEG_INFINITY; 3];
    for &ti in order.iter() {
        let c = centroids[ti as usize];
        for k in 0..3 {
            cmn[k] = cmn[k].min(c[k]);
            cmx[k] = cmx[k].max(c[k]);
        }
    }
    let mut axis = 0usize;
    let mut best_extent = cmx[0] - cmn[0];
    for k in 1..3 {
        let extent = cmx[k] - cmn[k];
        if extent > best_extent {
            best_extent = extent;
            axis = k;
        }
    }

    order.sort_unstable_by(|&a, &b| {
        centroids[a as usize][axis]
            .total_cmp(&centroids[b as usize][axis])
            .then_with(|| a.cmp(&b))
    });

    let mid = len / 2;
    let (left_order, right_order) = order.split_at_mut(mid);
    let left = build_node(left_order, start, triangles, centroids, nodes)?;
    let right = build_node(right_order, start + mid, triangles, centroids, nodes)?;

    nodes[node_index] = Node {
        min: mn,
        max: mx,
        a: left,
        b: right | INTERNAL_FLAG,
    };
    Ok(node_index as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_mesh() -> Mesh {
        Mesh {
            positions: Vec::new(),
            faces: Vec::new(),
            edges: Vec::new(),
        }
    }

    fn mesh_with_verts(n: usize) -> Mesh {
        let mut mesh = empty_mesh();
        mesh.positions = vec![[0.0, 0.0, 0.0]; n];
        mesh
    }

    fn tri_plane() -> [[[f32; 3]; 3]; 1] {
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]
    }

    fn cube_tris() -> Vec<[[f32; 3]; 3]> {
        let v = [
            [-1.0f32, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ];
        let f = [
            [0, 3, 2],
            [0, 2, 1],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ];
        f.iter().map(|t| [v[t[0]], v[t[1]], v[t[2]]]).collect()
    }

    fn grid_tris(n: usize) -> Vec<[[f32; 3]; 3]> {
        let mut out = Vec::new();
        let h = 1.0f32 / n as f32;
        for y in 0..n {
            for x in 0..n {
                let x0 = x as f32 * h;
                let y0 = y as f32 * h;
                let z = ((x * 7 + y * 13) % 5) as f32 * 0.03;
                let p00 = [x0, y0, z];
                let p10 = [x0 + h, y0, z];
                let p01 = [x0, y0 + h, z];
                let p11 = [x0 + h, y0 + h, z];
                out.push([p00, p10, p11]);
                out.push([p00, p11, p01]);
            }
        }
        out
    }

    // Direct port of the WGSL evaluator reading the packed pass data.
    fn packed_eval(data: &[u32], p: [f32; 3]) -> [f32; 3] {
        let rf = |k: usize| f32::from_bits(data[k]);
        let ru = |k: usize| data[k];
        let tri_count = ru(0) as usize;
        let first_node_base = 4 + 9 * tri_count;
        let goal = rf(2);

        let closest = |q: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]| -> [f32; 3] {
            let sub = |u: [f32; 3], v: [f32; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
            let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
            let ab = sub(b, a);
            let ac = sub(c, a);
            let ap = sub(q, a);
            let d1 = dot(ab, ap);
            let d2 = dot(ac, ap);
            if d1 <= 0.0 && d2 <= 0.0 {
                return a;
            }
            let bp = sub(q, b);
            let d3 = dot(ab, bp);
            let d4 = dot(ac, bp);
            if d3 >= 0.0 && d4 <= d3 {
                return b;
            }
            let vc = d1 * d4 - d3 * d2;
            if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
                let ab_sq = d1 - d3;
                if ab_sq == 0.0 {
                    return a;
                }
                let v = d1 / ab_sq;
                return [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
            }
            let cp = sub(q, c);
            let d5 = dot(ab, cp);
            let d6 = dot(ac, cp);
            if d6 >= 0.0 && d5 <= d6 {
                return c;
            }
            let vb = d5 * d2 - d1 * d6;
            if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
                let ac_sq = d2 - d6;
                if ac_sq == 0.0 {
                    return a;
                }
                let w = d2 / ac_sq;
                return [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
            }
            let va = d3 * d6 - d5 * d4;
            if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
                let bc_sq = (d4 - d3) + (d5 - d6);
                if bc_sq == 0.0 {
                    return b;
                }
                let w = (d4 - d3) / bc_sq;
                return [
                    b[0] + (c[0] - b[0]) * w,
                    b[1] + (c[1] - b[1]) * w,
                    b[2] + (c[2] - b[2]) * w,
                ];
            }
            let denom = 1.0 / (va + vb + vc);
            let v = vb * denom;
            let w = vc * denom;
            [
                a[0] + ab[0] * v + ac[0] * w,
                a[1] + ab[1] * v + ac[1] * w,
                a[2] + ab[2] * v + ac[2] * w,
            ]
        };
        let normal = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| -> [f32; 3] {
            let n1 = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            let n2 = [b[0] - c[0], b[1] - c[1], b[2] - c[2]];
            let n = [
                n1[1] * n2[2] - n1[2] * n2[1],
                n1[2] * n2[0] - n1[0] * n2[2],
                n1[0] * n2[1] - n1[1] * n2[0],
            ];
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if l > 0.0 {
                [n[0] / l, n[1] / l, n[2] / l]
            } else {
                [0.0; 3]
            }
        };
        let box_d2 = |mn: [f32; 3], mx: [f32; 3]| -> f32 {
            let mut d = 0.0f32;
            for k in 0..3 {
                let q = (mn[k] - p[k]).max(p[k] - mx[k]).max(0.0);
                d += q * q;
            }
            d
        };

        let mut best_d2 = f32::MAX;
        let mut best_idx = u32::MAX;
        let mut best_hit = [0.0f32; 3];
        let mut best_no = [0.0f32; 3];
        let mut stack = vec![0u32];
        let mut depth_max = 1usize;
        while let Some(ni) = stack.pop() {
            let nb = first_node_base + 8 * ni as usize;
            let mn = [rf(nb), rf(nb + 1), rf(nb + 2)];
            let mx = [rf(nb + 3), rf(nb + 4), rf(nb + 5)];
            let a = ru(nb + 6);
            let b = ru(nb + 7);
            if box_d2(mn, mx) > best_d2 * 1.00001 + 1.0e-12 {
                continue;
            }
            if (b & INTERNAL_FLAG) != 0 {
                let left = a;
                let right = b & !INTERNAL_FLAG;
                let lb = first_node_base + 8 * left as usize;
                let rb = first_node_base + 8 * right as usize;
                let lmn = [rf(lb), rf(lb + 1), rf(lb + 2)];
                let lmx = [rf(lb + 3), rf(lb + 4), rf(lb + 5)];
                let rmn = [rf(rb), rf(rb + 1), rf(rb + 2)];
                let rmx = [rf(rb + 3), rf(rb + 4), rf(rb + 5)];
                let dl = box_d2(lmn, lmx);
                let dr = box_d2(rmn, rmx);
                if dl <= dr {
                    stack.push(right);
                    stack.push(left);
                } else {
                    stack.push(left);
                    stack.push(right);
                }
                depth_max = depth_max.max(stack.len());
            } else {
                for t in a..a + b {
                    let tb = 4 + 9 * t as usize;
                    let ta = [rf(tb), rf(tb + 1), rf(tb + 2)];
                    let tbb = [rf(tb + 3), rf(tb + 4), rf(tb + 5)];
                    let tc = [rf(tb + 6), rf(tb + 7), rf(tb + 8)];
                    let q = closest(p, ta, tbb, tc);
                    let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
                    if d2 < best_d2 || (d2 == best_d2 && t < best_idx) {
                        best_d2 = d2;
                        best_idx = t;
                        best_hit = q;
                        best_no = normal(ta, tbb, tc);
                    }
                }
            }
        }
        assert!(
            depth_max <= 64,
            "BVH stack depth {depth_max} exceeds WGSL stack"
        );
        assert_ne!(best_idx, u32::MAX);

        if goal == 0.0 {
            return best_hit;
        }
        let delta0 = [p[0] - best_hit[0], p[1] - best_hit[1], p[2] - best_hit[2]];
        let dist = (delta0[0] * delta0[0] + delta0[1] * delta0[1] + delta0[2] * delta0[2]).sqrt();
        if dist < f32::EPSILON {
            return best_hit;
        }
        let dot = delta0[0] * best_no[0] + delta0[1] * best_no[1] + delta0[2] * best_no[2];
        let forcesign = if dot < 0.0 { -1.0f32 } else { 1.0f32 };
        let mut delta = [
            delta0[0] * (forcesign / dist),
            delta0[1] * (forcesign / dist),
            delta0[2] * (forcesign / dist),
        ];
        let dist_eps =
            (goal.abs() + best_hit[0].abs() + best_hit[1].abs() + best_hit[2].abs()) * 1.0e-4;
        if dist < dist_eps {
            let t = dist / dist_eps;
            for k in 0..3 {
                delta[k] = best_no[k] * (1.0 - t) + delta[k] * t;
            }
        }
        [
            best_hit[0] + delta[0] * (goal * forcesign),
            best_hit[1] + delta[1] * (goal * forcesign),
            best_hit[2] + delta[2] * (goal * forcesign),
        ]
    }

    // Brute-force reference directly on the target triangles.
    fn reference(trim: &[[[f32; 3]; 3]], p: [f32; 3], goal: f32) -> [f32; 3] {
        let mut best_d2 = f32::MAX;
        let mut best_hit = [0.0f32; 3];
        let mut best_no = [0.0f32; 3];
        let mut best_idx = usize::MAX;
        for (ti, tri) in trim.iter().enumerate() {
            let closest = |q: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]| -> [f32; 3] {
                // Independent barycentric/edge-region projection reference.
                let sub = |u: [f32; 3], v: [f32; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
                let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                let add = |u: [f32; 3], v: [f32; 3]| [u[0] + v[0], u[1] + v[1], u[2] + v[2]];
                let mul = |u: [f32; 3], s: f32| [u[0] * s, u[1] * s, u[2] * s];
                let ab = sub(b, a);
                let ac = sub(c, a);
                let ap = sub(q, a);
                let d1 = dot(ab, ap);
                let d2 = dot(ac, ap);
                if d1 <= 0.0 && d2 <= 0.0 {
                    return a;
                }
                let bp = sub(q, b);
                let d3 = dot(ab, bp);
                let d4 = dot(ac, bp);
                if d3 >= 0.0 && d4 <= d3 {
                    return b;
                }
                let vc = d1 * d4 - d3 * d2;
                if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
                    let ab_sq = d1 - d3;
                    if ab_sq == 0.0 {
                        return a;
                    }
                    return add(a, mul(ab, d1 / ab_sq));
                }
                let cp = sub(q, c);
                let d5 = dot(ab, cp);
                let d6 = dot(ac, cp);
                if d6 >= 0.0 && d5 <= d6 {
                    return c;
                }
                let vb = d5 * d2 - d1 * d6;
                if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
                    let ac_sq = d2 - d6;
                    if ac_sq == 0.0 {
                        return a;
                    }
                    return add(a, mul(ac, d2 / ac_sq));
                }
                let va = d3 * d6 - d5 * d4;
                if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
                    let bc_sq = (d4 - d3) + (d5 - d6);
                    if bc_sq == 0.0 {
                        return b;
                    }
                    return add(b, mul(sub(c, b), (d4 - d3) / bc_sq));
                }
                let denom = 1.0 / (va + vb + vc);
                let v = vb * denom;
                let w = vc * denom;
                add(add(a, mul(ab, v)), mul(ac, w))
            };
            let q = closest(p, tri[0], tri[1], tri[2]);
            let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
            if d2 < best_d2 || (d2 == best_d2 && ti < best_idx) {
                best_d2 = d2;
                best_idx = ti;
                best_hit = q;
                let n1 = [
                    tri[0][0] - tri[1][0],
                    tri[0][1] - tri[1][1],
                    tri[0][2] - tri[1][2],
                ];
                let n2 = [
                    tri[1][0] - tri[2][0],
                    tri[1][1] - tri[2][1],
                    tri[1][2] - tri[2][2],
                ];
                let n = [
                    n1[1] * n2[2] - n1[2] * n2[1],
                    n1[2] * n2[0] - n1[0] * n2[2],
                    n1[0] * n2[1] - n1[1] * n2[0],
                ];
                let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                best_no = if l > 0.0 {
                    [n[0] / l, n[1] / l, n[2] / l]
                } else {
                    [0.0; 3]
                };
            }
        }
        if goal == 0.0 {
            return best_hit;
        }
        let delta0 = [p[0] - best_hit[0], p[1] - best_hit[1], p[2] - best_hit[2]];
        let dist = (delta0[0] * delta0[0] + delta0[1] * delta0[1] + delta0[2] * delta0[2]).sqrt();
        if dist < f32::EPSILON {
            return best_hit;
        }
        let dot = delta0[0] * best_no[0] + delta0[1] * best_no[1] + delta0[2] * best_no[2];
        let forcesign = if dot < 0.0 { -1.0f32 } else { 1.0f32 };
        let mut delta = [
            delta0[0] * (forcesign / dist),
            delta0[1] * (forcesign / dist),
            delta0[2] * (forcesign / dist),
        ];
        let dist_eps =
            (goal.abs() + best_hit[0].abs() + best_hit[1].abs() + best_hit[2].abs()) * 1.0e-4;
        if dist < dist_eps {
            let t = dist / dist_eps;
            for k in 0..3 {
                delta[k] = best_no[k] * (1.0 - t) + delta[k] * t;
            }
        }
        [
            best_hit[0] + delta[0] * (goal * forcesign),
            best_hit[1] + delta[1] * (goal * forcesign),
            best_hit[2] + delta[2] * (goal * forcesign),
        ]
    }

    fn assert_close(a: [f32; 3], b: [f32; 3], eps: f32) {
        for k in 0..3 {
            assert!(
                (a[k] - b[k]).abs() <= eps,
                "expected {b:?}, got {a:?} (axis {k})"
            );
        }
    }

    fn rng_points() -> Vec<[f32; 3]> {
        let mut state = 0x1234_5678u32;
        let mut out = Vec::new();
        for _ in 0..200 {
            let mut next = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / 16_777_216.0
            };
            let x = next() * 4.0 - 2.0;
            let y = next() * 4.0 - 2.0;
            let z = next() * 4.0 - 2.0;
            out.push([x, y, z]);
        }
        out
    }

    #[test]
    fn build_rejects_invalid_inputs() {
        let mesh = mesh_with_verts(3);
        assert!(build(&mesh, &[], 0.0).is_err());
        assert!(build(&mesh, &tri_plane(), f32::NAN).is_err());
        assert!(build(&mesh, &tri_plane(), f32::INFINITY).is_err());

        let mut bad = tri_plane();
        bad[0][1][2] = f32::NAN;
        assert!(build(&mesh, &bad, 0.0).is_err());
        bad[0][1][2] = f32::INFINITY;
        assert!(build(&mesh, &bad, 0.0).is_err());
    }

    #[test]
    fn pass_packs_header_triangles_and_nodes() {
        let tris = cube_tris();
        let mesh = mesh_with_verts(7);
        let pass = build(&mesh, &tris, 0.125).unwrap();
        assert!(pass.shader.contains("fn evaluate("));
        assert!(!pass.shader.contains("@group"));
        assert!(!pass.shader.contains("@compute"));
        assert_eq!(pass.count, 7);
        assert_eq!(pass.repeats, 1);
        assert_eq!(pass.data[0], tris.len() as u32);
        let nodes = pass.data[1] as usize;
        assert!(nodes >= 1 && nodes < 2 * tris.len());
        assert_eq!(f32::from_bits(pass.data[2]), 0.125);
        assert_eq!(
            pass.data.len(),
            HEADER_WORDS + tris.len() * TRI_WORDS + nodes * NODE_WORDS
        );
    }

    #[test]
    fn single_triangle_nearest_and_offset() {
        let tris = tri_plane();
        let mesh = mesh_with_verts(1);
        let pass = build(&mesh, &tris, 0.0).unwrap();
        // Interior projection.
        assert_close(
            packed_eval(&pass.data, [0.25, 0.25, 2.0]),
            [0.25, 0.25, 0.0],
            1e-6,
        );
        // Vertex region.
        assert_close(
            packed_eval(&pass.data, [-1.0, -1.0, 0.5]),
            [0.0, 0.0, 0.0],
            1e-6,
        );
        // Edge region.
        assert_close(
            packed_eval(&pass.data, [0.5, -0.5, 1.0]),
            [0.5, 0.0, 0.0],
            1e-6,
        );

        // Offset keeps 0.5 distance from the hit toward the original point.
        let pass = build(&mesh, &tris, 0.5).unwrap();
        assert_close(
            packed_eval(&pass.data, [0.25, 0.25, 2.0]),
            [0.25, 0.25, 0.5],
            1e-6,
        );
        // Exact-on-surface hits reproduce Blender's On Surface snap (offset is zeroed).
        assert_close(
            packed_eval(&pass.data, [0.2, 0.3, 0.0]),
            [0.2, 0.3, 0.0],
            1e-6,
        );
    }

    #[test]
    fn bvh_matches_brute_force_for_offsets() {
        for tris in [cube_tris(), grid_tris(6)] {
            for offset in [0.0f32, 0.25, -0.1, 0.001] {
                let mesh = mesh_with_verts(1);
                let pass = build(&mesh, &tris, offset).unwrap();
                for p in rng_points() {
                    let got = packed_eval(&pass.data, p);
                    let want = reference(&tris, p, offset);
                    assert_close(got, want, 2e-5);
                }
            }
        }
    }

    #[test]
    fn bvh_handles_degenerate_and_duplicate_triangles() {
        let tris = vec![
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        ];
        let mesh = mesh_with_verts(2);
        let pass = build(&mesh, &tris, 0.0).unwrap();
        for p in [[-1.0, 0.5, 1.0], [1.5, 0.0, -0.5], [0.1, 0.1, 3.0]] {
            assert_close(packed_eval(&pass.data, p), reference(&tris, p, 0.0), 1e-5);
        }
        let pass = build(&mesh, &tris, 0.2).unwrap();
        for p in [[-1.0, 0.5, 1.0], [1.5, 0.0, -0.5], [0.1, 0.1, 3.0]] {
            assert_close(packed_eval(&pass.data, p), reference(&tris, p, 0.2), 1e-5);
        }
    }
}
