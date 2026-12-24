//! Flat, cache-friendly 3D KD-tree for parent guide strand lookup.
//!
//! Queries use squared Euclidean distances and perform zero heap allocations.

use super::math::V3;

#[derive(Clone, Copy)]
struct Node {
    point: V3,
    index: u32,
    left: u32,
    right: u32,
    axis: u8,
}

const NONE: u32 = u32::MAX;

pub struct KdTree3 {
    nodes: Vec<Node>,
    root: u32,
}

impl KdTree3 {
    pub fn build(points: &[(V3, u32)]) -> Self {
        if points.is_empty() {
            return Self {
                nodes: Vec::new(),
                root: NONE,
            };
        }
        let mut items: Vec<(V3, u32)> = points.to_vec();
        let mut nodes = Vec::with_capacity(items.len());
        let root = build_rec(&mut items, &mut nodes);
        Self { nodes, root }
    }

    pub fn is_empty(&self) -> bool {
        self.root == NONE
    }

    /// Find the single nearest point, returning its stored index.
    pub fn find_nearest(&self, query: V3) -> Option<u32> {
        if self.root == NONE {
            return None;
        }
        let mut best_d2 = f32::INFINITY;
        let mut best_idx = NONE;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = self.root;
        while sp > 0 {
            sp -= 1;
            let nid = stack[sp];
            let node = &self.nodes[nid as usize];
            let dx = node.point[0] - query[0];
            let dy = node.point[1] - query[1];
            let dz = node.point[2] - query[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 || (d2 == best_d2 && node.index < best_idx) {
                best_d2 = d2;
                best_idx = node.index;
            }
            let axis = node.axis as usize;
            let diff = query[axis] - node.point[axis];
            let (near, far) = if diff <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            if far != NONE && diff * diff <= best_d2 && sp < stack.len() {
                stack[sp] = far;
                sp += 1;
            }
            if near != NONE && sp < stack.len() {
                stack[sp] = near;
                sp += 1;
            }
        }
        (best_idx != NONE).then_some(best_idx)
    }

    /// Find up to 3 nearest points sorted by ascending Euclidean distance.
    /// Returns `(count, [(dist, index); 3])`.
    #[inline]
    pub fn find_nearest_3(&self, query: V3) -> (usize, [(f32, usize); 3]) {
        let mut best = [(f32::INFINITY, usize::MAX); 3];
        if self.root == NONE {
            return (0, best);
        }
        // Balanced median-split tree has depth <= ceil(log2(N)) + 1 <= 32.
        let mut stack = [(0u32, 0.0f32); 64];
        let mut sp = 1usize;
        stack[0] = (self.root, 0.0);
        while sp > 0 {
            sp -= 1;
            let (nid, min_d2) = stack[sp];
            if min_d2 > best[2].0 {
                continue;
            }
            let node = &self.nodes[nid as usize];
            let dx = node.point[0] - query[0];
            let dy = node.point[1] - query[1];
            let dz = node.point[2] - query[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            let idx = node.index as usize;
            if d2 < best[2].0 || (d2 == best[2].0 && idx < best[2].1) {
                best[2] = (d2, idx);
                if best[2].0 < best[1].0 || (best[2].0 == best[1].0 && best[2].1 < best[1].1) {
                    best.swap(2, 1);
                }
                if best[1].0 < best[0].0 || (best[1].0 == best[0].0 && best[1].1 < best[0].1) {
                    best.swap(1, 0);
                }
            }
            let axis = node.axis as usize;
            let diff = query[axis] - node.point[axis];
            let diff2 = diff * diff;
            let (near, far) = if diff <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            if far != NONE && diff2 <= best[2].0 && sp < stack.len() {
                stack[sp] = (far, diff2);
                sp += 1;
            }
            if near != NONE && sp < stack.len() {
                stack[sp] = (near, 0.0);
                sp += 1;
            }
        }
        let mut count = 0usize;
        for slot in &mut best {
            if slot.1 != usize::MAX && slot.0.is_finite() {
                slot.0 = slot.0.sqrt();
                count += 1;
            } else {
                break;
            }
        }
        (count, best)
    }
}

fn build_rec(items: &mut [(V3, u32)], nodes: &mut Vec<Node>) -> u32 {
    if items.is_empty() {
        return NONE;
    }
    if items.len() == 1 {
        let id = nodes.len() as u32;
        nodes.push(Node {
            point: items[0].0,
            index: items[0].1,
            left: NONE,
            right: NONE,
            axis: 0,
        });
        return id;
    }
    let mut mn = items[0].0;
    let mut mx = items[0].0;
    for &(p, _) in &items[1..] {
        for a in 0..3 {
            if p[a] < mn[a] {
                mn[a] = p[a];
            }
            if p[a] > mx[a] {
                mx[a] = p[a];
            }
        }
    }
    let ex = mx[0] - mn[0];
    let ey = mx[1] - mn[1];
    let ez = mx[2] - mn[2];
    let axis = if ex >= ey && ex >= ez {
        0
    } else if ey >= ez {
        1
    } else {
        2
    };
    let mid = items.len() / 2;
    items.select_nth_unstable_by(mid, |a, b| {
        a.0[axis].total_cmp(&b.0[axis]).then_with(|| a.1.cmp(&b.1))
    });
    let (point, index) = items[mid];
    let id = nodes.len() as u32;
    nodes.push(Node {
        point,
        index,
        left: NONE,
        right: NONE,
        axis: axis as u8,
    });
    let (left_slice, right_with_mid) = items.split_at_mut(mid);
    let left = build_rec(left_slice, nodes);
    let right = build_rec(&mut right_with_mid[1..], nodes);
    nodes[id as usize].left = left;
    nodes[id as usize].right = right;
    id
}
