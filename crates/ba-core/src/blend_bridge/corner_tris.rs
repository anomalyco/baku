//! Blender's corner triangles (`mesh_tessellate.cc`). A quad keeps diagonal
//! 0-2 unless that folds it; larger faces are projected along their Newell
//! normal and ear clipped by `BLI_polyfill_calc`. All sign tests run in
//! single precision in Blender's operation order: they pick the diagonals.

use std::cell::Cell;

const UNSET: u32 = u32::MAX;
const CONCAVE: i8 = -1;
const TANGENTIAL: i8 = 0;
const CONVEX: i8 = 1;
// A face's budget of kd-tree partition steps, ear tests and tree visits:
// the clipping budget of the bounded triangulator this stands in for. The
// rest of an ear costs at most the height of the tree.
pub(in crate::blend_bridge) const WORK: usize = 32_000_000;

// False once a face has used up its work.
fn spend(work: &Cell<usize>, steps: usize) -> bool {
    let left = work.get().saturating_sub(steps);
    work.set(left);
    left != 0
}

#[derive(Clone, Copy)]
struct Node {
    neg: u32,
    pos: u32,
    index: u32,
    axis: usize,
    removed: bool,
    parent: u32,
}

struct Tri {
    edge: [[f32; 2]; 3],
    c: [f32; 3],
}

impl Tri {
    fn new(v: [[f32; 2]; 3]) -> Self {
        let edge = [0, 1, 2].map(|i| {
            let n: [f32; 2] = v[(i + 1) % 3];
            [n[0] - v[i][0], n[1] - v[i][1]]
        });
        let c = [0, 1, 2].map(|i| (edge[i][0] * v[i][1]) - (v[i][0] * edge[i][1]));
        Self { edge, c }
    }

    fn contains(&self, co: [f32; 2]) -> bool {
        [1, 2, 0]
            .iter()
            .all(|&i| (self.edge[i][1] * co[0]) - (self.edge[i][0] * co[1]) + self.c[i] >= 0.)
    }
}

struct Fill<'a> {
    coords: &'a [[f32; 2]],
    next: Vec<u32>,
    prev: Vec<u32>,
    sign: Vec<i8>,
    dirty: Vec<bool>,
    last_hit: Vec<u32>,
    head: u32,
    count: usize,
    concave: usize,
    nodes: Vec<Node>,
    map: Vec<u32>,
    root: u32,
    live: usize,
    work: Cell<usize>,
}

fn signum(a: f32) -> i8 {
    if a > 0. {
        CONVEX
    } else if a == 0. {
        TANGENTIAL
    } else {
        CONCAVE
    }
}

impl Fill<'_> {
    fn calc_sign(&mut self, i: u32) {
        let [v1, v2, v3] =
            [self.next[i as usize], i, self.prev[i as usize]].map(|k| self.coords[k as usize]);
        let d2 = [v2[0] - v1[0], v2[1] - v1[1]];
        let d3 = [v3[0] - v1[0], v3[1] - v1[1]];
        self.sign[i as usize] = signum((d2[0] * d3[1]) - (d3[0] * d2[1]));
    }

    fn balance(&mut self, ofs: usize, len: usize, axis: usize) -> u32 {
        if len == 0 {
            return UNSET;
        }
        if len == 1 {
            return ofs as u32;
        }
        let coords = self.coords;
        let work = &self.work;
        let nodes = &mut self.nodes[ofs..ofs + len];
        let key = |nodes: &[Node], i: usize| coords[nodes[i].index as usize][axis];
        let (mut neg, mut pos, median) = (0, len - 1, len / 2);
        while pos > neg {
            if !spend(work, pos - neg + 1) {
                return UNSET;
            }
            let co = key(nodes, pos);
            let mut i = neg;
            let mut j = pos;
            loop {
                while key(nodes, i) < co {
                    i += 1;
                }
                j -= 1;
                while key(nodes, j) > co && j > neg {
                    j -= 1;
                }
                if i >= j {
                    break;
                }
                let (a, b) = (nodes[i].index, nodes[j].index);
                nodes[i].index = b;
                nodes[j].index = a;
                i += 1;
            }
            let (a, b) = (nodes[i].index, nodes[pos].index);
            nodes[i].index = b;
            nodes[pos].index = a;
            if i >= median {
                pos = i - 1;
            }
            if i <= median {
                neg = i + 1;
            }
        }
        self.nodes[ofs + median].axis = axis;
        let neg = self.balance(ofs, median, 1 - axis);
        let pos = self.balance(ofs + median + 1, len - (median + 1), 1 - axis);
        let node = &mut self.nodes[ofs + median];
        node.neg = neg;
        node.pos = pos;
        (ofs + median) as u32
    }

    fn build(&mut self) {
        let n = self.coords.len();
        self.nodes = (0..n as u32)
            .filter(|&i| self.sign[i as usize] != CONVEX)
            .map(|index| Node {
                neg: UNSET,
                pos: UNSET,
                index,
                axis: 0,
                removed: false,
                parent: UNSET,
            })
            .collect();
        self.live = self.nodes.len();
        self.map = vec![UNSET; n];
        self.root = self.balance(0, self.nodes.len(), 0);
        if self.work.get() == 0 {
            return;
        }
        for i in 0..self.nodes.len() {
            let Node {
                neg, pos, index, ..
            } = self.nodes[i];
            for child in [neg, pos] {
                if child != UNSET {
                    self.nodes[child as usize].parent = i as u32;
                }
            }
            self.map[index as usize] = i as u32;
        }
        self.nodes[self.root as usize].parent = UNSET;
    }

    fn remove_node(&mut self, index: u32) {
        let mut at = self.map[index as usize];
        if at == UNSET {
            return;
        }
        self.map[index as usize] = UNSET;
        self.live -= 1;
        self.nodes[at as usize].removed = true;
        loop {
            let node = self.nodes[at as usize];
            if node.parent == UNSET {
                break;
            }
            let child = if node.neg == UNSET {
                node.pos
            } else if node.pos == UNSET {
                node.neg
            } else {
                break;
            };
            let parent = &mut self.nodes[node.parent as usize];
            if parent.neg == at {
                parent.neg = child;
            } else {
                parent.pos = child;
            }
            let parent_removed = parent.removed;
            if child != UNSET {
                self.nodes[child as usize].parent = node.parent;
            }
            if !parent_removed {
                break;
            }
            at = node.parent;
        }
    }

    fn hit(
        &self,
        ind: [u32; 3],
        tri: &Tri,
        center: [f32; 2],
        bounds: [[f32; 2]; 2],
        at: u32,
    ) -> u32 {
        if !spend(&self.work, 1) {
            return UNSET;
        }
        let node = &self.nodes[at as usize];
        let co = self.coords[node.index as usize];
        if !node.removed && tri.contains(co) && !ind.contains(&node.index) {
            return node.index;
        }
        let axis = node.axis;
        let neg = || {
            if node.neg != UNSET && co[axis] >= bounds[axis][0] {
                self.hit(ind, tri, center, bounds, node.neg)
            } else {
                UNSET
            }
        };
        let pos = || {
            if node.pos != UNSET && co[axis] <= bounds[axis][1] {
                self.hit(ind, tri, center, bounds, node.pos)
            } else {
                UNSET
            }
        };
        if center[axis] > co[axis] {
            match pos() {
                UNSET => neg(),
                found => found,
            }
        } else {
            match neg() {
                UNSET => pos(),
                found => found,
            }
        }
    }

    fn blocked(&self, ind: [u32; 3]) -> u32 {
        let v = ind.map(|i| self.coords[i as usize]);
        let bounds = [0, 1].map(|k| {
            let (mut low, mut high) = (v[0][k], v[0][k]);
            for p in &v[1..] {
                if p[k] < low {
                    low = p[k];
                }
                if high < p[k] {
                    high = p[k];
                }
            }
            [low, high]
        });
        let center = [0, 1].map(|k| (v[0][k] + v[1][k] + v[2][k]) * (1. / 3.));
        self.hit(ind, &Tri::new(v), center, bounds, self.root)
    }

    fn is_ear(&mut self, tip: u32, accept: i8) -> bool {
        if !spend(&self.work, 1) || self.concave == 0 {
            return true;
        }
        let t = tip as usize;
        if self.sign[t] != accept {
            return false;
        }
        let ind = [tip, self.next[t], self.prev[t]];
        let cached = self.last_hit[t];
        if cached != UNSET {
            if !self.dirty[t] {
                if self.map[cached as usize] != UNSET {
                    return false;
                }
            } else if self.map[cached as usize] != UNSET
                && !ind.contains(&cached)
                && Tri::new(ind.map(|i| self.coords[i as usize]))
                    .contains(self.coords[cached as usize])
            {
                self.dirty[t] = false;
                return false;
            }
        }
        let hit = self.blocked(ind);
        if hit != UNSET {
            self.last_hit[t] = hit;
            self.dirty[t] = false;
            return false;
        }
        true
    }

    fn find_ear(&mut self, init: u32, reverse: bool) -> u32 {
        for accept in [CONVEX, TANGENTIAL] {
            let mut ear = init;
            for _ in 0..self.count {
                if self.is_ear(ear, accept) {
                    return ear;
                }
                ear = if reverse {
                    self.prev[ear as usize]
                } else {
                    self.next[ear as usize]
                };
            }
        }
        let mut ear = init;
        for _ in 0..self.count {
            if self.sign[ear as usize] != CONCAVE {
                return ear;
            }
            ear = self.next[ear as usize];
        }
        ear
    }

    fn settle(&mut self, i: u32) {
        if self.sign[i as usize] != CONVEX {
            self.calc_sign(i);
            if self.sign[i as usize] == CONVEX {
                self.concave -= 1;
                self.remove_node(i);
            }
        }
    }

    fn triangulate(&mut self, out: &mut Vec<[usize; 3]>) -> bool {
        let mut init = self.head;
        let mut reverse = false;
        while self.count > 3 {
            let ear = self.find_ear(init, reverse);
            if self.work.get() == 0 {
                return false;
            }
            if self.sign[ear as usize] != CONVEX {
                self.concave -= 1;
            }
            let (prev, next) = (self.prev[ear as usize], self.next[ear as usize]);
            out.push([prev as usize, ear as usize, next as usize]);
            if self.live != 0 {
                self.remove_node(ear);
            }
            self.next[prev as usize] = next;
            self.prev[next as usize] = prev;
            if self.head == ear {
                self.head = next;
            }
            self.count -= 1;
            self.dirty[prev as usize] = true;
            self.dirty[next as usize] = true;
            self.settle(prev);
            self.settle(next);
            init = if reverse {
                self.prev[prev as usize]
            } else {
                self.next[next as usize]
            };
            if self.sign[init as usize] != CONVEX {
                init = if reverse {
                    self.prev[init as usize]
                } else {
                    self.next[init as usize]
                };
                reverse = !reverse;
            }
        }
        if self.count == 3 {
            let b = self.next[self.head as usize];
            out.push([
                self.head as usize,
                b as usize,
                self.next[b as usize] as usize,
            ]);
        }
        true
    }
}

/// `BLI_polyfill_calc` with `coords_sign` 1. Appends `coords.len() - 2`
/// triangles of ring indices, or returns false once the kd-tree build, ear
/// tests and tree visits have taken `work` steps.
pub(in crate::blend_bridge) fn polyfill(
    coords: &[[f32; 2]],
    out: &mut Vec<[usize; 3]>,
    work: usize,
) -> bool {
    // Ring links are `u32`, with `UNSET` reserved.
    let Some(n) = u32::try_from(coords.len()).ok().filter(|&n| n != UNSET) else {
        return false;
    };
    let mut fill = Fill {
        coords,
        next: (0..n).map(|i| (i + 1) % n).collect(),
        prev: (0..n).map(|i| (i + n - 1) % n).collect(),
        sign: vec![CONVEX; n as usize],
        dirty: vec![false; n as usize],
        last_hit: vec![UNSET; n as usize],
        head: 0,
        count: n as usize,
        concave: 0,
        nodes: Vec::new(),
        map: Vec::new(),
        root: UNSET,
        live: 0,
        work: Cell::new(work),
    };
    for i in 0..n {
        fill.calc_sign(i);
        if fill.sign[i as usize] != CONVEX {
            fill.concave += 1;
        }
    }
    if fill.concave != 0 {
        fill.build();
    }
    fill.work.get() != 0 && fill.triangulate(out)
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Fill `out` with the face's corner triangles as local corner indices.
/// False, with `out` unspecified, for fewer than three corners, for more
/// than `u32` ring links can address, or when the ear clipping runs out
/// of work.
pub(super) fn corner_tris(
    count: usize,
    point: impl Fn(usize) -> [f32; 3],
    out: &mut Vec<[usize; 3]>,
) -> bool {
    out.clear();
    match count {
        0..=2 => return false,
        3 => out.push([0, 1, 2]),
        4 => {
            let [v1, v2, v3, v4] = [0, 1, 2, 3].map(&point);
            let d13 = sub(v3, v1);
            let flip = dot(cross(sub(v2, v1), d13), cross(sub(v4, v1), d13)) > 0.;
            out.extend(if flip {
                [[0, 1, 3], [1, 2, 3]]
            } else {
                [[0, 1, 2], [0, 2, 3]]
            });
        }
        _ => {
            let mut normal = [0f32; 3];
            let mut prev = point(count - 1);
            for i in 0..count {
                let curr = point(i);
                normal[0] += (prev[1] - curr[1]) * (prev[2] + curr[2]);
                normal[1] += (prev[2] - curr[2]) * (prev[0] + curr[0]);
                normal[2] += (prev[0] - curr[0]) * (prev[1] + curr[1]);
                prev = curr;
            }
            let d = dot(normal, normal);
            let normal = if d > 1.0e-35 {
                normal.map(|x| x * (1. / d.sqrt()))
            } else {
                [0., 0., 1.]
            };
            // `axis_dominant_v3_to_m3_negate`: rows of the projection.
            let n = normal.map(|x| -x);
            let f = n[0] * n[0] + n[1] * n[1];
            let (x, y) = if f > f32::EPSILON {
                let d = 1. / f.sqrt();
                let x = [n[1] * d, -n[0] * d, 0.];
                (x, [-n[2] * x[1], n[2] * x[0], n[0] * x[1] - n[1] * x[0]])
            } else {
                ([if n[2] < 0. { -1. } else { 1. }, 0., 0.], [0., 1., 0.])
            };
            let coords: Vec<_> = (0..count)
                .map(|i| {
                    let p = point(i);
                    [dot(x, p), dot(y, p)]
                })
                .collect();
            return polyfill(&coords, out, WORK);
        }
    }
    true
}
