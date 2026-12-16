use glam::{Vec3, Vec4};

#[derive(Clone, Copy)]
struct Face {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    id: usize,
}
impl Face {
    fn hit(self, o: Vec3, d: Vec3, limit: f32) -> bool {
        let e = self.b - self.a;
        let f = self.c - self.a;
        let p = d.cross(f);
        let det = e.dot(p);
        if det == 0. {
            return false;
        }
        let t = o - self.a;
        let u = t.dot(p) / det;
        if !(0.0..=1.).contains(&u) {
            return false;
        }
        let q = t.cross(e);
        let v = d.dot(q) / det;
        if v < 0. || u + v > 1. {
            return false;
        }
        let distance = f.dot(q) / det;
        distance > 0. && distance < limit
    }
}

#[derive(Default)]
struct Node {
    lo: [Vec4; 3],
    hi: [Vec4; 3],
    children: [usize; 4],
    start: usize,
    len: usize,
}

/// Flat four-way hierarchy. One SIMD lane per child, two-sided blockers.
pub struct Bvh {
    nodes: Vec<Node>,
    faces: Vec<Face>,
}
impl Bvh {
    pub fn new(triangles: impl IntoIterator<Item = [Vec3; 3]>) -> Self {
        let mut b = Self {
            nodes: Vec::new(),
            faces: triangles
                .into_iter()
                .enumerate()
                .map(|(id, [a, b, c])| Face { a, b, c, id })
                .collect(),
        };
        if !b.faces.is_empty() {
            b.build(0, b.faces.len());
        }
        b
    }

    fn build(&mut self, start: usize, len: usize) -> (usize, Vec3, Vec3) {
        let index = self.nodes.len();
        self.nodes.push(Node::default());
        let faces = &mut self.faces[start..start + len];
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = -lo;
        for t in faces.iter() {
            lo = lo.min(t.a).min(t.b).min(t.c);
            hi = hi.max(t.a).max(t.b).max(t.c);
        }
        if len <= 6 {
            self.nodes[index].start = start;
            self.nodes[index].len = len;
        } else {
            let dim = (hi - lo).max_position();
            let key = |t: &Face| t.a[dim] + t.b[dim] + t.c[dim];
            let cmp = |a: &Face, b: &Face| key(a).total_cmp(&key(b));
            faces.select_nth_unstable_by(len / 2, cmp);
            faces[..len / 2].select_nth_unstable_by(len / 4, cmp);
            faces[len / 2..].select_nth_unstable_by(len * 3 / 4 - len / 2, cmp);
            for i in 0..4 {
                let offset = i * len / 4;
                let (child, min, max) = self.build(start + offset, (i + 1) * len / 4 - offset);
                let node = &mut self.nodes[index];
                node.children[i] = child;
                for axis in 0..3 {
                    node.lo[axis][i] = min[axis].next_down();
                    node.hi[axis][i] = max[axis].next_up();
                }
            }
        }
        (index, lo, hi)
    }

    /// Open segment (origin, origin + direction * distance), excluding the receiver.
    pub fn blocked(&self, origin: Vec3, direction: Vec3, distance: f32, ignore: usize) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv = direction.recip();
        let mut stack = [0usize; 96];
        let mut count = 1;
        while count != 0 {
            count -= 1;
            let n = &self.nodes[stack[count]];
            if n.len != 0 {
                if self.faces[n.start..n.start + n.len]
                    .iter()
                    .any(|&f| f.id != ignore && f.hit(origin, direction, distance))
                {
                    return true;
                }
                continue;
            }
            let mut near = Vec4::ZERO;
            let mut far = Vec4::splat(distance);
            for axis in 0..3 {
                let o = Vec4::splat(origin[axis]);
                if direction[axis] == 0. {
                    let inside = n.lo[axis].cmple(o) & n.hi[axis].cmpge(o);
                    far = Vec4::select(inside, far, Vec4::NEG_ONE);
                } else {
                    let a = (n.lo[axis] - o) * inv[axis];
                    let b = (n.hi[axis] - o) * inv[axis];
                    near = near.max(a.min(b));
                    far = far.min(a.max(b));
                }
            }
            let mut mask = near.cmple(far).bitmask();
            while mask != 0 {
                stack[count] = n.children[mask.trailing_zeros() as usize];
                count += 1;
                mask &= mask - 1;
            }
        }
        false
    }
}
