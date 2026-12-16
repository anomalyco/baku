//! An open sheet has no inside. At each station along the intersection,
//! measure the shorter overhang on either side of both sheets. Distances
//! are projections on the opposing normal, independent of triangle winding.
use super::{Bounds, Node, Point, Surface, Tri, normal};

#[derive(Clone, Copy)]
struct Span {
    start: f64,
    end: f64,
    slope: f64,
    offset: f64,
}

impl Span {
    fn at(self, x: f64) -> f64 {
        self.slope * x + self.offset
    }
}

#[derive(Default)]
pub(super) struct Crossings {
    pub depths: Vec<f64>,
    pub limit: f64,
    pending: Vec<(Point, Point, Point, f64, f64)>,
    sides: [Vec<Span>; 4],
}

impl Crossings {
    pub fn measure(
        &mut self,
        (a, ta): (&Surface, Tri),
        (b, tb): (&Surface, Tri),
        lo: Point,
        hi: Point,
    ) {
        let length = lo.distance(hi);
        let dir = (hi - lo) / length;
        let pair = [(a, ta, tb), (b, tb, ta)];
        // The crossing triangles alone give a lower bound. Once it proves
        // clipping, no walk over neighbouring triangles can make it a seam.
        let mut depth = self.reach(pair, lo, dir, length, false);
        if depth <= self.limit {
            depth = self.reach(pair, lo, dir, length, true);
        }
        if depth > 0. {
            self.depths.push(depth);
        }
    }

    fn reach(
        &mut self,
        pair: [(&Surface, Tri, Tri); 2],
        lo: Point,
        dir: Point,
        length: f64,
        extend: bool,
    ) -> f64 {
        self.sides.iter_mut().for_each(Vec::clear);
        for (index, (surface, t, opposite)) in pair.into_iter().enumerate() {
            let n = normal(opposite).normalize();
            let x = |p: Point| (p - lo).dot(dir);
            let h = |p: Point| (p - opposite[0]).dot(n);
            for i in 0..3 {
                self.pending
                    .push((t[i], t[(i + 1) % 3], t[(i + 2) % 3], 0., length));
            }
            // An edge inside the seam band is not a free boundary. Follow
            // its continuation, only over the interval reached through that
            // edge. Each step moves strictly farther into the same half-space.
            while let Some((p, q, prev, left, right)) = self.pending.pop() {
                let (u, v) = (x(p), x(q));
                let start = left.max(u.min(v));
                let end = right.min(u.max(v));
                if end <= start {
                    continue;
                }
                let slope = (h(q) - h(p)) / (v - u);
                let offset = h(p) - slope * u;
                let sign = (slope * ((start + end) * 0.5) + offset).signum();
                let edge = Span {
                    start,
                    end,
                    slope: sign * slope,
                    offset: sign * offset,
                };
                // A diagonal may already be deep inside this interval but
                // still connect to a vertex in the seam band. Stop only
                // once both endpoints are beyond it on the same side.
                if extend
                    && (sign * h(p)).min(sign * h(q)) <= self.limit
                    && let Some(r) = surface.across(p, q, prev)
                    && sign * h(r) > edge.at(x(r))
                {
                    self.pending.push((p, r, q, start, end));
                    self.pending.push((r, q, p, start, end));
                } else {
                    self.sides[2 * index + usize::from(sign > 0.)].push(edge);
                }
            }
        }
        matched_depth(&mut self.sides)
    }
}

impl Surface {
    // Reuse the BVH to look up a shared edge only for candidate seams.
    // Do not weld nearby vertices: thin gaps are significant at this scale.
    fn across(&self, p: Point, q: Point, prev: Point) -> Option<Point> {
        let mid = (p + q) * 0.5;
        let mut next = None;
        Node::visit(
            &self.nodes,
            &self.tris,
            &self.tris,
            &|node| Bounds(mid, mid).mask(node),
            &mut |leaf| {
                for t in leaf {
                    if t.contains(&p) && t.contains(&q) && !t.contains(&prev) {
                        next = t.iter().copied().find(|&r| r != p && r != q);
                    }
                }
            },
        );
        next
    }
}

// The minimum of four linear distances peaks at an endpoint or where
// two lines meet. Maximize after matching positions, never by combining
// maxima from opposite ends of tapered sheets.
fn matched_depth(sides: &mut [Vec<Span>; 4]) -> f64 {
    for side in sides.iter_mut() {
        side.sort_unstable_by(|a, b| b.start.total_cmp(&a.start));
    }
    let mut best = 0f64;
    while sides.iter().all(|s| !s.is_empty()) {
        let lines: [Span; 4] = std::array::from_fn(|i| *sides[i].last().unwrap());
        let left = lines.iter().map(|s| s.start).fold(0., f64::max);
        let right = lines.iter().map(|s| s.end).fold(f64::INFINITY, f64::min);
        if left < right {
            let at = |x| lines.iter().map(|s| s.at(x)).fold(f64::INFINITY, f64::min);
            best = best.max(at(left)).max(at(right));
            for (i, a) in lines.iter().enumerate() {
                for b in &lines[..i] {
                    let x = (b.offset - a.offset) / (a.slope - b.slope);
                    if left < x && x < right {
                        best = best.max(at(x));
                    }
                }
            }
        }
        for (side, line) in sides.iter_mut().zip(lines) {
            if line.end == right {
                side.pop();
            }
        }
    }
    best
}
