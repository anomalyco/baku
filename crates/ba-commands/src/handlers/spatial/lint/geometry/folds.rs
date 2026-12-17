//! Query only the posed BVH. A rest test is necessary *only* for a
//! proper crossing, and on exactly the same two indexed triangles.
use super::super::parallel_mut;
use super::{Bounds, Node, Point, Primitive, segment};

struct Face {
    id: usize,
    bounds: Bounds,
}

impl Primitive for Face {
    fn key(&self, axis: usize) -> f64 {
        self.bounds.0[axis] + self.bounds.1[axis]
    }
    fn bounds(slice: &[Self]) -> Bounds {
        slice.iter().fold(Bounds(Point::MAX, Point::MIN), |b, f| {
            Bounds(b.0.min(f.bounds.0), b.1.max(f.bounds.1))
        })
    }
}

#[derive(Default)]
pub(in super::super) struct Crossings {
    pub count: usize,
    pub examples: Vec<[usize; 2]>,
    pub incomplete: bool,
}

struct Query<'a> {
    sorted: &'a [Face],
    faces: &'a [[usize; 3]],
    posed: &'a [Point],
    rest: &'a [Point],
}

impl Query<'_> {
    fn visit(
        &self,
        index: usize,
        nodes: &[Node],
        leaf: &[Face],
        budget: &mut usize,
        hits: &mut Crossings,
    ) {
        if *budget == 0 {
            hits.incomplete = true;
            return;
        }
        *budget -= 1;
        let a = &self.sorted[index];
        if let Some((node, rest)) = nodes.split_first() {
            let mut mask = a.bounds.mask(node);
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let (start, len) = node.ranges[i];
                if start + len <= index + 1 {
                    continue;
                }
                let (children, next) = node.child(rest, self.sorted, i);
                let next = &next[(index + 1).saturating_sub(start)..];
                self.visit(index, children, next, budget, hits);
            }
            return;
        }
        let x = self.faces[a.id];
        for b in leaf {
            // Nodes entirely to the left were pruned above. Only the
            // containing leaf can include earlier entries.
            if !a.bounds.overlaps(b.bounds) {
                continue;
            }
            let y = self.faces[b.id];
            if x.iter().any(|v| y.contains(v)) {
                continue;
            }
            let crosses =
                |points: &[Point]| segment(x.map(|v| points[v]), y.map(|v| points[v])).is_some();
            if crosses(self.posed) && !crosses(self.rest) {
                hits.count += 1;
                if hits.examples.len() < 8 {
                    hits.examples.push([a.id.min(b.id), a.id.max(b.id)]);
                }
            }
        }
    }
}

pub(in super::super) fn new_crossings(
    rest: &[Point],
    posed: &[Point],
    faces: &[[usize; 3]],
) -> Crossings {
    let mut sorted: Vec<_> = faces
        .iter()
        .enumerate()
        .map(|(id, f)| Face {
            id,
            bounds: Bounds::of(&f.map(|i| posed[i])),
        })
        .collect();
    let mut nodes = vec![Node::default(); Node::capacity(sorted.len())];
    let bounds = Face::bounds(&sorted);
    Node::build(&mut nodes, &mut sorted, 0, bounds, true);
    let query = Query {
        sorted: &sorted,
        faces,
        posed,
        rest,
    };
    // Charge internal nodes as well as leaves (at most eight candidates).
    // Even a collapsed fan of coincident AABBs has bounded linear work
    // after construction. Fixed blocks make truncation schedule-independent.
    const BLOCK: usize = 512;
    let mut blocks: Vec<_> = (0..faces.len().div_ceil(BLOCK))
        .map(|_| Crossings::default())
        .collect();
    parallel_mut(&mut blocks, 2, |k, hits| {
        let start = k * BLOCK;
        let end = (start + BLOCK).min(faces.len());
        let mut budget = 256 * (end - start);
        for i in start..end {
            query.visit(i, &nodes, &sorted[i + 1..], &mut budget, hits);
            if hits.incomplete {
                break;
            }
        }
    });
    let mut out = Crossings::default();
    for b in blocks {
        out.count += b.count;
        out.incomplete |= b.incomplete;
        out.examples
            .extend(b.examples.into_iter().take(8 - out.examples.len()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_across_partitions_skips_neighbors_and_old_pairs() {
        let mut rest = vec![];
        let mut posed = vec![];
        let mut faces = vec![];
        for i in 0..1031 {
            let p = Point::X * (i as f64 * 8.);
            let n = rest.len();
            let points = [
                p,
                p + 4. * Point::X,
                p + 4. * Point::Y,
                p + Point::new(1., 0.5, -1.),
                p + Point::new(1., 0.5, 1.),
                p + Point::new(1., 1., 1.),
            ];
            posed.extend(points);
            rest.extend(points);
            if i % 2 == 0 {
                for v in &mut rest[n + 3..] {
                    v.z += 3.;
                }
            }
            faces.extend([[n, n + 1, n + 2], [n + 3, n + 4, n + 5], [n, n + 3, n + 4]]);
        }
        let hits = new_crossings(&rest, &posed, &faces);
        assert_eq!(hits.count, 516);
        assert!(!hits.incomplete);
        assert_eq!(hits.examples.len(), 8);
        assert_eq!(new_crossings(&posed, &rest, &faces).count, 0);
    }

    #[test]
    fn coincident_bounds_have_a_finite_budget() {
        let p = [Point::ZERO, Point::X, Point::Y];
        assert!(new_crossings(&p, &p, &vec![[0, 1, 2]; 4096]).incomplete);
    }
}
