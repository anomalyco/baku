//! Ear clipping of a polygon's outline in the plane, in work that follows its corners
//! rather than their square: the corners that may lie in a triangle are found in a tree
//! instead of by looking at every one, and a corner is looked at again only when one of
//! its neighbours, or the corner that kept it from being an ear, leaves the outline.

use glam::DVec2;
use std::collections::{BTreeSet, HashMap};

const NONE: usize = usize::MAX;
/// Points a leaf of the tree holds.
const LEAF: usize = 8;

fn twice_area(a: DVec2, b: DVec2, c: DVec2) -> f64 {
    (b - a).perp_dot(c - a)
}

struct Node {
    min: DVec2,
    max: DVec2,
    /// The slots of `order` below the node, and how many of their points are still there.
    start: usize,
    end: usize,
    live: usize,
    /// The second child; the first follows its parent. Zero for a leaf.
    right: usize,
}

/// Points of the plane in a tree split at their medians.
struct Points {
    nodes: Vec<Node>,
    order: Vec<usize>,
    /// Where each point is in `order`, for those in the tree.
    slot: Vec<usize>,
    present: Vec<bool>,
}

impl Points {
    fn new(at: &[DVec2], members: Vec<usize>) -> Self {
        let mut tree = Self {
            nodes: Vec::new(),
            slot: vec![NONE; at.len()],
            present: vec![true; members.len()],
            order: members,
        };
        if !tree.order.is_empty() {
            tree.build(at, 0, tree.order.len());
        }
        for (slot, &point) in tree.order.iter().enumerate() {
            tree.slot[point] = slot;
        }
        tree
    }

    fn build(&mut self, at: &[DVec2], start: usize, end: usize) -> usize {
        let (mut min, mut max) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
        for &point in &self.order[start..end] {
            min = min.min(at[point]);
            max = max.max(at[point]);
        }
        let node = self.nodes.len();
        self.nodes.push(Node {
            min,
            max,
            start,
            end,
            live: end - start,
            right: 0,
        });
        if end - start > LEAF {
            let axis = usize::from(max.x - min.x < max.y - min.y);
            let middle = (end - start) / 2;
            self.order[start..end]
                .select_nth_unstable_by(middle, |&a, &b| at[a][axis].total_cmp(&at[b][axis]));
            self.build(at, start, start + middle);
            self.nodes[node].right = self.build(at, start + middle, end);
        }
        node
    }

    fn remove(&mut self, point: usize) {
        let slot = self.slot[point];
        if slot == NONE || !std::mem::take(&mut self.present[slot]) {
            return;
        }
        let mut node = 0;
        loop {
            self.nodes[node].live -= 1;
            let right = self.nodes[node].right;
            if right == 0 {
                break;
            }
            node = if slot < self.nodes[right].start {
                node + 1
            } else {
                right
            };
        }
    }

    /// A point of the tree that `holds`, looked for within the bounds of `triangle` (wound
    /// as `sign` says) where none of its edges has the point on its outer side.
    fn find(
        &self,
        triangle: [DVec2; 3],
        sign: f64,
        pending: &mut Vec<usize>,
        holds: impl Fn(usize) -> bool,
    ) -> Option<usize> {
        let [a, b, c] = triangle;
        let (low, high) = (a.min(b).min(c), a.max(b).max(c));
        pending.clear();
        pending.extend((!self.nodes.is_empty()).then_some(0));
        while let Some(index) = pending.pop() {
            let node = &self.nodes[index];
            if node.live == 0 || node.min.cmpgt(high).any() || node.max.cmplt(low).any() {
                continue;
            }
            // The side of an edge a point is on rises or falls along each axis, rounding
            // included: a box whose corners are all outside one edge has no point inside.
            let corners = [
                node.min,
                DVec2::new(node.max.x, node.min.y),
                node.max,
                DVec2::new(node.min.x, node.max.y),
            ];
            if [(a, b), (b, c), (c, a)].iter().any(|&(from, to)| {
                corners
                    .iter()
                    .all(|&corner| sign * twice_area(from, to, corner) < 0.0)
            }) {
                continue;
            }
            if node.right == 0 {
                let found = (node.start..node.end)
                    .filter(|&slot| self.present[slot])
                    .map(|slot| self.order[slot])
                    .find(|&point| holds(point));
                if found.is_some() {
                    return found;
                }
            } else {
                pending.extend([node.right, index + 1]);
            }
        }
        None
    }
}

/// The corners that can keep a triangle of the outline from being an ear.
pub(crate) enum Inside {
    /// Every corner still on the outline.
    Any,
    /// Those that do not turn outwards in the uncut outline: cutting ears makes no others.
    Inward,
}

/// A polygon's outline as ears are cut from it. Its corners are finite points of the plane.
pub(crate) struct Ring<'a> {
    at: &'a [DVec2],
    sign: f64,
    points: Points,
    prev: Vec<usize>,
    next: Vec<usize>,
    left: usize,
    ears: BTreeSet<usize>,
    flats: BTreeSet<usize>,
    /// The corner that keeps each corner from being an ear, and the corners each one keeps.
    blocker: Vec<usize>,
    blocked: HashMap<usize, Vec<usize>>,
    pending: Vec<usize>,
}

impl<'a> Ring<'a> {
    /// The outline through `at` in order, which winds as `sign` says: 1 with its inside on
    /// the left, -1 on the right.
    pub(crate) fn new(at: &'a [DVec2], sign: f64, inside: Inside) -> Self {
        let count = at.len();
        let prev: Vec<usize> = (0..count).map(|i| (i + count - 1) % count).collect();
        let next: Vec<usize> = (0..count).map(|i| (i + 1) % count).collect();
        let members = (0..count)
            .filter(|&i| match inside {
                Inside::Any => true,
                Inside::Inward => sign * twice_area(at[prev[i]], at[i], at[next[i]]) <= 0.0,
            })
            .collect();
        let mut ring = Self {
            at,
            sign,
            points: Points::new(at, members),
            prev,
            next,
            left: count,
            ears: BTreeSet::new(),
            flats: BTreeSet::new(),
            blocker: vec![NONE; count],
            blocked: HashMap::new(),
            pending: Vec::new(),
        };
        for corner in 0..count {
            ring.classify(corner);
        }
        ring
    }

    /// The corners still on the outline.
    pub(crate) fn len(&self) -> usize {
        self.left
    }

    /// The first ear at or after `corner` along the outline: a corner that turns outwards
    /// with no other corner in or on the triangle it makes with its neighbours. A corner
    /// outside the triangle's bounds is outside the triangle, however the arithmetic of a
    /// thin one rounds.
    pub(crate) fn ear_from(&self, corner: usize) -> Option<usize> {
        Self::from_in(&self.ears, corner)
    }

    /// The first corner at or after `corner` that turns neither way.
    pub(crate) fn flat_from(&self, corner: usize) -> Option<usize> {
        Self::from_in(&self.flats, corner)
    }

    // The outline keeps its corners in their order, so the first at or after one is the
    // lowest that is not below it, or else the lowest.
    fn from_in(corners: &BTreeSet<usize>, corner: usize) -> Option<usize> {
        corners
            .range(corner..)
            .next()
            .or_else(|| corners.first())
            .copied()
    }

    /// The outline once around, from `corner` on.
    pub(crate) fn around(&self, corner: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(Some(corner), |&at| Some(self.next[at])).take(self.left)
    }

    /// Takes `corner` off the outline; returns it between the neighbours it had.
    pub(crate) fn cut(&mut self, corner: usize) -> [usize; 3] {
        let (before, after) = (self.prev[corner], self.next[corner]);
        self.ears.remove(&corner);
        self.flats.remove(&corner);
        self.blocker[corner] = NONE;
        self.points.remove(corner);
        self.next[before] = after;
        self.prev[after] = before;
        self.left -= 1;
        self.classify(before);
        self.classify(after);
        for waiting in self.blocked.remove(&corner).unwrap_or_default() {
            if self.blocker[waiting] == corner {
                self.classify(waiting);
            }
        }
        [before, corner, after]
    }

    fn classify(&mut self, corner: usize) {
        self.ears.remove(&corner);
        self.flats.remove(&corner);
        self.blocker[corner] = NONE;
        let (at, sign) = (self.at, self.sign);
        let [a, b, c] = [self.prev[corner], corner, self.next[corner]].map(|i| at[i]);
        let turn = sign * twice_area(a, b, c);
        if turn > 0.0 {
            let (low, high) = (a.min(b).min(c), a.max(b).max(c));
            let inside = |other: usize| {
                let p = at[other];
                p != a
                    && p != b
                    && p != c
                    && p.cmpge(low).all()
                    && p.cmple(high).all()
                    && sign * twice_area(a, b, p) >= 0.0
                    && sign * twice_area(b, c, p) >= 0.0
                    && sign * twice_area(c, a, p) >= 0.0
            };
            match self.points.find([a, b, c], sign, &mut self.pending, inside) {
                Some(other) => {
                    self.blocker[corner] = other;
                    self.blocked.entry(other).or_default().push(corner);
                }
                None => {
                    self.ears.insert(corner);
                }
            }
        } else if turn == 0.0 {
            self.flats.insert(corner);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    fn the_tree_finds_what_a_scan_of_every_point_finds() {
        let mut seed = 5;
        // Points on a coarse lattice, so that many share a place or lie on an edge.
        let at: Vec<DVec2> = (0..600)
            .map(|_| {
                DVec2::new(
                    (random(&mut seed) * 24.0).floor(),
                    (random(&mut seed) * 24.0).floor(),
                )
            })
            .collect();
        let mut tree = Points::new(&at, (0..at.len()).filter(|i| i % 3 != 0).collect());
        let mut there: Vec<bool> = (0..at.len()).map(|i| i % 3 != 0).collect();
        let mut pending = Vec::new();
        let mut found = 0;
        for round in 0..4000 {
            let triangle = [0; 3].map(|_| {
                DVec2::new(
                    (random(&mut seed) * 30.0).floor() - 3.0,
                    (random(&mut seed) * 30.0).floor() - 3.0,
                )
            });
            let [a, b, c] = triangle;
            let sign = twice_area(a, b, c).signum();
            let (low, high) = (a.min(b).min(c), a.max(b).max(c));
            let inside = |i: usize| {
                at[i].cmpge(low).all()
                    && at[i].cmple(high).all()
                    && sign * twice_area(a, b, at[i]) >= 0.0
                    && sign * twice_area(b, c, at[i]) >= 0.0
                    && sign * twice_area(c, a, at[i]) >= 0.0
            };
            let scanned = (0..at.len()).any(|i| there[i] && inside(i));
            let hit = tree.find(triangle, sign, &mut pending, inside);
            assert_eq!(hit.is_some(), scanned, "{triangle:?}");
            if let Some(point) = hit {
                assert!(there[point] && inside(point));
                found += 1;
                // Every other hit leaves the tree, as a cut corner does.
                if round % 2 == 0 {
                    tree.remove(point);
                    tree.remove(point);
                    there[point] = false;
                }
            }
        }
        assert!(found > 500, "{found}");
        // A point that was never in the tree is not taken out of it.
        tree.remove(0);
        assert_eq!(tree.nodes[0].live, there.iter().filter(|&&is| is).count());
    }

    #[test]
    fn corners_are_looked_at_again_when_what_kept_them_leaves() {
        // A square with a spike reaching up into it from its lower side.
        let at = [
            [0.0, 0.0],
            [1.5, 0.0],
            [2.0, 3.0],
            [2.5, 0.0],
            [4.0, 0.0],
            [4.0, 4.0],
            [0.0, 4.0],
        ]
        .map(DVec2::from);
        for inside in [Inside::Any, Inside::Inward] {
            let mut ring = Ring::new(&at, 1.0, inside);
            assert_eq!(ring.len(), 7);
            // The spike's tip lies in the triangles of the two upper corners.
            assert_eq!(ring.ear_from(0), Some(0));
            assert_eq!(ring.ear_from(2), Some(3));
            assert_eq!(ring.ear_from(5), Some(0));
            assert_eq!(ring.flat_from(0), None);
            assert_eq!(ring.cut(1), [0, 1, 2]);
            assert_eq!(ring.cut(3), [2, 3, 4]);
            assert_eq!(ring.cut(0), [6, 0, 2]);
            assert_eq!(ring.around(4).collect::<Vec<_>>(), [4, 5, 6, 2]);
            // The tip is now a neighbour of one of them and still inside the other's.
            assert_eq!(ring.ear_from(5), Some(6));
            assert_eq!(ring.cut(2), [6, 2, 4]);
            assert_eq!(ring.ear_from(5), Some(5));
            assert_eq!(ring.len(), 3);
        }
        // A corner on a straight side turns neither way.
        let at = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]].map(DVec2::from);
        let ring = Ring::new(&at, 1.0, Inside::Any);
        assert_eq!(ring.flat_from(0), Some(1));
        assert_eq!(ring.flat_from(2), Some(1));
        assert_eq!(ring.ear_from(1), Some(2));
    }
}
