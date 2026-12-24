//! Exact quality measures of a frame, on the CPU. Triangle and vertex ids are
//! those of the points that `Simulation::advance` returns.
//!
//! Whether two triangles cross is decided from the given `f32` coordinates
//! without rounding, so a count of zero is a proof and not a tolerance.
use super::assembly::{Assembly, fold_angle};
use super::{Body, Garment};
use crate::{Face, Point, Result};
use glam::{DVec2, DVec3, Vec2, Vec3};
use std::ops::Range;

/// Order statistics of a set of values. All zero for an empty set.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spread {
    pub min: f32,
    pub p01: f32,
    pub p50: f32,
    pub p99: f32,
    pub max: f32,
}

impl Spread {
    pub fn new(mut values: Vec<f32>) -> Self {
        values.sort_unstable_by(f32::total_cmp);
        let Some(last) = values.len().checked_sub(1) else {
            return Self::default();
        };
        let rank = |q: f64| values[(q * last as f64).round() as usize];
        Self {
            min: values[0],
            p01: rank(0.01),
            p50: rank(0.5),
            p99: rank(0.99),
            max: values[last],
        }
    }

    /// Larger of the two 1 % tails, such as "strain p99 both ways".
    pub fn p99_both_ways(&self) -> f32 {
        self.p99.max(-self.p01)
    }
}

/// Relative change against the rest shape: 0.01 is 1 % longer, -0.01 shorter.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Strain {
    pub warp: Spread,
    pub weft: Spread,
    /// Sine of the change of the right angle between warp and weft.
    pub shear: Spread,
    pub area: Spread,
    /// Sides of all triangles.
    pub edge: Spread,
}

/// How a cloth bends. A crisp fabric turns in few places, rubber everywhere.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Folds {
    /// Unsigned angle between neighbouring triangles, radians.
    pub angle: Spread,
    /// That angle over the distance it is spread across, 1/m.
    pub curvature: Spread,
    /// Share of all bending, angle times edge length, in the sharpest 5 % of the edges.
    pub sharpness: f32,
}

/// Contact violations of a cloth against one closed body.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Penetration {
    /// Cloth vertices strictly inside.
    pub vertices: Vec<u32>,
    /// Distance of the deepest of them from the surface, m.
    pub depth: f32,
    /// Cloth edges that meet the surface.
    pub edges: Vec<[u32; 2]>,
    /// Cloth triangle and body triangle that meet. Also finds a body corner
    /// that pierces a cloth triangle between its edges.
    pub triangles: Vec<[u32; 2]>,
}

impl Penetration {
    pub fn is_clear(&self) -> bool {
        self.vertices.is_empty() && self.edges.is_empty() && self.triangles.is_empty()
    }
}

/// Motion between two frames, with velocities as differences over `dt`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Motion {
    /// J
    pub kinetic: f64,
    /// kg·m/s
    pub momentum: DVec3,
    /// About the centre of mass, kg·m²/s.
    pub angular: DVec3,
}

/// Rest data of all garments of a simulation, in its numbering.
#[derive(Clone, Debug)]
pub struct Cloth {
    pub triangles: Vec<Face>,
    /// Flat rest shape in metres, x weft and y warp, elastic applied, once all
    /// seams have closed.
    pub corners: Vec<[Vec2; 3]>,
    /// kg per vertex, also of pinned ones.
    pub masses: Vec<f32>,
    /// Vertices sewn together.
    pub seams: Vec<[u32; 2]>,
}

#[derive(Clone, Debug)]
pub struct Quality {
    pub strain: Strain,
    pub folds: Folds,
    /// Pairs of cloth triangles that cross.
    pub crossings: Vec<[u32; 2]>,
    /// One entry per body.
    pub bodies: Vec<Penetration>,
}

impl Cloth {
    pub fn new(garments: &[Garment]) -> Result<Self> {
        // Vertices as given, whether or not their seams have closed.
        let apart = vec![
            false;
            garments
                .iter()
                .map(|g| g.seams.iter().map(|s| s.pairs.len()).sum::<usize>())
                .sum()
        ];
        let a = Assembly::sewn(garments, &apart)?;
        let corners = Assembly::sewn(garments, &vec![true; apart.len()])?.corners;
        Ok(Self {
            masses: a.inverse_mass.iter().map(|w| 1. / w).collect(),
            seams: a.seams.iter().map(|s| s.ids).collect(),
            triangles: a.triangles,
            corners,
        })
    }

    /// Everything about one frame. `bodies` are given in their pose of that frame.
    pub fn quality(&self, points: &[Point], bodies: &[Body]) -> Result<Quality> {
        crate::points(points, self.masses.len())?;
        Ok(Quality {
            strain: strain(points, &self.triangles, &self.corners),
            folds: folds(points, &self.triangles),
            crossings: crossings(points, &self.triangles, &self.seams),
            bodies: bodies
                .iter()
                .map(|b| penetration(points, &self.triangles, &b.positions, &b.triangles))
                .collect::<Result<_>>()?,
        })
    }
}

/// Pairs of triangles that share a point, sorted, first id lower. Touching
/// counts, also of two triangles in one plane: cloth has a thickness.
///
/// Left out are pairs with a common vertex, where vertices joined by `seams`
/// are one and the same, and pairs in which both triangles have collapsed to a
/// line, which `strain` reports as an area strain of -1.
pub fn crossings(points: &[Point], triangles: &[Face], seams: &[[u32; 2]]) -> Vec<[u32; 2]> {
    let mut joined: Vec<u32> = (0..points.len() as u32).collect();
    fn root(joined: &mut [u32], mut v: u32) -> u32 {
        while joined[v as usize] != v {
            joined[v as usize] = joined[joined[v as usize] as usize];
            v = joined[v as usize];
        }
        v
    }
    for &[a, b] in seams {
        let (a, b) = (root(&mut joined, a), root(&mut joined, b));
        joined[a.max(b) as usize] = a.min(b);
    }
    let ids: Vec<Face> = triangles
        .iter()
        .map(|t| t.map(|v| root(&mut joined, v)))
        .collect();
    let tree = Tree::new(points, triangles);
    let mut out = parallel(triangles.len(), |range, out| {
        for i in range {
            let t = corners(points, triangles[i]);
            tree.visit(Bounds::of(&t), |j| {
                if j as usize > i
                    && !ids[i].iter().any(|v| ids[j as usize].contains(v))
                    && triangles_meet(&t, &corners(points, triangles[j as usize]))
                {
                    out.push([i as u32, j]);
                }
            });
        }
    });
    out.sort_unstable();
    out
}

/// Cloth against a closed body with outward triangles. Touching the surface
/// counts for edges and triangles, a vertex on it is not inside.
pub fn penetration(
    points: &[Point],
    triangles: &[Face],
    body: &[Point],
    shell: &[Face],
) -> Result<Penetration> {
    let mut sides: Vec<_> = shell
        .iter()
        .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
        .map(|(a, b)| (a.min(b), a.max(b), if a < b { 1i32 } else { -1 }))
        .collect();
    sides.sort_unstable();
    for side in sides.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        if side.iter().map(|s| s.2).sum::<i32>() != 0 {
            let (a, b, _) = side[0];
            return Err(format!("the body is open at edge {a}-{b}"));
        }
    }
    let tree = Tree::new(body, shell);
    let inside = parallel(points.len(), |range, out| {
        for i in range {
            if tree.winding(body, shell, points[i]) != 0 {
                let distance = tree.distance(body, shell, points[i]);
                out.push((i as u32, distance));
            }
        }
    });
    let mut edges: Vec<[u32; 2]> = triangles
        .iter()
        .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]])
        .map(|[a, b]| [a.min(b), a.max(b)])
        .collect();
    edges.sort_unstable();
    edges.dedup();
    let edges = parallel(edges.len(), |range, out| {
        for &edge in &edges[range] {
            let [p, q] = edge.map(|v| points[v as usize]);
            let mut meets = false;
            tree.visit(Bounds::of(&[p, q]), |t| {
                meets = meets || segment_meets(p, q, &corners(body, shell[t as usize]));
            });
            if meets {
                out.push(edge);
            }
        }
    });
    let mut pairs = parallel(triangles.len(), |range, out| {
        for i in range {
            let t = corners(points, triangles[i]);
            tree.visit(Bounds::of(&t), |j| {
                if triangles_meet(&t, &corners(body, shell[j as usize])) {
                    out.push([i as u32, j]);
                }
            });
        }
    });
    pairs.sort_unstable();
    Ok(Penetration {
        depth: inside.iter().fold(0f64, |d, v| d.max(v.1)) as f32,
        vertices: inside.into_iter().map(|v| v.0).collect(),
        edges,
        triangles: pairs,
    })
}

/// `rest` holds the flat corners of every triangle in metres, x weft and y warp.
pub fn strain(points: &[Point], triangles: &[Face], rest: &[[Vec2; 3]]) -> Strain {
    assert_eq!(triangles.len(), rest.len());
    let mut out: [Vec<f32>; 5] = Default::default();
    for (&t, flat) in triangles.iter().zip(rest) {
        let [a, b, c] = corners(points, t).map(|p| Vec3::from(p).as_dvec3());
        let [ra, rb, rc] = flat.map(|p| p.as_dvec2());
        let (e, f): (DVec2, DVec2) = (rb - ra, rc - ra);
        let det = e.perp_dot(f);
        let (p, q) = (b - a, c - a);
        let weft = (p * f.y - q * e.y) / det;
        let warp = (q * e.x - p * f.x) / det;
        let lengths = warp.length() * weft.length();
        let shear = if lengths > 0. {
            warp.dot(weft) / lengths
        } else {
            0.
        };
        let values = [
            warp.length() - 1.,
            weft.length() - 1.,
            shear,
            warp.cross(weft).length() - 1.,
        ];
        for (list, v) in out.iter_mut().zip(values) {
            list.push(v as f32);
        }
        let sides = [(p, e), (c - b, rc - rb), (q, f)];
        out[4].extend(sides.map(|(now, rest)| (now.length() / rest.length() - 1.) as f32));
    }
    let [warp, weft, shear, area, edge] = out.map(Spread::new);
    Strain {
        warp,
        weft,
        shear,
        area,
        edge,
    }
}

pub fn folds(points: &[Point], triangles: &[Face]) -> Folds {
    let mut sides: Vec<_> = triangles
        .iter()
        .flat_map(|&[a, b, c]| [(a, b, c), (b, c, a), (c, a, b)])
        .map(|(a, b, c)| (a.min(b), a.max(b), a > b, c))
        .collect();
    sides.sort_unstable();
    let at = |v: u32| Vec3::from(points[v as usize]);
    let (mut angles, mut curvatures, mut bends) = (vec![], vec![], vec![]);
    for side in sides.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        let &[(a, b, _, c), (_, _, _, d)] = side else {
            continue;
        };
        let [a, b, c, d] = [a, b, c, d].map(at);
        let length = a.distance(b);
        let across = (b - a).cross(c - a).length() + (b - a).cross(d - a).length();
        let angle = fold_angle(a, b, c, d).abs();
        angles.push(angle);
        if across > 0. {
            curvatures.push(2. * angle * length / across);
        }
        bends.push((angle, angle as f64 * length as f64));
    }
    bends.sort_unstable_by(|x, y| y.0.total_cmp(&x.0).then(y.1.total_cmp(&x.1)));
    let total: f64 = bends.iter().map(|b| b.1).sum();
    let sharp: f64 = bends[..bends.len().div_ceil(20)].iter().map(|b| b.1).sum();
    Folds {
        angle: Spread::new(angles),
        curvature: Spread::new(curvatures),
        sharpness: if total > 0. {
            (sharp / total) as f32
        } else {
            0.
        },
    }
}

pub fn motion(before: &[Point], after: &[Point], masses: &[f32], dt: f32) -> Motion {
    assert!(before.len() == after.len() && before.len() == masses.len());
    let states = || {
        before.iter().zip(after).zip(masses).map(|((p, q), m)| {
            let [p, q] = [p, q].map(|p| Vec3::from(*p).as_dvec3());
            (0.5 * (p + q), (q - p) / dt as f64, *m as f64)
        })
    };
    let mass: f64 = states().map(|s| s.2).sum();
    let center = states().map(|(x, _, m)| x * m).sum::<DVec3>() / mass;
    let momentum: DVec3 = states().map(|(_, v, m)| v * m).sum();
    Motion {
        kinetic: states().map(|(_, v, m)| 0.5 * m * v.length_squared()).sum(),
        momentum,
        angular: states().map(|(x, v, m)| (x - center).cross(v * m)).sum(),
    }
}

fn corners(points: &[Point], t: Face) -> [Point; 3] {
    t.map(|v| points[v as usize])
}

/// Runs `work` on slices of `0..count` and joins the results in order.
fn parallel<T: Send>(count: usize, work: impl Fn(Range<usize>, &mut Vec<T>) + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let step = count.div_ceil(threads).max(512);
    let run = |start: usize| {
        let mut out = vec![];
        work(start..(start + step).min(count), &mut out);
        out
    };
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..count)
            .step_by(step)
            .map(|start| scope.spawn(move || run(start)))
            .collect();
        let join = |h: std::thread::ScopedJoinHandle<'_, Vec<T>>| match h.join() {
            Ok(part) => part,
            Err(panic) => std::panic::resume_unwind(panic),
        };
        handles.into_iter().flat_map(join).collect()
    })
}

#[derive(Clone, Copy)]
struct Bounds {
    low: Vec3,
    high: Vec3,
}

impl Bounds {
    fn of(points: &[Point]) -> Self {
        let first = Vec3::from(points[0]);
        let start = Self {
            low: first,
            high: first,
        };
        points.iter().fold(start, |b, &p| Self {
            low: b.low.min(p.into()),
            high: b.high.max(p.into()),
        })
    }

    fn union(self, other: Self) -> Self {
        Self {
            low: self.low.min(other.low),
            high: self.high.max(other.high),
        }
    }

    fn meets(&self, other: &Self) -> bool {
        self.low.cmple(other.high).all() && other.low.cmple(self.high).all()
    }

    fn distance_squared(&self, p: DVec3) -> f64 {
        let nearest = p.clamp(self.low.as_dvec3(), self.high.as_dvec3());
        nearest.distance_squared(p)
    }
}

struct Node {
    bounds: Bounds,
    /// A leaf holds `order[first..first + count]`. Otherwise the children are
    /// the next node and `first`.
    first: u32,
    count: u32,
}

/// Box hierarchy over triangles, split at the median.
struct Tree {
    nodes: Vec<Node>,
    order: Vec<u32>,
}

impl Tree {
    fn new(points: &[Point], triangles: &[Face]) -> Self {
        let boxes: Vec<_> = triangles
            .iter()
            .map(|&t| Bounds::of(&corners(points, t)))
            .collect();
        let mut tree = Self {
            nodes: vec![],
            order: (0..triangles.len() as u32).collect(),
        };
        if !triangles.is_empty() {
            tree.split(&boxes, 0..triangles.len());
        }
        tree
    }

    fn split(&mut self, boxes: &[Bounds], range: Range<usize>) {
        let ids = &mut self.order[range.clone()];
        let bounds = ids
            .iter()
            .map(|&i| boxes[i as usize])
            .reduce(Bounds::union)
            .expect("a node has triangles");
        let index = self.nodes.len();
        self.nodes.push(Node {
            bounds,
            first: range.start as u32,
            count: range.len() as u32,
        });
        if range.len() <= 4 {
            return;
        }
        let size = bounds.high - bounds.low;
        let axis = (0..3).fold(0, |a, b| if size[b] > size[a] { b } else { a });
        let center = |i: u32| boxes[i as usize].low[axis] + boxes[i as usize].high[axis];
        let half = range.len() / 2;
        ids.select_nth_unstable_by(half, |&i, &j| {
            center(i).total_cmp(&center(j)).then(i.cmp(&j))
        });
        self.split(boxes, range.start..range.start + half);
        self.nodes[index].first = self.nodes.len() as u32;
        self.nodes[index].count = 0;
        self.split(boxes, range.start + half..range.end);
    }

    fn visit(&self, bounds: Bounds, mut found: impl FnMut(u32)) {
        let mut stack = vec![0];
        while let Some(index) = stack.pop() {
            let Some(node) = self.nodes.get(index) else {
                return;
            };
            if !node.bounds.meets(&bounds) {
                continue;
            }
            if node.count == 0 {
                stack.extend([node.first as usize, index + 1]);
                continue;
            }
            let first = node.first as usize;
            for &t in &self.order[first..first + node.count as usize] {
                found(t);
            }
        }
    }

    /// Times the closed surface wraps around `p`, 0 outside. Counts the
    /// surface above `p`; an edge or corner straight above belongs to exactly
    /// one side because `ahead` is antisymmetric in the ends of an edge.
    fn winding(&self, points: &[Point], triangles: &[Face], p: Point) -> i32 {
        let above = Bounds {
            low: p.into(),
            high: Vec3::new(p[0], p[1], f32::INFINITY),
        };
        let flat = |p: Point| [p[0], p[1]];
        let ahead = |u: Point, v: Point| {
            let side = || orient2(flat(u), flat(v), flat(p));
            if u[1] <= p[1] && p[1] < v[1] {
                i32::from(side() > 0)
            } else if v[1] <= p[1] && p[1] < u[1] {
                -i32::from(side() < 0)
            } else {
                0
            }
        };
        let (mut winding, mut touches) = (0, false);
        self.visit(above, |t| {
            let [a, b, c] = corners(points, triangles[t as usize]);
            let facing = ahead(a, b) + ahead(b, c) + ahead(c, a);
            if facing != 0 {
                let side = orient3(a, b, c, p);
                touches |= side == 0;
                winding += if side == facing { facing } else { 0 };
            }
        });
        if touches { 0 } else { winding }
    }

    fn distance(&self, points: &[Point], triangles: &[Face], p: Point) -> f64 {
        let p = Vec3::from(p).as_dvec3();
        let mut best = f64::INFINITY;
        let mut stack = vec![0];
        while let Some(index) = stack.pop() {
            let node = &self.nodes[index];
            if node.bounds.distance_squared(p) >= best {
                continue;
            }
            if node.count > 0 {
                let first = node.first as usize;
                for &t in &self.order[first..first + node.count as usize] {
                    let t = corners(points, triangles[t as usize]);
                    best = best.min(distance_squared(p, t.map(|p| Vec3::from(p).as_dvec3())));
                }
                continue;
            }
            let [near, far] = [index + 1, node.first as usize];
            let to = |i: usize| self.nodes[i].bounds.distance_squared(p);
            stack.extend(if to(near) <= to(far) {
                [far, near]
            } else {
                [near, far]
            });
        }
        best.sqrt()
    }
}

fn distance_squared(p: DVec3, [a, b, c]: [DVec3; 3]) -> f64 {
    let to_segment = |a: DVec3, b: DVec3| {
        let e = b - a;
        let t = (p - a).dot(e) / e.length_squared().max(f64::MIN_POSITIVE);
        p.distance_squared(a + e * t.clamp(0., 1.))
    };
    let n = (b - a).cross(c - a);
    let within = |a: DVec3, b: DVec3| (b - a).cross(p - a).dot(n) >= 0.;
    if n.length_squared() > 0. && within(a, b) && within(b, c) && within(c, a) {
        return (p - a).dot(n).powi(2) / n.length_squared();
    }
    to_segment(a, b).min(to_segment(b, c)).min(to_segment(c, a))
}

/// Two triangles share a point exactly when a side of one meets the other.
fn triangles_meet(s: &[Point; 3], t: &[Point; 3]) -> bool {
    let sides = |t: &[Point; 3]| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]];
    // Most candidates lie on one side of the other's plane.
    let apart = |s: &[Point; 3], t: &[Point; 3]| {
        let [a, b, c] = t.map(|p| orient3(s[0], s[1], s[2], p));
        a != 0 && a == b && a == c
    };
    if apart(s, t) || apart(t, s) {
        return false;
    }
    sides(s).iter().any(|&[p, q]| segment_meets(p, q, t))
        || sides(t).iter().any(|&[p, q]| segment_meets(p, q, s))
}

/// Closed segment against closed triangle. False for a triangle without area.
fn segment_meets(p: Point, q: Point, t: &[Point; 3]) -> bool {
    let [a, b, c] = *t;
    let (from, to) = (orient3(a, b, c, p), orient3(a, b, c, q));
    if from != 0 && from == to {
        return false;
    }
    if from == 0 && to == 0 {
        // Both in one plane: look along an axis from which the triangle has area.
        return (0..3).any(|axis| {
            let flat = |p: Point| [p[(axis + 1) % 3], p[(axis + 2) % 3]];
            let [a, b, c, p, q] = [a, b, c, p, q].map(flat);
            let front = orient2(a, b, c);
            let has = |p| {
                let sides = [orient2(a, b, p), orient2(b, c, p), orient2(c, a, p)];
                sides.iter().all(|s| *s != -front)
            };
            front != 0
                && (has(p)
                    || has(q)
                    || [[a, b], [b, c], [c, a]]
                        .iter()
                        .any(|&[u, v]| segments_meet(p, q, u, v)))
        });
    }
    let around = [
        orient3(p, q, a, b),
        orient3(p, q, b, c),
        orient3(p, q, c, a),
    ];
    around.iter().any(|s| *s != 0)
        && (around.iter().all(|s| *s >= 0) || around.iter().all(|s| *s <= 0))
}

fn segments_meet(p: [f32; 2], q: [f32; 2], u: [f32; 2], v: [f32; 2]) -> bool {
    let sides = [
        orient2(p, q, u),
        orient2(p, q, v),
        orient2(u, v, p),
        orient2(u, v, q),
    ];
    if sides == [0; 4] {
        return (0..2)
            .all(|k| p[k].min(q[k]) <= u[k].max(v[k]) && u[k].min(v[k]) <= p[k].max(q[k]));
    }
    sides[0] * sides[1] <= 0 && sides[2] * sides[3] <= 0
}

/// Sign of the area of `a`, `b`, `c`: 1 counter-clockwise.
fn orient2(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> i32 {
    let [[ax, ay], [bx, by], [cx, cy]] = [a, b, c].map(|p| p.map(f64::from));
    let (l, r) = ((ax - cx) * (by - cy), (ay - cy) * (bx - cx));
    let area = l - r;
    if area.abs() > 4e-16 * (l.abs() + r.abs()) {
        return if area > 0. { 1 } else { -1 };
    }
    // Products of two f32 are exact in f64.
    let terms = [ax * by, -ay * bx, bx * cy, -by * cx, cx * ay, -cy * ax];
    sum_sign(terms)
}

/// Sign of the volume (a - d) · (b - d) × (c - d): 1 when `d` is behind `a`,
/// `b`, `c`, seen as counter-clockwise from the front.
fn orient3(a: Point, b: Point, c: Point, d: Point) -> i32 {
    let [a, b, c, d] = [a, b, c, d].map(|p| p.map(f64::from));
    let from = |p: [f64; 3]| [p[0] - d[0], p[1] - d[1], p[2] - d[2]];
    let [u, v, w] = [a, b, c].map(from);
    let (mut volume, mut size) = (0., 0.);
    for (x, y, z) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
        let (l, r) = (v[y] * w[z], v[z] * w[y]);
        volume += u[x] * (l - r);
        size += u[x].abs() * (l.abs() + r.abs());
    }
    // Shewchuk's bound for this expression is 7.8e-16.
    if volume.abs() > 1e-15 * size {
        return if volume > 0. { 1 } else { -1 };
    }
    let mut terms = [0.; 48];
    let mut slots = terms.as_chunks_mut::<2>().0.iter_mut();
    for (sign, [p, q, r]) in [
        (1., [a, b, c]),
        (-1., [a, b, d]),
        (1., [a, c, d]),
        (-1., [b, c, d]),
    ] {
        for (x, y, z) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
            for (sign, k, l) in [(sign, y, z), (-sign, z, y)] {
                // The first product is exact, the second leaves a remainder.
                let first = sign * q[k] * r[l];
                let product = first * p[x];
                let slot = slots.next().expect("24 products");
                slot[0] = product;
                slot[1] = first.mul_add(p[x], -product);
            }
        }
    }
    sum_sign(terms)
}

/// Sign of an exact sum, kept as parts that do not overlap (Shewchuk 1997).
fn sum_sign<const N: usize>(terms: [f64; N]) -> i32 {
    let mut parts = [0.; N];
    let mut len = 0;
    for term in terms {
        let mut carry = term;
        let mut kept = 0;
        for i in 0..len {
            let part = parts[i];
            let sum = carry + part;
            let back = sum - carry;
            let error = (carry - (sum - back)) + (part - back);
            if error != 0. {
                parts[kept] = error;
                kept += 1;
            }
            carry = sum;
        }
        if carry != 0. {
            parts[kept] = carry;
            kept += 1;
        }
        len = kept;
    }
    match len {
        0 => 0,
        _ if parts[len - 1] > 0. => 1,
        _ => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{cotton, sheet};
    use super::super::{Rest, Seam};
    use super::*;

    /// Repeatable numbers in 0..1.
    fn noise(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 40) as f32 / (1u64 << 24) as f32
    }

    fn icosphere(rounds: usize, radius: f32) -> (Vec<Point>, Vec<Face>) {
        let mut points = vec![
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec3::NEG_X,
            Vec3::NEG_Y,
            Vec3::NEG_Z,
        ];
        let mut faces: Vec<Face> = vec![
            [0, 1, 2],
            [1, 3, 2],
            [3, 4, 2],
            [4, 0, 2],
            [1, 0, 5],
            [3, 1, 5],
            [4, 3, 5],
            [0, 4, 5],
        ];
        for _ in 0..rounds {
            let mut middle = std::collections::HashMap::new();
            faces = faces
                .iter()
                .flat_map(|&[a, b, c]| {
                    let [ab, bc, ca] = [[a, b], [b, c], [c, a]].map(|[a, b]| {
                        *middle.entry([a.min(b), a.max(b)]).or_insert_with(|| {
                            let p = points[a as usize] + points[b as usize];
                            points.push(p.normalize());
                            points.len() as u32 - 1
                        })
                    });
                    [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
                })
                .collect();
        }
        let points = points.iter().map(|p| (*p * radius).into()).collect();
        (points, faces)
    }

    const FLOOR: [Point; 3] = [[0., 0., 0.], [4., 0., 0.], [0., 4., 0.]];

    fn meet(t: [Point; 3]) -> bool {
        let both = [triangles_meet(&FLOOR, &t), triangles_meet(&t, &FLOOR)];
        assert_eq!(both[0], both[1]);
        // The order of the corners must not matter.
        assert_eq!(both[0], triangles_meet(&[t[2], t[1], t[0]], &FLOOR));
        both[0]
    }

    #[test]
    fn signs_agree_with_integer_arithmetic() {
        let mut seed = 7;
        let mut flat = 0;
        for round in 0..20000 {
            // Large coordinates with tiny differences defeat plain f64 sums.
            let spread = [4, 1 << 12, 1 << 23][round % 3];
            let base = [1i64 << 23, -(1 << 23), 0][round % 3];
            let mut next = || base + (noise(&mut seed) * spread as f32) as i64;
            let mut p: [[i64; 3]; 4] = std::array::from_fn(|_| std::array::from_fn(|_| next()));
            if round % 2 == 0 {
                let [a, b, c] = [p[0], p[1], p[2]];
                p[3] = std::array::from_fn(|k| a[k] + b[k] - c[k]);
            }
            let from = |i: usize, k: usize| (p[i][k] - p[3][k]) as i128;
            let volume: i128 = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
                .iter()
                .map(|&(x, y, z)| from(0, x) * (from(1, y) * from(2, z) - from(1, z) * from(2, y)))
                .sum();
            let scale = 2f32.powi(-20);
            let [a, b, c, d] = p.map(|p| {
                p.map(|v| {
                    let f = v as f32;
                    assert_eq!(f as i64, v);
                    f * scale
                })
            });
            assert_eq!(orient3(a, b, c, d), volume.signum() as i32, "{p:?}");
            flat += usize::from(volume == 0);
            let area = from(0, 0) * from(1, 1) - from(0, 1) * from(1, 0);
            let [a, b, d] = [a, b, d].map(|p| [p[0], p[1]]);
            assert_eq!(orient2(a, b, d), area.signum() as i32);
        }
        assert!(flat >= 10000);
    }

    #[test]
    fn pairs_made_by_hand() {
        let up = |x: f32, y: f32, z: f32| [[x, y, z], [x + 1., y, z + 2.], [x, y + 1., z + 2.]];
        assert!(meet(up(1., 1., -1.)), "through");
        assert!(meet(up(1., 1., 0.)), "corner on the face");
        assert!(meet(up(0., 0., 0.)), "corner on corner");
        assert!(!meet(up(1., 1., 1e-30)), "a hair above");
        assert!(!meet(up(5., 5., -1.)), "beside, through the plane");
        assert!(!meet([[2.5, 2.5, -1.], [2.5, 2.5, 1.], [3., 3., 0.]]));
        // The hypotenuse passes exactly through (2, 2, 0).
        assert!(meet([[2., 2., -1.], [2., 2., 1.], [3., 3., 0.]]));
        let above = 2f32.next_up();
        assert!(!meet([[2., above, -1.], [2., above, 1.], [3., 3., 0.]]));
        assert!(meet([[1., -1., -1.], [1., -1., 1.], [1., 9., 0.]]), "blade");
        // In the same plane.
        assert!(meet([[1., 1., 0.], [2., 1., 0.], [1., 2., 0.]]), "within");
        assert!(meet([[-9., -9., 0.], [99., -9., 0.], [-9., 99., 0.]]));
        assert!(meet([[-1., 1., 0.], [9., 1., 0.], [-1., 2., 0.]]), "across");
        assert!(meet([[4., 0., 0.], [5., 0., 0.], [5., 1., 0.]]), "corner");
        assert!(!meet([[3., 3., 0.], [4., 3., 0.], [3., 4., 0.]]), "beside");
        // A side lying in the face, the rest above.
        assert!(meet([[1., 1., 0.], [2., 1., 0.], [1., 1., 3.]]));
        assert!(!meet([[3., 3., 0.], [4., 3., 0.], [3., 3., 3.]]));
        // One of the two without area still cuts.
        assert!(meet([[1., 1., -1.], [1., 1., 1.], [1., 1., 1.]]));
    }

    #[test]
    fn crossings_match_testing_every_pair() {
        let mut seed = 3;
        for round in 0..6 {
            let (mut points, faces) = sheet(12, 9, [0.27, 0.2], 0.);
            for p in &mut points {
                let lift = [0.002, 0.03, 0.2][round % 3];
                *p = p.map(|v| v + lift * (noise(&mut seed) - 0.5));
            }
            let mut expected = vec![];
            for i in 0..faces.len() {
                for j in i + 1..faces.len() {
                    let shared = faces[i].iter().any(|v| faces[j].contains(v));
                    let [s, t] = [faces[i], faces[j]].map(|t| corners(&points, t));
                    if !shared && triangles_meet(&s, &t) {
                        expected.push([i as u32, j as u32]);
                    }
                }
            }
            assert_eq!(crossings(&points, &faces, &[]), expected);
            assert_eq!(expected.is_empty(), round % 3 == 0, "{}", expected.len());
        }
    }

    #[test]
    fn a_flat_or_folded_sheet_is_clean_and_sewn_edges_are_neighbours() {
        let (points, faces) = sheet(40, 40, [1., 1.], 0.3);
        assert_eq!(crossings(&points, &faces, &[]), Vec::<[u32; 2]>::new());
        let folded = |gap: f32| -> Vec<Point> {
            let fold = |p: &Point| match p[0] > 0. {
                true => [-p[0], p[1], p[2] + gap],
                false => *p,
            };
            points.iter().map(fold).collect()
        };
        assert!(crossings(&folded(1e-6), &faces, &[]).is_empty());
        assert!(crossings(&folded(0.), &faces, &[]).len() > 1600);

        let (n, m) = (points.len() as u32, faces.len());
        let mut both = points.clone();
        both.extend(points.iter().map(|p| [p[0] + 1., p[1], p[2]]));
        let mut all = faces.clone();
        all.extend(faces.iter().map(|t| t.map(|v| v + n)));
        let seams: Vec<_> = (0..41).map(|j| [j * 41 + 40, n + j * 41]).collect();
        assert!(!crossings(&both, &all, &[]).is_empty());
        assert!(crossings(&both, &all, &seams).is_empty());

        let mut g = Garment::new("two", both.clone(), all, cotton());
        g.seams = vec![Seam {
            pairs: seams,
            start_frame: 0,
            frames: 0,
        }];
        g.rest = Rest::Shape {
            positions: both.clone(),
            warp: [0., 1., 0.],
        };
        let cloth = Cloth::new(&[g]).unwrap();
        assert_eq!(cloth.triangles.len(), 2 * m);
        assert!((cloth.masses.iter().sum::<f32>() - 0.24).abs() < 1e-5);
        let q = cloth.quality(&both, &[]).unwrap();
        assert!(q.crossings.is_empty() && q.strain.edge.p99_both_ways() < 1e-4);
    }

    #[test]
    fn inside_and_through_a_body() {
        let (body, shell) = icosphere(4, 0.5);
        let mut seed = 11;
        let mut points: Vec<Point> = (0..4000)
            .map(|_| std::array::from_fn(|_| 1.2 * noise(&mut seed) - 0.6))
            .collect();
        // Straight below corners and edges of the sphere, and on them.
        points.extend([[0.; 3], [0., 0., -0.6], [0., 0., 0.5], [0.1, 0., 0.]]);
        let hit = penetration(&points, &[], &body, &shell).unwrap();
        for (i, p) in points.iter().enumerate() {
            let r = Vec3::from(*p).length();
            // The faces lie up to 1.5 mm within the round sphere.
            if !(0.498..0.5).contains(&r) {
                let found = hit.vertices.binary_search(&(i as u32)).is_ok();
                assert_eq!(found, r < 0.498, "{p:?}");
            }
        }
        assert!((0.498..0.5).contains(&hit.depth), "{}", hit.depth);

        let mut open = shell.clone();
        open.pop();
        assert!(penetration(&points, &[], &body, &open).is_err());

        let quad = |z: f32| vec![[-2., -2., z], [2., -2., z], [2., 2., z], [-2., 2., z]];
        let faces = [[0, 1, 2], [0, 2, 3]];
        let cut = penetration(&quad(0.1), &faces, &body, &shell).unwrap();
        assert!(cut.vertices.is_empty() && cut.edges == [[0, 2]]);
        // A corner of the body through the middle of a face: no cloth edge is hit.
        let [a, b, c] = [[-2., -1., 0.49], [2., -1., 0.49], [0., 4., 0.49]];
        let poked = penetration(&[a, b, c], &[[0, 1, 2]], &body, &shell).unwrap();
        assert!(poked.edges.is_empty() && poked.vertices.is_empty());
        assert!(!poked.triangles.is_empty() && !poked.is_clear());
        assert!(
            penetration(&quad(0.500001), &faces, &body, &shell)
                .unwrap()
                .is_clear()
        );
    }

    #[test]
    fn strain_reads_warp_weft_shear_and_area() {
        let (points, faces) = sheet(9, 7, [0.9, 0.7], 0.);
        let rest: Vec<[Vec2; 3]> = faces
            .iter()
            .map(|&t| corners(&points, t).map(|p| Vec2::new(p[0], p[1])))
            .collect();
        let turn = glam::Quat::from_euler(glam::EulerRot::XYZ, 0.3, -1.1, 2.);
        let posed = |f: &dyn Fn(Vec3) -> Vec3| -> Vec<Point> {
            let pose = |p: &Point| (turn * f((*p).into())).into();
            points.iter().map(pose).collect()
        };
        let near = |s: Spread, v: f32| {
            assert!(
                (s.min - v).abs() < 2e-5 && (s.max - v).abs() < 2e-5,
                "{s:?} {v}"
            );
        };
        let still = strain(&posed(&|p| p), &faces, &rest);
        for s in [still.warp, still.weft, still.shear, still.area, still.edge] {
            near(s, 0.);
        }
        let pulled = posed(&|p| Vec3::new(p.x * 0.96, p.y * 1.03, p.z));
        let s = strain(&pulled, &faces, &rest);
        near(s.warp, 0.03);
        near(s.weft, -0.04);
        near(s.shear, 0.);
        near(s.area, 0.96 * 1.03 - 1.);
        assert!((s.edge.min + 0.04).abs() < 2e-5 && (s.edge.max - 0.03).abs() < 2e-5);
        assert!((s.warp.p99_both_ways() - 0.03).abs() < 2e-5);
        assert!((s.weft.p99_both_ways() - 0.04).abs() < 2e-5);
        let sheared = posed(&|p| Vec3::new(p.x + 0.1 * p.y, p.y, p.z));
        let s = strain(&sheared, &faces, &rest);
        near(s.weft, 0.);
        near(s.area, 0.);
        near(s.shear, 0.1f32.atan().sin());
        near(s.warp, 1.01f32.sqrt() - 1.);
    }

    #[test]
    fn folds_tell_a_roll_from_a_crease() {
        let (points, faces) = sheet(40, 10, [1., 0.25], 0.);
        assert_eq!(folds(&points, &faces).angle.max, 0.);
        let radius = 0.2;
        let roll = |p: &Point| {
            let a = p[0] / radius;
            [radius * a.sin(), p[1], radius * a.cos()]
        };
        let rolled = folds(&points.iter().map(roll).collect::<Vec<_>>(), &faces);
        assert!((rolled.curvature.max - 5.).abs() < 0.02, "{rolled:?}");
        let crease = |p: &Point| {
            let x = p[0].max(0.);
            [p[0].min(0.) + 0.6 * x, p[1], 0.8 * x]
        };
        let creased = folds(&points.iter().map(crease).collect::<Vec<_>>(), &faces);
        assert!((creased.angle.max - 0.6f32.acos()).abs() < 1e-4);
        assert!(creased.sharpness > 0.999 && rolled.sharpness < 0.2);
    }

    #[test]
    fn motion_of_a_thrown_and_a_spinning_sheet() {
        let (points, _) = sheet(10, 10, [1., 1.], 0.);
        let masses = vec![0.01; points.len()];
        let total: f64 = masses.iter().map(|m| f64::from(*m)).sum();
        let moved: Vec<Point> = points.iter().map(|p| [p[0] + 0.02, p[1], p[2]]).collect();
        let m = motion(&points, &moved, &masses, 0.01);
        assert!((m.kinetic - 0.5 * total * 4.).abs() < 1e-4);
        assert!((m.momentum.x - 2. * total).abs() < 1e-4 && m.angular.length() < 1e-5);
        let half = 0.005f32;
        let turned = |a: f32| -> Vec<Point> {
            let q = glam::Quat::from_rotation_z(a);
            points.iter().map(|p| (q * Vec3::from(*p)).into()).collect()
        };
        let m = motion(&turned(-half), &turned(half), &masses, 0.01);
        let inertia: f64 = points
            .iter()
            .map(|p| 0.01 * f64::from(p[0] * p[0] + p[1] * p[1]))
            .sum();
        assert!((m.angular.z - inertia).abs() < 1e-3 * inertia, "{m:?}");
        assert!((m.kinetic - 0.5 * inertia).abs() < 1e-3 * inertia);
        assert!(m.momentum.length() < 1e-5);
    }
}
