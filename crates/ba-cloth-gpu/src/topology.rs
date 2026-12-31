use crate::{Fabric, Face, Point, Result, faces, points};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::collections::HashMap;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Constraint {
    ids: [u32; 4],
    // Hinge only: coefficients B,C, scaled compliance, rest curvature.
    fit: [f32; 4],
    // rest, compliance, lambda (reset in first sweep), unused
    data: [f32; 4],
}
#[derive(Debug)]
pub(crate) struct Batch {
    pub start: u32,
    pub count: u32,
    pub bend: bool,
}
pub struct Topology {
    pub(crate) rest: Vec<Point>,
    pub(crate) inv: Vec<f32>,
    pub(crate) pins: Vec<f32>,
    pub(crate) constraints: Vec<Constraint>,
    pub(crate) batches: Vec<Batch>,
    pub(crate) incident: Vec<u32>,
    pub(crate) fabric: Fabric,
    pub area: f32,
    pub edges: usize,
    pub hinges: usize,
}
fn key(i: u32, j: u32) -> (u32, u32) {
    (i.min(j), i.max(j))
}

// Never iterate a hash table: first occurrence in face order determines
// constraint order, even with randomized hashing.
struct Colors {
    masks: Vec<u128>,
    groups: Vec<Vec<Constraint>>,
}
impl Colors {
    fn new(n: usize) -> Self {
        Self {
            masks: vec![0; n],
            groups: vec![],
        }
    }
    fn add(
        &mut self,
        ids: [u32; 4],
        rest: f32,
        compliance: f32,
        len: usize,
        fit: [f32; 4],
    ) -> Result<()> {
        let active = &ids[..len];
        let color = active
            .iter()
            .fold(0u128, |mask, &i| mask | self.masks[i as usize])
            .trailing_ones() as usize;
        if color >= 128 {
            return Err("cloth valence exceeds 128 colors; simplify the mesh".into());
        }
        for &i in active {
            self.masks[i as usize] |= 1 << color;
        }
        if color == self.groups.len() {
            self.groups.push(vec![]);
        }
        self.groups[color].push(Constraint {
            ids,
            fit,
            data: [rest, compliance, 0., 0.],
        });
        Ok(())
    }
}
impl Topology {
    /// `structural` contains original polygon boundaries. Triangulation
    /// diagonals use shear compliance. Empty means all sides are structural.
    pub fn new(
        rest: &[Point],
        triangles: &[Face],
        structural: &[[u32; 2]],
        pins: &[f32],
        fabric: Fabric,
    ) -> Result<Self> {
        let n = rest.len();
        let incident_words = n
            .checked_add(1)
            .and_then(|v| triangles.len().checked_mul(6).and_then(|t| v.checked_add(t)));
        if n == 0
            || triangles.is_empty()
            || u32::try_from(n).is_err()
            || u32::try_from(triangles.len()).is_err()
            || incident_words.is_none_or(|words| u32::try_from(words).is_err())
            || pins.len() != n
            || !pins.iter().all(|v| (0.0..=1.).contains(v))
            || !(1e-6..=1e5).contains(&fabric.kg_m2)
            || ![
                fabric.stretch,
                fabric.shear,
                fabric.bend,
                fabric.drag,
                fabric.lift,
                fabric.friction,
            ]
            .iter()
            .all(|x| (0.0..=1e9).contains(x))
        {
            return Err("invalid cloth dimensions, weights or fabric".into());
        }
        points(rest, n)?;
        faces(triangles, n)?;
        let pos = |i: u32| Vec3::from(rest[i as usize]);
        let mut sides = HashMap::with_capacity(triangles.len() * 2);
        for &[a, b] in structural {
            sides.insert(key(a, b), None);
        }
        let mut edge = Colors::new(n);
        let mut bend = Colors::new(n);
        let mut mass = vec![0.; n];
        let mut incident = vec![0u32; n + 1 + triangles.len() * 2 * 3];
        let mut area = 0.;
        for &[i, j, k] in triangles {
            let a = 0.5 * (pos(j) - pos(i)).cross(pos(k) - pos(i)).length();
            if a < 1e-12 {
                return Err("degenerate cloth triangle".into());
            }
            area += a;
            for (u, v, w) in [(i, j, k), (j, k, i), (k, i, j)] {
                mass[u as usize] += a * fabric.kg_m2 / 3.;
                incident[u as usize + 1] += 2;
                let e = pos(v) - pos(u);
                let side = key(u, v);
                let shear = !structural.is_empty() && !sides.contains_key(&side);
                let slot = sides.entry(side).or_default();
                match *slot {
                    None => {
                        edge.add(
                            [u, v, 0, 0],
                            e.length(),
                            if shear { fabric.shear } else { fabric.stretch },
                            2,
                            [0.; 4],
                        )?;
                        *slot = Some(w);
                    }
                    Some(u32::MAX) => return Err("non-manifold cloth edge".into()),
                    Some(t) => {
                        if w == t {
                            return Err("duplicate triangle".into());
                        }
                        let l = e.cross(pos(w) - pos(u));
                        let r = (pos(t) - pos(u)).cross(e);
                        let angle = e.normalize().dot(l.cross(r)).atan2(l.dot(r));
                        // For a yielding anchor fit use a rest-linear curvature
                        // stencil. The opposite heights cancel on a flat cloth;
                        // remove the component along the shared edge as well.
                        let x = pos(w) - pos(u);
                        let y = pos(t) - pos(u);
                        let h0 = l.length() / e.length();
                        let h1 = r.length() / e.length();
                        let c = h1 / (h0 + h1);
                        let d = 1. - c;
                        let b = -(x * c + y * d).dot(e) / e.length_squared();
                        let rest_curve = (e * b + x * c + y * d).length();
                        let h = h0 * c;
                        bend.add(
                            [u, v, w, t],
                            angle,
                            fabric.bend,
                            4,
                            [b, c, fabric.bend * h * h, rest_curve],
                        )?;
                        *slot = Some(u32::MAX);
                    }
                }
            }
        }
        // CSR offsets point into the same buffer as the ordered pairs.
        incident[0] = (n + 1) as u32;
        for i in 1..=n {
            incident[i] += incident[i - 1];
        }
        let mut cursor = incident[..n].to_vec();
        for &[i, j, k] in triangles {
            for (u, v, w) in [(i, j, k), (j, k, i), (k, i, j)] {
                let p = &mut cursor[u as usize];
                incident[*p as usize..*p as usize + 2].copy_from_slice(&[v, w]);
                *p += 2;
            }
        }
        // Multi-source shortest paths give unilateral long-range attachments.
        // A free component has no tether. Positive floats sort by their bits.
        let mut queue = std::collections::BinaryHeap::new();
        let mut paths = vec![(f32::INFINITY, u32::MAX); n];
        for (i, &weight) in pins.iter().enumerate() {
            if weight == 1. {
                paths[i] = (0., i as u32);
                queue.push(std::cmp::Reverse((0u32, i)));
            }
        }
        while let Some(std::cmp::Reverse((bits, i))) = queue.pop() {
            let (distance, anchor) = paths[i];
            if distance.to_bits() != bits {
                continue;
            }
            for &other in &incident[incident[i] as usize..incident[i + 1] as usize] {
                let j = other as usize;
                let candidate = distance + pos(i as u32).distance(pos(other));
                if candidate < paths[j].0 {
                    paths[j] = (candidate, anchor);
                    queue.push(std::cmp::Reverse((candidate.to_bits(), j)));
                }
            }
        }
        for (distance, index) in paths {
            incident.extend([index, distance.to_bits()]);
        }
        // Material coordinates for self contact. Keep disconnected panels
        // independent: they may start overlapped and need the full clearance.
        let mut component = vec![u32::MAX; n];
        let mut stack = Vec::new();
        for root in 0..n {
            if component[root] != u32::MAX {
                continue;
            }
            component[root] = root as u32;
            stack.push(root);
            while let Some(i) = stack.pop() {
                for &j in &incident[incident[i] as usize..incident[i + 1] as usize] {
                    if component[j as usize] == u32::MAX {
                        component[j as usize] = root as u32;
                        stack.push(j as usize);
                    }
                }
            }
        }
        for (p, id) in rest.iter().zip(component) {
            incident.extend(p.map(f32::to_bits));
            incident.push(id);
        }
        let mut inv = Vec::with_capacity(n);
        for (&m, &p) in mass.iter().zip(pins) {
            if m <= 0. {
                return Err("loose cloth vertex".into());
            }
            inv.push(if p == 1. { 0. } else { 1. / m });
        }
        let mut constraints = vec![];
        let mut batches = vec![];
        let mut edges = 0;
        for (bend, groups) in [(false, edge.groups), (true, bend.groups)] {
            for group in groups {
                if !bend {
                    edges += group.len();
                }
                batches.push(Batch {
                    start: constraints.len() as u32,
                    count: group.len() as u32,
                    bend,
                });
                constraints.extend(group);
            }
        }
        Ok(Self {
            rest: rest.to_vec(),
            inv,
            pins: pins.to_vec(),
            hinges: constraints.len() - edges,
            edges,
            area,
            incident,
            constraints,
            batches,
            fabric,
        })
    }
    pub fn colors(&self) -> [usize; 2] {
        let n = self.batches.iter().filter(|b| !b.bend).count();
        [n, self.batches.len() - n]
    }
}

#[test]
fn batches_are_disjoint() {
    let t = Topology::new(
        &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]],
        &[[0, 1, 2], [2, 1, 3]],
        &[[0, 1], [0, 2], [1, 3], [2, 3]],
        &[0.; 4],
        crate::PRESETS[0],
    )
    .unwrap();
    assert_eq!((t.edges, t.hinges), (5, 1));
    assert_eq!(
        t.constraints
            .iter()
            .filter(|c| c.data[1] == t.fabric.shear)
            .count(),
        1
    );
    for b in t.batches {
        let mut used = std::collections::HashSet::new();
        for c in &t.constraints[b.start as usize..(b.start + b.count) as usize] {
            for i in &c.ids[..if b.bend { 4 } else { 2 }] {
                assert!(used.insert(*i));
            }
        }
    }
}
