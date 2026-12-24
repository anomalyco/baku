//! Garments joined into one indexed mesh, with everything stages need about
//! the cloth at rest. Vertex and triangle ids are global.
use super::{Garment, Material, Rest, RestFold};
use crate::{Face, Point, Result};
use glam::{Vec2, Vec3};
use std::collections::HashMap;
use std::ops::Range;

/// Two triangles sharing the edge `ids[0]`–`ids[1]`, with opposite corners
/// `ids[2]` in the first and `ids[3]` in the second.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)] // Until every stage has landed.
pub(crate) struct Hinge {
    pub ids: [u32; 4],
    pub triangles: [u32; 2],
    /// Signed fold angle at rest, radians.
    pub angle: f32,
    /// Bending rigidity relative to the fabric.
    pub stiffness: f32,
}

#[derive(Clone, Debug)]
#[allow(dead_code)] // Until every stage has landed.
pub(crate) struct SeamPair {
    pub ids: [u32; 2],
    /// Index over the seams of all garments.
    pub seam: u32,
    pub start_frame: u32,
    pub frames: u32,
    /// Gap that counts as closed, m.
    pub reach: f32,
}

/// One side of an edge: a triangle of a garment and its opposite corner.
#[derive(Clone, Copy)]
struct Side {
    edge: [u32; 2],
    corner: u32,
    triangle: u32,
}

/// A closed seam is not a constraint: its vertices are one vertex here, with
/// their joint mass, and the cloth is continuous across it. `seams` holds the
/// pairs that are still apart.
pub(crate) struct Assembly {
    pub positions: Vec<Point>,
    pub triangles: Vec<Face>,
    pub ranges: Vec<Range<usize>>,
    /// Vertex here of every vertex of the garments as given.
    pub vertex_of: Vec<u32>,
    /// Given vertex whose target each vertex follows where it is held.
    pub target_of: Vec<u32>,
    /// Worn order of the garment each vertex belongs to.
    pub layers: Vec<u32>,
    pub pins: Vec<f32>,
    /// Of the free vertex, also where a pin holds it.
    pub inverse_mass: Vec<f32>,
    pub materials: Vec<Material>,
    pub triangle_material: Vec<u32>,
    /// Flat rest shape of every triangle in metres, x weft, y warp, elastic applied.
    pub corners: Vec<[Vec2; 3]>,
    pub hinges: Vec<Hinge>,
    pub seams: Vec<SeamPair>,
    pub chambers: Vec<super::Chamber>,
}

/// Signed dihedral angle over the edge `a`–`b`; 0 is flat.
pub(crate) fn fold_angle(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> f32 {
    let e = b - a;
    let l = e.cross(c - a);
    let r = (d - a).cross(e);
    e.normalize_or_zero().dot(l.cross(r)).atan2(l.dot(r))
}

/// Seams that need no closing.
pub(crate) fn closed_from_start(garments: &[Garment]) -> Vec<bool> {
    let seams = garments.iter().flat_map(|g| &g.seams);
    seams.map(|s| s.start_frame + s.frames == 0).collect()
}

/// Numbers vertices joined by `pairs` alike, in input order.
pub(crate) fn join(n: usize, pairs: impl Iterator<Item = [u32; 2]>) -> (Vec<u32>, usize) {
    fn first(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    let mut parent: Vec<u32> = (0..n as u32).collect();
    for [a, b] in pairs {
        let (a, b) = (first(&mut parent, a), first(&mut parent, b));
        parent[a.max(b) as usize] = a.min(b);
    }
    let mut count = 0;
    let mut ids = vec![0; n];
    for i in 0..n {
        let k = first(&mut parent, i as u32) as usize;
        ids[i] = if k == i {
            count += 1;
            count as u32 - 1
        } else {
            ids[k]
        };
    }
    (ids, count)
}

impl Assembly {
    pub fn new(garments: &[Garment]) -> Result<Self> {
        Self::sewn(garments, &closed_from_start(garments))
    }

    /// `closed` tells for every seam whether it is one row of vertices by now.
    /// Triangles keep their numbers and hinges only gain new ones at the end.
    pub fn sewn(garments: &[Garment], closed: &[bool]) -> Result<Self> {
        if garments.is_empty() {
            return Err("cloth needs a garment".into());
        }
        let mut out = Self {
            positions: vec![],
            triangles: vec![],
            ranges: vec![],
            vertex_of: vec![],
            target_of: vec![],
            layers: vec![],
            pins: vec![],
            inverse_mass: vec![],
            materials: vec![],
            triangle_material: vec![],
            corners: vec![],
            hinges: vec![],
            seams: vec![],
            chambers: vec![],
        };
        let mut first = 0;
        let mut joints = vec![];
        for g in garments {
            g.validate()?;
            let closed = &closed[first..first + g.seams.len()];
            joints.extend(out.add(g, first as u32, closed)?);
            first += g.seams.len();
        }
        out.hinges.append(&mut joints);
        Ok(out)
    }

    /// Returns the hinges across closed seams.
    fn add(&mut self, g: &Garment, first_seam: u32, closed: &[bool]) -> Result<Vec<Hinge>> {
        let bad = |what: String| format!("garment '{}': {what}", g.name);
        let n = g.positions.len();
        let base = self.positions.len() as u32;
        let given = self.vertex_of.len() as u32;
        let first_triangle = self.triangles.len() as u32;
        let first_material = self.materials.len() as u32;
        let or_one = |values: &[f32], i: usize| values.get(i).copied().unwrap_or(1.);
        let sewn = g.seams.iter().zip(closed).filter(|(_, closed)| **closed);
        let (own, count) = join(n, sewn.flat_map(|(s, _)| s.pairs.iter().copied()));
        let id = |i: u32| base + own[i as usize];
        let key = |a: u32, b: u32| [a.min(b), a.max(b)];
        let mut mass = vec![0f32; n];
        let mut sides: HashMap<[u32; 2], (Side, bool)> = HashMap::new();
        let creases: HashMap<[u32; 2], &super::Crease> = g
            .creases
            .iter()
            .map(|c| (key(c.edge[0], c.edge[1]), c))
            .collect();
        let shape: &[Point] = match &g.rest {
            Rest::Shape { positions, .. } => positions,
            Rest::Pattern { .. } => &g.positions,
        };
        let at = |i: u32| Vec3::from(shape[i as usize]);
        let hinge = |first: &Side, second: &Side| {
            let ([a, b], [p, q]) = (second.edge, first.edge);
            let crease = creases.get(&key(a, b)).or(creases.get(&key(p, q)));
            // Panels that lie apart in the rest shape are sewn flat.
            let near = |i: u32, j: u32| {
                at(i).distance_squared(at(j)) <= 1e-6 * at(a).distance_squared(at(b))
            };
            let whole = near(p, a) && near(q, b) || near(p, b) && near(q, a);
            // The second triangle runs along the edge the other way round.
            let ids = [b, a, first.corner, second.corner];
            let angle = match (crease, g.folds) {
                (Some(crease), _) => crease.angle,
                (None, RestFold::FromShape) if whole => {
                    fold_angle(at(ids[0]), at(ids[1]), at(ids[2]), at(ids[3]))
                }
                (None, _) => 0.,
            };
            let own = 0.5 * (or_one(&g.stiffness, a as usize) + or_one(&g.stiffness, b as usize));
            Hinge {
                ids: ids.map(id),
                triangles: [first.triangle, second.triangle],
                angle,
                stiffness: own * crease.map_or(1., |c| c.stiffness),
            }
        };
        for (t, face) in g.triangles.iter().enumerate() {
            let mut flat = match &g.rest {
                Rest::Pattern { corners } => corners[t].map(Vec2::from),
                Rest::Shape { warp, .. } => {
                    let [a, b, c] = face.map(at);
                    let normal = (b - a).cross(c - a).normalize_or_zero();
                    let along = Vec3::from(*warp);
                    let mut y = along - normal * normal.dot(along);
                    if y.length_squared() < 1e-6 * along.length_squared() {
                        y = normal.any_orthogonal_vector();
                    }
                    let y = y.normalize_or_zero();
                    let x = y.cross(normal);
                    [a, b, c].map(|p| Vec2::new((p - a).dot(x), (p - a).dot(y)))
                }
            };
            let area = 0.5 * (flat[1] - flat[0]).perp_dot(flat[2] - flat[0]).abs();
            if !(area > 1e-12) {
                return Err(bad(format!("triangle {t} has no area at rest")));
            }
            let local = g.triangle_material.get(t).copied().unwrap_or(0);
            let density = g.materials[local as usize].kg_m2;
            for &i in face {
                mass[i as usize] += area * density / 3.;
            }
            if !g.elastic.is_empty() {
                let scale = face.iter().fold(Vec2::ZERO, |s, &i| {
                    let [warp, weft] = g.elastic[i as usize];
                    s + Vec2::new(weft, warp)
                }) / 3.;
                flat = flat.map(|p| p * scale);
            }
            self.corners.push(flat);
            let ids = face.map(id);
            if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
                return Err(bad(format!("a seam closes triangle {t} onto itself")));
            }
            self.triangles.push(ids);
            self.triangle_material.push(first_material + local);
            for side in edges(face, first_triangle + t as u32) {
                let [a, b] = side.edge;
                match sides.get_mut(&key(a, b)) {
                    None => {
                        sides.insert(key(a, b), (side, true));
                    }
                    Some((_, false)) => {
                        return Err(bad(format!("edge {a}-{b} joins more than two triangles")));
                    }
                    Some((other, open)) => {
                        *open = false;
                        self.hinges.push(hinge(other, &side));
                    }
                }
            }
        }
        let mut joints = vec![];
        if count < n {
            // Where three or more panels meet there is no single fold to resist.
            let mut rows: Vec<Vec<Side>> = vec![];
            let mut row_of: HashMap<[u32; 2], usize> = HashMap::new();
            for (t, face) in g.triangles.iter().enumerate() {
                for side in edges(face, first_triangle + t as u32) {
                    let [a, b] = side.edge;
                    if sides[&key(a, b)].1 {
                        let row = *row_of.entry(key(id(a), id(b))).or_insert(rows.len());
                        if row == rows.len() {
                            rows.push(vec![]);
                        }
                        rows[row].push(side);
                    }
                }
            }
            for row in &rows {
                if let [first, second] = &row[..]
                    && id(first.corner) != id(second.corner)
                {
                    joints.push(hinge(first, second));
                }
            }
        }
        if let Some(i) = mass.iter().position(|m| !(*m > 0.)) {
            return Err(bad(format!("vertex {i} belongs to no triangle")));
        }
        let mut total = vec![0f32; count];
        let mut center = vec![Vec3::ZERO; count];
        let mut holder = vec![u32::MAX; count];
        let pin = |i: usize| g.pins.get(i).copied().unwrap_or(0.);
        for (i, &k) in own.iter().enumerate() {
            let k = k as usize;
            if holder[k] == u32::MAX {
                holder[k] = i as u32;
                center[k] = g.positions[i].into();
            } else if pin(i) > pin(holder[k] as usize) {
                holder[k] = i as u32;
            }
            total[k] += mass[i];
            // Exact where the points already agree.
            let away = Vec3::from(g.positions[i]) - center[k];
            center[k] += away * (mass[i] / total[k]);
        }
        self.inverse_mass.extend(total.iter().map(|m| 1. / m));
        self.positions.extend(center.iter().map(|p| p.to_array()));
        self.pins.extend(holder.iter().map(|&i| pin(i as usize)));
        self.target_of.extend(holder.iter().map(|i| given + i));
        self.vertex_of.extend(own.iter().map(|i| base + i));
        self.ranges.push(base as usize..self.positions.len());
        self.layers.extend(std::iter::repeat_n(g.layer, count));
        self.materials.extend(g.materials.iter().cloned());
        let thickest = g.materials.iter().fold(0f32, |t, m| t.max(m.thickness));
        for ((k, seam), _) in (first_seam..)
            .zip(&g.seams)
            .zip(closed)
            .filter(|(_, closed)| !**closed)
        {
            let pairs = seam.pairs.iter().map(|p| p.map(id));
            self.seams
                .extend(pairs.filter(|[a, b]| a != b).map(|ids| SeamPair {
                    ids,
                    seam: k,
                    start_frame: seam.start_frame,
                    frames: seam.frames,
                    reach: 2. * thickest,
                }));
        }
        self.chambers
            .extend(g.chambers.iter().map(|c| super::Chamber {
                triangles: c.triangles.iter().map(|t| first_triangle + t).collect(),
                ..c.clone()
            }));
        Ok(joints)
    }
}

fn edges(face: &Face, triangle: u32) -> [Side; 3] {
    [0, 1, 2].map(|k| Side {
        edge: [face[k], face[(k + 1) % 3]],
        corner: face[(k + 2) % 3],
        triangle,
    })
}

#[test]
fn a_closed_seam_is_one_row_of_vertices_with_a_fold_across() {
    let quad = |x: f32| [[x, 0., 0.], [x + 1., 0., 0.], [x + 1., 0., 1.], [x, 0., 1.]];
    let points = [quad(0.), quad(3.)].concat();
    let faces = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
    let mut g = Garment::new("panels", points, faces, super::testing::cotton());
    g.pins = vec![0., 0., 0., 0., 0., 0., 0., 0.5];
    g.seams = vec![super::Seam {
        pairs: vec![[1, 4], [2, 7]],
        start_frame: 2,
        frames: 10,
    }];
    let apart = Assembly::new(std::slice::from_ref(&g)).unwrap();
    assert_eq!((apart.positions.len(), apart.seams.len()), (8, 2));
    let sewn = Assembly::sewn(std::slice::from_ref(&g), &[true]).unwrap();
    assert_eq!((sewn.positions.len(), sewn.seams.len()), (6, 0));
    assert_eq!(sewn.vertex_of, [0, 1, 2, 3, 1, 4, 5, 2]);
    assert_eq!((sewn.pins[2], sewn.target_of[2]), (0.5, 7));
    // A third and two thirds of a square metre meet at the row's ends.
    let mass = |i: usize| 1. / sewn.inverse_mass[i];
    assert!((mass(1) - 0.12 * (1. / 6. + 1. / 3.)).abs() < 1e-6);
    assert!((sewn.positions[1][0] - (1. + 2. * 2. / 3.)).abs() < 1e-6);
    assert_eq!(sewn.hinges.len(), 3);
    let across = sewn.hinges[2];
    assert_eq!((across.angle, across.triangles), (0., [0, 3]));

    let same = |a: &Hinge, b: &Hinge| a.triangles == b.triangles && a.angle == b.angle;
    assert!(
        apart
            .hinges
            .iter()
            .zip(&sewn.hinges)
            .all(|(a, b)| same(a, b))
    );

    g.seams[0].pairs = vec![[0, 1]];
    let error = Assembly::sewn(&[g], &[true]).err().unwrap();
    assert!(error.contains("triangle 0"), "{error}");
}
#[test]
fn a_folded_pair_keeps_its_angle_and_a_crease_overrides_it() {
    let points = vec![[0., 0., 0.], [1., 0., 0.], [0.5, 1., 0.], [0.5, 0., 1.]];
    let mut g = Garment::new(
        "fold",
        points,
        vec![[0, 1, 2], [1, 0, 3]],
        super::testing::cotton(),
    );
    let folded = Assembly::new(std::slice::from_ref(&g)).unwrap().hinges[0];
    assert!((folded.angle.abs() - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
    g.folds = RestFold::Flat;
    assert_eq!(
        Assembly::new(std::slice::from_ref(&g)).unwrap().hinges[0].angle,
        0.
    );
    g.creases = vec![super::Crease {
        edge: [1, 0],
        angle: 2.,
        stiffness: 5.,
    }];
    let pressed = Assembly::new(&[g]).unwrap().hinges[0];
    assert_eq!((pressed.angle, pressed.stiffness), (2., 5.));
}
