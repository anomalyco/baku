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
    pub start_frame: u32,
    pub frames: u32,
}

pub(crate) struct Assembly {
    pub positions: Vec<Point>,
    pub triangles: Vec<Face>,
    pub ranges: Vec<Range<usize>>,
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

impl Assembly {
    pub fn new(garments: &[Garment]) -> Result<Self> {
        if garments.is_empty() {
            return Err("cloth needs a garment".into());
        }
        let mut out = Self {
            positions: vec![],
            triangles: vec![],
            ranges: vec![],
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
        for g in garments {
            g.validate()?;
            out.add(g)?;
        }
        Ok(out)
    }

    fn add(&mut self, g: &Garment) -> Result<()> {
        let bad = |what: String| format!("garment '{}': {what}", g.name);
        let n = g.positions.len();
        let base = self.positions.len() as u32;
        let first_triangle = self.triangles.len() as u32;
        let first_material = self.materials.len() as u32;
        let or_one = |values: &[f32], i: usize| values.get(i).copied().unwrap_or(1.);
        let mut mass = vec![0f32; n];
        let mut sides: HashMap<[u32; 2], (u32, u32)> = HashMap::new();
        let creases: HashMap<[u32; 2], &super::Crease> = g
            .creases
            .iter()
            .map(|c| ([c.edge[0].min(c.edge[1]), c.edge[0].max(c.edge[1])], c))
            .collect();
        let shape: &[Point] = match &g.rest {
            Rest::Shape { positions, .. } => positions,
            Rest::Pattern { .. } => &g.positions,
        };
        let at = |i: u32| Vec3::from(shape[i as usize]);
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
            self.triangles.push(face.map(|i| base + i));
            self.triangle_material.push(first_material + local);
            for k in 0..3 {
                let [a, b, c] = [face[k], face[(k + 1) % 3], face[(k + 2) % 3]];
                let key = [a.min(b), a.max(b)];
                let t = first_triangle + t as u32;
                match sides.insert(key, (c, t)) {
                    None => {}
                    Some((_, u32::MAX)) => {
                        return Err(bad(format!("edge {a}-{b} joins more than two triangles")));
                    }
                    Some((other, first)) => {
                        sides.insert(key, (0, u32::MAX));
                        let crease = creases.get(&key);
                        // The second triangle runs along the edge the other way round.
                        let ids = [b, a, other, c];
                        let angle = match (crease, g.folds) {
                            (Some(crease), _) => crease.angle,
                            (None, RestFold::Flat) => 0.,
                            (None, RestFold::FromShape) => {
                                fold_angle(at(ids[0]), at(ids[1]), at(ids[2]), at(ids[3]))
                            }
                        };
                        let own = 0.5
                            * (or_one(&g.stiffness, a as usize) + or_one(&g.stiffness, b as usize));
                        self.hinges.push(Hinge {
                            ids: ids.map(|i| base + i),
                            triangles: [first, t],
                            angle,
                            stiffness: own * crease.map_or(1., |c| c.stiffness),
                        });
                    }
                }
            }
        }
        for (i, m) in mass.iter().enumerate() {
            if !(*m > 0.) {
                return Err(bad(format!("vertex {i} belongs to no triangle")));
            }
            self.inverse_mass.push(1. / m);
        }
        self.positions.extend(&g.positions);
        self.ranges.push(base as usize..self.positions.len());
        self.layers.extend(std::iter::repeat_n(g.layer, n));
        if g.pins.is_empty() {
            self.pins.extend(std::iter::repeat_n(0., n));
        } else {
            self.pins.extend(&g.pins);
        }
        self.materials.extend(g.materials.iter().cloned());
        for seam in &g.seams {
            self.seams.extend(seam.pairs.iter().map(|p| SeamPair {
                ids: p.map(|i| base + i),
                start_frame: seam.start_frame,
                frames: seam.frames,
            }));
        }
        self.chambers
            .extend(g.chambers.iter().map(|c| super::Chamber {
                triangles: c.triangles.iter().map(|t| first_triangle + t).collect(),
                ..c.clone()
            }));
        Ok(())
    }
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
