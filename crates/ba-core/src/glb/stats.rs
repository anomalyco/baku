//! Measure the emitted accessors, including seam splits. Weld only for
//! geometric edge incidence, and only within the current mesh node.
use glam::{DVec3, Vec3};
use serde_json::{Value, json};
use std::{collections::HashMap, path::Path};

#[derive(Default)]
pub(super) struct Stats {
    objects: usize,
    vertices: usize,
    triangles: usize,
    degenerate: usize,
    non_manifold: usize,
    min: Vec3,
    max: Vec3,
}
#[derive(Default)]
pub(super) struct Weld {
    vertices: HashMap<[u32; 3], u32>,
    edges: HashMap<[u32; 2], u32>,
    ids: Vec<u32>,
}

impl Stats {
    pub fn primitive(&mut self, weld: &mut Weld, positions: &[[f32; 3]], indices: &[u32]) {
        let Weld {
            vertices,
            edges,
            ids,
        } = weld;
        ids.clear();
        ids.reserve(positions.len());
        for &p in positions {
            let key = p.map(|v| if v == 0. { 0 } else { v.to_bits() });
            let next = vertices.len() as u32;
            let id = *vertices.entry(key).or_insert(next);
            ids.push(id);
            let v = Vec3::from_array(p);
            if self.vertices == 0 {
                self.min = v;
                self.max = v;
            }
            self.min = self.min.min(v);
            self.max = self.max.max(v);
            self.vertices += 1;
        }
        for tri in indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|i| DVec3::from_array(positions[i as usize].map(f64::from)));
            let (ab, ac) = (b - a, c - a);
            let scale = ab
                .length_squared()
                .max(ac.length_squared())
                .max((b - c).length_squared());
            self.degenerate += usize::from(ab.cross(ac).length() <= 64. * f64::EPSILON * scale);
            let [a, b, c] = tri.map(|i| ids[i as usize]);
            for (x, y) in [(a, b), (b, c), (c, a)] {
                if x != y {
                    *edges.entry([x.min(y), x.max(y)]).or_default() += 1;
                }
            }
            self.triangles += 1;
        }
    }
    pub fn node(&mut self, weld: Weld) {
        self.objects += 1;
        self.non_manifold += weld.edges.values().filter(|&&n| n != 2).count();
    }
    pub fn report(&self, path: &Path, bytes: u64) -> Value {
        json!({"path":path,"bytes":bytes,"objects":self.objects,"vertices":self.vertices,
            "triangles":self.triangles,"degenerate_tris":self.degenerate,"non_manifold_edges":self.non_manifold,
            "bounds_yup":{"min":self.min.to_array(),"max":self.max.to_array(),
                "size":(self.max.as_dvec3()-self.min.as_dvec3()).to_array()}})
    }
}
