//! One vertex per distinct (source vertex, normal, UV), shared by all slots.
use super::{Document, TOO_LARGE};
use crate::{
    Error, Result,
    mesh::{self, CustomNormals, Mesh, MeshDomain},
    triangulate,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, Default, PartialEq)]
struct Vertex {
    source: usize,
    normal: [f32; 3],
    uv: [f32; 2],
}

fn unit(v: [f32; 3]) -> Result<[f32; 3]> {
    let length = v.map(f64::from).iter().map(|x| x * x).sum::<f64>().sqrt();
    if !length.is_finite() {
        return Err(Error::Invalid("non-finite GLB normal"));
    }
    Ok(if length > 0. {
        v.map(|x| (f64::from(x) / length) as f32)
    } else {
        [0., 0., 1.]
    })
}

impl Document {
    fn floats<const N: usize>(
        &mut self,
        vertices: &[Vertex],
        get: impl Fn(Vertex) -> [f32; N],
        bounds: bool,
    ) -> Result<usize> {
        let start = self.reserve(vertices.len().saturating_mul(4 * N))?;
        let mut min = [f32::INFINITY; N];
        let mut max = [f32::NEG_INFINITY; N];
        for &v in vertices {
            for (axis, x) in get(v).into_iter().enumerate() {
                if !x.is_finite() {
                    return Err(Error::Invalid("non-finite GLB attribute"));
                }
                if bounds {
                    min[axis] = min[axis].min(x);
                    max[axis] = max[axis].max(x);
                }
                self.bin.extend_from_slice(&x.to_le_bytes());
            }
        }
        let view = self.finish_view(start, Some(34962));
        let mut a = json!({"bufferView":view,"componentType":5126,"type":format!("VEC{N}"),"count":vertices.len()});
        if bounds {
            a["min"] = json!(&min[..]);
            a["max"] = json!(&max[..]);
        }
        self.accessors.push(a);
        Ok(self.accessors.len() - 1)
    }

    fn indices(&mut self, indices: &[u32]) -> Result<usize> {
        let start = self.reserve(indices.len().saturating_mul(4))?;
        for index in indices {
            self.bin.extend_from_slice(&index.to_le_bytes());
        }
        let view = self.finish_view(start, Some(34963));
        self.accessors.push(
            json!({"bufferView":view,"componentType":5125,"type":"SCALAR","count":indices.len()}),
        );
        Ok(self.accessors.len() - 1)
    }

    pub(super) fn mesh(&mut self, m: &Mesh, slots: &[Option<usize>]) -> Result<Option<usize>> {
        if m.positions.is_empty() {
            return Ok(None);
        }
        // Keep source order; only seams need a hash table.
        let mut vertices = vec![Vertex::default(); m.positions.len()];
        let mut used = vec![false; m.positions.len()];
        let mut seams = HashMap::new();
        let mut groups = BTreeMap::<Option<usize>, Vec<u32>>::new();
        let mut triangles = Vec::new();
        for (face, pair) in m.face_offsets.windows(2).enumerate() {
            let start = pair[0] as usize;
            let corners = m
                .face_verts(face)
                .ok_or(Error::Invalid("invalid GLB face"))?;
            // The decoder checks indices while computing normals, except for
            // authored point normals, which can bypass that traversal.
            if corners.iter().any(|&v| v as usize >= m.positions.len()) {
                return Err(Error::Invalid("invalid GLB vertex"));
            }
            triangulate::triangles(
                corners.len(),
                |i| m.positions[corners[i] as usize],
                &mut triangles,
            )?;
            if triangles.is_empty() {
                continue;
            }
            let slot = m.material_indices.get(face).copied().unwrap_or(0).max(0) as usize;
            let material = slots
                .get(slot.min(slots.len().saturating_sub(1)))
                .copied()
                .flatten();
            let indices = groups.entry(material).or_default();
            let flat = if m.sharp_face.get(face) == Some(&true) {
                Some(mesh::face_normal(&m.positions, corners)?)
            } else {
                None
            };
            for tri in &triangles {
                for &i in tri {
                    let c = start + i;
                    let source = corners[i] as usize;
                    let normal = match &m.custom_normals {
                        Some(CustomNormals::Float(MeshDomain::Corner, values)) => values[c],
                        Some(CustomNormals::Float(MeshDomain::Face, values)) => values[face],
                        Some(CustomNormals::Float(MeshDomain::Point, values)) => values[source],
                        _ => flat.unwrap_or(m.normals[source]),
                    };
                    let normal = unit(normal)?;
                    let uv = m.uvs.get(c).map_or([0.; 2], |&[u, v]| [u, 1. - v]);
                    let v = Vertex { source, normal, uv };
                    let index = if !used[source] {
                        vertices[source] = v;
                        used[source] = true;
                        source
                    } else if vertices[source] == v {
                        source
                    } else {
                        // Equal signed zeros must also compare equal on the
                        // secondary UV/normal seam lookup.
                        let bits = |v: f32| if v == 0. { 0 } else { v.to_bits() };
                        let key = (source, normal.map(bits), uv.map(bits));
                        *seams.entry(key).or_insert_with(|| {
                            vertices.push(v);
                            vertices.len() - 1
                        })
                    };
                    indices.push(u32::try_from(index).map_err(|_| TOO_LARGE)?);
                }
            }
        }
        drop(seams);
        let mut loose = Vec::new();
        for (i, used) in used.into_iter().enumerate() {
            if !used {
                vertices[i] = Vertex {
                    source: i,
                    normal: unit(m.normals[i])?,
                    uv: [0.; 2],
                };
                loose.push(i as u32);
            }
        }
        let position = self.floats(&vertices, |v| m.positions[v.source], true)?;
        let normal = self.floats(&vertices, |v| v.normal, false)?;
        let mut attrs = json!({"POSITION":position,"NORMAL":normal});
        if !m.uvs.is_empty()
            || groups.keys().flatten().any(|&i| {
                self.materials[i]["pbrMetallicRoughness"]["baseColorTexture"].is_object()
                    || self.materials[i]["normalTexture"].is_object()
            })
        {
            attrs["TEXCOORD_0"] = json!(self.floats(&vertices, |v| v.uv, false)?);
        }
        let mut primitives = Vec::new();
        for (mat, indices) in groups {
            let mut p = json!({"attributes":attrs,"indices":self.indices(&indices)?,"mode":4});
            if let Some(i) = mat {
                p["material"] = json!(i);
            }
            primitives.push(p);
        }
        if !loose.is_empty() {
            primitives.push(json!({"attributes":{"POSITION":position},"indices":self.indices(&loose)?,"mode":0}));
        }
        let mut mesh = json!({"name":m.name});
        mesh["primitives"] = Value::Array(primitives);
        self.meshes.push(mesh);
        Ok(Some(self.meshes.len() - 1))
    }
}
