//! Static, authored mesh scenes as glTF 2.0 binary. No Blender runtime.
//! A glTF renderer uses the determinant of the global transform to select
//! the front face. Reversing triangles as well would invert mirrored instances.
//! No modifier, constraint, animation or arbitrary shader graph evaluation.

mod geometry;
mod material;

use crate::{
    Blend, Error, Result,
    scene::{self, ObjectType},
};
use serde_json::{Value, json};
use std::{collections::HashMap, io::Write, path::Path};

const TOO_LARGE: Error = Error::Invalid("GLB exceeds 32-bit size limit");

#[derive(Default)]
struct Document {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
    materials: Vec<Value>,
    images: Vec<Value>,
    textures: Vec<Value>,
    meshes: Vec<Value>,
    nodes: Vec<Value>,
}

impl Document {
    fn reserve(&mut self, len: usize) -> Result<usize> {
        let start = self.bin.len();
        if start.saturating_add(len) > u32::MAX as usize {
            return Err(TOO_LARGE);
        }
        self.bin.try_reserve(len).map_err(|_| TOO_LARGE)?;
        Ok(start)
    }

    fn finish_view(&mut self, start: usize, target: Option<u32>) -> usize {
        let mut view = json!({"buffer":0,"byteOffset":start,"byteLength":self.bin.len()-start});
        if let Some(target) = target {
            view["target"] = json!(target);
        }
        self.views.push(view);
        self.views.len() - 1
    }

    fn view(&mut self, bytes: &[u8], target: Option<u32>) -> Result<usize> {
        let start = self.reserve(bytes.len().saturating_add(3))?;
        self.bin.extend_from_slice(bytes);
        let index = self.finish_view(start, target);
        self.bin.resize(self.bin.len().next_multiple_of(4), 0);
        Ok(index)
    }

    fn write(self, mut out: impl Write) -> Result<()> {
        let mut root = json!({"asset":{"version":"2.0","generator":"ba-blend"},
            "scene":0,"scenes":[{"nodes":[0]}]});
        for (key, values) in [
            ("nodes", self.nodes),
            ("meshes", self.meshes),
            ("materials", self.materials),
            ("images", self.images),
            ("textures", self.textures),
            ("bufferViews", self.views),
            ("accessors", self.accessors),
        ] {
            if !values.is_empty() {
                root[key] = Value::Array(values);
            }
        }
        let size = self.bin.len();
        if size > 0 {
            root["buffers"] = json!([{"byteLength":size}]);
        }
        let mut text = root.to_string().into_bytes();
        text.resize(text.len().next_multiple_of(4), b' ');
        let total = 20u64 + text.len() as u64 + if size > 0 { 8 + size as u64 } else { 0 };
        let len = u32::try_from(total).map_err(|_| TOO_LARGE)?;
        out.write_all(b"glTF\x02\0\0\0")?;
        out.write_all(&len.to_le_bytes())?;
        out.write_all(&(text.len() as u32).to_le_bytes())?;
        out.write_all(b"JSON")?;
        out.write_all(&text)?;
        if size > 0 {
            out.write_all(&(size as u32).to_le_bytes())?;
            out.write_all(b"BIN\0")?;
            out.write_all(&self.bin)?;
        }
        Ok(())
    }
}

fn node(name: &str, matrix: scene::Mat4) -> Result<Value> {
    if !matrix.as_flattened().iter().all(|x| x.is_finite()) {
        return Err(Error::Invalid("non-finite GLB transform"));
    }
    // A rank-deficient matrix cannot be decomposed by glTF loaders. Blender
    // helpers can have two zero scale axes; preserve those explicitly as TRS.
    let scale = [matrix[0][0], matrix[1][1], matrix[2][2]];
    if scale.contains(&0.) && (0..3).all(|i| (0..3).all(|j| i == j || matrix[i][j] == 0.)) {
        return Ok(json!({"name":name, "scale":scale, "translation":&matrix[3][..3]}));
    }
    Ok(json!({"name":name, "matrix":matrix.as_flattened()}))
}

/// Encode the objects of a blend file. Pass the document's directory to
/// resolve relative textures, or `None` to use only embedded images.
pub fn export(blend: &Blend<'_>, base: Option<&Path>) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    write(blend, base, &mut out)?;
    Ok(out)
}

/// Like [`export`], without a second copy of the binary payload.
pub fn write(blend: &Blend<'_>, base: Option<&Path>, out: impl Write) -> Result<()> {
    let mut doc = Document::default();
    let materials = material::materials(blend, base, &mut doc)?;
    // Row-vector Blender matrices flatten directly to column-major glTF.
    doc.nodes.push(node(
        "Z up to Y up",
        [
            [1., 0., 0., 0.],
            [0., 0., -1., 0.],
            [0., 1., 0., 0.],
            [0., 0., 0., 1.],
        ],
    )?);
    let ids: HashMap<_, _> = blend
        .ids("OB")
        .enumerate()
        .map(|(i, v)| (v.old(), i + 1))
        .collect();
    if ids.contains_key(&0) {
        return Err(Error::Invalid("null GLB object address"));
    }
    let mut parents = vec![0; ids.len() + 1];
    let mut instances = HashMap::new();
    for object in blend.objects() {
        let source = blend
            .get(object.old)
            .ok_or(Error::Invalid("missing object"))?;
        let parent = ids.get(&object.parent_old).copied().unwrap_or(0);
        let mut matrix = scene::local_matrix(source);
        if parent != 0 {
            matrix = scene::mat4_mul(&matrix, &scene::read_parent_inverse(source));
        }
        let mut value = node(&object.name, matrix)?;
        parents[doc.nodes.len()] = parent;
        if object.ty == ObjectType::Mesh && blend.get(object.data).is_some_and(|d| d.ty() == "Mesh")
        {
            let slots = object
                .material_slots
                .iter()
                .map(|s| materials.get(&s.material).copied())
                .collect::<Vec<_>>();
            let key = (object.data, slots);
            let mesh = match instances.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let m = blend.mesh(object.data)?;
                    let mesh = doc.mesh(&m, &e.key().1)?;
                    e.insert(mesh);
                    mesh
                }
            };
            if let Some(index) = mesh {
                value["mesh"] = json!(index);
            }
        }
        doc.nodes.push(value);
    }
    // Validate parent chains iteratively; never recurse into an authored cycle.
    let mut seen = vec![0; parents.len()];
    let mut children = vec![Vec::new(); parents.len()];
    for i in 1..parents.len() {
        let mut p = i;
        while p != 0 && seen[p] == 0 {
            seen[p] = i;
            p = parents[p];
        }
        if seen[p] == i {
            return Err(Error::Invalid("cycle in GLB hierarchy"));
        }
        children[parents[i]].push(i);
    }
    for (n, list) in doc.nodes.iter_mut().zip(children) {
        if !list.is_empty() {
            n["children"] = json!(list);
        }
    }
    doc.write(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Compression,
        writer::{Geometry, MeshObject, Scene, Shader},
    };

    #[test]
    fn singular_scale_is_explicit() {
        let matrix = scene::mat4_from_trs([3., 0., 1.], [0.; 3], [0., 1., 0.]);
        let n = node("helper", matrix).unwrap();
        assert_eq!(n["scale"], json!([0., 1., 0.]));
        assert_eq!(n["translation"], json!([3., 0., 1.]));
        assert!(n.get("matrix").is_none());
    }

    #[test]
    fn parented_instance_and_stale_materials() {
        let mut scene = Scene {
            materials: vec![
                Shader::default(),
                Shader {
                    name: "Other".into(),
                    ..Default::default()
                },
            ],
            meshes: vec![
                MeshObject {
                    name: "Parent".into(),
                    geometry: Geometry {
                        positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
                        corner_verts: vec![0, 1, 2, 0, 2, 3],
                        face_offsets: vec![0, 3, 6],
                        material_indices: vec![0, 1],
                        ..Default::default()
                    },
                    ..Default::default()
                },
                MeshObject {
                    name: "Child".into(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        scene.meshes[0].transform.location = [4., 0., 0.];
        scene.meshes[1].transform.location = [2., 0., 0.];
        scene.meshes[1].transform.scale = [-1., 1., 1.];
        let raw = scene.encode(Compression::Raw).unwrap();
        let mut file = Blend::parse(&raw).unwrap();
        let [parent, child] =
            ["Parent", "Child"].map(|name| file.objects().find(|o| o.name == name).unwrap());
        let set = |file: &mut Blend<'_>, obj: u64, field: &str, id: u64| {
            let off = file.get(obj).unwrap().field(field).unwrap().offset();
            file.data_mut(obj).unwrap()[off..off + 8].copy_from_slice(&id.to_le_bytes());
        };
        set(&mut file, child.old, "parent", parent.old);
        set(&mut file, child.old, "data", parent.data);
        let data = file
            .get(parent.data)
            .unwrap()
            .array("attribute_storage.dna_attributes")
            .find(|v| v.string("name") == "material_index")
            .unwrap()
            .follow("data")
            .unwrap()
            .ptr("data");
        let stale = [(-1i32).to_le_bytes(), 7i32.to_le_bytes()].concat();
        file.data_mut_in(parent.data, data)
            .unwrap()
            .copy_from_slice(&stale);
        assert_eq!(file.mesh(parent.data).unwrap().material_indices, [0, 1]);
        let bytes = export(&file, None).unwrap();
        assert_eq!(file.data(data).unwrap(), stale);
        let size = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let doc: Value = serde_json::from_slice(&bytes[20..20 + size]).unwrap();
        let nodes = doc["nodes"].as_array().unwrap();
        let [a, b] =
            ["Parent", "Child"].map(|name| nodes.iter().position(|n| n["name"] == name).unwrap());
        assert_eq!(nodes[a]["children"], json!([b]));
        assert_eq!(nodes[a]["matrix"][12], 4.);
        assert_eq!(nodes[b]["matrix"][12], 2.);
        assert_eq!(nodes[b]["matrix"][0], -1.);
        assert_eq!(nodes[a]["mesh"], nodes[b]["mesh"]);
        assert_eq!(doc["meshes"].as_array().unwrap().len(), 1);
        assert_eq!(doc["meshes"][0]["primitives"].as_array().unwrap().len(), 2);
        set(&mut file, parent.old, "parent", child.old);
        assert!(export(&file, None).is_err());
    }
}
