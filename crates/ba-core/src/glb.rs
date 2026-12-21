//! Static glTF 2.0 export of the evaluated, world-space BSG1 frame.
//! Keep the BIN chunk on disk: peak scratch memory depends on the largest
//! primitive, not on the total number of instances in the scene.
mod material;
mod optics;
mod stats;

pub use material::{MaterialNote, MaterialNotes};

use anyhow::{Context, Result, ensure};
use ba_scene_graph::{Entity, Id, Mesh, NULL, Scene};
use glam::{DMat3, DVec3, Vec3};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap, hash_map::Entry},
    fs::{self, File},
    io::{self, BufWriter, Seek, Write},
    path::Path,
};

struct Document {
    bin: BufWriter<File>,
    size: u32,
    stats: Option<stats::Stats>,
    views: Vec<Value>,
    accessors: Vec<Value>,
    materials: Vec<Value>,
    bindings: BTreeMap<(Id, bool), usize>,
    images: Vec<Value>,
    image_ids: BTreeMap<ba_scene_graph::H, usize>,
    assets: Option<BTreeMap<ba_scene_graph::H, Id>>,
    notes: MaterialNotes,
}

fn exportable(entity: &Entity) -> bool {
    entity.visibility != 0 || entity.flags & Entity::AUTHORED_HIDDEN != 0
}

fn name(scene: &Scene, entity: &Entity) -> Result<Option<String>> {
    if entity.name == NULL {
        return Ok(None);
    }
    let bytes = scene
        .resources
        .bytes(entity.name)
        .context("missing entity name")?;
    crate::scene::decode_string(bytes, "entity name").map(Some)
}

impl Document {
    // Every view starts at a 4-byte boundary. The chunk length includes
    // padding; an image's view length must exclude it.
    fn view(&mut self, len: usize, target: Option<u32>) -> Result<usize> {
        let start = self.size;
        let count = u32::try_from(len).context("oversized GLB view")?;
        self.size = start
            .checked_add(count)
            .and_then(|v| v.checked_next_multiple_of(4))
            .context("GLB exceeds 4 GiB")?;
        let mut view = json!({"buffer":0,"byteOffset":start,"byteLength":len});
        if let Some(target) = target {
            view["target"] = json!(target);
        }
        self.views.push(view);
        Ok(self.views.len() - 1)
    }

    fn attribute<const N: usize>(&mut self, values: &[[f32; N]], bounds: bool) -> Result<usize> {
        let view = self.view(std::mem::size_of_val(values), Some(34962))?;
        let mut min = [f32::INFINITY; N];
        let mut max = [f32::NEG_INFINITY; N];
        for vertex in values {
            for (i, &v) in vertex.iter().enumerate() {
                ensure!(v.is_finite(), "non-finite GLB attribute");
                if bounds {
                    min[i] = min[i].min(v);
                    max[i] = max[i].max(v);
                }
                self.bin.write_all(&v.to_le_bytes())?;
            }
        }
        let mut accessor = json!({"bufferView":view,"componentType":5126,"count":values.len(),
            "type":format!("VEC{N}")});
        if bounds {
            accessor["min"] = json!(&min[..]);
            accessor["max"] = json!(&max[..]);
        }
        self.accessors.push(accessor);
        Ok(self.accessors.len() - 1)
    }

    fn indices(&mut self, values: &[u32]) -> Result<usize> {
        let view = self.view(std::mem::size_of_val(values), Some(34963))?;
        for v in values {
            self.bin.write_all(&v.to_le_bytes())?;
        }
        self.accessors
            .push(json!({"bufferView":view,"componentType":5125,
            "count":values.len(),"type":"SCALAR"}));
        Ok(self.accessors.len() - 1)
    }

    fn mesh(&mut self, scene: &Scene, entity: &Entity, mesh: &Mesh) -> Result<Value> {
        let slots = if entity.override_slots == NULL {
            mesh.slots.as_slice()
        } else {
            let bytes = scene
                .resources
                .bytes(entity.override_slots)
                .context("missing slot override")?;
            let (slots, rest) = bytes.as_chunks::<16>();
            ensure!(
                rest.is_empty() && slots.len() == mesh.slots.len(),
                "invalid slot override"
            );
            slots
        };
        let triangles = mesh.indices.len();
        let corners = triangles.checked_mul(3).context("too many triangles")?;
        ensure!(
            mesh.uv.is_empty() || mesh.uv.len() == corners,
            "invalid corner UV count"
        );
        ensure!(
            mesh.normals.is_empty()
                || mesh.normals.len()
                    == if mesh.corner_normals {
                        corners
                    } else {
                        mesh.positions.len()
                    },
            "invalid normal count"
        );
        ensure!(
            mesh.tri_material.is_empty() || mesh.tri_material.len() == triangles,
            "invalid triangle material count"
        );
        let mut groups = BTreeMap::<u32, Vec<usize>>::new();
        for f in 0..triangles {
            let slot = mesh.tri_material.get(f).copied().unwrap_or_default();
            ensure!(
                (slot as usize) < slots.len().max(1),
                "invalid material slot"
            );
            groups.entry(slot).or_default().push(f);
        }

        // Blender Z-up -> glTF Y-up is a proper rotation. Only the original
        // instance determinant can change winding when baking world matrices.
        let t = entity.transform.map(f64::from);
        let col = |i: usize| DVec3::new(t[i], t[i + 8], -t[i + 4]);
        let linear = DMat3::from_cols(col(0), col(1), col(2));
        let det = linear.determinant();
        ensure!(det.is_finite() && det != 0., "invalid GLB transform");
        let normal_matrix = linear.inverse().transpose();
        let order = if det < 0. { [0, 2, 1] } else { [0, 1, 2] };
        let mut primitives = Vec::with_capacity(groups.len());
        let mut weld = stats::Weld::default();
        for (slot, faces) in groups {
            let mut positions = Vec::new();
            let mut normals = Vec::new();
            let mut uvs = Vec::new();
            let mut indices = Vec::with_capacity(faces.len() * 3);
            // A glTF vertex has one index across all attributes. Split only
            // on UV seams and normal discontinuities, never weld distinct IDs.
            let mut seen = HashMap::new();
            for face in faces {
                for i in order {
                    let v = mesh.indices[face][i] as usize;
                    let c = 3 * face + i;
                    let p = mesh.positions.get(v).context("invalid triangle index")?;
                    let n = mesh.normals.get(if mesh.corner_normals { c } else { v });
                    let uv = mesh.uv.get(c);
                    let bits = |x: f32| if x == 0. { 0 } else { x.to_bits() };
                    let key = (
                        v,
                        n.copied().unwrap_or_default().map(bits),
                        uv.copied().unwrap_or_default().map(bits),
                    );
                    let index = match seen.entry(key) {
                        Entry::Occupied(e) => *e.get(),
                        Entry::Vacant(e) => {
                            let index = u32::try_from(positions.len())?;
                            let world = linear * DVec3::from_array(p.map(f64::from)) + col(3);
                            positions.push(world.as_vec3().to_array());
                            if let Some(n) = n {
                                let n = normal_matrix * DVec3::from_array(n.map(f64::from));
                                ensure!(n.is_finite(), "invalid normal");
                                normals.push(
                                    n.try_normalize()
                                        .map_or(Vec3::Y, |n| n.as_vec3())
                                        .to_array(),
                                );
                            }
                            if let Some([u, v]) = uv {
                                uvs.push([*u, 1. - v]);
                            }
                            e.insert(index);
                            index
                        }
                    };
                    indices.push(index);
                }
            }
            drop(seen);
            if let Some(stats) = &mut self.stats {
                stats.primitive(&mut weld, &positions, &indices);
            }
            let mut attributes = json!({"POSITION":self.attribute(&positions,true)?});
            if !normals.is_empty() {
                attributes["NORMAL"] = json!(self.attribute(&normals, false)?);
            }
            if !uvs.is_empty() {
                attributes["TEXCOORD_0"] = json!(self.attribute(&uvs, false)?);
            }
            let mut prim = json!({"attributes":attributes,"indices":self.indices(&indices)?});
            if let Some(&id) = slots.get(slot as usize) {
                prim["material"] = json!(self.material(scene, id, !uvs.is_empty())?);
            }
            primitives.push(prim);
        }
        if let Some(stats) = &mut self.stats {
            stats.node(weld);
        }
        Ok(json!({"primitives":primitives}))
    }

    fn finish(mut self, mut root: Value, mut out: impl Write) -> Result<()> {
        if self.size != 0 {
            root["buffers"] = json!([{"byteLength": self.size}]);
        }
        if !self.images.is_empty() {
            root["textures"] = Value::Array(
                (0..self.images.len())
                    .map(|i| json!({"source":i}))
                    .collect(),
            );
        }
        for (key, list) in [
            ("bufferViews", self.views),
            ("accessors", self.accessors),
            ("materials", self.materials),
            ("images", self.images),
        ] {
            if !list.is_empty() {
                root[key] = Value::Array(list);
            }
        }
        let mut text = serde_json::to_vec(&root)?;
        text.resize(text.len().next_multiple_of(4), b' ');
        let total = 20
            + text.len() as u64
            + if self.size > 0 {
                8 + u64::from(self.size)
            } else {
                0
            };
        out.write_all(b"glTF\x02\0\0\0")?;
        out.write_all(
            &u32::try_from(total)
                .context("GLB exceeds 4 GiB")?
                .to_le_bytes(),
        )?;
        out.write_all(&(text.len() as u32).to_le_bytes())?;
        out.write_all(b"JSON")?;
        out.write_all(&text)?;
        if self.size > 0 {
            out.write_all(&self.size.to_le_bytes())?;
            out.write_all(b"BIN\0")?;
            self.bin.rewind()?;
            let copied = io::copy(self.bin.get_mut(), &mut out)?;
            ensure!(
                copied == u64::from(self.size),
                "inconsistent GLB buffer length"
            );
        }
        out.flush()?;
        Ok(())
    }
}

/// Atomically publish the current evaluated frame. A failed export never
/// truncates an existing destination. No authoring document is required.
pub fn write(scene: &Scene, path: &Path) -> Result<()> {
    publish(scene, path, true, None, MaterialNotes::new()).map(drop)
}

/// Export with geometric QA for the native export.glb command.
pub fn export(scene: &Scene, path: &Path, overwrite: bool) -> Result<Value> {
    export_noted(scene, path, overwrite, MaterialNotes::new())
}

/// [`export`], with what the authored document adds to the frame's materials.
pub fn export_noted(
    scene: &Scene,
    path: &Path,
    overwrite: bool,
    notes: MaterialNotes,
) -> Result<Value> {
    publish(scene, path, overwrite, Some(stats::Stats::default()), notes)
}

fn publish(
    scene: &Scene,
    path: &Path,
    overwrite: bool,
    stats: Option<stats::Stats>,
    notes: MaterialNotes,
) -> Result<Value> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    let mut doc = Document {
        bin: BufWriter::new(tempfile::tempfile_in(dir)?),
        size: 0,
        stats,
        views: vec![],
        accessors: vec![],
        materials: vec![],
        bindings: BTreeMap::new(),
        images: vec![],
        image_ids: BTreeMap::new(),
        assets: None,
        notes,
    };
    let mut root = json!({"asset":{"version":"2.0","generator":"ba-core"},"scene":0,"scenes":[{}]});
    let mut meshes = Vec::new();
    let mut nodes = Vec::new();
    for entity in scene.entities.values() {
        if entity.geometry == [0; 16] || !exportable(entity) {
            continue;
        }
        let mesh = scene
            .meshes
            .get(&entity.geometry)
            .context("missing entity mesh")?;
        if mesh.indices.is_empty() {
            continue;
        }
        let mut node = json!({"mesh":meshes.len()});
        if let Some(name) = name(scene, entity)? {
            node["name"] = json!(name);
        }
        meshes.push(doc.mesh(scene, entity, mesh)?);
        nodes.push(node);
    }
    if !meshes.is_empty() {
        root["meshes"] = Value::Array(meshes);
    }
    if doc
        .materials
        .iter()
        .any(|m| m["extensions"]["KHR_materials_emissive_strength"].is_object())
    {
        root["extensionsUsed"] = json!(["KHR_materials_emissive_strength"]);
    }
    optics::append(scene, &mut root, &mut nodes)?;
    if !nodes.is_empty() {
        root["scenes"][0]["nodes"] = json!((0..nodes.len()).collect::<Vec<_>>());
        root["nodes"] = Value::Array(nodes);
    }
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    let stats = doc.stats.take();
    doc.finish(root, tmp.as_file_mut())?;
    let len = tmp.as_file().metadata()?.len();
    if overwrite {
        tmp.persist(path)?;
    } else {
        tmp.persist_noclobber(path)?;
    }
    Ok(stats.map_or(Value::Null, |s| s.report(path, len)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_scene_graph::{
        MaterialGraph,
        shader::{Link, Node, Value as Param},
    };

    #[test]
    fn snapshot_overrides_and_uv_seams_survive_export() -> Result<()> {
        let mut scene = Scene::default();
        let mut entity = Entity::new([7; 16]);
        entity.geometry = [8; 16];
        entity.override_slots = scene.resources.raw(1, vec![2; 16])?;
        entity.name = scene.resources.string("Overridden")?;
        scene.meshes.insert(
            entity.geometry,
            Mesh {
                positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
                indices: vec![[0, 1, 2], [0, 2, 3]],
                uv: vec![[0., 0.], [1., 0.], [1., 1.], [0.5, 0.], [1., 1.], [0., 1.]],
                tri_material: vec![0; 2],
                tri_flags: vec![0; 2],
                slots: vec![[1; 16]],
                ..Default::default()
            },
        );
        scene.entities.insert(entity.id, entity);
        scene
            .materials
            .insert([1; 16], MaterialGraph::principled([0.3; 3]));
        let mut mat = MaterialGraph::principled([0.2; 3]);
        mat.nodes
            .get_mut(&1)
            .unwrap()
            .params
            .insert("metallic", Param::F32(0.75));
        scene.materials.insert([2; 16], mat);
        let mut scene = crate::scene::rebuild(&scene.build()?)?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.glb");
        write(&scene, &path)?;
        let data = fs::read(&path)?;
        let len = u32::from_le_bytes(data[12..16].try_into()?) as usize;
        let root: Value = serde_json::from_slice(&data[20..20 + len])?;
        assert_eq!(root["nodes"][0]["name"], "Overridden");
        assert_eq!(root["materials"].as_array().unwrap().len(), 1);
        assert_eq!(
            root["materials"][0]["pbrMetallicRoughness"]["metallicFactor"],
            0.75
        );
        assert_eq!(root["accessors"][0]["count"], 5);
        scene.meshes.get_mut(&[8; 16]).unwrap().indices[1][2] = 4;
        assert!(write(&scene, &path).is_err());
        assert_eq!(fs::read(path)?, data);
        Ok(())
    }

    #[test]
    fn exclude_emitter_but_preserve_authored_render_hidden_and_emission() -> Result<()> {
        let mut scene = Scene::default();
        for (id, flags) in [(1, 0), (2, Entity::AUTHORED_HIDDEN)] {
            let mut e = Entity::new([id; 16]);
            e.geometry = [4; 16];
            e.visibility = 0;
            e.flags = flags;
            e.transform[3] = f32::from(id);
            scene.entities.insert(e.id, e);
        }
        scene.meshes.insert(
            [4; 16],
            Mesh {
                positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                indices: vec![[0, 1, 2]],
                tri_flags: vec![0],
                tri_material: vec![0],
                slots: vec![[5; 16]],
                ..Default::default()
            },
        );
        let node = Node {
            ty: "emission",
            params: BTreeMap::from([
                ("color", Param::F3([0.25, 1., 0.])),
                ("strength", Param::F32(4.)),
            ]),
        };
        scene.materials.insert(
            [5; 16],
            MaterialGraph {
                nodes: BTreeMap::from([(1, node)]),
                links: vec![Link {
                    src: 1,
                    out: "emission",
                    dst: 0,
                    inlet: "surface",
                }],
            },
        );
        let scene = crate::scene::rebuild(&scene.build()?)?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("emit.glb");
        let report = export(&scene, &path, true)?;
        assert_eq!(report["objects"], 1);
        assert_eq!(report["bounds_yup"]["min"][0], 2.);
        let data = fs::read(path)?;
        let len = u32::from_le_bytes(data[12..16].try_into()?) as usize;
        let root: Value = serde_json::from_slice(&data[20..20 + len])?;
        let m = &root["materials"][0];
        assert_eq!(m["emissiveFactor"], json!([0.25, 1., 0.]));
        assert_eq!(
            m["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"],
            4.
        );
        Ok(())
    }

    #[test]
    fn embedded_texture_has_unpadded_view_and_aligned_indices() -> Result<()> {
        let mut scene = Scene::default();
        let mut entity = Entity::new([1; 16]);
        entity.geometry = [2; 16];
        scene.entities.insert(entity.id, entity);
        let mut data = std::io::Cursor::new(Vec::new());
        image::RgbaImage::new(1, 1).write_to(&mut data, image::ImageFormat::Png)?;
        let png = data.into_inner();
        let hash = ba_scene_graph::wire::slab_hash(13, 1, 1, png.len() as u64, &png);
        scene.assets.0.insert([73; 16], png.clone());
        let mut mat = MaterialGraph::principled([0.5; 3]);
        mat.nodes.insert(
            2,
            Node {
                ty: "image_texture",
                params: BTreeMap::from([
                    ("filename", Param::Asset(hash)),
                    ("colorspace", Param::Enum("sRGB".into())),
                    ("alpha_type", Param::Enum("straight".into())),
                ]),
            },
        );
        mat.links.push(Link {
            src: 2,
            out: "color",
            dst: 1,
            inlet: "base_color",
        });
        mat.links.push(Link {
            src: 2,
            out: "alpha",
            dst: 1,
            inlet: "alpha",
        });
        mat.nodes.get_mut(&1).unwrap().params.remove("alpha");
        mat.nodes.get_mut(&1).unwrap().params.remove("base_color");
        scene.materials.insert([3; 16], mat);
        scene.meshes.insert(
            [2; 16],
            Mesh {
                positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]],
                indices: vec![[0, 1, 2]],
                uv: vec![[0., 0.], [1., 0.], [1., 1.]],
                tri_material: vec![0],
                tri_flags: vec![0],
                slots: vec![[3; 16]],
                ..Default::default()
            },
        );
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("texture.glb");
        write(&scene, &path)?;
        let data = fs::read(&path)?;
        let scene = crate::scene::rebuild(&scene.build()?)?;
        write(&scene, &path)?;
        assert_eq!(fs::read(&path)?, data);
        let len = u32::from_le_bytes(data[12..16].try_into()?) as usize;
        let root: Value = serde_json::from_slice(&data[20..20 + len])?;
        assert_eq!(root["materials"][0]["alphaMode"], "BLEND");
        let i = root["images"][0]["bufferView"].as_u64().unwrap() as usize;
        let view = &root["bufferViews"][i];
        assert_eq!(view["byteLength"], png.len());
        let start = 28 + len + view["byteOffset"].as_u64().unwrap() as usize;
        assert_eq!(&data[start..start + png.len()], png);
        assert_eq!(data.len() % 4, 0);
        Ok(())
    }
}
