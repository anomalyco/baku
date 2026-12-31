//! Static glTF 2.0 export of the evaluated, world-space BSG1 frame.
//! Keep the BIN chunk on disk: peak scratch memory depends on the largest
//! primitive, not on the total number of instances in the scene.
mod material;
mod optics;
mod stats;

pub use material::{MaterialNote, MaterialNotes, SamplerNote, TextureNote, TextureTransform};

use anyhow::{Context, Result, ensure};
use ba_data_abi::scene_graph::{Entity, Id, Mesh, NULL, Scene};
use glam::{DMat3, DVec3, Vec3};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, hash_map::Entry},
    fs::{self, File},
    io::{self, BufWriter, Seek, Write},
    path::Path,
};

/// A user mesh attribute expanded to the BSG1 triangle corners.
#[derive(Clone, Debug, Default)]
pub struct CustomAttributeNote {
    /// glTF attribute semantic (e.g. `_WEIGHT`).
    pub name: String,
    pub width: usize,
    /// One value per element per corner: `3 * triangles * width` floats.
    pub values: Vec<f32>,
}

/// What the authored document adds to one evaluated mesh.
#[derive(Clone, Debug, Default)]
pub struct MeshNote {
    /// UV layers in authored `mesh.uv_maps` order, per BSG1 triangle corner.
    pub uv_layers: Vec<Vec<[f32; 2]>>,
    /// Linear RGBA vertex color layers, per BSG1 triangle corner.
    pub colors: Vec<Vec<[f32; 4]>>,
    pub custom: Vec<CustomAttributeNote>,
    pub extras: Option<Value>,
}

/// Per-entity metadata from the authored document.
#[derive(Clone, Debug, Default)]
pub struct EntityNote {
    pub node_extras: Option<Value>,
    pub mesh: Option<MeshNote>,
    pub camera_extras: Option<Value>,
    pub light_extras: Option<Value>,
    /// Optional KHR_lights_punctual range (cutoff distance) for point/spot lights.
    pub light_range: Option<f32>,
}

pub type EntityNotes = BTreeMap<Id, EntityNote>;

/// Options for the glTF writer beyond geometry and material notes.
#[derive(Clone, Debug)]
pub struct ExportOptions {
    /// Default true: +Y up. False writes Blender's +Z up unconverted.
    pub y_up: bool,
    pub cameras: bool,
    pub lights: bool,
    pub extras: bool,
    pub texcoords: bool,
    pub normals: bool,
    pub tangents: bool,
    pub materials: bool,
    pub copyright: Option<String>,
    pub scene_extras: Option<Value>,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            y_up: true,
            cameras: true,
            lights: true,
            extras: false,
            texcoords: true,
            normals: true,
            tangents: false,
            materials: true,
            copyright: None,
            scene_extras: None,
        }
    }
}

struct Document {
    bin: BufWriter<File>,
    size: u32,
    stats: Option<stats::Stats>,
    views: Vec<Value>,
    accessors: Vec<Value>,
    materials: Vec<Value>,
    bindings: BTreeMap<(Id, bool), usize>,
    images: Vec<Value>,
    image_ids: BTreeMap<ba_data_abi::scene_graph::H, usize>,
    textures: Vec<Value>,
    texture_ids: BTreeMap<(usize, Option<usize>), usize>,
    samplers: Vec<Value>,
    sampler_ids: BTreeMap<SamplerNote, usize>,
    assets: Option<BTreeMap<ba_data_abi::scene_graph::H, Id>>,
    notes: MaterialNotes,
    entities: EntityNotes,
    options: ExportOptions,
    extensions_used: BTreeSet<String>,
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

/// MikkTSpace-compliant per-vertex tangent frame from triangle geometry and UV set:
/// evaluates per-face orthogonalized tangents weighted by interior corner angle (matching
/// Mikkelsen 2008 / Blender MikkTSpace smoothing), preserving handedness sign (+1/-1).
fn compute_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 4]> {
    let mut t_acc = vec![DVec3::ZERO; positions.len()];
    let mut b_acc = vec![DVec3::ZERO; positions.len()];
    let mut w_pos = vec![0.0_f64; positions.len()];
    let mut w_neg = vec![0.0_f64; positions.len()];

    for tri in indices.as_chunks::<3>().0 {
        let idx = tri.map(|i| i as usize);
        if idx.iter().any(|&i| i >= positions.len()) {
            continue;
        }
        let p = idx.map(|i| DVec3::from_array(positions[i].map(f64::from)));
        let uv = idx.map(|i| [f64::from(uvs[i][0]), f64::from(uvs[i][1])]);

        let e1 = p[1] - p[0];
        let e2 = p[2] - p[0];
        let face_n = e1.cross(e2);
        let area2 = face_n.length();
        if !area2.is_finite() || area2 <= 1e-18 {
            continue;
        }
        let du1 = uv[1][0] - uv[0][0];
        let dv1 = uv[1][1] - uv[0][1];
        let du2 = uv[2][0] - uv[0][0];
        let dv2 = uv[2][1] - uv[0][1];
        let det = du1 * dv2 - dv1 * du2;
        if !det.is_finite() || det.abs() <= 1e-18 {
            continue;
        }
        let inv = 1.0 / det;
        let face_t = (e1 * dv2 - e2 * dv1) * inv;
        let face_b = (e2 * du1 - e1 * du2) * inv;
        let face_t_unit = face_t.normalize_or_zero();
        let face_b_unit = face_b.normalize_or_zero();
        if face_t_unit.length_squared() <= 1e-18 || face_b_unit.length_squared() <= 1e-18 {
            continue;
        }

        // Compute interior corner angle at each of the 3 corners (MikkTSpace angular weighting).
        for c in 0..3 {
            let v_curr = idx[c];
            let a_edge = (p[(c + 1) % 3] - p[c]).normalize_or_zero();
            let b_edge = (p[(c + 2) % 3] - p[c]).normalize_or_zero();
            let angle = a_edge.dot(b_edge).clamp(-1.0, 1.0).acos();
            let weight = if angle.is_finite() && angle > 0.0 {
                angle
            } else {
                1.0
            };
            let n = DVec3::from_array(normals[v_curr].map(f64::from)).normalize_or_zero();
            // Project face tangent onto the corner's normal tangent plane before accumulating.
            let proj_t = (face_t_unit - n * n.dot(face_t_unit)).normalize_or_zero();
            let proj_b = (face_b_unit - n * n.dot(face_b_unit)).normalize_or_zero();
            if proj_t.length_squared() > 1e-18 {
                t_acc[v_curr] += proj_t * weight;
            }
            if proj_b.length_squared() > 1e-18 {
                b_acc[v_curr] += proj_b * weight;
            }
            let sign_dot = n.cross(proj_t).dot(proj_b);
            if sign_dot < 0.0 {
                w_neg[v_curr] += weight;
            } else {
                w_pos[v_curr] += weight;
            }
        }
    }

    let fallback = |n: DVec3| -> DVec3 {
        let axis = if n.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
        n.cross(axis).normalize_or_zero()
    };
    (0..positions.len())
        .map(|i| {
            let raw_n = DVec3::from_array(normals[i].map(f64::from));
            let n = if raw_n.is_finite() && raw_n.length_squared() > 1e-18 {
                raw_n.normalize()
            } else {
                DVec3::Y
            };
            let mut t = t_acc[i];
            if t.is_finite() && t.length_squared() > 1e-18 {
                t -= n * n.dot(t);
            }
            let t = if t.is_finite() && t.length_squared() > 1e-18 {
                t.normalize()
            } else {
                let f = fallback(n);
                if f.length_squared() > 1e-18 { f } else { DVec3::X }
            };
            let sign = if w_neg[i] > w_pos[i] {
                -1.0_f32
            } else if w_pos[i] > w_neg[i] {
                1.0_f32
            } else {
                let bt = b_acc[i];
                if bt.is_finite() && bt.length_squared() > 1e-18 && n.cross(t).dot(bt) < 0.0 {
                    -1.0_f32
                } else {
                    1.0_f32
                }
            };
            [t.x as f32, t.y as f32, t.z as f32, sign]
        })
        .collect()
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

    fn attribute_dynamic(&mut self, values: &[f32], width: usize, bounds: bool) -> Result<usize> {
        ensure!((1..=4).contains(&width), "invalid GLB attribute width");
        ensure!(
            values.len().is_multiple_of(width),
            "invalid GLB attribute length"
        );
        let count = values.len() / width;
        let view = self.view(values.len() * 4, Some(34962))?;
        let mut min = vec![f32::INFINITY; width];
        let mut max = vec![f32::NEG_INFINITY; width];
        for vertex in values.chunks_exact(width) {
            for (i, &v) in vertex.iter().enumerate() {
                ensure!(v.is_finite(), "non-finite GLB attribute");
                if bounds {
                    min[i] = min[i].min(v);
                    max[i] = max[i].max(v);
                }
                self.bin.write_all(&v.to_le_bytes())?;
            }
        }
        let kind = match width {
            1 => "SCALAR",
            2 => "VEC2",
            3 => "VEC3",
            _ => "VEC4",
        };
        let mut accessor = json!({"bufferView":view,"componentType":5126,"count":count,"type":kind});
        if bounds {
            accessor["min"] = json!(min);
            accessor["max"] = json!(max);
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
        let mesh_note = self.entities.get(&entity.id).and_then(|note| note.mesh.clone());
        let uv_layers: Vec<Vec<[f32; 2]>> = if self.options.texcoords {
            if let Some(note) = &mesh_note
                && !note.uv_layers.is_empty()
            {
                note.uv_layers
                    .iter()
                    .filter(|layer| layer.len() == corners)
                    .cloned()
                    .collect()
            } else if !mesh.uv.is_empty() {
                vec![mesh.uv.clone()]
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let colors: Vec<Vec<[f32; 4]>> = mesh_note
            .as_ref()
            .map(|note| {
                note.colors
                    .iter()
                    .filter(|layer| layer.len() == corners)
                    .map(|layer| {
                        layer
                            .iter()
                            .map(|color| {
                                color.map(|v| {
                                    if v.is_finite() {
                                        v.clamp(0., 1.)
                                    } else {
                                        0.
                                    }
                                })
                            })
                            .collect()
                    })
                    .collect()
            })
            .unwrap_or_default();
        struct CustomLayer {
            name: String,
            width: usize,
            values: Vec<f32>,
        }
        let custom_layers: Vec<CustomLayer> = mesh_note
            .as_ref()
            .map(|note| {
                note.custom
                    .iter()
                    .filter(|attr| {
                        (1..=4).contains(&attr.width)
                            && attr.values.len() == corners.saturating_mul(attr.width)
                            && !attr.name.is_empty()
                    })
                    .map(|attr| CustomLayer {
                        name: attr.name.clone(),
                        width: attr.width,
                        values: attr.values.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default();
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
        let y_up = self.options.y_up;
        let col = |i: usize| {
            DVec3::new(
                t[i],
                if y_up { t[i + 8] } else { t[i + 4] },
                if y_up { -t[i + 4] } else { t[i + 8] },
            )
        };
        let linear = DMat3::from_cols(col(0), col(1), col(2));
        let det = linear.determinant();
        ensure!(det.is_finite() && det != 0., "invalid GLB transform");
        let normal_matrix = linear.inverse().transpose();
        let order = if det < 0. { [0, 2, 1] } else { [0, 1, 2] };
        let push_normals = self.options.normals && !mesh.normals.is_empty();
        let mut primitives = Vec::with_capacity(groups.len());
        let mut weld = stats::Weld::default();
        for (slot, faces) in groups {
            let material_id = slots.get(slot as usize).copied();
            let material_note = material_id.and_then(|id| self.notes.get(&id));
            let has_normal_texture = material_note
                .and_then(|note| note.normal.as_ref())
                .is_some_and(|texture| texture.bytes.is_some());
            let tangent_uv = material_note
                .and_then(|note| note.normal.as_ref())
                .map(|texture| texture.tex_coord as usize)
                .filter(|&index| index < uv_layers.len())
                .unwrap_or(0);
            let mut positions = Vec::new();
            let mut normals = Vec::new();
            let mut uvs_out: Vec<Vec<[f32; 2]>> = (0..uv_layers.len())
                .map(|_| Vec::new())
                .collect();
            let mut colors_out: Vec<Vec<[f32; 4]>> = (0..colors.len())
                .map(|_| Vec::new())
                .collect();
            let mut custom_out: Vec<Vec<f32>> = custom_layers
                .iter()
                .map(|_| Vec::new())
                .collect();
            let mut indices = Vec::with_capacity(faces.len() * 3);
            // A glTF vertex has one index across all attributes. Split only
            // on attribute seams, never weld distinct IDs.
            let mut seen: HashMap<Vec<u32>, u32> = HashMap::new();
            let bits = |x: f32| if x == 0. { 0 } else { x.to_bits() };
            for face in faces {
                for i in order {
                    let v = mesh.indices[face][i] as usize;
                    let c = 3 * face + i;
                    let p = mesh.positions.get(v).context("invalid triangle index")?;
                    let n = mesh.normals.get(if mesh.corner_normals { c } else { v });
                    let mut key = Vec::new();
                    key.push(v as u32);
                    if push_normals
                        && let Some(n) = n
                    {
                        for value in n {
                            key.push(bits(*value));
                        }
                    }
                    for layer in &uv_layers {
                        let uv = layer.get(c).copied().unwrap_or_default();
                        key.push(bits(uv[0]));
                        key.push(bits(1. - uv[1]));
                    }
                    for layer in &colors {
                        let color = layer.get(c).copied().unwrap_or_default();
                        for value in color {
                            key.push(bits(value));
                        }
                    }
                    for (attr, layer) in custom_layers.iter().zip(&custom_out) {
                        let _ = layer;
                        let start = c * attr.width;
                        for value in &attr.values[start..start + attr.width] {
                            key.push(bits(*value));
                        }
                    }
                    let index = match seen.entry(key) {
                        Entry::Occupied(e) => *e.get(),
                        Entry::Vacant(e) => {
                            let index = u32::try_from(positions.len())?;
                            let world = linear * DVec3::from_array(p.map(f64::from)) + col(3);
                            positions.push(world.as_vec3().to_array());
                            if push_normals {
                                let n = n.copied().unwrap_or_default();
                                let n = normal_matrix * DVec3::from_array(n.map(f64::from));
                                ensure!(n.is_finite(), "invalid normal");
                                normals.push(
                                    n.try_normalize()
                                        .map_or(Vec3::Y, |n| n.as_vec3())
                                        .to_array(),
                                );
                            }
                            for (layer, out) in uv_layers.iter().zip(&mut uvs_out) {
                                let [u, v] = layer.get(c).copied().unwrap_or_default();
                                out.push([u, 1. - v]);
                            }
                            for (layer, out) in colors.iter().zip(&mut colors_out) {
                                out.push(layer.get(c).copied().unwrap_or_default());
                            }
                            for (attr, out) in custom_layers.iter().zip(&mut custom_out) {
                                let start = c * attr.width;
                                out.extend_from_slice(&attr.values[start..start + attr.width]);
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
            if push_normals && !normals.is_empty() {
                attributes["NORMAL"] = json!(self.attribute(&normals, false)?);
            }
            for (index, layer) in uvs_out.iter().enumerate() {
                if !layer.is_empty() {
                    attributes[format!("TEXCOORD_{index}")] =
                        json!(self.attribute(layer, false)?);
                }
            }
            for (index, layer) in colors_out.iter().enumerate() {
                if !layer.is_empty() {
                    attributes[format!("COLOR_{index}")] =
                        json!(self.attribute(layer, false)?);
                }
            }
            for (attr, out) in custom_layers.iter().zip(&custom_out) {
                if !out.is_empty() {
                    attributes[&attr.name] =
                        json!(self.attribute_dynamic(out, attr.width, false)?);
                }
            }
            if (self.options.tangents || has_normal_texture)
                && push_normals
                && !normals.is_empty()
                && !uvs_out.is_empty()
                && let Some(uvs) = uvs_out.get(tangent_uv)
                && uvs.len() == positions.len()
            {
                let tangents = compute_tangents(&positions, &normals, uvs, &indices);
                attributes["TANGENT"] = json!(self.attribute(&tangents, false)?);
            }
            let mut prim = json!({"attributes":attributes,"indices":self.indices(&indices)?});
            if self.options.materials
                && let Some(id) = material_id
            {
                prim["material"] = json!(self.material(scene, id, !uvs_out.is_empty())?);
            }
            primitives.push(prim);
        }
        if let Some(stats) = &mut self.stats {
            stats.node(weld);
        }
        let mut value = json!({"primitives":primitives});
        if let Some(extras) = mesh_note.as_ref().and_then(|note| note.extras.as_ref()) {
            value["extras"] = extras.clone();
        }
        Ok(value)
    }

    fn finish(mut self, mut root: Value, mut out: impl Write) -> Result<()> {
        if self.size != 0 {
            root["buffers"] = json!([{"byteLength": self.size}]);
        }
        if !self.textures.is_empty() {
            root["textures"] = Value::Array(self.textures);
        } else if !self.images.is_empty() {
            root["textures"] = Value::Array(
                (0..self.images.len())
                    .map(|i| json!({"source":i}))
                    .collect(),
            );
        }
        if !self.samplers.is_empty() {
            root["samplers"] = Value::Array(self.samplers);
        }
        let mut used = self.extensions_used.clone();
        if let Some(list) = root["extensionsUsed"].as_array() {
            for value in list {
                if let Some(name) = value.as_str() {
                    used.insert(name.to_owned());
                }
            }
        }
        if !used.is_empty() {
            root["extensionsUsed"] =
                json!(used.into_iter().collect::<Vec<String>>());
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
    publish(
        scene,
        path,
        true,
        None,
        MaterialNotes::new(),
        EntityNotes::new(),
        ExportOptions::default(),
    )
    .map(drop)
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
    export_with(
        scene,
        path,
        overwrite,
        notes,
        EntityNotes::new(),
        ExportOptions::default(),
    )
}

/// [`export_noted`] with per-entity attributes, extras and export options.
pub fn export_with(
    scene: &Scene,
    path: &Path,
    overwrite: bool,
    notes: MaterialNotes,
    entities: EntityNotes,
    options: ExportOptions,
) -> Result<Value> {
    publish(
        scene,
        path,
        overwrite,
        Some(stats::Stats::default()),
        notes,
        entities,
        options,
    )
}

fn publish(
    scene: &Scene,
    path: &Path,
    overwrite: bool,
    stats: Option<stats::Stats>,
    notes: MaterialNotes,
    entities: EntityNotes,
    options: ExportOptions,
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
        textures: vec![],
        texture_ids: BTreeMap::new(),
        samplers: vec![],
        sampler_ids: BTreeMap::new(),
        assets: None,
        notes,
        entities,
        options,
        extensions_used: BTreeSet::new(),
    };
    let mut asset = json!({"version":"2.0","generator":"ba-core"});
    if let Some(copyright) = doc
        .options
        .copyright
        .as_deref()
        .filter(|text| !text.is_empty())
    {
        asset["copyright"] = json!(copyright);
    }
    let mut root = json!({"asset":asset,"scene":0,"scenes":[{}]});
    if let Some(extras) = doc.options.scene_extras.clone() {
        root["scenes"][0]["extras"] = extras;
    }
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
        if let Some(note) = doc.entities.get(&entity.id)
            && let Some(extras) = &note.node_extras
        {
            node["extras"] = extras.clone();
        }
        meshes.push(doc.mesh(scene, entity, mesh)?);
        nodes.push(node);
    }
    if !meshes.is_empty() {
        root["meshes"] = Value::Array(meshes);
    }
    optics::append_with(
        scene,
        &mut root,
        &mut nodes,
        &doc.options,
        &doc.entities,
    )?;
    if !nodes.is_empty() {
        root["scenes"][0]["nodes"] = json!((0..nodes.len()).collect::<Vec<_>>());
        root["nodes"] = Value::Array(nodes);
    }
    let mut used = doc.extensions_used.clone();
    if let Some(list) = root["extensionsUsed"].as_array() {
        for value in list {
            if let Some(name) = value.as_str() {
                used.insert(name.to_owned());
            }
        }
    }
    if !used.is_empty() {
        root["extensionsUsed"] = json!(used.into_iter().collect::<Vec<String>>());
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
    use ba_data_abi::scene_graph::{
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
        let hash = ba_data_abi::scene_graph::wire::slab_hash(13, 1, 1, png.len() as u64, &png);
        scene.assets.0.insert([73; 16], png.clone());
        let mut mat = MaterialGraph::principled([0.5; 3]);
        mat.nodes.insert(
            2,
            Node {
                ty: "image_texture",
                params: BTreeMap::from([
                    ("filename", Param::Asset(hash)),
                    ("colorspace", Param::Str("sRGB".into())),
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
