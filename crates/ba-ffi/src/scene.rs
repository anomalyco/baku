//! Conversion between Blender bytes, the typed writer scene and BSG1.
//!
//! Imports read a Blender file through `ba-blend` and lower it to
//! [`ba_data_abi::blend::writer::Scene`]. Exports lower that same writer scene to a
//! validated BSG1 descriptor and its 64-byte-aligned slab arena for workers.
//!
//! # Limitations
//!
//! The writer scene has one perspective camera, one point light, a flat list of
//! mesh objects, one shared ordered material list and procedural materials. It
//! cannot represent object hierarchies, non-mesh geometry, non-armature modifiers, hidden
//! objects, multiple cameras/lights, orthographic or panoramic cameras, lens
//! shift or depth of field, non-point lights, or shader links outside the procedural graph
//! and image colors feeding Principled Base Color or Emission Color. Import rejects these instead of silently
//! dropping them. Parent hierarchies are flattened through their evaluated
//! world transform. Mesh sharpness, custom normals, extra UV/color layers and
//! vertex groups are not stored by the writer geometry. Polygon meshes are
//! fan-triangulated on BSG1 export, so concave or non-planar n-gons may
//! tessellate differently from Blender. Explicit edges and vertex normals are
//! not part of BSG1 and are omitted.
//!
//! Materials lower to Principled BSDF graphs. Noise scale and bump strength
//! map to a Noise Texture feeding a Bump node (without the Blender Color Ramp
//! between them); an absent bump node imports with zero bump strength. A
//! writer scene with meshes but no materials exports with one synthetic
//! default Principled material so every triangle has a valid slot.

use anyhow::{Context, Result, anyhow, bail, ensure};
use ba_data_abi::blend::{
    Blend,
    material::Material,
    mesh::Mesh as BlendMesh,
    scene::{Camera as BlendCamera, Light as BlendLight, LightType, Object, ObjectType},
    writer::{Geometry, MeshObject, Scene, Shader, Transform},
};
use ba_data_abi::scene_graph::{
    Camera, ColorConfig, Entity, IDENTITY, Light, MaterialGraph, Mesh, NULL, RenderSettings,
    Snapshot, Validated, World,
    shader::{Link as GraphLink, Node as GraphNode, Value},
};
use glam::{EulerRot, Mat4, Quat, Vec3};
use std::collections::{BTreeMap, HashMap, HashSet};

const ALIGNMENT: usize = 64;
const EPSILON: f32 = 1e-6;

// The writer does not encode image nodes. Retain their bytes and links
// across pose changes so a render never reopens a mutable external file.
#[derive(Clone, Default)]
pub(crate) struct Textures {
    pub images: Vec<super::texture::Image>,
    pub attributes: HashMap<usize, Vec<Vec<u8>>>,
    pub curves: HashMap<(usize, u32), Vec<u8>>,
    pub arrays: HashMap<ba_data_abi::scene_graph::H, Vec<u8>>,
    pub graphs: HashMap<usize, MaterialGraph>,
    pub optics_meta: HashMap<usize, crate::optics::OpticsMatMeta>,
    pub scale: HashMap<usize, [f32; 2]>,
    pub assets: ba_data_abi::scene_graph::AssetIndex,
    links: Vec<TextureLink>,
    uv_nodes: Vec<UvNode>,
}

impl Textures {
    pub(crate) fn base_color(&mut self, material: usize, bytes: Vec<u8>) -> Result<()> {
        ensure!(
            !self
                .links
                .iter()
                .any(|l| l.material == material && l.inlet == "base_color"),
            "material already has a base color texture"
        );
        let hash = self.assets.intern_encoded(vec![bytes.into()])?;
        self.links.push(TextureLink {
            material,
            inlet: "base_color",
            hash,
            space: "sRGB",
            uv: None,
        });
        Ok(())
    }
}

#[derive(Clone)]
pub(crate) struct TextureLink {
    pub(crate) material: usize,
    pub(crate) inlet: &'static str,
    pub(crate) hash: ba_data_abi::scene_graph::H,
    pub(crate) space: &'static str,
    pub(crate) uv: Option<usize>,
}

#[derive(Clone)]
struct UvNode {
    material: usize,
    uv_map: String,
    from_instancer: bool,
    binding: UvBinding,
}

#[derive(Clone)]
enum UvBinding {
    TextureCoordinate,
    Attribute,
}

/// Import a Blender file into a typed writer scene.
///
/// Unsupported authoring features produce an error naming the offending
/// object, material, camera, light or geometry. Missing cameras or lights keep
/// the writer defaults because the writer schema always creates both.
pub fn import_with_textures(
    bytes: &[u8],
    base: &std::path::Path,
    textures: &mut Textures,
) -> Result<Scene> {
    let blend = Blend::parse(bytes).context("reading .blend bytes")?;
    let active_world = blend
        .ids("SC")
        .next()
        .map(|scene| scene.ptr("world"))
        .unwrap_or(0);
    let mut scene = Scene::default();

    let mut material_map = HashMap::new();
    let mut material_names = HashSet::new();
    for material in blend.materials() {
        let shader = shader_from_material(&material, &blend, base, textures, scene.materials.len())
            .with_context(|| format!("material '{}'", material.name))?;
        ensure!(!shader.name.is_empty(), "material has an empty name");
        ensure!(
            material_names.insert(shader.name.clone()),
            "duplicate material name '{}'",
            shader.name
        );
        material_map.insert(material.old, scene.materials.len());
        scene.materials.push(shader);
    }

    let worlds: Vec<_> = blend.worlds().collect();
    if let Some(world) = worlds
        .iter()
        .find(|world| world.old == active_world)
        .or_else(|| worlds.first())
    {
        scene.world_color = world_radiance(&blend, world)?;
        ensure_finite3(scene.world_color, "world radiance")?;
    }

    let meshes: HashMap<u64, BlendMesh> = blend
        .meshes()
        .map(|mesh| mesh.map(|mesh| (mesh.old, mesh)))
        .collect::<ba_data_abi::blend::Result<_>>()
        .context("reading meshes")?;
    let cameras: HashMap<u64, BlendCamera> =
        blend.cameras().map(|camera| (camera.old, camera)).collect();
    let lights: HashMap<u64, BlendLight> = blend.lights().map(|light| (light.old, light)).collect();
    resolve_uv_bindings(&blend, &meshes, &material_map, textures);

    let mut mesh_names = HashSet::from(["Camera".to_owned(), "Light".to_owned()]);
    let mut camera_object: Option<Object> = None;
    let mut light_object: Option<Object> = None;
    for object in blend.objects() {
        // Rig/target data lives in the retained source document, separate
        // from the evaluated render geometry.
        if matches!(object.ty, ObjectType::Armature | ObjectType::Empty) {
            continue;
        }
        ensure!(
            object.visible,
            "object '{}' is hidden; visibility is not representable",
            object.name
        );
        ensure!(
            object.modifiers.iter().all(|m| m.kind == "ARMATURE"),
            "object '{}' has modifiers; apply them before import",
            object.name
        );
        match object.ty {
            ObjectType::Mesh => {
                ensure!(!object.name.is_empty(), "mesh object has an empty name");
                ensure!(
                    mesh_names.insert(object.name.clone()),
                    "mesh name '{}' conflicts with another object or built-in name",
                    object.name
                );
                let mesh = meshes.get(&object.data).with_context(|| {
                    format!("mesh object '{}' references missing mesh data", object.name)
                })?;
                let geometry =
                    import_geometry(&blend, &object, mesh, &material_map, &scene.materials)
                        .with_context(|| format!("mesh '{}'", object.name))?;
                stage_uv_attributes(&mut *textures, &object, mesh, &geometry, &material_map);
                let transform = transform_from_blend_matrix(object.matrix_world)
                    .with_context(|| format!("object '{}'", object.name))?;
                scene.meshes.push(MeshObject {
                    name: object.name,
                    transform,
                    geometry,
                });
            }
            ObjectType::Camera => {
                ensure!(
                    camera_object.is_none(),
                    "multiple camera objects are not representable"
                );
                let data = cameras.get(&object.data).with_context(|| {
                    format!(
                        "camera object '{}' references missing camera data",
                        object.name
                    )
                })?;
                ensure!(
                    data.camera_type == 0,
                    "camera '{}' uses {} projection; only perspective is representable",
                    data.name,
                    data.kind
                );
                ensure!(
                    data.lens.is_finite() && data.lens > 0.0,
                    "camera '{}' has an invalid lens",
                    data.name
                );
                ensure!(
                    !data.use_dof,
                    "camera '{}' uses depth of field, which is not representable",
                    data.name
                );
                ensure!(
                    data.shift_x.abs() <= EPSILON && data.shift_y.abs() <= EPSILON,
                    "camera '{}' uses lens shift, which is not representable",
                    data.name
                );
                ensure!(
                    (data.sensor_x - 36.0).abs() <= 1e-4 && (data.sensor_y - 24.0).abs() <= 1e-4,
                    "camera '{}' uses a custom sensor size, which is not representable",
                    data.name
                );
                let transform = transform_from_blend_matrix(object.matrix_world)
                    .with_context(|| format!("camera '{}'", data.name))?;
                scene.camera = transform;
                scene.lens = data.lens;
                camera_object = Some(object);
            }
            ObjectType::Light => {
                ensure!(
                    light_object.is_none(),
                    "multiple light objects are not representable"
                );
                let data = lights.get(&object.data).with_context(|| {
                    format!(
                        "light object '{}' references missing light data",
                        object.name
                    )
                })?;
                ensure!(
                    matches!(data.ty, LightType::Point),
                    "light '{}' is {}; only point lights are representable",
                    data.name,
                    data.ty
                );
                ensure!(
                    data.energy.is_finite() && data.energy >= 0.0 && data.exposure.is_finite(),
                    "light '{}' has invalid energy or exposure",
                    data.name
                );
                ensure_finite3(data.rgb, &format!("light '{}' color", data.name))?;
                let energy = data.energy * data.exposure.exp2();
                ensure!(
                    energy.is_finite() && energy >= 0.0,
                    "light '{}' energy overflows",
                    data.name
                );
                let transform = transform_from_blend_matrix(object.matrix_world)
                    .with_context(|| format!("light '{}'", data.name))?;
                scene.light = transform;
                scene.energy = energy;
                scene.light_color = data.rgb;
                light_object = Some(object);
            }
            other => bail!(
                "object '{}' has type {}; only mesh, camera and light objects are representable",
                object.name,
                other
            ),
        }
    }

    for (index, mesh) in scene.meshes.iter().enumerate() {
        let _ = validate_geometry(
            &mesh.geometry,
            scene.materials.len(),
            &format!("mesh '{}'", mesh.name),
            false,
        )
        .with_context(|| format!("mesh {index}"))?;
    }
    Ok(scene)
}

// For node worlds, the viewport swatch is not the rendered background.
// The writer has a constant unit-strength background: fold strength into RGB.
pub(super) fn world_radiance(blend: &Blend<'_>, world: &ba_data_abi::blend::scene::World) -> Result<[f32; 3]> {
    let Some(tree) = blend.get(world.old).and_then(|w| w.follow("nodetree")) else {
        return Ok(world.color);
    };
    ensure!(tree.ty() == "bNodeTree", "invalid World node tree");
    let tree = ba_data_abi::blend::material::NodeTree::from_value(tree);
    let output = tree
        .nodes_of("ShaderNodeOutputWorld")
        .max_by_key(|n| n.flag & 0x40)
        .context("missing World output")?;
    let mut outputs = tree
        .links
        .iter()
        .filter(|l| !l.muted && l.to_node == output.old);
    let surface = outputs.next().context("missing World surface")?;
    ensure!(
        surface.to_socket_name == "Surface" && outputs.next().is_none(),
        "unsupported World output links"
    );
    let background = tree
        .nodes_of("ShaderNodeBackground")
        .find(|node| node.old == surface.from_node)
        .context("only a constant World background is supported")?;
    ensure!(
        !tree
            .links
            .iter()
            .any(|l| !l.muted && l.to_node == background.old),
        "linked World background input"
    );
    let [r, g, b, _] = background
        .input("Color")
        .context("missing World color")?
        .color();
    let strength = background
        .input("Strength")
        .context("missing World strength")?
        .float();
    ensure!(
        strength.is_finite() && strength >= 0.,
        "invalid World strength"
    );
    Ok([r * strength, g * strength, b * strength])
}

pub(super) fn import_geometry(
    blend: &Blend<'_>,
    object: &Object,
    mesh: &BlendMesh,
    material_map: &HashMap<u64, usize>,
    materials: &[Shader],
) -> Result<Geometry> {
    ensure!(
        mesh.positions
            .iter()
            .all(|position| position.iter().all(|value| value.is_finite())),
        "non-finite vertex position"
    );
    ensure!(
        mesh.uvs
            .iter()
            .all(|uv| uv.iter().all(|value| value.is_finite())),
        "non-finite UV coordinate"
    );
    let face_count = mesh.face_offsets.len().saturating_sub(1);
    let has_material_layer = mesh.material_indices.iter().any(|&index| index != 0)
        || blend.get(mesh.old).is_some_and(|value| {
            value
                .array("attribute_storage.dna_attributes")
                .any(|attribute| attribute.string("name") == "material_index")
        });
    let implicit = !has_material_layer && object.material_slots.is_empty();
    let material_indices = if face_count == 0 || implicit {
        Vec::new()
    } else if object.material_slots.is_empty() {
        ensure!(
            mesh.material_indices.iter().all(|&index| index == 0),
            "faces reference material slot 0 but the object has no material slots"
        );
        if materials.is_empty() {
            Vec::new()
        } else {
            vec![0; face_count]
        }
    } else {
        ensure!(
            mesh.material_indices.len() == face_count,
            "material index count does not match faces"
        );
        let mut indices = Vec::with_capacity(face_count);
        for &slot_index in &mesh.material_indices {
            ensure!(slot_index >= 0, "negative material slot index");
            let slot = object
                .material_slots
                .get(slot_index as usize)
                .with_context(|| {
                    format!(
                        "face references missing material slot {slot_index} on object '{}'",
                        object.name
                    )
                })?;
            ensure!(
                !slot.is_empty(),
                "face references empty material slot {} on object '{}'",
                slot_index,
                object.name
            );
            let global = material_map.get(&slot.material).with_context(|| {
                format!(
                    "object '{}' slot {} references missing material '{}'",
                    object.name, slot_index, slot.name
                )
            })?;
            indices.push(i32::try_from(*global).context("too many materials")?);
        }
        indices
    };
    Ok(Geometry {
        positions: mesh.positions.clone(),
        edges: mesh.edges.clone(),
        face_offsets: mesh.face_offsets.clone(),
        corner_verts: mesh.corner_verts.clone(),
        uvs: mesh.uvs.as_ref().to_vec(),
        material_indices,
    })
}

fn resolve_uv_bindings(
    blend: &Blend<'_>,
    meshes: &HashMap<u64, BlendMesh>,
    material_map: &HashMap<u64, usize>,
    textures: &mut Textures,
) {
    let mut users: HashMap<usize, Vec<u64>> = HashMap::new();
    for object in blend.objects() {
        if object.ty != ObjectType::Mesh {
            continue;
        }
        let mut materials: HashSet<usize> = object
            .material_slots
            .iter()
            .filter_map(|slot| material_map.get(&slot.material).copied())
            .collect();
        if object.material_slots.is_empty() && material_map.values().any(|&index| index == 0) {
            materials.insert(0);
        }
        for material in materials {
            users.entry(material).or_default().push(object.data);
        }
    }
    for node in &mut textures.uv_nodes {
        let mut present = false;
        let mut auxiliary = false;
        if !node.uv_map.is_empty()
            && !node.from_instancer
            && let Some(mesh_ids) = users.get(&node.material)
        {
            for &mesh_old in mesh_ids {
                if let Some(mesh) = meshes.get(&mesh_old) {
                    if let Some(map) = mesh.uv_map(&node.uv_map) {
                        present = true;
                        if !std::sync::Arc::ptr_eq(&mesh.uvs, &map.values) {
                            auxiliary = true;
                        }
                    } else if !mesh.uvs.is_empty() {
                        auxiliary = true;
                    }
                }
            }
        }
        node.binding = if node.from_instancer
            || node.uv_map.is_empty()
            || (present && !auxiliary)
        {
            UvBinding::TextureCoordinate
        } else {
            UvBinding::Attribute
        };
    }
}

fn stage_uv_attributes(
    textures: &mut Textures,
    object: &Object,
    mesh: &BlendMesh,
    geometry: &Geometry,
    material_map: &HashMap<u64, usize>,
) {
    let mut materials: HashSet<usize> = object
        .material_slots
        .iter()
        .filter_map(|slot| material_map.get(&slot.material).copied())
        .collect();
    if object.material_slots.is_empty() && material_map.values().any(|&index| index == 0) {
        materials.insert(0);
    }
    let mut labels = Vec::new();
    for node in &textures.uv_nodes {
        if !matches!(node.binding, UvBinding::Attribute)
            || !materials.contains(&node.material)
            || node.uv_map.is_empty()
            || labels.contains(&node.uv_map)
        {
            continue;
        }
        if mesh.uv_map(&node.uv_map).is_some() {
            labels.push(node.uv_map.clone());
        }
    }
    if labels.is_empty() {
        return;
    }
    let positions: Vec<u8> = geometry
        .positions
        .iter()
        .flatten()
        .copied()
        .flat_map(color_bytes)
        .collect();
    let face_count = geometry.face_offsets.len().saturating_sub(1);
    let mut indices = Vec::new();
    let mut corners = Vec::new();
    for face in 0..face_count {
        let (Ok(start), Ok(end)) = (
            usize::try_from(geometry.face_offsets[face]),
            usize::try_from(geometry.face_offsets[face + 1]),
        ) else {
            continue;
        };
        let Some(verts) = geometry.corner_verts.get(start..end) else {
            continue;
        };
        if verts.len() < 3 || verts.iter().any(|&vertex| vertex < 0) {
            continue;
        }
        let first = verts[0] as u32;
        for offset in 1..verts.len() - 1 {
            indices.push([first, verts[offset] as u32, verts[offset + 1] as u32]);
            corners.extend([start, start + offset, start + offset + 1]);
        }
    }
    let tri_bytes: Vec<u8> = indices
        .iter()
        .flatten()
        .copied()
        .flat_map(u32::to_le_bytes)
        .collect();
    let position_hash = ba_data_abi::scene_graph::wire::slab_hash(
        13,
        7,
        12,
        geometry.positions.len() as u64,
        &positions,
    );
    let index_hash =
        ba_data_abi::scene_graph::wire::slab_hash(13, 9, 12, indices.len() as u64, &tri_bytes);
    let assets = &mut textures.assets;
    for label_name in labels {
        let Some(map) = mesh.uv_map(&label_name) else {
            continue;
        };
        if map.values.len() != geometry.corner_verts.len() {
            continue;
        }
        let mut values = Vec::with_capacity(corners.len() * 16);
        let mut valid = true;
        for &corner in &corners {
            let Some(&[u, v]) = map.values.get(corner) else {
                valid = false;
                break;
            };
            if !(u.is_finite() && v.is_finite() && u.abs() <= 1e10 && v.abs() <= 1e10) {
                valid = false;
                break;
            }
            values.extend([u, v, 0., 1.].into_iter().flat_map(color_bytes));
        }
        if !valid {
            continue;
        }
        let label = format!(".cycles.uv.{label_name}");
        let mut data = b"BAATTR01".to_vec();
        data.extend(position_hash);
        data.extend(index_hash);
        data.extend((object.name.len() as u32).to_le_bytes());
        data.extend(object.name.as_bytes());
        data.extend((label.len() as u32).to_le_bytes());
        data.extend(label.as_bytes());
        data.push(1);
        data.extend(values);
        let hash = ba_data_abi::scene_graph::wire::slab_hash(13, 1, 1, data.len() as u64, &data);
        let id = <[u8; 16]>::try_from(&hash[..16]).unwrap();
        assets.0.entry(id).or_insert(data);
    }
}

pub(super) const PARALLEL_BYTES: usize = 1 << 16;

pub(super) fn par_chunk_size(len: usize) -> usize {
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    len.div_ceil(workers.saturating_mul(4).max(1)).max(1)
}

pub(super) fn all_parallel<T: Sync>(items: &[T], f: impl Fn(&T) -> bool + Sync + Send) -> bool {
    if size_of_val(items) >= PARALLEL_BYTES {
        use rayon::prelude::*;
        let chunk = par_chunk_size(items.len());
        items.par_chunks(chunk).all(|part| part.iter().all(&f))
    } else {
        items.iter().all(f)
    }
}

fn has_negative_zero(values: &[f32]) -> bool {
    if size_of_val(values) >= PARALLEL_BYTES {
        use rayon::prelude::*;
        let chunk = par_chunk_size(values.len());
        values
            .par_chunks(chunk)
            .any(|part| part.iter().any(|v| v.to_bits() == 0x8000_0000))
    } else {
        values.iter().any(|v| v.to_bits() == 0x8000_0000)
    }
}

pub(super) fn append_f32_bytes(out: &mut Vec<u8>, values: &[f32]) {
    #[cfg(target_endian = "little")]
    {
        if !has_negative_zero(values) {
            out.extend_from_slice(bytemuck::cast_slice::<f32, u8>(values));
            return;
        }
    }
    out.reserve(values.len() * 4);
    for &value in values {
        out.extend_from_slice(&color_bytes(value));
    }
}

pub(super) fn append_f32_array_bytes<const N: usize>(out: &mut Vec<u8>, values: &[[f32; N]]) {
    let flat: &[f32] = bytemuck::cast_slice(values);
    append_f32_bytes(out, flat);
}

fn positions_hash(positions: &[[f32; 3]]) -> [u8; 32] {
    #[cfg(target_endian = "little")]
    {
        if !has_negative_zero(bytemuck::cast_slice::<[f32; 3], f32>(positions)) {
            return ba_data_abi::scene_graph::wire::slab_hash(
                13,
                7,
                12,
                positions.len() as u64,
                bytemuck::cast_slice::<[f32; 3], u8>(positions),
            );
        }
    }
    let mut bytes = Vec::with_capacity(positions.len() * 12);
    append_f32_array_bytes(&mut bytes, positions);
    ba_data_abi::scene_graph::wire::slab_hash(13, 7, 12, positions.len() as u64, &bytes)
}

pub(super) type MeshHashes = BTreeMap<ba_data_abi::scene_graph::Id, ([u8; 32], [u8; 32])>;

/// Bind a stored attribute to the current evaluated positions and entity ID.
pub(super) fn mesh_attribute_hashed(
    assets: &mut ba_data_abi::scene_graph::AssetIndex,
    mesh: &Mesh,
    index: usize,
    hashes: Option<&([u8; 32], [u8; 32])>,
    extra: usize,
    write: impl FnOnce(&mut Vec<u8>),
) -> Result<()> {
    mesh_attribute_for_entity(assets, mesh, id(3, index), hashes, extra, write)
}

pub(super) fn mesh_attribute_for_entity(
    assets: &mut ba_data_abi::scene_graph::AssetIndex,
    mesh: &Mesh,
    entity_id: ba_data_abi::scene_graph::Id,
    hashes: Option<&([u8; 32], [u8; 32])>,
    extra: usize,
    write: impl FnOnce(&mut Vec<u8>),
) -> Result<()> {
    let mut data = Vec::with_capacity(8 + 64 + 16 + extra);
    data.extend_from_slice(b"BAATTR02");
    let (positions, indices) = hashes.copied().unwrap_or_else(|| compute_mesh_hashes(mesh));
    data.extend(positions);
    data.extend(indices);
    data.extend(entity_id);
    write(&mut data);
    assets.intern_encoded(vec![data.into()])?;
    Ok(())
}

/// Remove stored `labels` of one entity before writing fresh values for them.
pub(super) fn drop_entity_attributes(
    assets: &mut ba_data_abi::scene_graph::AssetIndex,
    entity_id: ba_data_abi::scene_graph::Id,
    labels: &[&str],
) {
    const ENTITY: usize = 8 + 32 + 32;
    const LABEL: usize = ENTITY + 16;
    assets.0.retain(|_, data| {
        let data: &[u8] = data;
        if !data.starts_with(b"BAATTR02") || data.get(ENTITY..LABEL) != Some(&entity_id[..]) {
            return true;
        }
        let label = data.get(LABEL..LABEL + 4).and_then(|len| {
            let len = u32::from_le_bytes(len.try_into().ok()?) as usize;
            data.get(LABEL + 4..(LABEL + 4).checked_add(len)?)
        });
        !labels.iter().any(|name| label == Some(name.as_bytes()))
    });
}

pub(super) fn compute_mesh_hashes(mesh: &Mesh) -> ([u8; 32], [u8; 32]) {
    let positions = positions_hash(&mesh.positions);
    #[cfg(target_endian = "little")]
    let indices = ba_data_abi::scene_graph::wire::slab_hash(
        13,
        9,
        12,
        mesh.indices.len() as u64,
        bytemuck::cast_slice::<[u32; 3], u8>(&mesh.indices),
    );
    #[cfg(not(target_endian = "little"))]
    let indices = {
        let mut bytes = Vec::with_capacity(mesh.indices.len() * 12);
        for triangle in &mesh.indices {
            for &value in triangle {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        ba_data_abi::scene_graph::wire::slab_hash(13, 9, 12, mesh.indices.len() as u64, &bytes)
    };
    (positions, indices)
}

pub(super) fn mesh_hashes(data: &mut Vec<u8>, mesh: &Mesh) {
    let (positions, indices) = compute_mesh_hashes(mesh);
    data.extend(positions);
    data.extend(indices);
}
pub(super) fn color_bytes(value: f32) -> [u8; 4] {
    (if value == 0. { 0. } else { value }).to_le_bytes()
}

pub(super) fn canonical_zero(value: f32) -> f32 {
    if value == 0. { 0. } else { value }
}

fn shader_from_material(
    material: &Material,
    blend: &Blend<'_>,
    base: &std::path::Path,
    textures: &mut Textures,
    index: usize,
) -> Result<Shader> {
    let mut shader = Shader {
        name: material.name.clone(),
        ..Shader::default()
    };
    if let Some(tree) = material.node_tree() {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        let mut uv_by_node: HashMap<u64, usize> = HashMap::new();
        for node in &tree.nodes {
            match node.idname.as_str() {
                "ShaderNodeOutputMaterial"
                | "ShaderNodeBsdfPrincipled"
                | "ShaderNodeTexNoise"
                | "ShaderNodeValToRGB"
                | "ShaderNodeBump" => {}
                "ShaderNodeTexImage" => continue,
                "ShaderNodeUVMap" => {
                    let storage = blend
                        .get(node.old)
                        .and_then(|value| value.follow("storage"))
                        .context("malformed ShaderNodeUVMap")?;
                    let uv_map = storage.string("uv_map").to_owned();
                    let uv_index = textures.uv_nodes.len();
                    textures.uv_nodes.push(UvNode {
                        material: index,
                        uv_map,
                        from_instancer: (node.custom1 & 1) != 0,
                        binding: UvBinding::TextureCoordinate,
                    });
                    uv_by_node.insert(node.old, uv_index);
                    continue;
                }
                other => bail!(
                    "unsupported shader node '{other}'; only Principled, Image Texture, UV Map, Noise, Color Ramp and Bump are representable"
                ),
            }
            *counts.entry(node.idname.as_str()).or_default() += 1;
        }
        for (kind, count) in counts {
            ensure!(count <= 1, "multiple {kind} nodes are not representable");
        }
        let Some(principled) = tree.principled() else {
            bail!("material has a node tree without a Principled BSDF");
        };
        for link in &tree.links {
            if link.muted {
                continue;
            }
            let from = tree
                .nodes
                .iter()
                .find(|node| node.old == link.from_node)
                .context("shader link references a missing source node")?;
            let to = tree
                .nodes
                .iter()
                .find(|node| node.old == link.to_node)
                .context("shader link references a missing destination node")?;
            let from_ok = socket_matches(
                &link.from_socket_name,
                &link.from_socket_identifier,
                &["BSDF", "Fac", "Factor", "Color", "Normal", "UV"],
            );
            let to_ok = socket_matches(
                &link.to_socket_name,
                &link.to_socket_identifier,
                &[
                    "Surface",
                    "Vector",
                    "Fac",
                    "Factor",
                    "Height",
                    "Normal",
                    "Base Color",
                    "Emission Color",
                ],
            );
            let pair_ok = match (from.idname.as_str(), to.idname.as_str()) {
                ("ShaderNodeUVMap", "ShaderNodeTexImage")
                    if socket_matches(
                        &link.from_socket_name,
                        &link.from_socket_identifier,
                        &["UV"],
                    ) && socket_matches(
                        &link.to_socket_name,
                        &link.to_socket_identifier,
                        &["Vector"],
                    ) =>
                {
                    true
                }
                ("ShaderNodeTexImage", "ShaderNodeBsdfPrincipled")
                    if link.from_socket_name == "Color"
                        && matches!(
                            link.to_socket_name.as_str(),
                            "Base Color" | "Emission Color"
                        ) =>
                {
                    let tex = from.image().context("malformed ShaderNodeTexImage")?;
                    let hash = ba_core::blend_bridge::texture(
                        blend,
                        base,
                        tex.image_old,
                        &mut textures.assets,
                    )
                    .with_context(|| {
                        format!(
                            "ShaderNodeTexImage '{}'",
                            tex.image_name.as_deref().unwrap_or("<missing>")
                        )
                    })?;
                    let space = match blend
                        .get(tex.image_old)
                        .map(|im| im.string("colorspace_settings.name"))
                    {
                        Some("Non-Color") => "Non-Color",
                        _ => "sRGB",
                    };
                    let inlet = if link.to_socket_name == "Base Color" {
                        "base_color"
                    } else {
                        "emission_color"
                    };
                    let uv = tree.links.iter().find_map(|input| {
                        if input.muted || input.to_node != from.old {
                            return None;
                        }
                        if !socket_matches(
                            &input.to_socket_name,
                            &input.to_socket_identifier,
                            &["Vector"],
                        ) {
                            return None;
                        }
                        let source = tree.nodes.iter().find(|node| node.old == input.from_node)?;
                        (source.idname == "ShaderNodeUVMap")
                            .then(|| uv_by_node.get(&source.old).copied())
                            .flatten()
                    });
                    textures.links.push(TextureLink {
                        material: index,
                        inlet,
                        hash,
                        space,
                        uv,
                    });
                    true
                }
                ("ShaderNodeBsdfPrincipled", "ShaderNodeOutputMaterial") => {
                    socket_matches(
                        &link.from_socket_name,
                        &link.from_socket_identifier,
                        &["BSDF"],
                    ) && socket_matches(
                        &link.to_socket_name,
                        &link.to_socket_identifier,
                        &["Surface"],
                    )
                }
                ("ShaderNodeTexNoise", "ShaderNodeValToRGB") => {
                    socket_matches(
                        &link.from_socket_name,
                        &link.from_socket_identifier,
                        &["Fac", "Factor"],
                    ) && socket_matches(
                        &link.to_socket_name,
                        &link.to_socket_identifier,
                        &["Fac", "Factor"],
                    )
                }
                ("ShaderNodeValToRGB", "ShaderNodeBump") => {
                    socket_matches(
                        &link.from_socket_name,
                        &link.from_socket_identifier,
                        &["Color"],
                    ) && socket_matches(
                        &link.to_socket_name,
                        &link.to_socket_identifier,
                        &["Height"],
                    )
                }
                ("ShaderNodeBump", "ShaderNodeBsdfPrincipled") => {
                    socket_matches(
                        &link.from_socket_name,
                        &link.from_socket_identifier,
                        &["Normal"],
                    ) && socket_matches(
                        &link.to_socket_name,
                        &link.to_socket_identifier,
                        &["Normal"],
                    )
                }
                _ => false,
            };
            ensure!(
                from_ok && to_ok && pair_ok,
                "unsupported shader link {} ({} -> {}) to {} ({})",
                from.idname,
                link.from_socket_name,
                link.from_socket_identifier,
                to.idname,
                link.to_socket_name
            );
        }
        for input in &principled.inputs {
            if input.is_linked()
                && !socket_matches(
                    &input.name,
                    &input.identifier,
                    &["Normal", "Base Color", "Emission Color"],
                )
            {
                bail!(
                    "linked Principled input '{}' is not representable",
                    input.name
                );
            }
        }
        let bsdf = principled
            .principled()
            .context("Principled BSDF node is missing typed inputs")?;
        shader.base_color = bsdf.base_color;
        shader.roughness = bsdf.roughness;
        shader.metallic = bsdf.metallic;
        let [r, g, b, _] = bsdf.emission_color;
        shader.emission_color = [r, g, b];
        shader.emission_strength = bsdf.emission_strength;
        shader.transmission = bsdf.transmission_weight;
        ensure_finite3(shader.emission_color, "emission color")?;
        ensure!(
            shader.emission_strength.is_finite() && shader.emission_strength >= 0.,
            "invalid emission strength"
        );
        ensure!(
            (0.0..=1.0).contains(&shader.transmission),
            "invalid transmission weight"
        );
        ensure!(
            bsdf.coat_weight.abs() <= EPSILON,
            "coat is not representable"
        );
        ensure!(
            bsdf.sheen_weight.abs() <= EPSILON,
            "sheen is not representable"
        );
        ensure!(
            bsdf.subsurface_weight.abs() <= EPSILON,
            "subsurface scattering is not representable"
        );
        ensure!(
            (bsdf.alpha - 1.0).abs() <= EPSILON,
            "alpha transparency is not representable"
        );
        ensure!(
            (bsdf.ior - 1.5).abs() <= EPSILON,
            "custom IOR is not representable"
        );
        shader.bump_strength = 0.0;
        if let Some(node) = tree.node_by_idname("ShaderNodeTexNoise") {
            let noise = node.noise().context("malformed Noise Texture node")?;
            shader.noise_scale = noise.scale;
        }
        if let Some(node) = tree.node_by_idname("ShaderNodeBump") {
            let bump = node.bump().context("malformed Bump node")?;
            shader.bump_strength = bump.strength;
        }
    } else {
        shader.base_color = material.base_color;
        shader.roughness = material.roughness;
        shader.metallic = material.metallic;
        shader.bump_strength = 0.0;
    }
    ensure!(
        shader.base_color.iter().all(|value| value.is_finite()),
        "non-finite base color"
    );
    ensure!(
        shader.roughness.is_finite() && shader.metallic.is_finite(),
        "non-finite roughness or metallic"
    );
    ensure!(
        shader.bump_strength.is_finite() && shader.noise_scale.is_finite(),
        "non-finite bump strength or noise scale"
    );
    Ok(shader)
}

fn socket_matches(name: &str, identifier: &str, wanted: &[&str]) -> bool {
    wanted
        .iter()
        .any(|&want| name == want || identifier == want)
}

fn ensure_finite3(vector: [f32; 3], what: &str) -> Result<()> {
    ensure!(
        vector.iter().all(|value| value.is_finite()),
        "non-finite {what}"
    );
    Ok(())
}

fn mat4_from_blend(matrix: [[f32; 4]; 4]) -> Mat4 {
    Mat4::from_cols_array(&[
        matrix[0][0],
        matrix[0][1],
        matrix[0][2],
        0.0,
        matrix[1][0],
        matrix[1][1],
        matrix[1][2],
        0.0,
        matrix[2][0],
        matrix[2][1],
        matrix[2][2],
        0.0,
        matrix[3][0],
        matrix[3][1],
        matrix[3][2],
        1.0,
    ])
}

/// The rotation of XYZ angles: about x first, then y, then z, as in Blender.
pub(crate) fn turn([x, y, z]: [f32; 3]) -> Quat {
    Quat::from_euler(EulerRot::ZYX, z, y, x)
}

/// The XYZ angles of a rotation.
pub(crate) fn angles(turn: Quat) -> [f32; 3] {
    let (z, y, x) = turn.to_euler(EulerRot::ZYX);
    [x, y, z]
}

pub(crate) fn mat4_from_transform(transform: &Transform) -> Result<Mat4> {
    ensure!(
        transform
            .location
            .iter()
            .chain(&transform.rotation)
            .chain(&transform.scale)
            .all(|value| value.is_finite()),
        "non-finite transform"
    );
    let rotation = turn(transform.rotation);
    Ok(Mat4::from_scale_rotation_translation(
        Vec3::from_array(transform.scale),
        rotation,
        Vec3::from_array(transform.location),
    ))
}

pub(super) fn transform_from_blend_matrix(matrix: [[f32; 4]; 4]) -> Result<Transform> {
    transform_from_mat4(mat4_from_blend(matrix))
}

pub(crate) fn transform_from_mat4(matrix: Mat4) -> Result<Transform> {
    let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
    ensure!(
        scale.is_finite() && rotation.is_finite() && translation.is_finite(),
        "non-finite transform"
    );
    let transform = Transform {
        location: translation.to_array(),
        rotation: angles(rotation),
        scale: scale.to_array(),
    };
    let actual = mat4_from_transform(&transform)?;
    let expected = matrix.to_cols_array();
    let actual = actual.to_cols_array();
    let matches = expected
        .iter()
        .zip(actual)
        .all(|(&a, b)| (a - b).abs() <= 2e-5 * a.abs().max(1.0));
    ensure!(
        matches,
        "transform is not representable as an XYZ Euler translation/rotation/scale"
    );
    Ok(transform)
}

fn validate_positions(positions: &[[f32; 3]], bounds: bool) -> (bool, bool) {
    let check = |part: &[[f32; 3]]| -> (bool, bool) {
        let mut nonfinite = false;
        let mut outside = false;
        for position in part {
            for &value in position {
                nonfinite |= !value.is_finite();
                if bounds {
                    outside |= value.abs() > 1e10;
                }
            }
        }
        (nonfinite, outside)
    };
    if size_of_val(positions) >= PARALLEL_BYTES {
        use rayon::prelude::*;
        let chunk = par_chunk_size(positions.len());
        let results: Vec<(bool, bool)> = positions.par_chunks(chunk).map(check).collect();
        results
            .into_iter()
            .fold((false, false), |(nf, out), (b, o)| (nf | b, out | o))
    } else {
        check(positions)
    }
}

fn validate_geometry(
    geometry: &Geometry,
    material_count: usize,
    what: &str,
    bounds: bool,
) -> Result<bool> {
    let vertex_count = geometry.positions.len();
    ensure!(
        vertex_count <= i32::MAX as usize,
        "{what}: too many vertices"
    );
    ensure!(
        geometry.corner_verts.len() <= i32::MAX as usize,
        "{what}: too many face corners"
    );
    ensure!(
        geometry.edges.len() <= i32::MAX as usize,
        "{what}: too many edges"
    );
    let (nonfinite, outside) = validate_positions(&geometry.positions, bounds);
    ensure!(!nonfinite, "{what}: non-finite vertex position");
    ensure!(!outside, "{what}: coordinate exceeds worker bounds");
    let corner_count = geometry.corner_verts.len();
    let mut triangles = false;
    let face_count = if geometry.face_offsets.is_empty() {
        ensure!(
            corner_count == 0,
            "{what}: corners present without face offsets"
        );
        0
    } else {
        ensure!(
            all_parallel(&geometry.face_offsets, |&offset| offset >= 0),
            "{what}: negative face offset"
        );
        let offsets = &geometry.face_offsets;
        let last = offsets.len() - 1;
        ensure!(
            offsets[0] == 0 && offsets[last] as usize == corner_count,
            "{what}: invalid face offsets"
        );
        let mut invalid = false;
        let mut all_triangles = true;
        let chunk = par_chunk_size(last);
        let check = |start: usize, highs: &[i32]| -> (Option<usize>, bool) {
            let mut bad = None;
            let mut all_tri = true;
            for (j, &hi) in highs.iter().enumerate() {
                let face = start + j;
                let lo = offsets[face];
                if hi < lo || hi - lo < 3 {
                    bad = Some(face);
                    break;
                }
                if hi - lo != 3 {
                    all_tri = false;
                }
            }
            (bad, all_tri)
        };
        if size_of_val(offsets) >= PARALLEL_BYTES && last > 1 {
            use rayon::prelude::*;
            let results: Vec<(Option<usize>, bool)> = offsets[1..]
                .par_chunks(chunk)
                .enumerate()
                .map(|(index, highs)| check(index * chunk, highs))
                .collect();
            for (bad, all_tri) in results {
                if bad.is_some() {
                    invalid = true;
                    break;
                }
                all_triangles &= all_tri;
            }
        } else if last > 0 {
            let (bad, all_tri) = check(0, &offsets[1..]);
            invalid = bad.is_some();
            all_triangles = all_tri;
        }
        ensure!(!invalid, "{what}: face has fewer than three corners");
        triangles = last > 0 && all_triangles;
        last
    };
    ensure!(face_count <= i32::MAX as usize, "{what}: too many faces");
    if triangles {
        let corners = &geometry.corner_verts;
        let chunk_faces = par_chunk_size(face_count);
        let check = |(ci, block): (usize, &[i32])| -> (bool, Option<(usize, i32)>) {
            let mut out = false;
            let mut repeated = None;
            for (j, c) in block.as_chunks::<3>().0.iter().enumerate() {
                if c[0] < 0
                    || c[1] < 0
                    || c[2] < 0
                    || c[0] as usize >= vertex_count
                    || c[1] as usize >= vertex_count
                    || c[2] as usize >= vertex_count
                {
                    out = true;
                    break;
                }
                if repeated.is_none() && (c[0] == c[1] || c[0] == c[2] || c[1] == c[2]) {
                    repeated = Some((ci * chunk_faces + j, c[0]));
                }
            }
            (out, repeated)
        };
        let results: Vec<(bool, Option<(usize, i32)>)> = if size_of_val(corners) >= PARALLEL_BYTES {
            use rayon::prelude::*;
            corners
                .par_chunks(chunk_faces * 3)
                .enumerate()
                .map(check)
                .collect()
        } else {
            corners
                .chunks(chunk_faces * 3)
                .enumerate()
                .map(check)
                .collect()
        };
        let mut out = false;
        let mut repeated = None;
        for (range_out, repeat) in results {
            out |= range_out;
            if repeated.is_none() {
                repeated = repeat;
            }
        }
        ensure!(!out, "{what}: corner vertex index out of range");
        if let Some((face, vertex)) = repeated {
            bail!("{what}: face {face} repeats vertex {vertex}");
        }
    } else {
        ensure!(
            all_parallel(&geometry.corner_verts, |&vertex| {
                vertex >= 0 && (vertex as usize) < vertex_count
            }),
            "{what}: corner vertex index out of range"
        );
        for face in 0..face_count {
            let start = geometry.face_offsets[face] as usize;
            let end = geometry.face_offsets[face + 1] as usize;
            let mut seen = HashSet::with_capacity(end - start);
            for &vertex in &geometry.corner_verts[start..end] {
                ensure!(
                    seen.insert(vertex),
                    "{what}: face {face} repeats vertex {vertex}"
                );
            }
        }
    }
    let mut seen_edges = HashSet::new();
    for &[a, b] in &geometry.edges {
        ensure!(
            a >= 0 && b >= 0 && (a as usize) < vertex_count && (b as usize) < vertex_count,
            "{what}: edge vertex index out of range"
        );
        ensure!(a != b, "{what}: self-loop edge");
        let key = if a < b { (a, b) } else { (b, a) };
        ensure!(seen_edges.insert(key), "{what}: duplicate edge");
    }
    if !geometry.uvs.is_empty() {
        ensure!(
            geometry.uvs.len() == corner_count,
            "{what}: UV count does not match corner count"
        );
        ensure!(
            all_parallel(&geometry.uvs, |uv| {
                uv.iter().all(|value| value.is_finite())
            }),
            "{what}: non-finite UV coordinate"
        );
    }
    if !geometry.material_indices.is_empty() {
        ensure!(
            geometry.material_indices.len() == face_count,
            "{what}: material index count does not match faces"
        );
        ensure!(
            all_parallel(&geometry.material_indices, |&index| {
                index >= 0 && (index as usize) < material_count
            }),
            "{what}: material slot index out of range"
        );
    }
    Ok(triangles)
}

pub(super) fn export_geometry(geometry: &Geometry, material_ids: &[[u8; 16]], what: &str) -> Result<Mesh> {
    let triangles = validate_geometry(geometry, material_ids.len(), what, true)?;
    let has_uvs = !geometry.uvs.is_empty();
    let face_count = geometry.face_offsets.len().saturating_sub(1);
    ensure!(
        face_count > 0 && !geometry.positions.is_empty(),
        "{what}: worker requires triangle geometry"
    );
    if has_uvs {
        ensure!(
            all_parallel(&geometry.uvs, |uv| uv.iter().all(|v| v.abs() <= 1e10)),
            "{what}: coordinate exceeds worker bounds"
        );
    }
    let mut indices = Vec::with_capacity(geometry.corner_verts.len() / 3);
    let mut uvs = if has_uvs {
        Vec::with_capacity(geometry.corner_verts.len())
    } else {
        Vec::new()
    };
    let mut tri_material = Vec::with_capacity(geometry.corner_verts.len() / 3);
    if triangles && !has_uvs {
        indices.resize(face_count, [0u32; 3]);
        let chunk = par_chunk_size(face_count);
        if size_of_val(&geometry.corner_verts) >= PARALLEL_BYTES {
            use rayon::prelude::*;
            indices
                .par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(ci, out)| {
                    let first = ci * chunk;
                    for (j, item) in out.iter_mut().enumerate() {
                        let c = &geometry.corner_verts[(first + j) * 3..][..3];
                        *item = [c[0] as u32, c[1] as u32, c[2] as u32];
                    }
                });
        } else {
            for (c, out) in geometry
                .corner_verts
                .as_chunks::<3>()
                .0
                .iter()
                .zip(indices.iter_mut())
            {
                *out = [c[0] as u32, c[1] as u32, c[2] as u32];
            }
        }
        tri_material = if geometry.material_indices.is_empty() {
            vec![0; face_count]
        } else if size_of_val(&geometry.material_indices) >= PARALLEL_BYTES {
            use rayon::prelude::*;
            geometry
                .material_indices
                .par_chunks(chunk)
                .map(|part| part.iter().map(|&slot| slot as u32).collect::<Vec<_>>())
                .collect::<Vec<_>>()
                .into_iter()
                .flatten()
                .collect()
        } else {
            geometry
                .material_indices
                .iter()
                .map(|&slot| slot as u32)
                .collect()
        };
    } else {
        for face in 0..face_count {
            let start = geometry.face_offsets[face] as usize;
            let end = geometry.face_offsets[face + 1] as usize;
            let corners = &geometry.corner_verts[start..end];
            let material = if geometry.material_indices.is_empty() {
                0
            } else {
                u32::try_from(geometry.material_indices[face])
                    .context("negative material slot index")?
            };
            let first = u32::try_from(corners[0]).context("negative vertex index")?;
            for offset in 1..corners.len() - 1 {
                let second = u32::try_from(corners[offset]).context("negative vertex index")?;
                let third = u32::try_from(corners[offset + 1]).context("negative vertex index")?;
                indices.push([first, second, third]);
                tri_material.push(material);
                if has_uvs {
                    uvs.push(geometry.uvs[start]);
                    uvs.push(geometry.uvs[start + offset]);
                    uvs.push(geometry.uvs[start + offset + 1]);
                }
            }
        }
    }
    ensure!(
        indices.len() <= i32::MAX as usize / 3,
        "{what}: triangle count exceeds BSG1 limit"
    );
    let tri_flags = vec![0u8; indices.len()];
    let mesh = Mesh {
        positions: geometry.positions.clone(),
        indices,
        normals: Vec::new(),
        corner_normals: false,
        uv: uvs,
        tri_material,
        tri_flags,
        attrs: Vec::new(),
        slots: material_ids.to_vec(),
        author_topology: NULL,
        deform: NULL,
    };
    Ok(mesh)
}

pub(super) fn material_graph(shader: &Shader) -> Result<MaterialGraph> {
    ensure!(
        shader.base_color.iter().all(|value| value.is_finite()),
        "non-finite base color"
    );
    ensure!(
        shader.roughness.is_finite()
            && shader.metallic.is_finite()
            && shader.bump_strength.is_finite()
            && shader.noise_scale.is_finite(),
        "non-finite material parameter"
    );
    let mut graph = MaterialGraph::principled([
        shader.base_color[0],
        shader.base_color[1],
        shader.base_color[2],
    ]);
    let params = &mut graph
        .nodes
        .get_mut(&1)
        .context("missing Principled node")?
        .params;
    // Base Color is RGB. The distinct Alpha input was checked during import.
    params.insert("metallic", Value::F32(shader.metallic));
    params.insert("roughness", Value::F32(shader.roughness));
    params.insert("emission_color", Value::F3(shader.emission_color));
    params.insert("emission_strength", Value::F32(shader.emission_strength));
    params.insert("transmission", Value::F32(shader.transmission));
    if shader.bump_strength == 0.0 {
        return Ok(graph);
    }
    graph.nodes.insert(
        2,
        GraphNode {
            ty: "noise_texture",
            params: BTreeMap::from([
                ("dimensions", Value::Enum("3D".into())),
                ("scale", Value::F32(shader.noise_scale)),
                ("detail", Value::F32(2.0)),
            ]),
        },
    );
    graph.nodes.insert(
        3,
        GraphNode {
            ty: "bump",
            params: BTreeMap::from([("strength", Value::F32(shader.bump_strength))]),
        },
    );
    graph.links.push(GraphLink {
        src: 2,
        out: "fac",
        dst: 3,
        inlet: "height",
    });
    graph.links.push(GraphLink {
        src: 3,
        out: "normal",
        dst: 1,
        inlet: "normal",
    });
    Ok(graph)
}

pub(crate) fn atmosphere(graph: &mut ba_data_abi::scene_graph::Scene, params: [f32; 4]) -> Result<()> {
    let [elevation, rotation, aerosol, strength] = params;
    let mut sky = background_graph([1.; 3]);
    let background = &mut sky.nodes.get_mut(&1).unwrap().params;
    background.remove("color");
    background.insert("strength", Value::F32(strength));
    sky.nodes.insert(2, GraphNode {
        ty: "sky_texture",
        params: BTreeMap::from([
            ("sky_type", Value::Enum("multiple_scattering".into())),
            ("sun_elevation", Value::F32(elevation)),
            ("sun_rotation", Value::F32(rotation)),
            ("sun_disc", Value::Bool(true)),
            ("aerosol_density", Value::F32(aerosol)),
        ]),
    });
    sky.links.push(GraphLink { src: 2, out: "color", dst: 1, inlet: "color" });
    graph.world.shader = graph.resources.material(&sky)?;
    Ok(())
}

pub(super) fn background_graph(color: [f32; 3]) -> MaterialGraph {
    MaterialGraph {
        nodes: BTreeMap::from([(
            1,
            GraphNode {
                ty: "background_shader",
                params: BTreeMap::from([
                    ("color", Value::F3(color)),
                    ("strength", Value::F32(1.0)),
                ]),
            },
        )]),
        links: vec![GraphLink {
            src: 1,
            out: "background",
            dst: 0,
            inlet: "surface",
        }],
    }
}

pub(crate) fn id(tag: u8, index: usize) -> [u8; 16] {
    let mut id = [0u8; 16];
    id[0] = tag;
    id[8..].copy_from_slice(&(index as u64).to_le_bytes());
    id
}

pub(crate) fn affine_from_transform(transform: &Transform, what: &str) -> Result<[f32; 12]> {
    let matrix = mat4_from_transform(transform).with_context(|| format!("{what} transform"))?;
    let determinant = matrix.determinant();
    ensure!(
        determinant.is_finite() && determinant.abs() > 1e-12,
        "{what}: singular transform cannot be represented in BSG1"
    );
    let columns = matrix.to_cols_array();
    ensure!(
        columns.iter().all(|v| v.abs() <= 1e10),
        "{what}: transform exceeds worker bounds"
    );
    Ok([
        columns[0],
        columns[4],
        columns[8],
        columns[12],
        columns[1],
        columns[5],
        columns[9],
        columns[13],
        columns[2],
        columns[6],
        columns[10],
        columns[14],
    ])
}

fn string_hash(scene: &mut ba_data_abi::scene_graph::Scene, text: &str, what: &str) -> Result<[u8; 32]> {
    ensure!(!text.is_empty(), "{what} is empty");
    ensure!(!text.contains('\0'), "{what} contains NUL");
    ensure!(text.len() <= 1024, "{what} exceeds 1024 bytes");
    scene
        .resources
        .string(text)
        .with_context(|| format!("interning {what}"))
}

/// Export a writer scene as a validated BSG1 descriptor and slab arena.
///
/// The descriptor is the canonical BSG1 v1 table and the arena packs the
/// snapshot's slabs in descriptor order with 64-byte alignment and zero
/// padding, including a full 64-byte allocation for empty slabs.
#[cfg(test)]
pub(crate) fn export_frame(
    scene: &Scene,
    textures: &Textures,
    width: u32,
    height: u32,
    samples: u32,
    configure: impl FnOnce(&mut ba_data_abi::scene_graph::Scene) -> Result<()>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let snapshot = export_snapshot(scene, textures, width, height, samples, configure)?;
    encode_snapshot(&snapshot)
}

#[cfg(test)]
pub(crate) fn export_snapshot(
    scene: &Scene,
    textures: &Textures,
    width: u32,
    height: u32,
    samples: u32,
    configure: impl FnOnce(&mut ba_data_abi::scene_graph::Scene) -> Result<()>,
) -> Result<Snapshot> {
    export_snapshot_prepared(scene, textures, width, height, samples, |graph, _| {
        configure(graph)
    })
}

pub(crate) fn export_snapshot_prepared(
    scene: &Scene,
    textures: &Textures,
    width: u32,
    height: u32,
    samples: u32,
    configure: impl FnOnce(&mut ba_data_abi::scene_graph::Scene, &MeshHashes) -> Result<()>,
) -> Result<Snapshot> {
    let mut graph = build_graph(scene, width, height, samples)?;
    let mesh_hashes: MeshHashes = graph
        .meshes
        .iter()
        .map(|(&mesh_id, mesh)| (mesh_id, compute_mesh_hashes(mesh)))
        .collect();
    graph.assets.clone_from(&textures.assets);
    for bytes in textures.arrays.values() {
        graph.resources.raw(8, bytes.clone())?;
    }
    for (&i, mat) in &textures.graphs {
        graph.materials.insert(
            id(5, i),
            super::shader::publish(mat, i, textures, &mut graph.assets)?,
        );
    }
    for (&index, attrs) in &textures.attributes {
        let mesh_id = id(4, index);
        let mesh = &graph.meshes[&mesh_id];
        for attribute in attrs {
            mesh_attribute_hashed(
                &mut graph.assets,
                mesh,
                index,
                mesh_hashes.get(&mesh_id),
                attribute.len(),
                |data| data.extend_from_slice(attribute),
            )?;
        }
    }
    configure(&mut graph, &mesh_hashes)?;
    for mesh in graph.meshes.values_mut() {
        for (uvs, &slot) in mesh
            .uv
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(&mesh.tri_material)
        {
            if let Some([u, v]) = textures.scale.get(&(slot as usize)) {
                for uv in uvs {
                    uv[0] *= u;
                    uv[1] *= v;
                }
            }
        }
    }
    // The writer shares all material slots. Cycles checks every bound slot
    // for UVs, even on an untextured mesh which never references that slot.
    if !textures.links.is_empty()
        || !textures.graphs.is_empty()
        || graph.assets.0.values().any(|a| a.starts_with(b"BAHAIR01"))
    {
        for mesh in graph.meshes.values_mut() {
            let mut remap = vec![None; mesh.slots.len()];
            let mut used = Vec::new();
            for slot in &mut mesh.tri_material {
                let old = *slot as usize;
                *slot = *remap[old].get_or_insert_with(|| {
                    used.push(mesh.slots[old]);
                    (used.len() - 1) as u32
                });
            }
            mesh.slots = used;
        }
    }
    for (index, obj) in scene.meshes.iter().enumerate() {
        let Some(mesh) = graph.meshes.get(&id(4, index)) else {
            continue;
        };
        if mesh.uv.is_empty()
            && mesh.slots.iter().any(|slot| {
                graph.materials.get(slot).is_some_and(|mat| {
                    mat.nodes.iter().any(|(&id, node)| {
                        node.ty == "image_texture"
                            && !mat.links.iter().any(|l| l.dst == id && l.inlet == "vector")
                    })
                })
            })
        {
            bail!(
                "mesh '{}' has an image map but no UVs; supply Obj.uv per corner",
                obj.name
            );
        }
    }
    let mut uv_ids: HashMap<(usize, usize), (u32, &'static str)> = HashMap::new();
    for link in &textures.links {
        let mat = graph
            .materials
            .get_mut(&id(5, link.material))
            .context("missing textured material")?;
        let uv = if let Some(uv_index) = link.uv {
            let node = textures
                .uv_nodes
                .get(uv_index)
                .context("missing UV map shader node")?;
            ensure!(
                node.material == link.material,
                "UV map node belongs to another material"
            );
            Some(if let Some(&existing) = uv_ids.get(&(link.material, uv_index)) {
                existing
            } else {
                let next = mat.nodes.keys().next_back().copied().unwrap_or(0) + 1;
                let (ty, params, out) = match &node.binding {
                    UvBinding::TextureCoordinate => (
                        "texture_coordinate",
                        BTreeMap::from([(
                            "from_dupli",
                            Value::Bool(node.from_instancer),
                        )]),
                        "UV",
                    ),
                    UvBinding::Attribute => (
                        "attribute",
                        BTreeMap::from([(
                            "attribute",
                            Value::Str(format!(".cycles.uv.{}", node.uv_map)),
                        )]),
                        "vector",
                    ),
                };
                mat.nodes
                    .insert(next, GraphNode { ty, params });
                let pair = (next, out);
                uv_ids.insert((link.material, uv_index), pair);
                pair
            })
        } else {
            None
        };
        let src = mat.nodes.keys().next_back().copied().unwrap_or(0) + 1;
        mat.nodes.insert(
            src,
            GraphNode {
                ty: "image_texture",
                params: BTreeMap::from([
                    ("filename", Value::Asset(link.hash)),
                    ("colorspace", Value::Str(link.space.into())),
                    ("alpha_type", Value::Enum("auto".into())),
                ]),
            },
        );
        if let Some((uv_src, uv_out)) = uv {
            mat.links.push(GraphLink {
                src: uv_src,
                out: uv_out,
                dst: src,
                inlet: "vector",
            });
        }
        mat.nodes.get_mut(&1).unwrap().params.remove(link.inlet);
        mat.links.push(GraphLink {
            src,
            out: "color",
            dst: 1,
            inlet: link.inlet,
        });
    }
    graph
        .build_with_mesh_hashes(&mesh_hashes)
        .context("invalid BSG1 scene")
}

fn build_graph(
    scene: &Scene,
    width: u32,
    height: u32,
    samples: u32,
) -> Result<ba_data_abi::scene_graph::Scene> {
    ensure!(
        width > 0 && height > 0,
        "render dimensions must be positive"
    );
    ensure!(
        width
            .checked_mul(height)
            .is_some_and(|pixels| pixels <= i32::MAX as u32),
        "render dimensions are too large"
    );
    ensure!(samples > 0, "sample count must be positive");
    ensure!(
        samples <= i32::MAX as u32,
        "sample count exceeds BSG1 limit"
    );
    ensure!(
        scene.lens.is_finite() && scene.lens > 0.0,
        "camera lens must be finite and positive"
    );
    ensure!(
        scene.energy.is_finite() && scene.energy >= 0.0,
        "light energy must be finite and non-negative"
    );
    ensure_finite3(scene.light_color, "light color")?;
    ensure_finite3(scene.world_color, "world color")?;

    let mut graph = ba_data_abi::scene_graph::Scene {
        provenance: "ba-ffi writer scene".into(),
        ..Default::default()
    };
    graph.render = RenderSettings {
        width,
        height,
        aspect: [1.0; 2],
        border: [0.0, 0.0, 1.0, 1.0],
        shutter: [0.0, 0.0],
        samples,
        seed: 0,
        camera: [0; 16],
        options: NULL,
    };

    let fallback = Shader {
        bump_strength: 0.,
        ..Default::default()
    };
    let shaders = if scene.materials.is_empty() && !scene.meshes.is_empty() {
        std::slice::from_ref(&fallback)
    } else {
        &scene.materials
    };
    let mut material_ids = Vec::with_capacity(shaders.len());
    for (index, shader) in shaders.iter().enumerate() {
        ensure!(!shader.name.is_empty(), "material has an empty name");
        let material_id = id(5, index);
        let material =
            material_graph(shader).with_context(|| format!("material '{}'", shader.name))?;
        graph.materials.insert(material_id, material);
        material_ids.push(material_id);
    }

    let world = background_graph(scene.world_color);
    graph.world = World {
        shader: graph
            .resources
            .material(&world)
            .context("encoding world shader")?,
        environment: NULL,
        rotation: IDENTITY,
        strength: 1.0,
        visibility: 63,
        options: NULL,
    };
    graph.color = ColorConfig {
        ocio_digest: NULL,
        linear_space: graph
            .resources
            .string("scene_linear")
            .context("encoding color space")?,
        display: graph.resources.string("sRGB").context("encoding display")?,
        view: graph.resources.string("AgX").context("encoding view")?,
        look: NULL,
        exposure: 0.0,
        gamma: 1.0,
    };

    let camera_entity = id(1, 0);
    let mut camera = Entity::new(camera_entity);
    camera.name = string_hash(&mut graph, "Camera", "camera name")?;
    camera.transform = affine_from_transform(&scene.camera, "camera")?;
    graph.entities.insert(camera_entity, camera);
    graph.cameras.insert(
        camera_entity,
        Camera {
            entity: camera_entity,
            projection: 1,
            fit: 0,
            lens_mm: scene.lens,
            sensor_x_mm: 36.0,
            sensor_y_mm: 24.0,
            shift_x: 0.0,
            shift_y: 0.0,
            ortho_scale: 1.0,
            near: 0.1,
            far: 1000.0,
            focus_m: 0.0,
            fstop: 0.0,
            aperture_ratio: 1.0,
            blade_rotation: 0.0,
            blades: 0,
            options: NULL,
        },
    );
    graph.render.camera = camera_entity;

    let light_entity = id(2, 0);
    let mut light = Entity::new(light_entity);
    light.name = string_hash(&mut graph, "Light", "light name")?;
    light.transform = affine_from_transform(&scene.light, "light")?;
    graph.entities.insert(light_entity, light);
    graph.lights.insert(
        light_entity,
        Light {
            entity: light_entity,
            kind: 1,
            flags: 0,
            rgb: scene.light_color,
            energy: scene.energy,
            size_x: 0.0,
            size_y: 0.0,
            radius: 0.0,
            spot_angle: 1.0,
            blend: 0.0,
            sun_angle: 0.0,
            shader: NULL,
            options: NULL,
        },
    );

    for (index, object) in scene.meshes.iter().enumerate() {
        let what = format!("mesh '{}'", object.name);
        let input = &object.geometry;
        let geometry = export_geometry(input, &material_ids, &what)?;
        let mesh_id = id(4, index);
        graph.meshes.insert(mesh_id, geometry);
        let entity_id = id(3, index);
        let mut entity = Entity::new(entity_id);
        entity.geometry = mesh_id;
        entity.transform = affine_from_transform(&object.transform, &what)?;
        if !object.name.is_empty() {
            entity.name = string_hash(&mut graph, &object.name, "mesh name")?;
        }
        graph.entities.insert(entity_id, entity);
    }

    Ok(graph)
}

pub(crate) fn encode_snapshot(snapshot: &Snapshot) -> Result<(Vec<u8>, Vec<u8>)> {
    let descriptor = snapshot.descriptor();
    struct Part<'a> {
        bytes: &'a [u8],
        start: usize,
        padding: usize,
    }
    let mut parts = Vec::new();
    let mut total = 0usize;
    for slab in snapshot.slabs() {
        let bytes = slab.bytes();
        let padding = if bytes.is_empty() {
            ALIGNMENT
        } else {
            (ALIGNMENT - bytes.len() % ALIGNMENT) % ALIGNMENT
        };
        let start = total;
        total = total
            .checked_add(bytes.len())
            .and_then(|value| value.checked_add(padding))
            .context("BSG1 arena size overflow")?;
        parts.push(Part {
            bytes,
            start,
            padding,
        });
    }
    let mut arena = Vec::new();
    arena
        .try_reserve_exact(total)
        .context("allocating BSG1 arena")?;
    if total >= 1 << 16 {
        let base = arena.as_mut_ptr() as usize;
        use rayon::prelude::*;
        let chunk = par_chunk_size(parts.len());
        parts.par_chunks(chunk).for_each(|group| {
            for part in group {
                let len = part.bytes.len();
                // SAFETY: parts are disjoint, cover exactly `total` bytes, and
                // every byte is written before `set_len` below.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (base + part.start) as *mut u8,
                        len + part.padding,
                    )
                };
                dst[..len].copy_from_slice(part.bytes);
                dst[len..].fill(0);
            }
        });
        // SAFETY: all bytes of the allocation have been initialized above.
        unsafe { arena.set_len(total) };
    } else {
        for part in parts {
            arena.extend_from_slice(part.bytes);
            arena.resize(arena.len() + part.padding, 0);
        }
    }
    let payloads = arena_payloads(&descriptor, &arena)?;
    Validated::new(&descriptor, payloads)
        .map_err(|error| anyhow!("invalid BSG1 output: {error}"))?;
    Ok((descriptor, arena))
}

pub(super) fn arena_payloads<'a>(descriptor: &[u8], arena: &'a [u8]) -> Result<Vec<&'a [u8]>> {
    ensure!(
        descriptor.len() >= 128 && &descriptor[..4] == b"BSG1",
        "invalid BSG1 descriptor header"
    );
    let count = u32::from_le_bytes(
        descriptor[24..28]
            .try_into()
            .context("truncated BSG1 descriptor")?,
    ) as usize;
    ensure!(
        descriptor.len() == 128 + count * 64,
        "invalid BSG1 descriptor length"
    );
    let mut offset = 0usize;
    let mut payloads = Vec::with_capacity(count);
    for index in 0..count {
        let row = &descriptor[128 + index * 64..128 + (index + 1) * 64];
        let length = usize::try_from(u64::from_le_bytes(
            row[48..56].try_into().context("truncated BSG1 entry")?,
        ))
        .context("BSG1 slab length does not fit in memory")?;
        let end = offset
            .checked_add(length)
            .context("BSG1 arena offset overflow")?;
        ensure!(
            end <= arena.len(),
            "BSG1 arena is truncated at slab {index}"
        );
        let payload = &arena[offset..end];
        let padding = if length == 0 {
            ALIGNMENT
        } else {
            (ALIGNMENT - length % ALIGNMENT) % ALIGNMENT
        };
        let padded_end = end
            .checked_add(padding)
            .context("BSG1 arena padding overflow")?;
        if index + 1 < count {
            ensure!(
                padded_end <= arena.len(),
                "BSG1 arena is truncated in padding after slab {index}"
            );
            ensure!(
                arena[end..padded_end].iter().all(|&byte| byte == 0),
                "BSG1 arena has nonzero padding after slab {index}"
            );
            offset = padded_end;
        } else if end == arena.len() {
            offset = end;
        } else {
            ensure!(
                padded_end == arena.len(),
                "BSG1 arena final allocation has wrong padding length"
            );
            ensure!(
                arena[end..padded_end].iter().all(|&byte| byte == 0),
                "BSG1 arena has nonzero final padding"
            );
            offset = padded_end;
        }
        payloads.push(payload);
    }
    ensure!(offset == arena.len(), "BSG1 arena length mismatch");
    Ok(payloads)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_data_abi::blend::Compression;

    /// Write the same geometry for the independent CLI oracle and the
    /// standalone renderer. Emission is a BSG1 graph parameter; the oracle
    /// assigns it through RNA.
    #[test]
    #[ignore = "set BA_AOV_FIXTURE to an empty directory"]
    fn write_aov_fixture() -> Result<()> {
        let dir =
            std::path::PathBuf::from(std::env::var_os("BA_AOV_FIXTURE").context("BA_AOV_FIXTURE")?);
        std::fs::create_dir_all(&dir)?;
        let mut positions = Vec::new();
        for z in [-1., 1.] {
            for y in [-1., 1.] {
                for x in [-1., 1.] {
                    positions.push([x, y, z]);
                }
            }
        }
        let corner_verts = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ]
        .into_iter()
        .flat_map(|[a, b, c, d]| [a, b, c, a, c, d])
        .collect();
        let mut scene = Scene::default();
        scene.light.location = [4., 1., 6.];
        scene.meshes.push(MeshObject {
            name: "Cube".into(),
            geometry: Geometry {
                positions,
                face_offsets: (0..=12).map(|i| i * 3).collect(),
                corner_verts,
                ..Default::default()
            },
            ..Default::default()
        });
        std::fs::write(dir.join("cube.blend"), scene.encode(Compression::Raw)?)?;
        let (sz, cz) = 0.45f64.sin_cos();
        let (sx, cx) = 0.35f64.sin_cos();
        for point in &mut scene.meshes[0].geometry.positions {
            let [x, y, z] = point.map(f64::from);
            let yr = x * sz + y * cz;
            *point = [
                (x * cz - y * sz) as f32,
                (yr * cx - z * sx) as f32,
                (yr * sx + z * cx) as f32,
            ];
        }
        let mut graph = build_graph(&scene, 512, 512, 4)?;
        let params = &mut graph
            .materials
            .get_mut(&id(5, 0))
            .unwrap()
            .nodes
            .get_mut(&1)
            .unwrap()
            .params;
        params.insert("emission_strength", Value::F32(2.));
        params.insert("emission_color", Value::F3([1., 0.2, 0.1]));
        let (descriptor, arena) = encode_snapshot(&graph.build()?)?;
        std::fs::write(dir.join("scene.bsg"), descriptor)?;
        std::fs::write(dir.join("scene.bin"), arena)?;
        Ok(())
    }

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() <= 2e-4 * a.abs().max(b.abs()).max(1.0)
    }

    fn approx3(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(&x, y)| approx(x, y))
    }

    fn triangle_mesh() -> MeshObject {
        MeshObject {
            name: "Triangle".into(),
            transform: Transform {
                location: [1.5, -2.0, 3.0],
                rotation: [0.2, -0.4, 0.7],
                scale: [1.0, 0.75, 1.25],
            },
            geometry: Geometry {
                positions: vec![
                    [-1.0, -1.0, 0.0],
                    [1.0, -1.0, 0.0],
                    [0.0, 1.0, 0.5],
                    [2.0, 1.0, 0.5],
                ],
                edges: vec![[0, 1], [1, 2], [2, 0], [1, 3], [3, 2]],
                face_offsets: vec![0, 3, 6],
                corner_verts: vec![0, 1, 2, 1, 3, 2],
                uvs: vec![
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [0.5, 1.0],
                    [1.0, 0.0],
                    [1.5, 1.0],
                    [1.0, 1.0],
                ],
                material_indices: vec![0, 1],
            },
        }
    }

    fn import(bytes: &[u8]) -> Result<Scene> {
        import_with_textures(bytes, std::path::Path::new("."), &mut Textures::default())
    }
    fn export(scene: &Scene, width: u32, height: u32, samples: u32) -> Result<(Vec<u8>, Vec<u8>)> {
        export_frame(scene, &Textures::default(), width, height, samples, |_| Ok(()))
    }

    fn sample_scene() -> Scene {
        Scene {
            materials: vec![
                Shader {
                    name: "Red".into(),
                    base_color: [0.8, 0.1, 0.2, 1.0],
                    roughness: 0.35,
                    metallic: 0.1,
                    bump_strength: 0.4,
                    noise_scale: 7.0,
                    ..Default::default()
                },
                Shader {
                    name: "Blue".into(),
                    base_color: [0.1, 0.2, 0.9, 1.0],
                    roughness: 0.6,
                    metallic: 0.8,
                    bump_strength: 0.0,
                    noise_scale: 3.0,
                    ..Default::default()
                },
            ],
            meshes: vec![triangle_mesh()],
            camera: Transform {
                location: [2.0, -3.0, 5.0],
                rotation: [0.1, 0.2, 0.3],
                scale: [1.0, 1.0, 1.0],
            },
            lens: 42.0,
            light: Transform {
                location: [-2.0, 4.0, 5.0],
                rotation: [-0.2, 0.5, 0.0],
                scale: [1.0, 2.0, 1.0],
            },
            energy: 750.0,
            light_color: [1.0, 0.8, 0.6],
            world_color: [0.02, 0.03, 0.04],
        }
    }

    fn parse_published<'a>(descriptor: &[u8], arena: &'a [u8]) -> Validated<'a> {
        let payloads = arena_payloads(descriptor, arena).expect("arena layout");
        Validated::new(descriptor, payloads).expect("validated BSG1")
    }

    /// The standalone worker reads arenas of any size the format allows.
    #[test]
    #[ignore = "needs 4 GB of memory and 1.5 GB of disk"]
    fn arenas_above_one_gibibyte_export_and_validate() -> Result<()> {
        const TRIANGLES: usize = 90_000_000;
        let mut scene = sample_scene();
        let geometry = &mut scene.meshes[0].geometry;
        geometry.corner_verts = [0, 1, 2].repeat(TRIANGLES);
        geometry.face_offsets = (0..=TRIANGLES as i32).map(|i| i * 3).collect();
        geometry.uvs.clear();
        geometry.material_indices.clear();
        let (descriptor, arena) = export(&scene, 32, 32, 1)?;
        assert!(arena.len() > 1 << 30, "{} bytes", arena.len());

        if let Some(worker) = std::env::var_os("BA_CYCLES_WORKER") {
            let dir = tempfile::tempdir()?;
            let paths = ["scene.bsg", "scene.bin"].map(|name| dir.path().join(name));
            std::fs::write(&paths[0], descriptor)?;
            std::fs::write(&paths[1], arena)?;
            let run = std::process::Command::new(worker)
                .arg("--scene")
                .arg(&paths[0])
                .arg("--arena")
                .arg(&paths[1])
                .args(["--device", "CPU", "--validate"])
                .output()?;
            ensure!(
                run.status.success(),
                "worker: {}",
                String::from_utf8_lossy(&run.stderr)
            );
        }
        Ok(())
    }

    #[test]
    fn export_produces_validated_worker_payload() {
        let scene = sample_scene();
        let (descriptor, arena) = export(&scene, 320, 240, 16).expect("export");
        assert_eq!(&descriptor[..4], b"BSG1");
        let view = parse_published(&descriptor, &arena);
        let root = view.root_record();
        assert_eq!(root.frame, 1);
        let render = view.render_settings();
        assert_eq!(
            (render.width, render.height, render.samples),
            (320, 240, 16)
        );
        let geometry_ids: Vec<_> = {
            let bytes = view.bytes(root.geometry).unwrap();
            bytes
                .as_chunks::<48>()
                .0
                .iter()
                .map(|row| <[u8; 16]>::try_from(&row[..16]).unwrap())
                .collect()
        };
        assert_eq!(geometry_ids.len(), 1);
        let mesh = view.mesh_view(geometry_ids[0]).expect("mesh view");
        assert_eq!(mesh.record.vertices, 4);
        assert_eq!(mesh.record.triangles, 2);
        assert_eq!(mesh.triangle(0), Some([0, 1, 2]));
        assert_eq!(mesh.triangle(1), Some([1, 3, 2]));
        assert_eq!(mesh.uv.unwrap().len(), 6);
        let tri_material: Vec<u32> = mesh
            .tri_material
            .iter()
            .map(|row| u32::from_le_bytes(*row))
            .collect();
        assert_eq!(tri_material, vec![0, 1]);
        assert_eq!(mesh.slots.len(), 2);

        let material_ids: Vec<_> = {
            let bytes = view.bytes(root.materials).unwrap();
            bytes
                .as_chunks::<48>()
                .0
                .iter()
                .map(|row| <[u8; 16]>::try_from(&row[..16]).unwrap())
                .collect()
        };
        assert_eq!(material_ids.len(), 2);
        let red = view.material(material_ids[0]).expect("red material");
        let principled = &red.nodes[&1];
        assert_eq!(principled.ty, "principled_bsdf");
        assert_eq!(principled.params["base_color"], Value::F3([0.8, 0.1, 0.2]));
        assert_eq!(principled.params["roughness"], Value::F32(0.35));
        assert_eq!(principled.params["metallic"], Value::F32(0.1));
        assert_eq!(red.nodes[&2].ty, "noise_texture");
        assert_eq!(red.nodes[&2].params["scale"], Value::F32(7.0));
        assert_eq!(red.nodes[&3].ty, "bump");
        assert_eq!(red.nodes[&3].params["strength"], Value::F32(0.4));

        let camera = view.camera(render.camera).expect("camera");
        assert_eq!(camera.lens_mm, 42.0);
        assert_eq!(camera.projection, 1);
        let entity = view.entity(camera.entity).expect("camera entity");
        let expected = mat4_from_transform(&scene.camera).unwrap().to_cols_array();
        assert!(entity.transform.iter().all(|value| value.is_finite()));
        assert!(approx(entity.transform[3], expected[12]));
        assert!(approx(entity.transform[7], expected[13]));
        assert!(approx(entity.transform[11], expected[14]));

        let light_id = {
            let bytes = view.bytes(root.lights).unwrap();
            let row = &bytes.as_chunks::<48>().0[0];
            <[u8; 16]>::try_from(&row[..16]).unwrap()
        };
        let light = view.light(light_id).expect("light");
        assert_eq!(light.kind, 1);
        assert_eq!(light.energy, 750.0);
        assert_eq!(light.rgb, [1.0, 0.8, 0.6]);
        let _ = entity.transform.len();
    }

    #[test]
    fn export_handles_quads_and_empty_materials() {
        let scene = Scene {
            meshes: vec![MeshObject {
                name: "Quad".into(),
                geometry: Geometry {
                    positions: vec![
                        [-1.0, -1.0, 0.0],
                        [1.0, -1.0, 0.0],
                        [1.0, 1.0, 0.0],
                        [-1.0, 1.0, 0.0],
                    ],
                    face_offsets: vec![0, 4],
                    corner_verts: vec![0, 1, 2, 3],
                    uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        };
        let (descriptor, arena) = export(&scene, 64, 64, 4).expect("export");
        let view = parse_published(&descriptor, &arena);
        let root = view.root_record();
        let materials = view.bytes(root.materials).unwrap();
        assert_eq!(materials.len(), 48);
        let geometry = view.bytes(root.geometry).unwrap();
        let mesh_id = <[u8; 16]>::try_from(&geometry[..16]).unwrap();
        let mesh = view.mesh_view(mesh_id).expect("mesh");
        assert_eq!(mesh.record.triangles, 2);
        assert_eq!(mesh.slots.len(), 1);
        assert_eq!(mesh.triangle(0), Some([0, 1, 2]));
        assert_eq!(mesh.triangle(1), Some([0, 2, 3]));
    }

    #[test]
    fn import_roundtrips_writer_scene() {
        let scene = sample_scene();
        let bytes = scene.encode(Compression::Raw).expect("encode blend");
        let imported = import(&bytes).expect("import blend");
        assert_eq!(imported.materials.len(), 2);
        for (got, want) in imported.materials.iter().zip(&scene.materials) {
            assert_eq!(got.name, want.name);
            assert!(
                got.base_color
                    .iter()
                    .zip(want.base_color)
                    .all(|(&x, y)| approx(x, y))
            );
            assert!(approx(got.roughness, want.roughness));
            assert!(approx(got.metallic, want.metallic));
            assert!(approx(got.bump_strength, want.bump_strength));
            assert!(approx(got.noise_scale, want.noise_scale));
        }
        assert_eq!(imported.meshes.len(), 1);
        let got = &imported.meshes[0];
        let want = &scene.meshes[0];
        assert_eq!(got.name, want.name);
        assert!(approx3(got.transform.location, want.transform.location));
        assert!(
            got.transform
                .rotation
                .iter()
                .zip(want.transform.rotation)
                .all(|(&x, y)| approx(x, y))
        );
        assert!(approx3(got.transform.scale, want.transform.scale));
        assert_eq!(got.geometry.positions, want.geometry.positions);
        assert_eq!(got.geometry.face_offsets, want.geometry.face_offsets);
        assert_eq!(got.geometry.corner_verts, want.geometry.corner_verts);
        assert_eq!(got.geometry.uvs, want.geometry.uvs);
        assert_eq!(
            got.geometry.material_indices,
            want.geometry.material_indices
        );
        assert!(approx(imported.lens, scene.lens));
        assert!(approx3(imported.camera.location, scene.camera.location));
        assert!(approx(imported.energy, scene.energy));
        assert!(approx3(imported.light_color, scene.light_color));
        assert!(approx3(imported.world_color, scene.world_color));
        assert!(imported.meshes[0].geometry.edges.len() >= want.geometry.edges.len());

        let (descriptor, arena) = export(&imported, 128, 96, 8).expect("export imported");
        parse_published(&descriptor, &arena);

        let reencoded = imported.encode(Compression::Raw).expect("reencode blend");
        let again = import(&reencoded).expect("second import");
        assert_eq!(again.meshes[0].geometry.positions, want.geometry.positions);
        assert_eq!(again.materials.len(), 2);
    }

    #[test]
    fn rejects_unrepresentable_export_scenes() {
        let scene = sample_scene();
        assert!(export(&scene, 0, 240, 16).is_err());
        assert!(export(&scene, 320, 240, 0).is_err());

        let mut invalid = scene.clone();
        invalid.meshes[0].geometry = Geometry::default();
        assert!(export(&invalid, 64, 64, 4).is_err());
        invalid = scene.clone();
        invalid.meshes[0].geometry.positions[0][0] = 1e11;
        assert!(export(&invalid, 64, 64, 4).is_err());
        invalid = scene.clone();
        invalid.meshes[0].transform.location[0] = 1e11;
        assert!(export(&invalid, 64, 64, 4).is_err());
        let mut singular = scene.clone();
        singular.meshes[0].transform.scale = [1.0, 0.0, 1.0];
        assert!(export(&singular, 320, 240, 16).is_err());

        let mut bad_material = scene.clone();
        bad_material.materials[0].base_color[0] = f32::NAN;
        assert!(export(&bad_material, 320, 240, 16).is_err());

        let mut bad_slot = scene.clone();
        bad_slot.meshes[0].geometry.material_indices = vec![0, 2];
        assert!(export(&bad_slot, 320, 240, 16).is_err());

        let mut bad_face = scene.clone();
        bad_face.meshes[0].geometry.face_offsets = vec![0, 2, 6];
        assert!(export(&bad_face, 320, 240, 16).is_err());
    }

    #[test]
    fn render_sockets_override_viewport_and_base_color_alpha() -> Result<()> {
        let mut scene = sample_scene();
        scene.materials[0].base_color[3] = 0.;
        let graph = material_graph(&scene.materials[0])?;
        assert!(matches!(graph.nodes[&1].params["alpha"], Value::F32(1.)));
        let data = scene.encode(Compression::Raw)?;
        let mut file = Blend::parse(&data)?;
        let world = file.ids("WO").next().unwrap();
        let (id, offset) = (world.old(), world.field("horr").unwrap().offset());
        file.data_mut(id).unwrap()[offset..offset + 4].copy_from_slice(&0.9f32.to_le_bytes());
        let reopened = import(file.as_bytes())?;
        assert!(approx3(reopened.world_color, scene.world_color));
        Ok(())
    }


    const PNG: &[u8] = &[
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
        0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
        0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78,
        0x9c, 0x63, 0x60, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0xe2, 0x21, 0xbc, 0x33, 0x00,
        0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];

    fn uv_map_blend(
        dir: &std::path::Path,
        uv_map: &str,
        from_instancer: bool,
        secondary: bool,
    ) -> Result<std::path::PathBuf> {
        let atlas_path = dir.join("atlas.png");
        std::fs::write(&atlas_path, PNG)?;
        let blend_path = dir.join("uv.blend");
        let mut engine = ba_core::dom::NativeEngine::new()
            .map_err(|e| anyhow::anyhow!("NativeEngine::new: {e}"))?;
        let cstr = |s: &str| std::ffi::CString::new(s).expect("cstr");
        let check = |status: crate::BaStatus, label: &str| -> Result<()> {
            ensure!(
                status == crate::BaStatus::Ok,
                "{label} failed: {status:?} ({})",
                crate::last_error_string()
            );
            Ok(())
        };
        let (res, _) = crate::with_engine_scene(&mut engine, |s| -> Result<()> {
            let mut obj_id = 0u32;
            let mut mat_id = 0u32;
            let mut tex_id = 0u32;
            let mut uv_id = 0u32;
            let mut unused_id = 0u32;
            let mat = crate::film::BaMaterial {
                rgb: [0.8, 0.8, 0.8],
                metallic: 0.0,
                roughness: 0.5,
                emission: [0.0, 0.0, 0.0],
                strength: 0.0,
                transmission: 0.0,
                bump: 0.0,
                noise_scale: 0.0,
            };
            unsafe {
                check(
                    crate::film::ba_scene_primitive(
                        s,
                        cstr("Quad").as_ptr(),
                        1,
                        2.0,
                        2.0,
                        0.0,
                        0,
                        &mut obj_id,
                    ),
                    "ba_scene_primitive",
                )?;
                check(
                    crate::film::ba_scene_material(s, cstr("M").as_ptr(), &mat, &mut mat_id),
                    "ba_scene_material",
                )?;
                check(crate::film::ba_scene_assign(s, obj_id, mat_id), "ba_scene_assign")?;
                check(
                    crate::shader::ba_shader_node_add(
                        s,
                        mat_id,
                        cstr("image_texture").as_ptr(),
                        &mut tex_id,
                    ),
                    "add image_texture",
                )?;
                check(
                    crate::shader::ba_shader_set_image(
                        s,
                        mat_id,
                        tex_id,
                        cstr(&atlas_path.to_string_lossy()).as_ptr(),
                    ),
                    "set_image",
                )?;
                check(
                    crate::shader::ba_shader_node_add(
                        s,
                        mat_id,
                        cstr("uv_map").as_ptr(),
                        &mut uv_id,
                    ),
                    "add uv_map",
                )?;
                check(
                    crate::shader::ba_shader_set_str(
                        s,
                        mat_id,
                        uv_id,
                        cstr("uv_map").as_ptr(),
                        cstr(uv_map).as_ptr(),
                    ),
                    "set uv_map",
                )?;
                check(
                    crate::shader::ba_shader_link(
                        s,
                        mat_id,
                        uv_id,
                        cstr("UV").as_ptr(),
                        tex_id,
                        cstr("Vector").as_ptr(),
                    ),
                    "link uv->tex",
                )?;
                check(
                    crate::shader::ba_shader_link(
                        s,
                        mat_id,
                        tex_id,
                        cstr("Color").as_ptr(),
                        1,
                        cstr("Base Color").as_ptr(),
                    ),
                    "link tex->bsdf",
                )?;
                check(
                    crate::shader::ba_shader_node_add(
                        s,
                        mat_id,
                        cstr("uv_map").as_ptr(),
                        &mut unused_id,
                    ),
                    "add unused uv_map",
                )?;
                check(
                    crate::shader::ba_shader_set_str(
                        s,
                        mat_id,
                        unused_id,
                        cstr("uv_map").as_ptr(),
                        cstr(uv_map).as_ptr(),
                    ),
                    "set unused uv_map",
                )?;
                check(
                    crate::ba_scene_save_blend(s, cstr(&blend_path.to_string_lossy()).as_ptr()),
                    "save_blend",
                )?;
            }
            Ok(())
        });
        res?;
        let saved = std::fs::read(&blend_path)?;
        let mut bytes = Blend::parse(&saved)?.to_bytes(Compression::Raw)?;
        if from_instancer {
            patch_uv_map_custom1(&mut bytes)?;
        }
        if secondary {
            bytes = add_secondary_uv(&bytes, "Secondary")?;
        }
        std::fs::write(&blend_path, bytes)?;
        Ok(blend_path)
    }

    fn patch_uv_map_custom1(bytes: &mut [u8]) -> Result<()> {
        let file = Blend::parse(bytes)?;
        let material = file.materials().next().context("missing test material")?;
        let tree = material
            .node_tree()
            .context("missing test material node tree")?;
        let node_old = tree
            .node_by_idname("ShaderNodeUVMap")
            .context("missing test UV map node")?
            .old;
        let value = file.get(node_old).context("missing UV map node data")?;
        let field = value.field("custom1").context("missing custom1")?;
        let len = field.bytes().len();
        let start = file.block(node_old).context("missing UV node block")?.start + field.offset();
        let raw = 1i16.to_le_bytes();
        bytes[start..start + len].copy_from_slice(&raw[..len]);
        Ok(())
    }

    fn add_secondary_uv(bytes: &[u8], name: &str) -> Result<Vec<u8>> {
        let file = Blend::parse(bytes)?;
        let header = file.header();
        let mesh = file.meshes().next().context("missing mesh")??;
        let corner_count = mesh.corner_verts.len();
        ensure!(mesh.uvs.len() == corner_count, "test mesh UV count");
        let mesh_value = file.get(mesh.old).context("missing mesh data")?;
        let attrs_ptr = mesh_value.ptr("attribute_storage.dna_attributes");
        let attrs_count = mesh_value.int("attribute_storage.dna_attributes_num") as usize;
        let attrs_block = *file.block(attrs_ptr).context("missing attribute array")?;
        let attrs_sdna = attrs_block.sdna;
        let attr_size = file
            .dna()
            .structure(attrs_sdna)
            .context("missing Attribute schema")?
            .size;
        let attrs_payload = file.payload(&attrs_block);
        let mut uv_attr_bytes = None;
        let mut uv_array_block = None;
        for index in 0..attrs_count {
            let row = &attrs_payload[index * attr_size..(index + 1) * attr_size];
            let name_offset = file
                .dna()
                .field(attrs_sdna, "name")
                .context("missing Attribute.name")?
                .offset;
            let name_ptr = u64::from_le_bytes(row[name_offset..name_offset + 8].try_into()?);
            let label = file.block(name_ptr).and_then(|block| {
                std::str::from_utf8(file.payload(block))
                    .ok()
                    .map(|text| text.trim_end_matches('\0').to_owned())
            });
            if label.as_deref() == Some("UVMap") {
                uv_attr_bytes = Some(row.to_vec());
                let data_offset = file
                    .dna()
                    .field(attrs_sdna, "data")
                    .context("missing Attribute.data")?
                    .offset;
                let data_ptr =
                    u64::from_le_bytes(row[data_offset..data_offset + 8].try_into()?);
                uv_array_block = file.block(data_ptr).cloned();
                break;
            }
        }
        let uv_attr = uv_attr_bytes.context("missing UVMap attribute")?;
        let uv_array = uv_array_block.context("missing UVMap attribute array")?;
        let uv_array_payload = file.payload(&uv_array).to_vec();
        let array_sdna = uv_array.sdna;
        let array_size = file
            .dna()
            .structure(array_sdna)
            .context("missing AttributeArray schema")?
            .size;
        ensure!(
            uv_array_payload.len() >= array_size,
            "truncated attribute array"
        );

        let mut next_old = file
            .blocks()
            .iter()
            .map(|block| block.old)
            .max()
            .unwrap_or(0)
            .checked_add(0x100)
            .context("block address overflow")?
            & !0xf;
        let mut alloc = || {
            next_old += 0x10;
            next_old
        };

        let mut name_payload = name.as_bytes().to_vec();
        name_payload.push(0);
        let name_old = alloc();
        let mut data_payload = Vec::with_capacity(corner_count * 8);
        for uv in mesh.uvs.iter() {
            data_payload.extend_from_slice(&(uv[0] + 0.25).to_le_bytes());
            data_payload.extend_from_slice(&(uv[1] - 0.25).to_le_bytes());
        }
        let data_old = alloc();
        let mut array_payload = uv_array_payload;
        let data_field = file
            .dna()
            .field(array_sdna, "data")
            .context("missing AttributeArray.data")?
            .offset;
        array_payload[data_field..data_field + 8].copy_from_slice(&data_old.to_le_bytes());
        let array_old = alloc();
        let attr_sdna = attrs_sdna;
        let name_field = file
            .dna()
            .field(attr_sdna, "name")
            .context("missing Attribute.name")?
            .offset;
        let data_ptr_field = file
            .dna()
            .field(attr_sdna, "data")
            .context("missing Attribute.data")?
            .offset;
        let mut new_attr = uv_attr;
        new_attr[name_field..name_field + 8].copy_from_slice(&name_old.to_le_bytes());
        new_attr[data_ptr_field..data_ptr_field + 8]
            .copy_from_slice(&array_old.to_le_bytes());
        let mut new_attrs = attrs_payload.to_vec();
        new_attrs.extend(new_attr);
        let new_attrs_old = alloc();

        let mut addition = Vec::new();
        let mut push_block = |code: [u8; 4], sdna: usize, old: u64, count: usize, payload: &[u8]| -> Result<()> {
            let block = ba_data_abi::blend::Block {
                code,
                old,
                sdna,
                count,
                len: payload.len(),
                start: 0,
            };
            addition.extend(block.encode(header)?);
            addition.extend_from_slice(payload);
            Ok(())
        };
        push_block(*b"DATA", 0, name_old, 1, &name_payload)?;
        push_block(*b"DATA", 0, data_old, 1, &data_payload)?;
        push_block(*b"DATA", array_sdna, array_old, 1, &array_payload)?;
        push_block(
            *b"DATA",
            attrs_sdna,
            new_attrs_old,
            attrs_count + 1,
            &new_attrs,
        )?;

        let mut raw = bytes.to_vec();
        let mesh_start = file.block(mesh.old).context("missing mesh block")?.start;
        let attrs_field = mesh_value
            .field("attribute_storage.dna_attributes")
            .context("missing dna_attributes")?;
        let count_field = mesh_value
            .field("attribute_storage.dna_attributes_num")
            .context("missing dna_attributes_num")?;
        raw[mesh_start + attrs_field.offset()..mesh_start + attrs_field.offset() + 8]
            .copy_from_slice(&new_attrs_old.to_le_bytes());
        let count_len = count_field.bytes().len();
        let count_raw = ((attrs_count + 1) as i64).to_le_bytes();
        raw[mesh_start + count_field.offset()..mesh_start + count_field.offset() + count_len]
            .copy_from_slice(&count_raw[..count_len]);
        let mesh_block = file.block(mesh.old).context("missing mesh block")?;
        let insert = mesh_block.start + mesh_block.len;
        raw.splice(insert..insert, addition);
        Ok(raw)
    }

    fn open_and_export_bsg1(
        blend: &std::path::Path,
        dir: &std::path::Path,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        use std::ffi::CString;
        let open = CString::new(blend.to_str().context("blend path")?)?;
        let descriptor_path = dir.join("scene.bsg");
        let arena_path = dir.join("scene.arena");
        let descriptor = CString::new(descriptor_path.to_str().context("descriptor path")?)?;
        let arena = CString::new(arena_path.to_str().context("arena path")?)?;
        let last_error = || unsafe {
            std::ffi::CStr::from_ptr(crate::ba_last_error())
                .to_string_lossy()
                .into_owned()
        };
        let mut handle = 0u64;
        let status = unsafe { crate::ba_scene_open_blend(open.as_ptr(), &mut handle) };
        ensure!(
            status == crate::BaStatus::Ok,
            "open failed: {:?}: {}",
            status,
            last_error()
        );
        let status = unsafe {
            crate::ba_scene_export_bsg1(
                handle,
                descriptor.as_ptr(),
                arena.as_ptr(),
                64,
                64,
                4,
            )
        };
        unsafe { crate::ba_scene_free(handle) };
        ensure!(
            status == crate::BaStatus::Ok,
            "export failed: {:?}: {}",
            status,
            last_error()
        );
        Ok((std::fs::read(descriptor_path)?, std::fs::read(arena_path)?))
    }

    #[test]
    fn imports_and_exports_uv_map_nodes_with_active_uv_and_from_instancer() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let blend = uv_map_blend(dir.path(), "UVMap", false, false)?;
        let (descriptor, arena) = open_and_export_bsg1(&blend, dir.path())?;
        let view = parse_published(&descriptor, &arena);
        let root = view.root_record();
        let materials = view.bytes(root.materials).unwrap();
        let ids: Vec<_> = materials
            .as_chunks::<48>()
            .0
            .iter()
            .map(|row| <[u8; 16]>::try_from(&row[..16]).unwrap())
            .collect();
        let graph = view.material(ids[0]).context("material")?;
        let coordinate = graph
            .nodes
            .values()
            .find(|node| node.ty == "texture_coordinate")
            .context("texture coordinate node")?;
        assert_eq!(
            coordinate.params.get("from_dupli"),
            Some(&Value::Bool(false))
        );
        let (coord_id, _) = graph
            .nodes
            .iter()
            .find(|(_, node)| node.ty == "texture_coordinate")
            .context("coordinate id")?;
        let image = graph
            .nodes
            .iter()
            .find(|(_, node)| node.ty == "image_texture")
            .context("image node")?;
        assert!(graph.links.iter().any(|link| {
            link.src == *coord_id
                && link.out == "UV"
                && link.dst == *image.0
                && link.inlet == "vector"
        }));
        assert!(arena_payloads(&descriptor, &arena)?
            .iter()
            .all(|payload| !payload.starts_with(b"BAATTR01")));

        let blend = uv_map_blend(dir.path(), "UVMap", true, false)?;
        let (descriptor, arena) = open_and_export_bsg1(&blend, dir.path())?;
        let view = parse_published(&descriptor, &arena);
        let root = view.root_record();
        let materials = view.bytes(root.materials).unwrap();
        let id = <[u8; 16]>::try_from(&materials[..16]).unwrap();
        let graph = view.material(id).context("material")?;
        let coordinate = graph
            .nodes
            .values()
            .find(|node| node.ty == "texture_coordinate")
            .context("texture coordinate node")?;
        assert_eq!(
            coordinate.params.get("from_dupli"),
            Some(&Value::Bool(true))
        );
        Ok(())
    }

    #[test]
    fn export_holds_only_what_the_worker_draws() -> Result<()> {
        use std::ffi::CString;
        let ok = |status: crate::BaStatus, what: &str| {
            let error = unsafe { std::ffi::CStr::from_ptr(crate::ba_last_error()) };
            assert_eq!(status, crate::BaStatus::Ok, "{what}: {error:?}");
        };
        let dir = tempfile::tempdir()?;
        let paths = ["scene.bsg", "scene.bin"].map(|name| dir.path().join(name));
        let [bsg, bin] = paths
            .each_ref()
            .map(|path| CString::new(path.to_str().unwrap()).unwrap());

        let mut engine = ba_core::dom::NativeEngine::new()?;
        engine.create_object("Root", None)?;
        engine.create_object("Unused", None)?;
        let ((), _) = crate::with_engine_scene(&mut engine, |scene| unsafe {
            let xyz = [-1.0f32, -1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0];
            let (mut child, mut root) = (0u32, 0u32);
            ok(
                crate::ba_scene_add_mesh(
                    scene,
                    c"Child".as_ptr(),
                    xyz.as_ptr(),
                    3,
                    [0u32, 1, 2].as_ptr(),
                    1,
                    &mut child,
                ),
                "mesh",
            );
            ok(crate::ba_scene_find_object(scene, c"Root".as_ptr(), &mut root), "root");
            ok(crate::ba_scene_parent(scene, child, root), "parent");
            let view = crate::BaCamera {
                eye: [0.0, -0.1, 3.0],
                target: [0.0; 3],
                lens_mm: 50.0,
                focus_m: 0.0,
                fstop: 0.0,
                shutter: 0.0,
                shutter_open: 0.0,
                shutter_close: 0.0,
                continuous: 0,
            };
            let mut camera = 0u32;
            ok(crate::ba_camera_add(scene, c"View".as_ptr(), &view, &mut camera), "camera");
            ok(crate::ba_camera_set_active(scene, camera), "active camera");
            ok(
                crate::ba_scene_export_bsg1(scene, bsg.as_ptr(), bin.as_ptr(), 32, 32, 1),
                "export",
            );
        });

        let (descriptor, arena) = (std::fs::read(&paths[0])?, std::fs::read(&paths[1])?);
        let view = parse_published(&descriptor, &arena);
        let root = view.root_record();
        let ids = |directory| {
            let rows = view.bytes(directory).unwrap_or(&[]).as_chunks::<48>().0;
            rows.iter().map(|row| <[u8; 16]>::try_from(&row[..16]).unwrap())
        };
        let pages = view.bytes(root.pages).unwrap().as_chunks::<32>().0;
        let entities: Vec<_> = pages
            .iter()
            .filter(|page| **page != [0; 32])
            .flat_map(|page| ids(*page))
            .map(|id| view.entity(id).unwrap())
            .collect();
        assert_eq!(entities.iter().filter(|e| e.geometry != [0; 16]).count(), 1);
        for entity in &entities {
            assert_eq!(entity.parent, [0; 16], "the worker takes world transforms");
            let bound = entity.geometry != [0; 16]
                || ids(root.cameras)
                    .any(|id| view.camera(id).unwrap().entity == entity.id)
                || ids(root.lights)
                    .any(|id| view.light(id).unwrap().entity == entity.id);
            assert!(bound, "the worker rejects an entity with nothing to draw");
        }

        if let Some(worker) = std::env::var_os("BA_CYCLES_WORKER") {
            let run = std::process::Command::new(worker)
                .arg("--scene")
                .arg(&paths[0])
                .arg("--arena")
                .arg(&paths[1])
                .args(["--device", "CPU", "--validate"])
                .output()?;
            ensure!(
                run.status.success(),
                "worker: {}",
                String::from_utf8_lossy(&run.stderr)
            );
        }
        Ok(())
    }
    #[test]
    fn imports_and_exports_secondary_uv_map_attribute() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let blend = uv_map_blend(dir.path(), "Secondary", false, true)?;
        let (descriptor, arena) = open_and_export_bsg1(&blend, dir.path())?;
        let view = parse_published(&descriptor, &arena);
        let root = view.root_record();
        let materials = view.bytes(root.materials).unwrap();
        let ids: Vec<_> = materials
            .as_chunks::<48>()
            .0
            .iter()
            .map(|row| <[u8; 16]>::try_from(&row[..16]).unwrap())
            .collect();
        let graph = view.material(ids[0]).context("material")?;
        let attribute = graph
            .nodes
            .values()
            .find(|node| node.ty == "attribute")
            .context("attribute node")?;
        assert_eq!(
            attribute.params.get("attribute"),
            Some(&Value::Str(".cycles.uv.Secondary".into()))
        );
        let (attr_id, _) = graph
            .nodes
            .iter()
            .find(|(_, node)| node.ty == "attribute")
            .context("attribute id")?;
        let image = graph
            .nodes
            .iter()
            .find(|(_, node)| node.ty == "image_texture")
            .context("image node")?;
        assert!(graph.links.iter().any(|link| {
            link.src == *attr_id
                && link.out == "vector"
                && link.dst == *image.0
                && link.inlet == "vector"
        }));
        let attrs: Vec<_> = arena_payloads(&descriptor, &arena)?
            .into_iter()
            .filter(|payload| payload.starts_with(b"BAATTR01"))
            .collect();
        assert_eq!(attrs.len(), 1);
        let attr = attrs[0];
        assert!(attr.windows(b"Quad".len()).any(|w| w == b"Quad"));
        assert!(
            attr.windows(b".cycles.uv.Secondary".len())
                .any(|w| w == b".cycles.uv.Secondary")
        );
        Ok(())
    }

    #[test]
    fn rejects_unsupported_or_malformed_import_input() {
        assert!(import(b"not a blend file").is_err());
        let scene = sample_scene();
        let bytes = scene.encode(Compression::Raw).expect("encode blend");
        let mut blend = Blend::parse(&bytes).expect("parse blend");
        let camera = blend.ids("CA").next().expect("camera");
        let (offset, endian) = {
            let field = camera.field("type").expect("camera type");
            (field.offset(), blend.header().endian)
        };
        let camera_old = camera.old();
        let data = blend.data_mut(camera_old).expect("camera bytes");
        let value: i16 = 1;
        let bytes_value = match endian {
            ba_data_abi::blend::Endian::Little => value.to_le_bytes(),
            ba_data_abi::blend::Endian::Big => value.to_be_bytes(),
        };
        data[offset..offset + 2].copy_from_slice(&bytes_value);
        assert!(import(blend.as_bytes()).is_err());
    }
    #[test]
    fn parallel_export_matches_scalar_references_and_snapshot_bytes() -> Result<()> {
        let side = 80u32;
        let width = side + 1;
        let mut positions = Vec::new();
        for y in 0..width {
            for x in 0..width {
                let px = if x == 0 { -0.0 } else { x as f32 * 0.01 };
                positions.push([px, y as f32 * 0.01, 0.0]);
            }
        }
        let mut indices = Vec::new();
        for y in 0..side {
            for x in 0..side {
                let i = y * width + x;
                indices.extend([i, i + 1, i + width, i + width, i + 1, i + width + 1]);
            }
        }
        let original_positions = positions.clone();
        let original_indices = indices.clone();
        let geometry = crate::film::triangles(positions, indices)
            .map_err(|(_, message)| anyhow::anyhow!(message))?;
        let expected_corners: Vec<i32> = original_indices.iter().map(|&v| v as i32).collect();
        let expected_offsets: Vec<i32> = (0..=original_indices.len() as i32).step_by(3).collect();
        assert_eq!(geometry.corner_verts, expected_corners);
        assert_eq!(geometry.face_offsets, expected_offsets);
        assert_eq!(geometry.positions, original_positions);

        let mut geometry = geometry;
        geometry.material_indices = vec![0; geometry.face_offsets.len() - 1];
        let material_ids = [[7u8; 16]];
        let mesh = export_geometry(&geometry, &material_ids, "parallel")?;
        let expected_indices: Vec<[u32; 3]> = original_indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        assert_eq!(mesh.positions, original_positions);
        assert_eq!(mesh.indices, expected_indices);
        assert_eq!(mesh.tri_material, vec![0; expected_indices.len()]);
        assert_eq!(mesh.tri_flags, vec![0; expected_indices.len()]);
        assert_eq!(mesh.slots, material_ids.to_vec());

        let mut position_bytes = Vec::new();
        for position in &mesh.positions {
            for &value in position {
                position_bytes.extend_from_slice(&color_bytes(value));
            }
        }
        let mut index_bytes = Vec::new();
        for triangle in &mesh.indices {
            for &value in triangle {
                index_bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        let scalar_positions: [u8; 32] = ba_data_abi::scene_graph::wire::slab_hasher(
            13,
            7,
            12,
            mesh.positions.len() as u64,
            position_bytes.len() as u64,
        )
        .update(&position_bytes)
        .finalize()
        .into();
        let scalar_indices: [u8; 32] = ba_data_abi::scene_graph::wire::slab_hasher(
            13,
            9,
            12,
            mesh.indices.len() as u64,
            index_bytes.len() as u64,
        )
        .update(&index_bytes)
        .finalize()
        .into();
        let hashes = compute_mesh_hashes(&mesh);
        assert_eq!(hashes, (scalar_positions, scalar_indices));

        let mut graph = ba_data_abi::scene_graph::Scene::default();
        let mesh_id = id(4, 0);
        let entity_id = id(3, 0);
        let mut entity = Entity::new(entity_id);
        entity.geometry = mesh_id;
        graph.entities.insert(entity_id, entity);
        graph.meshes.insert(mesh_id, mesh.clone());
        graph.materials.insert(
            material_ids[0],
            ba_data_abi::scene_graph::MaterialGraph::principled([0.5, 0.5, 0.5]),
        );
        let values: Vec<[f32; 4]> = mesh
            .positions
            .iter()
            .map(|p| [p[0], p[1], if p[2] == 0.0 { -0.0 } else { p[2] }, 1.0])
            .collect();
        let mut hash_map = MeshHashes::new();
        hash_map.insert(mesh_id, hashes);
        crate::liquid::rain_attribute(
            &mut graph,
            0,
            ".cycles.attr.snow_state",
            values.clone(),
            &hash_map,
        )?;
        let asset = graph
            .assets
            .0
            .values()
            .next()
            .context("rain attribute asset")?;
        let mut expected = b"BAATTR02".to_vec();
        expected.extend(scalar_positions);
        expected.extend(scalar_indices);
        expected.extend(id(3, 0));
        let label = ".cycles.attr.snow_state";
        expected.extend((label.len() as u32).to_le_bytes());
        expected.extend(label.as_bytes());
        expected.push(0);
        for value in &values {
            for &channel in value {
                expected.extend_from_slice(&color_bytes(channel));
            }
        }
        assert_eq!(asset.as_slice(), expected.as_slice());

        let with_cached_hashes =
            encode_snapshot(&graph.clone().build_with_mesh_hashes(&hash_map)?)?;
        let scalar_build = encode_snapshot(&graph.build()?)?;
        assert_eq!(with_cached_hashes, scalar_build);
        Ok(())
    }
}
