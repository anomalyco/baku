//! Conversion between Blender bytes, the typed writer scene and BSG1.
//!
//! Imports read a Blender file through `ba-blend` and lower it to
//! [`ba_blend::writer::Scene`]. Exports lower that same writer scene to a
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
use ba_blend::{
    Blend,
    material::Material,
    mesh::Mesh as BlendMesh,
    scene::{Camera as BlendCamera, Light as BlendLight, LightType, Object, ObjectType},
    writer::{Geometry, MeshObject, Scene, Shader, Transform},
};
use ba_scene_graph::{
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
#[derive(Default)]
pub(crate) struct Textures {
    pub assets: ba_scene_graph::AssetIndex,
    links: Vec<(usize, &'static str, ba_scene_graph::H, &'static str)>,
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
        .collect::<ba_blend::Result<_>>()
        .context("reading meshes")?;
    let cameras: HashMap<u64, BlendCamera> =
        blend.cameras().map(|camera| (camera.old, camera)).collect();
    let lights: HashMap<u64, BlendLight> = blend.lights().map(|light| (light.old, light)).collect();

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
        validate_geometry(
            &mesh.geometry,
            scene.materials.len(),
            &format!("mesh '{}'", mesh.name),
        )
        .with_context(|| format!("mesh {index}"))?;
    }
    Ok(scene)
}

// For node worlds, the viewport swatch is not the rendered background.
// The writer has a constant unit-strength background: fold strength into RGB.
fn world_radiance(blend: &Blend<'_>, world: &ba_blend::scene::World) -> Result<[f32; 3]> {
    let Some(tree) = blend.get(world.old).and_then(|w| w.follow("nodetree")) else {
        return Ok(world.color);
    };
    ensure!(tree.ty() == "bNodeTree", "invalid World node tree");
    let tree = ba_blend::material::NodeTree::from_value(tree);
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

fn import_geometry(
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
        for node in &tree.nodes {
            match node.idname.as_str() {
                "ShaderNodeOutputMaterial"
                | "ShaderNodeBsdfPrincipled"
                | "ShaderNodeTexNoise"
                | "ShaderNodeValToRGB"
                | "ShaderNodeBump" => {}
                "ShaderNodeTexImage" => continue,
                other => bail!(
                    "unsupported shader node '{other}'; only Principled, Image Texture, Noise, Color Ramp and Bump are representable"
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
                &["BSDF", "Fac", "Factor", "Color", "Normal"],
            );
            let to_ok = socket_matches(
                &link.to_socket_name,
                &link.to_socket_identifier,
                &[
                    "Surface",
                    "Fac",
                    "Factor",
                    "Height",
                    "Normal",
                    "Base Color",
                    "Emission Color",
                ],
            );
            let pair_ok = match (from.idname.as_str(), to.idname.as_str()) {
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
                    textures.links.push((index, inlet, hash, space));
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

fn mat4_from_transform(transform: &Transform) -> Result<Mat4> {
    ensure!(
        transform
            .location
            .iter()
            .chain(&transform.rotation)
            .chain(&transform.scale)
            .all(|value| value.is_finite()),
        "non-finite transform"
    );
    let rotation = Quat::from_euler(
        EulerRot::ZYX,
        transform.rotation[2],
        transform.rotation[1],
        transform.rotation[0],
    );
    Ok(Mat4::from_scale_rotation_translation(
        Vec3::from_array(transform.scale),
        rotation,
        Vec3::from_array(transform.location),
    ))
}

fn transform_from_blend_matrix(matrix: [[f32; 4]; 4]) -> Result<Transform> {
    transform_from_mat4(mat4_from_blend(matrix))
}

pub(crate) fn transform_from_mat4(matrix: Mat4) -> Result<Transform> {
    let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
    ensure!(
        scale.is_finite() && rotation.is_finite() && translation.is_finite(),
        "non-finite transform"
    );
    let (z, y, x) = rotation.to_euler(EulerRot::ZYX);
    let transform = Transform {
        location: translation.to_array(),
        rotation: [x, y, z],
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

fn validate_geometry(geometry: &Geometry, material_count: usize, what: &str) -> Result<()> {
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
    ensure!(
        geometry
            .positions
            .iter()
            .all(|position| position.iter().all(|value| value.is_finite())),
        "{what}: non-finite vertex position"
    );
    let corner_count = geometry.corner_verts.len();
    let face_count = if geometry.face_offsets.is_empty() {
        ensure!(
            corner_count == 0,
            "{what}: corners present without face offsets"
        );
        0
    } else {
        ensure!(
            geometry.face_offsets.iter().all(|&offset| offset >= 0),
            "{what}: negative face offset"
        );
        let last = geometry.face_offsets.len() - 1;
        ensure!(
            geometry.face_offsets[0] == 0 && geometry.face_offsets[last] as usize == corner_count,
            "{what}: invalid face offsets"
        );
        for pair in geometry.face_offsets.windows(2) {
            ensure!(
                pair[1] >= pair[0] && pair[1] - pair[0] >= 3,
                "{what}: face has fewer than three corners"
            );
        }
        last
    };
    ensure!(face_count <= i32::MAX as usize, "{what}: too many faces");
    for &vertex in &geometry.corner_verts {
        ensure!(
            vertex >= 0 && (vertex as usize) < vertex_count,
            "{what}: corner vertex index out of range"
        );
    }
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
            geometry
                .uvs
                .iter()
                .all(|uv| uv.iter().all(|value| value.is_finite())),
            "{what}: non-finite UV coordinate"
        );
    }
    if !geometry.material_indices.is_empty() {
        ensure!(
            geometry.material_indices.len() == face_count,
            "{what}: material index count does not match faces"
        );
        for &index in &geometry.material_indices {
            ensure!(
                index >= 0 && (index as usize) < material_count,
                "{what}: material slot index out of range"
            );
        }
    }
    Ok(())
}

fn export_geometry(geometry: &Geometry, material_ids: &[[u8; 16]], what: &str) -> Result<Mesh> {
    validate_geometry(geometry, material_ids.len(), what)?;
    let has_uvs = !geometry.uvs.is_empty();
    let face_count = geometry.face_offsets.len().saturating_sub(1);
    ensure!(
        face_count > 0 && !geometry.positions.is_empty(),
        "{what}: worker requires triangle geometry"
    );
    ensure!(
        geometry
            .positions
            .iter()
            .flatten()
            .chain(geometry.uvs.iter().flatten())
            .all(|v| v.abs() <= 1e10),
        "{what}: coordinate exceeds worker bounds"
    );
    let mut indices = Vec::with_capacity(geometry.corner_verts.len());
    let mut uvs = if has_uvs {
        Vec::with_capacity(geometry.corner_verts.len())
    } else {
        Vec::new()
    };
    let mut tri_material = Vec::with_capacity(geometry.corner_verts.len());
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
    ensure!(
        indices.len() <= i32::MAX as usize / 3,
        "{what}: triangle count exceeds BSG1 limit"
    );
    let tri_flags = vec![0u8; indices.len()];
    Ok(Mesh {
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
    })
}

fn material_graph(shader: &Shader) -> Result<MaterialGraph> {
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

fn background_graph(color: [f32; 3]) -> MaterialGraph {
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

fn affine_from_transform(transform: &Transform, what: &str) -> Result<[f32; 12]> {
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

fn string_hash(scene: &mut ba_scene_graph::Scene, text: &str, what: &str) -> Result<[u8; 32]> {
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
pub fn export_with_textures(
    scene: &Scene,
    textures: &Textures,
    width: u32,
    height: u32,
    samples: u32,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut graph = build_graph(scene, width, height, samples)?;
    graph.assets.clone_from(&textures.assets);
    for &(index, inlet, hash, space) in &textures.links {
        let mat = graph
            .materials
            .get_mut(&id(5, index))
            .context("missing textured material")?;
        let src = mat.nodes.len() as u32 + 1;
        mat.nodes.insert(
            src,
            GraphNode {
                ty: "image_texture",
                params: BTreeMap::from([
                    ("filename", Value::Asset(hash)),
                    ("colorspace", Value::Enum(space.into())),
                    ("alpha_type", Value::Enum("auto".into())),
                ]),
            },
        );
        mat.nodes.get_mut(&1).unwrap().params.remove(inlet);
        mat.links.push(GraphLink {
            src,
            out: "color",
            dst: 1,
            inlet,
        });
    }
    let snapshot = graph.build().context("invalid BSG1 scene")?;
    encode_snapshot(&snapshot)
}

fn build_graph(
    scene: &Scene,
    width: u32,
    height: u32,
    samples: u32,
) -> Result<ba_scene_graph::Scene> {
    ensure!(
        width > 0 && height > 0,
        "render dimensions must be positive"
    );
    ensure!(
        width
            .checked_mul(height)
            .is_some_and(|pixels| pixels <= 16 << 20 && width <= 16384 && height <= 16384),
        "render dimensions are too large"
    );
    ensure!(samples > 0, "sample count must be positive");
    ensure!(samples <= 65536, "sample count exceeds BSG1 limit");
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

    let mut graph = ba_scene_graph::Scene {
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

    ensure!(
        scene.meshes.len() <= 4096 && scene.materials.len() <= 1024,
        "worker scene exceeds geometry or material limit"
    );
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

    let mut mesh_budget = 32_000_000usize;
    for (index, object) in scene.meshes.iter().enumerate() {
        let what = format!("mesh '{}'", object.name);
        let input = &object.geometry;
        let faces = input.face_offsets.len().saturating_sub(1);
        let triangles = input.corner_verts.len().saturating_sub(faces * 2);
        mesh_budget = mesh_budget
            .checked_sub(input.positions.len())
            .and_then(|n| n.checked_sub(triangles))
            .context("worker geometry budget exceeded")?;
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

fn encode_snapshot(snapshot: &Snapshot) -> Result<(Vec<u8>, Vec<u8>)> {
    let descriptor = snapshot.descriptor();
    let mut arena = Vec::new();
    for slab in snapshot.slabs() {
        let bytes = slab.bytes();
        let needed = bytes
            .len()
            .checked_add(ALIGNMENT)
            .context("BSG1 arena size overflow")?;
        ensure!(
            arena.len() + bytes.len() <= 1 << 30,
            "arena exceeds standalone worker limit"
        );
        arena.try_reserve(needed).context("allocating BSG1 arena")?;
        arena.extend_from_slice(bytes);
        let padding = if bytes.is_empty() {
            ALIGNMENT
        } else {
            (ALIGNMENT - bytes.len() % ALIGNMENT) % ALIGNMENT
        };
        arena.resize(arena.len() + padding, 0);
    }
    ensure!(
        arena.len() <= 1 << 30,
        "arena exceeds standalone worker limit"
    );
    let payloads = arena_payloads(&descriptor, &arena)?;
    Validated::new(&descriptor, payloads)
        .map_err(|error| anyhow!("invalid BSG1 output: {error}"))?;
    Ok((descriptor, arena))
}

fn arena_payloads<'a>(descriptor: &[u8], arena: &'a [u8]) -> Result<Vec<&'a [u8]>> {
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
    use ba_blend::Compression;

    /// Write the same geometry for the independent CLI oracle and the
    /// standalone renderer. Emission is a BSG1 graph parameter; the oracle
    /// assigns it through RNA in tests/aov_reference.js.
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
        export_with_textures(scene, &Textures::default(), width, height, samples)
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
            ba_blend::Endian::Little => value.to_le_bytes(),
            ba_blend::Endian::Big => value.to_be_bytes(),
        };
        data[offset..offset + 2].copy_from_slice(&bytes_value);
        assert!(import(blend.as_bytes()).is_err());
    }
}
