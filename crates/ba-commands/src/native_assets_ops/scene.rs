//! The document's objects as a [`Model`], and a [`Model`] as new objects.
use super::model::{
    Camera, Light, LightKind, Material, Mesh, Model, Motion, Projection, Skin, Target, Texture,
    matrix,
};
use ba_core::dom::{
    Handle, Kind, NativeEngine, Result as DomResult, ShimError, StorageField, eval::EvaluatedMesh,
    mesh::MeshGeometry,
};
use ba_protocol::{CommandError, ErrorCode};
use glam::{EulerRot, Mat4, Vec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};

/// `Entity::AUTHORED_HIDDEN`: a real object whose render rays are all off.
const AUTHORED_HIDDEN: u32 = 1;
/// `NODE_LINK_MUTED`: a link that carries nothing.
const LINK_MUTED: i64 = 1 << 4;
pub struct Selection {
    pub objects: Vec<String>,
    pub selected_only: bool,
    pub apply_modifiers: bool,
}

/// A BSG1 string resource: a count of one, a length, then UTF-8.
pub(super) fn resource_name(bytes: Option<&[u8]>) -> Option<String> {
    let bytes = bytes?;
    let len = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
    String::from_utf8(bytes.get(8..8usize.checked_add(len)?)?.to_vec()).ok()
}

/// The objects of the evaluated scene. A data-block no scene uses is not one.
pub(super) fn object_names(engine: &NativeEngine) -> Vec<String> {
    let snapshot = engine.snapshot();
    ba_core::scene::entities(&snapshot)
        .filter(|entity| entity.name != ba_scene_graph::NULL)
        .filter_map(|entity| resource_name(snapshot.bytes(entity.name)))
        .collect()
}

/// The object names a selection keeps; `None` keeps the whole scene. A name the
/// scene has not got is refused before anything is written.
pub fn wanted(
    engine: &NativeEngine,
    selection: &Selection,
) -> Result<Option<HashSet<String>>, CommandError> {
    if !selection.objects.is_empty() {
        let available = object_names(engine);
        let missing: Vec<&String> = selection
            .objects
            .iter()
            .filter(|name| !available.contains(name))
            .collect();
        if !missing.is_empty() {
            let list = missing.iter().map(|s| s.as_str()).collect::<Vec<_>>();
            return Err(CommandError::new(
                ErrorCode::NotFound,
                format!("Objects not found: {}", list.join(", ")),
            )
            .with_hint("Use scene.inspect to list exact object names, or omit 'objects' to export the whole scene.")
            .with_details(json!({"missing": missing, "available_count": available.len()})));
        }
        return Ok(Some(selection.objects.iter().cloned().collect()));
    }
    if selection.selected_only {
        let mut names = HashSet::new();
        for handle in engine.selected_objects()? {
            names.insert(engine.value(handle)?.id_name().to_owned());
        }
        return Ok(Some(names));
    }
    Ok(None)
}

pub(super) fn socket_value(engine: &NativeEngine, node: Handle, name: &str) -> Option<Value> {
    let socket = engine.find_socket(node, name).ok()?;
    engine.get_json(socket, "default_value").ok()
}

pub(super) fn floats<const N: usize>(value: Option<Value>) -> Option<[f32; N]> {
    let list = value?;
    let list = list.as_array()?;
    let mut out = [0.0; N];
    for (slot, item) in out.iter_mut().zip(list) {
        *slot = item.as_f64()? as f32;
    }
    (list.len() >= N).then_some(out)
}

fn image_bytes(engine: &NativeEngine, image: Handle) -> Option<Vec<u8>> {
    if let Ok(Some(bytes)) = engine.image_packed_bytes(image) {
        return Some(bytes);
    }
    engine
        .image_pixels(image)
        .ok()
        .and_then(|pixels| pixels.encoded("PNG").ok())
}

/// The node feeding an input, with the identifier of the output it leaves by.
pub(super) fn source_of(
    engine: &NativeEngine,
    tree: Handle,
    node: Handle,
    input: &str,
) -> Option<(Handle, String)> {
    let socket = engine.find_socket(node, input).ok()?;
    let (from, output) = engine.links(tree).ok()?.into_iter().find_map(|link| {
        let link = engine.value(link).ok()?;
        (link.ptr("tosock") == socket.old() && link.int("flag") & LINK_MUTED == 0)
            .then(|| (link.ptr("fromnode"), link.ptr("fromsock")))
    })?;
    let source = engine
        .nodes(tree)
        .ok()?
        .into_iter()
        .find(|n| n.old() == from)?;
    let output = engine
        .outputs(source)
        .ok()?
        .into_iter()
        .find(|s| s.old() == output)?;
    let identifier = engine.value(output).ok()?.string("identifier").to_owned();
    Some((source, identifier))
}

pub(super) fn kind_of(engine: &NativeEngine, node: Handle) -> String {
    engine
        .value(node)
        .map(|v| v.string("idname").to_owned())
        .unwrap_or_default()
}

/// The image a Principled input is fed by, when that is an Image Texture node.
fn linked_image(engine: &NativeEngine, tree: Handle, node: Handle, input: &str) -> Option<Handle> {
    let (source, output) = source_of(engine, tree, node, input)?;
    if kind_of(engine, source) != "ShaderNodeTexImage" || output != "Color" {
        return None;
    }
    engine.ptr(source, "image").ok()?
}

/// The image whose `channel` a Principled input reads through a Separate Color node.
fn separated_image(
    engine: &NativeEngine,
    tree: Handle,
    node: Handle,
    input: &str,
    channel: &str,
) -> Option<Handle> {
    let (separate, output) = source_of(engine, tree, node, input)?;
    if kind_of(engine, separate) != "ShaderNodeSeparateColor" || output != channel {
        return None;
    }
    linked_image(engine, tree, separate, "Color")
}

/// The image and strength of the Normal Map node feeding the Normal input.
fn normal_image(engine: &NativeEngine, tree: Handle, node: Handle) -> Option<(Handle, f32)> {
    let (map, _) = source_of(engine, tree, node, "Normal")?;
    if kind_of(engine, map) != "ShaderNodeNormalMap" {
        return None;
    }
    // NodeShaderNormalMap.space 0 is tangent space, the one glTF and FBX hold.
    let tangent = engine
        .value(map)
        .ok()?
        .follow("storage")
        .is_none_or(|storage| storage.int("space") == 0);
    let strength = socket_value(engine, map, "Strength")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0) as f32;
    tangent
        .then(|| linked_image(engine, tree, map, "Color"))
        .flatten()
        .map(|image| (image, strength))
}

/// The model's index of an image, added when it is new.
fn texture_of(engine: &NativeEngine, image: Handle, model: &mut Model) -> Option<usize> {
    let name = engine.value(image).ok()?.id_name().to_owned();
    if let Some(index) = model.textures.iter().position(|t| t.name == name) {
        return Some(index);
    }
    let bytes = image_bytes(engine, image)?;
    model.textures.push(Texture { name, bytes });
    Some(model.textures.len() - 1)
}

pub(super) fn read_material(
    engine: &NativeEngine,
    handle: Handle,
    model: &mut Model,
) -> DomResult<Material> {
    let value = engine.value(handle)?;
    let mut material = Material::named(value.id_name());
    material.base_color = [
        value.float("r"),
        value.float("g"),
        value.float("b"),
        value.float("a"),
    ];
    material.metallic = value.float("metallic");
    material.roughness = value.float("roughness");
    let Some(tree) = engine.node_tree(handle)? else {
        return Ok(material);
    };
    let Some(node) = engine.nodes(tree)?.into_iter().find(|&node| {
        engine
            .value(node)
            .is_ok_and(|v| v.string("idname") == "ShaderNodeBsdfPrincipled")
    }) else {
        return Ok(material);
    };
    if let Some(color) = floats::<4>(socket_value(engine, node, "Base Color")) {
        material.base_color = color;
    }
    if let Some(alpha) = socket_value(engine, node, "Alpha").and_then(|v| v.as_f64()) {
        material.base_color[3] = alpha as f32;
    }
    for (name, slot) in [
        ("Metallic", &mut material.metallic),
        ("Roughness", &mut material.roughness),
    ] {
        if let Some(v) = socket_value(engine, node, name).and_then(|v| v.as_f64()) {
            *slot = v as f32;
        }
    }
    let strength = socket_value(engine, node, "Emission Strength")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    if let Some(color) = floats::<3>(socket_value(engine, node, "Emission Color")) {
        material.emissive = color.map(|c| c * strength);
    }
    if let Some(image) = linked_image(engine, tree, node, "Base Color") {
        material.texture = texture_of(engine, image, model);
    }
    // One image holds both: roughness in green, metallic in blue.
    let roughness = separated_image(engine, tree, node, "Roughness", "Green");
    if roughness.is_some() && roughness == separated_image(engine, tree, node, "Metallic", "Blue") {
        material.metallic_roughness_texture =
            roughness.and_then(|image| texture_of(engine, image, model));
    }
    if let Some((image, strength)) = normal_image(engine, tree, node) {
        material.normal_texture = texture_of(engine, image, model);
        material.normal_scale = strength;
    }
    if let Some(image) = linked_image(engine, tree, node, "Emission Color") {
        material.emissive_texture = texture_of(engine, image, model);
        material.emissive = [strength; 3];
    }
    Ok(material)
}

fn normal_of(n: &[f32; 3]) -> Vec3 {
    Vec3::from_array(*n)
}

/// Corner normals for polygons from the evaluated triangles, which follow the
/// faces in order with a fan each.
fn evaluated_normals(mesh: &Mesh, em: &EvaluatedMesh) -> Option<Vec<[f32; 3]>> {
    if em.normals.is_empty() {
        return None;
    }
    if !em.corner_normals {
        return (em.normals.len() == mesh.positions.len()).then(|| {
            mesh.corners
                .iter()
                .map(|&v| em.normals[v as usize])
                .collect()
        });
    }
    fan_corners(mesh, em, &em.normals)
}

/// A value per polygon corner from one per evaluated triangle corner. The
/// triangles follow the faces in order with a fan each.
fn fan_corners<T: Copy>(mesh: &Mesh, em: &EvaluatedMesh, values: &[T]) -> Option<Vec<T>> {
    if values.len() != em.triangles.len() * 3 || em.triangles.len() != mesh.triangle_count() {
        return None;
    }
    let mut out: Vec<Option<T>> = vec![None; mesh.corners.len()];
    let mut triangle = 0;
    for face in mesh.faces() {
        for _ in 0..face.len().saturating_sub(2) {
            for (k, vertex) in em.triangles[triangle].iter().enumerate() {
                let corner = face
                    .clone()
                    .find(|&corner| mesh.corners[corner] == *vertex)?;
                out[corner] = Some(values[triangle * 3 + k]);
            }
            triangle += 1;
        }
    }
    out.into_iter().collect()
}

/// Face normals for sharp faces, the average of the faces around a vertex otherwise.
fn shaded_normals(mesh: &Mesh, sharp_face: &[bool]) -> Vec<[f32; 3]> {
    let faces: Vec<Vec3> = mesh.faces().map(|face| mesh.face_normal(face)).collect();
    let mut vertex = vec![Vec3::ZERO; mesh.positions.len()];
    for (index, face) in mesh.faces().enumerate() {
        for corner in face {
            vertex[mesh.corners[corner] as usize] += faces[index];
        }
    }
    let mut out = Vec::with_capacity(mesh.corners.len());
    for (index, face) in mesh.faces().enumerate() {
        let flat = sharp_face.get(index).copied().unwrap_or(false);
        for corner in face {
            let n = if flat {
                faces[index]
            } else {
                vertex[mesh.corners[corner] as usize].normalize_or_zero()
            };
            out.push(n.to_array());
        }
    }
    out
}

/// Whether the evaluated triangles are the polygons' own fans: face after
/// face, each triangle on its face's vertices in the face's winding.
fn fans(mesh: &Mesh, em: &EvaluatedMesh) -> bool {
    if em.triangles.len() != mesh.triangle_count() {
        return false;
    }
    let mut triangle = 0;
    for (index, face) in mesh.faces().enumerate() {
        let ring = &mesh.corners[face.clone()];
        for _ in 0..face.len() - 2 {
            let at = em.triangles[triangle].map(|v| ring.iter().position(|&r| r == v));
            let [Some(a), Some(b), Some(c)] = at else {
                return false;
            };
            if !((a < b && b < c) || (b < c && c < a) || (c < a && a < b)) {
                return false;
            }
            // Evaluation may also have moved a face to another material.
            if em
                .tri_material
                .get(triangle)
                .is_some_and(|&slot| slot != mesh.slot_of(index))
            {
                return false;
            }
            triangle += 1;
        }
    }
    true
}

/// The authored polygons: the base mesh, or with `apply_modifiers` only when
/// they are exactly what the object evaluates to.
fn polygons(
    engine: &NativeEngine,
    object: Handle,
    em: &EvaluatedMesh,
    apply_modifiers: bool,
) -> Option<Mesh> {
    let geometry = engine.mesh_geometry(object).ok()?;
    if geometry.face_offsets.len() < 2 {
        return None;
    }
    // A modifier may change faces without moving a vertex: with any on the
    // object, applied geometry is the evaluated triangles.
    let modified = engine.modifiers(object).is_ok_and(|m| !m.is_empty());
    let same_points = geometry.positions == em.positions;
    if apply_modifiers && (modified || !same_points) {
        return None;
    }
    let mut mesh = Mesh::named(em.name.as_str());
    mesh.positions = geometry.positions;
    mesh.face_offsets = geometry.face_offsets.iter().map(|&o| o as u32).collect();
    mesh.corners = geometry.corner_verts.iter().map(|&v| v as u32).collect();
    if geometry.uvs.len() == mesh.corners.len() {
        mesh.uvs = geometry.uvs;
    }
    // The base mesh of a file is indexed before it is trusted.
    let corners = mesh.corners.len();
    let whole = mesh.face_offsets.first() == Some(&0)
        && mesh
            .face_offsets
            .last()
            .is_some_and(|&end| end as usize == corners)
        && mesh
            .face_offsets
            .windows(2)
            .all(|pair| pair[1] >= pair[0].saturating_add(3))
        && mesh
            .corners
            .iter()
            .all(|&v| (v as usize) < mesh.positions.len())
        && matches!(geometry.material_indices.len(), 0)
            | (geometry.material_indices.len() == mesh.face_count());
    if !whole {
        return None;
    }
    if geometry.material_indices.iter().any(|&slot| slot != 0) {
        mesh.face_slots = geometry
            .material_indices
            .iter()
            .map(|&slot| slot.max(0) as u32)
            .collect();
    }
    // What a modifier did to normals or UVs is not the base mesh's.
    let evaluated = !modified && same_points && fans(&mesh, em);
    if apply_modifiers && !evaluated {
        return None;
    }
    // UVs the evaluation made, where the base mesh has none.
    if evaluated
        && mesh.uvs.is_empty()
        && em.uvs.len() == em.triangles.len() * 3
        && let Some(uvs) = fan_corners(&mesh, em, &em.uvs)
    {
        mesh.uvs = uvs;
    }
    mesh.normals = evaluated
        .then(|| evaluated_normals(&mesh, em))
        .flatten()
        .unwrap_or_else(|| shaded_normals(&mesh, &geometry.sharp_face));
    Some(mesh)
}

fn triangles(em: &EvaluatedMesh) -> Mesh {
    let mut mesh = Mesh::named(em.name.as_str());
    mesh.positions = em.positions.clone();
    for triangle in &em.triangles {
        mesh.push_face(triangle);
    }
    let corners = mesh.corners.len();
    if em.normals.len() == corners && em.corner_normals {
        mesh.normals = em.normals.clone();
    } else if em.normals.len() == mesh.positions.len() {
        mesh.normals = mesh
            .corners
            .iter()
            .map(|&v| em.normals[v as usize])
            .collect();
    }
    if em.uvs.len() == corners {
        mesh.uvs = em.uvs.clone();
    } else if !em.uvs.is_empty() && em.uvs.len() == mesh.positions.len() {
        mesh.uvs = mesh.corners.iter().map(|&v| em.uvs[v as usize]).collect();
    }
    if em.tri_material.iter().any(|&slot| slot != 0) {
        mesh.face_slots = em.tri_material.clone();
    }
    mesh
}

/// Every mesh the selection draws at the current frame, in object space with
/// its world transform, and the names of the objects it came from.
pub fn collect(
    engine: &NativeEngine,
    selection: &Selection,
) -> Result<(Model, Vec<String>), CommandError> {
    let wanted = wanted(engine, selection)?;
    let mut model = Model::default();
    let mut names = Vec::new();
    let mut materials: HashMap<u64, usize> = HashMap::new();
    for em in engine.evaluated_meshes()? {
        let exportable = em.visibility != 0 || em.flags & AUTHORED_HIDDEN != 0;
        if !exportable || wanted.as_ref().is_some_and(|w| !w.contains(&em.name)) {
            continue;
        }
        let object = engine.find(Kind::Object, &em.name).ok();
        let authored =
            object.and_then(|object| polygons(engine, object, &em, selection.apply_modifiers));
        // Unapplied, a mesh object is its base mesh: exported even when its
        // modifiers leave nothing, and absent when the base has no faces.
        let base = !selection.apply_modifiers
            && object.is_some_and(|object| engine.mesh_geometry(object).is_ok());
        let mut mesh = match authored {
            Some(mesh) => mesh,
            None if base || em.triangles.is_empty() => continue,
            None => triangles(&em),
        };
        mesh.transform = em.transform;
        let slots = match object {
            Some(object) => engine.material_slots(object)?,
            None => Vec::new(),
        };
        for slot in slots {
            let index = match slot {
                None => None,
                Some(handle) => Some(match materials.get(&handle.old()) {
                    Some(&index) => index,
                    None => {
                        let material = read_material(engine, handle, &mut model)?;
                        model.materials.push(material);
                        materials.insert(handle.old(), model.materials.len() - 1);
                        model.materials.len() - 1
                    }
                }),
            };
            mesh.slots.push(index);
        }
        names.push(em.name.clone());
        model.meshes.push(mesh);
    }
    Ok((model, names))
}

/// The selection's cameras and lights, where the evaluated frame puts them.
pub fn collect_optics(
    engine: &NativeEngine,
    selection: &Selection,
    model: &mut Model,
    names: &mut Vec<String>,
) -> Result<(), CommandError> {
    let wanted = wanted(engine, selection)?;
    let world = super::animation::transforms(engine)?;
    let scene = engine.active_scene()?;
    let number = |handle: Handle, key: &str, fallback: f64| {
        let stored = engine.get_json(handle, key).ok();
        stored.and_then(|v| v.as_f64()).unwrap_or(fallback)
    };
    let word = |handle: Handle, key: &str| {
        let stored = engine.get_json(handle, key).ok();
        stored
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_default()
    };
    // The frame's width over its height, in square pixels.
    let aspect = (number(scene, "render.resolution_x", 1920.)
        * number(scene, "render.pixel_aspect_x", 1.))
        / (number(scene, "render.resolution_y", 1080.)
            * number(scene, "render.pixel_aspect_y", 1.));
    let aspect = if aspect.is_finite() && aspect > 0. {
        aspect
    } else {
        1.
    };
    for object in engine.items(Kind::Object) {
        let name = engine.value(object)?.id_name().to_owned();
        if wanted.as_ref().is_some_and(|w| !w.contains(&name)) {
            continue;
        }
        let (Some(&transform), Ok(Some(data))) = (world.get(&name), engine.ptr(object, "data"))
        else {
            continue;
        };
        match engine.value(data)?.ty() {
            "Camera" => {
                let wide = match word(data, "sensor_fit").as_str() {
                    "VERTICAL" => false,
                    "HORIZONTAL" => true,
                    _ => aspect >= 1.,
                };
                let projection = if word(data, "type") == "ORTHO" {
                    let half = number(data, "ortho_scale", 6.) / 2.;
                    let (xmag, ymag) = if wide {
                        (half, half / aspect)
                    } else {
                        (half * aspect, half)
                    };
                    Projection::Orthographic {
                        xmag: xmag as f32,
                        ymag: ymag as f32,
                    }
                } else {
                    let lens = number(data, "lens", 50.);
                    // A fit other than vertical measures the sensor's width
                    // against the fitted side of the frame.
                    let tangent = if word(data, "sensor_fit") == "VERTICAL" {
                        number(data, "sensor_height", 24.) / (2. * lens)
                    } else {
                        let across = number(data, "sensor_width", 36.) / (2. * lens);
                        if wide { across / aspect } else { across }
                    };
                    Projection::Perspective {
                        yfov: (2. * tangent.atan()) as f32,
                    }
                };
                model.cameras.push(Camera {
                    name: name.clone(),
                    transform,
                    projection,
                    near: number(data, "clip_start", 0.1) as f32,
                    far: Some(number(data, "clip_end", 100.) as f32),
                });
            }
            "Lamp" | "Light" => {
                let kind = match word(data, "type").as_str() {
                    "SUN" => LightKind::Sun,
                    "SPOT" => {
                        let outer = number(data, "spot_size", std::f64::consts::FRAC_PI_4) / 2.;
                        LightKind::Spot {
                            inner: (outer * (1. - number(data, "spot_blend", 0.15))) as f32,
                            outer: outer as f32,
                        }
                    }
                    "AREA" => LightKind::Area,
                    _ => LightKind::Point,
                };
                let sphere = if kind == LightKind::Sun {
                    1.
                } else {
                    4. * std::f64::consts::PI
                };
                let color: Option<[f32; 3]> = engine
                    .get_json(data, "color")
                    .ok()
                    .and_then(|v| serde_json::from_value(v).ok());
                model.lights.push(Light {
                    name: name.clone(),
                    transform,
                    kind,
                    color: color.unwrap_or([1.; 3]),
                    intensity: (number(data, "energy", 10.) * 683. / sphere) as f32,
                    range: None,
                });
            }
            _ => continue,
        }
        names.push(name);
    }
    Ok(())
}

/// The motion of the model's objects over a frame range, as one animation.
/// `mesh_names` names the object of each mesh. Returns whether anything moves.
pub fn collect_motions(
    engine: &mut NativeEngine,
    model: &mut Model,
    mesh_names: &[String],
    span: (i64, i64),
) -> Result<bool, CommandError> {
    let samples = super::animation::sample(engine, span)?;
    let first_frame = i32::try_from(span.0).map_err(|_| {
        CommandError::new(
            ErrorCode::ValidationError,
            "frame_start is outside the frame range",
        )
    })?;
    let targets = (mesh_names
        .iter()
        .enumerate()
        .map(|(i, name)| (Target::Mesh(i), name)))
    .chain(
        model
            .cameras
            .iter()
            .enumerate()
            .map(|(i, c)| (Target::Camera(i), &c.name)),
    )
    .chain(
        model
            .lights
            .iter()
            .enumerate()
            .map(|(i, l)| (Target::Light(i), &l.name)),
    );
    let mut motions = Vec::new();
    for (target, name) in targets {
        let Some(transforms) = samples
            .iter()
            .map(|sample| sample.get(name).copied())
            .collect::<Option<Vec<[f32; 12]>>>()
        else {
            continue;
        };
        let still = transforms.windows(2).all(|pair| {
            pair[0]
                .iter()
                .zip(pair[1])
                .all(|(a, b)| (a - b).abs() <= 1e-6 * a.abs().max(1.))
        });
        if !still {
            motions.push(Motion {
                animation: 0,
                target,
                first_frame,
                transforms,
            });
        }
    }
    let moving = !motions.is_empty();
    if moving {
        model.animations = vec!["Animation".to_owned()];
        model.motions = motions;
    }
    Ok(moving)
}
pub struct BuildOptions {
    pub merge_vertices: bool,
    /// Keep one slot per distinct material.
    pub merge_material_slots: bool,
}

#[derive(Default)]
pub struct Built {
    pub objects: Vec<String>,
    pub datablocks: BTreeMap<String, Vec<String>>,
    pub warnings: Vec<String>,
}

/// Location, XYZ Euler rotation and scale, when they reproduce the matrix.
fn decompose(m: Mat4) -> Option<([f32; 3], [f32; 3], [f32; 3])> {
    // In doubles: a scale of 1e20 has a determinant no float holds.
    let m = m.as_dmat4();
    if !m.is_finite() || m.determinant() <= 0. {
        return None;
    }
    // Rotation and scale reproduce the matrix only when its axes are perpendicular.
    let axes = [m.x_axis, m.y_axis, m.z_axis].map(|axis| axis.truncate());
    if axes.iter().any(|axis| axis.length() < 1e-12) {
        return None;
    }
    for (a, b) in [(0, 1), (1, 2), (0, 2)] {
        if axes[a].dot(axes[b]).abs() > 1e-5 * axes[a].length() * axes[b].length() {
            return None;
        }
    }
    let (scale, rotation, translation) = m.to_scale_rotation_translation();
    let (z, y, x) = rotation.normalize().to_euler(EulerRot::ZYX);
    let (location, rotation, scale) = (
        translation.as_vec3().to_array(),
        [x as f32, y as f32, z as f32],
        scale.as_vec3().to_array(),
    );
    // What a float cannot hold, or holds as nothing, is baked instead.
    let usable = location.iter().chain(&rotation).all(|v| v.is_finite())
        && scale.iter().all(|v| v.is_finite() && *v > 0.);
    usable.then_some((location, rotation, scale))
}

/// One vertex per distinct position; corners keep their own normals and UVs.
fn weld(mesh: &mut Mesh) {
    let mut seen: HashMap<[u32; 3], u32> = HashMap::new();
    let mut positions = Vec::new();
    let remap: Vec<u32> = mesh
        .positions
        .iter()
        .map(|p| {
            let key = p.map(|v| if v == 0. { 0 } else { v.to_bits() });
            *seen.entry(key).or_insert_with(|| {
                positions.push(*p);
                positions.len() as u32 - 1
            })
        })
        .collect();
    // Welded vertices are held as the first of them was.
    if !mesh.weights.is_empty() {
        let mut weights = vec![None; positions.len()];
        for (old, held) in std::mem::take(&mut mesh.weights).into_iter().enumerate() {
            weights[remap[old] as usize].get_or_insert(held);
        }
        mesh.weights = weights.into_iter().map(Option::unwrap_or_default).collect();
    }
    mesh.positions = positions;
    for corner in &mut mesh.corners {
        *corner = remap[*corner as usize];
    }
}

/// An armature object with the skin's joints as bones; the bones' names by
/// joint index.
fn create_armature(engine: &mut NativeEngine, skin: &Skin) -> DomResult<(Handle, Vec<String>)> {
    let name = id_name(engine, &skin.name, "Armature");
    let armature = engine.create(Kind::Armature, &name)?;
    let object = engine.create_object(&name, Some(armature))?;
    let mut bones: Vec<Option<Handle>> = vec![None; skin.joints.len()];
    // A bone needs its parent first; a cycle leaves joints that never come up.
    let mut pending: Vec<usize> = (0..skin.joints.len()).collect();
    while !pending.is_empty() {
        let before = pending.len();
        let mut waiting = Vec::new();
        for index in pending {
            let joint = &skin.joints[index];
            let parent = match joint.parent {
                Some(parent) => match bones.get(parent).copied().flatten() {
                    Some(parent) => Some(parent),
                    None => {
                        waiting.push(index);
                        continue;
                    }
                },
                None => None,
            };
            let label = if joint.name.is_empty() {
                "Bone"
            } else {
                &joint.name
            };
            bones[index] =
                Some(engine.create_bone(armature, label, joint.head, joint.tail, parent)?);
        }
        if waiting.len() == before {
            return Err(ShimError::value(format!(
                "skin '{}' has joints that parent each other",
                skin.name
            )));
        }
        pending = waiting;
    }
    let mut names = Vec::with_capacity(bones.len());
    for bone in bones.into_iter().flatten() {
        names.push(engine.value(bone)?.string("name").to_owned());
    }
    Ok((object, names))
}

/// Give the mesh object a vertex group per joint that holds a vertex, and an
/// Armature modifier bound to the armature object.
fn bind_skin(
    engine: &mut NativeEngine,
    object: Handle,
    weights: &[Vec<(u32, f32)>],
    armature: Handle,
    bones: &[String],
) -> DomResult<()> {
    let mut groups: BTreeMap<u32, (Vec<i32>, Vec<f32>)> = BTreeMap::new();
    for (vertex, held) in weights.iter().enumerate() {
        for &(joint, weight) in held {
            let (indices, values) = groups.entry(joint).or_default();
            indices.push(vertex as i32);
            values.push(weight.clamp(0., 1.));
        }
    }
    for (joint, (indices, values)) in groups {
        let bone = bones
            .get(joint as usize)
            .ok_or_else(|| ShimError::value("a vertex names a joint its skin has not got"))?;
        engine.vertex_group_assign(object, bone, &indices, &values, 0)?;
    }
    let modifier = engine.create_modifier(object, "ARMATURE", "Armature")?;
    engine.set_ptr(modifier, "object", Some(armature))
}

/// Shading flags from corner normals: a face whose corners all carry its own
/// normal is flat, and an edge whose two faces disagree at a vertex is sharp.
fn shading(mesh: &Mesh) -> (Vec<bool>, Vec<bool>) {
    if mesh.normals.is_empty() {
        return (vec![true; mesh.face_count()], Vec::new());
    }
    let near = |a: Vec3, b: Vec3| a.dot(b) > 1.0 - 1e-4;
    let mut sharp_face = Vec::with_capacity(mesh.face_count());
    let mut edges: HashMap<(u32, u32), usize> = HashMap::new();
    let mut ends: Vec<[Option<(Vec3, Vec3)>; 2]> = Vec::new();
    let mut sharp_edge = Vec::new();
    for face in mesh.faces() {
        let own = mesh.face_normal(face.clone());
        sharp_face.push(
            face.clone()
                .all(|corner| near(normal_of(&mesh.normals[corner]), own)),
        );
        for corner in face.clone() {
            let next = if corner + 1 == face.end {
                face.start
            } else {
                corner + 1
            };
            let (a, b) = (mesh.corners[corner], mesh.corners[next]);
            let (na, nb) = (
                normal_of(&mesh.normals[corner]),
                normal_of(&mesh.normals[next]),
            );
            // Normals at the edge's ends, ordered by vertex.
            let pair = if a < b { (na, nb) } else { (nb, na) };
            let index = *edges.entry((a.min(b), a.max(b))).or_insert_with(|| {
                ends.push([None, None]);
                sharp_edge.push(false);
                ends.len() - 1
            });
            match &mut ends[index] {
                [first @ None, _] => *first = Some(pair),
                [Some(first), second] => {
                    if !near(first.0, pair.0) || !near(first.1, pair.1) {
                        sharp_edge[index] = true;
                    }
                    *second = Some(pair);
                }
            }
        }
    }
    if !sharp_edge.contains(&true) {
        sharp_edge.clear();
    }
    (sharp_face, sharp_edge)
}

/// A name an ID of this document can carry: no NUL, never empty, and no
/// longer than the file's own `ID.name` holds after its two-letter code.
fn id_name(engine: &NativeEngine, name: &str, fallback: &str) -> String {
    let dna = engine.document().dna();
    let limit = dna
        .find("ID")
        .and_then(|id| dna.field(id, "name"))
        .map_or(63, |field| field.size.saturating_sub(3));
    let mut out: String = name.chars().filter(|c| *c != '\0').collect();
    while out.len() > limit {
        out.pop();
    }
    if out.is_empty() {
        out.push_str(fallback);
    }
    out
}

/// An Image Texture node reading `image`: the node, its Color and its Alpha output.
fn image_node(
    engine: &mut NativeEngine,
    tree: Handle,
    image: Handle,
    location: [f32; 2],
) -> DomResult<[Handle; 3]> {
    let node = engine.create_node_at(tree, "ShaderNodeTexImage", "Image Texture", location)?;
    engine.create_input_socket(node, "NodeSocketVector", "Vector", "Vector")?;
    let color = engine.create_output_socket(node, "NodeSocketColor", "Color", "Color")?;
    let alpha = engine.create_output_socket(node, "NodeSocketFloat", "Alpha", "Alpha")?;
    let identity = Mat4::IDENTITY.to_cols_array();
    engine.create_node_storage(
        node,
        "NodeTexImage",
        &[
            StorageField::Floats("base.tex_mapping.size", &[1.; 3]),
            StorageField::Floats("base.tex_mapping.max", &[1.; 3]),
            StorageField::Int("base.tex_mapping.projx", 1),
            StorageField::Int("base.tex_mapping.projy", 2),
            StorageField::Int("base.tex_mapping.projz", 3),
            StorageField::Floats("base.tex_mapping.mat", &identity),
            StorageField::Int("iuser.frames", 1),
            StorageField::Int("iuser.sfra", 1),
        ],
    )?;
    engine.set_ptr(node, "image", Some(image))?;
    Ok([node, color, alpha])
}

/// Wire the material's images into its Principled BSDF the way Blender's glTF
/// importer lays them out: base colour, metallic-roughness through Separate
/// Color, the normal map through Normal Map, and emission.
fn wire_textures(
    engine: &mut NativeEngine,
    tree: Handle,
    principled: Handle,
    material: &Material,
    images: &[Handle],
    warnings: &mut Vec<String>,
) -> DomResult<()> {
    let image = |index: Option<usize>| index.and_then(|index| images.get(index).copied());
    let data = |engine: &mut NativeEngine, image: Handle| {
        engine.set_json(image, "colorspace_settings.name", json!("Non-Color"))
    };
    let link = |engine: &mut NativeEngine, from: [Handle; 2], to: Handle, input: &str| {
        let socket = engine.find_socket(to, input)?;
        engine
            .create_link(tree, from[0], from[1], to, socket)
            .map(drop)
    };
    let scaled = |what: &str, warnings: &mut Vec<String>| {
        warnings.push(format!(
            "material '{}': the {what} factor is not multiplied into its texture",
            material.name
        ));
    };
    if let Some(base) = image(material.texture) {
        let [node, color, alpha] = image_node(engine, tree, base, [-300., 300.])?;
        link(engine, [node, color], principled, "Base Color")?;
        if material.alpha_texture {
            link(engine, [node, alpha], principled, "Alpha")?;
        }
        if material.base_color != [1.; 4] {
            scaled("base colour", warnings);
        }
    }
    if let Some(packed) = image(material.metallic_roughness_texture) {
        data(engine, packed)?;
        let [node, color, _] = image_node(engine, tree, packed, [-600., 0.])?;
        let separate = engine.create_node_at(
            tree,
            "ShaderNodeSeparateColor",
            "Separate Color",
            [-300., 0.],
        )?;
        let input = engine.create_input_socket(separate, "NodeSocketColor", "Color", "Color")?;
        let mut channels = Vec::new();
        for name in ["Red", "Green", "Blue"] {
            channels.push(engine.create_output_socket(separate, "NodeSocketFloat", name, name)?);
        }
        engine.create_node_storage(separate, "NodeCombSepColor", &[])?;
        engine.create_link(tree, node, color, separate, input)?;
        link(engine, [separate, channels[1]], principled, "Roughness")?;
        link(engine, [separate, channels[2]], principled, "Metallic")?;
        if material.metallic != 1. || material.roughness != 1. {
            scaled("metallic or roughness", warnings);
        }
    }
    if let Some(normal) = image(material.normal_texture) {
        data(engine, normal)?;
        let [node, color, _] = image_node(engine, tree, normal, [-600., -300.])?;
        let map =
            engine.create_node_at(tree, "ShaderNodeNormalMap", "Normal Map", [-300., -300.])?;
        let strength =
            engine.create_input_socket(map, "NodeSocketFloat", "Strength", "Strength")?;
        let input = engine.create_input_socket(map, "NodeSocketColor", "Color", "Color")?;
        let output = engine.create_output_socket(map, "NodeSocketVector", "Normal", "Normal")?;
        engine.create_node_storage(map, "NodeShaderNormalMap", &[])?;
        let scale = if material.normal_scale.is_finite() {
            material.normal_scale.clamp(0., 10.)
        } else {
            1.
        };
        engine.set_socket_float(strength, scale)?;
        engine.set_socket_color(input, [0.5, 0.5, 1., 1.])?;
        engine.create_link(tree, node, color, map, input)?;
        link(engine, [map, output], principled, "Normal")?;
    }
    if let Some(emissive) = image(material.emissive_texture) {
        let [node, color, _] = image_node(engine, tree, emissive, [-300., -600.])?;
        link(engine, [node, color], principled, "Emission Color")?;
        let [r, g, b] = material.emissive;
        if r != g || g != b {
            scaled("emissive", warnings);
        }
    }
    Ok(())
}

fn create_material(
    engine: &mut NativeEngine,
    material: &Material,
    images: &[Handle],
    warnings: &mut Vec<String>,
) -> DomResult<Handle> {
    let handle = engine.create(Kind::Material, &id_name(engine, &material.name, "Material"))?;
    engine.enable_nodes(handle)?;
    let tree = engine
        .node_tree(handle)?
        .ok_or_else(|| ShimError::missing("material node tree"))?;
    let node = engine
        .nodes(tree)?
        .into_iter()
        .find(|&node| {
            engine
                .value(node)
                .is_ok_and(|v| v.string("idname") == "ShaderNodeBsdfPrincipled")
        })
        .ok_or_else(|| ShimError::missing("Principled BSDF"))?;
    let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
    let color = material.base_color.map(|c| finite(c, 0.8).clamp(0., 1.));
    engine.set_socket_color(engine.find_socket(node, "Base Color")?, color)?;
    for (name, value) in [
        ("Metallic", material.metallic),
        ("Roughness", material.roughness),
        ("Alpha", color[3]),
    ] {
        engine.set_socket_float(
            engine.find_socket(node, name)?,
            finite(value, 0.5).clamp(0., 1.),
        )?;
    }
    let emissive = material.emissive.map(|c| finite(c, 0.).clamp(0., 1e6));
    let strength = emissive.iter().fold(0.0_f32, |max, &c| max.max(c));
    if strength > 0. {
        let [r, g, b] = emissive.map(|c| c / strength.max(1.));
        engine.set_socket_color(engine.find_socket(node, "Emission Color")?, [r, g, b, 1.])?;
        engine.set_socket_float(
            engine.find_socket(node, "Emission Strength")?,
            strength.max(1.),
        )?;
    }
    wire_textures(engine, tree, node, material, images, warnings)?;
    Ok(handle)
}

/// Add the model's meshes, materials and images to the scene and select the
/// new objects. A failure leaves the document as it was.
pub fn build(
    engine: &mut NativeEngine,
    model: &Model,
    options: &BuildOptions,
) -> Result<Built, CommandError> {
    Ok(engine.transaction(|engine| {
        let mut built = Built::default();
        let name_of = |engine: &NativeEngine, handle: Handle| -> DomResult<String> {
            Ok(engine.value(handle)?.id_name().to_owned())
        };
        let mut images = Vec::new();
        let mut image_handles = Vec::new();
        for texture in &model.textures {
            let name = id_name(engine, &texture.name, "Image");
            let handle = engine.create_packed_image(&name, "", &texture.bytes)?;
            images.push(name_of(engine, handle)?);
            image_handles.push(handle);
        }
        let mut materials = Vec::with_capacity(model.materials.len());
        for material in &model.materials {
            materials.push(create_material(
                engine,
                material,
                &image_handles,
                &mut built.warnings,
            )?);
        }
        let mut objects = Vec::new();
        let mut meshes = Vec::new();
        let mut armatures = Vec::new();
        let mut rigs = Vec::with_capacity(model.skins.len());
        for skin in &model.skins {
            let (object, bones) = create_armature(engine, skin)?;
            armatures.push(name_of(engine, object)?);
            rigs.push((object, bones));
        }
        for source in &model.meshes {
            let mut mesh = source.clone();
            let (location, rotation, scale) = decompose(mesh.matrix()).unwrap_or_else(|| {
                mesh.bake();
                ([0.; 3], [0.; 3], [1.; 3])
            });
            if options.merge_vertices {
                weld(&mut mesh);
                // Welding can fold a face onto one vertex.
                mesh.sanitize().map_err(ShimError::value)?;
            }
            let name = id_name(engine, &mesh.name, "Mesh");
            let data = engine.create(Kind::Mesh, &name)?;
            let object = engine.create_object(&name, Some(data))?;
            // A slot without a material stays empty; a mesh with no material
            // at all has no slots.
            let mut slot_map = Vec::with_capacity(mesh.slots.len());
            let mut used: Vec<Option<Handle>> = Vec::new();
            let filler = mesh
                .slots
                .iter()
                .flatten()
                .next()
                .map(|&index| materials[index]);
            for slot in &mesh.slots {
                let (Some(filler), material) = (filler, slot.map(|index| materials[index])) else {
                    break;
                };
                let position = used
                    .iter()
                    .position(|&other| other == material)
                    .filter(|_| options.merge_material_slots);
                slot_map.push(match position {
                    Some(position) => position as i32,
                    None => {
                        engine.append_material(data, material.unwrap_or(filler))?;
                        if material.is_none() {
                            engine.set_material_slot(data, used.len(), None)?;
                        }
                        used.push(material);
                        used.len() as i32 - 1
                    }
                });
            }
            let (sharp_face, sharp_edge) = shading(&mesh);
            let material_indices = if mesh.face_slots.is_empty() || used.is_empty() {
                Vec::new()
            } else {
                mesh.face_slots
                    .iter()
                    .map(|&slot| slot_map.get(slot as usize).copied().unwrap_or(0))
                    .collect()
            };
            let skin_weights = std::mem::take(&mut mesh.weights);
            engine.mesh_replace(
                data,
                &MeshGeometry {
                    positions: mesh.positions,
                    edges: Vec::new(),
                    face_offsets: mesh.face_offsets.iter().map(|&o| o as i32).collect(),
                    corner_verts: mesh.corners.iter().map(|&v| v as i32).collect(),
                    uvs: mesh.uvs,
                    material_indices,
                    sharp_face,
                    sharp_edge,
                },
            )?;
            engine.set_vec(object, "location", &location)?;
            engine.set_vec(object, "rotation_euler", &rotation)?;
            engine.set_vec(object, "scale", &scale)?;
            if let Some((armature, bones)) = source.skin.and_then(|skin| rigs.get(skin)) {
                bind_skin(engine, object, &skin_weights, *armature, bones)?;
            }
            objects.push(object);
            meshes.push(name_of(engine, data)?);
        }
        let mesh_objects = objects.clone();
        objects.extend(rigs.iter().map(|(object, _)| *object));
        let place = |engine: &mut NativeEngine,
                     object: Handle,
                     transform: &[f32; 12],
                     warnings: &mut Vec<String>|
         -> DomResult<()> {
            let m = matrix(transform);
            let (location, rotation, scale) = decompose(m).unwrap_or_else(|| {
                warnings.push(format!(
                    "'{}': its sheared transform is imported as a position only",
                    engine
                        .value(object)
                        .map(|v| v.id_name().to_owned())
                        .unwrap_or_default()
                ));
                (m.w_axis.truncate().to_array(), [0.; 3], [1.; 3])
            });
            engine.set_vec(object, "location", &location)?;
            engine.set_vec(object, "rotation_euler", &rotation)?;
            engine.set_vec(object, "scale", &scale)
        };
        let mut cameras = Vec::new();
        let (mut camera_objects, mut light_objects) = (Vec::new(), Vec::new());
        for camera in &model.cameras {
            let name = id_name(engine, &camera.name, "Camera");
            let data = engine.create(Kind::Camera, &name)?;
            let finite = |v: f32, fallback: f32| if v.is_finite() && v > 0. { v } else { fallback };
            engine.set_json(data, "clip_start", json!(finite(camera.near, 0.1)))?;
            engine.set_json(
                data,
                "clip_end",
                json!(finite(camera.far.unwrap_or(1e12), 1e12)),
            )?;
            match camera.projection {
                Projection::Orthographic { xmag, ymag } => {
                    engine.set_json(data, "type", json!("ORTHO"))?;
                    engine.set_json(
                        data,
                        "ortho_scale",
                        json!(2. * finite(xmag, 1.).max(finite(ymag, 1.))),
                    )?;
                }
                Projection::Perspective { yfov } => {
                    // The field of view is the frame's height: fit the sensor to it.
                    engine.set_json(data, "sensor_fit", json!("VERTICAL"))?;
                    let sensor = engine
                        .get_json(data, "sensor_height")?
                        .as_f64()
                        .unwrap_or(24.);
                    let half = f64::from(finite(yfov, 0.8)).min(3.1) * 0.5;
                    engine.set_json(data, "lens", json!((sensor * 0.5 / half.tan()).max(1.)))?;
                }
            }
            let object = engine.create_object(&name, Some(data))?;
            place(engine, object, &camera.transform, &mut built.warnings)?;
            objects.push(object);
            camera_objects.push(object);
            cameras.push(name_of(engine, data)?);
        }
        let mut lights = Vec::new();
        for light in &model.lights {
            let name = id_name(engine, &light.name, "Light");
            let data = engine.create(Kind::Light, &name)?;
            let (kind, sphere) = match light.kind {
                LightKind::Sun => ("SUN", 1.),
                LightKind::Point => ("POINT", 4. * std::f64::consts::PI),
                LightKind::Area => ("AREA", 4. * std::f64::consts::PI),
                LightKind::Spot { .. } => ("SPOT", 4. * std::f64::consts::PI),
            };
            engine.set_json(data, "type", json!(kind))?;
            // Candela or lux at 683 lm/W, as the exporter writes them.
            let intensity = if light.intensity.is_finite() {
                f64::from(light.intensity.max(0.))
            } else {
                1.
            };
            engine.set_json(data, "energy", json!(intensity * sphere / 683.))?;
            let color = light
                .color
                .map(|c| if c.is_finite() { c.max(0.) } else { 1. });
            engine.set_json(data, "color", json!(color))?;
            if let LightKind::Spot { inner, outer } = light.kind {
                if !(outer > 0. && inner < outer) {
                    return Err(ShimError::value(format!(
                        "light '{}' has an invalid spot cone",
                        light.name
                    )));
                }
                let size = f64::from(outer * 2.).min(std::f64::consts::PI);
                engine.set_json(data, "spot_size", json!(size))?;
                engine.set_json(
                    data,
                    "spot_blend",
                    json!((1. - inner.max(0.) / outer).clamp(0., 1.)),
                )?;
            }
            if light.range.is_some() {
                built.warnings.push(format!(
                    "light '{}': its range is not imported; the light falls off without a cutoff",
                    light.name
                ));
            }
            let object = engine.create_object(&name, Some(data))?;
            place(engine, object, &light.transform, &mut built.warnings)?;
            objects.push(object);
            light_objects.push(object);
            lights.push(name_of(engine, data)?);
        }
        let before: HashSet<Handle> = engine.items(Kind::Action).into_iter().collect();
        // Each animation is an action of its own per object it moves. The
        // first stays bound; the rest are kept for the user to assign.
        let mut playing: HashMap<Handle, Option<ba_core::dom::BoundAction>> = HashMap::new();
        for motion in &model.motions {
            let object = match motion.target {
                Target::Mesh(index) => mesh_objects.get(index),
                Target::Camera(index) => camera_objects.get(index),
                Target::Light(index) => light_objects.get(index),
            };
            let Some(&object) = object else { continue };
            let name = name_of(engine, object)?;
            let Some(poses) = motion
                .transforms
                .iter()
                .map(|transform| decompose(matrix(transform)))
                .collect::<Option<Vec<_>>>()
            else {
                built.warnings.push(format!(
                    "'{name}': its animation shears and is not imported"
                ));
                continue;
            };
            let frame = |index: usize| f64::from(motion.first_frame) + index as f64;
            let (mut locations, mut rotations, mut scales) = (Vec::new(), Vec::new(), Vec::new());
            let mut previous: Option<[f32; 3]> = None;
            for (index, (location, mut rotation, scale)) in poses.into_iter().enumerate() {
                // An angle stays within half a turn of the frame before it.
                if let Some(previous) = previous {
                    for (angle, before) in rotation.iter_mut().zip(previous) {
                        let turns = ((*angle - before) / std::f32::consts::TAU).round();
                        *angle -= turns * std::f32::consts::TAU;
                    }
                }
                previous = Some(rotation);
                locations.push((frame(index), location.to_vec()));
                rotations.push((frame(index), rotation.to_vec()));
                scales.push((frame(index), scale.to_vec()));
            }
            let bound = engine.bound_action(object)?;
            playing.entry(object).or_insert(bound);
            if bound.is_some() {
                engine.bind_action(object, None)?;
            }
            engine.keyframes_insert(object, "location", &locations)?;
            engine.keyframes_insert(object, "rotation_euler", &rotations)?;
            engine.keyframes_insert(object, "scale", &scales)?;
            let Some((action, slot)) = engine.bound_action(object)? else {
                continue;
            };
            let label = model
                .animations
                .get(motion.animation)
                .map_or("Animation", String::as_str);
            let title = id_name(engine, &format!("{label}_{name}"), "Action");
            engine.set_json(action, "name", json!(title))?;
            if motion.animation == 0 {
                playing.insert(object, Some((action, slot)));
            } else {
                // Nothing plays it: it is kept through a save by its fake user.
                engine.set_json(action, "use_fake_user", json!(true))?;
            }
        }
        for (object, action) in playing {
            if engine.bound_action(object)? != action {
                engine.bind_action(object, action)?;
            }
        }
        let mut actions = Vec::new();
        for action in engine.items(Kind::Action) {
            if !before.contains(&action) {
                actions.push(name_of(engine, action)?);
            }
        }
        if !objects.is_empty() {
            engine.select(&objects, objects.first().copied())?;
        }
        for object in &objects {
            built.objects.push(name_of(engine, *object)?);
        }
        let mut material_names = Vec::new();
        for material in &materials {
            material_names.push(name_of(engine, *material)?);
        }
        for (plural, names) in [
            ("objects", built.objects.clone()),
            ("meshes", meshes),
            ("materials", material_names),
            ("images", images),
            ("cameras", cameras),
            ("lights", lights),
            ("armatures", armatures),
            ("actions", actions),
        ] {
            if !names.is_empty() {
                built.datablocks.insert(plural.to_owned(), names);
            }
        }
        Ok(built)
    })?)
}
