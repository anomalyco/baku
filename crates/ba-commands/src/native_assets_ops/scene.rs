//! The document's objects as a [`Model`], and a [`Model`] as new objects.
use super::model::{Material, Mesh, Model, Texture};
use ba_core::dom::{
    Handle, Kind, NativeEngine, Result as DomResult, ShimError, eval::EvaluatedMesh,
    mesh::MeshGeometry,
};
use ba_protocol::{CommandError, ErrorCode};
use glam::{EulerRot, Mat4, Vec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};

/// `Entity::AUTHORED_HIDDEN`: a real object whose render rays are all off.
const AUTHORED_HIDDEN: u32 = 1;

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

fn socket_value(engine: &NativeEngine, node: Handle, name: &str) -> Option<Value> {
    let socket = engine.find_socket(node, name).ok()?;
    engine.get_json(socket, "default_value").ok()
}

fn floats<const N: usize>(value: Option<Value>) -> Option<[f32; N]> {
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

/// The image a Principled input is fed by, when that is an Image Texture node.
fn linked_image(engine: &NativeEngine, tree: Handle, node: Handle, input: &str) -> Option<Handle> {
    let socket = engine.find_socket(node, input).ok()?;
    let from = engine.links(tree).ok()?.into_iter().find_map(|link| {
        let link = engine.value(link).ok()?;
        (link.ptr("tosock") == socket.old()).then(|| link.ptr("fromnode"))
    })?;
    let source = engine
        .nodes(tree)
        .ok()?
        .into_iter()
        .find(|n| n.old() == from)?;
    if engine.value(source).ok()?.string("idname") != "ShaderNodeTexImage" {
        return None;
    }
    engine.ptr(source, "image").ok()?
}

fn read_material(engine: &NativeEngine, handle: Handle, model: &mut Model) -> DomResult<Material> {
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
    if let Some(image) = linked_image(engine, tree, node, "Base Color")
        && let Some(bytes) = image_bytes(engine, image)
    {
        let name = engine.value(image)?.id_name().to_owned();
        material.texture = Some(match model.textures.iter().position(|t| t.name == name) {
            Some(index) => index,
            None => {
                model.textures.push(Texture { name, bytes });
                model.textures.len() - 1
            }
        });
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
    mesh.positions = positions;
    for corner in &mut mesh.corners {
        *corner = remap[*corner as usize];
    }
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

fn create_material(engine: &mut NativeEngine, material: &Material) -> DomResult<Handle> {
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
        for texture in &model.textures {
            let name = id_name(engine, &texture.name, "Image");
            let handle = engine.create_packed_image(&name, "", &texture.bytes)?;
            images.push(name_of(engine, handle)?);
        }
        let mut materials = Vec::with_capacity(model.materials.len());
        for material in &model.materials {
            let handle = create_material(engine, material)?;
            if let Some(texture) = material.texture.and_then(|index| images.get(index)) {
                built.warnings.push(format!(
                    "material '{}': base colour texture imported as image '{texture}'; connect it to Base Color",
                    material.name
                ));
            }
            materials.push(handle);
        }
        let mut objects = Vec::new();
        let mut meshes = Vec::new();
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
            let filler = mesh.slots.iter().flatten().next().map(|&index| materials[index]);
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
            objects.push(object);
            meshes.push(name_of(engine, data)?);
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
        ] {
            if !names.is_empty() {
                built.datablocks.insert(plural.to_owned(), names);
            }
        }
        Ok(built)
    })?)
}
