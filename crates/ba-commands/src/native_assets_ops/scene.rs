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
    let mut skins_by_arm: HashMap<u64, usize> = HashMap::new();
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
        if let Some(obj) = object
            && let Ok(Some(mesh_data)) = engine.ptr(obj, "data")
            && let Ok(authored_mesh) = engine.mesh_read(obj)
        {
            // Collect extra UV layers (index 1+) and vertex colors when topology matches
            if mesh.corners.len() == authored_mesh.corner_verts.len() {
                for uv_layer in authored_mesh.uv_maps.iter().skip(1) {
                    if uv_layer.values.len() == mesh.corners.len() {
                        mesh.extra_uvs
                            .push((uv_layer.name.clone(), uv_layer.values.to_vec()));
                    }
                }
                for col_layer in &authored_mesh.colors {
                    if col_layer.values.len() == mesh.corners.len() {
                        mesh.colors
                            .push((col_layer.name.clone(), col_layer.values.to_vec()));
                    } else if col_layer.values.len() == authored_mesh.positions.len() {
                        let expanded: Vec<[f32; 4]> = mesh
                            .corners
                            .iter()
                            .map(|&v| {
                                col_layer
                                    .values
                                    .get(v as usize)
                                    .copied()
                                    .unwrap_or([1.0; 4])
                            })
                            .collect();
                        mesh.colors.push((col_layer.name.clone(), expanded));
                    }
                }
            }
            // Collect Shape Keys (Morph Targets) when vertex count matches
            if let Some((basis_pts, keys)) = super::gltf_rig::read_shape_keys(engine, mesh_data)
                && basis_pts.len() == mesh.positions.len()
            {
                // Restore Basis rest positions so blend shapes are relative to Basis!
                mesh.positions = basis_pts.clone();
                for (kname, kpts, curval) in keys {
                    if kpts.len() == basis_pts.len() {
                        let deltas: Vec<[f32; 3]> = basis_pts
                            .iter()
                            .zip(&kpts)
                            .map(|(b, k)| [k[0] - b[0], k[1] - b[1], k[2] - b[2]])
                            .collect();
                        mesh.morph_targets.push(super::model::MorphTarget {
                            name: kname,
                            deltas,
                            default_weight: curval,
                        });
                    }
                }
            }
            // Collect Armature skin & vertex weights
            let arm_obj = engine.modifiers(obj).ok().and_then(|mods| {
                mods.into_iter().find_map(|m| {
                    if engine.modifier_kind(m).ok()? == "ARMATURE" {
                        engine.ptr(m, "object").ok().flatten()
                    } else {
                        None
                    }
                })
            });
            if let Some(arm_obj) = arm_obj
                && mesh.positions.len() == authored_mesh.positions.len()
                && let Ok(Some(arm_data)) = engine.ptr(arm_obj, "data")
                && let Ok(bones) = engine.bones(arm_data)
                && !bones.is_empty()
            {
                let arm_old = arm_obj.old();
                let skin_idx = if let Some(&idx) = skins_by_arm.get(&arm_old) {
                    idx
                } else {
                    let mut bone_handles = Vec::new();
                    let mut bone_meta = Vec::new();
                    for b in bones {
                        if let Ok((head, tail, _, _, _, parent)) = engine.edit_bone_info(b) {
                            let bname = engine
                                .value(b)
                                .map(|v| v.string("name").to_owned())
                                .unwrap_or_else(|_| "Bone".into());
                            bone_handles.push(b);
                            bone_meta.push((bname, head, tail, parent));
                        }
                    }
                    let arm_name = engine
                        .value(arm_obj)
                        .map(|v| v.id_name().to_owned())
                        .unwrap_or_else(|_| "Armature".into());
                    // Transform armature-space head/tail to world space using armature object TRS
                    let loc = engine
                        .get_json(arm_obj, "location")
                        .ok()
                        .and_then(|v| serde_json::from_value::<[f32; 3]>(v).ok())
                        .unwrap_or([0.0; 3]);
                    let rot = engine
                        .get_json(arm_obj, "rotation_euler")
                        .ok()
                        .and_then(|v| serde_json::from_value::<[f32; 3]>(v).ok())
                        .unwrap_or([0.0; 3]);
                    let scl = engine
                        .get_json(arm_obj, "scale")
                        .ok()
                        .and_then(|v| serde_json::from_value::<[f32; 3]>(v).ok())
                        .unwrap_or([1.0; 3]);
                    let arm_mat = Mat4::from_scale_rotation_translation(
                        Vec3::from_array(scl),
                        glam::Quat::from_euler(EulerRot::ZYX, rot[2], rot[1], rot[0]),
                        Vec3::from_array(loc),
                    );
                    let joints: Vec<super::model::Joint> = bone_meta
                        .iter()
                        .map(|(bname, head, tail, parent)| {
                            let p_idx = parent.and_then(|ph| {
                                bone_handles.iter().position(|&bh| bh.old() == ph.old())
                            });
                            super::model::Joint {
                                name: bname.clone(),
                                head: arm_mat.transform_point3(Vec3::from_array(*head)).to_array(),
                                tail: arm_mat.transform_point3(Vec3::from_array(*tail)).to_array(),
                                parent: p_idx,
                                axes: None,
                            }
                        })
                        .collect();
                    let idx = model.skins.len();
                    model.skins.push(Skin {
                        name: arm_name,
                        joints,
                    });
                    skins_by_arm.insert(arm_old, idx);
                    idx
                };
                // Restore un-deformed rest mesh positions so skin deformer binds cleanly
                mesh.positions = authored_mesh.positions.clone();
                let mut weights: Vec<Vec<(u32, f32)>> = vec![Vec::new(); mesh.positions.len()];
                let joint_names: HashMap<&str, u32> = model.skins[skin_idx]
                    .joints
                    .iter()
                    .enumerate()
                    .map(|(ji, j)| (j.name.as_str(), ji as u32))
                    .collect();
                if let Ok(vg_names) = engine.mesh_vertex_group_names(obj) {
                    for vg in vg_names {
                        let Some(&jid) = joint_names.get(vg.as_str()) else {
                            continue;
                        };
                        if let Ok(w_list) = engine.mesh_vertex_group_weights(obj, &vg) {
                            for (vi, w) in w_list.into_iter().enumerate() {
                                if vi < weights.len() && w.is_finite() && w > 0.0 {
                                    weights[vi].push((jid, w));
                                }
                            }
                        }
                    }
                }
                mesh.skin = Some(skin_idx);
                mesh.weights = weights;
            }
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
    )
    .chain(
        model
            .empties
            .iter()
            .enumerate()
            .map(|(i, empty)| (Target::Empty(i), &empty.name)),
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
    // Also sample skeletal bone poses and morph target weights across span!
    let mut bone_motions = Vec::new();
    let mut morph_motions = Vec::new();
    if !model.skins.is_empty() || model.meshes.iter().any(|m| !m.morph_targets.is_empty()) {
        let checkpoint = engine.checkpoint();
        let frame_count = (span.1 - span.0 + 1).max(0) as usize;
        // Map skin index -> armature object handle
        let arm_objs: Vec<Option<Handle>> = model
            .skins
            .iter()
            .map(|s| engine.find(Kind::Object, &s.name).ok())
            .collect();
        let mut bone_series: Vec<Vec<Vec<[f32; 12]>>> = model
            .skins
            .iter()
            .map(|s| vec![Vec::with_capacity(frame_count); s.joints.len()])
            .collect();
        let mesh_datas: Vec<Option<Handle>> = mesh_names
            .iter()
            .map(|n| engine.find(Kind::Object, n).ok().and_then(|o| engine.ptr(o, "data").ok().flatten()))
            .collect();
        let mut morph_series: Vec<Vec<Vec<f32>>> = model
            .meshes
            .iter()
            .map(|m| vec![Vec::with_capacity(frame_count); m.morph_targets.len()])
            .collect();

        let sampled: Result<(), CommandError> = (span.0..=span.1).try_for_each(|f| {
            let fi = i32::try_from(f).map_err(|_| {
                CommandError::new(ErrorCode::ValidationError, "frame out of range")
            })?;
            engine.frame_set(fi)?;
            for (si, arm_opt) in arm_objs.iter().enumerate() {
                if let Some(arm_obj) = arm_opt
                    && let Ok(pose) = engine.evaluated_bone_matrices(*arm_obj)
                {
                    let by_name: HashMap<String, Mat4> = pose
                        .bones
                        .into_iter()
                        .map(|eb| (eb.name, pose.world * eb.matrix))
                        .collect();
                    for (ji, j) in model.skins[si].joints.iter().enumerate() {
                        if let Some(&m) = by_name.get(&j.name) {
                            bone_series[si][ji].push(super::model::rows(m));
                        }
                    }
                }
            }
            for (mi, mesh) in model.meshes.iter().enumerate() {
                if mesh.morph_targets.is_empty() {
                    continue;
                }
                if let Some(data_h) = mesh_datas.get(mi).copied().flatten() {
                    let tnames: Vec<String> = mesh.morph_targets.iter().map(|t| t.name.clone()).collect();
                    let w = super::gltf_rig::sample_morph_weights_at(engine, data_h, &tnames, f as f64);
                    for (ti, val) in w.into_iter().enumerate() {
                        morph_series[mi][ti].push(val);
                    }
                }
            }
            Ok(())
        });
        let _ = engine.restore(&checkpoint);
        sampled?;

        for (si, joints) in bone_series.into_iter().enumerate() {
            for (ji, transforms) in joints.into_iter().enumerate() {
                if transforms.len() == frame_count && frame_count >= 2 {
                    let still = transforms.windows(2).all(|p| {
                        p[0].iter()
                            .zip(p[1])
                            .all(|(a, b)| (a - b).abs() <= 1e-6 * a.abs().max(1.0))
                    });
                    if !still {
                        bone_motions.push(super::model::BoneMotion {
                            animation: 0,
                            skin: si,
                            joint: ji,
                            first_frame,
                            transforms,
                        });
                    }
                }
            }
        }
        for (mi, targets) in morph_series.into_iter().enumerate() {
            for (ti, weights) in targets.into_iter().enumerate() {
                if weights.len() == frame_count && frame_count >= 2 {
                    let still = weights.windows(2).all(|p| (p[0] - p[1]).abs() <= 1e-5);
                    if !still {
                        morph_motions.push(super::model::MorphMotion {
                            animation: 0,
                            mesh: mi,
                            target: ti,
                            first_frame,
                            weights,
                        });
                    }
                }
            }
        }
    }

    let moving = !motions.is_empty() || !bone_motions.is_empty() || !morph_motions.is_empty();
    if moving {
        model.animations = vec!["Animation".to_owned()];
        model.motions = motions;
        model.bone_motions = bone_motions;
        model.morph_motions = morph_motions;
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
    /// The bones of every skin, one for each of its joints.
    pub bones: Vec<Vec<String>>,
    pub datablocks: BTreeMap<String, Vec<String>>,
    pub warnings: Vec<String>,
}

/// Location, XYZ Euler rotation and scale, when they reproduce the matrix
/// (including mirrored transforms where determinant < 0).
fn decompose(m: Mat4) -> Option<([f32; 3], [f32; 3], [f32; 3])> {
    // In doubles: a scale of 1e20 has a determinant no float holds.
    let m = m.as_dmat4();
    let det = m.determinant();
    if !m.is_finite() || !det.is_finite() || det.abs() < 1e-18 {
        return None;
    }
    // Rotation and scale reproduce the matrix only when its axes are perpendicular.
    let axes = [m.x_axis, m.y_axis, m.z_axis].map(|axis| axis.truncate());
    let lens = axes.map(|a| a.length());
    if lens.iter().any(|&l| !l.is_finite() || l < 1e-12) {
        return None;
    }
    for (a, b) in [(0, 1), (1, 2), (0, 2)] {
        if axes[a].dot(axes[b]).abs() > 1e-5 * lens[a] * lens[b] {
            return None;
        }
    }
    let sign = if det < 0.0 { -1.0 } else { 1.0 };
    let rot_mat = glam::DMat3::from_cols(
        axes[0] * (sign / lens[0]),
        axes[1] * (sign / lens[1]),
        axes[2] * (sign / lens[2]),
    );
    let rotation = glam::DQuat::from_mat3(&rot_mat).normalize();
    let (z, y, x) = rotation.to_euler(EulerRot::ZYX);
    let translation = m.w_axis.truncate();
    let scale = [
        (lens[0] * sign) as f32,
        (lens[1] * sign) as f32,
        (lens[2] * sign) as f32,
    ];
    let location = translation.as_vec3().to_array();
    let rot_euler = [x as f32, y as f32, z as f32];
    let usable = location.iter().chain(&rot_euler).all(|v| v.is_finite())
        && scale.iter().all(|v| v.is_finite() && v.abs() > 0.);
    usable.then_some((location, rot_euler, scale))
}

/// One vertex per distinct (position, skin-weights) pair; corners keep their own normals and UVs.
/// Never merges coincident vertices that belong to different skin joints/weights!
fn weld(mesh: &mut Mesh) {
    type WeldKey = ([u32; 3], Vec<(u32, u32)>);
    let mut seen: HashMap<WeldKey, u32> = HashMap::new();
    let mut positions = Vec::new();
    let has_weights = mesh.weights.len() == mesh.positions.len();
    let remap: Vec<u32> = mesh
        .positions
        .iter()
        .enumerate()
        .map(|(idx, p)| {
            let pos_key = p.map(|v| if v == 0. { 0 } else { v.to_bits() });
            let mut w_key = if has_weights {
                mesh.weights[idx]
                    .iter()
                    .map(|&(j, w)| (j, (w * 10000.0).round() as u32))
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            w_key.sort_unstable();
            *seen.entry((pos_key, w_key)).or_insert_with(|| {
                positions.push(*p);
                positions.len() as u32 - 1
            })
        })
        .collect();
    let new_len = positions.len();
    if has_weights {
        let mut weights = vec![None; new_len];
        for (old, held) in std::mem::take(&mut mesh.weights).into_iter().enumerate() {
            weights[remap[old] as usize].get_or_insert(held);
        }
        mesh.weights = weights.into_iter().map(Option::unwrap_or_default).collect();
    }
    for target in &mut mesh.morph_targets {
        if target.deltas.len() == remap.len() {
            let mut new_deltas = vec![[0.0; 3]; new_len];
            let mut filled = vec![false; new_len];
            for (old, delta) in target.deltas.iter().enumerate() {
                let dst = remap[old] as usize;
                if !filled[dst] {
                    new_deltas[dst] = *delta;
                    filled[dst] = true;
                }
            }
            target.deltas = new_deltas;
        }
    }
    mesh.positions = positions;
    for corner in &mut mesh.corners {
        *corner = remap[*corner as usize];
    }
    for edge in &mut mesh.edges {
        edge[0] = remap[edge[0] as usize];
        edge[1] = remap[edge[1] as usize];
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
    let mut batch: Vec<(String, Vec<i32>, Vec<f32>)> = Vec::with_capacity(groups.len());
    for (joint, (indices, values)) in groups {
        let bone = bones
            .get(joint as usize)
            .ok_or_else(|| ShimError::value("a vertex names a joint its skin has not got"))?;
        batch.push((bone.clone(), indices, values));
    }
    engine.vertex_groups_assign_batch(object, &batch)?;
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

/// Multiply a colour attribute of the mesh into a colour input, on top of what is there.
fn wire_vertex_color(
    engine: &mut NativeEngine,
    tree: Handle,
    node: Handle,
    input: Handle,
    color: [f32; 4],
    name: &str,
) -> DomResult<()> {
    let attribute = engine.create_node_at(tree, "ShaderNodeAttribute", "Color Attribute", [-600., 480.])?;
    let painted = engine.create_output_socket(attribute, "NodeSocketColor", "Color", "Color")?;
    engine.set_str(attribute, "attribute_name", name)?;
    let link = (engine.links(tree)?.into_iter())
        .find(|&link| engine.value(link).is_ok_and(|v| v.ptr("tosock") == input.old()));
    if link.is_none() && color[..3] == [1.; 3] {
        engine.create_link(tree, attribute, painted, node, input)?;
        return Ok(());
    }
    let mix = engine.create_node_at(tree, "ShaderNodeMix", "Color Multiply", [-120., 420.])?;
    // Readers go by the position of a socket, so all of them have to be there.
    let mut inputs = Vec::new();
    for (kind, id) in [
        ("Float", "Factor_Float"),
        ("Vector", "Factor_Vector"),
        ("Float", "A_Float"),
        ("Float", "B_Float"),
        ("Vector", "A_Vector"),
        ("Vector", "B_Vector"),
        ("Color", "A_Color"),
        ("Color", "B_Color"),
    ] {
        let label = id.split('_').next().unwrap_or(id);
        inputs.push(engine.create_input_socket(mix, &format!("NodeSocket{kind}"), id, label)?);
    }
    let (factor, a, b) = (inputs[0], inputs[6], inputs[7]);
    for kind in ["Float", "Vector"] {
        let id = format!("Result_{kind}");
        engine.create_output_socket(mix, &format!("NodeSocket{kind}"), &id, "Result")?;
    }
    let result = engine.create_output_socket(mix, "NodeSocketColor", "Result_Color", "Result")?;
    engine.create_node_storage(
        mix,
        "NodeShaderMix",
        &[
            StorageField::Int("data_type", 2),  // SOCK_RGBA
            StorageField::Int("blend_type", 2), // MA_RAMP_MULT
            StorageField::Int("clamp_factor", 1),
        ],
    )?;
    engine.set_socket_float(factor, 1.)?;
    engine.set_socket_color(a, color)?;
    if let Some(link) = link {
        let value = engine.value(link)?;
        let (from, socket) = (value.ptr("fromnode"), value.ptr("fromsock"));
        let from = (engine.nodes(tree)?.into_iter())
            .find(|node| node.old() == from)
            .ok_or_else(|| ShimError::missing("the node of a link"))?;
        let socket = (engine.outputs(from)?.into_iter())
            .find(|output| output.old() == socket)
            .ok_or_else(|| ShimError::missing("the socket of a link"))?;
        engine.remove_link(tree, link)?;
        engine.create_link(tree, from, socket, mix, a)?;
    }
    engine.create_link(tree, attribute, painted, mix, b)?;
    engine.create_link(tree, mix, result, node, input)?;
    Ok(())
}

/// Wire the material's images into its Principled BSDF the way Blender's glTF
/// importer lays them out: base colour, metallic-roughness through Separate
/// Color, the normal map through Normal Map, and emission.
/// Wire UVMap (for texCoord > 0) and/or ShaderNodeMapping (for KHR_texture_transform)
/// into an Image Texture node's Vector input.
fn wire_uv_and_transform(
    engine: &mut NativeEngine,
    tree: Handle,
    tex_node: Handle,
    slot_key: &str,
    material: &Material,
    loc: [f32; 2],
) -> DomResult<()> {
    let tc = material.tex_coords.get(slot_key).copied().unwrap_or(0);
    let tr = material.uv_transforms.get(slot_key).copied();
    if tc == 0 && tr.is_none() {
        return Ok(());
    }
    let vec_in = engine.find_socket(tex_node, "Vector")?;
    let (mut src_node, mut src_out) = if tc > 0 {
        let uv_node =
            engine.create_node_at(tree, "ShaderNodeUVMap", "UV Map", [loc[0] - 450., loc[1]])?;
        let uv_out = engine.create_output_socket(uv_node, "NodeSocketVector", "UV", "UV")?;
        let uv_name = format!("UVMap.{tc:03}");
        let _ = engine.set_json(uv_node, "uv_map", json!(uv_name));
        (uv_node, uv_out)
    } else {
        let coord = engine.create_node_at(
            tree,
            "ShaderNodeTexCoord",
            "Texture Coordinate",
            [loc[0] - 450., loc[1]],
        )?;
        let uv_out = engine.create_output_socket(coord, "NodeSocketVector", "UV", "UV")?;
        (coord, uv_out)
    };
    if let Some(tr) = tr {
        let map = engine.create_node_at(
            tree,
            "ShaderNodeMapping",
            "Mapping",
            [loc[0] - 220., loc[1]],
        )?;
        let v_in = engine.create_input_socket(map, "NodeSocketVector", "Vector", "Vector")?;
        let loc_in = engine.create_input_socket(map, "NodeSocketVector", "Location", "Location")?;
        let rot_in = engine.create_input_socket(map, "NodeSocketVector", "Rotation", "Rotation")?;
        let scl_in = engine.create_input_socket(map, "NodeSocketVector", "Scale", "Scale")?;
        let v_out = engine.create_output_socket(map, "NodeSocketVector", "Vector", "Vector")?;
        // Convert glTF top-left UV transform back into Blender bottom-left UV Mapping.
        let (sin, cos) = tr.rotation.sin_cos();
        let bl_off = [
            tr.offset[0] + tr.scale[1] * sin,
            1.0 - tr.offset[1] - tr.scale[1] * cos,
            0.0,
        ];
        engine.set_socket_vector(loc_in, bl_off)?;
        engine.set_socket_vector(rot_in, [0.0, 0.0, tr.rotation])?;
        engine.set_socket_vector(scl_in, [tr.scale[0], tr.scale[1], 1.0])?;
        engine.create_link(tree, src_node, src_out, map, v_in)?;
        src_node = map;
        src_out = v_out;
    }
    engine.create_link(tree, src_node, src_out, tex_node, vec_in)?;
    Ok(())
}

/// Resolve an image for a Non-Color data role without mutating an sRGB image's colorspace.
fn resolve_non_color_image(
    engine: &mut NativeEngine,
    tex_index: usize,
    images: &[Handle],
    srgb_used: &HashSet<usize>,
    non_color_clones: &mut HashMap<usize, Handle>,
    model_textures: &[super::model::Texture],
) -> DomResult<Option<Handle>> {
    let Some(&base) = images.get(tex_index) else {
        return Ok(None);
    };
    if srgb_used.contains(&tex_index) {
        if let Some(&cloned) = non_color_clones.get(&tex_index) {
            return Ok(Some(cloned));
        }
        let tex = &model_textures[tex_index];
        let clone_name = id_name(engine, &format!("{}_NonColor", tex.name), "Image_NonColor");
        let cloned = engine.create_packed_image(&clone_name, "", &tex.bytes)?;
        engine.set_json(cloned, "colorspace_settings.name", json!("Non-Color"))?;
        non_color_clones.insert(tex_index, cloned);
        return Ok(Some(cloned));
    }
    engine.set_json(base, "colorspace_settings.name", json!("Non-Color"))?;
    Ok(Some(base))
}

/// Wire the material's images into its Principled BSDF (and glTF Settings / Volume nodes).
#[allow(clippy::too_many_arguments)]
fn wire_textures(
    engine: &mut NativeEngine,
    tree: Handle,
    principled: Handle,
    material: &Material,
    images: &[Handle],
    model_textures: &[super::model::Texture],
    srgb_used: &HashSet<usize>,
    non_color_clones: &mut HashMap<usize, Handle>,
    warnings: &mut Vec<String>,
) -> DomResult<()> {
    let srgb_image = |index: Option<usize>| index.and_then(|index| images.get(index).copied());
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
    if let Some(base) = srgb_image(material.texture) {
        let [node, color, alpha] = image_node(engine, tree, base, [-300., 300.])?;
        wire_uv_and_transform(engine, tree, node, "base_color", material, [-300., 300.])?;
        link(engine, [node, color], principled, "Base Color")?;
        if material.alpha_texture {
            if material.alpha_mode == "MASK" {
                let math = engine.create_node_at(tree, "ShaderNodeMath", "Alpha Cutoff", [-100., 220.])?;
                let _ = engine.set_json(math, "operation", json!("GREATER_THAN"));
                let v0 = engine.create_input_socket(math, "NodeSocketFloat", "Value", "Value")?;
                let v1 = engine.create_input_socket(math, "NodeSocketFloat", "Value", "Value_001")?;
                let out = engine.create_output_socket(math, "NodeSocketFloat", "Value", "Value")?;
                engine.set_socket_float(v1, material.alpha_cutoff.clamp(0.0, 1.0))?;
                engine.create_link(tree, node, alpha, math, v0)?;
                link(engine, [math, out], principled, "Alpha")?;
            } else {
                link(engine, [node, alpha], principled, "Alpha")?;
            }
        }
        if material.base_color != [1.; 4] {
            scaled("base colour", warnings);
        }
    }
    let mut mr_separate: Option<(Handle, Handle, usize)> = None;
    if let Some(packed_idx) = material.metallic_roughness_texture
        && let Some(packed) = resolve_non_color_image(
            engine,
            packed_idx,
            images,
            srgb_used,
            non_color_clones,
            model_textures,
        )?
    {
        let [node, color, _] = image_node(engine, tree, packed, [-600., 0.])?;
        wire_uv_and_transform(
            engine,
            tree,
            node,
            "metallic_roughness",
            material,
            [-600., 0.],
        )?;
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
        mr_separate = Some((separate, channels[0], packed_idx));
        if material.metallic != 1. || material.roughness != 1. {
            scaled("metallic or roughness", warnings);
        }
    }
    // Standalone roughness / metallic / alpha textures (OBJ .mtl / FBX)
    if material.metallic_roughness_texture.is_none() {
        if let Some(r_idx) = material.roughness_texture
            && let Some(r_img) = resolve_non_color_image(
                engine,
                r_idx,
                images,
                srgb_used,
                non_color_clones,
                model_textures,
            )?
        {
            let [node, color, _] = image_node(engine, tree, r_img, [-300., 80.])?;
            link(engine, [node, color], principled, "Roughness")?;
        }
        if let Some(m_idx) = material.metallic_texture
            && let Some(m_img) = resolve_non_color_image(
                engine,
                m_idx,
                images,
                srgb_used,
                non_color_clones,
                model_textures,
            )?
        {
            let [node, color, _] = image_node(engine, tree, m_img, [-300., -40.])?;
            link(engine, [node, color], principled, "Metallic")?;
        }
    }
    if let Some(a_idx) = material.alpha_map_texture
        && let Some(a_img) = resolve_non_color_image(
            engine,
            a_idx,
            images,
            srgb_used,
            non_color_clones,
            model_textures,
        )?
    {
        let [node, color, _] = image_node(engine, tree, a_img, [-300., 180.])?;
        link(engine, [node, color], principled, "Alpha")?;
    }
    // Occlusion texture via glTF Settings node group (matching stock Blender glTF importer)
    if let Some(occ_idx) = material.occlusion_texture {
        let gltf_group = engine
            .items(Kind::ShaderNodeTree)
            .into_iter()
            .find(|&t| engine.value(t).is_ok_and(|v| v.id_name() == "glTF Settings"))
            .map(Ok)
            .unwrap_or_else(|| engine.create_node_group("glTF Settings", "ShaderNodeTree"))?;
        let group_node =
            engine.create_node_at(tree, "ShaderNodeGroup", "glTF Settings", [100., -450.])?;
        let _ = engine.set_ptr(group_node, "node_tree", Some(gltf_group));
        let occ_in =
            engine.create_input_socket(group_node, "NodeSocketFloat", "Occlusion", "Occlusion")?;
        if let Some((sep, red_ch, packed_idx)) = mr_separate
            && packed_idx == occ_idx
        {
            engine.create_link(tree, sep, red_ch, group_node, occ_in)?;
        } else if let Some(occ_img) = resolve_non_color_image(
            engine,
            occ_idx,
            images,
            srgb_used,
            non_color_clones,
            model_textures,
        )? {
            let [node, color, _] = image_node(engine, tree, occ_img, [-300., -450.])?;
            wire_uv_and_transform(engine, tree, node, "occlusion", material, [-300., -450.])?;
            engine.create_link(tree, node, color, group_node, occ_in)?;
        }
    }
    if let Some(norm_idx) = material.normal_texture
        && let Some(normal) = resolve_non_color_image(
            engine,
            norm_idx,
            images,
            srgb_used,
            non_color_clones,
            model_textures,
        )?
    {
        let [node, color, _] = image_node(engine, tree, normal, [-600., -300.])?;
        wire_uv_and_transform(engine, tree, node, "normal", material, [-600., -300.])?;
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
    } else if let Some(bump_idx) = material.bump_texture
        && let Some(bump_img) = resolve_non_color_image(
            engine,
            bump_idx,
            images,
            srgb_used,
            non_color_clones,
            model_textures,
        )?
    {
        let [node, color, _] = image_node(engine, tree, bump_img, [-600., -300.])?;
        let bump = engine.create_node_at(tree, "ShaderNodeBump", "Bump", [-300., -300.])?;
        let height = engine.create_input_socket(bump, "NodeSocketFloat", "Height", "Height")?;
        let output = engine.create_output_socket(bump, "NodeSocketVector", "Normal", "Normal")?;
        engine.create_link(tree, node, color, bump, height)?;
        link(engine, [bump, output], principled, "Normal")?;
    }
    if let Some(emissive) = srgb_image(material.emissive_texture) {
        let [node, color, _] = image_node(engine, tree, emissive, [-300., -600.])?;
        wire_uv_and_transform(engine, tree, node, "emissive", material, [-300., -600.])?;
        link(engine, [node, color], principled, "Emission Color")?;
        let [r, g, b] = material.emissive;
        if r != g || g != b {
            scaled("emissive", warnings);
        }
    }
    // KHR_materials_* extension textures
    for (opt_idx, slot_key, bsdf_in, is_srgb, y) in [
        (material.clearcoat_texture, "clearcoat", "Coat Weight", false, -750.),
        (material.clearcoat_roughness_texture, "clearcoat_roughness", "Coat Roughness", false, -850.),
        (material.transmission_texture, "transmission", "Transmission Weight", false, -950.),
        (material.sheen_color_texture, "sheen_color", "Sheen Tint", true, -1050.),
        (material.sheen_roughness_texture, "sheen_roughness", "Sheen Roughness", false, -1150.),
        (material.specular_texture, "specular", "Specular IOR Level", false, -1250.),
        (material.specular_color_texture, "specular_color", "Specular Tint", true, -1350.),
    ] {
        let Some(idx) = opt_idx else { continue };
        let img = if is_srgb {
            srgb_image(Some(idx))
        } else {
            resolve_non_color_image(engine, idx, images, srgb_used, non_color_clones, model_textures)?
        };
        if let Some(img) = img
            && let Ok(sock) = engine.find_socket(principled, bsdf_in)
        {
            let [node, color, _] = image_node(engine, tree, img, [-300., y])?;
            wire_uv_and_transform(engine, tree, node, slot_key, material, [-300., y])?;
            engine.create_link(tree, node, color, principled, sock)?;
        }
    }
    Ok(())
}

fn create_material(
    engine: &mut NativeEngine,
    material: &Material,
    images: &[Handle],
    model_textures: &[super::model::Texture],
    srgb_used: &HashSet<usize>,
    non_color_clones: &mut HashMap<usize, Handle>,
    warnings: &mut Vec<String>,
) -> DomResult<Handle> {
    let handle = engine.create(Kind::Material, &id_name(engine, &material.name, "Material"))?;
    if engine
        .set_json(handle, "use_backface_culling", json!(!material.double_sided))
        .is_err()
    {
        let _ = engine.idprop_set(handle, "gltf_double_sided", json!(material.double_sided));
    }
    let bl_blend = match material.alpha_mode.as_str() {
        "MASK" => "CLIP",
        "BLEND" => "BLEND",
        _ => "OPAQUE",
    };
    if engine.set_json(handle, "blend_method", json!(bl_blend)).is_err() {
        let _ = engine.idprop_set(handle, "gltf_alpha_mode", json!(material.alpha_mode));
    }
    if material.alpha_mode == "MASK"
        && engine
            .set_json(handle, "alpha_threshold", json!(material.alpha_cutoff))
            .is_err()
    {
        let _ = engine.idprop_set(handle, "gltf_alpha_cutoff", json!(material.alpha_cutoff));
    }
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
    // Apply KHR_materials_* scalar/color parameters onto Principled BSDF
    let set_opt_f = |engine: &mut NativeEngine, names: &[&str], val: Option<f32>| {
        if let Some(v) = val
            && v.is_finite()
        {
            for &n in names {
                if let Ok(sock) = engine.find_socket(node, n) {
                    let _ = engine.set_socket_float(sock, v);
                    break;
                }
            }
        }
    };
    set_opt_f(engine, &["IOR"], material.ior);
    set_opt_f(engine, &["Coat Weight", "Clearcoat"], material.clearcoat_factor);
    set_opt_f(
        engine,
        &["Coat Roughness", "Clearcoat Roughness"],
        material.clearcoat_roughness,
    );
    set_opt_f(
        engine,
        &["Transmission Weight", "Transmission"],
        material.transmission_factor,
    );
    if let Some(sc) = material.sheen_color {
        let peak = sc.iter().copied().fold(0.0_f32, f32::max);
        if peak > 0.0 {
            set_opt_f(engine, &["Sheen Weight", "Sheen"], Some(peak.clamp(0.0, 1.0)));
            if let Ok(sock) = engine.find_socket(node, "Sheen Tint") {
                let norm = sc.map(|c| (c / peak).clamp(0.0, 1.0));
                let _ = engine.set_socket_color(sock, [norm[0], norm[1], norm[2], 1.0]);
            }
        }
    }
    set_opt_f(engine, &["Sheen Roughness"], material.sheen_roughness);
    set_opt_f(
        engine,
        &["Specular IOR Level", "Specular"],
        material.specular_factor.map(|f| (f * 0.5).clamp(0.0, 1.0)),
    );
    if let Some(sc) = material.specular_color
        && let Ok(sock) = engine.find_socket(node, "Specular Tint")
    {
        let _ = engine.set_socket_color(sock, [sc[0], sc[1], sc[2], 1.0]);
    }
    set_opt_f(engine, &["Anisotropic"], material.anisotropy_strength);
    set_opt_f(
        engine,
        &["Anisotropic Rotation"],
        material.anisotropy_rotation.map(|r| r / std::f32::consts::TAU),
    );
    set_opt_f(engine, &["Dispersion"], material.dispersion);

    // KHR_materials_volume -> ShaderNodeVolumeAbsorption wired to Material Output Volume
    if (material.volume_attenuation_distance.is_some() || material.volume_attenuation_color.is_some())
        && let Some(mat_out) = engine.nodes(tree)?.into_iter().find(|&n| {
            engine
                .value(n)
                .is_ok_and(|v| v.string("idname") == "ShaderNodeOutputMaterial")
        })
        && let Ok(vol_in) = engine.find_socket(mat_out, "Volume")
    {
        let vol = engine.create_node_at(
            tree,
            "ShaderNodeVolumeAbsorption",
            "Volume Absorption",
            [100., -200.],
        )?;
        let c_in = engine.create_input_socket(vol, "NodeSocketColor", "Color", "Color")?;
        let d_in = engine.create_input_socket(vol, "NodeSocketFloat", "Density", "Density")?;
        let v_out = engine.create_output_socket(vol, "NodeSocketShader", "Volume", "Volume")?;
        let c = material.volume_attenuation_color.unwrap_or([1.0, 1.0, 1.0]);
        engine.set_socket_color(c_in, [c[0], c[1], c[2], 1.0])?;
        let dist = material.volume_attenuation_distance.unwrap_or(1.0).max(1e-6);
        engine.set_socket_float(d_in, 1.0 / dist)?;
        engine.create_link(tree, vol, v_out, mat_out, vol_in)?;
    }

    // KHR_materials_unlit -> wire Background shader to Material Output Surface
    if material.unlit
        && let Some(mat_out) = engine.nodes(tree)?.into_iter().find(|&n| {
            engine
                .value(n)
                .is_ok_and(|v| v.string("idname") == "ShaderNodeOutputMaterial")
        })
        && let Ok(surf_in) = engine.find_socket(mat_out, "Surface")
    {
        let bg = engine.create_node_at(tree, "ShaderNodeBackground", "Background", [100., 250.])?;
        let c_in = engine.create_input_socket(bg, "NodeSocketColor", "Color", "Color")?;
        let s_in = engine.create_input_socket(bg, "NodeSocketFloat", "Strength", "Strength")?;
        let b_out = engine.create_output_socket(bg, "NodeSocketShader", "Background", "Background")?;
        engine.set_socket_color(c_in, color)?;
        engine.set_socket_float(s_in, 1.0)?;
        if let Some(base) = material.texture.and_then(|i| images.get(i).copied()) {
            let [img_n, img_c, _] = image_node(engine, tree, base, [-200., 250.])?;
            engine.create_link(tree, img_n, img_c, bg, c_in)?;
        }
        // Remove existing link to Surface and connect Background
        for link_h in engine.links(tree)? {
            if engine.value(link_h).is_ok_and(|v| v.ptr("tosock") == surf_in.old()) {
                let _ = engine.remove_link(tree, link_h);
            }
        }
        engine.create_link(tree, bg, b_out, mat_out, surf_in)?;
    }

    wire_textures(
        engine,
        tree,
        node,
        material,
        images,
        model_textures,
        srgb_used,
        non_color_clones,
        warnings,
    )?;
    if let Some(name) = &material.vertex_color {
        let input = engine.find_socket(node, "Base Color")?;
        wire_vertex_color(engine, tree, node, input, color, name)?;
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
    Ok(engine.transaction(|engine| engine.defer_edit_no_flush(|engine| {
        let mut built = Built::default();
        let name_of = |engine: &NativeEngine, handle: Handle| -> DomResult<String> {
            Ok(engine.value(handle)?.id_name().to_owned())
        };
        let mut images = Vec::new();
        let mut image_handles = Vec::new();
        let mut pending_image_bytes: Vec<(Handle, usize)> = Vec::with_capacity(model.textures.len());
        for (tex_idx, texture) in model.textures.iter().enumerate() {
            let name = id_name(engine, &texture.name, "Image");
            let handle = engine.create(Kind::Image, &name)?;
            images.push(name_of(engine, handle)?);
            image_handles.push(handle);
            pending_image_bytes.push((handle, tex_idx));
        }
        // Track which textures are sampled in sRGB color roles so a shared Non-Color
        // data role (metallicRoughness / normal / occlusion) clones its own Image instead
        // of mutating the sRGB Image datablock to "Non-Color".
        let mut srgb_used: HashSet<usize> = HashSet::new();
        for mat in &model.materials {
            for idx in [mat.texture, mat.emissive_texture, mat.sheen_color_texture, mat.specular_color_texture]
                .into_iter()
                .flatten()
            {
                srgb_used.insert(idx);
            }
        }
        let mut non_color_clones: HashMap<usize, Handle> = HashMap::new();
        let mut materials = Vec::with_capacity(model.materials.len());
        for material in &model.materials {
            materials.push(create_material(
                engine,
                material,
                &image_handles,
                &model.textures,
                &srgb_used,
                &mut non_color_clones,
                &mut built.warnings,
            )?);
        }
        for cloned in non_color_clones.values() {
            images.push(name_of(engine, *cloned)?);
        }
        let mut objects = Vec::new();
        let mut meshes = Vec::new();
        let mut armatures = Vec::new();
        let mut rigs = Vec::with_capacity(model.skins.len());
        for skin in &model.skins {
            let (object, bones) = create_armature(engine, skin)?;
            armatures.push(name_of(engine, object)?);
            built.bones.push(bones.clone());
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
                let allow_merge = options.merge_material_slots && mesh.variant_materials.is_empty();
                let position = used
                    .iter()
                    .position(|&other| other == material)
                    .filter(|_| allow_merge);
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
            let extra_uvs = std::mem::take(&mut mesh.extra_uvs);
            let colors = std::mem::take(&mut mesh.colors);
            let custom_attrs = std::mem::take(&mut mesh.custom_attrs);
            let morph_targets = std::mem::take(&mut mesh.morph_targets);
            let variant_materials = std::mem::take(&mut mesh.variant_materials);
            let base_positions = mesh.positions.clone();
            let corner_count = mesh.corners.len();
            let edges: Vec<[i32; 2]> = mesh.edges.iter().map(|&[a, b]| [a as i32, b as i32]).collect();
            engine.mesh_replace(
                data,
                &MeshGeometry {
                    positions: mesh.positions,
                    edges,
                    face_offsets: mesh.face_offsets.iter().map(|&o| o as i32).collect(),
                    corner_verts: mesh.corners.iter().map(|&v| v as i32).collect(),
                    uvs: mesh.uvs,
                    material_indices,
                    sharp_face,
                    sharp_edge,
                },
            )?;
            use ba_core::dom::{MeshAttributeDomain, MeshAttributeType, MeshAttributeValues};
            // Write secondary UV layers (TEXCOORD_1+)
            for (uv_name, uv_vals) in extra_uvs {
                if uv_vals.len() == corner_count && corner_count > 0 {
                    let flat: Vec<f32> = uv_vals.into_iter().flatten().collect();
                    let _ = engine.mesh_attribute_set(
                        data,
                        &uv_name,
                        MeshAttributeDomain::Corner,
                        MeshAttributeType::Float2,
                        MeshAttributeValues::Floats(&flat),
                    );
                }
            }
            // Write vertex colors (COLOR_0+)
            for (col_name, col_vals) in colors {
                if col_vals.len() == corner_count && corner_count > 0 {
                    let flat: Vec<f32> = col_vals.into_iter().flatten().collect();
                    let _ = engine.mesh_attribute_set(
                        data,
                        &col_name,
                        MeshAttributeDomain::Corner,
                        MeshAttributeType::FloatColor,
                        MeshAttributeValues::Floats(&flat),
                    );
                }
            }
            // Write custom attributes (_...)
            for (attr_name, width, vals) in custom_attrs {
                let dtype = match width {
                    1 => MeshAttributeType::Float,
                    2 => MeshAttributeType::Float2,
                    3 => MeshAttributeType::FloatVector,
                    4 => MeshAttributeType::FloatColor,
                    _ => continue,
                };
                if vals.len() == corner_count * width && corner_count > 0 {
                    let _ = engine.mesh_attribute_set(
                        data,
                        &attr_name,
                        MeshAttributeDomain::Corner,
                        dtype,
                        MeshAttributeValues::Floats(&vals),
                    );
                }
            }
            // Write exact split corner normals when present
            if !mesh.normals.is_empty() && mesh.normals.len() == corner_count {
                let flat: Vec<f32> = mesh.normals.iter().flatten().copied().collect();
                let _ = engine.mesh_attribute_set(
                    data,
                    "custom_normal",
                    MeshAttributeDomain::Corner,
                    MeshAttributeType::FloatVector,
                    MeshAttributeValues::Floats(&flat),
                );
            }
            // Build Blender Shape Keys for morph targets (Basis + relative targets)
            if !morph_targets.is_empty() {
                let _ = engine.shape_key_add(object, "Basis", false)?;
                for target in &morph_targets {
                    if target.deltas.len() == base_positions.len() {
                        let kb = engine.shape_key_add(object, &target.name, false)?;
                        let mut deformed = Vec::with_capacity(base_positions.len() * 3);
                        for (p, d) in base_positions.iter().zip(&target.deltas) {
                            deformed.push(p[0] + d[0]);
                            deformed.push(p[1] + d[1]);
                            deformed.push(p[2] + d[2]);
                        }
                        engine.key_block_set_points_flat(kb, &deformed)?;
                        let _ = engine.set_json(kb, "value", json!(target.default_weight));
                    }
                }
            }
            // Store KHR_materials_variants metadata on the mesh datablock so it round-trips
            if !variant_materials.is_empty() {
                let mut vmap = serde_json::Map::new();
                for (vname, slots) in &variant_materials {
                    let mat_names: Vec<Value> = slots
                        .iter()
                        .map(|opt| match opt.and_then(|i| materials.get(i)) {
                            Some(&mh) => engine
                                .value(mh)
                                .map(|v| json!(v.id_name()))
                                .unwrap_or(Value::Null),
                            None => Value::Null,
                        })
                        .collect();
                    vmap.insert(vname.clone(), Value::Array(mat_names));
                }
                let _ = engine.idprop_set(data, "gltf2_variants", Value::Object(vmap));
            }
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
            if let Some(range) = light.range
                && range.is_finite()
                && range > 0.0
                && (engine.set_json(data, "use_custom_distance", json!(true)).is_err()
                    || engine.set_json(data, "cutoff_distance", json!(range)).is_err())
            {
                let _ = engine.idprop_set(data, "gltf_light_range", json!(range));
            }
            let object = engine.create_object(&name, Some(data))?;
            place(engine, object, &light.transform, &mut built.warnings)?;
            objects.push(object);
            light_objects.push(object);
            lights.push(name_of(engine, data)?);
        }
        let mut empty_objects = Vec::new();
        for empty in &model.empties {
            let name = id_name(engine, &empty.name, "Empty");
            let object = engine.create_object(&name, None)?;
            place(engine, object, &empty.transform, &mut built.warnings)?;
            objects.push(object);
            empty_objects.push(object);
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
                Target::Empty(index) => empty_objects.get(index),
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
            engine.keyframes_insert_batch(
                object,
                &[
                    ("location".to_owned(), locations),
                    ("rotation_euler".to_owned(), rotations),
                    ("scale".to_owned(), scales),
                ],
            )?;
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
        // Skeletal bone animations -> PoseBone location / rotation_quaternion / scale FCurves!
        if !model.bone_motions.is_empty() {
            // Group bone motions by (animation, skin)
            let mut by_anim_skin: BTreeMap<(usize, usize), Vec<&super::model::BoneMotion>> =
                BTreeMap::new();
            for bm in &model.bone_motions {
                by_anim_skin
                    .entry((bm.animation, bm.skin))
                    .or_default()
                    .push(bm);
            }
            for ((anim_idx, skin_idx), motions) in by_anim_skin {
                let Some((arm_obj, bone_names)) = rigs.get(skin_idx) else {
                    continue;
                };
                let Some(skin) = model.skins.get(skin_idx) else {
                    continue;
                };
                let _ = engine.ensure_object_pose(*arm_obj);
                // Compute rest bone matrices in armature space (head -> tail along +Y).
                let rest_mats: Vec<Mat4> = skin
                    .joints
                    .iter()
                    .map(|j| {
                        let h = Vec3::from_array(j.head);
                        let t = Vec3::from_array(j.tail);
                        let y = (t - h).normalize_or_zero();
                        let y = if y.length_squared() < 1e-8 { Vec3::Y } else { y };
                        let ref_axis = if y.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
                        let x = y.cross(ref_axis).normalize_or_zero();
                        let z = x.cross(y).normalize_or_zero();
                        Mat4::from_cols(
                            x.extend(0.0),
                            y.extend(0.0),
                            z.extend(0.0),
                            h.extend(1.0),
                        )
                    })
                    .collect();
                // Lookup animated world matrices per (joint, frame_offset)
                let mut anim_world: HashMap<usize, (&super::model::BoneMotion, Vec<Mat4>)> =
                    HashMap::new();
                for bm in &motions {
                    let mats: Vec<Mat4> = bm.transforms.iter().map(matrix).collect();
                    anim_world.insert(bm.joint, (*bm, mats));
                }
                let bound = engine.bound_action(*arm_obj)?;
                playing.entry(*arm_obj).or_insert(bound);
                if bound.is_some() {
                    engine.bind_action(*arm_obj, None)?;
                }
                let mut batch_channels = Vec::with_capacity(motions.len() * 3);
                for bm in &motions {
                    let Some(bone_name) = bone_names.get(bm.joint) else {
                        continue;
                    };
                    let parent_idx = skin.joints.get(bm.joint).and_then(|j| j.parent);
                    let rest_bone = rest_mats[bm.joint];
                    let rest_parent = parent_idx.map_or(Mat4::IDENTITY, |p| rest_mats[p]);
                    let rest_local = rest_parent.inverse() * rest_bone;
                    let rest_local_inv = rest_local.inverse();

                    let mut locs = Vec::with_capacity(bm.transforms.len());
                    let mut rots = Vec::with_capacity(bm.transforms.len());
                    let mut scls = Vec::with_capacity(bm.transforms.len());
                    let mut prev_q: Option<glam::Quat> = None;
                    for (fi, w_arr) in bm.transforms.iter().enumerate() {
                        let frame = f64::from(bm.first_frame) + fi as f64;
                        let w_mat = matrix(w_arr);
                        let parent_w = parent_idx.map_or(Mat4::IDENTITY, |p| {
                            anim_world
                                .get(&p)
                                .and_then(|(_, pm)| pm.get(fi).copied())
                                .unwrap_or(rest_mats[p])
                        });
                        // Blender pose basis = rest_local^-1 * parent_world^-1 * bone_world
                        let local = parent_w.inverse() * w_mat;
                        let basis = rest_local_inv * local;
                        let (scale, mut quat, trans) = basis.to_scale_rotation_translation();
                        if !quat.is_finite() {
                            quat = glam::Quat::IDENTITY;
                        } else {
                            quat = quat.normalize();
                        }
                        if let Some(pq) = prev_q
                            && quat.dot(pq) < 0.0
                        {
                            quat = -quat;
                        }
                        prev_q = Some(quat);
                        locs.push((frame, trans.to_array().to_vec()));
                        // Blender rotation_quaternion is [w, x, y, z]
                        rots.push((frame, vec![quat.w, quat.x, quat.y, quat.z]));
                        scls.push((frame, scale.to_array().to_vec()));
                    }
                    let escaped = bone_name.replace('"', r#"\""#);
                    batch_channels.push((format!(r#"pose.bones["{escaped}"].location"#), locs));
                    batch_channels.push((
                        format!(r#"pose.bones["{escaped}"].rotation_quaternion"#),
                        rots,
                    ));
                    batch_channels.push((format!(r#"pose.bones["{escaped}"].scale"#), scls));
                }
                if !batch_channels.is_empty() {
                    let _ = engine.keyframes_insert_batch(*arm_obj, &batch_channels);
                }
                if let Some((action, slot)) = engine.bound_action(*arm_obj)? {
                    let label = model
                        .animations
                        .get(anim_idx)
                        .map_or("Animation", String::as_str);
                    let arm_name = name_of(engine, *arm_obj)?;
                    let title = id_name(engine, &format!("{label}_{arm_name}"), "Action");
                    engine.set_json(action, "name", json!(title))?;
                    if anim_idx == 0 {
                        playing.insert(*arm_obj, Some((action, slot)));
                    } else {
                        engine.set_json(action, "use_fake_user", json!(true))?;
                    }
                }
            }
        }

        // Morph target weight animations -> Key datablock key_blocks["<name>"].value FCurves!
        if !model.morph_motions.is_empty() {
            let mut by_anim_mesh: BTreeMap<(usize, usize), Vec<&super::model::MorphMotion>> =
                BTreeMap::new();
            for mm in &model.morph_motions {
                by_anim_mesh
                    .entry((mm.animation, mm.mesh))
                    .or_default()
                    .push(mm);
            }
            for ((anim_idx, mesh_idx), motions) in by_anim_mesh {
                let Some(&mesh_obj) = mesh_objects.get(mesh_idx) else {
                    continue;
                };
                let Some(mesh_data) = engine.ptr(mesh_obj, "data")? else {
                    continue;
                };
                let Some(key_handle) = engine.ptr(mesh_data, "key")? else {
                    continue;
                };
                let bound = engine.bound_action(key_handle)?;
                playing.entry(key_handle).or_insert(bound);
                if bound.is_some() {
                    engine.bind_action(key_handle, None)?;
                }
                let mut morph_channels = Vec::with_capacity(motions.len());
                for mm in &motions {
                    let Some(target) = model
                        .meshes
                        .get(mesh_idx)
                        .and_then(|m| m.morph_targets.get(mm.target))
                    else {
                        continue;
                    };
                    let keys: Vec<(f64, Vec<f32>)> = mm
                        .weights
                        .iter()
                        .enumerate()
                        .map(|(fi, &w)| (f64::from(mm.first_frame) + fi as f64, vec![w]))
                        .collect();
                    let escaped = target.name.replace('"', r#"\""#);
                    morph_channels.push((format!(r#"key_blocks["{escaped}"].value"#), keys));
                }
                if !morph_channels.is_empty() {
                    let _ = engine.keyframes_insert_batch(key_handle, &morph_channels);
                }
                if let Some((action, slot)) = engine.bound_action(key_handle)? {
                    let label = model
                        .animations
                        .get(anim_idx)
                        .map_or("Animation", String::as_str);
                    let mname = name_of(engine, mesh_obj)?;
                    let title = id_name(engine, &format!("{label}_{mname}_Key"), "Action");
                    engine.set_json(action, "name", json!(title))?;
                    if anim_idx == 0 {
                        playing.insert(key_handle, Some((action, slot)));
                    } else {
                        engine.set_json(action, "use_fake_user", json!(true))?;
                    }
                }
            }
        }

        for (object, action) in playing {
            if engine.bound_action(object)? != action {
                engine.bind_action(object, action)?;
            }
        }
        // Pack texture bytes at the very end so earlier armature/mesh/weight/animation
        // edits never copy/re-serialize megabytes of image payloads.
        for (handle, tex_idx) in pending_image_bytes {
            if let Some(tex) = model.textures.get(tex_idx) {
                engine.set_image_packed_bytes(handle, &tex.bytes)?;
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
    }))?)
}
