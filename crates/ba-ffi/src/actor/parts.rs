//! Evaluator output as data-blocks: one object per named mesh or curve set.

use super::*;
use crate::objects::StrandGeometry;
use ba_core::dom::mesh::MeshGeometry;
use ba_core::dom::{MeshAttributeDomain, MeshAttributeType, MeshAttributeValues};
use ba_data_abi::ext::eval_v3::{EvalAttribute, EvalCurves, EvalDomain, EvalMesh, EvalNormals};
use ba_data_abi::scene_graph::{MaterialGraph, shader::Value};
use serde_json::json;

const SUBDIVISION: &str = "Subdivision";

/// Says on an object which part it is. It stays when the object is renamed and goes along
/// with every copy.
pub(super) const PART_KEY: &str = "ba_actor_part";

fn mark(part: &Part) -> Vec<u8> {
    let kind = match part.kind {
        PartKind::Mesh => "mesh:",
        PartKind::Curves => "curves:",
    };
    [kind.as_bytes(), part.name.as_bytes()].concat()
}

/// A name without the number that sets a copy apart.
fn stem(name: &str) -> &str {
    match name.rsplit_once('.') {
        Some((stem, number)) if number.len() > 2 && number.bytes().all(|b| b.is_ascii_digit()) => stem,
        _ => name,
    }
}

/// The address of the object of every part of an actor.
///
/// A part belongs to the actor that is its parent, and its mark says which part it is. The
/// name in the binding is no proof: a copied or appended actor still has the names of the
/// first one. It decides between several of the same mark, and finds the parts in files from
/// before there were marks. A part that got another parent is still its actor's; of several
/// actors with its name that is the first in the document, as a copy comes later.
pub(super) fn resolve(blend: &ba_data_abi::blend::Blend<'_>, actor: u64, binding: &Binding) -> Vec<Option<u64>> {
    let mut best: Vec<Option<(u32, u64)>> = vec![None; binding.parts.len()];
    if binding.parts.is_empty() {
        return Vec::new();
    }
    let marks: Vec<_> = binding.parts.iter().map(mark).collect();
    for object in blend.ids("OB") {
        let (name, parent) = (object.id_name(), object.ptr("parent"));
        let child = parent == actor;
        if !child && !binding.parts.iter().any(|part| part.object == name) {
            continue;
        }
        let kind = match object.follow("data").map(|data| data.ty()) {
            Some("Mesh") => PartKind::Mesh,
            Some("Curves") => PartKind::Curves,
            _ => continue,
        };
        if !child && !stray(blend, actor, parent, name) {
            continue;
        }
        let marked = id_bytes(object, PART_KEY);
        let rank = |i: usize| {
            let part = &binding.parts[i];
            let named = part.object == name;
            match &marked {
                _ if part.kind != kind => None,
                Some(marked) if *marked != marks[i] => None,
                _ if !child => named.then_some(4),
                Some(_) => Some(u32::from(!named)),
                None if named => Some(2),
                None => (stem(&part.object) == stem(name)).then_some(3),
            }
        };
        let found = (0..best.len())
            .filter_map(|i| Some((rank(i)?, i)))
            .filter(|&(rank, i)| best[i].is_none_or(|(held, _)| rank < held))
            .min();
        if let Some((rank, i)) = found {
            best[i] = Some((rank, object.old()));
        }
    }
    best.into_iter().map(|held| Some(held?.1)).collect()
}

pub(super) fn is_marked(object: ba_data_abi::blend::Value<'_>) -> bool {
    id_bytes(object, PART_KEY).is_some()
}

/// Whether an object with another parent than its actor still is that actor's.
fn stray(blend: &ba_data_abi::blend::Blend<'_>, actor: u64, parent: u64, name: &str) -> bool {
    if blend.get(parent).is_some_and(|parent| frame_data::binding(parent).is_some()) {
        return false;
    }
    let first = blend.ids("OB").find(|object| {
        frame_data::binding(*object)
            .and_then(|bytes| Binding::decode(bytes).ok())
            .is_some_and(|binding| binding.parts.iter().any(|part| part.object == name))
    });
    first.is_some_and(|first| first.old() == actor)
}

/// The object and data of every part of an actor that is there.
pub(super) fn find(engine: &NativeEngine, actor: Handle, binding: &Binding) -> Vec<Option<(Handle, Handle)>> {
    let objects = resolve(engine.document(), actor.old(), binding);
    if objects.iter().all(Option::is_none) {
        return vec![None; objects.len()];
    }
    let handles = engine.items(Kind::Object);
    objects
        .into_iter()
        .map(|old| {
            let object = *handles.iter().find(|handle| Some(handle.old()) == old)?;
            Some((object, engine.ptr(object, "data").ok()??))
        })
        .collect()
}

pub(super) fn remove(engine: &mut NativeEngine, (object, data): (Handle, Handle)) -> DomResult<()> {
    let worn = engine.material_slots(data)?.into_iter().flatten().collect();
    engine.remove_object_unlinking(object)?;
    remove_unused(engine, data)?;
    drop_looks(engine, worn)
}

fn set_mark(engine: &mut NativeEngine, object: Handle, part: &Part) -> DomResult<()> {
    let mark = mark(part);
    if id_bytes(engine.value(object)?, PART_KEY).as_ref() == Some(&mark) {
        return Ok(());
    }
    engine.idprop_set_bytes(object, PART_KEY, &mark)
}

/// The object is no longer a part.
pub(super) fn release(engine: &mut NativeEngine, object: Handle) -> DomResult<()> {
    if engine.idprop_keys(object)?.iter().any(|key| key == PART_KEY) {
        engine.idprop_remove(object, PART_KEY)?;
    }
    Ok(())
}

fn is_linked(engine: &NativeEngine, handle: Handle) -> DomResult<bool> {
    Ok(engine.value(handle)?.ptr("id.lib") != 0)
}

/// Data that another object uses as well, or that comes from a linked library, stays theirs.
fn own_data(engine: &mut NativeEngine, object: Handle, data: Handle) -> DomResult<Handle> {
    if engine.get_json(data, "users")?.as_i64() <= Some(1) && !is_linked(engine, data)? {
        return Ok(data);
    }
    let copy = engine.copy_id(data)?;
    engine.set_ptr(object, "data", Some(copy))?;
    Ok(copy)
}

/// The part's own plain material, if it still has one that nothing else uses.
fn own_material(engine: &NativeEngine, object: Handle, data: Handle) -> DomResult<Option<Handle>> {
    if engine.get_json(data, "users")?.as_i64() > Some(1) || is_linked(engine, data)? {
        return Ok(None);
    }
    let name = engine.value(object)?.id_name().to_owned();
    for material in engine.material_slots(data)?.into_iter().flatten() {
        if is_linked(engine, material)? {
            continue;
        }
        let own = engine.value(material)?.id_name() == name
            || engine.idprop_keys(material)?.iter().any(|key| key == PART_KEY);
        if own && engine.get_json(material, "users")?.as_i64() <= Some(1) {
            return Ok(Some(material));
        }
    }
    Ok(None)
}

fn remove_unused(engine: &mut NativeEngine, data: Handle) -> DomResult<()> {
    if !is_linked(engine, data)? && engine.get_json(data, "users")? == 0 {
        engine.remove(data)?;
    }
    Ok(())
}

/// Give a part's object new data in place of the old. The object stays, and with it all
/// that belongs to it or points at it: collections, parents, constraints, light links.
fn replace_data(engine: &mut NativeEngine, object: Handle, old: Handle, new: Handle) -> DomResult<()> {
    let name = engine.get_json(old, "name")?;
    engine.set_ptr(object, "data", Some(new))?;
    remove_unused(engine, old)?;
    engine.set_json(new, "name", name)
}

/// Pass on whether the evaluator hides a part, but only when that changes: in between it is
/// up to the scene. When the actor itself is hiding this part, keep it hidden.
fn hide(
    engine: &mut NativeEngine,
    object: Handle,
    held: Option<&Part>,
    hidden: bool,
    suppressed_by_actor: bool,
) -> DomResult<()> {
    if held.and_then(|part| part.hidden) == Some(hidden) {
        return Ok(());
    }
    if suppressed_by_actor && !hidden {
        return Ok(());
    }
    engine.set_json(object, "hide_render", json!(hidden))
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn linear(byte: u8) -> f32 {
    let c = f32::from(byte) / 255.;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Says on a material or image that the setup of an actor made it.
const MADE_KEY: &str = "ba_actor_made";

/// The materials and images of the document.
pub(super) fn looks(engine: &NativeEngine) -> HashSet<Handle> {
    let materials = engine.items(Kind::Material);
    materials.into_iter().chain(engine.items(Kind::Image)).collect()
}

/// Remember what a setup made, everything that was not there before.
pub(super) fn claim(engine: &mut NativeEngine, before: &HashSet<Handle>) -> DomResult<()> {
    for made in looks(engine).difference(before) {
        engine.idprop_set_bytes(*made, MADE_KEY, &[1])?;
    }
    Ok(())
}

fn made(engine: &NativeEngine, look: Handle) -> DomResult<bool> {
    let keys = engine.idprop_keys(look)?;
    Ok(keys.iter().any(|key| key == MADE_KEY || key == PART_KEY))
}

/// Remove the materials a part no longer wears, with their images, as far as actors made
/// them and nothing else uses them.
fn drop_looks(engine: &mut NativeEngine, worn: Vec<Handle>) -> DomResult<()> {
    for material in worn {
        // Several parts may have worn it.
        if engine.kind(material).is_err()
            || is_linked(engine, material)?
            || engine.get_json(material, "users")? != 0
            || !made(engine, material)?
        {
            continue;
        }
        let mut images = Vec::new();
        if let Some(tree) = engine.node_tree(material)? {
            for node in engine.nodes(tree)? {
                if let Some(id) = engine.ptr(node, "id")?
                    && engine.kind(id)? == Kind::Image
                    && !images.contains(&id)
                {
                    images.push(id);
                }
            }
        }
        engine.remove(material)?;
        for image in images {
            if !is_linked(engine, image)?
                && engine.get_json(image, "users")? == 0
                && made(engine, image)?
            {
                engine.remove(image)?;
            }
        }
    }
    Ok(())
}

/// Whether the parts name a material that the document has not got.
pub(super) fn lacks_materials(engine: &NativeEngine, output: &EvalOutput) -> bool {
    let meshes = output.meshes.iter().flat_map(|mesh| &mesh.materials);
    let names = meshes.chain(output.curves.iter().map(|curves| &curves.material));
    let wanted: HashSet<&String> = names.filter(|name| !name.is_empty()).collect();
    (wanted.into_iter()).any(|name| engine.find(Kind::Material, name).is_err())
}

/// A named material, or the part's own plain one when it names none.
fn material(
    engine: &mut NativeEngine,
    object: &str,
    own: Option<Handle>,
    name: &str,
    color: [u8; 4],
    roughness: f32,
    metallic: f32,
) -> DomResult<Handle> {
    if !name.is_empty() {
        return engine.find(Kind::Material, name).map_err(|_| {
            fail(format!(
                "'{object}' uses material '{name}', which does not exist: create it in the actor's setup"
            ))
        });
    }
    let handle = match own {
        Some(handle) => handle,
        None => {
            let handle = engine.create(Kind::Material, object)?;
            engine.idprop_set_bytes(handle, PART_KEY, object.as_bytes())?;
            handle
        }
    };
    let mut graph = MaterialGraph::principled([linear(color[0]), linear(color[1]), linear(color[2])]);
    if let Some(node) = graph.nodes.get_mut(&1) {
        node.params.insert("roughness", Value::F32(roughness.clamp(0., 1.)));
        node.params.insert("metallic", Value::F32(metallic.clamp(0., 1.)));
        if color[3] < 255 {
            node.params
                .insert("alpha", Value::F32(f32::from(color[3]) / 255.));
        }
    }
    engine::shader_ops::install_material_graph(engine, handle, &graph, None).map_err(failure)?;
    Ok(handle)
}

fn bind_materials(engine: &mut NativeEngine, data: Handle, materials: &[Handle]) -> DomResult<()> {
    let current: Vec<_> = engine.material_slots(data)?;
    if current.len() == materials.len()
        && current
            .iter()
            .zip(materials)
            .all(|(slot, wanted)| slot.as_ref() == Some(wanted))
    {
        return Ok(());
    }
    engine.clear_materials(data)?;
    for &material in materials {
        engine.append_material(data, material)?;
    }
    Ok(())
}

fn extras(settings: &[&[u8]], attributes: &[EvalAttribute]) -> u64 {
    let values: Vec<Vec<u8>> = attributes
        .iter()
        .flat_map(|a| {
            [
                a.name.clone().into_bytes(),
                vec![a.domain as u8, a.components],
                float_bytes(&a.values),
            ]
        })
        .collect();
    let all: Vec<&[u8]> = settings
        .iter()
        .copied()
        .chain(values.iter().map(Vec::as_slice))
        .collect();
    digest(&all)
}

fn write_mesh_attribute(engine: &mut NativeEngine, mesh: Handle, a: &EvalAttribute) -> DomResult<()> {
    let domain = match a.domain {
        EvalDomain::Point => MeshAttributeDomain::Point,
        EvalDomain::Corner => MeshAttributeDomain::Corner,
        EvalDomain::Face => MeshAttributeDomain::Face,
        EvalDomain::Strand => return Err(fail("a mesh attribute cannot be per strand")),
    };
    let ty = match a.components {
        1 => MeshAttributeType::Float,
        2 => MeshAttributeType::Float2,
        3 => MeshAttributeType::FloatVector,
        _ => MeshAttributeType::FloatColor,
    };
    if a.name == "position" || a.name == "custom_normal" || a.name.starts_with('.') {
        return Err(fail(format!("attribute name '{}' is reserved", a.name)));
    }
    engine.mesh_attribute_set(
        mesh,
        &a.name,
        domain,
        ty,
        MeshAttributeValues::Floats(&a.values),
    )
}

fn write_normals(
    engine: &mut NativeEngine,
    mesh: Handle,
    normals: Option<&EvalNormals>,
) -> DomResult<()> {
    const NAME: &str = "custom_normal";
    match normals {
        Some(normals) => {
            let (domain, values) = match normals {
                EvalNormals::Point(v) => (MeshAttributeDomain::Point, v),
                EvalNormals::Corner(v) => (MeshAttributeDomain::Corner, v),
            };
            engine.mesh_attribute_set(
                mesh,
                NAME,
                domain,
                MeshAttributeType::FloatVector,
                MeshAttributeValues::Floats(values.as_flattened()),
            )
        }
        None if engine.mesh_attributes(mesh)?.iter().any(|a| a.name == NAME) => {
            engine.mesh_attribute_remove(mesh, NAME)
        }
        None => Ok(()),
    }
}

fn mesh_geometry(mesh: &EvalMesh) -> DomResult<MeshGeometry> {
    let topology = mesh.topology.as_ref().expect("checked by the caller");
    let overflow = |_| fail(format!("mesh '{}' is too large", mesh.name));
    let mut face_offsets = Vec::with_capacity(topology.face_sizes.len() + 1);
    let mut end = 0i32;
    face_offsets.push(0);
    for &size in &topology.face_sizes {
        end = end
            .checked_add(i32::from(size))
            .ok_or_else(|| fail(format!("mesh '{}' is too large", mesh.name)))?;
        face_offsets.push(end);
    }
    Ok(MeshGeometry {
        positions: mesh.positions.clone(),
        edges: Vec::new(),
        face_offsets,
        corner_verts: topology
            .corner_verts
            .iter()
            .map(|&v| i32::try_from(v).map_err(overflow))
            .collect::<DomResult<_>>()?,
        uvs: Vec::new(),
        material_indices: topology
            .face_slots
            .iter()
            .map(|&s| i32::try_from(s).map_err(overflow))
            .collect::<DomResult<_>>()?,
        sharp_face: vec![mesh.flat; topology.face_sizes.len()],
        sharp_edge: Vec::new(),
    })
}

/// The name of a part's object, or the one it is to get.
fn label(engine: &NativeEngine, object: Option<Handle>, prefix: &str, part: &str) -> DomResult<String> {
    match object {
        Some(object) => Ok(engine.value(object)?.id_name().to_owned()),
        None => Ok(format!("{prefix}.{part}")),
    }
}

/// Create the part's object under the actor, reusing a free name.
fn attach(engine: &mut NativeEngine, entity: Handle, name: &str, data: Handle) -> DomResult<Handle> {
    let object = engine.create_object(name, Some(data))?;
    engine.set_ptr(object, "parent", Some(entity))?;
    Ok(object)
}

fn subdivide(engine: &mut NativeEngine, object: Handle, viewport: u32, render: u32) -> DomResult<()> {
    let existing = engine
        .collection_items(object, "modifiers")?
        .into_iter()
        .find(|&m| engine.value(m).is_ok_and(|v| v.string("modifier.name") == SUBDIVISION || v.string("name") == SUBDIVISION));
    if viewport == 0 && render == 0 {
        if let Some(modifier) = existing {
            engine.remove_modifier(object, modifier)?;
        }
        return Ok(());
    }
    let modifier = match existing {
        Some(modifier) => modifier,
        None => engine.create_modifier(object, "SUBSURF", SUBDIVISION)?,
    };
    engine.set_json(modifier, "levels", json!(viewport))?;
    engine.set_json(modifier, "render_levels", json!(render))
}

/// One slot per named material, or the part's own when it names none.
fn bind_mesh_materials(
    engine: &mut NativeEngine,
    data: Handle,
    object: &str,
    own: Option<Handle>,
    mesh: &EvalMesh,
) -> DomResult<()> {
    let unnamed = [String::new()];
    let names = if mesh.materials.is_empty() {
        &unnamed[..]
    } else {
        &mesh.materials
    };
    let materials = names
        .iter()
        .map(|name| {
            let (roughness, metallic) = (mesh.roughness, mesh.metallic);
            material(engine, object, own, name, mesh.color_rgba, roughness, metallic)
        })
        .collect::<DomResult<Vec<_>>>()?;
    bind_materials(engine, data, &materials)
}

fn look_changed(held: Option<&Part>, look: u64, settings: u64) -> bool {
    match held {
        None => true,
        Some(part) => match part.look {
            Some(prev) => prev != look,
            None => part.extras != settings,
        },
    }
}

fn apply_mesh(
    engine: &mut NativeEngine,
    entity: Handle,
    prefix: &str,
    held: Option<(&Part, (Handle, Handle))>,
    mesh: &EvalMesh,
    suppressed_by_actor: bool,
) -> DomResult<(Part, Handle)> {
    let points = u32::try_from(mesh.positions.len())
        .map_err(|_| fail(format!("mesh '{}' is too large", mesh.name)))?;
    let resident = held.filter(|(part, _)| {
        part.topology != 0 && part.topology == mesh.topology_hash && part.points == points
    });
    if resident.is_none() && mesh.topology.is_none() {
        return Err(fail(format!(
            "mesh '{}' omits a topology the host does not hold",
            mesh.name
        )));
    }
    let own = match held {
        Some((_, (object, data))) => own_material(engine, object, data)?,
        None => None,
    };
    let held = match held {
        Some((part, (object, data))) => Some((part, (object, own_data(engine, object, data)?))),
        None => None,
    };
    let resident = resident.and(held);
    let name = label(engine, held.map(|(_, (object, _))| object), prefix, &mesh.name)?;
    let slots = mesh.materials.join("\0");
    let look = digest(&[
        slots.as_bytes(),
        &mesh.color_rgba,
        &float_bytes(&[mesh.roughness, mesh.metallic]),
    ])
    .max(1);
    let settings = extras(
        &[
            &[u8::from(mesh.hidden)],
            &mesh.subdiv_viewport.to_le_bytes(),
            &mesh.subdiv_render.to_le_bytes(),
        ],
        &mesh.attributes,
    );
    let rebind_look = look_changed(held.map(|(part, _)| part), look, settings);
    let (object, data) = match (resident, held) {
        (Some((_, (object, data))), _) => {
            engine.foreach_set_floats(data, "vertices", "co", mesh.positions.as_flattened())?;
            (object, data)
        }
        (None, held) => {
            let data = match held {
                Some((_, (_, data))) => data,
                None => engine.create(Kind::Mesh, &name)?,
            };
            // Faces may only name slots that exist.
            let topology = mesh.topology.as_ref().expect("checked above");
            let max_slot = topology.face_slots.iter().copied().max().map(|s| s as usize);
            let slots_ok = !rebind_look
                && held.is_some()
                && max_slot.is_none_or(|m| engine.material_slots(data).is_ok_and(|s| m < s.len()));
            if !slots_ok {
                bind_mesh_materials(engine, data, &name, own, mesh)?;
            }
            engine.mesh_replace_dropping_attrs(data, &mesh_geometry(mesh)?)?;
            for (layer, uv) in &topology.uv_layers {
                engine.mesh_attribute_set(
                    data,
                    layer,
                    MeshAttributeDomain::Corner,
                    MeshAttributeType::Float2,
                    MeshAttributeValues::Floats(uv.as_flattened()),
                )?;
            }
            let object = match held {
                Some((_, (object, _))) => object,
                None => attach(engine, entity, &name, data)?,
            };
            (object, data)
        }
    };
    write_normals(engine, data, mesh.normals.as_ref())?;
    let object_name = engine.value(object)?.id_name().to_owned();
    if resident.is_none_or(|(part, _)| part.extras != settings) {
        for attribute in &mesh.attributes {
            write_mesh_attribute(engine, data, attribute)?;
        }
        hide(
            engine,
            object,
            held.map(|(part, _)| part),
            mesh.hidden,
            suppressed_by_actor,
        )?;
        subdivide(engine, object, mesh.subdiv_viewport, mesh.subdiv_render)?;
    }
    if resident.is_some() && rebind_look {
        bind_mesh_materials(engine, data, &object_name, own, mesh)?;
    }
    let part = Part {
        name: mesh.name.clone(),
        object: object_name,
        kind: PartKind::Mesh,
        points,
        topology: mesh.topology_hash,
        extras: settings,
        hidden: Some(mesh.hidden),
        look: Some(look),
    };
    Ok((part, object))
}

fn apply_curves(
    engine: &mut NativeEngine,
    entity: Handle,
    prefix: &str,
    held: Option<(&Part, (Handle, Handle))>,
    curves: &EvalCurves,
    suppressed_by_actor: bool,
) -> DomResult<(Part, Handle)> {
    let points = u32::try_from(curves.positions.len())
        .map_err(|_| fail(format!("curves '{}' are too large", curves.name)))?;
    let resident = held.filter(|(part, _)| {
        part.topology != 0 && part.topology == curves.topology_hash && part.points == points
    });
    let own = match held {
        Some((_, (object, data))) => own_material(engine, object, data)?,
        None => None,
    };
    let resident = match resident {
        Some((part, (object, data))) => Some((part, (object, own_data(engine, object, data)?))),
        None => None,
    };
    let name = label(engine, held.map(|(_, (object, _))| object), prefix, &curves.name)?;
    let look = digest(&[
        curves.material.as_bytes(),
        &curves.color_rgba,
        &float_bytes(&[curves.roughness]),
    ])
    .max(1);
    let settings = extras(&[&[u8::from(curves.hidden)]], &curves.attributes);
    let rebind_look = look_changed(held.map(|(part, _)| part), look, settings);
    let inherited_materials: Option<Vec<Handle>> = if resident.is_none()
        && !rebind_look
        && let Some((_, (_, old))) = held
    {
        let existing: Vec<Handle> = engine
            .material_slots(old)?
            .into_iter()
            .flatten()
            .collect();
        (!existing.is_empty()).then_some(existing)
    } else {
        None
    };
    let (object, data) = if let Some((_, (object, data))) = resident {
        engine::curve_ops::write_points(engine, data, &curves.positions, curves.radii.as_deref())
            .map_err(failure)?;
        (object, data)
    } else {
        let (Some(topology), Some(radii)) = (&curves.topology, &curves.radii) else {
            return Err(fail(format!(
                "curves '{}' omit a topology the host does not hold",
                curves.name
            )));
        };
        // A changed layout starts from a clean data-block: old attributes have
        // the wrong length.
        let geometry = StrandGeometry::new(
            &curves.positions,
            radii,
            &topology.offsets,
            topology.surface_uv.as_deref(),
        )
        .map_err(failure)?;
        let data = engine.create(Kind::Curves, &name)?;
        engine::curve_ops::write_geometry(engine, data, &geometry).map_err(failure)?;
        if let Some(existing) = &inherited_materials {
            bind_materials(engine, data, existing)?;
        }
        let object = match held {
            Some((_, (object, old))) => {
                replace_data(engine, object, old, data)?;
                object
            }
            None => attach(engine, entity, &name, data)?,
        };
        (object, data)
    };
    let object_name = engine.value(object)?.id_name().to_owned();
    if resident.is_none_or(|(part, _)| part.extras != settings) {
        for a in &curves.attributes {
            let domain = match a.domain {
                EvalDomain::Point => "POINT",
                EvalDomain::Strand => "CURVE",
                EvalDomain::Corner | EvalDomain::Face => {
                    return Err(fail("a strand attribute is per point or per strand"));
                }
            };
            crate::objects::check_strand_attribute(&a.name, usize::from(a.components), &a.values)
                .map_err(failure)?;
            engine.curves_attribute_set_floats(
                data,
                &a.name,
                domain,
                usize::from(a.components),
                &a.values,
            )?;
        }
        hide(
            engine,
            object,
            held.map(|(part, _)| part),
            curves.hidden,
            suppressed_by_actor,
        )?;
    }
    if rebind_look || (resident.is_none() && inherited_materials.is_none()) {
        let bound = material(
            engine,
            &object_name,
            own,
            &curves.material,
            curves.color_rgba,
            curves.roughness,
            0.,
        )?;
        bind_materials(engine, data, &[bound])?;
    }
    let part = Part {
        name: curves.name.clone(),
        object: object_name,
        kind: PartKind::Curves,
        points,
        topology: curves.topology_hash,
        extras: settings,
        hidden: Some(curves.hidden),
        look: Some(look),
    };
    Ok((part, object))
}

pub(super) fn apply(
    engine: &mut NativeEngine,
    entity: Handle,
    prefix: &str,
    binding: &mut Binding,
    output: &EvalOutput,
) -> DomResult<()> {
    // Drop deletion notes once the evaluator stops sending a part of that name.
    binding.deleted.retain(|(name, kind)| match kind {
        PartKind::Mesh => output.meshes.iter().any(|m| &m.name == name),
        PartKind::Curves => output.curves.iter().any(|c| &c.name == name),
    });
    let actor_hidden_now = object_is_hidden(engine, entity)?;
    let objects = find(engine, entity, binding);
    let mut worn = Vec::new();
    for &(_, data) in objects.iter().flatten() {
        worn.extend(engine.material_slots(data)?.into_iter().flatten());
    }
    let old = std::mem::take(&mut binding.parts);
    let mut held: Vec<_> = (old.iter().zip(objects))
        .filter_map(|(part, object)| Some((part, object?)))
        .collect();
    let mut take = |name: &str, kind: PartKind| {
        let at = held.iter().position(|(p, _)| p.name == name && p.kind == kind)?;
        Some(held.remove(at))
    };
    let mut parts = Vec::with_capacity(output.meshes.len() + output.curves.len());
    for mesh in &output.meshes {
        if binding
            .deleted
            .iter()
            .any(|(name, kind)| name == &mesh.name && *kind == PartKind::Mesh)
        {
            continue;
        }
        let held = take(&mesh.name, PartKind::Mesh);
        let is_new = held.is_none();
        let suppressed = actor_hidden_now
            && binding
                .actor_hidden
                .iter()
                .any(|(name, kind)| name == &mesh.name && *kind == PartKind::Mesh);
        let (part, object) = apply_mesh(engine, entity, prefix, held, mesh, suppressed)?;
        if is_new && actor_hidden_now && !mesh.hidden {
            set_hide_flags(engine, object, true)?;
            let key = (part.name.clone(), part.kind);
            if !binding.actor_hidden.contains(&key) {
                binding.actor_hidden.push(key);
            }
        }
        set_mark(engine, object, &part)?;
        parts.push(part);
    }
    for curves in &output.curves {
        if binding
            .deleted
            .iter()
            .any(|(name, kind)| name == &curves.name && *kind == PartKind::Curves)
        {
            continue;
        }
        let held = take(&curves.name, PartKind::Curves);
        let is_new = held.is_none();
        let suppressed = actor_hidden_now
            && binding
                .actor_hidden
                .iter()
                .any(|(name, kind)| name == &curves.name && *kind == PartKind::Curves);
        let (part, object) = apply_curves(engine, entity, prefix, held, curves, suppressed)?;
        if is_new && actor_hidden_now && !curves.hidden {
            set_hide_flags(engine, object, true)?;
            let key = (part.name.clone(), part.kind);
            if !binding.actor_hidden.contains(&key) {
                binding.actor_hidden.push(key);
            }
        }
        set_mark(engine, object, &part)?;
        parts.push(part);
    }
    for (_, object) in held {
        remove(engine, object)?;
    }
    binding.actor_hidden.retain(|(name, kind)| {
        parts.iter().any(|p| &p.name == name && p.kind == *kind)
    });
    binding.parts = parts;
    drop_looks(engine, worn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_data_abi::ext::eval_v3::{EvalCurvesTopology, EvalMeshTopology};

    /// A fan of `n` triangles and `n` strands of two points.
    fn output(n: u32, hidden: bool, roughness: f32) -> EvalOutput {
        let corner = |i: u32| [i as f32, 1.0, 0.0];
        EvalOutput {
            meshes: vec![EvalMesh {
                name: "Skin".into(),
                topology_hash: u64::from(n),
                flat: false,
                hidden,
                collider: false,
                color_rgba: [255; 4],
                roughness,
                metallic: 0.0,
                subdiv_viewport: 0,
                subdiv_render: 0,
                materials: Vec::new(),
                positions: std::iter::once([0.0; 3]).chain((0..=n).map(corner)).collect(),
                normals: None,
                topology: Some(EvalMeshTopology {
                    face_sizes: vec![3; n as usize],
                    corner_verts: (0..n).flat_map(|i| [0, i + 2, i + 1]).collect(),
                    face_slots: vec![0; n as usize],
                    uv_layers: Vec::new(),
                    kept: None,
                }),
                attributes: Vec::new(),
                sim: None,
                link: None,
                bind: None,
                collider_info: None,
                solid: None,
            }],
            curves: vec![EvalCurves {
                name: "Fibre".into(),
                topology_hash: u64::from(n),
                hidden,
                color_rgba: [255; 4],
                roughness,
                material: String::new(),
                positions: (0..2 * n).map(corner).collect(),
                radii: Some(vec![0.01; 2 * n as usize]),
                topology: Some(EvalCurvesTopology {
                    offsets: (0..=n).map(|i| 2 * i).collect(),
                    surface_uv: None,
                }),
                attributes: Vec::new(),
                sim: None,
                link: None,
            }],
            ..EvalOutput::default()
        }
    }

    /// A part that gets another layout is still the same object: what belongs to it and
    /// what points at it stays, and so does what the scene decided about it.
    #[test]
    fn a_part_keeps_its_object_when_its_layout_changes() -> DomResult<()> {
        let mut engine = NativeEngine::new()?;
        let entity = engine.create_object("Actor", None)?;
        let mut binding = Binding::default();
        apply(&mut engine, entity, "Actor", &mut binding, &output(3, false, 0.5))?;

        let lamp = engine.create(Kind::Light, "Lamp")?;
        let lamp = engine.create_object("Lamp", Some(lamp))?;
        let set = engine.create(Kind::Collection, "Set")?;
        engine.set_ptr(lamp, "receiver_collection", Some(set))?;
        let parts = ["Actor.Skin", "Actor.Fibre"];
        let mut bound = Vec::new();
        for name in parts {
            let object = engine.find(Kind::Object, name)?;
            engine.link_object(set, object)?;
            let child = engine.create_object(&format!("{name}.Child"), None)?;
            engine.set_ptr(child, "parent", Some(object))?;
            let follow = engine.create_constraint(child, "COPY_LOCATION", "Follow")?;
            engine.set_ptr(follow, "target", Some(object))?;
            let own = engine.create_constraint(object, "COPY_ROTATION", "Turn")?;
            engine.set_ptr(own, "target", Some(lamp))?;
            engine.set_vec(object, "location", &[1.0, 2.0, 3.0])?;
            engine.set_bool(object, "visible_camera", false)?;
            engine.set_bool(object, "hide_render", true)?;
            engine.idprop_set(object, "note", json!("mine"))?;
            bound.push((name, object, child, follow, own));
        }
        let blocks = |engine: &NativeEngine| {
            ["OB", "ME", "CV", "MA"].map(|code| engine.document().ids(code).count())
        };
        let before = blocks(&engine);

        // Another layout, then other settings as well.
        for (n, roughness) in [(5, 0.5), (4, 0.2)] {
            apply(&mut engine, entity, "Actor", &mut binding, &output(n, false, roughness))?;
            assert_eq!(blocks(&engine), before);
            for &(name, object, child, follow, own) in &bound {
                assert_eq!(engine.find(Kind::Object, name)?, object);
                let data = engine.ptr(object, "data")?.unwrap();
                assert_eq!(engine.get_json(data, "name")?, json!(name));
                assert_eq!(engine.ptr(object, "parent")?, Some(entity));
                assert_eq!(engine.ptr(child, "parent")?, Some(object));
                assert_eq!(engine.ptr(follow, "target")?, Some(object));
                assert_eq!(engine.ptr(own, "target")?, Some(lamp));
                assert_eq!(engine.get_json(object, "location")?, json!([1.0, 2.0, 3.0]));
                assert_eq!(engine.get_json(object, "visible_camera")?, json!(false));
                assert_eq!(engine.get_json(object, "hide_render")?, json!(true));
                assert_eq!(engine.idprop_get(object, "note")?, json!("mine"));
                assert!(engine.collection_items(set, "objects")?.contains(&object));
            }
            let fibre = engine.ptr(bound[1].1, "data")?.unwrap();
            assert_eq!(engine.curves_point_count(fibre)?, 2 * n as usize);
        }
        assert_eq!(engine.ptr(lamp, "receiver_collection")?, Some(set));

        // When the evaluator itself changes its mind, that counts.
        for hidden in [true, false] {
            apply(&mut engine, entity, "Actor", &mut binding, &output(4, hidden, 0.2))?;
            for &(_, object, ..) in &bound {
                assert_eq!(engine.get_json(object, "hide_render")?, json!(hidden));
            }
        }
        Ok(())
    }

    /// Data somebody else uses too is left to them.
    #[test]
    fn shared_strands_outlive_a_new_layout() -> DomResult<()> {
        let mut engine = NativeEngine::new()?;
        let entity = engine.create_object("Actor", None)?;
        let mut binding = Binding::default();
        apply(&mut engine, entity, "Actor", &mut binding, &output(3, false, 0.5))?;
        let object = engine.find(Kind::Object, "Actor.Fibre")?;
        let data = engine.ptr(object, "data")?.unwrap();
        let twin = engine.create_object("Twin", Some(data))?;
        apply(&mut engine, entity, "Actor", &mut binding, &output(5, false, 0.5))?;
        assert_eq!(engine.ptr(twin, "data")?, Some(data));
        assert_eq!(engine.curves_point_count(data)?, 6);
        assert_ne!(engine.ptr(object, "data")?, Some(data));
        Ok(())
    }

    /// A look that no part wears any more goes, with its images. What the author made, what
    /// something else uses and what is still worn stays.
    #[test]
    fn actors_drop_the_looks_they_made() -> DomResult<()> {
        let mut engine = NativeEngine::new()?;
        let entity = engine.create_object("Actor", None)?;
        let look = |engine: &mut NativeEngine, name: &str, images: &[&str]| -> DomResult<()> {
            let material = engine.create(Kind::Material, name)?;
            let tree = engine.node_tree(material)?.unwrap();
            for image in images {
                let image = match engine.find(Kind::Image, image) {
                    Ok(image) => image,
                    Err(_) => engine.create(Kind::Image, image)?,
                };
                let node = engine.create_node(tree, "ShaderNodeTexImage", "Image")?;
                engine.set_ptr(node, "id", Some(image))?;
            }
            Ok(())
        };
        look(&mut engine, "Mine", &["Scan"])?;
        let before = looks(&engine);
        for (name, images) in [("Day", ["Pores", "Sun"]), ("Night", ["Pores", "Moon"]), ("Lent", ["Pores", "Rain"])] {
            look(&mut engine, name, &images)?;
        }
        claim(&mut engine, &before)?;
        let lent = engine.find(Kind::Material, "Lent")?;
        let prop = engine.create(Kind::Mesh, "Prop")?;
        engine.append_material(prop, lent)?;

        let names = |engine: &NativeEngine, kind| -> DomResult<Vec<String>> {
            let items = engine.items(kind).into_iter();
            let mut names: Vec<_> = items
                .map(|item| Ok(engine.value(item)?.id_name().to_owned()))
                .collect::<DomResult<_>>()?;
            names.sort();
            Ok(names)
        };
        let mut binding = Binding::default();
        // Every look in turn, and at last the part's own plain one.
        for (worn, materials, images) in [
            ("Mine", &["Actor.Fibre", "Day", "Lent", "Mine", "Night"][..], &["Moon", "Pores", "Rain", "Scan", "Sun"][..]),
            ("Day", &["Actor.Fibre", "Day", "Lent", "Mine", "Night"], &["Moon", "Pores", "Rain", "Scan", "Sun"]),
            ("Lent", &["Actor.Fibre", "Lent", "Mine", "Night"], &["Moon", "Pores", "Rain", "Scan"]),
            ("Night", &["Actor.Fibre", "Lent", "Mine", "Night"], &["Moon", "Pores", "Rain", "Scan"]),
            ("", &["Actor.Fibre", "Actor.Skin", "Lent", "Mine"], &["Pores", "Rain", "Scan"]),
            ("Mine", &["Actor.Fibre", "Lent", "Mine"], &["Pores", "Rain", "Scan"]),
        ] {
            let mut output = output(3, false, 0.5);
            output.meshes[0].materials = match worn {
                "" => Vec::new(),
                worn => vec![worn.to_owned()],
            };
            apply(&mut engine, entity, "Actor", &mut binding, &output)?;
            assert_eq!(names(&engine, Kind::Material)?, materials, "wearing '{worn}'");
            assert_eq!(names(&engine, Kind::Image)?, images, "wearing '{worn}'");
        }
        let empty = EvalOutput::default();
        apply(&mut engine, entity, "Actor", &mut binding, &empty)?;
        assert_eq!(names(&engine, Kind::Material)?, ["Lent", "Mine"]);
        Ok(())
    }

    /// A1: a part whose attributes change every frame keeps a foreign material across frames
    /// and save/reopen, while an actor look change still takes effect and persists.
    #[test]
    fn foreign_material_survives_changing_attributes_and_reopen() -> DomResult<()> {
        let mut engine = NativeEngine::new()?;
        let entity = engine.create_object("Actor", None)?;
        let foreign = engine.create(Kind::Material, "ForeignRed")?;
        let actor_a = engine.create(Kind::Material, "ActorA")?;
        let actor_b = engine.create(Kind::Material, "ActorB")?;
        let mut binding = Binding::default();

        let frame_output = |frame: u32, mesh_mat: &str, curve_mat: &str| -> EvalOutput {
            let mut out = output(3, false, 0.5);
            out.meshes[0].materials = vec![mesh_mat.to_owned()];
            out.meshes[0].attributes = vec![EvalAttribute {
                name: "weight".into(),
                domain: EvalDomain::Point,
                components: 1,
                values: vec![frame as f32; out.meshes[0].positions.len()],
            }];
            out.curves[0].material = curve_mat.to_owned();
            out.curves[0].attributes = vec![EvalAttribute {
                name: "along".into(),
                domain: EvalDomain::Point,
                components: 1,
                values: vec![frame as f32 * 0.1; out.curves[0].positions.len()],
            }];
            out
        };

        apply(&mut engine, entity, "Actor", &mut binding, &frame_output(1, "ActorA", "ActorA"))?;
        write_binding(&mut engine, entity, &binding)?;
        let skin = engine.find(Kind::Object, "Actor.Skin")?;
        let fibre = engine.find(Kind::Object, "Actor.Fibre")?;
        let skin_data = engine.ptr(skin, "data")?.unwrap();
        let fibre_data = engine.ptr(fibre, "data")?.unwrap();
        assert_eq!(engine.material_slots(skin_data)?, vec![Some(actor_a)]);
        assert_eq!(engine.material_slots(fibre_data)?, vec![Some(actor_a)]);

        // User assigns a foreign material to both mesh and curves parts.
        engine.clear_materials(skin_data)?;
        engine.append_material(skin_data, foreign)?;
        engine.clear_materials(fibre_data)?;
        engine.append_material(fibre_data, foreign)?;

        // Ten frames with per-frame changing attributes: foreign material stays on both.
        for frame in 2..=11 {
            apply(
                &mut engine,
                entity,
                "Actor",
                &mut binding,
                &frame_output(frame, "ActorA", "ActorA"),
            )?;
            let skin_data = engine.ptr(skin, "data")?.unwrap();
            let fibre_data = engine.ptr(fibre, "data")?.unwrap();
            assert_eq!(engine.material_slots(skin_data)?, vec![Some(foreign)], "mesh frame {frame}");
            assert_eq!(engine.material_slots(fibre_data)?, vec![Some(foreign)], "curves frame {frame}");
        }
        write_binding(&mut engine, entity, &binding)?;

        // Survives saving and reopening.
        let mut reopened = NativeEngine::from_bytes(engine.exact_save())?;
        let entity2 = reopened.find(Kind::Object, "Actor")?;
        let mut binding2 = read_binding(&reopened, entity2)?.unwrap();
        let foreign2 = reopened.find(Kind::Material, "ForeignRed")?;
        let actor_b2 = reopened.find(Kind::Material, "ActorB")?;
        apply(
            &mut reopened,
            entity2,
            "Actor",
            &mut binding2,
            &frame_output(12, "ActorA", "ActorA"),
        )?;
        let skin2 = reopened.find(Kind::Object, "Actor.Skin")?;
        let fibre2 = reopened.find(Kind::Object, "Actor.Fibre")?;
        assert_eq!(
            reopened.material_slots(reopened.ptr(skin2, "data")?.unwrap())?,
            vec![Some(foreign2)]
        );
        assert_eq!(
            reopened.material_slots(reopened.ptr(fibre2, "data")?.unwrap())?,
            vec![Some(foreign2)]
        );

        // When the actor names another material, the actor gets its own way.
        apply(
            &mut reopened,
            entity2,
            "Actor",
            &mut binding2,
            &frame_output(13, "ActorB", "ActorB"),
        )?;
        write_binding(&mut reopened, entity2, &binding2)?;
        assert_eq!(
            reopened.material_slots(reopened.ptr(skin2, "data")?.unwrap())?,
            vec![Some(actor_b2)]
        );
        assert_eq!(
            reopened.material_slots(reopened.ptr(fibre2, "data")?.unwrap())?,
            vec![Some(actor_b2)]
        );

        // And the actor's new material also survives saving and reopening.
        let mut reopened2 = NativeEngine::from_bytes(reopened.exact_save())?;
        let entity3 = reopened2.find(Kind::Object, "Actor")?;
        let mut binding3 = read_binding(&reopened2, entity3)?.unwrap();
        let actor_b3 = reopened2.find(Kind::Material, "ActorB")?;
        apply(
            &mut reopened2,
            entity3,
            "Actor",
            &mut binding3,
            &frame_output(14, "ActorB", "ActorB"),
        )?;
        let skin3 = reopened2.find(Kind::Object, "Actor.Skin")?;
        let fibre3 = reopened2.find(Kind::Object, "Actor.Fibre")?;
        assert_eq!(
            reopened2.material_slots(reopened2.ptr(skin3, "data")?.unwrap())?,
            vec![Some(actor_b3)]
        );
        assert_eq!(
            reopened2.material_slots(reopened2.ptr(fibre3, "data")?.unwrap())?,
            vec![Some(actor_b3)]
        );
        let _ = actor_b;
        Ok(())
    }

    /// A3: deleting a part keeps it gone across frames and save/reopen, and brings it back
    /// once the evaluator omits it and later sends it again.
    #[test]
    fn deleted_part_stays_deleted_and_returns_after_omission() -> DomResult<()> {
        let mut engine = NativeEngine::new()?;
        let entity = engine.create_object("Actor", None)?;
        let mut binding = Binding::default();
        apply(&mut engine, entity, "Actor", &mut binding, &output(3, false, 0.5))?;
        write_binding(&mut engine, entity, &binding)?;

        let fibre = engine.find(Kind::Object, "Actor.Fibre")?;
        assert!(delete_object(&mut engine, fibre)?);
        assert!(engine.find(Kind::Object, "Actor.Fibre").is_err());

        // Stays deleted for ten frames while the evaluator keeps emitting it.
        let mut binding = read_binding(&engine, entity)?.unwrap();
        for frame in 1..=10 {
            let mut out = output(3, false, 0.5);
            out.meshes[0].positions[0][0] = frame as f32 * 0.1;
            apply(&mut engine, entity, "Actor", &mut binding, &out)?;
            assert!(engine.find(Kind::Object, "Actor.Fibre").is_err(), "frame {frame}");
            assert!(engine.find(Kind::Object, "Actor.Skin").is_ok(), "frame {frame}");
        }
        write_binding(&mut engine, entity, &binding)?;

        // Stays deleted after saving and reopening.
        let mut reopened = NativeEngine::from_bytes(engine.exact_save())?;
        let entity2 = reopened.find(Kind::Object, "Actor")?;
        let mut binding2 = read_binding(&reopened, entity2)?.unwrap();
        apply(&mut reopened, entity2, "Actor", &mut binding2, &output(3, false, 0.5))?;
        assert!(reopened.find(Kind::Object, "Actor.Fibre").is_err());

        // Evaluator omits Fibre once: deletion note is cleared.
        let mut omitted = output(3, false, 0.5);
        omitted.curves.clear();
        apply(&mut reopened, entity2, "Actor", &mut binding2, &omitted)?;
        assert!(reopened.find(Kind::Object, "Actor.Fibre").is_err());
        assert!(binding2.deleted.is_empty());

        // Evaluator sends Fibre again: it comes back.
        apply(&mut reopened, entity2, "Actor", &mut binding2, &output(3, false, 0.5))?;
        assert!(reopened.find(Kind::Object, "Actor.Fibre").is_ok());
        Ok(())
    }
}
