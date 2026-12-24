//! Evaluator output as data-blocks: one object per named mesh or curve set.

use super::*;
use crate::objects::StrandGeometry;
use ba_core::dom::mesh::MeshGeometry;
use ba_core::dom::{MeshAttributeDomain, MeshAttributeType, MeshAttributeValues};
use ba_ext::eval_v3::{EvalAttribute, EvalCurves, EvalDomain, EvalMesh, EvalNormals};
use ba_scene_graph::{MaterialGraph, shader::Value};
use serde_json::json;

const SUBDIVISION: &str = "Subdivision";

/// The object and data of a part, if both are still what the binding left.
pub(super) fn find(engine: &NativeEngine, part: &Part) -> Option<(Handle, Handle)> {
    let object = engine.find(Kind::Object, &part.object).ok()?;
    let data = engine.ptr(object, "data").ok().flatten()?;
    let wanted = match part.kind {
        PartKind::Mesh => Kind::Mesh,
        PartKind::Curves => Kind::Curves,
    };
    (engine.kind(data).ok()? == wanted).then_some((object, data))
}

pub(super) fn remove(engine: &mut NativeEngine, part: &Part) -> DomResult<()> {
    let Some((object, data)) = find(engine, part) else {
        return Ok(());
    };
    engine.remove_object_unlinking(object)?;
    if engine.live_value(data)?.int("id.us") == 0 {
        engine.remove(data)?;
    }
    Ok(())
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

/// A named material, or the part's own plain one when it names none.
fn material(
    engine: &mut NativeEngine,
    object: &str,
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
    let handle = match engine.find(Kind::Material, object) {
        Ok(handle) => handle,
        Err(_) => engine.create(Kind::Material, object)?,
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
        .find(|&m| engine.live_value(m).is_ok_and(|v| v.string("modifier.name") == SUBDIVISION || v.string("name") == SUBDIVISION));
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
            material(engine, object, name, mesh.color_rgba, roughness, metallic)
        })
        .collect::<DomResult<Vec<_>>>()?;
    bind_materials(engine, data, &materials)
}

fn apply_mesh(
    engine: &mut NativeEngine,
    entity: Handle,
    prefix: &str,
    previous: Option<&Part>,
    mesh: &EvalMesh,
) -> DomResult<Part> {
    let points = u32::try_from(mesh.positions.len())
        .map_err(|_| fail(format!("mesh '{}' is too large", mesh.name)))?;
    let held = previous.and_then(|part| Some((part, find(engine, part)?)));
    let resident = held.filter(|(part, _)| {
        part.topology != 0 && part.topology == mesh.topology_hash && part.points == points
    });
    if resident.is_none() && mesh.topology.is_none() {
        return Err(fail(format!(
            "mesh '{}' omits a topology the host does not hold",
            mesh.name
        )));
    }
    let name = previous.map_or_else(|| format!("{prefix}.{}", mesh.name), |p| p.object.clone());
    let slots = mesh.materials.join("\0");
    let settings = extras(
        &[
            slots.as_bytes(),
            &mesh.color_rgba,
            &float_bytes(&[mesh.roughness, mesh.metallic]),
            &[u8::from(mesh.hidden)],
            &mesh.subdiv_viewport.to_le_bytes(),
            &mesh.subdiv_render.to_le_bytes(),
        ],
        &mesh.attributes,
    );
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
            bind_mesh_materials(engine, data, &name, mesh)?;
            engine.mesh_replace_dropping_attrs(data, &mesh_geometry(mesh)?)?;
            let topology = mesh.topology.as_ref().expect("checked above");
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
    let object_name = engine.live_value(object)?.id_name().to_owned();
    if resident.is_none_or(|(part, _)| part.extras != settings) {
        for attribute in &mesh.attributes {
            write_mesh_attribute(engine, data, attribute)?;
        }
        if resident.is_some() {
            bind_mesh_materials(engine, data, &object_name, mesh)?;
        }
        engine.set_json(object, "hide_render", json!(mesh.hidden))?;
        subdivide(engine, object, mesh.subdiv_viewport, mesh.subdiv_render)?;
    }
    Ok(Part {
        name: mesh.name.clone(),
        object: object_name,
        kind: PartKind::Mesh,
        points,
        topology: mesh.topology_hash,
        extras: settings,
    })
}

fn apply_curves(
    engine: &mut NativeEngine,
    entity: Handle,
    prefix: &str,
    previous: Option<&Part>,
    curves: &EvalCurves,
) -> DomResult<Part> {
    let points = u32::try_from(curves.positions.len())
        .map_err(|_| fail(format!("curves '{}' are too large", curves.name)))?;
    let held = previous.and_then(|part| Some((part, find(engine, part)?)));
    let resident = held.filter(|(part, _)| {
        part.topology != 0 && part.topology == curves.topology_hash && part.points == points
    });
    let name = previous.map_or_else(|| format!("{prefix}.{}", curves.name), |p| p.object.clone());
    let settings = extras(
        &[
            curves.material.as_bytes(),
            &curves.color_rgba,
            &float_bytes(&[curves.roughness]),
            &[u8::from(curves.hidden)],
        ],
        &curves.attributes,
    );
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
        if let Some((part, _)) = held {
            remove(engine, part)?;
        }
        let geometry = StrandGeometry::new(
            &curves.positions,
            radii,
            &topology.offsets,
            topology.surface_uv.as_deref(),
        )
        .map_err(failure)?;
        let data = engine.create(Kind::Curves, &name)?;
        engine::curve_ops::write_geometry(engine, data, &geometry).map_err(failure)?;
        (attach(engine, entity, &name, data)?, data)
    };
    let object_name = engine.live_value(object)?.id_name().to_owned();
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
        let bound = material(
            engine,
            &object_name,
            &curves.material,
            curves.color_rgba,
            curves.roughness,
            0.,
        )?;
        bind_materials(engine, data, &[bound])?;
        engine.set_json(object, "hide_render", json!(curves.hidden))?;
    }
    Ok(Part {
        name: curves.name.clone(),
        object: object_name,
        kind: PartKind::Curves,
        points,
        topology: curves.topology_hash,
        extras: settings,
    })
}

pub(super) fn apply(
    engine: &mut NativeEngine,
    entity: Handle,
    prefix: &str,
    binding: &mut Binding,
    output: &EvalOutput,
) -> DomResult<()> {
    let old = std::mem::take(&mut binding.parts);
    let previous = |name: &str, kind: PartKind| old.iter().find(|p| p.name == name && p.kind == kind);
    let mut parts = Vec::with_capacity(output.meshes.len() + output.curves.len());
    for mesh in &output.meshes {
        let held = previous(&mesh.name, PartKind::Mesh);
        parts.push(apply_mesh(engine, entity, prefix, held, mesh)?);
    }
    for curves in &output.curves {
        let held = previous(&curves.name, PartKind::Curves);
        parts.push(apply_curves(engine, entity, prefix, held, curves)?);
    }
    for part in &old {
        if !parts.iter().any(|p| p.object == part.object && p.kind == part.kind) {
            remove(engine, part)?;
        }
    }
    binding.parts = parts;
    Ok(())
}