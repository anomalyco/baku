//! Native glTF 2.0 export. All RNA access happens on the engine thread; the
//! document owns its buffers before temporary meshes or frame samples go away.
mod animation;
mod camera;
mod components;
mod doc;
mod draco;
mod extras;
pub(super) mod import;
mod instances;
mod ktx;
mod material;
mod mesh;
mod meshopt;
mod morph;
mod ordered;
use super::scene::rna;
mod skin;
mod texture;
mod variants;

use super::{AssetFormat, Compression, ExportRequest};
use blender_sys::BlenderEngine;
use doc::Doc;
use glam::{Mat4, Quat, Vec3, Vec4};
use rna::R;
use serde_json::{Value, json};
use skin::Joint;
use std::{collections::HashMap, path::Path};

type Result<T> = std::result::Result<T, String>;

struct Object {
    ob: R,
    name: String,
    node: usize,
    parent: Option<R>,
    joints: Vec<Joint>,
    morphs: Vec<R>,
}

const AXIS: Mat4 = Mat4::from_cols(Vec4::X, Vec4::NEG_Z, Vec4::Y, Vec4::W);

fn yup(m: Mat4) -> Mat4 {
    AXIS * m * AXIS.transpose()
}

fn local(ob: R, parent: Option<R>) -> Result<Mat4> {
    let world = ob.matrix("matrix_world")?;
    let m = if let Some(parent) = parent {
        let inv = parent.matrix("matrix_world")?.inverse();
        if inv.is_finite() {
            inv * world
        } else {
            ob.matrix("matrix_local")?
        }
    } else {
        world
    };
    // A camera or light looks along local -Z in both conventions. Convert
    // its world space, but leave the axes inside that local frame alone.
    let correction = |ob: R| -> Result<Mat4> {
        Ok(
            if matches!(ob.string("type")?.as_str(), "CAMERA" | "LIGHT") {
                AXIS
            } else {
                Mat4::IDENTITY
            },
        )
    };
    Ok(parent
        .map(correction)
        .transpose()?
        .unwrap_or(Mat4::IDENTITY)
        .transpose()
        * yup(m)
        * correction(ob)?)
}

use super::scene::decompose;

fn trs(node: &mut Value, m: Mat4) {
    let (translation, rotation, scale) = decompose(m);
    if translation != Vec3::ZERO {
        node["translation"] = json!(translation.to_array());
    }
    if !scale.abs_diff_eq(Vec3::ONE, 1e-6) {
        node["scale"] = json!(scale.to_array());
    }
    let rotation = if rotation.w < 0. { -rotation } else { rotation };
    if !rotation.abs_diff_eq(Quat::IDENTITY, 1e-6) {
        node["rotation"] = json!(rotation.to_array());
    }
}

pub(super) fn export(
    engine: &BlenderEngine,
    request: &ExportRequest,
    settings: &Value,
) -> Result<Value> {
    let (mut doc, names) = super::scene::with_scene_handles(engine, Some(0), |scene| {
        gather(engine, scene, request, settings)
    })?;
    let warnings = std::mem::take(&mut doc.warnings);
    let bytes = doc.write(
        Path::new(&request.path),
        request.format == AssetFormat::Glb,
        request.compression,
    )?;
    let mut result = json!({"objects":names,"bytes":bytes});
    ba_spec::deprecated::attach_warnings(&mut result, &warnings);
    Ok(result)
}

fn attach(doc: &mut Doc, parent: Option<usize>, node: usize) {
    let list = match parent {
        Some(p) => &mut doc.root["nodes"][p]["children"],
        None => &mut doc.root["scenes"][0]["nodes"],
    };
    if list.is_null() {
        *list = json!([]);
    }
    list.as_array_mut().unwrap().push(json!(node));
}

fn gather(
    engine: &BlenderEngine,
    scene: R,
    request: &ExportRequest,
    settings: &Value,
) -> Result<(Doc, Vec<String>)> {
    let mut doc = Doc::new();
    doc.settings = settings.clone();
    doc.settings["export_apply"] = json!(request.apply_modifiers);
    doc.settings["export_draco_mesh_compression_enable"] =
        json!(request.compression == Compression::Draco);
    doc.root["scenes"][0]["name"] = json!(scene.string("name")?);
    if doc.opt("export_extras", false)
        && let Some(extras) = extras::extras(&mut doc, scene)?
    {
        doc.root["scenes"][0]["extras"] = extras;
    }
    let mut objects = vec![];
    let mut names = vec![];
    let mut by_name = HashMap::new();
    let mut candidates = if doc.opt("use_active_collection", false) {
        let c = R::context()?
            .ptr("view_layer")?
            .ptr("active_layer_collection")?
            .ptr("collection")?;
        c.ptr(if doc.opt("use_active_collection_with_nested", true) {
            "all_objects"
        } else {
            "objects"
        })?
        .items()?
    } else {
        scene.ptr("objects")?.items()?
    };
    let mut renderable = std::collections::HashSet::new();
    if doc.opt("use_renderable", false) {
        instances::renderable(scene.ptr("collection")?, &mut renderable)?;
    }
    // Blender uses a natural sort (for example, .959 before .1000). The
    // order also determines the rows in EXT_mesh_gpu_instancing accessors.
    let names_by_id = candidates
        .iter()
        .map(|ob| Ok((ob.0.to_bits(), ob.string("name")?)))
        .collect::<Result<HashMap<_, _>>>()?;
    candidates
        .sort_by(|a, b| skin::natural(&names_by_id[&a.0.to_bits()], &names_by_id[&b.0.to_bits()]));
    // Serialize mesh and material resources on first use in the scene
    // hierarchy. Children follow the same natural order as scene roots.
    let mut children: HashMap<String, Vec<R>> = HashMap::new();
    let mut roots = vec![];
    for ob in candidates.drain(..) {
        if let Some(parent) = ob.opt("parent")?
            && names_by_id.contains_key(&parent.0.to_bits())
        {
            children.entry(parent.string("name")?).or_default().push(ob);
        } else {
            roots.push(ob);
        }
    }
    roots.reverse();
    while let Some(ob) = roots.pop() {
        candidates.push(ob);
        if let Some(ch) = children.remove(&names_by_id[&ob.0.to_bits()]) {
            roots.extend(ch.into_iter().rev());
        }
    }
    let mut bone_shapes = std::collections::HashSet::new();
    for ob in &candidates {
        if ob.string("type")? == "ARMATURE"
            && let Some(pose) = ob.opt("pose")?
        {
            for bone in pose.ptr("bones")?.items()? {
                if let Some(shape) = bone.opt("custom_shape")? {
                    bone_shapes.insert(shape.0.to_bits());
                }
            }
        }
    }
    for ob in candidates {
        if bone_shapes.contains(&ob.0.to_bits()) && request.objects.is_empty() {
            continue;
        }
        let name = ob.string("name")?;
        if (!request.objects.is_empty() && !request.objects.contains(&name))
            || (request.selected_only && !ob.call_bool("select_get")?)
        {
            continue;
        }
        let kind = ob.string("type")?;
        if (kind == "CAMERA" && !doc.opt("export_cameras", false))
            || (kind == "LIGHT" && !doc.opt("export_lights", false))
            || (doc.opt("use_renderable", false)
                && (ob.boolean("hide_render")? || !renderable.contains(&name)))
            || (doc.opt("use_visible", false) && !ob.call_bool("visible_get")?)
        {
            continue;
        }
        let node = doc.push("nodes", json!({"name":name}));
        if doc.opt("export_extras", false)
            && let Some(extras) = extras::extras(&mut doc, ob)?
        {
            doc.root["nodes"][node]["extras"] = extras;
        }
        by_name.insert(name.clone(), objects.len());
        names.push(name.clone());
        objects.push(Object {
            ob,
            name,
            node,
            parent: None,
            joints: vec![],
            morphs: vec![],
        });
    }
    if objects.is_empty() {
        doc.root["scenes"][0]
            .as_object_mut()
            .unwrap()
            .remove("nodes");
    }
    for obj in &mut objects {
        let ob = obj.ob;
        if ob.string("type")? == "ARMATURE" {
            obj.joints = skin::skeleton(&mut doc, ob, obj.node)?;
        }
    }
    for i in 0..objects.len() {
        let ob = objects[i].ob;
        let node = objects[i].node;
        let parent = ob
            .opt("parent")?
            .map(|p| p.string("name"))
            .transpose()?
            .and_then(|n| by_name.get(&n).copied());
        objects[i].parent = parent.map(|p| objects[p].ob);
        let mut parent_node = parent.map(|p| objects[p].node);
        let mut transform = local(ob, objects[i].parent)?;
        if let Some(p) = parent
            && ob.string("parent_type")? == "BONE"
        {
            let bone = ob.string("parent_bone")?;
            if let Some(joint) = objects[p].joints.iter().find(|j| j.name == bone) {
                parent_node = Some(joint.node);
                let rig = objects[p].ob;
                let pose = rig
                    .ptr("pose")?
                    .ptr("bones")?
                    .named(&bone)?
                    .ok_or("missing bone parent")?;
                let pose_world = skin::product(rig.matrix("matrix_world")?, pose.matrix("matrix")?);
                let rest_world =
                    skin::product(skin::product(rig.matrix("matrix_world")?, joint.rest), AXIS);
                let delta = skin::product(
                    skin::inverse(skin::product(pose_world, AXIS)),
                    ob.matrix("matrix_world")?,
                );
                transform = yup(skin::product(
                    skin::inverse(rest_world),
                    skin::product(rest_world, delta),
                ));
            }
        }
        match ob.string("type")?.as_str() {
            "MESH" | "CURVE" | "SURFACE" | "FONT" | "META" => {
                let modifiers = ob.ptr("modifiers")?.items()?;
                let mut arm = None;
                for modifier in &modifiers {
                    if modifier.string("type")? == "ARMATURE"
                        && let Some(rig) = modifier.opt("object")?
                    {
                        arm = by_name
                            .get(&rig.string("name")?)
                            .map(|&j| &objects[j])
                            .filter(|a| !a.joints.is_empty());
                        if arm.is_some() {
                            break;
                        }
                    }
                }
                let base = (!request.apply_modifiers || modifiers.is_empty())
                    && ob.string("type")? == "MESH";
                let keys = if base && doc.opt("export_morph", true) {
                    morph::read(ob.ptr("data")?)?
                } else {
                    vec![]
                };
                let mut write = |mesh: R| {
                    let weights = arm.map(|a| skin::bind(&mut doc, ob, mesh, a)).transpose()?;
                    if let Some(index) = mesh::write(&mut doc, ob, mesh, weights.as_ref(), &keys)? {
                        doc.root["nodes"][node]["mesh"] = json!(index);
                        if let Some(w) = weights {
                            let ibm = doc.floats("MAT4", &w.matrices, false, false)?;
                            doc.root["skins"][w.skin]["inverseBindMatrices"] = json!(ibm);
                            doc.root["nodes"][node]["skin"] = json!(w.skin);
                            transform = Mat4::IDENTITY;
                        }
                    }
                    Ok(())
                };
                if base {
                    write(ob.ptr("data")?)?;
                } else {
                    with_mesh(ob, &modifiers, request.apply_modifiers, write)?;
                }
                if doc.opt("export_gn_mesh", false)
                    && modifiers
                        .iter()
                        .any(|m| m.string("type").as_deref() == Ok("NODES"))
                {
                    components::gather(&mut doc, ob, node)?;
                }
                if doc.opt("export_morph_animation", true) {
                    objects[i].morphs = keys.iter().map(|k| k.key).collect();
                }
            }
            "POINTCLOUD" if doc.opt("export_pointclouds", true) => {
                if let Some(index) = mesh::pointcloud(&mut doc, ob.ptr("data")?)? {
                    doc.root["nodes"][node]["mesh"] = json!(index);
                }
            }
            "CAMERA" | "LIGHT" => camera::write(&mut doc, ob, node, scene)?,
            _ => {}
        }
        let n = &mut doc.root["nodes"][node];
        trs(n, transform);
        if ob.string("parent_type")? == "BONE" {
            let (_, _, scale) = decompose(transform);
            if scale != Vec3::ONE {
                n["scale"] = json!(scale.to_array());
            }
        } else if let Some(q) = n.get_mut("rotation").and_then(Value::as_array_mut) {
            for v in &mut q[..3] {
                if v.as_f64().is_some_and(|x| x.abs() <= 2e-6) {
                    *v = json!(0);
                }
            }
        }
        attach(&mut doc, parent_node, node);
    }
    // Object children precede root bones in Blender's object hierarchy.
    for arm in objects.iter().filter(|o| !o.joints.is_empty()) {
        if let Some(children) = doc.root["nodes"][arm.node]
            .get_mut("children")
            .and_then(Value::as_array_mut)
        {
            children.sort_by_key(|id| arm.joints.iter().any(|b| *id == b.node));
        }
    }
    if doc.opt("export_hierarchy_full_collections", false) {
        instances::collections(&mut doc, scene, &objects)?;
    }
    instances::expand(&mut doc, scene, &objects)?;
    if request.export_animations.unwrap_or(true) {
        animation::write(&mut doc, engine, scene, &objects, request.frame_range)?;
        if doc.opt("export_pointer_animation", false)
            && !doc.opt("export_extras", false)
            && doc.setting("export_animation_mode", "ACTIONS") == "SCENE"
        {
            material::animate(&mut doc, engine, scene)?;
        }
    }
    if !request.objects.is_empty() {
        names.clone_from(&request.objects);
    }
    if doc.opt("export_unused_images", false) {
        texture::unused_images(&mut doc)?;
    }
    instances::postorder(&mut doc)?;
    Ok((doc, names))
}

// Evaluate the stack without baking the armature deformation into the bind mesh.
// Clear temporary geometry before restoring the modifiers (and re-evaluating).
fn with_mesh(
    ob: R,
    modifiers: &[R],
    apply: bool,
    write: impl FnOnce(R) -> Result<()>,
) -> Result<()> {
    let mut disabled = vec![];
    let result = (|| {
        let (owner, mesh) = if apply {
            for m in modifiers {
                if m.string("type")? == "ARMATURE" && m.boolean("show_viewport")? {
                    m.set_bool("show_viewport", false)?;
                    disabled.push(*m);
                }
            }
            let graph = R::context()?.call("evaluated_depsgraph_get", &[])?;
            let owner = ob.call("evaluated_get", &[graph])?;
            (owner, owner.evaluated_mesh(graph)?)
        } else {
            (ob, ob.call("to_mesh", &[])?)
        };
        let result = write(mesh);
        owner.invoke("to_mesh_clear")?;
        result
    })();
    let mut restore = Ok(());
    for m in disabled {
        restore = restore.and(m.set_bool("show_viewport", true));
    }
    restore.and(result)
}
