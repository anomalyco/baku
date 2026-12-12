//! glTF 2.0 import. Decode the document in Rust, then build native data blocks
//! on the Blender thread, sharing a script's handle table if there is one.
mod geometry;
mod input;
mod materials;
mod motion;
mod pointers;
use super::{AXIS, R, Result, rna::Arg};
use crate::handlers::asset::scene::Handles;
use blender_sys::BlenderEngine;
use glam::{Mat4, Quat, Vec3};
use input::Input;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

fn items(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}
fn index(value: &Value) -> Result<usize> {
    value
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| "invalid glTF index".into())
}
fn id(value: &Value) -> Result<Option<usize>> {
    if value.is_null() {
        Ok(None)
    } else {
        index(value).map(Some)
    }
}
fn array<const N: usize>(value: &Value, default: [f32; N]) -> Result<[f32; N]> {
    if value.is_null() {
        return Ok(default);
    }
    if items(value).len() != N {
        return Err("invalid glTF vector length".into());
    }
    let mut result = default;
    for (dst, v) in result.iter_mut().zip(items(value)) {
        *dst = v.as_f64().ok_or("invalid glTF vector")? as f32;
        if !dst.is_finite() {
            return Err("nonfinite glTF value".into());
        }
    }
    Ok(result)
}
fn position(v: &[f32]) -> [f32; 3] {
    [v[0], -v[2], v[1]]
}
fn rotation(v: &[f32]) -> [f32; 4] {
    [v[3], v[0], -v[2], v[1]]
}
fn transform(n: &Value) -> Result<Mat4> {
    if !n["matrix"].is_null() {
        return Ok(Mat4::from_cols_array(&array(
            &n["matrix"],
            Mat4::IDENTITY.to_cols_array(),
        )?));
    }
    let q = Quat::from_array(array(&n["rotation"], [0., 0., 0., 1.])?);
    if !q.is_normalized() {
        return Err("invalid node quaternion".into());
    }
    Ok(Mat4::from_scale_rotation_translation(
        Vec3::from_array(array(&n["scale"], [1.; 3])?),
        q,
        Vec3::from_array(array(&n["translation"], [0.; 3])?),
    ))
}
fn set_transform(ob: R, m: Mat4) -> Result<()> {
    let (s, q, t) = m.to_scale_rotation_translation();
    let q = if q.is_finite() {
        q.normalize()
    } else {
        Quat::IDENTITY
    };
    ob.write("rotation_mode", Arg::Str("QUATERNION"))?;
    ob.write("location", Arg::Array(&t.to_array()))?;
    ob.write("rotation_quaternion", Arg::Array(&[q.w, q.x, q.y, q.z]))?;
    ob.write("scale", Arg::Array(&s.to_array()))
}

fn new_object(name: &str, data: Option<R>) -> Result<R> {
    let ob = R::data()?.ptr("objects")?.make(
        "new",
        &[Arg::Str(name), data.map(Arg::Ptr).unwrap_or(Arg::Null)],
    )?;
    R::context()?
        .ptr("scene")?
        .ptr("collection")?
        .ptr("objects")?
        .exec("link", &[Arg::Ptr(ob)])?;
    Ok(ob)
}

fn extras(ob: R, values: &Value) -> Result<()> {
    for (key, v) in values.as_object().into_iter().flat_map(|o| o.iter()) {
        if key == "targetNames" || key.is_empty() || key.len() > 63 {
            continue;
        }
        let numbers;
        let arg = match v {
            Value::String(s) => Arg::Str(s),
            Value::Bool(b) => Arg::Bool(*b),
            Value::Number(n) => Arg::Num(n.as_f64().ok_or("invalid extra")?),
            Value::Array(a) if a.iter().all(Value::is_number) => {
                numbers = a
                    .iter()
                    .map(|n| n.as_f64().unwrap() as f32)
                    .collect::<Vec<_>>();
                Arg::Array(&numbers)
            }
            _ => continue,
        };
        if v.is_f64() && v.as_f64().is_some_and(|v| v.fract() == 0.) {
            // The RNA shim infers an integer for a whole-valued number on
            // creation but preserves a double on subsequent assignment.
            ob.custom(key, Arg::Num(0.5))?;
        }
        ob.custom(key, arg)?;
    }
    Ok(())
}

fn camera(camera: &Value, name: &str) -> Result<R> {
    let cam = R::data()?.ptr("cameras")?.make("new", &[Arg::Str(name)])?;
    let kind = camera["type"].as_str().ok_or("missing camera type")?;
    let props = &camera[kind];
    let number = |k: &str, d: f64| Arg::Num(props[k].as_f64().unwrap_or(d));
    cam.write("clip_start", number("znear", 0.1))?;
    cam.write("clip_end", number("zfar", 1e12))?;
    match kind {
        "orthographic" => {
            cam.write("type", Arg::Str("ORTHO"))?;
            cam.write(
                "ortho_scale",
                Arg::Num(
                    2. * props["xmag"]
                        .as_f64()
                        .unwrap_or(1.)
                        .max(props["ymag"].as_f64().unwrap_or(1.)),
                ),
            )?;
        }
        "perspective" => {
            cam.write("sensor_fit", Arg::Str("VERTICAL"))?;
            cam.write("angle", number("yfov", 0.8))?;
        }
        _ => return Err(format!("unknown camera type {kind}")),
    }
    Ok(cam)
}
fn light(light: &Value, name: &str) -> Result<R> {
    let kind = match light["type"].as_str() {
        Some("spot") => "SPOT",
        Some("point") => "POINT",
        Some("directional") => "SUN",
        _ => return Err("invalid punctual light type".into()),
    };
    let data = R::data()?
        .ptr("lights")?
        .make("new", &[Arg::Str(name), Arg::Str(kind)])?;
    let scale = if kind == "SUN" {
        1.
    } else {
        4. * std::f64::consts::PI
    };
    data.write(
        "energy",
        Arg::Num(light["intensity"].as_f64().unwrap_or(1.) * scale / 683.),
    )?;
    data.write("color", Arg::Array(&array(&light["color"], [1.; 3])?))?;
    if kind == "SPOT" {
        let outer = light["spot"]["outerConeAngle"]
            .as_f64()
            .unwrap_or(std::f64::consts::FRAC_PI_4);
        let inner = light["spot"]["innerConeAngle"].as_f64().unwrap_or(0.);
        if outer <= 0. || inner >= outer {
            return Err("invalid spot cone".into());
        }
        data.write("spot_size", Arg::Num(outer * 2.))?;
        data.write("spot_blend", Arg::Num(1. - inner / outer))?;
    }
    if let Some(range) = light["range"].as_f64() {
        data.set_bool("use_custom_distance", true)?;
        data.write("cutoff_distance", Arg::Num(range))?;
    }
    Ok(data)
}

/// Check the hierarchy before assigning parent pointers. Blender must never
/// see a graph with cycles or two distinct parents for the same node.
fn parents(nodes: &[Value]) -> Result<Vec<Option<usize>>> {
    let mut result = vec![None; nodes.len()];
    for (i, node) in nodes.iter().enumerate() {
        for child in items(&node["children"]) {
            let c = index(child)?;
            if c >= nodes.len() || result[c].replace(i).is_some() {
                return Err("invalid glTF child".into());
            }
        }
    }
    let mut seen = vec![false; nodes.len()];
    let mut stack: Vec<usize> = result
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.is_none().then_some(i))
        .collect();
    while let Some(i) = stack.pop() {
        seen[i] = true;
        for c in items(&nodes[i]["children"]) {
            stack.push(index(c)?);
        }
    }
    if seen.contains(&false) {
        return Err("glTF node cycle".into());
    }
    Ok(result)
}

pub(crate) fn load(engine: &BlenderEngine, path: &Path, options: &Value) -> Result<Value> {
    let input = Input::open(path)?;
    let root = &input.root;
    let nodes = items(&root["nodes"]);
    let parents = parents(nodes)?;
    let _guard = Handles::acquire()?;
    let ctx = R::context()?;
    let scene = ctx.ptr("scene")?;
    let frame = scene.int("frame_current")?;
    let sub = scene.num("frame_subframe")?;
    // The reader only adds datablocks. Remember the pre-existing IDs so
    // an error part way through construction can unwind without reopening
    // the user's file or invalidating an enclosing script's RNA handles.
    let data = R::data()?;
    let layer = ctx.ptr("view_layer")?.ptr("objects")?;
    let active = layer.opt("active")?;
    let selected = layer
        .items()?
        .into_iter()
        .filter(|ob| ob.call_bool("select_get").unwrap_or(false))
        .collect::<Vec<_>>();
    let mut existing = vec![];
    for kind in [
        "objects",
        "meshes",
        "pointclouds",
        "armatures",
        "cameras",
        "lights",
        "materials",
        "node_groups",
        "images",
        "actions",
        "collections",
    ] {
        let collection = data.ptr(kind)?;
        let before = collection
            .items()?
            .into_iter()
            .map(|v| v.0.to_bits())
            .collect::<HashSet<_>>();
        existing.push((collection, before));
    }
    let result = (|| {
        let mats = materials::read(&input)?;
        let mut objects = vec![None; nodes.len()];
        let mut mesh_objects = vec![None; nodes.len()];
        let mut names = vec![];
        let mut mesh_cache = HashMap::new();
        let mut skeletons = vec![];
        let mut joints = HashSet::new();
        for (i, skin) in items(&root["skins"]).iter().enumerate() {
            let skeleton = motion::skeleton(
                engine,
                &input,
                i,
                skin,
                &parents,
                options["guess_original_bind_pose"] != false,
            )?;
            for &j in &skeleton.ids {
                joints.insert(j);
            }
            if let Some(id) = skeleton.parent {
                objects[id] = Some(skeleton.ob);
            }
            names.push(skeleton.ob.string("name")?);
            skeletons.push(skeleton);
        }
        for (i, node) in nodes.iter().enumerate() {
            if joints.contains(&i) {
                continue;
            }
            let fallback = format!("Node_{i}");
            let mut name = node["name"].as_str().unwrap_or(&fallback);
            let mut correction = Mat4::IDENTITY;
            let ob = if let Some(existing) = objects[i] {
                existing
            } else if let Some(m) = id(&node["mesh"])? {
                let mesh = items(&root["meshes"])
                    .get(m)
                    .ok_or("mesh index out of range")?;
                let points = geometry::is_pointcloud(mesh, options);
                let default_name = format!("{}_{m}", if points { "PointCloud" } else { "Mesh" });
                let mesh_name = mesh["name"].as_str().unwrap_or(&default_name);
                if node["name"].is_null() {
                    name = mesh_name;
                }
                let skin = id(&node["skin"])?
                    .map(|s| skeletons.get(s).ok_or("skin index out of range"))
                    .transpose()?;
                // Shape key actions belong to mesh data. Instances with
                // independent weights need independent key datablocks.
                let shared = skin.is_none()
                    && !items(&mesh["primitives"])
                        .iter()
                        .any(|p| p["targets"].is_array());
                let data = if shared && let Some(&data) = mesh_cache.get(&m) {
                    data
                } else {
                    let collection = if points { "pointclouds" } else { "meshes" };
                    R::data()?
                        .ptr(collection)?
                        .make("new", &[Arg::Str(mesh_name)])?
                };
                let instance = &node["extensions"]["EXT_mesh_gpu_instancing"]["attributes"];
                let split = instance.is_object()
                    || skin.is_some()
                        && (!items(&node["children"]).is_empty()
                            || items(&root["animations"]).iter().any(|a| {
                                items(&a["channels"])
                                    .iter()
                                    .any(|c| c["target"]["node"] == i)
                            }));
                let holder = if split {
                    Some(new_object(name, None)?)
                } else {
                    None
                };
                let ob = new_object(if split { mesh_name } else { name }, Some(data))?;
                mesh_objects[i] = Some(ob);
                if !shared || !mesh_cache.contains_key(&m) {
                    geometry::populate(
                        engine, &input, mesh, ob, data, &mats, skin, points, options,
                    )?;
                    if skin.is_none() {
                        mesh_cache.insert(m, data);
                    }
                }
                if let Some(skin) = skin {
                    let modifier = ob
                        .ptr("modifiers")?
                        .make("new", &[Arg::Str("Armature"), Arg::Str("ARMATURE")])?;
                    modifier.set_ptr("object", Some(skin.ob))?;
                    ob.set_ptr("parent", Some(skin.ob))?;
                }
                if let Some(holder) = holder {
                    if instance.is_object() {
                        let values = |key: &str, width: usize| -> Result<Option<Vec<f32>>> {
                            id(&instance[key])?
                                .map(|i| input.floats(i, width))
                                .transpose()
                        };
                        let t = values("TRANSLATION", 3)?;
                        let q = values("ROTATION", 4)?;
                        let s = values("SCALE", 3)?;
                        let counts = [
                            t.as_ref().map(|v| v.len() / 3),
                            q.as_ref().map(|v| v.len() / 4),
                            s.as_ref().map(|v| v.len() / 3),
                        ];
                        let count = counts
                            .iter()
                            .flatten()
                            .next()
                            .copied()
                            .ok_or("missing instancing transforms")?;
                        if count == 0
                            || count > 1_000_000
                            || counts.iter().flatten().any(|&c| c != count)
                        {
                            return Err("invalid instance counts".into());
                        }
                        for j in 0..count {
                            let child = if j == 0 {
                                ob
                            } else {
                                new_object(mesh_name, Some(data))?
                            };
                            let pos = t
                                .as_ref()
                                .map_or(Vec3::ZERO, |v| Vec3::from_slice(&v[j * 3..]));
                            let rot = q
                                .as_ref()
                                .map_or(Quat::IDENTITY, |v| Quat::from_slice(&v[j * 4..]));
                            let scale = s
                                .as_ref()
                                .map_or(Vec3::ONE, |v| Vec3::from_slice(&v[j * 3..]));
                            if !rot.is_normalized() {
                                return Err("invalid instance quaternion".into());
                            }
                            set_transform(
                                child,
                                AXIS.transpose()
                                    * Mat4::from_scale_rotation_translation(scale, rot, pos)
                                    * AXIS,
                            )?;
                            child.set_ptr("parent", Some(holder))?;
                            if j != 0 {
                                names.push(child.string("name")?);
                            }
                        }
                    } else {
                        set_transform(ob, Mat4::IDENTITY)?;
                    }
                    names.push(ob.string("name")?);
                    holder
                } else {
                    ob
                }
            } else if let Some(idx) = id(&node["camera"])? {
                let prop = items(&root["cameras"])
                    .get(idx)
                    .ok_or("camera index out of range")?;
                correction = AXIS.transpose();
                new_object(
                    name,
                    Some(camera(prop, prop["name"].as_str().unwrap_or(name))?),
                )?
            } else if let Some(idx) = id(&node["extensions"]["KHR_lights_punctual"]["light"])? {
                let prop = items(&root["extensions"]["KHR_lights_punctual"]["lights"])
                    .get(idx)
                    .ok_or("light index out of range")?;
                correction = AXIS.transpose();
                new_object(
                    name,
                    Some(light(prop, prop["name"].as_str().unwrap_or(name))?),
                )?
            } else {
                new_object(name, None)?
            };
            let m = if node["skin"].is_number() && ob.string("type")? == "MESH" {
                Mat4::IDENTITY
            } else {
                AXIS.transpose() * transform(node)? * AXIS * correction
            };
            if node["matrix"].is_null() && node["skin"].is_null() && correction == Mat4::IDENTITY {
                let loc = position(&array(&node["translation"], [0.; 3])?);
                let q = rotation(&array(&node["rotation"], [0., 0., 0., 1.])?);
                let [x, y, z] = array(&node["scale"], [1.; 3])?;
                ob.write("rotation_mode", Arg::Str("QUATERNION"))?;
                ob.write("location", Arg::Array(&loc))?;
                ob.write("rotation_quaternion", Arg::Array(&q))?;
                ob.write("scale", Arg::Array(&[x, z, y]))?;
            } else {
                set_transform(ob, m)?;
            }
            extras(ob, &node["extras"])?;
            if objects[i].is_none() {
                names.push(ob.string("name")?);
            }
            objects[i] = Some(ob);
        }
        for (i, &parent) in parents.iter().enumerate() {
            if let (Some(ob), Some(p)) = (objects[i], parent)
                && (nodes[i]["skin"].is_null() || ob.string("type")? == "EMPTY")
            {
                if let Some(parent) = objects[p] {
                    ob.set_ptr("parent", Some(parent))?;
                } else if let Some(rig) = skeletons.iter().find(|rig| rig.ids.contains(&p)) {
                    ob.set_ptr("parent", Some(rig.ob))?;
                    ob.write("parent_type", Arg::Str("BONE"))?;
                    let mut loc =
                        motion::local_translation(transform(&nodes[i])?.w_axis.truncate(), true);
                    loc.y -= rig.lengths[rig.ids.iter().position(|&j| j == p).unwrap()];
                    ob.write("location", Arg::Array(&loc.to_array()))?;
                    let q = motion::BASIS.conjugate()
                        * Quat::from_array(
                            ob.array("rotation_quaternion")?
                                .try_into()
                                .map(|[w, x, y, z]: [f32; 4]| [x, y, z, w])
                                .map_err(|_| "bad rotation")?,
                        );
                    ob.write("rotation_quaternion", Arg::Array(&[q.w, q.x, q.y, q.z]))?;
                    ob.write(
                        "parent_bone",
                        Arg::Str(&rig.names[rig.ids.iter().position(|&j| j == p).unwrap()]),
                    )?;
                }
            }
        }
        if options["disable_bone_shape"] != true && !skeletons.is_empty() {
            motion::display(engine, &skeletons)?;
        }
        let anim = motion::animate(&input, &objects, &mesh_objects, &skeletons, scene, &mats);
        scene.frame_set(frame, sub)?;
        anim?;
        let selected = names.iter().collect::<HashSet<_>>();
        for ob in ctx.ptr("view_layer")?.ptr("objects")?.items()? {
            ob.exec(
                "select_set",
                &[Arg::Bool(selected.contains(&ob.string("name")?))],
            )?;
        }
        if let Some(active) = objects.iter().flatten().next() {
            ctx.ptr("view_layer")?
                .ptr("objects")?
                .set_ptr("active", Some(*active))?;
        }
        engine.depsgraph_update().map_err(|e| e.message)?;
        Ok(
            json!({"path":path,"link":false,"override":false,"loaded_count":names.len(),"datablocks":{"objects":names},"libraries":[],"shadowed":[]}),
        )
    })();
    if result.is_err() {
        for (collection, before) in existing {
            for item in collection.items()? {
                if !before.contains(&item.0.to_bits()) {
                    collection.exec("remove", &[Arg::Ptr(item), Arg::Bool(true)])?;
                }
            }
        }
        scene.frame_set(frame, sub)?;
        engine.depsgraph_update().map_err(|e| e.message)?;
        layer.set_ptr("active", active)?;
        for ob in selected {
            ob.exec("select_set", &[Arg::Bool(true)])?;
        }
    }
    result
}
