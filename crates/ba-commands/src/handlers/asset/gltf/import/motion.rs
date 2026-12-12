use super::super::skin::{inverse, product};
use super::{
    AXIS, Arg, Input, R, Result, Value, id, index, items, new_object, position, rotation, transform,
};
use blender_sys::BlenderEngine;
use glam::{Mat4, Quat, Vec3};
const HALF: f32 = std::f32::consts::FRAC_1_SQRT_2;
pub(super) const BASIS: Quat = Quat::from_xyzw(HALF, 0., 0., HALF);
fn rotate(q: Quat, v: Vec3) -> Vec3 {
    (q * Quat::from_xyzw(v.x, v.y, v.z, 0.) * q.conjugate()).xyz()
}
fn blender_rotation(q: Quat) -> Quat {
    Quat::from_xyzw(q.x, -q.z, q.y, q.w)
}
fn local_rotation(q: Quat, child: bool) -> Quat {
    let r = blender_rotation(q);
    if child { BASIS.conjugate() * r } else { r }
}
pub(super) fn local_translation(v: Vec3, child: bool) -> Vec3 {
    let v = Vec3::new(v.x, -v.z, v.y);
    if child {
        rotate(BASIS.conjugate(), v)
    } else {
        v
    }
}
use std::collections::HashMap;

pub(super) struct Skeleton {
    pub ob: R,
    pub parent: Option<usize>,
    pub ids: Vec<usize>,
    pub names: Vec<String>,
    pub deform: Vec<Mat4>,
    edit: Vec<(Vec3, Quat, bool)>,
    pub lengths: Vec<f32>,
}

pub(super) fn skeleton(
    engine: &BlenderEngine,
    input: &Input,
    idx: usize,
    skin: &Value,
    parents: &[Option<usize>],
    guess_bind: bool,
) -> Result<Skeleton> {
    let nodes = items(&input.root["nodes"]);
    let ids = items(&skin["joints"])
        .iter()
        .map(index)
        .collect::<Result<Vec<_>>>()?;
    if ids.is_empty() || ids.iter().any(|&i| i >= nodes.len()) {
        return Err("invalid glTF joints".into());
    }
    let lookup = ids
        .iter()
        .enumerate()
        .map(|(i, &j)| (j, i))
        .collect::<HashMap<_, _>>();
    let parent = ids
        .iter()
        .filter_map(|&j| parents[j])
        .find(|j| !lookup.contains_key(j))
        .filter(|&j| nodes[j]["mesh"].is_null());
    let name = parent
        .and_then(|i| nodes[i]["name"].as_str())
        .or_else(|| skin["name"].as_str())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("Armature_{idx}"));
    // Infer joint-local rest transforms from inverse binds when both
    // endpoints are known. The animated node TRS is the pose, not the bind.
    let ibm = if let Some(id) = id(&skin["inverseBindMatrices"])? {
        let values = input.floats(id, 16)?;
        if values.len() != ids.len() * 16 {
            return Err("inverse bind matrix count mismatch".into());
        }
        values
            .as_chunks::<16>()
            .0
            .iter()
            .map(Mat4::from_cols_array)
            .collect::<Vec<_>>()
    } else {
        vec![]
    };
    let mut bind = vec![];
    let mut edit = vec![];
    for (i, &j) in ids.iter().enumerate() {
        let mut local = transform(&nodes[j])?;
        let mut inferred = false;
        if guess_bind && let Some(m) = ibm.get(i) {
            let parent_bind = match parents[j] {
                Some(p) if lookup.contains_key(&p) => Some(ibm[lookup[&p]]),
                None => Some(Mat4::IDENTITY),
                Some(p) if skin["skeleton"] == p || skin["skeleton"] == j => Some(Mat4::IDENTITY),
                _ => None,
            };
            if let Some(parent) = parent_bind {
                if m.determinant() == 0. {
                    return Err("singular inverse bind matrix".into());
                }
                local = product(parent, inverse(*m));
                inferred = true;
            }
        }
        let (_, q, t) = local.to_scale_rotation_translation();
        let q = if !inferred && nodes[j]["rotation"].is_array() {
            Quat::from_array(super::array(&nodes[j]["rotation"], [0., 0., 0., 1.])?)
        } else {
            q.normalize()
        };
        let child = parents[j].is_some_and(|p| lookup.contains_key(&p));
        let r = local_rotation(q, child) * BASIS;
        edit.push((local_translation(t, child), r, child));
        bind.push(glam::DMat4::from_rotation_translation(q.as_dquat(), t.as_dvec3()).as_mat4());
    }
    let mut world = Vec::with_capacity(ids.len());
    let mut lengths = vec![0.; ids.len()];
    for (i, &j) in ids.iter().enumerate() {
        let mut m = bind[i];
        let mut p = parents[j];
        while let Some(&idx) = p.and_then(|p| lookup.get(&p)) {
            m = bind[idx] * m;
            p = parents[ids[idx]];
        }
        world.push(m);
        lengths[i] = items(&nodes[j]["children"])
            .iter()
            .filter_map(|v| lookup.get(&(v.as_u64()? as usize)))
            .map(|&child| bind[child].w_axis.truncate().length())
            .filter(|&d| d > 0.004)
            .reduce(f32::min)
            .unwrap_or(0.);
    }
    for (i, &j) in ids.iter().enumerate() {
        let mut root = i;
        let mut p = parents[j];
        while lengths[root] == 0.
            && let Some(&idx) = p.and_then(|p| lookup.get(&p))
        {
            root = idx;
            p = parents[ids[idx]];
        }
        if lengths[i] == 0. {
            let fallback = bind[root].w_axis.truncate().length();
            lengths[i] = if lengths[root] > 0. {
                lengths[root]
            } else if fallback > 0.004 {
                fallback
            } else {
                1.
            };
        }
    }
    let deform = world
        .iter()
        .enumerate()
        .map(|(i, &m)| AXIS.transpose() * m * ibm.get(i).copied().unwrap_or(Mat4::IDENTITY) * AXIS)
        .collect();
    let rig = R::data()?
        .ptr("armatures")?
        .make("new", &[Arg::Str(&name)])?;
    let ob = new_object(&name, Some(rig))?;
    engine.depsgraph_update().map_err(|e| e.message)?;
    R::context()?
        .ptr("view_layer")?
        .ptr("objects")?
        .set_ptr("active", Some(ob))?;
    ob.exec("select_set", &[Arg::Bool(true)])?;
    let mode = |name: &str| -> Result<()> {
        let out = engine
            .op_call_json(
                "OBJECT_OT_mode_set",
                &format!(r#"{{"mode":"{name}"}}"#),
                None,
            )
            .map_err(|e| e.message)?;
        let result: Value = serde_json::from_str(&out).map_err(|e| e.to_string())?;
        if result["ok"] != true {
            return Err(format!("cannot switch armature to {name}: {out}"));
        }
        Ok(())
    };
    mode("EDIT")?;
    let mut names = Vec::new();
    let setup = (|| {
        let bones = rig.ptr("edit_bones")?;
        let mut made = vec![];
        let mut matrices = vec![];
        for &joint in &ids {
            let default = format!("Bone_{joint}");
            let bone = bones.make(
                "new",
                &[Arg::Str(nodes[joint]["name"].as_str().unwrap_or(&default))],
            )?;
            names.push(bone.string("name")?);
            // For the BLENDER bone heuristic each local rotation receives
            // a quarter turn, undone by the child's pre-rotation. Keep the
            // same float precision as mathutils when building the edit pose.
            let mut path = vec![lookup[&joint]];
            let mut p = parents[joint];
            while let Some(&idx) = p.and_then(|p| lookup.get(&p)) {
                path.push(idx);
                p = parents[ids[idx]];
            }
            let mut matrix = Mat4::IDENTITY;
            for i in path.into_iter().rev() {
                let (t, q, _) = edit[i];
                matrix = product(
                    matrix,
                    glam::DMat4::from_rotation_translation(q.as_dquat(), t.as_dvec3()).as_mat4(),
                );
            }
            matrices.push(matrix);
            made.push(bone);
        }
        for (i, &joint) in ids.iter().enumerate() {
            let bone = made[i];
            let matrix = matrices[i];
            let head = matrix.w_axis.truncate();
            let scale = parent
                .map(|p| transform(&nodes[p]))
                .transpose()?
                .unwrap_or(Mat4::IDENTITY)
                .to_scale_rotation_translation()
                .0
                .max_element();
            let length = lengths[i] / scale.max(1e-6);
            let tail = head + matrix.y_axis.truncate();
            bone.write("head", Arg::Array(&head.to_array()))?;
            bone.write("tail", Arg::Array(&tail.to_array()))?;
            bone.write("length", Arg::Num(length as f64))?;
            bone.exec(
                "align_roll",
                &[Arg::Array(
                    &((matrix.z_axis.truncate() + head) - head)
                        .normalize()
                        .to_array(),
                )],
            )?;
            if let Some(p) = parents[joint].and_then(|j| lookup.get(&j)) {
                bone.set_ptr("parent", Some(made[*p]))?;
            }
        }
        Ok::<(), String>(())
    })();
    mode("OBJECT")?;
    setup?;
    let bones = ob.ptr("pose")?.ptr("bones")?;
    for (i, &joint) in ids.iter().enumerate() {
        let pose = bones.named(&names[i])?.ok_or("missing pose bone")?;
        let (et, er, child) = edit[i];
        let (mut scale, mut rot, loc) = transform(&nodes[joint])?.to_scale_rotation_translation();
        if nodes[joint]["matrix"].is_null() {
            scale = Vec3::from_array(super::array(&nodes[joint]["scale"], [1.; 3])?);
            rot = Quat::from_array(super::array(&nodes[joint]["rotation"], [0., 0., 0., 1.])?);
        }
        let t = rotate(er.conjugate(), local_translation(loc, child) - et);
        let q = er.conjugate() * (local_rotation(rot, child) * BASIS);
        pose.write("location", Arg::Array(&t.to_array()))?;
        pose.write("rotation_mode", Arg::Str("QUATERNION"))?;
        pose.write("rotation_quaternion", Arg::Array(&[q.w, q.x, q.y, q.z]))?;
        pose.write("scale", Arg::Array(&scale.to_array()))?;
        super::extras(pose, &nodes[joint]["extras"])?;
    }
    Ok(Skeleton {
        edit,
        deform,
        lengths,
        ob,
        parent,
        ids,
        names,
    })
}

pub(super) fn animate(
    input: &Input,
    objects: &[Option<R>],
    mesh_objects: &[Option<R>],
    rigs: &[Skeleton],
    scene: R,
    mats: &[R],
) -> Result<()> {
    let render = scene.ptr("render")?;
    let fps = render.num("fps")? / render.num("fps_base")?;
    for (clip, anim) in items(&input.root["animations"]).iter().enumerate() {
        let mut slots = HashMap::new();
        let name = anim["name"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("Animation_{clip}"));
        let action = R::data()?.ptr("actions")?.make("new", &[Arg::Str(&name)])?;
        let layer = action.ptr("layers")?.make("new", &[Arg::Str("layer0")])?;
        let strip = layer.ptr("strips")?.make("new", &[Arg::Str("KEYFRAME")])?;
        super::pointers::material(input, anim, mats, action, strip, fps)?;
        let mut channels = items(&anim["channels"]).to_vec();
        for c in &mut channels {
            if let Some((index, path)) = super::pointers::pointer(c)
                .and_then(|p| p.strip_prefix("/nodes/"))
                .and_then(|p| p.split_once('/'))
            {
                let index = index
                    .parse::<usize>()
                    .map_err(|_| "invalid animation node pointer")?;
                c["target"] = serde_json::json!({"node":index,"path":path});
            }
        }
        let mut expanded = vec![];
        for c in channels {
            if let Some(mesh) = super::pointers::pointer(&c)
                .and_then(|s| s.strip_prefix("/meshes/"))
                .and_then(|s| s.strip_suffix("/weights"))
                .and_then(|s| s.parse::<usize>().ok())
            {
                for (node, n) in items(&input.root["nodes"])
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| n["mesh"] == mesh)
                {
                    if n["weights"].is_array() {
                        continue;
                    }
                    let mut ch = c.clone();
                    ch["target"] = serde_json::json!({"node":node,"path":"weights"});
                    expanded.push(ch);
                }
            } else {
                expanded.push(c);
            }
        }
        let mut channels = expanded;
        channels.sort_by_key(|c| {
            let node = c["target"]["node"].as_u64().unwrap_or_default() as usize;
            let skinned = input.root["nodes"][node]["skin"].is_number();
            (skinned, node)
        });
        for channel in channels {
            let target = &channel["target"];
            let Some(node) = id(&target["node"])? else {
                continue;
            };
            let Some(path) = target["path"].as_str() else {
                continue;
            };
            let (mut owner, prefix) = if let Some(Some(ob)) = objects.get(node) {
                (*ob, String::new())
            } else if let Some((rig, bone)) = rigs.iter().find_map(|s| {
                s.ids
                    .iter()
                    .position(|&j| j == node)
                    .map(|i| (s, &s.names[i]))
            }) {
                (
                    rig.ob,
                    format!("pose.bones[{}].", serde_json::to_string(bone).unwrap()),
                )
            } else {
                return Err("animation target not found".into());
            };
            if path == "weights"
                && let Some(Some(mesh)) = mesh_objects.get(node)
            {
                owner = *mesh;
            }
            let obj_name = owner.string("name")?;
            let sampler = items(&anim["samplers"])
                .get(index(&channel["sampler"])?)
                .ok_or("invalid animation sampler")?;
            let times = input.floats(index(&sampler["input"])?, 1)?;
            let interp = sampler["interpolation"].as_str().unwrap_or("LINEAR");
            let cubic = interp == "CUBICSPLINE";
            let mut paths = Vec::new();
            let width = match path {
                "weights" => {
                    owner = owner.ptr("data")?.ptr("shape_keys")?;
                    for key in owner.ptr("key_blocks")?.items()?.iter().skip(1) {
                        paths.push((
                            format!(
                                "key_blocks[{}].value",
                                serde_json::to_string(&key.string("name")?).unwrap()
                            ),
                            0,
                        ));
                    }
                    paths.len()
                }
                "translation" | "scale" | "rotation" => {
                    let field = match path {
                        "translation" => "location",
                        "scale" => "scale",
                        _ => "rotation_quaternion",
                    };
                    let width = if path == "rotation" { 4 } else { 3 };
                    for i in 0..width {
                        paths.push((format!("{prefix}{field}"), i));
                    }
                    width
                }
                _ => continue,
            };
            let values = input.floats(
                index(&sampler["output"])?,
                if path == "weights" { 1 } else { width },
            )?;
            let stride = width * if cubic { 3 } else { 1 };
            if width == 0
                || times.is_empty()
                || times.len().checked_mul(stride) != Some(values.len())
            {
                return Err("invalid animation output count".into());
            }
            let (rest_translation, rest_rot, child) = rigs
                .iter()
                .find_map(|rig| rig.ids.iter().position(|&i| i == node).map(|i| rig.edit[i]))
                .unwrap_or((Vec3::ZERO, Quat::IDENTITY, false));
            let parent_bone = if prefix.is_empty() {
                rigs.iter().any(|rig| {
                    rig.ids.iter().any(|&i| {
                        items(&input.root["nodes"][i]["children"])
                            .iter()
                            .any(|j| *j == node)
                    })
                })
            } else {
                false
            };

            let (slot, bag) = if let Some(&pair) = slots.get(&owner.0.to_bits()) {
                pair
            } else {
                let slot = action.ptr("slots")?.make(
                    "new",
                    &[
                        Arg::Str(if path == "weights" { "KEY" } else { "OBJECT" }),
                        Arg::Str(&obj_name),
                    ],
                )?;
                let bag = strip.ptr("channelbags")?.make("new", &[Arg::Ptr(slot)])?;
                let ad = owner.call("animation_data_create", &[])?;
                if ad.opt("action")?.is_none() {
                    ad.set_ptr("action", Some(action))?;
                    ad.set_ptr("action_slot", Some(slot))?;
                } else {
                    let track = ad.ptr("nla_tracks")?.make("new", &[])?;
                    track.write("name", Arg::Str(&name))?;
                    let nla = track.ptr("strips")?.make(
                        "new",
                        &[
                            Arg::Str(&name),
                            Arg::Num(scene.int("frame_start")? as f64),
                            Arg::Ptr(action),
                        ],
                    )?;
                    nla.set_ptr("action_slot", Some(slot))?;
                    track.set_bool("mute", true)?;
                }
                slots.insert(owner.0.to_bits(), (slot, bag));
                (slot, bag)
            };
            let _ = slot;
            for (component, (field, idx)) in paths.iter().enumerate() {
                let curve = bag
                    .ptr("fcurves")?
                    .make("new", &[Arg::Str(field), Arg::Num(*idx as f64)])?;
                if path != "weights" {
                    let group_name = if prefix.is_empty() {
                        "Object Transforms".to_owned()
                    } else {
                        input.root["nodes"][node]["name"]
                            .as_str()
                            .unwrap_or("Bone")
                            .to_owned()
                    };
                    let groups = bag.ptr("groups")?;
                    let group = match groups.named(&group_name)? {
                        Some(group) => group,
                        None => groups.make("new", &[Arg::Str(&group_name)])?,
                    };
                    curve.set_ptr("group", Some(group))?;
                }
                let points = curve.ptr("keyframe_points")?;
                points.exec("add", &[Arg::Num(times.len() as f64)])?;
                let read = |row: &[f32]| match path {
                    "translation" if prefix.is_empty() => position(row)[component],
                    "rotation" if parent_bone => {
                        let q = local_rotation(Quat::from_slice(row), true);
                        [q.w, q.x, q.y, q.z][component]
                    }
                    "rotation" if prefix.is_empty() => rotation(row)[component],
                    "rotation" => {
                        let q = rest_rot.conjugate()
                            * (local_rotation(Quat::from_slice(row), child) * BASIS);
                        [q.w, q.x, q.y, q.z][component]
                    }
                    "translation" => rotate(
                        rest_rot.conjugate(),
                        local_translation(Vec3::from_slice(row), child) - rest_translation,
                    )[component],
                    "scale" if prefix.is_empty() => row[[0, 2, 1][component]],
                    _ => row[component],
                };
                let mut co = times
                    .iter()
                    .enumerate()
                    .flat_map(|(i, t)| {
                        [
                            t * fps,
                            read(&values[i * stride + if cubic { width } else { 0 }..]),
                        ]
                    })
                    .collect::<Vec<_>>();
                points.put("co", &mut co)?;
                // Blender's Keyframe.interpolation RNA enum: CONSTANT=0,
                // LINEAR=1. Cubic curves also need per-key handle coordinates.
                if !cubic {
                    points.put_ints(
                        "interpolation",
                        &mut vec![i32::from(interp != "STEP"); times.len()],
                    )?;
                    curve.invoke("update")?;
                    continue;
                }
                for (i, key) in points.items()?.iter().enumerate() {
                    key.write("interpolation", Arg::Str("BEZIER"))?;
                    let t = times[i];
                    let before = if i == 0 { 0. } else { (t - times[i - 1]) / 3. };
                    let after = if i + 1 == times.len() {
                        0.
                    } else {
                        (times[i + 1] - t) / 3.
                    };
                    let v = co[i * 2 + 1];
                    key.write("handle_left_type", Arg::Str("FREE"))?;
                    key.write("handle_right_type", Arg::Str("FREE"))?;
                    key.write(
                        "handle_left",
                        Arg::Array(&[(t - before) * fps, v - before * read(&values[i * stride..])]),
                    )?;
                    key.write(
                        "handle_right",
                        Arg::Array(&[
                            (t + after) * fps,
                            v + after * read(&values[i * stride + 2 * width..]),
                        ]),
                    )?;
                }
                curve.invoke("update")?;
            }
        }
    }
    Ok(())
}

pub(super) fn display(engine: &BlenderEngine, rigs: &[Skeleton]) -> Result<()> {
    let ctx = R::context()?;
    let collection_name = "glTF_not_exported";
    let collections = R::data()?.ptr("collections")?;
    let hidden = match collections.named(collection_name)? {
        Some(c) => c,
        None => {
            let c = collections.make("new", &[Arg::Str(collection_name)])?;
            ctx.ptr("scene")?
                .ptr("collection")?
                .ptr("children")?
                .exec("link", &[Arg::Ptr(c)])?;
            c.set_bool("hide_viewport", true)?;
            c.set_bool("hide_render", true)?;
            c
        }
    };
    engine
        .op_call_json(
            "MESH_OT_primitive_ico_sphere_add",
            r#"{"radius":1,"location":[0,0,0]}"#,
            None,
        )
        .map_err(|e| e.message)?;
    blender_sys::rna::sync(true);
    let shape = ctx.ptr("view_layer")?.ptr("objects")?.ptr("active")?;
    if shape.string("type")? != "MESH" {
        return Err("failed to create bone display object".into());
    }
    hidden.ptr("objects")?.exec("link", &[Arg::Ptr(shape)])?;
    ctx.ptr("collection")?
        .ptr("objects")?
        .exec("unlink", &[Arg::Ptr(shape)])?;
    for rig in rigs {
        for pose in rig.ob.ptr("pose")?.ptr("bones")?.items()? {
            pose.set_ptr("custom_shape", Some(shape))?;
            pose.set_bool("use_custom_shape_bone_size", false)?;
        }
    }
    Ok(())
}
