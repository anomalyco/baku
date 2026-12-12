//! FBX animation stacks, layers and curves: reuses shared action discovery and
//! state restoration in `asset::scene::animation`, matching Blender's per-object
//! `<object>|<action>` stack convention, compatible action matching, XYZ Euler
//! continuity, collinear keyframe simplification, blend shape `DeformPercent`
//! (0..100), and camera focal animation.

use std::collections::{BTreeSet, HashSet};

use blender_sys::BlenderEngine;
use glam::DMat4;
use ufbx_write::{KEYFRAME_LINEAR, KTIME_SECOND, Node, Vec3, make_euler_continuous_deg};

use super::super::scene::{self, Result, animation as shared, rna::R};
use super::{FbxCtx, FbxObject, decompose_fbx, dinverse, f32_to_dmat4, object_fbx_matrix};

const EPSILON: f64 = 1e-4;
const SPARSE_SPAN_THRESHOLD: i64 = 10_000;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum TargetKey {
    NodeTrs(u64),
    Morph(u64),
    CameraFocal(u64),
    CameraFocusDist(u64),
}

enum SampledChannel {
    NodeTrs {
        node: Node,
        t_keys: Option<Vec<(i64, Vec3)>>,
        r_keys: Option<Vec<(i64, Vec3)>>,
        s_keys: Option<Vec<(i64, Vec3)>>,
    },
    Morph {
        channel_id: u64,
        keys: Vec<(i64, f64)>,
    },
    CameraProp {
        cam_id: u64,
        prop: &'static str,
        keys: Vec<(i64, f64)>,
    },
}

struct Clip {
    name: String,
    start_ktime: i64,
    end_ktime: i64,
    channels: Vec<SampledChannel>,
    seen: HashSet<TargetKey>,
}

pub(super) fn write(
    ctx: &mut FbxCtx<'_>,
    engine: &BlenderEngine,
    scene: R,
    objects: &[FbxObject],
    range: Option<(i64, i64)>,
) -> Result<()> {
    let targets: Vec<shared::AnimTarget> = objects
        .iter()
        .map(|o| shared::AnimTarget {
            ob: o.ob,
            is_armature: o.ob_type == "ARMATURE",
            has_morphs: !o.morphs.is_empty(),
        })
        .collect();
    let (mut plans, mut saved) = shared::collect_plans(&mut ctx.warnings, &targets)?;

    add_compatible_object_actions(&mut plans, objects)?;
    add_camera_data_actions(&mut plans, &mut saved, objects)?;

    if plans.is_empty() {
        return Ok(());
    }

    let _restore = shared::Restore(saved);
    let fps = scene::frames_per_second(scene) as f64;
    let mut clips: Vec<Clip> = Vec::new();

    for (index, plan) in plans {
        let Some(object) = objects.get(index) else {
            continue;
        };
        let Some(act_range) = shared::action_range(plan.action, range)? else {
            continue;
        };
        if let Err(error) = shared::activate(&plan) {
            ctx.warnings.push(format!(
                "animation '{}' could not be made active: {error}",
                plan.name
            ));
            continue;
        }

        let (channels, t_start, t_end) = sample_plan(
            engine,
            ctx.global_matrix,
            ctx.global_scale,
            object,
            objects,
            &plan,
            act_range,
            fps,
        )?;
        if channels.is_empty() {
            continue;
        }

        let stack_name = format!("{}|{}", object.name, plan.name);
        let at = match clips.iter().position(|c| c.name == stack_name) {
            Some(at) => at,
            None => {
                clips.push(Clip {
                    name: stack_name,
                    start_ktime: t_start,
                    end_ktime: t_end,
                    channels: Vec::new(),
                    seen: HashSet::new(),
                });
                clips.len() - 1
            }
        };
        let clip = &mut clips[at];
        clip.start_ktime = clip.start_ktime.min(t_start);
        clip.end_ktime = clip.end_ktime.max(t_end);
        for ch in channels {
            let key = match &ch {
                SampledChannel::NodeTrs { node, .. } => TargetKey::NodeTrs(node.0),
                SampledChannel::Morph { channel_id, .. } => TargetKey::Morph(*channel_id),
                SampledChannel::CameraProp { cam_id, prop, .. } => {
                    if *prop == "FocalLength" {
                        TargetKey::CameraFocal(*cam_id)
                    } else {
                        TargetKey::CameraFocusDist(*cam_id)
                    }
                }
            };
            if clip.seen.insert(key) {
                clip.channels.push(ch);
            }
        }
    }

    clips.retain(|c| !c.channels.is_empty());
    clips.sort_by(|a, b| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then_with(|| a.name.cmp(&b.name))
    });

    for (idx, clip) in clips.into_iter().enumerate() {
        let stack = ctx.fbx.create_anim_stack(&clip.name);
        ctx.fbx
            .anim_stack_set_time_range(stack, clip.start_ktime, clip.end_ktime);
        if idx == 0 {
            ctx.fbx.set_active_anim_stack(stack);
        }
        let layer = ctx.fbx.create_anim_layer(stack, &clip.name);
        for ch in clip.channels {
            match ch {
                SampledChannel::NodeTrs {
                    node,
                    t_keys,
                    r_keys,
                    s_keys,
                } => {
                    if let Some(keys) = t_keys {
                        let prop = ctx.fbx.node_animate_translation(node, layer);
                        for (t, v) in keys {
                            ctx.fbx.anim_add_keyframe_vec3(prop, t, v, KEYFRAME_LINEAR);
                        }
                        ctx.fbx.anim_finish_keyframes(prop);
                    }
                    if let Some(keys) = r_keys {
                        let prop = ctx.fbx.node_animate_rotation(node, layer);
                        for (t, v) in keys {
                            ctx.fbx.anim_add_keyframe_vec3(prop, t, v, KEYFRAME_LINEAR);
                        }
                        ctx.fbx.anim_finish_keyframes(prop);
                    }
                    if let Some(keys) = s_keys {
                        let prop = ctx.fbx.node_animate_scaling(node, layer);
                        for (t, v) in keys {
                            ctx.fbx.anim_add_keyframe_vec3(prop, t, v, KEYFRAME_LINEAR);
                        }
                        ctx.fbx.anim_finish_keyframes(prop);
                    }
                }
                SampledChannel::Morph { channel_id, keys } => {
                    let prop = ctx.fbx.animate_prop(channel_id, "DeformPercent", layer);
                    for (t, v) in keys {
                        ctx.fbx.anim_add_keyframe_real(prop, t, v, KEYFRAME_LINEAR);
                    }
                    ctx.fbx.anim_finish_keyframes(prop);
                }
                SampledChannel::CameraProp { cam_id, prop, keys } => {
                    let anim = ctx.fbx.animate_prop(cam_id, prop, layer);
                    for (t, v) in keys {
                        ctx.fbx.anim_add_keyframe_real(anim, t, v, KEYFRAME_LINEAR);
                    }
                    ctx.fbx.anim_finish_keyframes(anim);
                }
            }
        }
    }

    Ok(())
}

fn add_compatible_object_actions(
    plans: &mut Vec<(usize, shared::Plan)>,
    objects: &[FbxObject],
) -> Result<()> {
    let library = R::data()?.ptr("actions")?.items()?;
    if library.is_empty() {
        return Ok(());
    }
    let mut existing: HashSet<(usize, u64, u8)> = plans
        .iter()
        .map(|(idx, p)| (*idx, p.action.0.to_bits(), p.target.key()))
        .collect();

    for (index, obj) in objects.iter().enumerate() {
        let Some(data) = obj.ob.opt("animation_data")? else {
            continue;
        };
        let bone_names: HashSet<&str> = obj.joints.iter().map(|j| j.name.as_str()).collect();
        for &action in &library {
            let bits = action.0.to_bits();
            if existing.contains(&(index, bits, shared::Target::Object.key())) {
                continue;
            }
            for slot in shared::children(action, "slots") {
                if slot.string("target_id_type").ok().as_deref() != Some("OBJECT") {
                    continue;
                }
                let Some(paths) = shared::fcurves(action, Some(slot)) else {
                    continue;
                };
                if paths.is_empty() {
                    continue;
                }
                if paths
                    .iter()
                    .all(|p| path_valid_for_object(p, obj.ob_type == "ARMATURE", &bone_names))
                {
                    let name = action.string("name")?;
                    if existing.insert((index, bits, shared::Target::Object.key())) {
                        plans.push((
                            index,
                            shared::Plan {
                                data,
                                action,
                                slot: Some(slot),
                                target: shared::Target::Object,
                                name,
                            },
                        ));
                    }
                    break;
                }
            }
        }
    }
    Ok(())
}

fn path_valid_for_object(path: &str, is_armature: bool, bones: &HashSet<&str>) -> bool {
    if matches!(
        path,
        "location"
            | "rotation_euler"
            | "rotation_quaternion"
            | "rotation_axis_angle"
            | "scale"
            | "delta_location"
            | "delta_rotation_euler"
            | "delta_rotation_quaternion"
            | "delta_scale"
            | "hide_viewport"
            | "hide_render"
    ) {
        return true;
    }
    if is_armature
        && let Some(rest) = path.strip_prefix("pose.bones[\"")
        && let Some(end) = rest.find("\"]")
    {
        let bone_name = &rest[..end];
        return bones.contains(bone_name);
    }
    false
}

fn add_camera_data_actions(
    plans: &mut Vec<(usize, shared::Plan)>,
    saved: &mut Vec<shared::Saved>,
    objects: &[FbxObject],
) -> Result<()> {
    let mut existing: HashSet<(usize, u64)> = plans
        .iter()
        .map(|(idx, p)| (*idx, p.action.0.to_bits()))
        .collect();
    for (index, obj) in objects.iter().enumerate() {
        if obj.camera.is_none() {
            continue;
        }
        let Ok(cam_data) = obj.ob.ptr("data") else {
            continue;
        };
        let Some(anim_data) = cam_data.opt("animation_data")? else {
            continue;
        };
        saved.push(shared::Saved::capture(anim_data));
        let Some(action) = anim_data.opt("action")? else {
            continue;
        };
        let slot = anim_data.opt("action_slot").ok().flatten();
        let bits = action.0.to_bits();
        if existing.insert((index, bits)) {
            let name = action.string("name")?;
            plans.push((
                index,
                shared::Plan {
                    data: anim_data,
                    action,
                    slot,
                    target: shared::Target::Object,
                    name,
                },
            ));
        }
    }
    Ok(())
}

fn frame_to_ktime(frame: i64, start_frame: i64, fps: f64) -> i64 {
    let sec = ((frame - start_frame) as f64) / fps;
    (sec * (KTIME_SECOND as f64)).round() as i64
}

/// For huge sparse actions (> 10k frames, e.g. 1M-frame test fixtures), collect actual
/// keyframe frame numbers from the action's fcurves instead of stepping 1M identical frames.
fn sample_frames(plan: &shared::Plan, range: shared::Range) -> Vec<i64> {
    let span = range.end - range.start;
    if span <= SPARSE_SPAN_THRESHOLD {
        return (range.start..=range.end).collect();
    }
    let mut frames = BTreeSet::new();
    frames.insert(range.start);
    frames.insert(range.end);
    if let Some(curves) = shared::action_fcurves(plan.action, plan.slot) {
        for fcu in curves {
            if let Ok(kps) = fcu.ptr("keyframe_points")
                && let Ok(coords) = kps.floats("co", 2)
            {
                for pair in coords.as_chunks::<2>().0 {
                    let f = pair[0].round() as i64;
                    if f >= range.start && f <= range.end {
                        frames.insert(f);
                    }
                }
            }
        }
    }
    frames.into_iter().collect()
}

#[allow(clippy::too_many_arguments)]
fn sample_plan(
    engine: &BlenderEngine,
    global_matrix: DMat4,
    global_scale: f64,
    object: &FbxObject,
    objects: &[FbxObject],
    plan: &shared::Plan,
    range: shared::Range,
    fps: f64,
) -> Result<(Vec<SampledChannel>, i64, i64)> {
    if plan.target == shared::Target::Object && object.skinned {
        return Ok((Vec::new(), 0, 0));
    }

    let parent_type = object.parent_idx.map(|p| objects[p].ob_type.as_str());

    let flags = match plan.target {
        shared::Target::Object => shared::object_flags(plan.action, plan.slot),
        shared::Target::Shape => shared::Flags::default(),
    };
    let cam_data = if plan.target == shared::Target::Object && object.camera.is_some() {
        object.ob.ptr("data").ok()
    } else {
        None
    };

    let pose_handles = if plan.target == shared::Target::Object && !object.joints.is_empty() {
        let bones = object.ob.ptr("pose")?.ptr("bones")?;
        let handles = object
            .joints
            .iter()
            .map(|j| {
                bones
                    .named(&j.name)?
                    .ok_or_else(|| format!("missing pose bone '{}'", j.name))
            })
            .collect::<Result<Vec<R>>>()?;
        Some(handles)
    } else {
        None
    };

    let frames = sample_frames(plan, range);
    let mut times: Vec<i64> = Vec::with_capacity(frames.len());
    let mut obj_t: Vec<Vec3> = Vec::new();
    let mut obj_r: Vec<Vec3> = Vec::new();
    let mut obj_s: Vec<Vec3> = Vec::new();
    let mut bone_t: Vec<Vec<Vec3>> = vec![Vec::new(); object.joints.len()];
    let mut bone_r: Vec<Vec<Vec3>> = vec![Vec::new(); object.joints.len()];
    let mut bone_s: Vec<Vec<Vec3>> = vec![Vec::new(); object.joints.len()];
    let mut morph_vals: Vec<Vec<f64>> = vec![Vec::new(); object.morphs.len()];
    let mut cam_lens: Vec<f64> = Vec::new();
    let mut cam_focus: Vec<f64> = Vec::new();

    let start_origin = range.start;
    for frame in frames {
        let current = i32::try_from(frame)
            .map_err(|_| format!("frame {frame} is outside Blender's frame range"))?;
        engine.scene_set_frame(current).map_err(|e| e.message)?;
        let ktime = frame_to_ktime(frame, start_origin, fps);
        times.push(ktime);

        match plan.target {
            shared::Target::Shape => {
                for (i, m) in object.morphs.iter().enumerate() {
                    morph_vals[i].push((m.key.num("value")? as f64) * 100.0);
                }
            }
            shared::Target::Object => {
                let m = object_fbx_matrix(
                    global_matrix,
                    object.ob,
                    &object.ob_type,
                    parent_type,
                    object.bone_parent_length,
                    object.parent_idx.is_none(),
                )?;
                let (t, mut r, s) = decompose_fbx(m);
                if let Some(&prev_r) = obj_r.last() {
                    r = make_euler_continuous_deg(prev_r, r);
                }
                obj_t.push(t);
                obj_r.push(r);
                obj_s.push(s);

                if let Some(cd) = cam_data {
                    cam_lens.push(cd.num("lens").unwrap_or(50.0) as f64);
                    let focus = cd
                        .opt("dof")
                        .ok()
                        .flatten()
                        .and_then(|d| d.num("focus_distance").ok())
                        .unwrap_or(10.0) as f64;
                    cam_focus.push(focus * 1000.0 * global_scale);
                }

                if let Some(handles) = &pose_handles {
                    let poses: Vec<DMat4> = handles
                        .iter()
                        .map(|pb| pb.matrix("matrix").map(f32_to_dmat4))
                        .collect::<Result<_>>()?;
                    for (bi, (joint, &pose)) in object.joints.iter().zip(&poses).enumerate() {
                        let local = match joint.parent {
                            Some(p) => dinverse(poses[p]) * pose,
                            None => pose,
                        };
                        let (bt, mut br, bs) = decompose_fbx(local);
                        if let Some(&prev_br) = bone_r[bi].last() {
                            br = make_euler_continuous_deg(prev_br, br);
                        }
                        bone_t[bi].push(bt);
                        bone_r[bi].push(br);
                        bone_s[bi].push(bs);
                    }
                }
            }
        }
    }

    let t_start = times.first().copied().unwrap_or(0);
    let t_end = times.last().copied().unwrap_or(0);
    let mut channels = Vec::new();

    match plan.target {
        shared::Target::Shape => {
            for (i, m) in object.morphs.iter().enumerate() {
                let keys = simplify_scalar(&times, &morph_vals[i], true);
                if !keys.is_empty() {
                    channels.push(SampledChannel::Morph {
                        channel_id: m.channel.0,
                        keys,
                    });
                }
            }
        }
        shared::Target::Object => {
            let t_keys = simplify_vec3(&times, &obj_t, flags.translation);
            let r_keys = simplify_vec3(&times, &obj_r, flags.rotation);
            let s_keys = simplify_vec3(&times, &obj_s, flags.scale);
            if t_keys.is_some() || r_keys.is_some() || s_keys.is_some() {
                channels.push(SampledChannel::NodeTrs {
                    node: object.node,
                    t_keys,
                    r_keys,
                    s_keys,
                });
            }
            if let Some(cam) = object.camera {
                let lens_keys = simplify_scalar(&times, &cam_lens, false);
                if !lens_keys.is_empty() {
                    channels.push(SampledChannel::CameraProp {
                        cam_id: cam.0,
                        prop: "FocalLength",
                        keys: lens_keys,
                    });
                }
                let focus_keys = simplify_scalar(&times, &cam_focus, false);
                if !focus_keys.is_empty() {
                    channels.push(SampledChannel::CameraProp {
                        cam_id: cam.0,
                        prop: "FocusDistance",
                        keys: focus_keys,
                    });
                }
            }
            if pose_handles.is_some() {
                for (bi, joint) in object.joints.iter().enumerate() {
                    let t_keys = simplify_vec3(&times, &bone_t[bi], true);
                    let r_keys = simplify_vec3(&times, &bone_r[bi], true);
                    let s_keys = simplify_vec3(&times, &bone_s[bi], true);
                    if t_keys.is_some() || r_keys.is_some() || s_keys.is_some() {
                        channels.push(SampledChannel::NodeTrs {
                            node: joint.node,
                            t_keys,
                            r_keys,
                            s_keys,
                        });
                    }
                }
            }
        }
    }

    Ok((channels, t_start, t_end))
}

fn is_vec3_constant(values: &[Vec3]) -> bool {
    let Some(first) = values.first() else {
        return true;
    };
    values.iter().all(|v| {
        (v.x - first.x).abs() < EPSILON
            && (v.y - first.y).abs() < EPSILON
            && (v.z - first.z).abs() < EPSILON
    })
}

/// Drops redundant interior collinear samples while keeping start/end and inflection keys.
fn simplify_vec3(times: &[i64], values: &[Vec3], keep_constant: bool) -> Option<Vec<(i64, Vec3)>> {
    if times.is_empty() || values.len() != times.len() {
        return None;
    }
    if is_vec3_constant(values) {
        if !keep_constant {
            return None;
        }
        return if times.len() >= 2 {
            Some(vec![
                (times[0], values[0]),
                (*times.last().unwrap(), *values.last().unwrap()),
            ])
        } else {
            Some(vec![(times[0], values[0])])
        };
    }
    let n = times.len();
    if n <= 2 {
        return Some(times.iter().copied().zip(values.iter().copied()).collect());
    }
    let mut out = Vec::with_capacity(n);
    out.push((times[0], values[0]));
    let mut last_kept = 0usize;
    for i in 1..(n - 1) {
        let t0 = times[last_kept] as f64;
        let t1 = times[i] as f64;
        let t2 = times[i + 1] as f64;
        let dt = t2 - t0;
        let alpha = if dt.abs() > 0.0 { (t1 - t0) / dt } else { 0.0 };
        let v0 = values[last_kept];
        let v1 = values[i];
        let v2 = values[i + 1];
        let interp = |a: f64, b: f64| a + (b - a) * alpha;
        let diff_x = (v1.x - interp(v0.x, v2.x)).abs();
        let diff_y = (v1.y - interp(v0.y, v2.y)).abs();
        let diff_z = (v1.z - interp(v0.z, v2.z)).abs();
        let tol = |val: f64| 1e-4 * val.abs().max(1.0);
        if diff_x > tol(v1.x) || diff_y > tol(v1.y) || diff_z > tol(v1.z) {
            out.push((times[i], v1));
            last_kept = i;
        }
    }
    out.push((times[n - 1], values[n - 1]));
    Some(out)
}

fn simplify_scalar(times: &[i64], values: &[f64], keep_constant: bool) -> Vec<(i64, f64)> {
    if times.is_empty() || values.len() != times.len() {
        return Vec::new();
    }
    let first = values[0];
    let constant = values.iter().all(|&v| (v - first).abs() < EPSILON);
    if constant {
        if !keep_constant {
            return Vec::new();
        }
        return if times.len() >= 2 {
            vec![
                (times[0], values[0]),
                (*times.last().unwrap(), *values.last().unwrap()),
            ]
        } else {
            vec![(times[0], values[0])]
        };
    }
    let n = times.len();
    if n <= 2 {
        return times.iter().copied().zip(values.iter().copied()).collect();
    }
    let mut out = Vec::with_capacity(n);
    out.push((times[0], values[0]));
    let mut last_kept = 0usize;
    for i in 1..(n - 1) {
        let t0 = times[last_kept] as f64;
        let t1 = times[i] as f64;
        let t2 = times[i + 1] as f64;
        let dt = t2 - t0;
        let alpha = if dt.abs() > 0.0 { (t1 - t0) / dt } else { 0.0 };
        let interp = values[last_kept] + (values[i + 1] - values[last_kept]) * alpha;
        if (values[i] - interp).abs() > 1e-4 * values[i].abs().max(1.0) {
            out.push((times[i], values[i]));
            last_kept = i;
        }
    }
    out.push((times[n - 1], values[n - 1]));
    out
}
