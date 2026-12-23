//! Native Blender 5.3 `import_anim.bvh` and `export_anim.bvh` over `NativeEngine`.

#[cfg(feature = "script")]
use crate::handlers::assets::{Journal, SessionFiles};
#[cfg(feature = "script")]
use crate::native_assets_ops::files::{FileHost, Output};
#[cfg(feature = "script")]
use crate::native_script_ops::HostIoCall;
use ba_core::dom::{Handle, Kind, NativeEngine, ShimError};
use ba_protocol::{CommandError, ErrorCode};
use glam::{DMat3, DMat4, DQuat, DVec3, EulerRot, Mat4, Vec3};
#[cfg(feature = "script")]
use serde_json::Value;
use serde_json::json;
use std::collections::HashMap;
use std::fmt::Write as _;
#[cfg(feature = "script")]
use std::path::Path;

/// Axis conversion matrix from source (forward, up) into Blender (+Y forward, +Z up).
pub fn axis_conversion(forward: &str, up: &str) -> Result<DMat4, String> {
    let parse = |s: &str| -> Result<(usize, f64), String> {
        let (sign, ch) = match s.as_bytes() {
            [b'-', c] => (-1.0, *c),
            [c] => (1.0, *c),
            _ => return Err(format!("invalid axis '{s}'")),
        };
        let idx = match ch {
            b'X' => 0,
            b'Y' => 1,
            b'Z' => 2,
            _ => return Err(format!("invalid axis '{s}'")),
        };
        Ok((idx, sign))
    };
    let (fa, fs) = parse(forward)?;
    let (ua, us) = parse(up)?;
    if fa == ua {
        return Err("axis_forward and axis_up cannot be the same axis".into());
    }
    let mut cols = [DVec3::ZERO; 3];
    cols[fa] = DVec3::new(0.0, fs, 0.0);
    cols[ua] = DVec3::new(0.0, 0.0, us);
    let rem = 3 - fa - ua;
    let (j, k) = if (rem + 1) % 3 == fa { (fa, ua) } else { (ua, fa) };
    cols[rem] = cols[j].cross(cols[k]);
    Ok(DMat4::from_cols(
        cols[0].extend(0.0),
        cols[1].extend(0.0),
        cols[2].extend(0.0),
        DVec3::ZERO.extend(1.0),
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Channel {
    XPos,
    YPos,
    ZPos,
    XRot,
    YRot,
    ZRot,
}

#[derive(Clone, Debug)]
struct BvhNode {
    name: String,
    parent: Option<usize>,
    offset: DVec3,
    end_site: Option<DVec3>,
    channels: Vec<Channel>,
    children: Vec<usize>,
}

#[derive(Clone, Debug)]
struct BvhFile {
    nodes: Vec<BvhNode>,
    frame_time: f64,
    frames: Vec<Vec<f64>>,
}

fn parse_bvh(text: &str) -> Result<BvhFile, String> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let mut pos = 0usize;
    let next = |pos: &mut usize| -> Result<&str, String> {
        let t = tokens
            .get(*pos)
            .copied()
            .ok_or_else(|| "unexpected end of BVH file".to_owned())?;
        *pos += 1;
        Ok(t)
    };
    let expect = |pos: &mut usize, word: &str| -> Result<(), String> {
        let t = next(pos)?;
        if !t.eq_ignore_ascii_case(word) {
            return Err(format!("BVH: expected '{word}', got '{t}'"));
        }
        Ok(())
    };
    let parse_f64 = |pos: &mut usize| -> Result<f64, String> {
        let t = next(pos)?;
        t.parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("BVH: invalid number '{t}'"))
    };

    expect(&mut pos, "HIERARCHY")?;
    let mut nodes: Vec<BvhNode> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut total_channels = 0usize;

    while pos < tokens.len() {
        let kw = tokens[pos];
        if kw.eq_ignore_ascii_case("MOTION") {
            pos += 1;
            break;
        }
        if kw.eq_ignore_ascii_case("ROOT") || kw.eq_ignore_ascii_case("JOINT") {
            pos += 1;
            let name = next(&mut pos)?.to_owned();
            expect(&mut pos, "{")?;
            let parent = stack.last().copied();
            let idx = nodes.len();
            nodes.push(BvhNode {
                name,
                parent,
                offset: DVec3::ZERO,
                end_site: None,
                channels: Vec::new(),
                children: Vec::new(),
            });
            if let Some(p) = parent {
                nodes[p].children.push(idx);
            }
            stack.push(idx);
        } else if kw.eq_ignore_ascii_case("OFFSET") {
            pos += 1;
            let x = parse_f64(&mut pos)?;
            let y = parse_f64(&mut pos)?;
            let z = parse_f64(&mut pos)?;
            let cur = *stack.last().ok_or("BVH: OFFSET outside joint")?;
            nodes[cur].offset = DVec3::new(x, y, z);
        } else if kw.eq_ignore_ascii_case("CHANNELS") {
            pos += 1;
            let count: usize = next(&mut pos)?
                .parse()
                .map_err(|_| "BVH: invalid CHANNELS count")?;
            let cur = *stack.last().ok_or("BVH: CHANNELS outside joint")?;
            for _ in 0..count {
                let cname = next(&mut pos)?;
                let ch = match cname.to_ascii_lowercase().as_str() {
                    "xposition" => Channel::XPos,
                    "yposition" => Channel::YPos,
                    "zposition" => Channel::ZPos,
                    "xrotation" => Channel::XRot,
                    "yrotation" => Channel::YRot,
                    "zrotation" => Channel::ZRot,
                    other => return Err(format!("BVH: unknown channel '{other}'")),
                };
                nodes[cur].channels.push(ch);
            }
            total_channels += count;
        } else if kw.eq_ignore_ascii_case("End") {
            pos += 1;
            expect(&mut pos, "Site")?;
            expect(&mut pos, "{")?;
            expect(&mut pos, "OFFSET")?;
            let x = parse_f64(&mut pos)?;
            let y = parse_f64(&mut pos)?;
            let z = parse_f64(&mut pos)?;
            expect(&mut pos, "}")?;
            let cur = *stack.last().ok_or("BVH: End Site outside joint")?;
            nodes[cur].end_site = Some(DVec3::new(x, y, z));
        } else if kw == "}" {
            pos += 1;
            stack.pop().ok_or("BVH: unmatched '}'")?;
        } else {
            return Err(format!("BVH: unexpected token '{kw}' in HIERARCHY"));
        }
    }
    if nodes.is_empty() {
        return Err("BVH: no joints found".into());
    }
    // Parse MOTION header
    let mut frame_count = 0usize;
    let mut frame_time = 1.0 / 24.0;
    if pos < tokens.len() {
        let tok = next(&mut pos)?;
        if tok.eq_ignore_ascii_case("Frames:") {
            frame_count = next(&mut pos)?
                .parse()
                .map_err(|_| "BVH: invalid Frames count")?;
        } else if let Some(rest) = tok.strip_prefix("Frames:") {
            frame_count = rest.parse().map_err(|_| "BVH: invalid Frames count")?;
        }
    }
    if pos < tokens.len() && tokens[pos].eq_ignore_ascii_case("Frame") {
        pos += 1;
        let tok = next(&mut pos)?;
        if tok.eq_ignore_ascii_case("Time:") {
            frame_time = parse_f64(&mut pos)?;
        }
    }
    let mut frames = Vec::with_capacity(frame_count);
    for _ in 0..frame_count {
        if pos + total_channels > tokens.len() {
            break;
        }
        let mut row = Vec::with_capacity(total_channels);
        for _ in 0..total_channels {
            row.push(parse_f64(&mut pos)?);
        }
        frames.push(row);
    }
    Ok(BvhFile {
        nodes,
        frame_time,
        frames,
    })
}

fn channel_rotation_matrix(channels: &[Channel], values: &[f64]) -> (DVec3, DMat3) {
    let mut t = DVec3::ZERO;
    let mut rot = DMat3::IDENTITY;
    for (&ch, &val) in channels.iter().zip(values) {
        match ch {
            Channel::XPos => t.x = val,
            Channel::YPos => t.y = val,
            Channel::ZPos => t.z = val,
            Channel::XRot => rot *= DMat3::from_rotation_x(val.to_radians()),
            Channel::YRot => rot *= DMat3::from_rotation_y(val.to_radians()),
            Channel::ZRot => rot *= DMat3::from_rotation_z(val.to_radians()),
        }
    }
    (t, rot)
}

fn rest_bone_matrix(head: DVec3, tail: DVec3) -> DMat4 {
    let y = (tail - head).normalize_or_zero();
    let y = if y.length_squared() < 1e-10 { DVec3::Y } else { y };
    let ref_axis = if y.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    let x = y.cross(ref_axis).normalize_or_zero();
    let z = x.cross(y).normalize_or_zero();
    DMat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), head.extend(1.0))
}

/// Import BVH text directly into `engine` as a rigged, animated Armature.
#[allow(clippy::too_many_arguments)]
pub fn import_bvh_str(
    engine: &mut NativeEngine,
    text: &str,
    name: &str,
    global_scale: f64,
    frame_start: i32,
    axis_forward: &str,
    axis_up: &str,
    update_scene_fps: bool,
    update_scene_duration: bool,
) -> Result<String, CommandError> {
    let bvh = parse_bvh(text).map_err(|e| CommandError::new(ErrorCode::BlenderError, e))?;
    let conv = axis_conversion(axis_forward, axis_up)
        .map_err(|e| CommandError::new(ErrorCode::ValidationError, e))?;
    let conv3 = DMat3::from_mat4(conv);

    // Compute world-space rest heads & tails in Blender Z-up space
    let n = bvh.nodes.len();
    let mut rest_heads = vec![DVec3::ZERO; n];
    for i in 0..n {
        let off = conv3 * (bvh.nodes[i].offset * global_scale);
        rest_heads[i] = bvh.nodes[i].parent.map_or(off, |p| rest_heads[p] + off);
    }
    let mut rest_tails = vec![DVec3::ZERO; n];
    for i in 0..n {
        let node = &bvh.nodes[i];
        let head = rest_heads[i];
        let tail = if let Some(end) = node.end_site {
            head + conv3 * (end * global_scale)
        } else if !node.children.is_empty() {
            node.children
                .iter()
                .fold(DVec3::ZERO, |acc, &c| acc + rest_heads[c])
                / node.children.len() as f64
        } else {
            head + DVec3::new(0.0, 0.1 * global_scale.max(0.1), 0.0)
        };
        rest_tails[i] = if (tail - head).length() < 1e-5 {
            head + DVec3::new(0.0, 0.05, 0.0)
        } else {
            tail
        };
    }

    // Channel offsets per node
    let mut ch_offsets = Vec::with_capacity(n);
    let mut cursor = 0usize;
    for node in &bvh.nodes {
        ch_offsets.push(cursor);
        cursor += node.channels.len();
    }

    let rest_mats: Vec<DMat4> = (0..n)
        .map(|i| rest_bone_matrix(rest_heads[i], rest_tails[i]))
        .collect();

    engine
        .transaction(|engine| {
            let arm_data = engine.create(Kind::Armature, name)?;
            let arm_obj = engine.create_object(name, Some(arm_data))?;
            let mut bone_handles: Vec<Option<Handle>> = vec![None; n];
            let mut bone_names: Vec<String> = Vec::with_capacity(n);
            for i in 0..n {
                let parent_h = bvh.nodes[i].parent.and_then(|p| bone_handles[p]);
                let bh = engine.create_bone(
                    arm_data,
                    &bvh.nodes[i].name,
                    rest_heads[i].as_vec3().to_array(),
                    rest_tails[i].as_vec3().to_array(),
                    parent_h,
                )?;
                bone_handles[i] = Some(bh);
                bone_names.push(engine.value(bh)?.string("name").to_owned());
            }
            let _ = engine.ensure_object_pose(arm_obj);

            if update_scene_fps && bvh.frame_time > 1e-6 {
                let scene = engine.active_scene()?;
                let fps = (1.0 / bvh.frame_time).round().clamp(1.0, 240.0) as i64;
                let _ = engine.set_json(scene, "render.fps", json!(fps));
            }
            if update_scene_duration && !bvh.frames.is_empty() {
                let scene = engine.active_scene()?;
                let _ = engine.set_json(scene, "frame_start", json!(frame_start));
                let _ = engine.set_json(
                    scene,
                    "frame_end",
                    json!(frame_start + bvh.frames.len() as i32 - 1),
                );
            }

            // Keyframe each bone's pose across frames
            if !bvh.frames.is_empty() {
                let mut per_bone_locs: Vec<Vec<(f64, Vec<f32>)>> =
                    vec![Vec::with_capacity(bvh.frames.len()); n];
                let mut per_bone_rots: Vec<Vec<(f64, Vec<f32>)>> =
                    vec![Vec::with_capacity(bvh.frames.len()); n];
                let mut prev_quats: Vec<Option<DQuat>> = vec![None; n];

                for (fi, row) in bvh.frames.iter().enumerate() {
                    let frame = f64::from(frame_start) + fi as f64;
                    let mut world_pose = vec![DMat4::IDENTITY; n];
                    for i in 0..n {
                        let c0 = ch_offsets[i];
                        let clen = bvh.nodes[i].channels.len();
                        let (t_raw, r_raw) = if c0 + clen <= row.len() {
                            channel_rotation_matrix(&bvh.nodes[i].channels, &row[c0..c0 + clen])
                        } else {
                            (DVec3::ZERO, DMat3::IDENTITY)
                        };
                        let has_pos = bvh.nodes[i]
                            .channels
                            .iter()
                            .any(|c| matches!(c, Channel::XPos | Channel::YPos | Channel::ZPos));
                        let off_bl = conv3
                            * ((if has_pos { t_raw } else { bvh.nodes[i].offset }) * global_scale);
                        let rot_bl = conv3 * r_raw * conv3.transpose();
                        let local_bvh = DMat4::from_mat3_translation(rot_bl, off_bl);
                        let parent_w = bvh.nodes[i].parent.map_or(DMat4::IDENTITY, |p| world_pose[p]);
                        // In BVH, parent_w has parent's BVH orientation + translation;
                        // combine into world pose in Blender space:
                        world_pose[i] = parent_w * local_bvh;

                        // Convert BVH world pose to Blender PoseBone basis relative to rest_mats[i]
                        let rest_local = bvh.nodes[i]
                            .parent
                            .map_or(rest_mats[i], |p| rest_mats[p].inverse() * rest_mats[i]);
                        let parent_rest_rot = bvh.nodes[i]
                            .parent
                            .map_or(DMat3::IDENTITY, |p| DMat3::from_mat4(rest_mats[p]));
                        let bone_rest_rot = DMat3::from_mat4(rest_mats[i]);
                        // Express pose bone rotation in bone's rest frame
                        let pose_rot_world = DMat3::from_mat4(world_pose[i]) * bone_rest_rot;
                        let pose_world_bl = DMat4::from_mat3_translation(
                            pose_rot_world,
                            world_pose[i].w_axis.truncate(),
                        );
                        let parent_world_bl = bvh.nodes[i].parent.map_or(DMat4::IDENTITY, |p| {
                            let pr = DMat3::from_mat4(world_pose[p]) * parent_rest_rot;
                            DMat4::from_mat3_translation(pr, world_pose[p].w_axis.truncate())
                        });
                        let basis = rest_local.inverse() * (parent_world_bl.inverse() * pose_world_bl);
                        let (_, mut q, trans) = basis.to_scale_rotation_translation();
                        if !q.is_finite() {
                            q = DQuat::IDENTITY;
                        } else {
                            q = q.normalize();
                        }
                        if let Some(pq) = prev_quats[i]
                            && q.dot(pq) < 0.0
                        {
                            q = -q;
                        }
                        prev_quats[i] = Some(q);
                        if has_pos {
                            per_bone_locs[i].push((frame, trans.as_vec3().to_array().to_vec()));
                        }
                        per_bone_rots[i].push((
                            frame,
                            vec![q.w as f32, q.x as f32, q.y as f32, q.z as f32],
                        ));
                    }
                }
                for i in 0..n {
                    let escaped = bone_names[i].replace('"', r#"\""#);
                    if !per_bone_locs[i].is_empty() {
                        let _ = engine.keyframes_insert(
                            arm_obj,
                            &format!(r#"pose.bones["{escaped}"].location"#),
                            &per_bone_locs[i],
                        );
                    }
                    if !per_bone_rots[i].is_empty() {
                        let _ = engine.keyframes_insert(
                            arm_obj,
                            &format!(r#"pose.bones["{escaped}"].rotation_quaternion"#),
                            &per_bone_rots[i],
                        );
                    }
                }
            }
            engine.select(&[arm_obj], Some(arm_obj))?;
            Ok(engine.value(arm_obj)?.id_name().to_owned())
        })
        .map_err(|e| e.command_error())
}

/// Export the active Armature object in `engine` as a BVH string.
#[allow(clippy::too_many_arguments)]
pub fn export_bvh_str(
    engine: &mut NativeEngine,
    frame_start: i32,
    frame_end: i32,
    global_scale: f64,
    root_transform_only: bool,
) -> Result<String, CommandError> {
    let arm_obj = engine
        .active_object()
        .filter(|&o| {
            engine
                .ptr(o, "data")
                .ok()
                .flatten()
                .is_some_and(|d| engine.value(d).is_ok_and(|v| v.ty() == "bArmature"))
        })
        .or_else(|| {
            engine.items(Kind::Object).into_iter().find(|&o| {
                engine
                    .ptr(o, "data")
                    .ok()
                    .flatten()
                    .is_some_and(|d| engine.value(d).is_ok_and(|v| v.ty() == "bArmature"))
            })
        })
        .ok_or_else(|| {
            CommandError::new(
                ErrorCode::ValidationError,
                "export_anim.bvh requires an active Armature object",
            )
        })?;
    let arm_data = engine
        .ptr(arm_obj, "data")
        .map_err(ShimError::command_error)?
        .ok_or_else(|| CommandError::new(ErrorCode::ValidationError, "Armature has no data"))?;
    let bone_handles = engine.bones(arm_data).map_err(ShimError::command_error)?;
    if bone_handles.is_empty() {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "Armature has no bones",
        ));
    }

    struct ExpBone {
        name: String,
        head: DVec3,
        tail: DVec3,
        parent: Option<usize>,
        children: Vec<usize>,
        rest_mat: DMat4,
    }
    let mut bones: Vec<ExpBone> = Vec::with_capacity(bone_handles.len());
    for &bh in &bone_handles {
        let (head, tail, _, _, _, parent) =
            engine.edit_bone_info(bh).map_err(ShimError::command_error)?;
        let name = engine
            .value(bh)
            .map(|v| v.string("name").to_owned())
            .unwrap_or_else(|_| "Bone".into());
        let p_idx = parent.and_then(|ph| bone_handles.iter().position(|&x| x.old() == ph.old()));
        let h = DVec3::from_array(head.map(f64::from));
        let t = DVec3::from_array(tail.map(f64::from));
        bones.push(ExpBone {
            name,
            head: h,
            tail: t,
            parent: p_idx,
            children: Vec::new(),
            rest_mat: rest_bone_matrix(h, t),
        });
    }
    for i in 0..bones.len() {
        if let Some(p) = bones[i].parent {
            bones[p].children.push(i);
        }
    }
    let roots: Vec<usize> = (0..bones.len())
        .filter(|&i| bones[i].parent.is_none())
        .collect();

    // Blender Z-up -> BVH Y-up: (x, y, z) -> (x, z, -y)
    let to_bvh = DMat3::from_cols(
        DVec3::new(1.0, 0.0, 0.0),
        DVec3::new(0.0, 0.0, -1.0),
        DVec3::new(0.0, 1.0, 0.0),
    );
    let mut order: Vec<usize> = Vec::new();
    let mut out = String::from("HIERARCHY\n");

    fn emit_joint(
        bones: &[ExpBone],
        idx: usize,
        depth: usize,
        is_root: bool,
        to_bvh: DMat3,
        scale: f64,
        root_transform_only: bool,
        order: &mut Vec<usize>,
        out: &mut String,
    ) {
        order.push(idx);
        let indent = "\t".repeat(depth);
        let b = &bones[idx];
        let kw = if is_root { "ROOT" } else { "JOINT" };
        let _ = writeln!(out, "{indent}{kw} {}", b.name.replace(' ', "_"));
        let _ = writeln!(out, "{indent}{{");
        let off = b
            .parent
            .map_or(b.head, |p| b.head - bones[p].head);
        let off_bvh = to_bvh * (off * scale);
        let _ = writeln!(
            out,
            "{indent}\tOFFSET {:.6} {:.6} {:.6}",
            off_bvh.x, off_bvh.y, off_bvh.z
        );
        if is_root || !root_transform_only {
            let _ = writeln!(
                out,
                "{indent}\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
            );
        } else {
            let _ = writeln!(
                out,
                "{indent}\tCHANNELS 3 Zrotation Xrotation Yrotation"
            );
        }
        if b.children.is_empty() {
            let end_bvh = to_bvh * ((b.tail - b.head) * scale);
            let _ = writeln!(out, "{indent}\tEnd Site");
            let _ = writeln!(out, "{indent}\t{{");
            let _ = writeln!(
                out,
                "{indent}\t\tOFFSET {:.6} {:.6} {:.6}",
                end_bvh.x, end_bvh.y, end_bvh.z
            );
            let _ = writeln!(out, "{indent}\t}}");
        } else {
            for &ch in &b.children {
                emit_joint(
                    bones,
                    ch,
                    depth + 1,
                    false,
                    to_bvh,
                    scale,
                    root_transform_only,
                    order,
                    out,
                );
            }
        }
        let _ = writeln!(out, "{indent}}}");
    }

    for &r in &roots {
        emit_joint(
            &bones,
            r,
            0,
            true,
            to_bvh,
            global_scale,
            root_transform_only,
            &mut order,
            &mut out,
        );
    }

    let scene = engine.active_scene().map_err(ShimError::command_error)?;
    let fps = engine
        .get_json(scene, "render.fps")
        .ok()
        .and_then(|v| v.as_f64())
        .unwrap_or(24.0)
        / engine
            .get_json(scene, "render.fps_base")
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
    let num_frames = (frame_end - frame_start + 1).max(1) as usize;
    let _ = writeln!(out, "MOTION");
    let _ = writeln!(out, "Frames: {num_frames}");
    let _ = writeln!(out, "Frame Time: {:.6}", 1.0 / fps.max(1e-6));

    let checkpoint = engine.checkpoint();
    let sample_res: Result<(), CommandError> = (frame_start..=frame_end).try_for_each(|f| {
        engine.frame_set(f).map_err(ShimError::command_error)?;
        let pose = engine
            .evaluated_bone_matrices(arm_obj)
            .map_err(ShimError::command_error)?;
        let mut by_name: HashMap<String, DMat4> = HashMap::new();
        for eb in pose.bones {
            by_name.insert(eb.name, eb.matrix.as_dmat4());
        }
        let mut vals = Vec::new();
        for &idx in &order {
            let b = &bones[idx];
            let is_root = b.parent.is_none();
            let cur_w = by_name.get(&b.name).copied().unwrap_or(b.rest_mat);
            let parent_w = b
                .parent
                .map_or(DMat4::IDENTITY, |p| by_name.get(&bones[p].name).copied().unwrap_or(bones[p].rest_mat));
            let cur_rot = DMat3::from_mat4(cur_w) * DMat3::from_mat4(b.rest_mat).transpose();
            let parent_rot = b.parent.map_or(DMat3::IDENTITY, |p| {
                DMat3::from_mat4(parent_w) * DMat3::from_mat4(bones[p].rest_mat).transpose()
            });
            let local_rot_bl = parent_rot.transpose() * cur_rot;
            let local_rot_bvh = to_bvh * local_rot_bl * to_bvh.transpose();
            let (rz, rx, ry) = DQuat::from_mat3(&local_rot_bvh)
                .normalize()
                .to_euler(EulerRot::ZXY);
            if is_root || !root_transform_only {
                let pos_bl = b.parent.map_or(cur_w.w_axis.truncate(), |_p| {
                    parent_rot.transpose() * (cur_w.w_axis.truncate() - parent_w.w_axis.truncate())
                });
                let pos_bvh = to_bvh * (pos_bl * global_scale);
                vals.push(format!(
                    "{:.6} {:.6} {:.6}",
                    pos_bvh.x, pos_bvh.y, pos_bvh.z
                ));
            }
            vals.push(format!(
                "{:.6} {:.6} {:.6}",
                rz.to_degrees(),
                rx.to_degrees(),
                ry.to_degrees()
            ));
        }
        let _ = writeln!(out, "{}", vals.join(" "));
        Ok(())
    });
    let _ = engine.restore(&checkpoint);
    sample_res?;
    let _ = (Mat4::IDENTITY, Vec3::ZERO);
    Ok(out)
}

/// Host I/O binding for `bpy.ops.import_anim.bvh`.
#[cfg(feature = "script")]
pub fn import(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    let raw = call
        .kwargs
        .get("filepath")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            CommandError::new(
                ErrorCode::ValidationError,
                "Operator 'import_anim.bvh' requires 'filepath'",
            )
        })?;
    let global_scale = call
        .kwargs
        .get("global_scale")
        .and_then(Value::as_f64)
        .unwrap_or(1.0);
    let frame_start = call
        .kwargs
        .get("frame_start")
        .and_then(Value::as_i64)
        .unwrap_or(1) as i32;
    let axis_forward = call
        .kwargs
        .get("axis_forward")
        .and_then(Value::as_str)
        .unwrap_or("-Z");
    let axis_up = call
        .kwargs
        .get("axis_up")
        .and_then(Value::as_str)
        .unwrap_or("Y");
    let update_scene_fps = call
        .kwargs
        .get("update_scene_fps")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let update_scene_duration = call
        .kwargs
        .get("update_scene_duration")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let expanded = crate::expand_path(raw, &call.engine.file_path())?;
    let files = SessionFiles::new(Journal::Run(&mut *call.files), Some(call.jail));
    let source = files.source(Path::new(&expanded))?;
    let bytes = files.read(&source)?;
    let text = String::from_utf8_lossy(&bytes);
    let name = source
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "BVH".into());
    let arm_name = import_bvh_str(
        call.engine,
        &text,
        &name,
        global_scale,
        frame_start,
        axis_forward,
        axis_up,
        update_scene_fps,
        update_scene_duration,
    )?;
    Ok(json!({
        "status": "FINISHED",
        "path": source.to_string_lossy(),
        "objects": [arm_name],
    }))
}

/// Host I/O binding for `bpy.ops.export_anim.bvh`.
#[cfg(feature = "script")]
pub fn export(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    let raw = call
        .kwargs
        .get("filepath")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            CommandError::new(
                ErrorCode::ValidationError,
                "Operator 'export_anim.bvh' requires 'filepath'",
            )
        })?;
    let scene = call.engine.active_scene().map_err(ShimError::command_error)?;
    let default_start = call
        .engine
        .get_json(scene, "frame_start")
        .ok()
        .and_then(|v| v.as_i64())
        .unwrap_or(1) as i32;
    let default_end = call
        .engine
        .get_json(scene, "frame_end")
        .ok()
        .and_then(|v| v.as_i64())
        .unwrap_or(default_start as i64) as i32;
    let frame_start = call
        .kwargs
        .get("frame_start")
        .and_then(Value::as_i64)
        .map(|v| v as i32)
        .unwrap_or(default_start);
    let frame_end = call
        .kwargs
        .get("frame_end")
        .and_then(Value::as_i64)
        .map(|v| v as i32)
        .unwrap_or(default_end);
    let global_scale = call
        .kwargs
        .get("global_scale")
        .and_then(Value::as_f64)
        .unwrap_or(1.0);
    let root_transform_only = call
        .kwargs
        .get("root_transform_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let expanded = crate::expand_path(raw, &call.engine.file_path())?;
    let mut files = SessionFiles::new(Journal::Run(&mut *call.files), Some(call.jail));
    let dest = files.destination(Path::new(&expanded))?;
    let text = export_bvh_str(
        call.engine,
        frame_start,
        frame_end,
        global_scale,
        root_transform_only,
    )?;
    let bytes = text.into_bytes();
    let len = bytes.len() as u64;
    files.publish(vec![Output::bytes(dest.clone(), bytes)])?;
    Ok(json!({
        "status": "FINISHED",
        "path": dest.to_string_lossy(),
        "bytes": len,
    }))
}