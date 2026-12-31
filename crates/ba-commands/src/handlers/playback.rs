//! Sample an inclusive timeline range on the actor using `NativeEngine`.
//! Restores the exact pre-capture checkpoint before returning (including on
//! cancellation or error) so no frame seek or temporary modifier mute ever leaks.
use super::{jobs, watch};
use ba_anim::rig::Rig as AnimRig;
use ba_data_abi::blend::{Value as BlendValue, scene::ObjectType};
use ba_core::dom::{Handle, Kind, NativeEngine};
use ba_core::engine_abi::watch::{
    TOTAL,
    playback::{Layout, Range, SCHEMA},
};
use glam::{Mat4, Vec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

type Result<T> = std::result::Result<T, String>;
const TOO_LARGE: &str = "playback pack too large; request a shorter range";
const BONE_NO_DEFORM: i32 = 1 << 12;
const ARM_RESTPOS: i64 = 1;

#[derive(Clone, Copy, PartialEq)]
struct Pose {
    matrix: Mat4,
    visible: bool,
}

struct Track {
    name: String,
    camera: bool,
    initial: Pose,
    samples: Option<Vec<Pose>>,
    lenses: Vec<[f32; 2]>,
}

struct RigEntry {
    name: String,
    initial_world: Mat4,
    rest_pos: bool,
    bones: Vec<String>,
    deform: Vec<(usize, Mat4)>,
    eval: Option<AnimRig>,
    handle: Handle,
}

struct Vertex {
    joints: [u16; 4],
    weights: [f32; 4],
    position: [f32; 3],
    normal: [f32; 3],
}

struct SkinEntry {
    ob_old: u64,
    name: String,
    hash: String,
    armature: usize,
    bind: Mat4,
    to_rig: Mat4,
    count: usize,
    tri_count: usize,
    preserve_volume: bool,
    data: Vec<Vertex>,
}

fn check_cancel() -> Result<()> {
    if jobs::is_cancelled() {
        Err("playback cancelled".into())
    } else {
        Ok(())
    }
}

fn top_four(weights: &mut [(usize, f32)], rigid: u16) -> ([u16; 4], [f32; 4]) {
    weights.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut joints = [0; 4];
    let mut values = [0.; 4];
    let sum = weights.iter().take(4).map(|w| w.1).sum::<f32>();
    if sum > 1e-4 && sum.is_finite() {
        for (i, &(bone, w)) in weights.iter().take(4).enumerate() {
            joints[i] = bone as u16;
            values[i] = w / sum;
        }
    } else {
        joints[0] = rigid;
        values[0] = 1.;
    }
    (joints, values)
}

fn vertex_normals(mesh: &ba_core::dom::eval::EvaluatedMesh) -> Result<Vec<[f32; 3]>> {
    let v = mesh.positions.len();
    let mut normals = if !mesh.corner_normals && mesh.normals.len() == v {
        mesh.normals.clone()
    } else {
        vec![[0.0f32; 3]; v]
    };
    if mesh.corner_normals || mesh.normals.len() != v {
        for &[ia, ib, ic] in &mesh.triangles {
            let (Some(&pa), Some(&pb), Some(&pc)) = (
                mesh.positions.get(ia as usize),
                mesh.positions.get(ib as usize),
                mesh.positions.get(ic as usize),
            ) else {
                return Err("invalid index".into());
            };
            let n = (Vec3::from(pb) - Vec3::from(pa)).cross(Vec3::from(pc) - Vec3::from(pa));
            for idx in [ia as usize, ib as usize, ic as usize] {
                normals[idx][0] += n.x;
                normals[idx][1] += n.y;
                normals[idx][2] += n.z;
            }
        }
        for n in &mut normals {
            let unit = Vec3::from(*n).normalize_or_zero();
            *n = if unit.length_squared() > 0.0 {
                unit.to_array()
            } else {
                [0.0, 0.0, 1.0]
            };
        }
    }
    Ok(normals)
}

fn scalar<const N: usize>(bytes: &[u8], at: usize) -> Result<[u8; N]> {
    let end = at.checked_add(N).ok_or("mesh weight offset overflow")?;
    bytes
        .get(at..end)
        .ok_or("truncated vertex weights")?
        .try_into()
        .map_err(|_| "truncated vertex weights".to_owned())
}

fn legacy_weights(data: BlendValue<'_>, count: usize) -> Result<Vec<Vec<(u32, f32)>>> {
    let Some(bytes) = data.data("dvert") else {
        return Ok(vec![Vec::new(); count]);
    };
    let header = data.header();
    let endian = header.endian;
    let pointer = header.pointer_size;
    let stride = pointer.checked_add(8).ok_or("mesh weight stride")?;
    let need = count.checked_mul(stride).ok_or("mesh weight size")?;
    if bytes.len() < need {
        return Err("truncated vertex weights".into());
    }
    let read_pointer = |at: usize| -> Result<u64> {
        match pointer {
            4 => Ok(u64::from(endian.u32(scalar::<4>(bytes, at)?))),
            8 => Ok(endian.u64(scalar::<8>(bytes, at)?)),
            _ => Err("invalid pointer size".into()),
        }
    };
    let mut weights = Vec::with_capacity(count);
    for vertex in 0..count {
        let base = vertex.checked_mul(stride).ok_or("mesh weight offset")?;
        let dw = read_pointer(base)?;
        let totweight = endian.u32(scalar::<4>(bytes, base + pointer)?) as i32;
        if totweight < 0 {
            return Err("negative vertex weight count".into());
        }
        let totweight = usize::try_from(totweight).map_err(|_| "vertex weight count")?;
        if totweight == 0 {
            weights.push(Vec::new());
            continue;
        }
        if dw == 0 {
            return Err("missing vertex weights".into());
        }
        let block = data.block(dw).ok_or("missing vertex weights block")?;
        let payload = data.file().payload(block);
        let need = totweight.checked_mul(8).ok_or("vertex weight size")?;
        if payload.len() < need {
            return Err("truncated vertex weights".into());
        }
        let mut entries = Vec::with_capacity(totweight);
        for index in 0..totweight {
            let at = index.checked_mul(8).ok_or("vertex weight offset")?;
            let group = endian.u32(scalar::<4>(payload, at)?);
            let weight = endian.f32(scalar::<4>(payload, at + 4)?);
            entries.push((group, weight));
        }
        weights.push(entries);
    }
    Ok(weights)
}

fn sample_poses(
    engine: &NativeEngine,
    members: &BTreeSet<String>,
) -> BTreeMap<String, (Pose, Option<[f32; 2]>)> {
    let graph = engine.snapshot();
    let file = engine.document();
    let eval_cameras = watch::evaluated_cameras(&graph);
    let mut transforms = BTreeMap::new();
    for entity in ba_core::scene::entities(&graph) {
        if let Some(raw) = graph.bytes(entity.name)
            && let Some(name) = watch::decode_entity_name(raw)
        {
            transforms.insert(name, (watch::affine_to_mat4(&entity.transform), entity.visibility));
        }
    }
    let mut out = BTreeMap::new();
    for ob in file.ids("OB") {
        let name = ob.id_name().to_owned();
        if !members.contains(&name) {
            continue;
        }
        let kind = ObjectType::from_raw(ob.int("type") as i16);
        let vis_flag = if ob.field("visibility_flag").is_some() {
            ob.int("visibility_flag")
        } else {
            ob.int("restrictflag")
        };
        let hidden = vis_flag & (1 | 4) != 0;
        let mesh = matches!(kind, ObjectType::Mesh);
        let (matrix, entity_vis) = match transforms.get(&name) {
            Some(&(m, v)) => (m, v != 0),
            None => (
                file.object_world(ob.old())
                    .map(|m| Mat4::from_cols_array_2d(&m))
                    .unwrap_or(Mat4::IDENTITY),
                true,
            ),
        };
        let visible = !hidden && (!mesh || !matches!(ob.int("dt"), 1 | 2)) && entity_vis;
        let optics = if matches!(kind, ObjectType::Camera) {
            if let Some(cam) = eval_cameras.get(&name) {
                Some([cam.lens_mm, cam.ortho_scale])
            } else {
                ob.follow("data").map(|d| [d.float("lens"), d.float("ortho_scale")])
            }
        } else {
            None
        };
        out.insert(name, (Pose { matrix, visible }, optics));
    }
    out
}

pub fn capture(engine: &mut NativeEngine, range: Range, revision: u64) -> Result<(Value, Vec<u8>)> {
    let checkpoint = engine.checkpoint();
    let result = capture_inner(engine, range, revision);
    let restored = engine.restore(&checkpoint).map_err(|e| e.to_string());
    match (result, restored) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(err), _) => Err(err),
        (Ok(_), Err(err)) => Err(format!("playback restore failed: {err}")),
    }
}

struct PendingSkin {
    ob_old: u64,
    name: String,
    target_rig: String,
    bind: Mat4,
    preserve_volume: bool,
}

fn capture_inner(engine: &mut NativeEngine, range: Range, revision: u64) -> Result<(Value, Vec<u8>)> {
    let scene_handle = engine.active_scene().map_err(|e| e.to_string())?;
    let (start, end, include_skin, subframe, fps, members, initial_tracks, initial_optics, can_skip_scene_seek, rig_specs, pending_skins, mute_objects) = {
        let scene = engine.value(scene_handle).map_err(|e| e.to_string())?;
        let (start, end, skin) = range
            .resolve(scene.int("r.sfra") as i32, scene.int("r.efra") as i32)
            .ok_or("invalid playback range")?;
        let subframe = scene.float("r.subframe");
        let fps_num = f64::from(scene.int("r.frs_sec").max(1) as i32);
        let fps_base = {
            let b = f64::from(scene.float("r.frs_sec_base"));
            if b.is_finite() && b > 0.0 { b } else { 1.0 }
        };
        let file = engine.document();
        let armatures_by_old: BTreeMap<u64, _> =
            file.armatures().map(|a| (a.old, a)).collect();
        let members: BTreeSet<String> =
            watch::collection_memberships(file, scene.ptr("master_collection"))
                .into_keys()
                .collect();
        let initial = sample_poses(engine, &members);
        let mut tracks = Vec::new();
        let mut initial_optics = BTreeMap::new();
        let mut can_skip_scene_seek = true;
        let mut rig_specs = Vec::new();
        let mut pending_skins = Vec::new();
        let mut mute_objects = Vec::new();

        for ob in file.ids("OB") {
            let name = ob.id_name().to_owned();
            if !members.contains(&name) {
                continue;
            }
            let kind = ObjectType::from_raw(ob.int("type") as i16);
            let camera = matches!(kind, ObjectType::Camera);
            let is_rig = matches!(kind, ObjectType::Armature);
            let is_mesh = matches!(kind, ObjectType::Mesh);
            if !is_rig {
                let has_ob_anim = ob.ptr("adt") != 0
                    || ob.ptr("constraints.first") != 0
                    || ob.int("partype") == 4
                    || ob.follow("data").is_some_and(|d| {
                        d.ptr("adt") != 0 || d.follow("key").is_some_and(|k| k.ptr("adt") != 0)
                    });
                if has_ob_anim {
                    can_skip_scene_seek = false;
                }
            } else if ob.ptr("constraints.first") != 0 || ob.int("partype") == 4 {
                can_skip_scene_seek = false;
            }
            let (pose, optics) = initial.get(&name).copied().unwrap_or((
                Pose {
                    matrix: Mat4::IDENTITY,
                    visible: true,
                },
                None,
            ));
            if let Some(opt) = optics {
                initial_optics.insert(name.clone(), opt);
            }

            if is_rig {
                let arm_old = ob.ptr("data");
                let arm = armatures_by_old
                    .get(&arm_old)
                    .ok_or_else(|| format!("missing armature data for {name}"))?;
                let rest_pos = ob.follow("data").is_some_and(|d| d.int("flag") & ARM_RESTPOS != 0);
                let mut bones = Vec::new();
                let mut deform = Vec::new();
                for (idx, bone) in arm.bones.iter().enumerate() {
                    if bone.flag & BONE_NO_DEFORM == 0 {
                        let rest = Mat4::from_cols_array_2d(&bone.rest);
                        let rest_inv = rest.inverse();
                        if !rest_inv.is_finite() {
                            return Err(format!("singular rest bone '{}' on {name}", bone.name));
                        }
                        bones.push(bone.name.clone());
                        deform.push((idx, rest_inv));
                    }
                }
                if bones.len() > u16::MAX as usize {
                    return Err("too many deform bones".into());
                }
                rig_specs.push((name.clone(), pose.matrix, rest_pos, bones, deform));
            }

            if is_mesh {
                let mut has_active_arm = false;
                let mut found_skin = false;
                for md in ob.list("modifiers") {
                    if md.int("modifier.type") != 8 {
                        continue;
                    }
                    let mode = md.int("modifier.mode");
                    if mode & (1 | 2) != 0 {
                        has_active_arm = true;
                    }
                    if skin && pose.visible && mode & 1 != 0 {
                        let Some(target) = md.follow("object") else {
                            continue;
                        };
                        let flags = md.int("deformflag");
                        if found_skin
                            || flags & 1 == 0
                            || !md.string("defgrp_name").is_empty()
                            || flags & 2 != 0
                        {
                            return Err(format!(
                                "{name}: unsupported armature stack, mask or envelopes"
                            ));
                        }
                        found_skin = true;
                        pending_skins.push(PendingSkin {
                            ob_old: ob.old(),
                            name: name.clone(),
                            target_rig: target.id_name().to_owned(),
                            bind: pose.matrix,
                            preserve_volume: flags & 4 != 0,
                        });
                    }
                }
                if has_active_arm {
                    mute_objects.push(name.clone());
                }
            }

            let always = camera || is_rig || ob.int("partype") == 4;
            tracks.push(Track {
                name,
                camera,
                initial: pose,
                samples: always.then(Vec::new),
                lenses: Vec::new(),
            });
        }
        (
            start,
            end,
            skin,
            subframe,
            fps_num / fps_base,
            members,
            tracks,
            initial_optics,
            can_skip_scene_seek,
            rig_specs,
            pending_skins,
            mute_objects,
        )
    };

    let mut tracks = initial_tracks;
    // Ensure every armature has a bPose before binding ba_anim::rig::Rig.
    let mut rigs = Vec::with_capacity(rig_specs.len());
    for (name, initial_world, rest_pos, bones, deform) in rig_specs {
        let handle = engine
            .find(Kind::Object, &name)
            .map_err(|e| e.to_string())?;
        let _ = engine.ensure_object_pose(handle).map_err(|e| e.to_string())?;
        rigs.push(RigEntry {
            name,
            initial_world,
            rest_pos,
            bones,
            deform,
            eval: None,
            handle,
        });
    }
    {
        let file = engine.document();
        for rig in &mut rigs {
            rig.eval = AnimRig::read(file, &rig.name, &[]).ok();
        }
    }

    let frames = (end - start + 1) as usize;
    let total_bones: usize = rigs.iter().map(|r| r.bones.len()).sum();
    let cameras = tracks.iter().filter(|t| t.camera).count();
    let mut active = tracks.iter().filter(|t| t.samples.is_some()).count();
    Layout::new(frames, active, cameras, total_bones, 0).ok_or(TOO_LARGE)?;

    // Collect skin hashes from the live (posed) snapshot so mesh_hash matches watch::capture.
    let mut skins = Vec::new();
    let mut total_vertices = 0usize;
    if include_skin && !pending_skins.is_empty() {
        let graph = engine.snapshot();
        let evaluated = ba_core::dom::eval::evaluated_meshes(&graph).map_err(|e| e.to_string())?;
        let eval_by_name: BTreeMap<&str, &ba_core::dom::eval::EvaluatedMesh> =
            evaluated.iter().map(|m| (m.name.as_str(), m)).collect();
        for pending in pending_skins {
            check_cancel()?;
            let Some(&eval_mesh) = eval_by_name.get(pending.name.as_str()) else {
                continue;
            };
            if eval_mesh.visibility == 0
                || eval_mesh.positions.is_empty()
                || eval_mesh.triangles.is_empty()
            {
                continue;
            }
            let armature = rigs
                .iter()
                .position(|r| r.name == pending.target_rig)
                .ok_or("armature outside scene")?;
            let count = eval_mesh.positions.len();
            total_vertices = total_vertices
                .checked_add(count)
                .filter(|&n| n <= TOTAL / 48)
                .ok_or(TOO_LARGE)?;
            let bytes = watch::encode_geometry(eval_mesh, None)?;
            let hash = blake3::hash(&bytes).to_hex().to_string();
            let to_rig = rigs[armature].initial_world.inverse() * pending.bind;
            if !to_rig.is_finite() || !to_rig.inverse().is_finite() {
                return Err("singular bind transform".into());
            }
            skins.push(SkinEntry {
                ob_old: pending.ob_old,
                name: pending.name,
                hash,
                armature,
                bind: pending.bind,
                to_rig,
                count,
                tri_count: eval_mesh.triangles.len(),
                preserve_volume: pending.preserve_volume,
                data: Vec::with_capacity(count),
            });
        }
    }

    let layout = |n| Layout::new(frames, n, cameras, total_bones, total_vertices).ok_or(TOO_LARGE);
    layout(active)?;

    // Mute ARMATURE modifiers inside the checkpoint scope so rest geometry can be
    // read cleanly AND per-frame scene_set_frame skips redundant CPU skinning.
    for obj_name in &mute_objects {
        if let Ok(ob_h) = engine.find(Kind::Object, obj_name)
            && let Ok(mods) = engine.modifiers(ob_h)
        {
            for md_h in mods {
                let is_arm = engine
                    .value(md_h)
                    .is_ok_and(|v| v.int("modifier.type") == 8);
                if is_arm {
                    let _ = engine.set_bool(md_h, "show_viewport", false);
                    let _ = engine.set_bool(md_h, "show_render", false);
                }
            }
        }
    }

    if !skins.is_empty() {
        let rest_graph = engine.snapshot();
        let rest_evaluated =
            ba_core::dom::eval::evaluated_meshes(&rest_graph).map_err(|e| e.to_string())?;
        let rest_by_name: BTreeMap<&str, &ba_core::dom::eval::EvaluatedMesh> =
            rest_evaluated.iter().map(|m| (m.name.as_str(), m)).collect();
        let file = engine.document();

        for skin in &mut skins {
            check_cancel()?;
            let rest_mesh = *rest_by_name
                .get(skin.name.as_str())
                .ok_or_else(|| format!("{}: missing rest mesh", skin.name))?;
            if rest_mesh.positions.len() != skin.count || rest_mesh.triangles.len() != skin.tri_count
            {
                return Err(format!("{}: armature changes mesh topology", skin.name));
            }
            let normals = vertex_normals(rest_mesh)?;
            let ob = file
                .get(skin.ob_old)
                .ok_or_else(|| format!("{}: missing object", skin.name))?;
            let data = ob
                .follow("data")
                .ok_or_else(|| format!("{}: missing mesh datablock", skin.name))?;
            let blend_mesh = file.mesh(data.old()).map_err(|e| e.to_string())?;
            if blend_mesh.positions.len() != skin.count {
                return Err(format!(
                    "{}: pre-armature modifier changes vertex count",
                    skin.name
                ));
            }
            let groups: Vec<String> = if !blend_mesh.vertex_groups.is_empty() {
                blend_mesh.vertex_groups.clone()
            } else {
                ob.list("defbase")
                    .map(|g| g.string("name").to_owned())
                    .collect()
            };
            let rig_bones = &rigs[skin.armature].bones;
            let bone_index_by_name: BTreeMap<&str, usize> = rig_bones
                .iter()
                .enumerate()
                .map(|(i, n)| (n.as_str(), i))
                .collect();
            let group_to_bone: Vec<Option<usize>> = groups
                .iter()
                .map(|g| bone_index_by_name.get(g.as_str()).copied())
                .collect();

            let raw_weights =
                if blend_mesh.weights.len() == skin.count && !blend_mesh.weights.is_empty() {
                    blend_mesh.weights
                } else {
                    legacy_weights(data, skin.count)?
                };
            if raw_weights.len() != skin.count {
                return Err("invalid bind weights".into());
            }

            let normal_matrix = skin.to_rig.inverse().transpose();
            let rigid_fallback = rig_bones.len() as u16;
            for i in 0..skin.count {
                let mut mapped = Vec::new();
                for &(grp, w) in &raw_weights[i] {
                    if !w.is_finite() || w < 0.0 {
                        return Err("invalid vertex weight".into());
                    }
                    if w > 0.0
                        && let Some(Some(bi)) = group_to_bone.get(grp as usize)
                    {
                        mapped.push((*bi, w));
                    }
                }
                let (joints, weights) = top_four(&mut mapped, rigid_fallback);
                let p = Vec3::from(rest_mesh.positions[i]);
                let n = Vec3::from(normals[i]);
                skin.data.push(Vertex {
                    joints,
                    weights,
                    position: skin.to_rig.transform_point3(p).to_array(),
                    normal: normal_matrix
                        .transform_vector3(n)
                        .normalize_or_zero()
                        .to_array(),
                });
            }
        }
    }

    // Fast path when only armature pose channels animate (static rig world & static scene objects):
    // evaluate bone palettes directly through ba_anim::rig::Rig without rebuilding BSG1 per frame.
    let mut fast_palettes = None;
    if can_skip_scene_seek && !rigs.is_empty() && rigs.iter().all(|r| r.eval.is_some()) {
        let mut pal = Vec::with_capacity(frames * total_bones);
        let mut static_worlds = true;
        for frame in start..=end {
            check_cancel()?;
            let sample_frame = frame as f32 + subframe;
            for rig in &rigs {
                let Some(eval) = &rig.eval else {
                    static_worlds = false;
                    break;
                };
                let Ok(posed) = eval.evaluate(sample_frame) else {
                    static_worlds = false;
                    break;
                };
                if !posed.world.abs_diff_eq(rig.initial_world, 1e-5) {
                    static_worlds = false;
                    break;
                }
                for &(pose_idx, rest_inv) in &rig.deform {
                    let m = if rig.rest_pos {
                        posed.world
                    } else {
                        let bone = *posed.bones.get(pose_idx).ok_or("missing evaluated bone")?;
                        posed.world * bone * rest_inv
                    };
                    pal.push(m);
                }
            }
            if !static_worlds {
                break;
            }
        }
        if static_worlds {
            for t in &mut tracks {
                if let Some(v) = &mut t.samples {
                    v.resize(frames, t.initial);
                }
                if t.camera {
                    let opt = initial_optics.get(&t.name).copied().unwrap_or([50.0, 6.0]);
                    t.lenses.resize(frames, opt);
                }
            }
            fast_palettes = Some(pal);
        }
    }

    let palettes = if let Some(pal) = fast_palettes {
        pal
    } else {
        let mut pal = Vec::with_capacity(frames * total_bones);
        for (f, frame) in (start..=end).enumerate() {
            check_cancel()?;
            engine.scene_set_frame(frame).map_err(|e| e.to_string())?;
            let sampled = sample_poses(engine, &members);
            for t in &mut tracks {
                let (sample, optics) = sampled.get(&t.name).copied().unwrap_or((t.initial, None));
                if t.samples.is_none() && sample != t.initial {
                    active += 1;
                    layout(active)?;
                    t.samples = Some(vec![t.initial; f]);
                }
                if let Some(v) = &mut t.samples {
                    v.push(sample);
                }
                if t.camera {
                    t.lenses.push(optics.unwrap_or([50.0, 6.0]));
                }
            }
            let sample_frame = frame as f32 + subframe;
            for rig in &rigs {
                if let Some(eval) = &rig.eval
                    && let Ok(posed) = eval.evaluate(sample_frame)
                {
                    for &(pose_idx, rest_inv) in &rig.deform {
                        let m = if rig.rest_pos {
                            posed.world
                        } else {
                            let bone = *posed.bones.get(pose_idx).ok_or("missing evaluated bone")?;
                            posed.world * bone * rest_inv
                        };
                        pal.push(m);
                    }
                } else {
                    let posed = engine
                        .evaluated_bone_matrices(rig.handle)
                        .map_err(|e| e.to_string())?;
                    for &(pose_idx, rest_inv) in &rig.deform {
                        let bone = posed.bones.get(pose_idx).ok_or("missing evaluated bone")?;
                        pal.push(posed.world * bone.matrix * rest_inv);
                    }
                }
            }
        }
        pal
    };

    let offsets = layout(active)?;
    let mut bytes = vec![0u8; offsets.bytes];
    let mut animated_objects = Vec::new();
    let mut animated_cameras = Vec::new();
    for t in tracks {
        let Some(samples) = t.samples else { continue };
        let index = animated_objects.len();
        let row = json!({"name": t.name, "index": index});
        if t.camera {
            for (f, lens) in t.lenses.into_iter().enumerate() {
                floats(
                    &mut bytes,
                    offsets.camera_lenses + (f * cameras + animated_cameras.len()) * 8,
                    lens,
                );
            }
            animated_cameras.push(row.clone());
        }
        for (f, sample) in samples.into_iter().enumerate() {
            let i = f * active + index;
            floats(&mut bytes, i * 64, sample.matrix.to_cols_array());
            bytes[offsets.visibility + i] = u8::from(sample.visible);
        }
        animated_objects.push(row);
    }
    for (i, m) in palettes.into_iter().enumerate() {
        floats(
            &mut bytes,
            offsets.bone_palettes + i * 64,
            m.to_cols_array(),
        );
    }
    let armatures: Vec<Value> = rigs
        .iter()
        .map(|r| {
            json!({
                "name": r.name,
                "bone_names": r.bones,
                "bone_count": r.bones.len(),
            })
        })
        .collect();
    let mut first = 0usize;
    let mut skinned_meshes = Vec::with_capacity(skins.len());
    for skin in skins {
        let joints_off = offsets.skin_joints + first * 8;
        let weights_off = offsets.skin_weights + first * 16;
        let positions_off = offsets.rest_positions + first * 12;
        let normals_off = offsets.rest_normals + first * 12;
        for (i, v) in skin.data.iter().enumerate() {
            for (k, j) in v.joints.iter().enumerate() {
                let at = joints_off + i * 8 + k * 2;
                bytes[at..at + 2].copy_from_slice(&j.to_le_bytes());
            }
            floats(&mut bytes, weights_off + i * 16, v.weights);
            floats(&mut bytes, positions_off + i * 12, v.position);
            floats(&mut bytes, normals_off + i * 12, v.normal);
        }
        skinned_meshes.push(json!({
            "object_name": skin.name,
            "mesh_hash": skin.hash,
            "armature_index": skin.armature,
            "vertex_count": skin.count,
            "bind_world_matrix": skin.bind.to_cols_array(),
            "mesh_to_armature": skin.to_rig.to_cols_array(),
            "joints_offset": joints_off,
            "weights_offset": weights_off,
            "positions_offset": positions_off,
            "normals_offset": normals_off,
            "preserve_volume": skin.preserve_volume,
        }));
        first += skin.count;
    }
    let header = json!({
        "schema": SCHEMA,
        "scene_revision": revision,
        "frame_start": start,
        "frame_end": end,
        "frame_count": frames,
        "fps": fps,
        "include_skin": include_skin,
        "animated_objects": animated_objects,
        "animated_cameras": animated_cameras,
        "armatures": armatures,
        "skinned_meshes": skinned_meshes,
        "binary_bytes": bytes.len(),
        "offsets": offsets,
    });
    Ok((header, bytes))
}

fn floats<const N: usize>(out: &mut [u8], at: usize, values: [f32; N]) {
    for (chunk, v) in out[at..].as_chunks_mut::<4>().0.iter_mut().zip(values) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
}

/// Default frame window per `.bmot` v1 binary motion chunk (`96` frames, `~195 KB` for 127 MHR bones).
pub const DEFAULT_BMOT_CHUNK_FRAMES: usize = 96;

/// Metadata descriptor for one content-addressed `.bmot` v1 motion chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipChunkRef {
    pub clip: String,
    pub first_frame: i32,
    pub frame_count: u16,
    pub bmot_hash: [u8; 32],
    pub byte_len: u32,
}

/// Split `BSG1`-aligned mesh attribute slabs (`positions`, `normals`, `indices`, `uv`, `edge`).
#[derive(Clone, Debug)]
pub struct BsgSplitMesh {
    pub mesh_hash: [u8; 32],
    pub vertices: u32,
    pub triangles: u32,
    pub pos_hash: [u8; 32],
    pub pos_bytes: std::sync::Arc<Vec<u8>>,
    pub norm_hash: [u8; 32],
    pub norm_bytes: std::sync::Arc<Vec<u8>>,
    pub idx_hash: [u8; 32],
    pub idx_bytes: std::sync::Arc<Vec<u8>>,
    pub uv_hash: [u8; 32],
    pub uv_bytes: Option<std::sync::Arc<Vec<u8>>>,
    pub edge_hash: [u8; 32],
    pub edge_bytes: std::sync::Arc<Vec<u8>>,
}

/// GPU skinning slab (`48` bytes/vertex: `pos: [f32; 3], norm: [f32; 3], joints: [u16; 4], weights: [f32; 4]`)
/// paired with its bind transforms and deform bone order.
#[derive(Clone, Debug)]
pub struct BsgSplitSkin {
    pub object_name: String,
    pub rig_name: String,
    pub mesh_hash: [u8; 32],
    pub bone_names: Vec<String>,
    pub vertices: u32,
    pub bind: [f32; 16],
    pub mesh_to_rig: [f32; 16],
    pub preserve_volume: bool,
    pub skin_hash: [u8; 32],
    pub skin_bytes: std::sync::Arc<Vec<u8>>,
}

fn ortho_cols_mat3(m: glam::Mat3) -> glam::Mat3 {
    let cx = m.x_axis.try_normalize().unwrap_or(Vec3::X);
    let cy_raw = m.y_axis - cx * m.y_axis.dot(cx);
    let cy = cy_raw.try_normalize().unwrap_or_else(|| {
        let alt = if cx.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
        (alt - cx * alt.dot(cx)).normalize()
    });
    let cz = cx.cross(cy).normalize();
    glam::Mat3::from_cols(cx, cy, cz)
}

fn mat4_rot3(m: Mat4) -> glam::Mat3 {
    ortho_cols_mat3(glam::Mat3::from_cols(
        m.x_axis.truncate(),
        m.y_axis.truncate(),
        m.z_axis.truncate(),
    ))
}

fn align_quat_hemisphere(q: glam::Quat, prev: glam::Quat) -> glam::Quat {
    let qn = if q.is_finite() && q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        glam::Quat::IDENTITY
    };
    if qn.dot(prev) < 0.0 { -qn } else { qn }
}

/// Build split `BSG1` attribute slabs (`positions`, `normals`, `indices`, `uv`, `edge`)
/// from an evaluated mesh and its BSG1 snapshot.
pub fn split_evaluated_mesh(
    graph: &ba_data_abi::scene_graph::Snapshot,
    mesh: &ba_core::dom::eval::EvaluatedMesh,
    authored: Option<&ba_data_abi::blend::mesh::Mesh>,
) -> Result<BsgSplitMesh> {
    use std::sync::Arc;

    let v = mesh.positions.len();
    let t = mesh.triangles.len();
    let vertices = u32::try_from(v).map_err(|_| "mesh vertex count overflow".to_owned())?;
    let triangles = u32::try_from(t).map_err(|_| "mesh triangle count overflow".to_owned())?;

    let bsg_view = graph.mesh_view(mesh.geometry);

    let (pos_hash, pos_bytes) = if let Some(ref view) = bsg_view
        && view.positions.len() == v
        && let Some(raw) = graph.bytes(view.record.positions)
        && raw.len() == v * 12
    {
        (view.record.positions, Arc::new(raw.to_vec()))
    } else {
        let mut buf = Vec::with_capacity(v * 12);
        for p in &mesh.positions {
            for f in p {
                buf.extend_from_slice(&f.to_le_bytes());
            }
        }
        (*blake3::hash(&buf).as_bytes(), Arc::new(buf))
    };

    let (norm_hash, norm_bytes) = if !mesh.corner_normals
        && mesh.normals.len() == v
        && let Some(ref view) = bsg_view
        && view.normals.is_some_and(|n| n.len() == v)
        && let Some(raw) = graph.bytes(view.record.normals)
        && raw.len() == v * 12
    {
        (view.record.normals, Arc::new(raw.to_vec()))
    } else {
        let normals = vertex_normals(mesh)?;
        let mut buf = Vec::with_capacity(v * 12);
        for n in &normals {
            for f in n {
                buf.extend_from_slice(&f.to_le_bytes());
            }
        }
        (*blake3::hash(&buf).as_bytes(), Arc::new(buf))
    };

    let (idx_hash, idx_bytes) = if let Some(ref view) = bsg_view
        && view.indices.len() == t
        && let Some(raw) = graph.bytes(view.record.indices)
        && raw.len() == t * 12
    {
        for &[a, b, c] in &mesh.triangles {
            if a as usize >= v || b as usize >= v || c as usize >= v {
                return Err("invalid index".into());
            }
        }
        (view.record.indices, Arc::new(raw.to_vec()))
    } else {
        let mut buf = Vec::with_capacity(t * 12);
        for &[a, b, c] in &mesh.triangles {
            if a as usize >= v || b as usize >= v || c as usize >= v {
                return Err("invalid index".into());
            }
            buf.extend_from_slice(&a.to_le_bytes());
            buf.extend_from_slice(&b.to_le_bytes());
            buf.extend_from_slice(&c.to_le_bytes());
        }
        (*blake3::hash(&buf).as_bytes(), Arc::new(buf))
    };

    let (uv_hash, uv_bytes) = if let Some(ref view) = bsg_view
        && let Some(corner_uvs) = view.uv
        && !corner_uvs.is_empty()
        && v > 0
    {
        if corner_uvs.len() == v {
            let mut buf = Vec::with_capacity(v * 8);
            for uv in corner_uvs {
                buf.extend_from_slice(uv);
            }
            (*blake3::hash(&buf).as_bytes(), Some(Arc::new(buf)))
        } else if corner_uvs.len() == t * 3 {
            let mut per_vert = vec![[0u8; 8]; v];
            let mut written = vec![false; v];
            for (ti, &[a, b, c]) in mesh.triangles.iter().enumerate() {
                for (ci, vi) in [a as usize, b as usize, c as usize].into_iter().enumerate() {
                    if vi < v && !written[vi] {
                        per_vert[vi] = corner_uvs[ti * 3 + ci];
                        written[vi] = true;
                    }
                }
            }
            let mut buf = Vec::with_capacity(v * 8);
            for uv in &per_vert {
                buf.extend_from_slice(uv);
            }
            (*blake3::hash(&buf).as_bytes(), Some(Arc::new(buf)))
        } else {
            ([0u8; 32], None)
        }
    } else {
        ([0u8; 32], None)
    };

    let edges = watch::triangle_edge_masks(mesh, authored);
    let edge_hash = *blake3::hash(&edges).as_bytes();
    let edge_bytes = Arc::new(edges);

    let mut mh = blake3::Hasher::new();
    mh.update(b"BKU2_BSG1_SPLIT_MESH_V1");
    mh.update(&vertices.to_le_bytes());
    mh.update(&triangles.to_le_bytes());
    mh.update(&pos_hash);
    mh.update(&norm_hash);
    mh.update(&idx_hash);
    mh.update(&uv_hash);
    mh.update(&edge_hash);
    let mesh_hash = *mh.finalize().as_bytes();

    Ok(BsgSplitMesh {
        mesh_hash,
        vertices,
        triangles,
        pos_hash,
        pos_bytes,
        norm_hash,
        norm_bytes,
        idx_hash,
        idx_bytes,
        uv_hash,
        uv_bytes,
        edge_hash,
        edge_bytes,
    })
}

/// Structural signature of a skinned mesh object so `BKU2` evaluates `MeshRest` + `SkinWeights`
/// once and never re-evaluates on frame scrubs, pose edits, or clip switches.
pub fn skinned_object_signatures(engine: &NativeEngine) -> BTreeMap<String, [u8; 32]> {
    let file = engine.document();
    let Ok(scene_h) = engine.active_scene() else {
        return BTreeMap::new();
    };
    let Ok(scene) = engine.value(scene_h) else {
        return BTreeMap::new();
    };
    let members: BTreeSet<String> =
        watch::collection_memberships(file, scene.ptr("master_collection"))
            .into_keys()
            .collect();
    let mut out = BTreeMap::new();
    for ob in file.ids("OB") {
        let name = ob.id_name().to_owned();
        if !members.contains(&name) {
            continue;
        }
        if !matches!(ObjectType::from_raw(ob.int("type") as i16), ObjectType::Mesh) {
            continue;
        }
        let vis_flag = if ob.field("visibility_flag").is_some() {
            ob.int("visibility_flag")
        } else {
            ob.int("restrictflag")
        };
        if vis_flag & (1 | 4) != 0 || matches!(ob.int("dt"), 1 | 2) {
            continue;
        }
        let mut arm_target = None;
        let mut mod_count = 0u32;
        for md in ob.list("modifiers") {
            mod_count += 1;
            if md.int("modifier.type") == 8 && (md.int("modifier.mode") & 1 != 0) {
                let flags = md.int("deformflag");
                if flags & 1 != 0
                    && md.string("defgrp_name").is_empty()
                    && flags & 2 == 0
                    && let Some(target) = md.follow("object")
                {
                    arm_target = Some((target.id_name().to_owned(), target.ptr("data"), flags));
                    break;
                }
            }
        }
        let Some((rig_name, arm_data_old, flags)) = arm_target else {
            continue;
        };
        let data_old = ob.ptr("data");
        let mut hasher = blake3::Hasher::new();
        hasher.update(name.as_bytes());
        hasher.update(&[0]);
        hasher.update(rig_name.as_bytes());
        hasher.update(&data_old.to_le_bytes());
        hasher.update(&arm_data_old.to_le_bytes());
        hasher.update(&flags.to_le_bytes());
        hasher.update(&mod_count.to_le_bytes());
        if let Some(me) = ob.follow("data") {
            hasher.update(&me.int("totvert").to_le_bytes());
            hasher.update(&me.int("totface").to_le_bytes());
            hasher.update(&me.int("totpoly").to_le_bytes());
            hasher.update(&me.int("totloop").to_le_bytes());
            hasher.update(&me.ptr("dvert").to_le_bytes());
        }
        out.insert(name, *hasher.finalize().as_bytes());
    }
    out
}

/// Evaluate rest/undeformed `MeshRest` (`BsgSplitMesh`) and 48-byte GPU `SkinWeights` (`BsgSplitSkin`)
/// for every ARMATURE-skinned mesh in the scene, restoring the exact pre-call checkpoint cleanly.
pub fn capture_rest_skins(
    engine: &mut NativeEngine,
) -> Result<BTreeMap<String, (BsgSplitMesh, BsgSplitSkin)>> {
    let sigs = skinned_object_signatures(engine);
    if sigs.is_empty() {
        return Ok(BTreeMap::new());
    }
    let checkpoint = engine.checkpoint();
    let res = capture_rest_skins_inner(engine);
    let restored = engine.restore(&checkpoint).map_err(|e| e.to_string());
    match (res, restored) {
        (Ok(v), Ok(())) => Ok(v),
        (Err(e), _) => Err(e),
        (Ok(_), Err(e)) => Err(format!("rest skin restore failed: {e}")),
    }
}

fn capture_rest_skins_inner(
    engine: &mut NativeEngine,
) -> Result<BTreeMap<String, (BsgSplitMesh, BsgSplitSkin)>> {
    use std::sync::Arc;

    let scene_handle = engine.active_scene().map_err(|e| e.to_string())?;
    let (rig_bones_map, rig_worlds, pending, mute_objects) = {
        let scene = engine.value(scene_handle).map_err(|e| e.to_string())?;
        let file = engine.document();
        let armatures_by_old: BTreeMap<u64, _> = file.armatures().map(|a| (a.old, a)).collect();
        let members: BTreeSet<String> =
            watch::collection_memberships(file, scene.ptr("master_collection"))
                .into_keys()
                .collect();
        let poses = sample_poses(engine, &members);
        let mut rig_bones_map = BTreeMap::<String, Vec<String>>::new();
        let mut rig_worlds = BTreeMap::<String, Mat4>::new();
        let mut pending = Vec::new();
        let mut mute_objects = Vec::new();

        for ob in file.ids("OB") {
            let name = ob.id_name().to_owned();
            if !members.contains(&name) {
                continue;
            }
            let kind = ObjectType::from_raw(ob.int("type") as i16);
            let pose = poses.get(&name).map(|(p, _)| *p).unwrap_or(Pose {
                matrix: Mat4::IDENTITY,
                visible: true,
            });
            if matches!(kind, ObjectType::Armature) {
                let arm_old = ob.ptr("data");
                if let Some(arm) = armatures_by_old.get(&arm_old) {
                    let bones: Vec<String> = arm
                        .bones
                        .iter()
                        .filter(|b| b.flag & BONE_NO_DEFORM == 0)
                        .map(|b| b.name.clone())
                        .collect();
                    if bones.len() <= u16::MAX as usize {
                        rig_bones_map.insert(name.clone(), bones);
                        rig_worlds.insert(name, pose.matrix);
                    }
                }
            } else if matches!(kind, ObjectType::Mesh) && pose.visible {
                let mut has_active_arm = false;
                let mut found_skin = false;
                for md in ob.list("modifiers") {
                    if md.int("modifier.type") != 8 {
                        continue;
                    }
                    let mode = md.int("modifier.mode");
                    if mode & (1 | 2) != 0 {
                        has_active_arm = true;
                    }
                    if !found_skin && mode & 1 != 0 {
                        let Some(target) = md.follow("object") else {
                            continue;
                        };
                        let flags = md.int("deformflag");
                        if flags & 1 != 0 && md.string("defgrp_name").is_empty() && flags & 2 == 0 {
                            found_skin = true;
                            pending.push(PendingSkin {
                                ob_old: ob.old(),
                                name: name.clone(),
                                target_rig: target.id_name().to_owned(),
                                bind: pose.matrix,
                                preserve_volume: flags & 4 != 0,
                            });
                        }
                    }
                }
                if has_active_arm {
                    mute_objects.push(name);
                }
            }
        }
        (rig_bones_map, rig_worlds, pending, mute_objects)
    };

    if pending.is_empty() {
        return Ok(BTreeMap::new());
    }

    for obj_name in &mute_objects {
        if let Ok(ob_h) = engine.find(Kind::Object, obj_name)
            && let Ok(mods) = engine.modifiers(ob_h)
        {
            for md_h in mods {
                if engine
                    .value(md_h)
                    .is_ok_and(|v| v.int("modifier.type") == 8)
                {
                    let _ = engine.set_bool(md_h, "show_viewport", false);
                    let _ = engine.set_bool(md_h, "show_render", false);
                }
            }
        }
    }

    let rest_graph = engine.snapshot();
    let rest_evaluated =
        ba_core::dom::eval::evaluated_meshes(&rest_graph).map_err(|e| e.to_string())?;
    let rest_by_name: BTreeMap<&str, &ba_core::dom::eval::EvaluatedMesh> =
        rest_evaluated.iter().map(|m| (m.name.as_str(), m)).collect();
    let file = engine.document();

    let mut out = BTreeMap::new();
    for item in pending {
        let Some(&rest_mesh) = rest_by_name.get(item.name.as_str()) else {
            continue;
        };
        if rest_mesh.visibility == 0
            || rest_mesh.positions.is_empty()
            || rest_mesh.triangles.is_empty()
        {
            continue;
        }
        let Some(rig_bones) = rig_bones_map.get(&item.target_rig) else {
            continue;
        };
        let Some(&rig_world) = rig_worlds.get(&item.target_rig) else {
            continue;
        };
        let to_rig = rig_world.inverse() * item.bind;
        if !to_rig.is_finite() || !to_rig.inverse().is_finite() {
            continue;
        }
        let Some(ob) = file.get(item.ob_old) else {
            continue;
        };
        let Some(data) = ob.follow("data") else {
            continue;
        };
        let Ok(blend_mesh) = file.mesh(data.old()) else {
            continue;
        };
        let count = rest_mesh.positions.len();
        if blend_mesh.positions.len() != count {
            continue;
        }
        let split_mesh = split_evaluated_mesh(&rest_graph, rest_mesh, Some(&blend_mesh))?;
        let normals = vertex_normals(rest_mesh)?;

        let groups: Vec<String> = if !blend_mesh.vertex_groups.is_empty() {
            blend_mesh.vertex_groups.clone()
        } else {
            ob.list("defbase")
                .map(|g| g.string("name").to_owned())
                .collect()
        };
        let bone_index_by_name: BTreeMap<&str, usize> = rig_bones
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();
        let group_to_bone: Vec<Option<usize>> = groups
            .iter()
            .map(|g| bone_index_by_name.get(g.as_str()).copied())
            .collect();

        let raw_weights = if blend_mesh.weights.len() == count && !blend_mesh.weights.is_empty() {
            blend_mesh.weights
        } else {
            legacy_weights(data, count)?
        };
        if raw_weights.len() != count {
            continue;
        }

        let normal_matrix = to_rig.inverse().transpose();
        let rigid_fallback = rig_bones.len() as u16;
        // Exact 48-byte packed GPU skinning vertex layout:
        // [0..12] pos: [f32; 3], [12..24] norm: [f32; 3], [24..32] joints: [u16; 4], [32..48] weights: [f32; 4]
        let mut skin_buf = Vec::with_capacity(count * 48);
        for i in 0..count {
            let mut mapped = Vec::new();
            for &(grp, w) in &raw_weights[i] {
                if w.is_finite()
                    && w > 0.0
                    && let Some(Some(bi)) = group_to_bone.get(grp as usize)
                {
                    mapped.push((*bi, w));
                }
            }
            let (joints, weights) = top_four(&mut mapped, rigid_fallback);
            let p = to_rig
                .transform_point3(Vec3::from(rest_mesh.positions[i]))
                .to_array();
            let n = normal_matrix
                .transform_vector3(Vec3::from(normals[i]))
                .normalize_or_zero()
                .to_array();
            for f in p {
                skin_buf.extend_from_slice(&f.to_le_bytes());
            }
            for f in n {
                skin_buf.extend_from_slice(&f.to_le_bytes());
            }
            for j in joints {
                skin_buf.extend_from_slice(&j.to_le_bytes());
            }
            for w in weights {
                skin_buf.extend_from_slice(&w.to_le_bytes());
            }
        }
        let skin_hash = *blake3::hash(&skin_buf).as_bytes();
        let split_skin = BsgSplitSkin {
            object_name: item.name.clone(),
            rig_name: item.target_rig,
            mesh_hash: split_mesh.mesh_hash,
            bone_names: rig_bones.clone(),
            vertices: split_mesh.vertices,
            bind: item.bind.to_cols_array(),
            mesh_to_rig: to_rig.to_cols_array(),
            preserve_volume: item.preserve_volume,
            skin_hash,
            skin_bytes: Arc::new(skin_buf),
        };
        out.insert(item.name, (split_mesh, split_skin));
    }
    Ok(out)
}

struct ResolvedClipSource<'a> {
    rig_name: String,
    rig_ob: BlendValue<'a>,
    armature: ba_data_abi::blend::rig::Armature,
    clip_name: String,
    action_name: String,
    action: Option<(i32, ba_data_abi::blend::rig::Action)>,
    start_frame: i32,
    end_frame: i32,
    fps: f32,
    looping: bool,
    animator_frames: BTreeSet<i32>,
}

fn resolve_primary_rig<'a>(
    engine: &'a NativeEngine,
) -> Option<(String, String, BlendValue<'a>, ba_data_abi::blend::rig::Armature)> {
    let file = engine.document();
    let scene_h = engine.active_scene().ok()?;
    let scene = engine.value(scene_h).ok()?;
    let members: BTreeSet<String> =
        watch::collection_memberships(file, scene.ptr("master_collection"))
            .into_keys()
            .collect();
    let armatures: BTreeMap<u64, _> = file.armatures().map(|a| (a.old, a)).collect();

    if let Some(active) = engine.active_object()
        && let Ok(v) = engine.value(active)
    {
        let name = v.id_name().to_owned();
        if members.contains(&name)
            && matches!(ObjectType::from_raw(v.int("type") as i16), ObjectType::Armature)
            && let Some(arm) = armatures.get(&v.ptr("data")).cloned()
        {
            let actor = name.strip_suffix(".Rig").unwrap_or(&name).to_owned();
            if let Some(ob) = file.ids("OB").find(|o| o.id_name() == name) {
                return Some((name, actor, ob, arm));
            }
        }
    }

    let mut fallback = None;
    for ob in file.ids("OB") {
        let name = ob.id_name().to_owned();
        if !members.contains(&name) {
            continue;
        }
        if !matches!(ObjectType::from_raw(ob.int("type") as i16), ObjectType::Armature) {
            continue;
        }
        let Some(arm) = armatures.get(&ob.ptr("data")).cloned() else {
            continue;
        };
        let actor = name.strip_suffix(".Rig").unwrap_or(&name).to_owned();
        let has_studio = engine
            .find(Kind::Object, &name)
            .ok()
            .is_some_and(|h| engine.idprop_get(h, "baku_anim_studio_v1").is_ok());
        let is_mhr = (arm.bone("l_upleg").is_some() && arm.bone("c_spine0").is_some())
            || (arm.bone("pelvis").is_some() && arm.bone("l_hip").is_some());
        if has_studio || is_mhr {
            return Some((name, actor, ob, arm));
        }
        if fallback.is_none() {
            fallback = Some((name, actor, ob, arm));
        }
    }
    fallback
}

fn find_action_for_clip(
    file: &ba_data_abi::blend::Blend<'_>,
    actor_name: &str,
    rig_name: &str,
    requested: &str,
    studio_action_hint: Option<&str>,
) -> Option<(String, i32, ba_data_abi::blend::rig::Action)> {
    let candidates = [
        studio_action_hint.unwrap_or(""),
        requested,
        &format!("BMOT_{actor_name}_{requested}"),
        &format!("{actor_name}.{requested}"),
        &format!("{actor_name}_{requested}"),
        &format!("{rig_name}_{requested}"),
    ];
    for cand in candidates {
        if cand.is_empty() {
            continue;
        }
        if let Some(raw) = file
            .ids("AC")
            .find(|a| a.id_name() == cand || a.id_name().eq_ignore_ascii_case(cand))
            && let Some(act) = ba_data_abi::blend::rig::action(raw)
        {
            let ob_slot = format!("OB{rig_name}");
            let slot_handle = act
                .slots
                .iter()
                .find(|s| s.name == ob_slot)
                .or_else(|| act.slots.first())
                .map_or(0, |s| s.handle);
            return Some((raw.id_name().to_owned(), slot_handle, act));
        }
    }
    None
}

fn resolve_clip_source<'a>(
    engine: &'a NativeEngine,
    action_or_clip: Option<&str>,
) -> Option<ResolvedClipSource<'a>> {
    let (rig_name, actor_name, rig_ob, armature) = resolve_primary_rig(engine)?;
    let file = engine.document();
    let scene_h = engine.active_scene().ok()?;
    let scene = engine.value(scene_h).ok()?;
    let scene_sfra = (scene.int("r.sfra") as i32).max(1);
    let scene_efra = (scene.int("r.efra") as i32).max(scene_sfra);
    let fps_num = (scene.int("r.frs_sec") as f32).max(1.0);
    let fps_base = {
        let b = scene.float("r.frs_sec_base");
        if b.is_finite() && b > 0.0 { b } else { 1.0 }
    };
    let mut fps = fps_num / fps_base;
    let mut looping = false;
    let mut meta_len: Option<i32> = None;
    let mut animator_frames = BTreeSet::new();
    let mut studio_active_clip: Option<String> = None;
    let mut studio_action_hint: Option<String> = None;

    let scene_meta_val = engine
        .idprop_get(scene_h, "baku_anim_studio")
        .ok()
        .and_then(|v| v.as_str().and_then(|s| serde_json::from_str::<Value>(s).ok()));
    if let Some(ref sm) = scene_meta_val
        && let Some(ac) = sm.get("active_clip").and_then(Value::as_str)
        && !ac.is_empty()
    {
        studio_active_clip = Some(ac.to_owned());
    }

    let rig_studio_val = engine
        .find(Kind::Object, &rig_name)
        .ok()
        .and_then(|h| engine.idprop_get(h, "baku_anim_studio_v1").ok())
        .and_then(|v| v.as_str().and_then(|s| serde_json::from_str::<Value>(s).ok()));
    if studio_active_clip.is_none()
        && let Some(ref rs) = rig_studio_val
        && let Some(ac) = rs.get("activeClip").and_then(Value::as_str)
        && !ac.is_empty()
    {
        studio_active_clip = Some(ac.to_owned());
    }

    let bound_pair = ba_data_abi::blend::rig::anim_data(rig_ob).and_then(|ad| {
        if ad.action == 0 {
            return None;
        }
        let raw = file.get(ad.action)?;
        let act = ba_data_abi::blend::rig::action(raw)?;
        let slot = if ad.slot_handle != 0 {
            ad.slot_handle
        } else {
            act.slots.first().map_or(0, |s| s.handle)
        };
        Some((raw.id_name().to_owned(), slot, act))
    });

    let requested_clip = action_or_clip
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| studio_active_clip.clone())
        .or_else(|| bound_pair.as_ref().map(|(n, _, _)| n.clone()))
        .unwrap_or_else(|| "default".to_owned());

    if let Some(ref rs) = rig_studio_val
        && let Some(clip_obj) = rs
            .get("library")
            .and_then(|lib| lib.get(&actor_name).or_else(|| lib.get(&rig_name)))
            .and_then(|alib| alib.get("clips"))
            .and_then(|clips| clips.get(&requested_clip))
    {
        if let Some(act_str) = clip_obj
            .get("action")
            .or_else(|| clip_obj.get("actionName"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            studio_action_hint = Some(act_str.to_owned());
        }
        if let Some(l) = clip_obj.get("length").and_then(Value::as_i64)
            && let Ok(li) = i32::try_from(l)
            && li >= 1
        {
            meta_len = Some(li);
        }
        if let Some(f) = clip_obj.get("fps").and_then(Value::as_f64)
            && f.is_finite()
            && f > 0.0
        {
            fps = f as f32;
        }
        if let Some(lp) = clip_obj.get("looping").or_else(|| clip_obj.get("loop")).and_then(Value::as_bool) {
            looping = lp;
        }
        if let Some(keys) = clip_obj.get("keys").and_then(Value::as_array) {
            for k in keys {
                let is_anim = k.get("author").and_then(Value::as_str) == Some("animator")
                    || k.get("author").and_then(Value::as_u64) == Some(0);
                if is_anim
                    && let Some(fr) = k.get("frame").and_then(Value::as_i64)
                    && let Ok(fri) = i32::try_from(fr)
                {
                    animator_frames.insert(fri);
                }
            }
        }
    }

    if let Some(ref sm) = scene_meta_val
        && let Some(tracks) = sm.get("tracks").and_then(Value::as_array)
    {
        for tr in tracks {
            let tr_actor = tr.get("actor").and_then(Value::as_str).unwrap_or("");
            let tr_clip = tr.get("clip").and_then(Value::as_str).unwrap_or("");
            if (tr_actor == rig_name || tr_actor == actor_name) && tr_clip == requested_clip {
                if meta_len.is_none()
                    && let Some(l) = tr.get("length").and_then(Value::as_i64)
                    && let Ok(li) = i32::try_from(l)
                    && li >= 1
                {
                    meta_len = Some(li);
                }
                if let Some(f) = tr.get("fps").and_then(Value::as_f64)
                    && f.is_finite()
                    && f > 0.0
                {
                    fps = f as f32;
                }
                if let Some(lp) = tr.get("loop").or_else(|| tr.get("looping")).and_then(Value::as_bool) {
                    looping = lp;
                }
                if let Some(keys) = tr.get("keys").and_then(Value::as_array) {
                    for k in keys {
                        let is_anim = k.get("author").and_then(Value::as_str) == Some("animator")
                            || k.get("author").and_then(Value::as_u64) == Some(0);
                        if is_anim
                            && let Some(fr) = k.get("frame").and_then(Value::as_i64)
                            && let Ok(fri) = i32::try_from(fr)
                        {
                            animator_frames.insert(fri);
                        }
                    }
                }
            }
        }
    }

    let resolved_action = if let Some(explicit) = action_or_clip.filter(|s| !s.is_empty()) {
        find_action_for_clip(
            file,
            &actor_name,
            &rig_name,
            explicit,
            studio_action_hint.as_deref(),
        )
        .or(bound_pair)
    } else if let Some(ref hint) = studio_action_hint {
        find_action_for_clip(file, &actor_name, &rig_name, &requested_clip, Some(hint))
            .or(bound_pair)
    } else {
        bound_pair.or_else(|| {
            find_action_for_clip(file, &actor_name, &rig_name, &requested_clip, None)
        })
    };

    let (action_name, action_opt, start_frame, end_frame) = match resolved_action {
        Some((act_name, slot_h, act)) => {
            let (start, end) = if let Some(len) = meta_len {
                (1, len.max(1))
            } else if act.frame_end > act.frame_start {
                let s = (act.frame_start.round() as i32).max(1);
                let e = (act.frame_end.round() as i32).max(s);
                (s, e)
            } else {
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for c in act.fcurves.iter().chain(act.slot_fcurves(slot_h)) {
                    for k in c.keys() {
                        if k.frame.is_finite() {
                            lo = lo.min(k.frame);
                            hi = hi.max(k.frame);
                        }
                    }
                }
                if lo.is_finite() && hi.is_finite() {
                    let s = (lo.round() as i32).max(1);
                    let e = (hi.round() as i32).max(s);
                    (s, e)
                } else {
                    (scene_sfra, scene_efra)
                }
            };
            (act_name, Some((slot_h, act)), start, end)
        }
        None => {
            let end = meta_len.unwrap_or(scene_efra).max(scene_sfra);
            (requested_clip.clone(), None, scene_sfra, end)
        }
    };

    Some(ResolvedClipSource {
        rig_name,
        rig_ob,
        armature,
        clip_name: requested_clip,
        action_name,
        action: action_opt,
        start_frame,
        end_frame,
        fps,
        looping,
        animator_frames,
    })
}

/// Compute a fast `BLAKE3` cache signature `(clip_name, action_name, fcurve_digest)` for the
/// session's `.bmot` chunk cache (`(action_name, fcurve_digest, chunk_idx)`).
pub fn clip_cache_signature(
    engine: &NativeEngine,
    action_or_clip: Option<&str>,
) -> Option<(String, String, [u8; 32])> {
    let src = resolve_clip_source(engine, action_or_clip)?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"BKU2_BMOT_CLIP_SIG_V1");
    hasher.update(src.rig_name.as_bytes());
    hasher.update(&[0]);
    hasher.update(src.clip_name.as_bytes());
    hasher.update(&[0]);
    hasher.update(src.action_name.as_bytes());
    hasher.update(&src.start_frame.to_le_bytes());
    hasher.update(&src.end_frame.to_le_bytes());
    hasher.update(&src.fps.to_le_bytes());
    hasher.update(&[u8::from(src.looping)]);
    for &af in &src.animator_frames {
        hasher.update(&af.to_le_bytes());
    }
    for b in &src.armature.bones {
        if b.flag & BONE_NO_DEFORM == 0 {
            hasher.update(b.name.as_bytes());
            for col in &b.rest {
                for f in col {
                    hasher.update(&f.to_le_bytes());
                }
            }
        }
    }
    if let Some((slot_h, ref act)) = src.action {
        for c in act.fcurves.iter().chain(act.slot_fcurves(slot_h)) {
            hasher.update(c.rna_path.as_bytes());
            hasher.update(&c.array_index.to_le_bytes());
            let keys = c.keys();
            hasher.update(&(keys.len() as u32).to_le_bytes());
            for k in keys {
                hasher.update(&k.frame.to_le_bytes());
                hasher.update(&k.value.to_le_bytes());
                hasher.update(&k.interpolation.to_le_bytes());
                hasher.update(&k.handle_left[0].to_le_bytes());
                hasher.update(&k.handle_left[1].to_le_bytes());
                hasher.update(&k.handle_right[0].to_le_bytes());
                hasher.update(&k.handle_right[1].to_le_bytes());
            }
        }
    } else if let Ok(Some(pose)) = ba_data_abi::blend::pose::pose(src.rig_ob) {
        for ch in &pose.channels {
            hasher.update(ch.name.as_bytes());
            for f in ch.location {
                hasher.update(&f.to_le_bytes());
            }
            for f in ch.rotation_quaternion {
                hasher.update(&f.to_le_bytes());
            }
            for f in ch.rotation_euler {
                hasher.update(&f.to_le_bytes());
            }
        }
    }
    Some((src.clip_name, src.action_name, *hasher.finalize().as_bytes()))
}

/// Content-addressed `.bmot` v1 chunk payload tuple `(bmot_hash, raw_bmot_bytes)`.
pub type BmotChunkBlob = ([u8; 32], std::sync::Arc<Vec<u8>>);

/// Evaluate the rig across `chunk_frames` windows (default `96` frames: `1..=96`, `97..=120`, ...)
/// purely from rest bones + F-curves (**ZERO CPU mesh vertex skinning!**) and encode each chunk as
/// a canonical `.bmot` v1 binary blob (`BmotClip::encode()`, `~195 KB` for 96f x 127 bones).
///
/// # Bone-Space Convention Stored in `.bmot` v1 Chunks
/// Each deform bone `j` (`0..bone_count`, in exact `BsgSkinRef.bone_names` / `playback.rs` order)
/// has armature-space rest matrix `R_j = [B_j | h_j; 0 | 1]` (`h_j = rest_head[j]`) and posed
/// armature-space matrix `P_j = [Q_j | p_j; 0 | 1]` at frame `f`.
/// Let `D_j = Q_j * B_j^T` be the armature-space delta rotation taking rest orientation `B_j` to
/// posed orientation `Q_j`:
/// - `parent_indices[j]`: deform-bone parent index (`-1` for root, else `p in 0..bone_count`).
/// - `rest_offsets[j]`: `h_j` if `parent_indices[j] < 0`, else `h_j - h_p`.
/// - `joint_rot[f * bone_count + j]`: unit quaternion `[x, y, z, w]` of `D_j` when `p < 0`, or
///   parent-relative delta `D_p^{-1} * D_j` when `p >= 0`.
/// - `root_pos[f]`: posed root head in armature space (`p_0`, or `p_1 - D_0 * rest_offsets[1]` on
///   MHR rigs where `bone 0` is `body_world` and `bone 1` is the translating `root`/`pelvis`).
///
/// On `baku-ui`, reconstructing the exact column-major `[[f32; 16]; bone_count + 1]` GPU skinning
/// palette (`rig_world * P_j * R_j^{-1}`) takes one O(J) forward pass (`< 0.05 ms` for 127 bones)
/// without needing `B_j` (bone roll) on the client:
/// 1. `rest_head[j] = if p < 0 { rest_offsets[j] } else { rest_head[p] + rest_offsets[j] }`
/// 2. `world_rot[j] = if p < 0 { q_local } else { world_rot[p] * q_local }` (`== D_j`)
/// 3. `world_pos[j] = if p < 0 { root_pos[f] } else { world_pos[p] + world_rot[p] * rest_offsets[j] }` (`== p_j`)
/// 4. `P_j * R_j^{-1} = [Mat3(world_rot[j]) | world_pos[j] - Mat3(world_rot[j]) * rest_head[j]; 0 | 1]`
/// 5. `palette[j] = rig_world * (P_j * R_j^{-1})`, and `palette[bone_count] = rig_world` (rigid fallback).
pub fn capture_bmot_chunks(
    engine: &NativeEngine,
    action_or_clip: Option<&str>,
    chunk_frames: usize,
) -> Result<(Vec<ClipChunkRef>, Vec<BmotChunkBlob>)> {
    use ba_anim::bmot::{BmotClip, KeyProvenance, RigKind};
    use std::collections::HashMap;
    use std::sync::Arc;

    let chunk_frames = chunk_frames.clamp(1, u16::MAX as usize);
    let Some(src) = resolve_clip_source(engine, action_or_clip) else {
        return Ok((Vec::new(), Vec::new()));
    };

    // Collect deform bones in exact rig deform order.
    let mut deform_arm_indices = Vec::new();
    let mut arm_to_deform = vec![None::<usize>; src.armature.bones.len()];
    let mut joint_names = Vec::new();
    let mut rest_heads = Vec::new();
    let mut rest_rots = Vec::new();
    for (ai, bone) in src.armature.bones.iter().enumerate() {
        if bone.flag & BONE_NO_DEFORM == 0 {
            let di = deform_arm_indices.len();
            arm_to_deform[ai] = Some(di);
            deform_arm_indices.push(ai);
            joint_names.push(bone.name.clone());
            let r4 = Mat4::from_cols_array_2d(&bone.rest);
            rest_heads.push(r4.w_axis.truncate());
            rest_rots.push(mat4_rot3(r4));
        }
    }
    let joint_count = deform_arm_indices.len();
    if joint_count == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if joint_count > i16::MAX as usize {
        return Err("too many deform bones for .bmot v1".into());
    }

    let mut parent_indices = Vec::with_capacity(joint_count);
    let mut rest_offsets = Vec::with_capacity(joint_count);
    for (di, &ai) in deform_arm_indices.iter().enumerate() {
        let mut anc = src.armature.bones[ai].parent;
        let mut def_parent = None;
        while let Some(p_ai) = anc {
            if let Some(p_di) = arm_to_deform.get(p_ai).copied().flatten() {
                def_parent = Some(p_di);
                break;
            }
            anc = src.armature.bones.get(p_ai).and_then(|b| b.parent);
        }
        match def_parent {
            Some(p_di) => {
                parent_indices.push(p_di as i16);
                rest_offsets.push((rest_heads[di] - rest_heads[p_di]).to_array());
            }
            None => {
                parent_indices.push(-1);
                rest_offsets.push(rest_heads[di].to_array());
            }
        }
    }

    let is_mhr = joint_names.iter().any(|n| n == "l_upleg")
        && joint_names.iter().any(|n| n == "c_spine0");
    let rig_kind = if is_mhr {
        RigKind::Mhr
    } else {
        RigKind::Canonical
    };

    // Determine whether the requested action is currently bound on `src.rig_ob` so `AnimRig::read`
    // evaluates it directly; otherwise sample F-curves directly against the rig's rest skeleton.
    let bound_act_name = ba_data_abi::blend::rig::anim_data(src.rig_ob)
        .and_then(|ad| (ad.action != 0).then(|| engine.document().get(ad.action)).flatten())
        .map(|v| v.id_name().to_owned());
    let can_use_anim_rig = src.action.is_none()
        || bound_act_name.as_deref() == Some(src.action_name.as_str());
    let anim_rig = if can_use_anim_rig {
        AnimRig::read(engine.document(), &src.rig_name, &[]).ok()
    } else {
        None
    };

    // Pre-index direct F-Curve fallback when `AnimRig` isn't bound to this action (or `bPose` absent).
    let skel_fallback = if anim_rig.is_none() {
        Some(
            ba_anim::retarget::TargetSkeleton::from_armature(&src.armature)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let pose_opt = ba_data_abi::blend::pose::pose(src.rig_ob).ok().flatten();
    let curves_vec: Vec<&ba_data_abi::blend::rig::FCurve> = match src.action {
        Some((slot_h, ref act)) => act.fcurves.iter().chain(act.slot_fcurves(slot_h)).collect(),
        None => Vec::new(),
    };
    let mut curve_map: HashMap<(&str, i32), &ba_data_abi::blend::rig::FCurve> = HashMap::new();
    for c in &curves_vec {
        curve_map.insert((c.rna_path.as_str(), c.array_index), *c);
    }

    // Identify primary root bone (`0`) and optional MHR translating child pelvis (`1`, parent == `0`).
    let primary_root = parent_indices
        .iter()
        .position(|&p| p < 0)
        .unwrap_or(0);
    let child_pelvis = (joint_names.get(primary_root).is_some_and(|n| n == "body_world"))
        .then(|| {
            parent_indices
                .iter()
                .enumerate()
                .find(|&(i, &p)| {
                    p == primary_root as i16
                        && matches!(joint_names[i].as_str(), "root" | "pelvis" | "hips" | "c_hip")
                })
                .map(|(i, _)| i)
        })
        .flatten();

    let total_frames = (src.end_frame - src.start_frame + 1).max(1) as usize;
    let num_chunks = total_frames.div_ceil(chunk_frames);
    let mut chunk_refs = Vec::with_capacity(num_chunks);
    let mut chunk_blobs = Vec::with_capacity(num_chunks);
    let mut prev_quats = vec![glam::Quat::IDENTITY; joint_count];

    for chunk_idx in 0..num_chunks {
        check_cancel()?;
        let first_offset = chunk_idx * chunk_frames;
        let count = (total_frames - first_offset).min(chunk_frames);
        let first_frame = src.start_frame + first_offset as i32;

        let mut root_pos = Vec::with_capacity(count);
        let mut joint_rot = Vec::with_capacity(count * joint_count);
        let mut key_author = Vec::with_capacity(count);

        for local_f in 0..count {
            let frame_i32 = first_frame + local_f as i32;
            let sample_f = frame_i32 as f32;
            key_author.push(if src.animator_frames.contains(&frame_i32) {
                KeyProvenance::Animator
            } else {
                KeyProvenance::Agent
            });

            // Compute armature-space delta rotation `D_j` and posed head `p_j` for each deform bone.
            let mut d_rots = vec![glam::Quat::IDENTITY; joint_count];
            let mut p_heads = vec![Vec3::ZERO; joint_count];

            if let Some(ref rig) = anim_rig
                && let Ok(posed) = rig.evaluate(sample_f)
            {
                for (di, &ai) in deform_arm_indices.iter().enumerate() {
                    let p_mat = *posed.bones.get(ai).ok_or("missing evaluated bone")?;
                    let q_mat = mat4_rot3(p_mat);
                    let d_mat = q_mat * rest_rots[di].transpose();
                    d_rots[di] = glam::Quat::from_mat3(&d_mat).normalize();
                    p_heads[di] = p_mat.w_axis.truncate();
                }
            } else if let Some(ref skel) = skel_fallback {
                let n_all = skel.bones.len();
                let topo = skel.topo_order();
                let mut all_d = vec![glam::Mat3::IDENTITY; n_all];
                let mut all_p = vec![Vec3::ZERO; n_all];
                for &ti in &topo {
                    let bname = &skel.bones[ti].name;
                    let lb_rot = skel.bones[ti].rest_rot;
                    let qp = format!("pose.bones[\"{bname}\"].rotation_quaternion");
                    let ep = format!("pose.bones[\"{bname}\"].rotation_euler");
                    let lp = format!("pose.bones[\"{bname}\"].location");

                    let ch_opt = pose_opt
                        .as_ref()
                        .and_then(|p| p.channels.iter().find(|c| c.name == *bname));
                    let def_q = ch_opt
                        .map(|c| {
                            let [w, x, y, z] = c.rotation_quaternion;
                            glam::Quat::from_xyzw(x, y, z, w)
                        })
                        .unwrap_or(glam::Quat::IDENTITY);
                    let def_e = ch_opt
                        .map(|c| Vec3::from_array(c.rotation_euler))
                        .unwrap_or(Vec3::ZERO);
                    let def_l = ch_opt
                        .map(|c| Vec3::from_array(c.location))
                        .unwrap_or(Vec3::ZERO);
                    let rot_mode = ch_opt.map_or(0, |c| c.rotation_mode);

                    let has_q = (0..4).any(|k| curve_map.contains_key(&(qp.as_str(), k)));
                    let has_e = (0..3).any(|k| curve_map.contains_key(&(ep.as_str(), k)));
                    let q_chan = if has_q || (!has_e && rot_mode == 0) {
                        let w = curve_map
                            .get(&(qp.as_str(), 0))
                            .and_then(|c| ba_anim::fcurve::evaluate(c, sample_f).ok())
                            .unwrap_or(def_q.w);
                        let x = curve_map
                            .get(&(qp.as_str(), 1))
                            .and_then(|c| ba_anim::fcurve::evaluate(c, sample_f).ok())
                            .unwrap_or(def_q.x);
                        let y = curve_map
                            .get(&(qp.as_str(), 2))
                            .and_then(|c| ba_anim::fcurve::evaluate(c, sample_f).ok())
                            .unwrap_or(def_q.y);
                        let z = curve_map
                            .get(&(qp.as_str(), 3))
                            .and_then(|c| ba_anim::fcurve::evaluate(c, sample_f).ok())
                            .unwrap_or(def_q.z);
                        let q = glam::Quat::from_xyzw(x, y, z, w);
                        if q.is_finite() && q.length_squared() > 1e-12 {
                            q.normalize()
                        } else {
                            glam::Quat::IDENTITY
                        }
                    } else {
                        let ex = curve_map
                            .get(&(ep.as_str(), 0))
                            .and_then(|c| ba_anim::fcurve::evaluate(c, sample_f).ok())
                            .unwrap_or(def_e.x);
                        let ey = curve_map
                            .get(&(ep.as_str(), 1))
                            .and_then(|c| ba_anim::fcurve::evaluate(c, sample_f).ok())
                            .unwrap_or(def_e.y);
                        let ez = curve_map
                            .get(&(ep.as_str(), 2))
                            .and_then(|c| ba_anim::fcurve::evaluate(c, sample_f).ok())
                            .unwrap_or(def_e.z);
                        let order = match rot_mode {
                            2 => glam::EulerRot::XZY,
                            3 => glam::EulerRot::YXZ,
                            4 => glam::EulerRot::YZX,
                            5 => glam::EulerRot::ZXY,
                            6 => glam::EulerRot::ZYX,
                            _ => glam::EulerRot::XYZ,
                        };
                        glam::Quat::from_euler(order, ex, ey, ez).normalize()
                    };
                    let lx = curve_map
                        .get(&(lp.as_str(), 0))
                        .and_then(|c| ba_anim::fcurve::evaluate(c, sample_f).ok())
                        .unwrap_or(def_l.x);
                    let ly = curve_map
                        .get(&(lp.as_str(), 1))
                        .and_then(|c| ba_anim::fcurve::evaluate(c, sample_f).ok())
                        .unwrap_or(def_l.y);
                    let lz = curve_map
                        .get(&(lp.as_str(), 2))
                        .and_then(|c| ba_anim::fcurve::evaluate(c, sample_f).ok())
                        .unwrap_or(def_l.z);
                    let local_t = lb_rot * Vec3::new(lx, ly, lz);
                    let local_d = lb_rot * glam::Mat3::from_quat(q_chan) * lb_rot.transpose();
                    match skel.bones[ti].parent {
                        Some(p) => {
                            all_d[ti] = all_d[p] * local_d;
                            let rest_off = skel.bones[ti].arm_head - skel.bones[p].arm_head;
                            all_p[ti] = all_p[p] + all_d[p] * (rest_off + local_t);
                        }
                        None => {
                            all_d[ti] = local_d;
                            all_p[ti] = skel.bones[ti].arm_head + local_t;
                        }
                    }
                }
                for (di, &ai) in deform_arm_indices.iter().enumerate() {
                    d_rots[di] = glam::Quat::from_mat3(&all_d[ai]).normalize();
                    p_heads[di] = all_p[ai];
                }
            }

            let root_translation = if let Some(pelvis_di) = child_pelvis {
                let off1 = Vec3::from_array(rest_offsets[pelvis_di]);
                p_heads[pelvis_di] - d_rots[primary_root] * off1
            } else {
                p_heads[primary_root]
            };
            root_pos.push(root_translation.to_array());

            for di in 0..joint_count {
                let raw_q = match parent_indices[di] {
                    p if p >= 0 => d_rots[p as usize].conjugate() * d_rots[di],
                    _ => d_rots[di],
                };
                let aligned = align_quat_hemisphere(raw_q, prev_quats[di]);
                prev_quats[di] = aligned;
                joint_rot.push(aligned.to_array());
            }
        }

        let clip_struct = BmotClip {
            fps: src.fps,
            rig_kind,
            looping: src.looping,
            joint_names: joint_names.clone(),
            parent_indices: parent_indices.clone(),
            rest_offsets: rest_offsets.clone(),
            blendshape_names: Vec::new(),
            root_pos,
            joint_rot,
            foot_contacts: None,
            key_author: Some(key_author),
            blendshapes: Vec::new(),
        };
        let encoded = clip_struct
            .encode()
            .map_err(|e| format!("encoding .bmot v1 chunk failed: {e}"))?;
        let bmot_hash = *blake3::hash(&encoded).as_bytes();
        let byte_len = u32::try_from(encoded.len()).map_err(|_| ".bmot chunk too large")?;
        chunk_refs.push(ClipChunkRef {
            clip: src.clip_name.clone(),
            first_frame,
            frame_count: count as u16,
            bmot_hash,
            byte_len,
        });
        chunk_blobs.push((bmot_hash, Arc::new(encoded)));
    }

    Ok((chunk_refs, chunk_blobs))
}

/// Reconstruct the exact column-major `[[f32; 16]; bone_count + 1]` GPU skinning palette
/// (`rig_world * world_pose_matrix * inverse_bind_rest_matrix`, plus trailing `rig_world` rigid
/// fallback slot) directly from a decoded `.bmot` v1 chunk in O(J) (`< 0.05 ms` for 127 bones).
pub fn reconstruct_bone_palette_from_bmot(
    clip: &ba_anim::bmot::BmotClip,
    frame_in_chunk: usize,
    rig_world: Mat4,
) -> Result<Vec<[f32; 16]>> {
    let joints = clip.joint_count();
    let frames = clip.frame_count();
    if frame_in_chunk >= frames {
        return Err(format!(
            "frame_in_chunk {frame_in_chunk} out of bounds for .bmot chunk of {frames} frames"
        ));
    }

    // Topological order over `parent_indices` (supports any acyclic bone order).
    let mut order = Vec::with_capacity(joints);
    let mut visited = vec![false; joints];
    fn visit(i: usize, parents: &[i16], visited: &mut [bool], order: &mut Vec<usize>) {
        if visited[i] {
            return;
        }
        let p = parents[i];
        if p >= 0 {
            visit(p as usize, parents, visited, order);
        }
        visited[i] = true;
        order.push(i);
    }
    for i in 0..joints {
        visit(i, &clip.parent_indices, &mut visited, &mut order);
    }

    let mut rest_head = vec![Vec3::ZERO; joints];
    let mut world_rot = vec![glam::Quat::IDENTITY; joints];
    let mut world_pos = vec![Vec3::ZERO; joints];
    let root_p = Vec3::from_array(clip.root_pos[frame_in_chunk]);

    for &j in &order {
        let off = Vec3::from_array(clip.rest_offsets[j]);
        let q_local = glam::Quat::from_array(clip.joint_quat(frame_in_chunk, j)).normalize();
        let p = clip.parent_indices[j];
        if p < 0 {
            rest_head[j] = off;
            world_rot[j] = q_local;
            world_pos[j] = root_p;
        } else {
            let pi = p as usize;
            rest_head[j] = rest_head[pi] + off;
            world_rot[j] = (world_rot[pi] * q_local).normalize();
            world_pos[j] = world_pos[pi] + world_rot[pi] * off;
        }
    }

    let mut palette = Vec::with_capacity(joints + 1);
    for j in 0..joints {
        let rot3 = glam::Mat3::from_quat(world_rot[j]);
        let trans = world_pos[j] - rot3 * rest_head[j];
        let arm_delta = Mat4::from_cols(
            rot3.x_axis.extend(0.0),
            rot3.y_axis.extend(0.0),
            rot3.z_axis.extend(0.0),
            trans.extend(1.0),
        );
        palette.push((rig_world * arm_delta).to_cols_array());
    }
    palette.push(rig_world.to_cols_array());
    Ok(palette)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_core::dom::ResetSpec;

    #[test]
    fn strongest_four_only_and_unweighted_fallback() {
        let (j, w) = top_four(&mut [(4, 0.05), (3, 0.3), (8, 0.1), (1, 0.3), (6, 0.2)], 9);
        assert_eq!(j, [1, 3, 6, 8]);
        assert!((w.iter().sum::<f32>() - 1.).abs() < 1e-6);
        assert_eq!(top_four(&mut [], 9), ([9, 0, 0, 0], [1., 0., 0., 0.]));
    }

    #[test]
    fn capture_restores_initial_frame() {
        let mut eng = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        eng.scene_set_frame(7).unwrap();
        let range = Range {
            frame_start: Some(1),
            frame_end: Some(4),
            include_skin: Some(false),
        };
        let (header, bytes) = capture(&mut eng, range, 3).unwrap();
        assert_eq!(eng.frame(), 7);
        assert_eq!(header["frame_count"], 4);
        assert_eq!(header["binary_bytes"], bytes.len());
    }

    #[test]
    fn capture_packs_skinned_meshes_and_bone_palettes_matching_watch_hash() {
        let mut eng = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        let arm_data = eng.create(Kind::Armature, "RigData").unwrap();
        let rig_obj = eng.create_object("Hero.Rig", Some(arm_data)).unwrap();
        let b_root = eng
            .create_bone(arm_data, "root", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)
            .unwrap();
        let _b_tip = eng
            .create_bone(
                arm_data,
                "tip",
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 2.0],
                Some(b_root),
            )
            .unwrap();
        let _ = eng.ensure_object_pose(rig_obj).unwrap();

        let cube = eng.find(Kind::Object, "Cube").unwrap();
        let md = eng.create_modifier(cube, "ARMATURE", "Arm").unwrap();
        eng.set_ptr(md, "object", Some(rig_obj)).unwrap();

        let watch_snap = watch::capture(&eng).unwrap();
        let expected_hash = watch_snap.objects["Cube"]["mesh_hash"]
            .as_str()
            .unwrap()
            .to_owned();

        let (header, bytes) = capture(
            &mut eng,
            Range {
                frame_start: Some(1),
                frame_end: Some(4),
                include_skin: Some(true),
            },
            5,
        )
        .unwrap();
        assert!(Layout::from_header(&header).is_some(), "header={header}");
        assert_eq!(header["armatures"].as_array().unwrap().len(), 1);
        assert_eq!(header["armatures"][0]["bone_count"], 2);
        assert_eq!(header["skinned_meshes"].as_array().unwrap().len(), 1);
        assert_eq!(header["skinned_meshes"][0]["object_name"], "Cube");
        assert_eq!(header["skinned_meshes"][0]["mesh_hash"], expected_hash);
        assert_eq!(header["binary_bytes"], bytes.len());

        // Subsequent non-skin chunk preserves armatures + bone_palettes for multi-chunk playback.
        let (header2, bytes2) = capture(
            &mut eng,
            Range {
                frame_start: Some(2),
                frame_end: Some(4),
                include_skin: Some(false),
            },
            5,
        )
        .unwrap();
        assert!(Layout::from_header(&header2).is_some(), "header2={header2}");
        assert_eq!(header2["armatures"], header["armatures"]);
        assert!(header2["skinned_meshes"].as_array().unwrap().is_empty());
        assert_eq!(header2["binary_bytes"], bytes2.len());

        // Armature modifier on Cube was restored unmuted after checkpoint restore.
        let mode = eng.value(md).unwrap().int("modifier.mode");
        assert_eq!(mode & 3, 3);
    }

    #[test]
    fn capture_ignores_orphan_objects_and_reads_evaluated_camera_optics() {
        let mut eng = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        // Add a second object with an active ARMATURE modifier and unlink it so it is an orphan.
        let orphan_mesh = eng
            .create(ba_core::dom::Kind::Mesh, "OrphanMesh")
            .unwrap();
        let orphan = eng
            .create_object("Orphan", Some(orphan_mesh))
            .unwrap();
        eng.create_modifier(orphan, "ARMATURE", "Arm").unwrap();
        let scene = eng.active_scene().unwrap();
        let master = eng.ptr(scene, "master_collection").unwrap().unwrap();
        eng.unlink_object(master, orphan).unwrap();

        // Keyframe the active camera lens from 24mm at frame 1 to 85mm at frame 3.
        let cam_obj = eng.find(ba_core::dom::Kind::Object, "Camera").unwrap();
        let cam_data = eng.ptr(cam_obj, "data").unwrap().unwrap();
        eng.set_f64(cam_data, "lens", 24.0).unwrap();
        eng.keyframe_insert(cam_data, "lens", -1, Some(1.0))
            .unwrap();
        eng.set_f64(cam_data, "lens", 85.0).unwrap();
        eng.keyframe_insert(cam_data, "lens", -1, Some(3.0))
            .unwrap();

        let range = Range {
            frame_start: Some(1),
            frame_end: Some(3),
            include_skin: Some(true),
        };
        let (header, bytes) = capture(&mut eng, range, 1).unwrap();
        // Orphan with ARMATURE did not trip include_skin or appear in animated_objects.
        let names: Vec<&str> = header["animated_objects"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|row| row["name"].as_str())
            .collect();
        assert!(!names.contains(&"Orphan"), "{names:?}");
        let off = header["offsets"]["camera_lenses"].as_u64().unwrap() as usize;
        let lens_at =
            |f: usize| f32::from_le_bytes(bytes[off + f * 8..off + f * 8 + 4].try_into().unwrap());
        assert!((lens_at(0) - 24.0).abs() < 1e-2, "f1 lens={}", lens_at(0));
        assert!((lens_at(2) - 85.0).abs() < 1e-2, "f3 lens={}", lens_at(2));

        // watch::capture and render::views::capture report the evaluated lens at frame 3.
        eng.scene_set_frame(3).unwrap();
        let snap = watch::capture(&eng).unwrap();
        let watch_lens = snap.scene["camera"]["lens_mm"].as_f64().unwrap();
        assert!((watch_lens - 85.0).abs() < 1e-2, "watch lens={watch_lens}");
        let meta = crate::handlers::render::views::capture_camera(&mut eng, 3, "Camera", [64, 48])
            .unwrap();
        let meta_lens = meta["lens_mm"].as_f64().unwrap();
        assert!((meta_lens - 85.0).abs() < 1e-2, "meta lens={meta_lens}");
    }

    #[test]
    fn bmot_96f_chunks_reconstruct_anim_rig_bone_palette_within_1e_4() {
        let mut eng = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        let scene = eng.active_scene().unwrap();
        eng.set_i32(scene, "frame_start", 1).unwrap();
        eng.set_i32(scene, "frame_end", 120).unwrap();

        let arm_data = eng.create(Kind::Armature, "StudioArm").unwrap();
        let rig_obj = eng.create_object("Hero.Rig", Some(arm_data)).unwrap();
        // Non-identity bone geometry with diagonal roll axes + 3-bone chain.
        let b_root = eng
            .create_bone(arm_data, "root", [0.0, 0.0, 0.9], [0.0, 0.05, 1.15], None)
            .unwrap();
        let b_arm = eng
            .create_bone(
                arm_data,
                "l_uparm",
                [0.18, -0.02, 1.38],
                [0.36, 0.03, 1.20],
                Some(b_root),
            )
            .unwrap();
        let _b_fore = eng
            .create_bone(
                arm_data,
                "l_lowarm",
                [0.36, 0.03, 1.20],
                [0.55, -0.12, 1.08],
                Some(b_arm),
            )
            .unwrap();
        let _ = eng.ensure_object_pose(rig_obj).unwrap();

        // Set quaternion rotation mode on all pose channels and author animated F-Curves across 1..=120.
        {
            let mut edits = eng.field_edits();
            let rv = eng.value(rig_obj).unwrap();
            let pose = rv.follow("pose").unwrap();
            for ch in pose.list("chanbase") {
                if let Some(rm) = ch.field("rotmode") {
                    let _ = edits.int(rm, 0);
                }
            }
            eng.apply_fields(edits).unwrap();
        }
        eng.animation_data_create(rig_obj).unwrap();
        let act = eng.create(Kind::Action, "fight-stance").unwrap();
        eng.bind_action(rig_obj, Some((act, 0))).unwrap();

        let q_a = glam::Quat::from_euler(glam::EulerRot::XYZ, 0.25, -0.15, 0.35).normalize();
        let q_b = glam::Quat::from_euler(glam::EulerRot::XYZ, -0.45, 0.30, -0.20).normalize();
        let q_c = glam::Quat::from_euler(glam::EulerRot::XYZ, 0.10, 0.55, -0.40).normalize();
        eng.keyframes_insert(
            rig_obj,
            "pose.bones[\"root\"].location",
            &[
                (1.0, vec![0.0, 0.0, 0.0]),
                (60.0, vec![0.12, -0.08, 0.04]),
                (120.0, vec![-0.05, 0.15, -0.02]),
            ],
        )
        .unwrap();
        eng.keyframes_insert(
            rig_obj,
            "pose.bones[\"root\"].rotation_quaternion",
            &[
                (1.0, vec![1.0, 0.0, 0.0, 0.0]),
                (60.0, vec![q_a.w, q_a.x, q_a.y, q_a.z]),
                (120.0, vec![q_b.w, q_b.x, q_b.y, q_b.z]),
            ],
        )
        .unwrap();
        eng.keyframes_insert(
            rig_obj,
            "pose.bones[\"l_uparm\"].rotation_quaternion",
            &[
                (1.0, vec![q_b.w, q_b.x, q_b.y, q_b.z]),
                (60.0, vec![q_c.w, q_c.x, q_c.y, q_c.z]),
                (120.0, vec![q_a.w, q_a.x, q_a.y, q_a.z]),
            ],
        )
        .unwrap();
        eng.keyframes_insert(
            rig_obj,
            "pose.bones[\"l_lowarm\"].rotation_quaternion",
            &[
                (1.0, vec![1.0, 0.0, 0.0, 0.0]),
                (60.0, vec![q_b.w, q_b.x, q_b.y, q_b.z]),
                (120.0, vec![q_c.w, q_c.x, q_c.y, q_c.z]),
            ],
        )
        .unwrap();

        let (chunks, blobs) =
            capture_bmot_chunks(&eng, Some("fight-stance"), DEFAULT_BMOT_CHUNK_FRAMES).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].first_frame, 1);
        assert_eq!(chunks[0].frame_count, 96);
        assert_eq!(chunks[1].first_frame, 97);
        assert_eq!(chunks[1].frame_count, 24);
        assert_eq!(blobs.len(), 2);

        let decoded0 = ba_anim::bmot::BmotClip::decode(&blobs[0].1).unwrap();
        let decoded1 = ba_anim::bmot::BmotClip::decode(&blobs[1].1).unwrap();

        // Compare against playback::capture's AnimRig bone palettes across all 120 frames!
        let (pb_hdr, pb_bytes) = capture(
            &mut eng,
            Range {
                frame_start: Some(1),
                frame_end: Some(120),
                include_skin: Some(false),
            },
            1,
        )
        .unwrap();
        let layout = Layout::from_header(&pb_hdr).unwrap();
        let bone_count = 3usize;
        for f_idx in 0..120usize {
            let (clip, local_f) = if f_idx < 96 {
                (&decoded0, f_idx)
            } else {
                (&decoded1, f_idx - 96)
            };
            let recon = reconstruct_bone_palette_from_bmot(clip, local_f, Mat4::IDENTITY).unwrap();
            assert_eq!(recon.len(), bone_count + 1);
            assert_eq!(recon[bone_count], Mat4::IDENTITY.to_cols_array());
            for (bi, recon_mat) in recon.iter().enumerate().take(bone_count) {
                let off = layout.bone_palettes + (f_idx * bone_count + bi) * 64;
                for (k, &got) in recon_mat.iter().enumerate() {
                    let expected = f32::from_le_bytes(
                        pb_bytes[off + k * 4..off + k * 4 + 4].try_into().unwrap(),
                    );
                    assert!(
                        (expected - got).abs() < 1e-4,
                        "frame {} bone {} elem {}: expected {}, got {} (diff={})",
                        f_idx + 1,
                        bi,
                        k,
                        expected,
                        got,
                        (expected - got).abs()
                    );
                }
            }
        }
    }

    #[test]
    fn capture_populates_armatures_and_skinned_meshes_on_rigged_scene() {
        let mut eng = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        let arm_data = eng.create(Kind::Armature, "Rig").unwrap();
        let rig_obj = eng.create_object("Rig", Some(arm_data)).unwrap();
        let _bone = eng
            .create_bone(arm_data, "Lift", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)
            .unwrap();
        let pose = eng.ensure_object_pose(rig_obj).unwrap().unwrap();
        let pb = eng.collection_items(pose, "bones").unwrap()[0];
        // Bone points from (0,0,0) to (0,0,1), so pose-bone local +Y maps to armature +Z.
        eng.set_vec(pb, "location", &[0.0, 0.0, 0.0]).unwrap();
        eng.keyframe_insert(pb, "location", -1, Some(1.0)).unwrap();
        eng.set_vec(pb, "location", &[0.0, 2.0, 0.0]).unwrap();
        eng.keyframe_insert(pb, "location", -1, Some(3.0)).unwrap();

        let cube = eng.find(Kind::Object, "Cube").unwrap();
        eng.vertex_group_new(cube, "Lift").unwrap();
        let all_verts: Vec<i32> = (0..8).collect();
        let all_weights = vec![1.0f32; 8];
        eng.vertex_group_assign(cube, "Lift", &all_verts, &all_weights, 0)
            .unwrap();
        let arm_mod = eng.create_modifier(cube, "ARMATURE", "Armature").unwrap();
        eng.set_ptr(arm_mod, "object", Some(rig_obj)).unwrap();
        eng.scene_set_frame(1).unwrap();

        let range = Range {
            frame_start: Some(1),
            frame_end: Some(3),
            include_skin: Some(true),
        };
        let (header, bytes) = capture(&mut eng, range, 5).unwrap();
        assert_eq!(header["include_skin"], true);
        let armatures = header["armatures"].as_array().unwrap();
        assert_eq!(armatures.len(), 1);
        assert_eq!(armatures[0]["name"], "Rig");
        assert_eq!(armatures[0]["bone_names"], json!(["Lift"]));
        assert_eq!(armatures[0]["bone_count"], 1);

        let skinned = header["skinned_meshes"].as_array().unwrap();
        assert_eq!(skinned.len(), 1);
        assert_eq!(skinned[0]["object_name"], "Cube");
        assert_eq!(skinned[0]["armature_index"], 0);
        assert_eq!(skinned[0]["vertex_count"], 8);

        let snap = watch::capture(&eng).unwrap();
        assert_eq!(skinned[0]["mesh_hash"], snap.objects["Cube"]["mesh_hash"]);

        let pal_off = header["offsets"]["bone_palettes"].as_u64().unwrap() as usize;
        let read_mat = |f: usize| -> Mat4 {
            let mut cols = [0.0f32; 16];
            for (k, slot) in cols.iter_mut().enumerate() {
                let at = pal_off + f * 64 + k * 4;
                *slot = f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            }
            Mat4::from_cols_array(&cols)
        };
        let m1 = read_mat(0);
        let m3 = read_mat(2);
        assert!(m1.w_axis.z.abs() < 1e-4, "frame 1 bone tz={}", m1.w_axis.z);
        assert!(
            (m3.w_axis.z - 2.0).abs() < 1e-3,
            "frame 3 bone tz={}",
            m3.w_axis.z
        );
        assert_eq!(eng.get_json(arm_mod, "show_viewport").unwrap(), json!(true));
        assert_eq!(eng.get_json(arm_mod, "show_render").unwrap(), json!(true));
    }
}