//! Persistent priority-chunked `BKU2` multiplexed session server over `BSG1` + `.bmot` v1.
//!
//! Runs zero-JSON binary framing on `<session>.sock`:
//! - 4-lane `PriorityScheduler` (`Control=100 > Interactive=80 > Output=40 > Bulk=10`) with
//!   `<= 64 KiB` `Bulk` chunking so `Control` and `Interactive` preempt `Bulk` in `< 100 us`.
//! - Strict `session_authorized_refs: HashSet<H>` gating every `GetBlobs` item (`Missing` on
//!   unauthorized/unknown hashes) and zero-copy Unix `SCM_RIGHTS` `RegionFd` delivery for
//!   slabs exceeding `inline_limit`.
//! - Native main-thread `Actor` fast paths for `DragHandle` (`ba_anim::fullbody_ik`, `< 2 ms`,
//!   zero QuickJS, zero mesh vertex skinning) and `ClipSelect` (`< 5 ms`, session-cached 96-frame
//!   `.bmot` v1 chunks without invalidating `MeshRest` or `SkinWeights`).

use ba_anim::fullbody_ik::{
    DragMode, DragTarget, FullBodyIkRequest, HumanoidRole, JointInput, PinConstraint, PinMode,
    solve_fullbody_ik,
};
use ba_anim::key_author::KeyAuthor;
use ba_blend::scene::ObjectType;
use ba_commands::handlers;
use ba_commands::{CommandContext, HandlerRegistry, NativeEngine, SessionState};
use ba_core::dom::{Handle, Kind};
use ba_core::perf_ring::{FLAG_CACHE_HIT, SpanGuard, kinds};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use ba_ui_rpc::binary::{
    self, AnimKey, AnimTrack, BinVal, Camera as BinCamera, Delta, Entity as BinEntity,
    Object as BinObject, OverlayBone, OverlayHandle, Response as BinResponse,
};
use ba_ui_rpc::bku2::{
    AnimTimelineBody, BlobKind, BlobRef, BsgMeshRef, BsgSkinRef, ClipChunkRef, H,
    LiveBonePoseData, LiveBonePoseMeta, PRIO_BULK, PRIO_INTERACTIVE, PRIO_OUTPUT,
    SceneStateBody,
};
use glam::{Mat3, Mat4, Quat, Vec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io;
use std::sync::mpsc::Sender;
use std::sync::{Arc, RwLock};

// ============================================================================
// Content-Addressed Blob Store (`shared.bku2_blobs`)
// ============================================================================

pub(crate) struct CasBlob {
    pub bytes: Arc<Vec<u8>>,
}

impl CasBlob {
    pub fn new(bytes: Arc<Vec<u8>>) -> Self {
        Self { bytes }
    }
}

#[derive(Default)]
pub(crate) struct BlobCas {
    blobs: RwLock<HashMap<H, Arc<CasBlob>>>,
}

impl BlobCas {
    pub fn insert(&self, hash: H, bytes: Arc<Vec<u8>>) {
        {
            let r = self.blobs.read().unwrap_or_else(|e| e.into_inner());
            if r.contains_key(&hash) {
                return;
            }
        }
        let mut w = self.blobs.write().unwrap_or_else(|e| e.into_inner());
        w.entry(hash)
            .or_insert_with(|| Arc::new(CasBlob::new(bytes)));
    }

    pub fn get(&self, hash: &H) -> Option<Arc<CasBlob>> {
        let r = self.blobs.read().unwrap_or_else(|e| e.into_inner());
        r.get(hash).cloned()
    }
}

// ============================================================================
// Actor-Owned Fast-Path Session Cache (`ActorBku2Cache`)
// ============================================================================

#[derive(Clone)]
struct CachedIkBone {
    name: String,
    skel_parent: Option<usize>,
    ik_parent: Option<usize>,
    deform_idx: Option<usize>,
    role: Option<HumanoidRole>,
    rest_head_arm: Vec3,
    rest_rot_arm: Mat3,
    rest_local_pos: [f32; 3],
    local_pos: [f32; 3],
    local_rot: [f32; 4],
    world_pos: [f32; 3],
    world_rot: [f32; 4],
    stationary: bool,
}

struct LiveIkSession {
    rig_name: String,
    actor_name: String,
    rig_handle: Handle,
    doc_gen: u64,
    frame: i32,
    rig_world: Mat4,
    rig_rot: Mat3,
    rig_rot_inv: Mat3,
    rig_world_inv: Mat4,
    deform_count: usize,
    floor_z: f32,
    bones: Vec<CachedIkBone>,
    by_name: HashMap<String, usize>,
}

type CachedBmotEntry = (ClipChunkRef, Arc<Vec<u8>>);

#[derive(Default)]
pub(crate) struct ActorBku2Cache {
    pub mesh_rest_evals: u64,
    pub bmot_cache_hits: u64,
    pub bmot_cache_misses: u64,
    active_clip_override: Option<String>,
    skinned_meshes: BTreeMap<
        String,
        (
            [u8; 32],
            handlers::playback::BsgSplitMesh,
            handlers::playback::BsgSplitSkin,
        ),
    >,
    rigid_doc_gen: u64,
    rigid_meshes: BTreeMap<(String, [u8; 16], usize, usize), handlers::playback::BsgSplitMesh>,
    bmot_chunks: BTreeMap<(String, [u8; 32]), Vec<CachedBmotEntry>>,
    live_ik: Option<LiveIkSession>,
}

pub(crate) struct Bku2SceneSample {
    pub rev: u64,
    pub body: SceneStateBody,
    pub refs: Vec<BlobRef>,
    pub candidate_inlines: Vec<(H, BlobKind, Arc<Vec<u8>>)>,
}

pub(crate) struct Bku2TimelineSample {
    pub rev: u64,
    pub body: AnimTimelineBody,
    pub refs: Vec<BlobRef>,
    pub candidate_inlines: Vec<(H, BlobKind, Arc<Vec<u8>>)>,
    pub cache_hit: bool,
}

pub(crate) struct PreviewRgbaSample {
        #[allow(dead_code)]
    pub rev: u64,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

pub(crate) struct Bku2DragSample {
        #[allow(dead_code)]
    pub rev: u64,
    pub meta: LiveBonePoseMeta,
    pub data: LiveBonePoseData,
    pub committed_timeline: Option<Bku2TimelineSample>,
}

pub(crate) enum Bku2ActorReq {
    SampleScene {
        trace_id: u64,
        req_id: u64,
        reply: Sender<Result<Bku2SceneSample, String>>,
    },
    SampleTimeline {
        trace_id: u64,
        req_id: u64,
        reply: Sender<Result<Bku2TimelineSample, String>>,
    },
    SetFrame {
        frame: i32,
        reply: Sender<Result<u64, CommandError>>,
    },
    DragHandle {
        handle_id: String,
        phase: u8,
        mode: u8,
        pos: [f32; 3],
        rot: [f32; 4],
        trace_id: u64,
        seq: u64,
        reply: Sender<Result<Bku2DragSample, String>>,
    },
    CommitDragEnd {
        trace_id: u64,
        seq: u64,
        reply: Sender<Result<Bku2TimelineSample, String>>,
    },
    ClipSelect {
        actor: String,
        clip: String,
        trace_id: u64,
        seq: u64,
        reply: Sender<Result<Bku2TimelineSample, String>>,
    },
    NativeOverlay {
        selection: Vec<String>,
        reply: Sender<Result<(u64, Vec<u8>), String>>,
    },
    AnimKeysEdit {
        operation: String,
        params: Value,
        trace_id: u64,
        seq: u64,
        reply: Sender<Result<(u64, BinVal, Bku2TimelineSample), CommandError>>,
    },
    SceneLint {
        include_static: bool,
        top: u32,
        rig: bool,
        reply: Sender<Result<(u64, Vec<u8>), CommandError>>,
    },
    CyclesPreview {
        width: u32,
        height: u32,
        max_spp: u16,
        camera: Option<String>,
        trace_id: u64,
        seq: u64,
        reply: Sender<Result<PreviewRgbaSample, String>>,
    },
}

fn ortho_mat3(m: Mat3) -> Mat3 {
    let cx = m.x_axis.try_normalize().unwrap_or(Vec3::X);
    let cy_raw = m.y_axis - cx * m.y_axis.dot(cx);
    let cy = cy_raw.try_normalize().unwrap_or_else(|| {
        let alt = if cx.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
        (alt - cx * alt.dot(cx)).normalize()
    });
    let cz = cx.cross(cy).normalize();
    Mat3::from_cols(cx, cy, cz)
}

fn mat4_rot3(m: Mat4) -> Mat3 {
    ortho_mat3(Mat3::from_cols(
        m.x_axis.truncate(),
        m.y_axis.truncate(),
        m.z_axis.truncate(),
    ))
}

fn to_bku2_chunk_ref(c: &handlers::playback::ClipChunkRef) -> ClipChunkRef {
    ClipChunkRef {
        clip: c.clip.clone(),
        first_frame: c.first_frame,
        frame_count: c.frame_count,
        bmot_hash: c.bmot_hash,
        byte_len: c.byte_len,
    }
}

fn push_mesh_blobs(
    split: &handlers::playback::BsgSplitMesh,
    cas: &BlobCas,
    refs: &mut Vec<BlobRef>,
    inlines: &mut Vec<(H, BlobKind, Arc<Vec<u8>>)>,
    seen: &mut HashSet<H>,
) -> BsgMeshRef {
    let mut reg = |hash: H, kind: BlobKind, data: &Arc<Vec<u8>>| {
        if data.is_empty() {
            return;
        }
        cas.insert(hash, Arc::clone(data));
        if seen.insert(hash) {
            refs.push(BlobRef {
                hash,
                kind,
                len: data.len() as u64,
                prio: PRIO_BULK,
            });
            inlines.push((hash, kind, Arc::clone(data)));
        }
    };
    reg(split.pos_hash, BlobKind::BsgPositions, &split.pos_bytes);
    reg(split.norm_hash, BlobKind::BsgNormals, &split.norm_bytes);
    reg(split.idx_hash, BlobKind::BsgIndices, &split.idx_bytes);
    if let Some(ref uv) = split.uv_bytes {
        reg(split.uv_hash, BlobKind::BsgUv, uv);
    }
    reg(split.edge_hash, BlobKind::BsgEdgeMask, &split.edge_bytes);

    BsgMeshRef {
        mesh_hash: split.mesh_hash,
        vertices: split.vertices,
        triangles: split.triangles,
        pos_hash: split.pos_hash,
        pos_len: split.pos_bytes.len() as u32,
        norm_hash: split.norm_hash,
        norm_len: split.norm_bytes.len() as u32,
        idx_hash: split.idx_hash,
        idx_len: split.idx_bytes.len() as u32,
        uv_hash: split.uv_hash,
        uv_len: split.uv_bytes.as_ref().map_or(0, |b| b.len() as u32),
        edge_hash: split.edge_hash,
        edge_len: split.edge_bytes.len() as u32,
    }
}

fn resolve_target_rig(
    engine: &NativeEngine,
    requested_actor: Option<&str>,
) -> Result<(Handle, String, String, u64), String> {
    let is_armature = |h: Handle| -> Option<(String, u64)> {
        let v = engine.value(h).ok()?;
        let data = v.follow("data")?;
        (data.ty() == "bArmature").then(|| (v.id_name().to_owned(), data.old()))
    };

    if let Some(req) = requested_actor.filter(|s| !s.is_empty()) {
        for cand in [req.to_owned(), format!("{req}.Rig")] {
            if let Ok(h) = engine.find(Kind::Object, &cand)
                && let Some((rig_name, arm_old)) = is_armature(h)
            {
                let actor_name = rig_name
                    .strip_suffix(".Rig")
                    .unwrap_or(&rig_name)
                    .to_owned();
                return Ok((h, rig_name, actor_name, arm_old));
            }
        }
    }

    if let Some(active) = engine.active_object()
        && let Some((rig_name, arm_old)) = is_armature(active)
    {
        let actor_name = rig_name
            .strip_suffix(".Rig")
            .unwrap_or(&rig_name)
            .to_owned();
        return Ok((active, rig_name, actor_name, arm_old));
    }

    let mut fallback = None;
    for h in engine.items(Kind::Object) {
        let Some((rig_name, arm_old)) = is_armature(h) else {
            continue;
        };
        let actor_name = rig_name
            .strip_suffix(".Rig")
            .unwrap_or(&rig_name)
            .to_owned();
        let has_studio = engine.idprop_get(h, "baku_anim_studio_v1").is_ok();
        let is_mhr = engine
            .document()
            .armatures()
            .find(|a| a.old == arm_old)
            .is_some_and(|arm| {
                (arm.bone("l_upleg").is_some() && arm.bone("c_spine0").is_some())
                    || (arm.bone("pelvis").is_some() && arm.bone("l_hip").is_some())
            });
        if has_studio || is_mhr {
            return Ok((h, rig_name, actor_name, arm_old));
        }
        if fallback.is_none() {
            fallback = Some((h, rig_name, actor_name, arm_old));
        }
    }
    fallback.ok_or_else(|| "scene contains no armature object".to_owned())
}

/// Canonical 19 studio overlay handles (`OverlayPage` `0x8c`) for humanoid / custom armatures.
const STUDIO_19_SPECS: [(&[&str], &str, u32, f32); 19] = [
    (
        &["root", "pelvis", "hips", "c_hip", "c_pelvis"],
        "Pelvis",
        0xe8a849,
        8.5,
    ),
    (
        &["c_spine0", "spine", "spine_01"],
        "Lower spine",
        0xe8a849,
        6.0,
    ),
    (
        &["c_spine3", "c_spine2", "chest", "spine2", "spine_03"],
        "Chest",
        0xe8a849,
        7.5,
    ),
    (&["c_neck", "neck", "neck_01"], "Neck", 0xe8a849, 5.5),
    (&["c_head", "head", "head_01"], "Head", 0xe8a849, 8.5),
    (
        &["l_clavicle", "clavicle_l", "l_shoulder", "leftshoulder"],
        "Left clavicle",
        0x46c97f,
        5.5,
    ),
    (
        &["l_uparm", "upperarm_l", "leftarm", "l_upper_arm"],
        "Left shoulder",
        0x46c97f,
        6.5,
    ),
    (
        &["l_lowarm", "lowerarm_l", "leftforearm", "l_forearm"],
        "Left elbow",
        0x46c97f,
        6.5,
    ),
    (
        &["l_wrist", "hand_l", "lefthand", "l_hand"],
        "Left wrist",
        0x46c97f,
        7.0,
    ),
    (
        &["r_clavicle", "clavicle_r", "r_shoulder", "rightshoulder"],
        "Right clavicle",
        0xe5484d,
        5.5,
    ),
    (
        &["r_uparm", "upperarm_r", "rightarm", "r_upper_arm"],
        "Right shoulder",
        0xe5484d,
        6.5,
    ),
    (
        &["r_lowarm", "lowerarm_r", "rightforearm", "r_forearm"],
        "Right elbow",
        0xe5484d,
        6.5,
    ),
    (
        &["r_wrist", "hand_r", "righthand", "r_hand"],
        "Right wrist",
        0xe5484d,
        7.0,
    ),
    (
        &["l_upleg", "thigh_l", "leftupleg", "l_thigh"],
        "Left hip",
        0x46c97f,
        6.5,
    ),
    (
        &["l_lowleg", "calf_l", "leftleg", "l_shin"],
        "Left knee",
        0x46c97f,
        6.5,
    ),
    (
        &["l_foot", "l_ankle", "foot_l", "leftfoot"],
        "Left ankle",
        0x46c97f,
        7.0,
    ),
    (
        &["r_upleg", "thigh_r", "rightupleg", "r_thigh"],
        "Right hip",
        0xe5484d,
        6.5,
    ),
    (
        &["r_lowleg", "calf_r", "rightleg", "r_shin"],
        "Right knee",
        0xe5484d,
        6.5,
    ),
    (
        &["r_foot", "r_ankle", "foot_r", "rightfoot"],
        "Right ankle",
        0xe5484d,
        7.0,
    ),
];

fn build_studio_overlay_bytes(
    ik: &LiveIkSession,
    selected_id: Option<&str>,
    gizmo_mode: u8,
    pinned_ids: &HashSet<String>,
) -> io::Result<Vec<u8>> {
    let mut bones_out = Vec::new();
    for b in &ik.bones {
        if b.stationary
            || b.name.contains("_twist")
            || b.name.ends_with("_null")
            || b.name.ends_with("_proc")
        {
            continue;
        }
        if let Some(p) = b.skel_parent {
            if ik.bones[p].stationary {
                continue;
            }
            let pa = ik.bones[p].world_pos;
            let pb = b.world_pos;
            let dx = pb[0] - pa[0];
            let dy = pb[1] - pa[1];
            let dz = pb[2] - pa[2];
            if (dx * dx + dy * dy + dz * dz) > 1e-8 && bones_out.len() < 512 {
                bones_out.push(OverlayBone {
                    a: pa,
                    b: pb,
                    color: 0xd4cfc4,
                    width: 1.5,
                });
            }
        }
    }

    let mut handles = Vec::with_capacity(19);
    let mut used_indices = HashSet::new();
    for &(cands, label, color, radius) in &STUDIO_19_SPECS {
        let found = cands
            .iter()
            .find_map(|&c| ik.by_name.get(c).copied())
            .filter(|idx| !used_indices.contains(idx));
        if let Some(idx) = found {
            used_indices.insert(idx);
            let jb = &ik.bones[idx];
            let is_sel = selected_id.is_some_and(|s| s == jb.name);
            handles.push(OverlayHandle {
                id: jb.name.clone(),
                label: label.to_owned(),
                pos: jb.world_pos,
                rot: jb.world_rot,
                color,
                radius,
                pinned: pinned_ids.contains(&jb.name),
                selected: is_sel,
                gizmo: if is_sel { gizmo_mode } else { 0 },
            });
        }
    }

    // Fallback for smaller/custom non-humanoid armatures or explicitly selected auxiliary bones:
    if handles.is_empty() {
        for (idx, jb) in ik.bones.iter().enumerate() {
            if jb.stationary || handles.len() >= 19 {
                continue;
            }
            used_indices.insert(idx);
            let is_sel = selected_id.is_some_and(|s| s == jb.name);
            handles.push(OverlayHandle {
                id: jb.name.clone(),
                label: jb.name.clone(),
                pos: jb.world_pos,
                rot: jb.world_rot,
                color: 0xe8a849,
                radius: 7.0,
                pinned: pinned_ids.contains(&jb.name),
                selected: is_sel,
                gizmo: if is_sel { gizmo_mode } else { 0 },
            });
        }
    } else if let Some(sel) = selected_id
        && let Some(&sel_idx) = ik.by_name.get(sel)
        && !used_indices.contains(&sel_idx)
    {
        let jb = &ik.bones[sel_idx];
        handles.push(OverlayHandle {
            id: jb.name.clone(),
            label: jb.name.clone(),
            pos: jb.world_pos,
            rot: jb.world_rot,
            color: 0xe8a849,
            radius: 6.5,
            pinned: pinned_ids.contains(&jb.name),
            selected: true,
            gizmo: gizmo_mode,
        });
    }

    BinResponse::ExtOverlay {
        show_joints: true,
        studio_floor: true,
        bones: bones_out,
        handles,
    }
    .encode_body()
}

fn init_live_ik_session(
    engine: &mut NativeEngine,
    requested_actor: Option<&str>,
) -> Result<LiveIkSession, String> {
    const BONE_NO_DEFORM: i32 = 1 << 12;

    let (rig_handle, rig_name, actor_name, arm_old) = resolve_target_rig(engine, requested_actor)?;
    let _ = engine
        .ensure_object_pose(rig_handle)
        .map_err(|e| e.to_string())?;
    let frame = engine.frame();
    let doc_gen = engine.doc_generation();

    let armature = engine
        .document()
        .armatures()
        .find(|a| a.old == arm_old)
        .ok_or_else(|| format!("missing bArmature for '{rig_name}'"))?;
    let skel =
        ba_anim::retarget::TargetSkeleton::from_armature(&armature).map_err(|e| e.to_string())?;

    let mut deform_count = 0usize;
    let mut deform_indices = Vec::with_capacity(armature.bones.len());
    for b in &armature.bones {
        if b.flag & BONE_NO_DEFORM == 0 {
            deform_indices.push(Some(deform_count));
            deform_count += 1;
        } else {
            deform_indices.push(None);
        }
    }

    let (rig_world, posed_arm_mats) = if let Ok(anim_rig) =
        ba_anim::rig::Rig::read(engine.document(), &rig_name, &[])
        && let Ok(posed) = anim_rig.evaluate(frame as f32)
    {
        (posed.world, posed.bones)
    } else {
        let posed = engine
            .evaluated_bone_matrices(rig_handle)
            .map_err(|e| e.to_string())?;
        (
            posed.world,
            posed.bones.into_iter().map(|b| b.matrix).collect(),
        )
    };

    let rig_rot = mat4_rot3(rig_world);
    let rig_rot_inv = rig_rot.transpose();
    let rig_world_inv = rig_world.inverse();

    let has_body_world_and_root = skel.by_name.contains_key("body_world")
        && (skel.by_name.contains_key("root") || skel.by_name.contains_key("pelvis"));
    let body_world_idx = if has_body_world_and_root {
        skel.by_name.get("body_world").copied()
    } else {
        None
    };

    let n = skel.bones.len();
    let mut world_pos_vec = Vec::with_capacity(n);
    let mut world_rot_vec = Vec::with_capacity(n);
    let mut rest_world_pos = Vec::with_capacity(n);

    for (i, tb) in skel.bones.iter().enumerate() {
        let rest_w = rig_world.transform_point3(tb.arm_head);
        rest_world_pos.push(rest_w);
        if let Some(&p_arm) = posed_arm_mats.get(i) {
            let q_arm = mat4_rot3(p_arm);
            let d_arm = q_arm * tb.rest_rot.transpose();
            let d_world_m = rig_rot * d_arm * rig_rot_inv;
            let q_world = Quat::from_mat3(&d_world_m).normalize();
            let p_world = rig_world.transform_point3(p_arm.w_axis.truncate());
            world_pos_vec.push(p_world);
            world_rot_vec.push(q_world);
        } else {
            world_pos_vec.push(rest_w);
            world_rot_vec.push(Quat::IDENTITY);
        }
    }

    let mut bones = Vec::with_capacity(n);
    let mut by_name = HashMap::with_capacity(n);
    let mut min_foot_z = f32::INFINITY;

    for (i, tb) in skel.bones.iter().enumerate() {
        let stationary = Some(i) == body_world_idx;
        let ik_parent = match tb.parent {
            Some(p) if Some(p) == body_world_idx => None,
            other => other,
        };
        let role = if stationary {
            None
        } else {
            HumanoidRole::from_bone_name(&tb.name)
        };
        if matches!(
            role,
            Some(
                HumanoidRole::LFoot | HumanoidRole::RFoot | HumanoidRole::LToe | HumanoidRole::RToe
            )
        ) {
            min_foot_z = min_foot_z.min(world_pos_vec[i].z);
        }

        let (rest_local_pos, local_pos, local_rot) = match ik_parent {
            Some(p) => {
                let r_off = (rest_world_pos[i] - rest_world_pos[p]).to_array();
                let l_pos =
                    (world_rot_vec[p].inverse() * (world_pos_vec[i] - world_pos_vec[p])).to_array();
                let l_rot = (world_rot_vec[p].inverse() * world_rot_vec[i])
                    .normalize()
                    .to_array();
                (r_off, l_pos, l_rot)
            }
            None => (
                rest_world_pos[i].to_array(),
                world_pos_vec[i].to_array(),
                world_rot_vec[i].to_array(),
            ),
        };

        by_name.insert(tb.name.clone(), i);
        bones.push(CachedIkBone {
            name: tb.name.clone(),
            skel_parent: tb.parent,
            ik_parent,
            deform_idx: deform_indices[i],
            role,
            rest_head_arm: tb.arm_head,
            rest_rot_arm: tb.rest_rot,
            rest_local_pos,
            local_pos,
            local_rot,
            world_pos: world_pos_vec[i].to_array(),
            world_rot: world_rot_vec[i].to_array(),
            stationary,
        });
    }

    let floor_z = if min_foot_z.is_finite() {
        min_foot_z.clamp(-2.0, 0.05)
    } else {
        0.0
    };

    Ok(LiveIkSession {
        rig_name,
        actor_name,
        rig_handle,
        doc_gen,
        frame,
        rig_world,
        rig_rot,
        rig_rot_inv,
        rig_world_inv,
        deform_count,
        floor_z,
        bones,
        by_name,
    })
}

fn resolve_ik_handle_bone(ik: &LiveIkSession, handle_id: &str) -> Result<String, String> {
    if let Some(&idx) = ik.by_name.get(handle_id)
        && !ik.bones[idx].stationary
    {
        return Ok(ik.bones[idx].name.clone());
    }
    if let Some(target_role) = HumanoidRole::from_bone_name(handle_id)
        && let Some(b) = ik
            .bones
            .iter()
            .find(|b| !b.stationary && b.role == Some(target_role))
    {
        return Ok(b.name.clone());
    }
    if let Some(b) = ik
        .bones
        .iter()
        .find(|b| !b.stationary && b.name.eq_ignore_ascii_case(handle_id))
    {
        return Ok(b.name.clone());
    }
    Err(format!(
        "unknown IK handle '{handle_id}' on rig '{}'",
        ik.rig_name
    ))
}

struct RealRigAction {
    name: String,
    length: i32,
    key_frames: Vec<i32>,
}

/// Enumerate real pose/rig `bAction` datablocks actually present in `D.actions` so neither the
/// clip drawer nor the timeline ever advertises phantom hardcoded clips.
fn collect_real_rig_actions(engine: &NativeEngine, scene_efra: i32) -> Vec<RealRigAction> {
    let mut out = Vec::new();
    for act_h in engine.items(Kind::Action) {
        let Ok(val) = engine.value(act_h) else {
            continue;
        };
        let Some(act) = ba_blend::rig::action(val) else {
            continue;
        };
        if act.name.is_empty() {
            continue;
        }
        // Skip actions explicitly slotted exclusively to non-Object datablocks (e.g. ShaderNodeTree / Camera / Light data).
        if !act.slots.is_empty()
            && !act
                .slots
                .iter()
                .any(|s| s.name.is_empty() || s.name.starts_with("OB"))
        {
            continue;
        }
        let mut has_any_curve = false;
        let mut has_pose_or_obj_curve = false;
        let mut key_set = BTreeSet::new();
        for c in act.all_fcurves() {
            has_any_curve = true;
            if c.rna_path.starts_with("pose.bones[")
                || c.rna_path == "location"
                || c.rna_path == "rotation_quaternion"
                || c.rna_path == "rotation_euler"
            {
                has_pose_or_obj_curve = true;
            }
            for k in c.keys() {
                if k.frame.is_finite() {
                    key_set.insert(k.frame.round() as i32);
                }
            }
        }
        if has_any_curve && !has_pose_or_obj_curve {
            continue;
        }
        let max_k = key_set.iter().copied().max().unwrap_or(scene_efra);
        let length = if act.frame_end > act.frame_start {
            ((act.frame_end.round() as i32) - (act.frame_start.round() as i32) + 1).max(1)
        } else {
            max_k.max(1)
        };
        out.push(RealRigAction {
            name: act.name,
            length,
            key_frames: key_set.into_iter().collect(),
        });
    }
    out
}

fn resolve_real_action_for_clip<'a>(
    clip_name: &str,
    actor_name: &str,
    rig_name: &str,
    action_hint: Option<&str>,
    real_actions: &'a [RealRigAction],
) -> Option<&'a RealRigAction> {
    let candidates = [
        action_hint.unwrap_or(""),
        clip_name,
        &format!("BMOT_{actor_name}_{clip_name}"),
        &format!("{actor_name}.{clip_name}"),
        &format!("{actor_name}_{clip_name}"),
        &format!("{rig_name}_{clip_name}"),
    ];
    for cand in candidates {
        if cand.is_empty() {
            continue;
        }
        if let Some(found) = real_actions.iter().find(|a| a.name == cand) {
            return Some(found);
        }
    }
    None
}

fn collect_real_rig_actors(engine: &NativeEngine) -> Vec<(String, String)> {
    let mut actors = Vec::new();
    for h in engine.items(Kind::Object) {
        let Ok(v) = engine.value(h) else { continue };
        let Some(data) = v.follow("data") else {
            continue;
        };
        if data.ty() != "bArmature" {
            continue;
        }
        let rig_name = v.id_name().to_owned();
        let actor_name = rig_name
            .strip_suffix(".Rig")
            .or_else(|| rig_name.strip_suffix("_rig"))
            .unwrap_or(rig_name.as_str())
            .to_owned();
        if !actors.iter().any(|(a, _)| a == &actor_name) {
            actors.push((actor_name, rig_name));
        }
    }
    actors
}

fn build_timeline_tracks(engine: &NativeEngine) -> (String, Vec<AnimTrack>) {
    let fps = engine
        .active_scene()
        .ok()
        .and_then(|s| engine.value(s).ok())
        .map(|sv| {
            let num = (sv.int("r.frs_sec") as f32).max(1.0);
            let base = sv.float("r.frs_sec_base");
            num / if base.is_finite() && base > 0.0 {
                base
            } else {
                1.0
            }
        })
        .unwrap_or(24.0);
    let scene_efra = engine
        .active_scene()
        .ok()
        .and_then(|s| engine.value(s).ok())
        .map_or(120, |sv| (sv.int("r.efra") as i32).max(1));

    let real_actions = collect_real_rig_actions(engine, scene_efra);
    let rig_actors = collect_real_rig_actors(engine);
    let primary_actor = rig_actors
        .first()
        .map(|(a, _)| a.clone())
        .unwrap_or_else(|| "Human".to_owned());
    let primary_rig = rig_actors
        .first()
        .map(|(_, r)| r.clone())
        .unwrap_or_else(|| format!("{primary_actor}.Rig"));

    let mut active_clip = String::new();
    let mut tracks_out = Vec::new();
    let mut claimed_actions = HashSet::<String>::new();

    if let Ok(scene_h) = engine.active_scene()
        && let Ok(val) = engine.idprop_get(scene_h, "baku_anim_studio")
        && let Some(text) = val.as_str()
        && let Ok(parsed) = serde_json::from_str::<Value>(text)
        && let Ok(BinResponse::AnimKeysList {
            active_clip: ac,
            tracks,
        }) = binary::from_header(&parsed)
    {
        if resolve_real_action_for_clip(&ac, &primary_actor, &primary_rig, None, &real_actions)
            .is_some()
        {
            active_clip = ac;
        }
        for mut tr in tracks {
            let valid_actor = rig_actors.is_empty()
                || rig_actors
                    .iter()
                    .any(|(a, r)| a == &tr.actor || r == &tr.actor);
            if !valid_actor {
                continue;
            }
            let Some(real_act) = resolve_real_action_for_clip(
                &tr.clip,
                &tr.actor,
                &primary_rig,
                None,
                &real_actions,
            ) else {
                continue;
            };
            claimed_actions.insert(real_act.name.clone());
            if tr.length <= 0 {
                tr.length = real_act.length;
            }
            tracks_out.push(tr);
        }
    }

    for act in &real_actions {
        if claimed_actions.contains(&act.name) {
            continue;
        }
        let keys: Vec<AnimKey> = act
            .key_frames
            .iter()
            .map(|&f| AnimKey {
                frame: f,
                author: KeyAuthor::Animator.as_u8(),
                ease_in: 0,
                ease_out: 0,
            })
            .collect();
        tracks_out.push(AnimTrack {
            actor: primary_actor.clone(),
            clip: act.name.clone(),
            length: act.length,
            fps,
            looping: true,
            keys,
            sparkline: Vec::new(),
        });
    }

    if active_clip.is_empty() {
        if let Ok((rig_h, _, _, _)) = resolve_target_rig(engine, None)
            && let Ok(Some((act_h, _))) = engine.bound_action(rig_h)
            && let Ok(av) = engine.value(act_h)
        {
            let bname = av.id_name();
            if !bname.is_empty() {
                active_clip = bname.to_owned();
            }
        }
        if active_clip.is_empty()
            && let Some(first) = tracks_out.first()
        {
            active_clip = first.clip.clone();
        }
    }

    (active_clip, tracks_out)
}

impl ActorBku2Cache {
    #[allow(clippy::type_complexity)]
    fn get_or_build_bmot_chunks(
        &mut self,
        engine: &NativeEngine,
        cas: &BlobCas,
        action_or_clip: Option<&str>,
        trace_id: u64,
        req_id: u64,
    ) -> Result<
        (
            String,
            Vec<ClipChunkRef>,
            Vec<(H, BlobKind, Arc<Vec<u8>>)>,
            bool,
        ),
        String,
    > {
        let mut span = SpanGuard::start(kinds::DAEMON_BMOT_CHUNK, trace_id, req_id);
        let Some((clip_name, action_name, digest)) =
            handlers::playback::clip_cache_signature(engine, action_or_clip)
        else {
            return Ok((String::new(), Vec::new(), Vec::new(), true));
        };
        span.set_label(&clip_name);

        let key = (action_name, digest);
        if let Some(cached) = self.bmot_chunks.get(&key) {
            self.bmot_cache_hits += 1;
            span.add_flags(FLAG_CACHE_HIT);
            let mut refs = Vec::with_capacity(cached.len());
            let mut blobs = Vec::with_capacity(cached.len());
            let mut total_bytes = 0u32;
            for (c, b) in cached {
                let mut cref = c.clone();
                cref.clip = clip_name.clone();
                total_bytes = total_bytes.saturating_add(cref.byte_len);
                cas.insert(cref.bmot_hash, Arc::clone(b));
                refs.push(cref.clone());
                blobs.push((cref.bmot_hash, BlobKind::BmotChunk96, Arc::clone(b)));
            }
            span.set_bytes(total_bytes);
            span.set_args(refs.len() as u32, self.mesh_rest_evals as u32);
            return Ok((clip_name, refs, blobs, true));
        }

        self.bmot_cache_misses += 1;
        let (raw_refs, raw_blobs) = handlers::playback::capture_bmot_chunks(
            engine,
            action_or_clip,
            handlers::playback::DEFAULT_BMOT_CHUNK_FRAMES,
        )?;
        let mut stored = Vec::with_capacity(raw_refs.len());
        let mut out_refs = Vec::with_capacity(raw_refs.len());
        let mut out_blobs = Vec::with_capacity(raw_refs.len());
        let mut total_bytes = 0u32;
        for (r, (h, b)) in raw_refs.iter().zip(raw_blobs) {
            let cref = to_bku2_chunk_ref(r);
            total_bytes = total_bytes.saturating_add(cref.byte_len);
            cas.insert(h, Arc::clone(&b));
            stored.push((cref.clone(), Arc::clone(&b)));
            out_refs.push(cref);
            out_blobs.push((h, BlobKind::BmotChunk96, b));
        }
        if self.bmot_chunks.len() >= 128
            && let Some(first_key) = self.bmot_chunks.keys().next().cloned()
        {
            self.bmot_chunks.remove(&first_key);
        }
        self.bmot_chunks.insert(key, stored);
        span.set_bytes(total_bytes);
        span.set_args(out_refs.len() as u32, self.mesh_rest_evals as u32);
        Ok((clip_name, out_refs, out_blobs, false))
    }

    pub(crate) fn sample_timeline(
        &mut self,
        engine: &NativeEngine,
        cas: &BlobCas,
        rev: u64,
        explicit_clip: Option<&str>,
        trace_id: u64,
        req_id: u64,
    ) -> Result<Bku2TimelineSample, String> {
        let (mut active_clip, tracks) = build_timeline_tracks(engine);
        if let Some(ref ov) = self.active_clip_override {
            active_clip = ov.clone();
        }
        let target_clip = explicit_clip
            .filter(|s| !s.is_empty())
            .or_else(|| (!active_clip.is_empty()).then_some(active_clip.as_str()));
        let (resolved_clip, clip_chunks, candidate_inlines, cache_hit) =
            self.get_or_build_bmot_chunks(engine, cas, target_clip, trace_id, req_id)?;
        if active_clip.is_empty() {
            active_clip = resolved_clip;
        } else if let Some(exp) = explicit_clip.filter(|s| !s.is_empty()) {
            active_clip = exp.to_owned();
        }
        let mut seen_refs: HashSet<H> = clip_chunks.iter().map(|c| c.bmot_hash).collect();
        let mut refs: Vec<BlobRef> = clip_chunks
            .iter()
            .map(|c| BlobRef {
                hash: c.bmot_hash,
                kind: BlobKind::BmotChunk96,
                len: u64::from(c.byte_len),
                prio: PRIO_INTERACTIVE,
            })
            .collect();
        // Pre-warm and authorize `.bmot` chunks for all other real tracks in the `.blend`
        // so ClipSelect hits the warm session cache in < 1 ms while keeping clip_chunks scoped to active_clip.
        for tr in tracks.iter().take(16) {
            if tr.clip == active_clip || tr.clip.is_empty() {
                continue;
            }
            if let Ok((_, extra_chunks, _, _)) =
                self.get_or_build_bmot_chunks(engine, cas, Some(tr.clip.as_str()), trace_id, req_id)
            {
                for ch in extra_chunks {
                    if seen_refs.insert(ch.bmot_hash) {
                        refs.push(BlobRef {
                            hash: ch.bmot_hash,
                            kind: BlobKind::BmotChunk96,
                            len: u64::from(ch.byte_len),
                            prio: PRIO_OUTPUT,
                        });
                    }
                }
            }
        }
        Ok(Bku2TimelineSample {
            rev,
            body: AnimTimelineBody {
                active_clip,
                tracks,
                clip_chunks,
            },
            refs,
            candidate_inlines,
            cache_hit,
        })
    }

    pub(crate) fn sample_scene(
        &mut self,
        engine: &mut NativeEngine,
        cas: &BlobCas,
        rev: u64,
        trace_id: u64,
        req_id: u64,
    ) -> Result<Bku2SceneSample, String> {
        let mut span = SpanGuard::start(kinds::DAEMON_BSG1_PUBLISH, trace_id, req_id);

        // 1. Refresh `MeshRest` + `SkinWeights` ONLY if structural signature of an ARMATURE-skinned mesh changed!
        let skin_sigs = handlers::playback::skinned_object_signatures(engine);
        self.skinned_meshes
            .retain(|name, _| skin_sigs.contains_key(name));
        let need_rest_eval = skin_sigs.iter().any(|(name, sig)| {
            self.skinned_meshes
                .get(name)
                .is_none_or(|(old_sig, _, _)| old_sig != sig)
        });
        if need_rest_eval {
            let captured = handlers::playback::capture_rest_skins(engine)?;
            self.mesh_rest_evals += 1;
            for (name, sig) in &skin_sigs {
                if let Some((m, s)) = captured.get(name) {
                    self.skinned_meshes
                        .insert(name.clone(), (*sig, m.clone(), s.clone()));
                }
            }
        }

        let doc_gen = engine.doc_generation();
        if self.rigid_doc_gen != doc_gen {
            self.rigid_meshes.clear();
            self.rigid_doc_gen = doc_gen;
        }

        // Only flush deferred BSG1 evaluation if the scene contains non-skinned meshes.
        if engine.has_deferred_eval() {
            let need_bsg_meshes = engine.document().ids("OB").any(|ob| {
                matches!(
                    ObjectType::from_raw(ob.int("type") as i16),
                    ObjectType::Mesh
                ) && !self.skinned_meshes.contains_key(ob.id_name())
            });
            if need_bsg_meshes {
                let _ = engine.flush_deferred_eval();
            }
        }
        let graph = engine.snapshot();
        let file = engine.document();
        let scene_h = engine.active_scene().map_err(|e| e.to_string())?;
        let scene = engine.value(scene_h).map_err(|e| e.to_string())?;

        let frame = scene.int("r.cfra") as i32;
        let frame_start = scene.int("r.sfra") as i32;
        let frame_end = scene.int("r.efra") as i32;
        let fps_num = (scene.int("r.frs_sec") as f32).max(1.0);
        let fps_base = {
            let b = scene.float("r.frs_sec_base");
            if b.is_finite() && b > 0.0 { b } else { 1.0 }
        };
        let fps = fps_num / fps_base;
        let active_camera_name = scene
            .follow("camera")
            .map(|c| c.id_name().to_owned())
            .filter(|s| !s.is_empty());

        let mut entity_transforms = BTreeMap::<String, Mat4>::new();
        for entity in ba_core::scene::entities(&graph) {
            if let Some(raw) = graph.bytes(entity.name)
                && let Some(name) = handlers::watch::decode_entity_name(raw)
            {
                entity_transforms.insert(name, handlers::watch::affine_to_mat4(&entity.transform));
            }
        }

        let mut membership =
            handlers::watch::collection_memberships(file, scene.ptr("master_collection"));
        let mut entries = Vec::new();
        for ob in file.ids("OB") {
            let name = ob.id_name().to_owned();
            if !membership.contains_key(&name) {
                continue;
            }
            let kind = ObjectType::from_raw(ob.int("type") as i16)
                .as_str()
                .to_owned();
            entries.push((ob.old(), kind, name));
        }

        let mut strings: Vec<String> = Vec::new();
        let mut str_ids: HashMap<String, u32> = HashMap::new();
        let mut intern = |s: &str| -> u32 {
            if let Some(&id) = str_ids.get(s) {
                id
            } else {
                let id = strings.len() as u32;
                strings.push(s.to_owned());
                str_ids.insert(s.to_owned(), id);
                id
            }
        };

        let mut bin_entities = Vec::with_capacity(entries.len());
        for &(addr, ref kind_str, ref name) in &entries {
            let parent_sid = file
                .get(addr)
                .and_then(|ob| ob.follow("parent"))
                .map_or(u32::MAX, |p| intern(p.id_name()));
            let cols: Vec<u32> = membership
                .remove(name)
                .unwrap_or_default()
                .iter()
                .map(|c| intern(c))
                .collect();
            let kind_code = [
                "MESH", "CAMERA", "LIGHT", "ARMATURE", "CURVE", "CURVES", "EMPTY", "FONT", "VOLUME",
            ]
            .iter()
            .position(|k| *k == kind_str)
            .unwrap_or(9) as u8;
            let name_sid = intern(name);
            bin_entities.push(BinEntity {
                name: name_sid,
                kind: kind_code,
                parent: parent_sid,
                collections: cols,
            });
        }

        let eval_cameras = handlers::watch::evaluated_cameras(&graph);
        let mut active_cam = None;
        let mut cameras = Vec::new();
        for &(addr, ref kind_str, ref name) in &entries {
            if kind_str != "CAMERA" {
                continue;
            }
            let Some(ob) = file.get(addr) else { continue };
            let Some(data) = ob.follow("data") else {
                continue;
            };
            let world = entity_transforms
                .get(name)
                .copied()
                .or_else(|| {
                    file.object_world(addr)
                        .map(|m| Mat4::from_cols_array_2d(&m))
                })
                .unwrap_or(Mat4::IDENTITY);
            let eval = eval_cameras.get(name.as_str());
            let lens = eval
                .map_or_else(|| data.float("lens"), |c| c.lens_mm)
                .max(1.0);
            let sensor_w = eval
                .map_or_else(|| data.float("sensor_x"), |c| c.sensor_x_mm)
                .max(1.0);
            let ortho_scale = eval
                .map_or_else(|| data.float("ortho_scale"), |c| c.ortho_scale)
                .max(1e-6);
            let is_ortho = eval.map_or_else(|| data.int("type") == 1, |c| c.projection == 2);
            let clip_start = eval
                .map_or_else(|| data.float("clipsta"), |c| c.near)
                .max(1e-6);
            let clip_end = eval
                .map_or_else(|| data.float("clipend"), |c| c.far)
                .max(clip_start + 1.0);
            let is_active = active_camera_name.as_deref() == Some(name.as_str());
            let cam = BinCamera {
                name: intern(name),
                matrix_world: world.to_cols_array(),
                lens_mm: lens,
                sensor_width_mm: sensor_w,
                ortho_scale,
                clip_start,
                clip_end,
                flags: u8::from(is_ortho) | (u8::from(is_active) << 1),
            };
            if is_active {
                active_cam = Some(cam.clone());
            }
            cameras.push(cam);
        }

        let has_unskinned_mesh = entries
            .iter()
            .any(|(_, k, n)| k == "MESH" && !self.skinned_meshes.contains_key(n));
        let evaluated = if has_unskinned_mesh {
            ba_core::dom::eval::evaluated_meshes(&graph).map_err(|e| e.to_string())?
        } else {
            Vec::new()
        };
        let eval_by_name: BTreeMap<&str, &ba_core::dom::eval::EvaluatedMesh> =
            evaluated.iter().map(|m| (m.name.as_str(), m)).collect();

        let mut bin_objects = Vec::new();
        let mut mesh_records = Vec::new();
        let mut skin_records = Vec::new();
        let mut emitted_meshes = HashSet::<H>::new();
        let mut refs = Vec::<BlobRef>::new();
        let mut candidate_inlines = Vec::<(H, BlobKind, Arc<Vec<u8>>)>::new();
        let mut seen_blob_hashes = HashSet::<H>::new();

        for &(addr, ref kind_str, ref name) in &entries {
            if kind_str != "MESH" {
                continue;
            }
            let Some(ob) = file.get(addr) else { continue };
            let vis_flag = if ob.field("visibility_flag").is_some() {
                ob.int("visibility_flag")
            } else {
                ob.int("restrictflag")
            };
            if vis_flag & (1 | 4) != 0 || matches!(ob.int("dt"), 1 | 2) {
                continue;
            }

            let rgba = [0, 1, 2, 3].map(|i| {
                ob.field("col")
                    .and_then(|f| f.at(i))
                    .map(|f| f.float(""))
                    .unwrap_or(1.0)
            });

            if let Some((_, split_mesh, split_skin)) = self.skinned_meshes.get(name) {
                let world = entity_transforms
                    .get(name)
                    .copied()
                    .unwrap_or_else(|| Mat4::from_cols_array(&split_skin.bind));
                if emitted_meshes.insert(split_mesh.mesh_hash) {
                    let mref = push_mesh_blobs(
                        split_mesh,
                        cas,
                        &mut refs,
                        &mut candidate_inlines,
                        &mut seen_blob_hashes,
                    );
                    mesh_records.push(mref);
                }
                cas.insert(split_skin.skin_hash, Arc::clone(&split_skin.skin_bytes));
                if seen_blob_hashes.insert(split_skin.skin_hash) {
                    refs.push(BlobRef {
                        hash: split_skin.skin_hash,
                        kind: BlobKind::BsgSkin,
                        len: split_skin.skin_bytes.len() as u64,
                        prio: PRIO_BULK,
                    });
                    candidate_inlines.push((
                        split_skin.skin_hash,
                        BlobKind::BsgSkin,
                        Arc::clone(&split_skin.skin_bytes),
                    ));
                }
                skin_records.push(BsgSkinRef {
                    object_name: split_skin.object_name.clone(),
                    rig_name: split_skin.rig_name.clone(),
                    mesh_hash: split_skin.mesh_hash,
                    bone_names: split_skin.bone_names.clone(),
                    vertices: split_skin.vertices,
                    bind: split_skin.bind,
                    mesh_to_rig: split_skin.mesh_to_rig,
                    preserve_volume: split_skin.preserve_volume,
                    skin_hash: split_skin.skin_hash,
                    skin_len: split_skin.skin_bytes.len() as u32,
                });
                bin_objects.push(BinObject {
                    name: intern(name),
                    matrix: Some(world.to_cols_array()),
                    hash: Some(split_mesh.mesh_hash),
                    color: Some(rgba),
                    visible: true,
                    polygons: Some(split_mesh.triangles),
                });
                continue;
            }

            let Some(&eval_mesh) = eval_by_name.get(name.as_str()) else {
                continue;
            };
            if eval_mesh.visibility == 0
                || eval_mesh.positions.is_empty()
                || eval_mesh.triangles.is_empty()
            {
                continue;
            }
            let rkey = (
                name.clone(),
                eval_mesh.geometry,
                eval_mesh.positions.len(),
                eval_mesh.triangles.len(),
            );
            let split_mesh = if let Some(cached) = self.rigid_meshes.get(&rkey) {
                cached.clone()
            } else {
                let authored = (ob.list("modifiers").next().is_none() && ob.ptr("data") != 0)
                    .then(|| file.mesh(ob.ptr("data")).ok())
                    .flatten();
                let built =
                    handlers::playback::split_evaluated_mesh(&graph, eval_mesh, authored.as_ref())?;
                self.rigid_meshes.insert(rkey, built.clone());
                built
            };

            if emitted_meshes.insert(split_mesh.mesh_hash) {
                let mref = push_mesh_blobs(
                    &split_mesh,
                    cas,
                    &mut refs,
                    &mut candidate_inlines,
                    &mut seen_blob_hashes,
                );
                mesh_records.push(mref);
            }
            let world = handlers::watch::affine_to_mat4(&eval_mesh.transform);
            bin_objects.push(BinObject {
                name: intern(name),
                matrix: Some(world.to_cols_array()),
                hash: Some(split_mesh.mesh_hash),
                color: Some(rgba),
                visible: true,
                polygons: Some(split_mesh.triangles),
            });
        }

        let blend_path_str = engine.file_path();
        let blend_path_sid = intern(&blend_path_str);
        // Section bits: 0=entities, 1=frame, 2=start, 3=end, 4=fps, 5=active_camera, 6=cameras, 7=blend_path, 8=subscription
        let mut sections = 1u32 | 2 | 4 | 8 | 16 | 32 | 128 | 256;
        if !cameras.is_empty() {
            sections |= 64;
        }
        let delta = Delta {
            revision: rev,
            frame,
            start: frame_start,
            end: frame_end,
            fps,
            sections,
            strings,
            camera: active_cam,
            cameras,
            objects: bin_objects,
            removed: Vec::new(),
            entities: bin_entities,
            blend_path: Some(blend_path_sid),
            subscription: Some(rev),
            meshes: 0,
        };

        let ov_clip = self.active_clip_override.clone();
        let (active_clip, clip_chunks, clip_blobs, _) =
            self.get_or_build_bmot_chunks(engine, cas, ov_clip.as_deref(), trace_id, req_id)?;
        for (h, kind, b) in clip_blobs {
            if seen_blob_hashes.insert(h) {
                refs.push(BlobRef {
                    hash: h,
                    kind,
                    len: b.len() as u64,
                    prio: PRIO_INTERACTIVE,
                });
                candidate_inlines.push((h, kind, b));
            }
        }
        let real_scene_actions = collect_real_rig_actions(engine, frame_end.max(1));
        for act in real_scene_actions.iter().take(16) {
            if act.name == active_clip {
                continue;
            }
            if let Ok((_, extra_chunks, _, _)) = self.get_or_build_bmot_chunks(
                engine,
                cas,
                Some(act.name.as_str()),
                trace_id,
                req_id,
            ) {
                for ch in extra_chunks {
                    if seen_blob_hashes.insert(ch.bmot_hash) {
                        refs.push(BlobRef {
                            hash: ch.bmot_hash,
                            kind: BlobKind::BmotChunk96,
                            len: u64::from(ch.byte_len),
                            prio: PRIO_OUTPUT,
                        });
                    }
                }
            }
        }

        span.set_args(mesh_records.len() as u32, self.mesh_rest_evals as u32);
        Ok(Bku2SceneSample {
            rev,
            body: SceneStateBody {
                delta,
                mesh_records,
                skin_records,
                active_clip,
                clip_chunks,
            },
            refs,
            candidate_inlines,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn drag_handle(
        &mut self,
        engine: &mut NativeEngine,
        current_rev: u64,
        handle_id: &str,
        phase: u8,
        mode: u8,
        pos: [f32; 3],
        rot: [f32; 4],
        trace_id: u64,
        seq: u64,
    ) -> Result<Bku2DragSample, String> {
        let mut ik_span = SpanGuard::start(kinds::DAEMON_IK_SOLVE, trace_id, seq);
        ik_span.set_label(handle_id);

        let cur_doc_gen = engine.doc_generation();
        let cur_frame = engine.frame();
        if phase == 3 {
            self.live_ik = None;
            self.live_ik = Some(init_live_ik_session(engine, None)?);
        } else {
            let need_reinit = phase == 0
                || self
                    .live_ik
                    .as_ref()
                    .is_none_or(|s| s.doc_gen != cur_doc_gen || s.frame != cur_frame);
            if need_reinit {
                self.live_ik = Some(init_live_ik_session(engine, None)?);
            }
        }
        let ik = self.live_ik.as_mut().unwrap();
        let target_bone = resolve_ik_handle_bone(ik, handle_id)?;

        let mut joints = Vec::with_capacity(ik.bones.len());
        let mut pins = Vec::new();
        let mut pinned_ids = HashSet::new();
        let target_role = ik.by_name.get(&target_bone).and_then(|&i| ik.bones[i].role);

        for b in &ik.bones {
            if b.stationary {
                continue;
            }
            let parent_name = b.ik_parent.map(|p| ik.bones[p].name.clone());
            joints.push(JointInput {
                id: b.name.clone(),
                parent: parent_name,
                role: b.role,
                local_pos: b.local_pos,
                local_rot: b.local_rot,
                rest_local_pos: Some(b.rest_local_pos),
                rest_local_rot: Some([0.0, 0.0, 0.0, 1.0]),
            });
            // Keep stance feet grounded when dragging upper-body/pelvis handles.
            if matches!(b.role, Some(HumanoidRole::LFoot | HumanoidRole::RFoot))
                && b.name != target_bone
                && !matches!(
                    target_role,
                    Some(
                        HumanoidRole::LFoot
                            | HumanoidRole::RFoot
                            | HumanoidRole::LToe
                            | HumanoidRole::RToe
                    )
                )
                && (b.world_pos[2] - ik.floor_z).abs() <= 0.12
            {
                pinned_ids.insert(b.name.clone());
                pins.push(PinConstraint {
                    joint_id: b.name.clone(),
                    mode: PinMode::Floor,
                    target_pos: b.world_pos,
                    target_rot: None,
                });
            }
        }

        let is_rotate = mode == 2;
        let drag_mode = if is_rotate {
            DragMode::Rotate
        } else {
            DragMode::Pull
        };
        let req = FullBodyIkRequest {
            joints,
            drag: if phase == 3 {
                None
            } else {
                Some(DragTarget {
                    joint_id: target_bone.clone(),
                    mode: drag_mode,
                    target_pos: (!is_rotate).then_some(pos),
                    target_rot: is_rotate.then_some(rot),
                })
            },
            pins,
            balance: true,
            floor_z: ik.floor_z,
            iterations: 10,
        };
        let solved = solve_fullbody_ik(&req).map_err(|e| format!("IK solve failed: {e}"))?;
        let solve_us = solved.solve_us.min(u64::from(u32::MAX)) as u32;
        ik_span.set_args(solve_us, u32::from(phase));

        for sj in &solved.joints {
            if let Some(&idx) = ik.by_name.get(&sj.id) {
                let jb = &mut ik.bones[idx];
                jb.local_pos = sj.local_pos;
                jb.local_rot = sj.local_rot;
                jb.world_pos = sj.world_pos;
                jb.world_rot = sj.world_rot;
            }
        }

        // Build exact column-major GPU skinning palette `[[f32; 16]; bone_count + 1]`
        let rig_w_cols = ik.rig_world.to_cols_array();
        let mut bone_palette = vec![rig_w_cols; ik.deform_count + 1];
        for b in &ik.bones {
            let Some(di) = b.deform_idx else {
                continue;
            };
            let d_world = Mat3::from_quat(Quat::from_array(b.world_rot).normalize());
            let d_arm = ik.rig_rot_inv * d_world * ik.rig_rot;
            let p_arm = ik
                .rig_world_inv
                .transform_point3(Vec3::from_array(b.world_pos));
            let trans = p_arm - d_arm * b.rest_head_arm;
            let arm_mat = Mat4::from_cols(
                d_arm.x_axis.extend(0.0),
                d_arm.y_axis.extend(0.0),
                d_arm.z_axis.extend(0.0),
                trans.extend(1.0),
            );
            bone_palette[di] = (ik.rig_world * arm_mat).to_cols_array();
        }
        bone_palette[ik.deform_count] = rig_w_cols;

        let gizmo = if is_rotate { 2 } else { 1 };
        let overlay_bytes = build_studio_overlay_bytes(ik, Some(&target_bone), gizmo, &pinned_ids)
            .map_err(|e| e.to_string())?;
        drop(ik_span);

        let meta = LiveBonePoseMeta {
            frame: ik.frame,
            bone_count: u16::try_from(ik.deform_count).map_err(|_| "too many deform bones")?,
            solve_us,
        };
        let data = LiveBonePoseData {
            rig_world: rig_w_cols,
            bone_palette,
            overlay_bytes,
        };

        Ok(Bku2DragSample {
            rev: current_rev,
            meta,
            data,
            committed_timeline: None,
        })
    }

    pub(crate) fn commit_drag_end(
        &mut self,
        engine: &mut NativeEngine,
        state: &mut SessionState,
        cas: &BlobCas,
        bump_rev: impl FnOnce() -> u64,
        trace_id: u64,
        seq: u64,
    ) -> Result<Bku2TimelineSample, String> {
        let Some(ref ik_ref) = self.live_ik else {
            let rev = bump_rev();
            return self.sample_timeline(engine, cas, rev, None, trace_id, seq);
        };
        let (rig_handle, rig_name, actor_name, frame_to_key, chan_updates) = {
            let ik = ik_ref;
            let mut d_arm_all = Vec::with_capacity(ik.bones.len());
            let mut p_arm_all = Vec::with_capacity(ik.bones.len());
            for b in &ik.bones {
                let d_w = Mat3::from_quat(Quat::from_array(b.world_rot).normalize());
                d_arm_all.push(ik.rig_rot_inv * d_w * ik.rig_rot);
                p_arm_all.push(
                    ik.rig_world_inv
                        .transform_point3(Vec3::from_array(b.world_pos)),
                );
            }

            let mut updates: Vec<(String, [f32; 4], Option<[f32; 3]>)> =
                Vec::with_capacity(ik.bones.len());
            for (idx, b) in ik.bones.iter().enumerate() {
                if b.stationary {
                    continue;
                }
                let rel_d = match b.skel_parent {
                    Some(p) => d_arm_all[p].transpose() * d_arm_all[idx],
                    None => d_arm_all[idx],
                };
                let q_chan_m = b.rest_rot_arm.transpose() * rel_d * b.rest_rot_arm;
                let q = Quat::from_mat3(&q_chan_m).normalize();
                let loc_opt = if b.ik_parent.is_none() {
                    let delta_arm = p_arm_all[idx] - b.rest_head_arm;
                    Some((b.rest_rot_arm.transpose() * delta_arm).to_array())
                } else {
                    None
                };
                updates.push((b.name.clone(), [q.w, q.x, q.y, q.z], loc_opt));
            }
            (
                ik.rig_handle,
                ik.rig_name.clone(),
                ik.actor_name.clone(),
                ik.frame,
                updates,
            )
        };

        let by_bone: HashMap<&str, (&[f32; 4], Option<[f32; 3]>)> = chan_updates
            .iter()
            .map(|(n, q, l)| (n.as_str(), (q, *l)))
            .collect();
        let mut batch_channels: Vec<(String, Vec<f32>)> = Vec::new();
        let mut any_pose_changed = false;
        {
            let mut edits = engine.field_edits();
            let obj_val = engine.value(rig_handle).map_err(|e| e.to_string())?;
            if let Some(pose_val) = obj_val.follow("pose").filter(|p| p.ty() == "bPose") {
                for ch in pose_val.list("chanbase") {
                    if ch.ty() != "bPoseChannel" {
                        continue;
                    }
                    let bname = ch.string("name");
                    if let Some(&(q_wxyz, loc_opt)) = by_bone.get(bname) {
                        let old_q = ch.floats::<4>("quat");
                        let q_dot = old_q[0] * q_wxyz[0]
                            + old_q[1] * q_wxyz[1]
                            + old_q[2] * q_wxyz[2]
                            + old_q[3] * q_wxyz[3];
                        let q_changed = (1.0 - q_dot.abs()) > 1e-5;
                        let mut l_changed = false;
                        if let Some(loc) = loc_opt {
                            let old_l = ch.floats::<3>("loc");
                            l_changed = (old_l[0] - loc[0]).abs() > 1e-4
                                || (old_l[1] - loc[1]).abs() > 1e-4
                                || (old_l[2] - loc[2]).abs() > 1e-4;
                            if l_changed {
                                any_pose_changed = true;
                                if let Some(lf) = ch.field("loc") {
                                    for (k, &val) in loc.iter().enumerate() {
                                        if let Some(elem) = lf.at(k) {
                                            let _ = edits.float(elem, val);
                                        }
                                    }
                                }
                                batch_channels.push((
                                    format!("pose.bones[\"{bname}\"].location"),
                                    vec![loc[0], loc[1], loc[2]],
                                ));
                            }
                        }
                        if q_changed || l_changed {
                            any_pose_changed = true;
                            if let Some(rm) = ch.field("rotmode") {
                                let _ = edits.int(rm, 0);
                            }
                            if let Some(qf) = ch.field("quat") {
                                for (k, &val) in q_wxyz.iter().enumerate() {
                                    if let Some(elem) = qf.at(k) {
                                        let _ = edits.float(elem, val);
                                    }
                                }
                            }
                            batch_channels.push((
                                format!("pose.bones[\"{bname}\"].rotation_quaternion"),
                                vec![q_wxyz[0], q_wxyz[1], q_wxyz[2], q_wxyz[3]],
                            ));
                        }
                    }
                }
            }
            if any_pose_changed {
                engine
                    .with_deferred_eval(|eng| eng.apply_fields(edits))
                    .map_err(|e| e.to_string())?;
            }
        }

        let active_clip_name = engine
            .with_deferred_eval(|eng| -> ba_core::dom::Result<String> {
                let _ = eng.animation_data_create(rig_handle);
                let bound = eng.bound_action(rig_handle)?;
                let clip_n = if let Some((act_h, _)) = bound {
                    eng.value(act_h)
                        .map(|v| v.id_name().to_owned())
                        .unwrap_or_else(|_| "default".to_owned())
                } else {
                    let created = eng.create(Kind::Action, &format!("{actor_name}_pose"))?;
                    let name = eng
                        .value(created)
                        .map(|v| v.id_name().to_owned())
                        .unwrap_or_else(|_| format!("{actor_name}_pose"));
                    eng.bind_action(rig_handle, Some((created, 0)))?;
                    name
                };
                if !batch_channels.is_empty() {
                    let _ = eng.keyframes_insert_frame_batch(
                        rig_handle,
                        frame_to_key as f64,
                        &batch_channels,
                    );
                }
                record_animator_key_provenance(
                    eng,
                    rig_handle,
                    &rig_name,
                    &actor_name,
                    &clip_n,
                    frame_to_key,
                );
                Ok(clip_n)
            })
            .map_err(|e| e.to_string())?;

        handlers::watch::mark_scene_write(state);
        if let Some(ref mut ik) = self.live_ik {
            ik.doc_gen = engine.doc_generation();
        }
        let next_rev = bump_rev();
        self.sample_timeline(
            engine,
            cas,
            next_rev,
            Some(&active_clip_name),
            trace_id,
            seq,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn clip_select(
        &mut self,
        engine: &mut NativeEngine,
        state: &mut SessionState,
        cas: &BlobCas,
        bump_rev: impl FnOnce() -> u64,
        actor_arg: &str,
        clip_arg: &str,
        trace_id: u64,
        seq: u64,
    ) -> Result<Bku2TimelineSample, String> {
        let mut span = SpanGuard::start(kinds::DAEMON_CLIP_SELECT, trace_id, seq);
        span.set_label(clip_arg);

        let (rig_handle, rig_name, actor_name, _) =
            resolve_target_rig(engine, (!actor_arg.is_empty()).then_some(actor_arg))?;

        // Check optional action mapping inside `baku_anim_studio_v1`
        let mut studio_action_hint: Option<String> = None;
        let mut rig_studio_json = engine
            .idprop_get(rig_handle, "baku_anim_studio_v1")
            .ok()
            .and_then(|v| {
                v.as_str()
                    .and_then(|s| serde_json::from_str::<Value>(s).ok())
            });
        if let Some(ref rs) = rig_studio_json
            && let Some(act_s) = rs
                .get("library")
                .and_then(|l| l.get(&actor_name).or_else(|| l.get(&rig_name)))
                .and_then(|a| a.get("clips"))
                .and_then(|c| c.get(clip_arg))
                .and_then(|co| co.get("action").or_else(|| co.get("actionName")))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        {
            studio_action_hint = Some(act_s.to_owned());
        }

        // Resolve target `bAction` handle in `D.actions`
        let candidates = [
            studio_action_hint.as_deref().unwrap_or(""),
            clip_arg,
            &format!("BMOT_{actor_name}_{clip_arg}"),
            &format!("{actor_name}.{clip_arg}"),
            &format!("{actor_name}_{clip_arg}"),
            &format!("{rig_name}_{clip_arg}"),
        ];
        let mut found_action: Option<(Handle, i32)> = None;
        for cand in candidates {
            if cand.is_empty() {
                continue;
            }
            if let Ok(act_h) = engine.find(Kind::Action, cand) {
                let slot_h = engine
                    .value(act_h)
                    .ok()
                    .and_then(ba_blend::rig::action)
                    .map_or(0, |act| {
                        let ob_slot = format!("OB{rig_name}");
                        act.slots
                            .iter()
                            .find(|s| s.name == ob_slot)
                            .or_else(|| act.slots.first())
                            .map_or(0, |s| s.handle)
                    });
                found_action = Some((act_h, slot_h));
                break;
            }
        }
        let (action_handle, slot_handle) =
            found_action.ok_or_else(|| format!("unknown clip/action '{clip_arg}'"))?;

        let has_adt = engine
            .value(rig_handle)
            .ok()
            .is_some_and(|v| v.ptr("adt") != 0);
        engine
            .stage_deferred_bind_action_at_frame(
                rig_handle,
                action_handle,
                slot_handle,
                1,
                !has_adt,
            )
            .map_err(|e| e.to_string())?;

        if let Some(ref mut rs) = rig_studio_json {
            rs["activeActor"] = json!(actor_name);
            rs["activeClip"] = json!(clip_arg);
            if let Ok(encoded) = serde_json::to_string(rs) {
                engine.stage_deferred_idprop_string(rig_handle, "baku_anim_studio_v1", encoded);
            }
        }
        if let Ok(scene_h) = engine.active_scene() {
            let mut sm = engine
                .idprop_get(scene_h, "baku_anim_studio")
                .ok()
                .and_then(|v| {
                    v.as_str()
                        .and_then(|s| serde_json::from_str::<Value>(s).ok())
                })
                .unwrap_or_else(|| {
                    json!({
                        "schema": "baku.anim-timeline/1",
                        "active_clip": clip_arg,
                        "tracks": []
                    })
                });
            sm["schema"] = json!("baku.anim-timeline/1");
            sm["active_clip"] = json!(clip_arg);
            if !sm["tracks"].is_array() {
                sm["tracks"] = json!([]);
            }
            let has_track = sm["tracks"].as_array().is_some_and(|arr| {
                arr.iter()
                    .any(|t| t.get("clip").and_then(Value::as_str) == Some(clip_arg))
            });
            if !has_track {
                let (len, fps) = engine
                    .value(action_handle)
                    .ok()
                    .and_then(ba_blend::rig::action)
                    .map(|act| {
                        let mut hi = act.frame_end;
                        for c in act.all_fcurves() {
                            for k in c.keys() {
                                if k.frame.is_finite() {
                                    hi = hi.max(k.frame);
                                }
                            }
                        }
                        ((hi.round() as i32).max(1), 60.0f32)
                    })
                    .unwrap_or((120, 60.0));
                sm["tracks"].as_array_mut().unwrap().push(json!({
                    "actor": actor_name,
                    "clip": clip_arg,
                    "length": len,
                    "fps": fps,
                    "loop": true,
                    "keys": [],
                    "sparkline": []
                }));
            }
            if let Ok(encoded) = serde_json::to_string(&sm) {
                engine.stage_deferred_idprop_string(scene_h, "baku_anim_studio", encoded);
            }
        }
        self.active_clip_override = Some(clip_arg.to_owned());

        // Invalidate live_ik pose snapshot (since clip changed!) WITHOUT touching `self.skinned_meshes`!
        self.live_ik = None;
        handlers::watch::mark_scene_write(state);
        let next_rev = bump_rev();

        let sample = self.sample_timeline(engine, cas, next_rev, Some(clip_arg), trace_id, seq)?;
        if sample.cache_hit {
            span.add_flags(FLAG_CACHE_HIT);
        }
        span.set_args(
            sample.body.clip_chunks.len() as u32,
            self.mesh_rest_evals as u32,
        );
        Ok(sample)
    }

    pub(crate) fn native_overlay(
        &mut self,
        engine: &mut NativeEngine,
        rev: u64,
        selection: &[String],
    ) -> Result<(u64, Vec<u8>), String> {
        let cur_doc_gen = engine.doc_generation();
        let cur_frame = engine.frame();
        if self
            .live_ik
            .as_ref()
            .is_none_or(|s| s.doc_gen != cur_doc_gen || s.frame != cur_frame)
        {
            self.live_ik = Some(init_live_ik_session(engine, None)?);
        }
        let ik = self.live_ik.as_ref().unwrap();
        let selected = selection
            .first()
            .map(|s| s.strip_prefix("handle:").unwrap_or(s.as_str()));
        let bytes = build_studio_overlay_bytes(ik, selected, 1, &HashSet::new())
            .map_err(|e| e.to_string())?;
        Ok((rev, bytes))
    }
}

fn record_animator_key_provenance(
    engine: &mut NativeEngine,
    rig_handle: Handle,
    rig_name: &str,
    actor_name: &str,
    clip_name: &str,
    frame: i32,
) {
    if let Ok(scene_h) = engine.active_scene() {
        let mut meta: ba_anim::key_author::StudioTimelineMeta = engine
            .idprop_get(scene_h, "baku_anim_studio")
            .ok()
            .and_then(|v| v.as_str().and_then(|s| serde_json::from_str(s).ok()))
            .unwrap_or_default();
        if meta.active_clip.is_empty() {
            meta.active_clip = clip_name.to_owned();
        }
        let _ = meta.set_key(
            actor_name,
            Some(clip_name),
            frame,
            KeyAuthor::Animator,
            None,
            None,
            false,
        );
        if let Ok(encoded) = serde_json::to_string(&meta) {
            engine.stage_deferred_idprop_string(scene_h, "baku_anim_studio", encoded);
        }
    }

    if let Ok(val) = engine.idprop_get(rig_handle, "baku_anim_studio_v1")
        && let Some(text) = val.as_str()
        && let Ok(mut studio) = serde_json::from_str::<Value>(text)
        && let Some(keys) = studio
            .get_mut("library")
            .and_then(|l| {
                if l.get(actor_name).is_some() {
                    l.get_mut(actor_name)
                } else {
                    l.get_mut(rig_name)
                }
            })
            .and_then(|a| a.get_mut("clips"))
            .and_then(|c| c.get_mut(clip_name))
            .and_then(|co| co.get_mut("keys"))
            .and_then(Value::as_array_mut)
    {
        if let Some(existing) = keys
            .iter_mut()
            .find(|k| k.get("frame").and_then(Value::as_i64) == Some(i64::from(frame)))
        {
            existing["author"] = json!("animator");
        } else {
            keys.push(json!({
                "frame": frame,
                "author": "animator",
                "ease_in": 0,
                "ease_out": 0
            }));
        }
        if let Ok(encoded) = serde_json::to_string(&studio) {
            engine.stage_deferred_idprop_string(rig_handle, "baku_anim_studio_v1", encoded);
        }
    }
}

/// Stateless-host variant of `handle_actor_req` taking an explicit `BlobCas`
/// and revision callbacks instead of a shared session state.
#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_actor_req_with(
    req: Bku2ActorReq,
    cache: &mut ActorBku2Cache,
    playback: &mut handlers::watch::Playback,
    engine: &mut NativeEngine,
    handlers_reg: &HandlerRegistry,
    specs: &SpecRegistry,
    state: &mut SessionState,
    config: &mut BaConfig,
    blobs: &BlobCas,
    cur_rev: impl Fn() -> u64,
    bump_rev: impl Fn(bool) -> u64,
) {
    let bump_rev_animator = || bump_rev(true);

    match req {
        Bku2ActorReq::SampleScene {
            trace_id,
            req_id,
            reply,
        } => {
            let rev = cur_rev();
            let res = cache.sample_scene(engine, blobs, rev, trace_id, req_id);
            let _ = reply.send(res);
        }
        Bku2ActorReq::SampleTimeline {
            trace_id,
            req_id,
            reply,
        } => {
            let rev = cur_rev();
            let res = cache.sample_timeline(engine, blobs, rev, None, trace_id, req_id);
            let _ = reply.send(res);
        }
        Bku2ActorReq::SetFrame { frame, reply } => {
            let seek_res = engine
                .stage_deferred_frame(frame)
                .map_err(|e| e.command_error())
                .map(|()| handlers::watch::mark_scene_write(state));
            let res = match seek_res {
                Ok(()) => {
                    playback.frame_changed();
                    cache.live_ik = None;
                    Ok(bump_rev_animator())
                }
                Err(e) => Err(e),
            };
            let _ = reply.send(res);
        }
        Bku2ActorReq::DragHandle {
            handle_id,
            phase,
            mode,
            pos,
            rot,
            trace_id,
            seq,
            reply,
        } => {
            let rev = cur_rev();
            let res = cache.drag_handle(
                engine, rev, &handle_id, phase, mode, pos, rot, trace_id, seq,
            );
            let _ = reply.send(res);
        }
        Bku2ActorReq::CommitDragEnd {
            trace_id,
            seq,
            reply,
        } => {
            let res = cache.commit_drag_end(
                engine,
                state,
                blobs,
                bump_rev_animator,
                trace_id,
                seq,
            );
            if res.is_ok() {
                playback.frame_changed();
            }
            let _ = reply.send(res);
        }
        Bku2ActorReq::ClipSelect {
            actor,
            clip,
            trace_id,
            seq,
            reply,
        } => {
            let prev_frame = engine.frame();
            let bump_clip_rev = || bump_rev(prev_frame != 1);
            let res = cache.clip_select(
                engine,
                state,
                blobs,
                bump_clip_rev,
                &actor,
                &clip,
                trace_id,
                seq,
            );
            if res.is_ok() {
                playback.frame_changed();
            }
            let _ = reply.send(res);
        }
        Bku2ActorReq::NativeOverlay { selection, reply } => {
            let rev = cur_rev();
            let res = cache.native_overlay(engine, rev, &selection);
            let _ = reply.send(res);
        }
        Bku2ActorReq::AnimKeysEdit {
            operation,
            params,
            trace_id,
            seq,
            reply,
        } => {
            let res = handlers_reg
                .dispatch(&operation, &params, engine, state, config, specs)
                .and_then(|val| {
                    let rev = bump_rev_animator();
                    let bin = json_to_binval(&val).map_err(|e| {
                        CommandError::new(ErrorCode::InternalError, format!("BinVal encode: {e}"))
                    })?;
                    let tl = cache
                        .sample_timeline(engine, blobs, rev, None, trace_id, seq)
                        .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
                    Ok((rev, bin, tl))
                });
            let _ = reply.send(res);
        }
        Bku2ActorReq::SceneLint {
            include_static,
            top,
            rig,
            reply,
        } => {
            let _ = engine.flush_deferred_eval();
            let params = json!({
                "include_static": include_static,
                "top": top,
                "rig": rig,
            });
            let res = handlers_reg
                .dispatch("scene.lint", &params, engine, state, config, specs)
                .and_then(|val| {
                    let rev = cur_rev();
                    let lint_resp = binary::from_header(&val).map_err(|e| {
                        CommandError::new(ErrorCode::InternalError, format!("lint encode: {e}"))
                    })?;
                    let bytes = lint_resp.encode_body().map_err(|e| {
                        CommandError::new(ErrorCode::InternalError, format!("lint body: {e}"))
                    })?;
                    Ok((rev, bytes))
                });
            let _ = reply.send(res);
        }
        Bku2ActorReq::CyclesPreview {
            width,
            height,
            max_spp,
            camera,
            trace_id,
            seq,
            reply,
        } => {
            let _ = engine.flush_deferred_eval();
            let mut span = SpanGuard::start(kinds::CYCLES_PROGRESSIVE_PASS, trace_id, seq);
            let mut params = json!({
                "width": width,
                "height": height,
                "samples": max_spp.clamp(1, 16),
            });
            if let Some(cam) = camera {
                params["camera"] = Value::String(cam);
            }
            let res = render_preview_rgba8(engine, state, config, specs, handlers_reg, &params)
                .map(|(w, h, rgba)| {
                    span.set_bytes(rgba.len() as u32);
                    PreviewRgbaSample {
                        rev: cur_rev(),
                        width: w,
                        height: h,
                        rgba,
                    }
                });
            let _ = reply.send(res);
        }
    }
}

fn render_preview_rgba8(
    engine: &mut NativeEngine,
    state: &mut SessionState,
    config: &mut BaConfig,
    specs: &SpecRegistry,
    handlers_reg: &HandlerRegistry,
    params: &Value,
) -> Result<(u32, u32, Vec<u8>), String> {
    use ba_commands::render_executor::{self, Operation};
    if engine.gpu_enabled() && !render_executor::enabled() {
        let samples = params["samples"]
            .as_u64()
            .and_then(|n| u8::try_from(n).ok())
            .unwrap_or(4);
        return handlers::render::watch_preview_rgba8(engine, config, samples, params)
            .map_err(|e| e.to_string());
    }
    let names = handlers_reg.names();
    let mut ctx = CommandContext {
        engine,
        state,
        config,
        registry: specs,
        registered_commands: &names,
    };
    let result = render_executor::dispatch(&mut ctx, Operation::Preview, params)
        .map_err(|e| e.to_string())?;
    let raw = base64::Engine::decode(
        &base64::engine::general_purpose::STANDARD,
        result["png"].as_str().ok_or("no preview")?,
    )
    .map_err(|e| e.to_string())?;
    ba_commands::ba_imaging_decode_rgba8(&raw)
}

fn json_to_binval(v: &Value) -> io::Result<BinVal> {
    let wrapped = json!({
        "scene_revision": 0u64,
        "result": v,
    });
    match binary::from_header(&wrapped)? {
        BinResponse::ExtInvoke { output, .. } => Ok(output),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected BinVal conversion result",
        )),
    }
}

pub(crate) fn build_ext_list_bytes() -> io::Result<Vec<u8>> {
    binary::from_header(&json!({"extensions": []}))?.encode_body()
}
