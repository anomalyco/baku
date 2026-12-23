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

use super::{ActorMsg, InFlight, Shared, Work, admit, peer_closed, session_rpc};
use crate::ServerOptions;
use ba_anim::fullbody_ik::{
    DragMode, DragTarget, FullBodyIkRequest, HumanoidRole, JointInput, PinConstraint, PinMode,
    solve_fullbody_ik,
};
use ba_anim::key_author::KeyAuthor;
use ba_blend::scene::ObjectType;
use ba_commands::handlers;
use ba_commands::{CommandContext, HandlerRegistry, NativeEngine, SessionState};
use ba_core::dom::{Handle, Kind};
use ba_core::perf_ring::{
    self, FLAG_CACHE_HIT, FLAG_COALESCED, FLAG_ERROR, FlushTrigger, SpanGuard, kinds,
};
#[cfg(unix)]
use ba_core::perf_ring::{FLAG_POOL_SLOT, FLAG_REGION_FD};
use ba_protocol::{BaConfig, CommandError, ErrorCode, Request, transport::Stream};
use ba_spec::SpecRegistry;
use ba_ui_rpc::binary::{
    self, AnimKey, AnimTrack, BinVal, Camera as BinCamera, Delta, Entity as BinEntity,
    Object as BinObject, OverlayBone, OverlayHandle, Response as BinResponse,
};
#[cfg(not(unix))]
use ba_ui_rpc::bku2::ALL_REMOTE_CAPS;
use ba_ui_rpc::bku2::{
    self, Action, ActionCall, ActionOp, ActorRole, AnimTimelineBody, BlobData, BlobKind,
    BlobPayload, BlobRef, BsgMeshRef, BsgSkinRef, ChunkAssembler, ClipChunkRef, Control,
    DEFAULT_INLINE_LIMIT, Ephemeral, EphemeralKind, EphemeralPayload, Frame, GetBlobs, H, Hello,
    InlineBlob, LiveBonePoseData, LiveBonePoseMeta, PRIO_BULK, PRIO_INTERACTIVE, PRIO_OUTPUT,
    PoolSlotRing, PriorityScheduler, Reply, SceneStateBody, StateFrame, Topic,
};
#[cfg(unix)]
use ba_ui_rpc::bku2::{ALL_LOCAL_CAPS, CAP_POOL_SLOT, CAP_REGION_FD};
use glam::{Mat3, Mat4, Quat, Vec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io;
#[cfg(unix)]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

// ============================================================================
// Content-Addressed Blob Store (`shared.bku2_blobs`)
// ============================================================================

pub(crate) struct CasBlob {
    pub bytes: Arc<Vec<u8>>,
    #[cfg(unix)]
    region: OnceLock<Arc<ba_scene_graph::lease::Region>>,
}

impl CasBlob {
    pub fn new(bytes: Arc<Vec<u8>>) -> Self {
        Self {
            bytes,
            #[cfg(unix)]
            region: OnceLock::new(),
        }
    }

    #[cfg(unix)]
    pub fn get_or_create_region(&self) -> io::Result<Arc<ba_scene_graph::lease::Region>> {
        if let Some(r) = self.region.get() {
            return Ok(Arc::clone(r));
        }
        let created = Arc::new(ba_scene_graph::lease::Region::create(
            self.bytes.len(),
            |dst| dst.copy_from_slice(&self.bytes),
        )?);
        let _ = self.region.set(Arc::clone(&created));
        Ok(self.region.get().map(Arc::clone).unwrap_or(created))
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
// Unix 3-Slot Shared-Memory Backing for `Ephemeral::PoolSlot`
// ============================================================================

#[cfg(unix)]
struct ShmSlot {
    mmap: memmap2::MmapMut,
    read_file: std::fs::File,
    capacity: usize,
}

#[cfg(unix)]
impl ShmSlot {
    fn allocate(capacity: usize) -> io::Result<Self> {
        let cap = capacity.max(4096);
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::FromRawFd;
            // SAFETY: static C string and valid flags; fd wrapped immediately in File.
            let fd = unsafe {
                libc::memfd_create(
                    c"bku2-pool-slot".as_ptr(),
                    libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            let rw_file = unsafe { std::fs::File::from_raw_fd(fd) };
            rw_file.set_len(cap as u64)?;
            // Seal size so peers can never shrink/grow and trigger SIGBUS, while keeping producer mmap writable.
            let seals = libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW;
            let _ = unsafe {
                libc::fcntl(
                    std::os::fd::AsRawFd::as_raw_fd(&rw_file),
                    libc::F_ADD_SEALS,
                    seals,
                )
            };
            let mmap = unsafe { memmap2::MmapOptions::new().len(cap).map_mut(&rw_file)? };
            let ro_path = format!(
                "/proc/self/fd/{}",
                std::os::fd::AsRawFd::as_raw_fd(&rw_file)
            );
            let read_file = std::fs::OpenOptions::new()
                .read(true)
                .open(&ro_path)
                .or_else(|_| rw_file.try_clone())?;
            Ok(Self {
                mmap,
                read_file,
                capacity: cap,
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let tmp = tempfile::NamedTempFile::new()?;
            let read_file = std::fs::OpenOptions::new().read(true).open(tmp.path())?;
            let (rw_file, path) = tmp.into_parts();
            path.close()?;
            rw_file.set_len(cap as u64)?;
            let mmap = unsafe { memmap2::MmapOptions::new().len(cap).map_mut(&rw_file)? };
            Ok(Self {
                mmap,
                read_file,
                capacity: cap,
            })
        }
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
    pub rev: u64,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

pub(crate) struct Bku2DragSample {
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
    NativeStudioPanel {
        selection: Vec<String>,
        has_character_tab: bool,
        reply: Sender<Result<(u64, Value), String>>,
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

    pub(crate) fn native_studio_panel(
        &self,
        engine: &NativeEngine,
        rev: u64,
        selection: &[String],
        has_character_tab: bool,
    ) -> Result<(u64, Value), String> {
        let (rig_handle, rig_name, actor_name, _) = resolve_target_rig(engine, None)?;
        let state: Value = engine
            .idprop_get(rig_handle, "baku_anim_studio_v1")
            .ok()
            .and_then(|v| {
                v.as_str()
                    .and_then(|s| serde_json::from_str::<Value>(s).ok())
            })
            .unwrap_or_else(|| json!({}));

        let scene_efra = engine
            .active_scene()
            .ok()
            .and_then(|s| engine.value(s).ok())
            .map_or(120, |sv| (sv.int("r.efra") as i32).max(1));
        let real_actions = collect_real_rig_actions(engine, scene_efra);
        let bound_action_name = engine
            .bound_action(rig_handle)
            .ok()
            .flatten()
            .and_then(|(ah, _)| engine.value(ah).ok().map(|v| v.id_name().to_owned()));

        let requested_clip = self
            .active_clip_override
            .as_deref()
            .or_else(|| state.get("activeClip").and_then(Value::as_str));
        let active_clip_owned = requested_clip
            .filter(|c| {
                resolve_real_action_for_clip(c, &actor_name, &rig_name, None, &real_actions)
                    .is_some()
            })
            .map(str::to_owned)
            .or_else(|| {
                bound_action_name
                    .as_deref()
                    .filter(|b| real_actions.iter().any(|a| a.name == *b))
                    .map(str::to_owned)
            })
            .or_else(|| real_actions.first().map(|a| a.name.clone()))
            .unwrap_or_default();
        let active_clip = active_clip_owned.as_str();
        let active_actor = actor_name.as_str();
        let subtitle = state
            .get("subtitle")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("Meta MHR 127 + GNM v3.0");
        let mode = state.get("mode").and_then(Value::as_str).unwrap_or("pull");
        let balance = state
            .get("balance")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let show_joints = state
            .get("showJoints")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let cam_preset = state
            .get("cameraPreset")
            .and_then(Value::as_str)
            .unwrap_or("three_quarter");
        let drawer_tab = state.get("tab").and_then(Value::as_str).unwrap_or("clips");
        let left_hand = state
            .get("hands")
            .and_then(|h| h.get("left"))
            .and_then(Value::as_str)
            .unwrap_or("relaxed");
        let right_hand = state
            .get("hands")
            .and_then(|h| h.get("right"))
            .and_then(Value::as_str)
            .unwrap_or("relaxed");

        const HANDLE_LABELS: &[(&str, &str, bool)] = &[
            ("pelvis", "Pelvis", false),
            ("spine", "Spine", false),
            ("chest", "Chest", false),
            ("neck", "Neck", false),
            ("head", "Head", false),
            ("l_shoulder", "Left shoulder", false),
            ("l_elbow", "Left elbow", false),
            ("l_wrist", "Left wrist", false),
            ("l_hip", "Left hip", false),
            ("l_knee", "Left knee", false),
            ("l_ankle", "Left ankle", true),
            ("l_toe", "Left ball of foot", true),
            ("r_shoulder", "Right shoulder", false),
            ("r_elbow", "Right elbow", false),
            ("r_wrist", "Right wrist", false),
            ("r_hip", "Right hip", false),
            ("r_knee", "Right knee", false),
            ("r_ankle", "Right ankle", true),
            ("r_toe", "Right ball of foot", true),
        ];

        let selected_handle: Option<(&str, &str, bool)> = selection
            .iter()
            .rev()
            .find_map(|s| {
                let id = s.strip_prefix("handle:").unwrap_or(s.as_str());
                HANDLE_LABELS.iter().copied().find(|(hid, _, _)| *hid == id)
            })
            .or_else(|| {
                let id = state.get("selectedHandle").and_then(Value::as_str)?;
                HANDLE_LABELS.iter().copied().find(|(hid, _, _)| *hid == id)
            });

        let mut toolbar = vec![
            json!({"id":"tool-undo","label":"Undo","shortcut":null,"icon":null,"active":false,"tone":"neutral","group":0,"op":"undo","input":{}}),
            json!({"id":"tool-redo","label":"Redo","shortcut":null,"icon":null,"active":false,"tone":"neutral","group":0,"op":"redo","input":{}}),
            json!({"id":"tool-pull","label":"Pull","shortcut":"W","icon":null,"active":mode != "rotate","tone":if mode != "rotate" {"primary"} else {"neutral"},"group":1,"op":"set_mode","input":{"mode":"pull"}}),
            json!({"id":"tool-rotate","label":"Rotate","shortcut":"E","icon":null,"active":mode == "rotate","tone":if mode == "rotate" {"primary"} else {"neutral"},"group":1,"op":"set_mode","input":{"mode":"rotate"}}),
            json!({"id":"tool-balance","label":"Balance","shortcut":"B","icon":null,"active":balance,"tone":if balance {"accent"} else {"neutral"},"group":2,"op":"toggle_balance","input":{}}),
            json!({"id":"tool-joints","label":"Joints","shortcut":"H","icon":null,"active":show_joints,"tone":if show_joints {"accent"} else {"neutral"},"group":2,"op":"toggle_joints","input":{}}),
        ];
        for (preset, label) in [
            ("front", "Front"),
            ("side", "Side"),
            ("three_quarter", "3/4"),
            ("back", "Back"),
            ("top", "Top"),
        ] {
            toolbar.push(json!({
                "id": format!("tool-cam-{preset}"),
                "label": label,
                "shortcut": null,
                "icon": null,
                "active": cam_preset == preset,
                "tone": "neutral",
                "group": 3,
                "op": "camera_preset",
                "input": {"preset": preset}
            }));
        }
        toolbar.push(json!({"id":"tool-frame","label":"Frame","shortcut":"F","icon":null,"active":false,"tone":"primary","group":4,"op":"camera_preset","input":{"preset":"frame"}}));

        // Populate the clip drawer 100% dynamically from the real Actions present in the `.blend`
        // for actual scene rig actors — never from hardcoded or stale phantom actor/clip names.
        let mut groups = Vec::new();
        let lib_map = state.get("library").and_then(Value::as_object);
        let alib = lib_map.and_then(|m| m.get(&actor_name).or_else(|| m.get(&rig_name)));
        let group_title = alib
            .and_then(|a| a.get("title"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(subtitle);
        let clips_map = alib.and_then(|a| a.get("clips")).and_then(Value::as_object);
        let saved_order: Vec<String> = alib
            .and_then(|a| a.get("order"))
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_else(|| {
                clips_map
                    .map(|m| m.keys().cloned().collect())
                    .unwrap_or_default()
            });

        let mut controls = Vec::new();
        let mut claimed_actions = HashSet::<String>::new();
        for cname in saved_order {
            let cmeta = clips_map.and_then(|m| m.get(&cname));
            let action_hint = cmeta
                .and_then(|m| m.get("action").or_else(|| m.get("actionName")))
                .and_then(Value::as_str);
            let Some(real_act) = resolve_real_action_for_clip(
                &cname,
                &actor_name,
                &rig_name,
                action_hint,
                &real_actions,
            ) else {
                continue;
            };
            claimed_actions.insert(real_act.name.clone());
            let looping = cmeta
                .and_then(|m| m.get("looping"))
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let tag = cmeta
                .and_then(|m| m.get("tag"))
                .and_then(Value::as_str)
                .filter(|t| !t.is_empty());
            controls.push(json!({
                "type": "clip_row",
                "id": format!("clip-row-{actor_name}-{cname}"),
                "label": cname,
                "selected": active_actor == actor_name && active_clip == cname,
                "looping": looping,
                "tag": tag,
                "select_op": "clip_select",
                "input": {"actor": actor_name, "clip": cname},
                "rename_op": "clip_rename",
                "duplicate_op": "clip_duplicate",
                "delete_op": "clip_delete"
            }));
        }
        for act in &real_actions {
            if claimed_actions.contains(&act.name) {
                continue;
            }
            let cname = &act.name;
            controls.push(json!({
                "type": "clip_row",
                "id": format!("clip-row-{actor_name}-{cname}"),
                "label": cname,
                "selected": active_actor == actor_name && active_clip == cname,
                "looping": true,
                "tag": null,
                "select_op": "clip_select",
                "input": {"actor": actor_name, "clip": cname},
                "rename_op": "clip_rename",
                "duplicate_op": "clip_duplicate",
                "delete_op": "clip_delete"
            }));
        }
        groups.push(json!({
            "id": format!("grp-{actor_name}"),
            "title": group_title,
            "action_label": "+ New",
            "action_op": "clip_new",
            "action_input": {"actor": actor_name},
            "controls": controls
        }));

        let hand_controls = json!([
            {
                "type": "segmented",
                "id": "insp-hand-left",
                "label": "Left",
                "op": "hand_preset",
                "param": "pose",
                "value": left_hand,
                "input": {"side": "left"},
                "options": [
                    {"value":"relaxed","label":"Relaxed"},
                    {"value":"fist","label":"Fist"},
                    {"value":"open","label":"Open"},
                    {"value":"point","label":"Point"}
                ]
            },
            {
                "type": "segmented",
                "id": "insp-hand-right",
                "label": "Right",
                "op": "hand_preset",
                "param": "pose",
                "value": right_hand,
                "input": {"side": "right"},
                "options": [
                    {"value":"relaxed","label":"Relaxed"},
                    {"value":"fist","label":"Fist"},
                    {"value":"open","label":"Open"},
                    {"value":"point","label":"Point"}
                ]
            }
        ]);

        let inspector_tab = if has_character_tab
            && state.get("inspectorTab").and_then(Value::as_str) == Some("character")
        {
            "character"
        } else {
            "pose"
        };
        let mode_switch_section = json!({
            "id": "insp-workspace",
            "title": "Inspector",
            "collapsible": false,
            "controls": [
                {
                    "type": "segmented",
                    "id": "insp-studio-mode",
                    "label": "Mode",
                    "op": "set_mode",
                    "param": "mode",
                    "value": inspector_tab,
                    "input": {"target": "inspector"},
                    "options": [
                        {"value": "pose", "label": "Pose"},
                        {"value": "character", "label": "Character"}
                    ]
                }
            ]
        });

        let inspector = if inspector_tab == "character" {
            let body_spec: Value = engine
                .find(Kind::Object, &actor_name)
                .ok()
                .and_then(|bh| engine.idprop_get(bh, "humanoid_v1").ok())
                .and_then(|v| {
                    v.as_str()
                        .and_then(|s| serde_json::from_str::<Value>(s).ok())
                })
                .or_else(|| {
                    engine.items(Kind::Object).into_iter().find_map(|oh| {
                        engine.idprop_get(oh, "humanoid_v1").ok().and_then(|v| {
                            v.as_str()
                                .and_then(|s| serde_json::from_str::<Value>(s).ok())
                        })
                    })
                })
                .unwrap_or_else(|| json!({}));
            let settings = body_spec.get("settings").unwrap_or(&Value::Null);
            let face_cfg = settings
                .get("face")
                .or_else(|| body_spec.get("controls"))
                .unwrap_or(&Value::Null);
            let skin_cfg = settings.get("skin").unwrap_or(&Value::Null);
            let hair_cfg = settings.get("hair").unwrap_or(&Value::Null);
            let dress_cfg = settings.get("dress").unwrap_or(&Value::Null);

            let preset_opts = ["michelle", "ellie", "dax", "einar", "neutral"];
            let raw_preset = body_spec
                .get("preset")
                .or_else(|| state.get("preset"))
                .and_then(Value::as_str)
                .unwrap_or("michelle");
            let cur_preset = if preset_opts.contains(&raw_preset) {
                raw_preset
            } else {
                "michelle"
            };
            let f_num = |obj: &Value, key: &str, lo: f64, hi: f64, def: f64| -> f64 {
                obj.get(key)
                    .and_then(|v| {
                        v.as_f64().or_else(|| {
                            v.as_array().and_then(|a| a.first()).and_then(Value::as_f64)
                        })
                    })
                    .unwrap_or(def)
                    .clamp(lo, hi)
            };
            let rgb_val = |obj: &Value, key: &str, def: [f64; 3]| -> [f64; 3] {
                if let Some(arr) = obj.get(key).and_then(Value::as_array)
                    && arr.len() >= 3
                {
                    [
                        arr[0].as_f64().unwrap_or(def[0]).clamp(0.0, 1.0),
                        arr[1].as_f64().unwrap_or(def[1]).clamp(0.0, 1.0),
                        arr[2].as_f64().unwrap_or(def[2]).clamp(0.0, 1.0),
                    ]
                } else {
                    def
                }
            };
            let hair_opts = ["none", "waves", "curls", "viking"];
            let cur_hair = hair_cfg
                .get("style")
                .and_then(Value::as_str)
                .filter(|s| hair_opts.contains(s))
                .unwrap_or("none");
            let outfit_opts = ["none", "crew", "coat", "tank", "cap", "glasses"];
            let cur_outfit = dress_cfg
                .get("garment")
                .and_then(Value::as_str)
                .filter(|s| outfit_opts.contains(s))
                .unwrap_or("none");

            json!({
                "title": actor_name,
                "subtitle": subtitle,
                "badge": "Creator",
                "badge_tone": "accent",
                "sections": [
                    mode_switch_section,
                    {
                        "id": "insp-char-preset-sec",
                        "title": "Character Preset",
                        "collapsible": false,
                        "controls": [
                            {
                                "type": "select",
                                "id": "insp-char-preset",
                                "label": "Preset",
                                "op": "character_preset",
                                "param": "preset",
                                "value": cur_preset,
                                "options": [
                                    {"value": "michelle", "label": "Michelle"},
                                    {"value": "ellie", "label": "Ellie"},
                                    {"value": "dax", "label": "Dax"},
                                    {"value": "einar", "label": "Einar"},
                                    {"value": "neutral", "label": "Neutral"}
                                ]
                            }
                        ]
                    },
                    {
                        "id": "insp-char-face-sec",
                        "title": "GNM v3.0 Face & Identity",
                        "collapsible": false,
                        "controls": [
                            {"type": "slider", "id": "insp-char-identity", "label": "Identity", "op": "face", "param": "identity", "value": f_num(face_cfg, "identity", -1.0, 1.0, 0.0), "min": -1.0, "max": 1.0, "step": 0.01},
                            {"type": "slider", "id": "insp-char-smile", "label": "Smile", "op": "face", "param": "smile", "value": f_num(face_cfg, "smile", -1.0, 1.0, 0.0), "min": -1.0, "max": 1.0, "step": 0.01},
                            {"type": "slider", "id": "insp-char-brow", "label": "Brow", "op": "face", "param": "brow", "value": f_num(face_cfg, "brow", -1.0, 1.0, 0.0), "min": -1.0, "max": 1.0, "step": 0.01},
                            {"type": "slider", "id": "insp-char-squint", "label": "Squint", "op": "face", "param": "squint", "value": f_num(face_cfg, "squint", -1.0, 1.0, 0.0), "min": -1.0, "max": 1.0, "step": 0.01},
                            {"type": "slider", "id": "insp-char-jaw", "label": "Jaw Open", "op": "face", "param": "jaw", "value": f_num(face_cfg, "jaw", 0.0, 1.0, 0.0), "min": 0.0, "max": 1.0, "step": 0.01},
                            {"type": "slider", "id": "insp-char-gaze", "label": "Gaze", "op": "face", "param": "gaze", "value": f_num(face_cfg, "gaze", -1.0, 1.0, 0.0), "min": -1.0, "max": 1.0, "step": 0.01},
                            {"type": "slider", "id": "insp-char-cheek-vol", "label": "Cheek Volume", "op": "face", "param": "cheek_volume", "value": f_num(face_cfg, "cheek_volume", -1.0, 1.0, 0.0), "min": -1.0, "max": 1.0, "step": 0.01},
                            {"type": "slider", "id": "insp-char-jaw-width", "label": "Jaw Width", "op": "face", "param": "jaw_width", "value": f_num(face_cfg, "jaw_width", -1.0, 1.0, 0.0), "min": -1.0, "max": 1.0, "step": 0.01}
                        ]
                    },
                    {
                        "id": "insp-char-skin-sec",
                        "title": "Skin & Complexion",
                        "collapsible": true,
                        "controls": [
                            {"type": "color", "id": "insp-char-tone", "label": "Tone", "op": "skin", "param": "tone", "value": rgb_val(skin_cfg, "tone", [0.48, 0.235, 0.152])},
                            {"type": "slider", "id": "insp-char-rough", "label": "Roughness", "op": "skin", "param": "roughness", "value": f_num(skin_cfg, "roughness", 0.05, 1.0, 0.42), "min": 0.05, "max": 1.0, "step": 0.01},
                            {"type": "slider", "id": "insp-char-sss", "label": "Subsurface", "op": "skin", "param": "sss", "value": f_num(skin_cfg, "sss", 0.0, 0.6, 0.24), "min": 0.0, "max": 0.6, "step": 0.01},
                            {"type": "slider", "id": "insp-char-age", "label": "Age & Pores", "op": "skin", "param": "age", "value": f_num(skin_cfg, "age", 0.0, 1.0, 0.35), "min": 0.0, "max": 1.0, "step": 0.01},
                            {"type": "slider", "id": "insp-char-freckles", "label": "Freckles", "op": "skin", "param": "freckles", "value": f_num(skin_cfg, "freckles", 0.0, 1.0, 0.2), "min": 0.0, "max": 1.0, "step": 0.01}
                        ]
                    },
                    {
                        "id": "insp-char-hair-sec",
                        "title": "Hair & Groom",
                        "collapsible": true,
                        "controls": [
                            {
                                "type": "select",
                                "id": "insp-char-hair-style",
                                "label": "Style",
                                "op": "hair",
                                "param": "style",
                                "value": cur_hair,
                                "options": [
                                    {"value": "none", "label": "None"},
                                    {"value": "waves", "label": "Waves"},
                                    {"value": "curls", "label": "Curls"},
                                    {"value": "viking", "label": "Viking"}
                                ]
                            },
                            {"type": "color", "id": "insp-char-hair-color", "label": "Color", "op": "hair", "param": "color", "value": rgb_val(hair_cfg, "color", [0.043, 0.021, 0.012])},
                            {"type": "slider", "id": "insp-char-hair-len", "label": "Length", "op": "hair", "param": "length", "value": f_num(hair_cfg, "length", 0.3, 1.5, 1.0), "min": 0.3, "max": 1.5, "step": 0.01}
                        ]
                    },
                    {
                        "id": "insp-char-dress-sec",
                        "title": "Wardrobe & Outfit",
                        "collapsible": true,
                        "controls": [
                            {
                                "type": "select",
                                "id": "insp-char-garment",
                                "label": "Outfit",
                                "op": "dress",
                                "param": "garment",
                                "value": cur_outfit,
                                "options": [
                                    {"value": "none", "label": "None"},
                                    {"value": "crew", "label": "Crew"},
                                    {"value": "coat", "label": "Coat"},
                                    {"value": "tank", "label": "Tank"},
                                    {"value": "cap", "label": "Cap"},
                                    {"value": "glasses", "label": "Glasses"}
                                ]
                            }
                        ]
                    }
                ]
            })
        } else if let Some((hid, hlabel, def_pinned)) = selected_handle {
            let pinned = state
                .get("pins")
                .and_then(|p| p.get(hid))
                .and_then(Value::as_bool)
                .unwrap_or(def_pinned);
            let pin_mode = state
                .get("handleModes")
                .and_then(|m| m.get(hid))
                .and_then(Value::as_str)
                .filter(|&m| m == "world")
                .unwrap_or("floor");
            let mut secs = Vec::with_capacity(3);
            if has_character_tab {
                secs.push(mode_switch_section);
            }
            secs.push(json!({
                "id": "insp-joint",
                "title": "Joint",
                "collapsible": false,
                "controls": [
                    {
                        "type": "segmented",
                        "id": "insp-pin",
                        "label": "Pin",
                        "op": "pin_joint",
                        "param": "pinned",
                        "value": if pinned {"on"} else {"off"},
                        "input": {"id": hid},
                        "options": [
                            {"value":"off","label":"Off"},
                            {"value":"on","label":"On","shortcut":"P"}
                        ]
                    },
                    {
                        "type": "segmented",
                        "id": "insp-joint-mode",
                        "label": "Mode",
                        "op": "set_mode",
                        "param": "mode",
                        "value": pin_mode,
                        "input": {"target":"joint","id":hid},
                        "options": [
                            {"value":"floor","label":"Floor"},
                            {"value":"world","label":"World"}
                        ]
                    }
                ]
            }));
            secs.push(json!({
                "id": "insp-hands",
                "title": "Hands",
                "collapsible": false,
                "controls": hand_controls
            }));
            json!({
                "title": hlabel,
                "subtitle": actor_name,
                "badge": "Animator",
                "badge_tone": "animator",
                "sections": secs
            })
        } else {
            let (rx, rz, facing) = engine
                .value(rig_handle)
                .ok()
                .map(|v| {
                    let loc = v.floats::<3>("loc");
                    let rot = v.floats::<3>("rot");
                    let mut deg = (rot[2].to_degrees()) % 360.0;
                    if deg < 0.0 {
                        deg += 360.0;
                    }
                    (
                        loc[0].clamp(-5.0, 5.0),
                        loc[2].clamp(-5.0, 5.0),
                        deg.clamp(0.0, 360.0),
                    )
                })
                .unwrap_or((0.0, 0.0, 0.0));
            let mut secs = Vec::with_capacity(3);
            if has_character_tab {
                secs.push(mode_switch_section);
            }
            secs.push(json!({
                "id": "insp-actor-transform",
                "title": "Transform",
                "collapsible": false,
                "controls": [
                    {
                        "type": "vec2",
                        "id": "insp-position",
                        "label": "Position X/Z",
                        "op": "actor_transform",
                        "param_x": "x",
                        "param_y": "z",
                        "axis_x": "X",
                        "axis_y": "Z",
                        "value": [rx, rz],
                        "min": -5.0,
                        "max": 5.0,
                        "step": 0.05
                    },
                    {
                        "type": "number",
                        "id": "insp-facing",
                        "label": "Facing",
                        "op": "actor_transform",
                        "param": "facing",
                        "value": facing,
                        "min": 0.0,
                        "max": 360.0,
                        "step": 1.0,
                        "unit": "°"
                    }
                ]
            }));
            secs.push(json!({
                "id": "insp-hands",
                "title": "Hands",
                "collapsible": false,
                "controls": hand_controls
            }));
            json!({
                "title": actor_name,
                "subtitle": subtitle,
                "badge": null,
                "badge_tone": null,
                "sections": secs
            })
        };

        Ok((
            rev,
            json!({
                "schema": "baku.panel/1",
                "sections": [],
                "toolbar": toolbar,
                "drawer": {
                    "tab": drawer_tab,
                    "tab_op": "set_drawer_tab",
                    "tabs": [
                        {"value": "clips", "label": "Clips"},
                        {"value": "sequences", "label": "Sequences"}
                    ],
                    "groups": groups
                },
                "inspector": inspector
            }),
        ))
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

/// Handle `Bku2ActorReq` on the main Blender actor thread.
#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_actor_req(
    req: Bku2ActorReq,
    cache: &mut ActorBku2Cache,
    playback: &mut handlers::watch::Playback,
    engine: &mut NativeEngine,
    handlers_reg: &HandlerRegistry,
    specs: &SpecRegistry,
    state: &mut SessionState,
    config: &mut BaConfig,
    shared: &Shared,
) {
    let cur_rev = || *shared.scene_revision.lock().unwrap();
    let bump_rev_animator = || {
        shared
            .last_actor_role
            .store(ActorRole::Animator.as_u8(), Ordering::Release);
        let mut guard = shared.scene_revision.lock().unwrap();
        *guard += 1;
        let r = *guard;
        drop(guard);
        shared.changed.notify_all();
        r
    };

    match req {
        Bku2ActorReq::SampleScene {
            trace_id,
            req_id,
            reply,
        } => {
            let rev = cur_rev();
            let res = cache.sample_scene(engine, &shared.bku2_blobs, rev, trace_id, req_id);
            let _ = reply.send(res);
        }
        Bku2ActorReq::SampleTimeline {
            trace_id,
            req_id,
            reply,
        } => {
            let rev = cur_rev();
            let res =
                cache.sample_timeline(engine, &shared.bku2_blobs, rev, None, trace_id, req_id);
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
                &shared.bku2_blobs,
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
            let bump_clip_rev = || {
                shared
                    .last_actor_role
                    .store(ActorRole::Animator.as_u8(), Ordering::Release);
                let mut guard = shared.scene_revision.lock().unwrap();
                *guard += 1;
                let r = *guard;
                drop(guard);
                if prev_frame != 1 {
                    shared.changed.notify_all();
                }
                r
            };
            let res = cache.clip_select(
                engine,
                state,
                &shared.bku2_blobs,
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
        Bku2ActorReq::NativeStudioPanel {
            selection,
            has_character_tab,
            reply,
        } => {
            let rev = cur_rev();
            let res = cache.native_studio_panel(engine, rev, &selection, has_character_tab);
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
                        .sample_timeline(engine, &shared.bku2_blobs, rev, None, trace_id, seq)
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

// ============================================================================
// Connection-Level Priority Writer & Multiplexed Session Loop
// ============================================================================

pub(crate) struct SharedWriter {
    sched: Mutex<PriorityScheduler>,
    wake: Condvar,
    closed: AtomicBool,
}

impl SharedWriter {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            sched: Mutex::new(PriorityScheduler::new()),
            wake: Condvar::new(),
            closed: AtomicBool::new(false),
        })
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    pub(crate) fn enqueue(&self, frame: &Frame) -> io::Result<()> {
        let mut g = self.sched.lock().unwrap_or_else(|e| e.into_inner());
        g.enqueue(frame)?;
        self.wake.notify_one();
        Ok(())
    }

    fn enqueue_with_prio(&self, frame: &Frame, prio: u8, req_id: Option<u64>) -> io::Result<()> {
        let mut g = self.sched.lock().unwrap_or_else(|e| e.into_inner());
        g.enqueue_with_prio(frame, prio, req_id)?;
        self.wake.notify_one();
        Ok(())
    }

    #[cfg(unix)]
    fn enqueue_with_fd(
        &self,
        frame: &Frame,
        prio: u8,
        req_id: Option<u64>,
        fd: std::os::fd::OwnedFd,
    ) -> io::Result<()> {
        let mut g = self.sched.lock().unwrap_or_else(|e| e.into_inner());
        g.enqueue_with_fd(frame, prio, req_id, fd)?;
        self.wake.notify_one();
        Ok(())
    }

    fn cancel_request(&self, req_id: u64) {
        let mut g = self.sched.lock().unwrap_or_else(|e| e.into_inner());
        g.cancel_request(req_id);
        self.wake.notify_one();
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.wake.notify_all();
    }
}

#[derive(Clone)]
struct TopicSub {
    subject: String,
    max_hz: u16,
    last_rev: u64,
    last_push: Option<Instant>,
}

struct ConnState {
    #[cfg_attr(not(unix), allow(dead_code))]
    peer_caps: u32,
    inline_limit: usize,
    authorized_refs: Mutex<HashSet<H>>,
    sent_inline: Mutex<HashSet<H>>,
    cancelled_reqs: Mutex<HashSet<u64>>,
    subs: Mutex<BTreeMap<Topic, TopicSub>>,
    subs_wake: Condvar,
    acked_seq: AtomicU64,
    ephemeral_seq: AtomicU64,
    idempotency: Mutex<Vec<([u8; 16], Reply)>>,
    pool_ring: Mutex<PoolSlotRing>,
    #[cfg(unix)]
    shm_slots: Mutex<[Option<ShmSlot>; bku2::POOL_RING_SLOTS]>,
}

impl ConnState {
    fn new(peer_caps: u32, peer_inline_limit: u32) -> Self {
        Self {
            peer_caps,
            inline_limit: (peer_inline_limit.min(DEFAULT_INLINE_LIMIT) as usize).min(65_536),
            authorized_refs: Mutex::new(HashSet::new()),
            sent_inline: Mutex::new(HashSet::new()),
            cancelled_reqs: Mutex::new(HashSet::new()),
            subs: Mutex::new(BTreeMap::new()),
            subs_wake: Condvar::new(),
            acked_seq: AtomicU64::new(0),
            ephemeral_seq: AtomicU64::new(1),
            idempotency: Mutex::new(Vec::new()),
            pool_ring: Mutex::new(PoolSlotRing::new(1)),
            #[cfg(unix)]
            shm_slots: Mutex::new([None, None, None]),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn authorize_and_pack_state(
        &self,
        topic: Topic,
        rev: u64,
        base_rev: u64,
        trace_id: u64,
        actor_role: ActorRole,
        body: Vec<u8>,
        refs: Vec<BlobRef>,
        candidate_inlines: Vec<(H, BlobKind, Arc<Vec<u8>>)>,
    ) -> StateFrame {
        {
            let mut auth = self
                .authorized_refs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for r in &refs {
                auth.insert(r.hash);
            }
            for (h, _, _) in &candidate_inlines {
                auth.insert(*h);
            }
        }
        let mut inline = Vec::new();
        if self.inline_limit > 0 && !candidate_inlines.is_empty() {
            let mut sent = self.sent_inline.lock().unwrap_or_else(|e| e.into_inner());
            let mut budget = 128 * 1024usize;
            for (h, kind, bytes) in candidate_inlines {
                if bytes.len() <= self.inline_limit && bytes.len() <= budget && sent.insert(h) {
                    budget -= bytes.len();
                    inline.push(InlineBlob {
                        hash: h,
                        kind,
                        data: (*bytes).clone(),
                    });
                }
            }
        }
        StateFrame {
            topic,
            rev,
            base_rev,
            acked_seq: self.acked_seq.load(Ordering::Acquire),
            trace_id,
            actor_role,
            superseded: 0,
            body,
            refs,
            inline,
        }
    }
}

/// Serve a persistent multiplexed `BKU2` connection on `<session>.sock` after the 4-byte `BKU2`
/// magic preface has been consumed.
pub(crate) fn serve_direct(
    writer_stream: &Stream,
    reader_stream: &Arc<Stream>,
    shared: &Arc<Shared>,
    tx: &Sender<ActorMsg>,
    opts: &ServerOptions,
) {
    let _ = reader_stream.set_read_timeout(None);
    let _ = writer_stream.set_write_timeout(Some(Duration::from_secs(30)));

    let mut asm = ChunkAssembler::new();
    let client_hello = match read_next_inbound(reader_stream.as_ref(), &mut asm) {
        Ok(Some(InboundItem {
            frame: Frame::Hello(h),
            ..
        })) => h,
        _ => return,
    };
    if client_hello.validate_version_and_schema().is_err() {
        return;
    }

    // Constant-time session token verification on `<session>.sock`!
    if let Some(expected) = opts.token.as_deref()
        && !bku2::ct_eq(&client_hello.auth_cap, expected.as_bytes())
    {
        return;
    }

    #[cfg(unix)]
    let server_caps = ALL_LOCAL_CAPS;
    #[cfg(not(unix))]
    let server_caps = ALL_REMOTE_CAPS;

    let negotiated_caps = client_hello.caps & server_caps;
    let conn = Arc::new(ConnState::new(negotiated_caps, client_hello.inline_limit));
    let out = SharedWriter::new();

    // Queue server `Hello` immediately as the very first frame on `Control` lane!
    let server_hello = Frame::Hello(Hello {
        proto: bku2::PROTO_VERSION,
        schema_hash: bku2::SCHEMA_HASH,
        caps: negotiated_caps,
        inline_limit: DEFAULT_INLINE_LIMIT,
        credit_bytes: bku2::DEFAULT_CREDIT_BYTES,
        auth_cap: Vec::new(),
    });
    if out.enqueue(&server_hello).is_err() {
        return;
    }

    let Ok(writer_sock) = writer_stream.try_clone() else {
        return;
    };
    let _ui_sub = crate::server::UiSubscriberGuard::new(shared);

    // Spawn dedicated priority-preempting writer thread and live subscription push thread.
    thread::scope(|scope| {
        let out_writer = Arc::clone(&out);
        let shared_writer = Arc::clone(shared);
        scope.spawn(move || writer_loop(writer_sock, out_writer, shared_writer));

        let out_sub = Arc::clone(&out);
        let conn_sub = Arc::clone(&conn);
        let shared_sub = Arc::clone(shared);
        let tx_sub = tx.clone();
        scope.spawn(move || subscription_push_loop(conn_sub, out_sub, shared_sub, tx_sub));

        // Main reader + action/blob dispatch loop with queued action coalescing.
        let (act_tx, act_rx) = mpsc::channel::<Action>();
        let out_act = Arc::clone(&out);
        let conn_act = Arc::clone(&conn);
        let shared_act = Arc::clone(shared);
        let tx_act = tx.clone();
        let runtime_root = opts.runtime_root.clone();
        scope.spawn(move || {
            action_worker_loop(act_rx, conn_act, out_act, shared_act, tx_act, runtime_root)
        });

        while !shared.stopping() && !shared.shutdown.load(Ordering::SeqCst) {
            let next = match read_next_inbound(reader_stream.as_ref(), &mut asm) {
                Ok(Some(item)) => item,
                Ok(None) | Err(_) => break,
            };
            match next.frame {
                Frame::Hello(_) => {
                    // Duplicate Hello after handshake is a protocol violation.
                    break;
                }
                Frame::Control(ctrl) => {
                    handlers::session::mark_work();
                    handle_control(ctrl, &conn, &out, shared, tx);
                }
                Frame::GetBlobs(req) => {
                    handlers::session::mark_work();
                    handle_get_blobs(req, &conn, &out, shared);
                }
                Frame::Action(action) => {
                    handlers::session::mark_work();
                    if act_tx.send(action).is_err() {
                        break;
                    }
                }
                Frame::Ephemeral(ep)
                    if matches!(ep.kind, EphemeralKind::ExtState | EphemeralKind::ExtOverlay) =>
                {
                    handlers::session::mark_work();
                    handle_client_ext_ephemeral(ep, shared, tx);
                }
                Frame::State(_) | Frame::BlobData(_) | Frame::Ephemeral(_) | Frame::Reply(_) => {
                    // Server does not accept server-to-client frames from client.
                    break;
                }
            }
        }

        drop(act_tx);
        out.close();
        conn.subs_wake.notify_all();
        shared.changed.notify_all();
    });
}

struct InboundItem {
    frame: Frame,
}

fn read_next_inbound(sock: &Stream, asm: &mut ChunkAssembler) -> io::Result<Option<InboundItem>> {
    loop {
        #[cfg(unix)]
        {
            let Some((hdr, payload, scm_fd)) = bku2::recv_chunk_unix(sock)? else {
                return Ok(None);
            };
            if let Some(inb) = asm.push_chunk(hdr, &payload, scm_fd)? {
                return Ok(Some(InboundItem { frame: inb.frame }));
            }
        }
        #[cfg(not(unix))]
        {
            let mut reader = sock;
            let Some((hdr, payload)) = bku2::read_chunk_plain(&mut reader)? else {
                return Ok(None);
            };
            if let Some(inb) = asm.push_chunk(hdr, &payload)? {
                return Ok(Some(InboundItem { frame: inb.frame }));
            }
        }
    }
}

fn writer_loop(
    #[cfg_attr(unix, allow(unused_mut))] mut sock: Stream,
    out: Arc<SharedWriter>,
    shared: Arc<Shared>,
) {
    while !shared.shutdown.load(Ordering::SeqCst) {
        let next_chunk = {
            let mut sched = out.sched.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                match sched.pop_next_chunk() {
                    Ok(Some(ch)) => break Some(ch),
                    Ok(None) => {
                        if out.closed.load(Ordering::Acquire)
                            || shared.shutdown.load(Ordering::SeqCst)
                        {
                            break None;
                        }
                        sched = out
                            .wake
                            .wait_timeout(sched, Duration::from_millis(100))
                            .unwrap_or_else(|e| e.into_inner())
                            .0;
                    }
                    Err(_) => return,
                }
            }
        };
        let Some(chunk) = next_chunk else {
            break;
        };
        #[cfg(unix)]
        let write_res = bku2::write_chunk_unix(&sock, &chunk);
        #[cfg(not(unix))]
        let write_res = chunk.write_to(&mut sock);
        if write_res.is_err() {
            out.close();
            break;
        }
    }
}

fn handle_control(
    ctrl: Control,
    conn: &Arc<ConnState>,
    out: &Arc<SharedWriter>,
    shared: &Arc<Shared>,
    tx: &Sender<ActorMsg>,
) {
    match ctrl {
        Control::Subscribe {
            topic,
            subject,
            max_hz,
            base_rev,
        } => {
            {
                let mut subs = conn.subs.lock().unwrap_or_else(|e| e.into_inner());
                subs.insert(
                    topic,
                    TopicSub {
                        subject: subject.clone(),
                        max_hz,
                        last_rev: base_rev,
                        last_push: None,
                    },
                );
            }
            if topic == Topic::ExtState {
                let mut ext_subs = shared
                    .bku2_ext_subs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let weak = Arc::downgrade(out);
                if !ext_subs.iter().any(|w| std::sync::Weak::ptr_eq(w, &weak)) {
                    ext_subs.push(weak);
                }
            }
            // Push immediate initial snapshot for this topic!
            let _ = push_topic_snapshot(topic, &subject, base_rev, 0, conn, out, shared, tx);
            conn.subs_wake.notify_all();
        }
        Control::Unsubscribe { topic, .. } => {
            let mut subs = conn.subs.lock().unwrap_or_else(|e| e.into_inner());
            subs.remove(&topic);
            if topic == Topic::ExtState {
                let weak = Arc::downgrade(out);
                let mut ext_subs = shared
                    .bku2_ext_subs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                ext_subs.retain(|w| !std::sync::Weak::ptr_eq(w, &weak));
            }
        }
        Control::Cancel { req_id } => {
            conn.cancelled_reqs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(req_id);
            out.cancel_request(req_id);
        }
        Control::Release {
            pool,
            slot,
            generation,
        } => {
            let mut ring = conn.pool_ring.lock().unwrap_or_else(|e| e.into_inner());
            let _ = ring.release(pool, slot, generation);
        }
        Control::Credit { .. } => {}
    }
}

fn handle_get_blobs(
    req: GetBlobs,
    conn: &Arc<ConnState>,
    out: &Arc<SharedWriter>,
    shared: &Arc<Shared>,
) {
    let mut span = SpanGuard::start(kinds::DAEMON_GET_BLOBS, 0, req.req_id);
    let delivery_prio = if req.prio == 0 { PRIO_BULK } else { req.prio };
    let mut served_bytes = 0u32;

    for item in req.items {
        if conn
            .cancelled_reqs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&req.req_id)
        {
            break;
        }
        let authorized = conn
            .authorized_refs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&item.hash);
        if !authorized {
            let missing = Frame::BlobData(BlobData {
                req_id: req.req_id,
                hash: item.hash,
                offset: item.offset,
                total_len: 0,
                encoding: 0,
                payload: BlobPayload::Missing,
            });
            let _ = out.enqueue_with_prio(&missing, PRIO_INTERACTIVE, Some(req.req_id));
            continue;
        }

        let Some(blob) = shared.bku2_blobs.get(&item.hash) else {
            let missing = Frame::BlobData(BlobData {
                req_id: req.req_id,
                hash: item.hash,
                offset: item.offset,
                total_len: 0,
                encoding: 0,
                payload: BlobPayload::Missing,
            });
            let _ = out.enqueue_with_prio(&missing, PRIO_INTERACTIVE, Some(req.req_id));
            continue;
        };

        let total_len = blob.bytes.len() as u64;
        if item.offset > total_len {
            let missing = Frame::BlobData(BlobData {
                req_id: req.req_id,
                hash: item.hash,
                offset: item.offset,
                total_len,
                encoding: 0,
                payload: BlobPayload::Missing,
            });
            let _ = out.enqueue_with_prio(&missing, PRIO_INTERACTIVE, Some(req.req_id));
            continue;
        }
        let rem = total_len - item.offset;
        let slice_len = if item.len == 0 {
            rem
        } else {
            item.len.min(rem)
        };
        served_bytes = served_bytes.saturating_add(slice_len.min(u64::from(u32::MAX)) as u32);

        #[cfg(unix)]
        if (conn.peer_caps & CAP_REGION_FD) != 0
            && slice_len > conn.inline_limit as u64
            && total_len > 0
            && let Ok(region) = blob.get_or_create_region()
            && let Ok(dup_fd) = bku2::duplicate_fd(std::os::fd::AsFd::as_fd(region.as_ref()))
        {
            span.add_flags(FLAG_REGION_FD);
            let frame = Frame::BlobData(BlobData {
                req_id: req.req_id,
                hash: item.hash,
                offset: item.offset,
                total_len,
                encoding: 0,
                payload: BlobPayload::RegionFd {
                    map_len: total_len,
                    slice_offset: item.offset,
                    slice_len,
                },
            });
            let _ = out.enqueue_with_fd(&frame, PRIO_INTERACTIVE, Some(req.req_id), dup_fd);
            continue;
        }

        let start = item.offset as usize;
        let end = start + slice_len as usize;
        let frame = Frame::BlobData(BlobData {
            req_id: req.req_id,
            hash: item.hash,
            offset: item.offset,
            total_len,
            encoding: 0,
            payload: BlobPayload::Inline(blob.bytes[start..end].to_vec()),
        });
        let _ = out.enqueue_with_prio(&frame, delivery_prio, Some(req.req_id));
    }
    span.set_bytes(served_bytes);
}

#[allow(clippy::too_many_arguments)]
fn push_topic_snapshot(
    topic: Topic,
    subject: &str,
    base_rev: u64,
    trace_id: u64,
    conn: &Arc<ConnState>,
    out: &Arc<SharedWriter>,
    shared: &Arc<Shared>,
    tx: &Sender<ActorMsg>,
) -> io::Result<u64> {
    let role = ActorRole::from_u8(shared.last_actor_role.load(Ordering::Acquire))
        .unwrap_or(ActorRole::Animator);

    match topic {
        Topic::Scene => {
            let (reply_tx, reply_rx) = mpsc::channel();
            tx.send(ActorMsg::Bku2(Bku2ActorReq::SampleScene {
                trace_id,
                req_id: 0,
                reply: reply_tx,
            }))
            .map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))?;
            let sample = reply_rx
                .recv()
                .map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))?
                .map_err(io::Error::other)?;
            let body = sample.body.encode()?;
            let sf = conn.authorize_and_pack_state(
                Topic::Scene,
                sample.rev,
                base_rev,
                trace_id,
                role,
                body,
                sample.refs,
                sample.candidate_inlines,
            );
            out.enqueue(&Frame::State(sf))?;
            Ok(sample.rev)
        }
        Topic::AnimTimeline => {
            let (reply_tx, reply_rx) = mpsc::channel();
            tx.send(ActorMsg::Bku2(Bku2ActorReq::SampleTimeline {
                trace_id,
                req_id: 0,
                reply: reply_tx,
            }))
            .map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))?;
            let sample = reply_rx
                .recv()
                .map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))?
                .map_err(io::Error::other)?;
            let body = sample.body.encode()?;
            let sf = conn.authorize_and_pack_state(
                Topic::AnimTimeline,
                sample.rev,
                base_rev,
                trace_id,
                role,
                body,
                sample.refs,
                sample.candidate_inlines,
            );
            out.enqueue(&Frame::State(sf))?;
            Ok(sample.rev)
        }
        Topic::StudioPanel => {
            let ext_id = if subject.is_empty() {
                "baku.humanoid"
            } else {
                subject
            };
            if let Ok((rev, bytes)) = execute_ext_panel(ext_id, &[], trace_id, 0, shared, tx) {
                let sf = conn.authorize_and_pack_state(
                    Topic::StudioPanel,
                    rev,
                    base_rev,
                    trace_id,
                    role,
                    bytes,
                    Vec::new(),
                    Vec::new(),
                );
                out.enqueue(&Frame::State(sf))?;
                return Ok(rev);
            }
            Ok(*shared.scene_revision.lock().unwrap())
        }
        Topic::StudioOverlay => {
            let ext_id = if subject.is_empty() {
                "baku.humanoid"
            } else {
                subject
            };
            if let Ok((rev, bytes)) = execute_ext_overlay(ext_id, &[], trace_id, 0, shared, tx) {
                let sf = conn.authorize_and_pack_state(
                    Topic::StudioOverlay,
                    rev,
                    base_rev,
                    trace_id,
                    role,
                    bytes,
                    Vec::new(),
                    Vec::new(),
                );
                out.enqueue(&Frame::State(sf))?;
                return Ok(rev);
            }
            Ok(*shared.scene_revision.lock().unwrap())
        }
        _ => Ok(*shared.scene_revision.lock().unwrap()),
    }
}

fn subscription_push_loop(
    conn: Arc<ConnState>,
    out: Arc<SharedWriter>,
    shared: Arc<Shared>,
    tx: Sender<ActorMsg>,
) {
    let mut observed_rev = *shared.scene_revision.lock().unwrap();
    while !out.closed.load(Ordering::Acquire)
        && !shared.stopping()
        && !shared.shutdown.load(Ordering::SeqCst)
    {
        let current_rev = {
            let guard = shared.scene_revision.lock().unwrap();
            let (g, _) = shared
                .changed
                .wait_timeout_while(guard, Duration::from_millis(100), |r| *r == observed_rev)
                .unwrap();
            *g
        };
        if out.closed.load(Ordering::Acquire)
            || shared.stopping()
            || shared.shutdown.load(Ordering::SeqCst)
        {
            break;
        }
        if current_rev == observed_rev {
            continue;
        }
        observed_rev = current_rev;

        let due: Vec<(Topic, String, u64)> = {
            let mut subs = conn.subs.lock().unwrap_or_else(|e| e.into_inner());
            let now = Instant::now();
            let mut list = Vec::new();
            for (&topic, sub) in subs.iter_mut() {
                if sub.last_rev >= current_rev {
                    continue;
                }
                if sub.max_hz > 0
                    && let Some(prev_t) = sub.last_push
                {
                    let min_dt = Duration::from_micros(1_000_000 / u64::from(sub.max_hz).max(1));
                    if now.saturating_duration_since(prev_t) < min_dt {
                        continue;
                    }
                }
                let prev_rev = sub.last_rev;
                sub.last_rev = current_rev;
                sub.last_push = Some(now);
                list.push((topic, sub.subject.clone(), prev_rev));
            }
            list
        };
        for (topic, subject, base_rev) in due {
            let _ = push_topic_snapshot(topic, &subject, base_rev, 0, &conn, &out, &shared, &tx);
        }
    }
}

fn is_coalescible_action(a: &Action) -> bool {
    if a.coalesce_key == 0 {
        return false;
    }
    if a.op == ActionOp::DragHandle.as_u16()
        && let Ok(ActionCall::DragHandle { phase, .. }) = ActionCall::decode(a.op, &a.args)
    {
        // Only coalesce intermediate `move` (`phase == 1`), never `start` (`0`) or `end` (`2`)!
        return phase == 1;
    }
    true
}

fn action_worker_loop(
    rx: mpsc::Receiver<Action>,
    conn: Arc<ConnState>,
    out: Arc<SharedWriter>,
    shared: Arc<Shared>,
    tx: Sender<ActorMsg>,
    runtime_root: std::path::PathBuf,
) {
    let mut backlog = std::collections::VecDeque::<Action>::new();
    loop {
        let mut current = match backlog.pop_front() {
            Some(a) => a,
            None => match rx.recv() {
                Ok(a) => a,
                Err(_) => break,
            },
        };
        while let Ok(queued) = rx.try_recv() {
            backlog.push_back(queued);
        }

        // Coalesce superseded queued actions sharing `current.coalesce_key != 0`.
        if is_coalescible_action(&current) {
            let rev = *shared.scene_revision.lock().unwrap();
            let mut idx = 0;
            while idx < backlog.len() {
                if backlog[idx].coalesce_key == current.coalesce_key
                    && is_coalescible_action(&backlog[idx])
                {
                    let superseded_act = current;
                    current = backlog.remove(idx).unwrap();
                    let mut span = SpanGuard::start(
                        kinds::DAEMON_ACTION,
                        superseded_act.trace_id,
                        superseded_act.seq,
                    );
                    span.add_flags(FLAG_COALESCED);
                    span.set_args(u32::from(superseded_act.op), superseded_act.coalesce_key);
                    drop(span);
                    let _ = out.enqueue(&Frame::Reply(Reply::superseded(
                        superseded_act.seq,
                        superseded_act.trace_id,
                        rev,
                    )));
                } else {
                    idx += 1;
                }
            }
        }

        let reply = execute_action(&current, &conn, &out, &shared, &tx, &runtime_root);
        if reply.seq == 0 && current.seq != 0 {
            continue;
        }
        conn.acked_seq.fetch_max(current.seq, Ordering::AcqRel);
        if out.enqueue(&Frame::Reply(reply)).is_err() {
            break;
        }
    }
}

fn execute_action(
    action: &Action,
    conn: &Arc<ConnState>,
    out: &Arc<SharedWriter>,
    shared: &Arc<Shared>,
    tx: &Sender<ActorMsg>,
    runtime_root: &std::path::Path,
) -> Reply {
    let cur_rev = || *shared.scene_revision.lock().unwrap();

    if conn
        .cancelled_reqs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&action.seq)
    {
        return Reply::cancelled(action.seq, action.trace_id, cur_rev());
    }

    if let Some(idem_key) = action.idempotency_key {
        let guard = conn.idempotency.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, prev_reply)) = guard.iter().find(|(k, _)| *k == idem_key) {
            let mut cached = prev_reply.clone();
            cached.seq = action.seq;
            cached.trace_id = action.trace_id;
            return cached;
        }
    }

    let mut action_span = SpanGuard::start(kinds::DAEMON_ACTION, action.trace_id, action.seq);
    action_span.set_args(u32::from(action.op), action.coalesce_key);

    let call = match ActionCall::decode(action.op, &action.args) {
        Ok(c) => c,
        Err(e) => {
            action_span.add_flags(FLAG_ERROR);
            return Reply::err(
                action.seq,
                action.trace_id,
                cur_rev(),
                "INVALID_ARGS",
                e.to_string(),
            );
        }
    };

    let _inflight = if call.op().requires_control() {
        match InFlight::new(shared) {
            Ok(g) => {
                shared.claim("bku2.action");
                Some(g)
            }
            Err(err) => {
                action_span.add_flags(FLAG_ERROR);
                return Reply::err(
                    action.seq,
                    action.trace_id,
                    cur_rev(),
                    err.code.as_str(),
                    err.message,
                );
            }
        }
    } else {
        None
    };

    let reply = match call {
        ActionCall::SetFrame { frame } => {
            action_span.set_label("set_frame");
            let (r_tx, r_rx) = mpsc::channel();
            if tx
                .send(ActorMsg::Bku2(Bku2ActorReq::SetFrame {
                    frame,
                    reply: r_tx,
                }))
                .is_err()
            {
                Reply::err(
                    action.seq,
                    action.trace_id,
                    cur_rev(),
                    "SESSION_STOPPING",
                    "actor stopped",
                )
            } else {
                match r_rx.recv() {
                    Ok(Ok(rev)) => Reply::ok(action.seq, action.trace_id, rev, None),
                    Ok(Err(e)) => {
                        action_span.add_flags(FLAG_ERROR);
                        Reply::err(
                            action.seq,
                            action.trace_id,
                            cur_rev(),
                            e.code.as_str(),
                            e.message,
                        )
                    }
                    Err(_) => Reply::err(
                        action.seq,
                        action.trace_id,
                        cur_rev(),
                        "SESSION_STOPPING",
                        "actor disconnected",
                    ),
                }
            }
        }
        ActionCall::ExtList => {
            action_span.set_label("ext_list");
            match build_ext_list_bytes() {
                Ok(bytes) => {
                    action_span.set_bytes(bytes.len() as u32);
                    Reply::ok(action.seq, action.trace_id, cur_rev(), Some(bytes))
                }
                Err(e) => {
                    action_span.add_flags(FLAG_ERROR);
                    Reply::err(
                        action.seq,
                        action.trace_id,
                        cur_rev(),
                        "EXT_ERROR",
                        e.to_string(),
                    )
                }
            }
        }
        ActionCall::ExtPanel { ext_id, selection } => {
            action_span.set_label("ext_panel");
            match execute_ext_panel(&ext_id, &selection, action.trace_id, action.seq, shared, tx) {
                Ok((rev, bytes)) => {
                    action_span.set_bytes(bytes.len() as u32);
                    Reply::ok(action.seq, action.trace_id, rev, Some(bytes))
                }
                Err(e) => {
                    action_span.add_flags(FLAG_ERROR);
                    Reply::err(action.seq, action.trace_id, cur_rev(), "EXT_PANEL_ERROR", e)
                }
            }
        }
        ActionCall::ExtOverlay { ext_id, selection } => {
            action_span.set_label("ext_overlay");
            match execute_ext_overlay(&ext_id, &selection, action.trace_id, action.seq, shared, tx)
            {
                Ok((rev, bytes)) => {
                    action_span.set_bytes(bytes.len() as u32);
                    Reply::ok(action.seq, action.trace_id, rev, Some(bytes))
                }
                Err(e) => {
                    action_span.add_flags(FLAG_ERROR);
                    Reply::err(
                        action.seq,
                        action.trace_id,
                        cur_rev(),
                        "EXT_OVERLAY_ERROR",
                        e,
                    )
                }
            }
        }
        ActionCall::ExtInvoke {
            ext_id,
            operation,
            input,
        } => {
            action_span.set_label(&operation);
            let is_clip_select = operation == "clip_select" || operation.ends_with(".clip_select");
            if is_clip_select
                && let BinVal::Map(ref m) = input
                && let Some(BinVal::Str(clip_name)) = m.get("clip")
            {
                let actor_name = match m.get("actor") {
                    Some(BinVal::Str(a)) => a.clone(),
                    _ => String::new(),
                };
                if let Ok(sample) = run_clip_select_fast(
                    &actor_name,
                    clip_name,
                    action.trace_id,
                    action.seq,
                    conn,
                    out,
                    tx,
                ) {
                    let out_val = BinVal::Map(BTreeMap::from([
                        ("ok".into(), BinVal::Bool(true)),
                        ("active_clip".into(), BinVal::Str(clip_name.clone())),
                    ]));
                    let bytes = binary::encode_binval(&out_val).ok();
                    return finalize_idempotency(
                        action,
                        conn,
                        Reply::ok(action.seq, action.trace_id, sample.rev, bytes),
                    );
                }
            }
            match execute_ext_invoke(
                &ext_id,
                &operation,
                input,
                action.trace_id,
                action.seq,
                shared,
                tx,
            ) {
                Ok((rev, val_bytes)) => {
                    action_span.set_bytes(val_bytes.len() as u32);
                    Reply::ok(action.seq, action.trace_id, rev, Some(val_bytes))
                }
                Err(e) => {
                    action_span.add_flags(FLAG_ERROR);
                    Reply::err(
                        action.seq,
                        action.trace_id,
                        cur_rev(),
                        "EXT_INVOKE_ERROR",
                        e,
                    )
                }
            }
        }
        ActionCall::DragHandle {
            ext_id: _,
            handle_id,
            phase,
            mode,
            pos,
            rot,
        } => {
            action_span.set_label("drag_handle");
            let (r_tx, r_rx) = mpsc::channel();
            if tx
                .send(ActorMsg::Bku2(Bku2ActorReq::DragHandle {
                    handle_id,
                    phase,
                    mode,
                    pos,
                    rot,
                    trace_id: action.trace_id,
                    seq: action.seq,
                    reply: r_tx,
                }))
                .is_err()
            {
                Reply::err(
                    action.seq,
                    action.trace_id,
                    cur_rev(),
                    "SESSION_STOPPING",
                    "actor stopped",
                )
            } else {
                match r_rx.recv() {
                    Ok(Ok(sample)) => {
                        if let Ok(pose_bytes) = sample.data.encode(sample.meta.bone_count) {
                            let eph_seq = conn.ephemeral_seq.fetch_add(1, Ordering::Relaxed);
                            let eph = Frame::Ephemeral(Ephemeral {
                                topic: Topic::StudioOverlay,
                                key: 1,
                                seq: eph_seq,
                                acked_seq: action.seq,
                                trace_id: action.trace_id,
                                kind: EphemeralKind::LiveBonePose,
                                meta: sample.meta.to_bytes().to_vec(),
                                payload: EphemeralPayload::Inline(pose_bytes),
                            });
                            let _ = out.enqueue_with_prio(&eph, PRIO_INTERACTIVE, None);
                        }
                        if phase == 2 {
                            // Enqueue Reply immediately so mouse-up acks in < 1 ms, then commit single-pass keyframe batch in FIFO order!
                            let immediate = finalize_idempotency(
                                action,
                                conn,
                                Reply::ok(action.seq, action.trace_id, sample.rev, None),
                            );
                            conn.acked_seq.fetch_max(action.seq, Ordering::AcqRel);
                            drop(action_span);
                            let _ = out.enqueue(&Frame::Reply(immediate.clone()));
                            let (c_tx, c_rx) = mpsc::channel();
                            if tx
                                .send(ActorMsg::Bku2(Bku2ActorReq::CommitDragEnd {
                                    trace_id: action.trace_id,
                                    seq: action.seq,
                                    reply: c_tx,
                                }))
                                .is_ok()
                                && let Ok(Ok(tl)) = c_rx.recv()
                            {
                                mark_sub_rev(conn, Topic::AnimTimeline, tl.rev);
                                if let Ok(body_bytes) = tl.body.encode() {
                                    let sf = conn.authorize_and_pack_state(
                                        Topic::AnimTimeline,
                                        tl.rev,
                                        tl.rev.saturating_sub(1),
                                        action.trace_id,
                                        ActorRole::Animator,
                                        body_bytes,
                                        tl.refs,
                                        tl.candidate_inlines,
                                    );
                                    let _ = out.enqueue(&Frame::State(sf));
                                }
                            }
                            return Reply::superseded(0, 0, 0);
                        }
                        let _ = sample.committed_timeline;
                        Reply::ok(action.seq, action.trace_id, sample.rev, None)
                    }
                    Ok(Err(err)) => {
                        action_span.add_flags(FLAG_ERROR);
                        Reply::err(action.seq, action.trace_id, cur_rev(), "IK_ERROR", err)
                    }
                    Err(_) => Reply::err(
                        action.seq,
                        action.trace_id,
                        cur_rev(),
                        "SESSION_STOPPING",
                        "actor disconnected",
                    ),
                }
            }
        }
        ActionCall::ClipSelect {
            ext_id: _,
            actor,
            clip,
        } => {
            action_span.set_label("clip_select");
            match run_clip_select_fast(&actor, &clip, action.trace_id, action.seq, conn, out, tx) {
                Ok(sample) => Reply::ok(action.seq, action.trace_id, sample.rev, None),
                Err(err) => {
                    action_span.add_flags(FLAG_ERROR);
                    Reply::err(
                        action.seq,
                        action.trace_id,
                        cur_rev(),
                        "CLIP_SELECT_ERROR",
                        err,
                    )
                }
            }
        }
        ActionCall::AnimKeysList { .. } => {
            action_span.set_label("anim_keys_list");
            let (r_tx, r_rx) = mpsc::channel();
            if tx
                .send(ActorMsg::Bku2(Bku2ActorReq::SampleTimeline {
                    trace_id: action.trace_id,
                    req_id: action.seq,
                    reply: r_tx,
                }))
                .is_err()
            {
                Reply::err(
                    action.seq,
                    action.trace_id,
                    cur_rev(),
                    "SESSION_STOPPING",
                    "actor stopped",
                )
            } else {
                match r_rx.recv() {
                    Ok(Ok(sample)) => {
                        {
                            let mut auth = conn
                                .authorized_refs
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            for r in &sample.refs {
                                auth.insert(r.hash);
                            }
                        }
                        match sample.body.encode() {
                            Ok(bytes) => {
                                action_span.set_bytes(bytes.len() as u32);
                                Reply::ok(action.seq, action.trace_id, sample.rev, Some(bytes))
                            }
                            Err(e) => Reply::err(
                                action.seq,
                                action.trace_id,
                                sample.rev,
                                "ENCODE_ERROR",
                                e.to_string(),
                            ),
                        }
                    }
                    Ok(Err(e)) => {
                        action_span.add_flags(FLAG_ERROR);
                        Reply::err(action.seq, action.trace_id, cur_rev(), "TIMELINE_ERROR", e)
                    }
                    Err(_) => Reply::err(
                        action.seq,
                        action.trace_id,
                        cur_rev(),
                        "SESSION_STOPPING",
                        "actor disconnected",
                    ),
                }
            }
        }
        ActionCall::AnimKeysEdit { operation, input } => {
            action_span.set_label("anim_keys_edit");
            if !session_rpc::BKU2_ANIM_EDIT_OPS.contains(&operation.as_str()) {
                action_span.add_flags(FLAG_ERROR);
                Reply::err(
                    action.seq,
                    action.trace_id,
                    cur_rev(),
                    "INVALID_OP",
                    format!("unknown anim.keys.edit operation '{operation}'"),
                )
            } else {
                let (r_tx, r_rx) = mpsc::channel();
                let params = input.into_input();
                if tx
                    .send(ActorMsg::Bku2(Bku2ActorReq::AnimKeysEdit {
                        operation,
                        params,
                        trace_id: action.trace_id,
                        seq: action.seq,
                        reply: r_tx,
                    }))
                    .is_err()
                {
                    Reply::err(
                        action.seq,
                        action.trace_id,
                        cur_rev(),
                        "SESSION_STOPPING",
                        "actor stopped",
                    )
                } else {
                    match r_rx.recv() {
                        Ok(Ok((rev, out_bin, tl))) => {
                            mark_sub_rev(conn, Topic::AnimTimeline, rev);
                            if conn
                                .subs
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .contains_key(&Topic::AnimTimeline)
                                && let Ok(tl_bytes) = tl.body.encode()
                            {
                                let sf = conn.authorize_and_pack_state(
                                    Topic::AnimTimeline,
                                    rev,
                                    rev.saturating_sub(1),
                                    action.trace_id,
                                    ActorRole::Animator,
                                    tl_bytes,
                                    tl.refs,
                                    tl.candidate_inlines,
                                );
                                let _ = out.enqueue(&Frame::State(sf));
                            }
                            match binary::encode_binval(&out_bin) {
                                Ok(bytes) => {
                                    Reply::ok(action.seq, action.trace_id, rev, Some(bytes))
                                }
                                Err(e) => Reply::err(
                                    action.seq,
                                    action.trace_id,
                                    rev,
                                    "ENCODE_ERROR",
                                    e.to_string(),
                                ),
                            }
                        }
                        Ok(Err(e)) => {
                            action_span.add_flags(FLAG_ERROR);
                            Reply::err(
                                action.seq,
                                action.trace_id,
                                cur_rev(),
                                e.code.as_str(),
                                e.message,
                            )
                        }
                        Err(_) => Reply::err(
                            action.seq,
                            action.trace_id,
                            cur_rev(),
                            "SESSION_STOPPING",
                            "actor disconnected",
                        ),
                    }
                }
            }
        }
        ActionCall::SceneLint {
            include_static,
            top,
            rig,
        } => {
            action_span.set_label("scene_lint");
            let (r_tx, r_rx) = mpsc::channel();
            if tx
                .send(ActorMsg::Bku2(Bku2ActorReq::SceneLint {
                    include_static,
                    top,
                    rig,
                    reply: r_tx,
                }))
                .is_err()
            {
                Reply::err(
                    action.seq,
                    action.trace_id,
                    cur_rev(),
                    "SESSION_STOPPING",
                    "actor stopped",
                )
            } else {
                match r_rx.recv() {
                    Ok(Ok((rev, bytes))) => {
                        action_span.set_bytes(bytes.len() as u32);
                        Reply::ok(action.seq, action.trace_id, rev, Some(bytes))
                    }
                    Ok(Err(e)) => {
                        action_span.add_flags(FLAG_ERROR);
                        Reply::err(
                            action.seq,
                            action.trace_id,
                            cur_rev(),
                            e.code.as_str(),
                            e.message,
                        )
                    }
                    Err(_) => Reply::err(
                        action.seq,
                        action.trace_id,
                        cur_rev(),
                        "SESSION_STOPPING",
                        "actor disconnected",
                    ),
                }
            }
        }
        ActionCall::CyclesPreview {
            width,
            height,
            max_spp,
            camera,
        } => {
            action_span.set_label("cycles_preview");
            let (r_tx, r_rx) = mpsc::channel();
            if tx
                .send(ActorMsg::Bku2(Bku2ActorReq::CyclesPreview {
                    width,
                    height,
                    max_spp,
                    camera,
                    trace_id: action.trace_id,
                    seq: action.seq,
                    reply: r_tx,
                }))
                .is_err()
            {
                Reply::err(
                    action.seq,
                    action.trace_id,
                    cur_rev(),
                    "SESSION_STOPPING",
                    "actor stopped",
                )
            } else {
                match r_rx.recv() {
                    Ok(Ok(PreviewRgbaSample {
                        rev,
                        width: out_w,
                        height: out_h,
                        rgba,
                    })) => {
                        let qoi = ba_ui_rpc::qoi::encode_rgba8(out_w, out_h, &rgba, 0)
                            .map_err(|e| e.to_string());
                        match qoi {
                            Ok(qoi_bytes) => {
                                emit_cycles_ephemeral(
                                    conn,
                                    out,
                                    action.seq,
                                    action.trace_id,
                                    out_w,
                                    out_h,
                                    max_spp,
                                    &rgba,
                                    &qoi_bytes,
                                    &mut action_span,
                                );
                                let mut val = Vec::with_capacity(1 + qoi_bytes.len());
                                val.push(bku2::ENCODING_QOI); // lossless QOI (zero PNG on BKU2!)
                                val.extend_from_slice(&qoi_bytes);
                                action_span.set_bytes(val.len() as u32);
                                Reply::ok(action.seq, action.trace_id, rev, Some(val))
                            }
                            Err(err) => {
                                action_span.add_flags(FLAG_ERROR);
                                Reply::err(
                                    action.seq,
                                    action.trace_id,
                                    cur_rev(),
                                    "QOI_ENCODE_ERROR",
                                    err,
                                )
                            }
                        }
                    }
                    Ok(Err(err)) => {
                        action_span.add_flags(FLAG_ERROR);
                        Reply::err(action.seq, action.trace_id, cur_rev(), "PREVIEW_ERROR", err)
                    }
                    Err(_) => Reply::err(
                        action.seq,
                        action.trace_id,
                        cur_rev(),
                        "SESSION_STOPPING",
                        "actor disconnected",
                    ),
                }
            }
        }
        ActionCall::PerfDump => {
            action_span.set_label("perf_dump");
            // Drop action_span BEFORE flushing so THIS action span and all prior spans are captured in `.bperf`!
            drop(action_span);
            return match perf_ring::global().flush(FlushTrigger::Explicit) {
                Ok(Some(path)) => Reply::ok(
                    action.seq,
                    action.trace_id,
                    cur_rev(),
                    Some(path.to_string_lossy().into_owned().into_bytes()),
                ),
                Ok(None) => Reply::ok(action.seq, action.trace_id, cur_rev(), Some(Vec::new())),
                Err(e) => Reply::err(
                    action.seq,
                    action.trace_id,
                    cur_rev(),
                    "PERF_FLUSH_ERROR",
                    e.to_string(),
                ),
            };
        }
        ActionCall::SessionList => {
            action_span.set_label("session_list");
            match ba_supervisor::logical::list(runtime_root)
                .map_err(io::Error::other)
                .and_then(|v| binary::from_header(&v)?.encode_body())
            {
                Ok(bytes) => {
                    action_span.set_bytes(bytes.len() as u32);
                    Reply::ok(action.seq, action.trace_id, cur_rev(), Some(bytes))
                }
                Err(e) => {
                    action_span.add_flags(FLAG_ERROR);
                    Reply::err(
                        action.seq,
                        action.trace_id,
                        cur_rev(),
                        "LIST_ERROR",
                        e.to_string(),
                    )
                }
            }
        }
        ActionCall::ExtV2List
        | ActionCall::ExtStateGet { .. }
        | ActionCall::ExtStateSet { .. }
        | ActionCall::ExtOpCall { .. }
        | ActionCall::ExtPanelV2 { .. }
        | ActionCall::ExtOverlayV2 { .. } => {
            action_span.set_label("ext_v2");
            let op = match call {
                ActionCall::ExtV2List => super::bku2_ext::ExtV2Rpc::List,
                ActionCall::ExtStateGet { entity, slot_id } => {
                    super::bku2_ext::ExtV2Rpc::StateGet { entity, slot_id }
                }
                ActionCall::ExtStateSet {
                    entity,
                    slot_id,
                    bytes,
                } => super::bku2_ext::ExtV2Rpc::StateSet {
                    entity,
                    slot_id,
                    bytes,
                    ephemeral: false,
                },
                ActionCall::ExtOpCall { op_name, req } => {
                    super::bku2_ext::ExtV2Rpc::OpCall { op_name, req }
                }
                ActionCall::ExtPanelV2 { panel_id, entity } => {
                    super::bku2_ext::ExtV2Rpc::PanelV2 { panel_id, entity }
                }
                ActionCall::ExtOverlayV2 {
                    overlay_id,
                    entity,
                    frame,
                    event,
                } => super::bku2_ext::ExtV2Rpc::OverlayV2 {
                    overlay_id,
                    entity,
                    frame,
                    event,
                },
                _ => unreachable!(),
            };
            let (rtx, rrx) = mpsc::channel();
            if tx.send(ActorMsg::ExtV2 { op, reply: rtx }).is_err() {
                action_span.add_flags(FLAG_ERROR);
                Reply::err(
                    action.seq,
                    action.trace_id,
                    cur_rev(),
                    "DAEMON_STOPPING",
                    "daemon actor closed",
                )
            } else {
                match rrx.recv() {
                    Ok(Ok(rep)) => {
                        if let Some(entry) = rep.state_broadcast {
                            super::bku2_ext::broadcast_ext_state(shared, rep.rev, entry);
                        }
                        action_span.set_bytes(rep.value.len() as u32);
                        Reply::ok(action.seq, action.trace_id, rep.rev, Some(rep.value))
                    }
                    Ok(Err((code, msg))) => {
                        action_span.add_flags(FLAG_ERROR);
                        Reply::err(action.seq, action.trace_id, cur_rev(), code, msg)
                    }
                    Err(_) => {
                        action_span.add_flags(FLAG_ERROR);
                        Reply::err(
                            action.seq,
                            action.trace_id,
                            cur_rev(),
                            "INTERNAL_ERROR",
                            "actor dropped reply",
                        )
                    }
                }
            }
        }
    };

    drop(action_span);
    finalize_idempotency(action, conn, reply)
}

fn handle_client_ext_ephemeral(
    ep: Ephemeral,
    shared: &Arc<Shared>,
    tx: &Sender<ActorMsg>,
) {
    let EphemeralPayload::Inline(data) = ep.payload else {
        return;
    };
    let op = match ep.kind {
        EphemeralKind::ExtState => {
            let Ok((entity, slot_id)) = bku2::decode_ephem_ext_state_meta(&ep.meta) else {
                return;
            };
            super::bku2_ext::ExtV2Rpc::StateSet {
                entity,
                slot_id,
                bytes: data,
                ephemeral: true,
            }
        }
        EphemeralKind::ExtOverlay => {
            let Ok((overlay_id, entity)) = bku2::decode_ephem_ext_state_meta(&ep.meta) else {
                return;
            };
            super::bku2_ext::ExtV2Rpc::OverlayV2 {
                overlay_id,
                entity,
                frame: 0.0,
                event: data,
            }
        }
        _ => return,
    };
    let (rtx, rrx) = mpsc::channel();
    if tx.send(ActorMsg::ExtV2 { op, reply: rtx }).is_ok()
        && let Ok(Ok(rep)) = rrx.recv()
        && let Some(entry) = rep.state_broadcast
    {
        super::bku2_ext::broadcast_ext_state(shared, rep.rev, entry);
    }
}

fn finalize_idempotency(action: &Action, conn: &ConnState, reply: Reply) -> Reply {
    if let Some(idem_key) = action.idempotency_key {
        let mut guard = conn.idempotency.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= 128 {
            guard.remove(0);
        }
        guard.push((idem_key, reply.clone()));
    }
    reply
}

fn mark_sub_rev(conn: &ConnState, topic: Topic, rev: u64) {
    let mut subs = conn.subs.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(sub) = subs.get_mut(&topic) {
        sub.last_rev = sub.last_rev.max(rev);
        sub.last_push = Some(Instant::now());
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_cycles_ephemeral(
    conn: &ConnState,
    out: &SharedWriter,
    acked_seq: u64,
    trace_id: u64,
    width: u32,
    height: u32,
    spp: u16,
    #[cfg_attr(not(unix), allow(unused_variables))] rgba: &[u8],
    qoi: &[u8],
    #[cfg_attr(not(unix), allow(unused_variables))] span: &mut SpanGuard,
) {
    let eph_seq = conn.ephemeral_seq.fetch_add(1, Ordering::Relaxed);

    #[cfg(unix)]
    if (conn.peer_caps & CAP_POOL_SLOT) != 0 && !rgba.is_empty() {
        let mut ring = conn.pool_ring.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(acq) = ring.try_acquire(rgba.len() as u32) {
            let mut slots = conn.shm_slots.lock().unwrap_or_else(|e| e.into_inner());
            let idx = usize::from(acq.slot);
            let need_alloc = slots[idx].as_ref().is_none_or(|s| s.capacity < rgba.len());
            let first_bind = acq.first_bind || need_alloc;
            if need_alloc
                && let Ok(shm) = ShmSlot::allocate(rgba.len().next_power_of_two().max(65_536))
            {
                slots[idx] = Some(shm);
            }
            if let Some(ref mut shm) = slots[idx]
                && shm.capacity >= rgba.len()
            {
                shm.mmap[..rgba.len()].copy_from_slice(rgba);
                let _ = shm.mmap.flush();
                let raw_meta = bku2::CyclesProgressiveMeta {
                    spp,
                    max_spp: spp,
                    width,
                    height,
                    format: bku2::RASTER_FMT_RAW_RGBA8,
                };
                let frame = Frame::Ephemeral(Ephemeral {
                    topic: Topic::CyclesLive,
                    key: 0,
                    seq: eph_seq,
                    acked_seq,
                    trace_id,
                    kind: EphemeralKind::CyclesProgressive,
                    meta: raw_meta.to_bytes().to_vec(),
                    payload: EphemeralPayload::PoolSlot {
                        pool: acq.pool,
                        slot: acq.slot,
                        generation: acq.generation,
                        byte_len: acq.byte_len,
                    },
                });
                span.add_flags(FLAG_POOL_SLOT);
                if first_bind {
                    if let Ok(fd) = bku2::duplicate_fd(std::os::fd::AsFd::as_fd(&shm.read_file)) {
                        let _ = out.enqueue_with_fd(&frame, PRIO_OUTPUT, None, fd);
                        return;
                    }
                } else {
                    let _ = out.enqueue_with_prio(&frame, PRIO_OUTPUT, None);
                    return;
                }
            }
            let _ = ring.release(acq.pool, acq.slot, acq.generation);
        }
    }

    let qoi_meta = bku2::CyclesProgressiveMeta {
        spp,
        max_spp: spp,
        width,
        height,
        format: bku2::RASTER_FMT_QOI,
    };
    let frame = Frame::Ephemeral(Ephemeral {
        topic: Topic::CyclesLive,
        key: 0,
        seq: eph_seq,
        acked_seq,
        trace_id,
        kind: EphemeralKind::CyclesProgressive,
        meta: qoi_meta.to_bytes().to_vec(),
        payload: EphemeralPayload::Inline(qoi.to_vec()),
    });
    let _ = out.enqueue_with_prio(&frame, PRIO_OUTPUT, None);
}

fn run_clip_select_fast(
    actor: &str,
    clip: &str,
    trace_id: u64,
    seq: u64,
    conn: &Arc<ConnState>,
    out: &Arc<SharedWriter>,
    tx: &Sender<ActorMsg>,
) -> Result<Bku2TimelineSample, String> {
    let (r_tx, r_rx) = mpsc::channel();
    tx.send(ActorMsg::Bku2(Bku2ActorReq::ClipSelect {
        actor: actor.to_owned(),
        clip: clip.to_owned(),
        trace_id,
        seq,
        reply: r_tx,
    }))
    .map_err(|_| "actor stopped".to_owned())?;
    let sample = r_rx.recv().map_err(|_| "actor disconnected".to_owned())??;

    mark_sub_rev(conn, Topic::AnimTimeline, sample.rev);
    let body_bytes = sample.body.encode().map_err(|e| e.to_string())?;
    let sf = conn.authorize_and_pack_state(
        Topic::AnimTimeline,
        sample.rev,
        sample.rev.saturating_sub(1),
        trace_id,
        ActorRole::Animator,
        body_bytes,
        sample.refs.clone(),
        sample.candidate_inlines.clone(),
    );
    out.enqueue(&Frame::State(sf)).map_err(|e| e.to_string())?;
    Ok(sample)
}

fn build_ext_list_bytes() -> io::Result<Vec<u8>> {
    let project = session_rpc::resolve_extensions_project(None);
    let registry = session_rpc::cached_registry(project)?;
    let mut items = Vec::new();
    for m in registry.manifests().map_err(io::Error::other)? {
        let mut item = json!({
            "id": m.id,
            "version": m.version,
            "summary": m.summary,
            "operations": m.operations.keys().collect::<Vec<_>>(),
        });
        if let Some(spec) = m.panel {
            item["panel"] = json!(spec);
        }
        items.push(item);
    }
    binary::from_header(&json!({"extensions": items}))?.encode_body()
}

fn execute_ext_panel(
    ext_id: &str,
    selection: &[String],
    trace_id: u64,
    seq: u64,
    shared: &Shared,
    tx: &Sender<ActorMsg>,
) -> Result<(u64, Vec<u8>), String> {
    let mut span = SpanGuard::start(kinds::DAEMON_EXT_PANEL, trace_id, seq);
    span.set_label(ext_id);

    let project = session_rpc::resolve_extensions_project(None);
    let registry = session_rpc::cached_registry(project.clone()).map_err(|e| e.to_string())?;
    let spec = registry
        .panel(ext_id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "no enabled panel".to_owned())?;
    let selector = registry
        .selector(ext_id, Some(&spec.state_op))
        .map_err(|e| e.to_string())?;
    let op = registry.resolve(&selector).map_err(|e| e.to_string())?;
    let mut input = json!({"selection": selection});
    if op.schema["additionalProperties"] == false
        && op.schema["properties"].get("selection").is_none()
    {
        input = json!({});
    }
    op.validate_input(&input).map_err(|e| e.to_string())?;

    if ext_id == "baku.humanoid" {
        let has_character_tab = ["character_preset", "face", "skin", "hair", "dress"]
            .iter()
            .all(|op_name| spec.actions.iter().any(|a| a == op_name));
        let (r_tx, r_rx) = mpsc::channel();
        if tx
            .send(ActorMsg::Bku2(Bku2ActorReq::NativeStudioPanel {
                selection: selection.to_vec(),
                has_character_tab,
                reply: r_tx,
            }))
            .is_ok()
            && let Ok(Ok((rev, result))) = r_rx.recv()
            && ba_ext::validate_panel(&spec, &result).is_ok()
            && let Ok(bytes) = binary::from_header(&result).and_then(|r| r.encode_body())
        {
            span.set_bytes(bytes.len() as u32);
            return Ok((rev, bytes));
        }
    }

    let (result, rev) = dispatch_ext_script(project, &selector, input, true, shared, tx)?;
    ba_ext::validate_panel(&spec, &result).map_err(|e| e.to_string())?;
    let bytes = binary::from_header(&result)
        .and_then(|r| r.encode_body())
        .map_err(|e| e.to_string())?;
    span.set_bytes(bytes.len() as u32);
    Ok((rev, bytes))
}

fn execute_ext_overlay(
    ext_id: &str,
    selection: &[String],
    trace_id: u64,
    seq: u64,
    shared: &Shared,
    tx: &Sender<ActorMsg>,
) -> Result<(u64, Vec<u8>), String> {
    let mut span = SpanGuard::start(kinds::DAEMON_EXT_OVERLAY, trace_id, seq);
    span.set_label(ext_id);

    // Native humanoid rig overlay fast path (~0.08 ms vs 16s of JS RNA proxy calls).
    if ext_id == "baku.humanoid" {
        let (r_tx, r_rx) = mpsc::channel();
        if tx
            .send(ActorMsg::Bku2(Bku2ActorReq::NativeOverlay {
                selection: selection.to_vec(),
                reply: r_tx,
            }))
            .is_ok()
            && let Ok(Ok((rev, bytes))) = r_rx.recv()
        {
            span.set_bytes(bytes.len() as u32);
            return Ok((rev, bytes));
        }
    }

    let project = session_rpc::resolve_extensions_project(None);
    if let Ok(registry) = session_rpc::cached_registry(project.clone())
        && let Ok(Some(spec)) = registry.panel(ext_id)
        && let Some(ref overlay_op) = spec.overlay_op
    {
        let selector = registry
            .selector(ext_id, Some(overlay_op))
            .map_err(|e| e.to_string())?;
        let op = registry.resolve(&selector).map_err(|e| e.to_string())?;
        let mut input = json!({"selection": selection});
        if op.schema["additionalProperties"] == false
            && op.schema["properties"].get("selection").is_none()
        {
            input = json!({});
        }
        op.validate_input(&input).map_err(|e| e.to_string())?;
        let (result, rev) = dispatch_ext_script(project, &selector, input, true, shared, tx)?;
        ba_ext::validate_overlay(&result).map_err(|e| e.to_string())?;
        let bytes = binary::from_header(&result)
            .and_then(|r| r.encode_body())
            .map_err(|e| e.to_string())?;
        span.set_bytes(bytes.len() as u32);
        return Ok((rev, bytes));
    }

    let (r_tx, r_rx) = mpsc::channel();
    tx.send(ActorMsg::Bku2(Bku2ActorReq::NativeOverlay {
        selection: selection.to_vec(),
        reply: r_tx,
    }))
    .map_err(|_| "actor stopped".to_owned())?;
    let (rev, bytes) = r_rx.recv().map_err(|_| "actor disconnected".to_owned())??;
    span.set_bytes(bytes.len() as u32);
    Ok((rev, bytes))
}

fn execute_ext_invoke(
    ext_id: &str,
    operation: &str,
    input: BinVal,
    trace_id: u64,
    seq: u64,
    shared: &Shared,
    tx: &Sender<ActorMsg>,
) -> Result<(u64, Vec<u8>), String> {
    let mut span = SpanGuard::start(kinds::DAEMON_EXT_INVOKE, trace_id, seq);
    span.set_label(operation);

    let project = session_rpc::resolve_extensions_project(None);
    let registry = session_rpc::cached_registry(project.clone()).map_err(|e| e.to_string())?;
    let selector = registry
        .selector(ext_id, Some(operation))
        .map_err(|e| e.to_string())?;
    let op = registry.resolve(&selector).map_err(|e| e.to_string())?;
    let json_input = input.into_input();
    if !(op.has_brief_adapter && json_input["brief"].is_string()) {
        op.validate_input(&json_input).map_err(|e| e.to_string())?;
    }
    shared
        .last_actor_role
        .store(ActorRole::Animator.as_u8(), Ordering::Release);
    let (result, rev) = dispatch_ext_script(project, &selector, json_input, false, shared, tx)?;
    let bin = json_to_binval(&result).map_err(|e| e.to_string())?;
    let bytes = binary::encode_binval(&bin).map_err(|e| e.to_string())?;
    span.set_bytes(bytes.len() as u32);
    Ok((rev, bytes))
}

fn dispatch_ext_script(
    project: Option<std::path::PathBuf>,
    selector: &str,
    input: Value,
    read_only: bool,
    shared: &Shared,
    tx: &Sender<ActorMsg>,
) -> Result<(Value, u64), String> {
    let mut script = Request::new(
        "script.run",
        json!({
            "code": "return (await ba.extensions.use(params)).output;",
            "params": {"module": selector, "input": input},
            "atomic": true,
            "rollback": read_only,
            "max_result_mb": 1,
        }),
    );
    script.extensions = project.map(|p| p.to_string_lossy().into_owned());
    let admitted = admit(&script)
        .map_err(|e| e.to_string())?
        .inline_script_result();
    let work = if read_only {
        Work::Panel(admitted)
    } else {
        Work::Invoke(admitted)
    };
    let (reply_tx, reply_rx) = mpsc::channel();
    let gone = Arc::new(AtomicBool::new(false));
    {
        let _gate = shared.job_gate.lock().unwrap_or_else(|e| e.into_inner());
        if shared.stopping() || shared.parking() {
            return Err("session stopping or parking".into());
        }
        tx.send(ActorMsg::Dispatch {
            req: Box::new(script),
            work,
            reply: reply_tx,
            gone,
            scene_replace: false,
        })
        .map_err(|_| "actor stopped".to_owned())?;
    }
    let resp = reply_rx
        .recv()
        .map_err(|_| "actor disconnected".to_owned())?;
    if let Some(err) = resp.error {
        return Err(err.message);
    }
    let mut receipt = resp.result.ok_or("missing extension result")?;
    let rev = receipt["scene_revision"]
        .as_u64()
        .unwrap_or_else(|| *shared.scene_revision.lock().unwrap());
    Ok((receipt["result"].take(), rev))
}

#[allow(dead_code)]
fn _keep_peer_closed_import(s: &Stream) -> bool {
    peer_closed(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jobs::JobQueue;
    use crate::server::UiSubscriberGuard;

    #[test]
    fn ui_subscriber_guard_blocks_idle_gate_and_releases_on_drop() {
        let queue = Arc::new(JobQueue::new(16));
        let shared = Shared::new(
            "ui-sub-test".to_owned(),
            queue,
            "5.3.0".to_owned(),
            false,
            None,
            None,
        );
        {
            let _sub = UiSubscriberGuard::new(&shared);
            assert_eq!(shared.ui_subscribers.load(Ordering::SeqCst), 1);
            assert!(
                !shared.begin_park(),
                "park must be blocked while UI is connected"
            );
            assert!(
                !shared.begin_idle_exit(),
                "idle exit must be blocked while UI is connected"
            );
        }
        assert_eq!(shared.ui_subscribers.load(Ordering::SeqCst), 0);
        assert!(shared.begin_park(), "park must succeed once UI disconnects");
        shared.abort_park();
    }

    #[test]
    fn resolve_real_action_filters_nonexistent_clips_and_keeps_real_ones() {
        let real = vec![
            RealRigAction {
                name: "idle-breathe".to_owned(),
                length: 120,
                key_frames: vec![1, 60, 120],
            },
            RealRigAction {
                name: "walk-cycle".to_owned(),
                length: 120,
                key_frames: vec![1, 30, 60, 90, 120],
            },
        ];
        assert!(
            resolve_real_action_for_clip("idle-breathe", "Hero", "Hero.Rig", None, &real).is_some()
        );
        assert!(
            resolve_real_action_for_clip("walk-cycle", "Hero", "Hero.Rig", None, &real).is_some()
        );
        assert!(
            resolve_real_action_for_clip("missing-fake-clip", "Hero", "Hero.Rig", None, &real)
                .is_none()
        );
    }
}
