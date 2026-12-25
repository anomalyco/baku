//! End-to-end integration tests for `BKU2` priority-muxed binary session protocol over `BSG1` + `.bmot` v1.
#![cfg(feature = "farm")]

mod common;

use anyhow::{Context, Result};
use ba_anim::bmot::BmotClip;
use ba_core::perf_ring::{FLAG_CACHE_HIT, FlushTrigger, kinds, read_bperf_file};
use ba_protocol::transport::Stream;
use ba_supervisor::{DaemonLauncher, SessionManager, farm};
use ba_ui_rpc::binary::{BinVal, Response as BinResponse};
use ba_ui_rpc::bku2::{
    self, ALL_LOCAL_CAPS, ALL_REMOTE_CAPS, ActionCall, AnimTimelineBody, BlobPayload,
    BlobSliceReq, BULK_MAX_CHUNK_LEN, ChunkAssembler, Control, EphemeralKind, EphemeralPayload,
    Frame, FrameKind, GetBlobs, Hello, InboundFrame, Lane, LiveBonePoseData, LiveBonePoseMeta,
    PRIO_BULK, PRIO_CONTROL, PRIO_INTERACTIVE, PriorityScheduler, ReplyStatus, SceneStateBody,
    Topic,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::{Duration, Instant};

fn daemon_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba-daemon")))
}

struct SessionGuard {
    manager: SessionManager,
    name: String,
    root: PathBuf,
}

impl Drop for SessionGuard {
    fn drop(&mut self) {
        let _ = self.manager.stop(&self.name);
        let _ = fs::remove_dir_all(&self.root);
    }
}

struct BrokerGuard(Child);
impl Drop for BrokerGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Bku2TestClient {
    sock: Stream,
    asm: ChunkAssembler,
    sched: PriorityScheduler,
    pub server_hello: Hello,
}

impl Bku2TestClient {
    fn connect_direct(rt: &Path, session_name: &str, caps: u32) -> Result<Self> {
        let (sock, token) = ba_supervisor::session::observe_socket(rt, session_name)?;
        Self::handshake(sock, caps, token.into_bytes())
    }

    fn connect_direct_with_token(
        rt: &Path,
        session_name: &str,
        caps: u32,
        token: &[u8],
    ) -> Result<Self> {
        let (sock, _) = ba_supervisor::session::observe_socket(rt, session_name)?;
        Self::handshake(sock, caps, token.to_vec())
    }

    fn connect_broker(rt: &Path, control: bool, auth_route: &[u8]) -> Result<Self> {
        let path = if control {
            farm::control_path(rt)
        } else {
            farm::watch_path(rt)
        };
        let mut sock = ba_protocol::transport::connect(&path)?;
        let mut cap_path = path.into_os_string();
        cap_path.push(".cap");
        let cap_key = fs::read(cap_path)?;
        sock.write_all(&cap_key)?;
        Self::handshake(sock, ALL_REMOTE_CAPS, auth_route.to_vec())
    }

    fn handshake(mut sock: Stream, caps: u32, auth_cap: Vec<u8>) -> Result<Self> {
        sock.set_read_timeout(Some(Duration::from_secs(15)))?;
        sock.set_write_timeout(Some(Duration::from_secs(15)))?;
        sock.write_all(&bku2::MAGIC)?;
        let mut sched = PriorityScheduler::new();
        sched.enqueue(&Frame::Hello(Hello::new(caps, auth_cap)))?;
        while let Some(ch) = sched.pop_next_chunk()? {
            ch.write_to(&mut sock)?;
        }
        sock.flush()?;

        let mut asm = ChunkAssembler::new();
        let inb = Self::recv_next_raw(&mut sock, &mut asm)?
            .context("connection closed before server BKU2 Hello")?;
        let Frame::Hello(server_hello) = inb.frame else {
            anyhow::bail!("expected server Hello, got {:?}", inb.frame);
        };
        server_hello.validate_version_and_schema()?;
        Ok(Self {
            sock,
            asm,
            sched,
            server_hello,
        })
    }

    fn send(&mut self, frame: &Frame, prio: u8) -> Result<()> {
        self.sched.enqueue_with_prio(frame, prio, None)?;
        while let Some(ch) = self.sched.pop_next_chunk()? {
            ch.write_to(&mut self.sock)?;
        }
        self.sock.flush()?;
        Ok(())
    }

    fn recv_frame(&mut self) -> Result<InboundFrame> {
        Self::recv_next_raw(&mut self.sock, &mut self.asm)?
            .context("unexpected EOF waiting for BKU2 frame")
    }

    fn recv_next_raw(
        #[cfg_attr(unix, allow(unused_mut))] mut sock: &mut Stream,
        asm: &mut ChunkAssembler,
    ) -> Result<Option<InboundFrame>> {
        loop {
            #[cfg(unix)]
            {
                let Some((hdr, payload, fd)) = bku2::recv_chunk_unix(sock)? else {
                    return Ok(None);
                };
                if let Some(inb) = asm.push_chunk(hdr, &payload, fd)? {
                    return Ok(Some(inb));
                }
            }
            #[cfg(not(unix))]
            {
                let Some((hdr, payload)) = bku2::read_chunk_plain(&mut sock)? else {
                    return Ok(None);
                };
                if let Some(inb) = asm.push_chunk(hdr, &payload)? {
                    return Ok(Some(inb));
                }
            }
        }
    }
}

/// Build a humanoid studio fixture in the live session with:
/// - 19-bone humanoid armature (`Hero.Rig`) + two 120-frame Actions (`fight-stance` and `wave`),
/// - ARMATURE-skinned mesh (`Hero.Body`) with `> 45,000` vertices (`> 2.1 MiB` 48-byte `BsgSkin` slab!)
///   so `RegionFd` (> 32 KiB) and 2 MiB `Bulk` priority chunk preemption are exercised on real scene data!
fn setup_humanoid_studio_scene(session_name: &str) -> Result<(SessionGuard, PathBuf)> {
    let root = common::root("bku2");
    let rt = root.join("rt");
    let mut manager = SessionManager::new(Some(rt.clone()), Default::default());
    manager.set_init_gpu(false);
    manager.set_daemon_launcher(DaemonLauncher::new(daemon_bin()).env("BA_OFFLINE", "1"));
    let client = manager.ensure_running(session_name)?;
    client.call_simple("session.reset")?;

    client.call(
        "script.run",
        json!({
            "code": r#"
                C.scene.frame_start = 1;
                C.scene.frame_end = 120;
                C.scene.render.fps = 60;

                // Create a dense subdivided grid (> 49,000 vertices -> > 2.35 MiB BsgSkin slab)
                bpy.ops.mesh.primitive_grid_add({x_subdivisions: 224, y_subdivisions: 224, size: 2.0});
                const body = C.object;
                body.name = "Hero.Body";
                const vgRoot = body.vertex_groups.new({name: "root"});
                const vgWrist = body.vertex_groups.new({name: "l_wrist"});
                vgRoot.add([0, 1, 2, 3], 0.75, "REPLACE");
                vgWrist.add([0, 1, 2, 3], 0.25, "REPLACE");

                // Create 19-bone humanoid armature (`Hero.Rig`)
                const arm = D.armatures.new("HeroArm");
                const rig = D.objects.new("Hero.Rig", arm);
                C.collection.objects.link(rig);
                C.view_layer.objects.active = rig;
                bpy.ops.object.mode_set({mode: "EDIT"});
                const eb = arm.edit_bones;
                function addBone(name, head, tail, parentName) {
                    const b = eb.new(name);
                    b.head = head;
                    b.tail = tail;
                    if (parentName) b.parent = eb[parentName];
                    return b;
                }
                addBone("root", [0, 0, 0.92], [0, 0, 1.05], null);
                addBone("c_spine0", [0, 0, 0.95], [0, 0, 1.15], "root");
                addBone("c_spine2", [0, 0, 1.15], [0, 0, 1.35], "c_spine0");
                addBone("c_neck", [0, 0, 1.35], [0, 0, 1.48], "c_spine2");
                addBone("c_head", [0, 0, 1.48], [0, 0, 1.68], "c_neck");
                addBone("l_clavicle", [0.03, 0, 1.36], [0.17, 0, 1.38], "c_spine2");
                addBone("l_uparm", [0.17, 0, 1.38], [0.35, 0, 1.22], "l_clavicle");
                addBone("l_lowarm", [0.35, 0, 1.22], [0.54, -0.10, 1.10], "l_uparm");
                addBone("l_wrist", [0.54, -0.10, 1.10], [0.62, -0.14, 1.05], "l_lowarm");
                addBone("r_clavicle", [-0.03, 0, 1.36], [-0.17, 0, 1.38], "c_spine2");
                addBone("r_uparm", [-0.17, 0, 1.38], [-0.35, 0, 1.22], "r_clavicle");
                addBone("r_lowarm", [-0.35, 0, 1.22], [-0.54, -0.10, 1.10], "r_uparm");
                addBone("r_wrist", [-0.54, -0.10, 1.10], [-0.62, -0.14, 1.05], "r_lowarm");
                addBone("l_upleg", [0.09, 0, 0.90], [0.12, 0.02, 0.49], "root");
                addBone("l_lowleg", [0.12, 0.02, 0.49], [0.14, 0.05, 0.08], "l_upleg");
                addBone("l_foot", [0.14, 0.05, 0.08], [0.15, -0.07, 0.02], "l_lowleg");
                addBone("r_upleg", [-0.09, 0, 0.90], [-0.12, 0.02, 0.49], "root");
                addBone("r_lowleg", [-0.12, 0.02, 0.49], [-0.14, 0.05, 0.08], "r_upleg");
                addBone("r_foot", [-0.14, 0.05, 0.08], [-0.15, -0.07, 0.02], "r_lowleg");
                bpy.ops.object.mode_set({mode: "OBJECT"});

                for (const pb of rig.pose.bones) {
                    pb.rotation_mode = "QUATERNION";
                }

                const mod = body.modifiers.new("Armature", "ARMATURE");
                mod.object = rig;

                rig.animation_data_create();
                const actFight = D.actions.new("fight-stance");
                rig.animation_data.action = actFight;
                rig.pose.bones["l_uparm"].rotation_quaternion = [0.92388, 0.38268, 0.0, 0.0];
                rig.keyframe_insert('pose.bones["l_uparm"].rotation_quaternion', {frame: 1});
                rig.pose.bones["l_uparm"].rotation_quaternion = [0.86603, 0.5, 0.0, 0.0];
                rig.keyframe_insert('pose.bones["l_uparm"].rotation_quaternion', {frame: 120});

                const actWave = D.actions.new("wave");
                rig.animation_data.action = actWave;
                rig.pose.bones["r_uparm"].rotation_quaternion = [0.70711, 0.0, 0.70711, 0.0];
                rig.keyframe_insert('pose.bones["r_uparm"].rotation_quaternion', {frame: 1});
                rig.pose.bones["r_lowarm"].rotation_quaternion = [0.86603, 0.0, 0.5, 0.0];
                rig.keyframe_insert('pose.bones["r_lowarm"].rotation_quaternion', {frame: 60});
                rig.pose.bones["r_uparm"].rotation_quaternion = [0.92388, 0.0, 0.38268, 0.0];
                rig.keyframe_insert('pose.bones["r_uparm"].rotation_quaternion', {frame: 120});

                rig.animation_data.action = actFight;
                rig["baku_anim_studio_v1"] = JSON.stringify({
                    activeActor: "Hero",
                    activeClip: "fight-stance",
                    library: {
                        Hero: {
                            title: "Hero",
                            order: ["fight-stance", "wave"],
                            clips: {
                                "fight-stance": {length: 120, fps: 60, looping: true, keys: [{frame: 1, author: "animator", ease_in: 1, ease_out: 1}]},
                                "wave": {length: 120, fps: 60, looping: true, keys: [{frame: 1, author: "agent", ease_in: 1, ease_out: 1}]}
                            }
                        }
                    }
                });
                C.scene["baku_anim_studio"] = JSON.stringify({
                    schema: "baku.anim-timeline/1",
                    active_clip: "fight-stance",
                    tracks: [
                        {actor: "Hero", clip: "fight-stance", length: 120, fps: 60.0, loop: true, keys: [{frame: 1, author: "animator", ease_in: "linear", ease_out: "linear"}], sparkline: []},
                        {actor: "Hero", clip: "wave", length: 120, fps: 60.0, loop: true, keys: [{frame: 1, author: "agent", ease_in: "linear", ease_out: "linear"}], sparkline: []}
                    ]
                });
            "#
        }),
    )?;

    Ok((
        SessionGuard {
            manager,
            name: session_name.to_owned(),
            root,
        },
        rt,
    ))
}

#[test]
fn bku2_realtime_scene_scm_rights_clip_select_drag_ik_preemption_and_bperf() -> Result<()> {
    let session_name = "bku2-studio";
    let (_guard, rt) = setup_humanoid_studio_scene(session_name)?;

    // 1. Constant-time token auth check: wrong token MUST be rejected before server Hello!
    assert!(
        Bku2TestClient::connect_direct_with_token(
            &rt,
            session_name,
            ALL_LOCAL_CAPS,
            b"wrong-token-value"
        )
        .is_err()
    );

    // 2. Connect authenticated BKU2 client with full local capabilities (`CAP_REGION_FD`, `CAP_POOL_SLOT`, ...)
    let mut client = Bku2TestClient::connect_direct(&rt, session_name, ALL_LOCAL_CAPS)?;
    #[cfg(unix)]
    assert_eq!(client.server_hello.caps, ALL_LOCAL_CAPS);

    client.send(
        &Frame::Control(Control::Subscribe {
            topic: Topic::Scene,
            subject: session_name.into(),
            max_hz: 120,
            base_rev: 0,
        }),
        PRIO_CONTROL,
    )?;

    let first_state = client.recv_frame()?;
    let Frame::State(sf) = first_state.frame else {
        anyhow::bail!("expected State(Scene), got {:?}", first_state.frame);
    };
    assert_eq!(sf.topic, Topic::Scene);
    let scene_body = SceneStateBody::decode(&sf.body)?;
    assert_eq!(scene_body.delta.meshes, 0);
    assert!(!scene_body.mesh_records.is_empty());
    assert_eq!(scene_body.skin_records.len(), 1);
    let skin_rec = &scene_body.skin_records[0];
    assert_eq!(skin_rec.object_name, "Hero.Body");
    assert_eq!(skin_rec.rig_name, "Hero.Rig");
    assert_eq!(skin_rec.bone_names.len(), 19);
    assert!(
        skin_rec.skin_len >= 2 * 1024 * 1024,
        "expected >= 2 MiB 48-byte skin slab, got {}",
        skin_rec.skin_len
    );
    assert_eq!(skin_rec.skin_len, skin_rec.vertices * 48);
    assert_eq!(scene_body.active_clip, "fight-stance");
    assert_eq!(scene_body.clip_chunks.len(), 2);
    assert_eq!(scene_body.clip_chunks[0].first_frame, 1);
    assert_eq!(scene_body.clip_chunks[0].frame_count, 96);
    assert_eq!(scene_body.clip_chunks[1].first_frame, 97);
    assert_eq!(scene_body.clip_chunks[1].frame_count, 24);

    // 3. `GetBlobs` security + Unix `SCM_RIGHTS` `RegionFd` zero-copy mapping!
    let unauthorized_hash = [0xde; 32];
    let authorized_skin_hash = skin_rec.skin_hash;
    let authorized_bmot_hash = scene_body.clip_chunks[0].bmot_hash;
    client.send(
        &Frame::GetBlobs(GetBlobs {
            req_id: 10,
            prio: PRIO_INTERACTIVE,
            items: vec![
                BlobSliceReq {
                    hash: unauthorized_hash,
                    offset: 0,
                    len: 0,
                },
                BlobSliceReq {
                    hash: authorized_skin_hash,
                    offset: 0,
                    len: 0,
                },
                BlobSliceReq {
                    hash: authorized_bmot_hash,
                    offset: 0,
                    len: 0,
                },
            ],
        }),
        PRIO_INTERACTIVE,
    )?;

    let unauth_resp = client.recv_frame()?;
    assert!(matches!(
        unauth_resp.frame,
        Frame::BlobData(ref b) if b.hash == unauthorized_hash && b.payload == BlobPayload::Missing
    ));

    let skin_resp = client.recv_frame()?;
    #[cfg(unix)]
    {
        let Frame::BlobData(ref bd) = skin_resp.frame else {
            anyhow::bail!("expected BlobData for skin, got {:?}", skin_resp.frame);
        };
        assert_eq!(bd.hash, authorized_skin_hash);
        match bd.payload {
            BlobPayload::RegionFd {
                map_len,
                slice_offset,
                slice_len,
            } => {
                assert_eq!(slice_offset, 0);
                assert_eq!(slice_len, u64::from(skin_rec.skin_len));
                assert_eq!(map_len, slice_len);
                let fd = skin_resp
                    .scm_fd
                    .expect("expected attached SCM_RIGHTS RegionFd");
                let region =
                    unsafe { ba_scene_graph::lease::Region::from_file(std::fs::File::from(fd)) }?;
                let view = region.map(map_len as usize)?;
                assert_eq!(*blake3::hash(&view[..]).as_bytes(), authorized_skin_hash);
            }
            ref other => anyhow::bail!("expected RegionFd on Unix, got {other:?}"),
        }
    }
    #[cfg(not(unix))]
    {
        let Frame::BlobData(ref bd) = skin_resp.frame else {
            anyhow::bail!("expected BlobData for skin, got {:?}", skin_resp.frame);
        };
        assert_eq!(bd.hash, authorized_skin_hash);
        let BlobPayload::Inline(ref data) = bd.payload else {
            anyhow::bail!("expected Inline BlobData on non-Unix");
        };
        assert_eq!(*blake3::hash(data).as_bytes(), authorized_skin_hash);
    }

    let bmot_resp = client.recv_frame()?;
    {
        let Frame::BlobData(ref bd) = bmot_resp.frame else {
            anyhow::bail!("expected BlobData for .bmot chunk");
        };
        assert_eq!(bd.hash, authorized_bmot_hash);
        let bmot_bytes: Vec<u8> = match &bd.payload {
            BlobPayload::Inline(data) => data.clone(),
            #[cfg(unix)]
            BlobPayload::RegionFd { map_len, .. } => {
                let fd = bmot_resp.scm_fd.expect("expected .bmot RegionFd");
                let region =
                    unsafe { ba_scene_graph::lease::Region::from_file(std::fs::File::from(fd)) }?;
                region.map(*map_len as usize)?.to_vec()
            }
            other => anyhow::bail!("unexpected .bmot BlobPayload: {other:?}"),
        };
        let clip = BmotClip::decode(&bmot_bytes)?;
        assert_eq!(clip.frame_count(), 96);
        assert_eq!(clip.joint_count(), 19);
    }

    // 4. `ClipSelect`: `fight-stance -> wave -> fight-stance` (< 5 ms, 96f .bmot chunks, cache hit on repeat,
    //    NEVER invalidates `MeshRest`!)
    let drain_until_reply = |c: &mut Bku2TestClient,
                                 expected_seq: u64|
     -> Result<(Option<AnimTimelineBody>, Vec<Frame>)> {
        let mut timeline = None;
        let mut extras = Vec::new();
        loop {
            let inb = c.recv_frame()?;
            match inb.frame {
                Frame::State(ref sf) if sf.topic == Topic::AnimTimeline => {
                    timeline = Some(AnimTimelineBody::decode(&sf.body)?);
                }
                Frame::Reply(ref r) if r.seq == expected_seq => {
                    anyhow::ensure!(
                        r.status == ReplyStatus::Ok,
                        "action seq={expected_seq} failed: {:?}",
                        r.error
                    );
                    return Ok((timeline, extras));
                }
                other => extras.push(other),
            }
        }
    };

    let trace_wave = 0x7700_0001u64;
    let act_wave = ActionCall::ClipSelect {
        ext_id: "baku.humanoid".into(),
        actor: "Hero".into(),
        clip: "wave".into(),
    }
    .into_action(101, trace_wave, Topic::AnimTimeline, 0, None)?;
    let t_wave_start = Instant::now();
    client.send(&Frame::Action(act_wave), PRIO_INTERACTIVE)?;
    let (wave_tl_opt, _) = drain_until_reply(&mut client, 101)?;
    let wave_elapsed = t_wave_start.elapsed();
    let wave_tl = wave_tl_opt.context("missing State(AnimTimeline) on ClipSelect(wave)")?;
    assert_eq!(wave_tl.active_clip, "wave");
    assert_eq!(wave_tl.clip_chunks.len(), 2);
    assert_eq!(wave_tl.clip_chunks[0].clip, "wave");
    assert_eq!(wave_tl.clip_chunks[0].frame_count, 96);
    assert_eq!(wave_tl.clip_chunks[1].frame_count, 24);
    assert_ne!(wave_tl.clip_chunks[0].bmot_hash, authorized_bmot_hash);

    // Repeat switch back to `fight-stance` -> MUST hit session `.bmot` chunk cache in < 5 ms!
    let trace_fight_repeat = 0x7700_0002u64;
    let act_fight = ActionCall::ClipSelect {
        ext_id: "baku.humanoid".into(),
        actor: "Hero".into(),
        clip: "fight-stance".into(),
    }
    .into_action(102, trace_fight_repeat, Topic::AnimTimeline, 0, None)?;
    let t_fight_start = Instant::now();
    client.send(&Frame::Action(act_fight), PRIO_INTERACTIVE)?;
    let (fight_tl_opt, _) = drain_until_reply(&mut client, 102)?;
    let fight_repeat_elapsed = t_fight_start.elapsed();
    #[cfg(not(debug_assertions))]
    assert!(
        fight_repeat_elapsed < Duration::from_millis(5),
        "cached ClipSelect took {fight_repeat_elapsed:?} (wave cold took {wave_elapsed:?})"
    );
    assert!(
        fight_repeat_elapsed < Duration::from_millis(25),
        "cached ClipSelect took {fight_repeat_elapsed:?} (wave cold took {wave_elapsed:?})"
    );
    let fight_tl = fight_tl_opt.context("missing State(AnimTimeline) on ClipSelect(fight-stance)")?;
    assert_eq!(fight_tl.active_clip, "fight-stance");
    assert_eq!(fight_tl.clip_chunks[0].bmot_hash, authorized_bmot_hash);

    // Also verify `ExtInvoke(operation == "clip_select")` uses the same fast `.bmot` cache path!
    let act_ext_clip = ActionCall::ExtInvoke {
        ext_id: "baku.humanoid".into(),
        operation: "clip_select".into(),
        input: BinVal::Map(BTreeMap::from([
            ("actor".into(), BinVal::Str("Hero".into())),
            ("clip".into(), BinVal::Str("wave".into())),
        ])),
    }
    .into_action(103, 0x7700_0003, Topic::AnimTimeline, 0, None)?;
    client.send(&Frame::Action(act_ext_clip), PRIO_INTERACTIVE)?;
    let (ext_wave_tl, _) = drain_until_reply(&mut client, 103)?;
    assert_eq!(ext_wave_tl.unwrap().active_clip, "wave");

    // 5. `DragHandle`: returns `Ephemeral(LiveBonePose)` + `Reply(Ok)` in < 5 ms!
    let drag_start = ActionCall::DragHandle {
        ext_id: "baku.humanoid".into(),
        handle_id: "l_wrist".into(),
        phase: 0,
        mode: 0,
        pos: [0.48, -0.20, 1.24],
        rot: [0.0, 0.0, 0.0, 1.0],
    }
    .into_action(104, 0x8800_0001, Topic::StudioOverlay, 1, None)?;
    client.send(&Frame::Action(drag_start), PRIO_INTERACTIVE)?;
    let (_, start_extras) = drain_until_reply(&mut client, 104)?;
    assert!(
        start_extras
            .iter()
            .any(|f| matches!(f, Frame::Ephemeral(e) if e.kind == EphemeralKind::LiveBonePose))
    );

    let trace_drag_move = 0x8800_0002u64;
    let drag_move = ActionCall::DragHandle {
        ext_id: "baku.humanoid".into(),
        handle_id: "l_wrist".into(),
        phase: 1,
        mode: 0,
        pos: [0.42, -0.28, 1.32],
        rot: [0.0, 0.0, 0.0, 1.0],
    }
    .into_action(105, trace_drag_move, Topic::StudioOverlay, 1, None)?;
    let t_drag = Instant::now();
    client.send(&Frame::Action(drag_move), PRIO_INTERACTIVE)?;
    let (_, move_extras) = drain_until_reply(&mut client, 105)?;
    let drag_elapsed = t_drag.elapsed();
    #[cfg(not(debug_assertions))]
    assert!(
        drag_elapsed < Duration::from_millis(5),
        "DragHandle(move) took {drag_elapsed:?} (expected < 5 ms)"
    );
    assert!(
        drag_elapsed < Duration::from_millis(25),
        "DragHandle(move) took {drag_elapsed:?}"
    );

    let eph_pose = move_extras
        .into_iter()
        .find_map(|f| match f {
            Frame::Ephemeral(e) if e.kind == EphemeralKind::LiveBonePose => Some(e),
            _ => None,
        })
        .context("missing Ephemeral(LiveBonePose) on DragHandle")?;
    assert_eq!(eph_pose.trace_id, trace_drag_move);
    assert_eq!(eph_pose.acked_seq, 105);
    let pose_meta = LiveBonePoseMeta::from_bytes(&eph_pose.meta)?;
    assert_eq!(pose_meta.bone_count, 19);
    let EphemeralPayload::Inline(ref pose_raw) = eph_pose.payload else {
        anyhow::bail!("expected Inline LiveBonePose");
    };
    let pose_data = LiveBonePoseData::decode(pose_raw, pose_meta.bone_count)?;
    assert_eq!(pose_data.bone_palette.len(), 20);
    let (overlay_resp, used) = BinResponse::decode_body_prefix(0x8c, &pose_data.overlay_bytes)?;
    assert_eq!(used, pose_data.overlay_bytes.len());
    if let BinResponse::ExtOverlay { handles, .. } = overlay_resp {
        assert_eq!(handles.len(), 19);
        assert!(handles.iter().any(|h| h.id == "l_wrist" && h.selected));
    } else {
        anyhow::bail!("expected 0x8c ExtOverlay body");
    }

    // Commit drag (`phase = 2`)
    let drag_end = ActionCall::DragHandle {
        ext_id: "baku.humanoid".into(),
        handle_id: "l_wrist".into(),
        phase: 2,
        mode: 0,
        pos: [0.42, -0.28, 1.32],
        rot: [0.0, 0.0, 0.0, 1.0],
    }
    .into_action(106, 0x8800_0003, Topic::StudioOverlay, 0, None)?;
    client.send(&Frame::Action(drag_end), PRIO_INTERACTIVE)?;
    let _ = drain_until_reply(&mut client, 106)?;

    // 6. Live socket priority chunk preemption: open a second BKU2 client WITHOUT `CAP_REGION_FD`
    //    so >2 MiB `BsgSkin` streams inline on `Bulk=10` in <= 64 KiB chunks, and verify an
    //    `Interactive=80` `SessionList` action preempts queued Bulk transfers!
    let mut bulk_client = Bku2TestClient::connect_direct(&rt, session_name, ALL_REMOTE_CAPS)?;
    assert_eq!(bulk_client.server_hello.caps & bku2::CAP_REGION_FD, 0);
    bulk_client.send(
        &Frame::Control(Control::Subscribe {
            topic: Topic::Scene,
            subject: session_name.into(),
            max_hz: 30,
            base_rev: 0,
        }),
        PRIO_CONTROL,
    )?;
    let init_st = bulk_client.recv_frame()?;
    assert!(matches!(init_st.frame, Frame::State(_)));

    // Pipeline 3x >2 MiB Bulk GetBlobs (> 7 MiB total, > 110 chunks of <= 64 KiB) + Interactive Action!
    let mut wire_batch = Vec::new();
    {
        let mut tmp = PriorityScheduler::new();
        tmp.enqueue_with_prio(
            &Frame::GetBlobs(GetBlobs {
                req_id: 901,
                prio: PRIO_BULK,
                items: vec![
                    BlobSliceReq {
                        hash: authorized_skin_hash,
                        offset: 0,
                        len: 0,
                    },
                    BlobSliceReq {
                        hash: authorized_skin_hash,
                        offset: 0,
                        len: 0,
                    },
                    BlobSliceReq {
                        hash: authorized_skin_hash,
                        offset: 0,
                        len: 0,
                    },
                ],
            }),
            PRIO_INTERACTIVE,
            None,
        )?;
        let act2 = ActionCall::SessionList.into_action(556, 0x999a, Topic::Scene, 0, None)?;
        tmp.enqueue_with_prio(&Frame::Action(act2), PRIO_INTERACTIVE, None)?;
        while let Some(ch) = tmp.pop_next_chunk()? {
            ch.write_to(&mut wire_batch)?;
        }
    }
    bulk_client.sock.write_all(&wire_batch)?;
    bulk_client.sock.flush()?;

    let mut remaining_blobs = 3usize;
    let mut got_reply_556 = false;
    let mut bulk_chunk_count = 0usize;
    let mut raw_asm = ChunkAssembler::new();
    while remaining_blobs > 0 || !got_reply_556 {
        #[cfg(unix)]
        let (hdr, payload, fd) =
            bku2::recv_chunk_unix(&bulk_client.sock)?.context("EOF in pipelined mux")?;
        #[cfg(not(unix))]
        let (hdr, payload) =
            bku2::read_chunk_plain(&mut bulk_client.sock)?.context("EOF in pipelined mux")?;
        if hdr.lane == Lane::Bulk && hdr.frame_kind == FrameKind::BlobData {
            assert!(
                (hdr.chunk_len as usize) <= BULK_MAX_CHUNK_LEN,
                "Bulk chunk exceeded 64 KiB: {}",
                hdr.chunk_len
            );
            bulk_chunk_count += 1;
        }
        #[cfg(unix)]
        let mf = raw_asm.push_chunk(hdr, &payload, fd)?;
        #[cfg(not(unix))]
        let mf = raw_asm.push_chunk(hdr, &payload)?;
        if let Some(inb) = mf {
            match inb.frame {
                Frame::Reply(r) if r.seq == 556 => {
                    assert_eq!(r.status, ReplyStatus::Ok);
                    assert!(
                        remaining_blobs > 0,
                        "Interactive Reply MUST preempt multi-MB Bulk BlobData transfer!"
                    );
                    got_reply_556 = true;
                }
                Frame::BlobData(b) if b.req_id == 901 => {
                    if let BlobPayload::Inline(data) = b.payload {
                        assert_eq!(data.len(), skin_rec.skin_len as usize);
                    } else {
                        anyhow::bail!("expected Inline BlobData without CAP_REGION_FD");
                    }
                    remaining_blobs -= 1;
                }
                _ => {}
            }
        }
    }
    assert!(bulk_chunk_count >= 96, "expected >= 96 Bulk chunks of <= 64 KiB, got {bulk_chunk_count}");

    // 7. `PerfDump` (`ActionOp = 12`): flush `.bperf` and verify correlated `trace_id` spans + `FLAG_CACHE_HIT` + `mesh_rest_evals == 1`!
    let perf_act = ActionCall::PerfDump.into_action(200, 0xfeed_cafe, Topic::Scene, 0, None)?;
    client.send(&Frame::Action(perf_act), PRIO_INTERACTIVE)?;
    let bperf_path = loop {
        let inb = client.recv_frame()?;
        if let Frame::Reply(r) = inb.frame
            && r.seq == 200
        {
            assert_eq!(r.status, ReplyStatus::Ok);
            let raw = r.value.context("missing PerfDump path bytes")?;
            break PathBuf::from(String::from_utf8(raw)?);
        }
    };
    assert!(bperf_path.is_file(), "missing .bperf file at {}", bperf_path.display());
    let batches = read_bperf_file(&bperf_path)?;
    assert!(!batches.is_empty());
    assert!(batches.iter().any(|b| b.header.trigger == FlushTrigger::Explicit));
    let all_spans: Vec<_> = batches.iter().flat_map(|b| b.spans.iter()).collect();

    assert!(
        all_spans
            .iter()
            .any(|s| s.trace_id == trace_drag_move && s.kind == kinds::DAEMON_IK_SOLVE),
        "missing correlated DAEMON_IK_SOLVE span"
    );
    assert!(
        all_spans
            .iter()
            .any(|s| s.trace_id == trace_drag_move && s.kind == kinds::DAEMON_ACTION),
        "missing correlated DAEMON_ACTION span"
    );

    let repeat_bmot_span = all_spans
        .iter()
        .find(|s| s.trace_id == trace_fight_repeat && s.kind == kinds::DAEMON_BMOT_CHUNK)
        .context("missing DAEMON_BMOT_CHUNK span for repeat fight-stance")?;
    assert_ne!(
        repeat_bmot_span.flags & FLAG_CACHE_HIT,
        0,
        "expected FLAG_CACHE_HIT on repeat fight-stance .bmot lookup"
    );
    assert_eq!(
        repeat_bmot_span.arg1, 1,
        "MeshRest was re-evaluated ({}) during ClipSelect switches!",
        repeat_bmot_span.arg1
    );

    Ok(())
}

#[test]
fn bku2_broker_watch_and_control_sockets_enforce_read_write_split() -> Result<()> {
    let session_name = "bku2-broker";
    let (guard, rt) = setup_humanoid_studio_scene(session_name)?;
    let root = &guard.root;
    let config_dir = root.join("baku");
    let state_dir = root.join("state");
    fs::create_dir_all(&config_dir)?;
    fs::create_dir_all(&state_dir)?;
    let names = ba_farm::trust::Names::new(
        &farm::private_dir(&state_dir)?,
        &rt,
        &config_dir,
        &config_dir.join("config.json"),
    );
    let mut home =
        ba_farm::trust::Trust::open(&config_dir, ba_farm::trust::Role::Home)?.with_names(names)?;
    let generation = farm::grant(&rt, session_name)?;
    let dummy_peer = ba_farm::iroh::SecretKey::from_bytes(&ba_farm::random()).public();
    let route = ba_farm::iroh::EndpointAddr::new(home.id())
        .with_ip_addr("127.0.0.1:4433".parse()?);
    let ticket = home
        .host_named(dummy_peer, session_name, generation, route)?
        .context("missing invite")?;
    home.redeem(dummy_peer, ticket.id, ticket.token)?;
    drop(home);
    fs::write(
        config_dir.join("config.json"),
        r#"{"farm":true,"gpu":"off"}"#,
    )?;
    fs::write(
        config_dir.join("farm-policy.json"),
        r#"{"loopback":true}"#,
    )?;

    let mut broker = BrokerGuard(
        Command::new(daemon_bin())
            .args(["--farm-home", "--resume"])
            .env("BAKU_CONFIG", config_dir.join("config.json"))
            .env("XDG_CONFIG_HOME", root)
            .env("BAKU_RUNTIME_DIR", &rt)
            .env("BAKU_STATE_DIR", &state_dir)
            .env("BAKU_GPU", "off")
            .spawn()?,
    );
    let mut watch_cap = farm::watch_path(&rt).into_os_string();
    watch_cap.push(".cap");
    let mut ctrl_cap = farm::control_path(&rt).into_os_string();
    ctrl_cap.push(".cap");
    let ready = common::wait_for(Duration::from_secs(60), || {
        (Path::new(&watch_cap).exists() && Path::new(&ctrl_cap).exists())
            || broker.0.try_wait().is_ok_and(|s| s.is_some())
    });
    anyhow::ensure!(ready, "broker did not publish watch.sock.cap and control.sock.cap");
    if let Some(status) = broker.0.try_wait()? {
        anyhow::bail!("broker exited during startup: {status}");
    }

    let auth_local_sess = format!("session:{session_name}");

    let mut watch_client =
        Bku2TestClient::connect_broker(&rt, false, auth_local_sess.as_bytes())?;
    let list_act = ActionCall::SessionList.into_action(1, 0x1111, Topic::Scene, 0, None)?;
    watch_client.send(&Frame::Action(list_act), PRIO_INTERACTIVE)?;
    let list_rep = watch_client.recv_frame()?;
    assert!(matches!(
        list_rep.frame,
        Frame::Reply(ref r) if r.seq == 1 && r.status == ReplyStatus::Ok
    ));

    let deny_act =
        ActionCall::SetFrame { frame: 25 }.into_action(2, 0x2222, Topic::Scene, 0, None)?;
    watch_client.send(&Frame::Action(deny_act), PRIO_INTERACTIVE)?;
    let deny_rep = watch_client.recv_frame()?;
    assert!(matches!(
        deny_rep.frame,
        Frame::Reply(ref r)
            if r.seq == 2
                && r.status == ReplyStatus::Err
                && r.error.as_ref().is_some_and(|(code, _)| code == "PERMISSION_DENIED")
    ));

    let mut ctrl_client =
        Bku2TestClient::connect_broker(&rt, true, auth_local_sess.as_bytes())?;
    let ok_act =
        ActionCall::SetFrame { frame: 25 }.into_action(3, 0x3333, Topic::Scene, 0, None)?;
    ctrl_client.send(&Frame::Action(ok_act), PRIO_INTERACTIVE)?;
    let ok_rep = ctrl_client.recv_frame()?;
    assert!(matches!(
        ok_rep.frame,
        Frame::Reply(ref r) if r.seq == 3 && r.status == ReplyStatus::Ok
    ));

    Ok(())
}