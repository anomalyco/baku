use ba_ui_rpc::binary::{
    AnimKey, AnimTrack, BinVal, Camera, Control as PanelControl, Delta, Entity, Extension, Finding,
    Object, OverlayBone, OverlayHandle, PanelSpec, Response, Section, SegmentedChoice, Session,
    ToolbarItem,
};
use ba_ui_rpc::bku2::*;
use std::collections::BTreeMap;

fn round_trip_single(frame: &Frame) -> Frame {
    let mut sched = PriorityScheduler::new();
    sched.enqueue(frame).unwrap();
    let mut asm = ChunkAssembler::new();
    let mut decoded = None;
    while let Some(chunk) = sched.pop_next_chunk().unwrap() {
        let mut wire = Vec::new();
        chunk.write_to(&mut wire).unwrap();
        let (hdr, payload) = read_chunk_plain(&mut wire.as_slice()).unwrap().unwrap();
        #[cfg(unix)]
        let res = asm.push_chunk(hdr, &payload, None).unwrap();
        #[cfg(not(unix))]
        let res = asm.push_chunk(hdr, &payload).unwrap();
        if let Some(inb) = res {
            decoded = Some(inb.frame);
        }
    }
    decoded.expect("expected reassembled frame")
}

#[test]
fn all_eight_bku2_frames_and_thirteen_actions_round_trip_with_zero_json() {
    // 1. Hello
    let hello = Frame::Hello(Hello::new(ALL_LOCAL_CAPS, b"secret-session-token".to_vec()));
    let rt_hello = round_trip_single(&hello);
    assert_eq!(rt_hello, hello);
    if let Frame::Hello(h) = &rt_hello {
        h.validate_version_and_schema().unwrap();
    }

    // 2. Control (all 5 ops)
    for ctrl in [
        Control::Subscribe {
            topic: Topic::Scene,
            subject: "default".into(),
            max_hz: 120,
            base_rev: 7,
        },
        Control::Unsubscribe {
            topic: Topic::StudioOverlay,
            subject: "baku.humanoid".into(),
        },
        Control::Cancel { req_id: 42 },
        Control::Release {
            pool: 9,
            slot: 2,
            generation: 17,
        },
        Control::Credit { bytes: 8_388_608 },
    ] {
        let f = Frame::Control(ctrl);
        assert_eq!(round_trip_single(&f), f);
    }

    // 3. State (Scene, StudioPanel, StudioOverlay, AnimTimeline)
    let scene_body = SceneStateBody {
        delta: Delta {
            revision: 11,
            frame: 1,
            start: 1,
            end: 120,
            fps: 60.0,
            sections: 1 | 2 | 4 | 8 | 16 | 32 | 64,
            strings: vec![
                "Camera".into(),
                "Hero.Body".into(),
                "Hero.Rig".into(),
                "Collection".into(),
            ],
            camera: Some(Camera {
                name: 0,
                matrix_world: [
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -3.0, 1.5,
                    1.0,
                ],
                lens_mm: 50.0,
                sensor_width_mm: 36.0,
                ortho_scale: 6.0,
                clip_start: 0.1,
                clip_end: 100.0,
                flags: 2,
            }),
            cameras: vec![Camera {
                name: 0,
                matrix_world: [
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -3.0, 1.5,
                    1.0,
                ],
                lens_mm: 50.0,
                sensor_width_mm: 36.0,
                ortho_scale: 6.0,
                clip_start: 0.1,
                clip_end: 100.0,
                flags: 2,
            }],
            objects: vec![Object {
                name: 1,
                matrix: Some([
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ]),
                hash: Some([0xaa; 32]),
                color: Some([0.8, 0.8, 0.8, 1.0]),
                visible: true,
                polygons: Some(270_000),
            }],
            removed: vec![],
            entities: vec![
                Entity {
                    name: 2,
                    kind: 3,
                    parent: u32::MAX,
                    collections: vec![3],
                },
                Entity {
                    name: 1,
                    kind: 0,
                    parent: 2,
                    collections: vec![3],
                },
            ],
            blend_path: None,
            subscription: None,
            meshes: 0,
        },
        mesh_records: vec![BsgMeshRef {
            mesh_hash: [0xaa; 32],
            vertices: 135_000,
            triangles: 270_000,
            pos_hash: [0x11; 32],
            pos_len: 135_000 * 12,
            norm_hash: [0x22; 32],
            norm_len: 135_000 * 12,
            idx_hash: [0x33; 32],
            idx_len: 270_000 * 12,
            uv_hash: [0x44; 32],
            uv_len: 135_000 * 8,
            edge_hash: [0x55; 32],
            edge_len: 270_000,
        }],
        skin_records: vec![BsgSkinRef {
            object_name: "Hero.Body".into(),
            rig_name: "Hero.Rig".into(),
            mesh_hash: [0xaa; 32],
            bone_names: vec!["root".into(), "l_wrist".into()],
            vertices: 135_000,
            bind: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            mesh_to_rig: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            preserve_volume: true,
            skin_hash: [0x66; 32],
            skin_len: 135_000 * 48,
        }],
        active_clip: "fight-stance".into(),
        clip_chunks: vec![ClipChunkRef {
            clip: "fight-stance".into(),
            first_frame: 1,
            frame_count: 96,
            bmot_hash: [0x77; 32],
            byte_len: 195_328,
        }],
    };
    let encoded_scene_body = scene_body.encode().unwrap();
    assert_eq!(SceneStateBody::decode(&encoded_scene_body).unwrap(), scene_body);

    let state_frame = Frame::State(StateFrame {
        topic: Topic::Scene,
        rev: 11,
        base_rev: 10,
        acked_seq: 5,
        trace_id: 0xdead_beef_cafe_0001,
        actor_role: ActorRole::Animator,
        superseded: 0,
        body: encoded_scene_body,
        refs: vec![BlobRef {
            hash: [0x11; 32],
            kind: BlobKind::BsgPositions,
            len: 135_000 * 12,
            prio: PRIO_BULK,
        }],
        inline: vec![InlineBlob {
            hash: [0x99; 32],
            kind: BlobKind::BmotChunk96,
            data: vec![1, 2, 3, 4],
        }],
    });
    assert_eq!(round_trip_single(&state_frame), state_frame);

    // Panel / Overlay / AnimTimeline bodies
    let panel_bytes = Response::ExtPanel {
        sections: vec![Section {
            id: "ik".into(),
            title: "IK".into(),
            collapsible: false,
            controls: vec![PanelControl::Segmented {
                id: "mode".into(),
                label: "Mode".into(),
                op: "set_mode".into(),
                param: "mode".into(),
                value: "pull".into(),
                input: BinVal::Map(BTreeMap::new()),
                options: vec![SegmentedChoice {
                    value: "pull".into(),
                    label: "Pull".into(),
                    shortcut: Some("W".into()),
                }],
            }],
        }],
        toolbar: vec![ToolbarItem {
            id: "pull".into(),
            label: "Pull".into(),
            shortcut: Some("W".into()),
            icon: None,
            active: true,
            tone: "primary".into(),
            group: 1,
            op: "set_mode".into(),
            input: BinVal::Map(BTreeMap::new()),
        }],
        drawer: None,
        inspector: None,
    }
    .encode_body()
    .unwrap();
    let (decoded_panel, used) = Response::decode_body_prefix(0x88, &panel_bytes).unwrap();
    assert_eq!(used, panel_bytes.len());
    assert!(matches!(decoded_panel, Response::ExtPanel { .. }));

    let timeline_body = AnimTimelineBody {
        active_clip: "wave".into(),
        tracks: vec![AnimTrack {
            actor: "Hero".into(),
            clip: "wave".into(),
            length: 120,
            fps: 60.0,
            looping: true,
            keys: vec![AnimKey {
                frame: 1,
                author: 0,
                ease_in: 1,
                ease_out: 1,
            }],
            sparkline: vec![0.1, 0.9],
        }],
        clip_chunks: vec![
            ClipChunkRef {
                clip: "wave".into(),
                first_frame: 1,
                frame_count: 96,
                bmot_hash: [0xab; 32],
                byte_len: 195_000,
            },
            ClipChunkRef {
                clip: "wave".into(),
                first_frame: 97,
                frame_count: 24,
                bmot_hash: [0xcd; 32],
                byte_len: 50_000,
            },
        ],
    };
    let tl_bytes = timeline_body.encode().unwrap();
    assert_eq!(AnimTimelineBody::decode(&tl_bytes).unwrap(), timeline_body);

    // 4. GetBlobs
    let get_blobs = Frame::GetBlobs(GetBlobs {
        req_id: 99,
        prio: PRIO_BULK,
        items: vec![BlobSliceReq {
            hash: [0x11; 32],
            offset: 0,
            len: 0,
        }],
    });
    assert_eq!(round_trip_single(&get_blobs), get_blobs);

    // 5. BlobData (Inline, RegionFd, Missing)
    for payload in [
        BlobPayload::Inline(vec![7u8; 1024]),
        BlobPayload::RegionFd {
            map_len: 262_144,
            slice_offset: 0,
            slice_len: 195_328,
        },
        BlobPayload::Missing,
    ] {
        let bd = Frame::BlobData(BlobData {
            req_id: 99,
            hash: [0x11; 32],
            offset: 0,
            total_len: 195_328,
            encoding: 0,
            payload,
        });
        assert_eq!(round_trip_single(&bd), bd);
    }

    // 6. Ephemeral (LiveBonePose Inline + PoolSlot)
    let overlay_bytes = Response::ExtOverlay {
        show_joints: true,
        studio_floor: true,
        bones: vec![OverlayBone {
            a: [0.0, 0.0, 0.9],
            b: [0.2, 0.0, 1.3],
            color: 0x94a3b8,
            width: 1.5,
        }],
        handles: vec![OverlayHandle {
            id: "l_wrist".into(),
            label: "Left wrist".into(),
            pos: [0.25, -0.15, 1.25],
            rot: [0.0, 0.0, 0.0, 1.0],
            color: 0x3b82f6,
            radius: 7.5,
            pinned: false,
            selected: true,
            gizmo: 1,
        }],
    }
    .encode_body()
    .unwrap();
    let pose_meta = LiveBonePoseMeta {
        frame: 12,
        bone_count: 2,
        solve_us: 94,
    };
    let pose_data = LiveBonePoseData {
        rig_world: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        bone_palette: vec![
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
            3
        ],
        overlay_bytes,
    };
    let pose_encoded = pose_data.encode(2).unwrap();
    assert_eq!(LiveBonePoseData::decode(&pose_encoded, 2).unwrap(), pose_data);

    for eph_payload in [
        EphemeralPayload::Inline(pose_encoded),
        EphemeralPayload::PoolSlot {
            pool: 1,
            slot: 0,
            generation: 3,
            byte_len: 1_048_576,
        },
    ] {
        let eph = Frame::Ephemeral(Ephemeral {
            topic: Topic::StudioOverlay,
            key: 1,
            seq: 88,
            acked_seq: 87,
            trace_id: 0x1234_5678,
            kind: EphemeralKind::LiveBonePose,
            meta: pose_meta.to_bytes().to_vec(),
            payload: eph_payload,
        });
        assert_eq!(round_trip_single(&eph), eph);
    }

    // 7. Action (all 13 ActionOps!)
    let calls = [
        ActionCall::SetFrame { frame: 48 },
        ActionCall::ExtList,
        ActionCall::ExtPanel {
            ext_id: "baku.humanoid".into(),
            selection: vec!["Hero.Rig".into()],
        },
        ActionCall::ExtOverlay {
            ext_id: "baku.humanoid".into(),
            selection: vec!["l_wrist".into()],
        },
        ActionCall::ExtInvoke {
            ext_id: "baku.humanoid".into(),
            operation: "set_mode".into(),
            input: BinVal::Map(BTreeMap::from([(
                "mode".into(),
                BinVal::Str("pull".into()),
            )])),
        },
        ActionCall::DragHandle {
            ext_id: "baku.humanoid".into(),
            handle_id: "l_wrist".into(),
            phase: 1,
            mode: 0,
            pos: [0.32, -0.22, 1.34],
            rot: [0.0, 0.0, 0.0, 1.0],
        },
        ActionCall::ClipSelect {
            ext_id: "baku.humanoid".into(),
            actor: "Hero".into(),
            clip: "wave".into(),
        },
        ActionCall::AnimKeysList {
            ext_id: "baku.humanoid".into(),
        },
        ActionCall::AnimKeysEdit {
            operation: "anim.keys.set".into(),
            input: BinVal::Map(BTreeMap::from([("frame".into(), BinVal::I64(12))])),
        },
        ActionCall::SceneLint {
            include_static: true,
            top: 25,
            rig: true,
        },
        ActionCall::CyclesPreview {
            width: 640,
            height: 360,
            max_spp: 16,
            camera: Some("Camera".into()),
        },
        ActionCall::PerfDump,
        ActionCall::SessionList,
    ];
    for (idx, call) in calls.iter().enumerate() {
        let act = call
            .into_action(
                idx as u64 + 1,
                0xfeed_0000 + idx as u64,
                Topic::Scene,
                idx as u32,
                (idx % 2 == 0).then_some([idx as u8; 16]),
            )
            .unwrap();
        let f = Frame::Action(act);
        let rt = round_trip_single(&f);
        assert_eq!(rt, f);
        if let Frame::Action(a) = rt {
            assert_eq!(&ActionCall::decode(a.op, &a.args).unwrap(), call);
        }
    }

    // 8. Reply (Ok, Err, Cancelled, Superseded + 0x87 / 0x8a / 0x82 bodies)
    let ext_list_bytes = Response::ExtList {
        extensions: vec![Extension {
            id: "baku.humanoid".into(),
            version: "1.0.0".into(),
            summary: "Studio".into(),
            operations: vec!["clip_select".into()],
            panel: Some(PanelSpec {
                title: "Anim Studio".into(),
                icon: None,
                state_op: "state".into(),
                overlay_op: Some("overlay".into()),
                drag_op: Some("drag".into()),
                select_op: Some("clip_select".into()),
                actions: vec!["clip_select".into()],
            }),
        }],
    }
    .encode_body()
    .unwrap();
    let lint_bytes = Response::Lint {
        errors: 0,
        warnings: 1,
        strings: vec!["NON_MANIFOLD".into(), "open edge".into(), "Hero.Body".into()],
        findings: vec![Finding {
            severity: 1,
            code: 0,
            message: 1,
            triangle: 4,
            objects: vec![2],
        }],
    }
    .encode_body()
    .unwrap();
    let session_list_bytes = Response::List {
        sessions: vec![Session {
            name: "default".into(),
            peer: String::new(),
            blend_path: "hero.blend".into(),
            dirty: false,
            frame: 1,
            readonly: false,
        }],
    }
    .encode_body()
    .unwrap();

    for reply in [
        Reply::ok(1, 100, 5, Some(ext_list_bytes)),
        Reply::ok(2, 101, 5, Some(lint_bytes)),
        Reply::ok(3, 102, 5, Some(session_list_bytes)),
        Reply::err(4, 103, 5, "PERMISSION_DENIED", "read-only capability"),
        Reply::cancelled(5, 104, 5),
        Reply::superseded(6, 105, 5),
    ] {
        let f = Frame::Reply(reply);
        assert_eq!(round_trip_single(&f), f);
    }
}

#[test]
fn priority_chunk_mux_preempts_2mb_bulk_transfer_between_64kb_chunks() {
    let mut sched = PriorityScheduler::new();

    // Queue a 2 MiB Bulk BlobData transfer (prio=10, lane=3).
    let two_mb = vec![0x5au8; 2 * 1024 * 1024];
    let bulk_frame = Frame::BlobData(BlobData {
        req_id: 500,
        hash: [0x22; 32],
        offset: 0,
        total_len: two_mb.len() as u64,
        encoding: 0,
        payload: BlobPayload::Inline(two_mb),
    });
    let bulk_stream_id = sched
        .enqueue_with_prio(&bulk_frame, PRIO_BULK, Some(500))
        .unwrap();

    // Drain 2 Bulk chunks (<= 65536 bytes each) onto the wire.
    let mut wire_chunks = Vec::new();
    let c0 = sched.pop_next_chunk().unwrap().unwrap();
    assert_eq!(c0.header.lane, Lane::Bulk);
    assert!(c0.header.is_first() && !c0.header.is_last());
    assert!(c0.header.chunk_len as usize <= BULK_MAX_CHUNK_LEN);
    wire_chunks.push(c0);

    let c1 = sched.pop_next_chunk().unwrap().unwrap();
    assert_eq!(c1.header.lane, Lane::Bulk);
    assert!(!c1.header.is_first() && !c1.header.is_last());
    assert_eq!(c1.header.chunk_len as usize, BULK_MAX_CHUNK_LEN);
    wire_chunks.push(c1);

    // Mid-transfer, enqueue an Interactive=80 Reply and a Control=100 Credit!
    let interactive_reply = Frame::Reply(Reply::ok(77, 0x9999, 14, Some(vec![1, 2, 3])));
    let reply_stream_id = sched
        .enqueue_with_prio(&interactive_reply, PRIO_INTERACTIVE, None)
        .unwrap();
    let control_credit = Frame::Control(Control::Credit { bytes: 4_194_304 });
    let ctrl_stream_id = sched
        .enqueue_with_prio(&control_credit, PRIO_CONTROL, None)
        .unwrap();

    // Next pop MUST be Control=100, then Interactive=80, BEFORE Bulk chunk #3!
    let preempt_ctrl = sched.pop_next_chunk().unwrap().unwrap();
    assert_eq!(preempt_ctrl.header.stream_id, ctrl_stream_id);
    assert_eq!(preempt_ctrl.header.lane, Lane::Control);
    assert_eq!(preempt_ctrl.header.prio, PRIO_CONTROL);
    wire_chunks.push(preempt_ctrl);

    let preempt_inter = sched.pop_next_chunk().unwrap().unwrap();
    assert_eq!(preempt_inter.header.stream_id, reply_stream_id);
    assert_eq!(preempt_inter.header.lane, Lane::Interactive);
    assert_eq!(preempt_inter.header.prio, PRIO_INTERACTIVE);
    wire_chunks.push(preempt_inter);

    // Drain remaining Bulk chunks.
    while let Some(c) = sched.pop_next_chunk().unwrap() {
        assert_eq!(c.header.stream_id, bulk_stream_id);
        assert!(c.header.chunk_len as usize <= BULK_MAX_CHUNK_LEN);
        wire_chunks.push(c);
    }

    // Demux all chunks in arrival order: Control and Interactive arrive FIRST while Bulk is at 128 KiB!
    let mut asm = ChunkAssembler::new();
    let mut delivered = Vec::new();
    for ch in wire_chunks {
        #[cfg(unix)]
        let res = asm.push_chunk(ch.header, &ch.payload, ch.scm_fd).unwrap();
        #[cfg(not(unix))]
        let res = asm.push_chunk(ch.header, &ch.payload).unwrap();
        if let Some(inb) = res {
            delivered.push(inb.frame);
        }
    }
    assert_eq!(delivered.len(), 3);
    assert_eq!(delivered[0], control_credit);
    assert_eq!(delivered[1], interactive_reply);
    assert_eq!(delivered[2], bulk_frame);
}

#[test]
fn pool_slot_three_slot_ring_blocks_reuse_until_release_and_rejects_stale_gen() {
    let mut ring = PoolSlotRing::new(42);
    let s0 = ring.try_acquire(1024).unwrap();
    assert_eq!(
        (s0.pool, s0.slot, s0.generation, s0.first_bind),
        (42, 0, 1, true)
    );
    let s1 = ring.try_acquire(1024).unwrap();
    assert_eq!((s1.slot, s1.generation, s1.first_bind), (1, 1, true));
    let s2 = ring.try_acquire(1024).unwrap();
    assert_eq!((s2.slot, s2.generation, s2.first_bind), (2, 1, true));

    // All 3 slots in-flight: 4th acquire MUST return None (no overwrite / no ABA)!
    assert_eq!(ring.in_flight_count(), 3);
    assert!(ring.try_acquire(1024).is_none());

    // Reject wrong pool, out-of-range slot, and stale/wrong generation.
    assert_eq!(ring.release(99, 0, 1), Err(PoolReleaseError::WrongPool));
    assert_eq!(ring.release(42, 3, 1), Err(PoolReleaseError::InvalidSlot));
    assert_eq!(
        ring.release(42, 1, 99),
        Err(PoolReleaseError::StaleGeneration {
            expected: 1,
            got: 99
        })
    );

    // Release slot 1 (gen=1); re-acquire yields slot 1 with bumped gen=2 and first_bind=false.
    ring.release(42, 1, 1).unwrap();
    assert_eq!(ring.release(42, 1, 1), Err(PoolReleaseError::NotInFlight));
    let s1_reused = ring.try_acquire(2048).unwrap();
    assert_eq!(
        (s1_reused.slot, s1_reused.generation, s1_reused.first_bind),
        (1, 2, false)
    );

    // Stale gen=1 on slot 1 MUST now be rejected!
    assert_eq!(
        ring.release(42, 1, 1),
        Err(PoolReleaseError::StaleGeneration {
            expected: 2,
            got: 1
        })
    );
    ring.release(42, 1, 2).unwrap();
}

#[cfg(unix)]
#[test]
fn unix_scm_rights_passes_sealed_region_fd_with_bku2_chunk() {
    use std::io::Read;
    use std::os::unix::net::UnixStream;

    let (tx_sock, rx_sock) = UnixStream::pair().unwrap();
    let (r_pipe, mut w_pipe) = UnixStream::pair().unwrap();
    std::io::Write::write_all(&mut w_pipe, b"zero-copy-region-bytes").unwrap();
    drop(w_pipe);

    let frame = Frame::BlobData(BlobData {
        req_id: 7,
        hash: [0xfe; 32],
        offset: 0,
        total_len: 22,
        encoding: 0,
        payload: BlobPayload::RegionFd {
            map_len: 4096,
            slice_offset: 0,
            slice_len: 22,
        },
    });
    let mut sched = PriorityScheduler::new();
    let dup = duplicate_fd(std::os::fd::AsFd::as_fd(&r_pipe)).unwrap();
    drop(r_pipe);
    sched
        .enqueue_with_fd(&frame, PRIO_INTERACTIVE, Some(7), dup)
        .unwrap();

    let chunk = sched.pop_next_chunk().unwrap().unwrap();
    assert!(chunk.header.has_scm_fd());
    write_chunk_unix(&tx_sock, &chunk).unwrap();

    let (hdr, payload, fd_opt) = recv_chunk_unix(&rx_sock).unwrap().unwrap();
    assert!(hdr.has_scm_fd());
    let mut asm = ChunkAssembler::new();
    let inbound = asm.push_chunk(hdr, &payload, fd_opt).unwrap().unwrap();
    assert_eq!(inbound.frame, frame);
    let received_fd = inbound.scm_fd.expect("expected attached SCM_RIGHTS fd");
    let mut received_stream = UnixStream::from(received_fd);
    let mut buf = Vec::new();
    received_stream.read_to_end(&mut buf).unwrap();
    assert_eq!(buf, b"zero-copy-region-bytes");
}

#[test]
fn rejects_nonfinite_floats_oversized_bulk_chunks_and_trailing_bytes() {
    // Oversized Bulk chunk (> 65536 bytes) MUST fail-closed on both encode and decode.
    let bad_hdr = ChunkHeader {
        frame_kind: FrameKind::BlobData,
        prio: PRIO_BULK,
        chunk_flags: CHUNK_FLAG_FIRST | CHUNK_FLAG_LAST,
        lane: Lane::Bulk,
        stream_id: 1,
        chunk_len: (BULK_MAX_CHUNK_LEN as u32) + 1,
    };
    assert!(bad_hdr.to_bytes().is_err());
    let mut raw_hdr = [0u8; CHUNK_HEADER_LEN];
    raw_hdr[0] = FrameKind::BlobData.as_u8();
    raw_hdr[1] = PRIO_BULK;
    raw_hdr[2] = CHUNK_FLAG_FIRST | CHUNK_FLAG_LAST;
    raw_hdr[3] = Lane::Bulk.as_u8();
    raw_hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
    raw_hdr[8..12].copy_from_slice(&((BULK_MAX_CHUNK_LEN as u32) + 1).to_le_bytes());
    assert!(ChunkHeader::from_bytes(&raw_hdr).is_err());

    // Non-finite f32 in DragHandle MUST fail-closed.
    let bad_drag = ActionCall::DragHandle {
        ext_id: "baku.humanoid".into(),
        handle_id: "l_wrist".into(),
        phase: 1,
        mode: 0,
        pos: [f32::NAN, 0.0, 1.0],
        rot: [0.0, 0.0, 0.0, 1.0],
    };
    assert!(bad_drag.encode_args().is_err());

    // Trailing byte on Hello MUST fail-closed.
    let mut hello_bytes = Frame::Hello(Hello::new(ALL_LOCAL_CAPS, Vec::new()))
        .encode_payload()
        .unwrap();
    hello_bytes.push(0);
    assert!(Frame::decode_payload(FrameKind::Hello, &hello_bytes).is_err());
}

#[test]
fn bku2_qoi_encoding_roundtrips_zero_png_on_cycles_and_blob_data() {
    use ba_ui_rpc::bku2::{
        CyclesProgressiveMeta, ENCODING_QOI, Ephemeral, EphemeralKind, EphemeralPayload,
        RASTER_FMT_QOI, Topic,
    };
    use ba_ui_rpc::qoi::{QOI_MAGIC, decode_rgba8, encode_rgba8};

    let w = 320u32;
    let h = 180u32;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 255) / w) as u8;
            let g = ((y * 255) / h) as u8;
            let b = ((x ^ y) & 0xff) as u8;
            let a = if (x + y) % 17 == 0 { 180u8 } else { 255u8 };
            rgba.extend_from_slice(&[r, g, b, a]);
        }
    }

    let qoi_bytes = encode_rgba8(w, h, &rgba, 0).expect("encode QOI");
    assert_eq!(&qoi_bytes[..4], &QOI_MAGIC);
    assert_ne!(&qoi_bytes[..4], b"\x89PNG", "BKU2 must never emit PNG");

    let meta = CyclesProgressiveMeta {
        spp: 16,
        max_spp: 64,
        width: w,
        height: h,
        format: RASTER_FMT_QOI,
    };
    let eph = Frame::Ephemeral(Ephemeral {
        topic: Topic::CyclesLive,
        key: 0,
        seq: 4,
        acked_seq: 9,
        trace_id: 0xABCD_1234,
        kind: EphemeralKind::CyclesProgressive,
        meta: meta.to_bytes().to_vec(),
        payload: EphemeralPayload::Inline(qoi_bytes.clone()),
    });
    let raw_eph = eph.encode_payload().unwrap();
    let dec_eph = Frame::decode_payload(FrameKind::Ephemeral, &raw_eph).unwrap();
    let Frame::Ephemeral(dec_eph_inner) = dec_eph else {
        panic!("expected Ephemeral");
    };
    let dec_meta = CyclesProgressiveMeta::from_bytes(&dec_eph_inner.meta).unwrap();
    assert_eq!(dec_meta, meta);
    let EphemeralPayload::Inline(dec_qoi) = dec_eph_inner.payload else {
        panic!("expected Inline QOI");
    };
    let img = decode_rgba8(&dec_qoi).unwrap();
    assert_eq!(img.width, w);
    assert_eq!(img.height, h);
    assert_eq!(img.pixels, rgba);

    let blob = Frame::BlobData(BlobData {
        req_id: 77,
        hash: [0x55; 32],
        offset: 0,
        total_len: qoi_bytes.len() as u64,
        encoding: ENCODING_QOI,
        payload: BlobPayload::Inline(qoi_bytes),
    });
    let raw_blob = blob.encode_payload().unwrap();
    let dec_blob = Frame::decode_payload(FrameKind::BlobData, &raw_blob).unwrap();
    assert_eq!(dec_blob, blob);
}