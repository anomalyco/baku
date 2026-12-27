//! Exercise the public codecs, including arbitrary stream fragmentation,
//! payload boundaries, correlated ids and the broker's streaming decoder.
use ba_ui_rpc::binary::*;
use serde_json::json;
use tear_pbt::prelude::*;

fn dynamic(bytes: &[u8]) -> BinVal {
    BinVal::Map(
        [(
            "key".into(),
            BinVal::Array(vec![
                BinVal::Null,
                BinVal::Bool(bytes[0] & 1 != 0),
                BinVal::I64(-i64::from(bytes[1])),
                BinVal::F64(f64::from(bytes[2]) / 3.),
                BinVal::Str(format!("🎬{}", bytes[3])),
                BinVal::Bytes(bytes.to_vec()),
            ]),
        )]
        .into(),
    )
}

#[tear_pbt::test(profile = "pr")]
fn requests() {
    property(r#gen::vec(r#gen::u8_range(0..=255), 4..=128), |_, b| {
        let session = || format!("s{}", b[0]);
        let name = || format!("光{}", b[1]);
        let id = u32::from_le_bytes(b[..4].try_into().unwrap());
        let f = i32::from(b[1]);
        let flag = b[2] & 1 != 0;
        for call in [
            Call::List {},
            Call::Watch {
                session: session(),
                interval_ms: 16 + u32::from(b[2]),
            },
            Call::Snapshot { session: session() },
            Call::Preview {
                session: session(),
                width: 64 + u32::from(b[0]),
                height: 64,
                camera: flag.then(name),
            },
            Call::SetFrame {
                session: session(),
                frame: -f,
            },
            Call::PlaybackPack {
                session: session(),
                frame_start: flag.then_some(-f),
                frame_end: Some(f),
                include_skin: Some(flag),
            },
            Call::ExtList { session: session() },
            Call::ExtPanel {
                session: session(),
                id: name(),
                selection: vec![name(); usize::from(b[0] % 5)],
            },
            Call::ExtInvoke {
                session: session(),
                id: name(),
                operation: "act".into(),
                input: dynamic(&b),
            },
            Call::Lint {
                session: session(),
                include_static: flag,
                top: 1 + u32::from(b[1]),
                rig: b[3] & 1 != 0,
            },
        ] {
            let token = flag.then_some("token");
            let peer = (!flag).then_some("destination");
            let wire = call.request(id, token, peer).unwrap();
            let mut input = wire.as_slice();
            assert_eq!(detect(&mut input).unwrap(), Preface::Binary);
            let r = Request::read(&mut input, 4096).unwrap();
            assert!(input.is_empty());
            assert_eq!(r.id, id);
            assert_eq!(r.token.as_deref(), token);
            assert_eq!(r.peer.as_deref(), peer);
            assert_eq!(r.call, call);
            let end = 4 + (id as usize % (wire.len() - 4));
            assert!(Request::read(&mut &wire[4..end], 4096).is_err());
        }
    })
    .seed(0x424b5531)
    .property_id("P-BINARY-CALLS")
    .title("all session requests preserve typed inputs and routing")
    .check();
}

fn frames(b: &[u8]) -> Vec<Frame> {
    let flag = b[0] & 1 != 0;
    let f = i32::from(b[0]);
    let name = format!("🎬{}", b[1]);
    let m = [f as f32; 16];
    let hash = [b[2]; 32];
    let camera = Camera {
        name: 0,
        matrix_world: m,
        lens_mm: 35.,
        sensor_width_mm: 36.,
        ortho_scale: 1.,
        clip_start: 0.1,
        clip_end: 200.,
        flags: b[0] % 4,
    };
    let delta = Delta {
        revision: f as u64,
        frame: f,
        start: -f,
        end: f,
        fps: 24.,
        sections: 511,
        strings: vec![name.clone(), "group".into()],
        camera: flag.then(|| camera.clone()),
        cameras: vec![camera],
        objects: vec![Object {
            name: 0,
            matrix: flag.then_some(m),
            hash: Some(hash),
            color: flag.then_some([1.; 4]),
            visible: flag,
            polygons: None,
        }],
        removed: vec![1],
        entities: vec![Entity {
            name: 0,
            kind: b[2] % 10,
            parent: u32::MAX,
            collections: vec![1],
        }],
        blend_path: Some(1),
        subscription: Some(1),
        meshes: 1,
    };
    let pack = Pack {
        revision: f as u64,
        start: 1,
        end: 1,
        fps: 24.,
        frames: 1,
        strings: vec![name.clone()],
        objects: vec![0],
        cameras: vec![0],
        rigs: vec![Rig {
            name: 0,
            bones: vec![0],
        }],
        skins: vec![Skin {
            object: 0,
            hash,
            rig: 0,
            vertices: 1,
            bind: m,
            mesh_to_rig: m,
            preserve_volume: flag,
        }],
        include_skin: true,
    };
    let panel = json!({"schema":"baku.panel/1","sections":[{"id":"main","title":name,"controls":[
        {"type":"slider","id":"x","label":"X","op":"set","param":"x","value":f,"min":0,"max":256,"step":1},
        {"type":"toggle","id":"y","label":"Y","op":"set","param":"y","value":flag},
        {"type":"select","id":"z","label":"Z","op":"set","param":"z","value":name,"options":[{"value":name,"label":"Z"}]},
        {"type":"color","id":"c","label":"C","op":"set","param":"c","value":[0.1,0.2,1]},
        {"type":"button","id":"b","label":"B","op":"set","input":{"x":f}},
        {"type":"readonly","id":"r","label":"R","value":name}]}]});
    let mut frames = vec![];
    for response in [
        Response::Error {
            code: "err".into(),
            message: name.clone(),
            fix_hint: String::new(),
        },
        Response::Heartbeat {},
        Response::List {
            sessions: vec![Session {
                name: name.clone(),
                peer: "here".into(),
                blend_path: name.clone(),
                dirty: flag,
                frame: f,
                readonly: flag,
            }],
        },
        Response::Scene { delta },
        Response::Preview { mime: b[1] % 2 },
        Response::SetFrame {
            frame: -f,
            revision: f as u64,
        },
        Response::PlaybackPack { pack },
        Response::ExtList {
            extensions: vec![Extension {
                id: name.clone(),
                version: "1".into(),
                summary: name.clone(),
                operations: vec![name.clone()],
                panel: Some(PanelSpec {
                    title: name.clone(),
                    icon: None,
                    state_op: name.clone(),
                    overlay_op: None,
                    drag_op: None,
                    select_op: None,
                    actions: vec![],
                }),
            }],
        },
        from_header(&panel).unwrap(),
        Response::ExtInvoke {
            ok: flag,
            revision: f as u64,
            output: dynamic(b),
        },
        Response::Lint {
            errors: 1,
            warnings: 0,
            strings: vec![name],
            findings: vec![Finding {
                severity: b[0] % 3,
                code: 0,
                message: 0,
                triangle: f,
                objects: vec![0],
            }],
        },
    ] {
        let mut meshes = vec![];
        let buffers = match &response {
            Response::Scene { .. } => {
                meshes.push(Mesh {
                    hash,
                    len: b.len() as u32,
                });
                vec![b.to_vec()]
            }
            Response::Preview { .. } => vec![b.to_vec()],
            Response::PlaybackPack { pack } => vec![vec![b[0]; pack.layout().unwrap().bytes]],
            _ => vec![],
        };
        frames.push(Frame {
            response,
            meshes,
            buffers,
        });
    }
    frames
}

#[tear_pbt::test(profile = "pr")]
fn responses() {
    property(r#gen::vec(r#gen::u8_range(0..=255), 4..=128), |_, b| {
        let id = u32::from_le_bytes(b[..4].try_into().unwrap());
        for frame in frames(&b) {
            let mut wire = vec![];
            frame.write(&mut wire, id).unwrap();
            assert_eq!(
                wire.len(),
                12 + u32::from_le_bytes(wire[8..12].try_into().unwrap()) as usize
            );
            let mut input = wire.as_slice();
            let mut copy = vec![];
            Metadata::read(&mut input, id)
                .unwrap()
                .relay(id, &mut input, &mut copy)
                .unwrap();
            assert!(input.is_empty());
            assert_eq!(wire, copy);
            let mut r =
                std::io::BufReader::with_capacity(1 + usize::from(b[0] % 8), wire.as_slice());
            assert_eq!(Frame::read(&mut r, id).unwrap(), frame);
            let cut = id as usize % wire.len();
            assert!(Frame::read(&mut &wire[..cut], id).is_err());
            let index = usize::from(b[1]) % wire.len();
            wire[index] ^= b[2];
            let _ = Frame::read(&mut wire.as_slice(), id);
        }
    })
    .seed(0x424b5532)
    .property_id("P-BINARY-FRAMES")
    .title("every binary reply round trips across a bounded streaming relay")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn malformed() {
    property(r#gen::vec(r#gen::u8_range(0..=255), 4..=512), |_, b| {
        // Force random bytes into the body parsers as well as the envelope.
        let _ = Frame::read(&mut b.as_slice(), 0);
        let _ = Request::read(&mut b.as_slice(), 4096);
        let mut wire = vec![b[0] % 11 + 0x80, 0, 0, 0, 0, 0, 0, 0];
        wire.extend((b.len() as u32).to_le_bytes());
        wire.extend(&b);
        let _ = Frame::read(&mut wire.as_slice(), 0);
        wire[0] = 1 + b[0] % 10;
        let _ = Request::read(&mut wire.as_slice(), 4096);
        wire[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Request::read(&mut wire.as_slice(), 4096).is_err());
        wire[0] = 0x89;
        assert!(Frame::read(&mut wire.as_slice(), 0).is_err());
        let mut body = vec![1, 0, 0, 0, 0, 0, 0, 0, 0];
        for _ in 0..MAX_DEPTH + usize::from(b[2]) {
            body.extend([6, 1, 0, 0, 0]);
        }
        body.push(0);
        wire.truncate(8);
        wire.extend((body.len() as u32).to_le_bytes());
        wire.extend(body);
        assert!(Frame::read(&mut wire.as_slice(), 0).is_err());
    })
    .seed(0x424b5533)
    .property_id("P-BINARY-BOUNDS")
    .title("random, oversized and nested bodies are bounded")
    .check();
}

use ba_ui_rpc::bku2;

fn call_list(b: &[u8]) -> Vec<Call> {
    let session = format!("光{}", b[0]);
    let name = format!("光{}", b[1]);
    let flag = b[2] & 1 != 0;
    let frame = i32::from(b[3]);
    let project = "0123456789abcdef".repeat(2);
    vec![
        Call::FarmWatch {},
        Call::EditPeers {},
        Call::EditPeerNames {},
        Call::EditListProjects {},
        Call::EditSnapshot {
            project_id: project.clone(),
            since_rev: flag.then_some(9),
        },
        Call::EditFrame {
            project_id: project.clone(),
            shot: "shot".into(),
            take: "take".into(),
            source_frame: frame,
            max_width: 640,
            max_height: 480,
            format: b[0] % 4,
            slot: b[1] % 2,
            generation: 7,
            prefetch: flag,
            client_id: 9,
        },
        Call::EditApply {
            project_id: project.clone(),
            expected_rev: 4,
            client_op_id: "op-1".into(),
            op: EditOp::TakeAdd {
                shot: "s".into(),
                take: "t".into(),
                from_take: "u".into(),
            },
        },
        Call::EditBuild {
            project_id: project.clone(),
            expected_rev: 2,
        },
        Call::EditBuildStatus {
            project_id: project,
        },
        Call::List {},
        Call::Watch {
            session: session.clone(),
            interval_ms: 16 + u32::from(b[2]),
        },
        Call::Snapshot {
            session: session.clone(),
        },
        Call::Preview {
            session: session.clone(),
            width: 64 + u32::from(b[0]),
            height: 64,
            camera: flag.then(|| name.clone()),
        },
        Call::SetFrame {
            session: session.clone(),
            frame: -frame,
        },
        Call::PlaybackPack {
            session: session.clone(),
            frame_start: flag.then_some(-frame),
            frame_end: Some(frame),
            include_skin: Some(flag),
        },
        Call::ExtList {
            session: session.clone(),
        },
        Call::ExtPanel {
            session: session.clone(),
            id: name.clone(),
            selection: vec![name.clone(); usize::from(b[0] % 3)],
        },
        Call::ExtInvoke {
            session: session.clone(),
            id: name.clone(),
            operation: "act".into(),
            input: dynamic(b),
        },
        Call::Lint {
            session: session.clone(),
            include_static: flag,
            top: 1 + u32::from(b[1]),
            rig: b[3] & 1 != 0,
        },
        Call::ExtOverlay {
            session: session.clone(),
            id: name.clone(),
            selection: vec![name.clone()],
        },
        Call::AnimKeysList {
            session: session.clone(),
        },
        Call::AnimKeysEdit {
            session: session.clone(),
            operation: "set".into(),
            input: dynamic(b),
        },
        Call::SessionInfo {
            session: session.clone(),
            want_digest: flag,
            camera: flag.then(|| name.clone()),
        },
        Call::RenderFrame {
            session: session.clone(),
            frame,
            width: 64,
            height: 64,
            percentage: 100,
            samples: 2,
            engine: b[0] % 4,
            device: b[1] % 5,
            file_format: b[2] % 3,
            film_transparent: flag,
            camera: flag.then(|| name.clone()),
            scene: None,
            passes: vec!["Combined".into()],
            path: Some("out/frame.png".into()),
            use_cache: flag,
        },
        Call::RenderSequence {
            session: session.clone(),
            start: Some(-1),
            end: Some(1),
            step: Some(1),
            frames: vec![-1, 0, 1],
            width: 64,
            height: 64,
            percentage: 100,
            samples: 2,
            engine: b[0] % 4,
            device: b[1] % 5,
            file_format: b[2] % 3,
            film_transparent: flag,
            camera: None,
            scene: Some("Main".into()),
            passes: vec!["Combined".into()],
            output_dir: Some("out/seq".into()),
            use_cache: flag,
        },
        Call::ProgramRun {
            session,
            mode: b[0] % 3,
            program: match b[0] % 3 {
                0 => "/tmp/program.blood".into(),
                1 => "C.scene".into(),
                _ => "plugin.so".into(),
            },
            cwd: "/tmp/work".into(),
            inputs: vec!["scene.blend".into(), "rig.blend".into()],
            args: vec![
                ProgramArg {
                    key: "frame".into(),
                    value: "1".into(),
                },
                ProgramArg {
                    key: "quality".into(),
                    value: if flag { "high" } else { "fast" }.into(),
                },
            ],
            denoise: flag,
            include_qa: !flag,
        },
    ]
}

fn extra_frames(b: &[u8]) -> Vec<Frame> {
    let frame = i32::from(b[0]);
    let name = format!("🎬{}", b[1]);
    let project = "ab".repeat(16);
    let job = EditJob {
        id: 1,
        revision: 2,
        state: 1,
        progress: 500,
        error: String::new(),
        hash: "00".repeat(32),
    };
    let view = EditView {
        revision: 4,
        label: name.clone(),
        timeline: name.clone(),
        editable: true,
        fps_num: 24,
        fps_den: 1,
        total_frames: 10,
        width: 64,
        height: 64,
        clips: vec![EditClip {
            id: name.clone(),
            shot: "s1".into(),
            start: 1,
            end: 2,
            source_in: 1,
            ramp: vec![EditKnot {
                record: 1,
                source: 2,
            }],
        }],
        shots: vec![EditShot {
            id: "s1".into(),
            pick: "t1".into(),
            retake: false,
            takes: vec![EditTake {
                id: "t1".into(),
                start: 1,
                end: 2,
                registered: true,
                camera: name.clone(),
                lens: 35.,
                objects: vec![name.clone()],
                ranges: vec![EditRange { start: 1, end: 2 }],
            }],
        }],
        stems: vec![EditStem {
            id: "audio".into(),
            start: 0,
            duration: 1000,
            gain: 1.,
            peaks: vec![1, 2],
        }],
        job: job.clone(),
    };
    let responses = vec![
        (
            Response::SessionInfo {
                session_id: name.clone(),
                pid: 4242,
                producer_generation: 7,
                scene: name.clone(),
                filepath: "/tmp/shot.blend".into(),
                dirty: b[2] & 1 != 0,
                sequence_digest: Some("00".repeat(32)),
            },
            vec![],
        ),
        (
            Response::RenderFrame {
                path: "out/frame.png".into(),
                frame,
                width: 64,
                height: 64,
                file_format: b[0] % 3,
                bytes: 1024,
                producer_generation: 7,
                cached: b[1] & 1 != 0,
            },
            vec![],
        ),
        (
            Response::RenderSequence {
                sequence_digest: "00".repeat(32),
                producer_generation: 7,
                cached_count: 2,
                rendered_count: 1,
                frames: vec![RenderedFrame {
                    frame,
                    path: name.clone(),
                    cached: true,
                }],
            },
            vec![],
        ),
        (
            Response::AnimKeysList {
                active_clip: name.clone(),
                tracks: vec![AnimTrack {
                    actor: name.clone(),
                    clip: name.clone(),
                    length: 24,
                    fps: 24.,
                    looping: true,
                    keys: vec![AnimKey {
                        frame: 1,
                        author: 1,
                        ease_in: 2,
                        ease_out: 3,
                    }],
                    sparkline: vec![0.1, 0.2, -0.3],
                }],
            },
            vec![],
        ),
        (
            Response::AnimKeysEdit {
                ok: b[2] & 1 != 0,
                revision: 8,
                output: dynamic(b),
            },
            vec![],
        ),
        (
            Response::ExtPanel {
                sections: vec![],
                toolbar: vec![],
                drawer: None,
                inspector: None,
            },
            vec![],
        ),
        (
            Response::ExtOverlay {
                show_joints: true,
                studio_floor: false,
                bones: vec![OverlayBone {
                    a: [0., 1., 2.],
                    b: [3., 4., 5.],
                    color: 7,
                    width: 0.5,
                }],
                handles: vec![OverlayHandle {
                    id: name.clone(),
                    label: name.clone(),
                    pos: [0., 0., 0.],
                    rot: [0., 0., 0., 1.],
                    color: 7,
                    radius: 0.1,
                    pinned: true,
                    selected: false,
                    gizmo: 1,
                }],
            },
            vec![],
        ),
        (
            Response::ProgramRun {
                cache_hit: b[2] & 1 != 0,
                compile_ms: 1.5,
                dlopen_exec_ms: 2.5,
                sync_ms: 0.5,
                flush_ms: 0.25,
                worker_render_ms: 6.75,
                worker_pid: 4242,
                artifact_hash: "00".repeat(32),
            },
            vec![],
        ),
        (
            Response::EditPeers {
                peers: vec!["peer".into()],
            },
            vec![],
        ),
        (
            Response::EditListProjects {
                projects: vec![EditCard {
                    project_id: project.clone(),
                    display_name: name.clone(),
                    host_label: "here".into(),
                    revision: 3,
                    fps_num: 24,
                    fps_den: 1,
                    total_frames: 10,
                    shot_count: 2,
                    upgraded_count: 1,
                    editable: true,
                    last_modified_unix: 1234,
                    poster: vec![1, 2, 3],
                }],
            },
            vec![],
        ),
        (
            Response::EditSnapshot {
                snapshot: Some(view),
            },
            vec![],
        ),
        (Response::EditSnapshot { snapshot: None }, vec![]),
        (
            Response::EditFrame {
                width: 4,
                height: 4,
                format: 0,
                source_frame: frame,
                slot: 0,
                generation: 7,
                byte_len: 48,
            },
            vec![vec![b[3]; 48]],
        ),
        (
            Response::EditApply {
                new_rev: 5,
                op: EditOp::FlagRetake { shot: "s1".into() },
            },
            vec![],
        ),
        (Response::EditBuild { job: job.clone() }, vec![]),
        (Response::EditBuildStatus { job }, vec![]),
        (
            Response::EditPeerNames {
                names: vec![EditPeer {
                    peer: "peer".into(),
                    name: "Peer".into(),
                }],
            },
            vec![],
        ),
        (Response::FarmWatch {}, vec![vec![b[0]; 44]]),
    ];
    responses
        .into_iter()
        .map(|(response, buffers)| Frame {
            response,
            meshes: vec![],
            buffers,
        })
        .collect()
}

#[test]
fn program_run_validation_and_all_requests_round_trip() {
    let b: Vec<u8> = (0u8..=80).collect();
    let id = u32::from_le_bytes([0x11, 0x22, 0x33, 0x44]);
    for call in call_list(&b) {
        for (token, peer) in [
            (None, None),
            (Some("token"), None),
            (None, Some("destination")),
        ] {
            let wire = call.request(id, token, peer).unwrap();
            let mut input = wire.as_slice();
            assert_eq!(detect(&mut input).unwrap(), Preface::Binary);
            let r = Request::read(&mut input, 4096).unwrap();
            assert!(input.is_empty());
            assert_eq!(
                (r.id, r.token.as_deref(), r.peer.as_deref(), &r.call),
                (id, token, peer, &call)
            );
            for cut in 0..wire.len() {
                if cut < 4 {
                    assert!(
                        !matches!(detect(&mut &wire[..cut]).ok(), Some(Preface::Binary)),
                        "short magic accepted at {cut}"
                    );
                    continue;
                }
                assert!(
                    Request::read(&mut &wire[4..cut], 4096).is_err(),
                    "truncated request at {cut} for {call:?}"
                );
            }
            let mut trailing = wire.clone();
            let len = u32::from_le_bytes(trailing[8..12].try_into().unwrap());
            trailing[8..12].copy_from_slice(&(len + 1).to_le_bytes());
            trailing.push(0);
            assert!(Request::read(&mut &trailing[..], 4096).is_err());
            let mut unknown = wire.clone();
            unknown[4] = 0x7f;
            assert!(Request::read(&mut &unknown[..], 4096).is_err());
            let mut reserved = wire.clone();
            reserved[6] = 1;
            assert!(Request::read(&mut &reserved[..], 4096).is_err());
            let mut huge = wire.clone();
            huge[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
            assert!(Request::read(&mut &huge[..], 4096).is_err());
        }
    }
    // ProgramRun mode and field bounds are enforced on the codec.
    let base = Call::ProgramRun {
        session: "s".into(),
        mode: 0,
        program: "prog.blood".into(),
        cwd: "/tmp".into(),
        inputs: vec!["in.blend".into()],
        args: vec![ProgramArg {
            key: "k".into(),
            value: "v".into(),
        }],
        denoise: false,
        include_qa: true,
    };
    assert!(base.request(1, None, None).is_ok());
    let prog = |change: fn(&mut Call)| {
        let mut call = base.clone();
        change(&mut call);
        call
    };
    let mut bad_calls = vec![
        prog(|c| {
            if let Call::ProgramRun { mode, .. } = c {
                *mode = 3;
            }
        }),
        prog(|c| {
            if let Call::ProgramRun { mode, program, .. } = c {
                *mode = 1;
                program.clear();
            }
        }),
        prog(|c| {
            if let Call::ProgramRun { program, .. } = c {
                *program = "bad\0prog".into();
            }
        }),
        prog(|c| {
            if let Call::ProgramRun { inputs, .. } = c {
                *inputs = vec![String::new()];
            }
        }),
    ];
    let mut arg_call = base.clone();
    if let Call::ProgramRun { args, .. } = &mut arg_call {
        args[0].key.clear();
    }
    bad_calls.push(arg_call);
    for bad in bad_calls {
        assert!(bad.request(1, None, None).is_err(), "{bad:?}");
    }
}

#[test]
fn every_response_variant_round_trips_and_streams_interleave() {
    let b: Vec<u8> = (1u8..=90).collect();
    let id = 700;
    let mut all = extra_frames(&b);
    all.extend(frames(&b));
    let frames = all;
    let mut stream = Vec::new();
    let mut ids = Vec::new();
    for (i, frame) in frames.iter().enumerate() {
        let frame_id = id + i as u32;
        ids.push(frame_id);
        frame.write(&mut stream, frame_id).unwrap();
    }
    let mut reader = std::io::BufReader::with_capacity(3, stream.as_slice());
    for (i, expected) in frames.iter().enumerate() {
        let got = Frame::read(&mut reader, ids[i]).unwrap();
        assert_eq!(&got, expected, "frame {i}");
    }
    assert!(Frame::read(&mut reader, id).is_err());
    // A garbage header between two otherwise valid frames is rejected.
    let mut interleaved = Vec::new();
    frames[0].write(&mut interleaved, 11).unwrap();
    interleaved.extend_from_slice(&[0x7f, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0]);
    frames[1].write(&mut interleaved, 12).unwrap();
    let mut input = interleaved.as_slice();
    assert_eq!(Frame::read(&mut input, 11).unwrap(), frames[0]);
    assert!(Frame::read(&mut input, 12).is_err());
    // Every byte flipped in a frame either fails or re-encodes canonically.
    for (i, frame) in frames.iter().enumerate() {
        let frame_id = id + i as u32;
        let mut wire = Vec::new();
        frame.write(&mut wire, frame_id).unwrap();
        for cut in 0..wire.len() {
            assert!(
                Frame::read(&mut &wire[..cut], frame_id).is_err(),
                "truncated frame {i} at {cut}"
            );
        }
        for pos in 0..wire.len() {
            let mut bad = wire.clone();
            bad[pos] ^= 1 << (pos % 8);
            let mut cursor = bad.as_slice();
            if let Ok(decoded) = Frame::read(&mut cursor, frame_id)
                && cursor.is_empty()
            {
                let mut rewritten = Vec::new();
                decoded.write(&mut rewritten, frame_id).unwrap();
                assert_eq!(rewritten, bad, "non-canonical frame {i} at byte {pos}");
            }
        }
    }
    // ProgramRun response tolerates only finite timing fields.
    let finite = Response::ProgramRun {
        cache_hit: false,
        compile_ms: 1.,
        dlopen_exec_ms: 2.,
        sync_ms: 3.,
        flush_ms: 4.,
        worker_render_ms: 5.,
        worker_pid: 6,
        artifact_hash: "00".repeat(32),
    };
    let body = finite.encode_body().unwrap();
    let (decoded, used) = Response::decode_body_prefix(0x9b, &body).unwrap();
    assert_eq!((decoded, used), (finite, body.len()));
    let mut wire = Vec::new();
    wire.extend_from_slice(&[0x9b, 0, 0, 0]);
    wire.extend_from_slice(&9u32.to_le_bytes());
    wire.extend_from_slice(&(body.len() as u32).to_le_bytes());
    wire.extend_from_slice(&body);
    assert!(Frame::read(&mut wire.as_slice(), 9).is_ok());
    let mut nan_body = body.clone();
    let at = nan_body
        .windows(8)
        .position(|w| w == 1.0f64.to_le_bytes())
        .unwrap();
    nan_body[at..at + 8].copy_from_slice(&f64::NAN.to_le_bytes());
    let mut nan_wire = vec![0x9b, 0, 0, 0];
    nan_wire.extend_from_slice(&9u32.to_le_bytes());
    nan_wire.extend_from_slice(&(nan_body.len() as u32).to_le_bytes());
    nan_wire.extend_from_slice(&nan_body);
    assert!(Frame::read(&mut nan_wire.as_slice(), 9).is_err());
    assert!(
        Response::ProgramRun {
            cache_hit: false,
            compile_ms: f64::NAN,
            dlopen_exec_ms: 2.,
            sync_ms: 3.,
            flush_ms: 4.,
            worker_render_ms: 5.,
            worker_pid: 6,
            artifact_hash: "00".repeat(32),
        }
        .encode_body()
        .is_err()
    );
}

#[test]
fn binary_preface_detection_and_bounded_lengths() {
    let call = Call::List {};
    let wire = call.request(0x01020304, Some("tok"), None).unwrap();
    let mut input = wire.as_slice();
    assert_eq!(detect(&mut input).unwrap(), Preface::Binary);
    let r = Request::read(&mut input, 4096).unwrap();
    assert_eq!(r.token.as_deref(), Some("tok"));

    let mut legacy = Vec::new();
    legacy.extend_from_slice(b"BAKU");
    legacy.push(1);
    legacy.extend_from_slice(&wire[4..]);
    let mut input = legacy.as_slice();
    assert_eq!(detect(&mut input).unwrap(), Preface::Binary);
    assert_eq!(Request::read(&mut input, 4096).unwrap(), r);
    let mut bad_version = legacy.clone();
    bad_version[4] = 2;
    assert!(detect(&mut bad_version.as_slice()).is_err());
    assert_eq!(
        detect(&mut b"BKUX....".as_slice()).unwrap(),
        Preface::Legacy(*b"BKUX")
    );
    assert_eq!(detect(&mut b"".as_slice()).unwrap(), Preface::Eof);
    assert!(detect(&mut b"BK".as_slice()).is_err());
    assert_eq!(
        detect(&mut b"BKU2rest".as_slice()).unwrap(),
        Preface::BinaryV2
    );

    // Oversized envelope lengths are rejected before allocating any body.
    for len in [u32::MAX, u32::MAX - 1, MAX_FRAME_BYTES as u32 + 1] {
        let mut header = vec![0x81, 0, 0, 0];
        header.extend_from_slice(&7u32.to_le_bytes());
        header.extend_from_slice(&len.to_le_bytes());
        assert!(Metadata::read(&mut header.as_slice(), 7).is_err());
        assert!(Frame::read(&mut header.as_slice(), 7).is_err());
        let mut request = vec![0x01, 0, 0, 0];
        request.extend_from_slice(&7u32.to_le_bytes());
        request.extend_from_slice(&len.to_le_bytes());
        assert!(Request::read(&mut request.as_slice(), 4096).is_err());
    }
    let mut mesh = vec![0u8; 32];
    mesh.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(Mesh::read(&mut mesh.as_slice()).is_err());
    mesh[32..].copy_from_slice(&0u32.to_le_bytes());
    assert!(Mesh::read(&mut mesh.as_slice()).is_err());
    // BinVal duplicate keys, huge counts and excessive depth are rejected.
    let ef = |tag: u8, n: u32| {
        let mut v = vec![tag];
        v.extend_from_slice(&n.to_le_bytes());
        v
    };
    let mut bytes_huge = ef(5, u32::MAX);
    assert!(decode_binval_prefix(&bytes_huge).is_err());
    bytes_huge.clear();
    let mut arr_huge = ef(6, u32::MAX);
    assert!(decode_binval_prefix(&arr_huge).is_err());
    arr_huge.clear();
    let mut nested = Vec::new();
    for _ in 0..MAX_DEPTH + 2 {
        nested.extend(ef(6, 1));
    }
    nested.push(0);
    assert!(decode_binval_prefix(&nested).is_err());
    let mut duplicate = vec![7];
    duplicate.extend_from_slice(&2u32.to_le_bytes());
    for _ in 0..2 {
        duplicate.extend_from_slice(&1u32.to_le_bytes());
        duplicate.push(b'k');
        duplicate.push(0);
    }
    assert!(decode_binval_prefix(&duplicate).is_err());
    let mut deep = BinVal::Null;
    for _ in 0..MAX_DEPTH {
        deep = BinVal::Array(vec![deep]);
    }
    assert!(encode_binval(&deep).is_err());
}

fn action_calls() -> Vec<bku2::ActionCall> {
    use bku2::ActionCall::*;
    vec![
        SetFrame { frame: -5 },
        ExtList,
        ExtPanel {
            ext_id: "ext".into(),
            selection: vec!["a".into(), "b".into()],
        },
        ExtOverlay {
            ext_id: "ext".into(),
            selection: vec![],
        },
        ExtInvoke {
            ext_id: "ext".into(),
            operation: "op".into(),
            input: dynamic(&[1, 2, 3, 4]),
        },
        DragHandle {
            ext_id: "ext".into(),
            handle_id: "h".into(),
            phase: 2,
            mode: 1,
            pos: [1., 2., 3.],
            rot: [0., 0., 0., 1.],
        },
        ClipSelect {
            ext_id: "ext".into(),
            actor: "a".into(),
            clip: "c".into(),
        },
        AnimKeysList {
            ext_id: "ext".into(),
        },
        AnimKeysEdit {
            operation: "edit".into(),
            input: BinVal::Map(std::collections::BTreeMap::from([(
                "k".into(),
                BinVal::Bytes(vec![1, 2, 3]),
            )])),
        },
        SceneLint {
            include_static: true,
            top: 10,
            rig: false,
        },
        CyclesPreview {
            width: 64,
            height: 32,
            max_spp: 16,
            camera: Some("Cam".into()),
        },
        PerfDump,
        SessionList,
        ExtStateGet {
            entity: "e".into(),
            slot_id: "s".into(),
        },
        ExtStateSet {
            entity: "e".into(),
            slot_id: "s".into(),
            bytes: vec![9, 8, 7],
        },
        ExtOpCall {
            op_name: "op".into(),
            req: vec![1, 2],
        },
        ExtPanelV2 {
            panel_id: "p".into(),
            entity: "e".into(),
        },
        ExtOverlayV2 {
            overlay_id: "o".into(),
            entity: "e".into(),
            frame: 1.5,
            event: vec![3, 4],
        },
        ExtV2List,
    ]
}

fn bku2_frames(b: &[u8]) -> Vec<bku2::Frame> {
    use bku2::{
        BlobData, BlobKind, BlobPayload, BlobRef, BlobSliceReq, GetBlobs, InlineBlob, StateFrame,
        Topic,
    };
    let name = format!("bku2-{}", b[0]);
    let hash = [b[1]; 32];
    let action_args = action_calls()[9].encode_args().unwrap();
    vec![
        bku2::Frame::Hello(bku2::Hello::new(bku2::ALL_LOCAL_CAPS, vec![1, 2, 3])),
        bku2::Frame::Control(bku2::Control::Subscribe {
            topic: Topic::Scene,
            subject: name.clone(),
            max_hz: 60,
            base_rev: 7,
        }),
        bku2::Frame::Control(bku2::Control::Unsubscribe {
            topic: Topic::Logs,
            subject: name.clone(),
        }),
        bku2::Frame::Control(bku2::Control::Cancel { req_id: 99 }),
        bku2::Frame::Control(bku2::Control::Release {
            pool: 1,
            slot: 2,
            generation: 3,
        }),
        bku2::Frame::Control(bku2::Control::Credit { bytes: 4096 }),
        bku2::Frame::State(StateFrame {
            topic: Topic::Scene,
            rev: 9,
            base_rev: 8,
            acked_seq: 7,
            trace_id: 6,
            actor_role: bku2::ActorRole::Animator,
            superseded: 0,
            body: vec![1, 2, 3, 4],
            refs: vec![BlobRef {
                hash,
                kind: BlobKind::BsgPositions,
                len: 128,
                prio: bku2::PRIO_OUTPUT,
            }],
            inline: vec![InlineBlob {
                hash,
                kind: BlobKind::BmotChunk96,
                data: vec![b[2]; 16],
            }],
        }),
        bku2::Frame::State(StateFrame {
            topic: Topic::AnimTimeline,
            rev: 1,
            base_rev: 0,
            acked_seq: 0,
            trace_id: 0,
            actor_role: bku2::ActorRole::Agent,
            superseded: 1,
            body: vec![],
            refs: vec![],
            inline: vec![],
        }),
        bku2::Frame::GetBlobs(GetBlobs {
            req_id: 12,
            prio: bku2::PRIO_INTERACTIVE,
            items: vec![BlobSliceReq {
                hash,
                offset: 4,
                len: 8,
            }],
        }),
        bku2::Frame::BlobData(BlobData {
            req_id: 12,
            hash,
            offset: 0,
            total_len: 4,
            encoding: bku2::ENCODING_RAW,
            payload: BlobPayload::Inline(vec![1, 2, 3, 4]),
        }),
        bku2::Frame::BlobData(BlobData {
            req_id: 13,
            hash,
            offset: 1,
            total_len: 100,
            encoding: bku2::ENCODING_QOI,
            payload: BlobPayload::RegionFd {
                map_len: 64,
                slice_offset: 4,
                slice_len: 16,
            },
        }),
        bku2::Frame::BlobData(BlobData {
            req_id: 14,
            hash,
            offset: 0,
            total_len: 0,
            encoding: bku2::ENCODING_RAW,
            payload: BlobPayload::Missing,
        }),
        bku2::Frame::Ephemeral(bku2::Ephemeral {
            topic: Topic::CyclesLive,
            key: 3,
            seq: 4,
            acked_seq: 2,
            trace_id: 1,
            kind: bku2::EphemeralKind::CyclesProgressive,
            meta: vec![0; 13],
            payload: bku2::EphemeralPayload::Inline(vec![b[3]; 8]),
        }),
        bku2::Frame::Ephemeral(bku2::Ephemeral {
            topic: Topic::ExtState,
            key: 4,
            seq: 5,
            acked_seq: 3,
            trace_id: 2,
            kind: bku2::EphemeralKind::ExtState,
            meta: vec![9, 8],
            payload: bku2::EphemeralPayload::PoolSlot {
                pool: 1,
                slot: 2,
                generation: 3,
                byte_len: 32,
            },
        }),
        bku2::Frame::Action(bku2::Action {
            seq: 1,
            trace_id: 2,
            topic: Topic::Scene,
            coalesce_key: 0,
            idempotency_key: Some([b[4]; 16]),
            op: bku2::ActionOp::SceneLint.as_u16(),
            args: action_args,
        }),
        bku2::Frame::Action(bku2::Action {
            seq: 2,
            trace_id: 3,
            topic: Topic::Logs,
            coalesce_key: 7,
            idempotency_key: None,
            op: bku2::ActionOp::SessionList.as_u16(),
            args: vec![],
        }),
        bku2::Frame::Reply(bku2::Reply::ok(1, 2, 3, Some(vec![b[5], b[6]]))),
        bku2::Frame::Reply(bku2::Reply::err(4, 5, 6, "E", "message")),
        bku2::Frame::Reply(bku2::Reply::cancelled(7, 8, 9)),
        bku2::Frame::Reply(bku2::Reply::superseded(10, 11, 12)),
    ]
}

fn push_plain(
    asm: &mut bku2::ChunkAssembler,
    header: bku2::ChunkHeader,
    payload: &[u8],
) -> std::io::Result<Option<bku2::InboundFrame>> {
    #[cfg(unix)]
    {
        asm.push_chunk(header, payload, None)
    }
    #[cfg(not(unix))]
    {
        asm.push_chunk(header, payload)
    }
}

#[test]
fn bku2_frames_chunks_and_actions_are_bounded_and_canonical() {
    let b: Vec<u8> = (3u8..=90).collect();
    let frames = bku2_frames(&b);
    let mut stream = Vec::new();
    let mut headers = Vec::new();
    for (i, frame) in frames.iter().enumerate() {
        let payload = frame.encode_payload().unwrap();
        assert!(payload.len() < 4096);
        assert_eq!(
            bku2::Frame::decode_payload(frame.kind(), &payload).unwrap(),
            *frame
        );
        assert_eq!(
            bku2::Frame::decode_payload(frame.kind(), &payload)
                .unwrap()
                .encode_payload()
                .unwrap(),
            payload
        );
        for cut in 0..payload.len() {
            assert!(
                bku2::Frame::decode_payload(frame.kind(), &payload[..cut]).is_err(),
                "truncated BKU2 frame {i} at {cut}"
            );
        }
        let mut appended = payload.clone();
        appended.push(0);
        assert!(bku2::Frame::decode_payload(frame.kind(), &appended).is_err());
        for pos in 0..payload.len() {
            let mut bad = payload.clone();
            bad[pos] ^= 1 << (pos % 8);
            if let Ok(decoded) = bku2::Frame::decode_payload(frame.kind(), &bad) {
                assert_ne!(
                    decoded, *frame,
                    "flipping byte {pos} of frame {i} did not change it"
                );
                assert_eq!(
                    decoded.encode_payload().unwrap(),
                    bad,
                    "non-canonical BKU2 frame {i} at {pos}"
                );
            }
        }
        // Wrap each small frame in a single chunk and round-trip the wire.
        let header = bku2::ChunkHeader {
            frame_kind: frame.kind(),
            prio: frame.default_prio(),
            chunk_flags: bku2::CHUNK_FLAG_FIRST | bku2::CHUNK_FLAG_LAST,
            lane: bku2::lane_for_prio(frame.default_prio()),
            stream_id: i as u32 + 1,
            chunk_len: payload.len() as u32,
        };
        let bytes = header.to_bytes().unwrap();
        assert_eq!(bku2::ChunkHeader::from_bytes(&bytes).unwrap(), header);
        let chunk = bku2::OutboundChunk {
            header,
            payload: payload.clone(),
            #[cfg(unix)]
            scm_fd: None,
        };
        chunk.write_to(&mut stream).unwrap();
        headers.push((header, payload));
    }
    let mut reader = stream.as_slice();
    let mut asm = bku2::ChunkAssembler::new();
    for (i, expected) in frames.iter().enumerate() {
        let (header, payload) = bku2::read_chunk_plain(&mut reader).unwrap().expect("chunk");
        assert_eq!((header, payload.clone()), headers[i]);
        let inbound = push_plain(&mut asm, header, &payload)
            .unwrap()
            .expect("complete frame");
        assert_eq!(inbound.frame, *expected);
        assert_eq!(inbound.stream_id, i as u32 + 1);
    }
    assert!(bku2::read_chunk_plain(&mut reader).unwrap().is_none());

    // Malformed chunks and truncated headers never allocate past their bounds.
    assert!(bku2::read_chunk_plain(&mut b"short".as_slice()).is_err());
    let mut bad_kind = headers[0].0.to_bytes().unwrap();
    bad_kind[0] = 0;
    assert!(bku2::ChunkHeader::from_bytes(&bad_kind).is_err());
    let mut bad_flags = headers[0].0.to_bytes().unwrap();
    bad_flags[2] = 0x80;
    assert!(bku2::ChunkHeader::from_bytes(&bad_flags).is_err());
    let mut bad_lane = headers[0].0.to_bytes().unwrap();
    bad_lane[3] = 4;
    assert!(bku2::ChunkHeader::from_bytes(&bad_lane).is_err());
    let mut bulk_over = headers[0].0.to_bytes().unwrap();
    bulk_over[3] = bku2::Lane::Bulk as u8;
    bulk_over[8..12].copy_from_slice(&(bku2::BULK_MAX_CHUNK_LEN as u32 + 1).to_le_bytes());
    assert!(bku2::ChunkHeader::from_bytes(&bulk_over).is_err());
    let mut huge_len = headers[0].0.to_bytes().unwrap();
    huge_len[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(bku2::ChunkHeader::from_bytes(&huge_len).is_err());
    assert!(bku2::read_chunk_plain(&mut huge_len.as_slice()).is_err());
    let mut whole = headers[0].0.to_bytes().unwrap().to_vec();
    whole.extend_from_slice(&headers[0].1);
    assert_eq!(
        bku2::read_chunk_plain(&mut whole.as_slice()).unwrap(),
        Some(headers[0].clone())
    );
    whole.pop();
    assert!(bku2::read_chunk_plain(&mut whole.as_slice()).is_err());

    // Assembler rejects malformed sequences.
    let first = bku2::ChunkHeader {
        frame_kind: bku2::FrameKind::Reply,
        prio: bku2::PRIO_INTERACTIVE,
        chunk_flags: bku2::CHUNK_FLAG_FIRST,
        lane: bku2::Lane::Interactive,
        stream_id: 50,
        chunk_len: 1,
    };
    assert!(push_plain(&mut asm, first, &[1, 2]).is_err());
    assert!(push_plain(&mut asm, first, &[1]).unwrap().is_none());
    assert!(push_plain(&mut asm, first, &[1]).is_err());
    let wrong_kind = bku2::ChunkHeader {
        chunk_flags: bku2::CHUNK_FLAG_LAST,
        ..first
    };
    assert!(push_plain(&mut asm, wrong_kind, &[1]).is_err());
    let unknown = bku2::ChunkHeader {
        stream_id: 999,
        ..wrong_kind
    };
    assert!(push_plain(&mut asm, unknown, &[1]).is_err());
    let fd_flag = bku2::ChunkHeader {
        chunk_flags: bku2::CHUNK_FLAG_FIRST | bku2::CHUNK_FLAG_LAST | bku2::CHUNK_FLAG_HAS_SCM_FD,
        stream_id: 51,
        ..first
    };
    assert!(push_plain(&mut asm, fd_flag, &[1]).is_err());

    // ActionCall round-trips every op, rejects truncation/trailing/invalid tags.
    for call in action_calls() {
        let args = call.encode_args().unwrap();
        let op = call.op().as_u16();
        let decoded = bku2::ActionCall::decode(op, &args).unwrap();
        assert_eq!(decoded, call);
        for cut in 0..args.len() {
            assert!(bku2::ActionCall::decode(op, &args[..cut]).is_err());
        }
        let mut appended = args.clone();
        appended.push(0);
        assert!(bku2::ActionCall::decode(op, &appended).is_err());
        let bad_op = 0u16;
        assert!(bku2::ActionCall::decode(bad_op, &args).is_err());
        assert!(bku2::ActionCall::decode(20, &args).is_err());
        assert!(bku2::ActionCall::decode(u16::MAX, &args).is_err());
    }
    for bad in [
        bku2::ActionCall::DragHandle {
            ext_id: "e".into(),
            handle_id: "h".into(),
            phase: 4,
            mode: 0,
            pos: [0.; 3],
            rot: [0.; 4],
        },
        bku2::ActionCall::DragHandle {
            ext_id: "e".into(),
            handle_id: "h".into(),
            phase: 0,
            mode: 3,
            pos: [0.; 3],
            rot: [0.; 4],
        },
        bku2::ActionCall::DragHandle {
            ext_id: "e".into(),
            handle_id: "h".into(),
            phase: 0,
            mode: 0,
            pos: [f32::NAN, 0., 0.],
            rot: [0.; 4],
        },
    ] {
        assert!(bad.encode_args().is_err());
    }
    // Binary value budget inside ActionCall args.
    let mut prefix = Vec::new();
    for s in ["e", "op"] {
        prefix.extend_from_slice(&(s.len() as u32).to_le_bytes());
        prefix.extend_from_slice(s.as_bytes());
    }
    let mut dup = prefix.clone();
    dup.extend_from_slice(&[7]);
    dup.extend_from_slice(&2u32.to_le_bytes());
    for _ in 0..2 {
        dup.extend_from_slice(&1u32.to_le_bytes());
        dup.push(b'k');
        dup.push(0);
    }
    assert!(bku2::ActionCall::decode(bku2::ActionOp::ExtInvoke.as_u16(), &dup).is_err());
    let mut huge = prefix.clone();
    huge.extend_from_slice(&[5]);
    huge.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(bku2::ActionCall::decode(bku2::ActionOp::ExtInvoke.as_u16(), &huge).is_err());
    let mut deep = prefix;
    for _ in 0..MAX_DEPTH + 2 {
        deep.extend_from_slice(&[6]);
        deep.extend_from_slice(&1u32.to_le_bytes());
    }
    deep.push(0);
    assert!(bku2::ActionCall::decode(bku2::ActionOp::ExtInvoke.as_u16(), &deep).is_err());
}

#[test]
fn bku2_scheduler_preemption_and_interleaved_reassembly() {
    use bku2::Frame as B2Frame;
    use bku2::{
        BULK_MAX_CHUNK_LEN, BlobData, BlobPayload, ChunkAssembler, Control, ENCODING_QOI,
        ENCODING_RAW, Lane, PriorityScheduler, Reply,
    };
    let mut sched = PriorityScheduler::new();
    let big = vec![7u8; 70_000];
    let bulk = B2Frame::BlobData(BlobData {
        req_id: 1,
        hash: [2; 32],
        offset: 0,
        total_len: big.len() as u64,
        encoding: ENCODING_QOI,
        payload: BlobPayload::Inline(big.clone()),
    });
    let reply = B2Frame::Reply(Reply::ok(2, 3, 4, Some(vec![4, 5])));
    let ctrl = B2Frame::Control(Control::Cancel { req_id: 1 });
    let bulk_stream = sched.enqueue(&bulk).unwrap();
    let first = sched.pop_next_chunk().unwrap().unwrap();
    assert_eq!(first.header.stream_id, bulk_stream);
    assert!(first.header.is_first() && !first.header.is_last());
    assert_eq!(first.header.lane, Lane::Bulk);
    let ctrl_stream = sched.enqueue(&ctrl).unwrap();
    let reply_stream = sched.enqueue(&reply).unwrap();
    let control_chunk = sched.pop_next_chunk().unwrap().unwrap();
    assert_eq!(
        control_chunk.header.stream_id, ctrl_stream,
        "control preempts bulk"
    );
    let reply_chunk = sched.pop_next_chunk().unwrap().unwrap();
    assert_eq!(reply_chunk.header.stream_id, reply_stream);
    let second = sched.pop_next_chunk().unwrap().unwrap();
    assert_eq!(second.header.stream_id, bulk_stream);
    assert!(second.header.is_last() && !second.header.is_first());
    assert!(first.payload.len() <= BULK_MAX_CHUNK_LEN);
    assert!(second.payload.len() <= BULK_MAX_CHUNK_LEN);
    assert!(sched.is_empty());
    let mut asm = ChunkAssembler::new();
    assert!(
        push_plain(&mut asm, control_chunk.header, &control_chunk.payload)
            .unwrap()
            .is_some()
    );
    assert!(
        push_plain(&mut asm, reply_chunk.header, &reply_chunk.payload)
            .unwrap()
            .is_some()
    );
    assert!(
        push_plain(&mut asm, first.header, &first.payload)
            .unwrap()
            .is_none()
    );
    let done = push_plain(&mut asm, second.header, &second.payload)
        .unwrap()
        .unwrap();
    assert_eq!(done.frame, bulk);

    // Two multi-chunk streams interleaved chunk by chunk reassemble independently.
    let mk = |req: u64, byte: u8| {
        B2Frame::BlobData(BlobData {
            req_id: req,
            hash: [byte; 32],
            offset: 0,
            total_len: 70_000,
            encoding: ENCODING_RAW,
            payload: BlobPayload::Inline(vec![byte; 70_000]),
        })
    };
    let a = mk(1, 1);
    let c = mk(2, 2);
    let mut sched = PriorityScheduler::new();
    let sa = sched.enqueue(&a).unwrap();
    let sc = sched.enqueue(&c).unwrap();
    let mut a_chunks = Vec::new();
    let mut c_chunks = Vec::new();
    while let Some(chunk) = sched.pop_next_chunk().unwrap() {
        if chunk.header.stream_id == sa {
            a_chunks.push(chunk);
        } else {
            assert_eq!(chunk.header.stream_id, sc);
            c_chunks.push(chunk);
        }
    }
    assert_eq!((a_chunks.len(), c_chunks.len()), (2, 2));
    let mut asm = ChunkAssembler::new();
    assert!(
        push_plain(&mut asm, a_chunks[0].header, &a_chunks[0].payload)
            .unwrap()
            .is_none()
    );
    assert!(
        push_plain(&mut asm, c_chunks[0].header, &c_chunks[0].payload)
            .unwrap()
            .is_none()
    );
    let done_a = push_plain(&mut asm, a_chunks[1].header, &a_chunks[1].payload)
        .unwrap()
        .unwrap();
    assert_eq!(done_a.frame, a);
    let done_c = push_plain(&mut asm, c_chunks[1].header, &c_chunks[1].payload)
        .unwrap()
        .unwrap();
    assert_eq!(done_c.frame, c);
    assert_eq!(sched.cancel_request(1), 0);
}

#[test]
fn bku2_scene_and_timeline_bodies_round_trip() {
    use bku2::{AnimTimelineBody, BsgMeshRef, BsgSkinRef, ClipChunkRef, SceneStateBody};
    let delta = Delta {
        revision: 5,
        frame: 0,
        start: 0,
        end: 0,
        fps: 0.,
        sections: 0,
        strings: vec!["节点".into()],
        camera: None,
        cameras: vec![],
        objects: vec![],
        removed: vec![],
        entities: vec![],
        blend_path: None,
        subscription: None,
        meshes: 0,
    };
    let body = SceneStateBody {
        delta,
        mesh_records: vec![BsgMeshRef {
            mesh_hash: [1; 32],
            vertices: 8,
            triangles: 12,
            pos_hash: [2; 32],
            pos_len: 96,
            norm_hash: [3; 32],
            norm_len: 96,
            idx_hash: [4; 32],
            idx_len: 144,
            uv_hash: [5; 32],
            uv_len: 64,
            edge_hash: [6; 32],
            edge_len: 12,
        }],
        skin_records: vec![BsgSkinRef {
            object_name: "Skin".into(),
            rig_name: "Rig".into(),
            mesh_hash: [7; 32],
            bone_names: vec!["Root".into(), "Tip".into()],
            vertices: 8,
            bind: [1.; 16],
            mesh_to_rig: [0.5; 16],
            preserve_volume: true,
            skin_hash: [8; 32],
            skin_len: 512,
        }],
        active_clip: "Walk".into(),
        clip_chunks: vec![ClipChunkRef {
            clip: "Walk".into(),
            first_frame: 1,
            frame_count: 96,
            bmot_hash: [9; 32],
            byte_len: 4096,
        }],
    };
    let encoded = body.encode().unwrap();
    assert_eq!(SceneStateBody::decode(&encoded).unwrap(), body);
    for cut in [0, 1, encoded.len() / 2, encoded.len() - 1] {
        assert!(SceneStateBody::decode(&encoded[..cut]).is_err());
    }
    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(SceneStateBody::decode(&trailing).is_err());
    let mut embedded = body.clone();
    embedded.delta.meshes = 1;
    assert!(embedded.encode().is_err());
    let mut bad_delta = encoded.clone();
    bad_delta[0] ^= 0xff;
    let _ = SceneStateBody::decode(&bad_delta);

    let timeline = AnimTimelineBody {
        active_clip: "Walk".into(),
        tracks: vec![AnimTrack {
            actor: "Hero".into(),
            clip: "Walk".into(),
            length: 24,
            fps: 24.,
            looping: true,
            keys: vec![AnimKey {
                frame: 1,
                author: 1,
                ease_in: 0,
                ease_out: 0,
            }],
            sparkline: vec![0.25, 0.75],
        }],
        clip_chunks: vec![ClipChunkRef {
            clip: "Walk".into(),
            first_frame: 1,
            frame_count: 24,
            bmot_hash: [10; 32],
            byte_len: 1024,
        }],
    };
    let bytes = timeline.encode().unwrap();
    assert_eq!(AnimTimelineBody::decode(&bytes).unwrap(), timeline);
    let mut trailing = bytes.clone();
    trailing.push(1);
    assert!(AnimTimelineBody::decode(&trailing).is_err());
}

#[tear_pbt::test(profile = "pr")]
fn random_codec_fuzz() {
    property(r#gen::vec(r#gen::u8_range(0..=255), 0..=384), |_, b| {
        let _ = detect(&mut b.as_slice());
        let _ = Request::read(&mut b.as_slice(), 4096);
        let _ = Frame::read(&mut b.as_slice(), 1);
        let _ = Metadata::read(&mut b.as_slice(), 1);
        let _ = decode_binval_prefix(&b);
        for kind in [
            bku2::FrameKind::Hello,
            bku2::FrameKind::Control,
            bku2::FrameKind::State,
            bku2::FrameKind::GetBlobs,
            bku2::FrameKind::BlobData,
            bku2::FrameKind::Ephemeral,
            bku2::FrameKind::Action,
            bku2::FrameKind::Reply,
        ] {
            let _ = bku2::Frame::decode_payload(kind, &b);
        }
        for op in 0u16..24 {
            let _ = bku2::ActionCall::decode(op, &b);
        }
        for bytes in b.as_chunks::<12>().0 {
            if let Ok(header) = bku2::ChunkHeader::from_bytes(bytes)
                && header.chunk_len as usize <= 64
            {
                let payload = vec![0u8; header.chunk_len as usize];
                let mut asm = bku2::ChunkAssembler::new();
                let _ = push_plain(&mut asm, header, &payload);
            }
        }
        let mut wire = vec![0x81, 0, 0, 0];
        wire.extend_from_slice(&1u32.to_le_bytes());
        wire.extend_from_slice(&(b.len() as u32).to_le_bytes());
        wire.extend_from_slice(&b);
        let _ = Frame::read(&mut wire.as_slice(), 1);
        if b.len() >= 12 {
            let header: [u8; 12] = b[..12].try_into().unwrap();
            if let Ok(h) = bku2::ChunkHeader::from_bytes(&header)
                && h.chunk_len as usize <= b.len() - 12
            {
                let _ = bku2::read_chunk_plain(&mut b.as_slice());
            }
        }
    })
    .seed(0x424b5534)
    .property_id("P-BINARY-FUZZ")
    .title("random bytes across BKU1 and BKU2 codecs never panic or allocate unbounded")
    .check();
}
