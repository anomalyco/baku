use ba_ui_rpc::binary::{Call, Frame, MAGIC, RenderedFrame, Request, Response, bridge};

#[test]
fn session_info_render_frame_and_render_sequence_roundtrip() {
    let id = 0x4243_4445;
    let calls = [
        (
            0x0f,
            0x8f,
            Call::SessionInfo {
                session: "shotA".into(),
                want_digest: true,
                camera: Some("Cam_A".into()),
            },
            Response::SessionInfo {
                session_id: "shotA".into(),
                pid: 12345,
                producer_generation: 0xdead_beef_cafe_0001,
                scene: "Scene".into(),
                filepath: "/work/shotA.blend".into(),
                dirty: true,
                sequence_digest: Some("a".repeat(64)),
            },
        ),
        (
            0x0f,
            0x8f,
            Call::SessionInfo {
                session: "shotA".into(),
                want_digest: false,
                camera: None,
            },
            Response::SessionInfo {
                session_id: "shotA".into(),
                pid: 1,
                producer_generation: 7,
                scene: "Scene".into(),
                filepath: String::new(),
                dirty: false,
                sequence_digest: None,
            },
        ),
        (
            0x10,
            0x90,
            Call::RenderFrame {
                session: "shotA".into(),
                frame: -12,
                width: 1920,
                height: 1080,
                percentage: 100,
                samples: 64,
                engine: 0,
                device: 3,
                file_format: 2,
                film_transparent: true,
                camera: Some("Cam_B".into()),
                scene: Some("Scene".into()),
                passes: vec!["beauty".into(), "depth".into(), "normal".into()],
                path: Some("/tmp/out/frame_-0012.exr".into()),
                use_cache: true,
            },
            Response::RenderFrame {
                path: "/tmp/out/frame_-0012.exr".into(),
                frame: -12,
                width: 1920,
                height: 1080,
                file_format: 2,
                bytes: 987_654,
                producer_generation: 99,
                cached: true,
            },
        ),
        (
            0x1a,
            0x9a,
            Call::RenderSequence {
                session: "shotA".into(),
                start: None,
                end: None,
                step: None,
                frames: vec![1, 4, 5, 12],
                width: 640,
                height: 360,
                percentage: 50,
                samples: 16,
                engine: 1,
                device: 4,
                file_format: 1,
                film_transparent: false,
                camera: Some("Cam_A".into()),
                scene: None,
                passes: vec![],
                output_dir: Some("/tmp/seq".into()),
                use_cache: true,
            },
            Response::RenderSequence {
                sequence_digest: "b".repeat(64),
                producer_generation: 100,
                cached_count: 2,
                rendered_count: 2,
                frames: vec![
                    RenderedFrame {
                        frame: 1,
                        path: "/tmp/seq/frame_0001.exr".into(),
                        cached: true,
                    },
                    RenderedFrame {
                        frame: 4,
                        path: "/tmp/seq/frame_0004.exr".into(),
                        cached: false,
                    },
                ],
            },
        ),
    ];

    for (req_op, rep_op, call, resp) in calls {
        assert_eq!(call.op(), req_op);
        assert_eq!(resp.op(), rep_op);
        assert!(call.accepts(rep_op));
        assert!(call.accepts(0x80));
        assert!(call.accepts(0x81));
        assert_eq!(call.session(), Some("shotA"));

        let wire = call.request(id, Some("tok"), None).unwrap();
        assert_eq!(&wire[..4], &MAGIC);
        assert_eq!(wire[4], req_op);
        // Must never collide with binary::bridge's 0x11..=0x19 | 0x1c..=0x1e range.
        assert!(bridge::decode(&wire[4..]).unwrap().is_none());

        let mut cur = &wire[4..];
        let decoded = Request::read(&mut cur, 4 << 20).unwrap();
        assert!(cur.is_empty());
        assert_eq!(decoded.id, id);
        assert_eq!(decoded.token.as_deref(), Some("tok"));
        assert_eq!(decoded.call, call);

        let rep_wire = resp.prefix(id, 0).unwrap();
        assert_eq!(rep_wire[0], rep_op);
        let mut rcur = &rep_wire[..];
        let frame = Frame::read(&mut rcur, id).unwrap();
        assert!(rcur.is_empty());
        assert_eq!(frame.response, resp);
    }
}

#[test]
fn render_rpc_rejects_invalid_enum_tags_and_trailing_bytes() {
    let bad_engine = Call::RenderFrame {
        session: "s".into(),
        frame: 1,
        width: 0,
        height: 0,
        percentage: 0,
        samples: 0,
        engine: 4,
        device: 0,
        file_format: 0,
        film_transparent: false,
        camera: None,
        scene: None,
        passes: vec![],
        path: None,
        use_cache: false,
    };
    assert!(bad_engine.request(1, None, None).is_err());

    let bad_seq_engine = Call::RenderSequence {
        session: "s".into(),
        start: Some(1),
        end: Some(2),
        step: Some(1),
        frames: vec![],
        width: 0,
        height: 0,
        percentage: 0,
        samples: 0,
        engine: 4,
        device: 0,
        file_format: 0,
        film_transparent: false,
        camera: None,
        scene: None,
        passes: vec![],
        output_dir: None,
        use_cache: false,
    };
    assert!(bad_seq_engine.request(2, None, None).is_err());

    for engine in [2u8, 3u8] {
        let rf = Call::RenderFrame {
            session: "s".into(),
            frame: 1,
            width: 64,
            height: 64,
            percentage: 100,
            samples: 0,
            engine,
            device: 0,
            file_format: 1,
            film_transparent: true,
            camera: None,
            scene: None,
            passes: vec!["beauty".into()],
            path: None,
            use_cache: true,
        };
        let wire = rf.request(10 + engine as u32, None, None).unwrap();
        assert_eq!(&wire[..4], &MAGIC);
        let mut cur = &wire[4..];
        let req = Request::read(&mut cur, 4 << 20).unwrap();
        assert!(cur.is_empty());
        assert_eq!(req.call, rf);

        let rs = Call::RenderSequence {
            session: "s".into(),
            start: None,
            end: None,
            step: None,
            frames: vec![1, 2],
            width: 64,
            height: 64,
            percentage: 100,
            samples: 0,
            engine,
            device: 1,
            file_format: 0,
            film_transparent: false,
            camera: None,
            scene: None,
            passes: vec![],
            output_dir: None,
            use_cache: true,
        };
        let wire = rs.request(20 + engine as u32, None, None).unwrap();
        assert_eq!(&wire[..4], &MAGIC);
        let mut cur = &wire[4..];
        let req = Request::read(&mut cur, 4 << 20).unwrap();
        assert!(cur.is_empty());
        assert_eq!(req.call, rs);
    }

    let bad_resp = Response::RenderFrame {
        path: "/tmp/a.exr".into(),
        frame: 1,
        width: 8,
        height: 8,
        file_format: 3,
        bytes: 10,
        producer_generation: 1,
        cached: false,
    };
    assert!(bad_resp.prefix(1, 0).is_err());

    let ok = Call::SessionInfo {
        session: "s".into(),
        want_digest: false,
        camera: None,
    };
    assert!(!ok.requires_control());
    let mut wire = ok.request(1, None, None).unwrap();
    // Append a trailing byte and bump envelope body length.
    let len = u32::from_le_bytes(wire[12..16].try_into().unwrap()) + 1;
    wire[12..16].copy_from_slice(&len.to_le_bytes());
    wire.push(0);
    assert!(Request::read(&mut &wire[4..], 4 << 20).is_err());
}

#[test]
fn program_run_roundtrip_and_rejects_malformed_payloads() {
    use ba_ui_rpc::binary::ProgramArg;

    let id = 0x1b9b_0001;
    for (mode, program) in [
        (0u8, "/work/shot/scene.blood"),
        (1u8, "use baku\npub fn run(s: baku.Scene) { let _ = s }\n"),
        (2u8, "/tmp/rt/blood-cache/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.so"),
    ] {
        let call = Call::ProgramRun {
            session: "shotA".into(),
            mode,
            program: program.into(),
            cwd: "/work/shot".into(),
            inputs: vec!["/work/a.blend".into(), "/work/b.glb".into()],
            args: vec![
                ProgramArg {
                    key: "frame".into(),
                    value: "12".into(),
                },
                ProgramArg {
                    key: "empty_val".into(),
                    value: String::new(),
                },
            ],
            denoise: true,
            include_qa: false,
        };
        assert_eq!(call.op(), 0x1b);
        assert!(call.requires_control());
        assert_eq!(call.session(), Some("shotA"));
        assert!(call.accepts(0x9b));
        assert!(call.accepts(0x80));
        assert!(call.accepts(0x81));
        assert!(!call.accepts(0x9a));

        let wire = call.request(id, Some("tok"), None).unwrap();
        assert_eq!(&wire[..4], &MAGIC);
        assert_eq!(wire[4], 0x1b);
        // Must never collide with binary::bridge's 0x11..=0x19 | 0x1c..=0x1e range.
        assert!(bridge::decode(&wire[4..]).unwrap().is_none());

        let mut cur = &wire[4..];
        let decoded = Request::read(&mut cur, 4 << 20).unwrap();
        assert!(cur.is_empty());
        assert_eq!(decoded.id, id);
        assert_eq!(decoded.token.as_deref(), Some("tok"));
        assert_eq!(decoded.call, call);

        // Truncated payload must be rejected.
        assert!(Request::read(&mut &wire[4..wire.len() - 1], 4 << 20).is_err());

        // Trailing byte must be rejected.
        let mut trailing = wire.clone();
        let len = u32::from_le_bytes(trailing[12..16].try_into().unwrap()) + 1;
        trailing[12..16].copy_from_slice(&len.to_le_bytes());
        trailing.push(0);
        assert!(Request::read(&mut &trailing[4..], 4 << 20).is_err());
    }

    // Response round-trip (0x9b).
    let resp = Response::ProgramRun {
        cache_hit: true,
        compile_ms: 0.15,
        dlopen_exec_ms: 3.42,
        sync_ms: 0.25,
        flush_ms: 0.25,
        worker_render_ms: 18.75,
        worker_pid: 4242,
        artifact_hash: "c".repeat(64),
    };
    assert_eq!(resp.op(), 0x9b);
    let rep_wire = resp.prefix(id, 0).unwrap();
    assert_eq!(rep_wire[0], 0x9b);
    let mut rcur = &rep_wire[..];
    let frame = Frame::read(&mut rcur, id).unwrap();
    assert!(rcur.is_empty());
    assert_eq!(frame.response, resp);

    // Non-finite float in response must be rejected.
    let nan_resp = Response::ProgramRun {
        cache_hit: false,
        compile_ms: f64::NAN,
        dlopen_exec_ms: 0.0,
        sync_ms: 0.0,
        flush_ms: 0.0,
        worker_render_ms: 0.0,
        worker_pid: 0,
        artifact_hash: String::new(),
    };
    assert!(nan_resp.prefix(id, 0).is_err());

    // Invalid mode, empty program, NUL bytes, empty arg key, and invalid bool byte on wire.
    let bad_calls = [
        Call::ProgramRun {
            session: "s".into(),
            mode: 3,
            program: "x.blood".into(),
            cwd: String::new(),
            inputs: vec![],
            args: vec![],
            denoise: false,
            include_qa: false,
        },
        Call::ProgramRun {
            session: "s".into(),
            mode: 0,
            program: "   ".into(),
            cwd: String::new(),
            inputs: vec![],
            args: vec![],
            denoise: false,
            include_qa: false,
        },
        Call::ProgramRun {
            session: "s".into(),
            mode: 1,
            program: String::new(),
            cwd: String::new(),
            inputs: vec![],
            args: vec![],
            denoise: false,
            include_qa: false,
        },
        Call::ProgramRun {
            session: "s".into(),
            mode: 0,
            program: "a\0b.blood".into(),
            cwd: String::new(),
            inputs: vec![],
            args: vec![],
            denoise: false,
            include_qa: false,
        },
        Call::ProgramRun {
            session: "s".into(),
            mode: 1,
            program: "x".into(),
            cwd: "/tmp/\0bad".into(),
            inputs: vec![],
            args: vec![],
            denoise: false,
            include_qa: false,
        },
        Call::ProgramRun {
            session: "s".into(),
            mode: 1,
            program: "x".into(),
            cwd: String::new(),
            inputs: vec![String::new()],
            args: vec![],
            denoise: false,
            include_qa: false,
        },
        Call::ProgramRun {
            session: "s".into(),
            mode: 1,
            program: "x".into(),
            cwd: String::new(),
            inputs: vec![],
            args: vec![ProgramArg {
                key: String::new(),
                value: "1".into(),
            }],
            denoise: false,
            include_qa: false,
        },
    ];
    for bad in bad_calls {
        assert!(bad.request(1, None, None).is_err(), "{bad:?}");
    }

    // Flip the final bool byte (`include_qa`) to 2 on the wire and confirm rejection.
    let valid = Call::ProgramRun {
        session: "s".into(),
        mode: 1,
        program: "x".into(),
        cwd: String::new(),
        inputs: vec![],
        args: vec![],
        denoise: false,
        include_qa: false,
    };
    let mut bad_bool = valid.request(1, None, None).unwrap();
    *bad_bool.last_mut().unwrap() = 2;
    assert!(Request::read(&mut &bad_bool[4..], 4 << 20).is_err());

    // Flip `mode` byte on the wire (after 4 magic + 12 env + 4 len + 1 "s" = offset 21) to 9.
    let mut bad_mode = valid.request(1, None, None).unwrap();
    assert_eq!(bad_mode[21], 1);
    bad_mode[21] = 9;
    assert!(Request::read(&mut &bad_mode[4..], 4 << 20).is_err());
}