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
        engine: 2,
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