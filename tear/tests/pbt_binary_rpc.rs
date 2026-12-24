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
