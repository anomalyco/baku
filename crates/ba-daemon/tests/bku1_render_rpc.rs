//! Live integration test for the zero-JSON `BKU1` (`baku.bin-rpc/1`) opcodes:
//! `0x0f/0x8f` `SessionInfo`, `0x10/0x90` `RenderFrame`, `0x1a/0x9a` `RenderSequence`.

mod common;

use ba_supervisor::{DaemonLauncher, SessionManager};
use ba_ui_rpc::binary::{Call, Frame, Response};
use std::fs;
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};

fn daemon_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba-daemon")))
}

struct Guard {
    manager: SessionManager,
    name: String,
    root: PathBuf,
}

impl Drop for Guard {
    fn drop(&mut self) {
        let _ = self.manager.stop(&self.name);
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn bku1_call(rt: &Path, session: &str, id: u32, call: &Call) -> Response {
    let (mut sock, token) = ba_supervisor::session::observe_socket(rt, session).unwrap();
    let wire = call.request(id, Some(&token), None).unwrap();
    sock.write_all(&wire).unwrap();
    sock.flush().unwrap();
    let mut reader = BufReader::new(sock);
    loop {
        let frame = Frame::read(&mut reader, id).unwrap();
        if !matches!(frame.response, Response::Heartbeat {}) {
            return frame.response;
        }
    }
}

fn read_cstr<'a>(data: &'a [u8], pos: &mut usize) -> &'a str {
    let start = *pos;
    let rel = data[start..]
        .iter()
        .position(|&b| b == 0)
        .expect("unterminated EXR header string");
    *pos = start + rel + 1;
    std::str::from_utf8(&data[start..start + rel]).expect("valid UTF-8 EXR header string")
}

fn exr_channel_names(data: &[u8]) -> Vec<String> {
    assert!(data.len() >= 8 && data.starts_with(&ba_imaging::EXR_MAGIC));
    assert_eq!(data[4], 2, "expected OpenEXR v2");
    let mut pos = 8;
    while pos < data.len() && data[pos] != 0 {
        let name = read_cstr(data, &mut pos);
        let ty = read_cstr(data, &mut pos);
        let size = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let val = &data[pos..pos + size];
        pos += size;
        if name == "channels" && ty == "chlist" {
            let mut cpos = 0;
            let mut out = Vec::new();
            while cpos < val.len() && val[cpos] != 0 {
                out.push(read_cstr(val, &mut cpos).to_owned());
                // pixel_type (4) + pLinear (1) + reserved (3) + xSampling (4) + ySampling (4)
                cpos += 16;
            }
            return out;
        }
    }
    panic!("EXR header missing channels attribute");
}

fn assert_beauty_exr(path: &Path, expected_size: [u32; 2]) {
    let data = fs::read(path).unwrap();
    assert!(!data.is_empty());
    let info = ba_imaging::verify_exr(&data, Some(expected_size), |_| {}).unwrap();
    assert_eq!(info.layers.len(), 1);
    assert_eq!(info.channel_count, 4);
    assert!(info.alpha);
    assert_eq!(
        exr_channel_names(&data),
        vec!["beauty.A", "beauty.B", "beauty.G", "beauty.R"]
    );
}

fn assert_png(path: &Path, expected_size: [u32; 2]) {
    let data = fs::read(path).unwrap();
    assert!(data.starts_with(b"\x89PNG\r\n\x1a\n"));
    let img = image::load_from_memory(&data).unwrap();
    assert_eq!([img.width(), img.height()], expected_size);
}

#[test]
fn live_bku1_session_info_and_render_opcodes() {
    let root = common::root("bku1r");
    let rt = root.join("rt");
    let store = root.join("store");
    let name = "bku1shot";
    let mut manager = SessionManager::new(Some(rt.clone()), Default::default());
    manager.set_init_gpu(false);
    let mut launcher = DaemonLauncher::new(daemon_bin())
        .env("BA_OFFLINE", "1")
        .env("BAKU_GPU", "0")
        .env("BAKU_FRAME_STORE", store.to_string_lossy().as_ref());
    if let Ok(worker) = std::env::var("BA_CYCLES_WORKER") {
        launcher = launcher.env("BA_CYCLES_WORKER", &worker);
    }
    manager.set_daemon_launcher(launcher);
    let factory_path = root.join("factory.blend");
    let factory_bytes = ba_core::dom::ResetSpec {
        width: 16,
        height: 16,
        samples: 1,
        fps: 24,
        factory: true,
    }
    .encode()
    .unwrap();
    fs::write(&factory_path, factory_bytes).unwrap();
    let client = manager.ensure_running(name).unwrap();
    client
        .call(
            "session.open",
            serde_json::json!({"path": factory_path.to_string_lossy()}),
        )
        .unwrap();
    let _guard = Guard {
        manager,
        name: name.to_owned(),
        root: root.clone(),
    };

    // 1. 0x0f SessionInfo (fast, no digest).
    let info1 = bku1_call(
        &rt,
        name,
        1,
        &Call::SessionInfo {
            session: name.into(),
            want_digest: false,
            camera: None,
        },
    );
    let (gen0, pid0) = match info1 {
        Response::SessionInfo {
            session_id,
            pid,
            producer_generation,
            scene,
            dirty,
            sequence_digest,
            ..
        } => {
            assert_eq!(session_id, name);
            assert!(pid > 0);
            assert_eq!(scene, "Scene");
            assert!(!dirty);
            assert!(sequence_digest.is_none());
            (producer_generation, pid)
        }
        other => panic!("expected SessionInfo, got {other:?}"),
    };

    // 2. 0x0f SessionInfo with want_digest=true (and camera="Camera").
    let info2 = bku1_call(
        &rt,
        name,
        2,
        &Call::SessionInfo {
            session: name.into(),
            want_digest: true,
            camera: Some("Camera".into()),
        },
    );
    match info2 {
        Response::SessionInfo {
            pid,
            producer_generation,
            sequence_digest,
            ..
        } => {
            assert_eq!(pid, pid0);
            assert_eq!(producer_generation, gen0);
            assert_eq!(sequence_digest.as_ref().map(String::len), Some(64));
        }
        other => panic!("expected SessionInfo with digest, got {other:?}"),
    }

    // 3. 0x10 RenderFrame scene-guard mismatch returns binary 0x80 Error.
    let bad_frame = bku1_call(
        &rt,
        name,
        3,
        &Call::RenderFrame {
            session: name.into(),
            frame: 1,
            width: 16,
            height: 16,
            percentage: 100,
            samples: 1,
            engine: 0,
            device: 1,
            file_format: 1,
            film_transparent: false,
            camera: None,
            scene: Some("NoSuchScene".into()),
            passes: vec![],
            path: None,
            use_cache: false,
        },
    );
    match bad_frame {
        Response::Error { code, message, .. } => {
            assert_eq!(code, "INVALID_STATE");
            assert!(message.contains("NoSuchScene"), "{message}");
        }
        other => panic!("expected Error, got {other:?}"),
    }

    // 4. 0x1a RenderSequence scene-guard mismatch returns binary 0x80 Error.
    let bad_seq = bku1_call(
        &rt,
        name,
        4,
        &Call::RenderSequence {
            session: name.into(),
            start: None,
            end: None,
            step: None,
            frames: vec![1, 3],
            width: 16,
            height: 16,
            percentage: 100,
            samples: 1,
            engine: 0,
            device: 1,
            file_format: 2,
            film_transparent: false,
            camera: None,
            scene: Some("NoSuchScene".into()),
            passes: vec!["depth".into()],
            output_dir: None,
            use_cache: true,
        },
    );
    assert!(matches!(bad_seq, Response::Error { ref code, .. } if code == "INVALID_STATE"));

    // 4b. Workbench (2) and Wireframe (3) preview renders on a GPU-free daemon
    //     WITHOUT requiring ba-cycles-worker: PNG (0) and OPEN_EXR (1).
    let mut next_id = 100u32;
    let mut alloc_id = || {
        let id = next_id;
        next_id += 1;
        id
    };

    // Uncached 0x10 RenderFrame for engine 2/3 x PNG/OPEN_EXR (device AUTO=0 and CPU=1).
    for (engine, device) in [(2u8, 0u8), (3u8, 1u8)] {
        for (file_format, ext) in [(0u8, "png"), (1u8, "exr")] {
            let dst = root.join(format!("preview_uncached_e{engine}.{ext}"));
            let resp = bku1_call(
                &rt,
                name,
                alloc_id(),
                &Call::RenderFrame {
                    session: name.into(),
                    frame: 1,
                    width: 16,
                    height: 16,
                    percentage: 100,
                    samples: 1,
                    engine,
                    device,
                    file_format,
                    film_transparent: false,
                    camera: Some("Camera".into()),
                    scene: Some("Scene".into()),
                    passes: vec![],
                    path: Some(dst.to_string_lossy().into_owned()),
                    use_cache: false,
                },
            );
            match resp {
                Response::RenderFrame {
                    path,
                    frame,
                    width,
                    height,
                    file_format: got_fmt,
                    bytes,
                    producer_generation,
                    cached,
                } => {
                    assert_eq!(path, dst.to_string_lossy());
                    assert_eq!((frame, width, height, got_fmt), (1, 16, 16, file_format));
                    assert!(bytes > 0);
                    assert_eq!(producer_generation, gen0);
                    assert!(!cached);
                    if file_format == 0 {
                        assert_png(Path::new(&path), [16, 16]);
                    } else {
                        assert_beauty_exr(Path::new(&path), [16, 16]);
                    }
                }
                other => panic!("expected RenderFrame for engine={engine} fmt={file_format}, got {other:?}"),
            }
        }
    }

    // Cached 0x10 RenderFrame with path=None: engine switch misses and returns a distinct path;
    // repeat hits cache.
    let mut cached_frame_paths = Vec::new();
    for engine in [2u8, 3u8] {
        for expect_cached in [false, true] {
            let resp = bku1_call(
                &rt,
                name,
                alloc_id(),
                &Call::RenderFrame {
                    session: name.into(),
                    frame: 5,
                    width: 16,
                    height: 16,
                    percentage: 100,
                    samples: 1,
                    engine,
                    device: 0,
                    file_format: 1, // OPEN_EXR
                    film_transparent: false,
                    camera: Some("Camera".into()),
                    scene: Some("Scene".into()),
                    passes: vec![],
                    path: None,
                    use_cache: true,
                },
            );
            match resp {
                Response::RenderFrame {
                    path,
                    bytes,
                    producer_generation,
                    cached,
                    ..
                } => {
                    assert!(bytes > 0);
                    assert_eq!(producer_generation, gen0);
                    assert_eq!(cached, expect_cached, "engine={engine} expect_cached={expect_cached}");
                    assert_beauty_exr(Path::new(&path), [16, 16]);
                    if !expect_cached {
                        cached_frame_paths.push(path);
                    }
                }
                other => panic!("expected cached RenderFrame for engine={engine}, got {other:?}"),
            }
        }
    }
    assert_ne!(
        cached_frame_paths[0], cached_frame_paths[1],
        "bin-frame-cache paths must be scoped per engine"
    );

    // 0x1a RenderSequence for engine 2 and 3, PNG (0) and OPEN_EXR (1):
    // distinct sequence_digest across engines, cached=false on switch, cached=true on repeat.
    let preview_seq_call = |engine: u8, file_format: u8, dir: &Path| Call::RenderSequence {
        session: name.into(),
        start: None,
        end: None,
        step: None,
        frames: vec![1, 2],
        width: 16,
        height: 16,
        percentage: 100,
        samples: 1,
        engine,
        device: 1,
        file_format,
        film_transparent: false,
        camera: Some("Camera".into()),
        scene: Some("Scene".into()),
        passes: vec![],
        output_dir: Some(dir.to_string_lossy().into_owned()),
        use_cache: true,
    };
    let mut run_preview_seq = |engine: u8, file_format: u8, expect_cached: bool| -> String {
        let dir = root.join(format!("preview_seq_e{engine}_f{file_format}"));
        let resp = bku1_call(
            &rt,
            name,
            alloc_id(),
            &preview_seq_call(engine, file_format, &dir),
        );
        match resp {
            Response::RenderSequence {
                sequence_digest,
                producer_generation,
                cached_count,
                rendered_count,
                frames,
            } => {
                assert_eq!(producer_generation, gen0);
                assert_eq!(sequence_digest.len(), 64);
                assert_eq!(frames.len(), 2);
                if expect_cached {
                    assert_eq!((cached_count, rendered_count), (2, 0));
                    assert!(frames.iter().all(|f| f.cached));
                } else {
                    assert_eq!((cached_count, rendered_count), (0, 2));
                    assert!(frames.iter().all(|f| !f.cached));
                }
                for f in &frames {
                    let p = Path::new(&f.path);
                    if file_format == 0 {
                        assert_png(p, [16, 16]);
                    } else {
                        assert_beauty_exr(p, [16, 16]);
                    }
                }
                sequence_digest
            }
            other => panic!(
                "expected RenderSequence for engine={engine} fmt={file_format}, got {other:?}"
            ),
        }
    };

    let wb_png_digest = run_preview_seq(2, 0, false);
    assert_eq!(run_preview_seq(2, 0, true), wb_png_digest);
    let wf_png_digest = run_preview_seq(3, 0, false);
    assert_eq!(run_preview_seq(3, 0, true), wf_png_digest);
    assert_ne!(wb_png_digest, wf_png_digest);

    let wb_exr_digest = run_preview_seq(2, 1, false);
    assert_eq!(run_preview_seq(2, 1, true), wb_exr_digest);
    let wf_exr_digest = run_preview_seq(3, 1, false);
    assert_eq!(run_preview_seq(3, 1, true), wf_exr_digest);
    assert_ne!(wb_exr_digest, wf_exr_digest);

    // 5. Real Cycles CPU EXR + multilayer EXR renders + cache hits when worker is present.
    if ba_core::cycles_live::discover_worker(&[]).is_err() {
        eprintln!("skipping live Cycles BKU1 render: ba-cycles-worker not configured");
        return;
    }
    let out_dir = root.join("seq");
    let seq_call = |frames: Vec<i32>| Call::RenderSequence {
        session: name.into(),
        start: None,
        end: None,
        step: None,
        frames,
        width: 16,
        height: 16,
        percentage: 100,
        samples: 1,
        engine: 0,
        device: 1,
        file_format: 2, // OPEN_EXR_MULTILAYER
        film_transparent: false,
        camera: Some("Camera".into()),
        scene: Some("Scene".into()),
        passes: vec!["beauty".into(), "depth".into()],
        output_dir: Some(out_dir.to_string_lossy().into_owned()),
        use_cache: true,
    };
    let s1 = bku1_call(&rt, name, 5, &seq_call(vec![1, 3]));
    let digest1 = match s1 {
        Response::RenderSequence {
            sequence_digest,
            producer_generation,
            cached_count,
            rendered_count,
            frames,
        } => {
            assert_eq!(producer_generation, gen0);
            assert_eq!(cached_count, 0);
            assert_eq!(rendered_count, 2);
            assert_eq!(frames.len(), 2);
            assert!(frames.iter().all(|f| !f.cached && Path::new(&f.path).is_file()));
            assert_eq!(sequence_digest.len(), 64);
            sequence_digest
        }
        other => panic!("expected RenderSequence, got {other:?}"),
    };

    // Repeat with [1, 2, 3]: 1 and 3 hit cache, only 2 renders!
    let s2 = bku1_call(&rt, name, 6, &seq_call(vec![1, 2, 3]));
    match s2 {
        Response::RenderSequence {
            sequence_digest,
            producer_generation,
            cached_count,
            rendered_count,
            frames,
        } => {
            assert_eq!(sequence_digest, digest1);
            assert_eq!(producer_generation, gen0);
            assert_eq!(cached_count, 2);
            assert_eq!(rendered_count, 1);
            assert_eq!(
                frames.iter().map(|f| (f.frame, f.cached)).collect::<Vec<_>>(),
                vec![(1, true), (2, false), (3, true)]
            );
        }
        other => panic!("expected RenderSequence, got {other:?}"),
    }

    // 0x10 RenderFrame with use_cache=true hits the exact same cached frame 1!
    let dst = root.join("single_0001.exr");
    let rf = bku1_call(
        &rt,
        name,
        7,
        &Call::RenderFrame {
            session: name.into(),
            frame: 1,
            width: 16,
            height: 16,
            percentage: 100,
            samples: 1,
            engine: 0,
            device: 1,
            file_format: 2,
            film_transparent: false,
            camera: Some("Camera".into()),
            scene: Some("Scene".into()),
            passes: vec!["beauty".into(), "depth".into()],
            path: Some(dst.to_string_lossy().into_owned()),
            use_cache: true,
        },
    );
    match rf {
        Response::RenderFrame {
            path,
            frame,
            width,
            height,
            file_format,
            bytes,
            producer_generation,
            cached,
        } => {
            assert_eq!(path, dst.to_string_lossy());
            assert_eq!((frame, width, height, file_format), (1, 16, 16, 2));
            assert!(bytes > 0);
            assert_eq!(producer_generation, gen0);
            assert!(cached, "expected verified ba-frames cache hit");
        }
        other => panic!("expected RenderFrame, got {other:?}"),
    }

    // Switching from preview engines (2/3) to Cycles (0) with identical OPEN_EXR
    // settings must miss cache and produce a distinct sequence_digest.
    let cycles_exr_dir = root.join("cycles_seq_f1");
    let cycles_exr = bku1_call(
        &rt,
        name,
        alloc_id(),
        &preview_seq_call(0, 1, &cycles_exr_dir),
    );
    match cycles_exr {
        Response::RenderSequence {
            sequence_digest,
            producer_generation,
            cached_count,
            rendered_count,
            ..
        } => {
            assert_eq!(producer_generation, gen0);
            assert_eq!((cached_count, rendered_count), (0, 2));
            assert_ne!(sequence_digest, wb_exr_digest);
            assert_ne!(sequence_digest, wf_exr_digest);
        }
        other => panic!("expected Cycles OPEN_EXR RenderSequence, got {other:?}"),
    }
    assert_ne!(digest1, wb_exr_digest);
    assert_ne!(digest1, wf_exr_digest);
}