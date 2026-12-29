//! Overlapping stream lifetimes across two identities, including cancellation
//! and out-of-order completion. Keep real permits, compare with a count model.
use ba_farm::{channels::ChannelLimiter, wire::StreamClass::*};
use tear_pbt::prelude::*;

#[tear_pbt::test(profile = "pr")]
fn interleaved_channels() {
    property(
        r#gen::vec(r#gen::u8_range(0..=255), 64..=512),
        |_, trace| {
            let peers = [ChannelLimiter::default(), ChannelLimiter::default()];
            let mut held = Vec::new();
            let mut counts = [[0; 4]; 2];
            for b in trace {
                let p = usize::from(b & 1);
                let i = usize::from((b >> 1) & 3);
                if b >= 176 && !held.is_empty() {
                    let (peer, class, permit): (usize, usize, _) =
                        held.swap_remove(usize::from(b) % held.len());
                    drop(permit);
                    counts[peer][class] -= 1;
                } else {
                    let permit = peers[p].acquire([Control, Interactive, Output, Bulk][i]);
                    // A replacement render connection may overlap its predecessor.
                    assert_eq!(permit.is_ok(), counts[p][i] < [2, 8, 4, 4][i]);
                    if let Ok(slot) = permit {
                        counts[p][i] += 1;
                        held.push((p, i, slot));
                    }
                }
            }
            drop(held);
            for peer in peers {
                let mut full = Vec::new();
                for (class, max) in [(Bulk, 4), (Output, 4), (Interactive, 8), (Control, 2)] {
                    for _ in 0..max {
                        full.push(peer.acquire(class).unwrap());
                    }
                    assert!(peer.acquire(class).is_err());
                }
            }
        },
    )
    .seed(0x424b4d31)
    .property_id("P-MUX-1")
    .title("mixed concurrent channel lifetimes never borrow another class or peer's slots")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn bridge_preserves_authority_and_lengths() {
    use ba_ui_rpc::{
        Query,
        binary::{MAGIC, bridge},
    };
    use serde_json::json;
    property(r#gen::vec(r#gen::u8_range(0..=255), 4..=64), |_, b| {
        let session = || format!("shot{}", b[0]);
        for q in [
            Query::List {},
            Query::Watch {
                session: session(),
                interval_ms: 100,
                once: b[0] & 1 == 1,
            },
            Query::Preview {
                session: session(),
                samples: 1 + b[1] % 16,
            },
            Query::PlaybackPack {
                session: session(),
                frame_start: Some(1),
                frame_end: None,
                include_skin: None,
            },
        ] {
            let wire = bridge::request(&q).unwrap();
            assert!(wire.starts_with(&MAGIC));
            let mut body = wire[4..].to_vec();
            let decoded = bridge::decode(&body).unwrap().unwrap();
            assert_eq!(json!(decoded), json!(q));
            body[1] = 1 + b[3] % 254;
            assert!(bridge::decode(&body).is_err());
        }
        let header = json!({"png_bytes":b.len(),"camera":session()});
        let mut prefix = bridge::prefix(&header).unwrap();
        assert_eq!(bridge::read(&mut prefix.as_slice()).unwrap(), header);
        prefix[8] ^= 1;
        assert!(bridge::read(&mut prefix.as_slice()).is_err());
    })
    .seed(0x424b5531)
    .property_id("P-MUX-2")
    .title("BKU1 bridge preserves query semantics, routing restrictions and raw lengths")
    .check();
}

/// Exercise QUIC's actual send and receive queues. Keep the request halves
/// open until the generated ordering has been enqueued; complete streams in
/// reverse and check the payload against its stream id, not completion order.
#[tear_pbt::test(profile = "pr")]
fn interleaved_quic_streams() {
    use ba_farm::{endpoint::Network, iroh::SecretKey, wire::ALPN};
    use std::time::Duration;
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (_a, _b, client, server) = runtime.block_on(async {
        let network = Network {
            loopback: true,
            ..Default::default()
        };
        let a = network.bind(SecretKey::generate()).await.unwrap();
        let b = network.bind(SecretKey::generate()).await.unwrap();
        b.set_alpns(vec![ALPN.to_vec()]);
        let (c, s) = tokio::join!(a.connect(network.address(&b).unwrap(), ALPN), async {
            b.accept().await.unwrap().await
        });
        (a, b, c.unwrap(), s.unwrap())
    });
    property(r#gen::vec(r#gen::u8_range(0..=255), 8..=32), |_, trace| {
        runtime.block_on(async {
            tokio::time::timeout(Duration::from_secs(5), async {
                let limiter = ChannelLimiter::default();
                let mut held = Vec::new();
                for &b in &trace {
                    let class = [Control, Interactive, Output, Bulk][usize::from(b % 4)];
                    let Ok(slot) = limiter.acquire(class) else {
                        continue;
                    };
                    let mut tx = if matches!(class, Control | Interactive | Output) {
                        client.open_bi().await.unwrap().0
                    } else {
                        client.open_uni().await.unwrap()
                    };
                    class.apply(&tx).unwrap();
                    assert_eq!(tx.priority().unwrap(), class.priority());
                    tx.write_all(&[b]).await.unwrap();
                    let rx = if matches!(class, Control | Interactive | Output) {
                        server.accept_bi().await.unwrap().1
                    } else {
                        server.accept_uni().await.unwrap()
                    };
                    assert_eq!(tx.id(), rx.id());
                    held.push((tx, rx, b, slot));
                }
                for (mut tx, mut rx, b, _slot) in held.into_iter().rev() {
                    tx.write_all(&trace).await.unwrap();
                    tx.finish().unwrap();
                    let bytes = rx.read_to_end(trace.len() + 1).await.unwrap();
                    assert_eq!(bytes[0], b);
                    assert_eq!(&bytes[1..], trace.as_slice());
                }
            })
            .await
            .unwrap();
        });
    })
    .seed(0x51554943)
    .property_id("P-MUX-3")
    .title("interleaved live QUIC streams retain class priority and isolate payloads")
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

mod adversarial_channels {
    use ba_core::dom::NativeEngine;
    use ba_ext::native_v2::{host_target_triple, target_lib_filenames};
    use ba_ffi::*;
    use std::ffi::{CStr, CString};
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::ptr;
    use std::sync::OnceLock;

    fn blood_version(path: &Path) -> (u32, u32, u32) {
        let out = Command::new(path)
            .arg("--version")
            .output()
            .unwrap_or_else(|e| panic!("failed to run {} --version: {e}", path.display()));
        assert!(
            out.status.success(),
            "{} --version failed: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8_lossy(&out.stdout);
        let line = text
            .lines()
            .find(|l| l.trim_start().starts_with("blood "))
            .unwrap_or_else(|| panic!("unexpected blood --version output: {text:?}"));
        let token = line
            .trim_start_matches("blood")
            .split_whitespace()
            .next()
            .expect("missing version token");
        let mut parts = token.split('.');
        let major = parts
            .next()
            .and_then(|s| s.parse::<u32>().ok())
            .expect("major version");
        let minor = parts
            .next()
            .and_then(|s| s.parse::<u32>().ok())
            .expect("minor version");
        let patch = parts
            .next()
            .map(|s| s.split(|c: char| !c.is_ascii_digit()).next().unwrap_or(""))
            .and_then(|s| s.parse::<u32>().ok())
            .expect("patch version");
        (major, minor, patch)
    }

    fn find_blood() -> Option<PathBuf> {
        if let Some(explicit) = std::env::var_os("BLOOD_BIN").filter(|v| !v.is_empty()) {
            let path = PathBuf::from(explicit);
            assert!(
                path.is_file(),
                "BLOOD_BIN points to a missing file: {}",
                path.display()
            );
            let version = blood_version(&path);
            assert!(
                version >= (0, 0, 26),
                "BLOOD_BIN {} is blood {}.{}.{}, require >= 0.0.26",
                path.display(),
                version.0,
                version.1,
                version.2
            );
            return Some(path);
        }
        let path_var = std::env::var_os("PATH")?;
        for dir in std::env::split_paths(&path_var) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let candidate = dir.join(if cfg!(windows) { "blood.exe" } else { "blood" });
            if candidate.is_file() && blood_version(&candidate) >= (0, 0, 26) {
                return Some(candidate);
            }
        }
        None
    }

    fn copy_dir(src: &Path, dst: &Path) {
        std::fs::create_dir_all(dst).unwrap();
        for entry in std::fs::read_dir(src).unwrap() {
            let entry = entry.unwrap();
            let target = dst.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy_dir(&entry.path(), &target);
            } else {
                std::fs::copy(entry.path(), target).unwrap();
            }
        }
    }

    fn error() -> String {
        unsafe { CStr::from_ptr(ba_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    fn ok(status: BaStatus) {
        assert_eq!(status, BaStatus::Ok, "{}", error());
    }

    fn rejected(status: BaStatus) -> String {
        assert_eq!(status, BaStatus::InvalidArgument, "{}", error());
        let message = error();
        assert!(!message.is_empty(), "a rejection must explain why");
        message
    }

    fn actor_extension_root() -> &'static Path {
        static DIR: OnceLock<tempfile::TempDir> = OnceLock::new();
        DIR.get_or_init(|| {
            let dir = tempfile::tempdir().unwrap();
            let blood = find_blood().expect("blood >= 0.0.26 not found via BLOOD_BIN or PATH");
            let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
            let source = repo.join("crates/ba-ext/testdata/actor_ext");
            copy_dir(&source, dir.path());
            let target = host_target_triple();
            let filename = target_lib_filenames("baku_test_actor", &target)
                .into_iter()
                .next()
                .expect("host target library filename");
            let out_lib = dir.path().join("lib").join(&target).join(filename);
            std::fs::create_dir_all(out_lib.parent().unwrap()).unwrap();
            let output = Command::new(&blood)
                .args([
                    "--no-color",
                    "build",
                    "actor_ext",
                    "--release",
                    "--emit",
                    "cdylib",
                    "-o",
                ])
                .arg(&out_lib)
                .current_dir(dir.path())
                .env("BLOOD_TOOLCHAIN", "local")
                .output()
                .expect("spawn blood build");
            assert!(
                output.status.success(),
                "blood build failed for actor_ext:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                out_lib.is_file(),
                "blood build did not produce {}",
                out_lib.display()
            );
            let package = CString::new(dir.path().to_str().unwrap()).unwrap();
            let (mut id, mut len) = ([0u8; 64], 0usize);
            ok(unsafe { ba_ext_load(package.as_ptr(), id.as_mut_ptr(), id.len(), &mut len) });
            assert!(len > 0);
            dir
        })
        .path()
    }

    fn bind(engine: &mut NativeEngine, entity: &str) {
        actor_extension_root();
        let entity = CString::new(entity).unwrap();
        let eval = CString::new("baku.test_actor.eval").unwrap();
        let words = [0x314C_4146u32, 8, 3, 0.2f32.to_bits()];
        let state: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let ((), _) = with_engine_scene(engine, |scene| {
            ok(unsafe {
                ba_actor_bind(
                    scene,
                    entity.as_ptr(),
                    eval.as_ptr(),
                    state.as_ptr(),
                    state.len(),
                    ptr::null_mut(),
                )
            });
        });
    }

    const SENTINEL_HASH: u64 = 0xA5A5_5A5A_DEAD_BEEF;

    struct KeyRow {
        name: &'static str,
        kind: u32,
        value: [f32; 4],
        id: Option<u32>,
    }

    fn get(
        engine: &mut NativeEngine,
        entity: &str,
        name: &str,
        frame: f32,
    ) -> (BaStatus, BaChannelValue) {
        let entity = CString::new(entity).unwrap();
        let name = CString::new(name).unwrap();
        let mut out = BaChannelValue {
            name_hash: SENTINEL_HASH,
            kind: 99,
            reserved: 77,
            v: [9.0; 4],
            id: 12345,
            previous_id: 54321,
        };
        let (status, _) = with_engine_scene(engine, |scene| unsafe {
            ba_actor_channel_get(scene, entity.as_ptr(), name.as_ptr(), frame, &mut out)
        });
        (status, out)
    }

    fn assert_untouched(out: &BaChannelValue) {
        assert_eq!(out.name_hash, SENTINEL_HASH);
        assert_eq!(out.kind, 99);
        assert_eq!(out.reserved, 77);
        assert_eq!(out.v, [9.0; 4]);
        assert_eq!((out.id, out.previous_id), (12345, 54321));
    }

    fn set(
        engine: &mut NativeEngine,
        entity: &str,
        name: &str,
        kind: u32,
        v: [f32; 4],
        id: u32,
    ) -> BaStatus {
        let entity = CString::new(entity).unwrap();
        let name = CString::new(name).unwrap();
        let (status, _) = with_engine_scene(engine, |scene| unsafe {
            ba_actor_channel_set(scene, entity.as_ptr(), name.as_ptr(), kind, v.as_ptr(), id)
        });
        status
    }

    #[allow(clippy::too_many_arguments)]
    fn keys(
        engine: &mut NativeEngine,
        entity: &str,
        name: &str,
        kind: u32,
        frames: &[f32],
        values: &[[f32; 4]],
        ids: Option<&[u32]>,
        interpolation: u32,
    ) -> BaStatus {
        let entity = CString::new(entity).unwrap();
        let name = CString::new(name).unwrap();
        let (status, _) = with_engine_scene(engine, |scene| unsafe {
            ba_actor_channel_keys(
                scene,
                entity.as_ptr(),
                name.as_ptr(),
                kind,
                frames.as_ptr(),
                values.as_flattened().as_ptr(),
                ids.map_or(ptr::null(), |ids| ids.as_ptr()),
                frames.len(),
                interpolation,
            )
        });
        status
    }

    fn clear(engine: &mut NativeEngine, entity: &str, name: &str) -> BaStatus {
        let entity = CString::new(entity).unwrap();
        let name = CString::new(name).unwrap();
        let (status, _) = with_engine_scene(engine, |scene| unsafe {
            ba_actor_channel_clear(scene, entity.as_ptr(), name.as_ptr())
        });
        status
    }

    fn assert_baseline(engine: &mut NativeEngine) {
        let (status, sway) = get(engine, "Leaner", "sway", 2.0);
        assert_eq!(status, BaStatus::Ok, "{}", error());
        assert_eq!(sway.v[0], 0.25);
        let (status, mode) = get(engine, "Leaner", "mode", 2.0);
        assert_eq!(status, BaStatus::Ok, "{}", error());
        assert_eq!(mode.id, 3);
        let (status, turn) = get(engine, "Leaner", "turn", 5.0);
        assert_eq!(status, BaStatus::Ok, "{}", error());
        assert_eq!(turn.v, [0., 0., 0., 1.]);
        let (status, wave) = get(engine, "Leaner", "wave", 0.0);
        assert_eq!(status, BaStatus::Ok, "{}", error());
        assert_eq!(wave.v, [0., 0., 1., 1.]);
        assert_eq!(wave.id, 0);
    }

    #[test]
    fn unknown_channel_names_fail_loudly_without_mutation() {
        let mut engine = NativeEngine::new().unwrap();
        bind(&mut engine, "Leaner");
        ok(set(
            &mut engine,
            "Leaner",
            "sway",
            0,
            [0.25, 0.0, 0.0, 0.0],
            0,
        ));
        ok(keys(
            &mut engine,
            "Leaner",
            "mode",
            3,
            &[0.0, 4.0],
            &[[0.0; 4], [0.0; 4]],
            Some(&[3, 7]),
            0,
        ));
        assert_baseline(&mut engine);

        for bad in ["swayy", "Sway", "look_at_x", " sway", "sway "] {
            let (status, out) = get(&mut engine, "Leaner", bad, 2.0);
            let message = rejected(status);
            assert!(
                message.contains(bad),
                "error should name {bad:?}: {message}"
            );
            for valid in ["sway", "turn", "wave", "mode"] {
                assert!(
                    message.contains(valid),
                    "error should list valid channel {valid}: {message}"
                );
            }
            assert_untouched(&out);

            let message = rejected(set(&mut engine, "Leaner", bad, 0, [1.0, 0.0, 0.0, 0.0], 0));
            assert!(
                message.contains(bad) && message.contains("sway"),
                "{message}"
            );

            let message = rejected(keys(
                &mut engine,
                "Leaner",
                bad,
                0,
                &[1.0, 2.0],
                &[[0.0; 4], [0.0; 4]],
                None,
                0,
            ));
            assert!(message.contains(bad), "{message}");
            assert_baseline(&mut engine);
        }

        for bad in ["", "ba_ext", "ba_ext.hack"] {
            let message = rejected(set(&mut engine, "Leaner", bad, 0, [1.0, 0.0, 0.0, 0.0], 0));
            assert!(
                message.contains("reserved") || message.contains("empty"),
                "{bad:?}: {message}"
            );
            let message = rejected(keys(
                &mut engine,
                "Leaner",
                bad,
                0,
                &[0.0],
                &[[0.0; 4]],
                None,
                0,
            ));
            assert!(
                message.contains("reserved") || message.contains("empty"),
                "{bad:?}: {message}"
            );
            let (status, out) = get(&mut engine, "Leaner", bad, 2.0);
            let message = rejected(status);
            assert!(!message.is_empty());
            assert_untouched(&out);
            assert_baseline(&mut engine);
        }

        for (name, kind, expected) in [
            ("sway", 1, ["float", "vec3"]),
            ("turn", 0, ["quat", "float"]),
            ("wave", 3, ["clip", "int"]),
            ("mode", 0, ["int", "float"]),
        ] {
            let message = rejected(set(&mut engine, "Leaner", name, kind, [0.0; 4], 0));
            assert!(
                message.contains(name)
                    && message.contains("expects kind")
                    && expected.iter().all(|token| message.contains(token)),
                "{message}"
            );
            let message = rejected(keys(
                &mut engine,
                "Leaner",
                name,
                kind,
                &[0.0],
                &[[0.0; 4]],
                None,
                0,
            ));
            assert!(
                message.contains(name)
                    && message.contains("expects kind")
                    && expected.iter().all(|token| message.contains(token)),
                "{message}"
            );
            assert_baseline(&mut engine);
        }

        let message = rejected(set(&mut engine, "Leaner", "sway", 99, [0.0; 4], 0));
        assert!(message.contains("unknown channel kind"), "{message}");
        let message = rejected(keys(
            &mut engine,
            "Leaner",
            "sway",
            99,
            &[0.0],
            &[[0.0; 4]],
            None,
            0,
        ));
        assert!(message.contains("unknown channel kind"), "{message}");
        assert_baseline(&mut engine);
    }

    #[test]
    fn channel_values_and_keys_reject_nonfinite_bad_values_and_bad_frames() {
        let mut engine = NativeEngine::new().unwrap();
        bind(&mut engine, "Leaner");
        ok(set(
            &mut engine,
            "Leaner",
            "sway",
            0,
            [0.25, 0.0, 0.0, 0.0],
            0,
        ));
        ok(keys(
            &mut engine,
            "Leaner",
            "mode",
            3,
            &[0.0, 4.0],
            &[[0.0; 4], [0.0; 4]],
            Some(&[3, 7]),
            0,
        ));

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let message = rejected(set(&mut engine, "Leaner", "sway", 0, [bad, 0., 0., 0.], 0));
            assert!(message.contains("finite"), "{message}");
            let message = rejected(keys(
                &mut engine,
                "Leaner",
                "sway",
                0,
                &[0.0],
                &[[bad, 0., 0., 0.]],
                None,
                0,
            ));
            assert!(message.contains("finite"), "{message}");
            let message = rejected(keys(
                &mut engine,
                "Leaner",
                "sway",
                0,
                &[bad],
                &[[1., 0., 0., 0.]],
                None,
                0,
            ));
            assert!(message.contains("finite"), "{message}");
            let (status, out) = get(&mut engine, "Leaner", "sway", bad);
            let message = rejected(status);
            assert!(
                message.contains("finite") && message.contains("frame"),
                "{message}"
            );
            assert_untouched(&out);
            let message = rejected(set(&mut engine, "Leaner", "turn", 2, [0., bad, 0., 1.], 0));
            assert!(message.contains("finite"), "{message}");
            let message = rejected(set(&mut engine, "Leaner", "wave", 4, [0., 1., 0., bad], 0));
            assert!(message.contains("finite"), "{message}");
        }

        let message = rejected(set(&mut engine, "Leaner", "turn", 2, [0.0; 4], 0));
        assert!(
            message.contains("quaternion") || message.contains("length"),
            "{message}"
        );
        let message = rejected(keys(
            &mut engine,
            "Leaner",
            "turn",
            2,
            &[0.0],
            &[[0.0; 4]],
            None,
            0,
        ));
        assert!(
            message.contains("quaternion") || message.contains("length"),
            "{message}"
        );

        let message = rejected(set(&mut engine, "Leaner", "wave", 4, [0., 1., -0.5, 0.], 0));
        assert!(message.contains("blend"), "{message}");
        let message = rejected(keys(
            &mut engine,
            "Leaner",
            "wave",
            4,
            &[0.0],
            &[[0., 1., -0.5, 0.]],
            Some(&[1]),
            0,
        ));
        assert!(message.contains("blend"), "{message}");

        let big = (1u32 << 24) + 1;
        let message = rejected(set(&mut engine, "Leaner", "mode", 3, [0.0; 4], big));
        assert!(
            message.contains("2^24") || message.contains("keyed"),
            "{message}"
        );
        let message = rejected(keys(
            &mut engine,
            "Leaner",
            "mode",
            3,
            &[0.0],
            &[[0.0; 4]],
            Some(&[big]),
            0,
        ));
        assert!(
            message.contains("2^24") || message.contains("keyed"),
            "{message}"
        );

        for frames in [[2.0, 2.0], [3.0, 1.0]] {
            let message = rejected(keys(
                &mut engine,
                "Leaner",
                "sway",
                0,
                &frames,
                &[[1.0; 4], [2.0; 4]],
                None,
                0,
            ));
            assert!(
                message.contains("rise") || message.contains("strict"),
                "{message}"
            );
        }
        let message = rejected(keys(&mut engine, "Leaner", "sway", 0, &[], &[], None, 0));
        assert!(message.contains("key"), "{message}");

        assert_baseline(&mut engine);
    }

    #[test]
    fn clear_known_channel_removes_keys_and_returns_declared_default() {
        let mut engine = NativeEngine::new().unwrap();
        bind(&mut engine, "Leaner");
        ok(set(
            &mut engine,
            "Leaner",
            "sway",
            0,
            [0.7, 0.0, 0.0, 0.0],
            0,
        ));
        ok(keys(
            &mut engine,
            "Leaner",
            "sway",
            0,
            &[0.0, 4.0],
            &[[2.0, 0., 0., 0.], [0.5, 0., 0., 0.]],
            None,
            0,
        ));
        let (status, value) = get(&mut engine, "Leaner", "sway", 2.0);
        assert_eq!(status, BaStatus::Ok, "{}", error());
        assert!((value.v[0] - 1.25).abs() < 1e-5, "{:?}", value.v);
        ok(clear(&mut engine, "Leaner", "sway"));
        let (status, value) = get(&mut engine, "Leaner", "sway", 2.0);
        assert_eq!(status, BaStatus::Ok, "{}", error());
        assert_eq!(value.v[0], 0.0);
        ok(set(
            &mut engine,
            "Leaner",
            "sway",
            0,
            [0.3, 0.0, 0.0, 0.0],
            0,
        ));
        let (status, value) = get(&mut engine, "Leaner", "sway", 9.0);
        assert_eq!(status, BaStatus::Ok, "{}", error());
        assert_eq!(value.v[0], 0.3);

        ok(keys(
            &mut engine,
            "Leaner",
            "mode",
            3,
            &[0.0, 4.0],
            &[[0.0; 4], [0.0; 4]],
            Some(&[9, 12]),
            0,
        ));
        let (status, value) = get(&mut engine, "Leaner", "mode", 2.0);
        assert_eq!(status, BaStatus::Ok, "{}", error());
        assert_eq!(value.id, 9);
        ok(clear(&mut engine, "Leaner", "mode"));
        let (status, value) = get(&mut engine, "Leaner", "mode", 0.0);
        assert_eq!(status, BaStatus::Ok, "{}", error());
        assert_eq!(value.id, 0);
        assert_eq!(value.v[0], 0.0);
    }

    #[test]
    fn clear_unknown_channel_name_fails_loudly() {
        let mut engine = NativeEngine::new().unwrap();
        bind(&mut engine, "Leaner");
        ok(set(
            &mut engine,
            "Leaner",
            "sway",
            0,
            [0.25, 0.0, 0.0, 0.0],
            0,
        ));
        for bad in ["swayy", "missing", "", "ba_ext.hack"] {
            let status = clear(&mut engine, "Leaner", bad);
            assert_eq!(
                status,
                BaStatus::InvalidArgument,
                "clearing unknown channel {bad:?} returned {status:?} without a descriptive error"
            );
            let message = rejected(status);
            if !bad.is_empty() {
                assert!(
                    message.contains(bad)
                        || message.contains("unknown")
                        || message.contains("reserved"),
                    "{bad:?}: {message}"
                );
            }
            let (status, value) = get(&mut engine, "Leaner", "sway", 1.0);
            assert_eq!(status, BaStatus::Ok, "{}", error());
            assert_eq!(value.v[0], 0.25);
        }
    }

    #[test]
    fn keying_rejects_out_of_range_interpolation_on_every_channel_kind() {
        let mut engine = NativeEngine::new().unwrap();
        bind(&mut engine, "Leaner");
        ok(set(
            &mut engine,
            "Leaner",
            "sway",
            0,
            [0.25, 0.0, 0.0, 0.0],
            0,
        ));
        ok(keys(
            &mut engine,
            "Leaner",
            "mode",
            3,
            &[0.0, 4.0],
            &[[0.0; 4], [0.0; 4]],
            Some(&[3, 7]),
            0,
        ));
        let mut failures = Vec::new();
        for interpolation in [3u32, u32::MAX] {
            let rows = [
                KeyRow {
                    name: "sway",
                    kind: 0,
                    value: [1., 0., 0., 0.],
                    id: None,
                },
                KeyRow {
                    name: "turn",
                    kind: 2,
                    value: [0., 0., 0., 1.],
                    id: None,
                },
                KeyRow {
                    name: "mode",
                    kind: 3,
                    value: [0.0; 4],
                    id: Some(1),
                },
                KeyRow {
                    name: "wave",
                    kind: 4,
                    value: [0., 1., 0., 0.],
                    id: Some(1),
                },
            ];
            for row in rows {
                let ids = row.id.map(|id| [id]);
                let status = keys(
                    &mut engine,
                    "Leaner",
                    row.name,
                    row.kind,
                    &[0.0],
                    &[row.value],
                    ids.as_ref().map(|ids| ids.as_slice()),
                    interpolation,
                );
                if status != BaStatus::InvalidArgument {
                    failures.push(format!(
                        "{} kind {} interpolation {interpolation} returned {status:?}",
                        row.name, row.kind
                    ));
                    continue;
                }
                let message = error();
                if !message.contains("interpolation") {
                    failures.push(format!(
                        "{} kind {} interpolation {interpolation} error: {message}",
                        row.name, row.kind
                    ));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "out-of-range interpolation must be rejected for every kind: {failures:?}"
        );
        assert_baseline(&mut engine);
    }

    #[test]
    fn animation_keyframes_reject_unknown_paths_wrong_arity_and_nonfinite_keys() {
        let mut engine = NativeEngine::new().unwrap();
        let object = engine.create_object("Animated", None).unwrap();
        let before = engine.get_json(object, "location").unwrap();

        let error = engine
            .keyframes_insert(object, "location", &[(0.0, vec![1.0, 2.0])])
            .unwrap_err()
            .message;
        assert!(
            error.contains("location") && error.contains("3 component") && error.contains("2"),
            "{error}"
        );
        let error = engine
            .keyframes_insert(object, "location", &[(0.0, vec![f32::NAN, 0.0, 0.0])])
            .unwrap_err()
            .message;
        assert!(
            error.contains("non-finite") && error.contains("location"),
            "{error}"
        );
        let error = engine
            .keyframes_insert(object, "location", &[(f64::NAN, vec![0.0; 3])])
            .unwrap_err()
            .message;
        assert!(
            error.contains("non-finite") && error.contains("frame"),
            "{error}"
        );
        for frames in [
            [(1.0, vec![0.0; 3]), (1.0, vec![1.0; 3])],
            [(3.0, vec![0.0; 3]), (1.0, vec![1.0; 3])],
        ] {
            let error = engine
                .keyframes_insert(object, "location", &frames)
                .unwrap_err()
                .message;
            assert!(
                error.contains("rise") || error.contains("strict"),
                "{error}"
            );
        }
        let error = engine
            .keyframes_insert(object, "", &[(0.0, vec![0.0; 3])])
            .unwrap_err()
            .message;
        assert!(error.contains("path"), "{error}");
        let error = engine
            .keyframes_insert(object, "not_a_property", &[(0.0, vec![1.0])])
            .unwrap_err()
            .message;
        assert!(
            error.contains("not_a_property") || error.contains("property"),
            "{error}"
        );

        let error = engine
            .keyframe_insert(object, "location", 9, Some(1.0))
            .unwrap_err()
            .message;
        assert!(
            error.contains("9") || error.contains("index") || error.contains("range"),
            "{error}"
        );
        let error = engine
            .keyframe_insert(object, "location", 0, Some(f64::NAN))
            .unwrap_err()
            .message;
        assert!(error.contains("finite"), "{error}");
        let error = engine
            .keyframe_insert(object, "not_a_property", 0, Some(1.0))
            .unwrap_err()
            .message;
        assert!(
            error.contains("not_a_property") || error.contains("property"),
            "{error}"
        );
        assert_eq!(engine.get_json(object, "location").unwrap(), before);
    }

    fn check_pose_and_interpolation_rejections(scene: u64, id: u32) {
        ok(ba_scene_pose(scene, id, 0, 0, 1.0, 2.0, 3.0));
        for channel in [6, 99, u32::MAX] {
            let message = rejected(ba_scene_pose(scene, id, channel, 0, 0., 0., 0.));
            assert!(message.contains("unknown pose channel"), "{message}");
        }
        for channel in [2, 5] {
            let message = rejected(ba_scene_pose(scene, id, channel, 0, 1.0, 0.0, 1.0));
            assert!(
                message.contains("zero") || message.contains("scale"),
                "{message}"
            );
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let message = rejected(ba_scene_pose(scene, id, 0, 0, bad, 0.0, 0.0));
            assert!(message.contains("finite"), "{message}");
            let message = rejected(ba_scene_pose(scene, id, 3, 0, 0.0, 0.0, bad));
            assert!(message.contains("finite"), "{message}");
        }
        let message = rejected(ba_anim_set_interpolation(scene, id, 7, 0));
        assert!(
            message.contains("channel") && message.contains("range"),
            "{message}"
        );
        let message = rejected(ba_anim_set_interpolation(scene, id, 0, 3));
        assert!(
            message.contains("mode") && message.contains("range"),
            "{message}"
        );
        ok(ba_anim_set_interpolation(scene, id, 0, 0));
    }

    #[test]
    fn ffi_pose_and_interpolation_channels_reject_bad_names_values_and_modes() {
        let mut scene = 0u64;
        ok(unsafe { ba_scene_new(&mut scene) });
        let mut id = 0u32;
        ok(unsafe { ba_scene_primitive(scene, c"Box".as_ptr(), 0, 1., 1., 1., 0, &mut id) });
        check_pose_and_interpolation_rejections(scene, id);
        ok(unsafe { ba_scene_free(scene) });

        let mut engine = NativeEngine::new().unwrap();
        let ((), _) = with_engine_scene(&mut engine, |scene| {
            let mut id = 0u32;
            ok(unsafe { ba_scene_primitive(scene, c"Box".as_ptr(), 0, 1., 1., 1., 0, &mut id) });
            check_pose_and_interpolation_rejections(scene, id);
        });
    }
}
