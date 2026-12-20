//! Exercise the same source in the isolated Tear workspace and the pure Rust
//! scene graph crate. Native rendering is an explicit, worker-backed gate.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-pbt"))]
#[test]
fn perf_mog() {
    let mut cmd = std::process::Command::new(env!("CARGO"));
    cmd.current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
        .args([
            "test",
            "--locked",
            "--release",
            "-p",
            "ba-scene-graph",
            "--lib",
            "pbt_perf_mog",
            "--",
            "--test-threads=1",
        ]);
    if std::env::var_os("BA_CYCLES_WORKER").is_some()
        && std::env::var("BA_CYCLES_DEVICES")
            .is_ok_and(|devices| devices.split(',').any(|d| d.trim() == "OPTIX"))
    {
        cmd.arg("--include-ignored");
    }
    assert!(cmd.status().unwrap().success(), "P-PM-1..4");
}

#[cfg(feature = "standalone-pbt")]
#[path = "../../crates/ba-scene-graph/tests/common/mod.rs"]
mod common;

#[cfg(feature = "standalone-pbt")]
mod cases {
    use super::common::*;
    #[cfg(target_os = "linux")]
    use crate::lease::*;
    use crate::*;
    use std::borrow::Cow;

    /// P-PM-1: force both scheduling policies, including on small streams.
    #[test]
    fn parallel_wire_identity() {
        for seed in 1..=1024u32 {
            let make = || {
                let mut n = seed;
                let mut next = || {
                    n ^= n << 13;
                    n ^= n >> 17;
                    n ^= n << 5;
                    n
                };
                let mut scene = fixture();
                let mut mesh = grid(8 + next() % 24);
                for p in &mut mesh.positions {
                    p[2] = if next() & 3 == 0 {
                        -0.0
                    } else {
                        next() as f32 / u32::MAX as f32
                    };
                }
                for flag in &mut mesh.tri_flags {
                    *flag = (next() % 16) as u8;
                }
                scene.meshes.insert(id(2), mesh);
                scene
            };
            let serial = make().build_with_threshold(usize::MAX).unwrap();
            let parallel = make().build_with_threshold(512).unwrap();
            assert_eq!(serial.root(), parallel.root(), "P-PM-1 seed={seed}");
            assert_eq!(
                serial.descriptor(),
                parallel.descriptor(),
                "P-PM-1 seed={seed}"
            );
            assert!(
                serial
                    .slabs()
                    .map(Slab::bytes)
                    .eq(parallel.slabs().map(Slab::bytes)),
                "P-PM-1 seed={seed}"
            );
            let wire = parallel.descriptor();
            Validated::new(&wire, parallel.slabs().map(Slab::bytes)).unwrap();
        }
    }

    /// P-PM-2: segmentation cannot affect an asset identity or replace bytes.
    #[test]
    fn encoded_asset_identity() {
        let mut scene = fixture();
        let mut bytes = b"BAUDIM01\x01\0\0\0\xe9\x03\0\0".to_vec();
        bytes.extend_from_slice(&65536u32.to_le_bytes());
        bytes.extend((0..65536).map(|n| n as u8));
        let expected = wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
        let key: Id = expected[..16].try_into().unwrap();
        let mut original = None;
        for size in [8, 12, 64, 1023, 4096, bytes.len()] {
            let hash = scene
                .assets
                .intern_encoded(bytes.chunks(size).map(Cow::Borrowed).collect())
                .unwrap();
            assert_eq!(hash, expected, "P-PM-2");
            let ptr = scene.assets.0[&key].as_ptr();
            assert_eq!(
                *original.get_or_insert(ptr),
                ptr,
                "P-PM-2 redundant allocation"
            );
        }
        assert_eq!(scene.assets.0.len(), 1, "P-PM-2");
        let mut collision = scene.assets.clone();
        collision.0.get_mut(&key).unwrap()[20] ^= 1;
        assert!(
            matches!(
                collision.intern_encoded(vec![Cow::Borrowed(&bytes)]),
                Err(Error::Digest)
            ),
            "P-PM-2"
        );
        let snap = scene.build().unwrap();
        assert_eq!(snap.asset(key), Some(bytes.as_slice()), "P-PM-2");
        let mut corrupt = bytes;
        corrupt[100] ^= 1;
        let payloads = snap.slabs().map(|s| {
            if s.entry.hash == expected {
                &corrupt[..]
            } else {
                s.bytes()
            }
        });
        assert!(
            matches!(
                Validated::new(&snap.descriptor(), payloads),
                Err(Error::Digest)
            ),
            "P-PM-2"
        );
    }

    /// P-PM-3: compare both pixel planes, excluding timestamped frame headers.
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires BA_CYCLES_WORKER and an OptiX GPU"]
    fn worker_pixel_identity() {
        use std::{
            fs,
            io::{BufRead, BufReader, Write},
            process::{Command, Stdio},
        };
        let worker =
            fs::canonicalize(std::env::var_os("BA_CYCLES_WORKER").expect("P-PM-3 worker")).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let mut scene = fixture();
        scene.color.view = scene.resources.string("AgX").unwrap();
        let mut plane = grid(320);
        for [x, y, z] in &mut plane.positions {
            *x = *x / 32. - 5.;
            *y = *y / 32. - 5.;
            *z = -2.;
        }
        scene.meshes.insert(id(2), plane);
        let snap = scene.build().unwrap();
        let lease = Epoch::default().lease(&snap, Alignment::Cpu).unwrap();
        fs::write(dir.path().join("scene.bsg"), snap.descriptor()).unwrap();
        let len = lease
            .ticket()
            .entries
            .iter()
            .map(|e| e.allocation_len as usize)
            .sum();
        fs::write(
            dir.path().join("scene.bin"),
            &lease.region().map(len).unwrap()[..],
        )
        .unwrap();
        let render = |serial| {
            let mut cmd = Command::new(&worker);
            cmd.current_dir(dir.path())
                .args(["--serve", "stdio", "--device", "OPTIX"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .env_remove("LD_LIBRARY_PATH")
                .env_remove("DYLD_LIBRARY_PATH")
                .env_remove("BA_CYCLES_SERIAL");
            if serial {
                cmd.env("BA_CYCLES_SERIAL", "1");
            }
            let mut child = cmd.spawn().unwrap();
            let request = r#"{"revision":0,"width":512,"height":512,"progressive_samples":[4],"denoise_start_sample":0,"cancel_previous":true,"bsg_path":"scene.bsg","arena_path":"scene.bin"}"#;
            writeln!(child.stdin.as_mut().unwrap(), "{request}").unwrap();
            let mut line = String::new();
            BufReader::new(child.stdout.take().unwrap())
                .read_line(&mut line)
                .unwrap();
            let path = line
                .split_once("\"shm_path\":\"")
                .and_then(|(_, s)| s.split_once('"'))
                .map(|(path, _)| path);
            let frame = path.map(fs::read);
            drop(child.stdin.take());
            assert!(child.wait().unwrap().success(), "P-PM-3 {line}");
            let frame = frame.unwrap_or_else(|| panic!("P-PM-3 {line}")).unwrap();
            assert_eq!(frame.len(), 64 + 512 * 512 * 20, "P-PM-3");
            assert!(
                frame[64..64 + 512 * 512 * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|p| p[0] != frame[64]),
                "P-PM-3 flat fixture"
            );
            frame
        };
        let a = render(true);
        let b = render(false);
        let split = 64 + 512 * 512 * 4;
        let display = a[64..split]
            .iter()
            .zip(&b[64..split])
            .map(|(&x, &y)| ((f64::from(x) - f64::from(y)) / 255.).powi(2))
            .sum::<f64>();
        let linear = a[split..]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(b[split..].as_chunks::<4>().0)
            .map(|(&x, &y)| {
                (f64::from(f32::from_le_bytes(x)) - f64::from(f32::from_le_bytes(y))).powi(2)
            })
            .sum::<f64>();
        for (name, error) in [("AgX", display), ("linear", linear)] {
            let db = -10. * (error / (512. * 512. * 4.)).log10();
            eprintln!("P-PM-3 {name} {db} dB");
            assert!(db >= 100., "P-PM-3 {name} {db} dB");
        }
    }

    /// P-PM-4: isolate the RSS counter from concurrent tests. After warm-up,
    /// repeated 16 MiB loads must not retain a growing history of regions.
    #[cfg(target_os = "linux")]
    #[test]
    fn bounded_rss() {
        if std::env::var_os("BA_PM_RSS_CHILD").is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .env("BA_PM_RSS_CHILD", "1")
                .args(["--exact", "pbt_perf_mog::cases::bounded_rss"])
                .status()
                .unwrap();
            assert!(status.success(), "P-PM-4");
            return;
        }
        let rss = || {
            let status = std::fs::read_to_string("/proc/self/status").unwrap();
            status
                .lines()
                .find(|s| s.starts_with("VmRSS:"))
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse::<usize>()
                .unwrap()
        };
        let epoch = Epoch::default();
        let mut warm = 0;
        for n in 1..=24 {
            {
                let mut scene = fixture();
                scene.assets.0.insert(id(3), vec![n; 16 << 20]);
                let snap = scene.build().unwrap();
                let guard = epoch.lease(&snap, Alignment::Cpu).unwrap();
                let view = guard.map().unwrap();
                assert_eq!(view.asset(id(3)).unwrap()[0], n, "P-PM-4");
                assert!(epoch.publish(view), "P-PM-4");
                epoch.retire();
            }
            assert_eq!(
                (epoch.live_leases(), epoch.live_regions()),
                (0, 0),
                "P-PM-4"
            );
            if n <= 4 {
                warm = warm.max(rss());
            } else {
                assert!(rss() <= warm + 32 * 1024, "P-PM-4 round {n}");
            }
        }
    }
}
