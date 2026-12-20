//! Run in the standalone graph even when invoked by the Tear workspace.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-pbt"))]
#[test]
fn standalone_ffi_properties() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "-p",
                "ba-ffi",
                "--test",
                "pbt_ffi_aovs_wake"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-pbt")]
mod standalone {
    use ba_ffi::{BaStatus::*, *};
    use ba_fluid_gpu::wake::{WakeConfig, cpu_frame};
    use std::{
        ffi::{CStr, CString},
        ptr::{null, null_mut},
    };

    #[test]
    fn null_stale_wrong_type_and_thread_local_errors() {
        unsafe {
            assert_eq!(ba_scene_new(null_mut()), InvalidArgument);
            let message = CStr::from_ptr(ba_last_error()).to_owned();
            assert!(!message.is_empty());
            std::thread::spawn(|| {
                assert!(CStr::from_ptr(ba_last_error()).is_empty());
                assert_eq!(ba_fluid_free(u64::MAX), InvalidHandle);
            })
            .join()
            .unwrap();
            assert_eq!(CStr::from_ptr(ba_last_error()), message.as_c_str());
            for _ in 0..100 {
                let mut s = 0;
                assert_eq!(ba_scene_new(&mut s), Ok);
                assert_ne!(s, 0);
                assert_eq!(ba_fluid_step_ns(s, 0), InvalidHandle);
                assert_eq!(
                    ba_scene_add_mesh(s, c"M".as_ptr(), null(), usize::MAX, null(), 1, &mut 0),
                    InvalidArgument
                );
                assert_eq!(ba_scene_set_transform(s, 0, null()), InvalidArgument);
                assert_eq!(ba_scene_free(s), Ok);
                assert_eq!(ba_scene_free(s), InvalidHandle);
            }
            assert_eq!(ba_scene_free(0), InvalidHandle);
            assert_eq!(ba_fluid_create(null(), &mut 0), InvalidArgument);
            assert_eq!(
                ba_render_bsg1(null(), null(), null(), null(), null(), null()),
                InvalidArgument
            );
        }
    }

    #[test]
    fn concurrent_free_is_linearizable() {
        for _ in 0..32 {
            let mut s = 0;
            assert_eq!(unsafe { ba_scene_new(&mut s) }, Ok);
            let other = std::thread::spawn(move || unsafe { ba_scene_free(s) });
            let a = unsafe { ba_scene_free(s) };
            let b = other.join().unwrap();
            assert!(matches!((a, b), (Ok, InvalidHandle) | (InvalidHandle, Ok)));
        }
    }

    #[test]
    fn scene_round_trip_and_bsg1() {
        let dir = tempfile::tempdir().unwrap();
        let path = |name: &str| CString::new(dir.path().join(name).to_str().unwrap()).unwrap();
        let (blend, bsg, arena) = (path("test.blend"), path("test.bsg"), path("arena.bin"));
        let mut scene = 0;
        let mut id = u32::MAX;
        let xyz = [-1., -1., 0., 1., -1., 0., 0., 1., 0.];
        unsafe {
            assert_eq!(ba_scene_new(&mut scene), Ok);
            for (indices, expected) in [
                ([0, 1, 3], InvalidArgument),
                ([0, 0, 1], InvalidArgument),
                ([0, 1, 2], Ok),
            ] {
                assert_eq!(
                    ba_scene_add_mesh(
                        scene,
                        c"Triangle".as_ptr(),
                        xyz.as_ptr(),
                        3,
                        indices.as_ptr(),
                        1,
                        &mut id
                    ),
                    expected
                );
            }
            assert_eq!(id, 0);
            assert_eq!(
                ba_scene_set_transform(scene, id, [f32::NAN; 9].as_ptr()),
                InvalidArgument
            );
            assert_eq!(ba_scene_save_blend(scene, blend.as_ptr()), Ok);
            assert_eq!(ba_scene_free(scene), Ok);
            assert_eq!(ba_scene_open_blend(blend.as_ptr(), &mut scene), Ok);
            assert_eq!(
                ba_scene_export_bsg1(scene, bsg.as_ptr(), arena.as_ptr(), 64, 64, 2),
                Ok
            );
            assert_eq!(ba_scene_free(scene), Ok);
        }
        let d = std::fs::read(dir.path().join("test.bsg")).unwrap();
        assert_eq!(&d[..4], b"BSG1");
        assert!(
            std::fs::metadata(dir.path().join("arena.bin"))
                .unwrap()
                .len()
                > 0
        );
    }

    fn config() -> BaWakeConfig {
        BaWakeConfig {
            width: 64,
            height: 128,
            v_boat_m_s: 9.,
            beam_m: 2.5,
            length_m: 7.,
            meters_per_px: 0.125,
            transom_px: [32., 4.],
            prop_count: 2,
            props: [-0.6, 0.6].map(|x| BaProp {
                x_offset_m: x,
                aft_m: 0.2,
                radius_m: 0.22,
                immersion: 1.,
            }),
        }
    }

    #[test]
    fn invalid_config_precedes_device_creation() {
        let mut c = config();
        for count in [0, 3, u32::MAX] {
            c.prop_count = count;
            assert_eq!(unsafe { ba_fluid_create(&c, &mut 0) }, InvalidArgument);
        }
        c.prop_count = 1;
        c.width = u32::MAX;
        assert_eq!(unsafe { ba_fluid_create(&c, &mut 0) }, InvalidArgument);
    }

    fn mask(id: u64, kind: u32) -> Vec<f32> {
        let mut n = 0;
        unsafe {
            assert_eq!(
                ba_fluid_read_mask(id, kind, null_mut(), 0, &mut n),
                BufferTooSmall
            );
            assert_eq!(n, 64 * 128 * if kind == 4 { 3 } else { 1 });
            let mut data = vec![-99.; n];
            assert_eq!(
                ba_fluid_read_mask(id, kind, data.as_mut_ptr(), n - 1, &mut n),
                BufferTooSmall
            );
            assert!(data.iter().all(|v| *v == -99.));
            assert_eq!(
                ba_fluid_read_mask(id, kind, data.as_mut_ptr(), n, &mut n),
                Ok
            );
            assert!(data.iter().all(|x| x.is_finite()));
            if kind < 3 {
                assert!(data.iter().all(|x| (0.0..=1.).contains(x)));
            }
            data
        }
    }

    #[test]
    fn wake_cpu_seek_and_immersion_properties() {
        let mut cfg = WakeConfig {
            width: 80,
            height: 128,
            transom_px: [40., 6.],
            meters_per_px: 0.1,
            ..WakeConfig::default()
        };
        let first = cpu_frame(&cfg, 0).unwrap();
        for t in [1, 16_666_667, 1_000_000_000, u64::MAX] {
            let f = cpu_frame(&cfg, t).unwrap();
            for plane in [&f.coverage, &f.bubble_opacity, &f.spray] {
                assert!(plane.iter().all(|x| (0.0..=1.0).contains(x)));
            }
            assert!(f.height.iter().all(|x| x.is_finite()));
            assert!(
                f.normal
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .all(|n| (n.iter().map(|x| x * x).sum::<f32>() - 1.).abs() < 1e-4)
            );
            assert!(
                f.coverage
                    .iter()
                    .zip(&f.bubble_opacity)
                    .all(|(&x, &b)| x == 0. || b > 0.)
            );
        }
        assert_eq!(cpu_frame(&cfg, 0).unwrap().coverage, first.coverage);
        cfg.props[0].immersion = 0.;
        let turn = cpu_frame(&cfg, 0).unwrap();
        let lost = first
            .bubble_opacity
            .iter()
            .zip(&turn.bubble_opacity)
            .map(|(a, b)| a - b)
            .sum::<f32>();
        assert!(lost > 0.);
        cfg.props.truncate(1);
        cfg.props[0].immersion = 1.;
        assert!(cpu_frame(&cfg, 0).unwrap().spray.iter().any(|&x| x > 0.));
    }

    #[test]
    #[ignore = "requires a compute adapter"]
    fn gpu_seek_parity_and_100_lifetimes() {
        let c = config();
        let cfg = WakeConfig {
            width: c.width,
            height: c.height,
            v_boat_m_s: c.v_boat_m_s,
            beam_m: c.beam_m,
            length_m: c.length_m,
            meters_per_px: c.meters_per_px,
            transom_px: c.transom_px,
            props: c
                .props
                .iter()
                .map(|p| ba_fluid_gpu::wake::Prop {
                    x_offset_m: p.x_offset_m,
                    aft_m: p.aft_m,
                    radius_m: p.radius_m,
                    immersion: p.immersion,
                })
                .collect(),
        };
        let mut id = 0;
        unsafe {
            assert_eq!(ba_fluid_create(&c, &mut id), Ok);
            assert_eq!(
                ba_fluid_read_mask(id, 0, null_mut(), 0, &mut 0),
                InvalidArgument
            );
            let mut first = None;
            for t in [250_000_000, 1_500_000_000, 0, 250_000_000] {
                assert_eq!(ba_fluid_step_ns(id, t), Ok);
                let cpu = cpu_frame(&cfg, t).unwrap();
                let gpu = (0..5).map(|i| mask(id, i)).collect::<Vec<_>>();
                assert!(gpu[0].iter().any(|&x| x > 0.));
                assert!(gpu[0].iter().zip(&gpu[1]).all(|(&f, &b)| f == 0. || b > 0.));
                for (i, reference) in [
                    &cpu.coverage,
                    &cpu.bubble_opacity,
                    &cpu.spray,
                    &cpu.height,
                    &cpu.normal,
                ]
                .iter()
                .enumerate()
                {
                    assert_eq!(gpu[i].len(), reference.len());
                    let max = gpu[i]
                        .iter()
                        .zip(reference.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    eprintln!("t={t} pass={i} max_abs={max}");
                    assert!(max < 0.002);
                }
                if t == 250_000_000 {
                    if let Some(previous) = first.as_ref() {
                        assert_eq!(&gpu, previous);
                    }
                    first = Some(gpu);
                }
            }
            for i in 0..100 {
                let mut next = 0;
                assert_eq!(ba_fluid_create(&c, &mut next), Ok);
                assert_eq!(ba_fluid_step_ns(next, i * 16_666_667), Ok);
                assert_eq!(ba_fluid_free(next), Ok);
                assert_eq!(ba_fluid_step_ns(next, 0), InvalidHandle);
            }
            assert_eq!(ba_fluid_free(id), Ok);
        }
    }
}

#[cfg(feature = "standalone-pbt")]
mod cycles {
    use ba_ffi::{BaStatus, ba_last_error, ba_render_bsg1};
    use std::{
        collections::BTreeMap,
        env,
        ffi::{CStr, CString},
        path::{Path, PathBuf},
        time::Instant,
    };

    const PASSES:&CStr=c"beauty,alpha,normal,depth,albedo,emission,diffuse_direct,glossy_direct,transmittance,holdout";
    fn arg(name: &str) -> PathBuf {
        PathBuf::from(env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
    }
    fn render(worker: &Path, device: &CStr, out: &Path, multi: bool) -> f64 {
        let stem = arg("BA_AOV_SCENE");
        let path = |p: &Path| CString::new(p.to_str().unwrap()).unwrap();
        let args = [
            path(worker),
            path(&stem),
            path(&stem.with_extension("bin")),
            path(out),
        ];
        let start = Instant::now();
        let status = unsafe {
            ba_render_bsg1(
                args[0].as_ptr(),
                args[1].as_ptr(),
                args[2].as_ptr(),
                args[3].as_ptr(),
                device.as_ptr(),
                if multi {
                    PASSES.as_ptr()
                } else {
                    std::ptr::null()
                },
            )
        };
        let time = start.elapsed().as_secs_f64();
        assert_eq!(status, BaStatus::Ok, "{:?}", unsafe {
            CStr::from_ptr(ba_last_error())
        });
        time
    }

    struct Pixels {
        dims: (usize, usize),
        channels: BTreeMap<String, Vec<f32>>,
    }
    fn read(path: &Path) -> Pixels {
        let layer = exr::prelude::read_first_flat_layer_from_file(path)
            .unwrap()
            .layer_data;
        let dims = (layer.size.x(), layer.size.y());
        let channels = layer
            .channel_data
            .list
            .iter()
            .map(|c| {
                let values: Vec<_> = c.sample_data.values_as_f32().collect();
                assert_eq!(values.len(), dims.0 * dims.1);
                assert!(
                    values.iter().all(|v| v.is_finite()),
                    "{}: {}",
                    path.display(),
                    c.name
                );
                (c.name.to_string(), values)
            })
            .collect();
        Pixels { dims, channels }
    }

    fn parity(name: &str, a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        let mse = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| {
                // The FLOAT reference uses Cycles' 1e10 sky sentinel.
                let expected = if name == "depth" { y.min(65504.) } else { y };
                (f64::from(x) - f64::from(expected)).powi(2)
            })
            .sum::<f64>()
            / a.len() as f64;
        let psnr = -10. * mse.log10();
        eprintln!("{name}: {psnr} dB");
        assert!(psnr >= 60., "{name}: {psnr} dB");
    }

    #[test]
    #[ignore = "requires a built worker and a BSG1 scene; set BA_AOV_DEV77 for oracle comparison"]
    fn multipass_exr() {
        let root = tempfile::tempdir().unwrap();
        let worker = arg("BA_CYCLES_WORKER");
        for device in [c"CPU", c"OPTIX"] {
            let beauty = root.path().join("beauty.exr");
            let multi = root.path().join("multi.exr");
            render(&worker, device, &beauty, false);
            render(&worker, device, &multi, true);
            let a = read(&beauty);
            let b = read(&multi);
            assert_eq!(a.dims, b.dims);
            assert_eq!(b.channels.len(), 23);
            for name in ["R", "G", "B", "A"] {
                parity(
                    name,
                    &a.channels[name],
                    &b.channels[&format!("beauty.{name}")],
                );
            }
            assert_eq!(b.channels["alpha"], b.channels["beauty.A"]);
            for name in ["alpha", "holdout", "transmittance"] {
                assert!(b.channels[name].iter().all(|x| (0.0..=1.0).contains(x)));
            }
            for pass in ["diffuse_direct", "glossy_direct", "albedo", "emission"] {
                for channel in ["R", "G", "B"] {
                    assert!(b.channels.contains_key(&format!("{pass}.{channel}")));
                }
            }
            for axis in ["R", "G", "B"] {
                assert!(
                    b.channels[&format!("normal.{axis}")]
                        .iter()
                        .all(|v| v.abs() <= 1.0)
                );
            }
            assert!(b.channels["depth"].iter().all(|d| *d >= 0.));
            if let Some(dir) = env::var_os("BA_AOV_DEV77") {
                let refs = PathBuf::from(dir).join(device.to_str().unwrap());
                for pass in ["beauty", "alpha", "normal", "depth", "albedo", "emission"] {
                    let oracle = read(&refs.join(format!("{pass}.exr")));
                    assert_eq!(oracle.dims, b.dims);
                    if let Some(values) = b.channels.get(pass) {
                        parity(
                            pass,
                            values,
                            oracle
                                .channels
                                .get("R")
                                .or_else(|| oracle.channels.values().next())
                                .unwrap(),
                        );
                    } else {
                        for (rgb, axis) in [("R", "X"), ("G", "Y"), ("B", "Z")] {
                            let ch = if pass == "normal" { axis } else { rgb };
                            let key = format!("{pass}.{rgb}");
                            parity(
                                &key,
                                &b.channels[&key],
                                oracle
                                    .channels
                                    .get(ch)
                                    .unwrap_or_else(|| &oracle.channels[rgb]),
                            );
                        }
                    }
                }
            }
        }
    }
    #[test]
    #[ignore = "requires a worker, a descriptor and a visible triangle mesh ID"]
    fn visible_holdout() {
        let scene = arg("BA_AOV_SCENE");
        let id = env::var("BA_HOLDOUT_ENTITY").unwrap();
        let root = tempfile::tempdir().unwrap();
        for device in ["CPU", "OPTIX"] {
            let out = root.path().join("hole.exr");
            let status = std::process::Command::new(arg("BA_CYCLES_WORKER"))
                .arg("--scene")
                .arg(&scene)
                .arg("--arena")
                .arg(scene.with_extension("bin"))
                .arg("--out-exr")
                .arg(&out)
                .args([
                    "--device",
                    device,
                    "--aovs",
                    "beauty,alpha,holdout",
                    "--holdout-object",
                    &id,
                ])
                .status()
                .unwrap();
            assert!(status.success());
            let foreground = root.path().join("foreground.exr");
            let status = std::process::Command::new(arg("BA_CYCLES_WORKER"))
                .arg("--scene")
                .arg(&scene)
                .arg("--arena")
                .arg(scene.with_extension("bin"))
                .arg("--out-exr")
                .arg(&foreground)
                .args([
                    "--device",
                    device,
                    "--transparent-film",
                    "--aovs",
                    "beauty,alpha,transmittance,holdout",
                ])
                .status()
                .unwrap();
            assert!(status.success());
            let film = read(&foreground);
            let coverage = &film.channels["alpha"];
            assert!(coverage.iter().any(|&x| x > 0.99) && coverage.iter().any(|&x| x < 0.01));
            assert!(film.channels["holdout"].iter().all(|&v| v == 0.));
            assert!(
                coverage
                    .iter()
                    .zip(&film.channels["transmittance"])
                    .all(|(a, t)| (1. - a - t).abs() < 1e-6)
            );
            let pixels = read(&out);
            let holdout = &pixels.channels["holdout"];
            if let Some(dir) = env::var_os("BA_HOLDOUT_DEV77") {
                let oracle = read(&PathBuf::from(dir).join(device).join("alpha.exr"));
                assert_eq!(oracle.dims, pixels.dims);
                let alpha = oracle
                    .channels
                    .get("R")
                    .or_else(|| oracle.channels.values().next())
                    .unwrap();
                let mask: Vec<_> = alpha.iter().map(|v| 1. - v).collect();
                parity("holdout", holdout, &mask);
            }
            assert!(holdout.iter().any(|&x| x > 0.99));
            assert!(holdout.iter().any(|&x| x < 0.01));
            assert!(
                holdout
                    .iter()
                    .zip(&pixels.channels["alpha"])
                    .all(|(h, a)| (h + a - 1.0).abs() < 1e-6)
            );
        }
    }

    #[test]
    #[ignore = "requires baseline and candidate worker packages and an idle host"]
    fn beauty_only_overhead() {
        let before = arg("BA_CYCLES_BASE");
        let after = arg("BA_CYCLES_WORKER");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("frame.exr");
        for device in [c"CPU", c"OPTIX"] {
            let sample = |w: &Path| render(w, device, &out, false);
            for w in [&before, &after, &after, &before] {
                sample(w);
            }
            let mut deltas = Vec::new();
            for i in 0..40 {
                let (base, head) = if i % 2 == 0 {
                    (sample(&before), sample(&after))
                } else {
                    let head = sample(&after);
                    (sample(&before), head)
                };
                deltas.push(100. * (head / base - 1.));
            }
            deltas.sort_by(f64::total_cmp);
            let median = (deltas[19] + deltas[20]) / 2.;
            eprintln!("{device:?}: paired median {median:.3}%");
            assert!(median <= 1.0);
        }
    }
}
