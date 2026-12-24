//! Exercise the public ABI in its standalone graph, including from Tear.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-pbt"))]
#[test]
fn standalone_motion_interop() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "-p",
                "ba-ffi",
                "--test",
                "pbt_ffi_motion_interop"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-pbt")]
mod standalone {
    use ba_ffi::*;
    use ba_scene_graph::{Validated, shader::Value};
    use sha2::{Digest, Sha256};
    use std::{
        collections::BTreeMap,
        env,
        ffi::{CStr, CString},
        fs,
        path::Path,
        process::Command,
    };
    fn path(p: &Path) -> CString {
        CString::new(p.to_str().unwrap()).unwrap()
    }
    fn error() -> String {
        unsafe { CStr::from_ptr(ba_last_error()) }
            .to_str()
            .unwrap()
            .into()
    }
    fn ok(rc: BaStatus) {
        assert_eq!(rc, BaStatus::Ok, "{}", error());
    }

    // Generate real SDNA with NativeEngine + ba-ffi, then cross the C ABI.
    fn author_glow(root: &Path, png: &Path, t: f32, packed: bool) {
        let mut engine = ba_core::dom::NativeEngine::new().unwrap();
        let ((), _) = ba_ffi::with_engine_scene(&mut engine, |s| unsafe {
            let mut mat_id = 0u32;
            let mut obj_id = 0u32;
            let mut tex_id = 0u32;
            let mat = BaMaterial {
                rgb: [0.8, 0.8, 0.8],
                metallic: 0.0,
                roughness: 0.5,
                emission: [1.0, t, 0.0],
                strength: 2.0 + t,
                transmission: t,
                bump: 0.0,
                noise_scale: 0.0,
            };
            let glow = CString::new("Glow").unwrap();
            let hero = CString::new("Hero").unwrap();
            let img_ty = CString::new("image_texture").unwrap();
            let color = CString::new("Color").unwrap();
            let base_color = CString::new("Base Color").unwrap();
            ok(ba_scene_material(s, glow.as_ptr(), &mat, &mut mat_id));
            ok(ba_shader_node_add(s, mat_id, img_ty.as_ptr(), &mut tex_id));
            ok(ba_shader_set_image(s, mat_id, tex_id, path(png).as_ptr()));
            ok(ba_shader_link(s, mat_id, tex_id, color.as_ptr(), 1, base_color.as_ptr()));
            ok(ba_scene_primitive(s, hero.as_ptr(), 0, 2.0, 2.0, 2.0, 0, &mut obj_id));
            ok(ba_scene_assign(s, obj_id, mat_id));
        });
        if packed {
            engine.pack_all_external().unwrap();
        }
        engine
            .file_save_exact(root.join("test.blend").to_str().unwrap())
            .unwrap();
    }

    fn author_hero(root: &Path) {
        let mut engine = ba_core::dom::NativeEngine::new().unwrap();
        let ((), _) = ba_ffi::with_engine_scene(&mut engine, |s| unsafe {
            let mut mat_id = 0u32;
            let mut obj_id = 0u32;
            let mat = BaMaterial {
                rgb: [0.0, 0.0, 0.0],
                metallic: 0.0,
                roughness: 0.5,
                emission: [1.0, 0.5, 0.25],
                strength: 4.0,
                transmission: 0.0,
                bump: 0.0,
                noise_scale: 0.0,
            };
            let lamp = CString::new("Lamp").unwrap();
            let hero = CString::new("Hero").unwrap();
            ok(ba_scene_material(s, lamp.as_ptr(), &mat, &mut mat_id));
            ok(ba_scene_primitive(s, hero.as_ptr(), 2, 0.7, 0.7, 0.7, 32, &mut obj_id));
            ok(ba_scene_assign(s, obj_id, mat_id));
            let trs = [0.0f32, 0.62, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
            ok(ba_scene_set_transform(s, obj_id, trs.as_ptr()));
            let cam_name = CString::new("Camera").unwrap();
            let cam = BaCamera {
                eye: [0.0, 0.0, 5.0],
                target: [0.0, 0.0, 0.0],
                lens_mm: 50.0,
                focus_m: 0.0,
                fstop: 0.0,
                shutter: 0.0,
                shutter_open: 0.0,
                shutter_close: 0.0,
                continuous: 0,
            };
            let mut cam_id = 0u32;
            ok(ba_camera_add(s, cam_name.as_ptr(), &cam, &mut cam_id));
            ok(ba_camera_set_active(s, cam_id));
        });
        engine
            .file_save_exact(root.join("test.blend").to_str().unwrap())
            .unwrap();
    }
    fn export(root: &Path) {
        let mut h = 0;
        unsafe {
            ok(ba_scene_open_blend(
                path(&root.join("test.blend")).as_ptr(),
                &mut h,
            ));
            ok(ba_scene_export_bsg1(
                h,
                path(&root.join("test.bsg")).as_ptr(),
                path(&root.join("test.bin")).as_ptr(),
                64,
                64,
                8,
            ));
        }
        ok(unsafe { ba_scene_free(h) });
    }
    #[test]
    fn p_fi_1_materials_and_errors() {
        let mut seed = 0x1827ad32u32;
        for i in 0..16 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let t = (seed & 255) as f32 / 256.;
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path();
            let png = root.join("tex.png");
            image::RgbImage::from_pixel(2, 2, image::Rgb([seed as u8, 67, 188]))
                .save(&png)
                .unwrap();
            let packed = i % 2 == 0;
            author_glow(root, &png, t, packed);
            let bytes = fs::read(&png).unwrap();
            if packed {
                fs::remove_file(&png).unwrap();
            }
            export(root);
            let d = fs::read(root.join("test.bsg")).unwrap();
            let a = fs::read(root.join("test.bin")).unwrap();
            let mut offset = 0;
            let slabs: Vec<_> = d[128..]
                .as_chunks::<64>()
                .0
                .iter()
                .map(|row| {
                    let len = u64::from_le_bytes(row[48..56].try_into().unwrap()) as usize;
                    let slab = &a[offset..offset + len];
                    offset += len.max(1).next_multiple_of(64);
                    slab
                })
                .collect();
            let scene = Validated::new(&d, slabs).unwrap();
            let id = scene.bytes(scene.root_record().materials).unwrap()[..16]
                .try_into()
                .unwrap();
            let graph = scene.material(id).unwrap();
            let p = &graph.nodes[&1].params;
            assert_eq!(p["emission_color"], Value::F3([1., t, 0.]));
            assert_eq!(p["emission_strength"], Value::F32(2. + t));
            assert_eq!(p["transmission"], Value::F32(t));
            let link = graph
                .links
                .iter()
                .find(|l| l.inlet == "base_color" && l.dst == 1)
                .unwrap();
            let tex = &graph.nodes[&link.src];
            assert_eq!((tex.ty, link.out), ("image_texture", "color"));
            let Value::Asset(h) = tex.params["filename"] else {
                panic!()
            };
            assert_eq!(scene.bytes(h).unwrap(), bytes);
            let file = root.join("test.blend");
            let data = fs::read(&file).unwrap();
            let mut blend = ba_blend::Blend::parse(&data).unwrap();
            let n = blend
                .materials()
                .next()
                .unwrap()
                .node_tree
                .unwrap()
                .node_by_idname("ShaderNodeTexImage")
                .unwrap()
                .old;
            let at = blend.get(n).unwrap().field("idname").unwrap().offset();
            let bad = format!("ShaderNodeBad{seed:08x}");
            blend.data_mut(n).unwrap()[at..=at + bad.len()]
                .copy_from_slice(CString::new(bad.clone()).unwrap().as_bytes_with_nul());
            fs::write(&file, blend.as_bytes()).unwrap();
            assert_eq!(
                unsafe { ba_scene_open_blend(path(&file).as_ptr(), &mut 0) },
                BaStatus::Engine
            );
            assert!(
                error().contains("Glow") && error().contains(&bad),
                "{}",
                error()
            );
        }
    }

    fn hero(root: &Path) {
        author_hero(root);
        export(root);
    }
    type Planes = BTreeMap<String, Vec<f32>>;
    fn read(exr: &Path) -> Planes {
        let layer = exr::prelude::read_first_flat_layer_from_file(exr)
            .unwrap()
            .layer_data;
        layer
            .channel_data
            .list
            .iter()
            .map(|c| {
                let pixels: Vec<_> = c.sample_data.values_as_f32().collect();
                assert_eq!(pixels.len(), 4096);
                assert!(pixels.iter().all(|p| p.is_finite()));
                (c.name.to_string(), pixels)
            })
            .collect()
    }
    fn render(root: &Path, film: u32, hold: u64) -> BaStatus {
        unsafe {
            ba_render_bsg1_with_options(
                path(Path::new(&env::var_os("BA_CYCLES_WORKER").unwrap())).as_ptr(),
                path(&root.join("test.bsg")).as_ptr(),
                path(&root.join("test.bin")).as_ptr(),
                path(&root.join("image.exr")).as_ptr(),
                c"CPU".as_ptr(),
                c"beauty,alpha,holdout,depth,normal,emission".as_ptr(),
                &BaRenderOptions {
                    transparent_film: film,
                    holdout_object_id: hold,
                },
            )
        }
    }
    #[test]
    #[ignore = "requires BA_CYCLES_WORKER"]
    fn p_fi_2_film_model() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        hero(root);
        for (film, hold) in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0)] {
            let rc = render(root, film, hold);
            if u64::from(film) + hold > 1 {
                assert_eq!(rc, BaStatus::InvalidArgument);
                continue;
            }
            ok(rc);
            let planes = read(&root.join("image.exr"));
            let (a, h) = (&planes["alpha"], &planes["holdout"]);
            assert_eq!(a, &planes["beauty.A"]);
            assert!(a.iter().chain(h).all(|p| (0.0..=1.0).contains(p)));
            assert!(a.contains(&1.) && h.contains(&0.));
            assert_eq!(a.contains(&0.), film == 1 || hold == 1);
            if hold == 1 {
                assert!(h.contains(&1.));
                assert!(a.iter().zip(h).all(|(a, h)| *h == 1. - a));
            } else {
                assert!(h.iter().all(|v| *v == 0.));
            }
        }
    }
    #[test]
    #[ignore = "requires BA_CYCLES_WORKER"]
    fn p_fi_3_linear_exr() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        hero(root);
        ok(render(root, 1, 0));
        let p = read(&root.join("image.exr"));
        let a = &p["beauty.A"];
        assert!(a[..2048].iter().sum::<f32>() > a[2048..].iter().sum());
        assert!(a.iter().any(|&v| v > 0. && v < 1.));
        assert!(p["beauty.R"].iter().any(|&v| v > 1.));
        for (i, &coverage) in a.iter().enumerate() {
            assert!((p["emission.R"][i] - 4. * coverage).abs() < 0.001);
            if coverage == 0. {
                assert_eq!(p["beauty.R"][i], 0.);
            }
        }
        assert!(p["depth"].contains(&65504.) && p["depth"].iter().any(|&d| d > 0. && d < 10.));
        assert!(
            p["depth"]
                .iter()
                .all(|&d| exr::prelude::f16::from_f32(d).is_finite())
        );
        assert_ne!(p["normal.R"], p["normal.G"]);
        assert_ne!(p["normal.G"], p["normal.B"]);
        assert!(p["normal.R"].iter().any(|&x| x < 0.));
        assert!(p["normal.R"].iter().any(|&x| x > 0.));
    }

    fn run(cmd: &mut Command) -> String {
        let result = cmd.output().unwrap();
        assert!(
            result.status.success(),
            "{cmd:?}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        String::from_utf8(result.stdout).unwrap()
    }

    #[test]
    #[ignore = "requires BA_BIN and BA_CYCLES_WORKER; BA_FFI_LIB on macOS"]
    fn p_fi_4_discovery_and_cold_info() {
        let worker = env::var_os("BA_CYCLES_WORKER").unwrap();
        let cli = env::var_os("BA_BIN").unwrap();
        let help = run(Command::new(&worker).arg("--help"));
        assert_eq!(help, run(Command::new(&worker).arg("-h")));
        for flag in [
            "--aovs",
            "--transparent-film",
            "--holdout-object",
            "--depth-bg",
            "--denoise",
            "--oidn",
        ] {
            assert!(help.contains(flag));
        }
        let features = run(Command::new(&worker).arg("--features"));
        assert!(run(Command::new(&worker).args(["--version", "--features"])).ends_with(&features));
        assert_eq!(
            features.trim(),
            "features=aovs,bake,serve,motion,hair,volume,external_lease"
        );
        assert!(
            run(Command::new(&cli).arg("--help"))
                .lines()
                .take(5)
                .any(|l| l.contains("--native-strict"))
        );
        for (exe, flags, available) in [
            (&worker, &[][..], true),
            (&worker, &["--native"], true),
            (&worker, &["--native-strict"], true),
            (&worker, &["--native", "--no-start"], true),
            (&cli, &[], false),
        ] {
            let tmp = tempfile::tempdir().unwrap();
            let stdout = run(Command::new(&cli)
                .env("BA_CYCLES_WORKER", exe)
                .env("BAKU_RUNTIME_DIR", tmp.path())
                .args(flags)
                .args(["--session", "cold", "session.info"]));
            let info: serde_json::Value = serde_json::from_str(&stdout).unwrap();
            assert_eq!(info["libbaku_loaded"], false);
            assert_eq!(info["build"]["lib"], "");
            let status = &info["cycles_worker"];
            assert_eq!(status["available"], available);
            if !available {
                assert!(
                    status["error"]
                        .as_str()
                        .unwrap()
                        .contains("--version --features")
                );
            }
            assert!(!tmp.path().join("native/session-cold/active").exists());
        }
        // Explicit daemon-only options must still route, but never in strict
        // mode. Use a marker executable so this gate needs no legacy runtime.
        #[cfg(unix)]
        for option in ["--digest", "--producer"] {
            use std::os::unix::fs::PermissionsExt;
            let tmp = tempfile::tempdir().unwrap();
            let stub = tmp.path().join("stub");
            let marker = tmp.path().join("stub.called");
            fs::write(&stub, "#!/bin/sh\n: > \"$0.called\"\nexit 1\n").unwrap();
            fs::set_permissions(&stub, fs::Permissions::from_mode(0o700)).unwrap();
            for strict in [true, false] {
                let mut cmd = Command::new(&cli);
                if strict {
                    cmd.arg("--native-strict");
                }
                let out = cmd
                    .env("BAKU_DAEMON_BIN", &stub)
                    .env("BAKU_RUNTIME_DIR", tmp.path())
                    .args(["--session", "cold", "session.info", option, "true"])
                    .output()
                    .unwrap();
                assert!(!out.status.success());
                assert_eq!(marker.exists(), !strict);
                assert!(!tmp.path().join("native/session-cold/active").exists());
            }
        }
        #[cfg(target_os = "macos")]
        assert!(
            run(Command::new("otool")
                .arg("-D")
                .arg(env::var_os("BA_FFI_LIB").unwrap()))
            .lines()
            .any(|l| l == "@rpath/libba_ffi.dylib")
        );
        let tmp = tempfile::tempdir().unwrap();
        hero(tmp.path());
        run(Command::new(&worker).current_dir(tmp.path()).args([
            "--scene",
            "test.bsg",
            "--arena",
            "test.bin",
            "--aovs",
            "beauty,depth",
            "--out-exr",
            "alt.exr",
            "--depth-bg",
            "42",
            "--denoise",
        ]));
        let alt = read(&tmp.path().join("alt.exr"));
        assert!(alt["depth"].contains(&42.) && !alt["depth"].contains(&65504.));
    }

    #[test]
    #[ignore = "requires BA_BIN and a compute adapter"]
    fn p_fi_5_repeat_solve() {
        let tmp = tempfile::tempdir().unwrap();
        let solve = |name: &str| {
            let dir = tmp.path().join(name);
            run(Command::new(env::var_os("BA_BIN").unwrap())
                .args([
                    "--native-strict",
                    "fluid",
                    "solve",
                    "--scene",
                    "blood_spray",
                    "--frames",
                    "4",
                    "--particles",
                    "60000",
                    "--format",
                    "obj",
                    "--out-dir",
                ])
                .arg(&dir));
            (1..=4)
                .map(|i| {
                    let bytes = fs::read(dir.join(format!("frame_{i:04}.obj"))).unwrap();
                    assert!(bytes.windows(3).any(|v| v == b"\nf "));
                    Sha256::digest(bytes)
                })
                .collect::<Vec<_>>()
        };
        let a = solve("a");
        assert!(a.windows(2).all(|f| f[0] != f[1]));
        assert_eq!(a, solve("b"));
    }
}
