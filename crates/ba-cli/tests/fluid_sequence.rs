//! The public, standalone CLI writes playable tracks rather than a single surface.
//! cargo test --release -p ba-cli --test fluid_sequence -- --ignored --nocapture

use ba_fluid_gpu::precipitation::{RAIN_MANIFEST, RainSequence};
use ba_fluid_gpu::sequence::{Layer, MANIFEST, Sequence};
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::Command;

fn solve(dir: &Path, scene: &str, args: &[&str]) -> Value {
    let out = Command::new(ba_bin())
        .args([
            "fluid",
            "solve",
            "--scene",
            scene,
            "--res",
            "48",
            "--allow-coarse",
            "--particles",
            "40000",
            "--out-dir",
        ])
        .arg(dir)
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{scene}: {} {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn help_and_layer_errors_are_available_before_gpu_startup() {
    let ba = || Command::new(ba_bin());
    let help = ba().args(["fluid", "--help"]).output().unwrap();
    let text = String::from_utf8(help.stdout).unwrap();
    for word in [
        "--layers",
        "--receivers",
        "sticky:true",
        "thin_film",
        "shallow_water",
        "import_sequence",
        "load_sequence_frame",
    ] {
        assert!(text.contains(word), "{word}");
    }
    let coarse = ba()
        .args(["fluid", "solve", "--scene", "lake_splash", "--res", "48"])
        .output()
        .unwrap();
    assert!(!coarse.status.success());
    let error = String::from_utf8_lossy(&coarse.stderr);
    assert!(
        error.contains("COARSE_LIQUID_VOXEL") && error.contains("increase resolution"),
        "{error}"
    );
    for layers in ["liquid,waves", "shallow_water", "liquid,liquid", "vdb"] {
        let out = ba()
            .args([
                "fluid",
                "solve",
                "--scene",
                "wall_splat_rivulets",
                "--layers",
                layers,
            ])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{layers}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("layer"),
            "{out:?}"
        );
    }
}

#[test]
fn rain_presets_and_argument_errors_need_no_gpu() {
    let ba = || Command::new(ba_bin());
    let out = ba().args(["fluid", "presets"]).output().unwrap();
    assert!(out.status.success(), "{out:?}");
    let presets: Value = serde_json::from_slice(&out.stdout).unwrap();
    let downpour = presets["rain_presets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["preset"] == "heavy_downpour")
        .unwrap();
    assert_eq!(downpour["config"]["drops"], 100_000);

    let cases: &[(&[&str], &str)] = &[
        (&["--scene=rain"], "--out-dir"),
        (&["--rain", "{}"], "--scene rain"),
        (&["--scene=rain", "--rain=null"], "JSON object"),
        (&["--scene=rain", "--rain", r#"{"typo":true}"#], "typo"),
        (&["--scene=rain", "--frame-start=0"], "--frame-start"),
        (
            &["--scene=rain", "--frame-start=4294967295", "--frames=2"],
            "frame range",
        ),
        (&["--scene=rain", "--particles=250001"], "drops"),
        (&["--stride", "1", "--scene", "rain"], "--stride"),
        (
            &["--scene=rain", "--particles=42", r#"--rain={"drops":22}"#],
            "--particles",
        ),
        (
            &[
                "--scene=rain",
                "--preset=steady_rain",
                r#"--rain={"preset":"neon_noir"}"#,
            ],
            "--preset",
        ),
    ];
    for &(args, expected) in cases {
        let out = ba().args(["fluid", "solve"]).args(args).output().unwrap();
        let error = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && error.contains(expected),
            "{args:?}: {error}"
        );
    }
}

#[test]
#[ignore = "real GPU precipitation field"]
fn rain_cache_uses_absolute_frames_and_resolved_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let out = Command::new(ba_bin())
        .args([
            "fluid",
            "solve",
            "--preset",
            "heavy_downpour",
            "--particles=1024",
            "--frames",
            "2",
            "--frame-start=7",
            "--rain",
            r#"{"wind":[1,3]}"#,
            "--scene",
            "rain",
            "--out-dir",
        ])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let receipt: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        receipt["export"]["manifest"],
        serde_json::json!(dir.path().join(RAIN_MANIFEST))
    );
    assert_eq!(receipt["export"]["layers"]["rain"]["frames"], 2);
    let seq = RainSequence::open(dir.path()).unwrap();
    assert_eq!((seq.first, seq.last), (7, 8));
    assert_eq!(seq.config.drops, 1024);
    assert_eq!(seq.config.wind, [1., 3.]);
    assert_eq!(
        seq.config.preset,
        ba_fluid_gpu::precipitation::RainPreset::HeavyDownpour
    );
    assert_eq!(seq.load(dir.path(), 8).unwrap().frame, 8);
}

#[test]
#[ignore = "real GPU fluid solver"]
fn wall_lake_swamp_and_smoke_export_their_own_frames() {
    let root = ba_test_support::test_root().join(format!("ba-cli-fluid-{}", std::process::id()));
    for (scene, grid, sidecar) in [
        ("wall_splat_rivulets", Layer::ThinFilm, "ply"),
        ("lake_splash", Layer::ShallowWater, "obj"),
        ("swamp_plunge", Layer::ShallowWater, "bfluid"),
    ] {
        let dir = root.join(scene);
        let receipt = solve(&dir, scene, &["--frames", "12", "--format", sidecar]);
        let seq = Sequence::open(&dir).unwrap();
        seq.verify(&dir, None).unwrap();
        if sidecar == "ply" {
            let ply = fs::read(dir.join("thin_film_0004.ply")).unwrap();
            let header = String::from_utf8_lossy(&ply[..512]);
            for name in ["thickness", "wet_mask"] {
                assert!(header.contains(&format!("property float {name}\n")));
            }
        }
        // The ooze preset disables secondaries. Enabled spray is a
        // separate indexed binary track, even during empty intervals.
        let layers = if scene == "wall_splat_rivulets" {
            assert_eq!(receipt["export"]["layers"]["wetting"]["receivers"], 6);
            vec![Layer::Liquid, Layer::Spray, Layer::Wetting, grid]
        } else if scene == "swamp_plunge" {
            vec![Layer::Liquid, grid]
        } else {
            vec![Layer::Liquid, Layer::Spray, grid]
        };
        assert_eq!(seq.layers.keys().copied().collect::<Vec<_>>(), layers);
        let mut binary_bytes = fs::metadata(dir.join(MANIFEST)).unwrap().len() as usize;
        let mut json_bytes = 0;
        for layer in layers {
            assert_eq!(receipt["export"]["layers"][layer.name()]["frames"], 12);
            let mut previous = None;
            let mut changed = 0;
            for sample in &seq.layers[&layer] {
                let f = sample.frame;
                binary_bytes += sample.bytes;
                if sidecar != "bfluid" {
                    assert!(dir.join(layer.file(f)).with_extension(sidecar).is_file());
                }
                let surface = seq.load(&dir, layer, f).unwrap();
                let mesh = &surface.mesh;
                if layer == Layer::Spray {
                    assert_eq!(mesh.vertex_count(), sample.vertices);
                    assert!(
                        surface
                            .scalars
                            .iter()
                            .all(|(_, a)| a.len() == sample.vertices)
                    );
                    continue;
                }
                if mesh.is_empty() {
                    continue;
                }
                assert!(
                    mesh.normals
                        .iter()
                        .all(|n| (n.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 0.001)
                );
                if previous.is_some_and(|p| p != mesh.positions) {
                    changed += 1;
                }
                if matches!(layer, Layer::ThinFilm | Layer::Wetting) {
                    assert_eq!(mesh.open_boundary_stats(), (0, 0));
                    assert!(surface.scalars[0].1.iter().any(|h| *h > 0.0));
                    assert!(surface.scalars[1].1.iter().any(|wet| *wet > 0.0));
                } else if layer == Layer::ShallowWater {
                    assert!(mesh.positions.iter().any(|p| p[2].abs() > 1e-4));
                    assert!(surface.scalars[1].1.iter().any(|foam| *foam > 0.0));
                }
                // Paired size control, never written to disk. The binary total
                // also pays for the manifest and liquid whitewater records.
                json_bytes += serde_json::to_vec(&(
                    mesh.positions.as_flattened(),
                    mesh.normals.as_flattened(),
                    mesh.velocities.as_flattened(),
                    &mesh.indices,
                    &surface.scalars,
                ))
                .unwrap()
                .len();
                previous = Some(surface.mesh.positions);
            }
            if layer != Layer::Spray {
                assert!(changed >= 2, "{scene} {layer:?}: only {changed} changes");
            }
        }
        eprintln!(
            "{scene} {}: {binary_bytes} native vs {json_bytes} compact JSON bytes ({:.2}x)",
            receipt["adapter"],
            json_bytes as f64 / binary_bytes as f64
        );
    }
    let dir = root.join("smoke_plume");
    let out = solve(&dir, "smoke_plume", &["--layers", "vdb", "--frames", "2"]);
    assert_eq!(out["export"]["layers"]["vdb"]["frames"], 2);
    for f in 1..=2 {
        let bytes = fs::read(dir.join(Layer::Vdb.file(f))).unwrap();
        assert_eq!(&bytes[..8], &0x56444220u64.to_le_bytes());
    }
    fs::remove_dir_all(root).unwrap();
}
#[test]
#[ignore = "live GPU + native CLI recipe and manifest"]
fn named_recipe_overrides_are_frozen_for_import() {
    let dir = tempfile::tempdir().unwrap();
    let report = solve(
        dir.path(),
        "blood_spray",
        &[
            "--frames",
            "1",
            "--preset",
            "blood",
            "--recipe",
            r#"{"viscosity":0.012,"surface_tension":0.045,"whitewater":false,"optics":{"roughness":0.031},"meshing":{"surface_scale":1}}"#,
        ],
    );
    assert_eq!(report["preset"], "blood");
    assert_eq!(report["surface_scale"], 1);
    let seq = Sequence::open(dir.path()).unwrap();
    let mut expected =
        ba_fluid_gpu::LiquidRecipe::from_preset(ba_fluid_gpu::LiquidPreset::ArterialBlood);
    expected.optics.roughness = 0.031;
    assert_eq!(seq.optics, Some(expected.optics));
    assert!(!seq.layers.contains_key(&Layer::Spray));
}

#[allow(dead_code)]
fn ba_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}
