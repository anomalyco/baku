//! image.diff {actual, reference} and image.stats {grid}: the float probes through dispatch,
//! and their files through a script's root.
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::shared_engine;
use image::{Rgb, RgbImage};
use serde_json::{Value, json};

#[test]
fn probes_measure_and_stay_inside_the_root() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("test-probes");
        let mut config = BaConfig::default();
        let registry = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut call = |cmd: &str, params: Value| {
            registry.dispatch(cmd, &params, engine, &mut state, &mut config, &specs)
        };
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path().canonicalize().unwrap();
        let root = dir.join("root");
        std::fs::create_dir(&root).unwrap();
        let target = RgbImage::from_fn(64, 32, |x, y| Rgb([(x * 3) as u8, (y * 6) as u8, 90]));
        let mut render = target.clone();
        for y in 8..16 {
            for x in 40..48 {
                render.put_pixel(x, y, Rgb([255, 255, 255]));
            }
        }
        target.save(root.join("target.png")).unwrap();
        render.save(root.join("render.png")).unwrap();
        target.save(dir.join("outside.png")).unwrap();

        let diff = call(
            "image.diff",
            json!({"actual": root.join("render.png"), "reference": root.join("target.png"),
                   "grid": [8, 4], "worst_tiles": 1, "threshold": 0.05,
                   "crop_out": root.join("out/worst.png"), "heatmap_out": root.join("out/heat.png")}),
        )
        .unwrap();
        assert_eq!(diff["space"], "display");
        assert_eq!(diff["tiles"][0]["x"], 40);
        assert_eq!(diff["tiles"][0]["y"], 8);
        assert!(diff["bias_luma"].as_f64().unwrap() > 0., "{diff}");
        assert!(diff["hint"].as_str().unwrap().contains("brighter"));
        assert_eq!(diff["crop_out"], json!(root.join("out/worst.png")));
        let heat = image::open(root.join("out/heat.png")).unwrap();
        assert_eq!((heat.width(), heat.height()), (64, 32));
        // The sRGB8 pair mode is untouched by the new one.
        let legacy = call(
            "image.diff",
            json!({"a": root.join("render.png"), "b": root.join("target.png")}),
        )
        .unwrap();
        assert_eq!(legacy["space"], "srgb8");
        assert_eq!(legacy["changed_pixels"], 64);

        let stats = call(
            "image.stats",
            json!({"path": root.join("render.png"), "grid": [2, 2], "profile_y": 12}),
        )
        .unwrap();
        assert_eq!(stats["regions"].as_array().unwrap().len(), 4);
        assert_eq!(stats["profile_y"]["at"], 12);
        assert!(
            stats["regions"][1]["highpass_rms"].as_f64().unwrap()
                > stats["regions"][2]["highpass_rms"].as_f64().unwrap()
        );
        let masked = call(
            "image.stats",
            json!({"path": root.join("render.png"), "mask": "r>250,g>250", "highpass_radius": 2}),
        )
        .unwrap();
        assert_eq!(masked["whole"]["pixels"], 64);
        assert_eq!(masked["whole"]["mean"], json!([1.0, 1.0, 1.0]));

        for (cmd, params, needle) in [
            (
                "image.diff",
                json!({"actual": root.join("render.png")}),
                "schema variant",
            ),
            (
                "image.diff",
                json!({"actual": root.join("render.png"), "reference": root.join("target.png"), "id_value": 2}),
                "mask",
            ),
            (
                "image.diff",
                json!({"actual": root.join("render.png"), "reference": root.join("target.png"), "grid": [0, 4]}),
                "grid",
            ),
            (
                "image.stats",
                json!({"path": root.join("render.png"), "grid": [2, 2], "box": "0,0,1,1"}),
                "box",
            ),
            (
                "image.stats",
                json!({"path": root.join("render.png"), "patches": [{"name": "p", "x": 60, "y": 0, "w": 8, "h": 8}]}),
                "outside",
            ),
        ] {
            let error = call(cmd, params).unwrap_err();
            assert!(error.message.contains(needle), "{needle}: {error:?}");
        }

        // Inside a script the root confines every probe file, links included.
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join("escape.png"), root.join("link.png")).unwrap();
        let run =
            |call: &mut dyn FnMut(&str, Value) -> Result<Value, ba_protocol::CommandError>,
             code: &str| { call("script.run", json!({"root": root, "code": code})) };
        let ok = run(
            &mut call,
            "const d = await ba.image.diff({actual:'render.png', reference:'target.png', crop_out:'in.png'}); return [d.mae > 0, d.crop_out];",
        )
        .unwrap();
        assert_eq!(ok["result"], json!([true, root.join("in.png")]));
        for code in [
            "await ba.image.diff({actual:'render.png', reference:'../outside.png'});",
            "await ba.image.diff({actual:'render.png', reference:'target.png', heatmap_out:'../heat.png'});",
            "await ba.image.diff({actual:'render.png', reference:'target.png', mask:'../outside.png'});",
            "await ba.image.stats({path:'../outside.png', grid:[2,2]});",
            #[cfg(unix)]
            "await ba.image.diff({actual:'render.png', reference:'target.png', crop_out:'link.png'});",
        ] {
            let error = run(&mut call, code).unwrap_err();
            assert!(
                error.message.contains("refused") || error.message.contains("outside"),
                "{code}: {error:?}"
            );
        }
        assert!(!dir.join("heat.png").exists() && !dir.join("escape.png").exists());
    });
}
