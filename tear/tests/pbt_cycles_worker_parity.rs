//! Cycles RNA/enum parity, BACYC001 film settings, DriverVar enum storage,
//! persistent worker reuse, dither/camera parity and optional Blender 5.3 oracle.

use ba_commands::{HandlerRegistry, SessionState};
use ba_core::{
    cycles_live::LiveConfig,
    dom::{Kind, NativeEngine, ResetSpec},
    scene as core_scene,
};
use ba_core::engine_abi::{BaConfig, GpuMode};
use ba_commands::spec_abi::SpecRegistry;
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

struct Session {
    engine: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    config: BaConfig,
}

impl Session {
    fn new(engine: NativeEngine) -> Self {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            engine,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(format!("pbt-cycles-worker-parity-{id}")),
            config: BaConfig {
                gpu: GpuMode::Off,
                cycles_device: "CPU".into(),
                ..Default::default()
            },
        }
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.handlers
            .dispatch(
                cmd,
                &params,
                &mut self.engine,
                &mut self.state,
                &mut self.config,
                &self.specs,
            )
            .unwrap_or_else(|e| panic!("{cmd}: {e:?}"))
    }

    fn js(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].take()
    }
}

fn factory_engine(width: i32, height: i32, samples: i32) -> NativeEngine {
    let bytes = ResetSpec {
        width,
        height,
        samples,
        factory: true,
        ..Default::default()
    }
    .encode()
    .expect("encode factory reset");
    NativeEngine::from_bytes(&bytes).expect("factory NativeEngine")
}

fn assert_json_close(actual: &Value, expected: &Value, label: &str) {
    match (actual.as_f64(), expected.as_f64()) {
        (Some(a), Some(b)) => assert!((a - b).abs() < 1e-6, "{label}: {actual} != {expected}"),
        _ => assert_eq!(actual, expected, "{label}"),
    }
}

fn assert_script_array(actual: &Value, expected: &[Value], keys: &[&str]) {
    let values = actual
        .as_array()
        .unwrap_or_else(|| panic!("not an array: {actual}"));
    assert_eq!(values.len(), expected.len(), "script array length");
    for (i, key) in keys.iter().enumerate() {
        assert_json_close(&values[i], &expected[i], &format!("script cycles.{key}"));
    }
}

fn string_resource(scene: &ba_data_abi::scene_graph::Scene, hash: ba_data_abi::scene_graph::H) -> String {
    let bytes = scene.resources.bytes(hash).expect("string resource");
    assert!(bytes.len() >= 8, "truncated string slab");
    let len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    assert_eq!(len, bytes.len() - 8, "string slab length");
    String::from_utf8(bytes[8..].to_vec()).expect("UTF-8 resource")
}

fn worker_features(bin: &Path) -> String {
    let shown = bin.display();
    let output = Command::new(bin)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .args(["--version", "--features"])
        .output()
        .unwrap_or_else(|e| panic!("run {shown} --version --features: {e}"));
    assert!(
        output.status.success(),
        "{shown} --version --features failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn has_feature(output: &str, feature: &str) -> bool {
    output
        .lines()
        .find_map(|line| line.strip_prefix("features="))
        .is_some_and(|line| line.split(',').map(str::trim).any(|item| item == feature))
}

fn live(bin: &Path, width: u32, height: u32, samples: u32, denoise: bool) -> LiveConfig {
    LiveConfig::new(bin.to_path_buf(), width, height, vec![samples])
        .with_device("CPU")
        .with_denoise(denoise)
}

fn render_cycles(session: &mut Session, config: LiveConfig) -> ba_core::dom::render::RenderOutput {
    session
        .engine
        .render_cycles_output(config, Duration::from_secs(300), |_| {})
        .expect("Cycles render")
}

#[test]
fn scene_cycles_rna_defaults_and_roundtrip_no_nulls() {
    let mut s = Session::new(factory_engine(32, 32, 1));
    let scene = s.engine.active_scene().expect("active scene");

    let bool_defaults: &[(&str, bool)] = &[
        ("use_light_tree", true),
        ("use_adaptive_sampling", true),
        ("use_denoising", true),
        ("denoising_use_gpu", false),
        ("caustics_reflective", true),
        ("caustics_refractive", true),
        ("film_transparent_glass", false),
        ("use_animated_seed", false),
        ("use_pixel_jitter", false),
    ];
    let int_defaults: &[(&str, i64)] = &[
        ("adaptive_min_samples", 0),
        ("max_bounces", 12),
        ("diffuse_bounces", 4),
        ("glossy_bounces", 4),
        ("transmission_bounces", 12),
        ("transparent_max_bounces", 8),
        ("volume_bounces", 0),
        ("min_light_bounces", 0),
        ("min_transparent_bounces", 0),
        ("volume_max_steps", 1024),
    ];
    let float_defaults: &[(&str, f64)] = &[
        ("adaptive_threshold", 0.01),
        ("blur_glossy", 1.0),
        ("sample_clamp_direct", 0.0),
        ("sample_clamp_indirect", 10.0),
        ("film_exposure", 1.0),
        ("filter_width", 1.5),
        ("scrambling_distance", 1.0),
        ("volume_step_rate", 1.0),
    ];
    let enum_defaults: &[(&str, &str)] = &[
        ("denoising_quality", "HIGH"),
        ("denoising_prefilter", "ACCURATE"),
        ("denoising_input_passes", "RGB_ALBEDO_NORMAL"),
        ("denoiser", "OPENIMAGEDENOISE"),
        ("pixel_filter_type", "BLACKMAN_HARRIS"),
        ("sampling_pattern", "AUTOMATIC"),
        ("fast_gi_method", "REPLACE"),
    ];

    let mut keys = Vec::new();
    let mut expected = Vec::new();
    for &(key, value) in bool_defaults {
        keys.push(key);
        expected.push(json!(value));
    }
    for &(key, value) in int_defaults {
        keys.push(key);
        expected.push(json!(value));
    }
    for &(key, value) in float_defaults {
        keys.push(key);
        expected.push(json!(value));
    }
    for &(key, value) in enum_defaults {
        keys.push(key);
        expected.push(json!(value));
    }
    for key in [
        "samples",
        "device",
        "seed",
        "use_fast_gi",
        "ao_bounces",
        "ao_bounces_render",
        "tile_size",
        "time_limit",
    ] {
        assert!(
            NativeEngine::is_scene_cycles_property(key),
            "core Cycles key {key} must be recognised"
        );
    }
    assert!(!NativeEngine::is_scene_cycles_property(
        "not_a_cycles_setting"
    ));

    for (key, value) in keys.iter().zip(expected.iter()) {
        assert!(
            NativeEngine::is_scene_cycles_property(key),
            "missing Cycles property {key}"
        );
        let actual = s
            .engine
            .get_json(scene, &format!("cycles.{key}"))
            .unwrap_or_else(|e| panic!("cycles.{key} default errored: {e}"));
        assert!(!actual.is_null(), "cycles.{key} returned null");
        assert_json_close(&actual, value, &format!("default cycles.{key}"));
    }
    let code = format!(
        "return [{}];",
        keys.iter()
            .map(|key| format!("bpy.context.scene.cycles.{key}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let defaults_script = s.js(&code);
    assert_script_array(&defaults_script, &expected, &keys);

    let bool_writes: &[(&str, bool)] = &[
        ("use_light_tree", false),
        ("use_adaptive_sampling", false),
        ("use_denoising", false),
        ("denoising_use_gpu", true),
        ("caustics_reflective", false),
        ("caustics_refractive", false),
        ("film_transparent_glass", true),
        ("use_animated_seed", true),
        ("use_pixel_jitter", true),
    ];
    let int_writes: &[(&str, i64)] = &[
        ("adaptive_min_samples", 3),
        ("max_bounces", 6),
        ("diffuse_bounces", 2),
        ("glossy_bounces", 3),
        ("transmission_bounces", 5),
        ("transparent_max_bounces", 6),
        ("volume_bounces", 1),
        ("min_light_bounces", 2),
        ("min_transparent_bounces", 3),
        ("volume_max_steps", 333),
    ];
    let float_writes: &[(&str, f64)] = &[
        ("adaptive_threshold", 0.05),
        ("blur_glossy", 0.25),
        ("sample_clamp_direct", 1.25),
        ("sample_clamp_indirect", 7.5),
        ("film_exposure", 2.25),
        ("filter_width", 2.25),
        ("scrambling_distance", 0.5),
        ("volume_step_rate", 2.5),
    ];

    let mut write_keys = Vec::new();
    let mut write_expected = Vec::new();
    for &(key, value) in bool_writes {
        s.engine
            .set_json(scene, &format!("cycles.{key}"), json!(value))
            .unwrap();
        write_keys.push(key);
        write_expected.push(json!(value));
    }
    for &(key, value) in int_writes {
        s.engine
            .set_json(scene, &format!("cycles.{key}"), json!(value))
            .unwrap();
        write_keys.push(key);
        write_expected.push(json!(value));
    }
    for &(key, value) in float_writes {
        s.engine
            .set_json(scene, &format!("cycles.{key}"), json!(value))
            .unwrap();
        write_keys.push(key);
        write_expected.push(json!(value));
    }

    let enum_variants: &[(&str, &[(&str, i64)])] = &[
        (
            "denoiser",
            &[
                ("NONE", 0),
                ("OPTIX", 2),
                ("OPENIMAGEDENOISE", 4),
                ("DLSS", 8),
            ],
        ),
        (
            "denoising_quality",
            &[("HIGH", 1), ("BALANCED", 2), ("FAST", 3)],
        ),
        (
            "denoising_prefilter",
            &[("NONE", 1), ("FAST", 2), ("ACCURATE", 3)],
        ),
        (
            "denoising_input_passes",
            &[("RGB", 1), ("RGB_ALBEDO", 2), ("RGB_ALBEDO_NORMAL", 3)],
        ),
        (
            "sampling_pattern",
            &[
                ("SOBOL_BURLEY", 0),
                ("TABULATED_SOBOL", 1),
                ("BLUE_NOISE", 2),
                ("BLUE_NOISE_FIRST", 3),
                ("BLUE_NOISE_ROUND", 4),
                ("AUTOMATIC", 5),
            ],
        ),
        (
            "pixel_filter_type",
            &[("BOX", 0), ("GAUSSIAN", 1), ("BLACKMAN_HARRIS", 2)],
        ),
        ("fast_gi_method", &[("REPLACE", 0), ("ADD", 1)]),
    ];

    for &(key, variants) in enum_variants {
        for &(label, raw) in variants {
            let path = format!("cycles.{key}");
            s.engine.set_json(scene, &path, json!(label)).unwrap();
            assert_eq!(s.engine.get_json(scene, &path).unwrap(), json!(label));
            assert_eq!(
                s.engine.scene_cycles_setting(scene, key).unwrap(),
                Some(json!(raw)),
                "raw stored int for cycles.{key} = {label}"
            );
            assert_eq!(
                s.js(&format!("return bpy.context.scene.cycles.{key};")),
                json!(label),
                "script enum readback cycles.{key} = {label}"
            );
            if key == "denoiser" && label == "OPTIX" {
                assert_eq!(raw, 2);
            }
            if key == "denoiser" && label == "OPENIMAGEDENOISE" {
                assert_eq!(raw, 4);
            }
            s.engine.set_json(scene, &path, json!(raw)).unwrap();
            assert_eq!(s.engine.get_json(scene, &path).unwrap(), json!(label));
        }
    }

    let final_enums: &[(&str, &str, i64)] = &[
        ("denoising_quality", "FAST", 3),
        ("denoising_prefilter", "NONE", 1),
        ("denoising_input_passes", "RGB", 1),
        ("denoiser", "OPTIX", 2),
        ("pixel_filter_type", "GAUSSIAN", 1),
        ("sampling_pattern", "TABULATED_SOBOL", 1),
        ("fast_gi_method", "ADD", 1),
    ];
    for &(key, label, raw) in final_enums {
        s.engine
            .set_json(scene, &format!("cycles.{key}"), json!(label))
            .unwrap();
        assert_eq!(
            s.engine.scene_cycles_setting(scene, key).unwrap(),
            Some(json!(raw))
        );
        write_keys.push(key);
        write_expected.push(json!(label));
    }

    for (key, value) in write_keys.iter().zip(write_expected.iter()) {
        let actual = s
            .engine
            .get_json(scene, &format!("cycles.{key}"))
            .unwrap_or_else(|e| panic!("cycles.{key} readback errored: {e}"));
        assert_json_close(&actual, value, &format!("written cycles.{key}"));
    }
    let write_code = format!(
        "return [{}];",
        write_keys
            .iter()
            .map(|key| format!("bpy.context.scene.cycles.{key}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let written_script = s.js(&write_code);
    assert_script_array(&written_script, &write_expected, &write_keys);

    let bytes = s.engine.exact_save().to_vec();
    let reopened = NativeEngine::from_bytes(&bytes).expect("reopen saved scene");
    let reopened_scene = reopened.active_scene().unwrap();
    for (key, value) in write_keys.iter().zip(write_expected.iter()) {
        let actual = reopened
            .get_json(reopened_scene, &format!("cycles.{key}"))
            .unwrap_or_else(|e| panic!("cycles.{key} after reopen errored: {e}"));
        assert_json_close(&actual, value, &format!("reopened cycles.{key}"));
    }
    for &(key, label, raw) in final_enums {
        assert_eq!(
            reopened
                .get_json(reopened_scene, &format!("cycles.{key}"))
                .unwrap(),
            json!(label)
        );
        assert_eq!(
            reopened.scene_cycles_setting(reopened_scene, key).unwrap(),
            Some(json!(raw))
        );
    }
}

fn parse_bacyc001(asset: &[u8]) {
    assert_eq!(&asset[..8], b"BACYC001".as_slice());
    let u32_at = |off: usize| u32::from_le_bytes(asset[off..off + 4].try_into().unwrap());
    let f32_at = |off: usize| f32::from_le_bytes(asset[off..off + 4].try_into().unwrap());
    assert_eq!(u32_at(8), 1, "BACYC001 version");
    assert_eq!(u32_at(12), 1, "flags: adaptive sampling only");
    assert!((f32_at(16) - 0.05).abs() < 1e-6, "adaptive_threshold");
    assert_eq!(u32_at(20), 0, "adaptive_min_samples");
    assert_eq!(u32_at(24), 0, "min_light_bounces");
    assert_eq!(u32_at(28), 0, "min_transparent_bounces");
    assert_eq!(u32_at(32), 1, "sampling_pattern TABULATED_SOBOL");
    assert!((f32_at(36) - 1.0).abs() < 1e-6, "scrambling_distance");
    assert!(
        (f32_at(40) - 0.1).abs() < 1e-6,
        "film_transparent_roughness"
    );
    assert_eq!(u32_at(44), 2, "denoiser OPTIX");
    assert_eq!(asset[48], 1, "denoising_use_gpu explicit false");
    assert_eq!(asset[49], 1, "denoising_prefilter NONE");
    assert_eq!(asset[50], 3, "denoising_quality FAST");
    assert_eq!(asset[51], 1, "denoising_input_passes RGB");
    assert!((f32_at(52) - 1.5).abs() < 1e-6, "dither_intensity");
    assert_eq!(u32_at(56), 0, "display device override length");
    assert_eq!(asset.len(), 60, "BACYC001 payload length");
}

#[test]
fn bacyc001_asset_roundtrip_and_non_whitelist_view() {
    let mut s = Session::new(factory_engine(32, 32, 1));
    let scene = s.engine.active_scene().unwrap();
    let settings = [
        ("cycles.use_adaptive_sampling", json!(true)),
        ("cycles.adaptive_threshold", json!(0.05)),
        ("cycles.denoising_quality", json!("FAST")),
        ("cycles.denoising_prefilter", json!("NONE")),
        ("cycles.denoising_input_passes", json!("RGB")),
        ("cycles.denoiser", json!("OPTIX")),
        ("cycles.denoising_use_gpu", json!(false)),
        ("cycles.sampling_pattern", json!("TABULATED_SOBOL")),
        ("render.dither_intensity", json!(1.5)),
        ("view_settings.view_transform", json!("Raw")),
    ];
    for (path, value) in settings {
        s.engine.set_json(scene, path, value).unwrap();
    }
    assert_eq!(
        s.engine
            .get_json(scene, "view_settings.view_transform")
            .unwrap(),
        json!("Raw")
    );

    let rebuilt = core_scene::rebuild(&s.engine.snapshot()).expect("rebuild scene");
    let profile = rebuilt
        .provenance
        .lines()
        .find_map(|line| line.strip_prefix("cycles-v1 "))
        .unwrap_or_else(|| panic!("no cycles-v1 profile in {:?}", rebuilt.provenance));
    assert_eq!(profile.split(' ').count(), 19, "cycles-v1 field count");
    assert_eq!(string_resource(&rebuilt, rebuilt.color.view), "Raw");
    assert_eq!(string_resource(&rebuilt, rebuilt.color.display), "sRGB");
    let asset = rebuilt
        .assets
        .0
        .values()
        .find(|bytes| bytes.starts_with(b"BACYC001"))
        .expect("BACYC001 asset emitted");
    // The asset is present only when the scene is lowered; verify its header and fields.
    parse_bacyc001(asset);

    let bytes = s.engine.exact_save().to_vec();
    let reopened = NativeEngine::from_bytes(&bytes).expect("reopen saved scene");
    let reopened_scene = reopened.active_scene().unwrap();
    for (key, value) in [
        ("cycles.denoiser", json!("OPTIX")),
        ("cycles.denoising_quality", json!("FAST")),
        ("cycles.denoising_prefilter", json!("NONE")),
        ("cycles.denoising_input_passes", json!("RGB")),
        ("cycles.sampling_pattern", json!("TABULATED_SOBOL")),
        ("render.dither_intensity", json!(1.5)),
        ("view_settings.view_transform", json!("Raw")),
    ] {
        assert_eq!(
            reopened.get_json(reopened_scene, key).unwrap(),
            value,
            "round-trip {key}"
        );
    }

    let mut empty = Session::new(NativeEngine::new().expect("empty NativeEngine"));
    let removed = empty
        .js("for (const m of [...D.materials]) D.materials.remove(m); return D.materials.length;");
    assert_eq!(removed, json!(0));
    let empty_scene = empty.engine.active_scene().unwrap();
    empty
        .engine
        .set_json(empty_scene, "render.dither_intensity", json!(0.5))
        .unwrap();
    let rebuilt = core_scene::rebuild(&empty.engine.snapshot()).expect("rebuild empty scene");
    assert!(rebuilt.materials.is_empty(), "scene has no materials");
    assert!(
        rebuilt.provenance.contains("\ncycles-v1 "),
        "no-material scene must emit cycles-v1: {:?}",
        rebuilt.provenance
    );
    let empty_asset = rebuilt
        .assets
        .0
        .values()
        .find(|bytes| bytes.starts_with(b"BACYC001"))
        .expect("no-material scene must emit BACYC001");
    assert_eq!(empty_asset.len(), 60);
    assert_eq!(
        u32::from_le_bytes(empty_asset[8..12].try_into().unwrap()),
        1
    );
}

#[test]
fn blender53_dom_constants_and_enums() {
    let mut s = Session::new(factory_engine(32, 32, 1));
    let scene = s.engine.active_scene().unwrap();
    s.engine.idprop_set(scene, "tag", json!("héllo")).unwrap();
    let root = s
        .engine
        .value(scene)
        .unwrap()
        .follow("id.properties")
        .expect("id.properties root");
    let item = root
        .list("data.group")
        .find(|p| p.string("name") == "tag")
        .expect("tag property");
    assert_eq!(item.int("type"), 0, "IDP_STRING");
    const IDP_STRING_SUB_UTF8: i64 = 0;
    assert_eq!(item.int("subtype"), IDP_STRING_SUB_UTF8);
    assert_ne!(item.int("subtype"), 1, "string subtype must be UTF-8 (0)");

    let cube = s.engine.find(Kind::Object, "Cube").unwrap();
    let curve = s.engine.driver_add(cube, "location", 0).unwrap()[0];
    let channel = s
        .engine
        .ptr(curve, "driver")
        .unwrap()
        .expect("ChannelDriver");
    let variants: &[(&str, i64, usize)] = &[
        ("ROTATION_DIFF", 1, 2),
        ("LOC_DIFF", 2, 2),
        ("TRANSFORMS", 3, 1),
        ("SINGLE_PROP", 0, 1),
        ("CONTEXT_PROP", 4, 1),
    ];
    for (index, &(label, code, targets)) in variants.iter().enumerate() {
        let name = format!("v{index}");
        let var = s.engine.driver_variable_add(channel, &name).unwrap();
        assert_eq!(
            s.engine.driver_variable_type_name(var).unwrap(),
            "SINGLE_PROP"
        );
        assert_eq!(s.engine.driver_target_count(var).unwrap(), 1);

        s.engine.driver_set_variable_type_name(var, label).unwrap();
        assert_eq!(s.engine.value(var).unwrap().int("type"), code);
        assert_eq!(s.engine.driver_variable_type_name(var).unwrap(), label);
        assert_eq!(s.engine.driver_target_count(var).unwrap(), targets);

        s.engine.driver_set_variable_type(var, 0).unwrap();
        assert_eq!(
            s.engine.driver_variable_type_name(var).unwrap(),
            "SINGLE_PROP"
        );
        s.engine
            .driver_set_variable_type(var, i32::try_from(code).unwrap())
            .unwrap();
        assert_eq!(s.engine.value(var).unwrap().int("type"), code);
        assert_eq!(s.engine.driver_variable_type_name(var).unwrap(), label);
        assert_eq!(s.engine.driver_target_count(var).unwrap(), targets);
    }

    let bytes = s.engine.exact_save().to_vec();
    let reopened = NativeEngine::from_bytes(&bytes).expect("reopen saved scene");
    let cube_old = reopened.find(Kind::Object, "Cube").unwrap().old();
    let object = reopened.document().get(cube_old).expect("Cube object");
    let driver = object
        .follow("adt")
        .expect("animation data")
        .list("drivers")
        .next()
        .expect("driver curve")
        .follow("driver")
        .expect("ChannelDriver");
    let stored: Vec<_> = driver.list("variables").collect();
    assert_eq!(stored.len(), variants.len());
    for (index, &(label, code, targets)) in variants.iter().enumerate() {
        let name = format!("v{index}");
        let var = stored
            .iter()
            .find(|v| v.string("name") == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(var.int("type"), code, "round-trip {label}");
        assert_eq!(var.int("num_targets"), targets as i64, "targets {label}");
    }
}

#[test]
fn persistent_worker_reused_across_frames_restores_and_configs() {
    let Some(bin) = std::env::var_os("BA_CYCLES_WORKER") else {
        return;
    };
    let bin = PathBuf::from(bin);
    let mut s = Session::new(factory_engine(32, 32, 1));
    s.js(r#"
        const sc = C.scene;
        sc.render.engine = 'CYCLES';
        sc.cycles.device = 'CPU';
        sc.cycles.samples = 1;
        sc.cycles.seed = 0;
        sc.cycles.use_adaptive_sampling = false;
        sc.cycles.use_denoising = false;
        sc.render.resolution_x = 32;
        sc.render.resolution_y = 32;
        sc.render.resolution_percentage = 100;
        sc.render.dither_intensity = 0.0;
        const cam = D.objects.get('Camera');
        if (!sc.camera && cam) sc.camera = cam;
        "#);

    let first = render_cycles(&mut s, live(&bin, 32, 32, 1, false));
    assert_eq!((first.width, first.height), (32, 32));
    let pid1 = s
        .engine
        .renderer_pid()
        .expect("worker pid after first render");
    let rev_before = s.engine.snapshot().revision();

    let again = render_cycles(&mut s, live(&bin, 32, 32, 1, false));
    assert_eq!((again.width, again.height), (32, 32));
    assert_eq!(s.engine.renderer_pid(), Some(pid1), "same revision reused");

    let checkpoint = s.engine.checkpoint();
    s.engine.frame_set(5).unwrap();
    let frame5 = render_cycles(&mut s, live(&bin, 32, 32, 1, false));
    assert_eq!(frame5.frame, 5);
    assert_eq!(s.engine.renderer_pid(), Some(pid1));
    s.engine.restore(&checkpoint).unwrap();
    assert_eq!(s.engine.renderer_pid(), Some(pid1), "restore keeps worker");
    assert_eq!(s.engine.snapshot().revision(), rev_before);

    s.js(
        "C.scene.render.resolution_x = 48; C.scene.render.resolution_y = 36; C.scene.cycles.samples = 2;",
    );
    let resized = render_cycles(&mut s, live(&bin, 48, 36, 2, false));
    assert_eq!((resized.width, resized.height), (48, 36));
    assert_eq!(
        s.engine.renderer_pid(),
        Some(pid1),
        "resolution reused worker"
    );

    if has_feature(&worker_features(&bin), "request_id") {
        let denoised = render_cycles(&mut s, live(&bin, 48, 36, 2, true));
        assert_eq!((denoised.width, denoised.height), (48, 36));
        assert_eq!(
            s.engine.renderer_pid(),
            Some(pid1),
            "denoise toggle reused worker"
        );
    }

    s.js(r#"
        const me = D.meshes.new('Extra');
        me.from_pydata([[0,0,0],[1,0,0],[0,1,0]], [], [[0,1,2]]);
        const ob = D.objects.new('Extra', me);
        C.scene.collection.objects.link(ob);
        "#);
    let added = render_cycles(&mut s, live(&bin, 48, 36, 1, false));
    assert_eq!((added.width, added.height), (48, 36));
    assert_eq!(
        s.engine.renderer_pid(),
        Some(pid1),
        "adding mesh reused worker"
    );

    s.js("const ob = D.objects.get('Extra'); if (ob) D.objects.remove(ob, {do_unlink: true});");
    let removed = render_cycles(&mut s, live(&bin, 48, 36, 1, false));
    assert_eq!((removed.width, removed.height), (48, 36));
    assert_eq!(
        s.engine.renderer_pid(),
        Some(pid1),
        "removing mesh reused worker"
    );
}

#[test]
fn worker_features_and_dither_effect_and_multicamera() {
    let Some(bin) = std::env::var_os("BA_CYCLES_WORKER") else {
        return;
    };
    let bin = PathBuf::from(bin);
    let features = worker_features(&bin);
    assert!(features.contains("ba-cycles-worker"));
    for feature in ["profile_v2", "request_id", "gpu_oidn"] {
        assert!(
            has_feature(&features, feature),
            "worker missing feature {feature}: {features}"
        );
    }

    let mut s = Session::new(NativeEngine::new().expect("empty NativeEngine"));
    s.js(r#"
        const sc = C.scene;
        sc.render.engine = 'CYCLES';
        sc.cycles.device = 'CPU';
        sc.cycles.samples = 1;
        sc.cycles.seed = 0;
        sc.cycles.use_adaptive_sampling = false;
        sc.cycles.use_denoising = false;
        sc.render.resolution_x = 32;
        sc.render.resolution_y = 32;
        sc.render.resolution_percentage = 100;
        sc.view_settings.view_transform = 'Standard';
        sc.view_settings.look = 'None';
        sc.view_settings.exposure = 0.0;
        sc.view_settings.gamma = 1.0;
        sc.display_settings.display_device = 'sRGB';
        sc.render.dither_intensity = 0.0;
        if (!sc.world) sc.world = D.worlds.new('World');
        sc.world.use_nodes = true;
        const bg = sc.world.node_tree.nodes.get('Background');
        bg.inputs.get('Color').default_value = [0, 0, 0, 1];
        bg.inputs.get('Strength').default_value = 0.0;

        const camData = D.cameras.new('CamA');
        camData.type = 'ORTHO';
        camData.ortho_scale = 2.0;
        const camA = D.objects.new('CamA', camData);
        sc.collection.objects.link(camA);
        camA.location = [0, 0, 5];
        camA.rotation_euler = [0, 0, 0];

        const camDataB = D.cameras.new('CamB');
        camDataB.type = 'ORTHO';
        camDataB.ortho_scale = 0.6;
        const camB = D.objects.new('CamB', camDataB);
        sc.collection.objects.link(camB);
        camB.location = [0.8, 0, 5];
        camB.rotation_euler = [0, 0, 0];
        sc.camera = camA;

        const strengths = [0.018, 0.023, 0.029, 0.034, 0.041, 0.047, 0.053, 0.061];
        for (let i = 0; i < strengths.length; i++) {
          await bpy.ops.mesh.primitive_plane_add({size: 0.25, location: [-0.875 + i * 0.25, 0, 0]});
          const ob = C.active_object;
          ob.name = 'Strip' + i;
          ob.scale = [1.0, 8.0, 1.0];
          const mat = D.materials.new('StripMat' + i);
          mat.use_nodes = true;
          const nt = mat.node_tree;
          nt.nodes.clear();
          const em = nt.nodes.new('ShaderNodeEmission');
          em.inputs.get('Color').default_value = [strengths[i], strengths[i], strengths[i], 1.0];
          em.inputs.get('Strength').default_value = 1.0;
          const out = nt.nodes.new('ShaderNodeOutputMaterial');
          nt.links.new(em.outputs.get('Emission'), out.inputs.get('Surface'));
          ob.data.materials.clear();
          ob.data.materials.append(mat);
        }
        "#);

    let zero_a = render_cycles(&mut s, live(&bin, 32, 32, 1, false));
    let zero_b = render_cycles(&mut s, live(&bin, 32, 32, 1, false));
    assert_eq!((zero_a.width, zero_a.height), (32, 32));
    assert_eq!(zero_a.rgba, zero_b.rgba, "dither=0 must be deterministic");
    let first = &zero_a.rgba[..4];
    assert!(
        zero_a.rgba.as_chunks::<4>().0.iter().any(|pixel| pixel.as_slice() != first),
        "dark gradient must vary across the image"
    );
    let pid = s.engine.renderer_pid().expect("worker pid");
    assert_ne!(pid, 0);

    s.js("C.scene.render.dither_intensity = 1.0;");
    let one_a = render_cycles(&mut s, live(&bin, 32, 32, 1, false));
    let one_b = render_cycles(&mut s, live(&bin, 32, 32, 1, false));
    assert_eq!(
        one_a.rgba, one_b.rgba,
        "dither=1 must be bit-for-bit deterministic"
    );
    assert_ne!(zero_a.rgba, one_a.rgba, "dither=1 must change 8-bit pixels");
    assert_eq!(s.engine.renderer_pid(), Some(pid));

    s.js("C.scene.render.dither_intensity = 0.0; C.scene.camera = D.objects.get('CamB');");
    let cam_b = render_cycles(&mut s, live(&bin, 32, 32, 1, false));
    assert_eq!(
        s.engine.renderer_pid(),
        Some(pid),
        "camera switch must not respawn"
    );
    assert_ne!(
        cam_b.rgba, zero_a.rgba,
        "switching scene.camera must change output"
    );
}

#[test]
fn differential_oracle_vs_blender53() {
    let Some(bin) = std::env::var_os("BA_CYCLES_WORKER") else {
        return;
    };
    let Some(blender) = std::env::var_os("BLENDER_53") else {
        return;
    };
    let bin = PathBuf::from(bin);
    let blender = PathBuf::from(blender);

    let mut s = Session::new(NativeEngine::new().expect("NativeEngine"));
    s.js(r#"
        const sc = C.scene;
        sc.render.engine = 'CYCLES';
        sc.cycles.device = 'CPU';
        sc.cycles.samples = 4;
        sc.cycles.seed = 0;
        sc.cycles.use_denoising = false;
        sc.cycles.use_adaptive_sampling = false;
        sc.render.resolution_x = 48;
        sc.render.resolution_y = 36;
        sc.render.resolution_percentage = 100;
        sc.render.dither_intensity = 1.0;
        sc.render.film_transparent = false;
        sc.view_settings.view_transform = 'Standard';
        sc.view_settings.look = 'None';
        sc.view_settings.exposure = 0.0;
        sc.view_settings.gamma = 1.0;
        sc.display_settings.display_device = 'sRGB';

        const camData = D.cameras.new('Cam');
        camData.lens = 50.0;
        camData.sensor_width = 36.0;
        const cam = D.objects.new('Cam', camData);
        sc.collection.objects.link(cam);
        cam.location = [0, 0, 6];
        cam.rotation_euler = [0, 0, 0];
        sc.camera = cam;

        if (!sc.world) sc.world = D.worlds.new('World');
        sc.world.use_nodes = true;
        const bg = sc.world.node_tree.nodes.get('Background');
        bg.inputs.get('Color').default_value = [0.02, 0.03, 0.05, 1.0];
        bg.inputs.get('Strength').default_value = 0.5;

        const mat = (name, color, rough, glass) => {
          const m = D.materials.new(name);
          m.use_nodes = true;
          const b = m.node_tree.nodes.get('Principled BSDF');
          b.inputs.get('Base Color').default_value = color;
          b.inputs.get('Roughness').default_value = rough;
          if (glass) {
            b.inputs.get('Transmission Weight').default_value = 1.0;
            b.inputs.get('IOR').default_value = 1.45;
          }
          return m;
        };

        await bpy.ops.mesh.primitive_cube_add({size: 1.0, location: [-1.25, 0, 0]});
        const red = C.active_object;
        red.name = 'Red';
        red.data.materials.clear();
        red.data.materials.append(mat('RedMat', [0.7, 0.08, 0.05, 1.0], 0.35, false));

        await bpy.ops.mesh.primitive_cube_add({size: 1.0, location: [0, 0, 0]});
        const green = C.active_object;
        green.name = 'Green';
        green.data.materials.clear();
        green.data.materials.append(mat('GreenMat', [0.05, 0.6, 0.12, 1.0], 0.2, false));

        await bpy.ops.mesh.primitive_cube_add({size: 1.0, location: [1.25, 0, 0]});
        const blue = C.active_object;
        blue.name = 'Blue';
        blue.data.materials.clear();
        blue.data.materials.append(mat('BlueMat', [0.05, 0.15, 0.8, 1.0], 0.5, false));

        await bpy.ops.mesh.primitive_cube_add({size: 1.0, location: [0, 0, 1.0]});
        const glass = C.active_object;
        glass.name = 'Glass';
        glass.rotation_euler = [0.45, 0.6, 0.4];
        glass.data.materials.clear();
        glass.data.materials.append(mat('GlassMat', [1.0, 1.0, 1.0, 1.0], 0.0, true));

        const lightData = D.lights.new('Key', 'POINT');
        lightData.energy = 800.0;
        lightData.color = [1.0, 1.0, 1.0];
        lightData.shadow_soft_size = 0.0;
        const light = D.objects.new('Key', lightData);
        sc.collection.objects.link(light);
        light.location = [4.0, 1.0, 6.0];
        "#);

    let dir = tempfile::tempdir().expect("tempdir");
    let blend = dir.path().join("parity.blend");
    std::fs::write(&blend, s.engine.exact_save()).expect("write blend");
    let native = render_cycles(&mut s, live(&bin, 48, 36, 4, false));
    assert_eq!((native.width, native.height), (48, 36));

    let stock_png = dir.path().join("stock.png");
    let py = r#"import bpy, sys
out = sys.argv[sys.argv.index("--") + 1]
s = bpy.context.scene
s.render.engine = 'CYCLES'
s.cycles.device = 'CPU'
s.cycles.samples = 4
s.cycles.seed = 0
s.cycles.use_denoising = False
s.cycles.use_adaptive_sampling = False
s.render.resolution_x = 48
s.render.resolution_y = 36
s.render.resolution_percentage = 100
s.render.dither_intensity = 1.0
s.render.film_transparent = False
s.view_settings.view_transform = 'Standard'
s.view_settings.look = 'None'
s.view_settings.exposure = 0.0
s.view_settings.gamma = 1.0
s.display_settings.display_device = 'sRGB'
s.render.image_settings.file_format = 'PNG'
s.render.image_settings.color_mode = 'RGBA'
s.render.image_settings.color_depth = '8'
s.render.use_file_extension = False
s.render.filepath = out
bpy.ops.render.render(write_still=True)
"#;
    let blender_shown = blender.display();
    let output = Command::new(&blender)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .env_remove("BLENDER_SYSTEM_RESOURCES")
        .args(["-b", "--factory-startup"])
        .arg(&blend)
        .args(["--python-exit-code", "1", "--python-expr", py, "--"])
        .arg(&stock_png)
        .output()
        .unwrap_or_else(|e| panic!("run {blender_shown}: {e}"));
    assert!(
        output.status.success() && stock_png.is_file(),
        "stock Blender render failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let stock_img = image::open(&stock_png).expect("open stock PNG").to_rgba8();
    assert_eq!(stock_img.dimensions(), (48, 36));
    let mut squared_error = 0.0f64;
    let mut channels = 0u64;
    let mut max_diff = 0u8;
    for y in 0..36u32 {
        for x in 0..48u32 {
            let px = stock_img.get_pixel(x, y);
            let offset = ((y * 48 + x) * 4) as usize;
            for channel in 0..3 {
                let diff = native.rgba[offset + channel].abs_diff(px[channel]);
                max_diff = max_diff.max(diff);
                let delta = f64::from(diff);
                squared_error += delta * delta;
                channels += 1;
            }
        }
    }
    let mse = squared_error / channels as f64;
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    };
    assert!(
        psnr > 90.0,
        "CPU PSNR {psnr:.3} dB <= 90 dB (max diff {max_diff}/255)"
    );
}
