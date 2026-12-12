//! Native export regression scenes. Set BA_GLTF_TEST_DIR to also run Blender's
//! reference operator and keep the pairs for tools/gltf/validate.cjs.
#![cfg(feature = "script")]

use ba_commands::{
    CommandContext, HandlerRegistry, SessionState,
    handlers::{asset, script},
};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::{path::PathBuf, time::Instant};

#[test]
fn gltf_scenes() {
    let engine = BlenderEngine::init_default(false).unwrap();
    let specs = SpecRegistry::load_all();
    let names = HandlerRegistry::new().names();
    let mut state = SessionState::new("test-gltf");
    let mut cfg = BaConfig::default();
    let mut ctx = CommandContext {
        engine: &engine,
        state: &mut state,
        config: &mut cfg,
        registry: &specs,
        registered_commands: &names,
    };
    let oracle = std::env::var_os("BA_GLTF_TEST_DIR").map(PathBuf::from);
    let dir = oracle
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join(format!("ba-gltf-{}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    let reps: usize = std::env::var("BA_GLTF_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);
    for (name, code) in [
        (
            "hierarchy",
            include_str!("../../../tools/gltf/hierarchy.js"),
        ),
        ("bind", include_str!("../../../tools/gltf/bind.js")),
        (
            "materials",
            include_str!("../../../tools/gltf/materials.js"),
        ),
        ("texture", include_str!("../../../tools/gltf/texture.js")),
        ("packed", include_str!("../../../tools/gltf/packed.js")),
        ("modifier", include_str!("../../../tools/gltf/modifier.js")),
        ("morph", include_str!("../../../tools/gltf/morph.js")),
    ] {
        let apply = name != "morph";
        engine.file_reset(320, 180, 4, 24).unwrap();
        script::handle_run(&mut ctx, &json!({"code":code}))
            .unwrap_or_else(|e| panic!("{name} setup: {e:?}"));
        for ext in ["glb", "gltf"] {
            let output = dir.join(format!("{name}.native.{ext}"));
            let reference = dir.join(format!("{name}.python.{ext}"));
            let params = json!({"path":output,"format":"GLTF","apply_modifiers":apply});
            let options = json!({
                "filepath":reference,
                "export_format":if ext=="glb" {"GLB"} else {"GLTF_SEPARATE"},
                "export_apply":apply,
                "export_cameras":true,
                "export_lights":true,
                "export_tangents":true
            })
            .to_string();
            let mut native = vec![];
            let mut python = vec![];
            for i in 0..if ext == "glb" { reps } else { 1 } {
                for is_python in [i % 2 == 0, i % 2 != 0] {
                    if is_python {
                        if oracle.is_none() {
                            continue;
                        }
                        if reference.exists() {
                            std::fs::remove_file(&reference).unwrap();
                        }
                        let start = Instant::now();
                        engine
                            .op_call_json("EXPORT_SCENE_OT_gltf", &options, None)
                            .unwrap_or_else(|e| panic!("{name} oracle: {e:?}"));
                        python.push(start.elapsed().as_secs_f64() * 1000.);
                        assert!(reference.is_file());
                    } else {
                        let start = Instant::now();
                        let result = asset::handle_export(&mut ctx, &params)
                            .unwrap_or_else(|e| panic!("{name} native: {e:?}"));
                        native.push(start.elapsed().as_secs_f64() * 1000.);
                        assert!(
                            ba_spec::validate_params(
                                &result,
                                &specs.get("asset.export").unwrap().result_schema
                            )
                            .is_empty(),
                            "{result}"
                        );
                        let bytes = std::fs::read(&output).unwrap();
                        assert_eq!(result["bytes"], bytes.len());
                        let json = if ext == "glb" {
                            assert_eq!(&bytes[..4], b"glTF");
                            let len =
                                u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
                            &bytes[20..20 + len]
                        } else {
                            &bytes[..]
                        };
                        let doc: Value = serde_json::from_slice(json).unwrap();
                        assert!(
                            doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"].is_number()
                        );
                        match name {
                            "bind" => {
                                assert_eq!(doc["skins"][0]["joints"].as_array().unwrap().len(), 2);
                                assert!(doc["animations"][0]["channels"].is_array());
                            }
                            "morph" => {
                                assert!(doc["meshes"][0]["primitives"][0]["targets"].is_array())
                            }
                            "texture" => assert!(doc["images"].is_array()),
                            "hierarchy" => {
                                assert!(doc["cameras"].is_array());
                                assert!(
                                    doc["extensions"]["KHR_lights_punctual"]["lights"].is_array()
                                );
                                assert!(
                                    doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]
                                        .is_number()
                                );
                            }
                            _ => {}
                        }
                    }
                }
            }
            for (mode, ext_name) in [
                ("draco", "KHR_draco_mesh_compression"),
                ("meshopt", "EXT_meshopt_compression"),
            ] {
                let compressed = dir.join(format!("{name}.{mode}.{ext}"));
                asset::handle_export(
                    &mut ctx,
                    &json!({"path":compressed,"gltf_compression":mode,"apply_modifiers":apply}),
                )
                .unwrap();
                let bytes = std::fs::read(&compressed).unwrap();
                assert!(
                    bytes
                        .windows(ext_name.len())
                        .any(|s| s == ext_name.as_bytes()),
                    "{mode} was not written"
                );
                if ext == "glb" && name == "modifier" {
                    assert!((bytes.len() as u64) < std::fs::metadata(&output).unwrap().len());
                }
            }
            eprintln!("{name}.{ext} ms native={native:?} python={python:?}");
        }
    }
    // A nested export must not discard the caller's RNA handles. Exercise
    // explicit selection, clipped animation, and the sub-frame on return.
    let nested = dir.join("selected.native.glb");
    let code = r#"
        const ob=C.scene.objects.get("MorphCube");
        const action=ob.animation_data.action;
        ob.select_set(true);
        C.scene.frame_set(4,{subframe:0.25});
        const result=await ba.asset.export({
            path:params.path,selected_only:true,frame_start:3,frame_end:6,apply_modifiers:false
        });
        return [ob.name,ob.select_get(),C.scene.frame_current,C.scene.frame_subframe,
                action.name,ob.animation_data.action.name,result.objects];
    "#;
    let result =
        script::handle_run(&mut ctx, &json!({"code":code,"params":{"path":nested}})).unwrap();
    assert_eq!(
        result["result"],
        json!(["MorphCube", true, 4, 0.25, "Morph", "Morph", ["MorphCube"]])
    );
    let bytes = std::fs::read(nested).unwrap();
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let doc: Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
    let times = doc["animations"][0]["samplers"][0]["input"]
        .as_u64()
        .unwrap() as usize;
    assert_eq!(doc["accessors"][times]["count"], 4);
    if oracle.is_some() {
        engine.rna_set_i32("scene.frame_start", 3).unwrap();
        engine.rna_set_i32("scene.frame_end", 6).unwrap();
        let options = json!({"filepath":dir.join("selected.python.glb"),"export_format":"GLB",
            "export_frame_range":true,"use_selection":true,"export_tangents":true});
        engine
            .op_call_json("EXPORT_SCENE_OT_gltf", &options.to_string(), None)
            .unwrap();
    }
    // Decode each format through the public entry points, including the
    // upstream codecs, then re-export to a fresh GLB for external validation.
    for name in [
        "hierarchy",
        "bind",
        "materials",
        "texture",
        "packed",
        "modifier",
        "morph",
    ] {
        for codec in ["native", "meshopt", "draco"] {
            for ext in ["glb", "gltf"] {
                engine.file_reset(320, 180, 4, 24).unwrap();
                let source = dir.join(format!("{name}.{codec}.{ext}"));
                let script = match codec {
                    "meshopt" => "return (await ba.asset.load({path:params.path})).loaded_count;",
                    "draco" => {
                        "const status=await bpy.ops.import_scene.gltf({filepath:params.path});return status.includes('FINISHED')?C.scene.objects.length:0;"
                    }
                    _ => "return (await ba.asset.import({path:params.path})).loaded_count;",
                };
                let result =
                    script::handle_run(&mut ctx, &json!({"code":script,"params":{"path":source}}))
                        .unwrap_or_else(|e| panic!("{}: {e:?}", source.display()));
                assert!(
                    result["result"].as_u64().unwrap_or_default() > 0,
                    "{result}"
                );
                let out = dir.join(format!("{name}.{codec}.{ext}.roundtrip.glb"));
                asset::handle_export(&mut ctx, &json!({"path":out,"apply_modifiers":false}))
                    .unwrap();
                let bytes = std::fs::read(out).unwrap();
                let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
                let doc: Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
                assert!(doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"].is_number());
                if name == "bind" {
                    assert!(doc["skins"].is_array());
                }
                if name == "morph" {
                    assert!(doc["animations"].is_array());
                }
            }
        }
    }
    // Fail after creating an object, a material and a mesh. Check the
    // original IDs directly, outside script.run's own undo mechanism.
    let inspect = |ctx: &mut CommandContext<'_>| {
        let code = "return [D.objects.length,D.materials.length,D.meshes.length,C.active_object?.name,C.scene.frame_current];";
        script::handle_run(ctx, &json!({"code":code})).unwrap()["result"].clone()
    };
    let before = inspect(&mut ctx);
    let bad = dir.join("malformed.gltf");
    for file in [
        json!({"asset":{"version":"2.0"},"nodes":[{"name":"Partial"},{"mesh":0}],"materials":[{"name":"Partial"}],"meshes":[{"primitives":[{"attributes":{"POSITION":42}}]}]}),
        json!({"asset":{"version":"2.0"},"extensionsRequired":["EXT_unknown"],"extensionsUsed":["EXT_unknown"]}),
        json!({"asset":{"version":"2.0"},"nodes":[{"children":[0]}]}),
    ] {
        std::fs::write(&bad, serde_json::to_vec(&file).unwrap()).unwrap();
        asset::handle_import(&mut ctx, &json!({"path":bad})).unwrap_err();
        assert_eq!(inspect(&mut ctx), before);
    }
    std::fs::remove_file(&bad).unwrap();
    assert!(
        asset::handle_import(&mut ctx, &json!({"path":dir.join("hierarchy.native.glb")})).is_ok()
    );
    if oracle.is_none() {
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// This is a separate gate because it needs the pinned, LFS-hydrated
/// upstream checkouts, stock Blender and the native example binary.
#[test]
#[ignore = "see tools/gltf/upstream/README.md for required upstream checkouts"]
fn upstream_gltf() {
    let runner = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools/gltf/upstream/run.py");
    let out = std::env::var_os("BA_GLTF_UPSTREAM_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!("ba-upstream-gltf-{}", std::process::id()))
        });
    let status = std::process::Command::new("python3")
        .arg(runner)
        .arg(&out)
        .status()
        .expect("run upstream Blender and Khronos tests");
    assert!(
        status.success(),
        "upstream glTF parity failed; see {}",
        out.display()
    );
}
