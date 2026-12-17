//! Real RNA, including edit data and identically named library objects.
use ba_commands::{
    HandlerRegistry, SessionState,
    handlers::{render, watch},
    mirror::RenderState,
};
use ba_protocol::{BaConfig, GpuMode};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::json;

fn setup(eng: &BlenderEngine, code: &str) {
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-watch");
    let mut config = BaConfig::default();
    for (cmd, args) in [
        ("session.reset", json!({})),
        ("script.run", json!({"code":code})),
    ] {
        handlers
            .dispatch(cmd, &args, eng, &mut state, &mut config, &specs)
            .unwrap();
    }
}

#[test]
fn camera_slot_may_contain_a_mesh() {
    shared_engine(|eng| {
        setup(
            eng,
            "bpy.ops.mesh.primitive_cube_add({}); C.scene.camera=C.object;",
        );
        let snapshot = watch::capture().unwrap();
        assert!(snapshot.scene["camera"].is_null());
        assert_eq!(snapshot.objects["Cube"]["poly_count"], 6);
    });
}

#[test]
fn edit_mode_reads_live_geometry_and_preserves_mode() {
    shared_engine(|eng| {
        setup(
            eng,
            r#"bpy.ops.mesh.primitive_cube_add({}); bpy.ops.object.mode_set({mode:"EDIT"}); bpy.ops.mesh.select_all({action:"SELECT"}); bpy.ops.mesh.subdivide({});"#,
        );
        for _ in 0..2 {
            let snapshot = watch::capture().unwrap();
            let data = snapshot.meshes.values().next().unwrap();
            assert_eq!(&data[..8], &[26, 0, 0, 0, 48, 0, 0, 0]);
            assert_eq!(snapshot.objects["Cube"]["poly_count"], 24);
        }
        assert_eq!(
            eng.rna_get_json("scene.objects[\"Cube\"].mode").unwrap(),
            r#""EDIT""#
        );
    });
}

#[test]
fn linked_and_local_names_are_distinct() {
    shared_engine(|eng| {
        let dir = tempfile::tempdir().unwrap();
        let lib = dir.path().join("library.blend");
        setup(
            eng,
            &format!(
                r#"
            bpy.ops.mesh.primitive_cube_add({{}});
            await ba.session.save({{path:{lib:?}}});
            await ba.session.reset({{}});
            D.libraries.load({lib:?},{{objects:["Cube"],link:true}});
            C.scene.collection.objects.link(D.objects.get("Cube"));
            bpy.ops.mesh.primitive_plane_add({{}});
            C.object.name="Cube";
        "#
            ),
        );
        let snapshot = watch::capture().unwrap();
        assert_eq!(snapshot.objects.len(), 2, "{:?}", snapshot.objects);
        assert_eq!(snapshot.objects["Cube"]["poly_count"], 1);
        let linked = snapshot
            .objects
            .values()
            .find(|o| o["poly_count"] == 6)
            .unwrap();
        assert!(linked["name"].as_str().unwrap().contains("library.blend"));
    });
}

fn preview_scene() -> (BlenderEngine, BaConfig) {
    let eng = BlenderEngine::init_default(true).unwrap();
    setup(
        &eng,
        r#"
        bpy.ops.mesh.primitive_cube_add({rotation:[0.2,0.1,0.4]});
        bpy.ops.object.camera_add({location:[0,0,8]});
        C.scene.camera=C.object;
        C.scene.render.engine="BLENDER_WORKBENCH";
        C.scene.display.render_aa="8";
    "#,
    );
    (
        eng,
        BaConfig {
            gpu: GpuMode::On,
            ..Default::default()
        },
    )
}

#[test]
#[ignore = "real GPU"]
fn preview_restores_fractional_frame() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let (eng, cfg) = preview_scene();
    eng.rna_set_f64("scene.frame_subframe", 0.25).unwrap();
    eng.depsgraph_update().unwrap();
    let before = RenderState::capture(&eng);
    render::watch_preview(&eng, &cfg, 4).unwrap();
    assert_eq!(before, RenderState::capture(&eng));
}

#[test]
#[ignore = "real GPU"]
fn preview_samples_control_workbench_and_restore_aa() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let (eng, cfg) = preview_scene();
    let single = render::watch_preview(&eng, &cfg, 1).unwrap();
    let multi = render::watch_preview(&eng, &cfg, 16).unwrap();
    assert!(single != multi, "Workbench ignored sample count");
    assert_eq!(
        eng.rna_get_json("scene.display.render_aa").unwrap(),
        r#""8""#
    );
}

#[test]
fn replica_guard_detects_workbench_aa_drift() {
    shared_engine(|eng| {
        setup(eng, r#"C.scene.display.render_aa="8";"#);
        let before = RenderState::capture(eng);
        eng.rna_set_str("scene.display.render_aa", "OFF").unwrap();
        let drift = RenderState::capture(eng);
        eng.rna_set_str("scene.display.render_aa", "8").unwrap();
        assert_ne!(before, drift);
    });
}

#[test]
#[ignore = "real GPU"]
fn preview_uses_scene_engine_and_sample_count() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let (eng, cfg) = preview_scene();
    eng.rna_set_bool("scene.render.film_transparent", true)
        .unwrap();
    let workbench = render::watch_preview(&eng, &cfg, 1).unwrap();
    for engine in ["BLENDER_EEVEE", "CYCLES"] {
        eng.rna_set_str("scene.render.engine", engine).unwrap();
        let before = RenderState::capture(&eng);
        let one = render::watch_preview(&eng, &cfg, 1).unwrap();
        let four = render::watch_preview(&eng, &cfg, 4).unwrap();
        assert!(
            one != workbench,
            "{engine} incorrectly rendered with Workbench"
        );
        assert!(one != four, "{engine} ignored the sample count");
        assert_eq!(before, RenderState::capture(&eng));
    }
}

#[test]
fn linked_duplicate_reads_the_shared_edit_mesh() {
    shared_engine(|eng| {
        let code = r#"bpy.ops.mesh.primitive_cube_add({});
            C.scene.collection.objects.link(D.objects.new("Linked", C.object.data));
            bpy.ops.object.mode_set({mode:"EDIT"}); bpy.ops.mesh.subdivide({});"#;
        setup(eng, code);
        let objects = watch::capture().unwrap().objects;
        assert_eq!(objects["Linked"]["poly_count"], 24);
        assert_eq!(objects["Linked"]["mesh_hash"], objects["Cube"]["mesh_hash"]);
    });
}
