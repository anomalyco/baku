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

#[test]
fn playback_reuses_505_rigid_meshes_and_only_patches_five_transforms() {
    use std::sync::Arc;
    shared_engine(|eng| {
        setup(
            eng,
            r#"
            for (let i=0; i<505; ++i) {
                const mesh = D.meshes.new("Triangle"+i);
                mesh.from_pydata([[0,0,0],[1+i,0,0],[0,1,0]], [], [[0,1,2]]);
                const ob = D.objects.new("Rigid"+i, mesh);
                C.scene.collection.objects.link(ob);
                if (i<5) {
                    ob.keyframe_insert("location", {frame:1});
                    ob.location.x = 7;
                    ob.keyframe_insert("location", {frame:2});
                }
            }
            C.scene.frame_set(1);
        "#,
        );
        let mut playback = watch::Playback::default();
        let mut cursor = watch::Cursor::default();
        let first = playback.sample().unwrap();
        assert_eq!(first.meshes.len(), 505);
        cursor.advance(first.clone()).unwrap();
        eng.scene_set_frame(2).unwrap();
        playback.frame_changed();
        let second = playback.sample().unwrap();
        // A deterministic work budget, independent of runner clock speed.
        assert_eq!(second.rigid.len(), 505);
        assert!(Arc::ptr_eq(&first.outliner, &second.outliner));
        assert!(
            second
                .meshes
                .iter()
                .all(|(h, b)| Arc::ptr_eq(b, &first.meshes[h]))
        );
        let delta = cursor.advance(second.clone()).unwrap().unwrap();
        assert!(delta.get("outliner").is_none());
        assert_eq!(delta["meshes"], json!([]));
        let changed = delta["objects"].as_array().unwrap();
        assert_eq!(changed.len(), 5);
        for ob in changed {
            assert_eq!(ob.as_object().unwrap().len(), 2);
            assert_eq!(ob["matrix_world"][12], 7.);
        }
        let cold = watch::capture().unwrap();
        assert_eq!(second.objects, cold.objects);
        assert_eq!(second.meshes, cold.meshes);
        let late = watch::Cursor::default().advance(second).unwrap().unwrap();
        assert_eq!(late["meshes"].as_array().unwrap().len(), 505);
        assert_eq!(late["outliner"].as_array().unwrap().len(), 505);
    });
}

#[test]
fn playback_deformers_match_cold_geometry_on_every_step() {
    shared_engine(|eng| {
        setup(
            eng,
            r#"
            bpy.ops.mesh.primitive_cube_add({});
            const keyed=C.object; keyed.name="Keyed";
            keyed.shape_key_add({name:"Basis",from_mix:false});
            const key=keyed.shape_key_add({name:"Lift",from_mix:false});
            key.data[0].co.z=4;
            key.value=0; key.keyframe_insert("value",{frame:1});
            key.value=1; key.keyframe_insert("value",{frame:3});
            bpy.ops.object.armature_add({});
            const rig=C.object;
            const bone=rig.pose.bones[0];
            bone.keyframe_insert("location",{frame:1});
            bone.location.x=2; bone.keyframe_insert("location",{frame:3});
            bpy.ops.mesh.primitive_cube_add({});
            const skin=C.object; skin.name="Skin";
            skin.vertex_groups.new({name:bone.name});
            bulk.vertex_groups({object:"Skin",groups:[{name:bone.name,weights:new Float32Array(8).fill(1)}]});
            skin.modifiers.new("Armature","ARMATURE").object=rig;
            bpy.ops.mesh.primitive_plane_add({});
            C.object.name="Fabric"; C.object.modifiers.new("Cloth","CLOTH");
            bpy.ops.mesh.primitive_cube_add({});
            const bevel=C.object.modifiers.new("Bevel","BEVEL");
            bevel.width=0.1; bevel.keyframe_insert("width",{frame:1});
            bevel.width=0.4; bevel.keyframe_insert("width",{frame:3});
            C.object.name="AnimatedBevel";
            bpy.ops.mesh.primitive_cube_add({}); C.object.name="Static";
            C.scene.frame_set(1);
        "#,
        );
        let mut playback = watch::Playback::default();
        let first = playback.sample().unwrap();
        assert_eq!(first.objects.len(), 5);
        let mut previous = first.clone();
        for frame in [2, 3, 1] {
            eng.scene_set_frame(frame).unwrap();
            playback.frame_changed();
            let incremental = playback.sample().unwrap();
            let cold = watch::capture().unwrap();
            assert!(std::sync::Arc::ptr_eq(
                &previous.outliner,
                &incremental.outliner
            ));
            previous = incremental.clone();
            assert_eq!(incremental.rigid.len(), 1);
            assert!(incremental.rigid.contains_key("Static"));
            assert_eq!(incremental.objects, cold.objects);
            assert_eq!(incremental.meshes, cold.meshes);
            if frame == 3 {
                for name in ["Skin", "Keyed", "AnimatedBevel", "Fabric"] {
                    assert_ne!(
                        incremental.objects[name]["mesh_hash"], first.objects[name]["mesh_hash"],
                        "{name}"
                    );
                }
            }
        }
    });
}

#[test]
fn playback_detects_foreign_curve_paths_and_unbound_proxies() {
    shared_engine(|eng| {
        setup(
            eng,
            r#"
            bpy.ops.mesh.primitive_cube_add({});
            const cube=C.object;
            cube.modifiers.new("Bevel","BEVEL");
            const child=D.objects.new("Controller",null);
            C.scene.collection.objects.link(child);
            child.parent=cube;
            child.location.x=0.1; child.keyframe_insert("location",0,1);
            child.location.x=0.4; child.keyframe_insert("location",0,2);
            const action=child.animation_data.action;
            action.layers[0].strips[0].channelbags[0].fcurves[0].data_path='parent.modifiers["Bevel"].width';
            C.scene.frame_set(1);
        "#,
        );
        let mut playback = watch::Playback::default();
        let before = playback.sample().unwrap();
        assert!(!before.local_animation);
        assert!(before.rigid.is_empty());
        eng.scene_set_frame(2).unwrap();
        playback.frame_changed();
        let next = playback.sample().unwrap();
        assert_eq!(next.meshes, watch::capture().unwrap().meshes);
        assert_ne!(
            before.objects["Cube"]["mesh_hash"],
            next.objects["Cube"]["mesh_hash"]
        );
        setup(
            eng,
            r#"
            bpy.ops.mesh.primitive_cube_add({});
            C.object["baku_fluid_sequence_dir"]="//liquid";
            C.object.display_type="WIRE";
        "#,
        );
        assert!(watch::capture().is_err_and(|e| e.contains("fluid proxy")));
        setup(
            eng,
            r#"
            const group=D.collections.new("Indirect");
            const proxy=D.objects.new("Liquid",D.meshes.new("Proxy"));
            proxy["baku_fluid_path"]="//take";
            group.objects.link(proxy);
            const instance=D.objects.new("Instance",null);
            instance.instance_type="COLLECTION";
            instance.instance_collection=group;
            C.scene.collection.objects.link(instance);
        "#,
        );
        assert!(watch::capture().is_err_and(|e| e.contains("fluid proxy")));
        setup(
            eng,
            r#"
            bpy.ops.mesh.primitive_cube_add({});
            const proxy=D.objects.new("Indirect",D.meshes.new("Proxy"));
            proxy["baku_fluid_path"]="//take";
            C.object.modifiers.new("Cut","BOOLEAN").object=proxy;
        "#,
        );
        assert!(watch::capture().is_err_and(|e| e.contains("fluid proxy")));
    });
}

#[test]
fn panel_probe_epoch_distinguishes_reads_from_rolled_back_writes() {
    shared_engine(|eng| {
        setup(eng, "bpy.ops.mesh.primitive_cube_add({});");
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-watch-panel");
        let mut config = BaConfig::default();
        for (code, touched) in [
            ("return C.object.location.x;", false),
            ("C.object.data.vertices[0].co.x=5;", true),
            ("return C.object.location.x;", false),
        ] {
            let before = state.script_touch_epoch;
            handlers
                .dispatch(
                    "script.run",
                    &json!({"code":code,"atomic":true,"rollback":true}),
                    eng,
                    &mut state,
                    &mut config,
                    &specs,
                )
                .unwrap();
            assert_eq!(state.script_touch_epoch != before, touched);
        }
    });
}
