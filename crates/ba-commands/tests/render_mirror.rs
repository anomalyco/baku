//! Differential mirror tests on the real CPU engine. A renderer has only
//! the base and the transmitted journal, never the author's script.

use ba_commands::{HandlerRegistry, SessionState, render_bake};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::shared_engine;
use serde_json::json;

#[test]
fn revisioned_edits_reject_a_stale_base_and_global_changes() {
    shared_engine(|engine| {
        let mut state = SessionState::new("mirror");
        let registry = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut cfg = BaConfig::default();
        let mut run = |s: &mut SessionState, code: &str| {
            registry
                .dispatch(
                    "script.run",
                    &json!({"code":code}),
                    engine,
                    s,
                    &mut cfg,
                    &specs,
                )
                .unwrap()
        };
        engine.file_reset(320, 180, 4, 24).unwrap();
        run(
            &mut state,
            "for(const name of ['A','B']){const o=D.objects.new(name,null);C.scene.collection.objects.link(o)} return 1;",
        );
        let file = state.scratch_dir.join("base.blend");
        engine.file_save_exact(&file).unwrap();
        state.mirror.acknowledge();
        let base = state.mirror.revision();
        run(&mut state, "D.objects.get('A').location.x=1.125;return 1;");
        run(
            &mut state,
            "D.objects.get('A').location.y=2;D.objects.get('B').scale=[2,3,4];return 1;",
        );
        let mut patch = state
            .mirror
            .delta()
            .expect("two transform commits are incremental");
        assert_eq!(patch.count(), 2);
        assert_eq!(patch.revision, base + 2);
        engine.file_open_copy(&file).unwrap();
        assert!(!patch.apply(engine, Some(base + 1)), "stale generation");
        engine
            .rna_set_f32_array("objects[\"B\"].scale", &[1., 1., 1.125])
            .unwrap();
        assert!(
            !patch.apply(engine, Some(base)),
            "unreported renderer drift"
        );
        assert_eq!(
            engine
                .rna_get_json("objects[\"A\"].location")
                .unwrap()
                .parse::<serde_json::Value>()
                .unwrap()[0]
                .as_f64(),
            Some(0.0),
            "a failed precondition must not partially apply"
        );
        engine.file_open_copy(&file).unwrap();
        assert!(patch.apply(engine, Some(base)));
        let got = run(
            &mut state,
            "return [D.objects.get('A').location.x,D.objects.get('A').location.y,D.objects.get('B').scale.z];",
        );
        assert_eq!(got["result"], json!([1.125, 2, 4]));
        state.mirror.acknowledge();
        run(
            &mut state,
            "D.objects.get('A').location.x=4;C.scene.render.film_transparent=true;return 1;",
        );
        assert!(
            state.mirror.delta().is_none(),
            "global change was not fenced"
        );
        state.mirror.acknowledge();
        run(&mut state, "D.objects.get('A')['marker']=42;return 1;");
        assert!(
            state.mirror.delta().is_none(),
            "custom property is not a transform"
        );
    });
}

#[test]
fn a_bake_returns_dirty_pixels_by_image_id() {
    shared_engine(|engine| {
        let mut state = SessionState::new("bake-transfer");
        let registry = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut cfg = BaConfig::default();
        let dir = state.scratch_dir.join("pixels");
        let mut run = |code: &str| {
            registry
                .dispatch(
                    "script.run",
                    &json!({"code":code}),
                    engine,
                    &mut state,
                    &mut cfg,
                    &specs,
                )
                .unwrap()
        };
        engine.file_reset(320, 180, 4, 24).unwrap();
        run(
            "const i=D.images.new('Ink',2,2,{float_buffer:true});i.pixels[0]=0.375;return i.is_dirty;",
        );
        render_bake::capture_scoped(&dir).unwrap();
        run("D.images.get('Ink').pixels[0]=0.75;return true;");
        render_bake::restore_scoped(&dir).unwrap();
        assert_eq!(
            run("return D.images.get('Ink').pixels[0];")["result"],
            0.375
        );
    });
}
#[test]
fn warm_revisions_cover_local_shading_camera_modifier_and_coordinates() {
    shared_engine(|engine| {
        let mut state = SessionState::new("channels");
        let registry = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut cfg = BaConfig::default();
        let mut call = |s: &mut SessionState, name, params| {
            registry
                .dispatch(name, &params, engine, s, &mut cfg, &specs)
                .unwrap()
        };
        engine.file_reset(320, 180, 4, 24).unwrap();
        call(
            &mut state,
            "script.run",
            json!({"code":r#"
            bpy.ops.mesh.primitive_cube_add(); const o=C.active_object;
            o.name='Prop';o.data.name='Shape'; o.modifiers.new('Soft','BEVEL');
            const m=D.materials.new('Ink');m.use_nodes=true;o.data.materials.append(m);
            const c=D.objects.new('Cam',D.cameras.new('Lens')); C.scene.collection.objects.link(c); c.location=[0,0,8];C.scene.camera=c;
            return 1;
        "#}),
        );
        let file = state.scratch_dir.join("channels.blend");
        for (name, params) in [
            (
                "script.run",
                json!({"code":"D.materials.get('Ink').node_tree.nodes.get('Principled BSDF').inputs.get('Base Color').default_value=[0.125,0.5,1,1];return 1;"}),
            ),
            (
                "script.run",
                json!({"code":"D.objects.get('Prop').modifiers.get('Soft').width=0.15;return 1;"}),
            ),
            (
                "script.run",
                json!({"code":"D.cameras.get('Lens').lens=52;return 1;"}),
            ),
            (
                "camera.fit",
                json!({"objects":["Prop"],"fill":0.66,"apply":true}),
            ),
            (
                "script.run",
                json!({"code":"const m=D.meshes.get('Shape');const p=new Float32Array(24); m.vertices.foreach_get('co',p); p[1]=0.375;m.vertices.foreach_set('co',p);m.update();return 1;"}),
            ),
            (
                "script.run",
                json!({"code":"const m=D.meshes.get('Shape');const uv=m.uv_layers.get(0).data;const a=new Float32Array(uv.length*2);uv.foreach_get('uv',a);a[1]=0.8125;uv.foreach_set('uv',a);return 1;"}),
            ),
            (
                "mesh.bmesh_ops",
                json!({"object":"Prop","ops":[{"op":"scale_verts","scale":[1.,1.,0.85]}]}),
            ),
            (
                "mesh.bmesh_ops",
                json!({"object":"Prop","ops":[{"op":"smooth","iterations":2,"factor":0.4,"selection":{"verts":[0,3]}}]}),
            ),
            (
                "mesh.bmesh_ops",
                json!({"object":"Prop","ops":[{"op":"gaussian_deform","radius":2.0,"delta":0.3,"selection":{"verts":[1,4]}}]}),
            ),
            (
                "script.run",
                json!({"code":"D.objects.get('Prop').location.x=0.2;C.scene.frame_set(10);return 1;"}),
            ),
            (
                "script.run",
                json!({"code":"C.scene.frame_set(11);D.objects.get('Prop').location.z=0.125;return 1;"}),
            ),
            (
                "script.run",
                json!({"code":"C.scene.frame_set(24);return C.scene.frame_current;"}),
            ),
        ] {
            if name == "camera.fit" {
                engine.rna_set_f64("scene.frame_subframe", 0.25).unwrap();
            }
            if params["code"]
                .as_str()
                .is_some_and(|s| s.contains("frame_set"))
            {
                engine.rna_set_f64("scene.frame_subframe", 0.).unwrap();
            }
            engine.file_save_exact(&file).unwrap();
            state.mirror.acknowledge();
            let base = state.mirror.revision();
            let result = call(&mut state, name, params.clone());
            if name == "camera.fit" {
                assert_eq!(
                    engine
                        .rna_get_json("scene.frame_subframe")
                        .unwrap()
                        .parse::<f64>()
                        .unwrap(),
                    0.25
                );
            }
            let mut patch = state
                .mirror
                .delta()
                .unwrap_or_else(|| panic!("missed {name} {params}: {result}"));
            let mixed = params["code"]
                .as_str()
                .is_some_and(|s| s.contains("frame_set") && s.contains(".location."));
            assert_eq!(patch.count(), if mixed { 2 } else { 1 }, "{params}");
            let digest = || {
                ba_commands::blend_digest::digest_blend_ids(
                    &engine.file_save_exact_bytes(&file).unwrap(),
                )
                .unwrap()
            };
            let expected = digest();
            engine.file_open_copy(&file).unwrap();
            assert!(patch.apply(engine, Some(base)), "apply {params}");
            let diff = ba_commands::blend_digest::diff_id_digests(&expected, &digest());
            assert!(diff.is_empty(), "drift after {name} {params}: {diff:?}");
        }
    });
}
