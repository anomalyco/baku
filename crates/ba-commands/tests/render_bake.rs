//! An isolated bake may only return pixels that live in the author's image
//! buffers. These run on the real CPU engine and fail before the fix: a scene's
//! bake target is implicit, and a dirty UDIM is silently truncated by capture.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState, render_bake};
use ba_protocol::{BaConfig, ErrorCode};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

fn run(
    engine: &BlenderEngine,
    state: &mut SessionState,
    config: &mut BaConfig,
    code: &str,
) -> Value {
    HandlerRegistry::new()
        .dispatch(
            "script.run",
            &json!({"code": code}),
            engine,
            state,
            config,
            &SpecRegistry::load_all(),
        )
        .unwrap_or_else(|error| panic!("script.run failed: {error:?}"))
}

#[test]
fn effective_bake_settings_are_checked_before_dispatch() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        // The default scene asks for an in-place image texture bake.
        render_bake::validate(engine, &json!({"type": "AO"})).unwrap();

        // bake_set_props copies an unset operator setting from the scene, so a
        // scene-level target decides where Blender writes.
        engine
            .rna_set_str("scene.render.bake.target", "VERTEX_COLORS")
            .unwrap();
        let error = render_bake::validate(engine, &json!({"type": "AO"})).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert!(error.message.contains("VERTEX_COLORS"), "{}", error.message);
        assert_eq!(
            error
                .details
                .as_ref()
                .and_then(|details| details["set_by"].as_str()),
            Some("scene.render.bake.target")
        );

        // An explicit target is already set, so Blender keeps it instead.
        render_bake::validate(engine, &json!({"type": "AO", "target": "IMAGE_TEXTURES"})).unwrap();
        let error = render_bake::validate(engine, &json!({"target": "VERTEX_COLORS"})).unwrap_err();
        assert_eq!(
            error
                .details
                .as_ref()
                .and_then(|details| details["set_by"].as_str()),
            Some("target")
        );

        // External save writes beside the scene, which the worker cannot carry
        // back to the author's image datablocks.
        engine
            .rna_set_str("scene.render.bake.target", "IMAGE_TEXTURES")
            .unwrap();
        engine
            .rna_set_str("scene.render.bake.save_mode", "EXTERNAL")
            .unwrap();
        let error = render_bake::validate(engine, &json!({"type": "AO"})).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert!(error.message.contains("EXTERNAL"), "{}", error.message);
        render_bake::validate(engine, &json!({"type": "AO", "save_mode": "INTERNAL"})).unwrap();
        engine
            .rna_set_str("scene.render.bake.save_mode", "INTERNAL")
            .unwrap();

        // execute() validates before it reaches the operator, so nothing bakes.
        engine
            .rna_set_str("scene.render.bake.target", "VERTEX_COLORS")
            .unwrap();
        // object.bake_image has no target of its own; the scene's bake target
        // does not apply to it.
        render_bake::validate_op(engine, "object.bake_image", &json!({}), &json!({})).unwrap();
        let error = render_bake::execute(engine, "object.bake", &json!({"type": "AO"}), &json!({}))
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);

        // Only the two bake operators may transfer pixels.
        let error =
            render_bake::validate_op(engine, "render.render", &json!({}), &json!({})).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
    });
}

#[test]
fn a_dirty_tiled_image_is_refused_by_capture() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("bake-udim-capture");
        let mut config = BaConfig::default();
        let dir = state.scratch_dir.join("pixels");

        // A real tiled (UDIM) image with one dirty tile. Image.pixels exposes
        // that tile only, so a capture would silently drop the rest.
        let out = run(
            engine,
            &mut state,
            &mut config,
            "bpy.ops.image.new({name: 'UDIM', width: 4, height: 4, tiled: true});\n\
             const image = D.images.get('UDIM');\n\
             image.pixels[0] = 0.5;\n\
             return [image.source, image.is_dirty, image.pixels.length];",
        );
        assert_eq!(out["result"][0], json!("TILED"));
        assert_eq!(out["result"][1], json!(true));

        let error = render_bake::capture_scoped(&dir).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert!(error.message.contains("UDIM"), "{}", error.message);
        assert!(error.message.contains("tiled"), "{}", error.message);
        assert!(
            !dir.join("images.json").exists(),
            "a refused capture must not leave a manifest"
        );
    });
}

#[test]
fn a_bake_into_a_tiled_image_is_refused_before_dispatch() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("bake-udim-target");
        let mut config = BaConfig::default();

        // The active image texture node of the baked object's material is a
        // UDIM: the bake would write tiles that cannot cross the worker.
        run(
            engine,
            &mut state,
            &mut config,
            "bpy.ops.mesh.primitive_cube_add();\n\
             const box = C.active_object;\n\
             bpy.ops.image.new({name: 'UDIM', width: 4, height: 4, tiled: true});\n\
             const material = D.materials.new('Bake');\n\
             material.use_nodes = true;\n\
             const node = material.node_tree.nodes.new('ShaderNodeTexImage');\n\
             node.image = D.images.get('UDIM');\n\
             material.node_tree.nodes.active = node;\n\
             node.select = true;\n\
             box.data.materials.append(material);\n\
             return box.name;",
        );

        let error = render_bake::validate(engine, &json!({"type": "AO"})).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert!(error.message.contains("UDIM"), "{}", error.message);
        assert!(error.message.contains("tiled"), "{}", error.message);

        // object.bake_image writes the same image and is refused too, even
        // though the scene's bake target does not apply to it.
        let error = render_bake::validate_op(engine, "object.bake_image", &json!({}), &Value::Null)
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert!(error.message.contains("UDIM"), "{}", error.message);
    });
}

#[test]
fn a_context_override_decides_which_bake_targets_are_checked() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("bake-udim-override");
        let mut config = BaConfig::default();

        // A clean bake target on the selected object, and a UDIM target on an
        // object the operator only reaches through a context override.
        run(
            engine,
            &mut state,
            &mut config,
            "bpy.ops.mesh.primitive_cube_add();\n\
             const clean = C.active_object; clean.name = 'Clean';\n\
             const atlas = D.images.new('Atlas', 2, 2);\n\
             const cleanMaterial = D.materials.new('CleanMat'); cleanMaterial.use_nodes = true;\n\
             const cleanNode = cleanMaterial.node_tree.nodes.new('ShaderNodeTexImage');\n\
             cleanNode.image = atlas;\n\
             cleanMaterial.node_tree.nodes.active = cleanNode;\n\
             cleanNode.select = true;\n\
             clean.data.materials.append(cleanMaterial);\n\
             bpy.ops.mesh.primitive_cube_add();\n\
             const udimObject = C.active_object; udimObject.name = 'Udims';\n\
             bpy.ops.image.new({name: 'UDIM', width: 4, height: 4, tiled: true});\n\
             const udimMaterial = D.materials.new('UdimMat'); udimMaterial.use_nodes = true;\n\
             const udimNode = udimMaterial.node_tree.nodes.new('ShaderNodeTexImage');\n\
             udimNode.image = D.images.get('UDIM');\n\
             udimMaterial.node_tree.nodes.active = udimNode;\n\
             udimNode.select = true;\n\
             udimObject.data.materials.append(udimMaterial);\n\
             for (const object of D.objects) { object.select_set(false); }\n\
             clean.select_set(true);\n\
             C.view_layer.objects.active = clean;\n\
             return [clean.name, udimObject.name];",
        );

        // The selection holds only the clean target.
        render_bake::validate(engine, &json!({"type": "AO"})).unwrap();

        let error = render_bake::validate_op(
            engine,
            "object.bake",
            &json!({"type": "AO"}),
            &json!({"active_object": "Udims"}),
        )
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert!(error.message.contains("UDIM"), "{}", error.message);

        let error = render_bake::validate_op(
            engine,
            "object.bake",
            &json!({"type": "AO"}),
            &json!({"selected_objects": ["Udims"]}),
        )
        .unwrap_err();
        assert_eq_udim(&error);

        render_bake::validate_op(
            engine,
            "object.bake",
            &json!({"type": "AO"}),
            &json!({"selected_objects": ["Clean"]}),
        )
        .unwrap();
    });
}

fn assert_eq_udim(error: &ba_protocol::CommandError) {
    assert_eq!(error.code, ErrorCode::InvalidState);
    assert!(error.message.contains("UDIM"), "{}", error.message);
}

#[test]
fn clear_without_uv_coverage_names_the_image_and_object() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("test-empty-bake");
        let mut config = BaConfig::default();
        let code = r#"
        C.scene.render.engine="CYCLES"; C.scene.cycles.samples=1;
        bpy.ops.mesh.primitive_plane_add();
        const ob=C.active_object; ob.name="Wall";
        const uv=ob.data.uv_layers.active.uv;
        for(let i=0;i<4;i++)uv[i].vector=[2,2];
        const m=D.materials.new("M"); m.use_nodes=true; ob.data.materials.append(m);
        const n=m.node_tree.nodes.new("ShaderNodeTexImage");
        const img=D.images.new("Lightmap",8,8,{float_buffer:true,alpha:true});
        img.pixels[0]=1; n.image=img; m.node_tree.nodes.active=n;
        return bpy.ops.object.bake({type:"EMIT",use_clear:true});
        "#;
        let err = HandlerRegistry::new()
            .dispatch(
                "script.run",
                &json!({"code":code}),
                engine,
                &mut state,
                &mut config,
                &SpecRegistry::load_all(),
            )
            .unwrap_err();
        for s in ["bake wrote 0 texels", "Wall", "Lightmap"] {
            assert!(err.message.contains(s), "{err:?}");
        }
    });
}

#[test]
fn multires_bake_image_requires_new_texels_even_on_a_dirty_target() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("test-multires-texels");
        let mut config = BaConfig::default();
        let out = run(
            engine,
            &mut state,
            &mut config,
            r#"
            const sc=C.scene;
            sc.render.engine="CYCLES"; sc.cycles.samples=1;
            sc.render.bake.use_multires=true;
            bpy.ops.mesh.primitive_cube_add();
            const ob=C.active_object;
            const mod=ob.modifiers.new("Sub","MULTIRES");
            bpy.ops.object.multires_subdivide({modifier:"Sub"});
            mod.levels=0;
            const m=D.materials.new("Ink"); m.use_nodes=true; ob.data.materials.append(m);
            const n=m.node_tree.nodes.new("ShaderNodeTexImage");
            n.image=D.images.new("Map",16,16,{float_buffer:true,alpha:true});
            m.node_tree.nodes.active=n;
            const status=bpy.ops.object.bake_image();
            return [status,n.image.is_dirty];
        "#,
        );
        assert_eq!(out["result"], json!([["FINISHED"], true]));
        let err = HandlerRegistry::new()
            .dispatch(
                "script.run",
                &json!({"code":r#"
            C.scene.render.bake.use_clear=false;
            for(const loop of C.active_object.data.uv_layers.active.uv) loop.vector=[2,2];
            return bpy.ops.object.bake_image();
        "#}),
                engine,
                &mut state,
                &mut config,
                &SpecRegistry::load_all(),
            )
            .unwrap_err();
        for s in ["bake wrote 0 texels", "Cube", "Map", "unchanged pixels"] {
            assert!(err.message.contains(s), "{err:?}");
        }
    });
}
