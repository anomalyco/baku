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
        for s in [
            "bake wrote 0 texels",
            "Cube",
            "Map",
            "no UV texel centres covered",
        ] {
            assert!(err.message.contains(s), "{err:?}");
        }
    });
}

#[test]
fn black_transparent_and_identical_bakes_are_valid() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("valid-black");
        let mut config = BaConfig::default();
        let out = run(
            engine,
            &mut state,
            &mut config,
            r#"
            C.scene.render.engine="CYCLES";C.scene.cycles.samples=1;
            bpy.ops.mesh.primitive_plane_add();
            const ob=C.active_object;
            for(const name of ["Surface","Unused"]){
                const m=D.materials.new(name);m.use_nodes=true;ob.data.materials.append(m);
                const nt=m.node_tree,n=nt.nodes.new("ShaderNodeTexImage");
                n.image=D.images.new(name,8,8,{alpha:true,float_buffer:true});
                nt.nodes.active=n;n.select=true;
            }
            const bake=()=>bpy.ops.object.bake({type:"EMIT",use_clear:false});
            const a=bake(),b=bake();
            const nt=D.materials["Surface"].node_tree;
            const t=nt.nodes.new("ShaderNodeBsdfTransparent");
            nt.links.new(t.outputs[0],nt.nodes.get("Material Output").inputs["Surface"]);
            const n=nt.nodes.get("Image Texture");nt.nodes.active=n;n.select=true;
            return [a,b,bake(),bake()];
        "#,
        );
        assert_eq!(
            out["result"],
            json!([["FINISHED"], ["FINISHED"], ["FINISHED"], ["FINISHED"]])
        );
    });
}

#[test]
fn empty_normal_and_external_bakes_cannot_pass_by_clearing() {
    shared_engine(|engine| {
        for mode in ["INTERNAL", "EXTERNAL"] {
            engine.file_reset(64, 64, 1, 24).unwrap();
            let mut state = SessionState::new("empty-normal");
            let mut config = BaConfig::default();
            let err = HandlerRegistry::new()
                .dispatch(
                    "script.run",
                    &json!({"params":{"mode":mode},"code":r#"
                C.scene.render.engine="CYCLES";C.scene.cycles.samples=1;
                bpy.ops.mesh.primitive_plane_add();
                const ob=C.active_object;ob.name="Uncovered";
                for(const l of ob.data.uv_layers.active.uv)l.vector=[0.001,0.001];
                const m=D.materials.new("M");m.use_nodes=true;ob.data.materials.append(m);
                const n=m.node_tree.nodes.new("ShaderNodeTexImage");
                n.image=D.images.new("Tangent",8,8,{alpha:false,float_buffer:true});
                m.node_tree.nodes.active=n;
                return bpy.ops.object.bake({type:"NORMAL",use_clear:true,save_mode:params.mode});
            "#}),
                    engine,
                    &mut state,
                    &mut config,
                    &SpecRegistry::load_all(),
                )
                .unwrap_err();
            assert!(
                err.message.contains("0 texels")
                    && err.message.contains("Tangent")
                    && err.message.contains("Uncovered"),
                "{err:?}"
            );
        }
    });
}

#[test]
fn failed_script_restores_scaled_buffer_before_pixels() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("resize-rollback");
        let mut config = BaConfig::default();
        run(
            engine,
            &mut state,
            &mut config,
            "const im=D.images.new('Map',2,4,{float_buffer:true}); im.scale(4,2);im.pixels[0]=2.5;",
        );
        HandlerRegistry::new().dispatch("script.run",&json!({"code":"const im=D.images['Map']; im.scale(8,8);im.pixels[0]=0;throw Error('undo');"}),engine,&mut state,&mut config,&SpecRegistry::load_all()).unwrap_err();
        assert_eq!(
            run(
                engine,
                &mut state,
                &mut config,
                "const im=D.images['Map'];return [im.size[0],im.size[1],im.pixels[0]];"
            )["result"],
            json!([4, 2, 2.5])
        );
    });
}

#[test]
fn poll_flushes_links_and_shared_atlas_checks_each_object() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("shared-bake");
        let mut config = BaConfig::default();
        let out = run(
            engine,
            &mut state,
            &mut config,
            r#"
            C.scene.render.engine="CYCLES"; C.scene.cycles.samples=1;
            bpy.ops.mesh.primitive_plane_add();
            const first=C.active_object;
            first.name="Covered";
            const m=D.materials.new("M");m.use_nodes=true;first.data.materials.append(m);
            const n=m.node_tree.nodes.new("ShaderNodeTexImage");n.image=D.images.new("Atlas",8,8);
            m.node_tree.nodes.active=n;
            const second=D.objects.new("Empty",first.data.copy());
            C.scene.collection.objects.link(second);
            for(const loop of second.data.uv_layers.active.uv)loop.vector=[2,2];
            bpy.ops.object.bake.poll();
            return C.view_layer.objects.get("Empty")!==null;
        "#,
        );
        assert_eq!(out["result"], true);
        let err = render_bake::validate_op(
            engine,
            "object.bake",
            &json!({"type":"NORMAL"}),
            &json!({"active_object":"Covered","selected_objects":["Covered","Empty"]}),
        )
        .unwrap_err();
        assert!(
            err.message.contains("Atlas") && err.message.contains("Empty"),
            "{err:?}"
        );
    });
}

#[test]
fn active_group_and_texture_flag_win_over_first_texture() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("group-bake");
        let mut config = BaConfig::default();
        let out = run(
            engine,
            &mut state,
            &mut config,
            r#"
            C.scene.render.engine="CYCLES"; C.scene.cycles.samples=1;
            bpy.ops.mesh.primitive_plane_add();
            const m=D.materials.new("M");m.use_nodes=true;C.active_object.data.materials.append(m);
            const nt=m.node_tree, a=nt.nodes.new("ShaderNodeTexImage");
            a.image=D.images.new("Wrong",8,8);a.show_texture=false;
            const group=nt.nodes.new("ShaderNodeGroup");
            group.node_tree=D.node_groups.new("Nested","ShaderNodeTree");
            const nodes=group.node_tree.nodes;
            const first=nodes.new("ShaderNodeTexImage");first.image=a.image;
            const target=nodes.new("ShaderNodeTexImage");target.image=D.images.new("Right",8,8);
            nodes.active=nodes.new("ShaderNodeValue");
            target.show_texture=true;target.select=true;first.show_texture=false;
            nt.nodes.active=group;
            const status=bpy.ops.object.bake({type:"NORMAL"});
            return [status,a.image.is_dirty,target.image.is_dirty];
        "#,
        );
        assert_eq!(out["result"], json!([["FINISHED"], false, true]));
    });
}

#[test]
fn exact_worker_digest_includes_scene_routing() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("digest-bake");
        let mut config = BaConfig::default();
        let mut hashes = std::collections::HashSet::new();
        for code in [
            "for(const n of ['A','B']) C.scene.collection.objects.link(D.objects.new(n,D.cameras.new(n)));C.scene.camera=D.objects['A'];",
            "C.scene.frame_set(5);",
            "C.scene.frame_set(5,{subframe:0.25});",
            "C.scene.camera=D.objects['B'];",
        ] {
            run(engine, &mut state, &mut config, code);
            let bytes = engine
                .file_save_exact_bytes(state.scratch_dir.join("route.blend"))
                .unwrap();
            assert!(
                hashes.insert(ba_commands::blend_digest::worker_digest(&bytes).unwrap()),
                "missing routing change: {code}"
            );
        }
    });
}

#[test]
fn clearing_respects_clamped_indices_and_preserves_unused_images() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("bake-clamp");
        let mut config = BaConfig::default();
        let out = run(
            engine,
            &mut state,
            &mut config,
            r#"
            C.scene.render.engine="CYCLES";C.scene.cycles.samples=1;
            bpy.ops.mesh.primitive_plane_add();
            const ob=C.active_object;
            for(const name of ["Unused","Last"]){
                const m=D.materials.new(name);m.use_nodes=true;ob.data.materials.append(m);
                const n=m.node_tree.nodes.new("ShaderNodeTexImage");
                n.image=D.images.new(name,8,8,{float_buffer:true});
                n.image.pixels[0]=.125;m.node_tree.nodes.active=n;
            }
            ob.data.polygons[0].material_index=9;
            const result=bpy.ops.object.bake({type:"NORMAL",use_clear:true});
            return [result,D.images["Unused"].pixels[0],D.images["Last"].pixels[2]];
        "#,
        );
        assert_eq!(out["result"][0], json!(["FINISHED"]));
        assert_eq!(out["result"][1], 0.125, "{out}");
        assert!(out["result"][2].as_f64().unwrap() > 0.99, "{out}");
    });
}

#[test]
fn missed_projection_is_not_a_valid_black_bake() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("projection-mask");
        let mut config = BaConfig::default();
        let result = run(
            engine,
            &mut state,
            &mut config,
            r#"
            C.scene.render.engine="CYCLES"; C.scene.cycles.samples=1;
            bpy.ops.mesh.primitive_plane_add({location:[0,0,-.1]});
            const source=C.active_object;source.name="High";
            bpy.ops.mesh.primitive_plane_add();
            const ob=C.active_object;ob.name="Low";source.select_set(true);
            const m=D.materials.new("M");m.use_nodes=true;ob.data.materials.append(m);
            const n=m.node_tree.nodes.new("ShaderNodeTexImage");
            n.image=D.images.new("Projected",8,8,{float_buffer:true,alpha:true});
            m.node_tree.nodes.active=n;
            return bpy.ops.object.bake({type:"EMIT",use_clear:true,use_selected_to_active:true,max_ray_distance:1});
        "#,
        );
        assert_eq!(result["result"], json!(["FINISHED"]));
        for pass in ["EMIT", "NORMAL"] {
            let err=HandlerRegistry::new().dispatch("script.run",&json!({"params":{"pass":pass},"code":r#"
                D.objects["High"].location=[4,0,-.1];
                return bpy.ops.object.bake({type:params.pass,use_clear:true,use_selected_to_active:true,max_ray_distance:1});
            "#}),engine,&mut state,&mut config,&SpecRegistry::load_all()).unwrap_err();
            assert!(
                err.message.contains("0 texels")
                    && err.message.contains("Projected")
                    && err.message.contains("Low"),
                "{err:?}"
            );
        }
    });
}

#[test]
fn render_only_uv_warp_uses_render_coverage() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("render-uv-warp");
        let mut config = BaConfig::default();
        let err = HandlerRegistry::new()
            .dispatch(
                "script.run",
                &json!({"code":r#"
            C.scene.render.engine="CYCLES";C.scene.cycles.samples=1;
            bpy.ops.mesh.primitive_plane_add();
            const ob=C.active_object;
            const m=D.materials.new("M");m.use_nodes=true;ob.data.materials.append(m);
            const n=m.node_tree.nodes.new("ShaderNodeTexImage");
            n.image=D.images.new("Warped",8,8,{float_buffer:true});m.node_tree.nodes.active=n;
            const warp=ob.modifiers.new("RenderWarp","UV_WARP");
            warp.offset=[4,4];warp.show_viewport=false;warp.show_render=true;
            return bpy.ops.object.bake({type:"NORMAL",use_clear:true});
        "#}),
                engine,
                &mut state,
                &mut config,
                &SpecRegistry::load_all(),
            )
            .unwrap_err();
        assert!(
            err.message.contains("0 texels")
                && err.message.contains("RenderWarp")
                && err.message.contains("Warped"),
            "{err:?}"
        );
    });
}

#[test]
fn replica_detects_authored_curve_changes_with_real_or_fake_users() {
    shared_engine(|engine| {
        for fake in [false, true] {
            engine.file_reset(64, 64, 1, 24).unwrap();
            let mut state = SessionState::new("curve-digest");
            let mut cfg = BaConfig::default();
            run(
                engine,
                &mut state,
                &mut cfg,
                if fake {
                    "const cu=D.curves.new('Guard','FONT'); cu.use_fake_user=true;cu.body='Before';"
                } else {
                    "bpy.ops.object.text_add();C.object.data.name='Guard';C.object.data.body='Before';"
                },
            );
            let save = || {
                engine
                    .file_save_exact_bytes(std::env::temp_dir().join("curve-guard.blend"))
                    .unwrap()
            };
            let before = save();
            run(
                engine,
                &mut state,
                &mut cfg,
                "D.curves['Guard'].body='After';",
            );
            let after = save();
            use ba_commands::blend_digest::{first_render_difference, worker_digest};
            assert_ne!(
                worker_digest(&before).unwrap(),
                worker_digest(&after).unwrap()
            );
            assert_eq!(
                first_render_difference(&before, &after)
                    .unwrap()
                    .unwrap()
                    .name,
                "Guard"
            );
        }
    });
}
