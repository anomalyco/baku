use ba_commands::{
    CommandContext, HandlerRegistry, SessionState,
    handlers::{bake, script},
};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::json;

#[test]
#[ignore = "requires libbaku and a compute adapter"]
fn layered_keys_survive_reopen() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let engine = BlenderEngine::init_default(false).unwrap();
    engine.file_reset(320, 180, 4, 24).unwrap();
    let mut ctx = CommandContext {
        engine: &engine,
        config: &mut BaConfig::default(),
        state: &mut SessionState::new("cloth-keys"),
        registry: &SpecRegistry::load_all(),
        registered_commands: &HandlerRegistry::new().names(),
    };
    let js = |ctx: &mut CommandContext<'_>, code: &str| {
        script::handle_run(ctx, &json!({"code":code,"atomic":false})).unwrap()["result"].clone()
    };
    let setup = r#"
    C.scene.frame_start=1; C.scene.frame_end=8;
    for(const [name,z] of [["Outer",0.04],["Inner",0.02]]){
        const d=D.meshes.new(name);
        d.from_pydata([[0,0,z],[.1,0,z],[0,.1,z],[.1,.1,z]],[],[[0,1,3,2]]);
        d.update();
        const ob=D.objects.new(name,d);C.scene.collection.objects.link(ob);
        ob.vertex_groups.new({name:"Pin"}).add([0,1],1,"REPLACE");
        ob.modifiers.new("Hold","CLOTH").settings.vertex_group_mass="Pin";
    }
    C.scene.frame_set(3);return ba.cloth.presets().length;"#;
    assert_eq!(js(&mut ctx, setup), 7);
    // Model the daemon's lazy renderer: the Blender author itself is CPU
    // only. The solver still runs on an actual compute device.
    ba_commands::handlers::gpu::renderer_state(json!({"enabled":true,"backend":"lazy"}), None);
    ctx.config.gpu = ba_protocol::GpuMode::Off;
    let automatic = json!({"kind":"CLOTH","objects":["Inner"],"frame_end":3});
    let off = bake::handle_physics(&mut ctx, &automatic).unwrap();
    assert_eq!(off["solver_used"], "BLENDER");
    assert!(
        off["fallback_reason"]
            .as_str()
            .unwrap()
            .contains("disabled")
    );
    assert!(bake::handle_physics(&mut ctx, &json!({"kind":"CLOTH","solver":"GPU"})).is_err());
    ctx.config.gpu = ba_protocol::GpuMode::On;
    js(
        &mut ctx,
        "D.objects.Inner.modifiers.Hold.settings.use_pressure=true;",
    );
    let native = bake::handle_physics(&mut ctx, &automatic).unwrap();
    assert_eq!(native["solver_used"], "BLENDER");
    assert!(
        native["fallback_reason"]
            .as_str()
            .unwrap()
            .contains("pressure")
    );
    assert!(bake::handle_physics(&mut ctx, &json!({"kind":"CLOTH","solver":"GPU"})).is_err());
    js(
        &mut ctx,
        "D.objects.Inner.modifiers.Hold.settings.use_pressure=false;",
    );
    let automatic_result = bake::handle_physics(&mut ctx, &automatic).unwrap();
    assert_eq!(automatic_result["solver_used"], "GPU");
    engine.file_reset(320, 180, 4, 24).unwrap();
    assert_eq!(js(&mut ctx, setup), 7);
    let params = json!({"kind":"CLOTH","solver":"GPU","objects":["Inner","Outer"],"gpu_cloth":{"budget_mb":0}});
    assert!(bake::handle_physics(&mut ctx, &params).is_err());
    assert_eq!(
        js(
            &mut ctx,
            "return [C.scene.frame_current,D.objects.Inner.modifiers.Hold.show_viewport]"
        ),
        json!([3, true])
    );
    let receipt = js(
        &mut ctx,
        r#"return ba.cloth.solve({objects:["Inner","Outer"],frames:8,preset:"linen"})"#,
    );
    assert_eq!(receipt["baked"][0]["object"], "Inner");
    assert_eq!(receipt["total_frames"], 16);
    let probe = r#"return [8,1,4,3].map(f=>{C.scene.frame_set(f);return ["Inner","Outer"].map(object=>Array.from(bulk.mesh_read({object}).positions))})"#;
    let before = js(&mut ctx, probe);
    assert_ne!(before[0], before[1]);
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("cloth.blend");
    engine.file_save(&path, false, false).unwrap();
    engine.file_reset(320, 180, 4, 24).unwrap();
    engine.file_open(&path).unwrap();
    assert_eq!(js(&mut ctx, probe), before);
}
