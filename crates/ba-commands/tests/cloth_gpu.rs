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

#[test]
#[ignore = "requires libbaku and a compute adapter"]
fn animated_palette_and_mixed_collider_stacks() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let engine = BlenderEngine::init_default(false).unwrap();
    engine.file_reset(320, 180, 4, 24).unwrap();
    let mut ctx = CommandContext {
        engine: &engine,
        config: &mut BaConfig::default(),
        state: &mut SessionState::new("cloth-animated-palette"),
        registry: &SpecRegistry::load_all(),
        registered_commands: &HandlerRegistry::new().names(),
    };
    ctx.config.gpu = ba_protocol::GpuMode::On;
    ba_commands::handlers::gpu::renderer_state(json!({"enabled":true,"backend":"lazy"}), None);
    let js = |ctx: &mut CommandContext<'_>, code: &str| {
        script::handle_run(ctx, &json!({"code":code,"atomic":false})).unwrap()["result"].clone()
    };
    js(
        &mut ctx,
        r#"
const s=C.scene;
s.frame_start=1; s.frame_end=8;
function sheet(name,z){
    const d=D.meshes.new(name),o=D.objects.new(name,d);
    d.from_pydata([[-1,-1,z],[1,-1,z],[1,1,z],[-1,1,z]],[],[[0,1,2,3]]);
    d.update();s.collection.objects.link(o);return o;
}
const arm=D.armatures.new('Skeleton'),rig=D.objects.new('Skeleton',arm);
s.collection.objects.link(rig);
C.view_layer.objects.active=rig;rig.select_set(true);
await bpy.ops.object.mode_set({mode:'EDIT'},{object:rig});
const b=arm.edit_bones.new('lift');b.head=[0,0,0];b.tail=[0,1,0];
await bpy.ops.object.mode_set({mode:'OBJECT'},{object:rig});
const bone=rig.pose.bones.get('lift');
for(const frame of [1,8]){bone.location=[0,0,(frame-1)*0.004];bone.keyframe_insert('location',{frame});}
const floor=sheet("Floor",0);
floor.vertex_groups.new({name:"lift"}).add([0,1,2,3],1,"REPLACE");
const skin=floor.modifiers.new("Skin","ARMATURE");skin.object=rig;skin.use_deform_preserve_volume=false;
floor.modifiers.new("Collider","COLLISION");
const cloth=sheet("Sheet",0.05);cloth.scale=[0.15,0.15,1];
cloth.modifiers.new("Cloth","CLOTH");
const rigid=sheet("Board",-1);rigid.parent=rig;rigid.modifiers.new("Physics","COLLISION");
const deform=sheet("Driver",-2);deform.modifiers.new("Smooth","SMOOTH");deform.modifiers.new("Physics","COLLISION");
s.frame_set(3);
"#,
    );
    let receipt = bake::handle_physics(
        &mut ctx,
        &json!({"kind":"CLOTH","gpu_cloth":{"preset":"linen"}}),
    )
    .unwrap();
    let colliders = receipt["gpu_cloth"]["colliders"].as_array().unwrap();
    for (name, mode) in [
        ("Floor", "GPU_SKIN"),
        ("Board", "GPU_RIGID"),
        ("Driver", "EVALUATED"),
    ] {
        assert!(
            colliders
                .iter()
                .any(|c| c["object"] == name && c["sampling"] == mode),
            "{colliders:?}"
        );
    }
    let result = js(
        &mut ctx,
        r#"const f=C.scene.frame_current;C.scene.frame_set(8);return [f,D.objects.Floor.modifiers.Skin.show_viewport,D.objects.Board.modifiers.Physics.show_viewport,bulk.mesh_read({object:"Sheet"}).positions[2],bulk.mesh_read({object:"Floor"}).positions[2]]"#,
    );
    assert_eq!(result[0], 3);
    assert_eq!(result[1], true);
    assert_eq!(result[2], true);
    let height = result[4].as_f64().unwrap();
    assert!(
        height > 0.02 && result[3].as_f64().unwrap() > height,
        "{result}"
    );
}
