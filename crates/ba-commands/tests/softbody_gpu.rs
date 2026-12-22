use ba_commands::{
    CommandContext, HandlerRegistry, SessionState,
    handlers::script,
};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
fn bake_physics(ctx: &mut CommandContext<'_>, params: &serde_json::Value) -> Result<serde_json::Value, ba_protocol::CommandError> {
    HandlerRegistry::shared().handler("bake.physics").unwrap()(ctx, params)
}

use serde_json::json;
use std::time::Instant;

#[test]
#[ignore = "requires a compute adapter"]
fn layered_softbody_keys_survive_reopen() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut engine = NativeEngine::init_default(false).unwrap();
    engine.file_reset(320, 180, 4, 24).unwrap();
    let mut ctx = CommandContext {
        engine: &mut engine,
        config: &mut BaConfig::default(),
        state: &mut SessionState::new("softbody-keys"),
        registry: &SpecRegistry::load_all(),
        registered_commands: &HandlerRegistry::new().names(),
    };
    let js = |ctx: &mut CommandContext<'_>, code: &str| {
        script::handle_run(ctx, &json!({"code":code,"atomic":false})).unwrap()["result"].clone()
    };
    let setup = r#"
    C.scene.frame_start=1; C.scene.frame_end=8;
    function blob(name,x){
        const h=.08, d=D.meshes.new(name);
        d.from_pydata(
            [[-h,-h,-h],[h,-h,-h],[h,h,-h],[-h,h,-h],[-h,-h,h],[h,-h,h],[h,h,h],[-h,h,h]],[],
            [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);
        d.update();
        const ob=D.objects.new(name,d); C.scene.collection.objects.link(ob);
        ob.location=[x,0,.4];
        const sb=ob.modifiers.new("Soft","SOFT_BODY").settings;
        sb.use_goal=false;
    }
    blob("Outer",.3); blob("Inner",-.3);
    C.scene.frame_set(3);
    return ba.softbody.presets().map(p=>p.name);"#;
    assert_eq!(
        js(&mut ctx, setup),
        json!([
            "flesh",
            "muscle",
            "cushion_foam",
            "silicone_rubber",
            "jelly",
            "firm_rubber"
        ])
    );
    // Model the daemon's lazy renderer: the Blender author itself is CPU
    // only. The solver still runs on an actual compute device.
    ba_commands::handlers::gpu::renderer_state(json!({"enabled":true,"backend":"lazy"}), None);
    ctx.config.gpu = ba_protocol::GpuMode::Off;
    let automatic = json!({
        "kind":"SOFT_BODY",
        "objects":["Inner"],
        "frame_end":3,
        "gpu_softbody":{"resolution":4}
    });
    let off = bake_physics(&mut ctx, &automatic).unwrap();
    assert_eq!(off["solver_used"], "BLENDER");
    assert!(
        off["fallback_reason"]
            .as_str()
            .unwrap()
            .contains("disabled")
    );
    assert!(bake_physics(&mut ctx, &json!({"kind":"SOFT_BODY","solver":"GPU"})).is_err());
    ctx.config.gpu = ba_protocol::GpuMode::On;
    js(
        &mut ctx,
        "D.objects.Inner.modifiers.Soft.settings.use_self_collision=true;",
    );
    let native = bake_physics(&mut ctx, &automatic).unwrap();
    assert_eq!(native["solver_used"], "BLENDER");
    assert!(
        native["fallback_reason"]
            .as_str()
            .unwrap()
            .contains("self_collision")
    );
    assert!(bake_physics(&mut ctx, &json!({"kind":"SOFT_BODY","solver":"GPU"})).is_err());
    js(
        &mut ctx,
        "D.objects.Inner.modifiers.Soft.settings.use_self_collision=false;",
    );
    // An edge-only rope is a valid Blender soft body but has no volume.
    js(
        &mut ctx,
        r#"
        const d=D.meshes.new("Rope");
        d.from_pydata([[0,0,0],[0,0,1]],[[0,1]],[]);
        d.update();
        const o=D.objects.new("Rope",d);C.scene.collection.objects.link(o);
        o.modifiers.new("Soft","SOFT_BODY").settings.use_goal=false;
    "#,
    );
    let rope = bake_physics(
        &mut ctx,
        &json!({"kind":"SOFT_BODY","objects":["Rope"],"frame_end":3}),
    )
    .unwrap();
    assert_eq!(rope["solver_used"], "BLENDER");
    assert!(
        rope["fallback_reason"]
            .as_str()
            .unwrap()
            .contains("surface mesh")
    );
    js(
        &mut ctx,
        "D.objects.Inner.modifiers.Soft.settings.friction=40;",
    );
    let automatic_result = bake_physics(&mut ctx, &automatic).unwrap();
    assert_eq!(automatic_result["solver_used"], "GPU");
    ctx.engine.file_reset(320, 180, 4, 24).unwrap();
    assert_eq!(js(&mut ctx, setup).as_array().unwrap().len(), 6);
    let params = json!({
        "kind":"SOFT_BODY",
        "solver":"GPU",
        "objects":["Inner","Outer"],
        "gpu_softbody":{"resolution":4,"budget_mb":0}
    });
    assert!(bake_physics(&mut ctx, &params).is_err());
    assert_eq!(
        js(
            &mut ctx,
            "return [C.scene.frame_current,D.objects.Inner.modifiers.Soft.show_viewport]"
        ),
        json!([3, true])
    );
    let receipt = js(
        &mut ctx,
        r#"return ba.softbody.solve({objects:["Inner","Outer"],frames:8,preset:"jelly",solver:"GPU",resolution:4})"#,
    );
    assert_eq!(receipt["baked"][0]["object"], "Inner");
    assert_eq!(receipt["total_frames"], 16);
    assert_eq!(receipt["solver_used"], "GPU");
    let probe = r#"return [8,1,4,3].map(f=>{C.scene.frame_set(f);return ["Inner","Outer"].map(object=>Array.from(bulk.mesh_read({object}).positions))})"#;
    let before = js(&mut ctx, probe);
    assert_ne!(before[0], before[1]);
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("softbody.blend");
    ctx.engine.file_save(&path, false, false).unwrap();
    ctx.engine.file_reset(320, 180, 4, 24).unwrap();
    ctx.engine.file_open(&path).unwrap();
    assert_eq!(js(&mut ctx, probe), before);

    // A modifier inherited from a library is not a removable playback
    // target. Refuse it before touching its flags, even on an override.
    ctx.engine.file_reset(320, 180, 4, 24).unwrap();
    js(&mut ctx, setup);
    let master = tmp.path().join("source.blend");
    ctx.engine.file_save(&master, false, false).unwrap();
    for make_override in [false, true] {
        ctx.engine.file_reset(320, 180, 4, 24).unwrap();
        js(
            &mut ctx,
            &format!(
                r#"
            const o=D.libraries.load({:?},{{objects:['Inner'],link:true,override:{make_override}}}).objects[0];
            if(!{make_override}) C.scene.collection.objects.link(o);
        "#,
                master.to_string_lossy()
            ),
        );
        let mut request = automatic.clone();
        request["solver"] = json!("GPU");
        let err = bake_physics(&mut ctx, &request).unwrap_err();
        assert!(err.message.contains("shot SOFT_BODY"), "{err:?}");
        assert_eq!(
            js(
                &mut ctx,
                "return C.scene.objects.get('Inner').modifiers[0].show_viewport"
            ),
            true
        );
    }
}

#[test]
#[ignore = "requires a compute adapter"]
fn animated_goals_follow_skin_targets() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut engine = NativeEngine::init_default(false).unwrap();
    engine.file_reset(320, 180, 4, 24).unwrap();
    let mut ctx = CommandContext {
        engine: &mut engine,
        config: &mut BaConfig::default(),
        state: &mut SessionState::new("softbody-animated-goals"),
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
s.frame_start=1; s.frame_end=8; s.use_gravity=false;
const arm=D.armatures.new('Skeleton'),rig=D.objects.new('Skeleton',arm);
s.collection.objects.link(rig);
C.view_layer.objects.active=rig;rig.select_set(true);
await bpy.ops.object.mode_set({mode:'EDIT'},{object:rig});
const b=arm.edit_bones.new('lift');b.head=[0,0,0];b.tail=[0,1,0];
await bpy.ops.object.mode_set({mode:'OBJECT'},{object:rig});
const bone=rig.pose.bones.get('lift');
for(const frame of [1,8]){bone.location=[0,0,(frame-1)*0.01];bone.keyframe_insert('location',{frame});}
const h=.08, d=D.meshes.new('Blob');
d.from_pydata(
    [[-h,-h,-h],[h,-h,-h],[h,h,-h],[-h,h,-h],[-h,-h,h],[h,-h,h],[h,h,h],[-h,h,h]],[],
    [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);
d.update();
const blob=D.objects.new('Blob',d);s.collection.objects.link(blob);
blob.location=[0,0,.35];
const lift=blob.vertex_groups.new({name:'lift'});
lift.add([4,5,6,7],1,'REPLACE');
const skin=blob.modifiers.new('Skin','ARMATURE');
skin.object=rig;skin.use_deform_preserve_volume=false;
const sb=blob.modifiers.new('Soft','SOFT_BODY').settings;
sb.use_goal=true;sb.vertex_group_goal='lift';
sb.goal_min=0;sb.goal_max=1;sb.goal_default=0;
sb.goal_spring=.95;sb.goal_friction=.65;sb.use_self_collision=false;
const floor=D.meshes.new('Floor');
floor.from_pydata(
    [[-h,-h,-h],[h,-h,-h],[h,h,-h],[-h,h,-h],[-h,-h,h],[h,-h,h],[h,h,h],[-h,h,h]],[],
    [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);
floor.update();
const fl=D.objects.new('Floor',floor);s.collection.objects.link(fl);
fl.scale=[20,20,.5];fl.location=[0,0,-.04];
fl.modifiers.new('Collision','COLLISION');
C.view_layer.update();fl.collision.thickness_outer=.003;
s.frame_set(3);
"#,
    );
    let receipt = bake_physics(
        &mut ctx,
        &json!({
            "kind":"SOFT_BODY",
            "solver":"GPU",
            "objects":["Blob"],
            "gpu_softbody":{"preset":"flesh","resolution":6}
        }),
    )
    .unwrap();
    assert_eq!(receipt["solver_used"], "GPU");
    assert_eq!(receipt["gpu_softbody"]["colliders"][0]["object"], "Floor");
    assert_eq!(
        receipt["gpu_softbody"]["colliders"][0]["sampling"],
        "GPU_RIGID"
    );
    let result = js(
        &mut ctx,
        r#"const f=C.scene.frame_current;C.scene.frame_set(1);
const a=Array.from(bulk.mesh_read({object:"Blob"}).positions);
C.scene.frame_set(8);
const b=Array.from(bulk.mesh_read({object:"Blob"}).positions);
return [f,D.objects.Floor.modifiers.Collision.show_viewport,a[14],b[14]]"#,
    );
    assert_eq!(result[0], 3);
    assert!(result[1].as_bool().unwrap());
    let before = result[2].as_f64().unwrap();
    let after = result[3].as_f64().unwrap();
    assert!(after > before + 0.05, "{result}");
}

#[test]
#[ignore = "real Blender CPU vs GPU soft-body benchmark; run explicitly with --ignored --nocapture"]
fn benchmark_subdivided_cube_cpu_and_gpu() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut engine = NativeEngine::init_default(false).unwrap();
    engine.file_reset(320, 180, 4, 24).unwrap();
    let mut ctx = CommandContext {
        engine: &mut engine,
        config: &mut BaConfig::default(),
        state: &mut SessionState::new("softbody-bench"),
        registry: &SpecRegistry::load_all(),
        registered_commands: &HandlerRegistry::new().names(),
    };
    ctx.config.gpu = ba_protocol::GpuMode::On;
    ba_commands::handlers::gpu::renderer_state(json!({"enabled":true,"backend":"lazy"}), None);
    let js = |ctx: &mut CommandContext<'_>, code: &str| {
        script::handle_run(ctx, &json!({"code":code,"atomic":false})).unwrap()["result"].clone()
    };
    let setup = r#"
const s=C.scene;
s.frame_start=1; s.frame_end=120;
const N=29, h=.15;
const pts=[], lookup=new Map(), faces=[];
function vert(i,j,k){
    const key=i+","+j+","+k;
    let v=lookup.get(key);
    if(v!==undefined) return v;
    v=pts.length; lookup.set(key,v);
    pts.push([(2*i/N-1)*h,(2*j/N-1)*h,(2*k/N-1)*h]);
    return v;
}
for(let a=0;a<N;a++) for(let b=0;b<N;b++){
    faces.push([vert(N,a,b),vert(N,a+1,b),vert(N,a+1,b+1),vert(N,a,b+1)]);
    faces.push([vert(0,a,b),vert(0,a,b+1),vert(0,a+1,b+1),vert(0,a+1,b)]);
    faces.push([vert(a,N,b),vert(a,N,b+1),vert(a+1,N,b+1),vert(a+1,N,b)]);
    faces.push([vert(a,0,b),vert(a+1,0,b),vert(a+1,0,b+1),vert(a,0,b+1)]);
    faces.push([vert(a,b,N),vert(a+1,b,N),vert(a+1,b+1,N),vert(a,b+1,N)]);
    faces.push([vert(a,b,0),vert(a,b+1,0),vert(a+1,b+1,0),vert(a+1,b,0)]);
}
const d=D.meshes.new('Blob');
d.from_pydata(pts,[],faces); d.update();
const blob=D.objects.new('Blob',d); s.collection.objects.link(blob);
blob.location=[0,0,.85];
const sb=blob.modifiers.new('Soft','SOFT_BODY').settings;
sb.use_goal=false; sb.use_edges=true; sb.use_face_collision=true; sb.use_self_collision=false;
const fd=D.meshes.new('Floor');
fd.from_pydata(
    [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],[],
    [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);
fd.update();
const floor=D.objects.new('Floor',fd); s.collection.objects.link(floor);
floor.scale=[2,2,.05]; floor.location=[0,0,-.05];
floor.modifiers.new('Collision','COLLISION');
C.view_layer.update(); floor.collision.thickness_outer=.003;
s.frame_set(1);
return true;"#;
    assert!(js(&mut ctx, setup).as_bool().unwrap());
    let cpu_start = Instant::now();
    let cpu_receipt = bake_physics(
        &mut ctx,
        &json!({
            "kind":"SOFT_BODY",
            "solver":"BLENDER",
            "objects":["Blob"],
            "frame_start":1,
            "frame_end":120
        }),
    )
    .unwrap();
    let cpu_ms = cpu_start.elapsed().as_secs_f64() * 1000.;
    assert_eq!(cpu_receipt["solver_used"], "BLENDER");
    println!("SOFTBODY_BENCH_CPU wall_elapsed_ms={cpu_ms:.2} receipt={cpu_receipt}");
    ctx.engine.file_reset(320, 180, 4, 24).unwrap();
    ba_commands::handlers::gpu::renderer_state(json!({"enabled":true,"backend":"lazy"}), None);
    assert!(js(&mut ctx, setup).as_bool().unwrap());
    let gpu_start = Instant::now();
    let gpu_receipt = bake_physics(
        &mut ctx,
        &json!({
            "kind":"SOFT_BODY",
            "solver":"GPU",
            "objects":["Blob"],
            "frame_start":1,
            "frame_end":120,
            "gpu_softbody":{"preset":"silicone_rubber"}
        }),
    )
    .unwrap();
    let gpu_ms = gpu_start.elapsed().as_secs_f64() * 1000.;
    assert_eq!(gpu_receipt["solver_used"], "GPU");
    assert_eq!(gpu_receipt["gpu_softbody"]["layers"][0]["triangles"], 10092);
    assert_eq!(
        gpu_receipt["gpu_softbody"]["layers"][0]["material"],
        "silicone_rubber"
    );
    println!("SOFTBODY_BENCH_GPU wall_elapsed_ms={gpu_ms:.2} receipt={gpu_receipt}");
    // Check the render surface, not just the proxy or the receipt. Keep
    // this audit out of both timed sections. Blob has translation only.
    let audit = js(
        &mut ctx,
        r#"
const mesh=D.objects.Blob.data;
mesh.calc_loop_triangles();
const tris=new Int32Array(mesh.loop_triangles.length*3);
mesh.loop_triangles.foreach_get("vertices",tris);
let minimum=Infinity, peak=0, rest;
for(let frame=1;frame<=120;frame++){
    C.scene.frame_set(frame);
    const p=bulk.mesh_read({object:"Blob"}).positions;
    for(let i=2;i<p.length;i+=3) minimum=Math.min(minimum,p[i]+0.85);
    let v=0;
    for(let i=0;i<tris.length;i+=3){
        const a=3*tris[i], b=3*tris[i+1], c=3*tris[i+2];
        v+=p[a]*(p[b+1]*p[c+2]-p[b+2]*p[c+1])
          +p[a+1]*(p[b+2]*p[c]-p[b]*p[c+2])
          +p[a+2]*(p[b]*p[c+1]-p[b+1]*p[c]);
    }
    if(frame===1) rest=v;
    peak=Math.max(peak,Math.abs(v/rest-1));
}
return {minimum,peak};"#,
    );
    println!("SOFTBODY_DROP {audit}");
    assert!(audit["minimum"].as_f64().unwrap() >= 0.);
    assert!(audit["peak"].as_f64().unwrap() < 0.03);
}
