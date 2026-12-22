//! Exercise the same collision stack through both shape-key publishers.
use ba_commands::{
    CommandContext, HandlerRegistry, SessionState,
    handlers::{gpu, script},
};
use ba_protocol::{BaConfig, GpuMode};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
fn bake_physics(ctx: &mut CommandContext<'_>, params: &serde_json::Value) -> Result<serde_json::Value, ba_protocol::CommandError> {
    HandlerRegistry::shared().handler("bake.physics").unwrap()(ctx, params)
}

use serde_json::{Value, json};

const SETUP: &str = r#"
const s=C.scene;
s.frame_start=1; s.frame_end=8;
function mesh(name,vertices,faces){
    const d=D.meshes.new(name);
    d.from_pydata(vertices,[],faces); d.update();
    const o=D.objects.new(name,d); s.collection.objects.link(o);
    return o;
}
const quad=[[0,1,2,3]];
const lift=D.objects.new("Lift",null);
s.collection.objects.link(lift);
for(const frame of [1,8]){
    lift.location=[0,0,frame===1 ? 0 : .03125];
    lift.keyframe_insert("location",{frame});
}
// The midpoint of each saddle edge has z=0. Smooth flattens it into a
// plane; subdivision changes the topology from four to nine vertices.
const floor=mesh("Floor",[[-1,-1,.125],[1,-1,-.125],[1,1,.125],[-1,1,-.125]],quad);
floor.parent=lift;
const smooth=floor.modifiers.new("Flatten","SMOOTH");
smooth.factor=1; smooth.iterations=1;
const correct=floor.modifiers.new("Relax","CORRECTIVE_SMOOTH");
correct.use_only_smooth=true; correct.iterations=1; correct.factor=.25;
const sub=floor.modifiers.new("Refine","SUBSURF");
sub.levels=1; sub.use_limit_surface=false;
// Identity CAST forces the entire stack through Blender for the oracle.
if(params.reference) floor.modifiers.new("Identity","CAST").factor=0;
floor.modifiers.new("Contact","COLLISION");
const other=mesh("Other",[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1]],quad);
other.modifiers.new("Split","TRIANGULATE");
other.modifiers.new("Contact","COLLISION");

const h=.0625, z=.09375;
const base=[[-h,-h,z],[h,-h,z],[h,h,z],[-h,h,z]];
if(params.kind==="CLOTH"){
    mesh("Body",base,quad).modifiers.new("Solve","CLOTH");
}else{
    const box=mesh("Body",base.concat(base.map(([x,y,z])=>[x,y,z+2*h])),
        [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);
    box.modifiers.new("Solve","SOFT_BODY").settings.use_goal=false;
}
s.frame_set(3);
"#;

const PROBE: &str = r#"
const s=C.scene;
if(s.frame_current!==3) throw new Error("bake did not restore frame 3");
for(const ob of [D.objects.Floor,D.objects.Other]){
    for(const mod of ob.modifiers){
        if(!mod.show_viewport) throw new Error("still muted: "+mod.name);
    }
}
const floor=bulk.mesh_read({object:"Floor"}).positions;
if(floor.length!==27) throw new Error("expected subdivided floor");
for(let i=2;i<floor.length;i+=3){
    if(Math.abs(floor[i])>1e-6) throw new Error("expected flat local floor");
}
const samples=[];
for(const frame of [8,1,7,2,6,4,5,3]){
    s.frame_set(frame);
    samples.push([D.objects.Lift.location[2],Array.from(bulk.mesh_read({object:"Body"}).positions)]);
}
return samples;
"#;

fn probe(ctx: &mut CommandContext<'_>, vertices: usize) -> Vec<f32> {
    let mut result = script::handle_run(ctx, &json!({"code":PROBE,"atomic":false})).unwrap();
    let samples: Vec<(f32, Vec<f32>)> = serde_json::from_value(result["result"].take()).unwrap();
    assert_eq!(samples.len(), 8);
    assert!(samples[0].0 > 0.03, "the floor did not rise");
    let mut positions = Vec::new();
    let mut closest = f32::INFINITY;
    for (height, xyz) in samples {
        assert_eq!(xyz.len(), 3 * vertices);
        for p in xyz.as_chunks::<3>().0 {
            let gap = p[2] - height;
            assert!(gap >= 0., "vertex {p:?} below floor at {height}");
            closest = closest.min(gap);
        }
        positions.extend(xyz);
    }
    assert!(closest < 0.015, "body never reached floor: gap {closest}");
    positions
}

fn check_receipt(detail: &Value, reference: bool, floor_frames: usize) {
    let rows = detail["colliders"].as_array().unwrap();
    assert_eq!(rows.len(), 2, "{detail}");
    let floor = if reference { "EVALUATED" } else { "GPU_EVAL" };
    for (name, mode) in [("Floor", floor), ("Other", "EVALUATED")] {
        assert!(
            rows.iter()
                .any(|row| row["object"] == name && row["sampling"] == mode),
            "{detail}"
        );
    }
    let counts = &detail["collider_eval"];
    let gpu = usize::from(!reference);
    assert_eq!(counts["gpu"], gpu, "{detail}");
    assert_eq!(counts["cpu_fallback"], 2 - gpu, "{detail}");
    assert_eq!(
        counts["cpu_mesh_reads"],
        8 + (1 - gpu) * floor_frames,
        "{detail}"
    );
}

fn exercise(kind: &str, key: &str, options: Value, vertices: usize) {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut engine = NativeEngine::init_default(false).unwrap();
    let mut ctx = CommandContext {
        engine: &mut engine,
        config: &mut BaConfig::default(),
        state: &mut SessionState::new("collider-eval"),
        registry: &SpecRegistry::load_all(),
        registered_commands: &HandlerRegistry::new().names(),
    };
    ctx.config.gpu = GpuMode::On;
    gpu::renderer_state(json!({"enabled":true,"backend":"lazy"}), None);

    let run = |ctx: &mut CommandContext<'_>, reference: bool| {
        ctx.engine.file_reset(320, 180, 4, 24).unwrap();
        script::handle_run(
            ctx,
            &json!({"code":SETUP,"params":{"kind":kind,"reference":reference},"atomic":false}),
        )
        .unwrap();
        let receipt = bake_physics(
            ctx,
            &json!({"kind":kind,"solver":"GPU","objects":["Body"],(key):options}),
        )
        .unwrap();
        assert_eq!(receipt["solver_used"], "GPU");
        check_receipt(&receipt[key], reference, 8);
        probe(ctx, vertices)
    };
    let oracle = run(&mut ctx, true);
    let mixed = run(&mut ctx, false);
    let mut max = 0f64;
    let mut sum = 0f64;
    for (a, b) in mixed
        .as_chunks::<3>()
        .0
        .iter()
        .zip(oracle.as_chunks::<3>().0)
    {
        let distance = f64::from(glam::Vec3::from(*a).distance((*b).into())) * 1000.;
        max = max.max(distance);
        sum += distance * distance;
    }
    let rms = (sum / (vertices * 8) as f64).sqrt();
    println!("{kind} max_mm={max} rms_mm={rms}");
    assert!(max <= 0.001, "{kind} mixed collider error: {max} mm");
    assert_eq!(run(&mut ctx, false), mixed, "repeat bake");
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("mixed.blend");
    ctx.engine.file_save(&path, false, false).unwrap();
    ctx.engine.file_reset(320, 180, 4, 24).unwrap();
    ctx.engine.file_open(&path).unwrap();
    assert_eq!(probe(&mut ctx, vertices), mixed, "reopened playback");
}

#[test]
#[ignore = "requires a compute adapter"]
fn cloth_mixed_colliders_match_blender() {
    exercise(
        "CLOTH",
        "gpu_cloth",
        json!({"preset":"linen","thickness":0.006}),
        4,
    );
}

#[test]
#[ignore = "requires a compute adapter"]
fn softbody_mixed_colliders_match_blender() {
    exercise(
        "SOFT_BODY",
        "gpu_softbody",
        json!({"preset":"flesh","resolution":4,"thickness":0.006}),
        8,
    );
}

#[test]
#[ignore = "requires a compute adapter"]
fn mirrored_resident_shell_recovers_initial_overlap() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut engine = NativeEngine::init_default(false).unwrap();
    engine.file_reset(320, 180, 4, 24).unwrap();
    let mut ctx = CommandContext {
        engine: &mut engine,
        config: &mut BaConfig::default(),
        state: &mut SessionState::new("collider-shell"),
        registry: &SpecRegistry::load_all(),
        registered_commands: &HandlerRegistry::new().names(),
    };
    ctx.config.gpu = GpuMode::On;
    gpu::renderer_state(json!({"enabled":true,"backend":"lazy"}), None);
    let setup = r#"
        C.scene.frame_start=1; C.scene.frame_end=3; C.scene.use_gravity=false;
        function mesh(name,vertices,faces){
            const d=D.meshes.new(name);
            d.from_pydata(vertices,[],faces); d.update();
            const o=D.objects.new(name,d); C.scene.collection.objects.link(o);
            return o;
        }
        const top=[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]];
        const box=mesh("Shell",top.map(([x,y])=>[x,y,-1]).concat(top),
            [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);
        box.scale=[-1,1,1];
        box.modifiers.new("Contact","COLLISION");
        mesh("Sheet",top.map(([x,y])=>[x*.1,y*.1,-.001]),[[0,1,2,3]])
            .modifiers.new("Solve","CLOTH");
    "#;
    script::handle_run(&mut ctx, &json!({"code":setup,"atomic":false})).unwrap();
    let receipt = bake_physics(
        &mut ctx,
        &json!({"kind":"CLOTH","solver":"GPU","objects":["Sheet"],
            "gpu_cloth":{"preset":"linen","thickness":0.006,"relax_pins":true}}),
    )
    .unwrap();
    let stats = &receipt["gpu_cloth"]["collider_eval"];
    assert_eq!(stats["gpu"], 1, "{receipt}");
    assert_eq!(stats["cpu_mesh_reads"], 0, "{receipt}");
    let probe =
        r#"C.scene.frame_set(3);return Array.from(bulk.mesh_read({object:"Sheet"}).positions)"#;
    let result = script::handle_run(&mut ctx, &json!({"code":probe,"atomic":false})).unwrap();
    let xyz: Vec<f32> = serde_json::from_value(result["result"].clone()).unwrap();
    assert_eq!(xyz.len(), 12);
    for p in xyz.as_chunks::<3>().0 {
        assert!((p[2] - 0.006).abs() < 1e-5, "unexpected recovery: {p:?}");
    }
}

#[test]
#[ignore = "requires a compute adapter"]
fn hidden_subsurf_skips_singular_pose_and_restores_flags() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut engine = NativeEngine::init_default(false).unwrap();
    engine.file_reset(320, 180, 4, 24).unwrap();
    let mut ctx = CommandContext {
        engine: &mut engine,
        config: &mut BaConfig::default(),
        state: &mut SessionState::new("collider-visibility"),
        registry: &SpecRegistry::load_all(),
        registered_commands: &HandlerRegistry::new().names(),
    };
    ctx.config.gpu = GpuMode::On;
    gpu::renderer_state(json!({"enabled":true,"backend":"lazy"}), None);
    let setup = format!(
        r#"{SETUP}
    for (const frame of [1,2,3,4,5,8]) {{
        const hide=frame===1 || frame===4;
        floor.hide_viewport=hide;
        floor.keyframe_insert("hide_viewport",{{frame}});
        floor.scale=hide ? [0,0,0] : [-1,1,1];
        floor.keyframe_insert("scale",{{frame}});
    }}
    s.frame_set(3);"#
    );
    script::handle_run(
        &mut ctx,
        &json!({"code":setup,"params":{"kind":"CLOTH","reference":false},"atomic":false}),
    )
    .unwrap();
    let result=bake_physics(&mut ctx,&json!({"kind":"CLOTH","solver":"GPU","objects":["Body"],"gpu_cloth":{"preset":"linen","thickness":0.006}})).unwrap();
    check_receipt(&result["gpu_cloth"], false, 6);
    let flags=script::handle_run(&mut ctx,&json!({"code":"return [C.scene.frame_current,D.objects.Floor.hide_viewport,D.objects.Floor.modifiers.Refine.show_viewport]","atomic":false})).unwrap();
    assert_eq!(flags["result"], json!([3, false, true]));
}

#[test]
#[ignore = "requires a compute adapter"]
fn animated_shrinkwrap_uses_resident_endpoints() {
    wrap_take(
        "CLOTH",
        "gpu_cloth",
        json!({"preset":"linen","thickness":0.006}),
        4,
    );
}

#[test]
#[ignore = "requires a compute adapter"]
fn softbody_shrinkwrap_take_admission() {
    wrap_take(
        "SOFT_BODY",
        "gpu_softbody",
        json!({"preset":"flesh","resolution":4,"thickness":0.006}),
        8,
    );
}

fn wrap_take(kind: &str, key: &str, options: Value, vertices: usize) {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut engine = NativeEngine::init_default(false).unwrap();
    let mut ctx = CommandContext {
        engine: &mut engine,
        config: &mut BaConfig::default(),
        state: &mut SessionState::new("collider-wrap"),
        registry: &SpecRegistry::load_all(),
        registered_commands: &HandlerRegistry::new().names(),
    };
    ctx.config.gpu = GpuMode::On;
    gpu::renderer_state(json!({"enabled":true,"backend":"lazy"}), None);
    let setup = SETUP
        .replace(
            "floor.parent=lift;",
            r#"
        s.collection.children.link(D.collections.new("Production"));
        const guide=mesh("Guide",[[-2,-2,0],[2,-2,0],[2,2,0],[-2,2,0]],quad);
        guide.parent=lift;
        const display=mesh("Display",[[-2,-2,0],[2,-2,0],[2,2,0],[-2,2,0]],quad);
        display.modifiers.new("Follow","SHRINKWRAP").target=floor;
        display.modifiers.new("Hair","NODES");
        const hidden=mesh("HiddenProp",[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],quad);
        hidden.modifiers.new("Geometry","NODES");
        hidden.modifiers.new("Contact","COLLISION");
        hidden.hide_viewport=true;
    "#,
        )
        .replace(
            "floor.modifiers.new(\"Contact\"",
            r#"
        const wrap=floor.modifiers.new("Fit","SHRINKWRAP");
        wrap.target=guide;
        wrap.wrap_method="NEAREST_SURFACEPOINT";
        wrap.wrap_mode="ON_SURFACE";
        floor.modifiers.new("Contact""#,
        );
    let run =
        |ctx: &mut CommandContext<'_>, code: &str, reference: bool, late: bool, visible: usize| {
            ctx.engine.file_reset(320, 180, 4, 24).unwrap();
            script::handle_run(
                ctx,
                &json!({"code":code,"params":{"kind":kind,"reference":reference},"atomic":false}),
            )
            .unwrap();
            let result = bake_physics(
                ctx,
                &json!({"kind":kind,"solver":"GPU","objects":["Body"],(key):options}),
            )
            .unwrap();
            let detail = &result[key];
            check_receipt(detail, reference || late, visible);
            if !reference && late {
                let floor = detail["colliders"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|x| x["object"] == "Floor")
                    .unwrap();
                assert!(
                    floor["reason"]
                        .as_str()
                        .unwrap()
                        .contains("ambiguous SHRINKWRAP"),
                    "{floor}"
                );
            }
            let muted = usize::from(!reference && !late);
            assert_eq!(detail["collider_eval"]["muted_stacks"], muted);
            playback(ctx)
        };
    fn playback(ctx: &mut CommandContext<'_>) -> Vec<f32> {
        let script = r#"
            if(C.scene.frame_current!==3 || !D.objects.Floor.modifiers.Fit.show_viewport)
                throw new Error("frame or modifier not restored");
            const points=[];
            for (const frame of [8,1,7,2,6,4,5,3]) {
                C.scene.frame_set(frame);
                points.push(...Array.from(bulk.mesh_read({object:"Body"}).positions));
            }
            return points;
        "#;
        let value = script::handle_run(ctx, &json!({"code":script,"atomic":false})).unwrap();
        serde_json::from_value(value["result"].clone()).unwrap()
    }
    // Only frame eight lies halfway between the two sheets. The entire
    // floor track must come from Blender, including the first seven sweeps.
    let crossing=setup.replace("wrap.target=guide;",r#"
        const sheets=mesh("Sheets",[-.046875,-.015625].flatMap(z=>[[-2,-2,z],[2,-2,z],[2,2,z],[-2,2,z]]),[[0,1,2,3],[4,5,6,7]]);
        sheets.parent=lift;
        wrap.target=sheets;
    "#);
    // The first visible bind reference now belongs to frame three.
    let hidden = crossing.replace(
        "s.frame_set(3);",
        r#"
        for(const frame of [1,2,3,8]) {
            floor.hide_viewport=frame<3;
            floor.keyframe_insert("hide_viewport",{frame});
        }
        s.frame_set(3);
    "#,
    );
    for (code, late, visible) in [(&setup, false, 8), (&crossing, true, 8), (&hidden, true, 6)] {
        let oracle = run(&mut ctx, code, true, late, visible);
        let samples = run(&mut ctx, code, false, late, visible);
        assert_eq!(samples.len(), 8 * vertices * 3);
        if !late && kind == "CLOTH" {
            for v in samples[..12].as_chunks::<3>().0 {
                assert!(
                    (0.03125..0.05).contains(&v[2]),
                    "missed moving target: {v:?}"
                );
            }
        }
        assert_eq!(samples, oracle, "Blender collider oracle, late={late}");
        assert_eq!(
            run(&mut ctx, code, false, late, visible),
            samples,
            "repeat, late={late}"
        );
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("wrap.blend");
        ctx.engine.file_save(&path, false, false).unwrap();
        ctx.engine.file_reset(320, 180, 4, 24).unwrap();
        ctx.engine.file_open(&path).unwrap();
        assert_eq!(playback(&mut ctx), samples, "cold reopen, late={late}");
    }
}
