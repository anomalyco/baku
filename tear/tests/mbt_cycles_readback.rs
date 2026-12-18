//! M-CYCLES-READBACK: replay a complete warm edit history before opening
//! any reference. Reopening after each edit would hide stale persistent data.
#[path = "support/scene.rs"]
mod scene;

use blender_sys::shared_engine;
use scene::Scene;
use serde_json::json;
use tear_pbt::prelude::*;

const SETUP: &str = r#"
const s=C.scene;
s.render.engine='CYCLES'; s.cycles.use_denoising=false;
s.render.image_settings.file_format='PNG';
s.render.image_settings.color_mode='RGBA';
s.render.film_transparent=true;
const cam=D.objects.new('Cam',D.cameras.new('Cam'));
s.collection.objects.link(cam); cam.location=[0,0,6]; s.camera=cam;
const key=D.objects.new('Key',D.lights.new('Key','POINT'));
s.collection.objects.link(key); key.location=[1,2,4]; key.data.energy=320;
await bpy.ops.mesh.primitive_cube_add({size:1.6});
const body=C.object; body.name='Body';
const m=D.materials.new('Paint');m.use_nodes=true;body.data.materials.append(m);
const sub=body.modifiers.new('Round','SUBSURF');sub.render_levels=1;
for(const f of [1,2]){body.location=[f*.2,0,0];body.keyframe_insert('location',{frame:f});}
return true;
"#;

#[derive(Clone, Copy, Debug)]
enum Edit {
    Camera,
    Light,
    Material,
    Geometry,
    Visibility,
    Frame,
    Modifier,
    Toggle,
    Rollback,
}

fn check_history(history: Vec<Edit>) {
    shared_engine(move |eng| {
        let dir = tempfile::tempdir().unwrap();
        let mut s = Scene::new(eng);
        s.js(SETUP);
        let base = dir.path().join("base.blend");
        s.ok("session.save", json!({"path":base,"copy":true}));
        let mut frame = 1;
        let mut renders = Vec::new();
        for (step, edit) in history.into_iter().enumerate() {
            let code = match edit {
                Edit::Camera => "C.scene.camera.data.lens+=5",
                Edit::Light => "D.lights.get('Key').energy+=170",
                Edit::Material => {
                    "const p=D.materials.get('Paint').node_tree.nodes.get('Principled BSDF').inputs.get('Base Color');\
                                   p.default_value=[1-p.default_value[0],.3,.1,1]"
                }
                Edit::Geometry => {
                    "const o=D.objects.get('Extra');\
                                   if(o){D.objects.remove(o,{do_unlink:true});}\
                                   else{await bpy.ops.mesh.primitive_cube_add({size:.5,location:[-1,0,0]});C.object.name='Extra';}"
                }
                Edit::Visibility => "const o=D.objects.get('Body');o.hide_render=!o.hide_render",
                Edit::Toggle => {
                    "const m=D.objects.get('Body').modifiers.get('Round');m.show_render=!m.show_render"
                }
                Edit::Modifier => {
                    "const m=D.objects.get('Body').modifiers.get('Round');m.render_levels=1-m.render_levels"
                }
                Edit::Frame => {
                    frame = 3 - frame;
                    ""
                }
                Edit::Rollback => {
                    s.ok("session.open", json!({"path":base}));
                    frame = 1;
                    ""
                }
            };
            if !code.is_empty() {
                s.js(&format!("{code};return true;"));
            }
            let still = dir.path().join(format!("warm-{step}.png"));
            s.ok(
                "render.frame",
                json!({
                    "path":still,"frame":frame,"width":64,"height":48,
                    "percentage":50,"samples":1,"attach":"none"
                }),
            );
            let snapshot = dir.path().join(format!("{step}.blend"));
            s.ok("session.save", json!({"path":snapshot,"copy":true}));
            renders.push((snapshot, still, frame, edit));
        }

        for (step, (snapshot, still, frame, edit)) in renders.into_iter().enumerate() {
            s.ok("session.open", json!({"path":snapshot}));
            let out = dir.path().join(format!("cold-{step}"));
            s.ok(
                "render.sequence",
                json!({
                    "out_dir":out,"frame_start":frame,"frame_end":frame,
                    "width":64,"height":48,"percentage":50,"samples":1
                }),
            );
            let warm = image::open(still).unwrap().into_rgba8();
            let cold = image::open(out.join(format!("frame_{frame:04}.png")))
                .unwrap()
                .into_rgba8();
            assert_eq!(warm.dimensions(), (32, 24));
            assert_eq!(warm.dimensions(), cold.dimensions());
            assert!(
                warm == cold,
                "step {step} {edit:?} frame {frame} differed from native PNG"
            );
        }
    });
}

#[tear_pbt::test(profile = "pr")]
fn scaled_stills_match_cold_native_frames() {
    use Edit::*;
    let edits = vec![
        Camera, Light, Material, Geometry, Visibility, Frame, Modifier, Toggle, Rollback,
    ];
    property(
        r#gen::vec(r#gen::constant_from(edits), 2..=8),
        |cx, history| {
            for edit in &history {
                cx.collect(format!("{edit:?}"));
            }
            check_history(history);
        },
    )
    // Shrunk counterexample: Cycles retained the rounded silhouette at level zero.
    .example(vec![Camera, Modifier])
    .example(vec![Camera, Toggle, Toggle])
    .example(vec![
        Camera, Geometry, Material, Visibility, Geometry, Modifier, Frame, Rollback,
    ])
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("M-CYCLES-READBACK")
    .check();
}
