//! P-QA-1/2: isolated pixels, camera replay and pre-policy lint receipts.
#[path = "support/scene.rs"]
mod scene;

use blender_sys::shared_engine;
use scene::Scene;
use serde_json::{Value, json};
use tear_pbt::prelude::*;

/// P-QA-1: render and replay with exact pixel and scene-state oracles.
#[tear_pbt::test(profile = "pr")]
fn isolated_camera_round_trip() {
    property(
        r#gen::tuple((r#gen::i32_range(35..=80),r#gen::i32_range(20..=70),r#gen::bool(),r#gen::bool())),
        |_,(angle,width,hidden,glob)| {
            shared_engine(move |engine| {
                let mut s=Scene::new(engine);
                s.ok("script.run",json!({"params":{"hidden":hidden},"code":r#"
const sc=C.scene;sc.render.engine="CYCLES";sc.cycles.use_denoising=false;sc.render.dither_intensity=0;
sc.view_settings.view_transform="Standard";
for(const [name,z,color] of [["Focus",0,[1,0,0,1]],["Other",2,[0,1,0,1]]]){
  await bpy.ops.mesh.primitive_cube_add({size:2});
  const o=C.view_layer.objects.active; o.name=name; o.location.z=z;
  o.hide_render=name==="Focus" && params.hidden;
  const m=D.materials.new(name);o.data.materials.append(m);
  const nt=m.node_tree;nt.nodes.clear(); const e=nt.nodes.new("ShaderNodeEmission");
  e.inputs["Color"].default_value=color;
  nt.links.new(e.outputs[0],nt.nodes.new("ShaderNodeOutputMaterial").inputs[0]);
}
"#}));
                let dir=tempfile::tempdir().unwrap();
                let path=dir.path().join("tile.png");
                let probe="return [...C.scene.objects].map(o=>[o.name,o.hide_render,o.hide_viewport]).sort()";
                let before=s.js(probe);
                let isolate=json!([if glob {"F?c*"} else {"Focus"}]);
                let out=s.ok("render.contact_sheet",json!({"path":path,"tile_width":width,"tile_height":40,
                    "label_position":"none","gutter":0,"isolate":isolate,
                    "views":[{"location":[0,0,8],"target":[0,0,0],"fov_v":angle}]}));
                let sidecar:Value=serde_json::from_slice(&std::fs::read(out["cells"].as_str().unwrap()).unwrap()).unwrap();
                let cam=&sidecar["cells"][0]["camera"];
                let tile=image::open(&path).unwrap().to_rgb8();
                assert!(tile.get_pixel(width as u32/2,20)[0]>240);
                assert!((cam["fov_v_deg"].as_f64().unwrap()-f64::from(angle)).abs()<2e-5);
                assert_eq!(s.js(probe),before);
                s.ok("render.frame",json!({"width":width,"height":40,"path":path,"isolate":isolate,
                    "view":{"view_matrix":cam["view_matrix"],"fov_v":cam["fov_v_deg"]}}));
                assert_eq!(image::open(&path).unwrap().to_rgb8(),tile);
                assert_eq!(s.js(probe),before);
                assert!(s.call("render.contact_sheet",json!({"path":path,"targets":["Other"],"isolate":isolate})).is_err());
                assert_eq!(s.js(probe),before);
            })
        }
    ).suppress_health_check(HealthCheck::TooSlow).property_id("P-QA-1").runs(48).seed(0xBA_02_03).check();
}

/// P-QA-2: explicit and profile suppression compose without double-counting.
#[tear_pbt::test(profile = "pr")]
fn profile_filters_before_top_and_failure_threshold() {
    property(
        r#gen::tuple((r#gen::u8_range(1..=5), r#gen::bool())),
        |_, (count, top)| {
            shared_engine(move |engine| {
                let mut s = Scene::new(engine);
                s.ok(
                    "script.run",
                    json!({"params":{"count":count},"code":r#"
for(let i=0;i<params.count;i++){
  await bpy.ops.mesh.primitive_cube_add({size:2});C.view_layer.objects.active.location=[i*5,0,0];
}
const me=D.meshes.new("Tex"); me.from_pydata([[20,10,0],[21,10,0],[20,11,0]],[],[[0,1,2]]);
C.scene.collection.objects.link(D.objects.new("Tex",me));
const mat=D.materials.new("M");me.materials.append(mat);
const nt=mat.node_tree,img=nt.nodes.new("ShaderNodeTexImage");img.image=D.images.new("Grid",8,8);
nt.links.new(img.outputs["Color"],nt.nodes.get("Principled BSDF").inputs["Base Color"]);
"#}),
                );
                let mut p = json!({"fail_on":"error","top":u8::from(top)});
                let baseline = s.ok("scene.lint", p.clone());
                assert_eq!(baseline["errors"], 1, "{baseline}");
                p["suppress"] = json!(["no_material", "no_material"]);
                let manual = s.ok("scene.lint", p.clone());
                assert_eq!(manual["suppressed_count"], count);
                assert_eq!(manual["ok"], false);
                assert_eq!(manual["findings"], baseline["findings"]);
                p["profile"] = json!("geometry_only");
                let result = s.ok("scene.lint", p);
                assert_eq!(result["suppressed_count"], count + 1);
                assert_eq!(
                    result["suppressed_codes"],
                    json!(["no_material", "uv_missing"])
                );
                assert_eq!(result["ok"], true);
                assert_eq!(result["errors"], 0);
            })
        },
    )
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-QA-2")
    .runs(32)
    .seed(0xBA_05_01)
    .check();
}
