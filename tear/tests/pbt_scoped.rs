//! Real Blender properties for scoped mode, evaluation, render and file transactions.
#[path = "support/scene.rs"]
mod scene;
use blender_sys::shared_engine;
use scene::Scene;
use serde_json::json;
use tear_pbt::prelude::*;

#[tear_pbt::test(profile = "pr")]
fn moved_edit_mesh_and_failed_publication() {
    property(r#gen::i32_range(3..=64), |_, x| {
        shared_engine(move |engine| {
            let mut scene = Scene::new(engine);
            let measured = scene.js(&format!(
                r#"
                bpy.ops.mesh.primitive_cube_add(); C.active_object.name="Box";
                bpy.ops.mesh.primitive_cube_add(); C.active_object.name="Other";
                C.active_object.location=[{x},0,0];
                const gap=await ba.spatial.clearance({{a:"Box",b:"Other"}});
                bpy.ops.object.mode_set({{mode:"EDIT"}});
                const edit=await ba.mesh.sculpt_strokes({{object:"Other",space:"world",
                    strokes:[{{op:"inflate",at:[{x}+1,1,1],radius:0.4,strength:0.02}}]}});
                const mode=C.mode;
                bpy.ops.object.mode_set({{mode:"OBJECT"}});
                return [gap.gap_mm,edit.vertices_affected,mode];
            "#
            ));
            assert_eq!(measured, json!([(x - 2) * 1000, 1, "EDIT_MESH"]));
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path().join(format!("new-{x}"));
            let error = scene
                .call(
                    "asset.export",
                    json!({"path":dir.join("a/b/mesh.glb"),"budget":{"triangles":1}}),
                )
                .unwrap_err();
            assert!(error.message.contains("budget"), "{error:?}");
            assert!(!dir.exists());
        });
    })
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-SCOPED-1")
    .seed(0xba_73_01)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn camera_order_and_engine_restoration() {
    property(r#gen::i32_range(1..=32), |_, n| {
        shared_engine(move |engine| {
            let mut scene = Scene::new(engine);
            scene.js(&format!(
                r#"
                for(const name of ["Z{n}","A{n}"]) {{
                    const ob=D.objects.new(name,D.cameras.new(name));
                    C.scene.collection.objects.link(ob);
                }}
                C.scene.camera=null; C.scene.render.engine="BLENDER_EEVEE";
            "#
            ));
            let tmp = tempfile::tempdir().unwrap();
            let frame=scene.ok("render.frame",json!({"path":tmp.path().join("test.png"),"width":8,"height":8,"samples":1,"attach":"none"}));
            assert_eq!(frame["auto_camera"], format!("A{n}"));
            assert_eq!(frame["fallback_engine"], "CYCLES");
            assert_eq!(
                scene.js("return [C.scene.camera,C.scene.render.engine]"),
                json!([null, "BLENDER_EEVEE"])
            );
        });
    })
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-SCOPED-2")
    .seed(0xba_73_02)
    .check();
}
