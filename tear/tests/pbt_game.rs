#[path = "support/scene.rs"]
mod scene;
use blender_sys::shared_engine;
use scene::Scene;
use serde_json::json;
use tear_pbt::prelude::*;

// All four properties serialize on the same Blender main thread. Budget
// for the queue while retaining the PR case count and per-case watchdog.
fn scene_profile() -> Profile {
    Profile {
        total_generation_timeout_ms: Some(120_000),
        ..Profile::pr_plain()
    }
}

#[tear_pbt::test(profile = "pr")]
fn raw_is_independent_of_view() {
    property(r#gen::tuple((r#gen::u8_range(0..=255),r#gen::i32_range(-8..=8),r#gen::bool())), |_,(c,e,agx)| shared_engine(move |engine| {
        let mut s=Scene::new(engine);
        let dir=tempfile::tempdir().unwrap();
        let path=dir.path().join("raw.png");
        s.js(&format!(r#"const im=D.images.new("Map",1,1,{{float_buffer:true}}); im.pixels=[{c}/255,0.5,0.25,1];"#));
        for (view,exp) in [("Standard",0),(if agx {"AgX"} else {"Filmic"},e)] {
            s.js(&format!("C.scene.view_settings.view_transform='{view}'; C.scene.view_settings.exposure={exp};"));
            s.ok("image.save",json!({"image":"Map","raw":true,"path":path}));
            assert_eq!(image::open(&path).unwrap().to_rgba8().as_raw(), &[c,128,64,255]);
        }
    })).profile(scene_profile()).property_id("P-GAME-1").seed(4191).check();
}

#[tear_pbt::test(profile = "pr")]
fn symmetric_globs_and_seams() {
    property(r#gen::tuple((r#gen::bool(),r#gen::i32_range(1..=9),r#gen::bool())), |_,(swap,n,shallow)| shared_engine(move |engine| {
        let mut s=Scene::new(engine);
        s.ok("script.run",json!({"params":{"x":if shallow {1.99975}else{1.8},"n":n},"code":r#"
            for(const [name,x] of [["Glass_片",0],["Frame_"+params.n,params.x]]){
                bpy.ops.mesh.primitive_cube_add({size:2,location:[x,0,0]}); C.active_object.name=name;
            }
        "#}));
        let (a,b)=if swap {("Glass_?","Frame_*")}else{("Frame_*","Glass_?")};
        let mut args=json!({"include_static":true,"allowlist":[{"a":a,"b":b,"reason":"sash"}]});
        let out=s.ok("scene.lint",args.clone());
        assert_eq!(out["findings"],json!([]),"{out}");
        args["allowlist"][0]["a"]=json!(format!("{a}?x"));
        let row=&s.ok("scene.lint",args)["findings"][0];
        assert_eq!(row["kind"],if shallow {"seam"}else{"clipping"},"{row}");
        assert_eq!(row["severity"],if shallow {"warning"}else{"error"});
        s.js("D.objects['Glass_片'].location=[0,0,0]; C.active_object.location=[2,0,0];");
        let flush=s.ok("scene.lint",json!({"include_static":true,"fail_on":"warning"}));
        assert_eq!(flush["ok"],true);
        assert_eq!(flush["findings"],json!([]));
        assert_eq!(flush["seams"][0]["kind"],"seam","{flush}");
        assert_eq!(flush["seams"][0]["severity"],"info");
        s.js("C.active_object.location=[2,2,0];");
        let edge=s.ok("scene.lint",json!({"include_static":true}));
        assert!(edge["seams"].is_null(),"{edge}");
    })).profile(scene_profile()).property_id("P-GAME-2").seed(4192).check();
}

#[tear_pbt::test(profile = "pr")]
fn palette_and_real_uv_faults() {
    property(r#gen::tuple((r#gen::bool(),r#gen::i32_range(1..=254))), |_,(flat,c)| shared_engine(move |engine| {
        let mut s=Scene::new(engine);
        s.ok("script.run",json!({"params":{"flat":flat,"c":c},"code":r#"
            const im=D.images.new("Atlas",16,8,{float_buffer:true});
            const px=[]; for(let i=0;i<128;i++)px.push(i%16>=8 && i%2?params.c/255:0,0,0,1);
            im.pixels=px;
            for(const [name,x] of [["Swatch",.25],["Detail",.75],["Pixel",.78125],["Solid",.75]]){
                const me=D.meshes.new(name);me.from_pydata([[0,0,0],[1,0,0],[0,1,0]],[],[[0,1,2]]);
                C.scene.collection.objects.link(D.objects.new(name,me));
                const uv=me.uv_layers.new({name:"UV"}).uv;
                uv[0].vector=[x,.5];uv[1].vector=[x+(name==="Pixel"?0:.125),.5];uv[2].vector=[x,params.flat ? .5 : .51];
                const mat=D.materials.new(name);mat.use_nodes=true;me.materials.append(mat);
                if(name!=="Solid"){
                    const nt=mat.node_tree, t=nt.nodes.new("ShaderNodeTexImage");t.image=im;
                    if(name==="Pixel") t.interpolation="Closest";
                    nt.links.new(t.outputs["Color"],nt.nodes.get("Principled BSDF").inputs["Base Color"]);
                }
            }
        "#}));
        let out=s.ok("scene.lint",json!({}));
        assert_eq!(out["errors"],1,"{out}");
        assert_eq!(out["findings"][0]["objects"],json!(["Detail"]));
        assert_eq!(out["findings"][0]["kind"],if flat {"uv_collapsed"}else{"uv_anisotropy"});
    })).profile(scene_profile()).property_id("P-GAME-3").seed(4193).check();
}

#[tear_pbt::test(profile = "pr")]
fn bake_transfer_includes_clean_buffers_and_preserves_samples() {
    property(r#gen::tuple((r#gen::i32_range(1..=15),r#gen::i32_range(-300..=300),r#gen::bool())),|_,(width,value,resize)|shared_engine(move|engine|{
        let mut s=Scene::new(engine);
        let dir=tempfile::tempdir().unwrap();
        let before=s.js(&format!(r#"
            const a=D.images.new("Clean",{width},2,{{float_buffer:true}});
            const b=D.images.new("Map",2,2,{{float_buffer:true}});
            if ({resize}) b.scale({width},2);
            b.pixels[0]={value}/16;
            return [a.is_dirty,a.pixels[0],b.pixels.length,b.pixels[0]];
        "#));
        assert_eq!(before[0],false);
        ba_commands::render_bake::capture_bake_inputs(dir.path()).unwrap();
        s.js("D.images['Clean'].pixels[0]=0.75; D.images['Map'].scale(2,2); D.images['Map'].pixels[0]=42;");
        ba_commands::render_bake::restore_worker(dir.path()).unwrap();
        let after=s.js("const b=D.images['Map']; return [D.images['Clean'].pixels[0],b.pixels.length,b.pixels[0]];");
        assert_eq!(after,json!([before[1],before[2],before[3]]));
    })).profile(scene_profile()).property_id("P-GAME-4").seed(4194).check();
}
