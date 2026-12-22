#[path = "support/scene.rs"]
mod scene;
use scene::{Scene, shared_engine};
use serde_json::json;
use tear_pbt::prelude::*;

// The integration properties serialize on the same Blender main thread. Budget
// for the queue while retaining the PR case count and per-case watchdog.
const SCENE_BUDGET_MS: u64 = 120_000;

#[tear_pbt::test(profile = "pr")]
fn raw_is_independent_of_view() {
    property(r#gen::tuple((r#gen::u8_range(0..=255),r#gen::i32_range(-8..=8),r#gen::bool())), |_,(c,e,agx)| shared_engine(move |engine| {
        let mut s=Scene::new(engine);
        let dir=tempfile::tempdir().unwrap();
        let path=dir.path().join("raw.png");
        let alias=dir.path().join("alias.png");
        std::fs::write(&path,b"original").unwrap();
        std::fs::hard_link(&path,&alias).unwrap();
        s.js(&format!(r#"const im=D.images.new("Map",1,1,{{float_buffer:true}}); im.pixels=[{c}/255,0.5,0.25,1];"#));
        for (view,exp) in [("Standard",0),(if agx {"AgX"} else {"Filmic"},e)] {
            s.js(&format!("C.scene.view_settings.view_transform='{view}'; C.scene.view_settings.exposure={exp};"));
            s.ok("image.save",json!({"image":"Map","raw":true,"path":path}));
            assert_eq!(std::fs::read(&path).unwrap(),std::fs::read(&alias).unwrap());
            assert_eq!(image::open(&path).unwrap().to_rgba8().as_raw(), &[c,128,64,255]);
        }
    })).total_generation_timeout_ms(Some(SCENE_BUDGET_MS)).property_id("P-GAME-1").seed(4191).check();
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
        assert!(ba_imaging::sequence::wildcard_match("*","*Part"));
        let (a,b)=if swap {("Glass_?","Frame_*")}else{("Frame_*","Glass_?")};
        let mut args=json!({"include_static":true,"allowlist":[{"a":a,"b":b,"reason":"sash"}]});
        let out=s.ok("scene.lint",args.clone());
        assert_eq!(out["findings"],json!([]),"{out}");
        args["allowlist"][0]["a"]=json!(format!("{a}?x"));
        let row=&s.ok("scene.lint",args)["findings"][0];
        assert_eq!(row["kind"],if shallow {"seam"}else{"clipping"},"{row}");
        assert_eq!(row["severity"],if shallow {"warning"}else{"error"});
        let dir=tempfile::tempdir().unwrap();
        let path=dir.path().join("deep.json");
        s.js("C.active_object.location=[0,0,0];");
        assert_eq!(s.ok("scene.lint",json!({"include_static":true}))["findings"][0]["kind"],"clipping");
        s.js("C.active_object.location=[1.8,0,0];");
        s.ok("scene.lint",json!({"include_static":true,"save_baseline":path}));
        s.js("C.active_object.location=[1.99975,0,0];");
        let improved=s.ok("scene.lint",json!({"include_static":true,"baseline":path}));
        assert_eq!(improved["findings"],json!([]),"{improved}");
        s.js("D.objects['Glass_片'].location=[0,0,0]; C.active_object.location=[2,0,0];");
        let flush=s.ok("scene.lint",json!({"include_static":true,"fail_on":"warning"}));
        assert_eq!(flush["ok"],true);
        assert_eq!(flush["findings"],json!([]));
        assert_eq!(flush["seams"][0]["kind"],"seam","{flush}");
        assert_eq!(flush["seams"][0]["severity"],"info");
        s.js("C.active_object.location=[2,2,0];");
        let edge=s.ok("scene.lint",json!({"include_static":true}));
        assert!(edge["seams"].is_null(),"{edge}");
    })).total_generation_timeout_ms(Some(SCENE_BUDGET_MS)).property_id("P-GAME-2").seed(4192).check();
}

#[tear_pbt::test(profile = "pr")]
fn palette_and_real_uv_faults() {
    property(r#gen::tuple((r#gen::bool(),r#gen::i32_range(1..=254))), |_,(flat,c)| shared_engine(move |engine| {
        let mut s=Scene::new(engine);
        // One mesh and three assignments: the two swatch faces must not
        // distort the median of Detail, even with reversed / tiny winding.
        s.ok("script.run",json!({"params":{"flat":flat,"c":c},"code":r#"
            const im=D.images.new("Atlas",16,8,{float_buffer:true});
            const px=[];for(let i=0;i<128;i++)px.push(i%16>=8 && i%2?params.c/255:0,0,0,1);
            im.pixels=px;
            const me=D.meshes.new("Mixed"),verts=[],faces=[];
            for(let i=0;i<6;i++){
                verts.push([i*2,0,0],[i*2+1,0,0],[i*2,1,0]);faces.push([3*i,3*i+1,3*i+2]);
            }
            me.from_pydata(verts,[],faces);
            C.scene.collection.objects.link(D.objects.new("Mixed",me));
            const uv=me.uv_layers.new({name:"UV"}).uv;
            for(const name of ["Atlas","Solid","Procedural"]){
                const mat=D.materials.new(name);mat.use_nodes=true;me.materials.append(mat);
                const nt=mat.node_tree;
                if(name==="Atlas"){
                    const t=nt.nodes.new("ShaderNodeTexImage");t.image=im;t.interpolation="Closest";
                    nt.links.new(t.outputs["Color"],nt.nodes.get("Principled BSDF").inputs["Base Color"]);
                }else if(name==="Procedural"){
                    const coord=nt.nodes.new("ShaderNodeTexCoord"),noise=nt.nodes.new("ShaderNodeTexNoise");
                    nt.links.new(coord.outputs["UV"],noise.inputs["Vector"]);
                    nt.links.new(noise.outputs["Color"],nt.nodes.get("Principled BSDF").inputs["Base Color"]);
                }
            }
            for(let i=0;i<6;i++){
                me.polygons[i].material_index=[0,0,0,1,1,2][i];
                const x=i===0? .25:.78125;
                uv[3*i].vector=[x,.5];
                uv[3*i+1].vector=[x+(i===2?0:.125),.5];
                uv[3*i+2].vector=[x,i===0||i===3||i===4? .499:params.flat||i===2? .5:.51];
            }
        "#}));
        let out=s.ok("scene.lint",json!({}));
        let rows=out["findings"].as_array().unwrap();
        assert!(rows.iter().all(|r|r["kind"]=="uv_collapsed"||r["kind"]=="uv_anisotropy"),"{out}");
        assert_eq!(rows.iter().map(|r|r["triangle_samples"].as_u64().unwrap()).sum::<u64>(),3,"{out}");
        assert!(rows.iter().any(|r|r["kind"]=="uv_collapsed"));
        assert_eq!(rows.iter().any(|r|r["kind"]=="uv_anisotropy"),!flat);
    })).total_generation_timeout_ms(Some(SCENE_BUDGET_MS)).property_id("P-GAME-3").seed(4193).check();
}

#[tear_pbt::test(profile = "pr")]
fn bake_transfer_includes_clean_buffers_and_preserves_samples() {
    property(r#gen::tuple((r#gen::i32_range(1..=15),r#gen::i32_range(-300..=300),r#gen::bool())),|_,(width,value,resize)|shared_engine(move|engine|{
        let mut s=Scene::new(engine);
        let dir=tempfile::tempdir().unwrap();
        let before=s.js(&format!(r#"
            D.images.new("Unrelated",2,2);
            const a=D.images.new("Clean",{width},2,{{float_buffer:true}});
            const b=D.images.new("Map",2,2,{{float_buffer:true}});
            if ({resize}) b.scale({width},2);
            b.pixels[0]={value}/16;
            return [a.is_dirty,a.pixels[0],b.pixels.length,b.pixels[0]];
        "#));
        assert_eq!(before[0],false);
        ba_commands::render_bake::capture_bake_inputs(s.engine, dir.path(), &json!({"Clean":["Sheet"]})).unwrap();
        assert!(!std::fs::read_to_string(dir.path().join("images.json")).unwrap().contains("Unrelated"));
        s.js("D.images['Clean'].pixels[0]=0.75; D.images['Map'].scale(2,2); D.images['Map'].pixels[0]=42;");
        ba_commands::render_bake::restore_worker(s.engine, dir.path()).unwrap();
        let after=s.js("const b=D.images['Map']; return [D.images['Clean'].pixels[0],b.pixels.length,b.pixels[0]];");
        assert_eq!(after,json!([before[1],before[2],before[3]]));
    })).total_generation_timeout_ms(Some(SCENE_BUDGET_MS)).property_id("P-GAME-4").seed(4194).check();
}

#[tear_pbt::test(profile = "pr")]
fn evaluated_bake_coverage_not_colour() {
    property(r#gen::tuple((r#gen::i32_range(4..=19),r#gen::bool(),r#gen::bool())),|_,(size,transparent,alpha)|shared_engine(move|engine|{
        let mut s=Scene::new(engine);
        let ok=s.ok("script.run",json!({"params":{"size":size,"transparent":transparent,"alpha":alpha},"code":r#"
            C.scene.render.engine="CYCLES";C.scene.cycles.samples=1;
            bpy.ops.mesh.primitive_plane_add();
            const ob=C.active_object;ob.name="Sheet";
            const m=D.materials.new("Paint");m.use_nodes=true;ob.data.materials.append(m);
            const nt=m.node_tree;
            if(params.transparent){
                const shader=nt.nodes.new("ShaderNodeBsdfTransparent");
                nt.links.new(shader.outputs[0],nt.nodes.get("Material Output").inputs["Surface"]);
            }
            const node=nt.nodes.new("ShaderNodeTexImage");
            node.image=D.images.new("Map",params.size,params.size,{float_buffer:true,alpha:params.alpha});
            nt.nodes.active=node;
            const bake=()=>bpy.ops.object.bake({type:"EMIT",use_clear:true});
            return [bake(),bake()];
        "#}));
        assert_eq!(ok["result"],json!([["FINISHED"],["FINISHED"]]));
        let err=s.call("script.run",json!({"code":r#"
            const uv=C.active_object.data.uv_layers.active.uv;
            for(let i=0;i<4;i++)uv[i].vector=[[0,0],[.001,0],[.001,.001],[0,.001]][i];
            return bpy.ops.object.bake({type:"NORMAL",use_clear:true});
        "#})).unwrap_err();
        assert!(err.message.contains("0 texels") && err.message.contains("Sheet") && err.message.contains("Map"),"{err:?}");
    })).total_generation_timeout_ms(Some(SCENE_BUDGET_MS)).property_id("P-GAME-5").seed(4195).runs(12).check();
}

#[test]
fn render_uv_is_checked_when_edit_layer_differs() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
            const mesh=D.meshes.new("Mesh"); mesh.from_pydata([[0,0,0],[1,0,0],[0,1,0]],[],[[0,1,2]]);
            C.scene.collection.objects.link(D.objects.new("Wall",mesh));
            const edit=mesh.uv_layers.new({name:"Edit"}),render=mesh.uv_layers.new({name:"Render"});
            edit.uv[0].vector=[0,0];edit.uv[1].vector=[1,0];edit.uv[2].vector=[0,1];
            for(const l of render.uv)l.vector=[.5,.5];
            mesh.uv_layers.active_index=0;render.active_render=true;
            const m=D.materials.new("M");m.use_nodes=true;mesh.materials.append(m);
            const nt=m.node_tree,t=nt.nodes.new("ShaderNodeTexImage");
            t.image=D.images.new("Noise",4,4,{float_buffer:true}); t.image.pixels[20]=1;
            nt.links.new(t.outputs["Color"],nt.nodes.get("Principled BSDF").inputs["Base Color"]);
        "#);
        let out = s.ok("scene.lint", json!({}));
        assert_eq!(out["errors"], 1, "{out}");
        assert_eq!(out["findings"][0]["uv_map"], "Render");
    });
}

#[test]
fn millimetre_scene_rounding_does_not_promote_a_half_mm_joint() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
            C.scene.unit_settings.system="METRIC";
            C.scene.unit_settings.scale_length=.001;
            for(const x of [0,1.5])bpy.ops.mesh.primitive_cube_add({size:2,location:[x,0,0]});
        "#);
        let out = s.ok("scene.lint", json!({"include_static":true}));
        let hit = &out["findings"][0];
        assert_eq!(hit["kind"], "seam", "{out}");
        assert!((hit["depth_mm"]["max"].as_f64().unwrap() - 0.5).abs() < 1e-6);
        s.js("C.active_object.location=[1.49,0,0];");
        assert_eq!(
            s.ok("scene.lint", json!({"include_static":true}))["findings"][0]["kind"],
            "clipping"
        );
    });
}

#[test]
fn intrinsic_mapping_requires_identity_for_swatches() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
            const me=D.meshes.new("Mesh");me.from_pydata([[0,0,0],[1,0,0],[0,1,0]],[],[[0,1,2]]);
            C.scene.collection.objects.link(D.objects.new("Wall",me));
            const uv=me.uv_layers.new({name:"UV"}).uv;
            for(const l of uv)l.vector=[.25,.25];
            const m=D.materials.new("Paint");m.use_nodes=true;me.materials.append(m);
            const nt=m.node_tree,t=nt.nodes.new("ShaderNodeTexImage");t.name="Texture";
            t.image=D.images.new("Palette",16,16,{float_buffer:true});
            t.image.pixels[4*(4*16+12)]=1;
            nt.links.new(t.outputs["Color"],nt.nodes.get("Principled BSDF").inputs["Base Color"]);
        "#);
        assert_eq!(s.ok("scene.lint", json!({}))["errors"], 0);
        for change in ["translation=[.5,0,0]", "scale=[3,1,1]", "rotation=[0,0,1]"] {
            s.js(&format!("const m=D.materials['Paint'].node_tree.nodes['Texture'].texture_mapping; m.translation=[0,0,0];m.scale=[1,1,1];m.{change};"));
            assert_eq!(
                s.ok("scene.lint", json!({}))["findings"][0]["kind"],
                "uv_collapsed",
                "{change}"
            );
        }
    });
}

#[test]
fn vertex_color_is_exempt_until_the_shader_also_uses_uvs() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
            const me=D.meshes.new("Mesh");me.from_pydata([[0,0,0],[1,0,0],[0,1,0]],[],[[0,1,2]]);
            C.scene.collection.objects.link(D.objects.new("Wall",me));
            me.color_attributes.new({name:"Paint",type:"BYTE_COLOR",domain:"CORNER"});
            for(const l of me.uv_layers.new({name:"UV"}).uv)l.vector=[.25,.25];
            const m=D.materials.new("M");m.use_nodes=true;me.materials.append(m);
            const nt=m.node_tree, attr=nt.nodes.new("ShaderNodeAttribute");attr.attribute_name="Paint";
            nt.links.new(attr.outputs["Color"],nt.nodes.get("Principled BSDF").inputs["Base Color"]);
        "#);
        assert_eq!(s.ok("scene.lint", json!({}))["findings"], json!([]));
        s.js(r#"
            const nt=D.materials["M"].node_tree, uv=nt.nodes.new("ShaderNodeTexCoord");
            nt.links.new(uv.outputs["UV"],nt.nodes.get("Principled BSDF").inputs["Roughness"]);
        "#);
        assert_eq!(
            s.ok("scene.lint", json!({}))["findings"][0]["kind"],
            "uv_collapsed"
        );
    });
}

#[test]
fn vertex_color_does_not_hide_uv_inputs_of_nested_shader_instances() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let result = s.js(r#"
            const me=D.meshes.new("Mesh");me.from_pydata([[0,0,0],[1,0,0],[0,1,0]],[],[[0,1,2]]);
            C.scene.collection.objects.link(D.objects.new("Panel",me));
            me.color_attributes.new({name:"Paint",type:"BYTE_COLOR",domain:"CORNER"});
            for(const loop of me.uv_layers.new({name:"UV"}).uv)loop.vector=[.5,.5];
            const m=D.materials.new("M");m.use_nodes=true;me.materials.append(m);
            const nt=m.node_tree, attr=nt.nodes.new("ShaderNodeAttribute");attr.attribute_name="Paint";
            const bsdf=nt.nodes.get("Principled BSDF");
            nt.links.new(attr.outputs["Color"],bsdf.inputs["Base Color"]);
            function group(parent) {
             const g=D.node_groups.new("Nested","ShaderNodeTree");
             for(const io of ["INPUT","OUTPUT"])g.interface.new_socket({name:"Value",in_out:io,socket_type:"NodeSocketVector"});
             const src=g.nodes.new("NodeGroupInput"),dst=g.nodes.new("NodeGroupOutput");
             const instance=parent.nodes.new("ShaderNodeGroup");instance.node_tree=g;
             return {g,src,dst,instance};
            }
            const a=group(nt),b=group(a.g);
            const noise=b.g.nodes.new("ShaderNodeTexNoise");
            b.g.links.new(b.src.outputs[0],noise.inputs["Vector"]);
            b.g.links.new(noise.outputs["Color"],b.dst.inputs[0]);
            a.g.links.new(a.src.outputs[0],b.instance.inputs[0]);
            a.g.links.new(b.instance.outputs[0],a.dst.inputs[0]);
            nt.links.new(a.instance.outputs[0],bsdf.inputs["Roughness"]);
            const before=await ba.scene.lint({});
            nt.links.new(nt.nodes.new("ShaderNodeTexCoord").outputs["UV"],a.instance.inputs[0]);
            const after=await ba.scene.lint({});
            const img=b.g.nodes.new("ShaderNodeTexImage");
            img.image=D.images.new("Grid",8,8,{float_buffer:true}); img.image.pixels[4*(4*8+4)]=1;
            b.g.links.new(b.src.outputs[0],img.inputs["Vector"]);
            b.g.links.new(img.outputs["Color"],b.dst.inputs[0]);
            return [before,after,await ba.scene.lint({})];
        "#);
        assert_eq!(result[0]["findings"], json!([]));
        for i in [1, 2] {
            assert_eq!(result[i]["findings"][0]["kind"], "uv_collapsed", "{result}");
        }
    });
}
