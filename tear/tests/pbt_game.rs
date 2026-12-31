#[path = "support/scene.rs"]
mod scene;
use ba_core::dom::Kind;
use glam::{Mat4, Quat, Vec3};
use scene::{Scene, shared_engine};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;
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

// ---------------------------------------------------------------------------
// Adversarial glTF/GLB and USD exchange properties
// ---------------------------------------------------------------------------

struct GlbDoc {
    json: Value,
    bin: Vec<u8>,
}

fn read_glb(path: &Path) -> GlbDoc {
    let bytes = std::fs::read(path).unwrap();
    let container = ba_commands::native_assets_ops::gltf::container(&bytes).unwrap();
    GlbDoc {
        json: container.json,
        bin: container.bin.unwrap_or_default(),
    }
}

fn accessor_f32(doc: &GlbDoc, index: u64, width: usize) -> Vec<Vec<f32>> {
    let accessor = &doc.json["accessors"][index as usize];
    assert_eq!(accessor["componentType"], 5126, "accessor {index}");
    let count = accessor["count"].as_u64().unwrap() as usize;
    let view = &doc.json["bufferViews"][accessor["bufferView"].as_u64().unwrap() as usize];
    let view_offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
    let accessor_offset = accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = view["byteStride"]
        .as_u64()
        .map_or(width * 4, |stride| stride as usize);
    let mut values = Vec::with_capacity(count);
    for item in 0..count {
        let base = view_offset + accessor_offset + item * stride;
        let mut row = Vec::with_capacity(width);
        for channel in 0..width {
            let at = base + channel * 4;
            row.push(f32::from_le_bytes(doc.bin[at..at + 4].try_into().unwrap()));
        }
        values.push(row);
    }
    values
}

fn accessor_u16x4(doc: &GlbDoc, index: u64) -> Vec<[u16; 4]> {
    let accessor = &doc.json["accessors"][index as usize];
    let component = accessor["componentType"].as_u64().unwrap();
    let size = match component {
        5121 => 1usize,
        5123 => 2usize,
        other => panic!("unexpected JOINTS componentType {other}"),
    };
    let count = accessor["count"].as_u64().unwrap() as usize;
    let view = &doc.json["bufferViews"][accessor["bufferView"].as_u64().unwrap() as usize];
    let view_offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
    let accessor_offset = accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = view["byteStride"]
        .as_u64()
        .map_or(4 * size, |stride| stride as usize);
    let mut values = Vec::with_capacity(count);
    for item in 0..count {
        let base = view_offset + accessor_offset + item * stride;
        let mut row = [0u16; 4];
        for (channel, slot) in row.iter_mut().enumerate() {
            let at = base + channel * size;
            *slot = if size == 1 {
                u16::from(doc.bin[at])
            } else {
                u16::from_le_bytes([doc.bin[at], doc.bin[at + 1]])
            };
        }
        values.push(row);
    }
    values
}

fn node_local_matrix(node: &Value) -> Mat4 {
    if let Some(matrix) = node["matrix"].as_array() {
        let numbers: Vec<f32> = matrix
            .iter()
            .map(|value| value.as_f64().unwrap() as f32)
            .collect();
        let array: [f32; 16] = numbers.try_into().expect("16 matrix entries");
        return Mat4::from_cols_array(&array);
    }
    let vec3 = |key: &str, default: Vec3| {
        node[key].as_array().map_or(default, |values| {
            Vec3::new(
                values[0].as_f64().unwrap() as f32,
                values[1].as_f64().unwrap() as f32,
                values[2].as_f64().unwrap() as f32,
            )
        })
    };
    let translation = vec3("translation", Vec3::ZERO);
    let scale = vec3("scale", Vec3::ONE);
    let rotation = node["rotation"]
        .as_array()
        .map_or(Quat::IDENTITY, |values| {
            Quat::from_xyzw(
                values[0].as_f64().unwrap() as f32,
                values[1].as_f64().unwrap() as f32,
                values[2].as_f64().unwrap() as f32,
                values[3].as_f64().unwrap() as f32,
            )
        });
    Mat4::from_scale_rotation_translation(scale, rotation, translation)
}

fn parent_indices(nodes: &[Value]) -> Vec<Option<usize>> {
    let mut parents = vec![None; nodes.len()];
    for (index, node) in nodes.iter().enumerate() {
        if let Some(children) = node["children"].as_array() {
            for child in children {
                parents[child.as_u64().unwrap() as usize] = Some(index);
            }
        }
    }
    parents
}

fn node_world_matrix(nodes: &[Value], parents: &[Option<usize>], index: usize) -> Mat4 {
    let mut chain = vec![index];
    let mut current = index;
    while let Some(parent) = parents[current] {
        chain.push(parent);
        current = parent;
    }
    let mut matrix = Mat4::IDENTITY;
    for &node in chain.iter().rev() {
        matrix *= node_local_matrix(&nodes[node]);
    }
    matrix
}

const GAME_MESH_NAME: &str = "Cuerpo_ñ_片";
const GAME_RIG_NAME: &str = "Rig_é_骨";
const GAME_BONES: [&str; 4] = ["Root_ñ", "Mid_骨", "Tip_é", "Leaf_片"];

#[tear_pbt::test(profile = "pr")]
fn gltf_multi_uv_skinned_rig_roundtrip() {
    const POSITIONS: [[f32; 3]; 6] = [
        [-0.5, -0.5, 0.0],
        [0.5, -0.5, 0.0],
        [0.0, 0.5, 0.0],
        [1.5, -0.5, 0.0],
        [2.5, -0.5, 0.0],
        [2.0, 0.5, 0.0],
    ];
    const UV_LAYERS: [[[f32; 2]; 6]; 3] = [
        [
            [0.0, 0.0],
            [0.25, 0.125],
            [0.5, 0.25],
            [0.375, 0.625],
            [0.75, 0.5],
            [0.875, 0.75],
        ],
        [
            [0.125, 0.25],
            [0.375, 0.5],
            [0.625, 0.75],
            [0.875, 0.125],
            [0.25, 0.875],
            [0.5, 0.375],
        ],
        [
            [-0.25, 1.25],
            [1.5, -0.5],
            [0.0, 1.125],
            [0.25, 0.875],
            [1.25, 0.125],
            [0.625, 0.5],
        ],
    ];
    const COLORS: [[f32; 4]; 6] = [
        [0.25, 0.5, 0.75, 1.0],
        [0.5, 0.25, 0.125, 1.0],
        [0.125, 0.75, 0.5, 1.0],
        [0.75, 0.5, 0.25, 1.0],
        [0.375, 0.625, 0.875, 1.0],
        [0.875, 0.125, 0.625, 1.0],
    ];
    property(
        r#gen::tuple((
            r#gen::i32_range(1..=9),
            r#gen::i32_range(1..=9),
            r#gen::i32_range(1..=9),
            r#gen::i32_range(1..=9),
            r#gen::i32_range(10..=25),
            r#gen::i32_range(5..=20),
            r#gen::i32_range(-180..=180),
        )),
        |_, (a, b, c, d, sx_tenths, sy_tenths, angle_degrees)| {
            shared_engine(move |engine| {
                let raw_weights = [a as f32, b as f32, c as f32, d as f32];
                let weights: Vec<Vec<f32>> = (0..6)
                    .map(|vertex| {
                        let mut row: Vec<f32> = (0..4)
                            .map(|bone| {
                                raw_weights[(bone + vertex) % 4]
                                    * (1 + ((vertex * 3 + bone * 5) % 7)) as f32
                            })
                            .collect();
                        let sum: f32 = row.iter().sum();
                        for weight in &mut row {
                            *weight /= sum;
                        }
                        row
                    })
                    .collect();
                let per_bone: Vec<Vec<f32>> = (0..4)
                    .map(|bone| weights.iter().map(|row| row[bone]).collect())
                    .collect();
                let scale = [
                    sx_tenths as f32 / 10.0,
                    sy_tenths as f32 / 10.0,
                    1.25,
                ];
                let angle = (angle_degrees as f32).to_radians();
                let location = [0.5_f32, -1.2, 2.0];
                let dir = tempfile::tempdir().unwrap();
                let out = dir.path().join("rig.glb");
                let exported = {
                    let mut s = Scene::new(engine);
                let positions_flat: Vec<f32> = POSITIONS.iter().flatten().copied().collect();
                let normals_flat: Vec<f32> = (0..6).flat_map(|_| [0.0_f32, 0.0, 1.0]).collect();
                let uv_flat = |layer: usize| -> Vec<f32> {
                    UV_LAYERS[layer].iter().flatten().copied().collect()
                };
                let colors_flat: Vec<f32> = COLORS.iter().flatten().copied().collect();
                s.ok(
                    "mesh.from_buffers",
                    json!({
                        "name": GAME_MESH_NAME,
                        "positions": positions_flat,
                        "indices": [0, 1, 2, 3, 4, 5],
                        "normals": normals_flat,
                        "uvs": {
                            "UV0": uv_flat(0),
                            "UV1": uv_flat(1),
                            "UV2": uv_flat(2),
                        },
                        "colors": colors_flat,
                    }),
                );
                let source_object = s.engine.find(Kind::Object, GAME_MESH_NAME).unwrap();
                s.engine.set_vec(source_object, "location", &location).unwrap();
                s.engine
                    .set_vec(source_object, "rotation_euler", &[0., 0., angle])
                    .unwrap();
                s.engine.set_vec(source_object, "scale", &scale).unwrap();
                let armature_data = s.engine.create(Kind::Armature, "RigData").unwrap();
                let source_rig = s
                    .engine
                    .create_object(GAME_RIG_NAME, Some(armature_data))
                    .unwrap();
                let mut parent_bone = None;
                for (index, bone_name) in GAME_BONES.iter().enumerate() {
                    let head = [0.0_f32, 0.0, index as f32];
                    let tail = [0.0_f32, 0.0, (index + 1) as f32];
                    let bone = s
                        .engine
                        .create_bone(armature_data, bone_name, head, tail, parent_bone)
                        .unwrap();
                    parent_bone = Some(bone);
                }
                let groups: Vec<(String, Vec<i32>, Vec<f32>)> = GAME_BONES
                    .iter()
                    .zip(per_bone)
                    .map(|(name, values)| (name.to_string(), (0..6).collect(), values))
                    .collect();
                s.engine
                    .vertex_groups_assign_batch(source_object, &groups)
                    .unwrap();
                let modifier = s
                    .engine
                    .create_modifier(source_object, "ARMATURE", "Armature")
                    .unwrap();
                s.engine
                    .set_ptr(modifier, "object", Some(source_rig))
                    .unwrap();
                s.engine.depsgraph_update().unwrap();

                    s.ok(
                        "asset.export",
                        json!({
                            "path": out.to_string_lossy(),
                            "objects": [GAME_MESH_NAME],
                            "export_vertex_color": "ACTIVE",
                            "export_all_vertex_colors": true,
                        }),
                    )
                };
                assert_eq!(exported["format"], "glb");
                assert!(exported["bytes"].as_u64().unwrap() > 0);

                let glb = read_glb(&out);
                let nodes = glb.json["nodes"].as_array().unwrap();
                let mesh_node_index = nodes
                    .iter()
                    .position(|node| node["mesh"].is_u64())
                    .expect("mesh node exported");
                assert_eq!(nodes[mesh_node_index]["name"], GAME_MESH_NAME);
                let skin = &glb.json["skins"][0];
                assert_eq!(skin["name"], GAME_RIG_NAME);
                let skin_joint_nodes = skin["joints"].as_array().unwrap();
                assert_eq!(skin_joint_nodes.len(), 4);
                let joint_names: Vec<&str> = skin_joint_nodes
                    .iter()
                    .map(|index| {
                        nodes[index.as_u64().unwrap() as usize]["name"]
                            .as_str()
                            .unwrap()
                    })
                    .collect();
                let parents = parent_indices(nodes);
                let node_of_bone: HashMap<&str, usize> = GAME_BONES
                    .iter()
                    .map(|&name| {
                        let node = skin_joint_nodes
                            .iter()
                            .map(|index| index.as_u64().unwrap() as usize)
                            .find(|&index| nodes[index]["name"] == name)
                            .unwrap();
                        (name, node)
                    })
                    .collect();
                let expected_parents: [Option<&str>; 4] = [
                    None,
                    Some("Root_ñ"),
                    Some("Mid_骨"),
                    Some("Tip_é"),
                ];
                for (&name, expected_parent) in GAME_BONES.iter().zip(expected_parents) {
                    let node = node_of_bone[name];
                    let parent_name = parents[node].map(|parent| nodes[parent]["name"].as_str().unwrap());
                    assert_eq!(parent_name, expected_parent, "parent of bone {name}");
                }
                let ibm_index = skin["inverseBindMatrices"].as_u64().unwrap();
                let ibm = accessor_f32(&glb, ibm_index, 16);
                assert_eq!(ibm.len(), 4);
                for (joint, matrix) in ibm.iter().enumerate() {
                    let array: [f32; 16] = matrix.clone().try_into().unwrap();
                    assert!(array.iter().all(|value| value.is_finite()), "IBM {joint} finite");
                    let inverse = Mat4::from_cols_array(&array);
                    let node = skin_joint_nodes[joint].as_u64().unwrap() as usize;
                    let world = node_world_matrix(nodes, &parents, node);
                    let product = inverse * world;
                    for column in 0..4 {
                        for row in 0..4 {
                            let expected = if column == row { 1.0 } else { 0.0 };
                            let actual = product.col(column)[row];
                            assert!(
                                (actual - expected).abs() < 2e-3,
                                "IBM[{joint}] * joint world at ({row},{column}) = {actual}, expected {expected}"
                            );
                        }
                    }
                }

                let primitives = glb.json["meshes"][0]["primitives"].as_array().unwrap();
                assert_eq!(primitives.len(), 1);
                let attributes = &primitives[0]["attributes"];
                for key in [
                    "POSITION",
                    "NORMAL",
                    "TEXCOORD_0",
                    "TEXCOORD_1",
                    "TEXCOORD_2",
                    "COLOR_0",
                    "JOINTS_0",
                    "WEIGHTS_0",
                ] {
                    assert!(attributes[key].is_u64(), "missing attribute {key}: {attributes}");
                }
                let raw_positions = accessor_f32(&glb, attributes["POSITION"].as_u64().unwrap(), 3);
                let raw_normals = accessor_f32(&glb, attributes["NORMAL"].as_u64().unwrap(), 3);
                let raw_uvs: Vec<Vec<Vec<f32>>> = (0..3)
                    .map(|layer| {
                        accessor_f32(
                            &glb,
                            attributes[format!("TEXCOORD_{layer}")].as_u64().unwrap(),
                            2,
                        )
                    })
                    .collect();
                let raw_colors = accessor_f32(&glb, attributes["COLOR_0"].as_u64().unwrap(), 4);
                let raw_joints =
                    accessor_u16x4(&glb, attributes["JOINTS_0"].as_u64().unwrap());
                let raw_weights = accessor_f32(&glb, attributes["WEIGHTS_0"].as_u64().unwrap(), 4);
                assert_eq!(raw_positions.len(), 6);
                assert_eq!(raw_normals.len(), 6);
                assert_eq!(raw_colors.len(), 6);
                assert_eq!(raw_joints.len(), 6);
                assert_eq!(raw_weights.len(), 6);
                for layer in &raw_uvs {
                    assert_eq!(layer.len(), 6);
                }
                let object_matrix = Mat4::from_scale_rotation_translation(
                    Vec3::new(scale[0], scale[1], scale[2]),
                    Quat::from_rotation_z(angle),
                    Vec3::new(location[0], location[1], location[2]),
                );
                let world_positions: Vec<Vec3> = POSITIONS
                    .iter()
                    .map(|position| {
                        object_matrix.transform_point3(Vec3::from_array(*position))
                    })
                    .collect();
                let mut authored_of_raw = [0usize; 6];
                for raw in 0..6 {
                    let position = Vec3::new(
                        raw_positions[raw][0],
                        raw_positions[raw][1],
                        raw_positions[raw][2],
                    );
                    let authored = world_positions
                        .iter()
                        .enumerate()
                        .find(|(_, world)| {
                            let y_up = Vec3::new(world.x, world.z, -world.y);
                            (y_up - position).length() < 1e-3
                        })
                        .map(|(index, _)| index)
                        .unwrap_or_else(|| {
                            panic!("raw vertex {raw} at {position:?} matches no authored world vertex {world_positions:?}")
                        });
                    authored_of_raw[raw] = authored;
                    for (layer, raw_uvs) in raw_uvs.iter().enumerate() {
                        let expected = UV_LAYERS[layer][authored];
                        let got = &raw_uvs[raw];
                        assert!(
                            (got[0] - expected[0]).abs() < 1e-5
                                && (got[1] - (1. - expected[1])).abs() < 1e-5,
                            "TEXCOORD_{layer} raw {raw}: got {got:?}, expected ({}, {})",
                            expected[0],
                            1. - expected[1]
                        );
                    }
                    let color = raw_colors[raw]
                        .iter()
                        .zip(COLORS[authored])
                        .all(|(got, expected)| (got - expected).abs() < 1e-5);
                    assert!(color, "COLOR_0 raw {raw}: encoded {:?}", raw_colors[raw]);
                    let normal = Vec3::new(
                        raw_normals[raw][0],
                        raw_normals[raw][1],
                        raw_normals[raw][2],
                    );
                    assert!(
                        (normal.length() - 1.0).abs() < 1e-4,
                        "NORMAL raw {raw} not unit: {normal:?}"
                    );
                    let mut total = 0.0_f32;
                    let mut seen = [false; 4];
                    for lane in 0..4 {
                        let joint = raw_joints[raw][lane] as usize;
                        let weight = raw_weights[raw][lane];
                        assert!(weight.is_finite() && weight >= 0.0);
                        total += weight;
                        if weight > 1e-6 {
                            assert!(!seen[joint], "duplicate joint {joint} on raw vertex {raw}");
                            seen[joint] = true;
                        }
                        let bone_name = joint_names[joint];
                        let bone = GAME_BONES
                            .iter()
                            .position(|&name| name == bone_name)
                            .unwrap();
                        let expected = weights[authored][bone];
                        assert!(
                            (weight - expected).abs() < 2e-4,
                            "WEIGHTS_0 raw {raw} joint {bone_name}: got {weight}, expected {expected}"
                        );
                    }
                    assert!((total - 1.0).abs() < 1e-4, "weight sum raw {raw}: {total}");
                    assert!(seen.iter().all(|&influence| influence), "raw {raw} has <4 influences");
                }

                let mut dst_engine = ba_commands::NativeEngine::new().unwrap();
                let mut dst = Scene::new(&mut dst_engine);
                let imported = dst.ok(
                    "asset.import",
                    json!({"path": out.to_string_lossy()}),
                );
                assert_eq!(imported["datablocks"]["armatures"], json!([GAME_RIG_NAME]));

                let mesh_object = dst_engine.find(Kind::Object, GAME_MESH_NAME).unwrap();
                let rig_object = dst_engine.find(Kind::Object, GAME_RIG_NAME).unwrap();
                let modifiers = dst_engine.modifiers(mesh_object).unwrap();
                assert_eq!(modifiers.len(), 1);
                assert_eq!(dst_engine.modifier_kind(modifiers[0]).unwrap(), "ARMATURE");
                assert_eq!(dst_engine.ptr(modifiers[0], "object").unwrap(), Some(rig_object));

                let armature = dst_engine.ptr(rig_object, "data").unwrap().unwrap();
                let bones = dst_engine.bones(armature).unwrap();
                assert_eq!(bones.len(), 4);
                for (name, expected_parent) in GAME_BONES.iter().zip(expected_parents) {
                    let bone = dst_engine.find_bone(armature, name).unwrap();
                    let (_, _, _, _, _, parent) = dst_engine.edit_bone_info(bone).unwrap();
                    let parent_name = parent.map(|handle| {
                        dst_engine.value(handle).unwrap().string("name").to_owned()
                    });
                    assert_eq!(parent_name.as_deref(), expected_parent, "reimported parent of {name}");
                }

                let group_names = dst_engine.mesh_vertex_group_names(mesh_object).unwrap();
                assert_eq!(group_names.len(), 4, "{group_names:?}");
                let mut group_weights: HashMap<&str, Vec<f32>> = HashMap::new();
                for name in &group_names {
                    let values = dst_engine
                        .mesh_vertex_group_weights(mesh_object, name)
                        .unwrap();
                    assert_eq!(values.len(), 6, "weights of {name}");
                    group_weights.insert(name.as_str(), values);
                }
                for &bone_name in &GAME_BONES {
                    assert!(group_weights.contains_key(bone_name), "missing group {bone_name}: {group_names:?}");
                }
                let mesh = dst_engine.mesh_read(mesh_object).unwrap();
                assert_eq!(mesh.positions.len(), 6);
                assert_eq!(mesh.corner_verts.len(), 6);
                assert_eq!(mesh.uv_maps.len(), 3, "{:?}", mesh.uv_maps.iter().map(|m| &m.name).collect::<Vec<_>>());
                let layer_names = ["UVMap", "UVMap.001", "UVMap.002"];
                for (layer_index, layer_name) in layer_names.iter().enumerate() {
                    let layer = mesh.uv_map(layer_name).unwrap_or_else(|| {
                        panic!(
                            "missing UV layer {layer_name}: {:?}",
                            mesh.uv_maps.iter().map(|m| &m.name).collect::<Vec<_>>()
                        )
                    });
                    assert_eq!(layer.domain, ba_data_abi::blend::mesh::MeshDomain::Corner);
                    assert_eq!(layer.values.len(), 6);
                    for corner in 0..6 {
                        let raw_vertex = mesh.corner_verts[corner] as usize;
                        let authored = authored_of_raw[raw_vertex];
                        let got = layer.values[corner];
                        let expected = UV_LAYERS[layer_index][authored];
                        assert!(
                            (got[0] - expected[0]).abs() < 1e-5
                                && (got[1] - expected[1]).abs() < 1e-5,
                            "imported {layer_name} corner {corner}: got {got:?}, expected {expected:?}"
                        );
                    }
                }
                let color_layer = mesh
                    .colors
                    .iter()
                    .find(|layer| layer.domain == ba_data_abi::blend::mesh::MeshDomain::Corner)
                    .expect("imported corner colour layer");
                assert_eq!(color_layer.values.len(), 6);
                for corner in 0..6 {
                    let raw_vertex = mesh.corner_verts[corner] as usize;
                    let authored = authored_of_raw[raw_vertex];
                    for (got, expected) in color_layer.values[corner].iter().zip(COLORS[authored]) {
                        assert!(
                            (got - expected).abs() < 1e-4,
                            "imported colour corner {corner}: got {:?}, expected {:?}",
                            color_layer.values[corner],
                            COLORS[authored]
                        );
                    }
                }
                for raw in 0..6 {
                    let authored = authored_of_raw[raw];
                    let mut total = 0.0_f32;
                    for (bone, &bone_name) in GAME_BONES.iter().enumerate() {
                        let weight = group_weights[bone_name][raw];
                        total += weight;
                        assert!(
                            (weight - weights[authored][bone]).abs() < 2e-4,
                            "imported group {bone_name} vertex {raw}: got {weight}, expected {}",
                            weights[authored][bone]
                        );
                    }
                    assert!((total - 1.0).abs() < 1e-4, "imported weight sum vertex {raw}: {total}");
                }
                let evaluated = dst_engine.evaluated_mesh_named(GAME_MESH_NAME).unwrap();
                assert_eq!(evaluated.positions.len(), 6);
                for (raw, world) in evaluated.positions.iter().enumerate() {
                    let authored = authored_of_raw[raw];
                    let expected = world_positions[authored];
                    let got = Vec3::from_array(*world);
                    assert!(
                        (got - expected).length() < 3e-3,
                        "evaluated rest vertex {raw}: got {got:?}, expected {expected:?}"
                    );
                }
            });
        },
    )
    .total_generation_timeout_ms(Some(SCENE_BUDGET_MS))
    .property_id("P-GAME-6")
    .title("GLB multi-UV skinned rig round-trips bone hierarchy, bind matrices, four-weight sums and vertex attributes through non-uniform scale")
    .seed(4196)
    .runs(4)
    .check();
}

#[test]
fn gltf_duplicate_unicode_nodes_and_corrupt_inputs_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let bin: Vec<u8> = [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let duplicate_json = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "Dup_片", "mesh": 0, "translation": [0.0, 0.0, 0.0]},
            {"name": "Dup_片", "mesh": 0, "translation": [2.0, 0.0, 0.0]},
        ],
        "meshes": [{
            "name": "Shared",
            "primitives": [{"attributes": {"POSITION": 0}}],
        }],
        "accessors": [{
            "bufferView": 0,
            "componentType": 5126,
            "count": 3,
            "type": "VEC3",
            "min": [0.0, 0.0, 0.0],
            "max": [1.0, 1.0, 0.0],
        }],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
        "buffers": [{"byteLength": 36}],
    });
    let duplicate_path = dir.path().join("duplicates.glb");
    std::fs::write(
        &duplicate_path,
        ba_commands::native_assets_ops::gltf::pack(&duplicate_json, &bin).unwrap(),
    )
    .unwrap();

    let mut dst_engine = ba_commands::NativeEngine::new().unwrap();
    let imported = {
        let mut dst = Scene::new(&mut dst_engine);
        dst.ok(
            "asset.import",
            json!({"path": duplicate_path.to_string_lossy()}),
        )
    };
    assert_eq!(
        imported["datablocks"]["meshes"].as_array().unwrap().len(),
        2
    );
    let duplicate_objects: Vec<_> = dst_engine
        .items(Kind::Object)
        .into_iter()
        .filter_map(|handle| {
            let value = dst_engine.value(handle).unwrap();
            let name = value.id_name().to_owned();
            name.starts_with("Dup_片").then_some((name, handle))
        })
        .collect();
    assert_eq!(duplicate_objects.len(), 2, "{duplicate_objects:?}");
    let mut names: Vec<String> = duplicate_objects
        .iter()
        .map(|(name, _)| name.clone())
        .collect();
    names.sort();
    names.dedup();
    assert_eq!(
        names.len(),
        2,
        "duplicate node names were collapsed: {names:?}"
    );
    let mut locations: Vec<f32> = duplicate_objects
        .iter()
        .map(|(_, handle)| {
            dst_engine
                .get_json(*handle, "location")
                .unwrap()
                .as_array()
                .unwrap()[0]
                .as_f64()
                .unwrap() as f32
        })
        .collect();
    locations.sort_by(f32::total_cmp);
    assert!(
        (locations[0] - 0.0).abs() < 1e-5 && (locations[1] - 2.0).abs() < 1e-5,
        "{locations:?}"
    );

    let simple_json = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "Tri", "mesh": 0}],
        "meshes": [{
            "name": "Tri",
            "primitives": [{"attributes": {"POSITION": 0}}],
        }],
        "accessors": [{
            "bufferView": 0,
            "componentType": 5126,
            "count": 3,
            "type": "VEC3",
            "min": [0.0, 0.0, 0.0],
            "max": [1.0, 1.0, 0.0],
        }],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
        "buffers": [{"byteLength": 36}],
    });
    let valid_glb = ba_commands::native_assets_ops::gltf::pack(&simple_json, &bin).unwrap();
    let valid_path = dir.path().join("valid.glb");
    std::fs::write(&valid_path, &valid_glb).unwrap();
    let mut probe_engine = ba_commands::NativeEngine::new().unwrap();
    let valid = {
        let mut probe = Scene::new(&mut probe_engine);
        probe.ok(
            "asset.import",
            json!({"path": valid_path.to_string_lossy()}),
        )
    };
    assert_eq!(valid["datablocks"]["objects"], json!(["Tri"]));
    let probe_mesh = probe_engine.find(Kind::Object, "Tri").unwrap();
    assert_eq!(
        probe_engine.mesh_read(probe_mesh).unwrap().positions.len(),
        3
    );

    let mut corrupt_gltf = vec![
        ("empty.glb", Vec::new()),
        ("truncated.glb", valid_glb[..valid_glb.len() / 2].to_vec()),
        ("magic.glb", {
            let mut bytes = valid_glb.clone();
            bytes[..4].copy_from_slice(b"NOPE");
            bytes
        }),
        ("version.glb", {
            let mut bytes = valid_glb.clone();
            bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
            bytes
        }),
        ("length.glb", {
            let mut bytes = valid_glb.clone();
            let wrong = (bytes.len() as u32) + 4;
            bytes[8..12].copy_from_slice(&wrong.to_le_bytes());
            bytes
        }),
        ("json.glb", {
            let mut bytes = valid_glb.clone();
            bytes[20] = b'X';
            bytes
        }),
        ("bad.gltf", b"{not json".to_vec()),
        (
            "empty_scene.glb",
            ba_commands::native_assets_ops::gltf::pack(
                &json!({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{}]}),
                &[],
            )
            .unwrap(),
        ),
    ];
    let mut dst = Scene::new(&mut dst_engine);
    let objects_before = dst.engine.items(Kind::Object).len();
    let meshes_before = dst.engine.items(Kind::Mesh).len();
    for (name, bytes) in corrupt_gltf.drain(..) {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        let error = dst
            .call("asset.import", json!({"path": path.to_string_lossy()}))
            .unwrap_err();
        assert!(!error.message.is_empty(), "{name}");
        assert_eq!(
            dst.engine.items(Kind::Object).len(),
            objects_before,
            "{name} added objects"
        );
        assert_eq!(
            dst.engine.items(Kind::Mesh).len(),
            meshes_before,
            "{name} added meshes"
        );
    }

    let corrupt_usd: Vec<(&str, Vec<u8>)> = vec![
        ("empty.usda", b"#usda 1.0\n".to_vec()),
        ("bad.usda", b"not a usda file".to_vec()),
        ("utf8.usda", vec![0xff, 0xfe, 0x00]),
        ("usdc.usda", b"PXR-USDC\x00\x00".to_vec()),
        (
            "truncated.usda",
            b"#usda 1.0\ndef Mesh \"Broken\"\n{\n    point3f[] points = [".to_vec(),
        ),
    ];
    for (name, bytes) in corrupt_usd {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        let error = dst
            .call("asset.import", json!({"path": path.to_string_lossy()}))
            .unwrap_err();
        assert!(!error.message.is_empty(), "{name}");
        assert_eq!(
            dst.engine.items(Kind::Object).len(),
            objects_before,
            "{name} added objects"
        );
        assert_eq!(
            dst.engine.items(Kind::Mesh).len(),
            meshes_before,
            "{name} added meshes"
        );
    }
    drop(dst);

    let mut empty_engine = ba_commands::NativeEngine::new().unwrap();
    let mut empty_scene = Scene::new(&mut empty_engine);
    let empty_mesh = empty_scene.engine.create(Kind::Mesh, "Empty").unwrap();
    empty_scene
        .engine
        .create_object("Empty", Some(empty_mesh))
        .unwrap();
    for extension in ["glb", "usda"] {
        let path = dir.path().join(format!("empty_mesh.{extension}"));
        match empty_scene.call(
            "asset.export",
            json!({
                "path": path.to_string_lossy(),
                "objects": ["Empty"],
                "export_cameras": false,
                "export_lights": false,
            }),
        ) {
            Ok(_) => {
                let mut target_engine = ba_commands::NativeEngine::new().unwrap();
                let mut target = Scene::new(&mut target_engine);
                let before = target.engine.items(Kind::Object).len();
                let error = target
                    .call("asset.import", json!({"path": path.to_string_lossy()}))
                    .unwrap_err();
                assert!(!error.message.is_empty(), "{extension}");
                assert_eq!(
                    target.engine.items(Kind::Object).len(),
                    before,
                    "{extension}"
                );
            }
            Err(error) => assert!(!error.message.is_empty(), "{extension}: {error:?}"),
        }
    }
}

#[test]
fn usd_roundtrip_preserves_uv_world_scale_and_resolves_name_collisions() {
    shared_engine(|engine| {
        let source_positions = [
            [
                [-0.5_f32, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.5, 0.5, 0.0],
                [-0.5, 0.5, 0.0],
            ],
            [
                [0.0_f32, 0.0, 0.25],
                [1.0, 0.0, 0.25],
                [1.0, 1.0, 0.25],
                [0.0, 1.0, 0.25],
            ],
        ];
        let source_uvs = [
            [[0.0_f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            [
                [0.25_f32, 0.125],
                [0.75, 0.125],
                [0.75, 0.625],
                [0.25, 0.625],
            ],
        ];
        let names = ["A-b", "A_b"];
        let transforms = [
            ([2.0_f32, 0.25, 1.5], 0.4_f32, [0.0_f32, 0.0, 0.0]),
            ([0.5_f32, 2.0, 1.75], -0.7_f32, [3.0_f32, 1.0, -2.0]),
        ];
        let expected_world: Vec<Vec<Vec3>> = (0..2)
            .map(|object| {
                let (scale, angle, location) = transforms[object];
                let matrix = Mat4::from_scale_rotation_translation(
                    Vec3::from_array(scale),
                    Quat::from_rotation_z(angle),
                    Vec3::from_array(location),
                );
                source_positions[object]
                    .iter()
                    .map(|position| matrix.transform_point3(Vec3::from_array(*position)))
                    .collect()
            })
            .collect();
        let expected_corner_uvs: Vec<[[f32; 2]; 6]> = (0..2)
            .map(|object| {
                let uv = source_uvs[object];
                [uv[0], uv[1], uv[2], uv[0], uv[2], uv[3]]
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("collision.usda");
        let exported = {
            let mut s = Scene::new(engine);
            for object in 0..2 {
                let positions: Vec<f32> =
                    source_positions[object].iter().flatten().copied().collect();
                let uvs: Vec<f32> = source_uvs[object].iter().flatten().copied().collect();
                s.ok(
                    "mesh.from_buffers",
                    json!({
                        "name": names[object],
                        "positions": positions,
                        "indices": [0, 1, 2, 0, 2, 3],
                        "uvs": {"UVMap": uvs},
                    }),
                );
            }
            let object_a = s.engine.find(Kind::Object, "A-b").unwrap();
            s.engine
                .set_vec(object_a, "location", &[0., 0., 0.])
                .unwrap();
            s.engine
                .set_vec(object_a, "rotation_euler", &[0., 0., 0.4])
                .unwrap();
            s.engine
                .set_vec(object_a, "scale", &[2., 0.25, 1.5])
                .unwrap();
            let object_b = s.engine.find(Kind::Object, "A_b").unwrap();
            s.engine
                .set_vec(object_b, "location", &[3., 1., -2.])
                .unwrap();
            s.engine
                .set_vec(object_b, "rotation_euler", &[0., 0., -0.7])
                .unwrap();
            s.engine
                .set_vec(object_b, "scale", &[0.5, 2., 1.75])
                .unwrap();
            s.engine.depsgraph_update().unwrap();
            s.ok(
                "asset.export",
                json!({
                    "path": path.to_string_lossy(),
                    "objects": ["A-b", "A_b"],
                }),
            )
        };
        assert_eq!(exported["format"], "usd");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with("#usda 1.0"), "{text}");
        assert!(text.contains("def Mesh \"A_b\""), "{text}");
        assert!(text.contains("def Mesh \"A_b_1\""), "{text}");
        assert!(text.contains("primvars:st"), "{text}");

        let mut target_engine = ba_commands::NativeEngine::new().unwrap();
        let mut target = Scene::new(&mut target_engine);
        let imported = target.ok("asset.import", json!({"path": path.to_string_lossy()}));
        let mut imported_meshes: Vec<String> = imported["datablocks"]["meshes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| name.as_str().unwrap().to_owned())
            .collect();
        imported_meshes.sort();
        assert_eq!(imported_meshes, ["A_b", "A_b_1"]);

        let mut matched = [false; 2];
        for name in ["A_b", "A_b_1"] {
            let object = target_engine.find(Kind::Object, name).unwrap();
            let mesh = target_engine.mesh_read(object).unwrap();
            assert_eq!(mesh.positions.len(), 4, "{name}");
            assert_eq!(mesh.corner_verts.len(), 6, "{name}");
            let source = (0..2)
                .find(|&candidate| {
                    (0..4).all(|vertex| {
                        let got = Vec3::from_array(mesh.positions[vertex]);
                        (got - expected_world[candidate][vertex]).length() < 1e-3
                    })
                })
                .unwrap_or_else(|| {
                    panic!("{name} positions {:?} match neither source", mesh.positions)
                });
            assert!(!matched[source], "source {source} matched twice");
            matched[source] = true;
            let layer = mesh
                .uv_map("UVMap")
                .unwrap_or_else(|| panic!("{name} missing UV layer"));
            assert_eq!(layer.values.len(), 6, "{name}");
            for corner in 0..6 {
                let got = layer.values[corner];
                let expected = expected_corner_uvs[source][corner];
                assert!(
                    (got[0] - expected[0]).abs() < 1e-5 && (got[1] - expected[1]).abs() < 1e-5,
                    "{name} corner {corner}: got {got:?}, expected {expected:?}"
                );
            }
        }
        assert!(matched[0] && matched[1]);
    });
}
