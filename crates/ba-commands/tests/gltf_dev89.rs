//! Integration coverage for complete, fast glTF export: multiple UV and
//! vertex-color layers, custom attributes, tangents, PBR maps, optics, extras
//! and the 26-mesh / 24-texture speed gate.

use ba_commands::{CommandContext, HandlerRegistry, SessionState, handlers::script};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::path::Path;
use std::time::Instant;

fn make_ctx<'a>(
    engine: &'a mut ba_commands::NativeEngine,
    state: &'a mut SessionState,
    cfg: &'a mut BaConfig,
    specs: &'a SpecRegistry,
    names: &'a [String],
) -> CommandContext<'a> {
    CommandContext {
        engine,
        state,
        config: cfg,
        registry: specs,
        registered_commands: names,
    }
}

fn script_json(ctx: &mut CommandContext<'_>, code: &str) -> Value {
    script::handle_run(ctx, &json!({"code": code}))
        .unwrap_or_else(|e| panic!("script failed: {e:?}"))["result"]
        .clone()
}

fn gltf_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    if path.extension().and_then(|s| s.to_str()) == Some("glb") {
        assert_eq!(&bytes[..4], b"glTF");
        let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        serde_json::from_slice(&bytes[20..20 + len]).unwrap()
    } else {
        serde_json::from_slice(&bytes).unwrap()
    }
}

fn export_gltf(
    engine: &mut ba_commands::NativeEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    specs: &SpecRegistry,
    names: &[String],
    path: &Path,
    options: Value,
) -> (f64, Value) {
    let mut options = options;
    options["filepath"] = json!(path.to_string_lossy());
    let code = format!(
        "return await bpy.ops.export_scene.gltf({});",
        serde_json::to_string(&options).unwrap()
    );
    let started = Instant::now();
    let mut ctx = make_ctx(engine, state, cfg, specs, names);
    let status = script_json(&mut ctx, &code);
    let elapsed = started.elapsed().as_secs_f64();
    assert!(
        status
            .as_array()
            .is_some_and(|s| s.iter().any(|x| x.as_str() == Some("FINISHED"))),
        "export did not finish: {status}"
    );
    let doc = gltf_json(path);
    (elapsed, doc)
}

fn assert_complete_document(doc: &Value) {
    let meshes = doc["meshes"].as_array().expect("meshes");
    assert_eq!(meshes.len(), 2, "{doc}");
    let quad_index = doc["nodes"]
        .as_array()
        .and_then(|nodes| nodes.iter().find(|node| node["name"] == "Quad"))
        .and_then(|node| node["mesh"].as_u64())
        .expect("Quad mesh node") as usize;
    let primitive = &meshes[quad_index]["primitives"][0];
    let attributes = &primitive["attributes"];
    for key in [
        "POSITION",
        "NORMAL",
        "TANGENT",
        "TEXCOORD_0",
        "TEXCOORD_1",
        "COLOR_0",
        "COLOR_1",
        "_CUSTOM",
    ] {
        assert!(
            attributes[key].is_number(),
            "missing {key}: {attributes}"
        );
    }
    let accessors = doc["accessors"].as_array().expect("accessors");
    let tangent = &accessors[attributes["TANGENT"].as_u64().unwrap() as usize];
    assert_eq!(tangent["type"], "VEC4");
    assert!(tangent["count"].as_u64().is_some_and(|n| n > 0));
    let material = doc["materials"]
        .as_array()
        .expect("materials")
        .iter()
        .find(|m| m["name"] == "MatPBR")
        .unwrap_or_else(|| panic!("no MatPBR: {doc}"));
    let pbr = &material["pbrMetallicRoughness"];
    assert!(pbr["baseColorTexture"]["index"].is_u64(), "{material}");
    assert!(
        pbr["metallicRoughnessTexture"]["index"].is_u64(),
        "{material}"
    );
    assert_eq!(material["normalTexture"]["scale"], 0.75, "{material}");
    assert_eq!(material["normalTexture"]["texCoord"], 1, "{material}");
    assert!(
        material["emissiveTexture"]["index"].is_u64(),
        "{material}"
    );
    assert_eq!(
        material["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"],
        2.0
    );
    assert!(
        doc["images"]
            .as_array()
            .is_some_and(|images| images.len() >= 4),
        "images: {}",
        doc["images"]
    );
    let used = doc["extensionsUsed"].as_array().cloned().unwrap_or_default();
    for extension in ["KHR_materials_emissive_strength", "KHR_lights_punctual"] {
        assert!(
            used.iter().any(|name| name.as_str() == Some(extension)),
            "extensionsUsed missing {extension}: {used:?}"
        );
    }
    let lights = doc["extensions"]["KHR_lights_punctual"]["lights"]
        .as_array()
        .expect("lights");
    assert_eq!(lights.len(), 1, "lights: {lights:?}");
    assert_eq!(lights[0]["type"], "point");
    assert_eq!(lights[0]["extras"]["note"], "key");
    let cameras = doc["cameras"].as_array().expect("cameras");
    assert_eq!(cameras.len(), 1);
    assert_eq!(cameras[0]["extras"]["lens_note"], "wide");
    assert_eq!(doc["scenes"][0]["extras"]["shot"], "dev89");
    let nodes = doc["nodes"].as_array().expect("nodes");
    let quad = nodes
        .iter()
        .find(|node| node["name"] == "Quad")
        .expect("Quad node");
    assert_eq!(quad["extras"]["tag"], "hero");
    let mesh_index = quad["mesh"].as_u64().unwrap() as usize;
    assert_eq!(doc["meshes"][mesh_index]["extras"]["asset"], "QuadMesh");
    assert_eq!(material["extras"]["shader"], "pbr");
}

#[test]
fn gltf_dev89_all_layers_textures_optics_and_extras() {
    let specs = SpecRegistry::load_all();
    let names = HandlerRegistry::new().names();
    let mut state = SessionState::new("test-gltf-dev89");
    let mut cfg = BaConfig::default();
    let dir = std::env::temp_dir().join(format!("ba-gltf-dev89-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut engine = ba_commands::NativeEngine::new().unwrap();
    engine.file_reset(64, 64, 4, 24).unwrap();
    {
        let mut ctx = make_ctx(&mut engine, &mut state, &mut cfg, &specs, &names);
        script_json(
            &mut ctx,
            r#"
const baseImg = D.images.new('BaseImg', 8, 8, {color: [0.8, 0.2, 0.1, 1]});
const ormImg = D.images.new('OrmImg', 8, 8, {color: [1.0, 0.5, 0.25, 1]});
const normImg = D.images.new('NormImg', 8, 8, {color: [0.5, 0.5, 1.0, 1]});
const emisImg = D.images.new('EmisImg', 8, 8, {color: [1.0, 0.6, 0.0, 1]});
const me = D.meshes.new('Quad');
me.from_pydata([[-1,0,-1],[1,0,-1],[1,0,1],[-1,0,1]], [], [[0,1,2,3]]);
const uv0 = me.uv_layers.new({name: 'UVMap'});
const uv1 = me.uv_layers.new({name: 'UV2'});
uv0.data.foreach_set('uv', new Float32Array([0,0, 1,0, 1,1, 0,1]));
uv1.data.foreach_set('uv', new Float32Array([0.1,0.2, 0.9,0.2, 0.9,0.8, 0.1,0.8]));
const colA = me.color_attributes.new('ColA', 'FLOAT_COLOR', 'POINT');
for (let i = 0; i < colA.data.length; i++) colA.data[i].color = [1, 0, 0, 1];
const colB = me.color_attributes.new('ColB', 'FLOAT_COLOR', 'CORNER');
for (let i = 0; i < colB.data.length; i++) colB.data[i].color = [0, 1, 0, 1];
const custom = me.attributes.new('_CUSTOM', 'FLOAT', 'POINT');
custom.data.foreach_set('value', new Float32Array([1, 2, 3, 4]));
const mat = D.materials.new('MatPBR');
mat.use_nodes = true;
const nt = mat.node_tree;
const bsdf = [...nt.nodes].find((n) => n.bl_idname === 'ShaderNodeBsdfPrincipled');
bsdf.inputs['Base Color'].default_value = [1, 1, 1, 1];
const baseTex = nt.nodes.new('ShaderNodeTexImage');
baseTex.image = baseImg;
nt.links.new(bsdf.inputs['Base Color'], baseTex.outputs['Color']);
const ormTex = nt.nodes.new('ShaderNodeTexImage');
ormTex.image = ormImg;
const sep = nt.nodes.new('ShaderNodeSeparateColor');
nt.links.new(sep.inputs['Color'], ormTex.outputs['Color']);
nt.links.new(bsdf.inputs['Roughness'], sep.outputs['Green']);
nt.links.new(bsdf.inputs['Metallic'], sep.outputs['Blue']);
const normalTex = nt.nodes.new('ShaderNodeTexImage');
normalTex.image = normImg;
const uvn = nt.nodes.new('ShaderNodeUVMap');
uvn.uv_map = 'UV2';
nt.links.new(normalTex.inputs['Vector'], uvn.outputs['UV']);
const nm = nt.nodes.new('ShaderNodeNormalMap');
nm.inputs['Strength'].default_value = 0.75;
nt.links.new(nm.inputs['Color'], normalTex.outputs['Color']);
nt.links.new(bsdf.inputs['Normal'], nm.outputs['Normal']);
const emisTex = nt.nodes.new('ShaderNodeTexImage');
emisTex.image = emisImg;
bsdf.inputs['Emission Color'].default_value = [1, 1, 1, 1];
bsdf.inputs['Emission Strength'].default_value = 2.0;
nt.links.new(bsdf.inputs['Emission Color'], emisTex.outputs['Color']);
me.materials.append(mat);
const ob = D.objects.new('Quad', me);
ob.location = [1, 2, 3];
C.scene.collection.objects.link(ob);
ob['tag'] = 'hero';
me['asset'] = 'QuadMesh';
mat['shader'] = 'pbr';
const me2 = D.meshes.new('Tri2');
me2.from_pydata([[-1,-1,0],[1,-1,0],[0,1,0]], [], [[0,1,2]]);
me2.uv_layers.new({name: 'UVMap'});
me2.materials.append(mat);
const ob2 = D.objects.new('Tri2', me2);
ob2.location = [4, 0, 0];
C.scene.collection.objects.link(ob2);
const camData = D.cameras.new('Cam');
camData['lens_note'] = 'wide';
const cam = D.objects.new('Cam', camData);
cam.location = [3, 2, 4];
C.scene.collection.objects.link(cam);
const lightData = D.lights.new('Key', 'POINT');
lightData.energy = 100;
lightData['note'] = 'key';
const light = D.objects.new('Key', lightData);
light.location = [1, 2, 3];
C.scene.collection.objects.link(light);
C.scene['shot'] = 'dev89';
return [D.objects.length, me.uv_layers.length, me.color_attributes.length];
"#,
        );
    }
    let options = json!({
        "export_format": "GLB",
        "export_apply": false,
        "export_attributes": true,
        "export_yup": true,
        "export_vertex_color": "MATERIAL",
        "export_image_format": "AUTO",
        "export_extras": true,
        "export_lights": true,
        "export_cameras": true
    });
    let glb = dir.join("complete.glb");
    let (_, doc) = export_gltf(
        &mut engine,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        &glb,
        options.clone(),
    );
    assert_complete_document(&doc);

    let mut separate = options;
    separate["export_format"] = json!("GLTF_SEPARATE");
    let gltf = dir.join("complete.gltf");
    let (_, doc) = export_gltf(
        &mut engine,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        &gltf,
        separate,
    );
    assert_complete_document(&doc);
    assert!(gltf.with_extension("bin").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gltf_dev89_26_mesh_24_texture_export_under_two_seconds() {
    let specs = SpecRegistry::load_all();
    let names = HandlerRegistry::new().names();
    let mut state = SessionState::new("test-gltf-dev89-speed");
    let mut cfg = BaConfig::default();
    let dir = std::env::temp_dir().join(format!("ba-gltf-dev89-speed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut engine = ba_commands::NativeEngine::new().unwrap();
    engine.file_reset(64, 64, 4, 24).unwrap();
    {
        let mut ctx = make_ctx(&mut engine, &mut state, &mut cfg, &specs, &names);
        script_json(
            &mut ctx,
            r#"
const size = 512;
const images = [];
for (let i = 0; i < 24; i++) {
  images.push(D.images.new('Tex' + i, size, size, {
    color: [((i * 37) % 255) / 255, ((i * 73) % 255) / 255, ((i * 113) % 255) / 255, 1]
  }));
}
const materials = [];
for (let m = 0; m < 6; m++) {
  const mat = D.materials.new('SpeedMat' + m);
  mat.use_nodes = true;
  const nt = mat.node_tree;
  const bsdf = [...nt.nodes].find((n) => n.bl_idname === 'ShaderNodeBsdfPrincipled');
  const base = nt.nodes.new('ShaderNodeTexImage'); base.image = images[m * 4];
  nt.links.new(bsdf.inputs['Base Color'], base.outputs['Color']);
  const orm = nt.nodes.new('ShaderNodeTexImage'); orm.image = images[m * 4 + 1];
  const sep = nt.nodes.new('ShaderNodeSeparateColor');
  nt.links.new(sep.inputs['Color'], orm.outputs['Color']);
  nt.links.new(bsdf.inputs['Roughness'], sep.outputs['Green']);
  nt.links.new(bsdf.inputs['Metallic'], sep.outputs['Blue']);
  const normal = nt.nodes.new('ShaderNodeTexImage'); normal.image = images[m * 4 + 2];
  const nmap = nt.nodes.new('ShaderNodeNormalMap');
  nt.links.new(nmap.inputs['Color'], normal.outputs['Color']);
  nt.links.new(bsdf.inputs['Normal'], nmap.outputs['Normal']);
  const emis = nt.nodes.new('ShaderNodeTexImage'); emis.image = images[m * 4 + 3];
  bsdf.inputs['Emission Strength'].default_value = 1.5;
  nt.links.new(bsdf.inputs['Emission Color'], emis.outputs['Color']);
  materials.push(mat);
}
for (let i = 0; i < 26; i++) {
  const me = D.meshes.new('Mesh' + i);
  me.from_pydata([[0,0,0],[1,0,0],[0,1,0]], [], [[0,1,2]]);
  me.uv_layers.new({name: 'UVMap'});
  me.materials.append(materials[i % 6]);
  const ob = D.objects.new('Mesh' + i, me);
  ob.location = [i * 1.5, 0, 0];
  C.scene.collection.objects.link(ob);
}
return [images.length, materials.length, D.objects.length];
"#,
        );
    }
    let out = dir.join("speed.glb");
    let (seconds, doc) = export_gltf(
        &mut engine,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        &out,
        json!({
            "export_format": "GLB",
            "export_apply": false,
            "export_image_format": "AUTO",
            "export_vertex_color": "MATERIAL"
        }),
    );
    assert!(
        seconds < 2.0,
        "26-mesh / 24-texture glTF export took {seconds:.3}s (must be under 2s)"
    );
    assert_eq!(doc["meshes"].as_array().unwrap().len(), 26);
    assert_eq!(doc["images"].as_array().unwrap().len(), 24);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gltf_dev89_occlusion_and_texture_transform() {
    let specs = SpecRegistry::load_all();
    let names = HandlerRegistry::new().names();
    let mut state = SessionState::new("test-gltf-dev89-occ");
    let mut cfg = BaConfig::default();
    let dir = std::env::temp_dir().join(format!("ba-gltf-dev89-occ-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut engine = ba_commands::NativeEngine::new().unwrap();
    engine.file_reset(64, 64, 4, 24).unwrap();
    {
        let mut ctx = make_ctx(&mut engine, &mut state, &mut cfg, &specs, &names);
        let out = script_json(
            &mut ctx,
            r#"
const baseImg = D.images.new('BaseMap', 4, 4, {color: [0.9, 0.4, 0.1, 1]});
const ormImg = D.images.new('OrmMap', 4, 4, {color: [0.5, 0.5, 0.25, 1]});
const me = D.meshes.new('MapQuad');
me.from_pydata([[0,0,0],[1,0,0],[1,1,0],[0,1,0]], [], [[0,1,2,3]]);
const uv = me.uv_layers.new({name: 'UVMap'});
uv.data.foreach_set('uv', new Float32Array([0,0, 1,0, 1,1, 0,1]));
const mat = D.materials.new('MapMat');
mat.use_nodes = true;
const nt = mat.node_tree;
const bsdf = [...nt.nodes].find((n) => n.bl_idname === 'ShaderNodeBsdfPrincipled');
const baseTex = nt.nodes.new('ShaderNodeTexImage');
baseTex.image = baseImg;
const ormTex = nt.nodes.new('ShaderNodeTexImage');
ormTex.image = ormImg;
const sep = nt.nodes.new('ShaderNodeSeparateColor');
nt.links.new(sep.inputs['Color'], ormTex.outputs['Color']);
nt.links.new(bsdf.inputs['Roughness'], sep.outputs['Green']);
nt.links.new(bsdf.inputs['Metallic'], sep.outputs['Blue']);
nt.links.new(bsdf.inputs['Base Color'], baseTex.outputs['Color']);
const mapping = nt.nodes.new('ShaderNodeMapping');
mapping.inputs['Location'].default_value = [0.25, 0.5, 0];
mapping.inputs['Scale'].default_value = [2, 2, 1];
const uvn = nt.nodes.new('ShaderNodeUVMap');
uvn.uv_map = 'UVMap';
nt.links.new(mapping.inputs['Vector'], uvn.outputs['UV']);
nt.links.new(baseTex.inputs['Vector'], mapping.outputs['Vector']);
me.materials.append(mat);
const ob = D.objects.new('MapQuad', me);
C.scene.collection.objects.link(ob);
return [nt.nodes.length, nt.links.length];
"#,
        );
        assert_eq!(out.as_array().map(|a| a.len()), Some(2), "{out}");
    }
    let path = dir.join("occ.glb");
    let (_, doc) = export_gltf(
        &mut engine,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        &path,
        json!({"export_format": "GLB", "export_apply": false}),
    );
    let material = doc["materials"]
        .as_array()
        .and_then(|list| list.iter().find(|m| m["name"] == "MapMat"))
        .unwrap_or_else(|| panic!("no MapMat: {doc}"));
    assert!(material["occlusionTexture"]["index"].is_u64(), "{material}");
    assert_eq!(
        material["occlusionTexture"]["index"],
        material["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"],
        "{material}"
    );
    let info = &material["pbrMetallicRoughness"]["baseColorTexture"];
    let transform = &info["extensions"]["KHR_texture_transform"];
    assert_eq!(transform["scale"], json!([2.0, 2.0]), "{info}");
    assert_eq!(transform["offset"], json!([0.25, -1.5]), "{info}");
    let used = doc["extensionsUsed"].as_array().cloned().unwrap_or_default();
    assert!(
        used.iter().any(|name| name.as_str() == Some("KHR_texture_transform")),
        "{used:?}"
    );
    assert_eq!(doc["images"].as_array().map(|a| a.len()), Some(2));
    let _ = std::fs::remove_dir_all(&dir);
}
