//! One live daemon: GPU fluid -> native seek -> keyed scene -> saved Blender
//! sequence. Only the solver needs a GPU; Cycles renders on CPU for exact comparison.
//! cargo test --release -p ba-daemon --test fluid_sequence -- --ignored --nocapture

use ba_supervisor::{DaemonLauncher, SessionClient, SessionManager};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};

mod common;

const SESSION: &str = "teartest-fluid";
struct Fixture {
    root: PathBuf,
    manager: SessionManager,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = self.manager.stop(SESSION);
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn call(client: &SessionClient, cmd: &str, params: Value) -> Value {
    client
        .call(cmd, params)
        .unwrap_or_else(|e| panic!("{cmd}: {e}"))
}

const WALL: &str = r#"
const s = C.scene, camera = D.objects.new("Cam", D.cameras.new("Cam"));
s.collection.objects.link(camera);
s.camera = camera;
camera.location = [-3,-1,1.4];
camera.rotation_euler = Vector([0.5,0,1]).sub(camera.location).to_track_quat("-Z","Y").to_euler();
camera.data.type = 'ORTHO';
camera.data.ortho_scale = 2.3;
s.render.engine = 'CYCLES';
s.cycles.use_denoising = false;
s.render.film_transparent = true;
function ink(name, color) {
    const m = D.materials.new(name);
    m.use_nodes = true;
    const t = m.node_tree, e = t.nodes.new("ShaderNodeEmission");
    e.inputs.get("Color").default_value = color;
    t.links.new(e.outputs.get("Emission"), t.nodes.get("Material Output").inputs.get("Surface"));
    return name;
}
return ba.fluid.solve({
    scenario:"wall_splat_rivulets", allow_coarse:true, frames:24, resolution:[48,48,48], max_particles:40000,
    output_object:"Splash", sequence_dir:"wall",
    materials:{liquid:ink("Spray",[1,0,0,1]), thin_film:ink("Wet",[0,0,1,1])}
}).gpu_fluid;
"#;

const SEEK: &str = r#"
const target = D.objects.new("Target", D.meshes.new("Local"));
C.scene.collection.objects.link(target);
target.data.materials.append(D.materials.new("Keep"));
const results = [];
for (const [layer,frames] of [["liquid",[2,5,4,18,1,7,3,11,17,22,12,5]], ["thin_film",[3,1,8]]]) {
    for (const frame of frames) {
        const r = ba.fluid.load_sequence_frame({object:"Target",sequence_dir:"wall",layer,frame});
        const m = target.data;
        if (m.vertices.length !== r.vertices || m.polygons.length !== r.triangles ||
            m.name !== "Local" || target.active_material.name !== "Keep") throw Error("stale mesh or lost material");
        if (r.vertices) {
            const n = m.attributes.get("custom_normal").data[0].vector;
            const actual = m.vertices[0].normal;
            if (!m.has_custom_normals || !m.polygons[0].use_smooth || !m.attributes.get("velocity") ||
                Math.abs(Math.hypot(n[0],n[1],n[2])-1)>0.001 ||
                Math.hypot(n[0]-actual[0],n[1]-actual[1],n[2]-actual[2])>0.001) throw Error("solver normal lost");
            if (layer === "thin_film" && (!m.attributes.get("wet_mask") || !m.attributes.get("thickness"))) throw Error("missing film");
        }
        results.push([layer, frame, r.vertices, r.bounds, r.elapsed_ms]);
    }
}
return results;
"#;

#[test]
#[ignore = "real GPU fluid solver and live Blender daemon"]
fn layered_bakes_seek_and_render_without_external_callbacks() {
    let root = common::root("fluid");
    let mut manager = SessionManager::new(Some(root.join("rt")), Default::default());
    manager.set_daemon_launcher(
        DaemonLauncher::new(daemon_bin())
            .env("BAKU_CONFIG", root.join("config.json").as_os_str())
            .env("BAKU_GPU", "0"),
    );
    manager.set_init_gpu(false);
    let fixture = Fixture {
        root: root.clone(),
        manager,
    };
    let client = fixture.manager.ensure_running(SESSION).unwrap();
    let script = |code: &str| {
        call(
            &client,
            "script.run",
            json!({"root":root,"code":code,"timeout_ms":90000}),
        )["result"]
            .clone()
    };
    call(&client, "session.reset", json!({"width":96,"height":96}));
    let wall = script(WALL);
    eprintln!("GPU solve: {wall}");
    assert_eq!(wall["playback"], "keyed");
    assert_eq!(wall["layers"]["thin_film"]["frames"], 24);
    assert_eq!(wall["layers"]["wetting"]["receivers"], 6);
    assert_eq!(wall["layers"]["liquid"]["frames"], 24);
    let blend = root.join("shot.blend");
    call(&client, "session.save", json!({"path":blend}));
    // The .blend plays even after the external cache is moved out of the way.
    fs::rename(root.join("wall"), root.join("aside")).unwrap();
    call(&client, "session.open", json!({"path":blend}));
    let out = root.join("frames");
    let render = call(
        &client,
        "render.sequence",
        json!({"frame_start":1,"frame_end":24,"out_dir":out,
        "device":"CPU","samples":1,"width":96,"height":96}),
    );
    assert_eq!(render["frames_rendered"], 24);
    let mut images = Vec::new();
    for frame in 1..=24 {
        let image = image::open(out.join(format!("frame_{frame:04}.png")))
            .unwrap()
            .to_rgba8();
        if frame == 1 {
            assert!(image.pixels().any(|p| p[0] > p[2] && p[3] > 0));
        }
        if frame == 15 {
            assert!(image.pixels().any(|p| p[2] > p[0] && p[3] > 0));
        }
        assert!(!images.contains(&image), "repeated image at {frame}");
        images.push(image);
    }
    for frame in [21, 2, 1, 15] {
        let path = out.join(format!("still{frame}.png"));
        call(
            &client,
            "render.frame",
            json!({"frame":frame,"path":path,"device":"CPU",
            "engine":"CYCLES","samples":1,"width":96,"height":96}),
        );
        assert_eq!(image::open(path).unwrap().to_rgba8(), images[frame - 1]);
    }
    call(&client, "session.reset", json!({}));
    fs::rename(root.join("aside"), root.join("wall")).unwrap();
    let seeks = script(SEEK);
    let rows = seeks.as_array().unwrap();
    assert_ne!(rows[0][2], rows[1][2]);
    assert_ne!(rows[0][3], rows[1][3]);
    assert_eq!(rows[1][3], rows[11][3]);
    assert_eq!(rows[13][2], 0);
    assert!(rows[14][2].as_u64().unwrap() > 0);
    let mut ms: Vec<_> = rows
        .iter()
        .filter(|r| r[0] == "liquid")
        .map(|r| r[4].as_f64().unwrap())
        .collect();
    ms.sort_by(f64::total_cmp);
    eprintln!(
        "Native seek + upload ms: {ms:?}; render 24 frames: {} ms",
        render["elapsed_ms"]
    );
    if !cfg!(debug_assertions) {
        assert!(ms[ms.len() / 2] < 5.0, "release seek median: {ms:?}");
    }

    let mut params = json!({"kind":"FLUID","solver":"GPU","frame_start":12,"frame_end":17,
        "gpu_fluid":{"scenario":"swamp_plunge","allow_coarse":true,"resolution":[48,48,48],"max_particles":40000,
            "sequence_dir":root.join("swamp"),"output_object":"Swamp","stride":2,"preroll":2}});
    let bake = call(&client, "bake.physics", params.clone());
    assert_eq!(bake["gpu_fluid"]["layers"]["shallow_water"]["frames"], 3);
    assert_eq!(bake["gpu_fluid"]["mesh"]["uploads"], 6);
    assert_eq!(bake["gpu_fluid"]["steps"], 8);
    let visible = script(
        r#"
        const track = D.collections.get("Swamp"), result = [];
        for (const frame of [11,12,13,14,17,18]) {
            C.scene.frame_set(frame);
            const names = [];
            for (const ob of track.objects) if (!ob.hide_render && !ob.hide_viewport) {
                if (ob.name.includes("shallow_water") &&
                    (!ob.data.attributes.get("foam") || !ob.data.attributes.get("height"))) throw Error("missing wake");
                names.push(ob.name);
            }
            result.push(names.sort());
        }
        return result;
    "#,
    );
    assert_eq!(visible[0], json!([]));
    assert_eq!(
        visible[1],
        json!(["Swamp.liquid.0012", "Swamp.shallow_water.0012"])
    );
    assert_eq!(visible[1], visible[2]);
    assert_ne!(visible[2], visible[3]);
    assert_eq!(
        visible[4],
        json!(["Swamp.liquid.0016", "Swamp.shallow_water.0016"])
    );
    assert_eq!(visible[5], json!([]));
    let waves = script(
        r#"
        return [16,12,14].map(frame => ba.fluid.load_sequence_frame({
            sequence_dir:"swamp",layer:"shallow_water",object:"Target",frame
        }));
    "#,
    );
    assert_ne!(waves[0]["bounds"], waves[1]["bounds"]);
    assert_eq!(waves[1]["vertices"], 512 * 512);
    eprintln!(
        "Wave seek + upload ms: {}, {}, {}",
        waves[0]["elapsed_ms"], waves[1]["elapsed_ms"], waves[2]["elapsed_ms"]
    );
    params["overwrite"] = json!(false);
    assert_eq!(
        call(&client, "bake.physics", params.clone())["skipped"][0]["reason"],
        "already_baked"
    );
    let imported =
        script("return ba.fluid.import_sequence({sequence_dir:'swamp',output_object:'Swamp'});");
    assert_eq!(imported["uploads"], 6);
    let mut changed = params.clone();
    changed["gpu_fluid"]["fps"] = json!(48);
    assert!(client.call("bake.physics", changed).is_err());
    let file = root.join("swamp/shallow_water_0014.ba_mseq");
    let mut bytes = fs::read(&file).unwrap();
    bytes[19] ^= 1;
    fs::write(file, bytes).unwrap();
    assert!(client.call("bake.physics", params).is_err());
    assert!(
        client
            .call(
                "script.run",
                json!({"root":root, "code":
        "ba.fluid.import_sequence({sequence_dir:'swamp',output_object:'Swamp'});"})
            )
            .is_err()
    );
    // The failed retake did not replace the valid, keyed scene.
    assert_eq!(
        script("return D.collections.get('Swamp').objects.length;"),
        6
    );
}

#[test]
#[ignore = "real GPU solver and Blender material/point playback"]
fn physical_liquid_and_secondary_playback() {
    let root = common::root("fluid-optics");
    let mut manager = SessionManager::new(Some(root.join("rt")), Default::default());
    manager.set_daemon_launcher(
        DaemonLauncher::new(daemon_bin())
            .env("BAKU_CONFIG", root.join("config.json").as_os_str())
            .env("BAKU_GPU", "0"),
    );
    manager.set_init_gpu(false);
    let fixture = Fixture {
        root: root.clone(),
        manager,
    };
    let client = fixture.manager.ensure_running(SESSION).unwrap();
    call(&client, "session.reset", json!({}));
    let script = |code: &str| {
        call(
            &client,
            "script.run",
            json!({"root":root,"code":code,"timeout_ms":90000}),
        )["result"]
            .clone()
    };
    let proof = script(
        r#"
const bake=ba.fluid.solve({
    // This preset keeps spray, but disables foam unless requested.
    preset:"arterial_blood",foam:true,optics:{specular:0.43}, resolution:[40,48,40], fps:60,
    domain_min:[-0.5,-0.6,0],domain_max:[0.5,0.6,1],
    emitters:[{shape:{Sphere:{center:[0,0.25,0.54],radius:0.16}},initial_velocity:[0,-6,0],continuous:false}],
    colliders:[{id:"wall",shape:{Box:{center:[0,-0.12,0.5],half_extents:[0.5,0.05,0.5]}},sticky:true}],
    receivers:"auto",
    frames:8, output_object:"Rush",sequence_dir:"rush",max_particles:12000
}).gpu_fluid;
function check(base) {
    let drops=0, aged=0, shaded=0, wet=0;
    const objs=D.collections.get(base).objects;
    for(const ob of objs) {
        const m=ob.active_material;
        if(m && m.use_nodes) {
            let volume=false, glass=false;
            for(const n of m.node_tree.nodes) {
                if(n.bl_idname==="ShaderNodeVolumeAbsorption") volume=n.outputs[0].is_linked;
                if(n.bl_idname==="ShaderNodeBsdfPrincipled" && n.inputs.get("Transmission Weight").default_value>=0.95)
                    glass=true;
            }
            const output=m.node_tree.nodes.get("Material Output");
            if(ob.name.includes(".spray.")) {
                // V7 drops use a thin lens, with the instance kind driving both
                // IOR and transmission rather than absorption through a volume.
                const bsdf=m.node_tree.nodes.get("Principled BSDF");
                const kind=Array.from(m.node_tree.nodes).find(n=>n.bl_idname==="ShaderNodeAttribute" &&
                    n.attribute_name==="kind" && n.attribute_type==="INSTANCER");
                if(!glass || !bsdf.inputs.get("Thin Wall").default_value || !kind || !kind.outputs[2].is_linked || !bsdf.inputs.get("IOR").is_linked ||
                    !bsdf.inputs.get("Transmission Weight").is_linked || !output.inputs.get("Surface").is_linked ||
                    output.inputs.get("Volume").is_linked) throw Error("incorrect spray optics");
                shaded++;
            } else if(glass && volume && output.inputs.get("Volume").is_linked && m.node_tree.nodes.get("Mix Shader")) shaded++;
        }
        if(ob.name.includes(".wetting.") && ob.data.attributes.get("wet_mask")) wet++;
        if(ob.name.includes(".spray.")) {
            const gn=ob.modifiers.get("BA Fluid Droplets");
            if(!gn || !Array.from(gn.node_group.nodes).some(n=>n.bl_idname==="GeometryNodeInstanceOnPoints" && n.outputs[0].is_linked)) throw Error("uninstanced spray");
            const a=ob.data.attributes;
            if(!a.get("radius") || !a.get("velocity") || !a.get("age")) throw Error("missing point fields");
            drops+=a.get("radius").data.length;
            for(const k of a.get("age").data) if(k.value>1.01/60) aged++;
        }
    }
    return [objs.length,shaded,drops,aged,wet];
}
if (bake.layers.wetting.receivers!==6) throw Error("incomplete wetting atlas");
const live=check("Rush");
if(live[2]!==bake.liquid.spray_samples) throw Error("live spray count mismatch");
ba.fluid.import_sequence({sequence_dir:"rush",output_object:"Replay"});
const imported=check("Replay");
const first=D.objects.get("Rush.liquid.0001"), replay=D.objects.get("Replay.liquid.0001");
function profile(ob) {
    const nodes=Array.from(ob.active_material.node_tree.nodes)
    const bsdf=nodes.find(n=>n.bl_idname==="ShaderNodeBsdfPrincipled");
    const layered=nodes.some(n=>n.bl_idname==="ShaderNodeMixShader");
    if(layered && (bsdf.subsurface_method!=="RANDOM_WALK" || !bsdf.inputs.get("Coat Normal").is_linked ||
       !bsdf.inputs.get("Subsurface Scale").is_linked || Math.abs(bsdf.inputs.get("Subsurface Radius").default_value[1]-.13)>.001))
        throw Error("lost layered random walk or wet film");
    if(!bsdf.inputs.get("Normal").is_linked||nodes.filter(n=>n.bl_idname==="ShaderNodeTexNoise").length!==(layered?10:4))
        throw Error("missing flow-advected dual octaves");
    for (const key of ["ripple","foam","flow_a","flow_b","flow_mix"])
        if(!ob.data.attributes.get(key))throw Error("missing "+key);
    return [bsdf.inputs.get("IOR").default_value,bsdf.inputs.get("Specular IOR Level").default_value]
}
for(const ob of [first,replay]){
    const [ior,spec]=profile(ob)
    if(Math.abs(ior-1.38)>0.001||Math.abs(spec-0.43)>0.001)throw Error("lost optical override");
}
for(const [args,ior,spec] of [[{optics:{ior:1.42}},1.42,.43],[{preset:"oil",optics:{specular:.38}},1.465,.38]]){
    ba.fluid.load_sequence_frame({sequence_dir:"rush",layer:"liquid",object:"Grade",frame:1,...args});
    const values=profile(D.objects.get("Grade"))
    if(Math.abs(values[0]-ior)>.001||Math.abs(values[1]-spec)>.001)throw Error("wrong seek optics "+values)
}
if(Math.abs(profile(first)[0]-1.38)>.001)throw Error("seek modified the original material");

for(const frame of [8,3,1,8]) {
    C.scene.frame_set(frame);
    const result=ba.fluid.load_sequence_frame({sequence_dir:"rush",layer:"spray",object:"Drops",frame});
    let visible=0;
    for(const ob of D.collections.get("Replay").objects)
        if(ob.name.includes(".spray.") && !ob.hide_render) visible+=ob.data.vertices.length;
    if(visible!==result.vertices || !D.objects.get("Drops").modifiers.get("BA Fluid Droplets")) throw Error("bad spray seek");
}
ba.fluid.import_sequence({sequence_dir:"rush",output_object:"Clay",auto_material:false});
if(D.objects.get("Clay.liquid.0001").active_material) throw Error("auto_material opt out ignored");
return [live,imported];
"#,
    );
    eprintln!("Blender: objects, shaded, drops, aged, wet: {proof}");
    assert_eq!(proof[0], proof[1]);
    assert_eq!(proof[0][0], proof[0][1]);
    assert!(proof[0][2].as_u64().unwrap() > 0);
    assert!(proof[0][3].as_u64().unwrap() > 0);
    assert!(proof[0][4].as_u64().unwrap() > 0);
    let invalid=client.call("script.run",json!({"root":root,"code":r#"
        return ba.fluid.solve({resolution:[16,16,16],emitters:[{shape:{Sphere:{center:[0,0,1],radius:0.2}}}]});
    "#})).unwrap_err();
    assert!(
        invalid.to_string().contains("COARSE_LIQUID_VOXEL"),
        "{invalid}"
    );
}

#[allow(dead_code)]
fn daemon_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba-daemon")))
}
