//! camera.project occlusion=true: the shim's CPU depth + object-index pass.
//! An orthographic camera makes every expected fraction analytic (pixel edges line up with the
//! cube edges at the default 512 buffer). GPU-free.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

fn close(a: &Value, b: f64, tol: f64, what: &str) {
    let v = a
        .as_f64()
        .unwrap_or_else(|| panic!("{what}: not a number: {a}"));
    assert!((v - b).abs() <= tol, "{what}: {v} != {b}");
}

struct T {
    eng: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl T {
    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.handlers
            .dispatch(
                cmd,
                &params,
                &mut self.eng,
                &mut self.state,
                &mut self.cfg,
                &self.specs,
            )
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }

    /// Fixture setup through script.run: the binding builds the meshes, materials and node
    /// groups the old python.run_file helpers did.
    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].clone()
    }
}

fn row<'a>(out: &'a Value, name: &str) -> &'a Value {
    out["objects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == name)
        .unwrap_or_else(|| panic!("no row {name}: {out}"))
}

fn occluders(occ: &Value) -> Vec<&str> {
    occ["occluders"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["name"].as_str().unwrap())
        .collect()
}

/// Cube primitives with an object scale, like the old object.create.
const CUBES: &str = r#"
async function cube(name, loc, scale, parent) {
  await bpy.ops.mesh.primitive_cube_add({size: 2, location: loc});
  const ob = C.view_layer.objects.active;
  ob.name = name;
  ob.scale = scale;
  if (parent !== undefined) {
    // Parent without moving: the children's locations above are world positions, as the old
    // object.create(parent=...) kept them.
    const p = D.objects.get(parent);
    ob.parent = p;
    ob.matrix_parent_inverse = Matrix(p.matrix_world).inverted();
  }
  return ob;
}
await cube("Face", [-5, 0, 0], [1, 1, 1]);
await cube("Prop", [-5, -4, 0], [1.2, 1.2, 1.2]);
await cube("Target", [0, 0, 0], [1, 1, 1]);
await cube("Half", [1, -4, 0], [1, 1, 1]);
await cube("Lone", [5, 0, 0], [1, 1, 1]);
await cube("Mover", [-8, -6, 0], [0.5, 0.5, 2]);
await cube("HazeFace", [0, 0, -3.2], [1, 1, 1]);
await cube("Haze", [0, -4, -3.2], [1.2, 1.2, 1.2]);
await cube("SolidFace", [5, 0, -3.2], [1, 1, 1]);
await cube("Solid", [5, -4, -3.2], [1.2, 1.2, 1.2]);
await cube("FigHead", [5, 0, 3], [0.5, 0.5, 0.5], "Fig");
await cube("FigLens", [5, -2, 3.25], [0.25, 0.25, 0.25], "Fig");
return "cubes";"#;

/// Mover (1 m wide, 4 m tall) slides from x=-8 at frame 1 to x=8 at frame 33, linearly.
const MOVER: &str = r#"const o = D.objects.get("Mover");
o.animation_data_create();
for (const [x, fr] of [[-8, 1], [8, 33]]) {
  o.location = [x, -6, 0];
  o.keyframe_insert("location", -1, fr);
}
for (const fc of o.animation_data.action.layers.get(0).strips.get(0).channelbags.get(0).fcurves)
  for (const k of fc.keyframe_points) k.interpolation = "LINEAR";
C.scene.frame_set(1);
return true;"#;

/// Two boxes with one material each: Haze renders only as a volume (Volume linked, Surface not),
/// Solid has a surface.
const MATERIALS: &str = r#"for (const [ob, socket, node] of [["Haze", "Volume", "ShaderNodeVolumePrincipled"],
                                       ["Solid", "Surface", "ShaderNodeBsdfPrincipled"]]) {
  const m = D.materials.new(ob + "Mat");
  m.use_nodes = true;
  const nt = m.node_tree;
  nt.nodes.clear();
  const out = nt.nodes.new("ShaderNodeOutputMaterial");
  nt.links.new(nt.nodes.new(node).outputs.get(0), out.inputs.get(socket));
  D.objects.get(ob).data.materials.append(m);
}
return true;"#;

#[test]
fn occlusion_fractions_and_occluders() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut t = T {
        eng: NativeEngine::init_default(false).expect("ba_init failed"),
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new("teartest-r2-occlusion"),
        cfg: BaConfig::default(),
    };
    t.ok("session.reset", json!({}));
    t.script(
        r#"C.scene.render.resolution_x = 1920;
C.scene.render.resolution_y = 1080;
C.scene.render.resolution_percentage = 100;
const fig = D.objects.new("Fig", null);
fig.location = [5, 0, 3];
C.scene.collection.objects.link(fig);
const cam = D.cameras.new("Cam");
const camOb = D.objects.new("Cam", cam);
camOb.location = [0, -20, 0];
camOb.rotation_euler = Vector([0, 0, 0]).sub(camOb.location).to_track_quat("-Z", "Y").to_euler();
cam.type = "ORTHO";
cam.ortho_scale = 16;
C.scene.collection.objects.link(camOb);
C.scene.camera = camOb;
return true;"#,
    );
    t.script(CUBES);
    t.script(MOVER);
    t.script(MATERIALS);

    let p = t.ok(
        "camera.project",
        json!({"objects": ["Face", "Target", "Lone"], "occlusion": true, "frame": 1}),
    );
    assert_eq!(p["occlusion_buffer"], json!([512, 288]));
    let face = &row(&p, "Face")["occlusion"];
    close(
        &face["unoccluded_fraction"],
        0.0,
        1e-9,
        "face behind the prop",
    );
    assert_eq!(occluders(face), ["Prop"]);
    close(
        &face["occluders"][0]["fraction"],
        1.0,
        1e-9,
        "prop hides all",
    );
    assert_eq!(face["pixels"], 64 * 64);
    let target = &row(&p, "Target")["occlusion"];
    close(&target["unoccluded_fraction"], 0.5, 1e-9, "half overlap");
    assert_eq!(occluders(target), ["Half"]);
    close(
        &target["occluders"][0]["fraction"],
        0.5,
        1e-9,
        "Half's share",
    );
    let lone = &row(&p, "Lone")["occlusion"];
    close(&lone["unoccluded_fraction"], 1.0, 1e-9, "clean shot");
    assert_eq!(occluders(lone), Vec::<&str>::new());
    assert!(p.get("hint").is_some());
    // Volume-only materials do not occlude; the same box with a surface does.
    let v = t.ok(
        "camera.project",
        json!({"objects": ["HazeFace", "SolidFace"], "occlusion": true, "frame": 1}),
    );
    let haze = &row(&v, "HazeFace")["occlusion"];
    close(&haze["unoccluded_fraction"], 1.0, 1e-9, "face behind haze");
    assert_eq!(occluders(haze), Vec::<&str>::new());
    let solid = &row(&v, "SolidFace")["occlusion"];
    close(
        &solid["unoccluded_fraction"],
        0.0,
        1e-9,
        "face behind a solid box",
    );
    assert_eq!(occluders(solid), ["Solid"]);
    let plain = t.ok("camera.project", json!({"objects": ["Face"]}));
    assert!(row(&plain, "Face").get("occlusion").is_none());
    assert!(plain.get("occlusion_buffer").is_none());

    // include_children: the lens does not hide the figure as a whole, but parts names the head.
    let fig = t.ok(
        "camera.project",
        json!({"objects": ["Fig"], "include_children": true, "occlusion": true, "frame": 1}),
    );
    let occ = &row(&fig, "Fig")["occlusion"];
    close(&occ["unoccluded_fraction"], 1.0, 1e-9, "figure as a whole");
    let parts = occ["parts"].as_array().unwrap();
    assert_eq!(parts.len(), 1, "only the hidden head: {occ}");
    assert_eq!(parts[0]["name"], "FigHead");
    close(
        &parts[0]["unoccluded_fraction"],
        0.75,
        1e-9,
        "head behind lens",
    );
    assert_eq!(occluders(&parts[0]), ["FigLens"]);

    // A frame range: Mover crosses Lone (x 4..6) around frame 27.
    let r = t.ok(
        "camera.project",
        json!({"objects": ["Lone"], "occlusion": true, "frame_start": 1, "frame_end": 33, "frame_step": 2, "per_frame": true}),
    );
    let occ = &row(&r, "Lone")["occlusion"];
    close(
        &occ["unoccluded_fraction"]["min"],
        0.5,
        1e-9,
        "min over the range",
    );
    close(
        &occ["unoccluded_fraction"]["max"],
        1.0,
        1e-9,
        "max over the range",
    );
    assert_eq!(occ["min_frame"], 27);
    let m = &occ["occluders"][0];
    assert_eq!(m["name"], "Mover");
    close(&m["fraction"], 0.5, 1e-9, "Mover's peak share");
    assert_eq!(m["peak_frame"], 27);
    assert_eq!(
        (
            m["frame_start"].as_i64(),
            m["frame_end"].as_i64(),
            m["frames"].as_i64()
        ),
        (Some(25), Some(29), Some(3))
    );
    let f25 = r["per_frame"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["frame"] == 25)
        .unwrap();
    close(
        &f25["objects"][0]["occlusion"]["unoccluded_fraction"],
        0.75,
        1e-9,
        "frame 25",
    );

    // camera.project without objects lists the hidden face as in frame and says it is not seen.
    let v = t.ok("camera.project", json!({"occlusion": true, "frame": 1}));
    close(
        &row(&v, "Face")["occlusion"]["unoccluded_fraction"],
        0.0,
        1e-9,
        "visible: face",
    );
    close(
        &row(&v, "Prop")["occlusion"]["unoccluded_fraction"],
        1.0,
        1e-9,
        "visible: prop",
    );

    // Render-hidden objects do not occlude.
    t.script(r#"D.objects.get("Prop").hide_render = true; return true;"#);
    let p = t.ok(
        "camera.project",
        json!({"objects": ["Face"], "occlusion": true, "frame": 1}),
    );
    close(
        &row(&p, "Face")["occlusion"]["unoccluded_fraction"],
        1.0,
        1e-9,
        "prop hidden from render",
    );
    t.script(r#"D.objects.get("Prop").hide_render = false; return true;"#);

    // Perspective camera from x=0: by parallax the face's right edge and its +X side (x/depth
    // -0.221..-0.1905 past the prop's side at -0.221) show beside the prop: 0.0305 / 0.1253 of
    // its width, its full height.
    t.script(
        r#"const cam = D.cameras.get("Cam"); cam.type = "PERSP"; cam.lens = 35; return true;"#,
    );
    let p = t.ok(
        "camera.project",
        json!({"objects": ["Face", "Lone"], "occlusion": true, "frame": 1}),
    );
    close(
        &row(&p, "Face")["occlusion"]["unoccluded_fraction"],
        0.0305 / 0.1253,
        0.015,
        "persp: face",
    );
    close(
        &row(&p, "Lone")["occlusion"]["unoccluded_fraction"],
        1.0,
        1e-9,
        "persp: lone",
    );

    // --- Regression tests: huge finite coords, NaN vertices, instancers, active/muted Material Output ---
    t.ok("session.reset", json!({"width": 128, "height": 128}));
    t.script(
        r#"const cam = D.cameras.new("Cam2");
const ob = D.objects.new("Cam2", cam);
ob.location = [0, -10, 0];
ob.rotation_euler = Vector([0, 0, 0]).sub(ob.location).to_track_quat("-Z", "Y").to_euler();
C.scene.collection.objects.link(ob);
C.scene.camera = ob;
await bpy.ops.mesh.primitive_cube_add({size: 2});
C.view_layer.objects.active.name = "BehindBig";
return true;"#,
    );
    t.script(
        r#"function wall(name, pts, faces) {
  const me = D.meshes.new(name + "Me");
  const ob = D.objects.new(name, me);
  C.scene.collection.objects.link(ob);
  // bulk.mesh_upload takes the raw Float32Array, so the deliberately non-finite vertex stays in
  // the mesh (from_pydata/foreach_set refuse non-finite values).
  const flat = [];
  for (const p of pts) flat.push(p[0], p[1], p[2]);
  const fv = [], fs = [];
  for (const f of faces) { fs.push(f.length); for (const i of f) fv.push(i); }
  bulk.mesh_upload({object: name, positions: new Float32Array(flat), face_vertices: new Int32Array(fv), face_sizes: new Int32Array(fs)});
}
wall("BigWall", [[-2,-4,-2], [1e10,-4,-2], [1e10,-4,2], [-2,-4,2]], [[0,1,2,3]]);
wall("NanObj", [[-2,-4,-2], [2,-4,2], [NaN,-4,0]], [[0,1,2]]);
return true;"#,
    );
    let p_big = t.ok(
        "camera.project",
        json!({"objects": ["BehindBig", "NanObj"], "occlusion": true}),
    );
    close(
        &row(&p_big, "BehindBig")["occlusion"]["unoccluded_fraction"],
        0.0,
        1e-9,
        "huge wall occludes target",
    );
    assert_eq!(
        row(&p_big, "BehindBig")["occlusion"]["occluders"][0]["name"],
        json!("BigWall"),
        "{p_big}"
    );
    assert_eq!(
        row(&p_big, "NanObj")["occlusion"]["pixels"],
        json!(0),
        "NaN triangle must not rasterize fake pixels: {p_big}"
    );

    // Geometry Nodes instancer must never report itself as its own occluder, and pure instancer
    // must report non-zero pixels as a target.
    t.ok("session.reset", json!({"width": 128, "height": 128}));
    t.script(
        r#"const cam = D.cameras.new("Cam3");
const ob = D.objects.new("Cam3", cam);
ob.location = [0, -10, 0];
ob.rotation_euler = Vector([0, 0, 0]).sub(ob.location).to_track_quat("-Z", "Y").to_euler();
C.scene.collection.objects.link(ob);
C.scene.camera = ob;
return true;"#,
    );
    t.script(
        r#"async function makeInst(name, joinOrig, x) {
  await bpy.ops.mesh.primitive_cube_add({location: [x, 0, 0]});
  const ob = C.view_layer.objects.active;
  ob.name = name;
  const mod = ob.modifiers.new("GN", "NODES");
  const ng = D.node_groups.new("GN_" + name, "GeometryNodeTree");
  ng.interface.new_socket("Geometry", {in_out: "INPUT", socket_type: "NodeSocketGeometry"});
  ng.interface.new_socket("Geometry", {in_out: "OUTPUT", socket_type: "NodeSocketGeometry"});
  mod.node_group = ng;
  const gi = ng.nodes.new("NodeGroupInput");
  const go = ng.nodes.new("NodeGroupOutput");
  const cube = ng.nodes.new("GeometryNodeMeshCube");
  cube.inputs.get("Size").default_value = [2, 2, 2];
  const pt = ng.nodes.new("GeometryNodePoints");
  pt.inputs.get("Position").default_value = [0, -3, 0];
  const iop = ng.nodes.new("GeometryNodeInstanceOnPoints");
  ng.links.new(pt.outputs.get("Points"), iop.inputs.get("Points"));
  ng.links.new(cube.outputs.get("Mesh"), iop.inputs.get("Instance"));
  if (joinOrig) {
    const join = ng.nodes.new("GeometryNodeJoinGeometry");
    ng.links.new(gi.outputs.get("Geometry"), join.inputs.get("Geometry"));
    ng.links.new(iop.outputs.get("Instances"), join.inputs.get("Geometry"));
    ng.links.new(join.outputs.get("Geometry"), go.inputs.get("Geometry"));
  } else {
    ng.links.new(iop.outputs.get("Instances"), go.inputs.get("Geometry"));
  }
}
await makeInst("SelfInst", true, -1.5);
await makeInst("PureInst", false, 1.5);
return true;"#,
    );
    let p_inst = t.ok(
        "camera.project",
        json!({"objects": ["SelfInst", "PureInst"], "occlusion": true}),
    );
    close(
        &row(&p_inst, "SelfInst")["occlusion"]["unoccluded_fraction"],
        1.0,
        1e-9,
        "instancer must not self-occlude",
    );
    assert!(
        row(&p_inst, "PureInst")["occlusion"]["pixels"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "pure instancer target must rasterize its instances: {p_inst}"
    );

    // volume_only respects active Material Output (NODE_DO_OUTPUT) and muted outputs (NODE_MUTED).
    t.ok("session.reset", json!({"width": 128, "height": 128}));
    t.script(
        r#"const cam = D.cameras.new("Cam4");
const ob = D.objects.new("Cam4", cam);
ob.location = [0, -10, 0];
ob.rotation_euler = Vector([0, 0, 0]).sub(ob.location).to_track_quat("-Z", "Y").to_euler();
cam.type = "ORTHO";
cam.ortho_scale = 12;
C.scene.collection.objects.link(ob);
C.scene.camera = ob;
return true;"#,
    );
    t.script(
        r#"async function pair(tag, x, mode) {
  await bpy.ops.mesh.primitive_cube_add({size: 0.8, location: [x, 2, 0]});
  C.view_layer.objects.active.name = "T_" + tag;
  await bpy.ops.mesh.primitive_cube_add({size: 1.2, location: [x, -2, 0]});
  const box = C.view_layer.objects.active;
  box.name = "B_" + tag;
  const mat = D.materials.new("M_" + tag);
  mat.use_nodes = true;
  const nt = mat.node_tree;
  nt.nodes.clear();
  const out1 = nt.nodes.new("ShaderNodeOutputMaterial");
  const out2 = nt.nodes.new("ShaderNodeOutputMaterial");
  const bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled");
  const vol = nt.nodes.new("ShaderNodeVolumePrincipled");
  if (mode === "active_vol_inactive_surf") {
    out1.is_active_output = true;
    nt.links.new(vol.outputs.get("Volume"), out1.inputs.get("Volume"));
    out2.is_active_output = false;
    nt.links.new(bsdf.outputs.get("BSDF"), out2.inputs.get("Surface"));
  } else {
    out1.is_active_output = true;
    out2.is_active_output = false;
    nt.links.new(vol.outputs.get("Volume"), out2.inputs.get("Volume"));
  }
  box.data.materials.append(mat);
}
await pair("Haze", -3, "active_vol_inactive_surf");
await pair("Solid", 3, "active_empty_inactive_vol");
return true;"#,
    );
    let p_vol = t.ok(
        "camera.project",
        json!({"objects": ["T_Haze", "T_Solid"], "occlusion": true}),
    );
    close(
        &row(&p_vol, "T_Haze")["occlusion"]["unoccluded_fraction"],
        1.0,
        1e-9,
        "active volume output with inactive surface does not occlude",
    );
    close(
        &row(&p_vol, "T_Solid")["occlusion"]["unoccluded_fraction"],
        0.0,
        1e-9,
        "active unlinked output with inactive volume occludes",
    );
}
