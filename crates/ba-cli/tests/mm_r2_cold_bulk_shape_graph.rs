//! Cold `ba script` sessions: typed-array bulk, shared-mesh shape
//! instances, graph shader lowering, camera DOF and material Cycles settings,
//! all staying on the in-process `ba-core` owner.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn ba(dir: &Path, runtime: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ba"))
        .args(args)
        .current_dir(dir)
        .env("HOME", runtime)
        .env("USERPROFILE", runtime)
        .env("BAKU_CONFIG", runtime.join("config.json"))
        .env("BAKU_GPU", "0")
        .env("BAKU_RUNTIME_DIR", runtime)
        .env_remove("BAKU_SCRIPT_MODULE_PATHS")
        .output()
        .unwrap()
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn result_of(value: &Value) -> &Value {
    value
        .get("result")
        .and_then(|r| r.get("result"))
        .or_else(|| value.get("result"))
        .unwrap_or(value)
}

fn assert_native_only(out: &Output, value: &Value, runtime: &Path) {
    assert!(out.status.success(), "{}", text(out));
    assert_eq!(value["engine"], "ba-core", "{}", text(out));
    let native = runtime.join("native");
    if let Ok(entries) = std::fs::read_dir(&native) {
        for entry in entries.flatten() {
            let path = entry.path().join("session.json");
            if let Ok(bytes) = std::fs::read(path) {
                let record: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                assert_ne!(
                    record["owner"], "ba-daemon",
                    "cold native script must not fall back to ba-daemon"
                );
            }
            assert!(
                !entry.path().join("document.blend").exists(),
                "cold native script must not create a daemon checkpoint"
            );
        }
    }
}

fn run_cold(
    base: &str,
    session: &str,
    code: &str,
) -> (PathBuf, PathBuf, Output, Value) {
    let base = ba_test_support::test_root().join(format!(
        "ba-mm-r2-{base}-{}-{session}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let (root, runtime) = (base.join("root"), base.join("rt"));
    for dir in [&root, &runtime] {
        std::fs::create_dir_all(dir).unwrap();
    }
    let file = format!("{session}.js");
    std::fs::write(root.join(&file), code).unwrap();
    let output = ba(
        &root,
        &runtime,
        &["--session", session, "script", &file, "--root", "."],
    );
    let value: Value = serde_json::from_slice(&output.stdout).unwrap_or_else(|_| {
        panic!(
            "script output was not JSON: {}
{}",
            text(&output),
            text(&output)
        )
    });
    (root, runtime, output, value)
}

#[test]
fn cold_bulk_roundtrip_stays_native() {
    let code = r#"
return (async () => {
  const made = await bulk.mesh_upload({
    object: "Q",
    positions: new Float32Array([0,0,0, 1,0,0, 1,1,0, 0,1,0]),
    face_vertices: new Uint32Array([0,1,2,3]),
    face_sizes: new Uint32Array([4]),
    uvs: new Float32Array([0,0, 1,0, 1,1, 0,1]),
    material_indices: new Int32Array([0]),
    smooth: true
  });
  const r = await ba.bulk.mesh_read({object: "Q"});
  const obj = D.objects.get("Q");
  let bad = null;
  try {
    await bulk.mesh_upload({
      object: "Q",
      positions: new Float32Array([0,0,0, 1,0,0, 0,1,0]),
      face_vertices: new Int32Array([0,1,5]),
      face_sizes: new Int32Array([3])
    });
  } catch (e) {
    bad = [e.code, String(e.message).includes("index outside positions")];
  }
  const afterBad = await bulk.mesh_read({object: "Q"});
  return {
    bad,
    afterBadPositions: Array.from(afterBad.positions).length,
    typeofBulk: typeof bulk,
    typeofBaBulk: typeof ba.bulk,
    made,
    positions: Array.from(r.positions),
    face_vertices: Array.from(r.face_vertices),
    face_sizes: Array.from(r.face_sizes),
    material_indices: Array.from(r.material_indices),
    uvs: Array.from(r.uvs),
    uv_name: r.uv_name,
    normals: r.normals.length,
    pos_type: r.positions.constructor.name,
    fv_type: r.face_vertices.constructor.name,
    obj: obj?.name,
    mesh: obj?.data?.name,
    meshes: D.meshes.length
  };
})();
"#;
    let (root, runtime, out, value) = run_cold("bulk", "cold1", code);
    assert_native_only(&out, &value, &runtime);
    let r = result_of(&value);
    assert_eq!(r["typeofBulk"], "object");
    assert_eq!(r["typeofBaBulk"], "object");
    assert_eq!(r["made"]["object"], "Q");
    assert_eq!(r["made"]["vertices"], 4);
    assert_eq!(r["made"]["polygons"], 1);
    assert_eq!(r["bad"], serde_json::json!(["ValidationError", true]));
    assert_eq!(r["afterBadPositions"], 12);
    let positions: Vec<f64> = r["positions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(positions, vec![0.,0.,0., 1.,0.,0., 1.,1.,0., 0.,1.,0.]);
    assert_eq!(r["face_vertices"], serde_json::json!([0, 1, 2, 3]));
    assert_eq!(r["face_sizes"], serde_json::json!([4]));
    assert_eq!(r["material_indices"], serde_json::json!([0]));
    let uvs: Vec<f64> = r["uvs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(uvs, vec![0.,0., 1.,0., 1.,1., 0.,1.]);
    assert_eq!(r["uv_name"], "UVMap");
    assert_eq!(r["normals"], 12);
    assert_eq!(r["pos_type"], "Float32Array");
    assert_eq!(r["fv_type"], "Int32Array");
    assert_eq!(r["obj"], "Q");
    assert_eq!(r["mesh"], "Q");
    assert_eq!(r["meshes"], 1);
    let _ = std::fs::remove_dir_all(root.parent().unwrap());
}

fn blend_blocks(bytes: &[u8]) -> Vec<(String, usize, usize)> {
    assert!(
        bytes.starts_with(b"BLENDER17-01v"),
        "expected raw .blend header, got {:?}",
        bytes.get(..20)
    );
    let mut at = 17usize;
    let mut out = Vec::new();
    while at + 32 <= bytes.len() {
        let code = String::from_utf8_lossy(&bytes[at..at + 2]).into_owned();
        let len = u64::from_le_bytes(bytes[at + 16..at + 24].try_into().unwrap()) as usize;
        at += 32;
        if code == "EN" {
            break;
        }
        if bytes[at.saturating_sub(32)..at.saturating_sub(28)] == *b"DNA1" {
            out.push((code, at, len));
            break;
        }
        out.push((code, at, len));
        at += len;
    }
    out
}

#[test]
fn cold_shape_instances_share_one_mesh_datablock() {
    let code = r#"
const box = ba.shape.box(1, 1, 1);
box.put("Proto");
const transforms = Array.from({length: 50}, (_, i) => ({
  at: [i * 2, (i % 5) * 0.5, i * 0.01],
  rot: [i * 3, i * 5, i * 7],
  scale: [1 + i * 0.01, 1, 1 + (i % 3) * 0.1]
}));
const inst = ba.shape.inst("Proto", transforms);
const d0 = D.objects.get("Inst_0").data;
const d49 = D.objects.get("Inst_49").data;
const b0 = inst[0].bbox;
const b49 = inst[49].bbox;
await ba.session.save({path: "inst.blend", overwrite: true});
await ba.export.glb({path: "inst.glb", overwrite: true});
return {
  meshes: D.meshes.length,
  count: inst.length,
  sameData: d0 === d49,
  dataName: d0.name,
  b0: [b0.min, b0.max],
  b49: [b49.min, b49.max],
  c0: inst[0].center,
  c49: inst[49].center
};
"#;
    let (root, runtime, out, value) = run_cold("inst", "inst1", code);
    assert_native_only(&out, &value, &runtime);
    let r = result_of(&value);
    assert_eq!(r["meshes"], 1, "{r}");
    assert_eq!(r["count"], 50);
    assert_eq!(r["sameData"], true, "{r}");
    assert_eq!(r["dataName"], "Proto");
    let c0 = r["c0"].as_array().unwrap();
    let c49 = r["c49"].as_array().unwrap();
    assert!((c0[0].as_f64().unwrap()).abs() < 1e-4, "{r}");
    assert!((c49[0].as_f64().unwrap() - 98.0).abs() < 1e-3, "{r}");
    assert!((c0[2].as_f64().unwrap()).abs() < 1e-4, "{r}");
    assert!((c49[2].as_f64().unwrap() - 0.49).abs() < 1e-3, "{r}");
    // Rotated, scaled bounding boxes differ in size from each other.
    let size = |v: &Value| -> Vec<f64> {
        let lo = v[0].as_array().unwrap();
        let hi = v[1].as_array().unwrap();
        (0..3)
            .map(|i| hi[i].as_f64().unwrap() - lo[i].as_f64().unwrap())
            .collect()
    };
    assert!(size(&r["b49"])[0] > 1.0, "{r}");
    assert!(size(&r["b0"])[1] > 0.99, "{r}");

    // Native session save (raw, uncompressed) emits exactly one ME datablock.
    let blend = root.join("saved.blend");
    let saved = ba(
        &root,
        &runtime,
        &[
            "--session",
            "inst1",
            "session.save",
            "--path",
            blend.to_str().unwrap(),
        ],
    );
    assert!(saved.status.success(), "{}", text(&saved));
    let bytes = std::fs::read(&blend).unwrap();
    let meshes: Vec<_> = blend_blocks(&bytes)
        .into_iter()
        .filter(|(code, _, _)| code == "ME")
        .collect();
    assert_eq!(meshes.len(), 1, "expected one shared ME block");
    let objects: Vec<_> = blend_blocks(&bytes)
        .into_iter()
        .filter(|(code, _, _)| code == "OB")
        .collect();
    assert_eq!(objects.len(), 2 + 1 + 50, "camera, light, prototype and 50 instances");
    assert!(root.join("inst.glb").exists());
    let _ = std::fs::remove_dir_all(root.parent().unwrap());
}

#[test]
fn cold_mat_graph_linear_colors_and_links_stay_native() {
    let code = r#"
const mat = ba.mat.graph(n => {
  const mix = n.mix(
    ba.shape.linear(0.8, 0.1, 0.1),
    ba.shape.linear(0.1, 0.2, 0.9),
    0.5
  );
  const emission = n.emission({color: ba.shape.linear(1.0, 0.4, 0.1), strength: 2.0});
  const noise = n.noise({scale: 6, distortion: 1.5});
  const bsdf = n.principled({
    color: mix.out("Color"),
    sheen: noise.out("Fac"),
    "Specular IOR Level": 0.8
  });
  return n.addShader(bsdf, emission);
}, {name: "GraphTest"});
ba.shape.box(1).mat(mat).put("Shaded");
const rec = D.materials.get("GraphTest");
const nodes = Array.from(rec.node_tree.nodes);
const mixNode = nodes.find(n => n.bl_idname === "ShaderNodeMixRGB");
const emNode = nodes.find(n => n.bl_idname === "ShaderNodeEmission");
const noiseNode = nodes.find(n => n.bl_idname === "ShaderNodeTexNoise");
const bsdfNode = nodes.find(n => n.bl_idname === "ShaderNodeBsdfPrincipled");
const links = Array.from(rec.node_tree.links);
return {
  mix1: mixNode.inputs["Color1"].default_value,
  mix2: mixNode.inputs["Color2"].default_value,
  emissionColor: emNode.inputs["Color"].default_value,
  emissionStrength: emNode.inputs["Strength"].default_value,
  distortion: noiseNode.inputs["Distortion"].default_value,
  specular: bsdfNode.inputs["Specular IOR Level"].default_value,
  sheenLinked: links.some(l => l.from_node.bl_idname === "ShaderNodeTexNoise"
    && l.to_node.bl_idname === "ShaderNodeBsdfPrincipled"
    && l.to_socket.name === "Sheen Weight")
};
"#;
    let (root, runtime, out, value) = run_cold("graph", "graph1", code);
    assert_native_only(&out, &value, &runtime);
    let r = result_of(&value);
    assert_eq!(r["mix1"][0].as_f64().unwrap(), 0.8);
    assert_eq!(r["mix1"][1].as_f64().unwrap(), 0.1);
    assert_eq!(r["mix2"][2].as_f64().unwrap(), 0.9);
    assert_eq!(r["emissionColor"][0].as_f64().unwrap(), 1.0);
    assert_eq!(r["emissionColor"][1].as_f64().unwrap(), 0.4);
    assert_eq!(r["emissionStrength"].as_f64().unwrap(), 2.0);
    assert_eq!(r["distortion"].as_f64().unwrap(), 1.5);
    assert_eq!(r["specular"].as_f64().unwrap(), 0.8);
    assert_eq!(r["sheenLinked"], true);
    let _ = std::fs::remove_dir_all(root.parent().unwrap());
}

#[test]
fn cold_camera_dof_and_material_cycles_parity() {
    let code = r#"
const target = D.objects.new("FocusTarget", D.meshes.new("FocusTarget"));
target.location = [0, 0, 3];
C.scene.collection.objects.link(target);
const data = D.cameras.new("CamData");
const cam = D.objects.new("Cam", data);
C.scene.collection.objects.link(cam);
C.scene.camera = cam;
data.dof.use_dof = true;
data.dof.focus_distance = 2.0;
data.dof.aperture_fstop = 4.0;
data.dof.aperture_blades = 6;
data.dof.aperture_rotation = 0.25;
data.dof.aperture_ratio = 1.5;
data.dof.focus_object = target;
const all = {
  use_dof: data.dof.use_dof,
  focus_distance: data.dof.focus_distance,
  aperture_fstop: data.dof.aperture_fstop,
  aperture_blades: data.dof.aperture_blades,
  aperture_rotation: data.dof.aperture_rotation,
  aperture_ratio: data.dof.aperture_ratio,
  focus_object: data.dof.focus_object?.name ?? null
};
data.dof.keyframe_insert("focus_distance", {frame: 1, interpolation: "LINEAR"});
data.dof.focus_distance = 10.0;
data.dof.keyframe_insert("focus_distance", {frame: 11, interpolation: "LINEAR"});
C.scene.frame_set(6);
const mid = data.dof.focus_distance;
C.scene.frame_set(1);
const start = data.dof.focus_distance;
data.dof.aperture_fstop = 5.5;
data.keyframe_insert("dof.aperture_fstop", {frame: 1, interpolation: "LINEAR"});
data.dof.aperture_fstop = 9.5;
data.keyframe_insert("dof.aperture_fstop", {frame: 11, interpolation: "LINEAR"});
C.scene.frame_set(6);
const fstopMid = data.dof.aperture_fstop;
const mat = D.materials.new("CycMat");
const matDefault = mat.cycles.emission_sampling;
mat.cycles.emission_sampling = "FRONT_BACK";
const matSet = mat.cycles.emission_sampling;
let invalid = false;
try { mat.cycles.emission_sampling = "BOGUS"; } catch (e) { invalid = true; }
return {
  all,
  mid,
  start,
  fstopMid,
  matDefault,
  matSet,
  invalid,
  dofObjectSame: data.dof.focus_object === target
};
"#;
    let (root, runtime, out, value) = run_cold("dof", "dof1", code);
    assert_native_only(&out, &value, &runtime);
    let r = result_of(&value);
    let all = &r["all"];
    assert_eq!(all["use_dof"], true);
    assert!((all["focus_distance"].as_f64().unwrap() - 2.0).abs() < 1e-9);
    assert!((all["aperture_fstop"].as_f64().unwrap() - 4.0).abs() < 1e-9);
    assert_eq!(all["aperture_blades"], 6);
    assert!((all["aperture_rotation"].as_f64().unwrap() - 0.25).abs() < 1e-9);
    assert!((all["aperture_ratio"].as_f64().unwrap() - 1.5).abs() < 1e-9);
    assert_eq!(all["focus_object"], "FocusTarget");
    assert!((r["mid"].as_f64().unwrap() - 6.0).abs() < 1e-6, "{r}");
    assert!((r["start"].as_f64().unwrap() - 2.0).abs() < 1e-6, "{r}");
    assert!((r["fstopMid"].as_f64().unwrap() - 7.5).abs() < 1e-6, "{r}");
    assert_eq!(r["matDefault"], "AUTO");
    assert_eq!(r["matSet"], "FRONT_BACK");
    assert_eq!(r["invalid"], true);
    assert_eq!(r["dofObjectSame"], true);
    let _ = std::fs::remove_dir_all(root.parent().unwrap());
}
