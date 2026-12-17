//! Compare the native Blender dependency graph with the hardware kernels.
//! Run in a fresh process so the Blender engine belongs to this test thread.
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};

const SETUP: &str = r#"
const v=[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1.25],[-1,1,1]];
const f=[[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]];
const mk=(name,vs=v,fs=f)=>{
  const me=D.meshes.new(name);
  me.from_pydata(vs,[],fs);
  me.shade_smooth();
  const ob=D.objects.new(name,me);
  C.scene.collection.objects.link(ob);
  return ob;
};
const target=mk("Target",[[-5,-5,0],[5,-5,0],[5,5,0],[-5,5,0]],[[0,1,2,3]]);
const list=[];
for(const mod of ["SUBSURF","DISPLACE","SMOOTH","CORRECTIVE_SMOOTH","WEIGHTED_NORMAL","SHRINKWRAP"]){
  for(let i=0;i<(mod==="SUBSURF"?6:1);i++){
    const name=mod+i;
    const obj=mod==="WEIGHTED_NORMAL"?mk(name,v.concat([[2,0,0]]),f):mk(name),m=obj.modifiers.new(mod,mod);
    list.push(name);
    if(mod==="SUBSURF"){m.levels=1+i%3;m.use_limit_surface=i>2;}
    if(mod==="SHRINKWRAP"){m.target=target;m.offset=0.01;m.invert_vertex_group=true;}
  }
}
const arm=D.armatures.new("RigData"),rig=D.objects.new("Rig",arm);
C.scene.collection.objects.link(rig);
C.view_layer.objects.active=rig;
rig.select_set(true);
await bpy.ops.object.mode_set({mode:"EDIT"},{object:rig});
for(const name of ["A","B"]){
  const b=arm.edit_bones.new(name);
  b.head=[0,0,0];b.tail=[0,1,0];
}
await bpy.ops.object.mode_set({mode:"OBJECT"},{object:rig});
for(const [name,sign] of [["A",1],["B",-1]]){
  const pb=rig.pose.bones[name];
  pb.rotation_mode="QUATERNION";
  for(const frame of [1,3]){
    const a=sign*(frame===1?1.45:0.32);
    pb.rotation_quaternion=[Math.cos(a),0,Math.sin(a),0];
    pb.keyframe_insert("rotation_quaternion",{frame});
  }
}
for(const name of ["LBS","DQ"]){
  const obj=mk(name);
  await bulk.vertex_groups({object:name,groups:[
    {name:"A",weights:new Float32Array(8).fill(0.6)},
    {name:"B",weights:new Float32Array(8).fill(0.3)}
  ]});
  const m=obj.modifiers.new("Skin","ARMATURE");
  m.object=rig;m.use_deform_preserve_volume=name==="DQ";
  list.push(name);
}
mk("Unsupported").modifiers.new("Unsupported","BOOLEAN");
C.scene.frame_set(7);
return list;
"#;

// Independent Blender oracle: materialize a temporary copy rather than
// borrowing the evaluated datablock used by the BLENDER command.
const ORACLE: &str = r#"
const saved = C.scene.frame_current;
C.scene.frame_set(params.frame);
const ev = D.objects.get(params.name).evaluated_get(C.evaluated_depsgraph_get());
const me = ev.to_mesh();
try {
  const xyz = v => [v[0], v[1], v[2]];
  const positions = me.vertices.map(v => xyz(v.co));
  const normals = me.vertex_normals.map(n => xyz(n.vector));
  if (me.has_custom_normals) {
    const corners = me.corner_normals;
    for (let i=0; i<me.loops.length; i++) {
      normals[me.loops[i].vertex_index] = xyz(corners[i].vector);
    }
  }
  return {positions, normals};
} finally {
  ev.to_mesh_clear();
  C.scene.frame_set(saved);
}
"#;

#[test]
#[ignore = "requires a hardware compute adapter and Blender"]
fn mesh_evaluate_parity() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let engine = BlenderEngine::init_default(false).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("eval-check");
    let mut config = BaConfig::default();
    let mut call =
        |cmd: &str, p: Value| handlers.dispatch(cmd, &p, &engine, &mut state, &mut config, &specs);
    call("session.reset", json!({"width":32,"height":32,"samples":1})).unwrap();
    let names = call("script.run", json!({"code":SETUP,"atomic":false})).unwrap();
    for name in names["result"].as_array().unwrap() {
        let frames = if name == "DQ" || name == "LBS" {
            vec![1, 3]
        } else {
            vec![1]
        };
        let mut get = |s: &str| {
            call(
                "mesh.evaluate",
                json!({"objects":[name],"frames":frames,"solver":s}),
            )
            .unwrap()["results"]
                .take()
        };
        let cpu = get("BLENDER");
        let gpu = get("GPU");
        assert_eq!(gpu.as_array().unwrap().len(), frames.len());
        for (i, frame) in frames.iter().enumerate() {
            let (a, b) = (&cpu[i], &gpu[i]);
            assert_eq!(a["faces"], b["faces"], "{name} at {frame}");
            assert_eq!(b["solver"], "GPU");
            let mut reply = call(
                "script.run",
                json!({"code":ORACLE,"params":{"name":name,"frame":frame},"atomic":false}),
            )
            .unwrap();
            let oracle = if let Some(path) = reply["result_file"].as_str() {
                serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
            } else {
                reply["result"].take()
            };
            let max = |k: &str| {
                let read =
                    |o: &Value| serde_json::from_value::<Vec<[f32; 3]>>(o[k].clone()).unwrap();
                let (p, q) = (read(&oracle), read(b));
                assert_eq!(p, read(a), "BLENDER differs from to_mesh: {name} {k}");
                assert!(!p.is_empty() && p.len() == q.len());
                p.into_iter()
                    .zip(q)
                    .map(|(p, q)| glam::Vec3::from_array(p).distance(glam::Vec3::from_array(q)))
                    .fold(0f32, f32::max)
            };
            let mm = 1000. * max("positions");
            let normals = max("normals");
            println!("{name} at {frame}: {mm} mm, normal L2={normals}");
            assert!(mm < 0.05 && normals < 0.0002);
        }
    }
    let unsupported = json!({"objects":["Unsupported"],"frames":[16]});
    assert!(
        call(
            "mesh.evaluate",
            json!({"objects":["Unsupported"],"frames":[16],"solver":"GPU"})
        )
        .is_err()
    );
    let result = call("mesh.evaluate", unsupported).unwrap();
    assert_eq!(result["results"][0]["solver"], "BLENDER");
    assert!(
        result["results"][0]["fallback"]
            .as_str()
            .unwrap()
            .contains("BOOLEAN")
    );
    let applied = call(
        "mesh.evaluate",
        json!({"objects":["DQ"],"solver":"GPU","apply":true}),
    )
    .unwrap();
    let created = &applied["results"][0]["created"];
    let check=call("script.run",json!({"code":"return [C.scene.frame_current,D.objects[params.created].data.vertices.length,D.objects['DQ'].modifiers[0].show_viewport]","params":{"created":created}})).unwrap();
    assert_eq!(check["result"], json!([7, 8, true]));

    // A keyed Bone.use_deform changes which palette slots are live.
    // Never reuse the frame-1 binding for frame 3.
    let animate = r#"
    const bone=D.objects.get("Rig").data.bones.get("A");
    bone.use_deform=true; bone.keyframe_insert("use_deform",{frame:1});
    bone.use_deform=false; bone.keyframe_insert("use_deform",{frame:3});
    return true;
    "#;
    call("script.run", json!({"code":animate,"atomic":false})).unwrap();
    let frames = json!({"objects":["DQ"],"frames":[1,3]});
    let fallback = call("mesh.evaluate", frames).unwrap();
    assert_eq!(fallback["results"][1]["solver"], "BLENDER");
    assert!(
        call(
            "mesh.evaluate",
            json!({"objects":["DQ"],"frames":[1,3],"solver":"GPU"})
        )
        .is_err()
    );

    // Preserve distinct custom corner normals through the snapshot.
    let split_scene = r#"
    const me=D.meshes.new('Split');
    me.from_pydata([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],[],[[0,1,2],[0,3,1]]);
    const o=D.objects.new('Split',me);C.scene.collection.objects.link(o);
    me.normals_split_custom_set([[0,0,1],[0,0,1],[0,0,1],[0,1,0],[0,1,0],[0,1,0]]);
    return true;
    "#;
    call("script.run", json!({"code":split_scene,"atomic":false})).unwrap();
    let result = call("mesh.evaluate", json!({"objects":["Split"],"apply":true})).unwrap();
    let row = &result["results"][0];
    assert_eq!(row["solver"], "BLENDER");
    let snapshot = call(
        "mesh.evaluate",
        json!({"objects":[row["created"]],"solver":"BLENDER"}),
    )
    .unwrap();
    for r in [row, &snapshot["results"][0]] {
        let normals: Vec<[f32; 3]> = serde_json::from_value(r["corner_normals"].clone()).unwrap();
        assert_eq!(normals.len(), 6);
        assert!(normals[0][2] > 0.999 && normals[3][1] > 0.999);
    }
}
