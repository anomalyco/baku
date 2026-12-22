//! Compare the native Blender dependency graph with the hardware kernels.
//! Run in a fresh process so the Blender engine belongs to this test thread.
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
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
// Mirrored target: a coplanar point outside an edge within the offset
// epsilon mixes the target normal into the snap direction.
const mirror=mk("Mirror",[[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]]);
mirror.scale=[-1,1,1];
const outside=mk("Outside",[[5e-6,0.5,0],[5e-6,0.6,0],[6e-6,0.51,0]],[[0,1,2]]);
const wrap=outside.modifiers.new("Near","SHRINKWRAP");
wrap.target=mirror;wrap.offset=0.1;
mk("Disabled").modifiers.new("Unassigned","SHRINKWRAP");
const cancelled=mk("Cancel",[[0,0,0],[2,0,0],[0,1,0],[2,0,0],[1.7320508,-1,0]],[[0,1,2],[0,3,4]]);
cancelled.modifiers.new("WN","WEIGHTED_NORMAL");
const cap=[[0,0,0]],rings=[];
for(let i=0;i<16;i++){
  const r=1+0.1*i,a=Math.PI*i/8;
  cap.push([r*Math.cos(a),r*Math.sin(a),0.2]);
  rings.push([0,i+1,(i+1)%16+1]);
}
const wn=mk("Cap",cap,rings).modifiers.new("WN","WEIGHTED_NORMAL");
wn.weight=1;wn.thresh=0;
list.push("Outside","Disabled","Cancel","Cap");
const hidden=mk("Hidden");
hidden.hide_viewport=true;
hidden.location=[5,6,7];
hidden.modifiers.new("Offset","DISPLACE").direction="Z";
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
  for(const frame of [1,3,5]){
    const a=sign*(frame===1?1.45:0.32);
    pb.rotation_quaternion=frame===5?(sign===1?[1,0,0,0]:[0,1,0,0]):[Math.cos(a),0,Math.sin(a),0];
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
    const byVertex = normals.map(() => []);
    const corners = me.corner_normals.map(n => xyz(n.vector));
    for (let i=0; i<me.loops.length; i++) {
      byVertex[me.loops[i].vertex_index].push(corners[i]);
    }
    let split = false;
    for (let i=0; i<normals.length; i++) {
      const fan = byVertex[i];
      if (!fan.length) continue;
      if (fan.every(n => n.every((x,j) => x === fan[0][j]))) normals[i] = fan[0];
      else split = true;
    }
    if (split) return {positions, normals, corner_normals: corners};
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
    let mut engine = NativeEngine::init_default(false).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("eval-check");
    let mut config = BaConfig::default();
    let mut call =
        |cmd: &str, p: Value| handlers.dispatch(cmd, &p, &mut engine, &mut state, &mut config, &specs);
    call("session.reset", json!({"width":32,"height":32,"samples":1})).unwrap();
    let names = call("script.run", json!({"code":SETUP,"atomic":false})).unwrap();
    for name in names["result"].as_array().unwrap() {
        if name == "DQ" {
            // Leave one visible user of a hidden rig. Blend inside its bind
            // space rather than conjugating the channels into the scaled mesh.
            let code = r#"
            D.objects.get("LBS").modifiers[0].show_viewport=false;
            D.objects.get("Rig").hide_viewport=true;
            const mesh=D.objects.get("DQ");
            mesh.scale=[2,1,1];
            mesh.rotation_mode="QUATERNION";
            mesh.rotation_quaternion=[0,0,0,1];
            return true;
            "#;
            call("script.run", json!({"code":code,"atomic":false})).unwrap();
        }
        let frames = if name == "DQ" || name == "LBS" {
            vec![1, 3, 5]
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
            let split = |row: &Value| {
                serde_json::from_value::<Option<Vec<[f32; 3]>>>(row["corner_normals"].clone())
                    .unwrap()
            };
            assert_eq!(split(a), split(&oracle));
            let max = |k: &str, actual: &Value| {
                let read =
                    |o: &Value| serde_json::from_value::<Vec<[f32; 3]>>(o[k].clone()).unwrap();
                let (p, q) = (read(&oracle), read(actual));
                assert_eq!(p, read(a), "BLENDER differs from to_mesh: {name} {k}");
                assert!(!p.is_empty() && p.len() == q.len());
                p.into_iter()
                    .zip(q)
                    .map(|(p, q)| glam::Vec3::from_array(p).distance(glam::Vec3::from_array(q)))
                    .fold(0f32, f32::max)
            };
            let mm = 1000. * max("positions", b);
            let normals = max("normals", b);
            println!("{name} at {frame}: {mm} mm, normal L2={normals}");
            assert!(mm < 0.05);
            if name == "Cap" {
                // At weight 1 the apex has sixteen distinct ranks. The inverse
                // power overflows; it must resolve to the geometric normal.
                // Blender's short-pair custom normal encoding affects the rim.
                let apex = |v: &Value| {
                    glam::Vec3::from_array(serde_json::from_value(v["normals"][0].clone()).unwrap())
                };
                assert!(apex(&oracle).distance(apex(b)) < 1e-6);
                assert!(normals < 0.0006, "rim differs by more than 0.035 degrees");
                // Quantize the GPU result through Blender's snapshot writer
                // and compare in the same representation as to_mesh().
                let applied = call(
                    "mesh.evaluate",
                    json!({"objects":[name],"solver":"GPU","apply":true}),
                )
                .unwrap();
                let roundtrip = call(
                    "mesh.evaluate",
                    json!({"objects":[applied["results"][0]["created"]],"solver":"BLENDER"}),
                )
                .unwrap();
                assert!(max("normals", &roundtrip["results"][0]) < 0.0002);
            } else {
                assert!(normals < 0.0002);
            }
        }
    }
    let result = call(
        "mesh.evaluate",
        json!({"objects":["Hidden"],"solver":"GPU","apply":true}),
    )
    .unwrap();
    let hidden_snapshot = &result["results"][0]["created"];
    let check=call("script.run",json!({"code":"const o=D.objects.get(params.name);return [D.objects.get('Hidden').hide_viewport,o.location[0],o.location[1],o.location[2]];","params":{"name":hidden_snapshot}})).unwrap();
    assert_eq!(check["result"], json!([true, 5, 6, 7]));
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

#[test]
#[ignore = "requires a hardware compute adapter and Blender"]
fn clearance_pose_batch_matches_blender() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut engine = NativeEngine::init_default(false).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("pose-clearance");
    let mut config = BaConfig::default();
    let mut call = |cmd: &str, p: Value| {
        handlers
            .dispatch(cmd, &p, &mut engine, &mut state, &mut config, &specs)
            .unwrap()
    };
    call("session.reset", json!({"width":32,"height":32,"samples":1}));
    call("script.run", json!({"code":SETUP,"atomic":false}));
    call(
        "script.run",
        json!({"code":r#"
      D.objects["Target"].location=[0,0,-4];
      D.objects["LBS"].scale=[-1,1,1];
      C.scene.frame_set(7,{subframe:0.25});
    "#}),
    );
    let frames = [5, 2, 1, 3, 5];
    let pairs = [["LBS", "Target"], ["DQ", "Unsupported"], ["LBS", "DQ"]];
    let batch = call("spatial.clearance", json!({"pairs":pairs,"frames":frames}));
    assert_eq!(batch["gpu"], json!([]));
    for (i, frame) in frames.iter().enumerate() {
        for (j, [a, b]) in pairs.iter().enumerate() {
            let single = call("spatial.clearance", json!({"a":a,"b":b,"frame":frame}));
            let measured = &batch["results"][i * pairs.len() + j];
            for key in ["state", "gap_mm", "signed_distance_mm"] {
                assert_eq!(single[key], measured[key], "{a}/{b} frame {frame}");
            }
        }
    }
    call(
        "script.run",
        json!({"code":r#"
      const arm=D.armatures.new("ProxyRig"),rig=D.objects.new("ProxyRig",arm);
      C.scene.collection.objects.link(rig);
      C.view_layer.objects.active=rig;rig.select_set(true);
      await bpy.ops.object.mode_set({mode:"EDIT"},{object:rig});
      const bone=arm.edit_bones.new("Palm");bone.head=[0,0,0];bone.tail=[0,1,0];
      await bpy.ops.object.mode_set({mode:"OBJECT"},{object:rig});
      const pb=rig.pose.bones.get("Palm");
      for(const frame of [1,3,5]){
        pb.location=[0,0,frame-3];pb.keyframe_insert("location",{frame});
      }
      const me=D.meshes.new("Palm");
      me.from_pydata([[0,0,0],[1,0,0],[0,1,0]],[],[[0,1,2]]);
      const ob=D.objects.new("Palm",me);C.scene.collection.objects.link(ob);
      bulk.vertex_groups({object:"Palm",groups:[{name:"Palm",weights:new Float32Array(3).fill(1)}]});
      ob.modifiers.new("Skin","ARMATURE").object=rig;
      C.scene.frame_set(7,{subframe:0.25});
    "#}),
    );
    // The interactive command falls back rather than queueing. In this
    // hardware test, wait for normal admission to exercise the GPU branch.
    use ba_commands::handlers::gpu;
    let direct = gpu::run_command(gpu::settings(&BaConfig::default(), true), || {
        gpu::acquire()?;
        Ok(call(
            "spatial.clearance",
            json!({"a":"Palm","b":"Target","frames":frames}),
        ))
    })
    .unwrap();
    assert_eq!(direct["gpu"], json!(["Palm"]), "{direct}");
    for (i, frame) in frames.iter().enumerate() {
        let exact = call(
            "spatial.clearance",
            json!({"a":"Palm","b":"Target","frame":frame}),
        );
        assert_eq!(
            direct["results"][i]["signed_distance_mm"],
            exact["signed_distance_mm"]
        );
    }
    assert_eq!(
        call(
            "script.run",
            json!({"code":"return D.objects['Palm'].modifiers[0].show_viewport"})
        )["result"],
        true
    );
    assert_eq!(
        call(
            "script.run",
            json!({"code":"return [C.scene.frame_current,C.scene.frame_subframe]"})
        )["result"],
        json!([7, 0.25])
    );
}
