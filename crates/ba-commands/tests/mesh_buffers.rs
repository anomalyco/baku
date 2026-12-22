use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

#[test]
fn mesh_buffers_compare() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut engine = NativeEngine::init_default(false).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("mesh-check");
    let mut config = BaConfig::default();
    let mut call =
        |cmd: &str, p: Value| handlers.dispatch(cmd, &p, &mut engine, &mut state, &mut config, &specs);
    macro_rules! ok {
        ($cmd:expr,$p:expr) => {
            call($cmd, $p).unwrap_or_else(|e| panic!("{}: {e:?}", $cmd))
        };
    }
    ok!("session.reset", json!({"width":32,"height":32,"samples":1}));
    let make = |name: &str, x: f64| json!({"name":name,"positions":[0,0,0,1,0,0,0,1,0,x,0,0,x,1,0,x,0,1],"attributes":{"regionId":{"data":[0,0,0,1,1,1],"type":"INT"},"face":{"domain":"FACE","data":[42,10],"type":"INT"},"corner":{"domain":"CORNER","type":"FLOAT","data":[1,2,3,4,5,6]}}});
    for (k, d) in [("A", 1.), ("B", 1.004), ("C", 1.005)] {
        ok!("mesh.from_buffers", make(k, d));
    }
    let dir = tempfile::tempdir().unwrap();
    let heat = dir.path().join("nested/heat.png");
    let r = ok!(
        "mesh.compare",
        json!({"a":"A","b":"B","resolution":96,"frames":[2,5],"heatmap_out":heat})
    );
    assert_eq!(image::image_dimensions(&heat).unwrap(), (288, 192));
    for frame in r["frames"].as_array().unwrap() {
        let gap = &frame["new_gaps"][0];
        assert_eq!(gap["regions"], json!(["0", "1"]), "{frame}");
        assert!((gap["b_mm"].as_f64().unwrap() - 4.).abs() < 1e-3);
        assert_eq!(frame["per_region"]["0"]["max_mm"], 0.);
        assert_eq!(frame["new_crossings"], json!([]));
    }
    let r = ok!("mesh.compare", json!({"a":"B","b":"C","resolution":32}));
    assert_eq!(r["summary"]["new_gaps"], 0);
    let r = ok!("mesh.compare", json!({"a":"A","b":"C","resolution":32}));
    assert!((r["summary"]["per_region"]["1"]["max_mm"].as_f64().unwrap() - 5.).abs() < 1e-3);
    let probe = json!({"code":"return [D.meshes.length,D.objects.length,C.scene.frame_current,D.objects['A'].data.name]"});
    let before = ok!("script.run", probe.clone())["result"].take();
    assert!(call("mesh.compare", json!({"a":"A","b":"Missing","frames":[17]})).is_err());
    let mut bad = make("A", 0.);
    bad["replace"] = json!(true);
    bad["indices"] = json!([0, -1, 1000]);
    assert!(call("mesh.from_buffers", bad).is_err());
    assert_eq!(ok!("script.run", probe.clone())["result"], before);
    let original = std::fs::read(&heat).unwrap();
    let rollback = ok!(
        "script.run",
        json!({"root":dir.path(),"rollback":true,"code":r#"
 await ba.mesh.from_buffers({name:"Temp",positions:[0,0,0,1,0,0,0,1,0]});
 const r=await ba.mesh.compare({a:"A",b:"Temp",resolution:32,heatmap_out:"nested/heat.png"});
 return r.frames.length;
 "#})
    );
    assert_eq!(rollback["result"], 1);
    assert_eq!(std::fs::read(&heat).unwrap(), original);
    assert_eq!(ok!("script.run", probe)["result"], before);
    let replace = ok!(
        "script.run",
        json!({"code":r#"
 const shared=new ArrayBuffer(100);
 const p=new Float32Array(shared,4,9);p.set([0,0,0,1,0,0,0,1,0]);
 const idx=new Uint32Array(shared,40,3);idx.set([0,1,2]);
 const uv=new Float32Array(shared,52,6);uv.set([0,1,0,0,1,1]);
 const bytes=new Uint8Array(shared,78,12);bytes.fill(255);
 const r=await ba.mesh.from_buffers({name:"A",replace:true,positions:p,indices:idx,uvs:{UV1:uv,UV2:uv},colors:bytes,attributes:{bones:new Uint16Array(12),q:{type:"QUATERNION",data:new Float32Array([1,0,0,0,1,0,0,0,1,0,0,0])}}});
 const me=D.objects["A"].data;
 if(me.uv_layers.length!==2 || me.color_attributes["Color"].data[0].color[0]!==1)throw Error("packed views");
 return [me.vertices.length,r.attributes];
 "#})
    );
    assert_eq!(
        replace["result"],
        json!([3, ["bones_0", "bones_1", "bones_2", "bones_3", "q"]])
    );

    let p = json!({"code":r#"
 const col=D.collections.new("Batch");C.scene.collection.children.link(col);
 D.materials.new("Green");
 for(const name of ["M","N"]){
  await ba.mesh.from_buffers({name,positions:[0,0,0,1,0,0,0,1,0],collection:"Batch",material:"Green"});
 }
 const r=await ba.mesh.compare({a:"M",b:"N",resolution:32});
 if(r.frames[0].per_region.Green.vertex_count!==3 || !D.collections["Batch"].objects.get("M"))throw Error("material or collection");
 for(const name of ["M","N"]){
  const o=D.objects[name];const g=o.vertex_groups.new({name:"wing"});
  g.add([0,1,2],1,"REPLACE");
 }
 return (await ba.mesh.compare({a:"M",b:"N",regions:["wing"],resolution:32})).frames[0].per_region.wing.vertex_count;
 "#});
    assert_eq!(ok!("script.run", p)["result"], 3);
    ok!(
        "script.run",
        crate::support::key_two("M", "location", 2, [(2., 0.), (5., 0.005)])
    );
    ok!(
        "script.run",
        crate::support::key_two("N", "location", 2, [(2., 0.), (5., 0.002)])
    );
    let r = ok!(
        "mesh.compare",
        json!({"a":"M","b":"N","frames":[2,5],"resolution":32})
    );
    assert_eq!(r["frames"][0]["symmetric_mm"]["max"], 0.);
    assert!((r["frames"][1]["symmetric_mm"]["mean"].as_f64().unwrap() - 3.).abs() < 1e-3);
}
