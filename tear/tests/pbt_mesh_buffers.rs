//! Real engine readback, not receipt-only assertions.
#[path = "support/scene.rs"]
mod scene;
use blender_sys::shared_engine;
use scene::Scene;
use serde_json::{Value, json};
use tear_pbt::prelude::*;

const READBACK: &str = r#"
let seed=params.seed;
function rnd(){seed=(seed*48271)%2147483647;return seed/2147483647;}
const n=params.count*3, p=new Float32Array(3*n), normals=new Float32Array(3*n),
 uv=new Float32Array(2*n), c=new Uint8Array(3*n), ids=new Int32Array(n), weights=new Float32Array(n*4);
const idx=params.mode===1?new Uint16Array(n):new Uint32Array(n);
const angle=rnd()*Math.PI*2, cos=Math.cos(angle), sin=Math.sin(angle);
for(let i=0;i<n;i++){
 idx[i]=params.mode===0?i:(i+3)%n;
 p[i*3]=Math.floor(i/3)*3+(i%3===1?1:0)+rnd()*.2;
 const height=(i%3===2?1:0)+rnd()*.2;
 p[i*3+1]=cos*height;p[i*3+2]=sin*height;
 normals[3*i+1]=-sin;normals[3*i+2]=cos;ids[i]=i;
 uv[2*i]=rnd();uv[2*i+1]=rnd();weights[4*i]=rnd();
 for(let j=0;j<3;j++)c[3*i+j]=Math.floor(rnd()*256);
}
const args={name:"Good",positions:p,normals,uvs:{Detail:uv},colors:c,attributes:{regionId:ids,jointWeights:weights},up_axis:params.y?"Y":"Z"};
if(params.mode)args.indices=idx;
await ba.mesh.from_buffers(args);
const me=D.objects["Good"].data;
function read(col,k,len,ints){const buf=ints?new Int32Array(len):new Float32Array(len);col.foreach_get(k,buf);return buf;}
const xyz=read(me.vertices,"co",3*n), loops=read(me.loops,"vertex_index",n,true),
 tex=read(me.uv_layers["Detail"].uv,"vector",2*n), ns=read(me.attributes["custom_normal"].data,"vector",n*3),
 color=read(me.color_attributes["Color"].data,"color",4*n), rid=read(me.attributes["regionId"].data,"value",n,true),
 w=read(me.attributes["jointWeights"].data,"color",4*n);
for(let i=0;i<n;i++){
 const k=i*3;
 if(xyz[k]!==p[k] || xyz[k+1]!== (params.y?-p[k+2]:p[k+1]) || xyz[k+2]!== (params.y?p[k+1]:p[k+2]))throw Error("position");
 if(ns[k]!==0 || ns[k+1]!== (params.y?-normals[k+2]:normals[k+1]) || ns[k+2]!== (params.y?normals[k+1]:normals[k+2]))throw Error("normal");
 if(Math.abs(ns[k+1]*ns[k+1]+ns[k+2]*ns[k+2]-1)>1e-6)throw Error("unit normal");
 if(loops[i]!==idx[i] || rid[i]!==i || w[4*i]!==weights[4*i])throw Error("attribute");
 for(let j=0;j<2;j++)if(tex[2*i+j]!==uv[2*idx[i]+j])throw Error("UV");
 for(let j=0;j<3;j++)if(Math.abs(color[i*4+j]-c[k+j]/255)>1e-6)throw Error("color");
 if(color[i*4+3]!==1)throw Error("alpha");
 if(i%3===0){
 const ax=xyz[k+3]-xyz[k],ay=xyz[k+4]-xyz[k+1],az=xyz[k+5]-xyz[k+2];
 const bx=xyz[k+6]-xyz[k],by=xyz[k+7]-xyz[k+1],bz=xyz[k+8]-xyz[k+2];
 if(Math.abs(ay*ns[k+1]+az*ns[k+2])>1e-6 || Math.abs(by*ns[k+1]+bz*ns[k+2])>1e-6)throw Error("orthogonality");
 if((az*bx-ax*bz)*ns[k+1]+(ax*by-ay*bx)*ns[k+2]<=0)throw Error("winding");
 }
}
const before=[D.objects.length,D.meshes.length];
for(const bad of [{indices:new Uint32Array([0,1,n+params.seed])},{positions:[]},{positions:[1,2,3]},
 {positions:new Float32Array([NaN,1,2,3,4,5,6,7,8])},{uvs:new Float32Array(n*2-1)},
 {colors:new Float32Array(n*4-1)},{normals:new Float32Array([Infinity,0,0])},
 {attributes:{z:new Float32Array(n*5)}},{indices:[0,1,1]}]){
 let failed=false;
 try{await ba.mesh.from_buffers({...args,...bad,name:"Bad"})}catch(e){failed=true}
 if(!failed || D.objects.length!==before[0] || D.meshes.length!==before[1])throw Error("rollback");
}
return true;
"#;

/// P-MESH-BUFFERS-1: exact corner and attribute readback, rejection without script atomicity.
#[tear_pbt::test(profile = "pr")]
fn buffers_roundtrip_and_rejection() {
    property(
        r#gen::tuple((r#gen::u8_range(1..=25), r#gen::u8_range(0..=2), r#gen::bool(), r#gen::i32_range(1..=20000))),
        |_, (count, mode, y, seed)| {
            shared_engine(move |engine| {
                let mut s = Scene::new(engine);
                let check = s.ok("script.run", json!({"atomic":false,"params":{"count":count,"mode":mode,"y":y,"seed":seed},"code":READBACK}));
                assert_eq!(check["result"], true)
            })
        },
    )
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-MESH-BUFFERS-1")
    .runs(64)
    .seed(0xBA1001)
    .check();
}

fn near(v: &Value, x: f64) {
    assert!((v.as_f64().unwrap() - x).abs() < 1e-3, "{v} != {x}")
}
/// P-MESH-COMPARE-1: normal translations and rigid orthographic pixel shifts.
#[tear_pbt::test(profile = "pr")]
fn surface_and_contours() {
    property(r#gen::tuple((r#gen::u8_range(1..=15), r#gen::i32_range(-100..=100), r#gen::u8_range(0..=2))), |_, (px, mm, axis)| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let make = |name: &str, dx: f64, dz: f64| {
                let mut positions = vec![];
                for (x, y) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
                    let mut v = [x + dx, y, dz];
                    v.rotate_left(axis as usize);
                    positions.extend(v)
                }
                json!({"name":name,"positions":positions,"indices":[0,1,2,0,2,3]})
            };
            s.ok("mesh.from_buffers", make("A", 0., 0.));
            s.ok("mesh.from_buffers", make("B", 0., mm as f64 / 1000.));
            let run = |s: &mut Scene<'_>, a: &str, b: &str| s.ok("mesh.compare", json!({"a":a,"b":b,"resolution":64,"frames":[3,7]}));
            let id = run(&mut s, "A", "A");
            near(&id["summary"]["symmetric_mm"]["max"], 0.);
            for f in id["frames"].as_array().unwrap() {
                for v in f["views"].as_array().unwrap() {
                    near(&v["silhouette_iou"], 1.);
                    near(&v["contour_displacement_px"]["max"], 0.)
                }
                assert_eq!(f["new_gaps"], json!([]));
                assert_eq!(f["new_crossings"], json!([]))
            }
            let ab = run(&mut s, "A", "B");
            let ba = run(&mut s, "B", "A");
            for key in ["symmetric_mm", "silhouette_iou"] {
                assert_eq!(ab["summary"][key], ba["summary"][key])
            }
            for key in ["mean", "max"] {
                near(&ab["summary"]["symmetric_mm"][key], mm.abs() as f64)
            }
            let mut eye = [0., 0., 2.];
            eye.rotate_left(axis as usize);
            let mut up = [0., 1., 0.];
            up.rotate_left(axis as usize);
            s.ok("mesh.from_buffers", make("Shift", px as f64 / 32., 0.));
            let r = s.ok(
                "mesh.compare",
                json!({"a":"A","b":"Shift","resolution":64,"views":[{"location":eye,"target":[0,0,0],"up":up,"ortho_scale":2}]}),
            );
            near(&r["frames"][0]["views"][0]["contour_displacement_px"]["max"], px as f64);
            assert_eq!(r["frames"][0]["views"][0]["changed_silhouette_pixels"], 64 * px as usize);
            assert_eq!(s.js("return C.scene.frame_current"), 1);
        })
    })
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-MESH-COMPARE-1")
    .runs(48)
    .seed(0xBA1002)
    .check();
}

/// P-MESH-COMPARE-2: new events, not pre-existing proximity or contact.
#[tear_pbt::test(profile = "pr")]
fn new_region_events_only() {
    property(r#gen::tuple((r#gen::u8_range(3..=12), r#gen::bool())), |_, (gap, face)| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let make = |name: &str, offset: f64| {
                let y = if name == "D" { 0.005 } else { 0. };
                let ids = if face { json!({"type":"INT","domain":"FACE","data":[1,2]}) } else { json!([1, 1, 1, 2, 2, 2]) };
                json!({"name":name,"positions":[-1,-1,0,1,-1,0,0,1,0,-0.5,y,offset,0.5,y,offset,0,y,1.+offset],"attributes":{"regionId":ids}})
            };
            for (name, offset) in [("A", 0.), ("B", gap as f64 / 1000.), ("D", 0.), ("C", -0.2)] {
                s.ok("mesh.from_buffers", make(name, offset));
            }
            let mut compare = |a: &str, b: &str| s.ok("mesh.compare", json!({"a":a,"b":b,"resolution":32,"regions":["1","2"]}))["frames"][0].take();
            let r = compare("A", "B");
            assert_eq!(r["new_gaps"][0]["regions"], json!(["1", "2"]), "{r}");
            near(&r["new_gaps"][0]["b_mm"], gap as f64);
            let r = compare("A", "D");
            near(&r["per_region"]["1"]["max_mm"], 0.);
            // A normal shift moves the tip five mm; the fixed plane is farther away.
            near(&r["per_region"]["2"]["max_mm"], 5.);
            assert_eq!(compare("B", "D")["new_gaps"], json!([]));
            assert_eq!(compare("A", "C")["new_crossings"][0]["regions"], json!(["1", "2"]));
            for (a, b) in [("C", "C"), ("C", "A"), ("B", "A")] {
                let r = compare(a, b);
                assert_eq!(r["new_crossings"], json!([]));
                assert_eq!(r["new_gaps"], json!([]));
            }
        })
    })
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-MESH-COMPARE-2")
    .runs(24)
    .seed(0xBA1003)
    .check();
}
