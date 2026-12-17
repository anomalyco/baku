//! `cargo run --release -p ba-commands --features script --example mesh_buffers`.
//! One warmup and seven measured samples. Exclude fixture generation, parsing
//! the script, scene reset and writing the OBJ. Include heatmap encoding and I/O.
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::{io::Write, time::Instant};

const TORI: &str = r#"
const m=params.m, h=100, n=2*m*h;
const positions=new Float32Array(3*n),normals=new Float32Array(3*n),
 uvs=new Float32Array(2*n),colors=new Float32Array(4*n),
 indices=new Uint32Array(6*n),regionId=new Int32Array(n),jointWeights=new Float32Array(4*n);
for(let i=0;i<n;i++){
 const r=Math.floor(i/(m*h)), j=Math.floor(i/h)%m, k=i%h;
 const u=2*Math.PI*j/m,v=2*Math.PI*k/h;
 const x=Math.cos(u),z=Math.sin(u),s=Math.sin(v),c=Math.cos(v);
 positions[3*i]=(1+.2*c)*x+2.401*r;positions[3*i+1]=.2*s;positions[3*i+2]=(1+.2*c)*z;
 normals[3*i]=c*x;normals[3*i+1]=s;normals[3*i+2]=c*z;
 uvs[2*i]=j/m;uvs[2*i+1]=k/h;regionId[i]=r;
 colors[4*i]=j/m;colors[4*i+1]=k/h;colors[4*i+2]=r;colors[4*i+3]=1;
 jointWeights[4*i]=j/m;jointWeights[4*i+1]=1-j/m;
 const b=i+(k===h-1?1-h:1),d=i+(j===m-1?(1-m)*h:h),e=d+b-i;
 indices[6*i]=i;indices[6*i+1]=b;indices[6*i+2]=e;
 indices[6*i+3]=i;indices[6*i+4]=e;indices[6*i+5]=d;
}
const upload=name=>ba.mesh.from_buffers({name,positions,normals,indices,uvs,colors,attributes:{regionId,jointWeights},up_axis:"Y"});
const a=await upload("A");
if(m===250){
 for(let i=0;i<n;i++){
 positions[3*i]+=regionId[i]*.005;
 positions[3*i+1]+=.025*Math.sin(3*positions[3*i+2]);
 }
 await upload("B");
}
return a;
"#;
fn obj(path: &std::path::Path) {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    for i in 0..100000i32 {
        let (r, j, k) = (i / 50000, i / 100 % 500, i % 100);
        let (z, x) = (std::f64::consts::TAU * j as f64 / 500.).sin_cos();
        let (s, c) = (std::f64::consts::TAU * k as f64 / 100.).sin_cos();
        writeln!(
            f,
            "v {} {} {}\nvn {} {} {}\nvt {} {}",
            ((1. + 0.2 * c) * x + 2.401 * r as f64) as f32,
            (0.2 * s) as f32,
            ((1. + 0.2 * c) * z) as f32,
            (c * x) as f32,
            s as f32,
            (c * z) as f32,
            j as f32 / 500.,
            k as f32 / 100.
        )
        .unwrap()
    }
    for i in 0..100000i32 {
        let a = i + 1;
        let b = a + if i % 100 == 99 { -99 } else { 1 };
        let d = a + if i / 100 % 500 == 499 { -49900 } else { 100 };
        let e = d + b - a;
        writeln!(
            f,
            "f {a}/{a}/{a} {b}/{b}/{b} {e}/{e}/{e}\nf {a}/{a}/{a} {e}/{e}/{e} {d}/{d}/{d}"
        )
        .unwrap();
    }
    f.flush().unwrap()
}
fn main() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mesh.obj");
    obj(&path);
    let heat = dir.path().join("heat.png");
    let engine = BlenderEngine::init_default(false).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("mesh-bench");
    let mut config = BaConfig::default();
    let mut call = |cmd: &str, p: Value| {
        handlers
            .dispatch(cmd, &p, &engine, &mut state, &mut config, &specs)
            .unwrap_or_else(|e| panic!("{cmd}: {e:?}"))
    };
    let mut times = [vec![], vec![], vec![]];
    let mut fingerprint = None;
    for i in 0..8 {
        let reset = json!({"width":32,"height":32,"samples":1});
        call("session.reset", reset.clone());
        let run = |m| json!({"code":TORI,"atomic":false,"max_heap_mb":256,"params":{"m":m}});
        let a = call("script.run", run(500))["result"].take();
        assert_eq!(a["vertices"], 100000);
        assert_eq!(a["triangles"], 200000);
        call("session.reset", reset.clone());
        let args = json!({"filepath":path}).to_string();
        let start = Instant::now();
        let raw = engine
            .op_call_json("WM_OT_obj_import", &args, None)
            .unwrap();
        let obj_ms = start.elapsed().as_secs_f64() * 1e3;
        assert_eq!(
            serde_json::from_str::<Value>(&raw).unwrap()["ok"],
            true,
            "{raw}"
        );
        assert_eq!(
            call(
                "script.run",
                json!({"code":"return [...C.scene.objects].some(o=>o.type==='MESH' && o.data.polygons.length===200000)"})
            )["result"],
            true
        );
        call("session.reset", reset);
        call("script.run", run(250));
        let mut b = call("mesh.compare", json!({"a":"A","b":"B","heatmap_out":heat}));
        let ms = b["elapsed_ms"].as_f64().unwrap();
        assert_eq!(b["summary"]["new_gaps"], 1, "{b}");
        b.as_object_mut().unwrap().remove("elapsed_ms");
        b.as_object_mut().unwrap().remove("heatmap_out");
        let mut hash = blake3::Hasher::new();
        hash.update(b.to_string().as_bytes());
        hash.update(&std::fs::read(&heat).unwrap());
        let hash = hash.finalize();
        assert_eq!(*fingerprint.get_or_insert(hash), hash);
        let row = [a["elapsed_ms"].as_f64().unwrap(), obj_ms, ms];
        println!("sample {i}: {row:?} {hash}");
        if i > 0 {
            for (t, v) in times.iter_mut().zip(row) {
                t.push(v)
            }
        }
    }
    println!(
        "median [buffers,obj,compare] ms {:?}",
        times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[3]
        })
    );
}
