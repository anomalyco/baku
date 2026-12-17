//! Headless timings: cargo run --release -p ba-commands --features script --example script_perf
//! Median wall sample per row. Post includes the receipt and outer dispatch.
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::time::Instant;

fn main() {
    let engine = BlenderEngine::init_default(false).unwrap();
    let registry = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("script-perf");
    let mut config = BaConfig::default();
    let mut dispatch = |cmd, args: Value| {
        registry
            .dispatch(cmd, &args, &engine, &mut state, &mut config, &specs)
            .unwrap()
    };
    dispatch("session.reset", json!({}));
    let mut measure = |name: &str, n: usize, code: &str| {
        let mut rows = Vec::new();
        for _ in 0..n {
            if name == "B2-frame" {
                dispatch("script.run", json!({"code":"C.scene.frame_set(1)"}));
            }
            let args = json!({"code": code, "detail": true, "timeout_ms": 120000});
            let start = Instant::now();
            let out = dispatch("script.run", args);
            let wall = start.elapsed().as_secs_f64() * 1000.;
            let prep = out["summary"]["prep_ms"].as_f64().unwrap();
            let elapsed = out["summary"]["elapsed_ms"].as_f64().unwrap();
            rows.push((
                wall,
                prep,
                elapsed - prep,
                wall - elapsed,
                out["result"].clone(),
            ));
        }
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (wall, prep, vm, post, result) = &rows[n / 2];
        println!(
            "{name:14} n={n:2} wall={wall:8.3} prep={prep:6.3} run={vm:8.3} post={post:7.3} result={result}"
        );
    };
    measure("B1-cold", 1, "return 1");
    measure("B1-warm", 49, "return 1");
    measure(
        "setup-objects",
        1,
        r#"
        const objects = C.scene.collection.objects;
        for(let i=0;i<1000;i++) objects.link(D.objects.new("P"+i,null));
        return objects.length;
    "#,
    );
    measure("B2-read", 9, "return C.scene.frame_current");
    measure("B2-frame", 9, "C.scene.frame_set(2); return 2");
    measure("reset", 1, "await ba.session.reset({});");
    measure(
        "setup-grid",
        1,
        r#"
        C.scene.collection.objects.link(D.objects.new("Grid",D.meshes.new("Grid")));
        const n=50000,p=new Float32Array(3*n), ids=new Int32Array(3*n), sizes=new Int32Array(n);
        for(let i=0;i<n;i++){
            p[3*i]=i%250; p[3*i+1]=Math.floor(i/250); p[3*i+2]=Math.sin(i/250);
            const q=i>>1, a=q+(q/249|0), b=a+1, c=a+250, d=c+1;
            ids[3*i]=i%2?b:a; ids[3*i+1]=i%2?d:b; ids[3*i+2]=c; sizes[i]=3;
        }
        ba.bulk.mesh_upload({object:"Grid",positions:p,face_vertices:ids,face_sizes:sizes});
        return D.objects.get("Grid").data.vertices.length;
    "#,
    );
    measure(
        "B3-rna",
        5,
        r#"
        const mesh=D.objects.get("Grid").data;
        let sum=0;
        for(let i=0;i<10000;i++){
            const ob=D.objects.get("Grid"), v=mesh.vertices[i];
            sum+=ob.location.x+ob.rotation_euler.z+v.co.x;
            ob.location=[i,0,0]; ob.rotation_euler=[0,0,i/10000]; v.co=[i%250,i/250|0,0];
        }
        return sum;
    "#,
    );
    measure(
        "B4-foreach",
        9,
        r#"
        const v=D.objects.get("Grid").data.vertices, p=new Float32Array(150000);
        v.foreach_get("co",p); v.foreach_set("co",p); return p[3];
    "#,
    );
    measure(
        "B4-bulk",
        9,
        r#"
        const m=ba.bulk.mesh_read({object:"Grid",evaluated:false,normals:false});
        ba.bulk.mesh_upload({object:"Grid",positions:m.positions,face_vertices:m.face_vertices,face_sizes:m.face_sizes});
        return m.positions.length;
    "#,
    );
    measure(
        "B5-kernel",
        7,
        r#"
        const start=Date.now();
        const m=ba.bulk.mesh_read({object:"Grid",evaluated:false,normals:false});
        const read=Date.now(), p=m.positions, f=m.face_vertices;
        let sum=0;
        for(let i=0;i<f.length;i+=3){
            const a=f[i]*3,b=f[i+1]*3,c=f[i+2]*3;
            for(let j=0;j<3;j++){
                const x=p[a+j],y=p[b+j],z=p[c+j];
                sum+=Math.max(x,y,z)-Math.min(x,y,z)+(x-y)*(x-y)+(y-z)*(y-z)+(z-x)*(z-x);
            }
        }
        return [read-start,Date.now()-read,f.length/3,sum];
    "#,
    );
    measure(
        "setup-image",
        1,
        "D.images.new('Pixels',1024,1024,true,true);",
    );
    measure(
        "B4-pixels",
        7,
        r#"
        const image=D.images.get("Pixels"), p=new Float32Array(1024*1024*4);
        image.pixels.foreach_get(p); image.pixels.foreach_set(p); return p.length;
    "#,
    );
}
