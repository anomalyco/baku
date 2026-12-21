//! Run under ba-native-script's dependency closure (like mbt_bpy_native_parity).
//! BA_CYCLES_WORKER enables pixel assertions on all 1024 material swatches.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "native-bpy-mbt"))]
#[test]
fn native_shapes() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "--release",
                "-p",
                "ba-native-script",
                "--test",
                "pbt_shape_dsl"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "native-bpy-mbt")]
mod native {
    use anyhow::{Context, Result, ensure};
    use ba_core::cycles_live::{LiveConfig, StudioRenderer};
    use ba_native_script::execute;
    use serde_json::json;
    use std::path::Path;

    const TRIALS: usize = 1024;
    const BATCH: usize = 32;
    const DRIVER: &str = r#"
        ba.session.reset({width:256,height:128});
        const s=ba.shape;
        function solid(shape) {
            const t=shape.stats();
            if(!t.watertight || t.degenerate!==0 || t.boundary_edges!==0 || t.non_manifold!==0 ||
               !(t.volume>0) || !Number.isFinite(t.volume) || ![...t.bbox.min,...t.bbox.max].every(Number.isFinite))
                throw new Error("expected oriented solid: "+JSON.stringify(t));
        }
        function near(a,b){
            if(!Number.isFinite(a)||!Number.isFinite(b)||Math.abs(a-b)>1e-5)throw new Error(a+" != "+b);
        }
        for(let j=0;j<params.count;j++) {
            const i=j+params.first;
            let seed=(1234567+i*701)>>>0;
            const random=()=>{seed=(1664525*seed+1013904223)>>>0;return seed/4294967296;};
            const r=.45+random()*.4,h=1.5+random(),n=8+i%9;
            try {
                BODY
            } catch(e) { throw new Error("trial "+i+": "+e.message); }
        }
    "#;

    fn run(dir: &Path, first: usize, body: &str, after: &str) -> Result<()> {
        let code = DRIVER.replace("BODY", body) + after + ";return params.count;";
        let r = execute(
            dir,
            "script.run",
            &json!({"root":dir,"code":code,"params":{"count":BATCH,"first":first}}),
        )
        .with_context(|| format!("batch {first}"))?;
        ensure!(
            r["engine"] == "ba-core" && r["libbaku_loaded"] == false && r["result"] == BATCH,
            "incomplete native transaction: {r}"
        );
        Ok(())
    }
    fn trials(body: &str) -> Result<()> {
        let tmp = tempfile::tempdir()?;
        for first in (0..TRIALS).step_by(BATCH) {
            run(tmp.path(), first, body, "")?;
        }
        Ok(())
    }

    #[test]
    fn p_sh_1_closed_builders() -> Result<()> {
        trials(
            r#"
            const opts={segs:n,rings:7};
            solid(s.box(r,2*r,h));solid(s.cyl(r,h,{...opts,axis:["x","y","z"][i%3]}));
            solid(s.cone(r,i%2?.3*r:0,h,opts));solid(s.sphere(r,opts));solid(s.icosphere(r,1+i%2));
            solid(s.torus(2*r,.22*r,opts));solid(s.pipe(r,.6*r,h,opts));solid(s.polygon(n,r,h));
            solid(s.revolve([[0,0],[r,.1],[.9*r,h],[0,h]],opts));
            solid(s.extrude2d([[0,0],[4,0],[4,3],[2,2],[0,3]],0,h,{holes:[[[.25,.3],[r,.3],[r,1],[.25,1]]]}));
            const path=[[0,0,0],[.1,0,.5*h],[.2,.1,h]];
            solid(s.tube(s.spline(path,2),[.09,.08,.08,.09,.1],opts));
            solid(s.arcTube([0,0,h],r,.8*r,-30,150,.06,opts));
            const p=[[0,0],[.1,0],[.1,.2],[0,.15]];
            solid(s.sweep(p,path,{twistDeg:20*r,scale:[1,.8,1]}));
            solid(s.loft(path.map(([x,y,z])=>p.map(([a,b])=>[x+a,y+b,z]))));
            solid(s.sdf([{type:"sphere",r},{type:"capsule",a:[0,0,0],b:[r,0,0],r:.55*r,k:.15*r}],{res:10}));
        "#,
        )
    }
    #[test]
    fn p_sh_2_modifier_chains() -> Result<()> {
        trials(
            r#"
            const w=.024+random()*.02;
            const g=s.box(2,2,h).add(s.box(.7,.8,.5,{at:[1,0,0]}))
                .cut(s.cyl(r*.3,4,{segs:n})).intersect(s.box(2.2,2.2,h*.8));
            solid(g);
            const rounded=g.fillet("top_rim",w,2+i%3).bevel("bottom_rim",w);
            solid(rounded);
            const hollow=rounded.shell(w*.24,{openTop:false});
            solid(hollow);solid(hollow.subsurf(1));
            solid(s.cyl(r,h,{segs:n}).shell(.04));solid(s.plane(r,h).solidify(w));
            solid(s.box(r,h,1).fillet("all",w,2+i%5));
            const bevel=s.box(2,1,h).bevel("vertical",w);
            solid(bevel);
            near(bevel.stats().volume,(2-2*w*w)*h);
        "#,
        )
    }
    #[test]
    fn p_sh_3_relational_placement() -> Result<()> {
        trials(
            r#"
            const z=40*random()-20;
            const a=s.box(r,h,.52).rot(10,20,45*r).mirror("x"),b=s.cyl(r,h,{segs:n,at:[r,-h,z]});
            near(a.z0(z).stats().bbox.min[2],z);
            near(a.on(b).stats().bbox.min[2],b.stats().bbox.max[2]);
            near(a.on(b,{gap:r}).stats().bbox.min[2],b.stats().bbox.max[2]+r);
            for(const k of [0,1,2]){
                const mode=["min","center","max"][(i+k)%3],axis="xyz"[k];
                const anchor=({min,max})=>mode==="center"?(min[k]+max[k])/2:mode==="min"?min[k]:max[k];
                near(anchor(a.align(axis,mode,z).stats().bbox),z);
                near(anchor(a.align(axis,mode,b).stats().bbox),anchor(b.stats().bbox));
            }
        "#,
        )
    }
    #[test]
    fn p_sh_4_material_swatches() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let worker = std::env::var_os("BA_CYCLES_WORKER");
        let mut renderer = StudioRenderer::default();
        for first in (0..TRIALS).step_by(BATCH) {
            run(
                dir.path(),
                first,
                r#"
                const presets="steel brushed_steel chrome aluminum gold brass copper glass tinted_glass water plastic rubber leather crimson_clearcoat ceramic wood walnut oak marble concrete terracotta fabric carbon neon".split(" ");
                const m=ba.mat(presets[i%24],{roughness:.15+random()*.6,bump:random()*.03,clearcoat:random()*.5});
                s.sphere(.37,{at:[j%8-3.5,Math.floor(j/8)-1.5,0],segs:16,rings:10,mat:m}).commit("Ball"+j);
            "#,
                r#"
                ba.camera.add({location:[0,0,12],lens:54});
                ba.light.add({type:"AREA",location:[-1,1,5],size:6,energy:900});
                ba.session.save({path:"swatch.blend",overwrite:true});
            "#,
            )?;
            let path = dir.path().join("swatch.blend");
            let mut store = ba_core::SceneStore::new(ba_scene_graph::Scene::default().build()?);
            ba_core::blend_bridge::load_blend_to_store(&path, &mut store)?;
            if let Some(binary) = &worker {
                renderer.load(&path, LiveConfig::new(binary.into(), 256, 128, vec![4]))?;
                let frame = renderer.next_frame(false)?;
                ensure!(
                    frame.linear.iter().flatten().all(|x| x.is_finite()),
                    "nonfinite pixels"
                );
                for j in 0..BATCH {
                    let mut lo = u8::MAX;
                    let mut hi = u8::MIN;
                    for y in 4..28 {
                        for x in 4..28 {
                            let i = 4 * ((32 * (j / 8) + y) * 256 + 32 * (j % 8) + x);
                            for c in &frame.rgba8[i..i + 3] {
                                lo = lo.min(*c);
                                hi = hi.max(*c);
                            }
                        }
                    }
                    ensure!(
                        hi.saturating_sub(lo) > 2,
                        "blank swatch: batch {first} tile {j}"
                    );
                }
            }
        }
        eprintln!(
            "P-SH-4: {TRIALS} swatches; pixel gate: {}",
            worker.is_some()
        );
        Ok(())
    }
    #[test]
    fn p_sh_5_teaching_errors() -> Result<()> {
        trials(
            r#"
            for(const [bad,hint] of [[()=>s.sphere(-r),"positive"],[()=>s.box(1).bevel("bad"+i,.01),"vertical"],
                [()=>s.revolve([]),"profile"],[()=>ba.mat("bad"+i),"steel"],[()=>s.cyl(r,h,{axis:"w"}),"axis"],
                [()=>s.extrude2d([[0,0],[1,1],[0,1],[1,0]],0,h),"profile"]]){
                let msg="";
                try{bad();}catch(e){msg=e.message;}
                if(!msg.includes(hint)||msg.includes("\n"))throw new Error("expected "+hint+" in "+msg);
            }
        "#,
        )
    }
}
