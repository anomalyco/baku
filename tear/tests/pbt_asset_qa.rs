//! Independent, analytically known results across the real script boundary.
#[path = "support/scene.rs"]
mod scene;
use blender_sys::shared_engine;
use scene::Scene;
use serde_json::json;
use tear_pbt::prelude::*;

#[tear_pbt::test(profile = "pr")]
fn transformed_card() {
    let cases = r#gen::tuple((
        r#gen::i32_range(-40..=40),
        r#gen::i32_range(1..=20),
        r#gen::i32_range(1..=20),
        r#gen::bool(),
        r#gen::i32_range(1..=5),
        r#gen::i32_range(-5..=5),
    ));
    property(cases, |_, (x, w, h, closed, scale, shift)| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let root = tempfile::tempdir().unwrap();
            let out = s.ok(
                "script.run",
                json!({
                    "root":root.path(),
                    "params":{"x":x,"w":w,"h":h,"closed":closed,"scale":scale,"shift":shift},
                    "code":r#"
                    const m=D.meshes.new("Card");
                    const f=params.closed ? [[0,2,1],[0,1,3],[1,2,3],[2,0,3]] : [[0,1,2]];
                    m.from_pydata([[0,0,0],[params.w,0,0],[0,params.h,0],[0,0,1]],[],f);
                    const o=D.objects.new("Card",m); C.scene.collection.objects.link(o);
                    o.location=[params.x,1,3];
                    o.scale=[-params.scale,1,1];
                    o.shape_key_add({name:"Basis",from_mix:false});
                    const key=o.shape_key_add({name:"Offset",from_mix:false});
                    for (const p of key.data) p.co=[p.co[0],p.co[1],p.co[2]+2*params.shift];
                    key.value=0.5;
                    return await ba.export.glb({path:"card.glb"});
                "#}),
            );
            assert_eq!(s.js("return C.scene.objects.length"), 1);
            let qa = &out["result"];
            assert_eq!(qa["triangles"], if closed { 4 } else { 1 });
            assert_eq!(qa["degenerate_tris"], 0);
            assert_eq!(qa["non_manifold_edges"], if closed { 0 } else { 3 });
            let z = i32::from(closed);
            assert_eq!(
                qa["bounds_yup"],
                json!({"min":[x-w*scale,3+shift,-1-h],"max":[x,3+shift+z,-1],"size":[w*scale,z,h]})
            );
            assert_eq!(
                qa["bytes"],
                root.path().join("card.glb").metadata().unwrap().len()
            );
        })
    })
    .property_id("P-GLB-QA")
    .title("Y-up bounds and edge incidence for morphed, reflected open and closed meshes")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn one_changed_pixel() {
    let cases = r#gen::tuple((
        r#gen::u32_range(0..=7),
        r#gen::u32_range(0..=7),
        r#gen::u8_range(1..=255),
        r#gen::bool(),
    ));
    property(cases, |_, (x, y, delta, above)| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let root = tempfile::tempdir().unwrap();
            let mut img = image::RgbImage::new(8, 8);
            img.save(root.path().join("a.png")).unwrap();
            img.put_pixel(x, y, image::Rgb([delta, 0, 0]));
            img.save(root.path().join("b.png")).unwrap();
            let out = s.ok(
                "script.run",
                json!({
                    "root":root.path(),
                    "params":{"threshold":delta-u8::from(above)},
                    "code":r#"
                    const s=await ba.image.stats({path:"b.png",mask:"r>0"});
                    const d=await ba.image.diff({a:"a.png",b:"b.png",threshold:params.threshold});
                    const stats=await ba.image.stats({paths:["b.png","a.png"]});
                    const pairs=await ba.image.diff({sequence:"*.png",threshold:params.threshold});
                    return [s.mask.bbox,s.r.max,d.changed_pixels,d.identical,d.max_abs_diff,
                        stats.results.map(v=>v.r.max),pairs.results.map(v=>v.changed_pixels)];
                "#}),
            );
            assert_eq!(
                out["result"],
                json!([
                    [x, y, x, y],
                    delta,
                    u8::from(above),
                    false,
                    delta,
                    [delta, 0],
                    [u8::from(above)]
                ])
            );
        })
    })
    .property_id("P-IMG-CODEMODE")
    .title("Mask location, exact identity and strict channel thresholds in Code Mode")
    .check();
}
