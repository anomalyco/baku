use crate::{Draft, graph, vm};
use anyhow::Result;
use ba_scene_graph::shader::Value;
use serde_json::json;

#[test]
fn cli_preserves_modeling_facets_and_publishes_shading() -> Result<()> {
    let mut draft = Draft::default();
    // Exercise the actual CLI facade: its file-effect wrappers must not
    // accidentally hide modelers or let uncommitted handles leak out.
    let script = concat!(
        include_str!("../../../ba-cli/src/native/script.js"),
        r#"
        ba.session.reset({width:640,height:640});
        const s=ba.shape;
        const m=ba.mat("ceramic",{clearcoat:0.7,ior:1.45,bump:0.04});
        const part=s.cyl(1,2,{mat:m,segs:32});
        part.move(3,0,0).commit("Body");
        part.move(-3,0,0).flat().commit("Copy");
        ba.studio("product");
        ba.camera.frame("all",{fill:.82});
        return part.stats();
    },ba);"#
    );
    let result = vm::run(&mut draft, &json!({"code":script}))?;
    let stats = &result["result"]["result"];
    assert_eq!(stats["watertight"], true);
    assert_eq!(stats["bbox"]["min"][0], -1.);
    assert_eq!(draft.doc.meshes[0].material, draft.doc.meshes[1].material);
    let session = graph::session(&draft.doc)?;
    let head = session.head();
    let mesh = head.mesh_view(graph::stable_id(0x40, 0)).unwrap();
    assert_eq!(
        mesh.uv.unwrap().len(),
        3 * stats["tris"].as_u64().unwrap() as usize
    );
    assert_eq!(mesh.normals.unwrap().len(), mesh.uv.unwrap().len());
    assert!(
        head.mesh_view(graph::stable_id(0x40, 1))
            .unwrap()
            .normals
            .is_none()
    );
    let material = head.material(mesh.slots[0]).unwrap();
    let surface = material
        .nodes
        .values()
        .find(|node| node.ty == "principled_bsdf")
        .unwrap();
    assert_eq!(surface.params["coat"], Value::F32(0.7));
    assert_eq!(surface.params["ior"], Value::F32(1.45));
    assert!(material.links.iter().any(|link| link.inlet == "normal"));
    assert!(head.camera(head.render_settings().camera).is_some());
    for i in 0..3 {
        assert!(head.light(graph::stable_id(0x30, i)).is_some());
    }
    Ok(())
}

#[test]
fn failed_chain_does_not_publish_partial_scene() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let run = |code: &str| crate::execute(dir.path(), "script.run", &json!({"code":code}));
    let before = run("ba.shape.box(1).commit('A');")?;
    let error = run("ba.shape.box(1).commit('B'); ba.shape.cyl(-1,2);").unwrap_err();
    assert!(error.to_string().contains("positive"), "{error:#}");
    let after = crate::execute(dir.path(), "session.info", &json!({}))?;
    assert_eq!(before["root"], after["root"]);
    assert_eq!(after["entities"], 1);
    Ok(())
}

#[test]
fn hollow_and_closed_profiles_and_bishop_seam() -> Result<()> {
    let mut draft = Draft::default();
    let result = vm::run(
        &mut draft,
        &json!({"code":r#"
        const s=ba.shape;
        const path=Array.from({length:32},(_,i)=>{
            const a=i*Math.PI/16;
            return [Math.cos(a),Math.sin(a),.2*Math.sin(3*a)];
        });
        const plate=s.extrude2d([[0,0],[6,0],[6,3],[0,3]],0,1,
            {holes:[[[1,1],[2,1],[2,2],[1,2]],[[4,1],[4,2],[5,2],[5,1]]]});
        const ring=s.revolve([[1,0],[2,0],[2,1],[1,1],[1,0]]);
        const tube=s.tube(path,.04,{closed:true});
        const open=s.tube(path,.02,{caps:false});
        return [plate,ring,tube,open,open.solidify(.004)].map(x=>x.stats());
    "#}),
    )?;
    let stats = &result["result"];
    assert_eq!(stats[0]["volume"], 16.);
    for i in [0, 1, 2, 4] {
        assert_eq!(stats[i]["watertight"], true, "{}", stats[i]);
    }
    assert_eq!(stats[3]["watertight"], false);
    assert!(stats[3]["boundary_edges"].as_u64().unwrap() > 0);
    Ok(())
}

#[test]
fn rounded_box_preserves_bounds_and_converges_to_exact_volume() -> Result<()> {
    let cube = super::solids::build("box", &[json!(2)], &json!({}))?;
    let mut error = f64::INFINITY;
    let r = 0.25;
    let d = 2. - 2. * r;
    let exact = d * d * d + 6. * d * d * r + std::f64::consts::PI * r * r * (3. * d + 4. * r / 3.);
    for n in [1, 2, 4, 8, 16] {
        let geometry = super::round::rounded(&cube, r as f32, n)?;
        assert_eq!(super::bounds(&geometry), super::bounds(&cube));
        let stats = crate::topology::inspect(&crate::Object {
            geometry,
            ..Default::default()
        })?;
        assert_eq!(stats["watertight"], true);
        let delta = (stats["signed_volume"].as_f64().unwrap() - exact).abs();
        assert!(delta < error, "n={n}, {delta} >= {error}");
        error = delta;
    }
    assert!(error < 0.002);
    Ok(())
}

#[test]
fn edge_masks_select_distinct_creases() -> Result<()> {
    let result = vm::run(
        &mut Draft::default(),
        &json!({"code":r#"
        const s=ba.shape;
        const shapes=["top_rim","bottom_rim","vertical","horizontal","outer_rim","rim","convex","all"]
            .map(mask=>s.box(2,1,.5).fillet(mask,.08,4));
        shapes.push(s.cyl(.35,.3,{axis:"y"}).fillet("rim",.03),s.cyl(.35,.3).fillet("top_rim",.03),s.pipe(.3,.25,1).bevel("outer_rim",.015),
            s.box(1,.1,.05).bevel("vertical",.025,5),s.box(.8,.8,.45).fillet("all",.18,6));
        return shapes.map(x=>x.stats());
    "#}),
    )?;
    let stats = result["result"].as_array().unwrap();
    for item in stats {
        assert_eq!(item["watertight"], true, "{item}");
        assert!(item["volume"].as_f64().unwrap() > 0.);
    }
    assert!(stats[0]["volume"].as_f64() > stats[3]["volume"].as_f64());
    assert!(stats[2]["volume"].as_f64() > stats[7]["volume"].as_f64());
    Ok(())
}

#[test]
fn studio_glb_exports_subject_with_uvs_and_normals_atomically() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let run = |code: &str| crate::execute(dir, "script.run", &json!({"code":code,"root":dir}));
    run(r#"ba.session.reset({width:640,height:640});
        ba.shape.box(1).fillet("all",.04).mat("walnut").commit("Box");
        ba.studio("product");ba.camera.frame("all");"#)?;
    let path = dir.join("model.glb");
    assert!(run("ba.export.glb({path:'model.glb'}); ba.shape.sphere(-1);").is_err());
    assert!(!path.exists());
    let result = crate::execute(dir, "export.glb", &json!({"path":path}))?;
    assert_eq!(result["objects"], 1);
    assert_eq!(result["non_manifold_edges"], 0);
    let bytes = std::fs::read(&path)?;
    let len = u32::from_le_bytes(bytes[12..16].try_into()?) as usize;
    let glb: serde_json::Value = serde_json::from_slice(&bytes[20..20 + len])?;
    let attrs = &glb["meshes"][0]["primitives"][0]["attributes"];
    assert!(attrs["NORMAL"].is_number() && attrs["TEXCOORD_0"].is_number());
    assert_eq!(glb["cameras"][0]["perspective"]["aspectRatio"], 1.);
    let base = &glb["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"];
    assert!(base[0].as_f64() > base[1].as_f64());
    Ok(())
}
