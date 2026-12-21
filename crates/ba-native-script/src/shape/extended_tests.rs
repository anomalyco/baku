use crate::{Draft, vm};
use anyhow::{Context, Result};
use serde_json::{Value, json};

fn run(code: &str) -> Result<Value> {
    let mut draft = Draft::default();
    vm::run(&mut draft, &json!({ "code": code }))
}

fn run_session(draft: &mut Draft, code: &str) -> Result<Value> {
    vm::run(draft, &json!({ "code": code }))
}

#[test]
fn core_solids_are_watertight_and_centered() -> Result<()> {
    let out = run(r##"
        const { box, rbox, cyl, cone, sphere, capsule, dome, wedge, torus, pipe, cushion, gear, strut, revolve } = ba.shape;
        const shapes = {
            box: box(0.4, 0.3, 0.2),
            rbox_scalar: rbox(0.4, 0.3, 0.2, 0.03),
            rbox_rolled: rbox(0.4, 0.3, 0.2, { xy: 0.04, top: 0.02, bottom: 0.01 }),
            cyl: cyl(0.1, 0.3),
            cone: cone(0.1, 0.04, 0.3),
            sphere: sphere(0.12),
            capsule: capsule(0.05, 0.3),
            dome: dome(0.15, 0.1),
            wedge: wedge(0.2, 0.3, 0.15),
            torus: torus(0.2, 0.05, { axis: "y" }),
            pipe: pipe(0.1, 0.07, 0.2),
            cushion: cushion(0.5, 0.5, 0.12, { puff: 0.3, bottomFlat: true }),
            gear: gear(12, { module: 0.01, h: 0.02, bore: 0.02 }),
            strut: strut([0, 0, 0], [0.2, 0.1, 0.3], 0.015),
            vase: revolve([[0.04, 0], [0.08, 0.08], [0.05, 0.2]], { segs: 48, flutes: 12, fluteDepth: 0.004 }),
        };
        const res = {};
        for (const [k, s] of Object.entries(shapes)) res[k] = s.stats();
        return res;
    "##)?;
    for (k, v) in out["result"].as_object().unwrap() {
        assert_eq!(v["watertight"], true, "{k} not watertight: {v}");
        assert!(v["volume"].as_f64().unwrap() > 0.0, "{k} non-positive volume: {v}");
        if !matches!(k.as_str(), "strut" | "vase") {
            let c = v["center"].as_array().unwrap();
            for (axis, coord) in c.iter().enumerate().take(3) {
                assert!(coord.as_f64().unwrap().abs() < 1e-3, "{k} center[{axis}] not 0: {v}");
            }
        }
    }
    Ok(())
}

#[test]
fn revolve_cw_ccw_and_moved_radial_stay_watertight() -> Result<()> {
    let out = run(r##"
        const { revolve, tube, cyl } = ba.shape;
        const topDown = revolve([[0, 0.03], [0.04, 0.03], [0.05, 0.0], [0.21, -0.23], [0.205, -0.235], [0.045, -0.006], [0, -0.006]], { segs: 96 });
        const botUp = revolve([[0, -0.006], [0.045, -0.006], [0.205, -0.235], [0.21, -0.23], [0.05, 0.0], [0.04, 0.03], [0, 0.03]], { segs: 96 });
        const cw = revolve([[0.1, 0], [0.1, 0.1], [0.14, 0.1], [0.14, 0], [0.1, 0]], { segs: 48 });
        const ccw = revolve([[0.1, 0], [0.14, 0], [0.14, 0.1], [0.1, 0.1], [0.1, 0]], { segs: 48 });
        const reach = 0.27;
        const leg = tube([[0, 0, 0.08], [reach * 0.5, 0, 0.075], [reach * 0.85, 0, 0.045], [reach, 0, 0.03]], t => 0.022 - 0.01 * t, { segs: 32 });
        const foot = cyl(0.022, 0.02).z0(0).at([reach, 0, 0.01]);
        const baseMoved = leg.join(foot).radial(4).move(0, -0.80, 0);
        return { td: topDown.stats(), bu: botUp.stats(), cw: cw.stats(), ccw: ccw.stats(), bm: baseMoved.stats() };
    "##)?;
    for (k, v) in out["result"].as_object().unwrap() {
        assert_eq!(v["watertight"], true, "{k} not watertight: {v}");
        assert_eq!(v["boundary_edges"], 0, "{k} boundary: {v}");
        assert_eq!(v["non_manifold"], 0, "{k} non_manifold: {v}");
        assert!(v["volume"].as_f64().unwrap() > 0.0, "{k} negative volume: {v}");
    }
    Ok(())
}

#[test]
fn anchors_and_placement_eliminate_trig() -> Result<()> {
    let out = run(r##"
        const { box, cyl, qa } = ba.shape;
        const base = box(0.4, 0.3, 0.05).z0(0).withAnchor("spout", [0, -0.15, 0.02], { dir: [0, -1, 0] }).put("Base");
        const drum = cyl(0.08, 0.2).on(base).put("Drum");
        const cap = cyl(0.09, 0.02).on(drum).put("Cap");
        const a = base.anchor("spout");
        return { base: base.bbox, drum: drum.bbox, cap: cap.bbox, spout: a, qa: qa() };
    "##)?;
    let r = &out["result"];
    assert!((r["base"]["min"][2].as_f64().unwrap() - 0.0).abs() < 1e-4);
    assert!((r["drum"]["min"][2].as_f64().unwrap() - 0.05).abs() < 1e-4);
    assert!((r["cap"]["min"][2].as_f64().unwrap() - 0.25).abs() < 1e-4);
    assert!(r["qa"]["floating"].as_array().unwrap().is_empty());
    assert_eq!(r["qa"]["watertight"], 3);
    Ok(())
}

#[test]
fn modifiers_deform_cleave_recess_mirror_flip_work() -> Result<()> {
    let out = run(r##"
        const { box } = ba.shape;
        const half = box(0.4, 0.4, 0.4).cleave("z", 0, { keep: "+" });
        const recessed = box(0.4, 0.2, 0.3).recess("front", { w: 0.2, h: 0.1, depth: 0.03 });
        const drilled = box(0.4, 0.2, 0.3).hole("top", { r: 0.04 });
        const louvered = box(0.4, 0.3, 0.3).louver("right", { count: 4, w: 0.12, h: 0.015, depth: 0.02, gap: 0.02 });
        const bent = box(0.4, 0.1, 0.02).deform("bend", { axis: "x", towards: "+z", angle: 40 });
        const pair = box(0.1).move(0.2, 0, 0).mirror("x");
        const one = box(0.1).move(0.2, 0, 0).flip("x");
        const disjoint = box(0.2).cut(box(0.1).move(5, 0, 0));
        return {
            halfVol: half.stats().volume,
            recVol: recessed.stats().volume,
            holeVol: drilled.stats().volume,
            louverWt: louvered.stats().watertight,
            bentZ: bent.stats().size[2],
            pairVol: pair.stats().volume,
            oneVol: one.stats().volume,
            disjointWt: disjoint.stats().watertight,
        };
    "##)?;
    let r = &out["result"];
    assert!((r["halfVol"].as_f64().unwrap() - 0.032).abs() < 1e-4);
    assert!(r["recVol"].as_f64().unwrap() < 0.024);
    assert!(r["holeVol"].as_f64().unwrap() < 0.024);
    assert_eq!(r["louverWt"], true);
    assert!(r["bentZ"].as_f64().unwrap() > 0.03);
    assert!((r["pairVol"].as_f64().unwrap() - 0.002).abs() < 1e-4);
    assert!((r["oneVol"].as_f64().unwrap() - 0.001).abs() < 1e-4);
    assert_eq!(r["disjointWt"], true);
    assert!(out["qa"]["warnings"].as_array().unwrap().iter().any(|w| w["code"] == "BA308"));
    Ok(())
}

#[test]
fn surgical_edits_groups_and_turntable_preserve_unrelated_parts() -> Result<()> {
    let mut draft = Draft::default();
    run_session(&mut draft, r##"
        const { box, cyl, studio, frame } = ba.shape;
        box(0.2, 0.2, 0.03).z0(0).mat("cast_iron").put("Base");
        cyl(0.015, 0.25).on("Base").mat("steel").put("Arm");
        cyl(0.08, 0.1).on("Arm").mat("matte_plastic").put("Shade");
        studio("product"); frame("all");
    "##)?;
    let out = run_session(&mut draft, r##"
        const { doc, group, key, turntable, mat, cyl } = ba.shape;
        doc.update("Shade", { mat: mat("matte_ceramic", { color: "#8da38e", roughness: 0.65, dirt: 0.15 }) });
        cyl(0.015, 0.02).on("Base", { offset: [0.05, 0] }).mat("brushed_brass").put("Dial");
        const head = group("Head", ["Shade"], { pivot: "bottom", rot: [18, 0, 0] });
        key(head, 1, { rot: [18, 0, 0] });
        key(head, 12, { rot: [-6, 0, 0] });
        turntable(12, { fps: 24 });
        return { info: doc.info(), list: doc.list().map(x => x.name), hasHead: doc.has("Head") };
    "##)?;
    let r = &out["result"];
    assert_eq!(r["info"]["parts"], 4);
    assert_eq!(r["info"]["groups"], 1);
    assert_eq!(r["hasHead"], true);
    // Round-trip through persistent scene.bin (regression test for duplicate field `rotation`).
    let dir = tempfile::TempDir::new()?;
    crate::execute(dir.path(), "script.run", &json!({ "code": r##"
        ba.shape.box(0.2, 0.2, 0.05).z0(0).put("Base");
        ba.shape.cyl(0.05, 0.1).on("Base").put("Shade");
    "## }))?;
    crate::execute(dir.path(), "script.run", &json!({ "code": r##"
        ba.shape.doc.update("Shade", { rotBy: [18, 0, 0], mat: ba.shape.mat("matte_ceramic", { color: "#8da38e", roughVar: 0.15, dirt: 0.1 }) });
        ba.shape.cyl(0.01, 0.02).on("Base").put("Dial");
    "## }))?;
    let reload = crate::execute(dir.path(), "script.run", &json!({ "code": "return ba.shape.doc.list().map(x => x.name);" }))?;
    assert_eq!(reload["result"].as_array().unwrap().len(), 3);
    // Test rbox {xz} upright panel, {xy, bottom} (top defaults 0), and overlapping radial(5) hub!
    let extra = run(r##"
        const { rbox, box, cyl } = ba.shape;
        const panel = rbox(0.3, 0.012, 0.2, { xz: 0.03 });
        const tray = rbox(0.3, 0.2, 0.02, { xy: 0.03, bottom: 0.008 });
        const star = box(0.25, 0.03, 0.02).move(0.1, 0, 0).radial(5);
        box(0.05).put("F", { unique: true });
        box(0.05).put("F", { unique: true });
        return { p: panel.stats().watertight, t: tray.stats().watertight, s: star.stats().tris > 0, count: ba.shape.doc.list("F").length };
    "##)?;
    assert_eq!(extra["result"], json!({ "p": true, "t": true, "s": true, "count": 2 }));
    let blend = crate::export::blend(&draft.doc)?;
    assert!(!blend.is_empty());
    Ok(())
}

#[test]
fn diagnostics_teach_with_fuzzy_matches_and_preserve_values() {
    let err = run(r##"ba.shape.mat("brazz", { roughness: 0.2 })"##).unwrap_err().to_string();
    assert!(err.contains("BA102") && err.contains("brass") && err.contains("0.2"), "{err}");
    let err = run(r##"ba.shape.mat("walnut", { roughnes: 0.4 })"##).unwrap_err().to_string();
    assert!(err.contains("BA103") && err.contains("roughness") && err.contains("0.4"), "{err}");
    let err = run(r##"ba.shape.box(0.4, 0.3, 0.2).fillet("all", 0.15)"##).unwrap_err().to_string();
    assert!(err.contains("BA304"), "{err}");
    let err = run(r##"ba.shape.box(1).fillet("top_edge", 0.05)"##).unwrap_err().to_string();
    assert!(err.contains("BA306") && err.contains("top_rim"), "{err}");
    let err = run(r##"ba.shape.box(1).put("Leg"); ba.shape.box(1).put("Leg");"##).unwrap_err().to_string();
    assert!(err.contains("BA201"), "{err}");
    let err = run(r##"ba.shape.frame("all", { fill: 1.4 })"##).unwrap_err().to_string();
    assert!(err.contains("BA205"), "{err}");
    let err = run(r##"ba.shape.box(1).bevel(0.01)"##).unwrap_err().to_string();
    assert!(err.contains("BA306") && err.contains("0.01"), "{err}");
    let err = run(r##"ba.shape.box(1).join()"##).unwrap_err().to_string();
    assert!(err.contains("BA301"), "{err}");
}

#[test]
fn preset_count_is_exact_36_and_blend_roundtrips_all_patterns() -> Result<()> {
    let mut draft = Draft::default();
    let out = run_session(&mut draft, r##"
        const { box, mat, studio, frame } = ba.shape;
        const patterns = ["none","noise","wood","marble","brushed","pebble","stripes","wave","checker","voronoi","carbon"];
        patterns.forEach((p, i) => {
            box(0.1).move(i * 0.15, 0, 0).mat(mat("matte_plastic", { color: "#4a7c59", color2: "#1f3a29", pattern: p, bump: 0.02, roughVar: 0.1, round: 0.002 })).put("P_" + p);
        });
        box(0.1).move(0, 0.2, 0).mat(mat("ceramic", { sss: 0.2, aniso: 0.5, anisoRot: 45, sheen: 0.3, thinFilm: 320, coatRough: 0.08, dirt: 0.2 })).put("FullPbr");
        studio("product");
        frame("all");
        return { count: mat.presets.length };
    "##)?;
    assert_eq!(out["result"]["count"], 36);
    let blend = crate::export::blend(&draft.doc)?;
    let tmp = tempfile::Builder::new().suffix(".blend").tempfile()?;
    std::fs::write(tmp.path(), &blend)?;
    let mut store = ba_core::SceneStore::new(ba_scene_graph::Scene::default().build()?);
    ba_core::blend_bridge::load_blend_to_store(tmp.path(), &mut store)?;
    assert!(store.head().revision() >= 1);
    Ok(())
}
#[test]
fn frame_then_turntable_keeps_camera_keyframes() -> Result<()> {
    let mut draft = Draft::default();
    run_session(&mut draft, r##"
        const { box, studio, frame, turntable } = ba.shape;
        box(0.2).z0(0).put("Cube");
        studio("product");
        frame("all", { azimuth: 42, elevation: 18, fill: 0.82 });
        turntable(4, { azimuth: 42, elevation: 18, fill: 0.82 });
    "##)?;
    let ev1 = run_session(&mut draft, "return ba.shape._evalFrame(1);")?;
    let ev2 = run_session(&mut draft, "return ba.shape._evalFrame(2);")?;
    assert_eq!(ev1["result"], true, "frame 1 should evaluate camera curves");
    assert_eq!(ev2["result"], true, "frame 2 should evaluate camera curves");
    Ok(())
}

#[test]
fn sky_nishita_roundtrips_to_blend_and_dof_sets_camera() -> Result<()> {
    let mut draft = Draft::default();
    let out = run_session(&mut draft, r##"
        const { box, sky, frame, camera } = ba.shape;
        box(0.4).z0(0).mat("stone").put("Rock");
        sky("nishita", { sunElevation: 14, sunRotation: 35, air: 1.0, dust: 1.4, ozone: 1.2, strength: 0.35 });
        frame("all", { azimuth: 30, elevation: 15, dof: { focus: "auto", fstop: 2.0 } });
        camera({ name: "CloseCam", at: [0, -1.5, 0.2], look: [0, 0, 0.2], dof: { focus: 1.5, fstop: 1.4 }, active: false });
        return { world: C.scene.world?.name, cams: Array.from(C.scene.objects).filter(o => o.type === "CAMERA").map(o => o.name) };
    "##)?;
    assert_eq!(out["result"]["world"], "ShapeWorld");
    let bsg_scene = crate::graph::model(&draft.doc)?;
    let _ = bsg_scene.build()?;
    let blend = crate::export::blend(&draft.doc)?;
    let tmp = tempfile::Builder::new().suffix(".blend").tempfile()?;
    std::fs::write(tmp.path(), &blend)?;
    let mut store = ba_core::SceneStore::new(ba_scene_graph::Scene::default().build()?);
    let loaded = ba_core::blend_bridge::load_blend_to_store(tmp.path(), &mut store)?;
    assert!(loaded.sidecar.blend().objects().count() >= 1);
    let raw_dof = &draft.doc.studio["cameras"];
    let any_dof = raw_dof.as_array().into_iter().flatten().any(|c| c["dof"]["use_dof"] == true);
    assert!(any_dof, "expected camera with use_dof=true: {raw_dof}");
    Ok(())
}

#[test]
fn import_blend_glb_obj_stl_and_confines_root() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let outside = tempfile::NamedTempFile::new()?;
    std::fs::write(outside.path(), "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")?;

    let mut src = Draft {
        root: Some(dir.path().to_path_buf()),
        output_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    run_session(&mut src, r##"ba.shape.box(0.2).z0(0).mat("brass").put("Fixture");"##)?;
    let blend_path = dir.path().join("f.blend");
    let glb_path = dir.path().join("f.glb");
    std::fs::write(&blend_path, crate::export::blend(&src.doc)?)?;
    std::fs::write(&glb_path, crate::export::glb(&src.doc)?)?;
    std::fs::write(dir.path().join("f.obj"), "o Tri\nv 0 0 0\nv 0.2 0 0\nv 0 0.2 0\nf 1 2 3\n")?;
    std::fs::write(dir.path().join("f.stl"), "solid s\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 0.1 0 0\nvertex 0 0.1 0\nendloop\nendfacet\nendsolid s\n")?;

    let mut dst = Draft {
        root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let out = vm::run(&mut dst, &json!({
        "root": dir.path(),
        "code": r##"
        const a = ba.shape.import("f.blend", { prefix: "B_" });
        const b = ba.shape.import("f.glb", { prefix: "G_" });
        const c = ba.shape.import("f.obj", { prefix: "O_" });
        const d = ba.shape.import("f.stl", { prefix: "S_" });
        const cmp = ba.shape.compare("B_Fixture", "G_Fixture");
        return { a: a.names, b: b.names, c: c.names, d: d.names, cmp };
    "## }))?;
    assert_eq!(out["result"]["a"][0], "B_Fixture");
    assert_eq!(out["result"]["b"][0], "G_Fixture");
    assert_eq!(out["result"]["c"][0], "O_Tri");
    assert_eq!(out["result"]["d"][0], "S_f");
    assert!(out["result"]["cmp"]["hausdorff_mm"].as_f64().unwrap() < 0.05, "{out}");

    let esc_code = format!("ba.shape.import({});", serde_json::to_string(&outside.path().display().to_string())?);
    let err = vm::run(&mut dst, &json!({ "root": dir.path(), "code": esc_code })).unwrap_err().to_string();
    assert!(err.contains("escapes root"), "expected root confinement error, got: {err}");
    Ok(())
}

#[test]
fn cloth_and_rigid_physics_execute_natively() -> Result<()> {
    let mut draft = Draft::default();
    let res = run_session(&mut draft, r##"
        const { box, plane, cloth, rigid, doc } = ba.shape;
        box(0.2, 0.2, 0.2).z0(0).put("Pedestal");
        plane(0.4, 0.4, { segs: 12 }).z0(0.24).put("Drape");
        const beforeC = doc.bounds(["Drape"]).min[2];
        const cr = cloth("Drape", { preset: "linen", frames: 12 });
        const afterC = doc.bounds(["Drape"]).min[2];
        box(0.1).z0(0.6).put("Drop");
        const beforeR = doc.bounds(["Drop"]).min[2];
        const rr = rigid([{ name: "Drop", mass: 1.0 }], { frames: 20, floorZ: 0.0 });
        const afterR = doc.bounds(["Drop"]).min[2];
        const q = ba.shape.qa();
        return { cr, beforeC, afterC, rr, beforeR, afterR, presets: ba.cloth.presets().length, open: q.open.length, nonWt: q.nonWatertight.length };
    "##);
    match res {
        Ok(val) => {
            assert_eq!(val["result"]["cr"]["ok"], true);
            assert_eq!(val["result"]["rr"]["ok"], true);
            assert!(val["result"]["afterC"].as_f64().unwrap() < val["result"]["beforeC"].as_f64().unwrap(), "cloth did not fall: {val}");
            assert!(val["result"]["afterR"].as_f64().unwrap() < val["result"]["beforeR"].as_f64().unwrap(), "rigid box did not fall: {val}");
            assert_eq!(val["result"]["presets"], 7);
            assert_eq!(val["result"]["open"], 0, "isCloth must not be flagged in open: {val}");
            assert_eq!(val["result"]["nonWt"], 0, "isCloth must not be flagged in nonWatertight: {val}");
        }
        Err(e) => {
            let msg = format!("{e:#}");
            assert!(msg.contains("BA403"), "unexpected physics error (not GPU-unavailable): {msg}");
        }
    }
    Ok(())
}

#[test]
fn open_cloth_is_neither_open_nor_non_watertight() -> Result<()> {
    let sheet = |cloth: bool| -> Result<Value> {
        let mut draft = Draft::default();
        draft.doc.meshes.push(crate::Object {
            name: "Sheet".into(),
            geometry: crate::Geometry {
                positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
                indices: vec![[0, 1, 2], [0, 2, 3]],
            },
            ..Default::default()
        });
        draft.doc.studio = json!({"objects": [{"name": "Sheet", "type": "MESH", "isCloth": cloth}]});
        super::qa::inspect_scene(&draft, &json!({}))
    };
    let cloth = sheet(true)?;
    assert_eq!(cloth["open"], json!([]), "{cloth}");
    assert_eq!(cloth["nonWatertight"], json!([]), "{cloth}");
    assert_eq!(cloth["geometryOk"], true, "{cloth}");
    let plain = sheet(false)?;
    assert_eq!(plain["open"][0]["boundaryEdges"], 4, "{plain}");
    assert_eq!(plain["nonWatertight"], json!([]), "{plain}");
    assert_eq!(plain["geometryOk"], false, "{plain}");
    Ok(())
}

#[test]
fn mat_graph_roundtrips_blend_and_bsg1_with_full_cycles_nodes() -> Result<()> {
    let mut draft = Draft::default();
    let out = run_session(&mut draft, r##"
        const { box, cyl, mat, world, frame } = ba.shape;
        const bronze = mat.graph(n => {
            const ao = n.ambientOcclusion({ distance: 0.04, samples: 8 }).ao;
            const ns = n.noise({ scale: 12, detail: 5, vector: n.texCoord().object }).fac;
            const br = n.brick({ scale: 4, color1: "#224433", color2: "#446655" }).color;
            const col = n.mix(br, "#8c6239", n.mapRange(ao, { fromMin: 0.2, fromMax: 0.85 }));
            const rough = n.clamp(n.math("multiply", ns, 0.8), 0.15, 0.75);
            const bump = n.bump(ns, { strength: 0.1, distance: 0.002, normal: n.bevel(0.004) });
            const sep = n.separateColor(col);
            const rec = n.combineColor(sep.red, sep.green, sep.blue);
            return {
                surface: n.principled({ color: rec, metallic: 0.85, roughness: rough, normal: bump }),
                displacement: n.displacement(ns, { scale: 0.002 }),
            };
        }, { name: "Bronze", displacement: "both" });
        const glass = mat.graph(n => n.mixShader(
            n.glass({ color: "#80e0ff", ior: 1.5 }),
            n.transparent("#c0f4ff"),
            n.lightPath().isShadowRay
        ), { name: "ShadowGlass" });
        const fil = mat.graph(n => n.addShader(n.emission(n.blackbody(2400), 12), n.diffuse({ color: "#222" })), { name: "Filament" });
        const haze = mat.graph(n => ({ volume: n.volumePrincipled({ color: "#d8c8b0", density: 0.05 }) }), { name: "Haze" });
        box(0.2).z0(0).mat(bronze).put("A");
        cyl(0.08, 0.2).z0(0).move(0.3, 0, 0).mat(glass).put("B");
        cyl(0.02, 0.1).z0(0.05).move(0.3, 0, 0).mat(fil).put("C");
        box(0.8).z0(0).mat(haze).put("Fog");
        world.graph(n => n.background(n.sky({ sunElevation: 8, sunRotation: 30 }), 0.35));
        frame("all");
        return { b: bronze.name, g: glass.name, f: fil.name, h: haze.name };
    "##)?;
    assert_eq!(out["result"]["b"], "Bronze");
    let bsg_scene = crate::graph::model(&draft.doc)?;
    let _ = bsg_scene.build()?;
    let blend = crate::export::blend(&draft.doc)?;
    let parsed = ba_blend::Blend::parse(&blend)?;
    let ma = parsed.ids("MA").find(|m| m.id_name() == "Bronze").context("Bronze MA missing")?;
    assert_eq!(ma.int("displacement_method"), 2, "expected displacement_method=BOTH(2)");
    let tmp = tempfile::Builder::new().suffix(".blend").tempfile()?;
    std::fs::write(tmp.path(), &blend)?;
    let mut store = ba_core::SceneStore::new(ba_scene_graph::Scene::default().build()?);
    let _ = ba_core::blend_bridge::load_blend_to_store(tmp.path(), &mut store)?;

    // Unknown node/socket gives fuzzy BA104/BA103
    let bad = run_session(&mut draft, r##"ba.shape.mat.graph(n => n.node("principledd", {}));"##).unwrap_err().to_string();
    assert!(bad.contains("BA104") && bad.contains("principled"), "{bad}");
    let bad_s = run_session(&mut draft, r##"ba.shape.mat.graph(n => n.principled({ baseColorr: "#fff" }));"##).unwrap_err().to_string();
    assert!(bad_s.contains("BA103"), "{bad_s}");
    Ok(())
}

#[test]
fn rig_skin_ik_constraints_and_pose_roundtrip_blend() -> Result<()> {
    let mut draft = Draft::default();
    let out = run_session(&mut draft, r##"
        const { rig, box, cyl, key, frame, studio } = ba.shape;
        const r = rig("Bot", {
            root:  { head: [0, 0, 0], tail: [0, 0, 0.3] },
            spine: { parent: "root", tail: [0, 0, 0.7] },
            arm:   { parent: "spine", head: [0.15, 0, 0.65], tail: [0.45, 0, 0.65], connect: false },
            fore:  { parent: "arm", tail: [0.75, 0, 0.65] },
        });
        const torso = box(0.25, 0.15, 0.7).z0(0).mat("steel").put("Torso");
        torso.skin(r, "auto");
        const armMesh = cyl(0.05, 0.3).rot(0, 90, 0).move(0.3, 0, 0.65).mat("brass").put("ArmMesh");
        armMesh.skin(r, "arm");
        r.ik("fore", { target: [0.6, -0.2, 0.8], chainLen: 2, pole: [0.4, 0.3, 0.65] });
        r.constrain("spine", "limit_rotation", { x: [-30, 30], z: [-45, 45] });
        r.constrain("arm", "damped_track", { target: [0.6, -0.2, 0.8] });
        r.pose({ spine: { rot: [10, 0, 5] } });
        key(r, 1, { arm: { rot: [0, 0, 0] } });
        key(r, 4, { arm: { rot: [30, 0, -20] }, fore: { rot: [40, 0, 0] } });
        studio("product");
        frame("all");
        return { bones: r.bones.length };
    "##)?;
    assert_eq!(out["result"]["bones"], 4);
    let ev2 = run_session(&mut draft, "return ba.shape._evalFrame(2);")?;
    assert_eq!(ev2["result"], true, "pose F-curve should animate on frame 2");
    let blend = crate::export::blend(&draft.doc)?;
    let parsed = ba_blend::Blend::parse(&blend)?;
    let arms: Vec<_> = parsed.armatures().collect();
    assert_eq!(arms.len(), 1, "expected 1 bArmature datablock");
    assert_eq!(arms[0].bones.len(), 4);
    let bot_ob = parsed.objects().find(|o| o.name == "Bot").context("Bot OB missing")?;
    assert_eq!(bot_ob.ty, ba_blend::scene::ObjectType::Armature);
    let bot_val = parsed.get(bot_ob.old).unwrap();
    let pose_ptr = bot_val.ptr("pose");
    assert!(pose_ptr != 0, "expected Bot bPose");
    let pose = ba_blend::pose::pose(bot_val)?.context("pose parse")?;
    assert_eq!(pose.channels.len(), 4);
    let fore_ch = pose.channels.iter().find(|c| c.name == "fore").unwrap();
    assert!(fore_ch.constraints.iter().any(|c| c.kind == ba_blend::pose::IK), "expected IK constraint");
    let spine_ch = pose.channels.iter().find(|c| c.name == "spine").unwrap();
    assert!(spine_ch.constraints.iter().any(|c| c.kind == ba_blend::pose::LIMIT_ROTATION));
    let actions: Vec<_> = parsed.actions().collect();
    assert!(!actions.is_empty(), "expected bAction with pose F-curves");
    // Verify ba-core load_blend_to_store parses cleanly!
    let tmp = tempfile::Builder::new().suffix(".blend").tempfile()?;
    std::fs::write(tmp.path(), &blend)?;
    let mut store = ba_core::SceneStore::new(ba_scene_graph::Scene::default().build()?);
    let _ = ba_core::blend_bridge::load_blend_to_store(tmp.path(), &mut store)?;
    Ok(())
}

#[test]
fn exact_bvh_clearance_and_cloth_qa() -> Result<()> {
    let mut draft = Draft::default();
    let out = run_session(&mut draft, r##"
        const { box, _exactClearance, _exactOverlaps } = ba.shape;
        // Hollow tub: 0.18 x 0.12 x 0.055 with 3 mm walls/floor
        const outer = box(0.18, 0.12, 0.055).z0(0);
        const cavity = box(0.174, 0.114, 0.06).z0(0.003);
        outer.cut(cavity).put("Tub");
        // PCB floating cleanly inside cavity with 5 mm radial gap & 5 mm floor gap
        box(0.164, 0.104, 0.002).z0(0.008).put("PCB");
        const clr = _exactClearance("Tub", "PCB");
        const ov = _exactOverlaps(0);
        // Add a box overlapping PCB
        box(0.02, 0.02, 0.02).z0(0.004).put("Hit");
        const ov2 = _exactOverlaps(0);
        // Flush resting box (touching z=0.010, no penetration) must report contact, NOT intersecting
        box(0.01, 0.01, 0.01).z0(0.010).move(0.04, 0, 0).put("Chip");
        const flush = _exactClearance("PCB", "Chip");
        return { clr, ov, ov2, flush };
    "##)?;
    assert_eq!(out["result"]["clr"]["mode"], "exact");
    let gap_mm = out["result"]["clr"]["gap_mm"].as_f64().unwrap();
    assert!((gap_mm - 5.0).abs() < 0.2, "expected ~5mm clearance inside hollow tub, got: {out}");
    assert_eq!(out["result"]["ov"]["count"], 0, "PCB inside hollow tub must NOT overlap: {out}");
    assert!(out["result"]["ov2"]["count"].as_u64().unwrap() >= 1, "Hit should overlap PCB: {out}");
    assert_eq!(out["result"]["flush"]["status"], "contact", "flush resting Chip should be contact, not intersecting: {out}");
    Ok(())
}
