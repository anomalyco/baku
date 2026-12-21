use crate::{Draft, vm};
use anyhow::Result;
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
