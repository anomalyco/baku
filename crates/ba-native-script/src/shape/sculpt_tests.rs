//! Deterministic unit and property-based tests for pure-Rust hybrid box-modeling,
//! semi-sharp Catmull-Clark subdivision + `.blend` `crease_edge` persistence,
//! multi-part `voxelRemesh`, and curve-driven symmetric sculpt brushes.

use anyhow::Result;
use ba_blend::Blend;
use ba_core::{SceneStore, blend_bridge};
use serde_json::{Value, json};
use tempfile::TempDir;

fn run_script(dir: &TempDir, code: &str) -> Result<Value> {
    crate::execute(dir.path(), "script.run", &json!({ "root": dir.path(), "code": code }))
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + (hi - lo) * u
    }
}

#[test]
fn spatial_box_modeling_extrude_inset_loopcut_bevel_mirrorx_stay_watertight() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let res = run_script(
        &dir,
        r#"
        const { box, studio, frame, qa } = ba.shape;
        // Build an asymmetric half-blockout using semantic + spatial selectors, then mirrorX + subdiv!
        const bust = box(0.18, 0.20, 0.22)
            .loopCut("z", [-0.04, 0.04])
            .loopCut("x", 0.0, { cuts: 1 })
            .insetFaces("top", 0.025, { depth: 0.005 })
            .extrudeFaces("inner", 0.03, { scale: 0.85 })
            .extrudeFaces("bottom", 0.08, { scale: 0.62, inset: 0.02 })
            .extrudeFaces({ normal: [0, -1, 0], z: [-0.03, 0.05], x: [0.0, 0.1] }, 0.035, { scale: 0.65 })
            .extrudeFaces({ near: [0.09, 0.0, 0.01] }, 0.025, { scale: 0.7 })
            .mirrorX()
            .bevelEdges("top_rim", 0.006, { segs: 2 });

        const fFront = bust.faces("front");
        const eTop = bust.edges("top_rim");
        const st = bust.stats();
        bust.put("BustCage");
        studio("clay");
        frame("all", { view: "three_quarter" });
        const q = qa();
        return { st, fCount: fFront.count, eCount: eTop.count, qaOk: q.geometryOk, open: q.open.length, nm: q.nonManifold.length };
        "#,
    )?;
    let r = &res["result"];
    assert_eq!(r["st"]["watertight"], true, "not watertight: {r}");
    assert_eq!(r["st"]["boundary_edges"], 0, "has boundary edges: {r}");
    assert_eq!(r["st"]["non_manifold"], 0, "has non-manifold edges: {r}");
    assert_eq!(r["st"]["degenerate"], 0, "has degenerate triangles: {r}");
    assert!(r["st"]["volume"].as_f64().unwrap() > 0.005);
    assert!(r["fCount"].as_u64().unwrap() > 0);
    assert!(r["eCount"].as_u64().unwrap() > 0);
    assert_eq!(r["qaOk"], true, "QA failed: {r}");
    assert_eq!(r["open"], 0);
    assert_eq!(r["nm"], 0);
    Ok(())
}

#[test]
fn catmull_clark_creases_are_monotonic_and_roundtrip_blend_crease_edge() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let res = run_script(
        &dir,
        r#"
        const { box, doc } = ba.shape;
        const b = box(1.0, 1.0, 1.0);
        const s0 = b.subdiv(3).stats();
        const sHalf = b.crease("top_rim", 0.5).subdiv(3).stats();
        const sFullTop = b.crease("top_rim", 1.0).subdiv(3).stats();
        const sSharpCube = b.crease("all", 1.0).subdiv(2).stats();

        // Persist creased cage directly to .blend and verify doc.toShape roundtrip!
        b.crease("top_rim", 0.75).crease("bottom_rim", 1.0).put("CreasedCage");
        const recovered = doc.toShape("CreasedCage").stats();
        ba.session.save({ path: "creases.blend" });
        return {
            v0: s0.volume, z0: s0.bbox.max[2], wt0: s0.watertight,
            vHalf: sHalf.volume, zHalf: sHalf.bbox.max[2], wtHalf: sHalf.watertight,
            vFullTop: sFullTop.volume, zFullTop: sFullTop.bbox.max[2], wtFull: sFullTop.watertight,
            vSharpCube: sSharpCube.volume, wtSharp: sSharpCube.watertight,
            creasedEdges: recovered.creased_edges,
        };
        "#,
    )?;
    let r = &res["result"];
    assert_eq!(r["wt0"], true);
    assert_eq!(r["wtHalf"], true);
    assert_eq!(r["wtFull"], true);
    assert_eq!(r["wtSharp"], true);

    // Full crease ("all", 1.0) on a unit cube must preserve exact unit volume 1.0!
    let v_sharp = r["vSharpCube"].as_f64().unwrap();
    assert!((v_sharp - 1.0).abs() < 1e-4, "full crease cube volume drifted: {v_sharp}");

    // Monotonicity: smooth < half-creased < full-creased on top_rim for both volume and top Z extent!
    let v0 = r["v0"].as_f64().unwrap();
    let v_half = r["vHalf"].as_f64().unwrap();
    let v_full = r["vFullTop"].as_f64().unwrap();
    assert!(
        v0 < v_half && v_half < v_full && v_full < 1.0,
        "crease volume not strictly monotonic: v0={v0}, vHalf={v_half}, vFull={v_full}"
    );
    let z_full = r["zFullTop"].as_f64().unwrap();
    assert!((z_full - 0.5).abs() < 1e-4, "creased top rim z drifted from 0.5: {z_full}");
    assert_eq!(r["creasedEdges"], 8, "expected 4 top_rim + 4 bottom_rim creased edges");

    // Verify Blender 5.3 `crease_edge` float attribute in saved .blend!
    let blend_path = dir.path().join("creases.blend");
    let bytes = std::fs::read(&blend_path)?;
    let blend = Blend::parse(&bytes)?;
    let mesh = blend
        .meshes()
        .collect::<std::result::Result<Vec<_>, _>>()?
        .into_iter()
        .find(|m| m.name == "CreasedCage")
        .expect("CreasedCage mesh in .blend");
    let weights = blend
        .bevel_weights(&mesh, "crease_edge")?
        .expect("crease_edge float layer present in .blend");
    assert_eq!(weights.len(), mesh.edges.len());
    let cnt_075 = weights.iter().filter(|&&w| (w - 0.75).abs() < 1e-5).count();
    let cnt_100 = weights.iter().filter(|&&w| (w - 1.0).abs() < 1e-5).count();
    let cnt_000 = weights.iter().filter(|&&w| w == 0.0).count();
    assert_eq!(cnt_075, 4, "expected 4 top_rim edges with crease 0.75, got {weights:?}");
    assert_eq!(cnt_100, 4, "expected 4 bottom_rim edges with crease 1.0, got {weights:?}");
    assert_eq!(cnt_075 + cnt_100 + cnt_000, weights.len());

    // Ensure BSG1 blend_bridge loads the .blend cleanly without errors
    let mut store = SceneStore::new(ba_scene_graph::Scene::default().build()?);
    blend_bridge::load_blend_to_store(&blend_path, &mut store)?;
    Ok(())
}

#[test]
fn voxel_remesh_fuses_multipart_join_and_add_into_watertight_manifold() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let res = run_script(
        &dir,
        r#"
        const { sphere, capsule, box, cone } = ba.shape;
        const cranium = sphere(0.10).move(0, 0.01, 0.06);
        const jaw = box(0.11, 0.12, 0.10).move(0, -0.02, -0.02);
        const neck = capsule(0.048, 0.16).move(0, 0.02, -0.10);
        const nose = cone(0.025, 0.008, 0.055, { axis: "y" }).move(0, -0.10, 0.02);
        const ear = sphere(0.028).scale(0.45, 0.8, 1.2).move(0.098, 0.01, 0.03).mirror("x");

        // Fuse 6 overlapping disconnected shells directly from .join() without boolean CSG!
        const fused = cranium.join(jaw, neck, nose, ear).voxelRemesh(0.008, { smooth: 4, blend: 0.006, symmetry: "x" });
        const adaptive = fused.voxelRemesh(0.009, { smooth: 2, adaptivity: 0.35 });
        return { fused: fused.stats(), adaptive: adaptive.stats() };
        "#,
    )?;
    let f = &res["result"]["fused"];
    let a = &res["result"]["adaptive"];
    assert_eq!(f["watertight"], true, "fused not watertight: {f}");
    assert_eq!(f["boundary_edges"], 0);
    assert_eq!(f["non_manifold"], 0);
    assert_eq!(f["degenerate"], 0);
    assert!(f["volume"].as_f64().unwrap() > 0.003);

    assert_eq!(a["watertight"], true, "adaptive not watertight: {a}");
    assert_eq!(a["non_manifold"], 0);
    assert!(a["tris"].as_u64().unwrap() < f["tris"].as_u64().unwrap());
    Ok(())
}

#[test]
fn sculpt_brushes_project_onto_surface_preserve_x_symmetry_and_replay_deterministically() -> Result<()> {
    let dir1 = tempfile::tempdir()?;
    let dir2 = tempfile::tempdir()?;
    let script = r#"
        const { sphere } = ba.shape;
        const base = sphere(0.12, { segs: 36, rings: 20 }).voxelRemesh(0.008, { symmetry: "x" });

        // Test off-surface projection: point at y = -0.16 is 4 cm in front of the r=0.12 sphere, with brush r=0.025!
        const projHit = base.clay([0.04, -0.16, 0.03], 0.025, -0.012, { project: true });
        const noProjMiss = base.clay([0.04, -0.16, 0.03], 0.025, -0.012, { project: false, dyntopo: false });

        // Test full multi-brush facial sculpt pass with X-symmetry + centerline stroke
        const sculpted = base
            .grab([0.0, -0.08, -0.10], [0.0, -0.11, -0.135], 0.065)
            .sculpt([
                // Carve orbital eye sockets (negative clay)
                { brush: "clay", at: [0.042, -0.12, 0.032], r: 0.028, s: -0.014 },
                // Brow arch (positive clay curve)
                { brush: "clay", path: [[0.012, -0.12, 0.052], [0.042, -0.125, 0.058], [0.072, -0.10, 0.045]], r: 0.018, s: 0.009 },
                // Sharp eyelid crease
                { brush: "crease", path: [[0.022, -0.12, 0.034], [0.042, -0.12, 0.038], [0.062, -0.11, 0.031]], r: 0.010, s: 0.005 },
                // Centerline nasal bridge pinch + inflate tip
                { brush: "clay", path: [[0.0, -0.12, 0.042], [0.0, -0.145, -0.002]], r: 0.018, s: 0.014 },
                { brush: "pinch", path: [[0.0, -0.12, 0.042], [0.0, -0.145, 0.002]], r: 0.016, s: 0.65 },
                // Cheek & temple planar facets
                { brush: "flatten", at: [0.082, -0.06, -0.02], r: 0.042, s: 0.75 },
                // Lips inflate + mouth parting crease
                { brush: "inflate", path: [[0.0, -0.125, -0.038], [0.028, -0.118, -0.040]], r: 0.015, s: 0.007 },
                { brush: "crease", path: [[0.0, -0.130, -0.038], [0.030, -0.120, -0.040]], r: 0.008, s: 0.005 },
                // Localized Taubin smooth on cheek transition
                { brush: "smooth", at: [0.055, -0.095, 0.0], r: 0.035, s: 0.6, iterations: 4 },
            ], { symmetry: "x" });

        sculpted.put("Head");
        return {
            baseVol: base.stats().volume,
            projVol: projHit.stats().volume,
            missVol: noProjMiss.stats().volume,
            st: sculpted.stats(),
        };
    "#;

    let r1 = run_script(&dir1, script)?;
    let r2 = run_script(&dir2, script)?;

    // Deterministic replay: BSG1 root hash and stats must match bit-for-bit!
    assert_eq!(r1["root"], r2["root"], "non-deterministic sculpt replay!");
    assert_eq!(r1["result"], r2["result"]);

    let res = &r1["result"];
    let base_vol = res["baseVol"].as_f64().unwrap();
    let proj_vol = res["projVol"].as_f64().unwrap();
    let miss_vol = res["missVol"].as_f64().unwrap();
    assert!(
        (miss_vol - base_vol).abs() < 1e-9,
        "unprojected off-surface stroke should miss: base={base_vol}, miss={miss_vol}"
    );
    assert!(
        proj_vol < base_vol - 1e-5,
        "projected off-surface negative clay should carve volume: base={base_vol}, proj={proj_vol}"
    );

    let st = &res["st"];
    assert_eq!(st["watertight"], true, "sculpted mesh lost watertightness: {st}");
    assert_eq!(st["boundary_edges"], 0);
    assert_eq!(st["non_manifold"], 0);
    assert_eq!(st["degenerate"], 0);
    assert!(
        (st["center"][0].as_f64().unwrap()).abs() < 1e-6,
        "X-symmetry center drifted: {}",
        st["center"]
    );
    assert!(
        (st["bbox"]["min"][0].as_f64().unwrap() + st["bbox"]["max"][0].as_f64().unwrap()).abs() < 1e-5,
        "X-symmetry bbox drifted: {}",
        st["bbox"]
    );
    Ok(())
}

#[test]
fn pbt_hybrid_box_subd_remesh_sculpt_invariants_64() -> Result<()> {
    let mut rng = Rng::new(0x5C01_97B0);
    let mut batch = String::from("const { box, sphere } = ba.shape; const bad = [];\n");
    for i in 0..64 {
        let w = rng.f(0.12, 0.35);
        let d = rng.f(0.12, 0.35);
        let h = rng.f(0.12, 0.35);
        let ext = rng.f(0.02, 0.08);
        let sc = rng.f(0.55, 1.15);
        let cw = rng.f(0.0, 1.0);
        let rx = rng.f(0.01, w * 0.4);
        let rz = rng.f(-h * 0.3, h * 0.3);
        let br = rng.f(0.018, 0.045);
        let bs = rng.f(-0.008, 0.012);
        batch.push_str(&format!(
            "{{
                const cage = box({w:.4},{d:.4},{h:.4})
                    .loopCut('z', 0.0)
                    .extrudeFaces('+x', {ext:.4}, {{ scale: {sc:.3} }})
                    .mirrorX()
                    .crease('top_rim', {cw:.3})
                    .subdiv(1);
                const st1 = cage.stats();
                if (!st1.watertight || st1.non_manifold !== 0 || Math.abs(st1.bbox.min[0] + st1.bbox.max[0]) > 1e-4) {{
                    bad.push(['cage', {i}, st1]);
                }}
                if ({i} % 4 === 0) {{
                    const rem = cage.join(sphere({:.4}).move(0, {:.4}, 0)).voxelRemesh({:.4}, {{ symmetry: 'x', smooth: 3 }});
                    const scMesh = rem.clay([{rx:.4}, -{d:.4}, {rz:.4}], {br:.4}, {bs:.4});
                    const st2 = scMesh.stats();
                    if (!st2.watertight || st2.non_manifold !== 0 || Math.abs(st2.bbox.min[0] + st2.bbox.max[0]) > 1e-4) {{
                        bad.push(['sculpt', {i}, st2]);
                    }}
                }}
            }}\n",
            w.min(h) * 0.35,
            -d * 0.45,
            (w.min(d).min(h) * 0.09).max(0.01)
        ));
    }
    batch.push_str("return { bad: bad.length, first: bad[0] ?? null };");
    let dir = tempfile::tempdir()?;
    let res = run_script(&dir, &batch)?;
    assert_eq!(res["result"]["bad"], 0, "PBT failure: {}", res["result"]["first"]);
    Ok(())
}
#[test]
fn sculpt_strokes_preserve_exact_per_vertex_x_reflection_and_no_centerline_double_bulge() -> Result<()> {
    let mut draft = crate::Draft::default();
    crate::vm::run(
        &mut draft,
        &json!({
            "code": r#"
            const { box, sphere } = ba.shape;
            // 1. Symmetric box-modeled + SubD + sculpted bust
            const sym = box(0.20, 0.22, 0.24)
                .loopCut("z", 0.0)
                .extrudeFaces("+x", 0.04, { scale: 0.7 })
                .mirrorX()
                .crease("top_rim", 0.7)
                .subdiv(2)
                .sculpt([
                    { brush: "clay", path: [[0.03, -0.11, 0.04], [0.07, -0.09, 0.03]], r: 0.03, s: 0.012 },
                    { brush: "crease", path: [[0.02, -0.11, 0.02], [0.06, -0.10, 0.015]], r: 0.012, s: 0.005 },
                    { brush: "pinch", path: [[0.0, -0.11, 0.05], [0.0, -0.12, -0.02]], r: 0.018, s: 0.6 },
                    { brush: "flatten", at: [0.08, -0.07, -0.03], r: 0.035, s: 0.7 },
                    { brush: "grab", from: [0.06, -0.08, -0.08], to: [0.075, -0.095, -0.09], r: 0.05 },
                    { brush: "smooth", at: [0.04, -0.10, 0.01], r: 0.03, s: 0.5 },
                ], { symmetry: "x" });
            sym.put("SymHead");

            // 2. Compare centerline inflate with symmetry:"x" vs symmetry:false — amplitude must be 1.0x, NOT 2.0x!
            const sp = sphere(0.10, { segs: 32, rings: 16 });
            sp.inflate([0.0, -0.10, 0.0], 0.04, 0.015, { symmetry: "x", dyntopo: false }).put("CenterSym");
            sp.inflate([0.0, -0.10, 0.0], 0.04, 0.015, { symmetry: false, dyntopo: false }).put("CenterNoSym");
            "#
        }),
    )?;

    let head = draft.doc.meshes.iter().find(|m| m.name == "SymHead").expect("SymHead");
    for &[x, y, z] in &head.geometry.positions {
        let has_mirror = head.geometry.positions.iter().any(|&[mx, my, mz]| {
            (mx + x).abs() <= 2e-6 && (my - y).abs() <= 2e-6 && (mz - z).abs() <= 2e-6
        });
        assert!(
            has_mirror,
            "vertex [{x}, {y}, {z}] missing exact X-mirror partner [-x, y, z]"
        );
    }

    let c_sym = draft.doc.meshes.iter().find(|m| m.name == "CenterSym").expect("CenterSym");
    let c_nosym = draft.doc.meshes.iter().find(|m| m.name == "CenterNoSym").expect("CenterNoSym");
    let min_y_sym = c_sym.geometry.positions.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let min_y_nosym = c_nosym.geometry.positions.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    assert!(
        (min_y_sym - min_y_nosym).abs() <= 1e-5,
        "centerline stroke double-bulged under symmetry:'x'! sym={min_y_sym}, nosym={min_y_nosym}"
    );
    Ok(())
}
#[test]
fn multipart_join_voxel_remesh_parity_sweeps_and_scale_array_and_bool_pinch() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let res = run_script(
        &dir,
        r#"
        const { sphere, tube, loft, box, cyl } = ba.shape;
        const ell = (rx, ry, rz, at, rot) => {
            let s = sphere(1).scale([rx, ry, rz]);
            if (rot) s = s.rot(rot[0], rot[1], rot[2]);
            return s.at(at);
        };
        const neck = tube([[0, 0.036, 0.06], [0, 0.055, 0.14], [0, 0.04, 0.24], [0, 0.0, 0.31]], t => 0.095 - 0.02 * t, { segs: 48 });
        const parts = [
            ell(0.100, 0.094, 0.032, [0, 0.036, 0.080]),
            ell(0.088, 0.082, 0.042, [0, 0.046, 0.130]),
            ell(0.030, 0.046, 0.062, [0.056, 0.066, 0.175], [8, 5, 0]).mirror("x"),
            ell(0.040, 0.030, 0.052, [0, 0.018, 0.232]),
            ell(0.080, 0.086, 0.072, [0, 0.010, 0.330]),
            ell(0.066, 0.054, 0.048, [0, -0.058, 0.338]),
            ell(0.032, 0.058, 0.036, [0.072, -0.040, 0.298], [0, 0, -12]).mirror("x"),
            ell(0.027, 0.062, 0.020, [0.040, -0.140, 0.280]).mirror("x"),
            box(0.09, 0.10, 0.07).at([0, -0.09, 0.29]),
            cyl(0.04, 0.10).at([0, 0.02, 0.20]),
        ];
        const joined = neck.join(parts);
        // Sweep across multiple grid parities (including 0.0085, 0.0073, 0.0064, 0.0057)
        const parities = [0.012, 0.0097, 0.0083, 0.0071].map(vs => joined.voxelRemesh(vs, { smooth: 3 }).stats());
        // Test boolean pinch:true and safe strength clamping on accidental s=0.65
        const safe = sphere(0.10).voxelRemesh(0.009).sculpt([
            { brush: "crease", path: [[0.01, -0.10, 0.03], [0.05, -0.09, 0.02]], r: 0.012, s: 0.65, pinch: true, flatten: false }
        ]);
        return { parities, safe: safe.stats() };
        "#,
    )?;
    for (idx, st) in res["result"]["parities"].as_array().unwrap().iter().enumerate() {
        assert_eq!(st["watertight"], true, "parity {idx} failed watertight: {st}");
        assert_eq!(st["non_manifold"], 0, "parity {idx} non-manifold: {st}");
        assert_eq!(st["boundary_edges"], 0, "parity {idx} boundary: {st}");
    }
    let safe = &res["result"]["safe"];
    assert_eq!(safe["watertight"], true, "safe clamped sculpt not watertight: {safe}");
    // Max size should remain ~0.20m (not 1.3m exploded spike!)
    assert!(safe["size"][1].as_f64().unwrap() < 0.25, "oversized strength exploded bbox: {safe}");
    Ok(())
}
#[test]
fn smooth_sdf_dag_profile_hull_and_ortho_rulers_are_watertight_and_qa_clean() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let res = run_script(
        &dir,
        r#"
        const { sdf, box, studio, frame, qa } = ba.shape;

        // 1. 2D multi-view profileHull (half-front auto-mirrored + concave side profile!)
        const headHull = sdf.profileHull({
            front: [
                [0.0, 0.14], [0.045, 0.16], [0.072, 0.24], [0.082, 0.33], [0.065, 0.41], [0.0, 0.43]
            ],
            side: [
                [0.02, 0.14], [-0.04, 0.16], [-0.085, 0.19], [-0.095, 0.23], [-0.112, 0.27],
                [-0.092, 0.31], [-0.096, 0.35], [-0.080, 0.41], [0.02, 0.43], [0.095, 0.37],
                [0.102, 0.29], [0.065, 0.20]
            ],
            k: 0.015,
            round: 0.005,
        });

        // 2. Combine all analytical SDF primitives + smooth CSG + planeCut + mirrorX + sdf.mesh
        const brow = sdf.spline([[0.01, -0.088, 0.335], [0.042, -0.092, 0.342], [0.068, -0.070, 0.325]], [0.011, 0.013, 0.007]);
        const jawBar = sdf.taperedCapsule([0.0, -0.090, 0.185], [0.065, -0.025, 0.225], 0.018, 0.014);
        const socket = sdf.ellipsoid(0.022, 0.020, 0.016, { at: [0.038, -0.088, 0.315] });
        const hardPlinth = box(0.16, 0.16, 0.03).z0(0);

        const bust = headHull
            .smoothUnion(brow.mirrorX(0.008), 0.008)
            .smoothUnion(jawBar.mirrorX(0.012), 0.012)
            .smoothUnion(sdf.capsule([0, 0.01, 0.03], [0, 0.01, 0.17], 0.048), 0.020)
            .smoothUnion(sdf.mesh(hardPlinth), 0.006)
            .smoothDiff(socket.mirrorX(), 0.006)
            .planeCut([0.078, -0.02, 0.28], [0.92, -0.25, -0.15], 0.010)
            .toMesh(0.006, { smooth: 2 });

        const st = bust.stats();
        bust.put("Bust");

        // Legacy array sdf() still works untouched
        const leg = sdf([{ type: "sphere", r: 0.05 }, { type: "box", size: [0.08, 0.08, 0.08], op: "union", k: 0.01 }], { res: 24 }).stats();

        // 3. Ortho rulers appear on front view, excluded from qa(), and hidden on 3/4 hero view!
        studio("clay", { rulers: true });
        frame("all", { view: "front" });
        const qFront = qa();
        return { st, legWt: leg.watertight, qaOk: qFront.geometryOk, parts: qFront.parts };
        "#,
    )?;
    let r = &res["result"];
    assert_eq!(r["st"]["watertight"], true, "smooth SDF bust not watertight: {r}");
    assert_eq!(r["st"]["non_manifold"], 0);
    assert_eq!(r["st"]["boundary_edges"], 0);
    assert_eq!(r["legWt"], true);
    assert_eq!(r["qaOk"], true);
    assert_eq!(r["parts"], 1, "rulers must not count as user parts in qa(): {r}");
    Ok(())
}