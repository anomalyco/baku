//! Seeded property-based tests for the next-gen `ba.shape` interface (P-SH-1..P-SH-5).
use serde_json::{Value, json};
use tempfile::TempDir;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed ^ 0x9e37_79b9_7f4a_7c15) }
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
    fn usize(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi - lo + 1)
    }
}

fn eval_code(dir: &TempDir, code: &str) -> Value {
    ba_native_script::execute(dir.path(), "script.run", &json!({ "code": code }))
        .unwrap_or_else(|e| panic!("script failed:\n{code}\nerr: {e:#}"))
}

#[test]
fn pbt_shape_closed_solids_1024() {
    let mut rng = Rng::new(101);
    let mut batch = String::from("const { box, rbox, cyl, cone, sphere, capsule, dome, wedge, torus, pipe, cushion, strut } = ba.shape; const bad = [];\n");
    for i in 0..1024 {
        let kind = i % 10;
        let expr = match kind {
            0 => format!("box({:.4},{:.4},{:.4})", rng.f(0.02, 2.0), rng.f(0.02, 2.0), rng.f(0.02, 2.0)),
            1 => {
                let (w, d, h) = (rng.f(0.1, 2.0), rng.f(0.1, 2.0), rng.f(0.1, 2.0));
                let r = w.min(d).min(h) * rng.f(0.05, 0.35);
                format!("rbox({w:.4},{d:.4},{h:.4},{r:.4},{{segs:6}})")
            }
            2 => {
                let (w, d, h) = (rng.f(0.1, 2.0), rng.f(0.1, 2.0), rng.f(0.1, 2.0));
                let xy = w.min(d) * rng.f(0.05, 0.35);
                let tb = h * rng.f(0.02, 0.25);
                format!("rbox({w:.4},{d:.4},{h:.4},{{xy:{xy:.4},top:{tb:.4},bottom:{tb:.4}}},{{segs:5}})")
            }
            3 => format!("cyl({:.4},{:.4},{{segs:{}}})", rng.f(0.02, 1.0), rng.f(0.02, 2.0), rng.usize(8, 24)),
            4 => format!("cone({:.4},{:.4},{:.4},{{segs:{}}})", rng.f(0.01, 1.0), rng.f(0.01, 1.0), rng.f(0.02, 2.0), rng.usize(8, 24)),
            5 => {
                let r = rng.f(0.02, 0.5);
                format!("capsule({r:.4},{:.4},{{segs:12,rings:8}})", r * rng.f(2.1, 5.0))
            }
            6 => format!("dome({:.4},{:.4},{{segs:12,rings:6}})", rng.f(0.05, 1.0), rng.f(0.05, 1.0)),
            7 => format!("wedge({:.4},{:.4},{:.4})", rng.f(0.05, 2.0), rng.f(0.05, 2.0), rng.f(0.05, 2.0)),
            8 => {
                let r = rng.f(0.01, 0.2);
                format!("torus({:.4},{r:.4},{{segs:16,rings:8}})", r * rng.f(1.5, 4.0))
            }
            _ => format!("cushion({:.4},{:.4},{:.4},{{puff:{:.3},segs:8}})", rng.f(0.1, 1.5), rng.f(0.1, 1.5), rng.f(0.04, 0.5), rng.f(0.0, 0.8)),
        };
        batch.push_str(&format!("{{ const st = ({expr}).stats(); if (!st.watertight || !(st.volume > 0)) bad.push([{i}, st]); }}\n"));
    }
    batch.push_str("return { bad: bad.length, first: bad[0] ?? null };");
    let dir = TempDir::new().unwrap();
    let res = eval_code(&dir, &batch);
    assert_eq!(res["result"]["bad"], 0, "failed solid: {}", res["result"]["first"]);
}

#[test]
fn pbt_shape_placement_and_qa_1024() {
    let mut rng = Rng::new(202);
    let mut batch = String::from("const { box, cyl } = ba.shape; let ok = 0; const bad = [];\n");
    for i in 0..1024 {
        let (w, d, h1, h2) = (rng.f(0.1, 1.0), rng.f(0.1, 1.0), rng.f(0.05, 0.5), rng.f(0.05, 0.5));
        let z0 = rng.f(-1.0, 2.0);
        let gap = rng.f(-0.005, 0.02);
        batch.push_str(&format!(
            "{{ const a = box({w:.4},{d:.4},{h1:.4}).z0({z0:.4}); const b = cyl({:.4},{h2:.4},{{segs:8}}).on(a,{{gap:{gap:.5}}}); const err = Math.abs(b.bbox.min[2] - (a.bbox.max[2] + {gap:.5})); if (err < 1e-3) ok++; else bad.push([{i}, err]); }}\n",
            w.min(d) * 0.3
        ));
    }
    batch.push_str("return { ok, bad: bad.length };");
    let dir = TempDir::new().unwrap();
    let res = eval_code(&dir, &batch);
    assert_eq!(res["result"]["ok"], 1024);
    assert_eq!(res["result"]["bad"], 0);
}

#[test]
fn pbt_shape_mirror_flip_cleave_recess_256() {
    let mut rng = Rng::new(303);
    let mut batch = String::from("const { box } = ba.shape; let ok = 0; const bad = [];\n");
    for i in 0..256 {
        let (w, d, h) = (rng.f(0.2, 1.5), rng.f(0.2, 1.5), rng.f(0.2, 1.5));
        let cut_z = rng.f(-h * 0.35, h * 0.35);
        let rw = w * rng.f(0.2, 0.6);
        let rh = h * rng.f(0.2, 0.6);
        let rd = d * rng.f(0.1, 0.4);
        batch.push_str(&format!(
            "{{ const s = box({w:.4},{d:.4},{h:.4}); const c = s.cleave('z',{cut_z:.4}); const r = s.recess('front',{{w:{rw:.4},h:{rh:.4},depth:{rd:.4}}}); const m = box(0.05).move(0.2,0,0).mirror('x'); if (c.stats().watertight && r.stats().watertight && r.stats().volume < s.stats().volume && Math.abs(m.stats().volume - 2*0.000125) < 1e-5) ok++; else bad.push({i}); }}\n"
        ));
    }
    batch.push_str("return { ok, bad: bad.length };");
    let dir = TempDir::new().unwrap();
    let res = eval_code(&dir, &batch);
    assert_eq!(res["result"]["ok"], 256, "bad: {}", res["result"]);
}
#[test]
fn pbt_shape_revolve_cw_ccw_256() {
    let mut rng = Rng::new(404);
    let mut batch = String::from("const { revolve } = ba.shape; let ok = 0; const bad = [];\n");
    for i in 0..256 {
        let r0 = rng.f(0.04, 0.25);
        let r1 = r0 + rng.f(0.01, 0.08);
        let h = rng.f(0.03, 0.4);
        batch.push_str(&format!(
            "{{ const cw = revolve([[{r0:.4},0],[{r0:.4},{h:.4}],[{r1:.4},{h:.4}],[{r1:.4},0],[{r0:.4},0]],{{segs:24}}).stats(); const ccw = revolve([[{r0:.4},0],[{r1:.4},0],[{r1:.4},{h:.4}],[{r0:.4},{h:.4}],[{r0:.4},0]],{{segs:24}}).stats(); if (cw.watertight && ccw.watertight && cw.volume > 0 && ccw.volume > 0 && (cw.volume - ccw.volume).abs() < 1e-4) ok++; else bad.push([{i}, cw.watertight, ccw.watertight]); }}\n"
        ).replace("(cw.volume - ccw.volume).abs()", "Math.abs(cw.volume - ccw.volume)"));
    }
    batch.push_str("return { ok, bad: bad.length };");
    let dir = TempDir::new().unwrap();
    let res = eval_code(&dir, &batch);
    assert_eq!(res["result"]["ok"], 256, "bad: {}", res["result"]);
}

#[test]
fn pbt_shape_shader_graph_and_rig_roundtrip_32() {
    for seed in 0u64..32 {
        let dir = tempfile::tempdir().unwrap();
        let temp = 1800 + (seed * 250) % 7000;
        let chains = 2 + (seed % 4);
        let rot = ((seed * 37) % 90) as i64 - 45;
        let mut bones = String::from("b0: { head: [0,0,0], tail: [0,0,0.25] }");
        for i in 1..chains {
            let z = 0.25 * (i as f64 + 1.0);
            bones.push_str(&format!(", b{i}: {{ parent: \"b{}\", tail: [0,0,{z:.3}] }}", i - 1));
        }
        let code = format!(r##"
            const {{ box, mat, rig, key, frame, studio }} = ba.shape;
            const g = mat.graph(n => {{
                const ns = n.noise({{ scale: {sc}, vector: n.texCoord().object }}).fac;
                const col = n.mix(n.blackbody({temp}), "#336655", n.clamp(ns, 0, 1));
                return n.mixShader(n.principled({{ color: col, metallic: 0.5, roughness: 0.35 }}), n.transparent("#fff"), n.lightPath().isShadowRay);
            }}, {{ name: "G_{seed}" }});
            const m = box(0.2, 0.2, {h:.3}).z0(0).mat(g).put("Body");
            const r = rig("R_{seed}", {{ {bones} }});
            m.skin(r, "auto");
            r.ik("b{last}", {{ target: [0.15, -0.1, {ty:.3}], chainLen: 2 }});
            r.pose({{ b1: {{ rot: [{rot}, 0, 0] }} }});
            key(r, 1, {{ b1: {{ rot: [0, 0, 0] }} }});
            key(r, 4, {{ b1: {{ rot: [{rot}, 0, 0] }} }});
            studio("product");
            frame("all");
        "##, sc = 4 + seed % 20, h = 0.25 * chains as f64, last = chains - 1, ty = 0.25 * chains as f64 - 0.1);
        ba_native_script::execute(dir.path(), "script.run", &serde_json::json!({ "code": code })).expect("script.run");
        let blend_path = dir.path().join("out.blend");
        ba_native_script::execute(dir.path(), "session.save", &serde_json::json!({ "path": blend_path })).expect("session.save");
        let bytes = std::fs::read(&blend_path).unwrap();
        let parsed = ba_blend::Blend::parse(&bytes).expect("Blend::parse");
        let arms: Vec<_> = parsed.armatures().collect();
        assert_eq!(arms.len(), 1);
        assert_eq!(arms[0].bones.len(), chains as usize);
        let mut store = ba_core::SceneStore::new(ba_scene_graph::Scene::default().build().unwrap());
        ba_core::blend_bridge::load_blend_to_store(&blend_path, &mut store).expect("load_blend_to_store");
    }
}