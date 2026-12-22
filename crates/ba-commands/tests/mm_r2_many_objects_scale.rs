//! Scale and timing gate for creating and linking many objects that share one
//! mesh data-block through the script binding.

use ba_commands::{HandlerRegistry, SessionState};
use ba_core::dom::NativeEngine;
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::time::Instant;

struct Harness {
    eng: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl Harness {
    fn new() -> Self {
        Self {
            eng: NativeEngine::init_default(false).expect("NativeEngine::init_default"),
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("mm-r2-many-objects-scale"),
            cfg: BaConfig::default(),
        }
    }

    fn script(&mut self, code: &str) -> Value {
        self.handlers
            .dispatch(
                "script.run",
                &json!({"code": code}),
                &mut self.eng,
                &mut self.state,
                &mut self.cfg,
                &self.specs,
            )
            .unwrap_or_else(|e| panic!("script.run failed: {e:?}"))
    }
}

fn rss_kb() -> u64 {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let number = rest.split_whitespace().next().unwrap_or("0");
            return number.parse().unwrap_or(0);
        }
    }
    0
}

fn repro(loops: usize) -> String {
    format!(
        r#"
        await ba.session.reset({{ width: 64, height: 64, fps: 24 }});
        bpy.ops.mesh.primitive_uv_sphere_add({{ radius: 1 }});
        const o = C.active_object;
        for (let i = 0; i < {loops}; i++) {{
          const q = D.objects.new('x' + i, o.data);
          C.scene.collection.objects.link(q);
        }}
        const me = o.data;
        let shared = 0;
        for (const ob of D.objects) {{
          if (ob.data === me) shared++;
        }}
        return [D.objects.length, D.meshes.length, shared, D.objects.keys().length];
        "#
    )
}

#[test]
fn many_objects_sharing_one_mesh_scale() {
    let mut harness = Harness::new();
    let before_rss = rss_kb();
    let started = Instant::now();
    let result = harness.script(&repro(800));
    let elapsed = started.elapsed();
    let after_rss = rss_kb();

    assert_eq!(result["result"], json!([801, 1, 801, 801]), "{result}");
    let delta_mb = after_rss.saturating_sub(before_rss) as f64 / 1024.0;
    eprintln!(
        "n=800 wall={:.3}s rss_delta={delta_mb:.1}MB",
        elapsed.as_secs_f64()
    );
    let budget_s = if cfg!(debug_assertions) { 3.5 } else { 2.0 };
    assert!(
        elapsed.as_secs_f64() < budget_s,
        "n=800 took {:.3}s (gate < {budget_s:.1}s)",
        elapsed.as_secs_f64()
    );
    assert!(
        delta_mb < 100.0,
        "n=800 RSS delta {delta_mb:.1}MB (gate < 100MB)"
    );

    let snapshot = harness.eng.snapshot();
    let meshes = ba_core::dom::eval::evaluated_meshes(&snapshot).expect("evaluated meshes");
    assert_eq!(meshes.len(), 801, "expected one evaluated mesh per object");
    let geometry: std::collections::HashSet<_> = meshes.iter().map(|mesh| mesh.geometry).collect();
    assert_eq!(geometry.len(), 1, "all instances share the sphere geometry");
    assert!(!meshes[0].positions.is_empty());
}

#[test]
#[ignore]
fn profile_timing() {
    let cases = vec![
        (
            "zero",
            r#"await ba.session.reset({width:64,height:64,fps:24}); bpy.ops.mesh.primitive_uv_sphere_add({radius:1}); return D.objects.length;"#.to_string(),
        ),
        (
            "create400",
            r#"await ba.session.reset({width:64,height:64,fps:24}); bpy.ops.mesh.primitive_uv_sphere_add({radius:1}); const o=C.active_object; for(let i=0;i<400;i++){D.objects.new('y'+i,o.data);} return D.objects.length;"#.to_string(),
        ),
        (
            "create800",
            r#"await ba.session.reset({width:64,height:64,fps:24}); bpy.ops.mesh.primitive_uv_sphere_add({radius:1}); const o=C.active_object; for(let i=0;i<800;i++){D.objects.new('z'+i,o.data);} return D.objects.length;"#.to_string(),
        ),
        ("full400", repro(400)),
        ("full800", repro(800)),
    ];
    for (label, code) in cases {
        let mut h = Harness::new();
        let t = Instant::now();
        let out = h.script(&code);
        eprintln!("{label}: {:.3}s -> {}", t.elapsed().as_secs_f64(), out["result"]);
    }
}

#[test]
fn two_thousand_objects_share_one_mesh() {
    let mut harness = Harness::new();
    let started = Instant::now();
    let result = harness.script(&repro(2000));
    let elapsed = started.elapsed();
    eprintln!("n=2000 wall={:.3}s", elapsed.as_secs_f64());
    assert_eq!(result["result"], json!([2001, 1, 2001, 2001]), "{result}");
    assert!(
        elapsed.as_secs_f64() < 10.0,
        "n=2000 took too long: {:.3}s",
        elapsed.as_secs_f64()
    );
    let snapshot = harness.eng.snapshot();
    let meshes = ba_core::dom::eval::evaluated_meshes(&snapshot).expect("evaluated meshes");
    assert_eq!(meshes.len(), 2001);
    let geometry: std::collections::HashSet<_> = meshes.iter().map(|mesh| mesh.geometry).collect();
    assert_eq!(geometry.len(), 1);
}
