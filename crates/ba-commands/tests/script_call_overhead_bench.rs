//! Fixed cost of one ba call from a script, split up: deprecated-name canonicalisation, JSON
//! schema validation, dispatch (validation included, plus the handler), the program's value
//! conversions (params to JSON, result back) and the rest, which is the hop between the
//! script thread and the actor. Prints µs per call; run with
//! `cargo test --release -p ba-commands --features script --test script_call_overhead_bench -- --ignored --nocapture`.
//! GPU-free.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::{SpecRegistry, validate_params};
use crate::support::NativeEngine;
use psychoscript::HostValue;
use serde_json::{Value, json};
use std::time::Instant;

const N: usize = 20_000;

fn per_call_us(f: &mut dyn FnMut()) -> f64 {
    let started = Instant::now();
    for _ in 0..N {
        f();
    }
    started.elapsed().as_secs_f64() * 1e6 / N as f64
}

#[test]
#[ignore = "benchmark; run explicitly with --ignored --nocapture"]
fn script_call_overhead() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-script-call-overhead");
    let mut cfg = BaConfig::default();
    let ok = |eng: &mut NativeEngine, cmd: &str, params: &Value, state: &mut SessionState, cfg: &mut BaConfig| {
        handlers
            .dispatch(cmd, params, eng, state, cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
    };
    ok(&mut eng, "session.reset", &json!({}), &mut state, &mut cfg);
    // A scene to read: one mesh object and the material it uses.
    ok(
        &mut eng,
        "script.run",
        &json!({"code": "const me = D.meshes.new('AMe');\nme.from_pydata([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],\n                [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], [],\n               [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2],\n                [2, 6, 7, 3], [3, 7, 4, 0]]);\nconst ob = D.objects.new('A', me);\nC.scene.collection.objects.link(ob);\nme.materials.append(D.materials.new('M0'));"}),
        &mut state,
        &mut cfg,
    );
    let commands = [
        ("session.ping", json!({})),
        ("scene.object_inspect", json!({"name": "A"})),
        ("scene.inspect", json!({"type_filter": ["MESH"]})),
        ("scene.validate", json!({})),
    ];
    println!(
        "{:<18} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "command", "canon", "validate", "dispatch", "convert", "script", "hop"
    );
    for (cmd, params) in &commands {
        let schema = &specs.get(cmd).expect("spec").params_schema;
        let canon = per_call_us(&mut || {
            let mut p = params.clone();
            let _ = ba_spec::deprecated::canonicalize(cmd, &mut p);
        });
        let validate = per_call_us(&mut || {
            let _ = validate_params(params, schema);
        });
        let result = ok(&mut eng, cmd, params, &mut state, &mut cfg);
        let dispatch = per_call_us(&mut || {
            ok(&mut eng, cmd, params, &mut state, &mut cfg);
        });
        let host_params = HostValue::from_json(params);
        let convert = per_call_us(&mut || {
            let _ = host_params.to_json();
            let _ = HostValue::from_json(&result);
        });
        let (ns, name) = cmd.split_once('.').expect("category.command");
        let mut run = |code: String, state: &mut SessionState, cfg: &mut BaConfig| {
            let out = handlers
                .dispatch(
                    "script.run",
                    &json!({"code": code, "params": {"p": params, "n": N}}),
                    &mut eng,
                    state,
                    cfg,
                    &specs,
                )
                .expect("script");
            out["summary"]["elapsed_ms"].as_f64().unwrap_or(f64::NAN) * 1000.0 / N as f64
        };
        let empty = run(
            "for (let i = 0; i < params.n; i++) {}".into(),
            &mut state,
            &mut cfg,
        );
        let script = run(
            format!("for (let i = 0; i < params.n; i++) await ba.{ns}.{name}(params.p);"),
            &mut state,
            &mut cfg,
        ) - empty;
        println!(
            "{cmd:<18} {canon:>9.2} {validate:>9.2} {dispatch:>9.2} {convert:>9.2} {script:>9.2} {:>9.2}",
            script - dispatch - canon - convert
        );
    }
}
