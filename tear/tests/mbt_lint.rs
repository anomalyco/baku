//! M-LINT-2: generated live-scene histories. Shrink the entire program,
//! including saves, policy changes and intervening observations.
#[path = "../src/lint/model.rs"]
mod model;
#[path = "support/scene.rs"]
mod scene;

use blender_sys::shared_engine;
use model::{ACTIONS, Action::*, START, State};
use scene::Scene;
use serde_json::json;
use tear_pbt::prelude::*;

/// M-LINT-2. Every edit is observed both absolutely and relative to the
/// last durable save. Render at least once, including after the last edit.
#[tear_pbt::test(profile = "pr")]
fn live_history() {
    property(
        r#gen::vec(r#gen::constant_from(ACTIONS.to_vec()), 15),
        |cx, program| {
            for op in &program {
                cx.collect(format!("{op:?}"));
            }
            shared_engine(move |engine| {
                let dir = tempfile::tempdir().unwrap();
                let file = dir.path().join("base.json");
                let mut s = Scene::new(engine);
                s.js(START);
                let mut m = State::default();
                for (step, op) in [Add(false), UV(1), Save]
                    .into_iter()
                    .chain(program)
                    .chain([Render])
                    .enumerate()
                {
                    if let Some(js) = m.edit(op) {
                        s.js(&js);
                    }
                    if matches!(op, Save) {
                        s.ok("scene.lint", json!({"save_baseline":file,"top":0}));
                    }
                    if matches!(op, Render) {
                        let path = dir.path().join(format!("{step}.png"));
                        s.ok("render.frame", json!({"path":path}));
                        assert!(image::open(path).is_ok(), "M-LINT-2 render");
                    }
                    if step < 2 {
                        continue;
                    }
                    for query in [op, Static] {
                        let q = m.query(query, &file);
                        let out = s.ok("scene.lint", q.clone());
                        m.verify(&q, &out)
                            .unwrap_or_else(|e| panic!("M-LINT-2 step {step} {op:?}: {e}"));
                    }
                }
            });
        },
    )
    .example(vec![
        Add(true),
        Key(30),
        Allow,
        Card,
        Allow,
        Hidden,
        Bury,
        UV(2),
        Save,
        UV(3),
        Permute,
        Warning,
        TopZero,
        Render,
        Card,
    ])
    .example(vec![
        Move(0),
        UV(-1),
        Error,
        Warning,
        Save,
        UV(1),
        Bury,
        Bury,
        Hidden,
        Hidden,
        Add(false),
        Advisory,
        Static,
        Save,
        Move(25),
    ])
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("M-LINT-2")
    .seed(0xBA_11_07)
    .runs(100)
    .check();
}
