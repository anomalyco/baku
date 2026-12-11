//! bpy.ops reports: an operator that reports an error fails the call, as bpy raises RuntimeError
//! with the report, whatever status the operator returned; one without an error report succeeds.
//!
//! Blender is initialized once for this binary. No GPU, no render. Run with --test-threads=1.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, ErrorCode};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::json;

const CUBE_WITH_SUBSURF: &str = "await ba.session.reset({});\nconst me = D.meshes.new('M');\nme.from_pydata([[0,0,0],[1,0,0],[1,1,0],[0,1,0]], [], [[0,1,2,3]]);\nconst ob = D.objects.new('Plane', me);\nC.scene.collection.objects.link(ob);\nconst md = ob.modifiers.new('Sub', 'SUBSURF');\n";

#[test]
fn an_operator_error_report_fails_the_call() {
    shared_engine(main_test);
}

fn main_test(eng: &BlenderEngine) {
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-operator-reports");
    let mut cfg = BaConfig::default();
    let mut run = |code: String| {
        handlers.dispatch(
            "script.run",
            &json!({"code": code, "full_result": true}),
            eng,
            &mut state,
            &mut cfg,
            &specs,
        )
    };

    // Subdivision at 0 levels is disabled: Blender reports "Modifier is disabled, skipping apply".
    let error = run(format!(
        "{CUBE_WITH_SUBSURF}md.levels = 0;\nmd.render_levels = 0;\nreturn bpy.ops.object.modifier_apply({{modifier: 'Sub'}}, {{object: ob}});"
    ))
    .expect_err("the operator reported an error");
    assert_eq!(error.code, ErrorCode::BlenderError, "{error:?}");
    assert!(error.message.contains("Modifier is disabled"), "{error:?}");

    // The same apply on an enabled modifier finishes and removes it.
    let applied = run(format!(
        "{CUBE_WITH_SUBSURF}md.levels = 1;\nconst status = bpy.ops.object.modifier_apply({{modifier: 'Sub'}}, {{object: ob}});\nreturn {{status, modifiers: ob.modifiers.length, verts: ob.data.vertices.length}};"
    ))
    .expect("the apply succeeds");
    assert_eq!(
        applied["result"]["status"],
        json!(["FINISHED"]),
        "{applied}"
    );
    assert_eq!(applied["result"]["modifiers"], json!(0), "{applied}");
    assert!(
        applied["result"]["verts"].as_u64().unwrap() > 4,
        "{applied}"
    );
}
