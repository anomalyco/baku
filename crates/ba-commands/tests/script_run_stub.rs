//! Without the "script" cargo feature, script.run is registered and documented but reports
//! that the VM is not built in, so a default build behaves as before. GPU-free.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, ErrorCode};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::json;

#[test]
fn script_run_without_the_feature_says_how_to_get_it() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let mut state = SessionState::new("teartest-script-stub");
    let error = HandlerRegistry::new()
        .dispatch(
            "script.run",
            &json!({"code": "return 1"}),
            &mut eng,
            &mut state,
            &mut BaConfig::default(),
            &SpecRegistry::load_all(),
        )
        .expect_err("not built in");
    assert_eq!(error.code, ErrorCode::InvalidState);
    assert!(error.fix_hint.unwrap().contains("default features"));
    assert!(
        !state.dirty,
        "a refused script.run leaves the session clean"
    );
}
