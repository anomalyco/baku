//! Keep this in its own test process: other Blender tests can retain large scenes.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use serde_json::json;

fn rss_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let rss = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .unwrap();
    rss.split_whitespace().next().unwrap().parse().unwrap()
}

#[test]
fn larger_script_limits_do_not_reserve_the_budget() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut engine = crate::support::NativeEngine::init_default(false).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut cfg = BaConfig::default();
    let mut state = SessionState::new("script-limit-rss");
    let code = "const a = [{x: 'rig'}]; return a[0].x;";
    let mut run = |params| {
        for _ in 0..5 {
            let out = handlers
                .dispatch("script.run", &params, &mut engine, &mut state, &mut cfg, &specs)
                .unwrap();
            assert_eq!(out["result"], "rig");
        }
        rss_kib()
    };
    let old =
        run(json!({"code":code, "max_heap_mb":1024, "max_objects":2000000, "max_strings":4000000}));
    let new = run(json!({"code":code}));
    eprintln!("small script RSS: {old} -> {new} KiB");
    // Allow ordinary page/allocator noise, not an eager heap or slot table.
    assert!(new <= old + 4096, "{old} -> {new} KiB");
}
