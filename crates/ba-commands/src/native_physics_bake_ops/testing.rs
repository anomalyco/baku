//! Fixtures for this module's unit tests.

use super::{DirectHost, GpuHooks, NativeContext, NativeEngine, ResetSpec};
use ba_protocol::CommandError;
use serde_json::Value;

/// The factory document: a cube, a light and a camera.
pub fn factory() -> NativeEngine {
    NativeEngine::from_bytes(
        &ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()
        .unwrap(),
    )
    .unwrap()
}

/// Whether this machine has a GPU adapter. A GPU test returns early without one.
pub fn gpu() -> bool {
    static GPU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *GPU.get_or_init(|| {
        let found = ba_fluid_gpu::gpu_context::GpuContext::acquire().is_ok();
        if !found {
            eprintln!("no wgpu adapter; skipping the GPU part of this test");
        }
        found
    })
}

/// An engine with its host and hook registry, for running a command through `dispatch`.
pub struct Session {
    pub engine: NativeEngine,
    pub host: DirectHost,
    pub hooks: GpuHooks,
}

impl Session {
    pub fn new(engine: NativeEngine) -> Self {
        Self {
            engine,
            host: DirectHost::default(),
            hooks: GpuHooks::default(),
        }
    }
    pub fn rooted(engine: NativeEngine, root: &std::path::Path) -> Self {
        Self {
            engine,
            host: DirectHost::rooted(root),
            hooks: GpuHooks::default(),
        }
    }
    pub fn run(&mut self, name: &str, params: Value) -> Result<Value, CommandError> {
        let mut ctx = NativeContext {
            engine: &mut self.engine,
            host: &mut self.host,
            hooks: &mut self.hooks,
        };
        super::dispatch(&mut ctx, name, &params)
    }
}

/// A document authored in Blender: `rigid` (a floor, three active bodies and an animated
/// kinematic pusher), `cloth` (a pinned sheet over a collision sphere) or `soft` (a soft blob
/// over a collision floor).
pub fn fixture(name: &str) -> NativeEngine {
    let bytes: &[u8] = match name {
        "rigid" => include_bytes!("fixtures/rigid.blend"),
        "cloth" => include_bytes!("fixtures/cloth.blend"),
        "soft" => include_bytes!("fixtures/soft.blend"),
        other => panic!("unknown fixture {other}"),
    };
    NativeEngine::from_bytes(bytes).unwrap()
}

/// Check `params` and `result` of `command` against the schemas `ba-spec` publishes for it.
pub fn assert_contract(command: &str, params: &Value, result: &Value) {
    static SPECS: std::sync::OnceLock<ba_spec::SpecRegistry> = std::sync::OnceLock::new();
    let specs = SPECS.get_or_init(ba_spec::SpecRegistry::load_all);
    let spec = specs
        .describable(command)
        .unwrap_or_else(|| panic!("{command} has no spec"));
    let problems = ba_spec::validate_params(params, &spec.params_schema);
    assert!(problems.is_empty(), "{command} params: {problems:?}");
    let problems = ba_spec::validate_params(
        &serde_json::json!({"result":result}),
        &serde_json::json!({"type":"object","properties":{"result":spec.result_schema},"required":["result"]}),
    );
    assert!(
        problems.is_empty(),
        "{command} result: {problems:?}\n{result:#}"
    );
}

/// The fixture `name` saved as `<dir>/<name>.blend` and opened from there, so files a command
/// writes next to the document have a place.
pub fn saved_fixture(name: &str, dir: &std::path::Path) -> NativeEngine {
    let mut engine = fixture(name);
    engine.save(dir.join(format!("{name}.blend"))).unwrap();
    engine
}
#[cfg(test)]
mod tests {
    use super::super::scene;
    use super::*;

    #[test]
    fn fixtures_open_with_their_simulations() {
        let rigid = fixture("rigid");
        let names: Vec<String> = scene::scene_objects(&rigid)
            .unwrap()
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        assert_eq!(names, ["Floor", "BoxA", "BoxB", "Ball", "Pusher"]);
        let scene_value = rigid.value(rigid.active_scene().unwrap()).unwrap();
        let world = scene_value.follow("rigidbody_world").unwrap();
        assert_eq!(world.follow("group").unwrap().id_name(), "RigidBodyWorld");
        let ball = rigid.value(scene::object(&rigid, "Ball").unwrap()).unwrap();
        let body = ball.follow("rigidbody_object").unwrap();
        assert_eq!((body.int("type"), body.int("shape")), (0, 1));
        assert_eq!(body.float("restitution"), 0.5);
        assert_eq!(scene::frame_range(&rigid), (1, 24));
        for (name, object, kind) in [("cloth", "Sheet", "CLOTH"), ("soft", "Blob", "SOFT_BODY")] {
            let engine = fixture(name);
            let handle = scene::object(&engine, object).unwrap();
            let stack = scene::modifiers(&engine, handle).unwrap();
            assert_eq!(stack.len(), 1);
            assert_eq!(stack[0].kind, kind);
            assert!(stack[0].show_viewport && stack[0].show_render);
            assert!(
                !scene::evaluated_mesh(&engine, object)
                    .unwrap()
                    .positions
                    .is_empty()
            );
        }
    }
}
