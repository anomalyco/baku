//! Fixtures for this module's unit tests.

use super::{DirectHost, GpuHooks, NativeContext, NativeEngine, ResetSpec};
use ba_protocol::CommandError;
use serde_json::Value;

/// The factory document: a cube, a light and a camera.
pub(crate) fn factory() -> NativeEngine {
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
pub(crate) fn gpu() -> bool {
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
pub(crate) struct Session {
    pub engine: NativeEngine,
    pub host: DirectHost,
    pub hooks: GpuHooks,
}

impl Session {
    pub(crate) fn new(engine: NativeEngine) -> Self {
        Self {
            engine,
            host: DirectHost::default(),
            hooks: GpuHooks::default(),
        }
    }
    pub(crate) fn rooted(engine: NativeEngine, root: &std::path::Path) -> Self {
        Self {
            engine,
            host: DirectHost::rooted(root),
            hooks: GpuHooks::default(),
        }
    }
    pub(crate) fn run(&mut self, name: &str, params: Value) -> Result<Value, CommandError> {
        let mut ctx = NativeContext {
            engine: &mut self.engine,
            host: &mut self.host,
            hooks: &mut self.hooks,
        };
        super::dispatch(&mut ctx, name, &params)
    }
}