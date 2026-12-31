//! A session for handler tests: every successful call is checked against the spec's result
//! schema.

use super::{NativeRegistry, check_result};
use crate::SessionState;
use ba_core::dom::{NativeEngine, ResetSpec};
use ba_core::engine_abi::{BaConfig, CommandError};
use crate::spec_abi::SpecRegistry;
use serde_json::Value;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

/// The registry of a [`Harness`]. It is a [`NativeRegistry`], except that `run` takes
/// parameters as they are, past admission: for what a handler refuses on its own.
pub(crate) struct HarnessRegistry(NativeRegistry);

impl std::ops::Deref for HarnessRegistry {
    type Target = NativeRegistry;

    fn deref(&self) -> &NativeRegistry {
        &self.0
    }
}

impl std::ops::DerefMut for HarnessRegistry {
    fn deref_mut(&mut self) -> &mut NativeRegistry {
        &mut self.0
    }
}

impl HarnessRegistry {
    /// Runs `cmd` on `params` without admitting them.
    pub(crate) fn run(
        &self,
        cmd: &str,
        params: &Value,
        engine: &mut NativeEngine,
        state: &mut SessionState,
        config: &mut BaConfig,
        specs: &SpecRegistry,
    ) -> Result<Value, CommandError> {
        let unadmitted = crate::Admitted {
            cmd: cmd.to_string(),
            params: params.clone(),
            queued_at: None,
        };
        self.0.run(&unadmitted, engine, state, config, specs)
    }
}

pub(crate) struct Harness {
    pub engine: NativeEngine,
    pub state: SessionState,
    pub config: BaConfig,
    pub specs: SpecRegistry,
    pub reg: HarnessRegistry,
    pub dir: tempfile::TempDir,
}

impl Harness {
    fn with(spec: ResetSpec) -> Self {
        let bytes = spec.encode().expect("reset scene");
        let id = format!(
            "native-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        Self {
            engine: NativeEngine::from_bytes(&bytes).expect("native engine"),
            state: SessionState::new(id),
            config: BaConfig::default(),
            specs: SpecRegistry::load_all(),
            reg: HarnessRegistry(NativeRegistry::new()),
            dir: tempfile::tempdir().expect("temp dir"),
        }
    }

    /// An empty scene.
    pub(crate) fn empty() -> Self {
        Self::with(ResetSpec::default())
    }

    /// Blender's factory scene: Cube, Camera and Light.
    pub(crate) fn factory() -> Self {
        Self::with(ResetSpec {
            factory: true,
            ..Default::default()
        })
    }

    /// Admit and run; a successful result must match the command's result schema.
    pub(crate) fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        let result = self.reg.dispatch(
            cmd,
            &params,
            &mut self.engine,
            &mut self.state,
            &mut self.config,
            &self.specs,
        )?;
        if let Err(message) = check_result(&self.specs, cmd, &result) {
            panic!("{message}\nresult: {result:#}");
        }
        Ok(result)
    }

    pub(crate) fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params)
            .unwrap_or_else(|e| panic!("{cmd} failed: {:?} {}", e.code, e.message))
    }

    pub(crate) fn err(&mut self, cmd: &str, params: Value) -> CommandError {
        match self.call(cmd, params) {
            Ok(value) => panic!("{cmd} succeeded: {value:#}"),
            Err(error) => error,
        }
    }

    /// A path in this harness's private directory.
    pub(crate) fn path(&self, name: &str) -> String {
        self.dir.path().join(name).to_string_lossy().into_owned()
    }
}
