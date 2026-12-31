#![allow(dead_code)]

pub use ba_commands::NativeEngine;
use ba_commands::{HandlerRegistry, SessionState};
use ba_core::engine_abi::{BaConfig, CommandError, GpuMode};
use ba_commands::spec_abi::SpecRegistry;
use serde_json::{Value, json};

pub fn shared_engine<R>(f: impl FnOnce(&mut NativeEngine) -> R) -> R {
    let mut engine = NativeEngine::new().expect("NativeEngine::new");
    f(&mut engine)
}

pub struct Scene<'a> {
    pub engine: &'a mut NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    pub state: SessionState,
    config: BaConfig,
}

impl<'a> Scene<'a> {
    pub fn new(engine: &'a mut NativeEngine) -> Self {
        let mut s = Self {
            engine,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("tear-recent"),
            config: BaConfig {
                gpu: GpuMode::Off,
                cycles_device: "CPU".into(),
                ..Default::default()
            },
        };
        s.ok("session.reset", json!({"width":32,"height":32,"samples":1}));
        s
    }

    #[allow(clippy::result_large_err)]
    pub fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        self.handlers.dispatch(
            cmd,
            &params,
            self.engine,
            &mut self.state,
            &mut self.config,
            &self.specs,
        )
    }

    pub fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params)
            .unwrap_or_else(|e| panic!("{cmd}: {e:?}"))
    }

    pub fn js(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code":code}))["result"].take()
    }
}