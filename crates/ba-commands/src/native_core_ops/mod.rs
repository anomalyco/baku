//! Command handlers on the native scene engine.
//!
//! Each handler takes the spec's parameters and returns the spec's result, as its
//! counterpart in `crate::handlers` does, but reads and edits the scene through
//! `ba_core::dom::NativeEngine` only. Nothing in this module loads the legacy library.
//!
//! [`NativeRegistry`] admits a request against `ba-spec`, runs the handler and keeps a failed
//! scene write from leaving a half-edited document.

pub mod camera;
pub mod checkpoint;
pub mod config;
pub mod geom;
pub mod mesh;
pub mod scene;
pub mod schema;
pub mod session;
pub mod snapshot;
pub mod spatial;
pub(crate) mod support;
#[cfg(test)]
pub(crate) mod testkit;

use crate::{Admitted, SessionState};
pub use ba_core::dom::{NativeEngine, ResetSpec};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::{SpecRegistry, check, coerce_params};
use serde_json::Value;
use std::collections::BTreeMap;
use std::time::Instant;

pub type NativeCommandContext<'a> = crate::CommandContext<'a>;

pub type NativeHandlerFn = crate::HandlerFn;

/// The commands this module answers, grouped by the module that registers them.
/// [`NativeRegistry::names`] lists them sorted.
pub const COMMANDS: &[&str] = &[
    "session.ping",
    "session.info",
    "session.reset",
    "session.open",
    "session.save",
    "session.shutdown",
    "snapshot.save",
    "snapshot.restore",
    "snapshot.diff",
    "config.get",
    "config.set",
    "schema.search",
    "schema.describe",
    "scene.inspect",
    "scene.object_inspect",
    "scene.validate",
    "scene.overlaps",
    "scene.lint",
    "mesh.bmesh_ops",
    "mesh.boolean",
    "mesh.remesh",
    "mesh.decimate",
    "mesh.sculpt_strokes",
    "mesh.from_buffers",
    "mesh.inspect",
    "mesh.compare",
    "mesh.evaluate",
    "spatial.clearance",
    "spatial.lasso",
    "spatial.section",
    "camera.project",
    "camera.fit",
];

pub struct NativeRegistry {
    handlers: BTreeMap<String, NativeHandlerFn>,
    names: Vec<String>,
}

fn unknown_command(cmd: &str) -> CommandError {
    CommandError::new(
        ErrorCode::UnknownCommand,
        format!("Unknown command '{cmd}'"),
    )
}

fn not_registered(cmd: &str) -> CommandError {
    CommandError::new(
        ErrorCode::UnknownCommand,
        format!("Handler not registered for '{cmd}'"),
    )
}

/// `error` with why the rollback failed added to its details; what the handler put there
/// stays.
fn with_rollback_error(mut error: CommandError, rollback: String) -> CommandError {
    let rollback = Value::String(rollback);
    error.details = Some(match error.details.take() {
        Some(Value::Object(mut details)) => {
            details.insert("rollback_error".into(), rollback);
            Value::Object(details)
        }
        Some(details) => serde_json::json!({"details": details, "rollback_error": rollback}),
        None => serde_json::json!({"rollback_error": rollback}),
    });
    error
}

impl NativeRegistry {
    pub fn new() -> Self {
        let mut reg = Self {
            handlers: BTreeMap::new(),
            names: Vec::new(),
        };
        session::register(&mut reg);
        snapshot::register(&mut reg);
        config::register(&mut reg);
        schema::register(&mut reg);
        scene::register(&mut reg);
        mesh::register(&mut reg);
        spatial::register(&mut reg);
        camera::register(&mut reg);
        reg
    }

    pub fn register(&mut self, name: &str, f: NativeHandlerFn) {
        self.handlers.insert(name.to_string(), f);
        self.names = self.handlers.keys().cloned().collect();
    }

    pub fn names(&self) -> Vec<String> {
        self.names.clone()
    }

    pub fn handles(&self, cmd: &str) -> bool {
        self.handlers.contains_key(cmd)
    }

    /// Every command with its handler, sorted by name.
    pub fn handlers(&self) -> impl Iterator<Item = (&str, NativeHandlerFn)> + '_ {
        self.handlers
            .iter()
            .map(|(name, handler)| (name.as_str(), *handler))
    }

    /// Everything that decides whether a request can run without the engine: the command is
    /// known and has a handler, and its params, read as the spec's types, match the spec.
    pub fn admit(
        &self,
        cmd: &str,
        params: &Value,
        specs: &SpecRegistry,
    ) -> Result<Admitted, CommandError> {
        let spec = specs.get(cmd).ok_or_else(|| {
            unknown_command(cmd)
                .with_hint("Run `ba commands` or `ba search <term>` to list available commands.")
        })?;
        if !self.handlers.contains_key(cmd) {
            return Err(not_registered(cmd));
        }
        let mut clean = if params.is_null() {
            serde_json::json!({})
        } else {
            params.clone()
        };
        coerce_params(&mut clean, &spec.params_schema);
        if let Err(invalid) = check(cmd, &clean, &spec.params_schema) {
            return Err(
                CommandError::new(ErrorCode::ValidationError, invalid.message)
                    .with_hint(invalid.hint)
                    .with_details(invalid.details),
            );
        }
        // Job-submission keys are the daemon's; the handler sees only its own params.
        let (_, params) = crate::handlers::jobs::extract_job_options(&clean);
        Ok(Admitted {
            cmd: cmd.to_string(),
            params,
            queued_at: None,
        })
    }

    /// [`admit`](Self::admit), then [`run`](Self::run).
    pub fn dispatch(
        &self,
        cmd: &str,
        params: &Value,
        engine: &mut NativeEngine,
        state: &mut SessionState,
        config: &mut BaConfig,
        specs: &SpecRegistry,
    ) -> Result<Value, CommandError> {
        let admitted = self.admit(cmd, params, specs)?;
        self.run(&admitted, engine, state, config, specs)
    }

    /// Runs an admitted request. A handler that fails leaves the scene, the document, its
    /// path and the dirty flag as it found them, unless it reports the flag it left
    /// (`crate::set_dirty_override`). The commands of `ba_spec::specs::PHASE_COMMANDS` say
    /// in their result where the time went (`crate::phases`).
    pub fn run(
        &self,
        admitted: &Admitted,
        engine: &mut NativeEngine,
        state: &mut SessionState,
        config: &mut BaConfig,
        specs: &SpecRegistry,
    ) -> Result<Value, CommandError> {
        // An elapsed_ms next to the phases is the whole call, path expansion included.
        let started = Instant::now();
        let cmd = admitted.cmd();
        let spec = specs.get(cmd).ok_or_else(|| unknown_command(cmd))?;
        let handler = *self.handlers.get(cmd).ok_or_else(|| not_registered(cmd))?;
        let mut params = admitted.params().clone();
        crate::expand_path_params(cmd, &mut params, &engine.file_path())?;
        let writes = spec.writes_scene(&params);
        let prev_dirty = state.dirty;
        let manages_dirty = matches!(cmd, "session.save" | "session.open" | "session.reset");
        if writes && !manages_dirty {
            state.dirty = true;
        }
        let before = engine.checkpoint();
        let path_before = engine.file_path();
        let pending_before = engine.animated_writes();
        crate::set_dirty_override(None);
        let mut ctx = NativeCommandContext {
            engine,
            state,
            config,
            registry: specs,
            registered_commands: &self.names,
        };
        let timing = ba_spec::specs::PHASE_COMMANDS
            .contains(&cmd)
            .then(crate::phases::Scope::begin);
        let result = handler(&mut ctx, &params);
        let clock = timing.map(crate::phases::Scope::finish);
        if writes {
            ctx.state.producer_generation = ctx.state.producer_generation.wrapping_add(1);
        }
        match result {
            Ok(mut value) => {
                if let Some(dirty) = crate::take_dirty_override() {
                    ctx.state.dirty = dirty;
                }
                if let Some(clock) = clock {
                    let now = Instant::now();
                    let total = now.saturating_duration_since(started);
                    if let Some(elapsed) = value.get_mut("elapsed_ms") {
                        let ms = total.as_secs_f64() * 1000.0;
                        *elapsed = Value::from((ms * 100.0).round() / 100.0);
                    }
                    let queued =
                        started.saturating_duration_since(admitted.queued_at.unwrap_or(started));
                    clock.report(&mut value, queued, total, now);
                }
                ctx.state.command_count += 1;
                if ba_spec::accepts_detail(spec) && !crate::compact::wants_detail(&params) {
                    crate::compact::compact(cmd, &params, &mut value);
                }
                Ok(value)
            }
            Err(error) => {
                let dirty = crate::take_dirty_override();
                // The revision first: it tells every published change, also one that left
                // the bytes as they were (an evaluator attached, an edit made and undone),
                // without comparing the document.
                let changed = |engine: &NativeEngine| {
                    engine.snapshot().revision() != before.snapshot().revision()
                        || engine.file_path() != path_before
                        || !(std::ptr::eq(engine.exact_save(), before.exact_save())
                            || engine.exact_save() == before.exact_save())
                        || engine.animated_writes() != pending_before
                };
                if dirty.is_none()
                    && changed(ctx.engine)
                    && let Err(restore) = ctx.engine.restore(&before)
                {
                    return Err(with_rollback_error(error, restore.to_string()));
                }
                ctx.state.dirty = dirty.unwrap_or(prev_dirty);
                Err(error)
            }
        }
    }
}

impl Default for NativeRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// What a result must satisfy: the command's `result_schema` in `specs`. Each message names
/// the offending path, as the parameter validator's do.
pub fn check_result(specs: &SpecRegistry, cmd: &str, result: &Value) -> Result<(), String> {
    let spec = specs
        .get(cmd)
        .ok_or_else(|| format!("no spec for '{cmd}'"))?;
    let errors = ba_spec::validate_params(result, &spec.result_schema);
    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!("{cmd} result: {}", errors.join("; ")))
    }
}

#[cfg(test)]
mod tests {
    use super::testkit::Harness;
    use super::*;
    use serde_json::json;

    #[test]
    fn every_listed_command_has_a_spec() {
        let specs = SpecRegistry::load_all();
        for cmd in COMMANDS {
            assert!(specs.get(cmd).is_some(), "{cmd} has no spec");
        }
    }

    #[test]
    fn every_listed_command_is_registered_and_nothing_else() {
        let reg = NativeRegistry::new();
        let mut listed: Vec<String> = COMMANDS.iter().map(|c| c.to_string()).collect();
        listed.sort();
        assert_eq!(reg.names(), listed);
        assert!(COMMANDS.iter().all(|cmd| reg.handles(cmd)));
        assert!(!reg.handles("render.frame"));
    }

    #[test]
    fn an_unknown_command_is_refused_before_the_engine() {
        let reg = NativeRegistry::new();
        let specs = SpecRegistry::load_all();
        let err = reg
            .admit("no.such", &Value::Null, &specs)
            .expect_err("unknown command");
        assert_eq!(err.code, ErrorCode::UnknownCommand);
        // A command with a spec that this registry does not answer.
        let err = reg
            .admit("render.frame", &Value::Null, &specs)
            .expect_err("not registered");
        assert_eq!(err.code, ErrorCode::UnknownCommand);
        assert_eq!(err.message, "Handler not registered for 'render.frame'");
    }

    #[test]
    fn an_admitted_request_has_the_specs_types_and_no_job_keys() {
        let reg = NativeRegistry::new();
        let specs = SpecRegistry::load_all();
        let admitted = reg
            .admit(
                "spatial.clearance",
                &json!({"a": "Cube", "b": "Other", "frame": "7"}),
                &specs,
            )
            .unwrap();
        assert_eq!(admitted.cmd(), "spatial.clearance");
        assert_eq!(
            admitted.params(),
            &json!({"a": "Cube", "b": "Other", "frame": 7})
        );
        assert_eq!(
            reg.admit("session.ping", &Value::Null, &specs)
                .unwrap()
                .params(),
            &json!({})
        );
        let refused = reg
            .admit("spatial.clearance", &json!({"a": "Cube"}), &specs)
            .expect_err("no second object");
        assert_eq!(refused.code, ErrorCode::ValidationError);
    }

    /// The phase keys the spec lists on every branch of the command's result.
    fn listed_phases(specs: &SpecRegistry, cmd: &str) -> Vec<&'static str> {
        let schema = &specs.get(cmd).unwrap().result_schema;
        let branches: Vec<&Value> = match schema["oneOf"].as_array() {
            Some(branches) => branches.iter().collect(),
            None => vec![schema],
        };
        ["queue_wait_ms", "eval_ms", "exec_ms"]
            .into_iter()
            .filter(|key| {
                branches
                    .iter()
                    .all(|branch| branch["properties"].get(key).is_some())
            })
            .collect()
    }

    #[test]
    fn a_clearance_says_where_its_time_went() {
        let mut h = Harness::factory();
        geom::author::create_mesh_object(
            &mut h.engine,
            "Other",
            &geom::author::cube(0.5),
            Some([5.0, 0.0, 0.0]),
        )
        .unwrap();
        let listed = listed_phases(&h.specs, "spatial.clearance");
        assert_eq!(listed, ["queue_wait_ms", "eval_ms", "exec_ms"]);
        for params in [
            json!({"a": "Cube", "b": "Other"}),
            json!({"a": "Cube", "b": "Other", "frame": 9}),
            json!({"pairs": [["Cube", "Other"]], "frames": [1, 2]}),
        ] {
            let result = h.ok("spatial.clearance", params);
            for key in &listed {
                let ms = result[key].as_f64();
                assert!(
                    ms.is_some_and(|ms| ms.is_finite() && ms >= 0.0),
                    "{key} in {result}"
                );
            }
            // Direct dispatch never queued.
            assert_eq!(result["queue_wait_ms"], 0.0, "{result}");
        }

        // A request that waited for the session says for how long.
        let reg = NativeRegistry::new();
        let admitted = reg
            .admit(
                "spatial.clearance",
                &json!({"a": "Cube", "b": "Other"}),
                &h.specs,
            )
            .unwrap()
            .queued();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let result = reg
            .run(
                &admitted,
                &mut h.engine,
                &mut h.state,
                &mut h.config,
                &h.specs,
            )
            .unwrap();
        check_result(&h.specs, "spatial.clearance", &result).unwrap();
        assert!(
            result["queue_wait_ms"].as_f64().unwrap() >= 20.0,
            "{result}"
        );
        assert!(result["exec_ms"].as_f64().unwrap() >= 0.0, "{result}");

        // Only the commands the spec names report phases.
        assert!(listed_phases(&h.specs, "session.ping").is_empty());
        let ping = h.ok("session.ping", json!({}));
        assert!(listed.iter().all(|key| ping.get(key).is_none()), "{ping}");
    }

    fn shifted_then_failed(
        ctx: &mut NativeCommandContext<'_>,
        _params: &Value,
    ) -> Result<Value, CommandError> {
        use ba_core::dom::eval::{GpuMesh, GpuMeshOutput, StackHook};
        let cube = geom::author::object_handle(ctx.engine, "Cube")?;
        let hook: StackHook = std::sync::Arc::new(
            |input: &GpuMesh, _frame: i32| -> ba_core::dom::Result<GpuMeshOutput> {
                Ok(GpuMeshOutput {
                    positions: input
                        .positions
                        .iter()
                        .map(|p| [p[0] + 2.0, p[1], p[2]])
                        .collect(),
                    normals: vec![[0.0, 0.0, 1.0]; input.positions.len()],
                    faces: input.faces.clone(),
                    adapter: "test".into(),
                })
            },
        );
        ctx.engine
            .set_gpu_stack(cube, Some(hook))
            .map_err(support::shim)?;
        Err(support::validation("after the edit"))
    }

    #[test]
    fn a_failed_command_puts_back_what_the_bytes_do_not_show() {
        let mut h = Harness::factory();
        h.reg.register("session.ping", shifted_then_failed);
        let bounds = |engine: &NativeEngine| {
            geom::capture::surface(engine, "Cube")
                .unwrap()
                .aabb()
                .unwrap()
        };
        let (before, bytes) = (bounds(&h.engine), h.engine.exact_save().to_vec());
        assert_eq!(before, ([-1.0; 3], [1.0; 3]));
        let error = h.err("session.ping", json!({}));
        assert_eq!(error.message, "after the edit");
        assert_eq!(h.engine.exact_save(), bytes.as_slice());
        // The evaluator the handler attached moved the scene, not the document.
        assert_eq!(bounds(&h.engine), before);
        assert!(!h.state.dirty);
    }

    #[test]
    fn a_failed_read_publishes_nothing() {
        let mut h = Harness::factory();
        let revision = h.engine.snapshot().revision();
        for (cmd, params) in [
            ("scene.object_inspect", json!({"name": "Nope"})),
            ("spatial.clearance", json!({"a": "Cube", "b": "Nope"})),
            (
                "spatial.clearance",
                json!({"a": "Cube", "b": "Nope", "frame": 9}),
            ),
            ("camera.project", json!({"camera": "Nope", "frame": 9})),
        ] {
            h.err(cmd, params);
            assert_eq!(h.engine.snapshot().revision(), revision, "{cmd}");
        }
    }

    #[test]
    fn a_rollback_failure_is_added_to_the_errors_details() {
        let error = || CommandError::new(ErrorCode::InvalidState, "failed");
        assert_eq!(
            with_rollback_error(error(), "lost".into()).details,
            Some(json!({"rollback_error": "lost"}))
        );
        let kept = with_rollback_error(
            error().with_details(json!({"object": "Cube", "available": ["Cube"]})),
            "lost".into(),
        );
        assert_eq!(
            kept.details,
            Some(json!({"object": "Cube", "available": ["Cube"], "rollback_error": "lost"}))
        );
        assert_eq!(
            (kept.code, kept.message.as_str()),
            (ErrorCode::InvalidState, "failed")
        );
        assert_eq!(
            with_rollback_error(error().with_details(json!(["a", "b"])), "lost".into()).details,
            Some(json!({"details": ["a", "b"], "rollback_error": "lost"}))
        );
    }
}
