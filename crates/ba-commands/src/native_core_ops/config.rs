//! config.get and config.set: read and change the session's configuration.
//!
//! The configuration file, its environment overrides and the validation of each key are
//! `crate::handlers::config`'s; this module answers the two commands for a session on the
//! native engine, which owns no render device to retarget.

use super::support::{bool_param, i64_param, invalid_state, validation};
use super::{NativeCommandContext, NativeRegistry};
use crate::handlers::config::{
    KEYS, apply_update, config_path, get_result, live_set, parse_updates, persist_keys_to,
};
use ba_protocol::{BaConfig, CommandError};
use serde_json::{Value, json};
use std::path::Path;

/// The configuration as a client sees it: without the host-only activation bit that travels
/// between an editor and its trusted local replica.
fn public_config(config: &BaConfig) -> Value {
    let value = json!(config);
    #[cfg(feature = "farm")]
    if config.farm {
        let mut value = value;
        if let Some(map) = value.as_object_mut() {
            map.remove("farm");
        }
        return value;
    }
    value
}

fn handle_get(ctx: &mut NativeCommandContext<'_>, _params: &Value) -> Result<Value, CommandError> {
    Ok(get_result(ctx.config))
}

/// The integer `holder[key]` is when it is written as a float without a fraction.
fn admitted_integer(holder: &Value, key: &str) -> Option<Value> {
    holder
        .get(key)
        .filter(|value| value.is_f64())
        .and_then(|_| i64_param(holder, key))
        .map(Value::from)
}

/// What a config.set did: the keys it set, whether they reached the file, and its result.
struct Outcome {
    updates: std::collections::BTreeMap<String, Value>,
    persisted: bool,
    result: Value,
}

/// config.set against the configuration file at `file`.
///
/// The keys change in this session's configuration, and in the file with persist. The
/// daemon's live configuration follows in [`handle_set`].
fn set(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
    file: &Path,
) -> Result<Outcome, CommandError> {
    let mut updates = parse_updates(params)?;
    // An integral float is an integer to admission, so it is one to the key it sets.
    for (key, value) in &mut updates {
        // Blank text names no folder: it selects the default, as a blank BAKU_CACHE_DIR or
        // BAKU_GPU_SLOT_PREFIX does.
        if matches!(key.as_str(), "cache_dir" | "gpu_slot_prefix")
            && value.as_str().is_some_and(|path| path.trim().is_empty())
        {
            *value = Value::Null;
        }
        if let Some(integer) = admitted_integer(params, key) {
            *value = integer;
        } else if let Value::Object(entries) = value {
            let holder = Value::Object(entries.clone());
            for (name, entry) in entries.iter_mut() {
                if let Some(integer) = admitted_integer(&holder, name) {
                    *entry = integer;
                }
            }
        }
    }
    if updates.is_empty() {
        return Err(validation("config.set received no keys").with_hint(format!(
            "Pass each key as a parameter, e.g. {{\"gpu_slots\": 4}}; keys: {}",
            KEYS.join(", ")
        )));
    }
    let persist = bool_param(params, "persist", false);
    let apply_engine = bool_param(params, "apply_engine", true);

    let mut next = ctx.config.clone();
    for (key, value) in &updates {
        apply_update(&mut next, key, value)?;
    }
    let executor = crate::render_executor::enabled();
    let changed = next.cycles_device != ctx.config.cycles_device;
    // A machine-wide backend must be verified on its device before publication, and only a
    // renderer can verify it: this session's own engine opens no device.
    let publish_backend = persist
        && updates.contains_key("cycles_device")
        && !matches!(next.cycles_device.as_str(), "AUTO" | "CPU");
    if publish_backend && !(apply_engine && executor) {
        let hint = if apply_engine && ctx.engine.gpu_enabled() {
            "This session has no running GPU renderer to verify cycles_device on (apply_engine): persist AUTO or CPU, or set the backend without persist."
        } else {
            "Use an initialized GPU renderer with apply_engine:true, or persist AUTO or CPU."
        };
        return Err(invalid_state("Cannot persist an unverified Cycles backend").with_hint(hint));
    }
    // The renderer says whether it has the device before anything is changed, stored or
    // published: a device it rejects leaves the session, the file and the live record alone.
    if apply_engine && executor && (publish_backend || changed) {
        crate::render_executor::configure(&next)?;
    }
    if apply_engine && changed {
        // A renderer this session started runs on the device it resolved at its start: the
        // next render starts one on the device set here.
        ctx.engine.stop_renderer();
        crate::handlers::render::clear_last_cycles_device();
    }
    if *ctx.config != next {
        ctx.state.producer_generation = ctx.state.producer_generation.wrapping_add(1);
    }
    *ctx.config = next;

    let (persisted, path, bytes, persist_error) = if persist {
        let set: Vec<&str> = updates.keys().map(String::as_str).collect();
        match persist_keys_to(file, ctx.config, &set, &[]) {
            Ok(bytes) => (true, Some(file), Some(bytes), None),
            Err(error) => (false, None, None, Some(error)),
        }
    } else {
        (false, None, None, None)
    };
    let result = json!({
        "config": public_config(ctx.config),
        "updated": updates.keys().collect::<Vec<_>>(),
        "persisted": persisted,
        "path": path,
        "bytes": bytes,
        "persist_error": persist_error,
    });
    Ok(Outcome {
        updates,
        persisted,
        result,
    })
}

fn handle_set(ctx: &mut NativeCommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let outcome = set(ctx, params, &config_path())?;
    // The daemon's live configuration: a key set without persist stays this session's over
    // later changes of the file, a persisted one is the file's from now on.
    live_set(&outcome.updates, outcome.persisted, ctx.config);
    Ok(outcome.result)
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register("config.get", handle_get);
    reg.register("config.set", handle_set);
}

#[cfg(test)]
mod tests {
    use super::super::check_result;
    use super::super::testkit::Harness;
    use super::*;
    use ba_protocol::ErrorCode;

    /// config.set with `file` as the configuration file, its parameters and result checked
    /// against the spec as a call's are.
    fn set_in(h: &mut Harness, params: Value, file: &Path) -> Result<Value, CommandError> {
        let schema = &h.specs.get("config.set").expect("spec").params_schema;
        let mut params = params;
        ba_spec::coerce_params(&mut params, schema);
        ba_spec::check("config.set", &params, schema)
            .map_err(|invalid| validation(invalid.message))?;
        let names = h.reg.names();
        let mut ctx = NativeCommandContext {
            engine: &mut h.engine,
            state: &mut h.state,
            config: &mut h.config,
            registry: &h.specs,
            registered_commands: &names,
        };
        let result = set(&mut ctx, &params, file)?.result;
        check_result(&h.specs, "config.set", &result).expect("config.set result");
        Ok(result)
    }

    #[test]
    fn get_reports_the_session_config_and_the_defaults() {
        let mut h = Harness::empty();
        h.config.log_level = "debug".into();
        let got = h.ok("config.get", json!({}));
        assert_eq!(got["config"]["log_level"], "debug");
        assert_eq!(got["effective"], got["config"]);
        assert_eq!(got["defaults"], json!(BaConfig::default()));
        assert_eq!(got["keys"], json!(KEYS));
        assert!(
            got["host_keys"]
                .as_array()
                .is_some_and(|keys| !keys.is_empty())
        );
        assert_eq!(h.state.command_count, 1);
    }

    #[test]
    fn every_settable_key_round_trips() {
        let mut h = Harness::empty();
        let values = [
            ("gpu", json!(false)),
            ("default_engine", json!("CYCLES")),
            ("cycles_device", json!("METAL")),
            ("cache_dir", json!("/tmp/baku-cache")),
            ("default_timeout_ms", json!(1_800_000)),
            ("idle_shutdown_secs", json!(0)),
            ("render_stall_secs", json!(90)),
            ("log_level", json!("trace")),
            ("shader_cache_size", json!(1_048_576)),
            ("gpu_slots", json!(4)),
            ("gpu_min_free_mib", json!(2048)),
            ("gpu_slot_prefix", json!("/tmp/baku-slot")),
            ("gpu_slots_for_cpu_renders", json!(true)),
            ("gpu_priority", json!({"film-*": 10, "scratch": -5})),
            ("script_max_source_bytes", json!(65_536)),
            ("script_module_paths", json!(["/tmp/modules"])),
            ("file_rollback_max_bytes", json!(4096)),
            ("tasks", json!(false)),
        ];
        let listed: Vec<&str> = values.iter().map(|(key, _)| *key).collect();
        assert_eq!(listed, KEYS, "a config key without a round trip");
        for (key, value) in &values {
            let generation = h.state.producer_generation();
            let set = h.ok("config.set", json!({ (*key): value }));
            assert_eq!(set["updated"], json!([key]), "{key}");
            assert_eq!(set["config"][*key], *value, "{key}");
            assert_eq!(set["persisted"], false, "{key}");
            assert_ne!(h.state.producer_generation(), generation, "{key}");
            let got = h.ok("config.get", json!({}));
            assert_eq!(got["config"][*key], *value, "{key}");
        }
        // Nullable paths go back to their default.
        let cleared = h.ok(
            "config.set",
            json!({"cache_dir": null, "gpu_slot_prefix": null}),
        );
        assert_eq!(cleared["config"]["cache_dir"], Value::Null);
        assert_eq!(cleared["config"]["gpu_slot_prefix"], Value::Null);
        assert_eq!(cleared["updated"], json!(["cache_dir", "gpu_slot_prefix"]));
        // Setting a key to the value it has changes nothing a recipe depends on.
        let generation = h.state.producer_generation();
        h.ok("config.set", json!({"tasks": false, "apply_engine": false}));
        assert_eq!(h.state.producer_generation(), generation);
        assert!(!h.state.dirty, "configuration is not scene data");
    }

    #[test]
    fn bad_values_are_refused_and_change_nothing() {
        let mut h = Harness::empty();
        let before = h.config.clone();
        for params in [
            json!({"log_level": "loud"}),
            json!({"gpu_slots": 65}),
            json!({"default_timeout_ms": 0}),
            json!({"cycles_device": "VULKAN"}),
            json!({"gpu": "sometimes"}),
            json!({"gpu_priority": {"film-*": 101}}),
            json!({"script_module_paths": "one"}),
            json!({"max_gpu_sessions": 9}),
            json!({"no_such_key": 1}),
            json!({"persist": true}),
            json!({}),
            // One bad key refuses the whole call.
            json!({"gpu_slots": 2, "tasks": "yes"}),
        ] {
            let error = h.err("config.set", params.clone());
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
            assert_eq!(h.config, before, "{params}");
        }
    }

    #[test]
    fn handler_validation_names_the_key() {
        let mut h = Harness::empty();
        let file = h.dir.path().join("config.json");
        let mut ctx_call = |params: Value| {
            let names = h.reg.names();
            let mut ctx = NativeCommandContext {
                engine: &mut h.engine,
                state: &mut h.state,
                config: &mut h.config,
                registry: &h.specs,
                registered_commands: &names,
            };
            set(&mut ctx, &params, &file).map(|outcome| outcome.result)
        };
        let host = ctx_call(json!({"parked_ttl_secs": 5})).expect_err("host policy");
        assert_eq!(host.code, ErrorCode::ValidationError);
        assert!(host.message.contains("host policy"));
        let range = ctx_call(json!({"gpu_slots": 99})).expect_err("range");
        assert!(range.message.contains("config.gpu_slots"));
        let empty = ctx_call(json!({"persist": true})).expect_err("no keys");
        assert!(empty.message.contains("no keys"));
        assert!(!file.exists());
    }

    #[test]
    fn persist_merges_only_the_set_keys_into_the_file() {
        let mut h = Harness::empty();
        let file = h.dir.path().join("etc").join("config.json");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, r#"{"log_level": "warn", "custom": 7}"#).unwrap();
        h.config.idle_shutdown_secs = 123;

        let set = set_in(&mut h, json!({"gpu_slots": 3, "persist": true}), &file).unwrap();
        assert_eq!(set["persisted"], true);
        assert_eq!(set["persist_error"], Value::Null);
        assert_eq!(set["path"], json!(file));
        let text = std::fs::read_to_string(&file).unwrap();
        assert_eq!(set["bytes"], text.len());
        let written: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            written,
            json!({"log_level": "warn", "custom": 7, "gpu_slots": 3}),
            "only the set key is merged"
        );

        // A file that is not an object is left alone and reported; the session still changes.
        std::fs::write(&file, "[]").unwrap();
        let failed = set_in(&mut h, json!({"gpu_slots": 5, "persist": true}), &file).unwrap();
        assert_eq!(failed["persisted"], false);
        assert!(
            failed["persist_error"]
                .as_str()
                .unwrap()
                .contains("not a JSON object")
        );
        assert_eq!(failed["path"], Value::Null);
        assert_eq!(h.config.gpu_slots, 5);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "[]");
    }

    #[test]
    fn integers_are_read_as_they_are_admitted() {
        let mut h = Harness::empty();
        let set = h.ok(
            "config.set",
            json!({"gpu_slots": 4.0, "default_timeout_ms": 6e4, "gpu_priority": {"film-*": 10.0}}),
        );
        assert_eq!(set["config"]["gpu_slots"], 4);
        assert_eq!(set["config"]["default_timeout_ms"], 60_000);
        assert_eq!(set["config"]["gpu_priority"], json!({"film-*": 10}));
        // A fraction is no integer, and neither is a number past the key's range.
        for params in [json!({"gpu_slots": 4.5}), json!({"gpu_slots": 1e30})] {
            let error = h.err("config.set", params.clone());
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
        }
        assert_eq!(h.config.gpu_slots, 4);
    }
    #[test]
    fn a_changed_cycles_device_is_the_one_the_session_reports() {
        // LAST_CYCLES_DEVICE is process-global; run in a child process so parallel render tests
        // cannot pin a resolved device across this test's apply_engine: false assertion.
        const CHILD: &str = "BAKU_CONFIG_DEVICE_TEST";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .env(CHILD, "1")
                .args([
                    "--exact",
                    "native_core_ops::config::tests::a_changed_cycles_device_is_the_one_the_session_reports",
                ])
                .status()
                .unwrap();
            assert!(status.success(), "{status}");
            return;
        }
        let mut h = Harness::empty();
        h.engine = ba_core::dom::NativeEngine::init_default(true).expect("engine");
        for (device, apply_engine) in [("OPTIX", true), ("METAL", false), ("CPU", true)] {
            h.ok(
                "config.set",
                json!({"cycles_device": device, "apply_engine": apply_engine}),
            );
            assert!(!h.engine.renderer_running());
            let gpu = h.ok("session.ping", json!({}))["gpu"].clone();
            assert_eq!(gpu["cycles_device"], device);
        }
    }
    #[test]
    fn a_blank_path_selects_the_default() {
        let mut h = Harness::empty();
        let file = h.dir.path().join("config.json");
        for key in ["cache_dir", "gpu_slot_prefix"] {
            h.ok("config.set", json!({ (key): "/tmp/baku-somewhere" }));
            // Blank text is no path: it reads as null, the runtime default.
            for blank in ["   ", "\t"] {
                let set = h.ok("config.set", json!({ (key): blank }));
                assert_eq!(set["config"][key], Value::Null, "{key} {blank:?}");
                assert_eq!(set["updated"], json!([key]));
                assert_eq!(h.ok("config.get", json!({}))["config"][key], Value::Null);
                h.ok("config.set", json!({ (key): "/tmp/baku-somewhere" }));
            }
            // Unadmitted, an empty string reads the same, and persists as null.
            let set = set_unadmitted(&mut h, json!({ (key): "", "persist": true }), &file).unwrap();
            assert_eq!(set["config"][key], Value::Null, "{key}");
            let written: Value =
                serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
            assert_eq!(written[key], Value::Null, "{key}");
        }
        assert_eq!(h.config.cache_dir, None);
        assert_eq!(h.config.gpu_slot_prefix, None);
    }

    /// config.set with `file` as the configuration file and no admission, its result checked
    /// against the spec.
    fn set_unadmitted(h: &mut Harness, params: Value, file: &Path) -> Result<Value, CommandError> {
        let names = h.reg.names();
        let mut ctx = NativeCommandContext {
            engine: &mut h.engine,
            state: &mut h.state,
            config: &mut h.config,
            registry: &h.specs,
            registered_commands: &names,
        };
        let result = set(&mut ctx, &params, file)?.result;
        check_result(&h.specs, "config.set", &result).expect("config.set result");
        Ok(result)
    }
    #[test]
    fn a_named_backend_is_stored_but_never_published() {
        let mut h = Harness::empty();
        let file = h.dir.path().join("config.json");
        for apply_engine in [true, false] {
            let stored = set_in(
                &mut h,
                json!({"cycles_device": "OPTIX", "apply_engine": apply_engine}),
                &file,
            )
            .unwrap();
            assert_eq!(stored["config"]["cycles_device"], "OPTIX");
            h.config.cycles_device = "AUTO".into();
            let refused = set_in(
                &mut h,
                json!({"cycles_device": "OPTIX", "persist": true, "apply_engine": apply_engine}),
                &file,
            )
            .expect_err("unverified backend");
            assert_eq!(refused.code, ErrorCode::InvalidState);
            assert_eq!(h.config.cycles_device, "AUTO");
            assert!(!file.exists());
        }
        for device in ["AUTO", "CPU"] {
            let set = set_in(
                &mut h,
                json!({"cycles_device": device, "persist": true}),
                &file,
            );
            assert_eq!(set.unwrap()["persisted"], true, "{device}");
        }
    }
    /// A renderer that verifies a device by name and records what it was asked.
    struct Verifier {
        asked: std::rc::Rc<std::cell::RefCell<Vec<String>>>,
    }

    impl crate::render_executor::RenderExecutor for Verifier {
        fn reserve(&mut self, _config: &BaConfig) -> Result<bool, CommandError> {
            Ok(true)
        }
        fn configure(&mut self, device: &str) -> Result<(), CommandError> {
            self.asked.borrow_mut().push(device.to_string());
            if device == "OPTIX" {
                return Err(invalid_state("no OptiX device on this machine"));
            }
            Ok(())
        }
        fn execute(
            &mut self,
            _task: crate::render_executor::Task,
        ) -> Result<crate::render_executor::Outcome, CommandError> {
            Err(invalid_state("this renderer only verifies devices"))
        }
        fn tick(&mut self) {}
        fn identity(&self) -> Option<Value> {
            None
        }
    }

    /// Takes the renderer off this thread again however the test ends.
    struct Installed;

    impl Drop for Installed {
        fn drop(&mut self) {
            crate::render_executor::install(None);
        }
    }

    #[test]
    fn a_device_is_verified_on_the_renderer_before_anything_changes() {
        let asked = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        crate::render_executor::install(Some(Box::new(Verifier {
            asked: std::rc::Rc::clone(&asked),
        })));
        let _installed = Installed;
        let mut h = Harness::empty();
        let file = h.dir.path().join("config.json");
        let before = h.config.clone();
        let generation = h.state.producer_generation;

        // A device the renderer rejects changes nothing: not the session, not the file.
        for persist in [false, true] {
            let error = set_in(
                &mut h,
                json!({"cycles_device": "OPTIX", "gpu_slots": 7, "persist": persist}),
                &file,
            )
            .expect_err("rejected device");
            assert_eq!(error.message, "no OptiX device on this machine");
            assert_eq!(h.config, before);
            assert_eq!(h.state.producer_generation, generation);
            assert!(!file.exists());
        }
        assert_eq!(*asked.borrow(), ["OPTIX", "OPTIX"]);

        // One it accepts is applied, and with persist published: it was verified once.
        asked.borrow_mut().clear();
        let result = set_in(
            &mut h,
            json!({"cycles_device": "METAL", "persist": true}),
            &file,
        )
        .unwrap();
        assert_eq!(result["persisted"], true);
        assert_eq!(h.config.cycles_device, "METAL");
        assert_eq!(*asked.borrow(), ["METAL"]);
        let written: Value =
            serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(written, json!({"cycles_device": "METAL"}));

        // A stored preference is not the renderer's business, and without apply_engine a
        // backend is not verified, so it is not published either.
        asked.borrow_mut().clear();
        set_in(
            &mut h,
            json!({"cycles_device": "CUDA", "apply_engine": false}),
            &file,
        )
        .unwrap();
        let unverified = set_in(
            &mut h,
            json!({"cycles_device": "CUDA", "apply_engine": false, "persist": true}),
            &file,
        )
        .expect_err("unverified backend");
        assert_eq!(
            unverified.message,
            "Cannot persist an unverified Cycles backend"
        );
        assert!(asked.borrow().is_empty());
    }
}
