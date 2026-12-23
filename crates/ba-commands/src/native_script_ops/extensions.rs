//! Extensions as a program reaches them: `ba.extensions.{list,describe,load,use,asset}` and
//! the `ext:` modules the loader serves from verified pins.
//!
//! An extension is bound by the session (its project directory), never by the program's root.
//! Its code is checked against the project's lockfile every time it is loaded, runs in the
//! program's VM and reaches the document through `D` and `C` like the program does, so the
//! run's policy covers it at the same host functions.

use super::rna::{command_thrown, not_serving};
use super::scope::with_run;
use ba_ext::{ExtError, ExtErrorCode, Registry};
use ba_protocol::{CommandError, ErrorCode};
use psychoscript::{HostFunction, HostValue, TypedArray, TypedKind};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

type Host = Result<HostValue, HostValue>;

/// The root holds a lockfile the session did not bind: the program is told, never bound to it.
fn unbound_lockfile_error(unbound: &Path) -> ExtError {
    ExtError::new(
        ExtErrorCode::ExtNotInstalled,
        format!(
            "found unbound {} in '{}'; extensions never auto-bind from script.run root",
            ba_ext::LOCKFILE_NAME,
            unbound.display()
        ),
    )
    .with_hint(format!(
        "Opt in explicitly with `ba mcp --extensions {}` or `BAKU_EXTENSIONS={}`.",
        unbound.display(),
        unbound.display()
    ))
    .with_details(json!({
        "unbound_lockfile": unbound.join(ba_ext::LOCKFILE_NAME).display().to_string(),
        "opt_in": format!("--extensions {}", unbound.display()),
    }))
}

/// An extension's failure as a command's.
pub(super) fn command_error(error: &ExtError) -> CommandError {
    let code = match error.code {
        ExtErrorCode::QueryRequired
        | ExtErrorCode::ValidationError
        | ExtErrorCode::InvalidManifest
        | ExtErrorCode::CardOversized => ErrorCode::ValidationError,
        ExtErrorCode::ExtNotInstalled | ExtErrorCode::PackMissing => ErrorCode::NotFound,
        _ => ErrorCode::InvalidState,
    };
    let mut out = CommandError::new(code, format!("{}: {}", error.code, error.message))
        .with_details(error.details_with_code());
    if let Some(hint) = &error.fix_hint {
        out = out.with_hint(hint.clone());
    }
    out
}

/// The failure as the Error the program catches; uncaught, it is the run's with its code.
fn thrown(op: &str, error: &ExtError) -> HostValue {
    let error = command_error(error);
    with_run(|run| {
        run.stats.last_error = Some((format!("{op}: {}", error.message), error.clone()));
    });
    command_thrown(op, &error)
}

fn text(args: &[HostValue], index: usize) -> String {
    match args.get(index) {
        Some(HostValue::String(s)) => s.to_string_lossy().into_owned(),
        _ => String::new(),
    }
}

fn json_arg(args: &[HostValue], index: usize) -> Option<Value> {
    args.get(index)
        .and_then(|value| super::rna::to_json(value).ok())
}

/// One host function of `__ext`: it ends a run that was cancelled or is out of budget.
fn function(
    name: &'static str,
    body: impl Fn(&[HostValue]) -> Host + Send + Sync + 'static,
) -> HostValue {
    HostValue::Function(HostFunction::new(move |args, _| {
        match with_run(|run| run.cancelled()) {
            Some(true) => return Err(HostValue::Interrupt),
            Some(false) => {}
            None => return Err(not_serving(name)),
        }
        body(&args)
    }))
}

/// The `__ext` global: what `ba.extensions` and an `ext:` module's facade call.
pub(super) fn object(registry: Registry, unbound_lockfile: Option<PathBuf>) -> HostValue {
    let named = ba_ext::registry::Names::new(registry.clone());
    let selector = function("ba.extensions.use", move |args| {
        let selector = named
            .lookup(&text(args, 0))
            .map_err(|error| thrown("ba.extensions.use", &error))?;
        Ok(HostValue::from(selector))
    });

    let listing = registry.clone();
    let list = function("ba.extensions.list", move |args| {
        if matches!(args.first(), None | Some(HostValue::Undefined)) {
            return listing
                .list()
                .map(|value| HostValue::from_json(&value))
                .map_err(|error| thrown("ba.extensions.list", &error));
        }
        let options = json_arg(args, 0).unwrap_or_else(|| json!({}));
        let query = options
            .get("query")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let limit = options
            .get("k")
            .or_else(|| options.get("limit"))
            .and_then(Value::as_u64)
            .map_or(ba_ext::MAX_SEARCH_LIMIT, |n| {
                usize::try_from(n).unwrap_or(usize::MAX)
            });
        let reply = listing.search(query, limit);
        if reply.as_ref().is_ok_and(|reply| reply.items.is_empty())
            && let Some(dir) = &unbound_lockfile
        {
            return Err(thrown("ba.extensions.list", &unbound_lockfile_error(dir)));
        }
        match reply {
            Ok(found) => Ok(HostValue::from_json(
                &serde_json::to_value(&found).unwrap_or_else(|_| json!({})),
            )),
            Err(error) => Err(thrown("ba.extensions.list", &error)),
        }
    });

    let described = registry.clone();
    let describe = function("ba.extensions.describe", move |args| {
        let full = json_arg(args, 1)
            .and_then(|options| options.get("full").and_then(Value::as_bool))
            .unwrap_or(true);
        described
            .describe(&text(args, 0), None, full)
            .map(|value| HostValue::from_json(&value))
            .map_err(|error| thrown("ba.extensions.describe", &error))
    });

    let validated = registry.clone();
    let validate = function("ba.extensions.use", move |args| {
        let selector = text(args, 0);
        let input = json_arg(args, 1).unwrap_or(Value::Null);
        let resolved = validated
            .resolve(&selector)
            .map_err(|error| thrown("ba.extensions.use", &error))?;
        resolved
            .validate_input(&input)
            .map_err(|error| thrown("ba.extensions.use", &error))?;
        // The assets this operation was resolved with are the ones the run reads.
        with_run(|run| {
            run.asset_pins
                .insert(selector, resolved.package.manifest.assets);
        });
        Ok(HostValue::from_json(&input))
    });

    let planned = registry.clone();
    let check_plan = function("ba.extensions.use", move |args| {
        let plan = json_arg(args, 1).unwrap_or(Value::Null);
        let resolved = planned
            .resolve(&text(args, 0))
            .map_err(|error| thrown("ba.extensions.use", &error))?;
        resolved
            .check_plan_in(planned.project.as_deref(), &plan)
            .map_err(|error| thrown("ba.extensions.use", &error))?;
        Ok(HostValue::Undefined)
    });

    let assets = registry;
    let asset = function("ba.extensions.asset", move |args| {
        let failed = |error: &ExtError| thrown("ba.extensions.asset", error);
        let selector = text(args, 0);
        let name = text(args, 1);
        let dir = assets.project.as_deref().ok_or_else(|| {
            failed(&ExtError::new(
                ExtErrorCode::PackMissing,
                "no project asset store bound",
            ))
        })?;
        let pinned = with_run(|run| run.asset_pins.get(&selector)?.get(&name).cloned()).flatten();
        let spec = match pinned {
            Some(spec) => spec,
            None => {
                let operation = assets.resolve(&selector).map_err(|error| failed(&error))?;
                let spec = operation
                    .asset_spec(&name)
                    .map_err(|error| failed(&error))?
                    .clone();
                with_run(|run| {
                    run.asset_pins
                        .insert(selector, operation.package.manifest.assets);
                });
                spec
            }
        };
        let path =
            ba_ext::assets::verify_asset_blob(dir, &name, &spec).map_err(|error| failed(&error))?;
        // The verified file is readable by this run's fs, as that one file.
        with_run(|run| run.jail.grant_asset(path.clone(), spec));
        Ok(HostValue::from(path.display().to_string()))
    });

    HostValue::object([
        ("selector", selector),
        ("list", list),
        ("describe", describe),
        ("validate", validate),
        ("check_plan", check_plan),
        ("asset", asset),
    ])
}

/// Generic native `ba-ext` v2 bindings exposed to Psychoscript as `ba.ext`:
/// - `ba.ext.list()` -> metadata array of loaded native v2 extensions
/// - `ba.ext.discover(dirs?)` -> discovers & loads native v2 extensions
/// - `ba.ext.load(path)` -> loads a native v2 extension manifest or library
/// - `ba.ext.call(op, Uint8Array) -> Uint8Array` (raw binary payload, zero JSON!)
/// - `ba.ext.getState(entity, slotId) -> Uint8Array | null` (raw binary state slot, zero JSON!)
/// - `ba.ext.setState(entity, slotId, Uint8Array)` (validates & writes raw binary state slot!)
pub(super) fn native_ext_object(project: Option<PathBuf>) -> HostValue {
    let extract_bytes = |arg: Option<&HostValue>, op_name: &str| -> Result<Vec<u8>, HostValue> {
        match arg {
            None | Some(HostValue::Undefined | HostValue::Null) => Ok(Vec::new()),
            Some(HostValue::Bytes(b)) => Ok(b.clone()),
            Some(HostValue::TypedArray(arr)) => Ok(arr.with_bytes(|b| b.to_vec())),
            Some(HostValue::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let Some(HostValue::Number(n)) = item.as_ref() else {
                        return Err(command_thrown(
                            op_name,
                            &CommandError::new(
                                ErrorCode::ValidationError,
                                "expected Uint8Array or array of bytes (0..=255)",
                            ),
                        ));
                    };
                    if !n.is_finite() || *n < 0.0 || *n > 255.0 {
                        return Err(command_thrown(
                            op_name,
                            &CommandError::new(
                                ErrorCode::ValidationError,
                                "byte value out of range 0..=255",
                            ),
                        ));
                    }
                    out.push(*n as u8);
                }
                Ok(out)
            }
            other => Err(command_thrown(
                op_name,
                &CommandError::new(
                    ErrorCode::ValidationError,
                    format!("expected Uint8Array for binary payload, got {:?}", other),
                ),
            )),
        }
    };

    let proj_list = project.clone();
    let list = function("ba.ext.list", move |_args| {
        let reg = ba_ffi::ext::native_ext_registry();
        if reg.list().is_empty() {
            let _ = crate::handlers::ext_v2::ensure_discovered(&[], proj_list.as_deref());
        }
        let items: Vec<Value> = reg
            .list()
            .iter()
            .map(|i| {
                json!({
                    "id": i.ext_id,
                    "version": i.version,
                    "name": i.name,
                    "summary": i.summary,
                    "ops": i.ops.iter().map(|o| &o.name).collect::<Vec<_>>(),
                    "state_slots": i.state_slots.iter().map(|s| &s.slot_id).collect::<Vec<_>>(),
                    "evaluators": i.evaluators.iter().map(|e| &e.eval_id).collect::<Vec<_>>(),
                    "panels": i.panels.iter().map(|p| &p.panel_id).collect::<Vec<_>>(),
                    "overlays": i.overlays.iter().map(|o| &o.overlay_id).collect::<Vec<_>>(),
                })
            })
            .collect();
        Ok(HostValue::from_json(&Value::Array(items)))
    });

    let proj_disc = project.clone();
    let discover = function("ba.ext.discover", move |args| {
        let mut extra = Vec::new();
        if let Some(HostValue::String(s)) = args.first() {
            let raw = s.to_string_lossy();
            if !raw.is_empty() {
                extra.push(PathBuf::from(raw.into_owned()));
            }
        }
        let exts = crate::handlers::ext_v2::ensure_discovered(&extra, proj_disc.as_deref())
            .map_err(|e| command_thrown("ba.ext.discover", &e))?;
        Ok(HostValue::from(exts.len() as f64))
    });

    let load = function("ba.ext.load", move |args| {
        let path = text(args, 0);
        if path.is_empty() {
            return Err(command_thrown(
                "ba.ext.load",
                &CommandError::new(ErrorCode::ValidationError, "ba.ext.load requires a path"),
            ));
        }
        let reg = ba_ffi::ext::native_ext_registry();
        let host_api = ba_ffi::ba_host_api().cast();
        let info = unsafe { reg.load_path(Path::new(&path), host_api) }.map_err(|e| {
            command_thrown(
                "ba.ext.load",
                &CommandError::new(ErrorCode::InvalidState, e.to_string()),
            )
        })?;
        Ok(HostValue::from(info.ext_id))
    });

    let proj_call = project;
    let call = function("ba.ext.call", move |args| {
        let op = text(args, 0);
        if op.is_empty() {
            return Err(command_thrown(
                "ba.ext.call",
                &CommandError::new(ErrorCode::ValidationError, "ba.ext.call requires op name"),
            ));
        }
        let req = extract_bytes(args.get(1), "ba.ext.call")?;
        let reg = ba_ffi::ext::native_ext_registry();
        if reg.list().is_empty() {
            let _ = crate::handlers::ext_v2::ensure_discovered(&[], proj_call.as_deref());
        }
        let resp = reg.call_op(&op, 0, &req).map_err(|e| {
            command_thrown(
                "ba.ext.call",
                &CommandError::new(ErrorCode::InvalidState, e.to_string()),
            )
        })?;
        Ok(HostValue::TypedArray(
            TypedArray::new(TypedKind::U8, resp).expect("u8 bytes"),
        ))
    });

    let get_state = function("ba.ext.getState", move |args| {
        let entity = text(args, 0);
        let slot_id = text(args, 1);
        if slot_id.is_empty() {
            return Err(command_thrown(
                "ba.ext.getState",
                &CommandError::new(ErrorCode::ValidationError, "slotId must not be empty"),
            ));
        }
        let found = with_run(|run| {
            crate::handlers::ext_v2::read_engine_state_slot(run.engine, &entity, &slot_id)
        })
        .ok_or_else(|| not_serving("ba.ext.getState"))?
        .map_err(|e| command_thrown("ba.ext.getState", &e))?;
        match found {
            Some(bytes) => Ok(HostValue::TypedArray(
                TypedArray::new(TypedKind::U8, bytes).expect("u8 bytes"),
            )),
            None => Ok(HostValue::Null),
        }
    });

    let set_state = function("ba.ext.setState", move |args| {
        let entity = text(args, 0);
        let slot_id = text(args, 1);
        if slot_id.is_empty() {
            return Err(command_thrown(
                "ba.ext.setState",
                &CommandError::new(ErrorCode::ValidationError, "slotId must not be empty"),
            ));
        }
        let bytes = extract_bytes(args.get(2), "ba.ext.setState")?;
        let hash = with_run(|run| {
            crate::handlers::ext_v2::write_engine_state_slot(
                run.engine, &entity, &slot_id, &bytes,
            )
        })
        .ok_or_else(|| not_serving("ba.ext.setState"))?
        .map_err(|e| command_thrown("ba.ext.setState", &e))?;
        Ok(HostValue::from(
            blake3::Hash::from_bytes(hash).to_hex().to_string(),
        ))
    });

    HostValue::object([
        ("list", list),
        ("discover", discover),
        ("load", load),
        ("call", call),
        ("getState", get_state),
        ("setState", set_state),
    ])
}

/// The directory whose lockfile a program's root holds while the session bound no project.
pub(super) fn unbound_lockfile(project: Option<&Path>, root: Option<&Path>) -> Option<PathBuf> {
    if project.is_some() {
        return None;
    }
    root.filter(|root| root.join(ba_ext::LOCKFILE_NAME).is_file())
        .map(Path::to_path_buf)
}
