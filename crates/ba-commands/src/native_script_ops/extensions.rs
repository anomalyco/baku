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
use psychoscript::{HostFunction, HostValue};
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

/// The directory whose lockfile a program's root holds while the session bound no project.
pub(super) fn unbound_lockfile(project: Option<&Path>, root: Option<&Path>) -> Option<PathBuf> {
    if project.is_some() {
        return None;
    }
    root.filter(|root| root.join(ba_ext::LOCKFILE_NAME).is_file())
        .map(Path::to_path_buf)
}
