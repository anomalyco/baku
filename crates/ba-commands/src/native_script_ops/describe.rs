//! `ba.describe(name, {full})` and `ba.search(words)`: the session's command specs as a
//! program reads them, without a call to the session. They answer what `ba describe` and
//! `ba search --json` print.

use super::rna::{command_thrown, not_serving};
use super::scope::with_run;
use ba_protocol::{CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use psychoscript::{HostFunction, HostValue};
use serde_json::{Value, json};
use std::sync::OnceLock;

fn specs() -> &'static SpecRegistry {
    static SPECS: OnceLock<SpecRegistry> = OnceLock::new();
    SPECS.get_or_init(SpecRegistry::load_all)
}

fn text(args: &[HostValue]) -> String {
    match args.first() {
        Some(HostValue::String(s)) => s.to_string_lossy().into_owned(),
        _ => String::new(),
    }
}

/// Whether the run goes on: a cancelled or spent one ends at its next host call.
fn serving(name: &str) -> Result<(), HostValue> {
    match with_run(|run| run.cancelled()) {
        Some(false) => Ok(()),
        Some(true) => Err(HostValue::Interrupt),
        None => Err(not_serving(name)),
    }
}

/// `ba.describe(name)`: a command's or a script function's short form, or its whole spec with
/// `{full: true}`.
pub(super) fn describe() -> HostValue {
    HostValue::Function(HostFunction::new(|args, _| {
        const NAME: &str = "ba.describe";
        serving(NAME)?;
        let name = text(&args);
        let full = args
            .get(1)
            .and_then(HostValue::to_json)
            .and_then(|options| options.get("full").and_then(Value::as_bool))
            .unwrap_or(false);
        let registry = specs();
        let Some(spec) = registry.describable(&name) else {
            let nearest = ba_spec::search::nearest(registry, &name);
            let error = CommandError::new(ErrorCode::NotFound, format!("no command '{name}'"))
                .with_hint(format!(
                    "Nearest: {}; ba.search(words) finds commands.",
                    nearest.join(", ")
                ))
                .with_details(json!({"nearest": nearest}));
            with_run(|run| {
                run.stats.last_error = Some((format!("{NAME}: {}", error.message), error.clone()));
            });
            return Err(command_thrown(NAME, &error));
        };
        let value = if full {
            let mut value = serde_json::to_value(spec).unwrap_or(Value::Null);
            if registry.script_function(&name).is_none() {
                value["mcp_name"] = json!(spec.mcp_tool_name());
            }
            value
        } else {
            let more = format!("More: ba.describe('{}', {{full: true}})", spec.name);
            ba_spec::describe::short_value(spec, &more)
        };
        Ok(HostValue::from_json(&value))
    }))
}

/// `ba.search(words)`: `{query, count, matches: [{name, category, summary}]}`, and `nearest`
/// when nothing matched.
pub(super) fn search() -> HostValue {
    HostValue::Function(HostFunction::new(|args, _| {
        serving("ba.search")?;
        let query = text(&args);
        let registry = specs();
        let found = ba_spec::search::search(registry, &query);
        let mut value = json!({
            "query": query,
            "count": found.len(),
            "matches": found
                .iter()
                .map(|spec| json!({
                    "name": spec.name,
                    "category": spec.category,
                    "summary": ba_spec::describe::first_sentence(&spec.summary),
                }))
                .collect::<Vec<_>>(),
        });
        if found.is_empty() {
            value["nearest"] = json!(ba_spec::search::nearest(registry, &query));
        }
        Ok(HostValue::from_json(&value))
    }))
}
