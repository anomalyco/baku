//! One canonical name per concept: every spec lists only canonical names.

use ba_spec::specs::all_specs;
use serde_json::Value;

/// Every property schema under `schema` with its dotted path.
fn walk<'a>(schema: &'a Value, path: String, out: &mut Vec<(String, &'a Value)>) {
    if let Some(properties) = schema.get("properties").and_then(Value::as_object) {
        for (name, property) in properties {
            let here = format!("{path}.{name}");
            out.push((here.clone(), property));
            walk(property, here, out);
        }
    }
    for key in ["items", "additionalProperties"] {
        if let Some(inner) = schema.get(key).filter(|inner| inner.is_object()) {
            walk(inner, format!("{path}[]"), out);
        }
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        for branch in schema
            .get(key)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            walk(branch, path.clone(), out);
        }
    }
}

#[test]
fn specs_list_one_name_per_concept() {
    let mut offenders = Vec::new();
    for spec in all_specs() {
        let mut properties = Vec::new();
        walk(
            &spec.params_schema,
            format!("{} params", spec.name),
            &mut properties,
        );
        walk(
            &spec.result_schema,
            format!("{} result", spec.name),
            &mut properties,
        );
        for (path, property) in properties {
            if property.get("deprecated").is_some() {
                offenders.push(path);
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "second names for one concept (keep only the canonical one): {offenders:?}"
    );
}

/// One unit and one timing vocabulary: request timeouts are `timeout_ms` (like the config's
/// default_timeout_ms/python_timeout_ms), the wall time of a call or row is `elapsed_ms`, and
/// named phases are `<phase>_ms` (exec_ms is one: the execution inside elapsed_ms, see
/// `PHASE_COMMANDS`).
#[test]
fn timeouts_are_milliseconds_and_wall_time_is_elapsed_ms() {
    const WALL_TIME_NAMES: [&str; 6] = [
        "ms",
        "total_ms",
        "duration_ms",
        "exec_ms",
        "wall_ms",
        "time_ms",
    ];
    let mut offenders = Vec::new();
    for spec in all_specs() {
        let mut params = Vec::new();
        walk(
            &spec.params_schema,
            format!("{} params", spec.name),
            &mut params,
        );
        for (path, _) in params {
            let name = path.rsplit('.').next().unwrap_or_default();
            if name.starts_with("timeout") && !name.ends_with("_ms") {
                offenders.push(path);
            }
        }
        let mut results = Vec::new();
        walk(
            &spec.result_schema,
            format!("{} result", spec.name),
            &mut results,
        );
        for (path, _) in results {
            let name = path.rsplit('.').next().unwrap_or_default();
            if name == "exec_ms"
                && ba_spec::specs::PHASE_COMMANDS.contains(&spec.name.as_str())
                && path == format!("{} result.exec_ms", spec.name)
            {
                continue;
            }
            if WALL_TIME_NAMES.contains(&name) {
                offenders.push(path);
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "use timeout_ms for request timeouts and elapsed_ms for wall time: {offenders:?}"
    );
}
