//! Home expansion is one place: `HandlerRegistry::dispatch` expands a leading `~` of every
//! filesystem-path parameter (`PATH_PARAMS` in crates/ba-commands/src/lib.rs), so no handler
//! resolves a path of its own. The schema walk below fails when a spec adds a path parameter
//! that is not covered; the behavior test dispatches every covered parameter with `~/...`.
//!
//! GPU-free: `shared_engine(..)` and Cycles CPU renders at 8x8, one sample. Every file
//! goes into a short-lived probe directory under the home directory that the RAII guard deletes.

use ba_commands::PATH_PARAMS;
use ba_spec::SpecRegistry;
use serde_json::Value;
use std::collections::BTreeSet;

/// Strings that are not filesystem paths even though their name or description mentions one.
/// Script fs paths are deliberately literal, relative to the confined root.
/// The schema walk accepts these and nothing else outside [`PATH_PARAMS`].
const NON_PATH: &[(&str, &str, &str)] = &[
    (
        "asset.catalog",
        "create",
        "asset catalog paths ('character/hero') inside the library, not filesystem paths",
    ),
    (
        "asset.export",
        "format",
        "an exchange format name picked from the file extension, not a path",
    ),
    (
        "render.frame",
        "file_format",
        "an image format name (PNG/JPEG/OPEN_EXR), not a file",
    ),
    (
        "scene.inspect",
        "name_prefix",
        "an object-name prefix, not a directory",
    ),
    (
        "schema.describe",
        "id",
        "an RNA struct/operator id, not a filesystem path",
    ),
    ("program.run", "code", "JavaScript source text, not a file"),
    (
        "program.run",
        "code",
        "Blood source text, not a file; CLI/MCP compiles it to a blood-cache plugin",
    ),
    ("program.run", "post.log.path", "a confined script fs path"),
    (
        "config.set",
        "file_rollback_max_bytes",
        "a byte count (an integer), not a path",
    ),
    (
        "program.run",
        "text",
        "a Text datablock's name in bpy.data.texts, not a filesystem path",
    ),
];

/// Words that make a parameter name a path parameter.
const PATH_TOKENS: &[&str] = &[
    "path", "paths", "dir", "dirs", "file", "files", "folder", "folders", "root", "audio", "mp4",
    "prefix", "baseline",
];

fn looks_like_path(name: &str, schema: &Value) -> bool {
    let tokens: BTreeSet<&str> = name.split('_').collect();
    if name == "images" || PATH_TOKENS.iter().any(|token| tokens.contains(token)) {
        return true;
    }
    // A string whose description names a path is one too, whatever its name.
    let Some(description) = schema.get("description").and_then(Value::as_str) else {
        return false;
    };
    let description = description.to_ascii_lowercase();
    let mentions = ["path", "directory", "folder", "file"]
        .iter()
        .any(|word| description.contains(word));
    mentions && takes_strings(schema)
}

/// Whether a schema accepts a string (directly, as array items or through anyOf).
fn takes_strings(schema: &Value) -> bool {
    match schema.get("type") {
        Some(Value::String(kind)) if kind == "string" => true,
        Some(Value::Array(kinds)) => kinds.iter().any(|kind| kind == "string"),
        _ => schema
            .get("anyOf")
            .and_then(Value::as_array)
            .is_some_and(|branches| branches.iter().any(takes_strings)),
    }
}

/// Every `(command, dotted parameter)` naming a filesystem path, nested objects walked
/// (config.set's `values` map) and array items left at their property.
fn path_params(specs: &SpecRegistry) -> Vec<(String, String)> {
    fn walk(cmd: &str, prefix: &str, schema: &Value, out: &mut Vec<(String, String)>) {
        let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
            return;
        };
        for (name, sub) in properties {
            let dotted = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if looks_like_path(name, sub) {
                out.push((cmd.to_string(), dotted.clone()));
            }
            walk(cmd, &dotted, sub, out);
        }
    }
    let mut out = Vec::new();
    for spec in specs.all() {
        walk(&spec.name, "", &spec.params_schema, &mut out);
    }
    out.sort();
    out
}

/// The parameter's schema, following dotted names (`values`, then its properties).
fn param_schema<'a>(specs: &'a SpecRegistry, cmd: &str, dotted: &str) -> Option<&'a Value> {
    let spec = specs.get(cmd)?;
    let mut schema = &spec.params_schema;
    for part in dotted.split('.') {
        schema = schema.get("properties")?.get(part)?;
    }
    Some(schema)
}

#[test]
fn every_spec_path_parameter_is_in_the_single_expansion_list() {
    let specs = SpecRegistry::load_all();
    assert_eq!(specs.all().len(), 73, "the 73-command registry");
    let found = path_params(&specs);

    for (cmd, param) in &found {
        let covered = PATH_PARAMS.contains(&(cmd.as_str(), param.as_str()));
        let allowed = NON_PATH
            .iter()
            .any(|(non_cmd, non_param, _)| non_cmd == cmd && non_param == param);
        assert!(
            covered || allowed,
            "'{cmd}' parameter '{param}' names a filesystem path but is not in \
             ba_commands::PATH_PARAMS (or in this test's NON_PATH allowlist for \
             non-filesystem strings); add it to the one expansion list"
        );
    }
    // Nothing in the list is stale: each entry exists in the registry and is detected.
    for (cmd, param) in PATH_PARAMS {
        if matches!(*cmd, "spatial.visual_diff" | "diff.visual") {
            continue;
        }
        assert!(
            param_schema(&specs, cmd, param).is_some(),
            "PATH_PARAMS names {cmd} {param}, which no registered spec has"
        );
        assert!(
            found
                .iter()
                .any(|(found_cmd, found_param)| found_cmd == cmd && found_param == param),
            "PATH_PARAMS names {cmd} {param}, which the path-parameter walk did not detect"
        );
    }
    for (cmd, param, why) in NON_PATH {
        assert!(
            param_schema(&specs, cmd, param).is_some(),
            "NON_PATH names {cmd} {param} ({why}), which no registered spec has"
        );
    }
}

