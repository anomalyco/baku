//! Job-submission keys the daemon accepts on top of a command's own params.
//!
//! Any command except `job.*` (answered on the connection thread) may be submitted
//! as a background job by adding these keys; the daemon strips them before the
//! command's handler runs. The registry merges them into every eligible command's
//! `params_schema`, so the CLI, MCP `inputSchema` and `ba describe` all read this one
//! definition.

use crate::schema::CommandSpec;
use serde_json::{Map, Value, json};

/// Top-level keys the daemon removes from a command's params before dispatch.
pub const JOB_OPTION_KEYS: [&str; 2] = ["background", "job_name"];

/// Commands whose run time grows with frames, samples, file size, operator or user
/// code, so they are the ones worth submitting as background jobs. The daemon takes
/// the job options on every non-`job.*` command; the MCP tool list advertises them
/// only on these to keep tools/list small.
pub const LONG_RUNNING_COMMANDS: &[&str] = &[
    "render.frame",
    "render.contact_sheet",
    "render.sequence",
    "bake.physics",
    "rigid.solve",
    "asset.export",
    "asset.import",
    "session.open",
    "session.save",
    "script.run",
    "script.run_blood",
];

/// Whether `cmd` can be submitted as a background job.
pub fn accepts_job_options(cmd: &str) -> bool {
    !cmd.starts_with("job.")
}

/// Schemas of the job-submission keys, keyed by name.
pub fn properties() -> Map<String, Value> {
    let mut props = Map::new();
    props.insert(
        "background".into(),
        json!({"type": "boolean", "default": false, "description": "Return {job_id} at once and run the command as a background job; job.wait blocks for it."}),
    );
    props.insert(
        "job_name".into(),
        json!({"type": "string", "description": "Job name shown by job.list and job.status. Background only."}),
    );
    props
}

/// Add the job-submission keys to `spec.params_schema` when the command accepts them.
pub fn merge_into(mut spec: CommandSpec) -> CommandSpec {
    if accepts_job_options(&spec.name) {
        add_properties(&mut spec.params_schema, &properties());
    }
    spec
}

/// Insert the keys into an object schema (so a root `anyOf` schema still lists them)
/// and into each object branch of its `anyOf`/`oneOf`/`allOf` (a branch that
/// closes its properties would reject them).
fn add_properties(schema: &mut Value, extra: &Map<String, Value>) {
    let Some(obj) = schema.as_object_mut() else {
        return;
    };
    let closed = obj.get("additionalProperties") == Some(&Value::Bool(false));
    let object = obj.get("type") == Some(&json!("object"));
    if closed || object || obj.contains_key("properties") {
        let props = obj
            .entry("properties")
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(props) = props.as_object_mut() {
            for (key, value) in extra {
                props.entry(key.clone()).or_insert_with(|| value.clone());
            }
        }
    }
    for combinator in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(branches)) = obj.get_mut(combinator) {
            for branch in branches {
                add_properties(branch, extra);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate_params;

    fn schema() -> Value {
        let mut schema = json!({
            "type": "object",
            "properties": {"frames": {"type": "integer"}},
            "additionalProperties": false
        });
        add_properties(&mut schema, &properties());
        schema
    }

    #[test]
    fn accepts_every_documented_form() {
        for params in [
            json!({"frames": 2, "background": true}),
            json!({"background": true, "job_name": "shot03"}),
            json!({"background": false}),
        ] {
            assert_eq!(
                validate_params(&params, &schema()),
                Vec::<String>::new(),
                "{params}"
            );
        }
    }

    #[test]
    fn rejects_wrong_types() {
        for (params, path) in [
            (json!({"background": "yes"}), "params.background"),
            (json!({"job_name": 3}), "params.job_name"),
            (json!({"job": {"when": "now"}}), "params.job"),
        ] {
            let errs = validate_params(&params, &schema());
            assert!(
                errs.iter().any(|e| e.starts_with(path)),
                "{params}: expected an error at {path}, got {errs:?}"
            );
        }
    }

    #[test]
    fn closed_anyof_branches_get_the_keys() {
        let mut schema = json!({
            "type": "object",
            "anyOf": [
                {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": false},
                {"required": ["b"]}
            ]
        });
        add_properties(&mut schema, &properties());
        assert!(schema["properties"]["background"].is_object());
        assert!(validate_params(&json!({"a": "x", "background": true}), &schema).is_empty());
        assert!(schema["anyOf"][1].get("properties").is_none());
    }

    #[test]
    fn long_running_commands_exist_and_accept_job_options() {
        for name in LONG_RUNNING_COMMANDS {
            let spec = crate::SpecRegistry::find_command(name).expect(name);
            assert!(accepts_job_options(&spec.name), "{name}");
        }
    }

    #[test]
    fn job_commands_are_left_alone() {
        let spec = crate::SpecRegistry::find_command("job.wait").unwrap();
        assert!(spec.params_schema["properties"].get("background").is_none());
        let spec = crate::SpecRegistry::find_command("render.sequence").unwrap();
        for key in JOB_OPTION_KEYS {
            assert!(spec.params_schema["properties"].get(key).is_some(), "{key}");
        }
    }
}
