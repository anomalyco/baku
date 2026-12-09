//! MCP tool definitions generated directly from ba-spec.
//!
//! The registry is the single source of truth: every command becomes one MCP
//! tool, its description is the registry summary verbatim (what it does and
//! which neighbour to use instead), its inputSchema is a compact projection of
//! the registry parameter schema (see [`input_schema`]) and its outputSchema the
//! same projection of the result schema (see [`output_schema`]). The full spec (full
//! description, per-parameter text, examples, result schema) stays one call away
//! in the server-answered [`DESCRIBE_TOOL`], the MCP equivalent of
//! `ba describe --full --json`, so tools/list stays small. The daemon still validates
//! every call against the full schema.

use ba_spec::job_options::{JOB_OPTION_KEYS, LONG_RUNNING_COMMANDS, accepts_job_options};
use ba_spec::{CommandSpec, SpecRegistry};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_TOOL_NAME_LEN: usize = 128;

/// Tool answered by the MCP server from the registry: a command's full spec.
pub const DESCRIBE_TOOL: &str = "ba_describe";
/// Server-answered tool that shows or switches the blender-agent session a connection drives.
pub const SESSION_TOOL: &str = "ba_session_use";

/// Defaults longer than this (compact JSON) are left to [`DESCRIBE_TOOL`].
const MAX_DEFAULT_BYTES: usize = 24;
/// A nested subschema at least this long (compact JSON) that repeats one already
/// emitted in the same tool collapses to its type.
const MIN_DEDUP_BYTES: usize = 100;
/// Schema keywords copied as they are. Everything else that only narrows what is
/// valid (additionalProperties: false, minLength, pattern, ...) is left to the
/// daemon, so the projection never rejects a call the daemon accepts.
const KEPT_KEYWORDS: [&str; 10] = [
    "type",
    "enum",
    "const",
    "required",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minItems",
    "maxItems",
];
/// The part of [`KEPT_KEYWORDS`] an outputSchema keeps.
const SHAPE_KEYWORDS: [&str; 4] = ["type", "enum", "const", "required"];
/// outputSchema nodes at this property depth (1 = a top-level result key) collapse
/// to their type: deeper structure is in the result itself and in [`DESCRIBE_TOOL`].
const OUTPUT_MAX_DEPTH: usize = 2;

/// How [`slim`] projects a schema: inputs keep bounds so a client can check a
/// call; outputs keep only shapes (types, enums, required) to a fixed depth.
#[derive(Clone, Copy)]
struct Projection {
    /// Keep numeric and item-count bounds and short phrases.
    checks: bool,
    /// Deepest node that keeps `required`.
    required_depth: usize,
    /// Shallowest node a repeat may collapse.
    dedup_depth: usize,
    max_depth: usize,
}

const INPUT: Projection = Projection {
    checks: true,
    required_depth: usize::MAX,
    dedup_depth: 2,
    max_depth: usize::MAX,
};
const OUTPUT: Projection = Projection {
    checks: false,
    required_depth: 0,
    dedup_depth: 1,
    max_depth: OUTPUT_MAX_DEPTH,
};

#[derive(Debug, Clone)]
pub struct ToolEntry {
    pub spec: CommandSpec,
    pub mcp_name: String,
}

#[derive(Debug, Clone)]
pub struct ToolIndex {
    entries: Vec<ToolEntry>,
    by_mcp_name: BTreeMap<String, usize>,
    by_command_name: BTreeMap<String, usize>,
}

impl ToolIndex {
    pub fn from_specs(specs: &[CommandSpec]) -> Result<Self, String> {
        let mut entries = Vec::with_capacity(specs.len());
        for spec in specs {
            let mcp_name = spec.mcp_tool_name();
            validate_tool_name(&mcp_name)?;
            entries.push(ToolEntry {
                spec: spec.clone(),
                mcp_name,
            });
        }
        entries.sort_by(|a, b| a.mcp_name.cmp(&b.mcp_name));

        let mut by_mcp_name = BTreeMap::new();
        let mut by_command_name = BTreeMap::new();
        for (index, entry) in entries.iter().enumerate() {
            if by_mcp_name.insert(entry.mcp_name.clone(), index).is_some() {
                return Err(format!(
                    "duplicate MCP tool name '{}' (command '{}')",
                    entry.mcp_name, entry.spec.name
                ));
            }
            by_command_name.insert(entry.spec.name.clone(), index);
        }
        Ok(Self {
            entries,
            by_mcp_name,
            by_command_name,
        })
    }

    pub fn from_registry(registry: &SpecRegistry) -> Result<Self, String> {
        let specs: Vec<CommandSpec> = registry.all().into_iter().cloned().collect();
        Self::from_specs(&specs)
    }

    pub fn entries(&self) -> &[ToolEntry] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Resolve either the MCP (underscored) tool name or the dotted daemon
    /// command name. Being forgiving here keeps hand-written agents working.
    pub fn resolve(&self, name: &str) -> Option<&ToolEntry> {
        if let Some(&index) = self.by_mcp_name.get(name) {
            return self.entries.get(index);
        }
        self.by_command_name
            .get(name)
            .and_then(|&index| self.entries.get(index))
    }

    /// Every command's tool, then [`DESCRIBE_TOOL`].
    pub fn definitions(&self) -> Vec<Value> {
        let mut tools: Vec<Value> = self.entries.iter().map(tool_definition).collect();
        tools.push(describe_tool_definition());
        tools
    }
}

pub fn validate_tool_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > MAX_TOOL_NAME_LEN {
        return Err(format!(
            "MCP tool name must be 1..={MAX_TOOL_NAME_LEN} bytes, got {}: '{name}'",
            name.len()
        ));
    }
    if !name
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'))
    {
        return Err(format!(
            "MCP tool name '{name}' contains characters outside [A-Za-z0-9_.-]"
        ));
    }
    Ok(())
}

/// The MCP inputSchema of a command: every parameter of the registry schema with
/// its type, kept no stricter than the registry schema so any call the daemon
/// accepts stays valid.
///
/// - A root `anyOf`/`oneOf` of alternative shapes is merged into one object
///   (MCP clients reject combinators at the root); only keys every shape requires
///   stay required.
/// - Kept: type, enum, const, required, numeric and item-count bounds, short
///   defaults but `false`, and a top-level parameter's `title` as its description.
///   Nested descriptions, string length and pattern limits and closed objects are
///   left to the daemon; `oneOf` becomes `anyOf`.
/// - A long nested subschema repeated within the tool collapses to its type after
///   its first occurrence.
/// - The result is plain JSON Schema 2020-12 (a tuple `items` list becomes the
///   union of its element types).
/// - Job options (background/job_name) are listed only on
///   [`LONG_RUNNING_COMMANDS`]; the daemon accepts them on every non-`job.*` tool.
pub fn input_schema(spec: &CommandSpec) -> Value {
    let mut root = match &spec.params_schema {
        Value::Object(object) => object.clone(),
        _ => Map::new(),
    };
    merge_root_alternatives(&mut root, false);
    if let Some(Value::Object(props)) = root.get_mut("properties") {
        for key in JOB_OPTION_KEYS {
            props.remove(key);
        }
    }
    let mut schema = slim(&Value::Object(root), 0, &mut BTreeSet::new(), INPUT);
    schema["type"] = json!("object");
    if !schema.get("properties").is_some_and(Value::is_object) {
        schema["properties"] = json!({});
    }
    if accepts_job_options(&spec.name) && LONG_RUNNING_COMMANDS.contains(&spec.name.as_str()) {
        let props = schema["properties"].as_object_mut().expect("object");
        props.insert("background".into(), json!({"type": "boolean"}));
        props.insert("job_name".into(), json!({"type": "string"}));
    }
    schema
}

/// What a tool returns instead of its result when called with `background: true`
/// (the daemon's job acceptance), reduced to the keys a script needs: repeated in
/// every job-accepting tool's outputSchema, so it stays minimal.
fn job_accepted_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"background": {"const": true}, "job_id": {"type": "string"}},
        "required": ["background", "job_id"]
    })
}

/// The MCP outputSchema of a command: its registry result schema projected like
/// [`input_schema`], never stricter, so every result the daemon's result_schema
/// accepts validates here and is the tool's `structuredContent` as it is.
///
/// - Root alternatives merge into one object; a key the branches type differently
///   becomes the union of their types, and only keys every branch requires stay
///   required.
/// - Kept: type, enum and const down to [`OUTPUT_MAX_DEPTH`], and the root's
///   required keys; deeper nodes and repeated subschemas collapse to their type.
///   Descriptions, bounds and closed objects are dropped.
/// - Every tool that accepts the job options (all but `job.*`, whether or not its
///   inputSchema lists them) may return the job acceptance instead, so its schema
///   is `anyOf` [result, acceptance] under `type: object`.
pub fn output_schema(spec: &CommandSpec) -> Value {
    let mut root = match &spec.result_schema {
        Value::Object(object) => object.clone(),
        _ => Map::new(),
    };
    merge_root_alternatives(&mut root, true);
    let mut schema = slim(&Value::Object(root), 0, &mut BTreeSet::new(), OUTPUT);
    schema["type"] = json!("object");
    if accepts_job_options(&spec.name) {
        schema = json!({"type": "object", "anyOf": [schema, job_accepted_schema()]});
    }
    schema
}

/// Fold root `anyOf`/`oneOf` branches into the root `properties` and keep as
/// required only what the root or every branch requires. A key defined twice keeps
/// its first definition, or with `widen` the union of both definitions' types when
/// they differ.
fn merge_root_alternatives(root: &mut Map<String, Value>, widen: bool) {
    for combinator in ["anyOf", "oneOf"] {
        let Some(Value::Array(branches)) = root.remove(combinator) else {
            continue;
        };
        let mut props = match root.remove("properties") {
            Some(Value::Object(props)) => props,
            _ => Map::new(),
        };
        let mut shared: Option<BTreeSet<String>> = None;
        for branch in &branches {
            if let Some(Value::Object(branch_props)) = branch.get("properties") {
                for (key, value) in branch_props {
                    match props.get_mut(key) {
                        None => {
                            props.insert(key.clone(), value.clone());
                        }
                        Some(prev) if widen && prev != value => {
                            *prev = collapsed(&json!({"anyOf": [prev.clone(), value]}));
                        }
                        Some(_) => {}
                    }
                }
            }
            let required: BTreeSet<String> = string_set(branch.get("required"));
            shared = Some(match shared {
                Some(prev) => prev.intersection(&required).cloned().collect(),
                None => required,
            });
        }
        let mut required = string_set(root.get("required"));
        required.extend(shared.unwrap_or_default());
        root.insert("properties".into(), Value::Object(props));
        if required.is_empty() {
            root.remove("required");
        } else {
            root.insert("required".into(), json!(required));
        }
    }
}

fn string_set(value: Option<&Value>) -> BTreeSet<String> {
    value
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|item| item.as_str().map(str::to_string))
        .collect()
}

/// Compact copy of one schema node; `depth` counts property nesting (1 = a
/// top-level parameter).
fn slim(node: &Value, depth: usize, seen: &mut BTreeSet<String>, proj: Projection) -> Value {
    let Value::Object(object) = node else {
        return node.clone();
    };
    if depth >= proj.max_depth {
        return collapsed(node);
    }
    if depth >= proj.dedup_depth {
        // Compared as projected: two subschemas that differ only in what the projection drops
        // (nested descriptions) are the same repeat.
        let key = slim(
            node,
            depth.max(proj.dedup_depth),
            &mut BTreeSet::new(),
            Projection {
                dedup_depth: usize::MAX,
                ..proj
            },
        )
        .to_string();
        if key.len() >= MIN_DEDUP_BYTES && !seen.insert(key) {
            return collapsed(node);
        }
    }
    let mut out = Map::new();
    for (key, value) in object {
        match key.as_str() {
            // A parameter's phrase is its `title`, set where the name, type, enum and the tool's
            // description don't say it; descriptions stay in [`DESCRIBE_TOOL`].
            "title" if depth == 1 && proj.checks => {
                out.insert("description".into(), value.clone());
            }
            // An optional flag is off unless set: `default: false` says nothing more.
            "default" if *value == json!(false) => {}
            "default" if value.to_string().len() <= MAX_DEFAULT_BYTES => {
                out.insert(key.clone(), value.clone());
            }
            "properties" => {
                let props = value
                    .as_object()
                    .into_iter()
                    .flatten()
                    .map(|(name, prop)| (name.clone(), slim(prop, depth + 1, seen, proj)))
                    .collect();
                out.insert(key.clone(), Value::Object(props));
            }
            // A tuple `items: [...]` (draft 4, still accepted by the daemon) is not
            // JSON Schema 2020-12, which strict providers enforce: list the union of
            // its element types instead and keep minItems/maxItems.
            "items" if value.is_array() => {
                let tuple = Value::Array(value.as_array().cloned().unwrap_or_default());
                out.insert(key.clone(), collapsed(&json!({"anyOf": tuple})));
            }
            // An empty schema allows anything, as an absent keyword does.
            "additionalProperties" if value.as_object().is_some_and(Map::is_empty) => {}
            "items" | "additionalProperties" if value.is_object() => {
                out.insert(key.clone(), slim(value, depth, seen, proj));
            }
            "anyOf" | "oneOf" => {
                let branches = value
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|branch| slim(branch, depth, seen, proj))
                    .collect();
                out.insert("anyOf".into(), Value::Array(branches));
            }
            "required" if depth > proj.required_depth => {}
            _ if KEPT_KEYWORDS.contains(&key.as_str())
                && (proj.checks || SHAPE_KEYWORDS.contains(&key.as_str())) =>
            {
                out.insert(key.clone(), value.clone());
            }
            _ => {}
        }
    }
    Value::Object(out)
}

/// A repeated subschema reduced to its JSON type(s).
fn collapsed(node: &Value) -> Value {
    match json_types(node).as_slice() {
        [] => json!({}),
        [single] => json!({"type": single}),
        many => json!({"type": many}),
    }
}

/// JSON types a schema node admits: its `type`, else the union of its
/// `anyOf`/`oneOf` branches, else the types of its `enum` values.
pub fn json_types(node: &Value) -> Vec<String> {
    let mut types: Vec<String> = Vec::new();
    let mut add = |name: &str| {
        if !types.iter().any(|t| t == name) {
            types.push(name.to_string());
        }
    };
    match node.get("type") {
        Some(Value::String(name)) => add(name),
        Some(Value::Array(names)) => names.iter().filter_map(Value::as_str).for_each(&mut add),
        _ => {
            for combinator in ["anyOf", "oneOf"] {
                for branch in node
                    .get(combinator)
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    json_types(branch).iter().for_each(|name| add(name));
                }
            }
            for value in node
                .get("enum")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                add(match value {
                    Value::Null => "null",
                    Value::Bool(_) => "boolean",
                    Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
                    Value::Number(_) => "number",
                    Value::String(_) => "string",
                    Value::Array(_) => "array",
                    Value::Object(_) => "object",
                });
            }
        }
    }
    types
}

pub fn tool_definition(entry: &ToolEntry) -> Value {
    let spec = &entry.spec;
    json!({
        "name": entry.mcp_name,
        "title": spec.name,
        "description": spec.summary,
        "inputSchema": input_schema(spec),
        "outputSchema": output_schema(spec),
        "annotations": {
            "readOnlyHint": !spec.mutating,
            "openWorldHint": false
        }
    })
}

fn describe_tool_definition() -> Value {
    json!({
        "name": DESCRIBE_TOOL,
        "title": "ba describe",
        "description": "A command's signature (parameter types, units, defaults; result keys) and an example; full: true adds the full texts, result schema and examples; {\"errors\": true} lists the error codes. Call it before guessing parameters.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "full": {"type": "boolean"},
                "errors": {"type": "boolean"}
            }
        },
        "outputSchema": describe_output_schema(),
        "annotations": {"readOnlyHint": true, "openWorldHint": false}
    })
}

pub fn session_tool_definition() -> Value {
    json!({
        "name": SESSION_TOOL,
        "title": "ba session use",
        "description": "Show the session (scene and daemon) this connection drives, or with name switch every later call to it (started on first use; one name, one scene). Work on while a job holds the current one; job_wait needs the job's session.",
        "inputSchema": {
            "type": "object",
            "properties": {"name": {"type": "string"}}
        },
        "outputSchema": {
            "type": "object",
            "properties": {"session": {"type": "string"}, "previous": {"type": "string"}},
            "required": ["session"]
        },
        "annotations": {"readOnlyHint": false, "openWorldHint": false}
    })
}

/// [`DESCRIBE_TOOL`]'s answer for a tool the MCP server answers itself ([`DESCRIBE_TOOL`],
/// [`SESSION_TOOL`]), in the shape of a command's.
pub fn server_tool_describe(name: &str) -> Option<Value> {
    let (tool, examples) = match name {
        DESCRIBE_TOOL => (
            describe_tool_definition(),
            json!([
                {"params": {"command": "camera.fit"}, "note": "Signature and an example of camera.fit."},
                {"params": {"command": "camera.fit", "full": true}, "note": "Full spec of camera.fit."},
                {"params": {"errors": true}, "note": "Every error code with its meaning, fix and retryability."}
            ]),
        ),
        SESSION_TOOL => (
            session_tool_definition(),
            json!([
                {"params": {}, "note": "Which session this connection drives."},
                {"params": {"name": "shot-b"}, "note": "Drive session shot-b from now on."}
            ]),
        ),
        _ => return None,
    };
    Some(json!({
        "name": name,
        "mcp_name": name,
        "summary": tool["description"],
        "description": tool["description"],
        "params_schema": tool["inputSchema"],
        "result_schema": tool["outputSchema"],
        "examples": examples,
        "mutating": tool["annotations"]["readOnlyHint"] == false,
        "answered_by": "mcp_server",
    }))
}

/// Session names as ba-supervisor accepts them.
pub(crate) fn check_session_name(name: &str) -> Result<(), crate::client::ClientError> {
    ba_supervisor::validate_session_id(name).map_err(|_| {
        crate::client::ClientError::new(
            "VALIDATION_ERROR",
            format!("invalid session name '{name}'"),
        )
        .with_hint(
            "Session names are 1-64 characters of [A-Za-z0-9._-], starting with a letter or digit.",
        )
    })
}

/// The keys of the short form and of [`describe_value`] (`full: true`) a script reads (the spec's other fields pass through), or
/// `errors`, the error catalog `{"errors": true}` returns instead.
pub fn describe_output_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "mcp_name": {"type": "string"},
            "signature": {"type": "string"},
            "summary": {"type": "string"},
            "example": {"type": "object"},
            "more": {"type": "string"},
            "description": {"type": "string"},
            "params_schema": {"type": "object"},
            "result_schema": {"type": "object"},
            "examples": {"type": "array"},
            "mutating": {"type": "boolean"},
            "errors": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "meaning": {"type": "string"},
                        "fix": {"type": "string"},
                        "retryable": {"type": "boolean"}
                    },
                    "required": ["code", "meaning", "fix", "retryable"]
                }
            }
        }
    })
}

/// [`DESCRIBE_TOOL`]'s answer with `full: true`: the spec as `ba describe --full --json` prints it.
pub fn describe_value(spec: &CommandSpec) -> Value {
    let mut value = serde_json::to_value(spec).unwrap_or(Value::Null);
    if let Value::Object(object) = &mut value {
        object.insert("mcp_name".into(), json!(spec.mcp_tool_name()));
    }
    value
}
