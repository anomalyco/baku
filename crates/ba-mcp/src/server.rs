//! Pure-Rust stdio MCP JSON-RPC 2.0 server.

use crate::client::{ClientError, RpcClient};
use crate::jsonrpc::{
    INVALID_REQUEST, METHOD_NOT_FOUND, PARSE_ERROR, ProtocolError, error_response, response_id,
    result_response, valid_request_id,
};
use crate::result::{
    attach_daemon_stale_notice, error_catalog, error_value, tool_error_result, tool_result,
    tool_text, validation_error,
};
use crate::tools::{
    DESCRIBE_TOOL, MAX_TOOL_NAME_LEN, SESSION_TOOL, ToolIndex, check_session_name, describe_value,
    server_tool_describe, session_tool_definition,
};
use ba_protocol::ErrorCode;
use ba_spec::{CommandSpec, SpecRegistry};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};

pub const SERVER_NAME: &str = "baku";
pub const SERVER_VERSION: &str = env!("BA_BUILD_VERSION");

/// Latest initialize-handshake revision (2025-11-25). Newer stateless MCP
/// revisions are out of scope for this package; older handshake revisions are
/// negotiated down when a client asks for them.
pub const DEFAULT_PROTOCOL_VERSION: &str = "2025-11-25";
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] =
    &["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"];

/// What is MCP-specific; [`instructions`] adds the guide's every-route part (`ba guide` without
/// its CLI section).
pub const MCP_INSTRUCTIONS: &str = "Baku: one tool per command (title = command name). \
In code mode call them inside execute as await tools.ba.<tool>(args). ba_describe \
{\"command\": \"<name>\"} gives a command's signature and an example (full: true for its full \
text), {\"errors\": true} every error code. A result is structuredContent and the same JSON as \
text; renders add each picture as an image block. A failed call has isError true and text \
starting with the code (\"NOT_FOUND: ...\"), then the error object as JSON (code mode throws it \
as the Error message). Values are typed JSON: a text that looks like JSON stays a string. \
Job-capable tools also take job_name with background: true.";

/// The server's `instructions`: [`MCP_INSTRUCTIONS`], then the guide's every-route part.
pub fn instructions() -> String {
    format!(
        "{MCP_INSTRUCTIONS}\n\n{}",
        ba_spec::guide::core().trim_end()
    )
}

const MAX_MESSAGE_BYTES: usize = 32 * 1024 * 1024;

/// Receives `notifications/progress` messages while a tools/call runs.
pub type ProgressSink = Box<dyn FnMut(Value) + Send>;

/// Makes the client for a session name when [`SESSION_TOOL`] switches to it.
pub type ClientFactory = Box<dyn FnMut(&str) -> Box<dyn RpcClient> + Send>;

/// [`SESSION_TOOL`] answered by the server itself (stdio: one binding per process).
struct SessionUse {
    current: String,
    factory: ClientFactory,
    /// Clients of the sessions switched away from, kept so their daemons and jobs keep running.
    parked: HashMap<String, Box<dyn RpcClient>>,
}

pub struct McpServer {
    client: Box<dyn RpcClient>,
    tools: ToolIndex,
    initialized: bool,
    protocol_version: String,
    instructions: String,
    progress: Option<ProgressSink>,
    output_schema: bool,
    sessions: Option<SessionUse>,
}

impl McpServer {
    /// Build a server over the global ba-spec registry.
    pub fn new(client: Box<dyn RpcClient>) -> Self {
        Self::try_new(client, SpecRegistry::load_all())
            .expect("ba-spec registry contains duplicate or invalid MCP tool names")
    }

    pub fn try_new(client: Box<dyn RpcClient>, registry: SpecRegistry) -> Result<Self, String> {
        let tools = ToolIndex::from_registry(&registry)?;
        Ok(Self::with_index(client, tools))
    }

    pub fn with_specs(client: Box<dyn RpcClient>, specs: Vec<CommandSpec>) -> Result<Self, String> {
        let tools = ToolIndex::from_specs(&specs)?;
        Ok(Self::with_index(client, tools))
    }

    fn with_index(client: Box<dyn RpcClient>, tools: ToolIndex) -> Self {
        Self {
            client,
            tools,
            initialized: false,
            protocol_version: DEFAULT_PROTOCOL_VERSION.to_string(),
            instructions: instructions(),
            progress: None,
            output_schema: true,
            sessions: None,
        }
    }

    /// List and answer [`SESSION_TOOL`]: the client drives session `current`; switching parks it
    /// and drives the named session's client (from `factory` on first use) instead.
    pub fn enable_session_use(&mut self, current: &str, factory: ClientFactory) {
        self.instructions.push_str(&format!(
            " This server drives Baku session '{current}'; {SESSION_TOOL} {{\"name\": \
             \"<session>\"}} switches it, e.g. to keep working while a background job holds it."
        ));
        self.sessions = Some(SessionUse {
            current: current.to_string(),
            factory,
            parked: HashMap::new(),
        });
    }

    /// Route daemon progress of tools/call requests that carry
    /// `_meta.progressToken` to `sink` as `notifications/progress`. Transports
    /// without a sink (stdio) drop progress and answer with the final result.
    pub fn set_progress_sink(&mut self, sink: Option<ProgressSink>) {
        self.progress = sink;
    }

    pub fn set_instructions(&mut self, instructions: impl Into<String>) {
        self.instructions = instructions.into();
    }

    /// List each tool's outputSchema in tools/list (the default). Off for direct-MCP
    /// clients that send every tool definition to the model on each step; results
    /// still carry structuredContent and the same JSON as text.
    pub fn set_output_schema(&mut self, enabled: bool) {
        self.output_schema = enabled;
    }

    pub fn tool_count(&self) -> usize {
        self.tools.len()
    }

    pub fn tool_index(&self) -> &ToolIndex {
        &self.tools
    }

    pub fn protocol_version(&self) -> &str {
        &self.protocol_version
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    pub fn close(&mut self) {
        self.client.close();
        if let Some(sessions) = self.sessions.as_mut() {
            sessions
                .parked
                .values_mut()
                .for_each(|client| client.close());
        }
    }

    /// Handle one decoded JSON-RPC message. Returns None for notifications.
    pub fn handle_message(&mut self, message: Value) -> Option<Value> {
        match message {
            Value::Array(items) => {
                if items.is_empty() {
                    return Some(error_response(
                        Value::Null,
                        &ProtocolError::new(INVALID_REQUEST, "empty JSON-RPC batch"),
                    ));
                }
                // JSON-RPC 2.0 §6: batch elements are single requests, never
                // batches, so a nested array is just an invalid element and
                // gets its own Invalid Request response object.
                let mut responses = Vec::new();
                for item in items {
                    if let Some(response) = self.handle_single(item) {
                        responses.push(response);
                    }
                }
                if responses.is_empty() {
                    None
                } else {
                    Some(Value::Array(responses))
                }
            }
            other => self.handle_single(other),
        }
    }

    /// Handle one non-batch JSON-RPC message.
    fn handle_single(&mut self, message: Value) -> Option<Value> {
        match message {
            Value::Object(object) => self.handle_object(object),
            _ => Some(error_response(
                Value::Null,
                &ProtocolError::new(INVALID_REQUEST, "JSON-RPC message must be an object"),
            )),
        }
    }

    /// Parse one newline-delimited frame and handle it.
    pub fn handle_line(&mut self, line: &str) -> Option<Value> {
        let line = line.trim();
        if line.is_empty() {
            return None;
        }
        match serde_json::from_str::<Value>(line) {
            Ok(message) => self.handle_message(message),
            Err(error) => Some(error_response(
                Value::Null,
                &ProtocolError::new(PARSE_ERROR, format!("Parse error: {error}")),
            )),
        }
    }

    /// Serve newline-delimited JSON-RPC until EOF. Returns the number of input
    /// lines handled. Never writes diagnostics to the output stream.
    pub fn serve<R: BufRead, W: Write>(
        &mut self,
        mut input: R,
        output: &mut W,
        max_messages: Option<usize>,
    ) -> io::Result<usize> {
        let mut handled = 0usize;
        let mut buffer = Vec::new();
        loop {
            if let Some(limit) = max_messages
                && handled >= limit
            {
                break;
            }
            buffer.clear();
            let read = input.read_until(b'\n', &mut buffer)?;
            if read == 0 {
                break;
            }
            handled += 1;

            if buffer.len() > MAX_MESSAGE_BYTES {
                let response = error_response(
                    Value::Null,
                    &ProtocolError::new(
                        PARSE_ERROR,
                        format!("JSON-RPC message exceeds {MAX_MESSAGE_BYTES} bytes"),
                    ),
                );
                write_response(output, &response)?;
                continue;
            }

            let response = match std::str::from_utf8(&buffer) {
                Ok(line) => self.handle_line(line),
                Err(error) => Some(error_response(
                    Value::Null,
                    &ProtocolError::new(PARSE_ERROR, format!("Invalid UTF-8: {error}")),
                )),
            };
            if let Some(response) = response {
                write_response(output, &response)?;
            }
        }
        Ok(handled)
    }

    fn handle_object(&mut self, object: Map<String, Value>) -> Option<Value> {
        let id = match object.get("id") {
            None => None,
            Some(value) if valid_request_id(value) => Some(value.clone()),
            Some(_) => {
                return Some(error_response(
                    Value::Null,
                    &ProtocolError::new(
                        INVALID_REQUEST,
                        "JSON-RPC 'id' must be a string or number",
                    ),
                ));
            }
        };
        let error_id = response_id(&object);

        if let Some(version) = object.get("jsonrpc")
            && version.as_str() != Some("2.0")
        {
            return Some(error_response(
                error_id,
                &ProtocolError::new(INVALID_REQUEST, "Unsupported JSON-RPC version"),
            ));
        }

        let method = match object.get("method") {
            Some(Value::String(method)) if !method.is_empty() => method.clone(),
            _ => {
                return Some(error_response(
                    error_id,
                    &ProtocolError::new(INVALID_REQUEST, "Missing or invalid 'method'"),
                ));
            }
        };
        let params = object.get("params").cloned().unwrap_or(Value::Null);

        let Some(id) = id else {
            self.handle_notification(&method);
            return None;
        };

        match self.dispatch(&method, params) {
            Ok(result) => Some(result_response(id, result)),
            Err(error) => Some(error_response(id, &error)),
        }
    }

    fn handle_notification(&mut self, method: &str) {
        if method == "notifications/initialized" {
            self.initialized = true;
        }
    }

    fn dispatch(&mut self, method: &str, params: Value) -> Result<Value, ProtocolError> {
        match method {
            "initialize" => self.initialize(params),
            "notifications/initialized" => {
                self.initialized = true;
                Ok(json!({}))
            }
            "notifications/cancelled" => Ok(json!({})),
            "ping" => Ok(json!({})),
            "tools/list" => self.list_tools(params),
            "tools/call" => self.call_tool(params),
            _ => Err(ProtocolError::new(
                METHOD_NOT_FOUND,
                format!("Method not found: {method}"),
            )),
        }
    }

    fn initialize(&mut self, params: Value) -> Result<Value, ProtocolError> {
        let object = optional_object(params, "initialize params")?;
        let requested = match object.get("protocolVersion") {
            None | Some(Value::Null) => None,
            Some(Value::String(version)) => Some(version.as_str()),
            Some(_) => {
                return Err(ProtocolError::invalid_params(
                    "'protocolVersion' must be a string",
                ));
            }
        };
        let version = requested
            .filter(|version| SUPPORTED_PROTOCOL_VERSIONS.contains(version))
            .unwrap_or(DEFAULT_PROTOCOL_VERSION)
            .to_string();
        self.protocol_version = version.clone();
        self.initialized = true;
        Ok(json!({
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": false}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": self.instructions,
        }))
    }

    fn list_tools(&mut self, params: Value) -> Result<Value, ProtocolError> {
        let object = optional_object(params, "tools/list params")?;
        if let Some(cursor) = object.get("cursor")
            && !cursor.is_null()
            && !cursor.is_string()
        {
            return Err(ProtocolError::invalid_params("'cursor' must be a string"));
        }
        let mut tools = self.tools.definitions();
        if self.sessions.is_some() {
            tools.push(session_tool_definition());
        }
        if !self.output_schema {
            for tool in &mut tools {
                if let Some(tool) = tool.as_object_mut() {
                    tool.remove("outputSchema");
                }
            }
        }
        Ok(json!({"tools": tools}))
    }

    /// The session this server drives, for build-mismatch notices.
    fn current_session(&self) -> &str {
        self.sessions
            .as_ref()
            .map_or("<unknown>", |sessions| sessions.current.as_str())
    }

    fn call_tool(&mut self, params: Value) -> Result<Value, ProtocolError> {
        let object = match params {
            Value::Object(object) => object,
            _ => {
                return Err(ProtocolError::invalid_params(
                    "'params' must be an object with 'name' and optional 'arguments'",
                ));
            }
        };

        let name = match object.get("name") {
            Some(Value::String(name)) if !name.is_empty() => name.as_str(),
            Some(Value::String(_)) => {
                return Err(ProtocolError::invalid_params("'name' must not be empty"));
            }
            _ => {
                return Err(ProtocolError::invalid_params(
                    "'name' must be a non-empty string",
                ));
            }
        };
        if name.len() > MAX_TOOL_NAME_LEN {
            return Err(ProtocolError::invalid_params(format!(
                "tool name is longer than {MAX_TOOL_NAME_LEN} bytes"
            )));
        }

        if name == DESCRIBE_TOOL {
            return Ok(self.describe(object.get("arguments")));
        }
        if name == SESSION_TOOL && self.sessions.is_some() {
            return Ok(self.use_session(object.get("arguments")));
        }
        let entry = self.tools.resolve(name).ok_or_else(|| {
            let error = self.unknown_command(name);
            ProtocolError::invalid_params(format!("Unknown tool: {name}"))
                .with_data(error_value(&error, None))
        })?;
        let spec = entry.spec.clone();
        let command = spec.name.clone();

        let arguments = match object.get("arguments") {
            None | Some(Value::Null) => json!({}),
            Some(Value::Object(arguments)) => Value::Object(arguments.clone()),
            Some(other) => {
                let errors = ba_spec::validate_params(other, &spec.params_schema);
                let error = validation_error(&spec.name, &errors);
                return Ok(tool_error_result(&error, Some(&spec.name)));
            }
        };

        let job_id = arguments
            .get("job_id")
            .and_then(Value::as_str)
            .map(str::to_string);
        let progress_token = object
            .get("_meta")
            .and_then(|meta| meta.get("progressToken"))
            .filter(|token| valid_request_id(token))
            .cloned();
        let outcome = match (progress_token, self.progress.as_mut()) {
            (Some(token), Some(sink)) => {
                // Each ProgressEvent, and while there are none, from the daemon's keepalives,
                // one at once and then one every PROGRESS_EVERY: a client resets its request
                // timeout on progress, so a call lasts as long as the daemon works.
                let mut sequence = 0u64;
                let mut last: Option<Instant> = None;
                self.client
                    .call_streaming(&command, arguments, &mut |frame| {
                        if frame.get("keepalive").is_some()
                            && last.is_some_and(|at| at.elapsed() < PROGRESS_EVERY)
                        {
                            return;
                        }
                        last = Some(Instant::now());
                        sequence += 1;
                        sink(progress_notification(&token, sequence, &frame));
                    })
            }
            _ => self.client.call(&command, arguments),
        };
        match outcome {
            Ok(result) => {
                let build = self.client.daemon_build();
                let mut tool = tool_result(&spec, &result);
                attach_daemon_stale_notice(
                    &mut tool,
                    build.as_deref(),
                    env!("BA_BUILD_COMMIT"),
                    self.current_session(),
                );
                Ok(tool)
            }
            Err(error) => {
                let error = self.job_elsewhere(&spec.name, job_id, error);
                Ok(tool_error_result(&error, Some(&spec.name)))
            }
        }
    }

    /// A job.* NOT_FOUND for a job id that a session switched away from knows: name that
    /// session and how to switch to it. Job ids are per session, so several may know it; only
    /// sessions whose daemon is still connected are asked (none is started for this).
    fn job_elsewhere(
        &mut self,
        command: &str,
        job_id: Option<String>,
        error: ClientError,
    ) -> ClientError {
        let (Some(job_id), Some(sessions)) = (job_id, self.sessions.as_mut()) else {
            return error;
        };
        if error.code != ErrorCode::NotFound.as_str() || !command.starts_with("job.") {
            return error;
        }
        let mut owners: Vec<String> = sessions
            .parked
            .iter_mut()
            .filter_map(|(name, client)| {
                let known = client.is_open()
                    && client.call("job.status", json!({"job_id": job_id})).is_ok();
                known.then(|| name.clone())
            })
            .collect();
        owners.sort();
        let Some(first) = owners.first() else {
            return error;
        };
        let mut details = error.details.clone().unwrap_or_else(|| json!({}));
        details["session"] = json!(sessions.current);
        details["sessions"] = json!(owners);
        ClientError::new(
            error.code.clone(),
            format!(
                "{} in session '{}'; {job_id} belongs to session {}",
                error.message,
                sessions.current,
                owners
                    .iter()
                    .map(|name| format!("'{name}'"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )
        .with_hint(format!(
            "Switch with {SESSION_TOOL} {{\"name\": \"{first}\"}}, then call {} again.",
            command.replace('.', "_")
        ))
        .with_details(details)
    }

    /// [`SESSION_TOOL`]: report or switch the session this server drives.
    fn use_session(&mut self, arguments: Option<&Value>) -> Value {
        let Some(sessions) = self.sessions.as_mut() else {
            return tool_error_result(&self.unknown_command(SESSION_TOOL), None);
        };
        let name = match arguments.and_then(|arguments| arguments.get("name")) {
            None | Some(Value::Null) => return tool_text(&json!({"session": sessions.current})),
            Some(Value::String(name)) => name.as_str(),
            Some(_) => {
                let error = ClientError::new("VALIDATION_ERROR", "'name' must be a string");
                return tool_error_result(&error, None);
            }
        };
        if let Err(error) = check_session_name(name) {
            return tool_error_result(&error, None);
        }
        let previous = sessions.current.clone();
        if name != previous {
            let next = match sessions.parked.remove(name) {
                Some(client) => client,
                None => (sessions.factory)(name),
            };
            let parked = std::mem::replace(&mut self.client, next);
            sessions.parked.insert(previous.clone(), parked);
            sessions.current = name.to_string();
        }
        tool_text(&json!({"session": name, "previous": previous}))
    }

    /// Answer [`DESCRIBE_TOOL`] from the registry, without the daemon.
    fn describe(&self, arguments: Option<&Value>) -> Value {
        if arguments.and_then(|arguments| arguments.get("errors")) == Some(&Value::Bool(true)) {
            return tool_text(&error_catalog());
        }
        let command = arguments
            .and_then(|arguments| arguments.get("command"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        let full =
            arguments.and_then(|arguments| arguments.get("full")) == Some(&Value::Bool(true));
        let more = |name: &str| {
            format!("More: {DESCRIBE_TOOL} {{\"command\": \"{name}\", \"full\": true}}")
        };
        // Command (x.y) or tool (x_y) names, the server's own tools, script.run's functions
        // (bulk.*), and names with a client's "ba_" server prefix (ba_scene_inspect).
        let lookup = |name: &str| {
            self.tools
                .resolve(name)
                .map(|entry| {
                    if full {
                        describe_value(&entry.spec)
                    } else {
                        ba_spec::describe::short_value(&entry.spec, &more(&entry.spec.name))
                    }
                })
                .or_else(|| server_tool_describe(&name.replace('.', "_")))
                .or_else(|| {
                    let spec = ba_spec::specs::script_functions()
                        .into_iter()
                        .find(|spec| spec.name == name)?;
                    Some(if full {
                        serde_json::to_value(&spec).unwrap_or(Value::Null)
                    } else {
                        ba_spec::describe::short_value(&spec, &more(&spec.name))
                    })
                })
        };
        match lookup(command).or_else(|| command.strip_prefix("ba_").and_then(lookup)) {
            Some(value) => tool_text(&value),
            None => tool_error_result(&self.unknown_command(command), None),
        }
    }

    /// UNKNOWN_COMMAND for a name no tool resolves, with same-prefix suggestions.
    fn unknown_command(&self, command: &str) -> ClientError {
        let prefix = command.split(['.', '_']).next().unwrap_or_default();
        let suggestions: Vec<&str> = self
            .tools
            .entries()
            .iter()
            .filter(|entry| !prefix.is_empty() && entry.spec.name.starts_with(prefix))
            .map(|entry| entry.spec.name.as_str())
            .collect();
        ClientError::new(
            ErrorCode::UnknownCommand.as_str(),
            format!("Unknown command '{command}'"),
        )
        .with_hint(
            "Pass a command or tool name from tools/list, e.g. {\"command\": \"render.frame\"}.",
        )
        .with_details(json!({"command": command, "suggestions": suggestions}))
    }
}

/// How often a tools/call with a progressToken reports that the daemon still works, when it
/// sends no ProgressEvents (a job.wait, a long render): half the shortest window a client resets
/// on progress, the MCP TypeScript SDK's default request timeout of 60 s (with
/// resetTimeoutOnProgress). Claude Code's stdio idle limit is 30 min; OpenCode and the Python SDK
/// do not reset on progress (12 h and no limit by default).
pub const PROGRESS_EVERY: Duration = Duration::from_secs(30);

/// `progress` is the notification's sequence number, which the spec requires to
/// increase; the daemon's ProgressEvent travels verbatim as `message`, a keepalive as
/// "still running".
fn progress_notification(token: &Value, sequence: u64, event: &Value) -> Value {
    let message = if event.get("keepalive").is_some() {
        "still running".to_string()
    } else {
        serde_json::to_string(event).unwrap_or_default()
    };
    json!({
        "jsonrpc": "2.0",
        "method": "notifications/progress",
        "params": {
            "progressToken": token,
            "progress": sequence,
            "message": message,
        },
    })
}

fn optional_object(params: Value, label: &str) -> Result<Map<String, Value>, ProtocolError> {
    match params {
        Value::Null => Ok(Map::new()),
        Value::Object(object) => Ok(object),
        _ => Err(ProtocolError::invalid_params(format!(
            "{label} must be an object"
        ))),
    }
}

fn write_response<W: Write>(output: &mut W, response: &Value) -> io::Result<()> {
    serde_json::to_writer(&mut *output, response).map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("cannot serialize response: {error}"),
        )
    })?;
    output.write_all(b"\n")?;
    output.flush()
}
