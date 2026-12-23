//! Pure-Rust stdio MCP JSON-RPC 2.0 server.

use crate::client::{Cancellation, ClientError, RpcClient, SessionClientOptions, is_fixed_socket};
use crate::jsonrpc::{
    INVALID_REQUEST, METHOD_NOT_FOUND, ProtocolError, error_response, response_id, result_response,
    valid_request_id,
};
use crate::result::{
    attach_daemon_stale_notice, error_catalog, error_value, format_tool_result, tool_error_result,
    tool_text,
};
use crate::sessions;
use crate::tools::{
    DESCRIBE_TOOL, MAX_TOOL_NAME_LEN, SESSION_TOOL, TASK_TOOLS, ToolIndex, check_session_name,
    describe_value, server_tool_describe, session_tool_definition, task_tool_definitions,
};
use ba_protocol::ErrorCode;
use ba_spec::{CommandSpec, SpecRegistry};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const SERVER_NAME: &str = "baku";
pub const SERVER_VERSION: &str = env!("BA_BUILD_VERSION");

const UNSUPPORTED_VERSION: i64 = -32022;
const STATELESS_VERSION: &str = "2026-07-28";

fn unlisted_spec(command: &str) -> Option<CommandSpec> {
    SpecRegistry::via_exec(command)
        .then(|| SpecRegistry::find_command(command))
        .flatten()
}

fn supported_versions() -> Vec<&'static str> {
    std::iter::once(STATELESS_VERSION)
        .chain(SUPPORTED_PROTOCOL_VERSIONS.iter().rev().copied())
        .collect()
}

/// Latest revision negotiated through the legacy initialize handshake.
pub const DEFAULT_PROTOCOL_VERSION: &str = "2025-11-25";
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] =
    &["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"];

/// MCP-only text lives alongside, but outside, the guide's route-neutral topics.
pub static MCP_INSTRUCTIONS: std::sync::LazyLock<&str> =
    std::sync::LazyLock::new(ba_spec::guide::mcp_primer);

pub fn instructions() -> String {
    MCP_INSTRUCTIONS
        .lines()
        .map(str::trim_start)
        .collect::<Vec<_>>()
        .join("\n")
}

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Era {
    Unselected,
    Legacy,
    Modern,
}

pub struct McpServer {
    /// The request-local fork's wait in the session FIFO before daemon submission.
    pub(crate) queue_wait: Duration,
    client: Option<Box<dyn RpcClient>>,
    tools: Arc<ToolIndex>,
    registry: Arc<ToolIndex>,
    era: Era,
    cancel: Cancellation,
    protocol_version: String,
    instructions: String,
    progress: Option<ProgressSink>,
    output_schema: bool,
    sessions: Option<SessionUse>,
    pub(crate) routing: Option<SessionClientOptions>,
    /// The task system's runtime root and config, while config `tasks` is on ([`TASK_TOOLS`]).
    tasks: Option<(std::path::PathBuf, ba_protocol::BaConfig)>,
    /// The canonical project directory of the opt-in `edit` tool (`ba mcp --edit`), bound
    /// once at startup. `None` leaves the catalog, guide and idle paths byte-identical.
    edit: Option<PathBuf>,
    /// Explicit project directory for installed extensions (`ba mcp --extensions <dir>`).
    /// Never affects initialize/server/discover or tools/list (+0 tokens per extension).
    extensions_project: Option<std::path::PathBuf>,
    /// Serve the compact 4-tool surface (`ba_run`, `ba_call`, `ba_guide`, `ba_status`).
    compact: bool,
    /// CLI executor backing the compact 4-tool surface.
    exec: crate::compact::CliExec,
    /// Optional explicit runtime directory for compact CLI invocations.
    compact_runtime_dir: Option<PathBuf>,
}

impl McpServer {
    /// Build a server over the global ba-spec registry.
    pub fn new(client: Box<dyn RpcClient>) -> Self {
        let mut server = Self::try_new(client, SpecRegistry::load_all())
            .expect("ba-spec registry contains duplicate or invalid MCP tool names");
        server.compact = true;
        server
    }

    pub fn try_new(client: Box<dyn RpcClient>, registry: SpecRegistry) -> Result<Self, String> {
        let tools = ToolIndex::from_registry(&registry)?;
        let mut server = Self::with_index(client, tools);
        server.compact = false;
        Ok(server)
    }

    pub fn with_specs(client: Box<dyn RpcClient>, specs: Vec<CommandSpec>) -> Result<Self, String> {
        let tools = ToolIndex::from_specs(&specs)?;
        let mut server = Self::with_index(client, tools);
        server.compact = false;
        Ok(server)
    }

    fn with_index(client: Box<dyn RpcClient>, tools: ToolIndex) -> Self {
        let tools = Arc::new(tools);
        Self {
            client: Some(client),
            registry: tools.clone(),
            tools,
            era: Era::Unselected,
            queue_wait: Duration::ZERO,
            cancel: Cancellation::default(),
            protocol_version: DEFAULT_PROTOCOL_VERSION.to_string(),
            instructions: instructions(),
            progress: None,
            output_schema: true,
            sessions: None,
            routing: None,
            tasks: None,
            edit: None,
            extensions_project: None,
            compact: true,
            exec: crate::compact::default_exec(),
            compact_runtime_dir: std::env::var_os("BAKU_RUNTIME_DIR").map(PathBuf::from),
        }
    }

    /// Override the CLI executor backing `ba_run`/`ba_call`/`ba_guide`/`ba_status` (used by tests).
    pub fn set_cli_exec(&mut self, exec: crate::compact::CliExec) {
        self.exec = exec;
    }

    /// Override the runtime directory passed to compact tool CLI invocations.
    pub fn set_compact_runtime_dir(&mut self, dir: Option<PathBuf>) {
        self.compact_runtime_dir = dir;
    }

    /// Toggle the legacy full-registry catalog (internal helper for low-level RS-17 protocol tests).
    #[doc(hidden)]
    pub fn set_legacy_registry_catalog(&mut self, enabled: bool) {
        self.compact = !enabled;
    }

    /// Bind an approved project directory for local read-only extension search and deep help.
    /// Does not modify startup instructions or tools/list.
    pub fn set_extensions_project(&mut self, project_dir: Option<std::path::PathBuf>) {
        self.extensions_project = project_dir;
    }

    /// List and answer [`TASK_TOOLS`] over the task store of `runtime_root` (config `tasks`).
    pub fn enable_tasks(
        &mut self,
        runtime_root: std::path::PathBuf,
        config: ba_protocol::BaConfig,
    ) {
        self.tasks = Some((runtime_root, config));
    }

    /// List and answer the opt-in `edit` tool for `project`, the canonical existing project
    /// directory. Nothing is opened or started here: the editor is asked only when a call or
    /// `ba_describe {"command": "edit"}` arrives, and every call is answered locally (no
    /// Blender session is required or touched).
    pub fn enable_edit(&mut self, project: PathBuf) {
        self.edit = Some(project);
    }

    /// List and answer [`SESSION_TOOL`]: the client drives session `current`; switching parks it
    /// and drives the named session's client (from `factory` on first use) instead.
    pub fn enable_session_use(&mut self, current: &str, factory: ClientFactory) {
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
        self.era != Era::Unselected
    }

    pub fn enable_routing(&mut self, options: SessionClientOptions) {
        self.routing = Some(options);
    }

    /// Whether a `session.open` or `session.reset` naming `session` would find it already
    /// running, so it answers over that session's socket without starting or waking a worker.
    ///
    /// A fixed socket is a running daemon autostart never extends, so every name it serves
    /// is live; otherwise only a registered, live process counts. A pending or parked name
    /// still starts one, and an unreadable runtime counts as not live. Reads the runtime
    /// root's session records, so the pool asks only for creators, before it queues them.
    pub(crate) fn session_is_live(&self, session: &str) -> bool {
        let Some(options) = &self.routing else {
            return false;
        };
        if is_fixed_socket(options) {
            return true;
        }
        let root = ba_supervisor::resolve_runtime_root(options.runtime_dir.as_deref());
        ba_supervisor::logical::is_running(&root, session)
    }

    /// Each pooled call owns its client, progress stream and cancellation. The two
    /// immutable catalogs are shared; there is no shared mutable "current" session.
    pub(crate) fn fork(&self, cancel: Cancellation) -> Self {
        let options = self.routing.clone().expect("modern routing");
        Self {
            client: None,
            registry: self.registry.clone(),
            tools: self.tools.clone(),
            era: Era::Modern,
            queue_wait: Duration::ZERO,
            cancel,
            protocol_version: self.protocol_version.clone(),
            instructions: self.instructions.clone(),
            progress: None,
            output_schema: self.output_schema,
            sessions: None,
            routing: Some(options),
            tasks: self.tasks.clone(),
            edit: self.edit.clone(),
            extensions_project: self.extensions_project.clone(),
            compact: self.compact,
            exec: self.exec.clone(),
            compact_runtime_dir: self.compact_runtime_dir.clone(),
        }
    }

    pub fn close(&mut self) {
        if let Some(client) = &mut self.client {
            client.close();
        }
        if let Some(sessions) = self.sessions.as_mut() {
            sessions
                .parked
                .values_mut()
                .for_each(|client| client.close());
        }
    }

    /// Handle one decoded JSON-RPC message. Returns None for notifications.
    pub fn handle_message(&mut self, message: Value) -> Option<Value> {
        if let Err(response) = self.prepare(&message) {
            return Some(response);
        }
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

        if object.get("jsonrpc").is_some_and(|v| v != "2.0")
            || (self.stateless() && !object.contains_key("jsonrpc"))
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

        let id = id?;

        match self.dispatch(&method, params) {
            Ok(result) => Some(result_response(id, result)),
            Err(error) => Some(error_response(id, &error)),
        }
    }

    /// Select the wire era on the reader, before any request can be admitted.
    /// A malformed request must neither select a mode nor start a worker.
    pub(crate) fn prepare(&mut self, message: &Value) -> Result<bool, Value> {
        let invalid = |msg: &str| ProtocolError::new(INVALID_REQUEST, msg);
        let Some(object) = message.as_object() else {
            if self.stateless()
                || message.as_array().is_some_and(|items| {
                    items.iter().any(|item| {
                        item.pointer("/params/_meta/io.modelcontextprotocol~1protocolVersion")
                            .is_some()
                            || item["method"] == "server/discover"
                    })
                })
            {
                return Err(error_response(
                    Value::Null,
                    &invalid("Expected a single JSON-RPC request"),
                ));
            }
            return Ok(false);
        };
        let Some(id) = object.get("id") else {
            return Ok(self.stateless());
        };
        if !valid_request_id(id) {
            return Err(error_response(
                Value::Null,
                &invalid("Expected a string or integer request ID"),
            ));
        }
        let err = |e: ProtocolError| error_response(id.clone(), &e);
        let method = message["method"].as_str().unwrap_or_default();
        let modern = self.stateless()
            || method == "server/discover"
            || message["params"]["_meta"]
                .get("io.modelcontextprotocol/protocolVersion")
                .is_some();
        if (modern || object.contains_key("jsonrpc")) && message["jsonrpc"] != "2.0"
            || method.is_empty()
        {
            return Err(err(invalid(
                "Expected jsonrpc: '2.0' and a nonempty method",
            )));
        }
        let params = &message["params"];
        let meta = &params["_meta"];
        let version = meta.get("io.modelcontextprotocol/protocolVersion");
        if meta
            .get("progressToken")
            .is_some_and(|token| !valid_request_id(token))
        {
            return Err(err(ProtocolError::invalid_params(
                "Expected a string or integer progressToken",
            )));
        }
        if method == "initialize" {
            return if self.stateless() || version.is_some() {
                Err(err(invalid("initialize is only for legacy MCP")))
            } else {
                Ok(false)
            };
        }
        if !self.stateless() && version.is_none() && method != "server/discover" {
            if self.era == Era::Legacy || matches!(method, "ping" | "tools/list") {
                return Ok(false);
            }
            return Err(err(ProtocolError::invalid_params(
                "Supply protocolVersion and clientCapabilities in _meta on every stateless request, or initialize legacy MCP first",
            )));
        }
        if self.era == Era::Legacy {
            return Err(err(invalid("Already initialized for legacy MCP")));
        }
        let Some(version) = version.and_then(Value::as_str) else {
            return Err(err(ProtocolError::invalid_params(
                "Expected _meta['io.modelcontextprotocol/protocolVersion'] string",
            )));
        };
        if version != STATELESS_VERSION {
            return Err(err(ProtocolError::new(
                UNSUPPORTED_VERSION,
                "Unsupported protocol version",
            )
            .with_data(
                json!({"requested":version,"supported":supported_versions()}),
            )));
        }
        if !meta["io.modelcontextprotocol/clientCapabilities"].is_object()
            || meta
                .get("io.modelcontextprotocol/clientInfo")
                .is_some_and(|v| !v["name"].is_string() || !v["version"].is_string())
        {
            return Err(err(ProtocolError::invalid_params(
                "Expected _meta clientCapabilities object and optional clientInfo with name and version",
            )));
        }
        if method == "tools/call"
            && (!params["name"]
                .as_str()
                .is_some_and(|s| !s.is_empty() && s.len() <= MAX_TOOL_NAME_LEN)
                || params.get("arguments").is_some_and(|a| !a.is_object()))
        {
            return Err(err(ProtocolError::invalid_params(
                "Expected a tool name and optional arguments object",
            )));
        }
        if self.era == Era::Unselected {
            let Some(options) = &self.routing else {
                return Err(err(invalid("Stateless MCP requires a session router")));
            };
            let strict = !options.autostart || crate::client::is_fixed_socket(options);
            self.tools = Arc::new(self.registry.addressed(strict));
            let guide = if strict {
                sessions::ATTACH_GUIDE
            } else {
                sessions::GUIDE
            };
            self.instructions = format!("{guide}\n\n{}", self.instructions);
            self.era = Era::Modern;
            self.protocol_version = STATELESS_VERSION.into();
        }
        Ok(true)
    }

    fn dispatch(&mut self, method: &str, params: Value) -> Result<Value, ProtocolError> {
        if !self.stateless() {
            if self.era == Era::Unselected
                && !matches!(method, "initialize" | "ping" | "tools/list")
            {
                return Err(ProtocolError::invalid_params("Initialize legacy MCP first"));
            }
            return self.dispatch_method(method, params);
        }
        let mut result = match method {
            "server/discover" => json!({
                "supportedVersions": supported_versions(),
                "capabilities": {"tools": {}},
                "_meta": {"io.modelcontextprotocol/serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION}},
                "instructions": if self.compact { crate::compact::COMPACT_INSTRUCTIONS } else { self.instructions.as_str() },
            }),
            "initialize" => {
                return Err(ProtocolError::new(
                    INVALID_REQUEST,
                    "Already serving stateless MCP",
                ));
            }
            _ => self.dispatch_method(method, params)?,
        };
        result["resultType"] = json!("complete");
        if matches!(method, "server/discover" | "tools/list") {
            result["ttlMs"] = json!(0);
            result["cacheScope"] = json!("private");
        }
        Ok(result)
    }

    fn stateless(&self) -> bool {
        self.era == Era::Modern
    }

    fn dispatch_method(&mut self, method: &str, params: Value) -> Result<Value, ProtocolError> {
        match method {
            "initialize" => self.initialize(params),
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
        self.era = Era::Legacy;
        // Selection can change without a new handshake. Return it through
        // ba_session_use({}), not in the cacheable instructions.
        Ok(json!({
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": false}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": if self.compact { crate::compact::COMPACT_INSTRUCTIONS } else { self.instructions.as_str() },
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
        if self.compact {
            return Ok(json!({"tools": crate::compact::definitions()}));
        }
        let mut tools = self.tools.definitions();
        if !self.stateless() && self.sessions.is_some() {
            tools.push(session_tool_definition());
        }
        if self.routing.is_some() {
            tools.push(sessions::list_definition(self.stateless()));
        }
        if self.tasks.is_some() {
            tools.extend(task_tool_definitions());
        }
        if self.edit.is_some() {
            tools.push(crate::edit::definition());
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

        let args = object.get("arguments");
        if let Some(arguments) = args
            && !arguments.is_object()
        {
            return Err(ProtocolError::invalid_params("Expected arguments object"));
        }
        if let Some(definition) = self.local_definition(name) {
            let mut schema = definition["params_schema"].clone();
            schema["additionalProperties"] = json!(false);
            if let Some(args) = args
                && args.get("session").is_some()
            {
                let hint = if name == "wait" {
                    "Use job:\"shot04:<job_id>\" for an event, or job_wait for the result."
                } else {
                    "Omit session."
                };
                return Ok(tool_error_result(
                    &ClientError::new(
                        "VALIDATION_ERROR",
                        format!("{name} has no session parameter. {hint}"),
                    ),
                    Some(name),
                ));
            }
            if let Err(e) = ba_spec::check(name, args.unwrap_or(&json!({})), &schema) {
                return Ok(tool_error_result(
                    &ClientError::new("VALIDATION_ERROR", e.message)
                        .with_hint(e.hint)
                        .with_details(e.details),
                    Some(name),
                ));
            }
        }
        if crate::compact::is_compact_tool(name) {
            let rt = self.compact_runtime_dir.clone().or_else(|| self.routing.as_ref().and_then(|r| r.runtime_dir.clone()));
            let cur = self.sessions.as_ref().map(|s| s.current.clone());
            return Ok(crate::compact::call(name, args, &self.exec, rt.as_deref(), cur.as_deref()));
        }
        if name == sessions::LIST
            && let Some(options) = &self.routing
        {
            return Ok(match sessions::list(options) {
                Ok(value) => tool_text(&value),
                Err(error) => tool_error_result(&error, Some(name)),
            });
        }
        if name == DESCRIBE_TOOL {
            return Ok(self.describe(object.get("arguments")));
        }
        if name == SESSION_TOOL && !self.stateless() && self.sessions.is_some() {
            return Ok(self.use_session(object.get("arguments")));
        }
        if self.tasks.is_some() && TASK_TOOLS.contains(&name) {
            let token = object
                .get("_meta")
                .and_then(|meta| meta.get("progressToken"))
                .filter(|token| valid_request_id(token))
                .cloned();
            return Ok(self.call_task(name, object.get("arguments"), token));
        }
        // The edit tool is local and session-less: it never reaches a daemon, in either era.
        if name == crate::edit::TOOL
            && let Some(project) = &self.edit
        {
            let arguments = args.cloned().unwrap_or_else(|| json!({}));
            return Ok(crate::edit::call(project, &arguments));
        }
        // Compatibility spellings for Code Mode clients. The advertised
        // script_run stays unchanged. ba_exec only accepts the unlisted
        // commands; it cannot bypass another tool's routing policy.
        let name = if name == "ba_script" {
            "script_run"
        } else {
            name
        };
        let (spec, mut arguments) = if name == "ba_exec" {
            let envelope = args
                .and_then(Value::as_object)
                .ok_or_else(|| ProtocolError::invalid_params("Expected {command, params}"))?;
            if envelope
                .keys()
                .any(|k| !matches!(k.as_str(), "command" | "params" | "session"))
            {
                return Err(ProtocolError::invalid_params(
                    "Expected command, params and optional session",
                ));
            }
            let command = envelope
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let spec = unlisted_spec(command).ok_or_else(|| {
                ProtocolError::invalid_params(
                    "Expected mesh.sculpt_strokes, texture.project, texture.extract, texture.delight, image.stats, image.diff, export.glb, scene.lint, spatial.clearance or spatial.section",
                )
            })?;
            let mut params = envelope
                .get("params")
                .and_then(Value::as_object)
                .cloned()
                .ok_or_else(|| ProtocolError::invalid_params("ba_exec requires a params object"))?;
            if params.contains_key("session") {
                return Err(ProtocolError::invalid_params(
                    "Pass session beside command and params",
                ));
            }
            if !self.stateless() && envelope.contains_key("session") {
                return Err(ProtocolError::invalid_params(
                    "Legacy ba_exec uses the selected session; omit session",
                ));
            }
            if let Some(session) = envelope.get("session") {
                params.insert("session".into(), session.clone());
            }
            (spec, Value::Object(params))
        } else {
            let entry = self.registry.resolve(name).ok_or_else(|| {
                let error = self.unknown_command(name);
                ProtocolError::invalid_params(format!("Unknown tool: {name}"))
                    .with_data(error_value(&error, None))
            })?;
            (
                entry.spec.clone(),
                args.cloned().unwrap_or_else(|| json!({})),
            )
        };
        let command = spec.name.clone();
        if command == "session.open"
            && let Some(root) = &self.edit
            && let Some(id) = arguments["path"].as_str()
            && !id.contains(['/', '\\', ':'])
            && !matches!(id, "" | "." | "..")
        {
            arguments["path"] = json!(root.join(id));
        }
        let blood_cli = command == "script.run_blood"
            && !(arguments.get("plugin").is_some()
                && arguments.get("code").is_none()
                && arguments.get("path").is_none());
        if blood_cli {
            return Ok(self.call_script_run_blood_via_cli(&spec, &arguments));
        }
        let blood_base =
            (command == "script.run_blood").then(|| blood_preview_base(&arguments));
        if self.stateless() {
            let original = &spec;
            let options = self.routing.as_ref().expect("modern router");
            let token = object["_meta"].get("progressToken");
            let mut progress = progress_forwarder(token, self.progress.as_mut());
            let target = arguments["session"].as_str().map(str::to_owned);
            let outcome = sessions::call(
                options,
                original,
                arguments,
                &object["_meta"],
                self.cancel.clone(),
                &mut progress,
            );
            return Ok(match outcome {
                Ok(mut reply) => {
                    // Fold it in before making both structuredContent and its text copy.
                    if ba_spec::specs::PHASE_COMMANDS.contains(&command.as_str())
                        && let Some(ms) = reply.value["queue_wait_ms"].as_f64()
                    {
                        reply.value["queue_wait_ms"] = json!(
                            (ms * 1000.0 + self.queue_wait.as_secs_f64() * 1e6).round() / 1000.0
                        );
                    }
                    if command == "script.run_blood" {
                        populate_blood_previews(
                            &mut reply.value,
                            blood_base.as_deref().unwrap_or_else(|| Path::new(".")),
                        );
                    }
                    let mut tool =
                        crate::result::modern_result(original, &reply.value, &reply.session);
                    attach_daemon_stale_notice(
                        &mut tool,
                        reply.build.as_deref(),
                        env!("BA_BUILD_COMMIT"),
                        &reply.session,
                    );
                    tool
                }
                Err(error) => match target.as_deref() {
                    Some(session) => crate::result::modern_error(&error, &command, session),
                    None => tool_error_result(&error, Some(&command)),
                },
            });
        }
        let client = self.client.as_mut().expect("legacy client");
        let job_id = arguments
            .get("job_id")
            .and_then(Value::as_str)
            .map(str::to_string);
        let token = object
            .get("_meta")
            .and_then(|meta| meta.get("progressToken"));
        let outcome = client.call_streaming(
            &command,
            arguments,
            &mut progress_forwarder(token, self.progress.as_mut()),
        );
        match outcome {
            Ok(mut result) => {
                let build = client.daemon_build();
                let session = self.current_session();
                if command == "script.run_blood" {
                    populate_blood_previews(
                        &mut result,
                        blood_base.as_deref().unwrap_or_else(|| Path::new(".")),
                    );
                }
                let mut tool = format_tool_result(&spec, &result, !self.stateless());
                attach_daemon_stale_notice(
                    &mut tool,
                    build.as_deref(),
                    env!("BA_BUILD_COMMIT"),
                    session,
                );
                Ok(tool)
            }
            Err(error) => {
                let error = self.job_elsewhere(&spec.name, job_id, error);
                Ok(tool_error_result(&error, Some(&spec.name)))
            }
        }
    }

    fn call_script_run_blood_via_cli(&self, spec: &CommandSpec, arguments: &Value) -> Value {
        let stateless = self.stateless();
        let session_arg = arguments.get("session").and_then(Value::as_str);
        let error_response = |error: ClientError| -> Value {
            if stateless {
                crate::result::modern_error(&error, &spec.name, session_arg.unwrap_or(""))
            } else {
                tool_error_result(&error, Some(&spec.name))
            }
        };
        let session = if stateless {
            let Some(session) = session_arg.filter(|s| !s.is_empty()) else {
                let error = ClientError::new(
                    "VALIDATION_ERROR",
                    "script_run_blood needs session. Pass the id from session_open/session_reset or call session_list.",
                )
                .with_hint(
                    "Call session_list to reconnect. Use session_open or session_reset only to start over.",
                );
                return crate::result::modern_error(&error, &spec.name, "");
            };
            session.to_owned()
        } else {
            session_arg
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .or_else(|| self.sessions.as_ref().map(|s| s.current.clone()))
                .unwrap_or_default()
        };
        if !session.is_empty()
            && let Err(error) = crate::tools::check_session_name(&session)
        {
            return error_response(error);
        }

        let params = blood_params(arguments);
        let has_code = params.get("code").is_some();
        let has_path = params.get("path").is_some();
        let has_plugin = params.get("plugin").is_some();
        if has_code && has_path {
            return error_response(
                ClientError::new(
                    "VALIDATION_ERROR",
                    "script.run_blood accepts either code or path, not both.",
                )
                .with_hint("Pass code (source) or path (a .blood file), not both."),
            );
        }
        if has_plugin && (has_code || has_path) {
            return error_response(
                ClientError::new(
                    "VALIDATION_ERROR",
                    "script.run_blood accepts plugin or code/path, not both.",
                )
                .with_hint(
                    "Supply either plugin (pre-compiled cache path) or code/path (compiled by MCP).",
                ),
            );
        }
        if !has_code && !has_path {
            return error_response(
                ClientError::new(
                    "VALIDATION_ERROR",
                    "script.run_blood requires one of code, path or plugin.",
                )
                .with_hint(
                    "Pass Blood source in code, a .blood file in path, or a pre-compiled cache path in plugin.",
                ),
            );
        }
        if let Err(invalid) = ba_spec::check(&spec.name, &params, &spec.params_schema) {
            let error = ClientError::new(ErrorCode::ValidationError.as_str(), invalid.message)
                .with_hint(invalid.hint)
                .with_details(invalid.details);
            return error_response(error);
        }

        let code = params.get("code").and_then(Value::as_str);
        let path = params.get("path").and_then(Value::as_str);
        let mut cli: Vec<String> = Vec::new();
        let runtime = self
            .routing
            .as_ref()
            .and_then(|r| r.runtime_dir.as_deref())
            .or(self.compact_runtime_dir.as_deref());
        if let Some(rt) = runtime {
            cli.push("--runtime-dir".into());
            cli.push(rt.display().to_string());
        }
        if !session.is_empty() {
            cli.push("--session".into());
            cli.push(session.clone());
        }
        cli.push("run".into());
        cli.push("--blood".into());
        if let Some(path) = path {
            cli.push(path.to_owned());
        } else {
            cli.push("-".into());
        }
        if let Some(inputs) = params.get("inputs").and_then(Value::as_array) {
            for input in inputs.iter().filter_map(Value::as_str) {
                cli.push("--in".into());
                cli.push(input.to_owned());
            }
        }
        if let Some(root) = params
            .get("root")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            cli.push("--root".into());
            cli.push(root.to_owned());
        }
        let post = params.get("post_render").and_then(Value::as_object);
        let post_views = post.and_then(|p| p.get("views")).and_then(Value::as_object);
        let post_still = post.and_then(|p| p.get("still")).and_then(Value::as_object);
        let post_seq = post
            .and_then(|p| p.get("sequence"))
            .and_then(Value::as_object);
        let dims = |obj: Option<&Map<String, Value>>| -> Option<String> {
            let obj = obj?;
            let width = obj.get("width").and_then(Value::as_u64)?;
            let height = obj.get("height").and_then(Value::as_u64)?;
            Some(format!("{width}x{height}"))
        };
        let render = params
            .get("render")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                post_views
                    .and_then(|v| v.get("path"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .or_else(|| {
                post_still
                    .and_then(|s| s.get("path"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            });
        if let Some(render) = render {
            cli.push("--render".into());
            cli.push(render);
        }
        let views = params
            .get("views")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                post_views
                    .and_then(|v| v.get("preset"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            });
        if let Some(views) = views {
            cli.push("--views".into());
            cli.push(views);
        }
        let size = params
            .get("size")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| dims(post_views))
            .or_else(|| dims(post_still));
        if let Some(size) = size {
            cli.push("--size".into());
            cli.push(size);
        }
        let spp = params
            .get("spp")
            .and_then(Value::as_u64)
            .or_else(|| {
                post_views
                    .and_then(|v| v.get("samples"))
                    .and_then(Value::as_u64)
            })
            .or_else(|| {
                post_still
                    .and_then(|s| s.get("samples"))
                    .and_then(Value::as_u64)
            });
        if let Some(spp) = spp {
            cli.push("--spp".into());
            cli.push(spp.to_string());
        }
        let device = params
            .get("device")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                post.and_then(|p| p.get("device"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            });
        if let Some(device) = device {
            cli.push("--device".into());
            cli.push(device);
        }
        if params.get("denoise").and_then(Value::as_bool) == Some(false) {
            cli.push("--no-denoise".into());
        }
        if params.get("include_qa").and_then(Value::as_bool) == Some(false) {
            cli.push("--no-qa".into());
        }
        if let Some(seq) = post_seq {
            if let Some(out_dir) = seq
                .get("out_dir")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                cli.push("--out-dir".into());
                cli.push(out_dir.to_owned());
            }
            if let Some(frames) = seq.get("frames").and_then(Value::as_u64) {
                cli.push("--frames".into());
                cli.push(frames.to_string());
            }
            if let (Some(width), Some(height)) = (
                seq.get("width").and_then(Value::as_u64),
                seq.get("height").and_then(Value::as_u64),
            ) {
                cli.push("--frame-size".into());
                cli.push(format!("{width}x{height}"));
            }
            if let Some(samples) = seq.get("samples").and_then(Value::as_u64) {
                cli.push("--frame-spp".into());
                cli.push(samples.to_string());
            }
        }
        let exec_cwd = params
            .get("cwd")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                params
                    .get("root")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
            })
            .map(PathBuf::from);
        let base = blood_preview_base(&params);
        let exec = &self.exec;
        let out = match exec(&cli, code, exec_cwd.as_deref()) {
            Ok(out) => out,
            Err(error) => return error_response(ClientError::new("EXEC_ERROR", error)),
        };
        if out.exit != 0 {
            return error_response(blood_cli_error(&out));
        }
        let stdout = out.stdout.trim();
        let mut value = match serde_json::from_str::<Value>(stdout) {
            Ok(value) => normalize_blood_result(value),
            Err(error) => {
                let message = if stdout.is_empty() {
                    format!("ba run --blood produced no JSON output: {error}")
                } else {
                    format!(
                        "ba run --blood produced invalid JSON output ({error}): {}",
                        &stdout[..stdout.len().min(512)]
                    )
                };
                return error_response(ClientError::new("EXEC_ERROR", message));
            }
        };
        populate_blood_previews(&mut value, &base);
        if stateless {
            crate::result::modern_result(spec, &value, &session)
        } else {
            format_tool_result(spec, &value, !self.stateless())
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

    /// One of [`TASK_TOOLS`]. A blocking wait with a progressToken notifies at once and then every
    /// [`PROGRESS_EVERY`], as a daemon command's keepalives do.
    fn call_task(&mut self, name: &str, arguments: Option<&Value>, token: Option<Value>) -> Value {
        let Some((root, config)) = &self.tasks else {
            return tool_error_result(&self.unknown_command(name), None);
        };
        let args = arguments.cloned().unwrap_or_else(|| json!({}));
        let store = ba_supervisor::tasks::Store::new(root);
        let outcome = match name {
            "task" => store.task(&args),
            "put" if args.get("recipe").is_some() => {
                let params = json!({"producer":true});
                let info = if self.stateless() {
                    let Some(id) = args["producer"].as_str() else {
                        return tool_error_result(
                            &ClientError::new(
                                "VALIDATION_ERROR",
                                "put with recipe requires the producer session id",
                            ),
                            Some(name),
                        );
                    };
                    let mut options = self.routing.as_ref().expect("modern router").clone();
                    options.session_id = id.into();
                    options.autostart = false;
                    sessions::logical_call(options, "session.info", params, None)
                } else {
                    self.client
                        .as_mut()
                        .expect("legacy client")
                        .call("session.info", params)
                };
                let info = match info {
                    Ok(info) => info,
                    Err(e) => return tool_error_result(&e, Some(name)),
                };
                if let Some(expected) = args.get("producer")
                    && expected != &info["session_id"]
                {
                    return tool_error_result(
                        &ClientError::new(
                            "VALIDATION_ERROR",
                            "Select the producer session before using its recipe",
                        ),
                        Some(name),
                    );
                }
                ba_supervisor::tasks::Producer::from_info(&info)
                    .and_then(|producer| store.put(&args, Some(&producer)))
            }
            "put" => store.put(&args, None),
            "wait" => {
                let mut sequence = 0u64;
                let mut last: Option<Instant> = None;
                let mut sink = self.progress.as_mut().zip(token);
                store.wait_cancellable(
                    &args,
                    &mut || {
                        let Some((sink, token)) = sink.as_mut() else {
                            return;
                        };
                        if last.is_some_and(|at| at.elapsed() < PROGRESS_EVERY) {
                            return;
                        }
                        last = Some(Instant::now());
                        sequence += 1;
                        sink(progress_notification(
                            token,
                            sequence,
                            &ba_protocol::keepalive(),
                        ));
                    },
                    &|| self.cancel.cancelled(),
                )
            }
            // MCP clients see unique prefixes of public farm worker IDs, never full ones.
            #[cfg(feature = "farm")]
            _ => ba_supervisor::tasks::status_with(root, config, false),
            #[cfg(not(feature = "farm"))]
            _ => ba_supervisor::tasks::status(root, config),
        };
        match outcome {
            Ok(value) => {
                let text = serde_json::to_string(&value).unwrap_or_else(|_| "null".into());
                json!({"content": [{"type": "text", "text": text}], "structuredContent": value, "isError": false})
            }
            Err(error) => {
                let mut client = ClientError::new(error.code.as_str(), error.message);
                client.fix_hint = error.fix_hint;
                client.details = error.details;
                tool_error_result(&client, Some(name))
            }
        }
    }

    /// [`SESSION_TOOL`]: report or switch the session this server drives.
    fn use_session(&mut self, arguments: Option<&Value>) -> Value {
        let Some(sessions) = self.sessions.as_mut() else {
            return tool_error_result(&self.unknown_command(SESSION_TOOL), None);
        };
        let selected = arguments
            .and_then(|args| args.get("name"))
            .and_then(Value::as_str);
        if let Some(options) = self
            .routing
            .as_ref()
            .filter(|o| crate::client::is_fixed_socket(o))
        {
            return match crate::client::fixed_identity(options) {
                Ok(actual) if selected.is_none_or(|name| name == actual) => {
                    tool_text(&json!({"session":actual}))
                }
                Ok(actual) => tool_error_result(
                    &ClientError::new(
                        "INVALID_STATE",
                        format!(
                            "Fixed socket serves '{actual}', not '{}'.",
                            selected.unwrap_or_default()
                        ),
                    ),
                    None,
                ),
                Err(e) => tool_error_result(&e, None),
            };
        }
        let Some(name) = selected else {
            return tool_text(&json!({"session":sessions.current}));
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
            let parked = self.client.replace(next).expect("legacy client");
            sessions.parked.insert(previous.clone(), parked);
            sessions.current = name.to_string();
        }
        tool_text(&json!({"session": name, "previous": previous}))
    }

    fn local_definition(&self, name: &str) -> Option<Value> {
        match name {
            crate::edit::TOOL if self.edit.is_some() => Some(crate::edit::describe_definition()),
            SESSION_TOOL if self.stateless() || self.sessions.is_none() => None,
            sessions::LIST if self.routing.is_none() => None,
            _ if self.tasks.is_some() && TASK_TOOLS.contains(&name) => {
                crate::tools::task_tool_describe(name)
            }
            _ => server_tool_describe(name, self.stateless()),
        }
    }

    /// Answer [`DESCRIBE_TOOL`] from the registry, without the daemon.
    fn describe(&self, arguments: Option<&Value>) -> Value {
        if arguments.and_then(|arguments| arguments.get("errors")) == Some(&Value::Bool(true)) {
            return tool_text(&error_catalog());
        }
        let query_arg = arguments
            .and_then(|a| a.get("query"))
            .filter(|v| !v.is_null());
        if let Some(topic) = arguments.and_then(|a| a.get("topic")) {
            // Dispatch extensions topic locally before normal guide selection:
            // - no query -> static usage text only (zero disk scan)
            // - with query -> offline inverted-index ranked search (top 3, <=512B/card, <=2KiB)
            if topic == "extensions" {
                if let Some(raw_q) = query_arg {
                    let Some(q) = raw_q.as_str() else {
                        let error = ClientError::new("VALIDATION_ERROR", "query must be a string")
                            .with_hint(r#"Pass query as a search string, e.g. {"topic":"extensions","query":"walk"}."#);
                        return tool_error_result(&error, Some(DESCRIBE_TOOL));
                    };
                    return self.describe_extensions_search(q);
                }
                if let Some((name, guide)) =
                    crate::tools::guide_sections().find(|(name, _)| *name == "extensions")
                {
                    return tool_text(&json!({"topic": name, "guide": guide}));
                }
            }
            if query_arg.is_some() {
                let error = ClientError::new(
                    "VALIDATION_ERROR",
                    r#"query is only supported with topic:"extensions""#,
                )
                .with_hint(r#"Pass {"topic":"extensions","query":"<terms>"}."#);
                return tool_error_result(&error, Some(DESCRIBE_TOOL));
            }
            if let Some((name, guide)) =
                crate::tools::guide_sections().find(|(name, _)| topic == name)
            {
                return tool_text(&json!({"topic": name, "guide": guide}));
            }
            let error = ClientError::new("VALIDATION_ERROR", "Unknown guide topic")
                .with_hint("Choose a topic from ba_describe's input schema.");
            return tool_error_result(&error, None);
        }
        if query_arg.is_some() {
            let error =
                ClientError::new("VALIDATION_ERROR", r#"query requires topic:"extensions""#)
                    .with_hint(r#"Pass {"topic":"extensions","query":"<terms>"}."#);
            return tool_error_result(&error, Some(DESCRIBE_TOOL));
        }
        let command = arguments
            .and_then(|arguments| arguments.get("command"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        let full =
            arguments.and_then(|arguments| arguments.get("full")) == Some(&Value::Bool(true));
        // The opt-in edit tool's specifics live in the editor: ask it for help on demand,
        // never at startup, so an unused binding costs no work.
        if let Some(project) = &self.edit
            && command.strip_prefix("ba_").unwrap_or(command) == crate::edit::TOOL
        {
            return match crate::edit::describe(project, full) {
                Ok(value) => tool_text(&value),
                Err(message) => {
                    tool_error_result(&crate::edit::failure(&message), Some(crate::edit::TOOL))
                }
            };
        }
        // Optional deep help for one selected extension operation (hit.module = "ext:<32hex>").
        if command.starts_with("ext:") {
            return self.describe_extension_selector(command, full);
        }
        let more = |name: &str| {
            format!("More: {DESCRIBE_TOOL} {{\"command\": \"{name}\", \"full\": true}}")
        };
        // Command (x.y) or tool (x_y) names, the server's own tools, script.run's functions
        // (bulk.*), and names with a client's "ba_" server prefix (ba_scene_inspect).
        let lookup = |name: &str| {
            let name = if name == "ba_script" {
                "script_run"
            } else {
                name
            };
            if let Some(mut spec) = unlisted_spec(name) {
                // Describe what tools/call actually accepts, not an unlisted
                // dedicated tool. Address the envelope, never its inner params.
                for example in &mut spec.examples {
                    example.params = json!({"command":name,"params":example.params});
                }
                spec.params_schema = json!({"type":"object","required":["command","params"],"additionalProperties":false,"properties":{"command":{"type":"string","enum":[name]},"params":spec.params_schema}});
                if self.stateless() {
                    crate::tools::address(&mut spec, false)
                }
                let mut value = if full {
                    describe_value(&spec)
                } else {
                    ba_spec::describe::short_value(&spec, &more(name))
                };
                value["mcp_name"] = json!("ba_exec");
                value["via_exec"] = json!(true);
                if !full && let Some(signature) = value["signature"].as_str() {
                    value["signature"] = json!(signature.replacen(name, "ba_exec", 1));
                }
                return Some(value);
            }
            self.tools
                .resolve(name)
                .map(|entry| {
                    if full {
                        describe_value(&entry.spec)
                    } else {
                        ba_spec::describe::short_value(&entry.spec, &more(&entry.spec.name))
                    }
                })
                .or_else(|| {
                    let tool = name.replace('.', "_");
                    self.local_definition(&tool)
                })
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

    fn describe_extensions_search(&self, query: &str) -> Value {
        let reply = ba_ext::Registry::new(self.extensions_project.clone(), &Value::Null)
            .and_then(|r| r.search(query, ba_ext::MAX_SEARCH_LIMIT));
        match reply {
            Ok(found) => {
                let value = serde_json::to_value(&found).unwrap_or_else(|_| json!({}));
                tool_text(&value)
            }
            Err(err) => tool_error_result(&ext_error_to_client(&err), Some(DESCRIBE_TOOL)),
        }
    }

    fn describe_extension_selector(&self, selector: &str, full: bool) -> Value {
        let outcome = ba_ext::Registry::new(self.extensions_project.clone(), &Value::Null)
            .and_then(|r| r.describe(selector, None, full));
        match outcome {
            Ok(value) => tool_text(&value),
            Err(err) => tool_error_result(&ext_error_to_client(&err), Some(DESCRIBE_TOOL)),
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

fn blood_params(arguments: &Value) -> Value {
    let mut params = match arguments {
        Value::Object(_) => arguments.clone(),
        _ => json!({}),
    };
    if let Some(obj) = params.as_object_mut() {
        obj.remove("session");
    }
    params
}

fn blood_preview_base(arguments: &Value) -> PathBuf {
    let server_cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let cwd = arguments
        .get("cwd")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .map(|p| if p.is_absolute() { p } else { server_cwd.join(p) })
        .unwrap_or_else(|| server_cwd.clone());
    arguments
        .get("root")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .map(|p| if p.is_absolute() { p } else { cwd.join(p) })
        .unwrap_or(cwd)
}

fn resolve_preview_path(raw: &str, base: &Path) -> String {
    if raw.starts_with("//") {
        return raw.to_owned();
    }
    let expanded = ba_protocol::platform::expand_home(raw);
    if expanded.is_absolute() {
        expanded.display().to_string()
    } else {
        base.join(expanded).display().to_string()
    }
}

fn populate_blood_previews(value: &mut Value, base: &Path) {
    let Some(obj) = value.as_object_mut() else {
        return;
    };
    let mut paths: Vec<String> = Vec::new();
    if let Some(existing) = obj.get("previews").and_then(Value::as_array) {
        for path in existing.iter().filter_map(Value::as_str) {
            let resolved = resolve_preview_path(path, base);
            if !paths.contains(&resolved) {
                paths.push(resolved);
            }
        }
    }
    let mut candidates: Vec<String> = Vec::new();
    if let Some(artifacts) = obj.get("artifacts") {
        for pointer in ["/render/path", "/contact_sheet/path"] {
            if let Some(path) = artifacts.pointer(pointer).and_then(Value::as_str) {
                candidates.push(path.to_owned());
            }
        }
        if let Some(files) = artifacts.pointer("/sequence/files").and_then(Value::as_array) {
            candidates.extend(files.iter().filter_map(Value::as_str).map(str::to_owned));
        }
    }

    for raw in candidates {
        let resolved = resolve_preview_path(&raw, base);
        if !paths.contains(&resolved) {
            paths.push(resolved);
        }
    }
    if !paths.is_empty() {
        obj.insert(
            "previews".into(),
            Value::Array(paths.into_iter().map(Value::String).collect()),
        );
    }
}

fn normalize_blood_result(raw: Value) -> Value {
    let mut out = match raw {
        Value::Object(_) => raw,
        other => json!({"ok": true, "result": other}),
    };
    let Some(obj) = out.as_object_mut() else {
        return out;
    };
    let top = Value::Object(obj.clone());
    let blood = top.get("blood").cloned().unwrap_or(Value::Null);
    let elapsed = top.get("elapsed_ms").cloned().unwrap_or(Value::Null);
    let num = |value: &Value, key: &str| value.get(key).and_then(Value::as_f64);
    let dlopen = top
        .get("dlopen_exec_ms")
        .and_then(Value::as_f64)
        .or_else(|| num(&blood, "dlopen_exec_ms"))
        .or_else(|| num(&elapsed, "script"));
    let sync = top
        .get("sync_ms")
        .and_then(Value::as_f64)
        .or_else(|| num(&blood, "sync_ms"))
        .or_else(|| num(&elapsed, "sync"));
    let flush = top
        .get("flush_ms")
        .and_then(Value::as_f64)
        .or(sync);
    let render = top
        .get("render_ms")
        .and_then(Value::as_f64)
        .or_else(|| num(&elapsed, "render"));
    let worker_render = top.get("worker_render_ms").and_then(Value::as_f64);
    let compile = top
        .get("compile_ms")
        .and_then(Value::as_f64)
        .or_else(|| num(&blood, "compile_ms"))
        .or_else(|| num(&elapsed, "compile"));
    let cache_hit = top
        .get("cache_hit")
        .and_then(Value::as_bool)
        .or_else(|| blood.get("cache_hit").and_then(Value::as_bool));
    let worker_pid = top
        .get("worker_pid")
        .cloned()
        .or_else(|| blood.get("worker_pid").cloned());
    let backend = top
        .get("backend")
        .and_then(Value::as_str)
        .or_else(|| blood.get("backend").and_then(Value::as_str))
        .map(str::to_owned);
    let ok = top.get("ok").and_then(Value::as_bool).unwrap_or(true);
    obj.insert("ok".into(), json!(ok));
    if let Some(backend) = backend {
        obj.insert("backend".into(), json!(backend));
    }
    if let Some(value) = dlopen {
        obj.insert("dlopen_exec_ms".into(), json!(value));
    }
    if let Some(value) = sync {
        obj.insert("sync_ms".into(), json!(value));
    }
    if let Some(value) = flush {
        obj.insert("flush_ms".into(), json!(value));
    }
    if let Some(value) = render {
        obj.insert("render_ms".into(), json!(value));
    }
    if let Some(value) = worker_render {
        obj.insert("worker_render_ms".into(), json!(value));
    }
    if let Some(value) = worker_pid {
        obj.insert("worker_pid".into(), value);
    }
    if let Some(value) = compile {
        obj.insert("compile_ms".into(), json!(value));
    }
    if let Some(value) = cache_hit {
        obj.insert("cache_hit".into(), json!(value));
    }
    if !obj.get("artifacts").is_some_and(Value::is_object) {
        obj.insert("artifacts".into(), json!({}));
    }
    out
}

fn blood_cli_error(out: &crate::compact::CliOutput) -> ClientError {
    let raw = if !out.stderr.trim().is_empty() {
        out.stderr.trim()
    } else {
        out.stdout.trim()
    };
    if let Ok(value) = serde_json::from_str::<Value>(raw)
        && let Some(error) = value.get("error")
    {
        let code = error
            .get("code")
            .and_then(Value::as_str)
            .unwrap_or("EXEC_ERROR");
        let message = error.get("message").and_then(Value::as_str).unwrap_or(raw);
        let mut client = ClientError::new(code, message);
        if let Some(hint) = error.get("fix_hint").and_then(Value::as_str) {
            client = client.with_hint(hint);
        }
        if let Some(details) = error.get("details") {
            client = client.with_details(details.clone());
        }
        return client;
    }
    let message = if raw.is_empty() {
        format!("ba run --blood exited with status {}", out.exit)
    } else {
        raw.to_owned()
    };
    ClientError::new("EXEC_ERROR", message)
}

fn ext_error_to_client(err: &ba_ext::ExtError) -> ClientError {
    let mut client = ClientError::new(err.code.as_str(), err.message.clone())
        .with_details(err.details_with_code());
    if let Some(ref hint) = err.fix_hint {
        client = client.with_hint(hint.clone());
    }
    client
}

fn progress_forwarder<'a>(
    token: Option<&'a Value>,
    mut sink: Option<&'a mut ProgressSink>,
) -> impl FnMut(Value) + 'a {
    let mut sequence = 0u64;
    let mut last: Option<Instant> = None;
    move |frame| {
        let (Some(token), Some(sink)) = (token, sink.as_mut()) else {
            return;
        };
        if frame.get("keepalive").is_some() && last.is_some_and(|t| t.elapsed() < PROGRESS_EVERY) {
            return;
        }
        last = Some(Instant::now());
        sequence += 1;
        sink(progress_notification(token, sequence, &frame));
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
