//! Pure-Rust MCP JSON-RPC 2.0 server over stdio.
//!
//! Exposes each listed ba-spec command as an MCP tool with a generated inputSchema,
//! forwards calls to the in-process Blender daemon over its local socket, and
//! attaches an image block for each preview in the results of commands that render.
//! With `ba mcp --edit <project>` it also lists one local, session-less `edit` tool
//! that forwards to `ba_edit`; without the flag that catalog is byte-identical.

pub mod client;
pub mod compact;
mod edit;
pub mod image;
pub mod jsonrpc;
pub mod result;
pub mod server;
mod sessions;
pub mod stdio;
pub mod tools;

pub use client::{
    BlenderClient, ClientError, RpcClient, SessionClient, SessionClientOptions, SessionTarget,
    launch_config, resolve_session_target,
};
pub use server::{
    DEFAULT_PROTOCOL_VERSION, MCP_INSTRUCTIONS, McpServer, SERVER_NAME, SERVER_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
};
pub use sessions::logical_call;
pub use stdio::{
    StdioOptions, run_mcp_stdio, run_mcp_stdio_with_extensions, run_mcp_stdio_with_options,
};
pub use tools::{ToolEntry, ToolIndex};

use ba_spec::SpecRegistry;

pub fn tool_count() -> usize {
    SpecRegistry::load_all().mcp_commands().len()
}

/// All MCP tool definitions generated from the global registry.
pub fn tool_definitions() -> Vec<serde_json::Value> {
    let registry = SpecRegistry::load_all();
    ToolIndex::from_registry(&registry)
        .expect("ba-spec registry contains duplicate or invalid MCP tool names")
        .definitions()
}
