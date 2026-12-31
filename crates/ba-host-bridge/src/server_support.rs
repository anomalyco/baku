//! Stateless server-side protocol, admission, and work-kind helpers moved out
//! of the retired daemon server.

use ba_commands::Admitted;
use ba_commands::HandlerRegistry;
use ba_protocol::{CommandError, ErrorCode, PROTOCOL_VERSION, Request};
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::sync::OnceLock;

pub(crate) use crate::bku2_ext;
pub(crate) use crate::bku2_session;

pub(crate) enum Work {
    Command(Admitted),
    Panel(Admitted),
    Invoke(Admitted),
    #[allow(dead_code)]
    SetFrame(i32),
    #[cfg(feature = "farm")]
    #[allow(dead_code)]
    FarmPreflight(Admitted, bool, bool, Vec<String>),
}

pub(crate) mod session_rpc {
    const ANIM_EDIT_OPS: [&str; 5] = [
        "anim.keys.set",
        "anim.keys.delete",
        "anim.track.add",
        "anim.clip.set_length",
        "anim.clip.set_loop",
    ];

    pub(crate) const BKU2_ANIM_EDIT_OPS: [&str; 5] = ANIM_EDIT_OPS;
}

pub(crate) fn protocol_error(client: u32) -> CommandError {
    let theirs = match client {
        0 => "none (a client from before protocol versions, ba 0.4.0 or older)".to_string(),
        version => version.to_string(),
    };
    let restart = if client > PROTOCOL_VERSION {
        "The daemon is the older one: restart the session (ba daemon restart --session NAME)."
    } else {
        "Restart your ba CLI / MCP server so it runs the same ba as this daemon."
    };
    CommandError::new(
        ErrorCode::InvalidState,
        format!(
            "ba protocol mismatch: this daemon (build {}) speaks protocol {PROTOCOL_VERSION}, the request carried protocol {theirs}; the command did not run. {restart}",
            build()
        ),
    )
    .with_hint(restart)
    .with_details(json!({
        "daemon_build": build(),
        "daemon_protocol": PROTOCOL_VERSION,
        "client_protocol": client,
    }))
}

/// The answer to a request a stopping daemon will not run.
pub(crate) fn stopping_error() -> CommandError {
    CommandError::new(
        ErrorCode::SessionStopping,
        "the session's daemon is shutting down; the command did not run",
    )
}

/// Commands that replace the whole scene.
const SCENE_REPLACING: [&str; 2] = ["session.open", "session.reset"];

/// Whether `cmd` discards the scene it would run on.
pub(crate) fn replaces_scene(cmd: &str) -> bool {
    SCENE_REPLACING.contains(&cmd)
}

fn normalized(params: &Value) -> Value {
    if params.is_null() {
        json!({})
    } else {
        params.clone()
    }
}

/// The request's params with unambiguous strings read as their schema types
/// (`ba_spec::coerce_params`), as dispatch does for scene commands.
pub(crate) fn request_params(req: &Request) -> Value {
    let mut params = normalized(&req.params);
    if let Some(spec) = specs().get(&req.cmd) {
        ba_spec::coerce_params(&mut params, &spec.params_schema);
    }
    params
}

/// The build id stamped on every outgoing response (clients report a mismatch, never block).
pub(crate) fn build() -> &'static str {
    env!("BA_BUILD_COMMIT")
}

pub(crate) fn specs() -> &'static SpecRegistry {
    static SPECS: OnceLock<SpecRegistry> = OnceLock::new();
    SPECS.get_or_init(SpecRegistry::load_all)
}

/// The command validation of every request that goes to the actor, done as it arrives.
pub(crate) fn admit(req: &Request) -> Result<Admitted, CommandError> {
    static HANDLERS: OnceLock<HandlerRegistry> = OnceLock::new();
    HANDLERS
        .get_or_init(HandlerRegistry::new)
        .admit(&req.cmd, &req.params, specs())
}

/// Validate control-plane params against the command's spec.
pub(crate) fn validate_job_params(cmd: &str, params: &Value) -> Result<(), CommandError> {
    let Some(spec) = specs().get(cmd) else {
        return Ok(());
    };
    ba_spec::check(cmd, params, &spec.params_schema).map_err(|invalid| {
        CommandError::new(ErrorCode::ValidationError, invalid.message)
            .with_hint(invalid.hint)
            .with_details(invalid.details)
    })
}
