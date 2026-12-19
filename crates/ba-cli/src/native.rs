//! One-shot, process-local core sessions. Only an explicit fallback from
//! preflight or the draft may continue through the ordinary daemon path.
use crate::{error::CliError, output, session};
use ba_cli::args::Globals;
use ba_core::route::{self, Capabilities, Requirement, Route};
use ba_native_script::FallbackRequired;
use ba_protocol::Request;
use serde_json::{Value, json};

fn execute(g: &Globals, cmd: &str, p: &Value) -> anyhow::Result<Value> {
    let unsupported = |reason: String| FallbackRequired { reason };
    if g.socket.is_some() || g.token.is_some() || g.request_key.is_some() {
        return Err(unsupported("explicit daemon connection or keyed creation".into()).into());
    }
    let mut request = Request::new(cmd, p.clone());
    request.extensions = ba_ext::env_extensions_project().map(|p| p.display().to_string());
    let verified = match cmd {
        "session.info" | "session.ping" | "session.reset" => Some(Requirement::Lifecycle),
        "script.run" => Some(Requirement::PureScript),
        "mesh.boolean" => Some(Requirement::SampledGeometry),
        "mesh.from_buffers" => Some(Requirement::MeshStack),
        "mesh.inspect" => Some(Requirement::EvaluatedScene),
        "export.glb" => Some(Requirement::AssetWriter),
        _ => None,
    };
    if let Route::CompilerFallback { reason } =
        route::classify(&request, &Capabilities { verified })?
    {
        return Err(unsupported(format!("{cmd} requires {reason:?}")).into());
    }
    if verified.is_none()
        || (matches!(cmd, "session.info" | "session.ping")
            && p.as_object().is_some_and(|m| !m.is_empty()))
    {
        return Err(unsupported(format!("daemon command or options: {cmd}")).into());
    }
    let name = g.session_name();
    ba_supervisor::validate_session_id(&name)?;
    let dir = session::runtime_root(g)
        .join("native")
        .join(format!("session-{name}"));
    ba_native_script::execute(&dir, cmd, p)
}

pub fn dispatch(g: &Globals, cmd: &str, p: &Value) -> Option<i32> {
    let error = match execute(g, cmd, p) {
        Ok(value) => {
            output::print_json(&value, g.pretty);
            return Some(0);
        }
        Err(e) => match e.downcast_ref::<FallbackRequired>() {
            Some(f) if !g.native_strict => {
                eprintln!("ba --native: {}. Using ba-daemon.", f.reason);
                return None;
            }
            Some(f) => CliError::new("FallbackRequired", e.to_string())
                .with_details(json!({"reason":f.reason})),
            None => CliError::new(
                if cmd == "script.run" {
                    "SCRIPT_ERROR"
                } else {
                    "VALIDATION_ERROR"
                },
                format!("{e:#}"),
            ),
        },
    };
    output::print_error(&error, g.pretty);
    Some(error.exit)
}
