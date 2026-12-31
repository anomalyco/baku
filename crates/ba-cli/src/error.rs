//! CLI-originated errors, shaped like protocol errors so agents can parse stdout/stderr uniformly.
//!
//! The wire `ErrorCode` enum lives in `ba-protocol`; a few CLI-only codes
//! (`CONNECTION_ERROR`, `TIMEOUT`) are emitted as plain strings because they never
//! travel over the socket.

use serde_json::{Map, Value, json};

#[derive(Debug, Clone)]
pub struct CliError {
    pub code: &'static str,
    pub message: String,
    pub fix_hint: Option<String>,
    pub details: Option<Value>,
    /// Overrides the code's own retryability (see [`complete_error_body`]).
    pub retryable: Option<bool>,
    /// Process exit status, from the code (`ba_mcp::result::exit_code`).
    pub exit: i32,
}

impl CliError {
    /// Text after ` | fix: ` in `message` becomes the hint.
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        let message = message.into();
        let (message, fix_hint) = match message.split_once(" | fix: ") {
            Some((what, fix)) => (what.to_owned(), Some(fix.to_owned())),
            None => (message, None),
        };
        Self {
            code,
            message,
            fix_hint,
            details: None,
            retryable: None,
            exit: ba_mcp::result::exit_code(code),
        }
    }

    /// Bad arguments, unknown parameters, failed local schema validation.
    pub fn validation(message: impl Into<String>) -> Self {
        Self::new("VALIDATION_ERROR", message)
    }

    /// Malformed argv / JSONL framing.
    pub fn parse(message: impl Into<String>) -> Self {
        Self::new("PARSE_ERROR", message)
    }

    pub fn unknown_command(message: impl Into<String>) -> Self {
        Self::new("UNKNOWN_COMMAND", message)
    }

    pub fn connection(message: impl Into<String>) -> Self {
        Self::new("CONNECTION_ERROR", message)
    }

    pub fn timeout(message: impl Into<String>) -> Self {
        Self::new("TIMEOUT", message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new("NOT_FOUND", message)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new("INTERNAL_ERROR", message)
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.fix_hint = Some(hint.into());
        self
    }

    pub fn with_details(mut self, details: Value) -> Self {
        self.details = Some(details);
        self
    }

    pub fn with_retryable(mut self, retryable: bool) -> Self {
        self.retryable = Some(retryable);
        self
    }

    /// Protocol-shaped `{"ok": false, "error": {...}}` body.
    pub fn to_value(&self) -> Value {
        let mut body = serde_json::Map::new();
        body.insert("code".to_string(), Value::String(self.code.to_string()));
        body.insert("message".to_string(), Value::String(self.message.clone()));
        if let Some(hint) = &self.fix_hint {
            body.insert("fix_hint".to_string(), Value::String(hint.clone()));
        }
        if let Some(details) = &self.details {
            body.insert("details".to_string(), details.clone());
        }
        if let Some(retryable) = self.retryable {
            body.insert("retryable".to_string(), Value::Bool(retryable));
        }
        complete_error_body(&mut body);
        json!({ "ok": false, "error": Value::Object(body) })
    }
}

/// Adds what a script branches on to an error body, as the MCP error object has it:
/// `retryable` (whether the same call may succeed unchanged; from the code unless already
/// set) and `params`, the failing parameter paths, when the details name them.
pub fn complete_error_body(body: &mut Map<String, Value>) {
    if body
        .get("details")
        .is_some_and(|v| v["ext_code"] == "EXT_DISABLED")
    {
        body.insert("code".into(), json!("EXT_DISABLED"));
    } else if body
        .get("details")
        .is_some_and(|v| v["blood_code"] == "BLOOD_COMPILE_ERROR")
    {
        body.insert("code".into(), json!("BLOOD_COMPILE_ERROR"));
    }
    if body.get("code").and_then(Value::as_str) == Some("BLOOD_COMPILE_ERROR") {
        if !body.get("details").is_some_and(Value::is_object) {
            body.insert("details".into(), json!({}));
        }
        if let Some(Value::Object(map)) = body.get_mut("details") {
            map.entry("blood_code".to_string())
                .or_insert_with(|| json!("BLOOD_COMPILE_ERROR"));
        }
    }
    if !body.contains_key("retryable") {
        let code = body.get("code").and_then(Value::as_str).unwrap_or("");
        let retryable = ba_mcp::result::retryable(code);
        body.insert("retryable".to_string(), Value::Bool(retryable));
    }
    if !body.contains_key("params") {
        let params = ba_mcp::result::param_paths(body.get("details"));
        if !params.is_empty() {
            body.insert("params".to_string(), json!(params));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_bodies_carry_retryable_and_params() {
        let error = CliError::validation("params.nme: unknown parameter")
            .with_details(json!({"command": "object.transform", "parameter": "nme"}));
        let value = error.to_value();
        assert_eq!(value["error"]["retryable"], false);
        assert_eq!(value["error"]["params"], json!(["params.nme"]));
        let value = CliError::connection("lost").to_value();
        assert_eq!(value["error"]["retryable"], true);
        assert!(value["error"].get("params").is_none());
        let value = CliError::connection("lost")
            .with_retryable(false)
            .to_value();
        assert_eq!(value["error"]["retryable"], false);
        let mut body = json!({"code": "VALIDATION_ERROR", "message": "m", "details": {"errors": ["params.frame: expected integer"]}});
        complete_error_body(body.as_object_mut().unwrap());
        assert_eq!(body["params"], json!(["params.frame"]));
        assert_eq!(body["retryable"], false);
    }
}
