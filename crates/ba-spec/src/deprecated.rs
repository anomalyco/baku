//! Deprecated parameter names: one shared table for the daemon, the CLI and MCP.
//!
//! Every concept has one canonical parameter name, and only that name appears in the specs,
//! MCP schemas, examples and docs. An old name still accepted is rewritten to the canonical
//! key before validation and the result carries a warning naming it. The CLI accepts it with
//! the same rewrite for its local validation and sends it on unchanged, so CLI, MCP and
//! direct daemon calls answer identically.

use serde_json::{Map, Value, json};

#[derive(Clone, Copy, Debug)]
pub struct DeprecatedParam {
    pub command: &'static str,
    pub old: &'static str,
    pub canonical: &'static str,
}

const fn rename(
    command: &'static str,
    old: &'static str,
    canonical: &'static str,
) -> DeprecatedParam {
    DeprecatedParam {
        command,
        old,
        canonical,
    }
}

/// Still accepted because the kit calls them; nothing else is.
pub const DEPRECATED_PARAMS: &[DeprecatedParam] =
    &[rename("render.contact_sheet", "preview_mode", "preset")];

/// The deprecated names of `command`.
pub fn for_command(command: &str) -> impl Iterator<Item = &'static DeprecatedParam> + '_ {
    DEPRECATED_PARAMS
        .iter()
        .filter(move |entry| entry.command == command)
}

/// The deprecated entry `old` of `command`, if any.
pub fn lookup(command: &str, old: &str) -> Option<&'static DeprecatedParam> {
    for_command(command).find(|entry| entry.old == old)
}

impl DeprecatedParam {
    fn warning(&self) -> String {
        format!(
            "'{}' is deprecated; pass '{}' instead.",
            self.old, self.canonical
        )
    }

    fn apply(&self, object: &mut Map<String, Value>) -> Result<Option<String>, String> {
        let Some(value) = object.remove(self.old) else {
            return Ok(None);
        };
        if object.contains_key(self.canonical) {
            return Err(format!(
                "'{}' is a deprecated name for '{}'; pass only '{}'",
                self.old, self.canonical, self.canonical
            ));
        }
        object.insert(self.canonical.to_string(), value);
        Ok(Some(self.warning()))
    }
}

/// Blender engine aliases accepted at ingress without advertising extra
/// enum variants on the MCP wire.
pub fn canonical_value<'a>(command: &str, key: &str, raw: &'a str) -> &'a str {
    match (command, key, raw) {
        ("render.frame" | "render.sequence", "engine", "BLENDER_EEVEE_NEXT" | "EEVEE") => {
            "BLENDER_EEVEE"
        }
        _ => raw,
    }
}

/// Rewrite the deprecated keys of `params` to their canonical names in place and return
/// one warning per rewritten key. Err when an old key and its canonical key are both given.
pub fn canonicalize(command: &str, params: &mut Value) -> Result<Vec<String>, String> {
    let mut warnings = Vec::new();
    let Some(object) = params.as_object_mut() else {
        return Ok(warnings);
    };
    // Historical Blender engine spellings denote an explicit request,
    // never permission to change engines on a GPU-free daemon.
    if let Some(Value::String(value)) = object.get_mut("engine") {
        let canonical = canonical_value(command, "engine", value);
        if canonical != value.as_str() {
            *value = canonical.to_owned();
        }
    }
    for entry in for_command(command) {
        warnings.extend(entry.apply(object)?);
    }
    Ok(warnings)
}

/// Append `warnings` to the result's `warnings` array (created when missing).
pub fn attach_warnings(result: &mut Value, warnings: &[String]) {
    if warnings.is_empty() {
        return;
    }
    let Some(object) = result.as_object_mut() else {
        return;
    };
    let list = object.entry("warnings").or_insert_with(|| json!([]));
    if let Some(list) = list.as_array_mut() {
        list.extend(warnings.iter().cloned().map(Value::String));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renames_and_warns() {
        let mut params = json!({"preview_mode": "eevee_fast"});
        let warnings = canonicalize("render.contact_sheet", &mut params).unwrap();
        assert_eq!(params, json!({"preset": "eevee_fast"}));
        assert_eq!(
            warnings,
            vec!["'preview_mode' is deprecated; pass 'preset' instead.".to_string()]
        );
    }

    #[test]
    fn both_names_is_an_error() {
        let mut params = json!({"preview_mode": "eevee_fast", "preset": "workbench"});
        let error = canonicalize("render.contact_sheet", &mut params).unwrap_err();
        assert!(error.contains("pass only 'preset'"), "{error}");
    }

    #[test]
    fn canonical_names_pass_untouched() {
        let mut params = json!({"preset": "workbench"});
        assert!(
            canonicalize("render.contact_sheet", &mut params)
                .unwrap()
                .is_empty()
        );
        assert_eq!(params, json!({"preset": "workbench"}));
        // Another command's old name is not rewritten here.
        let mut other = json!({"preview_mode": "workbench"});
        assert!(canonicalize("render.frame", &mut other).unwrap().is_empty());
        assert_eq!(other, json!({"preview_mode": "workbench"}));
    }

    #[test]
    fn attach_appends_to_existing_warnings() {
        let mut result = json!({"warnings": ["x"]});
        attach_warnings(&mut result, &["y".to_string()]);
        assert_eq!(result, json!({"warnings": ["x", "y"]}));
        let mut bare = json!({"ok": true});
        attach_warnings(&mut bare, &["y".to_string()]);
        assert_eq!(bare["warnings"], json!(["y"]));
    }
}
