//! Restrictions compose monotonically. A request cannot enable a package
//! excluded by the daemon, user or project. No request mutates process env.
use crate::{
    ExtError, ExtErrorCode, ExtResult, lock, manifest::validate_extension_id, parse_json_strict,
    user_extensions_config_path,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Policy {
    pub defaults_enabled: bool,
    pub disabled: BTreeSet<String>,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            defaults_enabled: true,
            disabled: BTreeSet::new(),
        }
    }
}

static PROCESS: OnceLock<Policy> = OnceLock::new();

impl Policy {
    pub fn disable(&mut self, id: &str) -> ExtResult<()> {
        validate_extension_id(id)?;
        self.disabled.insert(id.into());
        Ok(())
    }

    /// Set once at executable startup. Unlike changing the environment this
    /// does not leak client restrictions into automatically started daemons.
    pub fn set_process(self) {
        PROCESS
            .set(self)
            .expect("extension flags already initialized");
    }

    fn restrict(&mut self, other: Self) {
        self.defaults_enabled &= other.defaults_enabled;
        self.disabled.extend(other.disabled);
    }

    fn invocation() -> Self {
        let mut p = PROCESS.get().cloned().unwrap_or_default();
        if std::env::var("BAKU_NO_DEFAULT_EXTENSIONS").as_deref() == Ok("1") {
            p.defaults_enabled = false;
        }
        if let Ok(list) = std::env::var("BAKU_DISABLE_EXTENSIONS") {
            p.disabled.extend(
                list.split(',')
                    .map(str::trim)
                    .filter(|id| !id.is_empty())
                    .map(String::from),
            );
        }
        p
    }

    /// Forward restrictions as ordinary script parameters (including queued
    /// jobs), independent of the lifetime of the shared daemon connection.
    pub fn forward(cmd: &str, params: &mut Value) {
        if !params.is_object()
            || !(cmd == "script.run" || cmd == "session.open" && params["run_scripts"] == true)
        {
            return;
        }
        if std::env::var("BA_OFFLINE").as_deref() == Ok("1") {
            params["offline_assets"] = json!(true);
        }
        let p = Self::invocation();
        if !p.defaults_enabled {
            params["no_default_extensions"] = json!(true);
        }
        if !p.disabled.is_empty() {
            let mut ids = p.disabled;
            if let Some(list) = params.get("disable_extension").and_then(Value::as_array) {
                ids.extend(list.iter().filter_map(Value::as_str).map(String::from));
            }
            params["disable_extension"] = json!(ids);
        }
    }

    pub fn effective(project: Option<&Path>, params: &Value) -> ExtResult<Self> {
        let mut p = Self::invocation();
        if let Some(path) = user_extensions_config_path() {
            p.restrict(read(&path)?.1);
        }
        if let Some(dir) = project {
            p.restrict(read(&project_config(dir))?.1);
        }
        if params["no_default_extensions"] == true {
            p.defaults_enabled = false;
        }
        if let Some(list) = params["disable_extension"].as_array() {
            for id in list {
                p.disable(id.as_str().unwrap_or_default())?;
            }
        }
        Ok(p)
    }

    pub fn enabled(&self, id: &str, default: bool) -> bool {
        (!default || self.defaults_enabled) && !self.disabled.contains(id)
    }

    pub(crate) fn require(&self, id: &str, default: bool) -> ExtResult<()> {
        if self.enabled(id, default) {
            return Ok(());
        }
        let arg = if default && !self.defaults_enabled {
            "--all-defaults"
        } else {
            id
        };
        let message = format!(
            "extension '{id}' is disabled; run 'ba ext enable {arg}' in the disabling scope \
             and remove disabling flags or environment variables"
        );
        Err(ExtError::new(ExtErrorCode::ExtDisabled, message).with_details(json!({"id":id})))
    }
}

fn project_config(dir: &Path) -> PathBuf {
    lock::store_root(dir).join("policy.json")
}

fn invalid(msg: impl Into<String>) -> ExtError {
    ExtError::new(ExtErrorCode::ValidationError, msg)
}

fn read(path: &Path) -> ExtResult<(Value, Policy)> {
    let raw = match fs::read_to_string(path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok((json!({}), Policy::default()));
        }
        Err(e) => return Err(ExtError::io(path.display(), e)),
    };
    let doc = parse_json_strict(&raw)?;
    if !doc.is_object() {
        return Err(invalid(format!("expected object in {}", path.display())));
    }
    let p: Policy =
        serde_json::from_value(doc.get("extensions").cloned().unwrap_or_else(|| json!({})))
            .map_err(|e| invalid(format!("{}: extensions: {e}", path.display())))?;
    for id in &p.disabled {
        validate_extension_id(id)?;
    }
    Ok((doc, p))
}

/// Preserve the user's explicit project binding and unrelated config keys.
pub fn set_enabled(project: Option<&Path>, id: Option<&str>, enabled: bool) -> ExtResult<Value> {
    let path = project
        .map(project_config)
        .or_else(user_extensions_config_path)
        .ok_or_else(|| invalid("no user config directory"))?;
    let parent = path.parent().unwrap();
    fs::create_dir_all(parent).map_err(|e| ExtError::io(parent.display(), e))?;
    let guard = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .read(true)
        .open(parent.join(".extensions-config.lock"))
        .map_err(|e| ExtError::io(parent.display(), e))?;
    guard
        .lock()
        .map_err(|e| ExtError::io(parent.display(), e))?;
    let (mut doc, mut p) = read(&path)?;
    match id {
        None => p.defaults_enabled = enabled,
        Some(id) => {
            validate_extension_id(id)?;
            if enabled {
                p.disabled.remove(id);
            } else {
                p.disable(id)?;
            }
        }
    }
    doc["extensions"] = json!(p);
    lock::write_atomic(&path, crate::to_jcs_string(&doc)?.as_bytes())?;
    Ok(json!({"path":path,"extensions":p}))
}
