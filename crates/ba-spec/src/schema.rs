use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandExample {
    pub params: Value,
    pub note: String,
}

/// Where the daemon answers a command relative to the job queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CommandPlane {
    /// Reads or writes Blender/scene state on the actor thread. Runs only after
    /// every job queued before it was accepted has finished.
    Scene,
    /// Daemon control (health, config, pool and job status, shutdown). Answered
    /// without waiting for queued or running jobs.
    Control,
}

impl CommandPlane {
    pub fn as_str(self) -> &'static str {
        match self {
            CommandPlane::Scene => "scene",
            CommandPlane::Control => "control",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandSpec {
    pub name: String,
    pub category: String,
    pub summary: String,
    pub description: String,
    pub side_effects: String,
    pub cost_hint: String,
    pub params_schema: Value,
    pub result_schema: Value,
    pub examples: Vec<CommandExample>,
    pub mutating: bool,
    /// Whether a call changes the scene (what the .blend holds): it marks the session as
    /// having unsaved changes, and a script run keeps its pre-run state before the first one.
    #[serde(default)]
    pub scene_write: SceneWrite,
    pub returns_image: bool,
    pub plane: CommandPlane,
}

/// When a command changes the scene: never (reads, or daemon state only), always, or only
/// when a boolean parameter is true (a report-only mode otherwise).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneWrite {
    #[default]
    Never,
    Always,
    When(String),
}

impl CommandSpec {
    /// Whether this call, with these parameters, changes the scene.
    pub fn writes_scene(&self, params: &Value) -> bool {
        match &self.scene_write {
            SceneWrite::Never => false,
            SceneWrite::Always => true,
            SceneWrite::When(param) => params.get(param).and_then(Value::as_bool) == Some(true),
        }
    }

    /// The endpoint to actually invoke, as opposed to the normalized lookup key.
    pub fn mcp_endpoint(&self) -> String {
        if crate::SpecRegistry::via_exec(&self.name) {
            "ba_exec".into()
        } else {
            self.mcp_tool_name()
        }
    }

    pub fn mcp_tool_name(&self) -> String {
        self.name.replace('.', "_")
    }
}
