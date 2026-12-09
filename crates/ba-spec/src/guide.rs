//! `ba guide`: one page on what to use when. The hand-written page is `guide.md` next to this
//! file; its CLI section's key-command signatures, command groups, config keys and exit statuses
//! are filled in from the registry, so they can't drift from the code. MCP sends the page
//! without its CLI section ([`core`]): there tools/list carries the commands and their params.

use crate::registry::SpecRegistry;
use serde_json::Value;

const CORE: &str = include_str!("guide.md");

/// The commands whose signatures the guide shows: the loop's.
pub const KEY_COMMANDS: &[&str] = &[
    "script.run",
    "session.open",
    "scene.validate",
    "scene.object_inspect",
    "camera.fit",
    "camera.project",
    "render.frame",
    "render.contact_sheet",
    "render.sequence",
    "session.save",
];

/// Heading of the guide's last section, the CLI's own.
const CLI_SECTION: &str = "\nCLI\n";

/// The guide without its CLI section: every route's part, the MCP server's instructions.
pub fn core() -> &'static str {
    CORE.split_once(CLI_SECTION).map_or(CORE, |(core, _)| core)
}

/// The guide with the registry's command groups and config keys filled in.
pub fn guide() -> String {
    let registry = SpecRegistry::load_all();
    CORE.replace("{signatures}", &signatures(&registry))
        .replace("{commands}", &commands(&registry))
        .replace("{config_keys}", &config_keys(&registry).join(", "))
        .replace("{exit_codes}", &exit_codes())
}

/// The exit statuses, from [`ba_protocol::error::EXIT_CODES`].
fn exit_codes() -> String {
    ba_protocol::error::EXIT_CODES
        .iter()
        .map(|(code, meaning)| format!("{code} {meaning}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// One line per key command: its short-form signature.
fn signatures(registry: &SpecRegistry) -> String {
    let mut text = String::new();
    for spec in KEY_COMMANDS.iter().filter_map(|name| registry.get(name)) {
        text.push_str(&format!("  {}\n", crate::describe::signature(spec, 220)));
    }
    text
}

/// One line per category with its commands' full names (`ba commands` prints the same).
pub fn commands(registry: &SpecRegistry) -> String {
    let mut text = String::new();
    for (category, specs) in registry.by_category() {
        let names: Vec<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
        text.push_str(&format!("  {category}: {}\n", names.join(" ")));
    }
    text
}

/// The keys config.get returns.
pub fn config_keys(registry: &SpecRegistry) -> Vec<String> {
    registry
        .get("config.get")
        .and_then(|spec| spec.result_schema.pointer("/properties/config/properties"))
        .and_then(Value::as_object)
        .map(|keys| keys.keys().cloned().collect())
        .unwrap_or_default()
}
