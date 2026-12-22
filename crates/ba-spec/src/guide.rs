//! `ba guide`: one page on what to use when. The hand-written page is `guide.md` next to this
//! file; its CLI section's key-command signatures, command groups, config keys and exit statuses
//! are filled in from the registry, so they can't drift from the code. MCP serves sections of
//! [`core`] on demand through ba_describe.

use crate::registry::SpecRegistry;
use serde_json::Value;

const GUIDE: &str = include_str!("guide.md");

/// The final block is specific to MCP. Never print it on the CLI or list it as a topic.
fn sections() -> (&'static str, &'static str) {
    GUIDE
        .split_once("\nMCP primer\n")
        .or_else(|| GUIDE.split_once("\r\nMCP primer\r\n"))
        .expect("guide.md ends with the MCP primer")
}

pub fn mcp_primer() -> &'static str {
    sections().1.trim_end()
}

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

/// The guide without its CLI section: also available through MCP's ba_describe.
pub fn core() -> &'static str {
    let reference = sections().0;
    reference
        .split_once(CLI_SECTION)
        .map_or(reference, |(core, _)| core)
}

/// The guide with the registry's command groups and config keys filled in.
pub fn guide() -> String {
    let registry = SpecRegistry::load_all();
    sections()
        .0
        .replace("{signatures}", &signatures(&registry))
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

/// The width of a key command's signature line in the guide, in bytes.
pub const SIGNATURE_BYTES: usize = 230;

/// One line per key command: its short-form signature.
fn signatures(registry: &SpecRegistry) -> String {
    let mut text = String::new();
    for spec in KEY_COMMANDS.iter().filter_map(|name| registry.get(name)) {
        text.push_str(&format!(
            "  {}\n",
            crate::describe::signature(spec, SIGNATURE_BYTES)
        ));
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

/// Diagnostic subsections live in the guide, so search and the MCP guide
/// give the same advice without adding tools or top-level topics.
pub fn search_help(query: &str) -> Option<String> {
    let q = query.trim().to_ascii_lowercase();
    if matches!(
        q.as_str(),
        "fluid"
            | "fluid solve"
            | "fluid.solve"
            | "ba.fluid.solve"
            | "shallow_water"
            | "thin_film"
            | "capillary"
            | "rain"
            | "precipitation"
            | "sleet"
            | "receiver_presets"
            | "show_streaks"
            | "puddle"
            | "puddles"
            | "asphalt_puddle"
            | "surface_drops"
            | "surface drops"
            | "surface rain"
            | "glass_rain"
            | "glass rain"
            | "glass droplets"
            | "glass beads"
            | "rain on glass"
            | "wet glass"
            | "droplets"
            | "beads"
            | "condensation"
            | "windshield"
    ) {
        return Some("fluid.solve\tphysics\tGPU liquid, shallow_water and rain: pinned puddles and glass beads (surface_drops). See ba describe fluid.solve for examples.".into());
    }
    if matches!(
        q.as_str(),
        "sculpt"
            | "voxel"
            | "voxelremesh"
            | "voxel_remesh"
            | "remesh"
            | "crease"
            | "edge_crease"
            | "edgecrease"
            | "subdiv"
            | "extrudefaces"
            | "extrude_faces"
            | "insetfaces"
            | "inset_faces"
            | "loopcut"
            | "loop_cut"
            | "mirrorx"
            | "mirror_x"
            | "symmetrize"
            | "clay"
            | "sdf"
            | "profilehull"
            | "profile_hull"
            | "smoothunion"
            | "smoothdiff"
            | "rulers"
    ) {
        return Some("ba.shape\tsculpt\tDeclarative smooth-SDF CSG (sdf.profileHull, sdf.ellipsoid, sdf.taperedCapsule, sdf.spline, .smoothUnion, .smoothDiff, .planeCut, .mirrorX, .toMesh), labeled ortho rulers (studio(\"clay\",{rulers:true})), SubD (.crease, .subdiv) & .sculpt. Run: ba guide sculpt".into());
    }
    if matches!(
        q.as_str(),
        "rigid" | "rigid solve" | "rigid.solve" | "ba rigid" | "rigid presets" | "rigid.presets"
    ) {
        return Some("rigid.solve\trigid\tRigid-body solve with AUTO, BULLET or GPU; see ba rigid presets and ba describe rigid.solve.".into());
    }
    if matches!(
        q.as_str(),
        "softbody"
            | "soft body"
            | "softbody solve"
            | "softbody.solve"
            | "ba softbody"
            | "ba soft body"
            | "softbody presets"
            | "softbody.presets"
    ) {
        return Some("softbody.solve\tsoftbody\tSoft-body solve with AUTO, GPU or BLENDER; see ba softbody presets and ba describe softbody.solve.".into());
    }
    let title = if q.contains("render base differs") || q.contains("reload_digest_mismatch") {
        "  render base differs after load:"
    } else if q.split_whitespace().any(|word| word == "compositor") {
        "  Compositor ("
    } else {
        return None;
    };
    let mut lines = core().lines().skip_while(|line| !line.starts_with(title));
    let mut out = lines.next()?.trim_start().to_owned();
    for line in lines.take_while(|line| line.starts_with("    ")) {
        out.push('\n');
        out.push_str(&line[2..]);
    }
    Some(out)
}
