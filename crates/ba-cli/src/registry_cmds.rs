//! Local registry commands: commands, guide/help, describe and search.

use crate::args::Globals;
use crate::error::CliError;
use crate::output;
use ba_spec::{CommandSpec, SpecRegistry, describe};
use serde_json::{Value, json};

const STUDIO: &str = r#"Baku — Blood 0.0.23 3D, simulation, rendering & media engine

Quick start (`ba run` — cached compile, atomic rollback, inline QA, OIDN on):
cat <<'EOF' > scene.blood
use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let end_x = baku.arg_f32("end_x", 1.4)
    s.sky(0.08, 0.11, 0.16)?
    let hero = s.link_asset("assets/hero.blend", "Hero", true)?
    let _ = hero[0].key_loc(0u32, -1.0, 0.0, 0.5)?.key_loc(24u32, end_x, 0.0, 0.5)?
    let _ = s.light(baku.area(180.0, 1.6).at(-2.0, -3.0, 3.0).look_at(0.0, 0.0, 0.5))?.hide_from_camera()?
    s.shot(baku.Shot { frame: 0u32, name: "Wide", camera: baku.camera(35.0).at(0.0, -5.0, 1.8).look_at(0.0, 0.0, 0.5) })?
    s.shot(baku.Shot { frame: 12u32, name: "Close", camera: baku.camera(75.0).at(1.2, -2.6, 1.0).look_at(0.2, 0.0, 0.5) })?
    s.lint()?
}
EOF
ba run scene.blood --preset workbench --render block.png -- end_x=1.4   # fast blocking; zero-recompile args
ba run scene.blood --session s01 --views four_angles --rulers --render sheet.png --device GPU
ba run scene.blood --render final.png --spp 32 --device GPU
ba --session s01 session.shutdown
ba edit conform --project . --images "frames/*.png" --fps 24 --audio mix.wav --lufs -16 --out shot.mp4
ba edit sheet --project . --images "frames/*.png" --cols 3 --rows 3 --labels --out contact.png

Guide sections (`ba guide <section>` | `ba guide --list` | `ba guide <ext-id> [topic]`):
  run        ba run flags, --preset workbench, multi-file modules, -- key=val CLI args, warm sessions
  edit       ba edit video/MP4, contact sheets, multi-stem audio, BS.1770 mastering, inspect/verify
  shape      modeling, LODs, UVs, vertex colors, attributes
  materials  PBR materials, slots, images, UDIMs, packed saves
  shaders    MatGraph Cycles shader node graphs (134 nodes)
  bake       ba bake, ba bake.maps, ba bake.snow, lightmaps
  assets     s.link_asset (linked masters, overrides, live reload), .blend/.glb/.fbx import & export
  snow       GPU MPM snow (s.snow), s.snow_look() shared shader, SnowSolid.actor, SnowCoverSpec.feather(), two-way snow-liquid coupling, BSNOW002 cache
  fluid      GPU APIC/FLIP liquids (s.liquid presets: Water/ArterialBlood/Honey/...), smoke, rain, Beer-Lambert optics, FluidCollider.actor
  rig        skeletal rigging, humanoid staging, armature pose, IK
  scene      continuous multi-camera s.shot, lights, animation, cloth/rigid/hair/soft-body physics, rendering
  qa         spatial QA, clearance, contact sheets, BA1xx-BA5xx errors
  farm       LAN & Cloud render farm, pairing, dispatch, P2P extensions
  all        full concatenation of all guide sections

Discovery: ba commands | ba search <words> | ba describe <cmd> [--full] | ba guide --errors
SDK files: ~/.local/share/baku/current/bindings/blood/*.blood (or bindings/blood/*.blood)
"#;

pub(crate) fn help_text() -> String {
    let mut text = format!(
        r#"Baku CLI (ba {}) - native, agent-first 3D, texture, simulation, rendering
and media engine. Author scenes in Blood 0.0.23 (`ba run *.blood`) or drive
native CLI/GPU tools directly. Compatible with .blend files (--native-strict
keeps a session in process).

Quick start: Blood 0.0.23 direct-engine scripting
  ba run scene.blood --render hero.png --spp 32 --out model.glb --device GPU
  ba program.run --path scene.blood --render hero.png --device GPU
  ba guide              # Single Baku guide (quickstart, SDK, edit, physics)
  ba guide --list       # list all guide sections (run, edit, shaders, ...)
  Native rendering and baking require ba-cycles-worker.

Capabilities
  Run         ba run | ba program.run | ba guide run
  Scene       ba session.open | ba scene.inspect | ba session.save
  Mesh        ba mesh.boolean | ba mesh.remesh | ba mesh.decimate
  Sculpt      ba mesh.sculpt_strokes | ba snapshot.save | ba snapshot.restore
  Texture     ba texture extract | ba texture delight | ba texture project
  Bake        ba bake | ba bake.maps | ba bake.physics
  Render      ba render.frame | ba render.contact_sheet | ba render.sequence
  Spatial     ba spatial.clearance | ba spatial.section | ba camera.fit
  Checks      ba lint | ba image stats | ba image diff | ba image resize
  Assets      ba asset.import | ba asset.export | ba export.glb
  Edit        ba edit (conform MP4, sheet, stem mix, master, inspect, verify)
  Physics     ba fluid | ba rigid | ba cloth | ba softbody
"#,
        env!("BA_BUILD_VERSION")
    );
    #[cfg(feature = "farm")]
    text.push_str("  Farm        ba farm | ba worker | ba guide farm\n");
    text.push_str(
        r#"  Extensions  ba ext
  Tasks       ba tasks | ba job.wait | ba status
  Runtime     ba session.list | ba daemon list | ba gpu status | ba mcp
  Updates     ba update | ba changelog

Discovery
  ba guide [SECTION]           Quickstart & index, or one section (run, edit, ...)
  ba help [TOPIC|CMD]          Same as ba guide; both accept commands
  ba describe <CMD> [--full]   Signature and example or full specification
  ba search <WORDS>            Find matching commands
  ba commands                  List commands by category
  ba schema.describe <RNA>     Inspect live properties and sockets

Usage
  ba [GLOBAL FLAGS] run <FILE.blood | -> [--render FILE.png] [--views PRESET]
  ba [GLOBAL FLAGS] <command> [--param value ...] [--json OBJ]
  Typed flags override JSON keys. Use --json - for stdin or --json @file.
  Run ba <command> --help for command usage.

Global flags (anywhere before --)
  --session NAME           Select a session ($BAKU_SESSION or "default")
  --runtime-dir PATH       Runtime directory ($BAKU_RUNTIME_DIR or ~/.baku)
  --socket PATH            Connect directly without starting a daemon
  --token TOKEN            Authenticate ($BAKU_TOKEN or session record)
  --no-start               Never start a daemon
  --request-key KEY        Retry the same session.open or session.reset
  --native                 Use ba-core when supported
  --native-strict          Require native execution
  --daemon                 Serve the session from ba-daemon
  -p, --pretty             Pretty-print JSON
  -h, --help               Show this summary
  -V, --version            Print the version

Environment
  BLOOD / BA_BLOOD_BIN     Override the Blood 0.0.23 compiler binary
  BAKU_GPU=auto|1|0        Select daemon GPU support
  BAKU_DAEMON_BIN          Override the daemon executable
  BAKU_CONFIG              Override the config file path
  BA_NATIVE=1              Same as --native
  BA_DAEMON=1              Same as --daemon; conflicts with native flags
"#,
    );
    text
}

pub fn help() -> i32 {
    output::print_text(&help_text());
    0
}

pub fn guide(globals: &Globals, args: &[String]) -> i32 {
    if args.is_empty() {
        output::print_text(STUDIO);
        let ext_section = crate::shape_guide::extension_guides_section();
        if !ext_section.is_empty() {
            output::print_text("\n");
            output::print_text(&ext_section);
        }
        return 0;
    }
    if args.iter().any(|a| a == "--list" || a == "-l") {
        output::print_text(&crate::shape_guide::manifest_with_extensions());
        return 0;
    }
    if args.len() == 1
        && let Some(text) = crate::shape_guide::lookup(&args[0])
    {
        output::print_text(&text);
        return 0;
    }
    lookup(globals, args, true)
}

// The core uses one blank-line-delimited block per topic. CLI extends to
// the end of the expanded reference, including its code and registry tables.
fn topics() -> impl Iterator<Item = (&'static str, &'static str)> {
    ba_spec::guide::core()
        .trim()
        .split("\n\n")
        .filter_map(|block| {
            let (heading, _) = block.split_once('\n')?;
            Some((heading.split(" (").next()?, block))
        })
}

fn topic(name: &str) -> Result<String, CliError> {
    let local = ["CLI", "shape"];
    if let Some(k) = local.iter().find(|k| k.eq_ignore_ascii_case(name)) {
        let guide = ba_spec::guide::guide().replace("\r\n", "\n");
        let pos = guide.find(&format!("\n{k}\n")).expect("CLI guide section");
        return Ok(guide[pos + 1..].to_owned());
    }
    // The loop covers stills, contact sheets and sequences.
    let key = if name.eq_ignore_ascii_case("Renders") {
        "The loop"
    } else {
        name
    };
    if let Some((_, block)) = topics().find(|(title, _)| title.eq_ignore_ascii_case(key)) {
        return Ok(format!("{block}\n"));
    }
    let ext_guides = crate::shape_guide::discover_extension_guides();
    if let Some(guide) = ba_ext::native_v2::find_guide(&ext_guides, name) {
        return crate::shape_guide::render_extension_guide(guide).map_err(|err| {
            CliError::internal(format!(
                "Failed to read guide for extension '{}' at {}: {err}",
                guide.id,
                guide.path.display()
            ))
        });
    }
    if let Some((ext_query, sub_query)) = name.split_once(' ')
        && let Some(guide) = ba_ext::native_v2::find_guide(&ext_guides, ext_query)
    {
        return crate::shape_guide::render_extension_guide_topic(guide, sub_query).map_err(
            |err| match err {
                crate::shape_guide::ExtensionTopicError::Io(path, io_err) => CliError::internal(
                    format!(
                        "Failed to read guide for extension '{}' at {}: {io_err}",
                        guide.id,
                        path.display()
                    ),
                ),
                crate::shape_guide::ExtensionTopicError::Unknown { valid } => {
                    let hint = if valid.is_empty() {
                        format!(
                            "Extension '{}' has no sub-topics. Run: ba guide {}.",
                            guide.id, guide.id
                        )
                    } else {
                        format!(
                            "Valid topics for {}: {} (or all). Run: ba guide {} <topic>.",
                            guide.id,
                            valid.join(", "),
                            guide.id
                        )
                    };
                    CliError::unknown_command(format!(
                        "error[BA401]: Unknown topic '{}' for extension '{}'",
                        sub_query.trim(),
                        guide.id
                    ))
                    .with_hint(hint)
                }
            },
        );
    }
    let names = topics()
        .map(|(title, _)| title)
        .chain(local)
        .chain(["Renders"])
        .collect::<Vec<_>>();
    let mut hint = format!(
        "Sections: {}. Topics: {}.",
        crate::shape_guide::SECTION_NAMES.join(", "),
        names.join("; ")
    );
    if !ext_guides.is_empty() {
        let ext_ids: Vec<&str> = ext_guides.iter().map(|g| g.id.as_str()).collect();
        hint.push_str(&format!(
            " Installed extension guides: {}.",
            ext_ids.join(", ")
        ));
    }
    hint.push_str(" Try ba guide --list, ba commands or ba search <words>.");
    Err(
        CliError::unknown_command(format!("error[BA401]: Unknown topic or command '{name}'"))
            .with_hint(hint),
    )
}

/// `ba commands`: one line per category with its commands' names; --full adds each command's
/// summary (text) or its whole spec (--json).
pub fn commands(globals: &Globals, args: &[String]) -> i32 {
    let mut as_json = false;
    let mut full = false;
    let mut category: Option<String> = None;
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if arg == "--json" {
            as_json = true;
            index += 1;
        } else if arg == "--full" {
            full = true;
            index += 1;
        } else if arg == "--category" || arg == "-c" {
            match args.get(index + 1) {
                Some(value) => {
                    category = Some(value.clone());
                    index += 2;
                }
                None => return usage("--category expects a value"),
            }
        } else if let Some(value) = arg.strip_prefix("--category=") {
            category = Some(value.to_string());
            index += 1;
        } else if arg.starts_with('-') {
            return usage(&format!("unknown flag '{arg}' for commands"));
        } else {
            return usage(&format!("unexpected argument '{arg}' for commands"));
        }
    }

    let registry = SpecRegistry::load_all();
    let mut categories = registry.by_category();
    for spec in registry.cli_aliases() {
        categories
            .entry(spec.category.clone())
            .or_default()
            .push(spec);
    }
    let groups: Vec<(String, Vec<&CommandSpec>)> = categories
        .into_iter()
        .filter(|(name, _)| category.as_ref().is_none_or(|wanted| wanted == name))
        .collect();
    let specs: Vec<&CommandSpec> = groups.iter().flat_map(|(_, specs)| specs.clone()).collect();

    match (full, as_json) {
        (true, true) => {
            let commands: Vec<Value> = specs.iter().map(|spec| spec_value(spec)).collect();
            let names: Vec<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
            output::print_json(
                &json!({ "count": commands.len(), "names": names, "commands": commands }),
                globals.pretty,
            );
        }
        (false, true) => {
            let categories: serde_json::Map<String, Value> = groups
                .iter()
                .map(|(name, specs)| {
                    let names: Vec<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
                    (name.clone(), json!(names))
                })
                .collect();
            output::print_json(
                &json!({ "count": specs.len(), "categories": categories }),
                globals.pretty,
            );
        }
        (true, false) => {
            let mut text = String::new();
            for spec in &specs {
                text.push_str(&format!(
                    "{}\t{}\t{}\n",
                    spec.name,
                    spec.category,
                    one_line(&spec.summary)
                ));
            }
            output::print_text(&text);
        }
        (false, false) => {
            let mut text = String::new();
            for (name, specs) in &groups {
                let names: Vec<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
                text.push_str(&format!("  {name}: {}\n", names.join(" ")));
            }
            text.push_str("ba describe <command> for one; ba commands --full for every summary\n");
            output::print_text(&text);
        }
    }
    0
}

pub fn describe(globals: &Globals, args: &[String]) -> i32 {
    lookup(globals, args, false)
}

fn lookup(globals: &Globals, args: &[String], allow_topics: bool) -> i32 {
    if args.iter().any(|arg| arg == "--search") {
        let query: Vec<_> = args
            .iter()
            .filter(|arg| *arg != "--search")
            .cloned()
            .collect();
        return search(globals, &query);
    }
    let mut as_json = false;
    let mut full = false;
    let mut errors = false;
    let mut name: Option<String> = None;
    for arg in args {
        if arg == "--json" {
            as_json = true;
        } else if arg == "--full" {
            full = true;
        } else if arg == "--errors" {
            errors = true;
        } else if arg == "--help" || arg == "-h" {
            continue;
        } else if arg.starts_with('-') {
            return usage(&format!("unknown flag '{arg}' for describe"));
        } else if let Some(name) = &mut name {
            if !allow_topics {
                return usage(&format!("unexpected argument '{arg}' for describe"));
            }
            name.push(' ');
            name.push_str(arg);
        } else {
            name = Some(arg.clone());
        }
    }
    if errors {
        if name.is_some() {
            return usage("--errors takes no command name");
        }
        return describe_errors(globals, as_json);
    }
    let Some(name) = name else {
        return if allow_topics {
            usage("Expected a topic or command before --full or --json")
        } else {
            help()
        };
    };
    if allow_topics && !as_json && let Some(text) = crate::shape_guide::lookup(&name) {
        output::print_text(&text);
        return 0;
    }
    // The CLI's own subcommands are not in the registry; session.list, the README's way to
    // find ids, included. Describe answers them with their usage.
    if let Some(text) = crate::args::subcommand_help(&name, None) {
        if as_json {
            output::print_json(&json!({"name": name, "usage": text}), globals.pretty);
        } else {
            output::print_text(text);
        }
        return 0;
    }
    if let Some((text, alias_of)) = cli_describe_extra(&name) {
        if as_json {
            let mut body = json!({"name": name, "usage": text});
            if let Some(target) = alias_of {
                body["alias_of"] = json!(target);
            }
            output::print_json(&body, globals.pretty);
        } else {
            output::print_text(&text);
        }
        return 0;
    }

    let lookup_name = match name.as_str() {
        "lint" => "scene.lint",
        other => other,
    };
    let registry = SpecRegistry::load_all();
    let Some(spec) = registry.describable(lookup_name) else {
        let result = if allow_topics {
            topic(&name)
        } else {
            Err(unknown_command(&name))
        };
        let error = match result {
            Ok(text) => {
                if as_json {
                    output::print_json(&json!({"topic": name, "guide": text}), globals.pretty);
                } else {
                    output::print_text(&text);
                }
                return 0;
            }
            Err(error) => error,
        };
        output::print_error(&error, globals.pretty);
        return error.exit;
    };

    let more = format!(
        "More: ba describe {} --full{}; ba guide",
        spec.name,
        if as_json { " --json" } else { "" }
    );
    match (full, as_json) {
        (true, true) => output::print_json(&spec_value(spec), globals.pretty),
        (true, false) => output::print_text(&describe_text(spec)),
        (false, true) => output::print_json(&describe::short_value(spec, &more), globals.pretty),
        (false, false) => output::print_text(&describe::short_text(spec, &more)),
    }
    0
}

/// `ba search <words>`: an exact command (or MCP tool) name is the one hit; otherwise
/// [`ba_spec::search`]'s ranking, one line per hit. No hit: the nearest names, exit 3.
pub fn search(globals: &Globals, args: &[String]) -> i32 {
    let mut as_json = false;
    let mut full = false;
    let mut words: Vec<String> = Vec::new();
    for arg in args {
        if arg == "--json" {
            as_json = true;
        } else if arg == "--full" {
            full = true;
        } else if arg.starts_with('-') && arg != "-" {
            return usage(&format!("unknown flag '{arg}' for search"));
        } else {
            words.extend(arg.split_whitespace().map(str::to_string));
        }
    }
    if words.is_empty() {
        return usage("search needs at least one query word, e.g. \"ba search render\"");
    }
    let query = words.join(" ");
    let registry = SpecRegistry::load_all();
    let found = ba_spec::search::search(&registry, &query);
    let guide = match (
        ba_spec::guide::search_help(&query),
        crate::shape_guide::search_extension_guides(&query),
    ) {
        (Some(builtin), Some(ext)) => Some(format!("{builtin}\n{ext}")),
        (Some(builtin), None) => Some(builtin),
        (None, Some(ext)) => Some(ext),
        (None, None) => None,
    };
    let nearest = if found.is_empty() {
        ba_spec::search::nearest(&registry, &query)
    } else {
        Vec::new()
    };
    if as_json {
        let row = |spec: &&CommandSpec| {
            if full {
                spec_value(spec)
            } else {
                json!({"name": spec.name, "category": spec.category, "summary": ba_spec::describe::first_sentence(&spec.summary)})
            }
        };
        let mut value = json!({
            "query": query,
            "count": found.len(),
            "matches": found.iter().map(row).collect::<Vec<_>>(),
        });
        if let Some(help) = &guide {
            value["guide"] = json!(help);
        }
        if found.is_empty() && guide.is_none() {
            value["nearest"] = json!(nearest);
        }
        output::print_json(&value, globals.pretty);
    } else if found.is_empty() && guide.is_none() {
        output::print_text(&format!(
            "no match for '{query}'; nearest: {}\n",
            nearest.join(", ")
        ));
    } else {
        let mut text = String::new();
        if let Some(help) = &guide {
            text.push_str(help);
            text.push('\n');
        }
        for spec in &found {
            text.push_str(&format!(
                "{}\t{}\t{}\n",
                spec.name,
                spec.category,
                ba_spec::describe::first_sentence(&spec.summary)
            ));
        }
        output::print_text(&text);
    }
    if found.is_empty() && guide.is_none() {
        ba_mcp::result::EXIT_NOT_FOUND
    } else {
        0
    }
}

/// Help text for CLI-only frontends (`run`, `edit`, `edit.*`) and native
/// extension RPC commands (`ext.v2.*`) that are not in `SpecRegistry`.
fn cli_describe_extra(name: &str) -> Option<(String, Option<&'static str>)> {
    if name == "run" {
        let mut text = crate::shape_guide::lookup("run")?;
        if !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str("\nRPC equivalent: program.run (run `ba describe program.run --full`).\n");
        return Some((text, Some("program.run")));
    }
    if name == "edit" {
        return Some((format!("{}\n", crate::edit::USAGE), None));
    }
    if let Some(sub) = name.strip_prefix("edit.") {
        let text = crate::edit::subcommand_help(sub)?;
        let owned = if text.ends_with('\n') {
            text.to_string()
        } else {
            format!("{text}\n")
        };
        return Some((owned, None));
    }
    ext_v2_help(name).map(|text| (text.to_string(), None))
}

fn ext_v2_help(name: &str) -> Option<&'static str> {
    Some(match name {
        "ext.v2" => concat!(
            "ext.v2 — native v2 (BEV2) extension RPC commands\n\n",
            "Commands:\n",
            "  ext.v2.discover   Discover and load native v2 extensions from configured/extra dirs\n",
            "  ext.v2.load       Load a single native v2 extension shared library by path\n",
            "  ext.v2.list       List loaded native v2 extensions\n",
            "  ext.v2.call       Invoke a native v2 extension op atomically with binary payload\n",
            "  ext.v2.state_get  Read a binary state slot from an entity or scene\n",
            "  ext.v2.state_set  Write a binary state slot on an entity or scene\n",
            "  ext.v2.panel      Build a BPN2 UI panel payload for a panel_id\n",
            "  ext.v2.overlay    Build a BOV1 viewport overlay payload for an overlay_id\n",
            "  ext.v2.eval       Run a BEV2 evaluator hook with slot_bytes and inputs\n\n",
            "CLI frontend: ba ext <native-list|call|state-get|state-set|...> (see `ba ext --help`).\n",
        ),
        "ext.v2.discover" => concat!(
            "ext.v2.discover — discover and load native v2 extensions\n\n",
            "Params:\n",
            "  dirs (string[], optional)  Extra directories to scan for extension.toml manifests\n",
            "Returns: { extensions, count }\n",
        ),
        "ext.v2.load" => concat!(
            "ext.v2.load — load a native v2 extension library\n\n",
            "Params:\n",
            "  path (string, required)  Path to the extension shared library or directory\n",
            "Returns: extension info object\n",
        ),
        "ext.v2.list" => concat!(
            "ext.v2.list — list loaded native v2 extensions (auto-discovers if empty)\n\n",
            "Params: none\n",
            "Returns: { extensions, count }\n",
            "CLI: ba ext native-list\n",
        ),
        "ext.v2.call" => concat!(
            "ext.v2.call — invoke a native v2 extension operation atomically (rolls back on error)\n\n",
            "Params:\n",
            "  op    (string, required)  Registered extension operation name\n",
            "  bytes (bytes, optional)   Binary request payload (base64 string, hex, or byte array)\n",
            "Returns: { ok, op, byte_len, blake3, bytes_b64 }\n",
            "CLI: ba ext call <op> [--hex <HEX> | --b64 <B64> | --file <PATH>]\n",
        ),
        "ext.v2.state_get" => concat!(
            "ext.v2.state_get — read a binary extension state slot\n\n",
            "Params:\n",
            "  slot_id (string, required)  State slot identifier\n",
            "  entity  (string, optional)  Target entity name (default \"\" for scene-level slot)\n",
            "Returns: { found, entity, slot_id, byte_len, blake3?, bytes_b64? }\n",
            "CLI: ba ext state-get [entity] <slot_id>\n",
        ),
        "ext.v2.state_set" => concat!(
            "ext.v2.state_set — write a binary extension state slot\n\n",
            "Params:\n",
            "  slot_id (string, required)  State slot identifier\n",
            "  entity  (string, optional)  Target entity name (default \"\" for scene-level slot)\n",
            "  bytes   (bytes, optional)   Binary slot payload\n",
            "Returns: { ok, entity, slot_id, byte_len, blake3 }\n",
            "CLI: ba ext state-set [entity] <slot_id> [--hex <HEX> | --b64 <B64> | --file <PATH>]\n",
        ),
        "ext.v2.panel" => concat!(
            "ext.v2.panel — build a BPN2 panel payload from an extension\n\n",
            "Params:\n",
            "  panel_id (string, required)  Panel identifier\n",
            "  entity   (string, optional)  Target entity name (default \"\")\n",
            "Returns: { panel_id, byte_len, blake3, bytes_b64 }\n",
        ),
        "ext.v2.overlay" => concat!(
            "ext.v2.overlay — build a BOV1 viewport overlay payload from an extension\n\n",
            "Params:\n",
            "  overlay_id (string, required)  Overlay identifier\n",
            "  entity     (string, optional)  Target entity name (default \"\")\n",
            "  frame      (number, optional)  Evaluation frame (default: current scene frame)\n",
            "Returns: { overlay_id, byte_len, blake3, bytes_b64 }\n",
        ),
        "ext.v2.eval" => concat!(
            "ext.v2.eval — run a BEV2 evaluator hook\n\n",
            "Params:\n",
            "  eval_id    (string, required)  Evaluator identifier\n",
            "  frame      (number, optional)  Evaluation frame (default: current scene frame)\n",
            "  slot_bytes (bytes, optional)   Binary state slot payload\n",
            "  inputs     (bytes, optional)   Binary evaluator inputs payload\n",
            "Returns: { eval_id, byte_len, blake3, bytes_b64 }\n",
        ),
        _ => return None,
    })
}

/// `ba describe --errors`: every error code with its meaning, typical fix and retryability.
fn describe_errors(globals: &Globals, as_json: bool) -> i32 {
    let catalog = ba_mcp::result::error_catalog();
    if as_json {
        output::print_json(&catalog, globals.pretty);
        return 0;
    }
    let exits: Vec<String> = catalog["exit_codes"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(code, meaning)| format!("{code} {}", meaning.as_str().unwrap_or_default()))
        .collect();
    let mut text = format!(
        "Error shape and retry rules: ba guide.\nExit codes: {}.\n\n",
        exits.join(", ")
    );
    for entry in catalog["errors"].as_array().into_iter().flatten() {
        text.push_str(&format!(
            "{} (exit {}{})\n  {}\n  Fix: {}\n",
            entry["code"].as_str().unwrap_or_default(),
            entry["exit"],
            if entry["retryable"] == true {
                ", retryable"
            } else {
                ""
            },
            entry["meaning"].as_str().unwrap_or_default(),
            entry["fix"].as_str().unwrap_or_default()
        ));
    }
    output::print_text(&text);
    0
}

/// The UNKNOWN_COMMAND error for `command`, suggesting the commands of its group (else
/// commands that mention it).
pub fn unknown_command(command: &str) -> CliError {
    let registry = SpecRegistry::load_all();
    let group = command.split('.').next().unwrap_or(command);
    let mut suggestions: Vec<String> = registry
        .all()
        .into_iter()
        .filter(|spec| spec.name.split('.').next() == Some(group))
        .map(|spec| spec.name.clone())
        .collect();
    if suggestions.is_empty() {
        suggestions = registry
            .search(group)
            .iter()
            .map(|spec| spec.name.clone())
            .collect();
    }
    suggestions.truncate(8);
    let hint = if suggestions.is_empty() {
        "Run \"ba commands\" to list every registered command, or \"ba guide\" for what to use when.".to_string()
    } else {
        format!("Did you mean: {}", suggestions.join(", "))
    };
    CliError::unknown_command(format!("Unknown command '{command}'"))
        .with_hint(hint)
        .with_details(json!({ "command": command, "suggestions": suggestions }))
}

fn usage(message: &str) -> i32 {
    let error = CliError::parse(message.to_string()).with_hint(
        "Run \"ba --help\" for usage, \"ba guide\" for what to use when, or \"ba commands\" for the command list.",
    );
    output::print_error(&error, false);
    error.exit
}

/// The spec as JSON, with the MCP tool name of a command (a script function has none).
pub fn spec_value(spec: &CommandSpec) -> Value {
    let mut value = serde_json::to_value(spec).unwrap_or(Value::Null);
    if SpecRegistry::find_command(&spec.name).is_none() {
        return value;
    }
    if let Value::Object(object) = &mut value {
        object.insert("mcp_name".to_string(), Value::String(spec.mcp_endpoint()));
    }
    value
}

/// The long form (`ba describe X --full`): the generated header, the summary, the facts the
/// schema cannot carry, then the parameter and result tables and the examples. Empty fields
/// print no section, so nothing says twice what the header or a table already says.
fn describe_text(spec: &CommandSpec) -> String {
    let mut text = String::new();
    text.push_str(&format!(
        "{}  [{}]  {}{}  plane: {}\n",
        spec.name,
        spec.category,
        if spec.mutating {
            "mutating"
        } else {
            "read-only"
        },
        if spec.returns_image { "  image" } else { "" },
        spec.plane.as_str()
    ));
    text.push_str(&format!("{}\n", spec.summary));
    if !spec.description.is_empty() {
        text.push_str(&format!("\n{}\n", spec.description));
    }
    text.push('\n');
    if !spec.side_effects.is_empty() {
        text.push_str(&format!("Side effects: {}\n", spec.side_effects));
    }
    text.push_str(&format!("Cost: {}\n\n", spec.cost_hint));

    text.push_str("Parameters:\n");
    text.push_str(&schema_table(&spec.params_schema, true));
    text.push('\n');
    text.push_str("Result fields:\n");
    text.push_str(&schema_table(&spec.result_schema, false));
    text.push('\n');
    text.push_str("Examples:\n");
    if spec.examples.is_empty() {
        text.push_str("  (none)\n");
    } else {
        for (index, example) in spec.examples.iter().enumerate() {
            text.push_str(&format!(
                "  {}. {}  - {}\n",
                index + 1,
                serde_json::to_string(&example.params).unwrap_or_else(|_| "{}".to_string()),
                example.note
            ));
        }
    }
    text
}

/// One row per property; with `expand_nested`, an object property's own properties follow it
/// as `name.key` rows, and an array of objects' item properties as `name[].key` (one level).
fn schema_table(schema: &Value, expand_nested: bool) -> String {
    let Some(properties) = schema.get("properties").and_then(|value| value.as_object()) else {
        return "  (none)\n".to_string();
    };
    if properties.is_empty() {
        return "  (none)\n".to_string();
    }
    let required_of = |schema: &Value| -> Vec<String> {
        schema
            .get("required")
            .and_then(|value| value.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default()
    };
    let required = required_of(schema);
    let mut rows: Vec<(String, &Value, bool)> = Vec::new();
    for (name, property) in properties {
        rows.push((name.clone(), property, required.contains(name)));
        let (owner, prefix) = match property.get("items") {
            Some(items) if items.get("properties").is_some() => (items, format!("{name}[]")),
            _ => (property, name.clone()),
        };
        let nested = owner.get("properties").and_then(|value| value.as_object());
        if let Some(nested) = nested.filter(|_| expand_nested) {
            let nested_required = required_of(owner);
            for (key, child) in nested {
                rows.push((
                    format!("{prefix}.{key}"),
                    child,
                    nested_required.contains(key),
                ));
            }
        }
    }
    let width = rows
        .iter()
        .map(|(name, _, _)| name.len())
        .max()
        .unwrap_or(0)
        .min(32);
    let mut text = String::new();
    for (name, property, is_required) in rows {
        // Every constraint the schema states, next to the type; the description only adds
        // what the schema cannot say.
        let mut facts = vec![property_type(property)];
        if is_required {
            facts.push("required".to_string());
        }
        if let Some(default) = property.get("default") {
            facts.push(format!("default={default}"));
        }
        if let Some(allowed) = property.get("enum").and_then(|value| value.as_array()) {
            let options: Vec<String> = allowed.iter().map(|item| item.to_string()).collect();
            facts.push(format!("one of [{}]", options.join(", ")));
        }
        for (keyword, label) in [
            ("minimum", "min"),
            ("maximum", "max"),
            ("minLength", "minLength"),
            ("maxLength", "maxLength"),
            ("minItems", "minItems"),
            ("maxItems", "maxItems"),
            ("pattern", "pattern"),
        ] {
            if let Some(value) = property.get(keyword) {
                facts.push(format!("{label}={value}"));
            }
        }
        // The title is the short phrase tools/list shows; the description adds the rest.
        let description = [property.get("title"), property.get("description")]
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(". ");
        text.push_str(&format!(
            "  {:<width$}  {}{}\n",
            name,
            facts.join("  "),
            if description.is_empty() {
                String::new()
            } else {
                format!("  - {description}")
            },
            width = width
        ));
    }
    text
}

fn property_type(property: &Value) -> String {
    if let Some(name) = property.get("type").and_then(|value| value.as_str()) {
        if name == "array" {
            let inner = property
                .get("items")
                .map(property_type)
                .unwrap_or_else(|| "any".to_string());
            return format!("array<{inner}>");
        }
        return name.to_string();
    }
    if let Some(names) = property.get("type").and_then(|value| value.as_array()) {
        return names
            .iter()
            .filter_map(|value| value.as_str())
            .collect::<Vec<_>>()
            .join("|");
    }
    if let Some(branches) = property
        .get("anyOf")
        .or_else(|| property.get("oneOf"))
        .and_then(|value| value.as_array())
    {
        let mut names: Vec<String> = Vec::new();
        for name in branches.iter().map(property_type) {
            if !names.contains(&name) {
                names.push(name);
            }
        }
        return names.join("|");
    }
    "any".to_string()
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guide_topics_are_complete_sections() {
        let guide = ba_spec::guide::guide();
        for name in [
            "Model",
            "Sessions",
            "The loop",
            "Trusting edits",
            "Actions, slots, keys",
            "Append from a library .blend",
            "Blender 5.3 itself",
            "Blood API",
            "Errors, jobs, config",
            "extensions",
            "edit",
            "farm",
            "physics",
        ] {
            let section = topic(&name.to_ascii_uppercase()).unwrap();
            assert!(section.starts_with(name));
            assert!(guide.contains(&format!("\n{section}\n")));
            assert!(!section.contains("\n\n"));
        }
        assert_eq!(topic("Renders").unwrap(), topic("The loop").unwrap());
        let cli = topic("cli").unwrap();
        assert!(cli.starts_with("CLI\n") && guide.ends_with(&cli));
        assert!(cli.contains("Config keys:") && !cli.contains("{config_keys}"));
        assert!(topic("MCP primer").is_err());
    }

    #[test]
    fn help_leads_with_blood_and_drops_dead_js_references() {
        let text = help_text();
        assert!(text.lines().count() <= 75, "help too long: {} lines", text.lines().count());
        assert!(text.contains("ba run scene.blood"), "{text}");
        assert!(text.contains("ba program.run"), "{text}");
        assert!(text.contains("ba guide"), "{text}");
        assert!(!text.contains("ba guide blood"), "{text}");
        assert!(text.contains("ba edit"), "{text}");
        assert!(!text.to_ascii_lowercase().contains("ffmpeg"), "{text}");
        assert!(!text.to_ascii_lowercase().contains("ffprobe"), "{text}");
        for forbidden in ["ba script", "scene.js", "ba.shape", "ba macro", "script <FILE"] {
            assert!(
                !text.contains(forbidden),
                "ba --help must not contain dead reference {forbidden:?}"
            );
        }
        assert!(STUDIO.contains("scene.blood"));
        assert!(STUDIO.contains("use baku;"));
        assert!(!STUDIO.contains("ba.session.reset()"));
    }

    #[test]
    fn full_guide_and_all_topics_contain_no_dead_js() {
        let forbidden = [
            "ba.shape",
            "bpy.ops",
            "script.run",
            "ba script",
            "scene.js",
            "D.objects",
            "await ba.",
        ];
        let mut texts = vec![
            ("STUDIO".to_owned(), STUDIO.to_owned()),
            ("guide".to_owned(), ba_spec::guide::guide()),
            ("mcp_primer".to_owned(), ba_spec::guide::mcp_primer().to_owned()),
        ];
        let names: Vec<String> = topics()
            .map(|(name, _)| name.to_owned())
            .chain(["CLI", "shape", "Renders"].into_iter().map(str::to_owned))
            .collect();
        for name in names {
            texts.push((name.clone(), topic(&name).unwrap_or_else(|e| panic!("{name}: {e:?}"))));
        }
        for (label, text) in texts {
            for needle in forbidden {
                assert!(
                    !text.contains(needle),
                    "{label} contains dead JS residue {needle:?}"
                );
            }
        }
    }
}
