//! ba edit: transactional video/audio project editing with clean typed CLI flags,
//! forwarded to `ba_edit::request` (and `ba_imaging` for standalone image sheets).

use crate::error::CliError;
use crate::output as out;
use crate::args::Globals;
use ba_protocol::platform::expand_home;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const EXPORT_HELP: &str = r#"ba edit export --project DIR --out DIR [--rev N] [--format take]
ba edit export --project reel --out check --audio-only [--stem ID | --stems ID,ID] [--rev N]
Audio-only writes audio.json and aligned 48 kHz stereo PCM24 WAVs, no pictures.
Includes stem FX, fades, automation, pan and ducking (even from unselected keys), before mastering.
Inspect an exported stem with: ba edit inspect --project check --audio stem-0.wav

Default full take:
Write a new baku.take/1 directory with take.json and sources.json.
Includes full selected takes, graded ZIP HALF plates, joins, holds and source events.
Render scene handles to the shared store first.
Stereo 48 kHz PCM24 stems include fades, automation and ducking before mastering.
Each stem starts at record sample zero."#;

pub(crate) const USAGE: &str = r#"Usage: ba edit <command> [flags]

Native video assembly, labeled contact sheets, multi-stem audio mixing,
BS.1770-4 mastering, and media/audio inspection (no external tools needed).

Commands:
  conform         Assemble image sequence + optional audio into a verified MP4
    --project DIR --images "frames/*.png" [--hold N] [--fps 24] [--size 1280x720]
    [--audio track.wav] [--fade-out-ms 25] [--lufs -16] [--true-peak -1.5]
    [--out shot.mp4] [--rev N] [--gpu auto|true|false]
  sheet           Build a review contact sheet (from project or image glob)
    --project DIR [--images "frames/*.png"] [--cols 3] [--rows 3] [--labels]
    [--out contact.png] [--rev N]
  stem set        Add or update a 48 kHz audio stem (with fades and ducking)
    --project DIR --id ID --role dialogue|music|sfx|ambience --source FILE
    [--at SAMPLES] [--gain-db DB] [--fade-in-ms MS] [--fade-out-ms MS]
    [--duck-by KEY_ID --duck-db DB] [--rev N] [--op-id KEY]
  stem remove     Remove an audio stem
    --project DIR --id ID [--rev N] [--op-id KEY]
  master          Set BS.1770-4 integrated loudness and true-peak ceiling
    --project DIR [--lufs -16] [--true-peak -1.5] [--rev N] [--op-id KEY]
  overlay set     Add or update a picture overlay (title/end card, watermark)
    --project DIR --id ID --path FILE --start FRAME --end FRAME
    [--fade-in N] [--fade-out N] [--z N] [--rev N] [--op-id KEY]
  overlay remove  Remove a picture overlay
    --project DIR --id ID [--rev N] [--op-id KEY]
  take pick       Select the active take for a shot
    --project DIR --shot SHOT --take TAKE [--rev N] [--op-id KEY]
  inspect         Inspect project, audio/video file levels, mix, or stem meters
    --project DIR [--audio FILE] [--mix] [--meter] [--shot ID] [--range A:B]
  init            Create a project: --project DIR [--fps 24 | --rate 24/1] [--size 1920x1080]
  build           Rebuild verified master MP4 (reuses unchanged GOPs): --project DIR [--rev N] [--out FILE]
  verify          Verify published master, audio and beats: --project DIR [--stems] [--rev N]
  sync            Import rendered takes: --project DIR [--pick-latest]
  resolve         Resolve a shot source: resolve SHOT [--source REL_BLEND]
  export          Export open take or audio-only stems (see: ba edit help export)
  summary | get | undo | redo | deltas | index | snapshot save|restore|diff

Examples:
  ba edit conform --project reel --images "frames/*.png" --fps 24 --size 1280x720 --audio mix.wav --fade-out-ms 25 --lufs -16 --out shot.mp4
  ba edit sheet --project reel --images "frames/*.png" --cols 3 --rows 3 --labels --out contact.png
  ba edit stem set --project reel --id vo --role dialogue --source voice.wav --at 24000
  ba edit stem set --project reel --id bed --role music --source music.wav --at 0 --gain-db -3 --fade-in-ms 10 --fade-out-ms 12 --duck-by vo --duck-db -18
  ba edit master --project reel --lufs -16 --true-peak -1.5
  ba edit overlay set --project reel --id card --path card.png --start 240 --end 312 --fade-in 6 --fade-out 6 --z 10
  ba edit take pick --project reel --shot impact --take hot
  ba edit build --project reel --out shot.mp4
  ba edit verify --project reel --stems
  ba edit inspect --project reel --audio shot.mp4
  ba edit inspect --project reel --mix --meter"#;

/// Focused help text for `ba describe edit.<sub>`.
pub(crate) fn subcommand_help(sub: &str) -> Option<&'static str> {
    Some(match sub {
        "conform" => concat!(
            "Usage: ba edit conform --project DIR --images \"frames/*.png\" [flags]\n\n",
            "Assemble an image sequence (PNG/EXR/JPG/WebP) and optional audio into a verified\n",
            "faststart MP4. Relative --images and --audio paths are resolved against --project\n",
            "first, then the current working directory (without allowing '..' traversal).\n\n",
            "Flags:\n",
            "  --project DIR        Project directory (created if missing; default '.')\n",
            "  --images GLOB|DIR    Image glob or directory (e.g. \"frames/*.png\")\n",
            "  --hold N             Extra frames to hold the final image\n",
            "  --fps N | --rate N/D Frame rate (default 24/1)\n",
            "  --size WxH           Canvas resolution (default 1920x1080)\n",
            "  --audio FILE         Optional audio track (e.g. mix.wav)\n",
            "  --fade-out-ms MS     Audio fade-out duration in milliseconds (requires --audio)\n",
            "  --lufs DB            BS.1770-4 integrated loudness target (e.g. -16)\n",
            "  --true-peak DBTP     True-peak ceiling in dBTP (e.g. -1.5)\n",
            "  --out FILE           Copy the built master MP4 to FILE\n",
            "  --rev N              Expected revision when replacing an existing conform\n",
            "  --gpu auto|true|false Enable or disable GPU encoding/compositing\n\n",
            "Example:\n",
            "  ba edit conform --project reel --images \"frames/*.png\" --fps 24 --size 1280x720 --audio mix.wav --fade-out-ms 25 --lufs -16 --out shot.mp4\n",
        ),
        "sheet" => concat!(
            "Usage: ba edit sheet --project DIR [--images \"frames/*.png\"] [--cols 3] [--rows 3] [--labels] [--out contact.png] [--rev N]\n\n",
            "Build a review contact sheet from an edit project or an image glob.\n",
        ),
        "stem" | "stem.set" => concat!(
            "Usage: ba edit stem set --project DIR --id ID --role dialogue|music|sfx|ambience --source FILE [flags]\n\n",
            "Add or update a 48 kHz audio stem (with fades and ducking).\n",
            "Flags: [--at SAMPLES] [--gain-db DB] [--fade-in-ms MS] [--fade-out-ms MS] [--duck-by KEY_ID --duck-db DB] [--rev N] [--op-id KEY]\n",
            "Remove with: ba edit stem remove --project DIR --id ID [--rev N] [--op-id KEY]\n",
        ),
        "stem.remove" => concat!(
            "Usage: ba edit stem remove --project DIR --id ID [--rev N] [--op-id KEY]\n\n",
            "Remove an audio stem from the project timeline.\n",
        ),
        "master" => concat!(
            "Usage: ba edit master --project DIR [--lufs -16] [--true-peak -1.5] [--rev N] [--op-id KEY]\n\n",
            "Set BS.1770-4 integrated loudness target and true-peak ceiling.\n",
        ),
        "overlay" | "overlay.set" => concat!(
            "Usage: ba edit overlay set --project DIR --id ID --path FILE --start FRAME --end FRAME [--fade-in N] [--fade-out N] [--z N] [--rev N] [--op-id KEY]\n\n",
            "Add or update a picture overlay (title/end card, watermark).\n",
            "Remove with: ba edit overlay remove --project DIR --id ID [--rev N] [--op-id KEY]\n",
        ),
        "overlay.remove" => concat!(
            "Usage: ba edit overlay remove --project DIR --id ID [--rev N] [--op-id KEY]\n\n",
            "Remove a picture overlay from the project timeline.\n",
        ),
        "take" | "take.pick" => concat!(
            "Usage: ba edit take pick --project DIR --shot SHOT --take TAKE [--rev N] [--op-id KEY]\n\n",
            "Select the active take for a shot.\n",
        ),
        "inspect" => concat!(
            "Usage: ba edit inspect --project DIR [--audio FILE] [--mix] [--meter] [--shot ID] [--range A:B]\n\n",
            "Inspect project state, audio/video file levels, mix, or per-stem meters.\n",
        ),
        "init" => concat!(
            "Usage: ba edit init --project DIR [--fps 24 | --rate 24/1] [--size 1920x1080]\n\n",
            "Create a new edit project directory.\n",
        ),
        "build" => concat!(
            "Usage: ba edit build --project DIR [--rev N] [--out FILE] [--gpu auto|true|false]\n\n",
            "Rebuild the verified faststart master MP4, reusing unchanged GOPs and audio.\n",
        ),
        "verify" => concat!(
            "Usage: ba edit verify --project DIR [--stems] [--rev N]\n\n",
            "Verify the published master MP4, audio levels, and beats.\n",
        ),
        "sync" => concat!(
            "Usage: ba edit sync --project DIR [--pick-latest]\n\n",
            "Import completed rendered takes into the edit project.\n",
        ),
        "resolve" => concat!(
            "Usage: ba edit resolve SHOT [--project DIR] [--source REL_BLEND]\n\n",
            "Resolve a shot's source .blend path.\n",
        ),
        "export" => EXPORT_HELP,
        "mix" => ba_edit::MIX_HELP,
        "summary" | "get" | "undo" | "redo" | "deltas" | "index" | "snapshot"
        | "snapshot.save" | "snapshot.restore" | "snapshot.diff" => USAGE,
        _ => return None,
    })
}

struct ImageSheetSpec {
    project: PathBuf,
    images: String,
    cols: usize,
    rows: Option<usize>,
    labels: bool,
    out: PathBuf,
}

enum ParsedEdit {
    Help,
    Request {
        project: PathBuf,
        input: Value,
        copy_out: Option<PathBuf>,
        auto_apply_meta: bool,
    },
    ImageSheet(ImageSheetSpec),
}

fn bad(message: impl Into<String>) -> CliError {
    CliError::parse(message).with_hint(USAGE)
}

fn parse_rate_or_fps(value: &str, flag: &str) -> Result<Value, CliError> {
    if value.contains('/') {
        pair(value, '/', flag)
    } else {
        let fps = number(value, flag)?;
        if fps == 0 {
            return Err(bad(format!("--{flag} must be positive")));
        }
        Ok(json!([fps, 1]))
    }
}

fn float_num(value: &str, flag: &str) -> Result<f64, CliError> {
    let v: f64 = value
        .parse()
        .map_err(|_| bad(format!("--{flag} needs a number")))?;
    if !v.is_finite() {
        return Err(bad(format!("--{flag} must be finite")));
    }
    Ok(v)
}

fn signed_num(value: &str, flag: &str) -> Result<i64, CliError> {
    value
        .parse()
        .map_err(|_| bad(format!("--{flag} needs an integer")))
}

fn parse_edit(tokens: &[String]) -> Result<ParsedEdit, CliError> {
    if tokens.iter().any(|s| matches!(s.as_str(), "-h" | "--help")) {
        return Ok(ParsedEdit::Help);
    }
    if let [help, op] = tokens
        && help == "help"
    {
        return Ok(ParsedEdit::Request {
            project: PathBuf::from("."),
            input: json!({"action":"help","args":{"op":op}}),
            copy_out: None,
            auto_apply_meta: false,
        });
    }
    let first = tokens.first().map_or("", String::as_str);
    let mut i = 1;
    let mut raw_action = first.to_ascii_lowercase();
    if matches!(raw_action.as_str(), "snapshot" | "stem" | "overlay" | "take") {
        let sub = tokens
            .get(1)
            .filter(|s| !s.starts_with('-'))
            .ok_or_else(|| match raw_action.as_str() {
                "snapshot" => bad("snapshot needs save, restore or diff"),
                "stem" => bad("stem needs set or remove"),
                "overlay" => bad("overlay needs set or remove"),
                "take" => bad("take needs pick"),
                _ => bad("missing subcommand"),
            })?
            .to_ascii_lowercase();
        raw_action = format!("{raw_action}.{sub}");
        i += 1;
    }
    let is_conform = raw_action == "conform";
    let typed_op = match raw_action.as_str() {
        "stem.set" | "stem.remove" | "master" | "mastering.set" | "overlay.set"
        | "overlay.remove" | "take.pick" => Some(raw_action.clone()),
        _ => None,
    };
    let action = match raw_action.as_str() {
        "sync" | "--sync" => "sync".to_string(),
        "resolve" => raw_action,
        "" | "help" | "-h" | "--help" => return Ok(ParsedEdit::Help),
        "show" | "inspect" => "get".to_string(),
        "conform" => "build".to_string(),
        "export" => raw_action,
        _ if typed_op.is_some() => "apply".to_string(),
        a if ba_edit::ACTIONS.contains(&a) => raw_action,
        other => return Err(bad(format!("unknown edit action '{other}'"))),
    };
    let mut flags = HashMap::new();
    if action == "resolve"
        && let Some(shot) = tokens.get(i).filter(|v| !v.starts_with('-'))
    {
        flags.insert("shot".to_string(), shot.clone());
        i += 1;
    }
    if action.starts_with("snapshot.")
        && let Some(label) = tokens.get(i).filter(|s| !s.starts_with('-'))
    {
        flags.insert("name".to_string(), label.clone());
        i += 1;
    }
    while i < tokens.len() {
        let token = &tokens[i];
        let Some(flag) = token.strip_prefix("--") else {
            return Err(bad(format!("unexpected argument '{token}'")));
        };
        let (name, inline) = flag.split_once('=').unwrap_or((flag, ""));
        if action == "verify" && name == "stems" && flag != name {
            return Err(bad("--stems takes no value"));
        }
        let is_bool_switch = flag == "pick-latest"
            || (action == "verify" && flag == "stems")
            || (action == "sheet" && flag == "labels")
            || (action == "get" && matches!(flag, "mix" | "meter"))
            || (flag == "gpu" && tokens.get(i + 1).is_none_or(|s| s.starts_with("--")));
        let value = if is_bool_switch {
            Some("true".to_owned())
        } else if action == "export" && name == "audio-only" {
            if flag != name {
                return Err(bad("--audio-only takes no value"));
            }
            Some("true".to_string())
        } else if inline.is_empty() {
            i += 1;
            tokens.get(i).cloned()
        } else {
            Some(inline.to_string())
        };
        let value = value
            .filter(|v| !v.is_empty() && (v == "-" || !v.starts_with("--")))
            .ok_or_else(|| bad(format!("--{name} needs a value")))?;
        if flags.insert(name.to_string(), value).is_some() {
            return Err(bad(format!("--{name} given more than once")));
        }
        i += 1;
    }

    let project = match flags.remove("project") {
        Some(value) => project_path(&value),
        None => std::env::current_dir()
            .map_err(|e| bad(format!("cannot read the current directory: {e}")))?,
    };

    // Standalone image-glob contact sheet: `ba edit sheet --images "frames/*.png" ... --out contact.png`
    if action == "sheet"
        && let Some(images) = flags.remove("images")
    {
        let cols = flags
            .remove("cols")
            .map(|v| number(&v, "cols"))
            .transpose()?
            .unwrap_or(0) as usize;
        let rows = flags
            .remove("rows")
            .map(|v| number(&v, "rows"))
            .transpose()?
            .map(|r| r as usize);
        let labels = flags.remove("labels").is_some_and(|v| v != "false");
        let out = flags
            .remove("out")
            .map(|p| expand_home(&p))
            .unwrap_or_else(|| PathBuf::from("contact.png"));
        if let Some(name) = flags.keys().next() {
            return Err(bad(format!("unknown flag '--{name}'")));
        }
        return Ok(ParsedEdit::ImageSheet(ImageSheetSpec {
            project,
            images,
            cols,
            rows,
            labels,
            out,
        }));
    }

    // Typed non-JSON mutation subcommands -> atomic `apply` with 1 op.
    if let Some(op_name) = typed_op {
        let rev = flags.remove("rev").map(|v| number(&v, "rev")).transpose()?;
        let op_id = flags.remove("op-id");
        let op = match op_name.as_str() {
            "stem.set" => {
                let id = flags
                    .remove("id")
                    .ok_or_else(|| bad("stem set requires --id"))?;
                let source = flags
                    .remove("source")
                    .ok_or_else(|| bad("stem set requires --source"))?;
                let mut stem = Map::new();
                stem.insert("id".into(), json!(id));
                stem.insert("source".into(), json!(source));
                if let Some(role) = flags.remove("role") {
                    stem.insert("role".into(), json!(role));
                }
                if let Some(at) = flags.remove("at") {
                    stem.insert("at".into(), json!(signed_num(&at, "at")?));
                }
                if let Some(gain) = flags.remove("gain-db") {
                    stem.insert("gain_db".into(), json!(float_num(&gain, "gain-db")?));
                }
                if let Some(fi) = flags.remove("fade-in-ms") {
                    stem.insert("fade_in_ms".into(), json!(number(&fi, "fade-in-ms")?));
                }
                if let Some(fo) = flags.remove("fade-out-ms") {
                    stem.insert("fade_out_ms".into(), json!(number(&fo, "fade-out-ms")?));
                }
                let duck_by = flags.remove("duck-by");
                let duck_db = flags.remove("duck-db");
                if duck_by.is_some() || duck_db.is_some() {
                    let key = duck_by.ok_or_else(|| bad("--duck-db requires --duck-by"))?;
                    let mut duck = Map::new();
                    duck.insert("key".into(), json!(key));
                    if let Some(db) = duck_db {
                        duck.insert("duck_db".into(), json!(float_num(&db, "duck-db")?));
                    }
                    stem.insert("duck".into(), Value::Object(duck));
                }
                json!({"op": "stem.set", "stem": Value::Object(stem)})
            }
            "stem.remove" => {
                let id = flags
                    .remove("id")
                    .ok_or_else(|| bad("stem remove requires --id"))?;
                json!({"op": "stem.remove", "stem": id})
            }
            "master" | "mastering.set" => {
                let mut m = Map::new();
                if let Some(lufs) = flags.remove("lufs") {
                    m.insert("loudness_lufs".into(), json!(float_num(&lufs, "lufs")?));
                }
                if let Some(tp) = flags.remove("true-peak") {
                    m.insert("true_peak_dbtp".into(), json!(float_num(&tp, "true-peak")?));
                }
                if m.is_empty() {
                    return Err(bad("master requires --lufs and/or --true-peak"));
                }
                json!({"op": "mastering.set", "mastering": Value::Object(m)})
            }
            "overlay.set" => {
                let id = flags
                    .remove("id")
                    .ok_or_else(|| bad("overlay set requires --id"))?;
                let path = flags
                    .remove("path")
                    .ok_or_else(|| bad("overlay set requires --path"))?;
                let start = number(
                    &flags
                        .remove("start")
                        .ok_or_else(|| bad("overlay set requires --start"))?,
                    "start",
                )?;
                let end = number(
                    &flags
                        .remove("end")
                        .ok_or_else(|| bad("overlay set requires --end"))?,
                    "end",
                )?;
                let mut ov = Map::new();
                ov.insert("op".into(), json!("overlay.set"));
                ov.insert("id".into(), json!(id));
                ov.insert("path".into(), json!(path));
                ov.insert("at".into(), json!([start, end]));
                if let Some(fi) = flags.remove("fade-in") {
                    ov.insert("fade_in".into(), json!(number(&fi, "fade-in")?));
                }
                if let Some(fo) = flags.remove("fade-out") {
                    ov.insert("fade_out".into(), json!(number(&fo, "fade-out")?));
                }
                if let Some(z) = flags.remove("z") {
                    ov.insert("z".into(), json!(signed_num(&z, "z")?));
                }
                Value::Object(ov)
            }
            "overlay.remove" => {
                let id = flags
                    .remove("id")
                    .ok_or_else(|| bad("overlay remove requires --id"))?;
                json!({"op": "overlay.remove", "id": id})
            }
            "take.pick" => {
                let shot = flags
                    .remove("shot")
                    .ok_or_else(|| bad("take pick requires --shot"))?;
                let take = flags
                    .remove("take")
                    .ok_or_else(|| bad("take pick requires --take"))?;
                json!({"op": "take.pick", "shot": shot, "take": take})
            }
            _ => unreachable!(),
        };
        if let Some(name) = flags.keys().next() {
            return Err(bad(format!("unknown flag '--{name}'")));
        }
        let input = compact(json!({
            "action": "apply",
            "rev": rev,
            "id": op_id,
            "args": { "ops": [op] },
        }));
        return Ok(ParsedEdit::Request {
            project,
            input,
            copy_out: None,
            auto_apply_meta: true,
        });
    }

    let destination = if action == "export" {
        if flags.contains_key("audio-only") && flags.contains_key("format") {
            return Err(bad("choose --audio-only or --format take"));
        }
        if flags.remove("format").is_some_and(|f| f != "take") {
            return Err(bad("export supports --format take"));
        }
        flags.remove("out").map(|p| expand_home(&p))
    } else {
        None
    };
    let copy_out = if matches!(action.as_str(), "build" | "sheet") {
        flags.remove("out").map(|p| expand_home(&p))
    } else {
        None
    };

    let rate = match (flags.remove("rate"), flags.remove("fps")) {
        (Some(_), Some(_)) => return Err(bad("choose --fps or --rate, not both")),
        (Some(r), None) => Some(pair(&r, '/', "rate")?),
        (None, Some(f)) => Some(parse_rate_or_fps(&f, "fps")?),
        (None, None) => None,
    };

    let mut args = json!({
        "out":destination,
        "ops": flags.remove("ops").map(|v| json_arg(&v, "ops")).transpose()?,
        "timeline": flags.remove("timeline").map(|v| json_arg(&v, "timeline")).transpose()?,
        "rate": rate,
        "canvas": flags.remove("size").map(|v| pair(&v, 'x', "size")).transpose()?,
        "range": flags.remove("range").map(|v| pair(&v, ':', "range")).transpose()?,
        "limit": flags.remove("limit").map(|v| number(&v, "limit")).transpose()?,
        "after": flags.remove("after").map(|v| number(&v, "after")).transpose()?,
        "cursor": flags.remove("cursor"),
        "shot": flags.remove("shot"),
        "sequence":flags.remove("sequence"),
        "scene":flags.remove("scene"),
        "media":flags.remove("media"),
        "name":flags.remove("name"),
        "other":flags.remove("other"),
        "step":flags.remove("step").map(|v|number(&v,"step")).transpose()?,
    });

    if is_conform {
        let images = flags.remove("images");
        let hold = flags
            .remove("hold")
            .map(|v| number(&v, "hold"))
            .transpose()?;
        if let Some(images) = images {
            let mut clip = Map::new();
            clip.insert("images".into(), json!(images));
            if let Some(h) = hold {
                clip.insert("hold_frames".into(), json!(h));
            }
            args["clips"] = json!([Value::Object(clip)]);
        } else if hold.is_some() {
            return Err(bad("--hold requires --images"));
        }
        let audio = flags.remove("audio");
        let fade_out_ms = flags
            .remove("fade-out-ms")
            .map(|v| number(&v, "fade-out-ms"))
            .transpose()?;
        if let Some(path) = audio {
            let mut a = Map::new();
            a.insert("path".into(), json!(path));
            if let Some(ms) = fade_out_ms {
                a.insert("fade_out_ms".into(), json!(ms));
            }
            args["audio"] = Value::Object(a);
        } else if fade_out_ms.is_some() {
            return Err(bad("--fade-out-ms requires --audio"));
        }
        let lufs = flags
            .remove("lufs")
            .map(|v| float_num(&v, "lufs"))
            .transpose()?;
        let tp = flags
            .remove("true-peak")
            .map(|v| float_num(&v, "true-peak"))
            .transpose()?;
        if lufs.is_some() || tp.is_some() {
            let mut m = Map::new();
            if let Some(v) = lufs {
                m.insert("loudness_lufs".into(), json!(v));
            }
            if let Some(v) = tp {
                m.insert("true_peak_dbtp".into(), json!(v));
            }
            args["mastering"] = Value::Object(m);
        }
    }
    if action == "get" {
        if let Some(audio) = flags.remove("audio") {
            args["audio"] = json!(audio);
        }
        if flags.remove("mix").is_some() {
            args["mix"] = json!(true);
        }
        if flags.remove("meter").is_some() {
            args["meter"] = json!(true);
        }
    }
    if action == "verify" && flags.remove("stems").is_some() {
        args["stems"] = json!(true);
    }
    if action == "resolve"
        && let Some(source) = flags.remove("source")
    {
        args["source"] = json!(source);
    }
    if action == "sync" && flags.remove("pick-latest").is_some() {
        args["pick_latest"] = json!(true);
    }
    if action == "export" {
        if flags.remove("audio-only").is_some() {
            args["audio_only"] = json!(true);
        }
        let ids = match (flags.remove("stem"), flags.remove("stems")) {
            (Some(_), Some(_)) => return Err(bad("choose --stem or --stems")),
            (Some(id), None) => Some(vec![id]),
            (None, Some(list)) => Some(list.split(',').map(|id| id.trim().to_owned()).collect()),
            (None, None) => None,
        };
        if let Some(ids) = ids {
            args["stems"] = json!(ids);
        }
    }
    // Legacy --args remains silently accepted for compatibility with existing callers.
    if let Some(raw) = flags.remove("args") {
        let Value::Object(map) = json_arg(&raw, "args")? else {
            return Err(bad("--args takes a JSON object"));
        };
        if let Value::Object(args) = &mut args {
            for (name, value) in map {
                if args.get(&name).is_some_and(|v| !v.is_null()) {
                    return Err(bad(format!("duplicate argument '{name}'")));
                }
                args.insert(name, value);
            }
        }
    }
    let mut args = compact(args);
    if is_conform {
        args = json!({"conform": args});
    }
    let gpu = match flags.remove("gpu").as_deref() {
        None => None,
        Some(_) if !matches!(action.as_str(), "build" | "export") => {
            return Err(bad("--gpu requires build, conform or export"));
        }
        Some(s) if s.eq_ignore_ascii_case("auto") => None,
        Some("true") => Some(true),
        Some("false") => Some(false),
        _ => return Err(bad("--gpu requires auto, true or false")),
    };
    let input = compact(json!({
        "gpu":gpu,
        "action": action,
        "rev": flags.remove("rev").map(|v| number(&v, "rev")).transpose()?,
        "id": flags.remove("id"),
        "args": args,
    }));
    if let Some(name) = flags.keys().next() {
        return Err(bad(format!("unknown flag '--{name}'")));
    }
    let project = if matches!(action.as_str(), "verify" | "resolve") {
        ba_edit::lineage::edit_directory(&project).map_err(failure)?
    } else {
        project
    };
    Ok(ParsedEdit::Request {
        project,
        input,
        copy_out,
        auto_apply_meta: false,
    })
}

#[cfg(feature = "test-hooks")]
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum ParsedEditSummary {
    Help,
    Request {
        project: PathBuf,
        input: Value,
        copy_out: Option<PathBuf>,
    },
    ImageSheet {
        project: PathBuf,
        images: String,
        cols: usize,
        rows: Option<usize>,
        labels: bool,
        out: PathBuf,
    },
}

#[cfg(feature = "test-hooks")]
#[allow(dead_code)]
pub fn parse_edit_for_test(tokens: &[String]) -> Result<ParsedEditSummary, CliError> {
    Ok(match parse_edit(tokens)? {
        ParsedEdit::Help => ParsedEditSummary::Help,
        ParsedEdit::Request {
            project,
            input,
            copy_out,
            ..
        } => ParsedEditSummary::Request {
            project,
            input,
            copy_out,
        },
        ParsedEdit::ImageSheet(s) => ParsedEditSummary::ImageSheet {
            project: s.project,
            images: s.images,
            cols: s.cols,
            rows: s.rows,
            labels: s.labels,
            out: s.out,
        },
    })
}

#[cfg(feature = "test-hooks")]
#[allow(dead_code)]
pub fn usage_text() -> (&'static str, &'static str) {
    (USAGE, EXPORT_HELP)
}

#[cfg(test)]
fn request(tokens: &[String]) -> Result<Option<(PathBuf, Value)>, CliError> {
    match parse_edit(tokens)? {
        ParsedEdit::Help => Ok(None),
        ParsedEdit::Request { project, input, .. } => Ok(Some((project, input))),
        ParsedEdit::ImageSheet(_) => Err(bad("expected request, got image sheet")),
    }
}

fn run_image_sheet(spec: ImageSheetSpec) -> Result<Value, CliError> {
    use ba_imaging::{ContactSheetOptions, ContactSheetTile, compose_contact_sheet_with};
    use ba_imaging::sequence::{frame_from_file_name, wildcard_match};

    let raw = Path::new(&spec.images);
    let (dir, pattern) = if raw.is_absolute() {
        let parent = raw.parent().unwrap_or(Path::new("/")).to_path_buf();
        let pat = raw
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("*")
            .to_owned();
        (parent, pat)
    } else if let Some((d, pat)) = spec.images.rsplit_once('/') {
        let base = spec.project.join(d);
        let dir = if base.is_dir() {
            base
        } else {
            PathBuf::from(d)
        };
        (dir, pat.to_owned())
    } else {
        (spec.project.clone(), spec.images.clone())
    };
    let mut matches: Vec<(Option<i64>, String, PathBuf)> = Vec::new();
    let entries = std::fs::read_dir(&dir)
        .map_err(|e| failure(format!("reading '{}': {e}", dir.display())))?;
    for entry in entries {
        let entry = entry.map_err(failure)?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if wildcard_match(&pattern, &name) {
            let frame = frame_from_file_name(&path).map(i64::from);
            matches.push((frame, name, path));
        }
    }
    matches.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    if matches.is_empty() {
        return Err(failure(format!(
            "no images matched '{}' in '{}'",
            spec.images,
            dir.display()
        )));
    }
    if let Some(rows) = spec.rows
        && spec.cols > 0
    {
        let cap = spec.cols.saturating_mul(rows).max(1);
        if matches.len() > cap {
            let total = matches.len();
            let sampled: Vec<_> = (0..cap)
                .map(|idx| {
                    let pos = if cap == 1 {
                        0
                    } else {
                        idx * (total - 1) / (cap - 1)
                    };
                    matches[pos].clone()
                })
                .collect();
            matches = sampled;
        }
    }
    let tiles: Vec<ContactSheetTile> = matches
        .into_iter()
        .map(|(_, name, path)| ContactSheetTile::with_label(path, name))
        .collect();
    let opts = ContactSheetOptions {
        cols: spec.cols,
        border: 4,
        draw_labels: spec.labels,
        ..ContactSheetOptions::default()
    };
    let info = compose_contact_sheet_with(&tiles, &opts, &spec.out).map_err(failure)?;
    Ok(json!({
        "ok": true,
        "contact": info.path,
        "out": info.path,
        "width": info.width,
        "height": info.height,
        "cols": info.cols,
        "rows": info.rows,
        "tiles": info.tiles,
        "bytes": info.bytes,
    }))
}

fn compact(value: Value) -> Value {
    match value {
        Value::Object(mut map) => {
            map.retain(|_, value| !value.is_null());
            Value::Object(map)
        }
        other => other,
    }
}
fn number(value: &str, flag: &str) -> Result<u64, CliError> {
    value
        .parse()
        .map_err(|_| bad(format!("--{flag} needs a number")))
}
fn pair(value: &str, sep: char, flag: &str) -> Result<Value, CliError> {
    let split = value.split_once(sep);
    let (a, b) = split.ok_or_else(|| bad(format!("--{flag}: NUM{sep}NUM")))?;
    Ok(json!([number(a, flag)?, number(b, flag)?]))
}
fn project_path(value: &str) -> PathBuf {
    let path = expand_home(value);
    let timeline = path.file_name().is_some_and(|name| name == "project.json");
    let parent = path.parent().filter(|_| timeline);
    parent.map_or(path.clone(), |p| Path::new(".").join(p))
}
fn json_arg(value: &str, flag: &str) -> Result<Value, CliError> {
    let text = match value {
        "-" => {
            std::io::read_to_string(std::io::stdin()).map_err(|e| bad(format!("--{flag}: {e}")))?
        }
        _ if value.starts_with('@') => std::fs::read_to_string(expand_home(&value[1..]))
            .map_err(|e| bad(format!("--{flag}: {e}")))?,
        _ => value.to_string(),
    };
    serde_json::from_str(&text).map_err(|e| bad(format!("--{flag}: invalid JSON: {e}")))
}
fn failure(error: impl std::fmt::Display) -> CliError {
    CliError::new("INVALID_STATE", format!("edit failed: {error:#}")).with_hint("See ba edit --help.")
}

fn export(project: PathBuf, mut input: Value) -> Result<Value, CliError> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Export {
        out: PathBuf,
        #[serde(default)]
        audio_only: bool,
        #[serde(default)]
        stems: Vec<String>,
    }
    if input.get("id").is_some() {
        return Err(bad("export does not accept --id"));
    }
    let args: Export = serde_json::from_value(input["args"].take())
        .map_err(|e| bad(format!("export requires --out DIR: {e}")))?;
    if !args.audio_only && !args.stems.is_empty() {
        return Err(bad("--stem and --stems require --audio-only"));
    }
    let p = ba_edit::Project::open(project)
        .map_err(failure)?
        .with_gpu(input["gpu"].as_bool().unwrap_or(true));
    let rev = input["rev"].as_u64();
    if args.audio_only {
        p.export_audio(&args.out, rev, &args.stems)
    } else {
        p.export_take(&args.out, rev)
    }
    .map_err(failure)
}

fn copy_output_artifact(value: &mut Value, dst: &Path) -> Result<(), CliError> {
    let src = if let Some(contact) = value.get("contact").and_then(Value::as_str) {
        Some(PathBuf::from(contact))
    } else if let Some(dir) = value.get("directory").and_then(Value::as_str)
        && let Some(file) = value
            .get("movies")
            .and_then(Value::as_array)
            .and_then(|m| m.first())
            .and_then(|m| m.get("file"))
            .and_then(Value::as_str)
    {
        Some(Path::new(dir).join(file))
    } else {
        None
    };
    let Some(src) = src else {
        return Err(failure("no output movie or contact sheet produced to copy to --out"));
    };
    if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(failure)?;
    }
    std::fs::copy(&src, dst).map_err(|e| {
        failure(format!(
            "copying '{}' to '{}': {e}",
            src.display(),
            dst.display()
        ))
    })?;
    value["out"] = json!(dst);
    Ok(())
}

/// Run ba edit and return the exit status.
pub(crate) fn run(globals: &Globals, tokens: &[String]) -> i32 {
    if let [help, topic] = tokens
        && help == "help"
        && topic == "mix"
    {
        out::print_text(ba_edit::MIX_HELP);
        return 0;
    }
    if matches!(tokens,[help,topic] if help=="help" && topic=="export")
        || (tokens.first().is_some_and(|action| action == "export")
            && tokens.iter().any(|t| matches!(t.as_str(), "-h" | "--help")))
    {
        out::print_text(EXPORT_HELP);
        return 0;
    }
    let result = match parse_edit(tokens) {
        Ok(ParsedEdit::Help) => {
            out::print_text(USAGE);
            return 0;
        }
        Ok(ParsedEdit::ImageSheet(spec)) => run_image_sheet(spec),
        Ok(ParsedEdit::Request {
            project,
            mut input,
            copy_out,
            auto_apply_meta,
        }) => (|| -> Result<Value, CliError> {
            if (input["action"] == "init"
                || (input["action"] == "build" && input["args"].get("conform").is_some()))
                && let Err(e) = std::fs::create_dir_all(&project)
            {
                return Err(failure(e));
            }
            if auto_apply_meta {
                if input.get("rev").is_none() {
                    let p = ba_edit::Project::open(&project).map_err(failure)?;
                    let rev = p.snapshot().map_err(failure)?.revision;
                    input["rev"] = json!(rev);
                }
                if input.get("id").is_none() {
                    let nanos = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map_or(0, |d| d.as_nanos());
                    let rev = input["rev"].as_u64().unwrap_or(0);
                    input["id"] = json!(format!("cli-r{rev}-{}-{nanos}", std::process::id()));
                }
            }
            let mut val = if input["action"] == "export" {
                export(project, input)?
            } else if input["action"] == "build" && input["args"].get("conform").is_some() {
                let cwd = std::env::current_dir().ok();
                ba_edit::request_with_media_root(&project, cwd.as_deref(), input).map_err(failure)?
            } else {
                ba_edit::request(&project, input).map_err(failure)?
            };
            if let Some(dst) = copy_out {
                copy_output_artifact(&mut val, &dst)?;
            }
            Ok(val)
        })(),
        Err(error) => Err(error),
    };
    match result {
        Ok(value) => {
            out::print_json(&value, globals.pretty);
            if value["ok"] == false {
                ba_mcp::result::EXIT_CHECK_FAILED
            } else {
                0
            }
        }
        Err(error) => {
            out::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

#[cfg(test)]
#[test]
fn parses_flags_and_rejects_repeats() {
    let flags = ["apply", "--rev", "42", "--rate", "24/1"];
    let (_, value) = request(&flags.map(String::from)).unwrap().unwrap();
    assert_eq!(value["rev"], json!(42));
    assert_eq!(value["args"]["rate"], json!([24, 1]));
    assert!(request(&["get", "--rev", "1", "--rev", "2"].map(String::from)).is_err());
}

#[cfg(test)]
#[test]
fn conform_keeps_revision_outside_the_cut_and_rejects_ambiguous_rates() {
    let flags = [
        "conform",
        "--rev",
        "2",
        "--rate",
        "30000/1001",
        "--args",
        r#"{"clips":[{"still":"card.png","duration":30}]}"#,
    ];
    let (_, input) = request(&flags.map(String::from)).unwrap().unwrap();
    assert_eq!(
        input,
        json!({"action":"build","rev":2,"args":{"conform":{
            "rate":[30000,1001],"clips":[{"still":"card.png","duration":30}]
        }}})
    );
    let flags = ["conform", "--rate", "24/1", "--args", r#"{"rate":[25,1]}"#];
    assert!(request(&flags.map(String::from)).is_err());
}

#[cfg(test)]
#[test]
fn typed_edit_subcommands_require_zero_json() {
    let (_, conform) = request(
        &[
            "conform", "--project", "reel", "--images", "frames/*.png", "--hold", "12", "--fps",
            "24", "--size", "1280x720", "--audio", "track.wav", "--fade-out-ms", "25", "--lufs",
            "-16", "--out", "shot.mp4",
        ]
        .map(String::from),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        conform,
        json!({
            "action": "build",
            "args": {
                "conform": {
                    "rate": [24, 1],
                    "canvas": [1280, 720],
                    "clips": [{"images": "frames/*.png", "hold_frames": 12}],
                    "audio": {"path": "track.wav", "fade_out_ms": 25},
                    "mastering": {"loudness_lufs": -16.0}
                }
            }
        })
    );

    let (_, stem) = request(
        &[
            "stem", "set", "--project", "reel", "--id", "bed", "--role", "music", "--source",
            "music.wav", "--at", "24000", "--gain-db", "-3", "--fade-in-ms", "10",
            "--fade-out-ms", "12", "--duck-by", "vo", "--duck-db", "-18",
        ]
        .map(String::from),
    )
    .unwrap()
    .unwrap();
    assert_eq!(stem["action"], "apply");
    assert_eq!(
        stem["args"]["ops"][0],
        json!({
            "op": "stem.set",
            "stem": {
                "id": "bed",
                "role": "music",
                "source": "music.wav",
                "at": 24000,
                "gain_db": -3.0,
                "fade_in_ms": 10,
                "fade_out_ms": 12,
                "duck": {"key": "vo", "duck_db": -18.0}
            }
        })
    );

    let (_, rm) = request(&["stem", "remove", "--id", "bed"].map(String::from))
        .unwrap()
        .unwrap();
    assert_eq!(rm["args"]["ops"][0], json!({"op": "stem.remove", "stem": "bed"}));

    let (_, master) = request(&["master", "--lufs", "-16", "--true-peak", "-1.5"].map(String::from))
        .unwrap()
        .unwrap();
    assert_eq!(
        master["args"]["ops"][0],
        json!({"op": "mastering.set", "mastering": {"loudness_lufs": -16.0, "true_peak_dbtp": -1.5}})
    );

    let (_, ov) = request(
        &[
            "overlay", "set", "--id", "card", "--path", "card.png", "--start", "240", "--end",
            "312", "--fade-in", "6", "--fade-out", "6", "--z", "10",
        ]
        .map(String::from),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        ov["args"]["ops"][0],
        json!({"op": "overlay.set", "id": "card", "path": "card.png", "at": [240, 312], "fade_in": 6, "fade_out": 6, "z": 10})
    );

    let (_, pick) = request(&["take", "pick", "--shot", "impact", "--take", "hot"].map(String::from))
        .unwrap()
        .unwrap();
    assert_eq!(
        pick["args"]["ops"][0],
        json!({"op": "take.pick", "shot": "impact", "take": "hot"})
    );

    let (_, insp) = request(&["inspect", "--audio", "film.mp4"].map(String::from))
        .unwrap()
        .unwrap();
    assert_eq!(insp, json!({"action": "get", "args": {"audio": "film.mp4"}}));

    let (_, mix) = request(&["inspect", "--mix", "--meter"].map(String::from))
        .unwrap()
        .unwrap();
    assert_eq!(mix, json!({"action": "get", "args": {"mix": true, "meter": true}}));

    assert!(!USAGE.contains("--args"));
    assert!(!USAGE.contains("--ops"));
    assert!(!USAGE.contains('{'));
    assert!(!EXPORT_HELP.contains("--args"));
}

#[test]
fn verify_stems_is_a_switch_only_on_verify() {
    let (_, input) = request(&["verify", "--stems", "--rev", "3"].map(String::from))
        .unwrap()
        .unwrap();
    assert_eq!(
        input,
        json!({"action":"verify","args":{"stems":true},"rev":3})
    );
    assert!(request(&["verify", "--stems=false"].map(String::from)).is_err());
    let (_, export) = request(&["export", "--stems", "a,b"].map(String::from))
        .unwrap()
        .unwrap();
    assert_eq!(export["args"]["stems"], json!(["a", "b"]));
}
