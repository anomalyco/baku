//! Compact serde adapter for local clients. The typed API is the authority;
//! no argument may change the bound project or execute an arbitrary recipe.
use crate::{Op, Project, Range, Timeline, time::Rate};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, from_value, json, to_value};
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    action: String,
    gpu: Option<bool>,
    rev: Option<u64>,
    id: Option<String>,
    #[serde(default = "empty")]
    args: Value,
}
fn empty() -> Value {
    json!({})
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Init {
    rate: Option<Rate>,
    canvas: Option<[u32; 2]>,
    timeline: Option<Timeline>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct View {
    sequence: Option<String>,
    shot: Option<String>,
    range: Option<Range>,
    cursor: Option<String>,
    limit: Option<usize>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BuildArgs {
    conform: crate::conform::Conform,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    ops: Vec<Op>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Changes {
    after: u64,
    limit: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    step: Option<u32>,
    media: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Named {
    name: String,
    other: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Inspect {
    scene: Option<String>,
    media: Option<String>,
}

pub const ACTIONS: &[&str] = &[
    "resolve",
    "sync",
    "help",
    "init",
    "summary",
    "project.open",
    "project.summary",
    "edit.get",
    "media.index",
    "get",
    "apply",
    "undo",
    "redo",
    "snapshot.save",
    "snapshot.restore",
    "snapshot.diff",
    "deltas",
    "build",
    "verify",
    "sheet",
    "index",
];

fn help() -> Value {
    json!({
        "schema":crate::PROJECT_SCHEMA,
        "help":"args: {op} gives one operation example; all paths are relative to project.json",
        "actions":{"init":"args: rate [p,q], canvas [w,h] or timeline",
            "summary":"project catalog; args?: scene or media ID for provenance",
            "sync":"register complete disk takes; args?: pick_latest (default false)",
            "resolve":"shot → verified canonical source; optional source: a previously recorded project-relative .blend to restore",
            "get":"args?: sequence, range [start,end), cursor, shot, limit; or {audio: path} (alias: wav) for levels; or {mix:true} for cue and master settings; meter:true for stem levels; windows or step_ms for file/mix slices (help mix)",
            "apply":"rev, id, args: {ops:[...]} (atomic; replay by id)",
            "undo / redo":"rev, id → new project revision",
            "snapshot.save / snapshot.restore":"rev, id, args: {name}",
            "snapshot.diff":"args: name, other? (default current)",
            "deltas":"args: after (revision), limit?",
            "build":"rev? → verified masters/current.json; optional args.conform for images + audio (help conform)",
            "verify":"rev?, stems? → source, rig and fluid freshness, then published movie, AAC and beat checks",
            "sheet":"rev? → 16-frame contact sheet, cut ±2 and beat strips",
            "index":"args?: media ID for bin asset or step for master → peaks, keyframes and atlas"},
        "ops":["media.set","scene.set","timeline.add","timeline.select","timeline.remove","take.add","take.pick","clip.set","clip.remove","overlay.set","overlay.remove","slip","roll","beatcut","beat_grid","beat.set","chapter.set","stem.set","stem.remove","audio.set","grade.set","mastering.set","profiles.set","note.add"],
        "example":{"action":"apply","rev":0,"id":"slate","args":{"ops":[
            {"op":"take.add","shot":"open","take":"a","media":{"available":[0,24],"source":{"kind":"card","title":"BAKU","ink":[255,255,255],"background":[8,9,10],"blink":[14,18]}}},
            {"op":"clip.set","clip":{"id":"c1","shot":"open","at":[0,24]}}
        ]}}
    })
}

fn operation(op: &str) -> Result<Value> {
    if matches!(
        op,
        "build" | "verify" | "sheet" | "get" | "summary" | "init" | "apply" | "sync"
    ) {
        let description = help()["actions"][op].clone();
        let suffix = if op == "apply" {
            r#" --rev 1 --id mix1 --ops '[{"op":"mastering.set","mastering":{"loudness_lufs":-16,"true_peak_dbtp":-1.5}}]'"#
        } else {
            ""
        };
        return Ok(
            json!({"action":op,"description":description,"example":format!("ba edit {op} --project reel{suffix}")}),
        );
    }
    if op == "mix" {
        return Ok(json!({"mix":crate::MIX_HELP}));
    }
    if op == "conform" {
        return Ok(json!({
            "example":{"clips":[{"images":"frames/*.png","range":[1,121],"frames_per_image":2,"hold_frames":4},{"still":"card.png","duration":24}],
                "audio":{"path":"track.wav","trim_start":0.5,"trim_end":11,"fade_out_ms":25,"pad_to_video":true}},
            "clips":"Project-relative PNG, EXR, WebP or JPEG directory, filename glob (* ?), file or ordered path array (duplicates OK). Numeric last digits then name; range [first,end) requires every number once. hold_frames adds frames to a sequence; for still it is total duration. duration sets total frames. Top-level hold_until_audio_end extends the last frame through the trimmed audio.",
            "audio":"WAV/MP3/M4A/AAC/FLAC/Ogg Vorbis; [trim_start,trim_end) in seconds, linear fade before silence. Crops to picture; pad_to_video defaults true, false rejects a short source.",
            "build":"ba edit conform --project reel --args @cut.json (defaults 1920x1080, 24/1). Same as build with args.conform. For changed inputs pass --rev N. build alone reuses pinned inputs."
        }));
    }
    let mut example = match op {
        "media.set" => json!({"id":"voice","kind":"dialogue","path":"inputs/voice.wav"}),
        "scene.set" => {
            json!({"id":"stage","path":"shots/stage.blend","scene":"Scene","camera":"Camera","available":[1,97],"settings":{"canvas":[1920,1080],"samples":64},"dependencies":[]})
        }
        "timeline.add" => json!({"id":"phone-cut","copy_from":"main"}),
        "timeline.select" | "timeline.remove" => json!({"id":"phone-cut"}),
        "take.add" => {
            json!({"shot":"intro","take":"v2","media":{"scene":"stage","available":[1,97],"source":{"kind":"sequence","directory":"renders/v2"}}})
        }
        "take.pick" => json!({"shot":"intro","take":"v2"}),
        "clip.set" => {
            json!({"clip":{"id":"c1","shot":"intro","at":[0,48],"source_in":12,"ramp":[[0,12],[16,20],[32,36],[48,60]]}})
        }
        "clip.remove" => json!({"clip":"c1"}),
        "overlay.set" => {
            json!({"id":"url-card","at":[1410,1560],"path":"cards/darkline-url.png","fade_in":6,"fade_out":6,"z":10})
        }
        "overlay.remove" => json!({"id":"url-card"}),
        "slip" => json!({"clip":"c1","delta":2}),
        "roll" => json!({"right":"c2","delta":-2}),
        "beatcut" => json!({"right":"c2","beat":"b2.1"}),
        "beat_grid" => json!({"start":0,"bpm":[120,1],"beats_per_bar":4,"count":8}),
        "beat.set" => json!({"beats":[{"id":"b1.1","sample":60043}]}),
        "chapter.set" => json!({"chapters":[{"id":"start","at":[0,48],"contract_frames":48}]}),
        "stem.set" => {
            json!({"stem":{"id":"bed","source":"music.wav","role":"music","at":0,"source_in":0,"samples":96000,"gain_db":-3,"fade_out_ms":12,"duck":{"key":"vo","duck_db":-18,"hold_ms":80}}})
        }
        "stem.remove" => json!({"stem":"line"}),
        "audio.set" => json!({"stem":"line","gain_ratio":[6,5]}),
        "grade.set" => json!({"grade":{"exposure_milli_ev":500}}),
        "mastering.set" => json!({"mastering":{"loudness_lufs":-16,"true_peak_dbtp":-1.5}}),
        "profiles.set" => json!({"profiles":["sdr","hdr10","phone","web"]}),
        "note.add" => json!({"id":"note-1","record_frame":12,"text":"Check this cut."}),
        _ => bail!("unknown edit operation {op}"),
    };
    example["op"] = json!(op);
    if matches!(op, "stem.set" | "mastering.set") {
        return Ok(json!({"example":example,"mix":crate::MIX_HELP}));
    }
    Ok(json!({"example":example}))
}

pub fn request(project: &Path, input: Value) -> Result<Value> {
    request_with_media_root(project, None, input)
}

/// Run an edit request with an optional secondary media root (such as the
/// invoking shell's working directory for `ba edit conform`). Project-relative
/// paths always win; `media_root` is only consulted for `build` with `conform`
/// when a relative media path is absent from `project`.
pub fn request_with_media_root(
    project: &Path,
    media_root: Option<&Path>,
    input: Value,
) -> Result<Value> {
    let Request {
        gpu,
        action,
        rev,
        id,
        args,
    } = from_value(input)?;
    ensure!(args.is_object(), "args must be an object");
    ensure!(
        id.is_none()
            || matches!(
                action.as_str(),
                "apply" | "undo" | "redo" | "snapshot.save" | "snapshot.restore"
            ),
        "id only applies to project writes"
    );
    if action == "help" {
        ensure!(rev.is_none(), "help takes no revision");
        if args != empty() {
            ensure!(
                args.as_object().is_some_and(|a| a.len() == 1),
                "help takes an operation"
            );
            return operation(args["op"].as_str().context("expected op")?);
        }
        return Ok(help());
    }
    let mut p = Project::open(project)?.with_gpu(gpu.unwrap_or(true));
    if let Some(mr) = media_root
        && action == "build"
        && args.get("conform").is_some()
    {
        p = p.with_media_root(mr)?;
    }
    match action.as_str() {
        "summary" | "project.open" | "project.summary" => {
            let Inspect { scene, media } = from_value(args)?;
            ensure!(rev.is_none(), "summary reads the current revision");
            match (scene, media) {
                (Some(id), None) => Ok(to_value(p.scene(&id)?)?),
                (None, Some(id)) => Ok(to_value(p.asset(&id)?)?),
                (None, None) => Ok(to_value(p.summary()?)?),
                _ => bail!("choose scene or media"),
            }
        }
        "undo" | "redo" => {
            ensure!(args == empty(), "{action} requires only rev and id");
            let r = rev.context("expected rev")?;
            let id = id.context("expected id")?;
            Ok(to_value(if action == "undo" {
                p.undo(r, &id)?
            } else {
                p.redo(r, &id)?
            })?)
        }
        "snapshot.save" | "snapshot.restore" | "snapshot.diff" => {
            let Named { name, other } = from_value(args)?;
            if action == "snapshot.diff" {
                ensure!(rev.is_none(), "diff takes names only");
                return Ok(to_value(p.snapshot_diff(&name, other.as_deref())?)?);
            }
            ensure!(other.is_none(), "other only applies to diff");
            let r = rev.context("expected rev")?;
            let id = id.context("expected id")?;
            Ok(to_value(if action == "snapshot.save" {
                p.snapshot_save(r, &id, &name)?
            } else {
                p.snapshot_restore(r, &id, &name)?
            })?)
        }
        "init" => {
            ensure!(rev.is_none(), "init takes no revision");
            let Init {
                rate,
                canvas,
                timeline,
            } = from_value(args)?;
            ensure!(
                timeline.is_none() || (rate.is_none() && canvas.is_none()),
                "specify timeline or rate/canvas"
            );
            let t = timeline.unwrap_or_else(|| Timeline {
                rate: rate.unwrap_or_default(),
                canvas: canvas.unwrap_or([1920, 1080]),
                ..Default::default()
            });
            Ok(to_value(p.init(t)?)?)
        }
        "sync" => {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct SyncArgs {
                #[serde(default)]
                pick_latest: bool,
            }
            let options: SyncArgs = from_value(args)?;
            let mut synced = p.sync_takes(options.pick_latest, rev)?;
            let report = p.source_report()?;
            if report["shots_checked"] != 0 {
                synced["sources"] = report;
            }
            Ok(synced)
        }
        "resolve" => {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Resolve {
                shot: String,
                source: Option<String>,
            }
            let opts: Resolve = from_value(args)?;
            ensure!(rev.is_none(), "resolve uses the current project");
            p.resolve_source(&opts.shot, opts.source.as_deref())
        }
        "get" | "edit.get" => {
            let mut args = args;
            let ranges = args.get("windows").is_some() || args.get("step_ms").is_some();
            if args.get("wav").is_some() || args.get("audio").is_some() {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Inspection {
                    #[serde(alias = "audio")]
                    wav: String,
                    #[serde(default = "enabled")]
                    analyze: bool,
                }
                fn enabled() -> bool {
                    true
                }
                ensure!(rev.is_none(), "audio inspection takes no revision");
                let windows = ranges
                    .then(|| crate::ranges::Ranges::parse(&mut args, None))
                    .transpose()?;
                ensure!(
                    !ranges || args.get("analyze").is_none_or(|v| v == false),
                    "window queries exclude whole-track analysis"
                );
                let Inspection { wav: path, analyze } = from_value(args)?;
                let p = if ranges { p.metering() } else { p };
                let crate::sound::Wave {
                    pcm,
                    channels,
                    support,
                    rate,
                    codec,
                } = crate::ingest::inspect(&p, &p.media(&path)?)?;
                if let Some(windows) = windows {
                    return Ok(
                        json!({"wav":path,"source_sample_rate":rate,"source_channels":channels,"source_codec":codec,
                        "sample_rate":48000,"channels":2,"samples":pcm.len()/2,"seconds":pcm.len() as f64/96000.,
                        "windows":windows.measure(&pcm,channels)?}),
                    );
                }
                let stats =
                    || crate::diagnostics::inspect_supported(&pcm, channels, support.clone());
                let measure = || crate::meter::measure_supported(&pcm, support.clone());
                let (meter, mut result) = if analyze && pcm.len() >= 96_000 {
                    std::thread::scope(|scope| {
                        let stats = scope.spawn(stats);
                        (measure(), stats.join().unwrap())
                    })
                } else {
                    (measure(), if analyze { stats() } else { empty() })
                };
                let meter = meter?;
                result["wav"] = json!(path);
                result["source_sample_rate"] = json!(rate);
                result["source_channels"] = json!(channels);
                result["source_codec"] = json!(codec);
                result["sample_rate"] = json!(crate::time::SAMPLE_RATE);
                result["channels"] = json!(2);
                result["samples"] = json!(meter.frames);
                result["seconds"] = json!(meter.frames as f64 / 48_000.);
                result["meter"] = to_value(meter)?;
                return Ok(result);
            }
            if args["mix"] == true {
                let p = if args == json!({"mix":true}) {
                    p
                } else {
                    p.metering()
                };
                let t = p.snapshot()?;
                ensure!(
                    rev.is_none_or(|r| r == t.revision),
                    "REV_CONFLICT: current {}",
                    t.revision
                );
                if ranges {
                    let windows = crate::ranges::Ranges::parse(&mut args, Some(t.rate))?;
                    ensure!(
                        args == json!({"mix":true}),
                        "unexpected mix window arguments"
                    );
                    ensure!(
                        (1..=24_000_000).contains(&t.samples()?),
                        "empty or excessive master (max 24M samples)"
                    );
                    let pcm = p.meter_master(&t)?;
                    return Ok(
                        json!({"revision":t.revision,"sample_rate":48000,"samples":pcm.len()/2,"windows":windows.measure(&pcm,2)?}),
                    );
                }
                if args != json!({"mix":true}) {
                    #[derive(Deserialize)]
                    #[serde(deny_unknown_fields)]
                    struct StemMeter {
                        mix: bool,
                        meter: bool,
                        #[serde(default)]
                        stem_ids: Vec<String>,
                    }
                    let opts: StemMeter = from_value(args)?;
                    ensure!(opts.mix && opts.meter, "expected mix:true, meter:true");
                    let stems = crate::export::meter_stems(&p, &t, &opts.stem_ids)?;
                    return Ok(json!({"revision":t.revision,"sample_rate":48000,"stems":stems}));
                }
                return Ok(json!({"revision":t.revision,"stems":t.stems,"mastering":t.mastering}));
            }
            let View {
                sequence,
                range,
                shot,
                cursor,
                limit,
            } = from_value(args)?;
            let t = match sequence {
                Some(id) => p.timeline(&id)?,
                None => p.snapshot()?,
            };
            ensure!(
                rev.is_none_or(|r| t.revision == r),
                "REV_CONFLICT: current {}",
                t.revision
            );
            let mut n = limit.unwrap_or(8);
            loop {
                let window = t.window(range, shot.as_deref(), cursor.as_deref(), n)?;
                if n <= 1 || serde_json::to_vec(&window)?.len() <= 2048 {
                    let mut view = to_value(window)?;
                    view["shots"] = p.awareness(&t, shot.as_deref())?;
                    return Ok(view);
                }
                n /= 2;
            }
        }
        "apply" => {
            let batch: Batch = from_value(args)?;
            Ok(to_value(p.apply(
                rev.context("apply requires rev")?,
                &id.context("apply requires id")?,
                batch.ops,
            )?)?)
        }
        "deltas" => {
            ensure!(rev.is_none(), "use after for deltas");
            let changes: Changes = from_value(args)?;
            Ok(json!({"changes":p.deltas(changes.after,changes.limit.unwrap_or(4))?}))
        }
        "build" | "verify" => {
            if action == "verify"
                && args == empty()
                && rev.is_none()
                && !p.root.join("masters/current.json").try_exists()?
            {
                let report = p.source_report()?;
                if report["shots_checked"] != 0 {
                    let mut report = report;
                    report["ok"] = json!(report["source_warnings"] == json!([]));
                    report["master"] = json!("not_published");
                    return Ok(report);
                }
            }
            let mut stems = None;
            let b = if action == "build" {
                let rev = if args == empty() {
                    rev
                } else {
                    let BuildArgs { conform } = from_value(args)?;
                    Some(p.conform(conform.timeline(&p)?, rev)?)
                };
                p.build(rev)?
            } else if args == json!({"stems":true}) {
                let project = p.clone().metering();
                let t = project.snapshot()?;
                ensure!(
                    rev.is_none_or(|r| r == t.revision),
                    "REV_CONFLICT: current {}",
                    t.revision
                );
                let (build, rows) = rayon::join(
                    || project.verify(Some(t.revision)),
                    || crate::export::meter_stems(&project, &t, &[]),
                );
                let build = build?;
                stems = Some(rows?);
                build
            } else {
                ensure!(
                    args == empty(),
                    "verify accepts stems:true and an optional revision"
                );
                p.verify(rev)?
            };
            let dir = p.directory().join("masters").join(&b.generation);
            let movies:Vec<_>=b.movies.iter().map(|m|json!({
                "file":m.file,"frames":m.qa.decoded_frames,"samples":m.qa.timing.audio_samples,
                "encoded_frames":m.segments.iter().filter(|s|s.encoded).map(|s|s.at[1]-s.at[0]).sum::<u32>(),
                "copied_gops":m.segments.iter().filter(|s|!s.encoded).count(),
                "integrated_lufs":m.qa.decoded_sound.lufs,"true_peak_dbtp":m.qa.decoded_sound.true_peak_dbtp,
                "master_gain_db":b.sound.master_gain_db,"duck_events":b.sound.duck_events,
                "lufs":m.qa.decoded_sound.lufs,"dbtp":m.qa.decoded_sound.true_peak_dbtp,
                "lag_samples":m.qa.alignment.iter().find_map(|a|a.lag_samples),
                "black_frames":m.qa.black_frames.len(),
            })).collect();
            let mut result = json!({"revision":b.revision,"root":b.root,"timeline":b.timeline,"directory":dir,"proof":dir.join("proof.json"),"movies":movies,
                "beats":b.beats.len(),"cuts":b.cuts.len(),"aac_encoded":b.aac_encoded,
                "master_gain_db":b.sound.master_gain_db,"duck_events":b.sound.duck_events,
                "duck_db":b.sound.max_duck_db,"remixed_blocks":b.remixed.len(),
                "source_hits":b.sources.values().map(|s|s.hit_verified).sum::<usize>(),
                "source_fills":b.sources.values().map(|s|s.rendered).sum::<usize>()});
            if let Some(stems) = stems {
                result["stems"] = Value::Array(stems);
            }
            Ok(result)
        }
        "sheet" => {
            ensure!(args == empty(), "sheet takes only an optional revision");
            let result = p.sheet(rev)?;
            Ok(
                json!({"revision":result.revision,"contact":result.directory.join(&result.sheets.contact.file),
                "seam_strips":result.sheets.seams.len(),"beat_pages":result.sheets.beats.len(),
                "evidence":result.directory.join("sheets.json")}),
            )
        }
        "index" | "media.index" => {
            let index: Index = from_value(args)?;
            if let Some(id) = index.media {
                ensure!(
                    index.step.is_none() && rev.is_none(),
                    "bin index takes a media ID"
                );
                let media = p.asset_index(&id)?;
                return Ok(
                    json!({"media":id,"revision":media.revision,"blake3":media.hash,"index":format!("{}/index.json",media.directory),
                    "samples":media.duration_samples,"keyframes":media.keyframes.len(),"levels":media.peak_levels.len(),"pages":media.thumbnail_pages.len()}),
                );
            }
            let media = p.media_index(rev, index.step.unwrap_or(12))?;
            Ok(
                json!({"revision":media.revision,"index":media.directory.join("index.json"),"keyframes":media.timing.keyframes.len(),"pages":media.thumbnail_pages.len(),"levels":media.peak_levels.len()}),
            )
        }
        _ => bail!("unknown edit action {action}"),
    }
}
