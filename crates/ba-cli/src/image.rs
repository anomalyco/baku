//! Local frame QA. No session or MCP round trip.
use crate::{CliError, Globals, out};
use ba_imaging::stats::{Crop, DiffFrame, Stats, StatsOptions, stats_file, stats_file_serial};
use serde_json::Value;
use std::{path::PathBuf, thread};

const HELP: &str = "\
ba image stats PATH|GLOB... [--box BOX] [--layer NAME] [--luma-above N] [--luma-below N] [--mask 'r>80,g<25,b<40']
ba image diff (A B | --sequence 'frame_*.png') [--box BOX] [--layer NAME] [--threshold N]
BOX: x0,y0,x1,y1 inclusive, clamped pixels from top left; decimals or norm: use 0..1.
JSON lines: RGB8 (EXR linear → clipped sRGB8; default R/G/B, beauty, Combined), alpha ignored; Rec.709 luma, nearest-rank percentiles.
0..255: strict luma bounds; changed if any RGB delta > N (default 0); identical is exact, infinite PSNR is null.
";

pub fn run(globals: &Globals, args: &[String]) -> i32 {
    if args.is_empty()
        || args
            .iter()
            .take_while(|a| *a != "--")
            .any(|a| matches!(a.as_str(), "-h" | "--help"))
    {
        out::print_text(HELP);
        return 0;
    }
    match execute(args, |v| out::print_json(&v, globals.pretty)) {
        Ok(()) => 0,
        Err(message) => {
            let error = CliError::validation(message).with_hint("See ba image --help.");
            out::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

/// `ba image.stats` and `ba image.diff`: the registered commands' parameters, measured in
/// this process like `ba image stats|diff`. Relative paths belong to the working directory.
pub fn run_command(globals: &Globals, command: &str, params: &Value) -> i32 {
    match measure_command(command, params) {
        Ok(value) => {
            out::print_json(&value, globals.pretty);
            0
        }
        Err(message) => {
            let error = CliError::validation(message)
                .with_hint("See ba describe image.stats or image.diff.");
            out::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

fn measure_command(command: &str, p: &Value) -> Result<Value, String> {
    let diff = command == "image.diff";
    let crop = match &p["box"] {
        Value::Null => Crop::default(),
        Value::String(s) => s.parse()?,
        Value::Array(v) => v
            .iter()
            .map(|n| n.as_f64().unwrap_or(f64::NAN).to_string())
            .collect::<Vec<_>>()
            .join(",")
            .parse()?,
        _ => return Err("Invalid box".into()),
    };
    let layer = match &p["layer"] {
        Value::Null => None,
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        _ => return Err("layer expects a non-empty string".into()),
    };
    let options = StatsOptions {
        crop,
        luma_above: p["luma_above"].as_f64(),
        luma_below: p["luma_below"].as_f64(),
        mask: p["mask"].as_str().map(str::parse).transpose()?,
        layer,
    };
    let threshold = p["threshold"]
        .as_u64()
        .map_or(Ok(0), u8::try_from)
        .map_err(|_| "threshold expects an integer in 0..255")?;
    let batch = p.get("sequence").is_some() || p.get("paths").is_some();
    let mut files = Vec::new();
    let mut add = |raw: &Value| -> Result<(), String> {
        let raw = raw.as_str().ok_or("Expected image path")?;
        // A path relative to the open scene's file has no meaning without a session.
        if raw.starts_with("//") {
            return Err(format!(
                "{raw}: scene-relative paths are not measured here; pass a path relative to the working directory, or an absolute one"
            ));
        }
        let path = if raw.starts_with('~') {
            ba_protocol::platform::expand_home(raw)
        } else {
            PathBuf::from(raw)
        };
        if batch {
            files.extend(expand(&path.to_string_lossy())?);
        } else {
            files.push(path);
        }
        Ok(())
    };
    if diff {
        if batch {
            if p.get("a").is_some() || p.get("b").is_some() {
                return Err("Pass either a and b, or sequence".into());
            }
            add(&p["sequence"])?;
        } else {
            add(&p["a"])?;
            add(&p["b"])?;
        }
        if files.len() < 2 {
            return Err("sequence needs at least two images".into());
        }
    } else if let Some(list) = p["paths"].as_array() {
        for path in list {
            add(path)?;
        }
    } else {
        add(&p["path"])?;
    }
    let mut rows = Vec::new();
    if diff {
        diff_rows(&files, crop, threshold, options.layer.as_deref(), |row| {
            rows.push(row)
        })?;
    } else {
        stats_rows(&files, &options, |row| rows.push(row))?;
    }
    if batch {
        Ok(serde_json::json!({ "results": rows }))
    } else {
        rows.pop().ok_or_else(|| "No image".into())
    }
}
fn execute(args: &[String], emit: impl FnMut(Value)) -> Result<(), String> {
    let mut args = args.iter().map(String::as_str);
    let action = match args.next() {
        Some(cmd @ ("stats" | "diff")) => cmd,
        _ => return Err("expected image stats or image diff".into()),
    };
    let mut options = StatsOptions::default();
    let mut threshold = 0;
    let mut sequence = None;
    let mut paths = Vec::new();
    let mut flags = Vec::new();
    while let Some(arg) = args.next() {
        if arg == "--" {
            paths.extend(args);
            break;
        }
        if !arg.starts_with('-') {
            paths.push(arg);
            continue;
        }
        let (flag, inline) = arg
            .split_once('=')
            .map_or((arg, None), |(f, v)| (f, Some(v)));
        if flags.contains(&flag) {
            return Err(format!("duplicate {flag}"));
        }
        flags.push(flag);
        let value = inline
            .or_else(|| args.next())
            .filter(|v| !v.is_empty() && !v.starts_with("--"))
            .ok_or_else(|| format!("expected a value for {flag}"))?;
        match (action, flag) {
            (_, "--box") => options.crop = value.parse()?,
            (_, "--layer") => options.layer = Some(value.to_owned()),
            ("stats", "--luma-above" | "--luma-below") => {
                let n = value
                    .parse::<f64>()
                    .ok()
                    .filter(|v| (0.0..=255.).contains(v))
                    .ok_or_else(|| format!("{flag} expects a number in 0..255"))?;
                if flag == "--luma-above" {
                    options.luma_above = Some(n);
                } else {
                    options.luma_below = Some(n);
                }
            }
            ("stats", "--mask") => options.mask = Some(value.parse()?),
            ("diff", "--threshold") => {
                threshold = value
                    .parse::<u8>()
                    .map_err(|_| "--threshold expects an integer in 0..255")?
            }
            ("diff", "--sequence") => sequence = Some(value),
            _ => return Err(format!("unknown image {action} option: {flag}")),
        }
    }

    if action == "stats" {
        if paths.is_empty() {
            return Err("stats needs at least one path or glob".into());
        }
        let mut files = Vec::new();
        for path in paths {
            files.extend(expand(path)?);
        }
        return stats_rows(&files, &options, emit);
    }

    let files = match (sequence, paths.as_slice()) {
        (None, [a, b]) => vec![PathBuf::from(a), PathBuf::from(b)],
        (Some(glob), []) => expand(glob)?,
        _ => return Err("diff needs two paths or --sequence 'frame_*.png'".into()),
    };
    if files.len() < 2 {
        return Err("--sequence needs at least two frames".into());
    }
    diff_rows(&files, options.crop, threshold, options.layer.as_deref(), emit)
}

fn stats_rows(
    files: &[PathBuf],
    options: &StatsOptions,
    mut emit: impl FnMut(Value),
) -> Result<(), String> {
    for (path, result) in files.iter().zip(measure(files, options)?) {
        let mut value = serde_json::to_value(result).map_err(|e| e.to_string())?;
        value["path"] = path.to_string_lossy().as_ref().into();
        value["space"] = "srgb8".into();
        emit(value);
    }
    Ok(())
}

fn diff_rows(
    files: &[PathBuf],
    crop: Crop,
    threshold: u8,
    layer: Option<&str>,
    mut emit: impl FnMut(Value),
) -> Result<(), String> {
    // One ordered rendezvous per lane. A failed comparison drops
    // the receivers before joining, even if later frames are ready.
    let workers = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8)
        .min(files.len());
    thread::scope(|scope| {
        let mut lanes = Vec::new();
        for i in 0..workers {
            let (tx, rx) = std::sync::mpsc::sync_channel(0);
            let paths = &files[i..];
            scope.spawn(move || {
                for path in paths.iter().step_by(workers) {
                    if tx.send(DiffFrame::load_layer(path, layer)).is_err() {
                        break;
                    }
                }
            });
            lanes.push(rx);
        }
        let read = |i: usize| lanes[i % workers].recv().map_err(|e| e.to_string())?;
        let mut last = read(0)?;
        for (i, pair) in files.windows(2).enumerate() {
            let next = read(i + 1)?;
            let result = last
                .compare(&next, crop, threshold)
                .map_err(|e| format!("{} vs {}: {e}", pair[0].display(), pair[1].display()))?;
            let mut value = serde_json::to_value(result).map_err(|e| e.to_string())?;
            value["a"] = pair[0].to_string_lossy().as_ref().into();
            value["b"] = pair[1].to_string_lossy().as_ref().into();
            value["space"] = "srgb8".into();
            emit(value);
            last = next;
        }
        Ok(())
    })
}

fn measure(files: &[PathBuf], options: &StatsOptions) -> Result<Vec<Stats>, String> {
    let batch = |paths: &[PathBuf]| {
        paths
            .iter()
            .map(|p| stats_file_serial(p, options))
            .collect::<Result<Vec<_>, String>>()
    };
    if files.len() == 1 {
        return Ok(vec![stats_file(&files[0], options)?]);
    }
    let workers = thread::available_parallelism().map_or(1, usize::from);
    thread::scope(|scope| {
        let handles: Vec<_> = files
            .chunks(files.len().div_ceil(workers))
            .map(|paths| scope.spawn(move || batch(paths)))
            .collect();
        let mut results = Vec::with_capacity(files.len());
        for handle in handles {
            results.extend(handle.join().map_err(|_| "image worker panicked")??);
        }
        Ok(results)
    })
}

fn expand(pattern: &str) -> Result<Vec<PathBuf>, String> {
    ba_imaging::sequence::expand_checked(pattern, |_| Ok(()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::image::{Rgb, RgbImage};
    use ba_cli::args::{Invocation, parse};
    use serde_json::json;
    use std::fs;

    // Exercise argv parsing, filesystem/globs, codecs and JSON as a single command.
    fn invoke(words: &[&str]) -> Result<Vec<Value>, String> {
        let argv = std::iter::once("image")
            .chain(words.iter().copied())
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let Invocation::Run { cmd, args } = parse(&argv).unwrap().invocation else {
            panic!("not a local command")
        };
        assert_eq!(cmd, "image");
        let mut lines = vec![];
        execute(&args, |v| lines.push(v))?;
        Ok(lines)
    }

    #[test]
    fn ordered_batch_and_sequence_find_freeze_then_spike() {
        let dir = tempfile::tempdir().unwrap();
        let path = |name: &str| dir.path().join(name).to_str().unwrap().to_owned();
        let pattern = path("shot_*.png");
        let mut img = RgbImage::new(4, 2);
        for n in [2, 1] {
            img.save(path(&format!("shot_{n}.png"))).unwrap();
        }
        img.put_pixel(2, 1, Rgb([255; 3]));
        img.put_pixel(3, 1, Rgb([91, 20, 0]));
        img.save(path("shot_10.png")).unwrap();
        let lines = invoke(&[
            "stats",
            &pattern,
            "--box",
            "2,1,3,1",
            "--luma-above=200.5",
            "--mask",
            "r>80,g<25,b<40",
        ])
        .unwrap();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[1]["path"], path("shot_2.png"));
        assert_eq!(lines[2]["box"], json!([2, 1, 3, 1]));
        assert_eq!(lines[2]["luma_above"]["centroid"], json!([2., 1.]));
        assert_eq!(lines[2]["mask"]["bbox"], json!([3, 1, 3, 1]));
        assert!(lines[2].get("luma_below").is_none());
        let pairs = invoke(&["diff", "--sequence", &pattern, "--threshold", "100"]).unwrap();
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0]["identical"], true);
        assert_eq!(pairs[0]["psnr_db"], Value::Null);
        assert_eq!(pairs[1]["identical"], false);
        assert_eq!(pairs[1]["changed_bbox"], json!([2, 1, 2, 1]));
        assert_eq!(pairs[1]["changed_pct"], 12.5);
        let single = invoke(&[
            "diff",
            &path("shot_2.png"),
            &path("shot_10.png"),
            "--threshold=100",
        ])
        .unwrap();
        assert_eq!(single[0], pairs[1]);
    }

    #[test]
    fn directory_glob_skips_files_and_measures_transparent_rgb_in_place() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("take");
        fs::create_dir(&dir).unwrap();
        fs::write(root.path().join("notes.txt"), "shot notes").unwrap();
        let img = ::image::RgbaImage::from_pixel(2, 1, ::image::Rgba([255, 0, 0, 0]));
        img.save(dir.join("f1.png")).unwrap();
        let pattern = root.path().join("*").join("f?.png");
        let output = invoke(&["stats", pattern.to_str().unwrap(), "--mask", "r=255"]).unwrap();
        assert_eq!(output[0]["mask"]["pixels"], 2);
        assert_eq!(output[0]["luma"]["min"], 54);
    }

    #[test]
    fn mixed_inputs_and_bad_arguments() {
        assert_eq!(HELP.lines().count(), 5);
        let dir = tempfile::tempdir().unwrap();
        let img = RgbImage::from_pixel(3, 3, Rgb([127; 3]));
        let files = ["a.jpg", "b.webp", "c.png"].map(|name| {
            let p = dir.path().join(name);
            img.save(&p).unwrap();
            p.to_str().unwrap().to_owned()
        });
        let [a, b, c] = files.each_ref().map(String::as_str);
        let lines = invoke(&["stats", a, b, c, "--luma-below", "128"]).unwrap();
        for (line, path) in lines.iter().zip(&files) {
            assert_eq!(line["path"], *path);
            assert_eq!(line["luma_below"]["pixels"], 9);
        }
        for args in [
            &["stats"][..],
            &["diff", a],
            &["diff", a, b, c],
            &["diff", a, b, "--sequence", c],
            &["diff", "--sequence", c],
            &["diff", a, b, "--threshold", "256"],
            &["stats", a, "--luma-above", "NaN"],
            &["stats", a, "--mask", "r!1"],
            &["stats", b, "--threshold", "1"],
            &["stats", a, "--box", "1,2,3"],
            &["stats", a, "--box"],
            &["diff", a, b, "--threshold", "0", "--threshold", "1"],
        ] {
            assert!(invoke(args).is_err(), "{args:?}");
        }
        for name in ["absent.png", "missing*.png", "broken.png"] {
            let path = dir.path().join(name);
            if name == "broken.png" {
                fs::write(&path, b"not png").unwrap();
            }
            assert!(
                invoke(&["stats", path.to_str().unwrap()])
                    .unwrap_err()
                    .contains(name)
            );
        }
    }
    #[test]
    fn registered_commands_measure_here_in_the_spec_shape() {
        let dir = tempfile::tempdir().unwrap();
        let path = |name: &str| dir.path().join(name).to_str().unwrap().to_owned();
        for (name, value) in [("f1.png", 40), ("f2.png", 70), ("f3.png", 70)] {
            RgbImage::from_pixel(2, 3, Rgb([value; 3]))
                .save(path(name))
                .unwrap();
        }
        let single = measure_command("image.stats", &json!({"path": path("f1.png")})).unwrap();
        assert_eq!(
            single,
            invoke(&["stats", &path("f1.png")]).unwrap()[0],
            "one row, like ba image stats"
        );
        let batch = measure_command(
            "image.stats",
            &json!({"paths": [path("f2.png"), path("f?.png")], "box": [0, 0, 1, 1], "luma_above": 50}),
        )
        .unwrap();
        let rows = batch["results"].as_array().unwrap();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0]["path"], path("f2.png"));
        assert_eq!(rows[1]["path"], path("f1.png"));
        assert_eq!(rows[1]["luma_above"]["pixels"], 0);
        assert_eq!(rows[3]["luma_above"]["pixels"], 4);
        let pair = measure_command(
            "image.diff",
            &json!({"a": path("f1.png"), "b": path("f2.png"), "threshold": 3}),
        )
        .unwrap();
        assert_eq!(
            pair,
            invoke(&["diff", &path("f1.png"), &path("f2.png"), "--threshold", "3"]).unwrap()[0]
        );
        let series = measure_command("image.diff", &json!({"sequence": path("f*.png")})).unwrap();
        let rows = series["results"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["identical"], false);
        assert_eq!(rows[1]["identical"], true);
        for (command, params) in [
            ("image.diff", json!({"sequence": path("f1.png")})),
            ("image.diff", json!({"sequence": path("f*.png"), "a": path("f1.png")})),
            ("image.stats", json!({"path": "//textures/f1.png"})),
            ("image.stats", json!({"path": path("absent.png")})),
            ("image.stats", json!({"path": path("f1.png"), "box": [0, 0, 1]})),
        ] {
            assert!(measure_command(command, &params).is_err(), "{params}");
        }
    }

    #[test]
    fn exr_beauty_default_and_layer_flag_for_stats_and_diff() {
        use ba_imaging::{ExrCodec, ExrDepth, ExrPass, ExrWindow, encode_exr_multilayer};
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, beauty_r: f32, normal_b: f32| -> String {
            let passes = vec![
                ExrPass {
                    name: "normal",
                    channels: vec![
                        ("R", vec![0.0, 0.0]),
                        ("G", vec![0.0, 0.0]),
                        ("B", vec![normal_b, normal_b]),
                    ],
                },
                ExrPass {
                    name: "beauty",
                    channels: vec![
                        ("R", vec![beauty_r, 0.0]),
                        ("G", vec![0.5, 0.0]),
                        ("B", vec![0.0, 0.0]),
                        ("A", vec![1.0, 1.0]),
                    ],
                },
                ExrPass {
                    name: "depth",
                    channels: vec![("Z", vec![2.0, 4.0])],
                },
            ];
            let bytes = encode_exr_multilayer(
                &passes,
                ExrDepth::Float,
                ExrCodec::Zip,
                ExrWindow::full(2, 1),
            )
            .unwrap();
            let p = dir.path().join(name);
            fs::write(&p, bytes).unwrap();
            p.to_str().unwrap().to_owned()
        };
        let a = write("f1.exr", 2.0, 1.0);
        let b = write("f2.exr", 0.0, 1.0);

        let st = invoke(&["stats", &a]).unwrap();
        assert_eq!(st[0]["r"]["max"], 255);
        assert_eq!(st[0]["g"]["max"], 188);

        let norm = invoke(&["stats", &a, "--layer", "normal"]).unwrap();
        assert_eq!(norm[0]["r"]["max"], 0);
        assert_eq!(norm[0]["b"]["min"], 255);

        let d_beauty = invoke(&["diff", &a, &b]).unwrap();
        assert_eq!(d_beauty[0]["identical"], false);
        assert_eq!(d_beauty[0]["changed_pixels"], 1);

        let d_norm = invoke(&["diff", &a, &b, "--layer=normal"]).unwrap();
        assert_eq!(d_norm[0]["identical"], true);

        let cmd_norm =
            measure_command("image.stats", &json!({"path": a, "layer": "normal"})).unwrap();
        assert_eq!(cmd_norm, norm[0]);

        let err = invoke(&["stats", &a, "--layer", "bogus"]).unwrap_err();
        assert!(err.contains("beauty") && err.contains("normal") && err.contains("depth"), "{err}");
    }
}
