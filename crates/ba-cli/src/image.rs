//! Local frame QA. No session or MCP round trip.
use crate::{CliError, Globals, out};
use ba_imaging::stats::{Crop, DiffFrame, Stats, StatsOptions, stats_file, stats_file_serial};
use serde_json::Value;
use std::{path::PathBuf, thread};

const HELP: &str = "\
ba image stats PATH|GLOB... [--box BOX] [--layer NAME] [--luma-above N] [--luma-below N] [--mask 'r>80,g<25,b<40']
ba image diff (A B | --sequence 'frame_*.png') [--box BOX] [--layer NAME] [--threshold N]
ba image resize IN OUT (--model | --max-edge N | --width W --height H) [--layer NAME]
BOX: x0,y0,x1,y1 inclusive, clamped pixels from top left; decimals or norm: use 0..1.
JSON lines: RGB8 (EXR linear → clipped sRGB8; default R/G/B, beauty, Combined), alpha ignored; Rec.709 luma, nearest-rank percentiles.
0..255: strict luma bounds; changed if any RGB delta > N (default 0); identical is exact, infinite PSNR is null.
resize: reads PNG/JPEG/WebP/TIFF/EXR and writes .png or .jpg/.jpeg; --model fits longest edge <= 1568 px within the 5 MiB base64 budget (never upscales).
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
                .with_hint("See ba describe image.stats, image.diff, or image.resize.");
            out::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

fn resize_result_json(out_path: &std::path::Path, r: &ba_imaging::ResizedImage) -> Value {
    serde_json::json!({
        "path": out_path.to_string_lossy(),
        "width": r.width,
        "height": r.height,
        "source_width": r.source_width,
        "source_height": r.source_height,
        "mime": r.mime,
        "bytes": r.bytes.len(),
        "quality": r.quality,
    })
}

fn resolve_local_path(raw: &str) -> Result<PathBuf, String> {
    if raw.starts_with("//") {
        return Err(format!(
            "{raw}: scene-relative paths are not supported here; pass a path relative to the working directory, or an absolute one"
        ));
    }
    Ok(if raw.starts_with('~') {
        ba_protocol::platform::expand_home(raw)
    } else {
        PathBuf::from(raw)
    })
}

fn resize_target(
    model: bool,
    max_edge: Option<u32>,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<ba_imaging::ResizeTarget, String> {
    let modes = usize::from(model)
        + usize::from(max_edge.is_some())
        + usize::from(width.is_some() || height.is_some());
    if modes != 1 {
        return Err(
            "resize requires exactly one of --model, --max-edge N, or --width W --height H".into(),
        );
    }
    if model {
        Ok(ba_imaging::ResizeTarget::Model)
    } else if let Some(edge) = max_edge {
        if edge == 0 {
            return Err("max_edge must be at least 1".into());
        }
        Ok(ba_imaging::ResizeTarget::MaxEdge(edge))
    } else {
        match (width, height) {
            (Some(w), Some(h)) if w >= 1 && h >= 1 => {
                Ok(ba_imaging::ResizeTarget::Exact { width: w, height: h })
            }
            (Some(_), Some(_)) => Err("width and height must be at least 1".into()),
            _ => Err("pass both --width and --height together".into()),
        }
    }
}

fn resize_command(p: &Value) -> Result<Value, String> {
    let input = resolve_local_path(p["path"].as_str().ok_or("Expected input path")?)?;
    let output = resolve_local_path(p["out"].as_str().ok_or("Expected output path 'out'")?)?;
    let layer = match &p["layer"] {
        Value::Null => None,
        Value::String(s) if !s.is_empty() => Some(s.as_str()),
        _ => return Err("layer expects a non-empty string".into()),
    };
    let u32_opt = |key: &str| -> Result<Option<u32>, String> {
        match &p[key] {
            Value::Null => Ok(None),
            v => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .map(Some)
                .ok_or_else(|| format!("{key} expects a positive integer")),
        }
    };
    let model = p["model"].as_bool().unwrap_or(false);
    let target = resize_target(model, u32_opt("max_edge")?, u32_opt("width")?, u32_opt("height")?)?;
    let resized = ba_imaging::resize_image_file(&input, &output, target, layer)?;
    Ok(resize_result_json(&output, &resized))
}

fn execute_resize(args: &[String], mut emit: impl FnMut(Value)) -> Result<(), String> {
    let mut iter = args.iter().map(String::as_str);
    let mut paths = Vec::new();
    let mut model = false;
    let mut max_edge = None;
    let mut width = None;
    let mut height = None;
    let mut layer = None;
    let mut flags = Vec::new();
    while let Some(arg) = iter.next() {
        if arg == "--" {
            paths.extend(iter);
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
        if flag == "--model" {
            if inline.is_some() {
                return Err("--model does not take a value".into());
            }
            model = true;
            continue;
        }
        let value = inline
            .or_else(|| iter.next())
            .filter(|v| !v.is_empty() && !v.starts_with("--"))
            .ok_or_else(|| format!("expected a value for {flag}"))?;
        let parse_pos = |name: &str, raw: &str| -> Result<u32, String> {
            raw.parse::<u32>()
                .ok()
                .filter(|&n| n >= 1)
                .ok_or_else(|| format!("{name} expects a positive integer"))
        };
        match flag {
            "--max-edge" => max_edge = Some(parse_pos("--max-edge", value)?),
            "--width" => width = Some(parse_pos("--width", value)?),
            "--height" => height = Some(parse_pos("--height", value)?),
            "--layer" => layer = Some(value.to_owned()),
            _ => return Err(format!("unknown image resize option: {flag}")),
        }
    }
    if paths.len() != 2 {
        return Err("resize needs exactly two paths: IN OUT".into());
    }
    let input = resolve_local_path(paths[0])?;
    let output = resolve_local_path(paths[1])?;
    let target = resize_target(model, max_edge, width, height)?;
    let resized = ba_imaging::resize_image_file(&input, &output, target, layer.as_deref())?;
    emit(resize_result_json(&output, &resized));
    Ok(())
}

fn measure_command(command: &str, p: &Value) -> Result<Value, String> {
    if command == "image.resize" {
        return resize_command(p);
    }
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
    if args.first().map(String::as_str) == Some("resize") {
        return execute_resize(&args[1..], emit);
    }
    let mut args = args.iter().map(String::as_str);
    let action = match args.next() {
        Some(cmd @ ("stats" | "diff")) => cmd,
        _ => return Err("expected image stats, image diff, or image resize".into()),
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
        assert_eq!(HELP.lines().count(), 7);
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

    #[test]
    fn resize_model_max_edge_exact_and_exr_preserve_aspect_and_pixels() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("big.png");
        let (sw, sh) = (2400u32, 1600u32);
        // Left half warm red-orange, right half cool blue so pixel content is verified.
        let mut rgba = Vec::with_capacity((sw * sh * 4) as usize);
        for _y in 0..sh {
            for x in 0..sw {
                if x < sw / 2 {
                    rgba.extend_from_slice(&[220, 60, 30, 255]);
                } else {
                    rgba.extend_from_slice(&[30, 90, 210, 255]);
                }
            }
        }
        ba_imaging::write_png_rgba8(&src, sw, sh, &rgba, ba_imaging::PngChannels::Rgba).unwrap();
        let src_s = src.to_string_lossy().into_owned();

        // --model: 2400x1600 -> 1568x1045 (JPEG)
        let model_out = dir.path().join("model.jpg");
        let model_s = model_out.to_string_lossy().into_owned();
        let r_model = invoke(&["resize", &src_s, &model_s, "--model"]).unwrap();
        assert_eq!(r_model[0]["width"], 1568);
        assert_eq!(r_model[0]["height"], 1045);
        assert_eq!(r_model[0]["source_width"], 2400);
        assert_eq!(r_model[0]["source_height"], 1600);
        assert_eq!(r_model[0]["mime"], "image/jpeg");
        assert_eq!(ba_imaging::image_dimensions(&model_out).unwrap(), (1568, 1045));
        let (mw, mh, mpx) =
            ba_imaging::decode_rgba8(&std::fs::read(&model_out).unwrap()).unwrap();
        assert_eq!((mw, mh), (1568, 1045));
        let left = ((500 * mw + 200) * 4) as usize;
        let right = ((500 * mw + 1300) * 4) as usize;
        assert!(mpx[left] > 200 && mpx[left + 2] < 50, "left={:?}", &mpx[left..left + 4]);
        assert!(mpx[right + 2] > 190 && mpx[right] < 50, "right={:?}", &mpx[right..right + 4]);

        // --max-edge 640: 2400x1600 -> 640x427 (PNG)
        let edge_out = dir.path().join("edge.png");
        let edge_s = edge_out.to_string_lossy().into_owned();
        let r_edge = invoke(&["resize", &src_s, &edge_s, "--max-edge", "640"]).unwrap();
        assert_eq!(r_edge[0]["width"], 640);
        assert_eq!(r_edge[0]["height"], 427);
        assert_eq!(r_edge[0]["mime"], "image/png");
        let (ew, eh, epx) = ba_imaging::decode_rgba8(&std::fs::read(&edge_out).unwrap()).unwrap();
        assert_eq!((ew, eh), (640, 427));
        let el = ((200 * ew + 100) * 4) as usize;
        let er = ((200 * ew + 500) * 4) as usize;
        assert_eq!(&epx[el..el + 4], &[220, 60, 30, 255]);
        assert_eq!(&epx[er..er + 4], &[30, 90, 210, 255]);

        // --width / --height via image.resize command entry point
        let exact_out = dir.path().join("exact.png");
        let r_exact = measure_command(
            "image.resize",
            &json!({
                "path": src_s,
                "out": exact_out.to_string_lossy(),
                "width": 320,
                "height": 200,
            }),
        )
        .unwrap();
        assert_eq!(r_exact["width"], 320);
        assert_eq!(r_exact["height"], 200);
        assert_eq!(ba_imaging::image_dimensions(&exact_out).unwrap(), (320, 200));

        // --max-edge never upscales.
        let no_up = dir.path().join("noup.png");
        let r_noup = invoke(&[
            "resize",
            &edge_s,
            &no_up.to_string_lossy(),
            "--max-edge=2000",
        ])
        .unwrap();
        assert_eq!((r_noup[0]["width"].as_u64(), r_noup[0]["height"].as_u64()), (Some(640), Some(427)));

        // Invalid mode combinations are rejected.
        assert!(invoke(&["resize", &src_s, &edge_s]).is_err());
        assert!(invoke(&["resize", &src_s, &edge_s, "--model", "--max-edge", "640"]).is_err());
        assert!(invoke(&["resize", &src_s, &edge_s, "--width", "320"]).is_err());
    }
}
