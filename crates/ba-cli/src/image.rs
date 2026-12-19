//! Local frame QA. No registry, Blender session or MCP round trip.
use crate::{CliError, Globals, out};
use ba_imaging::stats::{DiffFrame, Stats, StatsOptions, stats_file, stats_file_serial};
use serde_json::Value;
use std::{path::PathBuf, thread};

/// The daemon may have been launched in a different directory. Keep the
/// caller's spelling for receipts, including dots in single-file arguments.
pub struct CallerPaths {
    cwd: PathBuf,
    relative_sequence: bool,
    exact_batch: Vec<Option<String>>,
    singles: Vec<(&'static str, String)>,
}

impl CallerPaths {
    pub fn resolve(command: &str, params: &mut Value) -> Option<Self> {
        if !matches!(command, "image.stats" | "image.diff") {
            return None;
        }
        let cwd = std::env::current_dir().ok()?;
        let mut singles = Vec::new();
        let absolute = |v: &mut Value| -> Option<String> {
            let raw = v.as_str()?;
            if raw.is_empty() || raw.starts_with('~') || std::path::Path::new(raw).is_absolute() {
                return None;
            }
            let path = cwd.join(raw);
            let original = raw.to_owned();
            *v = Value::String(path.to_str()?.to_owned());
            Some(original)
        };
        // A predicate mask (r>80,g<25) is not a path.
        let mask_file = params["mask"]
            .as_str()
            .is_some_and(|m| m.parse::<ba_imaging::stats::Mask>().is_err());
        for key in [
            "path",
            "a",
            "b",
            "actual",
            "reference",
            "mask",
            "reference_mask",
            "crop_out",
            "heatmap_out",
        ] {
            if key == "mask" && !mask_file {
                continue;
            }
            if let Some(raw) = params.get_mut(key).and_then(absolute) {
                singles.push((key, raw));
            }
        }
        let relative_batch = params.get_mut("sequence").and_then(absolute).is_some();
        let mut exact_batch = Vec::new();
        if let Some(paths) = params.get_mut("paths").and_then(Value::as_array_mut) {
            // Expand caller-relative globs here so that mixed absolute and
            // relative batches retain their spelling and input order.
            let mut expanded = Vec::new();
            for p in paths.iter() {
                let raw = p.as_str()?;
                let matches = if raw.starts_with('~') || raw.starts_with("//") {
                    None
                } else {
                    expand(raw).ok()
                };
                for path in matches.unwrap_or_else(|| vec![PathBuf::from(raw)]) {
                    let mut value = Value::String(path.to_string_lossy().into_owned());
                    exact_batch.push(absolute(&mut value));
                    expanded.push(value);
                }
            }
            *paths = expanded;
        }
        Some(Self {
            cwd,
            singles,
            relative_sequence: relative_batch,
            exact_batch,
        })
    }

    pub fn restore(&self, value: &mut Value) {
        for (key, raw) in &self.singles {
            // A null crop_out says nothing was written: keep it.
            if let Some(path) = value.get_mut(*key).filter(|v| v.is_string()) {
                *path = Value::String(raw.clone());
            }
        }
        if let Some(rows) = value.get_mut("results").and_then(Value::as_array_mut) {
            let exact = self.exact_batch.len() == rows.len();
            for (i, row) in rows.iter_mut().enumerate() {
                if exact && let Some(raw) = &self.exact_batch[i] {
                    row["path"] = Value::String(raw.clone());
                }
                if !self.relative_sequence {
                    continue;
                }
                for key in ["a", "b"] {
                    if let Some(raw) = row[key].as_str()
                        && let Ok(rel) = std::path::Path::new(raw).strip_prefix(&self.cwd)
                    {
                        row[key] = Value::String(rel.to_string_lossy().into_owned());
                    }
                }
            }
        }
    }
}

const HELP: &str = "\
ba image stats PATH|GLOB... [--box BOX] [--luma-above N] [--luma-below N] [--mask 'r>80,g<25,b<40']
ba image diff (A B | --sequence 'frame_*.png') [--box BOX] [--threshold N]
BOX: x0,y0,x1,y1 inclusive, clamped pixels from top left; decimals or norm: use 0..1.
JSON lines: RGB8 (EXR linear → clipped sRGB8), alpha ignored; rounded Rec.709 luma, nearest-rank percentiles.
0..255: strict luma bounds; changed if any RGB delta > N (default 0); identical is exact, infinite PSNR is null.
ba image diff --actual A --reference B [--mask M [--reference-mask R] [--id-value N]] [--grid C,R] [--worst-tiles K] [--threshold T] [--crop-out P] [--heatmap-out P] [--gain G]
ba image stats PATH (--grid C,R | --patches JSON) [--highpass-radius R] [--profile-y Y] [--profile-x X] [--mask M [--id-value N]]
Look-dev, floats 0..1 (PNG display values, EXR linear): mae, rmse, psnr_db, ssim, bias_rgb = actual − reference, iou, worst tiles; per region mean/std, luma percentiles, highpass_rms.
";

/// Flags that select the float look-dev probes instead of the sRGB8 rows.
const LOOKDEV_FLAGS: [&str; 10] = [
    "--actual",
    "--reference",
    "--grid",
    "--patches",
    "--highpass-radius",
    "--profile-y",
    "--profile-x",
    "--profile-bins",
    "--id-value",
    "--space",
];

/// Whether the arguments ask for the look-dev probes: one of their flags, or a
/// stats --mask that names a file instead of an RGB predicate.
fn wants_lookdev(action: &str, args: &[String]) -> bool {
    let mut args = args.iter().take_while(|a| *a != "--").peekable();
    while let Some(arg) = args.next() {
        let (flag, inline) = arg
            .split_once('=')
            .map_or((arg.as_str(), None), |(f, v)| (f, Some(v)));
        if LOOKDEV_FLAGS.contains(&flag) {
            return true;
        }
        if action == "stats" && flag == "--mask" {
            let value = inline.or_else(|| args.peek().map(|v| v.as_str()));
            if value.is_some_and(|v| v.parse::<ba_imaging::stats::Mask>().is_err()) {
                return true;
            }
        }
    }
    false
}

/// `--kebab-flag value` pairs as the command's JSON parameters.
fn lookdev(action: &str, args: &[String], emit: &mut dyn FnMut(Value)) -> Result<(), String> {
    use ba_imaging::probe::command::{Disk, run_diff, run_stats};
    let mut params = serde_json::Map::new();
    let mut words = args[1..].iter().map(String::as_str);
    while let Some(arg) = words.next() {
        let Some(flag) = arg.strip_prefix("--") else {
            if action == "stats" && !params.contains_key("path") {
                params.insert("path".into(), arg.into());
                continue;
            }
            return Err(format!("unexpected argument '{arg}'"));
        };
        let (flag, inline) = flag
            .split_once('=')
            .map_or((flag, None), |(f, v)| (f, Some(v)));
        let key = flag.replace('-', "_");
        let value = inline
            .or_else(|| words.next())
            .filter(|v| !v.is_empty())
            .ok_or_else(|| format!("expected a value for --{flag}"))?;
        if params.contains_key(&key) {
            return Err(format!("duplicate --{flag}"));
        }
        let parsed = match key.as_str() {
            "grid" => Value::Array(
                value
                    .split(',')
                    .map(|n| n.trim().parse::<u64>().map(Value::from))
                    .collect::<Result<_, _>>()
                    .map_err(|_| "--grid expects COLS,ROWS")?,
            ),
            "patches" => serde_json::from_str(value).map_err(|e| format!("--patches: {e}"))?,
            "worst_tiles" | "threshold" | "gain" | "id_value" | "highpass_radius" | "profile_y"
            | "profile_x" | "profile_bins" => Value::from(
                value
                    .parse::<f64>()
                    .map_err(|_| format!("--{flag} expects a number"))?,
            ),
            "actual" | "reference" | "mask" | "reference_mask" | "crop_out" | "heatmap_out"
            | "space" | "path" => value.into(),
            _ => return Err(format!("unknown image {action} option: --{flag}")),
        };
        params.insert(key, parsed);
    }
    let params = Value::Object(params);
    emit(if action == "diff" {
        run_diff(&params, &mut Disk)?
    } else {
        run_stats(&params, &mut Disk)?
    });
    Ok(())
}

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

fn execute(words: &[String], mut emit: impl FnMut(Value)) -> Result<(), String> {
    let mut args = words.iter().map(String::as_str);
    let action = match args.next() {
        Some(cmd @ ("stats" | "diff")) => cmd,
        _ => return Err("expected image stats or image diff".into()),
    };
    if wants_lookdev(action, &words[1..]) {
        return lookdev(action, words, &mut emit);
    }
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
        for (path, result) in files.iter().zip(measure(&files, &options)?) {
            let mut value = serde_json::to_value(result).map_err(|e| e.to_string())?;
            value["path"] = path.to_string_lossy().as_ref().into();
            value["space"] = "srgb8".into();
            emit(value);
        }
        return Ok(());
    }

    let files = match (sequence, paths.as_slice()) {
        (None, [a, b]) => vec![PathBuf::from(a), PathBuf::from(b)],
        (Some(glob), []) => expand(glob)?,
        _ => return Err("diff needs two paths or --sequence 'frame_*.png'".into()),
    };
    if files.len() < 2 {
        return Err("--sequence needs at least two frames".into());
    }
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
                    if tx.send(DiffFrame::load(path)).is_err() {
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
                .compare(&next, options.crop, threshold)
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
    fn lookdev_flags_reach_the_float_probes() {
        let dir = tempfile::tempdir().unwrap();
        let path = |name: &str| dir.path().join(name).to_str().unwrap().to_owned();
        let target = RgbImage::from_fn(32, 16, |x, y| Rgb([x as u8 * 4, y as u8 * 8, 60]));
        let mut render = target.clone();
        for x in 0..8 {
            render.put_pixel(x, 2, Rgb([255, 0, 0]));
        }
        target.save(path("t.png")).unwrap();
        render.save(path("r.png")).unwrap();
        let out = invoke(&[
            "diff",
            "--actual",
            &path("r.png"),
            "--reference",
            &path("t.png"),
            "--grid=4,2",
            "--worst-tiles",
            "1",
            "--crop-out",
            &path("worst.png"),
        ])
        .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0]["space"], "display");
        assert_eq!(out[0]["tiles"][0]["w"], 8);
        assert!(out[0]["bias_rgb"][0].as_f64().unwrap() > 0.);
        assert!(std::path::Path::new(out[0]["crop_out"].as_str().unwrap()).is_file());
        let stats = invoke(&["stats", &path("r.png"), "--grid", "2,1", "--profile-x=3"]).unwrap();
        assert_eq!(stats[0]["regions"][1]["name"], "r0c1");
        assert_eq!(stats[0]["profile_x"]["luma"].as_array().unwrap().len(), 16);
        for args in [
            &["diff", "--actual", "a.png"][..],
            &[
                "diff",
                "--actual",
                "a.png",
                "--reference",
                "b.png",
                "--sequence",
                "x",
            ],
            &["stats", "a.png", "b.png", "--grid", "2,2"],
            &["stats", "a.png", "--grid", "2"],
            &["stats", "a.png", "--grid", "2,2", "--luma-above", "3"],
        ] {
            assert!(invoke(args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn mixed_inputs_and_bad_arguments() {
        assert_eq!(HELP.lines().count(), 8);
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
}
