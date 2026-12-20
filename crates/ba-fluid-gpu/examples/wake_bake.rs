//! Bake an unlit boat-wake AOV sequence and report GPU vs total time.
//!
//! Defaults: 120 frames, 60 fps (2 s seamless loop), twin-outboard
//! `WakeConfig::default()`, output `wake-out`.

use ba_fluid_gpu::wake::bake::{self, SequenceOptions};
use ba_fluid_gpu::wake::{WakeConfig, WakeGpu};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

struct Args {
    out: PathBuf,
    width: Option<u32>,
    height: Option<u32>,
    frames: u32,
    fps: f64,
    duration: Option<f64>,
    seamless_loop: bool,
    bench: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            out: PathBuf::from("wake-out"),
            width: None,
            height: None,
            frames: 120,
            fps: 60.0,
            duration: None,
            seamless_loop: true,
            bench: false,
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut iter = env::args().skip(1);
    let mut frames_set = false;
    while let Some(arg) = iter.next() {
        let mut value = |flag: &str| -> Result<String, String> {
            iter.next()
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        match arg.as_str() {
            "--out" => args.out = PathBuf::from(value("--out")?),
            "--width" => args.width = Some(parse_u32(&value("--width")?, "--width")?),
            "--height" => args.height = Some(parse_u32(&value("--height")?, "--height")?),
            "--frames" => {
                args.frames = parse_u32(&value("--frames")?, "--frames")?;
                frames_set = true;
            }
            "--fps" => args.fps = parse_positive(&value("--fps")?, "--fps")?,
            "--duration" | "--seconds" => {
                args.duration = Some(parse_positive(&value("--duration")?, "--duration")?);
            }
            "--seamless-loop" => args.seamless_loop = true,
            "--no-seamless-loop" => args.seamless_loop = false,
            "--bench" => args.bench = true,
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument '{other}' (try --help)")),
        }
    }
    if frames_set && args.duration.is_some() {
        return Err("use either --frames or --duration, not both".into());
    }
    if let Some(duration) = args.duration {
        if !duration.is_finite() || duration <= 0.0 {
            return Err("--duration must be finite and positive".into());
        }
        let frames = (duration * args.fps).round();
        if !frames.is_finite() || frames < 1.0 || frames > f64::from(u32::MAX) {
            return Err("--duration resolves to an invalid frame count".into());
        }
        args.frames = frames as u32;
    }
    if !args.fps.is_finite() || args.fps <= 0.0 {
        return Err("--fps must be finite and positive".into());
    }
    Ok(args)
}

fn parse_u32(text: &str, flag: &str) -> Result<u32, String> {
    let value: u32 = text
        .parse()
        .map_err(|error| format!("{flag}: invalid integer '{text}': {error}"))?;
    if value == 0 {
        return Err(format!("{flag} must be positive"));
    }
    Ok(value)
}

fn parse_positive(text: &str, flag: &str) -> Result<f64, String> {
    let value: f64 = text
        .parse()
        .map_err(|error| format!("{flag}: invalid number '{text}': {error}"))?;
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("{flag} must be finite and positive"));
    }
    Ok(value)
}

fn print_help() {
    println!(
        "wake_bake — bake unlit linear wake EXR and PNG8 sequences\n\n\
         Options:\n  \
           --out <dir>            output directory (default: wake-out)\n  \
           --frames <n>           frame count (default: 120)\n  \
           --fps <rate>           frames per second (default: 60)\n  \
           --duration <seconds>   frame count = round(duration * fps)\n  \
           --width <px>           override WakeConfig::width\n  \
           --height <px>          override WakeConfig::height\n  \
           --no-seamless-loop     mark sequence as non-looping\n  \
           --bench                write benchmark.json into the output directory\n  \
           --help                 show this help"
    );
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args().map_err(|message| -> Box<dyn std::error::Error> { message.into() })?;

    let mut config = WakeConfig::default();
    if let Some(width) = args.width {
        config.transom_px[0] *= width as f32 / config.width as f32;
        config.width = width;
    }
    if let Some(height) = args.height {
        config.transom_px[1] *= height as f32 / config.height as f32;
        config.height = height;
    }
    let end = bake::frame_timestamp_ns(args.frames, args.fps)?;
    let loops = end > 0 && end.is_multiple_of(ba_fluid_gpu::wake::PERIOD_NS);
    let options = SequenceOptions::new(args.fps, args.frames, args.seamless_loop && loops)?;
    let gpu = WakeGpu::new()?;
    let total_start = Instant::now();
    let mut gpu_elapsed = Duration::ZERO;
    bake::bake_sequence(&args.out, &config, &options, |frame_index| {
        let t_ns = bake::frame_timestamp_ns(frame_index, options.fps)?;
        let gpu_start = Instant::now();
        let frame = gpu
            .frame(&config, t_ns)
            .map_err(|e| ba_fluid_gpu::FluidError::GpuExecution(e.to_string()))?;
        gpu_elapsed += gpu_start.elapsed();
        Ok(frame)
    })?;
    let total_elapsed = total_start.elapsed();

    let frames = f64::from(options.frame_count);
    let gpu_ms = gpu_elapsed.as_secs_f64() * 1000.0;
    let total_ms = total_elapsed.as_secs_f64() * 1000.0;
    let gpu_seconds = gpu_elapsed.as_secs_f64();
    let total_seconds = total_elapsed.as_secs_f64();
    let report = serde_json::json!({
        "frames": options.frame_count,
        "fps": options.fps,
        "width": config.width,
        "height": config.height,
        "meters_per_px": config.meters_per_px,
        "transom_px": config.transom_px,
        "props": config.props.len(),
        "seamless_loop": options.seamless_loop,
        "gpu_ms": gpu_ms,
        "total_ms": total_ms,
        "gpu_ms_per_frame": gpu_ms / frames,
        "total_ms_per_frame": total_ms / frames,
        "gpu_fps": if gpu_seconds > 0.0 { frames / gpu_seconds } else { 0.0 },
        "total_fps": if total_seconds > 0.0 { frames / total_seconds } else { 0.0 },
        "out": args.out.display().to_string(),
    });
    let text = serde_json::to_string(&report)?;
    if args.bench {
        let mut bytes = serde_json::to_vec_pretty(&report)?;
        bytes.push(b'\n');
        fs::write(args.out.join("benchmark.json"), bytes)?;
    }
    println!("WAKE_BENCH: {text}");
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("wake_bake: {error}");
        std::process::exit(1);
    }
}
