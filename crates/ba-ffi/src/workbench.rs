//! Film workbench C ABI: warm-worker sequence rendering (`ba_scene_render_sequence`),
//! native `ba-edit` video/audio encoding (`ba_edit_encode_video`, `ba_edit_encode_sequence`,
//! `ba_scene_render_video`), and single-call beat stills + labeled contact sheets
//! (`ba_scene_render_beats`).
//!
//! Zero JSON. Zero arbitrary frame/resolution/audio-track caps. Zero worker respawn
//! between frames inside a sequence or beat sheet.
use super::*;
use ba_edit::{
    codec::sequence::{AudioTrack, EncodePreset, SequenceEncodeOptions, encode_frame_paths},
    time::Rate,
};
use ba_imaging::{ContactSheetOptions, RgbTile, compose_contact_sheet_rgb8};
use image::{DynamicImage, RgbaImage};
use std::{
    ffi::{CString, c_char, c_void},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

pub const BA_SEQ_PNG: u32 = 0;
pub const BA_SEQ_EXR: u32 = 1;

pub const BA_VIDEO_PREVIEW: u32 = 0;
pub const BA_VIDEO_MASTER: u32 = 1;
pub const BA_VIDEO_SOCIAL: u32 = 2;
pub const BA_VIDEO_PRORES: u32 = 3;

pub const BA_SHEET_GRID: u32 = 0;
pub const BA_SHEET_HERO_TOP: u32 = 1;

pub type BaProgressFn = unsafe extern "C" fn(
    frame_index: u32,
    total_frames: u32,
    frame_number: u32,
    elapsed_ms: f64,
    path: *const c_char,
    user_data: *mut c_void,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaSequenceOptions {
    pub start_frame: u32,
    pub end_frame: u32,
    pub step: u32,
    pub format: u32,
    pub overwrite: u32,
    pub denoise: u32,
    pub log_progress: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaAudioTrack {
    pub path: *const c_char,
    pub start_seconds: f64,
    pub gain_db: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaVideoOptions {
    pub fps_num: u32,
    pub fps_den: u32,
    pub preset: u32,
    pub crf: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaBeatMark {
    pub frame: u32,
    pub label: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaBeatsOptions {
    pub layout: u32,
    pub columns: u32,
    pub denoise: u32,
    pub log_progress: u32,
    pub title: *const c_char,
}

fn optional_text(p: *const c_char) -> Result<Option<String>> {
    if p.is_null() {
        return Ok(None);
    }
    // SAFETY: caller guarantees readable NUL-terminated string when non-null.
    let s = unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| invalid("invalid UTF-8"))?;
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(s.to_owned()))
    }
}

/// Format a filename pattern containing a single printf-style integer specifier
/// (`%d`, `%04d`, `%06d`, `%u`, `%04u`) or `{frame}` / `{frame:04}`.
/// Rejects path separators and `..` to prevent escaping `out_dir`.
pub(crate) fn format_frame_pattern(pattern: &str, frame: u32) -> Result<String> {
    if pattern.is_empty()
        || pattern.contains('/')
        || pattern.contains('\\')
        || pattern.contains("..")
        || pattern.contains('\0')
    {
        return Err(invalid("frame pattern must be a plain filename without path separators"));
    }
    if let Some(pos) = pattern.find('%') {
        let rest = &pattern[pos + 1..];
        let mut zero_pad = false;
        let mut width_str = String::new();
        let mut spec_end = None;
        for (idx, ch) in rest.char_indices() {
            if idx == 0 && ch == '0' {
                zero_pad = true;
                continue;
            }
            if ch.is_ascii_digit() {
                width_str.push(ch);
                continue;
            }
            if ch == 'd' || ch == 'u' {
                spec_end = Some(pos + 1 + idx + ch.len_utf8());
            }
            break;
        }
        let Some(end) = spec_end else {
            return Err(invalid(
                "unsupported format specifier in frame pattern (use %d, %04d, or %06d)",
            ));
        };
        let suffix = &pattern[end..];
        if suffix.contains('%') {
            return Err(invalid("frame pattern may contain at most one % specifier"));
        }
        let width: usize = if width_str.is_empty() {
            0
        } else {
            width_str
                .parse()
                .map_err(|_| invalid("invalid width in frame pattern"))?
        };
        let formatted = if zero_pad && width > 0 {
            format!("{frame:0width$}")
        } else if width > 0 {
            format!("{frame:width$}")
        } else {
            frame.to_string()
        };
        return Ok(format!("{}{formatted}{suffix}", &pattern[..pos]));
    }
    if let Some(start) = pattern.find("{frame") {
        let rest = &pattern[start + 6..];
        let Some(close) = rest.find('}') else {
            return Err(invalid("unclosed {frame} placeholder in pattern"));
        };
        let spec = &rest[..close];
        let formatted = if spec.is_empty() {
            frame.to_string()
        } else if let Some(w_str) = spec.strip_prefix(":0") {
            let width: usize = w_str
                .parse()
                .map_err(|_| invalid("invalid {frame:0N} width"))?;
            format!("{frame:0width$}")
        } else {
            return Err(invalid("unsupported {frame} format (use {frame} or {frame:04})"));
        };
        let end = start + 6 + close + 1;
        return Ok(format!("{}{formatted}{}", &pattern[..start], &pattern[end..]));
    }
    Ok(pattern.to_owned())
}

fn resolve_frame_range(start: u32, end: u32, step: u32) -> Result<Vec<u32>> {
    if end < start {
        return Err(invalid(&format!("the frames run from {start} to {end} | fix: set end_frame at or after start_frame")));
    }
    let step = if step == 0 { 1 } else { step };
    let count = ((u64::from(end) - u64::from(start)) / u64::from(step)) + 1;
    let count_usize =
        usize::try_from(count).map_err(|_| invalid("frame count exceeds addressable memory"))?;
    let mut frames = Vec::with_capacity(count_usize);
    let mut cur = start;
    loop {
        frames.push(cur);
        match cur.checked_add(step) {
            Some(next) if next <= end => cur = next,
            _ => break,
        }
    }
    Ok(frames)
}

fn default_pattern(format: u32) -> Result<&'static str> {
    match format {
        BA_SEQ_PNG => Ok("frame_%04d.png"),
        BA_SEQ_EXR => Ok("frame_%04d.exr"),
        _ => Err(invalid("unknown sequence format (expected BA_SEQ_PNG or BA_SEQ_EXR)")),
    }
}

fn write_exr_rgba32f(path: &Path, width: u32, height: u32, linear: &[[f32; 4]]) -> Result {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| invalid("EXR image dimensions overflow"))?;
    if linear.len() != expected {
        return Err(engine(format!(
            "linear framebuffer length {} does not match {}x{}",
            linear.len(),
            width,
            height
        )));
    }
    let w = width as usize;
    exr::prelude::write_rgba_file(path, w, height as usize, |x, y| {
        let p = linear[y * w + x];
        (p[0], p[1], p[2], p[3])
    })
    .map_err(engine)
}

fn write_rendered_frame(path: &Path, format: u32, rendered: &worker::RenderedFrame) -> Result {
    match format {
        BA_SEQ_PNG => {
            let img = RgbaImage::from_raw(rendered.width, rendered.height, rendered.rgba8.clone())
                .ok_or_else(|| engine("malformed RGBA8 framebuffer from Cycles worker"))?;
            img.save_with_format(path, image::ImageFormat::Png)
                .map_err(engine)
        }
        BA_SEQ_EXR => write_exr_rgba32f(path, rendered.width, rendered.height, &rendered.linear),
        _ => Err(invalid("unknown sequence format")),
    }
}

fn invoke_progress(
    cb: Option<BaProgressFn>,
    user_data: *mut c_void,
    idx: usize,
    total: usize,
    frame: u32,
    elapsed_ms: f64,
    path: &Path,
) -> Result {
    let Some(cb) = cb else {
        return Ok(());
    };
    let c_path = CString::new(path.to_string_lossy().as_ref())
        .map_err(|_| invalid("output path contains NUL"))?;
    let rc = unsafe {
        cb(
            idx as u32,
            total as u32,
            frame,
            elapsed_ms,
            c_path.as_ptr(),
            user_data,
        )
    };
    if rc != 0 {
        return Err(engine("cancelled by progress callback"));
    }
    Ok(())
}

pub(crate) fn sanitize_beat_slug(label: &str) -> String {
    let mut out = String::with_capacity(label.len());
    let mut prev_sep = true;
    for ch in label.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep && (ch == '_' || ch == '-' || ch.is_ascii_whitespace()) {
            out.push('_');
            prev_sep = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        "beat".to_owned()
    } else {
        out
    }
}

fn parse_video_options(
    options: *const BaVideoOptions,
    audio_tracks: *const BaAudioTrack,
    audio_count: usize,
) -> Result<SequenceEncodeOptions> {
    let opts = if options.is_null() {
        BaVideoOptions {
            fps_num: 24,
            fps_den: 1,
            preset: BA_VIDEO_PREVIEW,
            crf: 0,
        }
    } else {
        unsafe { pointer(options.cast_mut())?.read() }
    };
    let fps_num = if opts.fps_num == 0 { 24 } else { opts.fps_num };
    let fps_den = if opts.fps_den == 0 { 1 } else { opts.fps_den };
    let rate = Rate::new(fps_num, fps_den).map_err(|e| invalid(&e.to_string()))?;
    let preset = match opts.preset {
        BA_VIDEO_PREVIEW => EncodePreset::Preview,
        BA_VIDEO_MASTER => EncodePreset::Master,
        BA_VIDEO_SOCIAL => EncodePreset::Social,
        BA_VIDEO_PRORES => EncodePreset::ProRes,
        _ => {
            return Err(invalid(
                "unknown video preset (expected BA_VIDEO_PREVIEW..BA_VIDEO_PRORES)",
            ));
        }
    };
    let crf_override = if opts.crf == 0 {
        None
    } else if opts.crf <= 51 {
        Some(opts.crf as u8)
    } else {
        return Err(invalid("CRF must be 0 (preset default) or 1..=51"));
    };
    let raw_tracks = unsafe { slice(audio_tracks, audio_count)? };
    let mut tracks = Vec::with_capacity(raw_tracks.len());
    for t in raw_tracks {
        let p = unsafe { path_text(t.path)? };
        if !t.start_seconds.is_finite() || !t.gain_db.is_finite() {
            return Err(invalid("non-finite audio track timing or gain"));
        }
        tracks.push(AudioTrack {
            path: PathBuf::from(p),
            start_seconds: t.start_seconds,
            gain_db: t.gain_db,
        });
    }
    Ok(SequenceEncodeOptions {
        rate,
        preset,
        crf_override,
        audio_tracks: tracks,
    })
}

struct SequenceJob<'a> {
    scene: u64,
    cfg: BaFilm,
    device: &'a str,
    out_dir: &'a Path,
    pattern: &'a str,
    frames: &'a [u32],
    opts: BaSequenceOptions,
    progress_cb: Option<BaProgressFn>,
    progress_user_data: *mut c_void,
}

fn render_snapshot_for(scene: u64, frame: u32, cfg: &BaFilm) -> Result<ba_data_abi::scene_graph::Snapshot> {
    if engine::is_engine_scene(scene) {
        let _ = cfg.interval()?;
        let snapshot = engine::with_engine(scene, |ctx| {
            engine::spatial_render::snapshot_at_frame(ctx, frame)
        })?;
        Ok(snapshot.as_ref().clone())
    } else {
        with(&SCENES, scene, |d| {
            d.export_snapshot_configured(
                frame,
                [cfg.width, cfg.height, cfg.samples],
                cfg.interval()?,
                |_| Ok(()),
            )
        })
    }
}

fn render_preview_frame_for(
    scene: u64,
    frame: u32,
    cfg: &BaFilm,
    preset: ba_core::preview_raster::Preset,
    dev: ba_core::preview_raster::Device,
    need_linear: bool,
) -> Result<worker::RenderedFrame> {
    let out = if engine::is_engine_scene(scene) {
        let _ = cfg.interval()?;
        engine::with_engine(scene, |ctx| {
            ctx.render_preview_at_frame(
                Some(frame),
                preset,
                cfg.width,
                cfg.height,
                dev,
                false,
                false,
            )
        })?
    } else {
        let snapshot = render_snapshot_for(scene, frame, cfg)?;
        crate::render_preview_snapshot(
            &snapshot, preset, cfg.width, cfg.height, dev, false, false,
        )?
    };
    let linear = if need_linear {
        crate::preview_rgba_to_linear(&out.rgba)
    } else {
        Vec::new()
    };
    Ok(worker::RenderedFrame {
        width: out.width,
        height: out.height,
        rgba8: out.rgba,
        linear,
        elapsed_ms: out.elapsed_ms,
    })
}

fn render_sequence_inner(job: SequenceJob<'_>) -> Result<Vec<PathBuf>> {
    let SequenceJob {
        scene,
        cfg,
        device,
        out_dir,
        pattern,
        frames,
        opts,
        progress_cb,
        progress_user_data,
    } = job;
    if cfg.width == 0 || cfg.height == 0 || cfg.samples == 0 {
        return Err(invalid("film width, height and samples must be positive"));
    }
    if frames.is_empty() {
        return Err(invalid("sequence frame list is empty"));
    }
    if frames.len() > 1
        && format_frame_pattern(pattern, frames[0])? == format_frame_pattern(pattern, frames[1])?
    {
        return Err(invalid(
            "frame pattern must include a frame number placeholder (e.g. frame_%04d.png) for multi-frame sequences",
        ));
    }
    fs::create_dir_all(out_dir).map_err(crate::io_at(out_dir))?;
    let preview = match crate::active_preview_preset() {
        Some(preset) => Some((preset, crate::parse_preview_device(device)?)),
        None => None,
    };
    let cycles_device = if preview.is_none() {
        Some(worker::normalize_device(device)?)
    } else {
        None
    };
    let denoise = opts.denoise != 0;
    let overwrite = opts.overwrite != 0;
    let total = frames.len();
    let mut out_paths = Vec::with_capacity(total);
    let mut warm: Option<worker::WarmCycles> = None;

    for (idx, &frame) in frames.iter().enumerate() {
        let filename = format_frame_pattern(pattern, frame)?;
        let out_path = out_dir.join(filename);
        let resumed = !overwrite
            && out_path
                .metadata()
                .is_ok_and(|m| m.is_file() && m.len() > 0);
        let elapsed_ms = if resumed {
            0.0
        } else {
            let rendered = if let Some((preset, dev)) = preview {
                render_preview_frame_for(
                    scene,
                    frame,
                    &cfg,
                    preset,
                    dev,
                    opts.format == BA_SEQ_EXR,
                )?
            } else {
                let device = cycles_device.as_deref().expect("cycles device");
                let snapshot = render_snapshot_for(scene, frame, &cfg)?;
                if worker::has_live_hook() {
                    worker::render_snapshot_full(
                        snapshot,
                        cfg.width,
                        cfg.height,
                        cfg.samples,
                        device,
                        denoise,
                    )?
                } else {
                    let runner = warm.get_or_insert_with(worker::WarmCycles::new);
                    runner.render(
                        Arc::new(snapshot),
                        cfg.width,
                        cfg.height,
                        cfg.samples,
                        device,
                        denoise,
                    )?
                }
            };
            write_rendered_frame(&out_path, opts.format, &rendered)?;
            rendered.elapsed_ms
        };
        if opts.log_progress != 0 {
            let tag = if resumed { "resumed" } else { "rendered" };
            eprintln!(
                "[{:>4}/{total}] frame {frame:04} ({tag}, {elapsed_ms:.1} ms) -> {}",
                idx + 1,
                out_path.display()
            );
        }
        invoke_progress(
            progress_cb,
            progress_user_data,
            idx,
            total,
            frame,
            elapsed_ms,
            &out_path,
        )?;
        out_paths.push(out_path);
    }
    Ok(out_paths)
}

/// # Safety
/// See `include/baku.h` for pointer, slice, and callback contracts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_render_sequence(
    scene: u64,
    film: *const BaFilm,
    device: *const c_char,
    out_dir: *const c_char,
    pattern: *const c_char,
    sparse_frames: *const u32,
    sparse_count: usize,
    options: *const BaSequenceOptions,
    progress_cb: Option<BaProgressFn>,
    progress_user_data: *mut c_void,
) -> BaStatus {
    boundary(|| {
        let cfg = unsafe { pointer(film.cast_mut())?.read() };
        let opts = unsafe { pointer(options.cast_mut())?.read() };
        if opts.format > BA_SEQ_EXR || opts.overwrite > 1 || opts.denoise > 1 || opts.log_progress > 1 {
            return Err(invalid("invalid sequence option flag"));
        }
        let dev = unsafe {
            if crate::active_preview_preset().is_some() {
                crate::raw_cstr(device)?
            } else {
                text(device)?
            }
        };
        let out_dir_str = unsafe { path_text(out_dir)? };
        let pat = optional_text(pattern)?
            .unwrap_or_else(|| default_pattern(opts.format).unwrap().to_owned());
        let frames = if sparse_count > 0 {
            unsafe { slice(sparse_frames, sparse_count)? }.to_vec()
        } else {
            resolve_frame_range(opts.start_frame, opts.end_frame, opts.step)?
        };
        render_sequence_inner(SequenceJob {
            scene,
            cfg,
            device: &dev,
            out_dir: Path::new(&out_dir_str),
            pattern: &pat,
            frames: &frames,
            opts,
            progress_cb,
            progress_user_data,
        })?;
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h` for pointer and slice contracts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_edit_encode_video(
    frame_paths: *const *const c_char,
    frame_count: usize,
    audio_tracks: *const BaAudioTrack,
    audio_count: usize,
    options: *const BaVideoOptions,
    out_path: *const c_char,
) -> BaStatus {
    boundary(|| {
        worker::register_edit_lib_dirs();
        if frame_count == 0 {
            return Err(invalid("frame_count must be > 0"));
        }
        let raw_paths = unsafe { slice(frame_paths, frame_count)? };
        let mut paths = Vec::with_capacity(raw_paths.len());
        for &p in raw_paths {
            paths.push(PathBuf::from(unsafe { path_text(p)? }));
        }
        let out = unsafe { path_text(out_path)? };
        let opts = parse_video_options(options, audio_tracks, audio_count)?;
        encode_frame_paths(&paths, &opts, Path::new(&out)).map_err(engine)
    })
}

/// # Safety
/// See `include/baku.h` for pointer and slice contracts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_edit_encode_sequence(
    frames_dir: *const c_char,
    pattern: *const c_char,
    start_frame: u32,
    end_frame: u32,
    step: u32,
    audio_tracks: *const BaAudioTrack,
    audio_count: usize,
    options: *const BaVideoOptions,
    out_path: *const c_char,
) -> BaStatus {
    boundary(|| {
        worker::register_edit_lib_dirs();
        let dir_str = unsafe { path_text(frames_dir)? };
        let pat = optional_text(pattern)?.unwrap_or_else(|| "frame_%04d.png".to_owned());
        let out = unsafe { path_text(out_path)? };
        let frames = resolve_frame_range(start_frame, end_frame, step)?;
        let dir = Path::new(&dir_str);
        let mut paths = Vec::with_capacity(frames.len());
        for frame in frames {
            paths.push(dir.join(format_frame_pattern(&pat, frame)?));
        }
        let opts = parse_video_options(options, audio_tracks, audio_count)?;
        encode_frame_paths(&paths, &opts, Path::new(&out)).map_err(engine)
    })
}

/// # Safety
/// See `include/baku.h` for pointer, slice, and callback contracts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_render_video(
    scene: u64,
    film: *const BaFilm,
    device: *const c_char,
    keep_frames_dir: *const c_char,
    seq_options: *const BaSequenceOptions,
    audio_tracks: *const BaAudioTrack,
    audio_count: usize,
    video_options: *const BaVideoOptions,
    out_path: *const c_char,
    progress_cb: Option<BaProgressFn>,
    progress_user_data: *mut c_void,
) -> BaStatus {
    boundary(|| {
        worker::register_edit_lib_dirs();
        let cfg = unsafe { pointer(film.cast_mut())?.read() };
        let s_opts = unsafe { pointer(seq_options.cast_mut())?.read() };
        if s_opts.format > BA_SEQ_EXR
            || s_opts.overwrite > 1
            || s_opts.denoise > 1
            || s_opts.log_progress > 1
        {
            return Err(invalid("invalid sequence option flag"));
        }
        let dev = unsafe {
            if crate::active_preview_preset().is_some() {
                crate::raw_cstr(device)?
            } else {
                text(device)?
            }
        };
        let out = unsafe { path_text(out_path)? };
        let keep_dir = optional_text(keep_frames_dir)?.map(resolve_host_path);
        let v_opts = parse_video_options(video_options, audio_tracks, audio_count)?;
        let frames = resolve_frame_range(s_opts.start_frame, s_opts.end_frame, s_opts.step)?;
        let pat = default_pattern(s_opts.format)?;

        let _tmp_guard;
        let frames_dir: PathBuf = if let Some(dir) = keep_dir {
            _tmp_guard = None;
            PathBuf::from(dir)
        } else {
            let tmp = worker::scratch()?;
            let p = tmp.path().to_path_buf();
            _tmp_guard = Some(tmp);
            p
        };

        let rendered_paths = render_sequence_inner(SequenceJob {
            scene,
            cfg,
            device: &dev,
            out_dir: &frames_dir,
            pattern: pat,
            frames: &frames,
            opts: s_opts,
            progress_cb,
            progress_user_data,
        })?;
        encode_frame_paths(&rendered_paths, &v_opts, Path::new(&out)).map_err(engine)
    })
}

/// # Safety
/// See `include/baku.h` for pointer, slice, and callback contracts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_render_beats(
    scene: u64,
    film: *const BaFilm,
    device: *const c_char,
    out_dir: *const c_char,
    beats: *const BaBeatMark,
    beat_count: usize,
    options: *const BaBeatsOptions,
    progress_cb: Option<BaProgressFn>,
    progress_user_data: *mut c_void,
) -> BaStatus {
    boundary(|| {
        let cfg = unsafe { pointer(film.cast_mut())?.read() };
        if cfg.width == 0 || cfg.height == 0 || cfg.samples == 0 {
            return Err(invalid("film width, height and samples must be positive"));
        }
        let opts = if options.is_null() {
            BaBeatsOptions {
                layout: BA_SHEET_GRID,
                columns: 0,
                denoise: 0,
                log_progress: 0,
                title: std::ptr::null(),
            }
        } else {
            unsafe { pointer(options.cast_mut())?.read() }
        };
        if opts.layout > BA_SHEET_HERO_TOP || opts.denoise > 1 || opts.log_progress > 1 {
            return Err(invalid("invalid beats option flag"));
        }
        let title = optional_text(opts.title)?;
        let preview_preset = crate::active_preview_preset();
        let raw_dev = unsafe {
            if preview_preset.is_some() {
                crate::raw_cstr(device)?
            } else {
                text(device)?
            }
        };
        let preview = match preview_preset {
            Some(preset) => Some((preset, crate::parse_preview_device(&raw_dev)?)),
            None => None,
        };
        let cycles_dev = if preview.is_none() {
            Some(worker::normalize_device(&raw_dev)?)
        } else {
            None
        };
        let out_root = PathBuf::from(unsafe { path_text(out_dir)? });
        let beats_dir = out_root.join("beats");
        fs::create_dir_all(&beats_dir).map_err(crate::io_at(&beats_dir))?;

        let marks: Vec<(u32, String)> = if beat_count > 0 {
            let raw = unsafe { slice(beats, beat_count)? };
            let mut out = Vec::with_capacity(raw.len());
            for m in raw {
                let lbl = optional_text(m.label)?.unwrap_or_else(|| format!("F{:03}", m.frame));
                out.push((m.frame, lbl));
            }
            out
        } else if engine::is_engine_scene(scene) {
            engine::with_engine(scene, |ctx| {
                let scene_h = ctx.engine.active_scene().map_err(engine::shim_err)?;
                let value = ctx.engine.value(scene_h).map_err(engine::shim_err)?;
                let mut out = Vec::new();
                for marker in value.list("timeline_markers") {
                    let raw_frame = marker.int("frame");
                    if raw_frame < 0 {
                        continue;
                    }
                    let frame = u32::try_from(raw_frame)
                        .map_err(|_| invalid("beat frame out of range"))?;
                    let name = marker.string("name").to_owned();
                    out.push((
                        frame,
                        if name.is_empty() {
                            format!("F{frame:03}")
                        } else {
                            name
                        },
                    ));
                }
                if out.is_empty() {
                    return Err(invalid(
                        "no beats provided and no beats registered via ba_scene_beat",
                    ));
                }
                out.sort_by_key(|(frame, _)| *frame);
                Ok(out)
            })?
        } else {
            with(&SCENES, scene, |d| {
                if d.film.beats.is_empty() {
                    return Err(invalid(
                        "no beats provided and no beats registered via ba_scene_beat",
                    ));
                }
                Ok(d.film
                    .beats
                    .iter()
                    .map(|(&f, name)| (f, name.clone()))
                    .collect())
            })?
        };

        let denoise = opts.denoise != 0;
        let total = marks.len();
        let mut tiles = Vec::with_capacity(total);
        let mut warm: Option<worker::WarmCycles> = None;

        for (idx, (frame, label)) in marks.iter().enumerate() {
            let rendered = if let Some((preset, dev)) = preview {
                render_preview_frame_for(scene, *frame, &cfg, preset, dev, false)?
            } else {
                let dev = cycles_dev.as_deref().expect("cycles device");
                let snapshot = render_snapshot_for(scene, *frame, &cfg)?;
                if worker::has_live_hook() {
                    worker::render_snapshot_full(
                        snapshot,
                        cfg.width,
                        cfg.height,
                        cfg.samples,
                        dev,
                        denoise,
                    )?
                } else {
                    let runner = warm.get_or_insert_with(worker::WarmCycles::new);
                    runner.render(
                        Arc::new(snapshot),
                        cfg.width,
                        cfg.height,
                        cfg.samples,
                        dev,
                        denoise,
                    )?
                }
            };
            let slug = sanitize_beat_slug(label);
            let still_path = beats_dir.join(format!("{:02}_{slug}.png", idx + 1));
            let rgba = RgbaImage::from_raw(rendered.width, rendered.height, rendered.rgba8)
                .ok_or_else(|| engine("malformed RGBA8 framebuffer from Cycles worker"))?;
            rgba.save_with_format(&still_path, image::ImageFormat::Png)
                .map_err(engine)?;
            let rgb = DynamicImage::ImageRgba8(rgba).into_rgb8();
            let tile_label = format!("F{frame:03}  {label}");
            tiles.push(RgbTile {
                width: rgb.width(),
                height: rgb.height(),
                rgb: rgb.into_raw(),
                frame: i64::from(*frame),
                label: Some(tile_label),
                alpha: None,
            });
            if opts.log_progress != 0 {
                eprintln!(
                    "[{:>2}/{total}] beat F{frame:03} '{label}' ({:.1} ms) -> {}",
                    idx + 1,
                    rendered.elapsed_ms,
                    still_path.display()
                );
            }
            invoke_progress(
                progress_cb,
                progress_user_data,
                idx,
                total,
                *frame,
                rendered.elapsed_ms,
                &still_path,
            )?;
        }

        let sheet_path = out_root.join("contact_sheet.png");
        compose_contact_sheet_rgb8(
            tiles,
            &ContactSheetOptions {
                cols: opts.columns as usize,
                border: 6,
                max_pixels: u64::MAX,
                title,
                hero_top: opts.layout == BA_SHEET_HERO_TOP,
                ..Default::default()
            },
            &sheet_path,
        )
        .map_err(engine)?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_pattern_formatting_and_traversal_rejection() {
        assert_eq!(format_frame_pattern("frame_%04d.png", 7).unwrap(), "frame_0007.png");
        assert_eq!(format_frame_pattern("shot_%d.exr", 42).unwrap(), "shot_42.exr");
        assert_eq!(format_frame_pattern("f_{frame:05}.png", 3).unwrap(), "f_00003.png");
        assert!(format_frame_pattern("../escape_%04d.png", 1).is_err());
        assert!(format_frame_pattern("sub/frame_%04d.png", 1).is_err());
        assert!(format_frame_pattern("bad_%s.png", 1).is_err());
    }

    #[test]
    fn beat_slug_sanitizes_cleanly() {
        assert_eq!(sanitize_beat_slug("Hero Rise!"), "hero_rise");
        assert_eq!(sanitize_beat_slug("01 - Wide Shot"), "01_wide_shot");
        assert_eq!(sanitize_beat_slug("   "), "beat");
    }

    #[test]
    fn sequence_validation_rejects_bad_ranges() {
        assert!(resolve_frame_range(10, 5, 1).is_err());
        assert_eq!(resolve_frame_range(1, 5, 2).unwrap(), vec![1, 3, 5]);
        assert_eq!(resolve_frame_range(0, 0, 0).unwrap(), vec![0]);
    }

    #[test]
    fn sequence_resume_progress_exr_beats_and_video_encode_end_to_end() {
        let mut s = 0u64;
        let mut box_id = 0u32;
        unsafe {
            assert_eq!(ba_scene_new(&mut s), BaStatus::Ok);
            assert_eq!(
                ba_scene_primitive(s, c"Cube".as_ptr(), 0, 1.0, 1.0, 1.0, 0, &mut box_id),
                BaStatus::Ok
            );
        }

        let dir = tempfile::tempdir().unwrap();
        let seq_dir = dir.path().join("seq_png");
        let exr_dir = dir.path().join("seq_exr");
        let beats_grid_dir = dir.path().join("beats_grid");
        let beats_hero_dir = dir.path().join("beats_hero");

        let render_calls = std::sync::atomic::AtomicUsize::new(0);
        let mut hook = |_snap: Arc<ba_data_abi::scene_graph::Snapshot>,
                        w: u32,
                        h: u32,
                        _spp: u32,
                        _dev: &str,
                        _denoise: bool|
         -> anyhow::Result<worker::RenderedFrame> {
            let call_n = render_calls.fetch_add(1, Ordering::Relaxed) + 1;
            let n = (w as usize) * (h as usize);
            let tone = ((call_n * 35) % 220 + 25) as u8;
            let mut rgba8 = Vec::with_capacity(n * 4);
            let mut linear = Vec::with_capacity(n);
            for _ in 0..n {
                rgba8.extend_from_slice(&[tone, 110, 210u8.saturating_sub(tone / 2), 255]);
                linear.push([tone as f32 / 255.0, 0.43, 0.65, 1.0]);
            }
            Ok(worker::RenderedFrame {
                width: w,
                height: h,
                rgba8,
                linear,
                elapsed_ms: 12.5,
            })
        };

        let film = BaFilm {
            width: 64,
            height: 48,
            samples: 4,
            columns: 0,
            shutter: 0.0,
        };

        struct CbState {
            seen: Vec<(u32, u32, u32, f64)>,
            cancel_at: Option<u32>,
        }
        unsafe extern "C" fn cb(
            idx: u32,
            total: u32,
            frame: u32,
            elapsed_ms: f64,
            path: *const c_char,
            ud: *mut c_void,
        ) -> i32 {
            assert!(!path.is_null());
            let st = unsafe { &mut *ud.cast::<CbState>() };
            st.seen.push((idx, total, frame, elapsed_ms));
            if st.cancel_at == Some(idx) { 1 } else { 0 }
        }

        // 1. Render 4-frame PNG sequence with progress callback.
        let mut cb_state = CbState {
            seen: Vec::new(),
            cancel_at: None,
        };
        let c_seq_dir = CString::new(seq_dir.to_str().unwrap()).unwrap();
        let seq_opts = BaSequenceOptions {
            start_frame: 1,
            end_frame: 4,
            step: 1,
            format: BA_SEQ_PNG,
            overwrite: 1,
            denoise: 0,
            log_progress: 0,
        };
        let st = host::with_host_context_full(None, Some(&mut hook), || unsafe {
            ba_scene_render_sequence(
                s,
                &film,
                c"CPU".as_ptr(),
                c_seq_dir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                &seq_opts,
                Some(cb),
                (&mut cb_state as *mut CbState).cast(),
            )
        });
        assert_eq!(st, BaStatus::Ok, "render_sequence failed: {}", host::last_error_string());
        assert_eq!(render_calls.load(Ordering::Relaxed), 4);
        assert_eq!(cb_state.seen.len(), 4);
        assert!(seq_dir.join("frame_0001.png").is_file());
        assert!(seq_dir.join("frame_0004.png").is_file());

        // 2. Resume (overwrite = 0) skips all 4 existing files with 0 render calls!
        cb_state.seen.clear();
        let resume_opts = BaSequenceOptions {
            overwrite: 0,
            ..seq_opts
        };
        let st = host::with_host_context_full(None, Some(&mut hook), || unsafe {
            ba_scene_render_sequence(
                s,
                &film,
                c"CPU".as_ptr(),
                c_seq_dir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                &resume_opts,
                Some(cb),
                (&mut cb_state as *mut CbState).cast(),
            )
        });
        assert_eq!(st, BaStatus::Ok);
        assert_eq!(render_calls.load(Ordering::Relaxed), 4, "resume should skip all existing frames");
        assert!(cb_state.seen.iter().all(|x| x.3 == 0.0));

        // 3. Cancellation via progress callback stops cleanly after frame index 1.
        cb_state.seen.clear();
        cb_state.cancel_at = Some(1);
        let st = host::with_host_context_full(None, Some(&mut hook), || unsafe {
            ba_scene_render_sequence(
                s,
                &film,
                c"CPU".as_ptr(),
                c_seq_dir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                &seq_opts,
                Some(cb),
                (&mut cb_state as *mut CbState).cast(),
            )
        });
        assert_eq!(st, BaStatus::Engine);
        assert_eq!(cb_state.seen.len(), 2);

        // 4. Sparse EXR sequence writes valid float EXRs.
        let c_exr_dir = CString::new(exr_dir.to_str().unwrap()).unwrap();
        let sparse = [2u32, 8u32];
        let exr_opts = BaSequenceOptions {
            start_frame: 0,
            end_frame: 0,
            step: 1,
            format: BA_SEQ_EXR,
            overwrite: 1,
            denoise: 0,
            log_progress: 0,
        };
        let st = host::with_host_context_full(None, Some(&mut hook), || unsafe {
            ba_scene_render_sequence(
                s,
                &film,
                c"CPU".as_ptr(),
                c_exr_dir.as_ptr(),
                c"pass_%04d.exr".as_ptr(),
                sparse.as_ptr(),
                sparse.len(),
                &exr_opts,
                None,
                std::ptr::null_mut(),
            )
        });
        assert_eq!(st, BaStatus::Ok, "EXR sequence failed: {}", host::last_error_string());
        let exr_img = image::open(exr_dir.join("pass_0008.exr")).unwrap();
        assert_eq!((exr_img.width(), exr_img.height()), (64, 48));

        // 5. Beats in BOTH grid and hero_top layouts.
        let marks = [
            BaBeatMark { frame: 1, label: c"Establish".as_ptr() },
            BaBeatMark { frame: 6, label: c"Rise".as_ptr() },
            BaBeatMark { frame: 12, label: c"Apex".as_ptr() },
        ];
        for (layout, out_dir) in [(BA_SHEET_GRID, &beats_grid_dir), (BA_SHEET_HERO_TOP, &beats_hero_dir)] {
            let c_dir = CString::new(out_dir.to_str().unwrap()).unwrap();
            let b_opts = BaBeatsOptions {
                layout,
                columns: 0,
                denoise: 0,
                log_progress: 0,
                title: c"Demo Beats".as_ptr(),
            };
            let st = host::with_host_context_full(None, Some(&mut hook), || unsafe {
                ba_scene_render_beats(
                    s,
                    &film,
                    c"CPU".as_ptr(),
                    c_dir.as_ptr(),
                    marks.as_ptr(),
                    marks.len(),
                    &b_opts,
                    None,
                    std::ptr::null_mut(),
                )
            });
            assert_eq!(st, BaStatus::Ok, "render_beats failed: {}", host::last_error_string());
            assert!(out_dir.join("beats/01_establish.png").is_file());
            assert!(out_dir.join("beats/02_rise.png").is_file());
            assert!(out_dir.join("beats/03_apex.png").is_file());
            let sheet = image::open(out_dir.join("contact_sheet.png")).unwrap();
            assert!(sheet.width() >= 128 && sheet.height() >= 96);
        }

        // 6. Native video encode (sequence + one-shot render_video) when libba_media is installed.
        worker::register_edit_lib_dirs();
        if ba_edit::codec::sys::get().is_ok() {
            let mp4 = dir.path().join("from_seq.mp4");
            let c_mp4 = CString::new(mp4.to_str().unwrap()).unwrap();
            let v_opts = BaVideoOptions {
                fps_num: 24,
                fps_den: 1,
                preset: BA_VIDEO_PREVIEW,
                crf: 0,
            };
            let st = unsafe {
                ba_edit_encode_sequence(
                    c_seq_dir.as_ptr(),
                    c"frame_%04d.png".as_ptr(),
                    1,
                    4,
                    1,
                    std::ptr::null(),
                    0,
                    &v_opts,
                    c_mp4.as_ptr(),
                )
            };
            assert_eq!(st, BaStatus::Ok, "encode_sequence failed: {}", host::last_error_string());
            let timing = ba_edit::mp4::inspect(&mp4).unwrap();
            assert_eq!(timing.frames, 4);
            assert_eq!(timing.codec, "avc1");

            let one_shot_mp4 = dir.path().join("one_shot.mp4");
            let c_one = CString::new(one_shot_mp4.to_str().unwrap()).unwrap();
            let st = host::with_host_context_full(None, Some(&mut hook), || unsafe {
                ba_scene_render_video(
                    s,
                    &film,
                    c"CPU".as_ptr(),
                    std::ptr::null(),
                    &seq_opts,
                    std::ptr::null(),
                    0,
                    &v_opts,
                    c_one.as_ptr(),
                    None,
                    std::ptr::null_mut(),
                )
            });
            assert_eq!(st, BaStatus::Ok, "render_video failed: {}", host::last_error_string());
            let timing2 = ba_edit::mp4::inspect(&one_shot_mp4).unwrap();
            assert_eq!(timing2.frames, 4);
            assert_eq!(timing2.codec, "avc1");
        }

        unsafe {
            assert_eq!(ba_scene_free(s), BaStatus::Ok);
        }
    }
}