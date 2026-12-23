//! Direct frame-sequence + multi-track audio encoding through `ba-edit`'s native
//! bundled FFmpeg 8 codec library (`libba_media`): H.264 MP4 presets (`preview`,
//! `master`, `social`) and ProRes 422 HQ MOV (`prores`).
//!
//! No shell-out to external `ffmpeg`, no arbitrary frame count or audio track caps.
use super::*;
use crate::time::Rate;
use anyhow::{Context, Result, bail, ensure};
use image::RgbImage;
use std::path::{Path, PathBuf};

/// Named delivery preset for sequence video encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodePreset {
    /// Fast H.264 `yuv420p` MP4 (CRF 23), browser-ready.
    Preview,
    /// High-bitrate H.264 `yuv420p` MP4 (CRF 16), browser-ready.
    Master,
    /// Web/social H.264 `yuv420p` MP4 (CRF 20), browser-ready.
    Social,
    /// Apple ProRes 422 HQ (`apch`, `yuv422p10le`) MOV with 48 kHz AAC audio.
    ProRes,
}

impl EncodePreset {
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "preview" | "draft" => Ok(Self::Preview),
            "master" | "high" => Ok(Self::Master),
            "social" | "social-x" | "web" => Ok(Self::Social),
            "prores" | "prores422hq" | "mov" => Ok(Self::ProRes),
            other => bail!(
                "unknown video preset '{other}' (expected preview, master, social, or prores)"
            ),
        }
    }

    pub fn default_crf(self) -> u8 {
        match self {
            Self::Preview => 23,
            Self::Master => 16,
            Self::Social => 20,
            Self::ProRes => 0,
        }
    }
}

/// One audio track to mix onto the sequence timeline (WAV, MP3, FLAC, AAC/M4A, Ogg).
#[derive(Debug, Clone)]
pub struct AudioTrack {
    pub path: PathBuf,
    /// Start position on the movie timeline in seconds.
    /// Positive delays the clip; negative trims the clip start.
    pub start_seconds: f64,
    /// Gain adjustment in decibels (`0.0` = unity).
    pub gain_db: f32,
}

/// Parameters controlling sequence video + audio assembly.
#[derive(Debug, Clone)]
pub struct SequenceEncodeOptions {
    pub rate: Rate,
    pub preset: EncodePreset,
    /// Optional CRF override (1..=51) for H.264 presets; `None` uses the preset default.
    pub crf_override: Option<u8>,
    pub audio_tracks: Vec<AudioTrack>,
}

impl Default for SequenceEncodeOptions {
    fn default() -> Self {
        Self {
            rate: Rate::default(),
            preset: EncodePreset::Preview,
            crf_override: None,
            audio_tracks: Vec::new(),
        }
    }
}

/// Decode and mix an arbitrary number of audio tracks into an interleaved stereo 48 kHz
/// float buffer of exact length `total_samples` stereo frames (`total_samples * 2` f32s).
pub fn mix_audio_tracks(tracks: &[AudioTrack], total_samples: usize) -> Result<Vec<f32>> {
    ensure!(total_samples > 0, "video timeline has zero audio samples");
    let mut mix = vec![0.0f32; total_samples.checked_mul(2).context("audio buffer overflow")?];
    if tracks.is_empty() {
        return Ok(mix);
    }
    for track in tracks {
        ensure!(
            track.start_seconds.is_finite(),
            "audio track '{}' has non-finite start_seconds",
            track.path.display()
        );
        ensure!(
            track.gain_db.is_finite(),
            "audio track '{}' has non-finite gain_db",
            track.path.display()
        );
        let pcm = crate::decode_audio_48k_stereo(&track.path)
            .with_context(|| format!("decode audio track {}", track.path.display()))?;
        let track_frames = pcm.len() / 2;
        if track_frames == 0 {
            continue;
        }
        let gain = 10.0f32.powf(track.gain_db / 20.0);
        let offset = (track.start_seconds * f64::from(HZ)).round() as i64;
        let (src_start, dst_start) = if offset >= 0 {
            (0usize, offset as usize)
        } else {
            ((-offset) as usize, 0usize)
        };
        if dst_start >= total_samples || src_start >= track_frames {
            continue;
        }
        let copy_frames = (total_samples - dst_start).min(track_frames - src_start);
        for i in 0..copy_frames {
            let si = (src_start + i) * 2;
            let di = (dst_start + i) * 2;
            mix[di] += pcm[si] * gain;
            mix[di + 1] += pcm[si + 1] * gain;
        }
    }
    for sample in &mut mix {
        if !sample.is_finite() {
            *sample = 0.0;
        } else {
            *sample = sample.clamp(-1.0, 1.0);
        }
    }
    Ok(mix)
}

/// Load one rendered frame (PNG, EXR, JPEG, ...) as display-referred sRGB RGB8.
/// Linear EXR frames pass through Baku's AgX display transform so highlights roll off cleanly.
pub fn load_frame_rgb8(path: &Path) -> Result<RgbImage> {
    let is_exr = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("exr"));
    if is_exr {
        let dyn_img = image::open(path)
            .with_context(|| format!("open EXR frame {}", path.display()))?;
        let rgb32 = dyn_img.into_rgb32f();
        let (w, h) = rgb32.dimensions();
        ensure!(w > 0 && h > 0, "empty EXR frame {}", path.display());
        let view = ba_imaging::view::DisplayView::new("AgX", "", 0.0, 1.0)
            .map_err(|e| anyhow::anyhow!("AgX display view: {e}"))?;
        let mut out = vec![0u8; (w as usize) * (h as usize) * 3];
        for (dst, src) in out
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(rgb32.as_raw().as_chunks::<3>().0.iter())
        {
            let mapped = view.apply([src[0], src[1], src[2]]);
            for c in 0..3 {
                dst[c] = (mapped[c].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
        return RgbImage::from_raw(w, h, out).context("EXR display buffer size mismatch");
    }
    let img = image::open(path)
        .with_context(|| format!("open frame {}", path.display()))?
        .to_rgb8();
    ensure!(
        img.width() > 0 && img.height() > 0,
        "empty image frame {}",
        path.display()
    );
    Ok(img)
}

fn absolutize(path: &Path) -> Result<PathBuf> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(std::env::current_dir()
            .context("resolve current directory")?
            .join(path))
    }
}

/// Encode an ordered list of rendered PNG/EXR frames and optional audio tracks
/// directly to an MP4 (`preview`/`master`/`social`) or ProRes 422 HQ MOV (`prores`).
pub fn encode_frame_paths(
    frame_paths: &[PathBuf],
    options: &SequenceEncodeOptions,
    out_path: &Path,
) -> Result<()> {
    ensure!(!frame_paths.is_empty(), "cannot encode an empty frame sequence");
    options.rate.validate()?;
    if let Some(crf) = options.crf_override {
        ensure!((1..=51).contains(&crf), "CRF must be in 1..=51, got {crf}");
    }

    let first = load_frame_rgb8(&frame_paths[0])?;
    let size = [first.width(), first.height()];
    let abs_out = absolutize(out_path)?;
    if let Some(parent) = abs_out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create output directory {}", parent.display()))?;
    }

    let frame_count = frame_paths.len();
    let samples = options.rate.sample(frame_count as i64)?;
    let total_samples = usize::try_from(samples).context("movie audio sample count overflow")?;
    let pcm = mix_audio_tracks(&options.audio_tracks, total_samples)?;
    let audio_packets = audio(&pcm)?;

    match options.preset {
        EncodePreset::Preview | EncodePreset::Master | EncodePreset::Social => {
            ensure!(
                size[0].is_multiple_of(2) && size[1].is_multiple_of(2),
                "H.264 yuv420p requires even width and height, got {}x{}",
                size[0],
                size[1]
            );
            let video = Video {
                rate: options.rate,
                size,
                hdr: false,
                crf: options.crf_override.unwrap_or_else(|| options.preset.default_crf()),
            };
            let mut segments = Vec::with_capacity(frame_count.div_ceil(48));
            let mut first_slot = Some(first);
            let mut offset = 0usize;
            while offset < frame_count {
                let len = (frame_count - offset).min(48);
                let chunk = &frame_paths[offset..offset + len];
                let seg = picture(video, len, |i| {
                    let img = if offset == 0 && i == 0 {
                        first_slot.take().unwrap()
                    } else {
                        load_frame_rgb8(&chunk[i])?
                    };
                    ensure!(
                        [img.width(), img.height()] == size,
                        "frame {} has size {}x{}, expected {}x{}",
                        chunk[i].display(),
                        img.width(),
                        img.height(),
                        size[0],
                        size[1]
                    );
                    Ok(img)
                })?;
                segments.push(seg);
                offset += len;
            }
            mux(&abs_out, video, &segments, &audio_packets, samples)
        }
        EncodePreset::ProRes => {
            ensure!(
                size[0].is_multiple_of(2),
                "ProRes 422 HQ requires even width, got {}x{}",
                size[0],
                size[1]
            );
            encode_prores_mov(
                &abs_out,
                options.rate,
                size,
                frame_paths,
                first,
                &audio_packets,
                samples,
            )
        }
    }
}

struct MovWriter(&'static Av, *mut Format);
impl Drop for MovWriter {
    fn drop(&mut self) {
        // SAFETY: owns the allocated format and its (possibly unopened) IO.
        unsafe {
            let io = &mut (*self.1).io;
            if !io.is_null() {
                (self.0.avio_closep)(io);
            }
            (self.0.avformat_free_context)(self.1);
        }
    }
}

/// Encode ProRes 422 HQ (`prores_ks`, profile 3, `apch`, `yuv422p10le`) + 48 kHz AAC into MOV.
fn encode_prores_mov(
    abs_out: &Path,
    rate: Rate,
    size: [u32; 2],
    frame_paths: &[PathBuf],
    first: RgbImage,
    audio_packets: &Packets,
    samples: i64,
) -> Result<()> {
    let av = sys::get()?;
    let c_path = CString::new(abs_out.to_str().context("non-UTF-8 output path")?)?;

    // SAFETY: all allocations are owned by RAII guards (`Owned`, `MovWriter`, `Options`)
    // and verified via `av.check` before dereference.
    unsafe {
        let descriptor = (av.avcodec_find_encoder_by_name)(c"prores_ks".as_ptr())
            .as_ref()
            .context("ProRes encoder 'prores_ks' is not available in bundled libba_media")?;
        let pix_fmt = (av.av_get_pix_fmt)(c"yuv422p10le".as_ptr());
        ensure!(pix_fmt >= 0, "yuv422p10le pixel format unavailable");

        let v_ctx = Owned::new(
            (av.avcodec_alloc_context3)(descriptor),
            av.avcodec_free_context,
        )?;
        let v_params = Owned::new((av.avcodec_parameters_alloc)(), av.avcodec_parameters_free)?;
        {
            let p = &mut *v_params.0;
            p.kind = descriptor.kind;
            p.id = descriptor.id;
            p.format = pix_fmt;
            p.w = size[0].try_into()?;
            p.h = size[1].try_into()?;
            p.rate = [rate.num.try_into()?, rate.den.try_into()?];
            p.sar = [1, 1];
            p.range = 1;
            p.primaries = 1;
            p.transfer = 1;
            p.space = 1;
            p.tag = u32::from_le_bytes(*b"apch");
        }
        av.check((av.avcodec_parameters_to_context)(v_ctx.0, v_params.0))?;

        let mut enc_opts = Options::new(av);
        enc_opts.set(c"time_base", &format!("{}/{}", rate.den, rate.num))?;
        enc_opts.set(c"profile", "3")?; // ProRes 422 HQ
        enc_opts.set(c"vendor", "apl0")?;
        enc_opts.set(c"threads", "4")?;
        av.check((av.avcodec_open2)(v_ctx.0, descriptor, &mut enc_opts.1))?;
        enc_opts.consumed()?;
        av.check((av.avcodec_parameters_from_context)(v_params.0, v_ctx.0))?;
        (*v_params.0).tag = u32::from_le_bytes(*b"apch");

        let frame = Owned::new((av.av_frame_alloc)(), av.av_frame_free)?;
        {
            let f = &mut *frame.0;
            f.format = pix_fmt;
            f.w = size[0] as i32;
            f.h = size[1] as i32;
            f.range = 1;
            f.primaries = 1;
            f.transfer = 1;
            f.space = 1;
        }
        av.check((av.av_frame_get_buffer)(frame.0, 0))?;
        let enc_pkt = Owned::new((av.av_packet_alloc)(), av.av_packet_free)?;
        let mut mux_pkt = Owned::new((av.av_packet_alloc)(), av.av_packet_free)?;

        let mut fmt = null_mut();
        av.check((av.avformat_alloc_output_context2)(
            &mut fmt,
            null_mut(),
            c"mov".as_ptr(),
            c_path.as_ptr(),
        ))?;
        ensure!(!fmt.is_null(), "MOV muxer unavailable");
        let writer = MovWriter(av, fmt);

        // Stream 0: ProRes 422 HQ video.
        let v_stream = (av.avformat_new_stream)(writer.1, null())
            .as_mut()
            .context("new ProRes video stream")?;
        let vs_params = v_stream.params.as_mut().context("video stream params")?;
        av.check((av.avcodec_parameters_from_context)(vs_params, v_ctx.0))?;
        vs_params.tag = u32::from_le_bytes(*b"apch");
        vs_params.range = 1;
        vs_params.primaries = 1;
        vs_params.transfer = 1;
        vs_params.space = 1;
        v_stream.fps = [rate.num as i32, rate.den as i32];
        v_stream.clock = [1, rate.num as i32];

        // Stream 1: 48 kHz stereo AAC audio.
        let a_stream = (av.avformat_new_stream)(writer.1, null())
            .as_mut()
            .context("new MOV audio stream")?;
        let as_params = a_stream.params.as_mut().context("audio stream params")?;
        Kind::Sound.configure(av, as_params)?;
        a_stream.clock = [1, HZ];
        as_params.priming = audio_packets.priming;
        as_params.extra_len = audio_packets.header.len() as i32;
        as_params.extra = (av.av_mallocz)(audio_packets.header.len() + 64).cast();
        ensure!(!as_params.extra.is_null(), "audio extradata allocation");
        ptr::copy_nonoverlapping(
            audio_packets.header.as_ptr(),
            as_params.extra,
            audio_packets.header.len(),
        );

        let mut mux_opts = Options::new(av);
        mux_opts.set(c"movie_timescale", "48000")?;
        mux_opts.set(c"video_track_timescale", &rate.num.to_string())?;
        mux_opts.set(c"movflags", "+faststart")?;
        mux_opts.set(c"use_editlist", "1")?;

        av.check((av.avio_open)(&mut (*writer.1).io, c_path.as_ptr(), 2))?;
        av.check((av.avformat_write_header)(writer.1, &mut mux_opts.1))?;
        mux_opts.consumed()?;

        let mut music = audio_packets.units.iter();
        let mut a_pts = -i64::from(audio_packets.priming);
        let write_audio = |mux_pkt: &mut Owned<Packet>,
                           until_scaled: i64,
                           a_pts: &mut i64,
                           music: &mut std::slice::Iter<'_, Vec<u8>>|
         -> Result<()> {
            while *a_pts < samples && *a_pts * i64::from(rate.num) <= until_scaled {
                let dur = AU.min(samples - *a_pts);
                let bytes = music.next().context("missing audio packet")?;
                av.check((av.av_new_packet)(mux_pkt.0, bytes.len().try_into()?))?;
                let p = &mut *mux_pkt.0;
                ptr::copy_nonoverlapping(bytes.as_ptr(), p.data, bytes.len());
                p.stream = 1;
                p.pts = *a_pts;
                p.dts = *a_pts;
                p.duration = dur;
                p.flags = 1;
                av.check((av.av_interleaved_write_frame)(writer.1, mux_pkt.0))?;
                *a_pts += dur;
            }
            Ok(())
        };

        let mut first_slot = Some(first);
        let mut video_pts = 0i64;
        for (idx, path) in frame_paths.iter().enumerate() {
            let img = if idx == 0 {
                first_slot.take().unwrap()
            } else {
                load_frame_rgb8(path)?
            };
            ensure!(
                [img.width(), img.height()] == size,
                "frame {} has size {}x{}, expected {}x{}",
                path.display(),
                img.width(),
                img.height(),
                size[0],
                size[1]
            );
            let yuv = color::to_yuv422p10(&img)?;
            av.check((av.av_frame_make_writable)(frame.0))?;
            let f = &mut *frame.0;
            f.pts = idx as i64;
            for (c, plane) in yuv.iter().enumerate() {
                let row = (size[0] as usize >> usize::from(c != 0)) * 2;
                let stride = usize::try_from(f.stride[c])?;
                ensure!(
                    stride >= row && plane.len() == row * size[1] as usize && !f.data[c].is_null(),
                    "invalid ProRes plane stride"
                );
                for (y, src) in plane.chunks_exact(row).enumerate() {
                    ptr::copy_nonoverlapping(src.as_ptr(), f.data[c].add(y * stride), row);
                }
            }
            av.check((av.avcodec_send_frame)(v_ctx.0, frame.0))?;
            loop {
                let rc = (av.avcodec_receive_packet)(v_ctx.0, enc_pkt.0);
                if rc == EOF || rc == AGAIN {
                    break;
                }
                av.check(rc)?;
                let ep = &*enc_pkt.0;
                ensure!(ep.size > 0 && !ep.data.is_null(), "empty ProRes packet");
                let bytes = slice::from_raw_parts(ep.data, ep.size as usize);
                write_audio(&mut mux_pkt, video_pts * i64::from(HZ), &mut a_pts, &mut music)?;
                av.check((av.av_new_packet)(mux_pkt.0, bytes.len().try_into()?))?;
                let mp = &mut *mux_pkt.0;
                ptr::copy_nonoverlapping(bytes.as_ptr(), mp.data, bytes.len());
                mp.stream = 0;
                mp.pts = video_pts;
                mp.dts = video_pts;
                mp.duration = i64::from(rate.den);
                mp.flags = 1;
                av.check((av.av_interleaved_write_frame)(writer.1, mux_pkt.0))?;
                video_pts += i64::from(rate.den);
                (av.av_packet_unref)(enc_pkt.0);
            }
        }

        // Flush encoder.
        av.check((av.avcodec_send_frame)(v_ctx.0, null()))?;
        loop {
            let rc = (av.avcodec_receive_packet)(v_ctx.0, enc_pkt.0);
            if rc == EOF || rc == AGAIN {
                break;
            }
            av.check(rc)?;
            let ep = &*enc_pkt.0;
            let bytes = slice::from_raw_parts(ep.data, ep.size as usize);
            write_audio(&mut mux_pkt, video_pts * i64::from(HZ), &mut a_pts, &mut music)?;
            av.check((av.av_new_packet)(mux_pkt.0, bytes.len().try_into()?))?;
            let mp = &mut *mux_pkt.0;
            ptr::copy_nonoverlapping(bytes.as_ptr(), mp.data, bytes.len());
            mp.stream = 0;
            mp.pts = video_pts;
            mp.dts = video_pts;
            mp.duration = i64::from(rate.den);
            mp.flags = 1;
            av.check((av.av_interleaved_write_frame)(writer.1, mux_pkt.0))?;
            video_pts += i64::from(rate.den);
            (av.av_packet_unref)(enc_pkt.0);
        }

        write_audio(&mut mux_pkt, i64::MAX, &mut a_pts, &mut music)?;
        av.check((av.av_write_trailer)(writer.1))?;
        av.check((av.avio_closep)(&mut (*writer.1).io))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn preset_parser_accepts_known_names_and_rejects_garbage() {
        assert_eq!(EncodePreset::from_name("preview").unwrap(), EncodePreset::Preview);
        assert_eq!(EncodePreset::from_name("MASTER").unwrap(), EncodePreset::Master);
        assert_eq!(EncodePreset::from_name("social").unwrap(), EncodePreset::Social);
        assert_eq!(EncodePreset::from_name("prores").unwrap(), EncodePreset::ProRes);
        assert!(EncodePreset::from_name("unknown").is_err());
    }

    #[test]
    fn audio_mixer_places_offsets_and_scales_gain_db() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wav_path = dir.path().join("pulse.wav");
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&wav_path, spec)?;
        for i in 0..480 {
            let v = if i < 10 { 16_384i16 } else { 0 };
            writer.write_sample(v)?;
            writer.write_sample(v)?;
        }
        writer.finalize()?;

        let mix = mix_audio_tracks(
            &[
                AudioTrack {
                    path: wav_path.clone(),
                    start_seconds: 0.01, // 480 samples
                    gain_db: 0.0,
                },
                AudioTrack {
                    path: wav_path,
                    start_seconds: 0.02, // 960 samples
                    gain_db: -6.0206,    // ~0.5x
                },
            ],
            2000,
        )?;
        assert_eq!(mix.len(), 4000);
        assert_eq!(mix[0], 0.0);
        assert!((mix[480 * 2] - 0.5).abs() < 0.01);
        assert!((mix[960 * 2] - 0.25).abs() < 0.01);
        Ok(())
    }

    #[test]
    fn encode_sequence_h264_and_prores_when_media_bundle_present() -> Result<()> {
        if sys::get().is_err() {
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let mut paths = Vec::new();
        for i in 0..6u8 {
            let p = dir.path().join(format!("frame_{:04}.png", i + 1));
            let img = RgbImage::from_pixel(128, 72, Rgb([24 + i * 25, 110, 200 - i * 20]));
            img.save(&p)?;
            paths.push(p);
        }

        let mp4 = dir.path().join("preview.mp4");
        encode_frame_paths(
            &paths,
            &SequenceEncodeOptions {
                rate: Rate::new(24, 1)?,
                preset: EncodePreset::Preview,
                crf_override: None,
                audio_tracks: vec![],
            },
            &mp4,
        )?;
        let timing = crate::mp4::inspect(&mp4)?;
        assert_eq!(timing.frames, 6);
        assert_eq!(timing.codec, "avc1");
        assert_eq!(timing.size, [128, 72]);

        let mov = dir.path().join("master.mov");
        encode_frame_paths(
            &paths,
            &SequenceEncodeOptions {
                rate: Rate::new(24, 1)?,
                preset: EncodePreset::ProRes,
                crf_override: None,
                audio_tracks: vec![],
            },
            &mov,
        )?;
        let meta = std::fs::metadata(&mov)?;
        assert!(meta.len() > 1024, "expected non-empty ProRes MOV");
        Ok(())
    }
}