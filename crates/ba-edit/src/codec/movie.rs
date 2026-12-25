//! Standalone MP4s are packet remuxes. No frame duration is derived from a
//! rounded segment duration. Video advances by q on a p-Hz clock; movie and
//! AAC edit list count samples on one 48 kHz clock.
use super::*;
use std::path::Path;

struct Writer(&'static Av, *mut Format);
impl Drop for Writer {
    fn drop(&mut self) {
        // SAFETY: owns the allocated format and its (possibly unopened) IO.
        unsafe {
            let io = &mut (*self.1).io;
            if !io.is_null() {
                (self.0.avio_closep)(io);
            }
            (self.0.avformat_free_context)(self.1)
        }
    }
}

impl Writer {
    fn add(&mut self, kind: Kind, data: &Packets) -> Result<()> {
        let av = self.0;
        ensure!(
            !data.header.is_empty() && data.header.len() <= 1 << 20,
            "invalid codec header"
        );
        // SAFETY: avformat_new_stream attaches a fresh, owned stream to the
        // format. extradata requires AV_INPUT_BUFFER_PADDING_SIZE zero bytes
        // and is freed with the parameters by avformat_free_context.
        unsafe {
            let s = (av.avformat_new_stream)(self.1, null())
                .as_mut()
                .context("new stream")?;
            let p = s.params.as_mut().context("new stream parameters")?;
            kind.configure(av, p)?;
            s.clock = match kind {
                Kind::Picture(_) => {
                    s.fps = p.rate;
                    [1, p.rate[0]]
                }
                Kind::Sound => [1, HZ],
            };
            p.priming = data.priming;
            p.extra_len = data.header.len() as i32;
            p.extra = (av.av_mallocz)(data.header.len() + 64).cast();
            ensure!(!p.extra.is_null(), "codec header allocation");
            ptr::copy_nonoverlapping(data.header.as_ptr(), p.extra, data.header.len());
        }
        Ok(())
    }

    fn write(
        &self,
        packet: &mut Owned<Packet>,
        stream: i32,
        bytes: &[u8],
        pts: i64,
        duration: i64,
        key: bool,
    ) -> Result<()> {
        let av = self.0;
        ensure!(!bytes.is_empty() && duration > 0, "empty or untimed packet");
        // SAFETY: av_new_packet allocates the payload, then the muxer takes
        // ownership (including on error), blanking the reusable packet.
        unsafe {
            av.check((av.av_new_packet)(packet.0, bytes.len().try_into()?))?;
            let p = &mut *packet.0;
            ptr::copy_nonoverlapping(bytes.as_ptr(), p.data, bytes.len());
            p.stream = stream;
            p.pts = pts;
            p.dts = pts;
            p.duration = duration;
            p.flags = i32::from(key);
            av.check((av.av_interleaved_write_frame)(self.1, packet.0))
        }
    }
}

fn filename(path: &Path) -> Result<CString> {
    ensure!(path.is_absolute(), "movie path must be absolute");
    Ok(CString::new(
        path.to_str().context("non-UTF-8 media path")?,
    )?)
}

pub fn mux(
    path: &Path,
    v: Video,
    segments: &[Packets],
    audio: &Packets,
    samples: i64,
) -> Result<()> {
    let av = sys::get()?;
    let path = filename(path)?;
    let first = segments.first().context("empty picture playlist")?;
    let mut frames = 0i64;
    for seg in segments {
        ensure!(
            seg.header == first.header
                && (1..=48).contains(&seg.units.len())
                && idr(&seg.units[0], v.hdr),
            "incompatible video headers or open GOP"
        );
        frames += seg.units.len() as i64;
    }
    ensure!(
        v.rate.sample(frames)? == samples
            && samples > 0
            && audio.priming > 0
            && audio.units.len() as i64 == (samples + i64::from(audio.priming) + AU - 1) / AU,
        "incompatible audio print"
    );
    let mut fmt = null_mut();
    // SAFETY: literal format, absolute filesystem path and out-pointer live for the call.
    av.check(unsafe {
        (av.avformat_alloc_output_context2)(&mut fmt, null_mut(), c"mp4".as_ptr(), path.as_ptr())
    })?;
    ensure!(!fmt.is_null(), "MP4 muxer unavailable");
    let mut writer = Writer(av, fmt);
    writer.add(Kind::Picture(v), first)?;
    writer.add(Kind::Sound, audio)?;
    let mut opts = Options::new(av);
    opts.set(c"movie_timescale", "48000")?;
    opts.set(c"video_track_timescale", &v.rate.num.to_string())?;
    opts.set(c"movflags", "+faststart")?;
    opts.set(c"use_editlist", "1")?;
    // SAFETY: writer owns fmt; the two freshly added streams live until drop.
    unsafe {
        av.check((av.avio_open)(&mut (*fmt).io, path.as_ptr(), 2))?;
        av.check((av.avformat_write_header)(fmt, &mut opts.1))?;
        opts.consumed()?;
        for (i, ts) in [v.rate.num as i32, HZ].into_iter().enumerate() {
            ensure!(
                (**(*fmt).streams.add(i)).clock == [1, ts],
                "MP4 changed track clock"
            );
        }
    }
    // SAFETY: owned packet allocation is paired with av_packet_free.
    let mut pkt = unsafe { Owned::new((av.av_packet_alloc)(), av.av_packet_free)? };
    let mut music = audio.units.iter();
    let mut a = -i64::from(audio.priming);
    let mut video = 0;
    let mut write_audio = |pkt: &mut Owned<Packet>, until: i64| -> Result<()> {
        while a < samples && a * i64::from(v.rate.num) <= until {
            let duration = AU.min(samples - a);
            writer.write(
                pkt,
                1,
                music.next().context("missing audio unit")?,
                a,
                duration,
                true,
            )?;
            a += duration;
        }
        Ok(())
    };
    for seg in segments {
        for (i, unit) in seg.units.iter().enumerate() {
            write_audio(&mut pkt, video * i64::from(HZ))?;
            writer.write(&mut pkt, 0, unit, video, i64::from(v.rate.den), i == 0)?;
            video += i64::from(v.rate.den);
        }
    }
    write_audio(&mut pkt, i64::MAX)?;
    // SAFETY: header written, all packets submitted. Check trailer *and* IO flush.
    unsafe {
        av.check((av.av_write_trailer)(fmt))?;
        av.check((av.avio_closep)(&mut (*fmt).io))
    }
}

struct Decoder {
    av: &'static Av,
    ctx: Owned<std::ffi::c_void>,
    frame: Owned<Frame>,
}
impl Decoder {
    fn new(av: &'static Av, stream: &Stream, kind: Kind) -> Result<Self> {
        // SAFETY: the caller keeps the format alive throughout stream setup.
        // Parameters are copied by the SDK into the owned decoder context.
        unsafe {
            let p = stream
                .params
                .as_ref()
                .context("missing decoder parameters")?;
            let codec = kind.encoder(av)?;
            ensure!(p.kind == codec.kind && p.id == codec.id, "unexpected codec");
            match kind {
                Kind::Picture(v) => {
                    let signal = [p.primaries, p.transfer, p.space];
                    ensure!(
                        [p.w as u32, p.h as u32] == v.size
                            && p.format == kind.format(av)
                            // Masters built before the sRGB tag say BT.709.
                            && (signal == tags(v.hdr) || !v.hdr && signal == [1, 1, 1])
                            && p.range == 1
                            && stream.clock == [1, v.rate.num as i32],
                        "wrong video signal, dimensions or clock"
                    );
                }
                Kind::Sound => ensure!(
                    p.sample_rate == HZ && p.layout.channels == 2 && stream.clock == [1, HZ],
                    "wrong audio format"
                ),
            }
            Self::open(av, p)
        }
    }

    fn open(av: &'static Av, p: &Params) -> Result<Self> {
        // SAFETY: p is borrowed from the live input. The decoder owns a copy
        // of its parameters and all its buffers, including delayed frames.
        unsafe {
            let codec = (av.avcodec_find_decoder)(p.id);
            ensure!(!codec.is_null(), "missing decoder");
            let ctx = Owned::new((av.avcodec_alloc_context3)(codec), av.avcodec_free_context)?;
            av.check((av.avcodec_parameters_to_context)(ctx.0, p))?;
            let threads = if p.kind == 0 {
                crate::parallel::workers(u64::try_from(p.w)? * u64::try_from(p.h)?).min(10)
            } else {
                1
            };
            let threads = CString::new(threads.to_string())?;
            av.check((av.av_opt_set)(
                ctx.0,
                c"threads".as_ptr(),
                threads.as_ptr(),
                0,
            ))?;
            av.check((av.av_opt_set)(
                ctx.0,
                c"err_detect".as_ptr(),
                c"explode".as_ptr(),
                0,
            ))?;
            av.check((av.avcodec_open2)(ctx.0, codec, null_mut()))?;
            Ok(Self {
                av,
                ctx,
                frame: Owned::new((av.av_frame_alloc)(), av.av_frame_free)?,
            })
        }
    }

    fn push(
        &mut self,
        pkt: *const Packet,
        mut read: impl FnMut(&Frame) -> Result<()>,
    ) -> Result<()> {
        let av = self.av;
        // SAFETY: the demux packet remains live until send returns. A null
        // packet flushes the decoder. Each borrowed frame expires before unref.
        unsafe {
            av.check((av.avcodec_send_packet)(self.ctx.0, pkt))?;
            loop {
                let rc = (av.avcodec_receive_frame)(self.ctx.0, self.frame.0);
                if rc == EOF || (!pkt.is_null() && rc == AGAIN) {
                    break;
                }
                av.check(rc)?;
                let f = &*self.frame.0;
                ensure!(
                    f.flags & 1 == 0 && f.decode_errors == 0,
                    "corrupt decoded frame at {}",
                    f.pts
                );
                read(f)?;
                (av.av_frame_unref)(self.frame.0);
            }
        }
        Ok(())
    }
}

// Validate every plane, including chroma on frames that need only a
// black-frame decision. Keep borrowed rows inside the decoder callback.
fn rows(frame: &Frame, ten_bit: bool, i: usize) -> Result<impl Iterator<Item = &[u8]>> {
    let subsample = usize::from(i > 0);
    let width = (usize::try_from(frame.w)? >> subsample) << usize::from(ten_bit);
    let height = usize::try_from(frame.h)? >> subsample;
    let stride = usize::try_from(frame.stride[i])?;
    ensure!(
        stride >= width && !frame.data[i].is_null(),
        "unexpected decoder plane"
    );
    Ok((0..height).map(move |row| {
        // SAFETY: decoded shape and format checked by the caller; the
        // frame stays referenced through this borrow. Ignore row padding.
        unsafe { slice::from_raw_parts(frame.data[i].add(stride * row), width) }
    }))
}

pub(crate) fn decode_black(
    path: &Path,
    v: Video,
    frames: u32,
    samples: usize,
    mut read: impl FnMut(u32, bool),
) -> Result<Vec<f32>> {
    decode_frames(path, v, frames, samples, |index, frame| {
        let _u = rows(frame, v.hdr, 1)?;
        let _v = rows(frame, v.hdr, 2)?;
        let black = rows(frame, v.hdr, 0)?.all(|row| {
            if v.hdr {
                row.as_chunks::<2>()
                    .0
                    .iter()
                    .all(|x| u16::from_le_bytes(*x) <= 68)
            } else {
                row.iter().all(|&y| y <= 17)
            }
        });
        read(index, black);
        Ok(())
    })
}

/// Full presentation check, including delayed decoder output. `read` gets
/// packed YUV planes only for the lifetime of one video frame. Audio decoder
/// padding is allowed only beyond the independently verified AAC edit.
pub fn decode(
    path: &Path,
    v: Video,
    frames: u32,
    samples: usize,
    read: impl FnMut(u32, [&[u8]; 3]) -> Result<()>,
) -> Result<Vec<f32>> {
    decode_selected(path, v, frames, samples, |_| true, read)
}

pub(crate) fn decode_selected(
    path: &Path,
    v: Video,
    frames: u32,
    samples: usize,
    want: impl Fn(u32) -> bool,
    mut read: impl FnMut(u32, [&[u8]; 3]) -> Result<()>,
) -> Result<Vec<f32>> {
    let mut planes: [Vec<u8>; 3] = Default::default();
    decode_frames(path, v, frames, samples, |index, frame| {
        let selected = want(index);
        pack(frame, v.hdr, &mut planes, selected)?;
        if selected {
            read(index, planes.each_ref().map(Vec::as_slice))?;
        }
        Ok(())
    })
}

fn pack(frame: &Frame, ten_bit: bool, planes: &mut [Vec<u8>; 3], selected: bool) -> Result<()> {
    for (i, plane) in planes.iter_mut().enumerate() {
        let rows = rows(frame, ten_bit, i)?;
        if selected {
            plane.clear();
            for row in rows {
                plane.extend_from_slice(row);
            }
        }
    }
    Ok(())
}

fn open_input(av: &'static Av, path: &Path) -> Result<Owned<Format>> {
    let path = filename(path)?;
    let mut opts = Options::new(av);
    opts.set(c"protocol_whitelist", "file")?;
    opts.set(c"format_whitelist", "mov,mp4,m4a,3gp,3g2,mj2")?;
    let mut fmt = null_mut();
    // SAFETY: local absolute file, no protocols/playlist expansion. Input
    // context and packet outlive all dependent stream and frame borrows.
    unsafe {
        av.check((av.avformat_open_input)(
            &mut fmt,
            path.as_ptr(),
            null_mut(),
            &mut opts.1,
        ))?;
        let input = Owned::new(fmt, av.avformat_close_input)?;
        av.check((av.avformat_find_stream_info)(fmt, null_mut()))?;
        ensure!(!(*fmt).streams.is_null(), "missing stream table");
        Ok(input)
    }
}

fn decode_frames(
    path: &Path,
    v: Video,
    frames: u32,
    samples: usize,
    mut read: impl FnMut(u32, &Frame) -> Result<()>,
) -> Result<Vec<f32>> {
    let av = sys::get()?;
    let input = open_input(av, path)?;
    let fmt = input.0;
    // SAFETY: the format owns both streams until after the decoders drop.
    let (pkt, mut decoders) = unsafe {
        ensure!((*fmt).count == 2, "expected one video, one audio stream");
        let streams = (*fmt).streams;
        let video = Decoder::new(av, &**streams, Kind::Picture(v))?;
        let sound = Decoder::new(av, &**streams.add(1), Kind::Sound)?;
        (
            Owned::new((av.av_packet_alloc)(), av.av_packet_free)?,
            [video, sound],
        )
    };
    let mut index = 0;
    let mut audio = Vec::with_capacity(samples.min(48_000 * 180) * 2);
    let mut feed = |i: usize, packet: *const Packet| {
        decoders[i].push(packet, |frame| {
            if i == 0 {
                ensure!(
                    index < frames
                        && frame.pts == i64::from(index) * i64::from(v.rate.den)
                        && [frame.w as u32, frame.h as u32] == v.size
                        && frame.format == Kind::Picture(v).format(av),
                    "invalid video frame {index} or PTS {}",
                    frame.pts
                );
                read(index, frame)?;
                index += 1;
            } else {
                ensure!(
                    frame.format == FLTP
                        && frame.sample_rate == HZ
                        && frame.layout.channels == 2
                        && (1..=AU as i32).contains(&frame.samples)
                        && frame.stride[0] >= frame.samples * 4
                        && frame.pts == audio.len() as i64 / 2
                        && audio.len() / 2 < samples,
                    "invalid AAC frame or PTS {}",
                    frame.pts
                );
                let len = frame.samples as usize;
                ensure!(
                    !frame.data[0].is_null() && !frame.data[1].is_null(),
                    "missing AAC plane"
                );
                // SAFETY: verified stereo FLTP from AAC within this decoder callback.
                let [l, r] = [0, 1]
                    .map(|c| unsafe { slice::from_raw_parts(frame.data[c].cast::<f32>(), len) });
                audio.extend(l.iter().zip(r).flat_map(|(&l, &r)| [l, r]));
            }
            Ok(())
        })
    };
    loop {
        // SAFETY: the demuxer fills our reusable packet. Feed both decoders in
        // order, releasing the demuxer's reference after every successful read.
        unsafe {
            let rc = (av.av_read_frame)(fmt, pkt.0);
            if rc == EOF {
                break;
            }
            av.check(rc)?;
            let p = &*pkt.0;
            ensure!(
                (0..2).contains(&p.stream) && p.flags & 2 == 0 && p.dts == p.pts && p.size > 0,
                "corrupt or reordered packet"
            );
            feed(p.stream as usize, pkt.0)?;
            (av.av_packet_unref)(pkt.0);
        }
    }
    feed(0, null())?;
    feed(1, null())?;
    ensure!(
        index == frames && (samples..samples + AU as usize).contains(&(audio.len() / 2)),
        "truncated or extra media: {index}/{frames} frames, {}/{samples} samples",
        audio.len() / 2
    );
    audio.truncate(samples * 2);
    Ok(audio)
}

/// Count presented pictures, not track samples or a duration × nominal rate.
/// Probe drains the same decoder as import, without packing or converting pixels.
pub(crate) fn probe_movie(path: &Path) -> Result<u32> {
    movie_frames(path, None)
}

/// Stream a single video track at its decoded resolution. Audio, timecode
/// and cover art are not pictures. Unlike master QA this permits reordered
/// packets, arbitrary track clocks and movies without an audio track.
pub(crate) fn import_movie(
    path: &Path,
    mut read: impl FnMut(RgbImage) -> Result<()>,
) -> Result<()> {
    movie_frames(path, Some(&mut read))?;
    Ok(())
}

fn movie_frames(
    path: &Path,
    mut read: Option<&mut dyn FnMut(RgbImage) -> Result<()>>,
) -> Result<u32> {
    ensure!(
        path.is_absolute() && path.is_file(),
        "expected an absolute movie file path"
    );
    let av = sys::get()?;
    let input = open_input(av, path)?;
    let fmt = input.0;
    // SAFETY: open_input checked the stream table. The SDK owns its count
    // entries and parameters; no stream borrow survives the first read.
    let (track, declared, size, mut decoder) = unsafe {
        let mut video = None;
        for i in 0..(*fmt).count {
            let s = (*(*fmt).streams.add(i as usize))
                .as_ref()
                .context("missing movie stream")?;
            let p = s.params.as_ref().context("missing movie parameters")?;
            const ATTACHED_PIC: i32 = 0x400;
            if p.kind != 0 || s.disposition & ATTACHED_PIC != 0 {
                continue;
            }
            ensure!(video.is_none(), "ambiguous movie: multiple video tracks");
            ensure!(
                s.index == i as i32 && s.clock.iter().all(|&n| n > 0),
                "invalid video track"
            );
            video = Some((s.index, s.frames, p));
        }
        let (track, declared, p) = video.context("movie has no video track")?;
        // AV_CODEC_ID_H264 / AV_CODEC_ID_HEVC in the versioned SDK.
        ensure!(matches!(p.id, 27 | 173), "expected H.264 or HEVC video");
        ensure!(
            [p.w, p.h]
                .iter()
                .all(|n| (2..=16384).contains(n) && n % 2 == 0)
                && p.w * p.h <= 64 * 1024 * 1024,
            "unsupported video raster {}x{}",
            p.w,
            p.h
        );
        (track, declared, [p.w, p.h], Decoder::open(av, p)?)
    };
    // SAFETY: static format names, owned packet paired with its destructor.
    let (yuv, jpeg, pq, pkt) = unsafe {
        (
            (av.av_get_pix_fmt)(c"yuv420p".as_ptr()),
            (av.av_get_pix_fmt)(c"yuvj420p".as_ptr()),
            (av.av_get_pix_fmt)(c"yuv420p10le".as_ptr()),
            Owned::new((av.av_packet_alloc)(), av.av_packet_free)?,
        )
    };
    let mut planes = Default::default();
    let mut count = 0u32;
    let mut last_pts = None;
    let mut present = |f: &Frame| -> Result<()> {
        ensure!([f.w, f.h] == size, "video raster changed at frame {count}");
        ensure!(
            f.pts != i64::MIN && last_pts.is_none_or(|pts| f.pts >= pts),
            "invalid presentation timestamp at frame {count}"
        );
        last_pts = Some(f.pts);
        let hdr = f.format == pq;
        ensure!(
            f.format >= 0
                && if hdr {
                    f.range == 1 && [f.primaries, f.transfer, f.space] == [9, 16, 9]
                } else {
                    (f.format == yuv || f.format == jpeg)
                        && matches!(f.range, 0..=2)
                        && matches!(f.space, 1 | 2 | 5 | 6)
                        && matches!(f.transfer, 1 | 2 | 4..=7 | 13)
                },
            "expected SDR 4:2:0 or 10-bit BT.2020 PQ video at frame {count}"
        );
        pack(f, hdr, &mut planes, read.is_some())?;
        count = count.checked_add(1).context("too many video frames")?;
        if let Some(callback) = &mut read {
            let size = size.map(|n| n as u32);
            let data = planes.each_ref().map(Vec::as_slice);
            let full = f.range == 2 || f.format == jpeg;
            let rgb = if hdr {
                color::to_rgb(size, data, hdr)?
            } else {
                sdr_rgb(size, data, full, f.space == 1)
            };
            callback(rgb)?;
        }
        Ok(())
    };
    let mut packets = 0i64;
    loop {
        // SAFETY: the packet stays alive through send, then releases its
        // buffers even for skipped streams. Early exits drop it via Owned.
        unsafe {
            let rc = (av.av_read_frame)(fmt, pkt.0);
            if rc == EOF {
                break;
            }
            av.check(rc)?;
            let p = &*pkt.0;
            ensure!(
                (p.stream as u32) < (*fmt).count,
                "invalid movie stream index"
            );
            if p.stream == track {
                ensure!(
                    p.flags & 2 == 0 && p.size > 0 && !p.data.is_null(),
                    "corrupt video packet"
                );
                decoder.push(pkt.0, &mut present)?;
                packets += 1;
            }
            (av.av_packet_unref)(pkt.0);
        }
    }
    decoder.push(null(), present)?;
    ensure!(count > 0, "movie has no decoded video frames");
    ensure!(
        packets >= declared,
        "truncated movie: {packets}/{declared} video packets"
    );
    Ok(count)
}

// Take the codes as players show them. Ordinary camera/graphics sources can
// use JPEG range or a 601 matrix. Treat untagged YUV as the conventional 601
// conversion to display RGB.
fn sdr_rgb([w, h]: [u32; 2], [y, u, v]: [&[u8]; 3], full: bool, bt709: bool) -> RgbImage {
    let (kr, kb) = if bt709 {
        (0.2126_f32, 0.0722)
    } else {
        (0.299, 0.114)
    };
    let (black, luma, chroma) = if full {
        (0., 1., 1.)
    } else {
        (16., 255. / 219., 255. / 224.)
    };
    RgbImage::from_fn(w, h, |x, row| {
        let c = ((row / 2) * (w / 2) + x / 2) as usize;
        let y = (f32::from(y[(row * w + x) as usize]) - black) * luma;
        let r = y + 2. * (1. - kr) * (f32::from(v[c]) - 128.) * chroma;
        let b = y + 2. * (1. - kb) * (f32::from(u[c]) - 128.) * chroma;
        let g = (y - kr * r - kb * b) / (1. - kr - kb);
        image::Rgb([r, g, b].map(|x| x.round() as u8))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn video(hdr: bool) -> Video {
        Video {
            rate: Rate::default(),
            size: [96, 64],
            hdr,
            crf: 15,
        }
    }

    #[test]
    fn reject_non_files() {
        assert!(probe_movie(Path::new("relative.mp4")).is_err());
        assert!(import_movie(&std::env::temp_dir(), |_| unreachable!()).is_err());
    }

    #[test]
    fn camera_ranges() {
        for (full, y, u, v) in [(true, 76, 85, 255), (false, 81, 90, 240)] {
            let image = sdr_rgb([2, 2], [&[y; 4], &[u], &[v]], full, false);
            assert!(
                image
                    .pixels()
                    .all(|p| p[0] >= 253 && p[1] <= 1 && p[2] <= 1)
            );
        }
    }

    #[test]
    #[ignore = "requires the bundled edit codec SDK"]
    fn import_masters_and_reject_damage() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("master.mp4");
        for hdr in [false, true] {
            let v = video(hdr);
            let samples = v.rate.sample(5)?;
            let sound = audio(&vec![0.; 2 * samples as usize])?;
            let segment = picture(v, 5, |i| {
                Ok(RgbImage::from_pixel(
                    96,
                    64,
                    image::Rgb([40 + 40 * i as u8, 90, 160]),
                ))
            })?;
            mux(&path, v, &[segment], &sound, samples)?;
            assert_eq!(probe_movie(&path)?, 5);
            let mut i = 0;
            import_movie(&path, |frame| {
                assert_eq!(frame.dimensions(), (96, 64));
                assert!(frame[(32, 32)][0].abs_diff(40 + 40 * i) < 10);
                i += 1;
                Ok(())
            })?;
            assert_eq!(i, 5);
            decode(&path, v, 5, samples as usize, |_, _| Ok(()))?;
            let file = std::fs::OpenOptions::new().write(true).open(&path)?;
            file.set_len(file.metadata()?.len() - 128)?;
            assert!(probe_movie(&path).is_err());
            assert!(import_movie(&path, |_| Ok(())).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the bundled edit codec SDK"]
    fn silent_mov_in_display_order() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("silent.mov");
        silent_mov(&path, [2; 3])?;
        assert_eq!(probe_movie(&path)?, 7);
        let project = crate::Project::open(dir.path())?;
        project.init(crate::Timeline {
            canvas: [96, 64],
            ..Default::default()
        })?;
        project.apply(0,"trim",serde_json::from_value(serde_json::json!([
            {"op":"take.add","shot":"s","take":"base","media":{"available":[0,7],"source":{"kind":"solid","rgb":[0,0,0]}}},
            {"op":"clip.set","clip":{"id":"c","shot":"s","at":[0,3],"source_in":3}},
            {"op":"media.set","shot":"s","path":"silent.mov"}
        ]))?)?;
        let cut = project.snapshot()?;
        assert_eq!(cut.selected("s")?.available, [0, 7]);
        assert_eq!(cut.clips[0].source_in, 3);
        let mut values = Vec::new();
        import_movie(&path, |image| {
            values.push(image[(0, 0)][0]);
            Ok(())
        })?;
        assert_eq!(values.len(), 7);
        assert!(values.windows(2).all(|ab| ab[0] < ab[1]), "{values:?}");
        let mut calls = 0;
        let err = import_movie(&path, |_| {
            calls += 1;
            anyhow::bail!("stop here")
        })
        .unwrap_err();
        assert_eq!(calls, 1);
        assert_eq!(err.to_string(), "stop here");
        assert!(decode(&path, video(false), 7, 14000, |_, _| Ok(())).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the bundled edit codec SDK"]
    fn bt709_video_keeps_its_codes_in_and_out() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let [source, master] = ["camera.mov", "master.mp4"].map(|name| dir.path().join(name));
        silent_mov(&source, [1, 1, 1])?;
        let read = |path: &Path| -> Result<Vec<RgbImage>> {
            let mut frames = Vec::new();
            import_movie(path, |frame| {
                frames.push(frame);
                Ok(())
            })?;
            Ok(frames)
        };
        let frames = read(&source)?;
        let codes: Vec<_> = frames.iter().map(|f| f[(48, 32)][0]).collect();
        for (i, &code) in codes.iter().enumerate() {
            let shown = (30. * i as f32 * 255. / 219.).round() as u8;
            assert!(code.abs_diff(shown) <= 2, "{codes:?}");
        }
        let v = video(false);
        let samples = v.rate.sample(7)?;
        let sound = audio(&vec![0.; 2 * samples as usize])?;
        let segment = picture(v, 7, |i| Ok(frames[i].clone()))?;
        mux(&master, v, &[segment], &sound, samples)?;
        for (frame, code) in read(&master)?.iter().zip(codes) {
            let shown = frame[(48, 32)].0;
            assert!(shown.iter().all(|c| c.abs_diff(code) <= 2), "{shown:?} {code}");
        }
        Ok(())
    }

    // The production encoder and muxer deliberately forbid B-frames. Use
    // x264 directly for a reordered, video-only QuickTime file.
    fn silent_mov(path: &Path, signal: [i32; 3]) -> Result<()> {
        let av = sys::get()?;
        let path = filename(path)?;
        let kind = Kind::Picture(video(false));
        let codec = kind.encoder(av)?;
        let mut fmt = null_mut();
        // SAFETY: as in Encoder/Writer, each SDK allocation is paired with
        // its destructor and writable frame planes have the configured shape.
        unsafe {
            av.check((av.avformat_alloc_output_context2)(
                &mut fmt,
                null_mut(),
                c"mov".as_ptr(),
                path.as_ptr(),
            ))?;
            let _writer = Writer(av, fmt);
            let stream = (av.avformat_new_stream)(fmt, null())
                .as_mut()
                .context("video stream")?;
            stream.clock = [1, 24];
            let p = stream.params.as_mut().context("video parameters")?;
            kind.configure(av, p)?;
            [p.primaries, p.transfer, p.space] = signal;
            let ctx = Owned::new((av.avcodec_alloc_context3)(codec), av.avcodec_free_context)?;
            av.check((av.avcodec_parameters_to_context)(ctx.0, p))?;
            let mut opts = Options::new(av);
            opts.set(c"flags", "+global_header")?;
            opts.set(c"time_base", "1/24")?;
            opts.set(c"x264-params", "bframes=2:b-adapt=0:scenecut=0")?;
            av.check((av.avcodec_open2)(ctx.0, codec, &mut opts.1))?;
            opts.consumed()?;
            av.check((av.avcodec_parameters_from_context)(p, ctx.0))?;
            av.check((av.avio_open)(&mut (*fmt).io, path.as_ptr(), 2))?;
            opts.set(c"video_track_timescale", "24")?;
            av.check((av.avformat_write_header)(fmt, &mut opts.1))?;
            let frame = Owned::new((av.av_frame_alloc)(), av.av_frame_free)?;
            let pkt = Owned::new((av.av_packet_alloc)(), av.av_packet_free)?;
            (*frame.0).format = kind.format(av);
            (*frame.0).w = 96;
            (*frame.0).h = 64;
            av.check((av.av_frame_get_buffer)(frame.0, 0))?;
            let mut reordered = false;
            for i in 0..=7 {
                if i < 7 {
                    av.check((av.av_frame_make_writable)(frame.0))?;
                    let f = &mut *frame.0;
                    f.pts = i;
                    for (c, value) in [16 + 30 * i as u8, 128, 128].into_iter().enumerate() {
                        let height = if c == 0 { 64 } else { 32 };
                        ptr::write_bytes(f.data[c], value, height * usize::try_from(f.stride[c])?);
                    }
                    av.check((av.avcodec_send_frame)(ctx.0, frame.0))?;
                } else {
                    av.check((av.avcodec_send_frame)(ctx.0, null()))?;
                }
                loop {
                    let rc = (av.avcodec_receive_packet)(ctx.0, pkt.0);
                    if rc == EOF || rc == AGAIN {
                        break;
                    }
                    av.check(rc)?;
                    let p = &mut *pkt.0;
                    reordered |= p.pts != p.dts;
                    p.duration = 1;
                    av.check((av.av_interleaved_write_frame)(fmt, pkt.0))?;
                }
            }
            assert!(reordered);
            av.check((av.av_write_trailer)(fmt))?;
            av.check((av.avio_closep)(&mut (*fmt).io))
        }
    }
}
