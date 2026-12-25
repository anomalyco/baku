//! Native, CPU-only codecs. One reset/flush per closed picture GOP and one
//! uninterrupted AAC encoder per mix. All cache payloads are owned Rust bytes.
mod movie;
pub mod sequence;
pub mod sys;
use self::sys::*;
use crate::{color, time::Rate};
use anyhow::{Context, Result, ensure};
use image::RgbImage;
pub use movie::{decode, mux};
pub use sequence::{AudioTrack, EncodePreset, SequenceEncodeOptions, encode_frame_paths};
pub(crate) use movie::{decode_black, decode_selected, import_movie, probe_movie};
use serde::{Deserialize, Serialize};
use std::{
    ffi::{CStr, CString},
    ptr::{self, null, null_mut},
    slice,
};

const EOF: i32 = -541478725;
const AGAIN: i32 = -libc::EAGAIN;
const FLTP: i32 = 8;
const AU: i64 = 1024;
const HZ: i32 = 48_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Video {
    pub rate: Rate,
    pub size: [u32; 2],
    pub hdr: bool,
    pub crf: u8,
}

/// Bytes returned by the encoder before any timeline timestamps or container
/// transformations. Every video print is all P pictures after the first IDR.
#[derive(Debug)]
pub struct Packets {
    pub header: Vec<u8>,
    pub priming: i32,
    pub units: Vec<Vec<u8>>,
}

pub fn identity() -> Result<&'static str> {
    Ok(&sys::get()?.identity)
}

/// Primaries, transfer and matrix (ITU-T H.273). SDR pictures carry sRGB codes.
const fn tags(hdr: bool) -> [i32; 3] {
    if hdr { [9, 16, 9] } else { [1, 13, 1] }
}

#[derive(Clone, Copy)]
enum Kind {
    Picture(Video),
    Sound,
}

impl Kind {
    fn encoder(self, av: &Av) -> Result<&'static Codec> {
        let name = match self {
            Self::Picture(v) if v.hdr => c"libx265",
            Self::Picture(_) => c"libx264",
            Self::Sound => c"aac",
        };
        // SAFETY: the statically registered codec descriptor lives in the
        // process-wide SDK instance and the input is NUL terminated.
        unsafe { (av.avcodec_find_encoder_by_name)(name.as_ptr()).as_ref() }
            .with_context(|| format!("edit codec {name:?} is not available"))
    }

    fn format(self, av: &Av) -> i32 {
        match self {
            Self::Picture(v) => {
                let fmt = if v.hdr { c"yuv420p10le" } else { c"yuv420p" };
                // SAFETY: static C string.
                unsafe { (av.av_get_pix_fmt)(fmt.as_ptr()) }
            }
            Self::Sound => FLTP,
        }
    }

    fn configure(self, av: &Av, p: &mut Params) -> Result<()> {
        let codec = self.encoder(av)?;
        p.kind = codec.kind;
        p.id = codec.id;
        p.format = self.format(av);
        ensure!(p.format >= 0, "unsupported pixel format");
        match self {
            Self::Picture(v) => {
                v.rate.validate()?;
                [p.w, p.h] = [v.size[0].try_into()?, v.size[1].try_into()?];
                ensure!(
                    [p.w, p.h]
                        .iter()
                        .all(|n| (2..=16384).contains(n) && n % 2 == 0),
                    "expected even video dimensions (2..=16384)"
                );
                p.rate = [v.rate.num.try_into()?, v.rate.den.try_into()?];
                p.sar = [1, 1];
                p.range = 1;
                [p.primaries, p.transfer, p.space] = tags(v.hdr);
                if v.hdr {
                    p.tag = u32::from_le_bytes(*b"hvc1");
                }
            }
            Self::Sound => {
                p.bitrate = 192_000;
                p.sample_rate = HZ;
                p.frame_size = AU as i32;
                // SAFETY: a fresh parameter allocation owns the empty layout.
                unsafe {
                    (av.av_channel_layout_default)(&mut p.layout, 2);
                }
            }
        }
        Ok(())
    }
}

struct Options(&'static Av, Ptr);
impl Options {
    fn new(av: &'static Av) -> Self {
        Self(av, null_mut())
    }
    fn set(&mut self, key: &CStr, value: &str) -> Result<()> {
        let value = CString::new(value)?;
        // SAFETY: av_dict_set copies both arguments and manages its allocation.
        self.0
            .check(unsafe { (self.0.av_dict_set)(&mut self.1, key.as_ptr(), value.as_ptr(), 0) })
    }
    fn consumed(&self) -> Result<()> {
        ensure!(
            self.1.is_null(),
            "codec rejected one or more required options"
        );
        Ok(())
    }
}
impl Drop for Options {
    fn drop(&mut self) {
        // SAFETY: sole owner; also accepts a null dictionary.
        unsafe { (self.0.av_dict_free)(&mut self.1) }
    }
}

// Own exactly one SDK allocation, including on partial initialization/error.
struct Owned<T>(*mut T, unsafe extern "C" fn(*mut *mut T));
impl<T> Owned<T> {
    fn new(p: *mut T, free: unsafe extern "C" fn(*mut *mut T)) -> Result<Self> {
        ensure!(!p.is_null(), "libav allocation failed");
        Ok(Self(p, free))
    }
}
impl<T> Drop for Owned<T> {
    fn drop(&mut self) {
        // SAFETY: the unique pointer and its matching SDK destructor are paired at allocation.
        unsafe { (self.1)(&mut self.0) }
    }
}

struct Encoder {
    av: &'static Av,
    ctx: Owned<std::ffi::c_void>,
    frame: Owned<Frame>,
    pkt: Owned<Packet>,
    out: Packets,
    kind: Kind,
}

impl Encoder {
    fn new(kind: Kind) -> Result<Self> {
        let av = sys::get()?;
        let descriptor = kind.encoder(av)?;
        // SAFETY: All objects below are freshly allocated by the verified ABI.
        // Each is freed by its matching RAII owner on every path. The parameter
        // conversion copies, rather than retaining pointers to, our settings.
        unsafe {
            let ctx = Owned::new(
                (av.avcodec_alloc_context3)(descriptor),
                av.avcodec_free_context,
            )?;
            let params = Owned::new((av.avcodec_parameters_alloc)(), av.avcodec_parameters_free)?;
            kind.configure(av, &mut *params.0)?;
            av.check((av.avcodec_parameters_to_context)(ctx.0, params.0))?;
            let mut opts = Options::new(av);
            opts.set(c"flags", "+global_header")?;
            opts.set(c"threads", "2")?;
            match kind {
                Kind::Picture(v) => {
                    opts.set(c"time_base", &format!("{}/{}", v.rate.den, v.rate.num))?;
                    opts.set(c"preset", "veryfast")?;
                    opts.set(c"crf", &v.crf.to_string())?;
                    opts.set(c"bf", "0")?;
                    opts.set(c"g", "48")?;
                    // No hidden inter-GOP dependencies. Keep VPS/SPS/PPS constant
                    // even when a neighboring span is shorter or has different content.
                    if v.hdr {
                        opts.set(c"x265-params","pools=none:frame-threads=1:log-level=error:open-gop=0:bframes=0:scenecut=0:keyint=48:repeat-headers=0:hdr10=1:master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,1):max-cll=203,203")?;
                    } else {
                        opts.set(
                            c"x264-params",
                            "open-gop=0:scenecut=0:bframes=0:keyint=48:repeat-headers=0",
                        )?;
                    }
                }
                Kind::Sound => opts.set(c"time_base", "1/48000")?,
            }
            av.check((av.avcodec_open2)(ctx.0, descriptor, &mut opts.1))?;
            opts.consumed()?;
            av.check((av.avcodec_parameters_from_context)(params.0, ctx.0))?;
            let p = &*params.0;
            ensure!(
                p.extra_len > 0 && !p.extra.is_null(),
                "missing codec configuration"
            );
            let header = slice::from_raw_parts(p.extra, p.extra_len as usize).to_vec();
            let frame = Owned::new((av.av_frame_alloc)(), av.av_frame_free)?;
            let f = &mut *frame.0;
            f.format = p.format;
            match kind {
                Kind::Picture(v) => {
                    ensure!(
                        p.format == kind.format(av) && [p.w as u32, p.h as u32] == v.size,
                        "encoder changed video format"
                    );
                    f.w = p.w;
                    f.h = p.h;
                }
                Kind::Sound => {
                    ensure!(
                        p.frame_size == AU as i32 && p.format == FLTP && p.priming > 0,
                        "unsupported AAC encoder"
                    );
                    f.samples = p.frame_size;
                    f.sample_rate = p.sample_rate;
                    (av.av_channel_layout_default)(&mut f.layout, 2);
                }
            }
            av.check((av.av_frame_get_buffer)(frame.0, 0))?;
            let pkt = Owned::new((av.av_packet_alloc)(), av.av_packet_free)?;
            Ok(Self {
                av,
                ctx,
                frame,
                pkt,
                kind,
                out: Packets {
                    header,
                    priming: p.priming,
                    units: Vec::new(),
                },
            })
        }
    }

    fn send(&mut self, flush: bool) -> Result<()> {
        let av = self.av;
        // SAFETY: ctx and frame are live, and receive_packet owns the packet
        // until unref. Copy every packet before invoking the codec again.
        unsafe {
            av.check((av.avcodec_send_frame)(
                self.ctx.0,
                if flush { null() } else { self.frame.0 },
            ))?;
            loop {
                let rc = (av.avcodec_receive_packet)(self.ctx.0, self.pkt.0);
                if rc == EOF || (!flush && rc == AGAIN) {
                    break;
                }
                av.check(rc)?;
                let p = &*self.pkt.0;
                let i = self.out.units.len() as i64;
                let pts = match self.kind {
                    Kind::Picture(_) => i,
                    Kind::Sound => i * AU - i64::from(self.out.priming),
                };
                ensure!(
                    p.pts == pts && p.dts == pts && p.size > 0 && !p.data.is_null(),
                    "unexpected packet timestamps {}:{} (expected {pts}) or empty payload",
                    p.pts,
                    p.dts
                );
                if matches!(self.kind, Kind::Picture(_)) {
                    ensure!(
                        (p.flags & 1 != 0) == (i == 0),
                        "unexpected intra frame at {i}"
                    );
                }
                self.out
                    .units
                    .push(slice::from_raw_parts(p.data, p.size as usize).to_vec());
                (av.av_packet_unref)(self.pkt.0);
            }
        }
        Ok(())
    }
}

/// Accept exactly one closed GOP. `read` can drop the previous image before
/// fetching the next, even for full-resolution plates.
pub fn picture(
    v: Video,
    count: usize,
    mut read: impl FnMut(usize) -> Result<RgbImage>,
) -> Result<Packets> {
    picture_holds(v, count, |i| read(i).map(Some))
}

pub(crate) fn picture_holds(
    v: Video,
    count: usize,
    mut read: impl FnMut(usize) -> Result<Option<RgbImage>>,
) -> Result<Packets> {
    picture_planes(v, count, |i| {
        read(i)?.map(|img| planes(v, &img)).transpose()
    })
}

pub(crate) fn planes(v: Video, image: &RgbImage) -> Result<[Vec<u8>; 3]> {
    ensure!(
        [image.width(), image.height()] == v.size,
        "unexpected source raster"
    );
    color::to_yuv(image, v.hdr)
}

pub(crate) fn picture_planes(
    v: Video,
    count: usize,
    mut read: impl FnMut(usize) -> Result<Option<[Vec<u8>; 3]>>,
) -> Result<Packets> {
    ensure!(
        (1..=48).contains(&count),
        "picture segment must have 1..48 frames"
    );
    let mut e = Encoder::new(Kind::Picture(v))?;
    for i in 0..count {
        let Some(yuv) = read(i)? else {
            ensure!(i != 0, "GOP cannot begin with a hold");
            // SAFETY: the SDK references the image buffers, not our frame
            // header. Re-submit those unchanged planes at the next PTS.
            unsafe {
                (*e.frame.0).pts = i as i64;
            }
            e.send(false)?;
            continue;
        };
        // SAFETY: make_writable gives exclusive planes of width x height and
        // half-resolution U/V. Both the stride and packed shape are checked.
        unsafe {
            e.av.check((e.av.av_frame_make_writable)(e.frame.0))?;
            let frame = &mut *e.frame.0;
            frame.pts = i as i64;
            for (c, plane) in yuv.iter().enumerate() {
                let row = (v.size[0] as usize >> usize::from(c != 0)) << usize::from(v.hdr);
                let stride = usize::try_from(frame.stride[c])?;
                ensure!(
                    stride >= row
                        && plane.len() == row * (v.size[1] as usize >> usize::from(c != 0))
                        && !frame.data[c].is_null(),
                    "invalid image stride"
                );
                for (y, src) in plane.chunks_exact(row).enumerate() {
                    ptr::copy_nonoverlapping(src.as_ptr(), frame.data[c].add(y * stride), row);
                }
            }
        }
        e.send(false)?;
    }
    e.send(true)?;
    ensure!(
        e.out.units.len() == count && idr(&e.out.units[0], v.hdr),
        "incomplete or open GOP"
    );
    Ok(e.out)
}

/// Global-header x264/x265 deliver Annex B NALs; key flags alone do not
/// establish an independent decoder refresh point.
fn idr(data: &[u8], hdr: bool) -> bool {
    data.windows(4).any(|n| {
        n[..3] == [0, 0, 1]
            && if hdr {
                matches!((n[3] >> 1) & 63, 19 | 20)
            } else {
                n[3] & 31 == 5
            }
    })
}

pub fn audio(pcm: &[f32]) -> Result<Packets> {
    ensure!(
        !pcm.is_empty() && pcm.len().is_multiple_of(2),
        "expected stereo PCM"
    );
    let mut e = Encoder::new(Kind::Sound)?;
    for (i, block) in pcm.chunks(2 * AU as usize).enumerate() {
        // SAFETY: av_frame_get_buffer allocated two FLTP planes with 1024
        // samples each. Only the last frame is shortened, before submission.
        unsafe {
            e.av.check((e.av.av_frame_make_writable)(e.frame.0))?;
            let f = &mut *e.frame.0;
            f.pts = i as i64 * AU;
            f.samples = (block.len() / 2) as i32;
            for c in 0..2 {
                ensure!(
                    !f.data[c].is_null() && f.stride[0] >= f.samples * 4,
                    "invalid PCM buffer"
                );
                let dst = slice::from_raw_parts_mut(f.data[c].cast::<f32>(), f.samples as usize);
                for (dst, src) in dst.iter_mut().zip(block.as_chunks::<2>().0) {
                    *dst = src[c];
                }
            }
        }
        e.send(false)?;
    }
    e.send(true)?;
    ensure!(
        e.out.units.len() == (pcm.len() / 2 + e.out.priming as usize).div_ceil(AU as usize),
        "incomplete AAC print"
    );
    Ok(e.out)
}
