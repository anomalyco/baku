//! The small, versioned FFmpeg 8 ABI we actually use. Structs below are
//! prefixes of public structs in the bundled SDK; never allocate or free
//! one in Rust. No bindgen, host header search or link-time codec dependency.
use anyhow::{Context, Result, ensure};
use libloading::Library;
use std::{
    ffi::{CStr, c_char, c_void},
    path::PathBuf,
    sync::OnceLock,
};

pub type Ptr = *mut c_void;
pub type Str = *const c_char;
pub type Rational = [i32; 2];

#[repr(C)]
pub struct Codec {
    _name: Str,
    _long_name: Str,
    pub kind: i32,
    pub id: i32,
}

#[repr(C)]
pub struct Layout {
    _order: i32,
    pub channels: i32,
    _mask: u64,
    _opaque: Ptr,
}

#[repr(C)]
pub struct Params {
    pub kind: i32,
    pub id: i32,
    pub tag: u32,
    pub extra: *mut u8,
    pub extra_len: i32,
    _coded: Ptr,
    _side: i32,
    pub format: i32,
    pub bitrate: i64,
    _coded_bits: i32,
    _raw_bits: i32,
    _profile: i32,
    _level: i32,
    pub w: i32,
    pub h: i32,
    pub sar: Rational,
    pub rate: Rational,
    _order: i32,
    pub range: i32,
    pub primaries: i32,
    pub transfer: i32,
    pub space: i32,
    _chroma: i32,
    _delay: i32,
    pub layout: Layout,
    pub sample_rate: i32,
    _block: i32,
    pub frame_size: i32,
    pub priming: i32,
}

#[repr(C)]
pub struct Packet {
    _buf: Ptr,
    pub pts: i64,
    pub dts: i64,
    pub data: *mut u8,
    pub size: i32,
    pub stream: i32,
    pub flags: i32,
    _side: Ptr,
    _count: i32,
    pub duration: i64,
}

#[repr(C)]
pub struct Frame {
    pub data: [*mut u8; 8],
    pub stride: [i32; 8],
    _extended: Ptr,
    pub w: i32,
    pub h: i32,
    pub samples: i32,
    pub format: i32,
    _pict: i32,
    _aspect: Rational,
    pub pts: i64,
    _dts: i64,
    _time_base: Rational,
    _quality: i32,
    _opaque: Ptr,
    _repeat: i32,
    pub sample_rate: i32,
    _buf: [Ptr; 8],
    _extra: Ptr,
    _extra_count: i32,
    _side: Ptr,
    _side_count: i32,
    pub flags: i32,
    pub range: i32,
    pub primaries: i32,
    pub transfer: i32,
    pub space: i32,
    _chroma: i32,
    _best_pts: i64,
    _metadata: Ptr,
    pub decode_errors: i32,
    _hw: Ptr,
    _opaque_ref: Ptr,
    _crop: [usize; 4],
    _private: Ptr,
    pub layout: Layout,
}

#[repr(C)]
pub struct Stream {
    _class: Ptr,
    pub index: i32,
    _id: i32,
    pub params: *mut Params,
    _private: Ptr,
    pub clock: Rational,
    _start: i64,
    _duration: i64,
    pub frames: i64,
    pub disposition: i32,
    _discard: i32,
    _aspect: Rational,
    _metadata: Ptr,
    pub fps: Rational,
}

#[repr(C)]
pub struct Format {
    _class: Ptr,
    _iformat: Ptr,
    _oformat: Ptr,
    _private: Ptr,
    pub io: Ptr,
    _flags: i32,
    pub count: u32,
    pub streams: *mut *mut Stream,
}

// Offsets checked against the SDK's record layouts, not internal FFmpeg data.
const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(Frame, layout) == 384 && offset_of!(Frame, pts) == 136);
    assert!(offset_of!(Params, priming) == 164 && offset_of!(Params, layout) == 128);
    assert!(offset_of!(Stream, fps) == 88 && offset_of!(Format, streams) == 48);
    assert!(offset_of!(Packet, duration) == 64);
};

macro_rules! api {
    ($($name:ident($($arg:ty),*) $(-> $ret:ty)?;)+) => {
        pub struct Av {
            _lib:Library,
            pub identity:String,
            $(pub $name: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)+
        }

        impl Av {
            fn open(path:PathBuf)->Result<Self> {
                let identity=ba_data_abi::frames::file_hash(&path).with_context(||bundle_error(&path))?;
                // SAFETY: only load the application's bundled SDK, never a path
                // from project data. Function pointers cannot outlive _lib.
                unsafe {
                    let lib=Library::new(&path).with_context(||bundle_error(&path))?;
                    let av=Self {
                        $($name:*lib.get(concat!(stringify!($name),"\0").as_bytes())?,)+
                        _lib:lib, identity,
                    };
                    ensure!([(av.avcodec_version)()>>16,(av.avformat_version)()>>16,(av.avutil_version)()>>16]==[62,62,60],
                        "unsupported edit library ABI (need FFmpeg 8)");
                    (av.av_log_set_level)(16);
                    Ok(av)
                }
            }
        }
    };
}

fn bundle_error(path: &std::path::Path) -> String {
    let hint = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => {
            "Reinstall the Linux x86-64 package or set BAKU_EDIT_LIB_DIR to an absolute directory containing the FFmpeg 8 edit bundle."
        }
        ("macos", "aarch64") => {
            "Install the latest macOS arm64 package or set BAKU_EDIT_LIB_DIR to an absolute directory containing libba_media.dylib (FFmpeg 8)."
        }
        ("windows", "x86_64") => {
            "Reinstall Baku for Windows x64 with lib/edit/ba_media.dll and its FFmpeg 8 DLLs in bin, or supply an absolute BAKU_EDIT_LIB_DIR."
        }
        _ => "Prebuilt edit codecs are available on Linux x86-64, macOS arm64 and Windows x64.",
    };
    format!(
        "Cannot load Baku Edit movie codecs at {}. {hint}",
        path.display()
    )
}

api! {
    avcodec_version()->u32;
    avformat_version()->u32;
    avutil_version()->u32;
    av_log_set_level(i32);
    av_strerror(i32,*mut c_char,usize)->i32;
    av_get_pix_fmt(Str)->i32;
    av_opt_set(Ptr,Str,Str,i32)->i32;
    av_dict_set(*mut Ptr,Str,Str,i32)->i32;
    av_dict_free(*mut Ptr);
    av_mallocz(usize)->Ptr;
    av_channel_layout_default(*mut Layout,i32);
    avcodec_parameters_alloc()->*mut Params;
    avcodec_parameters_free(*mut *mut Params);
    avcodec_parameters_from_context(*mut Params,Ptr)->i32;
    avcodec_parameters_to_context(Ptr,*const Params)->i32;
    avcodec_alloc_context3(*const Codec)->Ptr;
    avcodec_free_context(*mut Ptr);
    avcodec_find_encoder_by_name(Str)->*const Codec;
    avcodec_find_decoder(i32)->*const Codec;
    avcodec_open2(Ptr,*const Codec,*mut Ptr)->i32;
    avcodec_send_frame(Ptr,*const Frame)->i32;
    avcodec_receive_frame(Ptr,*mut Frame)->i32;
    avcodec_send_packet(Ptr,*const Packet)->i32;
    avcodec_receive_packet(Ptr,*mut Packet)->i32;
    av_frame_alloc()->*mut Frame;
    av_frame_free(*mut *mut Frame);
    av_frame_get_buffer(*mut Frame,i32)->i32;
    av_frame_make_writable(*mut Frame)->i32;
    av_frame_unref(*mut Frame);
    av_packet_alloc()->*mut Packet;
    av_packet_free(*mut *mut Packet);
    av_packet_unref(*mut Packet);
    av_new_packet(*mut Packet,i32)->i32;
    avformat_alloc_output_context2(*mut *mut Format,Ptr,Str,Str)->i32;
    avformat_new_stream(*mut Format,*const Codec)->*mut Stream;
    avformat_write_header(*mut Format,*mut Ptr)->i32;
    av_interleaved_write_frame(*mut Format,*mut Packet)->i32;
    av_write_trailer(*mut Format)->i32;
    avformat_free_context(*mut Format);
    avio_open(*mut Ptr,Str,i32)->i32;
    avio_closep(*mut Ptr)->i32;
    avformat_open_input(*mut *mut Format,Str,Ptr,*mut Ptr)->i32;
    avformat_find_stream_info(*mut Format,*mut Ptr)->i32;
    av_read_frame(*mut Format,*mut Packet)->i32;
    avformat_close_input(*mut *mut Format);
}

static EXTRA_DIRS: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());

/// Register an additional absolute directory (such as `lib/edit` beside `libba_ffi`)
/// to search when `BAKU_EDIT_LIB_DIR` is not explicitly set.
pub fn register_lib_dir(dir: PathBuf) {
    if !dir.is_absolute() {
        return;
    }
    if let Ok(mut guard) = EXTRA_DIRS.lock()
        && !guard.contains(&dir)
    {
        guard.push(dir);
    }
}

pub fn get() -> Result<&'static Av> {
    static LIB: OnceLock<Av> = OnceLock::new();
    if let Some(av) = LIB.get() {
        return Ok(av);
    }
    let lib_name = libloading::library_filename("ba_media");
    if let Some(dir) = std::env::var_os("BAKU_EDIT_LIB_DIR") {
        let base = PathBuf::from(dir);
        ensure!(base.is_absolute(), "BAKU_EDIT_LIB_DIR must be absolute");
        let av = Av::open(base.join(lib_name))?;
        return Ok(LIB.get_or_init(|| av));
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe().and_then(|p| p.canonicalize())
        && let Some(prefix) = exe.parent().and_then(|bin| bin.parent())
    {
        candidates.push(prefix.join("lib/edit"));
    }
    if let Ok(guard) = EXTRA_DIRS.lock() {
        for dir in guard.iter() {
            if !candidates.contains(dir) {
                candidates.push(dir.clone());
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        let installed = PathBuf::from(home).join(".local/share/baku/current/lib/edit");
        if !candidates.contains(&installed) {
            candidates.push(installed);
        }
    }
    if let Some(found) = candidates
        .iter()
        .map(|d| d.join(&lib_name))
        .find(|p| p.is_file())
    {
        let av = Av::open(found)?;
        return Ok(LIB.get_or_init(|| av));
    }
    let primary = candidates
        .into_iter()
        .next()
        .context("missing installation prefix")?
        .join(&lib_name);
    let av = Av::open(primary)?;
    Ok(LIB.get_or_init(|| av))
}

impl Av {
    pub fn check(&self, rc: i32) -> Result<()> {
        if rc < 0 {
            let mut buf = [0; 256];
            // SAFETY: av_strerror writes at most len bytes, NUL terminated.
            let error = unsafe {
                (self.av_strerror)(rc, buf.as_mut_ptr(), buf.len());
                CStr::from_ptr(buf.as_ptr())
            };
            anyhow::bail!("libav: {} ({rc})", error.to_string_lossy());
        }
        Ok(())
    }
}
