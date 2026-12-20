//! `cargo run -p ba-ui-rpc --example farm_trace -- trace.bku [sample-count]`
//! Records replies only, never the request or local capability. Replaying a
//! file starts at its first full roster and applies frames in sequence.
use ba_ui_rpc::binary::{self, Call, Frame, Response, farm};
use std::{
    env,
    fs::OpenOptions,
    io::{self, BufReader},
    path::PathBuf,
};

fn main() -> io::Result<()> {
    let mut args = env::args_os().skip(1);
    let usage =
        || io::Error::other("expected a new output path and optional sample count (1..65536)");
    let path = args.next().ok_or_else(usage)?;
    let count = match args.next() {
        Some(n) => n
            .to_str()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|n| (1..=65536).contains(n))
            .ok_or_else(usage)?,
        None => 100,
    };
    if args.next().is_some() {
        return Err(usage());
    }
    let root = env::var_os("BAKU_RUNTIME_DIR")
        .map(PathBuf::from)
        .or_else(|| env::home_dir().map(|dir| dir.join(".baku")))
        .ok_or_else(|| io::Error::other("no runtime directory"))?;
    let mut input = BufReader::new(binary::connect(&root, None, 1, &Call::FarmWatch {})?);
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut output = options.open(path)?;
    let mut left = 64usize << 20;
    let mut watch = farm::Watch::new();
    for seq in 0..count {
        let frame = Frame::read(&mut input, 1)?;
        if !matches!(frame.response, Response::FarmWatch {}) || frame.buffers.len() != 1 {
            return Err(io::Error::other("farm watch unavailable"));
        }
        watch.apply(&frame.buffers[0])?;
        let size = frame.buffers[0].len() + 12;
        if size > left {
            eprintln!("trace full after {seq} samples");
            break;
        }
        left -= size;
        frame.write(&mut output, 1)?;
    }
    Ok(())
}
