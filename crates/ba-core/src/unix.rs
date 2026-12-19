//! A single capability travels in its own one-byte SCM_RIGHTS message.
//! Never buffer reads across the ancillary-data boundary.
use ba_scene_graph::lease::{LeaseGuard, Region};
use rustix::net::{
    RecvAncillaryBuffer, RecvAncillaryMessage, RecvFlags, ReturnFlags, SendAncillaryBuffer,
    SendAncillaryMessage, SendFlags, recvmsg, sendmsg,
};
use std::{
    io::{self, IoSlice, IoSliceMut},
    mem::MaybeUninit,
    os::{fd::AsFd, unix::net::UnixListener},
    path::Path,
};

pub use std::os::unix::net::UnixStream as Stream;
pub struct Listener(UnixListener);

pub fn bind(path: &Path) -> io::Result<Listener> {
    UnixListener::bind(path).map(Listener)
}

impl Listener {
    pub fn accept(&mut self) -> io::Result<Stream> {
        self.0.accept().map(|(stream, _)| stream)
    }
}

pub fn connect(path: &Path) -> io::Result<Stream> {
    Stream::connect(path)
}

pub fn send_region(stream: &mut Stream, guard: &LeaseGuard) -> io::Result<()> {
    let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(1))];
    let fds = [guard.region().as_fd()];
    let mut control = SendAncillaryBuffer::new(&mut space);
    if !control.push(SendAncillaryMessage::ScmRights(&fds))
        || rustix::io::retry_on_intr(|| {
            sendmsg(
                &*stream,
                &[IoSlice::new(b"R")],
                &mut control,
                SendFlags::empty(),
            )
        })? != 1
    {
        return Err(io::ErrorKind::WriteZero.into());
    }
    Ok(())
}

/// # Safety
/// The connected publisher must be trusted to retire every writable alias.
pub unsafe fn recv_region(stream: &mut Stream) -> io::Result<Region> {
    let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(1))];
    let mut control = RecvAncillaryBuffer::new(&mut space);
    let mut marker = [0];
    #[cfg(target_os = "linux")]
    let flags = RecvFlags::CMSG_CLOEXEC;
    #[cfg(not(target_os = "linux"))]
    let flags = RecvFlags::empty();
    let msg = rustix::io::retry_on_intr(|| {
        recvmsg(
            &*stream,
            &mut [IoSliceMut::new(&mut marker)],
            &mut control,
            flags,
        )
    })?;
    let invalid = || io::Error::from(io::ErrorKind::InvalidData);
    if msg.bytes != 1 || marker != *b"R" || msg.flags.contains(ReturnFlags::CTRUNC) {
        return Err(invalid());
    }
    let mut messages = control.drain();
    let Some(RecvAncillaryMessage::ScmRights(mut fds)) = messages.next() else {
        return Err(invalid());
    };
    let fd = fds.next().ok_or_else(invalid)?;
    if fds.next().is_some() || messages.next().is_some() {
        return Err(invalid());
    }
    #[cfg(not(target_os = "linux"))]
    rustix::io::fcntl_setfd(&fd, rustix::io::FdFlags::CLOEXEC)?;
    // SAFETY: trusted publisher per caller contract, exactly one owned fd.
    unsafe { Region::from_file(fd.into()) }
}
