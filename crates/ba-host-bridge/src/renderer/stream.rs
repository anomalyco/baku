//! An external frame is one request plus one ancillary marker. It is consumed
//! synchronously: no slot or orphan export can survive a cancelled task.
use super::{CommandError, Local, Operation, Outcome, RenderExecutor, Stream, Task, failure};
use ba_commands::external::{Export, Surface};
use rustix::net::{
    self, RecvAncillaryBuffer, RecvAncillaryMessage, RecvFlags, ReturnFlags, SendAncillaryBuffer,
    SendAncillaryMessage, SendFlags,
};
use serde::{Deserialize, Serialize};
use std::{
    io::{self, IoSlice, IoSliceMut},
    mem::MaybeUninit,
    os::fd::{BorrowedFd, OwnedFd},
};

#[derive(Serialize, Deserialize)]
pub(super) struct Transfer {
    name: String,
    count: u32,
    triangles: u32,
    bounds: [f32; 6],
    bytes: u64,
    device_id: [u8; 16],
    #[serde(skip)]
    pub(super) export: Option<Export>,
}

impl Local {
    /// Render an already-reserved, exact one-frame proxy. Only the private
    /// renderer socket receives native handles, never the command payload.
    ///
    /// # Safety
    /// All requirements of `ba_commands::external::with_surface` apply to
    /// the worker scene. Output must be private scratch until success.
    #[allow(dead_code)]
    pub unsafe fn execute_external(
        &mut self,
        task: Task,
        surface: Surface<'_>,
        export: Export,
    ) -> Result<Outcome, CommandError> {
        if !matches!(task.op, Operation::Frame) || !matches!(task.scene, super::Scene::Exact { .. })
        {
            return Err(failure("external surface requires a single exact frame"));
        }
        self.pending = Some(Transfer {
            name: surface.object.to_owned(),
            count: surface.count,
            triangles: surface.triangles,
            bounds: surface.bounds,
            bytes: export.handle().2,
            device_id: export.device_id(),
            export: Some(export),
        });
        self.execute(task)
    }
}

impl Transfer {
    pub(super) fn surface(&self) -> Surface<'_> {
        Surface {
            object: &self.name,
            count: self.count,
            triangles: self.triangles,
            bounds: self.bounds,
        }
    }
    pub(super) fn send(&self, socket: &Stream) -> io::Result<()> {
        let export = self.export.as_ref().ok_or(io::ErrorKind::InvalidInput)?;
        send(socket, &export.descriptors())
    }
    pub(super) fn receive(&mut self, socket: &Stream) -> io::Result<()> {
        let fds = receive(socket)?;
        // SAFETY: paired private socket, synchronous request. The owner only
        // drops the export on reply or once the failed worker has been reaped.
        self.export = unsafe { Export::receive(self.bytes, self.device_id, fds) };
        self.export
            .as_ref()
            .map(|_| ())
            .ok_or(io::ErrorKind::InvalidData.into())
    }
}

fn send(socket: &Stream, fds: &[BorrowedFd<'_>]) -> io::Result<()> {
    let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(2))];
    let mut control = SendAncillaryBuffer::new(&mut space);
    if !control.push(SendAncillaryMessage::ScmRights(fds)) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    if net::sendmsg(
        socket,
        &[IoSlice::new(b"G")],
        &mut control,
        SendFlags::empty(),
    )? != 1
    {
        return Err(io::ErrorKind::WriteZero.into());
    }
    Ok(())
}

fn receive(socket: &Stream) -> io::Result<Vec<OwnedFd>> {
    let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(2))];
    let mut control = RecvAncillaryBuffer::new(&mut space);
    let mut byte = [0];
    #[cfg(target_os = "linux")]
    let flags = RecvFlags::CMSG_CLOEXEC;
    #[cfg(target_os = "macos")]
    let flags = RecvFlags::empty();
    let result = net::recvmsg(
        socket,
        &mut [IoSliceMut::new(&mut byte)],
        &mut control,
        flags,
    )?;
    if result.bytes != 1 || byte != *b"G" || result.flags.contains(ReturnFlags::CTRUNC) {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut fds = vec![];
    for item in control.drain() {
        if let RecvAncillaryMessage::ScmRights(rights) = item {
            fds.extend(rights);
        }
    }
    #[cfg(target_os = "macos")]
    for fd in &fds {
        rustix::io::fcntl_setfd(fd, rustix::io::FdFlags::CLOEXEC)?;
    }
    Ok(fds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsFd;
    #[test]
    fn frame_fds_are_owned_and_closed_on_disconnect() {
        let (tx, rx) = Stream::pair().unwrap();
        for _ in 0..100 {
            let (memory, probe) = Stream::pair().unwrap();
            probe.set_nonblocking(true).unwrap();
            send(&tx, &[memory.as_fd(), memory.as_fd()]).unwrap();
            drop(memory);
            let fds = receive(&rx).unwrap();
            assert_eq!(fds.len(), 2);
            let read = || std::io::Read::read(&mut &probe, &mut [0]);
            assert_eq!(read().unwrap_err().kind(), io::ErrorKind::WouldBlock);
            drop(fds);
            assert_eq!(read().unwrap(), 0);
        }
        drop(tx);
        assert!(receive(&rx).is_err());
    }
}
