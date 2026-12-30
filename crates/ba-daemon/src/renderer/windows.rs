//! Hand the worker one connected AF_UNIX socket in a job object. A Winsock socket
//! isn't an inheritable file descriptor: send the provider's child-specific
//! duplication record through the inherited stdin pipe instead.
use ba_protocol::transport::{self, Stream};
use std::{
    io::{self, Read, Write},
    os::windows::io::{AsRawHandle, AsRawSocket, FromRawSocket, RawSocket},
    process::{Child, Command, Stdio},
};
use windows_sys::Win32::{
    Foundation::{CloseHandle, HANDLE},
    Networking::WinSock::{
        AF_UNIX, INVALID_SOCKET, POLLIN, SOCKET, WSA_FLAG_NO_HANDLE_INHERIT, WSA_FLAG_OVERLAPPED,
        WSADATA, WSADuplicateSocketW, WSAEINTR, WSAGetLastError, WSAPOLLFD, WSAPROTOCOL_INFOW,
        WSAPoll, WSASocketW, WSAStartup,
    },
    System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    },
};

fn error() -> io::Error {
    // SAFETY: read this thread's Winsock error immediately after failure.
    io::Error::from_raw_os_error(unsafe { WSAGetLastError() })
}

/// The renderer's job object, held for as long as the lane lives.
///
/// `KILL_ON_JOB_CLOSE` kills the worker — and anything it starts, Blender
/// included — the moment the last handle closes: when this value is dropped on
/// purpose, and also when the kernel closes it because the author was killed.
/// That is the Windows counterpart of the worker socket watcher on macOS.
pub(super) struct Job(HANDLE);

impl Job {
    fn new(child: &Child) -> io::Result<Self> {
        // SAFETY: null attributes and name request an unnamed job this process
        // owns; the returned handle is closed exactly once, by `Drop`.
        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        let job = Self(handle);
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: the job handle is valid, and `limits` is the structure this
        // information class names, passed with its own address and size.
        let set = unsafe {
            SetInformationJobObject(
                job.0,
                JobObjectExtendedLimitInformation,
                std::ptr::from_ref(&limits).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if set == 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the job and the child's process handle stay open for the call;
        // Windows 8+ allows assigning a child that already runs (nested jobs).
        let assigned = unsafe { AssignProcessToJobObject(job.0, child.as_raw_handle()) };
        if assigned == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(job)
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        // SAFETY: this is the only close of the handle `CreateJobObjectW` returned.
        unsafe { CloseHandle(self.0) };
    }
}

fn reap_failed_spawn(child: &mut Child) {
    if let Err(e) = child.kill()
        && !matches!(child.try_wait(), Ok(Some(_)))
    {
        crate::actor::log(&format!("terminate uninitialized renderer: {e}"));
    }
    if let Err(e) = child.wait() {
        crate::actor::log(&format!("reap uninitialized renderer: {e}"));
    }
}

pub(super) fn spawn(cmd: &mut Command) -> io::Result<(Child, Stream, Job)> {
    let (parent, peer) = transport::pair()?;
    ba_protocol::platform::suppress_console_window(cmd);
    let mut child = cmd.stdin(Stdio::piped()).spawn()?;
    // Assign before the child is told its socket: if that fails the lane cannot
    // be protected, so fail now instead of leaving an orphanable worker.
    let job = match Job::new(&child) {
        Ok(job) => job,
        Err(e) => {
            reap_failed_spawn(&mut child);
            return Err(e);
        }
    };
    let transfer = (|| {
        let mut info = WSAPROTOCOL_INFOW::default();
        // SAFETY: peer stays alive for the call and info is writable. Parent
        // and child run the same binary. WSAPROTOCOL_INFOW is fixed-size,
        // pointer-free C data; the provider fills the record for this PID.
        if unsafe { WSADuplicateSocketW(peer.as_raw_socket() as SOCKET, child.id(), &mut info) }
            != 0
        {
            return Err(error());
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(
                std::ptr::from_ref(&info).cast::<u8>(),
                size_of::<WSAPROTOCOL_INFOW>(),
            )
        };
        child.stdin.take().expect("piped stdin").write_all(bytes)
    })();
    if let Err(e) = transfer {
        reap_failed_spawn(&mut child);
        return Err(e);
    }
    Ok((child, parent, job))
}

pub(super) fn inherited() -> io::Result<Stream> {
    // SAFETY: this runs once in the worker before its first Winsock use.
    // The process owns this initialization until it exits.
    let rc = unsafe { WSAStartup(0x202, &mut WSADATA::default()) };
    if rc != 0 {
        return Err(io::Error::from_raw_os_error(rc));
    }
    let mut info = WSAPROTOCOL_INFOW::default();
    // SAFETY: the entire object is writable, with integer and array fields.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(
            std::ptr::from_mut(&mut info).cast::<u8>(),
            size_of::<WSAPROTOCOL_INFOW>(),
        )
    };
    io::stdin().read_exact(bytes)?;
    if info.iAddressFamily != i32::from(AF_UNIX) {
        return Err(io::ErrorKind::InvalidData.into());
    }
    // SAFETY: Winsock validates the record for this process. Adopt the
    // returned socket exactly once, never passing it on to grandchildren.
    let socket = unsafe {
        WSASocketW(
            info.iAddressFamily,
            info.iSocketType,
            info.iProtocol,
            &info,
            0,
            WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT,
        )
    };
    if socket == INVALID_SOCKET {
        return Err(error());
    }
    Ok(unsafe { Stream::from_raw_socket(socket as RawSocket) })
}

pub(super) fn readable(socket: &Stream, ms: i32) -> io::Result<bool> {
    let mut fd = WSAPOLLFD {
        fd: socket.as_raw_socket() as SOCKET,
        events: POLLIN,
        revents: 0,
    };
    // SAFETY: one valid descriptor, borrowed for the duration of the wait.
    let n = unsafe { WSAPoll(&mut fd, 1, ms) };
    if n < 0 {
        let e = error();
        if e.raw_os_error() != Some(WSAEINTR) {
            return Err(e);
        }
    }
    Ok(n > 0)
}
