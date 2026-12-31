//! Notice that the authoring daemon is gone from the renderer's own socket.
//!
//! Linux gives the worker `PR_SET_PDEATHSIG` in `Lane::start` and Windows the
//! author's job object with `KILL_ON_JOB_CLOSE` (see `windows::spawn`). macOS has
//! neither, so a killed author used to leave its worker rendering the rest of a
//! sequence and holding its slot. This watcher is the worker's own fallback on
//! every platform: it also covers the moments no OS mechanism can (before a
//! Windows job is assigned, and an author that closes the socket on purpose
//! while the worker is idle).
//!
//! It never reads protocol bytes: the probe in `peer_gone` only asks the kernel
//! for the socket's state, so a queued command stays in the queue for the
//! worker's own reader. That is also what makes a close *behind* unread commands
//! visible: a zero-byte peek finds the command and never the end of file behind
//! it, while the shutdown state `poll` reports does not depend on the queue. A
//! real loss raises the flag that the worker's loop and the job scope of an
//! in-flight render check read, and asks Blender's render loop to stop at its next
//! frame; it never ends the process. `Watch::stop` is therefore an intentional
//! shutdown, and the module's tests can exercise loss in-process.
use crate::wire_min::transport::Stream;
use ba_commands::handlers::jobs as cmd_jobs;
use std::{
    io,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

/// How long one probe waits before it re-checks `stop`.
///
/// A peer that closes wakes the probe at once, so this only bounds how long a
/// stop waits for a probe that has nothing to watch.
const TICK: Duration = Duration::from_millis(250);

/// Watch `socket` until it is stopped or its peer goes away.
///
/// `lost` is cheap to poll from the worker's loop, `cancel_flag` is the same flag
/// for a `JobScope`, so a sequence stops at its next frame, and `stop` (or drop)
/// ends the watcher without reporting anything.
pub(super) fn watch(socket: &Stream) -> io::Result<Watch> {
    Watch::new(socket)
}

pub(super) struct Watch {
    lost: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Watch {
    fn new(socket: &Stream) -> io::Result<Self> {
        let peer = socket.try_clone()?;
        let lost = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let lost = Arc::clone(&lost);
            let stop = Arc::clone(&stop);
            thread::Builder::new()
                .name("parent-watch".into())
                .spawn(move || probe(peer, &lost, &stop))?
        };
        Ok(Self {
            lost,
            stop,
            thread: Some(thread),
        })
    }

    /// True once the author closed its end of the socket (it exited, was
    /// killed, or shut the lane down). Stays false after `stop`.
    pub(super) fn lost(&self) -> bool {
        self.lost.load(Ordering::SeqCst)
    }

    /// The same flag as a job cancellation, for `JobScope::new`: a parent loss
    /// in the middle of a sequence then cancels it like `job.cancel` does.
    pub(super) fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.lost)
    }

    /// Stop watching and stay quiet. Joins the probe thread, which returns within
    /// one tick; never ends the process.
    #[cfg(test)]
    pub(super) fn stop(&mut self) {
        self.halt();
    }

    /// Wait for the probe to reach its own conclusion and report it.
    ///
    /// The probe returns by itself only when it reports a loss (or gives up on a
    /// socket it cannot poll), so the join is the handshake: a test blocks until
    /// the watcher has decided instead of sleeping or asserting on a clock.
    #[cfg(test)]
    fn reported(&mut self) -> bool {
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            panic!("the parent watcher thread panicked");
        }
        self.lost()
    }

    fn halt(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let Some(thread) = self.thread.take() else {
            return;
        };
        // The probe is inside one poll at most; it wakes at the next tick and
        // sees the flag. A panicked probe is said out loud: nothing else reports
        // a lost author from this process's socket.
        if thread.join().is_err() {
            eprintln!(
                "ba-daemon: warning: the parent watcher thread panicked; a lost author may go unnoticed"
            );
        }
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        self.halt();
    }
}

fn probe(socket: Stream, lost: &AtomicBool, stop: &AtomicBool) {
    while !stop.load(Ordering::SeqCst) {
        match peer_gone(&socket, TICK) {
            Ok(false) => {}
            // A stop is an intentional shutdown, even when the peer left at the
            // same moment.
            Ok(true) if stop.load(Ordering::SeqCst) => return,
            Ok(true) => {
                lost.store(true, Ordering::SeqCst);
                // The worker's loop may be inside a frame or a whole sequence:
                // ask Blender's render loop to end at its next frame as well.
                cmd_jobs::render_cancel_if_ready();
                return;
            }
            Err(error) => {
                // Watching is a fallback for the OS mechanisms, so a socket this
                // probe cannot read must not be taken for a dead author: stay
                // quiet, say so once, and leave the job object or the
                // parent-death signal as the protection.
                eprintln!(
                    "ba-daemon: warning: watching the renderer socket for a lost author failed: {error}; peer loss is no longer noticed here"
                );
                return;
            }
        }
    }
}

/// Whether the author's end of the socket is closed, asked without reading a byte.
///
/// `timeout` bounds the wait; `Duration::ZERO` asks about now. A write half-close
/// counts as gone: a live author never half-closes its lane, and a worker that
/// cannot answer its author should stop rather than finish a sequence. Queued
/// commands never count: the worker's reader owns them.
#[cfg(unix)]
fn peer_gone(socket: &Stream, timeout: Duration) -> io::Result<bool> {
    use std::os::fd::AsRawFd;
    // Linux reports a write half-close only as POLLRDHUP, and only when that is
    // asked for; its POLLHUP needs both directions closed. Darwin's poll is
    // kqueue underneath: POLLHUP in `events` is what registers the read filter,
    // and it comes from EV_EOF, which an AF_UNIX peer's close sets through
    // SS_CANTRCVMORE whether or not commands are still queued (the same state a
    // peek cannot see past).
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let events = libc::POLLRDHUP | libc::POLLHUP;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let events = libc::POLLHUP;
    // Readability is deliberately not requested: unread commands would make
    // every poll return at once, and they cannot distinguish a close anyway.
    let closed = events | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL;
    let mut fd = libc::pollfd {
        fd: socket.as_raw_fd(),
        events,
        revents: 0,
    };
    let millis = i32::try_from(timeout.as_millis()).unwrap_or(i32::MAX);
    loop {
        // SAFETY: `fd` is one valid pollfd for this call, and the descriptor stays
        // open for the stream's lifetime.
        let ready = unsafe { libc::poll(&mut fd, 1, millis) };
        if ready > 0 {
            return Ok((fd.revents & closed) != 0);
        }
        if ready == 0 {
            return Ok(false);
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

/// Windows pairs this with the author's job object (see `windows::spawn`), so
/// the socket only needs to say whether it is broken: request no events and read
/// the hangup flags.
#[cfg(windows)]
fn peer_gone(socket: &Stream, timeout: Duration) -> io::Result<bool> {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{
        POLLERR, POLLHUP, POLLNVAL, WSAEINTR, WSAGetLastError, WSAPOLLFD, WSAPoll,
    };
    let mut fd = WSAPOLLFD {
        fd: socket.as_raw_socket() as _,
        events: 0,
        revents: 0,
    };
    let millis = i32::try_from(timeout.as_millis()).unwrap_or(i32::MAX);
    loop {
        // SAFETY: `fd` is one valid WSAPOLLFD for this call, and the socket stays
        // open for the stream's lifetime.
        let ready = unsafe { WSAPoll(&mut fd, 1, millis) };
        if ready > 0 {
            return Ok((fd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0);
        }
        if ready == 0 {
            return Ok(false);
        }
        // SAFETY: a failed Winsock call is reported by this thread's own last
        // error; read it at once, as `windows::error` does.
        let error = unsafe { WSAGetLastError() };
        if error != WSAEINTR {
            return Err(io::Error::from_raw_os_error(error));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::io::{Read, Write};

    #[test]
    fn sees_the_author_close_its_end() {
        let (worker, author) = crate::wire_min::transport::pair().expect("socket pair");
        let mut watcher = watch(&worker).expect("watch");
        let cancel = watcher.cancel_flag();
        assert!(!watcher.lost());
        drop(author);
        assert!(watcher.reported(), "a closed peer was not noticed");
        assert!(
            cancel.load(Ordering::SeqCst),
            "a job scope was not cancelled"
        );
    }

    #[cfg(unix)]
    #[test]
    fn sees_a_write_half_close() {
        let (worker, author) = crate::wire_min::transport::pair().expect("socket pair");
        let mut watcher = watch(&worker).expect("watch");
        author
            .shutdown(std::net::Shutdown::Write)
            .expect("half-close");
        assert!(watcher.reported(), "a write half-close was not noticed");
    }

    /// The reviewed bug: the author's end is closed, but its last command is still
    /// unread, so a peek sees the command and never the end of file behind it.
    #[cfg(unix)]
    #[test]
    fn sees_a_close_behind_queued_commands() {
        let (mut worker, mut author) = crate::wire_min::transport::pair().expect("socket pair");
        author.write_all(b"Reserve").expect("queued command");
        let mut watcher = watch(&worker).expect("watch");
        // The command is in the queue, its writer is not gone yet.
        assert!(!peer_gone(&worker, Duration::ZERO).expect("probe"));
        drop(author);
        assert!(
            watcher.reported(),
            "a close behind a queued command was not noticed"
        );
        // The probe read nothing: the command is still there for the worker.
        let mut bytes = [0u8; 7];
        worker
            .read_exact(&mut bytes)
            .expect("the watcher consumed the command");
        assert_eq!(&bytes, b"Reserve");
    }

    #[cfg(unix)]
    #[test]
    fn sees_a_half_close_behind_queued_commands() {
        let (mut worker, mut author) = crate::wire_min::transport::pair().expect("socket pair");
        author.write_all(b"Reserve").expect("queued command");
        let mut watcher = watch(&worker).expect("watch");
        author
            .shutdown(std::net::Shutdown::Write)
            .expect("half-close");
        assert!(
            watcher.reported(),
            "a half-close behind a queued command was not noticed"
        );
        let mut bytes = [0u8; 7];
        worker
            .read_exact(&mut bytes)
            .expect("the watcher consumed the command");
        assert_eq!(&bytes, b"Reserve");
    }

    /// The other direction: queued commands alone are not a loss, and the probe
    /// leaves them where the worker's reader expects them.
    #[cfg(unix)]
    #[test]
    fn queued_commands_are_not_a_loss() {
        let (mut worker, mut author) = crate::wire_min::transport::pair().expect("socket pair");
        let mut watcher = watch(&worker).expect("watch");
        author.write_all(b"Reserve").expect("queued command");
        assert!(
            !peer_gone(&worker, Duration::ZERO).expect("probe"),
            "a queued command was mistaken for end-of-file"
        );
        // Join the probe: after this no observation of this socket can happen.
        watcher.stop();
        assert!(!watcher.lost(), "a queued command was mistaken for a loss");
        let mut bytes = [0u8; 7];
        worker
            .read_exact(&mut bytes)
            .expect("the watcher consumed the command");
        assert_eq!(&bytes, b"Reserve");
    }

    /// A stop is an intentional shutdown: nothing is reported, and the joined
    /// probe cannot report later. No delay is involved, so the claim is a
    /// property of the code, not of a clock.
    #[test]
    fn a_stopped_watch_stays_quiet() {
        let (worker, author) = crate::wire_min::transport::pair().expect("socket pair");
        let mut watcher = watch(&worker).expect("watch");
        watcher.stop();
        assert!(!watcher.lost());
        drop(author);
        assert!(!watcher.lost(), "a stopped watch reported a close");
    }
}
