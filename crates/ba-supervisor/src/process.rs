//! The supervisors' per-session serialization lock, and what a process holds open.

use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

/// An exclusive, advisory flock on a lock file. Dropping releases the lock.
#[derive(Debug)]
pub struct FileLock {
    file: std::fs::File,
}

impl FileLock {
    /// Acquire an exclusive lock, blocking until any competing supervisor
    /// process (another CLI invocation) finishes starting/stopping the session.
    pub fn acquire(path: &Path) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(path)?;
        let fd = file.as_raw_fd();
        loop {
            let rc = unsafe { libc::flock(fd, libc::LOCK_EX) };
            if rc == 0 {
                break;
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err);
        }
        Ok(Self { file })
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let fd = self.file.as_raw_fd();
        unsafe {
            libc::flock(fd, libc::LOCK_UN);
        }
    }
}

/// The GPU devices `pid` has open, as the operating system reports them.
///
/// Linux: the `/dev/nvidia*` and `/dev/dri/*` device nodes among `/proc/<pid>/fd`'s links.
/// A `/proc` that cannot be read is an error, never an empty answer: "no devices" has to mean
/// the process was observed and holds none.
///
/// macOS: the `IOGPUDeviceUserClient` instances whose `IOUserClientCreator` names `pid`.
/// Opening a Metal device creates one for the process (whatever the GPU family, AGX on Apple
/// silicon), so a process that rendered on the GPU has one and a GPU-free process has none.
///
/// Each string is the observation itself (the device node on Linux, the `ioreg` line on
/// macOS), not a verdict about it.
pub fn gpu_devices_open(pid: u32) -> io::Result<Vec<String>> {
    #[cfg(target_os = "linux")]
    {
        let mut open = Vec::new();
        for entry in std::fs::read_dir(format!("/proc/{pid}/fd"))? {
            // An fd can close between the listing and readlink: skip that one, not the answer.
            let Ok(target) = entry.and_then(|e| std::fs::read_link(e.path())) else {
                continue;
            };
            let path = target.to_string_lossy();
            if path.starts_with("/dev/nvidia") || path.starts_with("/dev/dri/") {
                open.push(path.into_owned());
            }
        }
        Ok(open)
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("ioreg")
            .args(["-r", "-c", "IOGPUDeviceUserClient", "-l", "-w0"])
            .output()?;
        if !out.status.success() {
            return Err(io::Error::other(format!(
                "ioreg -r -c IOGPUDeviceUserClient failed: {}",
                out.status
            )));
        }
        let creator = format!("\"IOUserClientCreator\" = \"pid {pid},");
        Ok(String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter(|line| line.contains(&creator))
            .map(|line| line.trim().to_string())
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// This process opens no GPU device: its answer is an empty list, not an error.
    ///
    /// The positive half (opening the GPU shows up) is covered by the daemon-side test
    /// `crates/ba-daemon/tests/gpu_free_render.rs` in reverse: it runs a real GPU-free daemon
    /// and requires this observation to stay empty, including after Cycles CPU renders.
    #[test]
    fn a_process_without_a_gpu_has_no_devices_open() {
        let devices =
            gpu_devices_open(std::process::id()).expect("observe this process's GPU devices");
        assert!(
            devices.is_empty(),
            "the test process opened GPU devices: {devices:?}"
        );
    }
}
