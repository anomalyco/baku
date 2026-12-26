//! Direct Windows process runner for `ba-daemon --render-child`.
//!
//! Spawns the render child directly inside a kill-on-close Windows Job Object
//! (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) so cancel, timeout, or broker exit
//! terminates the entire child process tree cleanly. No AppContainer, DACL/SID
//! rewriting, DLL copying, private desktop, or memory/CPU caps.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::mem::size_of;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::ptr;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context, Result, bail, ensure};
use windows_sys::Win32::Foundation as f;
use windows_sys::Win32::System::JobObjects as jobapi;
use windows_sys::Win32::System::Threading as thr;

use super::{Device, FRAME_FILE, configure_common_env, create_job_dirs, validate_inputs};

pub fn available(device: Device) -> bool {
    matches!(
        device,
        Device::Cpu | Device::Optix | Device::Cuda | Device::Hip | Device::Oneapi
    )
}

/// No runtime DLL tree is copied per job anymore.
pub fn runtime_bytes(_lib: &Path) -> Result<u64> {
    Ok(0)
}

pub fn child_paths() -> Result<(PathBuf, PathBuf)> {
    super::child_paths()
}

pub fn open_frame(output: &Path) -> Result<(File, u64)> {
    let path = output.join(FRAME_FILE);
    let meta = fs::symlink_metadata(&path)
        .with_context(|| format!("inspecting {}", path.display()))?;
    if !meta.file_type().is_file() {
        bail!("{FRAME_FILE} is not a regular file");
    }
    let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
    let size = file.metadata().context("inspecting frame handle")?.len();
    Ok((file, size))
}

struct JobHandle(f::HANDLE);

// SAFETY: Windows Job Object handles are kernel-synchronized and safe to move
// across threads when uniquely owned.
unsafe impl Send for JobHandle {}

impl Drop for JobHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: owned live Job Object handle.
            unsafe {
                let _ = jobapi::TerminateJobObject(self.0, 1);
                let _ = f::CloseHandle(self.0);
            }
        }
    }
}

fn create_kill_on_close_job() -> Result<JobHandle> {
    // SAFETY: null security attributes and null name create an anonymous job.
    let raw = unsafe { jobapi::CreateJobObjectW(ptr::null(), ptr::null()) };
    if raw.is_null() {
        return Err(io::Error::last_os_error()).context("CreateJobObjectW");
    }
    let job = JobHandle(raw);
    let mut info: jobapi::JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
    info.BasicLimitInformation.LimitFlags = jobapi::JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    // SAFETY: `info` matches `JobObjectExtendedLimitInformation` and its size.
    let ok = unsafe {
        jobapi::SetInformationJobObject(
            job.0,
            jobapi::JobObjectExtendedLimitInformation,
            (&raw const info).cast(),
            size_of::<jobapi::JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error()).context("SetInformationJobObject");
    }
    Ok(job)
}

/// One render child owned by a kill-on-close Windows Job Object.
pub struct Job {
    job: JobHandle,
    child: Child,
    exit_code: Option<u32>,
    stderr_buf: Arc<Mutex<Vec<u8>>>,
    stderr_thread: Option<JoinHandle<()>>,
}

impl Job {
    pub fn spawn(
        exe: &Path,
        lib: &Path,
        scene: &Path,
        output: &Path,
        device: Device,
    ) -> Result<Self> {
        Self::spawn_with_ext_dirs(exe, lib, scene, output, device, &[])
    }

    pub fn spawn_with_ext_dirs(
        exe: &Path,
        lib: &Path,
        scene: &Path,
        output: &Path,
        device: Device,
        ext_dirs: &[std::path::PathBuf],
    ) -> Result<Self> {
        let (exe, lib, scene, output) = validate_inputs(exe, lib, scene, output)?;
        ensure!(available(device), "device {} is not available on Windows", device.backend());
        fs::create_dir_all(&output)
            .with_context(|| format!("creating output dir {}", output.display()))?;
        let jobs = output
            .parent()
            .map(|p| p.join("jobs"))
            .unwrap_or_else(|| output.join("jobs"));
        create_job_dirs(&jobs)?;

        let job = create_kill_on_close_job()?;
        let mut cmd = Command::new(&exe);
        cmd.arg("--render-child")
            .current_dir(&output)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .creation_flags(thr::CREATE_NO_WINDOW);
        configure_common_env(&mut cmd, &lib, &scene, &output, &jobs, device);
        super::prepend_ext_dirs(&mut cmd, ext_dirs);

        let mut child = cmd.spawn().context("spawning render child")?;
        // SAFETY: `job.0` and `child`'s process handle are both live.
        let assigned = unsafe {
            jobapi::AssignProcessToJobObject(job.0, child.as_raw_handle() as f::HANDLE)
        };
        if assigned == 0 {
            let err = io::Error::last_os_error();
            let _ = child.kill();
            let _ = child.wait();
            return Err(err).context("AssignProcessToJobObject");
        }

        let stderr_buf = Arc::new(Mutex::new(Vec::new()));
        let stderr_thread = child.stderr.take().map(|mut pipe| {
            let retained = Arc::clone(&stderr_buf);
            std::thread::spawn(move || {
                let mut chunk = [0u8; 8192];
                loop {
                    match pipe.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            retained
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .extend_from_slice(&chunk[..n]);
                        }
                    }
                }
            })
        });

        Ok(Self {
            job,
            child,
            exit_code: None,
            stderr_buf,
            stderr_thread,
        })
    }

    pub fn id(&self) -> u32 {
        self.child.id()
    }

    pub fn start(&mut self, frame: &[u8]) -> Result<()> {
        let mut stdin = self.child.stdin.take().context("render child stdin already closed")?;
        stdin.write_all(frame).context("writing render task frame")?;
        stdin.flush().context("flushing render task frame")?;
        Ok(())
    }

    pub fn exit_code(&self) -> Option<u32> {
        self.exit_code
    }

    pub fn try_wait(&mut self) -> Result<Option<bool>> {
        match self.child.try_wait().context("polling render child")? {
            Some(status) => {
                self.exit_code = status.code().map(|c| c as u32);
                Ok(Some(status.success()))
            }
            None => Ok(None),
        }
    }

    pub fn stderr(&mut self) -> Vec<u8> {
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
        self.stderr_buf
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn kill(&mut self) -> Result<()> {
        // SAFETY: `self.job.0` is a live owned Job Object handle.
        unsafe {
            let _ = jobapi::TerminateJobObject(self.job.0, 1);
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        Ok(())
    }
}
