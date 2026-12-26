//! Direct Linux process runner for `ba-daemon --render-child`.
//!
//! Spawns the render child directly in its own process group (`process_group(0)`)
//! with `PR_SET_PDEATHSIG(SIGKILL)` and per-job scratch directories under
//! `<job>/jobs`. No `bwrap`, `seccomp`, `Landlock`, or `RLIMIT_*` caps.

use std::fs;
use std::io;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, ensure};
use ba_protocol::platform::nvidia_cards;

use super::{Device, FRAME_FILE, configure_common_env, create_job_dirs, validate_inputs};

pub(super) fn available(device: Device) -> bool {
    match device {
        Device::Cpu => true,
        Device::Optix | Device::Cuda => !nvidia_cards(Path::new("/dev")).is_empty(),
        _ => false,
    }
}

pub(super) fn command(
    exe: &Path,
    lib: &Path,
    scene: &Path,
    output: &Path,
    device: Device,
) -> Result<Command> {
    let (exe, lib, scene, output) = validate_inputs(exe, lib, scene, output)?;
    ensure!(available(device), "device {} is not available on this host", device.backend());
    let job = output.parent().context("output directory has no parent")?;
    let jobs = job.join("jobs");
    create_job_dirs(&jobs)?;
    if !output.exists() {
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&output)
            .with_context(|| format!("creating output dir {}", output.display()))?;
    }
    let frame = output.join(FRAME_FILE);
    fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&frame)
        .with_context(|| format!("creating {}", frame.display()))?;

    let mut libraries = vec![lib.clone(), lib.join("lib")];
    if device != Device::Cpu {
        libraries.push(PathBuf::from("/usr/local/nvidia/lib64"));
        libraries.push(PathBuf::from("/usr/local/nvidia/lib"));
    }
    if let Some(existing) = std::env::var_os("LD_LIBRARY_PATH") {
        libraries.extend(std::env::split_paths(&existing));
    }

    let mut cmd = Command::new(&exe);
    cmd.arg("--render-child")
        .current_dir(&output)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .process_group(0);
    configure_common_env(&mut cmd, &lib, &scene, &output, &jobs, device);
    cmd.env("LD_LIBRARY_PATH", std::env::join_paths(libraries)?);
    if device != Device::Cpu {
        cmd.env("OPTIX_CACHE_PATH", jobs.join("cache/optix"))
            .env("CUDA_CACHE_PATH", jobs.join("cache/cuda"));
    }

    // SAFETY: `getpid` and `prctl(PR_SET_PDEATHSIG)` are async-signal-safe and
    // perform no allocation or locking.
    let parent_pid = unsafe { libc::getpid() };
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(io::Error::last_os_error());
            }
            if libc::getppid() != parent_pid {
                libc::_exit(128 + libc::SIGKILL);
            }
            Ok(())
        });
    }
    Ok(cmd)
}

/// The kernel may report every host PCI bus. Profile only openable cards,
/// preserving multiplicity without disclosing the bus, minor or UUID.
pub fn nvidia_models() -> Result<Vec<String>> {
    models(
        Path::new("/proc/driver/nvidia/gpus"),
        &nvidia_cards(Path::new("/dev")),
    )
}

fn models(gpus: &Path, cards: &[u32]) -> Result<Vec<String>> {
    ensure!(!cards.is_empty(), "no accessible NVIDIA GPU");
    let mut models = std::collections::BTreeMap::new();
    for entry in fs::read_dir(gpus)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let Ok(info) = fs::read_to_string(entry.path().join("information")) else {
            continue;
        };
        let mut fields = info.lines().filter_map(|l| l.strip_prefix("Device Minor:"));
        let Some(field) = fields.next().map(str::trim) else {
            continue;
        };
        let Ok(minor) = field.parse::<u32>() else {
            continue;
        };
        if !cards.contains(&minor) {
            continue;
        }
        ensure!(
            field == minor.to_string() && fields.next().is_none(),
            "invalid NVIDIA minor"
        );
        let model = info
            .lines()
            .find(|l| l.starts_with("Model:"))
            .context("unknown NVIDIA device")?;
        ensure!(
            models.insert(minor, model.to_owned()).is_none(),
            "duplicate NVIDIA minor"
        );
    }
    ensure!(
        models.len() == cards.len(),
        "missing NVIDIA card information"
    );
    let mut names: Vec<_> = models.into_values().collect();
    names.sort();
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::ffi::OsStr;
    use std::os::unix::fs::PermissionsExt;

    fn fake_runtime(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
        let exe = root.join("ba-daemon");
        fs::write(&exe, b"#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        let lib = root.join("cycles");
        fs::create_dir_all(lib.join("colormanagement")).unwrap();
        let worker = lib.join("ba-cycles-worker");
        fs::write(&worker, b"#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(lib.join("colormanagement/config.ocio"), b"ocio_profile_version: 2\n").unwrap();
        let scene = root.join("scene.blend");
        fs::write(&scene, b"BLENDER").unwrap();
        (exe, lib, scene)
    }

    #[test]
    fn builds_direct_command_with_job_dirs_and_backtrace() {
        let dir = tempfile::tempdir().unwrap();
        let (exe, lib, scene) = fake_runtime(dir.path());
        let out = dir.path().join("out");
        let cmd = command(&exe, &lib, &scene, &out, Device::Cpu).unwrap();
        assert_eq!(cmd.get_program(), exe.as_os_str());
        assert_eq!(cmd.get_args().collect::<Vec<_>>(), vec![OsStr::new("--render-child")]);
        assert_eq!(cmd.get_current_dir(), Some(out.as_path()));
        assert!(out.join(FRAME_FILE).is_file());
        assert!(dir.path().join("jobs/tmp").is_dir());
        assert!(dir.path().join("jobs/cache").is_dir());
        let envs: HashMap<_, _> = cmd.get_envs().collect();
        assert_eq!(envs.get(OsStr::new("BA_RENDER_INPUT")), Some(&Some(scene.as_os_str())));
        assert_eq!(envs.get(OsStr::new("BA_RENDER_OUTPUT")), Some(&Some(out.as_os_str())));
        assert!(envs.get(OsStr::new("RUST_BACKTRACE")).and_then(|v| *v).is_some());
        assert_eq!(envs.get(OsStr::new("CUDA_VISIBLE_DEVICES")), Some(&Some(OsStr::new(""))));
        assert_eq!(envs.get(OsStr::new("BAKU_JOIN_TOKEN")), Some(&None));
        assert_eq!(envs.get(OsStr::new("BAKU_TOKEN")), Some(&None));
    }

    #[test]
    fn process_group_kill_reaps_child_and_grandchild() {
        let dir = tempfile::tempdir().unwrap();
        let (exe, lib, scene) = fake_runtime(dir.path());
        let marker = dir.path().join("grandchild.pid");
        fs::write(
            &exe,
            format!("#!/bin/sh\nsleep 60 &\necho $! > '{}'\nwait\n", marker.display()),
        )
        .unwrap();
        let out = dir.path().join("out");
        let mut child = command(&exe, &lib, &scene, &out, Device::Cpu)
            .unwrap()
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let gpid: libc::pid_t = loop {
            if let Ok(text) = fs::read_to_string(&marker)
                && let Ok(pid) = text.trim().parse::<libc::pid_t>()
            {
                break pid;
            }
            assert!(std::time::Instant::now() < deadline, "grandchild did not start");
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        let pgid = child.id() as libc::pid_t;
        // SAFETY: `pgid` is the unreaped child's own process group.
        unsafe {
            assert_eq!(libc::kill(-pgid, libc::SIGKILL), 0);
        }
        let _ = child.wait().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            // SAFETY: signal 0 only probes existence.
            let rc = unsafe { libc::kill(gpid, 0) };
            if rc != 0 && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                break;
            }
            assert!(std::time::Instant::now() < deadline, "grandchild {gpid} survived");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    #[test]
    fn parses_nvidia_models_for_openable_minors() {
        let dir = tempfile::tempdir().unwrap();
        let g0 = dir.path().join("0000:01:00.0");
        let g1 = dir.path().join("0000:02:00.0");
        fs::create_dir(&g0).unwrap();
        fs::create_dir(&g1).unwrap();
        fs::write(g0.join("information"), "Model:\t\t NVIDIA RTX 5090\nDevice Minor:\t 0\n").unwrap();
        fs::write(g1.join("information"), "Model:\t\t NVIDIA RTX 3050\nDevice Minor:\t 3\n").unwrap();
        assert_eq!(models(dir.path(), &[3]).unwrap(), vec!["Model:\t\t NVIDIA RTX 3050"]);
        assert_eq!(
            models(dir.path(), &[0, 3]).unwrap(),
            vec!["Model:\t\t NVIDIA RTX 3050", "Model:\t\t NVIDIA RTX 5090"]
        );
    }
}
