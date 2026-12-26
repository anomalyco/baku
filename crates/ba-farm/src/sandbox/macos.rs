//! Direct macOS process runner for `ba-daemon --render-child`.
//!
//! Spawns the render child directly in its own process group (`process_group(0)`)
//! with per-job scratch directories under `<output>`. No `sandbox-exec`,
//! Seatbelt profiles, or `RLIMIT_*` caps.

use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, ensure};

use super::{Device, configure_common_env, create_job_dirs, validate_inputs};

pub(super) fn available(device: Device) -> bool {
    matches!(device, Device::Cpu | Device::Metal)
}

pub fn command(
    exe: &Path,
    lib: &Path,
    scene: &Path,
    output: &Path,
    device: Device,
    archives: bool,
) -> Result<Command> {
    let (exe, lib, scene, output) = validate_inputs(exe, lib, scene, output)?;
    ensure!(available(device), "device {} is not available on macOS", device.backend());
    if !output.exists() {
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&output)
            .with_context(|| format!("creating output dir {}", output.display()))?;
    }
    create_job_dirs(&output)?;

    let mut cmd = Command::new(&exe);
    cmd.arg("--render-child")
        .current_dir(&output)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    configure_common_env(&mut cmd, &lib, &scene, &output, &output, device);
    cmd.env("CFFIXED_USER_HOME", output.join("home"));
    if !archives {
        cmd.env("CYCLES_METAL_DISABLE_BINARY_ARCHIVES", "1");
    }
    Ok(cmd)
}

pub fn child_paths() -> Result<(PathBuf, PathBuf)> {
    super::child_paths()
}
