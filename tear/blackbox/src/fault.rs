//! Wrapper-binary fault injector for negative verification of black-box tests.
//!
//! Creates a temporary `bin/` directory wrapping `ba` and/or `ba-daemon` with a
//! POSIX shell shim (e.g. to corrupt an output file, flip an exit code, or drop
//! a command) so tests can prove they actually fail against a regressed binary.

use crate::env::Bins;
use anyhow::Result;
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

/// Temporary directory containing wrapped `ba` and `ba-daemon` executables.
pub struct FaultBinDir {
    _dir: TempDir,
    pub bin_dir: PathBuf,
    pub bins: Bins,
}

impl FaultBinDir {
    /// Wrap `ba` with a custom `/bin/sh` script body (receiving `REAL_BA` and
    /// `REAL_DAEMON` as shell variables and `"$@"` as arguments), and symlink
    /// `ba-daemon` to the real binary (unless `daemon_script` is also supplied).
    #[cfg(unix)]
    pub fn new(
        base: &Bins,
        ba_script: Option<&str>,
        daemon_script: Option<&str>,
    ) -> Result<Self> {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir = tempfile::Builder::new()
            .prefix("bb-fault-")
            .tempdir_in(&base.tmp_base)?;
        let bin_dir = dir.path().join("bin");
        fs::create_dir_all(&bin_dir)?;
        if let Some(src_lib) = base.bin_dir.parent().map(|p| p.join("lib")).filter(|p| p.is_dir()) {
            let _ = symlink(src_lib, dir.path().join("lib"));
        }

        let write_shim = |dst: &Path, body: &str| -> Result<()> {
            let content = format!(
                "#!/bin/sh\nREAL_BA='{}'\nREAL_DAEMON='{}'\n{}\n",
                base.ba.display(),
                base.daemon.display(),
                body
            );
            fs::write(dst, content)?;
            fs::set_permissions(dst, fs::Permissions::from_mode(0o755))?;
            Ok(())
        };

        let ba_dst = bin_dir.join("ba");
        match ba_script {
            Some(s) => write_shim(&ba_dst, s)?,
            None => symlink(&base.ba, &ba_dst)?,
        }
        let mut bins = base.with_bin_dir(&bin_dir);
        if let Some(s) = daemon_script {
            let daemon_dst = bin_dir.join("ba-daemon-shim");
            write_shim(&daemon_dst, s)?;
            bins.daemon = daemon_dst;
        } else {
            bins.daemon = base.daemon.clone();
        }
        Ok(Self {
            _dir: dir,
            bin_dir,
            bins,
        })
    }
}
