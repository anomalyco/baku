//! File authority for native Code Mode commands. Capture the script's
//! roots on the actor thread; direct invocations use the caller's filesystem.
use crate::file_rollback;
use ba_protocol::{CommandError, ErrorCode};
use std::path::{Path, PathBuf};

fn invalid(message: impl ToString) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message.to_string())
        .with_hint("In a script, pass root and keep outputs inside it. Module paths are read-only.")
}

pub(super) struct Files {
    #[cfg(feature = "script")]
    pub(super) roots: Option<std::sync::Arc<super::script_fs::Roots>>,
}

impl Files {
    pub(super) fn current() -> Self {
        Self {
            #[cfg(feature = "script")]
            roots: super::script::active_file_roots(),
        }
    }
    /// Traditional exporters and D.libraries.catalog also accept an
    /// explicit destination without script.run filesystem bindings.
    /// When a root is supplied, resolve before reading or staging.
    pub(super) fn export() -> Self {
        Self {
            #[cfg(feature = "script")]
            roots: super::script::active_file_roots()
                .filter(|roots| roots.root.is_some() || !roots.modules.is_empty()),
        }
    }

    pub(super) fn path(&self, path: &Path, write: bool) -> Result<PathBuf, CommandError> {
        #[cfg(feature = "script")]
        if let Some(roots) = &self.roots {
            let raw = path.to_str().ok_or_else(|| invalid("invalid path"))?;
            let full = roots.resolve("command", raw, write).map_err(invalid)?;
            if !write {
                return Ok(full);
            }
            // A dangling link is invisible to canonicalize. Resolve its leaf
            // explicitly and run root/store policy against the actual target.
            let target = file_rollback::resolve_link(&full).map_err(invalid)?;
            let target = roots
                .resolve(
                    "command",
                    target
                        .to_str()
                        .ok_or_else(|| invalid("invalid link target"))?,
                    true,
                )
                .map_err(invalid)?;
            roots.check_cache_dir(raw, &full)?;
            roots.check_cache_dir(raw, &target)?;
            return Ok(target);
        }
        let absolute = std::path::absolute(path).map_err(invalid)?;
        if write {
            file_rollback::resolve_link(&absolute).map_err(invalid)
        } else {
            Ok(absolute)
        }
    }
    pub(super) fn read(&self, path: &Path) -> anyhow::Result<Vec<u8>> {
        #[cfg(feature = "script")]
        if let Some(roots) = &self.roots {
            return roots
                .read_bytes(
                    path.to_str()
                        .ok_or_else(|| anyhow::anyhow!("invalid path"))?,
                    0,
                    None,
                    u64::MAX,
                    u64::MAX,
                )
                .map_err(|e| anyhow::anyhow!("{}", e.message));
        }
        Ok(std::fs::read(path)?)
    }

    pub(super) fn destination(&self, path: &Path) -> Result<PathBuf, CommandError> {
        let dest = self.path(path, true)?;
        if dest.exists() && !dest.is_file() {
            return Err(invalid(format!("{} is not a regular file", dest.display())));
        }
        if file_rollback::file_identity(&dest).is_some_and(|(_, _, n)| n > 1) {
            return Err(invalid("destination has multiple hard links"));
        }
        Ok(dest)
    }
}
