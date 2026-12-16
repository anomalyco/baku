//! Background-farm residency: a farm child may take a free lifetime permit, but it never asks a
//! user session to park.
//!
//! Ordinary admission queues, asks the oldest idle holder to park and reports a decline. A farm
//! child is disposable and must not force an interactive document to checkpoint, so
//! [`Permit::try_acquire_idle_capacity`] takes only a permit that is already free. It is
//! nonblocking beyond the allocation lock and writes no park request.

use super::{
    CAPACITY, MAX_GPU_SESSIONS_CEILING, Permit, next_epoch, permit_from_file, prepare_dir,
    residency_dir, slot_lock_path, try_lock_path, with_alloc,
};
use std::path::Path;

impl Permit {
    /// Snapshot for farm credit only. Launch must still acquire a permit.
    pub fn has_idle_capacity(limit: usize, prefix: &Path) -> Result<bool, String> {
        if limit == 0 || limit > MAX_GPU_SESSIONS_CEILING {
            return Ok(false);
        }
        let dir = residency_dir(prefix);
        prepare_dir(&dir)?;
        with_alloc(&dir, || {
            for slot in 1..=limit {
                if try_lock_path(&slot_lock_path(&dir, slot))?.is_some() {
                    return Ok(true);
                }
            }
            Ok(false)
        })
    }

    /// Take one of at most `limit` residency permits only if one is free right now. `Ok(None)`
    /// means every permit is held: the caller drops its disposable child or declines farm work,
    /// and no user session is asked to park.
    ///
    /// The whole check runs under the residency allocation lock, so two farm children cannot
    /// claim the same slot, and no park request or wake signal is written.
    pub fn try_acquire_idle_capacity(limit: usize, prefix: &Path) -> Result<Option<Self>, String> {
        if limit == 0 || limit > MAX_GPU_SESSIONS_CEILING {
            return Err(format!(
                "{CAPACITY}: GPU residency limit {limit} is outside 1..={MAX_GPU_SESSIONS_CEILING}"
            ));
        }
        let dir = residency_dir(prefix);
        prepare_dir(&dir)?;
        let epoch = next_epoch();
        with_alloc(&dir, || {
            for slot in 1..=limit {
                match try_lock_path(&slot_lock_path(&dir, slot))? {
                    Some(file) => return permit_from_file(&dir, slot, &epoch, file).map(Some),
                    None => continue,
                }
            }
            Ok(None)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A prefix in its own temporary directory, removed when the test ends.
    struct Prefix {
        dir: PathBuf,
        path: PathBuf,
    }

    impl Prefix {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "ba-farm-residency-{tag}-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            let path = dir.join("slot");
            Self { dir, path }
        }
    }

    impl std::ops::Deref for Prefix {
        type Target = Path;

        fn deref(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for Prefix {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn prefix(tag: &str) -> Prefix {
        Prefix::new(tag)
    }

    fn request_count(dir: &Path) -> usize {
        std::fs::read_dir(dir)
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .filter(|entry| entry.file_name().to_string_lossy().ends_with(".request"))
                    .count()
            })
            .unwrap_or(0)
    }

    #[test]
    fn idle_capacity_takes_a_free_permit() {
        let prefix = prefix("free");
        let first = Permit::try_acquire_idle_capacity(2, &prefix)
            .unwrap()
            .expect("slot 1");
        assert_eq!(first.index, 1);
        let second = Permit::try_acquire_idle_capacity(2, &prefix)
            .unwrap()
            .expect("slot 2");
        assert_eq!(second.index, 2);
        assert!(
            Permit::try_acquire_idle_capacity(2, &prefix)
                .unwrap()
                .is_none(),
            "both permits are held"
        );
        drop(second);
        let again = Permit::try_acquire_idle_capacity(2, &prefix)
            .unwrap()
            .expect("slot 2 is free again");
        assert_eq!(again.index, 2);
        drop((first, again));
    }

    /// Busy or idle-eligible holders are never asked to park: farm capacity is only what is
    /// already unused, and a refusal leaves no request behind.
    #[test]
    fn idle_capacity_never_asks_an_ordinary_session_to_park() {
        let prefix = prefix("nopark");
        let idle = Permit::acquire_with_prefix(2, &prefix).unwrap();
        let busy = Permit::acquire_with_prefix(2, &prefix).unwrap();
        idle.idle(true);
        let dir = residency_dir(&prefix);
        assert!(
            Permit::try_acquire_idle_capacity(2, &prefix)
                .unwrap()
                .is_none(),
            "no permit is free"
        );
        assert_eq!(request_count(&dir), 0, "no park request was written");
        assert!(!idle.requested() && !busy.requested());
        drop(idle);
        let farm = Permit::try_acquire_idle_capacity(2, &prefix)
            .unwrap()
            .expect("the freed permit is taken");
        assert_eq!(farm.index, 1);
        assert_eq!(request_count(&dir), 0);
        drop((busy, farm));
    }

    #[test]
    fn idle_capacity_rejects_limits_outside_the_protocol_range() {
        let prefix = prefix("limits");
        assert!(Permit::try_acquire_idle_capacity(0, &prefix).is_err());
        assert!(Permit::try_acquire_idle_capacity(MAX_GPU_SESSIONS_CEILING + 1, &prefix).is_err());
    }
}
