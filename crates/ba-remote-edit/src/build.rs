//! Remote builds share one process-wide encoder slot, even across project
//! switches. Each project retains only its latest job, never a request queue.
use anyhow::{Result, anyhow, ensure};
use ba_edit::{Project, Source};
use ba_ui_rpc::binary::EditJob;
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Mutex},
    thread,
};
use tokio::sync::Semaphore;

static SLOT: Semaphore = Semaphore::const_new(1);
const REVOKED: &str = "build access revoked";

#[derive(Default, Clone)]
pub struct Builds(Arc<Mutex<Option<EditJob>>>);

impl Builds {
    pub fn status(&self) -> EditJob {
        self.0.lock().unwrap().clone().unwrap_or_else(|| EditJob {
            id: 0,
            revision: 0,
            state: 0,
            progress: 0,
            error: String::new(),
            hash: String::new(),
        })
    }

    pub fn start(
        &self,
        project: Project,
        expected_rev: u64,
        allowed: Arc<dyn Fn() -> bool + Send + Sync>,
    ) -> Result<EditJob> {
        ensure!(allowed(), "build access denied");
        // Serialize duplicate submissions with both launch and completion.
        let mut current = self.0.lock().unwrap();
        if let Some(active) = current.as_ref().filter(|job| job.state == 1) {
            if active.revision != expected_rev {
                anyhow::bail!("Busy");
            }
            return Ok(active.clone());
        }
        let Ok(slot) = SLOT.try_acquire() else {
            anyhow::bail!("Busy");
        };
        let id = current.as_ref().map_or(0, |job| job.id);
        let job = EditJob {
            id: id
                .checked_add(1)
                .ok_or_else(|| anyhow!("job id exhausted"))?,
            revision: expected_rev,
            state: 1,
            progress: 0,
            error: String::new(),
            hash: String::new(),
        };

        // Hold the status lock through launch so a fast worker cannot finish
        // before its job is visible. A launch failure keeps the prior result.
        let builds = self.clone();
        thread::Builder::new()
            .name("remote-edit-build".into())
            .spawn(move || {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    builds.render(&project, expected_rev, &*allowed)
                }))
                .unwrap_or(Err("build worker failed"));
                let mut current = builds.0.lock().unwrap();
                let job = current.as_mut().expect("job installed before worker runs");
                match result {
                    Ok(hash) => {
                        job.hash = hash;
                        job.progress = 1000;
                        job.state = 2;
                    }
                    Err(error) => {
                        job.error = error.into();
                        job.state = 3;
                    }
                }
                drop(slot);
            })
            .map_err(|_| anyhow!("cannot start build worker"))?;
        *current = Some(job.clone());
        Ok(job)
    }

    // Only fixed diagnostics cross the wire: native errors can contain host
    // paths, media metadata or entire lists of missing frames.
    fn render(
        &self,
        project: &Project,
        revision: u64,
        allowed: &dyn Fn() -> bool,
    ) -> Result<String, &'static str> {
        if !allowed() {
            return Err(REVOKED);
        }
        let timeline = project.inspect().map_err(|_| "cannot inspect project")?;
        if timeline.revision != revision {
            return Err("REV_CONFLICT: stale build revision");
        }
        if timeline.end() == 0 {
            return Err("empty cut");
        }
        // Bound raster work and the whole-cut PCM allocation before encoding.
        let [w, h] = timeline.canvas;
        if u64::from(w) * u64::from(h) > 4096 * 2160
            || timeline.end() > 60_000
            || timeline.samples().map_err(|_| "invalid duration")? > 48_000 * 60 * 10
        {
            return Err("cut exceeds remote build limits");
        }
        // Check the takes consumed by this cut, even on a warm frame store.
        for clip in &timeline.clips {
            let take = timeline.selected(&clip.shot).map_err(|_| "invalid take")?;
            if !matches!(
                take.source,
                Source::Reel { .. }
                    | Source::RasterReel { .. }
                    | Source::Image { .. }
                    | Source::Solid { .. }
                    | Source::Card { .. }
            ) {
                return Err("unsupported remote build source");
            }
        }
        drop(timeline);
        if !allowed() {
            return Err(REVOKED);
        }
        // ba-edit checks the revision both at snapshot and at publication.
        // It owns masters/current.json and the fixed <profile>.mp4 names.
        // Return the primary master's verified BLAKE3, never reopen or copy
        // the movie into an RPC buffer.
        let build = project
            .build_with_progress(Some(revision), |progress| {
                ensure!(allowed(), REVOKED);
                if let Some(job) = self.0.lock().unwrap().as_mut() {
                    job.progress = progress;
                }
                Ok(())
            })
            .map_err(|error| {
                let message = error
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| error.downcast_ref::<&str>().copied());
                match message {
                    Some(REVOKED) => REVOKED,
                    Some(s) if s.starts_with("REV_CONFLICT:") => "REV_CONFLICT: superseded build",
                    _ => "master build failed",
                }
            })?;
        let movie = build.movies.first().ok_or("missing master")?;
        let hash = blake3::Hash::from_hex(&movie.blake3).map_err(|_| "invalid master hash")?;
        Ok(hash.to_hex().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn cut(source: Value) -> Result<ba_edit::Timeline> {
        Ok(serde_json::from_value(json!({
            "schema":"baku.edit/1", "rate":[24,1], "canvas":[160,90],
            "profiles":["sdr","web"],
            "shots":{"shot":{"pick":"a","takes":{"a":{"available":[0,24],"source":source}}}},
            "clips":[{"id":"a","shot":"shot","at":[0,24]}]
        }))?)
    }

    #[test]
    fn active_build_rejects_a_different_revision() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let project = Project::open(dir.path())?;
        let builds = Builds::default();
        let running = EditJob {
            id: 1,
            revision: 7,
            state: 1,
            ..builds.status()
        };
        *builds.0.lock().unwrap() = Some(running.clone());
        let error = builds.start(project, 8, Arc::new(|| true)).unwrap_err();
        assert_eq!(error.to_string(), "Busy");
        assert_eq!(builds.status(), running);
        Ok(())
    }

    // Tests that acquire the process-wide encoder slot must not race each other.
    static SLOT_TEST: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[tokio::test]
    async fn another_project_holding_the_encoder_returns_busy() -> Result<()> {
        let _serial = SLOT_TEST.lock().await;
        let _other_project = SLOT.acquire().await?;
        let dir = tempfile::tempdir()?;
        let project = Project::open(dir.path())?;
        let builds = Builds::default();
        let error = builds.start(project, 0, Arc::new(|| true)).unwrap_err();
        assert_eq!(error.to_string(), "Busy");
        assert_eq!(builds.status().state, 0);
        Ok(())
    }

    #[tokio::test]
    async fn racing_starts_share_the_running_job() -> Result<()> {
        use std::sync::{
            Barrier,
            atomic::{AtomicUsize, Ordering},
            mpsc,
        };

        let _serial = SLOT_TEST.lock().await;
        let dir = tempfile::tempdir()?;
        let project = Project::open(dir.path())?;
        let builds = Builds::default();
        let (release, wait) = mpsc::channel::<()>();
        let wait = Mutex::new(wait);
        let callers = Barrier::new(2);
        let calls = AtomicUsize::new(0);
        let allowed = Arc::new(move || {
            if calls.fetch_add(1, Ordering::Relaxed) < 2 {
                callers.wait();
                true
            } else {
                // Hold the worker until both callers have their replies.
                let _ = wait.lock().unwrap().recv();
                false
            }
        });
        let start = || builds.start(project.clone(), 0, allowed.clone());
        let (a, b) = thread::scope(|scope| {
            let other = scope.spawn(start);
            (start(), other.join().unwrap())
        });
        drop(release);
        let _finished = SLOT.acquire().await?;
        let (a, b) = (a?, b?);
        assert_eq!((a.id, a.state), (1, 1));
        assert_eq!((b.id, b.state), (1, 1));
        assert_eq!(builds.status().error, REVOKED);
        Ok(())
    }

    #[test]
    fn scene_take_is_refused_before_codec_or_frame_lookup() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let project = Project::open(dir.path())?;
        project.init(cut(json!({"kind":"scene", "frozen":{
            "scene":"a".repeat(64), "renderer":"b".repeat(64), "size":[160,90]
        }}))?)?;
        assert_eq!(
            Builds::default().render(&project, 0, &|| true),
            Err("unsupported remote build source")
        );
        assert!(!dir.path().join("masters").exists());
        Ok(())
    }

    #[test]
    #[ignore = "requires the bundled FFmpeg SDK"]
    fn revoke_at_publication_after_live_profile_progress() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let project = Project::open(dir.path())?;
        project.init(cut(json!({"kind":"solid", "rgb":[100,60,20]}))?)?;
        let builds = Builds::default();
        let mut running = builds.status();
        running.state = 1;
        *builds.0.lock().unwrap() = Some(running);
        let seen = std::cell::RefCell::new(Vec::new());
        let result = builds.render(&project, 0, &|| {
            let progress = builds.status().progress;
            seen.borrow_mut().push(progress);
            progress < 900
        });
        assert_eq!(result, Err(REVOKED));
        let seen = seen.into_inner();
        assert!(seen.is_sorted());
        assert!(seen.iter().any(|p| (250..550).contains(p)));
        assert!(seen.iter().any(|p| (550..850).contains(p)));
        assert!(!dir.path().join("masters/current.json").exists());
        Ok(())
    }

    #[test]
    fn preflight_rejects_stale_or_revoked_work_before_publication() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let project = Project::open(dir.path())?;
        let revision = project.init(ba_edit::Timeline::default())?.revision;
        let builds = Builds::default();
        assert!(
            builds
                .start(project.clone(), revision, Arc::new(|| false))
                .is_err()
        );
        assert_eq!(builds.status().state, 0);
        assert_eq!(
            builds.render(&project, revision, &|| false),
            Err("build access revoked")
        );
        assert_eq!(
            builds.render(&project, revision + 1, &|| true),
            Err("REV_CONFLICT: stale build revision")
        );
        assert_eq!(
            builds.render(&project, revision, &|| true),
            Err("empty cut")
        );
        assert!(!dir.path().join("masters/current.json").exists());
        Ok(())
    }
}
