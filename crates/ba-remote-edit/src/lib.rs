//! Broker-owned edit capabilities. No scene actor, JSON bridge or peer paths.
//! Content is resolved at registration; a changed head invalidates the entire
//! index. An in-flight read owns one immutable revision for its lifetime.
mod audio;
mod build;
mod cache;
mod index;
mod media;

use anyhow::{Context, Result, ensure};
use ba_edit::{Op, Project};
use ba_ui_rpc::binary::*;
use bytes::Bytes;
pub use cache::{Cache, ClientSlots, Key, Slots};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::Semaphore;

type Allowed = Arc<dyn Fn() -> bool + Send + Sync>;
type Answer = (Response, Bytes);
type Files = HashMap<(String, String, i32), String>;

// Only sealed, content-addressed blobs can be served without reopening the
// source. A loose render can change even when length and mtime are identical.
fn loose(path: &str) -> bool {
    !path
        .strip_prefix("media/blobs/")
        .is_some_and(|hash| hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
}

struct Cut {
    stamp: SystemTime,
    head: blake3::Hash,
    discovery: index::Discovery,
    same_rev_update: bool,
    // Cache and pending keys must distinguish rescans, including late decodes.
    generation: u64,
    files: Files,
    view: EditView,
    poster: Vec<u8>,
}
struct Published {
    cut: Arc<Cut>,
    dirty: bool,
}
struct Binding {
    project: Project,
    published: Mutex<Published>,
    builds: build::Builds,
}

impl Binding {
    fn head(project: &Project) -> Result<blake3::Hash> {
        Ok(blake3::hash(
            &project.read_scoped("project.json", 16 << 20)?,
        ))
    }

    fn load(
        project: &Project,
        builds: &build::Builds,
        stamp: SystemTime,
        previous: Option<&Cut>,
    ) -> Result<Arc<Cut>> {
        let head = Self::head(project)?;
        let t = project.inspect()?;
        let index::Index {
            shots,
            files,
            discovery,
        } = index::index(project, &t)?;
        let clips = t
            .clips
            .iter()
            .map(|c| EditClip {
                id: c.id.clone(),
                shot: c.shot.clone(),
                start: c.at[0],
                end: c.at[1],
                source_in: c.source_in,
                ramp: c
                    .ramp
                    .iter()
                    .map(|&[record, source]| EditKnot { record, source })
                    .collect(),
            })
            .collect();
        let label = project
            .directory()
            .file_name()
            .context("missing label")?
            .to_string_lossy()
            .into_owned();
        let view = EditView {
            revision: t.revision,
            label,
            timeline: t.name.clone(),
            editable: false,
            fps_num: t.rate.num,
            fps_den: t.rate.den,
            total_frames: t.end(),
            width: t.canvas[0],
            height: t.canvas[1],
            clips,
            shots,
            stems: audio::stems(project, &t)?,
            job: builds.status(),
        };
        // Prove the full view fits the wire budget before publishing the card.
        Response::EditSnapshot {
            snapshot: Some(view.clone()),
        }
        .prefix(0, 0)?;
        let poster = view
            .clips
            .first()
            .and_then(|c| {
                let pick = &t.shots.get(&c.shot)?.pick;
                let path = files.get(&(c.shot.clone(), pick.clone(), c.source_in))?;
                let input = project.read_scoped(path, 64 << 20).ok()?;
                let (_, _, bytes) = media::transcode(&input, 192, 108, 2).ok()?;
                (bytes.len() <= 16384).then(|| bytes.to_vec())
            })
            .unwrap_or_default();
        // since_rev has no discovery token. Every client polling this revision
        // needs the new view, even if another client triggered the refresh.
        let same_rev_update = previous.is_some_and(|old| {
            old.view.revision == view.revision
                && (old.same_rev_update || old.head != head || old.discovery != discovery)
        });
        Ok(Arc::new(Cut {
            stamp,
            head,
            discovery,
            same_rev_update,
            generation: previous.map_or(0, |old| old.generation + 1),
            files,
            view,
            poster,
        }))
    }
    // A new take can only reference an existing registration or a complete
    // PNG range in this binding's index. The wire never contains source paths.
    fn source(&self, shot: &str, from: &str) -> Result<ba_edit::Take> {
        let cut = self.current(true)?;
        let t = self.project.inspect()?;
        if let Some(take) = t.shots.get(shot).and_then(|s| s.takes.get(from)) {
            return Ok(take.clone());
        }
        let take = cut
            .view
            .shots
            .iter()
            .find(|s| s.id == shot)
            .and_then(|s| s.takes.iter().find(|t| t.id == from && !t.registered))
            .context("unknown source take")?;
        ensure!(
            take.ranges.len() == 1 && i64::from(take.end) - i64::from(take.start) <= 512,
            "expected contiguous take"
        );
        let images = (take.start..take.end)
            .map(|n| {
                let path = cut
                    .files
                    .get(&(shot.to_owned(), from.to_owned(), n))
                    .context("missing frame")?;
                ensure!(path.ends_with(".png"), "expected PNG");
                Ok(path.clone())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ba_edit::Take {
            available: [take.start, take.end],
            source: ba_edit::Source::Png {
                images: ba_edit::PngImages::List(images),
                range: None,
            },
            scene: None,
            scene_hash: None,
            events: vec![],
        })
    }

    fn stamp(project: &Project) -> Result<SystemTime> {
        let m = std::fs::symlink_metadata(project.directory().join("project.json"))?;
        ensure!(m.is_file(), "invalid head");
        Ok(m.modified()?)
    }
    // Frame requests use the cheap stamp and explicit apply invalidation.
    // Metadata requests also detect restored timestamps and loose media.
    fn current(&self, metadata: bool) -> Result<Arc<Cut>> {
        let mut published = self.published.lock().unwrap();
        let cut = &published.cut;
        let stamp = Self::stamp(&self.project)?;
        if published.dirty
            || stamp != cut.stamp
            || metadata
                && (Self::head(&self.project)? != cut.head || cut.discovery.changed(&self.project))
        {
            published.cut = Self::load(&self.project, &self.builds, stamp, Some(cut))?;
            published.dirty = false;
        }
        Ok(published.cut.clone())
    }
}

pub struct Registry {
    projects: BTreeMap<String, Binding>,
    host: String,
    read_only: bool,
    cache: Mutex<Cache>,
    decode: Arc<Semaphore>,
    output: Arc<Semaphore>,
    speculation: Arc<Semaphore>,
    pending: Mutex<HashSet<Key>>,
    workers: OnceLock<rayon::ThreadPool>,
}
fn error(code: &str) -> Answer {
    (
        Response::Error {
            code: code.into(),
            message: code.into(),
            fix_hint: String::new(),
        },
        Bytes::new(),
    )
}
fn answer(r: Response) -> Answer {
    (r, Bytes::new())
}

impl Registry {
    pub fn open(roots: &[PathBuf], read_only: bool, host: String) -> Result<Arc<Self>> {
        ensure!(roots.len() <= 64, "too many projects");
        let mut projects = BTreeMap::new();
        for root in roots {
            let project = Project::open(root)?.for_remote()?;
            let stamp = Binding::stamp(&project)?;
            let builds = build::Builds::default();
            let published = Mutex::new(Published {
                cut: Binding::load(&project, &builds, stamp, None)?,
                dirty: false,
            });
            let mut h = blake3::Hasher::new_derive_key("baku.project-handle/1");
            h.update(host.as_bytes())
                .update(&[0])
                .update(project.directory().as_os_str().as_encoded_bytes());
            let id = h.finalize().to_hex()[..32].to_string();
            ensure!(
                projects
                    .insert(
                        id,
                        Binding {
                            project,
                            published,
                            builds
                        }
                    )
                    .is_none(),
                "duplicate project"
            );
        }
        Ok(Arc::new(Self {
            projects,
            host,
            read_only,
            cache: Mutex::new(Cache::new(256 << 20)),
            decode: Arc::new(Semaphore::new(4)),
            output: Arc::new(Semaphore::new(1)),
            speculation: Arc::new(Semaphore::new(4)),
            pending: Mutex::default(),
            workers: OnceLock::new(),
        }))
    }

    /// Only registered handles can occupy a connection's generation table.
    pub fn session(&self) -> BTreeMap<String, Arc<Slots>> {
        self.projects
            .keys()
            .map(|id| (id.clone(), Arc::default()))
            .collect()
    }

    /// `allowed` checks the current pairing, not just the initial handshake.
    pub async fn handle(
        self: &Arc<Self>,
        call: Call,
        slots: Arc<Slots>,
        control: bool,
        allowed: Allowed,
    ) -> Answer {
        if !allowed() {
            return error("PermissionDenied");
        }
        let editable = control && !self.read_only;
        if call.requires_control() && !editable {
            return error("ReadOnly");
        }
        if let Some(id) = call.edit_project()
            && !self.projects.contains_key(id)
        {
            return error("UnknownProject");
        }
        if let Call::EditFrame {
            slot,
            generation,
            prefetch: false,
            ..
        } = &call
            && !slots.accept(*slot, *generation)
        {
            return error("Superseded");
        }
        let this = self.clone();
        tokio::task::spawn_blocking(move || {
            if !allowed() {
                return error("PermissionDenied");
            }
            this.lookahead(&call, &slots, &allowed);
            this.dispatch(call, &slots, editable, allowed)
                .unwrap_or_else(|e| match e.to_string().as_str() {
                    "Busy" => error("Busy"),
                    "project access revoked" | "build access denied" | "PermissionDenied" => {
                        error("PermissionDenied")
                    }
                    s if s.contains("REV_CONFLICT") => error("RevisionConflict"),
                    _ => error("EditUnavailable"),
                })
        })
        .await
        .unwrap_or_else(|_| error("EditUnavailable"))
    }

    /// Keep speculative work out of the foreground admission budget. A seek
    /// retires each worker at its next checkpoint, without draining a queue.
    /// No task is admitted until it has a permit, including on cold misses.
    fn lookahead(self: &Arc<Self>, call: &Call, slots: &Arc<Slots>, allowed: &Allowed) {
        let Call::EditFrame {
            project_id,
            shot,
            take,
            source_frame,
            max_width,
            max_height,
            format: 2,
            slot,
            generation,
            prefetch: false,
            ..
        } = call
        else {
            return;
        };
        if *max_width == 0 || *max_width > 1920 || *max_height > 1080 {
            return;
        }
        let binding = &self.projects[project_id];
        let Ok(published) = binding.published.try_lock() else {
            return;
        };
        if published.dirty {
            return;
        }
        let cut = published.cut.clone();
        drop(published);
        let (slot, generation) = (*slot, *generation);
        let mut coord = (shot.clone(), take.clone(), *source_frame);
        if !cut.files.contains_key(&coord) {
            return;
        }
        for n in 1..=12 {
            let Some(next) = source_frame.checked_add(n) else {
                break;
            };
            coord.2 = next;
            let Some(path) = cut.files.get(&coord) else {
                break;
            };
            let key = Key {
                project_id: project_id.clone(),
                revision: cut.generation,
                path: path.clone(),
                width: *max_width,
                height: *max_height,
                format: 2,
            };
            if self.cache.lock().unwrap().contains(&key) {
                continue;
            }
            let Ok(permit) = self.speculation.clone().try_acquire_owned() else {
                break;
            };
            if !self.pending.lock().unwrap().insert(key.clone()) {
                continue;
            }
            let (this, slots, allowed) = (self.clone(), slots.clone(), allowed.clone());
            let project = binding.project.clone();
            self.workers().spawn_fifo(move || {
                let _permit = permit;
                let current = || slots.current(slot, generation) && allowed();
                // A speculative decode must never unwind out of a detached Rayon job.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if current()
                        && let Ok(input) = project.read_scoped(&key.path, 16 << 20)
                        && current()
                        && let Ok(frame) = media::transcode(&input, key.width, key.height, 2)
                        && current()
                    {
                        let source = loose(&key.path).then(|| blake3::hash(&input));
                        this.cache
                            .lock()
                            .unwrap()
                            .insert_verified(key.clone(), frame, source);
                    }
                }));
                this.pending.lock().unwrap().remove(&key);
            });
        }
    }

    fn workers(&self) -> &rayon::ThreadPool {
        self.workers.get_or_init(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(8)
                .thread_name(|n| format!("edit-frame-{n}"))
                .build()
                .expect("edit worker pool")
        })
    }

    fn dispatch(
        &self,
        call: Call,
        slots: &Slots,
        editable: bool,
        allowed: Allowed,
    ) -> Result<Answer> {
        if matches!(call, Call::EditListProjects {}) {
            let mut projects = vec![];
            let mut left = 192 * 1024;
            for (id, b) in &self.projects {
                let cut = b.current(true)?;
                let v = &cut.view;
                let poster = if cut.poster.len() <= left {
                    left -= cut.poster.len();
                    cut.poster.clone()
                } else {
                    vec![]
                };
                projects.push(EditCard {
                    project_id: id.clone(),
                    display_name: v.label.clone(),
                    host_label: self.host.clone(),
                    revision: v.revision,
                    fps_num: v.fps_num,
                    fps_den: v.fps_den,
                    total_frames: v.total_frames,
                    shot_count: v.shots.len() as u32,
                    upgraded_count: v.shots.iter().filter(|s| s.takes.len() > 1).count() as u32,
                    editable,
                    last_modified_unix: cut
                        .stamp
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs(),
                    poster,
                });
            }
            return Ok(answer(Response::EditListProjects { projects }));
        }
        let Some(b) = call.edit_project().and_then(|id| self.projects.get(id)) else {
            return Ok(error("UnknownProject"));
        };
        // Hash the original operation, not its resolved plate or sealed reel.
        // Correlation and route data must have no bearing on idempotency.
        let request = if matches!(call, Call::EditApply { .. }) {
            call.request(0, None, None)?
        } else {
            vec![]
        };
        let response = match call {
            Call::EditSnapshot { since_rev, .. } => {
                let cut = b.current(true)?;
                let snapshot =
                    (cut.same_rev_update || since_rev != Some(cut.view.revision)).then(|| {
                        let mut view = cut.view.clone();
                        view.editable = editable;
                        view.job = b.builds.status();
                        view
                    });
                Response::EditSnapshot { snapshot }
            }
            Call::EditApply {
                expected_rev,
                client_op_id,
                op,
                ..
            } => {
                let edit = match &op {
                    EditOp::TakePick { shot, take } => Op::Pick {
                        shot: shot.clone(),
                        take: take.clone(),
                    },
                    EditOp::FlagRetake { shot } | EditOp::ClearRetake { shot } => Op::Retake {
                        shot: shot.clone(),
                        flagged: matches!(op, EditOp::FlagRetake { .. }),
                    },
                    EditOp::TakeAdd {
                        shot,
                        take,
                        from_take,
                    } => {
                        let media = b.source(shot, from_take)?;
                        Op::Add {
                            shot: shot.clone(),
                            take: take.clone(),
                            media,
                        }
                    }
                };
                if !allowed() {
                    return Ok(error("PermissionDenied"));
                }
                let receipt = b.project.apply_resolved(
                    expected_rev,
                    &client_op_id,
                    &request,
                    vec![edit],
                    || allowed(),
                )?;
                b.published.lock().unwrap().dirty = true;
                Response::EditApply {
                    new_rev: receipt.revision,
                    op,
                }
            }
            Call::EditBuild { expected_rev, .. } => {
                if b.current(true)?.view.revision != expected_rev {
                    return Ok(error("RevisionConflict"));
                }
                let job = b.builds.start(b.project.clone(), expected_rev, allowed)?;
                Response::EditBuild { job }
            }
            Call::EditBuildStatus { .. } => Response::EditBuildStatus {
                job: b.builds.status(),
            },
            Call::EditFrame {
                project_id,
                shot,
                take,
                source_frame,
                max_width,
                max_height,
                format,
                slot,
                generation,
                prefetch,
                ..
            } => {
                let valid = || -> Result<bool> {
                    ensure!(allowed(), "PermissionDenied");
                    Ok(prefetch || slots.current(slot, generation))
                };
                if !valid()? {
                    return Ok(error("Superseded"));
                }
                let cut = b.current(false)?;
                let Some(path) = cut.files.get(&(shot, take, source_frame)) else {
                    return Ok(error("FrameUnavailable"));
                };
                let key = Key {
                    project_id,
                    revision: cut.generation,
                    path: path.clone(),
                    width: max_width,
                    height: max_height,
                    format,
                };
                let sealed_hit = if loose(path) {
                    None
                } else {
                    self.cache.lock().unwrap().get(&key)
                };
                let (width, height, data) = if let Some(frame) = sealed_hit {
                    frame
                } else {
                    let pool = if prefetch { &self.output } else { &self.decode };
                    let Ok(_permit) = pool.try_acquire() else {
                        if !prefetch {
                            slots.retry(slot, generation);
                        }
                        return Ok(error("Busy"));
                    };
                    let source = b.project.read_scoped(path, 64 << 20)?;
                    if !valid()? {
                        return Ok(error("Superseded"));
                    }
                    let digest = loose(path).then(|| blake3::hash(&source));
                    let hit = self.cache.lock().unwrap().get_verified(&key, digest);
                    if let Some(frame) = hit {
                        frame
                    } else {
                        let frame = self
                            .workers()
                            .install(|| media::transcode(&source, max_width, max_height, format))?;
                        if !valid()? {
                            return Ok(error("Superseded"));
                        }
                        self.cache
                            .lock()
                            .unwrap()
                            .insert_verified(key, frame.clone(), digest);
                        frame
                    }
                };
                if !valid()? {
                    return Ok(error("Superseded"));
                }
                return Ok((
                    Response::EditFrame {
                        width,
                        height,
                        format,
                        slot,
                        generation,
                        source_frame,
                        byte_len: data.len() as u32,
                    },
                    data,
                ));
            }
            _ => return Ok(error("PermissionDenied")),
        };
        Ok(answer(response))
    }
}
