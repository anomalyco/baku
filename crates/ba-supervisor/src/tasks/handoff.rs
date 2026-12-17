//! Scoped tasks use the same log and wake rules as ordinary tasks. Sequence numbers
//! fence workers and reviewers, including two successive incarnations of one role.
use super::*;
use std::fs;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Handoff {
    deliver: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    lease: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    expires: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    submission: Option<Submission>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Submission {
    receipt: u64,
    path: PathBuf,
    blake3: String,
}

fn hash(path: &Path) -> Result<String, CommandError> {
    let mut hasher = blake3::Hasher::new();
    hasher
        .update_reader(File::open(path).map_err(|e| io_error("open", path, e))?)
        .map_err(|e| io_error("hash", path, e))?;
    Ok(hasher.finalize().to_hex().to_string())
}

impl Handoff {
    pub(super) fn new(name: &str) -> Result<Self, CommandError> {
        let stem = name
            .strip_suffix(".blend")
            .or_else(|| name.strip_suffix(".glb"))
            .ok_or_else(|| invalid("deliver a named collection NAME.blend or model NAME.glb"))?;
        crate::validate_session_id(stem)
            .map_err(|_| invalid("use a simple asset name, e.g. Shell.blend"))?;
        Ok(Self {
            deliver: name.into(),
            lease: None,
            expires: None,
            submission: None,
            reason: None,
        })
    }

    fn verify(&self) -> Result<&Submission, CommandError> {
        let sub = self
            .submission
            .as_ref()
            .ok_or_else(|| invalid("no submission"))?;
        if hash(&sub.path)? != sub.blake3 {
            return Err(invalid("submission changed; reopen and resubmit"));
        }
        Ok(sub)
    }
}

impl Store {
    pub fn card(&self, raw: &str) -> Result<Value, CommandError> {
        let id = task_id(raw)?;
        let (state, _) = self.state()?;
        state.task(id)?;
        Ok(state.card(id))
    }

    /// Capture the bytes, not the worker's mutable path. Stage outside the log lock;
    /// recheck the lease under it, then publish one durable event.
    fn stage(&self, path: &Path) -> Result<(tempfile::NamedTempFile, String), CommandError> {
        let dir = self.dir.join("deliveries");
        fs::create_dir_all(&dir).map_err(|e| io_error("create", &dir, e))?;
        let mut source = File::open(path).map_err(|e| io_error("open", path, e))?;
        if !source.metadata().is_ok_and(|m| m.is_file() && m.len() > 0) {
            return Err(invalid("submit a nonempty regular file"));
        }
        let mut temp =
            tempfile::NamedTempFile::new_in(&dir).map_err(|e| io_error("stage", &dir, e))?;
        io::copy(&mut source, &mut temp)
            .and_then(|_| temp.as_file().sync_all())
            .map_err(|e| io_error("snapshot", path, e))?;
        let digest = hash(temp.path())?;
        if digest != hash(path)? {
            return Err(invalid("file changed during submission"));
        }
        Ok((temp, digest))
    }

    pub(super) fn transition(
        &self,
        args: &Value,
        by: &str,
        op: &str,
    ) -> Result<Value, CommandError> {
        let id = task_id(required(args, "id")?)?;
        let source = (op == "submit")
            .then(|| required(args, "path").map(Path::new))
            .transpose()?;
        let staged = source.map(|p| self.stage(p)).transpose()?;
        let (_, state) = self.append(by, |state, seq| {
            let task = state.task(id)?;
            let mut h = task
                .handoff
                .clone()
                .ok_or_else(|| invalid("create scoped work with task add --deliver NAME.blend"))?;
            let worker = task.to.as_deref() == Some(by);
            let live = h.expires.is_some_and(|expires| expires > now());
            let mut to = None;
            let next = match op {
                "claim" | "heartbeat" | "submit" => {
                    if task.by == by || !task.needs.iter().all(|n| state.done(*n)) {
                        return Err(invalid(
                            "needs must be done; the creator reviews independently",
                        )
                        .with_hint(
                            "Finish the task's dependencies first (ba status lists the ready frontier); the creator cannot claim work.",
                        ));
                    }
                    if op == "claim" {
                        if !((task.state == "open" && (task.to.is_none() || worker))
                            || (task.state == "doing" && !live))
                        {
                            return Err(invalid("task is assigned, already claimed or closed")
                                .with_hint(
                                    "ba task show tN prints the current state and handoff; a creator can reopen or cancel closed work.",
                                ));
                        }
                        h.lease = Some(seq);
                        to = Some(by.to_string());
                    } else if task.state != "doing"
                        || !worker
                        || !live
                        || args["lease"].as_u64() != h.lease
                    {
                        return Err(invalid("no matching live lease").with_hint(
                            "Claim first (or heartbeat) as the assigned worker and pass the current handoff.lease with --lease N.",
                        ));
                    }
                    if let (Some(path), Some((temp, blake3))) = (source, staged) {
                        if path.extension() != Path::new(&h.deliver).extension() {
                            return Err(invalid("wrong deliverable format"));
                        }
                        let dir = self.dir.join("deliveries");
                        let dest = dir.join(format!("{seq}-{}", h.deliver));
                        temp.persist(&dest)
                            .map_err(|e| io_error("publish", &dest, e.error))?;
                        crate::durable::sync_dir(&dir).map_err(|e| io_error("sync", &dir, e))?;
                        let path = std::path::absolute(&dest)
                            .map_err(|e| io_error("resolve", &dest, e))?;
                        h.submission = Some(Submission {
                            receipt: seq,
                            path,
                            blake3,
                        });
                        h.expires = None;
                        h.lease = None;
                        h.reason = None;
                        "review"
                    } else {
                        let ttl = args
                            .get("seconds")
                            .map_or(Some(900), Value::as_u64)
                            .filter(|n| (1..=86400).contains(n))
                            .ok_or_else(|| invalid("seconds must be 1..86400"))?;
                        h.expires = Some(now() + ttl as f64);
                        "doing"
                    }
                }
                "review" | "reopen" => {
                    if task.state != "review"
                        || by != task.by
                        || h.submission.as_ref().map(|s| s.receipt) != args["receipt"].as_u64()
                    {
                        return Err(
                            invalid("only the creator can review the current receipt").with_hint(
                                "Use --as the creator role and the current handoff.submission.receipt; ba task show tN prints it.",
                            ),
                        );
                    }
                    if op == "review" {
                        if !task.needs.iter().all(|n| state.done(*n)) {
                            return Err(invalid("a dependency is no longer done").with_hint(
                                "Finish the dependency before reviewing; ba status lists the ready frontier.",
                            ));
                        }
                        h.verify()?;
                        "done"
                    } else {
                        h.reason = Some(required(args, "reason")?.to_string());
                        h.submission = None;
                        "open"
                    }
                }
                _ => unreachable!(),
            };
            Ok(What::Set {
                task: id,
                to,
                state: Some(next.into()),
                needs: None,
                handoff: Some(h),
            })
        })?;
        Ok(state.card(id))
    }

    /// Only accepted, byte-verified snapshots can enter an assembly.
    pub fn manifest(&self, ids: &[String]) -> Result<Vec<Value>, CommandError> {
        let (state, _) = self.state()?;
        let mut names = std::collections::BTreeSet::new();
        ids.iter()
            .map(|raw| {
                let t = state.task(task_id(raw)?)?;
                let h = t
                    .handoff
                    .as_ref()
                    .filter(|_| t.state == "done")
                    .ok_or_else(|| invalid(format!("{raw} needs approval")))?;
                let stem = Path::new(&h.deliver)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default();
                if !names.insert(stem) {
                    return Err(invalid("duplicate assembly name"));
                }
                let submission = h.verify()?;
                Ok(json!({
                    "task":raw, "name":stem,
                    "glb":h.deliver.ends_with(".glb"),
                    "submission":submission
                }))
            })
            .collect()
    }
}
