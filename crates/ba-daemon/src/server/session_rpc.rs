//! Session-only RPC. Clients supply JSON inputs, never script source or execution flags.
use super::*;
use crate::observe::Reply;
use ba_ui_rpc::binary::Call;

const ANIM_EDIT_OPS: [&str; 5] = [
    "anim.keys.set",
    "anim.keys.delete",
    "anim.track.add",
    "anim.clip.set_length",
    "anim.clip.set_loop",
];


pub(crate) const BKU2_ANIM_EDIT_OPS: [&str; 5] = ANIM_EDIT_OPS;

#[derive(Clone, Copy)]
enum ReplyKind {
    Raw,
    AnimEdit,
}

impl ReplyKind {
    fn read(&self) -> bool {
        matches!(self, Self::Raw)
    }
}

pub(super) fn serve_binary(
    out: &mut Reply<'_>,
    shared: &Shared,
    tx: &Sender<ActorMsg>,
    call: Call,
) -> io::Result<()> {
    if call.session() != Some(&shared.session_id) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let _guard = call
        .requires_control()
        .then(|| InFlight::new(shared))
        .transpose()
        .map_err(io::Error::other)?;
    match call {
        Call::SetFrame { frame, .. } => dispatch(
            out,
            shared,
            tx,
            Request::new("scene.set_frame", json!({"frame":frame})),
            Work::SetFrame(frame),
            ReplyKind::Raw,
        ),
        Call::AnimKeysList { .. } => {
            let req = Request::new("anim.keys.list", json!({}));
            let admitted = admit(&req).map_err(io::Error::other)?;
            dispatch(out, shared, tx, req, Work::Panel(admitted), ReplyKind::Raw)
        }
        Call::AnimKeysEdit {
            operation, input, ..
        } => {
            if !ANIM_EDIT_OPS.contains(&operation.as_str()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "unknown anim.keys.edit operation",
                ));
            }
            let req = Request::new(&operation, input.into_input());
            let admitted = admit(&req).map_err(io::Error::other)?;
            dispatch(
                out,
                shared,
                tx,
                req,
                Work::Invoke(admitted),
                ReplyKind::AnimEdit,
            )
        }
        Call::ExtList { .. } => out.message(&json!({"extensions": []})),
        Call::ExtPanel { .. } | Call::ExtOverlay { .. } | Call::ExtInvoke { .. } => {
            Err(io::Error::other(
                "v1 JavaScript extensions have been removed; use ba-ext v2 native Blood extensions",
            ))
        }
        _ => Err(io::ErrorKind::InvalidInput.into()),
    }
}

fn dispatch(
    out: &mut Reply<'_>,
    shared: &Shared,
    tx: &Sender<ActorMsg>,
    req: Request,
    work: Work,
    kind: ReplyKind,
) -> io::Result<()> {
    let frame = matches!(work, Work::SetFrame(_));
    let (reply, rx) = mpsc::channel();
    let gone = Arc::new(AtomicBool::new(false));
    {
        let _gate = shared.job_gate.lock().unwrap_or_else(|e| e.into_inner());
        if shared.stopping() || shared.parking() {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        if !kind.read() {
            shared.claim(&req.cmd);
        }
        tx.send(ActorMsg::Dispatch {
            req: Box::new(req),
            work,
            reply,
            gone: gone.clone(),
            scene_replace: false,
        })
        .map_err(|_| io::ErrorKind::BrokenPipe)?;
    }
    let mut last = Instant::now();
    loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(response) => {
                if let Some(error) = response.error {
                    return out.message(&json!({"error":error}));
                }
                let receipt = response
                    .result
                    .ok_or_else(|| io::Error::other("missing operation result"))?;
                if frame {
                    return out.message(&receipt);
                }
                let (result, revision) = match kind {
                    ReplyKind::Raw => (receipt, Value::Null),
                    ReplyKind::AnimEdit => {
                        let mut result = receipt;
                        let revision = result
                            .as_object_mut()
                            .and_then(|o| o.remove("scene_revision"))
                            .unwrap_or(Value::Null);
                        (result, revision)
                    }
                };
                match kind {
                    ReplyKind::Raw => return out.message(&result),
                    ReplyKind::AnimEdit => {
                        return out.message(&json!({
                            "anim_edit": true,
                            "result": result,
                            "scene_revision": revision,
                        }));
                    }
                }
            }
            Err(RecvTimeoutError::Disconnected) => return Err(io::ErrorKind::BrokenPipe.into()),
            Err(RecvTimeoutError::Timeout) => {
                if peer_closed(out.socket)
                    || last.elapsed() >= KEEPALIVE_INTERVAL
                        && out.message(&json!({"idle":true})).is_err()
                {
                    shared.client_gone(&gone);
                    return Ok(());
                }
                if last.elapsed() >= KEEPALIVE_INTERVAL {
                    last = Instant::now();
                }
            }
        }
    }
}
