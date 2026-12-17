//! Session-only RPC. Clients supply JSON inputs, never script source or execution flags.
use super::*;
use crate::observe::Reply;
use ba_protocol::watch::Query;

pub(super) fn serve(
    out: &mut Reply<'_>,
    shared: &Shared,
    tx: &Sender<ActorMsg>,
    req: Request,
) -> io::Result<()> {
    let extensions = req.extensions.clone();
    let (_, q) = Query::parse(req, Some(&shared.session_id))?;
    serve_query(out, shared, tx, q, extensions)
}

pub(super) fn serve_query(
    out: &mut Reply<'_>,
    shared: &Shared,
    tx: &Sender<ActorMsg>,
    q: Query,
    extensions: Option<String>,
) -> io::Result<()> {
    // The direct authenticated socket can use the normal explicit binding.
    // A broker only forwards a typed Query, so it always uses the daemon's binding.
    let project = extensions
        .as_deref()
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("BAKU_SESSION_EXTENSIONS")
                .map(std::path::PathBuf::from)
                .filter(|p| p.is_absolute())
        })
        .or_else(ba_ext::env_extensions_project);

    if q.session() != Some(&shared.session_id) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let _guard = q
        .requires_control()
        .then(|| InFlight::new(shared))
        .transpose()
        .map_err(io::Error::other)?;
    if let Query::SetFrame { frame, .. } = q {
        return dispatch(
            out,
            shared,
            tx,
            Request::new("scene.set_frame", json!({"frame":frame})),
            Work::SetFrame(frame),
            None,
        );
    }
    let registry =
        ba_ext::Registry::new(project.clone(), &Value::Null).map_err(io::Error::other)?;
    let (id, operation, mut input, read) = match q {
        Query::ExtList { .. } => {
            let mut items = vec![];
            for m in registry.manifests().map_err(io::Error::other)? {
                let mut item = json!({"id":m.id,"version":m.version,"summary":m.summary,"operations":m.operations.keys().collect::<Vec<_>>()});
                if let Some(spec) = m.panel {
                    item["panel"] = json!(spec);
                }
                items.push(item);
            }
            return out.message(&json!({"extensions":items}));
        }
        Query::ExtPanel { id, selection, .. } => {
            let spec = registry
                .panel(&id)
                .map_err(io::Error::other)?
                .ok_or_else(|| io::Error::other("no enabled panel"))?;
            (
                id,
                spec.state_op,
                json!({"selection":selection.unwrap_or_default()}),
                true,
            )
        }
        Query::ExtInvoke {
            id,
            operation,
            input,
            ..
        } => (id, operation, input, false),
        _ => return Err(io::ErrorKind::InvalidInput.into()),
    };
    let selector = registry
        .selector(&id, Some(&operation))
        .map_err(io::Error::other)?;
    let op = registry.resolve(&selector).map_err(io::Error::other)?;
    let panel = op.package.manifest.panel.as_ref();
    if op.id != id || op.op != operation || read && panel.is_none_or(|p| p.state_op != operation) {
        return Err(io::Error::other("INDEX_CHANGED"));
    }
    // A global state operation can explicitly reject extra properties.
    // Never discard a selection that was declared but failed its constraints.
    if read
        && op.schema["additionalProperties"] == false
        && op.schema["properties"].get("selection").is_none()
    {
        input = json!({});
    }
    // Brief adapters normalize first. The verified facade validates their
    // result before calling the operation, exactly as for a named script call.
    if !(op.has_brief_adapter && input["brief"].is_string()) {
        op.validate_input(&input).map_err(io::Error::other)?;
    }
    let mut script = Request::new(
        "script.run",
        json!({
            "code":"return (await ba.extensions.use(params)).output;",
            "params":{"module":selector,"input":input},"atomic":true,"rollback":read,"max_result_mb":1,
        }),
    );
    script.extensions = project.map(|p| p.to_string_lossy().into_owned());
    let admitted = admit(&script)
        .map_err(io::Error::other)?
        .inline_script_result();
    let work = if read {
        Work::Panel(admitted)
    } else {
        Work::Invoke(admitted)
    };
    dispatch(out, shared, tx, script, work, panel.filter(|_| read))
}

fn dispatch(
    out: &mut Reply<'_>,
    shared: &Shared,
    tx: &Sender<ActorMsg>,
    req: Request,
    work: Work,
    panel: Option<&ba_ext::PanelSpec>,
) -> io::Result<()> {
    let frame = matches!(work, Work::SetFrame(_));
    let (reply, rx) = mpsc::channel();
    let gone = Arc::new(AtomicBool::new(false));
    {
        let _gate = shared.job_gate.lock().unwrap_or_else(|e| e.into_inner());
        if shared.stopping() || shared.parking() {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        if panel.is_none() {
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
                let mut receipt = response
                    .result
                    .ok_or_else(|| io::Error::other("missing operation result"))?;
                if frame {
                    if out.binary.is_none() {
                        receipt.as_object_mut().unwrap().remove("scene_revision");
                    }
                    return out.message(&receipt);
                }
                let result = receipt["result"].take();
                if let Some(spec) = panel {
                    ba_ext::validate_panel(spec, &result).map_err(io::Error::other)?;
                    return out.message(&result);
                }
                if out.binary.is_some() {
                    return out.message(
                        &json!({"result":result,"scene_revision":receipt["scene_revision"]}),
                    );
                }
                return out.message(&json!({"result":result}));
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
